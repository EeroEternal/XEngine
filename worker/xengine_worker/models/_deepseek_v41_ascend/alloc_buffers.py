# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""KV arena, SWA pool, and workspace buffer allocation for DeepSeekV41AscendStepRunner."""

from __future__ import annotations

from typing import Any
import numpy as np
import torch
from xengine_worker.kernels_ascend import dsv41_ascend_ops as ascend_ops
from xengine_worker.kernels_ascend.flash_offload import AscendFlashOffloadEngine
from xengine_worker.kv_dram_tier import HostDramKvTier
from xengine_worker.models._deepseek_v41_common import _SwaPagePool
from xengine_worker.numa_pin import pin_process_to_device_numa

from xengine_worker.models._deepseek_v41_ascend.init_runner import _DeepSeekV41InitMixin

class _DeepSeekV41AllocMixin(_DeepSeekV41InitMixin):
    def _allocate_kv_and_workspaces(self) -> None:
        max_r = self._local_max_r
        eff_local_seqs = max(1, (self.max_seqs + self.dp_size - 1) // self.dp_size)
        self.total_128_blocks: int = self.num_kv_pages + 2
        if self.runtime_config.dram_kv_blocks > 0:
            if self.runtime_config.swa_kv_pages > 0:
                raise ValueError("XENGINE_SWA_KV_PAGES cannot be combined with dram_kv_blocks > 0")
            self.num_swa_pages = self.num_kv_pages
            self.swa_pool: _SwaPagePool | None = None
        else:
            self.num_swa_pages = max(
                self.runtime_config.swa_kv_pages or (eff_local_seqs * 2 + 32), 64
            )
            self.swa_pool = _SwaPagePool(
                num_swa_pages=self.num_swa_pages,
                mla_dummy_vb=self.num_kv_pages + 1,
            )
        self.has_mla_compressor = any(lw.compressor is not None for lw in self.layers)
        self.has_engram = any(lw.engram is not None for lw in self.layers)
        slots_per_swa_layer = (self.num_swa_pages + 2) * 128
        n_swa_layers = self.num_layers + (len(self.mtp_layers) if self.dspark_enabled else 0)
        self.swa_arena_base = [lid * slots_per_swa_layer for lid in range(n_swa_layers)]
        total_slots = n_swa_layers * slots_per_swa_layer
        self.dspark_scratch_arena_base: list[int] = []
        if self.dspark_enabled and self.mtp_layers:
            scratch_per_stage = ((max(self.max_seqs, 64) * 8 + 63) // 64) * 64
            for _ in range(len(self.mtp_layers)):
                self.dspark_scratch_arena_base.append(total_slots)
                total_slots += scratch_per_stage
            self.dspark_aux_cat_buf: torch.Tensor | None = torch.zeros(
                (max_r, len(self.dspark_target_layers) * self.hidden_size),
                dtype=torch.bfloat16,
                device=self.device,
            )
            self.dspark_main_x_buf: torch.Tensor | None = torch.zeros(
                (max_r, self.hidden_size),
                dtype=torch.bfloat16,
                device=self.device,
            )
        else:
            self.dspark_aux_cat_buf = None
            self.dspark_main_x_buf = None
        mixed_p_cap = max(32, eff_local_seqs)
        self._mixed_p_sample_cpu: list[torch.Tensor] = [
            torch.zeros(mixed_p_cap, dtype=torch.int64, pin_memory=True) for _ in range(2)
        ]
        self._mixed_p_sample_npu: torch.Tensor = torch.zeros(
            mixed_p_cap, dtype=torch.int64, device=self.device
        )

        self.mla_lat_per_page: list[int] = []
        self.mla_arena_base: list[int] = []
        self.indexer_k_cache: list[torch.Tensor] = []
        self.comp_even_state: torch.Tensor | None = None
        req_flash_hot = int(self.ascend_cfg.flash_offload_hot_pages)
        if req_flash_hot > 0 and self.runtime_config.dram_kv_blocks > 0:
            raise ValueError(
                "XENGINE_ASCEND_FLASH_HOT_PAGES cannot be combined with --dram-kv-blocks > 0"
            )
        use_flash_offload = (
            req_flash_hot > 0 and self.has_mla_compressor and self.device.type == "npu"
        )
        eff_mla_hbm_pages = (
            min(req_flash_hot, self.num_kv_pages) if use_flash_offload else self.num_kv_pages
        )
        self._eff_mla_hbm_pages: int = eff_mla_hbm_pages
        if self.has_mla_compressor:
            num_cr2 = 0
            for lid in self.kv_source_layers:
                cr = max(1, self.compress_ratios[lid])
                lat_pp = 128 // cr
                total_slots = ((total_slots + 63) // 64) * 64
                self.mla_lat_per_page.append(lat_pp)
                self.mla_arena_base.append(total_slots)
                total_slots += (eff_mla_hbm_pages + 2) * lat_pp
                self.indexer_k_cache.append(
                    torch.zeros(
                        (self.num_kv_pages + 2, lat_pp, self.index_head_dim),
                        dtype=torch.bfloat16,
                        device=self.device,
                    )
                )
                if cr > 1:
                    num_cr2 += 1
            if num_cr2 > 0:
                self.comp_even_state = torch.zeros(
                    (num_cr2, self.max_seqs + 1, 8, 2, self.head_dim),
                    dtype=torch.float32,
                    device=self.device,
                )

        from xengine_worker.kernels_ascend.triton_mhc import is_triton_mhc_available

        ext_kv_probe = (
            ascend_ops.get_ascend_ops_extension() if self.ascend_cfg.enable_ascendc_ops else None
        )
        if (
            self.ascend_cfg.enable_kv_fp8
            and self.runtime_config.dram_kv_blocks > 0
            and self.runtime_config.kv_dram_codec.strip().lower() not in ("", "none")
        ):
            raise ValueError(
                f"XENGINE_ASCEND_KV_FP8 cannot be combined with kv_dram_codec={self.runtime_config.kv_dram_codec!r}"
            )
        self._kv_fp8_enabled: bool = bool(
            self.ascend_cfg.enable_kv_fp8
            and not use_flash_offload
            and self.device.type == "npu"
            and hasattr(torch, "float8_e4m3fn")
            and self.head_dim == 512
            and ext_kv_probe is None
            and is_triton_mhc_available()
        )
        if self._kv_fp8_enabled:
            self.kv_arena = torch.zeros(
                (total_slots, 1, self.head_dim), dtype=torch.uint8, device=self.device
            ).view(torch.float8_e4m3fn)
            self.kv_arena_scale: torch.Tensor | None = torch.ones(
                (total_slots,), dtype=torch.float32, device=self.device
            )
        else:
            self.kv_arena = torch.zeros(
                (total_slots, 1, self.head_dim), dtype=torch.bfloat16, device=self.device
            )
            self.kv_arena_scale = None

        self.flash_offload: AscendFlashOffloadEngine | None = None
        self._flash_page_hits_npu: torch.Tensor | None = None
        self._flash_page_hits_cpu: torch.Tensor | None = None
        self._flash_has_prev_hits: bool = False
        if use_flash_offload:
            try:
                _ = pin_process_to_device_numa(int(self.device.index)).numa_node
            except Exception:
                _ = -1
            mla_views = [
                self.kv_arena[
                    self.mla_arena_base[m_i] : self.mla_arena_base[m_i]
                    + (eff_mla_hbm_pages + 2) * lat_pp
                ].view(eff_mla_hbm_pages + 2, lat_pp, self.head_dim)
                for m_i, lat_pp in enumerate(self.mla_lat_per_page)
            ]
            self.flash_offload = AscendFlashOffloadEngine(
                mla_views,
                num_logical_pages=self.num_kv_pages,
                hot_hbm_pages=eff_mla_hbm_pages,
                device=self.device,
            )
            self._flash_page_hits_npu = torch.zeros(
                (self.total_128_blocks,), dtype=torch.float32, device=self.device
            )
            self._flash_page_hits_cpu = torch.zeros(
                (self.total_128_blocks,), dtype=torch.float32, pin_memory=True
            )

        self._paged_kv_raw_buffers: list[torch.Tensor] = []
        self.dram_kv_tier: HostDramKvTier | None = None
        self._dp_page_valid_mask: np.ndarray | None = None
        self._dp_kv_flat_views: list[torch.Tensor] = []
        self._dp_kv_sync_i32: torch.Tensor | None = None
        if self.swa_pool is None:
            for lid in range(n_swa_layers):
                s0 = self.swa_arena_base[lid]
                s1 = s0 + self.total_128_blocks * 128
                self._paged_kv_raw_buffers.append(
                    self.kv_arena[s0:s1].view(self.total_128_blocks, 128, self.head_dim)
                )
                if self.kv_arena_scale is not None:
                    self._paged_kv_raw_buffers.append(
                        self.kv_arena_scale[s0:s1].view(self.total_128_blocks, 128, 1)
                    )
            for m_idx, lat_pp in enumerate(self.mla_lat_per_page):
                m0 = self.mla_arena_base[m_idx]
                m1 = m0 + self.total_128_blocks * lat_pp
                self._paged_kv_raw_buffers.append(
                    self.kv_arena[m0:m1].view(self.total_128_blocks, lat_pp, self.head_dim)
                )
                if self.kv_arena_scale is not None:
                    self._paged_kv_raw_buffers.append(
                        self.kv_arena_scale[m0:m1].view(self.total_128_blocks, lat_pp, 1)
                    )
            for idx_buf in self.indexer_k_cache:
                self._paged_kv_raw_buffers.append(idx_buf)
        if self.runtime_config.dram_kv_blocks > 0:
            # Pin CPU affinity BEFORE `HostDramKvTier` allocates `aclrtMallocHost` SVM pages
            # so Linux first-touch places host pages on the NPU's local NUMA node without `mbind`.
            try:
                numa_node = pin_process_to_device_numa(int(self.device.index)).numa_node
            except Exception:
                numa_node = -1
            self.dram_kv_tier = HostDramKvTier(
                self._paged_kv_raw_buffers,
                total_hbm_blocks=self.total_128_blocks,
                num_dram_blocks=self.runtime_config.dram_kv_blocks,
                device=self.device,
                numa_node=numa_node,
                enable_driver_batch_memcpy=self.runtime_config.enable_driver_batch_memcpy,
                codec=self.runtime_config.kv_dram_codec,
                contain_transfer_errors=False,
                verify_checksums=self.runtime_config.kv_offload_verify_checksums,
            )
            if self.use_dp_attn and self.dp_group is not None:
                self._dp_page_valid_mask = np.zeros(self.total_128_blocks, dtype=np.uint8)
                self._dp_kv_flat_views = [
                    b.view(torch.uint8).view(self.total_128_blocks, -1)
                    for b in self._paged_kv_raw_buffers
                ]
                sync_i32_len = (self.dram_kv_tier.bytes_per_block + 3) // 4
                self._dp_kv_sync_i32 = torch.zeros(
                    (sync_i32_len,), dtype=torch.int32, device=self.device
                )

        # Static step staging buffers (NPUGraph-safe)
        self.token_ids_npu = torch.zeros(max_r, dtype=torch.int32, device=self.device)
        self.positions_npu = torch.zeros(max_r, dtype=torch.int32, device=self.device)
        self.row_seq_ids_npu = torch.zeros(max_r, dtype=torch.int64, device=self.device)
        self.row_rel_pos_npu = torch.zeros(max_r, dtype=torch.int64, device=self.device)
        self.row_comp_slots_npu = torch.zeros(max_r, dtype=torch.int64, device=self.device)
        self.swa_write_slots_npu = torch.zeros(max_r, dtype=torch.int64, device=self.device)
        self.mla_write_pages_npu = torch.zeros(max_r, dtype=torch.int64, device=self.device)
        self.swa_bt_npu = torch.zeros(
            (self.max_seqs, self.bt_width), dtype=torch.int32, device=self.device
        )
        self.mla_bt_npu = torch.zeros(
            (self.max_seqs, self.bt_width), dtype=torch.int32, device=self.device
        )
        self.lookback_npu = torch.full(
            (self.max_seqs, 3), -1, dtype=torch.int32, device=self.device
        )
        self._w_offs_128 = torch.arange(128, dtype=torch.int32, device=self.device)
        self._comp_arange_npu = torch.arange(
            max(self.max_model_len + 128, 2048), dtype=torch.int32, device=self.device
        )
        self.swa_topk_buf = torch.full((max_r, 128), -1, dtype=torch.int32, device=self.device)
        self.shared_full_topk_buf = torch.full(
            (max_r, 128 + self.index_topk), -1, dtype=torch.int32, device=self.device
        )
        dp_max_r = max_r * self.dp_size
        self.engram_local_buf = (
            torch.zeros((dp_max_r, 6144), dtype=torch.bfloat16, device=self.device)
            if self.has_engram
            else None
        )
        self.engram_red_buf = (
            torch.zeros((dp_max_r, 6144), dtype=torch.bfloat16, device=self.device)
            if self.has_engram
            else None
        )
        self.engram_kv_buf = (
            torch.zeros((max_r, 5 * self.hidden_size), dtype=torch.bfloat16, device=self.device)
            if self.has_engram
            else None
        )
        self.idx_q_buf = (
            torch.zeros(
                (max_r, self.index_local_heads, self.index_head_dim),
                dtype=torch.bfloat16,
                device=self.device,
            )
            if self.has_mla_compressor
            else None
        )
        self.idx_weights_buf = (
            torch.zeros((max_r, self.index_local_heads), dtype=torch.bfloat16, device=self.device)
            if self.has_mla_compressor
            else None
        )

        # Activation workspaces
        self.h_stream_buf = [
            torch.zeros(
                (max_r, self.hc_mult, self.hidden_size),
                dtype=torch.bfloat16,
                device=self.device,
            )
            for _ in range(2)
        ]
        self.pre_mix_buf = [
            torch.zeros((max_r, self.hc_mult), dtype=torch.float32, device=self.device)
            for _ in range(2)
        ]
        self.tmp_pre_buf = torch.zeros(
            (max_r, self.hc_mult), dtype=torch.float32, device=self.device
        )
        self.tmp_mhc_rstd_buf = torch.zeros((max_r, 8), dtype=torch.float32, device=self.device)
        self.tmp_mhc_proj_buf = torch.zeros((max_r, 32), dtype=torch.bfloat16, device=self.device)
        self.tmp_post_buf = torch.zeros(
            (max_r, self.hc_mult), dtype=torch.float32, device=self.device
        )
        self.tmp_comb_buf = torch.zeros(
            (max_r, self.hc_mult, self.hc_mult), dtype=torch.float32, device=self.device
        )
        self.normed_buf = torch.zeros(
            (max_r, self.hidden_size), dtype=torch.bfloat16, device=self.device
        )
        self._ffn_qx_buf = torch.zeros(
            (max_r, self.hidden_size), dtype=torch.int8, device=self.device
        )
        self._ffn_sx_buf = torch.zeros((max_r,), dtype=torch.float32, device=self.device)
        ag_cap = max(
            max_r,
            int(self._mm_out_ag_buf.shape[0]) if self._mm_out_ag_buf is not None else max_r,
        )
        self._attn_qx_ag_buf = torch.zeros(
            (ag_cap, self.hidden_size), dtype=torch.int8, device=self.device
        )
        self._attn_sx_ag_buf = torch.zeros((ag_cap,), dtype=torch.float32, device=self.device)
        self._sh_qa_buf = torch.zeros(
            (max_r, self.moe_inter_size), dtype=torch.int8, device=self.device
        )
        self._sh_sa_buf = torch.zeros((max_r,), dtype=torch.float32, device=self.device)
        self._sh_topk_w_buf = torch.zeros(
            (max_r, self.num_experts_per_tok),
            dtype=torch.float32,
            device=self.device,
        )
        self._sh_topk_ids_buf = torch.zeros(
            (max_r, self.num_experts_per_tok),
            dtype=torch.int32,
            device=self.device,
        )
        self._dspark_sh_topk_w_buf = torch.zeros(
            (max_r, self.dspark_top_k),
            dtype=torch.float32,
            device=self.device,
        )
        self._dspark_sh_topk_ids_buf = torch.zeros(
            (max_r, self.dspark_top_k),
            dtype=torch.int32,
            device=self.device,
        )
        self._mtp_kv3_buf = (
            torch.zeros(
                (max_r, len(self.mtp_layers) * self.head_dim),
                dtype=torch.bfloat16,
                device=self.device,
            )
            if self.dspark_enabled and self.mtp_layers
            else None
        )
        self.qr_buf = torch.zeros(
            (max_r, self.q_lora_rank), dtype=torch.bfloat16, device=self.device
        )
        self._qr_i8_buf = torch.zeros(
            (max_r, self.q_lora_rank), dtype=torch.int8, device=self.device
        )
        self._qr_sc_buf = torch.zeros((max_r,), dtype=torch.float32, device=self.device)
        self.kv_buf = torch.zeros((max_r, self.head_dim), dtype=torch.bfloat16, device=self.device)
        self.comp_lat_buf = torch.zeros(
            (max_r, self.head_dim), dtype=torch.bfloat16, device=self.device
        )
        self.q_buf = torch.zeros(
            (max_r, self.local_heads, self.head_dim), dtype=torch.bfloat16, device=self.device
        )
        self.attn_out_buf = torch.zeros(
            (max_r, self.local_heads, self.head_dim), dtype=torch.bfloat16, device=self.device
        )
        n_o_groups_local = max(1, self.local_heads // 8)
        o_grp_heads = min(8, self.local_heads)
        self._attn_o_i8_buf = torch.zeros(
            (n_o_groups_local, max_r, o_grp_heads * self.head_dim),
            dtype=torch.int8,
            device=self.device,
        )
        self._attn_o_sc_buf = torch.zeros(
            (n_o_groups_local, max_r), dtype=torch.float32, device=self.device
        )
        local_o_lora_dim = (
            self.o_lora_rank * (self.o_groups // self.tp_size)
            if self.tp_size < self.o_groups
            else self.o_lora_rank
        )
        self.o_lora_buf = torch.zeros(
            (max_r, local_o_lora_dim), dtype=torch.bfloat16, device=self.device
        )
        self._wo_a_grp_bufs: tuple[torch.Tensor, ...] | None = (
            tuple(
                torch.zeros((max_r, self.o_lora_rank), dtype=torch.bfloat16, device=self.device)
                for _ in range(self.o_groups // self.tp_size)
            )
            if self.tp_size < self.o_groups
            else None
        )
        self.sub_local_buf = torch.zeros(
            (max_r, self.hidden_size), dtype=torch.bfloat16, device=self.device
        )
        self.sub_red_buf = torch.zeros(
            (max_r, self.hidden_size), dtype=torch.bfloat16, device=self.device
        )
        # Skip eager allocation of legacy non-MegaMoE DP MoE scratch (~440-880 MiB/die)
        # when native MegaMoE owns the hot path; allocate lazily only if fallback is entered.
        self._dp_max_r: int = dp_max_r
        alloc_legacy_dp_moe = self.use_dp_attn and not (
            self._mega_moe_enabled and not self._cube_moe_enabled
        )
        self.moe_x_all_buf = (
            torch.zeros((dp_max_r, self.hidden_size), dtype=torch.bfloat16, device=self.device)
            if alloc_legacy_dp_moe
            else None
        )
        self.moe_local_all_buf = (
            torch.zeros((dp_max_r, self.hidden_size), dtype=torch.bfloat16, device=self.device)
            if alloc_legacy_dp_moe
            else None
        )
        self.moe_red_all_buf = (
            torch.zeros((dp_max_r, self.hidden_size), dtype=torch.bfloat16, device=self.device)
            if alloc_legacy_dp_moe
            else None
        )
        from xengine_worker.ascend_config import mxfp8_router_packed_bytes

        dp_packed_cols = mxfp8_router_packed_bytes(self.hidden_size, self.num_experts_per_tok)
        use_dp_packed = (
            alloc_legacy_dp_moe and self._gmm_mxfp4_enabled and (self.hidden_size % 64) == 0
        )
        self._moe_dp_packed_loc_buf = (
            torch.zeros(
                (dp_max_r // max(self.dp_size, 1), dp_packed_cols),
                dtype=torch.int8,
                device=self.device,
            )
            if use_dp_packed
            else None
        )
        self._moe_dp_packed_all_buf = (
            torch.zeros((dp_max_r, dp_packed_cols), dtype=torch.int8, device=self.device)
            if use_dp_packed
            else None
        )
        self._moe_pre_x_fp8_buf: torch.Tensor | None = (
            torch.zeros((dp_max_r, self.hidden_size), dtype=torch.int8, device=self.device)
            if use_dp_packed
            else None
        )
        self._moe_pre_x_sf_buf: torch.Tensor | None = (
            torch.zeros((dp_max_r, self.hidden_size // 32), dtype=torch.int8, device=self.device)
            if use_dp_packed
            else None
        )
        self._moe_pre_topk_ids_buf: torch.Tensor | None = (
            torch.zeros((dp_max_r, self.num_experts_per_tok), dtype=torch.int32, device=self.device)
            if use_dp_packed
            else None
        )
        self._moe_pre_topk_w_buf: torch.Tensor | None = (
            torch.zeros(
                (dp_max_r, self.num_experts_per_tok), dtype=torch.float32, device=self.device
            )
            if use_dp_packed
            else None
        )
        use_hier_dp_bufs = (
            use_dp_packed
            and self.dp_size == 2
            and self.tp_size == 4
            and (self.hidden_size % 1024) == 0
        )
        loc_max_r = dp_max_r // max(self.dp_size, 1)
        hier_q_bytes = (loc_max_r * dp_packed_cols + 3) // 4
        hier_e_q = (loc_max_r * self.hidden_size + 3) // 4
        self._moe_hier_dp_send_buf: torch.Tensor | None = (
            torch.zeros((hier_q_bytes,), dtype=torch.int8, device=self.device)
            if use_hier_dp_bufs
            else None
        )
        self._moe_hier_dp_recv_buf: torch.Tensor | None = (
            torch.zeros((2 * hier_q_bytes,), dtype=torch.int8, device=self.device)
            if use_hier_dp_bufs
            else None
        )
        self._moe_hier_tp_send_buf: torch.Tensor | None = (
            torch.zeros((hier_q_bytes,), dtype=torch.int8, device=self.device)
            if use_hier_dp_bufs
            else None
        )
        self._moe_hier_rs_tp_buf: torch.Tensor | None = (
            torch.zeros((2 * hier_e_q,), dtype=torch.bfloat16, device=self.device)
            if use_hier_dp_bufs
            else None
        )
        self._moe_hier_rs_dp_buf: torch.Tensor | None = (
            torch.zeros((hier_e_q,), dtype=torch.bfloat16, device=self.device)
            if use_hier_dp_bufs
            else None
        )
        self.engram_tok_all_buf = (
            torch.zeros(dp_max_r, dtype=torch.int32, device=self.device)
            if (self.use_dp_attn and self.has_engram)
            else None
        )
        self.engram_lb_all_buf = (
            torch.full((self.max_seqs * self.dp_size, 3), -1, dtype=torch.int32, device=self.device)
            if (self.use_dp_attn and self.has_engram)
            else None
        )
        self.engram_seq_all_i32 = (
            torch.zeros(dp_max_r, dtype=torch.int32, device=self.device)
            if (self.use_dp_attn and self.has_engram)
            else None
        )
        self.engram_rel_all_i32 = (
            torch.zeros(dp_max_r, dtype=torch.int32, device=self.device)
            if (self.use_dp_attn and self.has_engram)
            else None
        )
        self.final_hidden_buf = torch.zeros(
            (max_r, self.hidden_size), dtype=torch.bfloat16, device=self.device
        )
        self.logits_buf = torch.zeros(
            (max_r, self.vocab_per_rank), dtype=torch.bfloat16, device=self.device
        )

        # Split-K scratch for 48-core Ascend C sparse MLA decode + static FIA KV gather buffer
        self.mla_part_o = torch.zeros(
            (48, 8, self.head_dim), dtype=torch.float32, device=self.device
        )
        self.mla_part_m = torch.zeros((48, 8), dtype=torch.float32, device=self.device)
        self.mla_part_l = torch.zeros((48, 8), dtype=torch.float32, device=self.device)
        self.qkv_in_buf = torch.empty(
            (max_r, self.q_lora_rank + self.head_dim), dtype=torch.bfloat16, device=self.device
        )
        # Parallel aux stream for Shared Expert overlap + static MoE y_pad workspace
        self._aux_stream = (
            torch.npu.Stream(device=self.device) if self.device.type == "npu" else None
        )
        self._aux_ev_start = torch.npu.Event() if self.device.type == "npu" else None
        self._aux_ev_done = torch.npu.Event() if self.device.type == "npu" else None
        self._aiv_cores = ascend_ops.get_npu_vector_core_num() if self.device.type == "npu" else 0
        # Lock-free 2-stage Split-N mHC (gemv_part + sinkhorn_finalize) has zero cross-block
        # spin-wait and is deadlock-free under NPUGraph against MIX-24 (N=4608) on both 40-AIV
        # and 48-AIV chips. Vertical-acc 2-stage wins through M=20 (<=40 AIVs) and splits=1
        # beats Cube through M=40 (always leaving >=8 AIVs free) on 48-AIV; 40-AIV uses M<=24.
        default_aiv_cap = 48 if self._aiv_cores >= 56 else (40 if self._aiv_cores >= 48 else 24)
        self._aux_mhc_aiv_max_rows = (
            min(self.ascend_cfg.aux_aiv_cap, max(8, self._aiv_cores - 8))
            if self.ascend_cfg.aux_aiv_cap is not None and self._aiv_cores > 0
            else (
                self.ascend_cfg.aux_aiv_cap
                if self.ascend_cfg.aux_aiv_cap is not None
                else default_aiv_cap
            )
        )
        self._aux_mhc_allow_split = True
        self.shared_out_buf = torch.empty(
            (max_r, self.hidden_size), dtype=torch.bfloat16, device=self.device
        )
        self._moe_y_pad_buf = (
            torch.zeros(
                (dp_max_r * self.num_experts_per_tok + 1, self.hidden_size),
                dtype=torch.bfloat16,
                device=self.device,
            )
            if not (self._mega_moe_enabled and not self._cube_moe_enabled)
            else None
        )
        max_w_ext = 128 + max(self.num_spec_tokens, 256)
        self._w_offs_ext = torch.arange(max_w_ext, dtype=torch.int32, device=self.device)
        # Pre-allocate static KV gather workspace (covers seq-shared & per-row graph buckets;
        # ~82 MiB for 81,920 slots x 512 BF16) to avoid dynamic FIA gather allocations.
        gather_cap = max(81920, self.max_seqs * (max_w_ext + self.index_topk))
        self._mla_gather_kv_buf = torch.empty(
            (gather_cap, self.head_dim), dtype=torch.bfloat16, device=self.device
        )
        self._mla_per_row_valid_i8 = torch.empty(
            (max(81920, 128 * (128 + max(self.index_topk, 640))),),
            dtype=torch.int8,
            device=self.device,
        )
        _ext_mix = (
            ascend_ops.get_ascend_ops_extension() if self.ascend_cfg.enable_ascendc_ops else None
        )
        self._mix_mla_enabled: bool = (
            self.ascend_cfg.enable_mix_mla
            and _ext_mix is not None
            and _ext_mix.has_mix_seq_shared_mla()
            and self.head_dim == 512
        )
        self._mix_sparse_prefill_enabled: bool = (
            self.ascend_cfg.enable_mix_sparse_prefill
            and _ext_mix is not None
            and _ext_mix.has_mix_sparse_prefill_mla()
            and self.head_dim == 512
        )
        self._indexer_topk_enabled: bool = (
            self.ascend_cfg.enable_indexer_topk
            and _ext_mix is not None
            and _ext_mix.has_indexer_topk_slots()
            and _ext_mix.has_indexer_relu_wsum()
            and self.index_topk <= 512
        )
        mix_ws_bytes = (
            max(
                64 * 1024 * 1024,
                ascend_ops.mix_seq_shared_mla_ws_bytes(max(self.max_seqs, 1), 640),
                ascend_ops.mix_sparse_prefill_mla_ws_bytes(min(self.local_heads, 64), 640),
            )
            if (self._mix_mla_enabled or self._mix_sparse_prefill_enabled)
            else 0
        )
        self._mla_mix_ws_buf: torch.Tensor | None = (
            torch.empty((mix_ws_bytes,), dtype=torch.uint8, device=self.device)
            if mix_ws_bytes > 0
            else None
        )

        # Device-resident & host-mirrored decode token / 3-token lookback state
        # (`STEP_FLAG_DEVICE_TOKENS` for depth-1 overlap with Rust master)
        self.slot_last_tok_npu = torch.zeros(self.max_seqs, dtype=torch.int32, device=self.device)
        self.slot_lb_npu = torch.full((self.max_seqs, 3), -1, dtype=torch.int32, device=self.device)
        self.next_lb_npu = torch.full((self.max_seqs, 3), -1, dtype=torch.int32, device=self.device)
        self.slots_npu = torch.zeros(self.max_seqs, dtype=torch.int64, device=self.device)
        self._slot_last_tok_cpu = np.zeros(self.max_seqs, dtype=np.int32)
        self._slot_lb_cpu = np.full((self.max_seqs, 3), -1, dtype=np.int32)
        self._has_cpu_engram = any(
            lw.engram is not None and lw.engram.embed_weight_u8.device.type == "cpu"
            for lw in self.layers
        )
        self._cpu_engram_layers: tuple[Any, ...] = (
            tuple(
                lw.engram
                for lw in self.layers
                if lw.engram is not None and lw.engram.embed_weight_u8.device.type == "cpu"
            )
            if self._has_cpu_engram and not self.use_dp_attn
            else ()
        )
        self._cpu_engram_staged_npu: dict[int, torch.Tensor] = {
            eng.layer_hash_idx: torch.zeros(
                (self._local_max_r, 6144), dtype=torch.bfloat16, device=self.device
            )
            for eng in self._cpu_engram_layers
        }
        _pin_cpu_engram = self.device.type == "npu"
        self._cpu_engram_h2d_cpu: list[dict[int, torch.Tensor]] = [
            {
                eng.layer_hash_idx: torch.zeros(
                    (self._local_max_r, 6144),
                    dtype=torch.bfloat16,
                    pin_memory=_pin_cpu_engram,
                )
                for eng in self._cpu_engram_layers
            }
            for _ in range(2)
        ]
        if self._cpu_engram_layers:
            for eng in self._cpu_engram_layers:
                ascend_ops.warmup_cpu_engram_fast_path(code_is_int8=eng.code_is_int8)
        self._prev_launched_parity: int = -1
        self._prev_sample_slots: list[int] = []

        # Static host staging tensors for CPU-resident Engram lookup (zero NPU->CPU sync!)
        self._last_tok_cpu: torch.Tensor | None = None
        self._last_lb_cpu: torch.Tensor | None = None
        self._last_seq_ids_cpu: torch.Tensor | None = None
        self._last_rel_pos_cpu: torch.Tensor | None = None

        # Output double-buffered device/CPU staging for pipelined launch()/finish()
        self.dp_out_tokens_local = [
            torch.zeros((max_r, 2), dtype=torch.int32, device=self.device) for _ in range(2)
        ]
        self.dp_out_logprobs_local = [
            torch.zeros((max_r, 2), dtype=torch.int32, device=self.device) for _ in range(2)
        ]
        self.dp_out_packed_local = [
            torch.zeros((max_r, 4), dtype=torch.int32, device=self.device) for _ in range(2)
        ]
        self.dp_out_packed_all = [
            torch.zeros((dp_max_r, 4), dtype=torch.int32, device=self.device) for _ in range(2)
        ]
        self.out_tokens_npu = [
            torch.zeros((dp_max_r, 2), dtype=torch.int32, device=self.device) for _ in range(2)
        ]
        self.out_logprobs_npu = [
            torch.zeros((dp_max_r, 2), dtype=torch.int32, device=self.device) for _ in range(2)
        ]
        self.out_io_cpu_tokens = [
            torch.zeros((dp_max_r, 2), dtype=torch.int32, pin_memory=True) for _ in range(2)
        ]
        self.out_io_cpu_logprobs = [
            torch.zeros((dp_max_r, 2), dtype=torch.int32, pin_memory=True) for _ in range(2)
        ]
        self._step_parity: int = 0
        self._captured_buckets: tuple[int, ...] = ()
        self._captured_verify_buckets: tuple[int, ...] = ()

        # Parity-double-buffered stochastic sampling & repetition-penalty staging buffers
        # so depth-1 runahead (`STEP_FLAG_NEXT_PREPUBLISHED`) never overwrites step t's
        # host/device sampling tensors while eager or graph decode step t is in flight.
        self._temp_cpu = [
            torch.zeros(max_r, dtype=torch.float32, pin_memory=True) for _ in range(2)
        ]
        self._top_p_cpu = [
            torch.ones(max_r, dtype=torch.float32, pin_memory=True) for _ in range(2)
        ]
        self._top_k_cpu = [torch.zeros(max_r, dtype=torch.int32, pin_memory=True) for _ in range(2)]
        self._seed_cpu = [torch.zeros(max_r, dtype=torch.int64, pin_memory=True) for _ in range(2)]
        self._temp_npu = [
            torch.zeros(max_r, dtype=torch.float32, device=self.device) for _ in range(2)
        ]
        self._top_p_npu = [
            torch.ones(max_r, dtype=torch.float32, device=self.device) for _ in range(2)
        ]
        self._top_k_npu = [
            torch.zeros(max_r, dtype=torch.int32, device=self.device) for _ in range(2)
        ]
        self._seed_npu = [
            torch.zeros(max_r, dtype=torch.int64, device=self.device) for _ in range(2)
        ]
        self._temp_np = [t.numpy() for t in self._temp_cpu]
        self._top_p_np = [t.numpy() for t in self._top_p_cpu]
        self._top_k_np = [t.numpy() for t in self._top_k_cpu]
        self._seed_np = [t.numpy() for t in self._seed_cpu]
        self._pen_slots_cpu = [
            torch.zeros(max_r, dtype=torch.int64, pin_memory=True) for _ in range(2)
        ]
        self._pen_pres_cpu = [
            torch.zeros(max_r, dtype=torch.float32, pin_memory=True) for _ in range(2)
        ]
        self._pen_freq_cpu = [
            torch.zeros(max_r, dtype=torch.float32, pin_memory=True) for _ in range(2)
        ]
        self._pen_reset_cpu = [
            torch.zeros(max_r, dtype=torch.uint8, pin_memory=True) for _ in range(2)
        ]
        self._pen_slots_npu = [
            torch.zeros(max_r, dtype=torch.int64, device=self.device) for _ in range(2)
        ]
        self._pen_pres_npu = [
            torch.zeros(max_r, dtype=torch.float32, device=self.device) for _ in range(2)
        ]
        self._pen_freq_npu = [
            torch.zeros(max_r, dtype=torch.float32, device=self.device) for _ in range(2)
        ]
        self._pen_reset_npu = [
            torch.zeros(max_r, dtype=torch.uint8, device=self.device) for _ in range(2)
        ]
        self._pen_slots_np = [t.numpy() for t in self._pen_slots_cpu]
        self._pen_pres_np = [t.numpy() for t in self._pen_pres_cpu]
        self._pen_freq_np = [t.numpy() for t in self._pen_freq_cpu]
        self._pen_reset_np = [t.numpy() for t in self._pen_reset_cpu]

        # Double-buffered pinned CPU staging buffers for async non_blocking=True H2D copies.
        # Prevents use-after-free when depth-1 runahead queues step t+1 H2D DMA behind
        # step t's NPUGraph replay before temporary numpy arrays would be garbage-collected.
        self._h2d_slots_cpu = [
            torch.zeros(self.max_seqs, dtype=torch.int64, pin_memory=True) for _ in range(2)
        ]
        self._h2d_tok_cpu = [
            torch.zeros(max_r, dtype=torch.int32, pin_memory=True) for _ in range(2)
        ]
        self._h2d_pos_cpu = [
            torch.zeros(max_r, dtype=torch.int32, pin_memory=True) for _ in range(2)
        ]
        self._h2d_row_seq_cpu = [
            torch.zeros(max_r, dtype=torch.int64, pin_memory=True) for _ in range(2)
        ]
        self._h2d_row_rel_cpu = [
            torch.zeros(max_r, dtype=torch.int64, pin_memory=True) for _ in range(2)
        ]
        self._h2d_row_comp_cpu = [
            torch.zeros(max_r, dtype=torch.int64, pin_memory=True) for _ in range(2)
        ]
        self._h2d_swa_write_cpu = [
            torch.zeros(max_r, dtype=torch.int64, pin_memory=True) for _ in range(2)
        ]
        self._h2d_mla_write_cpu = [
            torch.zeros(max_r, dtype=torch.int64, pin_memory=True) for _ in range(2)
        ]
        self._h2d_swa_bt_cpu = [
            torch.zeros((self.max_seqs, self.bt_width), dtype=torch.int32, pin_memory=True)
            for _ in range(2)
        ]
        self._h2d_mla_bt_cpu = [
            torch.zeros((self.max_seqs, self.bt_width), dtype=torch.int32, pin_memory=True)
            for _ in range(2)
        ]
        self._h2d_lb_cpu = [
            torch.zeros((self.max_seqs, 3), dtype=torch.int32, pin_memory=True) for _ in range(2)
        ]
        self._h2d_slot_lb_cpu = [
            torch.zeros((self.max_seqs, 3), dtype=torch.int32, pin_memory=True) for _ in range(2)
        ]
        self._h2d_sample_idx_cpu = [
            torch.zeros(max_r, dtype=torch.int64, pin_memory=True) for _ in range(2)
        ]
        self._h2d_samp_slots_cpu = [
            torch.zeros(max_r, dtype=torch.int64, pin_memory=True) for _ in range(2)
        ]
        self._sample_idx_npu = torch.zeros(max_r, dtype=torch.int64, device=self.device)
        self._samp_slots_npu = torch.zeros(max_r, dtype=torch.int64, device=self.device)
