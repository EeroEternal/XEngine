# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""40-layer backbone forward driver for DeepSeekV41AscendStepRunner."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from xengine_worker.kernels_ascend import dsv41_ascend_ops as ascend_ops
from xengine_worker.multimodal import merge_deepseek_multimodal_prefill

from xengine_worker.models._deepseek_v41_ascend.backbone_moe_tail import _DeepSeekV41BackboneMoeTailMixin

class _DeepSeekV41BackboneMixin(_DeepSeekV41BackboneMoeTailMixin):
    def _forward_backbone(
        self,
        *,
        rows: int,
        num_seqs: int = 0,
        max_seq_len_bound: int = 128,
        uniform_width: int = 1,
        qsl_np: np.ndarray | None = None,
        pos_np: np.ndarray | None = None,
        slot_np: np.ndarray | None = None,
        is_multimodal: bool = False,
        mixed_spec: tuple[int, int, int, int] | None = None,
        allow_flash_on_demand: bool = False,
    ) -> torch.Tensor:
        """Run all 40 DeepSeek-V4.1-Flash layers on Ascend 910C and return `final_hidden`."""
        from xengine_worker.kernels_ascend.dsv41_ascend_ops import ext_and_gemm as _gemm_mod

        _prev_rawops_gemm = _gemm_mod._RAWOPS_GEMM_ACTIVE
        _gemm_mod._RAWOPS_GEMM_ACTIVE = qsl_np is None
        try:
            return self._forward_backbone_impl(
                rows=rows,
                num_seqs=num_seqs,
                max_seq_len_bound=max_seq_len_bound,
                uniform_width=uniform_width,
                qsl_np=qsl_np,
                pos_np=pos_np,
                slot_np=slot_np,
                is_multimodal=is_multimodal,
                mixed_spec=mixed_spec,
                allow_flash_on_demand=allow_flash_on_demand,
            )
        finally:
            _gemm_mod._RAWOPS_GEMM_ACTIVE = _prev_rawops_gemm

    def _forward_backbone_impl(
        self,
        *,
        rows: int,
        num_seqs: int = 0,
        max_seq_len_bound: int = 128,
        uniform_width: int = 1,
        qsl_np: np.ndarray | None = None,
        pos_np: np.ndarray | None = None,
        slot_np: np.ndarray | None = None,
        is_multimodal: bool = False,
        mixed_spec: tuple[int, int, int, int] | None = None,
        allow_flash_on_demand: bool = False,
    ) -> torch.Tensor:
        eff_num_seqs = rows if num_seqs <= 0 else num_seqs
        if self.use_dp_attn and self.has_engram and not self._has_cpu_engram:
            assert (
                self.engram_tok_all_buf is not None
                and self.engram_lb_all_buf is not None
                and self.engram_seq_all_i32 is not None
                and self.engram_rel_all_i32 is not None
            )
            self.dp_comm.all_gather_i32(
                self.token_ids_npu[:rows], output=self.engram_tok_all_buf[: self.dp_size * rows]
            )
            self.dp_comm.all_gather_i32(
                self.lookback_npu[:eff_num_seqs],
                output=self.engram_lb_all_buf[: self.dp_size * eff_num_seqs],
            )
            local_seq_i32 = (self.row_seq_ids_npu[:rows] + self.dp_rank * eff_num_seqs).to(
                torch.int32
            )
            self.dp_comm.all_gather_i32(
                local_seq_i32, output=self.engram_seq_all_i32[: self.dp_size * rows]
            )
            self.dp_comm.all_gather_i32(
                self.row_rel_pos_npu[:rows].to(torch.int32),
                output=self.engram_rel_all_i32[: self.dp_size * rows],
            )
        from xengine_worker.kernels_ascend.triton_mhc import is_triton_mhc_available

        _has_triton_mhc = is_triton_mhc_available()
        sp_m_cand = (rows + self.tp_size - 1) // self.tp_size
        sp_pad_cand = sp_m_cand * self.tp_size
        use_sp8_ep8 = (
            self._ep8_sp_moe_enabled
            and _has_triton_mhc
            and rows >= self.ascend_cfg.ep8_sp_moe_min_rows
            and self._mm_x_pad_buf is not None
            and self._mm_out_ag_buf is not None
            and self._ep8_sp_packed_dp2_buf is not None
            and sp_pad_cand <= int(self._mm_out_ag_buf.shape[0])
            and bool(self.layers)
            and self.layers[0].shared_w13_sp_bf16 is not None
            and self.layers[0].shared_w2_sp_bf16 is not None
            and self.layers[0].experts_w13_mxfp4_nz is not None
            and self.layers[0].experts_w2_mxfp4_nz is not None
            and (
                sp_m_cand * self.dp_size * int(self._ep8_sp_packed_dp2_buf.shape[1])
                <= int(self._ep8_sp_packed_dp2_buf.numel())
            )
        )
        use_sp8 = (
            (
                use_sp8_ep8
                or self._cube_moe_enabled
                or (
                    self._mega_moe_enabled
                    and self._mega_moe_op is not None
                    and self._mega_moe_sym_buf is not None
                )
            )
            and self.tp_size > 1
            and self._mm_x_pad_buf is not None
            and self._mm_out_ag_buf is not None
        )
        m_chunk = (rows + self.tp_size - 1) // self.tp_size if use_sp8 else rows
        pad_rows = m_chunk * self.tp_size if use_sp8 else rows
        tok_beg = self.tp_rank * m_chunk if use_sp8 else 0
        tok_end = tok_beg + m_chunk if use_sp8 else rows
        valid_sp = max(0, min(rows, tok_end) - tok_beg) if use_sp8 else rows
        mhc_rows = m_chunk if use_sp8 else rows

        raw_toks = self.token_ids_npu[:rows]
        toks_i64 = raw_toks.to(torch.int64).clamp(min=0, max=self.vocab_size - 1)
        emb = F.embedding(toks_i64, self.embed_weight)
        is_image_mask: torch.Tensor | None = None
        if (
            is_multimodal
            and self.image_token_id >= 0
            and qsl_np is not None
            and slot_np is not None
            and pos_np is not None
        ):
            if self._slot_mm_states:
                merge_deepseek_multimodal_prefill(
                    slot_states=self._slot_mm_states,
                    emb=emb,
                    q_start_np=qsl_np,
                    slot_np=slot_np,
                    pos_np=pos_np,
                )
            is_image_mask = raw_toks == self.image_token_id
        if use_sp8:
            if valid_sp > 0:
                self.h_stream_buf[0][:valid_sp].copy_(
                    emb[tok_beg : tok_beg + valid_sp]
                    .unsqueeze(1)
                    .expand(valid_sp, self.hc_mult, self.hidden_size)
                )
            if valid_sp < m_chunk:
                self.h_stream_buf[0][valid_sp:m_chunk].zero_()
            self.pre_mix_buf[0][:m_chunk].zero_()
            self.pre_mix_buf[0][:m_chunk, 0] = 1.0
        else:
            self.h_stream_buf[0][:rows].copy_(
                emb.unsqueeze(1).expand(rows, self.hc_mult, self.hidden_size)
            )
            self.pre_mix_buf[0][:rows].zero_()
            self.pre_mix_buf[0][:rows, 0] = 1.0

        pos_i32 = self.positions_npu[:rows]
        swa_write_base = self.swa_write_slots_npu[:rows]
        use_ascendc = self.ascend_cfg.enable_ascendc_ops
        attn_backend = self._sparse_attn_backend
        moe_backend = self.ascend_cfg.moe_backend
        candidates_mask: torch.Tensor | None = None

        # Pre-gather interleaved RoPE cos/sin once per step only when Ascend C mix-MLA
        # consumes step-level BF16 cos/sin (or when Triton RoPE is unavailable).
        if (
            (use_ascendc or (rows >= 1024 and not _has_triton_mhc))
            and rows >= 48
            and self.device.type == "npu"
        ):
            pos_i64_step = pos_i32.to(torch.int64)
            swa_cos_step = self.swa_cos_interleave_npu.index_select(0, pos_i64_step).view(
                1, rows, 1, 64
            )
            swa_sin_step = self.swa_sin_interleave_npu.index_select(0, pos_i64_step).view(
                1, rows, 1, 64
            )
            swa_neg_sin_step = -swa_sin_step
            comp_cos_step = self.comp_cos_interleave_npu.index_select(0, pos_i64_step).view(
                1, rows, 1, 64
            )
            comp_sin_step = self.comp_sin_interleave_npu.index_select(0, pos_i64_step).view(
                1, rows, 1, 64
            )
            comp_neg_sin_step = -comp_sin_step
        else:
            swa_cos_step = swa_sin_step = swa_neg_sin_step = None
            comp_cos_step = comp_sin_step = comp_neg_sin_step = None

        # Precompute sequence-shared SWA slots & causal band mask once per step when
        # uniform_width > 1 (DSpark verify): gathers KV 1x/seq instead of Wx/seq and
        # scales FIA Cube M from 8 -> 8*W (bit-exact 0.0 diff, 3.3x faster at B=64!).
        def _build_seq_shared_region(
            row_beg: int, n_s: int, w_s: int
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            w_ext = 128 + w_s - 1
            r_end = row_beg + n_s * w_s
            p_2d = pos_i32[row_beg:r_end].view(n_s, w_s)
            p_b = p_2d[:, 0]
            s_ids = self.row_seq_ids_npu[row_beg:r_end:w_s]
            s_win_p = p_b[:, None] - 127 + self._w_offs_ext[:w_ext][None, :]
            s_safe_wp = s_win_p.clamp(min=0)
            s_bt_cols = max(1, int(self.swa_bt_npu.shape[1]))
            s_col_i64 = (s_safe_wp // 128).to(torch.int64)
            s_val_win = (s_win_p >= 0) & (s_col_i64 < s_bt_cols)
            s_phys = ascend_ops.gather_bt_2d(
                self.swa_bt_npu, s_ids[:, None], s_col_i64.clamp(max=s_bt_cols - 1)
            )
            s_val_swa = s_val_win & (s_phys > 0)
            s_base = (s_phys * 128 + (s_safe_wp % 128)).to(torch.int32)
            q_w = self._w_offs_ext[:w_s]
            j_ext = self._w_offs_ext[:w_ext]
            q_band = (j_ext[None, :] >= q_w[:, None]) & (j_ext[None, :] < (q_w[:, None] + 128))
            s_val_3d = s_val_swa[:, None, :] & q_band[None, :, :]
            return p_2d, s_ids, s_val_swa, s_base, s_val_3d

        use_mixed_shared = (
            mixed_spec is not None
            and self.device.type == "npu"
            and attn_backend in ("auto", "eager_bf16")
        )
        mixed_regions: list[
            tuple[
                int,
                int,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
            ]
        ] = []
        if use_mixed_shared and mixed_spec is not None:
            v_b_m, v_w_m, p_b_m, p_w_m = mixed_spec
            v_rows_m = v_b_m * v_w_m
            mixed_regions.append((0, v_rows_m, *_build_seq_shared_region(0, v_b_m, v_w_m)))
            mixed_regions.append(
                (v_rows_m, rows, *_build_seq_shared_region(v_rows_m, p_b_m, p_w_m))
            )

        use_seq_shared = (
            not use_mixed_shared
            and (uniform_width > 1 or (uniform_width == 1 and self._modelslim))
            and rows == eff_num_seqs * uniform_width
            and self.device.type == "npu"
            and attn_backend in ("auto", "eager_bf16")
        )
        if use_seq_shared:
            (
                pos_2d,
                seq_ids_1d,
                seq_valid_swa,
                seq_base_swa_slots,
                seq_swa_valid_3d,
            ) = _build_seq_shared_region(0, eff_num_seqs, uniform_width)
        else:
            pos_2d = None
            seq_ids_1d = None
            seq_valid_swa = None
            seq_base_swa_slots = None
            seq_swa_valid_3d = None
        if not use_seq_shared and not use_mixed_shared:
            win_p = pos_i32[:, None] - 127 + self._w_offs_128[None, :]
            safe_wp = win_p.clamp(min=0)
            bt_cols = max(1, int(self.swa_bt_npu.shape[1]))
            col_i64 = (safe_wp // 128).to(torch.int64)
            valid_win = (win_p >= 0) & (col_i64 < bt_cols)
            seq_ids_2d = self.row_seq_ids_npu[:rows, None]
            phys_swa_p = ascend_ops.gather_bt_2d(
                self.swa_bt_npu, seq_ids_2d, col_i64.clamp(max=bt_cols - 1)
            )
            valid_swa = valid_win & (phys_swa_p > 0)
            base_swa_win_slots = (phys_swa_p * 128 + (safe_wp % 128)).to(torch.int32)
        else:
            valid_swa = None
            base_swa_win_slots = None

        # Precompute per-sequence shared SWA slots & causal band masks for eager prefill
        # chunks (`uniform_width == 0`), avoiding O(q_len * 640) redundant per-token KV gathers
        # and skipping padded trailing rows on shorter/empty DP replicas.
        prefill_seq_specs: (
            list[tuple[int, int, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]
            | None
        ) = None
        prefill_active_end = 0
        if (
            not use_seq_shared
            and qsl_np is not None
            and pos_np is not None
            and self.device.type == "npu"
            and attn_backend in ("auto", "eager_bf16")
        ):
            specs: list[
                tuple[int, int, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
            ] = []
            all_contiguous = True
            active_end = 0
            for s_i in range(eff_num_seqs):
                s_beg = int(qsl_np[s_i])
                s_end = int(qsl_np[s_i + 1])
                if s_end <= s_beg:
                    continue
                if s_end > len(pos_np):
                    all_contiguous = False
                    break
                q_len = s_end - s_beg
                p_beg = int(pos_np[s_beg])
                p_end = int(pos_np[s_end - 1])
                if p_beg < 0 or p_end != p_beg + q_len - 1:
                    all_contiguous = False
                    break
                swa_lo = max(0, p_beg - 127)
                k_pos_t = torch.arange(swa_lo, p_end + 1, dtype=torch.int32, device=self.device)
                q_pos_t = torch.arange(p_beg, p_end + 1, dtype=torch.int32, device=self.device)
                bt_cols_pf = max(1, int(self.swa_bt_npu.shape[1]))
                k_col_i64 = (k_pos_t // 128).to(torch.int64)
                phys_p = ascend_ops.gather_bt_2d(
                    self.swa_bt_npu, s_i, k_col_i64.clamp(max=bt_cols_pf - 1)
                )
                swa_valid_1d = (k_col_i64 < bt_cols_pf) & (phys_p > 0)
                swa_base_1d = (phys_p * 128 + (k_pos_t % 128)).to(torch.int32)
                band_2d = (k_pos_t[None, :] <= q_pos_t[:, None]) & (
                    k_pos_t[None, :] > (q_pos_t[:, None] - 128)
                )
                swa_valid_3d = (band_2d & swa_valid_1d[None, :]).unsqueeze(0)
                specs.append(
                    (
                        s_i,
                        s_beg,
                        s_end,
                        swa_base_1d.unsqueeze(0),
                        swa_valid_1d.unsqueeze(0),
                        swa_valid_3d,
                        q_pos_t,
                    )
                )
                active_end = max(active_end, s_end)
            if all_contiguous:
                prefill_seq_specs = specs
                prefill_active_end = active_end

        dspark_slot_idx = 0
        next_attn_precomputed = False
        next_attn_precomputed_q = False
        final_precomputed = False
        final_h = self.final_hidden_buf[:rows]
        n_layers = len(self.layers)
        # Step-level cache keyed by compress_ratio (only 2-3 distinct values across 40 layers):
        # hoists MLA block-table lookups, valid masks, and FIA bool attn_mask out of the 40-layer loop.
        seq_shared_cr_cache: dict[
            int,
            tuple[
                bool,
                int,
                torch.Tensor | None,
                torch.Tensor | None,
                torch.Tensor,
                torch.Tensor | None,
                torch.Tensor | None,
            ],
        ] = {}
        seq_mla_safe_cache: dict[tuple[int, int], torch.Tensor] = {}
        mixed_cr_cache: dict[
            tuple[int, int],
            tuple[
                bool,
                int,
                torch.Tensor | None,
                torch.Tensor | None,
                torch.Tensor,
                torch.Tensor | None,
                torch.Tensor | None,
                torch.Tensor | None,
            ],
        ] = {}
        mixed_mla_safe_cache: dict[tuple[int, int, int], torch.Tensor] = {}
        prefill_cr_cache: dict[
            int,
            tuple[
                bool,
                list[
                    tuple[
                        int,
                        int,
                        torch.Tensor,
                        torch.Tensor,
                        torch.Tensor,
                        torch.Tensor | None,
                        torch.Tensor | None,
                        torch.Tensor,
                        torch.Tensor | None,
                        torch.Tensor | None,
                    ]
                ],
                tuple[
                    int,
                    int,
                    bool,
                    bool,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor | None,
                    torch.Tensor | None,
                    torch.Tensor,
                ]
                | None,
            ],
        ] = {}
        pf_mla_safe_cache: dict[tuple[int, int], torch.Tensor] = {}
        idx_k_seq_cache: dict[tuple[int, int, int], torch.Tensor] = {}
        zero_i32_scalar = torch.zeros((), dtype=torch.int32, device=self.device)
        minus_one_i32_scalar = torch.full((), -1, dtype=torch.int32, device=self.device)
        zero_i64_scalar = torch.zeros((), dtype=torch.int64, device=self.device)
        zero_f32_scalar = torch.zeros((), dtype=torch.float32, device=self.device)
        neg_inf_f32_scalar = torch.full((), -1.0e30, dtype=torch.float32, device=self.device)
        seq_swa_rel_i32 = (
            torch.where(seq_valid_swa, seq_base_swa_slots, minus_one_i32_scalar)
            if use_seq_shared and seq_valid_swa is not None and seq_base_swa_slots is not None
            else None
        )
        _is_idle_dp_prefill = bool(pos_np is not None and len(pos_np) == 0 and uniform_width == 0)
        _all_topk_valid_prefill = bool(
            pos_np is not None and len(pos_np) == rows and rows >= 256 and int(pos_np.min()) >= 1536
        )
        base_swa_topk: torch.Tensor | None = (
            torch.where(valid_swa, base_swa_win_slots, minus_one_i32_scalar)
            if valid_swa is not None and base_swa_win_slots is not None
            else None
        )
        mixed_swa_rel_list = [
            torch.where(r_v_swa, r_b_swa, minus_one_i32_scalar)
            for (_, _, _, _, r_v_swa, r_b_swa, _) in mixed_regions
        ]
        mixed_buf_slices: list[torch.Tensor] = []
        if use_mixed_shared and mixed_regions and self._mla_gather_kv_buf is not None:
            for r_idx, (_, _, _, _, r_v_swa, _, _) in enumerate(mixed_regions):
                r_cap = int(r_v_swa.shape[0]) * (int(r_v_swa.shape[1]) + self.index_topk)
                if r_idx == 0 and r_cap <= int(self._mla_gather_kv_buf.shape[0]):
                    mixed_buf_slices.append(self._mla_gather_kv_buf)
                else:
                    mixed_buf_slices.append(
                        torch.empty(
                            (r_cap, 1, self.head_dim),
                            dtype=self._mla_gather_kv_buf.dtype,
                            device=self.device,
                        )
                    )
        live_mixed_mla_keys: list[tuple[int, int] | None] = [None] * len(mixed_regions)
        live_mla_buf_key: tuple[str, int, int, int, int] | None = None
        mla_topk_epoch: int = 0
        has_aux_stream = (
            self._aux_stream is not None
            and self._aux_ev_start is not None
            and self._aux_ev_done is not None
        )
        # Attention mHC Sinkhorn runs on _aux_stream strictly between tp_comm.all_gather_bf16
        # and tp_comm.reduce_scatter_bf16/all_reduce_bf16, so it never overlaps 40-AIV HCCS P2P.
        can_aux_overlap_attn = has_aux_stream
        # FFN mHC Sinkhorn overlaps with shared_experts on _aux_stream and joins before
        # MegaMoE / CubeMoE (zero cross-die Cube contention during routed MoE).
        # Restrict CubeMoE overlap to graph-captured steps on >=48-AIV chips (910C)
        # to avoid eager-prefill event overhead and 40-AIV contention on 910B4.
        can_aux_overlap_ffn = has_aux_stream and (
            not self._cube_moe_enabled or (qsl_np is None and self._aiv_cores >= 48)
        )
        # Hoist SP8 trailing pad-zeroing, partial-rank router mask, and MegaMoE x_active_mask
        if use_sp8 and rows < pad_rows:
            assert self._mm_x_pad_buf is not None
            self._mm_x_pad_buf[rows:pad_rows].zero_()
        sp_tok_mask: torch.Tensor | None = None
        sp_active_mask_i8: torch.Tensor | None = None
        if use_sp8:
            if rows < pad_rows and tok_beg < rows and tok_end > rows:
                act_bool = torch.arange(m_chunk, dtype=torch.int32, device=self.device) < (
                    rows - tok_beg
                )
                sp_tok_mask = act_bool.to(torch.float32).unsqueeze(-1)
            if not self._cube_moe_enabled and self._mega_active_mask_npu is not None:
                sp_active_mask_i8 = self._mega_active_mask_npu[:m_chunk]
            elif rows < pad_rows:
                if tok_beg >= rows:
                    sp_active_mask_i8 = torch.zeros(m_chunk, dtype=torch.int8, device=self.device)
                elif tok_end > rows:
                    sp_active_mask_i8 = (
                        torch.arange(m_chunk, dtype=torch.int32, device=self.device)
                        < (rows - tok_beg)
                    ).to(torch.int8)
                else:
                    sp_active_mask_i8 = torch.ones(m_chunk, dtype=torch.int8, device=self.device)
        # Hoist cr=2 compressor index/mask tensors once per step (shared across all cr=2 layers)
        comp_cr2_ctx = None
        if (
            self.has_mla_compressor
            and self.comp_even_state is not None
            and rows > 0
            and (mixed_spec is not None or uniform_width >= 1 or qsl_np is not None)
        ):
            mla_pages_step = self.mla_write_pages_npu[:rows]
            hot_mla_pages_step = self._remap_mla_pages_npu(mla_pages_step)
            valid_wr_step = mla_pages_step > 0
            c_slots_step = self.row_comp_slots_npu[:rows]
            ring_idx_step = ((pos_i32 // 2) & 7).to(torch.int64)
            is_even_step = ((pos_i32 & 1) == 0) & valid_wr_step
            is_odd_step = ((pos_i32 & 1) == 1) & valid_wr_step
            group_pos_step = (pos_i32 - 1).clamp(min=0)
            idx_in_page_cr2 = torch.where(
                is_odd_step,
                mla_pages_step * 64 + ((group_pos_step % 128) // 2).to(torch.int64),
                zero_i64_scalar,
            )
            mla_in_page_cr2 = (
                idx_in_page_cr2
                if self.flash_offload is None
                else torch.where(
                    ((pos_i32 & 1) == 1) & (hot_mla_pages_step > 0),
                    hot_mla_pages_step * 64 + ((group_pos_step % 128) // 2).to(torch.int64),
                    zero_i64_scalar,
                )
            )
            if mixed_spec is not None:
                v_b_m, v_w_m, p_b_m, p_w_m = mixed_spec
                v_rows_m = v_b_m * v_w_m
                prev_rows_step = (
                    torch.arange(rows, dtype=torch.int64, device=self.device) - 1
                ).clamp(min=0)
                is_seq_start_step = (self.row_rel_pos_npu[:rows] == 0).unsqueeze(-1)
                seq_max_pos_p = (
                    pos_i32[v_rows_m:]
                    .view(p_b_m, p_w_m)
                    .amax(dim=1, keepdim=True)
                    .expand(p_b_m, p_w_m)
                    .reshape(-1)
                )
                is_tail_even_p = is_even_step[v_rows_m:] & (
                    pos_i32[v_rows_m:] >= (seq_max_pos_p - 1)
                )
                is_write_even = torch.cat((is_even_step[:v_rows_m], is_tail_even_p), dim=0)
                even_cs_step = torch.where(is_write_even, c_slots_step, zero_i64_scalar)
                comp_cr2_ctx = (
                    ring_idx_step,
                    is_even_step,
                    is_odd_step,
                    group_pos_step,
                    mla_in_page_cr2,
                    idx_in_page_cr2,
                    even_cs_step,
                    None,
                    prev_rows_step,
                    is_seq_start_step,
                )
            elif 1 <= uniform_width <= 16:
                even_cs_step = torch.where(is_even_step, c_slots_step, zero_i64_scalar)
                odd_cs_step = torch.where(is_odd_step, c_slots_step, zero_i64_scalar)
                comp_cr2_ctx = (
                    ring_idx_step,
                    is_even_step,
                    is_odd_step,
                    group_pos_step,
                    mla_in_page_cr2,
                    idx_in_page_cr2,
                    even_cs_step,
                    odd_cs_step,
                    None,
                    None,
                )
            elif uniform_width > 16:
                prev_rows_step = (
                    torch.arange(rows, dtype=torch.int64, device=self.device) - 1
                ).clamp(min=0)
                is_seq_start_step = (self.row_rel_pos_npu[:rows] == 0).unsqueeze(-1)
                seq_max_pos = (
                    pos_i32.view(eff_num_seqs, uniform_width)
                    .amax(dim=1, keepdim=True)
                    .expand(eff_num_seqs, uniform_width)
                    .reshape(-1)
                )
                is_tail_even = is_even_step & (pos_i32 >= (seq_max_pos - 1))
                even_cs_step = torch.where(is_tail_even, c_slots_step, zero_i64_scalar)
                comp_cr2_ctx = (
                    ring_idx_step,
                    is_even_step,
                    is_odd_step,
                    group_pos_step,
                    mla_in_page_cr2,
                    idx_in_page_cr2,
                    even_cs_step,
                    None,
                    prev_rows_step,
                    is_seq_start_step,
                )
            elif qsl_np is not None:
                prev_rows_step = (
                    torch.arange(rows, dtype=torch.int64, device=self.device) - 1
                ).clamp(min=0)
                flags_np = np.zeros((2, rows), dtype=np.bool_)
                n_qsl_seqs = min(eff_num_seqs, max(0, len(qsl_np) - 1))
                for s_i in range(n_qsl_seqs):
                    s_beg = int(qsl_np[s_i])
                    s_end = int(qsl_np[s_i + 1])
                    if s_end > s_beg and s_beg < rows:
                        se_clamped = min(s_end, rows)
                        flags_np[0, s_beg] = True
                        flags_np[1, max(s_beg, se_clamped - 2) : se_clamped] = True
                flags_npu = torch.from_numpy(flags_np).to(device=self.device)
                is_seq_start_step = flags_npu[0].unsqueeze(-1)
                is_tail_even = is_even_step & flags_npu[1]
                even_cs_step = torch.where(is_tail_even, c_slots_step, zero_i64_scalar)
                comp_cr2_ctx = (
                    ring_idx_step,
                    is_even_step,
                    is_odd_step,
                    group_pos_step,
                    mla_in_page_cr2,
                    idx_in_page_cr2,
                    even_cs_step,
                    None,
                    prev_rows_step,
                    is_seq_start_step,
                )
        if self._flash_page_hits_npu is not None:
            self._flash_page_hits_npu.zero_()
        waited_flash_h2d = False
        for lid, lw in enumerate(self.layers):
            if not waited_flash_h2d and lw.compress_ratio > 0:
                if self.flash_offload is not None:
                    self.flash_offload.wait_h2d_on_compute_stream()
                waited_flash_h2d = True
            h_cur = self.h_stream_buf[0][:mhc_rows]
            h_mid = self.h_stream_buf[1][:mhc_rows]
            pm_cur = self.pre_mix_buf[0][:mhc_rows]
            pm_nxt = self.pre_mix_buf[1][:mhc_rows]

            if lw.engram is not None:
                self._run_engram_layer(
                    h_cur,
                    lw.engram,
                    rows=rows,
                    num_seqs=eff_num_seqs,
                    sp_slice=(tok_beg, valid_sp) if use_sp8 else None,
                    is_image_mask=is_image_mask,
                )

            if (
                self.dspark_enabled
                and self.dspark_aux_cat_buf is not None
                and lid in self.dspark_target_layers
            ):
                s_lo = dspark_slot_idx * self.hidden_size
                s_hi = s_lo + self.hidden_size
                if (
                    _has_triton_mhc
                    and self.device.type == "npu"
                    and self.hc_mult == 4
                    and (self.hidden_size % 1024) == 0
                    and h_cur.dtype == torch.bfloat16
                    and h_cur.is_contiguous()
                ):
                    from xengine_worker.kernels_ascend.triton_mhc import triton_mhc_mean4_bf16

                    triton_mhc_mean4_bf16(
                        h_cur,
                        self.dspark_aux_cat_buf[:mhc_rows],
                        col_offset=s_lo,
                    )
                else:
                    self.dspark_aux_cat_buf[:mhc_rows, s_lo:s_hi].copy_(
                        h_cur.float().mean(dim=1).to(torch.bfloat16)
                    )
                dspark_slot_idx += 1

            # --- Attention Sub-Block ---
            attn_pre = self.tmp_pre_buf[:mhc_rows]
            attn_post = self.tmp_post_buf[:mhc_rows]
            attn_comb = self.tmp_comb_buf[:mhc_rows]
            mhc_rstd = self.tmp_mhc_rstd_buf[:mhc_rows]
            mhc_proj = self.tmp_mhc_proj_buf[:mhc_rows]
            x_norm_mhc = self.normed_buf[:mhc_rows]
            use_wq_kv_q = next_attn_precomputed_q
            next_attn_precomputed_q = False
            qx_ag: torch.Tensor | None = None
            sx_ag: torch.Tensor | None = None
            x_norm: torch.Tensor | None = None
            if use_wq_kv_q:
                qx_ag = self._attn_qx_ag_buf[:pad_rows]
                sx_ag = self._attn_sx_ag_buf[:pad_rows]
                self.tp_comm.all_gather_qx_sx(
                    self._ffn_qx_buf[:mhc_rows],
                    self._ffn_sx_buf[:mhc_rows],
                    out_qx=qx_ag,
                    out_sx=sx_ag,
                )
            else:
                if not next_attn_precomputed:
                    ascend_ops.mhc_pre_rmsnorm(
                        h_cur,
                        pm_cur,
                        lw.attn_norm_weight,
                        normed_out=x_norm_mhc,
                        norm_eps=self.norm_eps,
                        rstd_out=mhc_rstd,
                    )
                if use_sp8:
                    assert self._mm_out_ag_buf is not None
                    x_norm_ag = self._mm_out_ag_buf[:pad_rows]
                    self.tp_comm.all_gather_bf16(x_norm_mhc, output=x_norm_ag)
                    x_norm = x_norm_ag[:rows]
                else:
                    x_norm = x_norm_mhc
            next_attn_precomputed = False
            if can_aux_overlap_attn:
                assert (
                    self._aux_stream is not None
                    and self._aux_ev_start is not None
                    and self._aux_ev_done is not None
                )
                cur_s = torch.npu.current_stream(self.device)
                self._aux_ev_start.record(cur_s)
                with torch.npu.stream(self._aux_stream):
                    self._aux_stream.wait_event(self._aux_ev_start)
                    ascend_ops.mhc_mixes_sinkhorn(
                        h_cur,
                        lw.hc_attn_fn_f32,
                        lw.hc_attn_scale_f32,
                        lw.hc_attn_base_f32,
                        pre_out=attn_pre,
                        post_out=attn_post,
                        comb_out=attn_comb,
                        norm_eps=self.norm_eps,
                        hc_eps=self.hc_eps,
                        sinkhorn_iters=self.hc_sinkhorn_iters,
                        rstd_in=mhc_rstd,
                        proj_out=mhc_proj,
                        hc_fn_kn_nd=lw.hc_attn_fn_kn_nd,
                        aiv_max_rows=self._aux_mhc_aiv_max_rows,
                        allow_split=self._aux_mhc_allow_split,
                    )
                    self._aux_ev_done.record(self._aux_stream)
            else:
                ascend_ops.mhc_mixes_sinkhorn(
                    h_cur,
                    lw.hc_attn_fn_f32,
                    lw.hc_attn_scale_f32,
                    lw.hc_attn_base_f32,
                    pre_out=attn_pre,
                    post_out=attn_post,
                    comb_out=attn_comb,
                    norm_eps=self.norm_eps,
                    hc_eps=self.hc_eps,
                    sinkhorn_iters=self.hc_sinkhorn_iters,
                    rstd_in=mhc_rstd,
                    proj_out=mhc_proj,
                    hc_fn_kn_nd=lw.hc_attn_fn_kn_nd,
                )

            cos_sin = self.comp_cos_sin_npu if lw.compress_ratio > 0 else self.swa_cos_sin_npu
            cos_int = (
                self.comp_cos_interleave_npu
                if lw.compress_ratio > 0
                else self.swa_cos_interleave_npu
            )
            sin_int = (
                self.comp_sin_interleave_npu
                if lw.compress_ratio > 0
                else self.swa_sin_interleave_npu
            )
            cos_step = comp_cos_step if lw.compress_ratio > 0 else swa_cos_step
            sin_step = comp_sin_step if lw.compress_ratio > 0 else swa_sin_step
            neg_sin_step = comp_neg_sin_step if lw.compress_ratio > 0 else swa_neg_sin_step
            layer_swa_base = self.swa_arena_base[lw.arena_swa_layer_idx]

            qr = self.qr_buf[:rows]
            wkv_out = self.kv_buf[:rows]
            use_wq_b_i8 = lw.wq_b_i8 is not None and lw.wq_b_i8_scale is not None
            need_qr_bf16 = (not use_wq_b_i8) or lw.compressor is not None or lw.indexer is not None
            qr_i8 = self._qr_i8_buf[:rows]
            qr_sc = self._qr_sc_buf[:rows]
            ext_attn = ascend_ops.get_ascend_ops_extension() if use_ascendc else None
            fused_qkv_done = False
            fused_qr_quant_done = False
            qkv_in: torch.Tensor | None = None
            if lw.wq_kv_i8 is not None and lw.wq_kv_i8_scale is not None:
                if use_wq_kv_q and qx_ag is not None and sx_ag is not None:
                    qkv_qx_in, qkv_sx_in = qx_ag[:rows], sx_ag[:rows]
                else:
                    assert x_norm is not None
                    qkv_qx_in, qkv_sx_in = ascend_ops.dense_dynamic_quant_i8(x_norm)
                qkv_in = ascend_ops.dense_w8a8_gemm(
                    qkv_qx_in,
                    lw.wq_kv_i8,
                    lw.wq_kv_i8_scale,
                    qkv_sx_in,
                )
            elif lw.wq_kv_mxfp8 is not None and lw.wq_kv_mxfp8_sf is not None:
                assert x_norm is not None
                qkv_in = ascend_ops.dense_mxfp8_gemm(x_norm, lw.wq_kv_mxfp8, lw.wq_kv_mxfp8_sf)
            elif lw.wq_kv_t_bf16 is not None:
                assert x_norm is not None
                qkv_in = self.qkv_in_buf[:rows]
                ascend_ops.dense_bf16_gemm(x_norm, lw.wq_kv_t_bf16, out=qkv_in)
            if qkv_in is not None:
                if ext_attn is not None and self.kv_arena.dtype == torch.bfloat16:
                    want_qr_q = use_wq_b_i8 and ext_attn.has_qkv_norm_rope_scatter_v2()
                    ext_attn.qkv_norm_rope_scatter(
                        qkv_in,
                        lw.q_norm_weight,
                        lw.kv_norm_weight,
                        cos_sin,
                        pos_i32,
                        swa_write_base,
                        qr if (need_qr_bf16 or not want_qr_q) else None,
                        self.kv_arena,
                        q_dim=self.q_lora_rank,
                        kv_dim=self.head_dim,
                        layer_swa_base=layer_swa_base,
                        eps=self.norm_eps,
                        qr_i8=qr_i8 if want_qr_q else None,
                        qr_sc=qr_sc if want_qr_q else None,
                    )
                    fused_qkv_done = True
                    fused_qr_quant_done = want_qr_q
                elif (
                    self.q_lora_rank > 0
                    and (self.q_lora_rank % 256) == 0
                    and rows >= 1
                    and self.head_dim in (128, 256, 512)
                    and self.rope_dim == 64
                    and qkv_in.is_contiguous()
                    and qr.is_contiguous()
                    and qkv_in.dtype == torch.bfloat16
                    and qr.dtype == torch.bfloat16
                ):
                    from xengine_worker.kernels_ascend.triton_mhc import (
                        is_triton_mhc_available,
                        triton_qkv_norm_rope_scatter,
                    )

                    if is_triton_mhc_available():
                        triton_qkv_norm_rope_scatter(
                            qkv_in,
                            lw.q_norm_weight,
                            lw.kv_norm_weight,
                            cos_sin,
                            pos_i32,
                            swa_write_base,
                            qr,
                            self.kv_arena,
                            layer_swa_base=layer_swa_base,
                            norm_eps=self.norm_eps,
                            kv_arena_scale=self.kv_arena_scale,
                        )
                        fused_qkv_done = True
                    else:
                        ascend_ops.rmsnorm_bf16(
                            qkv_in[:, : self.q_lora_rank],
                            lw.q_norm_weight,
                            eps=self.norm_eps,
                            out=qr,
                        )
                        ascend_ops.rmsnorm_bf16(
                            qkv_in[:, self.q_lora_rank :],
                            lw.kv_norm_weight,
                            eps=self.norm_eps,
                            out=wkv_out,
                        )
                else:
                    ascend_ops.rmsnorm_bf16(
                        qkv_in[:, : self.q_lora_rank],
                        lw.q_norm_weight,
                        eps=self.norm_eps,
                        out=qr,
                    )
                    ascend_ops.rmsnorm_bf16(
                        qkv_in[:, self.q_lora_rank :],
                        lw.kv_norm_weight,
                        eps=self.norm_eps,
                        out=wkv_out,
                    )
            else:
                assert x_norm is not None
                torch.matmul(x_norm, lw.wq_a_bf16.t(), out=qr)
                ascend_ops.rmsnorm_bf16(qr, lw.q_norm_weight, eps=self.norm_eps, out=qr)

            if lw.compressor is not None or lw.indexer is not None:
                candidates_mask = self._run_compressor_and_indexer(
                    lw,
                    x_norm,
                    qr,
                    rows=rows,
                    num_seqs=eff_num_seqs,
                    max_seq_len_bound=max_seq_len_bound,
                    uniform_width=uniform_width,
                    qsl_np=qsl_np,
                    candidates_mask=candidates_mask,
                    mixed_spec=mixed_spec,
                    skip_topk_fill=(use_seq_shared or use_mixed_shared),
                    comp_cr2_ctx=comp_cr2_ctx if lw.compress_ratio == 2 else None,
                    allow_flash_on_demand=allow_flash_on_demand,
                    qx_in=qx_ag[:rows] if qx_ag is not None else None,
                    sx_in=sx_ag[:rows] if sx_ag is not None else None,
                    idx_k_seq_cache=idx_k_seq_cache,
                )
                if lw.indexer is not None:
                    mla_topk_epoch += 1

            if not fused_qkv_done:
                if lw.wq_kv_t_bf16 is None and lw.wq_kv_i8 is None and lw.wq_kv_mxfp8 is None:
                    assert x_norm is not None
                    torch.matmul(x_norm, lw.wkv_bf16.t(), out=wkv_out)
                    ascend_ops.rmsnorm_bf16(
                        wkv_out, lw.kv_norm_weight, eps=self.norm_eps, out=wkv_out
                    )
                ascend_ops.apply_rope_inplace(
                    wkv_out.unsqueeze(1),
                    cos_sin,
                    pos_i32,
                    rope_dim=self.rope_dim,
                    inverse=False,
                    cos_interleave=cos_int,
                    sin_interleave=sin_int,
                    cos_step=cos_step,
                    sin_step=sin_step,
                )
                swa_slots_i64 = (layer_swa_base + swa_write_base).to(torch.int64)
                if self.kv_arena_scale is not None:
                    ascend_ops.quant_scatter_fp8_kv_rows(
                        wkv_out, swa_slots_i64, self.kv_arena, self.kv_arena_scale
                    )
                else:
                    self.kv_arena.view(-1, self.head_dim).index_copy_(0, swa_slots_i64, wkv_out)

            if use_wq_b_i8 and lw.wq_b_i8 is not None and lw.wq_b_i8_scale is not None:
                if not fused_qr_quant_done:
                    qr_i8_in, qr_sc_in = ascend_ops.dense_dynamic_quant_i8(qr)
                else:
                    qr_i8_in, qr_sc_in = qr_i8, qr_sc
                q_out = ascend_ops.dense_w8a8_gemm(
                    qr_i8_in,
                    lw.wq_b_i8,
                    lw.wq_b_i8_scale,
                    qr_sc_in,
                )
                q = q_out.view(rows, self.local_heads, self.head_dim)
            elif lw.wq_b_mxfp8 is not None and lw.wq_b_mxfp8_sf is not None:
                q_flat = ascend_ops.dense_mxfp8_gemm(qr, lw.wq_b_mxfp8, lw.wq_b_mxfp8_sf)
                q = q_flat.view(rows, self.local_heads, self.head_dim)
            else:
                q_flat = self.q_buf[:rows].view(rows, -1)
                if lw.wq_b_bf16.shape[0] == self.q_lora_rank:
                    ascend_ops.dense_bf16_gemm(qr, lw.wq_b_bf16, out=q_flat)
                else:
                    ascend_ops.dense_bf16_gemm(qr, lw.wq_b_bf16.t(), out=q_flat)
                q = q_flat.view(rows, self.local_heads, self.head_dim)
            # Stage-0 batched forward Q-RoPE fusion is a net win on `mix_seq_shared_mla_v2`
            # (all-core pass before SyncAll), whereas `mix_sparse_prefill_mla` runs per-query
            # steps and is faster with the standalone 48-core `apply_rope_inplace` + fused SWA base.
            defer_q_rope = (
                use_ascendc
                and self.rope_dim == 64
                and self._mix_mla_enabled
                and self._mla_mix_ws_buf is not None
                and self.local_heads <= 16
                and ext_attn is not None
                and ext_attn.has_mix_seq_shared_mla_v2()
                and not (use_mixed_shared and mixed_regions)
                and (
                    (use_seq_shared and eff_num_seqs <= self._mix_mla_max_b)
                    or prefill_seq_specs is not None
                )
            )
            if not defer_q_rope:
                ascend_ops.apply_rope_inplace(
                    q,
                    cos_sin,
                    pos_i32,
                    rope_dim=self.rope_dim,
                    inverse=False,
                    cos_interleave=cos_int,
                    sin_interleave=sin_int,
                    cos_step=cos_step,
                    sin_step=sin_step,
                )

            attn_o = self.attn_out_buf[:rows]
            use_wo_a_i8 = lw.wo_a_i8_groups is not None
            attn_o_i8 = self._attn_o_i8_buf[:, :rows, :] if use_wo_a_i8 else None
            attn_o_sc = self._attn_o_sc_buf[:, :rows] if use_wo_a_i8 else None
            ran_seq_shared, inv_rope_done, live_mla_buf_key = self._forward_mla_shared_and_mixed(
                lw=lw,
                q=q,
                attn_o=attn_o,
                attn_o_i8=attn_o_i8,
                attn_o_sc=attn_o_sc,
                pos_i32=pos_i32,
                pos_2d=pos_2d,
                cos_sin=cos_sin,
                cos_step=cos_step,
                neg_sin_step=neg_sin_step,
                defer_q_rope=defer_q_rope,
                ext_attn=ext_attn,
                use_ascendc=use_ascendc,
                _has_triton_mhc=_has_triton_mhc,
                layer_swa_base=layer_swa_base,
                max_seq_len_bound=max_seq_len_bound,
                use_mixed_shared=use_mixed_shared,
                use_seq_shared=use_seq_shared,
                mixed_regions=mixed_regions,
                mixed_buf_slices=mixed_buf_slices,
                mixed_cr_cache=mixed_cr_cache,
                mixed_mla_safe_cache=mixed_mla_safe_cache,
                mixed_swa_rel_list=mixed_swa_rel_list,
                live_mixed_mla_keys=live_mixed_mla_keys,
                live_mla_buf_key=live_mla_buf_key,
                seq_base_swa_slots=seq_base_swa_slots,
                seq_ids_1d=seq_ids_1d,
                seq_mla_safe_cache=seq_mla_safe_cache,
                seq_shared_cr_cache=seq_shared_cr_cache,
                seq_swa_rel_i32=seq_swa_rel_i32,
                seq_swa_valid_3d=seq_swa_valid_3d,
                seq_valid_swa=seq_valid_swa,
                neg_inf_f32_scalar=neg_inf_f32_scalar,
                zero_f32_scalar=zero_f32_scalar,
                zero_i32_scalar=zero_i32_scalar,
            )
            if not ran_seq_shared:
                inv_rope_done, live_mla_buf_key = self._forward_mla_prefill_and_decode(
                    lw=lw,
                    q=q,
                    attn_o=attn_o,
                    attn_o_i8=attn_o_i8,
                    attn_o_sc=attn_o_sc,
                    rows=rows,
                    eff_num_seqs=eff_num_seqs,
                    pos_i32=pos_i32,
                    pos_np=pos_np,
                    cos_sin=cos_sin,
                    cos_step=cos_step,
                    neg_sin_step=neg_sin_step,
                    defer_q_rope=defer_q_rope,
                    ext_attn=ext_attn,
                    attn_backend=attn_backend,
                    _has_triton_mhc=_has_triton_mhc,
                    _is_idle_dp_prefill=_is_idle_dp_prefill,
                    _all_topk_valid_prefill=_all_topk_valid_prefill,
                    layer_swa_base=layer_swa_base,
                    max_seq_len_bound=max_seq_len_bound,
                    mla_topk_epoch=mla_topk_epoch,
                    prefill_active_end=prefill_active_end,
                    prefill_seq_specs=prefill_seq_specs,
                    prefill_cr_cache=prefill_cr_cache,
                    pf_mla_safe_cache=pf_mla_safe_cache,
                    live_mixed_mla_keys=live_mixed_mla_keys,
                    live_mla_buf_key=live_mla_buf_key,
                    base_swa_topk=base_swa_topk,
                    base_swa_win_slots=base_swa_win_slots,
                    valid_swa=valid_swa,
                    minus_one_i32_scalar=minus_one_i32_scalar,
                    zero_i32_scalar=zero_i32_scalar,
                )

            if not inv_rope_done:
                if (
                    use_wo_a_i8
                    and attn_o_i8 is not None
                    and attn_o_sc is not None
                    and ext_attn is not None
                    and ext_attn.has_inv_rope_quant()
                ):
                    ext_attn.inv_rope_quant(
                        attn_o,
                        cos_sin,
                        pos_i32,
                        attn_o_i8,
                        attn_o_sc,
                        heads_per_group=8,
                    )
                else:
                    ascend_ops.apply_rope_inplace(
                        attn_o,
                        cos_sin,
                        pos_i32,
                        rope_dim=self.rope_dim,
                        inverse=True,
                        cos_interleave=cos_int,
                        sin_interleave=sin_int,
                    )
                    if use_wo_a_i8 and attn_o_i8 is not None and attn_o_sc is not None:
                        n_og_fb = attn_o_i8.shape[0]
                        heads_per_og_fb = self.local_heads // n_og_fb
                        for g_i in range(n_og_fb):
                            o_g_fb = (
                                attn_o[
                                    :,
                                    g_i * heads_per_og_fb : (g_i + 1) * heads_per_og_fb,
                                    :,
                                ]
                                .reshape(rows, -1)
                                .contiguous()
                            )
                            qg_fb, sg_fb = ascend_ops.dense_dynamic_quant_i8(o_g_fb)
                            attn_o_i8[g_i].copy_(qg_fb)
                            attn_o_sc[g_i].copy_(sg_fb)
            o_lora = self.o_lora_buf[:rows]
            if lw.wo_a_i8_groups is not None and attn_o_i8 is not None and attn_o_sc is not None:
                if len(lw.wo_a_i8_groups) == 1:
                    wg_i8, wg_sc = lw.wo_a_i8_groups[0]
                    o_lora = ascend_ops.dense_w8a8_gemm(
                        attn_o_i8[0],
                        wg_i8,
                        wg_sc,
                        attn_o_sc[0],
                    )
                else:
                    grp_outs_i8 = [
                        ascend_ops.dense_w8a8_gemm(
                            attn_o_i8[g_i],
                            wg_i8,
                            wg_sc,
                            attn_o_sc[g_i],
                        )
                        for g_i, (wg_i8, wg_sc) in enumerate(lw.wo_a_i8_groups)
                    ]
                    torch.cat(grp_outs_i8, dim=-1, out=o_lora)
            elif lw.wo_a_mxfp8_groups is not None:
                n_og = len(lw.wo_a_mxfp8_groups)
                if n_og == 1:
                    wg_mx, wg_sf = lw.wo_a_mxfp8_groups[0]
                    o_lora = ascend_ops.dense_mxfp8_gemm(attn_o.view(rows, -1), wg_mx, wg_sf)
                else:
                    heads_per_og = self.local_heads // n_og
                    if self._wo_a_grp_bufs is not None and len(self._wo_a_grp_bufs) == n_og:
                        grp_outs = []
                        for g_i, (wg_mx, wg_sf) in enumerate(lw.wo_a_mxfp8_groups):
                            o_g = attn_o[
                                :, g_i * heads_per_og : (g_i + 1) * heads_per_og, :
                            ].reshape(rows, -1)
                            g_out = self._wo_a_grp_bufs[g_i][:rows]
                            ascend_ops.dense_mxfp8_gemm(o_g, wg_mx, wg_sf, out=g_out)
                            grp_outs.append(g_out)
                        torch.cat(grp_outs, dim=-1, out=o_lora)
                    else:
                        for g_i, (wg_mx, wg_sf) in enumerate(lw.wo_a_mxfp8_groups):
                            o_g = attn_o[
                                :, g_i * heads_per_og : (g_i + 1) * heads_per_og, :
                            ].reshape(rows, -1)
                            ascend_ops.dense_mxfp8_gemm(
                                o_g,
                                wg_mx,
                                wg_sf,
                                out=o_lora[
                                    :, g_i * self.o_lora_rank : (g_i + 1) * self.o_lora_rank
                                ],
                            )
            elif lw.wo_a_nz_groups is not None:
                n_og = len(lw.wo_a_nz_groups)
                heads_per_og = self.local_heads // n_og
                if self._wo_a_grp_bufs is not None and len(self._wo_a_grp_bufs) == n_og:
                    grp_outs = []
                    for g_i, wg in enumerate(lw.wo_a_nz_groups):
                        o_g = attn_o[:, g_i * heads_per_og : (g_i + 1) * heads_per_og, :].reshape(
                            rows, -1
                        )
                        g_out = self._wo_a_grp_bufs[g_i][:rows]
                        ascend_ops.dense_bf16_gemm(o_g, wg, out=g_out)
                        grp_outs.append(g_out)
                    torch.cat(grp_outs, dim=-1, out=o_lora)
                else:
                    for g_i, wg in enumerate(lw.wo_a_nz_groups):
                        o_g = attn_o[:, g_i * heads_per_og : (g_i + 1) * heads_per_og, :].reshape(
                            rows, -1
                        )
                        ascend_ops.dense_bf16_gemm(
                            o_g,
                            wg,
                            out=o_lora[:, g_i * self.o_lora_rank : (g_i + 1) * self.o_lora_rank],
                        )
            elif lw.wo_a_bf16.dim() == 3:
                n_og = lw.wo_a_bf16.shape[0]
                o_grp = attn_o.view(rows, n_og, -1).transpose(0, 1)
                o_lora.copy_(
                    ascend_ops.dense_bf16_gemm(o_grp, lw.wo_a_bf16)
                    .transpose(0, 1)
                    .reshape(rows, -1)
                )
            else:
                o_flat = attn_o.view(rows, -1)
                if lw.wo_a_bf16.shape[0] == o_flat.shape[1]:
                    ascend_ops.dense_bf16_gemm(o_flat, lw.wo_a_bf16, out=o_lora)
                else:
                    ascend_ops.dense_bf16_gemm(o_flat, lw.wo_a_bf16.t(), out=o_lora)
            need_pad_attn_local = use_sp8 and rows < pad_rows and self._mm_x_pad_buf is not None
            attn_local = (
                self._mm_x_pad_buf[:rows] if need_pad_attn_local else self.sub_local_buf[:rows]
            )
            if lw.wo_b_mxfp8 is not None and lw.wo_b_mxfp8_sf is not None:
                if need_pad_attn_local:
                    ascend_ops.dense_mxfp8_gemm(
                        o_lora, lw.wo_b_mxfp8, lw.wo_b_mxfp8_sf, out=attn_local
                    )
                else:
                    attn_local = ascend_ops.dense_mxfp8_gemm(
                        o_lora, lw.wo_b_mxfp8, lw.wo_b_mxfp8_sf
                    )
            elif lw.wo_b_bf16.shape[1] == self.hidden_size:
                ascend_ops.dense_bf16_gemm(o_lora, lw.wo_b_bf16, out=attn_local)
            else:
                ascend_ops.dense_bf16_gemm(o_lora, lw.wo_b_bf16.t(), out=attn_local)

            if can_aux_overlap_attn:
                assert self._aux_ev_done is not None
                torch.npu.current_stream(self.device).wait_event(self._aux_ev_done)
            if use_sp8:
                assert self._mm_x_pad_buf is not None
                attn_rs_in = attn_local if rows == pad_rows else self._mm_x_pad_buf[:pad_rows]
                attn_red = self.sub_red_buf[:mhc_rows]
                self.tp_comm.reduce_scatter_bf16(attn_rs_in, output=attn_red)
            else:
                attn_red = self.sub_red_buf[:rows]
                self.tp_comm.all_reduce_bf16(attn_local, output=attn_red)

            # --- Fused Attention mHC Post-Add -> FFN Pre-Mix + RMSNorm + L2 rstd (+ INT8 quant) ---
            ffn_post = self.tmp_post_buf[:mhc_rows]
            ffn_comb = self.tmp_comb_buf[:mhc_rows]
            use_fused_w8a8_sh = (
                use_sp8
                and lw.shared_w13_i8 is not None
                and lw.shared_w13_i8_scale is not None
                and lw.shared_w2_i8 is not None
                and lw.shared_w2_i8_scale is not None
            )
            qx_slice = self._ffn_qx_buf[:mhc_rows] if use_fused_w8a8_sh else None
            sx_slice = self._ffn_sx_buf[:mhc_rows] if use_fused_w8a8_sh else None
            ascend_ops.mhc_post_pre_rmsnorm(
                attn_red,
                h_cur,
                attn_post,
                attn_comb,
                attn_pre,
                lw.ffn_norm_weight,
                h_out=h_mid,
                normed_out=x_norm_mhc,
                norm_eps=self.norm_eps,
                use_ascendc=use_ascendc,
                rstd_out=mhc_rstd,
                qx_out=qx_slice,
                sx_out=sx_slice,
            )
            defer_ffn_sinkhorn_to_dp_moe = bool(
                ((not use_sp8 and self.use_dp_attn) or use_sp8_ep8) and can_aux_overlap_ffn
            )
            if use_sp8 and not use_sp8_ep8 and can_aux_overlap_ffn:
                # Launch pure-AIV mhc_gemv_sinkhorn on _aux_stream immediately so it runs
                # completely hidden behind pure-Cube sh_w13_i8 + gate_mm (79 us) and joins
                # before MegaMoE (zero cross-stream contention during 16-die MegaMoE!).
                assert (
                    self._aux_stream is not None
                    and self._aux_ev_start is not None
                    and self._aux_ev_done is not None
                )
                cur_s = torch.npu.current_stream(self.device)
                self._aux_ev_start.record(cur_s)
                with torch.npu.stream(self._aux_stream):
                    self._aux_stream.wait_event(self._aux_ev_start)
                    ascend_ops.mhc_mixes_sinkhorn(
                        h_mid,
                        lw.hc_ffn_fn_f32,
                        lw.hc_ffn_scale_f32,
                        lw.hc_ffn_base_f32,
                        pre_out=pm_nxt,
                        post_out=ffn_post,
                        comb_out=ffn_comb,
                        norm_eps=self.norm_eps,
                        hc_eps=self.hc_eps,
                        sinkhorn_iters=self.hc_sinkhorn_iters,
                        rstd_in=mhc_rstd,
                        proj_out=mhc_proj,
                        hc_fn_kn_nd=lw.hc_ffn_fn_kn_nd,
                        aiv_max_rows=self._aux_mhc_aiv_max_rows,
                        allow_split=self._aux_mhc_allow_split,
                    )
                    self._aux_ev_done.record(self._aux_stream)
            elif not defer_ffn_sinkhorn_to_dp_moe:
                ascend_ops.mhc_mixes_sinkhorn(
                    h_mid,
                    lw.hc_ffn_fn_f32,
                    lw.hc_ffn_scale_f32,
                    lw.hc_ffn_base_f32,
                    pre_out=pm_nxt,
                    post_out=ffn_post,
                    comb_out=ffn_comb,
                    norm_eps=self.norm_eps,
                    hc_eps=self.hc_eps,
                    sinkhorn_iters=self.hc_sinkhorn_iters,
                    rstd_in=mhc_rstd,
                    proj_out=mhc_proj,
                    hc_fn_kn_nd=lw.hc_ffn_fn_kn_nd,
                )
            moe_red, moe_sub2 = self._forward_layer_moe(
                lw=lw,
                rows=rows,
                is_prefill=(qsl_np is not None),
                use_sp8=use_sp8,
                use_sp8_ep8=use_sp8_ep8,
                can_aux_overlap_ffn=can_aux_overlap_ffn,
                defer_ffn_sinkhorn_to_dp_moe=defer_ffn_sinkhorn_to_dp_moe,
                use_fused_w8a8_sh=use_fused_w8a8_sh,
                moe_backend=moe_backend,
                ext_attn=ext_attn,
                h_mid=h_mid,
                ffn_post=ffn_post,
                ffn_comb=ffn_comb,
                pm_nxt=pm_nxt,
                mhc_rstd=mhc_rstd,
                mhc_proj=mhc_proj,
                x_norm=x_norm,
                x_norm_mhc=x_norm_mhc,
                qx_slice=qx_slice,
                sx_slice=sx_slice,
                m_chunk=m_chunk,
                tok_beg=tok_beg,
                valid_sp=valid_sp,
                sp_tok_mask=sp_tok_mask,
                sp_active_mask_i8=sp_active_mask_i8,
                is_image_mask=is_image_mask,
            )
            if lid + 1 < n_layers and self.layers[lid + 1].engram is None:
                nxt_lw = self.layers[lid + 1]
                nxt_use_wq_kv_i8 = bool(
                    use_sp8 and nxt_lw.wq_kv_i8 is not None and nxt_lw.wq_kv_i8_scale is not None
                )
                ascend_ops.mhc_post_pre_rmsnorm(
                    moe_red,
                    h_mid,
                    ffn_post,
                    ffn_comb,
                    pm_nxt,
                    nxt_lw.attn_norm_weight,
                    h_out=h_cur,
                    normed_out=None if nxt_use_wq_kv_i8 else x_norm_mhc,
                    norm_eps=self.norm_eps,
                    use_ascendc=use_ascendc,
                    rstd_out=mhc_rstd,
                    qx_out=self._ffn_qx_buf[:mhc_rows] if nxt_use_wq_kv_i8 else None,
                    sx_out=self._ffn_sx_buf[:mhc_rows] if nxt_use_wq_kv_i8 else None,
                    sub2_out=moe_sub2,
                )
                next_attn_precomputed = True
                next_attn_precomputed_q = nxt_use_wq_kv_i8
            elif lid + 1 == n_layers:
                if use_sp8:
                    assert self._mm_out_ag_buf is not None
                    final_h_sp = x_norm_mhc
                    ascend_ops.mhc_post_pre_rmsnorm(
                        moe_red,
                        h_mid,
                        ffn_post,
                        ffn_comb,
                        pm_nxt,
                        self.final_norm_weight,
                        h_out=h_cur,
                        normed_out=final_h_sp,
                        norm_eps=self.norm_eps,
                        use_ascendc=use_ascendc,
                        rstd_out=None,
                        sub2_out=moe_sub2,
                    )
                    # Defer TP AllGather of final_h_sp if DSpark will merge it with mx_sp!
                    can_merge_tail_ag = (
                        self.dspark_enabled
                        and self.dspark_aux_cat_buf is not None
                        and self.dspark_main_x_buf is not None
                        and self._mm_x_pad_buf is not None
                        and 2 * pad_rows <= int(self._mm_out_ag_buf.shape[0])
                        and 2 * mhc_rows <= int(self._mm_x_pad_buf.shape[0])
                    )
                    if not can_merge_tail_ag:
                        final_ag = self._mm_out_ag_buf[:pad_rows]
                        self.tp_comm.all_gather_bf16(final_h_sp, output=final_ag)
                        final_h.copy_(final_ag[:rows])
                else:
                    ascend_ops.mhc_post_pre_rmsnorm(
                        moe_red,
                        h_mid,
                        ffn_post,
                        ffn_comb,
                        pm_nxt,
                        self.final_norm_weight,
                        h_out=h_cur,
                        normed_out=final_h,
                        norm_eps=self.norm_eps,
                        use_ascendc=use_ascendc,
                        rstd_out=None,
                        sub2_out=moe_sub2,
                    )
                final_precomputed = True
            else:
                if moe_sub2 is not None:
                    moe_red.add_(moe_sub2)
                ascend_ops.mhc_post(
                    moe_red,
                    h_mid,
                    ffn_post,
                    ffn_comb,
                    out=h_cur,
                    use_ascendc=use_ascendc,
                )
                pm_cur.copy_(pm_nxt)

        if not final_precomputed:
            ascend_ops.mhc_pre_rmsnorm(
                self.h_stream_buf[0][:rows],
                self.pre_mix_buf[0][:rows],
                self.final_norm_weight,
                normed_out=final_h,
                norm_eps=self.norm_eps,
            )
        self._forward_dspark_mtp_tail(
            final_h=final_h,
            final_precomputed=final_precomputed,
            use_sp8=use_sp8,
            use_ascendc=use_ascendc,
            _has_triton_mhc=_has_triton_mhc,
            rows=rows,
            mhc_rows=mhc_rows,
            pad_rows=pad_rows,
            pos_i32=pos_i32,
            swa_write_base=swa_write_base,
        )
        return final_h
