# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Initialization, cache/buffer allocation, and P2P handle resolution for Qwen4AscendStepRunner."""

from __future__ import annotations

import gc
import math
from pathlib import Path
import time
from typing import Any
import numpy as np
import torch
import torch.distributed as dist
from xengine_worker.ascend_config import (
    chunk_gdn_supported,
    fia_supports_block_size,
    qwen4_mix_w8a8_supported,
    qwen4_qsa_splitk_supported,
    qwen4_wy_cube_supported,
)
from xengine_worker.env_config import WorkerRuntimeConfig
from xengine_worker.exec_audit import ExecutionPathAuditor
from xengine_worker.kernels_ascend.aclrt_runtime import detect_cann_version
from xengine_worker.kernels_ascend.dsv41_ascend_ops import (
    get_ascend_op_dispatch,
    get_ascend_ops_extension,
    set_ascend_no_aclnn_mode,
)
from xengine_worker.kernels_ascend.op_dispatch import probe_ascend_op_dispatch
from xengine_worker.kernels_ascend.hccl_collectives import (
    AscendHcclCollectives,
    init_hccl_group,
)
from xengine_worker.kernels_ascend.qwen4_ascend_ops import (
    Qwen4ApcGdnGraphCache,
    Qwen4MixMoeWorkspace,
    build_qwen4_neox_cos_sin_table,
    get_qwen4_ascend_ops,
)
from xengine_worker.models._qwen4_common import (
    DEFAULT_QWEN4_MTP_MAX_BATCH_SIZE,
    QWEN4_APC_GDN_GRAPH_SEG_COUNTS,
    QWEN4_APC_GDN_NODE_TOKENS,
    QWEN4_WY_PREFILL_GRAPH_SEG_COUNTS,
    QWEN4_WY_PREFILL_SHORT_SCAN_LIMIT,
    QWEN4_ASCEND_950_MC_P2P_AG_MAX_CHUNK_BYTES,
    QWEN4_ASCEND_950_MC_P2P_RS_MAX_CHUNK_BYTES,
    QWEN4_ASCEND_950_P2P_AR_MAX_TOTAL_BYTES,
    QWEN4_ATLAS_A2_MC_P2P_AG_MAX_CHUNK_BYTES,
    QWEN4_PACKED_D2H_MAX_K,
    QWEN4_PACKED_H2D_MAX_PAGES,
    QWEN4_PACKED_H2D_MAX_ROWS,
    QWEN4_PACKED_H2D_MAX_SEQS,
    Qwen4AscendPipelineSyncState,
    compute_qwen4_sample_capacity,
    select_qwen4_p2p_ar_mode,
    should_use_qwen4_p2p_rs_hc_mc,
)
from xengine_worker.models._qwen4_ascend_weights import (
    _Qwen4AscendConfig as _Qwen4AscendConfig,
    _SafetensorReader as _SafetensorReader,
)
from xengine_worker.models.qwen4_mtp_ascend import Qwen4MtpAscendDrafter
from xengine_worker.multimodal import (
    Qwen4VisionConfig,
    Qwen4VisionTower,
    SlotMultimodalState,
)
from xengine_worker.numa_pin import pin_process_to_device_numa
from xengine_worker.sampler import SlotPenaltyState
from xengine_worker.shm_bridge import ShmBridge

class _Qwen4InitAllocMixin:
    def __init__(
        self,
        *,
        model_dir: Path,
        rank: int,
        bridge: ShmBridge,
        dist_init_file: str,
        allreduce_name: str,
        allreduce_blocks: int,
        allreduce_threads: int,
        num_kv_pages: int,
        runtime_config: WorkerRuntimeConfig | None = None,
    ) -> None:
        del allreduce_name, allreduce_blocks, allreduce_threads
        import torch_npu

        self.model_dir = Path(model_dir)
        self.rank = int(rank)
        self.bridge = bridge
        self.runtime_config = (
            runtime_config if runtime_config is not None else WorkerRuntimeConfig.from_env()
        )
        self.ascend_cfg = self.runtime_config.ascend
        self.geometry = (
            bridge.superblock.geometry if hasattr(bridge, "superblock") else bridge.config
        )
        self.world_size = int(self.geometry.world_size)
        self.pp_size = 1
        self.is_first_pp = True
        self.is_result_rank = self.rank == 0
        self.max_seqs = int(self.geometry.max_seqs)
        self.max_step_tokens = int(self.geometry.max_step_tokens)
        self.max_pages_per_seq = int(self.geometry.max_pages_per_seq)
        self.page_block_tokens = int(self.geometry.page_block_tokens)
        self.num_kv_pages = int(num_kv_pages)
        self.dummy_kv_page = self.num_kv_pages
        self.dummy_slot = self.max_seqs
        self._closed = False

        if self.page_block_tokens != 16:
            raise ValueError(
                f"Qwen4AscendStepRunner requires page_block_tokens=16 (got {self.page_block_tokens})"
            )
        self.num_recurrent_checkpoints = int(self.runtime_config.num_recurrent_checkpoints)
        if self.world_size not in (1, 2, 4, 8, 16):
            raise ValueError(
                f"Qwen4AscendStepRunner requires world_size in (1, 2, 4, 8, 16) (got {self.world_size})"
            )

        self.no_aclnn = bool(self.ascend_cfg.no_aclnn)
        set_ascend_no_aclnn_mode(self.no_aclnn)
        self._op_dispatch = probe_ascend_op_dispatch(
            no_aclnn=self.no_aclnn,
            torch_npu_mod=torch_npu,
            aot_ext=None,
        )
        torch.npu.set_device(self.rank)
        torch.npu.set_compile_mode(jit_compile=False)
        self.device = torch.device("npu", self.rank)
        try:
            _dev_name = str(torch.npu.get_device_name(self.rank))
        except Exception:
            _dev_name = ""
        self._soc_version = _dev_name
        self._is_atlas_a2 = "910b" in _dev_name.lower()
        self._is_ascend_950 = _dev_name.startswith("Ascend950")
        self.use_nz_weights = (
            bool(self.ascend_cfg.use_nz_weights)
            and self._op_dispatch.nz_format_cast
            and not self._is_ascend_950
        )
        # Ascend 950 rejects allow_internal_format=True, but explicit npu_format_cast(..., 29)
        # succeeds on INT8 GMM/lm_head weights and unlocks fused npu_grouped_matmul_swiglu_quant.
        self.use_nz_int8_weights = (
            bool(self.ascend_cfg.use_nz_weights) and self._op_dispatch.nz_format_cast
        )
        torch.npu.config.allow_internal_format = self.use_nz_weights
        self._fia_allowed = not self.ascend_cfg.disable_fia
        self._fia_paged_allowed = self._fia_allowed and fia_supports_block_size(
            self.page_block_tokens, soc_version=self._soc_version
        )
        self._cann_version = detect_cann_version()
        self._chunk_gdn_allowed = chunk_gdn_supported(
            self._soc_version, cann_version=self._cann_version
        )
        self._qsa_splitk_allowed = qwen4_qsa_splitk_supported(self._soc_version)
        pin_process_to_device_numa(self.rank)

        self.cfg = _Qwen4AscendConfig.from_model_dir(self.model_dir)
        self.eps = float(self.cfg.rms_norm_eps)
        self.sm_scale = 1.0 / math.sqrt(self.cfg.head_dim)
        self.enable_npugraph = bool(self.ascend_cfg.enable_npugraph)
        self.has_chunk_gdn = self._op_dispatch.chunk_gdn and self._chunk_gdn_allowed
        self.has_fia_op = self._op_dispatch.fia_attn and self._fia_allowed
        self.has_fia_paged_op = self._op_dispatch.fia_attn and self._fia_paged_allowed
        self.use_fia_contig_kv = self.has_fia_op and (not self.has_fia_paged_op)
        self.use_nz_int8_weights = (
            bool(self.ascend_cfg.use_nz_weights) and self._op_dispatch.nz_format_cast
        )
        self.has_grouped_matmul = self._op_dispatch.grouped_matmul
        self.disable_sparse_indexer = bool(self.runtime_config.qwen4_disable_sparse_indexer)
        self.max_model_len = min(
            int(self.cfg.max_position_embeddings),
            int(self.max_pages_per_seq * self.page_block_tokens),
        )
        self.topk_blocks = self.cfg.indexer_budget // self.cfg.indexer_compress_ratio
        self.max_idx_blocks = max(
            self.topk_blocks,
            (self.max_pages_per_seq * self.page_block_tokens) // self.cfg.indexer_compress_ratio,
        )

        # TP / Zero-AllToAll EP geometry
        self.n_q_local = self.cfg.num_attention_heads // self.world_size
        self.q_out_local_dim = self.n_q_local * self.cfg.head_dim
        self.n_kv_local = max(1, self.cfg.num_key_value_heads // self.world_size)
        self.n_q_per_kv = self.n_q_local // self.n_kv_local
        self.kv_group = max(1, self.world_size // self.cfg.num_key_value_heads)
        self.kv_head_idx = (
            (self.rank // self.kv_group) * self.n_kv_local
        ) % self.cfg.num_key_value_heads
        self.n_k_local = self.cfg.linear_num_key_heads // self.world_size
        self.n_v_local = self.cfg.linear_num_value_heads // self.world_size
        self.gdn_conv_dim = (2 * self.n_k_local + self.n_v_local) * self.cfg.linear_key_head_dim
        self.gdn_proj_dim = (
            self.gdn_conv_dim
            + self.n_v_local * self.cfg.linear_value_head_dim
            + 2 * self.n_v_local
        )
        self.qkv_idx_dim = (
            self.n_q_local * 2 * self.cfg.head_dim
            + self.n_kv_local * 2 * self.cfg.head_dim
            + (self.cfg.indexer_n_heads + self.cfg.indexer_kv_heads) * self.cfg.indexer_head_dim
        )
        self.sh_inter_local = self.cfg.shared_expert_intermediate_size // self.world_size
        self.e_per_rank = self.cfg.num_experts // self.world_size
        self.e_lo = self.rank * self.e_per_rank
        self.e_hi = self.e_lo + self.e_per_rank
        self.vocab_per_rank = self.cfg.vocab_size // self.world_size
        self.gate_is_sigmoid = self.cfg.output_gate_type != "silu"

        # Speculative decoding (MTP) policy
        self.spec_method = str(self.runtime_config.spec_method)
        cfg_spec_k = int(self.runtime_config.num_spec_tokens)
        self.num_spec_tokens = (
            cfg_spec_k if cfg_spec_k > 0 else int(getattr(self.geometry, "num_spec_tokens", 0))
        )
        self.spec_high_batch_threshold = int(self.runtime_config.spec_high_batch_threshold)
        self.spec_high_batch_tokens = int(self.runtime_config.spec_high_batch_tokens)
        self.high_batch_spec_tokens: int = (
            self.spec_high_batch_tokens
            if (
                self.spec_high_batch_threshold > 0
                and 0 < self.spec_high_batch_tokens < self.num_spec_tokens
            )
            else 0
        )
        cfg_mtp_cap = int(self.runtime_config.qwen4_mtp_max_batch_size)
        default_mtp_cap = (
            128
            if (self.max_seqs >= 128 and 0 < self.num_spec_tokens <= 4)
            else DEFAULT_QWEN4_MTP_MAX_BATCH_SIZE
        )
        self.mtp_max_batch_size = cfg_mtp_cap if cfg_mtp_cap > 0 else default_mtp_cap
        self.sample_capacity = compute_qwen4_sample_capacity(
            self.max_seqs, self.max_step_tokens, self.num_spec_tokens
        )

        self.exec_auditor = ExecutionPathAuditor(
            out_path=self.runtime_config.exec_audit_path,
            rank=self.rank,
            world_size=self.world_size,
        )

        # Build/resolve AOT Ascend C extension on rank 0 before distributed init barrier
        if self.rank == 0:
            _ = get_ascend_ops_extension(
                aot_ops_lib=self.ascend_cfg.aot_ops_lib,
                allow_build=self.ascend_cfg.enable_ascendc_ops,
            )
            _ = get_qwen4_ascend_ops(
                aot_ops_lib=self.ascend_cfg.aot_ops_lib,
                allow_build=self.ascend_cfg.enable_ascendc_ops,
            )
            self._op_dispatch = get_ascend_op_dispatch(
                refresh=True,
                aot_ops_lib=self.ascend_cfg.aot_ops_lib,
                allow_build=self.ascend_cfg.enable_ascendc_ops,
            )
            from xengine_worker.kernels_ascend.aclrt_runtime import probe_ascend_capabilities

            caps = probe_ascend_capabilities(
                aot_ops_lib=self.ascend_cfg.aot_ops_lib, device_id=self.rank
            )
            print(
                f"[xengine-qwen4-ascend] capabilities {caps.format_summary()} "
                f"dispatch({self._op_dispatch.format_summary()})",
                flush=True,
            )
        self.hccl_group = init_hccl_group(
            rank=self.rank,
            world_size=self.world_size,
            dist_init_file=dist_init_file,
            hccl_op_expansion_mode=self.ascend_cfg.hccl_op_expansion_mode,
        )
        if dist.is_initialized():
            dist.barrier()
        self.ops = get_qwen4_ascend_ops(
            aot_ops_lib=self.ascend_cfg.aot_ops_lib,
            allow_build=False,
        )
        self._op_dispatch = get_ascend_op_dispatch(
            refresh=True,
            aot_ops_lib=self.ascend_cfg.aot_ops_lib,
            allow_build=False,
        )
        self.has_chunk_gdn = self._op_dispatch.chunk_gdn and self._chunk_gdn_allowed
        self.use_wy_gdn_prefill = bool(
            self.enable_npugraph
            and self.ops.has_gdn_wy_fused_kernels
            and not self.has_chunk_gdn
            and self.n_k_local > 0
            and self.n_v_local > 0
            and (self.n_v_local % self.n_k_local) == 0
            and self.n_v_local <= 32
        )
        self.has_fia_op = self._op_dispatch.fia_attn and self._fia_allowed
        self.has_fia_paged_op = self._op_dispatch.fia_attn and self._fia_paged_allowed
        self.use_fia_contig_kv = self.has_fia_op and (not self.has_fia_paged_op)
        self.use_nz_int8_weights = (
            bool(self.ascend_cfg.use_nz_weights) and self._op_dispatch.nz_format_cast
        )
        self.has_grouped_matmul = self._op_dispatch.grouped_matmul
        self.use_mix_w8a8_moe = (
            (
                self.ascend_cfg.moe_backend in ("auto", "mix_w8a8")
                or self.no_aclnn
                or not self.has_grouped_matmul
            )
            and (
                self.ascend_cfg.moe_backend == "mix_w8a8"
                or qwen4_mix_w8a8_supported(self._soc_version)
            )
            and self.ops.has_mix_w8a8_moe()
            and self.e_per_rank <= 128
            and self.cfg.hidden_size in (2048, 2560)
            and self.cfg.moe_intermediate_size in (512, 640)
            and self.cfg.num_experts_per_tok <= 16
        )
        # Dual-copy hybrid W8A8 (MIX zZ + GMM NZ) adds ~14.4 GiB/rank on 48L x 512E (EP8),
        # which exceeds 64 GiB HBM headroom alongside KV+APC pools; keep <= 256E gate and use
        # single-copy `XENGINE_ASCEND_MOE_BACKEND=w8a8_gmm` when ablating pure GMM on 512E.
        self.use_hybrid_w8a8_gmm_prefill = (
            self.use_mix_w8a8_moe
            and self.has_grouped_matmul
            and self._op_dispatch.dynamic_quant != "torch"
            and self.e_per_rank <= 64
            and self.cfg.num_experts <= 256
        )
        self.use_w8a8_gmm_moe = (
            not self.use_mix_w8a8_moe
            and self.ascend_cfg.moe_backend in ("auto", "w8a8_gmm")
            and self.has_grouped_matmul
            and hasattr(torch_npu, "npu_dynamic_quant")
            and not self.no_aclnn
        )

        use_file_p2p_boot = self.world_size > 1 and (
            self.ascend_cfg.p2p_bootstrap_mode == "file"
            or (self.ascend_cfg.p2p_bootstrap_mode == "auto" and self.no_aclnn)
        )
        p2p_boot = None
        if use_file_p2p_boot:
            from xengine_worker.kernels_ascend.aclrt_runtime import FileP2pBootstrap

            p2p_boot = FileP2pBootstrap(
                Path(f"{dist_init_file}.p2p_ipc"),
                rank=self.rank,
                world_size=self.world_size,
                namespace="world",
            )

        self.comm = AscendHcclCollectives(
            rank=self.rank,
            world_size=self.world_size,
            device=self.device,
            hccl_group=self.hccl_group,
            hccl_op_expansion_mode=self.ascend_cfg.hccl_op_expansion_mode,
            max_top2_rows=self.sample_capacity,
            enable_mc_p2p=True,
            p2p_bootstrap=p2p_boot,
            max_p2p_ar_total_bytes=(
                QWEN4_ASCEND_950_P2P_AR_MAX_TOTAL_BYTES if self._is_ascend_950 else None
            ),
            max_mc_ag_chunk_bytes=(
                QWEN4_ASCEND_950_MC_P2P_AG_MAX_CHUNK_BYTES
                if self._is_ascend_950
                else (QWEN4_ATLAS_A2_MC_P2P_AG_MAX_CHUNK_BYTES if self._is_atlas_a2 else None)
            ),
            max_mc_rs_chunk_bytes=(
                QWEN4_ASCEND_950_MC_P2P_RS_MAX_CHUNK_BYTES if self._is_ascend_950 else None
            ),
        )

        t0 = time.perf_counter()
        self._reader = _SafetensorReader(self.model_dir)
        self._pfx = (
            "model.language_model."
            if self._reader.has("model.language_model.embed_tokens.weight")
            else "model."
        )
        self._load_backbone_weights()
        self.vision_cfg: Qwen4VisionConfig | None = (
            None
            if self.runtime_config.disable_vision
            else Qwen4VisionConfig.from_model_dir(self.model_dir)
        )
        self.vision_tower: Qwen4VisionTower | None = (
            Qwen4VisionTower.load_from_model_dir(
                self.model_dir,
                self.vision_cfg,
                device=self.device,
                dtype=torch.bfloat16,
            )
            if self.vision_cfg is not None
            else None
        )
        self._slot_mm_states: dict[int, SlotMultimodalState] = {}
        self._slot_mm_fresh: set[int] = set()
        self._slot_mrope_deltas_np: np.ndarray = np.zeros(self.max_seqs + 1, dtype=np.int32)
        self._alloc_caches_and_buffers()

        # Optional native 1-layer MTP-3 drafter
        self.mtp_drafter: Qwen4MtpAscendDrafter | None = None
        if (
            self.spec_method == "mtp"
            and self.num_spec_tokens > 0
            and self.cfg.mtp_num_hidden_layers > 0
            and self._reader.has("mtp.pre_fc_norm_embedding.weight")
        ):
            self.mtp_drafter = Qwen4MtpAscendDrafter(self)

        self._lm_head_w_raw = None
        self._reader.close()
        gc.collect()
        torch.npu.empty_cache()

        # Pre-allocate double-buffered events + MTP telemetry counters.
        # Non-timing ACL events cut ~92us/step of hardware timestamp overhead; opt into
        # hardware timing events automatically when XENGINE_STEP_TRACE_PATH is enabled.
        self._use_event_timing = bool(self.runtime_config.step_trace_path)
        self.start_events = [
            torch.npu.Event(enable_timing=self._use_event_timing) for _ in range(2)
        ]
        self.end_events = [
            torch.npu.Event(enable_timing=self._use_event_timing) for _ in range(2)
        ]
        self._mm_start_event = torch.npu.Event(enable_timing=True)
        self._mm_end_event = torch.npu.Event(enable_timing=True)
        self.mtp_done_event = torch.npu.Event(enable_timing=self._use_event_timing)
        self._penalty_state: SlotPenaltyState | None = None
        self._mtp_verify_steps = 0
        self._mtp_verify_seq_steps = 0
        self._mtp_accepted_tokens = 0
        self._mtp_total_us = 0

        # Capture NPUGraphs (short-ctx + tiered long-ctx decode/verify + single-replay MTP-3)
        self.graph_pool = torch.npu.graph_pool_handle()
        self.fia_update_stream = torch.npu.Stream()
        self.fia_lse_empty = torch.empty((0,), dtype=torch.float32, device=self.device)
        self._pipeline_sync = Qwen4AscendPipelineSyncState(
            (
                torch.npu.Event(enable_timing=False),
                torch.npu.Event(enable_timing=False),
            )
        )
        self._fia_has_prev = False
        self.decode_fia_ws: dict[int, torch.Tensor] = {}
        self.decode_fia_tasks: dict[
            int,
            list[
                tuple[
                    Any,
                    Any,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                ]
            ],
        ] = {}
        self.verify_fia_ws: torch.Tensor | None = None
        self.verify_fia_tasks: dict[
            int,
            list[
                tuple[
                    Any,
                    Any,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                ]
            ],
        ] = {}
        self.verify_fia_tasks_high_batch: dict[
            int,
            list[
                tuple[
                    Any,
                    Any,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                ]
            ],
        ] = {}
        self.use_fia_decode_graph = bool(
            self.enable_npugraph
            and self.has_fia_op
            and self.num_qsa_layers > 0
            and hasattr(torch.npu, "ExternalEvent")
            and hasattr(torch.npu, "graph_task_group_begin")
            and hasattr(torch_npu, "_npu_fused_infer_attention_score_get_max_workspace")
        )
        self._fia_decode_max_kv = (
            min(self.max_model_len, self.cfg.indexer_budget + 3)
            if not self.disable_sparse_indexer
            else min(self.max_model_len, 32768)
        )
        if self.use_fia_contig_kv:
            self._fia_decode_max_kv = min(self._fia_decode_max_kv, 2064)
        _raw_contig_pages = (
            self._fia_decode_max_kv + self.page_block_tokens - 1
        ) // self.page_block_tokens
        if (
            (_raw_contig_pages * self.page_block_tokens) % 32 != 0
            and _raw_contig_pages + 1 <= self.max_pages_per_seq
        ):
            _raw_contig_pages += 1
        self._fia_contig_max_pages = (
            min(self.max_pages_per_seq, _raw_contig_pages)
            if (self.use_fia_contig_kv and self.use_fia_decode_graph)
            else 0
        )
        self._fia_contig_kv_cap = self._fia_contig_max_pages * self.page_block_tokens
        self._fia_contig_k_buf: torch.Tensor | None = (
            torch.zeros(
                (self.max_seqs, self._fia_contig_kv_cap, 1, self.cfg.head_dim),
                dtype=torch.bfloat16,
                device=self.device,
            )
            if self._fia_contig_max_pages > 0
            else None
        )
        self._fia_contig_v_buf: torch.Tensor | None = (
            torch.zeros(
                (self.max_seqs, self._fia_contig_kv_cap, 1, self.cfg.head_dim),
                dtype=torch.bfloat16,
                device=self.device,
            )
            if self._fia_contig_max_pages > 0
            else None
        )
        self._fia_contig_mask_buf: torch.Tensor | None = (
            torch.zeros(
                (self.max_seqs, 1, 1, self._fia_contig_kv_cap),
                dtype=torch.bool,
                device=self.device,
            )
            if (self._fia_contig_max_pages > 0 and (self._fia_contig_kv_cap % 32) == 0)
            else None
        )
        self.decode_graphs: dict[int, torch.npu.NPUGraph] = {}
        self.verify_graphs: dict[int, torch.npu.NPUGraph] = {}
        self.verify_graphs_high_batch: dict[int, torch.npu.NPUGraph] = {}
        self.verify_graphs_short_kv: dict[int, torch.npu.NPUGraph] = {}
        self.verify_graphs_short_kv_high_batch: dict[int, torch.npu.NPUGraph] = {}
        self.longctx_tiers: tuple[int, ...] = (
            tuple(
                sorted(
                    {
                        min(t, self.max_model_len)
                        for t in (8192, 32768)
                        if min(t, self.max_model_len) > self.cfg.indexer_budget + 3
                    }
                )
            )
            if (not self.disable_sparse_indexer and self.max_model_len > self.cfg.indexer_budget + 3)
            else ()
        )
        self.longctx_decode_graphs: dict[tuple[int, int], torch.npu.NPUGraph] = {}
        self.longctx_decode_fia_ws: dict[int, torch.Tensor] = {}
        self.longctx_decode_fia_tasks: dict[
            tuple[int, int],
            list[tuple[Any, Any, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        ] = {}
        self.longctx_verify_graphs: dict[tuple[int, int], torch.npu.NPUGraph] = {}
        self.longctx_verify_fia_tasks: dict[
            tuple[int, int],
            list[tuple[Any, Any, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        ] = {}
        self.longctx_verify_graphs_high_batch: dict[tuple[int, int], torch.npu.NPUGraph] = {}
        self.longctx_verify_fia_tasks_high_batch: dict[
            tuple[int, int],
            list[tuple[Any, Any, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        ] = {}
        self.prefill_fia_ws: dict[tuple[int, int], torch.Tensor] = {}
        self.prefill_graphs: dict[tuple[int, int], torch.npu.NPUGraph] = {}
        self.prefill_fia_tasks: dict[
            tuple[int, int],
            list[
                tuple[
                    Any,
                    Any,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                    torch.Tensor,
                ]
            ],
        ] = {}
        self.longctx_prefill_fia_ws: dict[int, torch.Tensor] = {}
        self.longctx_prefill_graphs: dict[tuple[int, int, int], torch.npu.NPUGraph] = {}
        self.longctx_prefill_fia_tasks: dict[
            tuple[int, int, int],
            list[tuple[Any, Any, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        ] = {}
        self._lcp_apc_enabled_keys: set[tuple[int, int, int]] = set()
        self._lcp_apc_staged: tuple[int, int] = (-1, -1)
        self._apc_gdn_graph_cache: Qwen4ApcGdnGraphCache | None = None
        if self.enable_npugraph:
            self._capture_decode_graphs()
            self._capture_prefill_graphs()
            if self.use_wy_gdn_prefill or (
                self.has_chunk_gdn and self.num_recurrent_checkpoints > 0
            ):
                wy_seg_counts = (
                    QWEN4_WY_PREFILL_GRAPH_SEG_COUNTS
                    if self.use_wy_gdn_prefill
                    else QWEN4_APC_GDN_GRAPH_SEG_COUNTS
                )
                self._apc_gdn_graph_cache = Qwen4ApcGdnGraphCache(
                    n_k=self.n_k_local,
                    n_v=self.n_v_local,
                    device=self.device,
                    node_tokens=QWEN4_APC_GDN_NODE_TOKENS,
                    seg_counts=wy_seg_counts,
                    ops=self.ops,
                    allow_cube_wy=qwen4_wy_cube_supported(self._soc_version),
                    enable_batched_multi_seq=self.use_wy_gdn_prefill,
                    short_scan_limit=QWEN4_WY_PREFILL_SHORT_SCAN_LIMIT,
                )
                self._apc_gdn_graph_cache.capture(graph_pool=self.graph_pool)
            if self.mtp_drafter is not None:
                self._capture_verify_graphs()
                self.mtp_drafter.capture_graphs()

        if (
            self._is_atlas_a2
            and self.world_size > 1
            and self.hccl_group is not None
            and self.sp_ag_buf.shape[0] >= 4096
            and self.sp_rs_buf.shape[0] >= (4096 // self.world_size)
        ):
            # Pre-warm CANN HCCL AIV AllGather at 2.8K and 4K SP-HC chunk shapes so cold
            # long-context prefills avoid one-time ~15-20ms HCCL communicator/tiling setup.
            # ReduceScatter stays on FP32-accumulated MC-P2P (0-ULP exact, no BF16 ring-hop drift).
            self.sp_ag_buf[:4096].zero_()
            self.sp_rs_buf[: 4096 // self.world_size].zero_()
            for warm_rows in (2816, 4096):
                if warm_rows % self.world_size != 0:
                    continue
                warm_loc = warm_rows // self.world_size
                self.comm.all_gather_bf16(
                    self.sp_rs_buf[:warm_loc], output=self.sp_ag_buf[:warm_rows]
                )
            torch.npu.synchronize()

        if dist.is_initialized():
            dist.barrier()
        if self.is_result_rank:
            load_s = time.perf_counter() - t0
            moe_label = (
                "mix_w8a8+gmm"
                if self.use_hybrid_w8a8_gmm_prefill
                else (
                    "mix_w8a8"
                    if self.use_mix_w8a8_moe
                    else ("w8a8_gmm" if self.use_w8a8_gmm_moe else "bf16_gmm")
                )
            )
            print(
                f"[xengine-qwen4-ascend] ready in {load_s:.1f}s | TP={self.world_size} EP={self.world_size} "
                f"layers={self.cfg.num_hidden_layers} kv_pages={self.num_kv_pages} "
                f"moe={moe_label} no_aclnn={int(self.no_aclnn)} "
                f"nz_i8={int(self.use_nz_int8_weights)} "
                f"fia_dec={int(self.use_fia_decode_graph)} "
                f"fia_contig={int(self.use_fia_contig_kv)} "
                f"mtp_cfia={int(bool(self.mtp_drafter is not None and self.mtp_drafter.mtp_full_fia_tasks))} "
                f"wy_gdn={int(self.use_wy_gdn_prefill)} "
                f"gdn_drb={int(self._use_gdn_delta_rollback)} "
                f"npugraph={int(self.enable_npugraph)} decode_buckets={sorted(self.decode_graphs)} "
                f"verify_buckets={sorted(self.verify_graphs)} "
                f"verify_hb_buckets={sorted(self.verify_graphs_high_batch)} "
                f"prefill_buckets={sorted(self.prefill_graphs)} "
                f"lc_tiers={list(self.longctx_tiers)} "
                f"mtp_k={self.num_spec_tokens if self.mtp_drafter is not None else 0} "
                f"mtp_hb={self.spec_high_batch_threshold}:{self.high_batch_spec_tokens} "
                f"vision={int(self.vision_tower is not None)} "
                f"({self.ascend_cfg.format_log_fragment()})",
                flush=True,
            )
        _ = torch_npu

    def _alloc_caches_and_buffers(self) -> None:
        dev = self.device
        num_pages = self.num_kv_pages + 1
        state_slots = self.max_seqs + 1
        save_slots = (
            min(self.max_seqs, self.mtp_max_batch_size) * 4
            if self.num_spec_tokens > 0
            else 1
        )
        mt = self.max_step_tokens
        max_b = self.max_seqs
        h = self.cfg.hidden_size
        hc_h = self.cfg.hc_hidden

        # Precomputed BF16-exact NeoX partial RoPE table
        self.cos_sin_table = build_qwen4_neox_cos_sin_table(
            self.max_model_len + 64,
            rotary_dim=self.cfg.rotary_dim,
            rope_theta=self.cfg.rope_theta,
            device=dev,
        )
        self.rope_positions_cpu = torch.zeros(mt, dtype=torch.int32, pin_memory=True)
        self.rope_positions_npu = torch.zeros(mt, dtype=torch.int32, device=dev)
        self.fia_causal_mask = torch.triu(
            torch.ones((2048, 2048), dtype=torch.bool, device=dev), diagonal=1
        )

        # QSA KV + compressed-K caches
        kv_cache_shape = (
            (self.num_qsa_layers, self.n_kv_local, num_pages, self.page_block_tokens, self.cfg.head_dim)
            if self.n_kv_local > 1
            else (self.num_qsa_layers, num_pages, self.page_block_tokens, self.cfg.head_dim)
        )
        self.k_caches = torch.zeros(kv_cache_shape, dtype=torch.bfloat16, device=dev)
        self.v_caches = torch.zeros(kv_cache_shape, dtype=torch.bfloat16, device=dev)
        self.idx_k_comp_caches = torch.zeros(
            (
                self.num_qsa_layers,
                num_pages,
                self.page_block_tokens // self.cfg.indexer_compress_ratio,
                self.cfg.indexer_head_dim,
            ),
            dtype=torch.bfloat16,
            device=dev,
        )
        self.idx_k_tails = torch.zeros(
            (
                self.num_qsa_layers,
                state_slots,
                self.cfg.indexer_compress_ratio - 1,
                self.cfg.indexer_head_dim,
            ),
            dtype=torch.bfloat16,
            device=dev,
        )
        self.save_idx_k_tails = torch.zeros(
            (
                self.num_qsa_layers,
                save_slots,
                self.cfg.indexer_compress_ratio - 1,
                self.cfg.indexer_head_dim,
            ),
            dtype=torch.bfloat16,
            device=dev,
        )

        # GDN recurrent states (conv_states [L, S, 3, C] BF16, ssm_states [L, S, n_v, 128, 128] FP32)
        self.gdn_conv_states = torch.zeros(
            (self.num_gdn_layers, state_slots, 3, self.gdn_conv_dim),
            dtype=torch.bfloat16,
            device=dev,
        )
        self.save_gdn_conv_states = torch.zeros(
            (self.num_gdn_layers, save_slots, 3, self.gdn_conv_dim),
            dtype=torch.bfloat16,
            device=dev,
        )
        self.gdn_ssm_states = torch.zeros(
            (self.num_gdn_layers, state_slots, self.n_v_local, 128, 128),
            dtype=torch.float32,
            device=dev,
        )
        self._use_gdn_delta_rollback = (
            self.num_spec_tokens > 0 and self.ops.has_gdn_delta_rollback
        )
        save_ssm_slots = (
            min(self.max_seqs, self.mtp_max_batch_size)
            if self._use_gdn_delta_rollback
            else save_slots
        )
        self.save_gdn_ssm_states = torch.zeros(
            (self.num_gdn_layers, save_ssm_slots, self.n_v_local, 128, 128),
            dtype=torch.float32,
            device=dev,
        )
        self.save_gdn_ssm_deltas: torch.Tensor | None = (
            torch.zeros(
                (self.num_gdn_layers, save_ssm_slots, self.n_v_local, 3, 264),
                dtype=torch.float32,
                device=dev,
            )
            if self._use_gdn_delta_rollback
            else None
        )

        # PLE recurrent states
        self.ple_conv_state = torch.zeros(
            (state_slots, 9, hc_h), dtype=torch.bfloat16, device=dev
        )
        self.save_ple_conv_state = torch.zeros(
            (save_slots, 9, hc_h), dtype=torch.bfloat16, device=dev
        )
        self.ple_tok_hist = torch.full(
            (state_slots, 2), self.cfg.eos_token_id, dtype=torch.int64, device=dev
        )
        self.save_ple_tok_hist = torch.full(
            (save_slots, 2), self.cfg.eos_token_id, dtype=torch.int64, device=dev
        )

        # Hybrid APC recurrent checkpoint pools (GDN conv/SSM, PLE conv/tok_hist, QSA idx_k_tails)
        self._apc_gdn_ssm_states: torch.Tensor | None = None
        self._apc_gdn_conv_states: torch.Tensor | None = None
        self._apc_idx_k_tails: torch.Tensor | None = None
        self._apc_ple_conv_state: torch.Tensor | None = None
        self._apc_ple_tok_hist: torch.Tensor | None = None
        self._apc_restore_src_cpu: torch.Tensor | None = None
        self._apc_restore_src_npu: torch.Tensor | None = None
        self._apc_restore_dst_cpu: torch.Tensor | None = None
        self._apc_restore_dst_npu: torch.Tensor | None = None
        self._lcp_apc_meta_cpu: torch.Tensor | None = None
        self._lcp_apc_meta_npu: torch.Tensor | None = None
        self._lcp_apc_row_npu: torch.Tensor | None = None
        self._lcp_apc_dst_npu: torch.Tensor | None = None
        if self.num_recurrent_checkpoints > 0:
            n_ckpt = self.num_recurrent_checkpoints
            self._apc_gdn_ssm_states = torch.zeros(
                (self.num_gdn_layers, n_ckpt, self.n_v_local, 128, 128),
                dtype=torch.float32,
                device=dev,
            )
            self._apc_gdn_conv_states = torch.zeros(
                (self.num_gdn_layers, n_ckpt, 3, self.gdn_conv_dim),
                dtype=torch.bfloat16,
                device=dev,
            )
            self._apc_idx_k_tails = torch.zeros(
                (self.num_qsa_layers, n_ckpt, 3, self.cfg.indexer_head_dim),
                dtype=torch.bfloat16,
                device=dev,
            )
            self._apc_ple_conv_state = torch.zeros(
                (n_ckpt, 9, hc_h), dtype=torch.bfloat16, device=dev
            )
            self._apc_ple_tok_hist = torch.full(
                (n_ckpt, 2), self.cfg.eos_token_id, dtype=torch.int64, device=dev
            )
            self._apc_restore_src_cpu = torch.zeros(max_b, dtype=torch.int32, pin_memory=True)
            self._apc_restore_src_npu = torch.zeros(max_b, dtype=torch.int32, device=dev)
            self._apc_restore_dst_cpu = torch.zeros(max_b, dtype=torch.int32, pin_memory=True)
            self._apc_restore_dst_npu = torch.zeros(max_b, dtype=torch.int32, device=dev)
            self._lcp_apc_meta_cpu = torch.full((2, 2), -1, dtype=torch.int32, pin_memory=True)
            self._lcp_apc_meta_npu = torch.full((2,), -1, dtype=torch.int32, device=dev)
            self._lcp_apc_row_npu = self._lcp_apc_meta_npu[0:1]
            self._lcp_apc_dst_npu = self._lcp_apc_meta_npu[1:2]

        # Staging buffers (pinned host + NPU)
        self.token_ids_cpu = torch.zeros(mt, dtype=torch.int64, pin_memory=True)
        self.positions_cpu = torch.zeros(mt, dtype=torch.int32, pin_memory=True)
        self.req_slots_cpu = torch.full((max_b,), self.dummy_slot, dtype=torch.int32, pin_memory=True)
        self.slots_i64_cpu = torch.zeros(mt, dtype=torch.int64, pin_memory=True)
        self.slot_mapping_cpu = torch.full((mt,), -1, dtype=torch.int64, pin_memory=True)
        self.qsl_cpu = torch.zeros(max_b + 1, dtype=torch.int32, pin_memory=True)
        self.tok_to_seq_cpu = torch.zeros(mt, dtype=torch.int32, pin_memory=True)
        self.sample_rows_cpu = torch.zeros(self.sample_capacity, dtype=torch.int64, pin_memory=True)
        self.block_table_cpu = torch.full(
            (max_b, self.max_pages_per_seq), self.dummy_kv_page, dtype=torch.int32, pin_memory=True
        )
        self.rb_dst_cpu = torch.zeros(max_b, dtype=torch.int32, pin_memory=True)
        self.rb_src_cpu = torch.zeros(max_b, dtype=torch.int32, pin_memory=True)

        self.token_ids_npu = torch.zeros(mt, dtype=torch.int64, device=dev)
        self.positions_npu = torch.zeros(mt, dtype=torch.int32, device=dev)
        self.req_slots_npu = torch.full((max_b,), self.dummy_slot, dtype=torch.int32, device=dev)
        self.slots_i64_npu = torch.zeros(mt, dtype=torch.int64, device=dev)
        self.slot_mapping_npu = torch.full((mt,), -1, dtype=torch.int64, device=dev)
        self.qsl_npu = torch.zeros(max_b + 1, dtype=torch.int32, device=dev)
        self.tok_to_seq_npu = torch.zeros(mt, dtype=torch.int32, device=dev)
        # Immutable identity metadata for decode NPUGraphs (never overwritten by prefill/verify!)
        self.decode_qsl_npu = torch.arange(max_b + 1, dtype=torch.int32, device=dev)
        self.decode_tok_to_seq_npu = torch.arange(max_b, dtype=torch.int32, device=dev)
        self.sample_rows_npu = torch.zeros(self.sample_capacity, dtype=torch.int64, device=dev)
        self.block_table_npu = torch.full(
            (max_b, self.max_pages_per_seq), self.dummy_kv_page, dtype=torch.int32, device=dev
        )
        self.rb_dst_npu = torch.zeros(max_b, dtype=torch.int32, device=dev)
        self.rb_src_npu = torch.zeros(max_b, dtype=torch.int32, device=dev)
        self.slot_last_tok_npu = torch.zeros(state_slots, dtype=torch.int64, device=dev)

        # Single-copy contiguous packed H2D/D2H buffers (double-buffered on host by step parity)
        h2d_pack_seqs = min(max_b, QWEN4_PACKED_H2D_MAX_SEQS)
        h2d_pack_pages = ((min(self.max_pages_per_seq, QWEN4_PACKED_H2D_MAX_PAGES) + 7) & ~7)
        h2d_pack_cap = (
            2 * QWEN4_PACKED_H2D_MAX_ROWS
            + 3 * QWEN4_PACKED_H2D_MAX_SEQS
            + 32
            + h2d_pack_seqs * h2d_pack_pages
        )
        self._h2d_pack_cpu = torch.zeros((2, h2d_pack_cap), dtype=torch.int32, pin_memory=True)
        self._h2d_pack_np = [self._h2d_pack_cpu[0].numpy(), self._h2d_pack_cpu[1].numpy()]
        self._h2d_pack_npu = torch.zeros(h2d_pack_cap, dtype=torch.int32, device=dev)

        d2h_pack_cap = 2 * max(self.sample_capacity, 1) + QWEN4_PACKED_D2H_MAX_K * max_b + 32
        self._d2h_pack_cpu = torch.zeros((2, d2h_pack_cap), dtype=torch.int32, pin_memory=True)
        self._d2h_pack_np = [self._d2h_pack_cpu[0].numpy(), self._d2h_pack_cpu[1].numpy()]
        self._d2h_pack_npu = torch.zeros(d2h_pack_cap, dtype=torch.int32, device=dev)
        self._default_stream_ptr = int(torch.npu.default_stream(dev).npu_stream)

        # Forward activation workspaces (reused across layers & NPUGraph captures)
        mt_pad = ((mt + self.world_size - 1) // self.world_size) * self.world_size
        self.hyper_buf = torch.empty((mt_pad, hc_h), dtype=torch.bfloat16, device=dev)
        self.hc_norm_buf = torch.zeros((mt_pad, hc_h), dtype=torch.bfloat16, device=dev)
        self._hc_down_out_dim = ((self.cfg.hc_lowrank + self.cfg.hc_count + 31) // 32) * 32
        self.hc_down_buf = torch.empty((mt_pad, self._hc_down_out_dim), dtype=torch.bfloat16, device=dev)
        self.hc_up_buf = torch.empty(
            (max(512, mt_pad // max(1, self.world_size)), hc_h),
            dtype=torch.bfloat16,
            device=dev,
        )
        self.hc_low_buf = torch.empty((mt_pad, self.cfg.hc_lowrank), dtype=torch.bfloat16, device=dev)
        self.hc_inj_buf = torch.empty((mt_pad, self.cfg.hc_count), dtype=torch.bfloat16, device=dev)
        self.hc_mixed_buf = torch.empty((mt_pad, h), dtype=torch.bfloat16, device=dev)
        qkv_proj_max_dim = max(
            ((self.gdn_proj_dim + 31) // 32) * 32,
            ((self.qkv_idx_dim + 31) // 32) * 32,
        )
        self.qkv_proj_buf = torch.empty(
            (mt, qkv_proj_max_dim), dtype=torch.bfloat16, device=dev
        )
        self.attn_partial_buf = torch.empty((mt_pad, h), dtype=torch.bfloat16, device=dev)
        self._moe_rs_dim = ((self.cfg.num_experts + 1 + 2 * self.sh_inter_local + 31) // 32) * 32
        self.moe_rs_buf = torch.empty((mt, self._moe_rs_dim), dtype=torch.bfloat16, device=dev)
        self.ar_out_buf = torch.empty((mt_pad, h), dtype=torch.bfloat16, device=dev)
        self.sp_ag_buf = torch.empty((mt_pad, h), dtype=torch.bfloat16, device=dev)
        self.sp_rs_buf = torch.empty((mt_pad // self.world_size, h), dtype=torch.bfloat16, device=dev)
        self.target_multi_hidden_buf = torch.empty((mt_pad, hc_h), dtype=torch.bfloat16, device=dev)

        # PLE workspaces
        self.ple_triples_buf = torch.zeros((mt, 3), dtype=torch.int64, device=dev)
        self.ple_emb_buf = torch.empty((mt, h), dtype=torch.bfloat16, device=dev)
        self.ple_gv_buf = torch.empty((mt, hc_h), dtype=torch.bfloat16, device=dev)
        self.ple_gvn_buf = torch.empty((mt, hc_h), dtype=torch.bfloat16, device=dev)

        # GDN workspaces
        self.gdn_conv_out_buf = torch.empty((mt, self.gdn_conv_dim), dtype=torch.bfloat16, device=dev)
        self.gdn_out_buf = torch.empty(
            (mt, self.n_v_local, self.cfg.linear_value_head_dim), dtype=torch.bfloat16, device=dev
        )
        self.gdn_y_chunk_buf = torch.empty(
            (mt, self.n_v_local, self.cfg.linear_value_head_dim), dtype=torch.bfloat16, device=dev
        )
        self.gdn_prefill_q: torch.Tensor | None = (
            torch.empty((mt, self.n_k_local, 128), dtype=torch.bfloat16, device=dev)
            if self.has_chunk_gdn
            else None
        )
        self.gdn_prefill_k: torch.Tensor | None = (
            torch.empty((mt, self.n_k_local, 128), dtype=torch.bfloat16, device=dev)
            if self.has_chunk_gdn
            else None
        )
        self.gdn_prefill_v: torch.Tensor | None = (
            torch.empty((mt, self.n_v_local, 128), dtype=torch.bfloat16, device=dev)
            if self.has_chunk_gdn
            else None
        )
        self.gdn_prefill_beta: torch.Tensor | None = (
            torch.empty((mt, self.n_v_local), dtype=torch.bfloat16, device=dev)
            if self.has_chunk_gdn
            else None
        )
        self.gdn_prefill_g: torch.Tensor | None = (
            torch.empty((mt, self.n_v_local), dtype=torch.float32, device=dev)
            if self.has_chunk_gdn
            else None
        )
        self.gdn_prefill_init_s: torch.Tensor | None = (
            torch.empty((max_b, self.n_v_local, 128, 128), dtype=torch.bfloat16, device=dev)
            if self.has_chunk_gdn
            else None
        )

        # QSA workspaces
        self.q_buf = torch.empty((mt, self.n_q_local, self.cfg.head_dim), dtype=torch.bfloat16, device=dev)
        self.gate_buf = torch.empty((mt, self.n_q_local, self.cfg.head_dim), dtype=torch.bfloat16, device=dev)
        self.idx_q_buf = torch.empty(
            (mt, self.cfg.indexer_n_heads, self.cfg.indexer_head_dim), dtype=torch.bfloat16, device=dev
        )
        self.attn_out_buf = torch.empty(
            (mt, self.n_q_local, self.cfg.head_dim), dtype=torch.bfloat16, device=dev
        )
        self.q_kv_sub_buf: torch.Tensor | None = (
            torch.empty(
                (self.n_kv_local, mt, self.n_q_per_kv, self.cfg.head_dim),
                dtype=torch.bfloat16,
                device=dev,
            )
            if self.n_kv_local > 1
            else None
        )
        self.attn_kv_sub_buf: torch.Tensor | None = (
            torch.empty(
                (self.n_kv_local, mt, self.n_q_per_kv, self.cfg.head_dim),
                dtype=torch.bfloat16,
                device=dev,
            )
            if self.n_kv_local > 1
            else None
        )
        self.gqa_part_o = torch.empty(
            (16, 16, self.n_q_local, self.cfg.head_dim), dtype=torch.float32, device=dev
        )
        self.gqa_part_m = torch.empty((16, 16, self.n_q_local), dtype=torch.float32, device=dev)
        self.gqa_part_l = torch.empty((16, 16, self.n_q_local), dtype=torch.float32, device=dev)
        self.idx_scores_buf = torch.empty(
            (min(mt, 256), min(self.max_idx_blocks, 32768)), dtype=torch.float32, device=dev
        )
        self.idx_blk_arange = torch.arange(
            min(self.max_idx_blocks, 32768), dtype=torch.int32, device=dev
        )
        self.sparse_kv_stride = self.topk_blocks * self.cfg.indexer_compress_ratio + (
            self.cfg.indexer_compress_ratio - 1
        )
        lc_max_rows = min(max(max_b, self.sample_capacity, 256), mt)
        self.sparse_k_buf = torch.empty(
            (lc_max_rows, self.sparse_kv_stride, 1, self.cfg.head_dim), dtype=torch.bfloat16, device=dev
        )
        self.sparse_v_buf = torch.empty(
            (lc_max_rows, self.sparse_kv_stride, 1, self.cfg.head_dim), dtype=torch.bfloat16, device=dev
        )

        # MoE workspaces
        self.moe_topk_w = torch.empty((mt, self.cfg.num_experts_per_tok), dtype=torch.float32, device=dev)
        self.moe_topk_ids = torch.empty((mt, self.cfg.num_experts_per_tok), dtype=torch.int32, device=dev)
        self.moe_shared_gate = torch.empty((mt, 1), dtype=torch.bfloat16, device=dev)
        self.moe_shared_act = torch.empty((mt, self.sh_inter_local), dtype=torch.bfloat16, device=dev)
        self.moe_zero_row = torch.zeros((1, h), dtype=torch.bfloat16, device=dev)
        self.moe_partial_buf = torch.empty((mt_pad, h), dtype=torch.bfloat16, device=dev)
        self.mix_moe_ws: Qwen4MixMoeWorkspace | None = (
            Qwen4MixMoeWorkspace(
                max_tokens=4096 if not self.use_hybrid_w8a8_gmm_prefill else 512,
                hidden_size=h,
                inter_size=self.cfg.moe_intermediate_size,
                max_slots=768,
                device=dev,
            )
            if self.use_mix_w8a8_moe
            else None
        )

        # Logits, top-2 output & stochastic sampling staging buffers
        sc = self.sample_capacity
        self.local_logits_buf = torch.empty((sc, self.vocab_per_rank), dtype=torch.bfloat16, device=dev)
        self.out_tokens_npu = torch.zeros((sc, 2), dtype=torch.int32, device=dev)
        self.out_logprobs_npu = torch.zeros((sc, 2), dtype=torch.int32, device=dev)
        self.out_tokens_cpu = torch.zeros((2, sc, 2), dtype=torch.int32, pin_memory=True)
        self.out_logprobs_cpu = torch.zeros((2, sc, 2), dtype=torch.int32, pin_memory=True)
        self._out_tokens_np = [self.out_tokens_cpu[0].numpy(), self.out_tokens_cpu[1].numpy()]
        self._out_logprobs_np = [self.out_logprobs_cpu[0].numpy(), self.out_logprobs_cpu[1].numpy()]

        self._samp_temp_cpu = torch.zeros(sc, dtype=torch.float32, pin_memory=True)
        self._samp_top_p_cpu = torch.ones(sc, dtype=torch.float32, pin_memory=True)
        self._samp_top_k_cpu = torch.zeros(sc, dtype=torch.int32, pin_memory=True)
        self._samp_seed_cpu = torch.zeros(sc, dtype=torch.int64, pin_memory=True)
        self._samp_slots_cpu = torch.zeros(sc, dtype=torch.int64, pin_memory=True)
        self._samp_pres_cpu = torch.zeros(sc, dtype=torch.float32, pin_memory=True)
        self._samp_freq_cpu = torch.zeros(sc, dtype=torch.float32, pin_memory=True)
        self._samp_reset_cpu = torch.zeros(sc, dtype=torch.uint8, pin_memory=True)
        self._samp_temp_np = self._samp_temp_cpu.numpy()
        self._samp_top_p_np = self._samp_top_p_cpu.numpy()
        self._samp_top_k_np = self._samp_top_k_cpu.numpy()
        self._samp_seed_np = self._samp_seed_cpu.numpy()
        self._samp_slots_np = self._samp_slots_cpu.numpy()
        self._samp_pres_np = self._samp_pres_cpu.numpy()
        self._samp_freq_np = self._samp_freq_cpu.numpy()
        self._samp_reset_np = self._samp_reset_cpu.numpy()
        self._samp_temp_npu = torch.zeros(sc, dtype=torch.float32, device=dev)
        self._samp_top_p_npu = torch.ones(sc, dtype=torch.float32, device=dev)
        self._samp_top_k_npu = torch.zeros(sc, dtype=torch.int32, device=dev)
        self._samp_seed_npu = torch.zeros(sc, dtype=torch.int64, device=dev)
        self._samp_slots_npu = torch.zeros(sc, dtype=torch.int64, device=dev)
        self._samp_pres_npu = torch.zeros(sc, dtype=torch.float32, device=dev)
        self._samp_freq_npu = torch.zeros(sc, dtype=torch.float32, device=dev)
        self._samp_reset_npu = torch.zeros(sc, dtype=torch.uint8, device=dev)

    def _resolve_p2p_ar_handles(
        self, rows: int, *, is_moe: bool = False
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        comm = self.comm
        mode = select_qwen4_p2p_ar_mode(
            rows,
            self.cfg.hidden_size,
            self.world_size,
            p2p_enabled=bool(
                comm._p2p_enabled
                and comm._p2p_peer_ptrs is not None
                and comm._p2p_epoch is not None
            ),
            is_atlas_a2=self._is_atlas_a2,
            is_ascend_950=self._is_ascend_950,
            is_moe=is_moe,
        )
        if mode == "p2p":
            return comm._p2p_peer_ptrs, comm._p2p_epoch
        return None, None

    def _resolve_p2p_rs_hc_mc_handles(
        self, local_rows: int
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        comm = self.comm
        if self.ops.has_p2p_rs_hc_combine_rmsnorm_mc and should_use_qwen4_p2p_rs_hc_mc(
            local_rows,
            self.cfg.hidden_size,
            self.world_size,
            p2p_mc_enabled=bool(
                comm._p2p_mc_enabled
                and comm._p2p_mc_peer_ptrs is not None
                and comm._p2p_mc_epoch is not None
            ),
            rs_chunk_cap_bytes=comm._max_mc_rs_chunk_bytes,
            has_hccl_group=comm.hccl_group is not None,
        ):
            return comm._p2p_mc_peer_ptrs, comm._p2p_mc_epoch
        return None, None
