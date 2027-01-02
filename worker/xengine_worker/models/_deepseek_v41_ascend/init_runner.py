# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Initialization and weight-loading entrypoints for DeepSeekV41AscendStepRunner."""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import time
from typing import Any
import torch
import torch.distributed as dist
from xengine_worker.ascend_config import (
    cube_moe_route_ws_int32_elems,
    wrap_guarded_mega_moe,
)
from xengine_worker.env_config import WorkerRuntimeConfig
from xengine_worker.kernels_ascend import dsv41_ascend_ops as ascend_ops
from xengine_worker.kernels_ascend.hccl_collectives import (
    AscendHcclCollectives,
    init_hccl_group,
)
from xengine_worker.models._deepseek_v41_common import _precompute_cos_sin_np
from xengine_worker.models._deepseek_v41_ascend_weights import (
    _AscendLayerWeights as _AscendLayerWeights,
    init_deepseek_v41_ascend_synthetic_weights,
    load_deepseek_v41_ascend_safetensors_weights,
)
from xengine_worker.models.deepseek_v41_ascend_dspark import DeepSeekV41AscendDSparkDrafter
from xengine_worker.multimodal import (
    DeepSeekV41VisionConfig,
    DeepSeekV41VisionTower,
    SlotMultimodalState,
)
from xengine_worker.sampler import SlotPenaltyState
from xengine_worker.shm_bridge import ShmBridge

class _DeepSeekV41InitMixin:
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
        import torch_npu

        del allreduce_name, allreduce_blocks, allreduce_threads
        t0 = time.monotonic()
        self.model_dir = Path(model_dir)
        self.rank = int(rank)
        self.bridge = bridge
        self.geometry = bridge.superblock.geometry
        self.world_size = int(self.geometry.world_size)
        self.runtime_config = (
            WorkerRuntimeConfig.from_env() if runtime_config is None else runtime_config
        )
        self.ascend_cfg = self.runtime_config.ascend
        self.spec_method = self.runtime_config.spec_method
        self.num_spec_tokens = int(self.runtime_config.num_spec_tokens)
        self.spec_high_batch_threshold = int(self.runtime_config.spec_high_batch_threshold)
        self.spec_high_batch_tokens = int(self.runtime_config.spec_high_batch_tokens)
        self._high_batch_verify_width: int = (
            self.spec_high_batch_tokens + 1
            if (
                self.spec_high_batch_threshold > 0
                and 0 < self.spec_high_batch_tokens < self.num_spec_tokens
            )
            else 0
        )
        self.dspark_enabled = self.spec_method == "dspark" and self.num_spec_tokens > 0

        # 16-die Ascend 910C (8 dual-die cards = 1.0 TiB HBM):
        # - Attention, Compressor, Indexer, mHC, and LM Head run DP=2 x TP=8 (default) or
        #   DP=4 x TP=4 (`XENGINE_ASCEND_DP_SIZE=4`, 2x smaller Attention & 4-die TP collectives)
        # - Routed MoE runs full EP=16 (24 full experts/die, zero TP slicing).
        if self.world_size == 16:
            req_dp = int(self.ascend_cfg.dp_size)
            if not self.ascend_cfg.enable_dp_attn or req_dp == 1:
                self.dp_size = 1
                self.tp_size = 16
                self.ep_size = 1
                self.moe_ep_size = 16
            elif req_dp == 4:
                self.dp_size = 4
                self.tp_size = 4
                self.ep_size = 4
                self.moe_ep_size = 16
            else:
                self.dp_size = 2
                self.tp_size = 8
                self.ep_size = 2
                self.moe_ep_size = 16
        elif self.world_size == 8:
            eff_dp = ascend_ops.resolve_ascend_dp_size(
                int(self.ascend_cfg.dp_size),
                world_size=self.world_size,
                enable_dp_attn=self.ascend_cfg.enable_dp_attn,
            )
            if eff_dp == 2:
                self.dp_size = 2
                self.tp_size = 4
                self.ep_size = 2
                self.moe_ep_size = 8
            else:
                self.dp_size = 1
                self.tp_size = 8
                self.ep_size = 1
                self.moe_ep_size = 8
        else:
            self.tp_size = self.world_size
            self.ep_size = 1
            self.dp_size = 1
            self.moe_ep_size = 1
        self.tp_rank = self.rank % self.tp_size
        self.ep_rank = self.rank // self.tp_size
        self.dp_rank = self.ep_rank
        self.moe_ep_rank = self.rank if self.moe_ep_size == self.world_size else self.ep_rank
        self.use_dp_attn: bool = self.dp_size >= 2
        self._sparse_attn_backend: str = ascend_ops.resolve_sparse_attn_backend(
            self.ascend_cfg.sparse_attn_backend
        )
        self.pp_size: int = 1
        self.is_first_pp: bool = True
        self.is_last_pp: bool = True
        self.is_result_rank: bool = self.rank == 0
        self._closed: bool = False
        base_triton_cache = os.environ.get("TRITON_CACHE_DIR", "").strip()
        if not base_triton_cache:
            base_triton_cache = os.path.join(os.path.expanduser("~"), ".triton", "cache")
        rank_cache_suffix = f"rank_{self.rank}"
        if os.path.basename(base_triton_cache.rstrip("/")) != rank_cache_suffix:
            os.environ["TRITON_CACHE_DIR"] = os.path.join(base_triton_cache, rank_cache_suffix)

        import multiprocessing

        # CANN's lazy `tbe.common.repository_manager` calls `mp.Manager()` during
        # first aclop (`npu_format_cast`). Force `spawn` so it never `fork()`s a
        # multi-threaded HCCL/aclrt worker process (which deadlocks on mutexes).
        multiprocessing.set_start_method("spawn", force=True)
        torch.npu.set_device(self.rank)
        torch.npu.set_compile_mode(jit_compile=False)
        self.device = torch.device("npu", self.rank)

        # Build/load custom Ascend C kernels on rank 0 first if enabled.
        ascend_ops.set_ascend_no_aclnn_mode(self.ascend_cfg.no_aclnn)
        if self.ascend_cfg.enable_ascendc_ops and self.rank == 0:
            ascend_ops.get_ascend_ops_extension(
                aot_ops_lib=self.ascend_cfg.aot_ops_lib,
                allow_build=self.ascend_cfg.enable_ascendc_ops,
            )
            self._op_dispatch = ascend_ops.get_ascend_op_dispatch(
                refresh=True,
                aot_ops_lib=self.ascend_cfg.aot_ops_lib,
                allow_build=self.ascend_cfg.enable_ascendc_ops,
            )
            from xengine_worker.kernels_ascend.aclrt_runtime import probe_ascend_capabilities

            caps = probe_ascend_capabilities(
                aot_ops_lib=self.ascend_cfg.aot_ops_lib, device_id=self.rank
            )
            print(
                f"DeepSeekV41AscendStepRunner: capabilities {caps.format_summary()} "
                f"dispatch({self._op_dispatch.format_summary()})",
                flush=True,
            )

        self.hccl_group = init_hccl_group(
            rank=self.rank,
            world_size=self.world_size,
            dist_init_file=dist_init_file,
            hccl_op_expansion_mode=self.ascend_cfg.hccl_op_expansion_mode,
        )
        if self.world_size > 1 and self.hccl_group is not None:
            dist.barrier(group=self.hccl_group)
        if self.ascend_cfg.enable_ascendc_ops and self.rank != 0:
            ascend_ops.get_ascend_ops_extension(
                aot_ops_lib=self.ascend_cfg.aot_ops_lib,
                allow_build=False,
            )
        if (
            self.ascend_cfg.enable_ascendc_ops
            and not ascend_ops.is_ascendc_available(
                aot_ops_lib=self.ascend_cfg.aot_ops_lib,
                allow_build=False,
            )
            and not ascend_ops.mega_moe_uses_mxfp4()
        ):
            detail = ascend_ops.last_ascendc_error()
            cause = f" Cause: {detail}" if detail else ""
            raise RuntimeError(
                "XENGINE_ASCEND_ENABLE_ASCENDC_OPS is enabled but custom Ascend C kernel library "
                "failed to load; refusing silent FP32 vector fallback "
                f"(set XENGINE_ASCEND_ENABLE_ASCENDC_OPS=0 to explicitly opt out).{cause}"
            )
        if self.ep_size > 1 and self.hccl_group is not None:
            tp_groups = [
                dist.new_group(ranks=list(range(ep_i * self.tp_size, (ep_i + 1) * self.tp_size)))
                for ep_i in range(self.ep_size)
            ]
            self.tp_group = tp_groups[self.ep_rank]
            dp_groups = [
                dist.new_group(ranks=[ep_i * self.tp_size + t_i for ep_i in range(self.ep_size)])
                for t_i in range(self.tp_size)
            ]
            self.dp_group = dp_groups[self.tp_rank]
            dist.barrier(group=self.hccl_group)
        else:
            self.tp_group = self.hccl_group
            self.dp_group = None
        self._op_dispatch = ascend_ops.get_ascend_op_dispatch(
            refresh=True,
            aot_ops_lib=self.ascend_cfg.aot_ops_lib,
            allow_build=False,
        )

        # Parse DeepSeek-V4.1 config.json
        raw_cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        tcfg: dict[str, Any] = raw_cfg.get("text_config", raw_cfg)
        self.vocab_size = int(tcfg["vocab_size"])
        self.vocab_per_rank = self.vocab_size // self.tp_size
        self.hidden_size = int(tcfg["hidden_size"])
        self.moe_inter_size = int(tcfg["moe_intermediate_size"])
        self.inter_per_rank = self.moe_inter_size // self.tp_size
        self.num_layers = int(tcfg["num_hidden_layers"])
        self.num_heads = int(tcfg["num_attention_heads"])
        self.local_heads = self.num_heads // self.tp_size
        self.head_dim = int(tcfg["head_dim"])
        self.rope_dim = int(tcfg["qk_rope_head_dim"])
        self.q_lora_rank = int(tcfg["q_lora_rank"])
        self.o_groups = int(tcfg.get("o_groups", 8))
        self.o_lora_rank = int(tcfg.get("o_lora_rank", 1024))
        self.window_size = int(tcfg.get("sliding_window", 128))
        self.norm_eps = float(tcfg.get("rms_norm_eps", 1.0e-20))
        self.sm_scale = float(self.head_dim**-0.5)

        self.n_routed_experts = int(tcfg["n_routed_experts"])
        self.local_num_experts = self.n_routed_experts // self.moe_ep_size
        self.expert_start_id = self.moe_ep_rank * self.local_num_experts
        self.expert_end_id = self.expert_start_id + self.local_num_experts
        self.expert_inter_size = (
            self.moe_inter_size
            if self.moe_ep_size == self.world_size and self.moe_ep_size > 1
            else self.inter_per_rank
        )
        self.num_experts_per_tok = int(tcfg["num_experts_per_tok"])
        self.routed_scaling_factor = float(tcfg.get("routed_scaling_factor", 1.5))
        self.swiglu_limit = float(tcfg.get("swiglu_limit", 10.0))
        self.compress_ratios = tuple(
            int(x) for x in tcfg.get("compress_ratios", [0] * self.num_layers)
        )
        self.hc_mult = int(tcfg.get("hc_mult", 4))
        self.hc_sinkhorn_iters = int(tcfg.get("hc_sinkhorn_iters", 20))
        self.hc_eps = float(tcfg.get("hc_eps", 1.0e-6))

        # Compressor + DSA Sparse Indexer + Engram V2 config
        self.kv_source_layers = tuple(int(x) for x in tcfg.get("kv_source_layer_ids", ()))
        self.index_source_layers = tuple(int(x) for x in tcfg.get("index_source_layer_ids", ()))
        self.index_n_heads = int(tcfg.get("index_n_heads", 32))
        self.index_local_heads = max(1, self.index_n_heads // self.tp_size)
        self.index_head_dim = int(tcfg.get("index_head_dim", 128))
        self.index_topk = int(tcfg.get("index_topk", 512))
        self.index_weight_scale = float(self.index_head_dim**-0.5)
        self.candidate_source_layer = int(tcfg.get("candidate_source_layer_id", -1))
        self.candidate_block_size = int(tcfg.get("candidate_block_size", 16))
        self.candidate_topk_blocks = int(tcfg.get("candidate_topk_blocks", 2048))

        self.engram_layer_ids = tuple(int(x) for x in tcfg.get("engram_layer_ids", ()))
        self.engram_num_embeddings = tuple(int(x) for x in tcfg.get("engram_num_embeddings", ()))
        self.engram_max_ngram = int(tcfg.get("engram_max_ngram_size", 4))
        self.engram_n_heads = int(tcfg.get("engram_n_heads", 8))
        self.engram_head_dim = int(tcfg.get("engram_head_dim", 256))
        self.engram_pad_id = int(tcfg.get("engram_pad_token_id", 2))
        self.engram_vocab_size = int(tcfg.get("engram_vocab_size", 16000000))
        self.engram_compressed_vocab = int(tcfg.get("engram_compressed_vocab_size", 99092))
        self.engram_token_map_npu: torch.Tensor | None = None
        self.engram_mult_npu: torch.Tensor | None = None
        self.engram_primes_npu: torch.Tensor | None = None
        self.engram_offsets_npu: torch.Tensor | None = None
        self.engram_pad_comp_id: int = 0

        # Native 3-layer DSpark (`mtp.0..2` + `markov_head`) speculative drafter config
        self.num_mtp_layers: int = 3
        self.dspark_noise_token_id: int = int(tcfg.get("dspark_noise_token_id", 128799))
        self.dspark_target_layers: tuple[int, ...] = tuple(
            int(x) for x in tcfg.get("dspark_target_layer_ids", (37, 38, 39))
        )
        self.dspark_markov_rank: int = int(tcfg.get("dspark_markov_rank", 256))
        self.dspark_n_experts: int = int(tcfg.get("dspark_n_routed_experts", 128))
        self.dspark_top_k: int = int(tcfg.get("dspark_num_experts_per_tok", 3))
        if self.moe_ep_size > 1:
            d_per_ep = self.dspark_n_experts // self.moe_ep_size
            self.dspark_expert_start_id = self.moe_ep_rank * d_per_ep
            self.dspark_expert_end_id = (self.moe_ep_rank + 1) * d_per_ep
        else:
            self.dspark_expert_start_id = 0
            self.dspark_expert_end_id = self.dspark_n_experts
        self.mtp_layers: list[_AscendLayerWeights] = []
        self.mtp_wkv_fused_bf16: torch.Tensor | None = None
        self.mtp_wkv_fused_mxfp8: torch.Tensor | None = None
        self.mtp_wkv_fused_mxfp8_sf: torch.Tensor | None = None
        self.dspark_main_proj_mxfp8: torch.Tensor | None = None
        self.dspark_main_proj_mxfp8_sf: torch.Tensor | None = None
        self.dspark_drafter: DeepSeekV41AscendDSparkDrafter | None = None

        # Geometry & KV sizing
        self.max_seqs = int(self.geometry.max_seqs)
        self.max_step_tokens = int(self.geometry.max_step_tokens)
        raw_local_step = (
            max(4096, (self.max_step_tokens + self.dp_size - 1) // self.dp_size)
            if (self.use_dp_attn and self.dp_size > 1 and self.max_step_tokens > 4096)
            else self.max_step_tokens
        )
        self.max_graph_bucket = min(self.max_seqs, int(bridge.superblock.max_decode_graph_seqs))
        self._local_max_r: int = ((max(raw_local_step, self.max_graph_bucket, 128) + 15) // 16) * 16
        expected_dp = self.ascend_cfg.scheduler_attention_dp_width
        if expected_dp > 0:
            actual_dp = self.dp_size if self.use_dp_attn else 1
            if actual_dp != expected_dp:
                raise RuntimeError(
                    f"Scheduler/worker DP topology mismatch: scheduler attention_dp_width={expected_dp} "
                    f"!= worker effective dp_size={actual_dp} (use_dp_attn={self.use_dp_attn})"
                )
        self.num_kv_pages = int(num_kv_pages)
        self.max_model_len = min(
            int(self.runtime_config.max_model_len),
            int(self.geometry.max_pages_per_seq) * 128,
        )
        assert self.max_model_len < (1 << 24), (
            f"max_model_len={self.max_model_len} exceeds float32 exact integer range (2^24) "
            "required for AI Core Sort32 indexer sorting"
        )
        self.bt_width = min(
            int(self.geometry.max_pages_per_seq),
            (self.max_model_len + 127) // 128,
        )

        use_file_p2p_boot = self.world_size > 1 and (
            self.ascend_cfg.p2p_bootstrap_mode == "file"
            or (self.ascend_cfg.p2p_bootstrap_mode == "auto" and self.ascend_cfg.no_aclnn)
        )
        p2p_store_dir = Path(f"{dist_init_file}.p2p_ipc")
        world_p2p_boot = None
        tp_p2p_boot = None
        dp_p2p_boot = None
        if use_file_p2p_boot:
            from xengine_worker.kernels_ascend.aclrt_runtime import FileP2pBootstrap

            world_p2p_boot = FileP2pBootstrap(
                p2p_store_dir, rank=self.rank, world_size=self.world_size, namespace="world"
            )
            if self.ep_size > 1:
                tp_p2p_boot = FileP2pBootstrap(
                    p2p_store_dir,
                    rank=self.tp_rank,
                    world_size=self.tp_size,
                    namespace=f"tp_ep{self.ep_rank}",
                )
                dp_p2p_boot = FileP2pBootstrap(
                    p2p_store_dir,
                    rank=self.dp_rank,
                    world_size=self.dp_size,
                    namespace=f"dp_tp{self.tp_rank}",
                )

        self.comm = AscendHcclCollectives(
            rank=self.rank,
            world_size=self.world_size,
            device=self.device,
            hccl_group=self.hccl_group,
            hccl_op_expansion_mode=self.ascend_cfg.hccl_op_expansion_mode,
            max_top2_rows=max(self._local_max_r, 512),
            p2p_bootstrap=world_p2p_boot,
        )
        if self.ep_size > 1:
            self.tp_comm = AscendHcclCollectives(
                rank=self.tp_rank,
                world_size=self.tp_size,
                device=self.device,
                hccl_group=self.tp_group,
                hccl_op_expansion_mode=self.ascend_cfg.hccl_op_expansion_mode,
                max_top2_rows=max(self._local_max_r, 512),
                enable_mc_p2p=True,
                p2p_bootstrap=tp_p2p_boot,
            )
            self.dp_comm = AscendHcclCollectives(
                rank=self.dp_rank,
                world_size=self.dp_size,
                device=self.device,
                hccl_group=self.dp_group,
                hccl_op_expansion_mode=self.ascend_cfg.hccl_op_expansion_mode,
                max_top2_rows=max(self._local_max_r, 512),
                p2p_bootstrap=dp_p2p_boot,
            )
        else:
            self.tp_comm = self.comm
            self.dp_comm = self.comm

        # Pre-warm all collective primitives (AllReduce, AllGather, ReduceScatter) on
        # `comm`, `tp_comm`, and `dp_comm` while full HBM is free so HCCL allocates its
        # internal IPC/ring buffers eagerly rather than lazily during NPUGraph capture.
        if self.world_size > 1 and self.hccl_group is not None and self.device.type == "npu":
            from xengine_worker.ascend_config import mxfp8_router_packed_bytes

            _wb = mxfp8_router_packed_bytes(self.hidden_size, self.num_experts_per_tok)
            _w_ar = torch.zeros((64, self.hidden_size), dtype=torch.bfloat16, device=self.device)
            self.comm.all_reduce_bf16(_w_ar, output=_w_ar)
            if self.ep_size > 1:
                self.tp_comm.all_reduce_bf16(_w_ar, output=_w_ar)
                _warm_rows = max(2048, self._local_max_r)
                _warm_chunk = (_warm_rows + self.tp_size - 1) // self.tp_size
                _tp_loc = torch.zeros((_warm_chunk, _wb), dtype=torch.int8, device=self.device)
                _tp_all = torch.zeros(
                    (_warm_chunk * self.tp_size, _wb), dtype=torch.int8, device=self.device
                )
                self.tp_comm.all_gather_bytes(_tp_loc, output=_tp_all)
                _dp_all = torch.zeros(
                    (_warm_chunk * self.tp_size * self.dp_size, _wb),
                    dtype=torch.int8,
                    device=self.device,
                )
                self.dp_comm.all_gather_bytes(_tp_all, output=_dp_all)
                _rs_dp_in = torch.zeros(
                    (_warm_rows * self.dp_size, self.hidden_size),
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                _rs_dp_out = torch.zeros(
                    (_warm_rows, self.hidden_size), dtype=torch.bfloat16, device=self.device
                )
                self.dp_comm.reduce_scatter_bf16(_rs_dp_in, output=_rs_dp_out)
                _rs_tp_out = torch.zeros(
                    (_warm_rows // self.tp_size, self.hidden_size),
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                self.tp_comm.reduce_scatter_bf16(_rs_dp_out, output=_rs_tp_out)
                self.tp_comm.all_gather_bf16(_rs_tp_out, output=_rs_dp_out)
                del _tp_loc, _tp_all, _dp_all, _rs_dp_in, _rs_dp_out, _rs_tp_out
            del _w_ar
            torch.npu.synchronize(self.device)
            torch.npu.empty_cache()

        # Optional CANN 9.2+ 16-Die MegaMoE (single-kernel Dispatch + W8A8 GMM1 +
        # Clipped SwiGLU + Quant + W8A8 GMM2 + Combine). Auto-enabled when
        # `cann_ops_transformer` loads cleanly on 16-Die DP+EP; set
        # XENGINE_ASCEND_MEGA_MOE=0 to disable.
        self._mega_moe_op: Any | None = None
        self._mega_moe_sym_buf: Any | None = None
        self._mega_moe_enabled: bool = False
        self._mega_w4a8_enabled: bool = False
        self._mega_mxfp4_enabled: bool = False
        self._gmm_mxfp4_enabled: bool = False
        self._mega_moe_max_tok_per_die: int = 0
        # Cap per-call MegaMoE tokens/die to 512: CANN 9.3 aclnnMegaMoe allocates >2 GiB
        # workspace (>INT32_MAX) and exceeds 128 MiB HCCL_BUFFSIZE at m_chunk >= 937 (DP>=4 l4k),
        # causing AIV MTE SMMU faults; larger eager prefills sub-batch cleanly in <=512 slices.
        self._mega_moe_call_chunk: int = 512
        self._cube_moe_enabled: bool = False
        self._cube_w4a8_enabled: bool = False
        self._rawops_w4a8_moe_enabled: bool = False
        self._mix_mla_max_b: int = int(os.environ.get("XENGINE_ASCEND_MIX_MLA_MAX_B", "2"))
        self._cube_moe_max_slots: int = 128
        self._cube_x_all_bf16_buf: torch.Tensor | None = None
        self._cube_topk_ids_all_buf: torch.Tensor | None = None
        self._cube_topk_w_all_buf: torch.Tensor | None = None
        self._cube_x_pack_buf: torch.Tensor | None = None
        self._cube_x_ag_buf: torch.Tensor | None = None
        self._cube_slot_eid_buf: torch.Tensor | None = None
        self._cube_slot_cnt_buf: torch.Tensor | None = None
        self._cube_slot_tok_buf: torch.Tensor | None = None
        self._cube_slot_xsc_buf: torch.Tensor | None = None
        self._cube_tok_map_buf: torch.Tensor | None = None
        self._cube_num_act_buf: torch.Tensor | None = None
        self._cube_route_ws_buf: torch.Tensor | None = None
        self._cube_a13_zz_buf: torch.Tensor | None = None
        self._cube_c13_i32_buf: torch.Tensor | None = None
        self._cube_a2_zz_buf: torch.Tensor | None = None
        self._cube_a2_sc_buf: torch.Tensor | None = None
        self._cube_c2_i32_buf: torch.Tensor | None = None
        self._cube_y_all_buf: torch.Tensor | None = None
        self._cube_moe_out_buf: torch.Tensor | None = None
        self._cube_ep_comm: AscendHcclCollectives | None = None
        self._dspark_mega_moe_sym_buf: Any | None = None
        self._dspark_mega_moe_max_tok_per_die: int = 0
        self._mm_x_pad_buf: torch.Tensor | None = None
        self._mm_out_ag_buf: torch.Tensor | None = None
        self._mm_sh_red_buf: torch.Tensor | None = None
        self._mega_active_mask_npu: torch.Tensor | None = None
        self._h2d_mega_active_mask_cpu: list[torch.Tensor] | None = None
        self._last_mega_mask_key: tuple[int, int | None] | None = None
        _cube_ext = (
            ascend_ops.get_ascend_ops_extension() if self.ascend_cfg.enable_ascendc_ops else None
        )
        _want_mega_moe = (
            not self.ascend_cfg.no_aclnn
            and not self.ascend_cfg.enable_cube_moe
            and self.ascend_cfg.enable_mega_moe
            and self.moe_ep_size == self.world_size
            and self.world_size >= 8
            and self.hccl_group is not None
            and self.ascend_cfg.use_nz_weights
        )
        _mega_ops = ascend_ops.load_cann_mega_moe_ops() if _want_mega_moe else None
        _auto_cube_fallback = self.ascend_cfg.no_aclnn or (
            self.ascend_cfg.enable_mega_moe
            and _mega_ops is None
            and not self.ascend_cfg.enable_cube_moe
        )
        if (
            (self.ascend_cfg.enable_cube_moe or _auto_cube_fallback)
            and _cube_ext is not None
            and _cube_ext.has_cube_w8a8_moe()
            and self.moe_ep_size == self.world_size
            and self.world_size >= 8
            and (self.hccl_group is not None or self.comm._p2p_enabled)
            and (self.hidden_size % 256 == 0)
            and (self.moe_inter_size % 256 == 0)
        ):
            max_tok_per_die = max(128, (self._local_max_r + self.tp_size - 1) // self.tp_size)
            max_t_all = max_tok_per_die * self.world_size
            self._cube_moe_enabled = True
            self._cube_w4a8_enabled = bool(
                (
                    self.ascend_cfg.enable_cube_w4a8_moe
                    or (_auto_cube_fallback and self.ascend_cfg.enable_mega_w4a8)
                )
                and _cube_ext.has_mix_w4a8_moe()
            )
            self._rawops_w4a8_moe_enabled = bool(
                self._cube_w4a8_enabled
                and os.environ.get("XENGINE_RAWOPS_W4A8_MOE", "1") != "0"
                and _cube_ext.has_rawops_w4a8_moe()
                and self.hidden_size <= 5120
                and self.moe_inter_size <= 2560
                and self.local_num_experts <= 128
                and self.num_experts_per_tok <= 16
            )
            if self._rawops_w4a8_moe_enabled:
                self._cube_moe_max_slots = 256
            max_slots = self._cube_moe_max_slots
            self._mega_moe_max_tok_per_die = max_tok_per_die
            pad_cap = max_tok_per_die * self.tp_size
            self._mm_x_pad_buf = torch.zeros(
                (pad_cap, self.hidden_size), dtype=torch.bfloat16, device=self.device
            )
            self._mm_out_ag_buf = torch.empty(
                (pad_cap, self.hidden_size), dtype=torch.bfloat16, device=self.device
            )
            self._mm_sh_red_buf = torch.empty(
                (self._local_max_r, self.hidden_size), dtype=torch.bfloat16, device=self.device
            )
            self._cube_x_pack_buf = torch.empty(
                (max_tok_per_die, self.hidden_size + 64), dtype=torch.int8, device=self.device
            )
            self._cube_x_ag_buf = torch.empty(
                (max_t_all, self.hidden_size + 64), dtype=torch.int8, device=self.device
            )
            self._cube_slot_eid_buf = torch.empty(
                (2 * max_slots,), dtype=torch.int32, device=self.device
            )
            self._cube_slot_cnt_buf = torch.empty(
                (max_slots,), dtype=torch.int32, device=self.device
            )
            self._cube_slot_tok_buf = torch.empty(
                (max_slots, 16), dtype=torch.int32, device=self.device
            )
            self._cube_slot_xsc_buf = torch.empty(
                (max_slots, 16), dtype=torch.float32, device=self.device
            )
            tok_map_cols = 16 if self._rawops_w4a8_moe_enabled else 8
            self._cube_tok_map_buf = torch.empty(
                (max_t_all, tok_map_cols), dtype=torch.int32, device=self.device
            )
            if self._rawops_w4a8_moe_enabled:
                self._cube_x_all_bf16_buf = torch.empty(
                    (max_t_all, self.hidden_size), dtype=torch.bfloat16, device=self.device
                )
                self._cube_topk_ids_all_buf = torch.empty(
                    (max_t_all, self.num_experts_per_tok),
                    dtype=torch.int32,
                    device=self.device,
                )
                self._cube_topk_w_all_buf = torch.empty(
                    (max_t_all, self.num_experts_per_tok),
                    dtype=torch.float32,
                    device=self.device,
                )
            self._cube_num_act_buf = torch.empty((8,), dtype=torch.int32, device=self.device)
            _route_ws_cap = max(
                64,
                int(getattr(_cube_ext, "mix_w8a8_max_e_loc", 64)),
                int(getattr(_cube_ext, "mix_w4a8_max_e_loc", 64)),
            )
            self._cube_route_ws_buf = torch.empty(
                (cube_moe_route_ws_int32_elems(_route_ws_cap),),
                dtype=torch.int32,
                device=self.device,
            )
            self._cube_a13_zz_buf = torch.empty(
                (max_slots, self.hidden_size // 32, 16, 32), dtype=torch.int8, device=self.device
            )
            self._cube_c13_i32_buf = torch.empty(
                (max_slots, 2 * self.moe_inter_size, 16), dtype=torch.int32, device=self.device
            )
            self._cube_a2_zz_buf = torch.empty(
                (max_slots, self.moe_inter_size // 32, 16, 32), dtype=torch.int8, device=self.device
            )
            self._cube_a2_sc_buf = torch.empty(
                (max_slots, 16), dtype=torch.float32, device=self.device
            )
            self._cube_c2_i32_buf = torch.empty(
                (max_slots, self.hidden_size, 16), dtype=torch.int32, device=self.device
            )
            self._cube_y_all_buf = torch.empty(
                (max_t_all, self.hidden_size), dtype=torch.bfloat16, device=self.device
            )
            self._cube_moe_out_buf = torch.empty(
                (max_tok_per_die, self.hidden_size), dtype=torch.bfloat16, device=self.device
            )
            self._cube_ep_comm = self.comm
            if (
                self.dspark_enabled
                and self.ascend_cfg.enable_mega_moe
                and not self.ascend_cfg.no_aclnn
            ):
                mm_ops = ascend_ops.load_cann_mega_moe_ops()
                if mm_ops is not None:
                    get_sym_buf, mega_moe_fn = mm_ops
                    try:
                        dspark_max_tok = max(32, (256 + self.tp_size - 1) // self.tp_size)
                        self._dspark_mega_moe_sym_buf = get_sym_buf(
                            self.hccl_group,
                            num_experts=self.dspark_n_experts,
                            num_max_tokens_per_rank=dspark_max_tok,
                            num_topk=self.dspark_top_k,
                            hidden=self.hidden_size,
                            intermediate_hidden=self.moe_inter_size,
                            dispatch_quant_mode=2,
                            dispatch_quant_out_dtype=258,
                        )
                        self._mega_moe_op = (
                            mega_moe_fn
                            if self.ascend_cfg.enable_mega_shared_fusion
                            else wrap_guarded_mega_moe(mega_moe_fn, soc_version="Ascend910")
                        )
                        self._dspark_mega_moe_max_tok_per_die = dspark_max_tok
                    except Exception:
                        self._dspark_mega_moe_sym_buf = None
                        self._dspark_mega_moe_max_tok_per_die = 0
        elif _mega_ops is not None:
            mm_ops = _mega_ops
            if mm_ops is not None:
                get_sym_buf, mega_moe_fn = mm_ops
                max_tok_per_die = max(128, (self._local_max_r + self.tp_size - 1) // self.tp_size)
                try:
                    mega_sym_max_tok = min(max_tok_per_die, self._mega_moe_call_chunk)
                    use_mxfp4_mm = ascend_ops.mega_moe_uses_mxfp4()
                    mm_quant_mode = 4 if use_mxfp4_mm else 2
                    mm_quant_dtype: Any = torch.float8_e4m3fn if use_mxfp4_mm else 258
                    self._mega_moe_sym_buf = get_sym_buf(
                        self.hccl_group,
                        num_experts=self.n_routed_experts,
                        num_max_tokens_per_rank=mega_sym_max_tok,
                        num_topk=self.num_experts_per_tok,
                        hidden=self.hidden_size,
                        intermediate_hidden=self.moe_inter_size,
                        dispatch_quant_mode=mm_quant_mode,
                        dispatch_quant_out_dtype=mm_quant_dtype,
                    )
                    self._mega_moe_op = (
                        mega_moe_fn
                        if self.ascend_cfg.enable_mega_shared_fusion
                        else wrap_guarded_mega_moe(mega_moe_fn, soc_version="Ascend910")
                    )
                    self._mega_moe_enabled = True
                    self._mega_mxfp4_enabled = use_mxfp4_mm
                    self._mega_w4a8_enabled = bool(
                        not use_mxfp4_mm
                        and self.ascend_cfg.enable_mega_w4a8
                        and hasattr(torch_npu, "npu_convert_weight_to_int4pack")
                    )
                    self._mega_moe_max_tok_per_die = max_tok_per_die
                    pad_cap = max_tok_per_die * self.tp_size
                    self._mm_x_pad_buf = torch.zeros(
                        (pad_cap, self.hidden_size),
                        dtype=torch.bfloat16,
                        device=self.device,
                    )
                    self._mm_out_ag_buf = torch.empty(
                        (pad_cap, self.hidden_size),
                        dtype=torch.bfloat16,
                        device=self.device,
                    )
                    self._mm_sh_red_buf = torch.empty(
                        (self._local_max_r, self.hidden_size),
                        dtype=torch.bfloat16,
                        device=self.device,
                    )
                    self._mega_active_mask_npu = torch.ones(
                        (max_tok_per_die,), dtype=torch.int8, device=self.device
                    )
                    self._h2d_mega_active_mask_cpu = [
                        torch.ones((max_tok_per_die,), dtype=torch.int8, pin_memory=True)
                        for _ in range(2)
                    ]
                    if self.dspark_enabled:
                        dspark_max_tok = max(32, (256 + self.tp_size - 1) // self.tp_size)
                        self._dspark_mega_moe_sym_buf = get_sym_buf(
                            self.hccl_group,
                            num_experts=self.dspark_n_experts,
                            num_max_tokens_per_rank=dspark_max_tok,
                            num_topk=self.dspark_top_k,
                            hidden=self.hidden_size,
                            intermediate_hidden=self.moe_inter_size,
                            dispatch_quant_mode=mm_quant_mode,
                            dispatch_quant_out_dtype=mm_quant_dtype,
                        )
                        self._dspark_mega_moe_max_tok_per_die = dspark_max_tok
                except Exception as exc:
                    if self.rank == 0:
                        print(
                            f"DeepSeekV41AscendStepRunner: MegaMoE init skipped ({exc!r}); "
                            "falling back to W8A8 GMM + AllReduce",
                            flush=True,
                        )
                    self._mega_moe_op = None
                    self._mega_moe_sym_buf = None
                    self._mega_moe_enabled = False
                    self._mega_mxfp4_enabled = False
                    self._dspark_mega_moe_sym_buf = None
                    self._dspark_mega_moe_max_tok_per_die = 0
        self._gmm_mxfp4_enabled = bool(
            not self._mega_moe_enabled
            and not self._cube_moe_enabled
            and not self.ascend_cfg.no_aclnn
            and self.ascend_cfg.enable_mxfp4_gmm
            and self.moe_ep_size >= 2
            and self.ascend_cfg.use_nz_weights
            and ascend_ops.mega_moe_uses_mxfp4()
        )
        self._mxfp8_dense_enabled: bool = bool(
            self.ascend_cfg.enable_mxfp8_dense
            and not self.ascend_cfg.no_aclnn
            and ascend_ops.mega_moe_uses_mxfp4()
        )
        from xengine_worker.ascend_config import is_mxfp8_triton_aligned
        from xengine_worker.kernels_ascend.triton_mhc import is_triton_mhc_available

        self._ep8_sp_moe_enabled: bool = bool(
            self._gmm_mxfp4_enabled
            and self.ascend_cfg.enable_ep8_sp_moe
            and is_triton_mhc_available()
            and is_mxfp8_triton_aligned(self.hidden_size)
            and self.use_dp_attn
            and self.dp_size == 2
            and self.tp_size == 4
            and self.moe_ep_size == self.world_size
            and self.world_size == 8
            and (self.dp_rank * self.tp_size + self.tp_rank) == self.rank
            and (self.hidden_size % 1024) == 0
        )
        if self._ep8_sp_moe_enabled and self._mm_x_pad_buf is None:
            sp_pad_cap = max(2 * self._local_max_r, 512)
            self._mm_x_pad_buf = torch.zeros(
                (sp_pad_cap, self.hidden_size),
                dtype=torch.bfloat16,
                device=self.device,
            )
            self._mm_out_ag_buf = torch.empty(
                (sp_pad_cap, self.hidden_size),
                dtype=torch.bfloat16,
                device=self.device,
            )
        self._ep8_sp_packed_dp2_buf: torch.Tensor | None = None
        self._ep8_sp_rs_tp_buf: torch.Tensor | None = None
        if self._ep8_sp_moe_enabled:
            from xengine_worker.ascend_config import mxfp8_router_packed_bytes

            sp_dp2_rows = max(
                ((self._local_max_r + self.tp_size - 1) // self.tp_size) * self.dp_size,
                128,
            )
            max_sp_top_k = max(
                self.num_experts_per_tok,
                self.dspark_top_k,
                *(m.top_k for m in self.mtp_layers),
            )
            sp_packed_cols = mxfp8_router_packed_bytes(self.hidden_size, max_sp_top_k)
            self._ep8_sp_packed_dp2_buf = torch.zeros(
                (sp_dp2_rows, sp_packed_cols),
                dtype=torch.int8,
                device=self.device,
            )
            self._ep8_sp_rs_tp_buf = torch.zeros(
                (sp_dp2_rows, self.hidden_size),
                dtype=torch.bfloat16,
                device=self.device,
            )

        # Precompute YaRN RoPE tables
        rope_cfg = tcfg.get("rope_scaling") or {}
        swa_cs_np = _precompute_cos_sin_np(
            self.rope_dim,
            self.max_model_len + 32,
            original_seq_len=0,
            base=float(tcfg.get("rope_theta", 10000.0)),
            factor=1.0,
            beta_fast=32,
            beta_slow=1,
        )
        comp_cs_np = _precompute_cos_sin_np(
            self.rope_dim,
            self.max_model_len + 32,
            original_seq_len=int(rope_cfg.get("original_max_position_embeddings", 65536)),
            base=float(tcfg.get("compress_rope_theta", 160000.0)),
            factor=float(rope_cfg.get("factor", 16.0)),
            beta_fast=int(rope_cfg.get("beta_fast", 32)),
            beta_slow=int(rope_cfg.get("beta_slow", 1)),
        )
        self.swa_cos_sin_npu = torch.from_numpy(swa_cs_np).to(self.device)
        self.comp_cos_sin_npu = torch.from_numpy(comp_cs_np).to(self.device)
        # Pre-expanded interleaved [max_pos, 64] BF16 cos/sin tables for CANN npu_rotary_mul
        # (`rows >= 48`, 2-3x faster than custom Ascend C RoPE at B=32..64).
        self.swa_cos_interleave_npu = (
            torch.stack((self.swa_cos_sin_npu[:, 0::2], self.swa_cos_sin_npu[:, 0::2]), dim=-1)
            .reshape(-1, self.rope_dim)
            .to(torch.bfloat16)
            .contiguous()
        )
        self.swa_sin_interleave_npu = (
            torch.stack((self.swa_cos_sin_npu[:, 1::2], self.swa_cos_sin_npu[:, 1::2]), dim=-1)
            .reshape(-1, self.rope_dim)
            .to(torch.bfloat16)
            .contiguous()
        )
        self.comp_cos_interleave_npu = (
            torch.stack((self.comp_cos_sin_npu[:, 0::2], self.comp_cos_sin_npu[:, 0::2]), dim=-1)
            .reshape(-1, self.rope_dim)
            .to(torch.bfloat16)
            .contiguous()
        )
        self.comp_sin_interleave_npu = (
            torch.stack((self.comp_cos_sin_npu[:, 1::2], self.comp_cos_sin_npu[:, 1::2]), dim=-1)
            .reshape(-1, self.rope_dim)
            .to(torch.bfloat16)
            .contiguous()
        )

        # Load real safetensors weights or explicit synthetic benchmark weights
        self.vision_cfg: DeepSeekV41VisionConfig | None = (
            None
            if self.runtime_config.disable_vision
            else DeepSeekV41VisionConfig.from_model_dir(self.model_dir)
        )
        self.image_token_id: int = (
            self.vision_cfg.image_token_id if self.vision_cfg is not None else -1
        )
        self.is_synthetic_weights: bool = False
        idx_path = self.model_dir / "model.safetensors.index.json"
        if not idx_path.is_file():
            idx_path = self.model_dir / "quant_model_weights.safetensors.index.json"
        self._modelslim = idx_path.is_file() and idx_path.name.startswith("quant_model_")
        if idx_path.is_file():
            self._load_safetensors_weights(idx_path)
        elif self.ascend_cfg.allow_synthetic_weights:
            self.is_synthetic_weights = True
            self._init_synthetic_weights()
        else:
            raise FileNotFoundError(
                f"model.safetensors.index.json not found in {self.model_dir} "
                "(set XENGINE_ASCEND_ALLOW_SYNTHETIC_WEIGHTS=1 only for explicit synthetic tests)"
            )

        self.vision_tower: DeepSeekV41VisionTower | None = (
            DeepSeekV41VisionTower.load_from_model_dir(
                self.model_dir,
                self.vision_cfg,
                device=self.device,
                dtype=torch.bfloat16,
            )
            if (self.vision_cfg is not None and not self.is_synthetic_weights)
            else None
        )
        self._slot_mm_states: dict[int, SlotMultimodalState] = {}
        self._slot_mm_fresh: set[int] = set()

        gc.collect()
        torch.npu.empty_cache()

        self._allocate_kv_and_workspaces()
        if self.dspark_enabled and self.mtp_layers:
            self.dspark_drafter = DeepSeekV41AscendDSparkDrafter(self)

        # Capture full-40-layer NPUGraphs for decode buckets (tiered by context length for real weights!)
        self.decode_graphs: dict[int, torch.npu.NPUGraph] = {}
        self.decode_graphs_by_tier: dict[tuple[int, int], torch.npu.NPUGraph] = {}
        self.verify_graphs_by_tier: dict[tuple[int, int], torch.npu.NPUGraph] = {}
        self.verify_graphs_high_batch: dict[tuple[int, int], torch.npu.NPUGraph] = {}
        self.prefill_graphs_by_spec: dict[tuple[int, int, int], torch.npu.NPUGraph] = {}
        self._captured_prefill_specs: tuple[tuple[int, int, int], ...] = ()
        self.mixed_graphs_by_spec: dict[tuple[int, int, int, int], torch.npu.NPUGraph] = {}
        self._captured_mixed_specs: tuple[tuple[int, int, int, int], ...] = ()
        self.decode_graph_tiers: tuple[int, ...] = ()
        self._npugraph_in_flight: bool = False
        if self._kv_fp8_enabled and self.has_mla_compressor:
            self._warmup_fp8_sfa_kernels()
        self._warmup_per_row_kv_gather_kernels()
        if self.ascend_cfg.enable_npugraph and (not self._has_cpu_engram or not self.use_dp_attn):
            self._capture_decode_graphs()

        self._penalty_state: SlotPenaltyState | None = None
        self.start_events = [torch.npu.Event(enable_timing=True) for _ in range(2)]
        self.end_events = [torch.npu.Event(enable_timing=True) for _ in range(2)]
        self._mm_start_event = torch.npu.Event(enable_timing=True)
        self._mm_end_event = torch.npu.Event(enable_timing=True)
        self._obs_path: Path | None = (
            Path(self.ascend_cfg.observe_path)
            if self.rank == 0 and self.ascend_cfg.observe_path
            else None
        )
        self._obs_steps: int = 0
        self._obs_counts: dict[str, int] = {}
        self._obs_us_sum: dict[str, int] = {}
        self._obs_spec_draft_tokens: int = 0
        self._obs_spec_accepted_tokens: int = 0
        self._obs_spec_verify_steps: int = 0

        torch.npu.synchronize(self.device)
        if self.world_size > 1 and self.hccl_group is not None:
            dist.barrier(group=self.hccl_group)
        if self.rank == 0:
            free_b, tot_b = torch.npu.mem_get_info(self.device)
            n_dec = len(self.decode_graphs) + len(self.decode_graphs_by_tier)
            n_ver = len(self.verify_graphs_by_tier)
            ascendc_avail = ascend_ops.is_ascendc_available(
                aot_ops_lib=self.ascend_cfg.aot_ops_lib,
                allow_build=False,
            )
            ascendc_err = "" if ascendc_avail else ascend_ops.last_ascendc_error()
            ascendc_err_field = (
                f", ascendc_err={ascendc_err.splitlines()[0]!r}" if ascendc_err else ""
            )
            print(
                f"DeepSeekV41AscendStepRunner ready in {time.monotonic() - t0:.2f}s "
                f"(world={self.world_size}, tp={self.tp_size}, ep={self.ep_size}, "
                f"dp_attn={int(self.use_dp_attn)}, hccl={self.ascend_cfg.hccl_op_expansion_mode}, "
                f"dspark={int(self.dspark_enabled)}, "
                f"layers={self.num_layers}, ascendc={ascendc_avail}{ascendc_err_field}, "
                f"megamoe={int(self._mega_moe_enabled)}, "
                f"megaw4a8={int(self._mega_w4a8_enabled)}, "
                f"megamxfp4={int(self._mega_mxfp4_enabled)}, "
                f"gmmmxfp4={int(self._gmm_mxfp4_enabled)}, "
                f"ep8sp={int(self._ep8_sp_moe_enabled)}, "
                f"cubemoe={int(self._cube_moe_enabled)}, "
                f"mixmla={int(self._mix_mla_enabled)}, "
                f"mixsparse={int(self._mix_sparse_prefill_enabled)}, "
                f"idxtopk={int(self._indexer_topk_enabled)}, "
                f"dram_kv={self.runtime_config.dram_kv_blocks}, "
                f"flash_hot={self.flash_offload.hot_hbm_pages if self.flash_offload is not None else 0}, "
                f"npugraph={n_dec + n_ver} [dec={n_dec}, ver={n_ver}], "
                f"tiers={','.join(str(t) for t in self.decode_graph_tiers) or 'none'}, "
                f"buckets={','.join(str(b) for b in getattr(self, '_captured_buckets', ())) or 'none'}, "
                f"v_buckets={','.join(str(b) for b in getattr(self, '_captured_verify_buckets', ())) or 'none'}, "
                f"vision={int(self.vision_tower is not None)}, "
                f"kv_fp8={int(self._kv_fp8_enabled)}, "
                f"synthetic={self.is_synthetic_weights}, "
                f"HBM free={free_b / (1024**3):.2f}/{tot_b / (1024**3):.2f} GiB)",
                flush=True,
            )

    def _init_synthetic_weights(self) -> None:
        init_deepseek_v41_ascend_synthetic_weights(self)

    def _load_safetensors_weights(self, idx_path: Path) -> None:
        load_deepseek_v41_ascend_safetensors_weights(self, idx_path)
