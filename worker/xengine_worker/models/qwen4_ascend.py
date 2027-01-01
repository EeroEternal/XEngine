# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Native Huawei Ascend 910C (`torch_npu` + Ascend C + HCCS P2P + NPUGraph) runner
for Qwen4-35B-A3B (`qwen4_moe` / `qwen4_moe_text` / `qwen4_exp` / `qwen4_exp_text`).

Architecture & runtime highlights:
- 40 layers (`10 x [3 x GatedDeltaNet + 1 x Qwen Sparse Attention]`) + 4-stream Hyper-Connections
  + Layer-1 Per-Layer Embedding (16-head sharded n-gram + dilated k=4 d=3 conv1d) + 256-expert
  Top-8 MoE with sigmoid-gated shared expert + 1-layer QSA+MoE MTP-3 drafter.
- Custom Ascend C (`__aicore__`) kernels for HC combine+norm fusion, PLE lookup/gate/conv,
  UB-resident FP32 128x128 GDN recurrence + gated RMSNorm, QSA prologue + Block-4 indexer +
  Split-K paged GQA (dense & sparse), fused router/shared SwiGLU, and single-launch rollback.
- Full NPUGraph capture for decode buckets, ragged/uniform verify buckets, and single-replay
  batched MTP-3 drafting; Sequence-Parallel HC (`SP-HC`) with 32-core HCCS P2P on prefill."""

from __future__ import annotations

import contextlib
import time
from typing import Any
import numpy as np
import torch
import torch.distributed as dist
from xengine_worker.kernels_ascend.dsv41_ascend_ops import dense_bf16_gemm
from xengine_worker.models._deepseek_v41_common import (
    stage_and_sample_stochastic_logits,
    stage_and_sample_stochastic_verify_logits,
)
from xengine_worker.models._qwen4_common import (
    QWEN4_FUSED_VERIFY_MAX_MTP_K,
    QWEN4_PACKED_D2H_MAX_K,
    QWEN4_PACKED_H2D_MAX_PAGES,
    QWEN4_PACKED_H2D_MAX_ROWS,
    QWEN4_PACKED_H2D_MAX_SEQS,
    classify_qwen4_fused_prefill_mtp_regime,
    classify_qwen4_fused_verify_mtp_regime,
    compute_qwen4_active_pages,
    compute_qwen4_d2h_pack_len,
    compute_qwen4_h2d_pack_layout,
    is_qwen4_verify_graph_eligible,
    resolve_qwen4_effective_mtp_k,
    select_qwen4_decode_bucket,
    select_qwen4_lcp_single_apc_save,
    select_qwen4_longctx_prefill_bucket,
    select_qwen4_mtp_full_bucket,
    select_qwen4_prefill_bucket,
    select_qwen4_verify_graph_plan,
    select_qwen4_verify_short_kv_gqa_splits,
)
from xengine_worker.graph_lifecycle import (
    GraphLifecycleRegistry,
    clear_named_graph_dicts,
)
from xengine_worker.models._qwen4_ascend_weights import (
    _ApcStepPlan as _ApcStepPlan,
    _GdnWeights as _GdnWeights,
    _HcWeights as _HcWeights,
    _MoeWeights as _MoeWeights,
    _PleWeights as _PleWeights,
    _QsaWeights as _QsaWeights,
    _Qwen4AscendConfig as _Qwen4AscendConfig,
    _Qwen4AscendLaunchedStep as _Qwen4AscendLaunchedStep,
    _Qwen4LayerWeights as _Qwen4LayerWeights,
    _SafetensorReader as _SafetensorReader,
    _pad_rows_align as _pad_rows_align,
)
from xengine_worker.multimodal import load_staged_manifest
from xengine_worker.sampler import SlotPenaltyState
from xengine_worker.shm_bridge import (
    STEP_FLAG_DECODE_ONLY,
    STEP_FLAG_DEVICE_TOKENS,
    STEP_FLAG_LOGIT_MASK,
    STEP_FLAG_MULTIMODAL,
    STEP_FLAG_PENALTY,
    STEP_FLAG_SAMPLING,
    SeqResult,
    StepHeader,
    StepPlanView,
)

from xengine_worker.models._qwen4_ascend import _Qwen4LaunchHelpersMixin

class Qwen4AscendStepRunner(_Qwen4LaunchHelpersMixin):
    """Standalone Ascend 910C (`torch_npu` + Ascend C + NPUGraph) runner for Qwen4-35B-A3B."""

    backend_name: str = "ascend"

    def _apply_stochastic_sampling(
        self,
        plan: StepPlanView,
        logits: torch.Tensor,
        count: int,
        *,
        use_penalty: bool,
        use_logit_mask: bool,
        sample_slots_np: np.ndarray,
    ) -> None:
        if use_penalty and self._penalty_state is None:
            self._penalty_state = SlotPenaltyState(
                self.max_seqs, self.cfg.vocab_size, self.device
            )
        stage_and_sample_stochastic_logits(
            plan=plan,
            logits=logits,
            count=count,
            vocab_size=self.cfg.vocab_size,
            world_size=self.world_size,
            tp_group=self.hccl_group,
            temp_np=self._samp_temp_np,
            top_p_np=self._samp_top_p_np,
            top_k_np=self._samp_top_k_np,
            seed_np=self._samp_seed_np,
            temp_cpu=self._samp_temp_cpu,
            top_p_cpu=self._samp_top_p_cpu,
            top_k_cpu=self._samp_top_k_cpu,
            seed_cpu=self._samp_seed_cpu,
            temp_gpu=self._samp_temp_npu,
            top_p_gpu=self._samp_top_p_npu,
            top_k_gpu=self._samp_top_k_npu,
            seed_gpu=self._samp_seed_npu,
            out_tokens_gpu=self.out_tokens_npu,
            out_logprobs_gpu=self.out_logprobs_npu,
            use_penalty=use_penalty,
            penalty_state=self._penalty_state,
            sample_slots_np=sample_slots_np,
            slots_stage_np=self._samp_slots_np,
            pres_stage_np=self._samp_pres_np,
            freq_stage_np=self._samp_freq_np,
            reset_stage_np=self._samp_reset_np,
            slots_cpu=self._samp_slots_cpu,
            pres_cpu=self._samp_pres_cpu,
            freq_cpu=self._samp_freq_cpu,
            reset_cpu=self._samp_reset_cpu,
            slots_gpu=self._samp_slots_npu,
            pres_gpu=self._samp_pres_npu,
            freq_gpu=self._samp_freq_npu,
            reset_gpu=self._samp_reset_npu,
            use_logit_mask=use_logit_mask,
        )

    def _apply_stochastic_verify_sampling(
        self,
        plan: StepPlanView,
        logits: torch.Tensor,
        num_seqs: int,
        q_start_np: np.ndarray,
        total_tokens: int,
    ) -> None:
        """Exact lossless stochastic MTP verification (`T > 0`, no penalties/constraints)."""
        stage_and_sample_stochastic_verify_logits(
            plan=plan,
            logits=logits,
            num_seqs=num_seqs,
            q_start_np=q_start_np,
            total_tokens=total_tokens,
            vocab_size=self.cfg.vocab_size,
            world_size=self.world_size,
            tp_group=self.hccl_group,
            temp_np=self._samp_temp_np,
            top_p_np=self._samp_top_p_np,
            top_k_np=self._samp_top_k_np,
            seed_np=self._samp_seed_np,
            temp_cpu=self._samp_temp_cpu,
            top_p_cpu=self._samp_top_p_cpu,
            top_k_cpu=self._samp_top_k_cpu,
            seed_cpu=self._samp_seed_cpu,
            temp_gpu=self._samp_temp_npu,
            top_p_gpu=self._samp_top_p_npu,
            top_k_gpu=self._samp_top_k_npu,
            seed_gpu=self._samp_seed_npu,
            out_tokens_gpu=self.out_tokens_npu,
            out_logprobs_gpu=self.out_logprobs_npu,
        )

    @torch.inference_mode()
    def encode_multimodal(self, plan: StepPlanView, header: StepHeader) -> int:
        """Execute `StepOpcode::EncodeMultimodal`: run Qwen4 vision tower for one request slot."""
        req_slot = int(header.num_seqs)
        path_len = int(header.num_encoder_tokens)
        cached_prefix = int(header.num_decoder_rows)
        if path_len == 0:
            self._slot_mm_states.pop(req_slot, None)
            self._slot_mm_fresh.discard(req_slot)
            if 0 <= req_slot < len(self._slot_mrope_deltas_np):
                self._slot_mrope_deltas_np[req_slot] = 0
            return 1
        if self.vision_tower is None:
            raise RuntimeError(
                "received StepOpcode::EncodeMultimodal on a text-only Qwen4AscendStepRunner"
            )
        manifest_path = plan.mm_manifest_path(path_len)
        manifest = load_staged_manifest(manifest_path)
        self._mm_start_event.record()
        state = self.vision_tower.encode_manifest(
            manifest, cached_prefix_tokens=cached_prefix
        )
        self._mm_end_event.record()
        self._mm_end_event.synchronize()
        self._slot_mm_states[req_slot] = state
        self._slot_mm_fresh.add(req_slot)
        if 0 <= req_slot < len(self._slot_mrope_deltas_np):
            self._slot_mrope_deltas_np[req_slot] = int(state.mrope_position_delta)
        return max(1, int(self._mm_start_event.elapsed_time(self._mm_end_event) * 1000.0))

    @torch.inference_mode()
    def launch(
        self, plan: StepPlanView, header: StepHeader
    ) -> _Qwen4AscendLaunchedStep | None:
        total_tokens = int(header.num_encoder_tokens)
        num_seqs = int(header.num_seqs)
        num_sample = int(header.num_sample_rows)
        if total_tokens == 0 or num_seqs == 0:
            return None

        parity = int(header.step_id) & 1
        was_drained = self._pipeline_sync.begin_launch()
        launch_ns = time.perf_counter_ns()
        if self._use_event_timing:
            self.start_events[parity].record()

        flags = int(header.flags)
        is_decode = bool(flags & STEP_FLAG_DECODE_ONLY) and total_tokens == num_seqs
        use_dev_tok = bool(flags & STEP_FLAG_DEVICE_TOKENS) and is_decode
        is_sampling = bool(flags & STEP_FLAG_SAMPLING)
        is_penalty = bool(flags & STEP_FLAG_PENALTY)
        is_logit_mask = bool(flags & STEP_FLAG_LOGIT_MASK)
        is_multimodal = bool(flags & STEP_FLAG_MULTIMODAL)
        need_stochastic_path = is_sampling or is_penalty or is_logit_mask

        tok_np = plan.token_ids(total_tokens)
        pos_np = plan.positions(total_tokens)
        slot_np = plan.req_slot_ids(total_tokens)
        q_start_np = plan.query_start_loc(num_seqs + 1)
        seq_lens_np = plan.seq_lens(num_seqs)
        sample_rows_np = plan.sample_row_indices(num_sample)
        max_slot_end = min(self.max_seqs, int(slot_np.max()) + 1)
        pt_np = plan.global_kv_page_table(max_slot_end)[:, : self.max_pages_per_seq]

        is_speculative = (
            int(getattr(header, "is_dspark_verify", 0)) != 0
            or (self.mtp_drafter is not None and num_sample == 0)
        )
        restored_seq_indices: frozenset[int] = frozenset()
        apc_save_ids_np: np.ndarray | None = None
        if self.num_recurrent_checkpoints > 0 and not bool(flags & STEP_FLAG_DECODE_ONLY):
            restore_np = plan.compressor_slot_ids(num_seqs)
            restored_indices = np.flatnonzero(restore_np >= 0)
            if len(restored_indices) > 0:
                restored_seq_indices = frozenset(int(i) for i in restored_indices)
                assert (
                    self._apc_gdn_ssm_states is not None
                    and self._apc_gdn_conv_states is not None
                    and self._apc_idx_k_tails is not None
                    and self._apc_ple_conv_state is not None
                    and self._apc_ple_tok_hist is not None
                    and self._apc_restore_src_cpu is not None
                    and self._apc_restore_src_npu is not None
                    and self._apc_restore_dst_cpu is not None
                    and self._apc_restore_dst_npu is not None
                )
                n_rest = len(restored_indices)
                src_slots_np = restore_np[restored_indices].astype(np.int32, copy=False)
                dst_slots_np = slot_np[q_start_np[restored_indices]].astype(np.int32, copy=False)
                self._apc_restore_src_cpu[:n_rest].numpy()[:] = src_slots_np
                self._apc_restore_dst_cpu[:n_rest].numpy()[:] = dst_slots_np
                self._apc_restore_src_npu[:n_rest].copy_(
                    self._apc_restore_src_cpu[:n_rest], non_blocking=True
                )
                self._apc_restore_dst_npu[:n_rest].copy_(
                    self._apc_restore_dst_cpu[:n_rest], non_blocking=True
                )
                self.ops.batch_rollback_states(
                    self.gdn_ssm_states,
                    self._apc_gdn_ssm_states,
                    self.gdn_conv_states,
                    self._apc_gdn_conv_states,
                    self.idx_k_tails,
                    self._apc_idx_k_tails,
                    self.ple_conv_state,
                    self._apc_ple_conv_state,
                    self.ple_tok_hist,
                    self._apc_ple_tok_hist,
                    self._apc_restore_dst_npu,
                    self._apc_restore_src_npu,
                    num_rb=n_rest,
                )
            raw_save = plan.replay_mask(total_tokens)
            if bool(np.any(raw_save != 0xFF)):
                apc_save_ids_np = np.where(raw_save == 0xFF, -1, raw_save.astype(np.int32))
        max_kv_len = int(seq_lens_np.max()) if num_seqs > 0 else 1
        is_longctx = (not self.disable_sparse_indexer) and (
            max_kv_len > self.cfg.indexer_budget + 3
        )
        lc_tier = (
            next((t for t in self.longctx_tiers if max_kv_len <= t), 0) if is_longctx else 0
        )
        if not is_decode:
            for s_i in range(num_seqs):
                beg = int(q_start_np[s_i])
                if int(pos_np[beg]) == 0:
                    s_slot = int(slot_np[beg])
                    if s_slot in self._slot_mm_fresh:
                        self._slot_mm_fresh.discard(s_slot)
                    elif not is_multimodal:
                        self._slot_mm_states.pop(s_slot, None)
                        self._slot_mrope_deltas_np[s_slot] = 0
        has_mrope_delta = bool(np.any(self._slot_mrope_deltas_np[slot_np] != 0))
        bucket = select_qwen4_decode_bucket(num_seqs, self.max_seqs) if is_decode else 0
        decode_graph: torch.npu.NPUGraph | None = None
        if (
            is_decode
            and not has_mrope_delta
            and self.enable_npugraph
            and num_sample == num_seqs
            and apc_save_ids_np is None
        ):
            if not is_longctx:
                if (not self.use_fia_decode_graph) or (max_kv_len <= self._fia_decode_max_kv):
                    decode_graph = self.decode_graphs.get(bucket)
            elif lc_tier > 0:
                lc_b = next(
                    (
                        b
                        for b in (1, 2, 4, 8, 16, 32, 64, 128)
                        if b >= num_seqs and (lc_tier, b) in self.longctx_decode_graphs
                    ),
                    0,
                )
                if lc_b > 0:
                    bucket = lc_b
                    decode_graph = self.longctx_decode_graphs[(lc_tier, lc_b)]
        use_decode_graph = decode_graph is not None
        fused_verify_mtp_num_seqs = 0
        fused_verify_mtp_k = 0
        fused_verify_is_prefill = False
        fused_seq_slots_np: np.ndarray | None = None
        packed_d2h_len = 0

        if use_decode_graph:
            sample_slots_out, num_out = self._launch_decode_graph(
                plan=plan,
                decode_graph=decode_graph,
                bucket=bucket,
                num_seqs=num_seqs,
                parity=parity,
                was_drained=was_drained,
                use_dev_tok=use_dev_tok,
                is_speculative=is_speculative,
                is_longctx=is_longctx,
                lc_tier=lc_tier,
                max_kv_len=max_kv_len,
                need_stochastic_path=need_stochastic_path,
                is_penalty=is_penalty,
                is_logit_mask=is_logit_mask,
                tok_np=tok_np,
                pos_np=pos_np,
                slot_np=slot_np,
                pt_np=pt_np,
                restored_seq_indices=restored_seq_indices,
            )
        else:
            seq_slots_np = slot_np[q_start_np[:num_seqs]]
            q_lens = np.diff(q_start_np)
            is_spec_verify = (
                is_speculative
                and not is_decode
                and num_sample == total_tokens
                and total_tokens > num_seqs
            )
            width = self.num_spec_tokens + 1
            width_hi = self.high_batch_spec_tokens + 1 if self.high_batch_spec_tokens > 0 else 0
            verify_graph: torch.npu.NPUGraph | None = None
            verify_width = width
            use_hb_verify = False
            v_bucket = 0
            if (
                is_spec_verify
                and not has_mrope_delta
                and not (is_penalty or is_logit_mask)
                and total_tokens <= self.sample_capacity
                and apc_save_ids_np is None
                and is_qwen4_verify_graph_eligible(q_lens, width)
            ):
                if not is_longctx:
                    if (not self.use_fia_decode_graph) or (max_kv_len <= self._fia_decode_max_kv):
                        cand_w, cand_b = select_qwen4_verify_graph_plan(
                            q_lens,
                            num_seqs,
                            low_width=width,
                            low_graphs=self.verify_graphs,
                            high_width=width_hi,
                            high_graphs=self.verify_graphs_high_batch,
                        )
                        if cand_b > 0 and (
                            (not self.use_fia_contig_kv)
                            or all(int(q) == cand_w for q in q_lens[:-1])
                        ):
                            verify_width = cand_w
                            v_bucket = cand_b
                            use_hb_verify = width_hi > 0 and cand_w == width_hi
                            verify_graph = (
                                self.verify_graphs_high_batch[v_bucket]
                                if use_hb_verify
                                else self.verify_graphs[v_bucket]
                            )
                elif lc_tier > 0:
                    lc_low_map = {
                        b: g
                        for (t, b), g in self.longctx_verify_graphs.items()
                        if t == lc_tier
                    }
                    lc_hi_map = {
                        b: g
                        for (t, b), g in self.longctx_verify_graphs_high_batch.items()
                        if t == lc_tier
                    }
                    cand_w, cand_b = select_qwen4_verify_graph_plan(
                        q_lens,
                        num_seqs,
                        low_width=width,
                        low_graphs=lc_low_map,
                        high_width=width_hi,
                        high_graphs=lc_hi_map,
                    )
                    if cand_b > 0 and all(int(q) == cand_w for q in q_lens[:-1]):
                        verify_width = cand_w
                        v_bucket = cand_b
                        use_hb_verify = width_hi > 0 and cand_w == width_hi
                        verify_graph = (
                            lc_hi_map[v_bucket] if use_hb_verify else lc_low_map[v_bucket]
                        )
            use_verify_graph = verify_graph is not None
            prefill_graph: torch.npu.NPUGraph | None = None
            p_short_key: tuple[int, int] | None = None
            p_lc_key: tuple[int, int, int] | None = None
            p_rows_b = 0
            p_seq_b = 0
            lcp_apc_save: tuple[int, int] | None = None
            if (
                not use_verify_graph
                and not is_spec_verify
                and not is_decode
                and self.enable_npugraph
                and not has_mrope_delta
                and not is_multimodal
                and not need_stochastic_path
                and num_sample == num_seqs
                and num_sample > 0
            ):
                if not is_longctx:
                    if apc_save_ids_np is None and max_kv_len <= self._fia_decode_max_kv:
                        p_short_key = select_qwen4_prefill_bucket(
                            total_tokens, num_seqs, self.prefill_graphs
                        )
                        if p_short_key is not None:
                            p_rows_b, p_seq_b = p_short_key
                            prefill_graph = self.prefill_graphs[p_short_key]
                elif lc_tier > 0 and int(pos_np.min()) >= self.cfg.indexer_budget + 4:
                    cand_lc_key = select_qwen4_longctx_prefill_bucket(
                        total_tokens, num_seqs, lc_tier, self.longctx_prefill_graphs
                    )
                    if cand_lc_key is not None:
                        if apc_save_ids_np is None:
                            p_lc_key = cand_lc_key
                            _, p_rows_b, p_seq_b = p_lc_key
                            prefill_graph = self.longctx_prefill_graphs[p_lc_key]
                        elif cand_lc_key in self._lcp_apc_enabled_keys:
                            lcp_apc_save = select_qwen4_lcp_single_apc_save(
                                apc_save_ids_np,
                                num_seqs=num_seqs,
                                total_tokens=total_tokens,
                                num_recurrent_checkpoints=self.num_recurrent_checkpoints,
                                positions=pos_np,
                                compress_ratio=self.cfg.indexer_compress_ratio,
                            )
                            if lcp_apc_save is not None:
                                p_lc_key = cand_lc_key
                                _, p_rows_b, p_seq_b = p_lc_key
                                prefill_graph = self.longctx_prefill_graphs[p_lc_key]
            use_prefill_graph = prefill_graph is not None
            copy_seqs = v_bucket if use_verify_graph else (p_seq_b if use_prefill_graph else num_seqs)
            copy_rows = (
                v_bucket * verify_width
                if use_verify_graph
                else (p_rows_b if use_prefill_graph else total_tokens)
            )

            mtp_full_graph: torch.npu.NPUGraph | None = None
            mtp_full_fia_tasks: list[Any] | None = None
            mtp_full_bucket = 0
            mtp_k = 0
            fused_active_pages = 0
            if (
                use_verify_graph
                and not use_dev_tok
                and not need_stochastic_path
                and self.mtp_drafter is not None
                and self.mtp_drafter.num_draft_tokens > 0
                and self.ops.has_stage_verify_rollback_mtp
                and not restored_seq_indices
                and num_seqs <= self.mtp_drafter.max_batch_size
                and total_tokens <= 1024
                and num_sample == total_tokens
                and bool(
                    np.array_equal(
                        sample_rows_np, np.arange(total_tokens, dtype=sample_rows_np.dtype)
                    )
                )
                and all(
                    int(s) not in self.mtp_drafter._bypassed_slots
                    and int(s) not in self.mtp_drafter._pending_chunk_tail
                    for s in seq_slots_np
                )
            ):
                mtp = self.mtp_drafter
                mtp_k = resolve_qwen4_effective_mtp_k(
                    num_seqs,
                    mtp.num_draft_tokens,
                    self.spec_high_batch_threshold,
                    self.high_batch_spec_tokens,
                )
                use_hb_mtp = (
                    self.high_batch_spec_tokens > 0 and mtp_k == self.high_batch_spec_tokens
                )
                max_ctx = min(
                    int(self.max_model_len),
                    int(self.max_pages_per_seq * self.page_block_tokens),
                )
                min_pos = int(pos_np.min())
                min_last_pos = int(pos_np[q_start_np[:num_seqs]].max())
                max_last_pos_ub = int(pos_np[q_start_np[1:] - 1].max())
                regime = classify_qwen4_fused_verify_mtp_regime(
                    min_pos=min_pos,
                    min_last_pos=min_last_pos,
                    max_last_pos_ub=max_last_pos_ub,
                    num_draft_tokens=mtp_k,
                    max_ctx=max_ctx,
                    indexer_budget=self.cfg.indexer_budget,
                    disable_sparse_indexer=self.disable_sparse_indexer,
                    longctx_tiers=self.longctx_tiers,
                    short_kv_cap=self._fia_contig_kv_cap if self.use_fia_contig_kv else 0,
                )
                if regime is not None and mtp_k <= QWEN4_FUSED_VERIFY_MAX_MTP_K:
                    mtp_is_lc, mtp_lc_tier = regime
                    lc_src_graphs = (
                        mtp.longctx_mtp_full_graphs_high_batch
                        if use_hb_mtp
                        else mtp.longctx_mtp_full_graphs
                    )
                    short_src_graphs = (
                        mtp.mtp_full_graphs_high_batch if use_hb_mtp else mtp.mtp_full_graphs
                    )
                    active_full_graphs = (
                        {
                            b: g
                            for (t, b), g in lc_src_graphs.items()
                            if t == mtp_lc_tier
                        }
                        if mtp_is_lc
                        else short_src_graphs
                    )
                    cand_bucket = select_qwen4_mtp_full_bucket(
                        num_active=num_seqs,
                        max_m=int(q_lens.max()),
                        max_last_pos=max_last_pos_ub,
                        num_draft_tokens=mtp_k,
                        max_ctx=max_ctx,
                        captured_buckets=active_full_graphs,
                    )
                    cand_pages = compute_qwen4_active_pages(
                        max(max_kv_len, max_last_pos_ub),
                        mtp_k + 1,
                        self.max_pages_per_seq,
                        page_block_tokens=self.page_block_tokens,
                    )
                    if (
                        cand_bucket > 0
                        and cand_bucket <= 128
                        and cand_bucket * (mtp_k + 1) <= 1024
                        and cand_pages <= 2048
                    ):
                        mtp_full_bucket = cand_bucket
                        mtp_full_graph = active_full_graphs[cand_bucket]
                        if not mtp_is_lc:
                            mtp_fia_src = (
                                mtp.mtp_full_fia_tasks_high_batch
                                if use_hb_mtp
                                else mtp.mtp_full_fia_tasks
                            )
                            mtp_full_fia_tasks = mtp_fia_src.get(cand_bucket)
                        fused_active_pages = cand_pages
            use_fused_verify_mtp = mtp_full_graph is not None

            # Resolve fused post-prefill MTP before H2D staging so active_pages and
            # sample_rows pack into the single contiguous H2D transfer.
            mtp_pf_graph: torch.npu.NPUGraph | None = None
            mtp_pf_fia_tasks: list[Any] | None = None
            mtp_pf_lcp_fia_tasks: list[Any] | None = None
            mtp_pf_k = 0
            mtp_pf_active_pages = 0
            if (
                use_prefill_graph
                and is_speculative
                and not use_dev_tok
                and self.mtp_drafter is not None
                and self.mtp_drafter.num_draft_tokens > 0
                and num_seqs <= self.mtp_drafter.max_batch_size
                and p_rows_b <= int(self.mtp_drafter.tokens_cpu.shape[0])
                and bool(
                    np.array_equal(
                        sample_rows_np,
                        (q_start_np[1:] - 1).astype(sample_rows_np.dtype),
                    )
                )
            ):
                mtp = self.mtp_drafter
                for s_i in range(num_seqs):
                    if int(pos_np[int(q_start_np[s_i])]) == 0 or s_i in restored_seq_indices:
                        mtp._bypassed_slots.discard(int(seq_slots_np[s_i]))
                if all(
                    int(s) not in mtp._bypassed_slots and int(s) not in mtp._pending_chunk_tail
                    for s in seq_slots_np
                ):
                    cand_k = resolve_qwen4_effective_mtp_k(
                        num_seqs,
                        mtp.num_draft_tokens,
                        self.spec_high_batch_threshold,
                        self.high_batch_spec_tokens,
                    )
                    use_hb_pf_mtp = (
                        self.high_batch_spec_tokens > 0 and cand_k == self.high_batch_spec_tokens
                    )
                    max_ctx = min(
                        int(self.max_model_len),
                        int(self.max_pages_per_seq * self.page_block_tokens),
                    )
                    pf_regime = classify_qwen4_fused_prefill_mtp_regime(
                        min_pos=int(pos_np.min()),
                        max_last_pos=int(pos_np[q_start_np[1:] - 1].max()),
                        num_draft_tokens=cand_k,
                        max_ctx=max_ctx,
                        is_longctx=is_longctx,
                        lc_tier=lc_tier,
                        indexer_budget=self.cfg.indexer_budget,
                        disable_sparse_indexer=self.disable_sparse_indexer,
                        short_kv_cap=self._fia_contig_kv_cap if self.use_fia_contig_kv else 0,
                    )
                    if pf_regime is not None:
                        pf_is_lc, _ = pf_regime
                        if pf_is_lc and p_lc_key is not None:
                            g_map = (
                                mtp.longctx_mtp_prefill_full_graphs_high_batch
                                if use_hb_pf_mtp
                                else mtp.longctx_mtp_prefill_full_graphs
                            )
                            t_map = (
                                mtp.longctx_mtp_prefill_fia_tasks_high_batch
                                if use_hb_pf_mtp
                                else mtp.longctx_mtp_prefill_fia_tasks
                            )
                            cand_g = g_map.get(p_lc_key)
                            if cand_g is not None:
                                mtp_pf_graph = cand_g
                                mtp_pf_lcp_fia_tasks = t_map.get(p_lc_key)
                                mtp_pf_k = cand_k
                        elif not pf_is_lc and p_short_key is not None:
                            g_map = (
                                mtp.mtp_prefill_full_graphs_high_batch
                                if use_hb_pf_mtp
                                else mtp.mtp_prefill_full_graphs
                            )
                            t_map = (
                                mtp.mtp_prefill_fia_tasks_high_batch
                                if use_hb_pf_mtp
                                else mtp.mtp_prefill_fia_tasks
                            )
                            cand_g = g_map.get(p_short_key)
                            if cand_g is not None:
                                mtp_pf_graph = cand_g
                                mtp_pf_fia_tasks = t_map.get(p_short_key)
                                mtp_pf_k = cand_k
                        if mtp_pf_graph is not None:
                            mtp_pf_active_pages = compute_qwen4_active_pages(
                                int(pos_np[q_start_np[1:] - 1].max()),
                                mtp_pf_k + 1,
                                self.max_pages_per_seq,
                                page_block_tokens=self.page_block_tokens,
                            )
            use_fused_prefill_mtp = mtp_pf_graph is not None

            # Stage tokens, positions, req_slots, qsl, tok_to_seq, block_table, slot_mapping
            active_pages = (
                fused_active_pages
                if use_fused_verify_mtp
                else max(
                    compute_qwen4_active_pages(
                        max_kv_len,
                        0,
                        self.max_pages_per_seq,
                        page_block_tokens=self.page_block_tokens,
                    ),
                    mtp_pf_active_pages,
                )
            )
            max_pos_step = int(pos_np.max()) if total_tokens > 0 else 0
            active_pages = max(
                active_pages,
                min(self.max_pages_per_seq, max_pos_step // self.page_block_tokens + 1),
            )
            can_stage_pf_mtp_npu = (
                use_fused_prefill_mtp
                and self.ops.has_packed_step_io
                and p_rows_b <= QWEN4_PACKED_H2D_MAX_ROWS
                and p_seq_b <= QWEN4_PACKED_H2D_MAX_SEQS
                and mtp_pf_k <= QWEN4_PACKED_D2H_MAX_K
                and active_pages <= QWEN4_PACKED_H2D_MAX_PAGES
            )
            pack_sample_rows = use_prefill_graph
            h2d_layout = (
                compute_qwen4_h2d_pack_layout(
                    total_tokens=total_tokens,
                    copy_rows=copy_rows,
                    num_seqs=num_seqs,
                    copy_seqs=copy_seqs,
                    active_pages=active_pages,
                    num_sample_pack=num_sample if pack_sample_rows else 0,
                    use_dev_tok=use_dev_tok,
                    has_qsl=True,
                )
                if (
                    self.ops.has_packed_step_io
                    and not (use_fused_prefill_mtp and not can_stage_pf_mtp_npu)
                )
                else None
            )
            use_packed_h2d = (
                h2d_layout is not None and h2d_layout[7] <= self._h2d_pack_npu.shape[0]
            )
            rope_pos_arg: torch.Tensor | None = None
            if use_packed_h2d:
                assert h2d_layout is not None
                (
                    _off_tok,
                    off_pos,
                    off_rs,
                    off_qsl,
                    off_sr,
                    off_bt,
                    bt_pack_stride,
                    total_pack_i32,
                ) = h2d_layout
                pack_np = self._h2d_pack_np[parity]
                if not use_dev_tok:
                    pack_np[:total_tokens] = tok_np
                pack_np[off_pos : off_pos + total_tokens] = pos_np
                pack_np[off_rs : off_rs + num_seqs] = seq_slots_np
                pack_np[off_qsl : off_qsl + num_seqs + 1] = q_start_np
                if pack_sample_rows:
                    pack_np[off_sr : off_sr + num_sample] = sample_rows_np
                bt_view = pack_np[off_bt : off_bt + num_seqs * bt_pack_stride].reshape(
                    num_seqs, bt_pack_stride
                )
                bt_view[:, :active_pages] = pt_np[seq_slots_np, :active_pages]
                entry_s_ptr = (
                    self._default_stream_ptr
                    if (was_drained and not self._use_event_timing and not restored_seq_indices)
                    else 0
                )
                self.ops.unpack_step_inputs(
                    packed_i32=self._h2d_pack_npu,
                    token_ids=self.token_ids_npu,
                    positions=self.positions_npu,
                    req_slots=self.req_slots_npu,
                    slots_i64=self.slots_i64_npu,
                    qsl=self.qsl_npu,
                    tok_to_seq=self.tok_to_seq_npu,
                    block_table=self.block_table_npu,
                    slot_mapping=self.slot_mapping_npu,
                    sample_rows=self.sample_rows_npu,
                    total_tokens=total_tokens,
                    copy_rows=copy_rows,
                    num_seqs=num_seqs,
                    copy_seqs=copy_seqs,
                    active_pages=active_pages,
                    bt_pack_stride=bt_pack_stride,
                    page_block_tokens=self.page_block_tokens,
                    dummy_slot=self.dummy_slot,
                    dummy_kv_page=self.dummy_kv_page,
                    off_pos=off_pos,
                    off_rs=off_rs,
                    off_qsl=off_qsl,
                    off_sr=off_sr,
                    off_bt=off_bt,
                    num_sample_pack=num_sample if pack_sample_rows else 0,
                    sample_pad_len=p_seq_b if pack_sample_rows else 0,
                    use_dev_tok=use_dev_tok,
                    write_qsl_tts=True,
                    write_slots_i64=use_dev_tok,
                    host_packed_i32=self._h2d_pack_cpu[parity],
                    host_pack_bytes=total_pack_i32 * 4,
                    stream_ptr=entry_s_ptr,
                )
                if use_dev_tok:
                    torch.index_select(
                        self.slot_last_tok_npu,
                        0,
                        self.slots_i64_npu[:num_seqs],
                        out=self.token_ids_npu[:num_seqs],
                    )
                    if copy_rows > total_tokens:
                        self.token_ids_npu[total_tokens:copy_rows].zero_()
                if has_mrope_delta and not use_verify_graph:
                    rp_c = self.rope_positions_cpu[:total_tokens].numpy()
                    rp_c[:] = np.maximum(0, pos_np + self._slot_mrope_deltas_np[slot_np])
                    self.rope_positions_npu[:total_tokens].copy_(
                        self.rope_positions_cpu[:total_tokens], non_blocking=True
                    )
                    rope_pos_arg = self.rope_positions_npu[:total_tokens]
            else:
                if use_dev_tok:
                    self.slots_i64_cpu[:num_seqs].numpy()[:] = slot_np.astype(np.int64)
                    self.slots_i64_npu[:num_seqs].copy_(
                        self.slots_i64_cpu[:num_seqs], non_blocking=True
                    )
                    torch.index_select(
                        self.slot_last_tok_npu,
                        0,
                        self.slots_i64_npu[:num_seqs],
                        out=self.token_ids_npu[:num_seqs],
                    )
                    if copy_rows > total_tokens:
                        self.token_ids_npu[total_tokens:copy_rows].zero_()
                else:
                    t_c = self.token_ids_cpu[:copy_rows].numpy()
                    t_c[:total_tokens] = tok_np
                    if copy_rows > total_tokens:
                        t_c[total_tokens:copy_rows] = 0
                    self.token_ids_npu[:copy_rows].copy_(
                        self.token_ids_cpu[:copy_rows], non_blocking=True
                    )

                p_c = self.positions_cpu[:copy_rows].numpy()
                p_c[:total_tokens] = pos_np
                if copy_rows > total_tokens:
                    p_c[total_tokens:copy_rows] = 1
                self.positions_npu[:copy_rows].copy_(
                    self.positions_cpu[:copy_rows], non_blocking=True
                )
                if has_mrope_delta and not use_verify_graph:
                    rp_c = self.rope_positions_cpu[:total_tokens].numpy()
                    rp_c[:] = np.maximum(0, pos_np + self._slot_mrope_deltas_np[slot_np])
                    self.rope_positions_npu[:total_tokens].copy_(
                        self.rope_positions_cpu[:total_tokens], non_blocking=True
                    )
                    rope_pos_arg = self.rope_positions_npu[:total_tokens]

                rs_c = self.req_slots_cpu[:copy_seqs].numpy()
                rs_c[:num_seqs] = seq_slots_np
                if copy_seqs > num_seqs:
                    rs_c[num_seqs:copy_seqs] = self.dummy_slot
                self.req_slots_npu[:copy_seqs].copy_(
                    self.req_slots_cpu[:copy_seqs], non_blocking=True
                )

                qsl_c = self.qsl_cpu[: copy_seqs + 1].numpy()
                qsl_c[: num_seqs + 1] = q_start_np
                if copy_seqs > num_seqs:
                    qsl_c[num_seqs + 1 : copy_seqs + 1] = total_tokens
                self.qsl_npu[: copy_seqs + 1].copy_(
                    self.qsl_cpu[: copy_seqs + 1], non_blocking=True
                )

                tts_c = self.tok_to_seq_cpu[:copy_rows].numpy()
                tts_c[:total_tokens] = np.repeat(np.arange(num_seqs, dtype=np.int32), q_lens)
                if copy_rows > total_tokens:
                    tts_c[total_tokens:copy_rows] = copy_seqs - 1
                self.tok_to_seq_npu[:copy_rows].copy_(
                    self.tok_to_seq_cpu[:copy_rows], non_blocking=True
                )

                bt_c = self.block_table_cpu[:copy_seqs, :active_pages].numpy()
                bt_c[:num_seqs] = pt_np[seq_slots_np, :active_pages]
                if copy_seqs > num_seqs:
                    bt_c[num_seqs:copy_seqs] = self.dummy_kv_page
                self.block_table_npu[:copy_seqs, :active_pages].copy_(
                    self.block_table_cpu[:copy_seqs, :active_pages], non_blocking=True
                )

                pos_i64 = pos_np.astype(np.int64)
                p_col = np.clip(pos_i64 // self.page_block_tokens, 0, self.max_pages_per_seq - 1)
                phys_p = pt_np[slot_np, p_col].astype(np.int64)
                sm_c = self.slot_mapping_cpu[:copy_rows].numpy()
                sm_c[:total_tokens] = phys_p * self.page_block_tokens + (
                    pos_i64 % self.page_block_tokens
                )
                if copy_rows > total_tokens:
                    sm_c[total_tokens:copy_rows] = -1
                self.slot_mapping_npu[:copy_rows].copy_(
                    self.slot_mapping_cpu[:copy_rows], non_blocking=True
                )

            if use_verify_graph:
                assert verify_graph is not None
                short_kv_map = (
                    self.verify_graphs_short_kv_high_batch
                    if use_hb_verify
                    else self.verify_graphs_short_kv
                )
                use_short_kv_gqa = (
                    not is_longctx
                    and v_bucket == 1
                    and 1 in short_kv_map
                    and select_qwen4_verify_short_kv_gqa_splits(
                        copy_rows, max_kv_len, self.ops._aiv_cores
                    )
                    > 0
                )
                vfia_tasks = (
                    None
                    if (is_longctx or use_short_kv_gqa)
                    else (
                        self.verify_fia_tasks_high_batch.get(v_bucket)
                        if use_hb_verify
                        else self.verify_fia_tasks.get(v_bucket)
                    )
                )
                vlc_fia_tasks = (
                    (
                        self.longctx_verify_fia_tasks_high_batch.get((lc_tier, v_bucket))
                        if use_hb_verify
                        else self.longctx_verify_fia_tasks.get((lc_tier, v_bucket))
                    )
                    if is_longctx
                    else None
                )
                if use_short_kv_gqa:
                    short_kv_map[1].replay()
                else:
                    verify_graph.replay()
                updated_verify_fia = False
                defer_fia_done = bool(use_fused_verify_mtp and mtp_full_fia_tasks)
                if vfia_tasks and self.verify_fia_ws is not None:
                    updated_verify_fia = True
                    if self.use_fia_contig_kv:
                        q_fia = [int(q_lens[i]) for i in range(num_seqs)] + [1] * (
                            v_bucket - num_seqs
                        )
                        kv_fia = [
                            max(int(q_lens[i]), int(pos_np[int(q_start_np[i + 1]) - 1]) + 1)
                            for i in range(num_seqs)
                        ] + [1] * (v_bucket - num_seqs)
                        self._update_bsnd_verify_fia_tasks(
                            vfia_tasks,
                            self.verify_fia_ws,
                            q_fia,
                            kv_fia,
                            record_done=not defer_fia_done,
                        )
                    else:
                        cu_fia = [int(q_start_np[i + 1]) for i in range(num_seqs)] + [
                            total_tokens + (j + 1) for j in range(v_bucket - num_seqs)
                        ]
                        kv_fia = [
                            max(1, int(pos_np[int(q_start_np[i + 1]) - 1]) + 1)
                            for i in range(num_seqs)
                        ] + [1] * (v_bucket - num_seqs)
                        self._update_tnd_fia_tasks(
                            vfia_tasks,
                            self.verify_fia_ws,
                            cu_fia,
                            kv_fia,
                            record_done=not defer_fia_done,
                        )
                elif vlc_fia_tasks:
                    budget_toks = self.topk_blocks * self.cfg.indexer_compress_ratio
                    kv_lens_v = [
                        (
                            budget_toks + ((int(pos_np[r]) + 1) & 3)
                            if (int(pos_np[r]) + 1) >= budget_toks + 4
                            else max(1, int(pos_np[r]) + 1)
                        )
                        for r in range(total_tokens)
                    ] + [1] * (copy_rows - total_tokens)
                    self._update_sparse_fia_tasks(
                        vlc_fia_tasks, self.longctx_decode_fia_ws[copy_rows], kv_lens_v
                    )
                if self.exec_auditor.enabled:
                    self.exec_auditor.record_graph_step(
                        phase="verify", num_tokens=total_tokens, bucket=v_bucket, used_graph=True
                    )
                num_out = total_tokens
                sample_slots_out = [int(slot_np[i]) for i in range(total_tokens)]
                if use_fused_verify_mtp:
                    assert self.mtp_drafter is not None and mtp_full_graph is not None
                    mtp = self.mtp_drafter
                    self.ops.stage_verify_rollback_mtp(
                        out_tokens=self.out_tokens_npu,
                        token_ids=self.token_ids_npu,
                        positions=self.positions_npu,
                        req_slots=self.req_slots_npu,
                        qsl=self.qsl_npu,
                        runner_bt=self.block_table_npu,
                        rb_dst=self.rb_dst_npu,
                        rb_src=self.rb_src_npu,
                        mtp_tokens=mtp.tokens_npu,
                        mtp_positions=mtp.positions_npu,
                        mtp_req_slots=mtp.req_slots_npu,
                        mtp_slot_mapping=mtp.slot_mapping_npu,
                        mtp_row_seq_ids=mtp.row_seq_ids_npu,
                        mtp_accept_src_rows=mtp.accept_src_rows_npu,
                        mtp_qsl=mtp.qsl_npu,
                        mtp_bt=mtp.block_table_npu,
                        mtp_batch_last_rows=mtp.batch_last_rows_npu,
                        mtp_tail_req_slots=mtp.tail_req_slots_npu,
                        mtp_tail_positions=mtp.tail_positions_npu,
                        mtp_tail_slot_mapping=mtp.tail_slot_mapping_npu,
                        num_seqs=num_seqs,
                        mtp_bucket=mtp_full_bucket,
                        total_verify_rows=total_tokens,
                        k_draft=mtp_k,
                        active_pages=active_pages,
                        page_block_tokens=self.page_block_tokens,
                        dummy_slot=mtp.dummy_slot,
                        dummy_kv_page=mtp.dummy_kv_page,
                    )
                    self.ops.batch_rollback_states(
                        self.gdn_ssm_states,
                        self.save_gdn_ssm_states,
                        self.gdn_conv_states,
                        self.save_gdn_conv_states,
                        self.idx_k_tails,
                        self.save_idx_k_tails,
                        self.ple_conv_state,
                        self.save_ple_conv_state,
                        self.ple_tok_hist,
                        self.save_ple_tok_hist,
                        self.rb_dst_npu,
                        self.rb_src_npu,
                        num_rb=num_seqs,
                        save_ssm_deltas=self.save_gdn_ssm_deltas,
                    )
                    mtp_full_graph.replay()
                    if mtp_full_fia_tasks:
                        base_kv = [
                            max(1, int(pos_np[int(q_start_np[i + 1]) - 1]) + 1)
                            for i in range(num_seqs)
                        ]
                        kv_cap_max = self._fia_contig_kv_cap
                        kv_caps_per_step = [
                            [min(kv_cap_max, kv + step_i) for kv in base_kv]
                            + [2] * (mtp_full_bucket - num_seqs)
                            for step_i in range(mtp_k)
                        ]
                        mtp.update_contig_fia_tasks(
                            mtp_full_fia_tasks,
                            kv_caps_per_step,
                            wait_prev=not updated_verify_fia,
                            record_done=True,
                        )
                    if self.is_result_rank:
                        d2h_len = (
                            compute_qwen4_d2h_pack_len(
                                num_out=num_out, num_seqs=num_seqs, k_draft=mtp_k
                            )
                            if self.ops.has_packed_step_io
                            else None
                        )
                        if d2h_len is not None and d2h_len <= self._d2h_pack_npu.shape[0]:
                            self.ops.pack_step_outputs(
                                out_tokens=self.out_tokens_npu,
                                out_logprobs=self.out_logprobs_npu,
                                draft_tokens=mtp.draft_out_tokens_npu,
                                packed_out=self._d2h_pack_npu,
                                num_out=num_out,
                                num_seqs=num_seqs,
                                k_draft=mtp_k,
                                host_packed_out=self._d2h_pack_cpu[parity],
                            )
                            packed_d2h_len = d2h_len
                        else:
                            self.out_tokens_cpu[parity, :num_out].copy_(
                                self.out_tokens_npu[:num_out], non_blocking=True
                            )
                            self.out_logprobs_cpu[parity, :num_out].copy_(
                                self.out_logprobs_npu[:num_out], non_blocking=True
                            )
                            mtp.draft_out_tokens_cpu[:mtp_k, :num_seqs].copy_(
                                mtp.draft_out_tokens_npu[:mtp_k, :num_seqs], non_blocking=True
                            )
                    fused_verify_mtp_num_seqs = num_seqs
                    fused_verify_mtp_k = mtp_k
                    if self.is_result_rank:
                        fused_seq_slots_np = seq_slots_np.copy()
                else:
                    if is_spec_verify and is_sampling and not is_penalty and not is_logit_mask:
                        self._apply_stochastic_verify_sampling(
                            plan,
                            self.local_logits_buf[:num_out],
                            num_seqs,
                            q_start_np,
                            total_tokens,
                        )
                    if self.is_result_rank or is_speculative:
                        self.out_tokens_cpu[parity, :num_out].copy_(
                            self.out_tokens_npu[:num_out], non_blocking=True
                        )
                        self.out_logprobs_cpu[parity, :num_out].copy_(
                            self.out_logprobs_npu[:num_out], non_blocking=True
                        )
            elif use_prefill_graph:
                (
                    sample_slots_out,
                    num_out,
                    packed_d2h_len,
                    fused_verify_mtp_num_seqs,
                    fused_verify_mtp_k,
                    fused_verify_is_prefill,
                    fused_seq_slots_np,
                ) = self._launch_prefill_graph(
                    prefill_graph=prefill_graph,
                    use_packed_h2d=use_packed_h2d,
                    p_seq_b=p_seq_b,
                    p_rows_b=p_rows_b,
                    p_short_key=p_short_key,
                    p_lc_key=p_lc_key,
                    lcp_apc_save=lcp_apc_save,
                    num_sample=num_sample,
                    num_seqs=num_seqs,
                    total_tokens=total_tokens,
                    copy_rows=copy_rows,
                    parity=parity,
                    is_speculative=is_speculative,
                    use_fused_prefill_mtp=use_fused_prefill_mtp,
                    can_stage_pf_mtp_npu=can_stage_pf_mtp_npu,
                    mtp_pf_graph=mtp_pf_graph,
                    mtp_pf_fia_tasks=mtp_pf_fia_tasks,
                    mtp_pf_lcp_fia_tasks=mtp_pf_lcp_fia_tasks,
                    mtp_pf_k=mtp_pf_k,
                    mtp_pf_active_pages=mtp_pf_active_pages,
                    tok_np=tok_np,
                    pos_np=pos_np,
                    slot_np=slot_np,
                    seq_slots_np=seq_slots_np,
                    q_start_np=q_start_np,
                    sample_rows_np=sample_rows_np,
                    pt_np=pt_np,
                    sm_c=sm_c,
                    tts_c=tts_c,
                )
            else:
                if self.exec_auditor.enabled:
                    self.exec_auditor.record_graph_step(
                        phase="decode" if is_decode else "prefill",
                        num_tokens=total_tokens,
                        bucket=0,
                        used_graph=False,
                    )
                req_slots_list = [int(x) for x in seq_slots_np]
                q_lens_list = [int(x) for x in q_lens]
                start_pos_list = [int(pos_np[int(q_start_np[i])]) for i in range(num_seqs)]
                cu_q_lens_list = [int(x) for x in q_start_np[1:]]
                kv_lens_list = [int(x) for x in seq_lens_np]

                with self.ops.async_taskq_context(self.comm._p2p_ext):
                    h_out = self._forward_backbone(
                        tokens_npu=self.token_ids_npu[:total_tokens],
                        positions_npu=self.positions_npu[:total_tokens],
                        req_slots_npu=self.req_slots_npu[:num_seqs],
                        slot_mapping_npu=self.slot_mapping_npu[:total_tokens],
                        block_table_npu=self.block_table_npu[:num_seqs],
                        qsl_npu=self.qsl_npu[: num_seqs + 1],
                        tok_to_seq_npu=self.tok_to_seq_npu[:total_tokens],
                        rows=total_tokens,
                        num_seqs=num_seqs,
                        is_decode=is_decode,
                        is_verify=is_spec_verify,
                        is_longctx=is_longctx,
                        max_kv_len=max_kv_len,
                        capture_multi_hidden=(self.mtp_drafter is not None),
                        req_slots_list=req_slots_list,
                        q_lens_list=q_lens_list,
                        start_pos_list=start_pos_list,
                        cu_q_lens_list=cu_q_lens_list,
                        kv_lens_list=kv_lens_list,
                        apc_save_ids_np=apc_save_ids_np,
                        q_start_np=q_start_np,
                        slot_np=slot_np,
                        pos_np=pos_np,
                        is_multimodal=is_multimodal,
                        rope_positions_npu=rope_pos_arg,
                    )

                    num_out = num_sample
                    sample_slots_out = []
                    if num_out > 0:
                        if num_out == total_tokens and bool(
                            np.array_equal(
                                sample_rows_np, np.arange(total_tokens, dtype=sample_rows_np.dtype)
                            )
                        ):
                            sample_h = h_out
                            sample_slots_arr = slot_np
                        else:
                            self.sample_rows_cpu[:num_out].numpy()[:] = sample_rows_np.astype(
                                np.int64
                            )
                            self.sample_rows_npu[:num_out].copy_(
                                self.sample_rows_cpu[:num_out], non_blocking=True
                            )
                            sample_h = torch.index_select(h_out, 0, self.sample_rows_npu[:num_out])
                            sample_slots_arr = slot_np[sample_rows_np]
                        sample_slots_out = [int(x) for x in sample_slots_arr]

                        if num_out <= self.sample_capacity:
                            logits_slice = self.local_logits_buf[:num_out]
                            dense_bf16_gemm(sample_h, self.lm_head_w_t, out=logits_slice)
                        else:
                            logits_slice = dense_bf16_gemm(sample_h, self.lm_head_w_t)

                        if (
                            is_spec_verify
                            and is_sampling
                            and not is_penalty
                            and not is_logit_mask
                            and num_out == total_tokens
                        ):
                            self._apply_stochastic_verify_sampling(
                                plan,
                                logits_slice,
                                num_seqs,
                                q_start_np,
                                total_tokens,
                            )
                        elif need_stochastic_path:
                            self._apply_stochastic_sampling(
                                plan,
                                logits_slice,
                                num_out,
                                use_penalty=is_penalty,
                                use_logit_mask=is_logit_mask,
                                sample_slots_np=sample_slots_arr,
                            )
                        else:
                            self.comm.top2_argmax(
                                logits_slice,
                                vocab_per_rank=self.vocab_per_rank,
                                out_tokens=self.out_tokens_npu[:num_out],
                                out_logprobs=self.out_logprobs_npu[:num_out],
                            )

                        if not is_spec_verify:
                            self.slots_i64_cpu[:num_out].numpy()[:] = sample_slots_arr.astype(
                                np.int64
                            )
                            self.slots_i64_npu[:num_out].copy_(
                                self.slots_i64_cpu[:num_out], non_blocking=True
                            )
                            self.slot_last_tok_npu.index_copy_(
                                0,
                                self.slots_i64_npu[:num_out],
                                self.out_tokens_npu[:num_out, 0].to(torch.int64),
                            )

                        if self.is_result_rank or is_speculative:
                            self.out_tokens_cpu[parity, :num_out].copy_(
                                self.out_tokens_npu[:num_out], non_blocking=True
                            )
                            self.out_logprobs_cpu[parity, :num_out].copy_(
                                self.out_logprobs_npu[:num_out], non_blocking=True
                            )

        self.end_events[parity].record()
        self._pipeline_sync.complete_launch()
        keep_host_spec = is_speculative and (
            fused_verify_mtp_num_seqs == 0 or self.is_result_rank
        )
        return _Qwen4AscendLaunchedStep(
            parity=parity,
            num_out=num_out,
            sample_slots_out=sample_slots_out,
            is_speculative=is_speculative,
            tok_np=tok_np.copy() if keep_host_spec else None,
            pos_np=pos_np.copy() if keep_host_spec and fused_verify_mtp_num_seqs == 0 else None,
            slot_np=slot_np.copy() if keep_host_spec else None,
            q_start_np=q_start_np.copy() if keep_host_spec else None,
            sample_rows_np=sample_rows_np.copy() if keep_host_spec else None,
            pt_np=pt_np.copy() if keep_host_spec and fused_verify_mtp_num_seqs == 0 else None,
            restored_seq_indices=restored_seq_indices,
            fused_verify_mtp_num_seqs=fused_verify_mtp_num_seqs,
            fused_verify_mtp_k=fused_verify_mtp_k,
            fused_verify_is_prefill=fused_verify_is_prefill,
            fused_seq_slots_np=fused_seq_slots_np,
            launch_ns=launch_ns,
            packed_d2h_len=packed_d2h_len,
        )

    def execute(self, plan: StepPlanView, header: StepHeader) -> tuple[list[SeqResult], int]:
        return self.finish(self.launch(plan, header))

    def signal_abort(self) -> None:
        return None

    def _build_graph_registry(self) -> GraphLifecycleRegistry:
        reg = GraphLifecycleRegistry(owner=self)

        def _reset_lcp_apc_meta() -> None:
            self._lcp_apc_staged = (-1, -1)
            if self._lcp_apc_meta_npu is not None:
                self._lcp_apc_meta_npu.fill_(-1)

        reg.register_auxiliary(
            [
                self.verify_graphs_high_batch,
                self.verify_graphs_short_kv,
                self.verify_graphs_short_kv_high_batch,
                self.longctx_verify_graphs,
                self.longctx_verify_graphs_high_batch,
                self.decode_fia_tasks,
                self.verify_fia_tasks,
                self.verify_fia_tasks_high_batch,
                self.prefill_fia_tasks,
                self.longctx_decode_fia_tasks,
                self.longctx_verify_fia_tasks,
                self.longctx_verify_fia_tasks_high_batch,
                self.longctx_prefill_fia_tasks,
                self._lcp_apc_enabled_keys,
            ],
            on_clear=_reset_lcp_apc_meta,
        )
        reg.register_auxiliary(
            on_clear=lambda: (
                self._apc_gdn_graph_cache.clear()
                if self._apc_gdn_graph_cache is not None
                else None
            )
        )
        reg.register_stage("decode", [self.decode_graphs])
        reg.register_stage("longctx_decode", [self.longctx_decode_graphs])
        reg.register_stage("verify", [self.verify_graphs])
        reg.register_stage("prefill", [self.prefill_graphs])
        reg.register_stage("longctx_prefill", [self.longctx_prefill_graphs])
        mtp_attrs = (
            "mtp_full_graphs",
            "mtp_full_graphs_high_batch",
            "mtp_full_fia_tasks",
            "mtp_full_fia_tasks_high_batch",
            "longctx_mtp_full_graphs",
            "longctx_mtp_full_graphs_high_batch",
            "mtp_tail_graphs",
            "mtp_tail_graphs_high_batch",
            "mtp_tail_fia_tasks",
            "mtp_tail_fia_tasks_high_batch",
            "longctx_mtp_tail_graphs",
            "longctx_mtp_tail_graphs_high_batch",
            "mtp_prefill_full_graphs",
            "mtp_prefill_full_graphs_high_batch",
            "mtp_prefill_fia_tasks",
            "mtp_prefill_fia_tasks_high_batch",
            "longctx_mtp_prefill_full_graphs",
            "longctx_mtp_prefill_full_graphs_high_batch",
            "longctx_mtp_prefill_fia_tasks",
            "longctx_mtp_prefill_fia_tasks_high_batch",
        )
        reg.register_stage(
            "mtp",
            on_clear=lambda: clear_named_graph_dicts(self.mtp_drafter, mtp_attrs),
            is_active=lambda: self.mtp_drafter is not None,
        )
        return reg

    def recapture_graphs(self) -> list[str]:
        """Drop and recapture Ascend NPUGraphs with a fresh NPU graph pool handle."""
        if not self.enable_npugraph:
            return []

        def _alloc_pool() -> None:
            # Freeing all NPUGraphs drops the C++ pool refcount to 0; allocate a fresh pool handle
            # before re-capturing to avoid NPUCachingAllocator `use_count > 0` assertions.
            self.graph_pool = torch.npu.graph_pool_handle()

        def _capture() -> None:
            self._capture_decode_graphs()
            self._capture_prefill_graphs()
            if self._apc_gdn_graph_cache is not None:
                self._apc_gdn_graph_cache.capture(graph_pool=self.graph_pool)
            if self.mtp_drafter is not None:
                self._capture_verify_graphs()
                self.mtp_drafter.capture_graphs()

        barrier = (lambda: dist.barrier()) if dist.is_initialized() else None
        return self._build_graph_registry().recapture(
            sync_fn=lambda: torch.npu.synchronize(self.device),
            barrier_fn=barrier,
            empty_cache_fn=torch.npu.empty_cache,
            pre_capture_fn=_alloc_pool,
            capture_fn=_capture,
            post_barrier_fn=barrier,
        )

    def close(self, *, abort: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        if not abort:
            if self.is_result_rank and self._mtp_verify_steps > 0:
                mean_acc = self._mtp_accepted_tokens / float(max(1, self._mtp_verify_seq_steps))
                eff_tpot_ms = (self._mtp_total_us / 1000.0) / max(1, self._mtp_accepted_tokens)
                eff_tps = (
                    self._mtp_accepted_tokens / (self._mtp_total_us / 1e6)
                    if self._mtp_total_us > 0
                    else 0.0
                )
                print(
                    f"[MTP] summary: verify_steps={self._mtp_verify_steps}, "
                    f"accepted_tokens={self._mtp_accepted_tokens}, "
                    f"mean_accept={mean_acc:.2f}/{self.num_spec_tokens + 1}, "
                    f"eff_tpot={eff_tpot_ms:.2f}ms ({eff_tps:.1f} tok/s)",
                    flush=True,
                )
            self.exec_auditor.flush_json()
        self.comm.close(abort=abort)
        if dist.is_initialized():
            with contextlib.suppress(Exception):
                dist.destroy_process_group()
