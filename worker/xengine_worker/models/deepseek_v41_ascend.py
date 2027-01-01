# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Native Huawei Ascend 910C (`torch_npu` + Ascend C + HCCL + NPUGraph) runner
for DeepSeek-V4.1-Flash (`deepseek_v41`).

Implements the full 40-layer DeepSeek-V4.1-Flash backbone:
- 4-stream Hyper-Connections (mHC, 20-iter Sinkhorn-Knopp in FP32 + Ascend C fused post-add)
- MLA Q/KV LoRA projections (`wq_a`, `wq_b`, `wkv`, `wo_a`, `wo_b`) with `FRACTAL_NZ` weights
- Unified paged `kv_arena` (`[total_slots, 1, 512]` BF16) + `_SwaPagePool` (128-token SWA)
- Custom Ascend C 48-core Split-K paged sparse MLA (`dsv41_sparse_mla_splitk` / `fwd`)
- Sparse MoE (shared expert + MXFP4/BF16 routed experts with `swiglu_limit=10.0`)
- Full-40-layer `torch.npu.NPUGraph` decode capture with `HCCL_OP_EXPANSION_MODE=AIV`
- Zero `.item()`, `.cpu()`, or host sync on per-step hot paths"""

from __future__ import annotations

import gc
import json
from typing import Any
import numpy as np
import torch
import torch.distributed as dist
from xengine_worker.models._deepseek_v41_common import (
    can_use_ragged_verify_graph,
    stage_and_sample_stochastic_logits,
    stage_and_sample_stochastic_verify_logits,
)
from xengine_worker.models._deepseek_v41_ascend_weights import (
    _AscendCompressorWeights as _AscendCompressorWeights,
    _AscendEngramWeights as _AscendEngramWeights,
    _AscendIndexerWeights as _AscendIndexerWeights,
    _AscendLaunchedStep as _AscendLaunchedStep,
    _AscendLayerWeights as _AscendLayerWeights,
    _AscendSpecVerifyContext as _AscendSpecVerifyContext,
)
from xengine_worker.models.deepseek_v41_ascend_dspark import DEVICE_DRAFT_SENTINEL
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
    select_decode_bucket,
)
from xengine_worker.spec_decode import (
    seq_results,
    verify_batch,
)

from xengine_worker.models._deepseek_v41_ascend import _DeepSeekV41LaunchDp2Mixin

class DeepSeekV41AscendStepRunner(_DeepSeekV41LaunchDp2Mixin):
    """Native Huawei Ascend 910C execution engine for DeepSeek-V4.1-Flash."""

    backend_name: str = "ascend"

    def _apply_stochastic_verify_sampling(
        self,
        *,
        plan: StepPlanView,
        local_logits: torch.Tensor,
        num_seqs: int,
        q_start_np: np.ndarray,
        total_tokens: int,
        parity: int,
    ) -> None:
        """Exact lossless stochastic speculative verification (`T > 0`, no penalties/constraints)."""
        cap = int(self._temp_cpu[parity].shape[0])
        if total_tokens > cap:
            raise RuntimeError(
                f"Stochastic verify batch total_tokens={total_tokens} exceeds "
                f"sampling buffer capacity={cap}"
            )
        full_logits = self._gather_tp_logits_for_sampler(local_logits)
        stage_and_sample_stochastic_verify_logits(
            plan=plan,
            logits=full_logits[:, : self.vocab_size],
            num_seqs=num_seqs,
            q_start_np=q_start_np,
            total_tokens=total_tokens,
            vocab_size=self.vocab_size,
            world_size=1,
            tp_group=None,
            temp_np=self._temp_np[parity],
            top_p_np=self._top_p_np[parity],
            top_k_np=self._top_k_np[parity],
            seed_np=self._seed_np[parity],
            temp_cpu=self._temp_cpu[parity],
            top_p_cpu=self._top_p_cpu[parity],
            top_k_cpu=self._top_k_cpu[parity],
            seed_cpu=self._seed_cpu[parity],
            temp_gpu=self._temp_npu[parity],
            top_p_gpu=self._top_p_npu[parity],
            top_k_gpu=self._top_k_npu[parity],
            seed_gpu=self._seed_npu[parity],
            out_tokens_gpu=self.out_tokens_npu[parity],
            out_logprobs_gpu=self.out_logprobs_npu[parity],
        )

    def _sample_dp2_stochastic_verify_post_logits(
        self,
        *,
        plan: StepPlanView,
        logits: torch.Tensor,
        dp_stride: int,
        parity: int,
        num_seqs: int,
        local_seq_idxs: list[int],
        q_lens: np.ndarray,
        local_rows: int,
        ragged_pad_idx_t: torch.Tensor | None,
    ) -> None:
        """DP-sharded lossless stochastic speculative verification (`T > 0`, no penalties/masks)."""
        if ragged_pad_idx_t is not None and local_rows > 0:
            local_logits = logits.index_select(0, ragged_pad_idx_t)
        else:
            local_logits = logits[: max(local_rows, 1)]
        gathered_full = self._gather_tp_logits_for_sampler(local_logits)
        if local_rows > 0:
            from xengine_worker.sampler import sample_tp8_logits

            cap = int(self._temp_cpu[parity].shape[0])
            if local_rows > cap:
                raise RuntimeError(
                    f"DP stochastic verify batch local_rows={local_rows} exceeds "
                    f"sampling buffer capacity={cap}"
                )
            temps_seq = plan.temperatures(num_seqs)
            top_p_seq = plan.top_p(num_seqs)
            top_k_seq = plan.top_k(num_seqs)
            seeds_seq = plan.rng_seeds(num_seqs)
            t_np = self._temp_np[parity]
            p_np = self._top_p_np[parity]
            k_np = self._top_k_np[parity]
            s_np = self._seed_np[parity]
            mask64 = 0xFFFF_FFFF_FFFF_FFFF
            row_off = 0
            for gi in local_seq_idxs:
                ql = int(q_lens[gi])
                t_np[row_off : row_off + ql] = temps_seq[gi]
                p_np[row_off : row_off + ql] = top_p_seq[gi]
                k_np[row_off : row_off + ql] = top_k_seq[gi]
                base_seed = int(seeds_seq[gi]) & mask64
                for rel in range(ql):
                    if rel == 0:
                        z = base_seed
                    else:
                        x = (base_seed + rel * 0x9E37_79B9_7F4A_7C15) & mask64
                        x = ((x ^ (x >> 30)) * 0xBF58_476D_1CE4_E5B9) & mask64
                        x = ((x ^ (x >> 27)) * 0x94D0_49BB_1331_11EB) & mask64
                        z = (x ^ (x >> 31)) & mask64
                    s_np[row_off + rel] = z - (1 << 64) if z >= (1 << 63) else z
                row_off += ql
            active_tk = k_np[:local_rows]
            active_tp = p_np[:local_rows]
            no_trunc_hint = bool((active_tk <= 0).all()) and bool((active_tp >= 1.0).all())
            max_top_k_hint = (
                int(active_tk.max())
                if (not no_trunc_hint and bool((active_tk > 0).all()))
                else 0
            )
            self._temp_npu[parity][:local_rows].copy_(
                self._temp_cpu[parity][:local_rows], non_blocking=True
            )
            self._top_p_npu[parity][:local_rows].copy_(
                self._top_p_cpu[parity][:local_rows], non_blocking=True
            )
            self._top_k_npu[parity][:local_rows].copy_(
                self._top_k_cpu[parity][:local_rows], non_blocking=True
            )
            self._seed_npu[parity][:local_rows].copy_(
                self._seed_cpu[parity][:local_rows], non_blocking=True
            )
            sampled, sampled_lps, ru_toks, ru_lps = sample_tp8_logits(
                gathered_full[:local_rows, : self.vocab_size],
                temperatures=self._temp_npu[parity][:local_rows],
                top_p=self._top_p_npu[parity][:local_rows],
                top_k=self._top_k_npu[parity][:local_rows],
                rng_seeds=self._seed_npu[parity][:local_rows],
                tp_group=None,
                world_size=1,
                vocab_size=self.vocab_size,
                return_top2=True,
                max_top_k_hint=max_top_k_hint,
                no_truncation_hint=no_trunc_hint,
            )
            tok_pair = torch.stack((sampled, ru_toks), dim=1)
            lp_pair = torch.stack((sampled_lps.view(torch.int32), ru_lps.view(torch.int32)), dim=1)
            packed_rows = torch.cat((tok_pair, lp_pair), dim=1)
            if ragged_pad_idx_t is not None:
                self.dp_out_tokens_local[parity].index_copy_(0, ragged_pad_idx_t, tok_pair)
                self.dp_out_logprobs_local[parity].index_copy_(0, ragged_pad_idx_t, lp_pair)
                self.dp_out_packed_local[parity].index_copy_(0, ragged_pad_idx_t, packed_rows)
            else:
                self.dp_out_tokens_local[parity][:local_rows].copy_(tok_pair)
                self.dp_out_logprobs_local[parity][:local_rows].copy_(lp_pair)
                self.dp_out_packed_local[parity][:local_rows].copy_(packed_rows)
        self._dp_allgather_top2(dp_stride, parity)

    def _sample_dp2_stochastic_post_logits(
        self,
        *,
        plan: StepPlanView,
        logits: torch.Tensor,
        num_sample: int,
        local_num_sample: int,
        dp_stride: int,
        parity: int,
        loc_sample_plan_idxs: list[int],
        loc_sample_slots_list: list[int],
        use_penalty: bool,
        use_logit_mask: bool,
    ) -> None:
        ag_rows = max(local_num_sample, 1)
        gathered_full = self._gather_tp_logits_for_sampler(logits[:ag_rows])
        if local_num_sample > 0:
            from xengine_worker.sampler import sample_tp8_logits

            p_idxs = np.asarray(loc_sample_plan_idxs, dtype=np.intp)
            self._temp_np[parity][:local_num_sample] = plan.temperatures(num_sample)[p_idxs]
            self._top_p_np[parity][:local_num_sample] = plan.top_p(num_sample)[p_idxs]
            self._top_k_np[parity][:local_num_sample] = plan.top_k(num_sample)[p_idxs]
            self._seed_np[parity][:local_num_sample] = plan.rng_seeds(num_sample).view(np.int64)[
                p_idxs
            ]
            self._temp_npu[parity][:local_num_sample].copy_(
                self._temp_cpu[parity][:local_num_sample], non_blocking=True
            )
            self._top_p_npu[parity][:local_num_sample].copy_(
                self._top_p_cpu[parity][:local_num_sample], non_blocking=True
            )
            self._top_k_npu[parity][:local_num_sample].copy_(
                self._top_k_cpu[parity][:local_num_sample], non_blocking=True
            )
            self._seed_npu[parity][:local_num_sample].copy_(
                self._seed_cpu[parity][:local_num_sample], non_blocking=True
            )

            active_pen_state: SlotPenaltyState | None = None
            slots_t: torch.Tensor | None = None
            reset_t: torch.Tensor | None = None
            pres_t: torch.Tensor | None = None
            freq_t: torch.Tensor | None = None
            if use_penalty:
                if self._penalty_state is None:
                    self._penalty_state = SlotPenaltyState(self.max_seqs + 1, device=self.device)
                active_pen_state = self._penalty_state
                self._pen_pres_np[parity][:local_num_sample] = plan.presence_penalties(num_sample)[
                    p_idxs
                ]
                self._pen_freq_np[parity][:local_num_sample] = plan.frequency_penalties(num_sample)[
                    p_idxs
                ]
                self._pen_reset_np[parity][:local_num_sample] = plan.penalty_reset_mask(num_sample)[
                    p_idxs
                ]
                self._pen_slots_np[parity][:local_num_sample] = np.asarray(
                    loc_sample_slots_list, dtype=np.int64
                )
                pres_t = self._pen_pres_npu[parity][:local_num_sample]
                freq_t = self._pen_freq_npu[parity][:local_num_sample]
                reset_t = self._pen_reset_npu[parity][:local_num_sample]
                slots_t = self._pen_slots_npu[parity][:local_num_sample]
                pres_t.copy_(self._pen_pres_cpu[parity][:local_num_sample], non_blocking=True)
                freq_t.copy_(self._pen_freq_cpu[parity][:local_num_sample], non_blocking=True)
                reset_t.copy_(self._pen_reset_cpu[parity][:local_num_sample], non_blocking=True)
                slots_t.copy_(self._pen_slots_cpu[parity][:local_num_sample], non_blocking=True)

            mask_flags_t: torch.Tensor | None = None
            mask_bits_t: torch.Tensor | None = None
            if use_logit_mask:
                needed_words = max(1, (self.vocab_size + 31) // 32)
                raw_bits = plan.logit_mask_bits(num_sample).view(np.int32)
                mask_flags_t = torch.from_numpy(
                    plan.logit_mask_row_flags(num_sample)[p_idxs].copy()
                ).to(self.device, non_blocking=True)
                mask_bits_t = torch.from_numpy(
                    raw_bits[p_idxs, : min(raw_bits.shape[1], needed_words)].copy()
                ).to(self.device, non_blocking=True)

            active_temp = self._temp_np[parity][:local_num_sample]
            active_tk = self._top_k_np[parity][:local_num_sample]
            active_tp = self._top_p_np[parity][:local_num_sample]
            all_greedy_hint = bool((active_temp <= 0.0).all())
            max_top_k_hint = int(active_tk.max()) if bool((active_tk > 0).all()) else 0
            no_trunc_hint = bool((active_tk <= 0).all()) and bool((active_tp >= 1.0).all())
            full_logits = gathered_full[:local_num_sample]
            sampled, sampled_lps, ru_toks, ru_lps = sample_tp8_logits(
                full_logits,
                temperatures=self._temp_npu[parity][:local_num_sample],
                top_p=self._top_p_npu[parity][:local_num_sample],
                top_k=self._top_k_npu[parity][:local_num_sample],
                rng_seeds=self._seed_npu[parity][:local_num_sample],
                tp_group=None,
                world_size=1,
                vocab_size=self.vocab_size,
                penalty_state=active_pen_state,
                slots=slots_t,
                reset_mask=reset_t,
                admission_ids=(
                    active_pen_state.stage_admissions(plan, self._pen_slots_np[parity][:local_num_sample])
                    if active_pen_state is not None else None
                ),
                presence_penalties=pres_t,
                frequency_penalties=freq_t,
                logit_mask_row_flags=mask_flags_t,
                logit_mask_bits=mask_bits_t,
                return_top2=True,
                max_top_k_hint=max_top_k_hint,
                no_truncation_hint=no_trunc_hint,
                all_greedy_hint=all_greedy_hint,
            )
            self.dp_out_tokens_local[parity][:local_num_sample, 0].copy_(sampled)
            self.dp_out_tokens_local[parity][:local_num_sample, 1].copy_(ru_toks)
            self.dp_out_logprobs_local[parity][:local_num_sample, 0].copy_(
                sampled_lps.view(torch.int32)
            )
            self.dp_out_logprobs_local[parity][:local_num_sample, 1].copy_(ru_lps.view(torch.int32))
            self.dp_out_packed_local[parity][:local_num_sample, :2].copy_(
                self.dp_out_tokens_local[parity][:local_num_sample]
            )
            self.dp_out_packed_local[parity][:local_num_sample, 2:].copy_(
                self.dp_out_logprobs_local[parity][:local_num_sample]
            )
        self._dp_allgather_top2(dp_stride, parity)

    def _drain_in_flight_npugraph(self) -> None:
        """Drain any in-flight NPUGraph replay before launching uncaptured HCCL/CCU collectives.

        On CANN 9.2.1 (`CCU_SCHED`), enqueuing uncaptured HCCL/P2P collectives (`eager:prefill`,
        `eager:mixed`, `_sync_kv_pages_across_dp`, or stochastic post-logits all-gather) onto a
        stream while a captured `NPUGraph.replay()` (main graph or async `dspark_drafter`
        `draft_graph`) is still executing deadlocks the hardware TaskScheduler across ranks.
        """
        if self._npugraph_in_flight:
            torch.npu.current_stream(self.device).synchronize()
            self._npugraph_in_flight = False
            if (
                self.dspark_drafter is not None
                and self.dspark_drafter._draft_d2h_pending is not None
            ):
                self.dspark_drafter.materialize_pending_d2h()

    @torch.inference_mode()
    def encode_multimodal(self, plan: StepPlanView, header: StepHeader) -> int:
        """Execute `StepOpcode::EncodeMultimodal`: run DeepSeek-V4.1 ViT + Aligner for one slot."""
        req_slot = int(header.num_seqs)
        path_len = int(header.num_encoder_tokens)
        cached_prefix = int(header.num_decoder_rows)
        if path_len == 0:
            self._slot_mm_states.pop(req_slot, None)
            self._slot_mm_fresh.discard(req_slot)
            return 1
        if self.vision_tower is None:
            raise RuntimeError(
                "received StepOpcode::EncodeMultimodal on a text-only DeepSeekV41AscendStepRunner"
            )
        manifest_path = plan.mm_manifest_path(path_len)
        manifest = load_staged_manifest(manifest_path)
        self._mm_start_event.record()
        state = self.vision_tower.encode_manifest(manifest, cached_prefix_tokens=cached_prefix)
        self._mm_end_event.record()
        self._mm_end_event.synchronize()
        self._slot_mm_states[req_slot] = state
        self._slot_mm_fresh.add(req_slot)
        return max(1, int(self._mm_start_event.elapsed_time(self._mm_end_event) * 1000.0))

    def execute(self, plan: StepPlanView, header: StepHeader) -> tuple[list[SeqResult], int]:
        launched = self.launch(plan, header)
        return self.finish(launched)

    def launch(self, plan: StepPlanView, header: StepHeader) -> _AscendLaunchedStep:
        parity = self._step_parity
        self._step_parity ^= 1

        num_seqs = int(header.num_seqs)
        total_tokens = int(header.num_encoder_tokens)
        num_sample = int(header.num_sample_rows)
        is_spec_step = (header.is_dspark_verify != 0) or (
            self.spec_method == "ngram"
            and self.num_spec_tokens > 0
            and (header.flags & STEP_FLAG_DECODE_ONLY) != 0
        )
        is_decode_only = (header.flags & STEP_FLAG_DECODE_ONLY) != 0 and not is_spec_step
        use_dev_tok = is_decode_only and (header.flags & STEP_FLAG_DEVICE_TOKENS) != 0
        use_sampling = (header.flags & STEP_FLAG_SAMPLING) != 0
        use_penalty = (header.flags & STEP_FLAG_PENALTY) != 0
        use_logit_mask = (header.flags & STEP_FLAG_LOGIT_MASK) != 0
        is_multimodal = (header.flags & STEP_FLAG_MULTIMODAL) != 0

        if self.use_dp_attn and not is_multimodal:
            return self._launch_dp2(plan, header, parity)
        if total_tokens > self._local_max_r:
            raise RuntimeError(
                f"Non-DP step received total_tokens={total_tokens} exceeding local workspace "
                f"capacity _local_max_r={self._local_max_r} (is_multimodal={is_multimodal})"
            )

        tok_np = plan.token_ids(total_tokens)
        pos_np = plan.positions(total_tokens)
        slot_np = plan.req_slot_ids(total_tokens)
        q_start_np = plan.query_start_loc(num_seqs + 1)
        sample_rows_np = plan.sample_row_indices(num_sample)
        sample_slots_np = slot_np[sample_rows_np] if num_sample > 0 else np.empty(0, dtype=np.int32)
        seq_slots_np = slot_np[q_start_np[:num_seqs]]
        max_slot_end = min(self.max_seqs, int(slot_np.max()) + 1)
        pt_np = plan.global_kv_page_table(max_slot_end)[:, : self.bt_width]
        active_mla_pt = (pt_np[seq_slots_np, :] + 1).astype(np.int32)

        q_lens = np.diff(q_start_np)
        p_min = pos_np[q_start_np[:num_seqs]].astype(np.int64)
        p_max = pos_np[q_start_np[1:] - 1].astype(np.int64)
        swa_pt = (
            self.swa_pool.map_active_windows(active_mla_pt, p_min, p_max)
            if self.swa_pool is not None
            else active_mla_pt
        )

        row_seq_ids = np.repeat(np.arange(num_seqs, dtype=np.int64), q_lens)
        row_rel_pos = np.arange(total_tokens, dtype=np.int64) - np.repeat(
            q_start_np[:num_seqs].astype(np.int64), q_lens
        )
        row_comp_slots = (slot_np.astype(np.int64) + 1).clip(0, self.max_seqs)
        c_hi = np.clip(pos_np.astype(np.int64) // 128, 0, self.bt_width - 1)
        phys_write_pages = swa_pt[row_seq_ids, c_hi].astype(np.int64)
        swa_write_slots = np.where(
            phys_write_pages > 0, (phys_write_pages * 128) + (pos_np.astype(np.int64) % 128), 0
        )
        mla_write_pages = active_mla_pt[row_seq_ids, c_hi].astype(np.int64)
        max_seq_len_bound = int(p_max.max()) + 1 if num_seqs > 0 else 128

        self.start_events[parity].record()
        flash_completed = (
            self._stage_flash_offload_step(
                active_mla_pt=active_mla_pt,
                mla_write_pages=mla_write_pages,
                pos_np=pos_np,
                q_start_np=q_start_np,
                num_seqs=num_seqs,
            )
            if self.flash_offload is not None and num_seqs > 0
            else []
        )

        h2d_slots = self._h2d_slots_cpu[parity][:num_seqs]
        h2d_slots.copy_(torch.from_numpy(seq_slots_np.astype(np.int64, copy=False)))
        self.slots_npu[:num_seqs].copy_(h2d_slots, non_blocking=True)
        if use_dev_tok:
            s_idx = self.slots_npu[:num_seqs]
            torch.index_select(self.slot_last_tok_npu, 0, s_idx, out=self.token_ids_npu[:num_seqs])
            torch.index_select(self.slot_lb_npu, 0, s_idx, out=self.lookback_npu[:num_seqs])
        else:
            h2d_tok = self._h2d_tok_cpu[parity][:total_tokens]
            h2d_tok.copy_(torch.from_numpy(tok_np.astype(np.int32, copy=False)))
            self.token_ids_npu[:total_tokens].copy_(h2d_tok, non_blocking=True)
        h2d_pos = self._h2d_pos_cpu[parity][:total_tokens]
        h2d_pos.copy_(torch.from_numpy(pos_np.astype(np.int32, copy=False)))
        self.positions_npu[:total_tokens].copy_(h2d_pos, non_blocking=True)
        h2d_rs = self._h2d_row_seq_cpu[parity][:total_tokens]
        h2d_rs.copy_(torch.from_numpy(row_seq_ids))
        self.row_seq_ids_npu[:total_tokens].copy_(h2d_rs, non_blocking=True)
        h2d_rr = self._h2d_row_rel_cpu[parity][:total_tokens]
        h2d_rr.copy_(torch.from_numpy(row_rel_pos))
        self.row_rel_pos_npu[:total_tokens].copy_(h2d_rr, non_blocking=True)
        h2d_rc = self._h2d_row_comp_cpu[parity][:total_tokens]
        h2d_rc.copy_(torch.from_numpy(row_comp_slots))
        self.row_comp_slots_npu[:total_tokens].copy_(h2d_rc, non_blocking=True)
        if (
            is_spec_step
            and total_tokens > 0
            and self.dspark_drafter is not None
            and (not self._has_cpu_engram or not self.use_dp_attn)
        ):
            self.dspark_drafter.resolve_device_tokens(
                self.token_ids_npu[:total_tokens],
                self.row_comp_slots_npu[:total_tokens],
                self.row_rel_pos_npu[:total_tokens],
            )
        h2d_sw = self._h2d_swa_write_cpu[parity][:total_tokens]
        h2d_sw.copy_(torch.from_numpy(swa_write_slots))
        self.swa_write_slots_npu[:total_tokens].copy_(h2d_sw, non_blocking=True)
        h2d_mw = self._h2d_mla_write_cpu[parity][:total_tokens]
        h2d_mw.copy_(torch.from_numpy(mla_write_pages))
        self.mla_write_pages_npu[:total_tokens].copy_(h2d_mw, non_blocking=True)
        h2d_sbt = self._h2d_swa_bt_cpu[parity][:num_seqs]
        h2d_sbt.copy_(torch.from_numpy(swa_pt.astype(np.int32, copy=False)))
        self.swa_bt_npu[:num_seqs].copy_(h2d_sbt, non_blocking=True)
        h2d_mbt = self._h2d_mla_bt_cpu[parity][:num_seqs]
        h2d_mbt.copy_(torch.from_numpy(active_mla_pt))
        self.mla_bt_npu[:num_seqs].copy_(h2d_mbt, non_blocking=True)
        if self.has_engram:
            if use_dev_tok and self._has_cpu_engram:
                # Drain previous step's D2H copy so CPU-resident Engram sees exact sampled token
                if self._prev_launched_parity >= 0 and self._prev_sample_slots:
                    self.end_events[self._prev_launched_parity].synchronize()
                    self._npugraph_in_flight = False
                    prev_toks = self.out_io_cpu_tokens[self._prev_launched_parity][
                        : len(self._prev_sample_slots)
                    ].tolist()
                    for i, ps in enumerate(self._prev_sample_slots):
                        self._slot_last_tok_cpu[ps] = int(prev_toks[i][0])
                dev_tok_cpu = self._slot_last_tok_cpu[seq_slots_np].copy()
                dev_lb_cpu = self._slot_lb_cpu[seq_slots_np].copy()
                self._last_tok_cpu = torch.from_numpy(dev_tok_cpu)
                self._last_lb_cpu = torch.from_numpy(dev_lb_cpu)
                # Advance CPU lookback mirror for next step
                for s_i, sl in enumerate(seq_slots_np):
                    self._slot_lb_cpu[sl, 0:2] = dev_lb_cpu[s_i, 1:3]
                    self._slot_lb_cpu[sl, 2] = dev_tok_cpu[s_i]
            else:
                tok_engram_np = tok_np
                if (
                    self._has_cpu_engram
                    and self.dspark_drafter is not None
                    and total_tokens > 0
                    and np.any(tok_np == DEVICE_DRAFT_SENTINEL)
                ):
                    if self.dspark_drafter._draft_d2h_pending is not None:
                        self.dspark_drafter.draft_done_event.synchronize()
                        self._npugraph_in_flight = False
                        self.dspark_drafter.materialize_pending_d2h()
                    tok_engram_np = self.dspark_drafter.resolve_host_tokens(
                        tok_np, slot_np, q_start_np
                    )
                lb_np = plan.engram_prev_window(num_seqs).astype(np.int32, copy=True)
                self._last_tok_cpu = torch.from_numpy(tok_engram_np.astype(np.int32, copy=True))
                self._last_lb_cpu = torch.from_numpy(lb_np)
                if not use_dev_tok:
                    h2d_lb = self._h2d_lb_cpu[parity][:num_seqs]
                    h2d_lb.copy_(self._last_lb_cpu)
                    self.lookback_npu[:num_seqs].copy_(h2d_lb, non_blocking=True)
                # Record trailing 3 tokens per sequence into CPU lookback mirror
                for s_i in range(num_seqs):
                    sl = int(seq_slots_np[s_i])
                    s_beg = int(q_start_np[s_i])
                    s_end = int(q_start_np[s_i + 1])
                    seq_hist = np.concatenate(
                        [lb_np[s_i], tok_engram_np[s_beg:s_end].astype(np.int32)]
                    )
                    self._slot_lb_cpu[sl] = seq_hist[-3:]
            self._last_seq_ids_cpu = torch.from_numpy(row_seq_ids.copy())
            self._last_rel_pos_cpu = torch.from_numpy(row_rel_pos.copy())

        cpu_engram_graph_ok = (not self._has_cpu_engram) or bool(self._cpu_engram_staged_npu)
        use_graph = (
            is_decode_only
            and total_tokens == num_seqs
            and cpu_engram_graph_ok
            and (bool(self.decode_graphs) or bool(self.decode_graphs_by_tier))
        )
        verify_width = self.num_spec_tokens + 1
        can_stochastic_verify = (
            not use_sampling
            or (
                not use_penalty
                and not use_logit_mask
                and total_tokens <= int(self._temp_cpu[parity].shape[0])
            )
        )
        base_verify_ok = (
            is_spec_step
            and self.dspark_drafter is not None
            and not (use_penalty or use_logit_mask)
            and can_stochastic_verify
            and cpu_engram_graph_ok
            and bool(self.verify_graphs_by_tier)
        )
        is_uniform_verify = (
            base_verify_ok
            and total_tokens == num_seqs * verify_width
            and num_sample == total_tokens
            and bool(np.all(q_lens == verify_width))
        )
        is_ragged_verify = (
            base_verify_ok
            and not is_uniform_verify
            and can_use_ragged_verify_graph(
                q_start_np=q_start_np,
                q_lens=q_lens,
                pos_np=pos_np,
                seq_lens_np=plan.seq_lens(num_seqs),
                sample_rows_np=sample_rows_np,
                total_tokens=total_tokens,
                width=verify_width,
                max_seq_len=self.max_model_len,
                bt_width=self.bt_width,
            )
        )
        if not is_decode_only:
            for s_i in range(num_seqs):
                beg = int(q_start_np[s_i])
                if int(pos_np[beg]) == 0:
                    s_slot = int(slot_np[beg])
                    if s_slot in self._slot_mm_fresh:
                        self._slot_mm_fresh.discard(s_slot)
                    elif not is_multimodal:
                        self._slot_mm_states.pop(s_slot, None)
        graph: torch.npu.NPUGraph | None = None
        bucket = total_tokens
        ragged_pad_idx_t: torch.Tensor | None = None
        obs_key = ""
        if is_multimodal:
            graph = None
        elif is_uniform_verify or is_ragged_verify:
            cand_vb = next(
                (b for b in getattr(self, "_captured_verify_buckets", ()) if b >= num_seqs),
                None,
            )
            if cand_vb is not None:
                want_hi = (
                    self._high_batch_verify_width > 0
                    and num_seqs > 0
                    and int(q_lens.max()) <= self._high_batch_verify_width
                    and (
                        num_seqs >= self.spec_high_batch_threshold
                        or bool(np.all(q_lens == self._high_batch_verify_width))
                    )
                )
                for tier in self.decode_graph_tiers:
                    if (
                        want_hi
                        and max_seq_len_bound <= tier
                        and (tier, cand_vb) in self.verify_graphs_high_batch
                    ):
                        verify_width = self._high_batch_verify_width
                        is_uniform_verify = (
                            total_tokens == num_seqs * verify_width
                            and num_sample == total_tokens
                            and bool(np.all(q_lens == verify_width))
                        )
                        is_ragged_verify = not is_uniform_verify
                        bucket = cand_vb * verify_width
                        graph = self.verify_graphs_high_batch[(tier, cand_vb)]
                        obs_key = f"graph:verify:t{tier}:b{cand_vb}:w{verify_width}"
                        break
                    if max_seq_len_bound <= tier and (tier, cand_vb) in self.verify_graphs_by_tier:
                        bucket = cand_vb * verify_width
                        graph = self.verify_graphs_by_tier[(tier, cand_vb)]
                        obs_key = f"graph:verify:t{tier}:b{cand_vb}"
                        break
        elif use_graph:
            if self.decode_graphs_by_tier:
                cand_b = next((b for b in self._captured_buckets if b >= total_tokens), None)
                if cand_b is not None:
                    for tier in self.decode_graph_tiers:
                        if (
                            max_seq_len_bound <= tier
                            and (tier, cand_b) in self.decode_graphs_by_tier
                        ):
                            bucket = cand_b
                            graph = self.decode_graphs_by_tier[(tier, cand_b)]
                            obs_key = f"graph:decode:t{tier}:b{cand_b}"
                            break
            elif self.decode_graphs:
                cand_b = select_decode_bucket(total_tokens, self.max_graph_bucket)
                graph = self.decode_graphs.get(cand_b)
                if graph is not None:
                    bucket = cand_b
                    obs_key = f"graph:decode:b{cand_b}"
        if not obs_key:
            if is_decode_only:
                mode_tag = "decode"
            elif is_spec_step:
                if is_uniform_verify or is_ragged_verify:
                    mode_tag = "verify"
                elif num_seqs > 1 and bool(np.any(q_lens <= verify_width)):
                    mode_tag = "mixed"
                else:
                    mode_tag = "prefill"
            else:
                mode_tag = "prefill"
            obs_key = f"eager:{mode_tag}"

        main_x_out: torch.Tensor | None = None
        if graph is not None:
            if is_ragged_verify:
                # Scatter ragged [total_tokens] into uniform [cand_vb * verify_width] slots
                # with dummy zero write slots for padded positions (no KV/comp mutation).
                pad_map_np = (row_seq_ids * verify_width + row_rel_pos).astype(np.int64)
                h2d_pm = self._h2d_sample_idx_cpu[parity][:total_tokens]
                h2d_pm.copy_(torch.from_numpy(pad_map_np))
                ragged_pad_idx_t = self._sample_idx_npu[:total_tokens]
                ragged_pad_idx_t.copy_(h2d_pm, non_blocking=True)
                p_tok = self.token_ids_npu[:total_tokens].clone()
                p_pos = self.positions_npu[:total_tokens].clone()
                p_rs = self.row_seq_ids_npu[:total_tokens].clone()
                p_rr = self.row_rel_pos_npu[:total_tokens].clone()
                p_rc = self.row_comp_slots_npu[:total_tokens].clone()
                p_sw = self.swa_write_slots_npu[:total_tokens].clone()
                p_mw = self.mla_write_pages_npu[:total_tokens].clone()
                self.token_ids_npu[:bucket].zero_()
                self.positions_npu[:bucket].zero_()
                self.row_seq_ids_npu[:bucket].zero_()
                self.row_rel_pos_npu[:bucket].zero_()
                self.row_comp_slots_npu[:bucket].zero_()
                self.swa_write_slots_npu[:bucket].zero_()
                self.mla_write_pages_npu[:bucket].zero_()
                self.token_ids_npu.index_copy_(0, ragged_pad_idx_t, p_tok)
                self.positions_npu.index_copy_(0, ragged_pad_idx_t, p_pos)
                self.row_seq_ids_npu.index_copy_(0, ragged_pad_idx_t, p_rs)
                self.row_rel_pos_npu.index_copy_(0, ragged_pad_idx_t, p_rr)
                self.row_comp_slots_npu.index_copy_(0, ragged_pad_idx_t, p_rc)
                self.swa_write_slots_npu.index_copy_(0, ragged_pad_idx_t, p_sw)
                self.mla_write_pages_npu.index_copy_(0, ragged_pad_idx_t, p_mw)
            elif bucket > total_tokens:
                self.token_ids_npu[total_tokens:bucket].zero_()
                self.positions_npu[total_tokens:bucket].zero_()
                self.row_seq_ids_npu[total_tokens:bucket].zero_()
                self.row_rel_pos_npu[total_tokens:bucket].zero_()
                self.row_comp_slots_npu[total_tokens:bucket].zero_()
                self.swa_write_slots_npu[total_tokens:bucket].zero_()
                self.mla_write_pages_npu[total_tokens:bucket].zero_()
            if is_ragged_verify:
                self._stage_mega_active_mask(
                    pad_rows=bucket, parity=parity, active_indices=pad_map_np
                )
            else:
                self._stage_mega_active_mask(
                    pad_rows=bucket, parity=parity, active_rows=total_tokens
                )
            if self._cpu_engram_layers:
                self._stage_cpu_engram_step(
                    parity=parity,
                    total_tokens=total_tokens,
                    num_seqs=num_seqs,
                    pad_rows=bucket,
                    pad_map_np=pad_map_np if is_ragged_verify else None,
                )
            if self.flash_offload is not None:
                self.flash_offload.wait_h2d_on_compute_stream()
            graph.replay()
            self._npugraph_in_flight = True
            if ragged_pad_idx_t is not None:
                if self.dspark_main_x_buf is not None:
                    main_x_out = self.dspark_main_x_buf.index_select(0, ragged_pad_idx_t)
            elif self.dspark_main_x_buf is not None:
                main_x_out = self.dspark_main_x_buf[:total_tokens]
            if (use_sampling or use_penalty or use_logit_mask) and num_sample > 0:
                self._drain_in_flight_npugraph()
                if is_spec_step:
                    local_logits = (
                        self.logits_buf.index_select(0, ragged_pad_idx_t)
                        if ragged_pad_idx_t is not None
                        else self.logits_buf[:total_tokens]
                    )
                    self._apply_stochastic_verify_sampling(
                        plan=plan,
                        local_logits=local_logits,
                        num_seqs=num_seqs,
                        q_start_np=q_start_np,
                        total_tokens=total_tokens,
                        parity=parity,
                    )
                else:
                    if use_penalty and self._penalty_state is None:
                        self._penalty_state = SlotPenaltyState(
                            self.max_seqs + 1, device=self.device
                        )
                    full_logits = self._gather_tp_logits_for_sampler(self.logits_buf[:num_sample])
                    stage_and_sample_stochastic_logits(
                        plan=plan,
                        logits=full_logits[:, : self.vocab_size],
                        count=num_sample,
                        vocab_size=self.vocab_size,
                        world_size=1,
                        tp_group=None,
                        temp_np=self._temp_np[parity],
                        top_p_np=self._top_p_np[parity],
                        top_k_np=self._top_k_np[parity],
                        seed_np=self._seed_np[parity],
                        temp_cpu=self._temp_cpu[parity],
                        top_p_cpu=self._top_p_cpu[parity],
                        top_k_cpu=self._top_k_cpu[parity],
                        seed_cpu=self._seed_cpu[parity],
                        temp_gpu=self._temp_npu[parity],
                        top_p_gpu=self._top_p_npu[parity],
                        top_k_gpu=self._top_k_npu[parity],
                        seed_gpu=self._seed_npu[parity],
                        out_tokens_gpu=self.out_tokens_npu[parity],
                        out_logprobs_gpu=self.out_logprobs_npu[parity],
                        use_penalty=use_penalty,
                        penalty_state=self._penalty_state,
                        sample_slots_np=sample_slots_np,
                        slots_stage_np=self._pen_slots_np[parity],
                        pres_stage_np=self._pen_pres_np[parity],
                        freq_stage_np=self._pen_freq_np[parity],
                        reset_stage_np=self._pen_reset_np[parity],
                        slots_cpu=self._pen_slots_cpu[parity],
                        pres_cpu=self._pen_pres_cpu[parity],
                        freq_cpu=self._pen_freq_cpu[parity],
                        reset_cpu=self._pen_reset_cpu[parity],
                        slots_gpu=self._pen_slots_npu[parity],
                        pres_gpu=self._pen_pres_npu[parity],
                        freq_gpu=self._pen_freq_npu[parity],
                        reset_gpu=self._pen_reset_npu[parity],
                        use_logit_mask=use_logit_mask,
                    )
            elif ragged_pad_idx_t is not None:
                self.out_tokens_npu[parity][:num_sample].copy_(
                    self.out_tokens_npu[0].index_select(0, ragged_pad_idx_t)
                )
                self.out_logprobs_npu[parity][:num_sample].copy_(
                    self.out_logprobs_npu[0].index_select(0, ragged_pad_idx_t)
                )
            elif parity != 0:
                self.out_tokens_npu[parity][:num_sample].copy_(
                    self.out_tokens_npu[0][:num_sample]
                )
                self.out_logprobs_npu[parity][:num_sample].copy_(
                    self.out_logprobs_npu[0][:num_sample]
                )
        else:
            self._drain_in_flight_npugraph()
            uniform_w = (
                int(q_lens[0])
                if (
                    num_seqs > 0 and 1 <= int(q_lens[0]) <= 16 and bool(np.all(q_lens == q_lens[0]))
                )
                else 0
            )
            self._stage_mega_active_mask(
                pad_rows=total_tokens, parity=parity, active_rows=total_tokens
            )
            if self._cpu_engram_layers:
                self._stage_cpu_engram_step(
                    parity=parity,
                    total_tokens=total_tokens,
                    num_seqs=num_seqs,
                    pad_rows=total_tokens,
                    pad_map_np=None,
                )
            final_h = self._forward_backbone(
                rows=total_tokens,
                num_seqs=num_seqs,
                max_seq_len_bound=max_seq_len_bound,
                uniform_width=uniform_w,
                qsl_np=None if (uniform_w >= 1 and not is_multimodal) else q_start_np,
                pos_np=None if (uniform_w >= 1 and not is_multimodal) else pos_np,
                slot_np=slot_np if is_multimodal else None,
                is_multimodal=is_multimodal,
                allow_flash_on_demand=(self.flash_offload is not None),
            )
            if self.dspark_main_x_buf is not None:
                main_x_out = self.dspark_main_x_buf[:total_tokens]
            if num_sample > 0:
                h2d_sidx = self._h2d_sample_idx_cpu[parity][:num_sample]
                h2d_sidx.copy_(torch.from_numpy(sample_rows_np.astype(np.int64, copy=False)))
                sample_idx = self._sample_idx_npu[:num_sample]
                sample_idx.copy_(h2d_sidx, non_blocking=True)
                sample_h = final_h.index_select(0, sample_idx)
                logits = self._compute_lm_head(sample_h, out=self.logits_buf[:num_sample])
                if use_sampling or use_penalty or use_logit_mask:
                    if (
                        is_spec_step
                        and not use_penalty
                        and not use_logit_mask
                        and num_sample == total_tokens
                    ):
                        self._apply_stochastic_verify_sampling(
                            plan=plan,
                            local_logits=logits[:num_sample],
                            num_seqs=num_seqs,
                            q_start_np=q_start_np,
                            total_tokens=total_tokens,
                            parity=parity,
                        )
                    else:
                        if use_penalty and self._penalty_state is None:
                            self._penalty_state = SlotPenaltyState(
                                self.max_seqs + 1, device=self.device
                            )
                        full_logits = self._gather_tp_logits_for_sampler(logits[:num_sample])
                        stage_and_sample_stochastic_logits(
                            plan=plan,
                            logits=full_logits[:, : self.vocab_size],
                            count=num_sample,
                            vocab_size=self.vocab_size,
                            world_size=1,
                            tp_group=None,
                            temp_np=self._temp_np[parity],
                            top_p_np=self._top_p_np[parity],
                            top_k_np=self._top_k_np[parity],
                            seed_np=self._seed_np[parity],
                            temp_cpu=self._temp_cpu[parity],
                            top_p_cpu=self._top_p_cpu[parity],
                            top_k_cpu=self._top_k_cpu[parity],
                            seed_cpu=self._seed_cpu[parity],
                            temp_gpu=self._temp_npu[parity],
                            top_p_gpu=self._top_p_npu[parity],
                            top_k_gpu=self._top_k_npu[parity],
                            seed_gpu=self._seed_npu[parity],
                            out_tokens_gpu=self.out_tokens_npu[parity],
                            out_logprobs_gpu=self.out_logprobs_npu[parity],
                            use_penalty=use_penalty,
                            penalty_state=self._penalty_state,
                            sample_slots_np=sample_slots_np,
                            slots_stage_np=self._pen_slots_np[parity],
                            pres_stage_np=self._pen_pres_np[parity],
                            freq_stage_np=self._pen_freq_np[parity],
                            reset_stage_np=self._pen_reset_np[parity],
                            slots_cpu=self._pen_slots_cpu[parity],
                            pres_cpu=self._pen_pres_cpu[parity],
                            freq_cpu=self._pen_freq_cpu[parity],
                            reset_cpu=self._pen_reset_cpu[parity],
                            slots_gpu=self._pen_slots_npu[parity],
                            pres_gpu=self._pen_pres_npu[parity],
                            freq_gpu=self._pen_freq_npu[parity],
                            reset_gpu=self._pen_reset_npu[parity],
                            use_logit_mask=use_logit_mask,
                        )
                else:
                    self.tp_comm.top2_argmax(
                        logits,
                        vocab_per_rank=self.vocab_per_rank,
                        out_tokens=self.out_tokens_npu[parity],
                        out_logprobs=self.out_logprobs_npu[parity],
                    )

        if self.flash_offload is not None:
            self._flash_has_prev_hits = max_seq_len_bound > self.index_topk
            if flash_completed:
                self.flash_offload.rolling_writeback_completed_pages(flash_completed)
        # Commit sampled tokens & lookback into device-resident slot state for next decode step
        if num_sample > 0 and not is_spec_step:
            h2d_ss = self._h2d_samp_slots_cpu[parity][:num_sample]
            h2d_ss.copy_(torch.from_numpy(sample_slots_np.astype(np.int64, copy=False)))
            samp_slots_t = self._samp_slots_npu[:num_sample]
            samp_slots_t.copy_(h2d_ss, non_blocking=True)
            self.slot_last_tok_npu.index_copy_(
                0, samp_slots_t, self.out_tokens_npu[parity][:num_sample, 0]
            )
            if is_decode_only and total_tokens == num_seqs:
                s_idx = self.slots_npu[:num_seqs]
                self.next_lb_npu[:num_seqs, 0:2].copy_(self.lookback_npu[:num_seqs, 1:3])
                self.next_lb_npu[:num_seqs, 2].copy_(self.token_ids_npu[:num_seqs])
                self.slot_lb_npu.index_copy_(0, s_idx, self.next_lb_npu[:num_seqs])
            elif self.has_engram:
                h2d_slb = self._h2d_slot_lb_cpu[parity]
                h2d_slb.copy_(torch.from_numpy(self._slot_lb_cpu))
                self.slot_lb_npu.copy_(h2d_slb, non_blocking=True)

        if (self.is_result_rank or self._has_cpu_engram or is_spec_step) and num_sample > 0:
            self.out_io_cpu_tokens[parity][:num_sample].copy_(
                self.out_tokens_npu[parity][:num_sample], non_blocking=True
            )
            self.out_io_cpu_logprobs[parity][:num_sample].copy_(
                self.out_logprobs_npu[parity][:num_sample], non_blocking=True
            )
        self.end_events[parity].record()
        self._prev_launched_parity = parity
        self._prev_sample_slots = [int(s) for s in sample_slots_np[:num_sample]]

        spec_ctx = (
            _AscendSpecVerifyContext(
                num_sample=num_sample,
                sample_rows_np=sample_rows_np.copy(),
                slot_np=slot_np.copy(),
                tok_np=tok_np.copy(),
                pos_np=pos_np.copy(),
                q_start_np=q_start_np.copy(),
                pt_np=pt_np.copy(),
                main_x_out=main_x_out,
            )
            if is_spec_step and num_sample > 0
            else None
        )
        return _AscendLaunchedStep(
            parity=parity,
            num_out=num_sample,
            sample_slots_out=self._prev_sample_slots,
            spec_ctx=spec_ctx,
            obs_key=obs_key,
        )

    def _record_obs(
        self,
        obs_key: str,
        exec_us: int,
        *,
        verified: list[Any] | None = None,
    ) -> None:
        if self._obs_path is None:
            return
        self._obs_steps += 1
        key = obs_key or "unknown"
        self._obs_counts[key] = self._obs_counts.get(key, 0) + 1
        self._obs_us_sum[key] = self._obs_us_sum.get(key, 0) + exec_us
        if verified is not None:
            self._obs_spec_verify_steps += 1
            for item in verified:
                n_drafted = max(0, len(item.rows) - 1)
                if n_drafted > 0:
                    n_emitted = len(item.accepted_tokens)
                    self._obs_spec_accepted_tokens += max(0, n_emitted - 1)
                    self._obs_spec_draft_tokens += n_drafted
        if (self._obs_steps & 31) == 0:
            self._flush_obs()

    def _flush_obs(self) -> None:
        if self._obs_path is None:
            return
        payload = {
            "steps": self._obs_steps,
            "tiers": list(self.decode_graph_tiers),
            "buckets": list(getattr(self, "_captured_buckets", ())),
            "verify_buckets": list(getattr(self, "_captured_verify_buckets", ())),
            "num_spec_tokens": self.num_spec_tokens,
            "counts": dict(sorted(self._obs_counts.items())),
            "mean_us": {
                k: round(self._obs_us_sum[k] / c, 1)
                for k, c in sorted(self._obs_counts.items())
                if c > 0
            },
            "spec_verify_steps": self._obs_spec_verify_steps,
            "spec_draft_tokens": self._obs_spec_draft_tokens,
            "spec_accepted_tokens": self._obs_spec_accepted_tokens,
            "spec_alpha": (
                round(self._obs_spec_accepted_tokens / self._obs_spec_draft_tokens, 4)
                if self._obs_spec_draft_tokens > 0
                else 0.0
            ),
        }
        if self.flash_offload is not None:
            payload["flash_offload"] = {
                "hot_hbm_pages": self.flash_offload.hot_hbm_pages,
                "num_logical_pages": self.flash_offload.num_logical_pages,
                "bytes_per_page": self.flash_offload.bytes_per_page,
                "hot_hits": self.flash_offload.hot_hits,
                "cold_reloads_h2d": self.flash_offload.cold_reloads_h2d,
                "eager_on_demand_reloads_h2d": self.flash_offload.eager_on_demand_reloads_h2d,
                "rolling_backs_d2h": self.flash_offload.rolling_backs_d2h,
                "clean_evictions": self.flash_offload.clean_evictions,
                "dirty_evictions_d2h": self.flash_offload.dirty_evictions_d2h,
            }
        tmp = self._obs_path.with_suffix(self._obs_path.suffix + ".tmp")
        self._obs_path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self._obs_path)

    def finish(self, launched: _AscendLaunchedStep) -> tuple[list[SeqResult], int]:
        p = launched.parity
        self.end_events[p].synchronize()
        exec_us = max(0, int(self.start_events[p].elapsed_time(self.end_events[p]) * 1000.0))
        if self.dspark_drafter is not None:
            self.dspark_drafter.materialize_pending_d2h()
        if launched.spec_ctx is not None:
            ctx = launched.spec_ctx
            if launched.dp_out_indices is not None:
                flat_idxs = np.fromiter(
                    (fi for _, fi in launched.dp_out_indices),
                    dtype=np.intp,
                    count=ctx.num_sample,
                )
                pred_np = self.out_io_cpu_tokens[p][flat_idxs, 0].numpy()
                lp_np = self.out_io_cpu_logprobs[p][flat_idxs, 0].numpy()
            else:
                pred_np = self.out_io_cpu_tokens[p][: ctx.num_sample, 0].numpy()
                lp_np = self.out_io_cpu_logprobs[p][: ctx.num_sample, 0].numpy()
            tok_resolved = (
                self.dspark_drafter.resolve_host_tokens(ctx.tok_np, ctx.slot_np, ctx.q_start_np)
                if self.dspark_drafter is not None
                else ctx.tok_np
            )
            verified = verify_batch(
                predictions=pred_np,
                logprob_bits=lp_np,
                token_ids=tok_resolved,
                sample_rows=ctx.sample_rows_np,
                query_start_loc=ctx.q_start_np,
                req_slot_ids=ctx.slot_np,
            )
            self._record_obs(launched.obs_key, exec_us, verified=verified)
            drafts: dict[int, list[int]] = {}
            if self.dspark_drafter is not None:
                drafts = self.dspark_drafter.draft(
                    verified,
                    main_x_out=ctx.main_x_out,
                    positions_np=ctx.pos_np,
                    req_slot_ids_np=ctx.slot_np,
                    query_start_loc_np=ctx.q_start_np,
                    page_table_np=ctx.pt_np,
                )
            results = seq_results(verified, drafts) if self.is_result_rank else []
            return results, exec_us
        self._record_obs(launched.obs_key, exec_us)
        if not self.is_result_rank or launched.num_out == 0:
            return [], exec_us

        toks = self.out_io_cpu_tokens[p][: launched.num_out].tolist()
        lps = self.out_io_cpu_logprobs[p][: launched.num_out].tolist()
        results: list[SeqResult] = []
        if launched.dp_out_indices is not None:
            for slot_id, flat_idx in launched.dp_out_indices:
                results.append(
                    SeqResult(
                        req_slot=slot_id,
                        accepted_token=int(toks[flat_idx][0]),
                        accepted_logprob_bits=int(lps[flat_idx][0]) & 0xFFFF_FFFF,
                        runner_up_token=int(toks[flat_idx][1]),
                        runner_up_logprob_bits=int(lps[flat_idx][1]) & 0xFFFF_FFFF,
                    )
                )
        else:
            for i, slot_id in enumerate(launched.sample_slots_out):
                results.append(
                    SeqResult(
                        req_slot=slot_id,
                        accepted_token=int(toks[i][0]),
                        accepted_logprob_bits=int(lps[i][0]) & 0xFFFF_FFFF,
                        runner_up_token=int(toks[i][1]),
                        runner_up_logprob_bits=int(lps[i][1]) & 0xFFFF_FFFF,
                    )
                )
        return results, exec_us

    def _sync_kv_pages_across_dp(self, phys_pages: list[int]) -> None:
        """Replicate `phys_pages` across `dp_group` via bit-exact `int32` HCCL `SUM`."""
        if (
            not phys_pages
            or self._dp_page_valid_mask is None
            or self._dp_kv_sync_i32 is None
            or self.dp_group is None
        ):
            return
        sync_u8 = self._dp_kv_sync_i32.view(torch.uint8)
        all_dp_mask = (1 << self.dp_size) - 1
        drained_for_sync = False
        for phys_p in phys_pages:
            mask = int(self._dp_page_valid_mask[phys_p])
            if mask == 0 or mask == all_dp_mask:
                continue
            if not drained_for_sync:
                self._drain_in_flight_npugraph()
                drained_for_sync = True
            owner_dp = 0
            for d in range(self.dp_size):
                if (mask >> d) & 1:
                    owner_dp = d
                    break
            if self.dp_rank == owner_dp:
                off = 0
                for fv in self._dp_kv_flat_views:
                    bpb = int(fv.shape[1])
                    sync_u8[off : off + bpb].copy_(fv[phys_p])
                    off += bpb
                if off < int(sync_u8.shape[0]):
                    sync_u8[off:].zero_()
            else:
                self._dp_kv_sync_i32.zero_()
            dist.all_reduce(self._dp_kv_sync_i32, op=dist.ReduceOp.SUM, group=self.dp_group)
            if self.dp_rank != owner_dp:
                off = 0
                for fv in self._dp_kv_flat_views:
                    bpb = int(fv.shape[1])
                    fv[phys_p].copy_(sync_u8[off : off + bpb])
                    off += bpb
            self._dp_page_valid_mask[phys_p] = all_dp_mask

    def _track_dp2_kv_pages(
        self,
        seq_slots_np: np.ndarray,
        q_start_np: np.ndarray,
        pos_np: np.ndarray,
        pt_np: np.ndarray,
        num_seqs: int,
    ) -> None:
        """Sync any cross-DP prefix-cache hit pages before launch & update writer ownership."""
        mask_arr = self._dp_page_valid_mask
        if mask_arr is None:
            return
        need_sync: list[int] = []
        seen_sync: set[int] = set()
        for gi in range(num_seqs):
            sb = int(q_start_np[gi])
            se = int(q_start_np[gi + 1])
            if se <= sb:
                continue
            slot = int(seq_slots_np[gi])
            reader_bit = 1 << (slot % self.dp_size)
            seq_p_min = int(pos_np[sb])
            prior_blocks = min(self.bt_width, (seq_p_min + 127) // 128)
            for b in range(prior_blocks):
                phys_p = int(pt_np[slot, b]) + 1
                if 0 < phys_p < self.total_128_blocks:
                    m = int(mask_arr[phys_p])
                    if m != 0 and (m & reader_bit) == 0 and phys_p not in seen_sync:
                        seen_sync.add(phys_p)
                        need_sync.append(phys_p)
        if need_sync:
            self._sync_kv_pages_across_dp(need_sync)
        for gi in range(num_seqs):
            sb = int(q_start_np[gi])
            se = int(q_start_np[gi + 1])
            if se <= sb:
                continue
            slot = int(seq_slots_np[gi])
            writer_bit = 1 << (slot % self.dp_size)
            b_lo = max(0, int(pos_np[sb]) // 128)
            b_hi = min(self.bt_width - 1, int(pos_np[se - 1]) // 128)
            for b in range(b_lo, b_hi + 1):
                phys_p = int(pt_np[slot, b]) + 1
                if 0 < phys_p < self.total_128_blocks:
                    mask_arr[phys_p] = writer_bit

    def recapture_graphs(self) -> list[str]:
        """Drop and recapture Ascend NPUGraphs in place without reloading model weights."""
        if not self.ascend_cfg.enable_npugraph:
            return []
        torch.npu.synchronize(self.device)
        if dist.is_initialized():
            dist.barrier()
        self.decode_graphs.clear()
        self.decode_graphs_by_tier.clear()
        self.verify_graphs_by_tier.clear()
        self.verify_graphs_high_batch.clear()
        self.prefill_graphs_by_spec.clear()
        self.mixed_graphs_by_spec.clear()
        if self.dspark_drafter is not None:
            self.dspark_drafter.draft_graphs.clear()
            self.dspark_drafter.draft_graphs_high_batch.clear()
        gc.collect()
        torch.npu.empty_cache()
        self._capture_decode_graphs()
        if dist.is_initialized():
            dist.barrier()
        stages: list[str] = []
        if self.decode_graphs or self.decode_graphs_by_tier:
            stages.append("decode")
        if self.verify_graphs_by_tier:
            stages.append("verify")
        if self.dspark_drafter is not None and self.dspark_drafter.draft_graphs:
            stages.append("dspark")
        return stages

    def close(self, *, abort: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        self._flush_obs()
        if self.flash_offload is not None:
            self.flash_offload.close()
        if self.dram_kv_tier is not None:
            self.dram_kv_tier.close()
        self.comm.close(abort=abort)
        self.decode_graphs.clear()
