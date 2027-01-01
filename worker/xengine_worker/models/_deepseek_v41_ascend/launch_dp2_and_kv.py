# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""DP=2 step launch, KV transfer, and flash offload staging for DeepSeekV41AscendStepRunner."""

from __future__ import annotations

import numpy as np
import torch
from xengine_worker.kv_dram_tier import (
    KV_TRANSFER_DIR_D2H,
    KV_TRANSFER_DIR_H2D,
)
from xengine_worker.models._deepseek_v41_common import can_use_ragged_verify_graph
from xengine_worker.models._deepseek_v41_ascend_weights import (
    _AscendLaunchedStep as _AscendLaunchedStep,
    _AscendSpecVerifyContext as _AscendSpecVerifyContext,
)
from xengine_worker.shm_bridge import (
    STEP_FLAG_DECODE_ONLY,
    STEP_FLAG_DEVICE_TOKENS,
    STEP_FLAG_LOGIT_MASK,
    STEP_FLAG_PENALTY,
    STEP_FLAG_SAMPLING,
    SeqResult,
    StepHeader,
    StepPlanView,
)

from xengine_worker.models._deepseek_v41_ascend.graphs_and_warmup import _DeepSeekV41GraphsWarmupMixin

class _DeepSeekV41LaunchDp2Mixin(_DeepSeekV41GraphsWarmupMixin):
    def _launch_dp2(
        self, plan: StepPlanView, header: StepHeader, parity: int
    ) -> _AscendLaunchedStep:
        """DP=2 x TP=8 Attention + EP=16 MoE step launch (static slot % 2 ownership)."""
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
        need_stochastic = use_sampling or use_penalty or use_logit_mask

        tok_np = plan.token_ids(total_tokens)
        pos_np = plan.positions(total_tokens)
        slot_np = plan.req_slot_ids(total_tokens)
        q_start_np = plan.query_start_loc(num_seqs + 1)
        sample_rows_np = plan.sample_row_indices(num_sample)
        sample_slots_np = slot_np[sample_rows_np] if num_sample > 0 else np.empty(0, dtype=np.int32)
        seq_slots_np = slot_np[q_start_np[:num_seqs]]
        max_slot_end = min(self.max_seqs, int(slot_np.max()) + 1)
        pt_np = plan.global_kv_page_table(max_slot_end)[:, : self.bt_width]
        q_lens = np.diff(q_start_np)
        p_max_all = pos_np[q_start_np[1:] - 1].astype(np.int64)
        max_seq_len_bound = int(p_max_all.max()) + 1 if num_seqs > 0 else 128

        if self._dp_page_valid_mask is not None and num_seqs > 0:
            self._track_dp2_kv_pages(seq_slots_np, q_start_np, pos_np, pt_np, num_seqs)

        # Partition sequences by slot_id % dp_size == dp_rank (deterministic across all 16 ranks)
        dp_seqs_by_rank = [
            [i for i in range(num_seqs) if (int(seq_slots_np[i]) % self.dp_size) == d]
            for d in range(self.dp_size)
        ]
        dp_rows = max((sum(int(q_lens[i]) for i in seqs) for seqs in dp_seqs_by_rank), default=1)
        dp_rows = max(dp_rows, 1)
        if dp_rows > self._local_max_r:
            raise RuntimeError(
                f"_launch_dp2 received dp_rows={dp_rows} exceeding per-DP workspace capacity "
                f"_local_max_r={self._local_max_r} (max_step_tokens={self.max_step_tokens}, dp_size={self.dp_size})"
            )
        dp_seqs = max((len(seqs) for seqs in dp_seqs_by_rank), default=1)
        dp_seqs = max(dp_seqs, 1)

        local_seq_idxs = dp_seqs_by_rank[self.dp_rank]
        local_num_seqs = len(local_seq_idxs)

        if local_num_seqs > 0:
            loc_seq_slots = seq_slots_np[local_seq_idxs]
            loc_mla_pt = (pt_np[loc_seq_slots, :] + 1).astype(np.int32)
            loc_q_lens = q_lens[local_seq_idxs]
            loc_p_min = np.array(
                [int(pos_np[q_start_np[i]]) for i in local_seq_idxs], dtype=np.int64
            )
            loc_p_max = np.array(
                [int(pos_np[q_start_np[i + 1] - 1]) for i in local_seq_idxs], dtype=np.int64
            )
            loc_swa_pt = (
                self.swa_pool.map_active_windows(loc_mla_pt, loc_p_min, loc_p_max)
                if self.swa_pool is not None
                else loc_mla_pt
            )

            tok_parts: list[np.ndarray] = []
            pos_parts: list[np.ndarray] = []
            slot_parts: list[np.ndarray] = []
            global_to_local_row: dict[int, int] = {}
            cur_r = 0
            for gi in local_seq_idxs:
                sb = int(q_start_np[gi])
                se = int(q_start_np[gi + 1])
                tok_parts.append(tok_np[sb:se])
                pos_parts.append(pos_np[sb:se])
                slot_parts.append(slot_np[sb:se])
                for gr in range(sb, se):
                    global_to_local_row[gr] = cur_r
                    cur_r += 1
            loc_tok = np.concatenate(tok_parts)
            loc_pos = np.concatenate(pos_parts)
            loc_slot = np.concatenate(slot_parts)
            local_rows = len(loc_tok)
            loc_q_start = np.zeros(local_num_seqs + 1, dtype=np.int64)
            np.cumsum(loc_q_lens, out=loc_q_start[1:])
            loc_row_seq_ids = np.repeat(np.arange(local_num_seqs, dtype=np.int64), loc_q_lens)
            loc_row_rel_pos = np.arange(local_rows, dtype=np.int64) - np.repeat(
                loc_q_start[:local_num_seqs], loc_q_lens
            )
            loc_row_comp_slots = (loc_slot.astype(np.int64) + 1).clip(0, self.max_seqs)
            loc_c_hi = np.clip(loc_pos.astype(np.int64) // 128, 0, self.bt_width - 1)
            loc_phys_wp = loc_swa_pt[loc_row_seq_ids, loc_c_hi].astype(np.int64)
            loc_swa_write = np.where(
                loc_phys_wp > 0, (loc_phys_wp * 128) + (loc_pos.astype(np.int64) % 128), 0
            )
            loc_mla_write = loc_mla_pt[loc_row_seq_ids, loc_c_hi].astype(np.int64)
            loc_sample_rows_list = [
                global_to_local_row[int(gr)]
                for gr in sample_rows_np
                if int(gr) in global_to_local_row
            ]
            loc_sample_slots_list = [
                int(sample_slots_np[idx])
                for idx, gr in enumerate(sample_rows_np)
                if int(gr) in global_to_local_row
            ]
            loc_sample_plan_idxs = [
                idx for idx, gr in enumerate(sample_rows_np) if int(gr) in global_to_local_row
            ]
        else:
            loc_seq_slots = np.empty(0, dtype=np.int32)
            local_rows = 0
            loc_sample_rows_list = []
            loc_sample_slots_list = []
            loc_sample_plan_idxs = []

        local_num_sample = len(loc_sample_rows_list)
        dp_sample_rows = max(
            (
                sum(1 for s in sample_slots_np if (int(s) % self.dp_size) == d)
                for d in range(self.dp_size)
            ),
            default=1,
        )
        dp_sample_rows = max(dp_sample_rows, 1)

        self.start_events[parity].record()
        flash_completed_dp = (
            self._stage_flash_offload_step(
                active_mla_pt=loc_mla_pt,
                mla_write_pages=loc_mla_write,
                pos_np=loc_pos,
                q_start_np=loc_q_start,
                num_seqs=local_num_seqs,
            )
            if self.flash_offload is not None and local_num_seqs > 0
            else []
        )

        if local_num_seqs > 0:
            h2d_slots = self._h2d_slots_cpu[parity][:local_num_seqs]
            h2d_slots.copy_(torch.from_numpy(loc_seq_slots.astype(np.int64, copy=False)))
            self.slots_npu[:local_num_seqs].copy_(h2d_slots, non_blocking=True)
            if use_dev_tok:
                s_idx = self.slots_npu[:local_num_seqs]
                torch.index_select(
                    self.slot_last_tok_npu, 0, s_idx, out=self.token_ids_npu[:local_num_seqs]
                )
                torch.index_select(
                    self.slot_lb_npu, 0, s_idx, out=self.lookback_npu[:local_num_seqs]
                )
            else:
                h2d_tok = self._h2d_tok_cpu[parity][:local_rows]
                h2d_tok.copy_(torch.from_numpy(loc_tok.astype(np.int32, copy=False)))
                self.token_ids_npu[:local_rows].copy_(h2d_tok, non_blocking=True)
            h2d_pos = self._h2d_pos_cpu[parity][:local_rows]
            h2d_pos.copy_(torch.from_numpy(loc_pos.astype(np.int32, copy=False)))
            self.positions_npu[:local_rows].copy_(h2d_pos, non_blocking=True)
            h2d_rs = self._h2d_row_seq_cpu[parity][:local_rows]
            h2d_rs.copy_(torch.from_numpy(loc_row_seq_ids))
            self.row_seq_ids_npu[:local_rows].copy_(h2d_rs, non_blocking=True)
            h2d_rr = self._h2d_row_rel_cpu[parity][:local_rows]
            h2d_rr.copy_(torch.from_numpy(loc_row_rel_pos))
            self.row_rel_pos_npu[:local_rows].copy_(h2d_rr, non_blocking=True)
            h2d_rc = self._h2d_row_comp_cpu[parity][:local_rows]
            h2d_rc.copy_(torch.from_numpy(loc_row_comp_slots))
            self.row_comp_slots_npu[:local_rows].copy_(h2d_rc, non_blocking=True)
            if (
                is_spec_step
                and local_rows > 0
                and self.dspark_drafter is not None
                and not self._has_cpu_engram
            ):
                self.dspark_drafter.resolve_device_tokens(
                    self.token_ids_npu[:local_rows],
                    self.row_comp_slots_npu[:local_rows],
                    self.row_rel_pos_npu[:local_rows],
                )
            h2d_sw = self._h2d_swa_write_cpu[parity][:local_rows]
            h2d_sw.copy_(torch.from_numpy(loc_swa_write))
            self.swa_write_slots_npu[:local_rows].copy_(h2d_sw, non_blocking=True)
            h2d_mw = self._h2d_mla_write_cpu[parity][:local_rows]
            h2d_mw.copy_(torch.from_numpy(loc_mla_write))
            self.mla_write_pages_npu[:local_rows].copy_(h2d_mw, non_blocking=True)
            h2d_sbt = self._h2d_swa_bt_cpu[parity][:local_num_seqs]
            h2d_sbt.copy_(torch.from_numpy(loc_swa_pt.astype(np.int32, copy=False)))
            self.swa_bt_npu[:local_num_seqs].copy_(h2d_sbt, non_blocking=True)
            h2d_mbt = self._h2d_mla_bt_cpu[parity][:local_num_seqs]
            h2d_mbt.copy_(torch.from_numpy(loc_mla_pt))
            self.mla_bt_npu[:local_num_seqs].copy_(h2d_mbt, non_blocking=True)

            if self.has_engram and not use_dev_tok:
                lb_all = plan.engram_prev_window(num_seqs).astype(np.int32, copy=False)
                loc_lb = lb_all[local_seq_idxs].copy()
                h2d_lb = self._h2d_lb_cpu[parity][:local_num_seqs]
                h2d_lb.copy_(torch.from_numpy(loc_lb))
                self.lookback_npu[:local_num_seqs].copy_(h2d_lb, non_blocking=True)
                for si, gi in enumerate(local_seq_idxs):
                    sl = int(seq_slots_np[gi])
                    sb = int(q_start_np[gi])
                    se = int(q_start_np[gi + 1])
                    seq_hist = np.concatenate([loc_lb[si], tok_np[sb:se].astype(np.int32)])
                    self._slot_lb_cpu[sl] = seq_hist[-3:]

        verify_width = self.num_spec_tokens + 1
        max_vb = self._captured_verify_buckets[-1] if self._captured_verify_buckets else 0
        can_stochastic_verify = (
            not use_sampling
            or (
                not use_penalty
                and not use_logit_mask
                and dp_rows <= int(self._temp_cpu[parity].shape[0])
            )
        )
        use_verify_graph = (
            is_spec_step
            and not use_penalty
            and not use_logit_mask
            and can_stochastic_verify
            and num_seqs > 0
            and dp_seqs <= max_vb
            and not self._has_cpu_engram
            and bool(self.verify_graphs_by_tier)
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
        use_decode_graph = (
            is_decode_only
            and total_tokens == num_seqs
            and not self._has_cpu_engram
            and bool(self.decode_graphs_by_tier)
        )
        graph: torch.npu.NPUGraph | None = None
        is_verify_graph = False
        is_prefill_graph = False
        is_mixed_graph = False
        mixed_v_bucket = 0
        mixed_p_bucket = 0
        mixed_p_width = 0
        mixed_out_stride = 0
        mixed_v_by_dp: list[list[int]] = []
        mixed_p_by_dp: list[list[int]] = []
        is_ragged_verify_local = False
        ragged_pad_idx_t: torch.Tensor | None = None
        bucket = dp_rows
        graph_seqs = dp_seqs
        obs_key = ""
        if use_verify_graph:
            cand_vb = next((b for b in self._captured_verify_buckets if b >= dp_seqs), None)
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
                        graph_seqs = cand_vb
                        bucket = cand_vb * verify_width
                        graph = self.verify_graphs_high_batch[(tier, cand_vb)]
                        is_verify_graph = True
                        is_ragged_verify_local = local_num_seqs > 0 and not bool(
                            np.all(loc_q_lens == verify_width)
                        )
                        obs_key = f"graph:verify:t{tier}:b{cand_vb}:w{verify_width}"
                        break
                    if max_seq_len_bound <= tier and (tier, cand_vb) in self.verify_graphs_by_tier:
                        graph_seqs = cand_vb
                        bucket = cand_vb * verify_width
                        graph = self.verify_graphs_by_tier[(tier, cand_vb)]
                        is_verify_graph = True
                        is_ragged_verify_local = local_num_seqs > 0 and not bool(
                            np.all(loc_q_lens == verify_width)
                        )
                        obs_key = f"graph:verify:t{tier}:b{cand_vb}"
                        break
        elif use_decode_graph:
            cand_b = next((b for b in self._captured_buckets if b >= dp_rows), None)
            if cand_b is not None:
                for tier in self.decode_graph_tiers:
                    if max_seq_len_bound <= tier and (tier, cand_b) in self.decode_graphs_by_tier:
                        graph_seqs = cand_b
                        bucket = cand_b
                        graph = self.decode_graphs_by_tier[(tier, cand_b)]
                        obs_key = f"graph:decode:t{tier}:b{cand_b}"
                        break
        elif (
            is_spec_step
            and not need_stochastic
            and not is_decode_only
            and not self._has_cpu_engram
            and num_seqs > 1
            and bool(self._captured_mixed_specs)
        ):
            sample_set = set(int(r) for r in sample_rows_np)
            v_by_dp: list[list[int]] = [[] for _ in range(self.dp_size)]
            p_by_dp: list[list[int]] = [[] for _ in range(self.dp_size)]
            max_p_len = 0
            valid_mixed = True
            for d_i, seqs_d in enumerate(dp_seqs_by_rank):
                for gi in seqs_d:
                    ql = int(q_lens[gi])
                    sb = int(q_start_np[gi])
                    se = int(q_start_np[gi + 1])
                    is_v = (
                        ql <= verify_width
                        and int(pos_np[sb]) > 0
                        and all(r in sample_set for r in range(sb, se))
                    )
                    if is_v:
                        v_by_dp[d_i].append(gi)
                    else:
                        if ql > 0 and (se - 1) in sample_set:
                            # Prefill sequence completing its prompt in this step
                            p_by_dp[d_i].append(gi)
                            if ql > max_p_len:
                                max_p_len = ql
                        elif ql > 0 and all(r not in sample_set for r in range(sb, se)):
                            # Partial prefill chunk (no sample row)
                            p_by_dp[d_i].append(gi)
                            if ql > max_p_len:
                                max_p_len = ql
                        else:
                            valid_mixed = False
                            break
                if not valid_mixed:
                    break
            max_v = max((len(v) for v in v_by_dp), default=0)
            max_p = max((len(p) for p in p_by_dp), default=0)
            if valid_mixed and max_v > 0 and max_p > 0:
                for mtier, vb, pb, pw in self._captured_mixed_specs:
                    if (
                        max_seq_len_bound <= mtier
                        and max_v <= vb
                        and max_p <= pb
                        and max_p_len <= pw
                    ):
                        graph = self.mixed_graphs_by_spec[(mtier, vb, pb, pw)]
                        is_mixed_graph = True
                        mixed_v_bucket = vb
                        mixed_p_bucket = pb
                        mixed_p_width = pw
                        mixed_v_by_dp = v_by_dp
                        mixed_p_by_dp = p_by_dp
                        graph_seqs = vb + pb
                        bucket = vb * verify_width + pb * pw
                        mixed_out_stride = vb * verify_width + pb
                        obs_key = f"graph:mixed:t{mtier}:v{vb}:p{pb}:w{pw}"
                        break
        if (
            graph is None
            and not need_stochastic
            and not is_decode_only
            and not self._has_cpu_engram
            and num_seqs > 0
            and bool(self._captured_prefill_specs)
        ):
            # Sample-only prefill graphs emit 1 row per sequence (each sequence's last row).
            # Fail closed to eager if any sequence requests non-last or multiple sample rows.
            last_rows_set = {int(q_start_np[gi + 1]) - 1 for gi in range(num_seqs)}
            can_prefill_sample_only = all(int(r) in last_rows_set for r in sample_rows_np)
            if can_prefill_sample_only:
                max_qlen = int(q_lens.max())
                max_pf_samp = int(self._mixed_p_sample_npu.shape[0])
                for ptier, pb, pw in self._captured_prefill_specs:
                    if (
                        max_seq_len_bound <= ptier
                        and dp_seqs <= pb
                        and pb <= max_pf_samp
                        and max_qlen <= pw
                    ):
                        graph_seqs = pb
                        bucket = pb * pw
                        verify_width = pw
                        graph = self.prefill_graphs_by_spec[(ptier, pb, pw)]
                        is_prefill_graph = True
                        is_ragged_verify_local = local_num_seqs > 0 and not bool(
                            np.all(loc_q_lens == pw)
                        )
                        obs_key = f"graph:prefill:t{ptier}:b{pb}:w{pw}"
                        break
        if not obs_key:
            if is_decode_only:
                mode_tag = "decode"
            elif is_spec_step:
                if use_verify_graph:
                    mode_tag = "verify"
                elif num_seqs > 1 and bool(np.any(q_lens <= verify_width)):
                    mode_tag = "mixed"
                else:
                    mode_tag = "prefill"
            else:
                mode_tag = "prefill"
            obs_key = f"eager:{mode_tag}"

        pad_rows = bucket if graph is not None else dp_rows
        pad_seqs = graph_seqs if graph is not None else dp_seqs
        if is_mixed_graph:
            v_rows_m = mixed_v_bucket * verify_width
            loc_v = mixed_v_by_dp[self.dp_rank]
            loc_p = mixed_p_by_dp[self.dp_rank]
            gi_to_loc_si = {gi: li for li, gi in enumerate(local_seq_idxs)}
            gi_to_new_si: dict[int, int] = {}
            gi_to_row_base: dict[int, int] = {}
            for vi, gi in enumerate(loc_v):
                gi_to_new_si[gi] = vi
                gi_to_row_base[gi] = vi * verify_width
            for pi, gi in enumerate(loc_p):
                gi_to_new_si[gi] = mixed_v_bucket + pi
                gi_to_row_base[gi] = v_rows_m + pi * mixed_p_width
            if local_rows > 0:
                pad_map_np = np.empty(local_rows, dtype=np.int64)
                new_rs_np = np.empty(local_rows, dtype=np.int64)
                cur_lr = 0
                for gi in local_seq_idxs:
                    ql = int(q_lens[gi])
                    rbase = gi_to_row_base[gi]
                    nsi = gi_to_new_si[gi]
                    pad_map_np[cur_lr : cur_lr + ql] = rbase + np.arange(ql, dtype=np.int64)
                    new_rs_np[cur_lr : cur_lr + ql] = nsi
                    cur_lr += ql
                h2d_pm = self._h2d_sample_idx_cpu[parity][:local_rows]
                h2d_pm.copy_(torch.from_numpy(pad_map_np))
                ragged_pad_idx_t = self._sample_idx_npu[:local_rows]
                ragged_pad_idx_t.copy_(h2d_pm, non_blocking=True)
                h2d_nrs = self._h2d_row_seq_cpu[parity][:local_rows]
                h2d_nrs.copy_(torch.from_numpy(new_rs_np))
                p_tok = self.token_ids_npu[:local_rows].clone()
                p_pos = self.positions_npu[:local_rows].clone()
                p_rr = self.row_rel_pos_npu[:local_rows].clone()
                p_rc = self.row_comp_slots_npu[:local_rows].clone()
                p_sw = self.swa_write_slots_npu[:local_rows].clone()
                p_mw = self.mla_write_pages_npu[:local_rows].clone()
                self.token_ids_npu[:pad_rows].zero_()
                self.positions_npu[:pad_rows].zero_()
                self.row_seq_ids_npu[:pad_rows].zero_()
                self.row_rel_pos_npu[:pad_rows].zero_()
                self.row_comp_slots_npu[:pad_rows].zero_()
                self.swa_write_slots_npu[:pad_rows].zero_()
                self.mla_write_pages_npu[:pad_rows].zero_()
                self.token_ids_npu.index_copy_(0, ragged_pad_idx_t, p_tok)
                self.positions_npu.index_copy_(0, ragged_pad_idx_t, p_pos)
                self.row_seq_ids_npu.index_copy_(
                    0, ragged_pad_idx_t, h2d_nrs.to(self.device, non_blocking=True)
                )
                self.row_rel_pos_npu.index_copy_(0, ragged_pad_idx_t, p_rr)
                self.row_comp_slots_npu.index_copy_(0, ragged_pad_idx_t, p_rc)
                self.swa_write_slots_npu.index_copy_(0, ragged_pad_idx_t, p_sw)
                self.mla_write_pages_npu.index_copy_(0, ragged_pad_idx_t, p_mw)
            else:
                self.token_ids_npu[:pad_rows].zero_()
                self.positions_npu[:pad_rows].zero_()
                self.row_seq_ids_npu[:pad_rows].zero_()
                self.row_rel_pos_npu[:pad_rows].zero_()
                self.row_comp_slots_npu[:pad_rows].zero_()
                self.swa_write_slots_npu[:pad_rows].zero_()
                self.mla_write_pages_npu[:pad_rows].zero_()
            # Remap block tables to `[0..vb-1]` (verify) and `[vb..vb+pb-1]` (prefill)
            if local_num_seqs > 0:
                old_swa = self.swa_bt_npu[:local_num_seqs].clone()
                old_mla = self.mla_bt_npu[:local_num_seqs].clone()
                self.swa_bt_npu[:pad_seqs].zero_()
                self.mla_bt_npu[:pad_seqs].zero_()
                for gi, nsi in gi_to_new_si.items():
                    osi = gi_to_loc_si[gi]
                    self.swa_bt_npu[nsi].copy_(old_swa[osi])
                    self.mla_bt_npu[nsi].copy_(old_mla[osi])
            else:
                self.swa_bt_npu[:pad_seqs].zero_()
                self.mla_bt_npu[:pad_seqs].zero_()
            p_samp_np = np.array(
                [
                    v_rows_m + pi * mixed_p_width + (int(q_lens[loc_p[pi]]) - 1)
                    if pi < len(loc_p)
                    else v_rows_m + pi * mixed_p_width
                    for pi in range(mixed_p_bucket)
                ],
                dtype=np.int64,
            )
            self._mixed_p_sample_cpu[parity][:mixed_p_bucket].copy_(torch.from_numpy(p_samp_np))
            self._mixed_p_sample_npu[:mixed_p_bucket].copy_(
                self._mixed_p_sample_cpu[parity][:mixed_p_bucket], non_blocking=True
            )
        elif (is_verify_graph or is_prefill_graph) and is_ragged_verify_local:
            pad_map_np = (loc_row_seq_ids * verify_width + loc_row_rel_pos).astype(np.int64)
            h2d_pm = self._h2d_sample_idx_cpu[parity][:local_rows]
            h2d_pm.copy_(torch.from_numpy(pad_map_np))
            ragged_pad_idx_t = self._sample_idx_npu[:local_rows]
            ragged_pad_idx_t.copy_(h2d_pm, non_blocking=True)
            p_tok = self.token_ids_npu[:local_rows].clone()
            p_pos = self.positions_npu[:local_rows].clone()
            p_rs = self.row_seq_ids_npu[:local_rows].clone()
            p_rr = self.row_rel_pos_npu[:local_rows].clone()
            p_rc = self.row_comp_slots_npu[:local_rows].clone()
            p_sw = self.swa_write_slots_npu[:local_rows].clone()
            p_mw = self.mla_write_pages_npu[:local_rows].clone()
            self.token_ids_npu[:pad_rows].zero_()
            self.positions_npu[:pad_rows].zero_()
            self.row_seq_ids_npu[:pad_rows].zero_()
            self.row_rel_pos_npu[:pad_rows].zero_()
            self.row_comp_slots_npu[:pad_rows].zero_()
            self.swa_write_slots_npu[:pad_rows].zero_()
            self.mla_write_pages_npu[:pad_rows].zero_()
            self.token_ids_npu.index_copy_(0, ragged_pad_idx_t, p_tok)
            self.positions_npu.index_copy_(0, ragged_pad_idx_t, p_pos)
            self.row_seq_ids_npu.index_copy_(0, ragged_pad_idx_t, p_rs)
            self.row_rel_pos_npu.index_copy_(0, ragged_pad_idx_t, p_rr)
            self.row_comp_slots_npu.index_copy_(0, ragged_pad_idx_t, p_rc)
            self.swa_write_slots_npu.index_copy_(0, ragged_pad_idx_t, p_sw)
            self.mla_write_pages_npu.index_copy_(0, ragged_pad_idx_t, p_mw)
        elif pad_rows > local_rows:
            self.token_ids_npu[local_rows:pad_rows].zero_()
            self.positions_npu[local_rows:pad_rows].zero_()
            self.row_seq_ids_npu[local_rows:pad_rows].zero_()
            self.row_rel_pos_npu[local_rows:pad_rows].zero_()
            self.row_comp_slots_npu[local_rows:pad_rows].zero_()
            self.swa_write_slots_npu[local_rows:pad_rows].zero_()
            self.mla_write_pages_npu[local_rows:pad_rows].zero_()
        if not is_mixed_graph and pad_seqs > local_num_seqs:
            self.swa_bt_npu[local_num_seqs:pad_seqs].zero_()
            self.mla_bt_npu[local_num_seqs:pad_seqs].zero_()
            self.lookback_npu[local_num_seqs:pad_seqs].fill_(-1)

        if is_prefill_graph:
            p_samp_np = np.array(
                [
                    li * verify_width + (int(loc_q_lens[li]) - 1)
                    if li < local_num_seqs
                    else li * verify_width
                    for li in range(graph_seqs)
                ],
                dtype=np.int64,
            )
            self._mixed_p_sample_cpu[parity][:graph_seqs].copy_(torch.from_numpy(p_samp_np))
            self._mixed_p_sample_npu[:graph_seqs].copy_(
                self._mixed_p_sample_cpu[parity][:graph_seqs], non_blocking=True
            )

        if is_mixed_graph:
            self._stage_mega_active_mask(
                pad_rows=pad_rows,
                parity=parity,
                active_rows=0 if local_rows == 0 else None,
                active_indices=pad_map_np if local_rows > 0 else None,
            )
        elif (is_verify_graph or is_prefill_graph) and is_ragged_verify_local:
            self._stage_mega_active_mask(
                pad_rows=pad_rows, parity=parity, active_indices=pad_map_np
            )
        else:
            self._stage_mega_active_mask(pad_rows=pad_rows, parity=parity, active_rows=local_rows)

        if graph is not None:
            if self.flash_offload is not None:
                self.flash_offload.wait_h2d_on_compute_stream()
            graph.replay()
            self._npugraph_in_flight = True
            graph_out_stride = (
                mixed_out_stride if is_mixed_graph else (graph_seqs if is_prefill_graph else bucket)
            )
            if is_verify_graph and use_sampling:
                self._drain_in_flight_npugraph()
                self._sample_dp2_stochastic_verify_post_logits(
                    plan=plan,
                    logits=self.logits_buf,
                    dp_stride=graph_out_stride,
                    parity=parity,
                    num_seqs=num_seqs,
                    local_seq_idxs=local_seq_idxs,
                    q_lens=q_lens,
                    local_rows=local_rows,
                    ragged_pad_idx_t=ragged_pad_idx_t if is_ragged_verify_local else None,
                )
            elif (
                need_stochastic
                and not is_verify_graph
                and not is_prefill_graph
                and not is_mixed_graph
            ):
                self._drain_in_flight_npugraph()
                self._sample_dp2_stochastic_post_logits(
                    plan=plan,
                    logits=self.logits_buf,
                    num_sample=num_sample,
                    local_num_sample=local_num_sample,
                    dp_stride=graph_out_stride,
                    parity=parity,
                    loc_sample_plan_idxs=loc_sample_plan_idxs,
                    loc_sample_slots_list=loc_sample_slots_list,
                    use_penalty=use_penalty,
                    use_logit_mask=use_logit_mask,
                )
            elif parity != 0:
                if (
                    local_num_sample > 0
                    and not is_spec_step
                    and not is_verify_graph
                    and not is_prefill_graph
                    and not is_mixed_graph
                ):
                    self.dp_out_tokens_local[parity][:local_num_sample].copy_(
                        self.dp_out_tokens_local[0][:local_num_sample]
                    )
                self.out_tokens_npu[parity][: self.dp_size * graph_out_stride].copy_(
                    self.out_tokens_npu[0][: self.dp_size * graph_out_stride]
                )
                self.out_logprobs_npu[parity][: self.dp_size * graph_out_stride].copy_(
                    self.out_logprobs_npu[0][: self.dp_size * graph_out_stride]
                )
            dp_stride = graph_out_stride
        else:
            self._drain_in_flight_npugraph()
            uniform_w = (
                int(q_lens[0])
                if (
                    is_spec_step
                    and num_seqs > 0
                    and 1 <= int(q_lens[0]) <= 16
                    and bool(np.all(q_lens == q_lens[0]))
                    and len({len(s) for s in dp_seqs_by_rank}) == 1
                )
                else (1 if (is_decode_only and total_tokens == num_seqs) else 0)
            )
            qsl_local: np.ndarray | None = None
            pos_local: np.ndarray | None = None
            if uniform_w == 0:
                qsl_local = np.full(dp_seqs + 1, local_rows, dtype=np.int64)
                if local_num_seqs > 0:
                    qsl_local[: local_num_seqs + 1] = loc_q_start
                else:
                    qsl_local[0] = 0
                pos_local = loc_pos if local_num_seqs > 0 else np.zeros(0, dtype=np.int32)
            final_h = self._forward_backbone(
                rows=dp_rows,
                num_seqs=dp_seqs,
                max_seq_len_bound=max_seq_len_bound,
                uniform_width=uniform_w,
                qsl_np=qsl_local,
                pos_np=pos_local,
                allow_flash_on_demand=(self.flash_offload is not None),
            )
            s_rows_pad = np.zeros(dp_sample_rows, dtype=np.int64)
            if local_num_sample > 0:
                s_rows_pad[:local_num_sample] = loc_sample_rows_list
            h2d_sidx = self._h2d_sample_idx_cpu[parity][:dp_sample_rows]
            h2d_sidx.copy_(torch.from_numpy(s_rows_pad))
            sample_idx = self._sample_idx_npu[:dp_sample_rows]
            sample_idx.copy_(h2d_sidx, non_blocking=True)
            sample_h = final_h.index_select(0, sample_idx)
            logits = self._compute_lm_head(sample_h, out=self.logits_buf[:dp_sample_rows])
            if need_stochastic:
                if (
                    is_spec_step
                    and not use_penalty
                    and not use_logit_mask
                    and num_sample == total_tokens
                ):
                    self._sample_dp2_stochastic_verify_post_logits(
                        plan=plan,
                        logits=logits,
                        dp_stride=dp_sample_rows,
                        parity=parity,
                        num_seqs=num_seqs,
                        local_seq_idxs=local_seq_idxs,
                        q_lens=q_lens,
                        local_rows=local_rows,
                        ragged_pad_idx_t=None,
                    )
                else:
                    self._sample_dp2_stochastic_post_logits(
                        plan=plan,
                        logits=logits,
                        num_sample=num_sample,
                        local_num_sample=local_num_sample,
                        dp_stride=dp_sample_rows,
                        parity=parity,
                        loc_sample_plan_idxs=loc_sample_plan_idxs,
                        loc_sample_slots_list=loc_sample_slots_list,
                        use_penalty=use_penalty,
                        use_logit_mask=use_logit_mask,
                    )
            else:
                self.tp_comm.top2_argmax(
                    logits,
                    vocab_per_rank=self.vocab_per_rank,
                    out_tokens=self.dp_out_tokens_local[parity],
                    out_logprobs=self.dp_out_logprobs_local[parity],
                    out_packed=self.dp_out_packed_local[parity],
                )
                self._dp_allgather_top2(dp_sample_rows, parity)
            dp_stride = dp_sample_rows

        if self.flash_offload is not None:
            self._flash_has_prev_hits = local_num_seqs > 0 and max_seq_len_bound > self.index_topk
            if flash_completed_dp:
                self.flash_offload.rolling_writeback_completed_pages(flash_completed_dp)
        # Commit local sampled tokens & lookback into device-resident slot state
        if local_num_sample > 0 and not is_spec_step:
            h2d_ss = self._h2d_samp_slots_cpu[parity][:local_num_sample]
            h2d_ss.copy_(torch.from_numpy(np.asarray(loc_sample_slots_list, dtype=np.int64)))
            samp_slots_t = self._samp_slots_npu[:local_num_sample]
            samp_slots_t.copy_(h2d_ss, non_blocking=True)
            if is_verify_graph or is_prefill_graph:
                samp_pad_np = np.asarray(
                    [
                        int(loc_row_seq_ids[lr])
                        if is_prefill_graph
                        else int(loc_row_seq_ids[lr]) * verify_width + int(loc_row_rel_pos[lr])
                        for lr in loc_sample_rows_list
                    ],
                    dtype=np.int64,
                )
                h2d_sp = self._h2d_sample_idx_cpu[parity][:local_num_sample]
                h2d_sp.copy_(torch.from_numpy(samp_pad_np))
                sp_idx = self._sample_idx_npu[:local_num_sample]
                sp_idx.copy_(h2d_sp, non_blocking=True)
                samp_toks = self.dp_out_tokens_local[0].index_select(0, sp_idx)[:, 0]
            else:
                samp_toks = self.dp_out_tokens_local[parity][:local_num_sample, 0]
            self.slot_last_tok_npu.index_copy_(0, samp_slots_t, samp_toks)
        if local_num_seqs > 0 and not is_spec_step:
            if is_decode_only and total_tokens == num_seqs:
                s_idx = self.slots_npu[:local_num_seqs]
                self.next_lb_npu[:local_num_seqs, 0:2].copy_(
                    self.lookback_npu[:local_num_seqs, 1:3]
                )
                self.next_lb_npu[:local_num_seqs, 2].copy_(self.token_ids_npu[:local_num_seqs])
                self.slot_lb_npu.index_copy_(0, s_idx, self.next_lb_npu[:local_num_seqs])
            elif self.has_engram:
                h2d_slb = self._h2d_slot_lb_cpu[parity]
                h2d_slb.copy_(torch.from_numpy(self._slot_lb_cpu))
                self.slot_lb_npu.copy_(h2d_slb, non_blocking=True)

        dp_out_indices: list[tuple[int, int]] = []
        if is_mixed_graph:
            v_rows_m = mixed_v_bucket * verify_width
            v_pos_by_dp = [{gi: vi for vi, gi in enumerate(vs)} for vs in mixed_v_by_dp]
            p_pos_by_dp = [{gi: pi for pi, gi in enumerate(ps)} for ps in mixed_p_by_dp]
            row_to_gi = np.repeat(np.arange(num_seqs, dtype=np.intp), q_lens)
            for gr in sample_rows_np:
                gr_i = int(gr)
                gi = int(row_to_gi[gr_i])
                rel = gr_i - int(q_start_np[gi])
                si = int(slot_np[gr_i])
                d = si % self.dp_size
                if gi in v_pos_by_dp[d]:
                    dp_out_indices.append(
                        (si, d * dp_stride + v_pos_by_dp[d][gi] * verify_width + rel)
                    )
                else:
                    dp_out_indices.append((si, d * dp_stride + v_rows_m + p_pos_by_dp[d][gi]))
        elif is_prefill_graph:
            pos_by_dp = [{gi: li for li, gi in enumerate(seqs)} for seqs in dp_seqs_by_rank]
            row_to_gi = np.repeat(np.arange(num_seqs, dtype=np.intp), q_lens)
            for gr in sample_rows_np:
                gr_i = int(gr)
                gi = int(row_to_gi[gr_i])
                si = int(slot_np[gr_i])
                d = si % self.dp_size
                dp_out_indices.append((si, d * dp_stride + pos_by_dp[d][gi]))
        elif is_verify_graph:
            pos_by_dp = [{gi: li for li, gi in enumerate(seqs)} for seqs in dp_seqs_by_rank]
            row_to_gi = np.repeat(np.arange(num_seqs, dtype=np.intp), q_lens)
            for gr in sample_rows_np:
                gr_i = int(gr)
                gi = int(row_to_gi[gr_i])
                rel = gr_i - int(q_start_np[gi])
                si = int(slot_np[gr_i])
                d = si % self.dp_size
                dp_out_indices.append((si, d * dp_stride + pos_by_dp[d][gi] * verify_width + rel))
        else:
            counts_by_dp = [0] * self.dp_size
            for s in sample_slots_np:
                si = int(s)
                d = si % self.dp_size
                dp_out_indices.append((si, d * dp_stride + counts_by_dp[d]))
                counts_by_dp[d] += 1

        n_copy = self.dp_size * dp_stride
        if (self.is_result_rank or is_spec_step) and num_sample > 0:
            self.out_io_cpu_tokens[parity][:n_copy].copy_(
                self.out_tokens_npu[parity][:n_copy], non_blocking=True
            )
            self.out_io_cpu_logprobs[parity][:n_copy].copy_(
                self.out_logprobs_npu[parity][:n_copy], non_blocking=True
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
                main_x_out=None,
            )
            if is_spec_step and num_sample > 0
            else None
        )
        return _AscendLaunchedStep(
            parity=parity,
            num_out=n_copy if num_sample > 0 else 0,
            sample_slots_out=self._prev_sample_slots,
            dp_out_indices=dp_out_indices,
            spec_ctx=spec_ctx,
            obs_key=obs_key,
        )

    @torch.inference_mode()
    def execute_kv_transfer(
        self, plan: StepPlanView, header: StepHeader
    ) -> int | tuple[int, list[SeqResult]]:
        if self.dram_kv_tier is None:
            raise RuntimeError(
                "Received StepOpcode::KvTransfer but HostDramKvTier is disabled "
                "(set --dram-kv-blocks > 0)"
            )
        count = int(header.num_seqs)
        if count <= 0:
            return 1
        from xengine_worker.kv_dram_tier import (
            KV_TRANSFER_DIR_SLOT_D2H,
            KV_TRANSFER_DIR_SLOT_H2D,
            KV_TRANSFER_STATUS_NOT_SUPPORTED,
            KvTransferOpReceipt,
            aggregate_kv_transfer_receipts,
            is_exact_snapshot_tier_supported,
        )

        raw_hbm_ids = plan.token_ids(count)
        dram_ids = plan.positions(count)
        directions = plan.req_slot_ids(count)
        phys_ids = raw_hbm_ids.astype(np.int32).copy()
        want_receipts = int(header.num_sample_rows) != 0
        for i in range(count):
            direction = int(directions[i])
            if direction in (KV_TRANSFER_DIR_SLOT_D2H, KV_TRANSFER_DIR_SLOT_H2D):
                want_receipts = True
                continue
            rid = int(raw_hbm_ids[i])
            if not (0 <= rid < self.num_kv_pages):
                raise ValueError(
                    f"KvTransfer raw hbm_page_id={rid} out of bounds [0, {self.num_kv_pages})"
                )
            phys_ids[i] = rid + 1

        self.start_events[0].record()
        exact_supported = (
            is_exact_snapshot_tier_supported(
                self.dram_kv_tier,
                dram_skip_swa=False,
                has_decoupled_swa_pool=getattr(self, "swa_pool", None) is not None,
            )
            if want_receipts
            else True
        )
        if exact_supported and self._dp_page_valid_mask is not None:
            all_dp_mask = (1 << self.dp_size) - 1
            d2h_sync: list[int] = []
            seen: set[int] = set()
            for i in range(count):
                if int(directions[i]) == KV_TRANSFER_DIR_D2H:
                    p = int(phys_ids[i])
                    m = int(self._dp_page_valid_mask[p])
                    if m not in (0, all_dp_mask) and p not in seen:
                        seen.add(p)
                        d2h_sync.append(p)
            if d2h_sync:
                self._sync_kv_pages_across_dp(d2h_sync)

        receipts = None
        if want_receipts:
            if not exact_supported:
                receipts = [
                    KvTransferOpReceipt(
                        op_index=i,
                        status=KV_TRANSFER_STATUS_NOT_SUPPORTED,
                        direction=int(directions[i]),
                        dram_slot_id=int(dram_ids[i]),
                    )
                    for i in range(count)
                ]
            else:
                receipts = self.dram_kv_tier.execute_transfers_with_receipts(
                    phys_ids,
                    dram_ids,
                    directions,
                    count,
                    slot_snapshot_pool=getattr(self, "slot_snapshot_pool", None),
                    admission_ids=plan.admission_ids()[:count],
                )
        else:
            self.dram_kv_tier.execute_transfers(phys_ids, dram_ids, directions, count)

        if exact_supported and self._dp_page_valid_mask is not None:
            all_dp_mask = (1 << self.dp_size) - 1
            for i in range(count):
                if int(directions[i]) == KV_TRANSFER_DIR_H2D:
                    self._dp_page_valid_mask[int(phys_ids[i])] = all_dp_mask

        self.end_events[0].record()
        self.end_events[0].synchronize()
        exec_us = max(1, int(self.start_events[0].elapsed_time(self.end_events[0]) * 1000.0))
        self._record_obs("kv_transfer", exec_us)
        if receipts is not None:
            receipts = aggregate_kv_transfer_receipts(
                receipts,
                world_size=int(getattr(self, "world_size", 1)),
                group=getattr(self, "hccl_group", None),
                device=getattr(self, "device", None),
                reduce_status_max=getattr(self, "_kv_transfer_receipt_reducer", None),
            )
            out = [r.to_seq_result() for r in receipts] if self.is_result_rank else []
            return exec_us, out
        return exec_us

    def _stage_flash_offload_step(
        self,
        *,
        active_mla_pt: np.ndarray,
        mla_write_pages: np.ndarray,
        pos_np: np.ndarray,
        q_start_np: np.ndarray,
        num_seqs: int,
    ) -> list[int]:
        """Admit write pages & prefetch prioritized MLA read pages onto `_h2d_stream`."""
        if self.flash_offload is None or num_seqs <= 0 or mla_write_pages.size == 0:
            return []

        write_pages: list[int] = []
        seen_w: set[int] = set()
        completed_pages: list[int] = []
        seen_c: set[int] = set()
        for idx_r in range(mla_write_pages.size):
            lp = int(mla_write_pages[idx_r])
            if 1 <= lp <= self.num_kv_pages:
                if lp not in seen_w:
                    seen_w.add(lp)
                    write_pages.append(lp)
                if (int(pos_np[idx_r]) & 127) == 127 and lp not in seen_c:
                    seen_c.add(lp)
                    completed_pages.append(lp)

        reachable_set: set[int] = set()
        seq_max_b: list[int] = []
        for s_i in range(num_seqs):
            sb = int(q_start_np[s_i])
            se = int(q_start_np[s_i + 1])
            if se <= sb:
                seq_max_b.append(-1)
                continue
            max_b = min(self.bt_width - 1, max(0, int(pos_np[se - 1]) // 128))
            seq_max_b.append(max_b)
            for b in range(max_b + 1):
                lp = int(active_mla_pt[s_i, b])
                if 1 <= lp <= self.num_kv_pages:
                    reachable_set.add(lp)

        read_pages: list[int] = []
        seen_r: set[int] = set(seen_w)

        def _push_read(cand: int) -> None:
            if 1 <= cand <= self.num_kv_pages and cand not in seen_r:
                seen_r.add(cand)
                read_pages.append(cand)

        # Priority 1: Immediate local tail context (`max_b, max_b - 1`) + Attention Sink (`0`)
        for s_i in range(num_seqs):
            max_b = seq_max_b[s_i]
            if max_b < 0:
                continue
            for b in (max_b, max_b - 1, 0):
                if 0 <= b <= max_b:
                    _push_read(int(active_mla_pt[s_i, b]))

        # Priority 2: Previous step's Sparse Indexer pages ranked by descending attention score
        if self._flash_has_prev_hits and self._flash_page_hits_cpu is not None:
            hits_np = self._flash_page_hits_cpu.numpy()
            scores_1_to_n = hits_np[1 : self.num_kv_pages + 1]
            nz_idx = np.flatnonzero(scores_1_to_n > 0.0)
            if nz_idx.size > 0:
                ranked_lps = nz_idx[np.argsort(-scores_1_to_n[nz_idx], kind="stable")] + 1
                for raw_lp in ranked_lps:
                    lp = int(raw_lp)
                    if lp in reachable_set:
                        _push_read(lp)

        # Priority 3: Remaining recent-to-old historical blocks up to Hot Cache capacity
        budget = self.flash_offload.hot_hbm_pages
        if len(seen_r) < budget:
            for s_i in range(num_seqs):
                max_b = seq_max_b[s_i]
                for b in range(max_b - 2, 0, -1):
                    if len(seen_r) >= budget:
                        break
                    _push_read(int(active_mla_pt[s_i, b]))

        self.flash_offload.stage_step_residency(
            active_write_pages=write_pages,
            required_read_pages=read_pages,
        )
        return completed_pages
