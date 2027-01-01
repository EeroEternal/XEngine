# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Decode/prefill graph launch paths, state rollback, and step completion for Qwen4AscendStepRunner."""

from __future__ import annotations

import time
from typing import Any
import numpy as np
import torch
from xengine_worker.models._qwen4_common import (
    QWEN4_LONGCTX_PREFILL_TILE_M,
    build_qwen4_fused_spec_results,
    compute_qwen4_active_pages,
    compute_qwen4_d2h_pack_len,
    compute_qwen4_h2d_pack_layout,
    plan_qwen4_longctx_prefill_tiles,
)
from xengine_worker.models._qwen4_ascend_weights import _Qwen4AscendLaunchedStep as _Qwen4AscendLaunchedStep
from xengine_worker.shm_bridge import (
    SeqResult,
    StepPlanView,
)
from xengine_worker.spec_decode import (
    VerifiedSequence,
    seq_results,
    verify_batch,
)

from xengine_worker.models._qwen4_ascend.graphs import _Qwen4GraphsMixin

class _Qwen4LaunchHelpersMixin(_Qwen4GraphsMixin):
    def _launch_decode_graph(
        self,
        *,
        plan: StepPlanView,
        decode_graph: torch.npu.NPUGraph,
        bucket: int,
        num_seqs: int,
        parity: int,
        was_drained: bool,
        use_dev_tok: bool,
        is_speculative: bool,
        is_longctx: bool,
        lc_tier: int,
        max_kv_len: int,
        need_stochastic_path: bool,
        is_penalty: bool,
        is_logit_mask: bool,
        tok_np: np.ndarray,
        pos_np: np.ndarray,
        slot_np: np.ndarray,
        pt_np: np.ndarray,
        restored_seq_indices: frozenset[int],
    ) -> tuple[list[int], int]:
        active_pages = compute_qwen4_active_pages(
            max_kv_len, 0, self.max_pages_per_seq, page_block_tokens=self.page_block_tokens
        )
        max_pos_dec = int(pos_np.max()) if num_seqs > 0 else 0
        active_pages = max(
            active_pages,
            min(self.max_pages_per_seq, max_pos_dec // self.page_block_tokens + 1),
        )
        dec_h2d_layout = (
            compute_qwen4_h2d_pack_layout(
                total_tokens=num_seqs,
                copy_rows=bucket,
                num_seqs=num_seqs,
                copy_seqs=bucket,
                active_pages=active_pages,
                num_sample_pack=0,
                use_dev_tok=use_dev_tok,
                has_qsl=False,
            )
            if self.ops.has_packed_step_io
            else None
        )
        if dec_h2d_layout is not None and dec_h2d_layout[7] <= self._h2d_pack_npu.shape[0]:
            (
                _off_tok,
                off_pos,
                off_rs,
                off_qsl,
                off_sr,
                off_bt,
                bt_pack_stride,
                total_pack_i32,
            ) = dec_h2d_layout
            pack_np = self._h2d_pack_np[parity]
            if not use_dev_tok:
                pack_np[:num_seqs] = tok_np
            pack_np[off_pos : off_pos + num_seqs] = pos_np
            pack_np[off_rs : off_rs + num_seqs] = slot_np
            bt_view = pack_np[off_bt : off_bt + num_seqs * bt_pack_stride].reshape(
                num_seqs, bt_pack_stride
            )
            bt_view[:, :active_pages] = pt_np[slot_np, :active_pages]
            # Entry to launch() has an empty torch_npu TaskQueue whenever no timing
            # event or APC restore ran, so pass cached default_stream_ptr directly.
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
                total_tokens=num_seqs,
                copy_rows=bucket,
                num_seqs=num_seqs,
                copy_seqs=bucket,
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
                num_sample_pack=0,
                sample_pad_len=0,
                use_dev_tok=use_dev_tok,
                write_qsl_tts=False,
                write_slots_i64=True,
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
                if bucket > num_seqs:
                    self.token_ids_npu[num_seqs:bucket].zero_()
        else:
            self.slots_i64_cpu[:num_seqs].numpy()[:] = slot_np.astype(np.int64)
            self.slots_i64_npu[:num_seqs].copy_(
                self.slots_i64_cpu[:num_seqs], non_blocking=True
            )

            if not use_dev_tok:
                t_c = self.token_ids_cpu[:bucket].numpy()
                t_c[:num_seqs] = tok_np
                if bucket > num_seqs:
                    t_c[num_seqs:bucket] = 0
                self.token_ids_npu[:bucket].copy_(
                    self.token_ids_cpu[:bucket], non_blocking=True
                )
            else:
                torch.index_select(
                    self.slot_last_tok_npu,
                    0,
                    self.slots_i64_npu[:num_seqs],
                    out=self.token_ids_npu[:num_seqs],
                )
                if bucket > num_seqs:
                    self.token_ids_npu[num_seqs:bucket].zero_()

            p_c = self.positions_cpu[:bucket].numpy()
            p_c[:num_seqs] = pos_np
            if bucket > num_seqs:
                p_c[num_seqs:bucket] = 1
            self.positions_npu[:bucket].copy_(self.positions_cpu[:bucket], non_blocking=True)

            rs_c = self.req_slots_cpu[:bucket].numpy()
            rs_c[:num_seqs] = slot_np
            if bucket > num_seqs:
                rs_c[num_seqs:bucket] = self.dummy_slot
            self.req_slots_npu[:bucket].copy_(self.req_slots_cpu[:bucket], non_blocking=True)

            bt_c = self.block_table_cpu[:bucket, :active_pages].numpy()
            bt_c[:num_seqs] = pt_np[slot_np, :active_pages]
            if bucket > num_seqs:
                bt_c[num_seqs:bucket] = self.dummy_kv_page
            self.block_table_npu[:bucket, :active_pages].copy_(
                self.block_table_cpu[:bucket, :active_pages], non_blocking=True
            )

            pos_i64 = pos_np.astype(np.int64)
            p_col = np.clip(pos_i64 // self.page_block_tokens, 0, self.max_pages_per_seq - 1)
            phys_p = pt_np[slot_np, p_col].astype(np.int64)
            sm_c = self.slot_mapping_cpu[:bucket].numpy()
            sm_c[:num_seqs] = phys_p * self.page_block_tokens + (
                pos_i64 % self.page_block_tokens
            )
            if bucket > num_seqs:
                sm_c[num_seqs:bucket] = -1
            self.slot_mapping_npu[:bucket].copy_(
                self.slot_mapping_cpu[:bucket], non_blocking=True
            )

        assert decode_graph is not None
        fia_tasks = None if is_longctx else self.decode_fia_tasks.get(bucket)
        lc_fia_tasks = (
            self.longctx_decode_fia_tasks.get((lc_tier, bucket)) if is_longctx else None
        )
        decode_graph.replay()
        if fia_tasks:
            kv_lens_b = [max(1, int(pos_np[i]) + 1) for i in range(num_seqs)] + [1] * (
                bucket - num_seqs
            )
            self._update_decode_fia_tasks(fia_tasks, self.decode_fia_ws[bucket], kv_lens_b)
        elif lc_fia_tasks:
            budget_toks = self.topk_blocks * self.cfg.indexer_compress_ratio
            kv_lens_b = [
                (
                    budget_toks + ((int(pos_np[i]) + 1) & 3)
                    if (int(pos_np[i]) + 1) >= budget_toks + 4
                    else max(1, int(pos_np[i]) + 1)
                )
                for i in range(num_seqs)
            ] + [1] * (bucket - num_seqs)
            self._update_sparse_fia_tasks(
                lc_fia_tasks, self.longctx_decode_fia_ws[bucket], kv_lens_b
            )
        if need_stochastic_path:
            self._apply_stochastic_sampling(
                plan,
                self.local_logits_buf[:num_seqs],
                num_seqs,
                use_penalty=is_penalty,
                use_logit_mask=is_logit_mask,
                sample_slots_np=slot_np,
            )
        if self.exec_auditor.enabled:
            self.exec_auditor.record_graph_step(
                phase="decode", num_tokens=num_seqs, bucket=bucket, used_graph=True
            )

        self.slot_last_tok_npu.index_copy_(
            0,
            self.slots_i64_npu[:num_seqs],
            self.out_tokens_npu[:num_seqs, 0].to(torch.int64),
        )
        if self.is_result_rank or is_speculative:
            self.out_tokens_cpu[parity, :num_seqs].copy_(
                self.out_tokens_npu[:num_seqs], non_blocking=True
            )
            self.out_logprobs_cpu[parity, :num_seqs].copy_(
                self.out_logprobs_npu[:num_seqs], non_blocking=True
            )
        sample_slots_out = [int(slot_np[i]) for i in range(num_seqs)]
        num_out = num_seqs
        return sample_slots_out, num_out

    def _launch_prefill_graph(
        self,
        *,
        prefill_graph: torch.npu.NPUGraph | None,
        use_packed_h2d: bool,
        p_seq_b: int,
        p_rows_b: int,
        p_short_key: tuple[int, int] | None,
        p_lc_key: tuple[int, int, int] | None,
        lcp_apc_save: tuple[int, int] | None,
        num_sample: int,
        num_seqs: int,
        total_tokens: int,
        copy_rows: int,
        parity: int,
        is_speculative: bool,
        use_fused_prefill_mtp: bool,
        can_stage_pf_mtp_npu: bool,
        mtp_pf_graph: torch.npu.NPUGraph | None,
        mtp_pf_fia_tasks: list[Any] | None,
        mtp_pf_lcp_fia_tasks: list[Any] | None,
        mtp_pf_k: int,
        mtp_pf_active_pages: int,
        tok_np: np.ndarray,
        pos_np: np.ndarray,
        slot_np: np.ndarray,
        seq_slots_np: np.ndarray,
        q_start_np: np.ndarray,
        sample_rows_np: np.ndarray,
        pt_np: np.ndarray,
        sm_c: np.ndarray,
        tts_c: np.ndarray,
    ) -> tuple[list[int], int, int, int, int, bool, np.ndarray | None]:
        fused_verify_mtp_num_seqs = 0
        fused_verify_mtp_k = 0
        fused_verify_is_prefill = False
        fused_seq_slots_np: np.ndarray | None = None
        packed_d2h_len = 0
        assert prefill_graph is not None
        if not use_packed_h2d:
            sr_c = self.sample_rows_cpu[:p_seq_b].numpy()
            sr_c[:num_sample] = sample_rows_np.astype(np.int64)
            if p_seq_b > num_sample:
                sr_c[num_sample:p_seq_b] = 0
            self.sample_rows_npu[:p_seq_b].copy_(
                self.sample_rows_cpu[:p_seq_b], non_blocking=True
            )
        pfia_tasks = (
            self.prefill_fia_tasks.get(p_short_key) if p_short_key is not None else None
        )
        plc_fia_tasks = (
            self.longctx_prefill_fia_tasks.get(p_lc_key) if p_lc_key is not None else None
        )
        if p_lc_key is not None and p_lc_key in self._lcp_apc_enabled_keys:
            target_apc = lcp_apc_save if lcp_apc_save is not None else (-1, -1)
            if target_apc != self._lcp_apc_staged:
                assert (
                    self._lcp_apc_meta_cpu is not None
                    and self._lcp_apc_meta_npu is not None
                )
                meta_c = self._lcp_apc_meta_cpu[parity].numpy()
                meta_c[0] = target_apc[0]
                meta_c[1] = target_apc[1]
                self._lcp_apc_meta_npu.copy_(
                    self._lcp_apc_meta_cpu[parity], non_blocking=True
                )
                self._lcp_apc_staged = target_apc
        prefill_graph.replay()
        cu_fia: list[int] | None = None
        kv_fia: list[int] | None = None
        kv_lens_p: list[int] | None = None
        if pfia_tasks and p_short_key is not None:
            cu_fia = [int(q_start_np[i + 1]) for i in range(num_seqs)] + [
                total_tokens + (j + 1) for j in range(p_seq_b - num_seqs)
            ]
            kv_fia = [
                max(1, int(pos_np[int(q_start_np[i + 1]) - 1]) + 1)
                for i in range(num_seqs)
            ] + [1] * (p_seq_b - num_seqs)
            self._update_tnd_fia_tasks(
                pfia_tasks,
                self.prefill_fia_ws[p_short_key],
                cu_fia,
                kv_fia,
                wait_prev=True,
                record_done=not (use_fused_prefill_mtp and bool(mtp_pf_fia_tasks)),
            )
        elif plc_fia_tasks:
            budget_toks = self.topk_blocks * self.cfg.indexer_compress_ratio
            q_lens_tiles, kv_lens_tiles = plan_qwen4_longctx_prefill_tiles(
                total_tokens,
                copy_rows,
                pos_np[:total_tokens],
                tile_m=QWEN4_LONGCTX_PREFILL_TILE_M,
                indexer_budget=budget_toks,
                compress_ratio=self.cfg.indexer_compress_ratio,
            )
            self._update_tiled_sparse_fia_tasks(
                plc_fia_tasks,
                self.longctx_prefill_fia_ws[copy_rows // QWEN4_LONGCTX_PREFILL_TILE_M],
                q_lens_tiles,
                kv_lens_tiles,
                wait_prev=True,
                record_done=not (use_fused_prefill_mtp and bool(mtp_pf_lcp_fia_tasks)),
            )
            if use_fused_prefill_mtp and bool(mtp_pf_lcp_fia_tasks):
                kv_lens_p = [
                    (
                        budget_toks + ((int(pos_np[r]) + 1) & 3)
                        if (int(pos_np[r]) + 1) >= budget_toks + 4
                        else max(1, int(pos_np[r]) + 1)
                    )
                    for r in range(total_tokens)
                ] + [1] * (copy_rows - total_tokens)
        if lcp_apc_save is not None and self.ple is not None:
            apc_rel, apc_cid = lcp_apc_save
            if self._apc_ple_tok_hist is not None:
                self._apc_ple_tok_hist[apc_cid].copy_(
                    self.token_ids_npu[apc_rel - 1 : apc_rel + 1]
                )
            if self._apc_ple_conv_state is not None:
                self._apc_ple_conv_state[apc_cid].copy_(
                    self.ple_gvn_buf[apc_rel - 8 : apc_rel + 1]
                )
        if self.exec_auditor.enabled:
            self.exec_auditor.record_graph_step(
                phase="prefill", num_tokens=total_tokens, bucket=p_rows_b, used_graph=True
            )
        num_out = num_sample
        sample_slots_arr = slot_np[sample_rows_np]
        sample_slots_out = [int(x) for x in sample_slots_arr]
        if use_fused_prefill_mtp:
            assert self.mtp_drafter is not None and mtp_pf_graph is not None
            mtp = self.mtp_drafter
            if can_stage_pf_mtp_npu:
                self.ops.stage_prefill_mtp(
                    out_tokens=self.out_tokens_npu,
                    runner_tokens=self.token_ids_npu,
                    runner_positions=self.positions_npu,
                    runner_req_slots=self.req_slots_npu,
                    runner_slot_mapping=self.slot_mapping_npu,
                    runner_tok_to_seq=self.tok_to_seq_npu,
                    runner_qsl=self.qsl_npu,
                    runner_bt=self.block_table_npu,
                    slot_last_tok=self.slot_last_tok_npu,
                    mtp_tokens=mtp.tokens_npu,
                    mtp_positions=mtp.positions_npu,
                    mtp_req_slots=mtp.req_slots_npu,
                    mtp_slot_mapping=mtp.slot_mapping_npu,
                    mtp_row_seq_ids=mtp.row_seq_ids_npu,
                    mtp_qsl=mtp.qsl_npu,
                    mtp_bt=mtp.block_table_npu,
                    mtp_batch_last_rows=mtp.batch_last_rows_npu,
                    mtp_tail_req_slots=mtp.tail_req_slots_npu,
                    mtp_tail_positions=mtp.tail_positions_npu,
                    mtp_tail_slot_mapping=mtp.tail_slot_mapping_npu,
                    num_seqs=num_seqs,
                    p_seq_b=p_seq_b,
                    total_tokens=total_tokens,
                    p_rows_b=p_rows_b,
                    k_draft=mtp_pf_k,
                    active_pages=mtp_pf_active_pages,
                    page_block_tokens=self.page_block_tokens,
                    dummy_slot=mtp.dummy_slot,
                    dummy_kv_page=mtp.dummy_kv_page,
                )
            else:
                self.slots_i64_cpu[:num_out].numpy()[:] = sample_slots_arr.astype(np.int64)
                self.slots_i64_npu[:num_out].copy_(
                    self.slots_i64_cpu[:num_out], non_blocking=True
                )
                self.slot_last_tok_npu.index_copy_(
                    0,
                    self.slots_i64_npu[:num_out],
                    self.out_tokens_npu[:num_out, 0].to(torch.int64),
                )
                blk = self.page_block_tokens
                max_col_m = mtp_pf_active_pages - 1
                mtp_tok_c = mtp.tokens_cpu[:p_rows_b].numpy()
                mtp_pos_c = mtp.positions_cpu[:p_rows_b].numpy()
                mtp_rs_c = mtp.req_slots_cpu[:p_seq_b].numpy()
                mtp_sm_c = mtp.slot_mapping_cpu[:p_rows_b].numpy()
                mtp_rseq_c = mtp.row_seq_ids_cpu[:p_rows_b].numpy()
                mtp_qsl_c = mtp.qsl_cpu[: p_seq_b + 1].numpy()
                mtp_bt_c = mtp.block_table_cpu[:p_seq_b, :mtp_pf_active_pages].numpy()
                mtp_last_c = mtp.batch_last_rows_cpu[:p_seq_b].numpy()
                mtp_rs_t = mtp.tail_req_slots_cpu[:p_seq_b].numpy()
                mtp_pos_t = mtp.tail_positions_cpu[
                    : max(1, mtp_pf_k - 1), :p_seq_b
                ].numpy()
                mtp_sm_t = mtp.tail_slot_mapping_cpu[
                    : max(1, mtp_pf_k - 1), :p_seq_b
                ].numpy()

                mtp_pos_c[:total_tokens] = pos_np
                mtp_sm_c[:total_tokens] = sm_c[:total_tokens]
                mtp_rseq_c[:total_tokens] = tts_c[:total_tokens]
                mtp_rs_c[:num_seqs] = seq_slots_np
                mtp_rs_t[:num_seqs] = seq_slots_np
                mtp_qsl_c[: num_seqs + 1] = q_start_np
                mtp_bt_c[:num_seqs] = pt_np[seq_slots_np, :mtp_pf_active_pages]
                for idx_s in range(num_seqs):
                    beg = int(q_start_np[idx_s])
                    end = int(q_start_np[idx_s + 1])
                    if end - beg > 1:
                        mtp_tok_c[beg : end - 1] = tok_np[beg + 1 : end]
                    mtp_tok_c[end - 1] = 0
                    mtp_last_c[idx_s] = end - 1
                    last_p = int(pos_np[end - 1])
                    pt_row = pt_np[int(seq_slots_np[idx_s])]
                    for step_i in range(1, mtp_pf_k):
                        tp = last_p + step_i
                        mtp_pos_t[step_i - 1, idx_s] = tp
                        pc = min(tp // blk, max_col_m)
                        mtp_sm_t[step_i - 1, idx_s] = int(pt_row[pc]) * blk + (tp % blk)

                if num_seqs < p_seq_b:
                    mtp_rs_c[num_seqs:p_seq_b] = mtp.dummy_slot
                    mtp_rs_t[num_seqs:p_seq_b] = mtp.dummy_slot
                    mtp_bt_c[num_seqs:p_seq_b] = mtp.dummy_kv_page
                    mtp_qsl_c[num_seqs + 1 : p_seq_b + 1] = total_tokens
                    mtp_last_c[num_seqs:p_seq_b] = 0
                    if mtp_pf_k > 1:
                        mtp_pos_t[:, num_seqs:p_seq_b] = 1
                        mtp_sm_t[:, num_seqs:p_seq_b] = -1
                if total_tokens < p_rows_b:
                    mtp_tok_c[total_tokens:p_rows_b] = 0
                    mtp_pos_c[total_tokens:p_rows_b] = 1
                    mtp_sm_c[total_tokens:p_rows_b] = -1
                    mtp_rseq_c[total_tokens:p_rows_b] = p_seq_b - 1

                mtp.tokens_npu[:p_rows_b].copy_(
                    mtp.tokens_cpu[:p_rows_b], non_blocking=True
                )
                mtp.positions_npu[:p_rows_b].copy_(
                    mtp.positions_cpu[:p_rows_b], non_blocking=True
                )
                mtp.req_slots_npu[:p_seq_b].copy_(
                    mtp.req_slots_cpu[:p_seq_b], non_blocking=True
                )
                mtp.slot_mapping_npu[:p_rows_b].copy_(
                    mtp.slot_mapping_cpu[:p_rows_b], non_blocking=True
                )
                mtp.row_seq_ids_npu[:p_rows_b].copy_(
                    mtp.row_seq_ids_cpu[:p_rows_b], non_blocking=True
                )
                mtp.qsl_npu[: p_seq_b + 1].copy_(
                    mtp.qsl_cpu[: p_seq_b + 1], non_blocking=True
                )
                mtp.block_table_npu[:p_seq_b, :mtp_pf_active_pages].copy_(
                    mtp.block_table_cpu[:p_seq_b, :mtp_pf_active_pages], non_blocking=True
                )
                mtp.batch_last_rows_npu[:p_seq_b].copy_(
                    mtp.batch_last_rows_cpu[:p_seq_b], non_blocking=True
                )
                if mtp_pf_k > 1:
                    mtp.tail_req_slots_npu[:p_seq_b].copy_(
                        mtp.tail_req_slots_cpu[:p_seq_b], non_blocking=True
                    )
                    mtp.tail_positions_npu[: mtp_pf_k - 1, :p_seq_b].copy_(
                        mtp.tail_positions_cpu[: mtp_pf_k - 1, :p_seq_b], non_blocking=True
                    )
                    mtp.tail_slot_mapping_npu[: mtp_pf_k - 1, :p_seq_b].copy_(
                        mtp.tail_slot_mapping_cpu[: mtp_pf_k - 1, :p_seq_b],
                        non_blocking=True,
                    )

                # Plug each sequence's freshly sampled first token directly on NPU (zero sync)
                mtp.tokens_npu.index_copy_(
                    0,
                    mtp.batch_last_rows_npu[:num_seqs],
                    self.out_tokens_npu[:num_seqs, 0].to(torch.int64),
                )
            mtp_pf_graph.replay()
            if (
                mtp_pf_fia_tasks
                and p_short_key is not None
                and cu_fia is not None
                and kv_fia is not None
            ):
                self._update_tnd_fia_tasks(
                    mtp_pf_fia_tasks,
                    self.prefill_fia_ws[p_short_key],
                    cu_fia,
                    kv_fia,
                    wait_prev=not bool(pfia_tasks),
                    record_done=True,
                )
            elif mtp_pf_lcp_fia_tasks and kv_lens_p is not None:
                self._update_sparse_fia_tasks(
                    mtp_pf_lcp_fia_tasks,
                    self.longctx_decode_fia_ws[copy_rows],
                    kv_lens_p,
                    wait_prev=not bool(plc_fia_tasks),
                    record_done=True,
                )
            if self.is_result_rank:
                d2h_len = (
                    compute_qwen4_d2h_pack_len(
                        num_out=num_out, num_seqs=num_seqs, k_draft=mtp_pf_k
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
                        k_draft=mtp_pf_k,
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
                    mtp.draft_out_tokens_cpu[:mtp_pf_k, :num_seqs].copy_(
                        mtp.draft_out_tokens_npu[:mtp_pf_k, :num_seqs], non_blocking=True
                    )
                fused_seq_slots_np = seq_slots_np.copy()
            fused_verify_mtp_num_seqs = num_seqs
            fused_verify_mtp_k = mtp_pf_k
            fused_verify_is_prefill = True
        else:
            self.slots_i64_cpu[:num_out].numpy()[:] = sample_slots_arr.astype(np.int64)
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
        return (
            sample_slots_out,
            num_out,
            packed_d2h_len,
            fused_verify_mtp_num_seqs,
            fused_verify_mtp_k,
            fused_verify_is_prefill,
            fused_seq_slots_np,
        )

    def _rollback_recurrent_states(self, verified: list[VerifiedSequence]) -> None:
        dst_list: list[int] = []
        src_list: list[int] = []
        for seq in verified:
            q_len = len(seq.rows)
            n_acc = len(seq.accepted_tokens)
            if q_len > 1 and 1 <= n_acc < q_len:
                dst_list.append(int(seq.req_slot))
                src_list.append(int(seq.batch_index) * 4 + (n_acc - 1))
        num_rb = len(dst_list)
        if num_rb == 0:
            return
        self.rb_dst_cpu[:num_rb].numpy()[:] = dst_list
        self.rb_src_cpu[:num_rb].numpy()[:] = src_list
        self.rb_dst_npu[:num_rb].copy_(self.rb_dst_cpu[:num_rb], non_blocking=True)
        self.rb_src_npu[:num_rb].copy_(self.rb_src_cpu[:num_rb], non_blocking=True)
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
            num_rb=num_rb,
            save_ssm_deltas=self.save_gdn_ssm_deltas,
        )

    @torch.inference_mode()
    def finish(
        self, step: _Qwen4AscendLaunchedStep | None
    ) -> tuple[list[SeqResult], int]:
        if step is None:
            return [], 1
        p = step.parity
        self.end_events[p].synchronize()
        self._pipeline_sync.on_step_finished()
        self._fia_has_prev = self._pipeline_sync.fia_has_prev

        if step.is_speculative:
            if step.fused_verify_mtp_num_seqs > 0:
                outputs_fused: list[SeqResult] = []
                npu_exec_us = (
                    max(1, int(self.start_events[p].elapsed_time(self.end_events[p]) * 1000.0))
                    if self._use_event_timing
                    else max(1, (time.perf_counter_ns() - step.launch_ns) // 1000)
                )
                if self.is_result_rank:
                    assert (
                        self.mtp_drafter is not None
                        and step.tok_np is not None
                        and step.q_start_np is not None
                        and step.fused_seq_slots_np is not None
                    )
                    k = (
                        step.fused_verify_mtp_k
                        if step.fused_verify_mtp_k > 0
                        else self.mtp_drafter.num_draft_tokens
                    )
                    n_seqs = step.fused_verify_mtp_num_seqs
                    if step.packed_d2h_len > 0:
                        pack_mv = memoryview(self._d2h_pack_np[p])
                        preds_seq = pack_mv[: step.num_out]
                        lps_seq = pack_mv[step.num_out : 2 * step.num_out]
                        drafts_flat = pack_mv[
                            2 * step.num_out : 2 * step.num_out + k * n_seqs
                        ]
                    else:
                        preds_seq = memoryview(
                            np.ascontiguousarray(self._out_tokens_np[p][: step.num_out, 0])
                        )
                        lps_seq = memoryview(
                            np.ascontiguousarray(self._out_logprobs_np[p][: step.num_out, 0])
                        )
                        drafts_flat = memoryview(
                            np.ascontiguousarray(
                                self.mtp_drafter.draft_out_tokens_cpu[:k, :n_seqs].numpy()
                            ).reshape(-1)
                        )
                    records, ver_seq_steps, ver_acc = build_qwen4_fused_spec_results(
                        preds_list=preds_seq,
                        lps_list=lps_seq,
                        toks_list=memoryview(step.tok_np),
                        q_start_list=memoryview(step.q_start_np),
                        seq_slots_list=memoryview(step.fused_seq_slots_np),
                        drafts_flat=drafts_flat,
                        num_seqs=n_seqs,
                        k_draft=k,
                        is_prefill_last_only=step.fused_verify_is_prefill,
                    )
                    outputs_fused = [
                        SeqResult(
                            req_slot=req_slot,
                            accepted_token=acc[0],
                            accepted_logprob_bits=lps[0],
                            accepted_tokens=acc,
                            accepted_logprobs_bits=lps,
                            next_draft_tokens=drafts,
                        )
                        for req_slot, acc, lps, drafts in records
                    ]
                    if ver_seq_steps > 0:
                        self._mtp_verify_steps += 1
                        self._mtp_verify_seq_steps += ver_seq_steps
                        self._mtp_accepted_tokens += ver_acc
                        self._mtp_total_us += npu_exec_us
                return outputs_fused, npu_exec_us

            assert (
                step.tok_np is not None
                and step.sample_rows_np is not None
                and step.q_start_np is not None
                and step.slot_np is not None
                and step.pos_np is not None
                and step.pt_np is not None
            )
            toks_np = self._out_tokens_np[p]
            lps_np = self._out_logprobs_np[p]
            verified = verify_batch(
                predictions=toks_np[: step.num_out, 0],
                logprob_bits=lps_np[: step.num_out, 0],
                token_ids=step.tok_np,
                sample_rows=step.sample_rows_np,
                query_start_loc=step.q_start_np,
                req_slot_ids=step.slot_np,
            )
            self._rollback_recurrent_states(verified)
            drafts: dict[int, list[int]] = {}
            if self.mtp_drafter is not None:
                with self.ops.async_taskq_context(self.comm._p2p_ext):
                    drafts = self.mtp_drafter.draft(
                        verified,
                        token_ids=step.tok_np,
                        positions=step.pos_np,
                        req_slot_ids=step.slot_np,
                        query_start_loc=step.q_start_np,
                        page_table_np=step.pt_np,
                        target_multi_hidden=self.target_multi_hidden_buf,
                        apc_restored_seq_indices=step.restored_seq_indices,
                    )
            if drafts:
                done_event = self.mtp_done_event
            else:
                self.end_events[p].record()
                self.end_events[p].synchronize()
                done_event = self.end_events[p]
            outputs = seq_results(verified, drafts) if self.is_result_rank else []
            npu_exec_us = (
                max(1, int(self.start_events[p].elapsed_time(done_event) * 1000.0))
                if self._use_event_timing
                else max(1, (time.perf_counter_ns() - step.launch_ns) // 1000)
            )
            if self.is_result_rank and verified:
                verify_seqs = [s for s in verified if len(s.rows) > 1]
                if verify_seqs:
                    self._mtp_verify_steps += 1
                    self._mtp_verify_seq_steps += len(verify_seqs)
                    self._mtp_accepted_tokens += sum(len(s.accepted_tokens) for s in verify_seqs)
                    self._mtp_total_us += npu_exec_us
            return outputs, npu_exec_us

        outputs: list[SeqResult] = []
        if self.is_result_rank and step.num_out > 0:
            toks_np = self._out_tokens_np[p]
            lps_np = self._out_logprobs_np[p]
            for i in range(step.num_out):
                outputs.append(
                    SeqResult(
                        req_slot=step.sample_slots_out[i],
                        accepted_token=int(toks_np[i, 0]),
                        accepted_logprob_bits=int(lps_np[i, 0]) & 0xFFFF_FFFF,
                        runner_up_token=int(toks_np[i, 1]),
                        runner_up_logprob_bits=int(lps_np[i, 1]) & 0xFFFF_FFFF,
                    )
                )
        npu_exec_us = (
            max(1, int(self.start_events[p].elapsed_time(self.end_events[p]) * 1000.0))
            if self._use_event_timing
            else max(1, (time.perf_counter_ns() - step.launch_ns) // 1000)
        )
        return outputs, npu_exec_us
