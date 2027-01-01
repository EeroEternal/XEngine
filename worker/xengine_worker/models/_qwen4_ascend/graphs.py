# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""NPUGraph capture (decode, verify, prefill) and FIA task updates for Qwen4AscendStepRunner."""

from __future__ import annotations

from typing import Any
import torch
from xengine_worker.kernels_ascend.dsv41_ascend_ops import dense_bf16_gemm
from xengine_worker.models._qwen4_common import (
    QWEN4_DECODE_GRAPH_BUCKETS,
    QWEN4_LONGCTX_PREFILL_GRAPH_BUCKETS,
    QWEN4_LONGCTX_PREFILL_TILE_M,
    QWEN4_PREFILL_GRAPH_BUCKETS,
    QWEN4_SHORT_KV_GQA_MAX_LEN,
    QWEN4_VERIFY_GRAPH_BUCKETS,
    choose_qwen4_gdn_v_splits,
    select_qwen4_verify_short_kv_gqa_splits,
)

from xengine_worker.models._qwen4_ascend.backbone import _Qwen4BackboneMixin

class _Qwen4GraphsMixin(_Qwen4BackboneMixin):
    def _capture_decode_graphs(self) -> None:
        import torch_npu

        buckets = [b for b in QWEN4_DECODE_GRAPH_BUCKETS if b <= self.max_seqs]
        capture_mh = self.mtp_drafter is not None
        fia_cap_kv = min(16, self._fia_decode_max_kv)
        for b in buckets:
            self.token_ids_npu[:b].zero_()
            self.positions_npu[:b].fill_(1)
            self.req_slots_npu[:b].fill_(self.dummy_slot)
            self.slot_mapping_npu[:b].fill_(-1)
            self.block_table_npu[:b].fill_(self.dummy_kv_page)

            ws_b: torch.Tensor | None = None
            if self.use_fia_decode_graph:
                q_ws_b = (
                    self.q_kv_sub_buf[0, :b] if self.q_kv_sub_buf is not None else self.q_buf[:b]
                )
                if self.use_fia_contig_kv:
                    assert (
                        self._fia_contig_k_buf is not None
                        and self._fia_contig_v_buf is not None
                    )
                    ws_b = torch_npu._npu_fused_infer_attention_score_get_max_workspace(
                        q_ws_b.unsqueeze(1),
                        self._fia_contig_k_buf[:b],
                        self._fia_contig_v_buf[:b],
                        num_heads=self.n_q_per_kv,
                        num_key_value_heads=1,
                        input_layout="BSND",
                        scale=self.sm_scale,
                        actual_seq_lengths_kv=[self._fia_contig_kv_cap] * b,
                    )
                else:
                    k0_3d = (
                        self.k_caches[0, 0]
                        if self.n_kv_local > 1
                        else self.k_caches[0].view(
                            self.k_caches.shape[1], self.page_block_tokens, self.cfg.head_dim
                        )
                    )
                    v0_3d = (
                        self.v_caches[0, 0]
                        if self.n_kv_local > 1
                        else self.v_caches[0].view(
                            self.v_caches.shape[1], self.page_block_tokens, self.cfg.head_dim
                        )
                    )
                    ws_b = torch_npu._npu_fused_infer_attention_score_get_max_workspace(
                        q_ws_b.unsqueeze(1),
                        k0_3d,
                        v0_3d,
                        num_heads=self.n_q_per_kv,
                        num_key_value_heads=1,
                        input_layout="BSND",
                        scale=self.sm_scale,
                        block_table=self.block_table_npu[:b],
                        block_size=self.page_block_tokens,
                        actual_seq_lengths_kv=[self._fia_decode_max_kv] * b,
                    )
                self.decode_fia_ws[b] = ws_b

            def _run(
                _b: int = b,
                _ws: torch.Tensor | None = ws_b,
                _tasks: list[Any] | None = None,
            ) -> None:
                h_out = self._forward_backbone(
                    tokens_npu=self.token_ids_npu[:_b],
                    positions_npu=self.positions_npu[:_b],
                    req_slots_npu=self.req_slots_npu[:_b],
                    slot_mapping_npu=self.slot_mapping_npu[:_b],
                    block_table_npu=self.block_table_npu[:_b],
                    qsl_npu=self.decode_qsl_npu[: _b + 1],
                    tok_to_seq_npu=self.decode_tok_to_seq_npu[:_b],
                    rows=_b,
                    num_seqs=_b,
                    is_decode=True,
                    is_verify=False,
                    is_longctx=False,
                    max_kv_len=2048,
                    capture_multi_hidden=capture_mh,
                    fia_decode_ws=_ws,
                    fia_decode_tasks=_tasks,
                    fia_decode_kv_len=fia_cap_kv,
                )
                dense_bf16_gemm(h_out, self.lm_head_w_t, out=self.local_logits_buf[:_b])
                self.comm.top2_argmax(
                    self.local_logits_buf[:_b],
                    vocab_per_rank=self.vocab_per_rank,
                    out_tokens=self.out_tokens_npu[:_b],
                    out_logprobs=self.out_logprobs_npu[:_b],
                )

            for _ in range(2):
                _run(_tasks=None)
            torch.npu.synchronize()
            tasks_b: list[Any] | None = [] if ws_b is not None else None
            g = torch.npu.NPUGraph()
            with torch.npu.graph(g, pool=self.graph_pool):
                _run(_tasks=tasks_b)
            g.replay()
            if tasks_b and ws_b is not None:
                self._update_decode_fia_tasks(tasks_b, ws_b, [fia_cap_kv] * b)
            torch.npu.synchronize()
            self._pipeline_sync.mark_device_drained()
            self._fia_has_prev = False
            self.decode_graphs[b] = g
            if tasks_b:
                self.decode_fia_tasks[b] = tasks_b

        # Capture tiered long-context decode NPUGraphs (Block-4 sparse indexer + Gather + Cube FIA)
        lc_buckets = [
            b
            for b in (1, 2, 4, 8, 16, 32, 64, 128)
            if b <= self.max_seqs and b <= self.sparse_k_buf.shape[0]
        ]
        for b in lc_buckets:
            if self.use_fia_decode_graph and b not in self.longctx_decode_fia_ws:
                q_ws_lc = (
                    self.q_kv_sub_buf[0, :b] if self.q_kv_sub_buf is not None else self.q_buf[:b]
                )
                self.longctx_decode_fia_ws[b] = (
                    torch_npu._npu_fused_infer_attention_score_get_max_workspace(
                        q_ws_lc.unsqueeze(1),
                        self.sparse_k_buf[:b],
                        self.sparse_v_buf[:b],
                        num_heads=self.n_q_per_kv,
                        num_key_value_heads=1,
                        input_layout="BSND",
                        scale=self.sm_scale,
                        actual_seq_lengths_kv=[self.sparse_kv_stride] * b,
                    )
                )
        for tier in self.longctx_tiers:
            for b in lc_buckets:
                self.token_ids_npu[:b].zero_()
                self.positions_npu[:b].fill_(self.cfg.indexer_budget + 8)
                self.req_slots_npu[:b].fill_(self.dummy_slot)
                self.slot_mapping_npu[:b].fill_(-1)
                self.block_table_npu[:b].fill_(self.dummy_kv_page)
                ws_lc = self.longctx_decode_fia_ws.get(b)

                def _run_lc(
                    _b: int = b,
                    _tier: int = tier,
                    _ws: torch.Tensor | None = ws_lc,
                    _tasks: list[Any] | None = None,
                ) -> None:
                    h_out = self._forward_backbone(
                        tokens_npu=self.token_ids_npu[:_b],
                        positions_npu=self.positions_npu[:_b],
                        req_slots_npu=self.req_slots_npu[:_b],
                        slot_mapping_npu=self.slot_mapping_npu[:_b],
                        block_table_npu=self.block_table_npu[:_b],
                        qsl_npu=self.decode_qsl_npu[: _b + 1],
                        tok_to_seq_npu=self.decode_tok_to_seq_npu[:_b],
                        rows=_b,
                        num_seqs=_b,
                        is_decode=True,
                        is_verify=False,
                        is_longctx=True,
                        max_kv_len=_tier,
                        capture_multi_hidden=capture_mh,
                        fia_sparse_ws=_ws,
                        fia_sparse_tasks=_tasks,
                    )
                    dense_bf16_gemm(h_out, self.lm_head_w_t, out=self.local_logits_buf[:_b])
                    self.comm.top2_argmax(
                        self.local_logits_buf[:_b],
                        vocab_per_rank=self.vocab_per_rank,
                        out_tokens=self.out_tokens_npu[:_b],
                        out_logprobs=self.out_logprobs_npu[:_b],
                    )

                for _ in range(2):
                    _run_lc(_tasks=None)
                torch.npu.synchronize()
                lc_tasks: list[Any] | None = [] if ws_lc is not None else None
                g_lc = torch.npu.NPUGraph()
                with torch.npu.graph(g_lc, pool=self.graph_pool):
                    _run_lc(_tasks=lc_tasks)
                g_lc.replay()
                if lc_tasks and ws_lc is not None:
                    self._update_sparse_fia_tasks(lc_tasks, ws_lc, [self.cfg.indexer_budget] * b)
                torch.npu.synchronize()
                self._pipeline_sync.mark_device_drained()
                self._fia_has_prev = False
                self.longctx_decode_graphs[(tier, b)] = g_lc
                if lc_tasks:
                    self.longctx_decode_fia_tasks[(tier, b)] = lc_tasks
        self._zero_dummy_states()

    def _capture_verify_graphs(self) -> None:
        import torch_npu

        width_lo = self.num_spec_tokens + 1
        width_hi = self.high_batch_spec_tokens + 1 if self.high_batch_spec_tokens > 0 else 0
        max_b = min(self.max_seqs, self.mtp_max_batch_size)
        if width_hi > 0:
            buckets_lo = [
                b
                for b in QWEN4_VERIFY_GRAPH_BUCKETS
                if b < self.spec_high_batch_threshold
                and b <= max_b
                and b * width_lo <= self.sample_capacity
            ]
            buckets_hi = [
                b
                for b in QWEN4_VERIFY_GRAPH_BUCKETS
                if b <= max_b and b * width_hi <= self.sample_capacity
            ]
            capture_specs: list[
                tuple[
                    int,
                    list[int],
                    dict[int, torch.npu.NPUGraph],
                    dict[int, list[Any]],
                    dict[tuple[int, int], torch.npu.NPUGraph],
                    dict[tuple[int, int], list[Any]],
                ]
            ] = [
                (
                    width_lo,
                    buckets_lo,
                    self.verify_graphs,
                    self.verify_fia_tasks,
                    self.longctx_verify_graphs,
                    self.longctx_verify_fia_tasks,
                ),
                (
                    width_hi,
                    buckets_hi,
                    self.verify_graphs_high_batch,
                    self.verify_fia_tasks_high_batch,
                    self.longctx_verify_graphs_high_batch,
                    self.longctx_verify_fia_tasks_high_batch,
                ),
            ]
        else:
            buckets_lo = [
                b
                for b in QWEN4_VERIFY_GRAPH_BUCKETS
                if b <= max_b and b * width_lo <= self.sample_capacity
            ]
            capture_specs = [
                (
                    width_lo,
                    buckets_lo,
                    self.verify_graphs,
                    self.verify_fia_tasks,
                    self.longctx_verify_graphs,
                    self.longctx_verify_fia_tasks,
                )
            ]

        fia_cap_kv = min(16, self._fia_decode_max_kv)
        ws_v: torch.Tensor | None = None
        if self.use_fia_decode_graph:
            if self.use_fia_contig_kv:
                assert (
                    self._fia_contig_k_buf is not None
                    and self._fia_contig_v_buf is not None
                )
                for width_c, buckets_c, *_ in capture_specs:
                    if not buckets_c:
                        continue
                    b_hi = max(buckets_c)
                    r_hi = b_hi * width_c
                    q_ws_v = (
                        self.q_kv_sub_buf[0, :r_hi]
                        if self.q_kv_sub_buf is not None
                        else self.q_buf[:r_hi]
                    )
                    ws_cand = torch_npu._npu_fused_infer_attention_score_get_max_workspace(
                        q_ws_v.view(b_hi, width_c, self.n_q_per_kv, self.cfg.head_dim),
                        self._fia_contig_k_buf[:b_hi],
                        self._fia_contig_v_buf[:b_hi],
                        num_heads=self.n_q_per_kv,
                        num_key_value_heads=1,
                        input_layout="BSND",
                        scale=self.sm_scale,
                        actual_seq_lengths=[width_c] * b_hi,
                        actual_seq_lengths_kv=[self._fia_contig_kv_cap] * b_hi,
                        atten_mask=self.fia_causal_mask,
                        sparse_mode=3,
                    )
                    if ws_v is None or ws_cand.numel() > ws_v.numel():
                        ws_v = ws_cand
            else:
                k0_3d = (
                    self.k_caches[0, 0]
                    if self.n_kv_local > 1
                    else self.k_caches[0].view(
                        self.k_caches.shape[1], self.page_block_tokens, self.cfg.head_dim
                    )
                )
                v0_3d = (
                    self.v_caches[0, 0]
                    if self.n_kv_local > 1
                    else self.v_caches[0].view(
                        self.v_caches.shape[1], self.page_block_tokens, self.cfg.head_dim
                    )
                )
                for width_c, buckets_c, *_ in capture_specs:
                    if not buckets_c:
                        continue
                    b_hi = max(buckets_c)
                    r_hi = b_hi * width_c
                    q_ws_v = (
                        self.q_kv_sub_buf[0, :r_hi]
                        if self.q_kv_sub_buf is not None
                        else self.q_buf[:r_hi]
                    )
                    ws_cand = torch_npu._npu_fused_infer_attention_score_get_max_workspace(
                        q_ws_v,
                        k0_3d,
                        v0_3d,
                        num_heads=self.n_q_per_kv,
                        num_key_value_heads=1,
                        input_layout="TND",
                        scale=self.sm_scale,
                        block_table=self.block_table_npu[:b_hi],
                        block_size=self.page_block_tokens,
                        actual_seq_lengths=[width_c * (j + 1) for j in range(b_hi)],
                        actual_seq_lengths_kv=[self._fia_decode_max_kv] * b_hi,
                        atten_mask=self.fia_causal_mask,
                        sparse_mode=3,
                    )
                    if ws_v is None or ws_cand.numel() > ws_v.numel():
                        ws_v = ws_cand
            self.verify_fia_ws = ws_v

        for width_c, buckets_c, graphs_out, tasks_out, lc_graphs_out, lc_tasks_out in capture_specs:
            for b in buckets_c:
                rows = b * width_c
                self.token_ids_npu[:rows].zero_()
                self.positions_npu[:rows].fill_(1)
                self.req_slots_npu[:b].fill_(self.dummy_slot)
                self.slot_mapping_npu[:rows].fill_(-1)
                self.block_table_npu[:b].fill_(self.dummy_kv_page)
                self.qsl_npu[: b + 1].copy_(
                    torch.arange(0, rows + 1, width_c, dtype=torch.int32, device=self.device)
                )
                self.tok_to_seq_npu[:rows].copy_(
                    torch.arange(b, dtype=torch.int32, device=self.device).repeat_interleave(
                        width_c
                    )
                )
                cu_cap_b = [width_c * (j + 1) for j in range(b)]

                def _run(
                    _b: int = b,
                    _rows: int = rows,
                    _cu: list[int] = cu_cap_b,
                    _tasks: list[Any] | None = None,
                ) -> None:
                    h_out = self._forward_backbone(
                        tokens_npu=self.token_ids_npu[:_rows],
                        positions_npu=self.positions_npu[:_rows],
                        req_slots_npu=self.req_slots_npu[:_b],
                        slot_mapping_npu=self.slot_mapping_npu[:_rows],
                        block_table_npu=self.block_table_npu[:_b],
                        qsl_npu=self.qsl_npu[: _b + 1],
                        tok_to_seq_npu=self.tok_to_seq_npu[:_rows],
                        rows=_rows,
                        num_seqs=_b,
                        is_decode=False,
                        is_verify=True,
                        is_longctx=False,
                        max_kv_len=2048,
                        capture_multi_hidden=True,
                        fia_verify_ws=ws_v,
                        fia_verify_tasks=_tasks,
                        fia_verify_cu_q=_cu,
                        fia_verify_kv_len=fia_cap_kv,
                    )
                    dense_bf16_gemm(h_out, self.lm_head_w_t, out=self.local_logits_buf[:_rows])
                    self.comm.top2_argmax(
                        self.local_logits_buf[:_rows],
                        vocab_per_rank=self.vocab_per_rank,
                        out_tokens=self.out_tokens_npu[:_rows],
                        out_logprobs=self.out_logprobs_npu[:_rows],
                    )

                for _ in range(2):
                    _run(_tasks=None)
                torch.npu.synchronize()
                tasks_b: list[Any] | None = [] if ws_v is not None else None
                g = torch.npu.NPUGraph()
                with torch.npu.graph(g, pool=self.graph_pool):
                    _run(_tasks=tasks_b)
                g.replay()
                if tasks_b and ws_v is not None:
                    if self.use_fia_contig_kv:
                        self._update_bsnd_verify_fia_tasks(
                            tasks_b, ws_v, [width_c] * b, [fia_cap_kv] * b
                        )
                    else:
                        self._update_tnd_fia_tasks(tasks_b, ws_v, cu_cap_b, [fia_cap_kv] * b)
                torch.npu.synchronize()
                self._pipeline_sync.mark_device_drained()
                self._fia_has_prev = False
                graphs_out[b] = g
                if tasks_b:
                    tasks_out[b] = tasks_b

                short_kv_splits = select_qwen4_verify_short_kv_gqa_splits(
                    rows, QWEN4_SHORT_KV_GQA_MAX_LEN, self.ops._aiv_cores
                )
                if b == 1 and short_kv_splits > 0 and ws_v is not None and self._qsa_splitk_allowed:
                    short_kv_out = (
                        self.verify_graphs_short_kv_high_batch
                        if graphs_out is self.verify_graphs_high_batch
                        else self.verify_graphs_short_kv
                    )

                    def _run_short_kv(
                        _b: int = b,
                        _rows: int = rows,
                        _splits: int = short_kv_splits,
                    ) -> None:
                        h_out = self._forward_backbone(
                            tokens_npu=self.token_ids_npu[:_rows],
                            positions_npu=self.positions_npu[:_rows],
                            req_slots_npu=self.req_slots_npu[:_b],
                            slot_mapping_npu=self.slot_mapping_npu[:_rows],
                            block_table_npu=self.block_table_npu[:_b],
                            qsl_npu=self.qsl_npu[: _b + 1],
                            tok_to_seq_npu=self.tok_to_seq_npu[:_rows],
                            rows=_rows,
                            num_seqs=_b,
                            is_decode=False,
                            is_verify=True,
                            is_longctx=False,
                            max_kv_len=QWEN4_SHORT_KV_GQA_MAX_LEN,
                            capture_multi_hidden=True,
                            qsa_num_splits_override=_splits,
                        )
                        dense_bf16_gemm(h_out, self.lm_head_w_t, out=self.local_logits_buf[:_rows])
                        self.comm.top2_argmax(
                            self.local_logits_buf[:_rows],
                            vocab_per_rank=self.vocab_per_rank,
                            out_tokens=self.out_tokens_npu[:_rows],
                            out_logprobs=self.out_logprobs_npu[:_rows],
                        )

                    for _ in range(2):
                        _run_short_kv()
                    torch.npu.synchronize()
                    g_skv = torch.npu.NPUGraph()
                    with torch.npu.graph(g_skv, pool=self.graph_pool):
                        _run_short_kv()
                    g_skv.replay()
                    torch.npu.synchronize()
                    short_kv_out[b] = g_skv

            # Capture tiered long-context verify NPUGraphs (Block-4 sparse indexer + Gather + Cube FIA)
            lc_vbuckets = [
                b
                for b in buckets_c
                if b in (1, 2, 3, 4, 6, 8, 16, 32)
                and b * width_c <= self.sparse_k_buf.shape[0]
            ]
            for b in lc_vbuckets:
                rows = b * width_c
                if self.use_fia_decode_graph and rows not in self.longctx_decode_fia_ws:
                    q_ws_r = (
                        self.q_kv_sub_buf[0, :rows]
                        if self.q_kv_sub_buf is not None
                        else self.q_buf[:rows]
                    )
                    self.longctx_decode_fia_ws[rows] = (
                        torch_npu._npu_fused_infer_attention_score_get_max_workspace(
                            q_ws_r.unsqueeze(1),
                            self.sparse_k_buf[:rows],
                            self.sparse_v_buf[:rows],
                            num_heads=self.n_q_per_kv,
                            num_key_value_heads=1,
                            input_layout="BSND",
                            scale=self.sm_scale,
                            actual_seq_lengths_kv=[self.sparse_kv_stride] * rows,
                        )
                    )
            for tier in self.longctx_tiers:
                for b in lc_vbuckets:
                    rows = b * width_c
                    self.token_ids_npu[:rows].zero_()
                    self.positions_npu[:rows].fill_(self.cfg.indexer_budget + 8)
                    self.req_slots_npu[:b].fill_(self.dummy_slot)
                    self.slot_mapping_npu[:rows].fill_(-1)
                    self.block_table_npu[:b].fill_(self.dummy_kv_page)
                    self.qsl_npu[: b + 1].copy_(
                        torch.arange(0, rows + 1, width_c, dtype=torch.int32, device=self.device)
                    )
                    self.tok_to_seq_npu[:rows].copy_(
                        torch.arange(b, dtype=torch.int32, device=self.device).repeat_interleave(
                            width_c
                        )
                    )
                    ws_vlc = self.longctx_decode_fia_ws.get(rows)

                    def _run_vlc(
                        _b: int = b,
                        _rows: int = rows,
                        _tier: int = tier,
                        _ws: torch.Tensor | None = ws_vlc,
                        _tasks: list[Any] | None = None,
                    ) -> None:
                        h_out = self._forward_backbone(
                            tokens_npu=self.token_ids_npu[:_rows],
                            positions_npu=self.positions_npu[:_rows],
                            req_slots_npu=self.req_slots_npu[:_b],
                            slot_mapping_npu=self.slot_mapping_npu[:_rows],
                            block_table_npu=self.block_table_npu[:_b],
                            qsl_npu=self.qsl_npu[: _b + 1],
                            tok_to_seq_npu=self.tok_to_seq_npu[:_rows],
                            rows=_rows,
                            num_seqs=_b,
                            is_decode=False,
                            is_verify=True,
                            is_longctx=True,
                            max_kv_len=_tier,
                            capture_multi_hidden=True,
                            fia_sparse_ws=_ws,
                            fia_sparse_tasks=_tasks,
                        )
                        dense_bf16_gemm(h_out, self.lm_head_w_t, out=self.local_logits_buf[:_rows])
                        self.comm.top2_argmax(
                            self.local_logits_buf[:_rows],
                            vocab_per_rank=self.vocab_per_rank,
                            out_tokens=self.out_tokens_npu[:_rows],
                            out_logprobs=self.out_logprobs_npu[:_rows],
                        )

                    for _ in range(2):
                        _run_vlc(_tasks=None)
                    torch.npu.synchronize()
                    vlc_tasks: list[Any] | None = [] if ws_vlc is not None else None
                    g_vlc = torch.npu.NPUGraph()
                    with torch.npu.graph(g_vlc, pool=self.graph_pool):
                        _run_vlc(_tasks=vlc_tasks)
                    g_vlc.replay()
                    if vlc_tasks and ws_vlc is not None:
                        self._update_sparse_fia_tasks(
                            vlc_tasks, ws_vlc, [self.cfg.indexer_budget] * rows
                        )
                    torch.npu.synchronize()
                    self._pipeline_sync.mark_device_drained()
                    self._fia_has_prev = False
                    lc_graphs_out[(tier, b)] = g_vlc
                    if vlc_tasks:
                        lc_tasks_out[(tier, b)] = vlc_tasks
        self._zero_dummy_states()

    def _capture_prefill_graphs(self) -> None:
        import torch_npu

        if not self.use_fia_decode_graph:
            return
        max_mix_rows = self.mix_moe_ws.max_tokens if self.mix_moe_ws is not None else 0
        max_cap_rows = min(
            self.max_step_tokens,
            max_mix_rows if max_mix_rows > 0 else self.max_step_tokens,
        )
        capture_mh = self.mtp_drafter is not None
        k0_3d = (
            self.k_caches[0, 0]
            if self.n_kv_local > 1
            else self.k_caches[0].view(
                self.k_caches.shape[1], self.page_block_tokens, self.cfg.head_dim
            )
        )
        v0_3d = (
            self.v_caches[0, 0]
            if self.n_kv_local > 1
            else self.v_caches[0].view(
                self.v_caches.shape[1], self.page_block_tokens, self.cfg.head_dim
            )
        )

        # Short-context prefill NPUGraphs (FIA TND + dynamic cu_q/kv update via fia_update_stream)
        for rows_b, seq_b in (QWEN4_PREFILL_GRAPH_BUCKETS if self.has_fia_paged_op else ()):
            if (
                rows_b > max_cap_rows
                or seq_b > self.max_seqs
                or seq_b > self.sample_capacity
                or rows_b % seq_b != 0
            ):
                continue
            per_seq = rows_b // seq_b
            q_ws_p = (
                self.q_kv_sub_buf[0, :rows_b]
                if self.q_kv_sub_buf is not None
                else self.q_buf[:rows_b]
            )
            cu_unif = [per_seq * (j + 1) for j in range(seq_b)]
            skew_first = rows_b - (seq_b - 1)
            cu_skew = [skew_first] + [skew_first + j + 1 for j in range(seq_b - 1)]
            ws_unif = torch_npu._npu_fused_infer_attention_score_get_max_workspace(
                q_ws_p,
                k0_3d,
                v0_3d,
                num_heads=self.n_q_per_kv,
                num_key_value_heads=1,
                input_layout="TND",
                scale=self.sm_scale,
                block_table=self.block_table_npu[:seq_b],
                block_size=self.page_block_tokens,
                actual_seq_lengths=cu_unif,
                actual_seq_lengths_kv=[self._fia_decode_max_kv] * seq_b,
                atten_mask=self.fia_causal_mask,
                sparse_mode=3,
            )
            ws_skew = torch_npu._npu_fused_infer_attention_score_get_max_workspace(
                q_ws_p,
                k0_3d,
                v0_3d,
                num_heads=self.n_q_per_kv,
                num_key_value_heads=1,
                input_layout="TND",
                scale=self.sm_scale,
                block_table=self.block_table_npu[:seq_b],
                block_size=self.page_block_tokens,
                actual_seq_lengths=cu_skew,
                actual_seq_lengths_kv=[self._fia_decode_max_kv] * seq_b,
                atten_mask=self.fia_causal_mask,
                sparse_mode=3,
            )
            ws_p = ws_skew if ws_skew.numel() >= ws_unif.numel() else ws_unif
            self.prefill_fia_ws[(rows_b, seq_b)] = ws_p

            self.token_ids_npu[:rows_b].zero_()
            self.positions_npu[:rows_b].copy_(
                torch.arange(per_seq, dtype=torch.int32, device=self.device).repeat(seq_b)
            )
            self.req_slots_npu[:seq_b].fill_(self.dummy_slot)
            self.slot_mapping_npu[:rows_b].fill_(-1)
            self.block_table_npu[:seq_b].fill_(self.dummy_kv_page)
            self.qsl_npu[: seq_b + 1].copy_(
                torch.arange(0, rows_b + 1, per_seq, dtype=torch.int32, device=self.device)
            )
            self.tok_to_seq_npu[:rows_b].copy_(
                torch.arange(seq_b, dtype=torch.int32, device=self.device).repeat_interleave(
                    per_seq
                )
            )
            self.sample_rows_npu[:seq_b].copy_(
                torch.arange(per_seq - 1, rows_b, per_seq, dtype=torch.int64, device=self.device)
            )
            fia_cap_kv = min(per_seq, self._fia_decode_max_kv)

            def _run_pf(
                _rows: int = rows_b,
                _seqs: int = seq_b,
                _ws: torch.Tensor = ws_p,
                _cu: list[int] = cu_unif,
                _kv_cap: int = fia_cap_kv,
                _tasks: list[Any] | None = None,
            ) -> None:
                h_out = self._forward_backbone(
                    tokens_npu=self.token_ids_npu[:_rows],
                    positions_npu=self.positions_npu[:_rows],
                    req_slots_npu=self.req_slots_npu[:_seqs],
                    slot_mapping_npu=self.slot_mapping_npu[:_rows],
                    block_table_npu=self.block_table_npu[:_seqs],
                    qsl_npu=self.qsl_npu[: _seqs + 1],
                    tok_to_seq_npu=self.tok_to_seq_npu[:_rows],
                    rows=_rows,
                    num_seqs=_seqs,
                    is_decode=False,
                    is_verify=False,
                    is_longctx=False,
                    max_kv_len=self._fia_decode_max_kv,
                    capture_multi_hidden=capture_mh,
                    fia_verify_ws=_ws,
                    fia_verify_tasks=_tasks,
                    fia_verify_cu_q=_cu,
                    fia_verify_kv_len=_kv_cap,
                )
                h_sample = torch.index_select(h_out, 0, self.sample_rows_npu[:_seqs])
                dense_bf16_gemm(h_sample, self.lm_head_w_t, out=self.local_logits_buf[:_seqs])
                self.comm.top2_argmax(
                    self.local_logits_buf[:_seqs],
                    vocab_per_rank=self.vocab_per_rank,
                    out_tokens=self.out_tokens_npu[:_seqs],
                    out_logprobs=self.out_logprobs_npu[:_seqs],
                )

            for _ in range(2):
                _run_pf(_tasks=None)
            torch.npu.synchronize()
            pf_tasks: list[Any] = []
            g_pf = torch.npu.NPUGraph()
            with torch.npu.graph(g_pf, pool=self.graph_pool):
                _run_pf(_tasks=pf_tasks)
            g_pf.replay()
            if pf_tasks:
                self._update_tnd_fia_tasks(pf_tasks, ws_p, cu_unif, [fia_cap_kv] * seq_b)
            torch.npu.synchronize()
            self._pipeline_sync.mark_device_drained()
            self._fia_has_prev = False
            self.prefill_graphs[(rows_b, seq_b)] = g_pf
            if pf_tasks:
                self.prefill_fia_tasks[(rows_b, seq_b)] = pf_tasks

        # Long-context warm-suffix prefill NPUGraphs (Tiled-128 Cube sparse indexer + 1x Gather + BSND FIA)
        _tile_m = QWEN4_LONGCTX_PREFILL_TILE_M
        for rows_b, seq_b in QWEN4_LONGCTX_PREFILL_GRAPH_BUCKETS:
            if (
                rows_b > max_cap_rows
                or rows_b % _tile_m != 0
                or seq_b != 1
                or seq_b > self.max_seqs
                or seq_b > self.sample_capacity
            ):
                continue
            n_tiles = rows_b // _tile_m
            if n_tiles > self.sparse_k_buf.shape[0]:
                continue
            if n_tiles not in self.longctx_prefill_fia_ws:
                q_ws_r = (
                    self.q_kv_sub_buf[0, :rows_b]
                    if self.q_kv_sub_buf is not None
                    else self.q_buf[:rows_b]
                )
                q_ws_t = q_ws_r.view(n_tiles, _tile_m, self.n_q_per_kv, self.cfg.head_dim)
                self.longctx_prefill_fia_ws[n_tiles] = (
                    torch_npu._npu_fused_infer_attention_score_get_max_workspace(
                        q_ws_t,
                        self.sparse_k_buf[:n_tiles],
                        self.sparse_v_buf[:n_tiles],
                        num_heads=self.n_q_per_kv,
                        num_key_value_heads=1,
                        input_layout="BSND",
                        scale=self.sm_scale,
                        actual_seq_lengths=[_tile_m] * n_tiles,
                        actual_seq_lengths_kv=[self.sparse_kv_stride] * n_tiles,
                        atten_mask=self.fia_causal_mask,
                        sparse_mode=3,
                    )
                )
            ws_lcp = self.longctx_prefill_fia_ws[n_tiles]
            can_lcp_apc = (
                self._lcp_apc_meta_npu is not None
                and self._lcp_apc_row_npu is not None
                and self._lcp_apc_dst_npu is not None
                and self._apc_gdn_ssm_states is not None
                and self._apc_gdn_conv_states is not None
                and (
                    self.ple is None
                    or (
                        self._apc_ple_conv_state is not None
                        and self._apc_ple_tok_hist is not None
                    )
                )
                and self.ops.has_gdn_conv1d_prefill_apc
                and self.ops.has_gdn_delta_recurrence_splitv_apc
                and choose_qwen4_gdn_v_splits(
                    1, self.n_v_local, self.ops._aiv_cores, rows=rows_b
                )
                in (2, 4, 8)
                and self.n_v_local <= 32
            )
            if can_lcp_apc and self._lcp_apc_meta_npu is not None:
                self._lcp_apc_meta_npu.fill_(-1)
                self._lcp_apc_staged = (-1, -1)
            for tier in self.longctx_tiers:
                self.token_ids_npu[:rows_b].zero_()
                self.positions_npu[:rows_b].copy_(
                    torch.arange(
                        self.cfg.indexer_budget + 8,
                        self.cfg.indexer_budget + 8 + rows_b,
                        dtype=torch.int32,
                        device=self.device,
                    )
                )
                self.req_slots_npu[:1].fill_(self.dummy_slot)
                self.slot_mapping_npu[:rows_b].fill_(-1)
                self.block_table_npu[:1].fill_(self.dummy_kv_page)
                self.qsl_npu[:2].copy_(
                    torch.tensor([0, rows_b], dtype=torch.int32, device=self.device)
                )
                self.tok_to_seq_npu[:rows_b].zero_()
                self.sample_rows_npu[:1].fill_(rows_b - 1)

                def _run_lcp(
                    _rows: int = rows_b,
                    _tier: int = tier,
                    _ws: torch.Tensor = ws_lcp,
                    _tasks: list[Any] | None = None,
                    _apc_row: torch.Tensor | None = (
                        self._lcp_apc_row_npu if can_lcp_apc else None
                    ),
                    _apc_dst: torch.Tensor | None = (
                        self._lcp_apc_dst_npu if can_lcp_apc else None
                    ),
                ) -> None:
                    h_out = self._forward_backbone(
                        tokens_npu=self.token_ids_npu[:_rows],
                        positions_npu=self.positions_npu[:_rows],
                        req_slots_npu=self.req_slots_npu[:1],
                        slot_mapping_npu=self.slot_mapping_npu[:_rows],
                        block_table_npu=self.block_table_npu[:1],
                        qsl_npu=self.qsl_npu[:2],
                        tok_to_seq_npu=self.tok_to_seq_npu[:_rows],
                        rows=_rows,
                        num_seqs=1,
                        is_decode=False,
                        is_verify=False,
                        is_longctx=True,
                        max_kv_len=_tier,
                        capture_multi_hidden=capture_mh,
                        fia_sparse_tiled_ws=_ws,
                        fia_sparse_tiled_tasks=_tasks,
                        sample_last_row_npu=self.sample_rows_npu[:1],
                        lcp_apc_save_row_npu=_apc_row,
                        lcp_apc_save_dst_npu=_apc_dst,
                    )
                    h_sample = torch.index_select(h_out, 0, self.sample_rows_npu[:1])
                    dense_bf16_gemm(h_sample, self.lm_head_w_t, out=self.local_logits_buf[:1])
                    self.comm.top2_argmax(
                        self.local_logits_buf[:1],
                        vocab_per_rank=self.vocab_per_rank,
                        out_tokens=self.out_tokens_npu[:1],
                        out_logprobs=self.out_logprobs_npu[:1],
                    )

                for _ in range(2):
                    _run_lcp(_tasks=None)
                torch.npu.synchronize()
                lcp_tasks: list[Any] = []
                g_lcp = torch.npu.NPUGraph()
                with torch.npu.graph(g_lcp, pool=self.graph_pool):
                    _run_lcp(_tasks=lcp_tasks)
                g_lcp.replay()
                if lcp_tasks:
                    self._update_tiled_sparse_fia_tasks(
                        lcp_tasks,
                        ws_lcp,
                        [_tile_m] * n_tiles,
                        [self.cfg.indexer_budget] * n_tiles,
                    )
                torch.npu.synchronize()
                self._pipeline_sync.mark_device_drained()
                self._fia_has_prev = False
                self.longctx_prefill_graphs[(tier, rows_b, 1)] = g_lcp
                if can_lcp_apc:
                    self._lcp_apc_enabled_keys.add((tier, rows_b, 1))
                if lcp_tasks:
                    self.longctx_prefill_fia_tasks[(tier, rows_b, 1)] = lcp_tasks
        self._zero_dummy_states()

    def _wait_fia_prev_done(self, us: Any) -> None:
        self._pipeline_sync.wait_fia_prev_done(us)

    def _record_fia_prev_done(self) -> None:
        self._pipeline_sync.record_fia_prev_done()
        self._fia_has_prev = self._pipeline_sync.fia_has_prev

    def _update_decode_fia_tasks(
        self,
        tasks: list[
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
        ws: torch.Tensor,
        kv_lens: list[int],
    ) -> None:
        us = self.fia_update_stream
        with torch.npu.stream(us):
            self._wait_fia_prev_done(us)
            for handle, ev, q_4d, k_in, v_in, bt_view, out_4d in tasks:
                torch.npu.graph_task_update_begin(us, handle)
                if self.use_fia_contig_kv:
                    torch.ops.npu.npu_fused_infer_attention_score.out(
                        q_4d,
                        k_in,
                        v_in,
                        num_heads=self.n_q_per_kv,
                        num_key_value_heads=1,
                        input_layout="BSND",
                        scale=self.sm_scale,
                        actual_seq_lengths_kv=kv_lens,
                        workspace=ws,
                        out=[out_4d, self.fia_lse_empty],
                    )
                else:
                    torch.ops.npu.npu_fused_infer_attention_score.out(
                        q_4d,
                        k_in,
                        v_in,
                        num_heads=self.n_q_per_kv,
                        num_key_value_heads=1,
                        input_layout="BSND",
                        scale=self.sm_scale,
                        block_table=bt_view,
                        block_size=self.page_block_tokens,
                        actual_seq_lengths_kv=kv_lens,
                        workspace=ws,
                        out=[out_4d, self.fia_lse_empty],
                    )
                torch.npu.graph_task_update_end(us)
                ev.record(us)
        self._record_fia_prev_done()

    def _update_bsnd_verify_fia_tasks(
        self,
        tasks: list[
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
        ws: torch.Tensor,
        q_lens: list[int],
        kv_lens: list[int],
        *,
        wait_prev: bool = True,
        record_done: bool = True,
    ) -> None:
        us = self.fia_update_stream
        with torch.npu.stream(us):
            if wait_prev:
                self._wait_fia_prev_done(us)
            for handle, ev, q_4d, k_g, v_g, _bt_view, out_4d in tasks:
                torch.npu.graph_task_update_begin(us, handle)
                torch.ops.npu.npu_fused_infer_attention_score.out(
                    q_4d,
                    k_g,
                    v_g,
                    num_heads=self.n_q_per_kv,
                    num_key_value_heads=1,
                    input_layout="BSND",
                    scale=self.sm_scale,
                    actual_seq_lengths=q_lens,
                    actual_seq_lengths_kv=kv_lens,
                    atten_mask=self.fia_causal_mask,
                    sparse_mode=3,
                    workspace=ws,
                    out=[out_4d, self.fia_lse_empty],
                )
                torch.npu.graph_task_update_end(us)
                ev.record(us)
        if record_done:
            self._record_fia_prev_done()

    def _update_tnd_fia_tasks(
        self,
        tasks: list[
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
        ws: torch.Tensor,
        cu_q: list[int],
        kv_lens: list[int],
        *,
        wait_prev: bool = True,
        record_done: bool = True,
    ) -> None:
        us = self.fia_update_stream
        with torch.npu.stream(us):
            if wait_prev:
                self._wait_fia_prev_done(us)
            for handle, ev, q_t, k_3d, v_3d, bt_view, out_t in tasks:
                torch.npu.graph_task_update_begin(us, handle)
                torch.ops.npu.npu_fused_infer_attention_score.out(
                    q_t,
                    k_3d,
                    v_3d,
                    num_heads=self.n_q_per_kv,
                    num_key_value_heads=1,
                    input_layout="TND",
                    scale=self.sm_scale,
                    block_table=bt_view,
                    block_size=self.page_block_tokens,
                    actual_seq_lengths=cu_q,
                    actual_seq_lengths_kv=kv_lens,
                    atten_mask=self.fia_causal_mask,
                    sparse_mode=3,
                    workspace=ws,
                    out=[out_t, self.fia_lse_empty],
                )
                torch.npu.graph_task_update_end(us)
                ev.record(us)
        if record_done:
            self._record_fia_prev_done()

    def _update_sparse_fia_tasks(
        self,
        tasks: list[tuple[Any, Any, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        ws: torch.Tensor,
        kv_lens: list[int],
        *,
        wait_prev: bool = True,
        record_done: bool = True,
    ) -> None:
        us = self.fia_update_stream
        with torch.npu.stream(us):
            if wait_prev:
                self._wait_fia_prev_done(us)
            for handle, ev, q_4d, k_sp, v_sp, out_4d in tasks:
                torch.npu.graph_task_update_begin(us, handle)
                torch.ops.npu.npu_fused_infer_attention_score.out(
                    q_4d,
                    k_sp,
                    v_sp,
                    num_heads=self.n_q_per_kv,
                    num_key_value_heads=1,
                    input_layout="BSND",
                    scale=self.sm_scale,
                    actual_seq_lengths_kv=kv_lens,
                    workspace=ws,
                    out=[out_4d, self.fia_lse_empty],
                )
                torch.npu.graph_task_update_end(us)
                ev.record(us)
        if record_done:
            self._record_fia_prev_done()

    def _update_tiled_sparse_fia_tasks(
        self,
        tasks: list[tuple[Any, Any, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
        ws: torch.Tensor,
        q_lens: list[int],
        kv_lens: list[int],
        *,
        wait_prev: bool = True,
        record_done: bool = True,
    ) -> None:
        us = self.fia_update_stream
        with torch.npu.stream(us):
            if wait_prev:
                self._wait_fia_prev_done(us)
            for handle, ev, q_4d, k_sp, v_sp, out_4d in tasks:
                torch.npu.graph_task_update_begin(us, handle)
                torch.ops.npu.npu_fused_infer_attention_score.out(
                    q_4d,
                    k_sp,
                    v_sp,
                    num_heads=self.n_q_per_kv,
                    num_key_value_heads=1,
                    input_layout="BSND",
                    scale=self.sm_scale,
                    actual_seq_lengths=q_lens,
                    actual_seq_lengths_kv=kv_lens,
                    atten_mask=self.fia_causal_mask,
                    sparse_mode=3,
                    workspace=ws,
                    out=[out_4d, self.fia_lse_empty],
                )
                torch.npu.graph_task_update_end(us)
                ev.record(us)
        if record_done:
            self._record_fia_prev_done()

    def _zero_dummy_states(self) -> None:
        self.gdn_ssm_states[:, self.dummy_slot].zero_()
        self.gdn_conv_states[:, self.dummy_slot].zero_()
        self.idx_k_tails[:, self.dummy_slot].zero_()
        self.ple_conv_state[self.dummy_slot].zero_()
        self.ple_tok_hist[self.dummy_slot].fill_(self.cfg.eos_token_id)
        self.k_caches[..., self.dummy_kv_page, :, :].zero_()
        self.v_caches[..., self.dummy_kv_page, :, :].zero_()
        self.idx_k_comp_caches[:, self.dummy_kv_page].zero_()
        torch.npu.synchronize()
        self._pipeline_sync.mark_device_drained()
        self._fia_has_prev = False
