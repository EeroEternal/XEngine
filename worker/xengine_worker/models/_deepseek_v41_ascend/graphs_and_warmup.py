# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""NPUGraph capture, bucket forwards, and Triton/SFA kernel warmup for DeepSeekV41AscendStepRunner."""

from __future__ import annotations

import torch
from xengine_worker.kernels_ascend import dsv41_ascend_ops as ascend_ops
from xengine_worker.shm_bridge import DECODE_GRAPH_BUCKETS

from xengine_worker.models._deepseek_v41_ascend.moe_blocks import _DeepSeekV41MoeBlocksMixin

class _DeepSeekV41GraphsWarmupMixin(_DeepSeekV41MoeBlocksMixin):
    def _run_decode_bucket_forward(
        self, bucket: int, parity: int, *, max_seq_len_bound: int = 128
    ) -> None:
        final_h = self._forward_backbone(
            rows=bucket,
            num_seqs=bucket,
            max_seq_len_bound=max_seq_len_bound,
            uniform_width=1,
            qsl_np=None,
        )
        logits = self._compute_lm_head(final_h, out=self.logits_buf[:bucket])
        if self.use_dp_attn:
            self.tp_comm.top2_argmax(
                logits,
                vocab_per_rank=self.vocab_per_rank,
                out_tokens=self.dp_out_tokens_local[parity],
                out_logprobs=self.dp_out_logprobs_local[parity],
                out_packed=self.dp_out_packed_local[parity],
            )
            self._dp_allgather_top2(bucket, parity)
        else:
            self.tp_comm.top2_argmax(
                logits,
                vocab_per_rank=self.vocab_per_rank,
                out_tokens=self.out_tokens_npu[parity],
                out_logprobs=self.out_logprobs_npu[parity],
            )

    def _run_verify_bucket_forward(
        self, bucket_seqs: int, width: int, parity: int, *, max_seq_len_bound: int = 512
    ) -> None:
        rows = bucket_seqs * width
        final_h = self._forward_backbone(
            rows=rows,
            num_seqs=bucket_seqs,
            max_seq_len_bound=max_seq_len_bound,
            uniform_width=width,
            qsl_np=None,
        )
        logits = self._compute_lm_head(final_h, out=self.logits_buf[:rows])
        if self.use_dp_attn:
            self.tp_comm.top2_argmax(
                logits,
                vocab_per_rank=self.vocab_per_rank,
                out_tokens=self.dp_out_tokens_local[parity],
                out_logprobs=self.dp_out_logprobs_local[parity],
                out_packed=self.dp_out_packed_local[parity],
            )
            self._dp_allgather_top2(rows, parity)
        else:
            self.tp_comm.top2_argmax(
                logits,
                vocab_per_rank=self.vocab_per_rank,
                out_tokens=self.out_tokens_npu[parity],
                out_logprobs=self.out_logprobs_npu[parity],
            )

    def _run_prefill_bucket_forward(
        self, pb: int, pw: int, parity: int, *, max_seq_len_bound: int = 512
    ) -> None:
        """Prefill NPUGraph forward computing LM head + Top-2 only on the `pb` sample rows."""
        rows = pb * pw
        final_h = self._forward_backbone(
            rows=rows,
            num_seqs=pb,
            max_seq_len_bound=max_seq_len_bound,
            uniform_width=pw,
            qsl_np=None,
        )
        sample_h = final_h.index_select(0, self._mixed_p_sample_npu[:pb])
        logits = self._compute_lm_head(sample_h, out=self.logits_buf[:pb])
        if self.use_dp_attn:
            self.tp_comm.top2_argmax(
                logits,
                vocab_per_rank=self.vocab_per_rank,
                out_tokens=self.dp_out_tokens_local[parity],
                out_logprobs=self.dp_out_logprobs_local[parity],
                out_packed=self.dp_out_packed_local[parity],
            )
            self._dp_allgather_top2(pb, parity)
        else:
            self.tp_comm.top2_argmax(
                logits,
                vocab_per_rank=self.vocab_per_rank,
                out_tokens=self.out_tokens_npu[parity],
                out_logprobs=self.out_logprobs_npu[parity],
            )

    def _run_mixed_bucket_forward(
        self,
        v_bucket: int,
        v_width: int,
        p_bucket: int,
        p_width: int,
        parity: int,
        *,
        max_seq_len_bound: int = 512,
    ) -> None:
        v_rows = v_bucket * v_width
        p_rows = p_bucket * p_width
        rows = v_rows + p_rows
        n_out = v_rows + p_bucket
        final_h = self._forward_backbone(
            rows=rows,
            num_seqs=v_bucket + p_bucket,
            max_seq_len_bound=max_seq_len_bound,
            uniform_width=0,
            qsl_np=None,
            mixed_spec=(v_bucket, v_width, p_bucket, p_width),
        )
        p_sample_h = final_h.index_select(0, self._mixed_p_sample_npu[:p_bucket])
        sample_h = torch.cat((final_h[:v_rows], p_sample_h), dim=0)
        logits = self._compute_lm_head(sample_h, out=self.logits_buf[:n_out])
        if self.use_dp_attn:
            self.tp_comm.top2_argmax(
                logits,
                vocab_per_rank=self.vocab_per_rank,
                out_tokens=self.dp_out_tokens_local[parity],
                out_logprobs=self.dp_out_logprobs_local[parity],
                out_packed=self.dp_out_packed_local[parity],
            )
            self._dp_allgather_top2(n_out, parity)
        else:
            self.tp_comm.top2_argmax(
                logits,
                vocab_per_rank=self.vocab_per_rank,
                out_tokens=self.out_tokens_npu[parity],
                out_logprobs=self.out_logprobs_npu[parity],
            )

    def _warmup_fp8_sfa_kernels(self) -> None:
        """Pre-warm CANN 9.2+ `npu_sparse_flash_attention` bucketed shapes for FP8 KV prefill."""
        if (
            not self._kv_fp8_enabled
            or self.device.type != "npu"
            or self.head_dim != 512
            or not ascend_ops._detect_soc_version().startswith("Ascend950")
        ):
            return
        import torch_npu

        if not hasattr(torch_npu, "npu_sparse_flash_attention"):
            return
        max_topk = 128 + self.index_topk
        q_max = min(self._local_max_r, 4096)
        row_shapes = tuple(r for r in (2048, 4096) if r <= q_max)
        if not row_shapes:
            return
        max_b_w = min(1280, int(self._mla_gather_kv_buf.shape[0]) // 64)
        if max_b_w < 64:
            return
        q_dummy = torch.zeros(
            (max(row_shapes), self.local_heads, self.head_dim),
            dtype=torch.bfloat16,
            device=self.device,
        )
        kv_dummy = self._mla_gather_kv_buf[: max_b_w * 64].view(max_b_w * 64, 1, self.head_dim)
        idx_dummy = torch.zeros(
            (max(row_shapes), 1, max_topk), dtype=torch.int32, device=self.device
        )
        for r_w in row_shapes:
            act_q = torch.tensor([r_w], dtype=torch.int32, device=self.device)
            buckets_w = (64, 256, 384, 768, 1280)
            for b_w in buckets_w:
                if b_w > max_b_w:
                    continue
                kv_rows = b_w * 64
                act_kv = torch.tensor([kv_rows], dtype=torch.int32, device=self.device)
                _ = torch_npu.npu_sparse_flash_attention(
                    query=q_dummy[:r_w],
                    key=kv_dummy[:kv_rows],
                    value=kv_dummy[:kv_rows],
                    sparse_indices=idx_dummy[:r_w],
                    scale_value=self.sm_scale,
                    sparse_block_size=1,
                    actual_seq_lengths_query=act_q,
                    actual_seq_lengths_kv=act_kv,
                    layout_query="TND",
                    layout_kv="TND",
                    sparse_mode=0,
                    attention_mode=2,
                    return_softmax_lse=True,
                )
        del q_dummy, idx_dummy
        torch.npu.synchronize(self.device)
        torch.npu.empty_cache()

    def _warmup_per_row_kv_gather_kernels(self) -> None:
        """Pre-warm all `(eff_copy, eff_write_valid, rpp)` specializations of `triton_per_row_swa_mla_kv_gather`.

        NPUGraph startup capture only exercises `uniform_width` sequence-shared steps, so without
        explicit startup warmup, the first ragged `1 <= rows <= 128` `eager:prefill` remainder chunk
        in each `rpp in (1, 4, 16, 32)` bucket would incur a ~100-130 ms Triton JIT compile on live TTFT.
        """
        if (
            self.device.type != "npu"
            or self.head_dim != 512
            or self._mla_gather_kv_buf is None
            or self.kv_arena.storage_offset() != 0
            or self._mla_gather_kv_buf.storage_offset() != 0
            or not ascend_ops._detect_soc_version().startswith("Ascend950")
        ):
            return
        from xengine_worker.kernels_ascend.triton_mhc import (
            is_triton_mhc_available,
            triton_per_row_swa_mla_kv_gather,
        )

        if not is_triton_mhc_available():
            return
        max_r = min(
            96,
            int(self._mla_gather_kv_buf.shape[0]) // 256,
            int(self._mla_per_row_valid_i8.numel()) // 256,
        )
        if max_r < 1:
            return
        swa_dummy = torch.zeros((max_r, 128), dtype=torch.int32, device=self.device)
        mla_dummy = torch.zeros((max_r, 256), dtype=torch.int32, device=self.device)
        # Cover all 4 rpp buckets (1: n<=224, 4: n<=1024, 16: n<=8192, 32: n>8192) across reachable flags.
        for r_w in (1, 4, 32, 96):
            if r_w > max_r:
                continue
            for copy_mla, write_valid in ((0, 0), (0, 1), (1, 1)):
                triton_per_row_swa_mla_kv_gather(
                    self.kv_arena,
                    swa_dummy[:r_w],
                    mla_dummy[:r_w],
                    self._mla_gather_kv_buf,
                    self._mla_per_row_valid_i8,
                    rows=r_w,
                    k_tot=256,
                    layer_swa_base=0,
                    mla_col_off=128,
                    copy_mla=copy_mla,
                    write_valid=write_valid,
                    kv_arena_scale=self.kv_arena_scale,
                )
        del swa_dummy, mla_dummy
        torch.npu.synchronize(self.device)
        torch.npu.empty_cache()

    def _capture_decode_graphs(self) -> None:
        """Capture full-40-layer `torch.npu.NPUGraph` across decode batch/context buckets."""
        capture_stream = torch.npu.Stream(device=self.device)
        graph_pool = torch.npu.graph_pool_handle()
        if self.has_mla_compressor:
            # Tiered NPUGraph capture for real weights (shared pool across all tiers/buckets!)
            tiers = [t for t in self.ascend_cfg.graph_tiers if t <= self.max_model_len]
            if not tiers:
                tiers = [self.max_model_len]
            self.decode_graph_tiers = tuple(tiers)
            max_b = (
                min(
                    max(1, (self.max_seqs + self.dp_size - 1) // self.dp_size),
                    int(self.bridge.superblock.max_decode_graph_seqs),
                )
                if self.use_dp_attn
                else self.max_graph_bucket
            )
            buckets = [b for b in (1, 2, 4, 8, 16, 32, 64, 128, 192, 256) if b <= max_b]
            if not buckets:
                buckets = [1]
            self._captured_buckets = tuple(buckets)
            # Use valid dummy indices for warmup/capture so Indexer/SWA stay in-bounds
            self.row_seq_ids_npu[: max(buckets)].copy_(
                torch.arange(max(buckets), dtype=torch.int64, device=self.device)
            )
            self.row_rel_pos_npu[: max(buckets)].zero_()
            self.positions_npu[: max(buckets)].fill_(1)
            for tier in self.decode_graph_tiers:
                for bucket in buckets:
                    with torch.npu.stream(capture_stream):
                        self._stage_mega_active_mask(pad_rows=bucket, parity=0)
                        self._run_decode_bucket_forward(bucket, 0, max_seq_len_bound=tier)
                    torch.npu.synchronize(self.device)
                    torch.npu.empty_cache()
                    graph = torch.npu.NPUGraph()
                    with torch.npu.graph(graph, pool=graph_pool, stream=capture_stream):
                        self._run_decode_bucket_forward(bucket, 0, max_seq_len_bound=tier)
                    self.decode_graphs_by_tier[(tier, bucket)] = graph

            if self.dspark_drafter is not None:
                width = self.num_spec_tokens + 1
                v_buckets = [
                    b
                    for b in (1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 48, 64)
                    if b <= max_b and b * width <= self._local_max_r
                ]
                self._captured_verify_buckets = tuple(v_buckets)
                for tier in self.decode_graph_tiers:
                    for vb in v_buckets:
                        v_rows = vb * width
                        self.row_seq_ids_npu[:v_rows].copy_(
                            torch.arange(vb, dtype=torch.int64, device=self.device)
                            .unsqueeze(1)
                            .expand(vb, width)
                            .reshape(-1)
                        )
                        self.row_rel_pos_npu[:v_rows].copy_(
                            torch.arange(width, dtype=torch.int64, device=self.device)
                            .unsqueeze(0)
                            .expand(vb, width)
                            .reshape(-1)
                        )
                        self.positions_npu[:v_rows].copy_(
                            (torch.arange(width, dtype=torch.int32, device=self.device) + 1)
                            .unsqueeze(0)
                            .expand(vb, width)
                            .reshape(-1)
                        )
                        with torch.npu.stream(capture_stream):
                            self._stage_mega_active_mask(pad_rows=v_rows, parity=0)
                            self._run_verify_bucket_forward(vb, width, 0, max_seq_len_bound=tier)
                        torch.npu.synchronize(self.device)
                        torch.npu.empty_cache()
                        vg = torch.npu.NPUGraph()
                        with torch.npu.graph(vg, pool=graph_pool, stream=capture_stream):
                            self._run_verify_bucket_forward(vb, width, 0, max_seq_len_bound=tier)
                        self.verify_graphs_by_tier[(tier, vb)] = vg

                if self._high_batch_verify_width > 0:
                    w_hi = self._high_batch_verify_width
                    dp_min_vb = max(
                        1, (self.spec_high_batch_threshold + self.dp_size - 1) // self.dp_size
                    )
                    hi_buckets = [
                        b
                        for b in v_buckets
                        if b >= min(8, dp_min_vb) and b * w_hi <= self._local_max_r
                    ]
                    hi_tiers = tuple(t for t in self.decode_graph_tiers if t <= 8192)
                    for tier in hi_tiers:
                        for vb in hi_buckets:
                            v_rows = vb * w_hi
                            self.row_seq_ids_npu[:v_rows].copy_(
                                torch.arange(vb, dtype=torch.int64, device=self.device)
                                .unsqueeze(1)
                                .expand(vb, w_hi)
                                .reshape(-1)
                            )
                            self.row_rel_pos_npu[:v_rows].copy_(
                                torch.arange(w_hi, dtype=torch.int64, device=self.device)
                                .unsqueeze(0)
                                .expand(vb, w_hi)
                                .reshape(-1)
                            )
                            self.positions_npu[:v_rows].copy_(
                                (torch.arange(w_hi, dtype=torch.int32, device=self.device) + 1)
                                .unsqueeze(0)
                                .expand(vb, w_hi)
                                .reshape(-1)
                            )
                            with torch.npu.stream(capture_stream):
                                self._stage_mega_active_mask(pad_rows=v_rows, parity=0)
                                self._run_verify_bucket_forward(vb, w_hi, 0, max_seq_len_bound=tier)
                            torch.npu.synchronize(self.device)
                            torch.npu.empty_cache()
                            vg_hi = torch.npu.NPUGraph()
                            with torch.npu.graph(vg_hi, pool=graph_pool, stream=capture_stream):
                                self._run_verify_bucket_forward(vb, w_hi, 0, max_seq_len_bound=tier)
                            self.verify_graphs_high_batch[(tier, vb)] = vg_hi

            # Capture short/medium prefill & mixed NPUGraph buckets (`tier=256/512`, w=128/256)
            # used by `_launch_dp2` when `use_dp_attn` is active.
            short_tiers = tuple(t for t in self.decode_graph_tiers if t in (256, 512))
            if short_tiers and self.use_dp_attn:
                max_m_chunk_graph = 512
                prefill_specs: list[tuple[int, int, int]] = []
                for ptier in short_tiers:
                    p_candidates = (
                        (
                            (1, 128),
                            (1, 168),
                            (1, 192),
                            (2, 128),
                            (1, 256),
                            (3, 128),
                            (4, 128),
                            (2, 256),
                            (5, 128),
                            (6, 128),
                            (6, 168),
                            (8, 128),
                            (4, 256),
                            (6, 192),
                            (8, 168),
                            (8, 192),
                            (6, 256),
                            (8, 256),
                        )
                        if ptier == 256
                        else (
                            (1, 128),
                            (2, 128),
                            (1, 256),
                            (3, 128),
                            (4, 128),
                            (2, 256),
                            (5, 128),
                            (6, 128),
                            (8, 128),
                            (4, 256),
                            (6, 256),
                            (8, 256),
                        )
                    )
                    for pb, pw in p_candidates:
                        p_rows_cand = pb * pw
                        m_chunk_cand = (p_rows_cand + self.tp_size - 1) // self.tp_size
                        # Cap captured prefill NPUGraph m_chunk <= 512 (avoiding t384/1024 workspace bloat and CANN 9.3 507015).
                        if (
                            pb <= max_b
                            and p_rows_cand <= self._local_max_r
                            and m_chunk_cand <= max_m_chunk_graph
                        ):
                            prefill_specs.append((ptier, pb, pw))
                self._captured_prefill_specs = tuple(
                    sorted(prefill_specs, key=lambda s: (s[0], s[1] * s[2], s[1]))
                )
                for ptier, pb, pw in self._captured_prefill_specs:
                    p_rows = pb * pw
                    self.row_seq_ids_npu[:p_rows].copy_(
                        torch.arange(pb, dtype=torch.int64, device=self.device)
                        .unsqueeze(1)
                        .expand(pb, pw)
                        .reshape(-1)
                    )
                    self.row_rel_pos_npu[:p_rows].copy_(
                        torch.arange(pw, dtype=torch.int64, device=self.device)
                        .unsqueeze(0)
                        .expand(pb, pw)
                        .reshape(-1)
                    )
                    self.positions_npu[:p_rows].copy_(
                        torch.arange(pw, dtype=torch.int32, device=self.device)
                        .unsqueeze(0)
                        .expand(pb, pw)
                        .reshape(-1)
                    )
                    self._mixed_p_sample_npu[:pb].copy_(
                        torch.arange(pb, dtype=torch.int64, device=self.device) * pw + (pw - 1)
                    )
                    with torch.npu.stream(capture_stream):
                        self._stage_mega_active_mask(pad_rows=p_rows, parity=0)
                        self._run_prefill_bucket_forward(pb, pw, 0, max_seq_len_bound=ptier)
                    torch.npu.synchronize(self.device)
                    torch.npu.empty_cache()
                    pg = torch.npu.NPUGraph()
                    with torch.npu.graph(pg, pool=graph_pool, stream=capture_stream):
                        self._run_prefill_bucket_forward(pb, pw, 0, max_seq_len_bound=ptier)
                    self.prefill_graphs_by_spec[(ptier, pb, pw)] = pg
                if self.dspark_drafter is not None:
                    v_w = self.num_spec_tokens + 1
                    mixed_specs: list[tuple[int, int, int, int]] = []
                    for mtier in short_tiers:
                        m_candidates = (
                            (
                                (1, 1, 128),
                                (2, 1, 128),
                                (4, 1, 128),
                                (5, 1, 128),
                                (6, 1, 128),
                                (8, 1, 128),
                                (12, 1, 128),
                                (16, 1, 128),
                                (24, 1, 128),
                                (32, 1, 128),
                                (4, 2, 128),
                                (5, 2, 128),
                                (6, 2, 128),
                                (8, 2, 128),
                            )
                            if mtier == 256
                            else (
                                (2, 1, 128),
                                (4, 1, 128),
                                (5, 1, 128),
                                (6, 1, 128),
                                (8, 1, 128),
                                (12, 1, 128),
                                (16, 1, 128),
                                (24, 1, 128),
                                (32, 1, 128),
                                (4, 2, 128),
                                (5, 2, 128),
                                (6, 2, 128),
                                (8, 2, 128),
                                (2, 1, 256),
                                (4, 1, 256),
                                (4, 2, 256),
                                (6, 1, 256),
                                (8, 1, 256),
                                (8, 2, 256),
                                (8, 4, 256),
                                (16, 1, 256),
                                (16, 2, 256),
                                (16, 4, 256),
                            )
                        )
                        for vb, pb, pw in m_candidates:
                            m_rows_cand = vb * v_w + pb * pw
                            m_chunk_cand = (m_rows_cand + self.tp_size - 1) // self.tp_size
                            if (
                                vb + pb <= max_b
                                and m_rows_cand <= self._local_max_r
                                and m_chunk_cand <= 512
                            ):
                                mixed_specs.append((mtier, vb, pb, pw))
                    self._captured_mixed_specs = tuple(
                        sorted(
                            mixed_specs,
                            key=lambda s: (s[0], s[1] * v_w + s[2] * s[3], s[1], s[2]),
                        )
                    )
                    for mtier, vb, pb, pw in self._captured_mixed_specs:
                        v_rows = vb * v_w
                        p_rows = pb * pw
                        m_rows = v_rows + p_rows
                        self.row_seq_ids_npu[:v_rows].copy_(
                            torch.arange(vb, dtype=torch.int64, device=self.device)
                            .unsqueeze(1)
                            .expand(vb, v_w)
                            .reshape(-1)
                        )
                        self.row_seq_ids_npu[v_rows:m_rows].copy_(
                            (torch.arange(pb, dtype=torch.int64, device=self.device) + vb)
                            .unsqueeze(1)
                            .expand(pb, pw)
                            .reshape(-1)
                        )
                        self.row_rel_pos_npu[:v_rows].copy_(
                            torch.arange(v_w, dtype=torch.int64, device=self.device)
                            .unsqueeze(0)
                            .expand(vb, v_w)
                            .reshape(-1)
                        )
                        self.row_rel_pos_npu[v_rows:m_rows].copy_(
                            torch.arange(pw, dtype=torch.int64, device=self.device)
                            .unsqueeze(0)
                            .expand(pb, pw)
                            .reshape(-1)
                        )
                        self.positions_npu[:v_rows].copy_(
                            (torch.arange(v_w, dtype=torch.int32, device=self.device) + 1)
                            .unsqueeze(0)
                            .expand(vb, v_w)
                            .reshape(-1)
                        )
                        self.positions_npu[v_rows:m_rows].copy_(
                            torch.arange(pw, dtype=torch.int32, device=self.device)
                            .unsqueeze(0)
                            .expand(pb, pw)
                            .reshape(-1)
                        )
                        self._mixed_p_sample_npu[:pb].copy_(
                            torch.arange(pb, dtype=torch.int64, device=self.device) * pw
                            + (v_rows + pw - 1)
                        )
                        with torch.npu.stream(capture_stream):
                            self._stage_mega_active_mask(pad_rows=m_rows, parity=0)
                            self._run_mixed_bucket_forward(
                                vb, v_w, pb, pw, 0, max_seq_len_bound=mtier
                            )
                        torch.npu.synchronize(self.device)
                        torch.npu.empty_cache()
                        mg = torch.npu.NPUGraph()
                        with torch.npu.graph(mg, pool=graph_pool, stream=capture_stream):
                            self._run_mixed_bucket_forward(
                                vb, v_w, pb, pw, 0, max_seq_len_bound=mtier
                            )
                        self.mixed_graphs_by_spec[(mtier, vb, pb, pw)] = mg
            if self.dspark_drafter is not None:
                self.dspark_drafter.capture_graphs(graph_pool, capture_stream)

            torch.npu.synchronize(self.device)
            # Clear dummy state written during graph warmup/capture
            self.kv_arena.view(torch.uint8).zero_()
            if self.kv_arena_scale is not None:
                self.kv_arena_scale.fill_(1.0)
            for t in self.indexer_k_cache:
                t.zero_()
            if self.comp_even_state is not None:
                self.comp_even_state.zero_()
            self._last_mega_mask_key = None
            return

        buckets = [b for b in DECODE_GRAPH_BUCKETS if b <= self.max_graph_bucket]
        if not buckets:
            buckets = [1]
        for bucket in buckets:
            with torch.npu.stream(capture_stream):
                # Warmup on capture stream (required before HCCL-inside-NPUGraph capture)
                self._stage_mega_active_mask(pad_rows=bucket, parity=0)
                self._run_decode_bucket_forward(bucket, 0)
            torch.npu.synchronize(self.device)
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=capture_stream):
                self._run_decode_bucket_forward(bucket, 0)
            self.decode_graphs[bucket] = graph
        torch.npu.synchronize(self.device)
