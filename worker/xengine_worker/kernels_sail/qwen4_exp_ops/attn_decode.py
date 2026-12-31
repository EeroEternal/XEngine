# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""SAIL / PPU-ZW810E Triton & PyTorch kernels for Qwen3.8-Flash-Next (`qwen4_exp`).

Covers:
- Zero-centered RMSNorm & grouped zero-centered RMSNorm (`1.0 + weight`)
- Gated Residual (Hyper-Connections) pre-mix and post-injection
- Gated DeltaNet (`linear_attention`, 2 K-heads / 6 V-heads per TP=8 rank,
  head_dim=128, conv_k=4, sigmoid output gate)
- Per-Layer Embedding (PLE) dilated depthwise conv1d (`k=4, dilation=3, state_len=9`)
- Qwen Sparse Attention (QSA): partial RoPE (rotary_dim=64), paged GQA (3 Q / 1 KV
  per TP=8 rank, head_dim=256), sigmoid output gate, and block-4 top-512 QSA indexer
- BF16 512-expert Top-10 MoE + sigmoid-gated shared expert (`inter_local=80` at TP=8)
"""

from __future__ import annotations


import torch
import triton
import triton.language as tl

from xengine_worker.kernels_sail.qwen4_exp_ops.attn_idx_and_sparse_kernels import (
    _qwen4_attn_prologue_kernel,
    _qwen4_attn_prologue_with_idx_decode_kernel,
    _qwen4_paged_gqa_decode_sparse_splitk_grouped_kernel,
    _qwen4_paged_gqa_decode_sparse_splitk_kernel,
    _qwen4_qsa_idx_compress_and_tile_q_verify_kernel,
    _qwen4_qsa_idx_compress_prefill_kernel,
    _qwen4_qsa_idx_radix_gather_kernel,
    _qwen4_qsa_idx_radix_thresh_kernel,
    _qwen4_qsa_idx_score_decode_kernel,
    _qwen4_qsa_idx_score_hist_decode_kernel,
)

def qwen4_attn_prologue_with_idx_decode(
    qkv_idx: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    idx_q_norm_w: torch.Tensor,
    idx_k_norm_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    req_slots: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    idx_k_comp_cache: torch.Tensor,
    idx_k_raw_tail: torch.Tensor,
    *,
    num_active_rows: int,
    q_out: torch.Tensor,
    gate_out: torch.Tensor,
    idx_q_out: torch.Tensor,
    write_idx_q: bool = False,
    page_size: int = 16,
    eps: float = 1e-6,
    n_q_heads: int = 3,
    rope_positions: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = qkv_idx.shape[0]
    n_items = (n_q_heads + 6) if write_idx_q else (n_q_heads + 2)
    eff_rope_positions = positions if rope_positions is None else rope_positions
    _qwen4_attn_prologue_with_idx_decode_kernel[(rows, n_items)](
        qkv_idx,
        q_norm_w,
        k_norm_w,
        idx_q_norm_w,
        idx_k_norm_w,
        cos,
        sin,
        positions,
        eff_rope_positions,
        req_slots,
        slot_mapping,
        q_out,
        gate_out,
        k_cache,
        v_cache,
        idx_k_comp_cache,
        idx_k_raw_tail,
        idx_q_out,
        qkv_idx.stride(0),
        k_cache.stride(0),
        k_cache.stride(1),
        idx_k_comp_cache.stride(0),
        idx_k_comp_cache.stride(1),
        idx_k_raw_tail.stride(0),
        eps,
        num_active_rows,
        N_Q_HEADS=n_q_heads,
        PAGE_SIZE=page_size,
        num_warps=4,
    )
    return q_out[:rows], gate_out[:rows], idx_q_out[:rows]


def qwen4_qsa_idx_compress_prefill(
    qkv_idx: torch.Tensor,
    idx_k_norm_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    req_slots: torch.Tensor,
    block_table: torch.Tensor,
    idx_k_comp_cache: torch.Tensor,
    idx_k_raw_tail: torch.Tensor,
    *,
    num_seqs: int,
    max_seq_len: int,
    eps: float = 1e-6,
    n_q_heads: int = 3,
    use_row_cos_sin: bool = False,
    rope_positions: torch.Tensor | None = None,
    idx_q_norm_w: torch.Tensor | None = None,
    tile_q_out: torch.Tensor | None = None,
) -> bool:
    max_blks = max(1, (max_seq_len + 3) // 4 + 1)
    has_rope_pos = rope_positions is not None
    q_idx_off = n_q_heads * 512 + 512
    k_idx_off = q_idx_off + 512
    if (
        idx_q_norm_w is not None
        and tile_q_out is not None
        and max_seq_len <= 32
        and num_seqs <= tile_q_out.shape[0]
    ):
        _qwen4_qsa_idx_compress_and_tile_q_verify_kernel[(num_seqs, 4 + max_blks)](
            qkv_idx,
            idx_k_norm_w,
            idx_q_norm_w,
            cos,
            sin,
            query_start_loc,
            positions,
            rope_positions if rope_positions is not None else positions,
            req_slots,
            block_table,
            idx_k_comp_cache,
            idx_k_raw_tail,
            tile_q_out,
            qkv_idx.stride(0),
            block_table.stride(0),
            idx_k_comp_cache.stride(0),
            idx_k_comp_cache.stride(1),
            idx_k_raw_tail.stride(0),
            eps,
            Q_IDX_OFF=q_idx_off,
            K_IDX_OFF=k_idx_off,
            USE_ROW_COS_SIN=use_row_cos_sin,
            HAS_ROPE_POS=has_rope_pos,
            num_warps=4,
        )
        return True
    _qwen4_qsa_idx_compress_prefill_kernel[(num_seqs, max_blks)](
        qkv_idx,
        idx_k_norm_w,
        cos,
        sin,
        query_start_loc,
        positions,
        rope_positions if rope_positions is not None else positions,
        req_slots,
        block_table,
        idx_k_comp_cache,
        idx_k_raw_tail,
        qkv_idx.stride(0),
        block_table.stride(0),
        idx_k_comp_cache.stride(0),
        idx_k_comp_cache.stride(1),
        idx_k_raw_tail.stride(0),
        eps,
        K_IDX_OFF=k_idx_off,
        USE_ROW_COS_SIN=use_row_cos_sin,
        HAS_ROPE_POS=has_rope_pos,
        num_warps=4,
    )
    return False


def qwen4_paged_gqa_decode_sparse_gated(
    q: torch.Tensor,
    gate: torch.Tensor,
    idx_q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    idx_k_comp_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    num_active_rows: int,
    max_seq_len: int,
    scores_buf: torch.Tensor,
    partial_out_buf: torch.Tensor,
    partial_lse_buf: torch.Tensor,
    out_buf: torch.Tensor,
    hist_buf: torch.Tensor | None = None,
    meta_buf: torch.Tensor | None = None,
    topk_buf: torch.Tensor | None = None,
    topk_blocks: int = 512,
    budget: int = 2048,
    num_splits: int = 8,
    page_size: int = 16,
    n_q_heads: int = 3,
) -> torch.Tensor:
    rows = q.shape[0]
    score_cols = max(topk_blocks, triton.cdiv(max(1, max_seq_len // 4), 64) * 64)
    score_cols = min(score_cols, scores_buf.shape[1])
    if (
        hist_buf is not None
        and meta_buf is not None
        and topk_buf is not None
        and hist_buf.shape[1] == 4096
        and topk_buf.shape[1] >= topk_blocks
    ):
        _qwen4_qsa_idx_score_hist_decode_kernel[(rows, triton.cdiv(score_cols, 64))](
            idx_q,
            idx_k_comp_cache,
            block_table,
            seq_lens,
            scores_buf,
            hist_buf,
            block_table.stride(0),
            idx_k_comp_cache.stride(0),
            idx_k_comp_cache.stride(1),
            scores_buf.stride(0),
            num_active_rows,
            score_cols,
            NUM_BINS=4096,
            SHIFT=19,
            BLOCK_B=64,
            num_warps=4,
        )
        _qwen4_qsa_idx_radix_thresh_kernel[(rows,)](
            hist_buf,
            seq_lens,
            meta_buf,
            num_active_rows,
            TOPK=topk_blocks,
            NUM_BINS=4096,
            num_warps=8,
        )
        topk_idx = topk_buf[:rows, :topk_blocks]
        _qwen4_qsa_idx_radix_gather_kernel[(rows, triton.cdiv(score_cols, 1024))](
            scores_buf,
            seq_lens,
            meta_buf,
            topk_idx,
            scores_buf.stride(0),
            topk_idx.stride(0),
            num_active_rows,
            score_cols,
            TOPK=topk_blocks,
            NUM_BINS=4096,
            SHIFT=19,
            BLOCK=1024,
            num_warps=4,
        )
    else:
        _qwen4_qsa_idx_score_decode_kernel[(rows, triton.cdiv(score_cols, 64))](
            idx_q,
            idx_k_comp_cache,
            block_table,
            seq_lens,
            scores_buf,
            block_table.stride(0),
            idx_k_comp_cache.stride(0),
            idx_k_comp_cache.stride(1),
            scores_buf.stride(0),
            num_active_rows,
            score_cols,
            BLOCK_B=64,
            num_warps=4,
        )
        topk_idx = torch.topk(
            scores_buf[:rows, :score_cols], k=topk_blocks, dim=-1, sorted=False
        ).indices.to(torch.int32)
    if n_q_heads >= 2 and page_size == 16 and rows >= 2 and topk_blocks % (num_splits * 4) == 0:
        bn_tok = 32 if topk_blocks % (num_splits * 8) == 0 else 16
        _qwen4_paged_gqa_decode_sparse_splitk_grouped_kernel[
            (rows, triton.cdiv(n_q_heads, 16), num_splits)
        ](
            q,
            k_cache,
            v_cache,
            block_table,
            topk_idx,
            seq_lens,
            partial_out_buf,
            partial_lse_buf,
            block_table.stride(0),
            topk_idx.stride(0),
            k_cache.stride(0),
            k_cache.stride(1),
            num_active_rows,
            N_Q_HEADS=n_q_heads,
            NUM_SPLITS=num_splits,
            PAGE_SIZE=page_size,
            TOPK_BLOCKS=topk_blocks,
            BUDGET=budget,
            BN_TOK=bn_tok,
            num_warps=4,
            num_stages=2,
        )
    else:
        _qwen4_paged_gqa_decode_sparse_splitk_kernel[(rows, n_q_heads, num_splits)](
            q,
            k_cache,
            v_cache,
            block_table,
            topk_idx,
            seq_lens,
            partial_out_buf,
            partial_lse_buf,
            block_table.stride(0),
            topk_idx.stride(0),
            k_cache.stride(0),
            k_cache.stride(1),
            num_active_rows,
            N_Q_HEADS=n_q_heads,
            NUM_SPLITS=num_splits,
            PAGE_SIZE=page_size,
            TOPK_BLOCKS=topk_blocks,
            BUDGET=budget,
            num_warps=4,
        )
    _qwen4_paged_gqa_decode_reduce_gated_kernel[(rows, n_q_heads)](
        partial_out_buf,
        partial_lse_buf,
        gate,
        out_buf,
        num_active_rows,
        N_Q_HEADS=n_q_heads,
        NUM_SPLITS=num_splits,
        num_warps=4,
    )
    return out_buf[:rows]


def qwen4_attn_prologue(
    qkv: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    num_active_rows: int,
    q_out: torch.Tensor,
    gate_out: torch.Tensor,
    page_size: int = 16,
    eps: float = 1e-6,
    n_q_heads: int = 3,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = qkv.shape[0]
    _qwen4_attn_prologue_kernel[(rows, n_q_heads + 1)](
        qkv,
        q_norm_w,
        k_norm_w,
        cos,
        sin,
        positions,
        slot_mapping,
        q_out,
        gate_out,
        k_cache,
        v_cache,
        qkv.stride(0),
        k_cache.stride(0),
        k_cache.stride(1),
        eps,
        num_active_rows,
        N_Q_HEADS=n_q_heads,
        PAGE_SIZE=page_size,
        num_warps=4,
    )
    return q_out[:rows], gate_out[:rows]


@triton.jit
def _qwen4_paged_gqa_decode_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_table_ptr,
    seq_lens_ptr,
    partial_out_ptr,
    partial_lse_ptr,
    stride_bt_row,
    stride_kv_page,
    stride_kv_tok,
    num_active_rows,
    N_Q_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    split_id = tl.program_id(2).to(tl.int64)
    d = tl.arange(0, 256)
    p_offs = tl.arange(0, PAGE_SIZE)

    lse_slot = (row * N_Q_HEADS + head) * NUM_SPLITS + split_id
    out_base = partial_out_ptr + lse_slot * 256

    if row >= num_active_rows:
        tl.store(partial_lse_ptr + lse_slot, -1.0e30)
        tl.store(out_base + d, tl.zeros([256], dtype=tl.float32))
        return

    seq_len = tl.load(seq_lens_ptr + row).to(tl.int64)
    num_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE
    pages_per_split = (num_pages + NUM_SPLITS - 1) // NUM_SPLITS
    p_start = split_id * pages_per_split
    p_end = tl.minimum(num_pages, p_start + pages_per_split)
    if p_start >= p_end:
        tl.store(partial_lse_ptr + lse_slot, -1.0e30)
        tl.store(out_base + d, tl.zeros([256], dtype=tl.float32))
        return

    q = tl.load(q_ptr + (row * N_Q_HEADS + head) * 256 + d).to(tl.float32) * 0.0625
    m_i = -1.0e30
    l_i = 0.0
    acc = tl.zeros([256], dtype=tl.float32)

    for p_idx in range(p_start, p_end):
        phys_page = tl.load(block_table_ptr + row * stride_bt_row + p_idx).to(tl.int64)
        tok_pos = p_idx * PAGE_SIZE + p_offs
        valid = tok_pos < seq_len
        k_ptrs = (
            k_cache_ptr
            + phys_page * stride_kv_page
            + p_offs[:, None] * stride_kv_tok
            + d[None, :]
        )
        v_ptrs = (
            v_cache_ptr
            + phys_page * stride_kv_page
            + p_offs[:, None] * stride_kv_tok
            + d[None, :]
        )
        k = tl.load(k_ptrs, mask=valid[:, None], other=0.0).to(tl.float32)
        v = tl.load(v_ptrs, mask=valid[:, None], other=0.0).to(tl.float32)
        scores = tl.sum(k * q[None, :], axis=1)
        scores = tl.where(valid, scores, -1.0e30)
        m_ij = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(valid, tl.exp(scores - m_new), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    tl.store(out_base + d, acc * inv_l)
    tl.store(partial_lse_ptr + lse_slot, tl.where(l_i > 0.0, m_i + tl.log(l_i), -1.0e30))


@triton.jit
def _qwen4_paged_gqa_decode_reduce_gated_kernel(
    partial_out_ptr,
    partial_lse_ptr,
    gate_ptr,
    out_ptr,
    num_active_rows,
    N_Q_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    d = tl.arange(0, 256)
    out_base = out_ptr + (row * N_Q_HEADS + head) * 256
    if row >= num_active_rows:
        tl.store(out_base + d, tl.zeros([256], dtype=tl.bfloat16))
        return

    s_offs = tl.arange(0, NUM_SPLITS)
    lse_base = (row * N_Q_HEADS + head) * NUM_SPLITS
    lses = tl.load(partial_lse_ptr + lse_base + s_offs)
    m = tl.max(lses, axis=0)
    w = tl.where(lses > -1.0e20, tl.exp(lses - m), 0.0)
    w_sum = tl.sum(w, axis=0)
    w_norm = tl.where(w_sum > 0.0, w / w_sum, 0.0)

    acc = tl.zeros([256], dtype=tl.float32)
    for s in tl.static_range(0, NUM_SPLITS):
        lse_s = tl.load(partial_lse_ptr + lse_base + s)
        ws = tl.where(lse_s > -1.0e20, tl.exp(lse_s - m) / tl.maximum(w_sum, 1.0e-30), 0.0)
        p_out = tl.load(partial_out_ptr + (lse_base + s) * 256 + d)
        acc += ws * p_out
    _ = w_norm

    g = tl.load(gate_ptr + (row * N_Q_HEADS + head) * 256 + d).to(tl.float32)
    tl.store(out_base + d, (acc * tl.sigmoid(g)).to(tl.bfloat16))


@triton.jit
def _qwen4_paged_gqa_decode_gated_nosplit_kernel(
    q_ptr,
    gate_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_table_ptr,
    seq_lens_ptr,
    out_ptr,
    stride_bt_row,
    stride_kv_page,
    stride_kv_tok,
    num_active_rows,
    N_Q_HEADS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    """Single-pass fused GQA decode + sigmoid gate for high-batch decode (rows >= 64)."""
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    d = tl.arange(0, 256)
    out_base = out_ptr + (row * N_Q_HEADS + head) * 256
    if row >= num_active_rows:
        tl.store(out_base + d, tl.zeros([256], dtype=tl.bfloat16))
        return

    seq_len = tl.load(seq_lens_ptr + row).to(tl.int64)
    num_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE
    p_offs = tl.arange(0, PAGE_SIZE)

    q = tl.load(q_ptr + (row * N_Q_HEADS + head) * 256 + d).to(tl.float32) * 0.0625
    m_i = -1.0e30
    l_i = 0.0
    acc = tl.zeros([256], dtype=tl.float32)

    for p_idx in range(0, num_pages):
        phys_page = tl.load(block_table_ptr + row * stride_bt_row + p_idx).to(tl.int64)
        tok_pos = p_idx * PAGE_SIZE + p_offs
        valid = tok_pos < seq_len
        k = tl.load(
            k_cache_ptr
            + phys_page * stride_kv_page
            + p_offs[:, None] * stride_kv_tok
            + d[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)
        v = tl.load(
            v_cache_ptr
            + phys_page * stride_kv_page
            + p_offs[:, None] * stride_kv_tok
            + d[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)
        scores = tl.sum(k * q[None, :], axis=1)
        scores = tl.where(valid, scores, -1.0e30)
        m_ij = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(valid, tl.exp(scores - m_new), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    g = tl.load(gate_ptr + (row * N_Q_HEADS + head) * 256 + d).to(tl.float32)
    tl.store(out_base + d, ((acc * inv_l) * tl.sigmoid(g)).to(tl.bfloat16))


@triton.jit
def _qwen4_paged_gqa_decode_splitk_grouped_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_table_ptr,
    seq_lens_ptr,
    partial_out_ptr,
    partial_lse_ptr,
    stride_bt_row,
    stride_kv_page,
    stride_kv_tok,
    num_active_rows,
    N_Q_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    """GQA-grouped split-K decode sharing each K/V page load across up to 16 Q heads."""
    row = tl.program_id(0).to(tl.int64)
    h_grp = tl.program_id(1).to(tl.int64)
    split_id = tl.program_id(2).to(tl.int64)
    h_offs = h_grp * 16 + tl.arange(0, 16)
    h_valid = h_offs < N_Q_HEADS
    d = tl.arange(0, 256)
    p_offs = tl.arange(0, PAGE_SIZE)

    lse_slot = (row * N_Q_HEADS + h_offs) * NUM_SPLITS + split_id
    out_ptrs = partial_out_ptr + lse_slot[:, None] * 256 + d[None, :]

    if row >= num_active_rows:
        tl.store(partial_lse_ptr + lse_slot, tl.full([16], -1.0e30, dtype=tl.float32), mask=h_valid)
        tl.store(out_ptrs, tl.zeros([16, 256], dtype=tl.float32), mask=h_valid[:, None])
        return

    seq_len = tl.load(seq_lens_ptr + row).to(tl.int64)
    num_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE
    pages_per_split = (num_pages + NUM_SPLITS - 1) // NUM_SPLITS
    p_start = split_id * pages_per_split
    p_end = tl.minimum(num_pages, p_start + pages_per_split)
    if p_start >= p_end:
        tl.store(partial_lse_ptr + lse_slot, tl.full([16], -1.0e30, dtype=tl.float32), mask=h_valid)
        tl.store(out_ptrs, tl.zeros([16, 256], dtype=tl.float32), mask=h_valid[:, None])
        return

    q_bf16 = tl.load(
        q_ptr + (row * N_Q_HEADS + h_offs[:, None]) * 256 + d[None, :],
        mask=h_valid[:, None],
        other=0.0,
    )
    m_i = tl.full([16], -1.0e30, dtype=tl.float32)
    l_i = tl.zeros([16], dtype=tl.float32)
    acc = tl.zeros([16, 256], dtype=tl.float32)

    for p_idx in range(p_start, p_end):
        phys_page = tl.load(block_table_ptr + row * stride_bt_row + p_idx).to(tl.int64)
        tok_pos = p_idx * PAGE_SIZE + p_offs
        valid = tok_pos < seq_len
        k = tl.load(
            k_cache_ptr
            + phys_page * stride_kv_page
            + p_offs[:, None] * stride_kv_tok
            + d[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        v = tl.load(
            v_cache_ptr
            + phys_page * stride_kv_page
            + p_offs[:, None] * stride_kv_tok
            + d[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        scores = tl.dot(q_bf16, tl.trans(k)) * 0.0625
        scores = tl.where(valid[None, :], scores, -1.0e30)
        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(valid[None, :], tl.exp(scores - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    tl.store(out_ptrs, acc * inv_l[:, None], mask=h_valid[:, None])
    tl.store(
        partial_lse_ptr + lse_slot,
        tl.where(l_i > 0.0, m_i + tl.log(l_i), -1.0e30),
        mask=h_valid,
    )


@triton.jit
def _qwen4_paged_gqa_decode_gated_nosplit_grouped_kernel(
    q_ptr,
    gate_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_table_ptr,
    seq_lens_ptr,
    out_ptr,
    stride_bt_row,
    stride_kv_page,
    stride_kv_tok,
    num_active_rows,
    N_Q_HEADS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    """Single-pass GQA-grouped decode + sigmoid gate for high-batch TP<=4 decode."""
    row = tl.program_id(0).to(tl.int64)
    h_grp = tl.program_id(1).to(tl.int64)
    h_offs = h_grp * 16 + tl.arange(0, 16)
    h_valid = h_offs < N_Q_HEADS
    d = tl.arange(0, 256)
    out_ptrs = out_ptr + (row * N_Q_HEADS + h_offs[:, None]) * 256 + d[None, :]
    if row >= num_active_rows:
        tl.store(out_ptrs, tl.zeros([16, 256], dtype=tl.bfloat16), mask=h_valid[:, None])
        return

    seq_len = tl.load(seq_lens_ptr + row).to(tl.int64)
    num_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE
    p_offs = tl.arange(0, PAGE_SIZE)

    q_bf16 = tl.load(
        q_ptr + (row * N_Q_HEADS + h_offs[:, None]) * 256 + d[None, :],
        mask=h_valid[:, None],
        other=0.0,
    )
    m_i = tl.full([16], -1.0e30, dtype=tl.float32)
    l_i = tl.zeros([16], dtype=tl.float32)
    acc = tl.zeros([16, 256], dtype=tl.float32)

    for p_idx in range(0, num_pages):
        phys_page = tl.load(block_table_ptr + row * stride_bt_row + p_idx).to(tl.int64)
        tok_pos = p_idx * PAGE_SIZE + p_offs
        valid = tok_pos < seq_len
        k = tl.load(
            k_cache_ptr
            + phys_page * stride_kv_page
            + p_offs[:, None] * stride_kv_tok
            + d[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        v = tl.load(
            v_cache_ptr
            + phys_page * stride_kv_page
            + p_offs[:, None] * stride_kv_tok
            + d[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        scores = tl.dot(q_bf16, tl.trans(k)) * 0.0625
        scores = tl.where(valid[None, :], scores, -1.0e30)
        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(valid[None, :], tl.exp(scores - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    g = tl.load(
        gate_ptr + (row * N_Q_HEADS + h_offs[:, None]) * 256 + d[None, :],
        mask=h_valid[:, None],
        other=0.0,
    ).to(tl.float32)
    tl.store(out_ptrs, ((acc * inv_l[:, None]) * tl.sigmoid(g)).to(tl.bfloat16), mask=h_valid[:, None])


def qwen4_paged_gqa_decode_gated(
    q: torch.Tensor,
    gate: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    num_active_rows: int,
    partial_out_buf: torch.Tensor,
    partial_lse_buf: torch.Tensor,
    out_buf: torch.Tensor,
    num_splits: int = 8,
    page_size: int = 16,
    n_q_heads: int = 3,
) -> torch.Tensor:
    rows = q.shape[0]
    use_grouped = n_q_heads >= 4 and page_size == 16 and rows >= 2
    if rows >= 64:
        if use_grouped:
            _qwen4_paged_gqa_decode_gated_nosplit_grouped_kernel[
                (rows, triton.cdiv(n_q_heads, 16))
            ](
                q,
                gate,
                k_cache,
                v_cache,
                block_table,
                seq_lens,
                out_buf,
                block_table.stride(0),
                k_cache.stride(0),
                k_cache.stride(1),
                num_active_rows,
                N_Q_HEADS=n_q_heads,
                PAGE_SIZE=page_size,
                num_warps=4,
            )
            return out_buf[:rows]
        _qwen4_paged_gqa_decode_gated_nosplit_kernel[(rows, n_q_heads)](
            q,
            gate,
            k_cache,
            v_cache,
            block_table,
            seq_lens,
            out_buf,
            block_table.stride(0),
            k_cache.stride(0),
            k_cache.stride(1),
            num_active_rows,
            N_Q_HEADS=n_q_heads,
            PAGE_SIZE=page_size,
            num_warps=4,
        )
        return out_buf[:rows]
    if use_grouped:
        _qwen4_paged_gqa_decode_splitk_grouped_kernel[
            (rows, triton.cdiv(n_q_heads, 16), num_splits)
        ](
            q,
            k_cache,
            v_cache,
            block_table,
            seq_lens,
            partial_out_buf,
            partial_lse_buf,
            block_table.stride(0),
            k_cache.stride(0),
            k_cache.stride(1),
            num_active_rows,
            N_Q_HEADS=n_q_heads,
            NUM_SPLITS=num_splits,
            PAGE_SIZE=page_size,
            num_warps=4,
        )
    else:
        _qwen4_paged_gqa_decode_splitk_kernel[(rows, n_q_heads, num_splits)](
            q,
            k_cache,
            v_cache,
            block_table,
            seq_lens,
            partial_out_buf,
            partial_lse_buf,
            block_table.stride(0),
            k_cache.stride(0),
            k_cache.stride(1),
            num_active_rows,
            N_Q_HEADS=n_q_heads,
            NUM_SPLITS=num_splits,
            PAGE_SIZE=page_size,
            num_warps=4,
        )
    _qwen4_paged_gqa_decode_reduce_gated_kernel[(rows, n_q_heads)](
        partial_out_buf,
        partial_lse_buf,
        gate,
        out_buf,
        num_active_rows,
        N_Q_HEADS=n_q_heads,
        NUM_SPLITS=num_splits,
        num_warps=4,
    )
    return out_buf[:rows]


