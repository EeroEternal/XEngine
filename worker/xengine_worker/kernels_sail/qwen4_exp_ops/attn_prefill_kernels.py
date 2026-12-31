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


import triton
import triton.language as tl

@triton.jit
def _qwen4_paged_gqa_prefill_varlen_gated_kernel(
    q_ptr,
    gate_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_table_ptr,
    query_start_loc_ptr,
    positions_ptr,
    out_ptr,
    stride_bt_row,
    stride_kv_page,
    stride_kv_tok,
    N_Q_HEADS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    # Find seq_idx via binary/linear scan? We pass row_seq_ids directly via query_start_loc_ptr!
    seq_idx = tl.load(query_start_loc_ptr + row).to(tl.int64)
    pos = tl.load(positions_ptr + row).to(tl.int64)
    kv_len = pos + 1
    num_pages = (kv_len + PAGE_SIZE - 1) // PAGE_SIZE

    d = tl.arange(0, 256)
    p_offs = tl.arange(0, PAGE_SIZE)
    q = tl.load(q_ptr + (row * N_Q_HEADS + head) * 256 + d).to(tl.float32) * 0.0625
    m_i = -1.0e30
    l_i = 0.0
    acc = tl.zeros([256], dtype=tl.float32)

    for p_idx in range(0, num_pages):
        phys_page = tl.load(block_table_ptr + seq_idx * stride_bt_row + p_idx).to(tl.int64)
        tok_pos = p_idx * PAGE_SIZE + p_offs
        valid = tok_pos < kv_len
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
    g = tl.load(gate_ptr + (row * N_Q_HEADS + head) * 256 + d).to(tl.float32)
    out = (acc * inv_l) * tl.sigmoid(g)
    tl.store(out_ptr + (row * N_Q_HEADS + head) * 256 + d, out.to(tl.bfloat16))


@triton.jit
def _qwen4_paged_gqa_prefill_tiled_gated_kernel(
    q_ptr,
    gate_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_table_ptr,
    query_start_loc_ptr,
    positions_ptr,
    out_ptr,
    stride_bt_row,
    stride_kv_page,
    stride_kv_tok,
    N_Q_HEADS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    seq_idx = tl.program_id(0).to(tl.int64)
    q_blk = tl.program_id(1).to(tl.int64)
    head = tl.program_id(2).to(tl.int64)

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    m_start = q_start + q_blk * BLOCK_M
    if m_start >= q_end:
        return

    offs_m = tl.arange(0, BLOCK_M)
    rows = m_start + offs_m
    valid_m = rows < q_end
    d = tl.arange(0, 256)
    p_offs = tl.arange(0, PAGE_SIZE)

    q_pos = tl.load(positions_ptr + rows, mask=valid_m, other=0).to(tl.int64)
    max_q_pos = tl.max(tl.where(valid_m, q_pos, 0), axis=0)
    num_pages = (max_q_pos + 1 + PAGE_SIZE - 1) // PAGE_SIZE

    q = tl.load(
        q_ptr + (rows[:, None] * N_Q_HEADS + head) * 256 + d[None, :],
        mask=valid_m[:, None],
        other=0.0,
    )
    q_scaled = (q.to(tl.float32) * 0.0625).to(tl.bfloat16)

    m_i = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, 256], dtype=tl.float32)

    for p_idx in range(0, num_pages):
        phys_page = tl.load(block_table_ptr + seq_idx * stride_bt_row + p_idx).to(tl.int64)
        tok_pos = p_idx * PAGE_SIZE + p_offs
        k = tl.load(
            k_cache_ptr
            + phys_page * stride_kv_page
            + p_offs[:, None] * stride_kv_tok
            + d[None, :]
        )
        v = tl.load(
            v_cache_ptr
            + phys_page * stride_kv_page
            + p_offs[:, None] * stride_kv_tok
            + d[None, :]
        )
        scores = tl.dot(q_scaled, tl.trans(k))
        causal_mask = (tok_pos[None, :] <= q_pos[:, None]) & valid_m[:, None]
        scores = tl.where(causal_mask, scores, -1.0e30)
        m_ij = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.where(causal_mask, tl.exp(scores - m_new[:, None]), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    g = tl.load(
        gate_ptr + (rows[:, None] * N_Q_HEADS + head) * 256 + d[None, :],
        mask=valid_m[:, None],
        other=0.0,
    ).to(tl.float32)
    out = (acc * inv_l[:, None]) * tl.sigmoid(g)
    tl.store(
        out_ptr + (rows[:, None] * N_Q_HEADS + head) * 256 + d[None, :],
        out.to(tl.bfloat16),
        mask=valid_m[:, None],
    )


@triton.jit
def _qwen4_qsa_idx_tile_q_prefill_kernel(
    qkv_idx_ptr,
    idx_q_norm_w_ptr,
    cos_ptr,
    sin_ptr,
    query_start_loc_ptr,
    positions_ptr,
    tile_q_out_ptr,
    stride_qkv_row,
    max_q_blks,
    BLOCK_M: tl.constexpr,
    Q_IDX_OFF: tl.constexpr = 2048,
    USE_ROW_COS_SIN: tl.constexpr = False,
):
    """Compute mean normed+RoPE indexer Q [4, 128] per BLOCK_M prefill query tile."""
    seq_idx = tl.program_id(0).to(tl.int64)
    q_blk = tl.program_id(1).to(tl.int64)
    qh = tl.program_id(2).to(tl.int64)

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    m_start = q_start + q_blk * BLOCK_M
    if m_start >= q_end:
        return
    m_end = tl.minimum(m_start + BLOCK_M, q_end)
    cnt = m_end - m_start

    half_d = tl.arange(0, 32)
    d64 = tl.arange(0, 64)
    qw0 = 1.0 + tl.load(idx_q_norm_w_ptr + half_d).to(tl.float32)
    qw1 = 1.0 + tl.load(idx_q_norm_w_ptr + 32 + half_d).to(tl.float32)
    qw_hi = 1.0 + tl.load(idx_q_norm_w_ptr + 64 + d64).to(tl.float32)

    acc0 = tl.zeros([32], dtype=tl.float32)
    acc1 = tl.zeros([32], dtype=tl.float32)
    acc_hi = tl.zeros([64], dtype=tl.float32)
    for r in range(m_start, m_end):
        cos_idx = r if USE_ROW_COS_SIN else tl.load(positions_ptr + r).to(tl.int64)
        base = qkv_idx_ptr + r * stride_qkv_row + Q_IDX_OFF + qh * 128
        r0 = tl.load(base + half_d).to(tl.float32)
        r1 = tl.load(base + 32 + half_d).to(tl.float32)
        r_hi = tl.load(base + 64 + d64).to(tl.float32)
        ss = tl.sum(r0 * r0, axis=0) + tl.sum(r1 * r1, axis=0) + tl.sum(r_hi * r_hi, axis=0)
        inv_rms = tl.rsqrt(ss * (1.0 / 128.0) + 1.0e-6)
        q0 = r0 * inv_rms * qw0
        q1 = r1 * inv_rms * qw1
        q_hi = r_hi * inv_rms * qw_hi
        c0 = tl.load(cos_ptr + cos_idx * 64 + half_d).to(tl.float32)
        s0 = tl.load(sin_ptr + cos_idx * 64 + half_d).to(tl.float32)
        c1 = tl.load(cos_ptr + cos_idx * 64 + 32 + half_d).to(tl.float32)
        s1 = tl.load(sin_ptr + cos_idx * 64 + 32 + half_d).to(tl.float32)
        acc0 += q0 * c0 - q1 * s0
        acc1 += q1 * c1 + q0 * s1
        acc_hi += q_hi

    inv_cnt = 1.0 / cnt.to(tl.float32)
    tile_id = seq_idx * max_q_blks + q_blk
    dst = tile_q_out_ptr + (tile_id * 4 + qh) * 128
    tl.store(dst + half_d, (acc0 * inv_cnt).to(tl.bfloat16))
    tl.store(dst + 32 + half_d, (acc1 * inv_cnt).to(tl.bfloat16))
    tl.store(dst + 64 + d64, (acc_hi * inv_cnt).to(tl.bfloat16))


@triton.jit
def _qwen4_qsa_idx_score_prefill_tiles_kernel(
    tile_q_ptr,
    idx_k_comp_cache_ptr,
    block_table_ptr,
    query_start_loc_ptr,
    positions_ptr,
    scores_out_ptr,
    stride_bt_row,
    stride_comp_page,
    stride_comp_blk,
    stride_scores_row,
    max_q_blks,
    score_cols,
    BLOCK_M: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BUDGET: tl.constexpr,
):
    tile_id = tl.program_id(0).to(tl.int64)
    b_tile = tl.program_id(1).to(tl.int64)
    seq_idx = tile_id // max_q_blks
    q_blk = tile_id % max_q_blks

    b_offs = b_tile * BLOCK_B + tl.arange(0, BLOCK_B)
    in_cols = b_offs < score_cols

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    m_start = q_start + q_blk * BLOCK_M
    if m_start >= q_end:
        tl.store(
            scores_out_ptr + tile_id * stride_scores_row + b_offs,
            tl.full([BLOCK_B], -1.0e30, dtype=tl.float32),
            mask=in_cols,
        )
        return

    m_last = tl.minimum(m_start + BLOCK_M, q_end) - 1
    min_q_pos = tl.load(positions_ptr + m_start).to(tl.int64)
    max_q_pos = tl.load(positions_ptr + m_last).to(tl.int64)
    if max_q_pos < BUDGET:
        tl.store(
            scores_out_ptr + tile_id * stride_scores_row + b_offs,
            tl.full([BLOCK_B], -1.0e30, dtype=tl.float32),
            mask=in_cols,
        )
        return

    n_valid = (max_q_pos + 1) // 4
    valid = b_offs < n_valid
    safe_b = tl.where(valid, b_offs, 0)
    p_idx = safe_b // 4
    b_off = safe_b % 4
    phys_p = tl.load(block_table_ptr + seq_idx * stride_bt_row + p_idx).to(tl.int64)

    d128 = tl.arange(0, 128)
    k_comp = tl.load(
        idx_k_comp_cache_ptr
        + phys_p[:, None] * stride_comp_page
        + b_off[:, None] * stride_comp_blk
        + d128[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)

    q_base = tile_q_ptr + tile_id * (4 * 128)
    q0 = tl.load(q_base + d128).to(tl.float32)
    q1 = tl.load(q_base + 128 + d128).to(tl.float32)
    q2 = tl.load(q_base + 256 + d128).to(tl.float32)
    q3 = tl.load(q_base + 384 + d128).to(tl.float32)

    s = tl.maximum(tl.sum(k_comp * q0[None, :], axis=1), 0.0)
    s += tl.maximum(tl.sum(k_comp * q1[None, :], axis=1), 0.0)
    s += tl.maximum(tl.sum(k_comp * q2[None, :], axis=1), 0.0)
    s += tl.maximum(tl.sum(k_comp * q3[None, :], axis=1), 0.0)
    # Force current tile's own blocks into Top-512 so local causal window is 100% exact
    is_local_tile = valid & ((b_offs * 4 + 3) >= min_q_pos)
    s = tl.where(is_local_tile, 1.0e20, tl.where(valid, s, -1.0e30))
    tl.store(scores_out_ptr + tile_id * stride_scores_row + b_offs, s, mask=in_cols)


@triton.jit
def _qwen4_paged_gqa_prefill_sparse_tiled_gated_kernel(
    q_ptr,
    gate_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_table_ptr,
    tile_topk_blocks_ptr,
    query_start_loc_ptr,
    positions_ptr,
    out_ptr,
    stride_bt_row,
    stride_tb_row,
    stride_kv_page,
    stride_kv_tok,
    max_q_blks,
    N_Q_HEADS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    TOPK_BLOCKS: tl.constexpr,
    BUDGET: tl.constexpr,
):
    """Tiled Tensor-Core FlashAttention-2 QSA prefill with Block-4 Top-512 sparsity for pos >= BUDGET."""
    seq_idx = tl.program_id(0).to(tl.int64)
    q_blk = tl.program_id(1).to(tl.int64)
    head = tl.program_id(2).to(tl.int64)

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    m_start = q_start + q_blk * BLOCK_M
    if m_start >= q_end:
        return

    offs_m = tl.arange(0, BLOCK_M)
    rows = m_start + offs_m
    valid_m = rows < q_end
    d = tl.arange(0, 256)

    q_pos = tl.load(positions_ptr + rows, mask=valid_m, other=0).to(tl.int64)
    max_q_pos = tl.max(tl.where(valid_m, q_pos, 0), axis=0)

    q = tl.load(
        q_ptr + (rows[:, None] * N_Q_HEADS + head) * 256 + d[None, :],
        mask=valid_m[:, None],
        other=0.0,
    )
    q_scaled = (q.to(tl.float32) * 0.0625).to(tl.bfloat16)

    m_i = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, 256], dtype=tl.float32)

    if max_q_pos < BUDGET:
        p_offs = tl.arange(0, PAGE_SIZE)
        num_pages = (max_q_pos + 1 + PAGE_SIZE - 1) // PAGE_SIZE
        for p_idx in range(0, num_pages):
            phys_page = tl.load(block_table_ptr + seq_idx * stride_bt_row + p_idx).to(tl.int64)
            tok_pos = p_idx * PAGE_SIZE + p_offs
            k = tl.load(
                k_cache_ptr
                + phys_page * stride_kv_page
                + p_offs[:, None] * stride_kv_tok
                + d[None, :]
            )
            v = tl.load(
                v_cache_ptr
                + phys_page * stride_kv_page
                + p_offs[:, None] * stride_kv_tok
                + d[None, :]
            )
            scores = tl.dot(q_scaled, tl.trans(k))
            causal_mask = (tok_pos[None, :] <= q_pos[:, None]) & valid_m[:, None]
            scores = tl.where(causal_mask, scores, -1.0e30)
            m_ij = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(causal_mask, tl.exp(scores - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m_i = m_new
    else:
        tile_id = seq_idx * max_q_blks + q_blk
        tok16 = tl.arange(0, 16)
        blk_step = tok16 // 4
        in_blk = tok16 % 4
        for it in range(0, TOPK_BLOCKS // 4):
            k_base = it * 4
            b_ids = tl.load(
                tile_topk_blocks_ptr + tile_id * stride_tb_row + k_base + blk_step
            ).to(tl.int64)
            tok_pos = b_ids * 4 + in_blk
            p_idx16 = b_ids // 4
            p_off16 = (b_ids % 4) * 4 + in_blk
            phys_p16 = tl.load(block_table_ptr + seq_idx * stride_bt_row + p_idx16).to(tl.int64)
            k = tl.load(
                k_cache_ptr
                + phys_p16[:, None] * stride_kv_page
                + p_off16[:, None] * stride_kv_tok
                + d[None, :]
            )
            v = tl.load(
                v_cache_ptr
                + phys_p16[:, None] * stride_kv_page
                + p_off16[:, None] * stride_kv_tok
                + d[None, :]
            )
            scores = tl.dot(q_scaled, tl.trans(k))
            causal_mask = (tok_pos[None, :] <= q_pos[:, None]) & valid_m[:, None]
            scores = tl.where(causal_mask, scores, -1.0e30)
            m_ij = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(causal_mask, tl.exp(scores - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m_i = m_new

        # Trailing open-group tokens ((max_q_pos + 1) % 4 in 1..3)
        rem = (max_q_pos + 1) % 4
        if rem > 0:
            tail_start = (max_q_pos + 1) - rem
            p_last = tail_start // PAGE_SIZE
            tail_off = tail_start % PAGE_SIZE
            phys_last = tl.load(block_table_ptr + seq_idx * stride_bt_row + p_last).to(tl.int64)
            valid_t = tok16 < rem
            safe_off = tl.where(valid_t, tail_off + tok16, 0)
            tok_pos_t = tail_start + tok16
            k_t = tl.load(
                k_cache_ptr
                + phys_last * stride_kv_page
                + safe_off[:, None] * stride_kv_tok
                + d[None, :],
                mask=valid_t[:, None],
                other=0.0,
            )
            v_t = tl.load(
                v_cache_ptr
                + phys_last * stride_kv_page
                + safe_off[:, None] * stride_kv_tok
                + d[None, :],
                mask=valid_t[:, None],
                other=0.0,
            )
            scores_t = tl.dot(q_scaled, tl.trans(k_t))
            causal_t = (
                (tok_pos_t[None, :] <= q_pos[:, None]) & valid_m[:, None] & valid_t[None, :]
            )
            scores_t = tl.where(causal_t, scores_t, -1.0e30)
            m_ij = tl.max(scores_t, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.where(causal_t, tl.exp(scores_t - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_t)
            m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    g = tl.load(
        gate_ptr + (rows[:, None] * N_Q_HEADS + head) * 256 + d[None, :],
        mask=valid_m[:, None],
        other=0.0,
    ).to(tl.float32)
    out = (acc * inv_l[:, None]) * tl.sigmoid(g)
    tl.store(
        out_ptr + (rows[:, None] * N_Q_HEADS + head) * 256 + d[None, :],
        out.to(tl.bfloat16),
        mask=valid_m[:, None],
    )


@triton.jit
def _qwen4_paged_gqa_prefill_sparse_gqa_grouped_kernel(
    q_ptr,
    gate_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_table_ptr,
    tile_topk_blocks_ptr,
    query_start_loc_ptr,
    positions_ptr,
    out_ptr,
    stride_bt_row,
    stride_tb_row,
    stride_kv_page,
    stride_kv_tok,
    max_q_blks,
    N_Q_HEADS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BM_SUB: tl.constexpr,
    GH_REAL: tl.constexpr,
    GH_PAD: tl.constexpr,
    BN_BLKS: tl.constexpr,
    TOPK_BLOCKS: tl.constexpr,
    BUDGET: tl.constexpr,
    DENSE_ONLY: tl.constexpr = False,
    USE_EXP2: tl.constexpr = True,
):
    """GQA-grouped sparse/dense QSA prefill sharing each K/V load across GH_REAL Q heads.

    Packs ``(BM_SUB tokens) x (GH_PAD heads)`` Q-rows per CTA (64 for TP=4/8, 128 for TP=2
    GQA-8), deduplicates Block-4 top-k & page-table loads 4x, and uses hardware ``exp2``.
    """
    seq_idx = tl.program_id(0).to(tl.int64)
    q_sub_idx = tl.program_id(1).to(tl.int64)
    h_grp = tl.program_id(2).to(tl.int64)

    SUBS_PER_TILE: tl.constexpr = BLOCK_M // BM_SUB
    q_blk = q_sub_idx // SUBS_PER_TILE
    sub_id = q_sub_idx % SUBS_PER_TILE

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    m_start = q_start + q_blk * BLOCK_M + sub_id * BM_SUB
    if m_start >= q_end:
        return

    QM_ROWS: tl.constexpr = BM_SUB * GH_PAD
    qm_offs = tl.arange(0, QM_ROWS)
    m_local = qm_offs // GH_PAD
    h_local = qm_offs % GH_PAD
    rows = m_start + m_local
    heads = h_grp * GH_REAL + h_local
    valid_m = (rows < q_end) & (h_local < GH_REAL) & (heads < N_Q_HEADS)
    d = tl.arange(0, 256)

    q_pos = tl.load(positions_ptr + rows, mask=valid_m, other=0).to(tl.int64)
    max_q_pos_sub = tl.max(tl.where(valid_m, q_pos, 0), axis=0)
    m_tile_last = tl.minimum(q_start + (q_blk + 1) * BLOCK_M, q_end) - 1
    max_q_pos_tile = tl.load(positions_ptr + m_tile_last).to(tl.int64)

    q = tl.load(
        q_ptr + (rows[:, None] * N_Q_HEADS + heads[:, None]) * 256 + d[None, :],
        mask=valid_m[:, None],
        other=0.0,
    )
    sm_scale: tl.constexpr = 0.0625 * 1.4426950408889634 if USE_EXP2 else 0.0625
    q_scaled = (q.to(tl.float32) * sm_scale).to(tl.bfloat16)

    m_i = tl.full([QM_ROWS], -1.0e30, dtype=tl.float32)
    l_i = tl.zeros([QM_ROWS], dtype=tl.float32)
    acc = tl.zeros([QM_ROWS, 256], dtype=tl.float32)

    if DENSE_ONLY or max_q_pos_tile < BUDGET:
        p_offs = tl.arange(0, PAGE_SIZE)
        num_pages = (max_q_pos_sub + 1 + PAGE_SIZE - 1) // PAGE_SIZE
        for p_idx in range(0, num_pages):
            phys_page = tl.load(block_table_ptr + seq_idx * stride_bt_row + p_idx).to(tl.int64)
            tok_pos = p_idx * PAGE_SIZE + p_offs
            k = tl.load(
                k_cache_ptr
                + phys_page * stride_kv_page
                + p_offs[:, None] * stride_kv_tok
                + d[None, :]
            )
            v = tl.load(
                v_cache_ptr
                + phys_page * stride_kv_page
                + p_offs[:, None] * stride_kv_tok
                + d[None, :]
            )
            scores = tl.dot(q_scaled, tl.trans(k))
            causal = (tok_pos[None, :] <= q_pos[:, None]) & valid_m[:, None]
            scores = tl.where(causal, scores, -1.0e30)
            m_ij = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            if USE_EXP2:
                alpha = tl.math.exp2(m_i - m_new)
                p = tl.where(causal, tl.math.exp2(scores - m_new[:, None]), 0.0)
            else:
                alpha = tl.exp(m_i - m_new)
                p = tl.where(causal, tl.exp(scores - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m_i = m_new
    else:
        tile_id = seq_idx * max_q_blks + q_blk
        BN_TOK: tl.constexpr = BN_BLKS * 4
        blk_offs = tl.arange(0, BN_BLKS)
        in_blk = tl.arange(0, 4)
        bt_base = block_table_ptr + seq_idx * stride_bt_row
        tb_base = tile_topk_blocks_ptr + tile_id * stride_tb_row
        for it in range(0, TOPK_BLOCKS // BN_BLKS):
            b_ids_blk = tl.load(tb_base + it * BN_BLKS + blk_offs).to(tl.int64)
            p_idx_blk = b_ids_blk // 4
            p_off_blk = (b_ids_blk % 4) * 4
            phys_blk = tl.load(bt_base + p_idx_blk).to(tl.int64)
            tok_pos = (b_ids_blk[:, None] * 4 + in_blk[None, :]).reshape([BN_TOK])
            row_ptrs = (
                phys_blk[:, None] * stride_kv_page
                + (p_off_blk[:, None] + in_blk[None, :]) * stride_kv_tok
            ).reshape([BN_TOK])
            k = tl.load(k_cache_ptr + row_ptrs[:, None] + d[None, :])
            v = tl.load(v_cache_ptr + row_ptrs[:, None] + d[None, :])
            scores = tl.dot(q_scaled, tl.trans(k))
            causal = (tok_pos[None, :] <= q_pos[:, None]) & valid_m[:, None]
            scores = tl.where(causal, scores, -1.0e30)
            m_ij = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            if USE_EXP2:
                alpha = tl.math.exp2(m_i - m_new)
                p = tl.where(causal, tl.math.exp2(scores - m_new[:, None]), 0.0)
            else:
                alpha = tl.exp(m_i - m_new)
                p = tl.where(causal, tl.exp(scores - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m_i = m_new

        rem = (max_q_pos_tile + 1) % 4
        if rem > 0:
            tok16 = tl.arange(0, 16)
            tail_start = (max_q_pos_tile + 1) - rem
            p_last = tail_start // PAGE_SIZE
            tail_off = tail_start % PAGE_SIZE
            phys_last = tl.load(block_table_ptr + seq_idx * stride_bt_row + p_last).to(tl.int64)
            valid_t = tok16 < rem
            safe_off = tl.where(valid_t, tail_off + tok16, 0)
            tok_pos_t = tail_start + tok16
            k_t = tl.load(
                k_cache_ptr
                + phys_last * stride_kv_page
                + safe_off[:, None] * stride_kv_tok
                + d[None, :],
                mask=valid_t[:, None],
                other=0.0,
            )
            v_t = tl.load(
                v_cache_ptr
                + phys_last * stride_kv_page
                + safe_off[:, None] * stride_kv_tok
                + d[None, :],
                mask=valid_t[:, None],
                other=0.0,
            )
            scores_t = tl.dot(q_scaled, tl.trans(k_t))
            causal_t = (
                (tok_pos_t[None, :] <= q_pos[:, None]) & valid_m[:, None] & valid_t[None, :]
            )
            scores_t = tl.where(causal_t, scores_t, -1.0e30)
            m_ij = tl.max(scores_t, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            if USE_EXP2:
                alpha = tl.math.exp2(m_i - m_new)
                p = tl.where(causal_t, tl.math.exp2(scores_t - m_new[:, None]), 0.0)
            else:
                alpha = tl.exp(m_i - m_new)
                p = tl.where(causal_t, tl.exp(scores_t - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_t)
            m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    g = tl.load(
        gate_ptr + (rows[:, None] * N_Q_HEADS + heads[:, None]) * 256 + d[None, :],
        mask=valid_m[:, None],
        other=0.0,
    ).to(tl.float32)
    out = (acc * inv_l[:, None]) * tl.sigmoid(g)
    tl.store(
        out_ptr + (rows[:, None] * N_Q_HEADS + heads[:, None]) * 256 + d[None, :],
        out.to(tl.bfloat16),
        mask=valid_m[:, None],
    )


@triton.jit
def _qwen4_qsa_idx_score_prefill_tc_grouped_kernel(
    tile_q_ptr,
    idx_k_comp_cache_ptr,
    block_table_ptr,
    query_start_loc_ptr,
    positions_ptr,
    scores_out_ptr,
    stride_bt_row,
    stride_comp_page,
    stride_comp_blk,
    stride_scores_row,
    max_q_blks,
    score_cols,
    BLOCK_M: tl.constexpr,
    TILES_PER_CTA: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BUDGET: tl.constexpr,
):
    """Tensor-Core grouped QSA prefill scorer: shares one compressed-K load across 32 Q-tiles."""
    seq_idx = tl.program_id(0).to(tl.int64)
    tg = tl.program_id(1).to(tl.int64)
    b_tile = tl.program_id(2).to(tl.int64)

    t_offs = tg * TILES_PER_CTA + tl.arange(0, TILES_PER_CTA)
    in_t = t_offs < max_q_blks
    b_offs = b_tile * BLOCK_B + tl.arange(0, BLOCK_B)
    in_cols = b_offs < score_cols
    tile_ids = seq_idx * max_q_blks + t_offs
    out_mask = in_t[:, None] & in_cols[None, :]

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    m_starts = q_start + t_offs * BLOCK_M
    valid_t = in_t & (m_starts < q_end)
    m_lasts = tl.minimum(m_starts + BLOCK_M, q_end) - 1
    safe_ml = tl.where(valid_t, m_lasts, q_start)
    safe_ms = tl.where(valid_t, m_starts, q_start)
    max_q_pos = tl.load(positions_ptr + safe_ml, mask=valid_t, other=0).to(tl.int64)
    min_q_pos = tl.load(positions_ptr + safe_ms, mask=valid_t, other=0).to(tl.int64)
    active_t = valid_t & (max_q_pos >= BUDGET)

    group_max_pos = tl.max(tl.where(active_t, max_q_pos, 0), axis=0)
    group_n_valid = (group_max_pos + 1) // 4
    if group_max_pos < BUDGET or b_tile * BLOCK_B >= group_n_valid:
        tl.store(
            scores_out_ptr + tile_ids[:, None] * stride_scores_row + b_offs[None, :],
            tl.full([TILES_PER_CTA, BLOCK_B], -1.0e30, dtype=tl.float32),
            mask=out_mask,
        )
        return

    valid_b = (b_offs < group_n_valid) & in_cols
    safe_b = tl.where(valid_b, b_offs, 0)
    p_idx = safe_b // 4
    b_off = safe_b % 4
    phys_p = tl.load(block_table_ptr + seq_idx * stride_bt_row + p_idx).to(tl.int64)

    d128 = tl.arange(0, 128)
    k_comp = tl.load(
        idx_k_comp_cache_ptr
        + phys_p[:, None] * stride_comp_page
        + b_off[:, None] * stride_comp_blk
        + d128[None, :],
        mask=valid_b[:, None],
        other=0.0,
    )

    acc = tl.zeros([TILES_PER_CTA, BLOCK_B], dtype=tl.float32)
    for h in tl.static_range(0, 4):
        qh = tl.load(
            tile_q_ptr + (tile_ids[:, None] * 4 + h) * 128 + d128[None, :],
            mask=active_t[:, None],
            other=0.0,
        )
        acc += tl.maximum(tl.dot(qh, tl.trans(k_comp)), 0.0)

    n_valid_t = (max_q_pos + 1) // 4
    in_bounds = active_t[:, None] & (b_offs[None, :] < n_valid_t[:, None]) & in_cols[None, :]
    is_local = in_bounds & ((b_offs[None, :] * 4 + 3) >= min_q_pos[:, None])
    s = tl.where(is_local, 1.0e20, tl.where(in_bounds, acc, -1.0e30))
    tl.store(
        scores_out_ptr + tile_ids[:, None] * stride_scores_row + b_offs[None, :],
        s,
        mask=out_mask,
    )


@triton.jit
def _qwen4_qsa_idx_score_hist_prefill_tiles_kernel(
    tile_q_ptr,
    idx_k_comp_cache_ptr,
    block_table_ptr,
    query_start_loc_ptr,
    positions_ptr,
    scores_out_ptr,
    hist_ptr,
    stride_bt_row,
    stride_comp_page,
    stride_comp_blk,
    stride_scores_row,
    max_q_blks,
    score_cols,
    BLOCK_M: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BUDGET: tl.constexpr,
    NUM_BINS: tl.constexpr,
    SHIFT: tl.constexpr,
):
    """Fused QSA prefill/verify Block-4 scorer + 12-bit radix histogram with zero-traffic early exit."""
    tile_id = tl.program_id(0).to(tl.int64)
    b_tile = tl.program_id(1).to(tl.int64)
    seq_idx = tile_id // max_q_blks
    q_blk = tile_id % max_q_blks

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    m_start = q_start + q_blk * BLOCK_M
    if m_start >= q_end:
        return

    m_last = tl.minimum(m_start + BLOCK_M, q_end) - 1
    max_q_pos = tl.load(positions_ptr + m_last).to(tl.int64)
    if max_q_pos < BUDGET:
        return

    n_valid = (max_q_pos + 1) // 4
    if b_tile * BLOCK_B >= n_valid:
        return

    min_q_pos = tl.load(positions_ptr + m_start).to(tl.int64)
    b_offs = b_tile * BLOCK_B + tl.arange(0, BLOCK_B)
    valid = (b_offs < n_valid) & (b_offs < score_cols)
    safe_b = tl.where(valid, b_offs, 0)
    p_idx = safe_b // 4
    b_off = safe_b % 4
    phys_p = tl.load(block_table_ptr + seq_idx * stride_bt_row + p_idx).to(tl.int64)

    d128 = tl.arange(0, 128)
    k_comp = tl.load(
        idx_k_comp_cache_ptr
        + phys_p[:, None] * stride_comp_page
        + b_off[:, None] * stride_comp_blk
        + d128[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)

    q_base = tile_q_ptr + tile_id * (4 * 128)
    q0 = tl.load(q_base + d128).to(tl.float32)
    q1 = tl.load(q_base + 128 + d128).to(tl.float32)
    q2 = tl.load(q_base + 256 + d128).to(tl.float32)
    q3 = tl.load(q_base + 384 + d128).to(tl.float32)

    s = tl.maximum(tl.sum(k_comp * q0[None, :], axis=1), 0.0)
    s += tl.maximum(tl.sum(k_comp * q1[None, :], axis=1), 0.0)
    s += tl.maximum(tl.sum(k_comp * q2[None, :], axis=1), 0.0)
    s += tl.maximum(tl.sum(k_comp * q3[None, :], axis=1), 0.0)
    is_local_tile = valid & ((b_offs * 4 + 3) >= min_q_pos)
    s = tl.where(is_local_tile, 1.0e20, s)

    tl.store(scores_out_ptr + tile_id * stride_scores_row + b_offs, s, mask=valid)
    u = s.to(tl.uint32, bitcast=True)
    bins = ((u >> SHIFT) & (NUM_BINS - 1)).to(tl.int32)
    tl.atomic_add(hist_ptr + tile_id * NUM_BINS + bins, 1, mask=valid & (bins > 0))


@triton.jit
def _qwen4_qsa_idx_radix_thresh_prefill_kernel(
    hist_ptr,
    query_start_loc_ptr,
    positions_ptr,
    meta_ptr,
    max_q_blks,
    BLOCK_M: tl.constexpr,
    BUDGET: tl.constexpr,
    TOPK: tl.constexpr,
    NUM_BINS: tl.constexpr,
):
    """Single-CTA per-tile radix threshold finder + inline histogram reset."""
    tile_id = tl.program_id(0).to(tl.int64)
    bin_ids = tl.arange(0, NUM_BINS)
    h = tl.load(hist_ptr + tile_id * NUM_BINS + bin_ids)
    tl.store(hist_ptr + tile_id * NUM_BINS + bin_ids, tl.zeros([NUM_BINS], dtype=tl.int32))

    seq_idx = tile_id // max_q_blks
    q_blk = tile_id % max_q_blks
    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    m_start = q_start + q_blk * BLOCK_M
    if m_start >= q_end:
        tl.store(meta_ptr + tile_id * 4 + 0, 0)
        tl.store(meta_ptr + tile_id * 4 + 1, 0)
        tl.store(meta_ptr + tile_id * 4 + 2, 0)
        tl.store(meta_ptr + tile_id * 4 + 3, 0)
        return

    m_last = tl.minimum(m_start + BLOCK_M, q_end) - 1
    max_q_pos = tl.load(positions_ptr + m_last).to(tl.int64)
    if max_q_pos < BUDGET:
        tl.store(meta_ptr + tile_id * 4 + 0, 0)
        tl.store(meta_ptr + tile_id * 4 + 1, 0)
        tl.store(meta_ptr + tile_id * 4 + 2, 0)
        tl.store(meta_ptr + tile_id * 4 + 3, 0)
        return

    n_valid = ((max_q_pos + 1) // 4).to(tl.int32)
    pos_total = tl.sum(h, axis=0)
    h = tl.where(bin_ids == 0, tl.maximum(n_valid - pos_total, 0), h)

    total = tl.sum(h, axis=0)
    pref = tl.cumsum(h, axis=0)
    suf_inc = total - pref + h
    suf_exc = total - pref

    cand = tl.where(suf_inc >= TOPK, bin_ids, -1)
    b_thresh = tl.maximum(tl.max(cand, axis=0), 0)
    n_gt = tl.sum(tl.where(bin_ids == b_thresh, suf_exc, 0), axis=0)

    tl.store(meta_ptr + tile_id * 4 + 0, b_thresh)
    tl.store(meta_ptr + tile_id * 4 + 1, n_gt)
    tl.store(meta_ptr + tile_id * 4 + 2, 0)
    tl.store(meta_ptr + tile_id * 4 + 3, 0)


@triton.jit
def _qwen4_qsa_idx_radix_gather_prefill_kernel(
    scores_ptr,
    query_start_loc_ptr,
    positions_ptr,
    meta_ptr,
    out_idx_ptr,
    stride_s_row,
    stride_o_row,
    max_q_blks,
    score_cols,
    BLOCK_M: tl.constexpr,
    BUDGET: tl.constexpr,
    TOPK: tl.constexpr,
    NUM_BINS: tl.constexpr,
    SHIFT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Parallel early-exit gather of Top-K compressed block indices per prefill/verify tile."""
    tile_id = tl.program_id(0).to(tl.int64)
    chunk_tile = tl.program_id(1).to(tl.int64)
    seq_idx = tile_id // max_q_blks
    q_blk = tile_id % max_q_blks

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    m_start = q_start + q_blk * BLOCK_M
    if m_start >= q_end:
        return

    m_last = tl.minimum(m_start + BLOCK_M, q_end) - 1
    max_q_pos = tl.load(positions_ptr + m_last).to(tl.int64)
    if max_q_pos < BUDGET:
        return

    n_valid = (max_q_pos + 1) // 4
    if chunk_tile * BLOCK >= n_valid:
        return

    offs = chunk_tile * BLOCK + tl.arange(0, BLOCK)
    mask = (offs < n_valid) & (offs < score_cols)
    b_thresh = tl.load(meta_ptr + tile_id * 4 + 0)
    n_gt = tl.load(meta_ptr + tile_id * 4 + 1)
    n_eq_need = TOPK - n_gt

    s = tl.load(scores_ptr + tile_id * stride_s_row + offs, mask=mask, other=-1.0e30)
    u = s.to(tl.uint32, bitcast=True)
    is_valid = mask & (s >= 0.0)
    b = tl.where(is_valid, ((u >> SHIFT) & (NUM_BINS - 1)).to(tl.int32), -1)

    is_gt = is_valid & (b > b_thresh)
    cnt_gt = tl.sum(is_gt.to(tl.int32))
    if cnt_gt > 0:
        base_gt = tl.atomic_add(meta_ptr + tile_id * 4 + 2, cnt_gt)
        pos_gt = base_gt + tl.cumsum(is_gt.to(tl.int32), axis=0) - 1
        tl.store(
            out_idx_ptr + tile_id * stride_o_row + pos_gt,
            offs.to(tl.int32),
            mask=is_gt & (pos_gt < TOPK),
        )

    is_eq = is_valid & (b == b_thresh)
    cnt_eq = tl.sum(is_eq.to(tl.int32))
    if cnt_eq > 0:
        base_eq = tl.atomic_add(meta_ptr + tile_id * 4 + 3, cnt_eq)
        if base_eq < n_eq_need:
            pos_eq = base_eq + tl.cumsum(is_eq.to(tl.int32), axis=0) - 1
            store_m = is_eq & (pos_eq < n_eq_need)
            tl.store(
                out_idx_ptr + tile_id * stride_o_row + n_gt + pos_eq,
                offs.to(tl.int32),
                mask=store_m,
            )


@triton.jit
def _qwen4_paged_gqa_verify_sparse_grouped_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_table_ptr,
    tile_topk_blocks_ptr,
    query_start_loc_ptr,
    positions_ptr,
    partial_out_ptr,
    partial_lse_ptr,
    stride_bt_row,
    stride_tb_row,
    stride_kv_page,
    stride_kv_tok,
    N_Q_HEADS: tl.constexpr,
    VERIFY_W: tl.constexpr,
    M_TILE: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    TOPK_BLOCKS: tl.constexpr,
    BUDGET: tl.constexpr,
    DENSE_ONLY: tl.constexpr,
    BN_TOK: tl.constexpr = 16,
):
    """GQA-grouped Split-K verify attention: packs (W tokens x N_Q_HEADS) into one Tensor Core tile."""
    seq_idx = tl.program_id(0).to(tl.int64)
    split_id = tl.program_id(1).to(tl.int64)

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    if q_start >= q_end:
        return

    m_offs = tl.arange(0, M_TILE)
    tok_rel = m_offs // N_Q_HEADS
    head_id = m_offs % N_Q_HEADS
    row_idx = q_start + tok_rel
    valid_m = (tok_rel < VERIFY_W) & (row_idx < q_end)
    safe_row = tl.where(valid_m, row_idx, q_start)

    d = tl.arange(0, 256)
    q_pos = tl.load(positions_ptr + safe_row, mask=valid_m, other=0).to(tl.int64)
    max_q_pos = tl.max(tl.where(valid_m, q_pos, 0), axis=0)

    q_bf16 = tl.load(
        q_ptr + (safe_row[:, None] * N_Q_HEADS + head_id[:, None]) * 256 + d[None, :],
        mask=valid_m[:, None],
        other=0.0,
    )
    q_scaled = (q_bf16.to(tl.float32) * (0.0625 * 1.4426950408889634)).to(tl.bfloat16)
    lse_slot = (safe_row * N_Q_HEADS + head_id) * NUM_SPLITS + split_id
    out_ptrs = partial_out_ptr + lse_slot[:, None] * 256 + d[None, :]

    m_i = tl.full([M_TILE], -1.0e30, dtype=tl.float32)
    l_i = tl.zeros([M_TILE], dtype=tl.float32)
    acc = tl.zeros([M_TILE, 256], dtype=tl.float32)

    if DENSE_ONLY or max_q_pos < BUDGET:
        p_offs = tl.arange(0, PAGE_SIZE)
        num_pages = (max_q_pos + 1 + PAGE_SIZE - 1) // PAGE_SIZE
        pages_per_split = (num_pages + NUM_SPLITS - 1) // NUM_SPLITS
        p_start = split_id * pages_per_split
        p_end = tl.minimum(num_pages, p_start + pages_per_split)
        if p_start >= p_end:
            tl.store(
                partial_lse_ptr + lse_slot,
                tl.full([M_TILE], -1.0e30, dtype=tl.float32),
                mask=valid_m,
            )
            tl.store(out_ptrs, tl.zeros([M_TILE, 256], dtype=tl.float32), mask=valid_m[:, None])
            return
        for p_idx in range(p_start, p_end):
            phys_page = tl.load(block_table_ptr + seq_idx * stride_bt_row + p_idx).to(tl.int64)
            tok_pos = p_idx * PAGE_SIZE + p_offs
            k = tl.load(
                k_cache_ptr
                + phys_page * stride_kv_page
                + p_offs[:, None] * stride_kv_tok
                + d[None, :]
            )
            v = tl.load(
                v_cache_ptr
                + phys_page * stride_kv_page
                + p_offs[:, None] * stride_kv_tok
                + d[None, :]
            )
            scores = tl.dot(q_scaled, tl.trans(k))
            causal_mask = (tok_pos[None, :] <= q_pos[:, None]) & valid_m[:, None]
            scores = tl.where(causal_mask, scores, -1.0e30)
            m_ij = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.where(causal_mask, tl.math.exp2(scores - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m_i = m_new
    else:
        blks_per_split: tl.constexpr = TOPK_BLOCKS // NUM_SPLITS
        blks_per_iter: tl.constexpr = BN_TOK // 4
        k_start = split_id * blks_per_split
        tok_n = tl.arange(0, BN_TOK)
        blk_step = tok_n // 4
        in_blk = tok_n % 4
        for it in range(0, blks_per_split // blks_per_iter):
            k_base = k_start + it * blks_per_iter
            b_ids = tl.load(
                tile_topk_blocks_ptr + seq_idx * stride_tb_row + k_base + blk_step
            ).to(tl.int64)
            tok_pos = b_ids * 4 + in_blk
            p_idx_n = b_ids // 4
            p_off_n = (b_ids % 4) * 4 + in_blk
            phys_p_n = tl.load(block_table_ptr + seq_idx * stride_bt_row + p_idx_n).to(tl.int64)
            k = tl.load(
                k_cache_ptr
                + phys_p_n[:, None] * stride_kv_page
                + p_off_n[:, None] * stride_kv_tok
                + d[None, :]
            )
            v = tl.load(
                v_cache_ptr
                + phys_p_n[:, None] * stride_kv_page
                + p_off_n[:, None] * stride_kv_tok
                + d[None, :]
            )
            scores = tl.dot(q_scaled, tl.trans(k))
            causal_mask = (tok_pos[None, :] <= q_pos[:, None]) & valid_m[:, None]
            scores = tl.where(causal_mask, scores, -1.0e30)
            m_ij = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.where(causal_mask, tl.math.exp2(scores - m_new[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m_i = m_new

        if split_id == 0:
            rem = (max_q_pos + 1) % 4
            if rem > 0:
                tail_start = (max_q_pos + 1) - rem
                p_last = tail_start // PAGE_SIZE
                tail_off = tail_start % PAGE_SIZE
                phys_last = tl.load(block_table_ptr + seq_idx * stride_bt_row + p_last).to(
                    tl.int64
                )
                tok16 = tl.arange(0, 16)
                valid_t = tok16 < rem
                safe_off = tl.where(valid_t, tail_off + tok16, 0)
                tok_pos_t = tail_start + tok16
                k_t = tl.load(
                    k_cache_ptr
                    + phys_last * stride_kv_page
                    + safe_off[:, None] * stride_kv_tok
                    + d[None, :],
                    mask=valid_t[:, None],
                    other=0.0,
                )
                v_t = tl.load(
                    v_cache_ptr
                    + phys_last * stride_kv_page
                    + safe_off[:, None] * stride_kv_tok
                    + d[None, :],
                    mask=valid_t[:, None],
                    other=0.0,
                )
                scores_t = tl.dot(q_scaled, tl.trans(k_t))
                causal_t = (
                    (tok_pos_t[None, :] <= q_pos[:, None]) & valid_m[:, None] & valid_t[None, :]
                )
                scores_t = tl.where(causal_t, scores_t, -1.0e30)
                m_ij = tl.max(scores_t, axis=1)
                m_new = tl.maximum(m_i, m_ij)
                alpha = tl.math.exp2(m_i - m_new)
                p = tl.where(causal_t, tl.math.exp2(scores_t - m_new[:, None]), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_t)
                m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    tl.store(out_ptrs, acc * inv_l[:, None], mask=valid_m[:, None])
    tl.store(
        partial_lse_ptr + lse_slot,
        tl.where(l_i > 0.0, m_i * 0.6931471805599453 + tl.log(l_i), -1.0e30),
        mask=valid_m,
    )


@triton.jit
def _qwen4_paged_gqa_verify_reduce_gated_kernel(
    partial_out_ptr,
    partial_lse_ptr,
    gate_ptr,
    query_start_loc_ptr,
    out_ptr,
    num_seqs,
    N_Q_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
):
    """Split-K LSE reduce + sigmoid gate for padded/ragged verify CUDA Graphs."""
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    d = tl.arange(0, 256)
    out_base = out_ptr + (row * N_Q_HEADS + head) * 256
    active_rows = tl.load(query_start_loc_ptr + num_seqs).to(tl.int64)
    if row >= active_rows:
        tl.store(out_base + d, tl.zeros([256], dtype=tl.bfloat16))
        return

    s_offs = tl.arange(0, NUM_SPLITS)
    lse_base = (row * N_Q_HEADS + head) * NUM_SPLITS
    lses = tl.load(partial_lse_ptr + lse_base + s_offs)
    m = tl.max(lses, axis=0)
    w = tl.where(lses > -1.0e20, tl.exp(lses - m), 0.0)
    w_sum = tl.sum(w, axis=0)

    acc = tl.zeros([256], dtype=tl.float32)
    for s in tl.static_range(0, NUM_SPLITS):
        lse_s = tl.load(partial_lse_ptr + lse_base + s)
        ws = tl.where(lse_s > -1.0e20, tl.exp(lse_s - m) / tl.maximum(w_sum, 1.0e-30), 0.0)
        p_out = tl.load(partial_out_ptr + (lse_base + s) * 256 + d)
        acc += ws * p_out

    g = tl.load(gate_ptr + (row * N_Q_HEADS + head) * 256 + d).to(tl.float32)
    tl.store(out_base + d, (acc * tl.sigmoid(g)).to(tl.bfloat16))

