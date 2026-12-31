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
def _qwen4_attn_prologue_kernel(
    qkv_ptr,
    q_norm_w_ptr,
    k_norm_w_ptr,
    cos_ptr,
    sin_ptr,
    positions_ptr,
    slot_mapping_ptr,
    q_out_ptr,
    gate_out_ptr,
    k_cache_ptr,
    v_cache_ptr,
    stride_qkv_row,
    stride_kv_page,
    stride_kv_tok,
    eps,
    num_active_rows,
    N_Q_HEADS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    # qkv row (2048): [0:1536] Q+gate (3 heads * 512), [1536:1792] K (256), [1792:2048] V (256)
    row = tl.program_id(0).to(tl.int64)
    item = tl.program_id(1).to(tl.int64)
    if row >= num_active_rows:
        return

    pos = tl.load(positions_ptr + row).to(tl.int64)
    d = tl.arange(0, 256)
    half_d = tl.arange(0, 32)

    if item < N_Q_HEADS:
        base = qkv_ptr + row * stride_qkv_row + item * 512
        q = tl.load(base + d).to(tl.float32)
        g = tl.load(base + 256 + d)
        qw = tl.load(q_norm_w_ptr + d).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(q * q, axis=0) * (1.0 / 256.0) + eps)
        q = q * inv_rms * (1.0 + qw)

        out_base = q_out_ptr + row * (N_Q_HEADS * 256) + item * 256
        tl.store(out_base + d, q.to(tl.bfloat16))
        tl.store(gate_out_ptr + row * (N_Q_HEADS * 256) + item * 256 + d, g)

        # Apply partial RoPE (rotary_dim=64, rotate_half on [0:32], [32:64])
        q0 = tl.load(out_base + half_d).to(tl.float32)
        q1 = tl.load(out_base + 32 + half_d).to(tl.float32)
        c0 = tl.load(cos_ptr + pos * 64 + half_d).to(tl.float32)
        s0 = tl.load(sin_ptr + pos * 64 + half_d).to(tl.float32)
        c1 = tl.load(cos_ptr + pos * 64 + 32 + half_d).to(tl.float32)
        s1 = tl.load(sin_ptr + pos * 64 + 32 + half_d).to(tl.float32)
        tl.store(out_base + half_d, (q0 * c0 - q1 * s0).to(tl.bfloat16))
        tl.store(out_base + 32 + half_d, (q1 * c1 + q0 * s1).to(tl.bfloat16))
    else:
        kv_slot = tl.load(slot_mapping_ptr + row).to(tl.int64)
        if kv_slot < 0:
            return
        page_id = kv_slot // PAGE_SIZE
        page_off = kv_slot % PAGE_SIZE
        k_base = qkv_ptr + row * stride_qkv_row + N_Q_HEADS * 512
        v_base = k_base + 256

        k = tl.load(k_base + d).to(tl.float32)
        kw = tl.load(k_norm_w_ptr + d).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(k * k, axis=0) * (1.0 / 256.0) + eps)
        k = k * inv_rms * (1.0 + kw)

        k_dst = k_cache_ptr + page_id * stride_kv_page + page_off * stride_kv_tok
        v_dst = v_cache_ptr + page_id * stride_kv_page + page_off * stride_kv_tok
        tl.store(k_dst + d, k.to(tl.bfloat16))
        tl.store(v_dst + d, tl.load(v_base + d))

        k0 = tl.load(k_dst + half_d).to(tl.float32)
        k1 = tl.load(k_dst + 32 + half_d).to(tl.float32)
        c0 = tl.load(cos_ptr + pos * 64 + half_d).to(tl.float32)
        s0 = tl.load(sin_ptr + pos * 64 + half_d).to(tl.float32)
        c1 = tl.load(cos_ptr + pos * 64 + 32 + half_d).to(tl.float32)
        s1 = tl.load(sin_ptr + pos * 64 + 32 + half_d).to(tl.float32)
        tl.store(k_dst + half_d, (k0 * c0 - k1 * s0).to(tl.bfloat16))
        tl.store(k_dst + 32 + half_d, (k1 * c1 + k0 * s1).to(tl.bfloat16))


@triton.jit
def _qwen4_attn_prologue_with_idx_decode_kernel(
    qkv_idx_ptr,
    q_norm_w_ptr,
    k_norm_w_ptr,
    idx_q_norm_w_ptr,
    idx_k_norm_w_ptr,
    cos_ptr,
    sin_ptr,
    positions_ptr,
    rope_positions_ptr,
    req_slots_ptr,
    slot_mapping_ptr,
    q_out_ptr,
    gate_out_ptr,
    k_cache_ptr,
    v_cache_ptr,
    idx_k_comp_cache_ptr,
    idx_k_raw_tail_ptr,
    idx_q_out_ptr,
    stride_qkv_row,
    stride_kv_page,
    stride_kv_tok,
    stride_comp_page,
    stride_comp_blk,
    stride_tail_seq,
    eps,
    num_active_rows,
    N_Q_HEADS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
):
    # qkv_idx row (2688):
    #   [0:1536] Q+gate (3*512), [1536:1792] K (256), [1792:2048] V (256),
    #   [2048:2560] q_idx (4*128), [2560:2688] k_idx (128)
    row = tl.program_id(0).to(tl.int64)
    item = tl.program_id(1).to(tl.int64)
    if row >= num_active_rows:
        return

    pos = tl.load(positions_ptr + row).to(tl.int64)
    rope_pos = tl.load(rope_positions_ptr + row).to(tl.int64)
    half_d = tl.arange(0, 32)

    if item < N_Q_HEADS:
        d = tl.arange(0, 256)
        base = qkv_idx_ptr + row * stride_qkv_row + item * 512
        q = tl.load(base + d).to(tl.float32)
        g = tl.load(base + 256 + d)
        qw = tl.load(q_norm_w_ptr + d).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(q * q, axis=0) * (1.0 / 256.0) + eps)
        q = q * inv_rms * (1.0 + qw)

        out_base = q_out_ptr + row * (N_Q_HEADS * 256) + item * 256
        tl.store(out_base + d, q.to(tl.bfloat16))
        tl.store(gate_out_ptr + row * (N_Q_HEADS * 256) + item * 256 + d, g)

        q0 = tl.load(out_base + half_d).to(tl.float32)
        q1 = tl.load(out_base + 32 + half_d).to(tl.float32)
        c0 = tl.load(cos_ptr + rope_pos * 64 + half_d).to(tl.float32)
        s0 = tl.load(sin_ptr + rope_pos * 64 + half_d).to(tl.float32)
        c1 = tl.load(cos_ptr + rope_pos * 64 + 32 + half_d).to(tl.float32)
        s1 = tl.load(sin_ptr + rope_pos * 64 + 32 + half_d).to(tl.float32)
        tl.store(out_base + half_d, (q0 * c0 - q1 * s0).to(tl.bfloat16))
        tl.store(out_base + 32 + half_d, (q1 * c1 + q0 * s1).to(tl.bfloat16))
    elif item == N_Q_HEADS:
        kv_slot = tl.load(slot_mapping_ptr + row).to(tl.int64)
        if kv_slot < 0:
            return
        d = tl.arange(0, 256)
        page_id = kv_slot // PAGE_SIZE
        page_off = kv_slot % PAGE_SIZE
        k_base = qkv_idx_ptr + row * stride_qkv_row + N_Q_HEADS * 512
        v_base = k_base + 256

        k = tl.load(k_base + d).to(tl.float32)
        kw = tl.load(k_norm_w_ptr + d).to(tl.float32)
        inv_rms = tl.rsqrt(tl.sum(k * k, axis=0) * (1.0 / 256.0) + eps)
        k = k * inv_rms * (1.0 + kw)

        k_dst = k_cache_ptr + page_id * stride_kv_page + page_off * stride_kv_tok
        v_dst = v_cache_ptr + page_id * stride_kv_page + page_off * stride_kv_tok
        tl.store(k_dst + d, k.to(tl.bfloat16))
        tl.store(v_dst + d, tl.load(v_base + d))

        k0 = tl.load(k_dst + half_d).to(tl.float32)
        k1 = tl.load(k_dst + 32 + half_d).to(tl.float32)
        c0 = tl.load(cos_ptr + rope_pos * 64 + half_d).to(tl.float32)
        s0 = tl.load(sin_ptr + rope_pos * 64 + half_d).to(tl.float32)
        c1 = tl.load(cos_ptr + rope_pos * 64 + 32 + half_d).to(tl.float32)
        s1 = tl.load(sin_ptr + rope_pos * 64 + 32 + half_d).to(tl.float32)
        tl.store(k_dst + half_d, (k0 * c0 - k1 * s0).to(tl.bfloat16))
        tl.store(k_dst + 32 + half_d, (k1 * c1 + k0 * s1).to(tl.bfloat16))
    elif item == N_Q_HEADS + 1:
        # Block-4 QSA indexer key cache maintenance (decode, 1 token per row)
        kv_slot = tl.load(slot_mapping_ptr + row).to(tl.int64)
        if kv_slot < 0:
            return
        d128 = tl.arange(0, 128)
        req_slot = tl.load(req_slots_ptr + row).to(tl.int64)
        K_IDX_OFF: tl.constexpr = N_Q_HEADS * 512 + 1024
        raw_base = qkv_idx_ptr + row * stride_qkv_row + K_IDX_OFF
        rem = pos % 4
        tail_base = idx_k_raw_tail_ptr + req_slot * stride_tail_seq
        if rem < 3:
            tl.store(tail_base + rem * 128 + d128, tl.load(raw_base + d128))
        else:
            # Register-only mean + GemmaRMSNorm + 64-dim partial RoPE (no global RAW hazard)
            d64 = tl.arange(0, 64)
            m0 = (
                tl.load(tail_base + half_d).to(tl.float32)
                + tl.load(tail_base + 128 + half_d).to(tl.float32)
                + tl.load(tail_base + 256 + half_d).to(tl.float32)
                + tl.load(raw_base + half_d).to(tl.float32)
            ) * 0.25
            m1 = (
                tl.load(tail_base + 32 + half_d).to(tl.float32)
                + tl.load(tail_base + 128 + 32 + half_d).to(tl.float32)
                + tl.load(tail_base + 256 + 32 + half_d).to(tl.float32)
                + tl.load(raw_base + 32 + half_d).to(tl.float32)
            ) * 0.25
            m_hi = (
                tl.load(tail_base + 64 + d64).to(tl.float32)
                + tl.load(tail_base + 128 + 64 + d64).to(tl.float32)
                + tl.load(tail_base + 256 + 64 + d64).to(tl.float32)
                + tl.load(raw_base + 64 + d64).to(tl.float32)
            ) * 0.25
            ss = (
                tl.sum(m0 * m0, axis=0)
                + tl.sum(m1 * m1, axis=0)
                + tl.sum(m_hi * m_hi, axis=0)
            )
            inv_rms = tl.rsqrt(ss * (1.0 / 128.0) + eps)
            k0 = m0 * inv_rms * (1.0 + tl.load(idx_k_norm_w_ptr + half_d).to(tl.float32))
            k1 = m1 * inv_rms * (1.0 + tl.load(idx_k_norm_w_ptr + 32 + half_d).to(tl.float32))
            k_hi = m_hi * inv_rms * (1.0 + tl.load(idx_k_norm_w_ptr + 64 + d64).to(tl.float32))

            first_pos = tl.maximum(rope_pos - 3, 0)
            c0 = tl.load(cos_ptr + first_pos * 64 + half_d).to(tl.float32)
            s0 = tl.load(sin_ptr + first_pos * 64 + half_d).to(tl.float32)
            c1 = tl.load(cos_ptr + first_pos * 64 + 32 + half_d).to(tl.float32)
            s1 = tl.load(sin_ptr + first_pos * 64 + 32 + half_d).to(tl.float32)

            page_id = kv_slot // PAGE_SIZE
            b_off = (kv_slot % PAGE_SIZE) // 4
            dst = idx_k_comp_cache_ptr + page_id * stride_comp_page + b_off * stride_comp_blk
            tl.store(dst + half_d, (k0 * c0 - k1 * s0).to(tl.bfloat16))
            tl.store(dst + 32 + half_d, (k1 * c1 + k0 * s1).to(tl.bfloat16))
            tl.store(dst + 64 + d64, k_hi.to(tl.bfloat16))
    else:
        # QSA indexer Q norm + 64-dim partial RoPE (items N_Q_HEADS+2..N_Q_HEADS+5 -> heads 0..3)
        qh = item - (N_Q_HEADS + 2)
        d64 = tl.arange(0, 64)
        Q_IDX_OFF: tl.constexpr = N_Q_HEADS * 512 + 512
        q_base = qkv_idx_ptr + row * stride_qkv_row + Q_IDX_OFF + qh * 128
        q0_raw = tl.load(q_base + half_d).to(tl.float32)
        q1_raw = tl.load(q_base + 32 + half_d).to(tl.float32)
        q_hi_raw = tl.load(q_base + 64 + d64).to(tl.float32)
        ss = (
            tl.sum(q0_raw * q0_raw, axis=0)
            + tl.sum(q1_raw * q1_raw, axis=0)
            + tl.sum(q_hi_raw * q_hi_raw, axis=0)
        )
        inv_rms = tl.rsqrt(ss * (1.0 / 128.0) + eps)
        q0 = q0_raw * inv_rms * (1.0 + tl.load(idx_q_norm_w_ptr + half_d).to(tl.float32))
        q1 = q1_raw * inv_rms * (1.0 + tl.load(idx_q_norm_w_ptr + 32 + half_d).to(tl.float32))
        q_hi = q_hi_raw * inv_rms * (1.0 + tl.load(idx_q_norm_w_ptr + 64 + d64).to(tl.float32))

        c0 = tl.load(cos_ptr + rope_pos * 64 + half_d).to(tl.float32)
        s0 = tl.load(sin_ptr + rope_pos * 64 + half_d).to(tl.float32)
        c1 = tl.load(cos_ptr + rope_pos * 64 + 32 + half_d).to(tl.float32)
        s1 = tl.load(sin_ptr + rope_pos * 64 + 32 + half_d).to(tl.float32)

        q_dst = idx_q_out_ptr + (row * 4 + qh) * 128
        tl.store(q_dst + half_d, (q0 * c0 - q1 * s0).to(tl.bfloat16))
        tl.store(q_dst + 32 + half_d, (q1 * c1 + q0 * s1).to(tl.bfloat16))
        tl.store(q_dst + 64 + d64, q_hi.to(tl.bfloat16))


@triton.jit
def _qwen4_qsa_idx_compress_prefill_kernel(
    qkv_idx_ptr,
    idx_k_norm_w_ptr,
    cos_ptr,
    sin_ptr,
    query_start_loc_ptr,
    positions_ptr,
    rope_positions_ptr,
    req_slots_ptr,
    block_table_ptr,
    idx_k_comp_cache_ptr,
    idx_k_raw_tail_ptr,
    stride_qkv_row,
    stride_bt_row,
    stride_comp_page,
    stride_comp_blk,
    stride_tail_seq,
    eps,
    K_IDX_OFF: tl.constexpr = 2560,
    USE_ROW_COS_SIN: tl.constexpr = False,
    HAS_ROPE_POS: tl.constexpr = False,
):
    seq_idx = tl.program_id(0).to(tl.int64)
    blk_slot = tl.program_id(1).to(tl.int64)

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    chunk_len = q_end - q_start
    if chunk_len <= 0:
        return

    start_pos = tl.load(positions_ptr + q_start).to(tl.int64)
    rope_delta = (
        tl.load(rope_positions_ptr + q_start).to(tl.int64) - start_pos if HAS_ROPE_POS else 0
    )
    end_pos = start_pos + chunk_len
    req_slot = tl.load(req_slots_ptr + q_start).to(tl.int64)

    first_comp_blk = start_pos // 4
    num_comp_blks = (end_pos // 4) - first_comp_blk
    if blk_slot >= num_comp_blks and blk_slot > 0:
        return

    d128 = tl.arange(0, 128)
    d64 = tl.arange(0, 64)
    half_d = tl.arange(0, 32)
    tail_base = idx_k_raw_tail_ptr + req_slot * stride_tail_seq

    if blk_slot < num_comp_blks:
        b = first_comp_blk + blk_slot
        b_pos = b * 4
        acc0 = tl.zeros([32], dtype=tl.float32)
        acc1 = tl.zeros([32], dtype=tl.float32)
        acc_hi = tl.zeros([64], dtype=tl.float32)
        for j in tl.static_range(0, 4):
            t_pos = b_pos + j
            if t_pos < start_pos:
                src = tail_base + j * 128
            else:
                src = qkv_idx_ptr + (q_start + (t_pos - start_pos)) * stride_qkv_row + K_IDX_OFF
            acc0 += tl.load(src + half_d).to(tl.float32)
            acc1 += tl.load(src + 32 + half_d).to(tl.float32)
            acc_hi += tl.load(src + 64 + d64).to(tl.float32)
        m0 = acc0 * 0.25
        m1 = acc1 * 0.25
        m_hi = acc_hi * 0.25
        ss = (
            tl.sum(m0 * m0, axis=0)
            + tl.sum(m1 * m1, axis=0)
            + tl.sum(m_hi * m_hi, axis=0)
        )
        inv_rms = tl.rsqrt(ss * (1.0 / 128.0) + eps)
        k0 = m0 * inv_rms * (1.0 + tl.load(idx_k_norm_w_ptr + half_d).to(tl.float32))
        k1 = m1 * inv_rms * (1.0 + tl.load(idx_k_norm_w_ptr + 32 + half_d).to(tl.float32))
        k_hi = m_hi * inv_rms * (1.0 + tl.load(idx_k_norm_w_ptr + 64 + d64).to(tl.float32))

        cos_idx = (
            tl.maximum(q_start, q_start + (b_pos - start_pos))
            if USE_ROW_COS_SIN
            else tl.maximum(0, b_pos + rope_delta)
        )
        c0 = tl.load(cos_ptr + cos_idx * 64 + half_d).to(tl.float32)
        s0 = tl.load(sin_ptr + cos_idx * 64 + half_d).to(tl.float32)
        c1 = tl.load(cos_ptr + cos_idx * 64 + 32 + half_d).to(tl.float32)
        s1 = tl.load(sin_ptr + cos_idx * 64 + 32 + half_d).to(tl.float32)

        p_idx = b // 4
        b_off = b % 4
        phys_page = tl.load(block_table_ptr + seq_idx * stride_bt_row + p_idx).to(tl.int64)
        dst = idx_k_comp_cache_ptr + phys_page * stride_comp_page + b_off * stride_comp_blk
        tl.store(dst + half_d, (k0 * c0 - k1 * s0).to(tl.bfloat16))
        tl.store(dst + 32 + half_d, (k1 * c1 + k0 * s1).to(tl.bfloat16))
        tl.store(dst + 64 + d64, k_hi.to(tl.bfloat16))

    # Only blk_slot == 0 touches idx_k_raw_tail (reads above, then writes trailing tokens here)
    if blk_slot == 0:
        rem = end_pos % 4
        tail_start = end_pos - rem
        for j in tl.static_range(0, 3):
            if j < rem:
                t_pos = tail_start + j
                if t_pos >= start_pos:
                    vec = tl.load(
                        qkv_idx_ptr
                        + (q_start + (t_pos - start_pos)) * stride_qkv_row
                        + K_IDX_OFF
                        + d128
                    )
                    tl.store(tail_base + j * 128 + d128, vec)


@triton.jit
def _qwen4_qsa_idx_compress_and_tile_q_verify_kernel(
    qkv_idx_ptr,
    idx_k_norm_w_ptr,
    idx_q_norm_w_ptr,
    cos_ptr,
    sin_ptr,
    query_start_loc_ptr,
    positions_ptr,
    rope_positions_ptr,
    req_slots_ptr,
    block_table_ptr,
    idx_k_comp_cache_ptr,
    idx_k_raw_tail_ptr,
    tile_q_out_ptr,
    stride_qkv_row,
    stride_bt_row,
    stride_comp_page,
    stride_comp_blk,
    stride_tail_seq,
    eps,
    Q_IDX_OFF: tl.constexpr = 2048,
    K_IDX_OFF: tl.constexpr = 2560,
    USE_ROW_COS_SIN: tl.constexpr = False,
    HAS_ROPE_POS: tl.constexpr = False,
):
    """Fused verify-step QSA indexer K-compress + mean tile-Q norm/RoPE in one CTA wave."""
    seq_idx = tl.program_id(0).to(tl.int64)
    lane_id = tl.program_id(1).to(tl.int64)

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    chunk_len = q_end - q_start
    if chunk_len <= 0:
        return

    half_d = tl.arange(0, 32)
    d64 = tl.arange(0, 64)

    if lane_id < 4:
        qh = lane_id
        qw0 = 1.0 + tl.load(idx_q_norm_w_ptr + half_d).to(tl.float32)
        qw1 = 1.0 + tl.load(idx_q_norm_w_ptr + 32 + half_d).to(tl.float32)
        qw_hi = 1.0 + tl.load(idx_q_norm_w_ptr + 64 + d64).to(tl.float32)

        acc0 = tl.zeros([32], dtype=tl.float32)
        acc1 = tl.zeros([32], dtype=tl.float32)
        acc_hi = tl.zeros([64], dtype=tl.float32)
        for r in range(q_start, q_end):
            cos_idx = (
                r
                if USE_ROW_COS_SIN
                else tl.load((rope_positions_ptr if HAS_ROPE_POS else positions_ptr) + r).to(
                    tl.int64
                )
            )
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

        inv_cnt = 1.0 / chunk_len.to(tl.float32)
        dst_q = tile_q_out_ptr + (seq_idx * 4 + qh) * 128
        tl.store(dst_q + half_d, (acc0 * inv_cnt).to(tl.bfloat16))
        tl.store(dst_q + 32 + half_d, (acc1 * inv_cnt).to(tl.bfloat16))
        tl.store(dst_q + 64 + d64, (acc_hi * inv_cnt).to(tl.bfloat16))
        return

    blk_slot = lane_id - 4
    start_pos = tl.load(positions_ptr + q_start).to(tl.int64)
    rope_delta = (
        tl.load(rope_positions_ptr + q_start).to(tl.int64) - start_pos if HAS_ROPE_POS else 0
    )
    end_pos = start_pos + chunk_len
    req_slot = tl.load(req_slots_ptr + q_start).to(tl.int64)

    first_comp_blk = start_pos // 4
    num_comp_blks = (end_pos // 4) - first_comp_blk
    if blk_slot >= num_comp_blks and blk_slot > 0:
        return

    d128 = tl.arange(0, 128)
    tail_base = idx_k_raw_tail_ptr + req_slot * stride_tail_seq

    if blk_slot < num_comp_blks:
        b = first_comp_blk + blk_slot
        b_pos = b * 4
        acc0 = tl.zeros([32], dtype=tl.float32)
        acc1 = tl.zeros([32], dtype=tl.float32)
        acc_hi = tl.zeros([64], dtype=tl.float32)
        for j in tl.static_range(0, 4):
            t_pos = b_pos + j
            if t_pos < start_pos:
                src = tail_base + j * 128
            else:
                src = qkv_idx_ptr + (q_start + (t_pos - start_pos)) * stride_qkv_row + K_IDX_OFF
            acc0 += tl.load(src + half_d).to(tl.float32)
            acc1 += tl.load(src + 32 + half_d).to(tl.float32)
            acc_hi += tl.load(src + 64 + d64).to(tl.float32)
        m0 = acc0 * 0.25
        m1 = acc1 * 0.25
        m_hi = acc_hi * 0.25
        ss = (
            tl.sum(m0 * m0, axis=0)
            + tl.sum(m1 * m1, axis=0)
            + tl.sum(m_hi * m_hi, axis=0)
        )
        inv_rms = tl.rsqrt(ss * (1.0 / 128.0) + eps)
        k0 = m0 * inv_rms * (1.0 + tl.load(idx_k_norm_w_ptr + half_d).to(tl.float32))
        k1 = m1 * inv_rms * (1.0 + tl.load(idx_k_norm_w_ptr + 32 + half_d).to(tl.float32))
        k_hi = m_hi * inv_rms * (1.0 + tl.load(idx_k_norm_w_ptr + 64 + d64).to(tl.float32))

        cos_idx = (
            tl.maximum(q_start, q_start + (b_pos - start_pos))
            if USE_ROW_COS_SIN
            else tl.maximum(0, b_pos + rope_delta)
        )
        c0 = tl.load(cos_ptr + cos_idx * 64 + half_d).to(tl.float32)
        s0 = tl.load(sin_ptr + cos_idx * 64 + half_d).to(tl.float32)
        c1 = tl.load(cos_ptr + cos_idx * 64 + 32 + half_d).to(tl.float32)
        s1 = tl.load(sin_ptr + cos_idx * 64 + 32 + half_d).to(tl.float32)

        p_idx = b // 4
        b_off = b % 4
        phys_page = tl.load(block_table_ptr + seq_idx * stride_bt_row + p_idx).to(tl.int64)
        dst = idx_k_comp_cache_ptr + phys_page * stride_comp_page + b_off * stride_comp_blk
        tl.store(dst + half_d, (k0 * c0 - k1 * s0).to(tl.bfloat16))
        tl.store(dst + 32 + half_d, (k1 * c1 + k0 * s1).to(tl.bfloat16))
        tl.store(dst + 64 + d64, k_hi.to(tl.bfloat16))

    if blk_slot == 0:
        rem = end_pos % 4
        tail_start = end_pos - rem
        for j in tl.static_range(0, 3):
            if j < rem:
                t_pos = tail_start + j
                if t_pos >= start_pos:
                    vec = tl.load(
                        qkv_idx_ptr
                        + (q_start + (t_pos - start_pos)) * stride_qkv_row
                        + K_IDX_OFF
                        + d128
                    )
                    tl.store(tail_base + j * 128 + d128, vec)


@triton.jit
def _qwen4_qsa_idx_score_decode_kernel(
    idx_q_ptr,
    idx_k_comp_cache_ptr,
    block_table_ptr,
    seq_lens_ptr,
    scores_out_ptr,
    stride_bt_row,
    stride_comp_page,
    stride_comp_blk,
    stride_scores_row,
    num_active_rows,
    score_cols,
    BLOCK_B: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    b_offs = tile * BLOCK_B + tl.arange(0, BLOCK_B)
    in_cols = b_offs < score_cols

    if row >= num_active_rows:
        tl.store(
            scores_out_ptr + row * stride_scores_row + b_offs,
            tl.full([BLOCK_B], -1.0e30, dtype=tl.float32),
            mask=in_cols,
        )
        return

    seq_len = tl.load(seq_lens_ptr + row).to(tl.int64)
    n_valid = seq_len // 4
    valid = b_offs < n_valid
    safe_b = tl.where(valid, b_offs, 0)
    p_idx = safe_b // 4
    b_off = safe_b % 4
    phys_p = tl.load(block_table_ptr + row * stride_bt_row + p_idx).to(tl.int64)

    d128 = tl.arange(0, 128)
    k_comp = tl.load(
        idx_k_comp_cache_ptr
        + phys_p[:, None] * stride_comp_page
        + b_off[:, None] * stride_comp_blk
        + d128[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)

    q_base = idx_q_ptr + row * (4 * 128)
    q0 = tl.load(q_base + d128).to(tl.float32)
    q1 = tl.load(q_base + 128 + d128).to(tl.float32)
    q2 = tl.load(q_base + 256 + d128).to(tl.float32)
    q3 = tl.load(q_base + 384 + d128).to(tl.float32)

    s = tl.maximum(tl.sum(k_comp * q0[None, :], axis=1), 0.0)
    s += tl.maximum(tl.sum(k_comp * q1[None, :], axis=1), 0.0)
    s += tl.maximum(tl.sum(k_comp * q2[None, :], axis=1), 0.0)
    s += tl.maximum(tl.sum(k_comp * q3[None, :], axis=1), 0.0)
    s = tl.where(valid, s, -1.0e30)
    tl.store(scores_out_ptr + row * stride_scores_row + b_offs, s, mask=in_cols)


@triton.jit
def _qwen4_qsa_idx_score_hist_decode_kernel(
    idx_q_ptr,
    idx_k_comp_cache_ptr,
    block_table_ptr,
    seq_lens_ptr,
    scores_out_ptr,
    hist_ptr,
    stride_bt_row,
    stride_comp_page,
    stride_comp_blk,
    stride_scores_row,
    num_active_rows,
    score_cols,
    NUM_BINS: tl.constexpr,
    SHIFT: tl.constexpr,
    BLOCK_B: tl.constexpr,
):
    """Fused QSA Block-4 decode scorer + 12-bit (4096-bin) radix histogram.

    Skips tiles past ``n_valid = seq_len // 4`` with zero HBM traffic and omits
    bin 0 (``s == 0.0``) from global atomics to eliminate contention; bin 0's
    count is reconstructed exactly in ``_qwen4_qsa_idx_radix_thresh_kernel``.
    """
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    if row >= num_active_rows:
        return

    seq_len = tl.load(seq_lens_ptr + row).to(tl.int64)
    n_valid = seq_len // 4
    if tile * BLOCK_B >= n_valid:
        return

    b_offs = tile * BLOCK_B + tl.arange(0, BLOCK_B)
    valid = b_offs < n_valid
    safe_b = tl.where(valid, b_offs, 0)
    p_idx = safe_b // 4
    b_off = safe_b % 4
    phys_p = tl.load(block_table_ptr + row * stride_bt_row + p_idx).to(tl.int64)

    d128 = tl.arange(0, 128)
    k_comp = tl.load(
        idx_k_comp_cache_ptr
        + phys_p[:, None] * stride_comp_page
        + b_off[:, None] * stride_comp_blk
        + d128[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)

    q_base = idx_q_ptr + row * (4 * 128)
    q0 = tl.load(q_base + d128).to(tl.float32)
    q1 = tl.load(q_base + 128 + d128).to(tl.float32)
    q2 = tl.load(q_base + 256 + d128).to(tl.float32)
    q3 = tl.load(q_base + 384 + d128).to(tl.float32)

    s = tl.maximum(tl.sum(k_comp * q0[None, :], axis=1), 0.0)
    s += tl.maximum(tl.sum(k_comp * q1[None, :], axis=1), 0.0)
    s += tl.maximum(tl.sum(k_comp * q2[None, :], axis=1), 0.0)
    s += tl.maximum(tl.sum(k_comp * q3[None, :], axis=1), 0.0)

    tl.store(scores_out_ptr + row * stride_scores_row + b_offs, s, mask=valid)
    u = s.to(tl.uint32, bitcast=True)
    bins = ((u >> SHIFT) & (NUM_BINS - 1)).to(tl.int32)
    tl.atomic_add(hist_ptr + row * NUM_BINS + bins, 1, mask=valid & (bins > 0))


@triton.jit
def _qwen4_qsa_idx_radix_thresh_kernel(
    hist_ptr,
    seq_lens_ptr,
    meta_ptr,
    num_active_rows,
    TOPK: tl.constexpr,
    NUM_BINS: tl.constexpr,
):
    """Single-CTA per-row radix threshold finder + inline histogram reset."""
    row = tl.program_id(0).to(tl.int64)
    bin_ids = tl.arange(0, NUM_BINS)
    h = tl.load(hist_ptr + row * NUM_BINS + bin_ids)
    # Reset histogram in place so the next layer sees a clean zero buffer.
    tl.store(hist_ptr + row * NUM_BINS + bin_ids, tl.zeros([NUM_BINS], dtype=tl.int32))

    if row >= num_active_rows:
        tl.store(meta_ptr + row * 4 + 0, 0)
        tl.store(meta_ptr + row * 4 + 1, 0)
        tl.store(meta_ptr + row * 4 + 2, 0)
        tl.store(meta_ptr + row * 4 + 3, 0)
        return

    n_valid = (tl.load(seq_lens_ptr + row) // 4).to(tl.int32)
    pos_total = tl.sum(h, axis=0)
    h = tl.where(bin_ids == 0, tl.maximum(n_valid - pos_total, 0), h)

    total = tl.sum(h, axis=0)
    pref = tl.cumsum(h, axis=0)
    suf_inc = total - pref + h
    suf_exc = total - pref

    cand = tl.where(suf_inc >= TOPK, bin_ids, -1)
    b_thresh = tl.maximum(tl.max(cand, axis=0), 0)
    n_gt = tl.sum(tl.where(bin_ids == b_thresh, suf_exc, 0), axis=0)

    tl.store(meta_ptr + row * 4 + 0, b_thresh)
    tl.store(meta_ptr + row * 4 + 1, n_gt)
    tl.store(meta_ptr + row * 4 + 2, 0)
    tl.store(meta_ptr + row * 4 + 3, 0)


@triton.jit
def _qwen4_qsa_idx_radix_gather_kernel(
    scores_ptr,
    seq_lens_ptr,
    meta_ptr,
    out_idx_ptr,
    stride_s_row,
    stride_o_row,
    num_active_rows,
    score_cols,
    TOPK: tl.constexpr,
    NUM_BINS: tl.constexpr,
    SHIFT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Parallel early-exit gather of Top-K compressed block indices."""
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)
    if row >= num_active_rows:
        return

    n_valid = tl.load(seq_lens_ptr + row).to(tl.int64) // 4
    if tile * BLOCK >= n_valid:
        return

    offs = tile * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_valid
    b_thresh = tl.load(meta_ptr + row * 4 + 0)
    n_gt = tl.load(meta_ptr + row * 4 + 1)
    n_eq_need = TOPK - n_gt

    s = tl.load(scores_ptr + row * stride_s_row + offs, mask=mask, other=-1.0e30)
    u = s.to(tl.uint32, bitcast=True)
    is_valid = mask & (s >= 0.0)
    b = tl.where(is_valid, ((u >> SHIFT) & (NUM_BINS - 1)).to(tl.int32), -1)

    is_gt = is_valid & (b > b_thresh)
    cnt_gt = tl.sum(is_gt.to(tl.int32))
    if cnt_gt > 0:
        base_gt = tl.atomic_add(meta_ptr + row * 4 + 2, cnt_gt)
        pos_gt = base_gt + tl.cumsum(is_gt.to(tl.int32), axis=0) - 1
        tl.store(
            out_idx_ptr + row * stride_o_row + pos_gt,
            offs.to(tl.int32),
            mask=is_gt & (pos_gt < TOPK),
        )

    is_eq = is_valid & (b == b_thresh)
    cnt_eq = tl.sum(is_eq.to(tl.int32))
    if cnt_eq > 0:
        base_eq = tl.atomic_add(meta_ptr + row * 4 + 3, cnt_eq)
        if base_eq < n_eq_need:
            pos_eq = base_eq + tl.cumsum(is_eq.to(tl.int32), axis=0) - 1
            store_m = is_eq & (pos_eq < n_eq_need)
            tl.store(
                out_idx_ptr + row * stride_o_row + n_gt + pos_eq,
                offs.to(tl.int32),
                mask=store_m,
            )


@triton.jit
def _qwen4_paged_gqa_decode_sparse_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_table_ptr,
    topk_blocks_ptr,
    seq_lens_ptr,
    partial_out_ptr,
    partial_lse_ptr,
    stride_bt_row,
    stride_tb_row,
    stride_kv_page,
    stride_kv_tok,
    num_active_rows,
    N_Q_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    TOPK_BLOCKS: tl.constexpr,
    BUDGET: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1).to(tl.int64)
    split_id = tl.program_id(2).to(tl.int64)
    d = tl.arange(0, 256)

    lse_slot = (row * N_Q_HEADS + head) * NUM_SPLITS + split_id
    out_base = partial_out_ptr + lse_slot * 256

    if row >= num_active_rows:
        tl.store(partial_lse_ptr + lse_slot, -1.0e30)
        tl.store(out_base + d, tl.zeros([256], dtype=tl.float32))
        return

    seq_len = tl.load(seq_lens_ptr + row).to(tl.int64)
    q = tl.load(q_ptr + (row * N_Q_HEADS + head) * 256 + d).to(tl.float32) * 0.0625
    m_i = -1.0e30
    l_i = 0.0
    acc = tl.zeros([256], dtype=tl.float32)

    if seq_len <= BUDGET:
        p_offs = tl.arange(0, PAGE_SIZE)
        num_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE
        pages_per_split = (num_pages + NUM_SPLITS - 1) // NUM_SPLITS
        p_start = split_id * pages_per_split
        p_end = tl.minimum(num_pages, p_start + pages_per_split)
        if p_start >= p_end:
            tl.store(partial_lse_ptr + lse_slot, -1.0e30)
            tl.store(out_base + d, tl.zeros([256], dtype=tl.float32))
            return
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
    else:
        # Sparse Top-512 compressed blocks (= 2048 tokens) distributed across NUM_SPLITS
        blks_per_split: tl.constexpr = TOPK_BLOCKS // NUM_SPLITS
        k_start = split_id * blks_per_split
        tok16 = tl.arange(0, 16)
        blk_step = tok16 // 4
        in_blk = tok16 % 4
        for it in range(0, blks_per_split // 4):
            k_base = k_start + it * 4
            b_ids = tl.load(topk_blocks_ptr + row * stride_tb_row + k_base + blk_step).to(tl.int64)
            p_idx16 = b_ids // 4
            p_off16 = (b_ids % 4) * 4 + in_blk
            phys_p16 = tl.load(block_table_ptr + row * stride_bt_row + p_idx16).to(tl.int64)
            k = tl.load(
                k_cache_ptr
                + phys_p16[:, None] * stride_kv_page
                + p_off16[:, None] * stride_kv_tok
                + d[None, :]
            ).to(tl.float32)
            v = tl.load(
                v_cache_ptr
                + phys_p16[:, None] * stride_kv_page
                + p_off16[:, None] * stride_kv_tok
                + d[None, :]
            ).to(tl.float32)
            scores = tl.sum(k * q[None, :], axis=1)
            m_ij = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(scores - m_new)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
            m_i = m_new

        # Trailing open-group tokens (seq_len % 4 in 1..3) handled by split 0
        if split_id == 0:
            rem = seq_len % 4
            if rem > 0:
                tail_start = seq_len - rem
                p_last = tail_start // PAGE_SIZE
                tail_off = tail_start % PAGE_SIZE
                phys_last = tl.load(block_table_ptr + row * stride_bt_row + p_last).to(tl.int64)
                t4 = tl.arange(0, 4)
                v_tail = t4 < rem
                k_t = tl.load(
                    k_cache_ptr
                    + phys_last * stride_kv_page
                    + (tail_off + t4[:, None]) * stride_kv_tok
                    + d[None, :],
                    mask=v_tail[:, None],
                    other=0.0,
                ).to(tl.float32)
                v_t = tl.load(
                    v_cache_ptr
                    + phys_last * stride_kv_page
                    + (tail_off + t4[:, None]) * stride_kv_tok
                    + d[None, :],
                    mask=v_tail[:, None],
                    other=0.0,
                ).to(tl.float32)
                scores_t = tl.where(v_tail, tl.sum(k_t * q[None, :], axis=1), -1.0e30)
                m_ij = tl.max(scores_t, axis=0)
                m_new = tl.maximum(m_i, m_ij)
                alpha = tl.exp(m_i - m_new)
                p = tl.where(v_tail, tl.exp(scores_t - m_new), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=0)
                acc = acc * alpha + tl.sum(p[:, None] * v_t, axis=0)
                m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    tl.store(out_base + d, acc * inv_l)
    tl.store(partial_lse_ptr + lse_slot, tl.where(l_i > 0.0, m_i + tl.log(l_i), -1.0e30))


@triton.jit
def _qwen4_paged_gqa_decode_sparse_splitk_grouped_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_table_ptr,
    topk_blocks_ptr,
    seq_lens_ptr,
    partial_out_ptr,
    partial_lse_ptr,
    stride_bt_row,
    stride_tb_row,
    stride_kv_page,
    stride_kv_tok,
    num_active_rows,
    N_Q_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    TOPK_BLOCKS: tl.constexpr,
    BUDGET: tl.constexpr,
    BN_TOK: tl.constexpr = 16,
):
    """GQA-grouped sparse/dense decode: loads shared KV once per 16-head group via Tensor Cores."""
    row = tl.program_id(0).to(tl.int64)
    h_grp = tl.program_id(1).to(tl.int64)
    split_id = tl.program_id(2).to(tl.int64)

    h_offs = h_grp * 16 + tl.arange(0, 16)
    h_valid = h_offs < N_Q_HEADS
    d = tl.arange(0, 256)

    lse_slot = (row * N_Q_HEADS + h_offs) * NUM_SPLITS + split_id
    out_ptrs = partial_out_ptr + lse_slot[:, None] * 256 + d[None, :]

    if row >= num_active_rows:
        tl.store(partial_lse_ptr + lse_slot, tl.full([16], -1.0e30, dtype=tl.float32), mask=h_valid)
        tl.store(out_ptrs, tl.zeros([16, 256], dtype=tl.float32), mask=h_valid[:, None])
        return

    seq_len = tl.load(seq_lens_ptr + row).to(tl.int64)
    q_bf16 = tl.load(
        q_ptr + (row * N_Q_HEADS + h_offs[:, None]) * 256 + d[None, :],
        mask=h_valid[:, None],
        other=0.0,
    )
    q_scaled = (q_bf16.to(tl.float32) * (0.0625 * 1.4426950408889634)).to(tl.bfloat16)
    m_i = tl.full([16], -1.0e30, dtype=tl.float32)
    l_i = tl.zeros([16], dtype=tl.float32)
    acc = tl.zeros([16, 256], dtype=tl.float32)

    if seq_len <= BUDGET:
        p_offs = tl.arange(0, PAGE_SIZE)
        num_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE
        pages_per_split = (num_pages + NUM_SPLITS - 1) // NUM_SPLITS
        p_start = split_id * pages_per_split
        p_end = tl.minimum(num_pages, p_start + pages_per_split)
        if p_start >= p_end:
            tl.store(
                partial_lse_ptr + lse_slot,
                tl.full([16], -1.0e30, dtype=tl.float32),
                mask=h_valid,
            )
            tl.store(out_ptrs, tl.zeros([16, 256], dtype=tl.float32), mask=h_valid[:, None])
            return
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
            scores = tl.dot(q_scaled, tl.trans(k))
            scores = tl.where(valid[None, :], scores, -1.0e30)
            m_ij = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.where(valid[None, :], tl.math.exp2(scores - m_new[:, None]), 0.0)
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
            b_ids = tl.load(topk_blocks_ptr + row * stride_tb_row + k_base + blk_step).to(tl.int64)
            p_idx_n = b_ids // 4
            p_off_n = (b_ids % 4) * 4 + in_blk
            phys_p_n = tl.load(block_table_ptr + row * stride_bt_row + p_idx_n).to(tl.int64)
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
            m_ij = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, m_ij)
            alpha = tl.math.exp2(m_i - m_new)
            p = tl.math.exp2(scores - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m_i = m_new

        if split_id == 0:
            rem = seq_len % 4
            if rem > 0:
                tail_start = seq_len - rem
                p_last = tail_start // PAGE_SIZE
                tail_off = tail_start % PAGE_SIZE
                phys_last = tl.load(block_table_ptr + row * stride_bt_row + p_last).to(tl.int64)
                t16 = tl.arange(0, 16)
                v_tail = t16 < rem
                safe_t = tl.where(v_tail, t16, 0)
                k_t = tl.load(
                    k_cache_ptr
                    + phys_last * stride_kv_page
                    + (tail_off + safe_t[:, None]) * stride_kv_tok
                    + d[None, :],
                    mask=v_tail[:, None],
                    other=0.0,
                )
                v_t = tl.load(
                    v_cache_ptr
                    + phys_last * stride_kv_page
                    + (tail_off + safe_t[:, None]) * stride_kv_tok
                    + d[None, :],
                    mask=v_tail[:, None],
                    other=0.0,
                )
                scores_t = tl.where(v_tail[None, :], tl.dot(q_scaled, tl.trans(k_t)), -1.0e30)
                m_ij = tl.max(scores_t, axis=1)
                m_new = tl.maximum(m_i, m_ij)
                alpha = tl.math.exp2(m_i - m_new)
                p = tl.where(v_tail[None, :], tl.math.exp2(scores_t - m_new[:, None]), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v_t)
                m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    tl.store(out_ptrs, acc * inv_l[:, None], mask=h_valid[:, None])
    tl.store(
        partial_lse_ptr + lse_slot,
        tl.where(l_i > 0.0, m_i * 0.6931471805599453 + tl.log(l_i), -1.0e30),
        mask=h_valid,
    )

