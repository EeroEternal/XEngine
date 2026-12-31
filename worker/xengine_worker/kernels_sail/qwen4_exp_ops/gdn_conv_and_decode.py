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

#    qkv_conv: [T, 1280] = Q(256) | K(256) | V(768)
#    qkvzba:   [T, 2060] = QKV(1280) | Z(768) | B(6) | A(6)
# ---------------------------------------------------------------------------


@triton.jit
def _qwen4_causal_conv1d_decode_kernel(
    qkvzba_ptr,
    conv_state_ptr,
    conv_w_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    qkv_out_ptr,
    stride_in_row,
    stride_state_slot,
    num_active_rows,
    CONV_DIM: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    c_blk = tl.program_id(1).to(tl.int64)
    c = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < CONV_DIM

    if row >= num_active_rows:
        tl.store(qkv_out_ptr + row * CONV_DIM + c, tl.zeros([BLOCK_C], dtype=tl.bfloat16), mask=mask)
        return

    slot = tl.load(req_slot_ids_ptr + row).to(tl.int64)
    pos = tl.load(positions_ptr + row).to(tl.int32)
    x = tl.load(qkvzba_ptr + row * stride_in_row + c, mask=mask, other=0.0).to(tl.float32)

    state_base = conv_state_ptr + slot * stride_state_slot + c * 3
    if pos == 0:
        s0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s2 = tl.zeros([BLOCK_C], dtype=tl.float32)
    else:
        s0 = tl.load(state_base + 0, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(state_base + 1, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(state_base + 2, mask=mask, other=0.0).to(tl.float32)

    tl.store(state_base + 0, s1.to(tl.bfloat16), mask=mask)
    tl.store(state_base + 1, s2.to(tl.bfloat16), mask=mask)
    tl.store(state_base + 2, x.to(tl.bfloat16), mask=mask)

    w0 = tl.load(conv_w_ptr + c * 4 + 0, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(conv_w_ptr + c * 4 + 1, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(conv_w_ptr + c * 4 + 2, mask=mask, other=0.0).to(tl.float32)
    w3 = tl.load(conv_w_ptr + c * 4 + 3, mask=mask, other=0.0).to(tl.float32)

    acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x
    y = acc * tl.sigmoid(acc)
    tl.store(qkv_out_ptr + row * CONV_DIM + c, y.to(tl.bfloat16), mask=mask)


@triton.jit
def _qwen4_causal_conv1d_prefill_varlen_kernel(
    qkvzba_ptr,
    conv_state_ptr,
    conv_w_ptr,
    query_start_loc_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    qkv_out_ptr,
    save_conv_state_ptr,
    save_slot_ids_ptr,
    aux_save_conv_state_ptr,
    aux_save_slot_ids_ptr,
    stride_in_row,
    stride_state_slot,
    CONV_DIM: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_SAVE_STATES: tl.constexpr = False,
    HAS_AUX_SAVE_STATES: tl.constexpr = False,
):
    seq_idx = tl.program_id(0).to(tl.int64)
    c_blk = tl.program_id(1).to(tl.int64)
    c = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < CONV_DIM

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    if q_start >= q_end:
        return

    slot = tl.load(req_slot_ids_ptr + q_start).to(tl.int64)
    start_pos = tl.load(positions_ptr + q_start).to(tl.int32)
    state_base = conv_state_ptr + slot * stride_state_slot + c * 3

    if start_pos == 0:
        s0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s2 = tl.zeros([BLOCK_C], dtype=tl.float32)
    else:
        s0 = tl.load(state_base + 0, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(state_base + 1, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(state_base + 2, mask=mask, other=0.0).to(tl.float32)

    w0 = tl.load(conv_w_ptr + c * 4 + 0, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(conv_w_ptr + c * 4 + 1, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(conv_w_ptr + c * 4 + 2, mask=mask, other=0.0).to(tl.float32)
    w3 = tl.load(conv_w_ptr + c * 4 + 3, mask=mask, other=0.0).to(tl.float32)

    for row in range(q_start, q_end):
        x = tl.load(qkvzba_ptr + row * stride_in_row + c, mask=mask, other=0.0).to(tl.float32)
        acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x
        y = acc * tl.sigmoid(acc)
        tl.store(qkv_out_ptr + row * CONV_DIM + c, y.to(tl.bfloat16), mask=mask)
        s0 = s1
        s1 = s2
        s2 = x
        if HAS_SAVE_STATES:
            save_slot = tl.load(save_slot_ids_ptr + row).to(tl.int64)
            if save_slot >= 0:
                save_base = save_conv_state_ptr + save_slot * stride_state_slot + c * 3
                tl.store(save_base + 0, s0.to(tl.bfloat16), mask=mask)
                tl.store(save_base + 1, s1.to(tl.bfloat16), mask=mask)
                tl.store(save_base + 2, s2.to(tl.bfloat16), mask=mask)
        if HAS_AUX_SAVE_STATES:
            aux_slot = tl.load(aux_save_slot_ids_ptr + row).to(tl.int64)
            if aux_slot >= 0:
                aux_base = aux_save_conv_state_ptr + aux_slot * stride_state_slot + c * 3
                tl.store(aux_base + 0, s0.to(tl.bfloat16), mask=mask)
                tl.store(aux_base + 1, s1.to(tl.bfloat16), mask=mask)
                tl.store(aux_base + 2, s2.to(tl.bfloat16), mask=mask)

    tl.store(state_base + 0, s0.to(tl.bfloat16), mask=mask)
    tl.store(state_base + 1, s1.to(tl.bfloat16), mask=mask)
    tl.store(state_base + 2, s2.to(tl.bfloat16), mask=mask)


@triton.jit
def _qwen4_causal_conv1d_prefill_tiled_kernel(
    qkvzba_ptr,
    conv_state_ptr,
    conv_w_ptr,
    query_start_loc_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    qkv_out_ptr,
    stride_in_row,
    stride_state_slot,
    CONV_DIM: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Single-read sliding-window 2D-parallel 4-tap causal conv1d + SiLU.

    Reads pre-chunk ``conv_state`` read-only for ``t_blk == 0`` (and the 3
    preceding in-chunk rows for ``t_blk > 0``) so all token tiles execute in
    parallel with zero race conditions while loading each input row once
    instead of 4x. ``_qwen4_causal_conv1d_state_update_kernel`` commits the
    final 3 tokens to ``conv_state`` afterward.
    """
    seq_idx = tl.program_id(0).to(tl.int64)
    t_blk = tl.program_id(1).to(tl.int64)
    c_blk = tl.program_id(2).to(tl.int64)

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    seq_len = q_end - q_start
    t_base = t_blk * BLOCK_T
    if t_base >= seq_len:
        return

    c = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c < CONV_DIM

    w0 = tl.load(conv_w_ptr + c * 4 + 0, mask=c_mask, other=0.0).to(tl.float32)
    w1 = tl.load(conv_w_ptr + c * 4 + 1, mask=c_mask, other=0.0).to(tl.float32)
    w2 = tl.load(conv_w_ptr + c * 4 + 2, mask=c_mask, other=0.0).to(tl.float32)
    w3 = tl.load(conv_w_ptr + c * 4 + 3, mask=c_mask, other=0.0).to(tl.float32)

    if t_blk == 0:
        start_pos = tl.load(positions_ptr + q_start).to(tl.int32)
        if start_pos == 0:
            s0 = tl.zeros([BLOCK_C], dtype=tl.float32)
            s1 = tl.zeros([BLOCK_C], dtype=tl.float32)
            s2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        else:
            slot = tl.load(req_slot_ids_ptr + q_start).to(tl.int64)
            state_base = conv_state_ptr + slot * stride_state_slot + c * 3
            s0 = tl.load(state_base + 0, mask=c_mask, other=0.0).to(tl.float32)
            s1 = tl.load(state_base + 1, mask=c_mask, other=0.0).to(tl.float32)
            s2 = tl.load(state_base + 2, mask=c_mask, other=0.0).to(tl.float32)
    else:
        r_prev = q_start + t_base
        s0 = tl.load(qkvzba_ptr + (r_prev - 3) * stride_in_row + c, mask=c_mask, other=0.0).to(
            tl.float32
        )
        s1 = tl.load(qkvzba_ptr + (r_prev - 2) * stride_in_row + c, mask=c_mask, other=0.0).to(
            tl.float32
        )
        s2 = tl.load(qkvzba_ptr + (r_prev - 1) * stride_in_row + c, mask=c_mask, other=0.0).to(
            tl.float32
        )

    t_end = tl.minimum(t_base + BLOCK_T, seq_len)
    for t in range(t_base, t_end):
        row = q_start + t
        x = tl.load(qkvzba_ptr + row * stride_in_row + c, mask=c_mask, other=0.0).to(tl.float32)
        acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x
        y = acc * tl.sigmoid(acc)
        tl.store(qkv_out_ptr + row * CONV_DIM + c, y.to(tl.bfloat16), mask=c_mask)
        s0 = s1
        s1 = s2
        s2 = x


@triton.jit
def _qwen4_causal_conv1d_state_update_kernel(
    qkvzba_ptr,
    conv_state_ptr,
    query_start_loc_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    stride_in_row,
    stride_state_slot,
    CONV_DIM: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Commit the final 3 raw tokens of each prefill chunk into ``conv_state``."""
    seq_idx = tl.program_id(0).to(tl.int64)
    c_blk = tl.program_id(1).to(tl.int64)
    c = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < CONV_DIM

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    seq_len = q_end - q_start
    if seq_len <= 0:
        return

    slot = tl.load(req_slot_ids_ptr + q_start).to(tl.int64)
    state_base = conv_state_ptr + slot * stride_state_slot + c * 3

    if seq_len >= 3:
        n0 = tl.load(qkvzba_ptr + (q_end - 3) * stride_in_row + c, mask=mask, other=0.0)
        n1 = tl.load(qkvzba_ptr + (q_end - 2) * stride_in_row + c, mask=mask, other=0.0)
        n2 = tl.load(qkvzba_ptr + (q_end - 1) * stride_in_row + c, mask=mask, other=0.0)
    else:
        start_pos = tl.load(positions_ptr + q_start).to(tl.int32)
        if start_pos == 0:
            s1 = tl.zeros([BLOCK_C], dtype=tl.bfloat16)
            s2 = tl.zeros([BLOCK_C], dtype=tl.bfloat16)
        else:
            s1 = tl.load(state_base + 1, mask=mask, other=0.0)
            s2 = tl.load(state_base + 2, mask=mask, other=0.0)
        if seq_len == 2:
            n0 = s2
            n1 = tl.load(qkvzba_ptr + (q_end - 2) * stride_in_row + c, mask=mask, other=0.0)
            n2 = tl.load(qkvzba_ptr + (q_end - 1) * stride_in_row + c, mask=mask, other=0.0)
        else:
            n0 = s1
            n1 = s2
            n2 = tl.load(qkvzba_ptr + (q_end - 1) * stride_in_row + c, mask=mask, other=0.0)

    tl.store(state_base + 0, n0, mask=mask)
    tl.store(state_base + 1, n1, mask=mask)
    tl.store(state_base + 2, n2, mask=mask)


@triton.jit
def _qwen4_gated_delta_decode_kernel(
    qkv_conv_ptr,
    qkvzba_ptr,
    a_log_ptr,
    dt_bias_ptr,
    ssm_state_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    attn_out_ptr,
    stride_qkvzba_row,
    stride_ssm_slot,
    stride_ssm_head,
    num_active_rows,
    BLOCK_V: tl.constexpr,
    N_K_HEADS: tl.constexpr = 2,
    N_V_HEADS: tl.constexpr = 6,
):
    V_PER_K: tl.constexpr = N_V_HEADS // N_K_HEADS
    Q_DIM: tl.constexpr = N_K_HEADS * 128
    V_DIM: tl.constexpr = N_V_HEADS * 128
    CONV_DIM: tl.constexpr = Q_DIM * 2 + V_DIM
    B_OFF: tl.constexpr = CONV_DIM + V_DIM
    A_OFF: tl.constexpr = B_OFF + N_V_HEADS

    row = tl.program_id(0).to(tl.int64)
    hv_tile = tl.program_id(1).to(tl.int64)
    v_head = hv_tile // (128 // BLOCK_V)
    v_blk = hv_tile % (128 // BLOCK_V)
    k_head = v_head // V_PER_K

    offs_k = tl.arange(0, 128)
    offs_v = v_blk * BLOCK_V + tl.arange(0, BLOCK_V)

    if row >= num_active_rows:
        tl.store(
            attn_out_ptr + row * V_DIM + v_head * 128 + offs_v,
            tl.zeros([BLOCK_V], dtype=tl.bfloat16),
        )
        return

    slot = tl.load(req_slot_ids_ptr + row).to(tl.int64)
    pos = tl.load(positions_ptr + row).to(tl.int32)

    q = tl.load(qkv_conv_ptr + row * CONV_DIM + k_head * 128 + offs_k).to(tl.float32)
    k = tl.load(qkv_conv_ptr + row * CONV_DIM + Q_DIM + k_head * 128 + offs_k).to(tl.float32)
    v = tl.load(qkv_conv_ptr + row * CONV_DIM + Q_DIM * 2 + v_head * 128 + offs_v).to(tl.float32)

    q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1.0e-6) * 0.08838834764831845
    k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1.0e-6)

    b_raw = tl.load(qkvzba_ptr + row * stride_qkvzba_row + B_OFF + v_head).to(tl.float32)
    a_raw = tl.load(qkvzba_ptr + row * stride_qkvzba_row + A_OFF + v_head).to(tl.float32)
    a_log = tl.load(a_log_ptr + v_head).to(tl.float32)
    dt_bias = tl.load(dt_bias_ptr + v_head).to(tl.float32)

    beta = tl.sigmoid(b_raw)
    sp_in = a_raw + dt_bias
    softplus = tl.where(sp_in > 20.0, sp_in, tl.log(1.0 + tl.exp(sp_in)))
    decay = tl.exp(-tl.exp(a_log) * softplus)

    ssm_ptrs = (
        ssm_state_ptr
        + slot * stride_ssm_slot
        + v_head * stride_ssm_head
        + offs_v[None, :] * 128
        + offs_k[:, None]
    )
    if pos == 0:
        state = tl.zeros([128, BLOCK_V], dtype=tl.float32)
    else:
        state = tl.load(ssm_ptrs).to(tl.float32)

    state = state * decay
    kv_mem = tl.sum(state * k[:, None], axis=0)
    delta = (v - kv_mem) * beta
    state = state + k[:, None] * delta[None, :]
    out_v = tl.sum(state * q[:, None], axis=0)

    tl.store(ssm_ptrs, state.to(ssm_state_ptr.dtype.element_ty))
    tl.store(attn_out_ptr + row * V_DIM + v_head * 128 + offs_v, out_v.to(tl.bfloat16))


@triton.jit
def _qwen4_gated_delta_prefill_varlen_kernel(
    qkv_conv_ptr,
    qkvzba_ptr,
    a_log_ptr,
    dt_bias_ptr,
    ssm_state_ptr,
    query_start_loc_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    attn_out_ptr,
    save_ssm_state_ptr,
    save_slot_ids_ptr,
    aux_save_ssm_state_ptr,
    aux_save_slot_ids_ptr,
    stride_qkvzba_row,
    stride_ssm_slot,
    stride_ssm_head,
    BLOCK_V: tl.constexpr,
    N_K_HEADS: tl.constexpr = 2,
    N_V_HEADS: tl.constexpr = 6,
    HAS_SAVE_STATES: tl.constexpr = False,
    HAS_AUX_SAVE_STATES: tl.constexpr = False,
):
    V_PER_K: tl.constexpr = N_V_HEADS // N_K_HEADS
    Q_DIM: tl.constexpr = N_K_HEADS * 128
    V_DIM: tl.constexpr = N_V_HEADS * 128
    CONV_DIM: tl.constexpr = Q_DIM * 2 + V_DIM
    B_OFF: tl.constexpr = CONV_DIM + V_DIM
    A_OFF: tl.constexpr = B_OFF + N_V_HEADS

    seq_idx = tl.program_id(0).to(tl.int64)
    hv_tile = tl.program_id(1).to(tl.int64)
    v_head = hv_tile // (128 // BLOCK_V)
    v_blk = hv_tile % (128 // BLOCK_V)
    k_head = v_head // V_PER_K

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    if q_start >= q_end:
        return

    slot = tl.load(req_slot_ids_ptr + q_start).to(tl.int64)
    start_pos = tl.load(positions_ptr + q_start).to(tl.int32)
    offs_k = tl.arange(0, 128)
    offs_v = v_blk * BLOCK_V + tl.arange(0, BLOCK_V)

    ssm_ptrs = (
        ssm_state_ptr
        + slot * stride_ssm_slot
        + v_head * stride_ssm_head
        + offs_v[None, :] * 128
        + offs_k[:, None]
    )
    if start_pos == 0:
        state = tl.zeros([128, BLOCK_V], dtype=tl.float32)
    else:
        state = tl.load(ssm_ptrs).to(tl.float32)

    neg_a = -tl.exp(tl.load(a_log_ptr + v_head).to(tl.float32))
    dt_bias = tl.load(dt_bias_ptr + v_head).to(tl.float32)

    for row in range(q_start, q_end):
        q = tl.load(qkv_conv_ptr + row * CONV_DIM + k_head * 128 + offs_k).to(tl.float32)
        k = tl.load(qkv_conv_ptr + row * CONV_DIM + Q_DIM + k_head * 128 + offs_k).to(tl.float32)
        v = tl.load(qkv_conv_ptr + row * CONV_DIM + Q_DIM * 2 + v_head * 128 + offs_v).to(
            tl.float32
        )

        q = q * tl.rsqrt(tl.sum(q * q, axis=0) + 1.0e-6) * 0.08838834764831845
        k = k * tl.rsqrt(tl.sum(k * k, axis=0) + 1.0e-6)

        b_raw = tl.load(qkvzba_ptr + row * stride_qkvzba_row + B_OFF + v_head).to(tl.float32)
        a_raw = tl.load(qkvzba_ptr + row * stride_qkvzba_row + A_OFF + v_head).to(tl.float32)
        beta = tl.sigmoid(b_raw)
        sp_in = a_raw + dt_bias
        softplus = tl.where(sp_in > 20.0, sp_in, tl.log(1.0 + tl.exp(sp_in)))
        decay = tl.exp(neg_a * softplus)

        state = state * decay
        kv_mem = tl.sum(state * k[:, None], axis=0)
        delta = (v - kv_mem) * beta
        state = state + k[:, None] * delta[None, :]
        out_v = tl.sum(state * q[:, None], axis=0)
        tl.store(attn_out_ptr + row * V_DIM + v_head * 128 + offs_v, out_v.to(tl.bfloat16))
        if HAS_SAVE_STATES:
            save_slot = tl.load(save_slot_ids_ptr + row).to(tl.int64)
            if save_slot >= 0:
                save_ptrs = (
                    save_ssm_state_ptr
                    + save_slot * stride_ssm_slot
                    + v_head * stride_ssm_head
                    + offs_v[None, :] * 128
                    + offs_k[:, None]
                )
                tl.store(save_ptrs, state.to(save_ssm_state_ptr.dtype.element_ty))
        if HAS_AUX_SAVE_STATES:
            aux_slot = tl.load(aux_save_slot_ids_ptr + row).to(tl.int64)
            if aux_slot >= 0:
                aux_ptrs = (
                    aux_save_ssm_state_ptr
                    + aux_slot * stride_ssm_slot
                    + v_head * stride_ssm_head
                    + offs_v[None, :] * 128
                    + offs_k[:, None]
                )
                tl.store(aux_ptrs, state.to(aux_save_ssm_state_ptr.dtype.element_ty))

    tl.store(ssm_ptrs, state.to(ssm_state_ptr.dtype.element_ty))


@triton.jit
def _qwen4_rmsnorm_gated_sigmoid_kernel(
    x_ptr,
    qkvzba_ptr,
    w_ptr,
    out_ptr,
    stride_qkvzba_row,
    eps,
    num_active_rows,
    CONV_DIM: tl.constexpr = 1280,
    V_DIM: tl.constexpr = 768,
    USE_SILU: tl.constexpr = False,
):
    row = tl.program_id(0).to(tl.int64)
    v_head = tl.program_id(1).to(tl.int64)
    d = tl.arange(0, 128)

    if row >= num_active_rows:
        tl.store(out_ptr + row * V_DIM + v_head * 128 + d, tl.zeros([128], dtype=tl.bfloat16))
        return

    x = tl.load(x_ptr + row * V_DIM + v_head * 128 + d).to(tl.float32)
    z = tl.load(qkvzba_ptr + row * stride_qkvzba_row + CONV_DIM + v_head * 128 + d).to(tl.float32)
    w = tl.load(w_ptr + d).to(tl.float32)

    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / 128.0) + eps)
    # Exact match to Qwen4 (sigmoid) and Qwen3.5 (swish/silu):
    normed = (x * inv_rms).to(tl.bfloat16).to(tl.float32) * w
    gate = z * tl.sigmoid(z) if USE_SILU else tl.sigmoid(z)
    tl.store(out_ptr + row * V_DIM + v_head * 128 + d, (normed * gate).to(tl.bfloat16))


def qwen4_linear_attn_decode(
    qkvzba: torch.Tensor,
    conv_state: torch.Tensor,
    conv_w: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    gated_norm_w: torch.Tensor,
    positions: torch.Tensor,
    req_slot_ids: torch.Tensor,
    *,
    num_active_rows: int,
    qkv_conv_buf: torch.Tensor,
    attn_raw_buf: torch.Tensor,
    attn_normed_buf: torch.Tensor,
    eps: float = 1e-6,
    n_k_heads: int = 2,
    n_v_heads: int = 6,
    gate_silu: bool = False,
) -> torch.Tensor:
    rows = qkvzba.shape[0]
    v_dim = n_v_heads * 128
    conv_dim = (n_k_heads * 2 + n_v_heads) * 128
    _qwen4_causal_conv1d_decode_kernel[(rows, conv_dim // 128)](
        qkvzba,
        conv_state,
        conv_w,
        positions,
        req_slot_ids,
        qkv_conv_buf,
        qkvzba.stride(0),
        conv_state.stride(0),
        num_active_rows,
        CONV_DIM=conv_dim,
        BLOCK_C=128,
        num_warps=4,
    )
    _qwen4_gated_delta_decode_kernel[(rows, n_v_heads * 4)](
        qkv_conv_buf,
        qkvzba,
        a_log,
        dt_bias,
        ssm_state,
        positions,
        req_slot_ids,
        attn_raw_buf,
        qkvzba.stride(0),
        ssm_state.stride(0),
        ssm_state.stride(1),
        num_active_rows,
        BLOCK_V=32,
        N_K_HEADS=n_k_heads,
        N_V_HEADS=n_v_heads,
        num_warps=4,
    )
    _qwen4_rmsnorm_gated_sigmoid_kernel[(rows, n_v_heads)](
        attn_raw_buf,
        qkvzba,
        gated_norm_w,
        attn_normed_buf,
        qkvzba.stride(0),
        eps,
        num_active_rows,
        CONV_DIM=conv_dim,
        V_DIM=v_dim,
        USE_SILU=gate_silu,
        num_warps=2,
    )
    return attn_normed_buf[:rows]


