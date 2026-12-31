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

from typing import NamedTuple

import torch
import triton
import triton.language as tl

@triton.jit
def _qwen4_gdn_inv16_inreg(a_bb):
    offs = tl.arange(0, 16)
    inv = tl.zeros((16, 16), dtype=tl.float32)
    for i in range(1, 16):
        rmask = offs == i
        ra = tl.sum(tl.where(rmask[:, None], a_bb, 0.0), axis=0)
        ra = tl.where(offs < i, ra, 0.0)
        nr = -ra - tl.sum(ra[:, None] * inv, axis=0)
        inv = tl.where(
            rmask[:, None],
            tl.where(offs[None, :] < i, nr[None, :], 0.0),
            inv,
        )
    return tl.where(offs[:, None] == offs[None, :], 1.0, inv)


@triton.jit
def _qwen4_gdn_load_wy_blk16(
    qkv_conv_ptr,
    qkvzba_ptr,
    q_norm_out_ptr,
    k_norm_out_ptr,
    g_cum_out_ptr,
    rows,
    vm,
    g_off,
    k_head,
    v_head,
    neg_a,
    dt_bias,
    stride_qkvzba_row,
    CONV_DIM: tl.constexpr,
    Q_DIM: tl.constexpr,
    B_OFF: tl.constexpr,
    A_OFF: tl.constexpr,
    N_V_HEADS: tl.constexpr,
):
    offs_d = tl.arange(0, 128)
    q = tl.load(
        qkv_conv_ptr + rows[:, None] * CONV_DIM + k_head * 128 + offs_d[None, :],
        mask=vm[:, None],
        other=0.0,
    ).to(tl.float32)
    k = tl.load(
        qkv_conv_ptr + rows[:, None] * CONV_DIM + Q_DIM + k_head * 128 + offs_d[None, :],
        mask=vm[:, None],
        other=0.0,
    ).to(tl.float32)
    v = tl.load(
        qkv_conv_ptr + rows[:, None] * CONV_DIM + Q_DIM * 2 + v_head * 128 + offs_d[None, :],
        mask=vm[:, None],
        other=0.0,
    ).to(tl.float32)

    q = q * tl.rsqrt(tl.sum(q * q, axis=1, keep_dims=True) + 1.0e-6) * 0.08838834764831845
    k = k * tl.rsqrt(tl.sum(k * k, axis=1, keep_dims=True) + 1.0e-6)

    b_raw = tl.load(
        qkvzba_ptr + rows * stride_qkvzba_row + B_OFF + v_head, mask=vm, other=0.0
    ).to(tl.float32)
    a_raw = tl.load(
        qkvzba_ptr + rows * stride_qkvzba_row + A_OFF + v_head, mask=vm, other=0.0
    ).to(tl.float32)

    beta = tl.where(vm, tl.sigmoid(b_raw), 0.0)
    sp_in = a_raw + dt_bias
    softplus = tl.where(sp_in > 20.0, sp_in, tl.log(1.0 + tl.exp(sp_in)))
    g_step = tl.where(vm, neg_a * softplus, 0.0)
    g_cum = g_off + tl.cumsum(g_step, axis=0)
    g_end = g_off + tl.sum(g_step, axis=0)

    tl.store(
        q_norm_out_ptr + (rows[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        q.to(tl.bfloat16),
        mask=vm[:, None],
    )
    tl.store(
        k_norm_out_ptr + (rows[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        k.to(tl.bfloat16),
        mask=vm[:, None],
    )
    tl.store(g_cum_out_ptr + rows * N_V_HEADS + v_head, g_cum, mask=vm)

    k_bf16 = k.to(tl.bfloat16)
    k_scaled = (k * (beta * tl.exp(g_cum))[:, None]).to(tl.bfloat16)
    v_scaled = (v * beta[:, None]).to(tl.bfloat16)
    return k_bf16, k_scaled, v_scaled, beta, g_cum, g_end


@triton.jit
def _qwen4_gdn_chunk_wy_prep_kernel(
    qkv_conv_ptr,
    qkvzba_ptr,
    a_log_ptr,
    dt_bias_ptr,
    query_start_loc_ptr,
    q_norm_out_ptr,
    k_norm_out_ptr,
    g_cum_out_ptr,
    w_out_ptr,
    u_out_ptr,
    stride_qkvzba_row,
    CHUNK: tl.constexpr,
    N_K_HEADS: tl.constexpr = 2,
    N_V_HEADS: tl.constexpr = 6,
):
    tl.static_assert(CHUNK == 64)
    V_PER_K: tl.constexpr = N_V_HEADS // N_K_HEADS
    Q_DIM: tl.constexpr = N_K_HEADS * 128
    V_DIM: tl.constexpr = N_V_HEADS * 128
    CONV_DIM: tl.constexpr = Q_DIM * 2 + V_DIM
    B_OFF: tl.constexpr = CONV_DIM + V_DIM
    A_OFF: tl.constexpr = B_OFF + N_V_HEADS

    seq_idx = tl.program_id(0).to(tl.int64)
    chunk_idx = tl.program_id(1).to(tl.int64)
    v_head = tl.program_id(2).to(tl.int64)
    k_head = v_head // V_PER_K

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    c_start = q_start + chunk_idx * 64
    if c_start >= q_end:
        return

    offs16 = tl.arange(0, 16)
    offs_d = tl.arange(0, 128)
    neg_a = -tl.exp(tl.load(a_log_ptr + v_head).to(tl.float32))
    dt_bias = tl.load(dt_bias_ptr + v_head).to(tl.float32)

    r0 = c_start + offs16
    v0m = r0 < q_end
    r1 = c_start + 16 + offs16
    v1m = r1 < q_end
    r2 = c_start + 32 + offs16
    v2m = r2 < q_end
    r3 = c_start + 48 + offs16
    v3m = r3 < q_end

    k0, ks0, vs0, b0, g0, ge0 = _qwen4_gdn_load_wy_blk16(
        qkv_conv_ptr,
        qkvzba_ptr,
        q_norm_out_ptr,
        k_norm_out_ptr,
        g_cum_out_ptr,
        r0,
        v0m,
        0.0,
        k_head,
        v_head,
        neg_a,
        dt_bias,
        stride_qkvzba_row,
        CONV_DIM,
        Q_DIM,
        B_OFF,
        A_OFF,
        N_V_HEADS,
    )
    k1, ks1, vs1, b1, g1, ge1 = _qwen4_gdn_load_wy_blk16(
        qkv_conv_ptr,
        qkvzba_ptr,
        q_norm_out_ptr,
        k_norm_out_ptr,
        g_cum_out_ptr,
        r1,
        v1m,
        ge0,
        k_head,
        v_head,
        neg_a,
        dt_bias,
        stride_qkvzba_row,
        CONV_DIM,
        Q_DIM,
        B_OFF,
        A_OFF,
        N_V_HEADS,
    )
    k2, ks2, vs2, b2, g2, ge2 = _qwen4_gdn_load_wy_blk16(
        qkv_conv_ptr,
        qkvzba_ptr,
        q_norm_out_ptr,
        k_norm_out_ptr,
        g_cum_out_ptr,
        r2,
        v2m,
        ge1,
        k_head,
        v_head,
        neg_a,
        dt_bias,
        stride_qkvzba_row,
        CONV_DIM,
        Q_DIM,
        B_OFF,
        A_OFF,
        N_V_HEADS,
    )
    k3, ks3, vs3, b3, g3, _ = _qwen4_gdn_load_wy_blk16(
        qkv_conv_ptr,
        qkvzba_ptr,
        q_norm_out_ptr,
        k_norm_out_ptr,
        g_cum_out_ptr,
        r3,
        v3m,
        ge2,
        k_head,
        v_head,
        neg_a,
        dt_bias,
        stride_qkvzba_row,
        CONV_DIM,
        Q_DIM,
        B_OFF,
        A_OFF,
        N_V_HEADS,
    )

    # Exact block-16 recursive inversion of unit lower-triangular (I + A) in registers
    # with IEEE-FP32 block-triangular merges (16 -> 32 -> 64): eliminates global a_ws
    # cross-warp coherence hazards and avoids Neumann-power cancellation on correlated keys.
    sl16 = offs16[:, None] > offs16[None, :]
    a00 = tl.where(
        sl16,
        b0[:, None] * tl.exp(tl.where(sl16, g0[:, None] - g0[None, :], -1.0e20)) * tl.dot(k0, tl.trans(k0)),
        0.0,
    )
    a11 = tl.where(
        sl16,
        b1[:, None] * tl.exp(tl.where(sl16, g1[:, None] - g1[None, :], -1.0e20)) * tl.dot(k1, tl.trans(k1)),
        0.0,
    )
    a22 = tl.where(
        sl16,
        b2[:, None] * tl.exp(tl.where(sl16, g2[:, None] - g2[None, :], -1.0e20)) * tl.dot(k2, tl.trans(k2)),
        0.0,
    )
    a33 = tl.where(
        sl16,
        b3[:, None] * tl.exp(tl.where(sl16, g3[:, None] - g3[None, :], -1.0e20)) * tl.dot(k3, tl.trans(k3)),
        0.0,
    )

    l00 = _qwen4_gdn_inv16_inreg(a00)
    l11 = _qwen4_gdn_inv16_inreg(a11)
    l22 = _qwen4_gdn_inv16_inreg(a22)
    l33 = _qwen4_gdn_inv16_inreg(a33)

    a10 = b1[:, None] * tl.exp(g1[:, None] - g0[None, :]) * tl.dot(k1, tl.trans(k0))
    a20 = b2[:, None] * tl.exp(g2[:, None] - g0[None, :]) * tl.dot(k2, tl.trans(k0))
    a21 = b2[:, None] * tl.exp(g2[:, None] - g1[None, :]) * tl.dot(k2, tl.trans(k1))
    a30 = b3[:, None] * tl.exp(g3[:, None] - g0[None, :]) * tl.dot(k3, tl.trans(k0))
    a31 = b3[:, None] * tl.exp(g3[:, None] - g1[None, :]) * tl.dot(k3, tl.trans(k1))
    a32 = b3[:, None] * tl.exp(g3[:, None] - g2[None, :]) * tl.dot(k3, tl.trans(k2))

    l10 = -tl.dot(tl.dot(l11, a10, input_precision="ieee"), l00, input_precision="ieee")
    l32 = -tl.dot(tl.dot(l33, a32, input_precision="ieee"), l22, input_precision="ieee")

    t20 = tl.dot(l22, a20, input_precision="ieee")
    t21 = tl.dot(l22, a21, input_precision="ieee")
    t30 = tl.dot(l32, a20, input_precision="ieee") + tl.dot(l33, a30, input_precision="ieee")
    t31 = tl.dot(l32, a21, input_precision="ieee") + tl.dot(l33, a31, input_precision="ieee")

    l20 = -(tl.dot(t20, l00, input_precision="ieee") + tl.dot(t21, l10, input_precision="ieee"))
    l21 = -tl.dot(t21, l11, input_precision="ieee")
    l30 = -(tl.dot(t30, l00, input_precision="ieee") + tl.dot(t31, l10, input_precision="ieee"))
    l31 = -tl.dot(t31, l11, input_precision="ieee")

    l00b = l00.to(tl.bfloat16)
    l10b = l10.to(tl.bfloat16)
    l11b = l11.to(tl.bfloat16)
    l20b = l20.to(tl.bfloat16)
    l21b = l21.to(tl.bfloat16)
    l22b = l22.to(tl.bfloat16)
    l30b = l30.to(tl.bfloat16)
    l31b = l31.to(tl.bfloat16)
    l32b = l32.to(tl.bfloat16)
    l33b = l33.to(tl.bfloat16)

    w0 = tl.dot(l00b, ks0)
    w1 = tl.dot(l10b, ks0) + tl.dot(l11b, ks1)
    w2 = tl.dot(l20b, ks0) + tl.dot(l21b, ks1) + tl.dot(l22b, ks2)
    w3 = tl.dot(l30b, ks0) + tl.dot(l31b, ks1) + tl.dot(l32b, ks2) + tl.dot(l33b, ks3)

    u0 = tl.dot(l00b, vs0)
    u1 = tl.dot(l10b, vs0) + tl.dot(l11b, vs1)
    u2 = tl.dot(l20b, vs0) + tl.dot(l21b, vs1) + tl.dot(l22b, vs2)
    u3 = tl.dot(l30b, vs0) + tl.dot(l31b, vs1) + tl.dot(l32b, vs2) + tl.dot(l33b, vs3)

    tl.store(
        w_out_ptr + (r0[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        w0.to(tl.bfloat16),
        mask=v0m[:, None],
    )
    tl.store(
        w_out_ptr + (r1[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        w1.to(tl.bfloat16),
        mask=v1m[:, None],
    )
    tl.store(
        w_out_ptr + (r2[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        w2.to(tl.bfloat16),
        mask=v2m[:, None],
    )
    tl.store(
        w_out_ptr + (r3[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        w3.to(tl.bfloat16),
        mask=v3m[:, None],
    )
    tl.store(
        u_out_ptr + (r0[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        u0.to(tl.bfloat16),
        mask=v0m[:, None],
    )
    tl.store(
        u_out_ptr + (r1[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        u1.to(tl.bfloat16),
        mask=v1m[:, None],
    )
    tl.store(
        u_out_ptr + (r2[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        u2.to(tl.bfloat16),
        mask=v2m[:, None],
    )
    tl.store(
        u_out_ptr + (r3[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        u3.to(tl.bfloat16),
        mask=v3m[:, None],
    )


@triton.jit
def _qwen4_gdn_wy_s1_norm_kkt_kernel(
    qkv_conv_ptr,
    qkvzba_ptr,
    a_log_ptr,
    dt_bias_ptr,
    query_start_loc_ptr,
    q_norm_out_ptr,
    k_norm_out_ptr,
    g_cum_out_ptr,
    a_mat_out_ptr,
    stride_qkvzba_row,
    N_K_HEADS: tl.constexpr = 2,
    N_V_HEADS: tl.constexpr = 6,
):
    """4-Stage WY Prep Stage 1: L2-norm Q/K, cumsum decay g_cum, and 64x128x64 TC K@K^T -> A64."""
    V_PER_K: tl.constexpr = N_V_HEADS // N_K_HEADS
    Q_DIM: tl.constexpr = N_K_HEADS * 128
    V_DIM: tl.constexpr = N_V_HEADS * 128
    CONV_DIM: tl.constexpr = Q_DIM * 2 + V_DIM
    B_OFF: tl.constexpr = CONV_DIM + V_DIM
    A_OFF: tl.constexpr = B_OFF + N_V_HEADS

    seq_idx = tl.program_id(0).to(tl.int64)
    chunk_idx = tl.program_id(1).to(tl.int64)
    v_head = tl.program_id(2).to(tl.int64)
    k_head = v_head // V_PER_K

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    c_start = q_start + chunk_idx * 64
    if c_start >= q_end:
        return

    offs64 = tl.arange(0, 64)
    offs_d = tl.arange(0, 128)
    rows = c_start + offs64
    vm = rows < q_end

    q = tl.load(
        qkv_conv_ptr + rows[:, None] * CONV_DIM + k_head * 128 + offs_d[None, :],
        mask=vm[:, None],
        other=0.0,
    ).to(tl.float32)
    q = q * tl.rsqrt(tl.sum(q * q, axis=1, keep_dims=True) + 1.0e-6) * 0.08838834764831845
    tl.store(
        q_norm_out_ptr + (rows[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        q.to(tl.bfloat16),
        mask=vm[:, None],
    )

    k = tl.load(
        qkv_conv_ptr + rows[:, None] * CONV_DIM + Q_DIM + k_head * 128 + offs_d[None, :],
        mask=vm[:, None],
        other=0.0,
    ).to(tl.float32)
    k = k * tl.rsqrt(tl.sum(k * k, axis=1, keep_dims=True) + 1.0e-6)
    k_bf16 = k.to(tl.bfloat16)
    tl.store(
        k_norm_out_ptr + (rows[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        k_bf16,
        mask=vm[:, None],
    )

    neg_a = -tl.exp(tl.load(a_log_ptr + v_head).to(tl.float32))
    dt_bias = tl.load(dt_bias_ptr + v_head).to(tl.float32)
    b_raw = tl.load(
        qkvzba_ptr + rows * stride_qkvzba_row + B_OFF + v_head, mask=vm, other=0.0
    ).to(tl.float32)
    a_raw = tl.load(
        qkvzba_ptr + rows * stride_qkvzba_row + A_OFF + v_head, mask=vm, other=0.0
    ).to(tl.float32)
    beta = tl.where(vm, tl.sigmoid(b_raw), 0.0)
    sp_in = a_raw + dt_bias
    softplus = tl.where(sp_in > 20.0, sp_in, tl.log(1.0 + tl.exp(sp_in)))
    g_step = tl.where(vm, neg_a * softplus, 0.0)
    g_cum = tl.cumsum(g_step, axis=0)
    tl.store(g_cum_out_ptr + rows * N_V_HEADS + v_head, g_cum, mask=vm)

    kkt = tl.dot(k_bf16, tl.trans(k_bf16))
    sl64 = offs64[:, None] > offs64[None, :]
    g_diff = tl.where(sl64, g_cum[:, None] - g_cum[None, :], -1.0e20)
    a64 = tl.where(sl64, beta[:, None] * tl.exp(g_diff) * kkt, 0.0)

    chunk_slot = (c_start // 64) + seq_idx
    a_base = a_mat_out_ptr + (chunk_slot * N_V_HEADS + v_head) * (64 * 64)
    tl.store(a_base + offs64[:, None] * 64 + offs64[None, :], a64)


@triton.jit
def _qwen4_gdn_wy_s2a_inv16_kernel(
    a_mat_ptr,
    query_start_loc_ptr,
    N_V_HEADS: tl.constexpr = 6,
):
    """4-Stage WY Prep Stage 2A: 4x-parallel exact 16x16 in-register forward substitution."""
    seq_idx = tl.program_id(0).to(tl.int64)
    cb = tl.program_id(1).to(tl.int64)
    v_head = tl.program_id(2).to(tl.int64)
    chunk_idx = cb // 4
    blk_id = cb % 4

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    c_start = q_start + chunk_idx * 64
    if c_start >= q_end:
        return

    chunk_slot = (c_start // 64) + seq_idx
    a_base = a_mat_ptr + (chunk_slot * N_V_HEADS + v_head) * (64 * 64)
    o16 = tl.arange(0, 16)
    off = blk_id * 16
    ptrs = a_base + (off + o16[:, None]) * 64 + (off + o16[None, :])
    a_bb = tl.load(ptrs)
    l_bb = _qwen4_gdn_inv16_inreg(a_bb)
    tl.store(ptrs, l_bb)


@triton.jit
def _qwen4_gdn_wy_s2b_merge_kernel(
    a_mat_ptr,
    l64_bf16_out_ptr,
    query_start_loc_ptr,
    N_V_HEADS: tl.constexpr = 6,
):
    """4-Stage WY Prep Stage 2B: exact IEEE-FP32 16->32->64 block-triangular merge -> L64 BF16."""
    seq_idx = tl.program_id(0).to(tl.int64)
    chunk_idx = tl.program_id(1).to(tl.int64)
    v_head = tl.program_id(2).to(tl.int64)

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    c_start = q_start + chunk_idx * 64
    if c_start >= q_end:
        return

    chunk_slot = (c_start // 64) + seq_idx
    a_base = a_mat_ptr + (chunk_slot * N_V_HEADS + v_head) * (64 * 64)
    l_base = l64_bf16_out_ptr + (chunk_slot * N_V_HEADS + v_head) * (64 * 64)
    o16 = tl.arange(0, 16)

    l00 = tl.load(a_base + (0 + o16[:, None]) * 64 + (0 + o16[None, :]))
    l11 = tl.load(a_base + (16 + o16[:, None]) * 64 + (16 + o16[None, :]))
    l22 = tl.load(a_base + (32 + o16[:, None]) * 64 + (32 + o16[None, :]))
    l33 = tl.load(a_base + (48 + o16[:, None]) * 64 + (48 + o16[None, :]))
    a10 = tl.load(a_base + (16 + o16[:, None]) * 64 + (0 + o16[None, :]))
    a20 = tl.load(a_base + (32 + o16[:, None]) * 64 + (0 + o16[None, :]))
    a21 = tl.load(a_base + (32 + o16[:, None]) * 64 + (16 + o16[None, :]))
    a30 = tl.load(a_base + (48 + o16[:, None]) * 64 + (0 + o16[None, :]))
    a31 = tl.load(a_base + (48 + o16[:, None]) * 64 + (16 + o16[None, :]))
    a32 = tl.load(a_base + (48 + o16[:, None]) * 64 + (32 + o16[None, :]))

    l10 = -tl.dot(tl.dot(l11, a10, input_precision="ieee"), l00, input_precision="ieee")
    l32 = -tl.dot(tl.dot(l33, a32, input_precision="ieee"), l22, input_precision="ieee")
    t20 = tl.dot(l22, a20, input_precision="ieee")
    t21 = tl.dot(l22, a21, input_precision="ieee")
    t30 = tl.dot(l32, a20, input_precision="ieee") + tl.dot(l33, a30, input_precision="ieee")
    t31 = tl.dot(l32, a21, input_precision="ieee") + tl.dot(l33, a31, input_precision="ieee")
    l20 = -(tl.dot(t20, l00, input_precision="ieee") + tl.dot(t21, l10, input_precision="ieee"))
    l21 = -tl.dot(t21, l11, input_precision="ieee")
    l30 = -(tl.dot(t30, l00, input_precision="ieee") + tl.dot(t31, l10, input_precision="ieee"))
    l31 = -tl.dot(t31, l11, input_precision="ieee")

    z16 = tl.zeros([16, 16], dtype=tl.bfloat16)
    tl.store(l_base + (0 + o16[:, None]) * 64 + (0 + o16[None, :]), l00.to(tl.bfloat16))
    tl.store(l_base + (0 + o16[:, None]) * 64 + (16 + o16[None, :]), z16)
    tl.store(l_base + (0 + o16[:, None]) * 64 + (32 + o16[None, :]), z16)
    tl.store(l_base + (0 + o16[:, None]) * 64 + (48 + o16[None, :]), z16)
    tl.store(l_base + (16 + o16[:, None]) * 64 + (0 + o16[None, :]), l10.to(tl.bfloat16))
    tl.store(l_base + (16 + o16[:, None]) * 64 + (16 + o16[None, :]), l11.to(tl.bfloat16))
    tl.store(l_base + (16 + o16[:, None]) * 64 + (32 + o16[None, :]), z16)
    tl.store(l_base + (16 + o16[:, None]) * 64 + (48 + o16[None, :]), z16)
    tl.store(l_base + (32 + o16[:, None]) * 64 + (0 + o16[None, :]), l20.to(tl.bfloat16))
    tl.store(l_base + (32 + o16[:, None]) * 64 + (16 + o16[None, :]), l21.to(tl.bfloat16))
    tl.store(l_base + (32 + o16[:, None]) * 64 + (32 + o16[None, :]), l22.to(tl.bfloat16))
    tl.store(l_base + (32 + o16[:, None]) * 64 + (48 + o16[None, :]), z16)
    tl.store(l_base + (48 + o16[:, None]) * 64 + (0 + o16[None, :]), l30.to(tl.bfloat16))
    tl.store(l_base + (48 + o16[:, None]) * 64 + (16 + o16[None, :]), l31.to(tl.bfloat16))
    tl.store(l_base + (48 + o16[:, None]) * 64 + (32 + o16[None, :]), l32.to(tl.bfloat16))
    tl.store(l_base + (48 + o16[:, None]) * 64 + (48 + o16[None, :]), l33.to(tl.bfloat16))


@triton.jit
def _qwen4_gdn_wy_s3_apply_wu_kernel(
    qkv_conv_ptr,
    qkvzba_ptr,
    k_norm_ptr,
    g_cum_ptr,
    l64_bf16_ptr,
    query_start_loc_ptr,
    w_out_ptr,
    u_out_ptr,
    stride_qkvzba_row,
    N_K_HEADS: tl.constexpr = 2,
    N_V_HEADS: tl.constexpr = 6,
):
    """4-Stage WY Prep Stage 3: two full 64x64x128 TC GEMMs W = L @ k_scaled, U = L @ v_scaled."""
    Q_DIM: tl.constexpr = N_K_HEADS * 128
    V_DIM: tl.constexpr = N_V_HEADS * 128
    CONV_DIM: tl.constexpr = Q_DIM * 2 + V_DIM
    B_OFF: tl.constexpr = CONV_DIM + V_DIM

    seq_idx = tl.program_id(0).to(tl.int64)
    chunk_idx = tl.program_id(1).to(tl.int64)
    v_head = tl.program_id(2).to(tl.int64)

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    c_start = q_start + chunk_idx * 64
    if c_start >= q_end:
        return

    offs64 = tl.arange(0, 64)
    offs_d = tl.arange(0, 128)
    rows = c_start + offs64
    vm = rows < q_end
    chunk_slot = (c_start // 64) + seq_idx

    l64 = tl.load(
        l64_bf16_ptr
        + (chunk_slot * N_V_HEADS + v_head) * (64 * 64)
        + offs64[:, None] * 64
        + offs64[None, :]
    )
    b_raw = tl.load(
        qkvzba_ptr + rows * stride_qkvzba_row + B_OFF + v_head, mask=vm, other=0.0
    ).to(tl.float32)
    beta = tl.where(vm, tl.sigmoid(b_raw), 0.0)
    g_cum = tl.load(g_cum_ptr + rows * N_V_HEADS + v_head, mask=vm, other=0.0)

    k = tl.load(
        k_norm_ptr + (rows[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        mask=vm[:, None],
        other=0.0,
    ).to(tl.float32)
    w = tl.dot(l64, (k * (beta * tl.exp(g_cum))[:, None]).to(tl.bfloat16))
    tl.store(
        w_out_ptr + (rows[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        w.to(tl.bfloat16),
        mask=vm[:, None],
    )

    v = tl.load(
        qkv_conv_ptr + rows[:, None] * CONV_DIM + Q_DIM * 2 + v_head * 128 + offs_d[None, :],
        mask=vm[:, None],
        other=0.0,
    ).to(tl.float32)
    u = tl.dot(l64, (v * beta[:, None]).to(tl.bfloat16))
    tl.store(
        u_out_ptr + (rows[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        u.to(tl.bfloat16),
        mask=vm[:, None],
    )


def _run_qwen4_gdn_chunk_wy_prep(
    qkv_conv_buf: torch.Tensor,
    qkvzba: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    query_start_loc: torch.Tensor,
    gdn_wy_ws: dict[str, torch.Tensor],
    *,
    num_seqs: int,
    max_chunks: int,
    total_rows: int,
    n_k_heads: int,
    n_v_heads: int,
) -> None:
    """Run 4-stage zero-spill IEEE WY prep (aliasing idle h_chunks) or single-kernel fallback."""
    h_chunks = gdn_wy_ws.get("h_chunks")
    needed_slots = (total_rows + 63) // 64 + num_seqs
    needed_bf16 = needed_slots * n_v_heads * 12288
    if (
        num_seqs * max_chunks >= 4
        and h_chunks is not None
        and h_chunks.dtype == torch.bfloat16
        and h_chunks.is_contiguous()
        and h_chunks.numel() >= needed_bf16
    ):
        # Disjoint byte regions inside idle h_chunks (32KB/slot): [0..16KB) FP32 A64, [16KB..24KB) BF16 L64.
        a_mat = h_chunks.view(torch.float32).view(-1)[: needed_slots * n_v_heads * 4096]
        l64_buf = h_chunks.view(-1)[needed_slots * n_v_heads * 8192 : needed_bf16]
        _qwen4_gdn_wy_s1_norm_kkt_kernel[(num_seqs, max_chunks, n_v_heads)](
            qkv_conv_buf,
            qkvzba,
            a_log,
            dt_bias,
            query_start_loc,
            gdn_wy_ws["q_norm"],
            gdn_wy_ws["k_norm"],
            gdn_wy_ws["g_cum"],
            a_mat,
            qkvzba.stride(0),
            N_K_HEADS=n_k_heads,
            N_V_HEADS=n_v_heads,
            num_warps=4,
        )
        _qwen4_gdn_wy_s2a_inv16_kernel[(num_seqs, max_chunks * 4, n_v_heads)](
            a_mat,
            query_start_loc,
            N_V_HEADS=n_v_heads,
            num_warps=1,
        )
        _qwen4_gdn_wy_s2b_merge_kernel[(num_seqs, max_chunks, n_v_heads)](
            a_mat,
            l64_buf,
            query_start_loc,
            N_V_HEADS=n_v_heads,
            num_warps=2,
        )
        _qwen4_gdn_wy_s3_apply_wu_kernel[(num_seqs, max_chunks, n_v_heads)](
            qkv_conv_buf,
            qkvzba,
            gdn_wy_ws["k_norm"],
            gdn_wy_ws["g_cum"],
            l64_buf,
            query_start_loc,
            gdn_wy_ws["w"],
            gdn_wy_ws["u"],
            qkvzba.stride(0),
            N_K_HEADS=n_k_heads,
            N_V_HEADS=n_v_heads,
            num_warps=4,
        )
        return
    _qwen4_gdn_chunk_wy_prep_kernel[(num_seqs, max_chunks, n_v_heads)](
        qkv_conv_buf,
        qkvzba,
        a_log,
        dt_bias,
        query_start_loc,
        gdn_wy_ws["q_norm"],
        gdn_wy_ws["k_norm"],
        gdn_wy_ws["g_cum"],
        gdn_wy_ws["w"],
        gdn_wy_ws["u"],
        qkvzba.stride(0),
        CHUNK=64,
        N_K_HEADS=n_k_heads,
        N_V_HEADS=n_v_heads,
        num_warps=4,
    )


@triton.jit
def _qwen4_causal_conv1d_save_checkpoints_kernel(
    qkvzba_ptr,
    conv_state_ptr,
    save_conv_state_ptr,
    save_slot_ids_ptr,
    query_start_loc_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    stride_in_row,
    stride_state_slot,
    CONV_DIM: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Save exact 3-tap conv1d states at any APC checkpoint row(s) inside a chunk."""
    seq_idx = tl.program_id(0).to(tl.int64)
    t_blk = tl.program_id(1).to(tl.int64)
    c_blk = tl.program_id(2).to(tl.int64)
    c = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < CONV_DIM

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    t_start = q_start + t_blk * BLOCK_T
    if t_start >= q_end:
        return

    offs_t = tl.arange(0, BLOCK_T)
    rows_t = t_start + offs_t
    valid_t = rows_t < q_end
    save_ids_t = tl.load(save_slot_ids_ptr + rows_t, mask=valid_t, other=-1)
    if tl.max(save_ids_t, axis=0) < 0:
        return

    slot = tl.load(req_slot_ids_ptr + q_start).to(tl.int64)
    start_pos = tl.load(positions_ptr + q_start).to(tl.int32)
    state_base = conv_state_ptr + slot * stride_state_slot + c * 3

    for local_m in range(0, BLOCK_T):
        row_m = t_start + local_m
        if row_m < q_end:
            save_slot = tl.load(save_slot_ids_ptr + row_m).to(tl.int64)
            if save_slot >= 0:
                rel = row_m - q_start
                s2 = tl.load(qkvzba_ptr + row_m * stride_in_row + c, mask=mask, other=0.0).to(
                    tl.bfloat16
                )
                if rel >= 1:
                    s1 = tl.load(
                        qkvzba_ptr + (row_m - 1) * stride_in_row + c, mask=mask, other=0.0
                    ).to(tl.bfloat16)
                elif start_pos > 0:
                    s1 = tl.load(state_base + 2, mask=mask, other=0.0).to(tl.bfloat16)
                else:
                    s1 = tl.zeros([BLOCK_C], dtype=tl.bfloat16)

                if rel >= 2:
                    s0 = tl.load(
                        qkvzba_ptr + (row_m - 2) * stride_in_row + c, mask=mask, other=0.0
                    ).to(tl.bfloat16)
                elif rel == 1:
                    if start_pos > 0:
                        s0 = tl.load(state_base + 2, mask=mask, other=0.0).to(tl.bfloat16)
                    else:
                        s0 = tl.zeros([BLOCK_C], dtype=tl.bfloat16)
                else:
                    if start_pos > 0:
                        s0 = tl.load(state_base + 1, mask=mask, other=0.0).to(tl.bfloat16)
                    else:
                        s0 = tl.zeros([BLOCK_C], dtype=tl.bfloat16)

                save_base = save_conv_state_ptr + save_slot * stride_state_slot + c * 3
                tl.store(save_base + 0, s0, mask=mask)
                tl.store(save_base + 1, s1, mask=mask)
                tl.store(save_base + 2, s2, mask=mask)


@triton.jit
def _qwen4_gdn_chunk_recurrence_kernel(
    q_norm_ptr,
    k_norm_ptr,
    g_cum_ptr,
    w_ptr,
    u_ptr,
    ssm_state_ptr,
    query_start_loc_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    attn_out_ptr,
    save_ssm_state_ptr,
    save_slot_ids_ptr,
    stride_ssm_slot,
    stride_ssm_head,
    CHUNK: tl.constexpr,
    BLOCK_V: tl.constexpr,
    N_V_HEADS: tl.constexpr = 6,
    HAS_SAVE_STATES: tl.constexpr = False,
):
    V_DIM: tl.constexpr = N_V_HEADS * 128
    seq_idx = tl.program_id(0).to(tl.int64)
    hv_tile = tl.program_id(1).to(tl.int64)
    v_head = hv_tile // (128 // BLOCK_V)
    v_blk = hv_tile % (128 // BLOCK_V)

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    if q_start >= q_end:
        return

    slot = tl.load(req_slot_ids_ptr + q_start).to(tl.int64)
    start_pos = tl.load(positions_ptr + q_start).to(tl.int32)
    offs_k = tl.arange(0, 128)
    offs_v = v_blk * BLOCK_V + tl.arange(0, BLOCK_V)
    offs_c = tl.arange(0, CHUNK)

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

    causal = offs_c[:, None] >= offs_c[None, :]
    num_chunks = (q_end - q_start + CHUNK - 1) // CHUNK
    for ci in range(0, num_chunks):
        c_start = q_start + ci * CHUNK
        rows = c_start + offs_c
        valid = rows < q_end
        last_row = tl.minimum(c_start + CHUNK, q_end) - 1

        q = tl.load(
            q_norm_ptr + (rows[:, None] * N_V_HEADS + v_head) * 128 + offs_k[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        k = tl.load(
            k_norm_ptr + (rows[:, None] * N_V_HEADS + v_head) * 128 + offs_k[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        w = tl.load(
            w_ptr + (rows[:, None] * N_V_HEADS + v_head) * 128 + offs_k[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        u = tl.load(
            u_ptr + (rows[:, None] * N_V_HEADS + v_head) * 128 + offs_v[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(tl.float32)
        g_cum = tl.load(g_cum_ptr + rows * N_V_HEADS + v_head, mask=valid, other=0.0)
        g_last = tl.load(g_cum_ptr + last_row * N_V_HEADS + v_head)

        state_bf16 = state.to(tl.bfloat16)
        v_new = u - tl.dot(w, state_bf16)
        v_new_bf16 = v_new.to(tl.bfloat16)

        o_inter = tl.dot(q, state_bf16) * tl.exp(g_cum)[:, None]
        qkt = tl.dot(q, tl.trans(k))
        g_diff = tl.where(causal, g_cum[:, None] - g_cum[None, :], -1.0e20)
        attn = tl.where(causal, qkt * tl.exp(g_diff), 0.0).to(tl.bfloat16)
        o_intra = tl.dot(attn, v_new_bf16)

        tl.store(
            attn_out_ptr + rows[:, None] * V_DIM + v_head * 128 + offs_v[None, :],
            (o_inter + o_intra).to(tl.bfloat16),
            mask=valid[:, None],
        )

        k_decay = (
            k.to(tl.float32) * tl.where(valid, tl.exp(g_last - g_cum), 0.0)[:, None]
        ).to(tl.bfloat16)
        state = state * tl.exp(g_last) + tl.dot(tl.trans(k_decay), v_new_bf16)
        if HAS_SAVE_STATES:
            save_slot = tl.load(save_slot_ids_ptr + last_row).to(tl.int64)
            if save_slot >= 0:
                save_ptrs = (
                    save_ssm_state_ptr
                    + save_slot * stride_ssm_slot
                    + v_head * stride_ssm_head
                    + offs_v[None, :] * 128
                    + offs_k[:, None]
                )
                tl.store(save_ptrs, state.to(save_ssm_state_ptr.dtype.element_ty))

    tl.store(ssm_ptrs, state.to(ssm_state_ptr.dtype.element_ty))


@triton.jit
def _qwen4_gdn_chunk_stage1_recurrence_kernel(
    k_norm_ptr,
    g_cum_ptr,
    w_ptr,
    u_inout_ptr,
    ssm_state_ptr,
    query_start_loc_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    h_chunks_ptr,
    save_ssm_state_ptr,
    save_slot_ids_ptr,
    stride_ssm_slot,
    stride_ssm_head,
    CHUNK: tl.constexpr,
    BLOCK_V: tl.constexpr,
    N_V_HEADS: tl.constexpr = 6,
    HAS_SAVE_STATES: tl.constexpr = False,
):
    """Stage 1 of 2-stage FLA chunk recurrence: serial state scan only.

    Snapshots chunk-entry states into ``h_chunks_ptr`` and overwrites
    ``u_inout_ptr`` in-place with ``v_new = u - w @ state`` so Stage 2 can
    compute ``o_inter + o_intra`` in parallel across all chunks and heads.
    """
    seq_idx = tl.program_id(0).to(tl.int64)
    hv_tile = tl.program_id(1).to(tl.int64)
    v_head = hv_tile // (128 // BLOCK_V)
    v_blk = hv_tile % (128 // BLOCK_V)

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    if q_start >= q_end:
        return

    slot = tl.load(req_slot_ids_ptr + q_start).to(tl.int64)
    start_pos = tl.load(positions_ptr + q_start).to(tl.int32)
    offs_k = tl.arange(0, 128)
    offs_v = v_blk * BLOCK_V + tl.arange(0, BLOCK_V)
    offs_c = tl.arange(0, CHUNK)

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

    num_chunks = (q_end - q_start + CHUNK - 1) // CHUNK
    for ci in range(0, num_chunks):
        c_start = q_start + ci * CHUNK
        rows = c_start + offs_c
        valid = rows < q_end
        last_row = tl.minimum(c_start + CHUNK, q_end) - 1

        state_bf16 = state.to(tl.bfloat16)
        chunk_slot = (c_start // CHUNK) + seq_idx
        h_ptrs = (
            h_chunks_ptr
            + ((chunk_slot * N_V_HEADS + v_head) * 128 + offs_k[:, None]) * 128
            + offs_v[None, :]
        )
        tl.store(h_ptrs, state_bf16)

        k = tl.load(
            k_norm_ptr + (rows[:, None] * N_V_HEADS + v_head) * 128 + offs_k[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        w = tl.load(
            w_ptr + (rows[:, None] * N_V_HEADS + v_head) * 128 + offs_k[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        u_ptrs = u_inout_ptr + (rows[:, None] * N_V_HEADS + v_head) * 128 + offs_v[None, :]
        u = tl.load(u_ptrs, mask=valid[:, None], other=0.0).to(tl.float32)
        g_cum = tl.load(g_cum_ptr + rows * N_V_HEADS + v_head, mask=valid, other=0.0)
        g_last = tl.load(g_cum_ptr + last_row * N_V_HEADS + v_head)

        v_new_bf16 = (u - tl.dot(w, state_bf16)).to(tl.bfloat16)
        tl.store(u_ptrs, v_new_bf16, mask=valid[:, None])

        k_decay = (
            k.to(tl.float32) * tl.where(valid, tl.exp(g_last - g_cum), 0.0)[:, None]
        ).to(tl.bfloat16)
        state = state * tl.exp(g_last) + tl.dot(tl.trans(k_decay), v_new_bf16)
        if HAS_SAVE_STATES:
            save_slot = tl.load(save_slot_ids_ptr + last_row).to(tl.int64)
            if save_slot >= 0:
                save_ptrs = (
                    save_ssm_state_ptr
                    + save_slot * stride_ssm_slot
                    + v_head * stride_ssm_head
                    + offs_v[None, :] * 128
                    + offs_k[:, None]
                )
                tl.store(save_ptrs, state.to(save_ssm_state_ptr.dtype.element_ty))

    tl.store(ssm_ptrs, state.to(ssm_state_ptr.dtype.element_ty))


@triton.jit
def _qwen4_gdn_chunk_stage2_output_kernel(
    q_norm_ptr,
    k_norm_ptr,
    g_cum_ptr,
    h_chunks_ptr,
    v_new_ptr,
    query_start_loc_ptr,
    attn_out_ptr,
    CHUNK: tl.constexpr,
    N_V_HEADS: tl.constexpr = 6,
):
    """Stage 2 of 2-stage FLA chunk recurrence: fully parallel o_inter + o_intra."""
    V_DIM: tl.constexpr = N_V_HEADS * 128
    seq_idx = tl.program_id(0).to(tl.int64)
    chunk_idx = tl.program_id(1).to(tl.int64)
    v_head = tl.program_id(2).to(tl.int64)

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    c_start = q_start + chunk_idx * CHUNK
    if c_start >= q_end:
        return

    offs_c = tl.arange(0, CHUNK)
    rows = c_start + offs_c
    valid = rows < q_end
    offs_d = tl.arange(0, 128)

    q = tl.load(
        q_norm_ptr + (rows[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        mask=valid[:, None],
        other=0.0,
    )
    k = tl.load(
        k_norm_ptr + (rows[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        mask=valid[:, None],
        other=0.0,
    )
    v_new = tl.load(
        v_new_ptr + (rows[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        mask=valid[:, None],
        other=0.0,
    )
    g_cum = tl.load(g_cum_ptr + rows * N_V_HEADS + v_head, mask=valid, other=0.0)

    chunk_slot = (c_start // CHUNK) + seq_idx
    h_mat = tl.load(
        h_chunks_ptr
        + ((chunk_slot * N_V_HEADS + v_head) * 128 + offs_d[:, None]) * 128
        + offs_d[None, :]
    )
    o_inter = tl.dot(q, h_mat) * tl.exp(g_cum)[:, None]

    causal = offs_c[:, None] >= offs_c[None, :]
    qkt = tl.dot(q, tl.trans(k))
    g_diff = tl.where(causal, g_cum[:, None] - g_cum[None, :], -1.0e20)
    attn = tl.where(causal, qkt * tl.exp(g_diff), 0.0).to(tl.bfloat16)
    o_intra = tl.dot(attn, v_new)

    tl.store(
        attn_out_ptr + rows[:, None] * V_DIM + v_head * 128 + offs_d[None, :],
        (o_inter + o_intra).to(tl.bfloat16),
        mask=valid[:, None],
    )


@triton.jit
def _qwen4_gdn_save_any_checkpoints_kernel(
    k_norm_ptr,
    g_cum_ptr,
    h_chunks_ptr,
    v_new_ptr,
    save_ssm_state_ptr,
    save_slot_ids_ptr,
    query_start_loc_ptr,
    stride_ssm_slot,
    stride_ssm_head,
    CHUNK: tl.constexpr,
    N_V_HEADS: tl.constexpr = 6,
):
    """Save exact GDN SSM checkpoints at arbitrary (including non-64-aligned) token rows.

    Runs in parallel across all `(seq, chunk, v_head)` blocks after Stage 1 populates
    `h_chunks` and `v_new`. Chunks with no checkpoint exit after one 64-int scan, while
    chunks with an interior checkpoint reconstruct the exact prefix state via
    `h_entry * exp(g_m) + sum_{j<=m} (k_j * exp(g_m - g_j)) @ v_new_j^T`.
    """
    seq_idx = tl.program_id(0).to(tl.int64)
    chunk_idx = tl.program_id(1).to(tl.int64)
    v_head = tl.program_id(2).to(tl.int64)

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    c_start = q_start + chunk_idx * CHUNK
    if c_start >= q_end:
        return

    offs_c = tl.arange(0, CHUNK)
    rows = c_start + offs_c
    valid = rows < q_end
    save_ids = tl.load(save_slot_ids_ptr + rows, mask=valid, other=-1)
    if tl.max(save_ids, axis=0) < 0:
        return

    offs_d = tl.arange(0, 128)
    chunk_slot = (c_start // CHUNK) + seq_idx
    h_entry = tl.load(
        h_chunks_ptr
        + ((chunk_slot * N_V_HEADS + v_head) * 128 + offs_d[:, None]) * 128
        + offs_d[None, :]
    ).to(tl.float32)
    k = tl.load(
        k_norm_ptr + (rows[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        mask=valid[:, None],
        other=0.0,
    ).to(tl.float32)
    v_new = tl.load(
        v_new_ptr + (rows[:, None] * N_V_HEADS + v_head) * 128 + offs_d[None, :],
        mask=valid[:, None],
        other=0.0,
    )
    g_cum = tl.load(g_cum_ptr + rows * N_V_HEADS + v_head, mask=valid, other=0.0)

    for local_m in range(0, CHUNK):
        row_m = c_start + local_m
        if row_m < q_end:
            save_slot = tl.load(save_slot_ids_ptr + row_m).to(tl.int64)
            if save_slot >= 0:
                g_m = tl.load(g_cum_ptr + row_m * N_V_HEADS + v_head)
                in_prefix = offs_c <= local_m
                k_dec = (k * tl.where(in_prefix, tl.exp(g_m - g_cum), 0.0)[:, None]).to(tl.bfloat16)
                state_m = h_entry * tl.exp(g_m) + tl.dot(tl.trans(k_dec), v_new)
                save_ptrs = (
                    save_ssm_state_ptr
                    + save_slot * stride_ssm_slot
                    + v_head * stride_ssm_head
                    + offs_d[None, :] * 128
                    + offs_d[:, None]
                )
                tl.store(save_ptrs, state_m.to(save_ssm_state_ptr.dtype.element_ty))


class Qwen4MixedSplit(NamedTuple):
    short_count: int
    split_row: int
    short_max_q: int
    long_max_q: int
    long_query_start_loc: torch.Tensor

