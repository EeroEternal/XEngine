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
import torch.nn.functional as F
import triton
import triton.language as tl

from xengine_worker.kernels_sail.qwen4_exp_ops.norm_and_hc import (
    _get_sail_moe_ep_align_fn,
)

#    - Decode (rows <= 16): BLOCK_N=8, BLOCK_K=256 fused GEMV
#    - Batched / Prefill (rows > 16): 100% GPU Triton Grouped Tensor-Core GEMM
# ---------------------------------------------------------------------------


def max_qwen4_moe_tiles(rows: int, top_k: int = 10, num_experts: int = 512, block_m: int = 16) -> int:
    pairs = rows * top_k
    return min(pairs, (pairs // block_m) + num_experts)


@triton.jit
def _qwen4_moe_router_shared_prep_kernel(
    rsgu_ptr,
    topk_w_out_ptr,
    topk_ids_out_ptr,
    shared_mid_out_ptr,
    shared_gate_out_ptr,
    stride_rsgu_row,
    NUM_EXPERTS: tl.constexpr,
    TOP_K: tl.constexpr,
    INTER_LOCAL: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    row_ptr = rsgu_ptr + row * stride_rsgu_row

    # 1. Shared-expert gate + SwiGLU (inter_local = 80, BLOCK_I = 128)
    s_gate_raw = tl.load(row_ptr + NUM_EXPERTS).to(tl.float32)
    tl.store(shared_gate_out_ptr + row, tl.sigmoid(s_gate_raw))

    i_offs = tl.arange(0, BLOCK_I)
    i_mask = i_offs < INTER_LOCAL
    s_g = tl.load(row_ptr + NUM_EXPERTS + 1 + i_offs, mask=i_mask, other=0.0).to(tl.float32)
    s_u = tl.load(row_ptr + NUM_EXPERTS + 1 + INTER_LOCAL + i_offs, mask=i_mask, other=0.0).to(
        tl.float32
    )
    s_mid = (s_g * tl.sigmoid(s_g)) * s_u
    tl.store(shared_mid_out_ptr + row * INTER_LOCAL + i_offs, s_mid.to(tl.bfloat16), mask=i_mask)

    # 2. Exact FP32 softmax + Top-K + normalize (NUM_EXPERTS = 512, TOP_K = 10)
    e_offs = tl.arange(0, NUM_EXPERTS)
    logits = tl.load(row_ptr + e_offs).to(tl.float32)
    m = tl.max(logits, axis=0)
    exps = tl.exp(logits - m)
    probs = exps / tl.sum(exps, axis=0)

    cur = probs
    w_sum = 0.0
    out_w_base = topk_w_out_ptr + row * TOP_K
    out_i_base = topk_ids_out_ptr + row * TOP_K
    for k in tl.static_range(0, TOP_K):
        val = tl.max(cur, axis=0)
        idx = tl.argmax(cur, axis=0)
        tl.store(out_w_base + k, val)
        tl.store(out_i_base + k, idx.to(tl.int32))
        w_sum += val
        cur = tl.where(e_offs == idx, -1.0, cur)

    inv_sum = tl.where(w_sum > 0.0, 1.0 / w_sum, 0.0)
    for k in tl.static_range(0, TOP_K):
        v = tl.load(out_w_base + k)
        tl.store(out_w_base + k, v * inv_sum)


@triton.jit
def _qwen4_moe_prefix_tiles_kernel(
    counts_ptr,
    tile_beg_ptr,
    tile_cnt_ptr,
    cursor_ptr,
    num_valid_tiles_ptr,
    NUM_EXPERTS: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    e = tl.arange(0, NUM_EXPERTS)
    c = tl.load(counts_ptr + e)
    tiles = (c + BLOCK_M - 1) // BLOCK_M
    tile_end = tl.cumsum(tiles, axis=0)
    tile_beg = tile_end - tiles
    tl.store(tile_beg_ptr + e, tile_beg)
    tl.store(tile_cnt_ptr + e, tiles)
    tl.store(cursor_ptr + e, tl.zeros([NUM_EXPERTS], dtype=tl.int32))
    tl.store(num_valid_tiles_ptr, tl.sum(tiles, axis=0))


@triton.jit
def _qwen4_moe_fill_tiles_kernel(
    tile_beg_ptr,
    tile_cnt_ptr,
    sorted_pair_ids_ptr,
    expert_ids_per_tile_ptr,
    BLOCK_M: tl.constexpr,
):
    e = tl.program_id(0).to(tl.int64)
    tb = tl.load(tile_beg_ptr + e).to(tl.int64)
    nt = tl.load(tile_cnt_ptr + e).to(tl.int64)
    offs_m = tl.arange(0, BLOCK_M)
    neg_ones = tl.full([BLOCK_M], -1, dtype=tl.int32)
    for t in range(0, nt):
        tid = tb + t
        tl.store(expert_ids_per_tile_ptr + tid, e.to(tl.int32))
        tl.store(sorted_pair_ids_ptr + tid * BLOCK_M + offs_m, neg_ones)


@triton.jit
def _qwen4_local_gumbel_top2_kernel(
    logits_ptr,
    temps_ptr,
    seeds_ptr,
    vals_out_ptr,
    ids_out_ptr,
    stride_row,
    local_v,
    vocab_offset,
    vocab_size,
    BLOCK_V: tl.constexpr,
):
    """Per-rank fused Gumbel-Max Top-2 over sharded `[rows, local_v]` BF16 logits.

    Exact distributed categorical sampling for `top_k <= 0, top_p >= 1.0` without
    AllGathering the full vocabulary. Rows with `temp <= 0.0` evaluate raw logits
    so mixed greedy + stochastic batches work identically.
    """
    row = tl.program_id(0).to(tl.int64)
    temp = tl.load(temps_ptr + row).to(tl.float32)
    seed_i64 = tl.load(seeds_ptr + row).to(tl.int64)
    # Mix both 32-bit halves of the 64-bit step seed for Philox.
    seed_u32 = ((seed_i64 & 0xFFFFFFFF) ^ ((seed_i64 >> 32) & 0xFFFFFFFF)).to(tl.uint32)
    is_stoch = temp > 0.0
    inv_temp = tl.where(is_stoch, 1.0 / tl.maximum(temp, 1.0e-6), 1.0)

    best_v = -1.0e30
    best_i = 0
    sec_v = -1.0e30
    sec_i = 0

    offs_base = tl.arange(0, BLOCK_V)
    row_base = logits_ptr + row * stride_row
    n_tiles = tl.cdiv(local_v, BLOCK_V)
    for t in range(0, n_tiles):
        cols = t * BLOCK_V + offs_base
        g_cols = vocab_offset + cols
        valid = (cols < local_v) & (g_cols < vocab_size)
        x = tl.load(row_base + cols, mask=valid, other=-1.0e30).to(tl.float32)
        if is_stoch:
            u = tl.rand(seed_u32, g_cols.to(tl.uint32))
            u = tl.minimum(tl.maximum(u, 1.0e-7), 1.0 - 1.0e-7)
            gumbel = -tl.log(-tl.log(u))
            score = x * inv_temp + gumbel
        else:
            score = x
        score = tl.where(valid, score, -1.0e30)

        t_max_v, t_max_rel = tl.max(score, axis=0, return_indices=True)
        t_max_i = t * BLOCK_V + t_max_rel.to(tl.int32)
        score_no_max = tl.where(offs_base == t_max_rel, -1.0e30, score)
        t_sec_v, t_sec_rel = tl.max(score_no_max, axis=0, return_indices=True)
        t_sec_i = t * BLOCK_V + t_sec_rel.to(tl.int32)

        # Merge (t_max_v, t_max_i) into running (best, sec)
        if t_max_v > best_v:
            sec_v = best_v
            sec_i = best_i
            best_v = t_max_v
            best_i = t_max_i
        elif t_max_v > sec_v:
            sec_v = t_max_v
            sec_i = t_max_i

        # Merge (t_sec_v, t_sec_i) into running sec
        if t_sec_v > sec_v:
            sec_v = t_sec_v
            sec_i = t_sec_i

    tl.store(vals_out_ptr + row * 2 + 0, best_v)
    tl.store(vals_out_ptr + row * 2 + 1, sec_v)
    tl.store(ids_out_ptr + row * 2 + 0, best_i)
    tl.store(ids_out_ptr + row * 2 + 1, sec_i)


def qwen4_local_gumbel_top2(
    local_logits: torch.Tensor,
    temperatures: torch.Tensor,
    rng_seeds: torch.Tensor,
    *,
    local_top2_vals_buf: torch.Tensor,
    local_top2_ids_buf: torch.Tensor,
    vocab_offset: int,
    vocab_size: int,
) -> None:
    """Compute per-rank Gumbel-Max Top-2 pairs for distributed categorical sampling."""
    rows, local_v = local_logits.shape
    if rows <= 0:
        return
    _qwen4_local_gumbel_top2_kernel[(rows,)](
        local_logits,
        temperatures,
        rng_seeds,
        local_top2_vals_buf,
        local_top2_ids_buf,
        local_logits.stride(0),
        local_v,
        vocab_offset,
        vocab_size,
        BLOCK_V=1024,
        num_warps=8,
    )


# ---------------------------------------------------------------------------
# Zero-AllToAll EP=8 BF16 MoE (64 full experts per rank, INTER=640)
# ---------------------------------------------------------------------------
# Because attention + SP-HC AllGather already replicate `x` and `topk_ids`
# across all 8 TP ranks, sharding the 512 experts by expert ID (`EP=8`) needs
# ZERO All-to-All dispatch/combine: each rank computes only its local 64
# experts (8x fewer pairs, 8x smaller `pair_out`, zero non-pow2 padding waste)
# plus its 1/8 TP-sharded shared expert, then reduces via the existing
# ReduceScatter (prefill) or AllReduce (decode).


@triton.jit
def _qwen4_moe_ep_gate_up_silu_gemv_kernel(
    x_ptr,
    w_gu_ptr,
    topk_ids_ptr,
    expert_to_local_ptr,
    mid_ptr,
    stride_x_row,
    stride_we,
    stride_wn,
    TOP_K: tl.constexpr,
    INTER: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pair = tl.program_id(0).to(tl.int64)
    n_blk = tl.program_id(1).to(tl.int64)
    e_global = tl.load(topk_ids_ptr + pair).to(tl.int64)
    e_local = tl.load(expert_to_local_ptr + e_global).to(tl.int64)
    if e_local < 0:
        return

    row = pair // TOP_K
    offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = offs_n < INTER

    x_base = x_ptr + row * stride_x_row
    w_base = w_gu_ptr + e_local * stride_we
    acc_g = tl.zeros([BLOCK_N], dtype=tl.float32)
    acc_u = tl.zeros([BLOCK_N], dtype=tl.float32)
    for k0 in range(0, HIDDEN, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        x_v = tl.load(x_base + offs_k).to(tl.float32)
        wg = tl.load(
            w_base + offs_n[:, None] * stride_wn + offs_k[None, :],
            mask=n_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        wu = tl.load(
            w_base + (INTER + offs_n[:, None]) * stride_wn + offs_k[None, :],
            mask=n_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        acc_g += tl.sum(wg * x_v[None, :], axis=1)
        acc_u += tl.sum(wu * x_v[None, :], axis=1)

    act = (acc_g * tl.sigmoid(acc_g)) * acc_u
    tl.store(mid_ptr + pair * INTER + offs_n, act.to(tl.bfloat16), mask=n_mask)


@triton.jit
def _qwen4_moe_ep_down_combine_gemv_kernel(
    mid_ptr,
    w_down_ptr,
    topk_ids_ptr,
    topk_w_ptr,
    expert_to_local_ptr,
    shared_out_ptr,
    shared_gate_ptr,
    out_ptr,
    stride_w_e,
    stride_w_h,
    TOP_K: tl.constexpr,
    INTER: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h_blk = tl.program_id(1).to(tl.int64)
    h_offs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < HIDDEN

    s_gate = tl.load(shared_gate_ptr + row).to(tl.float32)
    acc = (
        tl.load(shared_out_ptr + row * HIDDEN + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        * s_gate
    )
    for k_idx in range(0, TOP_K):
        pair = row * TOP_K + k_idx
        e_global = tl.load(topk_ids_ptr + pair).to(tl.int64)
        e_local = tl.load(expert_to_local_ptr + e_global).to(tl.int64)
        if e_local >= 0:
            rw = tl.load(topk_w_ptr + pair).to(tl.float32)
            w_e_base = w_down_ptr + e_local * stride_w_e
            m_base = mid_ptr + pair * INTER
            e_acc = tl.zeros([BLOCK_H], dtype=tl.float32)
            for i0 in range(0, INTER, BLOCK_I):
                i_offs = i0 + tl.arange(0, BLOCK_I)
                i_mask = i_offs < INTER
                mid = tl.load(m_base + i_offs, mask=i_mask, other=0.0).to(tl.float32)
                w = tl.load(
                    w_e_base + h_offs[:, None] * stride_w_h + i_offs[None, :],
                    mask=h_mask[:, None] & i_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
                e_acc += tl.sum(w * mid[None, :], axis=1)
            acc += rw * e_acc

    tl.store(out_ptr + row * HIDDEN + h_offs, acc.to(tl.bfloat16), mask=h_mask)


@triton.jit
def _qwen4_moe_ep_count_kernel(
    topk_ids_ptr,
    expert_to_local_ptr,
    counts_ptr,
    num_pairs,
    BLOCK_P: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_P + tl.arange(0, BLOCK_P)
    mask = offs < num_pairs
    e_global = tl.load(topk_ids_ptr + offs, mask=mask, other=0).to(tl.int64)
    e_loc = tl.load(expert_to_local_ptr + e_global, mask=mask, other=-1)
    is_loc = mask & (e_loc >= 0)
    safe_loc = tl.where(is_loc, e_loc, 0)
    tl.atomic_add(counts_ptr + safe_loc, 1, mask=is_loc)


@triton.jit
def _qwen4_moe_ep_scatter_pairs_kernel(
    topk_ids_ptr,
    expert_to_local_ptr,
    tile_beg_ptr,
    cursor_ptr,
    sorted_pair_ids_ptr,
    pair_to_slot_ptr,
    num_pairs,
    BLOCK_M: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_P + tl.arange(0, BLOCK_P)
    mask = offs < num_pairs
    e_global = tl.load(topk_ids_ptr + offs, mask=mask, other=0).to(tl.int64)
    e_loc = tl.load(expert_to_local_ptr + e_global, mask=mask, other=-1)
    is_loc = mask & (e_loc >= 0)
    safe_loc = tl.where(is_loc, e_loc, 0).to(tl.int64)
    pos = tl.atomic_add(cursor_ptr + safe_loc, 1, mask=is_loc).to(tl.int64)
    tb = tl.load(tile_beg_ptr + safe_loc, mask=is_loc, other=0).to(tl.int64)
    slot = tb * BLOCK_M + pos
    tl.store(sorted_pair_ids_ptr + slot, offs.to(tl.int32), mask=is_loc)
    out_slot = tl.where(is_loc, slot.to(tl.int32), -1)
    tl.store(pair_to_slot_ptr + offs, out_slot, mask=mask)


@triton.jit
def _qwen4_moe_ep_grouped_gate_up_silu_kernel(
    x_ptr,
    w_gu_ptr,
    sorted_pair_ids_ptr,
    expert_ids_per_tile_ptr,
    num_valid_tiles_ptr,
    moe_inter_ptr,
    stride_x_row,
    stride_we,
    stride_wn,
    TOP_K: tl.constexpr,
    INTER: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SWIZZLE_N_FIRST: tl.constexpr = False,
    N_ALIGNED: tl.constexpr = False,
):
    if SWIZZLE_N_FIRST:
        col_blk = tl.program_id(0).to(tl.int64)
        tile_id = tl.program_id(1).to(tl.int64)
    else:
        tile_id = tl.program_id(0).to(tl.int64)
        col_blk = tl.program_id(1).to(tl.int64)

    num_valid = tl.load(num_valid_tiles_ptr).to(tl.int64)
    if tile_id >= num_valid:
        return

    expert_id = tl.load(expert_ids_per_tile_ptr + tile_id).to(tl.int64)
    offs_m = tl.arange(0, BLOCK_M)
    slot_ids = tile_id * BLOCK_M + offs_m
    pair_ids = tl.load(sorted_pair_ids_ptr + slot_ids).to(tl.int64)
    valid_m = pair_ids >= 0
    safe_pairs = tl.where(valid_m, pair_ids, 0)
    tok_ids = safe_pairs // TOP_K

    offs_n = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    w_base = w_gu_ptr + expert_id * stride_we

    acc_g = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    acc_u = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    if N_ALIGNED:
        for k0 in range(0, HIDDEN, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            x_tile = tl.load(
                x_ptr + tok_ids[:, None] * stride_x_row + offs_k[None, :],
                mask=valid_m[:, None],
                other=0.0,
            )
            wg = tl.load(w_base + offs_n[:, None] * stride_wn + offs_k[None, :])
            wu = tl.load(w_base + (INTER + offs_n[:, None]) * stride_wn + offs_k[None, :])
            acc_g += tl.dot(x_tile, tl.trans(wg))
            acc_u += tl.dot(x_tile, tl.trans(wu))
        act = (acc_g * tl.sigmoid(acc_g)) * acc_u
        tl.store(
            moe_inter_ptr + slot_ids[:, None] * INTER + offs_n[None, :],
            act.to(tl.bfloat16),
            mask=valid_m[:, None],
        )
    else:
        valid_n = offs_n < INTER
        safe_n = tl.where(valid_n, offs_n, 0)
        for k0 in range(0, HIDDEN, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            x_tile = tl.load(
                x_ptr + tok_ids[:, None] * stride_x_row + offs_k[None, :],
                mask=valid_m[:, None],
                other=0.0,
            )
            wg = tl.load(
                w_base + safe_n[:, None] * stride_wn + offs_k[None, :],
                mask=valid_n[:, None],
                other=0.0,
            )
            wu = tl.load(
                w_base + (INTER + safe_n[:, None]) * stride_wn + offs_k[None, :],
                mask=valid_n[:, None],
                other=0.0,
            )
            acc_g += tl.dot(x_tile, tl.trans(wg))
            acc_u += tl.dot(x_tile, tl.trans(wu))
        act = (acc_g * tl.sigmoid(acc_g)) * acc_u
        tl.store(
            moe_inter_ptr + slot_ids[:, None] * INTER + safe_n[None, :],
            act.to(tl.bfloat16),
            mask=valid_m[:, None] & valid_n[None, :],
        )


@triton.jit
def _qwen4_moe_ep_grouped_gate_up_single_acc_kernel(
    x_ptr,
    w_gu_ptr,
    sorted_pair_ids_ptr,
    expert_ids_per_tile_ptr,
    num_valid_tiles_ptr,
    gu_out_ptr,
    stride_x_row,
    stride_we,
    stride_wn,
    pad_row_idx,
    TOP_K: tl.constexpr,
    N_FULL: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Single-accumulator BM=128 grouped gate+up GEMM (zero K-loop load mask via pad_row_idx).

    Splits gate+up into a unified `[2*INTER]` N dimension with one FP32 accumulator so
    `BM=128, BN=128, BK=64, num_warps=4, num_stages=3` reaches ~120 TFLOPs (~89% of PPU
    BF16 Tensor Core peak) without register spills.
    """
    col_blk = tl.program_id(0).to(tl.int64)
    tile_id = tl.program_id(1).to(tl.int64)

    num_valid = tl.load(num_valid_tiles_ptr).to(tl.int64)
    if tile_id >= num_valid:
        return

    expert_id = tl.load(expert_ids_per_tile_ptr + tile_id).to(tl.int64)
    offs_m = tl.arange(0, BLOCK_M)
    slot_ids = tile_id * BLOCK_M + offs_m
    pair_ids = tl.load(sorted_pair_ids_ptr + slot_ids).to(tl.int64)
    valid_m = pair_ids >= 0
    tok_ids = tl.where(valid_m, pair_ids // TOP_K, pad_row_idx)

    offs_n = col_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    w_base = w_gu_ptr + expert_id * stride_we + offs_n[:, None] * stride_wn
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for k0 in range(0, HIDDEN, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        x_tile = tl.load(x_ptr + tok_ids[:, None] * stride_x_row + offs_k[None, :])
        w_tile = tl.load(w_base + offs_k[None, :])
        acc = tl.dot(x_tile, tl.trans(w_tile), acc)

    tl.store(
        gu_out_ptr + slot_ids[:, None] * N_FULL + offs_n[None, :],
        acc.to(tl.bfloat16),
        mask=valid_m[:, None],
    )


@triton.jit
def _qwen4_moe_ep_silu_mul_tiles_kernel(
    gu_ptr,
    sorted_pair_ids_ptr,
    num_valid_tiles_ptr,
    moe_inter_ptr,
    BLOCK_M: tl.constexpr,
    INTER: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    """Apply SiLU(gate) * up over active grouped MoE tile slots (early-exits unused tiles)."""
    tile_id = tl.program_id(0).to(tl.int64)
    row_in_tile = tl.program_id(1).to(tl.int64)
    num_valid = tl.load(num_valid_tiles_ptr).to(tl.int64)
    if tile_id >= num_valid:
        return
    slot = tile_id * BLOCK_M + row_in_tile
    if tl.load(sorted_pair_ids_ptr + slot) < 0:
        return
    offs = tl.arange(0, BLOCK_I)
    mask = offs < INTER
    base = gu_ptr + slot * (2 * INTER)
    g = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(base + INTER + offs, mask=mask, other=0.0).to(tl.float32)
    y = g * tl.sigmoid(g) * u
    tl.store(moe_inter_ptr + slot * INTER + offs, y.to(tl.bfloat16), mask=mask)


@triton.jit
def _qwen4_moe_ep_grouped_down_kernel(
    moe_inter_ptr,
    w_down_ptr,
    topk_weights_ptr,
    sorted_pair_ids_ptr,
    expert_ids_per_tile_ptr,
    num_valid_tiles_ptr,
    pair_out_ptr,
    stride_we,
    stride_wn,
    INTER: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SWIZZLE_N_FIRST: tl.constexpr = False,
    EVICT_W: tl.constexpr = False,
):
    if SWIZZLE_N_FIRST:
        n_blk = tl.program_id(0).to(tl.int64)
        tile_id = tl.program_id(1).to(tl.int64)
    else:
        tile_id = tl.program_id(0).to(tl.int64)
        n_blk = tl.program_id(1).to(tl.int64)

    num_valid = tl.load(num_valid_tiles_ptr).to(tl.int64)
    if tile_id >= num_valid:
        return

    expert_id = tl.load(expert_ids_per_tile_ptr + tile_id).to(tl.int64)
    offs_m = tl.arange(0, BLOCK_M)
    slot_ids = tile_id * BLOCK_M + offs_m
    pair_ids = tl.load(sorted_pair_ids_ptr + slot_ids).to(tl.int64)
    valid_m = pair_ids >= 0
    safe_pairs = tl.where(valid_m, pair_ids, 0)

    offs_n = n_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    w_base = w_down_ptr + expert_id * stride_we
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for k0 in range(0, INTER, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        inter_t = tl.load(
            moe_inter_ptr + slot_ids[:, None] * INTER + offs_k[None, :],
            mask=valid_m[:, None],
            other=0.0,
        )
        if EVICT_W:
            wd = tl.load(
                w_base + offs_n[:, None] * stride_wn + offs_k[None, :],
                eviction_policy="evict_first",
            )
        else:
            wd = tl.load(w_base + offs_n[:, None] * stride_wn + offs_k[None, :])
        acc += tl.dot(inter_t, tl.trans(wd))

    weights = tl.load(topk_weights_ptr + safe_pairs, mask=valid_m, other=0.0).to(tl.float32)
    out_tile = acc * weights[:, None]
    tl.store(
        pair_out_ptr + slot_ids[:, None] * HIDDEN + offs_n[None, :],
        out_tile.to(tl.bfloat16),
        mask=valid_m[:, None],
    )


@triton.jit
def _qwen4_moe_ep_combine_top10_and_shared_kernel(
    pair_out_ptr,
    pair_to_slot_ptr,
    shared_out_ptr,
    shared_gate_ptr,
    out_ptr,
    TOP_K: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_COL: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)
    cols = col_blk * BLOCK_COL + tl.arange(0, BLOCK_COL)
    s_gate = tl.load(shared_gate_ptr + row).to(tl.float32)
    acc = tl.load(shared_out_ptr + row * HIDDEN + cols).to(tl.float32) * s_gate
    p_base = row * TOP_K
    for k in tl.static_range(0, TOP_K):
        slot = tl.load(pair_to_slot_ptr + p_base + k).to(tl.int64)
        if slot >= 0:
            acc += tl.load(pair_out_ptr + slot * HIDDEN + cols).to(tl.float32)
    tl.store(out_ptr + row * HIDDEN + cols, acc.to(tl.bfloat16))


@triton.jit
def _qwen4_moe_ep_fused_shared_down_combine_kernel(
    pair_out_ptr,
    pair_to_slot_ptr,
    shared_mid_ptr,
    w_shared_down_ptr,
    shared_gate_ptr,
    out_ptr,
    stride_w_row,
    num_rows,
    ROWS_PAD: tl.constexpr,
    TOP_K: tl.constexpr,
    HIDDEN: tl.constexpr,
    SH_INTER: tl.constexpr,
    BLOCK_COL: tl.constexpr,
):
    """Fused shared-expert down projection + routed EP top-K combine for verify batches (16 < rows <= 32)."""
    col_blk = tl.program_id(0).to(tl.int64)
    offs_r = tl.arange(0, ROWS_PAD)
    valid_r = offs_r < num_rows
    offs_k = tl.arange(0, SH_INTER)
    offs_c = col_blk * BLOCK_COL + tl.arange(0, BLOCK_COL)

    sm = tl.load(
        shared_mid_ptr + offs_r[:, None] * SH_INTER + offs_k[None, :],
        mask=valid_r[:, None],
        other=0.0,
    )
    ws = tl.load(w_shared_down_ptr + offs_c[:, None] * stride_w_row + offs_k[None, :])
    sh_out = tl.dot(sm, tl.trans(ws))
    s_gate = tl.load(shared_gate_ptr + offs_r, mask=valid_r, other=0.0).to(tl.float32)
    acc = sh_out * s_gate[:, None]

    for k in tl.static_range(0, TOP_K):
        slot = tl.load(pair_to_slot_ptr + offs_r * TOP_K + k, mask=valid_r, other=-1).to(tl.int64)
        has = valid_r & (slot >= 0)
        safe_s = tl.where(has, slot, 0)
        po = tl.load(
            pair_out_ptr + safe_s[:, None] * HIDDEN + offs_c[None, :],
            mask=has[:, None],
            other=0.0,
        ).to(tl.float32)
        acc += po
    tl.store(
        out_ptr + offs_r[:, None] * HIDDEN + offs_c[None, :],
        acc.to(tl.bfloat16),
        mask=valid_r[:, None],
    )


def qwen4_bf16_moe_ep8_forward(
    x: torch.Tensor,
    w_router_shared_gu: torch.Tensor,
    w_shared_down: torch.Tensor,
    w_experts_gu: torch.Tensor,
    w_experts_down: torch.Tensor,
    *,
    expert_to_local: torch.Tensor,
    num_global_experts: int = 512,
    top_k: int = 10,
    mid_buf: torch.Tensor | None = None,
    out_buf: torch.Tensor | None = None,
    moe_ws: dict[str, torch.Tensor] | None = None,
    x_zero_row_idx: int = -1,
) -> torch.Tensor:
    """Zero-AllToAll EP=8 BF16 MoE (64 full experts/rank, INTER=640) + TP=8 shared expert."""
    rows, hidden = x.shape
    num_local_experts = w_experts_down.shape[0]
    inter = w_experts_down.shape[2]
    shared_inter_local = w_shared_down.shape[1]
    dev = x.device

    rsgu = F.linear(x, w_router_shared_gu)
    if moe_ws is not None and "topk_w_f32" in moe_ws:
        topk_w_f32 = moe_ws["topk_w_f32"][:rows]
        topk_ids_i32 = moe_ws["topk_ids_i32"][:rows]
        shared_mid = moe_ws["shared_mid"][:rows]
        shared_gate = moe_ws["shared_gate"][:rows]
    else:
        topk_w_f32 = torch.empty((rows, top_k), dtype=torch.float32, device=dev)
        topk_ids_i32 = torch.empty((rows, top_k), dtype=torch.int32, device=dev)
        shared_mid = torch.empty((rows, shared_inter_local), dtype=x.dtype, device=dev)
        shared_gate = torch.empty((rows,), dtype=torch.float32, device=dev)

    prep_warps = 2 if (num_global_experts <= 256 and shared_inter_local <= 256) else 4
    _qwen4_moe_router_shared_prep_kernel[(rows,)](
        rsgu,
        topk_w_f32,
        topk_ids_i32,
        shared_mid,
        shared_gate,
        rsgu.stride(0),
        NUM_EXPERTS=num_global_experts,
        TOP_K=top_k,
        INTER_LOCAL=shared_inter_local,
        BLOCK_I=triton.next_power_of_2(shared_inter_local),
        num_warps=prep_warps,
    )
    use_fused_shared_combine = (
        16 < rows <= 32 and hidden % 128 == 0 and shared_inter_local in (64, 128)
    )
    shared_out = None if use_fused_shared_combine else F.linear(shared_mid, w_shared_down)

    out = torch.empty_like(x) if out_buf is None else out_buf[:rows]
    num_pairs = rows * top_k

    # Decode / small batch (rows <= 16): CUDA-Graph-safe EP GEMV (zero A2A)
    if rows <= 16:
        assert shared_out is not None
        mid = (
            torch.empty((num_pairs, inter), dtype=x.dtype, device=dev)
            if (mid_buf is None or mid_buf.shape[0] < num_pairs or mid_buf.shape[1] != inter)
            else mid_buf[:num_pairs]
        )
        block_n = 16 if rows <= 4 else 32
        _qwen4_moe_ep_gate_up_silu_gemv_kernel[(num_pairs, triton.cdiv(inter, block_n))](
            x,
            w_experts_gu,
            topk_ids_i32.reshape(-1),
            expert_to_local,
            mid,
            x.stride(0),
            w_experts_gu.stride(0),
            w_experts_gu.stride(1),
            TOP_K=top_k,
            INTER=inter,
            HIDDEN=hidden,
            BLOCK_N=block_n,
            BLOCK_K=256,
            num_warps=4,
        )
        block_h = 64
        _qwen4_moe_ep_down_combine_gemv_kernel[(rows, triton.cdiv(hidden, block_h))](
            mid,
            w_experts_down,
            topk_ids_i32.reshape(-1),
            topk_w_f32.reshape(-1),
            expert_to_local,
            shared_out,
            shared_gate,
            out,
            w_experts_down.stride(0),
            w_experts_down.stride(1),
            TOP_K=top_k,
            INTER=inter,
            HIDDEN=hidden,
            BLOCK_H=block_h,
            BLOCK_I=128,
            num_warps=4,
        )
        return out

    # Batched decode & prefill (rows > 16): zero-sync EP=8 persistent grouped MoE GEMM
    use_bm128_single_acc = (
        rows >= 3072
        and x_zero_row_idx >= rows
        and hidden % 128 == 0
        and inter % 128 == 0
        and moe_ws is not None
        and (
            max_qwen4_moe_tiles(
                rows, top_k=top_k, num_experts=num_local_experts, block_m=128
            )
            * 128
            <= moe_ws["sorted_pair_ids"].shape[0]
        )
    )
    if use_bm128_single_acc:
        block_m, gu_warps = 128, 4
    elif rows >= 1536:
        block_m, gu_warps = 64, 8
    elif rows >= 512:
        block_m, gu_warps = 32, 4
    else:
        block_m, gu_warps = 16, 4
    max_tiles = max_qwen4_moe_tiles(
        rows, top_k=top_k, num_experts=num_local_experts, block_m=block_m
    )
    assert moe_ws is not None
    counts = moe_ws["counts"][:num_local_experts]
    tile_beg = moe_ws["tile_beg"][:num_local_experts]
    tile_cnt = moe_ws["tile_cnt"][:num_local_experts]
    cursor = moe_ws["cursor"][:num_local_experts]
    num_valid_tiles = moe_ws["num_valid_tiles"]
    sorted_pair_ids = moe_ws["sorted_pair_ids"]
    expert_ids_per_tile = moe_ws["expert_ids_per_tile"]
    pair_to_slot = moe_ws["pair_to_slot"]
    moe_inter = moe_ws["moe_inter"]
    pair_out = moe_ws["pair_out"]

    flat_ids = topk_ids_i32.reshape(-1)
    moe_ep_align_fn = _get_sail_moe_ep_align_fn() if (
        num_local_experts <= 512 and num_pairs <= 65536
    ) else None
    if moe_ep_align_fn is not None:
        moe_ep_align_fn(
            flat_ids,
            expert_to_local,
            sorted_pair_ids,
            expert_ids_per_tile,
            pair_to_slot,
            num_valid_tiles,
            num_local_experts,
            block_m,
            torch.cuda.current_stream(dev).cuda_stream,
        )
    else:
        counts.zero_()
        _qwen4_moe_ep_count_kernel[(triton.cdiv(num_pairs, 256),)](
            flat_ids,
            expert_to_local,
            counts,
            num_pairs,
            BLOCK_P=256,
            num_warps=4,
        )
        _qwen4_moe_prefix_tiles_kernel[(1,)](
            counts,
            tile_beg,
            tile_cnt,
            cursor,
            num_valid_tiles,
            NUM_EXPERTS=num_local_experts,
            BLOCK_M=block_m,
            num_warps=4,
        )
        _qwen4_moe_fill_tiles_kernel[(num_local_experts,)](
            tile_beg,
            tile_cnt,
            sorted_pair_ids,
            expert_ids_per_tile,
            BLOCK_M=block_m,
            num_warps=2,
        )
        _qwen4_moe_ep_scatter_pairs_kernel[(triton.cdiv(num_pairs, 256),)](
            flat_ids,
            expert_to_local,
            tile_beg,
            cursor,
            sorted_pair_ids,
            pair_to_slot,
            num_pairs,
            BLOCK_M=block_m,
            BLOCK_P=256,
            num_warps=4,
        )
    if use_bm128_single_acc:
        # Alias unused `pair_out` ([max_slots, hidden >= 2*inter]) for single-acc GU output
        # so BM=128 reaches ~120 TFLOPs with zero extra HBM allocation.
        gu_slots = max_tiles * 128
        gu_out = pair_out.view(-1)[: gu_slots * (2 * inter)].view(gu_slots, 2 * inter)
        _qwen4_moe_ep_grouped_gate_up_single_acc_kernel[(2 * inter // 128, max_tiles)](
            x,
            w_experts_gu,
            sorted_pair_ids,
            expert_ids_per_tile,
            num_valid_tiles,
            gu_out,
            x.stride(0),
            w_experts_gu.stride(0),
            w_experts_gu.stride(1),
            x_zero_row_idx,
            TOP_K=top_k,
            N_FULL=2 * inter,
            HIDDEN=hidden,
            BLOCK_M=128,
            BLOCK_N=128,
            BLOCK_K=64,
            num_warps=4,
            num_stages=3,
        )
        _qwen4_moe_ep_silu_mul_tiles_kernel[(max_tiles, 128)](
            gu_out,
            sorted_pair_ids,
            num_valid_tiles,
            moe_inter,
            BLOCK_M=128,
            INTER=inter,
            BLOCK_I=triton.next_power_of_2(inter),
            num_warps=4,
        )
        dn_bn, dn_bk, dn_warps, dn_stages, dn_swiz, dn_evict = 128, 64, 4, 3, True, False
    else:
        # PPU-ZW810E (256KB SMEM, 64 SMs): for verify & decode (BLOCK_M == 16),
        # N-first L2-swizzled occupancy-optimal tiles (BN=32, BK=128, W=2 on gate_up;
        # BN=64, BK=128, W=2, evict_first on down) double SM occupancy vs BN=64/128
        # and improve MoE latency 3.5%-11% across TP=2/4/8, while BLOCK_M=32/64
        # stays optimal for mid-M prefill chunks.
        use_swiz_verify = block_m == 16 and hidden % 128 == 0 and inter % 32 == 0
        use_swiz_mid = block_m == 32 and hidden % 128 == 0 and inter % 64 == 0
        if use_swiz_verify:
            gu_bn = 32
            gu_bk = 128
            gu_warps = 2
            gu_stages = 2
            gu_swiz = True
        elif use_swiz_mid:
            gu_bn, gu_bk, gu_warps, gu_stages, gu_swiz = 64, 128, 4, 2, True
        else:
            gu_bn = 128
            gu_bk = 128 if (block_m == 16 and hidden % 128 == 0) else 64
            gu_stages = 2 if (block_m == 16 and hidden % 128 == 0) else 3
            gu_swiz = block_m == 64 and inter % 128 == 0
        gu_n_blks = triton.cdiv(inter, gu_bn)
        gu_grid = (gu_n_blks, max_tiles) if gu_swiz else (max_tiles, gu_n_blks)
        _qwen4_moe_ep_grouped_gate_up_silu_kernel[gu_grid](
            x,
            w_experts_gu,
            sorted_pair_ids,
            expert_ids_per_tile,
            num_valid_tiles,
            moe_inter,
            x.stride(0),
            w_experts_gu.stride(0),
            w_experts_gu.stride(1),
            TOP_K=top_k,
            INTER=inter,
            HIDDEN=hidden,
            BLOCK_M=block_m,
            BLOCK_N=gu_bn,
            BLOCK_K=gu_bk,
            SWIZZLE_N_FIRST=gu_swiz,
            N_ALIGNED=(inter % gu_bn == 0),
            num_warps=gu_warps,
            num_stages=gu_stages,
        )
        dn_bk = 64
        dn_evict = False
        if use_swiz_verify:
            if inter % 128 == 0:
                dn_bn, dn_bk, dn_warps, dn_stages, dn_swiz, dn_evict = 64, 128, 2, 2, True, True
            else:
                use_compact_dn = (num_local_experts >= 128 and rows >= 96) or (
                    num_local_experts <= 64 and rows <= 64
                )
                dn_bn = 128
                dn_warps = 2 if use_compact_dn else 4
                dn_stages = 2 if use_compact_dn else 3
                dn_swiz = True
        elif use_swiz_mid:
            dn_bn, dn_warps, dn_stages, dn_swiz = 128, 4, 3, True
        elif block_m == 16 and hidden % 512 == 0 and (num_local_experts >= 64 or rows >= 96):
            dn_bn, dn_warps, dn_stages, dn_swiz = 512, 8, 2, False
        elif rows >= 1536 and hidden % 256 == 0:
            dn_bn, dn_warps, dn_stages, dn_swiz = 256, 8, 3, (block_m == 64)
        else:
            dn_bn, dn_warps, dn_stages, dn_swiz = 128, 4, 3, False
    dn_n_blks = hidden // dn_bn
    dn_grid = (dn_n_blks, max_tiles) if dn_swiz else (max_tiles, dn_n_blks)
    _qwen4_moe_ep_grouped_down_kernel[dn_grid](
        moe_inter,
        w_experts_down,
        topk_w_f32.reshape(-1),
        sorted_pair_ids,
        expert_ids_per_tile,
        num_valid_tiles,
        pair_out,
        w_experts_down.stride(0),
        w_experts_down.stride(1),
        INTER=inter,
        HIDDEN=hidden,
        BLOCK_M=block_m,
        BLOCK_N=dn_bn,
        BLOCK_K=dn_bk,
        SWIZZLE_N_FIRST=dn_swiz,
        EVICT_W=dn_evict,
        num_warps=dn_warps,
        num_stages=dn_stages,
    )
    if use_fused_shared_combine:
        _qwen4_moe_ep_fused_shared_down_combine_kernel[(hidden // 128,)](
            pair_out,
            pair_to_slot,
            shared_mid,
            w_shared_down,
            shared_gate,
            out,
            w_shared_down.stride(0),
            rows,
            ROWS_PAD=32,
            TOP_K=top_k,
            HIDDEN=hidden,
            SH_INTER=shared_inter_local,
            BLOCK_COL=128,
            num_warps=8,
        )
    else:
        assert shared_out is not None
        comb_bc = 512 if (rows >= 1536 and hidden % 512 == 0) else 128
        comb_warps = 8 if comb_bc == 512 else 4
        _qwen4_moe_ep_combine_top10_and_shared_kernel[(rows, hidden // comb_bc)](
            pair_out,
            pair_to_slot,
            shared_out,
            shared_gate,
            out,
            TOP_K=top_k,
            HIDDEN=hidden,
            BLOCK_COL=comb_bc,
            num_warps=comb_warps,
        )
    return out

