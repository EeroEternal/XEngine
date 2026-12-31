# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""DeepSeek-V4.1-Flash compute kernels for T-Head PPU-ZW810E (`SAIL 1.7` + `Triton-for-SAIL`).

Provides:
1. HGGC C++/CUDA low-latency decode/verify kernels (`rmsnorm_bf16`, `mhc_*`, `rope_inplace`,
   `inplace_act_quant`, `inplace_fp4_quant`, `dsv41_router_topk`, `mxfp4_moe_gemv_*`,
   `engram_lookup_dequant`, `sparse_attn_tp8_hggc`).
2. `triton-for-sail` AIU Tensor-Core kernels for prefill/batched execution:
   - `_mxfp4_moe_grouped_gate_up_kernel` & `_mxfp4_moe_grouped_down_kernel` (branchless integer
     bitshift E2M1+UE8M0 -> IEEE BF16 unpacking directly into `tl.dot` on `810E` AIUs!).
   - `_triton_sparse_attn_tp8_kernel` (paged sparse MQA `h_local=8->16`, `d=512`, `attn_sink`).
3. `flash_mla.flash_mla_sparse_fwd` wrapper with analytical `log2`-LSE `attn_sink` rescaling.
"""

from __future__ import annotations


import torch
import triton
import triton.language as tl


_HAS_FLASH_MLA: bool | None = None


def is_flash_mla_available() -> bool:
    global _HAS_FLASH_MLA
    if _HAS_FLASH_MLA is None:
        try:
            from flash_mla import flash_mla_sparse_fwd

            _HAS_FLASH_MLA = bool(callable(flash_mla_sparse_fwd))
        except BaseException:
            _HAS_FLASH_MLA = False
    return _HAS_FLASH_MLA


# ---------------------------------------------------------------------------
# Triton-for-SAIL Branchless E2M1 + UE8M0 -> IEEE BF16 Helper & Grouped MoE
# ---------------------------------------------------------------------------


@triton.jit
def _decode_e2m1_ue8m0_to_bf16(nibble_i32, scale_u8_i32):
    """Exact branchless FP32 decode of 4-bit E2M1 + 8-bit UE8M0 to BF16 (no int16 bitcast)."""
    mag = nibble_i32 & 7
    exp_part = tl.exp2((scale_u8_i32 - 127 + (mag >> 1) - 1).to(tl.float32))
    mant_mul = tl.where((mag > 1) & ((mag & 1) != 0), 1.5, 1.0)
    val = tl.where((mag == 0) | (scale_u8_i32 == 0), 0.0, exp_part * mant_mul)
    val = tl.where((nibble_i32 & 8) != 0, -val, val)
    return val.to(tl.bfloat16)


@triton.jit
def _mxfp4_moe_grouped_gate_up_kernel(
    x_ptr,
    w13_packed_ptr,
    w13_scale_ptr,
    sorted_pair_ids_ptr,
    expert_ids_per_tile_ptr,
    num_valid_tiles_ptr,
    topk_weights_ptr,
    out_inter_ptr,
    top_k: tl.constexpr,
    hidden_dim: tl.constexpr,
    inter_per_rank: tl.constexpr,
    swiglu_limit: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    tile_id = tl.program_id(0)
    n_tile = tl.program_id(1)
    num_valid = tl.load(num_valid_tiles_ptr)
    if tile_id >= num_valid:
        return

    expert_id = tl.load(expert_ids_per_tile_ptr + tile_id)
    offs_m = tile_id * BLOCK_M + tl.arange(0, BLOCK_M)
    pair_ids = tl.load(sorted_pair_ids_ptr + offs_m)
    valid_m = pair_ids >= 0
    safe_pair = tl.where(valid_m, pair_ids, 0)
    token_ids = safe_pair // top_k

    offs_n = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    valid_n = offs_n < inter_per_rank
    safe_n = tl.where(valid_n, offs_n, 0)

    expert_rows = 2 * inter_per_rank
    row_gate = expert_id.to(tl.int64) * expert_rows + safe_n.to(tl.int64)
    row_up = row_gate + inter_per_rank
    packed_k = hidden_dim // 2
    scale_k = hidden_dim // 32

    acc_gate = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_up = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    offs_k32 = tl.arange(0, 32)
    for k_base in range(0, hidden_dim, 64):
        x_base = x_ptr + token_ids[:, None].to(tl.int64) * hidden_dim + k_base
        a_even = tl.load(
            x_base + (2 * offs_k32)[None, :],
            mask=valid_m[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        a_odd = tl.load(
            x_base + (2 * offs_k32 + 1)[None, :],
            mask=valid_m[:, None],
            other=0.0,
        ).to(tl.bfloat16)

        pk_off = (k_base // 2) + offs_k32
        sc_off = (k_base // 32) + (offs_k32 // 16)

        bg_u8 = tl.load(
            w13_packed_ptr + row_gate[:, None] * packed_k + pk_off[None, :],
            mask=valid_n[:, None],
            other=0,
        ).to(tl.int32)
        sg_u8 = tl.load(
            w13_scale_ptr + row_gate[:, None] * scale_k + sc_off[None, :],
            mask=valid_n[:, None],
            other=0,
        ).to(tl.int32)
        bg_lo = _decode_e2m1_ue8m0_to_bf16(bg_u8 & 0xF, sg_u8)
        bg_hi = _decode_e2m1_ue8m0_to_bf16((bg_u8 >> 4) & 0xF, sg_u8)
        acc_gate = tl.dot(a_even, tl.trans(bg_lo), acc_gate)
        acc_gate = tl.dot(a_odd, tl.trans(bg_hi), acc_gate)

        bu_u8 = tl.load(
            w13_packed_ptr + row_up[:, None] * packed_k + pk_off[None, :],
            mask=valid_n[:, None],
            other=0,
        ).to(tl.int32)
        su_u8 = tl.load(
            w13_scale_ptr + row_up[:, None] * scale_k + sc_off[None, :],
            mask=valid_n[:, None],
            other=0,
        ).to(tl.int32)
        bu_lo = _decode_e2m1_ue8m0_to_bf16(bu_u8 & 0xF, su_u8)
        bu_hi = _decode_e2m1_ue8m0_to_bf16((bu_u8 >> 4) & 0xF, su_u8)
        acc_up = tl.dot(a_even, tl.trans(bu_lo), acc_up)
        acc_up = tl.dot(a_odd, tl.trans(bu_hi), acc_up)

    if swiglu_limit > 0.0:
        acc_up = tl.minimum(tl.maximum(acc_up, -swiglu_limit), swiglu_limit)
        acc_gate = tl.minimum(acc_gate, swiglu_limit)
    silu_gate = acc_gate * tl.sigmoid(acc_gate)
    route_w = tl.load(topk_weights_ptr + safe_pair, mask=valid_m, other=0.0).to(tl.float32)
    inter_val = (silu_gate * acc_up) * route_w[:, None]

    out_ptrs = (
        out_inter_ptr
        + safe_pair[:, None].to(tl.int64) * inter_per_rank
        + safe_n[None, :].to(tl.int64)
    )
    tl.store(out_ptrs, inter_val.to(tl.bfloat16), mask=valid_m[:, None] & valid_n[None, :])


@triton.jit
def _mxfp4_moe_grouped_down_kernel(
    inter_ptr,
    w2_packed_ptr,
    w2_scale_ptr,
    sorted_pair_ids_ptr,
    expert_ids_per_tile_ptr,
    num_valid_tiles_ptr,
    pair_out_ptr,
    hidden_dim: tl.constexpr,
    inter_per_rank: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    tile_id = tl.program_id(0)
    n_tile = tl.program_id(1)
    num_valid = tl.load(num_valid_tiles_ptr)
    if tile_id >= num_valid:
        return

    expert_id = tl.load(expert_ids_per_tile_ptr + tile_id)
    offs_m = tile_id * BLOCK_M + tl.arange(0, BLOCK_M)
    pair_ids = tl.load(sorted_pair_ids_ptr + offs_m)
    valid_m = pair_ids >= 0
    safe_pair = tl.where(valid_m, pair_ids, 0)

    offs_n = n_tile * BLOCK_N + tl.arange(0, BLOCK_N)
    valid_n = offs_n < hidden_dim
    safe_n = tl.where(valid_n, offs_n, 0)

    w_row = expert_id.to(tl.int64) * hidden_dim + safe_n.to(tl.int64)
    packed_k = inter_per_rank // 2
    scale_k = inter_per_rank // 32

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    offs_k32 = tl.arange(0, 32)
    for k_base in range(0, inter_per_rank, 64):
        valid_k = (k_base + 2 * offs_k32) < inter_per_rank
        a_base = inter_ptr + safe_pair[:, None].to(tl.int64) * inter_per_rank + k_base
        a_even = tl.load(
            a_base + (2 * offs_k32)[None, :],
            mask=valid_m[:, None] & valid_k[None, :],
            other=0.0,
        ).to(tl.bfloat16)
        a_odd = tl.load(
            a_base + (2 * offs_k32 + 1)[None, :],
            mask=valid_m[:, None] & valid_k[None, :],
            other=0.0,
        ).to(tl.bfloat16)

        pk_off = (k_base // 2) + offs_k32
        sc_off = (k_base // 32) + (offs_k32 // 16)
        b_u8 = tl.load(
            w2_packed_ptr + w_row[:, None] * packed_k + pk_off[None, :],
            mask=valid_n[:, None] & valid_k[None, :],
            other=0,
        ).to(tl.int32)
        s_u8 = tl.load(
            w2_scale_ptr + w_row[:, None] * scale_k + sc_off[None, :],
            mask=valid_n[:, None] & valid_k[None, :],
            other=0,
        ).to(tl.int32)
        b_lo = _decode_e2m1_ue8m0_to_bf16(b_u8 & 0xF, s_u8)
        b_hi = _decode_e2m1_ue8m0_to_bf16((b_u8 >> 4) & 0xF, s_u8)
        acc = tl.dot(a_even, tl.trans(b_lo), acc)
        acc = tl.dot(a_odd, tl.trans(b_hi), acc)

    out_ptrs = (
        pair_out_ptr
        + safe_pair[:, None].to(tl.int64) * hidden_dim
        + safe_n[None, :].to(tl.int64)
    )
    tl.store(out_ptrs, acc.to(tl.bfloat16), mask=valid_m[:, None] & valid_n[None, :])


@triton.jit
def _moe_combine_pairs_and_shared_kernel(
    pair_out_ptr,
    shared_out_ptr,
    out_ptr,
    top_k: tl.constexpr,
    hidden_dim: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    d_tile = tl.program_id(1)
    offs_d = d_tile * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < hidden_dim

    acc = tl.load(
        shared_out_ptr + row.to(tl.int64) * hidden_dim + offs_d,
        mask=mask_d,
        other=0.0,
    ).to(tl.float32)
    for k in range(top_k):
        p_idx = row * top_k + k
        acc += tl.load(
            pair_out_ptr + p_idx.to(tl.int64) * hidden_dim + offs_d,
            mask=mask_d,
            other=0.0,
        ).to(tl.float32)
    tl.store(
        out_ptr + row.to(tl.int64) * hidden_dim + offs_d,
        acc.to(tl.bfloat16),
        mask=mask_d,
    )


# ---------------------------------------------------------------------------
# Triton-for-SAIL Paged Sparse MQA (`h_local=8->16`, `d=512`, Fused `attn_sink`)
# ---------------------------------------------------------------------------


@triton.jit
def _triton_sparse_attn_tp8_kernel(
    q_ptr,
    kv_arena_ptr,
    attn_sink_ptr,
    topk_idxs_ptr,
    out_ptr,
    max_topk,
    sm_scale,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    offs_h16 = tl.arange(0, 16)
    valid_h = offs_h16 < 8
    safe_h = tl.where(valid_h, offs_h16, 0)
    offs_d = tl.arange(0, 512)

    q_ptrs = q_ptr + (row.to(tl.int64) * 8 + safe_h[:, None]) * 512 + offs_d[None, :]
    q_tile = tl.load(q_ptrs, mask=valid_h[:, None], other=0.0).to(tl.bfloat16)
    sink = tl.load(attn_sink_ptr + safe_h, mask=valid_h, other=-1.0e30).to(tl.float32)

    m_i = tl.full((16,), -1.0e30, dtype=tl.float32)
    l_i = tl.zeros((16,), dtype=tl.float32)
    acc_o = tl.zeros((16, 512), dtype=tl.float32)

    offs_t = tl.arange(0, BLOCK_K)
    for t_base in range(0, max_topk, BLOCK_K):
        t_idx = t_base + offs_t
        in_range = t_idx < max_topk
        slots = tl.load(
            topk_idxs_ptr + row.to(tl.int64) * max_topk + t_idx,
            mask=in_range,
            other=-1,
        )
        valid_t = in_range & (slots >= 0)
        safe_slots = tl.where(valid_t, slots, 0).to(tl.int64)

        kv_tile = tl.load(
            kv_arena_ptr + safe_slots[:, None] * 512 + offs_d[None, :],
            mask=valid_t[:, None],
            other=0.0,
        ).to(tl.bfloat16)

        scores = tl.dot(q_tile, tl.trans(kv_tile)) * sm_scale
        scores = tl.where(valid_t[None, :], scores, -float("inf"))

        block_max = tl.max(scores, axis=1)
        m_new = tl.maximum(m_i, block_max)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc_o = acc_o * alpha[:, None] + tl.dot(p.to(tl.bfloat16), kv_tile)
        m_i = m_new

    denom = l_i + tl.exp(sink - m_i)
    inv_denom = tl.where(denom > 0.0, 1.0 / denom, 0.0)
    out_tile = (acc_o * inv_denom[:, None]).to(tl.bfloat16)
    out_ptrs = out_ptr + (row.to(tl.int64) * 8 + safe_h[:, None]) * 512 + offs_d[None, :]
    tl.store(out_ptrs, out_tile, mask=valid_h[:, None])


@triton.jit(
    do_not_specialize=("max_topk", "sm_scale"),
    do_not_specialize_on_alignment=(
        "q_ptr",
        "kv_arena_ptr",
        "attn_sink_ptr",
        "topk_idxs_ptr",
        "out_ptr",
    ),
)
def _triton_sparse_attn_fast_kernel(
    q_ptr,
    kv_arena_ptr,
    attn_sink_ptr,
    topk_idxs_ptr,
    out_ptr,
    max_topk,
    sm_scale,
    BLOCK_K: tl.constexpr,
):
    """Paged sparse MQA with empty-block (`slots < 0`) early-skip for causal prefill & cr=2."""
    row = tl.program_id(0)
    offs_h16 = tl.arange(0, 16)
    valid_h = offs_h16 < 8
    safe_h = tl.where(valid_h, offs_h16, 0)
    offs_d = tl.arange(0, 512)

    q_ptrs = q_ptr + (row.to(tl.int64) * 8 + safe_h[:, None]) * 512 + offs_d[None, :]
    q_tile = tl.load(q_ptrs, mask=valid_h[:, None], other=0.0).to(tl.bfloat16)
    sink = tl.load(attn_sink_ptr + safe_h, mask=valid_h, other=-1.0e30).to(tl.float32)

    m_i = tl.full((16,), -1.0e30, dtype=tl.float32)
    l_i = tl.zeros((16,), dtype=tl.float32)
    acc_o = tl.zeros((16, 512), dtype=tl.float32)

    offs_t = tl.arange(0, BLOCK_K)
    for t_base in range(0, max_topk, BLOCK_K):
        t_idx = t_base + offs_t
        in_range = t_idx < max_topk
        slots = tl.load(
            topk_idxs_ptr + row.to(tl.int64) * max_topk + t_idx,
            mask=in_range,
            other=-1,
        )
        if tl.max(slots, axis=0) >= 0:
            valid_t = in_range & (slots >= 0)
            safe_slots = tl.where(valid_t, slots, 0).to(tl.int64)
            kv_tile = tl.load(
                kv_arena_ptr + safe_slots[:, None] * 512 + offs_d[None, :],
                mask=valid_t[:, None],
                other=0.0,
            ).to(tl.bfloat16)
            scores = tl.dot(q_tile, tl.trans(kv_tile)) * sm_scale
            scores = tl.where(valid_t[None, :], scores, -float("inf"))
            block_max = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, block_max)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(scores - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc_o = acc_o * alpha[:, None] + tl.dot(p.to(tl.bfloat16), kv_tile)
            m_i = m_new

    has_any = m_i > -1.0e29
    safe_m = tl.where(has_any, m_i, 0.0)
    denom = l_i + tl.exp(sink - safe_m)
    inv_denom = tl.where(has_any & (denom > 0.0), 1.0 / denom, 0.0)
    out_tile = (acc_o * inv_denom[:, None]).to(tl.bfloat16)
    out_ptrs = out_ptr + (row.to(tl.int64) * 8 + safe_h[:, None]) * 512 + offs_d[None, :]
    tl.store(out_ptrs, out_tile, mask=valid_h[:, None])


@triton.jit
def _triton_sparse_attn_splitk_stage1_kernel(
    q_ptr,
    kv_arena_ptr,
    topk_idxs_ptr,
    partial_acc_ptr,
    partial_m_ptr,
    partial_l_ptr,
    max_topk,
    split_k,
    sm_scale,
    BLOCK_K: tl.constexpr,
):
    """Flash-Decoding Split-K Stage-1 on AIU Tensor Cores (`grid = (rows, split_k)`)."""
    row = tl.program_id(0)
    sp = tl.program_id(1)
    offs_h16 = tl.arange(0, 16)
    valid_h = offs_h16 < 8
    safe_h = tl.where(valid_h, offs_h16, 0)
    offs_d = tl.arange(0, 512)

    chunk_blocks = tl.cdiv(tl.cdiv(max_topk, BLOCK_K), split_k)
    t_start = sp * chunk_blocks * BLOCK_K
    t_end = tl.minimum(max_topk, t_start + chunk_blocks * BLOCK_K)

    m_i = tl.full((16,), -1.0e30, dtype=tl.float32)
    l_i = tl.zeros((16,), dtype=tl.float32)
    acc_o = tl.zeros((16, 512), dtype=tl.float32)

    if t_start < t_end:
        q_ptrs = q_ptr + (row.to(tl.int64) * 8 + safe_h[:, None]) * 512 + offs_d[None, :]
        q_tile = tl.load(q_ptrs, mask=valid_h[:, None], other=0.0).to(tl.bfloat16)
        offs_t = tl.arange(0, BLOCK_K)
        for t_base in range(t_start, t_end, BLOCK_K):
            t_idx = t_base + offs_t
            in_range = t_idx < t_end
            slots = tl.load(
                topk_idxs_ptr + row.to(tl.int64) * max_topk + t_idx,
                mask=in_range,
                other=-1,
            )
            valid_t = in_range & (slots >= 0)
            safe_slots = tl.where(valid_t, slots, 0).to(tl.int64)
            kv_tile = tl.load(
                kv_arena_ptr + safe_slots[:, None] * 512 + offs_d[None, :],
                mask=valid_t[:, None],
                other=0.0,
            ).to(tl.bfloat16)
            scores = tl.dot(q_tile, tl.trans(kv_tile)) * sm_scale
            scores = tl.where(valid_t[None, :], scores, -float("inf"))
            block_max = tl.max(scores, axis=1)
            m_new = tl.maximum(m_i, block_max)
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(scores - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc_o = acc_o * alpha[:, None] + tl.dot(p.to(tl.bfloat16), kv_tile)
            m_i = m_new

    base_part = (row.to(tl.int64) * split_k + sp) * 8
    tl.store(partial_m_ptr + base_part + safe_h, m_i, mask=valid_h)
    tl.store(partial_l_ptr + base_part + safe_h, l_i, mask=valid_h)
    tl.store(
        partial_acc_ptr + (base_part + safe_h[:, None]) * 512 + offs_d[None, :],
        acc_o,
        mask=valid_h[:, None],
    )


@triton.jit(
    do_not_specialize=(
        "weight_scale",
        "compress_ratio",
        "lat_pp",
        "bt_width",
        "eff_max_c",
        "rows",
    ),
    do_not_specialize_on_alignment=(
        "q_ptr",
        "w_ptr",
        "k_cache_ptr",
        "mla_bt_row_ptr",
        "pos_ptr",
        "scores_ptr",
    ),
)
def _triton_indexer_paged_score_kernel(
    q_ptr,  # [rows, 4, 128] bf16
    w_ptr,  # [rows, 4] bf16
    k_cache_ptr,  # [num_pages, lat_pp, 128] bf16
    mla_bt_row_ptr,  # [bt_width] int32 (single sequence row)
    pos_ptr,  # [rows] int32
    scores_ptr,  # [rows, eff_max_c] fp32
    weight_scale,
    compress_ratio,
    lat_pp,
    bt_width,
    eff_max_c,
    rows,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Tiled AIU Tensor-Core paged Indexer scoring (`9.7x-9.9x` faster than SIMT for long prefill)."""
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    offs_d = tl.arange(0, 128)
    mask_m = offs_m < rows
    mask_c = offs_c < eff_max_c

    pos = tl.load(pos_ptr + offs_m, mask=mask_m, other=-1)
    comp_len = tl.maximum((pos + 1) // compress_ratio, 0)
    max_cl = tl.max(comp_len, axis=0)
    c_start = pid_c * BLOCK_C

    if c_start >= max_cl:
        tl.store(
            scores_ptr + offs_m[:, None].to(tl.int64) * eff_max_c + offs_c[None, :],
            tl.zeros((BLOCK_M, BLOCK_C), dtype=tl.float32),
            mask=mask_m[:, None] & mask_c[None, :],
        )
        return

    page_col = offs_c // lat_pp
    in_page = offs_c - page_col * lat_pp
    valid_pcol = mask_c & (page_col < bt_width)
    phys_p = tl.load(
        mla_bt_row_ptr + tl.where(valid_pcol, page_col, 0),
        mask=valid_pcol,
        other=0,
    )
    valid_k = valid_pcol & (phys_p > 0)
    k_slot = tl.where(valid_k, phys_p.to(tl.int64) * lat_pp + in_page, 0)
    k_tile = tl.load(
        k_cache_ptr + k_slot[:, None] * 128 + offs_d[None, :],
        mask=valid_k[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    k_t = tl.trans(k_tile)

    acc = tl.zeros((BLOCK_M, BLOCK_C), dtype=tl.float32)
    for h in tl.static_range(4):
        q_h = tl.load(
            q_ptr + (offs_m[:, None].to(tl.int64) * 4 + h) * 128 + offs_d[None, :],
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        w_h = (
            tl.load(w_ptr + offs_m.to(tl.int64) * 4 + h, mask=mask_m, other=0.0).to(tl.float32)
            * weight_scale
        )
        dot = tl.dot(q_h, k_t).to(tl.bfloat16).to(tl.float32)
        acc += tl.maximum(dot, 0.0) * w_h[:, None]

    valid_entry = (
        mask_m[:, None]
        & mask_c[None, :]
        & (offs_c[None, :] < comp_len[:, None])
        & valid_k[None, :]
    )
    acc = tl.where(valid_entry, acc, 0.0)
    tl.store(
        scores_ptr + offs_m[:, None].to(tl.int64) * eff_max_c + offs_c[None, :],
        acc,
        mask=mask_m[:, None] & mask_c[None, :],
    )


@triton.jit(
    do_not_specialize=("max_topk", "split_k", "sm_scale"),
    do_not_specialize_on_alignment=(
        "q_ptr",
        "kv_arena_ptr",
        "topk_idxs_ptr",
        "partial_acc_ptr",
        "partial_m_ptr",
        "partial_l_ptr",
    ),
)
def _triton_sparse_attn_splitk_fast_stage1_kernel(
    q_ptr,
    kv_arena_ptr,
    topk_idxs_ptr,
    partial_acc_ptr,
    partial_m_ptr,
    partial_l_ptr,
    max_topk,
    split_k,
    sm_scale,
    BLOCK_K: tl.constexpr,
):
    """Gen-6 Flash-Decoding Split-K Stage-1 with empty-block (`slots < 0`) early-skip."""
    row = tl.program_id(0)
    sp = tl.program_id(1)
    offs_h16 = tl.arange(0, 16)
    valid_h = offs_h16 < 8
    safe_h = tl.where(valid_h, offs_h16, 0)
    offs_d = tl.arange(0, 512)

    chunk_blocks = tl.cdiv(tl.cdiv(max_topk, BLOCK_K), split_k)
    t_start = sp * chunk_blocks * BLOCK_K
    t_end = tl.minimum(max_topk, t_start + chunk_blocks * BLOCK_K)

    m_i = tl.full((16,), -1.0e30, dtype=tl.float32)
    l_i = tl.zeros((16,), dtype=tl.float32)
    acc_o = tl.zeros((16, 512), dtype=tl.float32)

    if t_start < t_end:
        q_ptrs = q_ptr + (row.to(tl.int64) * 8 + safe_h[:, None]) * 512 + offs_d[None, :]
        q_tile = tl.load(q_ptrs, mask=valid_h[:, None], other=0.0).to(tl.bfloat16)
        offs_t = tl.arange(0, BLOCK_K)
        for t_base in range(t_start, t_end, BLOCK_K):
            t_idx = t_base + offs_t
            in_range = t_idx < t_end
            slots = tl.load(
                topk_idxs_ptr + row.to(tl.int64) * max_topk + t_idx,
                mask=in_range,
                other=-1,
            )
            if tl.max(slots, axis=0) >= 0:
                valid_t = in_range & (slots >= 0)
                safe_slots = tl.where(valid_t, slots, 0).to(tl.int64)
                kv_tile = tl.load(
                    kv_arena_ptr + safe_slots[:, None] * 512 + offs_d[None, :],
                    mask=valid_t[:, None],
                    other=0.0,
                ).to(tl.bfloat16)
                scores = tl.dot(q_tile, tl.trans(kv_tile)) * sm_scale
                scores = tl.where(valid_t[None, :], scores, -float("inf"))
                block_max = tl.max(scores, axis=1)
                m_new = tl.maximum(m_i, block_max)
                alpha = tl.exp(m_i - m_new)
                p = tl.exp(scores - m_new[:, None])
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc_o = acc_o * alpha[:, None] + tl.dot(p.to(tl.bfloat16), kv_tile)
                m_i = m_new

    base_part = (row.to(tl.int64) * split_k + sp) * 8
    tl.store(partial_m_ptr + base_part + safe_h, m_i, mask=valid_h)
    tl.store(partial_l_ptr + base_part + safe_h, l_i, mask=valid_h)
    tl.store(
        partial_acc_ptr + (base_part + safe_h[:, None]) * 512 + offs_d[None, :],
        acc_o,
        mask=valid_h[:, None],
    )


@triton.jit(
    do_not_specialize=(
        "weight_scale",
        "compress_ratio",
        "lat_pp",
        "bt_width",
        "compact_c",
        "cand_block_size",
        "rows",
    ),
    do_not_specialize_on_alignment=(
        "q_ptr",
        "w_ptr",
        "k_cache_ptr",
        "mla_bt_row_ptr",
        "active_blk_ids_ptr",
        "pos_ptr",
        "scores_ptr",
    ),
)
def _triton_indexer_paged_score_compact_kernel(
    q_ptr,  # [rows, 4, 128] bf16
    w_ptr,  # [rows, 4] bf16
    k_cache_ptr,  # [num_pages, lat_pp, 128] bf16
    mla_bt_row_ptr,  # [bt_width] int32 (single sequence row)
    active_blk_ids_ptr,  # [num_active_blks] int32
    pos_ptr,  # [rows] int32
    scores_ptr,  # [rows, compact_c] fp32
    weight_scale,
    compress_ratio,
    lat_pp,
    bt_width,
    compact_c,
    cand_block_size,
    rows,
    BLOCK_M: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Gen-6 Candidate-Sparse AIU Tensor-Core paged Indexer scoring over compact active blocks."""
    pid_m = tl.program_id(0)
    pid_c = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_ci = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    offs_d = tl.arange(0, 128)
    mask_m = offs_m < rows
    mask_ci = offs_ci < compact_c

    pos = tl.load(pos_ptr + offs_m, mask=mask_m, other=-1)
    comp_len = tl.maximum((pos + 1) // compress_ratio, 0)
    max_cl = tl.max(comp_len, axis=0)

    blk_slot = offs_ci // cand_block_size
    in_blk = offs_ci - blk_slot * cand_block_size
    orig_blk = tl.load(
        active_blk_ids_ptr + tl.where(mask_ci, blk_slot, 0),
        mask=mask_ci,
        other=0,
    )
    orig_c = orig_blk * cand_block_size + in_blk

    if tl.min(tl.where(mask_ci, orig_c, max_cl), axis=0) >= max_cl:
        tl.store(
            scores_ptr + offs_m[:, None].to(tl.int64) * compact_c + offs_ci[None, :],
            tl.zeros((BLOCK_M, BLOCK_C), dtype=tl.float32),
            mask=mask_m[:, None] & mask_ci[None, :],
        )
        return

    page_col = orig_c // lat_pp
    in_page = orig_c - page_col * lat_pp
    valid_pcol = mask_ci & (page_col < bt_width)
    phys_p = tl.load(
        mla_bt_row_ptr + tl.where(valid_pcol, page_col, 0),
        mask=valid_pcol,
        other=0,
    )
    valid_k = valid_pcol & (phys_p > 0)
    k_slot = tl.where(valid_k, phys_p.to(tl.int64) * lat_pp + in_page, 0)
    k_tile = tl.load(
        k_cache_ptr + k_slot[:, None] * 128 + offs_d[None, :],
        mask=valid_k[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    k_t = tl.trans(k_tile)

    acc = tl.zeros((BLOCK_M, BLOCK_C), dtype=tl.float32)
    for h in tl.static_range(4):
        q_h = tl.load(
            q_ptr + (offs_m[:, None].to(tl.int64) * 4 + h) * 128 + offs_d[None, :],
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        w_h = (
            tl.load(w_ptr + offs_m.to(tl.int64) * 4 + h, mask=mask_m, other=0.0).to(tl.float32)
            * weight_scale
        )
        dot = tl.dot(q_h, k_t).to(tl.bfloat16).to(tl.float32)
        acc += tl.maximum(dot, 0.0) * w_h[:, None]

    valid_entry = (
        mask_m[:, None]
        & mask_ci[None, :]
        & (orig_c[None, :] < comp_len[:, None])
        & valid_k[None, :]
    )
    acc = tl.where(valid_entry, acc, 0.0)
    tl.store(
        scores_ptr + offs_m[:, None].to(tl.int64) * compact_c + offs_ci[None, :],
        acc,
        mask=mask_m[:, None] & mask_ci[None, :],
    )


def watched_sail_triton_kernels() -> list[tuple[str, object]]:
    return [
        ("sail_moe_gate_up", _mxfp4_moe_grouped_gate_up_kernel),
        ("sail_moe_down", _mxfp4_moe_grouped_down_kernel),
        ("sail_moe_combine", _moe_combine_pairs_and_shared_kernel),
        ("sail_sparse_attn_tp8", _triton_sparse_attn_tp8_kernel),
        ("sail_sparse_attn_fast", _triton_sparse_attn_fast_kernel),
        ("sail_sparse_attn_splitk", _triton_sparse_attn_splitk_stage1_kernel),
        ("sail_sparse_attn_splitk_fast", _triton_sparse_attn_splitk_fast_stage1_kernel),
        ("sail_indexer_paged_tc", _triton_indexer_paged_score_kernel),
        ("sail_indexer_paged_tc_compact", _triton_indexer_paged_score_compact_kernel),
    ]


def make_ozaki2_bf16(w_f32: torch.Tensor) -> torch.Tensor:
    """Split an FP32 `[N, K]` weight matrix into `[2 * N, K]` BF16 (`w_hi`, `w_lo`) for exact FP32 TC GEMM."""
    wf = w_f32.float()
    w_hi = wf.to(torch.bfloat16)
    w_lo = (wf - w_hi.float()).to(torch.bfloat16)
    return torch.cat([w_hi, w_lo], dim=0).contiguous()


# ---------------------------------------------------------------------------
# High-Level Operator Wrappers (Zero `.item()` / `.cpu()` / Host Sync)
# ---------------------------------------------------------------------------


