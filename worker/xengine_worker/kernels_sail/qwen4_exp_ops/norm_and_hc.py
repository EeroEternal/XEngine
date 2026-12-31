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

import math

import torch
import triton
import triton.language as tl

_INV_SQRT_128 = 1.0 / math.sqrt(128.0)
_INV_SQRT_256 = 1.0 / math.sqrt(256.0)
_INV_SQRT_2560 = 1.0 / math.sqrt(2560.0)

_SAIL_MOE_EP_ALIGN_FN = None
_SAIL_MOE_EP_ALIGN_PROBED = False


def _get_sail_moe_ep_align_fn():
    global _SAIL_MOE_EP_ALIGN_FN, _SAIL_MOE_EP_ALIGN_PROBED
    if not _SAIL_MOE_EP_ALIGN_PROBED:
        _SAIL_MOE_EP_ALIGN_PROBED = True
        try:
            from xengine_worker.kernels_sail.ppu_collectives import get_sail_ops_extension

            ext = get_sail_ops_extension()
            _SAIL_MOE_EP_ALIGN_FN = getattr(ext, "launch_moe_ep_align_block_size", None)
        except Exception:
            _SAIL_MOE_EP_ALIGN_FN = None
    return _SAIL_MOE_EP_ALIGN_FN


# ---------------------------------------------------------------------------
# 1. Zero-centered RMSNorm (`(x * rsqrt(mean(x^2) + eps)) * (1.0 + w)`)
# ---------------------------------------------------------------------------


@triton.jit
def _qwen4_group_rmsnorm_kernel(
    x_ptr,
    w_ptr,
    out_ptr,
    eps,
    N_GROUPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    g = tl.program_id(1).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < GROUP_SIZE
    row_off = row * (N_GROUPS * GROUP_SIZE) + g * GROUP_SIZE + offs
    w_off = g * GROUP_SIZE + offs

    x = tl.load(x_ptr + row_off, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + w_off, mask=mask, other=0.0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / GROUP_SIZE) + eps)
    y = x * inv_rms * (1.0 + w)
    tl.store(out_ptr + row_off, y.to(tl.bfloat16), mask=mask)


def group_zero_centered_rmsnorm(
    x: torch.Tensor,
    w: torch.Tensor,
    *,
    group_size: int,
    eps: float = 1e-6,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    rows, total_d = x.shape
    n_groups = total_d // group_size
    if out is None:
        out = torch.empty_like(x)
    block_d = triton.next_power_of_2(group_size)
    _qwen4_group_rmsnorm_kernel[(rows, n_groups)](
        x,
        w,
        out,
        eps,
        N_GROUPS=n_groups,
        GROUP_SIZE=group_size,
        BLOCK_D=block_d,
        num_warps=4 if block_d <= 2048 else 8,
    )
    return out


# ---------------------------------------------------------------------------
# 2. Gated Residual (Hyper-Connections, hc_count=4, hidden_size=2560)
# ---------------------------------------------------------------------------


@triton.jit
def _gated_residual_mix_mean_kernel(
    mix_raw_ptr,
    normed_ptr,
    mixed_out_ptr,
    HC_COUNT: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h_blk = tl.program_id(1).to(tl.int64)
    offs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < HIDDEN
    base = row * (HC_COUNT * HIDDEN)
    acc = tl.zeros([BLOCK_H], dtype=tl.float32)
    for s in tl.static_range(0, HC_COUNT):
        m = tl.load(mix_raw_ptr + base + s * HIDDEN + offs, mask=mask, other=0.0).to(tl.float32)
        n = tl.load(normed_ptr + base + s * HIDDEN + offs, mask=mask, other=0.0).to(tl.float32)
        acc += tl.sigmoid(m) * n
    acc = acc * (1.0 / HC_COUNT)
    tl.store(mixed_out_ptr + row * HIDDEN + offs, acc.to(tl.bfloat16), mask=mask)


def gated_residual_mix_mean(
    mix_raw: torch.Tensor,
    normed: torch.Tensor,
    *,
    hc_count: int = 4,
    hidden: int = 2560,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    rows = mix_raw.shape[0]
    if out is None:
        out = torch.empty((rows, hidden), dtype=mix_raw.dtype, device=mix_raw.device)
    block_h = 256
    _gated_residual_mix_mean_kernel[(rows, triton.cdiv(hidden, block_h))](
        mix_raw,
        normed,
        out,
        HC_COUNT=hc_count,
        HIDDEN=hidden,
        BLOCK_H=block_h,
        num_warps=4,
    )
    return out


@triton.jit
def _gated_residual_inject_kernel(
    hyper_in_ptr,
    sub_out_ptr,
    inj_w_ptr,
    hyper_out_ptr,
    HC_COUNT: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    h_blk = tl.program_id(1).to(tl.int64)
    offs = h_blk * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offs < HIDDEN
    sub = tl.load(sub_out_ptr + row * HIDDEN + offs, mask=mask, other=0.0).to(tl.float32)
    base_hyper = row * (HC_COUNT * HIDDEN)
    for s in tl.static_range(0, HC_COUNT):
        w = tl.load(inj_w_ptr + row * HC_COUNT + s).to(tl.float32)
        h_in = tl.load(hyper_in_ptr + base_hyper + s * HIDDEN + offs, mask=mask, other=0.0).to(
            tl.float32
        )
        tl.store(
            hyper_out_ptr + base_hyper + s * HIDDEN + offs,
            (h_in + sub * w).to(tl.bfloat16),
            mask=mask,
        )


@triton.jit
def _qwen4_hc_down_act_kernel(
    down_inj_ptr,
    mix_low_ptr,
    inj_out_ptr,
    stride_in_row,
    LR: tl.constexpr,
    HC_COUNT: tl.constexpr,
    INV_HC: tl.constexpr,
    BLOCK_LR: tl.constexpr,
    HAS_INJECT: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    in_base = down_inj_ptr + row * stride_in_row
    offs = tl.arange(0, BLOCK_LR)
    mask = offs < LR
    x = tl.load(in_base + offs, mask=mask, other=0.0).to(tl.float32) * INV_HC
    y = x * tl.sigmoid(x)
    tl.store(mix_low_ptr + row * LR + offs, y.to(tl.bfloat16), mask=mask)
    if HAS_INJECT:
        s_offs = tl.arange(0, HC_COUNT)
        w = tl.load(in_base + LR + s_offs).to(tl.float32) * INV_HC
        inj = 2.0 * tl.sigmoid(w)
        tl.store(inj_out_ptr + row * HC_COUNT + s_offs, inj.to(tl.bfloat16))


def gated_residual_down_act(
    down_inj: torch.Tensor,
    *,
    hc_lowrank: int = 320,
    hc_count: int = 4,
    has_inject: bool = True,
    mix_low_out: torch.Tensor | None = None,
    inj_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused `silu(down_inj[:, :lr] / hc_count)` + `2*sigmoid(down_inj[:, lr:] / hc_count)`."""
    rows = down_inj.shape[0]
    mix_low = (
        torch.empty((rows, hc_lowrank), dtype=down_inj.dtype, device=down_inj.device)
        if mix_low_out is None
        else mix_low_out[:rows]
    )
    if has_inject:
        inj = (
            torch.empty((rows, hc_count), dtype=down_inj.dtype, device=down_inj.device)
            if inj_out is None
            else inj_out[:rows]
        )
    else:
        inj = mix_low  # dummy pointer, never accessed when HAS_INJECT=False
    _qwen4_hc_down_act_kernel[(rows,)](
        down_inj,
        mix_low,
        inj,
        down_inj.stride(0),
        LR=hc_lowrank,
        HC_COUNT=hc_count,
        INV_HC=1.0 / float(hc_count),
        BLOCK_LR=triton.next_power_of_2(hc_lowrank),
        HAS_INJECT=has_inject,
        num_warps=4,
    )
    return mix_low, (inj if has_inject else None)


@triton.jit
def _qwen4_inject_and_group_rmsnorm_kernel(
    hyper_ptr,
    sub_out_ptr,
    inj_w_ptr,
    norm_w_ptr,
    normed_out_ptr,
    eps,
    HC_COUNT: tl.constexpr,
    HIDDEN: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1).to(tl.int64)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < HIDDEN
    h_off = row * (HC_COUNT * HIDDEN) + s * HIDDEN + offs
    h_in = tl.load(hyper_ptr + h_off, mask=mask, other=0.0).to(tl.float32)
    sub = tl.load(sub_out_ptr + row * HIDDEN + offs, mask=mask, other=0.0).to(tl.float32)
    w_inj = tl.load(inj_w_ptr + row * HC_COUNT + s).to(tl.float32)
    h_new_bf16 = (h_in + sub * w_inj).to(tl.bfloat16)
    tl.store(hyper_ptr + h_off, h_new_bf16, mask=mask)

    x = h_new_bf16.to(tl.float32)
    w_norm = tl.load(norm_w_ptr + s * HIDDEN + offs, mask=mask, other=0.0).to(tl.float32)
    inv_rms = tl.rsqrt(tl.sum(x * x, axis=0) * (1.0 / HIDDEN) + eps)
    y = x * inv_rms * (1.0 + w_norm)
    tl.store(normed_out_ptr + h_off, y.to(tl.bfloat16), mask=mask)


def gated_residual_inject_and_rmsnorm(
    hyper_in: torch.Tensor,
    sub_out: torch.Tensor,
    inj_weights: torch.Tensor,
    next_norm_w: torch.Tensor,
    *,
    eps: float = 1e-6,
    normed_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused in-place `gated_residual_inject` + next-block `group_zero_centered_rmsnorm`."""
    rows, hidden = sub_out.shape
    hc_count = inj_weights.shape[1]
    if normed_out is None:
        normed_out = torch.empty_like(hyper_in)
    block_d = triton.next_power_of_2(hidden)
    _qwen4_inject_and_group_rmsnorm_kernel[(rows, hc_count)](
        hyper_in,
        sub_out,
        inj_weights,
        next_norm_w,
        normed_out,
        eps,
        HC_COUNT=hc_count,
        HIDDEN=hidden,
        BLOCK_D=block_d,
        num_warps=4 if block_d <= 2048 else 8,
    )
    return hyper_in, normed_out


def gated_residual_inject(
    hyper_in: torch.Tensor,
    sub_out: torch.Tensor,
    inj_weights: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    rows, hidden = sub_out.shape
    hc_count = inj_weights.shape[1]
    if out is None:
        out = hyper_in
    block_h = 256
    _gated_residual_inject_kernel[(rows, triton.cdiv(hidden, block_h))](
        hyper_in,
        sub_out,
        inj_weights,
        out,
        HC_COUNT=hc_count,
        HIDDEN=hidden,
        BLOCK_H=block_h,
        num_warps=4,
    )
    return out


# ---------------------------------------------------------------------------
# 3. Gated DeltaNet (`linear_attention`, 2 K-heads / 6 V-heads per TP=8 rank)
