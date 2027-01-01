# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Qwen4-35B-A3B (`qwen4_moe`) compute kernels for Huawei Ascend 910C (`torch_npu` + Ascend C).

Shares `libxengine_ascend_ops.so` (pure C ABI, NPUGraph-safe) with `dsv41_ascend_ops.py` and
provides dedicated Ascend C kernels for:
- 4-stream Hyper-Connections (GroupedGemmaRMSNorm, down/up mix, fused combine+norm)
- Per-Layer Embedding (16-head n-gram lookup, signed-sqrt sigmoid gate, dilated k=4 d=3 conv1d)
- GatedDeltaNet (causal conv1d, UB-resident FP32 128x128 delta recurrence + RMSNorm*sigmoid(z),
  and CANN `npu_chunk_gated_delta_rule` prefill integration)
- Qwen Sparse Attention (fused prologue, Block-4 compressed-K, Block-4 ReLU indexer score,
  paged GQA + Split-K dense & sparse + FIA TND prefill)
- 256-expert Top-8 MoE (fused router + shared SwiGLU + BF16 FRACTAL_NZ `npu_grouped_matmul`)
- Fused batch state rollback and MTP helpers
"""

from __future__ import annotations

from collections.abc import Iterator
import contextlib
import ctypes
from typing import Any

import torch

from xengine_worker.kernels_ascend.cabi_status import (
    bind_launch_restype,
    detect_launch_status_abi,
    get_registration_status,
)
from xengine_worker.kernels_ascend.dsv41_ascend_ops import (
    get_npu_vector_core_num,
    is_ascend_no_aclnn_mode,
)
from xengine_worker.models._qwen4_common import (
    should_use_ascend_async_taskq,
)


def build_qwen4_neox_cos_sin_table(
    max_pos: int,
    *,
    rotary_dim: int = 64,
    rope_theta: float = 10_000_000.0,
    device: torch.device,
) -> torch.Tensor:
    """Precompute BF16-exact NeoX half-split cos/sin table `[max_pos, rotary_dim]` in FP32.

    Matches HuggingFace Qwen4 1D text mRoPE: `inv_freq = 1 / (theta ** (arange(0, 64, 2) / 64))`,
    cos/sin rounded to BF16 before rotation and stored as FP32 `[cos(32), sin(32)]` for direct
    vector loads in Ascend C.
    """
    half = rotary_dim // 2
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / float(rotary_dim))
    )
    pos = torch.arange(max_pos, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    cos = torch.cos(freqs).to(torch.bfloat16).to(torch.float32)
    sin = torch.sin(freqs).to(torch.bfloat16).to(torch.float32)
    table = torch.empty((max_pos, rotary_dim), dtype=torch.float32)
    table[:, :half] = cos
    table[:, half:] = sin
    return table.to(device=device, non_blocking=False).contiguous()


def _gemma_rmsnorm_neox_rope64(
    x: torch.Tensor,
    weight: torch.Tensor,
    cos_row: torch.Tensor,
    sin_row: torch.Tensor,
    *,
    eps: float,
) -> torch.Tensor:
    """Apply GemmaRMSNorm (`1 + w`), BF16 round, and partial NeoX RoPE(64) on `[..., D]`."""
    x_f = x.float()
    inv_rms = torch.rsqrt((x_f * x_f).mean(dim=-1, keepdim=True) + eps)
    normed = (x_f * inv_rms * (1.0 + weight.float())).to(torch.bfloat16).float()
    c = cos_row.float()
    s = sin_row.float()
    while c.ndim < normed.ndim:
        c = c.unsqueeze(-2)
        s = s.unsqueeze(-2)
    x_lo = normed[..., :32]
    x_hi = normed[..., 32:64]
    rot_lo = x_lo * c - x_hi * s
    rot_hi = x_hi * c + x_lo * s
    return torch.cat([rot_lo, rot_hi, normed[..., 64:]], dim=-1).to(torch.bfloat16)


def qwen4_qsa_prologue_multimodal(
    qkv_idx: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    idx_q_norm_w: torch.Tensor,
    idx_k_norm_w: torch.Tensor,
    cos_sin_table: torch.Tensor,
    positions: torch.Tensor,
    slot_mapping: torch.Tensor,
    qsl: torch.Tensor,
    req_slots: torch.Tensor,
    q_out: torch.Tensor,
    gate_out: torch.Tensor,
    idx_q_out: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    idx_k_tails: torch.Tensor,
    idx_k_comp_cache: torch.Tensor,
    *,
    num_seqs: int,
    n_q: int,
    n_kv: int = 1,
    eps: float = 1.0e-6,
    is_decode: bool = False,
    save_idx_k_tails: torch.Tensor | None = None,
    mm_cos_row: torch.Tensor | None = None,
    mm_sin_row: torch.Tensor | None = None,
    rope_positions: torch.Tensor | None = None,
    pos_np: Any | None = None,
    rope_pos_np: Any | None = None,
    slot_mapping_np: Any | None = None,
    qsl_np: Any | None = None,
    req_slots_np: Any | None = None,
) -> None:
    """Pure-PyTorch Qwen4 QSA prologue supporting per-row 3D mRoPE (`mm_cos_row`/`mm_sin_row`)
    and post-vision decode/verify 1D mRoPE delta (`rope_positions`) with exact Ascend C parity."""
    rows = int(qkv_idx.shape[0])
    if rows == 0 or num_seqs == 0:
        return
    use_row_cs = mm_cos_row is not None and mm_sin_row is not None
    if use_row_cs:
        assert mm_cos_row is not None and mm_sin_row is not None
        cos_row = mm_cos_row[:rows]
        sin_row = mm_sin_row[:rows]
    else:
        eff_rp = (
            rope_positions[:rows] if rope_positions is not None else positions[:rows]
        ).to(torch.int64).clamp(min=0, max=int(cos_sin_table.shape[0]) - 1)
        cs = cos_sin_table.index_select(0, eff_rp)
        cos_row = cs[:, :32]
        sin_row = cs[:, 32:64]

    k_col = n_q * 512
    v_col = k_col + n_kv * 256
    iq_col = v_col + n_kv * 256
    ik_col = iq_col + 512

    q_gate = qkv_idx[:, :k_col].view(rows, n_q, 2, 256)
    q_raw = q_gate[:, :, 0, :]
    gate_out.copy_(q_gate[:, :, 1, :])
    q_out.copy_(_gemma_rmsnorm_neox_rope64(q_raw, q_norm_w, cos_row, sin_row, eps=eps))

    k_raw = qkv_idx[:, k_col:v_col].view(rows, n_kv, 256)
    v_raw = qkv_idx[:, v_col:iq_col].view(rows, n_kv, 256)
    k_rot = _gemma_rmsnorm_neox_rope64(k_raw, k_norm_w, cos_row, sin_row, eps=eps)

    valid_mask = slot_mapping[:rows] >= 0
    valid_rows = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
    if valid_rows.numel() > 0:
        valid_slots = slot_mapping.index_select(0, valid_rows).to(torch.int64)
        if n_kv == 1:
            k_flat = k_cache.view(-1, 256)
            v_flat = v_cache.view(-1, 256)
            k_flat.index_copy_(0, valid_slots, k_rot.index_select(0, valid_rows)[:, 0, :])
            v_flat.index_copy_(0, valid_slots, v_raw.index_select(0, valid_rows)[:, 0, :])
        else:
            for kh in range(n_kv):
                k_flat = k_cache[kh].view(-1, 256)
                v_flat = v_cache[kh].view(-1, 256)
                k_flat.index_copy_(0, valid_slots, k_rot.index_select(0, valid_rows)[:, kh, :])
                v_flat.index_copy_(0, valid_slots, v_raw.index_select(0, valid_rows)[:, kh, :])

    iq_raw = qkv_idx[:, iq_col:ik_col].view(rows, 4, 128)
    idx_q_out.copy_(_gemma_rmsnorm_neox_rope64(iq_raw, idx_q_norm_w, cos_row, sin_row, eps=eps))

    idx_k_raw = qkv_idx[:, ik_col : ik_col + 128]
    pos_arr = pos_np if pos_np is not None else positions[:rows].detach().to("cpu").numpy()
    rope_arr = (
        rope_pos_np
        if rope_pos_np is not None
        else (
            rope_positions[:rows].detach().to("cpu").numpy()
            if rope_positions is not None
            else pos_arr
        )
    )
    slot_map_arr = (
        slot_mapping_np
        if slot_mapping_np is not None
        else slot_mapping[:rows].detach().to("cpu").numpy()
    )
    req_slots_arr = (
        req_slots_np
        if req_slots_np is not None
        else req_slots[:num_seqs].detach().to("cpu").numpy()
    )
    if is_decode:
        qsl_arr = list(range(num_seqs + 1))
    elif qsl_np is not None:
        qsl_arr = [int(qsl_np[i]) for i in range(num_seqs + 1)]
    else:
        qsl_arr = [int(x) for x in qsl[: num_seqs + 1].detach().to("cpu").numpy()]

    max_cs_idx = int(cos_sin_table.shape[0]) - 1
    for s_i in range(num_seqs):
        q0 = int(qsl_arr[s_i])
        q1 = int(qsl_arr[s_i + 1])
        q_len = q1 - q0
        if q_len <= 0:
            continue
        req_slot = int(req_slots_arr[s_i])
        tail = idx_k_tails[req_slot].clone()
        for rel in range(q_len):
            t = q0 + rel
            kv_slot = int(slot_map_arr[t])
            pos = int(pos_arr[t])
            if kv_slot >= 0:
                rem = pos & 3
                if rem < 3:
                    tail[rem].copy_(idx_k_raw[t])
                else:
                    k_mean = (
                        (
                            tail[0].float()
                            + tail[1].float()
                            + tail[2].float()
                            + idx_k_raw[t].float()
                        )
                        * 0.25
                    ).to(torch.bfloat16)
                    if use_row_cs:
                        cs_row = max(q0, t - 3)
                        c_b = cos_row[cs_row]
                        s_b = sin_row[cs_row]
                    else:
                        first_rp = max(0, min(max_cs_idx, int(rope_arr[t]) - 3))
                        cs_b = cos_sin_table[first_rp]
                        c_b = cs_b[:32]
                        s_b = cs_b[32:64]
                    k_comp = _gemma_rmsnorm_neox_rope64(
                        k_mean, idx_k_norm_w, c_b, s_b, eps=eps
                    )
                    phys_page = kv_slot >> 4
                    blk_in_page = (pos >> 2) & 3
                    idx_k_comp_cache[phys_page, blk_in_page].copy_(k_comp)
            if save_idx_k_tails is not None and rel < q_len - 1 and rel < 4:
                save_idx_k_tails[s_i * 4 + rel].copy_(tail)
        idx_k_tails[req_slot].copy_(tail)


class _Qwen4OpsInitMixin:
    """C-ABI bindings to Qwen4 Ascend C kernels in `libxengine_ascend_ops.so`."""

    def __init__(self, lib: ctypes.CDLL) -> None:
        self._lib = lib
        abi_version = detect_launch_status_abi(lib)
        self._launch_status_abi: int = abi_version
        self._aiv_cores = get_npu_vector_core_num()

        lib.xengine_launch_qwen4_grouped_gemma_rmsnorm.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        bind_launch_restype(lib.xengine_launch_qwen4_grouped_gemma_rmsnorm, "xengine_launch_qwen4_grouped_gemma_rmsnorm", abi_version=abi_version)

        lib.xengine_launch_qwen4_ungrouped_gemma_rmsnorm.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        bind_launch_restype(lib.xengine_launch_qwen4_ungrouped_gemma_rmsnorm, "xengine_launch_qwen4_ungrouped_gemma_rmsnorm", abi_version=abi_version)

        lib.xengine_launch_qwen4_hc_down_act.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        bind_launch_restype(lib.xengine_launch_qwen4_hc_down_act, "xengine_launch_qwen4_hc_down_act", abi_version=abi_version)

        lib.xengine_launch_qwen4_hc_up_mix_mean.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        bind_launch_restype(lib.xengine_launch_qwen4_hc_up_mix_mean, "xengine_launch_qwen4_hc_up_mix_mean", abi_version=abi_version)

        lib.xengine_launch_qwen4_hc_combine_and_rmsnorm.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        bind_launch_restype(lib.xengine_launch_qwen4_hc_combine_and_rmsnorm, "xengine_launch_qwen4_hc_combine_and_rmsnorm", abi_version=abi_version)

        lib.xengine_launch_qwen4_ple_ngram_lookup.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        bind_launch_restype(lib.xengine_launch_qwen4_ple_ngram_lookup, "xengine_launch_qwen4_ple_ngram_lookup", abi_version=abi_version)

        lib.xengine_launch_qwen4_ple_signed_sqrt_gate_norm.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        bind_launch_restype(lib.xengine_launch_qwen4_ple_signed_sqrt_gate_norm, "xengine_launch_qwen4_ple_signed_sqrt_gate_norm", abi_version=abi_version)

        lib.xengine_launch_qwen4_ple_dilated_conv1d_add.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        bind_launch_restype(lib.xengine_launch_qwen4_ple_dilated_conv1d_add, "xengine_launch_qwen4_ple_dilated_conv1d_add", abi_version=abi_version)

        if hasattr(lib, "xengine_launch_qwen4_ple_dilated_conv1d_add_prefill"):
            lib.xengine_launch_qwen4_ple_dilated_conv1d_add_prefill.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_qwen4_ple_dilated_conv1d_add_prefill, "xengine_launch_qwen4_ple_dilated_conv1d_add_prefill", abi_version=abi_version)

        lib.xengine_launch_qwen4_gdn_conv1d.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        bind_launch_restype(lib.xengine_launch_qwen4_gdn_conv1d, "xengine_launch_qwen4_gdn_conv1d", abi_version=abi_version)

        if hasattr(lib, "xengine_launch_qwen4_gdn_conv1d_prefill"):
            lib.xengine_launch_qwen4_gdn_conv1d_prefill.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_qwen4_gdn_conv1d_prefill, "xengine_launch_qwen4_gdn_conv1d_prefill", abi_version=abi_version)

        self.has_gdn_conv1d_prefill_apc: bool = hasattr(
            lib, "xengine_launch_qwen4_gdn_conv1d_prefill_apc"
        )
        if self.has_gdn_conv1d_prefill_apc:
            lib.xengine_launch_qwen4_gdn_conv1d_prefill_apc.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_qwen4_gdn_conv1d_prefill_apc, "xengine_launch_qwen4_gdn_conv1d_prefill_apc", abi_version=abi_version)

        lib.xengine_launch_qwen4_gdn_delta_recurrence_gated_norm.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        bind_launch_restype(lib.xengine_launch_qwen4_gdn_delta_recurrence_gated_norm, "xengine_launch_qwen4_gdn_delta_recurrence_gated_norm", abi_version=abi_version)

        self.has_gdn_delta_recurrence_delta = hasattr(
            lib, "xengine_launch_qwen4_gdn_delta_recurrence_delta_gated_norm"
        )
        if self.has_gdn_delta_recurrence_delta:
            lib.xengine_launch_qwen4_gdn_delta_recurrence_delta_gated_norm.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_float,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_qwen4_gdn_delta_recurrence_delta_gated_norm, "xengine_launch_qwen4_gdn_delta_recurrence_delta_gated_norm", abi_version=abi_version)

        self.has_gdn_delta_recurrence_splitv = hasattr(
            lib, "xengine_launch_qwen4_gdn_delta_recurrence_splitv_gated_norm"
        )
        if self.has_gdn_delta_recurrence_splitv:
            lib.xengine_launch_qwen4_gdn_delta_recurrence_splitv_gated_norm.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_float,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_qwen4_gdn_delta_recurrence_splitv_gated_norm, "xengine_launch_qwen4_gdn_delta_recurrence_splitv_gated_norm", abi_version=abi_version)

        self.has_gdn_delta_recurrence_splitv_delta = hasattr(
            lib, "xengine_launch_qwen4_gdn_delta_recurrence_splitv_delta_gated_norm"
        )
        if self.has_gdn_delta_recurrence_splitv_delta:
            lib.xengine_launch_qwen4_gdn_delta_recurrence_splitv_delta_gated_norm.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_float,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_qwen4_gdn_delta_recurrence_splitv_delta_gated_norm, "xengine_launch_qwen4_gdn_delta_recurrence_splitv_delta_gated_norm", abi_version=abi_version)

        self.has_gdn_delta_recurrence_splitv_apc = hasattr(
            lib, "xengine_launch_qwen4_gdn_delta_recurrence_splitv_apc_gated_norm"
        )
        if self.has_gdn_delta_recurrence_splitv_apc:
            lib.xengine_launch_qwen4_gdn_delta_recurrence_splitv_apc_gated_norm.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_float,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_qwen4_gdn_delta_recurrence_splitv_apc_gated_norm, "xengine_launch_qwen4_gdn_delta_recurrence_splitv_apc_gated_norm", abi_version=abi_version)

        self.has_gdn_delta_recurrence_splitv_apc_delta = hasattr(
            lib, "xengine_launch_qwen4_gdn_delta_recurrence_splitv_apc_delta_gated_norm"
        )
        if self.has_gdn_delta_recurrence_splitv_apc_delta:
            lib.xengine_launch_qwen4_gdn_delta_recurrence_splitv_apc_delta_gated_norm.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_float,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_qwen4_gdn_delta_recurrence_splitv_apc_delta_gated_norm, "xengine_launch_qwen4_gdn_delta_recurrence_splitv_apc_delta_gated_norm", abi_version=abi_version)

        lib.xengine_launch_qwen4_gdn_prefill_prep.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        bind_launch_restype(lib.xengine_launch_qwen4_gdn_prefill_prep, "xengine_launch_qwen4_gdn_prefill_prep", abi_version=abi_version)

        self.has_gdn_wy_kernels = (
            hasattr(lib, "xengine_launch_qwen4_gdn_wy_pack")
            and hasattr(lib, "xengine_launch_qwen4_gdn_wy128_prep_schur")
            and hasattr(lib, "xengine_launch_qwen4_gdn_wy_pack_2x2_tril")
            and hasattr(lib, "xengine_launch_qwen4_gdn_wy_unpack_add")
        )
        self.has_gdn_wy_fused_kernels = (
            self.has_gdn_wy_kernels
            and hasattr(lib, "xengine_launch_qwen4_gdn_wy_pack_from_conv")
            and hasattr(lib, "xengine_launch_qwen4_gdn_wy_neg_add_diag")
            and hasattr(lib, "xengine_launch_qwen4_gdn_wy_unpack_add_rmsnorm_gated")
        )
        self.has_gdn_wy_neg_add_diag_masked = (
            self.has_gdn_wy_fused_kernels
            and hasattr(lib, "xengine_launch_qwen4_gdn_wy_neg_add_diag_masked")
        )
        self.has_gdn_wy_cube_schur_wu = (
            self.has_gdn_wy_fused_kernels
            and hasattr(lib, "xengine_launch_qwen4_gdn_wy128_schur_wu_cube")
        )
        self.has_gdn_wy_cube_scan = (
            self.has_gdn_wy_cube_schur_wu
            and hasattr(lib, "xengine_launch_qwen4_gdn_wy128_mb_blk_reduce_cube")
            and hasattr(lib, "xengine_launch_qwen4_gdn_wy128_blk_scan_cube")
            and hasattr(lib, "xengine_launch_qwen4_gdn_wy128_prop_vny_cube")
        )
        if self.has_gdn_wy_kernels:
            lib.xengine_launch_qwen4_gdn_wy_pack.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_float,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_qwen4_gdn_wy_pack, "xengine_launch_qwen4_gdn_wy_pack", abi_version=abi_version)

            lib.xengine_launch_qwen4_gdn_wy128_prep_schur.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_float,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_qwen4_gdn_wy128_prep_schur, "xengine_launch_qwen4_gdn_wy128_prep_schur", abi_version=abi_version)

            lib.xengine_launch_qwen4_gdn_wy_pack_2x2_tril.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_qwen4_gdn_wy_pack_2x2_tril, "xengine_launch_qwen4_gdn_wy_pack_2x2_tril", abi_version=abi_version)

            lib.xengine_launch_qwen4_gdn_wy_unpack_add.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_qwen4_gdn_wy_unpack_add, "xengine_launch_qwen4_gdn_wy_unpack_add", abi_version=abi_version)

        if self.has_gdn_wy_fused_kernels:
            lib.xengine_launch_qwen4_gdn_wy_pack_from_conv.argtypes = (
                [ctypes.c_void_p] * 15
                + [ctypes.c_int32] * 6
                + [ctypes.c_float, ctypes.c_int32, ctypes.c_void_p]
            )
            bind_launch_restype(lib.xengine_launch_qwen4_gdn_wy_pack_from_conv, "xengine_launch_qwen4_gdn_wy_pack_from_conv", abi_version=abi_version)

            lib.xengine_launch_qwen4_gdn_wy_neg_add_diag.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_qwen4_gdn_wy_neg_add_diag, "xengine_launch_qwen4_gdn_wy_neg_add_diag", abi_version=abi_version)

            if self.has_gdn_wy_neg_add_diag_masked:
                lib.xengine_launch_qwen4_gdn_wy_neg_add_diag_masked.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_void_p,
                ]
                bind_launch_restype(lib.xengine_launch_qwen4_gdn_wy_neg_add_diag_masked, "xengine_launch_qwen4_gdn_wy_neg_add_diag_masked", abi_version=abi_version)

            lib.xengine_launch_qwen4_gdn_wy_unpack_add_rmsnorm_gated.argtypes = (
                [ctypes.c_void_p] * 6
                + [ctypes.c_int32] * 5
                + [ctypes.c_float, ctypes.c_int32, ctypes.c_void_p]
            )
            bind_launch_restype(lib.xengine_launch_qwen4_gdn_wy_unpack_add_rmsnorm_gated, "xengine_launch_qwen4_gdn_wy_unpack_add_rmsnorm_gated", abi_version=abi_version)

        if self.has_gdn_wy_cube_schur_wu:
            lib.xengine_launch_qwen4_gdn_wy128_schur_wu_cube.argtypes = (
                [ctypes.c_void_p] * 10
                + [ctypes.c_int32, ctypes.c_void_p]
            )
            bind_launch_restype(lib.xengine_launch_qwen4_gdn_wy128_schur_wu_cube, "xengine_launch_qwen4_gdn_wy128_schur_wu_cube", abi_version=abi_version)

        if self.has_gdn_wy_cube_scan:
            lib.xengine_launch_qwen4_gdn_wy128_mb_blk_reduce_cube.argtypes = (
                [ctypes.c_void_p] * 9
                + [ctypes.c_int32] * 3
                + [ctypes.c_void_p]
            )
            bind_launch_restype(lib.xengine_launch_qwen4_gdn_wy128_mb_blk_reduce_cube, "xengine_launch_qwen4_gdn_wy128_mb_blk_reduce_cube", abi_version=abi_version)

            lib.xengine_launch_qwen4_gdn_wy128_blk_scan_cube.argtypes = (
                [ctypes.c_void_p] * 4
                + [ctypes.c_int32] * 3
                + [ctypes.c_void_p]
            )
            bind_launch_restype(lib.xengine_launch_qwen4_gdn_wy128_blk_scan_cube, "xengine_launch_qwen4_gdn_wy128_blk_scan_cube", abi_version=abi_version)

            lib.xengine_launch_qwen4_gdn_wy128_prop_vny_cube.argtypes = (
                [ctypes.c_void_p] * 8
                + [ctypes.c_int32] * 3
                + [ctypes.c_void_p]
            )
            bind_launch_restype(lib.xengine_launch_qwen4_gdn_wy128_prop_vny_cube, "xengine_launch_qwen4_gdn_wy128_prop_vny_cube", abi_version=abi_version)

        lib.xengine_launch_qwen4_gdn_rmsnorm_gated.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        bind_launch_restype(lib.xengine_launch_qwen4_gdn_rmsnorm_gated, "xengine_launch_qwen4_gdn_rmsnorm_gated", abi_version=abi_version)

        lib.xengine_launch_qwen4_qsa_prologue.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        bind_launch_restype(lib.xengine_launch_qwen4_qsa_prologue, "xengine_launch_qwen4_qsa_prologue", abi_version=abi_version)

        lib.xengine_launch_qwen4_qsa_idx_score.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        bind_launch_restype(lib.xengine_launch_qwen4_qsa_idx_score, "xengine_launch_qwen4_qsa_idx_score", abi_version=abi_version)

        self.has_qsa_tile_mean_and_sort = hasattr(
            lib, "xengine_launch_qwen4_qsa_tile_mean_idx_q"
        ) and hasattr(lib, "xengine_launch_qwen4_qsa_sort_int32_rows")
        if self.has_qsa_tile_mean_and_sort:
            lib.xengine_launch_qwen4_qsa_tile_mean_idx_q.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_qwen4_qsa_tile_mean_idx_q, "xengine_launch_qwen4_qsa_tile_mean_idx_q", abi_version=abi_version)
            lib.xengine_launch_qwen4_qsa_sort_int32_rows.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_qwen4_qsa_sort_int32_rows, "xengine_launch_qwen4_qsa_sort_int32_rows", abi_version=abi_version)

        self.has_qsa_cube_idx_score_epilogue = hasattr(
            lib, "xengine_launch_qwen4_qsa_cube_idx_score_epilogue"
        )
        if self.has_qsa_cube_idx_score_epilogue:
            lib.xengine_launch_qwen4_qsa_cube_idx_score_epilogue.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_qwen4_qsa_cube_idx_score_epilogue, "xengine_launch_qwen4_qsa_cube_idx_score_epilogue", abi_version=abi_version)

        lib.xengine_launch_qwen4_qsa_gather_sparse_kv.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        bind_launch_restype(lib.xengine_launch_qwen4_qsa_gather_sparse_kv, "xengine_launch_qwen4_qsa_gather_sparse_kv", abi_version=abi_version)

        lib.xengine_launch_qwen4_qsa_paged_gqa_fwd.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        bind_launch_restype(lib.xengine_launch_qwen4_qsa_paged_gqa_fwd, "xengine_launch_qwen4_qsa_paged_gqa_fwd", abi_version=abi_version)

        lib.xengine_launch_qwen4_qsa_paged_gqa_splitk.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        bind_launch_restype(lib.xengine_launch_qwen4_qsa_paged_gqa_splitk, "xengine_launch_qwen4_qsa_paged_gqa_splitk", abi_version=abi_version)

        lib.xengine_launch_qwen4_qsa_sigmoid_gate_mul.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        bind_launch_restype(lib.xengine_launch_qwen4_qsa_sigmoid_gate_mul, "xengine_launch_qwen4_qsa_sigmoid_gate_mul", abi_version=abi_version)

        lib.xengine_launch_qwen4_router_softmax_topk8_shared.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        bind_launch_restype(lib.xengine_launch_qwen4_router_softmax_topk8_shared, "xengine_launch_qwen4_router_softmax_topk8_shared", abi_version=abi_version)

        lib.xengine_launch_qwen4_batch_rollback_states.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        bind_launch_restype(lib.xengine_launch_qwen4_batch_rollback_states, "xengine_launch_qwen4_batch_rollback_states", abi_version=abi_version)

        self.has_batch_rollback_states_delta = hasattr(
            lib, "xengine_launch_qwen4_batch_rollback_states_delta"
        )
        if self.has_batch_rollback_states_delta:
            lib.xengine_launch_qwen4_batch_rollback_states_delta.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_qwen4_batch_rollback_states_delta, "xengine_launch_qwen4_batch_rollback_states_delta", abi_version=abi_version)

        self.has_gdn_delta_rollback = (
            self.has_gdn_delta_recurrence_delta
            and self.has_gdn_delta_recurrence_splitv_delta
            and self.has_batch_rollback_states_delta
        )

        lib.xengine_launch_qwen4_mtp_fuse_streams.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        bind_launch_restype(lib.xengine_launch_qwen4_mtp_fuse_streams, "xengine_launch_qwen4_mtp_fuse_streams", abi_version=abi_version)

        lib.xengine_launch_qwen4_mtp_idx_k_tail_copy.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        bind_launch_restype(lib.xengine_launch_qwen4_mtp_idx_k_tail_copy, "xengine_launch_qwen4_mtp_idx_k_tail_copy", abi_version=abi_version)

        if hasattr(lib, "xengine_launch_qwen4_stage_verify_rollback_mtp"):
            lib.xengine_launch_qwen4_stage_verify_rollback_mtp.argtypes = (
                [ctypes.c_void_p] * 20 + [ctypes.c_int32] * 10 + [ctypes.c_void_p]
            )
            bind_launch_restype(lib.xengine_launch_qwen4_stage_verify_rollback_mtp, "xengine_launch_qwen4_stage_verify_rollback_mtp", abi_version=abi_version)

        if hasattr(lib, "xengine_launch_qwen4_unpack_step_inputs"):
            lib.xengine_launch_qwen4_unpack_step_inputs.argtypes = (
                [ctypes.c_void_p] * 11 + [ctypes.c_int32] * 19 + [ctypes.c_void_p]
            )
            bind_launch_restype(lib.xengine_launch_qwen4_unpack_step_inputs, "xengine_launch_qwen4_unpack_step_inputs", abi_version=abi_version)

        if hasattr(lib, "xengine_launch_qwen4_stage_prefill_mtp"):
            lib.xengine_launch_qwen4_stage_prefill_mtp.argtypes = (
                [ctypes.c_void_p] * 20 + [ctypes.c_int32] * 11 + [ctypes.c_void_p]
            )
            bind_launch_restype(lib.xengine_launch_qwen4_stage_prefill_mtp, "xengine_launch_qwen4_stage_prefill_mtp", abi_version=abi_version)

        if hasattr(lib, "xengine_launch_qwen4_pack_step_outputs"):
            lib.xengine_launch_qwen4_pack_step_outputs.argtypes = (
                [ctypes.c_void_p] * 5 + [ctypes.c_int32] * 4 + [ctypes.c_void_p]
            )
            bind_launch_restype(lib.xengine_launch_qwen4_pack_step_outputs, "xengine_launch_qwen4_pack_step_outputs", abi_version=abi_version)

        if hasattr(lib, "xengine_launch_qwen4_mix_w8a8_moe"):
            lib.xengine_launch_qwen4_mix_w8a8_moe.argtypes = (
                [ctypes.c_void_p] * 31
                + [ctypes.c_int32] * 12
                + [ctypes.c_float, ctypes.c_void_p]
            )
            bind_launch_restype(lib.xengine_launch_qwen4_mix_w8a8_moe, "xengine_launch_qwen4_mix_w8a8_moe", abi_version=abi_version)

        self.has_moe_unpermute_add_shared = hasattr(
            lib, "xengine_launch_qwen4_moe_unpermute_add_shared"
        )
        if self.has_moe_unpermute_add_shared:
            lib.xengine_launch_qwen4_moe_unpermute_add_shared.argtypes = (
                [ctypes.c_void_p] * 6 + [ctypes.c_int32] * 5 + [ctypes.c_void_p]
            )
            bind_launch_restype(lib.xengine_launch_qwen4_moe_unpermute_add_shared, "xengine_launch_qwen4_moe_unpermute_add_shared", abi_version=abi_version)

        self.has_qsa_gather_contig_kv = hasattr(
            lib, "xengine_launch_qwen4_qsa_gather_contig_kv"
        )
        if self.has_qsa_gather_contig_kv:
            lib.xengine_launch_qwen4_qsa_gather_contig_kv.argtypes = (
                [ctypes.c_void_p] * 7 + [ctypes.c_int32] * 5 + [ctypes.c_void_p]
            )
            bind_launch_restype(lib.xengine_launch_qwen4_qsa_gather_contig_kv, "xengine_launch_qwen4_qsa_gather_contig_kv", abi_version=abi_version)

        self.has_mix_w8a8_moe_prefill = hasattr(
            lib, "xengine_launch_qwen4_mix_w8a8_moe_prefill"
        )
        if self.has_mix_w8a8_moe_prefill:
            lib.xengine_launch_qwen4_mix_w8a8_moe_prefill.argtypes = (
                [ctypes.c_void_p] * 23 + [ctypes.c_int32] * 8 + [ctypes.c_void_p]
            )
            bind_launch_restype(lib.xengine_launch_qwen4_mix_w8a8_moe_prefill, "xengine_launch_qwen4_mix_w8a8_moe_prefill", abi_version=abi_version)

        self.has_p2p_ar_hc_combine_rmsnorm = hasattr(
            lib, "xengine_launch_qwen4_p2p_ar_hc_combine_rmsnorm"
        )
        if self.has_p2p_ar_hc_combine_rmsnorm:
            lib.xengine_launch_qwen4_p2p_ar_hc_combine_rmsnorm.argtypes = (
                [ctypes.c_void_p] * 7
                + [ctypes.c_int32] * 4
                + [ctypes.c_float, ctypes.c_void_p]
            )
            bind_launch_restype(lib.xengine_launch_qwen4_p2p_ar_hc_combine_rmsnorm, "xengine_launch_qwen4_p2p_ar_hc_combine_rmsnorm", abi_version=abi_version)

        self.has_p2p_rs_hc_combine_rmsnorm_mc = hasattr(
            lib, "xengine_launch_qwen4_p2p_rs_hc_combine_rmsnorm_mc"
        )
        if self.has_p2p_rs_hc_combine_rmsnorm_mc:
            lib.xengine_launch_qwen4_p2p_rs_hc_combine_rmsnorm_mc.argtypes = (
                [ctypes.c_void_p] * 7
                + [ctypes.c_int32] * 4
                + [ctypes.c_float, ctypes.c_void_p]
            )
            bind_launch_restype(lib.xengine_launch_qwen4_p2p_rs_hc_combine_rmsnorm_mc, "xengine_launch_qwen4_p2p_rs_hc_combine_rmsnorm_mc", abi_version=abi_version)

        has_tq_sym = hasattr(lib, "xengine_has_torch_npu_async_taskq")
        tq_ready = False
        if has_tq_sym:
            lib.xengine_has_torch_npu_async_taskq.argtypes = []
            lib.xengine_has_torch_npu_async_taskq.restype = ctypes.c_int32
            tq_ready = int(lib.xengine_has_torch_npu_async_taskq()) == 1
        self._async_taskq_supported = should_use_ascend_async_taskq(
            has_symbol=has_tq_sym,
            native_ready=tq_ready,
            no_aclnn=is_ascend_no_aclnn_mode(),
        )
        # Opt into async TaskQueue strictly inside eager prefill/draft scopes so captured
        # NPUGraphs and graph-replay launch() tails stay bit-for-bit identical to direct dispatch.
        self._use_async_taskq = False

    def launch_status_abi(self) -> int:
        return self._launch_status_abi

    def registration_status(self) -> int | None:
        return get_registration_status(self._lib)

    @property
    def has_async_taskq(self) -> bool:
        return self._async_taskq_supported

    @contextlib.contextmanager
    def async_taskq_context(self, dsv_ext: Any | None = None) -> Iterator[None]:
        if not self._async_taskq_supported:
            yield
            return
        prev_q4 = self._use_async_taskq
        prev_dsv = bool(getattr(dsv_ext, "_use_async_taskq", False)) if dsv_ext is not None else False
        dsv_ok = bool(getattr(dsv_ext, "_async_taskq_supported", False)) if dsv_ext is not None else False
        self._use_async_taskq = True
        if dsv_ext is not None and dsv_ok:
            dsv_ext._use_async_taskq = True
        try:
            yield
        finally:
            self._use_async_taskq = prev_q4
            if dsv_ext is not None and dsv_ok:
                dsv_ext._use_async_taskq = prev_dsv

    def _stream_ptr(self, device: torch.device) -> int:
        if self._use_async_taskq:
            return 0
        return int(torch.npu.current_stream(device).npu_stream)
