# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""DeepSeek-V4.1-Flash compute kernels for Huawei Ascend 910C (`torch_npu` + Ascend C).

Applies verified Ascend 910C optimization patterns:
- Custom Ascend C (`__aicore__`) operators built via `ascendc.cmake` + `TORCH_LIBRARY`
  (`dsv41_sparse_mla_fwd`, `dsv41_sparse_mla_splitk`, `dsv41_mhc_post_add`).
- Zero AiCPU fallbacks: avoids `bool.scatter_`, `int64` `argsort`, and `Pow` on BF16.
- Strict FP32 accumulation for Sinkhorn, RMSNorm, softmax, and router scoring; BF16 I/O.
- Optional `FRACTAL_NZ` (`format=29`) weight layout via `torch_npu.npu_format_cast`.
- Zero `.item()`, `.cpu()`, `.tolist()`, or device synchronization on hot paths.
"""

from __future__ import annotations

from contextlib import suppress
import ctypes
import hashlib
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
from typing import Any

import numpy as np
import torch


from xengine_worker.kernels_ascend.dsv41_ascend_ops.ext_and_gemm import (
    _get_e4m3_lut,
    _get_int8_lut,
    _get_ue8m0_lut,
    get_ascend_ops_extension,
)

_ENGRAM_PROD_LUT_CACHE: dict[bool, np.ndarray] = {}
_CPU_ENGRAM_C_LIB: ctypes.CDLL | None = None
_CPU_ENGRAM_C_FN: Any | None = None
_CPU_ENGRAM_C_TRIED: bool = False

_CPU_ENGRAM_C_SRC = r"""
#include <stdint.h>
#include <string.h>

void xengine_cpu_engram_lookup_dequant(
    int64_t rows,
    int64_t out_rows,
    const int32_t *token_ids,
    const int32_t *prev_window,
    const int64_t *row_seq_ids,
    const int64_t *row_rel_pos,
    const int64_t *token_map,
    int64_t max_tok_id,
    const int64_t *mult,
    const int64_t *primes,
    const int64_t *offsets,
    const uint8_t *weight_u8,
    const uint8_t *scale_u8,
    int64_t local_vocab,
    const uint16_t *prod_lut,
    int64_t vocab_start,
    int64_t vocab_end,
    int64_t pad_id,
    const int64_t *pad_map,
    uint16_t *out_u16
) {
    if (out_rows > 0) {
        memset(out_u16, 0, (size_t)out_rows * 6144u * sizeof(uint16_t));
    }
    if (rows <= 0 || out_rows <= 0 || local_vocab <= 0) {
        return;
    }
    for (int64_t r = 0; r < rows; ++r) {
        int64_t dst_r = pad_map ? pad_map[r] : r;
        if (dst_r < 0 || dst_r >= out_rows) {
            continue;
        }
        int64_t seq = row_seq_ids[r];
        int64_t rel = row_rel_pos[r];
        int64_t comp[4];
        int blocked = 0;
        for (int shift = 0; shift < 4; ++shift) {
            int64_t rel_s = rel - shift;
            int64_t raw_tok;
            if (rel_s >= 0) {
                int64_t idx = r - shift;
                raw_tok = (int64_t)token_ids[idx > 0 ? idx : 0];
            } else {
                int64_t widx = 3 + rel_s;
                raw_tok = (widx >= 0)
                    ? (int64_t)prev_window[seq * 3 + (widx > 2 ? 2 : widx)]
                    : -1;
            }
            int64_t src = (raw_tok >= 0 && raw_tok <= max_tok_id) ? token_map[raw_tok] : -1;
            if (src < 0) {
                blocked = 1;
            }
            comp[shift] = blocked ? pad_id : src;
        }
        int64_t rolling = (int64_t)((uint64_t)comp[0] * (uint64_t)mult[0]);
        for (int ng = 1; ng < 4; ++ng) {
            int64_t prod = (int64_t)((uint64_t)comp[ng] * (uint64_t)mult[ng]);
            rolling ^= prod;
            int64_t r_pos = rolling & 0x7FFFFFFFFFFFFFFFLL;
            int col_lo = (ng - 1) * 8;
            for (int h = 0; h < 8; ++h) {
                int col = col_lo + h;
                int64_t hv = (r_pos % primes[col]) + offsets[col];
                if (hv >= vocab_start && hv < vocab_end) {
                    int64_t loc = hv - vocab_start;
                    if (loc >= local_vocab) {
                        continue;
                    }
                    const uint8_t *wptr = weight_u8 + (size_t)loc * 256u;
                    const uint8_t *sptr = scale_u8 + (size_t)loc * 8u;
                    uint16_t *optr = out_u16 + ((size_t)dst_r * 24u + (size_t)col) * 256u;
                    for (int g = 0; g < 8; ++g) {
                        const uint16_t *lut_row = prod_lut + ((size_t)sptr[g] << 8);
                        const uint8_t *wg = wptr + (size_t)g * 32u;
                        uint16_t *og = optr + (size_t)g * 32u;
                        for (int j = 0; j < 32; ++j) {
                            og[j] = lut_row[wg[j]];
                        }
                    }
                }
            }
        }
    }
}
"""


def _get_engram_prod_lut_u16(code_is_int8: bool) -> np.ndarray:
    """Return cached `[256, 256]` uint16 BF16 product LUT for `(scale_u8, code_u8)`."""
    key = bool(code_is_int8)
    lut = _ENGRAM_PROD_LUT_CACHE.get(key)
    if lut is None:
        cpu = torch.device("cpu")
        code_bf16 = (_get_int8_lut(cpu) if key else _get_e4m3_lut(cpu)).to(torch.bfloat16)
        ue8m0_bf16 = _get_ue8m0_lut(cpu).to(torch.bfloat16)
        lut = (ue8m0_bf16[:, None] * code_bf16[None, :]).view(torch.uint16).numpy().copy()
        _ENGRAM_PROD_LUT_CACHE[key] = lut
    return lut


def _get_cpu_engram_c_fn() -> Any | None:
    """Compile once and cache the host C Engram lookup+dequant kernel (multi-rank atomic)."""
    global _CPU_ENGRAM_C_LIB, _CPU_ENGRAM_C_FN, _CPU_ENGRAM_C_TRIED
    if _CPU_ENGRAM_C_FN is not None:
        return _CPU_ENGRAM_C_FN
    if _CPU_ENGRAM_C_TRIED:
        return None
    _CPU_ENGRAM_C_TRIED = True
    cc = shutil.which("gcc") or shutil.which("cc")
    if not cc:
        return None
    digest = hashlib.sha256(_CPU_ENGRAM_C_SRC.encode("utf-8")).hexdigest()[:12]
    arch = platform.machine() or "unknown"
    so_name = f"libxengine_cpu_engram_{arch}_{digest}.so"
    cache_candidates = [
        Path.home() / ".cache" / "xengine",
        Path(tempfile.gettempdir()) / f"xengine_cpu_engram_{os.getuid()}",
    ]
    so_path: Path | None = None
    for cdir in cache_candidates:
        try:
            cdir.mkdir(parents=True, exist_ok=True)
            so_path = cdir / so_name
            break
        except OSError:
            continue
    if so_path is None:
        return None
    if not so_path.is_file():
        pid = os.getpid()
        tmp_c = so_path.with_suffix(f".{pid}.c")
        tmp_so = so_path.with_suffix(f".{pid}.so")
        try:
            tmp_c.write_text(_CPU_ENGRAM_C_SRC, encoding="utf-8")
            res = subprocess.run(
                [cc, "-O3", "-shared", "-fPIC", str(tmp_c), "-o", str(tmp_so)],
                capture_output=True,
                check=False,
            )
            if res.returncode == 0 and tmp_so.is_file():
                os.replace(tmp_so, so_path)
        finally:
            with suppress(OSError):
                tmp_c.unlink()
            with suppress(OSError):
                tmp_so.unlink()
    if not so_path.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(so_path))
        fn = lib.xengine_cpu_engram_lookup_dequant
        fn.argtypes = [
            ctypes.c_int64,  # rows
            ctypes.c_int64,  # out_rows
            ctypes.c_void_p,  # token_ids (i32)
            ctypes.c_void_p,  # prev_window (i32)
            ctypes.c_void_p,  # row_seq_ids (i64)
            ctypes.c_void_p,  # row_rel_pos (i64)
            ctypes.c_void_p,  # token_map (i64)
            ctypes.c_int64,  # max_tok_id
            ctypes.c_void_p,  # mult (i64)
            ctypes.c_void_p,  # primes (i64)
            ctypes.c_void_p,  # offsets (i64)
            ctypes.c_void_p,  # weight_u8
            ctypes.c_void_p,  # scale_u8
            ctypes.c_int64,  # local_vocab
            ctypes.c_void_p,  # prod_lut (u16[256][256])
            ctypes.c_int64,  # vocab_start
            ctypes.c_int64,  # vocab_end
            ctypes.c_int64,  # pad_id
            ctypes.c_void_p,  # pad_map (i64 or NULL)
            ctypes.c_void_p,  # out_u16
        ]
        fn.restype = None
        _CPU_ENGRAM_C_LIB = lib
        _CPU_ENGRAM_C_FN = fn
        return fn
    except OSError:
        return None


def warmup_cpu_engram_fast_path(*, code_is_int8: bool = True) -> bool:
    """Pre-compile C CPU Engram helper and build product LUT during model init."""
    _get_engram_prod_lut_u16(code_is_int8)
    return _get_cpu_engram_c_fn() is not None


def _engram_lookup_dequant_cpu_fast(
    token_ids: torch.Tensor,
    prev_window: torch.Tensor,
    row_seq_ids: torch.Tensor,
    row_rel_pos: torch.Tensor,
    token_map: torch.Tensor,
    multipliers: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
    weight_fp8: torch.Tensor,
    scale_u8: torch.Tensor,
    *,
    vocab_start_idx: int,
    vocab_end_idx: int,
    pad_compressed_id: int,
    out: torch.Tensor,
    code_is_int8: bool = False,
    pad_map: torch.Tensor | None = None,
) -> torch.Tensor:
    """Shard-pruned CPU Engram lookup+dequant (C kernel with NumPy fallback)."""
    rows = int(token_ids.shape[0])
    out_rows = int(out.shape[0])
    tok_i32 = (
        token_ids
        if token_ids.dtype == torch.int32 and token_ids.is_contiguous()
        else token_ids.to(torch.int32).contiguous()
    )
    prev_i32 = (
        prev_window
        if prev_window.dtype == torch.int32 and prev_window.is_contiguous()
        else prev_window.to(torch.int32).contiguous()
    )
    seq_i64 = (
        row_seq_ids
        if row_seq_ids.dtype == torch.int64 and row_seq_ids.is_contiguous()
        else row_seq_ids.to(torch.int64).contiguous()
    )
    rel_i64 = (
        row_rel_pos
        if row_rel_pos.dtype == torch.int64 and row_rel_pos.is_contiguous()
        else row_rel_pos.to(torch.int64).contiguous()
    )
    tmap_i64 = (
        token_map
        if token_map.dtype == torch.int64 and token_map.is_contiguous()
        else token_map.to(torch.int64).contiguous()
    )
    mult_i64 = (
        multipliers
        if multipliers.dtype == torch.int64 and multipliers.is_contiguous()
        else multipliers.to(torch.int64).contiguous()
    )
    primes_i64 = (
        primes
        if primes.dtype == torch.int64 and primes.is_contiguous()
        else primes.to(torch.int64).contiguous()
    )
    offs_i64 = (
        offsets
        if offsets.dtype == torch.int64 and offsets.is_contiguous()
        else offsets.to(torch.int64).contiguous()
    )
    pad_i64 = (
        None
        if pad_map is None
        else (
            pad_map
            if pad_map.dtype == torch.int64 and pad_map.is_contiguous()
            else pad_map.to(torch.int64).contiguous()
        )
    )
    prod_lut = _get_engram_prod_lut_u16(code_is_int8)
    c_fn = _get_cpu_engram_c_fn()
    if c_fn is not None:
        c_fn(
            rows,
            out_rows,
            tok_i32.data_ptr(),
            prev_i32.data_ptr(),
            seq_i64.data_ptr(),
            rel_i64.data_ptr(),
            tmap_i64.data_ptr(),
            int(tmap_i64.shape[0]) - 1,
            mult_i64.data_ptr(),
            primes_i64.data_ptr(),
            offs_i64.data_ptr(),
            weight_fp8.data_ptr(),
            scale_u8.data_ptr(),
            int(weight_fp8.shape[0]),
            prod_lut.ctypes.data,
            int(vocab_start_idx),
            int(vocab_end_idx),
            int(pad_compressed_id),
            0 if pad_i64 is None else pad_i64.data_ptr(),
            out.data_ptr(),
        )
        return out

    out_u16 = out.view(torch.uint16).numpy().reshape(out_rows, 24, 8, 32)
    out_u16.fill(0)
    if rows <= 0 or out_rows <= 0 or weight_fp8.shape[0] <= 0:
        return out
    tok_np = tok_i32.numpy()
    lb_np = prev_i32.numpy()
    sids_np = seq_i64.numpy()
    rpos_np = rel_i64.numpy()
    tmap_np = tmap_i64.numpy()
    mult_np = mult_i64.numpy()
    primes_np = primes_i64.numpy()
    offs_np = offs_i64.numpy()
    max_tok = int(tmap_np.shape[0]) - 1
    row_idx = np.arange(rows, dtype=np.int64)
    blocked = np.zeros(rows, dtype=np.bool_)
    comp: list[np.ndarray] = []
    for shift in range(4):
        rel_s = rpos_np - shift
        in_step = rel_s >= 0
        step_src = tok_np[np.maximum(row_idx - shift, 0)].astype(np.int64)
        win_idx = np.clip(3 + rel_s, 0, 2)
        win_valid = (3 + rel_s) >= 0
        win_src = lb_np[sids_np, win_idx].astype(np.int64)
        raw_tok = np.where(in_step, step_src, np.where(win_valid, win_src, -1))
        valid = (raw_tok >= 0) & (raw_tok <= max_tok)
        safe = np.clip(raw_tok, 0, max_tok)
        src = np.where(valid, tmap_np[safe], -1)
        blocked |= src < 0
        comp.append(np.where(blocked, int(pad_compressed_id), src))
    rolling = (comp[0].astype(np.uint64) * np.uint64(int(mult_np[0]))).astype(np.int64)
    hashes = np.empty((rows, 24), dtype=np.int64)
    for ng in range(1, 4):
        prod = (comp[ng].astype(np.uint64) * np.uint64(int(mult_np[ng]))).astype(np.int64)
        rolling = np.bitwise_xor(rolling, prod)
        r_pos = rolling & 0x7FFFFFFFFFFFFFFF
        lo = (ng - 1) * 8
        hashes[:, lo : lo + 8] = (r_pos[:, None] % primes_np[None, lo : lo + 8]) + offs_np[
            None, lo : lo + 8
        ]
    local_vocab = int(weight_fp8.shape[0])
    eff_end = min(int(vocab_end_idx), int(vocab_start_idx) + local_vocab)
    hit_r, hit_h = np.nonzero((hashes >= int(vocab_start_idx)) & (hashes < eff_end))
    if hit_r.size:
        loc = hashes[hit_r, hit_h] - int(vocab_start_idx)
        w_h = weight_fp8.numpy()[loc].reshape(-1, 8, 32)
        s_h = scale_u8.numpy()[loc]
        dst_r = pad_i64.numpy()[hit_r] if pad_i64 is not None else hit_r
        out_u16[dst_r, hit_h] = prod_lut[s_h[:, :, None], w_h]
    return out


def engram_lookup_dequant_npu(
    token_ids: torch.Tensor,
    prev_window: torch.Tensor,
    row_seq_ids: torch.Tensor,
    row_rel_pos: torch.Tensor,
    token_map: torch.Tensor,
    multipliers: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
    weight_fp8: torch.Tensor,
    scale_u8: torch.Tensor,
    *,
    vocab_start_idx: int,
    vocab_end_idx: int,
    pad_compressed_id: int,
    out: torch.Tensor,
    code_is_int8: bool = False,
    pad_map: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact stateless Engram V2 4-gram lookup + E4M3FN/int8_sym + UE8M0 dequant -> `[out_rows, 6144]`.

    Uses fused Ascend C `dsv41_engram_lookup_dequant` on NPU (short-circuiting out-of-shard
    misses with zero HBM reads), shard-pruned C/NumPy host kernel on CPU, and a vectorized
    PyTorch fallback for non-standard layouts.
    """
    rows = token_ids.shape[0]
    device = token_ids.device
    if (
        device.type == "cpu"
        and out.device.type == "cpu"
        and out.dtype == torch.bfloat16
        and out.ndim == 2
        and out.shape[1] == 6144
        and out.is_contiguous()
        and (pad_map is not None or out.shape[0] >= rows)
        and weight_fp8.device.type == "cpu"
        and scale_u8.device.type == "cpu"
        and weight_fp8.dtype == torch.uint8
        and scale_u8.dtype == torch.uint8
        and weight_fp8.ndim == 2
        and weight_fp8.shape[1] == 256
        and scale_u8.ndim == 2
        and scale_u8.shape[1] == 8
        and weight_fp8.is_contiguous()
        and scale_u8.is_contiguous()
    ):
        return _engram_lookup_dequant_cpu_fast(
            token_ids,
            prev_window,
            row_seq_ids,
            row_rel_pos,
            token_map,
            multipliers,
            primes,
            offsets,
            weight_fp8,
            scale_u8,
            vocab_start_idx=vocab_start_idx,
            vocab_end_idx=vocab_end_idx,
            pad_compressed_id=pad_compressed_id,
            out=out,
            code_is_int8=code_is_int8,
            pad_map=pad_map,
        )
    if (
        device.type == "npu"
        and pad_map is None
        and out.dtype == torch.bfloat16
        and out.shape == (rows, 6144)
        and out.is_contiguous()
        and weight_fp8.dtype == torch.uint8
        and scale_u8.dtype == torch.uint8
        and weight_fp8.ndim == 2
        and weight_fp8.shape[1] == 256
        and scale_u8.ndim == 2
        and scale_u8.shape[1] == 8
        and weight_fp8.is_contiguous()
        and scale_u8.is_contiguous()
    ):
        ext = get_ascend_ops_extension()
        if ext is not None and ext.has_engram_lookup_dequant():
            tok_i32 = (
                token_ids
                if token_ids.dtype == torch.int32 and token_ids.is_contiguous()
                else token_ids.to(torch.int32).contiguous()
            )
            prev_i32 = (
                prev_window
                if prev_window.dtype == torch.int32 and prev_window.is_contiguous()
                else prev_window.to(torch.int32).contiguous()
            )
            seq_i64 = (
                row_seq_ids
                if row_seq_ids.dtype == torch.int64 and row_seq_ids.is_contiguous()
                else row_seq_ids.to(torch.int64).contiguous()
            )
            rel_i64 = (
                row_rel_pos
                if row_rel_pos.dtype == torch.int64 and row_rel_pos.is_contiguous()
                else row_rel_pos.to(torch.int64).contiguous()
            )
            tmap_i64 = (
                token_map
                if token_map.dtype == torch.int64 and token_map.is_contiguous()
                else token_map.to(torch.int64).contiguous()
            )
            mult_i64 = (
                multipliers
                if multipliers.dtype == torch.int64 and multipliers.is_contiguous()
                else multipliers.to(torch.int64).contiguous()
            )
            primes_i64 = (
                primes
                if primes.dtype == torch.int64 and primes.is_contiguous()
                else primes.to(torch.int64).contiguous()
            )
            offs_i64 = (
                offsets
                if offsets.dtype == torch.int64 and offsets.is_contiguous()
                else offsets.to(torch.int64).contiguous()
            )
            code_lut = _get_int8_lut(device) if code_is_int8 else _get_e4m3_lut(device)
            scale_lut = _get_ue8m0_lut(device)
            return ext.engram_lookup_dequant(
                tok_i32,
                prev_i32,
                seq_i64,
                rel_i64,
                tmap_i64,
                mult_i64,
                primes_i64,
                offs_i64,
                weight_fp8,
                scale_u8,
                code_lut,
                scale_lut,
                out,
                vocab_start_idx=vocab_start_idx,
                vocab_end_idx=vocab_end_idx,
                pad_compressed_id=pad_compressed_id,
            )
    row_idx = torch.arange(rows, dtype=torch.int64, device=device)

    # Gather 4-gram [shift=0, 1, 2, 3] from token_ids and prev_window[seq_idx, 0..2]
    comp_toks: list[torch.Tensor] = []
    blocked = torch.zeros(rows, dtype=torch.bool, device=device)
    pad_t = torch.full((rows,), int(pad_compressed_id), dtype=torch.int64, device=device)
    max_tok_id = int(token_map.shape[0]) - 1

    for shift in range(4):
        rel_s = row_rel_pos - shift
        in_step = rel_s >= 0
        step_src = token_ids[(row_idx - shift).clamp(min=0)].to(torch.int64)
        win_idx = (3 + rel_s).clamp(0, 2)
        win_valid = (3 + rel_s) >= 0
        win_src = prev_window[row_seq_ids, win_idx].to(torch.int64)
        raw_tok = torch.where(
            in_step,
            step_src,
            torch.where(win_valid, win_src, torch.full_like(step_src, -1)),
        )
        valid_tok = (raw_tok >= 0) & (raw_tok <= max_tok_id)
        safe_tok = raw_tok.clamp(0, max_tok_id)
        mapped = token_map.index_select(0, safe_tok)
        src = torch.where(valid_tok, mapped, torch.full_like(mapped, -1))
        blocked = blocked | (src < 0)
        comp_toks.append(torch.where(blocked, pad_t, src))

    # Rolling XOR 4-gram hash across 3 n-gram sizes x 8 heads = 24 columns
    rolling = comp_toks[0] * multipliers[0]
    hash_cols: list[torch.Tensor] = []
    for ng in range(1, 4):
        prod = comp_toks[ng] * multipliers[ng]
        rolling = torch.bitwise_xor(rolling, prod)
        r_pos = rolling & 0x7FFFFFFFFFFFFFFF
        col_lo = (ng - 1) * 8
        p_sl = primes[col_lo : col_lo + 8].unsqueeze(0)
        o_sl = offsets[col_lo : col_lo + 8].unsqueeze(0)
        hash_cols.append(torch.remainder(r_pos.unsqueeze(1), p_sl) + o_sl)
    hashes = torch.cat(hash_cols, dim=1)  # [rows, 24] int64

    in_range = (hashes >= vocab_start_idx) & (hashes < vocab_end_idx)
    local_vocab = max(1, int(weight_fp8.shape[0]))
    local_r = (hashes - vocab_start_idx).clamp(0, local_vocab - 1).reshape(-1)

    w_u8 = weight_fp8.index_select(0, local_r)  # [rows * 24, 256]
    s_u8 = scale_u8.index_select(0, local_r)  # [rows * 24, 8]
    code_bf16 = (
        _get_int8_lut(device).to(torch.bfloat16)
        if code_is_int8
        else _get_e4m3_lut(device).to(torch.bfloat16)
    )
    ue8m0_bf16 = _get_ue8m0_lut(device).to(torch.bfloat16)
    w_b = code_bf16.index_select(0, w_u8.reshape(-1).to(torch.int64)).view(rows, 24, 8, 32)
    s_b = ue8m0_bf16.index_select(0, s_u8.reshape(-1).to(torch.int64)).view(rows, 24, 8, 1)
    mask_b = in_range.to(torch.bfloat16).view(rows, 24, 1, 1)
    values = (w_b * s_b * mask_b).reshape(rows, 6144)
    if pad_map is None:
        out[:rows].copy_(values)
        out[rows:].zero_()
    else:
        out.zero_()
        out.index_copy_(0, pad_map.to(device=out.device, dtype=torch.long), values.to(out))
    return out


def engram_gated_residual_npu(
    h_stream: torch.Tensor,
    kv_proj: torch.Tensor,
    qk_prod_f32: torch.Tensor,
    *,
    norm_eps: float = 1.0e-20,
    rotation_block_f32: torch.Tensor | None = None,
) -> torch.Tensor:
    """In-place Engram V2 gated residual update on 4-stream `h_stream` (`[rows, 4, H]`)."""
    rows, _hc, hidden = h_stream.shape
    if (
        h_stream.device.type == "npu"
        and h_stream.dtype == torch.bfloat16
        and kv_proj.dtype == torch.bfloat16
        and qk_prod_f32.dtype == torch.float32
        and h_stream.ndim == 3
        and h_stream.shape[1] == 4
        and hidden <= 5120
        and hidden % 64 == 0
        and kv_proj.shape == (rows, 5 * hidden)
        and qk_prod_f32.shape == (4, hidden)
        and h_stream.is_contiguous()
        and rotation_block_f32 is None
    ):
        ext = get_ascend_ops_extension()
        if ext is not None and ext.has_engram_gated_residual():
            kv_c = kv_proj if kv_proj.is_contiguous() else kv_proj.contiguous()
            qk_c = qk_prod_f32 if qk_prod_f32.is_contiguous() else qk_prod_f32.contiguous()
            return ext.engram_gated_residual(
                h_stream,
                None,
                kv_c,
                qk_c,
                norm_eps=norm_eps,
            )
    key_f32 = kv_proj[:, : 4 * hidden].float().view(rows, 4, hidden)
    val_f32 = kv_proj[:, 4 * hidden :].float().unsqueeze(1)
    h_f32 = h_stream.float()
    orig_f32 = h_f32
    if rotation_block_f32 is not None:
        bsz = int(rotation_block_f32.shape[0])
        orig_f32 = torch.mm(h_f32.reshape(-1, bsz), rotation_block_f32.t()).view_as(h_f32)
    rstd = torch.rsqrt(orig_f32.square().mean(-1) + norm_eps) * torch.rsqrt(
        key_f32.square().mean(-1) + norm_eps
    )
    dot = (orig_f32 * qk_prod_f32.unsqueeze(0) * key_f32).sum(-1) * rstd * (float(hidden) ** -0.5)
    sign = torch.where(dot >= 0.0, torch.ones_like(dot), -torch.ones_like(dot))
    gate = torch.sigmoid(sign * dot.abs().clamp_min(1.0e-6).sqrt())
    h_stream.copy_((h_f32 + gate.unsqueeze(-1) * val_f32).to(h_stream.dtype))
    return h_stream
