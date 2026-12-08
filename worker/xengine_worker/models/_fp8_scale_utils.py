# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Pure-Python / tensor-protocol helpers for SAIL FP8 & BF16 checkpoint weight loading.

Kept free of top-level `torch` imports so scale-shape validation, TP shard slicing, and
fail-stop unquantized dtype checks execute directly in lightweight CPU CI (`./worker[test]`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

ALLOWED_UNQUANTIZED_DTYPE_NAMES: frozenset[str] = frozenset(
    {
        "torch.bfloat16",
        "torch.float16",
        "torch.float32",
        "bfloat16",
        "float16",
        "float32",
        "BF16",
        "F16",
        "F32",
    }
)


def validate_unquantized_weight_dtype(dtype: Any, *, name: str = "") -> None:
    """Fail-stop check when a weight has `scale=None` (must be unquantized float, never FP8/int)."""
    dtype_name = str(dtype)
    if dtype_name not in ALLOWED_UNQUANTIZED_DTYPE_NAMES:
        label = name or "<unnamed>"
        raise ValueError(
            f"Weight {label!r} has no scale tensor (`scale=None`), expected "
            f"unquantized BF16/FP16/FP32 dtype but got {dtype_name}"
        )


def validate_fp8_scale_shape(
    w_shape: tuple[int, int],
    s_shape: tuple[int, ...],
    *,
    name: str = "",
    block_size: int = 32,
) -> None:
    """Fail-stop shape check for FP8 weight scales (per-row 2D/1D, scalar, or block-32x32)."""
    out_f, in_f = w_shape
    if s_shape in ((out_f, 1), (out_f,), (), (1,), (1, 1)):
        return
    if (
        out_f % block_size == 0
        and in_f % block_size == 0
        and s_shape == (out_f // block_size, in_f // block_size)
    ):
        return
    label = name or "<unnamed>"
    raise ValueError(
        f"Unsupported FP8 scale shape {s_shape} for weight {label!r} of shape {w_shape}; "
        f"expected ({out_f}, 1), ({out_f},), scalar, or block-{block_size} "
        f"({out_f // block_size}, {in_f // block_size})"
    )


def dequant_fp8_float_tensors(
    w_float: torch.Tensor,
    s_float: torch.Tensor,
    *,
    out_f: int,
    in_f: int,
    output_dtype: Any,
    name: str = "",
    block_size: int = 32,
) -> torch.Tensor:
    """Dequantize float32-promoted FP8 weight & scale tensors to contiguous `output_dtype`."""
    s_shape = tuple(int(d) for d in s_float.shape)
    validate_fp8_scale_shape((out_f, in_f), s_shape, name=name, block_size=block_size)
    if s_shape == (out_f, 1):
        deq = w_float * s_float
    elif s_shape == (out_f,):
        deq = w_float * s_float.unsqueeze(1)
    elif s_shape in ((), (1,), (1, 1)):
        deq = w_float * s_float.reshape(1, 1)
    else:
        deq = (
            w_float.view(out_f // block_size, block_size, in_f // block_size, block_size)
            * s_float.unsqueeze(1).unsqueeze(3)
        ).reshape(out_f, in_f)
    return deq.to(output_dtype).contiguous()


def _ensure_2d_col_vector(arr: Any, rows: int) -> Any:
    if hasattr(arr, "unsqueeze"):
        return arr.unsqueeze(1)
    return arr.reshape(rows, 1)


def slice_fp8_scale_safetensor(
    sl: Any,
    *,
    key: str,
    kind: str,
    lo: int,
    hi: int,
    full_out_features: int,
    full_in_features: int,
    block_size: int = 32,
) -> Any:
    """Slice a TP-sharded FP8 scale safetensors view across per-row, scalar, or block-32 layouts."""
    s_shape = tuple(int(d) for d in sl.get_shape())
    if s_shape == (full_out_features, 1):
        if kind == "scale_row_slice":
            return sl[lo:hi].contiguous()
        if kind == "scale_col_slice":
            return sl[:].contiguous()
    elif s_shape == (full_out_features,):
        if kind == "scale_row_slice":
            return _ensure_2d_col_vector(sl[lo:hi].contiguous(), hi - lo)
        if kind == "scale_col_slice":
            return _ensure_2d_col_vector(sl[:].contiguous(), full_out_features)
    elif s_shape in ((), (1,), (1, 1)):
        return sl[:].contiguous().reshape(1, 1)
    elif (
        full_out_features % block_size == 0
        and full_in_features % block_size == 0
        and lo % block_size == 0
        and hi % block_size == 0
        and s_shape == (full_out_features // block_size, full_in_features // block_size)
    ):
        if kind == "scale_row_slice":
            return sl[lo // block_size : hi // block_size].contiguous()
        if kind == "scale_col_slice":
            return sl[:, lo // block_size : hi // block_size].contiguous()

    raise ValueError(
        f"Unsupported FP8 scale shape {s_shape} for {key!r} (kind={kind!r}, "
        f"slice=[{lo}:{hi}], full_weight_shape=({full_out_features}, {full_in_features}))"
    )
