# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Unit tests for SAIL DeepSeek-V4.1-Flash(-1017) weight scale slicing, fail-stop checks,
and BF16 activation-quantization gating (`worker/xengine_worker/models/deepseek_v41_sail.py`)."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from xengine_worker.models._fp8_scale_utils import (
    dequant_fp8_float_tensors,
    slice_fp8_scale_safetensor,
    validate_fp8_scale_shape,
    validate_unquantized_weight_dtype,
)

SAIL_MODEL_PATH = (
    Path(__file__).resolve().parents[1] / "xengine_worker" / "models" / "deepseek_v41_sail.py"
)
SAIL_DSPARK_PATH = (
    Path(__file__).resolve().parents[1]
    / "xengine_worker"
    / "models"
    / "deepseek_v41_sail_dspark.py"
)


class _FakeTensorView:
    """Minimal NumPy-backed stand-in matching PyTorch/safetensors slice protocol in CPU CI."""

    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(int(d) for d in self._arr.shape)

    def get_shape(self) -> list[int]:
        return [int(d) for d in self._arr.shape]

    def __getitem__(self, idx: Any) -> _FakeTensorView:
        return _FakeTensorView(self._arr[idx])

    def contiguous(self) -> _FakeTensorView:
        return _FakeTensorView(np.ascontiguousarray(self._arr))

    def unsqueeze(self, dim: int) -> _FakeTensorView:
        return _FakeTensorView(np.expand_dims(self._arr, axis=dim))

    def reshape(self, *shape: int) -> _FakeTensorView:
        return _FakeTensorView(self._arr.reshape(*shape))

    @property
    def array(self) -> np.ndarray:
        return self._arr


def test_validate_unquantized_weight_dtype_enforces_fail_stop() -> None:
    for ok_dt in ("torch.bfloat16", "torch.float16", "torch.float32", "bfloat16", "BF16"):
        validate_unquantized_weight_dtype(ok_dt, name="layers.1.engram.wkv.weight")

    for bad_dt in ("torch.float8_e4m3fn", "torch.float8_e8m0fnu", "torch.uint8", "F8_E4M3"):
        with pytest.raises(ValueError, match="no scale tensor"):
            validate_unquantized_weight_dtype(bad_dt, name="mtp.0.main_proj.weight")


def test_validate_fp8_scale_shape_accepts_supported_layouts_and_rejects_mismatches() -> None:
    w_shape = (4096, 1280)
    for valid_s in ((4096, 1), (4096,), (), (1,), (1, 1), (128, 40)):
        validate_fp8_scale_shape(w_shape, valid_s, name="layers.0.attn.wq_b.weight")

    for invalid_s in ((32, 10), (4096, 2), (128, 1), (2048, 1)):
        with pytest.raises(ValueError, match="Unsupported FP8 scale shape"):
            validate_fp8_scale_shape(w_shape, invalid_s, name="layers.0.attn.wq_b.weight")

    with pytest.raises(ValueError, match="Unsupported FP8 scale shape"):
        validate_fp8_scale_shape((100, 64), (3, 2), name="unaligned.weight")


def test_slice_fp8_scale_safetensor_per_row_2d_and_1d_tp8() -> None:
    # `wq_b`: full [32768, 1280], TP=8 rank 3 slices rows [12288:16384]
    raw_2d = np.arange(32768, dtype=np.float32).reshape(32768, 1)
    out_2d = slice_fp8_scale_safetensor(
        _FakeTensorView(raw_2d),
        key="layers.0.attn.wq_b.scale",
        kind="scale_row_slice",
        lo=3 * 4096,
        hi=4 * 4096,
        full_out_features=32768,
        full_in_features=1280,
    )
    assert out_2d.shape == (4096, 1)
    np.testing.assert_array_equal(out_2d.array, raw_2d[3 * 4096 : 4 * 4096])

    # 1D `(full_out_f,)` scale is normalized to `(local_out_f, 1)`
    raw_1d = np.arange(32768, dtype=np.float32)
    out_1d = slice_fp8_scale_safetensor(
        _FakeTensorView(raw_1d),
        key="layers.0.attn.wq_b.scale",
        kind="scale_row_slice",
        lo=3 * 4096,
        hi=4 * 4096,
        full_out_features=32768,
        full_in_features=1280,
    )
    assert out_1d.shape == (4096, 1)
    np.testing.assert_array_equal(out_1d.array[:, 0], raw_1d[3 * 4096 : 4 * 4096])

    # `wo_b`: full [5120, 8192], TP=8 col-parallel keeps full per-row [5120, 1] scale
    raw_col_1d = np.linspace(0.1, 1.0, 5120, dtype=np.float32)
    out_col = slice_fp8_scale_safetensor(
        _FakeTensorView(raw_col_1d),
        key="layers.0.attn.wo_b.scale",
        kind="scale_col_slice",
        lo=5 * 1024,
        hi=6 * 1024,
        full_out_features=5120,
        full_in_features=8192,
    )
    assert out_col.shape == (5120, 1)
    np.testing.assert_array_equal(out_col.array[:, 0], raw_col_1d)


def test_slice_fp8_scale_safetensor_block32_and_in_features_32_disambiguation() -> None:
    # Standard block-32 `shared_experts.w2.scale`: full weight [5120, 2304] -> scale [160, 72]
    blk = np.arange(160 * 72, dtype=np.uint8).reshape(160, 72)
    out_w2 = slice_fp8_scale_safetensor(
        _FakeTensorView(blk),
        key="layers.0.ffn.shared_experts.w2.scale",
        kind="scale_col_slice",
        lo=2 * 288,
        hi=3 * 288,
        full_out_features=5120,
        full_in_features=2304,
    )
    assert out_w2.shape == (160, 9)
    np.testing.assert_array_equal(out_w2.array, blk[:, 18:27])

    # Critical corner case: `full_in_features == 32` -> block-32 scale has shape `(out_f // 32, 1)`
    # (`(8, 1)` for `full_out_features=256`), which MUST NOT be misclassified as per-row `(256, 1)`.
    blk_in32 = np.arange(8, dtype=np.float32).reshape(8, 1)
    out_in32 = slice_fp8_scale_safetensor(
        _FakeTensorView(blk_in32),
        key="synthetic.narrow.scale",
        kind="scale_row_slice",
        lo=64,
        hi=128,
        full_out_features=256,
        full_in_features=32,
    )
    assert out_in32.shape == (2, 1)
    np.testing.assert_array_equal(out_in32.array, blk_in32[2:4])

    # Scalar scale `(1,)` normalizes to `(1, 1)`
    sc = slice_fp8_scale_safetensor(
        _FakeTensorView(np.array([0.25], dtype=np.float32)),
        key="synthetic.scalar.scale",
        kind="scale_row_slice",
        lo=0,
        hi=64,
        full_out_features=256,
        full_in_features=64,
    )
    assert sc.shape == (1, 1)
    assert float(sc.array[0, 0]) == pytest.approx(0.25)

    # Corrupt block-128 scale must fail fast
    with pytest.raises(ValueError, match="Unsupported FP8 scale shape"):
        slice_fp8_scale_safetensor(
            _FakeTensorView(np.zeros((256, 10), dtype=np.float32)),
            key="layers.0.attn.wq_b.scale",
            kind="scale_row_slice",
            lo=0,
            hi=4096,
            full_out_features=32768,
            full_in_features=1280,
        )


def test_sail_runner_source_gates_bf16_act_quant_and_optional_scales() -> None:
    sources = [
        (SAIL_MODEL_PATH, SAIL_MODEL_PATH.read_text(encoding="utf-8")),
        (SAIL_DSPARK_PATH, SAIL_DSPARK_PATH.read_text(encoding="utf-8")),
    ]
    combined_src = "\n".join(src for _, src in sources)

    # 1. Both `_run_engram` and `_forward_layers` must gate `inplace_act_quant_ue8m0`
    # when `engram.wkv` or `mtp.0.main_proj` is unquantized BF16 (`*_is_fp8 == False`).
    guarded_conds: list[str] = []
    for path, src in sources:
        tree = ast.parse(src, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.If):
                body_src = "\n".join(ast.unparse(stmt) for stmt in node.body)
                if "inplace_act_quant_ue8m0" in body_src:
                    guarded_conds.append(ast.unparse(node.test))
    assert "eng.wkv_is_fp8" in guarded_conds
    assert "self.dspark_main_proj_is_fp8" in guarded_conds

    # 2. Optional `.scale` loader covers both backbone `engram.wkv.scale` and DSpark `mtp.0.main_proj.scale`
    assert '_add_optional_task(f"{prefix}.engram.wkv.scale", ("full",))' in combined_src
    assert '_add_optional_task("mtp.0.main_proj.scale", ("full",))' in combined_src


def test_dequant_fp8_float_tensors_and_runner_method_when_torch_available() -> None:
    try:
        import torch
    except ImportError:
        return

    out_f, in_f = 64, 64
    w_f32 = torch.linspace(-2.0, 2.0, out_f * in_f, dtype=torch.float32).reshape(out_f, in_f)

    # Per-row 2D & 1D parity
    s_row = torch.linspace(0.5, 1.5, out_f, dtype=torch.float32).reshape(out_f, 1)
    deq_2d = dequant_fp8_float_tensors(
        w_f32, s_row, out_f=out_f, in_f=in_f, output_dtype=torch.bfloat16
    )
    deq_1d = dequant_fp8_float_tensors(
        w_f32, s_row.squeeze(1), out_f=out_f, in_f=in_f, output_dtype=torch.bfloat16
    )
    expected_row = (w_f32 * s_row).to(torch.bfloat16)
    assert torch.equal(deq_2d, expected_row)
    assert torch.equal(deq_1d, expected_row)

    # Block-32x32 parity
    s_blk = torch.tensor([[0.5, 2.0], [0.25, 4.0]], dtype=torch.float32)
    deq_blk = dequant_fp8_float_tensors(
        w_f32, s_blk, out_f=out_f, in_f=in_f, output_dtype=torch.bfloat16
    )
    expected_blk = (
        w_f32.view(2, 32, 2, 32) * s_blk.unsqueeze(1).unsqueeze(3)
    ).reshape(out_f, in_f).to(torch.bfloat16)
    assert torch.equal(deq_blk, expected_blk)
