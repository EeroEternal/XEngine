# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Deterministic ratchets and unit tests for Ascend 48-expert Cube W8A8 MoE (#166).

Verifies:
1. `dsv41_mix_w8a8_moe` (P2P MIX kernel) and standalone `dsv41_cube_moe_route_{scan,assign,scatter}`
   kernels support `E_loc <= 64` (required for 8-die 910B4 DeepSeek-V4.1 with 384/8 = 48 local
   experts) with strided core loops, 64-expert workspace/UB layout, and `S_MTE2`/`MTE3_MTE2`
   pipeline synchronization.
2. `torch_bridge.cpp` exports `xengine_mix_w8a8_moe_max_e_loc() -> 64`.
3. `w8a8_route_chunk_limit()` bounds tokens/rank so worst-case 16-token slot usage never
   exceeds `max_slots = 128`, and `backbone_moe_tail.py` enforces it on both P2P and non-P2P
   Cube W8A8 MoE paths.
4. `mix_w8a8_moe` safely splits `e_loc == 48` into two 24-expert passes on legacy ABI `.so`
   libraries (`mix_w8a8_max_e_loc == 32`), runs single-pass on updated `.so` (`== 64`), and
   rejects out-of-range `e_loc` on `mix_w8a8_moe` / `cube_moe_route_plan`.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from xengine_worker.ascend_config import w8a8_route_chunk_limit

REPO_ROOT = Path(__file__).resolve().parents[2]
CSRC_DIR = REPO_ROOT / "worker" / "xengine_worker" / "kernels_ascend" / "csrc"
BACKBONE_MOE_TAIL = (
    REPO_ROOT
    / "worker"
    / "xengine_worker"
    / "models"
    / "_deepseek_v41_ascend"
    / "backbone_moe_tail.py"
)


def test_mix_w8a8_moe_supports_64_local_experts_and_pipeline_sync() -> None:
    mix_src = (CSRC_DIR / "dsv41_mix_kernels.cpp").read_text(encoding="utf-8")
    w8a8_kernel = mix_src.split("void dsv41_mix_w8a8_moe(", 1)[1].split(
        "void dsv41_mix_w4a8_moe(", 1
    )[0]

    assert "constexpr int32_t MAX_E_LOC = 64;" in w8a8_kernel, (
        "[XEngine-AscendMoE-01] dsv41_mix_w8a8_moe missing `MAX_E_LOC = 64` "
        "| 8-die 910B4 DeepSeek-V4.1 has 48 local experts/die and traps with MTE OOB at 32 (#166) "
        "| Fix: size route workspace & UB metadata buffers for `MAX_E_LOC = 64`."
    )
    stage1c = w8a8_kernel.split("// Stage 1c: route_scan", 1)[1].split(
        "// Stage 1d: route_assign", 1
    )[0]
    stage1d = w8a8_kernel.split("// Stage 1d: route_assign", 1)[1].split(
        "// Stage 1e: route_scatter", 1
    )[0]
    stage1e = w8a8_kernel.split("// Stage 1e: route_scatter", 1)[1].split(
        "// Stage 1f:", 1
    )[0]

    assert "for (int32_t le = v_id; le < eff_e_loc; le += v_num)" in stage1c
    assert "AscendC::HardEvent::S_MTE2" in stage1c
    assert "(32 + static_cast<int64_t>(v_id))" not in stage1c

    assert "MixUbAlloc<int32_t>(ub, MAX_E_LOC, off)" in stage1d
    assert "MixUbAlloc<int32_t>(ub, 32, off)" not in stage1d
    assert "wsG[MAX_E_LOC]" in stage1d
    assert "wsG[32]" not in stage1d

    assert "for (int32_t le = v_id; le < eff_e_loc; le += v_num)" in stage1e
    assert "MixUbAlloc<int32_t>(ub, 2 * MAX_E_LOC, off)" in stage1e
    assert "AscendC::HardEvent::MTE3_MTE2" in stage1e
    assert "AscendC::HardEvent::S_MTE2" in stage1e
    assert "32 + v_id" not in stage1e


def test_standalone_cube_moe_route_plan_supports_64_local_experts() -> None:
    ascend_src = (CSRC_DIR / "dsv41_ascend_kernels.cpp").read_text(encoding="utf-8")
    scan = ascend_src.split("void dsv41_cube_moe_route_scan(", 1)[1].split(
        "void dsv41_cube_moe_route_assign(", 1
    )[0]
    assign = ascend_src.split("void dsv41_cube_moe_route_assign(", 1)[1].split(
        "void dsv41_cube_moe_route_scatter(", 1
    )[0]
    scatter = ascend_src.split("void dsv41_cube_moe_route_scatter(", 1)[1].split(
        "// 17. Parallel Gather", 1
    )[0]

    for name, body in (
        ("dsv41_cube_moe_route_scan", scan),
        ("dsv41_cube_moe_route_assign", assign),
        ("dsv41_cube_moe_route_scatter", scatter),
    ):
        assert "constexpr int32_t MAX_E_LOC = 64;" in body, (
            f"[XEngine-AscendMoE-02] {name} missing `MAX_E_LOC = 64` "
            "| standalone Cube MoE route planner must match 64-expert workspace layout (#166) "
            "| Fix: parameterize workspace and UB offsets with `MAX_E_LOC = 64`."
        )

    assert "for (int32_t le = bid; le < eff_e_loc; le += nblocks)" in scan
    assert "AscendC::HardEvent::S_MTE2" in scan
    assert "UbAlloc<int32_t>(ub, 32, off)" not in assign
    assert "wsG[32]" not in assign
    assert "for (int32_t le = bid; le < eff_e_loc; le += nblocks)" in scatter
    assert "AscendC::HardEvent::MTE3_MTE2" in scatter
    assert "AscendC::HardEvent::S_MTE2" in scatter
    assert "32 + bid" not in scatter

    bridge_src = (CSRC_DIR / "torch_bridge.cpp").read_text(encoding="utf-8")
    assert "int32_t xengine_mix_w8a8_moe_max_e_loc() { return 64; }" in bridge_src


@pytest.mark.parametrize(
    ("world", "experts", "capability", "expected"),
    [
        (8, 48, 64, 27),
        (8, 48, 32, 35),
        (16, 24, 64, 17),
        (16, 24, 32, 17),
    ],
)
def test_w8a8_route_chunk_limit_bounds_128_slots(
    world: int, experts: int, capability: int, expected: int
) -> None:
    limit = w8a8_route_chunk_limit(
        world_size=world,
        local_experts=experts,
        max_e_loc=capability,
        top_k=6,
        max_slots=128,
    )
    assert limit == expected
    per_pass = experts if experts <= capability else experts // 2
    assert limit * world * 6 + per_pass * 15 <= 128 * 16
    assert (limit + 1) * world * 6 + per_pass * 15 > 128 * 16


def test_w8a8_route_chunk_limit_rejects_impossible_slot_budget() -> None:
    with pytest.raises(ValueError, match="Insufficient W8A8 route slots"):
        w8a8_route_chunk_limit(
            world_size=8,
            local_experts=48,
            max_e_loc=64,
            top_k=6,
            max_slots=40,
        )


def test_backbone_moe_tail_enforces_w8a8_route_chunk_limit_on_both_paths() -> None:
    src = BACKBONE_MOE_TAIL.read_text(encoding="utf-8")
    assert src.count("w8a8_route_chunk_limit(") >= 2, (
        "[XEngine-AscendMoE-03] backbone_moe_tail.py must apply `w8a8_route_chunk_limit` "
        "on both P2P (`mix_w8a8_moe`) and non-P2P (`cube_moe_route_plan`) Cube W8A8 paths (#166)"
    )


def test_bridge_mix_w8a8_legacy_split_and_bounds_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.util
    import sys
    import types

    class _FakeTensor:
        def __init__(self, ptr: int, shape: tuple[int, ...] = (4, 5120)) -> None:
            self._ptr = ptr
            self.shape = shape
            self.device = "npu:0"
            self.added: list[Any] = []

        def data_ptr(self) -> int:
            return self._ptr

        def __getitem__(self, s: slice) -> _FakeTensor:
            start = 0 if s.start is None else s.start
            return _FakeTensor(self._ptr + start * 1000, self.shape)

        def add_(self, other: Any) -> _FakeTensor:
            self.added.append(other)
            return self

    calls: list[tuple[int, int, int, int]] = []

    def _fake_launch(*args: Any) -> int:
        # args: 25 ptrs, M, H, I, rank, world_size, e_lo, e_loc, top_k, max_slots, limit, stream
        w13_ptr = int(args[3])
        out_ptr = int(args[24])
        e_lo = int(args[30])
        e_loc = int(args[31])
        calls.append((w13_ptr, out_ptr, e_lo, e_loc))
        return 0

    def _fake_route_plan(*_args: Any) -> int:
        return 0

    fake_torch: Any = types.ModuleType("torch")
    fake_torch.empty_like = lambda t: _FakeTensor(999_000, t.shape)
    fake_torch.Tensor = _FakeTensor

    fake_pkg: Any = types.ModuleType("xengine_worker.kernels_ascend.dsv41_ascend_ops")
    fake_pkg.__path__ = []
    fake_mla: Any = types.ModuleType(
        "xengine_worker.kernels_ascend.dsv41_ascend_ops.bridge_mla_mhc"
    )

    class _FakeBase:
        pass

    fake_mla._AscendCOpsBridgeMlaMixin = _FakeBase

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "xengine_worker.kernels_ascend.dsv41_ascend_ops", fake_pkg)
    monkeypatch.setitem(
        sys.modules, "xengine_worker.kernels_ascend.dsv41_ascend_ops.bridge_mla_mhc", fake_mla
    )

    mod_path = (
        REPO_ROOT
        / "worker"
        / "xengine_worker"
        / "kernels_ascend"
        / "dsv41_ascend_ops"
        / "bridge_p2p_moe.py"
    )
    spec = importlib.util.spec_from_file_location("_test_bridge_p2p_moe", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    bridge_cls = mod._AscendCOpsBridge
    bridge = object.__new__(bridge_cls)
    bridge._lib = SimpleNamespace(
        xengine_launch_mix_w8a8_moe=_fake_launch,
        xengine_launch_cube_moe_route_plan=_fake_route_plan,
    )
    bridge._stream_ptr = lambda _dev: 77

    ptrs = [_FakeTensor(i * 100) for i in range(25)]
    out_t = ptrs[24]

    # 1. Legacy .so (max_e_loc=32) splits e_loc=48 into two 24-expert passes and adds them.
    bridge.mix_w8a8_max_e_loc = 32
    calls.clear()
    ret = bridge.mix_w8a8_moe(
        *ptrs,
        hidden_size=5120,
        inter_dim=2304,
        rank=1,
        world_size=8,
        e_lo=48,
        e_loc=48,
        top_k=6,
        max_slots=128,
    )
    assert ret is out_t
    assert len(calls) == 2
    assert calls[0][2:] == (48, 24)
    assert calls[1][2:] == (72, 24)
    assert calls[0][0] != calls[1][0]
    assert len(out_t.added) == 1

    # 2. Updated .so (max_e_loc=64) runs e_loc=48 in a single pass.
    bridge.mix_w8a8_max_e_loc = 64
    calls.clear()
    out_t.added.clear()
    bridge.mix_w8a8_moe(
        *ptrs,
        hidden_size=5120,
        inter_dim=2304,
        rank=1,
        world_size=8,
        e_lo=48,
        e_loc=48,
        top_k=6,
        max_slots=128,
    )
    assert len(calls) == 1
    assert calls[0][2:] == (48, 48)
    assert not out_t.added

    # 3. Out-of-range e_loc rejected cleanly on both mix_w8a8_moe and cube_moe_route_plan.
    with pytest.raises(ValueError, match="mix_w8a8_moe requires e_loc <= 64"):
        bridge.mix_w8a8_moe(
            *ptrs,
            hidden_size=5120,
            inter_dim=2304,
            rank=0,
            world_size=4,
            e_lo=0,
            e_loc=96,
            top_k=6,
            max_slots=128,
        )

    bridge.mix_w8a8_max_e_loc = 32
    with pytest.raises(ValueError, match="cube_moe_route_plan requires e_loc <= 32"):
        bridge.cube_moe_route_plan(
            *ptrs[:8],
            hidden_size=5120,
            e_lo=0,
            e_loc=48,
            top_k=6,
            max_slots=128,
        )
