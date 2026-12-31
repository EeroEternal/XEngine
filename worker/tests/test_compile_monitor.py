# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xengine_worker.compile_monitor import CompileMonitor


class _FakeTritonCompileKernel:
    def __init__(self) -> None:
        self.calls = 0

    def _do_compile(self, key: str) -> str:
        self.calls += 1
        return f"compiled:{key}"


class _FakeTritonCacheKernel:
    def __init__(self) -> None:
        self.device_caches = {0: ({"warm": object()}, None)}


def test_compile_monitor_tracks_triton_cute_compile_direct_jit_and_scalar_bloat() -> None:
    triton_spy_k = _FakeTritonCompileKernel()
    triton_cache_k = _FakeTritonCacheKernel()

    compile_invocations: list[tuple[str, int]] = []

    def _fake_cute_compile(fn, batch_size: int, *, tile_m: int = 128):
        compile_invocations.append((fn.__name__, batch_size))
        return lambda: (batch_size, tile_m)

    def _sample_kernel():
        return None

    fake_cute = SimpleNamespace(compile=_fake_cute_compile)

    class _FakeCuteOwner:
        def direct_gemm(self, m: int, n: int) -> int:
            return m * n

    owner = _FakeCuteOwner()
    orig_compile = fake_cute.compile
    orig_direct = owner.direct_gemm

    with CompileMonitor(
        triton_kernels=[("triton_spy", triton_spy_k), ("triton_cache", triton_cache_k)],
        cute_module=fake_cute,
        cute_jit_targets=[("direct_gemm", owner, "direct_gemm")],
        max_scalar_specializations=2,
    ) as mon:
        snap0 = mon.snapshot()
        assert snap0.watched_triton_kernels == 2
        assert snap0.watched_cute_kernels == 2
        assert snap0.watched_count == 4
        assert snap0.total_recompilations == 0
        mon.assert_zero_serving_recompilations()

        # 1) Triton _do_compile and device_caches growth.
        assert triton_spy_k._do_compile("k1") == "compiled:k1"
        triton_cache_k.device_caches[0][0]["cold_new"] = object()

        # 2) Post-warmup cute.compile call.
        compiled_fn = fake_cute.compile(_sample_kernel, 16, tile_m=64)
        assert compiled_fn() == (16, 64)

        # 3) Direct @cute.jit calls with 3 distinct scalar tuples -> triggers scalar bloat (> 2).
        assert owner.direct_gemm(1, 128) == 128
        assert owner.direct_gemm(2, 128) == 256
        assert owner.direct_gemm(3, 128) == 384

        snap = mon.snapshot()
        assert snap.triton_recompilations == 2
        assert snap.cute_recompilations == 1
        assert snap.direct_cute_jit_calls == 3
        assert snap.total_recompilations == 6
        assert snap.scalar_bloat_kernels == ("direct_gemm",)
        reasons = [ev.reason for ev in snap.events]
        assert "cute_compile" in reasons
        assert "direct_cute_jit_call" in reasons
        assert "scalar_specialization_bloat" in reasons

        with pytest.raises(AssertionError, match="scalar_bloat"):
            mon.assert_zero_serving_recompilations()

    # Context exit cleanly restores all patched callables.
    assert fake_cute.compile is orig_compile
    assert owner.direct_gemm == orig_direct


def test_compile_monitor_retains_no_arg_refs_bounds_memory_and_rolls_back_partial_enter() -> None:
    import gc
    import weakref

    class _DummyTensor:
        pass

    triton_spy_k = _FakeTritonCompileKernel()
    fake_cute = SimpleNamespace(compile=lambda fn, *_a, **_kw: fn)

    class _Owner:
        def direct_op(self, tensor_obj: object, m: int) -> int:
            return m

    owner = _Owner()
    orig_compile = fake_cute.compile
    orig_direct = owner.direct_op

    # 1) Weakref test: call arguments (simulating GPU tensors) are NOT retained by monitor.
    with CompileMonitor(
        triton_kernels=[("t", triton_spy_k)],
        cute_module=fake_cute,
        cute_jit_targets=[("direct_op", owner, "direct_op")],
        max_scalar_specializations=2,
        max_events=5,
    ) as mon:
        arg_t = _DummyTensor()
        arg_ref = weakref.ref(arg_t)
        owner.direct_op(arg_t, 1)
        fake_cute.compile(lambda: None, arg_t, 2)
        del arg_t
        gc.collect()
        assert arg_ref() is None, "CompileMonitor must not retain references to call arguments"

        # 2) Excess calls stay strictly bounded in events and scalar signature sets.
        for i in range(50):
            owner.direct_op(None, i + 10)
        snap = mon.snapshot()
        assert snap.direct_cute_jit_calls == 51
        assert len(snap.events) == 5
        assert snap.dropped_events > 0
        assert len(mon._scalar_sigs_by_kernel["direct_op"]) <= 3
        assert snap.scalar_bloat_kernels == ("direct_op",)

    assert fake_cute.compile is orig_compile
    assert owner.direct_op == orig_direct

    # 3) Partial __enter__ failure (missing second target attr) restores first patched target.
    with pytest.raises(AttributeError):
        with CompileMonitor(
            cute_module=fake_cute,
            cute_jit_targets=[
                ("direct_op", owner, "direct_op"),
                ("missing", owner, "does_not_exist"),
            ],
        ):
            pass
    assert fake_cute.compile is orig_compile
    assert owner.direct_op == orig_direct
