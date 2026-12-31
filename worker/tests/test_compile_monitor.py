# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xengine_worker.compile_monitor import (
    CompileMonitor,
    CompileMonitorSnapshot,
    format_shutdown_report,
)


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


def test_format_shutdown_report_handles_clean_cute_only_and_scalar_bloat() -> None:
    clean = CompileMonitorSnapshot(
        watched_triton_kernels=2,
        watched_cute_kernels=1,
        triton_recompilations=0,
        cute_recompilations=0,
        direct_cute_jit_calls=0,
        scalar_bloat_kernels=(),
        events=(),
    )
    summary, err, rc = format_shutdown_report(clean, rank=0)
    assert rc == 0
    assert err is None
    assert summary == (
        "TRITON_RECOMPILATIONS=0 WATCHED_KERNELS=3 "
        "CUTE_RECOMPILATIONS=0 DIRECT_CUTE_JIT_CALLS=0 SCALAR_BLOAT_KERNELS=0"
    )

    cute_only = CompileMonitorSnapshot(
        watched_triton_kernels=2,
        watched_cute_kernels=1,
        triton_recompilations=0,
        cute_recompilations=2,
        direct_cute_jit_calls=0,
        scalar_bloat_kernels=(),
        events=(),
    )
    summary_c, err_c, rc_c = format_shutdown_report(cute_only, rank=0)
    assert rc_c == 1
    assert summary_c == (
        "TRITON_RECOMPILATIONS=0 WATCHED_KERNELS=3 "
        "CUTE_RECOMPILATIONS=2 DIRECT_CUTE_JIT_CALLS=0 SCALAR_BLOAT_KERNELS=0"
    )
    assert err_c is not None and "cute_compile=2" in err_c

    bloat_snap = CompileMonitorSnapshot(
        watched_triton_kernels=1,
        watched_cute_kernels=1,
        triton_recompilations=0,
        cute_recompilations=0,
        direct_cute_jit_calls=5,
        scalar_bloat_kernels=("direct_gemm",),
        events=(),
    )
    summary_b, err_b, rc_b = format_shutdown_report(bloat_snap, rank=1)
    assert rc_b == 1
    assert summary_b is None
    assert err_b is not None
    assert "direct_cute_jit=5" in err_b
    assert "scalar_bloat=direct_gemm" in err_b


def test_runtime_loop_cute_only_compile_and_bloat_fail_with_consistent_snapshot(
    capsys: pytest.CaptureFixture[str],
) -> None:
    import os

    from xengine_worker.runtime_loop import (
        OPCODE_NORMAL_STEP,
        OPCODE_SHUTDOWN,
        RuntimeLoop,
    )

    class _FakeResultSlot:
        def __init__(self) -> None:
            self.writes: list[dict[str, object]] = []

        def write(self, **kwargs: object) -> None:
            self.writes.append(kwargs)

    class _FakePlan:
        def __init__(self, step_id: int, opcode: int) -> None:
            self._header = SimpleNamespace(step_id=step_id, opcode=opcode, flags=0)

        def header(self) -> SimpleNamespace:
            return self._header

    class _FakeBridge:
        def __init__(self, plans: dict[int, _FakePlan]) -> None:
            self._plans = plans
            self.state_writes: list[dict[str, object]] = []
            self.result_slot = _FakeResultSlot()

        def write_worker_state(self, **kwargs: object) -> None:
            self.state_writes.append(kwargs)

        def is_aborted(self) -> bool:
            return False

        def touch_heartbeat(self, _rank: int) -> None:
            return None

        def plan(self, step_id: int) -> _FakePlan:
            return self._plans[step_id]

        def result(self, _step_id: int) -> _FakeResultSlot:
            return self.result_slot

    def _run_case(runner: object) -> tuple[int, str, dict[str, object]]:
        plan_fd = os.eventfd(2, 0)
        done_fd = os.eventfd(0, 0)
        try:
            bridge = _FakeBridge(
                {
                    1: _FakePlan(1, OPCODE_NORMAL_STEP),
                    2: _FakePlan(2, OPCODE_SHUTDOWN),
                }
            )
            loop = RuntimeLoop.__new__(RuntimeLoop)
            loop.args = SimpleNamespace(rank=0, plan_fd=plan_fd, done_fd=done_fd, model_dir="")
            loop.bridge = bridge
            loop.runner = runner
            loop.model_type = ""
            loop.last_step = 0
            loop.current_step = 0
            loop._is_result_rank = True
            loop._free_vram_mb = 0
            loop._total_vram_mb = 0
            loop.numa_topology = SimpleNamespace(numa_node=0)
            loop._kv_report = (0, 0)
            loop._pending_plan_signals = 0
            loop._prefill_runahead = SimpleNamespace(
                drain=lambda: None,
                before_launch=lambda: None,
                after_launch=lambda: None,
                in_flight_depth=0,
            )
            loop._warmup_manifest = None
            loop._step_tracer = None
            loop.runtime_config = SimpleNamespace(warmup_manifest_path="")

            rc = loop.run()
            out = capsys.readouterr().out
            return rc, out, bridge.state_writes[-1]
        finally:
            os.close(plan_fd)
            os.close(done_fd)

    # Case 1: CuTe-only cute.compile during serving (0 Triton recompilations).
    fake_cute = SimpleNamespace(compile=lambda fn, *_a, **_kw: fn)

    class _CuteCompileOnlyRunner:
        backend_name = "ascend"
        watched_cute_module = fake_cute

        def execute(self, _plan: object, _header: object) -> tuple[list[object], int]:
            fake_cute.compile(lambda: None, 32)
            return [], 5

    rc1, out1, state1 = _run_case(_CuteCompileOnlyRunner())
    assert rc1 == 1
    assert state1["triton_recompilations"] == 0
    assert state1["watched_kernels"] == 1
    assert (
        "TRITON_RECOMPILATIONS=0 WATCHED_KERNELS=1 "
        "CUTE_RECOMPILATIONS=1 DIRECT_CUTE_JIT_CALLS=0 SCALAR_BLOAT_KERNELS=0"
    ) in out1
    assert "cute_compile=1" in out1

    # Case 2: CuTe-only direct @cute.jit with scalar specialization bloat (>4 distinct tuples).
    class _CuteDirectBloatRunner:
        backend_name = "ascend"

        def direct_gemm(self, m: int) -> int:
            return m * 2

        def watched_cute_jit_targets(self) -> list[tuple[str, object, str]]:
            return [("direct_gemm", self, "direct_gemm")]

        def execute(self, _plan: object, _header: object) -> tuple[list[object], int]:
            for m in range(5):
                self.direct_gemm(m)
            return [], 5

    rc2, out2, state2 = _run_case(_CuteDirectBloatRunner())
    assert rc2 == 1
    assert state2["triton_recompilations"] == 0
    assert state2["watched_kernels"] == 1
    assert (
        "TRITON_RECOMPILATIONS=0 WATCHED_KERNELS=1 "
        "CUTE_RECOMPILATIONS=0 DIRECT_CUTE_JIT_CALLS=5 SCALAR_BLOAT_KERNELS=1"
    ) in out2
    assert "direct_cute_jit=5" in out2
    assert "scalar_bloat=direct_gemm" in out2
