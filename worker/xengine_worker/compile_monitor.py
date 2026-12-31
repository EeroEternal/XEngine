# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Runtime JIT compilation monitor covering both Triton and CuTe DSL kernels.

Monitors post-warmup kernel compilations across:
1. Triton (`_do_compile` wrappers and `device_caches` growth baselines);
2. CuTe DSL (`cute.compile` invocations, direct `@cute.jit` calls on serving paths,
   and scalar specialization bloat where distinct Python scalar argument tuples
   exceed a bounded budget).

Uses lightweight `new=` function wrappers (never `MagicMock` `call_args_list`) and
bounded event/signature containers so long-running workers retain zero GPU tensor
references and O(1) bounded memory.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
import time
from typing import Any
from unittest.mock import patch


@dataclass(frozen=True)
class CompileEvent:
    """One recorded post-warmup JIT compilation or CuTe specialization violation."""

    backend: str
    kernel_name: str
    reason: str
    specialization_key: str = ""
    distinct_specializations: int = 0
    wall_ms: float = 0.0


@dataclass(frozen=True)
class CompileMonitorSnapshot:
    """Point-in-time compilation and specialization audit counts."""

    watched_triton_kernels: int
    watched_cute_kernels: int
    triton_recompilations: int
    cute_recompilations: int
    direct_cute_jit_calls: int
    scalar_bloat_kernels: tuple[str, ...]
    events: tuple[CompileEvent, ...]
    dropped_events: int = 0
    triton_details: tuple[tuple[str, int], ...] = ()

    @property
    def watched_count(self) -> int:
        return self.watched_triton_kernels + self.watched_cute_kernels

    @property
    def total_recompilations(self) -> int:
        return self.triton_recompilations + self.cute_recompilations + self.direct_cute_jit_calls

    @property
    def has_violations(self) -> bool:
        return self.total_recompilations > 0 or bool(self.scalar_bloat_kernels)


def format_shutdown_report(
    snapshot: CompileMonitorSnapshot,
    *,
    rank: int,
) -> tuple[str | None, str | None, int]:
    """Build rank-0 summary line, violation diagnostic line, and worker exit code."""
    summary_line: str | None = None
    if rank == 0:
        summary_line = (
            f"TRITON_RECOMPILATIONS={snapshot.triton_recompilations} "
            f"WATCHED_KERNELS={snapshot.watched_count} "
            f"CUTE_RECOMPILATIONS={snapshot.cute_recompilations} "
            f"DIRECT_CUTE_JIT_CALLS={snapshot.direct_cute_jit_calls} "
            f"SCALAR_BLOAT_KERNELS={len(snapshot.scalar_bloat_kernels)}"
        )

    violations: list[str] = [
        f"{name}={count}" for name, count in snapshot.triton_details if count > 0
    ]
    if snapshot.cute_recompilations > 0:
        violations.append(f"cute_compile={snapshot.cute_recompilations}")
    if snapshot.direct_cute_jit_calls > 0:
        violations.append(f"direct_cute_jit={snapshot.direct_cute_jit_calls}")
    if snapshot.scalar_bloat_kernels:
        violations.append(f"scalar_bloat={','.join(snapshot.scalar_bloat_kernels)}")

    if snapshot.has_violations:
        if not violations:
            violations.append(f"total={snapshot.total_recompilations}")
        error_line = (
            f"rank {rank}: runtime step triggered unexpected JIT "
            f"recompilation/specialization: {', '.join(violations)}"
        )
        return summary_line, error_line, 1
    return summary_line, None, 0


class _LightweightCallCounter:
    """Zero-argument-retaining call wrapper compatible with `.call_count`."""

    def __init__(self, orig_fn: Callable[..., Any]) -> None:
        self._orig_fn = orig_fn
        self.call_count = 0

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.call_count += 1
        return self._orig_fn(*args, **kwargs)


def _extract_scalar_signature(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[Any, ...]:
    """Extract Python primitive scalar values that trigger CuTe DSL specialization bloat."""
    scalars: list[Any] = []
    for idx, arg in enumerate(args):
        if isinstance(arg, bool | int | float | str):
            scalars.append((idx, type(arg).__name__, arg))
    for key in sorted(kwargs):
        val = kwargs[key]
        if isinstance(val, bool | int | float | str):
            scalars.append((key, type(val).__name__, val))
    return tuple(scalars)


class CompileMonitor:
    """Context manager tracking unexpected post-warmup Triton & CuTe DSL compilations."""

    def __init__(
        self,
        *,
        triton_kernels: Sequence[tuple[str, object]] = (),
        cute_module: object | None = None,
        cute_jit_targets: Sequence[tuple[str, object, str]] = (),
        max_scalar_specializations: int = 4,
        max_events: int = 256,
    ) -> None:
        if max_scalar_specializations <= 0:
            raise ValueError(
                f"max_scalar_specializations must be > 0 (got {max_scalar_specializations})"
            )
        if max_events <= 0:
            raise ValueError(f"max_events must be > 0 (got {max_events})")
        self._triton_kernels = list(triton_kernels)
        self._cute_module = cute_module
        self._cute_jit_targets = list(cute_jit_targets)
        self._max_scalar_specializations = int(max_scalar_specializations)
        self._max_events = int(max_events)

        self._stack: ExitStack | None = None
        self.triton_spies: list[tuple[str, Any]] = []
        self.triton_cache_baselines: list[tuple[str, Any, int]] = []
        self._cute_compile_calls = 0
        self._direct_cute_jit_calls = 0
        self._scalar_sigs_by_kernel: dict[str, set[tuple[Any, ...]]] = {}
        self._scalar_bloat_kernels: set[str] = set()
        self._events: list[CompileEvent] = []
        self._dropped_events = 0
        self._watched_cute_count = 0

    def _append_event(self, event: CompileEvent) -> None:
        if len(self._events) < self._max_events:
            self._events.append(event)
        else:
            self._dropped_events += 1

    def __enter__(self) -> CompileMonitor:
        stack = ExitStack()
        self._stack = stack
        self.triton_spies.clear()
        self.triton_cache_baselines.clear()
        self._watched_cute_count = 0

        try:
            for name, kernel in self._triton_kernels:
                if hasattr(kernel, "_do_compile"):
                    counter = _LightweightCallCounter(kernel._do_compile)
                    stack.enter_context(patch.object(kernel, "_do_compile", new=counter))
                    self.triton_spies.append((name, counter))
                elif hasattr(kernel, "device_caches"):
                    init_len = sum(len(dc[0]) for dc in kernel.device_caches.values())
                    self.triton_cache_baselines.append((name, kernel, init_len))

            if self._cute_module is not None and hasattr(self._cute_module, "compile"):
                orig_compile: Callable[..., Any] = self._cute_module.compile
                self._watched_cute_count += 1

                def _wrapped_cute_compile(*args: Any, **kwargs: Any) -> Any:
                    t0 = time.perf_counter()
                    out = orig_compile(*args, **kwargs)
                    wall_ms = (time.perf_counter() - t0) * 1000.0
                    kernel_obj = args[0] if args else kwargs.get("fn")
                    kname = getattr(kernel_obj, "__name__", type(kernel_obj).__name__)
                    sig = _extract_scalar_signature(args[1:], kwargs)
                    self._cute_compile_calls += 1
                    self._record_scalar_signature(kname, sig)
                    self._append_event(
                        CompileEvent(
                            backend="cute",
                            kernel_name=kname,
                            reason="cute_compile",
                            specialization_key=repr(sig),
                            distinct_specializations=len(
                                self._scalar_sigs_by_kernel.get(kname, ())
                            ),
                            wall_ms=wall_ms,
                        )
                    )
                    return out

                stack.enter_context(
                    patch.object(self._cute_module, "compile", new=_wrapped_cute_compile)
                )

            for label, owner, attr_name in self._cute_jit_targets:
                orig_fn = getattr(owner, attr_name)
                self._watched_cute_count += 1

                def _make_wrapper(
                    name: str, target_fn: Callable[..., Any]
                ) -> Callable[..., Any]:
                    def _wrapped_jit(*args: Any, **kwargs: Any) -> Any:
                        t0 = time.perf_counter()
                        out = target_fn(*args, **kwargs)
                        wall_ms = (time.perf_counter() - t0) * 1000.0
                        sig = _extract_scalar_signature(args, kwargs)
                        self._direct_cute_jit_calls += 1
                        self._record_scalar_signature(name, sig)
                        self._append_event(
                            CompileEvent(
                                backend="cute",
                                kernel_name=name,
                                reason="direct_cute_jit_call",
                                specialization_key=repr(sig),
                                distinct_specializations=len(
                                    self._scalar_sigs_by_kernel.get(name, ())
                                ),
                                wall_ms=wall_ms,
                            )
                        )
                        return out

                    return _wrapped_jit

                stack.enter_context(
                    patch.object(owner, attr_name, new=_make_wrapper(label, orig_fn))
                )
        except BaseException:
            stack.close()
            self._stack = None
            self.triton_spies.clear()
            self.triton_cache_baselines.clear()
            self._watched_cute_count = 0
            raise

        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._stack is not None:
            self._stack.__exit__(exc_type, exc, tb)
            self._stack = None

    def _record_scalar_signature(self, kernel_name: str, sig: tuple[Any, ...]) -> None:
        if not sig:
            return
        seen = self._scalar_sigs_by_kernel.setdefault(kernel_name, set())
        if len(seen) <= self._max_scalar_specializations:
            seen.add(sig)
        if (
            len(seen) > self._max_scalar_specializations
            and kernel_name not in self._scalar_bloat_kernels
        ):
            self._scalar_bloat_kernels.add(kernel_name)
            self._append_event(
                CompileEvent(
                    backend="cute",
                    kernel_name=kernel_name,
                    reason="scalar_specialization_bloat",
                    specialization_key=repr(sig),
                    distinct_specializations=len(seen),
                    wall_ms=0.0,
                )
            )

    def _collect_triton_details(self) -> tuple[tuple[str, int], ...]:
        details: list[tuple[str, int]] = []
        for name, spy in self.triton_spies:
            if spy.call_count != 0:
                details.append((name, int(spy.call_count)))
        for name, krn, base_len in self.triton_cache_baselines:
            delta = max(
                0,
                sum(len(dc[0]) for dc in krn.device_caches.values()) - base_len,
            )
            if delta != 0:
                details.append((name, int(delta)))
        return tuple(details)

    def triton_recompilations(self) -> int:
        return sum(count for _, count in self._collect_triton_details())

    def snapshot(self) -> CompileMonitorSnapshot:
        triton_details = self._collect_triton_details()
        return CompileMonitorSnapshot(
            watched_triton_kernels=len(self.triton_spies) + len(self.triton_cache_baselines),
            watched_cute_kernels=self._watched_cute_count,
            triton_recompilations=sum(count for _, count in triton_details),
            cute_recompilations=self._cute_compile_calls,
            direct_cute_jit_calls=self._direct_cute_jit_calls,
            scalar_bloat_kernels=tuple(sorted(self._scalar_bloat_kernels)),
            events=tuple(self._events),
            dropped_events=self._dropped_events,
            triton_details=triton_details,
        )

    def assert_zero_serving_recompilations(self) -> None:
        snap = self.snapshot()
        if snap.has_violations:
            raise AssertionError(
                f"unexpected serving JIT recompilations: triton={snap.triton_recompilations}, "
                f"cute_compile={snap.cute_recompilations}, "
                f"direct_cute_jit={snap.direct_cute_jit_calls}, "
                f"scalar_bloat={snap.scalar_bloat_kernels}"
            )
