# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Backend-agnostic CUDA/NPU/HIP Graph cache registry and transactional recapture lifecycle.

Model runners register their existing graph dictionaries (e.g. ``decode_graphs``,
``verify_graphs``, ``prefill_graphs``) and auxiliary metadata caches once at init time
so both ``recapture_graphs()`` and ``close()`` share a single source of truth for cache
teardown without adding any indirection to the per-step ``.replay()`` hot path.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
import gc
import logging
from typing import Any

from xengine_worker.warmup_regime import (
    CaptureDescriptor,
    CompileRange,
    KernelWarmupRegistry,
    WarmupCoverageManifest,
    preserve_serving_state,
    run_and_export_warmup_manifest,
    select_descs_to_warm,
)

_LOG = logging.getLogger(__name__)


def select_warmup_descriptors(
    descs: Sequence[CaptureDescriptor],
    *,
    max_num_reqs: int,
    compile_ranges: Sequence[CompileRange] = (),
    compile_mode: str = "none",
    warmup_once_per_regime: bool = True,
) -> list[CaptureDescriptor]:
    """Select the minimal widest-per-regime eager warmup descriptors in capture order."""
    return select_descs_to_warm(
        descs,
        max_num_reqs=max_num_reqs,
        compile_ranges=compile_ranges,
        compile_mode=compile_mode,
        warmup_once_per_regime=warmup_once_per_regime,
    )


def select_graph_bucket(active_rows: int, sorted_buckets: Sequence[int]) -> int | None:
    """Return the smallest captured bucket ``>= active_rows``, or ``None`` for eager execution."""
    if active_rows <= 0:
        return None
    for bucket in sorted_buckets:
        if bucket >= active_rows:
            return int(bucket)
    return None


def clear_named_graph_dicts(obj: Any, attr_names: Sequence[str]) -> int:
    """Clear every dict/list/set attribute listed in ``attr_names`` on ``obj`` if present."""
    if obj is None:
        return 0
    cleared = 0
    for attr in attr_names:
        container = getattr(obj, attr, None)
        if isinstance(container, dict | list | set):
            container.clear()
            cleared += 1
    return cleared


class PrivateCudaCaptureStream:
    """Owns a non-pooled CUDA stream for CUDA Graph warmup and capture.

    Reusing a pooled ``torch.cuda.Stream`` across transient captures can free a
    cuBLAS workspace still referenced by a live captured graph. Keeping a
    runner-owned ``cuda.core`` stream outside PyTorch's stream pool prevents
    workspace invalidation until graph teardown calls ``close()``.
    """

    def __init__(self) -> None:
        self._owner: Any = None

    @property
    def is_open(self) -> bool:
        return self._owner is not None

    def stream(self, device: Any) -> Any:
        import torch

        if self._owner is None:
            from cuda.core import Device

            dev_idx = getattr(device, "index", None)
            cu_dev = Device(int(dev_idx) if dev_idx is not None else int(torch.cuda.current_device()))
            cu_dev.set_current()
            self._owner = cu_dev.create_stream()
        return torch.cuda.ExternalStream(int(self._owner.handle), device=device)

    def close(self) -> None:
        self._owner = None


@dataclass(frozen=True)
class TensorLayoutSnapshot:
    pointer: int
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    dtype: str
    device: str

    @classmethod
    def read(cls, tensor: Any) -> TensorLayoutSnapshot:
        return cls(
            tensor.data_ptr(), tuple(tensor.shape), tuple(tensor.stride()),
            str(tensor.dtype), str(tensor.device),
        )


class GraphPointerGuard:
    """Retain only metadata so an old allocation cannot mask rebinding."""

    def __init__(self, owner: Any) -> None:
        self.owner = owner
        self.snapshots: dict[str, dict[str, TensorLayoutSnapshot]] = {}

    def _read(self, stage: str, name: str) -> TensorLayoutSnapshot:
        try:
            return TensorLayoutSnapshot.read(getattr(self.owner, name))
        except (AttributeError, TypeError, RuntimeError) as exc:
            raise self._error(stage, name) from exc

    @staticmethod
    def _error(stage: str, name: str) -> RuntimeError:
        return RuntimeError(
            f"[XEngine-Graph-01] {stage}.{name} missing or layout changed "
            "| graph replay requires stable tensor addresses and layouts "
            "| Fix: update the buffer in place or recapture the graph"
        )

    def snapshot(self, stage: str, names: Sequence[str]) -> None:
        self.snapshots[stage] = {name: self._read(stage, name) for name in names}

    def snapshot_runner(self) -> None:
        names = [
            name for name, value in vars(self.owner).items()
            if callable(getattr(value, "data_ptr", None)) and callable(getattr(value, "stride", None))
        ]
        self.snapshot("runner", names)

    def verify(self, stage: str | None = None) -> None:
        for key, snapshots in self.snapshots.items():
            if stage is None or key == stage:
                for name, expected in snapshots.items():
                    if self._read(key, name) != expected:
                        raise self._error(key, name)


@dataclass
class _RegisteredStage:
    name: str
    guarded_buffers: tuple[str, ...]
    caches: tuple[Any, ...]
    on_clear: Callable[[], None] | None
    is_active: Callable[[], bool] | None


@dataclass
class _RegisteredAuxiliary:
    caches: tuple[Any, ...]
    on_clear: Callable[[], None] | None


class GraphLifecycleRegistry:
    """Single source of truth for runner graph caches across ``recapture_graphs()`` and ``close()``.

    Cache entries passed to ``register_stage`` / ``register_auxiliary`` may be:
    - direct mutable containers (``dict``, ``list``, ``set``, ``deque``),
    - attribute names (``str``) resolved live via ``getattr(owner, name)`` when ``owner`` is set
      (immune to attribute rebinding during capture, e.g. ``self.long_decode_graphs = ...``), or
    - zero-argument callables returning the current container.
    """

    def __init__(self, *, owner: Any | None = None) -> None:
        self._owner = owner
        config = getattr(owner, "runtime_config", None)
        self._guard = GraphPointerGuard(owner) if getattr(config, "graph_ptr_guard", False) else None
        self._stages: list[_RegisteredStage] = []
        self._auxiliary: list[_RegisteredAuxiliary] = []

    def _resolve_cache(self, entry: Any) -> Any:
        if isinstance(entry, str):
            if self._owner is None:
                raise ValueError(
                    f"GraphLifecycleRegistry requires `owner` to resolve attribute {entry!r}"
                )
            return getattr(self._owner, entry, None)
        if callable(entry):
            return entry()
        return entry

    def register_stage(
        self,
        name: str,
        caches: Sequence[Any] = (),
        *,
        on_clear: Callable[[], None] | None = None,
        is_active: Callable[[], bool] | None = None,
        guarded_buffers: Sequence[str] = (),
    ) -> None:
        """Register a named graph stage (e.g. ``'decode'``, ``'verify'``, ``'mtp'``)."""
        self._stages.append(
            _RegisteredStage(
                name=name,
                guarded_buffers=tuple(guarded_buffers),
                caches=tuple(caches),
                on_clear=on_clear,
                is_active=is_active,
            )
        )

    def snapshot_stage_buffers(self, name: str | None = None) -> None:
        if self._guard is None:
            return
        if name is None and not any(stage.guarded_buffers for stage in self._stages):
            self._guard.snapshot_runner()
            return
        for stage in self._stages:
            if name is None or name == stage.name:
                self._guard.snapshot(stage.name, stage.guarded_buffers)

    def verify_stage_buffers(self, name: str | None = None) -> None:
        if self._guard is not None:
            self._guard.verify(name)

    def register_auxiliary(
        self,
        caches: Sequence[Any] = (),
        *,
        on_clear: Callable[[], None] | None = None,
    ) -> None:
        """Register graph-coupled auxiliary caches cleared alongside all graph stages."""
        self._auxiliary.append(_RegisteredAuxiliary(caches=tuple(caches), on_clear=on_clear))

    def clear_all(self, *, suppress_errors: bool = False) -> int:
        """Clear every registered graph container and invoke registered ``on_clear`` hooks.

        Isolates failures per cache and per hook so a failing auxiliary callback never skips
        clearing subsequent graph stages. When ``suppress_errors=False``, re-raises the first
        encountered error after all remaining caches have been cleared.
        """
        cleared = 0
        errors: list[Exception] = []
        if self._guard is not None:
            self._guard.snapshots.clear()

        def _clear_entry(entry: Any) -> None:
            nonlocal cleared
            try:
                container = self._resolve_cache(entry)
                if container is not None:
                    container.clear()
                    cleared += 1
            except Exception as exc:
                errors.append(exc)
                _LOG.warning(
                    "GraphLifecycleRegistry failed to clear cache %r", entry, exc_info=True
                )

        def _run_hook(hook: Callable[[], None] | None, label: str) -> None:
            if hook is None:
                return
            try:
                hook()
            except Exception as exc:
                errors.append(exc)
                _LOG.warning(
                    "GraphLifecycleRegistry on_clear hook failed (%s)", label, exc_info=True
                )

        for idx, aux in enumerate(self._auxiliary):
            for entry in aux.caches:
                _clear_entry(entry)
            _run_hook(aux.on_clear, f"auxiliary[{idx}]")
        for stage in self._stages:
            for entry in stage.caches:
                _clear_entry(entry)
            _run_hook(stage.on_clear, f"stage:{stage.name}")

        if errors and not suppress_errors:
            raise errors[0]
        return cleared

    def active_stages(self) -> list[str]:
        """Return ordered names of stages that currently hold captured graphs."""
        stages: list[str] = []
        for stage in self._stages:
            active = (
                bool(stage.is_active())
                if stage.is_active is not None
                else any(bool(self._resolve_cache(entry)) for entry in stage.caches)
            )
            if active:
                stages.append(stage.name)
        return stages

    def recapture(
        self,
        *,
        sync_fn: Callable[[], None],
        empty_cache_fn: Callable[[], None],
        capture_fn: Callable[[], None],
        barrier_fn: Callable[[], None] | None = None,
        pre_capture_fn: Callable[[], None] | None = None,
        post_barrier_fn: Callable[[], None] | None = None,
        warmup_isolation_target: Any | None = None,
        null_block_id: int = 0,
        warmup_registry: KernelWarmupRegistry | None = None,
        warmup_backend: str | None = None,
        warmup_model_family: str | None = None,
        warmup_manifest_path: str = "",
        auditor: Any | None = None,
    ) -> list[str]:
        """Execute canonical graph teardown, GC/allocator flush, and recapture in order.

        Guarantees all-or-nothing cache hygiene: if ``pre_capture_fn``, ``capture_fn``,
        or ``post_barrier_fn`` raises after partially populating graph caches, every
        registered cache is cleared (isolating any per-hook errors) and allocator memory
        is flushed before re-raising the original exception. When
        ``warmup_isolation_target`` is provided, ``pre_capture_fn`` and ``capture_fn``
        run inside ``preserve_serving_state`` so warmup/capture KV writes stay isolated
        to ``null_block_id``.

        After successful recapture, refreshes and re-attaches `WarmupCoverageManifest`
        when `owner`, `auditor`, `warmup_registry`, or `warmup_manifest_path` is provided.
        """
        sync_fn()
        if barrier_fn is not None:
            barrier_fn()
        self.clear_all()
        gc.collect()
        empty_cache_fn()
        isolation_cm = (
            preserve_serving_state(warmup_isolation_target, null_block_id=null_block_id)
            if warmup_isolation_target is not None
            else nullcontext()
        )
        try:
            with isolation_cm:
                if pre_capture_fn is not None:
                    pre_capture_fn()
                capture_fn()
                self.snapshot_stage_buffers()
            if post_barrier_fn is not None:
                post_barrier_fn()
            self.verify_stage_buffers()
        except BaseException:
            self.clear_all(suppress_errors=True)
            gc.collect()
            try:
                empty_cache_fn()
            except Exception:
                _LOG.warning(
                    "GraphLifecycleRegistry empty_cache_fn() failed during recapture rollback",
                    exc_info=True,
                )
            raise
        owner = self._owner
        owner_cfg = getattr(owner, "runtime_config", None) if owner is not None else None
        effective_path = warmup_manifest_path or (
            str(getattr(owner_cfg, "warmup_manifest_path", "") or "") if owner_cfg is not None else ""
        )
        target_auditor = (
            auditor
            if auditor is not None
            else (getattr(owner, "exec_auditor", None) if owner is not None else None)
        )
        if (
            owner is not None
            or target_auditor is not None
            or warmup_registry is not None
            or bool(effective_path)
        ):
            rank = int(getattr(owner, "rank", 0) or 0) if owner is not None else 0
            once_per_regime = (
                bool(getattr(owner_cfg, "warmup_once_per_regime", True))
                if owner_cfg is not None
                else True
            )
            self._last_warmup_manifest: WarmupCoverageManifest | None = (
                run_and_export_warmup_manifest(
                    runner=owner,
                    backend=warmup_backend,
                    model_family=warmup_model_family,
                    rank=rank,
                    manifest_path=effective_path,
                    auditor=target_auditor,
                    registry=warmup_registry,
                    warmup_once_per_regime=once_per_regime,
                )
            )
        return self.active_stages()


ASCEND_CAPTURE_FALLBACK_MODES: tuple[str, ...] = (
    "npu-graph",
    "npugraph-ex",
    "torchair-aclgraph",
    "static-eager",
)


@dataclass(frozen=True)
class GraphCaptureAttempt:
    """Audit record for one attempted capture mode in `capture_with_fallback_and_rollback`."""

    mode: str
    succeeded: bool
    error: str = ""


@dataclass(frozen=True)
class GraphCaptureFallbackResult:
    """Outcome of tiered graph capture with guaranteed static-buffer snapshot rollback."""

    selected_mode: str
    artifact: Any
    attempts: tuple[GraphCaptureAttempt, ...]


def detect_ascend_generation(soc_name: str) -> str:
    """Classify an Ascend SoC string into `'A5'` (950), `'A3'` (910_93/910C), `'A2'` (910B), or `'unknown'`."""
    lower = str(soc_name or "").strip().lower()
    if "950" in lower or "arch35" in lower:
        return "A5"
    if "910_93" in lower or "910c" in lower:
        return "A3"
    if "910b" in lower:
        return "A2"
    return "unknown"


def default_ascend_capture_modes(generation: str) -> tuple[str, ...]:
    """Return ordered capture fallback chain for an Ascend generation (`A2`/`A3`/`A5`)."""
    if generation in ("A2", "A3", "A5"):
        return ASCEND_CAPTURE_FALLBACK_MODES
    return ("static-eager",)


def _snapshot_buffer(buf: Any) -> Any:
    if hasattr(buf, "detach") and callable(buf.detach):
        return buf.detach().clone()
    if hasattr(buf, "copy") and callable(buf.copy):
        return buf.copy()
    raise TypeError(f"snapshot buffer {type(buf).__name__} must support clone() or copy()")


def _restore_buffer(buf: Any, saved: Any) -> None:
    if hasattr(buf, "copy_") and callable(buf.copy_):
        buf.copy_(saved)
        return
    if hasattr(buf, "__setitem__"):
        buf[...] = saved
        return
    raise TypeError(f"snapshot buffer {type(buf).__name__} must support copy_() or slice assignment")


def capture_with_fallback_and_rollback(
    modes: Sequence[str],
    attempt_fn: Callable[[str], Any],
    *,
    snapshot_buffers: Sequence[Any] = (),
    cleanup_fn: Callable[[], None] | None = None,
) -> GraphCaptureFallbackResult:
    """Try capture `modes` in order while guaranteeing static buffers are restored after every attempt.

    Snapshots every tensor/array in `snapshot_buffers` prior to capture and restores it inside
    `finally` after each mode attempt (whether warmup/capture succeeds or fails) so live KV
    and recurrent states are never polluted by graph warmup or partial-capture failures.
    """
    mode_list = tuple(str(m) for m in modes)
    if not mode_list:
        raise ValueError("modes must be a non-empty sequence of capture mode names")

    saved_buffers = [_snapshot_buffer(buf) for buf in snapshot_buffers]
    attempts: list[GraphCaptureAttempt] = []
    for mode in mode_list:
        restore_errors: list[str] = []
        try:
            artifact = attempt_fn(mode)
        except Exception as exc:
            attempts.append(GraphCaptureAttempt(mode=mode, succeeded=False, error=str(exc)))
            if cleanup_fn is not None:
                cleanup_fn()
        else:
            attempts.append(GraphCaptureAttempt(mode=mode, succeeded=True))
            for idx, (buf, saved) in enumerate(zip(snapshot_buffers, saved_buffers, strict=True)):
                try:
                    _restore_buffer(buf, saved)
                except Exception as restore_exc:
                    restore_errors.append(f"buffer[{idx}]: {restore_exc}")
            if restore_errors:
                raise RuntimeError(
                    f"failed to restore snapshot buffers after mode={mode}: {'; '.join(restore_errors)}"
                )
            return GraphCaptureFallbackResult(
                selected_mode=mode,
                artifact=artifact,
                attempts=tuple(attempts),
            )
        finally:
            if not attempts or not attempts[-1].succeeded:
                for idx, (buf, saved) in enumerate(
                    zip(snapshot_buffers, saved_buffers, strict=True)
                ):
                    try:
                        _restore_buffer(buf, saved)
                    except Exception as restore_exc:
                        restore_errors.append(f"buffer[{idx}]: {restore_exc}")
                if restore_errors:
                    raise RuntimeError(
                        f"failed to restore snapshot buffers after mode={mode}: {'; '.join(restore_errors)}"
                    )

    summary = "; ".join(f"{a.mode}: {a.error}" for a in attempts)
    raise RuntimeError(f"all graph capture fallback modes failed ({summary})")
