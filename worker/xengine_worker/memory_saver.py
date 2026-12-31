# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Private-VA CUDA VMM Memory Saver (`StepOpcode::Sleep` / `StepOpcode::Wake`).

Releases physical HBM backing private VMM regions while keeping each region's
reserved virtual address (VA) intact so captured CUDA Graphs remain valid after
wake without re-capture. Control-plane only; never invoked on the decode hot path.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import logging
from typing import Any

from xengine_worker.cuda_driver import CudaDriverGuard, VmmAllocationHandle

_LOG = logging.getLogger(__name__)
DISCARDABLE_CACHE_TAGS: frozenset[str] = frozenset({"kv_cache", "scratch"})


@dataclass
class VmmManagedRegion:
    """Metadata and backup state for one private VMM-backed memory region."""

    name: str
    tag: str
    handle: VmmAllocationHandle
    cpu_backup: bool = True
    owned: bool = False
    sleeping: bool = False
    backup_payload: Any = None


@dataclass(frozen=True)
class MemorySaverStatus:
    """Snapshot returned after `sleep()` / `wake()` or status inspection."""

    sleeping_regions: tuple[str, ...]
    awake_regions: tuple[str, ...]
    suspended_bytes: int
    backed_up_bytes: int
    faulted: bool = False

    @property
    def is_sleeping(self) -> bool:
        return bool(self.sleeping_regions) and not self.awake_regions


class _RawCudaByteArrayView:
    """Minimal `__cuda_array_interface__` view over a VMM virtual address."""

    def __init__(self, va_ptr: int, size_bytes: int) -> None:
        self.__cuda_array_interface__ = {
            "version": 3,
            "shape": (int(size_bytes),),
            "typestr": "|u1",
            "data": (int(va_ptr), False),
        }


def _default_copy_d2h(region: VmmManagedRegion) -> Any:
    import torch

    view = torch.as_tensor(
        _RawCudaByteArrayView(region.handle.va_ptr, region.handle.size_bytes),
        device="cuda",
    )
    return view.cpu()


def _default_copy_h2d(region: VmmManagedRegion, payload: Any) -> None:
    import torch

    view = torch.as_tensor(
        _RawCudaByteArrayView(region.handle.va_ptr, region.handle.size_bytes),
        device="cuda",
    )
    view.copy_(payload)


def _default_sync(device_id: int) -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize(device_id)


def _default_release_cache() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class VmmMemorySaver:
    """Coordinates level-1 CPU-backed VMM `sleep()` / `wake()` across private-VA regions."""

    def __init__(
        self,
        driver: CudaDriverGuard,
        *,
        device_id: int = 0,
        copy_d2h: Callable[[VmmManagedRegion], Any] | None = None,
        copy_h2d: Callable[[VmmManagedRegion, Any], None] | None = None,
        sync_fn: Callable[[], None] | None = None,
        release_cache_fn: Callable[[], None] | None = None,
    ) -> None:
        self._driver = driver
        self._device_id = int(device_id)
        self._copy_d2h = copy_d2h if copy_d2h is not None else _default_copy_d2h
        self._copy_h2d = copy_h2d if copy_h2d is not None else _default_copy_h2d
        self._sync_fn = sync_fn if sync_fn is not None else (lambda: _default_sync(self._device_id))
        self._release_cache_fn = (
            release_cache_fn if release_cache_fn is not None else _default_release_cache
        )
        self._regions: dict[str, VmmManagedRegion] = {}
        self._closed = False
        self._faulted = False

    @property
    def has_regions(self) -> bool:
        return bool(self._regions)

    @property
    def faulted(self) -> bool:
        return self._faulted

    def _ensure_operational(self) -> None:
        if self._closed:
            raise RuntimeError("VmmMemorySaver is closed")
        if self._faulted:
            raise RuntimeError("VmmMemorySaver is faulted after incomplete rollback")

    def _validate_private_handle(self, handle: VmmAllocationHandle) -> None:
        if handle.closed or handle.exported_fd >= 0 or handle.peer_device_ids:
            raise ValueError("VmmMemorySaver requires an open private VMM allocation")
        if handle.access_pending or not handle.mapped or handle.alloc_handle == 0:
            raise ValueError(
                "VmmMemorySaver requires an active mapped VMM allocation with live physical backing"
            )

    def register_region(
        self,
        name: str,
        handle: VmmAllocationHandle,
        *,
        tag: str = "weights",
        cpu_backup: bool = True,
        owned: bool = False,
    ) -> VmmManagedRegion:
        self._ensure_operational()
        if not name or name in self._regions:
            raise ValueError(f"region name {name!r} is empty or already registered")
        if not cpu_backup and tag not in DISCARDABLE_CACHE_TAGS:
            raise ValueError(
                f"cpu_backup=False is only allowed for discardable cache tags "
                f"{sorted(DISCARDABLE_CACHE_TAGS)} (got tag={tag!r})"
            )
        self._validate_private_handle(handle)
        region = VmmManagedRegion(
            name=name,
            tag=tag,
            handle=handle,
            cpu_backup=bool(cpu_backup),
            owned=bool(owned),
            sleeping=False,
        )
        self._regions[name] = region
        return region

    def allocate_region(
        self,
        name: str,
        *,
        size_bytes: int,
        tag: str = "weights",
        target_va: int = 0,
        cpu_backup: bool = True,
    ) -> VmmManagedRegion:
        self._ensure_operational()
        if not name or name in self._regions:
            raise ValueError(f"region name {name!r} is empty or already registered")
        handle = self._driver.vmm_alloc_and_map_fixed_va(
            device_id=self._device_id,
            size_bytes=int(size_bytes),
            target_va=int(target_va),
        )
        try:
            return self.register_region(
                name,
                handle,
                tag=tag,
                cpu_backup=cpu_backup,
                owned=True,
            )
        except BaseException:
            self._driver.vmm_free(handle)
            raise

    def as_cuda_tensor(self, name: str, shape: tuple[int, ...], dtype: Any) -> Any:
        """Return a zero-copy CUDA tensor backed directly by `name`'s VMM VA."""
        import torch

        region = self._regions[name]
        if region.sleeping or not region.handle.mapped:
            raise RuntimeError(f"region {name!r} is sleeping and not mapped")
        numel = 1
        for dim in shape:
            if dim < 0:
                raise ValueError(f"shape dimensions must be non-negative (got {shape})")
            numel *= int(dim)
        elem_size = int(torch.empty((), dtype=dtype).element_size())
        needed = numel * elem_size
        if needed > region.handle.size_bytes:
            raise ValueError(
                f"requested {needed} bytes exceeds VMM region {name!r} ({region.handle.size_bytes} bytes)"
            )
        raw = torch.as_tensor(
            _RawCudaByteArrayView(region.handle.va_ptr, needed),
            device="cuda",
        )
        return raw.view(dtype).reshape(shape)

    def _select_regions(self, tags: Sequence[str] | None) -> list[VmmManagedRegion]:
        if tags is None:
            return list(self._regions.values())
        allowed = set(tags)
        return [r for r in self._regions.values() if r.tag in allowed]

    def status(self) -> MemorySaverStatus:
        sleeping = tuple(r.name for r in self._regions.values() if r.sleeping)
        awake = tuple(r.name for r in self._regions.values() if not r.sleeping)
        suspended_bytes = sum(
            r.handle.size_bytes for r in self._regions.values() if not r.handle.mapped
        )
        backed_up_bytes = sum(
            r.handle.size_bytes
            for r in self._regions.values()
            if r.backup_payload is not None
        )
        return MemorySaverStatus(
            sleeping_regions=sleeping,
            awake_regions=awake,
            suspended_bytes=suspended_bytes,
            backed_up_bytes=backed_up_bytes,
            faulted=self._faulted,
        )

    def _rollback_to_awake(self, region: VmmManagedRegion, saved: Any) -> None:
        handle = region.handle
        try:
            if handle.mapped and handle.alloc_handle != 0 and not handle.access_pending:
                region.sleeping = False
                region.backup_payload = None
                return
            if handle.alloc_handle != 0 or handle.access_pending:
                self._driver.vmm_suspend(handle)
            self._driver.vmm_resume(handle)
            if saved is not None:
                self._copy_h2d(region, saved)
                self._sync_fn()
            region.sleeping = False
            region.backup_payload = None
        except BaseException as rollback_err:
            self._faulted = True
            region.sleeping = not handle.mapped
            region.backup_payload = saved
            _LOG.warning(
                "VmmMemorySaver.sleep rollback failed for region %r (mapped=%s alloc=%d): %s",
                region.name,
                handle.mapped,
                handle.alloc_handle,
                rollback_err,
            )

    def _rollback_to_sleeping(self, region: VmmManagedRegion, saved: Any) -> None:
        handle = region.handle
        try:
            if handle.mapped or handle.alloc_handle != 0 or handle.access_pending:
                self._driver.vmm_suspend(handle)
            region.sleeping = True
            region.backup_payload = saved
        except BaseException as rollback_err:
            self._faulted = True
            region.sleeping = not handle.mapped
            region.backup_payload = saved
            _LOG.warning(
                "VmmMemorySaver.wake rollback failed for region %r (mapped=%s alloc=%d): %s",
                region.name,
                handle.mapped,
                handle.alloc_handle,
                rollback_err,
            )

    def sleep(
        self,
        *,
        level: int = 1,
        tags: Sequence[str] | None = None,
    ) -> MemorySaverStatus:
        self._ensure_operational()
        if level != 1:
            raise ValueError(
                f"unsupported sleep level {level!r}: only level=1 (CPU-backed suspend/resume) is supported"
            )
        selected = self._select_regions(tags)
        if not selected:
            raise RuntimeError("VmmMemorySaver has no registered VMM regions to sleep")
        targets = [r for r in selected if not r.sleeping]
        if not targets:
            self._release_cache_fn()
            return self.status()

        self._sync_fn()
        backup_map: dict[str, Any] = {}
        for region in targets:
            if region.cpu_backup:
                backup_map[region.name] = self._copy_d2h(region)
        if backup_map:
            self._sync_fn()

        touched: list[tuple[VmmManagedRegion, Any]] = []
        try:
            for region in targets:
                saved = backup_map.get(region.name)
                region.backup_payload = saved
                touched.append((region, saved))
                self._driver.vmm_suspend(region.handle)
                region.sleeping = True
        except BaseException:
            for region, saved in reversed(touched):
                self._rollback_to_awake(region, saved)
            raise

        self._release_cache_fn()
        return self.status()

    def wake(
        self,
        *,
        level: int = 1,
        tags: Sequence[str] | None = None,
    ) -> MemorySaverStatus:
        self._ensure_operational()
        if level != 1:
            raise ValueError(
                f"unsupported wake level {level!r}: only level=1 (CPU-backed suspend/resume) is supported"
            )
        selected = self._select_regions(tags)
        if not selected:
            raise RuntimeError("VmmMemorySaver has no registered VMM regions to wake")
        targets = [r for r in selected if r.sleeping]
        if not targets:
            return self.status()

        touched: list[tuple[VmmManagedRegion, Any]] = []
        try:
            for region in targets:
                saved = region.backup_payload
                touched.append((region, saved))
                va_before = region.handle.va_ptr
                self._driver.vmm_resume(region.handle)
                if region.handle.va_ptr != va_before:
                    raise RuntimeError(
                        f"VMM VA drifted across wake for {region.name!r}: "
                        f"{va_before:#x} != {region.handle.va_ptr:#x}"
                    )
                if saved is not None:
                    self._copy_h2d(region, saved)
            if any(saved is not None for _, saved in touched):
                self._sync_fn()
            for region, _ in touched:
                region.sleeping = False
                region.backup_payload = None
        except BaseException:
            for region, saved in reversed(touched):
                self._rollback_to_sleeping(region, saved)
            raise

        return self.status()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for region in self._regions.values():
            region.backup_payload = None
            if region.owned:
                self._driver.vmm_free(region.handle)
        self._regions.clear()
