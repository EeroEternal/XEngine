# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Private-VA CUDA VMM Memory Saver (`StepOpcode::Sleep` / `StepOpcode::Wake`).

Releases physical HBM backing private VMM regions while keeping each region's
reserved virtual address (VA) intact so captured CUDA Graphs remain valid after
wake without re-capture. Control-plane only; never invoked on the decode hot path.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from xengine_worker.cuda_driver import CudaDriverGuard, VmmAllocationHandle

_LOG = logging.getLogger(__name__)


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
    """Coordinates VMM `sleep()` / `wake()` across named private-VA regions."""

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

    def _validate_private_handle(self, handle: VmmAllocationHandle) -> None:
        if handle.closed or handle.exported_fd >= 0 or handle.peer_device_ids:
            raise ValueError("VmmMemorySaver requires an open private VMM allocation")

    def register_region(
        self,
        name: str,
        handle: VmmAllocationHandle,
        *,
        tag: str = "weights",
        cpu_backup: bool = True,
        owned: bool = False,
    ) -> VmmManagedRegion:
        if self._closed:
            raise RuntimeError("VmmMemorySaver is closed")
        if not name or name in self._regions:
            raise ValueError(f"region name {name!r} is empty or already registered")
        self._validate_private_handle(handle)
        region = VmmManagedRegion(
            name=name,
            tag=tag,
            handle=handle,
            cpu_backup=bool(cpu_backup),
            owned=bool(owned),
            sleeping=not handle.mapped,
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
        if self._closed:
            raise RuntimeError("VmmMemorySaver is closed")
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
        suspended_bytes = sum(r.handle.size_bytes for r in self._regions.values() if r.sleeping)
        backed_up_bytes = sum(
            r.handle.size_bytes
            for r in self._regions.values()
            if r.sleeping and r.backup_payload is not None
        )
        return MemorySaverStatus(
            sleeping_regions=sleeping,
            awake_regions=awake,
            suspended_bytes=suspended_bytes,
            backed_up_bytes=backed_up_bytes,
        )

    def sleep(
        self,
        *,
        level: int = 1,
        tags: Sequence[str] | None = None,
    ) -> MemorySaverStatus:
        if self._closed:
            raise RuntimeError("VmmMemorySaver is closed")
        if level not in (1, 2):
            raise ValueError(f"unsupported sleep level {level!r} (expected 1 or 2)")
        targets = [r for r in self._select_regions(tags) if not r.sleeping]
        if not targets:
            self._release_cache_fn()
            return self.status()

        self._sync_fn()
        staged_backups: list[tuple[VmmManagedRegion, Any]] = []
        if level == 1:
            for region in targets:
                if region.cpu_backup:
                    staged_backups.append((region, self._copy_d2h(region)))
            if staged_backups:
                self._sync_fn()

        backup_map = {region.name: payload for region, payload in staged_backups}
        suspended: list[VmmManagedRegion] = []
        try:
            for region in targets:
                self._driver.vmm_suspend(region.handle)
                region.sleeping = True
                region.backup_payload = backup_map.get(region.name) if level == 1 else None
                suspended.append(region)
        except BaseException:
            for region in reversed(suspended):
                try:
                    self._driver.vmm_resume(region.handle)
                    if region.backup_payload is not None:
                        self._copy_h2d(region, region.backup_payload)
                        self._sync_fn()
                    region.sleeping = False
                    region.backup_payload = None
                except BaseException as rollback_err:
                    _LOG.warning(
                        "VmmMemorySaver.sleep rollback failed for region %r: %s",
                        region.name,
                        rollback_err,
                    )
            raise

        self._release_cache_fn()
        return self.status()

    def wake(
        self,
        *,
        level: int = 1,
        tags: Sequence[str] | None = None,
    ) -> MemorySaverStatus:
        if self._closed:
            raise RuntimeError("VmmMemorySaver is closed")
        if level not in (1, 2):
            raise ValueError(f"unsupported wake level {level!r} (expected 1 or 2)")
        targets = [r for r in self._select_regions(tags) if r.sleeping]
        if not targets:
            return self.status()

        resumed: list[tuple[VmmManagedRegion, Any]] = []
        try:
            for region in targets:
                va_before = region.handle.va_ptr
                self._driver.vmm_resume(region.handle)
                if region.handle.va_ptr != va_before:
                    raise RuntimeError(
                        f"VMM VA drifted across wake for {region.name!r}: "
                        f"{va_before:#x} != {region.handle.va_ptr:#x}"
                    )
                saved = region.backup_payload
                if saved is not None:
                    self._copy_h2d(region, saved)
                resumed.append((region, saved))
            if any(saved is not None for _, saved in resumed):
                self._sync_fn()
            for region, _ in resumed:
                region.sleeping = False
                region.backup_payload = None
        except BaseException:
            for region, saved in reversed(resumed):
                try:
                    self._driver.vmm_suspend(region.handle)
                    region.sleeping = True
                    region.backup_payload = saved
                except BaseException as rollback_err:
                    _LOG.warning(
                        "VmmMemorySaver.wake rollback failed for region %r: %s",
                        region.name,
                        rollback_err,
                    )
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
