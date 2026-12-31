# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import ctypes
from pathlib import Path
import sys
from typing import Any

import pytest

try:
    import torch
except ImportError:
    torch = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from xengine_worker.cuda_driver import (
    CUDA_ERROR_NOT_SUPPORTED,
    CUDA_SUCCESS,
    CudaDriverGuard,
    VmmAllocationHandle,
)
from xengine_worker.memory_saver import VmmManagedRegion, VmmMemorySaver


class _FakeFunc:
    def __init__(self, fn) -> None:
        self._fn = fn
        self.argtypes: list[Any] = []
        self.restype: Any = ctypes.c_int

    def __call__(self, *args: Any) -> int:
        return int(self._fn(*args))


class _FakeVmmDriverLibs:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...]]] = []
        self._next_handle = 100
        self._next_va = 0x7000_0000_0000
        self.granularity = 2 << 20

        class _Lib:
            pass

        self.cdll = _Lib()
        self.pydll = _Lib()
        self.cdll.cuMemGetAllocationGranularity = _FakeFunc(self._gran)
        self.cdll.cuMemCreate = _FakeFunc(self._create)
        self.cdll.cuMemRelease = _FakeFunc(self._release)
        self.cdll.cuMemAddressReserve = _FakeFunc(self._reserve)
        self.cdll.cuMemAddressFree = _FakeFunc(self._addr_free)
        self.cdll.cuMemMap = _FakeFunc(self._map)
        self.cdll.cuMemUnmap = _FakeFunc(self._unmap)
        self.cdll.cuMemSetAccess = _FakeFunc(self._set_access)

    def _gran(self, out_size, _prop, _option) -> int:
        out_size._obj.value = self.granularity
        self.calls.append(("cuMemGetAllocationGranularity", (self.granularity,)))
        return CUDA_SUCCESS

    def _create(self, out_handle, size, _prop, _flags) -> int:
        self._next_handle += 1
        out_handle._obj.value = self._next_handle
        self.calls.append(("cuMemCreate", (self._next_handle, int(size))))
        return CUDA_SUCCESS

    def _release(self, handle) -> int:
        self.calls.append(("cuMemRelease", (int(handle),)))
        return CUDA_SUCCESS

    def _reserve(self, out_va, size, _align, target_va, _flags) -> int:
        va = int(target_va) if int(target_va) != 0 else self._next_va
        self._next_va += max(int(size), self.granularity)
        out_va._obj.value = va
        self.calls.append(("cuMemAddressReserve", (va, int(size))))
        return CUDA_SUCCESS

    def _addr_free(self, va, size) -> int:
        self.calls.append(("cuMemAddressFree", (int(va), int(size))))
        return CUDA_SUCCESS

    def _map(self, va, size, _offset, handle, _flags) -> int:
        self.calls.append(("cuMemMap", (int(va), int(size), int(handle))))
        return CUDA_SUCCESS

    def _unmap(self, va, size) -> int:
        self.calls.append(("cuMemUnmap", (int(va), int(size))))
        return CUDA_SUCCESS

    def _set_access(self, va, size, _descs, count) -> int:
        self.calls.append(("cuMemSetAccess", (int(va), int(size), int(count))))
        return CUDA_SUCCESS


def test_vmm_memory_saver_sleep_wake_backup_and_rollback() -> None:
    libs = _FakeVmmDriverLibs()
    driver = CudaDriverGuard(libs.cdll, libs.pydll)

    device_mem: dict[int, bytes] = {}
    sync_count = 0
    empty_cache_count = 0

    def _copy_d2h(region: VmmManagedRegion) -> bytes:
        return device_mem[region.handle.va_ptr]

    def _copy_h2d(region: VmmManagedRegion, payload: bytes) -> None:
        device_mem[region.handle.va_ptr] = payload

    def _sync() -> None:
        nonlocal sync_count
        sync_count += 1

    def _empty_cache() -> None:
        nonlocal empty_cache_count
        empty_cache_count += 1

    saver = VmmMemorySaver(
        driver,
        device_id=0,
        copy_d2h=_copy_d2h,
        copy_h2d=_copy_h2d,
        sync_fn=_sync,
        release_cache_fn=_empty_cache,
    )
    # Empty saver must fail closed (never report success).
    with pytest.raises(RuntimeError, match="no registered VMM regions"):
        saver.sleep(level=1)
    with pytest.raises(RuntimeError, match="no registered VMM regions"):
        saver.wake(level=1)

    weights = saver.allocate_region("weights", size_bytes=4 << 20, tag="weights", cpu_backup=True)
    kv = saver.allocate_region("kv_cache", size_bytes=2 << 20, tag="kv_cache", cpu_backup=False)
    device_mem[weights.handle.va_ptr] = b"weights-v1"
    device_mem[kv.handle.va_ptr] = b"kv-ephemeral"
    w_va = weights.handle.va_ptr
    kv_va = kv.handle.va_ptr

    # Level 2 is explicitly rejected without a verified reload hook.
    with pytest.raises(ValueError, match="only level=1"):
        saver.sleep(level=2)
    with pytest.raises(ValueError, match="only level=1"):
        saver.wake(level=2)

    # Level 1 sleep: backs up weights, discards kv_cache, releases ordinary cache.
    st_sleep = saver.sleep(level=1)
    assert st_sleep.is_sleeping
    assert st_sleep.sleeping_regions == ("weights", "kv_cache")
    assert st_sleep.suspended_bytes == (6 << 20)
    assert st_sleep.backed_up_bytes == (4 << 20)
    assert empty_cache_count == 1
    assert not weights.handle.mapped and not kv.handle.mapped

    # Mutate simulated HBM backing while suspended; wake must restore weights and keep exact VAs.
    device_mem[w_va] = b"zeroed"
    device_mem[kv_va] = b"zeroed"
    st_wake = saver.wake(level=1)
    assert not st_wake.is_sleeping
    assert st_wake.awake_regions == ("weights", "kv_cache")
    assert st_wake.backed_up_bytes == 0
    assert weights.handle.va_ptr == w_va
    assert kv.handle.va_ptr == kv_va
    assert device_mem[w_va] == b"weights-v1"
    assert device_mem[kv_va] == b"zeroed"

    # Partial-failure rollback on suspend: fail the second region's cuMemUnmap.
    unmap_calls = 0
    orig_unmap = driver._cu_mem_unmap

    def _fail_second_unmap(va, size) -> int:
        nonlocal unmap_calls
        unmap_calls += 1
        if unmap_calls == 2:
            return CUDA_ERROR_NOT_SUPPORTED
        return int(orig_unmap(va, size))

    driver._cu_mem_unmap = _FakeFunc(_fail_second_unmap)
    with pytest.raises(RuntimeError, match="cuMemUnmap"):
        saver.sleep(level=1)
    assert not saver.faulted
    assert not weights.sleeping and weights.handle.mapped
    assert not kv.sleeping and kv.handle.mapped
    assert device_mem[w_va] == b"weights-v1"
    driver._cu_mem_unmap = orig_unmap

    # Shared/exported handles are rejected.
    shared = VmmAllocationHandle(
        va_ptr=0x8000_0000_0000,
        size_bytes=2 << 20,
        granularity_bytes=2 << 20,
        alloc_handle=999,
        device_id=0,
        exact_va_honored=True,
        exported_fd=5,
        peer_device_ids=(1,),
    )
    with pytest.raises(ValueError, match="private"):
        saver.register_region("shared", shared)

    # Non-discardable tag ("weights") must reject cpu_backup=False.
    with pytest.raises(ValueError, match="discardable cache tags"):
        saver.allocate_region("w_nobackup", size_bytes=2 << 20, tag="weights", cpu_backup=False)

    # Abnormal initial handles (unmapped / missing alloc_handle / access_pending) must be rejected.
    unmapped = VmmAllocationHandle(
        va_ptr=0x8100_0000_0000,
        size_bytes=2 << 20,
        granularity_bytes=2 << 20,
        alloc_handle=0,
        device_id=0,
        exact_va_honored=True,
        mapped=False,
    )
    with pytest.raises(ValueError, match="active mapped VMM allocation"):
        saver.register_region("unmapped", unmapped)

    pending_handle = VmmAllocationHandle(
        va_ptr=0x8200_0000_0000,
        size_bytes=2 << 20,
        granularity_bytes=2 << 20,
        alloc_handle=123,
        device_id=0,
        exact_va_honored=True,
        mapped=True,
        access_pending=True,
    )
    with pytest.raises(ValueError, match="active mapped VMM allocation"):
        saver.register_region("pending", pending_handle)

    saver.close()
    saver.close()
    assert sync_count >= 3


def test_vmm_memory_saver_rollback_when_release_fails_after_unmap_and_copy_h2d_fails_after_resume() -> (
    None
):
    # Case 1: cuMemUnmap succeeds, then cuMemRelease returns 801 -> rollback cannot
    # release the leaked handle and must explicitly fault while keeping backup and
    # reflecting the actual unmapped state (never reporting awake while mapped=False).
    libs1 = _FakeVmmDriverLibs()
    driver1 = CudaDriverGuard(libs1.cdll, libs1.pydll)
    mem1: dict[int, bytes] = {}
    saver1 = VmmMemorySaver(
        driver1,
        device_id=0,
        copy_d2h=lambda r: mem1[r.handle.va_ptr],
        copy_h2d=lambda r, p: mem1.__setitem__(r.handle.va_ptr, p),
        sync_fn=lambda: None,
        release_cache_fn=lambda: None,
    )
    w1 = saver1.allocate_region("w", size_bytes=2 << 20, tag="weights", cpu_backup=True)
    mem1[w1.handle.va_ptr] = b"live-weights"
    driver1._cu_mem_release = _FakeFunc(lambda _h: CUDA_ERROR_NOT_SUPPORTED)
    with pytest.raises(RuntimeError, match="cuMemRelease"):
        saver1.sleep(level=1)
    st1 = saver1.status()
    assert saver1.faulted is True
    assert st1.faulted is True
    assert not w1.handle.mapped
    assert st1.awake_regions == ()
    assert st1.sleeping_regions == ("w",)
    assert w1.backup_payload == b"live-weights"
    with pytest.raises(RuntimeError, match="faulted"):
        saver1.wake(level=1)
    driver1._cu_mem_release = libs1.cdll.cuMemRelease
    saver1.close()

    # Case 2: vmm_resume succeeds, then copy_h2d raises -> rollback must re-suspend
    # the resumed region so mapped=False, alloc_handle=0, suspended_bytes matches,
    # backup_payload is preserved, and a subsequent retry succeeds cleanly.
    libs2 = _FakeVmmDriverLibs()
    driver2 = CudaDriverGuard(libs2.cdll, libs2.pydll)
    mem2: dict[int, bytes] = {}
    fail_h2d = True

    def _flaky_h2d(region: VmmManagedRegion, payload: bytes) -> None:
        if fail_h2d:
            raise RuntimeError("simulated H2D failure")
        mem2[region.handle.va_ptr] = payload

    saver2 = VmmMemorySaver(
        driver2,
        device_id=0,
        copy_d2h=lambda r: mem2[r.handle.va_ptr],
        copy_h2d=_flaky_h2d,
        sync_fn=lambda: None,
        release_cache_fn=lambda: None,
    )
    w2 = saver2.allocate_region("w", size_bytes=2 << 20, tag="weights", cpu_backup=True)
    mem2[w2.handle.va_ptr] = b"weights-v2"
    saver2.sleep(level=1)
    mem2[w2.handle.va_ptr] = b"wiped"

    with pytest.raises(RuntimeError, match="simulated H2D failure"):
        saver2.wake(level=1)
    st2 = saver2.status()
    assert not saver2.faulted
    assert not w2.handle.mapped and w2.handle.alloc_handle == 0
    assert w2.sleeping is True
    assert w2.backup_payload == b"weights-v2"
    assert st2.suspended_bytes == (2 << 20)
    assert st2.backed_up_bytes == (2 << 20)

    fail_h2d = False
    st2_ok = saver2.wake(level=1)
    assert not st2_ok.is_sleeping
    assert w2.handle.mapped
    assert mem2[w2.handle.va_ptr] == b"weights-v2"
    saver2.close()


def test_runtime_loop_sleep_and_wake_opcodes_and_capability_check() -> None:
    from xengine_worker.runtime_loop import OPCODE_SLEEP, OPCODE_WAKE, _runner_supports_sleep

    assert OPCODE_SLEEP == 7
    assert OPCODE_WAKE == 8

    class _NoSleepRunner:
        pass

    class _EmptySaverRunner:
        def __init__(self) -> None:
            libs = _FakeVmmDriverLibs()
            self.memory_saver = VmmMemorySaver(
                CudaDriverGuard(libs.cdll, libs.pydll),
                sync_fn=lambda: None,
                release_cache_fn=lambda: None,
            )

    class _PopulatedSaverRunner(_EmptySaverRunner):
        def __init__(self) -> None:
            super().__init__()
            self.memory_saver.allocate_region("w", size_bytes=2 << 20)

    assert not _runner_supports_sleep(_NoSleepRunner())
    assert not _runner_supports_sleep(_EmptySaverRunner())
    populated = _PopulatedSaverRunner()
    assert _runner_supports_sleep(populated)
    populated.memory_saver.close()


@pytest.mark.skipif(
    torch is None or not torch.cuda.is_available() or not torch.version.cuda,
    reason="requires CUDA",
)
def test_vmm_memory_saver_cuda_graph_replay_and_zero_caching_allocator_overhead() -> None:
    from xengine_worker.cuda_driver import load_cuda_driver

    torch.cuda.init()
    device = torch.cuda.current_device()
    stream = torch.cuda.Stream()
    driver = load_cuda_driver()
    assert driver is not None and driver.has_vmm_ops

    torch.cuda.empty_cache()
    baseline_reserved = torch.cuda.memory_reserved(device)

    saver = VmmMemorySaver(driver, device_id=device)
    try:
        weights_reg = saver.allocate_region(
            "weights_block", size_bytes=32 << 20, tag="weights", cpu_backup=True
        )
        kv_reg = saver.allocate_region(
            "kv_block", size_bytes=16 << 20, tag="kv_cache", cpu_backup=False
        )
        with torch.cuda.stream(stream):
            weights = saver.as_cuda_tensor(
                "weights_block", (weights_reg.handle.size_bytes // 4,), torch.int32
            )
            kv = saver.as_cuda_tensor("kv_block", (kv_reg.handle.size_bytes // 4,), torch.int32)
            assert weights.data_ptr() == weights_reg.handle.va_ptr
            assert kv.data_ptr() == kv_reg.handle.va_ptr
            weights.fill_(10)
            kv.fill_(7)
            stream.synchronize()

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                weights.add_(1)
                kv.add_(2)

            for expected_w in (11, 12):
                st_s = saver.sleep(level=1)
                assert st_s.is_sleeping
                assert torch.cuda.memory_reserved(device) <= baseline_reserved
                st_w = saver.wake(level=1)
                assert not st_w.is_sleeping
                assert weights.data_ptr() == weights_reg.handle.va_ptr
                assert kv.data_ptr() == kv_reg.handle.va_ptr
                graph.replay()
                stream.synchronize()
                assert (weights.cpu() == expected_w).all()

            del graph, weights, kv
    finally:
        stream.synchronize()
        saver.close()
