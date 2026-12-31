# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

import ctypes
import sys
from pathlib import Path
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
    weights = saver.allocate_region("weights", size_bytes=4 << 20, tag="weights", cpu_backup=True)
    kv = saver.allocate_region("kv_cache", size_bytes=2 << 20, tag="kv_cache", cpu_backup=False)
    device_mem[weights.handle.va_ptr] = b"weights-v1"
    device_mem[kv.handle.va_ptr] = b"kv-ephemeral"
    w_va = weights.handle.va_ptr
    kv_va = kv.handle.va_ptr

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

    # Level 2 sleep drops CPU backup cleanly.
    st_sleep2 = saver.sleep(level=2)
    assert st_sleep2.is_sleeping
    assert st_sleep2.backed_up_bytes == 0
    saver.wake(level=2)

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
    # First region must have been resumed and restored during rollback.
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

    saver.close()
    saver.close()
    assert sync_count >= 3


def test_runtime_loop_sleep_and_wake_opcodes() -> None:
    from xengine_worker.runtime_loop import OPCODE_SLEEP, OPCODE_WAKE

    assert OPCODE_SLEEP == 7
    assert OPCODE_WAKE == 8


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
            weights = saver.as_cuda_tensor("weights_block", (weights_reg.handle.size_bytes // 4,), torch.int32)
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
                # Ordinary PyTorch caching allocator must hold zero extra segments after sleep.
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
