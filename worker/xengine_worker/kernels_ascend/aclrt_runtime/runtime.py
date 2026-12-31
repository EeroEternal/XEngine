# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Zero-`aclnn` / zero-`torch_npu` / zero-`HCCL` thin AscendCL (`aclrt`) runtime.

Provides direct `libascendcl.so` / `libxengine_ascend_ops.so` bindings for:
- Device discovery, SoC/core probing, and runtime capability detection
- 512-byte-aligned HBM buffers (`NpuBuffer`) and deterministic slab arenas (`NpuArenaAllocator`)
- Asynchronous streams, events, H2D/D2H/D2D transfers, and `ACLGraph` (`aclmdlRI`) capture/replay
- HCCL-free single-node HCCS P2P IPC key exchange (`FileP2pBootstrap`)
- Pre-compiled AOT operator library (`libxengine_ascend_ops.so`) resolution

Every optional CANN symbol (`aclmdlRICapture*`, `aclrtIpcMem*`, `aclrtGetDeviceInfo`)
is probed dynamically so older production CANN installations degrade gracefully
without requiring host CANN/HDK upgrades or `torch_npu` wheel alignment.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager, suppress
import ctypes
import importlib.util
import json
import os
from pathlib import Path
import re
import time
from typing import Any

import numpy as np

from xengine_worker.kernels_ascend.aclrt_runtime.backends import (
    ACL_MEM_MALLOC_HUGE_FIRST,
    ACL_MEMCPY_HOST_TO_DEVICE,
    ACL_MEMCPY_DEVICE_TO_HOST,
    ACL_MEMCPY_DEVICE_TO_DEVICE,
    ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL,
    XENGINE_RT_CAP_ACLRT,
    XENGINE_RT_CAP_ACLGRAPH,
    XENGINE_RT_CAP_IPC_P2P,
    XENGINE_RT_CAP_DEVICE_INFO,
    XENGINE_RT_CAP_MEM_INFO,
    _HBM_ALIGN_BYTES,
    _DTYPE_NUMPY,
    align_hbm_bytes,
    dtype_itemsize,
    bf16_from_f32,
    f32_from_bf16,
    AscendCapabilities,
    detect_cann_version,
    resolve_aot_ops_library,
    _DirectAclBackend,
    _ShimBackend,
)

class AscendStream:
    """Thin RAII handle over an `aclrtStream`."""

    def __init__(self, runtime: AscendThinRuntime, ptr: int, *, owned: bool = True) -> None:
        self._runtime = runtime
        self.ptr = int(ptr)
        self._owned = bool(owned)

    @property
    def npu_stream(self) -> int:
        return self.ptr

    def synchronize(self) -> None:
        self._runtime._backend.sync_stream(self.ptr)

    def wait_event(self, event: AscendEvent) -> None:
        self._runtime._backend.stream_wait_event(self.ptr, event.ptr)

    def close(self) -> None:
        if self._owned and self.ptr:
            self._runtime._backend.destroy_stream(self.ptr)
            self.ptr = 0

    def __del__(self) -> None:
        with suppress(Exception):
            self.close()


class AscendEvent:
    """Thin RAII handle over an `aclrtEvent`."""

    def __init__(self, runtime: AscendThinRuntime, ptr: int) -> None:
        self._runtime = runtime
        self.ptr = int(ptr)

    def record(self, stream: AscendStream) -> None:
        self._runtime._backend.record_event(self.ptr, stream.ptr)

    def synchronize(self) -> None:
        self._runtime._backend.sync_event(self.ptr)

    def elapsed_ms(self, end_event: AscendEvent) -> float:
        return self._runtime._backend.event_elapsed_ms(self.ptr, end_event.ptr)

    def close(self) -> None:
        if self.ptr:
            self._runtime._backend.destroy_event(self.ptr)
            self.ptr = 0

    def __del__(self) -> None:
        with suppress(Exception):
            self.close()


class AscendGraph:
    """Direct `aclmdlRI` graph handle (captures & replays Ascend C kernels without `torch_npu`)."""

    def __init__(self, runtime: AscendThinRuntime) -> None:
        self._runtime = runtime
        self.ptr: int = 0

    def capture_begin(
        self,
        stream: AscendStream,
        *,
        mode: int = ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL,
    ) -> None:
        if self.ptr:
            self.close()
        self._runtime._backend.graph_capture_begin(stream.ptr, mode)

    def capture_end(self, stream: AscendStream) -> None:
        self.ptr = self._runtime._backend.graph_capture_end(stream.ptr)

    def replay(self, stream: AscendStream) -> None:
        if not self.ptr:
            raise RuntimeError("AscendGraph has not been captured")
        self._runtime._backend.graph_replay(self.ptr, stream.ptr)

    def close(self) -> None:
        if self.ptr:
            self._runtime._backend.graph_destroy(self.ptr)
            self.ptr = 0

    def __del__(self) -> None:
        with suppress(Exception):
            self.close()


class NpuBuffer:
    """Lightweight HBM tensor handle compatible with `xengine` C-ABI Ascend C kernels.

    Exposes `.data_ptr()`, `.shape`, `.numel()`, and `.is_contiguous()` so the same
    kernel launch layer accepts both `torch.Tensor` and standalone `NpuBuffer` handles
    with zero `torch_npu` dependency.
    """

    def __init__(
        self,
        runtime: AscendThinRuntime,
        ptr: int,
        shape: tuple[int, ...],
        dtype_name: str,
        *,
        owned: bool = True,
        parent: Any | None = None,
    ) -> None:
        self._runtime = runtime
        self._ptr = int(ptr)
        self.shape: tuple[int, ...] = tuple(int(d) for d in shape)
        self.dtype_name: str = dtype_name.strip().lower()
        self.itemsize: int = dtype_itemsize(self.dtype_name)
        elems = 1
        for d in self.shape:
            elems *= d
        self._numel = int(elems)
        self.nbytes: int = self._numel * self.itemsize
        self._owned = bool(owned)
        self._parent = parent

    def data_ptr(self) -> int:
        return self._ptr

    def numel(self) -> int:
        return self._numel

    def dim(self) -> int:
        return len(self.shape)

    def is_contiguous(self) -> bool:
        return True

    def view(self, *new_shape: int) -> NpuBuffer:
        dims = list(new_shape)
        neg = [i for i, d in enumerate(dims) if d < 0]
        if len(neg) > 1:
            raise ValueError(f"Only one inferred dimension allowed in view({new_shape})")
        if len(neg) == 1:
            known = 1
            for d in dims:
                if d >= 0:
                    known *= d
            if known == 0 or self._numel % known != 0:
                raise ValueError(f"Cannot view {self.shape} as {new_shape}")
            dims[neg[0]] = self._numel // known
        out_numel = 1
        for d in dims:
            out_numel *= d
        if out_numel != self._numel:
            raise ValueError(f"View element mismatch: {self.shape} vs {tuple(dims)}")
        return NpuBuffer(
            self._runtime,
            self._ptr,
            tuple(dims),
            self.dtype_name,
            owned=False,
            parent=self,
        )

    def slice_rows(self, start: int, end: int) -> NpuBuffer:
        if not self.shape:
            raise ValueError("Cannot slice rows of a 0-D NpuBuffer")
        if start < 0 or end < start or end > self.shape[0]:
            raise IndexError(f"Row slice [{start}:{end}] out of range for shape {self.shape}")
        row_elems = 1
        for d in self.shape[1:]:
            row_elems *= d
        byte_off = start * row_elems * self.itemsize
        new_shape = (end - start, *self.shape[1:])
        return NpuBuffer(
            self._runtime,
            self._ptr + byte_off,
            new_shape,
            self.dtype_name,
            owned=False,
            parent=self,
        )

    def zero_(self, stream: AscendStream | None = None) -> NpuBuffer:
        if self.nbytes > 0:
            if stream is not None:
                self._runtime._backend.memset_async(self._ptr, 0, self.nbytes, stream.ptr)
            else:
                self._runtime._backend.memset_async(self._ptr, 0, self.nbytes, 0)
        return self

    def copy_from_bytes(self, raw: bytes | bytearray, *, stream: AscendStream | None = None) -> None:
        if len(raw) != self.nbytes:
            raise ValueError(f"Byte length mismatch: got {len(raw)}, expected {self.nbytes}")
        if self.nbytes == 0:
            return
        buf = (ctypes.c_char * self.nbytes).from_buffer_copy(raw)
        src_addr = ctypes.addressof(buf)
        if stream is not None:
            self._runtime._backend.memcpy_async(
                self._ptr, src_addr, self.nbytes, ACL_MEMCPY_HOST_TO_DEVICE, stream.ptr
            )
            stream.synchronize()
        else:
            self._runtime._backend.memcpy(self._ptr, src_addr, self.nbytes, ACL_MEMCPY_HOST_TO_DEVICE)

    def to_bytes(self, *, stream: AscendStream | None = None) -> bytes:
        if self.nbytes == 0:
            return b""
        buf = ctypes.create_string_buffer(self.nbytes)
        dst_addr = ctypes.addressof(buf)
        if stream is not None:
            self._runtime._backend.memcpy_async(
                dst_addr, self._ptr, self.nbytes, ACL_MEMCPY_DEVICE_TO_HOST, stream.ptr
            )
            stream.synchronize()
        else:
            self._runtime._backend.memcpy(dst_addr, self._ptr, self.nbytes, ACL_MEMCPY_DEVICE_TO_HOST)
        return bytes(buf.raw)

    def copy_from_numpy(self, arr: np.ndarray, *, stream: AscendStream | None = None) -> None:
        if self.dtype_name in ("bf16", "bfloat16") and arr.dtype != np.uint16:
            host = bf16_from_f32(arr)
        else:
            host = np.ascontiguousarray(arr, dtype=_DTYPE_NUMPY[self.dtype_name])
        if host.nbytes != self.nbytes:
            raise ValueError(
                f"NumPy byte size mismatch: got {host.nbytes} (shape={host.shape}, dtype={host.dtype}), "
                f"expected {self.nbytes} (shape={self.shape}, dtype={self.dtype_name})"
            )
        if self.nbytes == 0:
            return
        src_addr = int(host.ctypes.data)
        if stream is not None:
            self._runtime._backend.memcpy_async(
                self._ptr, src_addr, self.nbytes, ACL_MEMCPY_HOST_TO_DEVICE, stream.ptr
            )
            stream.synchronize()
        else:
            self._runtime._backend.memcpy(self._ptr, src_addr, self.nbytes, ACL_MEMCPY_HOST_TO_DEVICE)

    def to_numpy(
        self,
        *,
        as_float32: bool = False,
        stream: AscendStream | None = None,
    ) -> np.ndarray:
        raw = self.to_bytes(stream=stream)
        arr = np.frombuffer(raw, dtype=_DTYPE_NUMPY[self.dtype_name]).reshape(self.shape).copy()
        if as_float32 and self.dtype_name in ("bf16", "bfloat16"):
            return f32_from_bf16(arr)
        return arr

    def copy_from_buffer(self, src: NpuBuffer, *, stream: AscendStream | None = None) -> None:
        if src.nbytes != self.nbytes:
            raise ValueError(f"Buffer size mismatch: dst={self.nbytes} src={src.nbytes}")
        if self.nbytes == 0:
            return
        if stream is not None:
            self._runtime._backend.memcpy_async(
                self._ptr, src._ptr, self.nbytes, ACL_MEMCPY_DEVICE_TO_DEVICE, stream.ptr
            )
        else:
            self._runtime._backend.memcpy(
                self._ptr, src._ptr, self.nbytes, ACL_MEMCPY_DEVICE_TO_DEVICE
            )

    def close(self) -> None:
        if self._owned and self._ptr:
            self._runtime._backend.free(self._ptr)
            self._ptr = 0

    def __del__(self) -> None:
        with suppress(Exception):
            self.close()


class NpuArenaAllocator:
    """512B-aligned deterministic HBM slab arena (zero per-step `aclrtMalloc`)."""

    def __init__(
        self,
        runtime: AscendThinRuntime,
        *,
        capacity_bytes: int,
        alignment: int = _HBM_ALIGN_BYTES,
    ) -> None:
        self._runtime = runtime
        self.alignment = int(alignment)
        self.capacity_bytes = align_hbm_bytes(capacity_bytes, self.alignment)
        self._base_ptr = runtime._backend.malloc(self.capacity_bytes, ACL_MEM_MALLOC_HUGE_FIRST)
        self._offset = 0

    @property
    def used_bytes(self) -> int:
        return self._offset

    @property
    def free_bytes(self) -> int:
        return self.capacity_bytes - self._offset

    def alloc(self, shape: tuple[int, ...], dtype_name: str) -> NpuBuffer:
        itemsize = dtype_itemsize(dtype_name)
        elems = 1
        for d in shape:
            elems *= int(d)
        raw_bytes = elems * itemsize
        aligned = align_hbm_bytes(raw_bytes, self.alignment)
        if self._offset + aligned > self.capacity_bytes:
            raise MemoryError(
                f"NpuArenaAllocator exhausted: need {aligned}B, free {self.free_bytes}B "
                f"(capacity={self.capacity_bytes}B)"
            )
        ptr = self._base_ptr + self._offset
        self._offset += aligned
        return NpuBuffer(
            self._runtime,
            ptr,
            shape,
            dtype_name,
            owned=False,
            parent=self,
        )

    def reset(self) -> None:
        self._offset = 0

    def close(self) -> None:
        if self._base_ptr:
            self._runtime._backend.free(self._base_ptr)
            self._base_ptr = 0
            self._offset = 0

    def __del__(self) -> None:
        with suppress(Exception):
            self.close()


class FileP2pBootstrap:
    """HCCL-free atomic filesystem store for single-node HCCS P2P IPC key exchange.

    Eliminates the startup `dist.all_gather_object(..., group=hccl_group)` dependency
    so multi-die Atlas A3 workers can initialize direct HCCS P2P symmetric memory
    without loading `libhccl.so`.
    """

    def __init__(
        self,
        store_dir: Path | str,
        *,
        rank: int,
        world_size: int,
        namespace: str = "default",
        timeout_sec: float = 120.0,
    ) -> None:
        self.root = Path(store_dir)
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.namespace = re.sub(r"[^A-Za-z0-9_.-]+", "_", namespace)
        self.timeout_sec = float(timeout_sec)
        self.root.mkdir(parents=True, exist_ok=True)
        self._round = 0

    def all_gather_json(self, tag: str, payload: Any) -> list[Any]:
        """Atomically publish this rank's JSON-serializable payload and wait for all peers."""
        safe_tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", tag)
        round_id = self._round
        self._round += 1
        prefix = f"{self.namespace}_{safe_tag}_r{round_id}"
        my_file = self.root / f"{prefix}_rank{self.rank}.json"
        tmp_file = self.root / f".{prefix}_rank{self.rank}.{os.getpid()}.tmp"
        encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        tmp_file.write_bytes(encoded)
        os.replace(tmp_file, my_file)

        deadline = time.monotonic() + self.timeout_sec
        out: list[Any] = [None] * self.world_size
        pending = set(range(self.world_size))
        while pending:
            for r in list(pending):
                peer_file = self.root / f"{prefix}_rank{r}.json"
                if peer_file.is_file():
                    raw = peer_file.read_bytes()
                    out[r] = json.loads(raw.decode("utf-8"))
                    pending.remove(r)
            if pending:
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        f"FileP2pBootstrap({prefix}) timed out waiting for ranks {sorted(pending)}"
                    )
                time.sleep(0.005)
        return out

    def barrier(self, tag: str = "barrier") -> None:
        self.all_gather_json(tag, {"rank": self.rank})


class AscendThinRuntime:
    """Standalone AscendCL (`aclrt` + `aclmdlRI` + HCCS IPC) runtime with zero `torch_npu`."""

    def __init__(
        self,
        device_id: int = 0,
        *,
        ops_lib: ctypes.CDLL | None = None,
        ops_lib_path: Path | str | None = None,
    ) -> None:
        self.device_id = int(device_id)
        self._ops_lib: ctypes.CDLL | None = None
        self._backend: _ShimBackend | _DirectAclBackend

        if ops_lib is not None and hasattr(ops_lib, "xengine_rt_probe_caps"):
            self._ops_lib = ops_lib
            self._backend = _ShimBackend(ops_lib)
        elif ops_lib_path is not None:
            loaded = ctypes.CDLL(str(ops_lib_path))
            self._ops_lib = loaded
            if hasattr(loaded, "xengine_rt_probe_caps"):
                self._backend = _ShimBackend(loaded)
            else:
                self._backend = _DirectAclBackend(ctypes.CDLL("libascendcl.so"))
        else:
            self._backend = _DirectAclBackend(ctypes.CDLL("libascendcl.so"))

        self._backend.init()
        self._backend.set_device(self.device_id)
        self._default_stream = AscendStream(self, self._backend.create_stream(), owned=True)
        self._closed = False

    @property
    def default_stream(self) -> AscendStream:
        return self._default_stream

    @property
    def ops_lib(self) -> ctypes.CDLL | None:
        return self._ops_lib

    @property
    def caps_mask(self) -> int:
        return self._backend.probe_caps()

    @property
    def has_aclgraph(self) -> bool:
        return bool(self.caps_mask & XENGINE_RT_CAP_ACLGRAPH)

    @property
    def has_ipc_p2p(self) -> bool:
        return bool(self.caps_mask & XENGINE_RT_CAP_IPC_P2P)

    def device_count(self) -> int:
        return self._backend.get_device_count()

    def soc_name(self) -> str:
        return self._backend.get_soc_name()

    def core_counts(self) -> tuple[int, int]:
        return self._backend.get_core_counts(self.device_id)

    def mem_info(self) -> tuple[int, int]:
        return self._backend.get_mem_info()

    def create_stream(self) -> AscendStream:
        return AscendStream(self, self._backend.create_stream(), owned=True)

    def create_event(self) -> AscendEvent:
        return AscendEvent(self, self._backend.create_event())

    def synchronize(self, stream: AscendStream | None = None) -> None:
        target = self._default_stream if stream is None else stream
        target.synchronize()

    def alloc(
        self,
        shape: tuple[int, ...],
        dtype_name: str,
        *,
        zero: bool = False,
        stream: AscendStream | None = None,
    ) -> NpuBuffer:
        itemsize = dtype_itemsize(dtype_name)
        elems = 1
        for d in shape:
            elems *= int(d)
        alloc_bytes = align_hbm_bytes(elems * itemsize)
        ptr = self._backend.malloc(alloc_bytes, ACL_MEM_MALLOC_HUGE_FIRST)
        buf = NpuBuffer(self, ptr, shape, dtype_name, owned=True)
        if zero and buf.nbytes > 0:
            buf.zero_(stream=stream or self._default_stream)
        return buf

    def from_numpy(
        self,
        arr: np.ndarray,
        *,
        dtype_name: str | None = None,
        stream: AscendStream | None = None,
    ) -> NpuBuffer:
        if dtype_name is None:
            dtype_name = str(arr.dtype)
        buf = self.alloc(tuple(int(d) for d in arr.shape), dtype_name)
        buf.copy_from_numpy(arr, stream=stream or self._default_stream)
        return buf

    def create_arena(self, capacity_bytes: int) -> NpuArenaAllocator:
        return NpuArenaAllocator(self, capacity_bytes=capacity_bytes)

    @contextmanager
    def capture_graph(
        self,
        stream: AscendStream | None = None,
        *,
        mode: int = ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL,
    ) -> Iterator[AscendGraph]:
        target = self._default_stream if stream is None else stream
        graph = AscendGraph(self)
        graph.capture_begin(target, mode=mode)
        try:
            yield graph
        except Exception:
            with suppress(Exception):
                graph.capture_end(target)
                graph.close()
            raise
        graph.capture_end(target)

    def can_access_peer(self, peer_dev_id: int) -> bool:
        return self._backend.can_access_peer(self.device_id, peer_dev_id)

    def enable_peer_access(self, peer_dev_id: int) -> int:
        return self._backend.enable_peer_access(peer_dev_id)

    def ipc_export(self, ptr: int, nbytes: int) -> bytes:
        return self._backend.ipc_export(ptr, nbytes)

    def ipc_import(self, key: bytes) -> int:
        return self._backend.ipc_import(key)

    def ipc_close(self, key: bytes) -> None:
        self._backend.ipc_close(key)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with suppress(Exception):
            self._default_stream.close()
        with suppress(Exception):
            self._backend.finalize()

    def __enter__(self) -> AscendThinRuntime:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        with suppress(Exception):
            self.close()


def probe_ascend_capabilities(
    *,
    aot_ops_lib: str = "",
    device_id: int = 0,
) -> AscendCapabilities:
    """Probe Ascend runtime, CANN version, ACLGraph, HCCS IPC, and optional `torch_npu`/`MegaMoE`."""
    cann_ver = detect_cann_version()
    has_torch_npu = importlib.util.find_spec("torch_npu") is not None
    has_mega_moe = importlib.util.find_spec("cann_ops_transformer") is not None

    soc = ""
    dev_cnt = 0
    aic = 0
    aiv = 0
    caps = 0
    available = False
    resolved_so: Path | None = None

    with suppress(Exception):
        resolved_so = resolve_aot_ops_library(
            explicit_path=aot_ops_lib,
            cann_version=cann_ver,
        )

    try:
        backend: _ShimBackend | _DirectAclBackend
        if resolved_so is not None:
            lib = ctypes.CDLL(str(resolved_so))
            if hasattr(lib, "xengine_rt_probe_caps"):
                backend = _ShimBackend(lib)
            else:
                backend = _DirectAclBackend(ctypes.CDLL("libascendcl.so"))
        else:
            backend = _DirectAclBackend(ctypes.CDLL("libascendcl.so"))

        caps = backend.probe_caps()
        if caps & XENGINE_RT_CAP_ACLRT:
            backend.init()
            try:
                dev_cnt = backend.get_device_count()
                if dev_cnt > 0:
                    backend.set_device(device_id)
                    soc = backend.get_soc_name()
                    aic, aiv = backend.get_core_counts(device_id)
                    available = True
            finally:
                backend.finalize()
    except Exception:
        available = False

    if resolved_so is None and soc:
        with suppress(Exception):
            resolved_so = resolve_aot_ops_library(
                explicit_path=aot_ops_lib,
                soc_version=soc,
                cann_version=cann_ver,
            )

    return AscendCapabilities(
        available=available,
        soc_version=soc,
        cann_version=cann_ver,
        device_count=dev_cnt,
        aic_cores=aic,
        aiv_cores=aiv,
        has_aclgraph=bool(caps & XENGINE_RT_CAP_ACLGRAPH),
        has_ipc_p2p=bool(caps & XENGINE_RT_CAP_IPC_P2P),
        has_device_info=bool(caps & XENGINE_RT_CAP_DEVICE_INFO),
        has_mem_info=bool(caps & XENGINE_RT_CAP_MEM_INFO),
        has_torch_npu=has_torch_npu,
        has_cann_mega_moe=has_mega_moe,
        aot_ops_path=str(resolved_so) if resolved_so is not None else "",
    )
