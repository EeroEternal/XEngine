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

from contextlib import suppress
import ctypes
from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
import re
from typing import Any

import numpy as np

ACL_SUCCESS = 0
ACL_ERROR_REPEAT_INITIALIZE = 100002

ACL_MEM_MALLOC_HUGE_FIRST = 0
ACL_MEM_MALLOC_NORMAL_ONLY = 2

ACL_MEMCPY_HOST_TO_HOST = 0
ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_HOST = 2
ACL_MEMCPY_DEVICE_TO_DEVICE = 3

ACL_MODEL_RI_CAPTURE_MODE_GLOBAL = 0
ACL_MODEL_RI_CAPTURE_MODE_THREAD_LOCAL = 1
ACL_MODEL_RI_CAPTURE_MODE_RELAXED = 2

ACL_DEV_ATTR_AICORE_CORE_NUM = 101
ACL_DEV_ATTR_CUBE_CORE_NUM = 102
ACL_DEV_ATTR_VECTOR_CORE_NUM = 201
ACL_HBM_MEM = 1

XENGINE_RT_CAP_ACLRT = 1 << 0
XENGINE_RT_CAP_ACLGRAPH = 1 << 1
XENGINE_RT_CAP_IPC_P2P = 1 << 2
XENGINE_RT_CAP_DEVICE_INFO = 1 << 3
XENGINE_RT_CAP_MEM_INFO = 1 << 4

_HBM_ALIGN_BYTES = 512

_DTYPE_ITEMSIZE: dict[str, int] = {
    "bf16": 2,
    "bfloat16": 2,
    "fp16": 2,
    "float16": 2,
    "fp32": 4,
    "float32": 4,
    "int8": 1,
    "uint8": 1,
    "int16": 2,
    "uint16": 2,
    "int32": 4,
    "uint32": 4,
    "int64": 8,
    "uint64": 8,
}

_DTYPE_NUMPY: dict[str, np.dtype[Any]] = {
    "bf16": np.dtype(np.uint16),
    "bfloat16": np.dtype(np.uint16),
    "fp16": np.dtype(np.float16),
    "float16": np.dtype(np.float16),
    "fp32": np.dtype(np.float32),
    "float32": np.dtype(np.float32),
    "int8": np.dtype(np.int8),
    "uint8": np.dtype(np.uint8),
    "int16": np.dtype(np.int16),
    "uint16": np.dtype(np.uint16),
    "int32": np.dtype(np.int32),
    "uint32": np.dtype(np.uint32),
    "int64": np.dtype(np.int64),
    "uint64": np.dtype(np.uint64),
}


def align_hbm_bytes(nbytes: int, alignment: int = _HBM_ALIGN_BYTES) -> int:
    """Round byte size up to a hardware DMA alignment boundary (default 512B)."""
    if nbytes <= 0:
        return alignment
    return ((int(nbytes) + alignment - 1) // alignment) * alignment


def dtype_itemsize(dtype_name: str) -> int:
    key = dtype_name.strip().lower()
    if key not in _DTYPE_ITEMSIZE:
        raise ValueError(f"Unsupported NpuBuffer dtype: {dtype_name!r}")
    return _DTYPE_ITEMSIZE[key]


def bf16_from_f32(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even FP32 numpy array -> packed `uint16` BF16 bit pattern."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16_u16 = ((u32 + rounding_bias) >> np.uint32(16)).astype(np.uint16)
    return np.ascontiguousarray(bf16_u16)


def f32_from_bf16(arr_u16: np.ndarray) -> np.ndarray:
    """Convert packed `uint16` BF16 bit pattern -> FP32 numpy array."""
    u16 = np.ascontiguousarray(arr_u16, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


class AscendRuntimeError(RuntimeError):
    """Raised when an underlying AscendCL (`aclrt` / `aclmdlRI`) call returns non-zero."""

    def __init__(self, op_name: str, code: int) -> None:
        super().__init__(f"{op_name} failed with aclError={code}")
        self.op_name = op_name
        self.code = int(code)


def _check_rc(op_name: str, rc: int) -> None:
    if int(rc) != ACL_SUCCESS:
        raise AscendRuntimeError(op_name, int(rc))


@dataclass(frozen=True)
class AscendCapabilities:
    """Probed runtime capabilities of the active Ascend CANN / HDK stack."""

    available: bool
    soc_version: str
    cann_version: str
    device_count: int
    aic_cores: int
    aiv_cores: int
    has_aclgraph: bool
    has_ipc_p2p: bool
    has_device_info: bool
    has_mem_info: bool
    has_torch_npu: bool
    has_cann_mega_moe: bool
    aot_ops_path: str

    def format_summary(self) -> str:
        return (
            f"soc={self.soc_version or 'unknown'} "
            f"cann={self.cann_version or 'unknown'} "
            f"devs={self.device_count} "
            f"aic={self.aic_cores} aiv={self.aiv_cores} "
            f"aclgraph={int(self.has_aclgraph)} "
            f"ipc_p2p={int(self.has_ipc_p2p)} "
            f"torch_npu={int(self.has_torch_npu)} "
            f"mega_moe={int(self.has_cann_mega_moe)}"
        )


def detect_cann_version() -> str:
    """Best-effort CANN version string from `ASCEND_HOME_PATH` or `version.cfg`."""
    candidates: list[Path] = []
    env_home = os.environ.get("ASCEND_HOME_PATH", "").strip()
    if env_home:
        candidates.append(Path(env_home))
    for fallback in ("/usr/local/Ascend/cann", "/usr/local/Ascend/ascend-toolkit/latest"):
        candidates.append(Path(fallback))

    ver_re = re.compile(r"cann[-_]?(\d+\.\d+(?:\.\d+)?(?:[-.\w]*)?)", re.IGNORECASE)
    for root in candidates:
        if not root.exists():
            continue
        resolved = root.resolve()
        for rel in (
            "version.cfg",
            "aarch64-linux/ascend_toolkit_install.info",
            "aarch64-linux/ascend_cann_install.info",
            "x86_64-linux/ascend_toolkit_install.info",
            "x86_64-linux/ascend_cann_install.info",
            "x86_64-linux/ascend_ops_install.info",
            "runtime/version.info",
        ):
            cfg = resolved / rel
            if cfg.is_file():
                with suppress(OSError):
                    text = cfg.read_text(encoding="utf-8", errors="ignore")
                    for line in text.splitlines():
                        if "version=" in line.lower() or "runtime_running_version=" in line.lower():
                            val = line.split("=", 1)[1].strip().strip("[]")
                            if val:
                                return val
        m = ver_re.search(str(resolved))
        if m:
            return m.group(1)
    return ""


def parse_cann_major_version(cann_version: str) -> str:
    """Extract the leading numeric CANN major version (`"9.1.0"` -> `"9"`, `"8.2.RC1"` -> `"8"`)."""
    if not cann_version:
        return ""
    match = re.search(r"(\d+)\.\d+", str(cann_version))
    if match:
        return match.group(1)
    match_int = re.fullmatch(r"\s*(?:cann[-_]?)?(\d+)\s*", str(cann_version), re.IGNORECASE)
    if match_int:
        return match_int.group(1)
    return ""


def _default_acl_config_path() -> str:
    """Return `torch_npu/acl_default.json` if installed, without importing `torch`/`torch_npu`.

    CANN rejects a second `aclInit(path)` when the first `aclInit` used a
    different config path (`NULL` vs `acl_default.json`). Passing the same
    config path upfront keeps standalone `aclrt` and later `torch_npu`
    initialization 100% compatible within the same process.
    """
    spec = importlib.util.find_spec("torch_npu")
    if spec is None or not spec.submodule_search_locations:
        return ""
    for loc in spec.submodule_search_locations:
        cfg = Path(loc) / "acl_default.json"
        if cfg.is_file():
            return str(cfg)
    return ""


def resolve_cmake_soc_version(soc_version: str, cann_root: Path | None = None) -> str:
    """Resolve `SOC_VERSION` for `ascendc.cmake` (normalizing `Ascend910B4-1` -> `Ascend910B4` when needed).

    CANN 9.2+ `host_config.cmake` natively lists `ascend910b4-1` (and checks the compiled SoC
    string via `AscendCheckSoCVersion` at `.so` load time), whereas older CANN releases only list
    base names such as `ascend910b4`. Keep the hyphenated SoC when present in `host_config.cmake`,
    and strip the `-<rev>` suffix otherwise.
    """
    soc = soc_version.strip()
    if "-" not in soc:
        return soc
    base_soc = soc.split("-", 1)[0]
    if cann_root is not None:
        soc_lower = soc.lower()
        for rel in (
            "aarch64-linux/tikcpp/ascendc_kernel_cmake/legacy_modules/host_config.cmake",
            "x86_64-linux/tikcpp/ascendc_kernel_cmake/legacy_modules/host_config.cmake",
            "tikcpp/ascendc_kernel_cmake/legacy_modules/host_config.cmake",
            "tools/tikcpp/ascendc_kernel_cmake/legacy_modules/host_config.cmake",
            "compiler/tikcpp/ascendc_kernel_cmake/legacy_modules/host_config.cmake",
        ):
            cfg = cann_root / rel
            if cfg.is_file():
                with suppress(OSError):
                    if soc_lower in cfg.read_text(encoding="utf-8", errors="ignore").lower():
                        return soc
    return base_soc


def resolve_aot_ops_library(
    *,
    explicit_path: str = "",
    soc_version: str = "",
    cann_version: str = "",
    prebuilt_dir: Path | None = None,
) -> Path | None:
    """Resolve pre-compiled AOT `libxengine_ascend_ops.so` in deterministic priority order.

    Lookup priority under `prebuilt/`:
      1. `explicit_path` (`XENGINE_ASCEND_AOT_OPS_LIB`)
      2. `libxengine_ascend_ops_<soc>_cann<major>.so`
      3. `libxengine_ascend_ops_dav2201_cann<major>.so`
      4. `libxengine_ascend_ops_cann<major>.so`
      5. `libxengine_ascend_ops_<soc>.so`
      6. `libxengine_ascend_ops_dav2201.so`
      7. `libxengine_ascend_ops.so`
      8. `csrc/build/libxengine_ascend_ops.so` (default package directory only)
    """
    if explicit_path:
        p = Path(explicit_path).expanduser()
        if p.is_file():
            return p
        raise FileNotFoundError(f"Configured AOT ops library does not exist: {p}")

    pkg_dir = Path(__file__).resolve().parents[1]
    search_prebuilt = prebuilt_dir if prebuilt_dir is not None else (pkg_dir / "prebuilt")
    eff_cann = cann_version if cann_version else detect_cann_version()
    cann_major = parse_cann_major_version(eff_cann)
    safe_soc = re.sub(r"[^A-Za-z0-9_.-]+", "_", soc_version) if soc_version else ""
    base_soc = safe_soc.split("-", 1)[0] if "-" in safe_soc else ""

    candidates: list[Path] = []
    if cann_major:
        if safe_soc:
            candidates.append(
                search_prebuilt / f"libxengine_ascend_ops_{safe_soc}_cann{cann_major}.so"
            )
        if base_soc:
            candidates.append(
                search_prebuilt / f"libxengine_ascend_ops_{base_soc}_cann{cann_major}.so"
            )
        candidates.append(search_prebuilt / f"libxengine_ascend_ops_dav2201_cann{cann_major}.so")
        candidates.append(search_prebuilt / f"libxengine_ascend_ops_cann{cann_major}.so")
    if safe_soc:
        candidates.append(search_prebuilt / f"libxengine_ascend_ops_{safe_soc}.so")
    if base_soc:
        candidates.append(search_prebuilt / f"libxengine_ascend_ops_{base_soc}.so")
    candidates.extend(
        [
            search_prebuilt / "libxengine_ascend_ops_dav2201.so",
            search_prebuilt / "libxengine_ascend_ops.so",
        ]
    )
    if prebuilt_dir is None:
        candidates.append(pkg_dir / "csrc" / "build" / "libxengine_ascend_ops.so")
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


class _DirectAclBackend:
    """Direct `ctypes.CDLL("libascendcl.so")` fallback when `xengine_rt_*` shim is not loaded."""

    def __init__(self, lib: ctypes.CDLL) -> None:
        self._lib = lib
        self._caps = 0
        self._owned_init = False
        self._init_refcount = 0

        def _bind(name: str, argtypes: list[Any], restype: Any = ctypes.c_int32) -> Any:
            fn = getattr(lib, name, None)
            if fn is not None:
                fn.argtypes = argtypes
                fn.restype = restype
            return fn

        self._aclInit = _bind("aclInit", [ctypes.c_char_p])
        self._aclFinalize = _bind("aclFinalize", [])
        self._getDeviceCount = _bind("aclrtGetDeviceCount", [ctypes.POINTER(ctypes.c_uint32)])
        self._setDevice = _bind("aclrtSetDevice", [ctypes.c_int32])
        self._getDevice = _bind("aclrtGetDevice", [ctypes.POINTER(ctypes.c_int32)])
        self._resetDevice = _bind("aclrtResetDevice", [ctypes.c_int32])
        self._getSocName = _bind("aclrtGetSocName", [], ctypes.c_char_p)
        self._getDeviceInfo = _bind(
            "aclrtGetDeviceInfo",
            [ctypes.c_uint32, ctypes.c_int32, ctypes.POINTER(ctypes.c_int64)],
        )
        self._getMemInfo = _bind(
            "aclrtGetMemInfo",
            [ctypes.c_int32, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)],
        )
        self._malloc = _bind(
            "aclrtMalloc",
            [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_int32],
        )
        self._free = _bind("aclrtFree", [ctypes.c_void_p])
        self._mallocHost = _bind(
            "aclrtMallocHost", [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        )
        self._freeHost = _bind("aclrtFreeHost", [ctypes.c_void_p])
        self._memcpy = _bind(
            "aclrtMemcpy",
            [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int32],
        )
        self._memcpyAsync = _bind(
            "aclrtMemcpyAsync",
            [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int32,
                ctypes.c_void_p,
            ],
        )
        self._memsetAsync = _bind(
            "aclrtMemsetAsync",
            [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int32,
                ctypes.c_size_t,
                ctypes.c_void_p,
            ],
        )
        self._createStream = _bind("aclrtCreateStream", [ctypes.POINTER(ctypes.c_void_p)])
        self._destroyStream = _bind("aclrtDestroyStream", [ctypes.c_void_p])
        self._syncStream = _bind("aclrtSynchronizeStream", [ctypes.c_void_p])
        self._createEvent = _bind("aclrtCreateEvent", [ctypes.POINTER(ctypes.c_void_p)])
        self._destroyEvent = _bind("aclrtDestroyEvent", [ctypes.c_void_p])
        self._recordEvent = _bind("aclrtRecordEvent", [ctypes.c_void_p, ctypes.c_void_p])
        self._streamWaitEvent = _bind("aclrtStreamWaitEvent", [ctypes.c_void_p, ctypes.c_void_p])
        self._syncEvent = _bind("aclrtSynchronizeEvent", [ctypes.c_void_p])
        self._eventElapsed = _bind(
            "aclrtEventElapsedTime",
            [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p],
        )
        self._graphCaptureBegin = _bind(
            "aclmdlRICaptureBegin", [ctypes.c_void_p, ctypes.c_int32]
        )
        self._graphCaptureEnd = _bind(
            "aclmdlRICaptureEnd", [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        )
        self._graphExecuteAsync = _bind(
            "aclmdlRIExecuteAsync", [ctypes.c_void_p, ctypes.c_void_p]
        )
        self._graphDestroy = _bind("aclmdlRIDestroy", [ctypes.c_void_p])
        self._canAccessPeer = _bind(
            "aclrtDeviceCanAccessPeer",
            [ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_int32],
        )
        self._enablePeerAccess = _bind(
            "aclrtDeviceEnablePeerAccess", [ctypes.c_int32, ctypes.c_uint32]
        )
        self._ipcExport = _bind(
            "aclrtIpcMemGetExportKey",
            [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_char_p,
                ctypes.c_size_t,
                ctypes.c_uint64,
            ],
        )
        self._ipcImport = _bind(
            "aclrtIpcMemImportByKey",
            [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p, ctypes.c_uint64],
        )
        self._ipcClose = _bind("aclrtIpcMemClose", [ctypes.c_char_p])

        caps = 0
        if all((self._aclInit, self._setDevice, self._malloc, self._free, self._createStream)):
            caps |= XENGINE_RT_CAP_ACLRT
        if all(
            (
                self._graphCaptureBegin,
                self._graphCaptureEnd,
                self._graphExecuteAsync,
                self._graphDestroy,
            )
        ):
            caps |= XENGINE_RT_CAP_ACLGRAPH
        if all(
            (
                self._canAccessPeer,
                self._enablePeerAccess,
                self._ipcExport,
                self._ipcImport,
                self._ipcClose,
            )
        ):
            caps |= XENGINE_RT_CAP_IPC_P2P
        if self._getDeviceInfo is not None:
            caps |= XENGINE_RT_CAP_DEVICE_INFO
        if self._getMemInfo is not None:
            caps |= XENGINE_RT_CAP_MEM_INFO
        self._caps = caps

    def probe_caps(self) -> int:
        return self._caps

    def init(self) -> None:
        if self._init_refcount == 0:
            cfg = _default_acl_config_path()
            cfg_bytes = cfg.encode("utf-8") if cfg else None
            rc = int(self._aclInit(cfg_bytes))
            if rc == ACL_SUCCESS:
                self._owned_init = True
            elif rc == ACL_ERROR_REPEAT_INITIALIZE:
                self._owned_init = False
            else:
                raise AscendRuntimeError("aclInit", rc)
        self._init_refcount += 1

    def finalize(self) -> None:
        if self._init_refcount > 0:
            self._init_refcount -= 1

    def get_device_count(self) -> int:
        cnt = ctypes.c_uint32(0)
        _check_rc("aclrtGetDeviceCount", self._getDeviceCount(ctypes.byref(cnt)))
        return int(cnt.value)

    def set_device(self, dev_id: int) -> None:
        _check_rc("aclrtSetDevice", self._setDevice(int(dev_id)))

    def get_device(self) -> int:
        dev = ctypes.c_int32(0)
        _check_rc("aclrtGetDevice", self._getDevice(ctypes.byref(dev)))
        return int(dev.value)

    def reset_device(self, dev_id: int) -> None:
        if self._resetDevice is not None:
            self._resetDevice(int(dev_id))

    def get_soc_name(self) -> str:
        if self._getSocName is None:
            return ""
        raw = self._getSocName()
        return raw.decode("utf-8", errors="ignore") if raw else ""

    def get_core_counts(self, dev_id: int) -> tuple[int, int]:
        aic = ctypes.c_int64(0)
        aiv = ctypes.c_int64(0)
        if self._getDeviceInfo is not None:
            rc = self._getDeviceInfo(dev_id, ACL_DEV_ATTR_CUBE_CORE_NUM, ctypes.byref(aic))
            if rc != ACL_SUCCESS or aic.value <= 0:
                self._getDeviceInfo(dev_id, ACL_DEV_ATTR_AICORE_CORE_NUM, ctypes.byref(aic))
            self._getDeviceInfo(dev_id, ACL_DEV_ATTR_VECTOR_CORE_NUM, ctypes.byref(aiv))
        aic_v = int(aic.value)
        aiv_v = int(aiv.value)
        if aiv_v <= 0 and aic_v > 0:
            aiv_v = aic_v * 2
        if aic_v <= 0 and aiv_v > 0:
            aic_v = aiv_v // 2
        return aic_v, aiv_v

    def get_mem_info(self) -> tuple[int, int]:
        if self._getMemInfo is None:
            return 0, 0
        free_b = ctypes.c_size_t(0)
        total_b = ctypes.c_size_t(0)
        _check_rc(
            "aclrtGetMemInfo",
            self._getMemInfo(ACL_HBM_MEM, ctypes.byref(free_b), ctypes.byref(total_b)),
        )
        return int(free_b.value), int(total_b.value)

    def malloc(self, nbytes: int, policy: int = ACL_MEM_MALLOC_HUGE_FIRST) -> int:
        ptr = ctypes.c_void_p(0)
        _check_rc("aclrtMalloc", self._malloc(ctypes.byref(ptr), max(int(nbytes), 32), int(policy)))
        return int(ptr.value or 0)

    def free(self, ptr: int) -> None:
        if ptr:
            self._free(ctypes.c_void_p(ptr))

    def memcpy(self, dst: int, src: int, nbytes: int, kind: int) -> None:
        if nbytes <= 0:
            return
        _check_rc(
            "aclrtMemcpy",
            self._memcpy(
                ctypes.c_void_p(dst),
                int(nbytes),
                ctypes.c_void_p(src),
                int(nbytes),
                int(kind),
            ),
        )

    def memcpy_async(self, dst: int, src: int, nbytes: int, kind: int, stream: int) -> None:
        if nbytes <= 0:
            return
        _check_rc(
            "aclrtMemcpyAsync",
            self._memcpyAsync(
                ctypes.c_void_p(dst),
                int(nbytes),
                ctypes.c_void_p(src),
                int(nbytes),
                int(kind),
                ctypes.c_void_p(stream),
            ),
        )

    def memset_async(self, dst: int, value: int, nbytes: int, stream: int) -> None:
        if nbytes <= 0:
            return
        _check_rc(
            "aclrtMemsetAsync",
            self._memsetAsync(
                ctypes.c_void_p(dst),
                int(nbytes),
                int(value),
                int(nbytes),
                ctypes.c_void_p(stream),
            ),
        )

    def create_stream(self) -> int:
        s = ctypes.c_void_p(0)
        _check_rc("aclrtCreateStream", self._createStream(ctypes.byref(s)))
        return int(s.value or 0)

    def destroy_stream(self, stream: int) -> None:
        if stream:
            self._destroyStream(ctypes.c_void_p(stream))

    def sync_stream(self, stream: int) -> None:
        _check_rc("aclrtSynchronizeStream", self._syncStream(ctypes.c_void_p(stream)))

    def create_event(self) -> int:
        ev = ctypes.c_void_p(0)
        _check_rc("aclrtCreateEvent", self._createEvent(ctypes.byref(ev)))
        return int(ev.value or 0)

    def destroy_event(self, ev: int) -> None:
        if ev:
            self._destroyEvent(ctypes.c_void_p(ev))

    def record_event(self, ev: int, stream: int) -> None:
        _check_rc(
            "aclrtRecordEvent", self._recordEvent(ctypes.c_void_p(ev), ctypes.c_void_p(stream))
        )

    def stream_wait_event(self, stream: int, ev: int) -> None:
        _check_rc(
            "aclrtStreamWaitEvent",
            self._streamWaitEvent(ctypes.c_void_p(stream), ctypes.c_void_p(ev)),
        )

    def sync_event(self, ev: int) -> None:
        _check_rc("aclrtSynchronizeEvent", self._syncEvent(ctypes.c_void_p(ev)))

    def event_elapsed_ms(self, start_ev: int, end_ev: int) -> float:
        ms = ctypes.c_float(0.0)
        _check_rc(
            "aclrtEventElapsedTime",
            self._eventElapsed(
                ctypes.byref(ms), ctypes.c_void_p(start_ev), ctypes.c_void_p(end_ev)
            ),
        )
        return float(ms.value)

    def graph_capture_begin(self, stream: int, mode: int) -> None:
        if self._graphCaptureBegin is None:
            raise AscendRuntimeError("aclmdlRICaptureBegin", -1001)
        _check_rc(
            "aclmdlRICaptureBegin",
            self._graphCaptureBegin(ctypes.c_void_p(stream), int(mode)),
        )

    def graph_capture_end(self, stream: int) -> int:
        if self._graphCaptureEnd is None:
            raise AscendRuntimeError("aclmdlRICaptureEnd", -1001)
        g = ctypes.c_void_p(0)
        _check_rc(
            "aclmdlRICaptureEnd",
            self._graphCaptureEnd(ctypes.c_void_p(stream), ctypes.byref(g)),
        )
        return int(g.value or 0)

    def graph_replay(self, graph: int, stream: int) -> None:
        if self._graphExecuteAsync is None:
            raise AscendRuntimeError("aclmdlRIExecuteAsync", -1001)
        _check_rc(
            "aclmdlRIExecuteAsync",
            self._graphExecuteAsync(ctypes.c_void_p(graph), ctypes.c_void_p(stream)),
        )

    def graph_destroy(self, graph: int) -> None:
        if graph and self._graphDestroy is not None:
            self._graphDestroy(ctypes.c_void_p(graph))

    def can_access_peer(self, dev_id: int, peer_dev_id: int) -> bool:
        if self._canAccessPeer is None:
            return False
        can = ctypes.c_int32(0)
        rc = self._canAccessPeer(ctypes.byref(can), int(dev_id), int(peer_dev_id))
        return rc == ACL_SUCCESS and int(can.value) != 0

    def enable_peer_access(self, peer_dev_id: int) -> int:
        if self._enablePeerAccess is None:
            return -1001
        return int(self._enablePeerAccess(int(peer_dev_id), 0))

    def ipc_export(self, ptr: int, nbytes: int) -> bytes:
        if self._ipcExport is None:
            raise AscendRuntimeError("aclrtIpcMemGetExportKey", -1001)
        buf = ctypes.create_string_buffer(128)
        _check_rc(
            "aclrtIpcMemGetExportKey",
            self._ipcExport(ctypes.c_void_p(ptr), int(nbytes), buf, 128, 1),
        )
        return bytes(buf.value)

    def ipc_import(self, key: bytes) -> int:
        if self._ipcImport is None:
            raise AscendRuntimeError("aclrtIpcMemImportByKey", -1001)
        ptr = ctypes.c_void_p(0)
        _check_rc("aclrtIpcMemImportByKey", self._ipcImport(ctypes.byref(ptr), key, 1))
        return int(ptr.value or 0)

    def ipc_close(self, key: bytes) -> None:
        if key and self._ipcClose is not None:
            self._ipcClose(key)


class _ShimBackend:
    """Thin C-ABI wrapper calling `xengine_rt_*` symbols inside `libxengine_ascend_ops.so`."""

    def __init__(self, lib: ctypes.CDLL) -> None:
        self._lib = lib

        def _bind(name: str, argtypes: list[Any]) -> Any:
            fn = getattr(lib, name)
            fn.argtypes = argtypes
            fn.restype = ctypes.c_int32
            return fn

        self._probe_caps = _bind("xengine_rt_probe_caps", [ctypes.POINTER(ctypes.c_uint64)])
        self._init = _bind("xengine_rt_init", [])
        self._init_with_config = (
            _bind("xengine_rt_init_with_config", [ctypes.c_char_p])
            if hasattr(lib, "xengine_rt_init_with_config")
            else None
        )
        self._finalize = _bind("xengine_rt_finalize", [])
        self._get_device_count = _bind(
            "xengine_rt_get_device_count", [ctypes.POINTER(ctypes.c_uint32)]
        )
        self._set_device = _bind("xengine_rt_set_device", [ctypes.c_int32])
        self._get_device = _bind("xengine_rt_get_device", [ctypes.POINTER(ctypes.c_int32)])
        self._reset_device = _bind("xengine_rt_reset_device", [ctypes.c_int32])
        self._get_soc_name = _bind("xengine_rt_get_soc_name", [ctypes.c_char_p, ctypes.c_int32])
        self._get_core_counts = _bind(
            "xengine_rt_get_core_counts",
            [ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32)],
        )
        self._get_mem_info = _bind(
            "xengine_rt_get_mem_info",
            [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)],
        )
        self._malloc = _bind(
            "xengine_rt_malloc",
            [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_int32],
        )
        self._free = _bind("xengine_rt_free", [ctypes.c_void_p])
        self._memcpy = _bind(
            "xengine_rt_memcpy",
            [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int32],
        )
        self._memcpy_async = _bind(
            "xengine_rt_memcpy_async",
            [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int32,
                ctypes.c_void_p,
            ],
        )
        self._memset_async = _bind(
            "xengine_rt_memset_async",
            [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int32,
                ctypes.c_size_t,
                ctypes.c_void_p,
            ],
        )
        self._stream_create = _bind("xengine_rt_stream_create", [ctypes.POINTER(ctypes.c_void_p)])
        self._stream_destroy = _bind("xengine_rt_stream_destroy", [ctypes.c_void_p])
        self._stream_sync = _bind("xengine_rt_stream_sync", [ctypes.c_void_p])
        self._event_create = _bind("xengine_rt_event_create", [ctypes.POINTER(ctypes.c_void_p)])
        self._event_destroy = _bind("xengine_rt_event_destroy", [ctypes.c_void_p])
        self._event_record = _bind("xengine_rt_event_record", [ctypes.c_void_p, ctypes.c_void_p])
        self._stream_wait_event = _bind(
            "xengine_rt_stream_wait_event", [ctypes.c_void_p, ctypes.c_void_p]
        )
        self._event_sync = _bind("xengine_rt_event_sync", [ctypes.c_void_p])
        self._event_elapsed = _bind(
            "xengine_rt_event_elapsed_ms",
            [ctypes.POINTER(ctypes.c_float), ctypes.c_void_p, ctypes.c_void_p],
        )
        self._graph_begin = _bind(
            "xengine_rt_graph_capture_begin", [ctypes.c_void_p, ctypes.c_int32]
        )
        self._graph_end = _bind(
            "xengine_rt_graph_capture_end", [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        )
        self._graph_replay = _bind("xengine_rt_graph_replay", [ctypes.c_void_p, ctypes.c_void_p])
        self._graph_destroy = _bind("xengine_rt_graph_destroy", [ctypes.c_void_p])
        self._can_access_peer = _bind(
            "xengine_rt_can_access_peer",
            [ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(ctypes.c_int32)],
        )
        self._enable_peer_access = _bind("xengine_rt_enable_peer_access", [ctypes.c_int32])
        self._ipc_export = _bind(
            "xengine_rt_ipc_export",
            [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t],
        )
        self._ipc_import = _bind(
            "xengine_rt_ipc_import", [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
        )
        self._ipc_close = _bind("xengine_rt_ipc_close", [ctypes.c_char_p])

    def probe_caps(self) -> int:
        mask = ctypes.c_uint64(0)
        self._probe_caps(ctypes.byref(mask))
        return int(mask.value)

    def init(self) -> None:
        if self._init_with_config is not None:
            cfg = _default_acl_config_path()
            cfg_bytes = cfg.encode("utf-8") if cfg else None
            _check_rc("xengine_rt_init_with_config", self._init_with_config(cfg_bytes))
        else:
            _check_rc("xengine_rt_init", self._init())

    def finalize(self) -> None:
        self._finalize()

    def get_device_count(self) -> int:
        cnt = ctypes.c_uint32(0)
        _check_rc("xengine_rt_get_device_count", self._get_device_count(ctypes.byref(cnt)))
        return int(cnt.value)

    def set_device(self, dev_id: int) -> None:
        _check_rc("xengine_rt_set_device", self._set_device(int(dev_id)))

    def get_device(self) -> int:
        dev = ctypes.c_int32(0)
        _check_rc("xengine_rt_get_device", self._get_device(ctypes.byref(dev)))
        return int(dev.value)

    def reset_device(self, dev_id: int) -> None:
        self._reset_device(int(dev_id))

    def get_soc_name(self) -> str:
        buf = ctypes.create_string_buffer(128)
        rc = self._get_soc_name(buf, 128)
        return buf.value.decode("utf-8", errors="ignore") if rc == ACL_SUCCESS else ""

    def get_core_counts(self, dev_id: int) -> tuple[int, int]:
        aic = ctypes.c_int32(0)
        aiv = ctypes.c_int32(0)
        self._get_core_counts(int(dev_id), ctypes.byref(aic), ctypes.byref(aiv))
        return int(aic.value), int(aiv.value)

    def get_mem_info(self) -> tuple[int, int]:
        free_b = ctypes.c_uint64(0)
        total_b = ctypes.c_uint64(0)
        _check_rc(
            "xengine_rt_get_mem_info",
            self._get_mem_info(ctypes.byref(free_b), ctypes.byref(total_b)),
        )
        return int(free_b.value), int(total_b.value)

    def malloc(self, nbytes: int, policy: int = ACL_MEM_MALLOC_HUGE_FIRST) -> int:
        ptr = ctypes.c_void_p(0)
        _check_rc(
            "xengine_rt_malloc",
            self._malloc(ctypes.byref(ptr), max(int(nbytes), 32), int(policy)),
        )
        return int(ptr.value or 0)

    def free(self, ptr: int) -> None:
        if ptr:
            self._free(ctypes.c_void_p(ptr))

    def memcpy(self, dst: int, src: int, nbytes: int, kind: int) -> None:
        if nbytes <= 0:
            return
        _check_rc(
            "xengine_rt_memcpy",
            self._memcpy(
                ctypes.c_void_p(dst),
                int(nbytes),
                ctypes.c_void_p(src),
                int(nbytes),
                int(kind),
            ),
        )

    def memcpy_async(self, dst: int, src: int, nbytes: int, kind: int, stream: int) -> None:
        if nbytes <= 0:
            return
        _check_rc(
            "xengine_rt_memcpy_async",
            self._memcpy_async(
                ctypes.c_void_p(dst),
                int(nbytes),
                ctypes.c_void_p(src),
                int(nbytes),
                int(kind),
                ctypes.c_void_p(stream),
            ),
        )

    def memset_async(self, dst: int, value: int, nbytes: int, stream: int) -> None:
        if nbytes <= 0:
            return
        _check_rc(
            "xengine_rt_memset_async",
            self._memset_async(
                ctypes.c_void_p(dst),
                int(nbytes),
                int(value),
                int(nbytes),
                ctypes.c_void_p(stream),
            ),
        )

    def create_stream(self) -> int:
        s = ctypes.c_void_p(0)
        _check_rc("xengine_rt_stream_create", self._stream_create(ctypes.byref(s)))
        return int(s.value or 0)

    def destroy_stream(self, stream: int) -> None:
        if stream:
            self._stream_destroy(ctypes.c_void_p(stream))

    def sync_stream(self, stream: int) -> None:
        _check_rc("xengine_rt_stream_sync", self._stream_sync(ctypes.c_void_p(stream)))

    def create_event(self) -> int:
        ev = ctypes.c_void_p(0)
        _check_rc("xengine_rt_event_create", self._event_create(ctypes.byref(ev)))
        return int(ev.value or 0)

    def destroy_event(self, ev: int) -> None:
        if ev:
            self._event_destroy(ctypes.c_void_p(ev))

    def record_event(self, ev: int, stream: int) -> None:
        _check_rc(
            "xengine_rt_event_record",
            self._event_record(ctypes.c_void_p(ev), ctypes.c_void_p(stream)),
        )

    def stream_wait_event(self, stream: int, ev: int) -> None:
        _check_rc(
            "xengine_rt_stream_wait_event",
            self._stream_wait_event(ctypes.c_void_p(stream), ctypes.c_void_p(ev)),
        )

    def sync_event(self, ev: int) -> None:
        _check_rc("xengine_rt_event_sync", self._event_sync(ctypes.c_void_p(ev)))

    def event_elapsed_ms(self, start_ev: int, end_ev: int) -> float:
        ms = ctypes.c_float(0.0)
        _check_rc(
            "xengine_rt_event_elapsed_ms",
            self._event_elapsed(
                ctypes.byref(ms), ctypes.c_void_p(start_ev), ctypes.c_void_p(end_ev)
            ),
        )
        return float(ms.value)

    def graph_capture_begin(self, stream: int, mode: int) -> None:
        _check_rc(
            "xengine_rt_graph_capture_begin",
            self._graph_begin(ctypes.c_void_p(stream), int(mode)),
        )

    def graph_capture_end(self, stream: int) -> int:
        g = ctypes.c_void_p(0)
        _check_rc(
            "xengine_rt_graph_capture_end",
            self._graph_end(ctypes.c_void_p(stream), ctypes.byref(g)),
        )
        return int(g.value or 0)

    def graph_replay(self, graph: int, stream: int) -> None:
        _check_rc(
            "xengine_rt_graph_replay",
            self._graph_replay(ctypes.c_void_p(graph), ctypes.c_void_p(stream)),
        )

    def graph_destroy(self, graph: int) -> None:
        if graph:
            self._graph_destroy(ctypes.c_void_p(graph))

    def can_access_peer(self, dev_id: int, peer_dev_id: int) -> bool:
        can = ctypes.c_int32(0)
        rc = self._can_access_peer(int(dev_id), int(peer_dev_id), ctypes.byref(can))
        return rc == ACL_SUCCESS and int(can.value) != 0

    def enable_peer_access(self, peer_dev_id: int) -> int:
        return int(self._enable_peer_access(int(peer_dev_id)))

    def ipc_export(self, ptr: int, nbytes: int) -> bytes:
        buf = ctypes.create_string_buffer(128)
        _check_rc("xengine_rt_ipc_export", self._ipc_export(ctypes.c_void_p(ptr), int(nbytes), buf, 128))
        return bytes(buf.value)

    def ipc_import(self, key: bytes) -> int:
        ptr = ctypes.c_void_p(0)
        _check_rc("xengine_rt_ipc_import", self._ipc_import(key, ctypes.byref(ptr)))
        return int(ptr.value or 0)

    def ipc_close(self, key: bytes) -> None:
        if key:
            self._ipc_close(key)
