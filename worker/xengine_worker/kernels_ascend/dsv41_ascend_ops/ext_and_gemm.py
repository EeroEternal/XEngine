# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""DeepSeek-V4.1-Flash compute kernels for Huawei Ascend 910C (`torch_npu` + Ascend C).

Applies verified Ascend 910C optimization patterns:
- Custom Ascend C (`__aicore__`) operators built via `ascendc.cmake` + `TORCH_LIBRARY`
  (`dsv41_sparse_mla_fwd`, `dsv41_sparse_mla_splitk`, `dsv41_mhc_post_add`).
- Zero AiCPU fallbacks: avoids `bool.scatter_`, `int64` `argsort`, and `Pow` on BF16.
- Strict FP32 accumulation for Sinkhorn, RMSNorm, softmax, and router scoring; BF16 I/O.
- Optional `FRACTAL_NZ` (`format=29`) weight layout via `torch_npu.npu_format_cast`.
- Zero `.item()`, `.cpu()`, `.tolist()`, or device synchronization on hot paths.
"""

from __future__ import annotations

from contextlib import suppress
import os
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import torch


from xengine_worker.kernels_ascend.dsv41_ascend_ops.bridge_p2p_moe import _AscendCOpsBridge
from xengine_worker.kernels_ascend.jit_build import (
    ascendc_ops_env_enabled,
    build_cmake_env,
    clear_build_failure_sentinel,
    compute_build_fingerprint,
    format_subprocess_error,
    prepare_jit_source_and_build_dirs,
    read_build_failure_sentinel,
    resolve_cmake_compilers,
    sentinel_path_for,
    write_build_failure_sentinel,
)

_ASCEND_EXT: _AscendCOpsBridge | None = None
_ASCEND_EXT_TRIED: bool = False
_ASCEND_EXT_FAILED_PROBE: tuple[str, bool] | None = None
_ASCEND_EXT_ERROR: str = ""
_ASCEND_EXT_PATH: str = ""
_ASCEND_NO_ACLNN: bool = False
_ASCEND_OP_DISPATCH: Any | None = None
_W8A8_GEMM_WS_CACHE: dict[torch.device, torch.Tensor] = {}


def set_ascend_no_aclnn_mode(enabled: bool) -> None:
    """Configure whether Ascend hot-path helpers bypass `aclnn`/`torch_npu` via Ascend C."""
    global _ASCEND_NO_ACLNN, _ASCEND_OP_DISPATCH
    val = bool(enabled)
    if _ASCEND_NO_ACLNN != val:
        _ASCEND_NO_ACLNN = val
        _ASCEND_OP_DISPATCH = None


def is_ascend_no_aclnn_mode() -> bool:
    """Return True when zero-`aclnn` standalone Ascend C dispatch mode is active."""
    return _ASCEND_NO_ACLNN


def get_ascend_op_dispatch(
    *,
    refresh: bool = False,
    aot_ops_lib: str = "",
    allow_build: bool | None = None,
) -> Any:
    """Return the cached per-operator Ascend capability dispatch table (probed once)."""
    global _ASCEND_OP_DISPATCH
    if _ASCEND_OP_DISPATCH is not None and not refresh and not aot_ops_lib:
        return _ASCEND_OP_DISPATCH
    from xengine_worker.kernels_ascend.op_dispatch import probe_ascend_op_dispatch

    ext = get_ascend_ops_extension(aot_ops_lib=aot_ops_lib, allow_build=allow_build)
    _ASCEND_OP_DISPATCH = probe_ascend_op_dispatch(
        no_aclnn=_ASCEND_NO_ACLNN,
        aot_ext=ext,
    )
    return _ASCEND_OP_DISPATCH



_E2M1_TABLE_VALUES: tuple[float, ...] = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)
_E2M1_LUT_CACHE: dict[torch.device, torch.Tensor] = {}
_E4M3_LUT_CACHE: dict[torch.device, torch.Tensor] = {}
_UE8M0_LUT_CACHE: dict[torch.device, torch.Tensor] = {}
_MHC_POST_WS_CACHE: dict[torch.device, torch.Tensor] = {}
_MHC_GEMV_WS_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_mhc_post_ws(device: torch.device) -> torch.Tensor:
    ws = _MHC_POST_WS_CACHE.get(device)
    if ws is None:
        ws = torch.zeros((3, 48, 32), dtype=torch.float32, device=device)
        _MHC_POST_WS_CACHE[device] = ws
    return ws


def _get_mhc_gemv_ws(device: torch.device) -> torch.Tensor:
    ws = _MHC_GEMV_WS_CACHE.get(device)
    if ws is None:
        ws = torch.zeros((5, 48, 32), dtype=torch.float32, device=device)
        _MHC_GEMV_WS_CACHE[device] = ws
    return ws


def _get_e2m1_lut(device: torch.device) -> torch.Tensor:
    lut = _E2M1_LUT_CACHE.get(device)
    if lut is None:
        lut = torch.tensor(_E2M1_TABLE_VALUES, dtype=torch.float32, device=device)
        _E2M1_LUT_CACHE[device] = lut
    return lut


def _build_e4m3_table() -> list[float]:
    table: list[float] = []
    for byte in range(256):
        sign = -1.0 if (byte & 0x80) else 1.0
        exp = (byte >> 3) & 0x0F
        man = byte & 0x07
        if exp == 0:
            val = sign * (man / 8.0) * (2.0**-6)
        elif exp == 15 and man == 7:
            val = 0.0  # NaN -> safe 0 for lookup tables
        else:
            val = sign * (1.0 + man / 8.0) * (2.0 ** (exp - 7))
        table.append(val)
    return table


def _get_e4m3_lut(device: torch.device) -> torch.Tensor:
    lut = _E4M3_LUT_CACHE.get(device)
    if lut is None:
        lut = torch.tensor(_build_e4m3_table(), dtype=torch.float32, device=device)
        _E4M3_LUT_CACHE[device] = lut
    return lut


def _get_ue8m0_lut(device: torch.device) -> torch.Tensor:
    lut = _UE8M0_LUT_CACHE.get(device)
    if lut is None:
        vals = [0.0 if b == 255 else float(2.0 ** (b - 127)) for b in range(256)]
        lut = torch.tensor(vals, dtype=torch.float32, device=device)
        _UE8M0_LUT_CACHE[device] = lut
    return lut


_INT8_LUT_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_int8_lut(device: torch.device) -> torch.Tensor:
    lut = _INT8_LUT_CACHE.get(device)
    if lut is None:
        vals = [float(b - 256 if b >= 128 else b) for b in range(256)]
        lut = torch.tensor(vals, dtype=torch.float32, device=device)
        _INT8_LUT_CACHE[device] = lut
    return lut


def _find_cann_root() -> Path | None:
    for cand in (
        os.environ.get("ASCEND_HOME_PATH", ""),
        "/usr/local/Ascend/cann",
        "/usr/local/Ascend/cann/aarch64-linux",
        "/usr/local/Ascend/cann/x86_64-linux",
        "/usr/local/Ascend/ascend-toolkit/latest",
    ):
        if not cand:
            continue
        p = Path(cand)
        if any(
            (p / rel).is_file()
            for rel in (
                "aarch64-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake",
                "x86_64-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake",
                "tikcpp/ascendc_kernel_cmake/ascendc.cmake",
                "tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake",
                "compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake",
            )
        ):
            return p
    return None


_NPU_VEC_CORES: int | None = None


def get_npu_vector_core_num() -> int:
    """Return physical AIV core count on device 0 (48 on 9392, 40 on 9362, 0 on CPU)."""
    global _NPU_VEC_CORES
    if _NPU_VEC_CORES is None:
        cores = 0
        with suppress(Exception):
            import torch_npu

            if torch.npu.is_available():
                props = torch_npu.npu.get_device_properties(0)
                cores = int(getattr(props, "vector_core_num", 0))
        _NPU_VEC_CORES = cores
    return _NPU_VEC_CORES


def _resolve_cmake_soc_version(soc_version: str, cann_root: Path | None = None) -> str:
    from xengine_worker.kernels_ascend.aclrt_runtime import resolve_cmake_soc_version

    return resolve_cmake_soc_version(soc_version, cann_root)


def _detect_soc_version() -> str:
    with suppress(Exception):
        if hasattr(torch, "npu") and torch.npu.is_available():
            name = str(torch.npu.get_device_name(0))
            if name.startswith("Ascend"):
                return name
    with suppress(Exception):
        from xengine_worker.kernels_ascend.aclrt_runtime import probe_ascend_capabilities

        caps = probe_ascend_capabilities()
        if caps.soc_version.startswith("Ascend"):
            return caps.soc_version
    return "Ascend910_9382"


def get_ascend_ops_extension(
    *,
    force_rebuild: bool = False,
    aot_ops_lib: str = "",
    allow_build: bool | None = None,
) -> _AscendCOpsBridge | None:
    """Resolve pre-compiled AOT `libxengine_ascend_ops.so` (or build on-demand) via pure C ABI.

    Does not require `torch_npu` to load a pre-compiled AOT binary; compatible with both
    `torch.Tensor` (`torch_npu`) and standalone `NpuBuffer` (`aclrt_runtime`).
    """
    global _ASCEND_EXT, _ASCEND_EXT_TRIED, _ASCEND_EXT_FAILED_PROBE, _ASCEND_EXT_ERROR, _ASCEND_EXT_PATH, _ASCEND_OP_DISPATCH
    if _ASCEND_EXT is not None and not force_rebuild:
        if not aot_ops_lib or str(aot_ops_lib) == _ASCEND_EXT_PATH:
            return _ASCEND_EXT
    effective_allow_build = (
        ascendc_ops_env_enabled() if allow_build is None else bool(allow_build)
    )
    if not force_rebuild:
        if _ASCEND_EXT_TRIED and not aot_ops_lib:
            return None
        if _ASCEND_EXT_FAILED_PROBE is not None:
            failed_path, failed_allow_build = _ASCEND_EXT_FAILED_PROBE
            if failed_path == aot_ops_lib and (
                failed_allow_build or not effective_allow_build
            ):
                return None

    from xengine_worker.kernels_ascend.aclrt_runtime import (
        detect_cann_version,
        resolve_aot_ops_library,
    )

    csrc_dir = Path(__file__).resolve().parents[1] / "csrc"
    canonical_build_dir = csrc_dir / "build"
    sentinel_dir: Path | None = None
    build_fingerprint: str | None = None

    try:
        so_path: Path | None = None
        if not force_rebuild:
            so_path = resolve_aot_ops_library(
                explicit_path=aot_ops_lib,
                soc_version=_detect_soc_version(),
                cann_version=detect_cann_version(),
            )
        if so_path is None:
            if aot_ops_lib:
                raise FileNotFoundError(f"Configured AOT library missing: {aot_ops_lib}")
            if not effective_allow_build:
                _ASCEND_EXT_ERROR = (
                    "Ascend C JIT build disabled "
                    "(XENGINE_ASCEND_ENABLE_ASCENDC_OPS=0 or allow_build=False) "
                    "and no prebuilt AOT .so found"
                )
                _ASCEND_EXT_FAILED_PROBE = (aot_ops_lib, False)
                return None
            _ASCEND_EXT_TRIED = True
            cann_root = _find_cann_root()
            if cann_root is None:
                _ASCEND_EXT_ERROR = "CANN ascendc.cmake not found and no prebuilt AOT .so present"
                _ASCEND_EXT_FAILED_PROBE = (aot_ops_lib, True)
                return None
            soc_version = _resolve_cmake_soc_version(_detect_soc_version(), cann_root)
            if not force_rebuild and soc_version.startswith("Ascend950"):
                _ASCEND_EXT_ERROR = (
                    f"No prebuilt Ascend C AOT .so for {soc_version}; skipping JIT CMake"
                )
                _ASCEND_EXT_FAILED_PROBE = (aot_ops_lib, True)
                return None

            c_compiler, cxx_compiler = resolve_cmake_compilers()
            eff_src_dir, eff_build_dir, was_staged = prepare_jit_source_and_build_dirs(
                csrc_dir,
                soc_version=soc_version,
                cann_root=cann_root,
            )
            sentinel_dir = eff_build_dir
            build_fingerprint = compute_build_fingerprint(
                csrc_dir,
                soc_version=soc_version,
                cann_root=cann_root,
                c_compiler=c_compiler,
                cxx_compiler=cxx_compiler,
            )
            if not force_rebuild:
                cached_err = read_build_failure_sentinel(sentinel_dir, build_fingerprint)
                if cached_err is not None:
                    _ASCEND_EXT_ERROR = (
                        f"cached JIT build failure ({sentinel_path_for(sentinel_dir)}): "
                        f"{cached_err}"
                    )
                    _ASCEND_EXT_FAILED_PROBE = (aot_ops_lib, True)
                    print(
                        f"[xengine-ascendc] skipping cached failed JIT build: {_ASCEND_EXT_ERROR}",
                        file=sys.stderr,
                        flush=True,
                    )
                    return None

            eff_build_dir.mkdir(parents=True, exist_ok=True)
            cfg_cmd = [
                "cmake",
                "-B",
                str(eff_build_dir),
                "-S",
                str(eff_src_dir),
                "-DCMAKE_BUILD_TYPE=Release",
                f"-DSOC_VERSION={soc_version}",
                f"-DASCEND_CANN_PACKAGE_PATH={cann_root}",
                f"-DASCEND_PYTHON_EXECUTABLE={sys.executable}",
            ]
            if c_compiler:
                cfg_cmd.append(f"-DCMAKE_C_COMPILER={c_compiler}")
            if cxx_compiler:
                cfg_cmd.append(f"-DCMAKE_CXX_COMPILER={cxx_compiler}")
            cmake_env = build_cmake_env(os.environ, c_compiler, cxx_compiler)

            subprocess.run(cfg_cmd, check=True, env=cmake_env, capture_output=True, text=True)
            subprocess.run(
                ["cmake", "--build", str(eff_build_dir), "-j16"],
                check=True,
                env=cmake_env,
                capture_output=True,
                text=True,
            )
            built_so = eff_build_dir / "libxengine_ascend_ops.so"
            if was_staged and built_so.is_file():
                try:
                    canonical_build_dir.mkdir(parents=True, exist_ok=True)
                    dst_so = canonical_build_dir / "libxengine_ascend_ops.so"
                    tmp_so = dst_so.with_suffix(".so.tmp")
                    shutil.copy2(built_so, tmp_so)
                    os.replace(tmp_so, dst_so)
                    so_path = dst_so
                except OSError:
                    so_path = built_so
            else:
                so_path = built_so
            clear_build_failure_sentinel(sentinel_dir)

        _ASCEND_EXT = _AscendCOpsBridge(so_path)
        _ASCEND_EXT_PATH = str(so_path)
        _ASCEND_EXT_ERROR = ""
        _ASCEND_EXT_TRIED = True
        _ASCEND_EXT_FAILED_PROBE = None
        _ASCEND_OP_DISPATCH = None
        return _ASCEND_EXT
    except subprocess.CalledProcessError as exc:
        _ASCEND_EXT_ERROR = format_subprocess_error(exc)
        _ASCEND_EXT_FAILED_PROBE = (aot_ops_lib, effective_allow_build)
        if sentinel_dir is not None and build_fingerprint is not None:
            write_build_failure_sentinel(sentinel_dir, build_fingerprint, _ASCEND_EXT_ERROR)
        print(
            f"[xengine-ascendc] JIT build failed: {_ASCEND_EXT_ERROR}",
            file=sys.stderr,
            flush=True,
        )
        _ASCEND_EXT = None
        return None
    except Exception as exc:
        _ASCEND_EXT_ERROR = f"{type(exc).__name__}: {exc}"
        _ASCEND_EXT_FAILED_PROBE = (aot_ops_lib, effective_allow_build)
        if sentinel_dir is not None and build_fingerprint is not None:
            write_build_failure_sentinel(sentinel_dir, build_fingerprint, _ASCEND_EXT_ERROR)
        print(
            f"[xengine-ascendc] failed to load/build Ascend C ops: {_ASCEND_EXT_ERROR}",
            file=sys.stderr,
            flush=True,
        )
        _ASCEND_EXT = None
        return None


def is_ascendc_available(
    *, aot_ops_lib: str = "", allow_build: bool | None = None
) -> bool:
    return (
        get_ascend_ops_extension(aot_ops_lib=aot_ops_lib, allow_build=allow_build)
        is not None
    )


def last_ascendc_error() -> str:
    return _ASCEND_EXT_ERROR


def cast_weight_nz(weight: torch.Tensor, *, enable: bool = True) -> torch.Tensor:
    """Optionally cast 2D/3D linear/MoE weights to Ascend FRACTAL_NZ (format=29)."""
    if not enable or weight.device.type != "npu":
        return weight
    if not get_ascend_op_dispatch().nz_format_cast:
        return weight
    with suppress(Exception):
        import torch_npu

        if not _detect_soc_version().startswith("Ascend950"):
            torch.npu.config.allow_internal_format = True
        return torch_npu.npu_format_cast(weight.contiguous(), 29)
    return weight


def _get_w8a8_gemm_ws(device: torch.device, max_aic: int = 24) -> torch.Tensor:
    ws = _W8A8_GEMM_WS_CACHE.get(device)
    need = max(max_aic, 24) * 2 * 64 * 128
    if ws is None or ws.numel() < need:
        ws = torch.empty((need,), dtype=torch.int32, device=device)
        _W8A8_GEMM_WS_CACHE[device] = ws
    return ws


_TORCH_NPU_MOD: Any = None
_TORCH_NPU_CHECKED: bool = False
_NZ_FORMAT_CACHE: dict[tuple[int, int], bool] = {}


def _is_npu_fractal_nz(t: torch.Tensor) -> bool:
    global _TORCH_NPU_MOD, _TORCH_NPU_CHECKED
    if t.device.type != "npu":
        return False
    key = (id(t), t.data_ptr())
    cached = _NZ_FORMAT_CACHE.get(key)
    if cached is not None:
        return cached
    if not _TORCH_NPU_CHECKED:
        _TORCH_NPU_CHECKED = True
        with suppress(Exception):
            import torch_npu as _tnpu

            _TORCH_NPU_MOD = _tnpu
    if _TORCH_NPU_MOD is None:
        return False
    with suppress(Exception):
        is_nz = int(_TORCH_NPU_MOD.get_npu_format(t)) == 29
        if len(_NZ_FORMAT_CACHE) > 4096:
            _NZ_FORMAT_CACHE.clear()
        _NZ_FORMAT_CACHE[key] = is_nz
        return is_nz
    return False


_RAWOPS_BF16_GEMM_ENV: bool = os.environ.get("XENGINE_RAWOPS_GEMM", "1") != "0"
_RAWOPS_GEMM_ACTIVE: bool = True


def dense_bf16_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    out_f32: bool = False,
    no_aclnn: bool | None = None,
) -> torch.Tensor:
    """Dense BF16 GEMM (`[M, K] @ [K, N]` or `[B, M, K] @ [B, K, N]`) with rawops/Ascend C fast path."""
    use_standalone = (
        (get_ascend_op_dispatch().dense_bf16_gemm == "ascendc")
        if no_aclnn is None
        else bool(no_aclnn)
    )
    if (
        a.device.type == "npu"
        and a.dtype == torch.bfloat16
        and b.dtype == torch.bfloat16
        and a.dim() in (2, 3)
        and b.dim() == a.dim()
    ):
        ext = get_ascend_ops_extension()
        use_rawops_fast = (
            not use_standalone
            and _RAWOPS_BF16_GEMM_ENV
            and _RAWOPS_GEMM_ACTIVE
            and a.dim() == 2
            and not out_f32
            and ext is not None
            and ext.has_rawops_bf16_gemm()
            and 1 <= int(a.shape[0]) <= 64
            and (int(a.shape[1]) & 15) == 0
            and (int(b.shape[1]) & 15) == 0
            and 16 <= int(a.shape[1]) <= 65535
            and 16 <= int(b.shape[1]) <= 8192
            and (b.is_contiguous() or b.transpose(0, 1).is_contiguous())
        )
        if (use_standalone and ext is not None and ext.has_cube_bf16_gemm()) or use_rawops_fast:
            assert ext is not None
            a_c = a if a.is_contiguous() else a.contiguous()
            if a_c.dim() == 2:
                batch = 1
                m, k = int(a_c.shape[0]), int(a_c.shape[1])
                n = int(b.shape[1])
                if b.is_contiguous():
                    b_raw = b
                    trans_b = False
                elif b.transpose(0, 1).is_contiguous():
                    b_raw = b.transpose(0, 1)
                    trans_b = True
                else:
                    b_raw = b.contiguous()
                    trans_b = False
                out_shape: tuple[int, ...] = (m, n)
                b_is_nz = (
                    _is_npu_fractal_nz(b_raw)
                    if (
                        use_rawops_fast
                        or (
                            _RAWOPS_BF16_GEMM_ENV
                            and ext.has_rawops_bf16_gemm()
                            and not out_f32
                            and (k & 15) == 0
                            and (n & 15) == 0
                            and k <= 65535
                            and n <= 65535
                        )
                    )
                    else False
                )
            else:
                batch, m, k = int(a_c.shape[0]), int(a_c.shape[1]), int(a_c.shape[2])
                n = int(b.shape[2])
                if b.is_contiguous():
                    b_raw = b
                    trans_b = False
                elif b.transpose(1, 2).is_contiguous():
                    b_raw = b.transpose(1, 2)
                    trans_b = True
                else:
                    b_raw = b.contiguous()
                    trans_b = False
                out_shape = (batch, m, n)
                b_is_nz = False
            out_dtype = torch.float32 if out_f32 else torch.bfloat16
            if out is not None and out.is_contiguous() and out.dtype == out_dtype:
                c = out
            else:
                c = torch.empty(out_shape, dtype=out_dtype, device=a_c.device)
            ext.cube_bf16_gemm(
                a_c,
                b_raw,
                c,
                batch=batch,
                m=m,
                n=n,
                k=k,
                trans_b=trans_b,
                b_is_nz=b_is_nz,
                out_f32=out_f32,
            )
            if out is not None and c is not out:
                out.copy_(c)
                return out
            return c

    if a.dim() == 3:
        res = torch.bmm(a, b, out=out) if (out is not None and not out_f32) else torch.bmm(a, b)
    elif a.dim() == 2 and b.dim() == 2:
        res = torch.mm(a, b, out=out) if (out is not None and not out_f32) else torch.mm(a, b)
    elif out is not None and not out_f32:
        res = torch.matmul(a, b, out=out)
    else:
        res = torch.matmul(a, b)
    if out_f32 and res.dtype != torch.float32:
        res = res.float()
    if out is not None and res is not out:
        out.copy_(res)
        return out
    return res


def dense_dynamic_quant_i8(
    x: torch.Tensor,
    *,
    qx_out: torch.Tensor | None = None,
    scale_out: torch.Tensor | None = None,
    no_aclnn: bool | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row dynamic INT8 activation quantization with per-op Ascend C fallback."""
    dispatch = get_ascend_op_dispatch()
    use_standalone = (dispatch.dynamic_quant == "ascendc") if no_aclnn is None else bool(no_aclnn)
    if use_standalone and x.device.type == "npu" and x.dtype == torch.bfloat16:
        ext = get_ascend_ops_extension()
        if ext is not None and ext.has_dynamic_quant_i8():
            x_c = x if x.is_contiguous() else x.contiguous()
            rows = int(x_c.numel() // x_c.shape[-1])
            qx = (
                qx_out
                if (qx_out is not None and qx_out.is_contiguous())
                else torch.empty(x_c.shape, dtype=torch.int8, device=x_c.device)
            )
            sc = (
                scale_out
                if (scale_out is not None and scale_out.is_contiguous())
                else torch.empty((rows,), dtype=torch.float32, device=x_c.device)
            )
            ext.dynamic_quant_i8(x_c, qx, sc)
            return qx, sc

    if x.device.type == "npu" and (
        dispatch.dynamic_quant == "aclnn" or (no_aclnn is False and dispatch.has_torch_npu)
    ):
        import torch_npu

        qx, sc = torch_npu.npu_dynamic_quant(x)
        if qx_out is not None:
            qx_out.copy_(qx)
            qx = qx_out
        if scale_out is not None:
            scale_out.copy_(sc)
            sc = scale_out
        return qx, sc

    xf = x.float()
    amax = xf.abs().amax(dim=-1).clamp_min(1.0e-8)
    sc = amax / 127.0
    qx = torch.round(xf / sc.unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8)
    if qx_out is not None:
        qx_out.copy_(qx)
        qx = qx_out
    if scale_out is not None:
        scale_out.copy_(sc)
        sc = scale_out
    return qx, sc


def dense_w8a8_gemm(
    x_i8: torch.Tensor,
    w_i8: torch.Tensor,
    w_scale: torch.Tensor,
    x_scale: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    no_aclnn: bool | None = None,
) -> torch.Tensor:
    """Dense W8A8 INT8 GEMM (`[M, K] @ [K, N]` -> BF16) with per-op MIX Ascend C fallback."""
    dispatch = get_ascend_op_dispatch()
    use_standalone = (dispatch.dense_w8a8_gemm == "ascendc") if no_aclnn is None else bool(no_aclnn)
    if use_standalone and x_i8.device.type == "npu":
        ext = get_ascend_ops_extension()
        if ext is not None and ext.has_mix_w8a8_gemm():
            x_c = x_i8 if x_i8.is_contiguous() else x_i8.contiguous()
            m, k = int(x_c.shape[0]), int(x_c.shape[1])
            n = int(w_i8.shape[1])
            if w_i8.transpose(0, 1).is_contiguous():
                w_raw = w_i8.transpose(0, 1)
                trans_b = True
            elif w_i8.is_contiguous():
                w_raw = w_i8
                trans_b = False
            else:
                w_raw = w_i8.transpose(0, 1).contiguous()
                trans_b = True
            xs_c = (
                x_scale
                if (x_scale.is_contiguous() and x_scale.dtype == torch.float32)
                else x_scale.to(torch.float32).contiguous()
            )
            ws_is_bf16 = w_scale.dtype == torch.bfloat16
            wsc_c = w_scale if w_scale.is_contiguous() else w_scale.contiguous()
            c = (
                out
                if (out is not None and out.is_contiguous() and out.dtype == torch.bfloat16)
                else torch.empty((m, n), dtype=torch.bfloat16, device=x_c.device)
            )
            ws_i32 = _get_w8a8_gemm_ws(x_c.device, max_aic=max(ext._aiv_cores // 2, 24))
            ext.mix_w8a8_gemm(
                x_c,
                w_raw,
                xs_c,
                wsc_c,
                ws_i32,
                c,
                m=m,
                n=n,
                k=k,
                trans_b=trans_b,
                w_sc_is_bf16=ws_is_bf16,
            )
            if out is not None and c is not out:
                out.copy_(c)
                return out
            return c

    if x_i8.device.type == "npu" and (
        dispatch.dense_w8a8_gemm == "aclnn" or (no_aclnn is False and dispatch.has_torch_npu)
    ):
        import torch_npu

        res = torch_npu.npu_quant_matmul(
            x_i8,
            w_i8,
            w_scale,
            pertoken_scale=x_scale,
            output_dtype=torch.bfloat16,
        )
        if out is not None:
            out.copy_(res)
            return out
        return res

    acc = (
        torch.matmul(x_i8.float(), w_i8.float())
        * x_scale.float().unsqueeze(-1)
        * w_scale.float().unsqueeze(0)
    )
    res = acc.to(torch.bfloat16)
    if out is not None:
        out.copy_(res)
        return out
    return res


_MEGA_MOE_OPS_CACHE: tuple[Any, Any] | None = None
_MEGA_MOE_OPS_PROBED = False


def mega_moe_supports_shared_fusion(soc_version: str | None = None) -> bool:
    """Return True only on Ascend 950 (`arch35`) where `aclnnMegaMoe` executes shared experts."""
    from xengine_worker.ascend_config import (
        mega_moe_supports_shared_fusion as _supports_shared,
    )

    soc = _detect_soc_version() if soc_version is None else str(soc_version)
    return _supports_shared(soc)


def mega_moe_uses_mxfp4(soc_version: str | None = None) -> bool:
    """Return True on Ascend 950 (`arch35`) where `aclnnMegaMoe` uses native W4A8-MXFP4."""
    from xengine_worker.ascend_config import (
        mega_moe_uses_mxfp4 as _uses_mxfp4,
    )

    soc = _detect_soc_version() if soc_version is None else str(soc_version)
    return _uses_mxfp4(soc)


def resolve_ascend_dp_size(
    requested_dp: int,
    *,
    world_size: int,
    enable_dp_attn: bool,
    soc_version: str | None = None,
) -> int:
    """Resolve effective Attention DP size using the detected Ascend SoC."""
    from xengine_worker.ascend_config import (
        resolve_ascend_dp_size as _resolve_dp,
    )

    soc = _detect_soc_version() if soc_version is None else str(soc_version)
    return _resolve_dp(
        requested_dp,
        world_size=world_size,
        enable_dp_attn=enable_dp_attn,
        soc_version=soc,
    )


def resolve_sparse_attn_backend(
    requested: str,
    *,
    soc_version: str | None = None,
) -> str:
    """Resolve effective sparse attention backend using the detected Ascend SoC."""
    from xengine_worker.ascend_config import (
        resolve_sparse_attn_backend as _resolve_attn,
    )

    soc = _detect_soc_version() if soc_version is None else str(soc_version)
    return _resolve_attn(requested, soc_version=soc)


def _wrap_guarded_mega_moe(raw_fn: Any, *, soc_version: str | None = None) -> Any:
    from xengine_worker.ascend_config import wrap_guarded_mega_moe

    soc = _detect_soc_version() if soc_version is None else str(soc_version)
    return wrap_guarded_mega_moe(raw_fn, soc_version=soc)


def load_cann_mega_moe_ops() -> tuple[Any, Any] | None:
    """Lazily load CANN 9.2+ `cann_ops_transformer` MegaMoE (`get_symm_buffer_for_mega_moe`, `mega_moe`).

    Stubs top-level `cann_ops_transformer` package namespaces if not yet imported so only
    `mega_moe` and `comm_context` are compiled/loaded rather than all 35+ ops in the package.
    Returns `None` on CANN < 9.2 or when `cann_ops_transformer` cannot be built/loaded.
    """
    global _MEGA_MOE_OPS_CACHE, _MEGA_MOE_OPS_PROBED
    if _MEGA_MOE_OPS_PROBED:
        return _MEGA_MOE_OPS_CACHE
    _MEGA_MOE_OPS_PROBED = True
    try:
        import importlib
        import importlib.util
        import sys
        import types

        spec = importlib.util.find_spec("cann_ops_transformer")
        if spec is None or not spec.submodule_search_locations:
            return None
        root = str(next(iter(spec.submodule_search_locations)))
        if "cann_ops_transformer" not in sys.modules:
            for pkg, p in [
                ("cann_ops_transformer", root),
                ("cann_ops_transformer.ops", os.path.join(root, "ops")),
                ("cann_ops_transformer.ops.mc2", os.path.join(root, "ops", "mc2")),
                (
                    "cann_ops_transformer.ops.mc2.mega_moe",
                    os.path.join(root, "ops", "mc2", "mega_moe"),
                ),
            ]:
                if pkg not in sys.modules:
                    m = types.ModuleType(pkg)
                    m.__path__ = [p]
                    sys.modules[pkg] = m
        mm = importlib.import_module("cann_ops_transformer.ops.mc2.mega_moe.mega_moe")
        cc = importlib.import_module("cann_ops_transformer.ops.mc2.common.comm_context")
        if hasattr(cc, "comm_context_op_builder"):
            cc.comm_context_op_builder.load()
        _MEGA_MOE_OPS_CACHE = (
            mm.get_symm_buffer_for_mega_moe,
            _wrap_guarded_mega_moe(mm.mega_moe),
        )
    except Exception:
        _MEGA_MOE_OPS_CACHE = None
    return _MEGA_MOE_OPS_CACHE


# ---------------------------------------------------------------------------
# RMSNorm & Interleaved YaRN RoPE
# ---------------------------------------------------------------------------
