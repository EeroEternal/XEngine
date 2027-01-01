# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Deterministic ratchets and fault-injection tests for Ascend C-ABI launch status (#160).

Verifies:
1. Every `xengine_launch_*` entry point in `torch_bridge.cpp` returns `uint32_t`
   and checks every `ACLRT_LAUNCH_KERNEL(...)` and `aclrtMemcpyAsync(...)` call.
2. `CMakeLists.txt` links with `-Wl,--wrap=RegisterAscendBinary` and `torch_bridge.cpp`
   exports `__wrap_RegisterAscendBinary`, `xengine_ascend_ops_abi_version`, and
   `xengine_ascend_ops_registration_status`.
3. Every `xengine_launch_*` ctypes binding in `dsv41_ascend_ops/bridge_init.py` and
   `qwen4_ascend_ops/bridge_init.py` routes through `bind_launch_restype(...)` with
   zero `.restype = None` overrides on launch symbols.
4. Real `ctypes.CDLL` fault injection: ABI v2 raises `AscendKernelLaunchError`
   (`RuntimeError`) on `107000`, `107002`, `507000` and succeeds on `0`; legacy ABI v1
   `.so` emits a one-time warning and does not spuriously fail on uninitialized return
   registers.
5. Real `g++ -Wl,--wrap=RegisterAscendBinary` link test verifying `torch_bridge_status.hpp`
   converts CANN's silent null-handle `return 0` into explicit non-zero ACL error codes.
"""

from __future__ import annotations

import ctypes
import fnmatch
from pathlib import Path
import re
import shutil
import subprocess
import tomllib
from types import SimpleNamespace

import pytest

from xengine_worker.kernels_ascend import cabi_status
from xengine_worker.kernels_ascend.cabi_status import (
    ASCEND_OPS_LAUNCH_STATUS_ABI,
    AscendKernelLaunchError,
    bind_launch_restype,
    detect_launch_status_abi,
    get_registration_status,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
ASCEND_DIR = REPO_ROOT / "worker" / "xengine_worker" / "kernels_ascend"
CSRC_DIR = ASCEND_DIR / "csrc"
TORCH_BRIDGE_CPP = CSRC_DIR / "torch_bridge.cpp"
TORCH_BRIDGE_STATUS_HPP = CSRC_DIR / "torch_bridge_status.hpp"
CMAKELISTS_TXT = CSRC_DIR / "CMakeLists.txt"


def test_torch_bridge_cpp_all_launchers_return_uint32_and_check_acl_calls() -> None:
    src = TORCH_BRIDGE_CPP.read_text(encoding="utf-8")

    void_launchers = re.findall(r"^\s*void\s+(xengine_launch_[a-zA-Z0-9_]+)\s*\(", src, re.M)
    assert not void_launchers, (
        "[XEngine-AscendCABI-01] `void xengine_launch_*` definitions found in torch_bridge.cpp: "
        f"{void_launchers} | void launchers silently drop ACL launch failures (#160) "
        "| Fix: return `uint32_t` and wrap every `ACLRT_LAUNCH_KERNEL` with "
        "`XENGINE_RETURN_LAUNCH` or `XENGINE_CHECK_LAUNCH`."
    )

    u32_launchers = re.findall(r"^\s*uint32_t\s+(xengine_launch_[a-zA-Z0-9_]+)\s*\(", src, re.M)
    assert len(u32_launchers) >= 100, (
        f"Expected >= 100 uint32_t xengine_launch_* definitions, found {len(u32_launchers)}"
    )

    unchecked_launches: list[str] = []
    unchecked_memcpys: list[str] = []
    for lineno, line in enumerate(src.splitlines(), start=1):
        stripped = line.strip()
        if stripped.startswith("//"):
            continue
        if "ACLRT_LAUNCH_KERNEL(" in stripped:
            if (
                "XENGINE_RETURN_LAUNCH(ACLRT_LAUNCH_KERNEL(" not in stripped
                and "XENGINE_CHECK_LAUNCH(ACLRT_LAUNCH_KERNEL(" not in stripped
            ):
                unchecked_launches.append(f"torch_bridge.cpp:{lineno}: {stripped}")
        if "aclrtMemcpyAsync(" in stripped and "XENGINE_CHECK_ACL(aclrtMemcpyAsync(" not in stripped:
            unchecked_memcpys.append(f"torch_bridge.cpp:{lineno}: {stripped}")

    assert not unchecked_launches, (
        "[XEngine-AscendCABI-02] Unchecked `ACLRT_LAUNCH_KERNEL` calls in torch_bridge.cpp:\n"
        + "\n".join(unchecked_launches)
        + "\n| unchecked launches silently drop non-zero ACL error codes (#160) "
        "| Fix: wrap with `XENGINE_RETURN_LAUNCH(...)` or `XENGINE_CHECK_LAUNCH(...)`."
    )
    assert not unchecked_memcpys, (
        "[XEngine-AscendCABI-03] Unchecked `aclrtMemcpyAsync` calls in torch_bridge.cpp:\n"
        + "\n".join(unchecked_memcpys)
        + "\n| unchecked async host/device copies silently drop ACL error codes (#160) "
        "| Fix: wrap with `XENGINE_CHECK_ACL(...)`."
    )

    assert "uint32_t __wrap_RegisterAscendBinary(" in src
    assert "uint32_t xengine_ascend_ops_abi_version(" in src
    assert "uint32_t xengine_ascend_ops_registration_status(" in src

    cmake_src = CMAKELISTS_TXT.read_text(encoding="utf-8")
    assert "-Wl,--wrap=RegisterAscendBinary" in cmake_src, (
        "[XEngine-AscendCABI-04] CMakeLists.txt missing `-Wl,--wrap=RegisterAscendBinary` "
        "| required to catch CANN host_stub null-handle silent `return 0` (#160) "
        "| Fix: add `target_link_options(xengine_ascend_ops PRIVATE "
        '"-Wl,--wrap=RegisterAscendBinary")`.'
    )


def test_python_ascend_bindings_never_discard_launch_restype() -> None:
    violations: list[str] = []
    for py_path in sorted(ASCEND_DIR.rglob("*.py")):
        if py_path.name == "cabi_status.py":
            continue
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        src = py_path.read_text(encoding="utf-8")
        for lineno, line in enumerate(src.splitlines(), start=1):
            if re.search(r"xengine_launch_[a-zA-Z0-9_]+\.restype\s*=\s*None\b", line):
                violations.append(
                    f"[XEngine-AscendCABI-05] {rel}:{lineno}: `{line.strip()}` "
                    "| setting `.restype = None` discards uint32_t ACL launch status (#160) "
                    "| Fix: call `bind_launch_restype(lib.<sym>, '<sym>', abi_version=abi_version)`."
                )
            if re.search(r"_mix_w4a8\.restype\s*=\s*None\b", line):
                violations.append(
                    f"[XEngine-AscendCABI-05] {rel}:{lineno}: `{line.strip()}` "
                    "| setting `.restype = None` discards uint32_t ACL launch status (#160) "
                    "| Fix: call `bind_launch_restype(self._mix_w4a8, ..., abi_version=abi_version)`."
                )
    assert not violations, "\n".join(violations)

    for rel_bridge in (
        "dsv41_ascend_ops/bridge_init.py",
        "qwen4_ascend_ops/bridge_init.py",
    ):
        src = (ASCEND_DIR / rel_bridge).read_text(encoding="utf-8")
        argtype_syms = set(re.findall(r"lib\.(xengine_launch_[a-zA-Z0-9_]+)\.argtypes\s*=", src))
        bound_syms = set(
            re.findall(r"bind_launch_restype\(\s*lib\.(xengine_launch_[a-zA-Z0-9_]+)\s*,", src)
        )
        missing = sorted(argtype_syms - bound_syms)
        assert not missing, (
            f"[XEngine-AscendCABI-06] {rel_bridge}: launch symbols with `.argtypes` missing "
            f"`bind_launch_restype`: {missing} | Fix: replace `.restype` setup with "
            "`bind_launch_restype(lib.<sym>, '<sym>', abi_version=abi_version)`."
        )
        assert len(argtype_syms) >= 50


def test_cabi_status_mock_fault_injection_and_legacy_fallback(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cabi_status, "_WARNED_LEGACY_ABI_HANDLES", set())

    class _FakeCFunc:
        def __init__(self, rc: int) -> None:
            self._rc = rc
            self.argtypes: list[object] | None = None
            self.restype: object = ctypes.c_int
            self.errcheck: object = None

        def __call__(self, *args: object) -> object:
            if self.restype is None:
                return None
            if callable(self.errcheck):
                return self.errcheck(self._rc, self, args)
            return self._rc

    # ABI v2: success (0) and failure codes (107000, 107002, 507000)
    v2_lib = SimpleNamespace(
        _handle=2001,
        xengine_ascend_ops_abi_version=_FakeCFunc(ASCEND_OPS_LAUNCH_STATUS_ABI),
        xengine_ascend_ops_registration_status=_FakeCFunc(0),
        xengine_launch_ok=_FakeCFunc(0),
        xengine_launch_invalid_param=_FakeCFunc(107000),
        xengine_launch_ctx_null=_FakeCFunc(107002),
        xengine_launch_aicore_err=_FakeCFunc(507000),
    )
    abi = detect_launch_status_abi(v2_lib)
    assert abi == ASCEND_OPS_LAUNCH_STATUS_ABI
    assert get_registration_status(v2_lib) == 0

    bind_launch_restype(v2_lib.xengine_launch_ok, "xengine_launch_ok", abi_version=abi)
    assert v2_lib.xengine_launch_ok() == 0

    for attr, expected_rc in (
        ("xengine_launch_invalid_param", 107000),
        ("xengine_launch_ctx_null", 107002),
        ("xengine_launch_aicore_err", 507000),
    ):
        fn = getattr(v2_lib, attr)
        bind_launch_restype(fn, attr, abi_version=abi)
        with pytest.raises(AscendKernelLaunchError) as exc_info:
            fn()
        assert isinstance(exc_info.value, RuntimeError)
        assert exc_info.value.symbol_name == attr
        assert exc_info.value.acl_error == expected_rc
        assert attr in str(exc_info.value)
        assert f"aclError={expected_rc}" in str(exc_info.value)

    # Legacy ABI v1: missing abi_version -> warning once, restype=None, no spurious raise
    v1_lib = SimpleNamespace(
        _handle=1001,
        xengine_launch_legacy=_FakeCFunc(0xDEADBEEF),
    )
    assert detect_launch_status_abi(v1_lib) == 1
    assert get_registration_status(v1_lib) is None
    err1 = capsys.readouterr().err
    assert "ABI v1" in err1

    # Second detection on the same handle must not spam stderr
    assert detect_launch_status_abi(v1_lib) == 1
    assert capsys.readouterr().err == ""

    bind_launch_restype(v1_lib.xengine_launch_legacy, "xengine_launch_legacy", abi_version=1)
    assert v1_lib.xengine_launch_legacy.restype is None
    assert getattr(v1_lib.xengine_launch_legacy, "errcheck", None) is None
    assert v1_lib.xengine_launch_legacy() is None


def test_cabi_status_real_cdll_v2_and_legacy_v1(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cc = shutil.which("gcc") or shutil.which("cc")
    if cc is None:
        pytest.skip("C compiler not available for real ctypes.CDLL test")
    monkeypatch.setattr(cabi_status, "_WARNED_LEGACY_ABI_HANDLES", set())

    v2_c = tmp_path / "fake_v2.c"
    v2_so = tmp_path / "libfake_v2.so"
    v2_c.write_text(
        "#include <stdint.h>\n"
        "uint32_t xengine_ascend_ops_abi_version(void) { return 2u; }\n"
        "uint32_t xengine_ascend_ops_registration_status(void) { return 0u; }\n"
        "uint32_t xengine_launch_test_op(uint32_t injected_rc) { return injected_rc; }\n",
        encoding="utf-8",
    )
    res = subprocess.run(
        [cc, "-O2", "-shared", "-fPIC", str(v2_c), "-o", str(v2_so)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr

    lib_v2 = ctypes.CDLL(str(v2_so))
    abi_v2 = detect_launch_status_abi(lib_v2)
    assert abi_v2 == 2
    assert get_registration_status(lib_v2) == 0
    lib_v2.xengine_launch_test_op.argtypes = [ctypes.c_uint32]
    bind_launch_restype(lib_v2.xengine_launch_test_op, "xengine_launch_test_op", abi_version=abi_v2)
    assert lib_v2.xengine_launch_test_op(0) == 0
    for code in (107000, 107002, 507000):
        with pytest.raises(AscendKernelLaunchError, match=f"aclError={code}"):
            lib_v2.xengine_launch_test_op(code)

    v1_c = tmp_path / "fake_v1.c"
    v1_so = tmp_path / "libfake_v1.so"
    # Return non-zero garbage in eax/w0 to simulate a legacy `void` C function.
    v1_c.write_text(
        "#include <stdint.h>\n"
        "uint32_t xengine_launch_legacy_void(void) { return 0x12345678u; }\n",
        encoding="utf-8",
    )
    res = subprocess.run(
        [cc, "-O2", "-shared", "-fPIC", str(v1_c), "-o", str(v1_so)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr

    lib_v1 = ctypes.CDLL(str(v1_so))
    abi_v1 = detect_launch_status_abi(lib_v1)
    assert abi_v1 == 1
    assert "ABI v1" in capsys.readouterr().err
    lib_v1.xengine_launch_legacy_void.argtypes = []
    bind_launch_restype(
        lib_v1.xengine_launch_legacy_void, "xengine_launch_legacy_void", abi_version=abi_v1
    )
    assert lib_v1.xengine_launch_legacy_void() is None


def test_torch_bridge_status_wrap_register_ascend_binary_link_behavior(tmp_path: Path) -> None:
    cxx = shutil.which("g++")
    if cxx is None:
        pytest.skip("g++ not available for C++ wrap-linker test")

    (tmp_path / "acl").mkdir()
    (tmp_path / "acl" / "acl.h").write_text(
        "#pragma once\n"
        "#include <cstddef>\n"
        "#include <cstdint>\n"
        "typedef void* aclrtStream;\n"
        "typedef int aclError;\n",
        encoding="utf-8",
    )

    # Separate TUs mirroring CANN's `libascendc_runtime.a` (definition) and
    # generated `host_stub.cpp.o` (undefined external reference to `RegisterAscendBinary`).
    runtime_cpp = tmp_path / "ascendc_runtime_sim.cpp"
    runtime_cpp.write_text(
        "#include <cstddef>\n"
        "#include <cstdint>\n"
        "static uint32_t g_mode = 0u;\n"
        "static int g_dummy_handle = 42;\n"
        'extern "C" void sim_set_mode(uint32_t m) { g_mode = m; }\n'
        'extern "C" uint32_t RegisterAscendBinary(\n'
        "    const char*, size_t, uint32_t, void** handle) {\n"
        "    if (g_mode == 1u) { *handle = nullptr; return 107000u; }\n"
        "    if (g_mode == 2u) { *handle = nullptr; return 0u; }\n"
        "    *handle = &g_dummy_handle;\n"
        "    return 0u;\n"
        "}\n",
        encoding="utf-8",
    )
    stub_cpp = tmp_path / "host_stub_sim.cpp"
    stub_cpp.write_text(
        "#include <cstddef>\n"
        "#include <cstdint>\n"
        'extern "C" uint32_t RegisterAscendBinary(\n'
        "    const char*, size_t, uint32_t, void** handle);\n"
        'extern "C" uint32_t sim_host_stub_register(void** out_handle) {\n'
        '    return RegisterAscendBinary("bin", 3u, 0u, out_handle);\n'
        "}\n",
        encoding="utf-8",
    )

    harness_cpp = tmp_path / "harness.cpp"
    harness_cpp.write_text(
        '#include "torch_bridge_status.hpp"\n'
        "#include <cassert>\n"
        'extern "C" void sim_set_mode(uint32_t m);\n'
        'extern "C" uint32_t sim_host_stub_register(void** out_handle);\n'
        'extern "C" uint32_t __wrap_RegisterAscendBinary(\n'
        "    const char* fileBuf, size_t fileSize, uint32_t type, void** handle) {\n"
        "    uint32_t ret = __real_RegisterAscendBinary(fileBuf, fileSize, type, handle);\n"
        "    return xengine_ascend_status::record_register_binary_result(ret, handle);\n"
        "}\n"
        "static void reset_state() {\n"
        "    xengine_ascend_status::register_error().store(0u);\n"
        "    xengine_ascend_status::register_ok_count().store(0u);\n"
        "}\n"
        "int main() {\n"
        "    // 1. Registration never ran -> silent rc=0 becomes kErrContextNull (107002)\n"
        "    reset_state();\n"
        "    assert(xengine_ascend_status::finalize_launch_rc(0u) == 107002u);\n"
        "    assert(xengine_ascend_status::finalize_launch_rc(507000u) == 507000u);\n"
        "    // 2. RegisterAscendBinary returns 107000 -> finalize_launch_rc(0) returns 107000\n"
        "    reset_state();\n"
        "    void* h = nullptr;\n"
        "    sim_set_mode(1u);\n"
        "    assert(sim_host_stub_register(&h) == 107000u);\n"
        "    assert(h == nullptr);\n"
        "    assert(xengine_ascend_status::finalize_launch_rc(0u) == 107000u);\n"
        "    // 3. RegisterAscendBinary returns 0 with null handle -> kErrInvalidHandle (107000)\n"
        "    reset_state();\n"
        "    sim_set_mode(2u);\n"
        "    assert(sim_host_stub_register(&h) == 0u);\n"
        "    assert(xengine_ascend_status::finalize_launch_rc(0u) == 107000u);\n"
        "    // 4. RegisterAscendBinary returns 0 with valid handle -> 0 on ok, 507000 on err\n"
        "    reset_state();\n"
        "    sim_set_mode(0u);\n"
        "    assert(sim_host_stub_register(&h) == 0u);\n"
        "    assert(h != nullptr);\n"
        "    assert(xengine_ascend_status::finalize_launch_rc(0u) == 0u);\n"
        "    assert(xengine_ascend_status::finalize_launch_rc(507000u) == 507000u);\n"
        "    return 0;\n"
        "}\n",
        encoding="utf-8",
    )

    bin_path = tmp_path / "test_wrap_status"
    build = subprocess.run(
        [
            cxx,
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(tmp_path),
            "-I",
            str(CSRC_DIR),
            str(runtime_cpp),
            str(stub_cpp),
            str(harness_cpp),
            "-Wl,--wrap=RegisterAscendBinary",
            "-ldl",
            "-o",
            str(bin_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr


def test_ascend_csrc_local_includes_covered_by_pyproject_package_data() -> None:
    pyproject_path = REPO_ROOT / "worker" / "pyproject.toml"
    pyproject = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    pkg_data = pyproject["tool"]["setuptools"]["package-data"]
    patterns: list[str] = list(pkg_data.get("xengine_worker.kernels_ascend", []))
    assert patterns, "missing package-data for xengine_worker.kernels_ascend in worker/pyproject.toml"

    def _is_packaged(rel_to_ascend_pkg: str) -> bool:
        return any(fnmatch.fnmatch(rel_to_ascend_pkg, pat) for pat in patterns)

    # 1. Every tracked source/header/CMake file under kernels_ascend/csrc/ must match package-data.
    required_files: set[Path] = set()
    for p in sorted(CSRC_DIR.rglob("*")):
        if not p.is_file():
            continue
        if "build" in p.relative_to(CSRC_DIR).parts:
            continue
        if p.name == "CMakeLists.txt" or p.suffix in {".cpp", ".cc", ".c", ".hpp", ".h"}:
            required_files.add(p)

    # 2. Every local `#include "..."` that resolves inside kernels_ascend/csrc/ must be packaged.
    local_includes: list[tuple[Path, Path]] = []
    for src_path in sorted(required_files):
        if src_path.suffix not in {".cpp", ".cc", ".c", ".hpp", ".h"}:
            continue
        text = src_path.read_text(encoding="utf-8")
        for inc in re.findall(r'^\s*#include\s+"([^"]+)"', text, re.M):
            candidate = (src_path.parent / inc).resolve()
            if candidate.is_file() and CSRC_DIR.resolve() in candidate.parents:
                local_includes.append((src_path, candidate))
                required_files.add(candidate)

    assert any(dst.name == "torch_bridge_status.hpp" for _, dst in local_includes), (
        "expected torch_bridge.cpp to locally include torch_bridge_status.hpp"
    )

    missing: list[str] = []
    for req_path in sorted(required_files):
        rel = req_path.relative_to(ASCEND_DIR).as_posix()
        if not _is_packaged(rel):
            missing.append(rel)

    assert not missing, (
        f"[XEngine-AscendCABI-07] Ascend csrc files/local headers missing from "
        f"worker/pyproject.toml package-data (`xengine_worker.kernels_ascend`): {missing} "
        "| wheel installs fail Ascend JIT compilation when local headers are omitted "
        "| Fix: add matching globs (e.g. `csrc/*.hpp`) to "
        '`[tool.setuptools.package-data]."xengine_worker.kernels_ascend"`.'
    )
