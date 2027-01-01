# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Deterministic CPU tests for Ascend C JIT/AOT build hygiene & opt-out (#159)."""

from __future__ import annotations

import importlib
import os
from pathlib import Path
import stat
import subprocess
import sys
import types

import pytest

from xengine_worker.kernels_ascend import jit_build

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKER_DIR = REPO_ROOT / "worker" / "xengine_worker"


def _make_executable(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def _import_ext_and_gemm_with_mock_torch(monkeypatch: pytest.MonkeyPatch):
    """Import `ext_and_gemm` even in CPU-only CI environments without PyTorch."""
    used_fake_torch = False
    if "torch" not in sys.modules:
        try:
            importlib.import_module("torch")
        except ImportError:
            used_fake_torch = True
            fake_torch = types.ModuleType("torch")
            fake_torch.__path__ = []
            fake_torch.Tensor = object
            fake_torch.device = object
            fake_torch.dtype = object
            fake_torch.bfloat16 = "bfloat16"
            fake_torch.float16 = "float16"
            fake_torch.float32 = "float32"
            fake_torch.int8 = "int8"
            fake_torch.int32 = "int32"
            fake_torch.int64 = "int64"
            fake_torch.uint8 = "uint8"
            fake_nn = types.ModuleType("torch.nn")
            fake_nn.__path__ = []
            fake_f = types.ModuleType("torch.nn.functional")
            fake_nn.functional = fake_f
            fake_torch.nn = fake_nn
            monkeypatch.setitem(sys.modules, "torch", fake_torch)
            monkeypatch.setitem(sys.modules, "torch.nn", fake_nn)
            monkeypatch.setitem(sys.modules, "torch.nn.functional", fake_f)
    before = set(sys.modules)
    mod = importlib.import_module("xengine_worker.kernels_ascend.dsv41_ascend_ops.ext_and_gemm")
    if used_fake_torch:
        for name in list(sys.modules):
            if name not in before and name.startswith(
                "xengine_worker.kernels_ascend.dsv41_ascend_ops"
            ):
                monkeypatch.setitem(sys.modules, name, sys.modules[name])
    return mod


def test_resolve_cmake_compilers_derives_c_compiler_when_cc_is_cxx_driver(tmp_path: Path) -> None:
    bin_dir = tmp_path / "toolchain" / "bin"
    cxx = _make_executable(bin_dir / "aarch64-conda-linux-gnu-g++")
    cc = _make_executable(bin_dir / "aarch64-conda-linux-gnu-gcc")

    c_comp, cxx_comp = jit_build.resolve_cmake_compilers({"CC": str(cxx), "PATH": ""})
    assert c_comp == str(cc)
    assert cxx_comp == str(cxx)

    env = jit_build.build_cmake_env({"CC": str(cxx), "FOO": "bar"}, c_comp, cxx_comp)
    assert env["CC"] == str(cc)
    assert env["CXX"] == str(cxx)
    assert env["FOO"] == "bar"

    # Missing sibling falls back to PATH gcc/cc instead of leaking C++ driver into CC.
    fallback_bin = tmp_path / "sysbin"
    sys_gcc = _make_executable(fallback_bin / "gcc")
    orphan_cxx = _make_executable(tmp_path / "orphan" / "custom-clang++")
    c2, cxx2 = jit_build.resolve_cmake_compilers(
        {"CC": str(orphan_cxx), "PATH": str(fallback_bin)}
    )
    assert c2 == str(sys_gcc)
    assert cxx2 == str(orphan_cxx)
    assert not jit_build.is_cxx_compiler_driver(c2)


def test_prepare_jit_source_and_build_dirs_stages_dot_directory_paths(tmp_path: Path) -> None:
    cann_root = tmp_path / "cann"
    cann_root.mkdir()
    stage_base = tmp_path / "stage_root"

    # Clean non-dot path builds in-place.
    plain_csrc = tmp_path / "plain" / "csrc"
    plain_csrc.mkdir(parents=True)
    (plain_csrc / "CMakeLists.txt").write_text("project(test)\n", encoding="utf-8")
    eff_src, eff_build, staged = jit_build.prepare_jit_source_and_build_dirs(
        plain_csrc, soc_version="Ascend910_9362", cann_root=cann_root, stage_base_override=stage_base
    )
    assert staged is False
    assert eff_src == plain_csrc.resolve()
    assert eff_build == plain_csrc.resolve() / "build"

    # Dot-directory path (e.g. /home/.ernest/...) is mirrored to a dot-free staging directory.
    dot_csrc = tmp_path / ".ernest" / "github" / "XEngine" / "csrc"
    (dot_csrc / "build").mkdir(parents=True)
    (dot_csrc / "CMakeLists.txt").write_text("project(test)\n", encoding="utf-8")
    (dot_csrc / "kernel.cpp").write_text("int k() { return 1; }\n", encoding="utf-8")
    (dot_csrc / "build" / "stale.o").write_text("ignore", encoding="utf-8")
    assert jit_build.has_dot_path_component(dot_csrc) is True

    eff_src2, eff_build2, staged2 = jit_build.prepare_jit_source_and_build_dirs(
        dot_csrc, soc_version="Ascend910_9362", cann_root=cann_root, stage_base_override=stage_base
    )
    assert staged2 is True
    assert not jit_build.has_dot_path_component(eff_src2)
    assert not jit_build.has_dot_path_component(eff_build2)
    assert (eff_src2 / "CMakeLists.txt").is_file()
    assert (eff_src2 / "kernel.cpp").is_file()
    assert not (eff_src2 / "build").exists()

    # Removing a file from source prunes it from staging on subsequent sync.
    (dot_csrc / "kernel.cpp").unlink()
    jit_build.prepare_jit_source_and_build_dirs(
        dot_csrc, soc_version="Ascend910_9362", cann_root=cann_root, stage_base_override=stage_base
    )
    assert not (eff_src2 / "kernel.cpp").exists()


def test_enable_ascendc_ops_false_never_invokes_subprocess_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Acceptance test (#159): XENGINE_ASCEND_ENABLE_ASCENDC_OPS=0 / allow_build=False makes 0 cmake calls."""
    ext_mod = _import_ext_and_gemm_with_mock_torch(monkeypatch)
    monkeypatch.setattr(ext_mod, "_ASCEND_EXT", None)
    monkeypatch.setattr(ext_mod, "_ASCEND_EXT_TRIED", False)
    monkeypatch.setattr(ext_mod, "_ASCEND_EXT_ERROR", "")
    monkeypatch.setattr(ext_mod, "_ASCEND_EXT_PATH", "")
    monkeypatch.setattr(ext_mod, "_ASCEND_OP_DISPATCH", None)

    import xengine_worker.kernels_ascend.aclrt_runtime as aclrt_mod

    monkeypatch.setattr(aclrt_mod, "resolve_aot_ops_library", lambda **_kw: None)
    monkeypatch.setattr(aclrt_mod, "detect_cann_version", lambda: "9.0.1")
    monkeypatch.setattr(ext_mod, "_find_cann_root", lambda: tmp_path / "cann")
    monkeypatch.setattr(ext_mod, "_detect_soc_version", lambda: "Ascend910_9362")

    calls: list[object] = []

    def _forbid_subprocess(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("subprocess.run must not be called when Ascend C build is disabled")

    monkeypatch.setattr(ext_mod.subprocess, "run", _forbid_subprocess)

    # 1) Env switch = 0 suppresses build across extension, dispatch, and availability checks.
    monkeypatch.setenv("XENGINE_ASCEND_ENABLE_ASCENDC_OPS", "0")
    assert ext_mod.get_ascend_ops_extension() is None
    dispatch = ext_mod.get_ascend_op_dispatch(refresh=True)
    assert dispatch.has_aot_ext is False
    assert ext_mod.is_ascendc_available() is False
    assert calls == []
    assert "disabled" in ext_mod.last_ascendc_error().lower()

    # 2) Explicit allow_build=False suppresses build even when env switch is enabled.
    monkeypatch.setenv("XENGINE_ASCEND_ENABLE_ASCENDC_OPS", "1")
    monkeypatch.setattr(ext_mod, "_ASCEND_EXT_TRIED", False)
    assert ext_mod.get_ascend_ops_extension(allow_build=False) is None
    assert ext_mod.get_ascend_op_dispatch(refresh=True, allow_build=False).has_aot_ext is False
    assert ext_mod.is_ascendc_available(allow_build=False) is False
    assert calls == []


def test_jit_build_sanitizes_cc_stages_dot_csrc_captures_stderr_and_caches_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ext_mod = _import_ext_and_gemm_with_mock_torch(monkeypatch)
    monkeypatch.setattr(ext_mod, "_ASCEND_EXT", None)
    monkeypatch.setattr(ext_mod, "_ASCEND_EXT_TRIED", False)
    monkeypatch.setattr(ext_mod, "_ASCEND_EXT_ERROR", "")
    monkeypatch.setattr(ext_mod, "_ASCEND_EXT_PATH", "")
    monkeypatch.setattr(ext_mod, "_ASCEND_OP_DISPATCH", None)

    # Create a dot-prefixed checkout layout + C++ compiler set in CC.
    dot_pkg = tmp_path / ".ernest" / "kernels_ascend"
    dot_csrc = dot_pkg / "csrc"
    dot_csrc.mkdir(parents=True)
    (dot_csrc / "CMakeLists.txt").write_text("project(xengine_ascend_ops)\n", encoding="utf-8")
    fake_ext_file = dot_pkg / "dsv41_ascend_ops" / "ext_and_gemm.py"
    fake_ext_file.parent.mkdir(parents=True)
    fake_ext_file.write_text("", encoding="utf-8")

    tc_bin = tmp_path / "gcc_env" / "bin"
    fake_cxx = _make_executable(tc_bin / "aarch64-conda-linux-gnu-g++")
    fake_cc = _make_executable(tc_bin / "aarch64-conda-linux-gnu-gcc")
    cann_root = tmp_path / "cann-9.0.1"
    cann_root.mkdir()
    stage_base = tmp_path / "clean_stage"

    monkeypatch.setenv("XENGINE_ASCEND_ENABLE_ASCENDC_OPS", "1")
    monkeypatch.setenv("CC", str(fake_cxx))
    monkeypatch.delenv("CXX", raising=False)
    monkeypatch.setattr(ext_mod, "__file__", str(fake_ext_file))
    monkeypatch.setattr(ext_mod, "_find_cann_root", lambda: cann_root)
    monkeypatch.setattr(ext_mod, "_detect_soc_version", lambda: "Ascend910_9362")
    monkeypatch.setattr(ext_mod, "_resolve_cmake_soc_version", lambda soc, _root: soc)
    monkeypatch.setattr(
        ext_mod,
        "prepare_jit_source_and_build_dirs",
        lambda csrc_dir, **kw: jit_build.prepare_jit_source_and_build_dirs(
            csrc_dir, stage_base_override=stage_base, **kw
        ),
    )

    import xengine_worker.kernels_ascend.aclrt_runtime as aclrt_mod

    monkeypatch.setattr(aclrt_mod, "resolve_aot_ops_library", lambda **_kw: None)
    monkeypatch.setattr(aclrt_mod, "detect_cann_version", lambda: "9.0.1")

    seen_calls: list[tuple[list[str], dict[str, str]]] = []

    def _failing_cmake(cmd, **kwargs):
        seen_calls.append((list(cmd), dict(kwargs.get("env") or {})))
        raise subprocess.CalledProcessError(
            returncode=1,
            cmd=cmd,
            output="",
            stderr="CMake Error: simulated failure\nTooFewObj: no objects\n",
        )

    monkeypatch.setattr(ext_mod.subprocess, "run", _failing_cmake)

    assert ext_mod.get_ascend_ops_extension() is None
    assert len(seen_calls) == 1
    cmd, env = seen_calls[0]
    assert f"-DCMAKE_C_COMPILER={fake_cc}" in cmd
    assert f"-DCMAKE_CXX_COMPILER={fake_cxx}" in cmd
    assert env["CC"] == str(fake_cc)
    assert env["CXX"] == str(fake_cxx)
    s_idx = cmd.index("-S") + 1
    b_idx = cmd.index("-B") + 1
    assert not jit_build.has_dot_path_component(Path(cmd[s_idx]))
    assert not jit_build.has_dot_path_component(Path(cmd[b_idx]))
    err = ext_mod.last_ascendc_error()
    assert "simulated failure" in err and "TooFewObj" in err

    # Simulate a fresh worker process start: sentinel skips doomed retry automatically.
    monkeypatch.setattr(ext_mod, "_ASCEND_EXT_TRIED", False)
    monkeypatch.setattr(ext_mod, "_ASCEND_EXT_ERROR", "")
    assert ext_mod.get_ascend_ops_extension() is None
    assert len(seen_calls) == 1
    assert "cached JIT build failure" in ext_mod.last_ascendc_error()
    assert "TooFewObj" in ext_mod.last_ascendc_error()

    # Modifying a csrc file invalidates the sentinel fingerprint and retries once.
    (dot_csrc / "CMakeLists.txt").write_text("project(xengine_ascend_ops_v2)\n", encoding="utf-8")
    os.utime(dot_csrc / "CMakeLists.txt", None)
    monkeypatch.setattr(ext_mod, "_ASCEND_EXT_TRIED", False)
    assert ext_mod.get_ascend_ops_extension() is None
    assert len(seen_calls) == 2

    # Explicit force_rebuild=True also bypasses the sentinel.
    assert ext_mod.get_ascend_ops_extension(force_rebuild=True) is None
    assert len(seen_calls) == 3


def test_ascend_runners_and_aot_script_wire_allow_build_and_error_visibility() -> None:
    init_runner = (WORKER_DIR / "models" / "_deepseek_v41_ascend" / "init_runner.py").read_text(
        encoding="utf-8"
    )
    assert "allow_build=self.ascend_cfg.enable_ascendc_ops" in init_runner
    assert "ascend_ops.last_ascendc_error()" in init_runner

    qwen4_init = (WORKER_DIR / "models" / "_qwen4_ascend" / "init_alloc.py").read_text(
        encoding="utf-8"
    )
    assert "allow_build=self.ascend_cfg.enable_ascendc_ops" in qwen4_init

    aot_script = REPO_ROOT / "scripts" / "build_ascend_aot.sh"
    res = subprocess.run(["bash", "-n", str(aot_script)], capture_output=True, text=True)
    assert res.returncode == 0, f"build_ascend_aot.sh syntax error: {res.stderr}"
    script_src = aot_script.read_text(encoding="utf-8")
    assert "-DCMAKE_C_COMPILER=" in script_src
    assert "-DCMAKE_CXX_COMPILER=" in script_src
    assert "xengine-ascend-aot-" in script_src
