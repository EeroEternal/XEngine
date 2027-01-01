# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Deterministic path-resolution guard for `kernels_ascend.aclrt_runtime` package."""

from __future__ import annotations

from pathlib import Path

from xengine_worker.kernels_ascend import aclrt_runtime
from xengine_worker.kernels_ascend.aclrt_runtime import backends


def test_aclrt_runtime_pkg_dir_resolves_to_kernels_ascend(tmp_path: Path, monkeypatch) -> None:
    expected_kernels_ascend = (
        Path(__file__).resolve().parents[1] / "xengine_worker" / "kernels_ascend"
    )
    # Verify backends.__file__ parents[1] is kernels_ascend/ (not kernels_ascend/aclrt_runtime/).
    assert Path(backends.__file__).resolve().parents[1] == expected_kernels_ascend

    fake_pkg = tmp_path / "kernels_ascend"
    fake_prebuilt = fake_pkg / "prebuilt"
    fake_prebuilt.mkdir(parents=True)
    fake_so = fake_prebuilt / "libxengine_ascend_ops.so"
    fake_so.write_bytes(b"\x7fELF")

    # Point backends.__file__ into fake_pkg/aclrt_runtime/backends.py so resolve_aot_ops_library
    # exercises its default `Path(__file__).resolve().parents[1] / "prebuilt"` lookup.
    fake_backends_file = fake_pkg / "aclrt_runtime" / "backends.py"
    fake_backends_file.parent.mkdir(parents=True)
    fake_backends_file.write_text("", encoding="utf-8")
    monkeypatch.setattr(backends, "__file__", str(fake_backends_file))
    resolved = aclrt_runtime.resolve_aot_ops_library(soc_version="", cann_version="")
    assert resolved == fake_so


def test_dsv41_ascend_ops_csrc_dir_resolves_to_kernels_ascend_csrc() -> None:
    """Subpackage ext_and_gemm must resolve csrc_dir to kernels_ascend/csrc (parents[1])."""
    kernels_ascend = Path(__file__).resolve().parents[1] / "xengine_worker" / "kernels_ascend"
    ext_file = (kernels_ascend / "dsv41_ascend_ops" / "ext_and_gemm.py").resolve()
    assert ext_file.is_file()
    expected_csrc = (kernels_ascend / "csrc").resolve()
    resolved_csrc = ext_file.parents[1] / "csrc"
    assert resolved_csrc == expected_csrc
    assert (resolved_csrc / "CMakeLists.txt").is_file()
    src = ext_file.read_text(encoding="utf-8")
    assert 'csrc_dir = Path(__file__).resolve().parents[1] / "csrc"' in src
