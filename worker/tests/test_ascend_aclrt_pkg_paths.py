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


def test_ascend_ops_subpackage_cross_module_imports_all_exported() -> None:
    """Every symbol imported from modularized kernels_ascend subpackages must be exported by __init__.py."""
    import ast

    worker_root = Path(__file__).resolve().parents[1]
    ascend_root = worker_root / "xengine_worker" / "kernels_ascend"
    subpackages = {
        f"xengine_worker.kernels_ascend.{name}": ascend_root / name / "__init__.py"
        for name in ("aclrt_runtime", "triton_mhc", "dsv41_ascend_ops", "qwen4_ascend_ops")
    }

    exports: dict[str, set[str]] = {}
    for mod, init_path in subpackages.items():
        tree = ast.parse(init_path.read_text(encoding="utf-8"), filename=str(init_path))
        names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    names.add(alias.asname or alias.name)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id == "__all__":
                        names.update(ast.literal_eval(node.value))
        # Python also resolves direct sibling submodule files under the package directory.
        names.update(p.stem for p in init_path.parent.glob("*.py") if p.stem != "__init__")
        exports[mod] = names

    violations: list[str] = []
    for py_path in sorted(worker_root.rglob("*.py")):
        if ".venv" in py_path.parts or "__pycache__" in py_path.parts:
            continue
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        rel = py_path.relative_to(worker_root).as_posix()
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            mod = node.module or ""
            for target_mod, allowed in exports.items():
                short = target_mod.rsplit(".", 1)[1]
                if mod == target_mod or (node.level > 0 and mod == short):
                    for alias in node.names:
                        if alias.name != "*" and alias.name not in allowed:
                            violations.append(
                                f"[Ascend-PkgExport-01] {rel}:{node.lineno} imports `{alias.name}` "
                                f"from `{target_mod}` which is not exported in `__init__.py` | "
                                "missing re-export causes ImportError at model load time | "
                                f"Fix: re-export `{alias.name}` and add it to `__all__` in `{target_mod}/__init__.py`."
                            )
    assert not violations, "\n".join(violations)
