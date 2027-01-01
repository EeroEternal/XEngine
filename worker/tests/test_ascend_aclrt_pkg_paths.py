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


def _collect_top_level_bindings(
    stmts: list[object],
    bound: set[str],
    declared_all: list[str],
) -> None:
    import ast

    for node in stmts:
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                bound.add(alias.asname or alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                bound.add(alias.asname or alias.name.split(".", 1)[0])
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            bound.add(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    if target.id == "__all__":
                        declared_all.extend(str(x) for x in ast.literal_eval(node.value))
                    else:
                        bound.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id != "__all__":
                bound.add(node.target.id)
        elif isinstance(node, ast.If):
            _collect_top_level_bindings(node.body, bound, declared_all)
            _collect_top_level_bindings(node.orelse, bound, declared_all)


def _scan_subpackage_exports(
    worker_root: Path,
    subpackages: dict[str, Path],
) -> list[str]:
    """Check both runtime bindings (`__init__.py` imports/defs + sibling modules) and `__all__` integrity."""
    import ast

    bound_exports: dict[str, set[str]] = {}
    violations: list[str] = []

    for mod, init_path in subpackages.items():
        tree = ast.parse(init_path.read_text(encoding="utf-8"), filename=str(init_path))
        bound: set[str] = set()
        declared_all: list[str] = []
        _collect_top_level_bindings(tree.body, bound, declared_all)

        # Python also resolves direct sibling submodule files under the package directory.
        bound.update(p.stem for p in init_path.parent.glob("*.py") if p.stem != "__init__")
        bound_exports[mod] = bound

        for sym in declared_all:
            if sym not in bound:
                violations.append(
                    f"[Ascend-PkgExport-02] `{mod}/__init__.py` lists `{sym}` in `__all__` "
                    "without binding it | `__all__` alone does not bind a runtime attribute | "
                    f"Fix: import/define `{sym}` in `{mod}/__init__.py` or remove it from `__all__`."
                )

    for py_path in sorted(worker_root.rglob("*.py")):
        if ".venv" in py_path.parts or "__pycache__" in py_path.parts:
            continue
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        rel = py_path.relative_to(worker_root).as_posix()
        for node in ast.walk(tree):
            if not isinstance(node, ast.ImportFrom):
                continue
            mod = node.module or ""
            for target_mod, allowed in bound_exports.items():
                short = target_mod.rsplit(".", 1)[1]
                if mod == target_mod or (node.level > 0 and mod == short):
                    for alias in node.names:
                        if alias.name != "*" and alias.name not in allowed:
                            violations.append(
                                f"[Ascend-PkgExport-01] {rel}:{node.lineno} imports `{alias.name}` "
                                f"from `{target_mod}` which is not bound in `__init__.py` | "
                                "missing runtime binding causes ImportError at model load time | "
                                f"Fix: bind `{alias.name}` and list it in `__all__` in `{target_mod}/__init__.py`."
                            )
    return violations


def test_ascend_ops_subpackage_cross_module_imports_all_exported() -> None:
    """Every symbol imported from modularized kernels_ascend & Ascend runner modules must be bound."""
    worker_root = Path(__file__).resolve().parents[1]
    ascend_root = worker_root / "xengine_worker" / "kernels_ascend"
    models_root = worker_root / "xengine_worker" / "models"
    subpackages = {
        f"xengine_worker.kernels_ascend.{name}": ascend_root / name / "__init__.py"
        for name in ("aclrt_runtime", "triton_mhc", "dsv41_ascend_ops", "qwen4_ascend_ops")
    }
    subpackages["xengine_worker.models._qwen4_ascend"] = (
        models_root / "_qwen4_ascend" / "__init__.py"
    )
    subpackages["xengine_worker.models.qwen4_ascend"] = models_root / "qwen4_ascend.py"
    subpackages["xengine_worker.models._deepseek_v41_ascend"] = (
        models_root / "_deepseek_v41_ascend" / "__init__.py"
    )
    subpackages["xengine_worker.models.deepseek_v41_ascend"] = (
        models_root / "deepseek_v41_ascend.py"
    )
    violations = _scan_subpackage_exports(worker_root, subpackages)
    assert not violations, "\n".join(violations)


def test_ascend_ops_subpackage_guard_rejects_unbound_all_entry(tmp_path: Path) -> None:
    """Negative control: keeping a name in `__all__` after deleting its import MUST still fail."""
    pkg_dir = tmp_path / "xengine_worker" / "kernels_ascend" / "qwen4_ascend_ops"
    pkg_dir.mkdir(parents=True)
    init_path = pkg_dir / "__init__.py"
    init_path.write_text('__all__ = ["cast_weight_nz"]\n', encoding="utf-8")

    caller_dir = tmp_path / "xengine_worker" / "models"
    caller_dir.mkdir(parents=True)
    (caller_dir / "qwen4_ascend.py").write_text(
        "from xengine_worker.kernels_ascend.qwen4_ascend_ops import cast_weight_nz\n",
        encoding="utf-8",
    )

    violations = _scan_subpackage_exports(
        tmp_path,
        {"xengine_worker.kernels_ascend.qwen4_ascend_ops": init_path},
    )
    assert any("[Ascend-PkgExport-01]" in v and "cast_weight_nz" in v for v in violations)
    assert any("[Ascend-PkgExport-02]" in v and "cast_weight_nz" in v for v in violations)


def _scan_runner_required_decorators(
    files: list[Path],
    required: dict[str, tuple[str, ...]],
) -> list[str]:
    """Verify required method decorators across an entry runner file and its mixin package."""
    import ast

    found: dict[str, tuple[str, list[str]]] = {}
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            for stmt in node.body:
                if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef):
                    decs = [ast.unparse(d) for d in stmt.decorator_list]
                    if stmt.name in required:
                        found[stmt.name] = (path.name, decs)

    violations: list[str] = []
    for method, expected_decs in sorted(required.items()):
        if method not in found:
            violations.append(
                f"[Ascend-RunnerDec-01] required method `{method}` not found across runner files "
                "| missing runner method breaks inference contract "
                f"| Fix: define `{method}` with decorators {expected_decs}."
            )
            continue
        fname, actual_decs = found[method]
        for dec in expected_decs:
            if dec not in actual_decs:
                violations.append(
                    f"[Ascend-RunnerDec-01] {fname}:{method} missing decorator `@{dec}` "
                    f"(found {actual_decs}) | dropping inference-mode decorators enables autograd "
                    "and breaks in-place inference tensor mutation "
                    f"| Fix: restore `@{dec}` on `{method}` in `{fname}`."
                )
    return violations


def test_ascend_runner_required_decorators_preserved_across_entry_and_mixins() -> None:
    """Entry file + mixin submodules must preserve all `@torch.inference_mode()` decorators."""
    models_root = Path(__file__).resolve().parents[1] / "xengine_worker" / "models"
    qwen4_files = [
        models_root / "qwen4_ascend.py",
        *sorted((models_root / "_qwen4_ascend").glob("*.py")),
    ]
    violations = _scan_runner_required_decorators(
        qwen4_files,
        {
            "encode_multimodal": ("torch.inference_mode()",),
            "launch": ("torch.inference_mode()",),
            "finish": ("torch.inference_mode()",),
        },
    )
    dsv41_files = [
        models_root / "deepseek_v41_ascend.py",
        *sorted((models_root / "_deepseek_v41_ascend").glob("*.py")),
    ]
    violations.extend(
        _scan_runner_required_decorators(
            dsv41_files,
            {
                "encode_multimodal": ("torch.inference_mode()",),
                "execute_kv_transfer": ("torch.inference_mode()",),
            },
        )
    )
    assert not violations, "\n".join(violations)


def test_ascend_runner_decorator_guard_rejects_missing_entry_or_mixin_decorator(
    tmp_path: Path,
) -> None:
    """Negative control: dropping `@torch.inference_mode()` in either entry or mixin fails."""
    entry = tmp_path / "qwen4_ascend.py"
    mixin = tmp_path / "launch_helpers.py"
    entry.write_text(
        "class Qwen4AscendStepRunner:\n"
        "    def launch(self): pass\n"
        "    @torch.inference_mode()\n"
        "    def encode_multimodal(self): pass\n",
        encoding="utf-8",
    )
    mixin.write_text(
        "class _Qwen4LaunchHelpersMixin:\n"
        "    def finish(self): pass\n",
        encoding="utf-8",
    )
    violations = _scan_runner_required_decorators(
        [entry, mixin],
        {
            "encode_multimodal": ("torch.inference_mode()",),
            "launch": ("torch.inference_mode()",),
            "finish": ("torch.inference_mode()",),
        },
    )
    assert any("[Ascend-RunnerDec-01]" in v and "qwen4_ascend.py:launch" in v for v in violations)
    assert any("[Ascend-RunnerDec-01]" in v and "launch_helpers.py:finish" in v for v in violations)
    assert not any("encode_multimodal" in v for v in violations)
