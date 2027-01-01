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


def _scan_helper_call_args_definitely_bound(
    source: str,
    *,
    rel_path: str,
    method_name: str,
    helper_prefixes: tuple[str, ...],
) -> list[str]:
    """CFG must-assign check: every local passed to `self.<helper>(...)` must be definitely bound."""
    import ast

    tree = ast.parse(source, filename=rel_path)
    fn: ast.FunctionDef | None = None
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            for stmt in node.body:
                if isinstance(stmt, ast.FunctionDef) and stmt.name == method_name:
                    fn = stmt
                    break
    if fn is None:
        return [
            f"[Ascend-HelperArg-01] {rel_path}: method `{method_name}` not found "
            "| cannot verify extracted helper call-site argument bindings "
            f"| Fix: restore `{method_name}` or update the guard target."
        ]

    mod_globals: set[str] = {
        "None",
        "True",
        "False",
        "len",
        "range",
        "int",
        "float",
        "bool",
        "str",
        "list",
        "dict",
        "tuple",
        "set",
        "min",
        "max",
        "sum",
        "any",
        "all",
        "isinstance",
        "enumerate",
        "zip",
    }
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            for a in node.names:
                mod_globals.add(a.asname or a.name)
        elif isinstance(node, ast.Import):
            for a in node.names:
                mod_globals.add(a.asname or a.name.split(".", 1)[0])
        elif isinstance(node, ast.FunctionDef | ast.ClassDef):
            mod_globals.add(node.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    mod_globals.add(t.id)

    def _targets(target: ast.AST) -> set[str]:
        out: set[str] = set()
        if isinstance(target, ast.Name):
            out.add(target.id)
        elif isinstance(target, ast.Tuple | ast.List):
            for elt in target.elts:
                out |= _targets(elt)
        elif isinstance(target, ast.Starred):
            out |= _targets(target.value)
        return out

    def _exits(body: list[ast.stmt]) -> bool:
        return bool(body) and isinstance(
            body[-1], ast.Return | ast.Raise | ast.Continue | ast.Break
        )

    violations: list[str] = []

    def _check_expr(expr: ast.AST | None, bound: set[str]) -> None:
        if expr is None:
            return
        for n in ast.walk(expr):
            if (
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute)
                and isinstance(n.func.value, ast.Name)
                and n.func.value.id == "self"
                and any(n.func.attr.startswith(p) for p in helper_prefixes)
            ):
                for arg in n.args:
                    for nm in ast.walk(arg):
                        if (
                            isinstance(nm, ast.Name)
                            and isinstance(nm.ctx, ast.Load)
                            and nm.id not in bound
                            and nm.id not in mod_globals
                        ):
                            violations.append(
                                f"[Ascend-HelperArg-01] {rel_path}:{n.lineno} `{method_name}` passes "
                                f"conditionally-bound local `{nm.id}` to `self.{n.func.attr}` "
                                "| Python evaluates call arguments eagerly and raises UnboundLocalError "
                                "when the defining branch is skipped "
                                f"| Fix: remove unused `{nm.id}` from `self.{n.func.attr}` or bind it on all paths."
                            )
                for kw in n.keywords:
                    for nm in ast.walk(kw.value):
                        if (
                            isinstance(nm, ast.Name)
                            and isinstance(nm.ctx, ast.Load)
                            and nm.id not in bound
                            and nm.id not in mod_globals
                        ):
                            violations.append(
                                f"[Ascend-HelperArg-01] {rel_path}:{n.lineno} `{method_name}` passes "
                                f"conditionally-bound local `{nm.id}` as `{kw.arg}=` to `self.{n.func.attr}` "
                                "| Python evaluates call arguments eagerly and raises UnboundLocalError "
                                "when the defining branch is skipped "
                                f"| Fix: remove unused `{kw.arg}` from `self.{n.func.attr}` or bind it on all paths."
                            )

    def _walk(stmts: list[ast.stmt], cur: set[str]) -> set[str]:
        bound = set(cur)
        for s in stmts:
            if isinstance(s, ast.Assign):
                _check_expr(s.value, bound)
                for t in s.targets:
                    bound |= _targets(t)
            elif isinstance(s, ast.AnnAssign):
                _check_expr(s.value, bound)
                if s.value is not None:
                    bound |= _targets(s.target)
            elif isinstance(s, ast.AugAssign):
                _check_expr(s.value, bound)
                bound |= _targets(s.target)
            elif isinstance(s, ast.Expr | ast.Return):
                _check_expr(s.value, bound)
            elif isinstance(s, ast.FunctionDef):
                bound.add(s.name)
            elif isinstance(s, ast.Import):
                for a in s.names:
                    bound.add(a.asname or a.name.split(".", 1)[0])
            elif isinstance(s, ast.ImportFrom):
                for a in s.names:
                    bound.add(a.asname or a.name)
            elif isinstance(s, ast.If):
                _check_expr(s.test, bound)
                b1 = _walk(s.body, bound)
                b2 = _walk(s.orelse, bound) if s.orelse else set(bound)
                if _exits(s.body) and not _exits(s.orelse):
                    bound = b2
                elif _exits(s.orelse) and not _exits(s.body):
                    bound = b1
                else:
                    bound = b1 & b2
            elif isinstance(s, ast.For):
                _check_expr(s.iter, bound)
                _walk(s.body, bound | _targets(s.target))
            elif isinstance(s, ast.With):
                w_in = set(bound)
                for item in s.items:
                    _check_expr(item.context_expr, w_in)
                    if item.optional_vars is not None:
                        w_in |= _targets(item.optional_vars)
                bound = _walk(s.body, w_in)
        return bound

    init_bound = {a.arg for a in fn.args.args + fn.args.kwonlyargs}
    _walk(fn.body, init_bound)
    return violations


def test_ascend_extracted_helper_call_args_definitely_bound() -> None:
    """Every local passed to extracted Ascend runner helpers must be definitely bound on all paths."""
    models_root = Path(__file__).resolve().parents[1] / "xengine_worker" / "models"
    targets = [
        ("_deepseek_v41_ascend/backbone.py", "_forward_backbone", ("_forward_",)),
        ("_qwen4_ascend/backbone.py", "_forward_backbone", ("_forward_",)),
        ("qwen4_ascend.py", "launch", ("_launch_",)),
    ]
    violations: list[str] = []
    for rel, mname, prefixes in targets:
        src = (models_root / rel).read_text(encoding="utf-8")
        violations.extend(
            _scan_helper_call_args_definitely_bound(
                src, rel_path=rel, method_name=mname, helper_prefixes=prefixes
            )
        )
    assert not violations, "\n".join(violations)


def test_ascend_helper_arg_guard_rejects_conditionally_bound_local() -> None:
    """Negative control: passing a local only assigned inside an `if` branch fails `[Ascend-HelperArg-01]`."""
    bad_src = (
        "class _Dummy:\n"
        "    def _forward_backbone(self, flag: bool) -> None:\n"
        "        if flag:\n"
        "            q_pos_t = 1\n"
        "        self._forward_mla_prefill_and_decode(q_pos_t=q_pos_t)\n"
    )
    violations = _scan_helper_call_args_definitely_bound(
        bad_src,
        rel_path="models/_deepseek_v41_ascend/backbone.py",
        method_name="_forward_backbone",
        helper_prefixes=("_forward_",),
    )
    assert any("[Ascend-HelperArg-01]" in v and "q_pos_t" in v for v in violations)


def test_dsv41_ascend_non_shared_decode_forward_backbone_no_unbound_local(monkeypatch) -> None:
    """Runtime regression: non-shared decode (`qsl_np=None, pos_np=None`) reaches `_forward_mla_prefill_and_decode` cleanly."""
    import pytest

    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from xengine_worker.kernels_ascend import dsv41_ascend_ops as ascend_ops
    from xengine_worker.models.deepseek_v41_ascend import DeepSeekV41AscendStepRunner

    runner = object.__new__(DeepSeekV41AscendStepRunner)
    rows, h, hc = 2, 16, 4
    runner.device = torch.device("cpu")
    runner.use_dp_attn = False
    runner.has_engram = False
    runner._has_cpu_engram = False
    runner.ep_size = 1
    runner.tp_size = 1
    runner.dp_size = 1
    runner.dp_rank = 0
    runner.rank = 0
    runner.tp_rank = 0
    runner.world_size = 1
    runner.vocab_size = 8
    runner._ep8_sp_moe_enabled = False
    runner._cube_moe_enabled = False
    runner._mega_moe_enabled = False
    runner._mega_moe_op = None
    runner._mega_moe_sym_buf = None
    runner._mix_mla_enabled = False
    runner._aux_stream = None
    runner._aux_ev_start = None
    runner._aux_ev_done = None
    runner._aux_mhc_aiv_max_rows = 0
    runner._aux_mhc_allow_split = False
    runner._modelslim = False
    runner._sparse_attn_backend = "torch"
    runner._w_offs_128 = torch.arange(128, dtype=torch.int32)
    runner._w_offs_ext = torch.arange(128, dtype=torch.int32)
    runner._wo_a_grp_bufs = []
    runner._flash_page_hits_npu = None
    runner._mla_mix_ws_buf = None
    runner._attn_qx_ag_buf = None
    runner._attn_sx_ag_buf = None
    runner._ffn_qx_buf = None
    runner._ffn_sx_buf = None
    runner._qr_i8_buf = torch.zeros((rows, 8), dtype=torch.int8)
    runner._qr_sc_buf = torch.zeros(rows, dtype=torch.float32)
    runner._mega_active_mask_npu = None
    runner._ep8_sp_packed_dp2_buf = None
    runner.dp_comm = None
    runner.flash_offload = None
    runner.hc_eps = 1e-6
    runner.index_topk = 0
    runner.image_token_id = -1
    runner.hidden_size = h
    runner.hc_mult = hc
    runner.hc_sinkhorn_iters = 1
    runner.head_dim = 8
    runner.rope_dim = 4
    runner.local_heads = 2
    runner.q_lora_rank = 8
    runner.o_lora_rank = 8
    runner.norm_eps = 1e-6
    runner.has_mla_compressor = False
    runner.dspark_enabled = False
    runner.dspark_aux_cat_buf = None
    runner.dspark_main_x_buf = None
    runner.dspark_target_layers = ()
    runner.mtp_layers = []
    runner.kv_arena_scale = None
    runner.ascend_cfg = SimpleNamespace(
        enable_ascendc_ops=False,
        sparse_attn_backend="torch",
        moe_backend="torch",
        enable_dp_attn=False,
        ep8_sp_moe_min_rows=999,
    )
    runner.token_ids_npu = torch.zeros(rows, dtype=torch.int32)
    runner.positions_npu = torch.tensor([3, 5], dtype=torch.int32)
    runner.lookback_npu = torch.tensor([4, 6], dtype=torch.int32)
    runner.row_seq_ids_npu = torch.tensor([0, 1], dtype=torch.int32)
    runner.row_rel_pos_npu = torch.zeros(rows, dtype=torch.int32)
    runner.row_comp_slots_npu = torch.zeros(rows, dtype=torch.int32)
    runner.swa_write_slots_npu = torch.tensor([0, 1], dtype=torch.int32)
    runner.swa_bt_npu = torch.zeros((rows, 2), dtype=torch.int32)
    runner.mla_bt_npu = torch.zeros((rows, 2), dtype=torch.int32)
    runner.mla_write_pages_npu = torch.zeros(rows, dtype=torch.int32)
    runner.embed_weight = torch.zeros((8, h), dtype=torch.bfloat16)
    runner.h_stream_buf = [
        torch.zeros((rows, hc, h), dtype=torch.bfloat16),
        torch.zeros((rows, hc, h), dtype=torch.bfloat16),
    ]
    runner.pre_mix_buf = [
        torch.zeros((rows, hc), dtype=torch.float32),
        torch.zeros((rows, hc), dtype=torch.float32),
    ]
    runner.post_mix_buf = [
        torch.zeros((rows, hc), dtype=torch.float32),
        torch.zeros((rows, hc), dtype=torch.float32),
    ]
    runner.comb_buf = [
        torch.zeros((rows, hc, hc), dtype=torch.float32),
        torch.zeros((rows, hc, hc), dtype=torch.float32),
    ]
    runner.tmp_pre_buf = torch.zeros((rows, hc), dtype=torch.float32)
    runner.tmp_post_buf = torch.zeros((rows, hc), dtype=torch.float32)
    runner.tmp_comb_buf = torch.zeros((rows, hc, hc), dtype=torch.float32)
    runner.tmp_mhc_proj_buf = torch.zeros((rows, hc * hc + 2 * hc), dtype=torch.float32)
    runner.tmp_mhc_rstd_buf = torch.zeros(rows, dtype=torch.float32)
    runner.normed_buf = torch.zeros((rows, h), dtype=torch.bfloat16)
    runner.qkv_in_buf = None
    runner.qr_buf = torch.zeros((rows, 8), dtype=torch.bfloat16)
    runner.q_lora_buf = torch.zeros((rows, 8), dtype=torch.bfloat16)
    runner.q_buf = torch.zeros((rows, 2, 8), dtype=torch.bfloat16)
    runner.kv_buf = torch.zeros((rows, 8), dtype=torch.bfloat16)
    runner.attn_out_buf = torch.zeros((rows, 2, 8), dtype=torch.bfloat16)
    runner.o_lora_buf = torch.zeros((rows, 8), dtype=torch.bfloat16)
    runner.sub_local_buf = torch.zeros((rows, h), dtype=torch.bfloat16)
    runner.sub_red_buf = torch.zeros((rows, h), dtype=torch.bfloat16)
    runner.final_hidden_buf = torch.zeros((rows, h), dtype=torch.bfloat16)
    runner.final_norm_weight = torch.ones(h, dtype=torch.bfloat16)
    runner.kv_arena = torch.zeros((16, 1, 8), dtype=torch.bfloat16)
    runner.swa_cos_sin_npu = torch.zeros((16, 4), dtype=torch.bfloat16)
    runner.swa_cos_interleave_npu = None
    runner.swa_sin_interleave_npu = None
    runner.comp_cos_sin_npu = None
    runner.comp_cos_interleave_npu = None
    runner.comp_sin_interleave_npu = None
    runner.comp_even_state = None
    runner.mla_cos_sin_npu = torch.zeros((16, 4), dtype=torch.bfloat16)
    runner.swa_arena_base = [0]
    runner.mla_arena_base = [0]
    runner._mhc_rstd_buf = None
    runner._mhc_proj_buf = None
    runner._mm_x_pad_buf = None
    runner._mm_out_ag_buf = None
    runner._attn_o_i8_buf = None
    runner._attn_o_sc_buf = None
    runner._slot_mm_fresh = set()
    runner._slot_mm_states = {}
    runner._mla_gather_kv_buf = None
    runner._mla_gather_kv_scale_buf = None
    runner._swa_win_arange = torch.arange(4, dtype=torch.int32)
    runner._zero_i32_scalar = torch.tensor(0, dtype=torch.int32)
    runner._minus_one_i32_scalar = torch.tensor(-1, dtype=torch.int32)
    runner._zero_f32_scalar = torch.tensor(0.0, dtype=torch.float32)
    runner._neg_inf_f32_scalar = torch.tensor(float("-inf"), dtype=torch.float32)
    runner.comm = SimpleNamespace(all_reduce_bf16=lambda src, output: output.copy_(src))
    runner.tp_comm = runner.comm

    lw = SimpleNamespace(
        layer_idx=0,
        engram=None,
        compressor=None,
        indexer=None,
        compress_ratio=0,
        arena_swa_layer_idx=0,
        arena_mla_layer_idx=0,
        attn_norm_weight=torch.ones(h, dtype=torch.bfloat16),
        ffn_norm_weight=torch.ones(h, dtype=torch.bfloat16),
        hc_attn_fn_f32=torch.zeros((hc * h, hc * hc + 2 * hc), dtype=torch.float32),
        hc_attn_scale_f32=torch.zeros(3, dtype=torch.float32),
        hc_attn_base_f32=torch.zeros((hc, hc + 2), dtype=torch.float32),
        hc_attn_fn_kn_nd=None,
        hc_ffn_fn_f32=torch.zeros((hc * h, hc * hc + 2 * hc), dtype=torch.float32),
        hc_ffn_scale_f32=torch.zeros(3, dtype=torch.float32),
        hc_ffn_base_f32=torch.zeros((hc, hc + 2), dtype=torch.float32),
        hc_ffn_fn_kn_nd=None,
        wq_kv_i8=None,
        wq_kv_i8_scale=None,
        wq_kv_mxfp8=None,
        wq_kv_mxfp8_sf=None,
        wq_kv_bf16=None,
        wq_kv_t_bf16=None,
        shared_w13_i8=None,
        shared_w13_i8_scale=None,
        shared_w2_i8=None,
        shared_w2_i8_scale=None,
        wq_a_bf16=torch.zeros((8, h), dtype=torch.bfloat16),
        wkv_bf16=torch.zeros((8, h), dtype=torch.bfloat16),
        q_norm_weight=torch.ones(8, dtype=torch.bfloat16),
        kv_norm_weight=torch.ones(8, dtype=torch.bfloat16),
        wq_b_i8=None,
        wq_b_i8_scale=None,
        wq_b_mxfp8=None,
        wq_b_mxfp8_sf=None,
        wq_b_bf16=torch.zeros((8, 16), dtype=torch.bfloat16),
        wo_a_i8_groups=None,
        wo_a_mxfp8_groups=None,
        wo_a_nz_groups=None,
        wo_a_bf16=torch.zeros((16, 8), dtype=torch.bfloat16),
        o_norm_weight=torch.ones(8, dtype=torch.bfloat16),
        wo_b_mxfp8=None,
        wo_b_mxfp8_sf=None,
        wo_b_bf16=torch.zeros((8, h), dtype=torch.bfloat16),
        wo_b_bf16_t=None,
    )
    runner.layers = [lw]

    def _stub_mhc_mixes(h_in, *args, pre_out, post_out, comb_out, **kwargs):
        pre_out.fill_(0.25)
        post_out.fill_(0.25)
        comb_out.zero_()
        return pre_out, post_out, comb_out

    def _stub_mhc_pre_rmsnorm(h_in, pre, w, *, normed_out, **kwargs):
        normed_out.zero_()
        return normed_out

    def _stub_mhc_post_pre_rmsnorm(sub, h_in, post, comb, pre_nxt, w, *, h_out, normed_out=None, **kwargs):
        h_out.copy_(h_in)
        if normed_out is not None:
            normed_out.zero_()
        return h_out

    monkeypatch.setattr(ascend_ops, "mhc_mixes_sinkhorn", _stub_mhc_mixes)
    monkeypatch.setattr(ascend_ops, "mhc_pre_rmsnorm", _stub_mhc_pre_rmsnorm)
    monkeypatch.setattr(ascend_ops, "mhc_post_pre_rmsnorm", _stub_mhc_post_pre_rmsnorm)
    monkeypatch.setattr(ascend_ops, "rmsnorm_bf16", lambda x, w, eps=1e-6, out=None: out.copy_(x) if out is not None else x.clone())
    monkeypatch.setattr(ascend_ops, "apply_rope_inplace", lambda *a, **kw: None)
    monkeypatch.setattr(ascend_ops, "dense_bf16_gemm", lambda a, b, out=None: (out.zero_() if out is not None else torch.zeros((a.shape[0], b.shape[1]), dtype=a.dtype)))

    called: list[dict[str, object]] = []

    def _spy_mla_prefill(**kw):
        called.append(kw)
        return True, kw["live_mla_buf_key"]

    runner._forward_mla_prefill_and_decode = _spy_mla_prefill
    runner._forward_layer_moe = lambda **kw: (runner.sub_red_buf[:rows], None)

    out = runner._forward_backbone(rows=rows, num_seqs=rows, qsl_np=None, pos_np=None)
    assert out.shape == (rows, h)
    assert len(called) == 1
    assert called[0]["pos_np"] is None
    assert called[0]["prefill_seq_specs"] is None
