# Copyright (c) 2026 XEngine Contributors
# SPDX-License-Identifier: MIT

"""Tests for the bidirectional `zstep` <-> `XEngine` synchronizer (`scripts/sync_engine.py`)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SYNC_SCRIPT = REPO_ROOT / "scripts" / "sync_engine.py"


def _load_sync_module():
    spec = importlib.util.spec_from_file_location("sync_engine", SYNC_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_path_mapping_is_bijective() -> None:
    mod = _load_sync_module()
    for z_path, x_path in mod.EXACT_PATH_MAP_Z2X.items():
        assert mod.map_rel_path(z_path, "zstep-to-xengine") == x_path
        assert mod.map_rel_path(x_path, "xengine-to-zstep") == z_path

    dynamic_paths = [
        ("crates/zs-wire/src/lib.rs", "crates/xe-wire/src/lib.rs"),
        ("crates/zs-kv/src/ledger.rs", "crates/xe-kv/src/ledger.rs"),
        ("crates/zs-scheduler/src/serving.rs", "crates/xe-scheduler/src/serving.rs"),
        ("worker/zstep_worker/env_config.py", "worker/xengine_worker/env_config.py"),
        (
            "worker/zstep_worker/models/qwen4_exp_sail.py",
            "worker/xengine_worker/models/qwen4_exp_sail.py",
        ),
        ("worker/tests/test_env_config.py", "worker/tests/test_env_config.py"),
    ]
    for z_path, x_path in dynamic_paths:
        assert mod.map_rel_path(z_path, "zstep-to-xengine") == x_path
        assert mod.map_rel_path(x_path, "xengine-to-zstep") == z_path


def test_text_transform_is_bijective_and_collision_free() -> None:
    mod = _load_sync_module()
    samples = [
        'pub const ZSTEP_SHM_MAGIC: u64 = 0x5A53_5445_505F_5631; // "ZSTEP_V1"',
        "from zstep_worker.env_config import WorkerRuntimeConfig  # ZSTEP_BACKEND",
        "use zs_scheduler::ZsLedger; // extra_zs_args, exe_a, exe_b, ZS_BIN",
        "[ZStep-AST-01] ZstepTop2StepReport https://github.com/EeroEternal/zstep",
        "docs/benchmarks/phase2_zstep_qwen35_35b_a3b_tp8.json",
    ]
    for src in samples:
        x_txt = mod.transform_text(src, "zstep-to-xengine")
        if "exe_a" in src:
            assert "exe_a" in x_txt and "exe_b" in x_txt
        if "phase2_zstep_" in src:
            assert "phase2_zstep_qwen35_35b_a3b_tp8.json" in x_txt
        round_trip = mod.transform_text(x_txt, "xengine-to-zstep")
        assert round_trip == src


def test_sync_single_file_round_trip(tmp_path: Path) -> None:
    mod = _load_sync_module()
    z_repo = tmp_path / "zstep"
    x_repo = tmp_path / "XEngine"
    (z_repo / "crates" / "zs-server" / "src").mkdir(parents=True)
    (x_repo / "crates" / "xe-server" / "src").mkdir(parents=True)

    z_src = (
        "struct FirstMismatchDiagnostics {\n"
        "    vllm_top2: Option<VllmTop2Step>,\n"
        "    zstep_top2: ZstepTop2StepReport,\n"
        "}\n"
    )
    (z_repo / "crates/zs-server/src/lib.rs").write_text(z_src, encoding="utf-8")

    status, _ = mod._sync_single_file(
        z_repo,
        x_repo,
        "crates/zs-server/src/lib.rs",
        "zstep-to-xengine",
        dry_run=False,
        force_repo_specific=False,
    )
    assert status == "SYNC"
    x_content = (x_repo / "crates/xe-server/src/lib.rs").read_text(encoding="utf-8")
    assert '#[serde(alias = "zstep_top2")]' in x_content
    assert "xengine_top2: XengineTop2StepReport," in x_content

    # Sync back XEngine -> zstep: alias is stripped and original text is restored identically.
    z_repo_back = tmp_path / "zstep_back"
    status_back, _ = mod._sync_single_file(
        x_repo,
        z_repo_back,
        "crates/xe-server/src/lib.rs",
        "xengine-to-zstep",
        dry_run=False,
        force_repo_specific=False,
    )
    assert status_back == "SYNC"
    assert (z_repo_back / "crates/zs-server/src/lib.rs").read_text(encoding="utf-8") == z_src
