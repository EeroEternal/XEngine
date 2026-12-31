# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Deterministic <1s file-size ratchet guard for XEngine (EeroEternal/XEngine#191).

Enforces three invariants across `crates/`, `worker/`, and `scripts/`:
1. `[XEngine-Size-01]` Non-grandfathered production source files MUST stay `<= 1,500`
   lines and test files MUST stay `<= 2,000` lines.
2. `[XEngine-Size-02]` Grandfathered oversized files in `OVERSIZED_FILE_HIGH_WATER_MARKS`
   MUST NOT grow above their recorded high-water mark (monotonically non-increasing).
3. `[XEngine-Size-03]` Stale allowlist entries (deleted files, caps `<= default cap`,
   or files that have shrunk to `<= default cap`) MUST be removed to tighten the ratchet.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

SRC_MAX_LINES: int = 1500
TEST_MAX_LINES: int = 2000

EXCLUDED_PATH_PARTS: frozenset[str] = frozenset(
    {".git", ".venv", "__pycache__", "node_modules", "target", "third_party"}
)

SCAN_GLOBS: tuple[str, ...] = (
    "crates/*/src/**/*.rs",
    "crates/*/tests/**/*.rs",
    "worker/xengine_worker/**/*.py",
    "worker/xengine_worker/**/*.c",
    "worker/xengine_worker/**/*.cc",
    "worker/xengine_worker/**/*.cpp",
    "worker/xengine_worker/**/*.cu",
    "worker/xengine_worker/**/*.cuh",
    "worker/xengine_worker/**/*.hip",
    "worker/xengine_worker/**/*.h",
    "worker/xengine_worker/**/*.hpp",
    "worker/tests/**/*.py",
    "scripts/**/*.py",
)

# High-water-mark allowlist for existing oversized files (EeroEternal/XEngine#191).
# Values may only shrink or be deleted once a file drops to <= SRC_MAX_LINES / TEST_MAX_LINES.
OVERSIZED_FILE_HIGH_WATER_MARKS: dict[str, int] = {
    "crates/xe-kv/src/ledger.rs": 1951,
    "crates/xe-kv/src/prefix_cache.rs": 2891,
    "crates/xe-scheduler/src/coordinator.rs": 4185,
    "crates/xe-scheduler/src/serve_loop.rs": 2597,
    "crates/xe-scheduler/src/serve_loop/tests.rs": 5109,
    "crates/xe-scheduler/src/serving.rs": 2292,
    "crates/xe-scheduler/src/serving/kv_lifecycle.rs": 1557,
    "crates/xe-scheduler/src/serving/tests.rs": 3732,
    "crates/xe-server/src/lib.rs": 1581,
    "crates/xe-server/src/serve.rs": 3774,
    "crates/xe-server/src/serve/cli.rs": 2010,
    "crates/xe-server/src/serve/tests.rs": 6958,
    "crates/xe-tokenizer/src/chat.rs": 2812,
    "crates/xe-tokenizer/src/lib.rs": 2443,
    "crates/xe-tokenizer/src/qwen4_tools.rs": 1721,
    "crates/xe-tokenizer/src/structured.rs": 3544,
    "worker/tests/phase3/bench_sm120_qwen35_route_a_ops.py": 4117,
    "worker/tests/test_ascend_dsv41_ops.py": 6220,
    "worker/tests/test_ascend_qwen4_ops.py": 3772,
    "worker/xengine_worker/kernels_ascend/aclrt_runtime.py": 1629,
    "worker/xengine_worker/kernels_ascend/csrc/dsv41_ascend_kernels.cpp": 7498,
    "worker/xengine_worker/kernels_ascend/csrc/dsv41_mix_kernels.cpp": 2920,
    "worker/xengine_worker/kernels_ascend/csrc/dsv41_mix_mla_kernels.cpp": 1838,
    "worker/xengine_worker/kernels_ascend/csrc/qwen4_ascend_kernels.cpp": 12437,
    "worker/xengine_worker/kernels_ascend/csrc/qwen4_mix_kernels.cpp": 2712,
    "worker/xengine_worker/kernels_ascend/csrc/qwen4_mix_prefill_kernels.cpp": 1647,
    "worker/xengine_worker/kernels_ascend/csrc/torch_bridge.cpp": 4124,
    "worker/xengine_worker/kernels_ascend/dsv41_ascend_ops.py": 7001,
    "worker/xengine_worker/kernels_ascend/qwen4_ascend_ops.py": 5247,
    "worker/xengine_worker/kernels_ascend/triton_mhc.py": 2742,
    "worker/xengine_worker/kernels_dcu/csrc/dcu_qwen35_kernels.hip": 2627,
    "worker/xengine_worker/kernels_dcu/csrc/dcu_qwen4_kernels.hip": 4747,
    "worker/xengine_worker/kernels_sail/csrc/kernels/10_icn_collectives.cu": 1595,
    "worker/xengine_worker/kernels_sail/csrc/kernels/30_moe_engram_attn.cu": 1651,
    "worker/xengine_worker/kernels_sail/csrc/kernels/40_gen4_ozaki_dspark.cu": 1906,
    "worker/xengine_worker/kernels_sail/csrc/kernels/50_launchers.cu": 1655,
    "worker/xengine_worker/kernels_sail/csrc/sail_ops.cpp": 2365,
    "worker/xengine_worker/kernels_sail/dsv41_sail_ops.py": 2110,
    "worker/xengine_worker/kernels_sail/qwen4_exp_ops.py": 7758,
    "worker/xengine_worker/kernels_sm120/csrc/qwen35_ops.cpp": 1847,
    "worker/xengine_worker/kernels_sm120/csrc/qwen35_ops_kernels.cu": 4283,
    "worker/xengine_worker/kernels_sm120/csrc/shm_allreduce_kernels.cu": 5269,
    "worker/xengine_worker/kernels_sm120/dsv41_native_ops.py": 3057,
    "worker/xengine_worker/kernels_sm120/hy4_ops.py": 2441,
    "worker/xengine_worker/kernels_sm120/qwen35_bf16_exact12.py": 1869,
    "worker/xengine_worker/kernels_sm120/qwen35_dense_ops.py": 5307,
    "worker/xengine_worker/kernels_sm120/qwen35_ops.py": 4168,
    "worker/xengine_worker/kernels_sm120/qwen4_ops.py": 3972,
    "worker/xengine_worker/models/_deepseek_v41_ascend_weights.py": 2486,
    "worker/xengine_worker/models/deepseek_v41_ascend.py": 9681,
    "worker/xengine_worker/models/deepseek_v41_ascend_dspark.py": 1979,
    "worker/xengine_worker/models/deepseek_v41_sail.py": 3991,
    "worker/xengine_worker/models/deepseek_v41_sm120.py": 3348,
    "worker/xengine_worker/models/hy4_flash_sm120.py": 3214,
    "worker/xengine_worker/models/qwen35_dense_dcu.py": 1691,
    "worker/xengine_worker/models/qwen35_dense_sm120.py": 3163,
    "worker/xengine_worker/models/qwen35_moe.py": 2145,
    "worker/xengine_worker/models/qwen35_moe_dcu.py": 2520,
    "worker/xengine_worker/models/qwen4_ascend.py": 6584,
    "worker/xengine_worker/models/qwen4_dcu.py": 3124,
    "worker/xengine_worker/models/qwen4_exp_sail.py": 4597,
    "worker/xengine_worker/models/qwen4_mtp_ascend.py": 2187,
    "worker/xengine_worker/models/qwen4_mtp_sail.py": 1518,
    "worker/xengine_worker/models/qwen4_sm120.py": 3640,
    "worker/xengine_worker/warmup_regime.py": 1835,
}


def is_test_source_path(rel_path: str) -> bool:
    return (
        rel_path.startswith("worker/tests/")
        or "/tests/" in rel_path
        or rel_path.endswith("/tests.rs")
        or rel_path.endswith("_test.rs")
    )


def collect_repo_line_counts(repo_root: Path = REPO_ROOT) -> dict[str, int]:
    """Scan all governed Rust/Python/C++/CUDA/HIP files under `repo_root` without `.git`."""
    counts: dict[str, int] = {}
    for pattern in SCAN_GLOBS:
        for path in sorted(repo_root.glob(pattern)):
            if not path.is_file():
                continue
            rel = path.relative_to(repo_root).as_posix()
            if any(part in EXCLUDED_PATH_PARTS for part in Path(rel).parts):
                continue
            counts[rel] = len(path.read_text(encoding="utf-8", errors="replace").splitlines())
    return counts


def scan_file_size_ratchet(
    line_counts: dict[str, int],
    *,
    allowlist: dict[str, int],
    src_max_lines: int = SRC_MAX_LINES,
    test_max_lines: int = TEST_MAX_LINES,
    is_test_path: Callable[[str], bool] = is_test_source_path,
) -> list[str]:
    """Return all file-size ratchet violations with 3-part actionable fix messages."""
    violations: list[str] = []

    for rel_path, actual_lines in sorted(line_counts.items()):
        kind = "test" if is_test_path(rel_path) else "src"
        default_cap = test_max_lines if kind == "test" else src_max_lines
        if rel_path in allowlist:
            hwm = allowlist[rel_path]
            if actual_lines > hwm:
                violations.append(
                    f"[XEngine-Size-02] {rel_path}: {actual_lines} lines exceeds grandfathered "
                    f"high-water mark {hwm} "
                    "| oversized files must shrink monotonically under XEngine#191 "
                    "| Fix: extract cohesive helpers, inline tests, or submodules instead of "
                    "growing this file (never raise its allowlist high-water mark)."
                )
        elif actual_lines > default_cap:
            violations.append(
                f"[XEngine-Size-01] {rel_path}: {actual_lines} lines exceeds {kind} cap "
                f"{default_cap} "
                "| prevents new monolithic files from accumulating "
                "| Fix: split into focused submodules (re-exporting via `__init__.py` or "
                "`mod.rs` if needed) so each file stays within the cap."
            )

    for rel_path, hwm in sorted(allowlist.items()):
        kind = "test" if is_test_path(rel_path) else "src"
        default_cap = test_max_lines if kind == "test" else src_max_lines
        if hwm <= default_cap:
            violations.append(
                f"[XEngine-Size-03] {rel_path}: allowlist cap {hwm} <= default {kind} cap "
                f"{default_cap} "
                "| files within the default cap do not belong in the oversized allowlist "
                "| Fix: remove this entry from `OVERSIZED_FILE_HIGH_WATER_MARKS`."
            )
            continue
        actual_lines = line_counts.get(rel_path)
        if actual_lines is None:
            violations.append(
                f"[XEngine-Size-03] {rel_path}: allowlisted file no longer exists "
                "| stale allowlist entries weaken the ratchet "
                "| Fix: remove this deleted/moved path from `OVERSIZED_FILE_HIGH_WATER_MARKS`."
            )
        elif actual_lines <= default_cap:
            violations.append(
                f"[XEngine-Size-03] {rel_path}: shrunk to {actual_lines} lines (<= {default_cap}) "
                "| ratchet must tighten permanently once a file drops within cap "
                "| Fix: remove this entry from `OVERSIZED_FILE_HIGH_WATER_MARKS`."
            )

    return violations


def test_repo_file_sizes_obey_ratchet() -> None:
    line_counts = collect_repo_line_counts(REPO_ROOT)
    assert line_counts, "expected governed source files under repo root"
    violations = scan_file_size_ratchet(
        line_counts,
        allowlist=OVERSIZED_FILE_HIGH_WATER_MARKS,
    )
    assert not violations, "\n".join(violations)


def test_file_size_ratchet_unit_invariants() -> None:
    allowlist = {
        "crates/xe-scheduler/src/big.rs": 2200,
        "worker/tests/test_big.py": 2500,
    }

    # 1) Clean repo and valid shrinkage above cap pass.
    ok_counts = {
        "crates/xe-scheduler/src/small.rs": 400,
        "crates/xe-scheduler/src/big.rs": 1900,
        "worker/tests/test_small.py": 1999,
        "worker/tests/test_big.py": 2500,
    }
    assert scan_file_size_ratchet(ok_counts, allowlist=allowlist) == []

    # 2) New oversized src/test files fail Size-01.
    v_new = scan_file_size_ratchet(
        {
            **ok_counts,
            "worker/xengine_worker/new_monolith.py": 1501,
            "crates/xe-server/src/serve/tests.rs": 2001,
        },
        allowlist=allowlist,
    )
    assert len(v_new) == 2
    assert all("[XEngine-Size-01]" in msg and "| Fix:" in msg for msg in v_new)

    # 3) Growing a grandfathered file by +1 line fails Size-02.
    v_grow = scan_file_size_ratchet(
        {**ok_counts, "crates/xe-scheduler/src/big.rs": 2201},
        allowlist=allowlist,
    )
    assert len(v_grow) == 1
    assert "[XEngine-Size-02]" in v_grow[0]

    # 4) Deleting or shrinking a grandfathered file <= cap fails Size-03 (forces ratchet tightening).
    v_stale = scan_file_size_ratchet(
        {
            "crates/xe-scheduler/src/big.rs": 1500,
        },
        allowlist={
            **allowlist,
            "worker/xengine_worker/bad_cap.py": 1400,
        },
    )
    assert len(v_stale) == 3
    assert all("[XEngine-Size-03]" in msg and "| Fix:" in msg for msg in v_stale)
