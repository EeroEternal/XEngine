#!/usr/bin/env python3
# Copyright (c) 2026 XEngine Contributors
# SPDX-License-Identifier: MIT

"""Bidirectional code & patch synchronizer between `zstep` and `XEngine`.

Single source of truth for the bijective path and identifier mapping between
`zstep` and `XEngine`:
  - `crates/zs-*` <-> `crates/xe-*`
  - `crates/zs-server/src/bin/{zstep,zs-server}.rs` <->
    `crates/xe-server/src/bin/{xengine,xe-server}.rs`
  - `worker/zstep_worker` <-> `worker/xengine_worker`
  - `ZSTEP` / `ZStep` / `Zstep` / `zstep` <-> `XENGINE` / `XEngine` / `Xengine` / `xengine`
  - `zs-` / `zs_` / `Zs[A-Z]` / `ZS_` <-> `xe-` / `xe_` / `Xe[A-Z]` / `XE_`
  - `0x5A53_5445_505F_5631` (`"ZSTEP_V1"`) <-> `0x5845_4E47_494E_4531` (`"XENGINE1"`)
  - Organized `XEngine/docs/...` <-> flat `zstep/docs/NN-*.md`

Usage examples:
  # Sync a commit range from zstep into XEngine (preview first with --dry-run):
  python3 scripts/sync_engine.py sync --direction zstep-to-xengine \\
      --zstep-repo ../zstep --xengine-repo . --rev HEAD~1..HEAD --dry-run

  # Sync a commit or working-tree diff from XEngine back into zstep:
  python3 scripts/sync_engine.py sync --direction xengine-to-zstep \\
      --zstep-repo ../zstep --xengine-repo . --rev HEAD~1..HEAD

  # Sync explicit file paths (e.g. uncommitted edits) between repos:
  python3 scripts/sync_engine.py sync-files --direction xengine-to-zstep \\
      --zstep-repo ../zstep --xengine-repo . \\
      worker/xengine_worker/env_config.py crates/xe-scheduler/src/serving.rs

  # Verify round-trip bijectivity of the transform rules:
  python3 scripts/sync_engine.py self-test
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Bijective path mappings (zstep_rel_path -> xengine_rel_path)
# ---------------------------------------------------------------------------

EXACT_PATH_MAP_Z2X: dict[str, str] = {
    "crates/zs-server/src/bin/zstep.rs": "crates/xe-server/src/bin/xengine.rs",
    "crates/zs-server/src/bin/zs-server.rs": "crates/xe-server/src/bin/xe-server.rs",
    # Documentation reorganization (zstep flat numbered -> XEngine structured)
    "docs/01-advisor-analysis.md": "docs/architecture/design-rationale.md",
    "docs/02-architecture.md": "docs/architecture/overview.md",
    "docs/03-shm-protocol.md": "docs/architecture/shm-protocol.md",
    "docs/10-rsi-evolution-lessons.md": "docs/architecture/invariants-and-lessons.md",
    "docs/09-online-serving-nebula-plan.md": "docs/guides/online-serving-and-nebula.md",
    "docs/19-support-matrix-and-dependencies.md": "docs/guides/support-matrix.md",
    "docs/20-operations-and-fault-recovery.md": "docs/guides/operations-and-recovery.md",
    "docs/21-release-reproducibility-and-licenses.md": "docs/guides/release-and-licenses.md",
    "docs/benchmark.md": "docs/benchmarks/overview.md",
    "docs/06-phase2-qwen35-benchmark.md": "docs/benchmarks/sm120/qwen35-35b-a3b.md",
    "docs/07-phase3-dsv41-6000d-benchmark.md": "docs/benchmarks/sm120/dsv41-phase3.md",
    "docs/11-sm120-rsi-round1-round2-benchmark.md": "docs/benchmarks/sm120/rsi-rounds/round1-round2.md",
    "docs/12-sm120-rsi-round5-fi076-benchmark.md": "docs/benchmarks/sm120/rsi-rounds/round5-fi076.md",
    "docs/13-sm120-rsi-round6-engram-dspark-benchmark.md": "docs/benchmarks/sm120/rsi-rounds/round6-engram-dspark.md",
    "docs/14-sm120-rsi-round7-cold-prefill-benchmark.md": "docs/benchmarks/sm120/rsi-rounds/round7-cold-prefill.md",
    "docs/15-sm120-rsi-round8-rans-vmm-dp2tp4-benchmark.md": "docs/benchmarks/sm120/rsi-rounds/round8-rans-vmm-dp2tp4.md",
    "docs/16-vllm-bench-serve-dsv41-6000d-benchmark.md": "docs/benchmarks/sm120/dsv41-online-serving.md",
    "docs/17-vllm-matrix-standard-dsv41-6000d-benchmark.md": "docs/benchmarks/sm120/dsv41-matrix-standard.md",
    "docs/18-xiyun-longctx-dsv41-6000d-benchmark.md": "docs/benchmarks/sm120/dsv41-longctx.md",
    "docs/22-vllm-bench-serve-hy4-flash-6000d-benchmark.md": "docs/benchmarks/sm120/hy4-flash-serving.md",
    "docs/25-vllm-bench-serve-dsv41-v160-6000d-benchmark.md": "docs/benchmarks/sm120/dsv41-v160-serving.md",
    "docs/14-ppu-zw810e-sail-dsv41-benchmark.md": "docs/benchmarks/sail/dsv41-evolution.md",
    "docs/24-ppu-zw810e-sail-qwen4-mtp-highconc-benchmark.md": "docs/benchmarks/sail/qwen4-mtp-highconc.md",
    "docs/23-ascend-910c-dsv41-vllm-ascend-benchmark.md": "docs/benchmarks/ascend/910c-dsv41-vs-vllm-ascend.md",
    "docs/26-ascend-910c-dsv41-wave7-wave8-benchmark.md": "docs/benchmarks/ascend/910c-dsv41-wave7-wave8.md",
    "docs/27-ascend-910c-qwen38-flash-next-benchmark.md": "docs/benchmarks/ascend/910c-qwen38-flash-next.md",
    "docs/04-phase0-sm120-plan.md": "docs/history/phase0-sm120-plan.md",
    "docs/05-phase1-shm-engine.md": "docs/history/phase1-shm-engine.md",
    "docs/08-phase3-dsv41-optimization-plan.md": "docs/history/phase3-dsv41-optimization-plan.md",
}

EXACT_PATH_MAP_X2Z: dict[str, str] = {v: k for k, v in EXACT_PATH_MAP_Z2X.items()}

DIR_PREFIX_MAP_Z2X: tuple[tuple[str, str], ...] = (
    ("crates/zs-wire/", "crates/xe-wire/"),
    ("crates/zs-shm/", "crates/xe-shm/"),
    ("crates/zs-kv/", "crates/xe-kv/"),
    ("crates/zs-tokenizer/", "crates/xe-tokenizer/"),
    ("crates/zs-scheduler/", "crates/xe-scheduler/"),
    ("crates/zs-server/", "crates/xe-server/"),
    ("worker/zstep_worker/", "worker/xengine_worker/"),
)

DIR_PREFIX_MAP_X2Z: tuple[tuple[str, str], ...] = tuple(
    (x, z) for z, x in DIR_PREFIX_MAP_Z2X
)

# Files that stay repo-specific and are skipped during automatic patch sync unless forced.
REPO_SPECIFIC_PATHS: frozenset[str] = frozenset(
    {
        ".zstep-sync-sha",
        "README.md",
        "AGENTS.md",
        "scripts/auto_sync_from_zstep.sh",
        "scripts/ci_linux.sh",
        "scripts/sync_engine.py",
        "scripts/sync_engine.sh",
        "worker/tests/test_sync_engine.py",
        "docs/README.md",
    }
)

# Historical raw benchmark JSON filenames under docs/benchmarks/ keep their
# original immutable filenames (never mutate historical receipts).
HISTORICAL_ARTIFACT_RE = re.compile(
    r"(?:phase\d+_(?:zstep|b12x)[A-Za-z0-9_]*\.(?:json|svg))"
)

BINARY_SUFFIXES: frozenset[str] = frozenset(
    {
        ".tar.xz",
        ".xz",
        ".gz",
        ".zip",
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".ico",
        ".pdf",
        ".so",
        ".o",
        ".a",
        ".bin",
        ".pyc",
    }
)

# ---------------------------------------------------------------------------
# Bijective text replacement rules (strictly ordered, zero collisions)
# ---------------------------------------------------------------------------

TEXT_RULES_Z2X: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"EeroEternal/zstep"), "EeroEternal/XEngine"),
    (re.compile(r"0x5A53_5445_505F_5631"), "0x5845_4E47_494E_4531"),
    (re.compile(r'"ZSTEP_V1"'), '"XENGINE1"'),
    (re.compile(r"ZSTEP"), "XENGINE"),
    (re.compile(r"ZStep"), "XEngine"),
    (re.compile(r"Zstep"), "Xengine"),
    (re.compile(r"zstep"), "xengine"),
    (re.compile(r"(?<![A-Za-z0-9])zs-"), "xe-"),
    (re.compile(r"(?<![A-Za-z0-9])zs_"), "xe_"),
    (re.compile(r"(?<![A-Za-z0-9])Zs(?=[A-Z])"), "Xe"),
    (re.compile(r"(?<![A-Za-z0-9])ZS_"), "XE_"),
)

TEXT_RULES_X2Z: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"EeroEternal/XEngine"), "EeroEternal/zstep"),
    (re.compile(r"0x5845_4E47_494E_4531"), "0x5A53_5445_505F_5631"),
    (re.compile(r'"XENGINE1"'), '"ZSTEP_V1"'),
    (re.compile(r"XENGINE"), "ZSTEP"),
    (re.compile(r"XEngine"), "ZStep"),
    (re.compile(r"Xengine"), "Zstep"),
    (re.compile(r"xengine"), "zstep"),
    (re.compile(r"(?<![A-Za-z0-9])xe-"), "zs-"),
    (re.compile(r"(?<![A-Za-z0-9])xe_"), "zs_"),
    (re.compile(r"(?<![A-Za-z0-9])Xe(?=[A-Z])"), "Zs"),
    (re.compile(r"(?<![A-Za-z0-9])XE_"), "ZS_"),
)

# Serde backward-compat alias line inserted in XEngine's xe-server so archived
# historical phase2/phase3 JSON parity reports (containing `"zstep_top2"`) stay
# untouched and readable without mutating historical receipts.
SERDE_ALIAS_MARKER = '#[serde(alias = "zstep_top2")]'


def is_binary_path(rel_path: str) -> bool:
    lower = rel_path.lower()
    return any(lower.endswith(suf) for suf in BINARY_SUFFIXES)


def is_immutable_benchmark_data(rel_path: str) -> bool:
    """Raw archived benchmark JSON/SVG files are immutable historical receipts."""
    if not rel_path.startswith("docs/benchmarks/"):
        return False
    if rel_path.endswith(".md"):
        return False
    # Approved policy JSON is active runtime config, not a historical receipt.
    if rel_path == "docs/benchmarks/sail_zw810e_dsv41_approved_policy.json":
        return False
    return True


def map_rel_path(rel_path: str, direction: str) -> str:
    """Map a repo-relative path between zstep and XEngine."""
    norm = rel_path.replace("\\", "/").lstrip("./")
    if direction == "zstep-to-xengine":
        if norm in EXACT_PATH_MAP_Z2X:
            return EXACT_PATH_MAP_Z2X[norm]
        for src, dst in DIR_PREFIX_MAP_Z2X:
            if norm.startswith(src):
                return dst + norm[len(src) :]
        return norm
    if direction == "xengine-to-zstep":
        if norm in EXACT_PATH_MAP_X2Z:
            return EXACT_PATH_MAP_X2Z[norm]
        for src, dst in DIR_PREFIX_MAP_X2Z:
            if norm.startswith(src):
                return dst + norm[len(src) :]
        return norm
    raise ValueError(f"Unknown direction: {direction}")


def transform_text(text: str, direction: str, rel_path: str = "") -> str:
    """Apply bijective identifier rewrite while preserving immutable historical filenames."""
    if is_immutable_benchmark_data(rel_path):
        return text

    # Protect immutable historical artifact filenames (e.g. phase2_zstep_*.json)
    # and the serde alias marker during text substitution.
    placeholders: list[tuple[str, str]] = []

    def _stash(match: re.Match[str]) -> str:
        token = f"__SYNC_HOLD_{len(placeholders)}__"
        placeholders.append((token, match.group(0)))
        return token

    work = HISTORICAL_ARTIFACT_RE.sub(_stash, text)
    if SERDE_ALIAS_MARKER in work:
        token = f"__SYNC_HOLD_{len(placeholders)}__"
        placeholders.append((token, SERDE_ALIAS_MARKER))
        work = work.replace(SERDE_ALIAS_MARKER, token)

    rules = TEXT_RULES_Z2X if direction == "zstep-to-xengine" else TEXT_RULES_X2Z
    for rx, repl in rules:
        work = rx.sub(repl, work)

    for token, original in placeholders:
        work = work.replace(token, original)

    # Restore exact doc path references inside comments/markdown when syncing docs.
    if rel_path.endswith(".md") or rel_path in {
        "README.md",
        "AGENTS.md",
        "crates/zs-wire/src/lib.rs",
        "crates/xe-wire/src/lib.rs",
        "scripts/generate_release_manifest.py",
        "worker/tests/test_hotpath_ast_guards.py",
    }:
        doc_map = EXACT_PATH_MAP_Z2X if direction == "zstep-to-xengine" else EXACT_PATH_MAP_X2Z
        for src_doc, dst_doc in doc_map.items():
            if src_doc.startswith("docs/") and dst_doc.startswith("docs/"):
                work = work.replace(src_doc, dst_doc)

    return work


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return proc.stdout


def cmd_transform_tree(args: argparse.Namespace) -> int:
    """In-place transform a freshly exported zstep tree into XEngine."""
    root = Path(args.root).resolve()
    direction = args.direction
    if direction != "zstep-to-xengine":
        raise SystemExit("transform-tree currently supports --direction zstep-to-xengine only")

    # 1) Rename directories and exact files first.
    dir_renames = [
        ("crates/zs-wire", "crates/xe-wire"),
        ("crates/zs-shm", "crates/xe-shm"),
        ("crates/zs-kv", "crates/xe-kv"),
        ("crates/zs-tokenizer", "crates/xe-tokenizer"),
        ("crates/zs-scheduler", "crates/xe-scheduler"),
        ("crates/zs-server", "crates/xe-server"),
        ("worker/zstep_worker", "worker/xengine_worker"),
    ]
    for src, dst in dir_renames:
        src_p = root / src
        dst_p = root / dst
        if src_p.exists():
            if dst_p.exists():
                raise SystemExit(f"Target directory already exists: {dst_p}")
            src_p.rename(dst_p)

    bin_renames = [
        ("crates/xe-server/src/bin/zstep.rs", "crates/xe-server/src/bin/xengine.rs"),
        ("crates/xe-server/src/bin/zs-server.rs", "crates/xe-server/src/bin/xe-server.rs"),
    ]
    for src, dst in bin_renames:
        src_p = root / src
        dst_p = root / dst
        if src_p.exists():
            src_p.rename(dst_p)

    # 2) Transform all text files in-place.
    changed = 0
    for dp, dn, fn in os.walk(root):
        dn[:] = [d for d in dn if d not in (".git", "target", ".venv", "__pycache__")]
        for f in fn:
            p = Path(dp) / f
            rel = p.relative_to(root).as_posix()
            if rel in REPO_SPECIFIC_PATHS or is_binary_path(rel) or is_immutable_benchmark_data(rel):
                continue
            try:
                old = p.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            new = transform_text(old, direction, rel_path=rel)
            if new != old:
                p.write_text(new, encoding="utf-8")
                changed += 1

    print(f"[sync_engine] transformed {changed} files in {root}")
    return 0


def _sync_single_file(
    src_repo: Path,
    dst_repo: Path,
    src_rel: str,
    direction: str,
    dry_run: bool,
    force_repo_specific: bool,
    source_commit: str | None = None,
) -> tuple[str, str]:
    src_rel = src_rel.replace("\\", "/").lstrip("./")
    if src_rel in REPO_SPECIFIC_PATHS and not force_repo_specific:
        return ("SKIP (repo-specific)", f"{src_rel}")

    dst_rel = map_rel_path(src_rel, direction)
    src_path = src_repo / src_rel
    dst_path = dst_repo / dst_rel

    if source_commit is None:
        raw_bytes = src_path.read_bytes() if src_path.is_file() else None
    else:
        proc = subprocess.run(
            ["git", "-C", str(src_repo), "show", f"{source_commit}:{src_rel}"],
            capture_output=True,
        )
        raw_bytes = proc.stdout if proc.returncode == 0 else None

    if raw_bytes is None:
        if dst_path.exists():
            if not dry_run:
                dst_path.unlink()
            return ("DELETE", f"{src_rel} -> {dst_rel}")
        return ("SKIP (absent)", f"{src_rel}")

    if is_binary_path(src_rel) or is_immutable_benchmark_data(src_rel):
        if not dry_run:
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            dst_path.write_bytes(raw_bytes)
            if source_commit is None and src_path.exists():
                shutil.copymode(src_path, dst_path)
        return ("COPY-BIN", f"{src_rel} -> {dst_rel}")

    content = raw_bytes.decode("utf-8")
    transformed = transform_text(content, direction, rel_path=src_rel)
    if direction == "xengine-to-zstep":
        # Remove XEngine-only serde backward-compat alias when syncing back to zstep.
        transformed = re.sub(
            r"^[ \t]*#\[serde\(alias = \"zstep_top2\"\)\]\n",
            "",
            transformed,
            flags=re.MULTILINE,
        )
        # Keep rustfmt alphabetical `use` ordering (`zeromq` before `zs_*`).
        transformed = transformed.replace(
            "use zs_kv::{KvCacheEvent, KvCacheEventSink};\n"
            "use zeromq::{PubSocket, Socket, SocketSend, ZmqMessage};",
            "use zeromq::{PubSocket, Socket, SocketSend, ZmqMessage};\n"
            "use zs_kv::{KvCacheEvent, KvCacheEventSink};",
        )
        # Map structured XEngine support-matrix doc path back to flat zstep path.
        transformed = transformed.replace(
            '"docs" / "guides" / "support-matrix.md"',
            '"docs" / "19-support-matrix-and-dependencies.md"',
        )
    elif direction == "zstep-to-xengine":
        # Keep rustfmt alphabetical `use` ordering (`xe_*` before `zeromq`).
        transformed = transformed.replace(
            "use zeromq::{PubSocket, Socket, SocketSend, ZmqMessage};\n"
            "use xe_kv::{KvCacheEvent, KvCacheEventSink};",
            "use xe_kv::{KvCacheEvent, KvCacheEventSink};\n"
            "use zeromq::{PubSocket, Socket, SocketSend, ZmqMessage};",
        )
        # Map flat zstep support-matrix doc path to structured XEngine path.
        transformed = transformed.replace(
            '"docs" / "19-support-matrix-and-dependencies.md"',
            '"docs" / "guides" / "support-matrix.md"',
        )
        # Keep rustfmt <=100-col wrapping where `zstep` (5) -> `xengine` (7) crosses width limit.
        for var, stem in (("dsv41_dir", "xengine_dsv41_cfg_"), ("qwen4_dir", "xengine_qwen4_apc_")):
            transformed = transformed.replace(
                f"    let {var} =\n"
                f'        TempModelDir(std::env::temp_dir().join(format!("{stem}{{}}", std::process::id())));',
                f"    let {var} = TempModelDir(\n"
                f'        std::env::temp_dir().join(format!("{stem}{{}}", std::process::id())),\n'
                f"    );",
            )
        transformed = transformed.replace(
            '        Err(err) => return Err(format!("invalid XENGINE_GIT_SHA environment variable: {err}")),',
            "        Err(err) => {\n"
            '            return Err(format!(\n'
            '                "invalid XENGINE_GIT_SHA environment variable: {err}"\n'
            "            ));\n"
            "        }",
        )
        if dst_rel == "docs/guides/support-matrix.md":
            transformed = transformed.replace("(../worker/", "(../../worker/")
        if dst_rel == "crates/xe-server/src/lib.rs":
            # Ensure archived zstep_top2 parity JSON reports keep deserializing in XEngine.
            if (
                SERDE_ALIAS_MARKER not in transformed
                and "xengine_top2: XengineTop2StepReport," in transformed
            ):
                transformed = transformed.replace(
                    "    xengine_top2: XengineTop2StepReport,",
                    f"    {SERDE_ALIAS_MARKER}\n    xengine_top2: XengineTop2StepReport,",
                    1,
                )

    if dst_path.exists() and dst_path.read_text(encoding="utf-8") == transformed:
        return ("UNCHANGED", f"{src_rel} -> {dst_rel}")

    if not dry_run:
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        dst_path.write_text(transformed, encoding="utf-8")
        if source_commit is None and src_path.exists():
            shutil.copymode(src_path, dst_path)
    return ("SYNC", f"{src_rel} -> {dst_rel}")


def cmd_sync(args: argparse.Namespace) -> int:
    """Sync all files modified in a git revision range between zstep and XEngine."""
    zstep_repo = Path(args.zstep_repo).resolve()
    xengine_repo = Path(args.xengine_repo).resolve()
    if args.direction == "zstep-to-xengine":
        src_repo, dst_repo = zstep_repo, xengine_repo
    else:
        src_repo, dst_repo = xengine_repo, zstep_repo

    source_commit: str | None
    if args.rev == "WORKTREE":
        source_commit = None
        out = _git(src_repo, "status", "--porcelain")
        files: list[str] = []
        for line in out.splitlines():
            if not line.strip():
                continue
            path_part = line[3:].strip()
            if " -> " in path_part:
                path_part = path_part.split(" -> ", 1)[1]
            files.append(path_part)
    elif ".." in args.rev:
        source_commit = args.rev.split("..", 1)[1] or "HEAD"
        files = [f.strip() for f in _git(src_repo, "diff", "--name-only", args.rev).splitlines() if f.strip()]
    else:
        source_commit = args.rev
        files = [f.strip() for f in _git(src_repo, "show", "--pretty=", "--name-only", args.rev).splitlines() if f.strip()]

    if not files:
        print("[sync_engine] no changed files found for revision:", args.rev)
        return 0

    mode = "DRY-RUN" if args.dry_run else "APPLY"
    print(f"[sync_engine] {mode} {args.direction} ({len(files)} paths from {args.rev})")
    for rel in files:
        status, detail = _sync_single_file(
            src_repo,
            dst_repo,
            rel,
            args.direction,
            args.dry_run,
            args.include_repo_specific,
            source_commit=source_commit,
        )
        print(f"  [{status:18s}] {detail}")
    return 0


def cmd_sync_files(args: argparse.Namespace) -> int:
    """Sync explicit file paths between zstep and XEngine."""
    zstep_repo = Path(args.zstep_repo).resolve()
    xengine_repo = Path(args.xengine_repo).resolve()
    if args.direction == "zstep-to-xengine":
        src_repo, dst_repo = zstep_repo, xengine_repo
    else:
        src_repo, dst_repo = xengine_repo, zstep_repo

    mode = "DRY-RUN" if args.dry_run else "APPLY"
    print(f"[sync_engine] {mode} {args.direction} ({len(args.files)} explicit files)")
    for rel in args.files:
        status, detail = _sync_single_file(
            src_repo,
            dst_repo,
            rel,
            args.direction,
            args.dry_run,
            args.include_repo_specific,
        )
        print(f"  [{status:18s}] {detail}")
    return 0


def cmd_self_test(_args: argparse.Namespace) -> int:
    """Verify bijectivity of path and identifier transform rules."""
    samples = [
        "crates/zs-wire/src/lib.rs",
        "crates/zs-server/src/bin/zstep.rs",
        "crates/zs-server/src/bin/zs-server.rs",
        "worker/zstep_worker/env_config.py",
        "docs/02-architecture.md",
        "docs/24-ppu-zw810e-sail-qwen4-mtp-highconc-benchmark.md",
    ]
    for p in samples:
        x = map_rel_path(p, "zstep-to-xengine")
        z = map_rel_path(x, "xengine-to-zstep")
        assert z == p, f"Path round-trip failed: {p} -> {x} -> {z}"

    text_samples = [
        'pub const ZSTEP_SHM_MAGIC: u64 = 0x5A53_5445_505F_5631; // "ZSTEP_V1"',
        "from zstep_worker.env_config import WorkerRuntimeConfig  # ZSTEP_BACKEND",
        "use zs_scheduler::ZsLedger; // extra_zs_args, exe_a, exe_b, ZS_BIN",
        "[ZStep-AST-01] ZstepTop2StepReport https://github.com/EeroEternal/zstep",
        "docs/benchmarks/phase2_zstep_qwen35_35b_a3b_tp8.json",
    ]
    for s in text_samples:
        x = transform_text(s, "zstep-to-xengine")
        assert "exe_a" in x if "exe_a" in s else True
        assert "phase2_zstep_" in x if "phase2_zstep_" in s else True
        z = transform_text(x, "xengine-to-zstep")
        assert z == s, f"Text round-trip failed:\n  in:  {s}\n  mid: {x}\n  out: {z}"

    print("[sync_engine] self-test PASS (all path & text round-trips exact)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Bidirectional sync tool for zstep <-> XEngine")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tree = sub.add_parser("transform-tree", help="Transform an exported zstep tree into XEngine")
    p_tree.add_argument("--root", required=True)
    p_tree.add_argument("--direction", choices=("zstep-to-xengine",), default="zstep-to-xengine")
    p_tree.set_defaults(func=cmd_transform_tree)

    for name, fn in (("sync", cmd_sync), ("sync-files", cmd_sync_files)):
        p = sub.add_parser(name, help=f"Bidirectional {name} between zstep and XEngine")
        p.add_argument(
            "--direction",
            required=True,
            choices=("zstep-to-xengine", "xengine-to-zstep"),
        )
        p.add_argument("--zstep-repo", default="../zstep")
        p.add_argument("--xengine-repo", default=".")
        p.add_argument("--dry-run", action="store_true")
        p.add_argument("--include-repo-specific", action="store_true")
        if name == "sync":
            p.add_argument(
                "--rev",
                default="HEAD",
                help="Commit SHA, range (e.g. main~2..main), or WORKTREE for uncommitted edits",
            )
        else:
            p.add_argument("files", nargs="+", help="Repo-relative file paths in the source repo")
        p.set_defaults(func=fn)

    p_test = sub.add_parser("self-test", help="Run bijectivity self-tests")
    p_test.set_defaults(func=cmd_self_test)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
