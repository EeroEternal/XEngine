# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Pure-Python helpers for Ascend C JIT/AOT CMake builds (#159).

Handles:
1. Compiler resolution (`-DCMAKE_C_COMPILER` / `-DCMAKE_CXX_COMPILER` + sanitized
   `CC`/`CXX` env) when `CC` points to a C++ driver (e.g. `*-g++`, `clang++`).
2. Staging `csrc` into a dot-free directory when the resolved source path contains
   a dot-prefixed component (CANN's Python 3.7 `glob.glob("**/*.o", recursive=True)`
   omits dot-directories and fails with `TooFewObj`).
3. `XENGINE_ASCEND_ENABLE_ASCENDC_OPS` opt-out enforcement (`allow_build`), concise
   subprocess error extraction, and fingerprint-keyed `.build_failed` sentinels.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import suppress
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

_CXX_DRIVER_RE = re.compile(r"(?:^|-)(g\+\+|c\+\+|clang\+\+)(?:-[\d.]+)?$", re.IGNORECASE)
_FALSE_FLAG_VALUES = frozenset({"0", "false", "no", "off"})
_BUILD_FAILED_SENTINEL = ".build_failed"


def ascendc_ops_env_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return False when `XENGINE_ASCEND_ENABLE_ASCENDC_OPS` explicitly opts out."""
    source = os.environ if env is None else env
    raw = source.get("XENGINE_ASCEND_ENABLE_ASCENDC_OPS")
    if raw is None or not raw.strip():
        return True
    return raw.strip().lower() not in _FALSE_FLAG_VALUES


def is_cxx_compiler_driver(compiler: str) -> bool:
    """Return True if `compiler` names a C++ driver (`g++`, `c++`, `clang++`, etc.)."""
    base = Path(compiler.strip()).name
    return bool(base and _CXX_DRIVER_RE.search(base))


def _resolve_executable(candidate: str, path_env: str | None) -> str | None:
    if not candidate:
        return None
    if os.sep in candidate or (os.altsep and os.altsep in candidate):
        p = Path(candidate)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
        return None
    return shutil.which(candidate, path=path_env)


def _derive_c_from_cxx(cxx_driver: str, path_env: str | None) -> str | None:
    p = Path(cxx_driver.strip())
    name = p.name
    replacements: list[str] = []
    if re.search(r"clang\+\+", name, re.IGNORECASE):
        replacements.append(re.sub(r"clang\+\+", "clang", name, flags=re.IGNORECASE))
    if re.search(r"g\+\+", name, re.IGNORECASE):
        replacements.append(re.sub(r"g\+\+", "gcc", name, flags=re.IGNORECASE))
    if re.search(r"c\+\+", name, re.IGNORECASE):
        replacements.append(re.sub(r"c\+\+", "cc", name, flags=re.IGNORECASE))
        replacements.append(re.sub(r"c\+\+", "gcc", name, flags=re.IGNORECASE))

    has_dir = os.sep in cxx_driver or (os.altsep is not None and os.altsep in cxx_driver)
    for repl in replacements:
        cand = str(p.parent / repl) if has_dir else repl
        resolved = _resolve_executable(cand, path_env)
        if resolved:
            return resolved
    return None


def _derive_cxx_from_c(c_driver: str, path_env: str | None) -> str | None:
    p = Path(c_driver.strip())
    name = p.name
    replacements: list[str] = []
    if re.search(r"clang", name, re.IGNORECASE):
        replacements.append(re.sub(r"clang", "clang++", name, count=1, flags=re.IGNORECASE))
    elif re.search(r"gcc", name, re.IGNORECASE):
        replacements.append(re.sub(r"gcc", "g++", name, count=1, flags=re.IGNORECASE))
    elif name.lower() == "cc":
        replacements.extend(["c++", "g++"])

    has_dir = os.sep in c_driver or (os.altsep is not None and os.altsep in c_driver)
    for repl in replacements:
        cand = str(p.parent / repl) if has_dir else repl
        resolved = _resolve_executable(cand, path_env)
        if resolved:
            return resolved
    return None


def resolve_cmake_compilers(
    env: Mapping[str, str] | None = None,
) -> tuple[str | None, str | None]:
    """Resolve safe `(CMAKE_C_COMPILER, CMAKE_CXX_COMPILER)` values for CMake.

    When `CC` points to a C++ compiler (e.g. `aarch64-conda-linux-gnu-g++`),
    derives a matching C compiler sibling (or falls back to `gcc`/`cc`/`clang`)
    and preserves the C++ driver as `CXX` if `CXX` was unset.
    """
    source = os.environ if env is None else env
    path_env = source.get("PATH")
    raw_cc = source.get("CC", "").strip()
    raw_cxx = source.get("CXX", "").strip()

    c_compiler: str | None = None
    cxx_compiler: str | None = raw_cxx or None

    if raw_cc and is_cxx_compiler_driver(raw_cc):
        if cxx_compiler is None:
            cxx_compiler = raw_cc
        c_compiler = (
            _derive_c_from_cxx(raw_cc, path_env)
            or shutil.which("gcc", path=path_env)
            or shutil.which("cc", path=path_env)
            or shutil.which("clang", path=path_env)
        )
    elif raw_cc:
        c_compiler = raw_cc
    else:
        c_compiler = shutil.which("gcc", path=path_env) or shutil.which("cc", path=path_env)

    if cxx_compiler is None:
        cxx_compiler = (
            (_derive_cxx_from_c(c_compiler, path_env) if c_compiler else None)
            or shutil.which("g++", path=path_env)
            or shutil.which("c++", path=path_env)
            or shutil.which("clang++", path=path_env)
        )

    return c_compiler, cxx_compiler


def build_cmake_env(
    base_env: Mapping[str, str] | None,
    c_compiler: str | None,
    cxx_compiler: str | None,
) -> dict[str, str]:
    """Return a subprocess env dict with sanitized `CC` / `CXX` for nested CMake projects."""
    out = dict(os.environ if base_env is None else base_env)
    if c_compiler:
        out["CC"] = c_compiler
    else:
        out.pop("CC", None)
    if cxx_compiler:
        out["CXX"] = cxx_compiler
    else:
        out.pop("CXX", None)
    return out


def has_dot_path_component(path: Path) -> bool:
    """Return True if any resolved directory component begins with `.` (hidden dir)."""
    resolved = path.resolve()
    return any(part.startswith(".") and part not in (".", "..") for part in resolved.parts)


def _select_dot_free_stage_base(stage_base_override: Path | None = None) -> Path:
    candidates: list[Path] = []
    if stage_base_override is not None:
        candidates.append(stage_base_override)
    candidates.extend([Path(tempfile.gettempdir()), Path("/tmp"), Path("/var/tmp")])
    for cand in candidates:
        resolved = cand.resolve()
        if has_dot_path_component(resolved):
            continue
        try:
            resolved.mkdir(parents=True, exist_ok=True)
            if os.access(resolved, os.W_OK | os.X_OK):
                return resolved / "xengine-ascend-jit"
        except OSError:
            continue
    raise RuntimeError(
        "Cannot stage Ascend C csrc into a dot-free temporary directory "
        "(CANN glob skips dot-prefixed path components and fails with TooFewObj); "
        "set TMPDIR to a writable path without dot-prefixed directories."
    )


def _sync_csrc_tree(src_dir: Path, dst_dir: Path) -> None:
    """Incrementally mirror `src_dir` into `dst_dir`, excluding `build` and dot entries."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    expected_rel: set[Path] = set()
    for root, dirs, files in os.walk(src_dir):
        dirs[:] = [d for d in dirs if d != "build" and not d.startswith(".")]
        rel_root = Path(root).relative_to(src_dir)
        target_root = dst_dir / rel_root
        target_root.mkdir(parents=True, exist_ok=True)
        for fname in files:
            if fname.startswith("."):
                continue
            rel_file = rel_root / fname
            expected_rel.add(rel_file)
            src_file = Path(root) / fname
            dst_file = target_root / fname
            need_copy = True
            if dst_file.is_file():
                s_st = src_file.stat()
                d_st = dst_file.stat()
                if s_st.st_size == d_st.st_size and s_st.st_mtime_ns == d_st.st_mtime_ns:
                    need_copy = False
            if need_copy:
                shutil.copy2(src_file, dst_file)

    for root, dirs, files in os.walk(dst_dir, topdown=False):
        rel_root = Path(root).relative_to(dst_dir)
        for fname in files:
            rel_file = rel_root / fname
            if rel_file not in expected_rel:
                with suppress(OSError):
                    (Path(root) / fname).unlink()
        for dname in dirs:
            dpath = Path(root) / dname
            with suppress(OSError):
                if not any(dpath.iterdir()):
                    dpath.rmdir()


def prepare_jit_source_and_build_dirs(
    csrc_dir: Path,
    *,
    soc_version: str,
    cann_root: Path,
    stage_base_override: Path | None = None,
) -> tuple[Path, Path, bool]:
    """Return `(effective_src_dir, effective_build_dir, was_staged)`.

    If `csrc_dir` contains any dot-prefixed directory component, mirrors `csrc_dir`
    into a dot-free staging directory so CANN's `glob.glob('**/*.o', recursive=True)`
    discovers compiled host objects instead of failing with `TooFewObj`.
    """
    resolved_csrc = csrc_dir.resolve()
    if not has_dot_path_component(resolved_csrc):
        return resolved_csrc, resolved_csrc / "build", False

    stage_root = _select_dot_free_stage_base(stage_base_override)
    key = hashlib.sha256(
        f"{resolved_csrc}|{soc_version}|{cann_root.resolve()}".encode()
    ).hexdigest()[:16]
    stage_src = stage_root / key / "csrc"
    stage_build = stage_root / key / "build"
    if has_dot_path_component(stage_src) or has_dot_path_component(stage_build):
        raise RuntimeError(
            f"Staged Ascend C path still contains a dot-prefixed component: {stage_src}"
        )
    _sync_csrc_tree(resolved_csrc, stage_src)
    return stage_src, stage_build, True


def compute_build_fingerprint(
    csrc_dir: Path,
    *,
    soc_version: str,
    cann_root: Path,
    c_compiler: str | None,
    cxx_compiler: str | None,
) -> str:
    """Hash build toolchain inputs and `csrc` file metadata for sentinel invalidation."""
    h = hashlib.sha256()
    h.update(f"soc={soc_version}\ncann={cann_root.resolve()}\n".encode())
    h.update(f"cc={c_compiler or ''}\ncxx={cxx_compiler or ''}\n".encode())
    resolved = csrc_dir.resolve()
    entries: list[str] = []
    if resolved.is_dir():
        for root, dirs, files in os.walk(resolved):
            dirs[:] = sorted(d for d in dirs if d != "build" and not d.startswith("."))
            rel_root = Path(root).relative_to(resolved)
            for fname in sorted(files):
                if fname.startswith("."):
                    continue
                fpath = Path(root) / fname
                with suppress(OSError):
                    st = fpath.stat()
                    entries.append(f"{rel_root / fname}:{st.st_size}:{st.st_mtime_ns}")
    h.update("\n".join(entries).encode())
    return h.hexdigest()


def sentinel_path_for(build_dir: Path) -> Path:
    return build_dir / _BUILD_FAILED_SENTINEL


def read_build_failure_sentinel(build_dir: Path, expected_fingerprint: str) -> str | None:
    """Return cached error text if `.build_failed` matches `expected_fingerprint`."""
    path = sentinel_path_for(build_dir)
    if not path.is_file():
        return None
    with suppress(OSError, ValueError, TypeError):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if (
            isinstance(payload, dict)
            and payload.get("fingerprint") == expected_fingerprint
            and isinstance(payload.get("error"), str)
            and payload["error"]
        ):
            return payload["error"]
    return None


def write_build_failure_sentinel(build_dir: Path, fingerprint: str, error: str) -> Path | None:
    """Persist `.build_failed` sentinel so identical doomed builds are not retried on restart."""
    path = sentinel_path_for(build_dir)
    with suppress(OSError):
        build_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps({"fingerprint": fingerprint, "error": error}, sort_keys=True),
            encoding="utf-8",
        )
        os.replace(tmp, path)
        return path
    return None


def clear_build_failure_sentinel(build_dir: Path) -> None:
    with suppress(OSError):
        sentinel_path_for(build_dir).unlink()


def format_subprocess_error(exc: subprocess.CalledProcessError, *, max_lines: int = 20) -> str:
    """Format a concise, actionable summary including the tail of stderr/stdout."""
    cmd_str = (
        " ".join(str(x) for x in exc.cmd)
        if isinstance(exc.cmd, list | tuple)
        else str(exc.cmd)
    )
    raw_err = (exc.stderr or "").strip() if isinstance(exc.stderr, str) else ""
    raw_out = (exc.stdout or "").strip() if isinstance(exc.stdout, str) else ""
    detail = raw_err or raw_out
    if detail:
        lines = [line.rstrip() for line in detail.splitlines() if line.strip()]
        tail = "\n".join(lines[-max_lines:])
        return f"command failed (rc={exc.returncode}): {cmd_str}\n{tail}"
    return f"command failed (rc={exc.returncode}): {cmd_str}"
