# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Rank-local warmup manifest identity, path and storage metadata."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any


def normalize_warmup_backend(raw_backend: str | None) -> str:
    """Normalize runtime backend labels to canonical `KernelWarmupRegistry` backend names."""
    norm = str(raw_backend or "").strip().lower()
    if norm in ("", "auto", "cuda", "sm120"):
        return "sm120"
    if norm in ("sail", "ppu"):
        return "sail"
    if norm in ("ascend", "npu"):
        return "ascend"
    if norm in ("dcu", "hip", "rocm"):
        return "dcu"
    return norm


def normalize_warmup_model_family(model_type: str | None) -> str:
    """Normalize HF `model_type` strings to `KernelWarmupRegistry` model families."""
    norm = str(model_type or "").strip().lower()
    if norm.startswith(("qwen4", "qwen3_8", "qwen3_5")):
        return "qwen4"
    return norm


def resolve_warmup_manifest_output_path(manifest_path: str | Path, *, rank: int = 0) -> Path | None:
    """Resolve rank-safe warmup manifest path (rank 0 writes exact path; peers write `.rank<N>.json`)."""
    raw = str(manifest_path or "").strip()
    if not raw:
        return None
    if int(rank) == 0:
        return Path(raw)
    return Path(f"{raw}.rank{int(rank)}.json")


def read_kv_storage_bytes(data: Mapping[str, Any]) -> dict[str, int] | None:
    if "kv_storage_bytes" not in data:
        return None
    sizes = data["kv_storage_bytes"]
    if not isinstance(sizes, dict) or any(
        not isinstance(k, str) or type(v) is not int or v < 0 for k, v in sizes.items()
    ):
        raise ValueError("invalid kv_storage_bytes in warmup manifest")
    return dict(sizes)
