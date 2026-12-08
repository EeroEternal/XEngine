# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""T-Head PPU-ZW810E (`ppu001` / SAIL 1.7 / HGGC 12.3 / Triton-for-SAIL) kernel layer."""

from __future__ import annotations

import importlib

SAIL_OPERATOR_FAMILIES: tuple[str, ...] = (
    "moe_experts",
    "sparse_attn",
    "mhc_mixes",
    "icn_allreduce",
    "attn_qkv_o_proj",
    "engram_compressor_indexer",
    "lm_head",
)

_SUBMODULES: frozenset[str] = frozenset({"dsv41_sail_ops", "ppu_collectives"})

__all__ = [
    "SAIL_OPERATOR_FAMILIES",
    "dsv41_sail_ops",
    "ppu_collectives",
]


def __getattr__(name: str):
    if name in _SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
