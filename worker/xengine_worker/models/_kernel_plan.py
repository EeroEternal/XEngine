# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Immutable attention bindings selected before graph capture."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AttentionPrologue:
    """Owns normalization, rotary embedding and paged KV writes, including packing."""

    decode: Callable[..., None]
    varlen: Callable[..., None]


@dataclass(frozen=True, slots=True)
class KernelPlan:
    """Core attention consumes the KV state produced by the prologue."""

    prologue: AttentionPrologue
    decode: Callable[..., None]
    prefill: Callable[..., None]

    @classmethod
    def select(
        cls,
        registry: Mapping[tuple[str, int], KernelPlan],
        *,
        backend: str,
        page_block_tokens: int,
    ) -> KernelPlan:
        try:
            return registry[backend, page_block_tokens]
        except KeyError as exc:
            raise ValueError(
                f"No attention kernels for {backend=} with {page_block_tokens=}"
            ) from exc
