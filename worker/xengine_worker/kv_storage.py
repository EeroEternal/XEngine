# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Per-rank KV backing storage at warmup. Reads tensor metadata only."""

from __future__ import annotations

from collections import Counter
from typing import Any


class StorageTally:
    def __init__(self) -> None:
        self._allocations: dict[tuple[str, int], dict[str, int]] = {}

    def add(self, tensor: Any, group: str) -> None:
        if tensor is not None:
            self._record(tensor, {group: tensor.untyped_storage().nbytes()})

    def split(self, tensor: Any, axis: int, parts: dict[str, int]) -> None:
        """Partition a dense allocation by rows, even when the slot axis is internal."""
        rows = tensor.shape[axis]
        size = tensor.untyped_storage().nbytes()
        if (
            rows <= 0
            or not tensor.is_contiguous()
            or tensor.numel() * tensor.element_size() != size
            or min(parts.values()) < 0
            or sum(parts.values()) != rows
        ):
            self.add(tensor, "unclassified")
            return
        self._record(tensor, {name: count * (size // rows) for name, count in parts.items()})

    def _record(self, tensor: Any, parts: dict[str, int]) -> None:
        storage = tensor.untyped_storage()
        if not storage.nbytes():
            return
        # Views can have different tensor pointers into the same allocation.
        key = (str(storage.device), storage.data_ptr())
        if self._allocations.setdefault(key, parts) != parts:
            self._allocations[key] = {"shared": storage.nbytes()}

    def totals(self) -> dict[str, int]:
        sizes: Counter[str] = Counter()
        for parts in self._allocations.values():
            sizes.update(parts)
        return dict(sorted(sizes.items()))


def _deepseek_v41(runner: Any, tally: StorageTally) -> None:
    arena = runner.kv_arena
    scratch = runner.dspark_scratch_arena_base
    mla_end = scratch[0] if scratch else arena.shape[0]
    mla_start = runner.mla_arena_base[0] if runner.mla_arena_base else mla_end
    swa = runner.swa_arena_base
    main_end = swa[runner.num_layers] if len(swa) > runner.num_layers else mla_start
    tally.split(
        arena,
        0,
        {
            "sliding_window": main_end,
            "mla": mla_end - mla_start,
            "speculative": mla_start - main_end + arena.shape[0] - mla_end,
        },
    )
    for tensor in (*runner.indexer_k_cache, *runner.indexer_k_scale):
        tally.add(tensor, "index")
    tally.add(runner.comp_even_state, "compressor")


def _qwen4(runner: Any, tally: StorageTally) -> None:
    for tensor in (runner.k_caches, runner.v_caches):
        tally.add(tensor, "full_history")
    tally.add(runner.idx_k_comp_caches, "index")
    checkpoints = runner.num_recurrent_checkpoints
    for field, group, axis in (
        ("conv_states", "gdn", 2),
        ("ssm_states", "gdn", 2),
        ("ple_tok_hist", "ple", 0),
        ("ple_conv_state", "ple", 0),
        ("idx_k_tails", "index", 1),
    ):
        tally.add(getattr(runner, field), group)
        cached = getattr(runner, f"cached_{field}")
        if cached is not None:
            tally.split(
                cached,
                axis,
                {
                    f"checkpoint_{group}": checkpoints,
                    "speculative": cached.shape[axis] - checkpoints,
                },
            )
    draft = runner.mtp_drafter
    if draft is not None:
        for tensor in (
            draft.k_cache,
            draft.v_cache,
            draft.idx_k_comp_cache,
            draft.idx_k_tail,
            draft.saved_idx_k_tail_buf,
            draft.batch_saved_idx_k_tail_buf,
        ):
            tally.add(tensor, "speculative")


def kv_storage_bytes(runner: Any, backend: str) -> dict[str, int] | None:
    if backend != "sm120":
        return None
    collect = {
        "DeepSeekV41Sm120StepRunner": _deepseek_v41,
        "Qwen4StepRunner": _qwen4,
    }.get(type(runner).__name__)
    if collect is None:
        return None
    tally = StorageTally()
    collect(runner, tally)
    return tally.totals()
