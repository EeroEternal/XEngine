# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Backend-neutral two-stage `compact + ReplaySSM` tree speculation engine.

Supports arbitrary draft tree topologies across any recurrent / hybrid SSM backend
(SM120, SAIL, Ascend, DCU) without hardware-specific kernel imports:
1. Validate tree topology (`TreeTopology`) and build causal tree attention masks.
2. Checkpoint pre-tree slot recurrent states via `SlotStateLayout` (`pack_slot_rows`).
3. Compact only the verified accepted tree path per sequence (`compact_accepted_tree_rows`).
4. Replay the exact recurrent SSM transition sequentially over the compacted accepted
   prefix, leaving rejected branches and `accepted_len == 0` slots untouched.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import torch

from xengine_worker.slot_state import (
    SlotStateExporter,
    SlotStateLayout,
    pack_slot_rows,
    unpack_slot_rows,
)


@dataclass(frozen=True)
class TreeTopology:
    """Validated draft tree topology with precomputed causal mask and ancestor paths."""

    parent_indices: tuple[int, ...]
    depths: tuple[int, ...]
    paths: tuple[tuple[int, ...], ...]
    causal_mask: np.ndarray

    @property
    def num_nodes(self) -> int:
        return len(self.parent_indices)

    @property
    def max_depth(self) -> int:
        return max(self.depths) if self.depths else 0


def build_tree_topology(parent_indices: Sequence[int]) -> TreeTopology:
    """Validate `parent_indices` and construct causal tree mask + root-to-node paths.

    Requires a topological ordering with root at index 0 (`parent_indices[0] == -1`)
    and `0 <= parent_indices[i] < i` for all `i > 0`.
    """
    parents = tuple(int(p) for p in parent_indices)
    n = len(parents)
    if n == 0:
        raise ValueError("tree topology requires at least one root node")
    if parents[0] != -1:
        raise ValueError(f"tree root parent_indices[0] must be -1 (got {parents[0]})")

    depths: list[int] = [0]
    paths: list[tuple[int, ...]] = [(0,)]
    mask = np.zeros((n, n), dtype=bool)
    mask[0, 0] = True

    for idx in range(1, n):
        parent = parents[idx]
        if parent < 0 or parent >= idx:
            raise ValueError(
                f"invalid parent_indices[{idx}]={parent}: expected 0 <= parent < {idx}"
            )
        depths.append(depths[parent] + 1)
        path = (*paths[parent], idx)
        paths.append(path)
        for anc in path:
            mask[idx, anc] = True

    return TreeTopology(
        parent_indices=parents,
        depths=tuple(depths),
        paths=tuple(paths),
        causal_mask=mask,
    )


def compact_accepted_tree_rows(
    tree_values: torch.Tensor,
    accepted_paths: torch.Tensor,
    accepted_lens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather accepted tree nodes into dense `(B, max_len, ...)` rows and valid mask.

    Args:
        tree_values: Tensor of shape `(B, N, *feat)` containing per-node inputs/activations.
        accepted_paths: Int64 tensor of shape `(B, max_len)` indexing into `0..N-1`.
        accepted_lens: Int64 tensor of shape `(B,)` with values in `0..=max_len`.

    Returns:
        `(compacted, valid_mask)` where `compacted` has shape `(B, max_len, *feat)` with
        positions `>= accepted_lens[b]` zeroed and `valid_mask` is bool `(B, max_len)`.
    """
    if tree_values.ndim < 2:
        raise ValueError(f"tree_values must have ndim >= 2 (got shape {tuple(tree_values.shape)})")
    bsz, num_nodes = tree_values.shape[0], tree_values.shape[1]
    if accepted_paths.ndim != 2 or accepted_paths.shape[0] != bsz:
        raise ValueError(
            f"accepted_paths shape {tuple(accepted_paths.shape)} does not match batch {bsz}"
        )
    if accepted_lens.ndim != 1 or accepted_lens.shape[0] != bsz:
        raise ValueError(
            f"accepted_lens shape {tuple(accepted_lens.shape)} does not match batch {bsz}"
        )
    max_len = accepted_paths.shape[1]
    device = tree_values.device
    safe_idx = accepted_paths.to(device=device, dtype=torch.int64).clamp(0, max(num_nodes - 1, 0))
    lens = accepted_lens.to(device=device, dtype=torch.int64).clamp(0, max_len)
    steps = torch.arange(max_len, device=device, dtype=torch.int64).unsqueeze(0)
    valid_mask = steps < lens.unsqueeze(1)

    feat_shape = tree_values.shape[2:]
    flat_tree = tree_values.reshape(bsz, num_nodes, -1)
    gather_idx = safe_idx.unsqueeze(-1).expand(bsz, max_len, flat_tree.shape[-1])
    gathered = torch.gather(flat_tree, dim=1, index=gather_idx)
    gathered = gathered * valid_mask.unsqueeze(-1).to(dtype=gathered.dtype)
    return gathered.reshape(bsz, max_len, *feat_shape), valid_mask


class ReplaySSMCell(SlotStateExporter, Protocol):
    """Protocol for any recurrent SSM layer supporting masked sequential replay."""

    def replay_step(
        self,
        slots: torch.Tensor,
        step_input: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Advance slot states by one token for rows where `active_mask` is True."""
        ...


class GenericGatedDeltaReplayCell:
    """Backend-neutral Conv1d + Gated-Delta recurrent cell for generic ReplaySSM verification.

    Maintains slot-indexed `(conv_state, ssm_state, slot_admission_ids)` exported via
    `SlotStateExporter` so checkpoints and rollbacks reuse `SlotStateLayout`.
    """

    def __init__(
        self,
        *,
        max_seqs: int,
        num_heads: int,
        head_dim: int,
        conv_width: int = 4,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if max_seqs <= 0 or num_heads <= 0 or head_dim <= 0 or conv_width <= 0:
            raise ValueError("SSM cell dimensions must be positive")
        dev = torch.device(device)
        self.max_seqs = int(max_seqs)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.conv_width = int(conv_width)
        self.conv_state = torch.zeros(
            (self.max_seqs, self.conv_width, self.num_heads, self.head_dim),
            device=dev,
            dtype=dtype,
        )
        self.ssm_state = torch.zeros(
            (self.max_seqs, self.num_heads, self.head_dim),
            device=dev,
            dtype=dtype,
        )
        self.slot_admission_ids = torch.zeros((self.max_seqs,), device=dev, dtype=torch.int64)
        self.conv_weight = torch.linspace(
            0.1, 0.4, steps=self.conv_width, device=dev, dtype=dtype
        ).reshape(1, self.conv_width, 1, 1)

    def slot_state_tensors(self) -> Mapping[str, torch.Tensor]:
        return {
            "conv_state": self.conv_state,
            "ssm_state": self.ssm_state,
            "slot_admission_ids": self.slot_admission_ids,
        }

    def replay_step(
        self,
        slots: torch.Tensor,
        step_input: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Apply one depthwise conv + gated-delta step on `slots` where `active_mask` is True.

        `step_input` has shape `(B, num_heads, head_dim + 1)` where channel `:-1` is the
        value/update vector `x` and channel `-1` is the raw decay logit `g`.
        """
        slots_i64 = slots.to(device=self.ssm_state.device, dtype=torch.int64)
        x = step_input[..., :-1]
        gate = torch.sigmoid(step_input[..., -1:])
        mask_conv = active_mask.reshape(-1, 1, 1, 1)
        mask_ssm = active_mask.reshape(-1, 1, 1)

        prev_conv = self.conv_state.index_select(0, slots_i64)
        next_conv = torch.cat((prev_conv[:, 1:, :, :], x.unsqueeze(1)), dim=1)
        conv_out = (next_conv * self.conv_weight).sum(dim=1)

        prev_ssm = self.ssm_state.index_select(0, slots_i64)
        next_ssm = gate * prev_ssm + (1.0 - gate) * conv_out

        updated_conv = torch.where(mask_conv, next_conv, prev_conv)
        updated_ssm = torch.where(mask_ssm, next_ssm, prev_ssm)
        self.conv_state.index_copy_(0, slots_i64, updated_conv)
        self.ssm_state.index_copy_(0, slots_i64, updated_ssm)
        return torch.where(mask_ssm, next_ssm, torch.zeros_like(next_ssm))


@dataclass(frozen=True)
class TreeReplayOutcome:
    """Outputs of one `compact + ReplaySSM` tree verification step."""

    compacted_outputs: torch.Tensor
    valid_mask: torch.Tensor
    accepted_lens: torch.Tensor


class TreeReplaySSMVerifier:
    """Coordinates pre-tree state checkpointing, accepted-path compaction, and SSM replay."""

    def __init__(self, cell: ReplaySSMCell) -> None:
        self.cell = cell
        self.layout = SlotStateLayout({"ssm": cell})

    def checkpoint_slots(self, slots: torch.Tensor, admissions: torch.Tensor) -> torch.Tensor:
        """Snapshot pre-tree slot states via `SlotStateLayout` before speculative execution."""
        return pack_slot_rows(self.layout, slots, admissions)

    def rollback_slots(
        self,
        checkpoint: torch.Tensor,
        slots: torch.Tensor,
        admissions: torch.Tensor,
    ) -> None:
        """Restore exact pre-tree slot states (e.g. before clean replay or on full rejection)."""
        unpack_slot_rows(self.layout, checkpoint, slots, admissions)

    def compact_and_replay(
        self,
        *,
        checkpoint: torch.Tensor,
        tree_inputs: torch.Tensor,
        accepted_paths: torch.Tensor,
        accepted_lens: torch.Tensor,
        slots: torch.Tensor,
        admissions: torch.Tensor,
    ) -> TreeReplayOutcome:
        """Restore `checkpoint`, compact accepted tree rows, and replay SSM strictly over valid steps."""
        self.rollback_slots(checkpoint, slots, admissions)
        compacted_in, valid_mask = compact_accepted_tree_rows(
            tree_inputs, accepted_paths, accepted_lens
        )
        max_len = compacted_in.shape[1]
        outputs: list[torch.Tensor] = []
        for step_idx in range(max_len):
            step_out = self.cell.replay_step(
                slots,
                compacted_in[:, step_idx],
                valid_mask[:, step_idx],
            )
            outputs.append(step_out)
        if outputs:
            stacked = torch.stack(outputs, dim=1)
        else:
            stacked = compacted_in[:, :0]
        return TreeReplayOutcome(
            compacted_outputs=stacked,
            valid_mask=valid_mask,
            accepted_lens=accepted_lens,
        )
