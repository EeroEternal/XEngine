# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

try:
    import torch
except ImportError:
    torch = None

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_build_tree_topology_masks_and_validation() -> None:
    if torch is None:
        pytest.skip("requires torch")
    from xengine_worker.tree_replay_ssm import build_tree_topology

    # Unbalanced 6-node tree:
    #       0
    #     /   \
    #    1     2
    #   / \     \
    #  3   4     5
    topo = build_tree_topology([-1, 0, 0, 1, 1, 2])
    assert topo.num_nodes == 6
    assert topo.max_depth == 2
    assert topo.depths == (0, 1, 1, 2, 2, 2)
    assert topo.paths[4] == (0, 1, 4)
    assert topo.paths[5] == (0, 2, 5)

    # Node 4 sees {0, 1, 4} and MUST NOT see sibling 2, 3, or 5.
    assert np.array_equal(topo.causal_mask[4], np.array([True, True, False, False, True, False]))
    assert np.array_equal(topo.causal_mask[5], np.array([True, False, True, False, False, True]))

    # Invalid topologies fail closed.
    with pytest.raises(ValueError, match="at least one root"):
        build_tree_topology([])
    with pytest.raises(ValueError, match="root parent_indices"):
        build_tree_topology([0, 0])
    with pytest.raises(ValueError, match="invalid parent_indices"):
        build_tree_topology([-1, 1])
    with pytest.raises(ValueError, match="invalid parent_indices"):
        build_tree_topology([-1, 0, 5])


@pytest.mark.parametrize("device_name", ["cpu", "cuda"])
def test_compact_and_replay_ssm_matches_sequential_decode_and_rolls_back(device_name: str) -> None:
    if torch is None:
        pytest.skip("requires torch")
    if device_name == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    from xengine_worker.slot_state import audit_slot_state_owner
    from xengine_worker.tree_replay_ssm import (
        GenericGatedDeltaReplayCell,
        TreeReplaySSMVerifier,
        build_tree_topology,
    )

    device = torch.device(device_name)
    torch.manual_seed(2026)

    topo = build_tree_topology([-1, 0, 0, 1, 1, 2, 4])
    max_seqs, num_heads, head_dim = 6, 4, 8
    cell_tree = GenericGatedDeltaReplayCell(
        max_seqs=max_seqs, num_heads=num_heads, head_dim=head_dim, conv_width=4, device=device
    )
    cell_ref = GenericGatedDeltaReplayCell(
        max_seqs=max_seqs, num_heads=num_heads, head_dim=head_dim, conv_width=4, device=device
    )
    audit_slot_state_owner(cell_tree, max_seqs)

    # Seed identical non-zero prior slot states.
    cell_tree.conv_state.normal_()
    cell_tree.ssm_state.normal_()
    cell_ref.conv_state.copy_(cell_tree.conv_state)
    cell_ref.ssm_state.copy_(cell_tree.ssm_state)

    slots = torch.tensor([1, 3, 4, 5], dtype=torch.int64, device=device)
    admissions = torch.tensor([101, 102, 103, 104], dtype=torch.int64, device=device)
    cell_tree.slot_admission_ids.index_copy_(0, slots, admissions)
    cell_ref.slot_admission_ids.index_copy_(0, slots, admissions)

    verifier = TreeReplaySSMVerifier(cell_tree)
    ckpt = verifier.checkpoint_slots(slots, admissions)

    # Corrupt live state (simulating dirty draft-tree forward) to prove checkpoint rollback works.
    cell_tree.conv_state.index_fill_(0, slots, 999.0)
    cell_tree.ssm_state.index_fill_(0, slots, -999.0)

    tree_inputs = torch.randn((4, topo.num_nodes, num_heads, head_dim + 1), device=device)
    # Heterogeneous accepted paths across the batch:
    # - seq 0: accepted_len = 0 (full rejection -> exact pre-tree state preserved!)
    # - seq 1: path (0,) len 1
    # - seq 2: path (0, 2, 5) len 3
    # - seq 3: path (0, 1, 4, 6) len 4
    accepted_paths = torch.tensor(
        [
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 2, 5, 0],
            [0, 1, 4, 6],
        ],
        dtype=torch.int64,
        device=device,
    )
    accepted_lens = torch.tensor([0, 1, 3, 4], dtype=torch.int64, device=device)

    outcome = verifier.compact_and_replay(
        checkpoint=ckpt,
        tree_inputs=tree_inputs,
        accepted_paths=accepted_paths,
        accepted_lens=accepted_lens,
        slots=slots,
        admissions=admissions,
    )

    # Reference: sequential step-by-step recurrence on `cell_ref`.
    ref_outputs = torch.zeros_like(outcome.compacted_outputs)
    for b in range(4):
        seq_len = int(accepted_lens[b].item())
        slot_b = slots[b : b + 1]
        for t in range(seq_len):
            node_idx = int(accepted_paths[b, t].item())
            ref_outputs[b, t] = cell_ref.replay_step(
                slot_b,
                tree_inputs[b : b + 1, node_idx],
                torch.tensor([True], device=device),
            )[0]

    assert torch.allclose(outcome.compacted_outputs, ref_outputs, atol=1e-6, rtol=1e-6)
    assert torch.allclose(cell_tree.conv_state, cell_ref.conv_state, atol=1e-6, rtol=1e-6)
    assert torch.allclose(cell_tree.ssm_state, cell_ref.ssm_state, atol=1e-6, rtol=1e-6)
    assert torch.equal(cell_tree.slot_admission_ids, cell_ref.slot_admission_ids)


@pytest.mark.parametrize("device_name", ["cpu", "cuda"])
def test_compact_tree_rejects_oob_active_paths_and_zeroes_nonfinite_padding(
    device_name: str,
) -> None:
    if torch is None:
        pytest.skip("requires torch")
    if device_name == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    from xengine_worker.tree_replay_ssm import (
        GenericGatedDeltaReplayCell,
        TreeReplaySSMVerifier,
        compact_accepted_tree_rows,
    )

    device = torch.device(device_name)

    # 1) Non-finite values (NaN, +Inf, -Inf) in rejected/padded tree nodes MUST become exact finite 0.0.
    tree_vals = torch.ones((2, 4, 3), device=device, dtype=torch.float32)
    tree_vals[0, 2, :] = float("nan")
    tree_vals[0, 3, :] = float("inf")
    tree_vals[1, 1, :] = float("-inf")
    paths = torch.tensor([[0, 2, 3], [0, 1, 0]], dtype=torch.int64, device=device)
    lens = torch.tensor([1, 0], dtype=torch.int64, device=device)
    compacted, valid_mask = compact_accepted_tree_rows(
        tree_vals, paths, lens, validate_bounds=True
    )
    assert torch.isfinite(compacted).all()
    assert torch.equal(compacted[0, 1:], torch.zeros((2, 3), device=device))
    assert torch.equal(compacted[1], torch.zeros((3, 3), device=device))
    assert valid_mask.tolist() == [[True, False, False], [False, False, False]]

    # 2) Out-of-bounds index in active prefix or out-of-bounds accepted_lens MUST raise ValueError
    #    BEFORE mutating live SSM slot state.
    cell = GenericGatedDeltaReplayCell(max_seqs=4, num_heads=2, head_dim=4, device=device)
    slots = torch.tensor([0, 1], dtype=torch.int64, device=device)
    admissions = torch.tensor([11, 12], dtype=torch.int64, device=device)
    cell.slot_admission_ids.index_copy_(0, slots, admissions)
    cell.ssm_state.fill_(3.25)
    verifier = TreeReplaySSMVerifier(cell)
    ckpt = verifier.checkpoint_slots(slots, admissions)

    # Mutate live state to a sentinel value; failed compact_and_replay must NOT overwrite it.
    cell.ssm_state.fill_(7.5)
    sentinel_before = cell.ssm_state.clone()
    tree_in = torch.zeros((2, 4, 2, 5), device=device)

    oob_paths = torch.tensor([[0, 99, 0], [0, 0, 0]], dtype=torch.int64, device=device)
    with pytest.raises(ValueError, match="out-of-range node index"):
        verifier.compact_and_replay(
            checkpoint=ckpt,
            tree_inputs=tree_in,
            accepted_paths=oob_paths,
            accepted_lens=torch.tensor([2, 1], dtype=torch.int64, device=device),
            slots=slots,
            admissions=admissions,
            validate_bounds=True,
        )
    assert torch.equal(cell.ssm_state, sentinel_before)

    oob_lens = torch.tensor([5, 1], dtype=torch.int64, device=device)
    with pytest.raises(ValueError, match="out-of-range length"):
        verifier.compact_and_replay(
            checkpoint=ckpt,
            tree_inputs=tree_in,
            accepted_paths=torch.zeros((2, 3), dtype=torch.int64, device=device),
            accepted_lens=oob_lens,
            slots=slots,
            admissions=admissions,
            validate_bounds=True,
        )
    assert torch.equal(cell.ssm_state, sentinel_before)
