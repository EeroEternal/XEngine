# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

import ast
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "model,extent,persistent,scratch",
    [
        (
            "qwen4_ascend", "state_slots",
            {"idx_k_tails", "gdn_conv_states", "gdn_ssm_states", "ple_conv_state",
             "ple_tok_hist", "slot_last_tok_npu"},
            set(),
        ),
        (
            "deepseek_v41_sm120", "ms", {"slot_last_tok_gpu", "slot_lb_gpu"},
            {"slots_cpu", "slots_gpu", "lookback_gpu", "lookback_cpu", "mla_bt_cpu",
             "mla_bt_gpu", "swa_bt_cpu", "swa_bt_gpu", "query_start_loc_cpu",
             "query_start_loc_gpu", "decode_qsl_gpu"},
        ),
    ],
)
def test_runner_slot_allocations(model, extent, persistent, scratch):
    models_dir = Path(__file__).parents[1] / "xengine_worker" / "models"
    sources = [models_dir / f"{model}.py"]
    helper_pkg = models_dir / f"_{model}"
    if helper_pkg.is_dir():
        sources.extend(sorted(helper_pkg.glob("*.py")))
    found = set()
    for source in sources:
        for node in ast.walk(ast.parse(source.read_text())):
            if not isinstance(node, ast.Assign | ast.AnnAssign):
                continue
            call = node.value
            if not isinstance(call, ast.Call) or not call.args or not ast.unparse(call.func).startswith("torch."):
                continue
            if not any(isinstance(dim, ast.Name) and dim.id == extent for dim in ast.walk(call.args[0])):
                continue
            target = node.targets[0] if isinstance(node, ast.Assign) else node.target
            if isinstance(target, ast.Attribute) and ast.unparse(target.value) == "self":
                found.add(target.attr)
    assert found == persistent | scratch and not persistent & scratch, (
        f"[XEngine-SLOT-01] {model} changed slot fields {found ^ (persistent | scratch)} "
        "| partial snapshots corrupt migrated requests "
        "| Fix: classify each slot allocation as persistent or scratch"
    )


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_penalty_restore(device):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from xengine_worker.sampler import SlotPenaltyState
    from xengine_worker.slot_state import (
        SlotStateLayout,
        audit_slot_state_owner,
        pack_slot_rows,
        unpack_slot_rows,
    )

    def vec(xs):
        return torch.tensor(xs, device=device)

    owners = {name: SlotPenaltyState(4, device=device, max_history=3) for name in ("a", "b")}
    state = owners["a"]
    audit_slot_state_owner(state, 4)
    state.extra = torch.zeros(4, device=device)
    with pytest.raises(ValueError, match="XEngine-SLOT-01"):
        audit_slot_state_owner(state, 4)
    del state.extra
    src, dst, admissions = vec([0, 1]), vec([3, 2]), vec([41, 42])
    for i, owner in enumerate(owners.values()):
        owner.slot_admission_ids[:2].copy_(admissions)
        for token in range(5):
            owner.record_sampled(src, vec([token + i, token + 2]))
    layout = SlotStateLayout(owners)
    assert layout.row_bytes % 16 == 0
    assert all(f.offset % 16 == 0 for f in layout.fields)
    with pytest.raises(ValueError, match="source slot admission"):
        pack_slot_rows(layout, src, admissions + 1)
    rows = pack_slot_rows(layout, src, admissions)
    with pytest.raises(ValueError, match="admission"):
        unpack_slot_rows(layout, rows, dst, admissions + 1)
    assert state.slot_counts[3] == 0
    bad = rows.clone()
    bad[1, :16].zero_()
    with pytest.raises(ValueError, match="unprepared"):
        unpack_slot_rows(layout, bad, dst, admissions)
    with pytest.raises(ValueError, match="duplicate"):
        unpack_slot_rows(layout, rows, vec([2, 2]), admissions)
    ptrs = [f.tensor.data_ptr() for f in layout.fields]
    unpack_slot_rows(layout, rows, dst, admissions)
    for field, ptr in zip(layout.fields, ptrs, strict=True):
        assert field.tensor.data_ptr() == ptr
        assert torch.equal(field.tensor[dst], field.tensor[src])
    state.reset_and_apply_penalties(
        torch.zeros((2, 10), device=device), slots=dst, reset_mask=vec([0, 0]),
        presence_penalties=vec([1, 1]), frequency_penalties=vec([1, 1]),
        admission_ids=vec([41, 44]),
    )
    assert state.slot_counts[dst].tolist() == [3, 0]


def test_host_slot_snapshot_pool_roundtrip_and_checksum_guards() -> None:
    torch = pytest.importorskip("torch")
    from xengine_worker.sampler import SlotPenaltyState
    from xengine_worker.shm_bridge import (
        KV_TRANSFER_STATUS_CHECKSUM_MISMATCH,
        KV_TRANSFER_STATUS_OK,
        KV_TRANSFER_STATUS_SLOT_MISMATCH,
    )
    from xengine_worker.slot_state import HostSlotSnapshotPool, SlotStateLayout

    device = torch.device("cpu")
    state = SlotPenaltyState(max_seqs=4, device=device, max_history=3)
    state.reset_and_apply_penalties(
        torch.zeros((1, 10), device=device),
        slots=torch.tensor([1], dtype=torch.int64),
        reset_mask=torch.tensor([1], dtype=torch.int64),
        presence_penalties=torch.tensor([1], dtype=torch.int64),
        frequency_penalties=torch.tensor([1], dtype=torch.int64),
        admission_ids=torch.tensor([77], dtype=torch.int64),
    )
    for tok in (4, 6, 8, 9):
        state.record_sampled(
            torch.tensor([1], dtype=torch.int64),
            torch.tensor([tok], dtype=torch.int64),
        )
    expected_tokens = state.slot_tokens[1].clone()
    expected_counts = state.slot_counts[1].clone()

    layout = SlotStateLayout({"penalty": state})
    pool = HostSlotSnapshotPool(layout, num_snapshot_slots=2)

    assert pool.snapshot_slot(1, 0, 77) == KV_TRANSFER_STATUS_OK
    assert pool.snapshot_slot(1, 0, 999) == KV_TRANSFER_STATUS_SLOT_MISMATCH

    # Corrupt byte in snapshot 0 -> checksum mismatch leaves destination slot 2 untouched.
    pool._arena[0, -1] ^= 0xFF
    assert pool.restore_slot(2, 0, 77) == KV_TRANSFER_STATUS_CHECKSUM_MISMATCH
    assert int(state.slot_counts[2].item()) == 0

    # Re-snapshot cleanly, reject mismatched admission, then restore into slot 2.
    assert pool.snapshot_slot(1, 1, 77) == KV_TRANSFER_STATUS_OK
    assert pool.restore_slot(2, 1, 78) == KV_TRANSFER_STATUS_SLOT_MISMATCH
    assert pool.restore_slot(2, 1, 77) == KV_TRANSFER_STATUS_OK
    assert torch.equal(state.slot_tokens[2], expected_tokens)
    assert torch.equal(state.slot_counts[2], expected_counts)
    assert int(state.slot_admission_ids[2].item()) == 77
