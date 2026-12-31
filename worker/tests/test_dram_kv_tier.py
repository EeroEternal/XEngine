# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Unit tests for Host DRAM KV tier, NUMA mbind helper, and `sm_h2d` copier."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from xengine_worker.env_config import WorkerRuntimeConfig
from evokernels.sm120.sm_h2d import SmH2dCopier
from xengine_worker.kv_dram_tier import (
    KV_TRANSFER_DIR_D2H,
    KV_TRANSFER_DIR_H2D,
    DramKvChecksumError,
    DramKvTransferError,
    HostDramKvTier,
    TransferBatchOutcome,
)
from xengine_worker.numa_pin import bind_memory_to_numa_node


def test_host_dram_kv_tier_d2h_and_h2d_roundtrip_multi_layer() -> None:
    total_hbm_blocks = 8
    num_dram_blocks = 4
    # Heterogeneous layer shapes mirroring DeepSeek-V4.1 (2x SWA, 1x MLA, 2x Indexer)
    swa = torch.randint(0, 256, (total_hbm_blocks * 2, 1, 8, 16), dtype=torch.uint8)
    mla = torch.randint(0, 256, (total_hbm_blocks, 1, 16, 16), dtype=torch.uint8)
    idx = torch.randint(0, 256, (total_hbm_blocks * 2, 64), dtype=torch.uint8)

    expected_swa_b2 = swa[4:6].clone()
    expected_mla_b2 = mla[2:3].clone()
    expected_idx_b2 = idx[4:6].clone()

    tier = HostDramKvTier(
        [swa, mla, idx],
        total_hbm_blocks=total_hbm_blocks,
        num_dram_blocks=num_dram_blocks,
        device=torch.device("cpu"),
        numa_node=-1,
    )
    assert tier.bytes_per_block == (2 * 8 * 16) + (16 * 16) + (2 * 64)

    # 1. Offload HBM logical block 2 -> DRAM slot 1
    tier.execute_transfers(
        np.array([2], dtype=np.int32),
        np.array([1], dtype=np.int32),
        np.array([KV_TRANSFER_DIR_D2H], dtype=np.int32),
        1,
    )
    assert tier.offload_ops == 1

    # Overwrite HBM block 2 and target block 5 with zeros to prove reload restores from DRAM
    swa[4:6].zero_()
    mla[2:3].zero_()
    idx[4:6].zero_()
    swa[10:12].zero_()
    mla[5:6].zero_()
    idx[10:12].zero_()

    # 2. Reload DRAM slot 1 -> HBM logical block 5 (simulating 10% Loading Area reload)
    tier.execute_transfers(
        np.array([5], dtype=np.int32),
        np.array([1], dtype=np.int32),
        np.array([KV_TRANSFER_DIR_H2D], dtype=np.int32),
        1,
    )
    assert tier.reload_ops == 1
    assert torch.equal(swa[10:12], expected_swa_b2)
    assert torch.equal(mla[5:6], expected_mla_b2)
    assert torch.equal(idx[10:12], expected_idx_b2)


def test_host_dram_kv_tier_rejects_out_of_bounds_and_invalid_direction() -> None:
    buf = torch.zeros((4, 32), dtype=torch.uint8)
    tier = HostDramKvTier(
        [buf],
        total_hbm_blocks=4,
        num_dram_blocks=2,
        device=torch.device("cpu"),
    )
    with pytest.raises(ValueError, match="hbm_page_id"):
        tier.execute_transfers(
            np.array([4], dtype=np.int32),
            np.array([0], dtype=np.int32),
            np.array([KV_TRANSFER_DIR_D2H], dtype=np.int32),
            1,
        )
    with pytest.raises(ValueError, match="dram_slot_id"):
        tier.execute_transfers(
            np.array([0], dtype=np.int32),
            np.array([2], dtype=np.int32),
            np.array([KV_TRANSFER_DIR_H2D], dtype=np.int32),
            1,
        )
    with pytest.raises(ValueError, match="direction"):
        tier.execute_transfers(
            np.array([0], dtype=np.int32),
            np.array([0], dtype=np.int32),
            np.array([9], dtype=np.int32),
            1,
        )


def test_sm_h2d_copier_int32_and_int64_fallback_on_host() -> None:
    copier = SmH2dCopier(enabled=True)
    src32 = torch.tensor([11, 22, 33, 44], dtype=torch.int32)
    dst32 = torch.zeros_like(src32)
    copier.copy_async(dst32, src32)
    assert torch.equal(dst32, src32)

    src64 = torch.tensor([100, 200, 300], dtype=torch.int64)
    dst64 = torch.zeros_like(src64)
    copier.copy_async(dst64, src64)
    assert torch.equal(dst64, src64)
    assert copier.fallback_copies == 2


def test_env_config_dram_kv_and_sm_h2d_flags() -> None:
    cfg = WorkerRuntimeConfig.from_env(
        {"XENGINE_DRAM_KV_BLOCKS": "512", "XENGINE_ENABLE_SM_H2D": "0"}
    )
    assert cfg.dram_kv_blocks == 512
    assert cfg.enable_sm_h2d is False

    with pytest.raises(ValueError, match="XENGINE_DRAM_KV_BLOCKS"):
        WorkerRuntimeConfig.from_env({"XENGINE_DRAM_KV_BLOCKS": "-1"})


def test_bind_memory_to_numa_node_handles_invalid_inputs_safely() -> None:
    assert bind_memory_to_numa_node(0, 4096, 0) is False
    assert bind_memory_to_numa_node(4096, 4096, -1) is False


def test_host_dram_kv_tier_rejects_non_contiguous_buffer() -> None:
    non_contig = torch.zeros((4, 32), dtype=torch.uint8).t()
    with pytest.raises(ValueError, match="contiguous"):
        HostDramKvTier(
            [non_contig],
            total_hbm_blocks=4,
            num_dram_blocks=2,
            device=torch.device("cpu"),
        )


def test_host_dram_kv_tier_lossless_multi_plane_codec_0ulp_and_crc32_guard() -> None:
    from evokernels.sm120.kv_rans_codec import (
        decode_lossless_kv_packet,
        encode_lossless_kv_packet,
    )

    # Realistic 128-row DSv41 584B compound KV page: structured FP8 latent + BF16 RoPE + scales
    torch.manual_seed(20261128)
    page = torch.zeros((4, 128, 584), dtype=torch.uint8)
    # Simulated FP8 E4M3 Gaussian latent (clustered exponents around 120..128)
    fp8_vals = (torch.randn((4, 128, 512), dtype=torch.bfloat16) * 0.25).to(
        torch.float8_e4m3fn
    )
    page[:, :, :512] = fp8_vals.view(torch.uint8)
    page[:, :, 512:520] = 125  # UE8M0 / E4M3 block scales
    rope_bf16 = (torch.randn((4, 128, 32), dtype=torch.bfloat16) * 0.5).view(torch.uint8)
    page[:, :, 520:584] = rope_bf16
    expected_b1 = page[1].clone()

    tier = HostDramKvTier(
        [page],
        total_hbm_blocks=4,
        num_dram_blocks=2,
        device=torch.device("cpu"),
        codec="lossless",
    )
    tier.execute_transfers(
        np.array([1], dtype=np.int32),
        np.array([0], dtype=np.int32),
        np.array([KV_TRANSFER_DIR_D2H], dtype=np.int32),
        1,
    )
    assert tier.offload_ops == 1
    assert tier.compression_ratio > 1.25
    assert tier.last_batch_mode == "lossless_zkv1"

    page[1].zero_()
    page[3].zero_()
    tier.execute_transfers(
        np.array([3], dtype=np.int32),
        np.array([0], dtype=np.int32),
        np.array([KV_TRANSFER_DIR_H2D], dtype=np.int32),
        1,
    )
    assert tier.reload_ops == 1
    assert tier.crc32_verified_blocks == 1
    assert torch.equal(page[3], expected_b1)  # Exact 0-ULP bit-for-bit equality

    # Verify IEEE 802.3 CRC32 rejects single-bit corruption
    raw = bytes(expected_b1.numpy().tobytes())
    pkt, stats = encode_lossless_kv_packet(raw, rows=128, row_stride=584)
    assert stats.compression_ratio > 1.25
    assert decode_lossless_kv_packet(pkt, rows=128, row_stride=584) == raw
    corrupted = bytearray(pkt)
    corrupted[-1] ^= 0x01
    with pytest.raises(ValueError, match="CRC32|Error"):
        decode_lossless_kv_packet(bytes(corrupted), rows=128, row_stride=584)


def test_host_dram_kv_tier_int8_symm_codec_roundtrip() -> None:
    cfg = WorkerRuntimeConfig.from_env({"XENGINE_KV_DRAM_CODEC": "int8"})
    assert cfg.kv_dram_codec == "int8"

    torch.manual_seed(20261206)
    total_hbm_blocks = 4
    swa = (torch.randn((total_hbm_blocks, 128, 512), dtype=torch.bfloat16) * 0.5).contiguous()
    idx = (torch.randn((total_hbm_blocks, 64, 128), dtype=torch.bfloat16) * 0.5).contiguous()
    exp_swa = swa[1].clone()
    exp_idx = idx[1].clone()

    tier = HostDramKvTier(
        [swa, idx],
        total_hbm_blocks=total_hbm_blocks,
        num_dram_blocks=2,
        device=torch.device("cpu"),
        codec="int8",
    )
    assert tier.compression_ratio == 1.0  # before any offload
    assert tier.arena_row_bytes < int(tier.bytes_per_block * 0.52)

    tier.execute_transfers(
        np.array([1], dtype=np.int32),
        np.array([0], dtype=np.int32),
        np.array([KV_TRANSFER_DIR_D2H], dtype=np.int32),
        1,
    )
    assert tier.offload_ops == 1
    assert tier.last_batch_mode == "int8_symm"
    assert tier.compression_ratio > 1.95

    swa[1].zero_()
    idx[1].zero_()
    swa[3].zero_()
    idx[3].zero_()
    tier.execute_transfers(
        np.array([3], dtype=np.int32),
        np.array([0], dtype=np.int32),
        np.array([KV_TRANSFER_DIR_H2D], dtype=np.int32),
        1,
    )
    assert tier.reload_ops == 1
    cos_swa = torch.nn.functional.cosine_similarity(
        swa[3].float().flatten(), exp_swa.float().flatten(), dim=0
    ).item()
    cos_idx = torch.nn.functional.cosine_similarity(
        idx[3].float().flatten(), exp_idx.float().flatten(), dim=0
    ).item()
    assert cos_swa > 0.9999
    assert cos_idx > 0.9999
    tier.close()


def test_host_dram_kv_tier_rans_gpu_batched_multilayer_roundtrip_sm120() -> None:
    """Verify batched multi-layer SM120 GPU rANS encode/decode roundtrips 0-ULP bit-exact."""
    if (
        not torch.cuda.is_available()
        or getattr(torch.version, "hip", None) is not None
        or torch.cuda.get_device_capability(0) != (12, 0)
    ):
        pytest.skip("SM120 CUDA device required for batched GPU rANS codec test")

    device = torch.device("cuda:0")
    torch.manual_seed(20261223)

    # 3 heterogeneous layer layouts exercising 584B split, 576B split, and raw passthrough.
    mla_584 = torch.zeros((4, 128, 584), dtype=torch.uint8, device=device)
    mla_584[:, :, :512] = (
        (torch.randn((4, 128, 512), dtype=torch.bfloat16, device=device) * 0.25)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
    )
    mla_584[:, :, 512:520] = 125
    mla_584[:, :, 520:584] = (
        (torch.randn((4, 128, 32), dtype=torch.bfloat16, device=device) * 0.5).view(torch.uint8)
    )

    mla_576 = torch.zeros((4, 128, 576), dtype=torch.uint8, device=device)
    mla_576[:, :, :512] = mla_584[:, :, :512]
    mla_576[:, :, 512:576] = mla_584[:, :, 520:584]

    raw_small = torch.randint(0, 256, (4, 16384), dtype=torch.uint8, device=device)

    exp_584 = mla_584[1].clone()
    exp_576 = mla_576[1].clone()
    exp_raw = raw_small[1].clone()

    tier = HostDramKvTier(
        [mla_584, mla_576, raw_small],
        total_hbm_blocks=4,
        num_dram_blocks=2,
        device=device,
        codec="rans_gpu",
    )
    try:
        tier.execute_transfers(
            np.array([1], dtype=np.int32),
            np.array([0], dtype=np.int32),
            np.array([KV_TRANSFER_DIR_D2H], dtype=np.int32),
            1,
        )
        assert tier.last_batch_mode == "rans_gpu"
        assert tier.offload_ops == 1
        assert tier.gpu_rans_chunks_encoded == 3
        assert tier.compression_ratio > 1.1

        mla_584[1].zero_()
        mla_576[1].zero_()
        raw_small[1].zero_()
        mla_584[3].zero_()
        mla_576[3].zero_()
        raw_small[3].zero_()

        tier.execute_transfers(
            np.array([3], dtype=np.int32),
            np.array([0], dtype=np.int32),
            np.array([KV_TRANSFER_DIR_H2D], dtype=np.int32),
            1,
        )
        torch.cuda.synchronize(device)
        assert tier.reload_ops == 1
        assert tier.gpu_rans_chunks_decoded == 3
        assert tier.crc32_verified_blocks == 1
        assert torch.equal(mla_584[3], exp_584)
        assert torch.equal(mla_576[3], exp_576)
        assert torch.equal(raw_small[3], exp_raw)
    finally:
        tier.close()


def test_host_dram_kv_tier_checksum_verification_aborts_batch_atomically_and_quarantines() -> None:
    buf = torch.randint(0, 256, (4, 64), dtype=torch.uint8)
    expected_b0 = buf[0].clone()
    expected_b1 = buf[1].clone()
    tier = HostDramKvTier(
        [buf],
        total_hbm_blocks=4,
        num_dram_blocks=2,
        device=torch.device("cpu"),
        verify_checksums=True,
        recurrent_offload_slots=4,
        enable_preemption_store=True,
    )
    assert tier.contain_transfer_errors is False
    tier.execute_transfers(
        np.array([0, 1], dtype=np.int32),
        np.array([0, 1], dtype=np.int32),
        np.array([KV_TRANSFER_DIR_D2H, KV_TRANSFER_DIR_D2H], dtype=np.int32),
        2,
    )
    buf[2].zero_()
    tier.execute_transfers(
        np.array([2], dtype=np.int32),
        np.array([0], dtype=np.int32),
        np.array([KV_TRANSFER_DIR_H2D], dtype=np.int32),
        1,
    )
    assert tier.kv_checksum_verified_blocks == 1
    assert torch.equal(buf[2], expected_b0)

    # Corrupt host DRAM slot 0 in-place: multi-page H2D restore [slot 0 (corrupt), slot 1 (valid)]
    # must abort the ENTIRE batch BEFORE writing ANY page, quarantine slot 0, and raise DramKvChecksumError.
    tier.dram_arena[0, 10] ^= 0xFF
    buf[2].fill_(0x5A)
    buf[3].fill_(0x5A)
    with pytest.raises(DramKvChecksumError, match="checksum mismatch") as exc_info:
        tier.execute_transfers(
            np.array([2, 3], dtype=np.int32),
            np.array([0, 1], dtype=np.int32),
            np.array([KV_TRANSFER_DIR_H2D, KV_TRANSFER_DIR_H2D], dtype=np.int32),
            2,
        )
    assert exc_info.value.slot_ids == (0,)
    assert tier.kv_checksum_mismatches == 1
    assert 0 in tier.quarantined_slots
    assert torch.all(buf[2] == 0x5A)
    assert torch.all(buf[3] == 0x5A)
    events = tier.drain_error_events()
    assert len(events) == 1 and events[0].error_kind == "checksum_mismatch"

    # Uncorrupted slot 1 still restores cleanly on its own.
    tier.execute_transfers(
        np.array([3], dtype=np.int32),
        np.array([1], dtype=np.int32),
        np.array([KV_TRANSFER_DIR_H2D], dtype=np.int32),
        1,
    )
    assert torch.equal(buf[3], expected_b1)
    assert tier.recurrent_store is not None
    assert tier.recurrent_store.enable_preemption_trigger is True
    tier.close()


def test_host_dram_kv_tier_fail_stops_on_copy_engine_error_and_opt_in_try_transfer() -> None:
    buf = torch.zeros((4, 32), dtype=torch.uint8)
    tier = HostDramKvTier(
        [buf],
        total_hbm_blocks=4,
        num_dram_blocks=2,
        device=torch.device("cpu"),
    )
    assert tier.contain_transfer_errors is False

    calls = 0

    def _boom(*_args, **_kwargs) -> None:
        nonlocal calls
        calls += 1
        raise RuntimeError("simulated copy engine hardware fault")

    tier._dispatch_validated_copies = _boom
    with pytest.raises(DramKvTransferError, match="simulated copy engine hardware fault"):
        tier.execute_transfers(
            np.array([0], dtype=np.int32),
            np.array([1], dtype=np.int32),
            np.array([KV_TRANSFER_DIR_H2D], dtype=np.int32),
            1,
        )
    assert tier.degraded is True
    assert 1 in tier.quarantined_slots
    assert calls == 1
    status = tier.health_status()
    assert status.fatal_errors == 1
    assert status.degraded is True

    # Follow-up execute_transfers() MUST ALSO raise (never silently return None).
    with pytest.raises(DramKvTransferError, match="degraded"):
        tier.execute_transfers(
            np.array([0], dtype=np.int32),
            np.array([0], dtype=np.int32),
            np.array([KV_TRANSFER_DIR_H2D], dtype=np.int32),
            1,
        )
    assert calls == 1
    assert tier.health_status().skipped_ops_while_degraded == 1

    # Explicit opt-in try_transfer() returns TransferBatchOutcome cleanly.
    outcome = tier.try_transfer(
        np.array([0], dtype=np.int32),
        np.array([0], dtype=np.int32),
        np.array([KV_TRANSFER_DIR_D2H], dtype=np.int32),
        1,
    )
    assert isinstance(outcome, TransferBatchOutcome)
    assert outcome.succeeded is False
    assert outcome.degraded is True
    assert outcome.skipped is True
    assert calls == 1
    tier.close()


def test_execute_transfers_with_receipts_page_and_slot_state() -> None:
    from xengine_worker.kv_dram_tier import (
        KV_TRANSFER_DIR_D2H,
        KV_TRANSFER_DIR_H2D,
        KV_TRANSFER_DIR_SLOT_D2H,
        KV_TRANSFER_DIR_SLOT_H2D,
        KV_TRANSFER_STATUS_CHECKSUM_MISMATCH,
        KV_TRANSFER_STATUS_OK,
    )
    from xengine_worker.sampler import SlotPenaltyState
    from xengine_worker.slot_state import HostSlotSnapshotPool, SlotStateLayout

    layer = torch.arange(4 * 8, dtype=torch.int32).reshape(4, 8)
    tier = HostDramKvTier(
        [layer], total_hbm_blocks=4, num_dram_blocks=4, device=torch.device("cpu")
    )
    state = SlotPenaltyState(max_seqs=4, device=torch.device("cpu"), max_history=3)
    state.reset_and_apply_penalties(
        torch.zeros((1, 8), dtype=torch.float32),
        slots=torch.tensor([0], dtype=torch.int64),
        reset_mask=torch.tensor([1], dtype=torch.int64),
        presence_penalties=torch.tensor([1], dtype=torch.int64),
        frequency_penalties=torch.tensor([1], dtype=torch.int64),
        admission_ids=torch.tensor([12], dtype=torch.int64),
    )
    state.record_sampled(
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([5], dtype=torch.int64),
    )
    pool = HostSlotSnapshotPool(SlotStateLayout({"penalty": state}), num_snapshot_slots=2)

    # Mixed page D2H + slot-state D2H produces two OK receipts convertible to SeqResult.
    receipts = tier.execute_transfers_with_receipts(
        np.array([1, 0], dtype=np.int32),
        np.array([2, 0], dtype=np.int32),
        np.array([KV_TRANSFER_DIR_D2H, KV_TRANSFER_DIR_SLOT_D2H], dtype=np.int32),
        2,
        slot_snapshot_pool=pool,
        admission_ids=np.array([0, 12], dtype=np.int64),
    )
    assert [r.status for r in receipts] == [KV_TRANSFER_STATUS_OK, KV_TRANSFER_STATUS_OK]
    seq_res = receipts[1].to_seq_result()
    assert seq_res.req_slot == 1
    assert seq_res.accepted_tokens == [KV_TRANSFER_STATUS_OK, KV_TRANSFER_DIR_SLOT_D2H, 0]

    # Zero page 3 and slot 2, restore both, verify exact match.
    layer[3].zero_()
    restore_receipts = tier.execute_transfers_with_receipts(
        np.array([3, 2], dtype=np.int32),
        np.array([2, 0], dtype=np.int32),
        np.array([KV_TRANSFER_DIR_H2D, KV_TRANSFER_DIR_SLOT_H2D], dtype=np.int32),
        2,
        slot_snapshot_pool=pool,
        admission_ids=np.array([0, 12], dtype=np.int64),
    )
    assert [r.status for r in restore_receipts] == [KV_TRANSFER_STATUS_OK, KV_TRANSFER_STATUS_OK]
    assert torch.equal(layer[3], layer[1])
    assert int(state.slot_counts[2].item()) == 1

    # Checksum-corrupted slot restore returns KV_TRANSFER_STATUS_CHECKSUM_MISMATCH.
    assert pool.snapshot_slot(2, 1, 12) == KV_TRANSFER_STATUS_OK
    pool._arena[1, -1] ^= 0x01
    bad = tier.execute_transfers_with_receipts(
        np.array([3], dtype=np.int32),
        np.array([1], dtype=np.int32),
        np.array([KV_TRANSFER_DIR_SLOT_H2D], dtype=np.int32),
        1,
        slot_snapshot_pool=pool,
        admission_ids=np.array([12], dtype=np.int64),
    )
    assert [r.status for r in bad] == [KV_TRANSFER_STATUS_CHECKSUM_MISMATCH]

    # Without a slot_snapshot_pool, SLOT_D2H/SLOT_H2D must explicitly return NOT_SUPPORTED.
    from xengine_worker.kv_dram_tier import KV_TRANSFER_STATUS_NOT_SUPPORTED

    unsupported = tier.execute_transfers_with_receipts(
        np.array([0], dtype=np.int32),
        np.array([0], dtype=np.int32),
        np.array([KV_TRANSFER_DIR_SLOT_D2H], dtype=np.int32),
        1,
        slot_snapshot_pool=None,
        admission_ids=np.array([12], dtype=np.int64),
    )
    assert [r.status for r in unsupported] == [KV_TRANSFER_STATUS_NOT_SUPPORTED]
    tier.close()


def test_real_step_plan_view_to_runner_execute_kv_transfer_and_multirank_aggregation() -> None:
    from types import SimpleNamespace

    from xengine_worker.kv_dram_tier import (
        KV_TRANSFER_DIR_D2H,
        KV_TRANSFER_DIR_SLOT_D2H,
        KV_TRANSFER_STATUS_IO_ERROR,
        KV_TRANSFER_STATUS_OK,
        KV_TRANSFER_STATUS_SLOT_MISMATCH,
        KvTransferOpReceipt,
        aggregate_kv_transfer_receipts,
    )
    from xengine_worker.models.deepseek_v41_ascend import DeepSeekV41AscendStepRunner
    from xengine_worker.models.deepseek_v41_sm120 import DeepSeekV41Sm120StepRunner
    from xengine_worker.sampler import SlotPenaltyState
    from xengine_worker.shm_bridge import (
        ShmGeometry,
        StepHeader,
        StepPlanLayout,
        StepPlanView,
    )
    from xengine_worker.slot_state import HostSlotSnapshotPool, SlotStateLayout

    geom = ShmGeometry(
        world_size=2,
        max_seqs=4,
        max_step_tokens=8,
        max_decoder_rows=8,
        max_pages_per_seq=4,
        page_block_tokens=16,
        spec_verify_width=1,
    )
    layout = StepPlanLayout.compute(geom)
    backing = bytearray(layout.total_slot_bytes)

    class _MemBridge:
        superblock = SimpleNamespace(
            geometry=geom,
            plan_slot_offsets=[0, layout.total_slot_bytes],
        )
        _mapping = backing

        def array(self, *, offset: int, count: int, dtype: np.dtype) -> np.ndarray:
            return np.frombuffer(self._mapping, dtype=dtype, count=count, offset=offset)

    plan = StepPlanView(bridge=_MemBridge(), base=0, layout=layout)
    # Populate a real StepPlanView slot: op0 = page D2H (hbm 1 -> dram 2), op1 = slot D2H (slot 0 -> dram 0, adm 17).
    plan.token_ids(2)[:] = np.array([1, 0], dtype=np.int32)
    plan.positions(2)[:] = np.array([2, 0], dtype=np.int32)
    plan.req_slot_ids(2)[:] = np.array([KV_TRANSFER_DIR_D2H, KV_TRANSFER_DIR_SLOT_D2H], dtype=np.int32)
    plan.admission_ids()[:2] = np.array([0, 17], dtype=np.int64)
    header = StepHeader(
        step_id=1,
        opcode=4,
        num_seqs=2,
        num_encoder_tokens=2,
        encoder_graph_bucket=0,
        num_decoder_rows=2,
        decoder_graph_bucket=0,
        num_sample_rows=1,
        is_dspark_verify=0,
        flags=0,
    )

    # Confirm real StepPlanView.admission_ids() takes no positional count argument.
    admission_fn: object = plan.admission_ids
    assert callable(admission_fn)
    with pytest.raises(TypeError):
        admission_fn(2)

    class _StubEvent:
        def record(self) -> None:
            return None

        def synchronize(self) -> None:
            return None

        def elapsed_time(self, _other: object) -> float:
            return 0.05

    layer = torch.arange(4 * 8, dtype=torch.int32).reshape(4, 8)
    tier = HostDramKvTier(
        [layer], total_hbm_blocks=4, num_dram_blocks=4, device=torch.device("cpu")
    )
    state = SlotPenaltyState(max_seqs=4, device=torch.device("cpu"), max_history=3)
    state.reset_and_apply_penalties(
        torch.zeros((1, 8), dtype=torch.float32),
        slots=torch.tensor([0], dtype=torch.int64),
        reset_mask=torch.tensor([1], dtype=torch.int64),
        presence_penalties=torch.tensor([1], dtype=torch.int64),
        frequency_penalties=torch.tensor([1], dtype=torch.int64),
        admission_ids=torch.tensor([17], dtype=torch.int64),
    )
    pool = HostSlotSnapshotPool(SlotStateLayout({"penalty": state}), num_snapshot_slots=2)

    # 1) SM120 runner with real StepPlanView -> executes cleanly and aggregates rank 1 failure.
    sm120_runner = DeepSeekV41Sm120StepRunner.__new__(DeepSeekV41Sm120StepRunner)
    sm120_runner.dram_kv_tier = tier
    sm120_runner.slot_snapshot_pool = pool
    sm120_runner.shared_l2_client = None
    sm120_runner.runtime_config = SimpleNamespace(dram_skip_swa=False)
    sm120_runner.start_events = [_StubEvent()]
    sm120_runner.end_events = [_StubEvent()]
    sm120_runner.is_result_rank = True
    sm120_runner.world_size = 1
    exec_us, ok_out = sm120_runner.execute_kv_transfer(plan, header)
    assert exec_us >= 1
    assert [r.accepted_tokens for r in ok_out] == [
        [KV_TRANSFER_STATUS_OK, KV_TRANSFER_DIR_D2H, 2],
        [KV_TRANSFER_STATUS_OK, KV_TRANSFER_DIR_SLOT_D2H, 0],
    ]

    # Multi-rank negative test: rank 0 OK, rank 1 fails op 1 with SLOT_MISMATCH -> rank 0 MUST report failure.
    sm120_runner.world_size = 2
    sm120_runner._kv_transfer_receipt_reducer = lambda rank0_statuses: [
        max(rank0_statuses[0], KV_TRANSFER_STATUS_OK),
        max(rank0_statuses[1], KV_TRANSFER_STATUS_SLOT_MISMATCH),
    ]
    _, rank1_fail_out = sm120_runner.execute_kv_transfer(plan, header)
    assert [r.accepted_tokens for r in rank1_fail_out] == [
        [KV_TRANSFER_STATUS_OK, KV_TRANSFER_DIR_D2H, 2],
        [KV_TRANSFER_STATUS_SLOT_MISMATCH, KV_TRANSFER_DIR_SLOT_D2H, 0],
    ]

    # 2) Ascend runner with real StepPlanView -> executes cleanly and aggregates rank 1 failure.
    ascend_runner = DeepSeekV41AscendStepRunner.__new__(DeepSeekV41AscendStepRunner)
    ascend_runner.dram_kv_tier = tier
    ascend_runner.slot_snapshot_pool = pool
    ascend_runner.num_kv_pages = 3
    ascend_runner.dp_size = 1
    ascend_runner._dp_page_valid_mask = None
    ascend_runner.start_events = [_StubEvent()]
    ascend_runner.end_events = [_StubEvent()]
    ascend_runner._record_obs = lambda _name, _us: None
    ascend_runner.is_result_rank = True
    ascend_runner.world_size = 2
    ascend_runner._kv_transfer_receipt_reducer = lambda rank0_statuses: [
        max(rank0_statuses[0], KV_TRANSFER_STATUS_IO_ERROR),
        max(rank0_statuses[1], KV_TRANSFER_STATUS_OK),
    ]
    _, asc_fail_out = ascend_runner.execute_kv_transfer(plan, header)
    assert [r.accepted_tokens for r in asc_fail_out] == [
        [KV_TRANSFER_STATUS_IO_ERROR, KV_TRANSFER_DIR_D2H, 2],
        [KV_TRANSFER_STATUS_OK, KV_TRANSFER_DIR_SLOT_D2H, 0],
    ]

    # 3) Multi-rank fail-closed when world_size > 1 without initialized distributed backend.
    unreduced = [
        KvTransferOpReceipt(0, KV_TRANSFER_STATUS_OK, KV_TRANSFER_DIR_D2H, 2),
    ]
    fail_closed = aggregate_kv_transfer_receipts(unreduced, world_size=2)
    assert fail_closed[0].status == KV_TRANSFER_STATUS_IO_ERROR

    # 4) Exact snapshot path MUST return NOT_SUPPORTED under incomplete SWA or lossy int8,
    #    while ordinary APC (`num_sample_rows=0`, page-only) remains unaffected.
    from xengine_worker.kv_dram_tier import KV_TRANSFER_STATUS_NOT_SUPPORTED

    sm120_runner.world_size = 1
    sm120_runner._kv_transfer_receipt_reducer = None

    # 4a) SM120 dram_skip_swa=True -> exact snapshot rejected with NOT_SUPPORTED.
    sm120_runner.runtime_config = SimpleNamespace(dram_skip_swa=True)
    sm120_runner._swa_pool = None
    _, skip_swa_out = sm120_runner.execute_kv_transfer(plan, header)
    assert [r.accepted_tokens for r in skip_swa_out] == [
        [KV_TRANSFER_STATUS_NOT_SUPPORTED, KV_TRANSFER_DIR_D2H, 2],
        [KV_TRANSFER_STATUS_NOT_SUPPORTED, KV_TRANSFER_DIR_SLOT_D2H, 0],
    ]

    # Ordinary APC path (`num_sample_rows=0`, D2H-only) still succeeds under dram_skip_swa=True.
    apc_header = StepHeader(
        step_id=2,
        opcode=4,
        num_seqs=1,
        num_encoder_tokens=1,
        encoder_graph_bucket=0,
        num_decoder_rows=1,
        decoder_graph_bucket=0,
        num_sample_rows=0,
        is_dspark_verify=0,
        flags=0,
    )
    apc_us = sm120_runner.execute_kv_transfer(plan, apc_header)
    assert isinstance(apc_us, int) and apc_us >= 1

    # 4b) SM120 decoupled _swa_pool -> exact snapshot rejected with NOT_SUPPORTED.
    sm120_runner.runtime_config = SimpleNamespace(dram_skip_swa=False)
    sm120_runner._swa_pool = object()
    _, swa_pool_out = sm120_runner.execute_kv_transfer(plan, header)
    assert [r.accepted_tokens[0] for r in swa_pool_out] == [
        KV_TRANSFER_STATUS_NOT_SUPPORTED,
        KV_TRANSFER_STATUS_NOT_SUPPORTED,
    ]
    sm120_runner._swa_pool = None

    # 4c) Lossy int8 codec -> exact snapshot rejected on both SM120 and Ascend.
    int8_layer = torch.zeros((4, 64), dtype=torch.bfloat16)
    int8_tier = HostDramKvTier(
        [int8_layer],
        total_hbm_blocks=4,
        num_dram_blocks=4,
        device=torch.device("cpu"),
        codec="int8",
    )
    sm120_runner.dram_kv_tier = int8_tier
    _, int8_sm120_out = sm120_runner.execute_kv_transfer(plan, header)
    assert [r.accepted_tokens[0] for r in int8_sm120_out] == [
        KV_TRANSFER_STATUS_NOT_SUPPORTED,
        KV_TRANSFER_STATUS_NOT_SUPPORTED,
    ]

    ascend_runner.world_size = 1
    ascend_runner._kv_transfer_receipt_reducer = None
    ascend_runner.dram_kv_tier = int8_tier
    ascend_runner.swa_pool = None
    _, int8_asc_out = ascend_runner.execute_kv_transfer(plan, header)
    assert [r.accepted_tokens[0] for r in int8_asc_out] == [
        KV_TRANSFER_STATUS_NOT_SUPPORTED,
        KV_TRANSFER_STATUS_NOT_SUPPORTED,
    ]

    # 4d) Ascend decoupled swa_pool -> exact snapshot rejected with NOT_SUPPORTED.
    ascend_runner.dram_kv_tier = tier
    ascend_runner.swa_pool = object()
    _, swa_asc_out = ascend_runner.execute_kv_transfer(plan, header)
    assert [r.accepted_tokens[0] for r in swa_asc_out] == [
        KV_TRANSFER_STATUS_NOT_SUPPORTED,
        KV_TRANSFER_STATUS_NOT_SUPPORTED,
    ]

    int8_tier.close()
    tier.close()
