# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

import json
from math import prod
from types import SimpleNamespace

import pytest

from xengine_worker.kv_storage import StorageTally, kv_storage_bytes
from xengine_worker.warmup_regime import (
    KernelWarmupRegistry,
    WarmupCoverageManifest,
    run_and_export_warmup_manifest,
)


class MetadataTensor:
    def __init__(self, *shape, width=2, storage=None, device="cuda:0"):
        self.shape = shape
        self.width = width
        self.storage = storage or self
        self.device = device

    def untyped_storage(self):
        return self.storage

    def data_ptr(self):
        return id(self)

    def nbytes(self):
        return self.numel() * self.width

    def numel(self):
        return prod(self.shape)

    def element_size(self):
        return self.width

    def is_contiguous(self):
        return True


class DeepSeekV41Sm120StepRunner(SimpleNamespace):
    pass


class Qwen4StepRunner(SimpleNamespace):
    pass


@pytest.fixture(params=["metadata", "cuda"])
def tensor(request):
    if request.param == "metadata":
        return MetadataTensor
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")

    def allocate(*shape, width=2, storage=None):
        if storage is not None:
            return storage[1 : 1 + prod(shape)].view(shape)
        dtype = {1: torch.uint8, 2: torch.bfloat16, 4: torch.float32, 8: torch.int64}[width]
        return torch.empty(shape, dtype=dtype, device="cuda")

    return allocate


def test_tally_deduplicates_offset_views_and_reports_ambiguous_storage(tensor):
    base = tensor(10)
    view = tensor(3, storage=base)
    tally = StorageTally()
    tally.add(view, "index")
    tally.add(base, "index")
    assert tally.totals() == {"index": 20}
    tally.add(base, "speculative")
    assert tally.totals() == {"shared": 20}
    other = StorageTally()
    other.split(view, 0, {"gdn": 2, "speculative": 1})
    assert other.totals() == {"unclassified": 20}


@pytest.mark.parametrize("draft", [True, False])
def test_deepseek_arena_in_rank_manifest(tmp_path, draft, tensor):
    runner = DeepSeekV41Sm120StepRunner(
        num_layers=2,
        swa_arena_base=[0, 4, 8] if draft else [0, 4],
        mla_arena_base=[12 if draft else 8],
        dspark_scratch_arena_base=[15] if draft else [],
        kv_arena=tensor(17 if draft else 11, 4),
        indexer_k_cache=[tensor(3, 4, width=1)],
        indexer_k_scale=[tensor(3, width=4)],
        comp_even_state=tensor(5, width=4),
    )
    manifest = run_and_export_warmup_manifest(
        runner=runner,
        backend="sm120",
        model_family="deepseek_v41",
        rank=2,
        registry=KernelWarmupRegistry(),
        manifest_path=tmp_path / "warmup",
    )
    raw = json.loads((tmp_path / "warmup.rank2.json").read_text())
    assert raw["kv_storage_bytes"] == {
        "sliding_window": 64,
        "mla": 24,
        "speculative": 48 if draft else 0,
        "index": 24,
        "compressor": 20,
    }
    assert WarmupCoverageManifest.from_dict(raw).kv_storage_bytes == manifest.kv_storage_bytes
    assert kv_storage_bytes(runner, "ascend") is None
    del raw["kv_storage_bytes"]
    assert "kv_storage_bytes" not in WarmupCoverageManifest.from_dict(raw).to_dict()
    raw["kv_storage_bytes"] = {"mla": -1}
    with pytest.raises(ValueError, match="kv_storage_bytes"):
        WarmupCoverageManifest.from_dict(raw)


def test_qwen_cached_slot_axes_and_optional_drafter(tensor):
    runner = Qwen4StepRunner(
        k_caches=tensor(8),
        v_caches=tensor(8),
        idx_k_comp_caches=tensor(4),
        conv_states=tensor(2),
        ssm_states=tensor(2, width=4),
        ple_tok_hist=tensor(1, width=8),
        ple_conv_state=tensor(2),
        idx_k_tails=tensor(3),
        num_recurrent_checkpoints=1,
        cached_conv_states=tensor(2, 1, 3, 2),
        cached_ssm_states=tensor(1, 1, 3, 2, width=4),
        cached_ple_tok_hist=tensor(3, 1, width=8),
        cached_ple_conv_state=tensor(3, 2),
        cached_idx_k_tails=tensor(2, 3, 1),
        mtp_drafter=None,
    )
    assert kv_storage_bytes(runner, "sm120") == {
        "full_history": 32,
        "index": 14,
        "gdn": 12,
        "ple": 12,
        "checkpoint_gdn": 16,
        "checkpoint_ple": 12,
        "checkpoint_index": 4,
        "speculative": 64,
    }
    runner.mtp_drafter = SimpleNamespace(
        k_cache=tensor(2),
        v_cache=tensor(2),
        idx_k_comp_cache=tensor(1),
        idx_k_tail=tensor(1),
        saved_idx_k_tail_buf=tensor(2),
        batch_saved_idx_k_tail_buf=tensor(3),
    )
    assert kv_storage_bytes(runner, "sm120")["speculative"] == 86
    runner.cached_ple_tok_hist = runner.cached_ple_conv_state = None
    assert "checkpoint_ple" not in kv_storage_bytes(runner, "sm120")


def test_sm120_deepseek_live_kv_allocator():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires SM120")
    pytest.importorskip("evokernels")
    from xengine_worker.env_config import WorkerRuntimeConfig
    from xengine_worker.models.deepseek_v41_sm120 import DeepSeekV41Sm120StepRunner as Runner

    runner = Runner.__new__(Runner)
    runner.device = torch.device("cuda")
    runner.runtime_config = WorkerRuntimeConfig()
    runner.num_kv_pages = 8
    runner.num_layers = 2
    runner.mtp_layers = [object()]
    runner.kv_source_layers = [0]
    runner.compress_ratios = [2]
    runner.head_dim = 512
    runner.index_head_dim = 128
    runner._dspark_scratch_stride = 32
    runner._allocate_kv(env_swa=4)
    runner.comp_even_state = torch.empty((1, 2, 8, 2, 512), device=runner.device)
    sizes = kv_storage_bytes(runner, "sm120")
    assert sizes["sliding_window"] == 2 * 6 * 128 * 512 * 2
    assert sizes["mla"] == 10 * 64 * 512 * 2
    assert sizes["speculative"] == (6 * 128 + 32) * 512 * 2
    assert sizes["index"] == 10 * 64 * (128 + 4)
    assert sum(sizes.values()) == sum(
        t.untyped_storage().nbytes()
        for t in (
            runner.kv_arena,
            runner.comp_even_state,
            *runner.indexer_k_cache,
            *runner.indexer_k_scale,
        )
    )
