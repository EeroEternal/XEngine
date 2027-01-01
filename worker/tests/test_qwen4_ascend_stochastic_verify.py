"""Tests for Ascend Qwen4 MTP stochastic speculative verification (`T > 0`, issue #178)."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

_MODELS_DIR = Path(__file__).resolve().parents[1] / "xengine_worker" / "models"


def test_qwen4_ascend_wires_stochastic_verify_and_guards_fused_mtp() -> None:
    """AST/wiring guard: Ascend Qwen4 must route T>0 verify away from fused MTP and into verify sampler."""
    src = (_MODELS_DIR / "qwen4_ascend.py").read_text(encoding="utf-8")
    tree = ast.parse(src)

    imported = False
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.ImportFrom)
            and node.module == "xengine_worker.models._deepseek_v41_common"
        ):
            if any(a.name == "stage_and_sample_stochastic_verify_logits" for a in node.names):
                imported = True
    assert imported, "qwen4_ascend.py must import stage_and_sample_stochastic_verify_logits"

    assert "def _apply_stochastic_verify_sampling(" in src
    # Verify graph must allow pure stochastic verify (excluding penalty/logit_mask)
    assert "and not (is_penalty or is_logit_mask)" in src
    # Fused verify+rollback+MTP graph must remain greedy-only (`not need_stochastic_path`)
    assert "use_verify_graph\n                and not use_dev_tok\n                and not need_stochastic_path" in src
    # Both non-fused verify graph and eager verify paths must invoke _apply_stochastic_verify_sampling
    assert src.count("self._apply_stochastic_verify_sampling(") >= 2


def test_qwen4_ascend_apply_stochastic_verify_sampling_expands_per_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Qwen4AscendStepRunner._apply_stochastic_verify_sampling forwards buffers and expands per row."""
    torch = pytest.importorskip("torch")
    import xengine_worker.sampler as sampler_mod
    from xengine_worker.models.qwen4_ascend import Qwen4AscendStepRunner

    runner = object.__new__(Qwen4AscendStepRunner)
    sc = 32
    runner.cfg = SimpleNamespace(vocab_size=16)
    runner.world_size = 1
    runner.hccl_group = None
    runner._samp_temp_cpu = torch.zeros(sc, dtype=torch.float32)
    runner._samp_top_p_cpu = torch.ones(sc, dtype=torch.float32)
    runner._samp_top_k_cpu = torch.zeros(sc, dtype=torch.int32)
    runner._samp_seed_cpu = torch.zeros(sc, dtype=torch.int64)
    runner._samp_temp_np = runner._samp_temp_cpu.numpy()
    runner._samp_top_p_np = runner._samp_top_p_cpu.numpy()
    runner._samp_top_k_np = runner._samp_top_k_cpu.numpy()
    runner._samp_seed_np = runner._samp_seed_cpu.numpy()
    runner._samp_temp_npu = torch.zeros(sc, dtype=torch.float32)
    runner._samp_top_p_npu = torch.ones(sc, dtype=torch.float32)
    runner._samp_top_k_npu = torch.zeros(sc, dtype=torch.int32)
    runner._samp_seed_npu = torch.zeros(sc, dtype=torch.int64)
    runner.out_tokens_npu = torch.zeros((sc, 2), dtype=torch.int32)
    runner.out_logprobs_npu = torch.zeros((sc, 2), dtype=torch.int32)

    seen: dict[str, object] = {}

    def _fake_sample_tp8_logits(logits, **kwargs):
        seen["rows"] = int(logits.shape[0])
        seen["temps"] = kwargs["temperatures"].clone()
        seen["top_p"] = kwargs["top_p"].clone()
        seen["top_k"] = kwargs["top_k"].clone()
        seen["seeds"] = kwargs["rng_seeds"].clone()
        n = int(logits.shape[0])
        return (
            torch.arange(100, 100 + n, dtype=torch.int32),
            torch.full((n,), -0.2, dtype=torch.float32),
            torch.arange(200, 200 + n, dtype=torch.int32),
            torch.full((n,), -1.2, dtype=torch.float32),
        )

    monkeypatch.setattr(sampler_mod, "sample_tp8_logits", _fake_sample_tp8_logits)

    plan = SimpleNamespace(
        temperatures=lambda n: np.array([0.7, 0.0], dtype=np.float32)[:n],
        top_p=lambda n: np.array([0.95, 1.0], dtype=np.float32)[:n],
        top_k=lambda n: np.array([20, 0], dtype=np.int32)[:n],
        rng_seeds=lambda n: np.array([777, 888], dtype=np.int64)[:n],
    )
    # Ragged verify batch: seq 0 has 4 rows (T=0.7, top_k=20), seq 1 has 2 rows (greedy T=0.0)
    q_start = np.array([0, 4, 6], dtype=np.int32)
    logits = torch.zeros((6, 16), dtype=torch.bfloat16)

    runner._apply_stochastic_verify_sampling(plan, logits, 2, q_start, 6)

    assert seen["rows"] == 6
    assert seen["temps"].tolist() == pytest.approx([0.7, 0.7, 0.7, 0.7, 0.0, 0.0])
    assert seen["top_p"].tolist() == pytest.approx([0.95, 0.95, 0.95, 0.95, 1.0, 1.0])
    assert seen["top_k"].tolist() == [20, 20, 20, 20, 0, 0]
    seeds = seen["seeds"].tolist()
    assert seeds[0] == 777 and seeds[4] == 888
    assert len(set(seeds[:4])) == 4 and len(set(seeds[4:6])) == 2
    assert runner.out_tokens_npu[:6, 0].tolist() == [100, 101, 102, 103, 104, 105]
    assert runner.out_tokens_npu[:6, 1].tolist() == [200, 201, 202, 203, 204, 205]


def test_qwen4_ascend_verify_graph_stochastic_skips_fused_mtp_and_samples_all_ranks(
    guard_replay_buffers,
) -> None:
    """Verify non-fused verify graph invokes stochastic verify sampling even on non-result TP ranks."""
    torch = pytest.importorskip("torch")
    from xengine_worker.models.qwen4_ascend import Qwen4AscendStepRunner
    from xengine_worker.shm_bridge import STEP_FLAG_SAMPLING

    runner = object.__new__(Qwen4AscendStepRunner)
    sc = 32
    runner.device = torch.device("cpu")
    runner.rank = 1
    runner.is_result_rank = False
    runner.world_size = 8
    runner.max_seqs = 8
    runner.max_pages_per_seq = 16
    runner.page_block_tokens = 128
    runner.max_model_len = 2048
    runner.sample_capacity = sc
    runner.num_spec_tokens = 3
    runner.high_batch_spec_tokens = 0
    runner.spec_high_batch_threshold = 0
    runner.enable_npugraph = True
    runner.use_fia_decode_graph = False
    runner.use_fia_contig_kv = False
    runner.disable_sparse_indexer = True
    runner.longctx_tiers = ()
    runner.num_recurrent_checkpoints = 0
    runner.cfg = SimpleNamespace(vocab_size=16, indexer_budget=512, indexer_compress_ratio=2)
    runner._step_parity = 0
    runner._use_event_timing = False
    runner._pipeline_sync = SimpleNamespace(
        begin_launch=lambda: False,
        complete_launch=MagicMock(),
    )
    runner.start_events = [SimpleNamespace(record=MagicMock()) for _ in range(2)]
    runner.end_events = [SimpleNamespace(record=MagicMock()) for _ in range(2)]
    runner.exec_auditor = SimpleNamespace(enabled=False)
    runner.ops = SimpleNamespace(
        has_packed_step_io=False,
        has_stage_verify_rollback_mtp=True,
        _aiv_cores=40,
    )
    runner._fia_decode_max_kv = 2048
    runner._fia_contig_kv_cap = 2048
    runner._has_mrope_deltas = set()
    runner._slot_mrope_deltas_np = np.zeros(16, dtype=np.int32)
    runner.prefill_graphs = {}
    runner.longctx_prefill_graphs = {}
    runner.longctx_verify_graphs = {}
    runner.longctx_verify_graphs_high_batch = {}
    runner.verify_graphs_short_kv = {}
    runner.verify_graphs_short_kv_high_batch = {}
    runner.verify_graphs_high_batch = {}
    runner.verify_fia_tasks = {}
    runner.verify_fia_tasks_high_batch = {}
    runner.longctx_verify_fia_tasks = {}
    runner.longctx_verify_fia_tasks_high_batch = {}
    runner.verify_fia_ws = None

    vg = MagicMock()
    fused_g = MagicMock()
    runner.verify_graphs = {1: vg, 2: vg}
    runner.mtp_drafter = SimpleNamespace(
        num_draft_tokens=3,
        max_batch_size=8,
        _bypassed_slots=set(),
        _pending_chunk_tail=set(),
        mtp_full_graphs={1: fused_g, 2: fused_g},
        mtp_full_graphs_high_batch={},
        longctx_mtp_full_graphs={},
        longctx_mtp_full_graphs_high_batch={},
    )

    runner.token_ids_cpu = torch.zeros(sc, dtype=torch.int32)
    runner.token_ids_npu = torch.zeros(sc, dtype=torch.int32)
    runner.positions_cpu = torch.zeros(sc, dtype=torch.int32)
    runner.positions_npu = torch.zeros(sc, dtype=torch.int32)
    runner.req_slots_cpu = torch.zeros(sc, dtype=torch.int32)
    runner.req_slots_npu = torch.zeros(sc, dtype=torch.int32)
    runner.row_seq_ids_cpu = torch.zeros(sc, dtype=torch.int32)
    runner.row_seq_ids_npu = torch.zeros(sc, dtype=torch.int32)
    runner.tok_to_seq_cpu = torch.zeros(sc, dtype=torch.int32)
    runner.tok_to_seq_npu = torch.zeros(sc, dtype=torch.int32)
    runner.qsl_cpu = torch.zeros(sc, dtype=torch.int32)
    runner.qsl_npu = torch.zeros(sc, dtype=torch.int32)
    runner.seq_lens_cpu = torch.zeros(sc, dtype=torch.int32)
    runner.seq_lens_npu = torch.zeros(sc, dtype=torch.int32)
    runner.block_table_cpu = torch.zeros((16, 16), dtype=torch.int32)
    runner.block_table_npu = torch.zeros((16, 16), dtype=torch.int32)
    runner.slot_mapping_cpu = torch.zeros(sc, dtype=torch.int64)
    runner.slot_mapping_npu = torch.zeros(sc, dtype=torch.int64)
    runner.local_logits_buf = torch.zeros((sc, 16), dtype=torch.bfloat16)
    runner.out_tokens_npu = torch.zeros((sc, 2), dtype=torch.int32)
    runner.out_logprobs_npu = torch.zeros((sc, 2), dtype=torch.int32)
    runner.out_tokens_cpu = torch.zeros((2, sc, 2), dtype=torch.int32)
    runner.out_logprobs_cpu = torch.zeros((2, sc, 2), dtype=torch.int32)
    runner.dummy_slot = 7
    runner.dummy_kv_page = 15

    verify_calls: list[tuple[int, int, tuple[int, ...]]] = []

    def _fake_verify_samp(plan, logits, num_seqs, q_start_np, total_tokens):
        verify_calls.append((num_seqs, total_tokens, tuple(logits.shape)))

    runner._apply_stochastic_verify_sampling = _fake_verify_samp

    q_start = np.array([0, 4], dtype=np.int32)
    plan = SimpleNamespace(
        token_ids=lambda n: np.arange(10, 10 + n, dtype=np.int32),
        positions=lambda n: np.arange(5, 5 + n, dtype=np.int32),
        req_slot_ids=lambda n: np.zeros(n, dtype=np.int32),
        query_start_loc=lambda n: q_start[:n],
        seq_lens=lambda n: np.array([9], dtype=np.int32)[:n],
        sample_row_indices=lambda n: np.arange(n, dtype=np.int32),
        global_kv_page_table=lambda n: np.zeros((n, 16), dtype=np.int32),
        compressor_slot_ids=lambda n: np.full(n, -1, dtype=np.int32),
        replay_mask=lambda n: np.full(n, 0xFF, dtype=np.uint8),
    )
    hdr = SimpleNamespace(
        step_id=1,
        num_seqs=1,
        num_encoder_tokens=4,
        num_decoder_rows=4,
        num_sample_rows=4,
        decoder_graph_bucket=0,
        is_dspark_verify=1,
        flags=STEP_FLAG_SAMPLING,
    )
    guard_replay_buffers(
        vg, runner, "token_ids_npu", "positions_npu", "local_logits_buf", "out_tokens_npu"
    )
    runner.launch(plan, hdr)

    assert vg.replay.call_count == 1
    assert fused_g.replay.call_count == 0
    assert verify_calls == [(1, 4, (4, 16))]


def test_graph_guard_detects_reallocation_and_layout_drift(guard_replay_buffers) -> None:
    torch = pytest.importorskip("torch")
    original = torch.zeros((2, 2))
    graph = MagicMock()
    runner = SimpleNamespace(buf=original)
    guard_replay_buffers(graph, runner, "buf")
    original.fill_(1)
    graph.replay()
    for changed in (original.clone(), original.T):
        runner.buf = changed
        with pytest.raises(AssertionError, match="XEngine-Graph-01.*buf"):
            graph.replay()
    guard_replay_buffers(graph, runner, "buf")
    graph.replay()


def test_qwen4_ascend_packed_h2d_prefill_graph_launch_no_unbound_local() -> None:
    """Regression: `use_prefill_graph=True` with `use_packed_h2d=True` must not hit UnboundLocalError on sm_c/tts_c."""
    torch = pytest.importorskip("torch")
    from xengine_worker.models.qwen4_ascend import Qwen4AscendStepRunner

    runner = object.__new__(Qwen4AscendStepRunner)
    sc = 64
    runner.device = torch.device("cpu")
    runner.rank = 0
    runner.is_result_rank = True
    runner.world_size = 1
    runner.max_seqs = 8
    runner.max_pages_per_seq = 16
    runner.page_block_tokens = 128
    runner.max_model_len = 2048
    runner.sample_capacity = sc
    runner.num_spec_tokens = 0
    runner.high_batch_spec_tokens = 0
    runner.spec_high_batch_threshold = 0
    runner.enable_npugraph = True
    runner.use_fia_decode_graph = False
    runner.use_fia_contig_kv = False
    runner.disable_sparse_indexer = True
    runner.longctx_tiers = ()
    runner.num_recurrent_checkpoints = 0
    runner.cfg = SimpleNamespace(vocab_size=16, indexer_budget=512, indexer_compress_ratio=2)
    runner._step_parity = 0
    runner._use_event_timing = False
    runner._default_stream_ptr = 0
    runner._pipeline_sync = SimpleNamespace(
        begin_launch=lambda: False,
        complete_launch=MagicMock(),
    )
    runner.start_events = [SimpleNamespace(record=MagicMock()) for _ in range(2)]
    runner.end_events = [SimpleNamespace(record=MagicMock()) for _ in range(2)]
    runner.exec_auditor = SimpleNamespace(enabled=False)
    unpack_calls: list[dict[str, object]] = []
    runner.ops = SimpleNamespace(
        has_packed_step_io=True,
        has_stage_verify_rollback_mtp=False,
        _aiv_cores=40,
        unpack_step_inputs=lambda **kw: unpack_calls.append(kw),
    )
    runner._fia_decode_max_kv = 2048
    runner._fia_contig_kv_cap = 2048
    runner._has_mrope_deltas = set()
    runner._slot_mrope_deltas_np = np.zeros(16, dtype=np.int32)
    runner._slot_mm_fresh = set()
    runner._slot_mm_states = {}

    pg = MagicMock()
    runner.prefill_graphs = {(64, 1): pg}
    runner.prefill_fia_tasks = {}
    runner.longctx_prefill_graphs = {}
    runner.longctx_prefill_fia_tasks = {}
    runner._lcp_apc_enabled_keys = set()
    runner.verify_graphs = {}
    runner.verify_graphs_high_batch = {}
    runner.verify_graphs_short_kv = {}
    runner.verify_graphs_short_kv_high_batch = {}
    runner.longctx_verify_graphs = {}
    runner.longctx_verify_graphs_high_batch = {}
    runner.verify_fia_tasks = {}
    runner.verify_fia_tasks_high_batch = {}
    runner.longctx_verify_fia_tasks = {}
    runner.longctx_verify_fia_tasks_high_batch = {}
    runner.verify_fia_ws = None
    runner.mtp_drafter = None

    runner._h2d_pack_npu = torch.zeros(4096, dtype=torch.int32)
    runner._h2d_pack_cpu = [torch.zeros(4096, dtype=torch.int32) for _ in range(2)]
    runner._h2d_pack_np = [buf.numpy() for buf in runner._h2d_pack_cpu]
    runner.token_ids_npu = torch.zeros(sc, dtype=torch.int32)
    runner.positions_npu = torch.zeros(sc, dtype=torch.int32)
    runner.req_slots_npu = torch.zeros(sc, dtype=torch.int32)
    runner.slots_i64_cpu = torch.zeros(sc, dtype=torch.int64)
    runner.slots_i64_npu = torch.zeros(sc, dtype=torch.int64)
    runner.slot_last_tok_npu = torch.zeros(16, dtype=torch.int64)
    runner.qsl_npu = torch.zeros(sc, dtype=torch.int32)
    runner.tok_to_seq_npu = torch.zeros(sc, dtype=torch.int32)
    runner.block_table_npu = torch.zeros((16, 16), dtype=torch.int32)
    runner.slot_mapping_npu = torch.zeros(sc, dtype=torch.int64)
    runner.sample_rows_npu = torch.zeros(sc, dtype=torch.int64)
    runner.out_tokens_npu = torch.zeros((sc, 2), dtype=torch.int32)
    runner.out_logprobs_npu = torch.zeros((sc, 2), dtype=torch.int32)
    runner.out_tokens_cpu = torch.zeros((2, sc, 2), dtype=torch.int32)
    runner.out_logprobs_cpu = torch.zeros((2, sc, 2), dtype=torch.int32)
    runner.dummy_slot = 7
    runner.dummy_kv_page = 15

    q_start = np.array([0, 8], dtype=np.int32)
    plan = SimpleNamespace(
        token_ids=lambda n: np.arange(10, 10 + n, dtype=np.int32),
        positions=lambda n: np.arange(0, n, dtype=np.int32),
        req_slot_ids=lambda n: np.zeros(n, dtype=np.int32),
        query_start_loc=lambda n: q_start[:n],
        seq_lens=lambda n: np.array([8], dtype=np.int32)[:n],
        sample_row_indices=lambda n: np.array([7], dtype=np.int32)[:n],
        global_kv_page_table=lambda n: np.zeros((n, 16), dtype=np.int32),
        compressor_slot_ids=lambda n: np.full(n, -1, dtype=np.int32),
        replay_mask=lambda n: np.full(n, 0xFF, dtype=np.uint8),
    )
    hdr = SimpleNamespace(
        step_id=1,
        num_seqs=1,
        num_encoder_tokens=8,
        num_decoder_rows=8,
        num_sample_rows=1,
        decoder_graph_bucket=0,
        is_dspark_verify=0,
        flags=0,
    )

    launched = runner.launch(plan, hdr)
    assert launched is not None
    assert len(unpack_calls) == 1
    assert pg.replay.call_count == 1


def test_qwen4_ascend_non_packed_prefill_mtp_reads_back_cpu_slot_and_tts_views() -> None:
    """Regression: non-packed prefill+MTP CPU staging reads back slot_mapping_cpu & tok_to_seq_cpu views."""
    torch = pytest.importorskip("torch")
    from xengine_worker.models.qwen4_ascend import Qwen4AscendStepRunner

    runner = object.__new__(Qwen4AscendStepRunner)
    sc = 128
    runner.device = torch.device("cpu")
    runner.rank = 0
    runner.is_result_rank = True
    runner.world_size = 1
    runner.max_seqs = 8
    runner.max_pages_per_seq = 16
    runner.page_block_tokens = 128
    runner.max_model_len = 2048
    runner.sample_capacity = sc
    runner.num_spec_tokens = 2
    runner.high_batch_spec_tokens = 0
    runner.spec_high_batch_threshold = 0
    runner.enable_npugraph = True
    runner.use_fia_decode_graph = False
    runner.use_fia_contig_kv = False
    runner.disable_sparse_indexer = True
    runner.longctx_tiers = ()
    runner.num_recurrent_checkpoints = 0
    runner.cfg = SimpleNamespace(vocab_size=16, indexer_budget=512, indexer_compress_ratio=2)
    runner._step_parity = 0
    runner._use_event_timing = False
    runner._pipeline_sync = SimpleNamespace(
        begin_launch=lambda: False,
        complete_launch=MagicMock(),
    )
    runner.start_events = [SimpleNamespace(record=MagicMock()) for _ in range(2)]
    runner.end_events = [SimpleNamespace(record=MagicMock()) for _ in range(2)]
    runner.exec_auditor = SimpleNamespace(enabled=False)
    runner.ops = SimpleNamespace(
        has_packed_step_io=False,
        has_stage_verify_rollback_mtp=False,
        _aiv_cores=40,
    )
    runner._fia_decode_max_kv = 2048
    runner._fia_contig_kv_cap = 2048
    runner._has_mrope_deltas = set()
    runner._slot_mrope_deltas_np = np.zeros(16, dtype=np.int32)
    runner._slot_mm_fresh = set()
    runner._slot_mm_states = {}

    pg = MagicMock()
    mtp_pf_g = MagicMock()
    runner.prefill_graphs = {(128, 2): pg}
    runner.prefill_fia_tasks = {}
    runner.longctx_prefill_graphs = {}
    runner.longctx_prefill_fia_tasks = {}
    runner._lcp_apc_enabled_keys = set()
    runner.verify_graphs = {}
    runner.verify_graphs_high_batch = {}
    runner.verify_graphs_short_kv = {}
    runner.verify_graphs_short_kv_high_batch = {}
    runner.longctx_verify_graphs = {}
    runner.longctx_verify_graphs_high_batch = {}
    runner.verify_fia_tasks = {}
    runner.verify_fia_tasks_high_batch = {}
    runner.longctx_verify_fia_tasks = {}
    runner.longctx_verify_fia_tasks_high_batch = {}
    runner.verify_fia_ws = None

    mtp = SimpleNamespace(
        num_draft_tokens=2,
        max_batch_size=8,
        dummy_slot=7,
        dummy_kv_page=15,
        _bypassed_slots=set(),
        _pending_chunk_tail=set(),
        mtp_prefill_full_graphs={(128, 2): mtp_pf_g},
        mtp_prefill_full_graphs_high_batch={},
        mtp_prefill_fia_tasks={},
        mtp_prefill_fia_tasks_high_batch={},
        longctx_mtp_prefill_full_graphs={},
        longctx_mtp_prefill_full_graphs_high_batch={},
        longctx_mtp_prefill_fia_tasks={},
        longctx_mtp_prefill_fia_tasks_high_batch={},
        tokens_cpu=torch.zeros(sc, dtype=torch.int64),
        tokens_npu=torch.zeros(sc, dtype=torch.int64),
        positions_cpu=torch.zeros(sc, dtype=torch.int32),
        positions_npu=torch.zeros(sc, dtype=torch.int32),
        req_slots_cpu=torch.zeros(8, dtype=torch.int32),
        req_slots_npu=torch.zeros(8, dtype=torch.int32),
        slot_mapping_cpu=torch.zeros(sc, dtype=torch.int64),
        slot_mapping_npu=torch.zeros(sc, dtype=torch.int64),
        row_seq_ids_cpu=torch.zeros(sc, dtype=torch.int32),
        row_seq_ids_npu=torch.zeros(sc, dtype=torch.int32),
        qsl_cpu=torch.zeros(16, dtype=torch.int32),
        qsl_npu=torch.zeros(16, dtype=torch.int32),
        block_table_cpu=torch.zeros((8, 16), dtype=torch.int32),
        block_table_npu=torch.zeros((8, 16), dtype=torch.int32),
        batch_last_rows_cpu=torch.zeros(8, dtype=torch.int64),
        batch_last_rows_npu=torch.zeros(8, dtype=torch.int64),
        tail_req_slots_cpu=torch.zeros(8, dtype=torch.int32),
        tail_req_slots_npu=torch.zeros(8, dtype=torch.int32),
        tail_positions_cpu=torch.zeros((2, 8), dtype=torch.int32),
        tail_positions_npu=torch.zeros((2, 8), dtype=torch.int32),
        tail_slot_mapping_cpu=torch.zeros((2, 8), dtype=torch.int64),
        tail_slot_mapping_npu=torch.zeros((2, 8), dtype=torch.int64),
        draft_out_tokens_cpu=torch.zeros((2, 8), dtype=torch.int32),
        draft_out_tokens_npu=torch.zeros((2, 8), dtype=torch.int32),
    )
    runner.mtp_drafter = mtp

    runner.token_ids_cpu = torch.zeros(sc, dtype=torch.int32)
    runner.token_ids_npu = torch.zeros(sc, dtype=torch.int32)
    runner.positions_cpu = torch.zeros(sc, dtype=torch.int32)
    runner.positions_npu = torch.zeros(sc, dtype=torch.int32)
    runner.req_slots_cpu = torch.zeros(sc, dtype=torch.int32)
    runner.req_slots_npu = torch.zeros(sc, dtype=torch.int32)
    runner.slots_i64_cpu = torch.zeros(sc, dtype=torch.int64)
    runner.slots_i64_npu = torch.zeros(sc, dtype=torch.int64)
    runner.slot_last_tok_npu = torch.zeros(16, dtype=torch.int64)
    runner.qsl_cpu = torch.zeros(sc, dtype=torch.int32)
    runner.qsl_npu = torch.zeros(sc, dtype=torch.int32)
    runner.tok_to_seq_cpu = torch.zeros(sc, dtype=torch.int32)
    runner.tok_to_seq_npu = torch.zeros(sc, dtype=torch.int32)
    runner.block_table_cpu = torch.zeros((16, 16), dtype=torch.int32)
    runner.block_table_npu = torch.zeros((16, 16), dtype=torch.int32)
    runner.slot_mapping_cpu = torch.zeros(sc, dtype=torch.int64)
    runner.slot_mapping_npu = torch.zeros(sc, dtype=torch.int64)
    runner.sample_rows_cpu = torch.zeros(sc, dtype=torch.int64)
    runner.sample_rows_npu = torch.zeros(sc, dtype=torch.int64)
    runner.out_tokens_npu = torch.zeros((sc, 2), dtype=torch.int32)
    runner.out_tokens_npu[0, 0] = 701
    runner.out_tokens_npu[1, 0] = 702
    runner.out_logprobs_npu = torch.zeros((sc, 2), dtype=torch.int32)
    runner.out_tokens_cpu = torch.zeros((2, sc, 2), dtype=torch.int32)
    runner.out_logprobs_cpu = torch.zeros((2, sc, 2), dtype=torch.int32)
    runner.dummy_slot = 7
    runner.dummy_kv_page = 15

    # Two sequences: seq 0 len=3 (slot 0, phys page 4), seq 1 len=5 (slot 1, phys page 9).
    q_start = np.array([0, 3, 8], dtype=np.int32)
    pt = np.zeros((2, 16), dtype=np.int32)
    pt[0, 0] = 4
    pt[1, 0] = 9
    plan = SimpleNamespace(
        token_ids=lambda n: np.arange(10, 10 + n, dtype=np.int32),
        positions=lambda n: np.array([0, 1, 2, 0, 1, 2, 3, 4], dtype=np.int32)[:n],
        req_slot_ids=lambda n: np.array([0, 0, 0, 1, 1, 1, 1, 1], dtype=np.int32)[:n],
        query_start_loc=lambda n: q_start[:n],
        seq_lens=lambda n: np.array([3, 5], dtype=np.int32)[:n],
        sample_row_indices=lambda n: np.array([2, 7], dtype=np.int32)[:n],
        global_kv_page_table=lambda n: pt[:n],
        compressor_slot_ids=lambda n: np.full(n, -1, dtype=np.int32),
        replay_mask=lambda n: np.full(n, 0xFF, dtype=np.uint8),
    )
    hdr = SimpleNamespace(
        step_id=1,
        num_seqs=2,
        num_encoder_tokens=8,
        num_decoder_rows=8,
        num_sample_rows=2,
        decoder_graph_bucket=0,
        is_dspark_verify=1,
        flags=0,
    )

    launched = runner.launch(plan, hdr)
    assert launched is not None
    assert pg.replay.call_count == 1
    assert mtp_pf_g.replay.call_count == 1
    assert mtp.slot_mapping_npu[:8].tolist() == [512, 513, 514, 1152, 1153, 1154, 1155, 1156]
    assert mtp.row_seq_ids_npu[:8].tolist() == [0, 0, 0, 1, 1, 1, 1, 1]
    assert mtp.tokens_npu[2].item() == 701
    assert mtp.tokens_npu[7].item() == 702


def test_all_slot_penalty_state_calls_match_init_signature() -> None:
    """AST ratchet (#179): every SlotPenaltyState(...) call must match sampler.SlotPenaltyState.__init__."""
    worker_root = _MODELS_DIR.parent
    sampler_tree = ast.parse((worker_root / "sampler.py").read_text(encoding="utf-8"))
    init_node: ast.FunctionDef | None = None
    for node in sampler_tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "SlotPenaltyState":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                    init_node = item
                    break
    assert init_node is not None, "SlotPenaltyState.__init__ not found in sampler.py"

    # Parameters after `self`
    pos_params = [a.arg for a in init_node.args.args[1:]]
    kwonly_params = [a.arg for a in init_node.args.kwonlyargs]
    kwonly_required = {
        a.arg
        for a, default in zip(init_node.args.kwonlyargs, init_node.args.kw_defaults, strict=True)
        if default is None
    }
    valid_names = set(pos_params) | set(kwonly_params)

    checked_calls = 0
    violations: list[str] = []
    for py_path in sorted(worker_root.rglob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        rel = py_path.relative_to(worker_root)
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            is_target = (isinstance(fn, ast.Name) and fn.id == "SlotPenaltyState") or (
                isinstance(fn, ast.Attribute) and fn.attr == "SlotPenaltyState"
            )
            if not is_target:
                continue
            checked_calls += 1
            if any(isinstance(a, ast.Starred) for a in node.args) or any(
                kw.arg is None for kw in node.keywords
            ):
                continue
            kw_names = [kw.arg for kw in node.keywords if kw.arg is not None]
            if len(node.args) > len(pos_params):
                violations.append(
                    f"{rel}:{node.lineno} passes {len(node.args)} positional args "
                    f"(max {len(pos_params)}: {pos_params})"
                )
            unknown = [k for k in kw_names if k not in valid_names]
            if unknown:
                violations.append(f"{rel}:{node.lineno} passes unknown kwargs {unknown}")
            missing_kwonly = sorted(kwonly_required - set(kw_names))
            if missing_kwonly:
                violations.append(
                    f"{rel}:{node.lineno} missing required keyword-only args {missing_kwonly}"
                )

    assert checked_calls >= 10, f"expected >=10 SlotPenaltyState call sites, found {checked_calls}"
    assert not violations, (
        "[XEngine-PenaltyState-01] SlotPenaltyState constructor call mismatch "
        "| passing stale positional args (e.g. vocab_size) crashes worker steps on first penalty request "
        "| Fix: call `SlotPenaltyState(self.max_seqs, device=self.device)`.\n"
        + "\n".join(f"  - {v}" for v in violations)
    )


def test_qwen4_ascend_apply_stochastic_sampling_lazy_initializes_penalty_state() -> None:
    """Runtime regression (#179): lazy SlotPenaltyState init on first penalty step must not raise TypeError."""
    torch = pytest.importorskip("torch")
    from xengine_worker.models.qwen4_ascend import Qwen4AscendStepRunner
    from xengine_worker.sampler import SlotPenaltyState

    runner = object.__new__(Qwen4AscendStepRunner)
    sc = 8
    runner.device = torch.device("cpu")
    runner.max_seqs = 4
    runner.cfg = SimpleNamespace(vocab_size=16)
    runner.world_size = 1
    runner.hccl_group = None
    runner._penalty_state = None
    runner._samp_temp_cpu = torch.zeros(sc, dtype=torch.float32)
    runner._samp_top_p_cpu = torch.ones(sc, dtype=torch.float32)
    runner._samp_top_k_cpu = torch.zeros(sc, dtype=torch.int32)
    runner._samp_seed_cpu = torch.zeros(sc, dtype=torch.int64)
    runner._samp_temp_np = runner._samp_temp_cpu.numpy()
    runner._samp_top_p_np = runner._samp_top_p_cpu.numpy()
    runner._samp_top_k_np = runner._samp_top_k_cpu.numpy()
    runner._samp_seed_np = runner._samp_seed_cpu.numpy()
    runner._samp_temp_npu = torch.zeros(sc, dtype=torch.float32)
    runner._samp_top_p_npu = torch.ones(sc, dtype=torch.float32)
    runner._samp_top_k_npu = torch.zeros(sc, dtype=torch.int32)
    runner._samp_seed_npu = torch.zeros(sc, dtype=torch.int64)
    runner._samp_slots_cpu = torch.zeros(sc, dtype=torch.int64)
    runner._samp_pres_cpu = torch.zeros(sc, dtype=torch.float32)
    runner._samp_freq_cpu = torch.zeros(sc, dtype=torch.float32)
    runner._samp_reset_cpu = torch.zeros(sc, dtype=torch.uint8)
    runner._samp_slots_np = runner._samp_slots_cpu.numpy()
    runner._samp_pres_np = runner._samp_pres_cpu.numpy()
    runner._samp_freq_np = runner._samp_freq_cpu.numpy()
    runner._samp_reset_np = runner._samp_reset_cpu.numpy()
    runner._samp_slots_npu = torch.zeros(sc, dtype=torch.int64)
    runner._samp_pres_npu = torch.zeros(sc, dtype=torch.float32)
    runner._samp_freq_npu = torch.zeros(sc, dtype=torch.float32)
    runner._samp_reset_npu = torch.zeros(sc, dtype=torch.uint8)
    runner.out_tokens_npu = torch.zeros((sc, 2), dtype=torch.int32)
    runner.out_logprobs_npu = torch.zeros((sc, 2), dtype=torch.int32)

    plan = SimpleNamespace(
        parity=0,
        temperatures=lambda n: np.array([0.0], dtype=np.float32)[:n],
        top_p=lambda n: np.array([1.0], dtype=np.float32)[:n],
        top_k=lambda n: np.array([0], dtype=np.int32)[:n],
        rng_seeds=lambda n: np.array([42], dtype=np.int64)[:n],
        presence_penalties=lambda n: np.array([5.0], dtype=np.float32)[:n],
        frequency_penalties=lambda n: np.array([1.0], dtype=np.float32)[:n],
        penalty_reset_mask=lambda n: np.array([0], dtype=np.uint8)[:n],
        admission_ids=lambda: np.array([101, 0, 0, 0], dtype=np.int64),
    )
    logits = torch.zeros((1, 16), dtype=torch.float32)
    logits[0, 3] = 4.0
    logits[0, 5] = 3.5
    sample_slots = np.array([0], dtype=np.int32)

    # First step lazily initializes SlotPenaltyState and picks token 3.
    runner._apply_stochastic_sampling(
        plan, logits.clone(), 1, use_penalty=True, use_logit_mask=False, sample_slots_np=sample_slots
    )
    assert isinstance(runner._penalty_state, SlotPenaltyState)
    assert runner._penalty_state.max_seqs == 4
    assert int(runner.out_tokens_npu[0, 0].item()) == 3

    # Second step with strong presence+frequency penalty demotes token 3 and picks token 5.
    runner._apply_stochastic_sampling(
        plan, logits.clone(), 1, use_penalty=True, use_logit_mask=False, sample_slots_np=sample_slots
    )
    assert int(runner.out_tokens_npu[0, 0].item()) == 5
