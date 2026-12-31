"""Unit tests for stochastic speculative verification (T > 0) CUDA Graph and eager paths."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

MODELS_DIR = Path(__file__).resolve().parents[1] / "xengine_worker" / "models"


def test_sm120_sail_and_ascend_wire_stochastic_verify_sampling() -> None:
    """SM120, SAIL, and Ascend DeepSeek-V4.1 runners must wire stochastic verify graph + sampler."""
    for fname in ("deepseek_v41_sm120.py", "deepseek_v41_sail.py"):
        src = (MODELS_DIR / fname).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=fname)
        assert tree is not None
        assert "stage_and_sample_stochastic_verify_logits" in src, f"{fname} missing verify sampler"
        assert "def _apply_stochastic_verify_sampling(" in src, f"{fname} missing helper"
        assert "can_stochastic_verify" in src, f"{fname} missing stochastic verify graph gate"
        assert "max_spec_batch_size" in src, f"{fname} should bound _max_samp_rows by max_spec_batch_size"
        assert "and not is_sampling" not in src, f"{fname} still blocks verify graphs on is_sampling"

    ascend_src = (MODELS_DIR / "deepseek_v41_ascend.py").read_text(encoding="utf-8")
    assert ast.parse(ascend_src, filename="deepseek_v41_ascend.py") is not None
    assert "stage_and_sample_stochastic_verify_logits" in ascend_src
    assert "def _apply_stochastic_verify_sampling(" in ascend_src
    assert "def _sample_dp2_stochastic_verify_post_logits(" in ascend_src
    assert "can_stochastic_verify" in ascend_src

    hy4_src = (MODELS_DIR / "hy4_flash_sm120.py").read_text(encoding="utf-8")
    assert ast.parse(hy4_src, filename="hy4_flash_sm120.py") is not None
    assert "def _apply_stochastic_verify_sampling(" in hy4_src
    assert "self._apply_stochastic_verify_sampling(" in hy4_src


def test_stage_and_sample_stochastic_verify_logits_expands_per_seq_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    from xengine_worker.models._deepseek_v41_common import (
        stage_and_sample_stochastic_verify_logits,
    )

    captured: dict[str, object] = {}

    def _fake_sample_tp8_logits(logits, **kwargs):
        captured["temperatures"] = kwargs["temperatures"].clone()
        captured["top_p"] = kwargs["top_p"].clone()
        captured["top_k"] = kwargs["top_k"].clone()
        captured["rng_seeds"] = kwargs["rng_seeds"].clone()
        captured["no_truncation_hint"] = kwargs["no_truncation_hint"]
        captured["max_top_k_hint"] = kwargs["max_top_k_hint"]
        n = int(logits.shape[0])
        sampled = torch.arange(100, 100 + n, dtype=torch.int32)
        ru = torch.arange(200, 200 + n, dtype=torch.int32)
        lps = torch.full((n,), -0.5, dtype=torch.float32)
        ru_lps = torch.full((n,), -1.5, dtype=torch.float32)
        return sampled, lps, ru, ru_lps

    import xengine_worker.sampler as sampler_mod

    monkeypatch.setattr(sampler_mod, "sample_tp8_logits", _fake_sample_tp8_logits)

    # 2 sequences with ragged verify lengths [4, 2] -> total_tokens = 6.
    # Scheduler stages only `num_seqs = 2` entries (not 6).
    plan = SimpleNamespace(
        temperatures=lambda n: np.array([0.7, 0.3], dtype=np.float32)[:n],
        top_p=lambda n: np.array([0.9, 0.8], dtype=np.float32)[:n],
        top_k=lambda n: np.array([40, 20], dtype=np.int32)[:n],
        rng_seeds=lambda n: np.array([123456789, 987654321], dtype=np.int64)[:n],
    )
    max_samp = 16
    temp_cpu = torch.zeros(max_samp, dtype=torch.float32)
    top_p_cpu = torch.ones(max_samp, dtype=torch.float32)
    top_k_cpu = torch.zeros(max_samp, dtype=torch.int32)
    seed_cpu = torch.zeros(max_samp, dtype=torch.int64)
    out_tok = torch.zeros((max_samp, 2), dtype=torch.int32)
    out_lp = torch.zeros((max_samp, 2), dtype=torch.int32)

    stage_and_sample_stochastic_verify_logits(
        plan=plan,
        logits=torch.zeros((6, 32), dtype=torch.bfloat16),
        num_seqs=2,
        q_start_np=np.array([0, 4, 6], dtype=np.int32),
        total_tokens=6,
        vocab_size=32,
        world_size=1,
        tp_group=None,
        temp_np=temp_cpu.numpy(),
        top_p_np=top_p_cpu.numpy(),
        top_k_np=top_k_cpu.numpy(),
        seed_np=seed_cpu.numpy(),
        temp_cpu=temp_cpu,
        top_p_cpu=top_p_cpu,
        top_k_cpu=top_k_cpu,
        seed_cpu=seed_cpu,
        temp_gpu=torch.zeros(max_samp, dtype=torch.float32),
        top_p_gpu=torch.ones(max_samp, dtype=torch.float32),
        top_k_gpu=torch.zeros(max_samp, dtype=torch.int32),
        seed_gpu=torch.zeros(max_samp, dtype=torch.int64),
        out_tokens_gpu=out_tok,
        out_logprobs_gpu=out_lp,
    )

    temps = captured["temperatures"].tolist()
    assert temps == pytest.approx([0.7, 0.7, 0.7, 0.7, 0.3, 0.3])
    assert captured["top_p"].tolist() == pytest.approx([0.9, 0.9, 0.9, 0.9, 0.8, 0.8])
    assert captured["top_k"].tolist() == [40, 40, 40, 40, 20, 20]
    seeds = captured["rng_seeds"].tolist()
    assert seeds[0] == 123456789
    assert seeds[4] == 987654321
    # Per-row SplitMix64 seeds within each sequence must all be distinct.
    assert len(set(seeds[:4])) == 4
    assert len(set(seeds[4:6])) == 2
    assert captured["no_truncation_hint"] is False
    assert captured["max_top_k_hint"] == 40
    assert out_tok[:6, 0].tolist() == [100, 101, 102, 103, 104, 105]
    assert out_tok[:6, 1].tolist() == [200, 201, 202, 203, 204, 205]


def _build_stub_sm120_runner(torch, *, width: int = 6, max_seqs: int = 4):
    """Build a minimal CPU-only DeepSeekV41Sm120StepRunner instance to exercise launch()."""
    from xengine_worker.models.deepseek_v41_sm120 import DeepSeekV41Sm120StepRunner

    runner = object.__new__(DeepSeekV41Sm120StepRunner)
    max_rows = 64
    bt_width = 4
    vpr = 16
    hidden = 8
    runner.device = torch.device("cpu")
    runner.rank = 0
    runner.is_result_rank = True
    runner.world_size = 1
    runner.vocab_size = vpr
    runner.vocab_per_rank = vpr
    runner.hidden_size = hidden
    runner.max_seqs = max_seqs
    runner.max_step_tokens = max_rows
    runner.max_model_len = 4096
    runner.bt_width = bt_width
    runner.num_spec_tokens = width - 1
    runner.spec_method = "dspark"
    runner.dspark_enabled = True
    runner.decode_graph_max_seq_len = 4096
    runner.long_decode_graph_max_seq_len = 4096
    runner.all_keys_bound = 1024
    runner.max_graph_bucket = max_seqs
    runner._max_samp_rows = 64
    runner._step_parity = 0
    runner._swa_pool = None
    runner._dummy_seq_id = max_seqs
    runner._slot_mm_fresh = set()
    runner._slot_mm_states = {}
    runner.tail_budget = 0
    runner.tail_graphs = {}
    runner.tail_seen = set()
    runner.tail_recent = []
    runner.decode_graphs = {}
    runner.all_keys_graphs = {}
    runner.long_decode_tiers = []
    runner.prefill_graph_tiers = []
    runner.long_verify_tiers = []
    runner.runtime_config = SimpleNamespace(
        enable_fused_spec_graph=True,
        dsv41_stable_prefill=False,
        dsv41_pxb_prefill=False,
    )
    runner.exec_auditor = SimpleNamespace(record_graph_step=MagicMock())
    runner._h2d_done_event = SimpleNamespace(synchronize=MagicMock(), record=MagicMock())
    runner.start_events = [SimpleNamespace(record=MagicMock()), SimpleNamespace(record=MagicMock())]
    runner.end_events = [SimpleNamespace(record=MagicMock()), SimpleNamespace(record=MagicMock())]

    # Static buffers
    runner.mla_bt_cpu = torch.zeros((max_seqs + 1, bt_width), dtype=torch.int32)
    runner.mla_bt_gpu = torch.zeros((max_seqs + 1, bt_width), dtype=torch.int32)
    runner.swa_bt_cpu = torch.zeros((max_seqs + 1, bt_width), dtype=torch.int32)
    runner.swa_bt_gpu = torch.zeros((max_seqs + 1, bt_width), dtype=torch.int32)
    runner.lookback_cpu = torch.full((max_seqs + 1, 3), -1, dtype=torch.int32)
    runner.lookback_gpu = torch.full((max_seqs + 1, 3), -1, dtype=torch.int32)
    runner.token_ids_cpu = torch.zeros((max_rows,), dtype=torch.int32)
    runner.token_ids_gpu = torch.zeros((max_rows,), dtype=torch.int32)
    runner.positions_cpu = torch.zeros((max_rows,), dtype=torch.int32)
    runner.positions_gpu = torch.zeros((max_rows,), dtype=torch.int32)
    runner.row_seq_ids_cpu = torch.zeros((max_rows,), dtype=torch.int32)
    runner.row_seq_ids_gpu = torch.zeros((max_rows,), dtype=torch.int32)
    runner.row_comp_slots_cpu = torch.zeros((max_rows,), dtype=torch.int64)
    runner.row_comp_slots_gpu = torch.zeros((max_rows,), dtype=torch.int64)
    runner.swa_write_slots_cpu = torch.zeros((max_rows,), dtype=torch.int64)
    runner.swa_write_slots_gpu = torch.zeros((max_rows,), dtype=torch.int64)
    runner.mla_write_pages_cpu = torch.zeros((max_rows,), dtype=torch.int64)
    runner.mla_write_pages_gpu = torch.zeros((max_rows,), dtype=torch.int64)
    runner.query_start_loc_cpu = torch.zeros((max_seqs + 1,), dtype=torch.int32)
    runner.query_start_loc_gpu = torch.zeros((max_seqs + 1,), dtype=torch.int32)
    runner.sample_rows_cpu = torch.zeros((max_rows,), dtype=torch.int64)
    runner.sample_rows_gpu = torch.zeros((max_rows,), dtype=torch.int64)
    runner._verify_real_rows_cpu = torch.zeros((max_rows,), dtype=torch.int64)
    runner._verify_real_rows_gpu = torch.zeros((max_rows,), dtype=torch.int64)
    runner.logits_bf16_buf = torch.arange(max_rows * vpr, dtype=torch.bfloat16).view(max_rows, vpr)
    runner.out_tokens_gpu = torch.zeros((max_rows, 2), dtype=torch.int32)
    runner.out_logprobs_gpu = torch.zeros((max_rows, 2), dtype=torch.int32)
    runner.out_tokens_cpu = torch.zeros((2, max_rows, 2), dtype=torch.int32)
    runner.out_logprobs_cpu = torch.zeros((2, max_rows, 2), dtype=torch.int32)
    runner.dspark_main_x_buf = torch.arange(max_rows * hidden, dtype=torch.bfloat16).view(
        max_rows, hidden
    )

    vg = MagicMock()
    runner.verify_graphs = {1: vg, 2: vg}
    runner.verify_graph_main_x = {1: runner.dspark_main_x_buf[:width], 2: runner.dspark_main_x_buf[: 2 * width]}

    fused_g = MagicMock()
    runner.dspark_drafter = SimpleNamespace(
        has_fused_post_verify_graph=lambda b: b in (1, 2),
        post_verify_draft_graphs={1: fused_g, 2: fused_g},
        spec_seq_meta_cpu=torch.zeros((max_seqs, 2), dtype=torch.int64),
        spec_seq_meta_gpu=torch.zeros((max_seqs, 2), dtype=torch.int64),
        spec_acc_lens_cpu=torch.zeros((2, max_seqs), dtype=torch.int32),
        spec_acc_lens_gpu=torch.zeros((max_seqs,), dtype=torch.int32),
        draft_out_tokens_pinned=torch.zeros((2, width - 1, max_seqs), dtype=torch.int32),
        draft_out_tokens_gpu=torch.zeros((width - 1, max_seqs, 2), dtype=torch.int32),
    )
    return runner, vg, fused_g


def _make_plan_and_header(q_lens: list[int], flags: int):
    num_seqs = len(q_lens)
    total = sum(q_lens)
    qsl = np.zeros(num_seqs + 1, dtype=np.int32)
    qsl[1:] = np.cumsum(q_lens)
    tok = np.arange(10, 10 + total, dtype=np.int32)
    pos = np.concatenate([np.arange(100, 100 + ql, dtype=np.int32) for ql in q_lens])
    slots = np.concatenate([np.full(ql, i, dtype=np.int32) for i, ql in enumerate(q_lens)])
    seq_lens = np.array([100 + ql for ql in q_lens], dtype=np.int32)
    sample_rows = np.arange(total, dtype=np.int32)
    pt = np.zeros((num_seqs + 1, 4), dtype=np.int32)
    plan = SimpleNamespace(
        token_ids=lambda n: tok[:n],
        positions=lambda n: pos[:n],
        req_slot_ids=lambda n: slots[:n],
        query_start_loc=lambda n: qsl[:n],
        seq_lens=lambda n: seq_lens[:n],
        sample_row_indices=lambda n: sample_rows[:n],
        engram_prev_window=lambda n: np.full((n, 3), -1, dtype=np.int32),
        global_kv_page_table=lambda n: pt[:n],
    )
    header = SimpleNamespace(
        step_id=0,
        num_encoder_tokens=total,
        num_decoder_rows=total,
        num_seqs=num_seqs,
        num_sample_rows=total,
        is_dspark_verify=1,
        flags=flags,
    )
    return plan, header


def test_sm120_uniform_stochastic_verify_uses_verify_and_fused_graphs() -> None:
    torch = pytest.importorskip("torch")
    from xengine_worker.shm_bridge import STEP_FLAG_SAMPLING

    runner, vg, fused_g = _build_stub_sm120_runner(torch, width=6)
    verify_calls: list[dict[str, object]] = []

    def _fake_verify_samp(plan, local_logits, *, num_seqs, q_start_np, total_tokens):
        verify_calls.append(
            {
                "shape": tuple(local_logits.shape),
                "num_seqs": num_seqs,
                "total_tokens": total_tokens,
            }
        )
        runner.out_tokens_gpu[:total_tokens, 0] = torch.arange(500, 500 + total_tokens, dtype=torch.int32)

    runner._apply_stochastic_verify_sampling = _fake_verify_samp
    plan, header = _make_plan_and_header([6], flags=STEP_FLAG_SAMPLING)

    step = runner.launch(plan, header)
    assert step is not None
    assert vg.replay.call_count == 1
    assert fused_g.replay.call_count == 1
    assert len(verify_calls) == 1
    assert verify_calls[0] == {"shape": (6, 16), "num_seqs": 1, "total_tokens": 6}
    assert step.fused_spec_ctx is not None
    assert runner.out_tokens_cpu[0, :6, 0].tolist() == [500, 501, 502, 503, 504, 505]


def test_sm120_ragged_stochastic_verify_uses_verify_graph_without_double_index() -> None:
    torch = pytest.importorskip("torch")
    from xengine_worker.shm_bridge import STEP_FLAG_SAMPLING

    runner, vg, fused_g = _build_stub_sm120_runner(torch, width=6)
    captured_logits = []

    def _fake_verify_samp(plan, local_logits, *, num_seqs, q_start_np, total_tokens):
        captured_logits.append(local_logits.clone())
        # Writes compacted [0..total_tokens] into out_tokens_gpu[:total_tokens]
        runner.out_tokens_gpu[:total_tokens, 0] = torch.arange(700, 700 + total_tokens, dtype=torch.int32)

    runner._apply_stochastic_verify_sampling = _fake_verify_samp
    # Ragged: seq 0 has 6 rows (0..5), seq 1 has 3 rows (padded at 6..8, real_rows = [0..5, 6..8])
    plan, header = _make_plan_and_header([6, 3], flags=STEP_FLAG_SAMPLING)

    step = runner.launch(plan, header)
    assert step is not None
    assert vg.replay.call_count == 1
    # Ragged + stochastic disables fused post-verify graph and uses standard finish()
    assert fused_g.replay.call_count == 0
    assert step.fused_spec_ctx is None
    assert len(captured_logits) == 1
    assert tuple(captured_logits[0].shape) == (9, 16)
    # Compacted out_tokens_gpu[:9] copied directly without second index_select
    assert runner.out_tokens_cpu[0, :9, 0].tolist() == list(range(700, 709))
    assert step.main_x_out is not None
    assert tuple(step.main_x_out.shape) == (9, 8)


def test_sm120_eager_stochastic_verify_calls_verify_sampler_not_decode_sampler() -> None:
    torch = pytest.importorskip("torch")
    from xengine_worker.shm_bridge import STEP_FLAG_SAMPLING

    runner, _, _ = _build_stub_sm120_runner(torch, width=6)
    runner.verify_graphs = {}
    runner._forward_backbone = lambda **kw: (
        torch.zeros((kw["rows"], 8), dtype=torch.bfloat16),
        torch.zeros((kw["rows"], 8), dtype=torch.bfloat16),
    )
    runner._sample_rows_into_argmax = (
        lambda hidden, sample_rows, num_sample, **kw: torch.zeros((num_sample, 16), dtype=torch.bfloat16)
    )
    verify_calls = []
    decode_calls = []
    runner._apply_stochastic_verify_sampling = lambda plan, logits, **kw: verify_calls.append(kw)
    runner._apply_stochastic_sampling = lambda *a, **kw: decode_calls.append((a, kw))

    plan, header = _make_plan_and_header([6], flags=STEP_FLAG_SAMPLING)
    step = runner.launch(plan, header)
    assert step is not None
    assert len(verify_calls) == 1
    assert verify_calls[0]["num_seqs"] == 1
    assert verify_calls[0]["total_tokens"] == 6
    assert len(decode_calls) == 0


def test_sm120_penalty_flag_bypasses_stochastic_verify_graph() -> None:
    torch = pytest.importorskip("torch")
    from xengine_worker.shm_bridge import STEP_FLAG_PENALTY, STEP_FLAG_SAMPLING

    runner, vg, fused_g = _build_stub_sm120_runner(torch, width=6)
    runner._forward_backbone = lambda **kw: (
        torch.zeros((kw["rows"], 8), dtype=torch.bfloat16),
        torch.zeros((kw["rows"], 8), dtype=torch.bfloat16),
    )
    runner._sample_rows_into_argmax = (
        lambda hidden, sample_rows, num_sample, **kw: torch.zeros((num_sample, 16), dtype=torch.bfloat16)
    )
    decode_calls = []
    runner._apply_stochastic_sampling = lambda *a, **kw: decode_calls.append((a, kw))

    plan, header = _make_plan_and_header([6], flags=STEP_FLAG_SAMPLING | STEP_FLAG_PENALTY)
    step = runner.launch(plan, header)
    assert step is not None
    assert vg.replay.call_count == 0
    assert fused_g.replay.call_count == 0
    assert len(decode_calls) == 1


def _build_stub_ascend_runner(torch, *, width: int = 6, max_seqs: int = 4, dp_size: int = 1):
    """Build a minimal CPU-only DeepSeekV41AscendStepRunner to exercise stochastic verify paths."""
    from xengine_worker.models.deepseek_v41_ascend import DeepSeekV41AscendStepRunner

    runner = object.__new__(DeepSeekV41AscendStepRunner)
    max_r = 64
    dp_max_r = max_r * dp_size
    bt_width = 4
    vpr = 16
    hidden = 8
    runner.device = torch.device("cpu")
    runner.rank = 0
    runner.is_result_rank = True
    runner.world_size = dp_size
    runner.tp_size = 1
    runner.tp_rank = 0
    runner.dp_size = dp_size
    runner.dp_rank = 0
    runner.use_dp_attn = dp_size > 1
    runner.vocab_size = vpr
    runner.vocab_per_rank = vpr
    runner.hidden_size = hidden
    runner.max_seqs = max_seqs
    runner.max_step_tokens = max_r
    runner._local_max_r = max_r
    runner.swa_pool = None
    runner.max_model_len = 2048
    runner.bt_width = bt_width
    runner.total_128_blocks = 16
    runner.total_swa_slots = 128
    runner.index_topk = 2048
    runner.num_spec_tokens = width - 1
    runner.spec_method = "dspark"
    runner.spec_high_batch_threshold = 0
    runner._high_batch_verify_width = 0
    runner.has_engram = False
    runner._has_cpu_engram = False
    runner._cpu_engram_layers = ()
    runner._cpu_engram_staged_npu = {}
    runner.flash_offload = None
    runner._penalty_state = None
    runner._step_parity = 0
    runner._prev_launched_parity = None
    runner._prev_sample_slots = []
    runner._npugraph_in_flight = False
    runner._slot_mm_fresh = set()
    runner._slot_mm_states = {}
    runner.decode_graph_tiers = (512, 2048)
    runner._captured_buckets = (1, 2, 4)
    runner._captured_verify_buckets = (1, 2)
    runner.max_graph_bucket = 4
    runner.decode_graphs = {}
    dg = MagicMock()
    vg = MagicMock()
    runner.decode_graphs_by_tier = {(512, 1): dg, (512, 2): dg, (512, 4): dg}
    runner.verify_graphs_by_tier = {(512, 1): vg, (512, 2): vg}
    runner.verify_graphs_high_batch = {}
    runner.prefill_graphs_by_spec = {}
    runner._captured_prefill_specs = ()
    runner.mixed_graphs_by_spec = {}
    runner._captured_mixed_specs = ()
    runner.start_events = [SimpleNamespace(record=MagicMock()), SimpleNamespace(record=MagicMock())]
    runner.end_events = [SimpleNamespace(record=MagicMock()), SimpleNamespace(record=MagicMock())]
    runner._stage_mega_active_mask = MagicMock()
    runner.dspark_drafter = SimpleNamespace(
        resolve_device_tokens=lambda *a, **kw: None,
        materialize_pending_d2h=MagicMock(),
        _draft_d2h_pending=None,
    )
    runner.dspark_main_x_buf = torch.arange(max_r * hidden, dtype=torch.bfloat16).view(
        max_r, hidden
    )
    runner.logits_buf = torch.arange(max_r * vpr, dtype=torch.bfloat16).view(max_r, vpr)
    runner.out_tokens_npu = [
        torch.zeros((dp_max_r, 2), dtype=torch.int32) for _ in range(2)
    ]
    runner.out_logprobs_npu = [
        torch.zeros((dp_max_r, 2), dtype=torch.int32) for _ in range(2)
    ]
    runner.out_io_cpu_tokens = [
        torch.zeros((dp_max_r, 2), dtype=torch.int32) for _ in range(2)
    ]
    runner.out_io_cpu_logprobs = [
        torch.zeros((dp_max_r, 2), dtype=torch.int32) for _ in range(2)
    ]
    runner.dp_out_tokens_local = [
        torch.zeros((max_r, 2), dtype=torch.int32) for _ in range(2)
    ]
    runner.dp_out_logprobs_local = [
        torch.zeros((max_r, 2), dtype=torch.int32) for _ in range(2)
    ]
    runner.dp_out_packed_local = [
        torch.zeros((max_r, 4), dtype=torch.int32) for _ in range(2)
    ]
    runner.dp_out_packed_all = [
        torch.zeros((dp_max_r, 4), dtype=torch.int32) for _ in range(2)
    ]

    # Sampling & H2D staging buffers
    runner._temp_cpu = [torch.zeros(max_r, dtype=torch.float32) for _ in range(2)]
    runner._top_p_cpu = [torch.ones(max_r, dtype=torch.float32) for _ in range(2)]
    runner._top_k_cpu = [torch.zeros(max_r, dtype=torch.int32) for _ in range(2)]
    runner._seed_cpu = [torch.zeros(max_r, dtype=torch.int64) for _ in range(2)]
    runner._temp_npu = [torch.zeros(max_r, dtype=torch.float32) for _ in range(2)]
    runner._top_p_npu = [torch.ones(max_r, dtype=torch.float32) for _ in range(2)]
    runner._top_k_npu = [torch.zeros(max_r, dtype=torch.int32) for _ in range(2)]
    runner._seed_npu = [torch.zeros(max_r, dtype=torch.int64) for _ in range(2)]
    runner._temp_np = [t.numpy() for t in runner._temp_cpu]
    runner._top_p_np = [t.numpy() for t in runner._top_p_cpu]
    runner._top_k_np = [t.numpy() for t in runner._top_k_cpu]
    runner._seed_np = [t.numpy() for t in runner._seed_cpu]
    runner._pen_slots_cpu = [torch.zeros(max_r, dtype=torch.int64) for _ in range(2)]
    runner._pen_pres_cpu = [torch.zeros(max_r, dtype=torch.float32) for _ in range(2)]
    runner._pen_freq_cpu = [torch.zeros(max_r, dtype=torch.float32) for _ in range(2)]
    runner._pen_reset_cpu = [torch.zeros(max_r, dtype=torch.uint8) for _ in range(2)]
    runner._pen_slots_npu = [torch.zeros(max_r, dtype=torch.int64) for _ in range(2)]
    runner._pen_pres_npu = [torch.zeros(max_r, dtype=torch.float32) for _ in range(2)]
    runner._pen_freq_npu = [torch.zeros(max_r, dtype=torch.float32) for _ in range(2)]
    runner._pen_reset_npu = [torch.zeros(max_r, dtype=torch.uint8) for _ in range(2)]
    runner._pen_slots_np = [t.numpy() for t in runner._pen_slots_cpu]
    runner._pen_pres_np = [t.numpy() for t in runner._pen_pres_cpu]
    runner._pen_freq_np = [t.numpy() for t in runner._pen_freq_cpu]
    runner._pen_reset_np = [t.numpy() for t in runner._pen_reset_cpu]

    runner._h2d_slots_cpu = [torch.zeros(max_seqs, dtype=torch.int64) for _ in range(2)]
    runner._h2d_tok_cpu = [torch.zeros(max_r, dtype=torch.int32) for _ in range(2)]
    runner._h2d_pos_cpu = [torch.zeros(max_r, dtype=torch.int32) for _ in range(2)]
    runner._h2d_row_seq_cpu = [torch.zeros(max_r, dtype=torch.int64) for _ in range(2)]
    runner._h2d_row_rel_cpu = [torch.zeros(max_r, dtype=torch.int64) for _ in range(2)]
    runner._h2d_row_comp_cpu = [torch.zeros(max_r, dtype=torch.int64) for _ in range(2)]
    runner._h2d_swa_write_cpu = [torch.zeros(max_r, dtype=torch.int64) for _ in range(2)]
    runner._h2d_mla_write_cpu = [torch.zeros(max_r, dtype=torch.int64) for _ in range(2)]
    runner._h2d_swa_bt_cpu = [torch.zeros((max_seqs, bt_width), dtype=torch.int32) for _ in range(2)]
    runner._h2d_mla_bt_cpu = [torch.zeros((max_seqs, bt_width), dtype=torch.int32) for _ in range(2)]
    runner._h2d_lb_cpu = [torch.full((max_seqs, 3), -1, dtype=torch.int32) for _ in range(2)]
    runner._h2d_sample_idx_cpu = [torch.zeros(max_r, dtype=torch.int64) for _ in range(2)]
    runner._h2d_samp_slots_cpu = [torch.zeros(max_r, dtype=torch.int64) for _ in range(2)]
    runner._h2d_slot_lb_cpu = [torch.full((max_seqs + 1, 3), -1, dtype=torch.int32) for _ in range(2)]
    runner._slot_lb_cpu = np.full((max_seqs + 1, 3), -1, dtype=np.int32)

    runner.slots_npu = torch.zeros(max_seqs, dtype=torch.int64)
    runner.token_ids_npu = torch.zeros(max_r, dtype=torch.int32)
    runner.positions_npu = torch.zeros(max_r, dtype=torch.int32)
    runner.row_seq_ids_npu = torch.zeros(max_r, dtype=torch.int64)
    runner.row_rel_pos_npu = torch.zeros(max_r, dtype=torch.int64)
    runner.row_comp_slots_npu = torch.zeros(max_r, dtype=torch.int64)
    runner.swa_write_slots_npu = torch.zeros(max_r, dtype=torch.int64)
    runner.mla_write_pages_npu = torch.zeros(max_r, dtype=torch.int64)
    runner.swa_bt_npu = torch.zeros((max_seqs, bt_width), dtype=torch.int32)
    runner.mla_bt_npu = torch.zeros((max_seqs, bt_width), dtype=torch.int32)
    runner.lookback_npu = torch.full((max_seqs, 3), -1, dtype=torch.int32)
    runner.next_lb_npu = torch.full((max_seqs, 3), -1, dtype=torch.int32)
    runner.slot_lb_npu = torch.full((max_seqs + 1, 3), -1, dtype=torch.int32)
    runner.slot_last_tok_npu = torch.zeros(max_seqs + 1, dtype=torch.int32)
    runner._sample_idx_npu = torch.zeros(max_r, dtype=torch.int64)
    runner._samp_slots_npu = torch.zeros(max_r, dtype=torch.int64)
    runner._swa_pool = SimpleNamespace(
        slot_for_pos=lambda s, p: int(p % 64) + 1,
        slot_to_table=lambda s: np.zeros(bt_width, dtype=np.int32),
    )
    runner._comp_pool = SimpleNamespace(slot_for_pos=lambda s, p: 0)
    return runner, vg, dg


def test_ascend_dp1_uniform_and_ragged_stochastic_verify_graphs() -> None:
    torch = pytest.importorskip("torch")
    from xengine_worker.shm_bridge import STEP_FLAG_SAMPLING

    runner, vg, _ = _build_stub_ascend_runner(torch, width=6, max_seqs=4)
    drain_calls = []
    runner._drain_in_flight_npugraph = lambda: drain_calls.append(True)
    verify_calls: list[dict[str, object]] = []

    def _fake_verify_samp(*, plan, local_logits, num_seqs, q_start_np, total_tokens, parity):
        verify_calls.append(
            {
                "shape": tuple(local_logits.shape),
                "num_seqs": num_seqs,
                "total_tokens": total_tokens,
                "parity": parity,
                "row0_val": float(local_logits[0, 0]),
                "last_val": float(local_logits[-1, 0]),
            }
        )
        runner.out_tokens_npu[parity][:total_tokens, 0] = torch.arange(
            600, 600 + total_tokens, dtype=torch.int32
        )

    runner._apply_stochastic_verify_sampling = _fake_verify_samp

    # 1. Uniform stochastic verify (parity=0): 1 seq x 6 rows
    plan_u, hdr_u = _make_plan_and_header([6], flags=STEP_FLAG_SAMPLING)
    step_u = runner.launch(plan_u, hdr_u)
    assert step_u is not None
    assert vg.replay.call_count == 1
    assert len(drain_calls) == 1
    assert verify_calls[-1]["shape"] == (6, 16)
    assert runner.out_io_cpu_tokens[0][:6, 0].tolist() == [600, 601, 602, 603, 604, 605]

    # 2. Ragged stochastic verify (parity=1): [6, 3] -> 9 real rows in 2x6 bucket
    plan_r, hdr_r = _make_plan_and_header([6, 3], flags=STEP_FLAG_SAMPLING)
    step_r = runner.launch(plan_r, hdr_r)
    assert step_r is not None
    assert vg.replay.call_count == 2
    assert len(drain_calls) == 2
    assert verify_calls[-1]["shape"] == (9, 16)
    assert verify_calls[-1]["parity"] == 1
    # Compacted out_tokens_npu[1][:9] must NOT be overwritten by out_tokens_npu[0].index_select
    assert runner.out_io_cpu_tokens[1][:9, 0].tolist() == list(range(600, 609))
    assert step_r.spec_ctx is not None
    assert step_r.spec_ctx.main_x_out is not None
    assert tuple(step_r.spec_ctx.main_x_out.shape) == (9, 8)


def test_ascend_dp1_eager_stochastic_verify_and_penalty_guard() -> None:
    torch = pytest.importorskip("torch")
    from xengine_worker.shm_bridge import STEP_FLAG_PENALTY, STEP_FLAG_SAMPLING

    runner, vg, _ = _build_stub_ascend_runner(torch, width=6, max_seqs=4)
    runner._drain_in_flight_npugraph = MagicMock()
    runner._forward_backbone = lambda **kw: torch.zeros((kw["rows"], 8), dtype=torch.bfloat16)
    runner._compute_lm_head = lambda h, out: torch.zeros((int(h.shape[0]), 16), dtype=torch.bfloat16)
    verify_calls = []
    runner._apply_stochastic_verify_sampling = lambda **kw: verify_calls.append(kw)

    # Eager fallback when verify_graphs_by_tier is empty must still route to verify sampler
    runner.verify_graphs_by_tier = {}
    plan, hdr = _make_plan_and_header([6, 6], flags=STEP_FLAG_SAMPLING)
    runner.launch(plan, hdr)
    assert len(verify_calls) == 1
    assert verify_calls[0]["num_seqs"] == 2
    assert verify_calls[0]["total_tokens"] == 12

    # Penalty flag must bypass verify graph even when verify graphs exist
    runner.verify_graphs_by_tier = {(512, 1): vg}
    plan_p, hdr_p = _make_plan_and_header([6], flags=STEP_FLAG_SAMPLING | STEP_FLAG_PENALTY)
    runner._gather_tp_logits_for_sampler = lambda x: x
    decode_samp = MagicMock()
    import xengine_worker.models.deepseek_v41_ascend as ascend_mod

    orig_fn = ascend_mod.stage_and_sample_stochastic_logits
    ascend_mod.stage_and_sample_stochastic_logits = decode_samp
    try:
        runner.launch(plan_p, hdr_p)
    finally:
        ascend_mod.stage_and_sample_stochastic_logits = orig_fn
    assert vg.replay.call_count == 0
    assert decode_samp.call_count == 1


def test_ascend_dp2_stochastic_verify_post_logits_ragged_and_idle_dp_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    import xengine_worker.sampler as sampler_mod

    runner, _, _ = _build_stub_ascend_runner(torch, width=6, max_seqs=4, dp_size=2)
    captured: dict[str, object] = {}

    def _fake_sample_tp8_logits(logits, **kwargs):
        captured["temps"] = kwargs["temperatures"].clone()
        captured["seeds"] = kwargs["rng_seeds"].clone()
        n = int(logits.shape[0])
        return (
            torch.arange(300, 300 + n, dtype=torch.int32),
            torch.full((n,), -0.25, dtype=torch.float32),
            torch.arange(400, 400 + n, dtype=torch.int32),
            torch.full((n,), -1.25, dtype=torch.float32),
        )

    monkeypatch.setattr(sampler_mod, "sample_tp8_logits", _fake_sample_tp8_logits)
    ag_calls: list[tuple[int, int]] = []
    runner._dp_allgather_top2 = lambda stride, parity: ag_calls.append((stride, parity))

    plan = SimpleNamespace(
        temperatures=lambda n: np.array([0.6, 0.8, 0.4], dtype=np.float32)[:n],
        top_p=lambda n: np.array([0.95, 0.9, 0.85], dtype=np.float32)[:n],
        top_k=lambda n: np.array([40, 20, 10], dtype=np.int32)[:n],
        rng_seeds=lambda n: np.array([111, 222, 333], dtype=np.int64)[:n],
    )
    q_lens = np.array([6, 6, 3], dtype=np.int32)
    # DP0 owns global seqs [0, 2] with lens [6, 3] scattered at padded grid [0..5, 6..8] in stride=12
    pad_idx = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8], dtype=torch.int64)
    runner._sample_dp2_stochastic_verify_post_logits(
        plan=plan,
        logits=runner.logits_buf,
        dp_stride=12,
        parity=1,
        num_seqs=3,
        local_seq_idxs=[0, 2],
        q_lens=q_lens,
        local_rows=9,
        ragged_pad_idx_t=pad_idx,
    )
    assert captured["temps"].tolist() == pytest.approx([0.6] * 6 + [0.4] * 3)
    seeds = captured["seeds"].tolist()
    assert seeds[0] == 111 and seeds[6] == 333
    assert len(set(seeds[:6])) == 6 and len(set(seeds[6:9])) == 3
    assert runner.dp_out_tokens_local[1][:9, 0].tolist() == list(range(300, 309))
    assert runner.dp_out_packed_local[1][:9, 0].tolist() == list(range(300, 309))
    assert ag_calls[-1] == (12, 1)

    # Idle DP1 rank (local_rows=0) must still participate in _dp_allgather_top2 without error
    runner._sample_dp2_stochastic_verify_post_logits(
        plan=plan,
        logits=runner.logits_buf,
        dp_stride=12,
        parity=1,
        num_seqs=1,
        local_seq_idxs=[],
        q_lens=np.array([6], dtype=np.int32),
        local_rows=0,
        ragged_pad_idx_t=None,
    )
    assert ag_calls[-1] == (12, 1)
