# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Regression tests for Ascend CANN 9.3.0 chunk-GDN guard and WY/AOT decoupling."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from xengine_worker.ascend_config import chunk_gdn_supported
from xengine_worker.models._qwen4_common import plan_qwen4_wy_prefill_groups


def test_chunk_gdn_supported_guards_ascend950_and_cann_930() -> None:
    """CANN 9.3.0 segfaults inside aclnnChunkGatedDeltaRule on both Ascend 950 and 910C."""
    assert chunk_gdn_supported("Ascend950PR_957c") is False
    assert chunk_gdn_supported("Ascend950PR_957c", cann_version="8.5.0") is False
    assert chunk_gdn_supported("Ascend910_9392") is True
    assert chunk_gdn_supported("Ascend910_9392", cann_version="9.3.0.P257") is False
    assert chunk_gdn_supported("Ascend910_9392", cann_version="9.3.0.P253") is False
    assert chunk_gdn_supported("Ascend910_9392", cann_version="9.3.0-beta.1") is False
    assert chunk_gdn_supported("Ascend910_9392", cann_version="cann-9.3.0") is False
    assert chunk_gdn_supported("Ascend910_9392", cann_version="8.5.0") is True
    assert chunk_gdn_supported("Ascend910_9392", cann_version="9.3.1") is True
    assert chunk_gdn_supported("Ascend910_9392", cann_version="9.3.10") is True


def test_wy_prefill_groups_isolate_sequences_when_multi_seq_disabled() -> None:
    """Cube WY without keep_mask must place each sequence in its own WY group."""
    batched = plan_qwen4_wy_prefill_groups(
        [0, 1, 2],
        [128, 256, 64],
        [0, 0, 0],
        graph_ks=(1, 2, 4, 8),
        chunk_tokens=128,
        allow_multi_seq=True,
    )
    assert len(batched) == 1
    assert batched[0][7] == [0, 1, 2]

    isolated = plan_qwen4_wy_prefill_groups(
        [0, 1, 2],
        [128, 256, 64],
        [0, 0, 0],
        graph_ks=(1, 2, 4, 8),
        chunk_tokens=128,
        allow_multi_seq=False,
    )
    assert len(isolated) == 3
    assert [g[7] for g in isolated] == [[0], [1], [2]]
    assert [g[0] for g in isolated] == [1, 2, 1]


def test_qwen4_ascend_runner_wires_cann_version_and_wy_isolation() -> None:
    """Static wiring contract: CANN version guard, WY multi-seq isolation, and APC decoupling."""
    worker_root = Path(__file__).resolve().parents[1] / "xengine_worker"
    init_src = (worker_root / "models" / "_qwen4_ascend" / "init_alloc.py").read_text(
        encoding="utf-8"
    )
    backbone_src = (worker_root / "models" / "_qwen4_ascend" / "backbone.py").read_text(
        encoding="utf-8"
    )
    gdn_src = (
        worker_root / "kernels_ascend" / "qwen4_ascend_ops" / "gdn_prefill.py"
    ).read_text(encoding="utf-8")

    assert "chunk_gdn_supported(\n            self._soc_version, cann_version=self._cann_version" in init_src
    assert "allow_cann_chunk_gdn=self.has_chunk_gdn" in backbone_src
    assert "allow_multi_seq=cache.enable_batched_multi_seq" in gdn_src


def test_qwen4_gdn_chunk_prefill_cann_disabled_never_calls_cann_chunk_gdn() -> None:
    """When allow_cann_chunk_gdn=False, APC mixed WY+AOT and APC-off paths bypass torch_npu."""
    torch = pytest.importorskip("torch")
    from xengine_worker.kernels_ascend.qwen4_ascend_ops import qwen4_gdn_chunk_prefill_npu

    n_k, n_v = 2, 4
    conv_dim = (2 * n_k + n_v) * 128
    proj_dim = conv_dim + n_v * 128 + 2 * n_v
    total_t = 160
    qkv_conv = torch.zeros((total_t, conv_dim), dtype=torch.bfloat16)
    qkvzba = torch.zeros((total_t, proj_dim), dtype=torch.bfloat16)
    a_log = torch.zeros((n_v,), dtype=torch.float32)
    dt_bias = torch.zeros((n_v,), dtype=torch.float32)
    norm_w = torch.ones((128,), dtype=torch.float32)

    aot_calls: list[tuple[int, int, list[int], float]] = []
    wy_replays: list[int] = []

    class _FakeGraph:
        def __init__(self, k: int, s_out: torch.Tensor) -> None:
            self._k = k
            self._s_out = s_out

        def replay(self) -> None:
            wy_replays.append(self._k)
            self._s_out[0].fill_(7.0)

    class _FakeOps:
        def gdn_wy_pack_from_conv(self, *_args: object, **_kwargs: object) -> None:
            return None

        def gdn_wy_unpack_add_rmsnorm_gated(
            self,
            _y1: object,
            _y2: object,
            _qkvzba: object,
            _nw: object,
            out: torch.Tensor,
            **_kw: object,
        ) -> None:
            out.fill_(1.0)

        def gdn_delta_recurrence_gated_norm(
            self,
            qkv_c: torch.Tensor,
            _qkvzba: torch.Tensor,
            ssm_states: torch.Tensor,
            _a_log: torch.Tensor,
            _dt_bias: torch.Tensor,
            _norm_w: torch.Tensor,
            out: torch.Tensor,
            _qsl: torch.Tensor,
            req_slots: torch.Tensor,
            positions: torch.Tensor,
            **_kw: object,
        ) -> torch.Tensor:
            slot = int(req_slots[0].item())
            in_val = float(ssm_states[slot, 0, 0, 0].item())
            aot_calls.append((slot, int(qkv_c.shape[0]), positions.tolist(), in_val))
            out.fill_(2.0)
            ssm_states[slot].fill_(in_val + 3.0)
            return out

    ops: Any = _FakeOps()

    # 1. Mixed WY (Cube scan, graph_k=1) + eager tail segment must hand off state 7.0 -> AOT -> 10.0.
    ssm = torch.zeros((4, n_v, 128, 128), dtype=torch.float32)
    apc_saved = torch.zeros((4, n_v, 128, 128), dtype=torch.float32)
    s_in = torch.zeros((1, n_v, 128, 128), dtype=torch.bfloat16)
    s_out = torch.zeros((1, n_v, 128, 128), dtype=torch.bfloat16)
    cache: Any = SimpleNamespace(
        use_wy_fused_io=True,
        use_wy_cube_scan=True,
        wy_chunk_keep_mask=None,
        wy_k_set={1},
        graphs={1: _FakeGraph(1, s_out)},
        s_in_buf=s_in,
        s_out_buf=s_out,
        wy_q_nk=None,
        wy_k_nk=None,
        wy_k_beta=None,
        wy_v_beta=None,
        wy_k_decay=None,
        wy_q_decay=None,
        wy_g_cum=None,
        wy_beta=None,
        wy_g_last_exp=None,
        wy_g_diag16=None,
        wy_y1=None,
        wy_y2=None,
    )
    segs = [
        (
            2,
            0,
            [
                (0, 128, 1, torch.tensor([128], dtype=torch.int32)),
                (128, 160, 3, torch.tensor([32], dtype=torch.int32)),
            ],
        )
    ]
    chunk_plans = [[("wy", 0, 1, 1, 1, 1, None), ("eager", 1, 1, 0, 0, -1, None)]]
    out = qwen4_gdn_chunk_prefill_npu(
        ops,
        qkv_conv,
        qkvzba,
        ssm,
        a_log,
        dt_bias,
        norm_w,
        req_slots_list=[2],
        q_lens_list=[160],
        start_pos_list=[0],
        n_k=n_k,
        n_v=n_v,
        conv_dim=conv_dim,
        apc_gdn_segments=segs,
        apc_save_ssm_states=apc_saved,
        apc_gdn_graph_cache=cache,
        apc_gdn_chunk_plans=chunk_plans,
        apc_gdn_all_wy=False,
        allow_cann_chunk_gdn=False,
    )
    assert wy_replays == [1]
    assert len(aot_calls) == 1
    assert aot_calls[0][0] == 2
    assert aot_calls[0][1] == 32
    assert aot_calls[0][2][0] == 128
    assert aot_calls[0][3] == 7.0
    assert float(apc_saved[1, 0, 0, 0].item()) == 7.0
    assert float(apc_saved[3, 0, 0, 0].item()) == 10.0
    assert float(ssm[2, 0, 0, 0].item()) == 10.0
    assert float(out[0, 0].item()) == 1.0
    assert float(out[128, 0].item()) == 2.0

    # 2. Pure AOT APC-off path (apc_gdn_segments=None) also avoids torch_npu.
    aot_calls.clear()
    ssm2 = torch.zeros((4, n_v, 128, 128), dtype=torch.float32)
    out2 = qwen4_gdn_chunk_prefill_npu(
        ops,
        qkv_conv[:96],
        qkvzba[:96],
        ssm2,
        a_log,
        dt_bias,
        norm_w,
        req_slots_list=[1],
        q_lens_list=[96],
        start_pos_list=[16],
        n_k=n_k,
        n_v=n_v,
        conv_dim=conv_dim,
        allow_cann_chunk_gdn=False,
    )
    assert len(aot_calls) == 1
    assert aot_calls[0][:2] == (1, 96)
    assert aot_calls[0][2][0] == 16
    assert float(out2[0, 0].item()) == 2.0
