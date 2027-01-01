# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Deterministic unit tests for cross-node Shared L2 KV (`shared_l2.py`)."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest


def test_shared_l2_module_has_zero_vllm_imports() -> None:
    path = Path(__file__).resolve().parents[1] / "xengine_worker" / "shared_l2.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    offenders: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "vllm" or alias.name.startswith("vllm."):
                    offenders.append(f"{path.name}:L{node.lineno}: import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "vllm" or mod.startswith("vllm."):
                offenders.append(f"{path.name}:L{node.lineno}: from {mod} import ...")
    assert not offenders, (
        "[SHARED-L2-NO-VLLM] shared_l2.py must never import vllm | "
        "why: Shared L2 client must stay standalone across all backends | "
        f"Fix: remove {offenders}"
    )


def test_shared_l2_put_and_remote_pull_exact_roundtrip(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    import numpy as np

    from xengine_worker.shared_l2 import (
        KV_TRANSFER_DIR_L2_PULL,
        KV_TRANSFER_DIR_L2_PUT,
        SharedL2Config,
        SharedL2KvClient,
    )

    cfg = SharedL2Config(
        backend="file_mock",
        master_addr=str(tmp_path / "l2_pool"),
        model_key="dsv41:b128:mla_noswa",
        local_buffer_mb=64,
    )
    # Two simulated nodes with 2 KV buffers each (MLA latent + Indexer K), 8 HBM pages.
    torch.manual_seed(7)
    node_a_mla = torch.randn((8, 16, 32), dtype=torch.bfloat16)
    node_a_idx = torch.randn((8, 16, 8), dtype=torch.bfloat16)
    node_b_mla = torch.zeros_like(node_a_mla)
    node_b_idx = torch.zeros_like(node_a_idx)

    client_a = SharedL2KvClient(
        [node_a_mla, node_a_idx],
        total_hbm_blocks=8,
        device=torch.device("cpu"),
        rank=0,
        world_size=1,
        config=cfg,
    )
    client_b = SharedL2KvClient(
        [node_b_mla, node_b_idx],
        total_hbm_blocks=8,
        device=torch.device("cpu"),
        rank=0,
        world_size=1,
        config=cfg,
    )
    try:
        # Node A asynchronously publishes pages 1, 2, 3 via manifest op.
        put_manifest = tmp_path / "put.json"
        put_manifest.write_text(
            json.dumps({"op": "put", "keys": ["aaaa0001", "aaaa0002", "aaaa0003"]}),
            encoding="utf-8",
        )
        enqueued = client_a.execute_manifest_op(
            np.array([1, 2, 3], dtype=np.int32),
            KV_TRANSFER_DIR_L2_PUT,
            3,
            str(put_manifest),
        )
        assert enqueued == 3
        client_a.flush_puts()
        assert client_a.put_blocks == 3

        # Node B probes 4 keys where key #4 is missing -> pulls exact contiguous prefix of 3 pages.
        pull_manifest = tmp_path / "pull.json"
        pull_manifest.write_text(
            json.dumps(
                {
                    "op": "pull",
                    "hbm_matched_blocks": 0,
                    "swa_skip_replay_blocks": 1,
                    "keys": ["aaaa0001", "aaaa0002", "aaaa0003", "missing04"],
                }
            ),
            encoding="utf-8",
        )
        pulled = client_b.execute_manifest_op(
            np.array([4, 5, 6, 7], dtype=np.int32),
            KV_TRANSFER_DIR_L2_PULL,
            4,
            str(pull_manifest),
        )
        assert pulled == 3
        assert torch.equal(node_b_mla[4], node_a_mla[1])
        assert torch.equal(node_b_mla[5], node_a_mla[2])
        assert torch.equal(node_b_mla[6], node_a_mla[3])
        assert torch.equal(node_b_idx[4], node_a_idx[1])
        assert torch.equal(node_b_idx[5], node_a_idx[2])
        assert torch.equal(node_b_idx[6], node_a_idx[3])
        assert torch.equal(node_b_mla[7], torch.zeros_like(node_b_mla[7]))

        # SWA-skip guard: only 1 matching block with hbm_matched=0 and swa_skip_replay=1 -> 0 pull.
        short_manifest = tmp_path / "pull_short.json"
        short_manifest.write_text(
            json.dumps(
                {
                    "op": "pull",
                    "hbm_matched_blocks": 0,
                    "swa_skip_replay_blocks": 1,
                    "keys": ["aaaa0001", "missing02"],
                }
            ),
            encoding="utf-8",
        )
        assert (
            client_b.execute_manifest_op(
                np.array([0, 1], dtype=np.int32),
                KV_TRANSFER_DIR_L2_PULL,
                2,
                str(short_manifest),
            )
            == 0
        )
    finally:
        client_a.close()
        client_b.close()


def test_shared_l2_rejects_removed_nebula_kv_backend() -> None:
    """Verify legacy NebulaKvL2Backend (`nebula_kv` / `nebula`) has been removed."""
    torch = pytest.importorskip("torch")
    import xengine_worker.shared_l2 as shared_l2
    from xengine_worker.shared_l2 import SharedL2Config, SharedL2KvClient

    assert not hasattr(shared_l2, "NebulaKvL2Backend")

    buf = torch.zeros((4, 8, 8), dtype=torch.bfloat16)
    for backend in ("nebula_kv", "nebula"):
        cfg = SharedL2Config(
            backend=backend,
            master_addr="http://127.0.0.1:9000",
            model_key="dsv41",
        )
        with pytest.raises(ValueError, match="Unsupported shared_l2 backend"):
            SharedL2KvClient(
                [buf],
                total_hbm_blocks=4,
                device=torch.device("cpu"),
                rank=0,
                world_size=1,
                config=cfg,
            )


@pytest.mark.parametrize(
    "chunks", [(129,), (1, 1), (1,)], ids=["multi-chunk", "consecutive", "close"]
)
def test_cuda_pull_stage_lifetime(tmp_path: Path, chunks: tuple[int, ...]) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from xengine_worker.shared_l2 import FileMockL2Backend, SharedL2Config, SharedL2KvClient

    backend = FileMockL2Backend(tmp_path)
    count = sum(chunks)
    device = torch.device("cuda")
    dst = torch.zeros((count, 32), dtype=torch.uint8, device=device)
    client = SharedL2KvClient(
        [dst],
        total_hbm_blocks=count,
        device=device,
        rank=0,
        world_size=1,
        config=SharedL2Config(),
        backend=backend,
    )
    keys = [str(i) for i in range(count)]
    try:
        for i, key in enumerate(keys):
            backend._path_for(client._full_key(key)).write_bytes(bytes([i + 1]) * 32)
        # Keep H2D behind outstanding work while the host issues the next pull.
        torch.cuda._sleep(80_000_000)
        start = 0
        for size in chunks:
            end = start + size
            assert client.pull_prefix_into_hbm(range(start, end), keys[start:end]) == size
            start = end
    finally:
        client.close()
    # A released registration may immediately be reused by the host.
    if chunks == (1,):
        client._pull_stage.fill_(0)
    expected = torch.arange(1, count + 1, dtype=torch.uint8).view(-1, 1).expand(-1, 32)
    assert torch.equal(dst.cpu(), expected)


def test_xcache_missing_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    torch = pytest.importorskip("torch")
    from xengine_worker.shared_l2 import SharedL2Config, SharedL2KvClient

    monkeypatch.setitem(sys.modules, "xcache", None)
    with pytest.raises(RuntimeError, match="xcache-l2"):
        SharedL2KvClient(
            [torch.zeros((2, 8))],
            total_hbm_blocks=2,
            device=torch.device("cpu"),
            rank=0,
            world_size=1,
            config=SharedL2Config(backend="xcache", segment_mb=1),
        )


@pytest.mark.parametrize("device_name", ["cpu", "cuda"])
def test_xcache_local_pool_roundtrip_and_republish(device_name: str) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("xcache")
    if device_name == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    from xengine_worker.shared_l2 import SharedL2Config, SharedL2KvClient

    # One MiB holds two pages, each composed of two differently typed layers.
    device = torch.device(device_name)
    layers = [
        torch.zeros((3, 262144), dtype=torch.uint8, device=device),
        torch.zeros((3, 65536), dtype=torch.float32, device=device),
    ]
    client = SharedL2KvClient(
        layers,
        total_hbm_blocks=3,
        device=device,
        rank=0,
        world_size=1,
        config=SharedL2Config(backend="xcache", segment_mb=1, local_buffer_mb=64),
    )
    try:
        assert client.bytes_per_block == 524288
        for i, layer in enumerate(layers):
            layer[0].fill_(i + 1)
            layer[1].fill_(i + 2)
        if device_name == "cuda":
            with torch.cuda.stream(client._copy_stream):
                torch.cuda._sleep(80_000_000)
        assert client.enqueue_put([0, 1], ["a", "b"]) == 2
        for layer in layers:
            layer.zero_()
        client.flush_puts()
        assert client.pull_prefix_into_hbm([2, 1], ["a", "absent"]) == 1
        for i, layer in enumerate(layers):
            assert torch.all(layer[2] == i + 1)
            assert torch.all(layer[1] == 0)
        assert client.enqueue_put([2], ["c"]) == 1
        client.flush_puts()
        assert client.pull_prefix_into_hbm([0], ["b"]) == 0
        assert client.enqueue_put([2], ["b"]) == 1
        client.flush_puts()
        assert client.pull_prefix_into_hbm([0], ["b"]) == 1
        for i, layer in enumerate(layers):
            assert torch.all(layer[0] == i + 1)
    finally:
        client.close()


@pytest.mark.parametrize("free_slots", [0, 1])
def test_shared_l2_put_receipt_tracks_admitted_prefix(tmp_path: Path, free_slots: int) -> None:
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("requires SM120 runner")
    import numpy as np

    from xengine_worker.models.deepseek_v41_sm120 import DeepSeekV41Sm120StepRunner
    from xengine_worker.shared_l2 import KV_TRANSFER_DIR_L2_PUT, SharedL2Config, SharedL2KvClient

    client = SharedL2KvClient(
        [torch.ones((2, 32), device="cuda")],
        total_hbm_blocks=2,
        device=torch.device("cuda"),
        rank=0,
        world_size=1,
        config=SharedL2Config(backend="file_mock", master_addr=str(tmp_path)),
    )
    manifest = tmp_path / "put.json"
    manifest.write_text(json.dumps({"keys": ["a", "b"]}), encoding="utf-8")
    runner = SimpleNamespace(
        shared_l2_client=client,
        is_result_rank=True,
        start_events=[torch.cuda.Event(enable_timing=True)],
        end_events=[torch.cuda.Event(enable_timing=True)],
    )
    plan = SimpleNamespace(
        token_ids=lambda n: np.arange(n),
        positions=lambda n: np.zeros(n),
        req_slot_ids=lambda n: np.full(n, KV_TRANSFER_DIR_L2_PUT),
        mm_manifest_path=lambda n: str(manifest),
    )
    header = SimpleNamespace(num_seqs=2, encoder_graph_bucket=len(str(manifest)))
    try:
        while client._free_put_slots.qsize() > free_slots:
            client._free_put_slots.get_nowait()
        _, outputs = DeepSeekV41Sm120StepRunner.execute_kv_transfer(runner, plan, header)
        assert len(outputs) == 1
        assert outputs[0].accepted_token == free_slots
        client.flush_puts()
        assert client.put_blocks == free_slots
        assert client.dropped_put_blocks == 2 - free_slots
    finally:
        client.close()


def test_close_keeps_registration_until_writer_drains(tmp_path, monkeypatch):
    import threading

    torch = pytest.importorskip("torch")
    from xengine_worker.shared_l2 import FileMockL2Backend, SharedL2Config, SharedL2KvClient

    started = threading.Event()
    resume = threading.Event()

    class SlowBackend(FileMockL2Backend):
        def put_batch_from_ptrs(self, keys, ptrs, sizes):
            started.set()
            if not resume.wait(timeout=10):
                raise TimeoutError("writer never released")
            return super().put_batch_from_ptrs(keys, ptrs, sizes)

    backend = SlowBackend(tmp_path)
    client = SharedL2KvClient(
        [torch.ones((1, 8), dtype=torch.uint8)],
        total_hbm_blocks=1, device=torch.device("cpu"), rank=0, world_size=1,
        config=SharedL2Config(), backend=backend,
    )
    try:
        assert client.enqueue_put([0], ["a"]) == 1
        assert started.wait(timeout=5)
        with monkeypatch.context() as ctx:
            ctx.setattr(client._writer_thread, "join", lambda timeout: None)
            client.close()
        assert not backend._closed
        with pytest.raises(RuntimeError, match="closed"):
            client.enqueue_put([0], ["b"])
        with pytest.raises(RuntimeError, match="closed"):
            client.pull_prefix_into_hbm([0], ["a"])
    finally:
        resume.set()
        writer = client._writer_thread
        if writer is not None:
            writer.join(timeout=5)
    assert backend._closed
    client.close()
    assert client.put_blocks == 1
    assert client._put_queue.empty()
    assert backend._path_for(client._full_key("a")).read_bytes() == bytes([1]) * 8



def test_multitenant_manifest_isolation_and_fail_closed_default_namespace(tmp_path):
    import json

    import numpy as np

    torch = pytest.importorskip("torch")
    from xengine_worker.shared_l2 import (
        FileMockL2Backend,
        KV_TRANSFER_DIR_L2_PULL,
        KV_TRANSFER_DIR_L2_PUT,
        SharedL2Config,
        SharedL2KvClient,
    )

    backend = FileMockL2Backend(tmp_path)
    layer = torch.zeros((4, 8), dtype=torch.uint8)
    layer[0].fill_(11)
    layer[1].fill_(22)
    client = SharedL2KvClient(
        [layer],
        total_hbm_blocks=4,
        device=torch.device("cpu"),
        rank=0,
        world_size=1,
        config=SharedL2Config(model_key="ds41", multi_tenant=True),
        backend=backend,
    )
    try:
        # Fail closed when namespaces are omitted, include default namespace 0, or have non-int types.
        with pytest.raises(ValueError, match="explicit non-zero namespaces"):
            client.enqueue_put([0], ["samekey"])
        with pytest.raises(ValueError, match="default namespace 0"):
            client.enqueue_put([0], ["samekey"], namespaces=[0])
        with pytest.raises(ValueError, match="default namespace 0"):
            client.pull_prefix_into_hbm([2], ["samekey"], namespaces=[0])
        for bad_ns in ([True], [False], [1.5], ["11"], [None]):
            with pytest.raises(ValueError, match="must be an int"):
                client.enqueue_put([0], ["samekey"], namespaces=bad_ns)
            with pytest.raises(ValueError, match="must be an int"):
                client.pull_prefix_into_hbm([2], ["samekey"], namespaces=bad_ns)

        # Mixed-tenant single put manifest isolates identical keys across namespaces 101 and 202.
        put_manifest = tmp_path / "put.json"
        put_manifest.write_text(
            json.dumps({"op": "put", "keys": ["samekey", "samekey"], "namespaces": [101, 202]}),
            encoding="utf-8",
        )
        assert (
            client.execute_manifest_op(
                np.array([0, 1], dtype=np.int32), KV_TRANSFER_DIR_L2_PUT, 2, str(put_manifest)
            )
            == 2
        )
        client.flush_puts()

        # Pulling for namespace 303 misses; 101 and 202 recover their distinct payloads.
        for ns, expected in [(303, 0), (101, 11), (202, 22)]:
            pull_manifest = tmp_path / f"pull_{ns}.json"
            pull_manifest.write_text(
                json.dumps({"op": "pull", "keys": ["samekey"], "namespaces": [ns]}),
                encoding="utf-8",
            )
            dst_page = 2 if ns != 202 else 3
            layer[dst_page].zero_()
            got = client.execute_manifest_op(
                np.array([dst_page], dtype=np.int32),
                KV_TRANSFER_DIR_L2_PULL,
                1,
                str(pull_manifest),
            )
            if expected == 0:
                assert got == 0
                assert torch.all(layer[dst_page] == 0)
            else:
                assert got == 1
                assert torch.all(layer[dst_page] == expected)
    finally:
        client.close()


def test_multitenant_xcache_scoped_backend_integration():
    torch = pytest.importorskip("torch")
    xcache = pytest.importorskip("xcache")
    if not hasattr(xcache.DramPool, "scoped_backend"):
        pytest.skip("requires xcache-l2 with DramPool.scoped_backend")

    from xengine_worker.shared_l2 import SharedL2Config, SharedL2KvClient

    pool = xcache.DramPool(capacity_bytes=64, block_bytes=8)
    layer = torch.zeros((4, 8), dtype=torch.uint8)
    layer[0].fill_(7)
    layer[1].fill_(9)

    # Multi-tenant client rejects an allow_default_namespace=True scoped backend fail-closed.
    with pytest.raises(ValueError, match="allow_default_namespace=False"):
        SharedL2KvClient(
            [layer],
            total_hbm_blocks=4,
            device=torch.device("cpu"),
            rank=0,
            world_size=1,
            config=SharedL2Config(backend="xcache", multi_tenant=True),
            backend=pool.scoped_backend(allow_default_namespace=True),
        )

    scoped = pool.scoped_backend(allow_default_namespace=False)
    client = SharedL2KvClient(
        [layer],
        total_hbm_blocks=4,
        device=torch.device("cpu"),
        rank=0,
        world_size=1,
        config=SharedL2Config(backend="xcache", multi_tenant=True),
        backend=scoped,
    )
    try:
        assert client.enqueue_put([0, 1], ["k", "k"], namespaces=[11, 22]) == 2
        client.flush_puts()
        assert (pool.used_blocks(11), pool.used_blocks(22), pool.used_blocks(0)) == (1, 1, 0)
        assert client.pull_prefix_into_hbm([2], ["k"], namespaces=[33]) == 0
        assert client.pull_prefix_into_hbm([2], ["k"], namespaces=[11]) == 1
        assert client.pull_prefix_into_hbm([3], ["k"], namespaces=[22]) == 1
        assert torch.all(layer[2] == 7)
        assert torch.all(layer[3] == 9)
    finally:
        client.close()


def test_multitenant_non_owner_rank_validates_namespaces_before_broadcast():
    torch = pytest.importorskip("torch")
    from xengine_worker.shared_l2 import SharedL2Config, SharedL2KvClient

    layer = torch.zeros((2, 8), dtype=torch.uint8)
    non_owner = SharedL2KvClient(
        [layer],
        total_hbm_blocks=2,
        device=torch.device("cpu"),
        rank=1,
        world_size=2,
        kv_replicated_across_tp=True,
        config=SharedL2Config(backend="xcache", multi_tenant=True),
    )
    try:
        assert not non_owner.is_l2_owner
        for bad in (None, [0], [True], [1.25], ["9"]):
            with pytest.raises(ValueError):
                non_owner.enqueue_put([0], ["k"], namespaces=bad)
            with pytest.raises(ValueError):
                non_owner.pull_prefix_into_hbm([0], ["k"], namespaces=bad)
        # Valid non-zero namespace passes validation cleanly on non-owner rank.
        assert non_owner.enqueue_put([0], ["k"], namespaces=[55]) == 0
        assert non_owner.pull_prefix_into_hbm([0], ["k"], namespaces=[55]) == 0
    finally:
        non_owner.close()
