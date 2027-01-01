# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Unit tests for Issue #106 P0-A: support matrix, startup diagnostics, and vLLM compat."""

from __future__ import annotations

import json
from pathlib import Path
import struct
import pytest

from xengine_worker.capabilities import (
    CAPABILITY_MATRIX,
    UnsupportedCombinationError,
    _main as capabilities_main,
    _weight_footprint_warnings,
    estimate_weight_bytes,
    estimate_weight_footprint,
    inspect_model_config,
    lookup_capability,
    render_support_matrix_markdown,
    run_startup_diagnostics,
)
from xengine_worker.env_config import WorkerRuntimeConfig
from xengine_worker.models import SUPPORTED_MODEL_BACKENDS, resolve_step_runner_spec


def test_supported_model_backends_matches_capability_matrix() -> None:
    expected = {
        (cap.backend, mt): cap.runner_class
        for cap in CAPABILITY_MATRIX
        for mt in cap.model_types
    }
    assert SUPPORTED_MODEL_BACKENDS == expected
    assert all(not cap.requires_vllm for cap in CAPABILITY_MATRIX)
    assert lookup_capability("sm120", "deepseek_v41").requires_vllm is False
    assert lookup_capability("sm120", "deepseek_v41").runner_class == "DeepSeekV41Sm120StepRunner"
    assert lookup_capability("sm120", "qwen35_moe").requires_vllm is False
    assert lookup_capability("sm120", "qwen4_moe").requires_vllm is False
    assert lookup_capability("sm120", "qwen4_moe").runner_class == "Qwen4StepRunner"
    assert lookup_capability("sm120", "qwen4_moe").supported_world_sizes == (1, 2, 4, 8)
    assert lookup_capability("sail", "deepseek_v41").requires_vllm is False
    assert lookup_capability("sail", "qwen4_exp").requires_vllm is False


def test_resolve_step_runner_explicitly_rejects_unverified_model_types() -> None:
    sm120_cfg = WorkerRuntimeConfig.from_env({"XENGINE_BACKEND": "sm120"})
    sail_cfg = WorkerRuntimeConfig.from_env({"XENGINE_BACKEND": "sail"})

    # Previously sm120 silently fell back to Qwen35MoeStepRunner for unknown models.
    with pytest.raises(UnsupportedCombinationError, match="unsupported"):
        resolve_step_runner_spec("llama", sm120_cfg)
    spec = resolve_step_runner_spec("qwen4_exp", sm120_cfg)
    assert spec[1] == "Qwen4StepRunner"
    with pytest.raises(UnsupportedCombinationError, match="unsupported"):
        resolve_step_runner_spec("qwen35_moe", sail_cfg)


def test_startup_diagnostics_validates_config_topology_and_vllm_requirement(
    tmp_path: Path,
) -> None:
    # 1. Standalone vLLM-free runner passes preflight cleanly even without vllm installed.
    qwen_dir = tmp_path / "qwen35"
    qwen_dir.mkdir()
    (qwen_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5_moe_text",
                "torch_dtype": "bfloat16",
                "num_hidden_layers": 40,
                "vocab_size": 152064,
            }
        ),
        encoding="utf-8",
    )
    (qwen_dir / "tokenizer.json").write_text("{}", encoding="utf-8")

    meta = inspect_model_config(qwen_dir)
    assert meta["model_type"] == "qwen3_5_moe_text"
    assert meta["precision"] == "bf16"
    assert meta["has_tokenizer_json"] is True

    diag_ok = run_startup_diagnostics(
        model_dir=qwen_dir,
        backend="sm120",
        world_size=8,
        pp_size=1,
        spec_method="mtp",
        device_capability=(12, 0),
        num_kv_pages=2048,
        max_pages_per_seq=256,
        page_block_tokens=16,
    )
    assert diag_ok.ok, diag_ok.format_report()
    assert diag_ok.runner_class == "Qwen35MoeStepRunner"
    assert "status=PASS" in diag_ok.format_report()
    assert "max_ctx=4096" in diag_ok.format_report()

    # 1b. Unsupported TP=4 on Qwen3.5 SM120 is explicitly rejected (runner requires TP=8).
    diag_bad_tp4 = run_startup_diagnostics(
        model_type="qwen35_moe",
        backend="sm120",
        world_size=4,
        pp_size=1,
    )
    assert not diag_bad_tp4.ok
    assert any("world_size=4" in err for err in diag_bad_tp4.errors)
    assert (
        capabilities_main(
            [
                "--model-type",
                "qwen35_moe",
                "--backend",
                "sm120",
                "--world-size",
                "4",
                "--pp-size",
                "1",
            ]
        )
        == 1
    )

    # 1c. Unsupported page_block_tokens on Qwen3.5 SM120 is explicitly rejected.
    diag_bad_block = run_startup_diagnostics(
        model_dir=qwen_dir,
        backend="sm120",
        world_size=8,
        pp_size=1,
        page_block_tokens=64,
    )
    assert not diag_bad_block.ok
    assert any("page_block_tokens=64" in err for err in diag_bad_block.errors)

    # 1d. DeepSeek-V4.1 SM120 requires world_size in (4, 8); world_size=1 or 2 must fail.
    for bad_ws in (1, 2):
        diag_dsv_ws = run_startup_diagnostics(
            model_type="deepseek_v41",
            backend="sm120",
            world_size=bad_ws,
            pp_size=1,
        )
        assert not diag_dsv_ws.ok
        assert any(f"world_size={bad_ws}" in err for err in diag_dsv_ws.errors)

    # 2. Unsupported PP=2 on Qwen3.5 SM120 is explicitly rejected.
    diag_bad_pp = run_startup_diagnostics(
        model_dir=qwen_dir,
        backend="sm120",
        world_size=8,
        pp_size=2,
        spec_method="none",
    )
    assert not diag_bad_pp.ok
    assert any("pp_size=2" in err for err in diag_bad_pp.errors)

    # 3. Unsupported spec_method on Qwen3.5 SM120 is explicitly rejected.
    diag_bad_spec = run_startup_diagnostics(
        model_dir=qwen_dir,
        backend="sm120",
        world_size=8,
        pp_size=1,
        spec_method="dspark",
    )
    assert not diag_bad_spec.ok
    assert any("spec_method='dspark'" in err for err in diag_bad_spec.errors)

    # 4. DeepSeek-V4.1 SM120 is now standalone (requires_vllm=False): passes preflight
    #    without vllm installed, and emits `vllm=not-required` without touching vllm.
    dsv_diag = run_startup_diagnostics(
        model_type="deepseek_v41",
        backend="sm120",
        world_size=8,
        pp_size=1,
        spec_method="dspark",
        page_block_tokens=128,
    )
    assert dsv_diag.ok, dsv_diag.format_report()
    assert dsv_diag.runner_class == "DeepSeekV41Sm120StepRunner"
    assert "vllm=not-required" in dsv_diag.format_report()

    # Unsupported PP=2 on native zero-vLLM SM120 DeepSeek-V4.1 is explicitly rejected.
    dsv_bad_pp = run_startup_diagnostics(
        model_type="deepseek_v41",
        backend="sm120",
        world_size=8,
        pp_size=2,
        spec_method="none",
    )
    assert not dsv_bad_pp.ok
    assert any("pp_size=2" in err for err in dsv_bad_pp.errors)

    # 5. CLI entrypoint returns 0 on valid standalone config and 1 on invalid combination.
    assert (
        capabilities_main(
            [
                "--model-dir",
                str(qwen_dir),
                "--backend",
                "sm120",
                "--world-size",
                "8",
                "--json",
            ]
        )
        == 0
    )
    assert (
        capabilities_main(
            [
                "--model-type",
                "unsupported_arch",
                "--backend",
                "sm120",
            ]
        )
        == 1
    )


def test_support_matrix_doc_matches_capability_matrix_and_runners() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    doc_path = repo_root / "docs" / "guides" / "support-matrix.md"
    doc_text = doc_path.read_text(encoding="utf-8")
    begin_marker = "<!-- BEGIN GENERATED SUPPORT MATRIX -->"
    end_marker = "<!-- END GENERATED SUPPORT MATRIX -->"
    assert begin_marker in doc_text and end_marker in doc_text
    section = doc_text.split(begin_marker, 1)[1].split(end_marker, 1)[0].strip()
    assert section == render_support_matrix_markdown().strip()

    # Guard APC / response_format claims for SAIL & Ascend qwen4_exp / qwen4_moe.
    q4 = lookup_capability("sail", "qwen4_exp")
    assert q4.supports_apc is True
    assert q4.supports_response_format is True
    assert q4.supported_world_sizes == (2, 4, 8)
    assert q4.supports_multimodal == ("image", "video")
    q4_moe = lookup_capability("sail", "qwen4_moe")
    assert q4_moe.runner_class == "Qwen4ExpSailStepRunner"
    assert q4_moe.supports_apc is True
    assert q4_moe.supported_world_sizes == (2, 4, 8)
    assert q4_moe.supports_multimodal == ("image", "video")
    dsv_sail = lookup_capability("sail", "deepseek_v41")
    assert dsv_sail.supports_multimodal == ("image",)
    q4_ascend = lookup_capability("ascend", "qwen4_moe")
    assert q4_ascend.supports_apc is True
    assert q4_ascend.supported_world_sizes == (1, 2, 4, 8, 16)
    assert q4_ascend.supports_multimodal == ("image", "video")
    dsv_ascend = lookup_capability("ascend", "deepseek_v41")
    assert dsv_ascend.supports_multimodal == ("image",)
    q4_sm120 = lookup_capability("sm120", "qwen4_moe")
    assert q4_sm120.supports_multimodal == ("image", "video")

    # Guard against TP4 false-pass regression on Qwen35MoeStepRunner.
    q35 = lookup_capability("sm120", "qwen35_moe")
    assert q35.supported_world_sizes == (8,)
    assert q35.required_page_block_tokens == 16

    # Guard DeepSeekV41Sm120StepRunner world_size parity with runner check `(4, 8)`.
    dsv = lookup_capability("sm120", "deepseek_v41")
    assert dsv.supported_world_sizes == (4, 8)
    assert dsv.required_page_block_tokens == 128
    assert dsv.supports_multimodal == ("image",)

    assert capabilities_main(["--render-markdown"]) == 0


def _write_safetensors_stub(path: Path, tensors: dict[str, int]) -> None:
    """Write a valid safetensors header (no tensor payload) for header-only readers."""
    header: dict[str, object] = {"__metadata__": {"format": "pt"}}
    offset = 0
    for name, size in tensors.items():
        header[name] = {
            "dtype": "U8",
            "shape": [size],
            "data_offsets": [offset, offset + size],
        }
        offset += size
    raw = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw)) + raw)


def _write_model_dir(
    root: Path,
    *,
    config: dict[str, object],
    shards: dict[str, dict[str, int]] | None = None,
    total_size: int | None = None,
    index_name: str | None = "model.safetensors.index.json",
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (root / "tokenizer.json").write_text("{}", encoding="utf-8")
    if shards is not None and index_name is not None:
        weight_map: dict[str, str] = {}
        computed_total = 0
        for shard_name, tensors in shards.items():
            _write_safetensors_stub(root / shard_name, tensors)
            for key, size in tensors.items():
                weight_map[key] = shard_name
                computed_total += size
        (root / index_name).write_text(
            json.dumps(
                {
                    "metadata": {
                        "total_size": computed_total if total_size is None else total_size
                    },
                    "weight_map": weight_map,
                }
            ),
            encoding="utf-8",
        )
    elif index_name is not None and total_size is not None:
        (root / index_name).write_text(
            json.dumps({"metadata": {"total_size": total_size}, "weight_map": {}}),
            encoding="utf-8",
        )
    return root


def test_estimate_weight_bytes_reads_only_the_weight_index(tmp_path: Path) -> None:
    """Auxiliary files must not be charged to device HBM, so only the index is consulted."""
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 1234}, "weight_map": {}}), encoding="utf-8"
    )
    assert estimate_weight_bytes(plain) == 1234

    quantized = tmp_path / "quantized"
    quantized.mkdir()
    (quantized / "quant_model_weights.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 5678}, "weight_map": {}}), encoding="utf-8"
    )
    assert estimate_weight_bytes(quantized) == 5678

    # A directory with huge auxiliary shards but no index stays unknown instead of guessing.
    auxiliary = tmp_path / "auxiliary"
    auxiliary.mkdir()
    (auxiliary / "model-engram-1.safetensors").write_bytes(b"\0" * 64)
    assert estimate_weight_bytes(auxiliary) is None

    # Malformed or metadata-less indexes are ignored rather than raising.
    broken = tmp_path / "broken"
    broken.mkdir()
    (broken / "model.safetensors.index.json").write_text("{not json", encoding="utf-8")
    assert estimate_weight_bytes(broken) is None
    (broken / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {}}), encoding="utf-8"
    )
    assert estimate_weight_bytes(broken) is None

    # bool is an int subclass and must not be accepted as a byte count.
    boolean = tmp_path / "boolean"
    boolean.mkdir()
    (boolean / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": True}, "weight_map": {}}), encoding="utf-8"
    )
    assert estimate_weight_bytes(boolean) is None
    (boolean / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 12.0}, "weight_map": {}}), encoding="utf-8"
    )
    assert estimate_weight_bytes(boolean) is None


def test_weight_footprint_buckets_sharding_and_runtime_exclusions(tmp_path: Path) -> None:
    gib = 1 << 30
    model_dir = _write_model_dir(
        tmp_path / "dsv41",
        config={
            "model_type": "deepseek_v41",
            "num_hidden_layers": 2,
            "engram_num_embeddings": [160_000_000],
            "quantization_config": {"quant_method": "fp8"},
        },
        shards={
            "model-00001-of-00002.safetensors": {
                "embed.weight": 8 * gib,
                "model.layers.0.attn.wq.weight": 8 * gib,
                "model.layers.0.ffn.experts.w1.weight": 64 * gib,
                "model.layers.0.ffn.shared_experts.w1.weight": 4 * gib,
                "model.layers.0.attn_norm.weight": 1 * gib,
            },
            "model-00002-of-00002.safetensors": {
                "model.layers.0.engram.embed.weight": 32 * gib,
                "model.layers.0.engram.q_weight": 2 * gib,
                "model.visual.patch.weight": 8 * gib,
                "mtp.layers.0.attn.wq.weight": 8 * gib,
            },
        },
    )
    runtime_config = WorkerRuntimeConfig.from_env({"XENGINE_DISABLE_VISION": "1"})
    fp = estimate_weight_footprint(
        model_dir,
        backend="ascend",
        model_type="deepseek_v41",
        precision="fp8",
        runtime_config=runtime_config,
        world_size=8,
        spec_method="none",
        device_total_bytes=64 * gib,
        device_free_bytes=64 * gib,
    )
    assert fp is not None
    assert fp.source == "safetensors-headers"
    assert fp.coarse is False
    assert fp.prequantized is True
    assert fp.total_weight_bytes == 135 * gib
    assert fp.buckets_bytes == {
        "replicated": 11 * gib,
        "tp_sharded": 12 * gib,
        "experts": 64 * gib,
        "engram": 32 * gib,
        "ple": 0,
        "vision": 8 * gib,
        "spec_draft": 8 * gib,
    }
    # engram table is half resident at 160M rows / world 8 (max_hbm_engram_rows=10M).
    assert fp.per_device_buckets_bytes == {
        "replicated": 11 * gib,
        "tp_sharded": int(1.5 * gib),
        "experts": 8 * gib,
        "engram": 2 * gib,
        "ple": 0,
        "vision": 0,
        "spec_draft": 0,
    }
    assert fp.excluded_bytes == {
        "replicated": 0,
        "tp_sharded": 0,
        "experts": 0,
        "engram": 16 * gib,
        "ple": 0,
        "vision": 8 * gib,
        "spec_draft": 8 * gib,
    }
    assert fp.estimated_device_bytes == int(22.5 * gib)
    assert fp.available_basis == "free"
    assert fp.fraction_of_available == pytest.approx(22.5 / 64.0)
    assert _weight_footprint_warnings(fp) == []

    active = estimate_weight_footprint(
        model_dir,
        backend="ascend",
        model_type="deepseek_v41",
        precision="fp8",
        world_size=8,
        spec_method="dspark",
        device_total_bytes=64 * gib,
        device_free_bytes=64 * gib,
    )
    assert active is not None
    # Vision stays resident without disable_vision; DSpark MTP is billed at draft load.
    assert active.per_device_buckets_bytes["vision"] == 8 * gib
    assert active.per_device_buckets_bytes["spec_draft"] == gib
    assert active.excluded_bytes["vision"] == 0
    assert active.excluded_bytes["spec_draft"] == 0
    assert active.estimated_device_bytes == int(31.5 * gib)


def test_weight_footprint_applies_offload_knobs_and_ignores_non_table_engram(
    tmp_path: Path,
) -> None:
    gib = 1 << 30

    # Ascend Engram CPU offload moves only the table; q/k/wkv remain device-resident.
    ascend_dir = _write_model_dir(
        tmp_path / "ascend-engram",
        config={"model_type": "deepseek_v41", "num_hidden_layers": 1},
        shards={
            "model.safetensors": {
                "model.layers.0.engram.embed.weight": 16 * gib,
                "model.layers.0.engram.q_weight": 2 * gib,
                "model.layers.0.engram.k_weight": 2 * gib,
            }
        },
    )
    ascend_cfg = WorkerRuntimeConfig.from_env({"XENGINE_ASCEND_ENGRAM_CPU_OFFLOAD": "1"})
    fp = estimate_weight_footprint(
        ascend_dir,
        backend="ascend",
        model_type="deepseek_v41",
        precision="fp8",
        runtime_config=ascend_cfg,
        world_size=8,
    )
    assert fp is not None
    assert fp.buckets_bytes["engram"] == 16 * gib
    assert fp.excluded_bytes["engram"] == 16 * gib
    assert fp.per_device_buckets_bytes["engram"] == 0
    assert fp.per_device_buckets_bytes["replicated"] == 4 * gib
    assert any("engram CPU offload" in note for note in fp.notes)

    # Hy4 Engram host offload defaults on and only moves multi_head_embedding.embedding.
    hy4_dir = _write_model_dir(
        tmp_path / "hy4-engram",
        config={"model_type": "hy_v4_flash_text", "num_hidden_layers": 4},
        shards={
            "model.safetensors": {
                "model.layers.2.engram_layer.multi_head_embedding.embedding.weight": 16 * gib,
                "model.layers.2.engram_layer.value_proj.weight": 8 * gib,
                "model.layers.2.engram_layer.key_projs.0.weight": 4 * gib,
                "model.layers.2.engram_layer.lookup_table": 1 * gib,
                "model.layers.2.engram_layer.unified_per_hc_scales.0": 1 * gib,
            }
        },
    )
    hy4_on = estimate_weight_footprint(
        hy4_dir,
        backend="sm120",
        model_type="hy_v4_flash_text",
        precision="fp8",
        world_size=8,
    )
    assert hy4_on is not None
    assert hy4_on.excluded_bytes["engram"] == 16 * gib
    assert hy4_on.per_device_buckets_bytes["engram"] == 0
    assert hy4_on.per_device_buckets_bytes["tp_sharded"] == int(1.5 * gib)
    assert hy4_on.per_device_buckets_bytes["replicated"] == 2 * gib
    assert hy4_on.estimated_device_bytes == int(3.5 * gib)
    assert any("UVA host memory" in note for note in hy4_on.notes)

    hy4_off_cfg = WorkerRuntimeConfig.from_env({"XENGINE_HY4_ENGRAM_HOST_OFFLOAD": "0"})
    hy4_off = estimate_weight_footprint(
        hy4_dir,
        backend="sm120",
        model_type="hy_v4_flash_text",
        precision="fp8",
        runtime_config=hy4_off_cfg,
        world_size=8,
    )
    assert hy4_off is not None
    assert hy4_off.excluded_bytes["engram"] == 0
    assert hy4_off.per_device_buckets_bytes["engram"] == 2 * gib
    assert hy4_off.estimated_device_bytes == int(5.5 * gib)

    # Qwen4 SM120 PLE offload and last-N host-expert layers.
    qwen_dir = _write_model_dir(
        tmp_path / "qwen4-sm120",
        config={"model_type": "qwen4_exp_text", "num_hidden_layers": 4},
        shards={
            "model.safetensors": {
                "model.layers.0.ple_embedding.ngram_embedding.shard_0.weight": 8 * gib,
                "model.layers.0.mlp.experts.gate_up_proj.weight": 8 * gib,
                "model.layers.1.mlp.experts.gate_up_proj.weight": 8 * gib,
                "model.layers.2.mlp.experts.gate_up_proj.weight": 8 * gib,
                "model.layers.3.mlp.experts.gate_up_proj.weight": 8 * gib,
            }
        },
    )
    qwen_cfg = WorkerRuntimeConfig.from_env(
        {
            "XENGINE_QWEN4_PLE_OFFLOAD": "on",
            "XENGINE_QWEN4_EXPERT_OFFLOAD_LAYERS": "2",
        }
    )
    qwen_fp = estimate_weight_footprint(
        qwen_dir,
        backend="sm120",
        model_type="qwen4_exp_text",
        precision="fp8",
        runtime_config=qwen_cfg,
        world_size=4,
        device_total_bytes=64 * gib,
        device_free_bytes=64 * gib,
    )
    assert qwen_fp is not None
    assert qwen_fp.excluded_bytes["ple"] == 8 * gib
    assert qwen_fp.excluded_bytes["experts"] == 16 * gib
    assert qwen_fp.per_device_buckets_bytes["ple"] == 0
    assert qwen_fp.per_device_buckets_bytes["experts"] == 4 * gib
    assert qwen_fp.estimated_device_bytes == 4 * gib
    assert any("PLE host offload" in note for note in qwen_fp.notes)
    assert any("2 host-expert layer(s) excluded (last)" in note for note in qwen_fp.notes)

    # DeepSeek SM120 host embedding and first-N host expert layers.
    sm120_dir = _write_model_dir(
        tmp_path / "dsv41-sm120",
        config={
            "model_type": "deepseek_v41",
            "num_hidden_layers": 2,
            "quantization_config": {"quant_method": "fp8"},
        },
        shards={
            "model.safetensors": {
                "model.embed.weight": 8 * gib,
                "model.embed_scale": 1 * gib,
                "model.layers.0.ffn.experts.w1.weight": 16 * gib,
                "model.layers.0.ffn.experts.w1.scale": 1 * gib,
                "model.layers.1.ffn.experts.w1.weight": 16 * gib,
            }
        },
    )
    sm120_cfg = WorkerRuntimeConfig.from_env(
        {
            "XENGINE_DSV41_HOST_EXPERT_LAYERS": "1",
            "XENGINE_DSV41_HOST_EMBEDDING": "1",
        }
    )
    sm120_fp = estimate_weight_footprint(
        sm120_dir,
        backend="sm120",
        model_type="deepseek_v41",
        precision="fp8",
        runtime_config=sm120_cfg,
        world_size=8,
    )
    assert sm120_fp is not None
    assert sm120_fp.buckets_bytes["replicated"] == 9 * gib
    assert sm120_fp.excluded_bytes["replicated"] == 8 * gib
    # Layer 0's packed expert weight is on host while its block scale stays resident.
    assert sm120_fp.excluded_bytes["experts"] == 16 * gib
    assert sm120_fp.per_device_buckets_bytes["experts"] == int(17 / 8 * gib)
    assert any("embedding table on host memory" in note for note in sm120_fp.notes)


def test_weight_footprint_warnings_are_advisory_for_capacity_and_thresholds(
    tmp_path: Path,
) -> None:
    gib = 1 << 30

    def coarse_model(name: str, per_device_gib: int, scheme: str | None = "fp8") -> Path:
        config: dict[str, object] = {"model_type": "deepseek_v41"}
        if scheme is not None:
            config["quantization_config"] = {"quant_method": scheme}
        return _write_model_dir(
            tmp_path / name,
            config=config,
            total_size=8 * per_device_gib * gib,
        )

    # 40 GiB/device on a 64 GiB part is 62.5%: coarse warning only, within budget.
    below = run_startup_diagnostics(
        model_dir=coarse_model("below", 40),
        backend="ascend",
        world_size=8,
        device_hbm_gib=64.0,
    )
    assert below.ok
    assert not below.errors
    assert below.weight_footprint is not None
    assert below.weight_footprint.coarse is True
    assert below.weight_footprint.available_basis == "total"
    assert any("(coarse)" in warning for warning in below.warnings)
    assert not any("advisory threshold" in warning for warning in below.warnings)
    assert "weight_footprint:" in below.format_report()
    assert "(coarse)" in below.format_report()

    # 54 GiB/device on 64 GiB is 84.4%: below the 90% budget but above the 81% advisory.
    advisory = run_startup_diagnostics(
        model_dir=coarse_model("advisory", 54),
        backend="ascend",
        world_size=8,
        device_hbm_gib=64.0,
    )
    assert advisory.ok
    assert not advisory.errors
    assert any(
        "81% advisory threshold (90% of available HBM)" in warning
        and "54.0 GiB/device" in warning
        for warning in advisory.warnings
    )
    assert any("Checkpoint appears pre-quantized" in warning for warning in advisory.warnings)

    # 60 GiB/device on 64 GiB is 93.7%: above the 90% budget, still warnings-only.
    over = run_startup_diagnostics(
        model_dir=coarse_model("over", 60),
        backend="ascend",
        world_size=8,
        device_hbm_gib=64.0,
    )
    assert over.ok
    assert not over.errors
    assert over.weight_footprint is not None
    assert over.weight_footprint.prequantized is True
    assert any("90% capacity threshold" in warning for warning in over.warnings)
    assert "status=PASS" in over.format_report()
    assert "ERROR:" not in over.format_report()

    # Unquantized checkpoints get the same advisory warning with a quantization note.
    bf16_over = run_startup_diagnostics(
        model_dir=coarse_model("over-bf16", 60, scheme=None),
        backend="ascend",
        world_size=8,
        device_hbm_gib=64.0,
    )
    assert bf16_over.ok
    assert not bf16_over.errors
    assert any(
        "Checkpoint is not detected as pre-quantized" in warning
        for warning in bf16_over.warnings
    )

    # Free HBM below total is used as the capacity basis and explains the gap.
    free_limited = run_startup_diagnostics(
        model_dir=coarse_model("free-limited", 44),
        backend="ascend",
        world_size=8,
        device_total_bytes=64 * gib,
        device_free_bytes=48 * gib,
    )
    assert free_limited.ok
    assert not free_limited.errors
    assert free_limited.weight_footprint is not None
    assert free_limited.weight_footprint.available_basis == "free"
    assert any(
        "free HBM reported by the device" in warning
        and "48.0 GiB free of 64.0 GiB total" in warning
        and "another process may hold HBM" in warning
        for warning in free_limited.warnings
    )

    # Without an index or headers there is no estimate and no capacity warning.
    unknown = _write_model_dir(
        tmp_path / "unknown",
        config={"model_type": "deepseek_v41"},
        index_name=None,
    )
    diag_unknown = run_startup_diagnostics(
        model_dir=unknown,
        backend="ascend",
        world_size=8,
        device_hbm_gib=64.0,
    )
    assert diag_unknown.ok
    assert diag_unknown.weight_footprint is None
    assert not [w for w in diag_unknown.warnings if "footprint" in w]


def test_inspect_model_config_detects_prequantized_formats(tmp_path: Path) -> None:
    gib = 1 << 30

    def check(name: str, extra: dict[str, object], expected: str, files: dict[str, str] | None = None):
        directory = tmp_path / name
        directory.mkdir()
        config: dict[str, object] = {"model_type": "qwen4_exp_text", "torch_dtype": "bfloat16"}
        config.update(extra)
        (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
        for filename, content in (files or {}).items():
            (directory / filename).write_text(content, encoding="utf-8")
        meta = inspect_model_config(directory)
        assert meta["precision"] == expected
        (directory / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {"total_size": 8 * 60 * gib}, "weight_map": {}}),
            encoding="utf-8",
        )
        fp = estimate_weight_footprint(
            directory,
            backend="ascend",
            model_type="qwen4_exp_text",
            precision=meta["precision"],
            world_size=8,
            device_total_bytes=64 * gib,
        )
        assert fp is not None and fp.prequantized is True

    check("nvfp4", {"quantization_config": {"quant_method": "nvfp4"}}, "nvfp4")
    check("modelopt", {"quantization_config": {"quant_method": "modelopt_fp4"}}, "modelopt")
    check(
        "modelslim-desc",
        {},
        "w8a8",
        files={"quant_model_description.json": json.dumps({"a": "W8A8_DYNAMIC"})},
    )
    check(
        "modelslim-legacy",
        {},
        "w4a8",
        files={"quantize_config.json": json.dumps({"model_quant_type": "W4A8"})},
    )
    check(
        "modelslim-ascend-marker",
        {"quantization_config": {"quant_method": "ascend"}},
        "w4a8",
        files={"quant_model_description.json": json.dumps({"a": "W4A8_DYNAMIC"})},
    )
    check(
        "modelslim-index",
        {},
        "modelslim",
        files={
            "quant_model_weights.safetensors.index.json": json.dumps(
                {"metadata": {"total_size": 8 * 60 * gib}, "weight_map": {}}
            )
        },
    )


def test_capabilities_cli_accepts_device_hbm_gib(tmp_path: Path, capsys) -> None:
    gib = 1 << 30
    model_dir = _write_model_dir(
        tmp_path / "cli",
        config={
            "model_type": "deepseek_v41",
            "quantization_config": {"quant_method": "fp8"},
        },
        total_size=8 * 60 * gib,
    )
    rc = capabilities_main(
        [
            "--model-dir",
            str(model_dir),
            "--backend",
            "ascend",
            "--world-size",
            "8",
            "--device-hbm-gib",
            "64",
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is True
    assert payload["errors"] == []
    footprint = payload["weight_footprint"]
    assert footprint is not None
    assert footprint["source"] == "index-total-coarse"
    assert footprint["available_basis"] == "total"
    assert footprint["available_gib"] == 64.0
    assert footprint["estimated_device_gib"] == 60.0
    assert footprint["capacity_threshold_fraction"] == 0.9
    assert footprint["advisory_threshold_fraction"] == 0.81
    assert any("90% capacity threshold" in w for w in payload["warnings"])
    assert any("(coarse)" in w for w in payload["warnings"])


def test_runtime_loop_passes_live_device_memory_to_preflight() -> None:
    runtime_loop_src = (
        Path(__file__).resolve().parents[1] / "xengine_worker" / "runtime_loop.py"
    ).read_text(encoding="utf-8")
    assert "torch.npu.mem_get_info" in runtime_loop_src
    assert "torch.cuda.mem_get_info" in runtime_loop_src
    assert "device_total_bytes=device_total_bytes" in runtime_loop_src
    assert "device_free_bytes=device_free_bytes" in runtime_loop_src
    assert "diag.format_rank_capacity_warnings(args.rank)" in runtime_loop_src


def test_nonzero_rank_capacity_warnings_surface_rank1_shortfall_only(tmp_path: Path) -> None:
    gib = 1 << 30
    # 80 GiB coarse index across 8 ranks -> 10 GiB/device: fits rank 0 (64 GiB free), fails rank 1 (8 GiB free).
    model_dir = _write_model_dir(
        tmp_path / "rank_skew",
        config={
            "model_type": "deepseek_v41",
            "quantization_config": {"quant_method": "fp8"},
        },
        total_size=80 * gib,
    )
    diag_r0 = run_startup_diagnostics(
        model_dir=model_dir,
        backend="ascend",
        world_size=8,
        device_total_bytes=64 * gib,
        device_free_bytes=64 * gib,
    )
    diag_r1 = run_startup_diagnostics(
        model_dir=model_dir,
        backend="ascend",
        world_size=8,
        device_total_bytes=64 * gib,
        device_free_bytes=8 * gib,
    )
    assert diag_r0.ok is True and diag_r1.ok is True
    # Rank 0 has headroom: rank-local capacity helper emits nothing (coarse notice stays on rank 0 full report).
    assert diag_r0.format_rank_capacity_warnings(0) == ""
    # Rank 1 is tight on free HBM: emits only rank-tagged capacity warning without repeating full report.
    r1_text = diag_r1.format_rank_capacity_warnings(1)
    assert "[xengine-preflight] [rank 1] WARNING:" in r1_text
    assert "90% capacity threshold" in r1_text
    assert "another process may hold HBM" in r1_text
    assert "status=PASS" not in r1_text


def test_zero_device_free_bytes_warns_without_falling_back_to_total_or_divzero(
    tmp_path: Path,
) -> None:
    gib = 1 << 30
    model_dir = _write_model_dir(
        tmp_path / "zero_free",
        config={
            "model_type": "deepseek_v41",
            "quantization_config": {"quant_method": "fp8"},
        },
        total_size=8 * gib,
    )
    diag = run_startup_diagnostics(
        model_dir=model_dir,
        backend="ascend",
        world_size=8,
        device_total_bytes=64 * gib,
        device_free_bytes=0,
    )
    assert diag.ok is True
    assert diag.weight_footprint is not None
    assert diag.weight_footprint.available_basis == "free"
    assert diag.weight_footprint.available_bytes == 0
    assert diag.weight_footprint.fraction_of_available is None
    assert any(
        "0.0 GiB free HBM" in w and "90% capacity threshold" in w for w in diag.warnings
    ), diag.warnings
    assert "[rank 1] WARNING:" in diag.format_rank_capacity_warnings(1)
    # JSON serialization must stay strictly finite (no NaN / Infinity).
    serialized = json.dumps(diag.to_dict(), allow_nan=False)
    payload = json.loads(serialized)
    assert payload["weight_footprint"]["available_gib"] == 0.0
    assert payload["weight_footprint"]["fraction_of_available"] is None


@pytest.mark.parametrize(
    "bad_gib",
    [1e308, float("inf"), float("-inf"), float("nan"), -4.0, 0.0],
)
def test_overflowing_or_invalid_device_hbm_gib_does_not_crash_preflight(
    tmp_path: Path, bad_gib: float
) -> None:
    gib = 1 << 30
    model_dir = _write_model_dir(
        tmp_path / "bad_hbm",
        config={
            "model_type": "deepseek_v41",
            "quantization_config": {"quant_method": "fp8"},
        },
        total_size=8 * gib,
    )
    diag = run_startup_diagnostics(
        model_dir=model_dir,
        backend="ascend",
        world_size=8,
        device_hbm_gib=bad_gib,
    )
    assert diag.ok is True
    assert diag.weight_footprint is not None
    assert diag.weight_footprint.available_bytes is None
    assert any("ignoring invalid device_hbm_gib" in w for w in diag.warnings)
    json.dumps(diag.to_dict(), allow_nan=False)
