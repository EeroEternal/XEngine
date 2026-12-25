# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Unit tests for Issue #106 P0-A: support matrix, startup diagnostics, and vLLM compat."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

from xengine_worker.capabilities import (
    CAPABILITY_MATRIX,
    UnsupportedCombinationError,
    _main as capabilities_main,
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


def test_estimate_weight_bytes_reads_only_the_weight_index(tmp_path: Path) -> None:
    """Auxiliary files must not be charged to device HBM, so only the index is consulted."""
    from xengine_worker.capabilities import estimate_weight_bytes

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


def test_weight_footprint_gate_rejects_a_checkpoint_that_cannot_fit(tmp_path: Path) -> None:
    """An already-quantized checkpoint above the per-device HBM budget must fail preflight."""

    def write_model(name: str, total_bytes: int | None, scheme: str | None) -> Path:
        directory = tmp_path / name
        directory.mkdir()
        config: dict[str, object] = {"model_type": "deepseek_v41"}
        if scheme is not None:
            config["quantization_config"] = {"quant_method": scheme}
        (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
        (directory / "tokenizer.json").write_text("{}", encoding="utf-8")
        if total_bytes is not None:
            (directory / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {"total_size": total_bytes}, "weight_map": {}}),
                encoding="utf-8",
            )
        return directory

    gib = 1 << 30

    # 475 GiB over 8 devices is 59.4 GiB/die, above the 57.6 GiB budget of a 64 GiB part.
    # This is the measured DeepSeek-V4.1-Flash shape on 8x 910B4: preflight used to PASS.
    too_big = write_model("dsv41-too-big", int(475 * gib), "fp8")
    diag = run_startup_diagnostics(model_dir=too_big, backend="ascend", world_size=8, pp_size=1)
    assert not diag.ok
    assert any("per device" in err and "HBM budget" in err for err in diag.errors)
    assert "status=FAIL" in diag.format_report()

    # The same checkpoint on 16 devices fits with room for KV cache.
    diag16 = run_startup_diagnostics(model_dir=too_big, backend="ascend", world_size=16, pp_size=1)
    assert diag16.ok, diag16.format_report()

    # Unquantized weights stay advisory: online quantization can shrink the resident footprint.
    bf16_big = write_model("dsv41-bf16-big", int(475 * gib), None)
    diag_bf16 = run_startup_diagnostics(
        model_dir=bf16_big, backend="ascend", world_size=8, pp_size=1
    )
    assert diag_bf16.ok
    assert any("per device" in warning for warning in diag_bf16.warnings)

    # Without an index the footprint is unknown, so no verdict is emitted either way.
    unknown = write_model("dsv41-no-index", None, "fp8")
    diag_unknown = run_startup_diagnostics(
        model_dir=unknown, backend="ascend", world_size=8, pp_size=1
    )
    assert diag_unknown.ok
    assert not [w for w in diag_unknown.warnings if "HBM budget" in w]
