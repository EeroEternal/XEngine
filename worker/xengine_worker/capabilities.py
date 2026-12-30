# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Explicit `(backend, model_type)` capability matrix and startup preflight diagnostics.

Implements Issue #106 P0-A:
- Publish a single code-level source of truth for verified `(model, backend, precision,
  parallelism, feature)` combinations.
- Explicitly reject unverified combinations instead of silently falling back to a wrong
  runner or crashing mid-load.
- Provide structured startup diagnostics (callable at worker boot and standalone via
  `python -m xengine_worker.capabilities --model-dir <path>`).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import struct
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from xengine_worker.env_config import WorkerRuntimeConfig


class UnsupportedCombinationError(RuntimeError):
    """Raised when a requested `(backend, model_type, parallelism, feature)` cell is unverified."""


@dataclass(frozen=True)
class BackendCapability:
    """Explicitly verified capability declaration for one `(backend, runner_class)` pair."""

    backend: str
    model_types: tuple[str, ...]
    runner_class: str
    hardware_target: str
    supported_precisions: tuple[str, ...]
    supported_world_sizes: tuple[int, ...]
    supported_pp_sizes: tuple[int, ...]
    supports_cuda_graph: bool
    supports_apc: bool
    supports_spec_methods: tuple[str, ...]
    supports_response_format: bool
    supports_tool_calling: bool
    requires_vllm: bool
    required_page_block_tokens: int | None = None
    supports_multimodal: tuple[str, ...] = ()
    verified_evidence: str = ""
    notes: str = ""


#: Verified Model x Backend x Precision x Feature support matrix (single source of truth).
CAPABILITY_MATRIX: tuple[BackendCapability, ...] = (
    BackendCapability(
        backend="sm120",
        model_types=("deepseek_v41",),
        runner_class="DeepSeekV41Sm120StepRunner",
        hardware_target="NVIDIA SM120 (RTX 6000D, CC 12.0)",
        supported_precisions=("fp8", "mxfp4", "bf16"),
        supported_world_sizes=(4, 8),
        supported_pp_sizes=(1,),
        supports_cuda_graph=True,
        supports_apc=True,
        supports_spec_methods=("none", "dspark", "ngram"),
        supports_response_format=True,
        supports_tool_calling=True,
        requires_vllm=False,
        required_page_block_tokens=128,
        supports_multimodal=("image",),
        verified_evidence="8x RTX 6000D zero-vLLM native SM120 runner (`flashinfer` MXFP8 + `b12x` MXFP4 + Triton + DSpark K=5)",
        notes="Standalone PyTorch/CUDA/FlashInfer/b12x/Triton SM120 runner with native CUDA-Graphed DSpark MTP+Markov drafting and zero vLLM runtime dependency.",
    ),
    BackendCapability(
        backend="sm120",
        model_types=("qwen3_5_moe_text", "qwen35_moe"),
        runner_class="Qwen35MoeStepRunner",
        hardware_target="NVIDIA SM120 (RTX 6000D, CC 12.0)",
        supported_precisions=("fp8", "bf16"),
        supported_world_sizes=(8,),
        supported_pp_sizes=(1,),
        supports_cuda_graph=True,
        supports_apc=True,
        supports_spec_methods=("none", "mtp", "ngram"),
        supports_response_format=True,
        supports_tool_calling=True,
        requires_vllm=False,
        required_page_block_tokens=16,
        verified_evidence="8x RTX 6000D TP8 (`docs/06`)",
        notes="Standalone PyTorch/CUDA TP=8 runner with zero vLLM runtime dependency.",
    ),
    BackendCapability(
        backend="sm120",
        model_types=("qwen3_5", "qwen3_5_text"),
        runner_class="Qwen35DenseSm120StepRunner",
        hardware_target="NVIDIA SM120 (RTX 5090 / RTX 6000D, CC 12.0)",
        supported_precisions=("bf16",),
        supported_world_sizes=(1, 2, 4),
        supported_pp_sizes=(1,),
        supports_cuda_graph=True,
        supports_apc=True,
        supports_spec_methods=("none", "ngram"),
        supports_response_format=True,
        supports_tool_calling=True,
        requires_vllm=False,
        required_page_block_tokens=16,
        supports_multimodal=("image", "video"),
        verified_evidence="1x RTX 5090 TP1 (`MiMo-V2.6-Distill-Qwen-9B` BF16 hybrid GDN + gated GQA + Dense SwiGLU + Vision)",
        notes="Standalone SM120 Triton dense Qwen3.5 hybrid GDN (swish gate) + gated GQA + Dense SwiGLU + Qwen3.5-Vision runner.",
    ),
    BackendCapability(
        backend="sm120",
        model_types=("qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text"),
        runner_class="Qwen4StepRunner",
        hardware_target="NVIDIA SM120 (RTX 6000D / RTX 5090, CC 12.0)",
        supported_precisions=("bf16", "fp8", "nvfp4", "modelopt"),
        supported_world_sizes=(1, 2, 4, 8),
        supported_pp_sizes=(1,),
        supports_cuda_graph=True,
        supports_apc=True,
        supports_spec_methods=("none", "mtp", "ngram"),
        supports_response_format=True,
        supports_tool_calling=True,
        requires_vllm=False,
        required_page_block_tokens=16,
        supports_multimodal=("image", "video"),
        verified_evidence="1x/2x/4x/8x SM120 RTX 6000D & RTX 5090 TP1/TP2/TP4/TP8 (`Qwen4-35B-A3B` BF16/FP8 & `Qwen3.8-Flash-Next` NVFP4 + MTP)",
        notes="Standalone PyTorch/CUDA/Triton TP=1/2/4/8 runner (4-stream HC + UVA/HBM PLE + BF16/FP8/NVFP4 MoE + expert host offload + QSA + GDN + MTP + APC).",
    ),
    BackendCapability(
        backend="sm120",
        model_types=("hy_v4_flash", "hy_v4_flash_text", "hy4_flash"),
        runner_class="Hy4FlashStepRunner",
        hardware_target="NVIDIA SM120 (RTX 6000D, CC 12.0)",
        supported_precisions=("fp8", "bf16"),
        supported_world_sizes=(1, 2, 4, 8),
        supported_pp_sizes=(1,),
        supports_cuda_graph=True,
        supports_apc=False,
        supports_spec_methods=("none", "dfly2", "ngram"),
        supports_response_format=True,
        supports_tool_calling=True,
        requires_vllm=False,
        required_page_block_tokens=128,
        verified_evidence="8x RTX 6000D TP8 (`Hy4-flash-FP8` Dual-Pool MLA + 4-stream iHC + UVA Engram)",
        notes="Standalone PyTorch/Triton TP=1..8 runner (4-stream iHC + Absorbed MLA + Clamped LatentMoE + UVA Engram offload); APC auto-disabled.",
    ),
    BackendCapability(
        backend="sail",
        model_types=("deepseek_v41",),
        runner_class="DeepSeekV41SailStepRunner",
        hardware_target="T-Head PPU-ZW810E (CC 8.0)",
        supported_precisions=("fp8", "bf16"),
        supported_world_sizes=(8,),
        supported_pp_sizes=(1,),
        supports_cuda_graph=True,
        supports_apc=True,
        supports_spec_methods=("none", "dspark", "ngram"),
        supports_response_format=True,
        supports_tool_calling=True,
        requires_vllm=False,
        supports_multimodal=("image",),
        verified_evidence="8x PPU-ZW810E TP8 (`docs/14`, `#106` SAIL E2E @ `06ecec0`)",
        notes="Standalone SAIL/Triton runner; optional vLLM import only for custom op registration.",
    ),
    BackendCapability(
        backend="sail",
        model_types=("qwen4_exp", "qwen4_exp_text", "qwen4_moe", "qwen4_moe_text"),
        runner_class="Qwen4ExpSailStepRunner",
        hardware_target="T-Head PPU-ZW810E (CC 8.0)",
        supported_precisions=("fp8", "bf16"),
        supported_world_sizes=(2, 4, 8),
        supported_pp_sizes=(1,),
        supports_cuda_graph=True,
        supports_apc=True,
        supports_spec_methods=("none", "mtp"),
        supports_response_format=True,
        supports_tool_calling=True,
        requires_vllm=False,
        supports_multimodal=("image", "video"),
        verified_evidence="8x PPU-ZW810E TP2/TP4/TP8 (`docs/24`, APC + MTP-3 verified)",
        notes="TP=2/4/8 SAIL runner (Qwen3.8-Flash-Next & Qwen4-35B-A3B) with GDN + PLE recurrent checkpoint APC and MTP-3.",
    ),
    BackendCapability(
        backend="sail",
        model_types=("qwen3_5", "qwen3_5_text"),
        runner_class="Qwen35DenseSailStepRunner",
        hardware_target="T-Head PPU-ZW810E (CC 8.0)",
        supported_precisions=("bf16",),
        supported_world_sizes=(1, 2, 4),
        supported_pp_sizes=(1,),
        supports_cuda_graph=True,
        supports_apc=True,
        supports_spec_methods=("none", "ngram"),
        supports_response_format=True,
        supports_tool_calling=True,
        requires_vllm=False,
        required_page_block_tokens=16,
        supports_multimodal=("image", "video"),
        verified_evidence="2x PPU-ZW810E TP2 (`StartLux-Decision-v1.1-27B-AutoThink` BF16 text + vision)",
        notes="Standalone SAIL/Triton dense Qwen3.5 hybrid GDN (swish gate) + gated GQA + Dense SwiGLU + Qwen3.5-Vision runner.",
    ),
    BackendCapability(
        backend="ascend",
        model_types=("deepseek_v41",),
        runner_class="DeepSeekV41AscendStepRunner",
        hardware_target="Huawei Ascend 910C (CANN 9.0, 64GB HBM)",
        supported_precisions=("bf16", "fp8", "mxfp4"),
        supported_world_sizes=(1, 2, 4, 8, 16),
        supported_pp_sizes=(1,),
        supports_cuda_graph=True,
        supports_apc=True,
        supports_spec_methods=("none", "ngram", "dspark"),
        supports_response_format=True,
        supports_tool_calling=True,
        requires_vllm=False,
        required_page_block_tokens=128,
        supports_multimodal=("image",),
        verified_evidence="Ascend 910C CANN 9.0 (`torch_npu` + Ascend C + NPUGraph)",
        notes="Standalone torch_npu + Ascend C runner with HCCL AIV collectives and NPUGraph decode.",
    ),
    BackendCapability(
        backend="ascend",
        model_types=("qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text"),
        runner_class="Qwen4AscendStepRunner",
        hardware_target="Huawei Ascend 910C (CANN 9.3, 64GB HBM)",
        supported_precisions=("bf16",),
        supported_world_sizes=(1, 2, 4, 8, 16),
        supported_pp_sizes=(1,),
        supports_cuda_graph=True,
        supports_apc=True,
        supports_spec_methods=("none", "mtp", "ngram"),
        supports_response_format=True,
        supports_tool_calling=True,
        requires_vllm=False,
        required_page_block_tokens=16,
        supports_multimodal=("image", "video"),
        verified_evidence="Ascend 910C CANN 9.3 (`Qwen4-35B-A3B` BF16 + Ascend C + NPUGraph + MTP-3)",
        notes="Standalone torch_npu + Ascend C runner (4-stream HC + PLE + GDN + QSA + 256/512-expert MoE + MTP + Hybrid APC).",
    ),
    BackendCapability(
        backend="dcu",
        model_types=("qwen3_5", "qwen3_5_text"),
        runner_class="Qwen35DenseDcuStepRunner",
        hardware_target="Hygon DCU BW1000_H (gfx936, DTK 26.10, 64GB HBM)",
        supported_precisions=("bf16",),
        supported_world_sizes=(1, 2, 4, 8),
        supported_pp_sizes=(1,),
        supports_cuda_graph=True,
        supports_apc=False,
        supports_spec_methods=("none",),
        supports_response_format=True,
        supports_tool_calling=True,
        requires_vllm=False,
        required_page_block_tokens=16,
        verified_evidence="2x BW1000_H DTK 26.04/26.10 (`Qwen3.5-0.8B` BF16 TP1/TP2 Wave64 GDN+GQA+SkinnyGEMV+HSW HIPGraph E2E, 24/24 parity)",
        notes="Standalone DTK/HIP Wave64 dense Qwen3.5 hybrid GDN + gated GQA + Dense SwiGLU runner; APC auto-disabled until GDN recurrent state restore is verified.",
    ),
    BackendCapability(
        backend="dcu",
        model_types=("qwen3_5_moe", "qwen3_5_moe_text", "qwen35_moe"),
        runner_class="Qwen35MoeDcuStepRunner",
        hardware_target="Hygon DCU BW1000_H (gfx936, DTK 26.10, 64GB HBM)",
        supported_precisions=("bf16",),
        supported_world_sizes=(1, 2, 4, 8),
        supported_pp_sizes=(1,),
        supports_cuda_graph=True,
        supports_apc=True,
        supports_spec_methods=("none", "ngram", "mtp"),
        supports_response_format=True,
        supports_tool_calling=True,
        requires_vllm=False,
        required_page_block_tokens=16,
        verified_evidence="8x/4x BW1000_H DTK 26.04/26.10 (`Qwen3.5-35B-A3B` BF16 Wave64 GDN+GQA+MMAC MoE+HSW HIPGraph)",
        notes="Standalone DTK/HIP Wave64 Qwen3.5 MoE runner (GDN + gated GQA + 256-expert Top-8 MMAC MoE + HSW P2P AllReduce & Top-2 Argmax).",
    ),
    BackendCapability(
        backend="dcu",
        model_types=("qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text"),
        runner_class="Qwen4DcuStepRunner",
        hardware_target="Hygon DCU BW1000_H (gfx936, DTK 26.10, 64GB HBM)",
        supported_precisions=("bf16",),
        supported_world_sizes=(1, 2, 4, 8),
        supported_pp_sizes=(1,),
        supports_cuda_graph=True,
        supports_apc=True,
        supports_spec_methods=("none", "mtp"),
        supports_response_format=True,
        supports_tool_calling=True,
        requires_vllm=False,
        required_page_block_tokens=16,
        verified_evidence="8x/4x BW1000_H DTK 26.10 (`Qwen4-35B-A3B` BF16 TP8/TP4 MMAC MoE + parallel QSA + HSW HIPGraph + bit-exact Hybrid APC + HIPGraph MTP-1/2/3)",
        notes="Standalone DTK/HIP Wave64 BF16 runner with piecewise HSW P2P collectives, Hybrid APC recurrent state save/restore (GDN/Conv/PLE/QSA-tail), and HIP-Graphed adaptive MTP-1/2/3.",
    ),
)


def render_support_matrix_markdown() -> str:
    """Render the canonical Markdown support matrix table from `CAPABILITY_MATRIX`."""
    header = (
        "| Backend | Hardware Target | `model_type` (`config.json`) | Runner | Precisions "
        "| World / PP | Page Block | CUDA Graph | APC | Spec Decode | Multimodal | `response_format` "
        "| Tool Calling | Requires `vllm` | Verified Evidence |"
    )
    sep = "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
    rows = [header, sep]
    for cap in CAPABILITY_MATRIX:
        models = ", ".join(f"`{mt}`" for mt in cap.model_types)
        precs = ", ".join(f"`{p}`" for p in cap.supported_precisions)
        worlds = ",".join(str(w) for w in cap.supported_world_sizes)
        pps = ",".join(str(p) for p in cap.supported_pp_sizes)
        page_blk = (
            f"`{cap.required_page_block_tokens}`"
            if cap.required_page_block_tokens is not None
            else "runner-defined"
        )
        specs = ", ".join(f"`{s}`" for s in cap.supports_spec_methods)
        mm = ", ".join(f"`{m}`" for m in cap.supports_multimodal) if cap.supports_multimodal else "text-only"
        apc = "Yes" if cap.supports_apc else "No (auto-disabled)"
        rf = "Yes" if cap.supports_response_format else "No"
        tc = "Yes" if cap.supports_tool_calling else "No"
        cg = "Yes" if cap.supports_cuda_graph else "No"
        vllm_req = "**Yes**" if cap.requires_vllm else "**No**"
        evidence = cap.verified_evidence or "unverified"
        rows.append(
            f"| `{cap.backend}` | {cap.hardware_target} | {models} | `{cap.runner_class}` "
            f"| {precs} | `{worlds}` / `PP={pps}` | {page_blk} | {cg} | {apc} | {specs} "
            f"| {mm} | {rf} | {tc} | {vllm_req} | {evidence} |"
        )
    return "\n".join(rows)


def supported_model_backends_map() -> dict[tuple[str, str], str]:
    """Build `(backend, model_type) -> runner_class` lookup table from `CAPABILITY_MATRIX`."""
    mapping: dict[tuple[str, str], str] = {}
    for cap in CAPABILITY_MATRIX:
        for mt in cap.model_types:
            mapping[(cap.backend, mt)] = cap.runner_class
    return mapping


def lookup_capability(backend: str, model_type: str) -> BackendCapability:
    """Resolve one verified `BackendCapability` or raise `UnsupportedCombinationError`."""
    for cap in CAPABILITY_MATRIX:
        if cap.backend == backend and model_type in cap.model_types:
            return cap
    supported_for_backend = sorted(
        mt for cap in CAPABILITY_MATRIX if cap.backend == backend for mt in cap.model_types
    )
    all_pairs = sorted(
        f"({cap.backend}, {mt})" for cap in CAPABILITY_MATRIX for mt in cap.model_types
    )
    raise UnsupportedCombinationError(
        f"{backend.upper()} backend does not support model_type={model_type!r} "
        f"(unsupported (backend={backend!r}, model_type={model_type!r}); "
        f"supported on {backend!r}: {supported_for_backend}; "
        f"all verified combinations: {', '.join(all_pairs)})"
    )


_WEIGHT_INDEX_NAMES = (
    "model.safetensors.index.json",
    "quant_model_weights.safetensors.index.json",
)

#: Fraction of available device HBM weights may claim before KV cache and activations.
_WEIGHT_BUDGET_FRACTION = 0.90

#: Fraction of the capacity budget at which a fitting checkpoint still warns.
_WEIGHT_ADVISORY_FRACTION = 0.90

#: Advisory threshold expressed directly as a fraction of available HBM (0.90 * 0.90).
_WEIGHT_ADVISORY_THRESHOLD_FRACTION = _WEIGHT_BUDGET_FRACTION * _WEIGHT_ADVISORY_FRACTION

_WEIGHT_ROLES = (
    "replicated",
    "tp_sharded",
    "experts",
    "engram",
    "ple",
    "vision",
    "spec_draft",
)

#: Precisions whose checkpoint files are already quantized, so on-disk size is HBM size.
_PREQUANTIZED_PRECISIONS = frozenset(
    {"int8", "int4", "w8a8", "w4a8", "fp8", "mxfp4", "nvfp4", "modelopt", "modelslim"}
)

_SAFETENSORS_HEADER_LIMIT = 256 * 1024 * 1024
_LAYER_INDEX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_SPEC_ROOT_TOKENS = frozenset({"mtp", "dspark", "dfly", "draft"})
_SPEC_ENABLED_METHODS = frozenset({"mtp", "dspark", "dfly2"})
_QWEN4_MODEL_TYPES = frozenset({"qwen4_moe", "qwen4_moe_text", "qwen4_exp", "qwen4_exp_text"})
_HY4_MODEL_TYPES = frozenset({"hy_v4_flash", "hy_v4_flash_text", "hy_flash", "hy4_flash"})


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


def _normalize_quant_scheme(value: Any) -> str:
    token = str(value).strip().lower()
    if not token:
        return ""
    if "w4a8" in token or "w4_a8" in token:
        return "w4a8"
    if "w8a8" in token or "w8_a8" in token:
        return "w8a8"
    if "nvfp4" in token:
        return "nvfp4"
    if "modelopt" in token:
        return "modelopt"
    if "mxfp4" in token:
        return "mxfp4"
    if "fp8" in token:
        return "fp8"
    return token


def _normalize_precision(value: Any) -> str:
    token = str(value).strip().lower()
    if token in ("bfloat16", "bf16"):
        return "bf16"
    if token in ("float16", "fp16"):
        return "fp16"
    return _normalize_quant_scheme(token) or token


def _load_weight_index(model_dir: Path) -> tuple[str | None, dict[str, str], int | None]:
    """Return `(index name, weight_map, metadata.total_size)` for the first usable index."""
    for name in _WEIGHT_INDEX_NAMES:
        path = model_dir / name
        if not path.is_file():
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(raw, dict):
            continue
        raw_map = raw.get("weight_map")
        weight_map: dict[str, str] = {}
        if isinstance(raw_map, dict):
            for key, shard in raw_map.items():
                if isinstance(key, str) and isinstance(shard, str):
                    weight_map[key] = shard
        metadata = raw.get("metadata")
        total = _positive_int(metadata.get("total_size")) if isinstance(metadata, dict) else None
        return name, weight_map, total
    return None, {}, None


def estimate_weight_bytes(model_dir: Path) -> int | None:
    """Total weight bytes declared by a HF safetensors index, or `None` when unknown.

    Only the index is consulted on purpose. Files outside the weight map (extra
    embedding tables, auxiliary tensors) must not be charged to device HBM, and summing
    every `*.safetensors` in the directory would over-count them badly.
    """
    _name, _weight_map, total = _load_weight_index(model_dir)
    return total


def _safetensors_header_sizes(path: Path) -> dict[str, int] | None:
    """Read a safetensors header (never tensor data) into `tensor name -> byte size`."""
    try:
        with open(path, "rb") as handle:
            prefix = handle.read(8)
            if len(prefix) != 8:
                return None
            header_len = struct.unpack("<Q", prefix)[0]
            if header_len == 0 or header_len > _SAFETENSORS_HEADER_LIMIT:
                return None
            raw = handle.read(header_len)
        if len(raw) != header_len:
            return None
        header = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError, UnicodeDecodeError, struct.error):
        return None
    if not isinstance(header, dict):
        return None
    sizes: dict[str, int] = {}
    for name, meta in header.items():
        if name == "__metadata__" or not isinstance(meta, dict):
            continue
        offsets = meta.get("data_offsets")
        if not isinstance(offsets, (list, tuple)) or len(offsets) != 2:
            continue
        start, end = offsets
        if isinstance(start, bool) or isinstance(end, bool):
            continue
        if not isinstance(start, int) or not isinstance(end, int):
            continue
        if start < 0 or end < start:
            continue
        sizes[str(name)] = end - start
    return sizes


def _collect_tensor_sizes(model_dir: Path) -> dict[str, int] | None:
    """Per-tensor byte sizes from shard headers, or `None` when headers are unavailable."""
    index_name, weight_map, _total = _load_weight_index(model_dir)
    if index_name is not None:
        if not weight_map:
            return None
        shard_headers: dict[str, dict[str, int]] = {}
        for shard in sorted(set(weight_map.values())):
            sizes = _safetensors_header_sizes(model_dir / shard)
            if sizes is None:
                return None
            shard_headers[shard] = sizes
        tensors: dict[str, int] = {}
        for key, shard in weight_map.items():
            size = shard_headers[shard].get(key)
            if size is None:
                return None
            tensors[key] = size
        return tensors or None
    # No index: only a single-file checkpoint is unambiguous. Multiple unindexed
    # `*.safetensors` files may be auxiliary shards (for example Engram tables), so stay
    # unknown instead of charging them all to device HBM.
    shard_paths = sorted(model_dir.glob("*.safetensors"))
    if len(shard_paths) != 1:
        return None
    return _safetensors_header_sizes(shard_paths[0]) or None


def _detect_modelslim_precision(model_dir: Path) -> str | None:
    """Detect a pre-quantized ModelSlim checkpoint's scheme from its metadata files."""
    description = model_dir / "quant_model_description.json"
    if description.is_file():
        try:
            raw = json.loads(description.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw = None
        if isinstance(raw, dict):
            counts: dict[str, int] = {}
            for value in raw.values():
                if not isinstance(value, str):
                    continue
                scheme = _normalize_quant_scheme(value)
                if scheme in ("w4a8", "w8a8"):
                    counts[scheme] = counts.get(scheme, 0) + 1
            if counts:
                return max(counts, key=lambda key: (counts[key], key))
    for name in ("quantize_config.json", "quant_config.json"):
        path = model_dir / name
        if not path.is_file():
            continue
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(raw, dict):
            continue
        for field in ("model_quant_type", "quant_type", "quant_method", "format"):
            scheme = _normalize_quant_scheme(raw.get(field))
            if scheme in ("w4a8", "w8a8"):
                return scheme
    if (model_dir / "quant_model_weights.safetensors.index.json").is_file():
        return "modelslim"
    return None


def _is_prequantized_checkpoint(model_dir: Path, precision: str) -> bool:
    if precision.strip().lower() in _PREQUANTIZED_PRECISIONS:
        return True
    return _detect_modelslim_precision(model_dir) is not None


def _model_text_config(model_dir: Path) -> dict[str, Any]:
    try:
        raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    text_cfg = raw.get("text_config")
    return text_cfg if isinstance(text_cfg, dict) else raw


def _resolve_dense_tp_divisor(
    backend: str,
    model_type: str,
    runtime_config: WorkerRuntimeConfig | None,
    world_size: int,
) -> int:
    """Per-device divisor for dense (TP-sharded) tensors.

    DeepSeek-V4.1 on Ascend splits attention into DP groups while routed experts use
    full EP, so the dense divisor can be smaller than `world_size`.
    """
    world = max(world_size, 1)
    if backend != "ascend" or model_type != "deepseek_v41":
        return world
    enable_dp = bool(getattr(runtime_config, "ascend_enable_dp_attn", True))
    requested_dp = int(getattr(runtime_config, "ascend_dp_size", 0) or 0)
    if not enable_dp or requested_dp == 1:
        return world
    if world == 16:
        return 4 if requested_dp == 4 else 8
    if world == 8:
        if requested_dp == 2:
            return 4
        # Ascend 950 auto-DP would pick DP=2 x TP=4; preflight does not know the SoC,
        # so keep the conservative TP=8 divisor for auto mode.
        return 8
    return world


def _is_vision_key(key: str) -> bool:
    k = key.lower()
    tokens = k.split(".")
    if any(tok in ("vision", "visual", "aligner") for tok in tokens):
        return True
    if "vision" in k or "visual" in k or "aligner" in k:
        return True
    return k in ("image_start", "image_newline", "image_end") or k.startswith("image_")


def _is_spec_draft_key(key: str) -> bool:
    k = key.lower()
    tokens = k.split(".")
    if tokens and tokens[0] in _SPEC_ROOT_TOKENS:
        return True
    if len(tokens) > 1 and tokens[0] == "model" and (
        tokens[1] in _SPEC_ROOT_TOKENS or tokens[1].startswith("dfly")
    ):
        return True
    return "markov_head" in k or ".dfly_layers." in k or ".dspark." in k


def _is_engram_key(key: str) -> bool:
    return "engram" in key.lower()


def _is_engram_table_key(key: str) -> bool:
    """Engram hash-table tensors: the only Engram weights that host offload moves."""
    k = key.lower()
    return "engram" in k and (
        "engram.embed." in k or "multi_head_embedding.embedding.weight" in k
    )


def _is_ple_key(key: str) -> bool:
    k = key.lower()
    return "ple_embedding" in k or ".ple." in k or k.startswith("ple.")


def _is_expert_key(key: str) -> bool:
    k = key.lower()
    if "shared_expert" in k:
        return False
    return "experts" in k.split(".")


def _is_embedding_key(key: str) -> bool:
    k = key.lower()
    if "markov_head" in k:
        return False
    if k in ("embed.weight", "model.embed_tokens.weight"):
        return True
    return k.endswith(".embed_tokens.weight") or k.endswith(".embed.weight")


def _is_replicated_key(key: str) -> bool:
    k = key.lower()
    if _is_embedding_key(k):
        return True
    if k == "embed_scale" or k.endswith(".embed_scale"):
        return True
    if k.endswith("norm.weight") or k.endswith("norm.bias") or ".norm." in k:
        return True
    if any(
        tok in k
        for tok in (
            "layernorm",
            "hc_",
            "hyper_connection",
            "e_score_correction_bias",
            "attn_sink",
            "sinks",
            "a_log",
            "dt_bias",
            "norm_key",
            "norm_query",
            "norm_conv",
            # DeepSeek MLA projections loaded in full on every rank.
            ".attn.wq_a.",
            ".attn.wkv.",
            ".attn.compressor.",
            ".attn.indexer.",
        )
    ):
        return True
    if (
        k.endswith(".gate.weight")
        or k.endswith(".gate.bias")
        or k.endswith("shared_expert_gate.weight")
    ):
        return True
    return "bias" in k


def _classify_weight_key(key: str) -> str:
    if _is_spec_draft_key(key):
        return "spec_draft"
    if _is_vision_key(key):
        return "vision"
    if _is_engram_key(key):
        if _is_engram_table_key(key):
            return "engram"
        k = key.lower()
        if "value_proj" in k or "key_projs" in k:
            return "tp_sharded"
        return "replicated"
    if _is_ple_key(key):
        return "ple"
    if _is_expert_key(key):
        return "experts"
    if _is_replicated_key(key):
        return "replicated"
    return "tp_sharded"


def _resolve_engram_policy(
    *,
    backend: str,
    model_type: str,
    precision: str,
    runtime_config: WorkerRuntimeConfig | None,
    world_size: int,
    text_cfg: dict[str, Any],
) -> tuple[float, str | None]:
    """Return `(resident_fraction, note)`; `0.0` means Engram tables stay on host memory."""
    world = max(world_size, 1)
    if model_type in _HY4_MODEL_TYPES:
        if bool(getattr(runtime_config, "hy4_engram_host_offload", True)):
            return 0.0, "engram on UVA host memory (XENGINE_HY4_ENGRAM_HOST_OFFLOAD)"
        return 1.0, None
    if model_type != "deepseek_v41":
        return 1.0, None
    if backend == "sm120":
        return 0.0, "engram on UVA pinned host memory (SM120 loader)"
    if backend != "ascend":
        return 1.0, None
    if bool(getattr(runtime_config, "ascend_enable_engram_cpu_offload", False)):
        return 0.0, "engram CPU offload (XENGINE_ASCEND_ENGRAM_CPU_OFFLOAD)"
    raw_rows = text_cfg.get("engram_num_embeddings")
    rows: list[int] = []
    if isinstance(raw_rows, (list, tuple)):
        for value in raw_rows:
            parsed = _positive_int(value)
            if parsed is not None:
                rows.append(parsed)
    else:
        parsed = _positive_int(raw_rows)
        if parsed is not None:
            rows.append(parsed)
    if not rows:
        return 1.0, None
    mxfp4 = "mxfp4" in precision.lower()
    if world >= 8 and mxfp4:
        max_rows = 60_000_000
    elif world >= 16:
        max_rows = 30_000_000
    else:
        max_rows = 10_000_000
    total_rows = 0
    resident_rows = 0
    for total in rows:
        per_rank = (total + world - 1) // world
        total_rows += per_rank
        resident_rows += min(per_rank, max_rows)
    if total_rows == 0:
        return 1.0, None
    fraction = resident_rows / float(total_rows)
    if fraction >= 1.0:
        return 1.0, None
    if fraction <= 0.0:
        return 0.0, "engram tables stay on host (max_hbm_engram_rows=0)"
    return fraction, (
        f"engram partially resident: {resident_rows} of {total_rows} rows/device fit "
        f"under max_hbm_engram_rows={max_rows}"
    )


def _resolve_ple_offload(
    *,
    backend: str,
    model_type: str,
    precision: str,
    runtime_config: WorkerRuntimeConfig | None,
    world_size: int,
    total_vram_gib: float | None,
    ple_bytes: int,
) -> tuple[bool, str | None]:
    if model_type not in _QWEN4_MODEL_TYPES:
        return False, None
    mode = str(getattr(runtime_config, "qwen4_ple_offload", "auto") or "auto").strip().lower()
    if mode in ("on", "1", "true", "yes"):
        return True, "PLE host offload (XENGINE_QWEN4_PLE_OFFLOAD=on)"
    if mode in ("off", "0", "false", "no"):
        return False, None
    total = total_vram_gib if total_vram_gib is not None else 0.0
    is_fp8 = "fp8" in precision.lower()
    is_nvfp4 = "nvfp4" in precision.lower() or "modelopt" in precision.lower()
    if backend == "sm120":
        world = max(world_size, 1)
        offload = (
            world == 1
            or (world == 2 and not is_fp8)
            or (is_nvfp4 and total < 42.0)
            or (total < 42.0 and (world == 2 or (world == 4 and not is_fp8)))
        )
        return offload, ("PLE auto host offload (SM120 heuristic)" if offload else None)
    if backend == "sail":
        local_bytes = ple_bytes / float(max(world_size, 1))
        offload = world_size <= 2 and local_bytes >= 8 * (1 << 30)
        return offload, ("PLE auto host offload (SAIL TP<=2 and local shard >= 8 GiB)" if offload else None)
    return False, None


def _resolve_expert_offload_layers(
    *,
    backend: str,
    model_type: str,
    precision: str,
    runtime_config: WorkerRuntimeConfig | None,
    world_size: int,
    num_layers: int,
    total_vram_gib: float | None,
) -> tuple[str, int]:
    """Return `(kind, count)`; kind is `none`, `first` (layers 0..N-1) or `last` (L-N..L-1)."""
    if backend != "sm120" or num_layers <= 0:
        return "none", 0
    if model_type == "deepseek_v41":
        layers = int(getattr(runtime_config, "dsv41_host_expert_layers", 0) or 0)
        count = max(0, min(layers, num_layers))
        return ("first", count) if count > 0 else ("none", 0)
    if model_type in _QWEN4_MODEL_TYPES:
        configured = int(getattr(runtime_config, "qwen4_expert_offload_layers", -1))
        if configured >= 0:
            count = min(configured, num_layers)
        elif world_size == 1 and (total_vram_gib is None or total_vram_gib < 42.0):
            is_fp8 = "fp8" in precision.lower()
            count = min(16 if is_fp8 else 32, num_layers)
        else:
            count = 0
        return ("last", count) if count > 0 else ("none", 0)
    return "none", 0


def _expert_layer_offloaded(key: str, kind: str, count: int, num_layers: int) -> bool:
    if kind == "none" or count <= 0 or num_layers <= 0:
        return False
    match = _LAYER_INDEX_RE.search(key.lower())
    if match is None:
        return False
    layer = int(match.group(1))
    if kind == "first":
        return layer < count
    return layer >= num_layers - count


@dataclass(frozen=True)
class WeightFootprint:
    """Advisory per-device weight footprint estimate and its billing breakdown."""

    estimated_device_bytes: int
    total_weight_bytes: int
    buckets_bytes: dict[str, int]
    per_device_buckets_bytes: dict[str, int]
    excluded_bytes: dict[str, int]
    source: str
    device_total_bytes: int | None
    device_free_bytes: int | None
    available_bytes: int | None
    available_basis: str | None
    notes: tuple[str, ...]
    prequantized: bool

    @property
    def coarse(self) -> bool:
        return self.source == "index-total-coarse"

    @property
    def fraction_of_available(self) -> float | None:
        if not self.available_bytes:
            return None
        return self.estimated_device_bytes / float(self.available_bytes)

    def to_dict(self) -> dict[str, Any]:
        def gib(value: int | None) -> float | None:
            return None if value is None else round(value / float(1 << 30), 3)

        fraction = self.fraction_of_available
        return {
            "estimated_device_gib": gib(self.estimated_device_bytes),
            "total_weight_gib": gib(self.total_weight_bytes),
            "source": self.source,
            "buckets_gib": {role: gib(value) for role, value in self.buckets_bytes.items()},
            "per_device_buckets_gib": {
                role: gib(value) for role, value in self.per_device_buckets_bytes.items()
            },
            "excluded_gib": {role: gib(value) for role, value in self.excluded_bytes.items()},
            "device_total_gib": gib(self.device_total_bytes),
            "device_free_gib": gib(self.device_free_bytes),
            "available_gib": gib(self.available_bytes),
            "available_basis": self.available_basis,
            "fraction_of_available": None if fraction is None else round(fraction, 4),
            "capacity_threshold_fraction": _WEIGHT_BUDGET_FRACTION,
            "advisory_threshold_fraction": round(_WEIGHT_ADVISORY_THRESHOLD_FRACTION, 4),
            "prequantized": self.prequantized,
            "notes": list(self.notes),
        }


def estimate_weight_footprint(
    model_dir: Path,
    *,
    backend: str | None = None,
    model_type: str = "",
    precision: str = "unknown",
    runtime_config: WorkerRuntimeConfig | None = None,
    world_size: int = 8,
    pp_size: int = 1,
    spec_method: str = "none",
    device_total_bytes: int | None = None,
    device_free_bytes: int | None = None,
) -> WeightFootprint | None:
    """Estimate per-device weight HBM from safetensors headers and runtime offload settings.

    Returns `None` when neither shard headers nor an index `total_size` are available.
    This is an advisory estimate only: it never raises and never turns into an error.
    """
    del pp_size  # Every verified matrix cell is PP=1; per-stage partitioning is not modelled.
    world = max(int(world_size), 1)
    resolved_backend = str(backend or "sm120").strip().lower()
    resolved_model_type = str(model_type or "").strip()
    norm_precision = str(precision or "unknown").strip().lower()
    norm_spec = str(spec_method or "none").strip().lower()
    total_device = _positive_int(device_total_bytes)
    free_device = _positive_int(device_free_bytes)
    if free_device is not None:
        available = free_device
        basis: str | None = "free"
    elif total_device is not None:
        available = total_device
        basis = "total"
    else:
        available = None
        basis = None
    total_vram_gib = (total_device / float(1 << 30)) if total_device is not None else None
    prequantized = _is_prequantized_checkpoint(model_dir, norm_precision)
    notes: list[str] = []

    tensors = _collect_tensor_sizes(model_dir)
    if tensors is None:
        total = estimate_weight_bytes(model_dir)
        if total is None:
            return None
        per_device = int(total / world)
        notes.append("(coarse) shard headers unavailable; using metadata.total_size / world_size")
        return WeightFootprint(
            estimated_device_bytes=per_device,
            total_weight_bytes=total,
            buckets_bytes={"coarse": total},
            per_device_buckets_bytes={"coarse": per_device},
            excluded_bytes={},
            source="index-total-coarse",
            device_total_bytes=total_device,
            device_free_bytes=free_device,
            available_bytes=available,
            available_basis=basis,
            notes=tuple(notes),
            prequantized=prequantized,
        )

    text_cfg = _model_text_config(model_dir)
    num_layers = 0
    raw_layers = text_cfg.get("num_hidden_layers")
    if isinstance(raw_layers, int) and not isinstance(raw_layers, bool) and raw_layers > 0:
        num_layers = raw_layers
    tp_divisor = _resolve_dense_tp_divisor(
        resolved_backend, resolved_model_type, runtime_config, world
    )
    spec_loaded = norm_spec in _SPEC_ENABLED_METHODS
    disable_vision = bool(getattr(runtime_config, "disable_vision", False))
    engram_fraction, engram_note = _resolve_engram_policy(
        backend=resolved_backend,
        model_type=resolved_model_type,
        precision=norm_precision,
        runtime_config=runtime_config,
        world_size=world,
        text_cfg=text_cfg,
    )
    if engram_note:
        notes.append(engram_note)

    buckets: dict[str, int] = {role: 0 for role in _WEIGHT_ROLES}
    classified: list[tuple[str, str, int]] = []
    for key, nbytes in tensors.items():
        role = _classify_weight_key(key)
        buckets[role] += nbytes
        classified.append((key, role, nbytes))

    ple_offload, ple_note = _resolve_ple_offload(
        backend=resolved_backend,
        model_type=resolved_model_type,
        precision=norm_precision,
        runtime_config=runtime_config,
        world_size=world,
        total_vram_gib=total_vram_gib,
        ple_bytes=buckets["ple"],
    )
    if ple_note:
        notes.append(ple_note)
    expert_offload_kind, expert_offload_count = _resolve_expert_offload_layers(
        backend=resolved_backend,
        model_type=resolved_model_type,
        precision=norm_precision,
        runtime_config=runtime_config,
        world_size=world,
        num_layers=num_layers,
        total_vram_gib=total_vram_gib,
    )
    if expert_offload_kind != "none":
        notes.append(
            f"{expert_offload_count} host-expert layer(s) excluded ({expert_offload_kind})"
        )
    host_embedding = (
        resolved_backend == "sm120"
        and resolved_model_type == "deepseek_v41"
        and bool(getattr(runtime_config, "dsv41_host_embedding", False))
    )
    if host_embedding:
        notes.append("embedding table on host memory (XENGINE_DSV41_HOST_EMBEDDING)")

    excluded: dict[str, int] = {role: 0 for role in _WEIGHT_ROLES}
    per_device_float: dict[str, float] = {role: 0.0 for role in _WEIGHT_ROLES}
    for key, role, nbytes in classified:
        lower = key.lower()
        divisor = 1
        resident_fraction = 1.0
        if role == "spec_draft":
            if not spec_loaded:
                excluded[role] += nbytes
                continue
            divisor = world if _is_expert_key(key) else tp_divisor
        elif role == "vision":
            if disable_vision:
                excluded[role] += nbytes
                continue
        elif role == "engram":
            if engram_fraction <= 0.0:
                excluded[role] += nbytes
                continue
            divisor = world
            resident_fraction = engram_fraction
        elif role == "ple":
            if ple_offload:
                excluded[role] += nbytes
                continue
            divisor = world
        elif role == "experts":
            if _expert_layer_offloaded(key, expert_offload_kind, expert_offload_count, num_layers):
                # DeepSeek SM120 keeps block scales resident; only packed weights go to host.
                keeps_scale = resolved_model_type == "deepseek_v41" and (
                    "scale" in lower or "offset" in lower
                )
                if not keeps_scale:
                    excluded[role] += nbytes
                    continue
            divisor = world
        elif role == "replicated":
            if host_embedding and _is_embedding_key(key):
                excluded[role] += nbytes
                continue
        else:  # tp_sharded
            divisor = tp_divisor
        if resident_fraction < 1.0:
            excluded[role] += int(round(nbytes * (1.0 - resident_fraction)))
        per_device_float[role] += nbytes * resident_fraction / float(max(divisor, 1))

    per_device_buckets = {role: int(round(value)) for role, value in per_device_float.items()}
    return WeightFootprint(
        estimated_device_bytes=int(round(sum(per_device_float.values()))),
        total_weight_bytes=sum(buckets.values()),
        buckets_bytes=buckets,
        per_device_buckets_bytes=per_device_buckets,
        excluded_bytes=excluded,
        source="safetensors-headers",
        device_total_bytes=total_device,
        device_free_bytes=free_device,
        available_bytes=available,
        available_basis=basis,
        notes=tuple(notes),
        prequantized=prequantized,
    )


def _weight_footprint_warnings(fp: WeightFootprint) -> list[str]:
    messages: list[str] = []
    if fp.coarse:
        messages.append(
            "weight footprint estimate is (coarse): shard headers were unavailable, so "
            "metadata.total_size was divided by world_size without per-tensor sharding or "
            "offload modelling; actual per-device usage may differ"
        )
    fraction = fp.fraction_of_available
    if fraction is None:
        return messages
    est_gib = fp.estimated_device_bytes / float(1 << 30)
    avail_gib = fp.available_bytes / float(1 << 30)
    basis_label = (
        "free HBM reported by the device"
        if fp.available_basis == "free"
        else "total HBM configured for the device"
    )
    source = f"source={fp.source}" + (" (coarse)" if fp.coarse else "")
    if fraction > _WEIGHT_BUDGET_FRACTION:
        reason = (
            f"estimated weight footprint {est_gib:.1f} GiB/device is {fraction * 100:.1f}% of "
            f"{avail_gib:.1f} GiB {basis_label} ({source}), above the 90% capacity threshold"
        )
        if (
            fp.device_free_bytes is not None
            and fp.device_total_bytes is not None
            and fp.device_free_bytes < fp.device_total_bytes
        ):
            reason += (
                f"; the device reports {fp.device_free_bytes / float(1 << 30):.1f} GiB free of "
                f"{fp.device_total_bytes / float(1 << 30):.1f} GiB total, so another process may "
                "hold HBM"
            )
    elif fraction > _WEIGHT_ADVISORY_THRESHOLD_FRACTION:
        reason = (
            f"estimated weight footprint {est_gib:.1f} GiB/device is {fraction * 100:.1f}% of "
            f"{avail_gib:.1f} GiB {basis_label} ({source}), above the 81% advisory threshold "
            "(90% of available HBM)"
        )
    else:
        return messages
    advice = (
        "Reduce per-device weight with offload knobs (for example "
        "XENGINE_ASCEND_ENGRAM_CPU_OFFLOAD=1, XENGINE_DSV41_HOST_EXPERT_LAYERS, "
        "XENGINE_QWEN4_PLE_OFFLOAD, XENGINE_QWEN4_EXPERT_OFFLOAD_LAYERS, XENGINE_DISABLE_VISION), "
        "use more devices, or verify the actual load; this preflight estimate never blocks startup."
    )
    quant_note = (
        "Checkpoint appears pre-quantized, so on-disk size is close to its resident size."
        if fp.prequantized
        else "Checkpoint is not detected as pre-quantized; online quantization may shrink the "
        "resident footprint."
    )
    messages.append(f"{reason}; {advice} {quant_note}")
    return messages


def _format_weight_footprint_line(payload: dict[str, Any]) -> str:
    est = payload.get("estimated_device_gib")
    total = payload.get("total_weight_gib")
    source = payload.get("source")
    parts = [
        f"estimated={est:.1f} GiB/device" if isinstance(est, (int, float)) else f"estimated={est}",
        f"total={total:.1f} GiB" if isinstance(total, (int, float)) else f"total={total}",
        f"source={source}",
    ]
    if source == "safetensors-headers":
        buckets = payload.get("buckets_gib") or {}
        buckets_txt = ", ".join(
            f"{role}={value:.1f}" for role, value in buckets.items() if value
        )
        if buckets_txt:
            parts.append(f"buckets_gib={{ {buckets_txt} }}")
        excluded = payload.get("excluded_gib") or {}
        excluded_txt = ", ".join(
            f"{role}={value:.1f}" for role, value in excluded.items() if value
        )
        if excluded_txt:
            parts.append(f"excluded_gib={{ {excluded_txt} }}")
    else:
        parts.append("(coarse)")
    available = payload.get("available_gib")
    if isinstance(available, (int, float)):
        fraction = payload.get("fraction_of_available")
        pct = f" ({fraction * 100:.1f}% of available)" if isinstance(fraction, (int, float)) else ""
        parts.append(
            f"available_hbm={available:.1f} GiB[{payload.get('available_basis')}]{pct}"
        )
    device_free = payload.get("device_free_gib")
    device_total = payload.get("device_total_gib")
    if isinstance(device_free, (int, float)) and isinstance(device_total, (int, float)):
        parts.append(f"device_mem=free {device_free:.1f} GiB / total {device_total:.1f} GiB")
    notes = payload.get("notes") or []
    if notes:
        parts.append("notes=" + "; ".join(str(note) for note in notes))
    return ", ".join(parts)


def inspect_model_config(model_dir: Path) -> dict[str, Any]:
    """Read key metadata fields from `<model_dir>/config.json` without loading weights."""
    config_path = model_dir / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"model config.json not found at {config_path}")
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{config_path} must contain a JSON object")
    text_cfg = raw.get("text_config") if isinstance(raw.get("text_config"), dict) else {}
    model_type = str(raw.get("model_type") or text_cfg.get("model_type") or "").strip()
    quant_cfg = raw.get("quantization_config") or text_cfg.get("quantization_config")
    declared_precision = ""
    if isinstance(quant_cfg, dict):
        declared_precision = _normalize_precision(
            quant_cfg.get("quant_method")
            or quant_cfg.get("format")
            or quant_cfg.get("quant_algo")
            or ""
        )
    if declared_precision in _PREQUANTIZED_PRECISIONS or declared_precision in ("bf16", "fp16"):
        precision = declared_precision
    else:
        # Generic framework markers such as `quant_method="ascend"` do not describe
        # the stored scheme; ModelSlim metadata (when present) is authoritative.
        modelslim_precision = _detect_modelslim_precision(model_dir)
        if modelslim_precision is not None:
            precision = modelslim_precision
        else:
            precision = _normalize_precision(
                raw.get("torch_dtype")
                or raw.get("dtype")
                or text_cfg.get("torch_dtype")
                or text_cfg.get("dtype")
                or "bf16"
            )
    return {
        "model_type": model_type,
        "architectures": raw.get("architectures") or [],
        "precision": precision,
        "num_hidden_layers": raw.get("num_hidden_layers") or text_cfg.get("num_hidden_layers"),
        "vocab_size": raw.get("vocab_size") or text_cfg.get("vocab_size"),
        "has_tokenizer_json": (
            (model_dir / "tokenizer.json").is_file()
            or (model_dir / "tokenizer-compat" / "tokenizer.json").is_file()
        ),
    }


@dataclass(frozen=True)
class StartupDiagnostics:
    """Structured preflight report emitted before loading GPU weights."""

    backend: str
    model_type: str
    runner_class: str | None
    precision: str
    world_size: int
    pp_size: int
    tp_size: int
    spec_method: str
    device_capability: tuple[int, int] | None
    num_kv_pages: int | None
    max_pages_per_seq: int | None
    page_block_tokens: int | None
    errors: tuple[str, ...]
    warnings: tuple[str, ...]
    weight_footprint: WeightFootprint | None = None

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["ok"] = self.ok
        payload["weight_footprint"] = (
            self.weight_footprint.to_dict() if self.weight_footprint is not None else None
        )
        return payload

    def format_report(self) -> str:
        status = "PASS" if self.ok else "FAIL"
        lines = [
            f"[xengine-preflight] status={status} backend={self.backend} "
            f"model_type={self.model_type!r} runner={self.runner_class or 'NONE'} "
            f"precision={self.precision} topology=PP{self.pp_size}xTP{self.tp_size} "
            f"(world_size={self.world_size}) spec={self.spec_method} "
            "vllm=not-required"
        ]
        if self.device_capability is not None:
            lines.append(
                f"[xengine-preflight] device_capability=sm_{self.device_capability[0]}{self.device_capability[1]}"
            )
        if (
            self.num_kv_pages is not None
            and self.max_pages_per_seq is not None
            and self.page_block_tokens is not None
        ):
            max_ctx = self.max_pages_per_seq * self.page_block_tokens
            total_kv_toks = self.num_kv_pages * self.page_block_tokens
            lines.append(
                f"[xengine-preflight] kv_geometry: num_kv_pages={self.num_kv_pages} "
                f"({total_kv_toks} tokens), max_pages_per_seq={self.max_pages_per_seq} "
                f"(max_ctx={max_ctx} tokens, block={self.page_block_tokens})"
            )
        if self.weight_footprint is not None:
            lines.append(
                "[xengine-preflight] weight_footprint: "
                + _format_weight_footprint_line(self.weight_footprint.to_dict())
            )
        for warn in self.warnings:
            lines.append(f"[xengine-preflight] WARNING: {warn}")
        for err in self.errors:
            lines.append(f"[xengine-preflight] ERROR: {err}")
        return "\n".join(lines)


def run_startup_diagnostics(
    *,
    model_dir: Path | None = None,
    model_type: str | None = None,
    precision: str | None = None,
    backend: str | None = None,
    runtime_config: WorkerRuntimeConfig | None = None,
    world_size: int = 8,
    pp_size: int = 1,
    spec_method: str = "none",
    device_capability: tuple[int, int] | None = None,
    num_kv_pages: int | None = None,
    max_pages_per_seq: int | None = None,
    page_block_tokens: int | None = None,
    device_total_bytes: int | None = None,
    device_free_bytes: int | None = None,
    device_hbm_gib: float | None = None,
) -> StartupDiagnostics:
    """Validate `(backend, model_type, precision, topology, spec)` before weight load.

    `device_total_bytes` and `device_free_bytes` come from the live device
    (`mem_get_info`), while `device_hbm_gib` lets the offline CLI supply a total HBM size.
    Weight-footprint findings are always advisory warnings; they never fail preflight.
    """
    errors: list[str] = []
    warnings: list[str] = []
    weight_footprint: WeightFootprint | None = None

    resolved_model_type = (model_type or "").strip()
    resolved_precision = (precision or "unknown").strip().lower()
    if model_dir is not None:
        try:
            meta = inspect_model_config(model_dir)
            if not resolved_model_type:
                resolved_model_type = meta["model_type"]
            if resolved_precision == "unknown":
                resolved_precision = meta["precision"]
            if not meta["has_tokenizer_json"]:
                warnings.append(
                    f"tokenizer.json not found in {model_dir}; HTTP serving requires tokenizer.json"
                )
        except Exception as exc:
            errors.append(f"failed to inspect model_dir={model_dir}: {exc}")

    if backend is not None and backend != "auto":
        if backend == "npu":
            resolved_backend = "ascend"
        elif backend in ("bw1000", "hip"):
            resolved_backend = "dcu"
        else:
            resolved_backend = backend
    elif runtime_config is not None:
        resolved_backend = runtime_config.resolve_backend(device_capability)
    elif device_capability == (8, 0):
        resolved_backend = "sail"
    else:
        resolved_backend = "sm120"

    runner_class: str | None = None
    cap: BackendCapability | None = None
    if not resolved_model_type:
        errors.append("model_type could not be determined from config.json or arguments")
    else:
        try:
            cap = lookup_capability(resolved_backend, resolved_model_type)
            runner_class = cap.runner_class
        except UnsupportedCombinationError as exc:
            errors.append(str(exc))

    if pp_size <= 0 or world_size <= 0 or world_size % pp_size != 0:
        errors.append(
            f"invalid parallelism topology: world_size={world_size} must be positive and divisible by pp_size={pp_size}"
        )
        tp_size = max(world_size, 1)
    else:
        tp_size = world_size // pp_size

    norm_spec = (spec_method or "none").strip().lower()
    if cap is not None:
        if world_size not in cap.supported_world_sizes:
            errors.append(
                f"world_size={world_size} is not verified for ({cap.backend}, {resolved_model_type}); "
                f"supported world_sizes={cap.supported_world_sizes}"
            )
        if pp_size not in cap.supported_pp_sizes:
            errors.append(
                f"pp_size={pp_size} is not verified for ({cap.backend}, {resolved_model_type}); "
                f"supported pp_sizes={cap.supported_pp_sizes}"
            )
        if norm_spec not in cap.supports_spec_methods:
            errors.append(
                f"spec_method={norm_spec!r} is not supported for ({cap.backend}, {resolved_model_type}); "
                f"supported={cap.supports_spec_methods}"
            )
        if (
            page_block_tokens is not None
            and cap.required_page_block_tokens is not None
            and page_block_tokens != cap.required_page_block_tokens
        ):
            errors.append(
                f"page_block_tokens={page_block_tokens} is not supported for "
                f"({cap.backend}, {resolved_model_type}); "
                f"{cap.runner_class} requires page_block_tokens={cap.required_page_block_tokens}"
            )
        if (
            resolved_precision != "unknown"
            and resolved_precision not in cap.supported_precisions
        ):
            warnings.append(
                f"precision={resolved_precision!r} is outside verified set {cap.supported_precisions} "
                f"for ({cap.backend}, {resolved_model_type})"
            )
        if model_dir is not None:
            total_bytes = _positive_int(device_total_bytes)
            free_bytes = _positive_int(device_free_bytes)
            if total_bytes is None and device_hbm_gib is not None and free_bytes is None:
                if device_hbm_gib > 0:
                    total_bytes = int(round(device_hbm_gib * (1 << 30)))
            try:
                weight_footprint = estimate_weight_footprint(
                    model_dir,
                    backend=resolved_backend,
                    model_type=resolved_model_type,
                    precision=resolved_precision,
                    runtime_config=runtime_config,
                    world_size=world_size,
                    pp_size=pp_size,
                    spec_method=norm_spec,
                    device_total_bytes=total_bytes,
                    device_free_bytes=free_bytes,
                )
            except Exception as exc:  # pragma: no cover - defensive guard
                weight_footprint = None
                warnings.append(f"weight footprint estimate skipped: {exc}")
            if weight_footprint is not None:
                warnings.extend(_weight_footprint_warnings(weight_footprint))
        if device_capability is not None:
            if cap.backend == "sm120" and device_capability[0] < 12:
                warnings.append(
                    f"sm120 backend expects CC >= 12.0, detected sm_{device_capability[0]}{device_capability[1]}"
                )
            elif cap.backend == "sail" and device_capability != (8, 0):
                warnings.append(
                    f"sail backend targets PPU-ZW810E (CC 8.0), detected sm_{device_capability[0]}{device_capability[1]}"
                )

    return StartupDiagnostics(
        backend=resolved_backend,
        model_type=resolved_model_type,
        runner_class=runner_class,
        precision=resolved_precision,
        world_size=world_size,
        pp_size=pp_size,
        tp_size=tp_size,
        spec_method=norm_spec,
        device_capability=device_capability,
        num_kv_pages=num_kv_pages,
        max_pages_per_seq=max_pages_per_seq,
        page_block_tokens=page_block_tokens,
        errors=tuple(errors),
        warnings=tuple(warnings),
        weight_footprint=weight_footprint,
    )


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run xengine startup preflight diagnostics and print capability checks."
    )
    parser.add_argument("--model-dir", type=Path, default=None, help="Path to HF model directory")
    parser.add_argument("--model-type", type=str, default=None, help="Explicit model_type override")
    parser.add_argument(
        "--backend",
        choices=("auto", "sm120", "sail", "ascend", "dcu"),
        default="auto",
        help="Target backend (default: auto)",
    )
    parser.add_argument("--world-size", type=int, default=8)
    parser.add_argument("--pp-size", type=int, default=1)
    parser.add_argument("--spec-method", type=str, default="none")
    parser.add_argument("--page-block-tokens", type=int, default=None)
    parser.add_argument(
        "--device-hbm-gib",
        type=float,
        default=None,
        help=(
            "Offline mode: total HBM per device in GiB used for the advisory weight "
            "footprint estimate (default: no capacity check)"
        ),
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON report")
    parser.add_argument(
        "--render-markdown",
        action="store_true",
        help="Print the canonical Markdown support matrix table and exit 0",
    )
    args = parser.parse_args(argv)

    if args.render_markdown:
        print(render_support_matrix_markdown())
        return 0

    diag = run_startup_diagnostics(
        model_dir=args.model_dir,
        model_type=args.model_type,
        backend=args.backend,
        world_size=args.world_size,
        pp_size=args.pp_size,
        spec_method=args.spec_method,
        page_block_tokens=args.page_block_tokens,
        device_hbm_gib=args.device_hbm_gib,
    )
    if args.json:
        print(json.dumps(diag.to_dict(), indent=2))
    else:
        print(diag.format_report())
    return 0 if diag.ok else 1


if __name__ == "__main__":
    raise SystemExit(_main())
