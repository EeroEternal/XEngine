# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Advisory per-device weight footprint estimation from safetensors shard headers."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import struct
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from xengine_worker.env_config import WorkerRuntimeConfig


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


def _non_negative_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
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
        if not isinstance(offsets, list | tuple) or len(offsets) != 2:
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
    if isinstance(raw_rows, list | tuple):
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
        if self.available_bytes is None or self.available_bytes <= 0:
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
    free_device = _non_negative_int(device_free_bytes)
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


def _weight_footprint_capacity_warnings(fp: WeightFootprint) -> list[str]:
    """Return capacity/headroom advisory warnings for `fp` (excluding coarse-source notices)."""
    if fp.available_bytes is None:
        return []
    est_gib = fp.estimated_device_bytes / float(1 << 30)
    avail_gib = fp.available_bytes / float(1 << 30)
    basis_label = (
        "free HBM reported by the device"
        if fp.available_basis == "free"
        else "total HBM configured for the device"
    )
    source = f"source={fp.source}" + (" (coarse)" if fp.coarse else "")
    fraction = fp.fraction_of_available
    if fp.available_bytes == 0:
        if fp.estimated_device_bytes <= 0:
            return []
        reason = (
            f"estimated weight footprint {est_gib:.1f} GiB/device cannot fit in "
            f"0.0 GiB {basis_label} ({source}), above the 90% capacity threshold"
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
    elif fraction is not None and fraction > _WEIGHT_BUDGET_FRACTION:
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
    elif fraction is not None and fraction > _WEIGHT_ADVISORY_THRESHOLD_FRACTION:
        reason = (
            f"estimated weight footprint {est_gib:.1f} GiB/device is {fraction * 100:.1f}% of "
            f"{avail_gib:.1f} GiB {basis_label} ({source}), above the 81% advisory threshold "
            "(90% of available HBM)"
        )
    else:
        return []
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
    return [f"{reason}; {advice} {quant_note}"]


def _weight_footprint_warnings(fp: WeightFootprint) -> list[str]:
    messages: list[str] = []
    if fp.coarse:
        messages.append(
            "weight footprint estimate is (coarse): shard headers were unavailable, so "
            "metadata.total_size was divided by world_size without per-tensor sharding or "
            "offload modelling; actual per-device usage may differ"
        )
    messages.extend(_weight_footprint_capacity_warnings(fp))
    return messages


def _format_weight_footprint_line(payload: dict[str, Any]) -> str:
    est = payload.get("estimated_device_gib")
    total = payload.get("total_weight_gib")
    source = payload.get("source")
    parts = [
        f"estimated={est:.1f} GiB/device" if isinstance(est, int | float) else f"estimated={est}",
        f"total={total:.1f} GiB" if isinstance(total, int | float) else f"total={total}",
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
    if isinstance(available, int | float):
        fraction = payload.get("fraction_of_available")
        pct = f" ({fraction * 100:.1f}% of available)" if isinstance(fraction, int | float) else ""
        parts.append(
            f"available_hbm={available:.1f} GiB[{payload.get('available_basis')}]{pct}"
        )
    device_free = payload.get("device_free_gib")
    device_total = payload.get("device_total_gib")
    if isinstance(device_free, int | float) and isinstance(device_total, int | float):
        parts.append(f"device_mem=free {device_free:.1f} GiB / total {device_total:.1f} GiB")
    notes = payload.get("notes") or []
    if notes:
        parts.append("notes=" + "; ".join(str(note) for note in notes))
    return ", ".join(parts)
