from __future__ import annotations

from xengine_worker.kernels_ascend.dsv41_ascend_ops import cast_weight_nz
from xengine_worker.kernels_ascend.qwen4_ascend_ops.bridge_init import (
    build_qwen4_neox_cos_sin_table,
    _gemma_rmsnorm_neox_rope64,
    qwen4_qsa_prologue_multimodal,
)
from xengine_worker.kernels_ascend.qwen4_ascend_ops.bridge_qsa_moe import (
    Qwen4AscendOps,
)
from xengine_worker.kernels_ascend.qwen4_ascend_ops.moe_ops import (
    Qwen4MixMoeWorkspace,
    quant_pack_qwen4_w8a8_nz,
    pack_qwen4_prequant_w8a8_nz,
    get_qwen4_ascend_ops,
    _is_ascend_950,
    _qwen4_moe_unpermute_safe,
    qwen4_moe_w8a8_grouped_matmul,
    qwen4_moe_bf16_grouped_matmul,
)
from xengine_worker.kernels_ascend.qwen4_ascend_ops.gdn_prefill import (
    select_qwen4_wy_cube_scan_blk_sz,
    Qwen4ApcGdnGraphCache,
    qwen4_gdn_chunk_prefill_npu,
    Qwen4WyPrefillGroup,
    build_qwen4_wy_prefill_plan,
    qwen4_gdn_wy_prefill_npu,
)
from xengine_worker.kernels_ascend.qwen4_ascend_ops.qsa_prefill import (
    build_qwen4_contig_kv_slots_i64,
    qwen4_qsa_prefill_dense_fia,
    QsaSparsePrefillPlan,
    build_qwen4_qsa_sparse_prefill_plan,
    qwen4_qsa_prefill_sparse_fia,
    choose_qsa_splitk,
)

__all__ = [
    "cast_weight_nz",
    "build_qwen4_neox_cos_sin_table",
    "_gemma_rmsnorm_neox_rope64",
    "qwen4_qsa_prologue_multimodal",
    "Qwen4AscendOps",
    "Qwen4MixMoeWorkspace",
    "quant_pack_qwen4_w8a8_nz",
    "pack_qwen4_prequant_w8a8_nz",
    "get_qwen4_ascend_ops",
    "_is_ascend_950",
    "_qwen4_moe_unpermute_safe",
    "qwen4_moe_w8a8_grouped_matmul",
    "qwen4_moe_bf16_grouped_matmul",
    "select_qwen4_wy_cube_scan_blk_sz",
    "Qwen4ApcGdnGraphCache",
    "qwen4_gdn_chunk_prefill_npu",
    "Qwen4WyPrefillGroup",
    "build_qwen4_wy_prefill_plan",
    "qwen4_gdn_wy_prefill_npu",
    "build_qwen4_contig_kv_slots_i64",
    "qwen4_qsa_prefill_dense_fia",
    "QsaSparsePrefillPlan",
    "build_qwen4_qsa_sparse_prefill_plan",
    "qwen4_qsa_prefill_sparse_fia",
    "choose_qsa_splitk",
]
