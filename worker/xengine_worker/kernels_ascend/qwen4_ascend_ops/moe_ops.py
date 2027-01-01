# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Qwen4-35B-A3B (`qwen4_moe`) compute kernels for Huawei Ascend 910C (`torch_npu` + Ascend C).

Shares `libxengine_ascend_ops.so` (pure C ABI, NPUGraph-safe) with `dsv41_ascend_ops.py` and
provides dedicated Ascend C kernels for:
- 4-stream Hyper-Connections (GroupedGemmaRMSNorm, down/up mix, fused combine+norm)
- Per-Layer Embedding (16-head n-gram lookup, signed-sqrt sigmoid gate, dilated k=4 d=3 conv1d)
- GatedDeltaNet (causal conv1d, UB-resident FP32 128x128 delta recurrence + RMSNorm*sigmoid(z),
  and CANN `npu_chunk_gated_delta_rule` prefill integration)
- Qwen Sparse Attention (fused prologue, Block-4 compressed-K, Block-4 ReLU indexer score,
  paged GQA + Split-K dense & sparse + FIA TND prefill)
- 256-expert Top-8 MoE (fused router + shared SwiGLU + BF16 FRACTAL_NZ `npu_grouped_matmul`)
- Fused batch state rollback and MTP helpers
"""

from __future__ import annotations


import torch

from xengine_worker.kernels_ascend.dsv41_ascend_ops import (
    cast_weight_nz,
    get_ascend_ops_extension,
    last_ascendc_error,
)
from xengine_worker.kernels_ascend.jit_build import ascendc_ops_env_enabled


from xengine_worker.kernels_ascend.qwen4_ascend_ops.bridge_qsa_moe import Qwen4AscendOps

_QWEN4_OPS_BRIDGE: Qwen4AscendOps | None = None
_QWEN4_OPS_AOT_PATH: str = ""



class Qwen4MixMoeWorkspace:
    """Pre-allocated static NPU workspace for `qwen4_mix_w8a8_moe` (reused across all layers)."""

    def __init__(
        self,
        *,
        max_tokens: int = 256,
        hidden_size: int = 2048,
        inter_size: int = 512,
        max_slots: int = 768,
        device: torch.device,
    ) -> None:
        self.max_tokens = int(max_tokens)
        self.max_slots = max(int(max_slots), 768)
        eff_slots = self.max_slots
        self.x_i8 = torch.empty((max_tokens, hidden_size), dtype=torch.int8, device=device)
        self.x_sc = torch.empty((max_tokens,), dtype=torch.float32, device=device)
        self.slot_eid = torch.empty((2 * eff_slots,), dtype=torch.int32, device=device)
        self.slot_cnt = torch.empty((eff_slots,), dtype=torch.int32, device=device)
        self.slot_tok = torch.empty((eff_slots, 16), dtype=torch.int32, device=device)
        self.slot_xsc = torch.empty((eff_slots, 16), dtype=torch.float32, device=device)
        self.tok_map = torch.empty((max_tokens, 16), dtype=torch.int32, device=device)
        self.num_act = torch.empty((8,), dtype=torch.int32, device=device)
        self.route_ws = torch.empty((256 + 128 * 1024,), dtype=torch.int32, device=device)
        self.a13_zz = torch.empty((eff_slots, 16, hidden_size), dtype=torch.int8, device=device)
        self.c13_i32 = torch.empty((eff_slots, 2 * inter_size, 16), dtype=torch.int32, device=device)
        self.a2_zz = torch.empty((eff_slots, 16, inter_size), dtype=torch.int8, device=device)
        self.a2_sc = torch.empty((eff_slots, 16), dtype=torch.float32, device=device)
        self.c2_i32 = torch.empty((eff_slots, hidden_size, 16), dtype=torch.int32, device=device)
        self.y_local = torch.empty((max_tokens, hidden_size), dtype=torch.bfloat16, device=device)


def quant_pack_qwen4_w8a8_nz(
    w_e_n_k: torch.Tensor,
    *,
    return_gmm: bool = False,
    gmm_only: bool = False,
    use_nz: bool = True,
) -> tuple[torch.Tensor, ...]:
    """Per-output-channel symmetric INT8 quantization + optional 64 KB direct-L0A zZ fractal packing.

    When `return_gmm=True`, also returns `(w_gmm_i8, sc_bf16)` in `[E, K, N]` FRACTAL_NZ layout
    for single-launch CANN W8A8 Cube `npu_grouped_matmul`. When `gmm_only=True`, skips MIX zZ
    packing and returns `(sc_f32, w_gmm_i8, sc_bf16)` directly (supports arbitrary K such as I=640).
    """
    from xengine_worker.kernels_ascend.dsv41_ascend_ops import pack_cube_w8a8_nz

    wf = w_e_n_k.float()
    sc = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1.0e-8) / 127.0
    q = torch.round(wf / sc).clamp(-127.0, 127.0).to(torch.int8)
    sc_f32 = sc.squeeze(-1).contiguous()
    if gmm_only:
        w_gmm_i8 = cast_weight_nz(q.transpose(1, 2).contiguous(), enable=use_nz)
        sc_bf16 = sc_f32.to(torch.bfloat16).contiguous()
        return sc_f32, w_gmm_i8, sc_bf16
    w_mix_nz = pack_cube_w8a8_nz(q)
    if return_gmm:
        w_gmm_i8 = cast_weight_nz(q.transpose(1, 2).contiguous(), enable=use_nz)
        sc_bf16 = sc_f32.to(torch.bfloat16).contiguous()
        return w_mix_nz, sc_f32, w_gmm_i8, sc_bf16
    return w_mix_nz, sc_f32


def pack_qwen4_prequant_w8a8_nz(
    q_e_n_k_i8: torch.Tensor,
    sc_e_n_f32: torch.Tensor,
    *,
    return_gmm: bool = False,
    gmm_only: bool = False,
    use_nz: bool = True,
) -> tuple[torch.Tensor, ...]:
    """Pack pre-quantized per-output-channel symmetric INT8 weights `[E, N, K]` + FP32 scales `[E, N]`.

    Preserves ModelSlim `W8A8_DYNAMIC` quantized integer values and per-channel scales directly
    without dequantize+requantize precision loss.
    """
    from xengine_worker.kernels_ascend.dsv41_ascend_ops import pack_cube_w8a8_nz

    q = q_e_n_k_i8.to(torch.int8).contiguous()
    sc_f32 = sc_e_n_f32.to(torch.float32)
    if sc_f32.ndim == 3 and sc_f32.shape[-1] == 1:
        sc_f32 = sc_f32.squeeze(-1)
    sc_f32 = sc_f32.contiguous()
    if gmm_only:
        w_gmm_i8 = cast_weight_nz(q.transpose(1, 2).contiguous(), enable=use_nz)
        sc_bf16 = sc_f32.to(torch.bfloat16).contiguous()
        return sc_f32, w_gmm_i8, sc_bf16
    w_mix_nz = pack_cube_w8a8_nz(q)
    if return_gmm:
        w_gmm_i8 = cast_weight_nz(q.transpose(1, 2).contiguous(), enable=use_nz)
        sc_bf16 = sc_f32.to(torch.bfloat16).contiguous()
        return w_mix_nz, sc_f32, w_gmm_i8, sc_bf16
    return w_mix_nz, sc_f32


def get_qwen4_ascend_ops(
    *,
    force_rebuild: bool = False,
    aot_ops_lib: str = "",
    allow_build: bool | None = None,
) -> Qwen4AscendOps:
    """Return the singleton `Qwen4AscendOps` bound to `libxengine_ascend_ops.so`."""
    global _QWEN4_OPS_BRIDGE, _QWEN4_OPS_AOT_PATH
    if _QWEN4_OPS_BRIDGE is not None and not force_rebuild:
        if not aot_ops_lib or str(aot_ops_lib) == _QWEN4_OPS_AOT_PATH:
            return _QWEN4_OPS_BRIDGE
    ext = get_ascend_ops_extension(
        force_rebuild=force_rebuild,
        aot_ops_lib=aot_ops_lib,
        allow_build=allow_build,
    )
    if ext is None:
        detail = last_ascendc_error()
        suffix = f": {detail}" if detail else ""
        raise RuntimeError(
            f"Failed to build/load libxengine_ascend_ops.so for Qwen4AscendStepRunner{suffix}"
        )
    if not aot_ops_lib and not hasattr(ext._lib, "xengine_launch_qwen4_gdn_conv1d_prefill"):
        effective_allow_build = (
            ascendc_ops_env_enabled() if allow_build is None else bool(allow_build)
        )
        if not effective_allow_build:
            raise RuntimeError(
                "libxengine_ascend_ops.so is missing Qwen4 symbols and JIT rebuild is disabled "
                "(allow_build=False or XENGINE_ASCEND_ENABLE_ASCENDC_OPS=0)"
            )
        ext = get_ascend_ops_extension(force_rebuild=True, allow_build=allow_build)
        if ext is None or not hasattr(ext._lib, "xengine_launch_qwen4_qsa_gather_sparse_kv"):
            detail = last_ascendc_error()
            suffix = f": {detail}" if detail else ""
            raise RuntimeError(
                f"libxengine_ascend_ops.so is missing Qwen4 symbols even after rebuild{suffix}"
            )
    _QWEN4_OPS_BRIDGE = Qwen4AscendOps(ext._lib)
    _QWEN4_OPS_AOT_PATH = str(aot_ops_lib)
    return _QWEN4_OPS_BRIDGE


_IS_ASCEND_950_CACHE: bool | None = None


def _is_ascend_950() -> bool:
    global _IS_ASCEND_950_CACHE
    if _IS_ASCEND_950_CACHE is None:
        from xengine_worker.kernels_ascend.dsv41_ascend_ops import _detect_soc_version

        _IS_ASCEND_950_CACHE = _detect_soc_version().startswith("Ascend950")
    return _IS_ASCEND_950_CACHE


def _qwen4_moe_unpermute_safe(
    dn: torch.Tensor,
    row_idx: torch.Tensor,
    topk_w: torch.Tensor,
    zero_row: torch.Tensor,
    *,
    num_tokens: int,
    top_k: int,
    ops: Qwen4AscendOps | None = None,
    shared_partial: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Weighted MoE token unpermute (+ optional shared add) immune to Ascend 950PR `-1` NaNs."""
    hidden = int(dn.shape[1])
    if (
        ops is not None
        and getattr(ops, "has_moe_unpermute_add_shared", False)
        and dn.dtype == torch.bfloat16
        and dn.is_contiguous()
        and row_idx.dtype == torch.int32
        and row_idx.is_contiguous()
        and topk_w.dtype == torch.float32
        and topk_w.is_contiguous()
        and (hidden % 16) == 0
        and 0 < int(top_k) <= 64
        and (
            shared_partial is None
            or (shared_partial.dtype == torch.bfloat16 and shared_partial.is_contiguous())
        )
        and (
            shared_gate is None
            or (shared_gate.dtype == torch.bfloat16 and shared_gate.is_contiguous())
        )
        and (
            out is None
            or (
                out.dtype == torch.bfloat16
                and out.is_contiguous()
                and int(out.shape[0]) >= int(num_tokens)
                and int(out.shape[1]) == hidden
            )
        )
    ):
        dst = (
            out
            if out is not None
            else torch.empty((num_tokens, hidden), dtype=dn.dtype, device=dn.device)
        )
        return ops.moe_unpermute_add_shared(
            dn,
            row_idx,
            topk_w,
            dst,
            shared_partial=shared_partial,
            shared_gate=shared_gate,
            num_tokens=num_tokens,
            top_k=top_k,
        )

    import torch_npu

    dn_pad = torch.cat([dn, zero_row], dim=0)
    safe_idx = torch.where(row_idx >= 0, row_idx, dn.shape[0])
    if not _is_ascend_950():
        routed = torch_npu.npu_moe_token_unpermute(
            dn_pad, safe_idx, probs=topk_w.to(torch.bfloat16)
        )
    else:
        # On Ascend 950PR (`dav_3510`), `npu_moe_token_unpermute` produces NaN when
        # multiple `-1` sentinels alias `zero_row` at small batch sizes (e.g. decode M=1..4).
        y_sel = dn_pad.index_select(0, safe_idx.to(torch.int64)).view(num_tokens, top_k, hidden)
        if num_tokens >= 64:
            routed = torch.bmm(topk_w.to(dn.dtype).unsqueeze(1), y_sel).squeeze(1)
        else:
            routed = (y_sel.float() * topk_w.float().unsqueeze(-1)).sum(dim=1).to(dn.dtype)
    if shared_partial is not None:
        if shared_gate is not None:
            routed = routed + shared_partial * shared_gate
        else:
            routed = routed + shared_partial
    return routed


def qwen4_moe_w8a8_grouped_matmul(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
    w13_i8: torch.Tensor,
    w13_sc_bf16: torch.Tensor,
    w13_sc_f32: torch.Tensor | None,
    w2_i8: torch.Tensor,
    w2_sc_bf16: torch.Tensor,
    zero_row: torch.Tensor,
    *,
    num_experts: int,
    e_lo: int,
    e_hi: int,
    ops: Qwen4AscendOps | None = None,
    shared_partial: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-launch W8A8 Cube MoE via CANN grouped matmul + fused Ascend C unpermute."""
    import torch_npu

    num_tokens = int(x.shape[0])
    top_k = int(topk_ids.shape[1])
    x_i8, row_idx, group_list, x_sc = torch_npu.npu_moe_init_routing_v2(
        x,
        topk_ids,
        active_num=num_tokens * top_k,
        expert_capacity=0,
        expert_num=num_experts,
        drop_pad_mode=0,
        expert_tokens_num_type=0,
        expert_tokens_num_flag=True,
        quant_mode=1,
        active_expert_range=[e_lo, e_hi],
        row_idx_type=0,
    )
    use_swiq = (
        w13_sc_f32 is not None
        and hasattr(torch_npu, "npu_grouped_matmul_swiglu_quant")
        and (
            not hasattr(torch_npu, "get_npu_format")
            or int(torch_npu.get_npu_format(w13_i8)) == 29
        )
    )
    if use_swiq:
        act_i8, act_sc, _ = torch_npu.npu_grouped_matmul_swiglu_quant(
            x_i8,
            w13_i8,
            group_list,
            w13_sc_f32,
            x_sc,
        )
    else:
        gu = torch_npu.npu_grouped_matmul(
            [x_i8],
            [w13_i8],
            scale=[w13_sc_bf16],
            per_token_scale=[x_sc],
            group_list=group_list,
            split_item=3,
            group_type=0,
            group_list_type=0,
            output_dtype=torch.bfloat16,
        )[0]
        act = torch_npu.npu_swiglu(gu, dim=-1)
        from xengine_worker.kernels_ascend.dsv41_ascend_ops import dense_dynamic_quant_i8

        act_i8, act_sc = dense_dynamic_quant_i8(act)
    dn = torch_npu.npu_grouped_matmul(
        [act_i8],
        [w2_i8],
        scale=[w2_sc_bf16],
        per_token_scale=[act_sc],
        group_list=group_list,
        split_item=3,
        group_type=0,
        group_list_type=0,
        output_dtype=torch.bfloat16,
    )[0]
    return _qwen4_moe_unpermute_safe(
        dn,
        row_idx,
        topk_w,
        zero_row,
        num_tokens=num_tokens,
        top_k=top_k,
        ops=ops,
        shared_partial=shared_partial,
        shared_gate=shared_gate,
        out=out,
    )


def qwen4_moe_bf16_grouped_matmul(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
    w_gate_up: torch.Tensor,
    w_down: torch.Tensor,
    zero_row: torch.Tensor,
    *,
    num_experts: int,
    e_lo: int,
    e_hi: int,
    ops: Qwen4AscendOps | None = None,
    shared_partial: torch.Tensor | None = None,
    shared_gate: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-AllToAll EP BF16 MoE using CANN `npu_moe_init_routing_v2` + `npu_grouped_matmul`."""
    import torch_npu

    num_tokens = int(x.shape[0])
    top_k = int(topk_ids.shape[1])
    exp_x, row_idx, group_list, _ = torch_npu.npu_moe_init_routing_v2(
        x,
        topk_ids,
        active_num=num_tokens * top_k,
        expert_num=num_experts,
        drop_pad_mode=0,
        expert_tokens_num_type=0,
        expert_tokens_num_flag=True,
        quant_mode=-1,
        active_expert_range=[e_lo, e_hi],
        row_idx_type=0,
    )
    gu = torch_npu.npu_grouped_matmul(
        [exp_x],
        [w_gate_up],
        group_list=group_list,
        split_item=3,
        group_type=0,
        group_list_type=0,
    )[0]
    act = torch_npu.npu_swiglu(gu, dim=-1)
    dn = torch_npu.npu_grouped_matmul(
        [act],
        [w_down],
        group_list=group_list,
        split_item=3,
        group_type=0,
        group_list_type=0,
    )[0]
    return _qwen4_moe_unpermute_safe(
        dn,
        row_idx,
        topk_w,
        zero_row,
        num_tokens=num_tokens,
        top_k=top_k,
        ops=ops,
        shared_partial=shared_partial,
        shared_gate=shared_gate,
        out=out,
    )
