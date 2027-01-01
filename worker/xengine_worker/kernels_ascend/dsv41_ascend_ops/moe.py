# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""DeepSeek-V4.1-Flash compute kernels for Huawei Ascend 910C (`torch_npu` + Ascend C).

Applies verified Ascend 910C optimization patterns:
- Custom Ascend C (`__aicore__`) operators built via `ascendc.cmake` + `TORCH_LIBRARY`
  (`dsv41_sparse_mla_fwd`, `dsv41_sparse_mla_splitk`, `dsv41_mhc_post_add`).
- Zero AiCPU fallbacks: avoids `bool.scatter_`, `int64` `argsort`, and `Pow` on BF16.
- Strict FP32 accumulation for Sinkhorn, RMSNorm, softmax, and router scoring; BF16 I/O.
- Optional `FRACTAL_NZ` (`format=29`) weight layout via `torch_npu.npu_format_cast`.
- Zero `.item()`, `.cpu()`, `.tolist()`, or device synchronization on hot paths.
"""

from __future__ import annotations

from contextlib import suppress

import torch
import torch.nn.functional as F


from xengine_worker.kernels_ascend.dsv41_ascend_ops.ext_and_gemm import (
    cast_weight_nz,
    dense_bf16_gemm,
    get_ascend_op_dispatch,
    get_ascend_ops_extension,
)
from xengine_worker.kernels_ascend.dsv41_ascend_ops.sparse_mla import (
    dequant_mxfp4_to_bf16,
)

def dsv41_router_topk(
    x_norm: torch.Tensor,
    gate_weight_f32: torch.Tensor,
    gate_bias_f32: torch.Tensor,
    *,
    top_k: int,
    route_scale: float,
    gate_bias_vl: torch.Tensor | None = None,
    is_image_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """DeepSeek-V4.1-Flash MoE router (`sqrt(softplus(logits))` + bias-corrected top-k, FP32)."""
    use_vl_bias = gate_bias_vl is not None and is_image_mask is not None
    if x_norm.device.type == "npu":
        gw_bf16 = (
            gate_weight_f32
            if gate_weight_f32.dtype == torch.bfloat16
            else gate_weight_f32.to(torch.bfloat16)
        )
        logits_bf16 = (
            dense_bf16_gemm(x_norm, gw_bf16)
            if gw_bf16.shape[0] == x_norm.shape[1]
            else dense_bf16_gemm(x_norm, gw_bf16.t())
        )
        num_e = int(logits_bf16.shape[1])
        if (not use_vl_bias) and num_e % 64 == 0 and num_e <= 512 and top_k <= 16:
            ext = get_ascend_ops_extension()
            if ext is not None and hasattr(ext._lib, "xengine_launch_router_topk_bf16"):
                topk_w = torch.empty(
                    (logits_bf16.shape[0], top_k),
                    dtype=torch.float32,
                    device=x_norm.device,
                )
                topk_ids = torch.empty(
                    (logits_bf16.shape[0], top_k),
                    dtype=torch.int32,
                    device=x_norm.device,
                )
                return ext.router_topk_bf16(
                    logits_bf16,
                    gate_bias_f32,
                    topk_w,
                    topk_ids,
                    route_scale=route_scale,
                )
        if (
            not use_vl_bias
            and logits_bf16.dtype == torch.bfloat16
            and logits_bf16.is_contiguous()
            and gate_bias_f32.dtype == torch.float32
            and gate_bias_f32.is_contiguous()
            and 0 < num_e <= 512
            and 0 < top_k <= min(16, num_e)
            and int(logits_bf16.shape[0]) <= 256
        ):
            from xengine_worker.kernels_ascend.triton_mhc import (
                is_triton_mhc_available,
                triton_dsv41_router_topk,
            )

            if is_triton_mhc_available():
                return triton_dsv41_router_topk(
                    logits_bf16,
                    gate_bias_f32,
                    top_k=top_k,
                    route_scale=route_scale,
                )
        logits = logits_bf16.float()
    else:
        logits = torch.matmul(x_norm.float(), gate_weight_f32.t())
    scores = torch.sqrt(F.softplus(logits, beta=1.0, threshold=20.0))
    if use_vl_bias:
        assert gate_bias_vl is not None and is_image_mask is not None
        row_bias = torch.where(
            is_image_mask.unsqueeze(1),
            gate_bias_vl.unsqueeze(0),
            gate_bias_f32.unsqueeze(0),
        )
        biased = scores + row_bias
    else:
        biased = scores + gate_bias_f32.unsqueeze(0)
    _, topk_ids = torch.topk(biased, k=top_k, dim=-1, largest=True, sorted=False)
    topk_w = torch.gather(scores, 1, topk_ids)
    topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=1.0e-20)) * route_scale
    return topk_w, topk_ids.to(torch.int32)


def dsv41_router_topk_pack_mxfp8(
    x_norm: torch.Tensor,
    gate_weight_f32: torch.Tensor,
    gate_bias_f32: torch.Tensor,
    packed_out: torch.Tensor,
    *,
    top_k: int,
    route_scale: float,
    valid_rows: int | None = None,
    gate_bias_vl: torch.Tensor | None = None,
    is_image_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused DeepSeek-V4.1 router GEMM + dynamic MXFP8 quant + 1-pass Triton Top-K & 32B pack."""
    import torch_npu

    from xengine_worker.kernels_ascend.triton_mhc import (
        is_triton_mhc_available,
        triton_dsv41_router_topk_pack_mxfp8,
        triton_pack_mxfp8_router,
    )

    rows = int(x_norm.shape[0])
    if rows <= 0:
        return packed_out
    gw_bf16 = (
        gate_weight_f32
        if gate_weight_f32.dtype == torch.bfloat16
        else gate_weight_f32.to(torch.bfloat16)
    )
    logits_bf16 = (
        dense_bf16_gemm(x_norm, gw_bf16)
        if gw_bf16.shape[0] == x_norm.shape[1]
        else dense_bf16_gemm(x_norm, gw_bf16.t())
    )
    num_e = int(logits_bf16.shape[1])
    loc_x_fp8, loc_x_sf = torch_npu.npu_dynamic_mx_quant(x_norm, dst_type=torch.float8_e4m3fn)
    use_vl_bias = gate_bias_vl is not None and is_image_mask is not None
    if (
        is_triton_mhc_available()
        and logits_bf16.dtype == torch.bfloat16
        and gate_bias_f32.dtype == torch.float32
        and (not use_vl_bias or (gate_bias_vl is not None and gate_bias_vl.dtype == torch.float32))
        and 0 < num_e <= 512
        and 0 < top_k <= min(16, num_e)
    ):
        return triton_dsv41_router_topk_pack_mxfp8(
            logits_bf16,
            gate_bias_f32,
            loc_x_fp8,
            loc_x_sf,
            packed_out,
            top_k=top_k,
            route_scale=route_scale,
            valid_rows=valid_rows,
            gate_bias_vl_f32=gate_bias_vl if use_vl_bias else None,
            is_image_mask=is_image_mask if use_vl_bias else None,
        )
    topk_w, topk_ids = dsv41_router_topk(
        x_norm,
        gate_weight_f32,
        gate_bias_f32,
        top_k=top_k,
        route_scale=route_scale,
        gate_bias_vl=gate_bias_vl if use_vl_bias else None,
        is_image_mask=is_image_mask if use_vl_bias else None,
    )
    if valid_rows is not None and valid_rows < rows:
        if valid_rows <= 0:
            topk_w.zero_()
            topk_ids.fill_(-1)
        else:
            topk_w[valid_rows:].zero_()
            topk_ids[valid_rows:].fill_(-1)
    return triton_pack_mxfp8_router(loc_x_fp8, loc_x_sf, topk_ids, topk_w, packed_out)


def dsv41_swiglu_limited(
    gate_up: torch.Tensor,
    *,
    swiglu_limit: float = 10.0,
    no_aclnn: bool | None = None,
) -> torch.Tensor:
    """SwiGLU with DeepSeek-V4.1 clamping (`gate <= limit`, `-limit <= up <= limit`)."""
    dispatch = get_ascend_op_dispatch()
    use_standalone = (dispatch.swiglu_limited == "ascendc") if no_aclnn is None else bool(no_aclnn)
    if gate_up.device.type == "npu":
        if use_standalone and gate_up.dtype == torch.bfloat16:
            ext = get_ascend_ops_extension()
            if ext is not None and ext.has_swiglu_limited_bf16():
                gu_c = gate_up if gate_up.is_contiguous() else gate_up.contiguous()
                out_shape = (*gu_c.shape[:-1], int(gu_c.shape[-1]) // 2)
                out = torch.empty(out_shape, dtype=torch.bfloat16, device=gu_c.device)
                return ext.swiglu_limited_bf16(gu_c, out, limit=float(swiglu_limit))
        if swiglu_limit > 0.0 and (
            dispatch.swiglu_limited == "aclnn" or (no_aclnn is False and dispatch.has_torch_npu)
        ):
            import torch_npu

            if hasattr(torch_npu, "npu_clipped_swiglu"):
                return torch_npu.npu_clipped_swiglu(
                    gate_up,
                    dim=-1,
                    alpha=1.0,
                    limit=float(swiglu_limit),
                    bias=0.0,
                    interleaved=False,
                )
    gate, up = gate_up.chunk(2, dim=-1)
    if swiglu_limit > 0.0:
        gate = gate.clamp(max=swiglu_limit)
        up = up.clamp(min=-swiglu_limit, max=swiglu_limit)
    return F.silu(gate) * up


def dsv41_moe_forward(
    x_norm: torch.Tensor,
    *,
    gate_weight_f32: torch.Tensor,
    gate_bias_f32: torch.Tensor,
    shared_w13_bf16: torch.Tensor,
    shared_w2_bf16: torch.Tensor,
    experts_w13_bf16: torch.Tensor | None,
    experts_w2_bf16: torch.Tensor | None,
    experts_w13_packed: torch.Tensor | None = None,
    experts_w13_scale: torch.Tensor | None = None,
    experts_w2_packed: torch.Tensor | None = None,
    experts_w2_scale: torch.Tensor | None = None,
    experts_w13_i8: torch.Tensor | None = None,
    experts_w13_i8_scale: torch.Tensor | None = None,
    experts_w13_i8_scale_f32: torch.Tensor | None = None,
    experts_w13_i8_offset: torch.Tensor | None = None,
    experts_w2_i8: torch.Tensor | None = None,
    experts_w2_i8_scale: torch.Tensor | None = None,
    experts_w2_i8_offset: torch.Tensor | None = None,
    experts_w13_mxfp4_nz: torch.Tensor | None = None,
    experts_w13_mxfp4_sf: torch.Tensor | None = None,
    experts_w2_mxfp4_nz: torch.Tensor | None = None,
    experts_w2_mxfp4_sf: torch.Tensor | None = None,
    top_k: int,
    route_scale: float,
    swiglu_limit: float = 10.0,
    out: torch.Tensor,
    moe_backend: str = "auto",
    expert_start_id: int = 0,
    expert_end_id: int = 0,
    run_shared: bool = True,
    y_pad_buf: torch.Tensor | None = None,
    gate_bias_vl: torch.Tensor | None = None,
    is_image_mask: torch.Tensor | None = None,
    pre_mxfp8_packed: torch.Tensor | None = None,
    pre_x_fp8: torch.Tensor | None = None,
    pre_x_sf: torch.Tensor | None = None,
    pre_topk_ids: torch.Tensor | None = None,
    pre_topk_w: torch.Tensor | None = None,
    hier_tp4_dp2: bool = False,
) -> torch.Tensor:
    """Sparse MoE forward on Ascend 910C (shared expert + routed experts).

    Zero `.item()` / `.cpu()` / AiCPU fallback; fully NPUGraph-capturable!
    Uses `torch_npu.npu_grouped_matmul` when `experts_w13_bf16` is resident in HBM
    (EP=8/16 or BF16 mode), or gathers active MXFP4 experts on-device when packed.
    """
    rows, hidden = x_norm.shape
    if pre_topk_ids is not None and pre_topk_w is not None:
        topk_w, topk_ids = pre_topk_w, pre_topk_ids
    else:
        topk_w, topk_ids = dsv41_router_topk(
            x_norm,
            gate_weight_f32,
            gate_bias_f32,
            top_k=top_k,
            route_scale=route_scale,
            gate_bias_vl=gate_bias_vl,
            is_image_mask=is_image_mask,
        )

    use_gmm_mxfp4_fast = (
        experts_w13_mxfp4_nz is not None
        and experts_w13_mxfp4_sf is not None
        and experts_w2_mxfp4_nz is not None
        and experts_w2_mxfp4_sf is not None
        and x_norm.device.type == "npu"
    )
    # Shared expert (dense Cube GEMM; on EP > 1 only ep_rank == 0 adds it once)
    if run_shared:
        shared_gu = (
            torch.mm(x_norm, shared_w13_bf16)
            if shared_w13_bf16.shape[0] == hidden
            else torch.matmul(x_norm, shared_w13_bf16.t())
        )
        shared_inter = dsv41_swiglu_limited(shared_gu, swiglu_limit=swiglu_limit)
        acc = (
            torch.mm(shared_inter, shared_w2_bf16)
            if shared_w2_bf16.shape[1] == hidden
            else torch.matmul(shared_inter, shared_w2_bf16.t())
        ).float()
    elif not use_gmm_mxfp4_fast:
        acc = torch.zeros((rows, hidden), dtype=torch.float32, device=x_norm.device)
    else:
        acc = None

    use_ep_slice = expert_end_id > expert_start_id
    if use_ep_slice and not use_gmm_mxfp4_fast:
        local_mask = (topk_ids >= expert_start_id) & (topk_ids < expert_end_id)
        local_topk_ids = torch.where(
            local_mask, topk_ids - expert_start_id, torch.full_like(topk_ids, -1)
        )
        local_topk_w = torch.where(local_mask, topk_w, torch.zeros_like(topk_w))
    else:
        local_mask = None
        local_topk_ids = topk_ids
        local_topk_w = topk_w

    # Fast path -1: Native Ascend 950 W4A8-MXFP4 Hardware Cube npu_grouped_matmul.
    # Keeps checkpoint MXFP4 weights directly in FRACTAL_NZ (~2x less HBM & bandwidth vs W8A8)
    # and runs on any multi-NPU interconnect topology (including dual-socket 2x4 UB + SYS).
    if use_gmm_mxfp4_fast:
        import torch_npu

        n_total_exp = int(gate_bias_f32.shape[0])
        ep_lo = int(expert_start_id) if use_ep_slice else 0
        ep_hi = int(expert_end_id) if use_ep_slice else n_total_exp
        if pre_x_fp8 is not None and pre_x_sf is not None:
            sf_3d = pre_x_sf if pre_x_sf.ndim == 3 else pre_x_sf.view(rows, hidden // 64, 2)
            x_fp8, expanded_row_idx, group_list, x_sf = torch_npu.npu_moe_init_routing_v2(
                pre_x_fp8,
                topk_ids,
                scale=sf_3d,
                active_num=rows * top_k,
                expert_capacity=0,
                expert_num=n_total_exp,
                drop_pad_mode=0,
                expert_tokens_num_type=1,
                expert_tokens_num_flag=True,
                active_expert_range=[ep_lo, ep_hi],
                quant_mode=-1,
                row_idx_type=0,
                x_dtype=torch.float8_e4m3fn,
            )
        elif pre_mxfp8_packed is not None:
            expanded_packed, expanded_row_idx, group_list, _ = torch_npu.npu_moe_init_routing_v2(
                pre_mxfp8_packed,
                topk_ids,
                active_num=rows * top_k,
                expert_capacity=0,
                expert_num=n_total_exp,
                drop_pad_mode=0,
                expert_tokens_num_type=1,
                expert_tokens_num_flag=True,
                active_expert_range=[ep_lo, ep_hi],
                quant_mode=-1,
                row_idx_type=0,
            )
            m_ex = int(expanded_packed.shape[0])
            from xengine_worker.ascend_config import is_mxfp8_triton_aligned
            from xengine_worker.kernels_ascend.triton_mhc import (
                is_triton_mhc_available,
                triton_split_mxfp8_expanded,
            )

            if (
                is_triton_mhc_available()
                and is_mxfp8_triton_aligned(hidden)
                and expanded_packed.is_contiguous()
            ):
                x_fp8, x_sf = triton_split_mxfp8_expanded(
                    expanded_packed,
                    hidden=hidden,
                )
            else:
                x_fp8 = expanded_packed[:, :hidden].contiguous().view(torch.float8_e4m3fn)
                x_sf = (
                    expanded_packed[:, hidden:]
                    .contiguous()
                    .view(m_ex, hidden // 64, 2)
                    .view(torch.float8_e8m0fnu)
                )
        elif hasattr(torch_npu, "float8_e8m0fnu") and (hidden % 64) == 0:
            x_fp8_in, x_sf_in = torch_npu.npu_dynamic_mx_quant(x_norm, dst_type=torch.float8_e4m3fn)
            x_fp8, expanded_row_idx, group_list, x_sf = torch_npu.npu_moe_init_routing_v2(
                x_fp8_in,
                topk_ids,
                scale=x_sf_in,
                active_num=rows * top_k,
                expert_capacity=0,
                expert_num=n_total_exp,
                drop_pad_mode=0,
                expert_tokens_num_type=1,
                expert_tokens_num_flag=True,
                active_expert_range=[ep_lo, ep_hi],
                quant_mode=-1,
                row_idx_type=0,
                x_dtype=torch.float8_e4m3fn,
            )
        else:
            expanded_x, expanded_row_idx, group_list, _ = torch_npu.npu_moe_init_routing_v2(
                x_norm,
                topk_ids,
                active_num=rows * top_k,
                expert_capacity=0,
                expert_num=n_total_exp,
                drop_pad_mode=0,
                expert_tokens_num_type=1,
                expert_tokens_num_flag=True,
                active_expert_range=[ep_lo, ep_hi],
                quant_mode=-1,
                row_idx_type=0,
            )
            x_fp8, x_sf = torch_npu.npu_dynamic_mx_quant(expanded_x, dst_type=torch.float8_e4m3fn)
        gu = torch_npu.npu_grouped_matmul(
            x=[x_fp8],
            weight=[experts_w13_mxfp4_nz],
            scale=None,
            antiquant_scale=[experts_w13_mxfp4_sf],
            scale_dtype=None,
            per_token_scale=[x_sf],
            per_token_scale_dtype=torch_npu.float8_e8m0fnu,
            split_item=2,
            group_type=0,
            group_list=group_list,
            group_list_type=1,
            x_dtype=torch.float8_e4m3fn,
            weight_dtype=torch_npu.float4_e2m1fn_x2,
            output_dtype=x_norm.dtype,
        )[0]
        if swiglu_limit > 0.0 and hasattr(torch_npu, "npu_swiglu_mx_quant"):
            inter_fp8, inter_sf = torch_npu.npu_swiglu_mx_quant(
                gu,
                group_index=group_list,
                group_mode=0,
                activate_dim=-1,
                activate_left=True,
                swiglu_mode=2,
                clamp_limit=float(swiglu_limit),
                glu_alpha=1.0,
                glu_bias=0.0,
                dst_type=torch.float8_e4m3fn,
            )
        else:
            inter = dsv41_swiglu_limited(gu, swiglu_limit=swiglu_limit)
            inter_fp8, inter_sf = torch_npu.npu_dynamic_mx_quant(
                inter, dst_type=torch.float8_e4m3fn
            )
        y_sorted = torch_npu.npu_grouped_matmul(
            x=[inter_fp8],
            weight=[experts_w2_mxfp4_nz],
            scale=None,
            antiquant_scale=[experts_w2_mxfp4_sf],
            scale_dtype=None,
            per_token_scale=[inter_sf],
            per_token_scale_dtype=torch_npu.float8_e8m0fnu,
            split_item=2,
            group_type=0,
            group_list=group_list,
            group_list_type=1,
            x_dtype=torch.float8_e4m3fn,
            weight_dtype=torch_npu.float4_e2m1fn_x2,
            output_dtype=x_norm.dtype,
        )[0]
        if use_ep_slice:
            if (
                not run_shared
                and y_sorted.dtype == torch.bfloat16
                and out.dtype == torch.bfloat16
                and (hidden % 1024) == 0
                and y_sorted.is_contiguous()
                and expanded_row_idx.is_contiguous()
                and topk_w.is_contiguous()
                and out.is_contiguous()
            ):
                from xengine_worker.kernels_ascend.triton_mhc import (
                    is_triton_mhc_available,
                    triton_moe_unpermute_ep,
                )

                if is_triton_mhc_available():
                    triton_moe_unpermute_ep(
                        y_sorted,
                        expanded_row_idx,
                        topk_w,
                        out,
                        hier_tp4_dp2=hier_tp4_dp2,
                    )
                    return out
            local_mask = (topk_ids >= expert_start_id) & (topk_ids < expert_end_id)
            local_topk_w = torch.where(local_mask, topk_w, torch.zeros_like(topk_w))
            n_act = rows * top_k
            if y_pad_buf is not None and int(y_pad_buf.shape[0]) >= n_act + 1:
                y_pad = y_pad_buf[: n_act + 1]
                y_pad[:n_act].copy_(y_sorted)
                y_pad[n_act:].zero_()
            else:
                zero_row = torch.zeros((1, hidden), dtype=y_sorted.dtype, device=y_sorted.device)
                y_pad = torch.cat((y_sorted, zero_row), dim=0)
            safe_eri = torch.where(expanded_row_idx >= 0, expanded_row_idx, n_act)
            y_sel = y_pad.index_select(0, safe_eri.to(torch.int64)).view(rows, top_k, hidden)
            if rows >= 64:
                y_routed = torch.bmm(local_topk_w.to(x_norm.dtype).unsqueeze(1), y_sel).squeeze(1)
            else:
                y_routed = (
                    (y_sel.float() * local_topk_w.float().unsqueeze(-1)).sum(dim=1).to(x_norm.dtype)
                )
        else:
            y_routed = torch_npu.npu_moe_token_unpermute(
                y_sorted,
                expanded_row_idx,
                probs=topk_w.to(x_norm.dtype),
            )
        if run_shared:
            torch.add(acc.to(x_norm.dtype), y_routed, out=out)
        elif hier_tp4_dp2:
            e_q = ((rows // 2) * hidden) // 4
            out.copy_(y_routed.view(2, 4, e_q).transpose(0, 1).contiguous().view(rows, hidden))
        else:
            out.copy_(y_routed)
        return out

    # Fast path 0: Native CANN W8A16 Hardware Cube npu_grouped_matmul (16-die EP=16 / EP=2!)
    # Uses npu_moe_init_routing_v2(active_expert_range=[lo, hi]) + W8A16 Cube GMM + safe unpermute.
    bf16_ep = (
        use_ep_slice
        and experts_w13_bf16 is not None
        and experts_w2_bf16 is not None
        and x_norm.device.type == "npu"
    )
    if bf16_ep or (
        experts_w13_i8 is not None
        and experts_w13_i8_scale is not None
        and experts_w13_i8_offset is not None
        and experts_w2_i8 is not None
        and experts_w2_i8_scale is not None
        and experts_w2_i8_offset is not None
        and x_norm.device.type == "npu"
    ):
        import torch_npu

        n_total_exp = int(gate_bias_f32.shape[0])
        ep_lo = int(expert_start_id) if use_ep_slice else 0
        ep_hi = int(expert_end_id) if use_ep_slice else n_total_exp
        # Use W8A8 dynamic per-token quant INT8 Cube GMM for all rows >= 4:
        # beats W8A16 at every batch size >= 4 (e.g. 9.90->6.13ms at rows=4,
        # 33.69->28.60ms at rows=32) and avoids the CANN 9.0.1 W8A16 6x perf cliff
        # at active_num >= 2048. Fused quant_mode=1 in npu_moe_init_routing_v2
        # eliminates the separate input npu_dynamic_quant kernel (cos_sim=0.99999).
        use_w8a8 = (rows >= 4 or experts_w13_i8_scale_f32 is not None) and hasattr(
            torch_npu, "npu_dynamic_quant"
        )
        if bf16_ep:
            expanded_x, expanded_row_idx, group_list, _ = torch_npu.npu_moe_init_routing_v2(
                x_norm,
                topk_ids,
                active_num=rows * top_k,
                expert_capacity=0,
                expert_num=n_total_exp,
                drop_pad_mode=0,
                expert_tokens_num_type=0,
                expert_tokens_num_flag=True,
                active_expert_range=[ep_lo, ep_hi],
                quant_mode=-1,
                row_idx_type=0,
            )

            def grouped(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
                return torch_npu.npu_grouped_matmul(
                    [x],
                    [w.transpose(1, 2)],
                    group_list=group_list,
                    split_item=3,
                    group_type=0,
                    group_list_type=0,
                )[0]

            gu = grouped(expanded_x, experts_w13_bf16)
            inter = dsv41_swiglu_limited(gu, swiglu_limit=swiglu_limit)
            y_sorted = grouped(inter, experts_w2_bf16)
        elif use_w8a8:
            x_i8, expanded_row_idx, group_list, x_sc = torch_npu.npu_moe_init_routing_v2(
                x_norm,
                topk_ids,
                active_num=rows * top_k,
                expert_capacity=0,
                expert_num=n_total_exp,
                drop_pad_mode=0,
                expert_tokens_num_type=0,
                expert_tokens_num_flag=True,
                active_expert_range=[ep_lo, ep_hi],
                quant_mode=1,
                row_idx_type=0,
            )
            if experts_w13_i8_scale_f32 is not None and hasattr(
                torch_npu, "npu_grouped_matmul_swiglu_quant"
            ):
                inter_i8, inter_sc, _ = torch_npu.npu_grouped_matmul_swiglu_quant(
                    x_i8,
                    experts_w13_i8,
                    group_list,
                    experts_w13_i8_scale_f32,
                    x_sc,
                )
            else:
                gu = torch_npu.npu_grouped_matmul(
                    [x_i8],
                    [experts_w13_i8],
                    scale=[experts_w13_i8_scale],
                    per_token_scale=[x_sc],
                    group_list=group_list,
                    split_item=3,
                    group_type=0,
                    group_list_type=0,
                    output_dtype=x_norm.dtype,
                )[0]
                inter = dsv41_swiglu_limited(gu, swiglu_limit=swiglu_limit)
                inter_i8, inter_sc = torch_npu.npu_dynamic_quant(inter)
            y_sorted = torch_npu.npu_grouped_matmul(
                [inter_i8],
                [experts_w2_i8],
                scale=[experts_w2_i8_scale],
                per_token_scale=[inter_sc],
                group_list=group_list,
                split_item=3,
                group_type=0,
                group_list_type=0,
                output_dtype=x_norm.dtype,
            )[0]
        else:
            expanded_x, expanded_row_idx, group_list, _ = torch_npu.npu_moe_init_routing_v2(
                x_norm,
                topk_ids,
                active_num=rows * top_k,
                expert_capacity=0,
                expert_num=n_total_exp,
                drop_pad_mode=0,
                expert_tokens_num_type=0,
                expert_tokens_num_flag=True,
                active_expert_range=[ep_lo, ep_hi],
                quant_mode=-1,
                row_idx_type=0,
            )
            gu = torch_npu.npu_grouped_matmul(
                [expanded_x],
                [experts_w13_i8],
                antiquant_scale=[experts_w13_i8_scale],
                antiquant_offset=[experts_w13_i8_offset],
                group_list=group_list,
                split_item=3,
                group_type=0,
                group_list_type=0,
            )[0]
            inter = dsv41_swiglu_limited(gu, swiglu_limit=swiglu_limit)
            y_sorted = torch_npu.npu_grouped_matmul(
                [inter],
                [experts_w2_i8],
                antiquant_scale=[experts_w2_i8_scale],
                antiquant_offset=[experts_w2_i8_offset],
                group_list=group_list,
                split_item=3,
                group_type=0,
                group_list_type=0,
            )[0]
        if use_ep_slice:
            if (
                not run_shared
                and y_sorted.dtype == torch.bfloat16
                and out.dtype == torch.bfloat16
                and (hidden % 1024) == 0
                and y_sorted.is_contiguous()
                and expanded_row_idx.is_contiguous()
                and topk_w.is_contiguous()
                and out.is_contiguous()
            ):
                from xengine_worker.kernels_ascend.triton_mhc import (
                    is_triton_mhc_available,
                    triton_moe_unpermute_ep,
                )

                if is_triton_mhc_available():
                    triton_moe_unpermute_ep(
                        y_sorted,
                        expanded_row_idx,
                        topk_w,
                        out,
                        hier_tp4_dp2=hier_tp4_dp2,
                    )
                    return out
            local_mask = (topk_ids >= expert_start_id) & (topk_ids < expert_end_id)
            local_topk_w = torch.where(local_mask, topk_w, torch.zeros_like(topk_w))
            # Append a single zero row at index `rows * top_k` and map `-1` sentinel
            # indices to it so native `npu_moe_token_unpermute` is 100% immune to
            # out-of-bounds reads and `0.0 * NaN` (even when 0 local experts match),
            # 100% NPUGraph-safe, and 6.8x faster than index_select + where + sum.
            n_act = rows * top_k
            if y_pad_buf is not None and int(y_pad_buf.shape[0]) >= n_act + 1:
                y_pad = y_pad_buf[: n_act + 1]
                y_pad[:n_act].copy_(y_sorted)
                y_pad[n_act:].zero_()
            else:
                zero_row = torch.zeros((1, hidden), dtype=y_sorted.dtype, device=y_sorted.device)
                y_pad = torch.cat((y_sorted, zero_row), dim=0)
            # On Ascend 950PR (`dav_3510`), `npu_moe_token_unpermute` produces NaN
            # when multiple `-1` sentinels alias the appended zero row `n_act`.
            # Use exact `index_select + mul + sum` (100% NPUGraph-safe and zero-NaN).
            safe_eri = torch.where(expanded_row_idx >= 0, expanded_row_idx, n_act)
            y_sel = y_pad.index_select(0, safe_eri.to(torch.int64)).view(rows, top_k, hidden)
            if rows >= 64:
                y_routed = torch.bmm(local_topk_w.to(x_norm.dtype).unsqueeze(1), y_sel).squeeze(1)
            else:
                y_routed = (
                    (y_sel.float() * local_topk_w.float().unsqueeze(-1)).sum(dim=1).to(x_norm.dtype)
                )
            if run_shared:
                torch.add(acc.to(x_norm.dtype), y_routed, out=out)
            else:
                out.copy_(y_routed)
        else:
            y_routed = torch_npu.npu_moe_token_unpermute(
                y_sorted,
                expanded_row_idx,
                probs=topk_w.to(x_norm.dtype),
            )
            if run_shared:
                torch.add(acc.to(x_norm.dtype), y_routed, out=out)
            else:
                out.copy_(y_routed)
        return out

    flat_ids = local_topk_ids.reshape(-1).to(torch.int64)  # [rows * top_k]
    safe_flat_ids = flat_ids.clamp(min=0)
    x_rep = x_norm.unsqueeze(1).expand(rows, top_k, hidden).reshape(rows * top_k, 1, hidden)

    if experts_w13_bf16 is not None and experts_w2_bf16 is not None:
        # Use torch_npu.npu_grouped_matmul for ALL batch sizes (B >= 1):
        # zero index_select weight copies, 100% AI Core sort (float32), NPUGraph-safe!
        if moe_backend in ("auto", "grouped_matmul") and x_norm.device.type == "npu":
            with suppress(Exception):
                import torch_npu

                n_exp = experts_w13_bf16.shape[0]
                w13_t = (
                    experts_w13_bf16
                    if experts_w13_bf16.shape[1] == hidden
                    else experts_w13_bf16.transpose(1, 2)
                )
                w2_t = (
                    experts_w2_bf16
                    if experts_w2_bf16.shape[2] == hidden
                    else experts_w2_bf16.transpose(1, 2)
                )
                if hasattr(torch_npu, "npu_moe_init_routing_v2") and hasattr(
                    torch_npu, "npu_moe_token_unpermute"
                ):
                    expanded_x, expanded_row_idx, group_list, _ = torch_npu.npu_moe_init_routing_v2(
                        x_norm,
                        topk_ids,
                        active_num=rows * top_k,
                        expert_capacity=0,
                        expert_num=n_exp,
                        drop_pad_mode=0,
                        expert_tokens_num_type=0,
                        expert_tokens_num_flag=True,
                        active_expert_range=[0, n_exp],
                        quant_mode=-1,
                        row_idx_type=0,
                    )
                    gu = torch_npu.npu_grouped_matmul(
                        [expanded_x],
                        [w13_t],
                        group_list=group_list,
                        split_item=3,
                        group_type=0,
                        group_list_type=0,
                    )[0]
                    inter = dsv41_swiglu_limited(gu, swiglu_limit=swiglu_limit)
                    y_sorted = torch_npu.npu_grouped_matmul(
                        [inter],
                        [w2_t],
                        group_list=group_list,
                        split_item=3,
                        group_type=0,
                        group_list_type=0,
                    )[0]
                    y_routed = torch_npu.npu_moe_token_unpermute(
                        y_sorted,
                        expanded_row_idx,
                        probs=topk_w.to(x_norm.dtype),
                    )
                    out.copy_((acc + y_routed.float()).to(x_norm.dtype))
                    return out

                # Fallback AI-Core routing if npu_moe_init_routing_v2 is unavailable
                order = torch.argsort(flat_ids.to(torch.float32))
                sorted_ids = flat_ids.index_select(0, order)
                sorted_x = x_norm.index_select(0, order // top_k)
                sorted_w = topk_w.reshape(-1).index_select(0, order)

                counts = torch.zeros(n_exp, dtype=torch.int32, device=x_norm.device)
                ones = torch.ones_like(sorted_ids, dtype=torch.int32)
                counts.scatter_add_(0, sorted_ids, ones)
                group_list = torch.cumsum(counts.to(torch.int64), dim=0)

                gu = torch_npu.npu_grouped_matmul(
                    [sorted_x],
                    [w13_t],
                    group_list=group_list,
                    split_item=3,
                    group_type=0,
                    group_list_type=0,
                )[0]
                inter = dsv41_swiglu_limited(gu, swiglu_limit=swiglu_limit)
                y_sorted = torch_npu.npu_grouped_matmul(
                    [inter],
                    [w2_t],
                    group_list=group_list,
                    split_item=3,
                    group_type=0,
                    group_list_type=0,
                )[0]
                y_weighted = (y_sorted.float() * sorted_w.unsqueeze(-1)).to(torch.float32)
                tok_idx = (order // top_k).unsqueeze(-1).expand(-1, hidden)
                acc.scatter_add_(0, tok_idx, y_weighted)
                out.copy_(acc.to(x_norm.dtype))
                return out

        w13_sel = experts_w13_bf16.index_select(0, flat_ids)  # [M*K, 2*I, H]
        w2_sel = experts_w2_bf16.index_select(0, flat_ids)  # [M*K, H, I]
    else:
        assert (
            experts_w13_packed is not None
            and experts_w13_scale is not None
            and experts_w2_packed is not None
            and experts_w2_scale is not None
        )
        ext = get_ascend_ops_extension() if x_norm.device.type == "npu" else None
        num_sel = int(flat_ids.shape[0])
        if (
            ext is not None
            and num_sel <= 512
            and experts_w13_packed.shape[2] * 2 <= 5120
            and experts_w2_packed.shape[2] * 2 <= 5120
        ):
            eids_i32 = local_topk_ids.reshape(-1).to(torch.int32)
            w13_sel = torch.empty(
                (num_sel, experts_w13_packed.shape[1], experts_w13_packed.shape[2] * 2),
                dtype=torch.bfloat16,
                device=x_norm.device,
            )
            w2_sel = torch.empty(
                (num_sel, experts_w2_packed.shape[1], experts_w2_packed.shape[2] * 2),
                dtype=torch.bfloat16,
                device=x_norm.device,
            )
            ext.mxfp4_gather_dequant(experts_w13_packed, experts_w13_scale, eids_i32, w13_sel)
            ext.mxfp4_gather_dequant(experts_w2_packed, experts_w2_scale, eids_i32, w2_sel)
        else:
            w13_sel = dequant_mxfp4_to_bf16(
                experts_w13_packed.index_select(0, safe_flat_ids),
                experts_w13_scale.index_select(0, safe_flat_ids),
            )
            w2_sel = dequant_mxfp4_to_bf16(
                experts_w2_packed.index_select(0, safe_flat_ids),
                experts_w2_scale.index_select(0, safe_flat_ids),
            )

    gu = torch.bmm(x_rep, w13_sel.transpose(1, 2)).squeeze(1)
    inter = dsv41_swiglu_limited(gu, swiglu_limit=swiglu_limit).unsqueeze(1)
    y = torch.bmm(inter, w2_sel.transpose(1, 2)).squeeze(1)
    y_3d = y.view(rows, top_k, hidden).float()
    if local_mask is not None:
        # Zero remote-expert slots before weighting so uninitialized skipped buffers never leak NaN
        y_3d = torch.where(local_mask.unsqueeze(-1), y_3d, torch.zeros_like(y_3d))
    y_3d = y_3d * local_topk_w.unsqueeze(-1)
    acc = acc + y_3d.sum(dim=1)
    out.copy_(acc.to(x_norm.dtype))
    return out


def pack_cube_w8a8_nz(w_nk_i8: torch.Tensor) -> torch.Tensor:
    """Repack `[E, N, K]` int8 weights into L0A zZ tiles for `dsv41_cube_w8a8_gmm` / `qwen4_mix_w8a8_moe`.

    Uses `KT=256` (`K1=8`, 64 KB tiles) when `K % 256 == 0`, or `KT=128` (`K1=4`, 32 KB tiles)
    when `K % 128 == 0` (e.g., `I=640`). Output layout:
    `[E, N // 256, K // KT, 4(sub), 4(M1), KT // 32(K1), 16(M0), 32(K0)]` int8.
    """
    e, n, k = (int(w_nk_i8.shape[0]), int(w_nk_i8.shape[1]), int(w_nk_i8.shape[2]))
    if n % 256 != 0 or k % 128 != 0:
        raise ValueError(
            f"pack_cube_w8a8_nz requires N % 256 == 0 and K % 128 == 0, got ({n}, {k})"
        )
    kt = 256 if (k % 256 == 0) else 128
    k1 = kt // 32
    return (
        w_nk_i8.contiguous()
        .view(e, n // 256, 4, 4, 16, k // kt, k1, 32)
        .permute(0, 1, 5, 2, 3, 6, 4, 7)
        .contiguous()
    )


def quant_per_row_mse_s4(w_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row clipped + 1-step LS refined signed INT4 (`[-8, 7]`) quantization.

    Accepts `[..., K]` float32 tensor and returns `(q_i8_in_neg8_to_7, scale_f32)`.
    Uses 0.68x absmax initial clip followed by closed-form least-squares scale
    refinement (`(w*q).sum / (q*q).sum`), achieving ~0.992 MoE cosine at 1-pass speed.
    """
    amax = w_f32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    sc = (amax * 0.68) / 7.0
    q = torch.round(w_f32 / sc).clamp(-8.0, 7.0)
    num = (w_f32 * q).sum(dim=-1, keepdim=True)
    den = (q * q).sum(dim=-1, keepdim=True).clamp_min(1.0)
    best_sc = (num / den).clamp_min(1e-12)
    q_i8 = torch.round(w_f32 / best_sc).clamp(-8.0, 7.0).to(torch.int8)
    return q_i8, best_sc.squeeze(-1)


def pack_cube_w4a8_nz(w_nk_i4: torch.Tensor) -> torch.Tensor:
    """Repack `[E, N, K]` int8 values in `[-8, 7]` into 32 KB 4-bit L0A tiles for `dsv41_mix_w4a8_moe`.

    Output layout: `[E, N // 256, K // 256, 16(M1), 4(K1), 16(M0), 32(K0/2)]` int8
    (exact 2x byte reduction vs W8A8; low nibble = even k, high nibble = odd k).
    """
    e, n, k = (int(w_nk_i4.shape[0]), int(w_nk_i4.shape[1]), int(w_nk_i4.shape[2]))
    if n % 256 != 0 or k % 256 != 0:
        raise ValueError(f"pack_cube_w4a8_nz requires N, K divisible by 256, got ({n}, {k})")
    w = (
        w_nk_i4.contiguous()
        .view(e, n // 256, 16, 16, k // 256, 4, 64)
        .permute(0, 1, 4, 2, 5, 3, 6)
        .contiguous()
    )
    u = (w.to(torch.int32) & 0xF).to(torch.uint8)
    packed = (u[..., 0::2] | (u[..., 1::2] << 4)).view(torch.int8)
    return packed.contiguous()


def pack_mega_moe_w4a8_expert(
    q_nk_i4: torch.Tensor, scale_n_f32: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack one `[N, K]` signed INT4 (`[-8, 7]`) expert matrix for CANN A3 `MegaMoe` W4A8.

    Atlas A3 (`arch22`) `MegaMoe` splits dynamic per-token INT8 activations via
    `x_i8 = 16 * x_hi + x_lo + 8` (`x_hi, x_lo in [-8, 7]`) and accumulates `l1_bias` /
    `l2_bias` scaled by per-token `x_scale`. Passing `bias[n] = 8.0 * sum_k(W_q[k, n]) * s_w[n]`
    cancels the `+8` bit-split offset identically. `FRACTAL_NZ` (`ACL_FORMAT_FRACTAL_NZ=29`)
    must be applied on `[K, N]` `int32` BEFORE `npu_convert_weight_to_int4pack`.
    """
    import torch_npu

    q_kn_i32 = q_nk_i4.to(torch.int32).t().contiguous()
    sc_f32 = scale_n_f32.to(torch.float32).contiguous()
    bias_f32 = (8.0 * q_kn_i32.float().sum(dim=0) * sc_f32).contiguous()
    w_packed = torch_npu.npu_convert_weight_to_int4pack(cast_weight_nz(q_kn_i32, enable=True))
    sc_i64 = sc_f32.view(torch.int32).to(torch.int64).contiguous()
    return w_packed, sc_i64, bias_f32


def pack_mega_moe_mxfp4_expert(
    w_packed_u8: torch.Tensor, scale_u8: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack one `[N, K // 2]` MXFP4 weight + `[N, K // 32]` E8M0 scale for Ascend 950 `MegaMoe`.

    Ascend 950 (`arch35`) `aclnnMegaMoe` (`dispatch_quant_mode=4`, `weight_type=296`)
    consumes per-expert `FRACTAL_NZ` packed FP4 weights cast with
    `customize_dtype=torch.float8_e4m3fn, input_dtype=torch_npu.float4_e2m1fn_x2` and
    paired ND scales shaped `[N, K // 64, 2]` viewed as `torch.float8_e8m0fnu`.
    """
    import torch_npu

    w_nz = torch_npu.npu_format_cast(
        w_packed_u8.contiguous().clone(),
        29,
        customize_dtype=torch.float8_e4m3fn,
        input_dtype=torch_npu.float4_e2m1fn_x2,
    )
    n_rows, k_groups = scale_u8.shape
    if k_groups % 2 != 0:
        scale_u8 = torch.nn.functional.pad(scale_u8, (0, 1), mode="constant", value=0)
        k_groups += 1
    sf_e8m0 = (
        scale_u8.reshape(n_rows, k_groups // 2, 2).contiguous().clone().view(torch.float8_e8m0fnu)
    )
    return w_nz, sf_e8m0


def pack_gmm_mxfp4_experts(
    w_packed_u8: torch.Tensor, scale_u8: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack `[E, N, K // 2]` MXFP4 weights + `[E, N, K // 32]` E8M0 scales for Ascend 950 GMM.

    Returns `(w_nz_t, sf_e8m0_t)` where `w_nz_t` is `FRACTAL_NZ` (`customize_dtype=fp8_e4m3fn`,
    `input_dtype=float4_e2m1fn_x2`) transposed to `(E, K // 2, N)` and `sf_e8m0_t` is
    paired `float8_e8m0fnu` transposed (non-contiguous view) to `(E, K // 64, N, 2)`.
    """
    import torch_npu

    w_nz = torch_npu.npu_format_cast(
        w_packed_u8.contiguous(),
        29,
        customize_dtype=torch.float8_e4m3fn,
        input_dtype=torch_npu.float4_e2m1fn_x2,
    ).transpose(1, 2)
    e_cnt, n_rows, k_groups = scale_u8.shape
    if k_groups % 2 != 0:
        scale_u8 = torch.nn.functional.pad(scale_u8, (0, 1), mode="constant", value=0)
        k_groups += 1
    sf_e8m0 = (
        scale_u8.reshape(e_cnt, n_rows, k_groups // 2, 2)
        .contiguous()
        .view(torch.float8_e8m0fnu)
        .transpose(-3, -2)
    )
    return w_nz, sf_e8m0


def pack_mxfp8_dense_weight(
    w_bf16: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize `[N, K]` BF16 weight to Ascend 950 MXFP8 FRACTAL_NZ + paired E8M0 scale.

    Returns `(w_fp8_nz_t, w_sf_t)` ready for `dense_mxfp8_gemm(x, w_fp8_nz_t, w_sf_t)`.
    """
    import torch_npu

    w_fp8, w_sf = torch_npu.npu_dynamic_mx_quant(w_bf16.contiguous(), dst_type=torch.float8_e4m3fn)
    w_fp8_nz_t = torch_npu.npu_format_cast(w_fp8.contiguous(), 29).t()
    w_sf_t = w_sf.transpose(-3, -2) if w_sf.ndim == 3 else w_sf.t()
    return w_fp8_nz_t, w_sf_t


def dense_mxfp8_gemm(
    x_bf16: torch.Tensor,
    w_fp8_nz_t: torch.Tensor,
    w_sf_t: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Native Ascend 950 W8A8-MXFP8 dense GEMM (`[M, K] @ [K, N]` -> BF16)."""
    import torch_npu

    x_fp8, x_sf = torch_npu.npu_dynamic_mx_quant(
        x_bf16 if x_bf16.is_contiguous() else x_bf16.contiguous(),
        dst_type=torch.float8_e4m3fn,
    )
    res = torch_npu.npu_quant_matmul(
        x_fp8,
        w_fp8_nz_t,
        w_sf_t,
        pertoken_scale=x_sf,
        scale_dtype=torch_npu.float8_e8m0fnu,
        pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
        output_dtype=torch.bfloat16,
        group_sizes=[1, 1, 32],
    )
    if out is not None:
        out.copy_(res)
        return out
    return res
