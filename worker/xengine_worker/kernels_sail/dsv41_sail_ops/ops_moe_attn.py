# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""DeepSeek-V4.1-Flash compute kernels for T-Head PPU-ZW810E (`SAIL 1.7` + `Triton-for-SAIL`).

Provides:
1. HGGC C++/CUDA low-latency decode/verify kernels (`rmsnorm_bf16`, `mhc_*`, `rope_inplace`,
   `inplace_act_quant`, `inplace_fp4_quant`, `dsv41_router_topk`, `mxfp4_moe_gemv_*`,
   `engram_lookup_dequant`, `sparse_attn_tp8_hggc`).
2. `triton-for-sail` AIU Tensor-Core kernels for prefill/batched execution:
   - `_mxfp4_moe_grouped_gate_up_kernel` & `_mxfp4_moe_grouped_down_kernel` (branchless integer
     bitshift E2M1+UE8M0 -> IEEE BF16 unpacking directly into `tl.dot` on `810E` AIUs!).
   - `_triton_sparse_attn_tp8_kernel` (paged sparse MQA `h_local=8->16`, `d=512`, `attn_sink`).
3. `flash_mla.flash_mla_sparse_fwd` wrapper with analytical `log2`-LSE `attn_sink` rescaling.
"""

from __future__ import annotations

import math

import torch
import triton

from xengine_worker.kernels_sail.ppu_collectives import get_sail_ops_extension

from xengine_worker.kernels_sail.dsv41_sail_ops.ops_norm_mhc_indexer import (
    _DEQ_W_FALLBACK_CACHE,
    act_quant_ue8m0,
    inplace_act_quant_ue8m0,
)
from xengine_worker.kernels_sail.dsv41_sail_ops.triton_kernels import (
    _moe_combine_pairs_and_shared_kernel,
    _mxfp4_moe_grouped_down_kernel,
    _mxfp4_moe_grouped_gate_up_kernel,
    _triton_indexer_paged_score_compact_kernel,
    _triton_sparse_attn_fast_kernel,
    _triton_sparse_attn_splitk_fast_stage1_kernel,
    _triton_sparse_attn_splitk_stage1_kernel,
    _triton_sparse_attn_tp8_kernel,
    is_flash_mla_available,
)

def _get_dequant_acblas_scratch(
    dev: torch.device,
    chunk_t: int,
    max_bm: int,
    inter_per_rank: int,
    hidden_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = dev.index or 0
    cached = _DEQ_W_FALLBACK_CACHE.get(key)
    req_w = chunk_t * (2 * inter_per_rank) * hidden_dim
    req_a = chunk_t * max_bm * hidden_dim
    req_gu = chunk_t * max_bm * (2 * inter_per_rank)
    req_i = chunk_t * max_bm * inter_per_rank
    if (
        cached is None
        or cached[0].numel() < req_w
        or cached[1].numel() < req_a
        or cached[2].numel() < req_gu
        or cached[3].numel() < req_i
    ):
        cached = (
            torch.zeros((req_w,), dtype=torch.bfloat16, device=dev),
            torch.zeros((req_a,), dtype=torch.bfloat16, device=dev),
            torch.zeros((req_gu,), dtype=torch.float32, device=dev),
            torch.zeros((req_i,), dtype=torch.bfloat16, device=dev),
        )
        _DEQ_W_FALLBACK_CACHE[key] = cached
    return cached


def dsv41_moe_tp8_forward(
    x: torch.Tensor,
    *,
    gate_weight: torch.Tensor,
    gate_bias: torch.Tensor,
    shared_w13_bf16: torch.Tensor,
    shared_w2_bf16: torch.Tensor,
    experts_w13_packed: torch.Tensor,
    experts_w13_scale: torch.Tensor,
    experts_w2_packed: torch.Tensor,
    experts_w2_scale: torch.Tensor,
    top_k: int,
    route_scale: float,
    swiglu_limit: float,
    router_logits_buf: torch.Tensor,
    topk_weights_buf: torch.Tensor,
    topk_ids_buf: torch.Tensor,
    shared_gu_buf: torch.Tensor,
    shared_out_buf: torch.Tensor,
    moe_inter_buf: torch.Tensor,
    sorted_pair_ids_buf: torch.Tensor,
    expert_ids_per_tile_buf: torch.Tensor,
    num_valid_tiles_buf: torch.Tensor,
    pair_out_buf: torch.Tensor,
    moe_out_buf: torch.Tensor,
    act_quant_x_buf: torch.Tensor | None = None,
    x_quant_precomputed: torch.Tensor | None = None,
    deq_w_buf: torch.Tensor | None = None,
    tile_a_buf: torch.Tensor | None = None,
    tile_gu_buf: torch.Tensor | None = None,
    tile_inter_buf: torch.Tensor | None = None,
    gate_weight_ozaki_bf16: torch.Tensor | None = None,
    router_ozaki_buf: torch.Tensor | None = None,
    router_mode: str = "fp32",
    gemv_max_rows: int = 16,
    gemv_threads: int = 256,
    block_m: int = 32,
    num_warps: int = 4,
    prefill_backend: str = "triton_grouped",
    gate_bias_vl: torch.Tensor | None = None,
    is_image_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """TP=8 routed MXFP4 + shared BF16 MoE forward (returns unreduced local BF16 sum)."""
    rows, hidden_dim = x.shape
    num_experts = gate_weight.shape[0]
    inter_per_rank = shared_w2_bf16.shape[1]
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(x.device).cuda_stream

    # 1. Router logits (`fp32` exact or `ozaki_bf16` / `ozaki_fast_fp4` 2xBF16->FP32 Tensor Core) + Top-K
    fast_fp4 = router_mode == "ozaki_fast_fp4"
    use_ozaki_rtr = router_mode in ("ozaki_bf16", "ozaki_fast_fp4")
    if use_ozaki_rtr and gate_weight_ozaki_bf16 is not None:
        r_logits = (
            router_ozaki_buf.view(-1)[: rows * 2 * num_experts].view(rows, 2 * num_experts)
            if (router_ozaki_buf is not None and router_ozaki_buf.numel() >= rows * 2 * num_experts)
            else torch.empty((rows, 2 * num_experts), dtype=torch.float32, device=x.device)
        )
        ext.launch_gemm_bf16_f32_nt(x, gate_weight_ozaki_bf16, r_logits)
    else:
        r_logits = router_logits_buf.view(-1)[: rows * num_experts].view(rows, num_experts)
        torch.matmul(x.float(), gate_weight.t(), out=r_logits)
    t_weights = topk_weights_buf.view(-1)[: rows * top_k].view(rows, top_k)
    t_ids = topk_ids_buf.view(-1)[: rows * top_k].view(rows, top_k)
    if gate_bias_vl is not None and is_image_mask is not None:
        raw_logits = (
            r_logits[:, :num_experts] + r_logits[:, num_experts:]
            if r_logits.shape[1] == 2 * num_experts
            else r_logits
        )
        scores = torch.sqrt(torch.nn.functional.softplus(raw_logits.float()).clamp_min(0.0))
        row_bias = torch.where(
            is_image_mask[:rows].unsqueeze(1),
            gate_bias_vl.unsqueeze(0),
            gate_bias.unsqueeze(0),
        )
        _, top_idx = torch.topk(scores + row_bias, k=top_k, dim=-1, sorted=False)
        top_w = scores.gather(1, top_idx)
        top_w = (top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1.0e-20)) * float(route_scale)
        t_ids.copy_(top_idx.to(torch.int32))
        t_weights.copy_(top_w.to(torch.float32))
    else:
        ext.launch_dsv41_router_topk(
            r_logits, gate_bias, t_weights, t_ids, top_k, float(route_scale), stream_handle
        )

    do_ue8m0 = act_quant_x_buf is not None or x_quant_precomputed is not None
    if x_quant_precomputed is not None:
        x_in = x_quant_precomputed[:rows]
    elif act_quant_x_buf is not None:
        x_in = act_quant_ue8m0(x, out=act_quant_x_buf[:rows])
    else:
        x_in = x

    # 2. Shared expert (`[rows, 5120] -> [rows, 2 * 288] -> fused clamped SwiGLU + UE8M0 -> [rows, 5120]`)
    sh_gu = shared_gu_buf[:rows]
    torch.matmul(x_in, shared_w13_bf16.t(), out=sh_gu)
    sh_act = moe_inter_buf.view(-1)[: rows * inter_per_rank].view(rows, inter_per_rank)
    ext.launch_shared_swiglu_quant_bf16(
        sh_gu,
        sh_act,
        float(swiglu_limit),
        1 if do_ue8m0 else 0,
        stream_handle,
    )
    sh_out = shared_out_buf[:rows]
    torch.matmul(sh_act, shared_w2_bf16.t(), out=sh_out)

    # 3. Routed MXFP4 experts
    out = moe_out_buf[:rows]
    num_pairs = rows * top_k
    inter = moe_inter_buf[:num_pairs]
    gemv_thr_arg = -gemv_threads if fast_fp4 else gemv_threads
    if rows <= gemv_max_rows:
        ext.launch_mxfp4_moe_gemv_gate_up(
            x_in,
            experts_w13_packed,
            experts_w13_scale,
            t_ids,
            t_weights,
            inter,
            float(swiglu_limit),
            gemv_thr_arg,
            stream_handle,
        )
        if do_ue8m0:
            inplace_act_quant_ue8m0(inter)
        ext.launch_mxfp4_moe_gemv_down_combine(
            inter,
            experts_w2_packed,
            experts_w2_scale,
            t_ids,
            sh_out,
            out,
            top_k,
            gemv_thr_arg,
            stream_handle,
        )
    elif prefill_backend in ("dequant_acblas", "dequant_acblas_exact") and (
        not torch.cuda.is_current_stream_capturing() or deq_w_buf is not None
    ):
        is_exact = prefill_backend == "dequant_acblas_exact"
        if is_exact and rows >= 4096:
            eff_bm = 128
        else:
            eff_bm = 64 if rows >= 1024 else (32 if rows >= 256 else block_m)
        max_tiles = (num_pairs + eff_bm - 1) // eff_bm + num_experts
        ext.launch_moe_align_block_size(
            t_ids.view(-1),
            sorted_pair_ids_buf[: max_tiles * eff_bm],
            expert_ids_per_tile_buf[:max_tiles],
            num_valid_tiles_buf,
            num_experts,
            eff_bm,
            stream_handle,
        )
        upper_tiles = min(
            max_tiles,
            min(num_experts, num_pairs) + max(0, num_pairs - num_experts) // eff_bm,
        )
        if is_exact and not torch.cuda.is_current_stream_capturing() and rows >= 512:
            eff_tiles = min(upper_tiles, int(num_valid_tiles_buf[0].item()))
        else:
            eff_tiles = upper_tiles
        chunk_t = 128 if (is_exact and eff_bm <= 64 and rows >= 1024) else 64
        w13_rows = 2 * inter_per_rank
        need_a = chunk_t * eff_bm * hidden_dim
        need_gu = chunk_t * eff_bm * w13_rows
        need_i = chunk_t * eff_bm * inter_per_rank
        if (
            deq_w_buf is None
            or tile_a_buf is None
            or tile_a_buf.numel() < need_a
            or tile_gu_buf is None
            or tile_gu_buf.dtype != torch.float32
            or tile_gu_buf.numel() < need_gu
            or tile_inter_buf is None
            or tile_inter_buf.numel() < need_i
        ):
            deq_w_buf, tile_a_buf, tile_gu_buf, tile_inter_buf = _get_dequant_acblas_scratch(
                x.device, chunk_t, max(64, eff_bm), inter_per_rank, hidden_dim
            )
        p_out = pair_out_buf[:num_pairs]
        for t_off in range(0, eff_tiles, chunk_t):
            ct = min(chunk_t, eff_tiles - t_off)
            deq_ct_arg = ct
            ta_v = tile_a_buf.view(-1)[: ct * eff_bm * hidden_dim].view(ct, eff_bm, hidden_dim)
            dw13_v = deq_w_buf.view(-1)[: ct * w13_rows * hidden_dim].view(
                ct, w13_rows, hidden_dim
            )
            tgu_v = tile_gu_buf.view(-1)[: ct * eff_bm * w13_rows].view(ct, eff_bm, w13_rows)
            ti_v = tile_inter_buf.view(-1)[: ct * eff_bm * inter_per_rank].view(
                ct, eff_bm, inter_per_rank
            )
            dw2_v = deq_w_buf.view(-1)[: ct * hidden_dim * inter_per_rank].view(
                ct, hidden_dim, inter_per_rank
            )

            ext.launch_moe_gather_tile_inputs_bf16(
                x_in,
                sorted_pair_ids_buf,
                num_valid_tiles_buf,
                ta_v,
                t_off,
                ct,
                eff_bm,
                top_k,
                stream_handle,
            )
            ext.launch_dequant_mxfp4_tiles_bf16(
                experts_w13_packed,
                experts_w13_scale,
                expert_ids_per_tile_buf,
                num_valid_tiles_buf,
                dw13_v,
                t_off,
                deq_ct_arg,
                stream_handle,
            )
            ext.launch_bmm_bf16_f32_nt(ta_v, dw13_v, tgu_v)
            ext.launch_moe_tile_swiglu_quant_bf16(
                tgu_v,
                sorted_pair_ids_buf,
                num_valid_tiles_buf,
                t_weights.view(-1),
                ti_v,
                t_off,
                ct,
                eff_bm,
                float(swiglu_limit),
                1 if do_ue8m0 else 0,
                stream_handle,
            )
            ext.launch_dequant_mxfp4_tiles_bf16(
                experts_w2_packed,
                experts_w2_scale,
                expert_ids_per_tile_buf,
                num_valid_tiles_buf,
                dw2_v,
                t_off,
                deq_ct_arg,
                stream_handle,
            )
            torch.bmm(ti_v, dw2_v.transpose(1, 2), out=ta_v)
            ext.launch_moe_scatter_tile_outputs_bf16(
                ta_v,
                sorted_pair_ids_buf,
                num_valid_tiles_buf,
                p_out,
                t_off,
                ct,
                eff_bm,
                stream_handle,
            )
        ext.launch_moe_combine_pairs_shared_bf16(
            p_out, sh_out, out, top_k, stream_handle
        )
    else:
        max_tiles = (num_pairs + block_m - 1) // block_m + num_experts
        ext.launch_moe_align_block_size(
            t_ids.view(-1),
            sorted_pair_ids_buf[: max_tiles * block_m],
            expert_ids_per_tile_buf[:max_tiles],
            num_valid_tiles_buf,
            num_experts,
            block_m,
            stream_handle,
        )
        block_n_gu = 64
        _mxfp4_moe_grouped_gate_up_kernel[
            (max_tiles, triton.cdiv(inter_per_rank, block_n_gu))
        ](
            x_in,
            experts_w13_packed,
            experts_w13_scale,
            sorted_pair_ids_buf,
            expert_ids_per_tile_buf,
            num_valid_tiles_buf,
            t_weights.view(-1),
            inter,
            top_k=top_k,
            hidden_dim=hidden_dim,
            inter_per_rank=inter_per_rank,
            swiglu_limit=float(swiglu_limit),
            BLOCK_M=block_m,
            BLOCK_N=block_n_gu,
            num_warps=num_warps,
        )
        if do_ue8m0:
            inplace_act_quant_ue8m0(inter)
        block_n_dn = 64
        p_out = pair_out_buf[:num_pairs]
        _mxfp4_moe_grouped_down_kernel[
            (max_tiles, triton.cdiv(hidden_dim, block_n_dn))
        ](
            inter,
            experts_w2_packed,
            experts_w2_scale,
            sorted_pair_ids_buf,
            expert_ids_per_tile_buf,
            num_valid_tiles_buf,
            p_out,
            hidden_dim=hidden_dim,
            inter_per_rank=inter_per_rank,
            BLOCK_M=block_m,
            BLOCK_N=block_n_dn,
            num_warps=num_warps,
        )
        _moe_combine_pairs_and_shared_kernel[(rows, triton.cdiv(hidden_dim, 256))](
            p_out,
            sh_out,
            out,
            top_k=top_k,
            hidden_dim=hidden_dim,
            BLOCK_D=256,
            num_warps=4,
        )
    return out


def sparse_attn_tp8_forward(
    q: torch.Tensor,
    kv_arena: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor,
    *,
    out: torch.Tensor,
    partial_acc: torch.Tensor,
    partial_m: torch.Tensor,
    partial_l: torch.Tensor,
    q_pad64_buf: torch.Tensor | None = None,
    sm_scale: float,
    backend: str = "auto",
) -> torch.Tensor:
    """Execute paged sparse MQA (`q: [M, 8, 512]`, `kv_arena: [S_tot, 1, 512]`, `topk_idxs: [M, K]`)."""
    rows = q.shape[0]
    max_topk = topk_idxs.shape[1]
    eff_backend = backend
    if eff_backend == "auto":
        # HGGC Split-K MQA (`8` heads native) for decode/verify (`rows <= 32`);
        # FlashMLA AIU Tensor-Core (`topk % 128 == 0`) or Triton TP8 for large prefill (`rows > 32`).
        if rows <= 32:
            eff_backend = "hggc_tp8"
        elif is_flash_mla_available() and (max_topk % 128 == 0):
            eff_backend = "flash_mla"
        else:
            eff_backend = "triton_tp8"

    if (
        eff_backend == "flash_mla"
        and is_flash_mla_available()
        and (max_topk % 128 == 0)
        and not torch.cuda.is_current_stream_capturing()
    ):
        from flash_mla import flash_mla_sparse_fwd

        if q_pad64_buf is not None and q_pad64_buf.shape[0] >= rows:
            q_pad = q_pad64_buf[:rows]
            q_pad[:, :8, :].copy_(q)
            q_pad[:, 8:, :].zero_()
        else:
            q_pad = torch.zeros((rows, 64, 512), dtype=torch.bfloat16, device=q.device)
            q_pad[:, :8, :] = q
        out_pad, _max_logits, lse = flash_mla_sparse_fwd(
            q_pad, kv_arena, topk_idxs.unsqueeze(1), float(sm_scale), d_v=512
        )
        lse_nat = lse[:, :8].float() * math.log(2.0)
        scale_sink = torch.where(
            torch.isfinite(lse_nat),
            torch.sigmoid(lse_nat - attn_sink.view(1, 8)),
            torch.zeros_like(lse_nat),
        )
        out.copy_((out_pad[:, :8, :].float() * scale_sink.unsqueeze(-1)).to(torch.bfloat16))
        return out

    if eff_backend in ("triton_splitk", "triton_splitk_fast"):
        use_fast = eff_backend == "triton_splitk_fast"
        if rows <= 32 and max_topk >= 256:
            sk = 8 if rows <= 8 else 4
            if (
                partial_acc.shape[0] >= rows * sk * 8
                and partial_m.numel() >= rows * sk * 8
                and partial_l.numel() >= rows * sk * 8
            ):
                ext = get_sail_ops_extension()
                stream_handle = torch.cuda.current_stream(q.device).cuda_stream
                stage1_kernel = (
                    _triton_sparse_attn_splitk_fast_stage1_kernel
                    if use_fast
                    else _triton_sparse_attn_splitk_stage1_kernel
                )
                stage1_kernel[(rows, sk)](
                    q,
                    kv_arena,
                    topk_idxs,
                    partial_acc,
                    partial_m,
                    partial_l,
                    max_topk,
                    sk,
                    float(sm_scale),
                    BLOCK_K=64,
                    num_warps=4,
                )
                ext.launch_sparse_attn_tp8_reduce(
                    partial_acc,
                    partial_m,
                    partial_l,
                    attn_sink,
                    out,
                    sk,
                    stream_handle,
                )
                return out
        fallback_kernel = (
            _triton_sparse_attn_fast_kernel if use_fast else _triton_sparse_attn_tp8_kernel
        )
        fallback_kernel[(rows,)](
            q,
            kv_arena,
            attn_sink,
            topk_idxs,
            out,
            max_topk,
            float(sm_scale),
            BLOCK_K=64,
            num_warps=4,
        )
        return out

    if eff_backend == "triton_tp8":
        _triton_sparse_attn_tp8_kernel[(rows,)](
            q,
            kv_arena,
            attn_sink,
            topk_idxs,
            out,
            max_topk,
            float(sm_scale),
            BLOCK_K=64,
            num_warps=4,
        )
        return out

    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(q.device).cuda_stream
    ext.launch_sparse_attn_tp8_bf16(
        q,
        kv_arena,
        attn_sink,
        topk_idxs,
        partial_acc,
        partial_m,
        partial_l,
        out,
        float(sm_scale),
        stream_handle,
    )
    return out


def fused_qr_norm_quant(
    qr_inout: torch.Tensor,
    q_norm_weight: torch.Tensor,
    *,
    qr_quant_out: torch.Tensor,
    write_unquant: bool = False,
    eps: float = 1e-6,
) -> torch.Tensor:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(qr_inout.device).cuda_stream
    ext.launch_fused_qr_norm_quant_bf16(
        qr_inout,
        q_norm_weight,
        qr_quant_out,
        1 if write_unquant else 0,
        float(eps),
        stream_handle,
    )
    return qr_quant_out


def fused_kv_norm_rope_quant_store(
    wkv_in: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    positions: torch.Tensor,
    swa_write_slots: torch.Tensor,
    *,
    kv_arena: torch.Tensor,
    layer_swa_base: int,
    rope_dim: int = 64,
    eps: float = 1e-6,
) -> None:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(wkv_in.device).cuda_stream
    ext.launch_fused_kv_norm_rope_quant_store_bf16(
        wkv_in,
        kv_norm_weight,
        cos_sin,
        positions,
        swa_write_slots,
        kv_arena,
        int(rope_dim),
        int(layer_swa_base),
        float(eps),
        stream_handle,
    )


def fill_layer_swa_topk(
    base_swa_win_slots: torch.Tensor,
    out_topk: torch.Tensor,
    *,
    layer_swa_base: int,
) -> None:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(base_swa_win_slots.device).cuda_stream
    ext.launch_fill_layer_swa_topk_i32(
        base_swa_win_slots,
        out_topk,
        int(layer_swa_base),
        stream_handle,
    )


def cand_mask_tile_union_compact(
    cand_blk_mask: torch.Tensor,
    *,
    active_blk_ids_out: torch.Tensor,
    num_active_blks_out: torch.Tensor,
    num_blk: int,
) -> int:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(cand_blk_mask.device).cuda_stream
    ext.launch_cand_mask_tile_union_compact(
        cand_blk_mask,
        active_blk_ids_out,
        num_active_blks_out,
        int(num_blk),
        stream_handle,
    )
    return int(num_active_blks_out[0].item())


def indexer_paged_score_tc_compact(
    q_idx: torch.Tensor,
    w_idx: torch.Tensor,
    k_cache: torch.Tensor,
    mla_bt_row: torch.Tensor,
    active_blk_ids: torch.Tensor,
    positions: torch.Tensor,
    *,
    scores_out: torch.Tensor,
    weight_scale: float,
    compress_ratio: int,
    lat_pp: int,
    bt_width: int,
    compact_c: int,
    cand_block_size: int = 8,
) -> torch.Tensor:
    rows = int(q_idx.shape[0])
    if rows <= 0 or compact_c <= 0:
        return scores_out
    block_m = 64
    block_c = 64
    grid = (triton.cdiv(rows, block_m), triton.cdiv(compact_c, block_c))
    _triton_indexer_paged_score_compact_kernel[grid](
        q_idx,
        w_idx,
        k_cache,
        mla_bt_row,
        active_blk_ids,
        positions,
        scores_out,
        float(weight_scale),
        int(compress_ratio),
        int(lat_pp),
        int(bt_width),
        int(compact_c),
        int(cand_block_size),
        rows,
        BLOCK_M=block_m,
        BLOCK_C=block_c,
        num_warps=4,
    )
    return scores_out


def indexer_longctx_topk512_compact_slots(
    scores_red: torch.Tensor,
    cand_blk_mask: torch.Tensor,
    active_blk_ids: torch.Tensor,
    mla_bt: torch.Tensor,
    row_seq_ids: torch.Tensor,
    positions: torch.Tensor,
    *,
    shared_full_topk: torch.Tensor,
    compress_ratio: int,
    lat_pp: int,
    bt_width: int,
    compact_c: int,
    mla_arena_base: int,
    cand_block_size: int = 8,
) -> None:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(scores_red.device).cuda_stream
    ext.launch_indexer_longctx_topk512_compact_slots(
        scores_red,
        cand_blk_mask,
        active_blk_ids,
        mla_bt,
        row_seq_ids,
        positions,
        shared_full_topk,
        int(compress_ratio),
        int(lat_pp),
        int(bt_width),
        int(compact_c),
        int(mla_arena_base),
        int(cand_block_size),
        stream_handle,
    )
