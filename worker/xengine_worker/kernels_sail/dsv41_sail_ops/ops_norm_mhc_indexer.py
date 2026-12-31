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


import torch
import triton

from xengine_worker.kernels_sail.ppu_collectives import get_sail_ops_extension

from xengine_worker.kernels_sail.dsv41_sail_ops.triton_kernels import (
    _triton_indexer_paged_score_kernel,
)

def rmsnorm_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1.0e-20,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    ext = get_sail_ops_extension()
    y = torch.empty_like(x) if out is None else out
    stream_handle = torch.cuda.current_stream(x.device).cuda_stream
    ext.launch_rmsnorm_bf16(x, weight, y, float(eps), stream_handle)
    return y


def act_quant_ue8m0(
    src: torch.Tensor, *, out: torch.Tensor | None = None
) -> torch.Tensor:
    ext = get_sail_ops_extension()
    dst = src if out is None else out
    stream_handle = torch.cuda.current_stream(src.device).cuda_stream
    ext.launch_act_quant_ue8m0_bf16(src, dst, stream_handle)
    return dst


def inplace_act_quant_ue8m0(x: torch.Tensor) -> torch.Tensor:
    return act_quant_ue8m0(x, out=x)


def inplace_fp4_quant(
    x: torch.Tensor,
    *,
    block_size: int = 32,
    is_e4m3_scale: bool = False,
) -> torch.Tensor:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(x.device).cuda_stream
    ext.launch_inplace_fp4_quant_bf16(
        x, block_size, 1 if is_e4m3_scale else 0, stream_handle
    )
    return x


def apply_rope_inplace(
    x: torch.Tensor,
    cos_sin_table: torch.Tensor,
    positions_i32: torch.Tensor,
    *,
    rope_dim: int = 64,
    inverse: bool = False,
) -> torch.Tensor:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(x.device).cuda_stream
    ext.launch_rope_inplace_bf16(
        x,
        cos_sin_table,
        positions_i32,
        rope_dim,
        1 if inverse else 0,
        stream_handle,
    )
    return x


def mhc_mixes_sinkhorn(
    x: torch.Tensor,
    hc_fn_f32: torch.Tensor,
    hc_fn_bf16: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    *,
    pre_out: torch.Tensor,
    post_out: torch.Tensor,
    comb_out: torch.Tensor,
    raw_proj_buf: torch.Tensor | None = None,
    split_k_part_buf: torch.Tensor | None = None,
    split_k_counters_buf: torch.Tensor | None = None,
    hc_fn_ozaki_bf16: torch.Tensor | None = None,
    ozaki_proj_buf: torch.Tensor | None = None,
    split_k: int = 1,
    fused_max_rows: int = 16,
    backend: str = "legacy_2pass",
    norm_eps: float = 1.0e-20,
    hc_eps: float = 1.0e-6,
    sinkhorn_iters: int = 20,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = x.shape[0]
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(x.device).cuda_stream
    if backend == "vec_1pass_ozaki":
        # For large prefill (`rows > 256`), Tensor-Core Ozaki 2xBF16->FP32 beats SIMT even if
        # `fused_max_rows` was set to 4096 under legacy_2pass!
        vec_max_rows = min(fused_max_rows, 256)
        if rows <= vec_max_rows:
            eff_sk = split_k
            while eff_sk > 1 and rows * eff_sk > 512:
                eff_sk //= 2
            if (
                eff_sk > 1
                and (
                    split_k_part_buf is None
                    or split_k_part_buf.numel() < rows * eff_sk * 25
                    or split_k_counters_buf is None
                    or split_k_counters_buf.numel() < rows
                )
            ):
                eff_sk = 1
            dummy_part = pre_out if split_k_part_buf is None else split_k_part_buf
            dummy_cnt = (
                torch.zeros((max(1, rows),), dtype=torch.int32, device=x.device)
                if (split_k_counters_buf is None and eff_sk > 1)
                else (
                    split_k_counters_buf
                    if split_k_counters_buf is not None
                    else torch.empty((0,), dtype=torch.int32, device=x.device)
                )
            )
            ext.launch_mhc_vec_single_splitk_bf16(
                x,
                hc_fn_f32,
                hc_scale,
                hc_base,
                dummy_part,
                dummy_cnt,
                pre_out,
                post_out,
                comb_out,
                eff_sk,
                float(norm_eps),
                float(hc_eps),
                sinkhorn_iters,
                stream_handle,
            )
            return pre_out, post_out, comb_out

        if hc_fn_ozaki_bf16 is not None:
            oz_proj = (
                ozaki_proj_buf[:rows]
                if (ozaki_proj_buf is not None and ozaki_proj_buf.shape[0] >= rows)
                else torch.empty((rows, 48), dtype=torch.float32, device=x.device)
            )
            ext.launch_gemm_bf16_f32_nt(x.view(rows, -1), hc_fn_ozaki_bf16, oz_proj)
            ext.launch_mhc_sinkhorn_ozaki_vec(
                x,
                oz_proj,
                hc_scale,
                hc_base,
                pre_out,
                post_out,
                comb_out,
                float(norm_eps),
                float(hc_eps),
                sinkhorn_iters,
                stream_handle,
            )
            return pre_out, post_out, comb_out

    if rows <= fused_max_rows:
        eff_sk = split_k
        while eff_sk > 1 and rows * eff_sk > 256:
            eff_sk //= 2
        if (
            eff_sk > 1
            and split_k_part_buf is not None
            and split_k_part_buf.numel() >= rows * eff_sk * 25
        ):
            ext.launch_mhc_fused_mixes_splitk_bf16(
                x,
                hc_fn_f32,
                hc_scale,
                hc_base,
                split_k_part_buf,
                pre_out,
                post_out,
                comb_out,
                eff_sk,
                float(norm_eps),
                float(hc_eps),
                sinkhorn_iters,
                stream_handle,
            )
        else:
            ext.launch_mhc_fused_mixes_bf16(
                x,
                hc_fn_f32,
                hc_scale,
                hc_base,
                pre_out,
                post_out,
                comb_out,
                float(norm_eps),
                float(hc_eps),
                sinkhorn_iters,
                stream_handle,
            )
    else:
        x_flat = x.view(rows, -1)
        if raw_proj_buf is not None and raw_proj_buf.shape[0] >= rows:
            proj = raw_proj_buf[:rows]
            # Chunked FP32 projection (`<= 512` rows = `<= 40 MB` temporary) for exact FP32 parity
            for lo in range(0, rows, 512):
                hi = min(rows, lo + 512)
                torch.matmul(x_flat[lo:hi].float(), hc_fn_f32.t(), out=proj[lo:hi])
        else:
            proj = torch.matmul(x_flat, hc_fn_bf16.t()).float()
        ext.launch_mhc_sinkhorn_from_proj(
            x,
            proj,
            hc_scale,
            hc_base,
            pre_out,
            post_out,
            comb_out,
            float(norm_eps),
            float(hc_eps),
            sinkhorn_iters,
            stream_handle,
        )
    return pre_out, post_out, comb_out


def mhc_pre_rmsnorm(
    x: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    normed_out: torch.Tensor,
    aux_out: torch.Tensor | None = None,
    norm_eps: float = 1.0e-20,
) -> torch.Tensor:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(x.device).cuda_stream
    dummy_aux = normed_out if aux_out is None else aux_out
    ext.launch_mhc_pre_rmsnorm_bf16(
        x,
        pre_mix,
        norm_weight,
        normed_out,
        dummy_aux,
        1 if aux_out is not None else 0,
        float(norm_eps),
        stream_handle,
    )
    return normed_out


def mhc_pre_rmsnorm_quant(
    x: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    normed_out: torch.Tensor,
    quant_out: torch.Tensor,
    write_normed: bool = True,
    norm_eps: float = 1.0e-20,
) -> tuple[torch.Tensor, torch.Tensor]:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(x.device).cuda_stream
    ext.launch_mhc_pre_rmsnorm_quant_bf16(
        x,
        pre_mix,
        norm_weight,
        normed_out,
        quant_out,
        1 if write_normed else 0,
        float(norm_eps),
        stream_handle,
    )
    return normed_out, quant_out


def fused_qkv_a_epilogue(
    qkv_a: torch.Tensor,
    q_norm_w: torch.Tensor,
    kv_norm_w: torch.Tensor,
    cos_sin: torch.Tensor,
    positions_i32: torch.Tensor,
    swa_write_slots: torch.Tensor,
    *,
    qr_unquant_out: torch.Tensor,
    qr_quant_out: torch.Tensor,
    kv_arena: torch.Tensor,
    layer_swa_base: int,
    rope_dim: int = 64,
    write_qr_unquant: bool = False,
    eps: float = 1.0e-20,
) -> None:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(qkv_a.device).cuda_stream
    ext.launch_fused_qkv_a_epilogue_bf16(
        qkv_a,
        q_norm_w,
        kv_norm_w,
        cos_sin,
        positions_i32,
        swa_write_slots,
        qr_unquant_out,
        qr_quant_out,
        kv_arena.view(-1, kv_arena.shape[-1]),
        rope_dim,
        1 if write_qr_unquant else 0,
        int(layer_swa_base),
        float(eps),
        stream_handle,
    )


def fused_q_idx_epilogue(
    q_and_idx: torch.Tensor,
    cos_sin: torch.Tensor,
    positions_i32: torch.Tensor,
    *,
    q_out: torch.Tensor,
    q_idx_out: torch.Tensor,
) -> None:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(q_and_idx.device).cuda_stream
    ext.launch_fused_q_idx_epilogue_bf16(
        q_and_idx, cos_sin, positions_i32, q_out, q_idx_out, stream_handle
    )


def fused_inv_rope_act_quant(
    attn_o: torch.Tensor,
    cos_sin: torch.Tensor,
    positions_i32: torch.Tensor,
    *,
    rope_dim: int = 64,
) -> torch.Tensor:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(attn_o.device).cuda_stream
    ext.launch_fused_inv_rope_act_quant_bf16(
        attn_o, cos_sin, positions_i32, rope_dim, stream_handle
    )
    return attn_o


def engram_gated_residual(
    h_stream: torch.Tensor,
    kv_proj: torch.Tensor,
    qk_prod_f32: torch.Tensor,
    *,
    norm_eps: float = 1.0e-20,
) -> torch.Tensor:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(h_stream.device).cuda_stream
    ext.launch_engram_gated_residual_bf16(
        h_stream, kv_proj, qk_prod_f32, float(norm_eps), stream_handle
    )
    return h_stream


def indexer_paged_score(
    q_idx: torch.Tensor,
    w_idx: torch.Tensor,
    k_cache: torch.Tensor,
    mla_bt: torch.Tensor,
    row_seq_ids: torch.Tensor,
    positions_i32: torch.Tensor,
    *,
    scores_out: torch.Tensor,
    weight_scale: float,
    compress_ratio: int,
    lat_pp: int,
    bt_width: int,
    eff_max_c: int,
) -> torch.Tensor:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(q_idx.device).cuda_stream
    ext.launch_indexer_paged_score_bf16(
        q_idx,
        w_idx,
        k_cache,
        mla_bt,
        row_seq_ids,
        positions_i32,
        scores_out,
        float(weight_scale),
        int(compress_ratio),
        int(lat_pp),
        int(bt_width),
        int(eff_max_c),
        stream_handle,
    )
    return scores_out


def indexer_topk512_slots(
    scores_red: torch.Tensor,
    mla_bt: torch.Tensor,
    row_seq_ids: torch.Tensor,
    positions_i32: torch.Tensor,
    *,
    shared_full_topk: torch.Tensor,
    compress_ratio: int,
    lat_pp: int,
    bt_width: int,
    eff_max_c: int,
    mla_arena_base: int,
) -> torch.Tensor:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(scores_red.device).cuda_stream
    ext.launch_indexer_topk512_slots(
        scores_red,
        mla_bt,
        row_seq_ids,
        positions_i32,
        shared_full_topk,
        int(compress_ratio),
        int(lat_pp),
        int(bt_width),
        int(eff_max_c),
        int(mla_arena_base),
        stream_handle,
    )
    return shared_full_topk


def indexer_paged_score_tc(
    q_idx: torch.Tensor,
    w_idx: torch.Tensor,
    k_cache: torch.Tensor,
    mla_bt_row: torch.Tensor,
    positions_i32: torch.Tensor,
    *,
    scores_out: torch.Tensor,
    weight_scale: float,
    compress_ratio: int,
    lat_pp: int,
    bt_width: int,
    eff_max_c: int,
) -> torch.Tensor:
    """Single-sequence AIU Tensor-Core paged Indexer scoring (`BLOCK_M=64, BLOCK_C=128, nw=8`)."""
    rows = int(q_idx.shape[0])
    if rows <= 0 or eff_max_c <= 0:
        return scores_out
    grid = (triton.cdiv(rows, 64), triton.cdiv(eff_max_c, 128))
    _triton_indexer_paged_score_kernel[grid](
        q_idx,
        w_idx,
        k_cache,
        mla_bt_row,
        positions_i32,
        scores_out,
        float(weight_scale),
        int(compress_ratio),
        int(lat_pp),
        int(bt_width),
        int(eff_max_c),
        rows,
        BLOCK_M=64,
        BLOCK_C=128,
        num_warps=8,
    )
    return scores_out


def indexer_candidate_blocks(
    scores_red: torch.Tensor,
    positions_i32: torch.Tensor,
    *,
    cand_blk_mask: torch.Tensor,
    compress_ratio: int,
    eff_max_c: int,
    block_size: int = 8,
    topk_blocks: int = 2048,
) -> torch.Tensor:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(scores_red.device).cuda_stream
    ext.launch_indexer_candidate_blocks(
        scores_red,
        positions_i32,
        cand_blk_mask,
        int(compress_ratio),
        int(eff_max_c),
        int(block_size),
        int(topk_blocks),
        stream_handle,
    )
    return cand_blk_mask


def indexer_longctx_topk512_slots(
    scores_red: torch.Tensor,
    mla_bt: torch.Tensor,
    row_seq_ids: torch.Tensor,
    positions_i32: torch.Tensor,
    *,
    shared_full_topk: torch.Tensor,
    compress_ratio: int,
    lat_pp: int,
    bt_width: int,
    eff_max_c: int,
    mla_arena_base: int,
    cand_blk_mask: torch.Tensor | None = None,
    cand_block_size: int = 8,
) -> torch.Tensor:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(scores_red.device).cuda_stream
    use_cand = 1 if cand_blk_mask is not None else 0
    mask_t = cand_blk_mask if cand_blk_mask is not None else positions_i32
    ext.launch_indexer_longctx_topk512_slots(
        scores_red,
        mask_t,
        mla_bt,
        row_seq_ids,
        positions_i32,
        shared_full_topk,
        int(compress_ratio),
        int(lat_pp),
        int(bt_width),
        int(eff_max_c),
        int(mla_arena_base),
        use_cand,
        int(cand_block_size),
        stream_handle,
    )
    return shared_full_topk


def mhc_post(
    sub_out: torch.Tensor,
    residual: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    *,
    out: torch.Tensor,
) -> torch.Tensor:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(sub_out.device).cuda_stream
    ext.launch_mhc_post_bf16(sub_out, residual, post_mix, comb_mix, out, stream_handle)
    return out


def compressor_cr2_fused(
    x_norm: torch.Tensor,
    *,
    wkv_gate_f32: torch.Tensor,
    wkv_gate_ozaki_bf16: torch.Tensor | None,
    use_ozaki: bool,
    kv_gate_f32_buf: torch.Tensor,
    ozaki_buf: torch.Tensor | None,
    comp_state: torch.Tensor,
    positions_i32: torch.Tensor,
    mla_write_pages: torch.Tensor,
    row_comp_slots: torch.Tensor,
    row_seq_ids: torch.Tensor,
    qsl_gpu: torch.Tensor,
    norm_weight: torch.Tensor,
    latent_out: torch.Tensor,
    group_pos_out: torch.Tensor,
    mla_in_page_slots_out: torch.Tensor,
    uniform_width: int,
    lat_pp: int,
    norm_eps: float = 1.0e-20,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows = x_norm.shape[0]
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(x_norm.device).cuda_stream
    if use_ozaki and wkv_gate_ozaki_bf16 is not None:
        oz_out = (
            ozaki_buf[:rows]
            if (ozaki_buf is not None and ozaki_buf.shape[0] >= rows)
            else torch.empty((rows, 2048), dtype=torch.float32, device=x_norm.device)
        )
        ext.launch_gemm_bf16_f32_nt(x_norm, wkv_gate_ozaki_bf16, oz_out)
        proj_buf = oz_out
        is_ozaki2 = 1
    else:
        kv_g = kv_gate_f32_buf[:rows]
        torch.matmul(x_norm.float(), wkv_gate_f32.t(), out=kv_g)
        proj_buf = kv_g
        is_ozaki2 = 0
    ext.launch_compressor_cr2_fused(
        proj_buf,
        is_ozaki2,
        comp_state,
        positions_i32,
        mla_write_pages,
        row_comp_slots,
        row_seq_ids,
        qsl_gpu,
        norm_weight,
        latent_out,
        group_pos_out,
        mla_in_page_slots_out,
        int(uniform_width),
        int(lat_pp),
        float(norm_eps),
        stream_handle,
    )
    return latent_out, group_pos_out, mla_in_page_slots_out


def dspark_verify_prep(
    out_top2_tokens: torch.Tensor,
    verify_token_ids: torch.Tensor,
    verify_positions: torch.Tensor,
    verify_swa_slots: torch.Tensor,
    seq_meta: torch.Tensor,
    *,
    out_acc_lens: torch.Tensor,
    ctx_swa_slots: torch.Tensor,
    draft_tokens: torch.Tensor,
    draft_positions: torch.Tensor,
    draft_last_ctx_pos: torch.Tensor,
    b: int,
    width: int,
    k: int,
    noise_token_id: int,
) -> None:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(out_top2_tokens.device).cuda_stream
    ext.launch_dspark_sail_verify_prep(
        out_top2_tokens,
        verify_token_ids,
        verify_positions,
        verify_swa_slots,
        seq_meta,
        out_acc_lens,
        ctx_swa_slots,
        draft_tokens,
        draft_positions,
        draft_last_ctx_pos,
        int(b),
        int(width),
        int(k),
        int(noise_token_id),
        stream_handle,
    )


def fused_mtp_ctx_kv_epilogue(
    kv_in: torch.Tensor,
    kv_norm_w: torch.Tensor,
    cos_sin: torch.Tensor,
    positions_i32: torch.Tensor,
    ctx_swa_slots: torch.Tensor,
    *,
    kv_arena: torch.Tensor,
    layer_swa_base: int,
    rope_dim: int = 64,
    eps: float = 1.0e-20,
) -> None:
    ext = get_sail_ops_extension()
    stream_handle = torch.cuda.current_stream(kv_in.device).cuda_stream
    ext.launch_fused_mtp_ctx_kv_epilogue_bf16(
        kv_in,
        kv_norm_w,
        cos_sin,
        positions_i32,
        ctx_swa_slots,
        kv_arena.view(-1, kv_arena.shape[-1]),
        int(rope_dim),
        int(layer_swa_base),
        float(eps),
        stream_handle,
    )


_DEQ_W_FALLBACK_CACHE: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
