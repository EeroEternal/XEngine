"""Fused Triton-Ascend 4-stream mHC Sinkhorn-Knopp kernel for Ascend NPU.

Replaces the 20-iteration Python Sinkhorn loop (~85 kernel launches per call,
13.8 ms / 80 calls inside NPUGraph on Ascend 950PR when custom AscendC ops are
unavailable) with a single fused kernel (0.34 ms / 80 calls, 40x faster,
bit-exact FP32 max_diff <= 1.2e-7).
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False



if _HAS_TRITON:
    from xengine_worker.kernels_ascend.triton_mhc.kernels_mhc_attn import (
        _mhc_sinkhorn_4x4_kernel,
        _mhc_pre_rmsnorm_4stream_kernel,
        _mhc_post_4stream_1d_kernel,
        _mhc_post_pre_rmsnorm_4stream_1d_kernel,
        _rope_inplace_64_kernel,
        _rope_inplace_64_allheads_kernel,
        _moe_unpermute_ep_kernel,
        _mla_sink_inv_rope_64_kernel,
        _dsv41_router_fused_topk_kernel,
        _dsv41_router_topk_pack_mxfp8_i32_kernel,
        _qkv_norm_rope_scatter_kernel,
        _kv_norm_rope_scatter_kernel,
        _indexer_relu_wsum_bf16_kernel,
        _attn_sink_softmax_bf16_kernel,
        _attn_sink_softmax_8h_bf16_kernel,
        _attn_sink_softmax_8h_2seg_bf16_kernel,
        _inv_rope_64_inplace_kernel,
    )
    from xengine_worker.kernels_ascend.triton_mhc.kernels_router_kv import (
        _pack_mxfp8_router_i32_kernel,
        _unpack_mxfp8_router_split_i32_kernel,
        _swa_mla_kv_gather_i32_kernel,
        _swa_mla_kv_gather_fp8_kernel,
        _gather_dequant_fp8_kv_kernel,
        _bf16_top2_pack_kernel,
        _bf16_add_top1_pack_kernel,
        _unpack_mxfp8_router_i32_kernel,
        _split_mxfp8_expanded_i32_kernel,
        _mhc_mean4_bf16_kernel,
        _mtp3_kv_norm_rope_scatter_kernel,
        _per_row_swa_mla_kv_gather_i32_kernel,
        _per_row_swa_mla_kv_gather_fp8_kernel,
    )

def is_triton_mhc_available() -> bool:
    return _HAS_TRITON


def triton_mhc_sinkhorn_4x4(
    proj: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    pre_out: torch.Tensor,
    post_out: torch.Tensor,
    comb_out: torch.Tensor,
    *,
    rstd_in: torch.Tensor | None = None,
    sinkhorn_iters: int = 20,
    hc_eps: float = 1.0e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Launch fused 4x4 Sinkhorn-Knopp kernel on NPU (NPUGraph-safe)."""
    rows = int(proj.shape[0])
    has_rstd = rstd_in is not None
    rstd_arg = rstd_in if rstd_in is not None else proj
    rstd_stride = int(rstd_in.stride(0)) if rstd_in is not None else 0
    _mhc_sinkhorn_4x4_kernel[(rows,)](
        proj,
        rstd_arg,
        hc_scale,
        hc_base,
        pre_out,
        post_out,
        comb_out,
        rows,
        int(proj.stride(0)),
        rstd_stride,
        has_rstd,
        float(hc_eps),
        int(sinkhorn_iters),
    )
    return pre_out, post_out, comb_out


def triton_mhc_pre_rmsnorm_4stream(
    h_stream: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    normed_out: torch.Tensor,
    *,
    norm_eps: float = 1.0e-20,
    rstd_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch fused 4-stream mHC pre-mix + RMSNorm (+ optional rstd) kernel on NPU."""
    rows = int(h_stream.shape[0])
    hidden = int(h_stream.shape[2])
    has_rstd = rstd_out is not None
    rstd_arg = rstd_out if rstd_out is not None else pre_mix
    rstd_stride = int(rstd_out.stride(0)) if rstd_out is not None else 0
    _mhc_pre_rmsnorm_4stream_kernel[(rows,)](
        h_stream,
        pre_mix,
        norm_weight,
        normed_out,
        rstd_arg,
        rows,
        rstd_stride,
        has_rstd,
        hidden,
        float(norm_eps),
    )
    return normed_out


def triton_mhc_post_4stream(
    sub_out: torch.Tensor,
    h_in: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """Launch fused 1D-grid 4-stream mHC residual update kernel on NPU."""
    rows = int(sub_out.shape[0])
    hidden = int(sub_out.shape[1])
    _mhc_post_4stream_1d_kernel[(rows,)](
        sub_out,
        h_in,
        post_mix,
        comb_mix,
        out,
        rows,
        hidden,
    )
    return out


def triton_mhc_post_pre_rmsnorm_4stream(
    sub_out: torch.Tensor,
    h_in: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    h_out: torch.Tensor,
    normed_out: torch.Tensor,
    *,
    norm_eps: float = 1.0e-20,
    rstd_out: torch.Tensor | None = None,
    sub2_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Launch fused 1D-grid 4-stream mHC post-residual (+ optional `sub2_out`) + pre-mix + RMSNorm."""
    rows = int(sub_out.shape[0])
    hidden = int(sub_out.shape[1])
    has_rstd = rstd_out is not None
    rstd_arg = rstd_out if rstd_out is not None else normed_out
    rstd_stride = int(rstd_out.stride(0)) if rstd_out is not None else 1
    has_sub2 = sub2_out is not None
    sub2_arg = sub2_out if sub2_out is not None else sub_out
    _mhc_post_pre_rmsnorm_4stream_1d_kernel[(rows,)](
        sub_out,
        sub2_arg,
        h_in,
        post_mix,
        comb_mix,
        pre_mix,
        norm_weight,
        h_out,
        normed_out,
        rstd_arg,
        rows,
        rstd_stride,
        has_rstd,
        has_sub2,
        hidden,
        float(norm_eps),
    )
    return h_out, normed_out


def triton_rope_inplace_64(
    x: torch.Tensor,
    cos_sin: torch.Tensor,
    positions_i32: torch.Tensor,
    *,
    inverse: bool = False,
) -> torch.Tensor:
    """Launch fused interleaved RoPE-64 inplace kernel on NPU (bit-exact)."""
    rows = int(x.shape[0])
    n_heads = int(x.shape[1])
    head_dim = int(x.shape[2])
    stride_r = int(x.stride(0))
    stride_h = int(x.stride(1))
    if (
        rows >= 1
        and n_heads in (8, 16, 32)
        and head_dim in (128, 256, 512)
        and stride_h == head_dim
        and stride_r == n_heads * head_dim
    ):
        n_progs = min(rows, 56)
        _rope_inplace_64_allheads_kernel[(n_progs,)](
            x,
            cos_sin,
            positions_i32,
            rows,
            56,
            n_heads,
            head_dim,
            stride_r,
            stride_h,
            bool(inverse),
        )
        return x
    _rope_inplace_64_kernel[(rows * n_heads,)](
        x,
        cos_sin,
        positions_i32,
        rows,
        n_heads,
        head_dim,
        stride_r,
        stride_h,
        bool(inverse),
    )
    return x


def triton_moe_unpermute_ep(
    y_sorted: torch.Tensor,
    expanded_row_idx: torch.Tensor,
    topk_w: torch.Tensor,
    out: torch.Tensor,
    *,
    hier_tp4_dp2: bool = False,
) -> torch.Tensor:
    """Fused 1-pass EP MoE unpermute + FP32 weighted sum directly into `out`.

    When `hier_tp4_dp2=True`, writes the `[2 * dp_rows, hidden]` output directly in
    `[TP=4, DP=2, E_q]` 1D quarter-slice layout (`E_q = (dp_rows * hidden) // 4`) so
    `tp_comm.reduce_scatter_bf16 -> dp_comm.reduce_scatter_bf16 -> tp_comm.all_gather_bf16`
    cuts cross-SYS bytes by 4x with zero extra permute kernels.
    """
    rows = int(out.shape[0])
    hidden = int(out.shape[1])
    top_k = int(topk_w.shape[1])
    if hier_tp4_dp2:
        if (rows % 2) != 0 or ((rows // 2) * hidden) % 4096 != 0:
            raise ValueError(
                f"hier_tp4_dp2 requires even rows and (dp_rows * hidden) % 4096 == 0, got rows={rows}, hidden={hidden}"
            )
        dp_rows = rows // 2
    else:
        dp_rows = max(rows, 1)
    if rows <= 0:
        return out
    n_progs = min(rows, 56)
    _moe_unpermute_ep_kernel[(n_progs,)](
        y_sorted,
        expanded_row_idx,
        topk_w,
        out,
        rows,
        dp_rows,
        56,
        top_k,
        hidden,
        bool(hier_tp4_dp2),
    )
    return out


def triton_swa_mla_kv_gather(
    kv_arena: torch.Tensor,
    swa_rel_i32: torch.Tensor,
    mla_slots_i32: torch.Tensor | None,
    out_buf: torch.Tensor,
    *,
    layer_swa_base: int,
    copy_mla: int = 1,
    kv_arena_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused 1-pass Triton SWA + cached-MLA paged KV gather into `out_buf` (`dim == 512`)."""
    if kv_arena.storage_offset() != 0 or out_buf.storage_offset() != 0:
        raise ValueError(
            "triton_swa_mla_kv_gather requires zero storage_offset on kv_arena and out_buf"
        )
    dim = int(kv_arena.shape[-1])
    is_fp8 = hasattr(torch, "float8_e4m3fn") and kv_arena.dtype == torch.float8_e4m3fn
    if (
        dim != 512
        or out_buf.dtype != torch.bfloat16
        or (not is_fp8 and kv_arena.dtype != torch.bfloat16)
    ):
        raise ValueError(
            f"triton_swa_mla_kv_gather requires BF16/FP8 kv_arena & BF16 out_buf with dim=512, "
            f"got kv={kv_arena.dtype}, out={out_buf.dtype}, dim={dim}"
        )
    if is_fp8 and kv_arena_scale is None:
        raise ValueError("triton_swa_mla_kv_gather requires kv_arena_scale when kv_arena is FP8")
    b = int(swa_rel_i32.shape[0])
    w_ext = int(swa_rel_i32.shape[1])
    c_mla = int(mla_slots_i32.shape[1]) if mla_slots_i32 is not None else 0
    k_tot = w_ext + c_mla
    eff_copy = bool(copy_mla != 0 and c_mla > 0 and mla_slots_i32 is not None)
    cols = k_tot if eff_copy else w_ext
    n_items = b * cols
    if n_items > 0:
        rpp = 1 if n_items <= 224 else (4 if n_items <= 1024 else (16 if n_items <= 8192 else 32))
        swa_c = swa_rel_i32 if swa_rel_i32.is_contiguous() else swa_rel_i32.contiguous()
        if eff_copy and mla_slots_i32 is not None:
            mla_arg = mla_slots_i32 if mla_slots_i32.is_contiguous() else mla_slots_i32.contiguous()
        else:
            mla_arg = swa_c
        if is_fp8:
            assert kv_arena_scale is not None
            _swa_mla_kv_gather_fp8_kernel[((n_items + rpp - 1) // rpp,)](
                kv_arena,
                kv_arena_scale,
                swa_c,
                mla_arg,
                out_buf,
                n_items,
                w_ext,
                k_tot,
                int(layer_swa_base),
                eff_copy,
                rpp,
            )
        else:
            _swa_mla_kv_gather_i32_kernel[((n_items + rpp - 1) // rpp,)](
                kv_arena.view(torch.int32),
                swa_c,
                mla_arg,
                out_buf.view(torch.int32),
                n_items,
                w_ext,
                k_tot,
                int(layer_swa_base),
                eff_copy,
                rpp,
            )
    return out_buf[: b * k_tot].view(b, k_tot, 1, dim)


def triton_gather_dequant_fp8_kv(
    kv_arena_fp8: torch.Tensor,
    kv_arena_scale: torch.Tensor,
    flat_idx: torch.Tensor,
    out_bf16: torch.Tensor,
) -> torch.Tensor:
    """1-pass 56-AIV persistent gather + per-slot dequant of FP8 `kv_arena` into BF16 `out_bf16`."""
    n_items = int(flat_idx.numel())
    if n_items <= 0:
        return out_bf16[:0]
    dim = int(kv_arena_fp8.shape[-1])
    if dim not in (128, 256, 512):
        raise ValueError(f"triton_gather_dequant_fp8_kv requires dim in (128, 256, 512), got {dim}")
    idx_c = flat_idx if flat_idx.is_contiguous() else flat_idx.contiguous()
    n_progs = min(n_items, 56)
    _gather_dequant_fp8_kv_kernel[(n_progs,)](
        kv_arena_fp8,
        kv_arena_scale,
        idx_c,
        out_bf16,
        n_items,
        56,
        dim,
    )
    return out_bf16[:n_items]


def triton_bf16_top2_pack(
    local_logits: torch.Tensor,
    out_pack: torch.Tensor,
    *,
    vocab_offset: int,
) -> torch.Tensor:
    """1-pass 56-AIV persistent Top-2 `(val_f32_bits, global_id)` pack over `[rows, v_cols]` BF16."""
    rows, v_cols = int(local_logits.shape[0]), int(local_logits.shape[1])
    if rows <= 0:
        return out_pack
    if v_cols <= 0 or v_cols > 65536:
        raise ValueError(f"triton_bf16_top2_pack requires 0 < v_cols <= 65536, got {v_cols}")
    n_progs = min(rows, 56)
    _bf16_top2_pack_kernel[(n_progs,)](
        local_logits,
        out_pack,
        rows,
        v_cols,
        int(vocab_offset),
        56,
        2048,
    )
    return out_pack


def triton_bf16_add_top1_pack(
    local_a: torch.Tensor,
    local_b: torch.Tensor,
    out_pack: torch.Tensor,
    *,
    b_row_stride: int,
    b_col_off: int,
    vocab_offset: int,
) -> torch.Tensor:
    """1-pass 56-AIV persistent `argmax(bf16(a + b_slice))` pack into `[rows, 2]` `int32`."""
    rows, v_cols = int(local_a.shape[0]), int(local_a.shape[1])
    if rows <= 0:
        return out_pack
    if v_cols <= 0 or v_cols > 65536:
        raise ValueError(f"triton_bf16_add_top1_pack requires 0 < v_cols <= 65536, got {v_cols}")
    n_progs = min(rows, 56)
    _bf16_add_top1_pack_kernel[(n_progs,)](
        local_a,
        local_b,
        out_pack,
        rows,
        v_cols,
        int(b_row_stride),
        int(b_col_off),
        int(vocab_offset),
        56,
        2048,
    )
    return out_pack


def triton_mla_sink_inv_rope_64(
    ao_seq: torch.Tensor,
    lse_seq: torch.Tensor,
    attn_sink: torch.Tensor,
    has_any: torch.Tensor,
    out: torch.Tensor,
    *,
    width: int,
    cos_sin: torch.Tensor | None = None,
    positions_i32: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused post-FIA attention sink scaling + optional inverse interleaved RoPE-64."""
    rows = int(out.shape[0])
    hq = int(out.shape[1])
    dim = int(out.shape[2])
    has_rope = cos_sin is not None and positions_i32 is not None
    cs_arg = cos_sin if cos_sin is not None else attn_sink
    pos_arg = positions_i32 if positions_i32 is not None else has_any
    _mla_sink_inv_rope_64_kernel[(rows * hq,)](
        ao_seq,
        lse_seq,
        attn_sink,
        has_any,
        cs_arg,
        pos_arg,
        out,
        rows,
        int(width),
        hq,
        dim,
        has_rope,
    )
    return out


def triton_dsv41_router_topk(
    logits_bf16: torch.Tensor,
    gate_bias_f32: torch.Tensor,
    *,
    top_k: int,
    route_scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """1-pass fused Triton-Ascend DeepSeek-V4.1 router (`sqrt(softplus) + bias`, in-UB `topk`, renorm)."""
    rows = int(logits_bf16.shape[0])
    num_e = int(logits_bf16.shape[1])
    if rows <= 0:
        return (
            torch.empty((0, top_k), dtype=torch.float32, device=logits_bf16.device),
            torch.empty((0, top_k), dtype=torch.int32, device=logits_bf16.device),
        )
    if top_k <= 0 or top_k > 16 or top_k > num_e:
        raise ValueError(
            f"triton_dsv41_router_topk requires 0 < top_k <= min(16, num_e), got top_k={top_k}, num_e={num_e}"
        )
    block_e = 1
    while block_e < num_e:
        block_e <<= 1
    rows_per_prog = 4 if rows >= 128 else 1
    grid = ((rows + rows_per_prog - 1) // rows_per_prog,)
    topk_w = torch.empty((rows, top_k), dtype=torch.float32, device=logits_bf16.device)
    topk_i32 = torch.empty((rows, top_k), dtype=torch.int32, device=logits_bf16.device)
    _dsv41_router_fused_topk_kernel[grid](
        logits_bf16,
        gate_bias_f32,
        topk_w,
        topk_i32,
        rows,
        num_e,
        block_e,
        int(top_k),
        rows_per_prog,
        float(route_scale),
    )
    return topk_w, topk_i32


def triton_qkv_norm_rope_scatter(
    qkv_in: torch.Tensor,
    q_norm_weight: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    positions_i32: torch.Tensor,
    swa_write_base: torch.Tensor,
    qr_out: torch.Tensor,
    kv_arena: torch.Tensor,
    *,
    layer_swa_base: int,
    norm_eps: float = 1.0e-20,
    kv_arena_scale: torch.Tensor | None = None,
) -> None:
    """Fused Q-RMSNorm (`q_dim % 256 == 0`) + KV-RMSNorm + RoPE-64 + KV-arena scatter on NPU."""
    rows = int(qkv_in.shape[0])
    if rows <= 0:
        return
    q_dim = int(qr_out.shape[1])
    kv_dim = int(kv_norm_weight.shape[0])
    if q_dim <= 0 or (q_dim % 256) != 0 or kv_dim not in (128, 256, 512):
        raise ValueError(
            f"triton_qkv_norm_rope_scatter requires q_dim % 256 == 0 and kv_dim in (128, 256, 512), "
            f"got q_dim={q_dim}, kv_dim={kv_dim}"
        )
    is_fp8_kv = hasattr(torch, "float8_e4m3fn") and kv_arena.dtype == torch.float8_e4m3fn
    if is_fp8_kv and kv_arena_scale is None:
        raise ValueError(
            "triton_qkv_norm_rope_scatter requires kv_arena_scale when kv_arena is FP8"
        )
    scale_arg = kv_arena_scale if kv_arena_scale is not None else cos_sin
    n_progs = min(rows, 56)
    _qkv_norm_rope_scatter_kernel[(n_progs,)](
        qkv_in,
        q_norm_weight,
        kv_norm_weight,
        cos_sin,
        positions_i32,
        swa_write_base,
        qr_out,
        kv_arena,
        scale_arg,
        rows,
        int(layer_swa_base),
        56,
        q_dim,
        kv_dim,
        is_fp8_kv,
        float(norm_eps),
    )


def triton_kv_norm_rope_scatter(
    kv_in: torch.Tensor,
    kv_norm_weight: torch.Tensor,
    cos_sin: torch.Tensor,
    positions_i32: torch.Tensor,
    write_slots: torch.Tensor,
    arena: torch.Tensor,
    *,
    arena_base: int = 0,
    norm_eps: float = 1.0e-20,
    norm_out: torch.Tensor | None = None,
    arena_scale: torch.Tensor | None = None,
) -> None:
    """Fused KV-RMSNorm (`kv_dim in (128, 256, 512)`) + optional `norm_out` + RoPE-64 + arena scatter."""
    rows = int(kv_in.shape[0])
    if rows <= 0:
        return
    kv_dim = int(kv_norm_weight.shape[0])
    if kv_dim not in (128, 256, 512):
        raise ValueError(
            f"triton_kv_norm_rope_scatter requires kv_dim in (128, 256, 512), got {kv_dim}"
        )
    is_fp8_kv = hasattr(torch, "float8_e4m3fn") and arena.dtype == torch.float8_e4m3fn
    if is_fp8_kv and arena_scale is None:
        raise ValueError("triton_kv_norm_rope_scatter requires arena_scale when arena is FP8")
    has_norm_out = norm_out is not None
    norm_arg = norm_out if norm_out is not None else kv_in
    scale_arg = arena_scale if arena_scale is not None else cos_sin
    n_progs = min(rows, 56)
    _kv_norm_rope_scatter_kernel[(n_progs,)](
        kv_in,
        kv_norm_weight,
        cos_sin,
        positions_i32,
        write_slots,
        arena,
        scale_arg,
        norm_arg,
        rows,
        int(arena_base),
        56,
        kv_dim,
        has_norm_out,
        is_fp8_kv,
        float(norm_eps),
    )


def triton_indexer_relu_wsum_bf16(
    raw_sc: torch.Tensor,
    w_idx: torch.Tensor,
    out: torch.Tensor,
    *,
    weight_scale: float,
    out_row_off: int = 0,
) -> torch.Tensor:
    """Fused 1-pass Triton-Ascend `sum_h(relu(raw_sc[r,h,c]) * w_idx[r,h] * scale)`."""
    rows, n_heads, n_c = int(raw_sc.shape[0]), int(raw_sc.shape[1]), int(raw_sc.shape[2])
    block_c = 256
    n_c_blocks = (n_c + block_c - 1) // block_c
    _indexer_relu_wsum_bf16_kernel[(rows * n_c_blocks,)](
        raw_sc,
        w_idx,
        out,
        rows,
        n_c,
        n_c_blocks,
        int(out_row_off),
        n_heads,
        block_c,
        float(weight_scale),
    )
    return out


def triton_attn_sink_softmax_bf16(
    scores_bf16: torch.Tensor,
    valid_3d: torch.Tensor,
    attn_sink: torch.Tensor,
    *,
    sm_scale: float,
) -> torch.Tensor:
    """In-place fused Triton-Ascend attention softmax with learnable `attn_sink`."""
    num_seqs, wh, k_seq = (
        int(scores_bf16.shape[0]),
        int(scores_bf16.shape[1]),
        int(scores_bf16.shape[2]),
    )
    n_heads = int(attn_sink.shape[0])
    n_rows = num_seqs * wh
    k_pad = 1 << (max(k_seq, 1) - 1).bit_length()
    valid_i8 = (
        valid_3d
        if (valid_3d.dtype == torch.int8 and valid_3d.is_contiguous())
        else valid_3d.contiguous().view(torch.int8)
    )
    sink_c = attn_sink.contiguous()
    if n_rows >= 8 and n_heads > 0 and (n_heads % 8) == 0 and k_pad <= 1024:
        tiles_per_bw = n_heads // 8
        n_tiles = n_rows // 8
        n_progs = min(n_tiles, 56)
        if 512 < k_seq <= 768:
            _attn_sink_softmax_8h_2seg_bf16_kernel[(n_progs,)](
                scores_bf16,
                valid_i8,
                sink_c,
                scores_bf16,
                n_tiles,
                56,
                tiles_per_bw,
                k_seq,
                512,
                256,
                float(sm_scale),
            )
            return scores_bf16
        _attn_sink_softmax_8h_bf16_kernel[(n_progs,)](
            scores_bf16,
            valid_i8,
            sink_c,
            scores_bf16,
            n_tiles,
            56,
            tiles_per_bw,
            k_seq,
            k_pad,
            float(sm_scale),
        )
        return scores_bf16
    _attn_sink_softmax_bf16_kernel[(n_rows,)](
        scores_bf16,
        valid_i8,
        sink_c,
        scores_bf16,
        n_rows,
        n_heads,
        k_seq,
        k_pad,
        float(sm_scale),
    )
    return scores_bf16


def triton_inv_rope_64_inplace(
    out: torch.Tensor,
    cos_sin: torch.Tensor,
    positions_i32: torch.Tensor,
) -> torch.Tensor:
    """In-place fused Triton-Ascend inverse RoPE-64 on the trailing 64 dims of `out`."""
    rows, n_heads, dim = int(out.shape[0]), int(out.shape[1]), int(out.shape[2])
    if rows >= 1 and n_heads in (8, 16, 32) and dim in (128, 256, 512) and out.is_contiguous():
        n_progs = min(rows, 56)
        _rope_inplace_64_allheads_kernel[(n_progs,)](
            out,
            cos_sin,
            positions_i32,
            rows,
            56,
            n_heads,
            dim,
            n_heads * dim,
            dim,
            True,
        )
        return out
    n_rh = rows * n_heads
    _inv_rope_64_inplace_kernel[(n_rh,)](
        out,
        cos_sin,
        positions_i32,
        n_rh,
        n_heads,
        dim,
    )
    return out


def triton_pack_mxfp8_router(
    x_fp8: torch.Tensor,
    x_sf: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
    packed_out: torch.Tensor,
) -> torch.Tensor:
    """1-pass 32B-aligned pack of `(x_fp8, x_sf, topk_ids, topk_w)` into `packed_out` (`int8`)."""
    rows = int(x_fp8.shape[0])
    hidden = int(x_fp8.shape[1])
    if hidden <= 0 or (hidden % 1024) != 0:
        raise ValueError(
            f"triton_pack_mxfp8_router requires hidden % 1024 == 0 for 32B x_sf row alignment, got {hidden}"
        )
    top_k = int(topk_ids.shape[1])
    h_words = hidden // 4
    sf_words = hidden // 128
    sf_pad = 1 << max(sf_words - 1, 0).bit_length()
    k_aligned = ((top_k + 7) // 8) * 8
    k_pad = 1 << max(k_aligned - 1, 0).bit_length()
    packed_words = h_words + sf_words + 2 * k_aligned
    _pack_mxfp8_router_i32_kernel[(rows,)](
        x_fp8.contiguous().view(torch.int8).reshape(rows, hidden).view(torch.int32),
        x_sf.contiguous().view(torch.int8).reshape(rows, hidden // 32).view(torch.int32),
        topk_ids.contiguous(),
        topk_w.contiguous().view(torch.int32),
        packed_out.view(torch.int32),
        rows,
        h_words,
        sf_words,
        sf_pad,
        top_k,
        k_pad,
        k_aligned,
        packed_words,
    )
    return packed_out


def triton_dsv41_router_topk_pack_mxfp8(
    logits_bf16: torch.Tensor,
    gate_bias_f32: torch.Tensor,
    x_fp8: torch.Tensor,
    x_sf: torch.Tensor,
    packed_out: torch.Tensor,
    *,
    top_k: int,
    route_scale: float,
    valid_rows: int | None = None,
    gate_bias_vl_f32: torch.Tensor | None = None,
    is_image_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """1-pass fused Triton-Ascend DeepSeek-V4.1 router Top-K + 32B-aligned MXFP8 row pack."""
    rows = int(logits_bf16.shape[0])
    if rows <= 0:
        return packed_out
    num_e = int(logits_bf16.shape[1])
    hidden = int(x_fp8.shape[1])
    if hidden <= 0 or (hidden % 1024) != 0:
        raise ValueError(
            f"triton_dsv41_router_topk_pack_mxfp8 requires hidden % 1024 == 0, got {hidden}"
        )
    if top_k <= 0 or top_k > 16 or top_k > num_e:
        raise ValueError(
            "triton_dsv41_router_topk_pack_mxfp8 requires 0 < top_k <= min(16, num_e), "
            f"got top_k={top_k}, num_e={num_e}"
        )
    block_e = 1
    while block_e < num_e:
        block_e <<= 1
    eff_valid = rows if valid_rows is None else max(0, min(int(valid_rows), rows))
    h_words = hidden // 4
    sf_words = hidden // 128
    sf_pad = 1 << max(sf_words - 1, 0).bit_length()
    k_aligned = ((int(top_k) + 7) // 8) * 8
    packed_words = h_words + sf_words + 2 * k_aligned
    has_vl = gate_bias_vl_f32 is not None and is_image_mask is not None
    bias_vl_arg = (
        gate_bias_vl_f32.contiguous() if has_vl and gate_bias_vl_f32 is not None else gate_bias_f32
    )
    img_mask_arg = (
        is_image_mask.to(torch.int8).contiguous()
        if has_vl and is_image_mask is not None
        else packed_out.view(-1)
    )
    n_progs = min(rows, 56)
    _dsv41_router_topk_pack_mxfp8_i32_kernel[(n_progs,)](
        logits_bf16.contiguous(),
        gate_bias_f32.contiguous(),
        bias_vl_arg,
        img_mask_arg,
        x_fp8.contiguous().view(torch.int8).reshape(rows, hidden).view(torch.int32),
        x_sf.contiguous().view(torch.int8).reshape(rows, hidden // 32).view(torch.int32),
        packed_out.view(torch.int32),
        rows,
        eff_valid,
        56,
        num_e,
        block_e,
        int(top_k),
        h_words,
        sf_words,
        sf_pad,
        k_aligned,
        packed_words,
        float(route_scale),
        has_vl,
    )
    return packed_out


def triton_unpack_mxfp8_router(
    packed_all: torch.Tensor,
    mxfp8_packed_out: torch.Tensor,
    topk_ids_out: torch.Tensor,
    topk_w_out: torch.Tensor,
    *,
    hidden: int,
    x_sf_out: torch.Tensor | None = None,
    packed_peer: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """1-pass 32B-aligned unpack of `packed_all` (+ optional `packed_peer`) into `(x_fp8, topk_ids, topk_w)`."""
    dp_rows = int(packed_all.shape[0])
    has_peer = packed_peer is not None
    tot_rows = dp_rows + int(packed_peer.shape[0]) if packed_peer is not None else dp_rows
    if int(hidden) <= 0 or (int(hidden) % 1024) != 0:
        raise ValueError(
            f"triton_unpack_mxfp8_router requires hidden % 1024 == 0 for 32B mx_packed row alignment, got {hidden}"
        )
    top_k = int(topk_ids_out.shape[1])
    h_words = int(hidden) // 4
    sf_words = int(hidden) // 128
    mx_words = h_words + sf_words
    k_aligned = ((top_k + 7) // 8) * 8
    packed_words = mx_words + 2 * k_aligned
    if x_sf_out is not None:
        if tot_rows <= 0:
            return mxfp8_packed_out, topk_ids_out, topk_w_out
        sf_pad = 1 << max(sf_words - 1, 0).bit_length()
        peer_arg = packed_peer if packed_peer is not None else packed_all
        n_progs = min(tot_rows, 56)
        _unpack_mxfp8_router_split_i32_kernel[(n_progs,)](
            packed_all.view(torch.int32),
            peer_arg.view(torch.int32),
            mxfp8_packed_out.view(torch.int8).reshape(tot_rows, int(hidden)).view(torch.int32),
            x_sf_out.view(torch.int8).reshape(tot_rows, int(hidden) // 32).view(torch.int32),
            topk_ids_out,
            topk_w_out.view(torch.int32),
            tot_rows,
            dp_rows,
            56,
            h_words,
            sf_words,
            sf_pad,
            top_k,
            k_aligned,
            packed_words,
            has_peer,
        )
        return mxfp8_packed_out, topk_ids_out, topk_w_out
    k_pad = 1 << max(k_aligned - 1, 0).bit_length()
    peer_arg = packed_peer if packed_peer is not None else packed_all
    _unpack_mxfp8_router_i32_kernel[(tot_rows,)](
        packed_all.view(torch.int32),
        peer_arg.view(torch.int32),
        mxfp8_packed_out.view(torch.int32),
        topk_ids_out,
        topk_w_out.view(torch.int32),
        tot_rows,
        dp_rows,
        mx_words,
        top_k,
        k_pad,
        k_aligned,
        packed_words,
        has_peer,
    )
    return mxfp8_packed_out, topk_ids_out, topk_w_out


def triton_split_mxfp8_expanded(
    expanded_packed: torch.Tensor,
    *,
    hidden: int,
    x_fp8_out: torch.Tensor | None = None,
    x_sf_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """1-pass split of `expanded_packed` `[m_ex, hidden + hidden//32]` into `(x_fp8, x_sf)`."""
    m_ex = int(expanded_packed.shape[0])
    if int(hidden) <= 0 or (int(hidden) % 1024) != 0:
        raise ValueError(
            f"triton_split_mxfp8_expanded requires hidden % 1024 == 0 for 32B x_sf row alignment, got {hidden}"
        )
    h_words = int(hidden) // 4
    sf_words = int(hidden) // 128
    sf_pad = 1 << max(sf_words - 1, 0).bit_length()
    mx_words = h_words + sf_words
    if x_fp8_out is None:
        x_fp8_i8 = torch.empty((m_ex, hidden), dtype=torch.int8, device=expanded_packed.device)
    else:
        x_fp8_i8 = x_fp8_out.view(torch.int8)
    if x_sf_out is None:
        x_sf_i8 = torch.empty((m_ex, hidden // 32), dtype=torch.int8, device=expanded_packed.device)
    else:
        x_sf_i8 = x_sf_out.view(torch.int8).reshape(m_ex, hidden // 32)
    _split_mxfp8_expanded_i32_kernel[(m_ex,)](
        expanded_packed.view(torch.int32),
        x_fp8_i8.view(torch.int32),
        x_sf_i8.view(torch.int32),
        m_ex,
        h_words,
        sf_words,
        sf_pad,
        mx_words,
    )
    return (
        x_fp8_i8.view(torch.float8_e4m3fn),
        x_sf_i8.view(m_ex, hidden // 64, 2).view(torch.float8_e8m0fnu),
    )


def triton_mhc_mean4_bf16(
    h_stream: torch.Tensor,
    out_buf: torch.Tensor,
    *,
    col_offset: int = 0,
) -> torch.Tensor:
    """1-pass 56-AIV persistent 4-stream FP32 mean -> BF16 into `out_buf[:rows, col_offset:col_offset+hidden]`."""
    rows = int(h_stream.shape[0])
    if rows <= 0:
        return out_buf
    hc = int(h_stream.shape[1])
    hidden = int(h_stream.shape[2])
    if hc != 4 or hidden <= 0 or (hidden % 1024) != 0:
        raise ValueError(
            f"triton_mhc_mean4_bf16 requires shape [rows, 4, hidden] with hidden % 1024 == 0, "
            f"got hc={hc}, hidden={hidden}"
        )
    if not h_stream.is_contiguous() or out_buf.stride(-1) != 1:
        raise ValueError(
            "triton_mhc_mean4_bf16 requires contiguous h_stream and unit-last-stride out_buf"
        )
    n_progs = min(rows, 56)
    _mhc_mean4_bf16_kernel[(n_progs,)](
        h_stream,
        out_buf,
        rows,
        int(out_buf.stride(0)),
        int(col_offset),
        56,
        hidden,
    )
    return out_buf


def triton_mtp3_kv_norm_rope_scatter(
    kv3_in: torch.Tensor,
    kvw0: torch.Tensor,
    kvw1: torch.Tensor,
    kvw2: torch.Tensor,
    cos_sin: torch.Tensor,
    positions_i32: torch.Tensor,
    write_slots: torch.Tensor,
    arena: torch.Tensor,
    *,
    base0: int,
    base1: int,
    base2: int,
    norm_eps: float = 1.0e-20,
    arena_scale: torch.Tensor | None = None,
) -> None:
    """Fused 3-stage MTP KV-RMSNorm + RoPE-64 + arena scatter from `[rows, 3 * kv_dim]` `kv3_in`."""
    rows = int(kv3_in.shape[0])
    if rows <= 0:
        return
    kv_dim = int(kvw0.shape[0])
    if (
        kv_dim not in (128, 256, 512)
        or int(kv3_in.shape[1]) != 3 * kv_dim
        or not kv3_in.is_contiguous()
    ):
        raise ValueError(
            f"triton_mtp3_kv_norm_rope_scatter requires contiguous [rows, 3*kv_dim] with kv_dim in "
            f"(128, 256, 512), got shape={tuple(kv3_in.shape)}, kv_dim={kv_dim}"
        )
    is_fp8_kv = hasattr(torch, "float8_e4m3fn") and arena.dtype == torch.float8_e4m3fn
    if is_fp8_kv and arena_scale is None:
        raise ValueError("triton_mtp3_kv_norm_rope_scatter requires arena_scale when arena is FP8")
    scale_arg = arena_scale if arena_scale is not None else cos_sin
    n_progs = min(rows, 56)
    _mtp3_kv_norm_rope_scatter_kernel[(n_progs,)](
        kv3_in,
        kvw0,
        kvw1,
        kvw2,
        cos_sin,
        positions_i32,
        write_slots,
        arena,
        scale_arg,
        rows,
        int(base0),
        int(base1),
        int(base2),
        56,
        kv_dim,
        is_fp8_kv,
        float(norm_eps),
    )


def triton_per_row_swa_mla_kv_gather(
    kv_arena: torch.Tensor,
    base_swa_topk: torch.Tensor,
    mla_topk_full: torch.Tensor | None,
    out_buf: torch.Tensor,
    valid_i8_buf: torch.Tensor,
    *,
    rows: int,
    k_tot: int,
    layer_swa_base: int,
    mla_col_off: int = 128,
    copy_mla: int = 1,
    write_valid: int = 1,
    kv_arena_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused per-row SWA (`128` cols) + cached-MLA (`k_tot - 128` cols) paged KV gather (`dim == 512`).

    Writes 32B-aligned `valid_i8` (`[rows, 1, k_tot]`) when `write_valid != 0` and skips re-gathering
    the `(k_tot - 128)` compressed MLA columns across the 30 non-`index_source` layers when `copy_mla == 0`.
    """
    if (
        kv_arena.storage_offset() != 0
        or out_buf.storage_offset() != 0
        or valid_i8_buf.storage_offset() != 0
    ):
        raise ValueError(
            "triton_per_row_swa_mla_kv_gather requires zero storage_offset on kv_arena, out_buf, valid_i8_buf"
        )
    dim = int(kv_arena.shape[-1])
    is_fp8 = hasattr(torch, "float8_e4m3fn") and kv_arena.dtype == torch.float8_e4m3fn
    if (
        dim != 512
        or out_buf.dtype != torch.bfloat16
        or valid_i8_buf.dtype != torch.int8
        or (not is_fp8 and kv_arena.dtype != torch.bfloat16)
    ):
        raise ValueError(
            f"triton_per_row_swa_mla_kv_gather requires BF16/FP8 kv_arena, BF16 out_buf, int8 valid_i8_buf, "
            f"dim=512; got kv={kv_arena.dtype}, out={out_buf.dtype}, valid={valid_i8_buf.dtype}, dim={dim}"
        )
    if is_fp8 and kv_arena_scale is None:
        raise ValueError(
            "triton_per_row_swa_mla_kv_gather requires kv_arena_scale when kv_arena is FP8"
        )
    r_cnt = int(rows)
    k_all = int(k_tot)
    if k_all < 128 or (k_all % 32) != 0 or int(base_swa_topk.shape[1]) != 128:
        raise ValueError(
            f"triton_per_row_swa_mla_kv_gather requires k_tot >= 128, k_tot % 32 == 0, swa_cols == 128; "
            f"got k_tot={k_all}, swa_shape={tuple(base_swa_topk.shape)}"
        )
    c_mla = k_all - 128
    eff_copy = bool(copy_mla != 0 and c_mla > 0 and mla_topk_full is not None)
    if copy_mla != 0 and c_mla > 0 and mla_topk_full is None:
        raise ValueError(
            "triton_per_row_swa_mla_kv_gather requires mla_topk_full when copy_mla != 0 and k_tot > 128"
        )
    eff_write_valid = bool(write_valid != 0)
    cols = k_all if eff_copy else 128
    n_items = r_cnt * cols
    if n_items > 0:
        rpp = 1 if n_items <= 224 else (4 if n_items <= 1024 else (16 if n_items <= 8192 else 32))
        swa_c = base_swa_topk[:r_cnt]
        if not swa_c.is_contiguous():
            swa_c = swa_c.contiguous()
        if eff_copy and mla_topk_full is not None:
            if (
                mla_topk_full.stride(-1) != 1
                or int(mla_topk_full.shape[1]) < int(mla_col_off) + c_mla
            ):
                raise ValueError(
                    "mla_topk_full must have unit last stride and >= mla_col_off + c_mla cols"
                )
            mla_arg = mla_topk_full
            mla_stride = int(mla_topk_full.stride(0))
        else:
            mla_arg = swa_c
            mla_stride = 128
        if is_fp8:
            assert kv_arena_scale is not None
            _per_row_swa_mla_kv_gather_fp8_kernel[((n_items + rpp - 1) // rpp,)](
                kv_arena,
                kv_arena_scale,
                swa_c,
                mla_arg,
                out_buf,
                valid_i8_buf,
                n_items,
                k_all,
                mla_stride,
                int(mla_col_off),
                int(layer_swa_base),
                eff_copy,
                eff_write_valid,
                rpp,
            )
        else:
            _per_row_swa_mla_kv_gather_i32_kernel[((n_items + rpp - 1) // rpp,)](
                kv_arena.view(torch.int32),
                swa_c,
                mla_arg,
                out_buf.view(torch.int32),
                valid_i8_buf,
                n_items,
                k_all,
                mla_stride,
                int(mla_col_off),
                int(layer_swa_base),
                eff_copy,
                eff_write_valid,
                rpp,
            )
    return (
        out_buf[: r_cnt * k_all].view(r_cnt, k_all, dim),
        valid_i8_buf[: r_cnt * k_all].view(r_cnt, 1, k_all),
    )
