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


from xengine_worker.kernels_ascend.dsv41_ascend_ops.ext_and_gemm import (
    _get_mhc_gemv_ws,
    _get_mhc_post_ws,
    dense_dynamic_quant_i8,
    get_ascend_op_dispatch,
    get_ascend_ops_extension,
)

def rmsnorm_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1.0e-20,
    out: torch.Tensor | None = None,
    no_aclnn: bool | None = None,
) -> torch.Tensor:
    """Exact RMSNorm in BF16 (per-op auto fallback to Ascend C when `npu_rms_norm` absent or `no_aclnn`)."""
    dispatch = get_ascend_op_dispatch()
    use_standalone = (dispatch.rmsnorm == "ascendc") if no_aclnn is None else bool(no_aclnn)
    if x.device.type == "npu":
        if use_standalone and x.dtype == torch.bfloat16 and weight.dtype == torch.bfloat16:
            ext = get_ascend_ops_extension()
            if ext is not None and ext.has_rmsnorm_bf16():
                x_c = x if x.is_contiguous() else x.contiguous()
                w_c = weight if weight.is_contiguous() else weight.contiguous()
                dst = (
                    out
                    if (out is not None and out.is_contiguous() and out.dtype == torch.bfloat16)
                    else torch.empty_like(x_c)
                )
                ext.rmsnorm_bf16(x_c, w_c, dst, eps=eps)
                if out is not None and dst is not out:
                    out.copy_(dst)
                    return out
                return dst
        if dispatch.rmsnorm == "aclnn" or (no_aclnn is False and dispatch.has_torch_npu):
            with suppress(Exception):
                import torch_npu

                y, _ = torch_npu.npu_rms_norm(x, weight, epsilon=eps)
                if out is not None:
                    out.copy_(y)
                    return out
                return y
    xf = x.float()
    rrms = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
    y = (xf * rrms).to(x.dtype) * weight
    if out is not None:
        out.copy_(y)
        return out
    return y


def gather_bt_2d(
    bt: torch.Tensor, row_idx: torch.Tensor | int, col_idx: torch.Tensor
) -> torch.Tensor:
    """AI-Core 2D block-table lookup avoiding CANN AICPU `aclnnIndex` (~150 us/call)."""
    c_i64 = col_idx if col_idx.dtype == torch.int64 else col_idx.to(torch.int64)
    if isinstance(row_idx, int):
        return bt[row_idx].index_select(0, c_i64)
    r_i64 = row_idx if row_idx.dtype == torch.int64 else row_idx.to(torch.int64)
    if r_i64.dim() == 2 and r_i64.shape[1] == 1:
        r1d = r_i64.squeeze(1)
        r_sel = bt.index_select(0, r1d)
        if c_i64.dim() == 2 and c_i64.shape[0] == 1:
            return r_sel.index_select(1, c_i64.squeeze(0))
        if c_i64.dim() == 2 and c_i64.shape[0] == r1d.shape[0]:
            return r_sel.gather(1, c_i64)
    rb, cb = torch.broadcast_tensors(r_i64, c_i64)
    flat = (rb * bt.shape[1] + cb).reshape(-1)
    return bt.reshape(-1).index_select(0, flat).view(rb.shape)


def apply_rope_inplace(
    x: torch.Tensor,
    cos_sin: torch.Tensor,
    positions_i32: torch.Tensor,
    *,
    rope_dim: int = 64,
    inverse: bool = False,
    use_ascendc: bool = True,
    cos_interleave: torch.Tensor | None = None,
    sin_interleave: torch.Tensor | None = None,
    cos_step: torch.Tensor | None = None,
    sin_step: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply interleaved YaRN RoPE (`cos_sin: [max_len, rope_dim]` FP32) to `x[..., :rope_dim]`.

    Uses single-kernel Ascend C `dsv41_rope_inplace` up to `rows < 1024` (avoids
    `npu_rotary_mul` Slice+RoPE+ViewCopy overhead) and `npu_rotary_mul` for larger prefills.
    """
    if (
        get_ascend_op_dispatch().rope_large == "aclnn"
        and x.shape[0] >= 1024
        and rope_dim == 64
        and x.device.type == "npu"
        and x.dim() == 3
        and (
            (cos_step is not None and sin_step is not None)
            or (cos_interleave is not None and sin_interleave is not None)
        )
    ):
        import torch_npu

        if cos_step is not None and sin_step is not None:
            c = cos_step
            s = sin_step
        else:
            assert cos_interleave is not None and sin_interleave is not None
            pos_i64 = positions_i32.to(torch.int64)
            rows = int(x.shape[0])
            c = cos_interleave.index_select(0, pos_i64).view(1, rows, 1, 64)
            s = sin_interleave.index_select(0, pos_i64).view(1, rows, 1, 64)
        if inverse:
            s = -s
        rot = torch_npu.npu_rotary_mul(
            x[..., -64:].unsqueeze(0), c, s, rotary_mode="interleave"
        ).squeeze(0)
        x[..., -64:].copy_(rot)
        return x
    if (
        use_ascendc
        and rope_dim == 64
        and x.device.type == "npu"
        and x.is_contiguous()
        and x.dim() == 3
        and x.shape[2] >= 64
        and x.shape[2] % 16 == 0
    ):
        ext = get_ascend_ops_extension()
        if ext is not None:
            return ext.rope_inplace(x, cos_sin, positions_i32, inverse=inverse)
    if (
        rope_dim == 64
        and x.device.type == "npu"
        and x.dtype == torch.bfloat16
        and x.dim() == 3
        and x.shape[2] >= 64
        and x.stride(2) == 1
        and cos_sin.is_contiguous()
        and positions_i32.is_contiguous()
    ):
        from xengine_worker.kernels_ascend.triton_mhc import (
            is_triton_mhc_available,
            triton_rope_inplace_64,
        )

        if is_triton_mhc_available():
            return triton_rope_inplace_64(x, cos_sin, positions_i32, inverse=inverse)
    pos_i64 = positions_i32.to(torch.int64)
    cs = cos_sin.index_select(0, pos_i64)  # [rows, rope_dim] FP32
    cos = cs[:, 0::2].unsqueeze(1)  # [rows, 1, rope_dim // 2]
    sin = cs[:, 1::2].unsqueeze(1)
    if inverse:
        sin = -sin

    x_rot = x[..., -rope_dim:].float()
    x_even = x_rot[..., 0::2]
    x_odd = x_rot[..., 1::2]
    y_even = x_even * cos - x_odd * sin
    y_odd = x_even * sin + x_odd * cos
    x_out = torch.stack((y_even, y_odd), dim=-1).flatten(-2).to(x.dtype)
    x[..., -rope_dim:].copy_(x_out)
    return x


# ---------------------------------------------------------------------------
# Hyper-Connections (mHC, hc_mult=4, 20-iter Sinkhorn-Knopp)
# ---------------------------------------------------------------------------


def mhc_mixes_sinkhorn(
    x: torch.Tensor,
    hc_fn_f32: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    *,
    pre_out: torch.Tensor,
    post_out: torch.Tensor,
    comb_out: torch.Tensor,
    norm_eps: float = 1.0e-20,
    hc_eps: float = 1.0e-6,
    sinkhorn_iters: int = 20,
    rstd_in: torch.Tensor | None = None,
    proj_out: torch.Tensor | None = None,
    hc_fn_kn_nd: torch.Tensor | None = None,
    aiv_max_rows: int = 12,
    allow_split: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact 4-stream mHC `(pre, post, comb)` mixes in FP32 on AI Core."""
    rows = x.shape[0]
    if x.device.type == "npu" and hc_fn_f32.dtype == x.dtype and x.dtype == torch.bfloat16:
        flat_bf16 = x.reshape(rows, -1)
        dim = int(flat_bf16.shape[1])
        # Measured inside NPUGraph on 910C:
        # - rows <= aiv_max_rows (12 on 40-AIV 910C): pure-AIV lock-free 2-stage Split-N
        #   mhc_gemv_sinkhorn (<=20 AIVs for M<=10, 24 AIVs at M=12; zero Cube contention
        #   and zero cross-block spin-wait, safe to overlap with MIX-24 Cube GEMMs).
        # - rows > aiv_max_rows: contiguous [K, 32] ND Cube mm + mhc_sinkhorn_bf16_rstd.
        if (
            rows > aiv_max_rows
            and rstd_in is not None
            and hc_fn_kn_nd is not None
            and int(hc_fn_kn_nd.shape[0]) == dim
            and int(hc_fn_kn_nd.shape[1]) == 32
        ):
            ext = get_ascend_ops_extension()
            if ext is not None:
                if (
                    proj_out is not None
                    and proj_out.dtype == flat_bf16.dtype
                    and proj_out.shape == (rows, 32)
                ):
                    torch.mm(flat_bf16, hc_fn_kn_nd, out=proj_out)
                    proj_bf16 = proj_out
                else:
                    proj_bf16 = torch.mm(flat_bf16, hc_fn_kn_nd)
                return ext.mhc_sinkhorn_bf16_rstd(
                    proj_bf16,
                    rstd_in,
                    hc_scale,
                    hc_base,
                    pre_out,
                    post_out,
                    comb_out,
                    sinkhorn_iters=sinkhorn_iters,
                    hc_eps=hc_eps,
                )
        if (
            rstd_in is not None
            and hc_fn_f32.shape[0] == 24
            and hc_fn_f32.shape[1] == dim
            and dim % 1024 == 0
        ):
            ext = get_ascend_ops_extension()
            if ext is not None and ext.has_mhc_gemv_sinkhorn():
                return ext.mhc_gemv_sinkhorn(
                    flat_bf16,
                    hc_fn_f32,
                    rstd_in,
                    hc_scale,
                    hc_base,
                    pre_out,
                    post_out,
                    comb_out,
                    ws=_get_mhc_gemv_ws(x.device) if allow_split else None,
                    sinkhorn_iters=sinkhorn_iters,
                    hc_eps=hc_eps,
                )
            if ext is not None and hasattr(ext._lib, "xengine_launch_mhc_gemv_bf16_f32"):
                proj_f32 = (
                    proj_out
                    if (
                        proj_out is not None
                        and proj_out.dtype == torch.float32
                        and proj_out.shape == (rows, 24)
                    )
                    else torch.empty((rows, 24), dtype=torch.float32, device=x.device)
                )
                if rows <= 32:
                    ext.mhc_gemv_bf16_f32(flat_bf16, hc_fn_f32, rstd_in, proj_f32)
                else:
                    proj_f32.copy_(torch.matmul(flat_bf16, hc_fn_f32.t()).float() * rstd_in[:, :1])
                return ext.mhc_sinkhorn(
                    proj_f32,
                    hc_scale,
                    hc_base,
                    pre_out,
                    post_out,
                    comb_out,
                    sinkhorn_iters=sinkhorn_iters,
                    hc_eps=hc_eps,
                )
        w_kn = hc_fn_f32 if hc_fn_f32.shape[0] == dim else hc_fn_f32.t()
        if rstd_in is not None and int(w_kn.shape[1]) == 32:
            ext = get_ascend_ops_extension()
            if ext is not None:
                # 2-kernel fused path: BF16 Cube GEMM ([rows, 4*H] @ [4*H, 32]) +
                # Ascend C fused (BF16->FP32 * rstd + 20-iter Sinkhorn). Eliminates
                # 80x vector_norm + rsqrt + .float() * rstd (560 kernel launches/step).
                if proj_out is not None:
                    torch.matmul(flat_bf16, w_kn, out=proj_out)
                    proj_bf16 = proj_out
                else:
                    proj_bf16 = torch.matmul(flat_bf16, w_kn)
                return ext.mhc_sinkhorn_bf16_rstd(
                    proj_bf16,
                    rstd_in,
                    hc_scale,
                    hc_base,
                    pre_out,
                    post_out,
                    comb_out,
                    sinkhorn_iters=sinkhorn_iters,
                    hc_eps=hc_eps,
                )
        # Fused Triton-Ascend path when custom AscendC extension is absent (e.g. Ascend 950PR):
        # reuse pre-computed rstd_in + single Cube GEMM + 1-kernel 20-iter Sinkhorn (~40x faster).
        if rstd_in is not None:
            from xengine_worker.kernels_ascend.triton_mhc import (
                is_triton_mhc_available,
                triton_mhc_sinkhorn_4x4,
            )

            if is_triton_mhc_available():
                if (
                    hc_fn_kn_nd is not None
                    and int(hc_fn_kn_nd.shape[0]) == dim
                    and int(hc_fn_kn_nd.shape[1]) >= 24
                ):
                    if (
                        proj_out is not None
                        and proj_out.dtype == flat_bf16.dtype
                        and proj_out.shape == (rows, int(hc_fn_kn_nd.shape[1]))
                    ):
                        torch.mm(flat_bf16, hc_fn_kn_nd, out=proj_out)
                        proj_triton = proj_out
                    else:
                        proj_triton = torch.mm(flat_bf16, hc_fn_kn_nd)
                else:
                    w_tr = hc_fn_f32 if hc_fn_f32.shape[0] == dim else hc_fn_f32.t()
                    proj_triton = torch.matmul(flat_bf16, w_tr[:, :24])
                return triton_mhc_sinkhorn_4x4(
                    proj_triton,
                    hc_scale,
                    hc_base,
                    pre_out,
                    post_out,
                    comb_out,
                    rstd_in=rstd_in,
                    sinkhorn_iters=sinkhorn_iters,
                    hc_eps=hc_eps,
                )
        # Fallback path when rstd_in is not pre-computed
        l2 = torch.linalg.vector_norm(flat_bf16, dim=-1, keepdim=True, dtype=torch.float32)
        rstd = torch.rsqrt((l2 * l2) * (1.0 / float(dim)) + norm_eps)
        proj = torch.matmul(flat_bf16, w_kn[:, :24]).float() * rstd
    else:
        flat = x.reshape(rows, -1).float()
        rrms = torch.rsqrt((flat * flat).mean(dim=-1, keepdim=True) + norm_eps)
        w_24 = hc_fn_f32[:, :24] if hc_fn_f32.shape[0] == flat.shape[1] else hc_fn_f32[:24].t()
        proj = torch.matmul(flat, w_24) * rrms
    if x.device.type == "npu":
        ext = get_ascend_ops_extension()
        if ext is not None:
            return ext.mhc_sinkhorn(
                proj,
                hc_scale,
                hc_base,
                pre_out,
                post_out,
                comb_out,
                sinkhorn_iters=sinkhorn_iters,
                hc_eps=hc_eps,
            )
        from xengine_worker.kernels_ascend.triton_mhc import (
            is_triton_mhc_available,
            triton_mhc_sinkhorn_4x4,
        )

        if is_triton_mhc_available():
            return triton_mhc_sinkhorn_4x4(
                proj,
                hc_scale,
                hc_base,
                pre_out,
                post_out,
                comb_out,
                rstd_in=None,
                sinkhorn_iters=sinkhorn_iters,
                hc_eps=hc_eps,
            )
    # Split [rows, 24] -> pre [4], post [4], comb [16]
    pre_raw = proj[:, :4] * hc_scale[0] + hc_base[:4]
    post_raw = proj[:, 4:8] * hc_scale[1] + hc_base[4:8]
    comb_raw = (proj[:, 8:24] * hc_scale[2] + hc_base[8:24]).reshape(rows, 4, 4)

    pre_val = torch.sigmoid(pre_raw)
    post_val = 2.0 * torch.sigmoid(post_raw)

    # Exact Sinkhorn-Knopp in FP32
    m = torch.exp(comb_raw - comb_raw.amax(dim=(-2, -1), keepdim=True))
    for _ in range(sinkhorn_iters):
        m = m / (m.sum(dim=-1, keepdim=True) + hc_eps)
        m = m / (m.sum(dim=-2, keepdim=True) + hc_eps)

    pre_out.copy_(pre_val)
    post_out.copy_(post_val)
    comb_out.copy_(m)
    return pre_out, post_out, comb_out


def mhc_pre_rmsnorm(
    h_stream: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    normed_out: torch.Tensor,
    norm_eps: float = 1.0e-20,
    use_ascendc: bool = True,
    rstd_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Weighted sum across 4 mHC streams followed by RMSNorm (+ optional 4-stream L2 rstd)."""
    if (
        use_ascendc
        and h_stream.device.type == "npu"
        and h_stream.shape[1] == 4
        and h_stream.shape[2] <= 5120
        and h_stream.shape[2] % 64 == 0
    ):
        ext = get_ascend_ops_extension()
        if ext is not None:
            ext.mhc_pre_rmsnorm(
                h_stream, pre_mix, norm_weight, normed_out, norm_eps, rstd_out=rstd_out
            )
            return normed_out
    if (
        h_stream.device.type == "npu"
        and h_stream.dtype == torch.bfloat16
        and norm_weight.dtype == torch.bfloat16
        and normed_out.dtype == torch.bfloat16
        and h_stream.shape[1] == 4
        and h_stream.shape[2] % 1024 == 0
        and h_stream.is_contiguous()
        and pre_mix.is_contiguous()
        and norm_weight.is_contiguous()
        and normed_out.is_contiguous()
    ):
        from xengine_worker.kernels_ascend.triton_mhc import (
            is_triton_mhc_available,
            triton_mhc_pre_rmsnorm_4stream,
        )

        if is_triton_mhc_available():
            return triton_mhc_pre_rmsnorm_4stream(
                h_stream,
                pre_mix,
                norm_weight,
                normed_out,
                norm_eps=norm_eps,
                rstd_out=rstd_out,
            )
    mixed = (h_stream.float() * pre_mix.unsqueeze(-1)).sum(dim=1).to(h_stream.dtype)
    if rstd_out is not None:
        flat = h_stream.reshape(h_stream.shape[0], -1).float()
        rstd_out[:, 0] = torch.rsqrt((flat * flat).mean(dim=-1) + norm_eps)
    return rmsnorm_bf16(mixed, norm_weight, eps=norm_eps, out=normed_out)


def mhc_post(
    sub_out: torch.Tensor,
    h_in: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    *,
    out: torch.Tensor,
    use_ascendc: bool = True,
) -> torch.Tensor:
    """Fused 4-stream mHC residual update: `h_out = comb.T @ h_in + post * sub_out`."""
    if use_ascendc and sub_out.device.type == "npu":
        ext = get_ascend_ops_extension()
        if ext is not None:
            ext.mhc_post_add(sub_out, h_in, post_mix, comb_mix, out)
            return out
    if (
        sub_out.device.type == "npu"
        and sub_out.dtype == torch.bfloat16
        and h_in.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16
        and h_in.shape[1] == 4
        and sub_out.shape[1] % 1024 == 0
        and sub_out.is_contiguous()
        and h_in.is_contiguous()
        and out.is_contiguous()
        and post_mix.is_contiguous()
        and comb_mix.is_contiguous()
    ):
        from xengine_worker.kernels_ascend.triton_mhc import (
            is_triton_mhc_available,
            triton_mhc_post_4stream,
        )

        if is_triton_mhc_available():
            return triton_mhc_post_4stream(sub_out, h_in, post_mix, comb_mix, out)
    comb_part = torch.bmm(comb_mix.transpose(1, 2), h_in.float())
    post_part = post_mix.unsqueeze(-1) * sub_out.float().unsqueeze(1)
    out.copy_((comb_part + post_part).to(h_in.dtype))
    return out


def mhc_post_pre_rmsnorm(
    sub_out: torch.Tensor,
    h_in: torch.Tensor,
    post_mix: torch.Tensor,
    comb_mix: torch.Tensor,
    pre_mix: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    h_out: torch.Tensor,
    normed_out: torch.Tensor | None = None,
    norm_eps: float = 1.0e-20,
    use_ascendc: bool = True,
    rstd_out: torch.Tensor | None = None,
    qx_out: torch.Tensor | None = None,
    sx_out: torch.Tensor | None = None,
    sub2_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused mHC post-residual (+ optional sub2 add) + pre-mix + RMSNorm (+ rstd & INT8 quant)."""
    if (
        use_ascendc
        and sub_out.device.type == "npu"
        and sub_out.shape[0] >= 1
        and h_in.shape[1] == 4
        and h_in.shape[2] <= 5120
        and h_in.shape[2] % 64 == 0
    ):
        ext = get_ascend_ops_extension()
        if ext is not None:
            use_q = qx_out is not None and sx_out is not None and ext.has_mhc_post_pre_rmsnorm_v2()
            if normed_out is not None or use_q:
                ext.mhc_post_pre_rmsnorm(
                    sub_out,
                    h_in,
                    post_mix,
                    comb_mix,
                    pre_mix,
                    norm_weight,
                    h_out,
                    normed_out,
                    norm_eps,
                    rstd_out=rstd_out,
                    ws=_get_mhc_post_ws(sub_out.device),
                    qx_out=qx_out if use_q else None,
                    sx_out=sx_out if use_q else None,
                    sub2_out=sub2_out,
                )
                if (
                    qx_out is not None
                    and sx_out is not None
                    and not use_q
                    and normed_out is not None
                ):
                    dense_dynamic_quant_i8(normed_out, qx_out=qx_out, scale_out=sx_out)
                return h_out, normed_out
    eff_norm_out = (
        normed_out
        if normed_out is not None
        else torch.empty(
            (sub_out.shape[0], h_in.shape[2]), dtype=sub_out.dtype, device=sub_out.device
        )
    )
    if (
        (
            sub2_out is None
            or (
                sub2_out.dtype == torch.bfloat16
                and sub2_out.shape == sub_out.shape
                and sub2_out.is_contiguous()
            )
        )
        and qx_out is None
        and sx_out is None
        and sub_out.device.type == "npu"
        and sub_out.dtype == torch.bfloat16
        and h_in.dtype == torch.bfloat16
        and h_out.dtype == torch.bfloat16
        and eff_norm_out.dtype == torch.bfloat16
        and norm_weight.dtype == torch.bfloat16
        and h_in.shape[1] == 4
        and sub_out.shape[0] >= 1
        and h_in.shape[2] >= 1024
        and (h_in.shape[2] % 1024) == 0
        and sub_out.is_contiguous()
        and h_in.is_contiguous()
        and h_out.is_contiguous()
        and eff_norm_out.is_contiguous()
        and post_mix.is_contiguous()
        and comb_mix.is_contiguous()
        and pre_mix.is_contiguous()
        and norm_weight.is_contiguous()
        and (rstd_out is None or rstd_out.dtype == torch.float32)
    ):
        from xengine_worker.kernels_ascend.triton_mhc import (
            is_triton_mhc_available,
            triton_mhc_post_pre_rmsnorm_4stream,
        )

        if is_triton_mhc_available():
            triton_mhc_post_pre_rmsnorm_4stream(
                sub_out,
                h_in,
                post_mix,
                comb_mix,
                pre_mix,
                norm_weight,
                h_out,
                eff_norm_out,
                norm_eps=norm_eps,
                rstd_out=rstd_out,
                sub2_out=sub2_out,
            )
            return h_out, normed_out
    eff_sub = (
        sub_out
        if sub2_out is None
        else (
            (sub_out.float() + sub2_out.float()).to(sub_out.dtype)
            if use_ascendc
            else (sub_out.float() + sub2_out.float())
        )
    )
    mhc_post(eff_sub, h_in, post_mix, comb_mix, out=h_out, use_ascendc=use_ascendc)
    mhc_pre_rmsnorm(
        h_out,
        pre_mix,
        norm_weight,
        normed_out=eff_norm_out,
        norm_eps=norm_eps,
        use_ascendc=use_ascendc,
        rstd_out=rstd_out,
    )
    if qx_out is not None and sx_out is not None:
        xf = eff_norm_out.float()
        amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1.0e-8)
        sc = amax / 127.0
        qx_out.copy_(torch.round(xf / sc).clamp(-127.0, 127.0).to(torch.int8))
        sx_out.copy_(sc.squeeze(-1))
    return h_out, normed_out


# ---------------------------------------------------------------------------
# Paged Sparse MLA Attention (`D=512`, shared `K=V` latent, `attn_sink`)
# ---------------------------------------------------------------------------
