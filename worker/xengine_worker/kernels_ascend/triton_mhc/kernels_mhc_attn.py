"""Fused Triton-Ascend 4-stream mHC Sinkhorn-Knopp kernel for Ascend NPU.

Replaces the 20-iteration Python Sinkhorn loop (~85 kernel launches per call,
13.8 ms / 80 calls inside NPUGraph on Ascend 950PR when custom AscendC ops are
unavailable) with a single fused kernel (0.34 ms / 80 calls, 40x faster,
bit-exact FP32 max_diff <= 1.2e-7).
"""

from __future__ import annotations


try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False



if _HAS_TRITON:

    @triton.jit
    def _mhc_sinkhorn_4x4_kernel(
        proj_ptr,
        rstd_ptr,
        scale_ptr,
        base_ptr,
        pre_ptr,
        post_ptr,
        comb_ptr,
        n_rows,
        proj_stride,
        rstd_stride,
        has_rstd: tl.constexpr,
        hc_eps: tl.constexpr,
        sinkhorn_iters: tl.constexpr,
    ):
        row = tl.program_id(0)
        if row >= n_rows:
            return
        rstd = tl.load(rstd_ptr + row * rstd_stride).to(tl.float32) if has_rstd else 1.0
        s0 = tl.load(scale_ptr + 0).to(tl.float32)
        s1 = tl.load(scale_ptr + 1).to(tl.float32)
        s2 = tl.load(scale_ptr + 2).to(tl.float32)

        off4 = tl.arange(0, 4)
        p_base = proj_ptr + row * proj_stride
        pre_raw = tl.load(p_base + off4).to(tl.float32) * rstd * s0 + tl.load(base_ptr + off4).to(
            tl.float32
        )
        post_raw = tl.load(p_base + 4 + off4).to(tl.float32) * rstd * s1 + tl.load(
            base_ptr + 4 + off4
        ).to(tl.float32)

        tl.store(pre_ptr + row * 4 + off4, tl.sigmoid(pre_raw))
        tl.store(post_ptr + row * 4 + off4, 2.0 * tl.sigmoid(post_raw))

        offs_r = tl.arange(0, 4)[:, None]
        offs_c = tl.arange(0, 4)[None, :]
        idx16 = offs_r * 4 + offs_c
        comb_raw = tl.load(p_base + 8 + idx16).to(tl.float32) * rstd * s2 + tl.load(
            base_ptr + 8 + idx16
        ).to(tl.float32)
        m = tl.exp(comb_raw - tl.max(comb_raw))
        for _ in tl.static_range(sinkhorn_iters):
            m = m / (tl.sum(m, axis=1, keep_dims=True) + hc_eps)
            m = m / (tl.sum(m, axis=0, keep_dims=True) + hc_eps)
        tl.store(comb_ptr + row * 16 + idx16, m)

    @triton.jit
    def _mhc_pre_rmsnorm_4stream_kernel(
        h_ptr,
        pre_ptr,
        nw_ptr,
        out_ptr,
        rstd_ptr,
        n_rows,
        rstd_stride,
        has_rstd: tl.constexpr,
        hidden: tl.constexpr,
        eps: tl.constexpr,
    ):
        r = tl.program_id(0)
        if r >= n_rows:
            return
        p_base = pre_ptr + r * 4
        p0 = tl.load(p_base + 0).to(tl.float32)
        p1 = tl.load(p_base + 1).to(tl.float32)
        p2 = tl.load(p_base + 2).to(tl.float32)
        p3 = tl.load(p_base + 3).to(tl.float32)

        h_base = h_ptr + r * 4 * hidden
        sum_mix_sq = 0.0
        sum_all_sq = 0.0
        block_h: tl.constexpr = 1024
        for d0 in tl.static_range(0, hidden, block_h):
            offs = d0 + tl.arange(0, block_h)
            h0 = tl.load(h_base + 0 * hidden + offs).to(tl.float32)
            h1 = tl.load(h_base + 1 * hidden + offs).to(tl.float32)
            h2 = tl.load(h_base + 2 * hidden + offs).to(tl.float32)
            h3 = tl.load(h_base + 3 * hidden + offs).to(tl.float32)
            mix = p0 * h0 + p1 * h1 + p2 * h2 + p3 * h3
            sum_mix_sq += tl.sum(mix * mix)
            if has_rstd:
                sum_all_sq += tl.sum(h0 * h0 + h1 * h1 + h2 * h2 + h3 * h3)

        rrms = tl.rsqrt(sum_mix_sq / hidden + eps)
        if has_rstd:
            tl.store(rstd_ptr + r * rstd_stride, tl.rsqrt(sum_all_sq / (4.0 * hidden) + eps))

        o_base = out_ptr + r * hidden
        for d0 in tl.static_range(0, hidden, block_h):
            offs = d0 + tl.arange(0, block_h)
            h0 = tl.load(h_base + 0 * hidden + offs).to(tl.float32)
            h1 = tl.load(h_base + 1 * hidden + offs).to(tl.float32)
            h2 = tl.load(h_base + 2 * hidden + offs).to(tl.float32)
            h3 = tl.load(h_base + 3 * hidden + offs).to(tl.float32)
            nw = tl.load(nw_ptr + offs).to(tl.float32)
            mix = p0 * h0 + p1 * h1 + p2 * h2 + p3 * h3
            tl.store(o_base + offs, (mix * rrms * nw).to(tl.bfloat16))

    @triton.jit
    def _mhc_post_4stream_1d_kernel(
        sub_ptr,
        h_in_ptr,
        post_ptr,
        comb_ptr,
        h_out_ptr,
        n_rows,
        hidden: tl.constexpr,
    ):
        r = tl.program_id(0)
        if r >= n_rows:
            return
        p_base = post_ptr + r * 4
        p0 = tl.load(p_base + 0).to(tl.float32)
        p1 = tl.load(p_base + 1).to(tl.float32)
        p2 = tl.load(p_base + 2).to(tl.float32)
        p3 = tl.load(p_base + 3).to(tl.float32)

        c_base = comb_ptr + r * 16
        c00 = tl.load(c_base + 0).to(tl.float32)
        c01 = tl.load(c_base + 1).to(tl.float32)
        c02 = tl.load(c_base + 2).to(tl.float32)
        c03 = tl.load(c_base + 3).to(tl.float32)
        c10 = tl.load(c_base + 4).to(tl.float32)
        c11 = tl.load(c_base + 5).to(tl.float32)
        c12 = tl.load(c_base + 6).to(tl.float32)
        c13 = tl.load(c_base + 7).to(tl.float32)
        c20 = tl.load(c_base + 8).to(tl.float32)
        c21 = tl.load(c_base + 9).to(tl.float32)
        c22 = tl.load(c_base + 10).to(tl.float32)
        c23 = tl.load(c_base + 11).to(tl.float32)
        c30 = tl.load(c_base + 12).to(tl.float32)
        c31 = tl.load(c_base + 13).to(tl.float32)
        c32 = tl.load(c_base + 14).to(tl.float32)
        c33 = tl.load(c_base + 15).to(tl.float32)

        s_base = sub_ptr + r * hidden
        h_base = h_in_ptr + r * 4 * hidden
        o_base = h_out_ptr + r * 4 * hidden
        block_h: tl.constexpr = 1024
        for d0 in tl.static_range(0, hidden, block_h):
            offs = d0 + tl.arange(0, block_h)
            s = tl.load(s_base + offs).to(tl.float32)
            h0 = tl.load(h_base + 0 * hidden + offs).to(tl.float32)
            h1 = tl.load(h_base + 1 * hidden + offs).to(tl.float32)
            h2 = tl.load(h_base + 2 * hidden + offs).to(tl.float32)
            h3 = tl.load(h_base + 3 * hidden + offs).to(tl.float32)
            tl.store(
                o_base + 0 * hidden + offs,
                (c00 * h0 + c10 * h1 + c20 * h2 + c30 * h3 + p0 * s).to(tl.bfloat16),
            )
            tl.store(
                o_base + 1 * hidden + offs,
                (c01 * h0 + c11 * h1 + c21 * h2 + c31 * h3 + p1 * s).to(tl.bfloat16),
            )
            tl.store(
                o_base + 2 * hidden + offs,
                (c02 * h0 + c12 * h1 + c22 * h2 + c32 * h3 + p2 * s).to(tl.bfloat16),
            )
            tl.store(
                o_base + 3 * hidden + offs,
                (c03 * h0 + c13 * h1 + c23 * h2 + c33 * h3 + p3 * s).to(tl.bfloat16),
            )

    @triton.jit
    def _mhc_post_pre_rmsnorm_4stream_1d_kernel(
        sub_ptr,
        sub2_ptr,
        h_in_ptr,
        post_ptr,
        comb_ptr,
        pre_ptr,
        nw_ptr,
        h_out_ptr,
        norm_out_ptr,
        rstd_ptr,
        n_rows,
        rstd_stride,
        has_rstd: tl.constexpr,
        has_sub2: tl.constexpr,
        hidden: tl.constexpr,
        eps: tl.constexpr,
    ):
        r = tl.program_id(0)
        if r >= n_rows:
            return
        po_base = post_ptr + r * 4
        po0 = tl.load(po_base + 0).to(tl.float32)
        po1 = tl.load(po_base + 1).to(tl.float32)
        po2 = tl.load(po_base + 2).to(tl.float32)
        po3 = tl.load(po_base + 3).to(tl.float32)

        pr_base = pre_ptr + r * 4
        pr0 = tl.load(pr_base + 0).to(tl.float32)
        pr1 = tl.load(pr_base + 1).to(tl.float32)
        pr2 = tl.load(pr_base + 2).to(tl.float32)
        pr3 = tl.load(pr_base + 3).to(tl.float32)

        c_base = comb_ptr + r * 16
        c00 = tl.load(c_base + 0).to(tl.float32)
        c01 = tl.load(c_base + 1).to(tl.float32)
        c02 = tl.load(c_base + 2).to(tl.float32)
        c03 = tl.load(c_base + 3).to(tl.float32)
        c10 = tl.load(c_base + 4).to(tl.float32)
        c11 = tl.load(c_base + 5).to(tl.float32)
        c12 = tl.load(c_base + 6).to(tl.float32)
        c13 = tl.load(c_base + 7).to(tl.float32)
        c20 = tl.load(c_base + 8).to(tl.float32)
        c21 = tl.load(c_base + 9).to(tl.float32)
        c22 = tl.load(c_base + 10).to(tl.float32)
        c23 = tl.load(c_base + 11).to(tl.float32)
        c30 = tl.load(c_base + 12).to(tl.float32)
        c31 = tl.load(c_base + 13).to(tl.float32)
        c32 = tl.load(c_base + 14).to(tl.float32)
        c33 = tl.load(c_base + 15).to(tl.float32)

        s_base = sub_ptr + r * hidden
        s2_base = sub2_ptr + r * hidden
        h_base = h_in_ptr + r * 4 * hidden
        ho_base = h_out_ptr + r * 4 * hidden
        sum_mix_sq = 0.0
        sum_all_sq = 0.0
        block_h: tl.constexpr = 1024
        for d0 in tl.static_range(0, hidden, block_h):
            offs = d0 + tl.arange(0, block_h)
            s = tl.load(s_base + offs).to(tl.float32)
            if has_sub2:
                s2 = tl.load(s2_base + offs).to(tl.float32)
                s = (s + s2).to(tl.bfloat16).to(tl.float32)
            h0 = tl.load(h_base + 0 * hidden + offs).to(tl.float32)
            h1 = tl.load(h_base + 1 * hidden + offs).to(tl.float32)
            h2 = tl.load(h_base + 2 * hidden + offs).to(tl.float32)
            h3 = tl.load(h_base + 3 * hidden + offs).to(tl.float32)
            o0_bf = (c00 * h0 + c10 * h1 + c20 * h2 + c30 * h3 + po0 * s).to(tl.bfloat16)
            o1_bf = (c01 * h0 + c11 * h1 + c21 * h2 + c31 * h3 + po1 * s).to(tl.bfloat16)
            o2_bf = (c02 * h0 + c12 * h1 + c22 * h2 + c32 * h3 + po2 * s).to(tl.bfloat16)
            o3_bf = (c03 * h0 + c13 * h1 + c23 * h2 + c33 * h3 + po3 * s).to(tl.bfloat16)
            tl.store(ho_base + 0 * hidden + offs, o0_bf)
            tl.store(ho_base + 1 * hidden + offs, o1_bf)
            tl.store(ho_base + 2 * hidden + offs, o2_bf)
            tl.store(ho_base + 3 * hidden + offs, o3_bf)
            o0 = o0_bf.to(tl.float32)
            o1 = o1_bf.to(tl.float32)
            o2 = o2_bf.to(tl.float32)
            o3 = o3_bf.to(tl.float32)
            mix = pr0 * o0 + pr1 * o1 + pr2 * o2 + pr3 * o3
            sum_mix_sq += tl.sum(mix * mix)
            if has_rstd:
                sum_all_sq += tl.sum(o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3)

        rrms = tl.rsqrt(sum_mix_sq / hidden + eps)
        if has_rstd:
            tl.store(
                rstd_ptr + r * rstd_stride,
                tl.rsqrt(sum_all_sq / (4.0 * hidden) + eps),
            )

        no_base = norm_out_ptr + r * hidden
        for d0 in tl.static_range(0, hidden, block_h):
            offs = d0 + tl.arange(0, block_h)
            o0 = tl.load(ho_base + 0 * hidden + offs).to(tl.float32)
            o1 = tl.load(ho_base + 1 * hidden + offs).to(tl.float32)
            o2 = tl.load(ho_base + 2 * hidden + offs).to(tl.float32)
            o3 = tl.load(ho_base + 3 * hidden + offs).to(tl.float32)
            nw = tl.load(nw_ptr + offs).to(tl.float32)
            mix = pr0 * o0 + pr1 * o1 + pr2 * o2 + pr3 * o3
            tl.store(no_base + offs, (mix * rrms * nw).to(tl.bfloat16))

    @triton.jit
    def _rope_inplace_64_kernel(
        x_ptr,
        cs_ptr,
        pos_ptr,
        n_rows,
        n_heads,
        head_dim,
        stride_r,
        stride_h,
        inverse: tl.constexpr,
    ):
        pid = tl.program_id(0)
        r = pid // n_heads
        h = pid % n_heads
        if r >= n_rows:
            return
        p = tl.load(pos_ptr + r).to(tl.int64)
        p = tl.maximum(p, 0)
        pair = tl.arange(0, 32)
        cs_base = cs_ptr + p * 64
        cos_v = tl.load(cs_base + pair * 2).to(tl.float32)
        sin_v = tl.load(cs_base + pair * 2 + 1).to(tl.float32)
        if inverse:
            sin_v = -sin_v
        x_base = x_ptr + r * stride_r + h * stride_h + (head_dim - 64)
        x0 = tl.load(x_base + pair * 2).to(tl.float32)
        x1 = tl.load(x_base + pair * 2 + 1).to(tl.float32)
        y0 = x0 * cos_v - x1 * sin_v
        y1 = x0 * sin_v + x1 * cos_v
        tl.store(x_base + pair * 2, y0.to(tl.bfloat16))
        tl.store(x_base + pair * 2 + 1, y1.to(tl.bfloat16))

    @triton.jit
    def _rope_inplace_64_allheads_kernel(
        x_ptr,
        cs_ptr,
        pos_ptr,
        n_rows,
        stride_progs: tl.constexpr,
        n_heads: tl.constexpr,
        head_dim: tl.constexpr,
        stride_r: tl.constexpr,
        stride_h: tl.constexpr,
        inverse: tl.constexpr,
    ):
        pid = tl.program_id(0)
        pair = tl.arange(0, 32)
        h_offs = tl.arange(0, n_heads)[:, None] * stride_h + (head_dim - 64)
        p2 = pair[None, :] * 2
        r = pid
        while r < n_rows:
            p = tl.load(pos_ptr + r).to(tl.int64)
            p = tl.maximum(p, 0)
            cs_base = cs_ptr + p * 64
            cos_v = tl.load(cs_base + pair * 2).to(tl.float32)[None, :]
            sin_v = tl.load(cs_base + pair * 2 + 1).to(tl.float32)[None, :]
            if inverse:
                sin_v = -sin_v
            rb = x_ptr + r * stride_r + h_offs
            x0 = tl.load(rb + p2).to(tl.float32)
            x1 = tl.load(rb + p2 + 1).to(tl.float32)
            y0 = (x0 * cos_v - x1 * sin_v).to(tl.bfloat16)
            y1 = (x0 * sin_v + x1 * cos_v).to(tl.bfloat16)
            tl.store(rb + p2, y0)
            tl.store(rb + p2 + 1, y1)
            r += stride_progs

    @triton.jit
    def _moe_unpermute_ep_kernel(
        y_sorted_ptr,
        eri_ptr,
        w_ptr,
        out_ptr,
        n_rows,
        dp_rows,
        stride_progs: tl.constexpr,
        top_k: tl.constexpr,
        hidden: tl.constexpr,
        hier_tp4_dp2: tl.constexpr,
    ):
        r = tl.program_id(0)
        block_h: tl.constexpr = 1024
        blocks_per_row: tl.constexpr = hidden // 1024
        blks_per_tp = (dp_rows * blocks_per_row) // 4
        offs_blk = tl.arange(0, block_h)
        while r < n_rows:
            eri_base = eri_ptr + r * top_k
            w_base = w_ptr + r * top_k
            d_half = r // dp_rows
            loc_r = r - d_half * dp_rows
            for d0 in tl.static_range(0, hidden, block_h):
                offs = d0 + offs_blk
                acc = tl.zeros((block_h,), dtype=tl.float32)
                for k in tl.static_range(0, top_k):
                    idx = tl.load(eri_base + k)
                    if idx >= 0:
                        wk = tl.load(w_base + k).to(tl.float32)
                        yk = tl.load(y_sorted_ptr + idx * hidden + offs).to(tl.float32)
                        acc += wk * yk
                if hier_tp4_dp2:
                    blk = loc_r * blocks_per_row + (d0 // 1024)
                    t_dst = blk // blks_per_tp
                    blk_rem = blk - t_dst * blks_per_tp
                    dst_off = ((t_dst * 2 + d_half) * blks_per_tp + blk_rem) * block_h
                    tl.store(out_ptr + dst_off + offs_blk, acc.to(tl.bfloat16))
                else:
                    tl.store(out_ptr + r * hidden + offs, acc.to(tl.bfloat16))
            r += stride_progs

    @triton.jit
    def _mla_sink_inv_rope_64_kernel(
        ao_ptr,
        lse_ptr,
        sink_ptr,
        has_any_ptr,
        cos_sin_ptr,
        pos_ptr,
        out_ptr,
        n_rows,
        width,
        hq: tl.constexpr,
        dim: tl.constexpr,
        has_rope: tl.constexpr,
    ):
        pid = tl.program_id(0)
        r = pid // hq
        h = pid % hq
        if r >= n_rows:
            return
        b = r // width
        w = r % width
        has_any_val = tl.load(has_any_ptr + r)
        lse_val = tl.load(lse_ptr + (b * hq + h) * width + w).to(tl.float32)
        sink_val = tl.load(sink_ptr + h).to(tl.float32)
        scale = tl.where(has_any_val != 0, tl.sigmoid(lse_val - sink_val), 0.0)

        base = (r * hq + h) * dim
        if has_rope:
            offs256 = tl.arange(0, 256)
            v0 = tl.load(ao_ptr + base + offs256).to(tl.float32)
            tl.store(out_ptr + base + offs256, (v0 * scale).to(tl.bfloat16))
            offs128 = 256 + tl.arange(0, 128)
            v1 = tl.load(ao_ptr + base + offs128).to(tl.float32)
            tl.store(out_ptr + base + offs128, (v1 * scale).to(tl.bfloat16))
            offs64 = 384 + tl.arange(0, 64)
            v2 = tl.load(ao_ptr + base + offs64).to(tl.float32)
            tl.store(out_ptr + base + offs64, (v2 * scale).to(tl.bfloat16))

            p = tl.load(pos_ptr + r).to(tl.int64)
            p = tl.maximum(p, 0)
            pair = tl.arange(0, 32)
            cs_base = cos_sin_ptr + p * 64
            cos_v = tl.load(cs_base + pair * 2).to(tl.float32)
            sin_v = -tl.load(cs_base + pair * 2 + 1).to(tl.float32)
            tail = base + (dim - 64)
            x0 = tl.load(ao_ptr + tail + pair * 2).to(tl.float32) * scale
            x1 = tl.load(ao_ptr + tail + pair * 2 + 1).to(tl.float32) * scale
            y0 = x0 * cos_v - x1 * sin_v
            y1 = x0 * sin_v + x1 * cos_v
            tl.store(out_ptr + tail + pair * 2, y0.to(tl.bfloat16))
            tl.store(out_ptr + tail + pair * 2 + 1, y1.to(tl.bfloat16))
        else:
            offs512 = tl.arange(0, 512)
            v = tl.load(ao_ptr + base + offs512).to(tl.float32)
            tl.store(out_ptr + base + offs512, (v * scale).to(tl.bfloat16))

    @triton.jit
    def _dsv41_router_fused_topk_kernel(
        logits_ptr,
        bias_ptr,
        out_w_ptr,
        out_i32_ptr,
        n_rows,
        num_e: tl.constexpr,
        block_e: tl.constexpr,
        top_k: tl.constexpr,
        rows_per_prog: tl.constexpr,
        route_scale: tl.constexpr,
    ):
        pid = tl.program_id(0)
        r_start = pid * rows_per_prog
        offs = tl.arange(0, block_e)
        mask = offs < num_e
        b = tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        for ri in tl.static_range(0, rows_per_prog):
            r = r_start + ri
            if r < n_rows:
                base = r * num_e
                x = tl.load(logits_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
                u = tl.exp(tl.minimum(x, 20.0))
                log1p_u = tl.where(u < 1.0e-4, u * (1.0 - 0.5 * u), tl.log(1.0 + u))
                sp = tl.where(x > 20.0, x, log1p_u)
                sc = tl.sqrt(sp)
                cur = tl.where(mask, sc + b, -1.0e30)
                w_sum = 0.0
                for ki in tl.static_range(0, top_k):
                    best_idx = tl.argmax(cur, axis=0).to(tl.int32)
                    best_w = tl.sum(tl.where(offs == best_idx, sc, 0.0), axis=0)
                    w_sum += best_w
                    tl.store(out_i32_ptr + r * top_k + ki, best_idx)
                    tl.store(out_w_ptr + r * top_k + ki, best_w)
                    cur = tl.where(offs == best_idx, -1.0e30, cur)
                inv_denom = route_scale / tl.maximum(w_sum, 1.0e-20)
                for ki in tl.static_range(0, top_k):
                    wi = tl.load(out_w_ptr + r * top_k + ki)
                    tl.store(out_w_ptr + r * top_k + ki, wi * inv_denom)

    @triton.jit
    def _dsv41_router_topk_pack_mxfp8_i32_kernel(
        logits_ptr,
        bias_ptr,
        bias_vl_ptr,
        img_mask_ptr,
        fp8_ptr,
        sf_ptr,
        out_ptr,
        n_rows,
        valid_rows,
        stride_progs,
        num_e: tl.constexpr,
        block_e: tl.constexpr,
        top_k: tl.constexpr,
        h_words: tl.constexpr,
        sf_words: tl.constexpr,
        sf_pad: tl.constexpr,
        k_aligned: tl.constexpr,
        packed_words: tl.constexpr,
        route_scale: tl.constexpr,
        has_vl: tl.constexpr,
    ):
        r = tl.program_id(0)
        offs = tl.arange(0, block_e)
        mask = offs < num_e
        b_txt = tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sf_offs = tl.arange(0, sf_pad)
        sf_mask = sf_offs < sf_words
        while r < n_rows:
            fp8_base = fp8_ptr + r * h_words
            out_base = out_ptr + r * packed_words
            for c0 in tl.static_range(0, h_words, 256):
                offs_h = c0 + tl.arange(0, 256)
                mh = offs_h < h_words
                tl.store(
                    out_base + offs_h,
                    tl.load(fp8_base + offs_h, mask=mh, other=0),
                    mask=mh,
                )
            tl.store(
                out_base + h_words + sf_offs,
                tl.load(sf_ptr + r * sf_words + sf_offs, mask=sf_mask, other=0),
                mask=sf_mask,
            )
            if r >= valid_rows:
                for ki in tl.static_range(0, top_k):
                    tl.store(out_base + h_words + sf_words + ki, -1)
                    tl.store(out_base + h_words + sf_words + k_aligned + ki, 0)
            else:
                if has_vl:
                    is_img = tl.load(img_mask_ptr + r).to(tl.int32) != 0
                    b_vl = tl.load(bias_vl_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                    b = tl.where(is_img, b_vl, b_txt)
                else:
                    b = b_txt
                x = tl.load(logits_ptr + r * num_e + offs, mask=mask, other=0.0).to(tl.float32)
                u = tl.exp(tl.minimum(x, 20.0))
                log1p_u = tl.where(u < 1.0e-4, u * (1.0 - 0.5 * u), tl.log(1.0 + u))
                sp = tl.where(x > 20.0, x, log1p_u)
                sc = tl.sqrt(sp)
                cur = tl.where(mask, sc + b, -1.0e30)
                w_sum = 0.0
                for ki in tl.static_range(0, top_k):
                    idx = tl.argmax(cur, axis=0)
                    tl.store(out_base + h_words + sf_words + ki, idx.to(tl.int32))
                    w_k = tl.sum(tl.where(offs == idx, sc, 0.0), axis=0)
                    tl.store(
                        out_base + h_words + sf_words + k_aligned + ki,
                        w_k.to(tl.int32, bitcast=True),
                    )
                    w_sum += w_k
                    cur = tl.where(offs == idx, -1.0e30, cur)
                inv_s = route_scale / tl.maximum(w_sum, 1.0e-20)
                for ki in tl.static_range(0, top_k):
                    wk_raw = tl.load(out_base + h_words + sf_words + k_aligned + ki).to(
                        tl.float32, bitcast=True
                    )
                    tl.store(
                        out_base + h_words + sf_words + k_aligned + ki,
                        (wk_raw * inv_s).to(tl.int32, bitcast=True),
                    )
            for ki in tl.static_range(top_k, k_aligned):
                tl.store(out_base + h_words + sf_words + ki, 0)
                tl.store(out_base + h_words + sf_words + k_aligned + ki, 0)
            r += stride_progs

    @triton.jit
    def _qkv_norm_rope_scatter_kernel(
        qkv_ptr,
        qw_ptr,
        kvw_ptr,
        cs_ptr,
        pos_ptr,
        swa_rel_ptr,
        qr_ptr,
        kv_arena_ptr,
        kv_scale_ptr,
        n_rows,
        layer_swa_base,
        stride_progs: tl.constexpr,
        q_dim: tl.constexpr,
        kv_dim: tl.constexpr,
        is_fp8_kv: tl.constexpr,
        eps: tl.constexpr,
    ):
        r = tl.program_id(0)
        total_dim: tl.constexpr = q_dim + kv_dim
        offs256 = tl.arange(0, 256)
        offs_kv = tl.arange(0, kv_dim)
        pair = tl.arange(0, 32)
        tail_off: tl.constexpr = kv_dim - 64
        kvw = tl.load(kvw_ptr + offs_kv).to(tl.float32)
        kvw_t0 = tl.load(kvw_ptr + tail_off + pair * 2).to(tl.float32)
        kvw_t1 = tl.load(kvw_ptr + tail_off + pair * 2 + 1).to(tl.float32)
        while r < n_rows:
            qkv_base = qkv_ptr + r * total_dim
            qr_base = qr_ptr + r * q_dim

            q_ss = 0.0
            for c0 in tl.static_range(0, q_dim, 256):
                qv = tl.load(qkv_base + c0 + offs256).to(tl.float32)
                q_ss += tl.sum(qv * qv)
            q_rrms = tl.rsqrt(q_ss / float(q_dim) + eps)
            for c0 in tl.static_range(0, q_dim, 256):
                qv = tl.load(qkv_base + c0 + offs256).to(tl.float32)
                qw = tl.load(qw_ptr + c0 + offs256).to(tl.float32)
                tl.store(qr_base + c0 + offs256, (qv * q_rrms * qw).to(tl.bfloat16))

            kv_src = qkv_base + q_dim
            kv = tl.load(kv_src + offs_kv).to(tl.float32)
            kv_rrms = tl.rsqrt(tl.sum(kv * kv) / float(kv_dim) + eps)
            kv_n_bf16 = (kv * kv_rrms * kvw).to(tl.bfloat16)

            slot_row = tl.load(swa_rel_ptr + r).to(tl.int64) + layer_swa_base
            dst = kv_arena_ptr + slot_row * kv_dim

            p = tl.load(pos_ptr + r).to(tl.int64)
            p = tl.maximum(p, 0)
            cs_base = cs_ptr + p * 64
            cos_v = tl.load(cs_base + pair * 2).to(tl.float32)
            sin_v = tl.load(cs_base + pair * 2 + 1).to(tl.float32)
            tail_src = kv_src + tail_off
            x0 = (
                (tl.load(tail_src + pair * 2).to(tl.float32) * kv_rrms * kvw_t0)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            x1 = (
                (tl.load(tail_src + pair * 2 + 1).to(tl.float32) * kv_rrms * kvw_t1)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            y0_bf = (x0 * cos_v - x1 * sin_v).to(tl.bfloat16)
            y1_bf = (x0 * sin_v + x1 * cos_v).to(tl.bfloat16)
            if is_fp8_kv:
                kv_f = kv_n_bf16.to(tl.float32)
                y0_f = y0_bf.to(tl.float32)
                y1_f = y1_bf.to(tl.float32)
                head_amax = tl.max(tl.where(offs_kv < tail_off, tl.abs(kv_f), 0.0), axis=0)
                tail_amax = tl.maximum(
                    tl.max(tl.abs(y0_f), axis=0),
                    tl.max(tl.abs(y1_f), axis=0),
                )
                sc = tl.maximum(tl.maximum(head_amax, tail_amax) * (1.0 / 448.0), 1.0e-12)
                inv_sc = 1.0 / sc
                tl.store(dst + offs_kv, (kv_f * inv_sc).to(tl.float8e4nv))
                tl.store(dst + tail_off + pair * 2, (y0_f * inv_sc).to(tl.float8e4nv))
                tl.store(dst + tail_off + pair * 2 + 1, (y1_f * inv_sc).to(tl.float8e4nv))
                tl.store(kv_scale_ptr + slot_row, sc)
            else:
                tl.store(dst + offs_kv, kv_n_bf16)
                tl.store(dst + tail_off + pair * 2, y0_bf)
                tl.store(dst + tail_off + pair * 2 + 1, y1_bf)
            r += stride_progs

    @triton.jit
    def _kv_norm_rope_scatter_kernel(
        kv_ptr,
        kvw_ptr,
        cs_ptr,
        pos_ptr,
        slots_ptr,
        arena_ptr,
        arena_scale_ptr,
        norm_out_ptr,
        n_rows,
        arena_base,
        stride_progs: tl.constexpr,
        kv_dim: tl.constexpr,
        has_norm_out: tl.constexpr,
        is_fp8_kv: tl.constexpr,
        eps: tl.constexpr,
    ):
        r = tl.program_id(0)
        offs = tl.arange(0, kv_dim)
        pair = tl.arange(0, 32)
        tail_off: tl.constexpr = kv_dim - 64
        kvw = tl.load(kvw_ptr + offs).to(tl.float32)
        kvw_t0 = tl.load(kvw_ptr + tail_off + pair * 2).to(tl.float32)
        kvw_t1 = tl.load(kvw_ptr + tail_off + pair * 2 + 1).to(tl.float32)
        while r < n_rows:
            kv_src = kv_ptr + r * kv_dim
            kv = tl.load(kv_src + offs).to(tl.float32)
            kv_rrms = tl.rsqrt(tl.sum(kv * kv) / float(kv_dim) + eps)
            kv_n_bf16 = (kv * kv_rrms * kvw).to(tl.bfloat16)

            x0 = (
                (tl.load(kv_src + tail_off + pair * 2).to(tl.float32) * kv_rrms * kvw_t0)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            x1 = (
                (tl.load(kv_src + tail_off + pair * 2 + 1).to(tl.float32) * kv_rrms * kvw_t1)
                .to(tl.bfloat16)
                .to(tl.float32)
            )
            if has_norm_out:
                tl.store(norm_out_ptr + r * kv_dim + offs, kv_n_bf16)

            slot_row = tl.load(slots_ptr + r).to(tl.int64) + arena_base
            dst = arena_ptr + slot_row * kv_dim

            p = tl.load(pos_ptr + r).to(tl.int64)
            p = tl.maximum(p, 0)
            cs_base = cs_ptr + p * 64
            cos_v = tl.load(cs_base + pair * 2).to(tl.float32)
            sin_v = tl.load(cs_base + pair * 2 + 1).to(tl.float32)
            y0_bf = (x0 * cos_v - x1 * sin_v).to(tl.bfloat16)
            y1_bf = (x0 * sin_v + x1 * cos_v).to(tl.bfloat16)
            if is_fp8_kv:
                kv_f = kv_n_bf16.to(tl.float32)
                y0_f = y0_bf.to(tl.float32)
                y1_f = y1_bf.to(tl.float32)
                head_amax = tl.max(tl.where(offs < tail_off, tl.abs(kv_f), 0.0), axis=0)
                tail_amax = tl.maximum(
                    tl.max(tl.abs(y0_f), axis=0),
                    tl.max(tl.abs(y1_f), axis=0),
                )
                sc = tl.maximum(tl.maximum(head_amax, tail_amax) * (1.0 / 448.0), 1.0e-12)
                inv_sc = 1.0 / sc
                tl.store(dst + offs, (kv_f * inv_sc).to(tl.float8e4nv))
                tl.store(dst + tail_off + pair * 2, (y0_f * inv_sc).to(tl.float8e4nv))
                tl.store(dst + tail_off + pair * 2 + 1, (y1_f * inv_sc).to(tl.float8e4nv))
                tl.store(arena_scale_ptr + slot_row, sc)
            else:
                tl.store(dst + offs, kv_n_bf16)
                tl.store(dst + tail_off + pair * 2, y0_bf)
                tl.store(dst + tail_off + pair * 2 + 1, y1_bf)
            r += stride_progs

    @triton.jit
    def _indexer_relu_wsum_bf16_kernel(
        raw_ptr,
        w_ptr,
        out_ptr,
        n_rows,
        n_c,
        n_c_blocks,
        out_row_off,
        n_heads: tl.constexpr,
        block_c: tl.constexpr,
        weight_scale: tl.constexpr,
    ):
        pid = tl.program_id(0)
        r = pid // n_c_blocks
        cb = pid % n_c_blocks
        if r >= n_rows:
            return
        c_offs = cb * block_c + tl.arange(0, block_c)
        c_mask = c_offs < n_c
        acc = tl.zeros((block_c,), dtype=tl.float32)
        row_base = r * n_heads * n_c
        w_base = r * n_heads
        for h in tl.static_range(0, n_heads):
            wh = tl.load(w_ptr + w_base + h).to(tl.float32) * weight_scale
            x = tl.load(raw_ptr + row_base + h * n_c + c_offs, mask=c_mask, other=0.0).to(
                tl.float32
            )
            acc += tl.maximum(x, 0.0) * wh
        tl.store(out_ptr + (out_row_off + r) * n_c + c_offs, acc, mask=c_mask)

    @triton.jit
    def _attn_sink_softmax_bf16_kernel(
        scores_ptr,
        valid_ptr,
        sink_ptr,
        out_ptr,
        n_rows,
        n_heads: tl.constexpr,
        k_seq,
        k_pad: tl.constexpr,
        sm_scale,
    ):
        r = tl.program_id(0)
        if r >= n_rows:
            return
        bw = r // n_heads
        h = r - bw * n_heads
        offs_k = tl.arange(0, k_pad)
        k_in = offs_k < k_seq
        v = tl.load(valid_ptr + bw * k_seq + offs_k, mask=k_in, other=0) != 0
        s = tl.load(scores_ptr + r * k_seq + offs_k, mask=k_in, other=0.0).to(tl.float32) * sm_scale
        s_masked = tl.where(v, s, -1.0e30)
        sink_val = tl.load(sink_ptr + h).to(tl.float32)
        row_max = tl.maximum(tl.max(s_masked, axis=0), sink_val)
        exp_s = tl.where(v, tl.exp(s_masked - row_max), 0.0)
        denom = tl.sum(exp_s, axis=0) + tl.exp(sink_val - row_max)
        probs = (exp_s * (1.0 / tl.maximum(denom, 1.0e-30))).to(tl.bfloat16)
        tl.store(out_ptr + r * k_seq + offs_k, probs, mask=k_in)

    @triton.jit
    def _attn_sink_softmax_8h_bf16_kernel(
        scores_ptr,
        valid_ptr,
        sink_ptr,
        out_ptr,
        n_tiles,
        stride_progs: tl.constexpr,
        tiles_per_bw: tl.constexpr,
        k_seq,
        k_pad: tl.constexpr,
        sm_scale,
    ):
        pid = tl.program_id(0)
        offs_k = tl.arange(0, k_pad)
        k_in = offs_k < k_seq
        h_local = tl.arange(0, 8)
        t = pid
        while t < n_tiles:
            bw = t // tiles_per_bw
            hb = (t - bw * tiles_per_bw) * 8
            h_idx = hb + h_local
            v_i8 = tl.load(valid_ptr + bw * k_seq + offs_k, mask=k_in, other=0)
            is_val = (k_in & (v_i8 != 0))[None, :]
            row_ptrs = (bw * (tiles_per_bw * 8) + h_idx[:, None]) * k_seq + offs_k[None, :]
            s = (
                tl.load(scores_ptr + row_ptrs, mask=k_in[None, :], other=0.0).to(tl.float32)
                * sm_scale
            )
            s_masked = tl.where(is_val, s, -1.0e30)
            sink_v = tl.load(sink_ptr + h_idx).to(tl.float32)[:, None]
            row_max = tl.maximum(tl.max(s_masked, axis=1)[:, None], sink_v)
            exp_s = tl.where(is_val, tl.exp(s_masked - row_max), 0.0)
            denom = tl.sum(exp_s, axis=1)[:, None] + tl.exp(sink_v - row_max)
            probs = (exp_s * (1.0 / tl.maximum(denom, 1.0e-30))).to(tl.bfloat16)
            tl.store(out_ptr + row_ptrs, probs, mask=k_in[None, :])
            t += stride_progs

    @triton.jit
    def _attn_sink_softmax_8h_2seg_bf16_kernel(
        scores_ptr,
        valid_ptr,
        sink_ptr,
        out_ptr,
        n_tiles,
        stride_progs: tl.constexpr,
        tiles_per_bw: tl.constexpr,
        k_seq,
        k_seg0: tl.constexpr,
        k_seg1: tl.constexpr,
        sm_scale,
    ):
        pid = tl.program_id(0)
        offs0 = tl.arange(0, k_seg0)
        offs1 = k_seg0 + tl.arange(0, k_seg1)
        in1 = offs1 < k_seq
        h_local = tl.arange(0, 8)
        t = pid
        while t < n_tiles:
            bw = t // tiles_per_bw
            hb = (t - bw * tiles_per_bw) * 8
            h_idx = hb + h_local
            v0 = tl.load(valid_ptr + bw * k_seq + offs0) != 0
            v1 = in1 & (tl.load(valid_ptr + bw * k_seq + offs1, mask=in1, other=0) != 0)
            base_r = (bw * (tiles_per_bw * 8) + h_idx[:, None]) * k_seq
            s0 = tl.load(scores_ptr + base_r + offs0[None, :]).to(tl.float32) * sm_scale
            s1 = (
                tl.load(scores_ptr + base_r + offs1[None, :], mask=in1[None, :], other=0.0).to(
                    tl.float32
                )
                * sm_scale
            )
            m0 = tl.where(v0[None, :], s0, -1.0e30)
            m1 = tl.where(v1[None, :], s1, -1.0e30)
            sink_v = tl.load(sink_ptr + h_idx).to(tl.float32)[:, None]
            rmax = tl.maximum(
                tl.maximum(tl.max(m0, axis=1)[:, None], tl.max(m1, axis=1)[:, None]),
                sink_v,
            )
            e0 = tl.where(v0[None, :], tl.exp(m0 - rmax), 0.0)
            e1 = tl.where(v1[None, :], tl.exp(m1 - rmax), 0.0)
            inv_d = 1.0 / tl.maximum(
                tl.sum(e0, axis=1)[:, None] + tl.sum(e1, axis=1)[:, None] + tl.exp(sink_v - rmax),
                1.0e-30,
            )
            tl.store(out_ptr + base_r + offs0[None, :], (e0 * inv_d).to(tl.bfloat16))
            tl.store(
                out_ptr + base_r + offs1[None, :],
                (e1 * inv_d).to(tl.bfloat16),
                mask=in1[None, :],
            )
            t += stride_progs

    @triton.jit
    def _inv_rope_64_inplace_kernel(
        out_ptr,
        cos_sin_ptr,
        pos_ptr,
        n_rh,
        n_heads: tl.constexpr,
        dim: tl.constexpr,
    ):
        rh = tl.program_id(0)
        if rh >= n_rh:
            return
        r = rh // n_heads
        p = tl.load(pos_ptr + r).to(tl.int64)
        p = tl.maximum(p, 0)
        pair = tl.arange(0, 32)
        cs_base = cos_sin_ptr + p * 64
        cos_v = tl.load(cs_base + pair * 2).to(tl.float32)
        sin_v = -tl.load(cs_base + pair * 2 + 1).to(tl.float32)
        tail = rh * dim + (dim - 64)
        x0 = tl.load(out_ptr + tail + pair * 2).to(tl.float32)
        x1 = tl.load(out_ptr + tail + pair * 2 + 1).to(tl.float32)
        y0 = x0 * cos_v - x1 * sin_v
        y1 = x0 * sin_v + x1 * cos_v
        tl.store(out_ptr + tail + pair * 2, y0.to(tl.bfloat16))
        tl.store(out_ptr + tail + pair * 2 + 1, y1.to(tl.bfloat16))
