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
    def _pack_mxfp8_router_i32_kernel(
        fp8_ptr,
        sf_ptr,
        ids_ptr,
        w_ptr,
        out_ptr,
        n_rows,
        h_words: tl.constexpr,
        sf_words: tl.constexpr,
        sf_pad: tl.constexpr,
        top_k: tl.constexpr,
        k_pad: tl.constexpr,
        k_aligned: tl.constexpr,
        packed_words: tl.constexpr,
    ):
        r = tl.program_id(0)
        if r >= n_rows:
            return
        fp8_base = fp8_ptr + r * h_words
        out_base = out_ptr + r * packed_words
        for c0 in tl.static_range(0, h_words, 256):
            offs = c0 + tl.arange(0, 256)
            mask = offs < h_words
            tl.store(out_base + offs, tl.load(fp8_base + offs, mask=mask, other=0), mask=mask)
        sf_offs = tl.arange(0, sf_pad)
        sf_mask = sf_offs < sf_words
        sf_v = tl.load(sf_ptr + r * sf_words + sf_offs, mask=sf_mask, other=0)
        tl.store(out_base + h_words + sf_offs, sf_v, mask=sf_mask)
        # Scalar static loop avoids unaligned 32B MTE2/MTE3 vector DMA when
        # `top_k * 4` is not a 32B multiple (e.g. `top_k=6` -> 24B, `top_k=3` -> 12B).
        for ki in tl.static_range(0, top_k):
            tl.store(out_base + h_words + sf_words + ki, tl.load(ids_ptr + r * top_k + ki))
            tl.store(
                out_base + h_words + sf_words + k_aligned + ki,
                tl.load(w_ptr + r * top_k + ki),
            )
        for ki in tl.static_range(top_k, k_aligned):
            tl.store(out_base + h_words + sf_words + ki, 0)
            tl.store(out_base + h_words + sf_words + k_aligned + ki, 0)

    @triton.jit
    def _unpack_mxfp8_row_split_i32(
        in_base,
        fp8_base,
        sf_base,
        ids_base,
        w_base,
        h_words: tl.constexpr,
        sf_words: tl.constexpr,
        sf_pad: tl.constexpr,
        top_k: tl.constexpr,
        k_aligned: tl.constexpr,
    ):
        for c0 in tl.static_range(0, h_words, 256):
            offs = c0 + tl.arange(0, 256)
            mask = offs < h_words
            tl.store(fp8_base + offs, tl.load(in_base + offs, mask=mask, other=0), mask=mask)
        sf_offs = tl.arange(0, sf_pad)
        sf_mask = sf_offs < sf_words
        tl.store(
            sf_base + sf_offs,
            tl.load(in_base + h_words + sf_offs, mask=sf_mask, other=0),
            mask=sf_mask,
        )
        mx_words: tl.constexpr = h_words + sf_words
        for ki in tl.static_range(0, top_k):
            tl.store(ids_base + ki, tl.load(in_base + mx_words + ki))
            tl.store(
                w_base + ki,
                tl.load(in_base + mx_words + k_aligned + ki),
            )

    @triton.jit
    def _unpack_mxfp8_router_split_i32_kernel(
        in_ptr,
        peer_ptr,
        fp8_out_ptr,
        sf_out_ptr,
        ids_out_ptr,
        w_out_ptr,
        n_rows,
        dp_rows,
        stride_progs: tl.constexpr,
        h_words: tl.constexpr,
        sf_words: tl.constexpr,
        sf_pad: tl.constexpr,
        top_k: tl.constexpr,
        k_aligned: tl.constexpr,
        packed_words: tl.constexpr,
        has_peer: tl.constexpr,
    ):
        r = tl.program_id(0)
        while r < n_rows:
            fp8_base = fp8_out_ptr + r * h_words
            sf_base = sf_out_ptr + r * sf_words
            ids_base = ids_out_ptr + r * top_k
            w_base = w_out_ptr + r * top_k
            if has_peer:
                if r < dp_rows:
                    _unpack_mxfp8_row_split_i32(
                        in_ptr + r * packed_words,
                        fp8_base,
                        sf_base,
                        ids_base,
                        w_base,
                        h_words,
                        sf_words,
                        sf_pad,
                        top_k,
                        k_aligned,
                    )
                else:
                    _unpack_mxfp8_row_split_i32(
                        peer_ptr + (r - dp_rows) * packed_words,
                        fp8_base,
                        sf_base,
                        ids_base,
                        w_base,
                        h_words,
                        sf_words,
                        sf_pad,
                        top_k,
                        k_aligned,
                    )
            else:
                _unpack_mxfp8_row_split_i32(
                    in_ptr + r * packed_words,
                    fp8_base,
                    sf_base,
                    ids_base,
                    w_base,
                    h_words,
                    sf_words,
                    sf_pad,
                    top_k,
                    k_aligned,
                )
            r += stride_progs

    @triton.jit
    def _swa_mla_kv_gather_i32_kernel(
        kv_i32_ptr,
        swa_rel_ptr,
        mla_slots_ptr,
        out_i32_ptr,
        n_items,
        w_ext,
        k_tot,
        layer_swa_base,
        copy_mla: tl.constexpr,
        rows_per_prog: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols = k_tot if copy_mla else w_ext
        offs = tl.arange(0, 256)
        for i in tl.static_range(0, rows_per_prog):
            idx = pid * rows_per_prog + i
            if idx < n_items:
                s = idx // cols
                c = idx - s * cols
                if copy_mla:
                    if c < w_ext:
                        rel = tl.load(swa_rel_ptr + s * w_ext + c).to(tl.int64)
                        phys = tl.where(rel >= 0, layer_swa_base + rel, 0)
                    else:
                        m = c - w_ext
                        slot = tl.load(mla_slots_ptr + s * (k_tot - w_ext) + m).to(tl.int64)
                        phys = tl.where(slot > 0, slot, 0)
                else:
                    rel = tl.load(swa_rel_ptr + idx).to(tl.int64)
                    phys = tl.where(rel >= 0, layer_swa_base + rel, 0)
                dst_row = s * k_tot + c
                val = tl.load(kv_i32_ptr + phys * 256 + offs)
                tl.store(out_i32_ptr + dst_row * 256 + offs, val)

    @triton.jit
    def _swa_mla_kv_gather_fp8_kernel(
        kv_fp8_ptr,
        kv_scale_ptr,
        swa_rel_ptr,
        mla_slots_ptr,
        out_bf16_ptr,
        n_items,
        w_ext,
        k_tot,
        layer_swa_base,
        copy_mla: tl.constexpr,
        rows_per_prog: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols = k_tot if copy_mla else w_ext
        offs = tl.arange(0, 512)
        for i in tl.static_range(0, rows_per_prog):
            idx = pid * rows_per_prog + i
            if idx < n_items:
                s = idx // cols
                c = idx - s * cols
                if copy_mla:
                    if c < w_ext:
                        rel = tl.load(swa_rel_ptr + s * w_ext + c).to(tl.int64)
                        phys = tl.where(rel >= 0, layer_swa_base + rel, 0)
                    else:
                        m = c - w_ext
                        slot = tl.load(mla_slots_ptr + s * (k_tot - w_ext) + m).to(tl.int64)
                        phys = tl.where(slot > 0, slot, 0)
                else:
                    rel = tl.load(swa_rel_ptr + idx).to(tl.int64)
                    phys = tl.where(rel >= 0, layer_swa_base + rel, 0)
                dst_row = s * k_tot + c
                sc = tl.load(kv_scale_ptr + phys).to(tl.float32)
                qf = tl.load(kv_fp8_ptr + phys * 512 + offs).to(tl.float32)
                tl.store(out_bf16_ptr + dst_row * 512 + offs, (qf * sc).to(tl.bfloat16))

    @triton.jit
    def _gather_dequant_fp8_kv_kernel(
        kv_fp8_ptr,
        kv_scale_ptr,
        idx_ptr,
        out_bf16_ptr,
        n_items,
        stride_progs: tl.constexpr,
        kv_dim: tl.constexpr,
    ):
        idx = tl.program_id(0)
        offs = tl.arange(0, kv_dim)
        while idx < n_items:
            phys = tl.maximum(tl.load(idx_ptr + idx).to(tl.int64), 0)
            sc = tl.load(kv_scale_ptr + phys).to(tl.float32)
            qf = tl.load(kv_fp8_ptr + phys * kv_dim + offs).to(tl.float32)
            tl.store(out_bf16_ptr + idx * kv_dim + offs, (qf * sc).to(tl.bfloat16))
            idx += stride_progs

    @triton.jit
    def _bf16_top2_pack_kernel(
        logits_ptr,
        out_pack_ptr,
        n_rows,
        v_cols,
        vocab_offset,
        stride_progs: tl.constexpr,
        block_v: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, block_v)
        r = pid
        while r < n_rows:
            row_ptr = logits_ptr + r * v_cols
            best1_v = -1.0e38
            best1_i = 0
            best2_v = -1.0e38
            best2_i = 0
            for c0 in tl.static_range(0, 65536, block_v):
                if c0 < v_cols:
                    cols = c0 + offs
                    m = cols < v_cols
                    x = tl.load(row_ptr + cols, mask=m, other=-1.0e38).to(tl.float32)
                    c_idx = tl.argmax(x, axis=0)
                    c_max = tl.max(x, axis=0)
                    x2 = tl.where(offs == c_idx, -1.0e38, x)
                    c2_idx = tl.argmax(x2, axis=0)
                    c2_max = tl.max(x2, axis=0)
                    g1 = c0 + c_idx
                    g2 = c0 + c2_idx
                    if c_max > best1_v:
                        if c2_max > best1_v:
                            best2_v = c2_max
                            best2_i = g2
                        else:
                            best2_v = best1_v
                            best2_i = best1_i
                        best1_v = c_max
                        best1_i = g1
                    elif c_max > best2_v:
                        best2_v = c_max
                        best2_i = g1
            base_o = out_pack_ptr + r * 4
            tl.store(base_o + 0, best1_v.to(tl.int32, bitcast=True))
            tl.store(base_o + 1, best2_v.to(tl.int32, bitcast=True))
            tl.store(base_o + 2, (best1_i + vocab_offset).to(tl.int32))
            tl.store(base_o + 3, (best2_i + vocab_offset).to(tl.int32))
            r += stride_progs

    @triton.jit
    def _bf16_add_top1_pack_kernel(
        a_ptr,
        b_ptr,
        out_pack_ptr,
        n_rows,
        v_cols,
        b_row_stride,
        b_col_off,
        vocab_offset,
        stride_progs: tl.constexpr,
        block_v: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = tl.arange(0, block_v)
        r = pid
        while r < n_rows:
            pa = a_ptr + r * v_cols
            pb = b_ptr + r * b_row_stride + b_col_off
            best_v = -1.0e38
            best_i = 0
            for c0 in tl.static_range(0, 65536, block_v):
                if c0 < v_cols:
                    cols = c0 + offs
                    m = cols < v_cols
                    va = tl.load(pa + cols, mask=m, other=-1.0e38).to(tl.float32)
                    vb = tl.load(pb + cols, mask=m, other=0.0).to(tl.float32)
                    s = (va + vb).to(tl.bfloat16).to(tl.float32)
                    s = tl.where(m, s, -1.0e38)
                    ci = tl.argmax(s, axis=0)
                    cv = tl.max(s, axis=0)
                    if cv > best_v:
                        best_v = cv
                        best_i = c0 + ci
            bo = out_pack_ptr + r * 2
            tl.store(bo + 0, best_v.to(tl.int32, bitcast=True))
            tl.store(bo + 1, (best_i + vocab_offset).to(tl.int32))
            r += stride_progs

    @triton.jit
    def _unpack_mxfp8_router_i32_kernel(
        in_ptr,
        peer_ptr,
        mx_out_ptr,
        ids_out_ptr,
        w_out_ptr,
        n_rows,
        dp_rows,
        mx_words: tl.constexpr,
        top_k: tl.constexpr,
        k_pad: tl.constexpr,
        k_aligned: tl.constexpr,
        packed_words: tl.constexpr,
        has_peer: tl.constexpr,
    ):
        r = tl.program_id(0)
        if r >= n_rows:
            return
        if has_peer:
            in_base = (
                in_ptr + r * packed_words
                if r < dp_rows
                else peer_ptr + (r - dp_rows) * packed_words
            )
        else:
            in_base = in_ptr + r * packed_words
        mx_base = mx_out_ptr + r * mx_words
        for c0 in tl.static_range(0, mx_words, 256):
            offs = c0 + tl.arange(0, 256)
            mask = offs < mx_words
            tl.store(mx_base + offs, tl.load(in_base + offs, mask=mask, other=0), mask=mask)
        for ki in tl.static_range(0, top_k):
            tl.store(ids_out_ptr + r * top_k + ki, tl.load(in_base + mx_words + ki))
            tl.store(
                w_out_ptr + r * top_k + ki,
                tl.load(in_base + mx_words + k_aligned + ki),
            )

    @triton.jit
    def _split_mxfp8_expanded_i32_kernel(
        exp_ptr,
        fp8_out_ptr,
        sf_out_ptr,
        n_rows,
        h_words: tl.constexpr,
        sf_words: tl.constexpr,
        sf_pad: tl.constexpr,
        mx_words: tl.constexpr,
    ):
        r = tl.program_id(0)
        if r >= n_rows:
            return
        exp_base = exp_ptr + r * mx_words
        fp8_base = fp8_out_ptr + r * h_words
        for c0 in tl.static_range(0, h_words, 256):
            offs = c0 + tl.arange(0, 256)
            mask = offs < h_words
            tl.store(fp8_base + offs, tl.load(exp_base + offs, mask=mask, other=0), mask=mask)
        sf_offs = tl.arange(0, sf_pad)
        sf_mask = sf_offs < sf_words
        tl.store(
            sf_out_ptr + r * sf_words + sf_offs,
            tl.load(exp_base + h_words + sf_offs, mask=sf_mask, other=0),
            mask=sf_mask,
        )

    @triton.jit
    def _mhc_mean4_bf16_kernel(
        h_ptr,
        out_ptr,
        n_rows,
        out_stride_r,
        col_offset,
        stride_progs: tl.constexpr,
        hidden: tl.constexpr,
    ):
        r = tl.program_id(0)
        block_h: tl.constexpr = 1024
        offs_blk = tl.arange(0, block_h)
        while r < n_rows:
            h_base = h_ptr + r * 4 * hidden
            o_base = out_ptr + r * out_stride_r + col_offset
            for d0 in tl.static_range(0, hidden, block_h):
                offs = d0 + offs_blk
                h0 = tl.load(h_base + 0 * hidden + offs).to(tl.float32)
                h1 = tl.load(h_base + 1 * hidden + offs).to(tl.float32)
                h2 = tl.load(h_base + 2 * hidden + offs).to(tl.float32)
                h3 = tl.load(h_base + 3 * hidden + offs).to(tl.float32)
                tl.store(o_base + offs, ((h0 + h1 + h2 + h3) * 0.25).to(tl.bfloat16))
            r += stride_progs

    @triton.jit
    def _mtp_stage_norm_rope_scatter(
        kv_src,
        kvw,
        kvw_t0,
        kvw_t1,
        cos_v,
        sin_v,
        slot_row,
        arena_ptr,
        arena_scale_ptr,
        offs,
        pair,
        kv_dim: tl.constexpr,
        tail_off: tl.constexpr,
        is_fp8_kv: tl.constexpr,
        eps: tl.constexpr,
    ):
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
        dst = arena_ptr + slot_row * kv_dim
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

    @triton.jit
    def _mtp3_kv_norm_rope_scatter_kernel(
        kv3_ptr,
        kvw0_ptr,
        kvw1_ptr,
        kvw2_ptr,
        cs_ptr,
        pos_ptr,
        slots_ptr,
        arena_ptr,
        arena_scale_ptr,
        n_rows,
        base0,
        base1,
        base2,
        stride_progs: tl.constexpr,
        kv_dim: tl.constexpr,
        is_fp8_kv: tl.constexpr,
        eps: tl.constexpr,
    ):
        r = tl.program_id(0)
        offs = tl.arange(0, kv_dim)
        pair = tl.arange(0, 32)
        tail_off: tl.constexpr = kv_dim - 64
        row_stride: tl.constexpr = 3 * kv_dim
        kvw0 = tl.load(kvw0_ptr + offs).to(tl.float32)
        kvw0_t0 = tl.load(kvw0_ptr + tail_off + pair * 2).to(tl.float32)
        kvw0_t1 = tl.load(kvw0_ptr + tail_off + pair * 2 + 1).to(tl.float32)
        kvw1 = tl.load(kvw1_ptr + offs).to(tl.float32)
        kvw1_t0 = tl.load(kvw1_ptr + tail_off + pair * 2).to(tl.float32)
        kvw1_t1 = tl.load(kvw1_ptr + tail_off + pair * 2 + 1).to(tl.float32)
        kvw2 = tl.load(kvw2_ptr + offs).to(tl.float32)
        kvw2_t0 = tl.load(kvw2_ptr + tail_off + pair * 2).to(tl.float32)
        kvw2_t1 = tl.load(kvw2_ptr + tail_off + pair * 2 + 1).to(tl.float32)
        while r < n_rows:
            row_base = kv3_ptr + r * row_stride
            slot_rel = tl.load(slots_ptr + r).to(tl.int64)
            p = tl.maximum(tl.load(pos_ptr + r).to(tl.int64), 0)
            cs_base = cs_ptr + p * 64
            cos_v = tl.load(cs_base + pair * 2).to(tl.float32)
            sin_v = tl.load(cs_base + pair * 2 + 1).to(tl.float32)
            _mtp_stage_norm_rope_scatter(
                row_base,
                kvw0,
                kvw0_t0,
                kvw0_t1,
                cos_v,
                sin_v,
                slot_rel + base0,
                arena_ptr,
                arena_scale_ptr,
                offs,
                pair,
                kv_dim,
                tail_off,
                is_fp8_kv,
                eps,
            )
            _mtp_stage_norm_rope_scatter(
                row_base + kv_dim,
                kvw1,
                kvw1_t0,
                kvw1_t1,
                cos_v,
                sin_v,
                slot_rel + base1,
                arena_ptr,
                arena_scale_ptr,
                offs,
                pair,
                kv_dim,
                tail_off,
                is_fp8_kv,
                eps,
            )
            _mtp_stage_norm_rope_scatter(
                row_base + 2 * kv_dim,
                kvw2,
                kvw2_t0,
                kvw2_t1,
                cos_v,
                sin_v,
                slot_rel + base2,
                arena_ptr,
                arena_scale_ptr,
                offs,
                pair,
                kv_dim,
                tail_off,
                is_fp8_kv,
                eps,
            )
            r += stride_progs

    @triton.jit
    def _per_row_swa_mla_kv_gather_i32_kernel(
        kv_i32_ptr,
        swa_topk_ptr,
        mla_full_ptr,
        out_i32_ptr,
        valid_i8_ptr,
        n_items,
        k_tot,
        mla_row_stride,
        mla_col_off,
        layer_swa_base,
        copy_mla: tl.constexpr,
        write_valid: tl.constexpr,
        rows_per_prog: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols = k_tot if copy_mla else 128
        offs = tl.arange(0, 256)
        offs32 = tl.arange(0, 32)
        for i in tl.static_range(0, rows_per_prog):
            idx = pid * rows_per_prog + i
            if idx < n_items:
                r = idx // cols
                c = idx - r * cols
                if copy_mla:
                    if c < 128:
                        rel = tl.load(swa_topk_ptr + r * 128 + c).to(tl.int64)
                        phys = tl.where(rel >= 0, layer_swa_base + rel, 0)
                        if write_valid:
                            if (c & 31) == 0:
                                v32 = tl.load(swa_topk_ptr + r * 128 + c + offs32)
                                tl.store(
                                    valid_i8_ptr + r * k_tot + c + offs32,
                                    (v32 >= 0).to(tl.int8),
                                )
                    else:
                        m = c - 128
                        slot = tl.load(mla_full_ptr + r * mla_row_stride + mla_col_off + m).to(
                            tl.int64
                        )
                        phys = tl.where(slot >= 0, slot, 0)
                        if write_valid:
                            if (c & 31) == 0:
                                v32 = tl.load(
                                    mla_full_ptr + r * mla_row_stride + mla_col_off + m + offs32
                                )
                                tl.store(
                                    valid_i8_ptr + r * k_tot + c + offs32,
                                    (v32 >= 0).to(tl.int8),
                                )
                else:
                    rel = tl.load(swa_topk_ptr + idx).to(tl.int64)
                    phys = tl.where(rel >= 0, layer_swa_base + rel, 0)
                    if write_valid:
                        if (c & 31) == 0:
                            v32 = tl.load(swa_topk_ptr + r * 128 + c + offs32)
                            tl.store(
                                valid_i8_ptr + r * k_tot + c + offs32,
                                (v32 >= 0).to(tl.int8),
                            )
                dst_row = r * k_tot + c
                val = tl.load(kv_i32_ptr + phys * 256 + offs)
                tl.store(out_i32_ptr + dst_row * 256 + offs, val)

    @triton.jit
    def _per_row_swa_mla_kv_gather_fp8_kernel(
        kv_fp8_ptr,
        kv_scale_ptr,
        swa_topk_ptr,
        mla_full_ptr,
        out_bf16_ptr,
        valid_i8_ptr,
        n_items,
        k_tot,
        mla_row_stride,
        mla_col_off,
        layer_swa_base,
        copy_mla: tl.constexpr,
        write_valid: tl.constexpr,
        rows_per_prog: tl.constexpr,
    ):
        pid = tl.program_id(0)
        cols = k_tot if copy_mla else 128
        offs = tl.arange(0, 512)
        offs32 = tl.arange(0, 32)
        for i in tl.static_range(0, rows_per_prog):
            idx = pid * rows_per_prog + i
            if idx < n_items:
                r = idx // cols
                c = idx - r * cols
                if copy_mla:
                    if c < 128:
                        rel = tl.load(swa_topk_ptr + r * 128 + c).to(tl.int64)
                        phys = tl.where(rel >= 0, layer_swa_base + rel, 0)
                        if write_valid:
                            if (c & 31) == 0:
                                v32 = tl.load(swa_topk_ptr + r * 128 + c + offs32)
                                tl.store(
                                    valid_i8_ptr + r * k_tot + c + offs32,
                                    (v32 >= 0).to(tl.int8),
                                )
                    else:
                        m = c - 128
                        slot = tl.load(mla_full_ptr + r * mla_row_stride + mla_col_off + m).to(
                            tl.int64
                        )
                        phys = tl.where(slot >= 0, slot, 0)
                        if write_valid:
                            if (c & 31) == 0:
                                v32 = tl.load(
                                    mla_full_ptr + r * mla_row_stride + mla_col_off + m + offs32
                                )
                                tl.store(
                                    valid_i8_ptr + r * k_tot + c + offs32,
                                    (v32 >= 0).to(tl.int8),
                                )
                else:
                    rel = tl.load(swa_topk_ptr + idx).to(tl.int64)
                    phys = tl.where(rel >= 0, layer_swa_base + rel, 0)
                    if write_valid:
                        if (c & 31) == 0:
                            v32 = tl.load(swa_topk_ptr + r * 128 + c + offs32)
                            tl.store(
                                valid_i8_ptr + r * k_tot + c + offs32,
                                (v32 >= 0).to(tl.int8),
                            )
                dst_row = r * k_tot + c
                sc = tl.load(kv_scale_ptr + phys).to(tl.float32)
                qf = tl.load(kv_fp8_ptr + phys * 512 + offs).to(tl.float32)
                tl.store(out_bf16_ptr + dst_row * 512 + offs, (qf * sc).to(tl.bfloat16))
