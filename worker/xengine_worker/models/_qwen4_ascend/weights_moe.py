# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Weight loading, MoE sublayer, Hyper-Connection mixing, and APC planning for Qwen4AscendStepRunner."""

from __future__ import annotations

import numpy as np
import torch
from xengine_worker.kernels_ascend.dsv41_ascend_ops import dense_bf16_gemm
from xengine_worker.kernels_ascend.qwen4_ascend_ops import (
    cast_weight_nz,
    qwen4_moe_bf16_grouped_matmul,
    qwen4_moe_w8a8_grouped_matmul,
)
from xengine_worker.models._qwen4_common import (
    align_qwen4_hc_down_rows,
    plan_qwen4_apc_gdn_segment_chunks,
    plan_qwen4_apc_gdn_wy_padded_chunks,
)
from xengine_worker.models._qwen4_ascend_weights import (
    _ApcStepPlan as _ApcStepPlan,
    _GdnWeights as _GdnWeights,
    _HcWeights as _HcWeights,
    _MoeWeights as _MoeWeights,
    _PleWeights as _PleWeights,
    _QsaWeights as _QsaWeights,
    _Qwen4LayerWeights as _Qwen4LayerWeights,
    _pad_rows_align as _pad_rows_align,
    load_qwen4_ascend_moe_weights,
)

from xengine_worker.models._qwen4_ascend.init_alloc import _Qwen4InitAllocMixin

class _Qwen4WeightsMoeMixin(_Qwen4InitAllocMixin):
    def _load_hc_weights(self, prefix: str, *, has_inject: bool) -> _HcWeights:
        rd = self._reader
        dev = self.device
        nz = self.use_nz_weights
        norm_w = rd.get(f"{prefix}hc_norm.weight", dev)
        w_down = rd.get(f"{prefix}input_mix_weight_down.weight", dev)
        if has_inject:
            w_inj = rd.get(f"{prefix}block_inject_weight.weight", dev)
            w_down = _pad_rows_align(torch.cat([w_down, w_inj], dim=0), 32)
        w_down_t = cast_weight_nz(w_down.contiguous(), enable=nz).t()
        w_up_t = cast_weight_nz(
            rd.get(f"{prefix}input_mix_weight_up.weight", dev).transpose(0, 1).contiguous(),
            enable=nz,
        )
        return _HcWeights(
            norm_w=norm_w, w_down_t=w_down_t, w_up_t=w_up_t, has_inject=has_inject
        )

    def _load_moe_weights(self, prefix: str) -> _MoeWeights:
        return load_qwen4_ascend_moe_weights(self, prefix)

    def _load_linear_bf16(
        self,
        proj_prefix: str,
        *,
        row_slice: slice | None = None,
        col_slice: slice | None = None,
    ) -> torch.Tensor:
        """Load linear weight `[N, K]` as BF16, dequantizing ModelSlim `W8A8_DYNAMIC` if present."""
        rd = self._reader
        w = rd.get_cpu(f"{proj_prefix}.weight")
        if row_slice is not None:
            w = w[row_slice]
        if col_slice is not None:
            w = w[:, col_slice]
        sc_key = f"{proj_prefix}.weight_scale"
        if not rd.has(sc_key):
            return w.to(torch.bfloat16)
        sc = rd.get_cpu(sc_key).to(torch.float32)
        if sc.ndim == 1:
            sc = sc.unsqueeze(-1)
        if row_slice is not None:
            sc = sc[row_slice]
        wf = w.to(torch.float32)
        off_key = f"{proj_prefix}.weight_offset"
        if rd.has(off_key):
            off = rd.get_cpu(off_key).to(torch.float32)
            if off.ndim == 1:
                off = off.unsqueeze(-1)
            if row_slice is not None:
                off = off[row_slice]
            wf = wf - off
        return (wf * sc).to(torch.bfloat16)

    def _load_qsa_weights(self, prefix: str, *, qsa_idx: int) -> _QsaWeights:
        rd = self._reader
        dev = self.device
        nz = self.use_nz_weights
        q_lo = self.rank * self.n_q_local * 2 * self.cfg.head_dim
        q_hi = q_lo + self.n_q_local * 2 * self.cfg.head_dim
        kv_lo = self.kv_head_idx * self.cfg.head_dim
        kv_hi = kv_lo + self.n_kv_local * self.cfg.head_dim
        o_lo = self.rank * self.q_out_local_dim
        o_hi = o_lo + self.q_out_local_dim

        wq = self._load_linear_bf16(f"{prefix}q_proj", row_slice=slice(q_lo, q_hi))
        wk = self._load_linear_bf16(f"{prefix}k_proj", row_slice=slice(kv_lo, kv_hi))
        wv = self._load_linear_bf16(f"{prefix}v_proj", row_slice=slice(kv_lo, kv_hi))
        w_idx = self._load_linear_bf16(f"{prefix}indexer.index_qk_proj")
        w_qkv_idx = torch.cat([wq, wk, wv, w_idx], dim=0).to(dev).contiguous()
        w_qkv_idx_t = cast_weight_nz(w_qkv_idx.transpose(0, 1).contiguous(), enable=nz)

        wo = (
            self._load_linear_bf16(f"{prefix}o_proj", col_slice=slice(o_lo, o_hi))
            .to(dev)
            .contiguous()
        )
        w_o_t = cast_weight_nz(wo.transpose(0, 1).contiguous(), enable=nz)

        return _QsaWeights(
            qsa_idx=qsa_idx,
            w_qkv_idx_t=w_qkv_idx_t,
            q_norm_w=rd.get(f"{prefix}q_norm.weight", dev),
            k_norm_w=rd.get(f"{prefix}k_norm.weight", dev),
            idx_q_norm_w=rd.get(f"{prefix}indexer.q_layernorm.weight", dev),
            idx_k_norm_w=rd.get(f"{prefix}indexer.k_layernorm.weight", dev),
            w_o_t=w_o_t,
        )

    def _load_qsa_moe_layer(self, prefix: str, *, qsa_idx: int) -> _Qwen4LayerWeights:
        return _Qwen4LayerWeights(
            layer_idx=0,
            is_qsa=True,
            attn_hc=self._load_hc_weights(f"{prefix}attn_hyper_connection.", has_inject=True),
            mlp_hc=self._load_hc_weights(f"{prefix}mlp_hyper_connection.", has_inject=True),
            gdn=None,
            qsa=self._load_qsa_weights(f"{prefix}self_attn.", qsa_idx=qsa_idx),
            moe=self._load_moe_weights(f"{prefix}mlp."),
        )

    def _load_gdn_weights(self, prefix: str, *, gdn_idx: int) -> _GdnWeights:
        rd = self._reader
        dev = self.device
        nz = self.use_nz_weights
        dk = self.cfg.linear_key_head_dim
        dv = self.cfg.linear_value_head_dim
        k_tot = self.cfg.linear_num_key_heads * dk
        q_lo = self.rank * self.n_k_local * dk
        q_hi = q_lo + self.n_k_local * dk
        v_lo = self.rank * self.n_v_local * dv
        v_hi = v_lo + self.n_v_local * dv
        vh_lo = self.rank * self.n_v_local
        vh_hi = vh_lo + self.n_v_local

        w_qkv_full = rd.get_cpu(f"{prefix}in_proj_qkv.weight").to(torch.bfloat16)
        wq = w_qkv_full[q_lo:q_hi]
        wk = w_qkv_full[k_tot + q_lo : k_tot + q_hi]
        wv = w_qkv_full[2 * k_tot + v_lo : 2 * k_tot + v_hi]
        wz = rd.get_cpu(f"{prefix}in_proj_z.weight")[v_lo:v_hi].to(torch.bfloat16)
        wb = rd.get_cpu(f"{prefix}in_proj_b.weight")[vh_lo:vh_hi].to(torch.bfloat16)
        wa = rd.get_cpu(f"{prefix}in_proj_a.weight")[vh_lo:vh_hi].to(torch.bfloat16)
        w_qkvzba = _pad_rows_align(
            torch.cat([wq, wk, wv, wz, wb, wa], dim=0), 32
        ).to(dev).contiguous()
        w_qkvzba_t = cast_weight_nz(w_qkvzba.transpose(0, 1).contiguous(), enable=nz)

        cw_full = rd.get_cpu(f"{prefix}conv1d.weight").squeeze(1).to(torch.bfloat16)
        cw = torch.cat(
            [
                cw_full[q_lo:q_hi],
                cw_full[k_tot + q_lo : k_tot + q_hi],
                cw_full[2 * k_tot + v_lo : 2 * k_tot + v_hi],
            ],
            dim=0,
        )
        # Transpose to [4, conv_dim] for 100% contiguous DMA loads in Ascend C!
        conv_w = cw.transpose(0, 1).contiguous().to(dev)

        a_log = rd.get_cpu(f"{prefix}A_log")[vh_lo:vh_hi].to(torch.float32).to(dev).contiguous()
        dt_bias = rd.get_cpu(f"{prefix}dt_bias")[vh_lo:vh_hi].to(torch.float32).to(dev).contiguous()
        norm_w = rd.get_cpu(f"{prefix}norm.weight").to(torch.float32).to(dev).contiguous()
        w_out = (
            rd.get_cpu(f"{prefix}out_proj.weight")[:, v_lo:v_hi]
            .to(torch.bfloat16)
            .to(dev)
            .contiguous()
        )
        w_out_t = cast_weight_nz(w_out.transpose(0, 1).contiguous(), enable=nz)

        return _GdnWeights(
            gdn_idx=gdn_idx,
            w_qkvzba_t=w_qkvzba_t,
            conv_w=conv_w,
            a_log=a_log,
            dt_bias=dt_bias,
            norm_w=norm_w,
            w_out_t=w_out_t,
        )

    def _load_ple_weights(self, prefix: str) -> _PleWeights:
        rd = self._reader
        dev = self.device
        nz = self.use_nz_weights
        parts = self.cfg.split_ngram_parts
        per_rank = parts // self.world_size
        s_beg = self.rank * per_rank
        s_end = parts if self.rank == self.world_size - 1 else s_beg + per_rank

        row_cursor = 0
        row_start = 0
        shard_tensors: list[torch.Tensor] = []
        for s_idx in range(parts):
            key = f"{prefix}ple_embedding.ngram_embedding.shard_{s_idx}.weight"
            sl = rd.get_slice(key)
            n_rows = int(sl.get_shape()[0])
            if s_idx == s_beg:
                row_start = row_cursor
            if s_beg <= s_idx < s_end:
                shard_tensors.append(rd.get_cpu(key).to(torch.bfloat16))
            row_cursor += n_rows
        ngram_shard = torch.cat(shard_tensors, dim=0).to(dev).contiguous()
        row_end = row_start + int(ngram_shard.shape[0])

        layer_mult = (
            rd.get_cpu(f"{prefix}ple_embedding.layer_multipliers")
            .to(torch.int64)
            .to(dev)
            .contiguous()
        )
        vocab_sizes = (
            rd.get_cpu(f"{prefix}ple_embedding.ngram_heads_vocab_sizes")
            .to(torch.int64)
            .to(dev)
            .contiguous()
        )
        offsets = (
            rd.get_cpu(f"{prefix}ple_embedding.ngram_heads_offsets")
            .to(torch.int64)
            .to(dev)
            .contiguous()
        )
        wk = rd.get_cpu(f"{prefix}key_proj.weight").to(torch.bfloat16)
        wv = rd.get_cpu(f"{prefix}value_proj.weight").to(torch.bfloat16)
        w_kv_t = cast_weight_nz(
            torch.cat([wk, wv], dim=0).transpose(0, 1).contiguous().to(dev), enable=nz
        )
        conv_w = (
            rd.get_cpu(f"{prefix}conv1d.weight")
            .squeeze(1)
            .to(torch.bfloat16)
            .transpose(0, 1)
            .contiguous()
            .to(dev)
        )
        return _PleWeights(
            ngram_shard=ngram_shard,
            row_start=row_start,
            row_end=row_end,
            layer_mult=layer_mult,
            vocab_sizes=vocab_sizes,
            offsets=offsets,
            w_kv_t=w_kv_t,
            norm_key_w=rd.get(f"{prefix}norm_key.weight", dev),
            norm_query_w=rd.get(f"{prefix}norm_query.weight", dev),
            norm_conv_w=rd.get(f"{prefix}norm_conv.weight", dev),
            conv_w=conv_w,
        )

    def _load_backbone_weights(self) -> None:
        rd = self._reader
        pfx = self._pfx
        dev = self.device
        nz = self.use_nz_weights

        self.embed_w = rd.get(f"{pfx}embed_tokens.weight", dev)
        lm_key = "lm_head.weight" if rd.has("lm_head.weight") else f"{pfx}lm_head.weight"
        v_lo = self.rank * self.vocab_per_rank
        v_hi = v_lo + self.vocab_per_rank
        lm_slice = rd.get_slice(lm_key)[v_lo:v_hi].to(torch.bfloat16).to(dev).contiguous()
        self._lm_head_w_raw: torch.Tensor | None = lm_slice
        self.lm_head_w_t = cast_weight_nz(lm_slice.transpose(0, 1).contiguous(), enable=nz)
        self.final_hc = self._load_hc_weights(f"{pfx}hyper_connection_mixer.", has_inject=False)

        self.ple: _PleWeights | None = None
        self.layers: list[_Qwen4LayerWeights] = []
        gdn_count = 0
        qsa_count = 0
        for i in range(self.cfg.num_hidden_layers):
            lp = f"{pfx}layers.{i}."
            if i == self.cfg.ple_layer_idx and rd.has(f"{lp}ple.key_proj.weight"):
                self.ple = self._load_ple_weights(f"{lp}ple.")
            attn_hc = self._load_hc_weights(f"{lp}attn_hyper_connection.", has_inject=True)
            mlp_hc = self._load_hc_weights(f"{lp}mlp_hyper_connection.", has_inject=True)
            is_qsa = self.cfg.layer_types[i] == "full_attention"
            if is_qsa:
                qsa_w = self._load_qsa_weights(f"{lp}self_attn.", qsa_idx=qsa_count)
                gdn_w = None
                qsa_count += 1
            else:
                gdn_w = self._load_gdn_weights(f"{lp}linear_attn.", gdn_idx=gdn_count)
                qsa_w = None
                gdn_count += 1
            moe_w = self._load_moe_weights(f"{lp}mlp.")
            self.layers.append(
                _Qwen4LayerWeights(
                    layer_idx=i,
                    is_qsa=is_qsa,
                    attn_hc=attn_hc,
                    mlp_hc=mlp_hc,
                    gdn=gdn_w,
                    qsa=qsa_w,
                    moe=moe_w,
                )
            )
        self.num_gdn_layers = gdn_count
        self.num_qsa_layers = qsa_count

    def _run_moe_sublayer(
        self,
        mx: torch.Tensor,
        moe: _MoeWeights,
        *,
        rows: int,
        in_sp: bool,
        rows_pad: int,
        local_rows: int,
        fuse_hyper: torch.Tensor | None = None,
        fuse_inj: torch.Tensor | None = None,
        fuse_next_w: torch.Tensor | None = None,
        fuse_next_h_norm: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        ops = self.ops
        comm = self.comm

        def _finish_sp_moe(rs_in: torch.Tensor) -> torch.Tensor | None:
            if (
                fuse_hyper is not None
                and fuse_inj is not None
                and rs_in.is_contiguous()
                and fuse_hyper.is_contiguous()
                and fuse_inj.is_contiguous()
                and (fuse_next_h_norm is None or fuse_next_h_norm.is_contiguous())
            ):
                rs_ptrs, rs_ep = self._resolve_p2p_rs_hc_mc_handles(local_rows)
                if rs_ptrs is not None and rs_ep is not None:
                    ops.p2p_rs_hc_combine_rmsnorm_mc(
                        rs_in,
                        rs_ptrs,
                        rs_ep,
                        fuse_hyper,
                        fuse_inj,
                        next_w=fuse_next_w,
                        next_h_norm=fuse_next_h_norm,
                        rank=self.rank,
                        world_size=self.world_size,
                        eps=self.eps,
                    )
                    return None
            return comm.reduce_scatter_bf16(rs_in, output=self.sp_rs_buf[:local_rows])

        def _finish_ar_moe(ar_in: torch.Tensor) -> torch.Tensor | None:
            p2p_ptrs, p2p_ep = self._resolve_p2p_ar_handles(rows, is_moe=True)
            if (
                ops.has_p2p_ar_hc_combine_rmsnorm
                and p2p_ptrs is not None
                and p2p_ep is not None
                and fuse_hyper is not None
                and fuse_inj is not None
                and ar_in.is_contiguous()
                and fuse_hyper.is_contiguous()
                and fuse_inj.is_contiguous()
                and (fuse_next_h_norm is None or fuse_next_h_norm.is_contiguous())
            ):
                ops.p2p_ar_hc_combine_rmsnorm(
                    ar_in,
                    p2p_ptrs,
                    p2p_ep,
                    fuse_hyper,
                    fuse_inj,
                    next_w=fuse_next_w,
                    next_h_norm=fuse_next_h_norm,
                    rank=self.rank,
                    world_size=self.world_size,
                    eps=self.eps,
                )
                return None
            return comm.all_reduce_bf16(
                ar_in,
                output=self.ar_out_buf[:rows],
                prefer_p2p=p2p_ptrs is not None,
            )

        rs_dim = int(moe.w_router_shared_t.shape[1])
        rs_need = rows * rs_dim
        rs_out = (
            self.moe_rs_buf.view(-1)[:rs_need].view(rows, rs_dim)
            if rs_need <= self.moe_rs_buf.numel()
            else None
        )
        rs = dense_bf16_gemm(mx, moe.w_router_shared_t, out=rs_out)
        tw = self.moe_topk_w[:rows]
        tid = self.moe_topk_ids[:rows]
        sg = self.moe_shared_gate[:rows]
        sa = self.moe_shared_act[:rows]
        ops.router_softmax_topk8_shared(
            rs,
            tw,
            tid,
            sg,
            sa,
            num_experts=self.cfg.num_experts,
            top_k=self.cfg.num_experts_per_tok,
        )
        sh_out = self.attn_partial_buf[:rows] if rows <= self.attn_partial_buf.shape[0] else None
        shared_partial = dense_bf16_gemm(sa, moe.w_shared_down_t, out=sh_out)

        if (
            self.use_mix_w8a8_moe
            and self.mix_moe_ws is not None
            and moe.w13_nz is not None
            and moe.w13_sc is not None
            and moe.w2_nz is not None
            and moe.w2_sc is not None
        ):
            ws = self.mix_moe_ws
            if not in_sp and rows <= ws.max_tokens:
                p2p_ptrs, p2p_ep = self._resolve_p2p_ar_handles(rows, is_moe=True)
                if p2p_ptrs is not None and p2p_ep is not None:
                    do_fuse = (
                        fuse_hyper is not None
                        and fuse_inj is not None
                        and fuse_hyper.is_contiguous()
                        and fuse_inj.is_contiguous()
                        and (fuse_next_h_norm is None or fuse_next_h_norm.is_contiguous())
                    )
                    out = ops.mix_w8a8_moe(
                        mx,
                        tid,
                        tw,
                        moe.w13_nz,
                        moe.w13_sc,
                        moe.w2_nz,
                        moe.w2_sc,
                        ws,
                        self.ar_out_buf[:rows],
                        rank=self.rank,
                        world_size=self.world_size,
                        e_lo=self.e_lo,
                        e_loc=self.e_per_rank,
                        top_k=self.cfg.num_experts_per_tok,
                        shared_partial=shared_partial,
                        shared_gate=sg,
                        peer_ptrs=p2p_ptrs,
                        epoch=p2p_ep,
                        hyper=fuse_hyper if do_fuse else None,
                        inj=fuse_inj if do_fuse else None,
                        next_w=fuse_next_w if do_fuse else None,
                        next_h_norm=fuse_next_h_norm if do_fuse else None,
                        eps=self.eps,
                    )
                    return None if do_fuse else out
                moe_partial = ops.mix_w8a8_moe(
                    mx,
                    tid,
                    tw,
                    moe.w13_nz,
                    moe.w13_sc,
                    moe.w2_nz,
                    moe.w2_sc,
                    ws,
                    self.moe_partial_buf[:rows],
                    rank=self.rank,
                    world_size=self.world_size,
                    e_lo=self.e_lo,
                    e_loc=self.e_per_rank,
                    top_k=self.cfg.num_experts_per_tok,
                    shared_partial=shared_partial,
                    shared_gate=sg,
                )
                return comm.all_reduce_bf16(moe_partial, output=None, prefer_p2p=False)

            # Hybrid prefill fast path: single-launch W8A8 Cube GMM for rows > 256 (2.8x faster than chunked MIX)
            if (
                rows > ws.max_tokens
                and moe.w13_gmm_i8 is not None
                and moe.w13_gmm_sc_bf16 is not None
                and moe.w2_gmm_i8 is not None
                and moe.w2_gmm_sc_bf16 is not None
            ):
                dst_rows = rows_pad if in_sp else rows
                out_buf = (
                    self.moe_partial_buf[:dst_rows]
                    if dst_rows <= self.moe_partial_buf.shape[0]
                    else None
                )
                moe_partial = qwen4_moe_w8a8_grouped_matmul(
                    mx,
                    tid,
                    tw,
                    moe.w13_gmm_i8,
                    moe.w13_gmm_sc_bf16,
                    moe.w13_sc,
                    moe.w2_gmm_i8,
                    moe.w2_gmm_sc_bf16,
                    self.moe_zero_row,
                    num_experts=self.cfg.num_experts,
                    e_lo=self.e_lo,
                    e_hi=self.e_hi,
                    ops=ops,
                    shared_partial=shared_partial,
                    shared_gate=sg,
                    out=out_buf,
                )
                if in_sp:
                    if moe_partial.shape[0] < rows_pad:
                        self.sp_ag_buf[:rows].copy_(moe_partial)
                        self.sp_ag_buf[rows:rows_pad].zero_()
                        return _finish_sp_moe(self.sp_ag_buf[:rows_pad])
                    return _finish_sp_moe(moe_partial)
                return _finish_ar_moe(moe_partial)

            # Chunked MIX W8A8 MoE fallback (SP-HC with rows <= 256, TP=2, or no_aclnn=True)
            dst_full = self.moe_partial_buf[:rows_pad] if in_sp else self.moe_partial_buf[:rows]
            for t0 in range(0, rows, ws.max_tokens):
                t1 = min(rows, t0 + ws.max_tokens)
                ops.mix_w8a8_moe(
                    mx[t0:t1],
                    tid[t0:t1],
                    tw[t0:t1],
                    moe.w13_nz,
                    moe.w13_sc,
                    moe.w2_nz,
                    moe.w2_sc,
                    ws,
                    dst_full[t0:t1],
                    rank=self.rank,
                    world_size=self.world_size,
                    e_lo=self.e_lo,
                    e_loc=self.e_per_rank,
                    top_k=self.cfg.num_experts_per_tok,
                    shared_partial=shared_partial[t0:t1],
                    shared_gate=sg[t0:t1],
                )
            if in_sp:
                if rows_pad > rows:
                    dst_full[rows:rows_pad].zero_()
                return _finish_sp_moe(dst_full)
            return _finish_ar_moe(dst_full)

        if (
            self.use_w8a8_gmm_moe
            and moe.w13_gmm_i8 is not None
            and moe.w13_gmm_sc_bf16 is not None
            and moe.w13_sc is not None
            and moe.w2_gmm_i8 is not None
            and moe.w2_gmm_sc_bf16 is not None
        ):
            dst_rows = rows_pad if in_sp else rows
            out_buf = (
                self.moe_partial_buf[:dst_rows]
                if dst_rows <= self.moe_partial_buf.shape[0]
                else None
            )
            moe_partial = qwen4_moe_w8a8_grouped_matmul(
                mx,
                tid,
                tw,
                moe.w13_gmm_i8,
                moe.w13_gmm_sc_bf16,
                moe.w13_sc,
                moe.w2_gmm_i8,
                moe.w2_gmm_sc_bf16,
                self.moe_zero_row,
                num_experts=self.cfg.num_experts,
                e_lo=self.e_lo,
                e_hi=self.e_hi,
                ops=ops,
                shared_partial=shared_partial,
                shared_gate=sg,
                out=out_buf,
            )
            if in_sp:
                if moe_partial.shape[0] < rows_pad:
                    self.sp_ag_buf[:rows].copy_(moe_partial)
                    self.sp_ag_buf[rows:rows_pad].zero_()
                    return _finish_sp_moe(self.sp_ag_buf[:rows_pad])
                return _finish_sp_moe(moe_partial)
            return _finish_ar_moe(moe_partial)

        assert moe.w_experts_gu_t is not None and moe.w_experts_down_t is not None
        dst_rows = rows_pad if in_sp else rows
        out_buf = (
            self.moe_partial_buf[:dst_rows]
            if dst_rows <= self.moe_partial_buf.shape[0]
            else None
        )
        moe_partial = qwen4_moe_bf16_grouped_matmul(
            mx,
            tid,
            tw,
            moe.w_experts_gu_t,
            moe.w_experts_down_t,
            self.moe_zero_row,
            num_experts=self.cfg.num_experts,
            e_lo=self.e_lo,
            e_hi=self.e_hi,
            ops=ops,
            shared_partial=shared_partial,
            shared_gate=sg,
            out=out_buf,
        )
        if in_sp:
            if moe_partial.shape[0] < rows_pad:
                self.sp_ag_buf[:rows].copy_(moe_partial)
                self.sp_ag_buf[rows:rows_pad].zero_()
                return _finish_sp_moe(self.sp_ag_buf[:rows_pad])
            return _finish_sp_moe(moe_partial)
        return _finish_ar_moe(moe_partial)

    def _hc_pre_mix(
        self, h_norm: torch.Tensor, hc: _HcWeights
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        rows = int(h_norm.shape[0])
        down_dim = int(hc.w_down_t.shape[1])
        rows_gemm = rows
        h_in = h_norm
        if h_norm.data_ptr() == self.hc_norm_buf.data_ptr():
            rows_gemm = align_qwen4_hc_down_rows(
                rows,
                has_inject=hc.has_inject,
                capacity=min(self.hc_norm_buf.shape[0], self.hc_down_buf.shape[0]),
            )
            if rows_gemm > rows:
                h_in = self.hc_norm_buf[:rows_gemm]
        down_need = rows_gemm * down_dim
        down_out = (
            self.hc_down_buf.view(-1)[:down_need].view(rows_gemm, down_dim)
            if down_need <= self.hc_down_buf.numel()
            else None
        )
        down_inj = dense_bf16_gemm(h_in, hc.w_down_t, out=down_out)
        if rows_gemm > rows:
            down_inj = down_inj[:rows]
        low = self.hc_low_buf[:rows]
        inj = self.hc_inj_buf[:rows] if hc.has_inject else None
        self.ops.hc_down_act(down_inj, low, inj)
        up_out = self.hc_up_buf[:rows] if rows <= self.hc_up_buf.shape[0] else None
        up = dense_bf16_gemm(low, hc.w_up_t, out=up_out)
        mixed = self.ops.hc_up_mix_mean(up, h_norm, self.hc_mixed_buf[:rows])
        return mixed, inj

    def _build_apc_step_plan(
        self,
        *,
        apc_save_ids_np: np.ndarray,
        req_slots_list: list[int],
        q_lens_list: list[int],
        start_pos_list: list[int],
    ) -> _ApcStepPlan:
        dst_list: list[int] = []
        ple_tok_src: list[int] = []
        ple_conv_src: list[int] = []
        gdn_conv_src: list[int] = []
        gdn_conv_end_rows: list[int] = []
        ple_tok_fast = True
        ple_conv_fast = True
        gdn_conv_fast = True
        seq_entries: list[tuple[int, int, int, int, list[int], list[int]]] = []
        gdn_segments: list[tuple[int, int, list[tuple[int, int, int, torch.Tensor]]]] = []
        len_cache: dict[int, torch.Tensor] = {}

        def _len_t(n: int) -> torch.Tensor:
            t = len_cache.get(n)
            if t is None:
                t = torch.tensor([n], dtype=torch.int32, device=self.device)
                len_cache[n] = t
            return t

        beg = 0
        for slot, ql, spos in zip(req_slots_list, q_lens_list, start_pos_list, strict=True):
            end = beg + ql
            seq_saves = apc_save_ids_np[beg:end]
            rel_idx = np.flatnonzero(seq_saves >= 0)
            rel_rows = [int(r) for r in rel_idx]
            ckpt_ids = [int(seq_saves[r]) for r in rel_rows]
            segs: list[tuple[int, int, int, torch.Tensor]] = []
            cur = beg
            for rel, cid in zip(rel_rows, ckpt_ids, strict=True):
                abs_row = beg + rel
                seg_end = abs_row + 1
                segs.append((cur, seg_end, cid, _len_t(seg_end - cur)))
                cur = seg_end
                dst_list.append(cid)
                if rel >= 1:
                    ple_tok_src.extend((abs_row - 1, abs_row))
                else:
                    ple_tok_fast = False
                if rel >= 2:
                    gdn_conv_src.extend((abs_row - 2, abs_row - 1, abs_row))
                    gdn_conv_end_rows.append(abs_row)
                else:
                    gdn_conv_fast = False
                if rel >= 8:
                    ple_conv_src.extend(range(abs_row - 8, abs_row + 1))
                else:
                    ple_conv_fast = False
            if cur < end:
                segs.append((cur, end, -1, _len_t(end - cur)))
            if rel_rows:
                seq_entries.append((int(slot), beg, end, int(spos), rel_rows, ckpt_ids))
            gdn_segments.append((int(slot), int(spos), segs))
            beg = end

        ckpt_dst_i64 = torch.tensor(dst_list, dtype=torch.int64, device=self.device)
        gdn_chunk_plans: list[list[tuple[str, int, int, int, int, int, torch.Tensor | None]]] | None = None
        gdn_all_wy = False
        if self._apc_gdn_graph_cache is not None and self._apc_gdn_graph_cache.graphs:
            cache = self._apc_gdn_graph_cache
            graph_ks = tuple(cache.graphs.keys())
            gdn_chunk_plans = []
            if cache.use_wy_fused_io:
                gdn_all_wy = True
                for _slot, _spos, segs in gdn_segments:
                    raw_plan = plan_qwen4_apc_gdn_wy_padded_chunks(
                        [seg_end - seg_beg for seg_beg, seg_end, _, _ in segs],
                        [cid for _, _, cid, _ in segs],
                        node_tokens=cache.node_tokens,
                        graph_ks=graph_ks,
                    )
                    seq_plan: list[tuple[str, int, int, int, int, int, torch.Tensor | None]] = []
                    for mode, seg_idx, seg_count, graph_k in raw_plan:
                        if mode == "wy":
                            cids = [
                                segs[seg_idx + j][2]
                                for j in range(seg_count)
                                if segs[seg_idx + j][2] >= 0
                            ]
                            n_ckpts = len(cids)
                            if n_ckpts == 0:
                                seq_plan.append((mode, seg_idx, seg_count, graph_k, 0, -1, None))
                            elif n_ckpts == 1 or all(
                                cids[j] == cids[0] + j for j in range(1, n_ckpts)
                            ):
                                seq_plan.append(
                                    (mode, seg_idx, seg_count, graph_k, n_ckpts, cids[0], None)
                                )
                            else:
                                seq_plan.append(
                                    (
                                        mode,
                                        seg_idx,
                                        seg_count,
                                        graph_k,
                                        n_ckpts,
                                        -1,
                                        torch.tensor(cids, dtype=torch.int64, device=self.device),
                                    )
                                )
                        else:
                            gdn_all_wy = False
                            seq_plan.append((mode, seg_idx, 1, 0, 0, -1, None))
                    gdn_chunk_plans.append(seq_plan)
            else:
                for _slot, _spos, segs in gdn_segments:
                    raw_plan_legacy = plan_qwen4_apc_gdn_segment_chunks(
                        [seg_end - seg_beg for seg_beg, seg_end, _, _ in segs],
                        [cid for _, _, cid, _ in segs],
                        node_tokens=cache.node_tokens,
                        graph_ks=graph_ks,
                    )
                    seq_plan = []
                    for mode, seg_idx, count in raw_plan_legacy:
                        if mode == "graph":
                            cids = [segs[seg_idx + j][2] for j in range(count)]
                            if count == 1 or all(cids[j] == cids[0] + j for j in range(1, count)):
                                seq_plan.append(
                                    (mode, seg_idx, count, count, count, cids[0], None)
                                )
                            else:
                                seq_plan.append(
                                    (
                                        mode,
                                        seg_idx,
                                        count,
                                        count,
                                        count,
                                        -1,
                                        torch.tensor(cids, dtype=torch.int64, device=self.device),
                                    )
                                )
                        else:
                            seq_plan.append((mode, seg_idx, 1, 0, 0, -1, None))
                    gdn_chunk_plans.append(seq_plan)
        return _ApcStepPlan(
            ckpt_dst_i64=ckpt_dst_i64,
            ple_tok_fast=ple_tok_fast,
            ple_tok_src_i64=(
                torch.tensor(ple_tok_src, dtype=torch.int64, device=self.device)
                if ple_tok_fast
                else None
            ),
            ple_conv_fast=ple_conv_fast,
            ple_conv_src_i64=(
                torch.tensor(ple_conv_src, dtype=torch.int64, device=self.device)
                if ple_conv_fast
                else None
            ),
            gdn_conv_fast=gdn_conv_fast,
            gdn_conv_src_i64=(
                torch.tensor(gdn_conv_src, dtype=torch.int64, device=self.device)
                if gdn_conv_fast
                else None
            ),
            gdn_conv_end_rows_i32=(
                torch.tensor(gdn_conv_end_rows, dtype=torch.int32, device=self.device)
                if gdn_conv_fast and gdn_conv_end_rows
                else None
            ),
            ckpt_dst_i32=(
                torch.tensor(dst_list, dtype=torch.int32, device=self.device)
                if dst_list
                else None
            ),
            seq_entries=seq_entries,
            gdn_segments=gdn_segments,
            gdn_chunk_plans=gdn_chunk_plans,
            gdn_all_wy=gdn_all_wy,
        )
