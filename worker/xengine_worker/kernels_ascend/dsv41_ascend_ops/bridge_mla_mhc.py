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


import torch


from xengine_worker.kernels_ascend.dsv41_ascend_ops.bridge_init import _AscendCOpsBridgeInit


class _AscendCOpsBridgeMlaMixin(_AscendCOpsBridgeInit):
    def engram_lookup_dequant(
        self,
        token_ids_i32: torch.Tensor,
        prev_window_i32: torch.Tensor,
        row_seq_ids_i64: torch.Tensor,
        row_rel_pos_i64: torch.Tensor,
        token_map_i64: torch.Tensor,
        multipliers_i64: torch.Tensor,
        primes_i64: torch.Tensor,
        offsets_i64: torch.Tensor,
        weight_u8: torch.Tensor,
        scale_u8: torch.Tensor,
        code_lut_f32: torch.Tensor,
        scale_lut_f32: torch.Tensor,
        out_bf16: torch.Tensor,
        *,
        vocab_start_idx: int,
        vocab_end_idx: int,
        pad_compressed_id: int,
    ) -> torch.Tensor:
        self._lib.xengine_launch_engram_lookup_dequant(
            token_ids_i32.data_ptr(),
            prev_window_i32.data_ptr(),
            row_seq_ids_i64.data_ptr(),
            row_rel_pos_i64.data_ptr(),
            token_map_i64.data_ptr(),
            multipliers_i64.data_ptr(),
            primes_i64.data_ptr(),
            offsets_i64.data_ptr(),
            weight_u8.data_ptr(),
            scale_u8.data_ptr(),
            code_lut_f32.data_ptr(),
            scale_lut_f32.data_ptr(),
            out_bf16.data_ptr(),
            int(token_ids_i32.shape[0]),
            int(prev_window_i32.shape[0]),
            int(token_map_i64.shape[0]),
            int(vocab_start_idx),
            int(vocab_end_idx),
            max(1, int(weight_u8.shape[0])),
            int(pad_compressed_id),
            self._stream_ptr(out_bf16.device),
        )
        return out_bf16

    def engram_gated_residual(
        self,
        h_stream_bf16: torch.Tensor,
        h_orig_bf16: torch.Tensor | None,
        kv_proj_bf16: torch.Tensor,
        qk_prod_f32: torch.Tensor,
        *,
        norm_eps: float = 1.0e-20,
    ) -> torch.Tensor:
        self._lib.xengine_launch_engram_gated_residual(
            h_stream_bf16.data_ptr(),
            h_orig_bf16.data_ptr() if h_orig_bf16 is not None else 0,
            kv_proj_bf16.data_ptr(),
            qk_prod_f32.data_ptr(),
            int(h_stream_bf16.shape[0]),
            int(h_stream_bf16.shape[2]),
            float(norm_eps),
            self._stream_ptr(h_stream_bf16.device),
        )
        return h_stream_bf16

    def tp_top1_reduce(
        self,
        pack_all: torch.Tensor,
        out_tokens: torch.Tensor,
        *,
        world_size: int,
        rows: int,
        rows_pad: int,
    ) -> torch.Tensor:
        if not (pack_all.is_contiguous() and out_tokens.is_contiguous()):
            raise ValueError("tp_top1_reduce requires contiguous tensors")
        self._lib.xengine_launch_tp_top1_reduce(
            pack_all.data_ptr(),
            out_tokens.data_ptr(),
            int(world_size),
            int(rows),
            int(rows_pad),
            self._async_stream_ptr(out_tokens.device),
        )
        return out_tokens

    def tp_top2_reduce(
        self,
        pack_all: torch.Tensor,
        out_tokens: torch.Tensor,
        out_logprobs: torch.Tensor,
        out_packed: torch.Tensor | None,
        *,
        world_size: int,
        rows: int,
        rows_pad: int,
    ) -> None:
        if not (
            pack_all.is_contiguous()
            and out_tokens.is_contiguous()
            and out_logprobs.is_contiguous()
            and (out_packed is None or out_packed.is_contiguous())
        ):
            raise ValueError("tp_top2_reduce requires contiguous tensors")
        self._lib.xengine_launch_tp_top2_reduce(
            pack_all.data_ptr(),
            out_tokens.data_ptr(),
            out_logprobs.data_ptr(),
            out_packed.data_ptr() if out_packed is not None else 0,
            int(world_size),
            int(rows),
            int(rows_pad),
            self._async_stream_ptr(out_tokens.device),
        )

    def attn_sink_softmax_bf16(
        self,
        scores_bf16: torch.Tensor,
        valid_bool: torch.Tensor,
        attn_sink_f32: torch.Tensor,
        probs_bf16: torch.Tensor,
        *,
        bw: int,
        num_heads: int,
        k_seq: int,
        sm_scale: float,
    ) -> torch.Tensor:
        if not (
            scores_bf16.is_contiguous()
            and valid_bool.is_contiguous()
            and attn_sink_f32.is_contiguous()
            and probs_bf16.is_contiguous()
        ):
            raise ValueError("attn_sink_softmax_bf16 requires contiguous tensors")
        self._lib.xengine_launch_attn_sink_softmax_bf16(
            scores_bf16.data_ptr(),
            valid_bool.data_ptr(),
            attn_sink_f32.data_ptr(),
            probs_bf16.data_ptr(),
            int(bw),
            int(num_heads),
            int(k_seq),
            float(sm_scale),
            self._stream_ptr(scores_bf16.device),
        )
        return probs_bf16

    def mix_seq_shared_mla(
        self,
        q: torch.Tensor,
        kv_source: torch.Tensor,
        valid_bool: torch.Tensor,
        attn_sink_f32: torch.Tensor,
        out: torch.Tensor,
        workspace: torch.Tensor,
        *,
        num_seqs: int,
        width: int,
        num_heads: int,
        w_ext: int,
        c_mla: int = 0,
        swa_rel_i32: torch.Tensor | None = None,
        mla_slots_i32: torch.Tensor | None = None,
        layer_swa_base: int = 0,
        sm_scale: float,
        cos_sin_f32: torch.Tensor | None = None,
        positions_i32: torch.Tensor | None = None,
        apply_q_rope: int = 0,
    ) -> torch.Tensor:
        valid_c = valid_bool if valid_bool.is_contiguous() else valid_bool.contiguous()
        sink_c = (
            attn_sink_f32
            if attn_sink_f32.is_contiguous() and attn_sink_f32.dtype == torch.float32
            else attn_sink_f32.float().contiguous()
        )
        swa_c = (
            None
            if swa_rel_i32 is None
            else (
                swa_rel_i32
                if swa_rel_i32.is_contiguous() and swa_rel_i32.dtype == torch.int32
                else swa_rel_i32.to(torch.int32).contiguous()
            )
        )
        mla_c = (
            None
            if mla_slots_i32 is None
            else (
                mla_slots_i32
                if mla_slots_i32.is_contiguous() and mla_slots_i32.dtype == torch.int32
                else mla_slots_i32.to(torch.int32).contiguous()
            )
        )
        cs_c = (
            None
            if cos_sin_f32 is None
            else (cos_sin_f32 if cos_sin_f32.is_contiguous() else cos_sin_f32.contiguous())
        )
        pos_c = (
            None
            if positions_i32 is None
            else (
                positions_i32
                if positions_i32.is_contiguous() and positions_i32.dtype == torch.int32
                else positions_i32.to(torch.int32).contiguous()
            )
        )
        if apply_q_rope != 0 and self.has_mix_seq_shared_mla_v2():
            self._lib.xengine_launch_mix_seq_shared_mla_v2(
                q.data_ptr(),
                kv_source.data_ptr(),
                swa_c.data_ptr() if swa_c is not None else 0,
                mla_c.data_ptr() if mla_c is not None else 0,
                valid_c.data_ptr(),
                sink_c.data_ptr(),
                cs_c.data_ptr() if cs_c is not None else 0,
                pos_c.data_ptr() if pos_c is not None else 0,
                out.data_ptr(),
                workspace.data_ptr(),
                int(num_seqs),
                int(width),
                int(num_heads),
                int(w_ext),
                int(c_mla),
                int(layer_swa_base),
                float(sm_scale),
                int(apply_q_rope),
                self._stream_ptr(q.device),
            )
            return out
        self._lib.xengine_launch_mix_seq_shared_mla(
            q.data_ptr(),
            kv_source.data_ptr(),
            swa_c.data_ptr() if swa_c is not None else 0,
            mla_c.data_ptr() if mla_c is not None else 0,
            valid_c.data_ptr(),
            sink_c.data_ptr(),
            cs_c.data_ptr() if cs_c is not None else 0,
            pos_c.data_ptr() if pos_c is not None else 0,
            out.data_ptr(),
            workspace.data_ptr(),
            int(num_seqs),
            int(width),
            int(num_heads),
            int(w_ext),
            int(c_mla),
            int(layer_swa_base),
            float(sm_scale),
            self._stream_ptr(q.device),
        )
        return out

    def mix_sparse_prefill_mla(
        self,
        q: torch.Tensor,
        kv_arena: torch.Tensor,
        topk_idxs_i32: torch.Tensor | None,
        attn_sink_f32: torch.Tensor,
        out: torch.Tensor,
        workspace: torch.Tensor,
        *,
        sm_scale: float,
        cos_sin_f32: torch.Tensor | None = None,
        positions_i32: torch.Tensor | None = None,
        swa_base_i32: torch.Tensor | None = None,
        layer_swa_base: int = 0,
        k_topk: int = 0,
        apply_q_rope: int = 0,
    ) -> torch.Tensor:
        q_c = q if q.is_contiguous() else q.contiguous()
        sink_c = (
            attn_sink_f32
            if attn_sink_f32.is_contiguous() and attn_sink_f32.dtype == torch.float32
            else attn_sink_f32.float().contiguous()
        )
        cs_c = (
            None
            if cos_sin_f32 is None
            else (cos_sin_f32 if cos_sin_f32.is_contiguous() else cos_sin_f32.contiguous())
        )
        pos_c = (
            None
            if positions_i32 is None
            else (
                positions_i32
                if positions_i32.is_contiguous() and positions_i32.dtype == torch.int32
                else positions_i32.to(torch.int32).contiguous()
            )
        )
        if (swa_base_i32 is not None or apply_q_rope != 0) and self.has_mix_sparse_prefill_mla_v2():
            swa_c = (
                None
                if swa_base_i32 is None
                else (
                    swa_base_i32
                    if swa_base_i32.is_contiguous() and swa_base_i32.dtype == torch.int32
                    else swa_base_i32.to(torch.int32).contiguous()
                )
            )
            swa_len = int(swa_c.shape[1]) if swa_c is not None else 0
            if topk_idxs_i32 is not None:
                if topk_idxs_i32.dtype == torch.int32 and topk_idxs_i32.stride(-1) == 1:
                    topk_ptr = topk_idxs_i32.data_ptr()
                    mla_stride = int(topk_idxs_i32.stride(0))
                    eff_k = int(k_topk) if k_topk > 0 else (swa_len + int(topk_idxs_i32.shape[1]))
                else:
                    topk_c = topk_idxs_i32.to(torch.int32).contiguous()
                    topk_ptr = topk_c.data_ptr()
                    mla_stride = int(topk_c.shape[1])
                    eff_k = int(k_topk) if k_topk > 0 else (swa_len + int(topk_c.shape[1]))
            else:
                topk_ptr = 0
                mla_stride = 0
                eff_k = int(k_topk) if k_topk > 0 else swa_len
            self._lib.xengine_launch_mix_sparse_prefill_mla_v2(
                q_c.data_ptr(),
                kv_arena.data_ptr(),
                topk_ptr,
                sink_c.data_ptr(),
                cs_c.data_ptr() if cs_c is not None else 0,
                pos_c.data_ptr() if pos_c is not None else 0,
                out.data_ptr(),
                workspace.data_ptr(),
                swa_c.data_ptr() if swa_c is not None else 0,
                int(q_c.shape[0]),
                int(q_c.shape[1]),
                int(eff_k),
                int(swa_len),
                int(mla_stride),
                int(layer_swa_base),
                float(sm_scale),
                int(apply_q_rope),
                self._stream_ptr(q_c.device),
            )
            return out
        assert topk_idxs_i32 is not None
        topk_c = (
            topk_idxs_i32
            if topk_idxs_i32.is_contiguous() and topk_idxs_i32.dtype == torch.int32
            else topk_idxs_i32.to(torch.int32).contiguous()
        )
        self._lib.xengine_launch_mix_sparse_prefill_mla(
            q_c.data_ptr(),
            kv_arena.data_ptr(),
            topk_c.data_ptr(),
            sink_c.data_ptr(),
            cs_c.data_ptr() if cs_c is not None else 0,
            pos_c.data_ptr() if pos_c is not None else 0,
            out.data_ptr(),
            workspace.data_ptr(),
            int(q_c.shape[0]),
            int(q_c.shape[1]),
            int(topk_c.shape[1]),
            float(sm_scale),
            self._stream_ptr(q_c.device),
        )
        return out

    def indexer_relu_wsum_bf16(
        self,
        raw_sc: torch.Tensor,
        w_idx: torch.Tensor,
        out_scores: torch.Tensor,
        *,
        weight_scale: float,
    ) -> torch.Tensor:
        raw_c = raw_sc if raw_sc.is_contiguous() else raw_sc.contiguous()
        w_c = w_idx if w_idx.is_contiguous() else w_idx.contiguous()
        self._lib.xengine_launch_indexer_relu_wsum_bf16(
            raw_c.data_ptr(),
            w_c.data_ptr(),
            out_scores.data_ptr(),
            int(raw_c.shape[0]),
            int(raw_c.shape[1]),
            int(raw_c.shape[2]),
            float(weight_scale),
            self._stream_ptr(raw_c.device),
        )
        return out_scores

    def indexer_topk_slots_f32(
        self,
        scores_f32: torch.Tensor | None,
        cand_mask: torch.Tensor | None,
        comp_lens_i32: torch.Tensor,
        row_seq_ids_i32: torch.Tensor,
        mla_bt_i32: torch.Tensor,
        out_topk_i32: torch.Tensor,
        *,
        n_c: int,
        lat_pp: int,
        mla_arena_base: int,
        out_col_off: int,
        topk: int,
    ) -> torch.Tensor:
        sc_c = (
            None
            if scores_f32 is None
            else (scores_f32 if scores_f32.is_contiguous() else scores_f32.contiguous())
        )
        mk_c = (
            None
            if cand_mask is None
            else (cand_mask if cand_mask.is_contiguous() else cand_mask.contiguous())
        )
        cl_c = (
            comp_lens_i32
            if comp_lens_i32.is_contiguous() and comp_lens_i32.dtype == torch.int32
            else comp_lens_i32.to(torch.int32).contiguous()
        )
        sid_c = (
            row_seq_ids_i32
            if row_seq_ids_i32.is_contiguous() and row_seq_ids_i32.dtype == torch.int32
            else row_seq_ids_i32.to(torch.int32).contiguous()
        )
        bt_c = (
            mla_bt_i32
            if mla_bt_i32.is_contiguous() and mla_bt_i32.dtype == torch.int32
            else mla_bt_i32.to(torch.int32).contiguous()
        )
        self._lib.xengine_launch_indexer_topk_slots_f32(
            sc_c.data_ptr() if sc_c is not None else 0,
            mk_c.data_ptr() if mk_c is not None else 0,
            cl_c.data_ptr(),
            sid_c.data_ptr(),
            bt_c.data_ptr(),
            out_topk_i32.data_ptr(),
            int(out_topk_i32.shape[0]),
            int(n_c),
            int(mk_c.shape[1]) if mk_c is not None else 0,
            int(bt_c.shape[1]),
            int(lat_pp),
            int(mla_arena_base),
            int(out_topk_i32.stride(0)),
            int(out_col_off),
            int(topk),
            self._stream_ptr(out_topk_i32.device),
        )
        return out_topk_i32

    def bf16_add_top1_pack(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        out_pack: torch.Tensor,
        *,
        b_row_stride: int,
        b_col_off: int,
        vocab_offset: int,
    ) -> torch.Tensor:
        self._lib.xengine_launch_bf16_add_top1_pack(
            a.data_ptr(),
            b.data_ptr(),
            out_pack.data_ptr(),
            int(a.shape[0]),
            int(a.shape[1]),
            int(b_row_stride),
            int(b_col_off),
            int(vocab_offset),
            self._async_stream_ptr(a.device),
        )
        return out_pack

    def mhc_gemv_sinkhorn(
        self,
        x_flat_bf16: torch.Tensor,
        w_bf16: torch.Tensor,
        rstd: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        pre_out: torch.Tensor,
        post_out: torch.Tensor,
        comb_out: torch.Tensor,
        *,
        ws: torch.Tensor | None = None,
        sinkhorn_iters: int = 20,
        hc_eps: float = 1.0e-6,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_c = x_flat_bf16.contiguous()
        w_c = w_bf16.contiguous()
        rstd_c = rstd.contiguous()
        sc_c = hc_scale.contiguous()
        bs_c = hc_base.contiguous()
        ws_ptr = ws.data_ptr() if ws is not None else 0
        self._lib.xengine_launch_mhc_gemv_sinkhorn(
            x_c.data_ptr(),
            w_c.data_ptr(),
            rstd_c.data_ptr(),
            sc_c.data_ptr(),
            bs_c.data_ptr(),
            pre_out.data_ptr(),
            post_out.data_ptr(),
            comb_out.data_ptr(),
            ws_ptr,
            int(x_c.shape[0]),
            int(x_c.shape[1]),
            int(sinkhorn_iters),
            float(hc_eps),
            self._stream_ptr(x_c.device),
        )
        return pre_out, post_out, comb_out

    def swiglu_quant_router_topk(
        self,
        gu: torch.Tensor,
        qa_out: torch.Tensor,
        sa_out: torch.Tensor,
        *,
        inter_dim: int,
        swiglu_limit: float = 10.0,
        logits: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
        topk_w: torch.Tensor | None = None,
        topk_ids: torch.Tensor | None = None,
        logits_col_off: int = 0,
        num_experts: int = 0,
        top_k: int = 0,
        valid_rows: int = -1,
        route_scale: float = 1.5,
    ) -> None:
        m = int(gu.shape[0])
        gu_stride = int(gu.shape[1])
        if not (gu.is_contiguous() and qa_out.is_contiguous() and sa_out.is_contiguous()):
            raise ValueError("swiglu_quant_router_topk requires contiguous gu/qa_out/sa_out")
        has_r = (
            logits is not None
            and bias is not None
            and topk_w is not None
            and topk_ids is not None
            and num_experts > 0
            and top_k > 0
        )
        if has_r:
            assert (
                logits is not None
                and bias is not None
                and topk_w is not None
                and topk_ids is not None
            )
            if not (
                logits.is_contiguous()
                and bias.is_contiguous()
                and topk_w.is_contiguous()
                and topk_ids.is_contiguous()
            ):
                raise ValueError(
                    "swiglu_quant_router_topk requires contiguous logits/bias/topk_w/topk_ids"
                )
        lg_ptr = logits.data_ptr() if has_r and logits is not None else 0
        bs_ptr = bias.data_ptr() if has_r and bias is not None else 0
        tw_ptr = topk_w.data_ptr() if has_r and topk_w is not None else 0
        ti_ptr = topk_ids.data_ptr() if has_r and topk_ids is not None else 0
        lg_stride = int(logits.shape[1]) if has_r and logits is not None else 0
        vr = m if valid_rows < 0 else int(valid_rows)
        self._lib.xengine_launch_swiglu_quant_router_topk(
            gu.data_ptr(),
            lg_ptr,
            bs_ptr,
            qa_out.data_ptr(),
            sa_out.data_ptr(),
            tw_ptr,
            ti_ptr,
            m,
            int(inter_dim),
            gu_stride,
            lg_stride,
            int(logits_col_off),
            int(num_experts) if has_r else 0,
            int(top_k) if has_r else 0,
            vr,
            float(swiglu_limit),
            float(route_scale),
            self._stream_ptr(gu.device),
        )

    def bf16_top2_pack(
        self,
        logits: torch.Tensor,
        out_pack: torch.Tensor,
        *,
        vocab_offset: int,
    ) -> torch.Tensor:
        self._lib.xengine_launch_bf16_top2_pack(
            logits.data_ptr(),
            out_pack.data_ptr(),
            int(logits.shape[0]),
            int(logits.shape[1]),
            int(vocab_offset),
            self._async_stream_ptr(logits.device),
        )
        return out_pack

    def swa_mla_kv_gather(
        self,
        kv_arena: torch.Tensor,
        swa_rel_i32: torch.Tensor,
        mla_slots_i32: torch.Tensor | None,
        out_buf: torch.Tensor,
        *,
        layer_swa_base: int,
        copy_mla: int = 1,
    ) -> torch.Tensor:
        b = int(swa_rel_i32.shape[0])
        w_ext = int(swa_rel_i32.shape[1])
        c_mla = int(mla_slots_i32.shape[1]) if mla_slots_i32 is not None else 0
        mla_ptr = int(mla_slots_i32.data_ptr()) if mla_slots_i32 is not None else 0
        self._lib.xengine_launch_swa_mla_kv_gather(
            kv_arena.data_ptr(),
            swa_rel_i32.data_ptr(),
            mla_ptr,
            out_buf.data_ptr(),
            b,
            w_ext,
            c_mla,
            int(copy_mla),
            int(layer_swa_base),
            self._stream_ptr(kv_arena.device),
        )
        k_tot = w_ext + c_mla
        return out_buf[: b * k_tot].view(b, k_tot, 1, int(kv_arena.shape[-1]))

    def sparse_mla_fwd(
        self,
        q: torch.Tensor,
        kv_arena: torch.Tensor,
        attn_sink: torch.Tensor,
        topk_idxs: torch.Tensor,
        out: torch.Tensor,
        sm_scale: float,
    ) -> torch.Tensor:
        q_c = q.contiguous()
        kv_c = kv_arena.contiguous()
        sink_c = attn_sink.contiguous()
        idx_c = topk_idxs.contiguous()
        self._lib.xengine_launch_sparse_mla_fwd(
            q_c.data_ptr(),
            kv_c.data_ptr(),
            sink_c.data_ptr(),
            idx_c.data_ptr(),
            out.data_ptr(),
            int(q_c.shape[0]),
            int(q_c.shape[1]),
            int(idx_c.shape[1]),
            float(sm_scale),
            self._stream_ptr(q_c.device),
        )
        return out

    def sparse_mla_splitk(
        self,
        q: torch.Tensor,
        kv_arena: torch.Tensor,
        attn_sink: torch.Tensor,
        topk_idxs: torch.Tensor,
        part_o: torch.Tensor,
        part_m: torch.Tensor,
        part_l: torch.Tensor,
        out: torch.Tensor,
        num_splits: int,
        sm_scale: float,
    ) -> torch.Tensor:
        q_c = q.contiguous()
        kv_c = kv_arena.contiguous()
        sink_c = attn_sink.contiguous()
        idx_c = topk_idxs.contiguous()
        self._lib.xengine_launch_sparse_mla_splitk(
            q_c.data_ptr(),
            kv_c.data_ptr(),
            sink_c.data_ptr(),
            idx_c.data_ptr(),
            part_o.data_ptr(),
            part_m.data_ptr(),
            part_l.data_ptr(),
            out.data_ptr(),
            int(q_c.shape[0]),
            int(q_c.shape[1]),
            int(idx_c.shape[1]),
            int(num_splits),
            float(sm_scale),
            self._stream_ptr(q_c.device),
        )
        return out

    def mhc_post_add(
        self,
        sub_out: torch.Tensor,
        h_in: torch.Tensor,
        post_mix: torch.Tensor,
        comb_mix: torch.Tensor,
        h_out: torch.Tensor,
    ) -> torch.Tensor:
        sub_c = sub_out.contiguous()
        hin_c = h_in.contiguous()
        post_c = post_mix.contiguous()
        comb_c = comb_mix.contiguous()
        self._lib.xengine_launch_mhc_post_add(
            sub_c.data_ptr(),
            hin_c.data_ptr(),
            post_c.data_ptr(),
            comb_c.data_ptr(),
            h_out.data_ptr(),
            int(sub_c.shape[0]),
            int(sub_c.shape[1]),
            self._stream_ptr(sub_c.device),
        )
        return h_out

    def mhc_pre_rmsnorm(
        self,
        h_in: torch.Tensor,
        pre_mix: torch.Tensor,
        norm_weight: torch.Tensor,
        out: torch.Tensor,
        eps: float,
        rstd_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hin_c = h_in.contiguous()
        pre_c = pre_mix.contiguous()
        w_c = norm_weight.contiguous()
        rstd_ptr = rstd_out.data_ptr() if rstd_out is not None else 0
        self._lib.xengine_launch_mhc_pre_rmsnorm(
            hin_c.data_ptr(),
            pre_c.data_ptr(),
            w_c.data_ptr(),
            out.data_ptr(),
            rstd_ptr,
            int(hin_c.shape[0]),
            int(hin_c.shape[2]),
            float(eps),
            self._stream_ptr(hin_c.device),
        )
        return out

    def mhc_post_pre_rmsnorm(
        self,
        sub_out: torch.Tensor,
        h_in: torch.Tensor,
        post_mix: torch.Tensor,
        comb_mix: torch.Tensor,
        pre_mix: torch.Tensor,
        norm_weight: torch.Tensor,
        h_out: torch.Tensor,
        norm_out: torch.Tensor | None,
        eps: float,
        rstd_out: torch.Tensor | None = None,
        ws: torch.Tensor | None = None,
        qx_out: torch.Tensor | None = None,
        sx_out: torch.Tensor | None = None,
        sub2_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        sub_c = sub_out.contiguous()
        hin_c = h_in.contiguous()
        post_c = post_mix.contiguous()
        comb_c = comb_mix.contiguous()
        pre_c = pre_mix.contiguous()
        w_c = norm_weight.contiguous()
        rstd_ptr = rstd_out.data_ptr() if rstd_out is not None else 0
        norm_ptr = norm_out.data_ptr() if norm_out is not None else 0
        if hasattr(self._lib, "xengine_launch_mhc_post_pre_rmsnorm_v2"):
            sub2_c = sub2_out.contiguous() if sub2_out is not None else None
            sub2_ptr = sub2_c.data_ptr() if sub2_c is not None else 0
            ws_ptr = ws.data_ptr() if ws is not None else 0
            qx_ptr = qx_out.data_ptr() if qx_out is not None else 0
            sx_ptr = sx_out.data_ptr() if sx_out is not None else 0
            self._lib.xengine_launch_mhc_post_pre_rmsnorm_v2(
                sub_c.data_ptr(),
                sub2_ptr,
                hin_c.data_ptr(),
                post_c.data_ptr(),
                comb_c.data_ptr(),
                pre_c.data_ptr(),
                w_c.data_ptr(),
                h_out.data_ptr(),
                norm_ptr,
                rstd_ptr,
                ws_ptr,
                qx_ptr,
                sx_ptr,
                int(sub_c.shape[0]),
                int(sub_c.shape[1]),
                float(eps),
                self._stream_ptr(sub_c.device),
            )
            return h_out, norm_out
        if norm_out is None:
            raise RuntimeError("norm_out is required when mhc_post_pre_rmsnorm_v2 is unavailable")
        if sub2_out is not None:
            sub_c = (sub_c.float() + sub2_out.float()).to(sub_c.dtype).contiguous()
        self._lib.xengine_launch_mhc_post_pre_rmsnorm(
            sub_c.data_ptr(),
            hin_c.data_ptr(),
            post_c.data_ptr(),
            comb_c.data_ptr(),
            pre_c.data_ptr(),
            w_c.data_ptr(),
            h_out.data_ptr(),
            norm_ptr,
            rstd_ptr,
            int(sub_c.shape[0]),
            int(sub_c.shape[1]),
            float(eps),
            self._stream_ptr(sub_c.device),
        )
        return h_out, norm_out

    def rope_inplace(
        self,
        x: torch.Tensor,
        cos_sin: torch.Tensor,
        positions_i32: torch.Tensor,
        *,
        inverse: bool = False,
    ) -> torch.Tensor:
        cs_c = cos_sin.contiguous()
        pos_c = (
            positions_i32.contiguous()
            if positions_i32.dtype == torch.int32
            else positions_i32.to(torch.int32).contiguous()
        )
        self._lib.xengine_launch_rope_inplace(
            x.data_ptr(),
            cs_c.data_ptr(),
            pos_c.data_ptr(),
            int(x.shape[0]),
            int(x.shape[1]),
            int(x.shape[2]),
            1 if inverse else 0,
            self._stream_ptr(x.device),
        )
        return x

    def mla_sink_inv_rope(
        self,
        ao: torch.Tensor,
        lse: torch.Tensor,
        attn_sink: torch.Tensor,
        has_any: torch.Tensor,
        cos_sin: torch.Tensor,
        positions_i32: torch.Tensor,
        out: torch.Tensor,
        *,
        width: int,
    ) -> torch.Tensor:
        ao_c = ao.contiguous()
        lse_c = lse.contiguous() if lse.dtype == torch.float32 else lse.float().contiguous()
        sink_c = (
            attn_sink.contiguous()
            if attn_sink.dtype == torch.float32
            else attn_sink.float().contiguous()
        )
        ha_c = (
            has_any.contiguous()
            if has_any.dtype in (torch.uint8, torch.bool)
            else has_any.to(torch.uint8).contiguous()
        )
        cs_c = cos_sin.contiguous()
        pos_c = (
            positions_i32.contiguous()
            if positions_i32.dtype == torch.int32
            else positions_i32.to(torch.int32).contiguous()
        )
        self._lib.xengine_launch_mla_sink_inv_rope(
            ao_c.data_ptr(),
            lse_c.data_ptr(),
            sink_c.data_ptr(),
            ha_c.data_ptr(),
            cs_c.data_ptr(),
            pos_c.data_ptr(),
            out.data_ptr(),
            int(out.shape[0]),
            int(out.shape[1]),
            int(width),
            self._stream_ptr(out.device),
        )
        return out

    def has_mla_sink_inv_rope_quant(self) -> bool:
        return hasattr(self._lib, "xengine_launch_mla_sink_inv_rope_quant")

    def has_inv_rope_quant(self) -> bool:
        return hasattr(self._lib, "xengine_launch_inv_rope_quant")

    def has_qkv_norm_rope_scatter_v2(self) -> bool:
        return hasattr(self._lib, "xengine_launch_qkv_norm_rope_scatter_v2")

    def mla_sink_inv_rope_quant(
        self,
        ao: torch.Tensor,
        lse: torch.Tensor,
        attn_sink: torch.Tensor,
        has_any: torch.Tensor,
        cos_sin: torch.Tensor,
        positions_i32: torch.Tensor,
        out_i8: torch.Tensor,
        out_sc: torch.Tensor,
        *,
        num_rows: int,
        num_heads: int,
        width: int,
        heads_per_group: int = 8,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ao_c = ao.contiguous()
        lse_c = lse.contiguous() if lse.dtype == torch.float32 else lse.float().contiguous()
        sink_c = (
            attn_sink.contiguous()
            if attn_sink.dtype == torch.float32
            else attn_sink.float().contiguous()
        )
        ha_c = (
            has_any.contiguous()
            if has_any.dtype in (torch.uint8, torch.bool)
            else has_any.to(torch.uint8).contiguous()
        )
        cs_c = cos_sin.contiguous()
        pos_c = (
            positions_i32.contiguous()
            if positions_i32.dtype == torch.int32
            else positions_i32.to(torch.int32).contiguous()
        )
        g_dim = int(heads_per_group) * 512
        out_row_stride = int(out_i8.stride(0) // g_dim) if out_i8.ndim >= 3 else int(num_rows)
        self._lib.xengine_launch_mla_sink_inv_rope_quant(
            ao_c.data_ptr(),
            lse_c.data_ptr(),
            sink_c.data_ptr(),
            ha_c.data_ptr(),
            cs_c.data_ptr(),
            pos_c.data_ptr(),
            out_i8.data_ptr(),
            out_sc.data_ptr(),
            int(num_rows),
            int(num_heads),
            int(width),
            int(heads_per_group),
            int(out_row_stride),
            self._stream_ptr(out_i8.device),
        )
        return out_i8, out_sc

    def inv_rope_quant(
        self,
        x: torch.Tensor,
        cos_sin: torch.Tensor,
        positions_i32: torch.Tensor,
        out_i8: torch.Tensor,
        out_sc: torch.Tensor,
        *,
        heads_per_group: int = 8,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cs_c = cos_sin.contiguous()
        pos_c = (
            positions_i32.contiguous()
            if positions_i32.dtype == torch.int32
            else positions_i32.to(torch.int32).contiguous()
        )
        g_dim = int(heads_per_group) * 512
        out_row_stride = int(out_i8.stride(0) // g_dim) if out_i8.ndim >= 3 else int(x.shape[0])
        self._lib.xengine_launch_inv_rope_quant(
            x.data_ptr(),
            cs_c.data_ptr(),
            pos_c.data_ptr(),
            out_i8.data_ptr(),
            out_sc.data_ptr(),
            int(x.shape[0]),
            int(x.shape[1]),
            int(heads_per_group),
            int(out_row_stride),
            self._stream_ptr(out_i8.device),
        )
        return out_i8, out_sc

    def mhc_sinkhorn_bf16_rstd(
        self,
        proj_bf16: torch.Tensor,
        rstd: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        pre_out: torch.Tensor,
        post_out: torch.Tensor,
        comb_out: torch.Tensor,
        *,
        sinkhorn_iters: int = 20,
        hc_eps: float = 1.0e-6,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        proj_c = proj_bf16.contiguous()
        rstd_c = rstd.contiguous()
        sc_c = hc_scale.contiguous()
        bs_c = hc_base.contiguous()
        self._lib.xengine_launch_mhc_sinkhorn_bf16_rstd(
            proj_c.data_ptr(),
            rstd_c.data_ptr(),
            sc_c.data_ptr(),
            bs_c.data_ptr(),
            pre_out.data_ptr(),
            post_out.data_ptr(),
            comb_out.data_ptr(),
            int(proj_c.shape[0]),
            int(sinkhorn_iters),
            float(hc_eps),
            self._stream_ptr(proj_c.device),
        )
        return pre_out, post_out, comb_out

    def mhc_sinkhorn(
        self,
        proj: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        pre_out: torch.Tensor,
        post_out: torch.Tensor,
        comb_out: torch.Tensor,
        *,
        sinkhorn_iters: int = 20,
        hc_eps: float = 1.0e-6,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        proj_c = proj.contiguous()
        sc_c = hc_scale.contiguous()
        bs_c = hc_base.contiguous()
        self._lib.xengine_launch_mhc_sinkhorn(
            proj_c.data_ptr(),
            sc_c.data_ptr(),
            bs_c.data_ptr(),
            pre_out.data_ptr(),
            post_out.data_ptr(),
            comb_out.data_ptr(),
            int(proj_c.shape[0]),
            int(sinkhorn_iters),
            float(hc_eps),
            self._stream_ptr(proj_c.device),
        )
        return pre_out, post_out, comb_out

    def mxfp4_gather_dequant(
        self,
        packed_u8: torch.Tensor,
        scale_u8: torch.Tensor,
        expert_ids_i32: torch.Tensor,
        out: torch.Tensor,
    ) -> torch.Tensor:
        p_c = packed_u8.contiguous()
        s_c = scale_u8.contiguous()
        e_c = (
            expert_ids_i32.contiguous()
            if expert_ids_i32.dtype == torch.int32
            else expert_ids_i32.to(torch.int32).contiguous()
        )
        self._lib.xengine_launch_mxfp4_gather_dequant(
            p_c.data_ptr(),
            s_c.data_ptr(),
            e_c.data_ptr(),
            out.data_ptr(),
            int(e_c.shape[0]),
            int(p_c.shape[1]),
            int(p_c.shape[2] * 2),
            self._stream_ptr(p_c.device),
        )
        return out

    def qkv_norm_rope_scatter(
        self,
        qkv_in: torch.Tensor,
        q_norm_w: torch.Tensor,
        kv_norm_w: torch.Tensor,
        cos_sin: torch.Tensor,
        positions_i32: torch.Tensor,
        swa_slots_i64: torch.Tensor,
        qr_out: torch.Tensor | None,
        kv_arena: torch.Tensor,
        *,
        q_dim: int,
        kv_dim: int,
        layer_swa_base: int,
        eps: float = 1e-6,
        qr_i8: torch.Tensor | None = None,
        qr_sc: torch.Tensor | None = None,
    ) -> None:
        if hasattr(self._lib, "xengine_launch_qkv_norm_rope_scatter_v2"):
            self._lib.xengine_launch_qkv_norm_rope_scatter_v2(
                qkv_in.data_ptr(),
                q_norm_w.data_ptr(),
                kv_norm_w.data_ptr(),
                cos_sin.data_ptr(),
                positions_i32.data_ptr(),
                swa_slots_i64.data_ptr(),
                qr_out.data_ptr() if qr_out is not None else 0,
                kv_arena.data_ptr(),
                qr_i8.data_ptr() if qr_i8 is not None else 0,
                qr_sc.data_ptr() if qr_sc is not None else 0,
                int(qkv_in.shape[0]),
                int(q_dim),
                int(kv_dim),
                int(layer_swa_base),
                float(eps),
                self._stream_ptr(qkv_in.device),
            )
            return
        if qr_out is None:
            raise RuntimeError("qr_out is required when qkv_norm_rope_scatter_v2 is unavailable")
        self._lib.xengine_launch_qkv_norm_rope_scatter(
            qkv_in.data_ptr(),
            q_norm_w.data_ptr(),
            kv_norm_w.data_ptr(),
            cos_sin.data_ptr(),
            positions_i32.data_ptr(),
            swa_slots_i64.data_ptr(),
            qr_out.data_ptr(),
            kv_arena.data_ptr(),
            int(qkv_in.shape[0]),
            int(q_dim),
            int(kv_dim),
            int(layer_swa_base),
            float(eps),
            self._stream_ptr(qkv_in.device),
        )

    def kv_norm_rope_scatter(
        self,
        x: torch.Tensor,
        norm_w: torch.Tensor,
        cos_sin: torch.Tensor,
        positions_i32: torch.Tensor,
        slots_i64: torch.Tensor,
        arena: torch.Tensor,
        *,
        arena_base: int,
        eps: float = 1e-6,
    ) -> None:
        self._lib.xengine_launch_kv_norm_rope_scatter(
            x.data_ptr(),
            norm_w.data_ptr(),
            cos_sin.data_ptr(),
            positions_i32.data_ptr(),
            slots_i64.data_ptr(),
            arena.data_ptr(),
            int(x.shape[0]),
            int(x.shape[1]),
            int(arena_base),
            float(eps),
            self._stream_ptr(x.device),
        )

    def comp_cr2_pool_norm_rope_scatter(
        self,
        c_both: torch.Tensor,
        state: torch.Tensor,
        norm_w: torch.Tensor,
        cos_sin: torch.Tensor,
        group_pos_i32: torch.Tensor,
        mla_slots_i64: torch.Tensor,
        c_slots_i64: torch.Tensor,
        ring_idx_i64: torch.Tensor,
        even_cs_i64: torch.Tensor,
        rel_pos_i64: torch.Tensor,
        latent_unrot_out: torch.Tensor,
        kv_arena: torch.Tensor,
        *,
        sc_dim: int = 1,
        mla_arena_base: int,
        eps: float = 1e-6,
    ) -> None:
        self._lib.xengine_launch_comp_cr2_pool_norm_rope_scatter(
            c_both.data_ptr(),
            state.data_ptr(),
            norm_w.data_ptr(),
            cos_sin.data_ptr(),
            group_pos_i32.data_ptr(),
            mla_slots_i64.data_ptr(),
            c_slots_i64.data_ptr(),
            ring_idx_i64.data_ptr(),
            even_cs_i64.data_ptr(),
            rel_pos_i64.data_ptr(),
            latent_unrot_out.data_ptr(),
            kv_arena.data_ptr(),
            int(c_both.shape[0]),
            int(sc_dim),
            int(mla_arena_base),
            float(eps),
            self._stream_ptr(c_both.device),
        )

    def mhc_gemv_bf16_f32(
        self,
        x_bf16: torch.Tensor,
        w_nk_bf16: torch.Tensor,
        rstd_f32: torch.Tensor,
        out_f32: torch.Tensor,
    ) -> torch.Tensor:
        self._lib.xengine_launch_mhc_gemv_bf16_f32(
            x_bf16.data_ptr(),
            w_nk_bf16.data_ptr(),
            rstd_f32.data_ptr(),
            out_f32.data_ptr(),
            int(x_bf16.shape[0]),
            int(x_bf16.shape[1]),
            int(w_nk_bf16.shape[0]),
            self._stream_ptr(x_bf16.device),
        )
        return out_f32

    def router_topk_bf16(
        self,
        logits_bf16: torch.Tensor,
        bias_f32: torch.Tensor,
        topk_w_f32: torch.Tensor,
        topk_ids_i32: torch.Tensor,
        *,
        route_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._lib.xengine_launch_router_topk_bf16(
            logits_bf16.data_ptr(),
            bias_f32.data_ptr(),
            topk_w_f32.data_ptr(),
            topk_ids_i32.data_ptr(),
            int(logits_bf16.shape[0]),
            int(logits_bf16.shape[1]),
            int(topk_w_f32.shape[1]),
            float(route_scale),
            self._stream_ptr(logits_bf16.device),
        )
        return topk_w_f32, topk_ids_i32
