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



from xengine_worker.kernels_ascend.qwen4_ascend_ops.bridge_init import _Qwen4OpsInitMixin


class _Qwen4OpsGdnMixin(_Qwen4OpsInitMixin):
    def grouped_gemma_rmsnorm(
        self, x: torch.Tensor, w: torch.Tensor, out: torch.Tensor, *, eps: float = 1.0e-6
    ) -> torch.Tensor:
        hidden_size = int(x.shape[-1]) // 4 if x.ndim == 2 else int(x.shape[-1])
        self._lib.xengine_launch_qwen4_grouped_gemma_rmsnorm(
            x.data_ptr(),
            w.data_ptr(),
            out.data_ptr(),
            int(x.shape[0]),
            hidden_size,
            float(eps),
            self._stream_ptr(x.device),
        )
        return out

    def ungrouped_gemma_rmsnorm(
        self, x: torch.Tensor, w: torch.Tensor, out: torch.Tensor, *, eps: float = 1.0e-6
    ) -> torch.Tensor:
        self._lib.xengine_launch_qwen4_ungrouped_gemma_rmsnorm(
            x.data_ptr(),
            w.data_ptr(),
            out.data_ptr(),
            int(x.shape[0]),
            int(x.shape[-1]),
            float(eps),
            self._stream_ptr(x.device),
        )
        return out

    def hc_down_act(
        self,
        down_inj: torch.Tensor,
        low_out: torch.Tensor,
        inj_out: torch.Tensor | None = None,
    ) -> None:
        self._lib.xengine_launch_qwen4_hc_down_act(
            down_inj.data_ptr(),
            low_out.data_ptr(),
            0 if inj_out is None else inj_out.data_ptr(),
            int(down_inj.shape[0]),
            int(down_inj.shape[1]),
            int(low_out.shape[-1]),
            self._stream_ptr(down_inj.device),
        )

    def hc_up_mix_mean(
        self, up: torch.Tensor, h_norm: torch.Tensor, mixed_out: torch.Tensor
    ) -> torch.Tensor:
        self._lib.xengine_launch_qwen4_hc_up_mix_mean(
            up.data_ptr(),
            h_norm.data_ptr(),
            mixed_out.data_ptr(),
            int(up.shape[0]),
            int(mixed_out.shape[-1]),
            self._stream_ptr(up.device),
        )
        return mixed_out

    def hc_combine_and_rmsnorm(
        self,
        hyper: torch.Tensor,
        sub_out: torch.Tensor,
        inj: torch.Tensor,
        *,
        next_w: torch.Tensor | None = None,
        next_h_norm: torch.Tensor | None = None,
        eps: float = 1.0e-6,
    ) -> None:
        self._lib.xengine_launch_qwen4_hc_combine_and_rmsnorm(
            hyper.data_ptr(),
            sub_out.data_ptr(),
            inj.data_ptr(),
            0 if next_w is None else next_w.data_ptr(),
            0 if next_h_norm is None else next_h_norm.data_ptr(),
            int(hyper.shape[0]),
            int(sub_out.shape[-1]),
            float(eps),
            self._stream_ptr(hyper.device),
        )

    def ple_ngram_lookup(
        self,
        tokens: torch.Tensor,
        positions: torch.Tensor,
        qsl: torch.Tensor,
        req_slots: torch.Tensor,
        tok_hist: torch.Tensor,
        tok_triples: torch.Tensor,
        layer_mult: torch.Tensor,
        vocab_sizes: torch.Tensor,
        offsets: torch.Tensor,
        ngram_shard: torch.Tensor,
        out_emb: torch.Tensor,
        *,
        num_seqs: int,
        num_rows: int,
        row_start: int,
        row_end: int,
        eos_id: int,
        is_decode: bool,
        save_tok_hist: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self._lib.xengine_launch_qwen4_ple_ngram_lookup(
            tokens.data_ptr(),
            positions.data_ptr(),
            qsl.data_ptr(),
            req_slots.data_ptr(),
            tok_hist.data_ptr(),
            0 if save_tok_hist is None else save_tok_hist.data_ptr(),
            tok_triples.data_ptr(),
            layer_mult.data_ptr(),
            vocab_sizes.data_ptr(),
            offsets.data_ptr(),
            ngram_shard.data_ptr(),
            out_emb.data_ptr(),
            int(num_seqs),
            int(num_rows),
            int(row_start),
            int(row_end),
            int(eos_id),
            1 if is_decode else 0,
            1 if save_tok_hist is not None else 0,
            int(out_emb.shape[-1]),
            self._stream_ptr(tokens.device),
        )
        return out_emb

    def ple_signed_sqrt_gate_norm(
        self,
        key_raw: torch.Tensor,
        val: torch.Tensor,
        hyper: torch.Tensor,
        norm_key_w: torch.Tensor,
        norm_query_w: torch.Tensor,
        norm_conv_w: torch.Tensor,
        gv_out: torch.Tensor,
        gvn_out: torch.Tensor,
        *,
        eps: float = 1.0e-6,
    ) -> None:
        self._lib.xengine_launch_qwen4_ple_signed_sqrt_gate_norm(
            key_raw.data_ptr(),
            val.data_ptr(),
            hyper.data_ptr(),
            norm_key_w.data_ptr(),
            norm_query_w.data_ptr(),
            norm_conv_w.data_ptr(),
            gv_out.data_ptr(),
            gvn_out.data_ptr(),
            int(val.shape[0]),
            int(val.shape[-1]),
            float(eps),
            self._stream_ptr(val.device),
        )

    def ple_dilated_conv1d_add(
        self,
        gv: torch.Tensor,
        gvn: torch.Tensor,
        conv_w: torch.Tensor,
        conv_state: torch.Tensor,
        hyper: torch.Tensor,
        qsl: torch.Tensor,
        req_slots: torch.Tensor,
        positions: torch.Tensor,
        *,
        num_seqs: int,
        is_decode: bool,
        save_state: torch.Tensor | None = None,
    ) -> None:
        num_rows = int(gv.shape[0])
        hc_hidden = int(conv_state.shape[-1])
        if (
            not is_decode
            and save_state is None
            and num_rows >= 32
            and num_seqs <= 512
            and hasattr(self._lib, "xengine_launch_qwen4_ple_dilated_conv1d_add_prefill")
        ):
            self._lib.xengine_launch_qwen4_ple_dilated_conv1d_add_prefill(
                gv.data_ptr(),
                gvn.data_ptr(),
                conv_w.data_ptr(),
                conv_state.data_ptr(),
                hyper.data_ptr(),
                qsl.data_ptr(),
                req_slots.data_ptr(),
                positions.data_ptr(),
                int(num_seqs),
                num_rows,
                hc_hidden,
                self._stream_ptr(gv.device),
            )
            return
        self._lib.xengine_launch_qwen4_ple_dilated_conv1d_add(
            gv.data_ptr(),
            gvn.data_ptr(),
            conv_w.data_ptr(),
            conv_state.data_ptr(),
            0 if save_state is None else save_state.data_ptr(),
            hyper.data_ptr(),
            qsl.data_ptr(),
            req_slots.data_ptr(),
            positions.data_ptr(),
            int(num_seqs),
            hc_hidden,
            1 if is_decode else 0,
            1 if save_state is not None else 0,
            self._stream_ptr(gv.device),
        )

    def gdn_conv1d(
        self,
        qkvzba: torch.Tensor,
        conv_w: torch.Tensor,
        conv_states: torch.Tensor,
        out: torch.Tensor,
        qsl: torch.Tensor,
        req_slots: torch.Tensor,
        positions: torch.Tensor,
        *,
        num_seqs: int,
        conv_dim: int,
        is_decode: bool,
        save_states: torch.Tensor | None = None,
        apc_conv_states: torch.Tensor | None = None,
        apc_src_rows: torch.Tensor | None = None,
        apc_dst_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        num_rows = int(qkvzba.shape[0])
        if (
            not is_decode
            and save_states is None
            and num_rows >= 32
            and num_seqs <= 512
        ):
            if (
                apc_conv_states is not None
                and apc_src_rows is not None
                and apc_dst_ids is not None
                and self.has_gdn_conv1d_prefill_apc
            ):
                num_apc_ckpts = int(apc_dst_ids.numel())
                self._lib.xengine_launch_qwen4_gdn_conv1d_prefill_apc(
                    qkvzba.data_ptr(),
                    conv_w.data_ptr(),
                    conv_states.data_ptr(),
                    out.data_ptr(),
                    qsl.data_ptr(),
                    req_slots.data_ptr(),
                    positions.data_ptr(),
                    apc_conv_states.data_ptr(),
                    apc_src_rows.data_ptr(),
                    apc_dst_ids.data_ptr(),
                    int(num_seqs),
                    num_rows,
                    num_apc_ckpts,
                    int(conv_dim),
                    int(qkvzba.shape[1]),
                    self._stream_ptr(qkvzba.device),
                )
                return out
            if hasattr(self._lib, "xengine_launch_qwen4_gdn_conv1d_prefill"):
                self._lib.xengine_launch_qwen4_gdn_conv1d_prefill(
                    qkvzba.data_ptr(),
                    conv_w.data_ptr(),
                    conv_states.data_ptr(),
                    out.data_ptr(),
                    qsl.data_ptr(),
                    req_slots.data_ptr(),
                    positions.data_ptr(),
                    int(num_seqs),
                    num_rows,
                    int(conv_dim),
                    int(qkvzba.shape[1]),
                    self._stream_ptr(qkvzba.device),
                )
                return out
        self._lib.xengine_launch_qwen4_gdn_conv1d(
            qkvzba.data_ptr(),
            conv_w.data_ptr(),
            conv_states.data_ptr(),
            0 if save_states is None else save_states.data_ptr(),
            out.data_ptr(),
            qsl.data_ptr(),
            req_slots.data_ptr(),
            positions.data_ptr(),
            int(num_seqs),
            int(conv_dim),
            int(qkvzba.shape[1]),
            1 if is_decode else 0,
            1 if save_states is not None else 0,
            self._stream_ptr(qkvzba.device),
        )
        return out

    def gdn_delta_recurrence_gated_norm(
        self,
        qkv_conv: torch.Tensor,
        qkvzba: torch.Tensor,
        ssm_states: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        norm_w: torch.Tensor,
        out: torch.Tensor,
        qsl: torch.Tensor,
        req_slots: torch.Tensor,
        positions: torch.Tensor,
        *,
        num_seqs: int,
        n_k: int,
        n_v: int,
        conv_dim: int,
        eps: float = 1.0e-6,
        gate_is_sigmoid: bool = True,
        is_decode: bool = True,
        save_ssm_states: torch.Tensor | None = None,
        save_ssm_deltas: torch.Tensor | None = None,
        apc_ssm_states: torch.Tensor | None = None,
        apc_save_row: torch.Tensor | None = None,
        apc_save_dst: torch.Tensor | None = None,
        y_raw: torch.Tensor | None = None,
        v_splits: int = 1,
    ) -> torch.Tensor:
        if (
            apc_ssm_states is not None
            and apc_save_row is not None
            and apc_save_dst is not None
            and self.has_gdn_delta_recurrence_splitv_apc
            and y_raw is not None
            and v_splits in (2, 4, 8)
            and n_v <= 32
        ):
            if save_ssm_deltas is not None and self.has_gdn_delta_recurrence_splitv_apc_delta:
                self._lib.xengine_launch_qwen4_gdn_delta_recurrence_splitv_apc_delta_gated_norm(
                    qkv_conv.data_ptr(),
                    qkvzba.data_ptr(),
                    ssm_states.data_ptr(),
                    0 if save_ssm_states is None else save_ssm_states.data_ptr(),
                    save_ssm_deltas.data_ptr(),
                    apc_ssm_states.data_ptr(),
                    apc_save_row.data_ptr(),
                    apc_save_dst.data_ptr(),
                    a_log.data_ptr(),
                    dt_bias.data_ptr(),
                    norm_w.data_ptr(),
                    y_raw.data_ptr(),
                    out.data_ptr(),
                    qsl.data_ptr(),
                    req_slots.data_ptr(),
                    positions.data_ptr(),
                    int(qkv_conv.shape[0]),
                    int(num_seqs),
                    int(n_k),
                    int(n_v),
                    int(conv_dim),
                    int(qkvzba.shape[1]),
                    float(eps),
                    1 if gate_is_sigmoid else 0,
                    1 if is_decode else 0,
                    1 if save_ssm_states is not None else 0,
                    int(v_splits),
                    self._stream_ptr(qkv_conv.device),
                )
                return out
            self._lib.xengine_launch_qwen4_gdn_delta_recurrence_splitv_apc_gated_norm(
                qkv_conv.data_ptr(),
                qkvzba.data_ptr(),
                ssm_states.data_ptr(),
                0 if save_ssm_states is None else save_ssm_states.data_ptr(),
                apc_ssm_states.data_ptr(),
                apc_save_row.data_ptr(),
                apc_save_dst.data_ptr(),
                a_log.data_ptr(),
                dt_bias.data_ptr(),
                norm_w.data_ptr(),
                y_raw.data_ptr(),
                out.data_ptr(),
                qsl.data_ptr(),
                req_slots.data_ptr(),
                positions.data_ptr(),
                int(qkv_conv.shape[0]),
                int(num_seqs),
                int(n_k),
                int(n_v),
                int(conv_dim),
                int(qkvzba.shape[1]),
                float(eps),
                1 if gate_is_sigmoid else 0,
                1 if is_decode else 0,
                1 if save_ssm_states is not None else 0,
                int(v_splits),
                self._stream_ptr(qkv_conv.device),
            )
            return out
        if (
            self.has_gdn_delta_recurrence_splitv
            and y_raw is not None
            and v_splits in (2, 4, 8)
            and n_v <= 32
        ):
            if save_ssm_deltas is not None and self.has_gdn_delta_recurrence_splitv_delta:
                self._lib.xengine_launch_qwen4_gdn_delta_recurrence_splitv_delta_gated_norm(
                    qkv_conv.data_ptr(),
                    qkvzba.data_ptr(),
                    ssm_states.data_ptr(),
                    0 if save_ssm_states is None else save_ssm_states.data_ptr(),
                    save_ssm_deltas.data_ptr(),
                    a_log.data_ptr(),
                    dt_bias.data_ptr(),
                    norm_w.data_ptr(),
                    y_raw.data_ptr(),
                    out.data_ptr(),
                    qsl.data_ptr(),
                    req_slots.data_ptr(),
                    positions.data_ptr(),
                    int(qkv_conv.shape[0]),
                    int(num_seqs),
                    int(n_k),
                    int(n_v),
                    int(conv_dim),
                    int(qkvzba.shape[1]),
                    float(eps),
                    1 if gate_is_sigmoid else 0,
                    1 if is_decode else 0,
                    1 if save_ssm_states is not None else 0,
                    int(v_splits),
                    self._stream_ptr(qkv_conv.device),
                )
                return out
            self._lib.xengine_launch_qwen4_gdn_delta_recurrence_splitv_gated_norm(
                qkv_conv.data_ptr(),
                qkvzba.data_ptr(),
                ssm_states.data_ptr(),
                0 if save_ssm_states is None else save_ssm_states.data_ptr(),
                a_log.data_ptr(),
                dt_bias.data_ptr(),
                norm_w.data_ptr(),
                y_raw.data_ptr(),
                out.data_ptr(),
                qsl.data_ptr(),
                req_slots.data_ptr(),
                positions.data_ptr(),
                int(qkv_conv.shape[0]),
                int(num_seqs),
                int(n_k),
                int(n_v),
                int(conv_dim),
                int(qkvzba.shape[1]),
                float(eps),
                1 if gate_is_sigmoid else 0,
                1 if is_decode else 0,
                1 if save_ssm_states is not None else 0,
                int(v_splits),
                self._stream_ptr(qkv_conv.device),
            )
            return out
        if save_ssm_deltas is not None and self.has_gdn_delta_recurrence_delta:
            self._lib.xengine_launch_qwen4_gdn_delta_recurrence_delta_gated_norm(
                qkv_conv.data_ptr(),
                qkvzba.data_ptr(),
                ssm_states.data_ptr(),
                0 if save_ssm_states is None else save_ssm_states.data_ptr(),
                save_ssm_deltas.data_ptr(),
                a_log.data_ptr(),
                dt_bias.data_ptr(),
                norm_w.data_ptr(),
                out.data_ptr(),
                qsl.data_ptr(),
                req_slots.data_ptr(),
                positions.data_ptr(),
                int(num_seqs),
                int(n_k),
                int(n_v),
                int(conv_dim),
                int(qkvzba.shape[1]),
                float(eps),
                1 if gate_is_sigmoid else 0,
                1 if is_decode else 0,
                1 if save_ssm_states is not None else 0,
                self._stream_ptr(qkv_conv.device),
            )
            return out
        self._lib.xengine_launch_qwen4_gdn_delta_recurrence_gated_norm(
            qkv_conv.data_ptr(),
            qkvzba.data_ptr(),
            ssm_states.data_ptr(),
            0 if save_ssm_states is None else save_ssm_states.data_ptr(),
            a_log.data_ptr(),
            dt_bias.data_ptr(),
            norm_w.data_ptr(),
            out.data_ptr(),
            qsl.data_ptr(),
            req_slots.data_ptr(),
            positions.data_ptr(),
            int(num_seqs),
            int(n_k),
            int(n_v),
            int(conv_dim),
            int(qkvzba.shape[1]),
            float(eps),
            1 if gate_is_sigmoid else 0,
            1 if is_decode else 0,
            1 if save_ssm_states is not None else 0,
            self._stream_ptr(qkv_conv.device),
        )
        return out

    def gdn_prefill_prep(
        self,
        qkv_conv: torch.Tensor,
        qkvzba: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        q_out: torch.Tensor,
        k_out: torch.Tensor,
        v_out: torch.Tensor,
        beta_out: torch.Tensor,
        g_out: torch.Tensor,
        *,
        n_k: int,
        n_v: int,
        conv_dim: int,
    ) -> None:
        self._lib.xengine_launch_qwen4_gdn_prefill_prep(
            qkv_conv.data_ptr(),
            qkvzba.data_ptr(),
            a_log.data_ptr(),
            dt_bias.data_ptr(),
            q_out.data_ptr(),
            k_out.data_ptr(),
            v_out.data_ptr(),
            beta_out.data_ptr(),
            g_out.data_ptr(),
            int(qkv_conv.shape[0]),
            int(n_k),
            int(n_v),
            int(conv_dim),
            int(qkvzba.shape[1]),
            self._stream_ptr(qkv_conv.device),
        )

    def gdn_wy_pack(
        self,
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        beta_in: torch.Tensor,
        g_in: torch.Tensor,
        q_nk_out: torch.Tensor,
        k_nk_out: torch.Tensor,
        k_beta_out: torch.Tensor,
        v_beta_out: torch.Tensor,
        k_decay_out: torch.Tensor,
        q_decay_out: torch.Tensor,
        g_cum_out: torch.Tensor,
        beta_out: torch.Tensor,
        g_last_exp_out: torch.Tensor,
        *,
        n_chunks: int,
        n_k: int,
        n_v: int,
        scale: float = 128.0**-0.5,
    ) -> None:
        self._lib.xengine_launch_qwen4_gdn_wy_pack(
            q_in.data_ptr(),
            k_in.data_ptr(),
            v_in.data_ptr(),
            beta_in.data_ptr(),
            g_in.data_ptr(),
            q_nk_out.data_ptr(),
            k_nk_out.data_ptr(),
            k_beta_out.data_ptr(),
            v_beta_out.data_ptr(),
            k_decay_out.data_ptr(),
            q_decay_out.data_ptr(),
            g_cum_out.data_ptr(),
            beta_out.data_ptr(),
            g_last_exp_out.data_ptr(),
            int(n_chunks),
            int(n_k),
            int(n_v),
            float(scale),
            self._stream_ptr(q_in.device),
        )

    def gdn_wy128_prep_schur(
        self,
        kk_in: torch.Tensor,
        qk_in: torch.Tensor,
        g_cum_in: torch.Tensor,
        beta_in: torch.Tensor,
        qk_causal_out: torch.Tensor,
        t16_even_out: torch.Tensor,
        t16_odd_out: torch.Tensor,
        neg_b16_out: torch.Tensor,
        neg_b32_out: torch.Tensor,
        neg_b64_out: torch.Tensor,
        *,
        n_chunks: int,
        n_k: int,
        n_v: int,
        scale: float = 128.0**-0.5,
    ) -> None:
        self._lib.xengine_launch_qwen4_gdn_wy128_prep_schur(
            kk_in.data_ptr(),
            qk_in.data_ptr(),
            g_cum_in.data_ptr(),
            beta_in.data_ptr(),
            qk_causal_out.data_ptr(),
            t16_even_out.data_ptr(),
            t16_odd_out.data_ptr(),
            neg_b16_out.data_ptr(),
            neg_b32_out.data_ptr(),
            neg_b64_out.data_ptr(),
            int(n_chunks),
            int(n_k),
            int(n_v),
            float(scale),
            int(kk_in.stride(0)),
            self._stream_ptr(kk_in.device),
        )

    def gdn_wy128_schur_wu_cube(
        self,
        zero128: torch.Tensor,
        t16_even: torch.Tensor,
        t16_odd: torch.Tensor,
        neg_b16: torch.Tensor,
        neg_b32: torch.Tensor,
        neg_b64: torch.Tensor,
        k_beta: torch.Tensor,
        v_beta: torch.Tensor,
        w_out: torch.Tensor,
        u_out: torch.Tensor,
        *,
        num_mats: int,
    ) -> None:
        self._lib.xengine_launch_qwen4_gdn_wy128_schur_wu_cube(
            zero128.data_ptr(),
            t16_even.data_ptr(),
            t16_odd.data_ptr(),
            neg_b16.data_ptr(),
            neg_b32.data_ptr(),
            neg_b64.data_ptr(),
            k_beta.data_ptr(),
            v_beta.data_ptr(),
            w_out.data_ptr(),
            u_out.data_ptr(),
            int(num_mats),
            self._stream_ptr(t16_even.device),
        )

    def gdn_wy128_mb_blk_reduce_cube(
        self,
        zero128: torch.Tensor,
        eye64: torch.Tensor,
        g_diag16: torch.Tensor,
        w_neg: torch.Tensor,
        u: torch.Tensor,
        k_decay: torch.Tensor,
        s_in: torch.Tensor,
        s_all: torch.Tensor,
        p_loc: torch.Tensor,
        *,
        n_chunks: int,
        n_v: int,
        blk_sz: int,
    ) -> None:
        self._lib.xengine_launch_qwen4_gdn_wy128_mb_blk_reduce_cube(
            zero128.data_ptr(),
            eye64.data_ptr(),
            g_diag16.data_ptr(),
            w_neg.data_ptr(),
            u.data_ptr(),
            k_decay.data_ptr(),
            s_in.data_ptr(),
            s_all.data_ptr(),
            p_loc.data_ptr(),
            int(n_chunks),
            int(n_v),
            int(blk_sz),
            self._stream_ptr(w_neg.device),
        )

    def gdn_wy128_blk_scan_cube(
        self,
        eye64: torch.Tensor,
        p_loc: torch.Tensor,
        s_all: torch.Tensor,
        s_in: torch.Tensor,
        *,
        n_chunks: int,
        n_v: int,
        blk_sz: int,
    ) -> None:
        self._lib.xengine_launch_qwen4_gdn_wy128_blk_scan_cube(
            eye64.data_ptr(),
            p_loc.data_ptr(),
            s_all.data_ptr(),
            s_in.data_ptr(),
            int(n_chunks),
            int(n_v),
            int(blk_sz),
            self._stream_ptr(s_all.device),
        )

    def gdn_wy128_prop_vny_cube(
        self,
        eye64: torch.Tensor,
        w_neg: torch.Tensor,
        u: torch.Tensor,
        q_decay: torch.Tensor,
        qkc: torch.Tensor,
        p_loc: torch.Tensor,
        s_all: torch.Tensor,
        y_out: torch.Tensor,
        *,
        n_chunks: int,
        n_v: int,
        blk_sz: int,
    ) -> None:
        self._lib.xengine_launch_qwen4_gdn_wy128_prop_vny_cube(
            eye64.data_ptr(),
            w_neg.data_ptr(),
            u.data_ptr(),
            q_decay.data_ptr(),
            qkc.data_ptr(),
            p_loc.data_ptr(),
            s_all.data_ptr(),
            y_out.data_ptr(),
            int(n_chunks),
            int(n_v),
            int(blk_sz),
            self._stream_ptr(w_neg.device),
        )

    def gdn_wy_pack_2x2_tril(
        self,
        l0: torch.Tensor,
        l1: torch.Tensor,
        off: torch.Tensor,
        dst_even: torch.Tensor,
        *,
        dst_odd: torch.Tensor | None = None,
        num_mats: int,
        s: int,
    ) -> None:
        self._lib.xengine_launch_qwen4_gdn_wy_pack_2x2_tril(
            l0.data_ptr(),
            l1.data_ptr(),
            off.data_ptr(),
            dst_even.data_ptr(),
            dst_odd.data_ptr() if dst_odd is not None else 0,
            int(num_mats),
            int(s),
            self._stream_ptr(l0.device),
        )

    def gdn_wy_unpack_add(
        self,
        y1: torch.Tensor,
        y2: torch.Tensor,
        y_out: torch.Tensor,
        *,
        n_chunks: int,
        n_v: int,
    ) -> None:
        self._lib.xengine_launch_qwen4_gdn_wy_unpack_add(
            y1.data_ptr(),
            y2.data_ptr(),
            y_out.data_ptr(),
            int(n_chunks),
            int(n_v),
            self._stream_ptr(y1.device),
        )

    def gdn_wy_pack_from_conv(
        self,
        qkv_conv: torch.Tensor,
        qkvzba: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
        q_nk_out: torch.Tensor,
        k_nk_out: torch.Tensor,
        k_beta_out: torch.Tensor,
        v_beta_out: torch.Tensor,
        k_decay_out: torch.Tensor,
        q_decay_out: torch.Tensor,
        g_cum_out: torch.Tensor,
        beta_out: torch.Tensor,
        g_last_exp_out: torch.Tensor,
        *,
        g_diag16_out: torch.Tensor | None = None,
        chunk_meta: torch.Tensor | None = None,
        valid_tokens: int,
        n_chunks: int,
        n_k: int,
        n_v: int,
        conv_dim: int,
        scale: float = 128.0**-0.5,
    ) -> None:
        self._lib.xengine_launch_qwen4_gdn_wy_pack_from_conv(
            qkv_conv.data_ptr(),
            qkvzba.data_ptr(),
            a_log.data_ptr(),
            dt_bias.data_ptr(),
            q_nk_out.data_ptr(),
            k_nk_out.data_ptr(),
            k_beta_out.data_ptr(),
            v_beta_out.data_ptr(),
            k_decay_out.data_ptr(),
            q_decay_out.data_ptr(),
            g_cum_out.data_ptr(),
            beta_out.data_ptr(),
            g_last_exp_out.data_ptr(),
            0 if g_diag16_out is None else g_diag16_out.data_ptr(),
            0 if chunk_meta is None else chunk_meta.data_ptr(),
            int(valid_tokens),
            int(n_chunks),
            int(n_k),
            int(n_v),
            int(conv_dim),
            int(qkvzba.shape[1]),
            float(scale),
            int(q_nk_out.stride(0)),
            self._stream_ptr(qkv_conv.device),
        )

    def gdn_wy_neg_add_diag(
        self,
        m: torch.Tensor,
        g_last_exp: torch.Tensor,
        *,
        num_mats: int,
        keep_mask: torch.Tensor | None = None,
        n_v: int = 1,
    ) -> None:
        if keep_mask is not None and self.has_gdn_wy_neg_add_diag_masked:
            self._lib.xengine_launch_qwen4_gdn_wy_neg_add_diag_masked(
                m.data_ptr(),
                g_last_exp.data_ptr(),
                keep_mask.data_ptr(),
                int(num_mats),
                int(n_v),
                self._stream_ptr(m.device),
            )
            return
        self._lib.xengine_launch_qwen4_gdn_wy_neg_add_diag(
            m.data_ptr(),
            g_last_exp.data_ptr(),
            int(num_mats),
            self._stream_ptr(m.device),
        )

    def gdn_wy_unpack_add_rmsnorm_gated(
        self,
        y1: torch.Tensor,
        y2: torch.Tensor | None,
        qkvzba: torch.Tensor,
        norm_w: torch.Tensor,
        out: torch.Tensor,
        *,
        chunk_meta: torch.Tensor | None = None,
        valid_tokens: int,
        n_chunks: int,
        n_v: int,
        conv_dim: int,
        eps: float = 1.0e-6,
        gate_is_sigmoid: bool = True,
    ) -> None:
        self._lib.xengine_launch_qwen4_gdn_wy_unpack_add_rmsnorm_gated(
            y1.data_ptr(),
            0 if y2 is None else y2.data_ptr(),
            qkvzba.data_ptr(),
            norm_w.data_ptr(),
            out.data_ptr(),
            0 if chunk_meta is None else chunk_meta.data_ptr(),
            int(valid_tokens),
            int(n_chunks),
            int(n_v),
            int(conv_dim),
            int(qkvzba.shape[1]),
            float(eps),
            1 if gate_is_sigmoid else 0,
            self._stream_ptr(y1.device),
        )

    def gdn_rmsnorm_gated(
        self,
        y: torch.Tensor,
        qkvzba: torch.Tensor,
        norm_w: torch.Tensor,
        out: torch.Tensor,
        *,
        n_v: int,
        conv_dim: int,
        eps: float = 1.0e-6,
        gate_is_sigmoid: bool = True,
    ) -> torch.Tensor:
        self._lib.xengine_launch_qwen4_gdn_rmsnorm_gated(
            y.data_ptr(),
            qkvzba.data_ptr(),
            norm_w.data_ptr(),
            out.data_ptr(),
            int(y.shape[0]),
            int(n_v),
            int(conv_dim),
            int(qkvzba.shape[1]),
            float(eps),
            1 if gate_is_sigmoid else 0,
            self._stream_ptr(y.device),
        )
        return out
