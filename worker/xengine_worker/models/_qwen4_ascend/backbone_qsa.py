# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Qwen Sparse Attention (QSA) layer forward path for Qwen4AscendStepRunner."""

from __future__ import annotations

from typing import Any
import numpy as np
import torch
from xengine_worker.kernels_ascend.dsv41_ascend_ops import dense_bf16_gemm
from xengine_worker.kernels_ascend.qwen4_ascend_ops import (
    QsaSparsePrefillPlan,
    choose_qsa_splitk,
    qwen4_qsa_prefill_dense_fia,
    qwen4_qsa_prefill_sparse_fia,
    qwen4_qsa_prologue_multimodal,
)
from xengine_worker.models._qwen4_common import QWEN4_LONGCTX_PREFILL_TILE_M
from xengine_worker.models._qwen4_ascend_weights import _Qwen4LayerWeights as _Qwen4LayerWeights

from xengine_worker.models._qwen4_ascend.weights_moe import _Qwen4WeightsMoeMixin

class _Qwen4BackboneQsaMixin(_Qwen4WeightsMoeMixin):
    def _forward_qsa_layer(
        self,
        *,
        lyr: _Qwen4LayerWeights,
        ax: torch.Tensor,
        rows: int,
        num_seqs: int,
        positions_npu: torch.Tensor,
        rope_positions_npu: torch.Tensor | None,
        req_slots_npu: torch.Tensor,
        tok_to_seq_npu: torch.Tensor,
        qsl_npu: torch.Tensor,
        block_table_npu: torch.Tensor,
        slot_mapping_npu: torch.Tensor,
        pos_np: np.ndarray,
        q_start_np: np.ndarray,
        is_decode: bool,
        is_verify: bool,
        is_longctx: bool,
        max_kv_len: int,
        qsa_num_splits_override: int,
        fia_decode_tasks: list[Any] | None,
        fia_decode_ws: torch.Tensor | None,
        fia_decode_kv_len: int,
        fia_verify_tasks: list[Any] | None,
        fia_verify_ws: torch.Tensor | None,
        fia_verify_kv_len: int,
        fia_verify_cu_q: list[int] | None,
        fia_sparse_tasks: list[Any] | None,
        fia_sparse_ws: torch.Tensor | None,
        fia_sparse_tiled_tasks: list[Any] | None,
        fia_sparse_tiled_ws: torch.Tensor | None,
        use_fia_prefill: bool,
        use_fused_contig_gather: bool,
        use_fused_cube_epi: bool,
        contig_bt_flat: torch.Tensor | None,
        prefill_cu_kv_lens: list[int] | None,
        prefill_kv_slots_i64: torch.Tensor | None,
        cu_q_lens_list: list[int] | None,
        kv_lens_list: list[int] | None,
        q_lens_list: list[int] | None,
        req_slots_list: list[int] | None,
        start_pos_list: list[int] | None,
        mm_cos_row: torch.Tensor | None,
        mm_sin_row: torch.Tensor | None,
        lc_cube_max_blks: int,
        lc_bt_flat: torch.Tensor | None,
        lc_idx_mask: torch.Tensor | None,
        lc_tile_n: int,
        lc_tile_row_mask: torch.Tensor | None,
        lc_tile_denom: torch.Tensor | None,
        lc_tile_min_pos: torch.Tensor | None,
        lc_tile_max_pos: torch.Tensor | None,
        lc_tile_future_mask: torch.Tensor | None,
        lc_tile_local_mask: torch.Tensor | None,
        lc_tile_tts: torch.Tensor | None,
        qsa_sparse_prefill_plan: QsaSparsePrefillPlan | None,
    ) -> torch.Tensor:
        ops = self.ops
        assert lyr.qsa is not None
        qsa = lyr.qsa
        ql = qsa.qsa_idx
        qkv_dim = int(qsa.w_qkv_idx_t.shape[1])
        qkv_need = rows * qkv_dim
        qkv_idx_out = (
            self.qkv_proj_buf.view(-1)[:qkv_need].view(rows, qkv_dim)
            if qkv_need <= self.qkv_proj_buf.numel()
            else None
        )
        qkv_idx = dense_bf16_gemm(ax, qsa.w_qkv_idx_t, out=qkv_idx_out)
        q_b = self.q_buf[:rows]
        g_b = self.gate_buf[:rows]
        iq_b = self.idx_q_buf[:rows]
        if (mm_cos_row is not None and mm_sin_row is not None) or (
            rope_positions_npu is not None
        ):
            qwen4_qsa_prologue_multimodal(
                qkv_idx,
                qsa.q_norm_w,
                qsa.k_norm_w,
                qsa.idx_q_norm_w,
                qsa.idx_k_norm_w,
                self.cos_sin_table,
                positions_npu,
                slot_mapping_npu,
                qsl_npu,
                req_slots_npu,
                q_b,
                g_b,
                iq_b,
                self.k_caches[ql],
                self.v_caches[ql],
                self.idx_k_tails[ql],
                self.idx_k_comp_caches[ql],
                num_seqs=num_seqs,
                n_q=self.n_q_local,
                n_kv=self.n_kv_local,
                eps=self.eps,
                is_decode=is_decode,
                save_idx_k_tails=self.save_idx_k_tails[ql] if is_verify else None,
                mm_cos_row=mm_cos_row,
                mm_sin_row=mm_sin_row,
                rope_positions=rope_positions_npu,
                pos_np=pos_np,
                rope_pos_np=(
                    self.rope_positions_cpu[:rows].numpy()
                    if rope_positions_npu is not None
                    else pos_np
                ),
                slot_mapping_np=self.slot_mapping_cpu[:rows].numpy(),
                qsl_np=q_start_np,
                req_slots_np=req_slots_list,
            )
        else:
            ops.qsa_prologue(
                qkv_idx,
                qsa.q_norm_w,
                qsa.k_norm_w,
                qsa.idx_q_norm_w,
                qsa.idx_k_norm_w,
                self.cos_sin_table,
                positions_npu,
                slot_mapping_npu,
                qsl_npu,
                req_slots_npu,
                q_b,
                g_b,
                iq_b,
                self.k_caches[ql],
                self.v_caches[ql],
                self.idx_k_tails[ql],
                self.idx_k_comp_caches[ql],
                num_seqs=num_seqs,
                n_q=self.n_q_local,
                n_kv=self.n_kv_local,
                eps=self.eps,
                is_decode=is_decode,
                save_idx_k_tails=self.save_idx_k_tails[ql] if is_verify else None,
            )
        attn_heads = self.attn_out_buf[:rows]
        if use_fia_prefill:
            assert cu_q_lens_list is not None and kv_lens_list is not None
            attn_heads = qwen4_qsa_prefill_dense_fia(
                ops,
                q_b,
                g_b,
                self.k_caches[ql],
                self.v_caches[ql],
                block_table_npu,
                cu_q_lens_list,
                kv_lens_list,
                self.fia_causal_mask,
                num_heads=self.n_q_local,
                num_kv_heads=1,
                block_size=self.page_block_tokens,
                sm_scale=self.sm_scale,
                use_contig_kv=self.use_fia_contig_kv,
                kv_slots_i64=prefill_kv_slots_i64,
                cu_kv_lens=prefill_cu_kv_lens,
            )
        elif fia_decode_ws is not None:
            kv_cap = [fia_decode_kv_len] * rows
            g_q = self.n_q_per_kv
            for kh in range(self.n_kv_local):
                if self.n_kv_local > 1:
                    assert self.q_kv_sub_buf is not None and self.attn_kv_sub_buf is not None
                    k_3d = self.k_caches[ql, kh]
                    v_3d = self.v_caches[ql, kh]
                    q_kh = self.q_kv_sub_buf[kh, :rows]
                    q_kh.copy_(q_b[:, kh * g_q : (kh + 1) * g_q])
                    out_kh = self.attn_kv_sub_buf[kh, :rows]
                else:
                    k_3d = self.k_caches[ql].view(
                        self.k_caches.shape[1], self.page_block_tokens, self.cfg.head_dim
                    )
                    v_3d = self.v_caches[ql].view(
                        self.v_caches.shape[1], self.page_block_tokens, self.cfg.head_dim
                    )
                    q_kh = q_b
                    out_kh = attn_heads
                q_4d = q_kh.unsqueeze(1)
                out_4d = out_kh.unsqueeze(1)
                if self.use_fia_contig_kv:
                    assert (
                        self._fia_contig_k_buf is not None
                        and self._fia_contig_v_buf is not None
                    )
                    k_g = self._fia_contig_k_buf[:rows]
                    v_g = self._fia_contig_v_buf[:rows]
                    if use_fused_contig_gather:
                        ops.qsa_gather_contig_kv(
                            k_3d,
                            v_3d,
                            block_table_npu[:rows],
                            positions_npu[:rows],
                            k_g,
                            v_g,
                            row_stride=1,
                        )
                    else:
                        assert contig_bt_flat is not None
                        torch.index_select(
                            k_3d,
                            0,
                            contig_bt_flat,
                            out=k_g.view(
                                rows * self._fia_contig_max_pages,
                                self.page_block_tokens,
                                self.cfg.head_dim,
                            ),
                        )
                        torch.index_select(
                            v_3d,
                            0,
                            contig_bt_flat,
                            out=v_g.view(
                                rows * self._fia_contig_max_pages,
                                self.page_block_tokens,
                                self.cfg.head_dim,
                            ),
                        )
                    if fia_decode_tasks is not None:
                        cs = torch.npu.current_stream()
                        ev = torch.npu.ExternalEvent()
                        ev.wait(cs)
                        ev.reset(cs)
                        torch.npu.graph_task_group_begin(cs)
                        torch.ops.npu.npu_fused_infer_attention_score.out(
                            q_4d,
                            k_g,
                            v_g,
                            num_heads=g_q,
                            num_key_value_heads=1,
                            input_layout="BSND",
                            scale=self.sm_scale,
                            actual_seq_lengths_kv=kv_cap,
                            workspace=fia_decode_ws,
                            out=[out_4d, self.fia_lse_empty],
                        )
                        handle = torch.npu.graph_task_group_end(cs)
                        fia_decode_tasks.append(
                            (handle, ev, q_4d, k_g, v_g, block_table_npu, out_4d)
                        )
                    else:
                        torch.ops.npu.npu_fused_infer_attention_score.out(
                            q_4d,
                            k_g,
                            v_g,
                            num_heads=g_q,
                            num_key_value_heads=1,
                            input_layout="BSND",
                            scale=self.sm_scale,
                            actual_seq_lengths_kv=kv_cap,
                            workspace=fia_decode_ws,
                            out=[out_4d, self.fia_lse_empty],
                        )
                elif fia_decode_tasks is not None:
                    cs = torch.npu.current_stream()
                    ev = torch.npu.ExternalEvent()
                    ev.wait(cs)
                    ev.reset(cs)
                    torch.npu.graph_task_group_begin(cs)
                    torch.ops.npu.npu_fused_infer_attention_score.out(
                        q_4d,
                        k_3d,
                        v_3d,
                        num_heads=g_q,
                        num_key_value_heads=1,
                        input_layout="BSND",
                        scale=self.sm_scale,
                        block_table=block_table_npu,
                        block_size=self.page_block_tokens,
                        actual_seq_lengths_kv=kv_cap,
                        workspace=fia_decode_ws,
                        out=[out_4d, self.fia_lse_empty],
                    )
                    handle = torch.npu.graph_task_group_end(cs)
                    fia_decode_tasks.append(
                        (handle, ev, q_4d, k_3d, v_3d, block_table_npu, out_4d)
                    )
                else:
                    torch.ops.npu.npu_fused_infer_attention_score.out(
                        q_4d,
                        k_3d,
                        v_3d,
                        num_heads=g_q,
                        num_key_value_heads=1,
                        input_layout="BSND",
                        scale=self.sm_scale,
                        block_table=block_table_npu,
                        block_size=self.page_block_tokens,
                        actual_seq_lengths_kv=kv_cap,
                        workspace=fia_decode_ws,
                        out=[out_4d, self.fia_lse_empty],
                    )
                if self.n_kv_local > 1:
                    attn_heads[:, kh * g_q : (kh + 1) * g_q].copy_(out_kh)
            ops.qsa_sigmoid_gate_mul(attn_heads, g_b, attn_heads)
        elif fia_verify_ws is not None and fia_verify_cu_q is not None:
            kv_cap = [fia_verify_kv_len] * num_seqs
            g_q = self.n_q_per_kv
            for kh in range(self.n_kv_local):
                if self.n_kv_local > 1:
                    assert self.q_kv_sub_buf is not None and self.attn_kv_sub_buf is not None
                    k_3d = self.k_caches[ql, kh]
                    v_3d = self.v_caches[ql, kh]
                    q_kh = self.q_kv_sub_buf[kh, :rows]
                    q_kh.copy_(q_b[:, kh * g_q : (kh + 1) * g_q])
                    out_kh = self.attn_kv_sub_buf[kh, :rows]
                else:
                    k_3d = self.k_caches[ql].view(
                        self.k_caches.shape[1], self.page_block_tokens, self.cfg.head_dim
                    )
                    v_3d = self.v_caches[ql].view(
                        self.v_caches.shape[1], self.page_block_tokens, self.cfg.head_dim
                    )
                    q_kh = q_b
                    out_kh = attn_heads
                if self.use_fia_contig_kv:
                    assert (
                        self._fia_contig_k_buf is not None
                        and self._fia_contig_v_buf is not None
                    )
                    width_v = rows // num_seqs
                    q_4d = q_kh.view(num_seqs, width_v, g_q, self.cfg.head_dim)
                    out_4d = out_kh.view(num_seqs, width_v, g_q, self.cfg.head_dim)
                    k_g = self._fia_contig_k_buf[:num_seqs]
                    v_g = self._fia_contig_v_buf[:num_seqs]
                    if use_fused_contig_gather:
                        ops.qsa_gather_contig_kv(
                            k_3d,
                            v_3d,
                            block_table_npu[:num_seqs],
                            positions_npu[:rows],
                            k_g,
                            v_g,
                            row_stride=width_v,
                        )
                    else:
                        assert contig_bt_flat is not None
                        torch.index_select(
                            k_3d,
                            0,
                            contig_bt_flat,
                            out=k_g.view(
                                num_seqs * self._fia_contig_max_pages,
                                self.page_block_tokens,
                                self.cfg.head_dim,
                            ),
                        )
                        torch.index_select(
                            v_3d,
                            0,
                            contig_bt_flat,
                            out=v_g.view(
                                num_seqs * self._fia_contig_max_pages,
                                self.page_block_tokens,
                                self.cfg.head_dim,
                            ),
                        )
                    q_lens_v = [width_v] * num_seqs
                    if fia_verify_tasks is not None:
                        cs = torch.npu.current_stream()
                        ev = torch.npu.ExternalEvent()
                        ev.wait(cs)
                        ev.reset(cs)
                        torch.npu.graph_task_group_begin(cs)
                        torch.ops.npu.npu_fused_infer_attention_score.out(
                            q_4d,
                            k_g,
                            v_g,
                            num_heads=g_q,
                            num_key_value_heads=1,
                            input_layout="BSND",
                            scale=self.sm_scale,
                            actual_seq_lengths=q_lens_v,
                            actual_seq_lengths_kv=kv_cap,
                            atten_mask=self.fia_causal_mask,
                            sparse_mode=3,
                            workspace=fia_verify_ws,
                            out=[out_4d, self.fia_lse_empty],
                        )
                        handle = torch.npu.graph_task_group_end(cs)
                        fia_verify_tasks.append(
                            (handle, ev, q_4d, k_g, v_g, block_table_npu, out_4d)
                        )
                    else:
                        torch.ops.npu.npu_fused_infer_attention_score.out(
                            q_4d,
                            k_g,
                            v_g,
                            num_heads=g_q,
                            num_key_value_heads=1,
                            input_layout="BSND",
                            scale=self.sm_scale,
                            actual_seq_lengths=q_lens_v,
                            actual_seq_lengths_kv=kv_cap,
                            atten_mask=self.fia_causal_mask,
                            sparse_mode=3,
                            workspace=fia_verify_ws,
                            out=[out_4d, self.fia_lse_empty],
                        )
                elif fia_verify_tasks is not None:
                    cs = torch.npu.current_stream()
                    ev = torch.npu.ExternalEvent()
                    ev.wait(cs)
                    ev.reset(cs)
                    torch.npu.graph_task_group_begin(cs)
                    torch.ops.npu.npu_fused_infer_attention_score.out(
                        q_kh,
                        k_3d,
                        v_3d,
                        num_heads=g_q,
                        num_key_value_heads=1,
                        input_layout="TND",
                        scale=self.sm_scale,
                        block_table=block_table_npu,
                        block_size=self.page_block_tokens,
                        actual_seq_lengths=fia_verify_cu_q,
                        actual_seq_lengths_kv=kv_cap,
                        atten_mask=self.fia_causal_mask,
                        sparse_mode=3,
                        workspace=fia_verify_ws,
                        out=[out_kh, self.fia_lse_empty],
                    )
                    handle = torch.npu.graph_task_group_end(cs)
                    fia_verify_tasks.append(
                        (handle, ev, q_kh, k_3d, v_3d, block_table_npu, out_kh)
                    )
                else:
                    torch.ops.npu.npu_fused_infer_attention_score.out(
                        q_kh,
                        k_3d,
                        v_3d,
                        num_heads=g_q,
                        num_key_value_heads=1,
                        input_layout="TND",
                        scale=self.sm_scale,
                        block_table=block_table_npu,
                        block_size=self.page_block_tokens,
                        actual_seq_lengths=fia_verify_cu_q,
                        actual_seq_lengths_kv=kv_cap,
                        atten_mask=self.fia_causal_mask,
                        sparse_mode=3,
                        workspace=fia_verify_ws,
                        out=[out_kh, self.fia_lse_empty],
                    )
                if self.n_kv_local > 1:
                    attn_heads[:, kh * g_q : (kh + 1) * g_q].copy_(out_kh)
            ops.qsa_sigmoid_gate_mul(attn_heads, g_b, attn_heads)
        elif (
            fia_sparse_tiled_ws is not None
            and lc_tile_n > 0
            and lc_bt_flat is not None
            and lc_tile_row_mask is not None
            and lc_tile_denom is not None
            and lc_tile_min_pos is not None
            and lc_tile_max_pos is not None
            and (
                use_fused_cube_epi
                or (lc_tile_future_mask is not None and lc_tile_local_mask is not None)
            )
            and lc_tile_tts is not None
            and lc_tile_n <= self.sparse_k_buf.shape[0]
        ):
            _tm = QWEN4_LONGCTX_PREFILL_TILE_M
            st_q = (
                (
                    iq_b.view(
                        lc_tile_n,
                        _tm,
                        self.cfg.indexer_n_heads,
                        self.cfg.indexer_head_dim,
                    ).float()
                    * lc_tile_row_mask
                ).sum(dim=1)
                / lc_tile_denom
            ).to(torch.bfloat16)
            k_flat = torch.index_select(
                self.idx_k_comp_caches[ql], 0, lc_bt_flat
            ).view(lc_cube_max_blks, self.cfg.indexer_head_dim)
            dots = torch.mm(
                st_q.reshape(
                    lc_tile_n * self.cfg.indexer_n_heads, self.cfg.indexer_head_dim
                ),
                k_flat.transpose(0, 1),
            )
            if use_fused_cube_epi:
                sc_need = lc_tile_n * lc_cube_max_blks
                sc_buf = (
                    self.idx_scores_buf.view(-1)[:sc_need].view(
                        lc_tile_n, lc_cube_max_blks
                    )
                    if sc_need <= self.idx_scores_buf.numel()
                    else torch.empty(
                        (lc_tile_n, lc_cube_max_blks),
                        dtype=torch.float32,
                        device=self.device,
                    )
                )
                ops.qsa_cube_idx_score_epilogue(
                    dots, lc_tile_max_pos, sc_buf, min_pos=lc_tile_min_pos
                )
            else:
                assert lc_tile_future_mask is not None and lc_tile_local_mask is not None
                sc_buf = (
                    torch.relu(dots.float())
                    .view(lc_tile_n, self.cfg.indexer_n_heads, lc_cube_max_blks)
                    .sum(dim=1)
                )
                sc_buf.masked_fill_(lc_tile_future_mask, -1.0e30)
                sc_buf.masked_fill_(lc_tile_local_mask, 1.0e20)
            _, topk_b = torch.topk(
                sc_buf, k=self.topk_blocks, dim=-1, largest=True, sorted=False
            )
            sparse_blks = topk_b.to(torch.int32)
            if ops.has_qsa_tile_mean_and_sort and self.topk_blocks <= 1024:
                ops.qsa_sort_int32_rows(sparse_blks, sparse_blks)
            else:
                sparse_blks, _ = torch.sort(sparse_blks, dim=-1)
            k_sp = self.sparse_k_buf[:lc_tile_n]
            v_sp = self.sparse_v_buf[:lc_tile_n]
            q_cap = [_tm] * lc_tile_n
            kv_cap = [self.sparse_kv_stride] * lc_tile_n
            g_q = self.n_q_per_kv
            for kh in range(self.n_kv_local):
                if self.n_kv_local > 1:
                    assert (
                        self.q_kv_sub_buf is not None
                        and self.attn_kv_sub_buf is not None
                    )
                    k_src = self.k_caches[ql, kh]
                    v_src = self.v_caches[ql, kh]
                    q_kh = self.q_kv_sub_buf[kh, :rows]
                    q_kh.copy_(q_b[:, kh * g_q : (kh + 1) * g_q])
                    out_kh = self.attn_kv_sub_buf[kh, :rows]
                else:
                    k_src = self.k_caches[ql]
                    v_src = self.v_caches[ql]
                    q_kh = q_b
                    out_kh = attn_heads
                ops.qsa_gather_sparse_kv(
                    k_src,
                    v_src,
                    block_table_npu,
                    lc_tile_max_pos,
                    lc_tile_tts,
                    sparse_blks,
                    k_sp,
                    v_sp,
                )
                q_4d = q_kh.view(lc_tile_n, _tm, g_q, self.cfg.head_dim)
                out_4d = out_kh.view(lc_tile_n, _tm, g_q, self.cfg.head_dim)
                if fia_sparse_tiled_tasks is not None:
                    cs = torch.npu.current_stream()
                    ev = torch.npu.ExternalEvent()
                    ev.wait(cs)
                    ev.reset(cs)
                    torch.npu.graph_task_group_begin(cs)
                    torch.ops.npu.npu_fused_infer_attention_score.out(
                        q_4d,
                        k_sp,
                        v_sp,
                        num_heads=g_q,
                        num_key_value_heads=1,
                        input_layout="BSND",
                        scale=self.sm_scale,
                        actual_seq_lengths=q_cap,
                        actual_seq_lengths_kv=kv_cap,
                        atten_mask=self.fia_causal_mask,
                        sparse_mode=3,
                        workspace=fia_sparse_tiled_ws,
                        out=[out_4d, self.fia_lse_empty],
                    )
                    handle = torch.npu.graph_task_group_end(cs)
                    fia_sparse_tiled_tasks.append((handle, ev, q_4d, k_sp, v_sp, out_4d))
                else:
                    torch.ops.npu.npu_fused_infer_attention_score.out(
                        q_4d,
                        k_sp,
                        v_sp,
                        num_heads=g_q,
                        num_key_value_heads=1,
                        input_layout="BSND",
                        scale=self.sm_scale,
                        actual_seq_lengths=q_cap,
                        actual_seq_lengths_kv=kv_cap,
                        atten_mask=self.fia_causal_mask,
                        sparse_mode=3,
                        workspace=fia_sparse_tiled_ws,
                        out=[out_4d, self.fia_lse_empty],
                    )
                if self.n_kv_local > 1:
                    attn_heads[:, kh * g_q : (kh + 1) * g_q].copy_(out_kh)
            ops.qsa_sigmoid_gate_mul(attn_heads, g_b, attn_heads)
        elif (
            self.has_fia_paged_op
            and is_longctx
            and not is_decode
            and not is_verify
            and q_lens_list is not None
            and start_pos_list is not None
            and rows >= 64
        ):
            attn_heads = qwen4_qsa_prefill_sparse_fia(
                ops,
                q_b,
                g_b,
                iq_b,
                self.k_caches[ql],
                self.v_caches[ql],
                self.idx_k_comp_caches[ql],
                block_table_npu,
                q_lens_list,
                start_pos_list,
                self.fia_causal_mask,
                self.sparse_k_buf,
                self.sparse_v_buf,
                num_heads=self.n_q_local,
                sm_scale=self.sm_scale,
                topk_blocks=self.topk_blocks,
                sparse_plan=qsa_sparse_prefill_plan,
                out_buf=attn_heads,
            )
        else:
            sparse_blks: torch.Tensor | None = None
            if is_longctx:
                if lc_bt_flat is not None and (
                    use_fused_cube_epi or lc_idx_mask is not None
                ):
                    if num_seqs == 1:
                        k_flat = torch.index_select(
                            self.idx_k_comp_caches[ql], 0, lc_bt_flat
                        ).view(lc_cube_max_blks, self.cfg.indexer_head_dim)
                        dots = torch.mm(
                            iq_b.view(
                                rows * self.cfg.indexer_n_heads,
                                self.cfg.indexer_head_dim,
                            ),
                            k_flat.transpose(0, 1),
                        )
                    else:
                        k_flat = torch.index_select(
                            self.idx_k_comp_caches[ql], 0, lc_bt_flat
                        ).view(num_seqs, lc_cube_max_blks, self.cfg.indexer_head_dim)
                        iq_grp = iq_b.view(
                            num_seqs,
                            (rows // num_seqs) * self.cfg.indexer_n_heads,
                            self.cfg.indexer_head_dim,
                        )
                        dots = torch.bmm(iq_grp, k_flat.transpose(1, 2))
                    if use_fused_cube_epi:
                        sc_need = rows * lc_cube_max_blks
                        sc_buf = (
                            self.idx_scores_buf.view(-1)[:sc_need].view(
                                rows, lc_cube_max_blks
                            )
                            if sc_need <= self.idx_scores_buf.numel()
                            else torch.empty(
                                (rows, lc_cube_max_blks),
                                dtype=torch.float32,
                                device=self.device,
                            )
                        )
                        ops.qsa_cube_idx_score_epilogue(dots, positions_npu, sc_buf)
                    else:
                        assert lc_idx_mask is not None
                        sc_buf = (
                            torch.relu(dots.float())
                            .view(rows, self.cfg.indexer_n_heads, lc_cube_max_blks)
                            .sum(dim=1)
                        )
                        sc_buf.masked_fill_(lc_idx_mask, -1.0e30)
                    _, topk_b = torch.topk(
                        sc_buf, k=self.topk_blocks, dim=-1, largest=True, sorted=False
                    )
                    sparse_blks = topk_b.to(torch.int32)
                else:
                    max_blks = max(
                        self.topk_blocks, min(self.max_idx_blocks, max_kv_len // 4)
                    )
                    if (
                        rows <= self.idx_scores_buf.shape[0]
                        and max_blks <= self.idx_scores_buf.shape[1]
                    ):
                        sc_buf = self.idx_scores_buf[:rows, :max_blks]
                    else:
                        sc_buf = torch.empty(
                            (rows, max_blks), dtype=torch.float32, device=self.device
                        )
                    ops.qsa_idx_score(
                        iq_b,
                        self.idx_k_comp_caches[ql],
                        block_table_npu,
                        positions_npu,
                        tok_to_seq_npu,
                        sc_buf,
                    )
                    _, topk_b = torch.topk(
                        sc_buf, k=self.topk_blocks, dim=-1, largest=True, sorted=False
                    )
                    sparse_blks = topk_b.to(torch.int32)
            if fia_sparse_ws is not None and sparse_blks is not None and rows <= self.sparse_k_buf.shape[0]:
                k_sp = self.sparse_k_buf[:rows]
                v_sp = self.sparse_v_buf[:rows]
                kv_cap = [self.sparse_kv_stride] * rows
                g_q = self.n_q_per_kv
                for kh in range(self.n_kv_local):
                    if self.n_kv_local > 1:
                        assert self.q_kv_sub_buf is not None and self.attn_kv_sub_buf is not None
                        k_src = self.k_caches[ql, kh]
                        v_src = self.v_caches[ql, kh]
                        q_kh = self.q_kv_sub_buf[kh, :rows]
                        q_kh.copy_(q_b[:, kh * g_q : (kh + 1) * g_q])
                        out_kh = self.attn_kv_sub_buf[kh, :rows]
                    else:
                        k_src = self.k_caches[ql]
                        v_src = self.v_caches[ql]
                        q_kh = q_b
                        out_kh = attn_heads
                    ops.qsa_gather_sparse_kv(
                        k_src,
                        v_src,
                        block_table_npu,
                        positions_npu,
                        tok_to_seq_npu,
                        sparse_blks,
                        k_sp,
                        v_sp,
                    )
                    q_4d = q_kh.unsqueeze(1)
                    out_4d = out_kh.unsqueeze(1)
                    if fia_sparse_tasks is not None:
                        cs = torch.npu.current_stream()
                        ev = torch.npu.ExternalEvent()
                        ev.wait(cs)
                        ev.reset(cs)
                        torch.npu.graph_task_group_begin(cs)
                        torch.ops.npu.npu_fused_infer_attention_score.out(
                            q_4d,
                            k_sp,
                            v_sp,
                            num_heads=g_q,
                            num_key_value_heads=1,
                            input_layout="BSND",
                            scale=self.sm_scale,
                            actual_seq_lengths_kv=kv_cap,
                            workspace=fia_sparse_ws,
                            out=[out_4d, self.fia_lse_empty],
                        )
                        handle = torch.npu.graph_task_group_end(cs)
                        fia_sparse_tasks.append((handle, ev, q_4d, k_sp, v_sp, out_4d))
                    else:
                        torch.ops.npu.npu_fused_infer_attention_score.out(
                            q_4d,
                            k_sp,
                            v_sp,
                            num_heads=g_q,
                            num_key_value_heads=1,
                            input_layout="BSND",
                            scale=self.sm_scale,
                            actual_seq_lengths_kv=kv_cap,
                            workspace=fia_sparse_ws,
                            out=[out_4d, self.fia_lse_empty],
                        )
                    if self.n_kv_local > 1:
                        attn_heads[:, kh * g_q : (kh + 1) * g_q].copy_(out_kh)
                ops.qsa_sigmoid_gate_mul(attn_heads, g_b, attn_heads)
            else:
                if not self._qsa_splitk_allowed:
                    num_splits = 1
                else:
                    num_splits = (
                        qsa_num_splits_override
                        if qsa_num_splits_override > 0
                        else choose_qsa_splitk(rows, max_kv_len, ops._aiv_cores)
                    )
                ops.qsa_paged_gqa_gated(
                    q_b,
                    g_b,
                    self.k_caches[ql],
                    self.v_caches[ql],
                    block_table_npu,
                    positions_npu,
                    tok_to_seq_npu,
                    attn_heads,
                    sparse_blks=sparse_blks,
                    part_o=self.gqa_part_o,
                    part_m=self.gqa_part_m,
                    part_l=self.gqa_part_l,
                    num_splits=num_splits,
                    sm_scale=self.sm_scale,
                )
        attn_partial = dense_bf16_gemm(
            attn_heads.reshape(rows, self.q_out_local_dim),
            qsa.w_o_t,
            out=self.attn_partial_buf[:rows],
        )
        return attn_partial
