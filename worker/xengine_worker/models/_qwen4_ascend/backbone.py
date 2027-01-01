# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Backbone forward driver (PLE, GDN, QSA dispatch, and MoE residual) for Qwen4AscendStepRunner."""

from __future__ import annotations

from typing import Any
import numpy as np
import torch
import torch.nn.functional as F
from xengine_worker.kernels_ascend.dsv41_ascend_ops import dense_bf16_gemm
from xengine_worker.kernels_ascend.qwen4_ascend_ops import (
    QsaSparsePrefillPlan,
    Qwen4WyPrefillGroup,
    build_qwen4_contig_kv_slots_i64,
    build_qwen4_qsa_sparse_prefill_plan,
    build_qwen4_wy_prefill_plan,
    qwen4_gdn_chunk_prefill_npu,
    qwen4_gdn_wy_prefill_npu,
)
from xengine_worker.models._qwen4_common import (
    QWEN4_LONGCTX_PREFILL_TILE_M,
    choose_qwen4_gdn_v_splits,
    should_use_qwen4_fused_apc_gdn_conv_save,
)
from xengine_worker.models._qwen4_ascend_weights import _ApcStepPlan as _ApcStepPlan
from xengine_worker.multimodal import merge_qwen4_multimodal_prefill

from xengine_worker.models._qwen4_ascend.backbone_qsa import _Qwen4BackboneQsaMixin

class _Qwen4BackboneMixin(_Qwen4BackboneQsaMixin):
    def _forward_backbone(
        self,
        *,
        tokens_npu: torch.Tensor,
        positions_npu: torch.Tensor,
        req_slots_npu: torch.Tensor,
        slot_mapping_npu: torch.Tensor,
        block_table_npu: torch.Tensor,
        qsl_npu: torch.Tensor,
        tok_to_seq_npu: torch.Tensor,
        rows: int,
        num_seqs: int,
        is_decode: bool,
        is_verify: bool,
        is_longctx: bool,
        max_kv_len: int,
        capture_multi_hidden: bool,
        req_slots_list: list[int] | None = None,
        q_lens_list: list[int] | None = None,
        start_pos_list: list[int] | None = None,
        cu_q_lens_list: list[int] | None = None,
        kv_lens_list: list[int] | None = None,
        fia_decode_ws: torch.Tensor | None = None,
        fia_decode_tasks: list[Any] | None = None,
        fia_decode_kv_len: int = 0,
        fia_verify_ws: torch.Tensor | None = None,
        fia_verify_tasks: list[Any] | None = None,
        fia_verify_cu_q: list[int] | None = None,
        fia_verify_kv_len: int = 0,
        fia_sparse_ws: torch.Tensor | None = None,
        fia_sparse_tasks: list[Any] | None = None,
        fia_sparse_tiled_ws: torch.Tensor | None = None,
        fia_sparse_tiled_tasks: list[Any] | None = None,
        sample_last_row_npu: torch.Tensor | None = None,
        qsa_num_splits_override: int = 0,
        apc_save_ids_np: np.ndarray | None = None,
        lcp_apc_save_row_npu: torch.Tensor | None = None,
        lcp_apc_save_dst_npu: torch.Tensor | None = None,
        q_start_np: np.ndarray | None = None,
        slot_np: np.ndarray | None = None,
        pos_np: np.ndarray | None = None,
        is_multimodal: bool = False,
        rope_positions_npu: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ops = self.ops
        comm = self.comm
        apc_plan: _ApcStepPlan | None = None
        if (
            apc_save_ids_np is not None
            and req_slots_list is not None
            and q_lens_list is not None
            and start_pos_list is not None
        ):
            apc_plan = self._build_apc_step_plan(
                apc_save_ids_np=apc_save_ids_np,
                req_slots_list=req_slots_list,
                q_lens_list=q_lens_list,
                start_pos_list=start_pos_list,
            )
        is_graph_step = (
            is_decode
            or is_verify
            or (fia_verify_ws is not None)
            or (fia_sparse_ws is not None)
            or (fia_sparse_tiled_ws is not None)
        )
        use_apc_chunk_gdn = (
            apc_plan is not None
            and not is_graph_step
            and req_slots_list is not None
            and q_lens_list is not None
            and start_pos_list is not None
        )
        use_chunk_gdn = use_apc_chunk_gdn or (
            self.has_chunk_gdn
            and not is_graph_step
            and req_slots_list is not None
            and q_lens_list is not None
            and start_pos_list is not None
            and rows >= 64
        )
        use_wy_prefill = (
            self.use_wy_gdn_prefill
            and not use_chunk_gdn
            and self._apc_gdn_graph_cache is not None
            and bool(self._apc_gdn_graph_cache.graphs)
            and not is_graph_step
            and apc_plan is None
            and lcp_apc_save_row_npu is None
            and req_slots_list is not None
            and q_lens_list is not None
            and start_pos_list is not None
            and rows >= 64
        )
        wy_prefill_plan: list[Qwen4WyPrefillGroup] | None = (
            build_qwen4_wy_prefill_plan(
                req_slots_list,
                q_lens_list,
                start_pos_list,
                self._apc_gdn_graph_cache,
            )
            if (
                use_wy_prefill
                and req_slots_list is not None
                and q_lens_list is not None
                and start_pos_list is not None
                and self._apc_gdn_graph_cache is not None
            )
            else None
        )
        gdn_seq_lens_npu: torch.Tensor | None = (
            torch.tensor([int(ql) for ql in q_lens_list], dtype=torch.int32, device=self.device)
            if use_chunk_gdn and self.has_chunk_gdn and q_lens_list is not None
            else None
        )
        use_eager_verify_contig_fia = (
            self.use_fia_contig_kv
            and is_verify
            and fia_verify_ws is None
            and fia_sparse_ws is None
        )
        use_fia_prefill = (
            self.has_fia_op
            and (not is_graph_step or use_eager_verify_contig_fia)
            and not is_longctx
            and cu_q_lens_list is not None
            and kv_lens_list is not None
            and (rows >= 64 or use_eager_verify_contig_fia)
        )
        prefill_cu_kv_lens: list[int] | None = None
        prefill_kv_slots_i64: torch.Tensor | None = None
        if use_fia_prefill and self.use_fia_contig_kv:
            assert cu_q_lens_list is not None and kv_lens_list is not None
            acc_kv = 0
            prefill_cu_kv_lens = []
            for _kv in kv_lens_list:
                acc_kv += int(_kv)
                prefill_cu_kv_lens.append(acc_kv)
            if prefill_cu_kv_lens == cu_q_lens_list:
                prefill_kv_slots_i64 = slot_mapping_npu.to(torch.int64)
            else:
                prefill_kv_slots_i64 = build_qwen4_contig_kv_slots_i64(
                    block_table_npu,
                    kv_lens_list,
                    block_size=self.page_block_tokens,
                    dummy_page=self.dummy_kv_page,
                )
        use_fused_contig_gather = bool(
            self.use_fia_contig_kv
            and self._fia_contig_max_pages > 0
            and ops.has_qsa_gather_contig_kv
            and num_seqs <= 256
            and self._fia_contig_max_pages <= 256
        )
        contig_bt_flat: torch.Tensor | None = None
        if (
            self.use_fia_contig_kv
            and self._fia_contig_max_pages > 0
            and not use_fused_contig_gather
            and (fia_decode_ws is not None or fia_verify_ws is not None)
        ):
            contig_bt_flat = (
                block_table_npu[:num_seqs, : self._fia_contig_max_pages]
                .reshape(-1)
                .clamp(0, self.dummy_kv_page)
                .to(torch.int64)
            )
        # Keep SP-HC strictly for eager prefill chunks (rows >= 128); disabling SP-HC on
        # decode/verify/captured prefill graphs unlocks in-kernel 0-launch HCCS P2P AllReduce
        # inside mix_w8a8_moe and eliminates 96 AG+RS collectives per step.
        use_sp_hc = (
            self.world_size > 1
            and self.ple is not None
            and not is_graph_step
            and not self.no_aclnn
            and rows >= max(128, self.world_size)
        )
        rows_pad = (
            ((rows + self.world_size - 1) // self.world_size) * self.world_size
            if use_sp_hc
            else rows
        )
        local_rows = rows_pad // self.world_size if use_sp_hc else rows
        r_beg = self.rank * local_rows
        r_end = r_beg + local_rows

        # 1. Embed + optional multimodal vision scatter / 3D mRoPE / DeepStack
        emb = F.embedding(tokens_npu, self.embed_w)
        mm_cos_row: torch.Tensor | None = None
        mm_sin_row: torch.Tensor | None = None
        deepstack_buf: torch.Tensor | None = None
        if (
            is_multimodal
            and not is_decode
            and not is_verify
            and self.vision_cfg is not None
            and self._slot_mm_states
            and q_start_np is not None
            and slot_np is not None
            and pos_np is not None
        ):
            mm_cos_row, mm_sin_row, deepstack_buf = merge_qwen4_multimodal_prefill(
                slot_states=self._slot_mm_states,
                emb=emb,
                q_start_np=q_start_np,
                slot_np=slot_np,
                pos_np=pos_np,
                positions_gpu=positions_npu,
                cos_table=self.cos_sin_table[:, :32],
                sin_table=self.cos_sin_table[:, 32:64],
                mrope_section=self.vision_cfg.mrope_section,
                mrope_interleaved=self.vision_cfg.mrope_interleaved,
                half_dim_table=True,
            )
            if deepstack_buf is not None:
                use_sp_hc = False
                rows_pad = rows
                local_rows = rows
                r_beg = 0
                r_end = rows
        hyper_full = self.hyper_buf[:rows_pad]
        hyper_full[:rows].copy_(
            emb.unsqueeze(1).expand(-1, self.cfg.hc_count, -1).reshape(rows, self.cfg.hc_hidden)
        )
        if rows_pad > rows:
            hyper_full[rows:rows_pad].zero_()

        # Precompute sequence-grouped Cube indexer gather indices + causal block mask ONCE per step
        lc_cube_max_blks = 0
        lc_bt_flat: torch.Tensor | None = None
        lc_idx_mask: torch.Tensor | None = None
        lc_tile_n = 0
        lc_tile_row_mask: torch.Tensor | None = None
        lc_tile_denom: torch.Tensor | None = None
        lc_tile_min_pos: torch.Tensor | None = None
        lc_tile_max_pos: torch.Tensor | None = None
        lc_tile_future_mask: torch.Tensor | None = None
        lc_tile_local_mask: torch.Tensor | None = None
        lc_tile_tts: torch.Tensor | None = None
        use_fused_cube_epi = ops.has_qsa_cube_idx_score_epilogue
        if (
            is_longctx
            and not self.no_aclnn
            and (is_decode or fia_sparse_ws is not None or fia_sparse_tiled_ws is not None)
            and num_seqs > 0
            and rows % num_seqs == 0
        ):
            _mb = max(self.topk_blocks, min(self.max_idx_blocks, max_kv_len // 4))
            _bp = _mb // 4
            if (
                _mb % 4 == 0
                and _mb <= self.idx_blk_arange.shape[0]
                and _bp <= block_table_npu.shape[1]
            ):
                lc_cube_max_blks = _mb
                lc_bt_flat = (
                    block_table_npu[:num_seqs, :_bp]
                    .reshape(-1)
                    .clamp(0, self.dummy_kv_page)
                )
                if (
                    fia_sparse_tiled_ws is not None
                    and sample_last_row_npu is not None
                    and num_seqs == 1
                    and rows % QWEN4_LONGCTX_PREFILL_TILE_M == 0
                ):
                    _tm = QWEN4_LONGCTX_PREFILL_TILE_M
                    lc_tile_n = rows // _tm
                    _last_i64 = sample_last_row_npu[:1]
                    _last_i32 = _last_i64.to(torch.int32)
                    lc_tile_row_mask = (
                        (self.idx_blk_arange[:rows].view(lc_tile_n, _tm) <= _last_i32)
                        .to(torch.float32)
                        .view(lc_tile_n, _tm, 1, 1)
                    )
                    lc_tile_denom = lc_tile_row_mask.sum(dim=1).clamp(min=1.0)
                    _t_starts = (self.idx_blk_arange[:lc_tile_n] * _tm).to(torch.int64)
                    _t_ends = _t_starts + (_tm - 1)
                    _t_min_idx = torch.minimum(_t_starts, _last_i64)
                    _t_max_idx = torch.minimum(_t_ends, _last_i64)
                    lc_tile_min_pos = torch.index_select(positions_npu, 0, _t_min_idx)
                    lc_tile_max_pos = torch.index_select(positions_npu, 0, _t_max_idx)
                    if not use_fused_cube_epi:
                        _t_vis_blks = (lc_tile_max_pos.unsqueeze(1) + 1) >> 2
                        _blk_ids = self.idx_blk_arange[:_mb].unsqueeze(0)
                        lc_tile_future_mask = _blk_ids >= _t_vis_blks
                        lc_tile_local_mask = (_blk_ids * 4 + 3 >= lc_tile_min_pos.unsqueeze(1)) & (
                            _blk_ids < _t_vis_blks
                        )
                    lc_tile_tts = tok_to_seq_npu[:lc_tile_n]
                elif not use_fused_cube_epi:
                    _vis_blks = torch.clamp(positions_npu + 1, min=0) >> 2
                    lc_idx_mask = self.idx_blk_arange[:_mb].unsqueeze(0) >= _vis_blks.unsqueeze(1)

        # Precompute hybrid dense-prefix + sparse-tail QSA metadata ONCE before 48L loop
        qsa_sparse_prefill_plan: QsaSparsePrefillPlan | None = None
        if (
            self.has_fia_paged_op
            and is_longctx
            and not is_graph_step
            and not is_decode
            and not is_verify
            and q_lens_list is not None
            and start_pos_list is not None
            and rows >= 64
        ):
            qsa_sparse_prefill_plan = build_qwen4_qsa_sparse_prefill_plan(
                q_lens_list,
                start_pos_list,
                max_pages_bt=int(block_table_npu.shape[1]),
                device=self.device,
                topk_blocks=self.topk_blocks,
                tile_m=QWEN4_LONGCTX_PREFILL_TILE_M,
                block_table=block_table_npu,
                use_fused_cube_epilogue=use_fused_cube_epi,
            )

        # Initial GroupedGemmaRMSNorm for Layer 0 attn_hc
        hyper_cur = hyper_full[:rows]
        hc_n = ops.grouped_gemma_rmsnorm(
            hyper_cur, self.layers[0].attn_hc.norm_w, self.hc_norm_buf[:rows], eps=self.eps
        )
        in_sp = False

        for i, lyr in enumerate(self.layers):
            # Layer 1 PLE runs before Layer 1 attn_hc norm (Layer 0 MLP left hyper un-normed!)
            if i == self.cfg.ple_layer_idx and self.ple is not None:
                ple = self.ple
                if apc_plan is not None and self._apc_ple_tok_hist is not None:
                    if apc_plan.ple_tok_fast and apc_plan.ple_tok_src_i64 is not None:
                        saved_pairs = tokens_npu.index_select(0, apc_plan.ple_tok_src_i64).view(
                            -1, 2
                        )
                        self._apc_ple_tok_hist.index_copy_(0, apc_plan.ckpt_dst_i64, saved_pairs)
                    else:
                        eos_ctx = torch.full(
                            (2,), self.cfg.eos_token_id, dtype=torch.int64, device=self.device
                        )
                        for slot, beg, end, spos, rel_rows, ckpt_ids in apc_plan.seq_entries:
                            prev_ctx = eos_ctx if spos == 0 else self.ple_tok_hist[slot]
                            full_tok = torch.cat([prev_ctx, tokens_npu[beg:end]], dim=0)
                            dst_t = torch.tensor(ckpt_ids, dtype=torch.int64, device=self.device)
                            i1 = torch.tensor(
                                [r + 1 for r in rel_rows], dtype=torch.int64, device=self.device
                            )
                            i2 = torch.tensor(
                                [r + 2 for r in rel_rows], dtype=torch.int64, device=self.device
                            )
                            pairs = torch.stack(
                                [full_tok.index_select(0, i1), full_tok.index_select(0, i2)],
                                dim=-1,
                            )
                            self._apc_ple_tok_hist.index_copy_(0, dst_t, pairs)
                ple_emb = ops.ple_ngram_lookup(
                    tokens_npu,
                    positions_npu,
                    qsl_npu,
                    req_slots_npu,
                    self.ple_tok_hist,
                    self.ple_triples_buf[:rows],
                    ple.layer_mult,
                    ple.vocab_sizes,
                    ple.offsets,
                    ple.ngram_shard,
                    self.ple_emb_buf[:rows],
                    num_seqs=num_seqs,
                    num_rows=rows,
                    row_start=ple.row_start,
                    row_end=ple.row_end,
                    eos_id=self.cfg.eos_token_id,
                    is_decode=is_decode,
                    save_tok_hist=self.save_ple_tok_hist if is_verify else None,
                )
                ple_emb = comm.all_reduce_bf16(ple_emb, output=self.ar_out_buf[:rows])
                kv_raw = dense_bf16_gemm(ple_emb, ple.w_kv_t)
                key_raw = kv_raw[:, : self.cfg.hc_hidden].contiguous()
                val_raw = kv_raw[:, self.cfg.hc_hidden :].contiguous()
                gv = self.ple_gv_buf[:rows]
                gvn = self.ple_gvn_buf[:rows]
                ops.ple_signed_sqrt_gate_norm(
                    key_raw,
                    val_raw,
                    hyper_cur,
                    ple.norm_key_w,
                    ple.norm_query_w,
                    ple.norm_conv_w,
                    gv,
                    gvn,
                    eps=self.eps,
                )
                if apc_plan is not None and self._apc_ple_conv_state is not None:
                    if apc_plan.ple_conv_fast and apc_plan.ple_conv_src_i64 is not None:
                        ple_snaps = gvn.index_select(0, apc_plan.ple_conv_src_i64).view(
                            -1, 9, self.cfg.hc_hidden
                        )
                        self._apc_ple_conv_state.index_copy_(0, apc_plan.ckpt_dst_i64, ple_snaps)
                    else:
                        zero_ple = torch.zeros(
                            (9, self.cfg.hc_hidden), dtype=torch.bfloat16, device=self.device
                        )
                        for slot, beg, end, spos, rel_rows, ckpt_ids in apc_plan.seq_entries:
                            prev_ple = zero_ple if spos == 0 else self.ple_conv_state[slot]
                            full_gvn = torch.cat([prev_ple, gvn[beg:end]], dim=0)
                            for rel, cid in zip(rel_rows, ckpt_ids, strict=True):
                                self._apc_ple_conv_state[cid].copy_(full_gvn[rel + 1 : rel + 10])
                ops.ple_dilated_conv1d_add(
                    gv,
                    gvn,
                    ple.conv_w,
                    self.ple_conv_state,
                    hyper_cur,
                    qsl_npu,
                    req_slots_npu,
                    positions_npu,
                    num_seqs=num_seqs,
                    is_decode=is_decode,
                    save_state=self.save_ple_conv_state if is_verify else None,
                )
                if use_sp_hc:
                    if rows_pad > rows:
                        hyper_full[rows:rows_pad].zero_()
                    hyper_cur = hyper_full[r_beg:r_end]
                    in_sp = True
                    hc_n = ops.grouped_gemma_rmsnorm(
                        hyper_cur, lyr.attn_hc.norm_w, self.hc_norm_buf[:local_rows], eps=self.eps
                    )
                else:
                    hc_n = ops.grouped_gemma_rmsnorm(
                        hyper_cur, lyr.attn_hc.norm_w, self.hc_norm_buf[:rows], eps=self.eps
                    )

            # ---- Attention / GDN Sublayer ----
            ax_local, attn_inj = self._hc_pre_mix(hc_n, lyr.attn_hc)
            assert attn_inj is not None
            if in_sp:
                ax_full = comm.all_gather_bf16(ax_local, output=self.sp_ag_buf[:rows_pad])
                ax = ax_full[:rows]
            else:
                ax = ax_local

            if lyr.is_qsa:
                attn_partial = self._forward_qsa_layer(
                    lyr=lyr,
                    ax=ax,
                    rows=rows,
                    num_seqs=num_seqs,
                    positions_npu=positions_npu,
                    rope_positions_npu=rope_positions_npu,
                    req_slots_npu=req_slots_npu,
                    tok_to_seq_npu=tok_to_seq_npu,
                    qsl_npu=qsl_npu,
                    block_table_npu=block_table_npu,
                    slot_mapping_npu=slot_mapping_npu,
                    pos_np=pos_np,
                    q_start_np=q_start_np,
                    is_decode=is_decode,
                    is_verify=is_verify,
                    is_longctx=is_longctx,
                    max_kv_len=max_kv_len,
                    qsa_num_splits_override=qsa_num_splits_override,
                    fia_decode_tasks=fia_decode_tasks,
                    fia_decode_ws=fia_decode_ws,
                    fia_decode_kv_len=fia_decode_kv_len,
                    fia_verify_tasks=fia_verify_tasks,
                    fia_verify_ws=fia_verify_ws,
                    fia_verify_kv_len=fia_verify_kv_len,
                    fia_verify_cu_q=fia_verify_cu_q,
                    fia_sparse_tasks=fia_sparse_tasks,
                    fia_sparse_ws=fia_sparse_ws,
                    fia_sparse_tiled_tasks=fia_sparse_tiled_tasks,
                    fia_sparse_tiled_ws=fia_sparse_tiled_ws,
                    use_fia_prefill=use_fia_prefill,
                    use_fused_contig_gather=use_fused_contig_gather,
                    use_fused_cube_epi=use_fused_cube_epi,
                    contig_bt_flat=contig_bt_flat,
                    prefill_cu_kv_lens=prefill_cu_kv_lens,
                    prefill_kv_slots_i64=prefill_kv_slots_i64,
                    cu_q_lens_list=cu_q_lens_list,
                    kv_lens_list=kv_lens_list,
                    q_lens_list=q_lens_list,
                    req_slots_list=req_slots_list,
                    start_pos_list=start_pos_list,
                    mm_cos_row=mm_cos_row,
                    mm_sin_row=mm_sin_row,
                    lc_cube_max_blks=lc_cube_max_blks,
                    lc_bt_flat=lc_bt_flat,
                    lc_idx_mask=lc_idx_mask,
                    lc_tile_n=lc_tile_n,
                    lc_tile_row_mask=lc_tile_row_mask,
                    lc_tile_denom=lc_tile_denom,
                    lc_tile_min_pos=lc_tile_min_pos,
                    lc_tile_max_pos=lc_tile_max_pos,
                    lc_tile_future_mask=lc_tile_future_mask,
                    lc_tile_local_mask=lc_tile_local_mask,
                    lc_tile_tts=lc_tile_tts,
                    qsa_sparse_prefill_plan=qsa_sparse_prefill_plan,
                )
            else:
                assert lyr.gdn is not None
                gdn = lyr.gdn
                gl = gdn.gdn_idx
                gdn_dim = int(gdn.w_qkvzba_t.shape[1])
                gdn_need = rows * gdn_dim
                qkvzba_out = (
                    self.qkv_proj_buf.view(-1)[:gdn_need].view(rows, gdn_dim)
                    if gdn_need <= self.qkv_proj_buf.numel()
                    else None
                )
                qkvzba = dense_bf16_gemm(ax, gdn.w_qkvzba_t, out=qkvzba_out)
                fused_apc_conv = (
                    apc_plan is not None
                    and self._apc_gdn_conv_states is not None
                    and apc_plan.gdn_conv_end_rows_i32 is not None
                    and apc_plan.ckpt_dst_i32 is not None
                    and should_use_qwen4_fused_apc_gdn_conv_save(
                        gdn_conv_fast=apc_plan.gdn_conv_fast,
                        has_kernel=ops.has_gdn_conv1d_prefill_apc,
                        is_decode=is_decode,
                        is_verify=is_verify,
                        rows=rows,
                        num_seqs=num_seqs,
                        num_ckpts=int(apc_plan.ckpt_dst_i32.numel()),
                    )
                )
                if (
                    apc_plan is not None
                    and self._apc_gdn_conv_states is not None
                    and not fused_apc_conv
                ):
                    if apc_plan.gdn_conv_fast and apc_plan.gdn_conv_src_i64 is not None:
                        gdn_snaps = (
                            qkvzba[:, : self.gdn_conv_dim]
                            .index_select(0, apc_plan.gdn_conv_src_i64)
                            .view(-1, 3, self.gdn_conv_dim)
                        )
                        self._apc_gdn_conv_states[gl].index_copy_(
                            0, apc_plan.ckpt_dst_i64, gdn_snaps
                        )
                    else:
                        zero_gdn = torch.zeros(
                            (3, self.gdn_conv_dim), dtype=torch.bfloat16, device=self.device
                        )
                        for slot, beg, end, spos, rel_rows, ckpt_ids in apc_plan.seq_entries:
                            prev_gdn = zero_gdn if spos == 0 else self.gdn_conv_states[gl, slot]
                            full_qkv = torch.cat(
                                [prev_gdn, qkvzba[beg:end, : self.gdn_conv_dim]], dim=0
                            )
                            for rel, cid in zip(rel_rows, ckpt_ids, strict=True):
                                self._apc_gdn_conv_states[gl, cid].copy_(full_qkv[rel + 1 : rel + 4])
                use_lcp_apc = (
                    lcp_apc_save_row_npu is not None
                    and lcp_apc_save_dst_npu is not None
                    and self._apc_gdn_conv_states is not None
                    and self._apc_gdn_ssm_states is not None
                )
                qkv_conv = ops.gdn_conv1d(
                    qkvzba,
                    gdn.conv_w,
                    self.gdn_conv_states[gl],
                    self.gdn_conv_out_buf[:rows],
                    qsl_npu,
                    req_slots_npu,
                    positions_npu,
                    num_seqs=num_seqs,
                    conv_dim=self.gdn_conv_dim,
                    is_decode=is_decode,
                    save_states=self.save_gdn_conv_states[gl] if is_verify else None,
                    apc_conv_states=(
                        self._apc_gdn_conv_states[gl]
                        if ((fused_apc_conv or use_lcp_apc) and self._apc_gdn_conv_states is not None)
                        else None
                    ),
                    apc_src_rows=(
                        apc_plan.gdn_conv_end_rows_i32
                        if (fused_apc_conv and apc_plan is not None)
                        else (lcp_apc_save_row_npu if use_lcp_apc else None)
                    ),
                    apc_dst_ids=(
                        apc_plan.ckpt_dst_i32
                        if (fused_apc_conv and apc_plan is not None)
                        else (lcp_apc_save_dst_npu if use_lcp_apc else None)
                    ),
                )
                if use_chunk_gdn:
                    assert (
                        req_slots_list is not None
                        and q_lens_list is not None
                        and start_pos_list is not None
                    )
                    gdn_out_2d = qwen4_gdn_chunk_prefill_npu(
                        ops,
                        qkv_conv,
                        qkvzba,
                        self.gdn_ssm_states[gl],
                        gdn.a_log,
                        gdn.dt_bias,
                        gdn.norm_w,
                        req_slots_list,
                        q_lens_list,
                        start_pos_list,
                        n_k=self.n_k_local,
                        n_v=self.n_v_local,
                        conv_dim=self.gdn_conv_dim,
                        eps=self.eps,
                        gate_is_sigmoid=self.gate_is_sigmoid,
                        actual_seq_lengths_npu=gdn_seq_lens_npu,
                        q_l2_buf=self.gdn_prefill_q,
                        k_l2_buf=self.gdn_prefill_k,
                        v_in_buf=self.gdn_prefill_v,
                        beta_buf=self.gdn_prefill_beta,
                        g_buf=self.gdn_prefill_g,
                        init_states_buf=self.gdn_prefill_init_s,
                        out_buf=self.gdn_out_buf,
                        y_chunk_buf=self.gdn_y_chunk_buf,
                        apc_gdn_segments=apc_plan.gdn_segments if apc_plan is not None else None,
                        apc_save_ssm_states=(
                            self._apc_gdn_ssm_states[gl]
                            if (apc_plan is not None and self._apc_gdn_ssm_states is not None)
                            else None
                        ),
                        apc_gdn_graph_cache=self._apc_gdn_graph_cache,
                        apc_gdn_chunk_plans=(
                            apc_plan.gdn_chunk_plans if apc_plan is not None else None
                        ),
                        apc_gdn_all_wy=(apc_plan.gdn_all_wy if apc_plan is not None else False),
                        allow_cann_chunk_gdn=self.has_chunk_gdn,
                        positions_npu=positions_npu,
                    )
                elif wy_prefill_plan is not None and self._apc_gdn_graph_cache is not None:
                    gdn_out_2d = qwen4_gdn_wy_prefill_npu(
                        ops,
                        self._apc_gdn_graph_cache,
                        wy_prefill_plan,
                        qkv_conv,
                        qkvzba,
                        self.gdn_ssm_states[gl],
                        gdn.a_log,
                        gdn.dt_bias,
                        gdn.norm_w,
                        n_k=self.n_k_local,
                        n_v=self.n_v_local,
                        conv_dim=self.gdn_conv_dim,
                        eps=self.eps,
                        gate_is_sigmoid=self.gate_is_sigmoid,
                        out_buf=self.gdn_out_buf,
                    )
                else:
                    gdn_out = ops.gdn_delta_recurrence_gated_norm(
                        qkv_conv,
                        qkvzba,
                        self.gdn_ssm_states[gl],
                        gdn.a_log,
                        gdn.dt_bias,
                        gdn.norm_w,
                        self.gdn_out_buf[:rows],
                        qsl_npu,
                        req_slots_npu,
                        positions_npu,
                        num_seqs=num_seqs,
                        n_k=self.n_k_local,
                        n_v=self.n_v_local,
                        conv_dim=self.gdn_conv_dim,
                        eps=self.eps,
                        gate_is_sigmoid=self.gate_is_sigmoid,
                        is_decode=is_decode,
                        save_ssm_states=self.save_gdn_ssm_states[gl] if is_verify else None,
                        save_ssm_deltas=(
                            self.save_gdn_ssm_deltas[gl]
                            if (is_verify and self.save_gdn_ssm_deltas is not None)
                            else None
                        ),
                        apc_ssm_states=(
                            self._apc_gdn_ssm_states[gl]
                            if (use_lcp_apc and self._apc_gdn_ssm_states is not None)
                            else None
                        ),
                        apc_save_row=lcp_apc_save_row_npu if use_lcp_apc else None,
                        apc_save_dst=lcp_apc_save_dst_npu if use_lcp_apc else None,
                        y_raw=self.gdn_y_chunk_buf[:rows],
                        v_splits=choose_qwen4_gdn_v_splits(
                            num_seqs, self.n_v_local, ops._aiv_cores, rows=rows
                        ),
                    )
                    gdn_out_2d = gdn_out.view(rows, self.n_v_local * self.cfg.linear_value_head_dim)
                attn_partial = dense_bf16_gemm(
                    gdn_out_2d, gdn.w_out_t, out=self.attn_partial_buf[:rows]
                )

            attn_fused_hc = False
            if in_sp:
                if rows_pad > rows:
                    self.attn_partial_buf[rows:rows_pad].zero_()
                    attn_rs_in = self.attn_partial_buf[:rows_pad]
                else:
                    attn_rs_in = attn_partial
                rs_ptrs, rs_ep = self._resolve_p2p_rs_hc_mc_handles(local_rows)
                if (
                    rs_ptrs is not None
                    and rs_ep is not None
                    and attn_rs_in.is_contiguous()
                    and hyper_cur.is_contiguous()
                    and attn_inj.is_contiguous()
                    and hc_n.is_contiguous()
                ):
                    ops.p2p_rs_hc_combine_rmsnorm_mc(
                        attn_rs_in,
                        rs_ptrs,
                        rs_ep,
                        hyper_cur,
                        attn_inj,
                        next_w=lyr.mlp_hc.norm_w,
                        next_h_norm=hc_n,
                        rank=self.rank,
                        world_size=self.world_size,
                        eps=self.eps,
                    )
                    attn_fused_hc = True
                else:
                    attn_sub = comm.reduce_scatter_bf16(
                        attn_rs_in, output=self.sp_rs_buf[:local_rows]
                    )
            else:
                p2p_ptrs, p2p_ep = (
                    self._resolve_p2p_ar_handles(rows, is_moe=False)
                    if ops.has_p2p_ar_hc_combine_rmsnorm
                    else (None, None)
                )
                if (
                    p2p_ptrs is not None
                    and p2p_ep is not None
                    and attn_partial.is_contiguous()
                    and hyper_cur.is_contiguous()
                    and attn_inj.is_contiguous()
                    and hc_n.is_contiguous()
                ):
                    ops.p2p_ar_hc_combine_rmsnorm(
                        attn_partial,
                        p2p_ptrs,
                        p2p_ep,
                        hyper_cur,
                        attn_inj,
                        next_w=lyr.mlp_hc.norm_w,
                        next_h_norm=hc_n,
                        rank=self.rank,
                        world_size=self.world_size,
                        eps=self.eps,
                    )
                    attn_fused_hc = True
                else:
                    attn_sub = comm.all_reduce_bf16(
                        attn_partial,
                        output=None if attn_partial.is_contiguous() else self.ar_out_buf[:rows],
                        prefer_p2p=p2p_ptrs is not None,
                    )

            if not attn_fused_hc:
                # Fused Attn HC combine + MLP HC norm
                ops.hc_combine_and_rmsnorm(
                    hyper_cur,
                    attn_sub,
                    attn_inj,
                    next_w=lyr.mlp_hc.norm_w,
                    next_h_norm=hc_n,
                    eps=self.eps,
                )

            # ---- MoE Sublayer ----
            mx_local, mlp_inj = self._hc_pre_mix(hc_n, lyr.mlp_hc)
            assert mlp_inj is not None
            if in_sp:
                mx_full = comm.all_gather_bf16(mx_local, output=self.sp_ag_buf[:rows_pad])
                mx = mx_full[:rows]
            else:
                mx = mx_local

            has_deepstack_add = deepstack_buf is not None and i < deepstack_buf.shape[0]
            can_fuse_moe_hc = not has_deepstack_add
            if can_fuse_moe_hc:
                if i + 1 == self.cfg.ple_layer_idx and self.ple is not None:
                    fuse_next_w: torch.Tensor | None = None
                    fuse_next_hn: torch.Tensor | None = None
                elif i + 1 < self.cfg.num_hidden_layers:
                    fuse_next_w = self.layers[i + 1].attn_hc.norm_w
                    fuse_next_hn = hc_n
                else:
                    fuse_next_w = self.final_hc.norm_w
                    fuse_next_hn = hc_n
            else:
                fuse_next_w = None
                fuse_next_hn = None

            moe_sub = self._run_moe_sublayer(
                mx,
                lyr.moe,
                rows=rows,
                in_sp=in_sp,
                rows_pad=rows_pad,
                local_rows=local_rows,
                fuse_hyper=hyper_cur if can_fuse_moe_hc else None,
                fuse_inj=mlp_inj if can_fuse_moe_hc else None,
                fuse_next_w=fuse_next_w,
                fuse_next_h_norm=fuse_next_hn,
            )

            # Fused MLP HC combine + next layer's Attn HC norm (or final_hc norm on last layer).
            # Leave un-normed after Layer (ple_layer_idx - 1) because PLE mutates hyper first!
            if moe_sub is None:
                pass
            elif i + 1 == self.cfg.ple_layer_idx and self.ple is not None:
                ops.hc_combine_and_rmsnorm(hyper_cur, moe_sub, mlp_inj, next_w=None, eps=self.eps)
                if has_deepstack_add and deepstack_buf is not None:
                    hyper_cur.add_(deepstack_buf[i].repeat(1, self.cfg.hc_count))
            elif has_deepstack_add and deepstack_buf is not None:
                ops.hc_combine_and_rmsnorm(hyper_cur, moe_sub, mlp_inj, next_w=None, eps=self.eps)
                hyper_cur.add_(deepstack_buf[i].repeat(1, self.cfg.hc_count))
                next_w = (
                    self.layers[i + 1].attn_hc.norm_w
                    if i + 1 < self.cfg.num_hidden_layers
                    else self.final_hc.norm_w
                )
                hc_n = ops.grouped_gemma_rmsnorm(
                    hyper_cur, next_w, self.hc_norm_buf[:local_rows], eps=self.eps
                )
            elif i + 1 < self.cfg.num_hidden_layers:
                ops.hc_combine_and_rmsnorm(
                    hyper_cur,
                    moe_sub,
                    mlp_inj,
                    next_w=self.layers[i + 1].attn_hc.norm_w,
                    next_h_norm=hc_n,
                    eps=self.eps,
                )
            else:
                ops.hc_combine_and_rmsnorm(
                    hyper_cur,
                    moe_sub,
                    mlp_inj,
                    next_w=self.final_hc.norm_w,
                    next_h_norm=hc_n,
                    eps=self.eps,
                )

        # Capture post-Layer-39 4-stream hyper BEFORE final_hc collapse for MTP!
        if capture_multi_hidden:
            if in_sp:
                comm.all_gather_bf16(hyper_cur, output=self.target_multi_hidden_buf[:rows_pad])
            else:
                self.target_multi_hidden_buf[:rows].copy_(hyper_cur)

        # Final HC collapse (`has_inject=False`) -> [rows, 2048]
        final_local, _ = self._hc_pre_mix(hc_n, self.final_hc)
        if in_sp:
            return comm.all_gather_bf16(final_local, output=self.sp_ag_buf[:rows_pad])[:rows]
        return final_local
