# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Engram, compressor/indexer, and MLA page remapping for DeepSeekV41AscendStepRunner."""

from __future__ import annotations

import numpy as np
import torch
from xengine_worker.kernels_ascend import dsv41_ascend_ops as ascend_ops
from xengine_worker.models._deepseek_v41_ascend_weights import (
    _AscendEngramWeights as _AscendEngramWeights,
    _AscendLayerWeights as _AscendLayerWeights,
)

from xengine_worker.models._deepseek_v41_ascend.alloc_buffers import _DeepSeekV41AllocMixin

class _DeepSeekV41EngramIndexerMixin(_DeepSeekV41AllocMixin):
    def _run_engram_layer(
        self,
        h_stream: torch.Tensor,
        eng: _AscendEngramWeights,
        *,
        rows: int,
        num_seqs: int,
        sp_slice: tuple[int, int] | None = None,
        is_image_mask: torch.Tensor | None = None,
    ) -> None:
        assert (
            self.engram_token_map_npu is not None
            and self.engram_mult_npu is not None
            and self.engram_primes_npu is not None
            and self.engram_offsets_npu is not None
            and self.engram_local_buf is not None
            and self.engram_red_buf is not None
            and self.engram_kv_buf is not None
        )
        if self.use_dp_attn and eng.embed_weight_u8.device.type != "cpu":
            assert (
                self.engram_tok_all_buf is not None
                and self.engram_lb_all_buf is not None
                and self.engram_seq_all_i32 is not None
                and self.engram_rel_all_i32 is not None
            )
            tot_rows = rows * self.dp_size
            loc_emb_all = self.engram_local_buf[:tot_rows]
            ascend_ops.engram_lookup_dequant_npu(
                self.engram_tok_all_buf[:tot_rows],
                self.engram_lb_all_buf[: num_seqs * self.dp_size],
                self.engram_seq_all_i32[:tot_rows].to(torch.int64),
                self.engram_rel_all_i32[:tot_rows].to(torch.int64),
                self.engram_token_map_npu,
                self.engram_mult_npu[eng.layer_hash_idx],
                self.engram_primes_npu[eng.layer_hash_idx],
                self.engram_offsets_npu[eng.layer_hash_idx],
                eng.embed_weight_u8,
                eng.embed_scale_u8,
                vocab_start_idx=eng.vocab_start_idx,
                vocab_end_idx=eng.vocab_end_idx,
                pad_compressed_id=self.engram_pad_comp_id,
                code_is_int8=eng.code_is_int8,
                out=loc_emb_all,
            )
            red_emb_all = self.engram_red_buf[:tot_rows]
            self.comm.all_reduce_bf16(loc_emb_all, output=red_emb_all)
            dp_lo = self.dp_rank * rows
            red_emb = red_emb_all[dp_lo : dp_lo + rows]
        else:
            loc_emb = self.engram_local_buf[:rows]
            if eng.embed_weight_u8.device.type == "cpu":
                staged_npu = self._cpu_engram_staged_npu.get(eng.layer_hash_idx)
                if staged_npu is not None and rows <= staged_npu.shape[0]:
                    loc_emb = staged_npu[:rows]
                else:
                    assert (
                        self._last_tok_cpu is not None
                        and self._last_lb_cpu is not None
                        and self._last_seq_ids_cpu is not None
                        and self._last_rel_pos_cpu is not None
                    )
                    cpu_emb = torch.empty((rows, 6144), dtype=torch.bfloat16, device="cpu")
                    ascend_ops.engram_lookup_dequant_npu(
                        self._last_tok_cpu[:rows],
                        self._last_lb_cpu[:num_seqs],
                        self._last_seq_ids_cpu[:rows],
                        self._last_rel_pos_cpu[:rows],
                        self.engram_token_map_cpu,
                        self.engram_mult_cpu[eng.layer_hash_idx],
                        self.engram_primes_cpu[eng.layer_hash_idx],
                        self.engram_offsets_cpu[eng.layer_hash_idx],
                        eng.embed_weight_u8,
                        eng.embed_scale_u8,
                        vocab_start_idx=eng.vocab_start_idx,
                        vocab_end_idx=eng.vocab_end_idx,
                        pad_compressed_id=self.engram_pad_comp_id,
                        code_is_int8=eng.code_is_int8,
                        out=cpu_emb,
                    )
                    loc_emb.copy_(cpu_emb, non_blocking=True)
            else:
                ascend_ops.engram_lookup_dequant_npu(
                    self.token_ids_npu[:rows],
                    self.lookback_npu[:num_seqs],
                    self.row_seq_ids_npu[:rows],
                    self.row_rel_pos_npu[:rows],
                    self.engram_token_map_npu,
                    self.engram_mult_npu[eng.layer_hash_idx],
                    self.engram_primes_npu[eng.layer_hash_idx],
                    self.engram_offsets_npu[eng.layer_hash_idx],
                    eng.embed_weight_u8,
                    eng.embed_scale_u8,
                    vocab_start_idx=eng.vocab_start_idx,
                    vocab_end_idx=eng.vocab_end_idx,
                    pad_compressed_id=self.engram_pad_comp_id,
                    code_is_int8=eng.code_is_int8,
                    out=loc_emb,
                )
            red_emb = self.engram_red_buf[:rows]
            self.comm.all_reduce_bf16(loc_emb, output=red_emb)
        if sp_slice is not None:
            tok_beg, valid_sp = sp_slice
            if valid_sp > 0:
                kv_proj = self.engram_kv_buf[:valid_sp]
                ascend_ops.dense_bf16_gemm(
                    red_emb[tok_beg : tok_beg + valid_sp], eng.wkv_bf16.t(), out=kv_proj
                )
                if is_image_mask is not None:
                    kv_proj.masked_fill_(
                        is_image_mask[tok_beg : tok_beg + valid_sp].unsqueeze(1), 0.0
                    )
                ascend_ops.engram_gated_residual_npu(
                    h_stream[:valid_sp],
                    kv_proj,
                    eng.qk_prod_f32,
                    norm_eps=self.norm_eps,
                    rotation_block_f32=eng.rotation,
                )
            return
        kv_proj = self.engram_kv_buf[:rows]
        ascend_ops.dense_bf16_gemm(red_emb, eng.wkv_bf16.t(), out=kv_proj)
        if is_image_mask is not None:
            kv_proj.masked_fill_(is_image_mask.unsqueeze(1), 0.0)
        ascend_ops.engram_gated_residual_npu(
            h_stream,
            kv_proj,
            eng.qk_prod_f32,
            norm_eps=self.norm_eps,
            rotation_block_f32=eng.rotation,
        )

    def _stage_cpu_engram_step(
        self,
        *,
        parity: int,
        total_tokens: int,
        num_seqs: int,
        pad_rows: int,
        pad_map_np: np.ndarray | None = None,
    ) -> None:
        """Compute CPU-resident Engram embeddings ahead of backbone / NPUGraph execution."""
        if not self._cpu_engram_layers or total_tokens <= 0:
            return
        assert (
            self._last_tok_cpu is not None
            and self._last_lb_cpu is not None
            and self._last_seq_ids_cpu is not None
            and self._last_rel_pos_cpu is not None
        )
        tok_cpu = self._last_tok_cpu[:total_tokens]
        lb_cpu = self._last_lb_cpu[:num_seqs]
        seq_ids_cpu = self._last_seq_ids_cpu[:total_tokens]
        rel_pos_cpu = self._last_rel_pos_cpu[:total_tokens]
        pad_idx_cpu = torch.from_numpy(pad_map_np) if pad_map_np is not None else None
        for eng in self._cpu_engram_layers:
            lidx = eng.layer_hash_idx
            h2d = self._cpu_engram_h2d_cpu[parity][lidx][:pad_rows]
            ascend_ops.engram_lookup_dequant_npu(
                tok_cpu,
                lb_cpu,
                seq_ids_cpu,
                rel_pos_cpu,
                self.engram_token_map_cpu,
                self.engram_mult_cpu[lidx],
                self.engram_primes_cpu[lidx],
                self.engram_offsets_cpu[lidx],
                eng.embed_weight_u8,
                eng.embed_scale_u8,
                vocab_start_idx=eng.vocab_start_idx,
                vocab_end_idx=eng.vocab_end_idx,
                pad_compressed_id=self.engram_pad_comp_id,
                code_is_int8=eng.code_is_int8,
                pad_map=pad_idx_cpu,
                out=h2d,
            )
            self._cpu_engram_staged_npu[lidx][:pad_rows].copy_(h2d, non_blocking=True)

    def _run_compressor_and_indexer(
        self,
        lw: _AscendLayerWeights,
        x_norm: torch.Tensor | None,
        qr: torch.Tensor,
        *,
        rows: int,
        num_seqs: int,
        max_seq_len_bound: int,
        uniform_width: int,
        qsl_np: np.ndarray | None,
        candidates_mask: torch.Tensor | None,
        mixed_spec: tuple[int, int, int, int] | None = None,
        skip_topk_fill: bool = False,
        comp_cr2_ctx: tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
        ]
        | None = None,
        allow_flash_on_demand: bool = False,
        qx_in: torch.Tensor | None = None,
        sx_in: torch.Tensor | None = None,
        idx_k_seq_cache: dict[tuple[int, int, int], torch.Tensor] | None = None,
    ) -> torch.Tensor | None:
        """Run optional Compressor (`cr=2`/`cr=1`) + DSA Sparse Indexer (`index_topk=512`),
        updating `self.shared_full_topk_buf[:rows, 128:640]` with zero AiCPU fallbacks."""
        cr = lw.compress_ratio
        kv_src = lw.kv_src_idx
        lat_pp = self.mla_lat_per_page[kv_src]
        pos_i32 = self.positions_npu[:rows]
        mla_pages = self.mla_write_pages_npu[:rows]
        hot_mla_pages = self._remap_mla_pages_npu(mla_pages)
        valid_write = mla_pages > 0

        comp = lw.compressor
        latent: torch.Tensor | None = None
        group_pos_i32: torch.Tensor | None = None
        mla_in_page_slots: torch.Tensor | None = None
        idx_in_page_slots: torch.Tensor | None = None
        fused_comp_scatter_done = False

        if comp is not None:
            assert x_norm is not None
            if cr == 1:
                lat_buf = self.comp_lat_buf[:rows]
                ascend_ops.dense_bf16_gemm(x_norm, comp.wkv_weight.t(), out=lat_buf)
                group_pos_i32 = pos_i32
                idx_in_page_slots = torch.where(
                    valid_write,
                    mla_pages * 128 + (pos_i32 % 128).to(torch.int64),
                    torch.zeros_like(mla_pages),
                )
                mla_in_page_slots = (
                    idx_in_page_slots
                    if self.flash_offload is None
                    else torch.where(
                        hot_mla_pages > 0,
                        hot_mla_pages * 128 + (pos_i32 % 128).to(torch.int64),
                        torch.zeros_like(hot_mla_pages),
                    )
                )
                ext_cr1 = (
                    ascend_ops.get_ascend_ops_extension()
                    if self.ascend_cfg.enable_ascendc_ops
                    else None
                )
                if (
                    ext_cr1 is None
                    and rows >= 1
                    and self.head_dim in (128, 256, 512)
                    and self.rope_dim == 64
                    and lat_buf.dtype == torch.bfloat16
                    and lat_buf.is_contiguous()
                ):
                    from xengine_worker.kernels_ascend.triton_mhc import (
                        is_triton_mhc_available,
                        triton_kv_norm_rope_scatter,
                    )

                    if is_triton_mhc_available():
                        need_lat_norm = lw.indexer is not None and lw.indexer.owns_k
                        triton_kv_norm_rope_scatter(
                            lat_buf,
                            comp.norm_weight,
                            self.comp_cos_sin_npu,
                            group_pos_i32,
                            mla_in_page_slots,
                            self.kv_arena,
                            arena_base=self.mla_arena_base[kv_src],
                            norm_eps=self.norm_eps,
                            norm_out=lat_buf if need_lat_norm else None,
                            arena_scale=self.kv_arena_scale,
                        )
                        latent = lat_buf
                        fused_comp_scatter_done = True
                if not fused_comp_scatter_done:
                    ascend_ops.rmsnorm_bf16(
                        lat_buf, comp.norm_weight, eps=self.norm_eps, out=lat_buf
                    )
                    latent = lat_buf
            else:
                assert comp.wgate_weight is not None and self.comp_even_state is not None
                ext_comp = (
                    ascend_ops.get_ascend_ops_extension()
                    if self.ascend_cfg.enable_ascendc_ops
                    else None
                )
                fused_cr2_done = False
                sc_dim_w = int(comp.wgate_weight.shape[0]) if comp.wgate_weight is not None else 1
                expected_wboth_cols = 1024 if sc_dim_w == self.head_dim else 528
                if (
                    ext_comp is not None
                    and self.kv_arena.dtype == torch.bfloat16
                    and comp_cr2_ctx is not None
                    and comp.wboth_bf16_t is not None
                    and sc_dim_w in (1, self.head_dim)
                    and comp.wboth_bf16_t.shape[1] == expected_wboth_cols
                ):
                    (
                        ring_idx,
                        _is_even,
                        _is_odd,
                        group_pos_i32,
                        mla_in_page_slots,
                        idx_in_page_slots,
                        even_cs_pre,
                        _odd_cs_pre,
                        _prev_rows_pre,
                        _is_seq_start_pre,
                    ) = comp_cr2_ctx
                    assert even_cs_pre is not None
                    c_both_bf16 = ascend_ops.dense_bf16_gemm(x_norm, comp.wboth_bf16_t)
                    lat_buf = self.comp_lat_buf[:rows]
                    ext_comp.comp_cr2_pool_norm_rope_scatter(
                        c_both_bf16,
                        self.comp_even_state[comp.comp_idx],
                        comp.norm_weight,
                        self.comp_cos_sin_npu,
                        group_pos_i32,
                        mla_in_page_slots,
                        self.row_comp_slots_npu[:rows],
                        ring_idx,
                        even_cs_pre,
                        self.row_rel_pos_npu[:rows],
                        lat_buf,
                        self.kv_arena,
                        sc_dim=sc_dim_w,
                        mla_arena_base=self.mla_arena_base[kv_src],
                        eps=self.norm_eps,
                    )
                    latent = lat_buf
                    fused_cr2_done = True
                else:
                    if comp.wboth_bf16_t is not None:
                        c_both = torch.matmul(x_norm, comp.wboth_bf16_t).float()
                        c_kv = c_both[:, : self.head_dim]
                        c_sc = c_both[:, self.head_dim : self.head_dim + sc_dim_w]
                    else:
                        x_f32 = x_norm.float()
                        c_kv = torch.matmul(x_f32, comp.wkv_weight.t())
                        c_sc = torch.matmul(x_f32, comp.wgate_weight.t())
                    c_slots = self.row_comp_slots_npu[:rows]
                    sc_dim = int(c_sc.shape[-1])
                    state = self.comp_even_state[comp.comp_idx]
                    if comp_cr2_ctx is not None:
                        (
                            ring_idx,
                            is_even,
                            is_odd,
                            group_pos_i32,
                            mla_in_page_slots,
                            idx_in_page_slots,
                            even_cs_pre,
                            odd_cs_pre,
                            prev_rows_pre,
                            is_seq_start_pre,
                        ) = comp_cr2_ctx
                        if prev_rows_pre is not None and is_seq_start_pre is not None:
                            prev_kv = c_kv.index_select(0, prev_rows_pre)
                            prev_sc = c_sc.index_select(0, prev_rows_pre)
                            prev_kv = torch.where(
                                is_seq_start_pre, state[c_slots, ring_idx, 0], prev_kv
                            )
                            prev_sc = torch.where(
                                is_seq_start_pre, state[c_slots, ring_idx, 1, :sc_dim], prev_sc
                            )
                            assert even_cs_pre is not None
                            state[even_cs_pre, ring_idx, 0] = c_kv
                            state[even_cs_pre, ring_idx, 1] = c_sc
                        else:
                            assert even_cs_pre is not None and odd_cs_pre is not None
                            state[even_cs_pre, ring_idx, 0] = c_kv
                            state[even_cs_pre, ring_idx, 1] = c_sc
                            prev_kv = state[odd_cs_pre, ring_idx, 0]
                            prev_sc = state[odd_cs_pre, ring_idx, 1, :sc_dim]
                    else:
                        ring_idx = ((pos_i32 // 2) & 7).to(torch.int64)
                        is_even = ((pos_i32 & 1) == 0) & valid_write
                        is_odd = ((pos_i32 & 1) == 1) & valid_write
                        if mixed_spec is not None:
                            v_b_m, v_w_m, p_b_m, p_w_m = mixed_spec
                            v_rows_m = v_b_m * v_w_m
                            prev_rows = (
                                torch.arange(rows, dtype=torch.int64, device=self.device) - 1
                            ).clamp(min=0)
                            prev_kv = c_kv.index_select(0, prev_rows)
                            prev_sc = c_sc.index_select(0, prev_rows)
                            is_seq_start = (self.row_rel_pos_npu[:rows] == 0).unsqueeze(-1)
                            prev_kv = torch.where(
                                is_seq_start, state[c_slots, ring_idx, 0], prev_kv
                            )
                            prev_sc = torch.where(
                                is_seq_start, state[c_slots, ring_idx, 1, :sc_dim], prev_sc
                            )
                            seq_max_pos_p = (
                                pos_i32[v_rows_m:]
                                .view(p_b_m, p_w_m)
                                .amax(dim=1, keepdim=True)
                                .expand(p_b_m, p_w_m)
                                .reshape(-1)
                            )
                            is_tail_even_p = is_even[v_rows_m:] & (
                                pos_i32[v_rows_m:] >= (seq_max_pos_p - 1)
                            )
                            is_write_even = torch.cat((is_even[:v_rows_m], is_tail_even_p), dim=0)
                            even_cs = torch.where(is_write_even, c_slots, torch.zeros_like(c_slots))
                            state[even_cs, ring_idx, 0] = c_kv
                            state[even_cs, ring_idx, 1] = c_sc
                        elif 1 <= uniform_width <= 16:
                            even_cs = torch.where(is_even, c_slots, torch.zeros_like(c_slots))
                            state[even_cs, ring_idx, 0] = c_kv
                            state[even_cs, ring_idx, 1] = c_sc
                            odd_cs = torch.where(is_odd, c_slots, torch.zeros_like(c_slots))
                            prev_kv = state[odd_cs, ring_idx, 0]
                            prev_sc = state[odd_cs, ring_idx, 1, :sc_dim]
                        elif uniform_width > 16:
                            prev_rows = (
                                torch.arange(rows, dtype=torch.int64, device=self.device) - 1
                            ).clamp(min=0)
                            prev_kv = c_kv.index_select(0, prev_rows)
                            prev_sc = c_sc.index_select(0, prev_rows)
                            # Replace sequence-start row (rel_pos == 0) with carried-over even state
                            is_seq_start = (self.row_rel_pos_npu[:rows] == 0).unsqueeze(-1)
                            start_kv = state[c_slots, ring_idx, 0]
                            start_sc = state[c_slots, ring_idx, 1, :sc_dim]
                            prev_kv = torch.where(is_seq_start, start_kv, prev_kv)
                            prev_sc = torch.where(is_seq_start, start_sc, prev_sc)
                            # Persist only the final even token per sequence (at most 1 per seq ->
                            # zero ring_idx collision and 100% NPUGraph-capturable for any q_len <= width)
                            seq_max_pos = (
                                pos_i32.view(num_seqs, uniform_width)
                                .amax(dim=1, keepdim=True)
                                .expand(num_seqs, uniform_width)
                                .reshape(-1)
                            )
                            is_tail_even = is_even & (pos_i32 >= (seq_max_pos - 1))
                            even_cs = torch.where(is_tail_even, c_slots, torch.zeros_like(c_slots))
                            state[even_cs, ring_idx, 0] = c_kv
                            state[even_cs, ring_idx, 1] = c_sc
                        else:
                            assert qsl_np is not None
                            prev_rows = (
                                torch.arange(rows, dtype=torch.int64, device=self.device) - 1
                            ).clamp(min=0)
                            prev_kv = c_kv.index_select(0, prev_rows)
                            prev_sc = c_sc.index_select(0, prev_rows)
                            for s_i in range(num_seqs):
                                s_beg = int(qsl_np[s_i])
                                s_end = int(qsl_np[s_i + 1])
                                if s_end <= s_beg:
                                    continue
                                prev_kv[s_beg] = state[c_slots[s_beg], ring_idx[s_beg], 0]
                                prev_sc[s_beg] = state[c_slots[s_beg], ring_idx[s_beg], 1, :sc_dim]
                                tail_lo = max(s_beg, s_end - 2)
                                for tr in range(tail_lo, s_end):
                                    p_tr = pos_i32[tr]
                                    ev_tr = ((p_tr & 1) == 0) & valid_write[tr]
                                    d_cs = torch.where(
                                        ev_tr, c_slots[tr], torch.zeros_like(c_slots[tr])
                                    )
                                    state[d_cs, ring_idx[tr], 0] = c_kv[tr]
                                    state[d_cs, ring_idx[tr], 1] = c_sc[tr]
                        group_pos_i32 = (pos_i32 - 1).clamp(min=0)
                        idx_in_page_slots = torch.where(
                            is_odd,
                            mla_pages * lat_pp + ((group_pos_i32 % 128) // 2).to(torch.int64),
                            torch.zeros_like(mla_pages),
                        )
                        mla_in_page_slots = (
                            idx_in_page_slots
                            if self.flash_offload is None
                            else torch.where(
                                ((pos_i32 & 1) == 1) & (hot_mla_pages > 0),
                                hot_mla_pages * lat_pp
                                + ((group_pos_i32 % 128) // 2).to(torch.int64),
                                torch.zeros_like(hot_mla_pages),
                            )
                        )

                    w1 = torch.sigmoid(c_sc - prev_sc)
                    pooled = torch.lerp(prev_kv, c_kv, w1).to(torch.bfloat16)
                    lat_buf = self.comp_lat_buf[:rows]
                    if (
                        rows >= 1
                        and self.head_dim in (128, 256, 512)
                        and self.rope_dim == 64
                        and pooled.is_contiguous()
                    ):
                        from xengine_worker.kernels_ascend.triton_mhc import (
                            is_triton_mhc_available,
                            triton_kv_norm_rope_scatter,
                        )

                        if is_triton_mhc_available():
                            assert group_pos_i32 is not None and mla_in_page_slots is not None
                            need_lat_norm = lw.indexer is not None and lw.indexer.owns_k
                            triton_kv_norm_rope_scatter(
                                pooled,
                                comp.norm_weight,
                                self.comp_cos_sin_npu,
                                group_pos_i32,
                                mla_in_page_slots,
                                self.kv_arena,
                                arena_base=self.mla_arena_base[kv_src],
                                norm_eps=self.norm_eps,
                                norm_out=lat_buf if need_lat_norm else None,
                                arena_scale=self.kv_arena_scale,
                            )
                            latent = lat_buf
                            fused_cr2_done = True
                    if not fused_cr2_done:
                        ascend_ops.rmsnorm_bf16(
                            pooled, comp.norm_weight, eps=self.norm_eps, out=lat_buf
                        )
                        latent = lat_buf

        # Store Indexer K before rotating `latent` for MLA
        idx = lw.indexer
        if idx is not None and idx.owns_k and latent is not None:
            assert (
                idx.wk_bf16 is not None
                and idx.k_norm_weight is not None
                and group_pos_i32 is not None
                and idx_in_page_slots is not None
            )
            k_lat = (
                ascend_ops.dense_bf16_gemm(latent, idx.wk_bf16)
                if idx.wk_bf16.shape[0] == self.head_dim
                else ascend_ops.dense_bf16_gemm(latent, idx.wk_bf16.t())
            )
            ext_idx = (
                ascend_ops.get_ascend_ops_extension()
                if self.ascend_cfg.enable_ascendc_ops
                else None
            )
            if ext_idx is not None:
                ext_idx.kv_norm_rope_scatter(
                    k_lat,
                    idx.k_norm_weight,
                    self.comp_cos_sin_npu,
                    group_pos_i32,
                    idx_in_page_slots,
                    self.indexer_k_cache[kv_src],
                    arena_base=0,
                    eps=self.norm_eps,
                )
            else:
                fused_idx_k_done = False
                if (
                    rows >= 1
                    and self.index_head_dim in (128, 256, 512)
                    and self.rope_dim == 64
                    and k_lat.dtype == torch.bfloat16
                    and k_lat.is_contiguous()
                ):
                    from xengine_worker.kernels_ascend.triton_mhc import (
                        is_triton_mhc_available,
                        triton_kv_norm_rope_scatter,
                    )

                    if is_triton_mhc_available():
                        triton_kv_norm_rope_scatter(
                            k_lat,
                            idx.k_norm_weight,
                            self.comp_cos_sin_npu,
                            group_pos_i32,
                            idx_in_page_slots,
                            self.indexer_k_cache[kv_src],
                            arena_base=0,
                            norm_eps=self.norm_eps,
                        )
                        fused_idx_k_done = True
                if not fused_idx_k_done:
                    ascend_ops.rmsnorm_bf16(k_lat, idx.k_norm_weight, eps=self.norm_eps, out=k_lat)
                    ascend_ops.apply_rope_inplace(
                        k_lat.unsqueeze(1),
                        self.comp_cos_sin_npu,
                        group_pos_i32,
                        rope_dim=self.rope_dim,
                        inverse=False,
                    )
                    self.indexer_k_cache[kv_src].view(-1, self.index_head_dim).index_copy_(
                        0, idx_in_page_slots, k_lat
                    )

        # Rotate `latent` and store into unified `kv_arena`
        if (
            comp is not None
            and latent is not None
            and not fused_comp_scatter_done
            and not (cr > 1 and fused_cr2_done)
        ):
            assert group_pos_i32 is not None and mla_in_page_slots is not None
            ascend_ops.apply_rope_inplace(
                latent.unsqueeze(1),
                self.comp_cos_sin_npu,
                group_pos_i32,
                rope_dim=self.rope_dim,
                inverse=False,
            )
            arena_mla_slots = self.mla_arena_base[kv_src] + mla_in_page_slots
            if self.kv_arena_scale is not None:
                ascend_ops.quant_scatter_fp8_kv_rows(
                    latent, arena_mla_slots, self.kv_arena, self.kv_arena_scale
                )
            else:
                self.kv_arena.view(-1, self.head_dim).index_copy_(0, arena_mla_slots, latent)

        if idx is None:
            return candidates_mask

        assert self.idx_q_buf is not None and self.idx_weights_buf is not None
        max_c = max_seq_len_bound // max(cr, 1)
        if max_c <= 0:
            self.shared_full_topk_buf[:rows, 128:] = -1
            return None if idx.is_candidate_source else candidates_mask

        pages_needed = min(self.bt_width, (max_c + lat_pp - 1) // lat_pp)
        eff_max_c = min(max_c, pages_needed * lat_pp)
        if eff_max_c <= self.index_topk:
            if skip_topk_fill:
                return None if idx.is_candidate_source else candidates_mask
            # Bit-exact fast path: when eff_max_c <= index_topk (512), every reachable
            # compressed token [0, comp_lens) is selected regardless of indexer scores
            # (k_pick == eff_max_c and num_blk <= candidate_topk_blocks). Skip redundant
            # q_idx/w_idx matmuls, RoPE, k_pages gather, bmm, HCCL all_reduce_f32, topk,
            # and sort while keeping indexer_k_cache fully populated above.
            comp_lens = (pos_i32 + 1) // max(cr, 1)
            if self._indexer_topk_enabled and self.flash_offload is None:
                ext_idx = ascend_ops.get_ascend_ops_extension()
                assert ext_idx is not None
                ext_idx.indexer_topk_slots_f32(
                    None,
                    None,
                    comp_lens,
                    self.row_seq_ids_npu[:rows],
                    self.mla_bt_npu,
                    self.shared_full_topk_buf[:rows],
                    n_c=eff_max_c,
                    lat_pp=lat_pp,
                    mla_arena_base=self.mla_arena_base[kv_src],
                    out_col_off=128,
                    topk=self.index_topk,
                )
                return None if idx.is_candidate_source else candidates_mask
            c_offs = self._comp_arange_npu[:eff_max_c]
            valid_pick = c_offs[None, :] < comp_lens[:, None]
            seq_ids_2d = self.row_seq_ids_npu[:rows, None]
            phys_mla_p = self._remap_mla_pages_npu(
                ascend_ops.gather_bt_2d(self.mla_bt_npu, seq_ids_2d, (c_offs // lat_pp)[None, :])
            )
            mla_slots = (
                self.mla_arena_base[kv_src] + phys_mla_p * lat_pp + (c_offs % lat_pp)[None, :]
            )
            picked_slots = torch.where(valid_pick & (phys_mla_p > 0), mla_slots, -1)
            self.shared_full_topk_buf[:rows, 128 : 128 + eff_max_c] = picked_slots
            if eff_max_c < self.index_topk:
                self.shared_full_topk_buf[:rows, 128 + eff_max_c : 128 + self.index_topk] = -1
            return None if idx.is_candidate_source else candidates_mask

        if idx.wq_b_mxfp8 is not None and idx.wq_b_mxfp8_sf is not None:
            q_idx = ascend_ops.dense_mxfp8_gemm(qr, idx.wq_b_mxfp8, idx.wq_b_mxfp8_sf).view(
                rows, self.index_local_heads, self.index_head_dim
            )
        else:
            q_idx_flat = self.idx_q_buf[:rows].view(rows, -1)
            ascend_ops.dense_bf16_gemm(qr, idx.wq_b_bf16.t(), out=q_idx_flat)
            q_idx = q_idx_flat.view(rows, self.index_local_heads, self.index_head_dim)
        ascend_ops.apply_rope_inplace(
            q_idx,
            self.comp_cos_sin_npu,
            pos_i32,
            rope_dim=self.rope_dim,
            inverse=False,
        )
        w_idx = self.idx_weights_buf[:rows]
        if x_norm is not None:
            ascend_ops.dense_bf16_gemm(x_norm, idx.weights_proj_bf16.t(), out=w_idx)
        else:
            assert qx_in is not None and sx_in is not None
            x_idx = qx_in.to(torch.bfloat16) * sx_in.to(torch.bfloat16).unsqueeze(-1)
            ascend_ops.dense_bf16_gemm(x_idx, idx.weights_proj_bf16.t(), out=w_idx)

        is_capturing = self.device.type == "npu" and torch.npu.is_current_stream_capturing()
        k_cache_key = (kv_src, pages_needed, eff_max_c)
        k_seq = (
            idx_k_seq_cache.get(k_cache_key)
            if (idx_k_seq_cache is not None and not is_capturing)
            else None
        )
        if k_seq is None:
            k_pages = self.indexer_k_cache[kv_src].index_select(
                0, self.mla_bt_npu[:num_seqs, :pages_needed].reshape(-1).to(torch.int64)
            )
            k_seq = k_pages.view(num_seqs, pages_needed * lat_pp, self.index_head_dim)[
                :, :eff_max_c, :
            ]
            if idx_k_seq_cache is not None and not is_capturing:
                idx_k_seq_cache.clear()
                idx_k_seq_cache[k_cache_key] = k_seq

        ext_idx = ascend_ops.get_ascend_ops_extension() if self._indexer_topk_enabled else None
        # Cap intermediate BF16 `[q_tile, index_local_heads, eff_max_c]` Indexer score buffers to
        # <= 512 MiB (`q_tile * eff_max_c <= 16,777,216`) during eager 32K/64K+ prefill so 64K
        # chunks (`2048 x 65536` -> 4.0 GiB un-tiled) never exhaust HBM headroom.
        max_idx_score_elems = 16_777_216
        if uniform_width >= 1:
            if (
                not is_capturing
                and ext_idx is None
                and num_seqs * uniform_width * eff_max_c > max_idx_score_elems
            ):
                from xengine_worker.kernels_ascend.triton_mhc import (
                    is_triton_mhc_available,
                    triton_indexer_relu_wsum_bf16,
                )

                use_triton_u = self.device.type == "npu" and is_triton_mhc_available()
                scores_local = torch.empty(
                    (rows, eff_max_c), dtype=torch.float32, device=self.device
                )
                w_tile = max(64, ((max_idx_score_elems // max(eff_max_c, 1)) // 64) * 64)
                for s_i in range(num_seqs):
                    base_r = s_i * uniform_width
                    for w0 in range(0, uniform_width, w_tile):
                        w1 = min(uniform_width, w0 + w_tile)
                        r0 = base_r + w0
                        r1 = base_r + w1
                        q_sub_u = q_idx[r0:r1].reshape(-1, self.index_head_dim)
                        raw_sub_u = torch.matmul(q_sub_u, k_seq[s_i].t()).view(
                            w1 - w0, self.index_local_heads, eff_max_c
                        )
                        if use_triton_u and (w1 - w0) >= 1:
                            triton_indexer_relu_wsum_bf16(
                                raw_sub_u,
                                w_idx[r0:r1].contiguous(),
                                scores_local,
                                weight_scale=self.index_weight_scale,
                                out_row_off=r0,
                            )
                        else:
                            w_sc_u = w_idx[r0:r1].float() * self.index_weight_scale
                            scores_local[r0:r1] = (
                                raw_sub_u.float().relu_() * w_sc_u.unsqueeze(-1)
                            ).sum(dim=1)
            else:
                q_bmm = q_idx.view(
                    num_seqs, uniform_width * self.index_local_heads, self.index_head_dim
                )
                raw_sc = torch.bmm(q_bmm, k_seq.transpose(1, 2)).view(
                    rows, self.index_local_heads, eff_max_c
                )
                if ext_idx is not None:
                    scores_local = torch.empty(
                        (rows, eff_max_c), dtype=torch.float32, device=self.device
                    )
                    ext_idx.indexer_relu_wsum_bf16(
                        raw_sc,
                        w_idx,
                        scores_local,
                        weight_scale=self.index_weight_scale,
                    )
                else:
                    from xengine_worker.kernels_ascend.triton_mhc import (
                        is_triton_mhc_available,
                        triton_indexer_relu_wsum_bf16,
                    )

                    if self.device.type == "npu" and is_triton_mhc_available():
                        scores_local = torch.empty(
                            (rows, eff_max_c), dtype=torch.float32, device=self.device
                        )
                        triton_indexer_relu_wsum_bf16(
                            raw_sc,
                            w_idx,
                            scores_local,
                            weight_scale=self.index_weight_scale,
                        )
                    else:
                        w_scaled_f32 = w_idx.float() * self.index_weight_scale
                        scores_local = (raw_sc.float().relu_() * w_scaled_f32.unsqueeze(-1)).sum(
                            dim=1
                        )
        else:
            assert qsl_np is not None
            scores_local = torch.zeros((rows, eff_max_c), dtype=torch.float32, device=self.device)
            from xengine_worker.kernels_ascend.triton_mhc import (
                is_triton_mhc_available,
                triton_indexer_relu_wsum_bf16,
            )

            use_triton_idx = (
                ext_idx is None and self.device.type == "npu" and is_triton_mhc_available()
            )
            w_scaled_f32 = (
                None if ext_idx is not None else (w_idx.float() * self.index_weight_scale)
            )
            r_tile = (
                max(64, ((max_idx_score_elems // max(eff_max_c, 1)) // 64) * 64)
                if (not is_capturing and ext_idx is None)
                else max(rows, 1)
            )
            for s_i in range(num_seqs):
                s_beg = int(qsl_np[s_i])
                s_end = int(qsl_np[s_i + 1])
                if s_end <= s_beg:
                    continue
                for r0 in range(s_beg, s_end, r_tile):
                    r1 = min(s_end, r0 + r_tile)
                    q_sub = q_idx[r0:r1].reshape(-1, self.index_head_dim)
                    raw_sub = torch.matmul(q_sub, k_seq[s_i].t()).view(
                        r1 - r0, self.index_local_heads, eff_max_c
                    )
                    if ext_idx is not None:
                        ext_idx.indexer_relu_wsum_bf16(
                            raw_sub,
                            w_idx[r0:r1],
                            scores_local[r0:r1],
                            weight_scale=self.index_weight_scale,
                        )
                    elif (
                        use_triton_idx
                        and (r1 - r0) >= 1
                        and raw_sub.dtype == torch.bfloat16
                        and raw_sub.is_contiguous()
                    ):
                        triton_indexer_relu_wsum_bf16(
                            raw_sub,
                            w_idx[r0:r1].contiguous(),
                            scores_local,
                            weight_scale=self.index_weight_scale,
                            out_row_off=r0,
                        )
                    else:
                        assert w_scaled_f32 is not None
                        scores_local[r0:r1] = (
                            raw_sub.float().relu_() * w_scaled_f32[r0:r1].unsqueeze(-1)
                        ).sum(dim=1)

        scores_red = scores_local
        self.tp_comm.all_reduce_f32(scores_red, output=scores_red)

        comp_lens = (pos_i32 + 1) if cr <= 1 else ((pos_i32 + 1) // cr)

        need_cand_blocks = False
        if idx.is_candidate_source:
            num_blk = (eff_max_c + self.candidate_block_size - 1) // self.candidate_block_size
            if num_blk <= self.candidate_topk_blocks:
                candidates_mask = None
            else:
                need_cand_blocks = True

        use_ext_idx = ext_idx is not None and self.flash_offload is None
        if use_ext_idx and not need_cand_blocks:
            cand_arg = (
                candidates_mask if (idx.uses_candidates and candidates_mask is not None) else None
            )
            assert ext_idx is not None
            ext_idx.indexer_topk_slots_f32(
                scores_red,
                cand_arg,
                comp_lens,
                self.row_seq_ids_npu[:rows],
                self.mla_bt_npu,
                self.shared_full_topk_buf[:rows],
                n_c=eff_max_c,
                lat_pp=lat_pp,
                mla_arena_base=self.mla_arena_base[kv_src],
                out_col_off=128,
                topk=self.index_topk,
            )
            return candidates_mask

        c_offs = self._comp_arange_npu[:eff_max_c]
        scores_red.masked_fill_(c_offs[None, :] >= comp_lens[:, None], -1.0e30)
        scores_masked = scores_red

        if need_cand_blocks:
            bs = self.candidate_block_size
            full_b = eff_max_c // bs
            if full_b * bs == eff_max_c:
                blk_sc = scores_masked.view(rows, full_b, bs).amax(dim=-1)
            else:
                head_sc = (
                    scores_masked[:, : full_b * bs].view(rows, full_b, bs).amax(dim=-1)
                    if full_b > 0
                    else None
                )
                tail_sc = scores_masked[:, full_b * bs : eff_max_c].amax(dim=-1, keepdim=True)
                blk_sc = torch.cat((head_sc, tail_sc), dim=-1) if head_sc is not None else tail_sc
            last_blk = ((comp_lens - 1).clamp(min=0)) // bs
            b_idx = self._comp_arange_npu[: blk_sc.shape[1]]
            blk_sc = torch.where(b_idx[None, :] == last_blk[:, None], 1.0e30, blk_sc)
            top_b = blk_sc.topk(self.candidate_topk_blocks, dim=-1)
            # Use float32 scatter_ to avoid Ascend 910C AiCPU bool.scatter_ fallback!
            keep_f32 = torch.zeros_like(blk_sc, dtype=torch.float32).scatter_(
                -1, top_b.indices, (top_b.values > -1.0e29).to(torch.float32)
            )
            if use_ext_idx:
                candidates_mask = (
                    (keep_f32 > 0.5)
                    .unsqueeze(-1)
                    .expand(-1, -1, bs)
                    .reshape(rows, -1)[:, :eff_max_c]
                )
                assert ext_idx is not None
                ext_idx.indexer_topk_slots_f32(
                    scores_red,
                    None,
                    comp_lens,
                    self.row_seq_ids_npu[:rows],
                    self.mla_bt_npu,
                    self.shared_full_topk_buf[:rows],
                    n_c=eff_max_c,
                    lat_pp=lat_pp,
                    mla_arena_base=self.mla_arena_base[kv_src],
                    out_col_off=128,
                    topk=self.index_topk,
                )
                return candidates_mask
            # Store compact `[rows, num_blk]` drop mask (`256x` smaller than expanded `[rows, eff_max_c]`)
            candidates_mask = keep_f32 <= 0.5
        elif idx.uses_candidates and candidates_mask is not None:
            bs = self.candidate_block_size
            num_cand_cols = int(candidates_mask.shape[1])
            if num_cand_cols * bs >= eff_max_c and num_cand_cols < eff_max_c:
                full_b = min(eff_max_c // bs, num_cand_cols)
                if full_b > 0:
                    scores_masked[:, : full_b * bs].view(rows, full_b, bs).masked_fill_(
                        candidates_mask[:, :full_b, None], -1.0e20
                    )
                if full_b * bs < eff_max_c and full_b < num_cand_cols:
                    scores_masked[:, full_b * bs : eff_max_c].masked_fill_(
                        candidates_mask[:, full_b : full_b + 1], -1.0e20
                    )
            else:
                scores_masked.masked_fill_(~candidates_mask[:, :eff_max_c], -1.0e20)

        k_pick = min(self.index_topk, eff_max_c)
        top_vals, top_c = scores_masked.topk(k_pick, dim=-1, sorted=False)
        # Sort in float32 to hit Ascend 910C AI Core Sort32 (int64 sort falls back to AiCPU!)
        top_c_f32, perm = top_c.to(torch.float32).sort(dim=-1)
        top_c_i32 = top_c_f32.to(torch.int32)
        top_vals_sorted = top_vals.gather(1, perm)
        valid_pick = (top_c_i32 < comp_lens[:, None]) & (top_vals_sorted > -1.0e19)

        seq_ids_2d = self.row_seq_ids_npu[:rows, None]
        logical_mla_p = ascend_ops.gather_bt_2d(self.mla_bt_npu, seq_ids_2d, top_c_i32 // lat_pp)
        if self.flash_offload is not None and self._flash_page_hits_npu is not None:
            is_first_mla_idx = (
                bool(self.kv_source_layers) and lw.layer_id == self.kv_source_layers[0]
            )
            if is_first_mla_idx or idx.is_candidate_source:
                valid_lp_i64 = (
                    torch.where(valid_pick, logical_mla_p, torch.zeros_like(logical_mla_p))
                    .reshape(-1)
                    .to(torch.int64)
                    .clamp(min=0, max=self.num_kv_pages + 1)
                )
                active_row_f32 = (mla_pages > 0).to(torch.float32)[:, None]
                tok_prob = torch.softmax(top_vals_sorted.clamp(min=-1.0e10), dim=-1)
                tok_w_f32 = torch.where(
                    valid_pick,
                    active_row_f32 * (0.05 + 32.0 * tok_prob),
                    torch.zeros_like(tok_prob),
                ).reshape(-1)
                self._flash_page_hits_npu.scatter_add_(0, valid_lp_i64, tok_w_f32)
                if allow_flash_on_demand:
                    self.flash_offload.ensure_eager_topk_resident(self._flash_page_hits_npu)
                if idx.is_candidate_source or (
                    self.candidate_source_layer < 0 and is_first_mla_idx
                ):
                    assert self._flash_page_hits_cpu is not None
                    self._flash_page_hits_cpu.copy_(self._flash_page_hits_npu, non_blocking=True)
        phys_mla_p = self._remap_mla_pages_npu(logical_mla_p)
        mla_slots = self.mla_arena_base[kv_src] + phys_mla_p * lat_pp + (top_c_i32 % lat_pp)
        picked_slots = torch.where(valid_pick & (phys_mla_p > 0), mla_slots, -1)
        self.shared_full_topk_buf[:rows, 128 : 128 + k_pick] = picked_slots
        if k_pick < self.index_topk:
            self.shared_full_topk_buf[:rows, 128 + k_pick : 128 + self.index_topk] = -1
        return candidates_mask

    def _remap_mla_pages_npu(self, logical_pages: torch.Tensor) -> torch.Tensor:
        """Translate `1`-based logical MLA page IDs to HBM Hot-Cache slots in O(1)."""
        if self.flash_offload is None:
            return logical_pages
        flat_idx = logical_pages.clamp(min=0, max=self.num_kv_pages + 1).reshape(-1).to(torch.int64)
        hot_flat = self.flash_offload.logical_to_hot_npu.index_select(0, flat_idx).clamp(min=0)
        if logical_pages.dtype != torch.int32:
            hot_flat = hot_flat.to(logical_pages.dtype)
        return hot_flat.view_as(logical_pages)
