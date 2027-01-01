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

from typing import TYPE_CHECKING

import torch

from xengine_worker.kernels_ascend.qwen4_ascend_ops.bridge_gdn import _Qwen4OpsGdnMixin

if TYPE_CHECKING:
    from xengine_worker.kernels_ascend.qwen4_ascend_ops.moe_ops import Qwen4MixMoeWorkspace


class Qwen4AscendOps(_Qwen4OpsGdnMixin):
    def qsa_prologue(
        self,
        qkv_idx: torch.Tensor,
        q_norm_w: torch.Tensor,
        k_norm_w: torch.Tensor,
        idx_q_norm_w: torch.Tensor,
        idx_k_norm_w: torch.Tensor,
        cos_sin: torch.Tensor,
        positions: torch.Tensor,
        slot_mapping: torch.Tensor,
        qsl: torch.Tensor,
        req_slots: torch.Tensor,
        q_out: torch.Tensor,
        gate_out: torch.Tensor,
        idx_q_out: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        idx_k_tails: torch.Tensor,
        idx_k_comp_cache: torch.Tensor,
        *,
        num_seqs: int,
        n_q: int,
        n_kv: int = 1,
        eps: float = 1.0e-6,
        is_decode: bool = True,
        save_idx_k_tails: torch.Tensor | None = None,
    ) -> None:
        kv_head_stride = int(k_cache[0].numel()) if (int(n_kv) > 1 and k_cache.ndim == 4) else 0
        self._lib.xengine_launch_qwen4_qsa_prologue(
            qkv_idx.data_ptr(),
            q_norm_w.data_ptr(),
            k_norm_w.data_ptr(),
            idx_q_norm_w.data_ptr(),
            idx_k_norm_w.data_ptr(),
            cos_sin.data_ptr(),
            positions.data_ptr(),
            slot_mapping.data_ptr(),
            qsl.data_ptr(),
            req_slots.data_ptr(),
            q_out.data_ptr(),
            gate_out.data_ptr(),
            idx_q_out.data_ptr(),
            k_cache.data_ptr(),
            v_cache.data_ptr(),
            idx_k_tails.data_ptr(),
            0 if save_idx_k_tails is None else save_idx_k_tails.data_ptr(),
            idx_k_comp_cache.data_ptr(),
            int(num_seqs),
            int(qkv_idx.shape[0]),
            int(n_q),
            int(n_kv),
            kv_head_stride,
            int(qkv_idx.shape[1]),
            float(eps),
            1 if is_decode else 0,
            1 if save_idx_k_tails is not None else 0,
            self._stream_ptr(qkv_idx.device),
        )

    def qsa_idx_score(
        self,
        idx_q: torch.Tensor,
        idx_k_comp: torch.Tensor,
        block_table: torch.Tensor,
        positions: torch.Tensor,
        tok_to_seq: torch.Tensor,
        scores_out: torch.Tensor,
        *,
        min_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self._lib.xengine_launch_qwen4_qsa_idx_score(
            idx_q.data_ptr(),
            idx_k_comp.data_ptr(),
            block_table.data_ptr(),
            positions.data_ptr(),
            tok_to_seq.data_ptr(),
            0 if min_pos is None else min_pos.data_ptr(),
            scores_out.data_ptr(),
            int(idx_q.shape[0]),
            int(block_table.shape[1]),
            int(scores_out.shape[1]),
            0 if min_pos is None else 1,
            self._stream_ptr(idx_q.device),
        )
        return scores_out

    def qsa_tile_mean_idx_q(
        self,
        idx_q: torch.Tensor,
        tile_begs: torch.Tensor,
        tile_lens: torch.Tensor,
        out: torch.Tensor,
    ) -> torch.Tensor:
        self._lib.xengine_launch_qwen4_qsa_tile_mean_idx_q(
            idx_q.data_ptr(),
            tile_begs.data_ptr(),
            tile_lens.data_ptr(),
            out.data_ptr(),
            int(out.shape[0]),
            self._stream_ptr(idx_q.device),
        )
        return out

    def qsa_cube_idx_score_epilogue(
        self,
        dots: torch.Tensor,
        max_pos: torch.Tensor,
        scores_out: torch.Tensor,
        *,
        min_pos: torch.Tensor | None = None,
    ) -> torch.Tensor:
        self._lib.xengine_launch_qwen4_qsa_cube_idx_score_epilogue(
            dots.data_ptr(),
            max_pos.data_ptr(),
            0 if min_pos is None else min_pos.data_ptr(),
            scores_out.data_ptr(),
            int(scores_out.shape[0]),
            int(scores_out.shape[1]),
            0 if min_pos is None else 1,
            self._stream_ptr(dots.device),
        )
        return scores_out

    def qsa_sort_int32_rows(
        self,
        inp: torch.Tensor,
        out: torch.Tensor,
    ) -> torch.Tensor:
        self._lib.xengine_launch_qwen4_qsa_sort_int32_rows(
            inp.data_ptr(),
            out.data_ptr(),
            int(inp.shape[0]),
            int(inp.shape[1]),
            self._stream_ptr(inp.device),
        )
        return out

    def qsa_gather_sparse_kv(
        self,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        block_table: torch.Tensor,
        positions: torch.Tensor,
        tok_to_seq: torch.Tensor,
        sparse_blks: torch.Tensor,
        k_out: torch.Tensor,
        v_out: torch.Tensor,
    ) -> None:
        self._lib.xengine_launch_qwen4_qsa_gather_sparse_kv(
            k_cache.data_ptr(),
            v_cache.data_ptr(),
            block_table.data_ptr(),
            positions.data_ptr(),
            tok_to_seq.data_ptr(),
            sparse_blks.data_ptr(),
            k_out.data_ptr(),
            v_out.data_ptr(),
            int(sparse_blks.shape[0]),
            int(block_table.shape[1]),
            int(sparse_blks.shape[1]),
            int(k_out.shape[1]),
            self._stream_ptr(k_cache.device),
        )

    def qsa_paged_gqa_gated(
        self,
        q: torch.Tensor,
        gate: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        block_table: torch.Tensor,
        positions: torch.Tensor,
        tok_to_seq: torch.Tensor,
        out: torch.Tensor,
        *,
        sparse_blks: torch.Tensor | None = None,
        part_o: torch.Tensor | None = None,
        part_m: torch.Tensor | None = None,
        part_l: torch.Tensor | None = None,
        num_splits: int = 1,
        sm_scale: float = 0.0625,
    ) -> torch.Tensor:
        if k_cache.ndim == 4:
            n_kv = int(k_cache.shape[0])
            g_q = int(q.shape[1]) // n_kv
            for kh in range(n_kv):
                q_sub = q[:, kh * g_q : (kh + 1) * g_q].contiguous()
                g_sub = gate[:, kh * g_q : (kh + 1) * g_q].contiguous()
                o_sub = torch.empty_like(q_sub)
                self.qsa_paged_gqa_gated(
                    q_sub,
                    g_sub,
                    k_cache[kh],
                    v_cache[kh],
                    block_table,
                    positions,
                    tok_to_seq,
                    o_sub,
                    sparse_blks=sparse_blks,
                    part_o=part_o,
                    part_m=part_m,
                    part_l=part_l,
                    num_splits=num_splits,
                    sm_scale=sm_scale,
                )
                out[:, kh * g_q : (kh + 1) * g_q].copy_(o_sub)
            return out
        num_rows = int(q.shape[0])
        hq = int(q.shape[1])
        max_pages = int(block_table.shape[1])
        max_sb = 0 if sparse_blks is None else int(sparse_blks.shape[1])
        sb_ptr = 0 if sparse_blks is None else sparse_blks.data_ptr()
        if (
            num_splits > 1
            and part_o is not None
            and part_m is not None
            and part_l is not None
            and num_rows * num_splits <= self._aiv_cores
        ):
            self._lib.xengine_launch_qwen4_qsa_paged_gqa_splitk(
                q.data_ptr(),
                gate.data_ptr(),
                k_cache.data_ptr(),
                v_cache.data_ptr(),
                block_table.data_ptr(),
                positions.data_ptr(),
                tok_to_seq.data_ptr(),
                sb_ptr,
                part_o.data_ptr(),
                part_m.data_ptr(),
                part_l.data_ptr(),
                out.data_ptr(),
                num_rows,
                hq,
                max_pages,
                max_sb,
                int(num_splits),
                float(sm_scale),
                self._stream_ptr(q.device),
            )
            return out
        self._lib.xengine_launch_qwen4_qsa_paged_gqa_fwd(
            q.data_ptr(),
            gate.data_ptr(),
            k_cache.data_ptr(),
            v_cache.data_ptr(),
            block_table.data_ptr(),
            positions.data_ptr(),
            tok_to_seq.data_ptr(),
            sb_ptr,
            out.data_ptr(),
            num_rows,
            hq,
            max_pages,
            max_sb,
            float(sm_scale),
            self._stream_ptr(q.device),
        )
        return out

    def qsa_sigmoid_gate_mul(
        self, attn_out: torch.Tensor, gate: torch.Tensor, out: torch.Tensor
    ) -> torch.Tensor:
        self._lib.xengine_launch_qwen4_qsa_sigmoid_gate_mul(
            attn_out.data_ptr(),
            gate.data_ptr(),
            out.data_ptr(),
            int(attn_out.numel()),
            self._stream_ptr(attn_out.device),
        )
        return out

    def moe_unpermute_add_shared(
        self,
        dn: torch.Tensor,
        row_idx: torch.Tensor,
        topk_w: torch.Tensor,
        out: torch.Tensor,
        *,
        shared_partial: torch.Tensor | None = None,
        shared_gate: torch.Tensor | None = None,
        num_tokens: int,
        top_k: int,
    ) -> torch.Tensor:
        if not self.has_moe_unpermute_add_shared:
            raise RuntimeError("xengine_launch_qwen4_moe_unpermute_add_shared symbol unavailable")
        hidden = int(dn.shape[1])
        rows_pad = int(out.shape[0])
        if rows_pad < int(num_tokens):
            raise ValueError(f"out rows {rows_pad} < num_tokens {num_tokens}")
        sh_ptr = int(shared_partial.data_ptr()) if shared_partial is not None else 0
        sg_ptr = (
            int(shared_gate.data_ptr())
            if (shared_partial is not None and shared_gate is not None)
            else 0
        )
        self._lib.xengine_launch_qwen4_moe_unpermute_add_shared(
            dn.data_ptr(),
            row_idx.data_ptr(),
            topk_w.data_ptr(),
            sh_ptr,
            sg_ptr,
            out.data_ptr(),
            int(num_tokens),
            rows_pad,
            int(dn.shape[0]),
            int(top_k),
            hidden,
            self._stream_ptr(dn.device),
        )
        return out

    def qsa_gather_contig_kv(
        self,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        block_table: torch.Tensor,
        positions: torch.Tensor,
        k_out: torch.Tensor,
        v_out: torch.Tensor,
        *,
        mask_out: torch.Tensor | None = None,
        row_stride: int = 1,
    ) -> None:
        if not self.has_qsa_gather_contig_kv:
            raise RuntimeError("xengine_launch_qwen4_qsa_gather_contig_kv symbol unavailable")
        num_seqs = int(k_out.shape[0])
        max_contig_kv = int(k_out.shape[1])
        page_tok = int(k_cache.shape[1])
        if page_tok <= 0 or (max_contig_kv % page_tok) != 0:
            raise ValueError(
                f"k_out kv_cap {max_contig_kv} must be a multiple of page_tok {page_tok}"
            )
        max_contig_pages = max_contig_kv // page_tok
        mask_ptr = int(mask_out.data_ptr()) if mask_out is not None else 0
        if mask_out is not None and (max_contig_kv % 32) != 0:
            raise ValueError(f"mask_out width {max_contig_kv} must be 32-byte aligned")
        self._lib.xengine_launch_qwen4_qsa_gather_contig_kv(
            k_cache.data_ptr(),
            v_cache.data_ptr(),
            block_table.data_ptr(),
            positions.data_ptr(),
            k_out.data_ptr(),
            v_out.data_ptr(),
            mask_ptr,
            num_seqs,
            int(block_table.shape[1]),
            max_contig_pages,
            int(k_cache.shape[0]),
            int(row_stride),
            self._stream_ptr(k_cache.device),
        )

    def router_softmax_topk8_shared(
        self,
        router_shared: torch.Tensor,
        topk_w: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_gate: torch.Tensor,
        shared_act: torch.Tensor,
        *,
        num_experts: int = 256,
        top_k: int = 8,
    ) -> None:
        self._lib.xengine_launch_qwen4_router_softmax_topk8_shared(
            router_shared.data_ptr(),
            topk_w.data_ptr(),
            topk_ids.data_ptr(),
            shared_gate.data_ptr(),
            shared_act.data_ptr(),
            int(router_shared.shape[0]),
            int(num_experts),
            int(top_k),
            int(shared_act.shape[1]),
            int(router_shared.shape[1]),
            self._stream_ptr(router_shared.device),
        )

    def batch_rollback_states(
        self,
        ssm_states: torch.Tensor,
        save_ssm: torch.Tensor,
        conv_states: torch.Tensor,
        save_conv: torch.Tensor,
        idx_k_tails: torch.Tensor,
        save_idx_k: torch.Tensor,
        ple_conv: torch.Tensor,
        save_ple_conv: torch.Tensor,
        ple_hist: torch.Tensor,
        save_ple_hist: torch.Tensor,
        dst_slots: torch.Tensor,
        src_slots: torch.Tensor,
        *,
        num_rb: int,
        save_ssm_deltas: torch.Tensor | None = None,
    ) -> None:
        if num_rb <= 0:
            return
        if save_ssm_deltas is not None and self.has_batch_rollback_states_delta:
            self._lib.xengine_launch_qwen4_batch_rollback_states_delta(
                ssm_states.data_ptr(),
                save_ssm.data_ptr(),
                save_ssm_deltas.data_ptr(),
                conv_states.data_ptr(),
                save_conv.data_ptr(),
                idx_k_tails.data_ptr(),
                save_idx_k.data_ptr(),
                ple_conv.data_ptr(),
                save_ple_conv.data_ptr(),
                ple_hist.data_ptr(),
                save_ple_hist.data_ptr(),
                dst_slots.data_ptr(),
                src_slots.data_ptr(),
                int(num_rb),
                int(ssm_states.shape[0]),
                int(idx_k_tails.shape[0]),
                int(ssm_states.shape[1]),
                int(save_conv.shape[1]),
                int(save_ssm.shape[1]),
                int(ssm_states.shape[2]),
                int(conv_states.shape[3]),
                int(ple_conv.shape[-1]),
                self._stream_ptr(ssm_states.device),
            )
            return
        self._lib.xengine_launch_qwen4_batch_rollback_states(
            ssm_states.data_ptr(),
            save_ssm.data_ptr(),
            conv_states.data_ptr(),
            save_conv.data_ptr(),
            idx_k_tails.data_ptr(),
            save_idx_k.data_ptr(),
            ple_conv.data_ptr(),
            save_ple_conv.data_ptr(),
            ple_hist.data_ptr(),
            save_ple_hist.data_ptr(),
            dst_slots.data_ptr(),
            src_slots.data_ptr(),
            int(num_rb),
            int(ssm_states.shape[0]),
            int(idx_k_tails.shape[0]),
            int(ssm_states.shape[1]),
            int(save_ssm.shape[1]),
            int(ssm_states.shape[2]),
            int(conv_states.shape[3]),
            int(ple_conv.shape[-1]),
            self._stream_ptr(ssm_states.device),
        )

    def mtp_fuse_streams(
        self, fc_emb: torch.Tensor, fc_hid: torch.Tensor, out: torch.Tensor
    ) -> torch.Tensor:
        self._lib.xengine_launch_qwen4_mtp_fuse_streams(
            fc_emb.data_ptr(),
            fc_hid.data_ptr(),
            out.data_ptr(),
            int(fc_emb.shape[0]),
            int(fc_emb.shape[-1]),
            self._stream_ptr(fc_emb.device),
        )
        return out

    @property
    def has_stage_verify_rollback_mtp(self) -> bool:
        return hasattr(self._lib, "xengine_launch_qwen4_stage_verify_rollback_mtp")

    @property
    def has_packed_step_io(self) -> bool:
        return (
            hasattr(self._lib, "xengine_launch_qwen4_unpack_step_inputs")
            and hasattr(self._lib, "xengine_launch_qwen4_stage_prefill_mtp")
            and hasattr(self._lib, "xengine_launch_qwen4_pack_step_outputs")
        )

    def unpack_step_inputs(
        self,
        *,
        packed_i32: torch.Tensor,
        token_ids: torch.Tensor,
        positions: torch.Tensor,
        req_slots: torch.Tensor,
        slots_i64: torch.Tensor,
        qsl: torch.Tensor,
        tok_to_seq: torch.Tensor,
        block_table: torch.Tensor,
        slot_mapping: torch.Tensor,
        sample_rows: torch.Tensor,
        total_tokens: int,
        copy_rows: int,
        num_seqs: int,
        copy_seqs: int,
        active_pages: int,
        bt_pack_stride: int,
        page_block_tokens: int,
        dummy_slot: int,
        dummy_kv_page: int,
        off_pos: int,
        off_rs: int,
        off_qsl: int,
        off_sr: int,
        off_bt: int,
        num_sample_pack: int = 0,
        sample_pad_len: int = 0,
        use_dev_tok: bool = False,
        write_qsl_tts: bool = True,
        write_slots_i64: bool = False,
        host_packed_i32: torch.Tensor | None = None,
        host_pack_bytes: int = 0,
        stream_ptr: int = 0,
    ) -> None:
        flags = (
            (1 if use_dev_tok else 0)
            | (2 if write_qsl_tts else 0)
            | (4 if write_slots_i64 else 0)
        )
        s_ptr = stream_ptr if stream_ptr != 0 else self._stream_ptr(packed_i32.device)
        self._lib.xengine_launch_qwen4_unpack_step_inputs(
            host_packed_i32.data_ptr() if host_packed_i32 is not None else 0,
            packed_i32.data_ptr(),
            token_ids.data_ptr(),
            positions.data_ptr(),
            req_slots.data_ptr(),
            slots_i64.data_ptr(),
            qsl.data_ptr(),
            tok_to_seq.data_ptr(),
            block_table.data_ptr(),
            slot_mapping.data_ptr(),
            sample_rows.data_ptr(),
            int(host_pack_bytes),
            int(total_tokens),
            int(copy_rows),
            int(num_seqs),
            int(copy_seqs),
            int(active_pages),
            int(block_table.shape[1]),
            int(bt_pack_stride),
            int(page_block_tokens),
            int(dummy_slot),
            int(dummy_kv_page),
            int(off_pos),
            int(off_rs),
            int(off_qsl),
            int(off_sr),
            int(off_bt),
            int(num_sample_pack),
            int(sample_pad_len),
            int(flags),
            s_ptr,
        )

    def stage_prefill_mtp(
        self,
        *,
        out_tokens: torch.Tensor,
        runner_tokens: torch.Tensor,
        runner_positions: torch.Tensor,
        runner_req_slots: torch.Tensor,
        runner_slot_mapping: torch.Tensor,
        runner_tok_to_seq: torch.Tensor,
        runner_qsl: torch.Tensor,
        runner_bt: torch.Tensor,
        slot_last_tok: torch.Tensor,
        mtp_tokens: torch.Tensor,
        mtp_positions: torch.Tensor,
        mtp_req_slots: torch.Tensor,
        mtp_slot_mapping: torch.Tensor,
        mtp_row_seq_ids: torch.Tensor,
        mtp_qsl: torch.Tensor,
        mtp_bt: torch.Tensor,
        mtp_batch_last_rows: torch.Tensor,
        mtp_tail_req_slots: torch.Tensor,
        mtp_tail_positions: torch.Tensor,
        mtp_tail_slot_mapping: torch.Tensor,
        num_seqs: int,
        p_seq_b: int,
        total_tokens: int,
        p_rows_b: int,
        k_draft: int,
        active_pages: int,
        page_block_tokens: int,
        dummy_slot: int,
        dummy_kv_page: int,
    ) -> None:
        self._lib.xengine_launch_qwen4_stage_prefill_mtp(
            out_tokens.data_ptr(),
            runner_tokens.data_ptr(),
            runner_positions.data_ptr(),
            runner_req_slots.data_ptr(),
            runner_slot_mapping.data_ptr(),
            runner_tok_to_seq.data_ptr(),
            runner_qsl.data_ptr(),
            runner_bt.data_ptr(),
            slot_last_tok.data_ptr(),
            mtp_tokens.data_ptr(),
            mtp_positions.data_ptr(),
            mtp_req_slots.data_ptr(),
            mtp_slot_mapping.data_ptr(),
            mtp_row_seq_ids.data_ptr(),
            mtp_qsl.data_ptr(),
            mtp_bt.data_ptr(),
            mtp_batch_last_rows.data_ptr(),
            mtp_tail_req_slots.data_ptr(),
            mtp_tail_positions.data_ptr(),
            mtp_tail_slot_mapping.data_ptr(),
            int(num_seqs),
            int(p_seq_b),
            int(total_tokens),
            int(p_rows_b),
            int(k_draft),
            int(runner_bt.shape[1]),
            int(active_pages),
            int(page_block_tokens),
            int(dummy_slot),
            int(dummy_kv_page),
            int(mtp_tail_positions.shape[1]),
            self._stream_ptr(out_tokens.device),
        )

    def pack_step_outputs(
        self,
        *,
        out_tokens: torch.Tensor,
        out_logprobs: torch.Tensor,
        draft_tokens: torch.Tensor,
        packed_out: torch.Tensor,
        num_out: int,
        num_seqs: int,
        k_draft: int,
        host_packed_out: torch.Tensor | None = None,
    ) -> None:
        self._lib.xengine_launch_qwen4_pack_step_outputs(
            out_tokens.data_ptr(),
            out_logprobs.data_ptr(),
            draft_tokens.data_ptr(),
            packed_out.data_ptr(),
            host_packed_out.data_ptr() if host_packed_out is not None else 0,
            int(num_out),
            int(num_seqs),
            int(k_draft),
            int(draft_tokens.shape[1]),
            self._stream_ptr(out_tokens.device),
        )

    def stage_verify_rollback_mtp(
        self,
        *,
        out_tokens: torch.Tensor,
        token_ids: torch.Tensor,
        positions: torch.Tensor,
        req_slots: torch.Tensor,
        qsl: torch.Tensor,
        runner_bt: torch.Tensor,
        rb_dst: torch.Tensor,
        rb_src: torch.Tensor,
        mtp_tokens: torch.Tensor,
        mtp_positions: torch.Tensor,
        mtp_req_slots: torch.Tensor,
        mtp_slot_mapping: torch.Tensor,
        mtp_row_seq_ids: torch.Tensor,
        mtp_accept_src_rows: torch.Tensor,
        mtp_qsl: torch.Tensor,
        mtp_bt: torch.Tensor,
        mtp_batch_last_rows: torch.Tensor,
        mtp_tail_req_slots: torch.Tensor,
        mtp_tail_positions: torch.Tensor,
        mtp_tail_slot_mapping: torch.Tensor,
        num_seqs: int,
        mtp_bucket: int,
        total_verify_rows: int,
        k_draft: int,
        active_pages: int,
        page_block_tokens: int,
        dummy_slot: int,
        dummy_kv_page: int,
    ) -> None:
        self._lib.xengine_launch_qwen4_stage_verify_rollback_mtp(
            out_tokens.data_ptr(),
            token_ids.data_ptr(),
            positions.data_ptr(),
            req_slots.data_ptr(),
            qsl.data_ptr(),
            runner_bt.data_ptr(),
            rb_dst.data_ptr(),
            rb_src.data_ptr(),
            mtp_tokens.data_ptr(),
            mtp_positions.data_ptr(),
            mtp_req_slots.data_ptr(),
            mtp_slot_mapping.data_ptr(),
            mtp_row_seq_ids.data_ptr(),
            mtp_accept_src_rows.data_ptr(),
            mtp_qsl.data_ptr(),
            mtp_bt.data_ptr(),
            mtp_batch_last_rows.data_ptr(),
            mtp_tail_req_slots.data_ptr(),
            mtp_tail_positions.data_ptr(),
            mtp_tail_slot_mapping.data_ptr(),
            int(num_seqs),
            int(mtp_bucket),
            int(total_verify_rows),
            int(k_draft),
            int(runner_bt.shape[1]),
            int(active_pages),
            int(page_block_tokens),
            int(dummy_slot),
            int(dummy_kv_page),
            int(mtp_tail_positions.shape[1]),
            self._stream_ptr(out_tokens.device),
        )

    def mtp_idx_k_tail_copy(
        self,
        tails: torch.Tensor,
        saved: torch.Tensor,
        req_slots: torch.Tensor,
        *,
        num_seqs: int,
        restore: bool,
    ) -> None:
        self._lib.xengine_launch_qwen4_mtp_idx_k_tail_copy(
            tails.data_ptr(),
            saved.data_ptr(),
            req_slots.data_ptr(),
            int(num_seqs),
            1 if restore else 0,
            self._stream_ptr(tails.device),
        )

    def p2p_ar_hc_combine_rmsnorm(
        self,
        local_in: torch.Tensor,
        peer_ptrs: torch.Tensor,
        epoch: torch.Tensor,
        hyper: torch.Tensor,
        inj: torch.Tensor,
        *,
        next_w: torch.Tensor | None = None,
        next_h_norm: torch.Tensor | None = None,
        rank: int,
        world_size: int,
        eps: float = 1.0e-6,
    ) -> None:
        self._lib.xengine_launch_qwen4_p2p_ar_hc_combine_rmsnorm(
            local_in.data_ptr(),
            peer_ptrs.data_ptr(),
            epoch.data_ptr(),
            hyper.data_ptr(),
            inj.data_ptr(),
            0 if next_w is None else next_w.data_ptr(),
            0 if next_h_norm is None else next_h_norm.data_ptr(),
            int(local_in.shape[0]),
            int(local_in.shape[1]),
            int(rank),
            int(world_size),
            float(eps),
            self._stream_ptr(local_in.device),
        )

    def p2p_rs_hc_combine_rmsnorm_mc(
        self,
        local_in: torch.Tensor,
        peer_ptrs: torch.Tensor,
        epoch: torch.Tensor,
        hyper: torch.Tensor,
        inj: torch.Tensor,
        *,
        next_w: torch.Tensor | None = None,
        next_h_norm: torch.Tensor | None = None,
        rank: int,
        world_size: int,
        eps: float = 1.0e-6,
    ) -> None:
        self._lib.xengine_launch_qwen4_p2p_rs_hc_combine_rmsnorm_mc(
            local_in.data_ptr(),
            peer_ptrs.data_ptr(),
            epoch.data_ptr(),
            hyper.data_ptr(),
            inj.data_ptr(),
            0 if next_w is None else next_w.data_ptr(),
            0 if next_h_norm is None else next_h_norm.data_ptr(),
            int(hyper.shape[0]),
            int(local_in.shape[1]),
            int(rank),
            int(world_size),
            float(eps),
            self._stream_ptr(local_in.device),
        )

    def has_mix_w8a8_moe(self) -> bool:
        return hasattr(self._lib, "xengine_launch_qwen4_mix_w8a8_moe")

    def mix_w8a8_moe(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_w: torch.Tensor,
        w13_nz: torch.Tensor,
        w13_sc: torch.Tensor,
        w2_nz: torch.Tensor,
        w2_sc: torch.Tensor,
        ws: Qwen4MixMoeWorkspace,
        out: torch.Tensor,
        *,
        rank: int,
        world_size: int,
        e_lo: int,
        e_loc: int,
        top_k: int = 8,
        shared_partial: torch.Tensor | None = None,
        shared_gate: torch.Tensor | None = None,
        peer_ptrs: torch.Tensor | None = None,
        epoch: torch.Tensor | None = None,
        use_mc_p2p: bool = False,
        hyper: torch.Tensor | None = None,
        inj: torch.Tensor | None = None,
        next_w: torch.Tensor | None = None,
        next_h_norm: torch.Tensor | None = None,
        eps: float = 1.0e-6,
    ) -> torch.Tensor:
        has_shared = 1 if (shared_partial is not None and shared_gate is not None) else 0
        slot_cap = (32 if use_mc_p2p else 8) * 1024 * 1024
        do_p2p = (
            1
            if (
                peer_ptrs is not None
                and epoch is not None
                and world_size > 1
                and world_size * int(x.numel()) * 2 <= slot_cap
            )
            else 0
        )
        fuse_hc = do_p2p and hyper is not None and inj is not None
        rows_t = int(x.shape[0])
        hidden_h = int(x.shape[1])
        inter_i = int(w2_nz.shape[2]) * int(w2_nz.shape[5]) * 32
        from xengine_worker.models._qwen4_common import should_use_qwen4_mix_moe_prefill

        if should_use_qwen4_mix_moe_prefill(
            rows=rows_t,
            hidden_size=hidden_h,
            inter_size=inter_i,
            do_p2p_ar=bool(do_p2p),
            has_prefill_kernel=self.has_mix_w8a8_moe_prefill,
        ):
            self._lib.xengine_launch_qwen4_mix_w8a8_moe_prefill(
                x.data_ptr(),
                topk_ids.data_ptr(),
                topk_w.data_ptr(),
                shared_partial.data_ptr() if has_shared and shared_partial is not None else 0,
                shared_gate.data_ptr() if has_shared and shared_gate is not None else 0,
                w13_nz.data_ptr(),
                w13_sc.data_ptr(),
                w2_nz.data_ptr(),
                w2_sc.data_ptr(),
                ws.x_i8.data_ptr(),
                ws.x_sc.data_ptr(),
                ws.slot_eid.data_ptr(),
                ws.slot_cnt.data_ptr(),
                ws.slot_xsc.data_ptr(),
                ws.tok_map.data_ptr(),
                ws.num_act.data_ptr(),
                ws.route_ws.data_ptr(),
                ws.a13_zz.data_ptr(),
                ws.c13_i32.data_ptr(),
                ws.a2_zz.data_ptr(),
                ws.a2_sc.data_ptr(),
                ws.c2_i32.data_ptr(),
                out.data_ptr(),
                rows_t,
                hidden_h,
                inter_i,
                int(e_lo),
                int(e_loc),
                int(top_k),
                int(ws.max_slots),
                has_shared,
                self._stream_ptr(x.device),
            )
            return out
        self._lib.xengine_launch_qwen4_mix_w8a8_moe(
            x.data_ptr(),
            topk_ids.data_ptr(),
            topk_w.data_ptr(),
            shared_partial.data_ptr() if has_shared and shared_partial is not None else 0,
            shared_gate.data_ptr() if has_shared and shared_gate is not None else 0,
            w13_nz.data_ptr(),
            w13_sc.data_ptr(),
            w2_nz.data_ptr(),
            w2_sc.data_ptr(),
            peer_ptrs.data_ptr() if do_p2p and peer_ptrs is not None else 0,
            epoch.data_ptr() if do_p2p and epoch is not None else 0,
            ws.x_i8.data_ptr(),
            ws.x_sc.data_ptr(),
            ws.slot_eid.data_ptr(),
            ws.slot_cnt.data_ptr(),
            ws.slot_tok.data_ptr(),
            ws.slot_xsc.data_ptr(),
            ws.tok_map.data_ptr(),
            ws.num_act.data_ptr(),
            ws.route_ws.data_ptr(),
            ws.a13_zz.data_ptr(),
            ws.c13_i32.data_ptr(),
            ws.a2_zz.data_ptr(),
            ws.a2_sc.data_ptr(),
            ws.c2_i32.data_ptr(),
            ws.y_local.data_ptr(),
            out.data_ptr(),
            hyper.data_ptr() if fuse_hc and hyper is not None else 0,
            inj.data_ptr() if fuse_hc and inj is not None else 0,
            next_w.data_ptr() if fuse_hc and next_w is not None else 0,
            next_h_norm.data_ptr() if fuse_hc and next_h_norm is not None else 0,
            int(x.shape[0]),
            int(x.shape[1]),
            int(w2_nz.shape[2]) * int(w2_nz.shape[5]) * 32,
            int(rank),
            int(world_size),
            int(e_lo),
            int(e_loc),
            int(top_k),
            int(ws.max_slots),
            has_shared,
            do_p2p,
            1 if (do_p2p and use_mc_p2p) else 0,
            float(eps),
            self._stream_ptr(x.device),
        )
        return out
