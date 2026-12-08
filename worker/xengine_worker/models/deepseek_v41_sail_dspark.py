# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Native 3-layer DSpark (`mtp.0..2` + `markov_head`) drafter for SAIL DeepSeek-V4.1."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from xengine_worker.kernels_sail import dsv41_sail_ops as sail_ops
from xengine_worker.shm_bridge import (
    DECODE_GRAPH_BUCKETS,
    SeqResult,
    select_decode_bucket,
)
from xengine_worker.spec_decode import VerifiedSequence

if TYPE_CHECKING:
    from xengine_worker.models.deepseek_v41_sail import DeepSeekV41SailStepRunner


# ---------------------------------------------------------------------------
# Native DSpark (`mtp.0..2` + `markov_head`) Drafter on SAIL / ICNLink
# ---------------------------------------------------------------------------


class DeepSeekV41SailDSparkDrafter:
    """Native 3-layer DSpark MTP + Markov head drafter (`K <= 5`, zero NCCL, CUDA-Graphed)."""

    def __init__(self, runner: DeepSeekV41SailStepRunner) -> None:
        self.runner = runner
        self.num_draft_tokens: int = runner.num_spec_tokens
        self.noise_token_id: int = runner.dspark_noise_token_id
        self.vpr: int = runner.vocab_per_rank
        k = self.num_draft_tokens

        max_draft_rows = min(512, runner.max_step_tokens)
        self.draft_buckets: list[int] = [
            b
            for b in DECODE_GRAPH_BUCKETS
            if b <= runner.max_graph_bucket and b * k <= max_draft_rows
        ]
        max_b = self.draft_buckets[-1] if self.draft_buckets else max(1, runner.max_seqs)
        max_rows = max_b * k
        dev = runner.device

        self.draft_tokens_cpu = torch.full(
            (max_rows,), self.noise_token_id, dtype=torch.int32, pin_memory=True
        )
        self.draft_tokens_gpu = torch.full(
            (max_rows,), self.noise_token_id, dtype=torch.int32, device=dev
        )
        self.draft_positions_cpu = torch.zeros(max_rows, dtype=torch.int32, pin_memory=True)
        self.draft_positions_gpu = torch.zeros(max_rows, dtype=torch.int32, device=dev)
        self.draft_last_ctx_pos_cpu = torch.zeros(max_b, dtype=torch.int32, pin_memory=True)
        self.draft_last_ctx_pos_gpu = torch.zeros(max_b, dtype=torch.int32, device=dev)
        self.draft_swa_bt_cpu = torch.zeros(
            (max_b, runner.bt_width), dtype=torch.int32, pin_memory=True
        )
        self.draft_swa_bt_gpu = torch.zeros(
            (max_b, runner.bt_width), dtype=torch.int32, device=dev
        )

        self.ctx_positions_cpu = torch.zeros(
            runner.max_step_tokens, dtype=torch.int32, pin_memory=True
        )
        self.ctx_positions_gpu = torch.zeros(runner.max_step_tokens, dtype=torch.int32, device=dev)
        self.ctx_swa_slots_cpu = torch.zeros(
            runner.max_step_tokens, dtype=torch.int64, pin_memory=True
        )
        self.ctx_swa_slots_gpu = torch.zeros(runner.max_step_tokens, dtype=torch.int64, device=dev)
        self.ctx_rows_cpu = torch.zeros(
            runner.max_step_tokens, dtype=torch.int64, pin_memory=True
        )
        self.ctx_rows_gpu = torch.zeros(runner.max_step_tokens, dtype=torch.int64, device=dev)

        self.markov_vec_buf = torch.zeros(
            (max_b, runner.dspark_markov_rank), dtype=torch.float32, device=dev
        )
        self.markov_vec_bf16_buf = torch.zeros(
            (max_b, runner.dspark_markov_rank), dtype=torch.bfloat16, device=dev
        )
        self.base_logits_bf16_buf = torch.zeros(
            (max_rows, self.vpr), dtype=torch.bfloat16, device=dev
        )
        self.step_logits_buf = torch.zeros((max_b, self.vpr), dtype=torch.float32, device=dev)
        self.step_logits_bf16_buf = torch.zeros(
            (max_b, self.vpr), dtype=torch.bfloat16, device=dev
        )
        self.draft_out_tokens_gpu = torch.zeros((k, max_b, 2), dtype=torch.int32, device=dev)
        self.draft_out_logprobs_gpu = torch.zeros((k, max_b, 2), dtype=torch.int32, device=dev)
        self.draft_out_tokens_cpu = torch.zeros((k, max_b), dtype=torch.int32, pin_memory=True)
        self._draft_out_tokens_np = self.draft_out_tokens_cpu.numpy()

        # Fused zero-host-stall verify+draft staging buffers (double-buffered D2H pinned outputs)
        self.spec_seq_meta_cpu = torch.zeros((max_b, 2), dtype=torch.int64, pin_memory=True)
        self.spec_seq_meta_gpu = torch.zeros((max_b, 2), dtype=torch.int64, device=dev)
        self.spec_acc_lens_cpu = torch.zeros((2, max_b), dtype=torch.int32, pin_memory=True)
        self.spec_acc_lens_gpu = torch.zeros((max_b,), dtype=torch.int32, device=dev)
        self.draft_out_tokens_pinned = torch.zeros(
            (2, k, max_b), dtype=torch.int32, pin_memory=True
        )

        self._w_offs_128 = torch.arange(128, dtype=torch.int32, device=dev)
        self._k_offs = torch.arange(k, dtype=torch.int32, device=dev)
        self.draft_topk_buf = torch.full((max_rows, 256), -1, dtype=torch.int32, device=dev)
        self.draft_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.post_verify_draft_graphs: dict[int, torch.cuda.CUDAGraph] = {}

    def has_fused_post_verify_graph(self, v_bucket: int) -> bool:
        return v_bucket in self.post_verify_draft_graphs

    def store_context_kv_graphed(self, v_rows: int, main_x: torch.Tensor) -> None:
        runner = self.runner
        q_in = sail_ops.act_quant_ue8m0(main_x[:v_rows], out=runner.act_quant_buf[:v_rows])
        pos_i32 = runner.positions_gpu[:v_rows]
        ctx_s = self.ctx_swa_slots_gpu[:v_rows]
        for stage in runner.mtp_layers:
            kv = runner.kv_buf[:v_rows]
            torch.matmul(q_in, stage.wkv_bf16.t(), out=kv)
            sail_ops.fused_mtp_ctx_kv_epilogue(
                kv,
                stage.kv_norm_weight,
                runner.swa_cos_sin_gpu,
                pos_i32,
                ctx_s,
                kv_arena=runner.kv_arena,
                layer_swa_base=runner.swa_arena_base[stage.arena_swa_layer_idx],
                rope_dim=64,
                eps=runner.norm_eps,
            )

    def build_fused_seq_results(
        self,
        *,
        parity: int,
        num_seqs: int,
        width: int,
        seq_slots_np: np.ndarray,
        pos_starts_np: np.ndarray,
        max_ctx: int,
    ) -> list[SeqResult]:
        k = self.num_draft_tokens
        out_tok_np = self.runner._out_tokens_np[parity]
        out_lp_np = self.runner._out_logprobs_np[parity]
        acc_np = self.spec_acc_lens_cpu[parity, :num_seqs].numpy()
        draft_tok_np = self.draft_out_tokens_pinned[parity, :, :num_seqs].numpy()
        outputs: list[SeqResult] = []
        for s in range(num_seqs):
            acc = max(1, min(width, int(acc_np[s])))
            v_base = s * width
            accepted = [int(out_tok_np[v_base + j, 0]) for j in range(acc)]
            logprobs = [int(out_lp_np[v_base + j, 0]) & 0xFFFF_FFFF for j in range(acc)]
            pos_next = int(pos_starts_np[s]) + acc
            max_k = max(0, min(k, max_ctx - pos_next))
            next_drafts = [int(draft_tok_np[j, s]) for j in range(max_k)]
            outputs.append(
                SeqResult(
                    req_slot=int(seq_slots_np[s]),
                    accepted_token=accepted[0],
                    accepted_logprob_bits=logprobs[0],
                    accepted_tokens=accepted,
                    accepted_logprobs_bits=logprobs,
                    next_draft_tokens=next_drafts,
                    runner_up_token=int(out_tok_np[v_base, 1]),
                    runner_up_logprob_bits=int(out_lp_np[v_base, 1]) & 0xFFFF_FFFF,
                )
            )
        return outputs

    def store_context_kv(
        self,
        main_x: torch.Tensor,
        *,
        ctx_rows_np: np.ndarray,
        ctx_slots_np: np.ndarray,
        positions_np: np.ndarray,
        page_table_np: np.ndarray,
    ) -> None:
        n_ctx = int(ctx_rows_np.shape[0])
        if n_ctx == 0:
            return
        runner = self.runner
        max_ctx = min(runner.max_model_len, page_table_np.shape[1] * 128)
        pos_sel = positions_np[ctx_rows_np].astype(np.int64)
        valid = (pos_sel >= 0) & (pos_sel < max_ctx) & ((pos_sel // 128) < page_table_np.shape[1])
        if not bool(np.all(valid)):
            ctx_rows_np = ctx_rows_np[valid]
            ctx_slots_np = ctx_slots_np[valid]
            pos_sel = pos_sel[valid]
            n_ctx = int(ctx_rows_np.shape[0])
            if n_ctx == 0:
                return

        mla_vb = (page_table_np[ctx_slots_np, pos_sel // 128] + 1).astype(np.int32)
        if runner._swa_pool is not None:
            phys_vb = runner._swa_pool.lookup(mla_vb).astype(np.int64)
        else:
            phys_vb = mla_vb.astype(np.int64)
        base_slots = np.where(phys_vb > 0, phys_vb * 128 + (pos_sel % 128), 0).astype(np.int64)

        np.copyto(self.ctx_positions_cpu[:n_ctx].numpy(), pos_sel.astype(np.int32))
        np.copyto(self.ctx_swa_slots_cpu[:n_ctx].numpy(), base_slots)
        self.ctx_positions_gpu[:n_ctx].copy_(self.ctx_positions_cpu[:n_ctx], non_blocking=True)
        self.ctx_swa_slots_gpu[:n_ctx].copy_(self.ctx_swa_slots_cpu[:n_ctx], non_blocking=True)

        if n_ctx == main_x.shape[0] and bool(np.array_equal(ctx_rows_np, np.arange(n_ctx))):
            mx = main_x
        else:
            np.copyto(self.ctx_rows_cpu[:n_ctx].numpy(), ctx_rows_np.astype(np.int64))
            self.ctx_rows_gpu[:n_ctx].copy_(self.ctx_rows_cpu[:n_ctx], non_blocking=True)
            mx = main_x.index_select(0, self.ctx_rows_gpu[:n_ctx])

        q_in = sail_ops.act_quant_ue8m0(mx, out=runner.act_quant_buf[:n_ctx])
        pos_i32 = self.ctx_positions_gpu[:n_ctx]
        base_s = self.ctx_swa_slots_gpu[:n_ctx]
        for stage in runner.mtp_layers:
            kv = runner.kv_buf[:n_ctx]
            torch.matmul(q_in, stage.wkv_bf16.t(), out=kv)
            sail_ops.fused_mtp_ctx_kv_epilogue(
                kv,
                stage.kv_norm_weight,
                runner.swa_cos_sin_gpu,
                pos_i32,
                base_s,
                kv_arena=runner.kv_arena,
                layer_swa_base=runner.swa_arena_base[stage.arena_swa_layer_idx],
                rope_dim=64,
                eps=runner.norm_eps,
            )

    def _run_draft_forward_and_markov(self, b: int) -> None:
        runner = self.runner
        k = self.num_draft_tokens
        rows = b * k

        toks_i64 = self.draft_tokens_gpu[:rows].to(torch.int64).clamp(
            min=0, max=runner.vocab_size - 1
        )
        emb = F.embedding(toks_i64, runner.embed_weight)
        h = runner.h_stream_buf[0][:rows]
        h.copy_(emb.unsqueeze(1).expand(rows, 4, runner.hidden_size))
        pre_mix = runner.pre_mix_buf[0][:rows]
        pre_mix.zero_()
        pre_mix[:, 0] = 1.0

        # Build `[b, 128]` base SWA context slots for `last_ctx_pos - 127 .. last_ctx_pos`
        last_p = self.draft_last_ctx_pos_gpu[:b]
        win_p = last_p[:, None] - 127 + self._w_offs_128[None, :]
        valid_win = win_p >= 0
        safe_wp = win_p.clamp(min=0)
        b_arange = runner.arange_seqs_i64[:b, None]
        phys_p = self.draft_swa_bt_gpu[b_arange, (safe_wp // 128).to(torch.int64)]
        valid_ctx = valid_win & (phys_p > 0)
        base_ctx_slots = phys_p * 128 + (safe_wp % 128)

        pos_i32 = self.draft_positions_gpu[:rows]
        cur_idx = 0
        for stage_idx, stage in enumerate(runner.mtp_layers):
            h_cur = runner.h_stream_buf[cur_idx][:rows]
            h_nxt = runner.h_stream_buf[1 - cur_idx][:rows]
            pm_cur = runner.pre_mix_buf[cur_idx][:rows]
            pm_nxt = runner.pre_mix_buf[1 - cur_idx][:rows]

            attn_pre = runner.tmp_pre_buf[:rows]
            attn_post = runner.tmp_post_buf[:rows]
            attn_comb = runner.tmp_comb_buf[:rows]
            sail_ops.mhc_mixes_sinkhorn(
                h_cur,
                stage.hc_attn_fn_f32,
                stage.hc_attn_fn_bf16,
                stage.hc_attn_scale_f32,
                stage.hc_attn_base_f32,
                pre_out=attn_pre,
                post_out=attn_post,
                comb_out=attn_comb,
                raw_proj_buf=runner.mhc_proj_buf[:rows],
                split_k_part_buf=runner.mhc_split_k_part_buf,
                split_k_counters_buf=runner.mhc_split_k_counters_buf,
                hc_fn_ozaki_bf16=stage.hc_attn_fn_ozaki_bf16,
                ozaki_proj_buf=runner.mhc_ozaki_proj_buf,
                split_k=runner.mhc_split_k,
                fused_max_rows=runner.mhc_fused_max_rows,
                backend=runner.mhc_backend,
                norm_eps=runner.norm_eps,
                hc_eps=runner.hc_eps,
                sinkhorn_iters=runner.hc_sinkhorn_iters,
            )
            x_norm = runner.normed_buf[:rows]
            fused_qkv = runner.qkv_fusion_mode == "fused_qkv_epilogue"
            scratch_base = runner.dspark_scratch_arena_base[stage_idx]
            scratch_slots = (
                scratch_base
                + runner.arange_seqs_i64[:b, None] * 8
                + self._k_offs[None, :].to(torch.int64)
            ).reshape(-1)

            if fused_qkv:
                _, q_in = sail_ops.mhc_pre_rmsnorm_quant(
                    h_cur,
                    pm_cur,
                    stage.attn_norm_weight,
                    normed_out=x_norm,
                    quant_out=runner.act_quant_buf[:rows],
                    write_normed=False,
                    norm_eps=runner.norm_eps,
                )
                qkv_a = runner.qkv_a_buf[:rows]
                torch.matmul(q_in, stage.wqkv_a_bf16.t(), out=qkv_a)
                qr_q = runner.qr_quant_buf[:rows]
                sail_ops.fused_qkv_a_epilogue(
                    qkv_a,
                    stage.q_norm_weight,
                    stage.kv_norm_weight,
                    runner.swa_cos_sin_gpu,
                    pos_i32,
                    scratch_slots,
                    qr_unquant_out=runner.qr_buf[:rows],
                    qr_quant_out=qr_q,
                    kv_arena=runner.kv_arena,
                    layer_swa_base=0,
                    rope_dim=64,
                    write_qr_unquant=False,
                    eps=runner.norm_eps,
                )
                q_flat = runner.q_buf[:rows].view(rows, -1)
                torch.matmul(qr_q, stage.wq_b_bf16.t(), out=q_flat)
                q = q_flat.view(rows, 8, 512)
                sail_ops.apply_rope_inplace(
                    q, runner.swa_cos_sin_gpu, pos_i32, rope_dim=64, inverse=False
                )
            else:
                sail_ops.mhc_pre_rmsnorm(
                    h_cur,
                    pm_cur,
                    stage.attn_norm_weight,
                    normed_out=x_norm,
                    norm_eps=runner.norm_eps,
                )
                q_in = sail_ops.act_quant_ue8m0(x_norm, out=runner.act_quant_buf[:rows])
                qr = runner.qr_buf[:rows]
                torch.matmul(q_in, stage.wq_a_bf16.t(), out=qr)
                sail_ops.rmsnorm_bf16(qr, stage.q_norm_weight, eps=runner.norm_eps, out=qr)
                sail_ops.inplace_act_quant_ue8m0(qr)
                q_flat = runner.q_buf[:rows].view(rows, -1)
                torch.matmul(qr, stage.wq_b_bf16.t(), out=q_flat)
                q = q_flat.view(rows, 8, 512)
                sail_ops.apply_rope_inplace(
                    q, runner.swa_cos_sin_gpu, pos_i32, rope_dim=64, inverse=False
                )

                dkv = runner.kv_buf[:rows]
                torch.matmul(q_in, stage.wkv_bf16.t(), out=dkv)
                sail_ops.rmsnorm_bf16(dkv, stage.kv_norm_weight, eps=runner.norm_eps, out=dkv)
                sail_ops.apply_rope_inplace(
                    dkv.unsqueeze(1), runner.swa_cos_sin_gpu, pos_i32, rope_dim=64, inverse=False
                )
                sail_ops.inplace_act_quant_ue8m0(dkv)
                runner.kv_arena.view(-1, 512).index_copy_(0, scratch_slots, dkv)

            topk_view = self.draft_topk_buf[:rows]
            topk_3d = topk_view.view(b, k, 256)
            ctx_slots = torch.where(
                valid_ctx,
                runner.swa_arena_base[stage.arena_swa_layer_idx] + base_ctx_slots,
                -1,
            )
            topk_3d[:, :, :128] = ctx_slots[:, None, :].expand(b, k, 128)
            draft_s2d = (
                scratch_base
                + runner.arange_seqs_i64[:b, None].to(torch.int32) * 8
                + self._k_offs[None, :]
            )
            topk_3d[:, :, 128 : 128 + k] = draft_s2d[:, None, :].expand(b, k, k)
            topk_3d[:, :, 128 + k :] = -1

            attn_o = runner.attn_out_buf[:rows]
            p_lim = min(rows, 64) * 64
            sail_ops.sparse_attn_tp8_forward(
                q,
                runner.kv_arena,
                stage.attn_sink_f32,
                topk_view,
                out=attn_o,
                partial_acc=runner.attn_partial_acc[:p_lim],
                partial_m=runner.attn_partial_m[:p_lim],
                partial_l=runner.attn_partial_l[:p_lim],
                q_pad64_buf=(
                    runner.attn_q_pad64_buf[:rows]
                    if runner.attn_q_pad64_buf is not None
                    else None
                ),
                sm_scale=runner.sm_scale,
                backend=runner.sparse_attn_backend,
            )
            if fused_qkv:
                sail_ops.fused_inv_rope_act_quant(
                    attn_o, runner.swa_cos_sin_gpu, pos_i32, rope_dim=64
                )
                o_flat = attn_o.view(rows, 4096)
            else:
                sail_ops.apply_rope_inplace(
                    attn_o, runner.swa_cos_sin_gpu, pos_i32, rope_dim=64, inverse=True
                )
                o_flat = attn_o.view(rows, 4096)
                sail_ops.inplace_act_quant_ue8m0(o_flat)
            o_lora = runner.o_lora_buf[:rows]
            torch.matmul(o_flat, stage.wo_a_bf16.t(), out=o_lora)
            sail_ops.inplace_act_quant_ue8m0(o_lora)
            attn_local = runner.sub_local_buf[:rows]
            torch.matmul(o_lora, stage.wo_b_bf16.t(), out=attn_local)
            if runner.ar_fuse_mhc_post:
                runner.icn_comm.all_reduce_mhc_post_bf16(
                    attn_local,
                    h_cur,
                    attn_post,
                    attn_comb,
                    out=h_nxt,
                    scratch_red=runner.sub_red_buf[:rows],
                )
            else:
                attn_red = runner.sub_red_buf[:rows]
                runner.icn_comm.all_reduce_bf16(attn_local, output=attn_red)
                sail_ops.mhc_post(attn_red, h_cur, attn_post, attn_comb, out=h_nxt)

            ffn_post = runner.tmp_post_buf[:rows]
            ffn_comb = runner.tmp_comb_buf[:rows]
            sail_ops.mhc_mixes_sinkhorn(
                h_nxt,
                stage.hc_ffn_fn_f32,
                stage.hc_ffn_fn_bf16,
                stage.hc_ffn_scale_f32,
                stage.hc_ffn_base_f32,
                pre_out=pm_nxt,
                post_out=ffn_post,
                comb_out=ffn_comb,
                raw_proj_buf=runner.mhc_proj_buf[:rows],
                split_k_part_buf=runner.mhc_split_k_part_buf,
                split_k_counters_buf=runner.mhc_split_k_counters_buf,
                hc_fn_ozaki_bf16=stage.hc_ffn_fn_ozaki_bf16,
                ozaki_proj_buf=runner.mhc_ozaki_proj_buf,
                split_k=runner.mhc_split_k,
                fused_max_rows=runner.mhc_fused_max_rows,
                backend=runner.mhc_backend,
                norm_eps=runner.norm_eps,
                hc_eps=runner.hc_eps,
                sinkhorn_iters=runner.hc_sinkhorn_iters,
            )
            if fused_qkv:
                sail_ops.mhc_pre_rmsnorm_quant(
                    h_nxt,
                    attn_pre,
                    stage.ffn_norm_weight,
                    normed_out=x_norm,
                    quant_out=runner.act_quant_buf[:rows],
                    write_normed=True,
                    norm_eps=runner.norm_eps,
                )
                moe_xq_pre = runner.act_quant_buf[:rows]
            else:
                sail_ops.mhc_pre_rmsnorm(
                    h_nxt,
                    attn_pre,
                    stage.ffn_norm_weight,
                    normed_out=x_norm,
                    norm_eps=runner.norm_eps,
                )
                moe_xq_pre = None
            moe_local = sail_ops.dsv41_moe_tp8_forward(
                x_norm,
                gate_weight=stage.gate_weight_f32,
                gate_bias=stage.gate_bias_f32,
                shared_w13_bf16=stage.shared_w13_bf16,
                shared_w2_bf16=stage.shared_w2_bf16,
                experts_w13_packed=stage.experts_w13_packed,
                experts_w13_scale=stage.experts_w13_scale,
                experts_w2_packed=stage.experts_w2_packed,
                experts_w2_scale=stage.experts_w2_scale,
                top_k=stage.top_k,
                route_scale=runner.routed_scaling_factor,
                swiglu_limit=runner.swiglu_limit,
                router_logits_buf=runner.router_logits_buf,
                topk_weights_buf=runner.topk_weights_buf,
                topk_ids_buf=runner.topk_ids_buf,
                shared_gu_buf=runner.shared_gu_buf,
                shared_out_buf=runner.shared_out_buf,
                moe_inter_buf=runner.moe_inter_buf,
                sorted_pair_ids_buf=runner.sorted_pair_ids_buf,
                expert_ids_per_tile_buf=runner.expert_ids_per_tile_buf,
                num_valid_tiles_buf=runner.num_valid_tiles_buf,
                pair_out_buf=runner.pair_out_buf,
                moe_out_buf=runner.sub_local_buf,
                act_quant_x_buf=runner.act_quant_buf,
                x_quant_precomputed=moe_xq_pre,
                deq_w_buf=runner.moe_deq_w_buf,
                tile_a_buf=runner.moe_tile_a_buf,
                tile_gu_buf=runner.moe_tile_gu_buf,
                tile_inter_buf=runner.moe_tile_inter_buf,
                gate_weight_ozaki_bf16=stage.gate_weight_ozaki_bf16,
                router_ozaki_buf=runner.router_ozaki_buf,
                router_mode=runner.moe_router_mode,
                gemv_max_rows=runner.moe_gemv_max_rows,
                gemv_threads=runner.moe_gemv_threads,
                block_m=runner.moe_block_m,
                num_warps=runner.moe_num_warps,
                prefill_backend=runner.moe_prefill_backend,
            )
            if runner.ar_fuse_mhc_post:
                runner.icn_comm.all_reduce_mhc_post_bf16(
                    moe_local,
                    h_nxt,
                    ffn_post,
                    ffn_comb,
                    out=h_cur,
                    scratch_red=runner.sub_red_buf[:rows],
                )
            else:
                moe_red = runner.sub_red_buf[:rows]
                runner.icn_comm.all_reduce_bf16(moe_local, output=moe_red)
                sail_ops.mhc_post(moe_red, h_nxt, ffn_post, ffn_comb, out=h_cur)

        # Collapse final DSpark stream + norm + base logits + 5-step Markov chain
        head_hidden = runner.normed_buf[:rows]
        sail_ops.mhc_pre_rmsnorm(
            runner.h_stream_buf[0][:rows],
            runner.pre_mix_buf[1][:rows],
            runner.dspark_final_norm_weight,
            normed_out=head_hidden,
            norm_eps=runner.norm_eps,
        )
        step_bf16 = self.step_logits_bf16_buf[:b]
        local_vals = runner.local_top2_vals_buf[:b]
        local_ids = runner.local_top2_ids_buf[:b]
        prev_tok = self.draft_tokens_gpu[0:rows:k].to(torch.int64).clamp(
            min=0, max=runner.vocab_size - 1
        )
        if runner.lm_head_dtype == "bf16":
            base_bf16 = self.base_logits_bf16_buf[:rows]
            torch.matmul(head_hidden, runner.head_weight_bf16.t(), out=base_bf16)
            base_bf16_3d = base_bf16.view(b, k, self.vpr)
            m_vec_bf16 = self.markov_vec_bf16_buf[:b]
            w2_bf16_t = runner.dspark_markov_head_bf16_t
            for s_idx in range(k):
                torch.index_select(runner.dspark_markov_embed_bf16, 0, prev_tok, out=m_vec_bf16)
                torch.addmm(base_bf16_3d[:, s_idx, :], m_vec_bf16, w2_bf16_t, out=step_bf16)
                runner.icn_comm.gather_top2_from_logits(
                    step_bf16,
                    local_top2_vals_buf=local_vals,
                    local_top2_ids_buf=local_ids,
                    out_tokens=self.draft_out_tokens_gpu[s_idx, :b],
                    out_logprob_bits=self.draft_out_logprobs_gpu[s_idx, :b],
                    vocab_per_rank=self.vpr,
                )
                prev_tok = self.draft_out_tokens_gpu[s_idx, :b, 0].to(torch.int64).clamp(
                    min=0, max=runner.vocab_size - 1
                )
        else:
            assert runner.head_weight_f32 is not None and runner.logits_f32_buf is not None
            base_logits = runner.logits_f32_buf[:rows]
            torch.matmul(head_hidden.float(), runner.head_weight_f32.t(), out=base_logits)
            base_3d = base_logits.view(b, k, self.vpr)
            step_f32 = self.step_logits_buf[:b]
            m_vec = self.markov_vec_buf[:b]
            w2_t = runner.dspark_markov_head_f32_t
            for s_idx in range(k):
                torch.index_select(runner.dspark_markov_embed_f32, 0, prev_tok, out=m_vec)
                torch.addmm(base_3d[:, s_idx, :], m_vec, w2_t, out=step_f32)
                step_bf16.copy_(step_f32.to(torch.bfloat16))
                runner.icn_comm.gather_top2_from_logits(
                    step_bf16,
                    local_top2_vals_buf=local_vals,
                    local_top2_ids_buf=local_ids,
                    out_tokens=self.draft_out_tokens_gpu[s_idx, :b],
                    out_logprob_bits=self.draft_out_logprobs_gpu[s_idx, :b],
                    vocab_per_rank=self.vpr,
                )
                prev_tok = self.draft_out_tokens_gpu[s_idx, :b, 0].to(torch.int64).clamp(
                    min=0, max=runner.vocab_size - 1
                )

    @torch.inference_mode()
    def capture_graphs(self, graph_pool: Any, capture_stream: torch.cuda.Stream) -> None:
        if self.runner.runtime_config.disable_draft_graphs:
            return
        runner = self.runner
        k = self.num_draft_tokens
        for b in self.draft_buckets:
            rows = b * k
            self.draft_tokens_gpu[:rows].fill_(self.noise_token_id)
            self.draft_tokens_gpu[0:rows:k].zero_()
            self.draft_positions_gpu[:rows].copy_(
                torch.arange(rows, dtype=torch.int32, device=runner.device) % k + 1
            )
            self.draft_last_ctx_pos_gpu[:b].zero_()
            self.draft_swa_bt_gpu[:b].zero_()

            with torch.cuda.stream(capture_stream):
                for _ in range(2):
                    self._run_draft_forward_and_markov(b)
            capture_stream.synchronize()
            dist.barrier(group=runner.exchange_group)

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=graph_pool, stream=capture_stream):
                self._run_draft_forward_and_markov(b)
            capture_stream.synchronize()
            dist.barrier(group=runner.exchange_group)
            self.draft_graphs[b] = g

        if runner.runtime_config.enable_fused_spec_graph:
            width = k + 1
            for v_bucket, raw_mx in runner.verify_graph_main_x.items():
                if raw_mx is None or v_bucket not in self.draft_buckets:
                    continue
                v_rows = v_bucket * width
                if (
                    v_rows > self.ctx_swa_slots_gpu.shape[0]
                    or v_bucket > self.spec_seq_meta_gpu.shape[0]
                ):
                    continue
                runner.token_ids_gpu[:v_rows].zero_()
                runner.positions_gpu[:v_rows].copy_(
                    torch.arange(v_rows, dtype=torch.int32, device=runner.device) % width
                )
                runner.swa_write_slots_gpu[:v_rows].zero_()
                runner.out_tokens_gpu[:v_rows].zero_()
                runner.swa_bt_gpu[:v_bucket].zero_()
                self.spec_seq_meta_gpu[:v_bucket].zero_()

                def _run_post_verify(vb: int = v_bucket, mx: torch.Tensor = raw_mx) -> None:
                    vr = vb * width
                    dr = vb * k
                    self.draft_swa_bt_gpu[:vb].copy_(runner.swa_bt_gpu[:vb])
                    sail_ops.dspark_verify_prep(
                        runner.out_tokens_gpu[:vr],
                        runner.token_ids_gpu[:vr],
                        runner.positions_gpu[:vr],
                        runner.swa_write_slots_gpu[:vr],
                        self.spec_seq_meta_gpu[:vb],
                        out_acc_lens=self.spec_acc_lens_gpu[:vb],
                        ctx_swa_slots=self.ctx_swa_slots_gpu[:vr],
                        draft_tokens=self.draft_tokens_gpu[:dr],
                        draft_positions=self.draft_positions_gpu[:dr],
                        draft_last_ctx_pos=self.draft_last_ctx_pos_gpu[:vb],
                        b=vb,
                        width=width,
                        k=k,
                        noise_token_id=self.noise_token_id,
                    )
                    self.store_context_kv_graphed(vr, mx)
                    self._run_draft_forward_and_markov(vb)

                with torch.cuda.stream(capture_stream):
                    for _ in range(2):
                        _run_post_verify()
                capture_stream.synchronize()
                dist.barrier(group=runner.exchange_group)

                fg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(fg, pool=graph_pool, stream=capture_stream):
                    _run_post_verify()
                capture_stream.synchronize()
                dist.barrier(group=runner.exchange_group)
                self.post_verify_draft_graphs[v_bucket] = fg

    def close(self) -> None:
        self.draft_graphs.clear()
        self.post_verify_draft_graphs.clear()

    def _draft_batch(
        self,
        sequences: list[VerifiedSequence],
        *,
        positions_np: np.ndarray,
        page_table_np: np.ndarray,
    ) -> dict[int, list[int]]:
        n = len(sequences)
        if n == 0:
            return {}
        runner = self.runner
        k = self.num_draft_tokens
        max_ctx = min(runner.max_model_len, page_table_np.shape[1] * 128)
        sequences = [
            seq
            for seq in sequences
            if int(positions_np[seq.rows[len(seq.accepted_tokens) - 1]]) + 1 < max_ctx
        ]
        n = len(sequences)
        if n == 0:
            return {}

        req_slots = np.array([seq.req_slot for seq in sequences], dtype=np.intp)
        anchors = np.array([seq.accepted_tokens[-1] for seq in sequences], dtype=np.int32)
        last_ctx_pos = np.array(
            [int(positions_np[seq.rows[len(seq.accepted_tokens) - 1]]) for seq in sequences],
            dtype=np.int64,
        )
        pos_next = last_ctx_pos + 1

        bucket = (
            select_decode_bucket(n, self.draft_buckets[-1])
            if self.draft_buckets and n <= self.draft_buckets[-1]
            else 0
        )
        use_graph = bucket in self.draft_graphs
        eff_b = bucket if use_graph else n
        rows = eff_b * k
        actual_rows = n * k

        active_mla_pt = (page_table_np[req_slots, :] + 1).astype(np.int32)
        if runner._swa_pool is not None:
            swa_pt = runner._swa_pool.map_active_windows(
                active_mla_pt, last_ctx_pos, last_ctx_pos
            )
        else:
            swa_pt = active_mla_pt

        swa_bt_np = self.draft_swa_bt_cpu[:eff_b].numpy()
        swa_bt_np[:n] = swa_pt
        if eff_b > n:
            swa_bt_np[n:eff_b] = 0

        lcp_np = self.draft_last_ctx_pos_cpu[:eff_b].numpy()
        lcp_np[:n] = last_ctx_pos.astype(np.int32)
        if eff_b > n:
            lcp_np[n:eff_b] = -1

        tok_np = self.draft_tokens_cpu[:rows].numpy()
        tok_np[:rows] = self.noise_token_id
        tok_np[0:actual_rows:k] = anchors
        if eff_b > n:
            tok_np[actual_rows:rows:k] = 0

        q_pos_2d = np.minimum(
            pos_next[:, None] + np.arange(k, dtype=np.int64)[None, :], max_ctx - 1
        ).astype(np.int32)
        pos_cpu_np = self.draft_positions_cpu[:rows].numpy()
        pos_cpu_np[:actual_rows] = q_pos_2d.reshape(-1)
        if eff_b > n:
            pos_cpu_np[actual_rows:rows] = 1

        self.draft_swa_bt_gpu[:eff_b].copy_(self.draft_swa_bt_cpu[:eff_b], non_blocking=True)
        self.draft_last_ctx_pos_gpu[:eff_b].copy_(
            self.draft_last_ctx_pos_cpu[:eff_b], non_blocking=True
        )
        self.draft_tokens_gpu[:rows].copy_(self.draft_tokens_cpu[:rows], non_blocking=True)
        self.draft_positions_gpu[:rows].copy_(self.draft_positions_cpu[:rows], non_blocking=True)

        if use_graph:
            self.draft_graphs[eff_b].replay()
        else:
            self._run_draft_forward_and_markov(eff_b)

        if not runner.is_result_rank:
            return {}
        self.draft_out_tokens_cpu[:, :n].copy_(
            self.draft_out_tokens_gpu[:, :n, 0], non_blocking=True
        )
        done_ev = runner.draft_copy_done_event
        done_ev.record()
        done_ev.synchronize()
        mat = self._draft_out_tokens_np[:, :n]
        out_map: dict[int, list[int]] = {}
        for i in range(n):
            lim = min(k, max_ctx - int(pos_next[i]))
            out_map[sequences[i].req_slot] = [int(mat[s, i]) for s in range(lim)]
        return out_map

    def draft(
        self,
        verified: list[VerifiedSequence],
        *,
        main_x_out: torch.Tensor | None,
        positions_np: np.ndarray,
        req_slot_ids_np: np.ndarray,
        query_start_loc_np: np.ndarray,
        page_table_np: np.ndarray,
    ) -> dict[int, list[int]]:
        if main_x_out is None:
            raise RuntimeError("DSpark target forward returned no main_x context tensor")

        by_seq = {seq.batch_index: seq for seq in verified}
        ctx_row_parts: list[np.ndarray] = []
        ctx_slot_parts: list[np.ndarray] = []
        for seq_idx in range(len(query_start_loc_np) - 1):
            begin = int(query_start_loc_np[seq_idx])
            end = int(query_start_loc_np[seq_idx + 1])
            if end <= begin:
                continue
            seq = by_seq.get(seq_idx)
            if seq is None or len(seq.rows) == 1:
                rows_arr = np.arange(begin, end, dtype=np.intp)
                req_slot = int(req_slot_ids_np[begin]) if seq is None else seq.req_slot
            else:
                acc_cnt = len(seq.accepted_tokens)
                rows_arr = np.asarray(seq.rows[:acc_cnt], dtype=np.intp)
                req_slot = seq.req_slot
            if rows_arr.size > 0:
                ctx_row_parts.append(rows_arr)
                ctx_slot_parts.append(np.full(rows_arr.size, req_slot, dtype=np.intp))

        if ctx_row_parts:
            self.store_context_kv(
                main_x_out,
                ctx_rows_np=np.concatenate(ctx_row_parts),
                ctx_slots_np=np.concatenate(ctx_slot_parts),
                positions_np=positions_np,
                page_table_np=page_table_np,
            )

        return self._draft_batch(
            verified,
            positions_np=positions_np,
            page_table_np=page_table_np,
        )
