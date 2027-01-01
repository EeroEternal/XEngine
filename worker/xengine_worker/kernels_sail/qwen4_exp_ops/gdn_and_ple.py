# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""SAIL / PPU-ZW810E Triton & PyTorch kernels for Qwen3.8-Flash-Next (`qwen4_exp`).

Covers:
- Zero-centered RMSNorm & grouped zero-centered RMSNorm (`1.0 + weight`)
- Gated Residual (Hyper-Connections) pre-mix and post-injection
- Gated DeltaNet (`linear_attention`, 2 K-heads / 6 V-heads per TP=8 rank,
  head_dim=128, conv_k=4, sigmoid output gate)
- Per-Layer Embedding (PLE) dilated depthwise conv1d (`k=4, dilation=3, state_len=9`)
- Qwen Sparse Attention (QSA): partial RoPE (rotary_dim=64), paged GQA (3 Q / 1 KV
  per TP=8 rank, head_dim=256), sigmoid output gate, and block-4 top-512 QSA indexer
- BF16 512-expert Top-10 MoE + sigmoid-gated shared expert (`inter_local=80` at TP=8)
"""

from __future__ import annotations


import torch
import triton
import triton.language as tl

from xengine_worker.kernels_sail.qwen4_exp_ops.gdn_chunk_prefill import (
    Qwen4MixedSplit,
    _qwen4_causal_conv1d_save_checkpoints_kernel,
    _qwen4_gdn_chunk_recurrence_kernel,
    _qwen4_gdn_chunk_stage1_recurrence_kernel,
    _qwen4_gdn_chunk_stage2_output_kernel,
    _qwen4_gdn_save_any_checkpoints_kernel,
    _run_qwen4_gdn_chunk_wy_prep,
)
from xengine_worker.kernels_sail.qwen4_exp_ops.gdn_conv_and_decode import (
    _qwen4_causal_conv1d_prefill_tiled_kernel,
    _qwen4_causal_conv1d_prefill_varlen_kernel,
    _qwen4_causal_conv1d_state_update_kernel,
    _qwen4_gated_delta_prefill_varlen_kernel,
    _qwen4_rmsnorm_gated_sigmoid_kernel,
)

def qwen4_linear_attn_prefill_varlen(
    qkvzba: torch.Tensor,
    conv_state: torch.Tensor,
    conv_w: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    ssm_state: torch.Tensor,
    gated_norm_w: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    req_slot_ids: torch.Tensor,
    *,
    num_seqs: int,
    qkv_conv_buf: torch.Tensor,
    attn_raw_buf: torch.Tensor,
    attn_normed_buf: torch.Tensor,
    eps: float = 1e-6,
    max_seq_len: int = 0,
    gdn_wy_ws: dict[str, torch.Tensor] | None = None,
    n_k_heads: int = 2,
    n_v_heads: int = 6,
    save_conv_state: torch.Tensor | None = None,
    save_ssm_state: torch.Tensor | None = None,
    save_slot_ids: torch.Tensor | None = None,
    save_chunk_aligned: bool = False,
    aux_save_conv_state: torch.Tensor | None = None,
    aux_save_ssm_state: torch.Tensor | None = None,
    aux_save_slot_ids: torch.Tensor | None = None,
    aux_save_chunk_aligned: bool = False,
    mixed_split: Qwen4MixedSplit | None = None,
    save_short_only: bool = False,
    gate_silu: bool = False,
) -> torch.Tensor:
    rows = qkvzba.shape[0]
    eff_max_len = max_seq_len if max_seq_len > 0 else rows
    v_dim = n_v_heads * 128
    conv_dim = (n_k_heads * 2 + n_v_heads) * 128
    conv_blks = conv_dim // 128
    has_save = save_slot_ids is not None and save_conv_state is not None and save_ssm_state is not None
    has_aux_save = (
        aux_save_slot_ids is not None
        and aux_save_conv_state is not None
        and aux_save_ssm_state is not None
    )
    h_chunks = gdn_wy_ws.get("h_chunks") if gdn_wy_ws is not None else None
    if mixed_split is not None and gdn_wy_ws is not None:
        n_short = mixed_split.short_count
        long_max_q = mixed_split.long_max_q
        n_long = num_seqs - n_short
        long_has_save = has_aux_save or (has_save and not save_short_only)
        long_save_conv = aux_save_conv_state if has_aux_save else (save_conv_state if long_has_save else None)
        long_save_ssm = aux_save_ssm_state if has_aux_save else (save_ssm_state if long_has_save else None)
        long_save_slots = aux_save_slot_ids if has_aux_save else (save_slot_ids if long_has_save else None)
        long_save_aligned = aux_save_chunk_aligned if has_aux_save else save_chunk_aligned
        if (
            n_short > 0
            and n_long > 0
            and long_max_q >= 64
            and (not long_has_save or long_save_aligned or h_chunks is not None)
        ):
            # Region 0: short verify/decode prefix (len <= 8) via register-resident varlen kernels
            _qwen4_causal_conv1d_prefill_varlen_kernel[(n_short, conv_blks)](
                qkvzba,
                conv_state,
                conv_w,
                query_start_loc,
                positions,
                req_slot_ids,
                qkv_conv_buf,
                save_conv_state if has_save else conv_state,
                save_slot_ids if has_save else req_slot_ids,
                aux_save_conv_state if has_aux_save else conv_state,
                aux_save_slot_ids if has_aux_save else req_slot_ids,
                qkvzba.stride(0),
                conv_state.stride(0),
                CONV_DIM=conv_dim,
                BLOCK_C=128,
                HAS_SAVE_STATES=has_save,
                HAS_AUX_SAVE_STATES=has_aux_save,
                num_warps=4,
            )
            _qwen4_gated_delta_prefill_varlen_kernel[(n_short, n_v_heads * 4)](
                qkv_conv_buf,
                qkvzba,
                a_log,
                dt_bias,
                ssm_state,
                query_start_loc,
                positions,
                req_slot_ids,
                attn_raw_buf,
                save_ssm_state if has_save else ssm_state,
                save_slot_ids if has_save else req_slot_ids,
                aux_save_ssm_state if has_aux_save else ssm_state,
                aux_save_slot_ids if has_aux_save else req_slot_ids,
                qkvzba.stride(0),
                ssm_state.stride(0),
                ssm_state.stride(1),
                BLOCK_V=32,
                N_K_HEADS=n_k_heads,
                N_V_HEADS=n_v_heads,
                HAS_SAVE_STATES=has_save,
                HAS_AUX_SAVE_STATES=has_aux_save,
                num_warps=4,
            )
            # Region 1: long prefill tail via chunk-64 tiled conv1d + WY + Stage 1/2
            qsl_long = mixed_split.long_query_start_loc
            max_chunks_long = triton.cdiv(long_max_q, 64)
            conv_tiled_bc = 256 if (conv_dim % 256 == 0) else 128
            _qwen4_causal_conv1d_prefill_tiled_kernel[
                (n_long, max_chunks_long, conv_dim // conv_tiled_bc)
            ](
                qkvzba,
                conv_state,
                conv_w,
                qsl_long,
                positions,
                req_slot_ids,
                qkv_conv_buf,
                qkvzba.stride(0),
                conv_state.stride(0),
                CONV_DIM=conv_dim,
                BLOCK_T=64,
                BLOCK_C=conv_tiled_bc,
                num_warps=4,
            )
            if long_has_save:
                assert long_save_conv is not None and long_save_slots is not None
                _qwen4_causal_conv1d_save_checkpoints_kernel[(n_long, max_chunks_long, conv_blks)](
                    qkvzba,
                    conv_state,
                    long_save_conv,
                    long_save_slots,
                    qsl_long,
                    positions,
                    req_slot_ids,
                    qkvzba.stride(0),
                    conv_state.stride(0),
                    CONV_DIM=conv_dim,
                    BLOCK_T=64,
                    BLOCK_C=128,
                    num_warps=4,
                )
            _qwen4_causal_conv1d_state_update_kernel[(n_long, conv_blks)](
                qkvzba,
                conv_state,
                qsl_long,
                positions,
                req_slot_ids,
                qkvzba.stride(0),
                conv_state.stride(0),
                CONV_DIM=conv_dim,
                BLOCK_C=128,
                num_warps=4,
            )
            _run_qwen4_gdn_chunk_wy_prep(
                qkv_conv_buf,
                qkvzba,
                a_log,
                dt_bias,
                qsl_long,
                gdn_wy_ws,
                num_seqs=n_long,
                max_chunks=max_chunks_long,
                total_rows=rows,
                n_k_heads=n_k_heads,
                n_v_heads=n_v_heads,
            )
            use_split_long = h_chunks is not None and (
                max_chunks_long >= 2 or (long_has_save and not long_save_aligned)
            )
            if use_split_long:
                assert h_chunks is not None
                long_in_s1 = long_has_save and long_save_aligned
                stage1_heads = n_long * n_v_heads
                if stage1_heads <= 4:
                    stage1_bv, stage1_warps = 16, 4
                elif stage1_heads <= 8:
                    stage1_bv, stage1_warps = 32, 4
                else:
                    stage1_bv, stage1_warps = 64, 8
                _qwen4_gdn_chunk_stage1_recurrence_kernel[
                    (n_long, n_v_heads * (128 // stage1_bv))
                ](
                    gdn_wy_ws["k_norm"],
                    gdn_wy_ws["g_cum"],
                    gdn_wy_ws["w"],
                    gdn_wy_ws["u"],
                    ssm_state,
                    qsl_long,
                    positions,
                    req_slot_ids,
                    h_chunks,
                    long_save_ssm if long_in_s1 else ssm_state,
                    long_save_slots if long_in_s1 else req_slot_ids,
                    ssm_state.stride(0),
                    ssm_state.stride(1),
                    CHUNK=64,
                    BLOCK_V=stage1_bv,
                    N_V_HEADS=n_v_heads,
                    HAS_SAVE_STATES=long_in_s1,
                    num_warps=stage1_warps,
                )
                if long_has_save and not long_in_s1:
                    assert long_save_ssm is not None and long_save_slots is not None
                    _qwen4_gdn_save_any_checkpoints_kernel[(n_long, max_chunks_long, n_v_heads)](
                        gdn_wy_ws["k_norm"],
                        gdn_wy_ws["g_cum"],
                        h_chunks,
                        gdn_wy_ws["u"],
                        long_save_ssm,
                        long_save_slots,
                        qsl_long,
                        long_save_ssm.stride(0),
                        long_save_ssm.stride(1),
                        CHUNK=64,
                        N_V_HEADS=n_v_heads,
                        num_warps=4,
                    )
                _qwen4_gdn_chunk_stage2_output_kernel[(n_long, max_chunks_long, n_v_heads)](
                    gdn_wy_ws["q_norm"],
                    gdn_wy_ws["k_norm"],
                    gdn_wy_ws["g_cum"],
                    h_chunks,
                    gdn_wy_ws["u"],
                    qsl_long,
                    attn_raw_buf,
                    CHUNK=64,
                    N_V_HEADS=n_v_heads,
                    num_warps=8,
                )
            else:
                _qwen4_gdn_chunk_recurrence_kernel[(n_long, n_v_heads * 4)](
                    gdn_wy_ws["q_norm"],
                    gdn_wy_ws["k_norm"],
                    gdn_wy_ws["g_cum"],
                    gdn_wy_ws["w"],
                    gdn_wy_ws["u"],
                    ssm_state,
                    qsl_long,
                    positions,
                    req_slot_ids,
                    attn_raw_buf,
                    long_save_ssm if long_has_save else ssm_state,
                    long_save_slots if long_has_save else req_slot_ids,
                    ssm_state.stride(0),
                    ssm_state.stride(1),
                    CHUNK=64,
                    BLOCK_V=32,
                    N_V_HEADS=n_v_heads,
                    HAS_SAVE_STATES=long_has_save,
                    num_warps=4,
                )
            _qwen4_rmsnorm_gated_sigmoid_kernel[(rows, n_v_heads)](
                attn_raw_buf,
                qkvzba,
                gated_norm_w,
                attn_normed_buf,
                qkvzba.stride(0),
                eps,
                rows,
                CONV_DIM=conv_dim,
                V_DIM=v_dim,
                num_warps=2,
            )
            return attn_normed_buf[:rows]
    use_fast_chunked = (
        eff_max_len >= 64
        and (not has_save or save_chunk_aligned or h_chunks is not None)
        and (not has_aux_save or aux_save_chunk_aligned or h_chunks is not None)
    )
    if use_fast_chunked:
        max_chunks = triton.cdiv(eff_max_len, 64)
        conv_tiled_bc = 256 if (conv_dim % 256 == 0) else 128
        _qwen4_causal_conv1d_prefill_tiled_kernel[
            (num_seqs, max_chunks, conv_dim // conv_tiled_bc)
        ](
            qkvzba,
            conv_state,
            conv_w,
            query_start_loc,
            positions,
            req_slot_ids,
            qkv_conv_buf,
            qkvzba.stride(0),
            conv_state.stride(0),
            CONV_DIM=conv_dim,
            BLOCK_T=64,
            BLOCK_C=conv_tiled_bc,
            num_warps=4,
        )
        if has_save:
            _qwen4_causal_conv1d_save_checkpoints_kernel[(num_seqs, max_chunks, conv_blks)](
                qkvzba,
                conv_state,
                save_conv_state,
                save_slot_ids,
                query_start_loc,
                positions,
                req_slot_ids,
                qkvzba.stride(0),
                conv_state.stride(0),
                CONV_DIM=conv_dim,
                BLOCK_T=64,
                BLOCK_C=128,
                num_warps=4,
            )
        if has_aux_save:
            _qwen4_causal_conv1d_save_checkpoints_kernel[(num_seqs, max_chunks, conv_blks)](
                qkvzba,
                conv_state,
                aux_save_conv_state,
                aux_save_slot_ids,
                query_start_loc,
                positions,
                req_slot_ids,
                qkvzba.stride(0),
                conv_state.stride(0),
                CONV_DIM=conv_dim,
                BLOCK_T=64,
                BLOCK_C=128,
                num_warps=4,
            )
        _qwen4_causal_conv1d_state_update_kernel[(num_seqs, conv_blks)](
            qkvzba,
            conv_state,
            query_start_loc,
            positions,
            req_slot_ids,
            qkvzba.stride(0),
            conv_state.stride(0),
            CONV_DIM=conv_dim,
            BLOCK_C=128,
            num_warps=4,
        )
    else:
        _qwen4_causal_conv1d_prefill_varlen_kernel[(num_seqs, conv_blks)](
            qkvzba,
            conv_state,
            conv_w,
            query_start_loc,
            positions,
            req_slot_ids,
            qkv_conv_buf,
            save_conv_state if has_save else conv_state,
            save_slot_ids if has_save else req_slot_ids,
            aux_save_conv_state if has_aux_save else conv_state,
            aux_save_slot_ids if has_aux_save else req_slot_ids,
            qkvzba.stride(0),
            conv_state.stride(0),
            CONV_DIM=conv_dim,
            BLOCK_C=128,
            HAS_SAVE_STATES=has_save,
            HAS_AUX_SAVE_STATES=has_aux_save,
            num_warps=4,
        )
    if gdn_wy_ws is not None and use_fast_chunked:
        max_chunks = triton.cdiv(eff_max_len, 64)
        _run_qwen4_gdn_chunk_wy_prep(
            qkv_conv_buf,
            qkvzba,
            a_log,
            dt_bias,
            query_start_loc,
            gdn_wy_ws,
            num_seqs=num_seqs,
            max_chunks=max_chunks,
            total_rows=rows,
            n_k_heads=n_k_heads,
            n_v_heads=n_v_heads,
        )
        use_split_stage = h_chunks is not None and (
            max_chunks >= 2
            or (has_save and not save_chunk_aligned)
            or (has_aux_save and not aux_save_chunk_aligned)
            or (has_save and has_aux_save)
        )
        if use_split_stage:
            assert h_chunks is not None
            save_in_stage1 = has_save and save_chunk_aligned
            aux_in_stage1 = (not save_in_stage1) and has_aux_save and aux_save_chunk_aligned
            stage1_has_save = save_in_stage1 or aux_in_stage1
            stage1_save_ssm = (
                save_ssm_state
                if save_in_stage1
                else (aux_save_ssm_state if aux_in_stage1 else ssm_state)
            )
            stage1_save_slots = (
                save_slot_ids
                if save_in_stage1
                else (aux_save_slot_ids if aux_in_stage1 else req_slot_ids)
            )
            stage1_heads = num_seqs * n_v_heads
            if stage1_heads <= 4:
                stage1_bv, stage1_warps = 16, 4
            elif stage1_heads <= 8:
                stage1_bv, stage1_warps = 32, 4
            else:
                stage1_bv, stage1_warps = 64, 8
            _qwen4_gdn_chunk_stage1_recurrence_kernel[(num_seqs, n_v_heads * (128 // stage1_bv))](
                gdn_wy_ws["k_norm"],
                gdn_wy_ws["g_cum"],
                gdn_wy_ws["w"],
                gdn_wy_ws["u"],
                ssm_state,
                query_start_loc,
                positions,
                req_slot_ids,
                h_chunks,
                stage1_save_ssm,
                stage1_save_slots,
                ssm_state.stride(0),
                ssm_state.stride(1),
                CHUNK=64,
                BLOCK_V=stage1_bv,
                N_V_HEADS=n_v_heads,
                HAS_SAVE_STATES=stage1_has_save,
                num_warps=stage1_warps,
            )
            if has_save and not save_in_stage1:
                assert save_ssm_state is not None and save_slot_ids is not None
                _qwen4_gdn_save_any_checkpoints_kernel[(num_seqs, max_chunks, n_v_heads)](
                    gdn_wy_ws["k_norm"],
                    gdn_wy_ws["g_cum"],
                    h_chunks,
                    gdn_wy_ws["u"],
                    save_ssm_state,
                    save_slot_ids,
                    query_start_loc,
                    save_ssm_state.stride(0),
                    save_ssm_state.stride(1),
                    CHUNK=64,
                    N_V_HEADS=n_v_heads,
                    num_warps=4,
                )
            if has_aux_save and not aux_in_stage1:
                assert aux_save_ssm_state is not None and aux_save_slot_ids is not None
                _qwen4_gdn_save_any_checkpoints_kernel[(num_seqs, max_chunks, n_v_heads)](
                    gdn_wy_ws["k_norm"],
                    gdn_wy_ws["g_cum"],
                    h_chunks,
                    gdn_wy_ws["u"],
                    aux_save_ssm_state,
                    aux_save_slot_ids,
                    query_start_loc,
                    aux_save_ssm_state.stride(0),
                    aux_save_ssm_state.stride(1),
                    CHUNK=64,
                    N_V_HEADS=n_v_heads,
                    num_warps=4,
                )
            _qwen4_gdn_chunk_stage2_output_kernel[(num_seqs, max_chunks, n_v_heads)](
                gdn_wy_ws["q_norm"],
                gdn_wy_ws["k_norm"],
                gdn_wy_ws["g_cum"],
                h_chunks,
                gdn_wy_ws["u"],
                query_start_loc,
                attn_raw_buf,
                CHUNK=64,
                N_V_HEADS=n_v_heads,
                num_warps=8,
            )
        else:
            single_has_save = has_save or has_aux_save
            single_save_ssm = (
                save_ssm_state if has_save else (aux_save_ssm_state if has_aux_save else ssm_state)
            )
            single_save_slots = (
                save_slot_ids if has_save else (aux_save_slot_ids if has_aux_save else req_slot_ids)
            )
            _qwen4_gdn_chunk_recurrence_kernel[(num_seqs, n_v_heads * 4)](
                gdn_wy_ws["q_norm"],
                gdn_wy_ws["k_norm"],
                gdn_wy_ws["g_cum"],
                gdn_wy_ws["w"],
                gdn_wy_ws["u"],
                ssm_state,
                query_start_loc,
                positions,
                req_slot_ids,
                attn_raw_buf,
                single_save_ssm,
                single_save_slots,
                ssm_state.stride(0),
                ssm_state.stride(1),
                CHUNK=64,
                BLOCK_V=32,
                N_V_HEADS=n_v_heads,
                HAS_SAVE_STATES=single_has_save,
                num_warps=4,
            )
    else:
        _qwen4_gated_delta_prefill_varlen_kernel[(num_seqs, n_v_heads * 4)](
            qkv_conv_buf,
            qkvzba,
            a_log,
            dt_bias,
            ssm_state,
            query_start_loc,
            positions,
            req_slot_ids,
            attn_raw_buf,
            save_ssm_state if has_save else ssm_state,
            save_slot_ids if has_save else req_slot_ids,
            aux_save_ssm_state if has_aux_save else ssm_state,
            aux_save_slot_ids if has_aux_save else req_slot_ids,
            qkvzba.stride(0),
            ssm_state.stride(0),
            ssm_state.stride(1),
            BLOCK_V=32,
            N_K_HEADS=n_k_heads,
            N_V_HEADS=n_v_heads,
            HAS_SAVE_STATES=has_save,
            HAS_AUX_SAVE_STATES=has_aux_save,
            num_warps=4,
        )
    _qwen4_rmsnorm_gated_sigmoid_kernel[(rows, n_v_heads)](
        attn_raw_buf,
        qkvzba,
        gated_norm_w,
        attn_normed_buf,
        qkvzba.stride(0),
        eps,
        rows,
        CONV_DIM=conv_dim,
        V_DIM=v_dim,
        USE_SILU=gate_silu,
        num_warps=2,
    )
    return attn_normed_buf[:rows]


# ---------------------------------------------------------------------------
# 4. PLE Dilated Depthwise Conv1d (`kernel=4, dilation=3, state_len=9, C=10240`)
# ---------------------------------------------------------------------------


@triton.jit
def _qwen4_ple_dilated_conv_decode_kernel(
    x_norm_ptr,
    res_ptr,
    conv_state_ptr,
    conv_w_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    out_ptr,
    stride_state_slot,
    num_active_rows,
    CHANNELS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    c_blk = tl.program_id(1).to(tl.int64)
    c = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < CHANNELS
    if row >= num_active_rows:
        return

    slot = tl.load(req_slot_ids_ptr + row).to(tl.int64)
    pos = tl.load(positions_ptr + row).to(tl.int32)
    x = tl.load(x_norm_ptr + row * CHANNELS + c, mask=mask, other=0.0).to(tl.float32)
    res = tl.load(res_ptr + row * CHANNELS + c, mask=mask, other=0.0).to(tl.float32)

    st = conv_state_ptr + slot * stride_state_slot + c * 9
    if pos == 0:
        s0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s3 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s4 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s5 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s6 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s7 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s8 = tl.zeros([BLOCK_C], dtype=tl.float32)
    else:
        s0 = tl.load(st + 0, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(st + 1, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(st + 2, mask=mask, other=0.0).to(tl.float32)
        s3 = tl.load(st + 3, mask=mask, other=0.0).to(tl.float32)
        s4 = tl.load(st + 4, mask=mask, other=0.0).to(tl.float32)
        s5 = tl.load(st + 5, mask=mask, other=0.0).to(tl.float32)
        s6 = tl.load(st + 6, mask=mask, other=0.0).to(tl.float32)
        s7 = tl.load(st + 7, mask=mask, other=0.0).to(tl.float32)
        s8 = tl.load(st + 8, mask=mask, other=0.0).to(tl.float32)

    w0 = tl.load(conv_w_ptr + c * 4 + 0, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(conv_w_ptr + c * 4 + 1, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(conv_w_ptr + c * 4 + 2, mask=mask, other=0.0).to(tl.float32)
    w3 = tl.load(conv_w_ptr + c * 4 + 3, mask=mask, other=0.0).to(tl.float32)

    # Taps at t-9 (s0), t-6 (s3), t-3 (s6), t (x)
    acc = w0 * s0 + w1 * s3 + w2 * s6 + w3 * x
    y = res + acc * tl.sigmoid(acc)
    tl.store(out_ptr + row * CHANNELS + c, y.to(tl.bfloat16), mask=mask)

    tl.store(st + 0, s1.to(tl.bfloat16), mask=mask)
    tl.store(st + 1, s2.to(tl.bfloat16), mask=mask)
    tl.store(st + 2, s3.to(tl.bfloat16), mask=mask)
    tl.store(st + 3, s4.to(tl.bfloat16), mask=mask)
    tl.store(st + 4, s5.to(tl.bfloat16), mask=mask)
    tl.store(st + 5, s6.to(tl.bfloat16), mask=mask)
    tl.store(st + 6, s7.to(tl.bfloat16), mask=mask)
    tl.store(st + 7, s8.to(tl.bfloat16), mask=mask)
    tl.store(st + 8, x.to(tl.bfloat16), mask=mask)


@triton.jit
def _qwen4_ple_dilated_conv_prefill_kernel(
    x_norm_ptr,
    res_ptr,
    conv_state_ptr,
    conv_w_ptr,
    query_start_loc_ptr,
    positions_ptr,
    req_slot_ids_ptr,
    out_ptr,
    save_conv_state_ptr,
    save_slot_ids_ptr,
    aux_save_conv_state_ptr,
    aux_save_slot_ids_ptr,
    stride_state_slot,
    CHANNELS: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_SAVE_STATES: tl.constexpr = False,
    HAS_AUX_SAVE_STATES: tl.constexpr = False,
):
    seq_idx = tl.program_id(0).to(tl.int64)
    c_blk = tl.program_id(1).to(tl.int64)
    c = c_blk * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = c < CHANNELS

    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    if q_start >= q_end:
        return

    slot = tl.load(req_slot_ids_ptr + q_start).to(tl.int64)
    start_pos = tl.load(positions_ptr + q_start).to(tl.int32)
    st = conv_state_ptr + slot * stride_state_slot + c * 9

    if start_pos == 0:
        s0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s3 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s4 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s5 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s6 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s7 = tl.zeros([BLOCK_C], dtype=tl.float32)
        s8 = tl.zeros([BLOCK_C], dtype=tl.float32)
    else:
        s0 = tl.load(st + 0, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(st + 1, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(st + 2, mask=mask, other=0.0).to(tl.float32)
        s3 = tl.load(st + 3, mask=mask, other=0.0).to(tl.float32)
        s4 = tl.load(st + 4, mask=mask, other=0.0).to(tl.float32)
        s5 = tl.load(st + 5, mask=mask, other=0.0).to(tl.float32)
        s6 = tl.load(st + 6, mask=mask, other=0.0).to(tl.float32)
        s7 = tl.load(st + 7, mask=mask, other=0.0).to(tl.float32)
        s8 = tl.load(st + 8, mask=mask, other=0.0).to(tl.float32)

    w0 = tl.load(conv_w_ptr + c * 4 + 0, mask=mask, other=0.0).to(tl.float32)
    w1 = tl.load(conv_w_ptr + c * 4 + 1, mask=mask, other=0.0).to(tl.float32)
    w2 = tl.load(conv_w_ptr + c * 4 + 2, mask=mask, other=0.0).to(tl.float32)
    w3 = tl.load(conv_w_ptr + c * 4 + 3, mask=mask, other=0.0).to(tl.float32)

    for row in range(q_start, q_end):
        x = tl.load(x_norm_ptr + row * CHANNELS + c, mask=mask, other=0.0).to(tl.float32)
        res = tl.load(res_ptr + row * CHANNELS + c, mask=mask, other=0.0).to(tl.float32)
        acc = w0 * s0 + w1 * s3 + w2 * s6 + w3 * x
        y = res + acc * tl.sigmoid(acc)
        tl.store(out_ptr + row * CHANNELS + c, y.to(tl.bfloat16), mask=mask)
        s0 = s1
        s1 = s2
        s2 = s3
        s3 = s4
        s4 = s5
        s5 = s6
        s6 = s7
        s7 = s8
        s8 = x
        if HAS_SAVE_STATES:
            save_slot = tl.load(save_slot_ids_ptr + row).to(tl.int64)
            if save_slot >= 0:
                sv = save_conv_state_ptr + save_slot * stride_state_slot + c * 9
                tl.store(sv + 0, s0.to(tl.bfloat16), mask=mask)
                tl.store(sv + 1, s1.to(tl.bfloat16), mask=mask)
                tl.store(sv + 2, s2.to(tl.bfloat16), mask=mask)
                tl.store(sv + 3, s3.to(tl.bfloat16), mask=mask)
                tl.store(sv + 4, s4.to(tl.bfloat16), mask=mask)
                tl.store(sv + 5, s5.to(tl.bfloat16), mask=mask)
                tl.store(sv + 6, s6.to(tl.bfloat16), mask=mask)
                tl.store(sv + 7, s7.to(tl.bfloat16), mask=mask)
                tl.store(sv + 8, s8.to(tl.bfloat16), mask=mask)
        if HAS_AUX_SAVE_STATES:
            aux_slot = tl.load(aux_save_slot_ids_ptr + row).to(tl.int64)
            if aux_slot >= 0:
                av = aux_save_conv_state_ptr + aux_slot * stride_state_slot + c * 9
                tl.store(av + 0, s0.to(tl.bfloat16), mask=mask)
                tl.store(av + 1, s1.to(tl.bfloat16), mask=mask)
                tl.store(av + 2, s2.to(tl.bfloat16), mask=mask)
                tl.store(av + 3, s3.to(tl.bfloat16), mask=mask)
                tl.store(av + 4, s4.to(tl.bfloat16), mask=mask)
                tl.store(av + 5, s5.to(tl.bfloat16), mask=mask)
                tl.store(av + 6, s6.to(tl.bfloat16), mask=mask)
                tl.store(av + 7, s7.to(tl.bfloat16), mask=mask)
                tl.store(av + 8, s8.to(tl.bfloat16), mask=mask)

    tl.store(st + 0, s0.to(tl.bfloat16), mask=mask)
    tl.store(st + 1, s1.to(tl.bfloat16), mask=mask)
    tl.store(st + 2, s2.to(tl.bfloat16), mask=mask)
    tl.store(st + 3, s3.to(tl.bfloat16), mask=mask)
    tl.store(st + 4, s4.to(tl.bfloat16), mask=mask)
    tl.store(st + 5, s5.to(tl.bfloat16), mask=mask)
    tl.store(st + 6, s6.to(tl.bfloat16), mask=mask)
    tl.store(st + 7, s7.to(tl.bfloat16), mask=mask)
    tl.store(st + 8, s8.to(tl.bfloat16), mask=mask)


def qwen4_ple_dilated_conv(
    x_norm: torch.Tensor,
    res: torch.Tensor,
    conv_state: torch.Tensor,
    conv_w: torch.Tensor,
    positions: torch.Tensor,
    req_slot_ids: torch.Tensor,
    *,
    is_decode: bool,
    num_active_rows: int,
    query_start_loc: torch.Tensor | None = None,
    num_seqs: int = 0,
    out: torch.Tensor | None = None,
    save_conv_state: torch.Tensor | None = None,
    save_slot_ids: torch.Tensor | None = None,
    aux_save_conv_state: torch.Tensor | None = None,
    aux_save_slot_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    rows, channels = x_norm.shape
    if out is None:
        out = torch.empty_like(x_norm)
    block_c = 128
    n_blks = triton.cdiv(channels, block_c)
    if is_decode:
        _qwen4_ple_dilated_conv_decode_kernel[(rows, n_blks)](
            x_norm,
            res,
            conv_state,
            conv_w,
            positions,
            req_slot_ids,
            out,
            conv_state.stride(0),
            num_active_rows,
            CHANNELS=channels,
            BLOCK_C=block_c,
            num_warps=4,
        )
    else:
        assert query_start_loc is not None
        has_save = save_slot_ids is not None and save_conv_state is not None
        has_aux_save = aux_save_slot_ids is not None and aux_save_conv_state is not None
        _qwen4_ple_dilated_conv_prefill_kernel[(num_seqs, n_blks)](
            x_norm,
            res,
            conv_state,
            conv_w,
            query_start_loc,
            positions,
            req_slot_ids,
            out,
            save_conv_state if has_save else conv_state,
            save_slot_ids if has_save else req_slot_ids,
            aux_save_conv_state if has_aux_save else conv_state,
            aux_save_slot_ids if has_aux_save else req_slot_ids,
            conv_state.stride(0),
            CHANNELS=channels,
            BLOCK_C=block_c,
            HAS_SAVE_STATES=has_save,
            HAS_AUX_SAVE_STATES=has_aux_save,
            num_warps=4,
        )
    return out


# ---------------------------------------------------------------------------
# 5. QSA Full Attention (3 Q heads / 1 KV head per TP=8 rank, head_dim=256,
#    rotary_dim=64, paged KV block_size=16, sigmoid gate)
# ---------------------------------------------------------------------------

@triton.jit
def _qwen4_ple_masked_embed_kernel(
    table_ptr,
    ngram_ids_ptr,
    out_ptr,
    row_start: tl.int64,
    row_end: tl.int64,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """Fused masked shard lookup for PLE n-gram embeddings.

    Supports both HBM-resident and UVA pinned-host-memory (`pin_memory=True`)
    `table_ptr` without host sync or CUDA Graph breaks, using 64-bit pointer
    offsets so multi-billion-element shards (>2^31 bf16 elements) never overflow.
    """
    pid = tl.program_id(0).to(tl.int64)
    gid = tl.load(ngram_ids_ptr + pid).to(tl.int64)
    in_range = (gid >= row_start) & (gid < row_end)
    offs = tl.arange(0, BLOCK_D).to(tl.int64)
    mask = offs < HEAD_DIM
    if in_range:
        local_id = gid - row_start
        vals = tl.load(table_ptr + local_id * HEAD_DIM + offs, mask=mask, other=0.0)
    else:
        vals = tl.zeros((BLOCK_D,), dtype=tl.bfloat16)
    tl.store(out_ptr + pid * HEAD_DIM + offs, vals, mask=mask)


def qwen4_ple_masked_embed(
    ngram_shard: torch.Tensor,
    ngram_ids: torch.Tensor,
    *,
    out: torch.Tensor,
    row_start: int,
    row_end: int,
) -> torch.Tensor:
    """Gather masked PLE shard embeddings into `out` (`[rows, n_heads * head_dim]`).

    Works identically whether `ngram_shard` resides on device HBM or in
    page-locked host RAM (`pin_memory=True`, zero-copy UVA).
    """
    rows, n_heads = ngram_ids.shape
    head_dim = ngram_shard.shape[1]
    assert head_dim > 0 and head_dim <= 256, f"unsupported PLE head_dim={head_dim}"
    assert out.shape == (rows, n_heads * head_dim)
    _qwen4_ple_masked_embed_kernel[(rows * n_heads,)](
        ngram_shard,
        ngram_ids.contiguous(),
        out,
        row_start,
        row_end,
        HEAD_DIM=head_dim,
        BLOCK_D=triton.next_power_of_2(head_dim),
        num_warps=4,
    )
    return out


@triton.jit
def _qwen4_ple_ngram_varlen_kernel(
    tok_ids_ptr,
    positions_ptr,
    req_slots_ptr,
    query_start_loc_ptr,
    ple_tok_hist_ptr,
    t1_out_ptr,
    t2_out_ptr,
    save_slot_ids_ptr,
    save_ple_tok_hist_ptr,
    eos_id: tl.int64,
    HAS_SAVE: tl.constexpr = False,
):
    """CUDA-Graph-safe varlen PLE 2-token history update, checkpoint save & EOS-aware n-gram shift."""
    seq_idx = tl.program_id(0).to(tl.int64)
    q_start = tl.load(query_start_loc_ptr + seq_idx).to(tl.int64)
    q_end = tl.load(query_start_loc_ptr + seq_idx + 1).to(tl.int64)
    if q_start >= q_end:
        return

    slot = tl.load(req_slots_ptr + q_start).to(tl.int64)
    pos0 = tl.load(positions_ptr + q_start).to(tl.int32)
    if pos0 == 0:
        prev2 = eos_id
        prev1 = eos_id
    else:
        prev2 = tl.load(ple_tok_hist_ptr + slot * 2 + 0).to(tl.int64)
        prev1 = tl.load(ple_tok_hist_ptr + slot * 2 + 1).to(tl.int64)

    for row in range(q_start, q_end):
        cur = tl.load(tok_ids_ptr + row).to(tl.int64)
        is_cur_eos = cur == eos_id
        is_prev1_eos = prev1 == eos_id
        out_t1 = tl.where(is_cur_eos, eos_id, prev1)
        out_t2 = tl.where(is_cur_eos | is_prev1_eos, eos_id, prev2)
        tl.store(t1_out_ptr + row, out_t1)
        tl.store(t2_out_ptr + row, out_t2)
        prev2 = prev1
        prev1 = cur
        if HAS_SAVE:
            save_slot = tl.load(save_slot_ids_ptr + row).to(tl.int64)
            if save_slot >= 0:
                tl.store(save_ple_tok_hist_ptr + save_slot * 2 + 0, prev2)
                tl.store(save_ple_tok_hist_ptr + save_slot * 2 + 1, prev1)

    tl.store(ple_tok_hist_ptr + slot * 2 + 0, prev2)
    tl.store(ple_tok_hist_ptr + slot * 2 + 1, prev1)


def qwen4_ple_ngram_varlen(
    tok_ids: torch.Tensor,
    positions: torch.Tensor,
    req_slots: torch.Tensor,
    query_start_loc: torch.Tensor,
    ple_tok_hist: torch.Tensor,
    *,
    num_seqs: int,
    eos_id: int,
    t1_out: torch.Tensor,
    t2_out: torch.Tensor,
    save_slot_ids: torch.Tensor | None = None,
    save_ple_tok_hist: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute EOS-aware shifted PLE n-gram tokens `(t1, t2)` for ragged/uniform batches."""
    rows = tok_ids.shape[0]
    has_save = save_slot_ids is not None and save_ple_tok_hist is not None
    _qwen4_ple_ngram_varlen_kernel[(num_seqs,)](
        tok_ids,
        positions,
        req_slots,
        query_start_loc,
        ple_tok_hist,
        t1_out,
        t2_out,
        save_slot_ids if has_save else positions,
        save_ple_tok_hist if has_save else ple_tok_hist,
        int(eos_id),
        HAS_SAVE=has_save,
        num_warps=1,
    )
    return t1_out[:rows], t2_out[:rows]


@triton.jit
def _qwen4_gdn_ssm_rollback_kernel(
    ssm_states_ptr,
    ssm_scratch_ptr,
    dst_slots_ptr,
    src_slots_ptr,
    stride_dst_layer: tl.int64,
    stride_dst_slot: tl.int64,
    stride_src_layer: tl.int64,
    stride_src_slot: tl.int64,
    elems_per_slot: tl.int64,
    TILE_ELEMS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    rb_idx = tl.program_id(0).to(tl.int64)
    layer = tl.program_id(1).to(tl.int64)
    tile = tl.program_id(2).to(tl.int64)

    dst_slot = tl.load(dst_slots_ptr + rb_idx).to(tl.int64)
    src_slot = tl.load(src_slots_ptr + rb_idx).to(tl.int64)
    dst_base = ssm_states_ptr + layer * stride_dst_layer + dst_slot * stride_dst_slot
    src_base = ssm_scratch_ptr + layer * stride_src_layer + src_slot * stride_src_slot

    offs = tl.arange(0, BLOCK).to(tl.int64)
    tile_start = tile * TILE_ELEMS
    for sub in tl.static_range(0, TILE_ELEMS // BLOCK):
        idx = tile_start + sub * BLOCK + offs
        mask = idx < elems_per_slot
        vals = tl.load(src_base + idx, mask=mask)
        tl.store(dst_base + idx, vals, mask=mask)


@triton.jit
def _qwen4_gdn_conv_rollback_kernel(
    conv_states_ptr,
    conv_scratch_ptr,
    dst_slots_ptr,
    src_slots_ptr,
    stride_dst_layer: tl.int64,
    stride_dst_slot: tl.int64,
    stride_src_layer: tl.int64,
    stride_src_slot: tl.int64,
    elems_per_slot: tl.int64,
    BLOCK: tl.constexpr,
):
    rb_idx = tl.program_id(0).to(tl.int64)
    layer = tl.program_id(1).to(tl.int64)
    tile = tl.program_id(2).to(tl.int64)

    dst_slot = tl.load(dst_slots_ptr + rb_idx).to(tl.int64)
    src_slot = tl.load(src_slots_ptr + rb_idx).to(tl.int64)
    dst_base = conv_states_ptr + layer * stride_dst_layer + dst_slot * stride_dst_slot
    src_base = conv_scratch_ptr + layer * stride_src_layer + src_slot * stride_src_slot

    idx = tile * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = idx < elems_per_slot
    vals = tl.load(src_base + idx, mask=mask)
    tl.store(dst_base + idx, vals, mask=mask)


@triton.jit
def _qwen4_ple_rollback_kernel(
    ple_conv_state_ptr,
    ple_conv_scratch_ptr,
    ple_tok_hist_ptr,
    ple_hist_snap_ptr,
    dst_slots_ptr,
    src_slots_ptr,
    hist_t0_ptr,
    hist_t1_ptr,
    hist_snap_flag_ptr,
    stride_dst_slot: tl.int64,
    stride_src_slot: tl.int64,
    elems_per_slot: tl.int64,
    HAS_HIST: tl.constexpr,
    BLOCK: tl.constexpr,
):
    rb_idx = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1).to(tl.int64)

    dst_slot = tl.load(dst_slots_ptr + rb_idx).to(tl.int64)
    src_slot = tl.load(src_slots_ptr + rb_idx).to(tl.int64)

    idx = tile * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = idx < elems_per_slot
    vals = tl.load(ple_conv_scratch_ptr + src_slot * stride_src_slot + idx, mask=mask)
    tl.store(ple_conv_state_ptr + dst_slot * stride_dst_slot + idx, vals, mask=mask)

    if HAS_HIST:
        if tile == 0:
            use_snap = tl.load(hist_snap_flag_ptr + rb_idx)
            h0_snap = tl.load(ple_hist_snap_ptr + dst_slot * 2 + 1).to(tl.int64)
            h0_imm = tl.load(hist_t0_ptr + rb_idx).to(tl.int64)
            h0 = tl.where(use_snap != 0, h0_snap, h0_imm)
            h1 = tl.load(hist_t1_ptr + rb_idx).to(tl.int64)
            tl.store(ple_tok_hist_ptr + dst_slot * 2 + 0, h0)
            tl.store(ple_tok_hist_ptr + dst_slot * 2 + 1, h1)


def qwen4_batch_rollback_states(
    *,
    conv_states: torch.Tensor,
    conv_scratch: torch.Tensor,
    ssm_states: torch.Tensor,
    ssm_scratch: torch.Tensor,
    dst_slots: torch.Tensor,
    src_slots: torch.Tensor,
    num_rb: int,
    ple_conv_state: torch.Tensor | None = None,
    ple_conv_scratch: torch.Tensor | None = None,
    ple_tok_hist: torch.Tensor | None = None,
    ple_hist_snap: torch.Tensor | None = None,
    hist_t0: torch.Tensor | None = None,
    hist_t1: torch.Tensor | None = None,
    hist_snap_flag: torch.Tensor | None = None,
) -> None:
    """Batch-rollback all rejected-draft recurrent GDN + PLE states across all layers."""
    if num_rb <= 0:
        return
    num_lin = ssm_states.shape[0]
    ssm_elems = ssm_states.stride(1)
    if ssm_elems % 32768 == 0:
        ssm_tile, ssm_block, ssm_warps = 32768, 4096, 8
    else:
        ssm_tile, ssm_block, ssm_warps = 4096, 1024, 4
    _qwen4_gdn_ssm_rollback_kernel[(num_rb, num_lin, triton.cdiv(ssm_elems, ssm_tile))](
        ssm_states,
        ssm_scratch,
        dst_slots,
        src_slots,
        ssm_states.stride(0),
        ssm_states.stride(1),
        ssm_scratch.stride(0),
        ssm_scratch.stride(1),
        ssm_elems,
        TILE_ELEMS=ssm_tile,
        BLOCK=ssm_block,
        num_warps=ssm_warps,
    )
    conv_elems = conv_states.stride(1)
    _qwen4_gdn_conv_rollback_kernel[(num_rb, num_lin, triton.cdiv(conv_elems, 1024))](
        conv_states,
        conv_scratch,
        dst_slots,
        src_slots,
        conv_states.stride(0),
        conv_states.stride(1),
        conv_scratch.stride(0),
        conv_scratch.stride(1),
        conv_elems,
        BLOCK=1024,
        num_warps=4,
    )
    if ple_conv_state is not None and ple_conv_scratch is not None:
        ple_elems = ple_conv_state.stride(0)
        has_hist = (
            ple_tok_hist is not None
            and ple_hist_snap is not None
            and hist_t0 is not None
            and hist_t1 is not None
            and hist_snap_flag is not None
        )
        _qwen4_ple_rollback_kernel[(num_rb, triton.cdiv(ple_elems, 1024))](
            ple_conv_state,
            ple_conv_scratch,
            ple_tok_hist if has_hist else dst_slots,
            ple_hist_snap if has_hist else dst_slots,
            dst_slots,
            src_slots,
            hist_t0 if has_hist else dst_slots,
            hist_t1 if has_hist else dst_slots,
            hist_snap_flag if has_hist else dst_slots,
            ple_conv_state.stride(0),
            ple_conv_scratch.stride(0),
            ple_elems,
            HAS_HIST=has_hist,
            BLOCK=1024,
            num_warps=4,
        )
