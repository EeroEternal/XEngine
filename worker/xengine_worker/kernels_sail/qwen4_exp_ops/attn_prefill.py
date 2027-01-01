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

from xengine_worker.kernels_sail.qwen4_exp_ops.attn_prefill_kernels import (
    _qwen4_paged_gqa_prefill_sparse_gqa_grouped_kernel,
    _qwen4_paged_gqa_prefill_sparse_tiled_gated_kernel,
    _qwen4_paged_gqa_prefill_tiled_gated_kernel,
    _qwen4_paged_gqa_prefill_varlen_gated_kernel,
    _qwen4_paged_gqa_verify_reduce_gated_kernel,
    _qwen4_paged_gqa_verify_sparse_grouped_splitk_kernel,
    _qwen4_qsa_idx_radix_gather_prefill_kernel,
    _qwen4_qsa_idx_radix_thresh_prefill_kernel,
    _qwen4_qsa_idx_score_hist_prefill_tiles_kernel,
    _qwen4_qsa_idx_score_prefill_tc_grouped_kernel,
    _qwen4_qsa_idx_score_prefill_tiles_kernel,
    _qwen4_qsa_idx_tile_q_prefill_kernel,
)

def _select_qwen4_verify_num_splits(
    *,
    num_seqs: int,
    rows: int,
    n_q_heads: int,
    topk_blocks: int,
    partial_out_buf: torch.Tensor,
    partial_lse_buf: torch.Tensor,
) -> int:
    """Pick Split-K count targeting ~64 SMs while fitting inside pre-allocated partial buffers."""
    if num_seqs <= 8:
        candidates = (8, 4, 2, 1)
    elif num_seqs <= 16:
        candidates = (4, 2, 1)
    else:
        candidates = (2, 1)
    out_cap = partial_out_buf.numel()
    lse_cap = partial_lse_buf.numel()
    for ns in candidates:
        if topk_blocks % (ns * 4) != 0:
            continue
        if rows * n_q_heads * ns * 256 <= out_cap and rows * n_q_heads * ns <= lse_cap:
            return ns
    return 0


def qwen4_paged_gqa_prefill_sparse_varlen_gated(
    q: torch.Tensor,
    gate: torch.Tensor,
    qkv_idx: torch.Tensor,
    idx_q_norm_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    idx_k_comp_cache: torch.Tensor,
    block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    positions: torch.Tensor,
    *,
    num_seqs: int,
    max_seq_len: int,
    max_kv_pos: int,
    tile_q_buf: torch.Tensor,
    out_buf: torch.Tensor,
    scores_buf: torch.Tensor | None = None,
    hist_buf: torch.Tensor | None = None,
    meta_buf: torch.Tensor | None = None,
    topk_buf: torch.Tensor | None = None,
    partial_out_buf: torch.Tensor | None = None,
    partial_lse_buf: torch.Tensor | None = None,
    topk_blocks: int = 512,
    budget: int = 2048,
    page_size: int = 16,
    n_q_heads: int = 3,
    use_row_cos_sin: bool = False,
    rope_positions: torch.Tensor | None = None,
    tile_q_ready: bool = False,
) -> torch.Tensor:
    """Long-context (>2048) Block-4 Top-512 sparse tiled FlashAttention-2 prefill & verify."""
    rows = q.shape[0]
    block_m = 32
    max_q_blks = triton.cdiv(max_seq_len, block_m)
    n_tiles = num_seqs * max_q_blks
    tile_q = (
        tile_q_buf[:n_tiles]
        if n_tiles <= tile_q_buf.shape[0]
        else torch.empty((n_tiles, 4, 128), dtype=torch.bfloat16, device=q.device)
    )
    if not (tile_q_ready and max_q_blks == 1 and n_tiles <= tile_q_buf.shape[0]):
        _qwen4_qsa_idx_tile_q_prefill_kernel[(num_seqs, max_q_blks, 4)](
            qkv_idx,
            idx_q_norm_w,
            cos,
            sin,
            query_start_loc,
            rope_positions if rope_positions is not None else positions,
            tile_q,
            qkv_idx.stride(0),
            max_q_blks,
            BLOCK_M=block_m,
            Q_IDX_OFF=n_q_heads * 512 + 512,
            USE_ROW_COS_SIN=use_row_cos_sin,
            num_warps=4,
        )
    score_cols = max(topk_blocks, triton.cdiv((max_kv_pos + 1) // 4, 64) * 64)
    use_radix = (
        scores_buf is not None
        and hist_buf is not None
        and meta_buf is not None
        and topk_buf is not None
        and n_tiles <= scores_buf.shape[0]
        and n_tiles <= hist_buf.shape[0]
        and n_tiles <= meta_buf.shape[0]
        and n_tiles <= topk_buf.shape[0]
        and hist_buf.shape[1] == 4096
        and topk_buf.shape[1] >= topk_blocks
    )
    if use_radix:
        assert (
            scores_buf is not None
            and hist_buf is not None
            and meta_buf is not None
            and topk_buf is not None
        )
        eff_score_cols = min(score_cols, scores_buf.shape[1])
        _qwen4_qsa_idx_score_hist_prefill_tiles_kernel[(n_tiles, triton.cdiv(eff_score_cols, 64))](
            tile_q,
            idx_k_comp_cache,
            block_table,
            query_start_loc,
            positions,
            scores_buf,
            hist_buf,
            block_table.stride(0),
            idx_k_comp_cache.stride(0),
            idx_k_comp_cache.stride(1),
            scores_buf.stride(0),
            max_q_blks,
            eff_score_cols,
            BLOCK_M=block_m,
            BLOCK_B=64,
            BUDGET=budget,
            NUM_BINS=4096,
            SHIFT=19,
            num_warps=4,
        )
        _qwen4_qsa_idx_radix_thresh_prefill_kernel[(n_tiles,)](
            hist_buf,
            query_start_loc,
            positions,
            meta_buf,
            max_q_blks,
            BLOCK_M=block_m,
            BUDGET=budget,
            TOPK=topk_blocks,
            NUM_BINS=4096,
            num_warps=8,
        )
        tile_topk = topk_buf[:n_tiles, :topk_blocks]
        _qwen4_qsa_idx_radix_gather_prefill_kernel[(n_tiles, triton.cdiv(eff_score_cols, 1024))](
            scores_buf,
            query_start_loc,
            positions,
            meta_buf,
            tile_topk,
            scores_buf.stride(0),
            tile_topk.stride(0),
            max_q_blks,
            eff_score_cols,
            BLOCK_M=block_m,
            BUDGET=budget,
            TOPK=topk_blocks,
            NUM_BINS=4096,
            SHIFT=19,
            BLOCK=1024,
            num_warps=4,
        )
    else:
        scores = torch.empty((n_tiles, score_cols), dtype=torch.float32, device=q.device)
        if max_q_blks >= 8:
            tpc = 32
            _qwen4_qsa_idx_score_prefill_tc_grouped_kernel[
                (num_seqs, triton.cdiv(max_q_blks, tpc), triton.cdiv(score_cols, 64))
            ](
                tile_q,
                idx_k_comp_cache,
                block_table,
                query_start_loc,
                positions,
                scores,
                block_table.stride(0),
                idx_k_comp_cache.stride(0),
                idx_k_comp_cache.stride(1),
                scores.stride(0),
                max_q_blks,
                score_cols,
                BLOCK_M=block_m,
                TILES_PER_CTA=tpc,
                BLOCK_B=64,
                BUDGET=budget,
                num_warps=4,
            )
        else:
            _qwen4_qsa_idx_score_prefill_tiles_kernel[(n_tiles, triton.cdiv(score_cols, 64))](
                tile_q,
                idx_k_comp_cache,
                block_table,
                query_start_loc,
                positions,
                scores,
                block_table.stride(0),
                idx_k_comp_cache.stride(0),
                idx_k_comp_cache.stride(1),
                scores.stride(0),
                max_q_blks,
                score_cols,
                BLOCK_M=block_m,
                BLOCK_B=64,
                BUDGET=budget,
                num_warps=4,
            )
        tile_topk = torch.topk(scores, k=topk_blocks, dim=-1, sorted=False).indices.to(torch.int32)

    if (
        max_q_blks == 1
        and 1 <= max_seq_len <= 8
        and n_q_heads >= 2
        and page_size == 16
        and partial_out_buf is not None
        and partial_lse_buf is not None
    ):
        verify_w = triton.next_power_of_2(max(1, max_seq_len))
        m_tile = triton.next_power_of_2(max(16, verify_w * n_q_heads))
        num_splits = _select_qwen4_verify_num_splits(
            num_seqs=num_seqs,
            rows=rows,
            n_q_heads=n_q_heads,
            topk_blocks=topk_blocks,
            partial_out_buf=partial_out_buf,
            partial_lse_buf=partial_lse_buf,
        )
        if m_tile <= 64 and num_splits > 0:
            bn_tok = 32 if topk_blocks % (num_splits * 8) == 0 else 16
            _qwen4_paged_gqa_verify_sparse_grouped_splitk_kernel[(num_seqs, num_splits)](
                q,
                k_cache,
                v_cache,
                block_table,
                tile_topk,
                query_start_loc,
                positions,
                partial_out_buf,
                partial_lse_buf,
                block_table.stride(0),
                tile_topk.stride(0),
                k_cache.stride(0),
                k_cache.stride(1),
                N_Q_HEADS=n_q_heads,
                VERIFY_W=verify_w,
                M_TILE=m_tile,
                NUM_SPLITS=num_splits,
                PAGE_SIZE=page_size,
                TOPK_BLOCKS=topk_blocks,
                BUDGET=budget,
                DENSE_ONLY=False,
                BN_TOK=bn_tok,
                num_warps=4,
                num_stages=2,
            )
            _qwen4_paged_gqa_verify_reduce_gated_kernel[(rows, n_q_heads)](
                partial_out_buf,
                partial_lse_buf,
                gate,
                query_start_loc,
                out_buf,
                num_seqs,
                N_Q_HEADS=n_q_heads,
                NUM_SPLITS=num_splits,
                num_warps=4,
            )
            return out_buf[:rows]

    if max_seq_len >= 16 and page_size == 16 and topk_blocks % 16 == 0 and (
        n_q_heads % 4 == 0 or n_q_heads % 3 == 0
    ):
        if n_q_heads % 8 == 0:
            gh_real, gh_pad, bn_blks, sp_stages = 8, 8, 8, 1
        elif n_q_heads % 4 == 0:
            gh_real, gh_pad, bn_blks, sp_stages = 4, 4, 16, 2
        else:
            gh_real, gh_pad, bn_blks, sp_stages = 3, 4, 16, 2
        bm_sub = 16
        subs_per_tile = block_m // bm_sub
        n_h_grps = n_q_heads // gh_real
        _qwen4_paged_gqa_prefill_sparse_gqa_grouped_kernel[
            (num_seqs, max_q_blks * subs_per_tile, n_h_grps)
        ](
            q,
            gate,
            k_cache,
            v_cache,
            block_table,
            tile_topk,
            query_start_loc,
            positions,
            out_buf,
            block_table.stride(0),
            tile_topk.stride(0),
            k_cache.stride(0),
            k_cache.stride(1),
            max_q_blks,
            N_Q_HEADS=n_q_heads,
            PAGE_SIZE=page_size,
            BLOCK_M=block_m,
            BM_SUB=bm_sub,
            GH_REAL=gh_real,
            GH_PAD=gh_pad,
            BN_BLKS=bn_blks,
            TOPK_BLOCKS=topk_blocks,
            BUDGET=budget,
            DENSE_ONLY=False,
            USE_EXP2=True,
            num_warps=8,
            num_stages=sp_stages,
        )
        return out_buf[:rows]

    _qwen4_paged_gqa_prefill_sparse_tiled_gated_kernel[(num_seqs, max_q_blks, n_q_heads)](
        q,
        gate,
        k_cache,
        v_cache,
        block_table,
        tile_topk,
        query_start_loc,
        positions,
        out_buf,
        block_table.stride(0),
        tile_topk.stride(0),
        k_cache.stride(0),
        k_cache.stride(1),
        max_q_blks,
        N_Q_HEADS=n_q_heads,
        PAGE_SIZE=page_size,
        BLOCK_M=block_m,
        TOPK_BLOCKS=topk_blocks,
        BUDGET=budget,
        num_warps=4,
    )
    return out_buf[:rows]


def qwen4_paged_gqa_prefill_varlen_gated(
    q: torch.Tensor,
    gate: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    row_seq_ids: torch.Tensor,
    positions: torch.Tensor,
    *,
    out_buf: torch.Tensor,
    partial_out_buf: torch.Tensor | None = None,
    partial_lse_buf: torch.Tensor | None = None,
    page_size: int = 16,
    query_start_loc: torch.Tensor | None = None,
    num_seqs: int = 0,
    max_seq_len: int = 0,
    n_q_heads: int = 3,
) -> torch.Tensor:
    rows = q.shape[0]
    if (
        query_start_loc is not None
        and num_seqs > 0
        and 1 <= max_seq_len <= 8
        and n_q_heads >= 2
        and page_size == 16
        and partial_out_buf is not None
        and partial_lse_buf is not None
    ):
        verify_w = triton.next_power_of_2(max(1, max_seq_len))
        m_tile = triton.next_power_of_2(max(16, verify_w * n_q_heads))
        num_splits = _select_qwen4_verify_num_splits(
            num_seqs=num_seqs,
            rows=rows,
            n_q_heads=n_q_heads,
            topk_blocks=512,
            partial_out_buf=partial_out_buf,
            partial_lse_buf=partial_lse_buf,
        )
        if m_tile <= 64 and num_splits > 0:
            _qwen4_paged_gqa_verify_sparse_grouped_splitk_kernel[(num_seqs, num_splits)](
                q,
                k_cache,
                v_cache,
                block_table,
                query_start_loc,
                query_start_loc,
                positions,
                partial_out_buf,
                partial_lse_buf,
                block_table.stride(0),
                0,
                k_cache.stride(0),
                k_cache.stride(1),
                N_Q_HEADS=n_q_heads,
                VERIFY_W=verify_w,
                M_TILE=m_tile,
                NUM_SPLITS=num_splits,
                PAGE_SIZE=page_size,
                TOPK_BLOCKS=512,
                BUDGET=2048,
                DENSE_ONLY=True,
                BN_TOK=16,
                num_warps=4,
                num_stages=2,
            )
            _qwen4_paged_gqa_verify_reduce_gated_kernel[(rows, n_q_heads)](
                partial_out_buf,
                partial_lse_buf,
                gate,
                query_start_loc,
                out_buf,
                num_seqs,
                N_Q_HEADS=n_q_heads,
                NUM_SPLITS=num_splits,
                num_warps=4,
            )
            return out_buf[:rows]
    if query_start_loc is not None and num_seqs > 0 and max_seq_len >= 16:
        block_m = 32
        if page_size == 16 and (n_q_heads % 4 == 0 or n_q_heads % 3 == 0):
            bm_sub = 16
            max_q_blks = triton.cdiv(max_seq_len, block_m)
            subs_per_tile = block_m // bm_sub
            total_sub_tiles = num_seqs * max_q_blks * subs_per_tile
            if n_q_heads % 8 == 0 and total_sub_tiles >= 256:
                gh_real, gh_pad = 8, 8
            elif n_q_heads % 4 == 0:
                gh_real, gh_pad = 4, 4
            else:
                gh_real, gh_pad = 3, 4
            _qwen4_paged_gqa_prefill_sparse_gqa_grouped_kernel[
                (num_seqs, max_q_blks * subs_per_tile, n_q_heads // gh_real)
            ](
                q,
                gate,
                k_cache,
                v_cache,
                block_table,
                query_start_loc,
                query_start_loc,
                positions,
                out_buf,
                block_table.stride(0),
                0,
                k_cache.stride(0),
                k_cache.stride(1),
                max_q_blks,
                N_Q_HEADS=n_q_heads,
                PAGE_SIZE=page_size,
                BLOCK_M=block_m,
                BM_SUB=bm_sub,
                GH_REAL=gh_real,
                GH_PAD=gh_pad,
                BN_BLKS=16,
                TOPK_BLOCKS=512,
                BUDGET=2048,
                DENSE_ONLY=True,
                USE_EXP2=True,
                num_warps=8,
                num_stages=2,
            )
            return out_buf[:rows]
        _qwen4_paged_gqa_prefill_tiled_gated_kernel[
            (num_seqs, triton.cdiv(max_seq_len, block_m), n_q_heads)
        ](
            q,
            gate,
            k_cache,
            v_cache,
            block_table,
            query_start_loc,
            positions,
            out_buf,
            block_table.stride(0),
            k_cache.stride(0),
            k_cache.stride(1),
            N_Q_HEADS=n_q_heads,
            PAGE_SIZE=page_size,
            BLOCK_M=block_m,
            num_warps=4,
        )
        return out_buf[:rows]
    _qwen4_paged_gqa_prefill_varlen_gated_kernel[(rows, n_q_heads)](
        q,
        gate,
        k_cache,
        v_cache,
        block_table,
        row_seq_ids,
        positions,
        out_buf,
        block_table.stride(0),
        k_cache.stride(0),
        k_cache.stride(1),
        N_Q_HEADS=n_q_heads,
        PAGE_SIZE=page_size,
        num_warps=4,
    )
    return out_buf[:rows]


# ---------------------------------------------------------------------------
# 6. BF16 512-Expert Top-10 MoE (`inter_local = 80` per TP=8 rank, hidden=2560)
