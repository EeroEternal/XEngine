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

from collections.abc import Sequence
from dataclasses import dataclass

import torch

from xengine_worker.models._qwen4_common import (
    QWEN4_LONGCTX_PREFILL_TILE_M,
    plan_qwen4_qsa_prefill_sparse_split,
    should_use_qwen4_qsa_cube_idx_score,
)


from xengine_worker.kernels_ascend.qwen4_ascend_ops.bridge_qsa_moe import Qwen4AscendOps

def build_qwen4_contig_kv_slots_i64(
    block_table_npu: torch.Tensor,
    kv_lens: Sequence[int],
    *,
    block_size: int = 16,
    dummy_page: int | None = None,
) -> torch.Tensor:
    """Build flat int64 KV slot indices for contiguous-KV TND FIA without paged block_table."""
    dev = block_table_npu.device
    offsets = torch.arange(block_size, dtype=torch.int64, device=dev)
    parts: list[torch.Tensor] = []
    for seq_idx, kv_len_raw in enumerate(kv_lens):
        kv_len = int(kv_len_raw)
        if kv_len <= 0:
            continue
        n_pages = (kv_len + block_size - 1) // block_size
        pages = block_table_npu[seq_idx, :n_pages]
        if dummy_page is not None:
            pages = pages.clamp(0, dummy_page)
        pages_i64 = pages.to(torch.int64)
        slots = (pages_i64.unsqueeze(1) * block_size + offsets.unsqueeze(0)).reshape(-1)[:kv_len]
        parts.append(slots)
    if not parts:
        return torch.empty((0,), dtype=torch.int64, device=dev)
    if len(parts) == 1:
        return parts[0]
    return torch.cat(parts, dim=0)


def qwen4_qsa_prefill_dense_fia(
    ops: Qwen4AscendOps,
    q: torch.Tensor,
    gate: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    cu_q_lens: list[int],
    kv_lens: list[int],
    atten_mask: torch.Tensor,
    *,
    num_heads: int,
    num_kv_heads: int = 1,
    block_size: int = 16,
    sm_scale: float = 0.0625,
    use_contig_kv: bool = False,
    kv_slots_i64: torch.Tensor | None = None,
    cu_kv_lens: list[int] | None = None,
) -> torch.Tensor:
    """Dense QSA prefill (`max_kv <= 2051`) via CANN FIA TND on Cube cores + Ascend C gate."""
    import torch_npu

    if k_cache.ndim == 4:
        n_kv = int(k_cache.shape[0])
        g_q = int(num_heads) // n_kv
        out = torch.empty_like(q)
        for kh in range(n_kv):
            q_sub = q[:, kh * g_q : (kh + 1) * g_q].contiguous()
            g_sub = gate[:, kh * g_q : (kh + 1) * g_q].contiguous()
            out[:, kh * g_q : (kh + 1) * g_q].copy_(
                qwen4_qsa_prefill_dense_fia(
                    ops,
                    q_sub,
                    g_sub,
                    k_cache[kh],
                    v_cache[kh],
                    block_table,
                    cu_q_lens,
                    kv_lens,
                    atten_mask,
                    num_heads=g_q,
                    num_kv_heads=1,
                    block_size=block_size,
                    sm_scale=sm_scale,
                    use_contig_kv=use_contig_kv,
                    kv_slots_i64=kv_slots_i64,
                    cu_kv_lens=cu_kv_lens,
                )
            )
        return out

    if use_contig_kv:
        if cu_kv_lens is None:
            acc_kv = 0
            cu_kv_lens = []
            for kv_len in kv_lens:
                acc_kv += int(kv_len)
                cu_kv_lens.append(acc_kv)
        total_kv = cu_kv_lens[-1] if cu_kv_lens else 0
        if kv_slots_i64 is None:
            kv_slots_i64 = build_qwen4_contig_kv_slots_i64(
                block_table,
                kv_lens,
                block_size=block_size,
                dummy_page=int(k_cache.shape[0]) - 1,
            )
        k_flat = k_cache.view(-1, 256).index_select(0, kv_slots_i64).view(total_kv, 1, 256)
        v_flat = v_cache.view(-1, 256).index_select(0, kv_slots_i64).view(total_kv, 1, 256)
        attn_out, _ = torch_npu.npu_fused_infer_attention_score(
            q,
            k_flat,
            v_flat,
            num_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            input_layout="TND",
            scale=sm_scale,
            actual_seq_lengths=cu_q_lens,
            actual_seq_lengths_kv=cu_kv_lens,
            atten_mask=atten_mask,
            sparse_mode=3,
        )
    else:
        k_3d = k_cache.view(k_cache.shape[0], block_size, num_kv_heads * 256)
        v_3d = v_cache.view(v_cache.shape[0], block_size, num_kv_heads * 256)
        attn_out, _ = torch_npu.npu_fused_infer_attention_score(
            q,
            k_3d,
            v_3d,
            num_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            input_layout="TND",
            scale=sm_scale,
            block_table=block_table,
            block_size=block_size,
            actual_seq_lengths=cu_q_lens,
            actual_seq_lengths_kv=kv_lens,
            atten_mask=atten_mask,
            sparse_mode=3,
        )
    out = torch.empty_like(attn_out)
    ops.qsa_sigmoid_gate_mul(attn_out, gate, out)
    return out


@dataclass(slots=True)
class QsaSparsePrefillPlan:
    """Step-hoisted metadata for hybrid dense-prefix + sparse-tail QSA prefill.

    Built once before the 48-layer loop so all 12 QSA layers share device metadata
    tensors with zero per-layer `torch.tensor(..., device=device)` host transfers.
    """

    dense_spans: list[tuple[int, int, int, int]]
    dense_cu_q: list[int]
    dense_kv_lens: list[int]
    dense_seq_idx_npu: torch.Tensor | None
    dense_is_single_prefix: bool
    sparse_spans: list[tuple[int, int]]
    sparse_kv_lens: list[int]
    sparse_max_blks: int
    tile_begs_npu: torch.Tensor | None
    tile_lens_npu: torch.Tensor | None
    tile_min_pos_npu: torch.Tensor | None
    tile_max_pos_npu: torch.Tensor | None
    tile_seq_npu: torch.Tensor | None
    tile_m: int
    topk_blocks: int
    st_q_buf: torch.Tensor | None = None
    sc_buf: torch.Tensor | None = None
    q_pad_buf: torch.Tensor | None = None
    cube_bt_flat: torch.Tensor | None = None
    cube_future_mask: torch.Tensor | None = None
    cube_local_mask: torch.Tensor | None = None
    cube_k_flat_buf: torch.Tensor | None = None
    cube_dots_buf: torch.Tensor | None = None


def build_qwen4_qsa_sparse_prefill_plan(
    q_lens_list: list[int],
    start_pos_list: list[int],
    *,
    max_pages_bt: int,
    device: torch.device,
    topk_blocks: int = 512,
    tile_m: int = QWEN4_LONGCTX_PREFILL_TILE_M,
    block_table: torch.Tensor | None = None,
    use_fused_cube_epilogue: bool = False,
) -> QsaSparsePrefillPlan:
    """Precompute dense/sparse QSA split and device metadata once per prefill step."""
    dense_spans, sparse_tiles = plan_qwen4_qsa_prefill_sparse_split(
        q_lens_list,
        start_pos_list,
        topk_blocks=topk_blocks,
        tile_m=tile_m,
    )
    dense_cu_q: list[int] = []
    dense_kv_lens: list[int] = []
    cu = 0
    for _seq_i, _tb, cnt, kv_len in dense_spans:
        cu += cnt
        dense_cu_q.append(cu)
        dense_kv_lens.append(kv_len)
    dense_is_single_prefix = (
        len(dense_spans) == 1 and dense_spans[0][0] == 0 and dense_spans[0][1] == 0
    )
    dense_seq_idx_npu = (
        torch.tensor([s[0] for s in dense_spans], dtype=torch.int64, device=device)
        if dense_spans and not dense_is_single_prefix
        else None
    )

    if sparse_tiles:
        tile_seq_list = [t[0] for t in sparse_tiles]
        tile_begs_list = [t[1] for t in sparse_tiles]
        tile_lens_list = [t[2] for t in sparse_tiles]
        tile_min_pos_list = [t[3] for t in sparse_tiles]
        tile_max_pos_list = [t[4] for t in sparse_tiles]
        sparse_kv_lens = [t[5] for t in sparse_tiles]
        sparse_spans = [(t[1], t[2]) for t in sparse_tiles]
        max_vis = max(tile_max_pos_list) + 1
        max_pages = max(1, min(int(max_pages_bt), (max_vis + 15) // 16))
        sparse_max_blks = max(int(topk_blocks), max_pages * 4)
        meta_npu = torch.tensor(
            [
                tile_begs_list,
                tile_lens_list,
                tile_min_pos_list,
                tile_max_pos_list,
                tile_seq_list,
            ],
            dtype=torch.int32,
            device=device,
        )
        tile_begs_npu = meta_npu[0]
        tile_lens_npu = meta_npu[1]
        tile_min_pos_npu = meta_npu[2]
        tile_max_pos_npu = meta_npu[3]
        tile_seq_npu = meta_npu[4]
        st_q_buf = torch.empty((len(sparse_tiles), 4, 128), dtype=torch.bfloat16, device=device)
        sc_buf = torch.empty(
            (len(sparse_tiles), sparse_max_blks), dtype=torch.float32, device=device
        )
        cube_bt_flat: torch.Tensor | None = None
        cube_future_mask: torch.Tensor | None = None
        cube_local_mask: torch.Tensor | None = None
        cube_k_flat_buf: torch.Tensor | None = None
        cube_dots_buf: torch.Tensor | None = None
        unique_sparse_seqs = sorted(set(tile_seq_list))
        cube_pages = sparse_max_blks // 4
        if (
            block_table is not None
            and sparse_max_blks == cube_pages * 4
            and cube_pages <= int(max_pages_bt)
            and should_use_qwen4_qsa_cube_idx_score(
                num_sparse_seqs=len(unique_sparse_seqs),
                sparse_max_blks=sparse_max_blks,
            )
        ):
            seq_i = unique_sparse_seqs[0]
            cube_bt_flat = block_table[seq_i, :cube_pages].to(torch.int64).contiguous()
            cube_k_flat_buf = torch.empty(
                (cube_pages, 4, 128), dtype=torch.bfloat16, device=device
            )
            cube_dots_buf = torch.empty(
                (len(sparse_tiles) * 4, sparse_max_blks), dtype=torch.bfloat16, device=device
            )
            if not use_fused_cube_epilogue:
                blk_ids = torch.arange(
                    sparse_max_blks, dtype=torch.int32, device=device
                ).unsqueeze(0)
                vis_blks = ((tile_max_pos_npu + 1) // 4).unsqueeze(1)
                local_start = (tile_min_pos_npu.clamp_min(0) // 4).unsqueeze(1)
                cube_future_mask = blk_ids >= vis_blks
                cube_local_mask = (blk_ids >= local_start) & (blk_ids < vis_blks)
    else:
        sparse_spans = []
        sparse_kv_lens = []
        sparse_max_blks = 0
        tile_begs_npu = None
        tile_lens_npu = None
        tile_min_pos_npu = None
        tile_max_pos_npu = None
        tile_seq_npu = None
        st_q_buf = None
        sc_buf = None
        cube_bt_flat = None
        cube_future_mask = None
        cube_local_mask = None
        cube_k_flat_buf = None
        cube_dots_buf = None

    return QsaSparsePrefillPlan(
        dense_spans=dense_spans,
        dense_cu_q=dense_cu_q,
        dense_kv_lens=dense_kv_lens,
        dense_seq_idx_npu=dense_seq_idx_npu,
        dense_is_single_prefix=dense_is_single_prefix,
        sparse_spans=sparse_spans,
        sparse_kv_lens=sparse_kv_lens,
        sparse_max_blks=sparse_max_blks,
        tile_begs_npu=tile_begs_npu,
        tile_lens_npu=tile_lens_npu,
        tile_min_pos_npu=tile_min_pos_npu,
        tile_max_pos_npu=tile_max_pos_npu,
        tile_seq_npu=tile_seq_npu,
        tile_m=int(tile_m),
        topk_blocks=int(topk_blocks),
        st_q_buf=st_q_buf,
        sc_buf=sc_buf,
        cube_bt_flat=cube_bt_flat,
        cube_future_mask=cube_future_mask,
        cube_local_mask=cube_local_mask,
        cube_k_flat_buf=cube_k_flat_buf,
        cube_dots_buf=cube_dots_buf,
    )


def qwen4_qsa_prefill_sparse_fia(
    ops: Qwen4AscendOps,
    q: torch.Tensor,
    gate: torch.Tensor,
    idx_q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    idx_k_comp_cache: torch.Tensor,
    block_table: torch.Tensor,
    q_lens_list: list[int],
    start_pos_list: list[int],
    atten_mask: torch.Tensor,
    sparse_k_buf: torch.Tensor,
    sparse_v_buf: torch.Tensor,
    *,
    num_heads: int,
    sm_scale: float = 0.0625,
    topk_blocks: int = 512,
    tile_m: int = 128,
    sparse_plan: QsaSparsePrefillPlan | None = None,
    out_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Long-context QSA sparse prefill (`max_kv > 2051`) via dense prefix + fused sparse tail.

    Prefix tokens with `pos < topk_blocks * 4` (`2048`) execute exact causal paged TND FIA
    directly on `k_cache`/`v_cache` (zero indexer/sort/gather). Tail tokens with `pos >= 2048`
    use hoisted step metadata + pure-AIV `qsa_tile_mean_idx_q`, `qsa_idx_score(..., min_pos=)`,
    `qsa_sort_int32_rows`, `qsa_gather_sparse_kv`, and batched Cube BSND FIA (`sparse_mode=3`).
    """
    import torch_npu

    if k_cache.ndim == 4:
        n_kv = int(k_cache.shape[0])
        g_q = int(num_heads) // n_kv
        out = out_buf if out_buf is not None else torch.empty_like(q)
        for kh in range(n_kv):
            q_sub = q[:, kh * g_q : (kh + 1) * g_q].contiguous()
            g_sub = gate[:, kh * g_q : (kh + 1) * g_q].contiguous()
            out[:, kh * g_q : (kh + 1) * g_q].copy_(
                qwen4_qsa_prefill_sparse_fia(
                    ops,
                    q_sub,
                    g_sub,
                    idx_q,
                    k_cache[kh],
                    v_cache[kh],
                    idx_k_comp_cache,
                    block_table,
                    q_lens_list,
                    start_pos_list,
                    atten_mask,
                    sparse_k_buf,
                    sparse_v_buf,
                    num_heads=g_q,
                    sm_scale=sm_scale,
                    topk_blocks=topk_blocks,
                    tile_m=tile_m,
                    sparse_plan=sparse_plan,
                )
            )
        return out

    device = q.device
    max_pages_bt = int(block_table.shape[1])
    plan = (
        sparse_plan
        if sparse_plan is not None
        else build_qwen4_qsa_sparse_prefill_plan(
            q_lens_list,
            start_pos_list,
            max_pages_bt=max_pages_bt,
            device=device,
            topk_blocks=topk_blocks,
            tile_m=tile_m,
            block_table=block_table,
            use_fused_cube_epilogue=ops.has_qsa_cube_idx_score_epilogue,
        )
    )
    out = out_buf if out_buf is not None else torch.empty_like(q)

    # 1. Exact dense causal FIA TND for all prefix tokens with pos < topk_blocks * 4
    if plan.dense_spans:
        block_size = int(k_cache.shape[1])
        k_3d = k_cache.view(k_cache.shape[0], block_size, 256)
        v_3d = v_cache.view(v_cache.shape[0], block_size, 256)
        if plan.dense_is_single_prefix:
            dense_cnt = plan.dense_spans[0][2]
            attn_d, _ = torch_npu.npu_fused_infer_attention_score(
                q[:dense_cnt],
                k_3d,
                v_3d,
                num_heads=num_heads,
                num_key_value_heads=1,
                input_layout="TND",
                scale=sm_scale,
                block_table=block_table[:1],
                block_size=block_size,
                actual_seq_lengths=plan.dense_cu_q,
                actual_seq_lengths_kv=plan.dense_kv_lens,
                atten_mask=atten_mask,
                sparse_mode=3,
            )
            ops.qsa_sigmoid_gate_mul(attn_d, gate[:dense_cnt], out[:dense_cnt])
        else:
            assert plan.dense_seq_idx_npu is not None
            q_dense = torch.cat(
                [q[tb : tb + cnt] for _si, tb, cnt, _kv in plan.dense_spans], dim=0
            )
            bt_dense = torch.index_select(block_table, 0, plan.dense_seq_idx_npu)
            attn_d, _ = torch_npu.npu_fused_infer_attention_score(
                q_dense,
                k_3d,
                v_3d,
                num_heads=num_heads,
                num_key_value_heads=1,
                input_layout="TND",
                scale=sm_scale,
                block_table=bt_dense,
                block_size=block_size,
                actual_seq_lengths=plan.dense_cu_q,
                actual_seq_lengths_kv=plan.dense_kv_lens,
                atten_mask=atten_mask,
                sparse_mode=3,
            )
            d_off = 0
            for _si, tb, cnt, _kv in plan.dense_spans:
                ops.qsa_sigmoid_gate_mul(
                    attn_d[d_off : d_off + cnt], gate[tb : tb + cnt], out[tb : tb + cnt]
                )
                d_off += cnt

    # 2. Fused Ascend C sparse tail for tokens with pos >= topk_blocks * 4
    num_tiles = len(plan.sparse_spans)
    if num_tiles > 0:
        assert (
            plan.tile_begs_npu is not None
            and plan.tile_lens_npu is not None
            and plan.tile_min_pos_npu is not None
            and plan.tile_max_pos_npu is not None
            and plan.tile_seq_npu is not None
            and plan.st_q_buf is not None
            and plan.sc_buf is not None
        )
        if ops.has_qsa_tile_mean_and_sort:
            st_q = ops.qsa_tile_mean_idx_q(
                idx_q, plan.tile_begs_npu, plan.tile_lens_npu, plan.st_q_buf
            )
        else:
            st_q = torch.cat(
                [
                    idx_q[tb : tb + cnt].float().mean(dim=0, keepdim=True).to(torch.bfloat16)
                    for tb, cnt in plan.sparse_spans
                ],
                dim=0,
            )
        if plan.cube_bt_flat is not None and (
            ops.has_qsa_cube_idx_score_epilogue
            or (plan.cube_future_mask is not None and plan.cube_local_mask is not None)
        ):
            k_flat = (
                torch.index_select(
                    idx_k_comp_cache, 0, plan.cube_bt_flat, out=plan.cube_k_flat_buf
                )
                if plan.cube_k_flat_buf is not None
                else torch.index_select(idx_k_comp_cache, 0, plan.cube_bt_flat)
            ).view(plan.sparse_max_blks, 128)
            if plan.cube_dots_buf is not None:
                dots = torch.mm(
                    st_q.reshape(num_tiles * 4, 128),
                    k_flat.transpose(0, 1),
                    out=plan.cube_dots_buf,
                )
            else:
                dots = torch.mm(st_q.reshape(num_tiles * 4, 128), k_flat.transpose(0, 1))
            if ops.has_qsa_cube_idx_score_epilogue:
                sc = ops.qsa_cube_idx_score_epilogue(
                    dots,
                    plan.tile_max_pos_npu,
                    plan.sc_buf,
                    min_pos=plan.tile_min_pos_npu,
                )
            else:
                assert plan.cube_future_mask is not None and plan.cube_local_mask is not None
                sc = torch.relu(dots.float()).view(num_tiles, 4, plan.sparse_max_blks).sum(dim=1)
                sc.masked_fill_(plan.cube_future_mask, -1.0e30)
                sc.masked_fill_(plan.cube_local_mask, 1.0e20)
        else:
            sc = ops.qsa_idx_score(
                st_q,
                idx_k_comp_cache,
                block_table,
                plan.tile_max_pos_npu,
                plan.tile_seq_npu,
                plan.sc_buf,
                min_pos=plan.tile_min_pos_npu,
            )
        k_sel = min(plan.topk_blocks, plan.sparse_max_blks)
        _, topk_s = torch.topk(sc, k=k_sel, dim=-1, largest=True, sorted=False)
        tile_topk = topk_s.to(torch.int32)
        if ops.has_qsa_tile_mean_and_sort and k_sel <= 1024:
            ops.qsa_sort_int32_rows(tile_topk, tile_topk)
        else:
            tile_topk, _ = torch.sort(tile_topk, dim=-1)
        if k_sel < plan.topk_blocks:
            pad = torch.zeros(
                (num_tiles, plan.topk_blocks - k_sel), dtype=torch.int32, device=device
            )
            tile_topk = torch.cat([tile_topk, pad], dim=1)

        tm = plan.tile_m
        max_batch = int(sparse_k_buf.shape[0])
        for t0 in range(0, num_tiles, max_batch):
            t1 = min(num_tiles, t0 + max_batch)
            b_c = t1 - t0
            k_sp = sparse_k_buf[:b_c]
            v_sp = sparse_v_buf[:b_c]
            ops.qsa_gather_sparse_kv(
                k_cache,
                v_cache,
                block_table,
                plan.tile_max_pos_npu[t0:t1],
                plan.tile_seq_npu[t0:t1],
                tile_topk[t0:t1],
                k_sp,
                v_sp,
            )
            spans_c = plan.sparse_spans[t0:t1]
            q_lens_c = [cnt for _, cnt in spans_c]
            kv_lens_c = plan.sparse_kv_lens[t0:t1]
            r_beg = spans_c[0][0]
            all_contiguous_full_prefix = all(
                spans_c[j][0] == r_beg + j * tm and (j == b_c - 1 or spans_c[j][1] == tm)
                for j in range(b_c)
            )
            if all_contiguous_full_prefix and q_lens_c[-1] == tm:
                r_end = r_beg + b_c * tm
                q_4d = q[r_beg:r_end].view(b_c, tm, num_heads, 256)
                attn_c, _ = torch_npu.npu_fused_infer_attention_score(
                    q_4d,
                    k_sp,
                    v_sp,
                    num_heads=num_heads,
                    num_key_value_heads=1,
                    input_layout="BSND",
                    scale=sm_scale,
                    actual_seq_lengths=q_lens_c,
                    actual_seq_lengths_kv=kv_lens_c,
                    atten_mask=atten_mask,
                    sparse_mode=3,
                )
                ops.qsa_sigmoid_gate_mul(
                    attn_c.view(-1, num_heads, 256), gate[r_beg:r_end], out[r_beg:r_end]
                )
            elif all_contiguous_full_prefix and b_c > 1:
                total_c = (b_c - 1) * tm + q_lens_c[-1]
                r_end = r_beg + total_c
                if (
                    plan.q_pad_buf is None
                    or plan.q_pad_buf.shape[0] < b_c
                    or plan.q_pad_buf.shape[2] != num_heads
                ):
                    plan.q_pad_buf = torch.zeros(
                        (b_c, tm, num_heads, 256), dtype=q.dtype, device=device
                    )
                q_4d = plan.q_pad_buf[:b_c]
                q_4d.view(-1, num_heads, 256)[:total_c].copy_(q[r_beg:r_end])
                attn_c, _ = torch_npu.npu_fused_infer_attention_score(
                    q_4d,
                    k_sp,
                    v_sp,
                    num_heads=num_heads,
                    num_key_value_heads=1,
                    input_layout="BSND",
                    scale=sm_scale,
                    actual_seq_lengths=q_lens_c,
                    actual_seq_lengths_kv=kv_lens_c,
                    atten_mask=atten_mask,
                    sparse_mode=3,
                )
                ops.qsa_sigmoid_gate_mul(
                    attn_c.view(-1, num_heads, 256)[:total_c], gate[r_beg:r_end], out[r_beg:r_end]
                )
            elif b_c == 1:
                tb, cnt = spans_c[0]
                attn_c, _ = torch_npu.npu_fused_infer_attention_score(
                    q[tb : tb + cnt].unsqueeze(0),
                    k_sp,
                    v_sp,
                    num_heads=num_heads,
                    num_key_value_heads=1,
                    input_layout="BSND",
                    scale=sm_scale,
                    actual_seq_lengths=q_lens_c,
                    actual_seq_lengths_kv=kv_lens_c,
                    atten_mask=atten_mask,
                    sparse_mode=3,
                )
                ops.qsa_sigmoid_gate_mul(attn_c[0], gate[tb : tb + cnt], out[tb : tb + cnt])
            else:
                max_cnt = max(q_lens_c)
                q_4d = torch.zeros((b_c, max_cnt, num_heads, 256), dtype=q.dtype, device=device)
                for j, (tb, cnt) in enumerate(spans_c):
                    q_4d[j, :cnt].copy_(q[tb : tb + cnt])
                attn_c, _ = torch_npu.npu_fused_infer_attention_score(
                    q_4d,
                    k_sp,
                    v_sp,
                    num_heads=num_heads,
                    num_key_value_heads=1,
                    input_layout="BSND",
                    scale=sm_scale,
                    actual_seq_lengths=q_lens_c,
                    actual_seq_lengths_kv=kv_lens_c,
                    atten_mask=atten_mask,
                    sparse_mode=3,
                )
                for j, (tb, cnt) in enumerate(spans_c):
                    ops.qsa_sigmoid_gate_mul(
                        attn_c[j, :cnt], gate[tb : tb + cnt], out[tb : tb + cnt]
                    )

    return out


def choose_qsa_splitk(num_rows: int, max_kv_len: int, aiv_cores: int) -> int:
    """Choose Split-K factor for `qsa_paged_gqa_gated` to saturate AIV cores on low batch."""
    if num_rows <= 0 or num_rows > 16 or max_kv_len <= 128:
        return 1
    max_by_cores = max(1, aiv_cores // num_rows)
    max_by_pages = max(1, ((max_kv_len + 15) // 16) // 2)
    return min(max_by_cores, max_by_pages, 16)
