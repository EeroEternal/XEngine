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


from xengine_worker.kernels_ascend.dsv41_ascend_ops.ext_and_gemm import (
    _detect_soc_version,
    _get_e2m1_lut,
    _get_ue8m0_lut,
    get_ascend_ops_extension,
    get_npu_vector_core_num,
)
from xengine_worker.kernels_ascend.dsv41_ascend_ops.norm_and_mhc import (
    apply_rope_inplace,
)

def quant_scatter_fp8_kv_rows(
    kv_bf16: torch.Tensor,
    slots_i64: torch.Tensor,
    kv_arena_fp8: torch.Tensor,
    kv_arena_scale: torch.Tensor,
) -> None:
    """Quantize `[rows, dim]` BF16/FP32 KV rows to per-slot `float8_e4m3fn` + `float32` scale."""
    rows = int(kv_bf16.shape[0])
    if rows <= 0:
        return
    dim = int(kv_bf16.shape[-1])
    kv_f32 = kv_bf16.reshape(rows, dim).float()
    sc = (kv_f32.abs().amax(dim=-1) / 448.0).clamp_min(1.0e-12)
    q_fp8 = (kv_f32 / sc.unsqueeze(-1)).clamp(-448.0, 448.0).to(kv_arena_fp8.dtype)
    idx = slots_i64.to(torch.int64) if slots_i64.dtype != torch.int64 else slots_i64
    kv_arena_fp8.view(torch.uint8).view(-1, dim).index_copy_(0, idx, q_fp8.view(torch.uint8))
    kv_arena_scale.view(-1).index_copy_(0, idx, sc)


def _gather_kv_rows_bf16(
    kv_arena: torch.Tensor,
    flat_idx: torch.Tensor,
    *,
    kv_gather_buf: torch.Tensor | None = None,
    kv_arena_scale: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Gather `[total_k, dim]` rows from BF16 or per-slot-scaled `float8_e4m3fn` `kv_arena`."""
    dim = int(kv_arena.shape[-1])
    total_k = int(flat_idx.numel())
    is_fp8 = hasattr(torch, "float8_e4m3fn") and kv_arena.dtype == torch.float8_e4m3fn
    if is_fp8:
        if kv_arena_scale is None:
            raise ValueError("FP8 kv_arena requires kv_arena_scale")
        if kv_arena.device.type == "npu" and dim in (128, 256, 512) and out_dtype == torch.bfloat16:
            from xengine_worker.kernels_ascend.triton_mhc import (
                is_triton_mhc_available,
                triton_gather_dequant_fp8_kv,
            )

            if is_triton_mhc_available():
                if (
                    kv_gather_buf is not None
                    and kv_gather_buf.dtype == torch.bfloat16
                    and int(kv_gather_buf.shape[0]) >= total_k
                ):
                    kv_flat = kv_gather_buf[:total_k]
                else:
                    kv_flat = torch.empty(
                        (total_k, dim), dtype=torch.bfloat16, device=kv_arena.device
                    )
                return triton_gather_dequant_fp8_kv(kv_arena, kv_arena_scale, flat_idx, kv_flat)
        idx_i64 = flat_idx.to(torch.int64) if flat_idx.dtype != torch.int64 else flat_idx
        raw_u8 = kv_arena.view(torch.uint8).view(-1, dim).index_select(0, idx_i64)
        raw_fp8 = raw_u8.view(kv_arena.dtype).float()
        sc = kv_arena_scale.view(-1).index_select(0, idx_i64).unsqueeze(-1)
        deq = (raw_fp8 * sc).to(out_dtype)
        if (
            kv_gather_buf is not None
            and kv_gather_buf.dtype == out_dtype
            and int(kv_gather_buf.shape[0]) >= total_k
        ):
            kv_flat = kv_gather_buf[:total_k]
            kv_flat.copy_(deq)
            return kv_flat
        return deq

    kv_2d = kv_arena.view(-1, dim)
    idx_i64 = flat_idx.to(torch.int64) if flat_idx.dtype != torch.int64 else flat_idx
    if (
        kv_gather_buf is not None
        and kv_gather_buf.dtype == kv_2d.dtype
        and int(kv_gather_buf.shape[0]) >= total_k
    ):
        kv_flat = kv_gather_buf[:total_k]
        torch.index_select(kv_2d, 0, idx_i64, out=kv_flat)
        return kv_flat
    return kv_2d.index_select(0, idx_i64)


_FP8_SFA_BLOCK_BUCKETS: tuple[int, ...] = (64, 256, 384, 768, 1280)


def _compact_fp8_kv_for_sfa(
    kv_arena: torch.Tensor,
    kv_arena_scale: torch.Tensor,
    topk_idxs: torch.Tensor,
    *,
    kv_gather_buf: torch.Tensor | None = None,
    max_active_blocks_hint: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-sync static-bucketed 64-slot FP8 KV compaction into BF16 `TND` `[B*64, 1, D]`.

    Uses pure device-side `torch.topk(used_f16, k=u_bucket)` over fixed block buckets
    `(64, 256, 384, 768, 1280)` (`1280 * 64 == 81,920` rows) with zero host-device sync
    and zero variable-shape fallback: if `u_upper` exceeds the static bucket / gather-buffer
    ceiling, raises `ValueError` (callers route oversized batches through 128-row static
    gather BMM+Triton instead of triggering variable-shape CANN SFA compiles or dynamic allocs).
    """
    total_slots = int(kv_arena.shape[0])
    dim = int(kv_arena.shape[-1])
    rows, max_topk = int(topk_idxs.shape[0]), int(topk_idxs.shape[1])
    n_blks = max(1, (total_slots + 63) // 64)
    u_upper = n_blks if max_active_blocks_hint is None else max(1, int(max_active_blocks_hint))
    u_upper = min(u_upper, n_blks, max(1, rows * max_topk))
    max_bucket = _FP8_SFA_BLOCK_BUCKETS[-1]
    if kv_gather_buf is not None:
        max_bucket = min(max_bucket, int(kv_gather_buf.shape[0]) // 64)
    if u_upper > max_bucket:
        raise ValueError(
            f"FP8 SFA active-block upper bound {u_upper} exceeds static bucket ceiling {max_bucket}"
        )
    blk_flat = (topk_idxs >> 6).reshape(-1).to(torch.int64).clamp(min=0, max=n_blks - 1)
    used_dtype = torch.float16 if topk_idxs.device.type == "npu" else torch.float32
    used = torch.zeros((n_blks,), dtype=used_dtype, device=topk_idxs.device)
    used.index_fill_(0, blk_flat, 1.0)
    u_bucket = next(b for b in _FP8_SFA_BLOCK_BUCKETS if b >= u_upper)
    u_bucket = min(u_bucket, n_blks, max_bucket)
    _, sel_blks_i64 = torch.topk(used, k=u_bucket, largest=True, sorted=False)
    sel_blks_i64 = sel_blks_i64.to(torch.int64)
    remap = torch.zeros((n_blks,), dtype=torch.int32, device=topk_idxs.device)
    remap.index_copy_(
        0,
        sel_blks_i64,
        torch.arange(u_bucket, dtype=torch.int32, device=topk_idxs.device),
    )
    remapped_blk = remap.index_select(0, blk_flat).view(rows, max_topk)
    remapped_topk = ((remapped_blk << 6) | (topk_idxs & 63)).contiguous()
    offs_64 = torch.arange(64, dtype=torch.int64, device=topk_idxs.device)
    slot_ids = (
        (sel_blks_i64[:, None] * 64 + offs_64[None, :]).reshape(-1).clamp(max=total_slots - 1)
    )
    kv_flat = _gather_kv_rows_bf16(
        kv_arena,
        slot_ids,
        kv_gather_buf=kv_gather_buf,
        kv_arena_scale=kv_arena_scale,
        out_dtype=torch.bfloat16,
    )
    return kv_flat.view(u_bucket * 64, 1, dim), remapped_topk


def _sparse_mla_eager_npu(
    q: torch.Tensor,
    kv_arena: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor | None,
    *,
    out: torch.Tensor,
    sm_scale: float,
    kv_gather_buf: torch.Tensor | None = None,
    cos_sin: torch.Tensor | None = None,
    positions_i32: torch.Tensor | None = None,
    out_i8: torch.Tensor | None = None,
    out_sc: torch.Tensor | None = None,
    heads_per_group: int = 8,
    all_topk_valid: bool = False,
    kv_arena_scale: torch.Tensor | None = None,
    max_active_blocks_hint: int | None = None,
    kv_3d_pre: torch.Tensor | None = None,
    valid_i8_pre: torch.Tensor | None = None,
) -> tuple[torch.Tensor, bool]:
    """Exact AI-Core-safe pure-torch_npu reference for paged sparse MLA (`D=512`)."""
    rows, hq, dim = q.shape
    if kv_3d_pre is not None and valid_i8_pre is not None:
        max_topk = int(kv_3d_pre.shape[1])
        if (
            q.device.type == "npu"
            and get_ascend_ops_extension() is None
            and _detect_soc_version().startswith("Ascend950")
            and 1 <= rows <= 128
            and 0 < max_topk <= 768
            and dim == 512
            and q.dtype == torch.bfloat16
            and out.dtype == torch.bfloat16
            and kv_3d_pre.dtype == torch.bfloat16
            and out.is_contiguous()
        ):
            from xengine_worker.kernels_ascend.triton_mhc import (
                is_triton_mhc_available,
                triton_attn_sink_softmax_bf16,
                triton_inv_rope_64_inplace,
            )

            if is_triton_mhc_available():
                scores_bf16 = torch.bmm(q, kv_3d_pre.transpose(1, 2))
                triton_attn_sink_softmax_bf16(
                    scores_bf16,
                    valid_i8_pre,
                    attn_sink,
                    sm_scale=sm_scale,
                )
                torch.bmm(scores_bf16, kv_3d_pre, out=out)
                if cos_sin is not None and positions_i32 is not None:
                    triton_inv_rope_64_inplace(out, cos_sin, positions_i32)
                    return out, True
                return out, False
        scores_f = torch.bmm(q.float(), kv_3d_pre.float().transpose(1, 2)) * sm_scale
        valid_b = valid_i8_pre.view(rows, 1, max_topk) != 0
        scores_f = scores_f.masked_fill(~valid_b, -1.0e30)
        sink_f = attn_sink.float().view(1, hq, 1)
        m_f = torch.maximum(scores_f.amax(dim=-1, keepdim=True), sink_f)
        p_f = torch.where(valid_b, torch.exp(scores_f - m_f), torch.zeros_like(scores_f))
        d_f = p_f.sum(dim=-1, keepdim=True) + torch.exp(sink_f - m_f)
        probs_f = p_f / d_f.clamp(min=1.0e-30)
        if q.device.type == "npu":
            attn_out = torch.bmm(probs_f.to(q.dtype), kv_3d_pre.to(q.dtype))
        else:
            attn_out = torch.bmm(probs_f, kv_3d_pre.float()).to(q.dtype)
        out.copy_(attn_out)
        return out, False
    assert topk_idxs is not None
    max_topk = topk_idxs.shape[1]
    kv_2d = kv_arena.view(-1, dim)
    is_fp8_kv = hasattr(torch, "float8_e4m3fn") and kv_arena.dtype == torch.float8_e4m3fn

    n_arena_blks = max(1, (int(kv_2d.shape[0]) + 63) // 64)
    fp8_eff_blks_ub = (
        min(
            n_arena_blks if max_active_blocks_hint is None else max(1, int(max_active_blocks_hint)),
            n_arena_blks,
            max(1, rows * max_topk),
        )
        if is_fp8_kv
        else 0
    )
    sfa_static_blk_cap = _FP8_SFA_BLOCK_BUCKETS[-1]
    if kv_gather_buf is not None:
        sfa_static_blk_cap = min(sfa_static_blk_cap, int(kv_gather_buf.shape[0]) // 64)

    # Gather-free native CANN 9.2+ `npu_sparse_flash_attention` fast path on Ascend 950PR
    # for full eager prefill chunks (`rows >= 1024` and multiple of 512, avoiding per-shape
    # ACLNN tiling compiles on odd tail chunks) when all `topk_idxs` are known valid (`>= 0`).
    # On FP8 KV, skip SFA cleanly whenever `fp8_eff_blks_ub > sfa_static_blk_cap` so execution
    # routes through 128-row static-buffer BMM+Triton with zero variable-shape tiling compiles.
    if (
        all_topk_valid
        and q.device.type == "npu"
        and rows >= 1024
        and (rows % 512) == 0
        and dim == 512
        and q.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16
        and (
            kv_arena.dtype == torch.bfloat16
            or (is_fp8_kv and kv_arena_scale is not None and fp8_eff_blks_ub <= sfa_static_blk_cap)
        )
        and _detect_soc_version().startswith("Ascend950")
    ):
        import torch_npu

        if hasattr(torch_npu, "npu_sparse_flash_attention"):
            if is_fp8_kv and kv_arena_scale is not None:
                kv_tnd, sfa_topk = _compact_fp8_kv_for_sfa(
                    kv_arena,
                    kv_arena_scale,
                    topk_idxs,
                    kv_gather_buf=kv_gather_buf,
                    max_active_blocks_hint=max_active_blocks_hint,
                )
            else:
                kv_tnd = kv_2d.unsqueeze(1)
                sfa_topk = topk_idxs.contiguous()
            act_q = torch.tensor([rows], dtype=torch.int32, device=q.device)
            act_kv = torch.tensor([int(kv_tnd.shape[0])], dtype=torch.int32, device=q.device)
            sfa_out, s_max, s_sum = torch_npu.npu_sparse_flash_attention(
                query=q.contiguous(),
                key=kv_tnd,
                value=kv_tnd,
                sparse_indices=sfa_topk.unsqueeze(1),
                scale_value=sm_scale,
                sparse_block_size=1,
                actual_seq_lengths_query=act_q,
                actual_seq_lengths_kv=act_kv,
                layout_query="TND",
                layout_kv="TND",
                sparse_mode=0,
                attention_mode=2,
                return_softmax_lse=True,
            )
            lse_2d = (s_max + torch.log(s_sum.clamp(min=1.0e-30))).squeeze(0).contiguous()
            if out.is_contiguous() and attn_sink.is_contiguous():
                from xengine_worker.kernels_ascend.triton_mhc import (
                    is_triton_mhc_available,
                    triton_mla_sink_inv_rope_64,
                )

                if is_triton_mhc_available():
                    has_any_u8 = torch.ones((rows,), dtype=torch.int8, device=q.device)
                    triton_mla_sink_inv_rope_64(
                        sfa_out,
                        lse_2d,
                        attn_sink,
                        has_any_u8,
                        out,
                        width=1,
                        cos_sin=cos_sin,
                        positions_i32=positions_i32,
                    )
                    return out, (cos_sin is not None and positions_i32 is not None)
            sink_scale = torch.sigmoid(lse_2d.float() - attn_sink.float().unsqueeze(0))
            out.copy_((sfa_out.float() * sink_scale.unsqueeze(-1)).to(q.dtype))
            return out, False

    # Cap peak temporary KV gather memory during eager prefill tail chunks to <= 81,920 rows
    # (`128 * 640`), fitting inside static `_mla_gather_kv_buf` and hitting the BMM+Triton path.
    # When `kv_arena` is FP8, pre-compact unique 64-slot active blocks into BF16 once per chunk
    # (e.g. 4,096 unique rows on Chunk 0 instead of 16 x 81,920 = 1,310,720 redundant FP8 dequants).
    if q.device.type == "npu" and rows > 128 and rows * max_topk > 81920:
        sub_kv_arena = kv_arena
        sub_kv_scale = kv_arena_scale
        sub_topk = topk_idxs
        if (
            is_fp8_kv
            and kv_arena_scale is not None
            and dim == 512
            and q.dtype == torch.bfloat16
            and fp8_eff_blks_ub <= _FP8_SFA_BLOCK_BUCKETS[-1]
        ):
            valid_mask = topk_idxs >= 0
            safe_for_compact = torch.where(valid_mask, topk_idxs, torch.zeros_like(topk_idxs))
            kv_comp_tnd, remapped_valid = _compact_fp8_kv_for_sfa(
                kv_arena,
                kv_arena_scale,
                safe_for_compact,
                kv_gather_buf=None,
                max_active_blocks_hint=max_active_blocks_hint,
            )
            sub_kv_arena = kv_comp_tnd.squeeze(1)
            sub_kv_scale = None
            sub_topk = torch.where(valid_mask, remapped_valid, topk_idxs)
        all_inv_done = True
        for r0 in range(0, rows, 128):
            r1 = min(rows, r0 + 128)
            _, done_c = _sparse_mla_eager_npu(
                q[r0:r1],
                sub_kv_arena,
                attn_sink,
                sub_topk[r0:r1],
                out=out[r0:r1],
                sm_scale=sm_scale,
                kv_gather_buf=kv_gather_buf,
                cos_sin=cos_sin,
                positions_i32=positions_i32[r0:r1] if positions_i32 is not None else None,
                out_i8=out_i8[:, r0:r1, :] if out_i8 is not None else None,
                out_sc=out_sc[:, r0:r1] if out_sc is not None else None,
                heads_per_group=heads_per_group,
                kv_arena_scale=sub_kv_scale,
            )
            all_inv_done = all_inv_done and done_c
        return out, all_inv_done

    valid = topk_idxs >= 0
    safe_idx = torch.where(valid, topk_idxs, torch.zeros_like(topk_idxs)).to(torch.int64)
    if q.device.type == "npu":
        import torch_npu

        ext = get_ascend_ops_extension()
        if (
            ext is None
            and _detect_soc_version().startswith("Ascend950")
            and 1 <= rows <= 128
            and 0 < max_topk <= 768
            and dim == 512
            and q.dtype == torch.bfloat16
            and out.dtype == torch.bfloat16
            and (kv_arena.dtype == torch.bfloat16 or (is_fp8_kv and kv_arena_scale is not None))
            and out.is_contiguous()
        ):
            from xengine_worker.kernels_ascend.triton_mhc import (
                is_triton_mhc_available,
                triton_attn_sink_softmax_bf16,
                triton_inv_rope_64_inplace,
            )

            if is_triton_mhc_available():
                flat_idx = safe_idx.reshape(-1)
                kv_flat = _gather_kv_rows_bf16(
                    kv_arena,
                    flat_idx,
                    kv_gather_buf=kv_gather_buf,
                    kv_arena_scale=kv_arena_scale,
                    out_dtype=torch.bfloat16,
                )
                kv_3d = kv_flat.view(rows, max_topk, dim)
                scores_bf16 = torch.bmm(q, kv_3d.transpose(1, 2))
                triton_attn_sink_softmax_bf16(
                    scores_bf16,
                    valid.unsqueeze(1),
                    attn_sink,
                    sm_scale=sm_scale,
                )
                torch.bmm(scores_bf16, kv_3d, out=out)
                if cos_sin is not None and positions_i32 is not None:
                    triton_inv_rope_64_inplace(out, cos_sin, positions_i32)
                    return out, True
                return out, False

        if hasattr(torch_npu, "npu_fused_infer_attention_score"):
            flat_idx = safe_idx.reshape(-1)
            kv_flat = _gather_kv_rows_bf16(
                kv_arena,
                flat_idx,
                kv_gather_buf=kv_gather_buf,
                kv_arena_scale=kv_arena_scale,
                out_dtype=q.dtype,
            )
            kv = kv_flat.view(rows, max_topk, 1, dim)
            has_any = valid.any(dim=-1, keepdim=True)
            mask_bool = ~valid
            mask_bool[:, 0] = mask_bool[:, 0] & has_any.squeeze(-1)
            attn_mask = mask_bool.view(rows, 1, 1, max_topk)
            ao, lse = torch_npu.npu_fused_infer_attention_score(
                q.unsqueeze(1),
                kv,
                kv,
                atten_mask=attn_mask,
                num_heads=hq,
                num_key_value_heads=1,
                input_layout="BSND",
                scale=sm_scale,
                softmax_lse_flag=True,
            )
            if cos_sin is not None and positions_i32 is not None and dim == 512 and hq <= 16:
                if ext is not None:
                    if (
                        out_i8 is not None
                        and out_sc is not None
                        and 0 < heads_per_group <= 8
                        and (hq % heads_per_group) == 0
                        and ext.has_mla_sink_inv_rope_quant()
                    ):
                        ext.mla_sink_inv_rope_quant(
                            ao,
                            lse,
                            attn_sink,
                            has_any.squeeze(-1),
                            cos_sin,
                            positions_i32,
                            out_i8,
                            out_sc,
                            num_rows=rows,
                            num_heads=hq,
                            width=1,
                            heads_per_group=heads_per_group,
                        )
                        return out, True
                    ext.mla_sink_inv_rope(
                        ao,
                        lse,
                        attn_sink,
                        has_any.squeeze(-1),
                        cos_sin,
                        positions_i32,
                        out,
                        width=1,
                    )
                    return out, True
            if (
                ao.dtype == torch.bfloat16
                and out.dtype == torch.bfloat16
                and dim == 512
                and ao.is_contiguous()
                and lse.is_contiguous()
                and out.is_contiguous()
                and attn_sink.is_contiguous()
            ):
                from xengine_worker.kernels_ascend.triton_mhc import (
                    is_triton_mhc_available,
                    triton_mla_sink_inv_rope_64,
                )

                if is_triton_mhc_available():
                    has_any_u8 = has_any.squeeze(-1).contiguous().to(torch.int8)
                    triton_mla_sink_inv_rope_64(
                        ao,
                        lse,
                        attn_sink,
                        has_any_u8,
                        out,
                        width=1,
                        cos_sin=cos_sin,
                        positions_i32=positions_i32,
                    )
                    return out, (cos_sin is not None and positions_i32 is not None)
            lse_2d = lse.squeeze(-1).squeeze(-1).float()
            sink_scale = torch.sigmoid(lse_2d - attn_sink.float().unsqueeze(0))
            sink_scale = torch.where(has_any, sink_scale, torch.zeros_like(sink_scale))
            out.copy_((ao.squeeze(1).float() * sink_scale.unsqueeze(-1)).to(q.dtype))
            return out, False

    # Gather [rows, max_topk, dim] BF16 and run QK^T & PV on 376 TFLOPS BF16 Cube
    # while keeping softmax + attn_sink log-sum-exp in strict FP32.
    kv = _gather_kv_rows_bf16(
        kv_arena,
        safe_idx.reshape(-1),
        kv_gather_buf=kv_gather_buf,
        kv_arena_scale=kv_arena_scale,
        out_dtype=q.dtype,
    ).view(rows, max_topk, dim)

    if q.device.type == "npu":
        scores = torch.bmm(q, kv.transpose(1, 2)).float() * sm_scale
    else:
        scores = torch.bmm(q.float(), kv.float().transpose(1, 2)) * sm_scale
    scores = scores.masked_fill(~valid.unsqueeze(1), -1.0e30)

    # Exact attn_sink log-sum-exp normalization in FP32
    sink = attn_sink.float().view(1, hq, 1)
    m = torch.maximum(scores.amax(dim=-1, keepdim=True), sink)
    probs = torch.exp(scores - m)
    probs = torch.where(valid.unsqueeze(1), probs, torch.zeros_like(probs))
    denom = probs.sum(dim=-1, keepdim=True) + torch.exp(sink - m)
    probs = probs / denom.clamp(min=1.0e-30)

    if q.device.type == "npu":
        attn_out = torch.bmm(probs.to(q.dtype), kv)
    else:
        attn_out = torch.bmm(probs, kv.float()).to(q.dtype)
    out.copy_(attn_out)
    return out, False


def _should_use_bmm_sink_softmax(
    *,
    num_seqs: int,
    width: int,
    hq: int,
    k_seq: int,
    want_quant: bool = False,
    aiv_cores: int | None = None,
) -> bool:
    """Return True when BMM + AscendC `attn_sink_softmax_bf16` beats FIA on 910C."""
    if hq > 16 or not (0 < k_seq <= 640):
        return False
    bwh = num_seqs * width * hq
    if aiv_cores is not None and aiv_cores >= 48:
        # Measured on 24-AIC / 48-AIV Ascend910_9392: BMM + attn_sink_softmax_bf16 beats
        # FIA by 15-28 us/layer across verify b1..b32 (DP2/DP4) and 42-44 us/layer on w=256 prefill.
        if width < 32:
            return bwh * k_seq <= 550_000
        return num_seqs <= 8 and bwh <= 16384
    if width < 32:
        # Measured on 40-AIV Ascend910_9362: BMM + attn_sink_softmax_bf16 beats FIA
        # up through DP=4 verify:b16 (B=16, W=3, Hq=16, K=255 -> 195,840, -11 us/layer),
        # while B>16 (DP=2 verify:b32 & draft:b32) is 13.5-18 us/layer faster on FIA.
        return num_seqs <= 16 and bwh * k_seq <= 220_000
    # Prefill crossover measured on 910C (where SWA+MLA k_seq is 255..383):
    # - BF16 (`rope_inplace`, zero full-D quant overhead): BMM wins up to bwh <= 6144
    #   (covers TP=8 prefill:b1..b6, saving 1.0-2.9 ms/step vs FIA; b8 routes to FIA).
    # - W8A8 (`inv_rope_quant` vs `mla_sink_inv_rope_quant`): BMM+quant wins for bwh <= 4096
    #   (TP=4 prefill:b1/b2 & mixed:*:p1, saving 2-5.7 ms/step), while b3/b4 (6144/8192)
    #   route to FIA+quant (saving 7.9-15.1 ms/step).
    return bwh <= (4096 if want_quant else 6144)


def mix_seq_shared_mla_ws_bytes(num_seqs: int, k_seq: int, *, n_aic: int | None = None) -> int:
    """Minimum 512B-aligned workspace size in bytes for `dsv41_mix_seq_shared_mla`."""
    k_pad = ((int(k_seq) + 63) // 64) * 64
    if n_aic is None:
        vec_cores = get_npu_vector_core_num()
        n_aic = max(24, (vec_cores // 2) if vec_cores is not None else 24)
    kv_nz_bytes = ((int(num_seqs) * k_pad * 512 * 2 + 511) // 512) * 512
    scores_slot = ((64 * k_pad * 4 + 511) // 512) * 512
    probs_slot = ((64 * k_pad * 2 + 511) // 512) * 512
    return kv_nz_bytes + int(n_aic) * 2 * (scores_slot + probs_slot)


def mix_sparse_prefill_mla_ws_bytes(
    num_heads: int, k_topk: int, *, n_aic: int | None = None
) -> int:
    """Minimum 512B-aligned workspace size in bytes for `dsv41_mix_sparse_prefill_mla`."""
    k_pad = ((int(k_topk) + 63) // 64) * 64
    if n_aic is None:
        vec_cores = get_npu_vector_core_num()
        n_aic = max(24, (vec_cores // 2) if vec_cores is not None else 24)
    kv_slot = ((k_pad * 512 * 2 + 511) // 512) * 512
    mask_slot = (((k_pad * 2 + 16) * 4 + 511) // 512) * 512
    scores_slot = ((int(num_heads) * k_pad * 4 + 511) // 512) * 512
    probs_slot = ((int(num_heads) * k_pad * 2 + 511) // 512) * 512
    return int(n_aic) * (3 * (kv_slot + mask_slot) + 2 * (scores_slot + probs_slot))


def sparse_mla_seq_shared_npu(
    q: torch.Tensor,
    kv_arena: torch.Tensor,
    attn_sink: torch.Tensor,
    seq_slots_i32: torch.Tensor | None,
    valid_3d: torch.Tensor,
    *,
    out: torch.Tensor,
    sm_scale: float,
    kv_gather_buf: torch.Tensor | None = None,
    cos_sin: torch.Tensor | None = None,
    positions_i32: torch.Tensor | None = None,
    attn_mask_pre: torch.Tensor | None = None,
    has_any_pre: torch.Tensor | None = None,
    kv_seq_pre: torch.Tensor | None = None,
    attn_mask_add_pre: torch.Tensor | None = None,
    cos_step: torch.Tensor | None = None,
    neg_sin_step: torch.Tensor | None = None,
    out_i8: torch.Tensor | None = None,
    out_sc: torch.Tensor | None = None,
    heads_per_group: int = 8,
    mix_ws_buf: torch.Tensor | None = None,
    swa_rel_i32: torch.Tensor | None = None,
    mla_slots_i32: torch.Tensor | None = None,
    layer_swa_base: int = 0,
    use_mix_mla: bool = False,
    fuse_q_rope: bool = False,
    kv_arena_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, bool]:
    """Sequence-shared paged sparse MLA for uniform speculative verify (`S_q = W > 1`).

    When `use_mix_mla=True` and `mix_ws_buf` is provided (`K_seq <= 640`, `Hq <= 16`,
    `D == 512`), dispatches the single-kernel `KERNEL_TYPE_MIX_AIC_1_2` fused
    `dsv41_mix_seq_shared_mla` (KV gather + ND->NZ + QK Cube + vectorized attn_sink
    softmax + PV Cube + fused InvRoPE). Otherwise falls back to staged BMM + AscendC
    softmax or `npu_fused_infer_attention_score`.
    """
    import torch_npu

    num_seqs = int(valid_3d.shape[0])
    width = int(valid_3d.shape[1])
    k_seq = int(valid_3d.shape[2])
    rows, hq, dim = q.shape

    ext = get_ascend_ops_extension()
    want_quant = (
        out_i8 is not None
        and out_sc is not None
        and cos_sin is not None
        and positions_i32 is not None
        and dim == 512
        and hq <= 16
        and 0 < heads_per_group <= 8
        and (hq % heads_per_group) == 0
        and ext is not None
        and ext.has_mla_sink_inv_rope_quant()
        and ext.has_inv_rope_quant()
    )
    if (
        use_mix_mla
        and mix_ws_buf is not None
        and ext is not None
        and ext.has_mix_seq_shared_mla()
        and dim == 512
        and 0 < hq <= 16
        and 0 < k_seq <= 640
        and q.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16
        and kv_arena.dtype == torch.bfloat16
        and valid_3d.dtype == torch.bool
        and (int(mix_ws_buf.numel()) * int(mix_ws_buf.element_size()))
        >= mix_seq_shared_mla_ws_bytes(num_seqs, k_seq)
    ):
        if swa_rel_i32 is not None:
            kv_src = kv_arena
            w_ext = int(swa_rel_i32.shape[-1])
            c_mla = int(mla_slots_i32.shape[-1]) if mla_slots_i32 is not None else 0
            swa_arg: torch.Tensor | None = swa_rel_i32
            mla_arg: torch.Tensor | None = mla_slots_i32
            swa_base_arg = int(layer_swa_base)
        elif kv_seq_pre is not None:
            kv_src = kv_seq_pre
            w_ext = k_seq
            c_mla = 0
            swa_arg = None
            mla_arg = None
            swa_base_arg = 0
        else:
            assert seq_slots_i32 is not None
            kv_src = kv_arena
            w_ext = k_seq
            c_mla = 0
            swa_arg = seq_slots_i32
            mla_arg = None
            swa_base_arg = 0
        fuse_rope = (not want_quant) and (cos_sin is not None) and (positions_i32 is not None)
        q_rope_mode = 0
        if (
            fuse_q_rope
            and cos_sin is not None
            and positions_i32 is not None
            and ext.has_mix_seq_shared_mla_v2()
        ):
            q_rope_mode = 1 if fuse_rope else 2
        elif fuse_q_rope and cos_sin is not None and positions_i32 is not None:
            apply_rope_inplace(q, cos_sin, positions_i32, rope_dim=64, inverse=False)
        pass_cs_pos = fuse_rope or (q_rope_mode != 0)
        ext.mix_seq_shared_mla(
            q,
            kv_src,
            valid_3d,
            attn_sink,
            out,
            mix_ws_buf,
            num_seqs=num_seqs,
            width=width,
            num_heads=hq,
            w_ext=w_ext,
            c_mla=c_mla,
            swa_rel_i32=swa_arg,
            mla_slots_i32=mla_arg,
            layer_swa_base=swa_base_arg,
            sm_scale=sm_scale,
            cos_sin_f32=cos_sin if pass_cs_pos else None,
            positions_i32=positions_i32 if pass_cs_pos else None,
            apply_q_rope=q_rope_mode,
        )
        if (
            want_quant
            and out_i8 is not None
            and out_sc is not None
            and cos_sin is not None
            and positions_i32 is not None
        ):
            ext.inv_rope_quant(
                out, cos_sin, positions_i32, out_i8, out_sc, heads_per_group=heads_per_group
            )
            return out, True
        if fuse_rope:
            return out, True
        if cos_step is not None and neg_sin_step is not None:
            rot = torch_npu.npu_rotary_mul(
                out[..., -64:].unsqueeze(0),
                cos_step,
                neg_sin_step,
                rotary_mode="interleave",
            ).squeeze(0)
            out[..., -64:].copy_(rot)
            return out, True
        return out, False

    if fuse_q_rope and cos_sin is not None and positions_i32 is not None:
        apply_rope_inplace(q, cos_sin, positions_i32, rope_dim=64, inverse=False)

    if kv_seq_pre is not None:
        kv_seq = kv_seq_pre
    else:
        assert seq_slots_i32 is not None
        kv_flat = _gather_kv_rows_bf16(
            kv_arena,
            seq_slots_i32.reshape(-1),
            kv_gather_buf=kv_gather_buf,
            kv_arena_scale=kv_arena_scale,
            out_dtype=q.dtype,
        )
        kv_seq = kv_flat.view(num_seqs, k_seq, 1, dim)
    if (
        ext is not None
        and ext.has_attn_sink_softmax_bf16()
        and dim == 512
        and valid_3d.dtype == torch.bool
        and _should_use_bmm_sink_softmax(
            num_seqs=num_seqs,
            width=width,
            hq=hq,
            k_seq=k_seq,
            want_quant=want_quant,
            aiv_cores=get_npu_vector_core_num(),
        )
    ):
        kv_3d = kv_seq.squeeze(2)  # [B, K_seq, 512]
        q_2 = q.view(num_seqs, width * hq, dim)
        scores_bf16 = torch.bmm(q_2, kv_3d.transpose(1, 2))
        ext.attn_sink_softmax_bf16(
            scores_bf16,
            valid_3d.contiguous(),
            attn_sink.contiguous(),
            scores_bf16,
            bw=num_seqs * width,
            num_heads=hq,
            k_seq=k_seq,
            sm_scale=sm_scale,
        )
        out_3d = out.view(num_seqs, width * hq, dim)
        torch.bmm(scores_bf16, kv_3d, out=out_3d)
        if (
            want_quant
            and out_i8 is not None
            and out_sc is not None
            and cos_sin is not None
            and positions_i32 is not None
        ):
            ext.inv_rope_quant(
                out, cos_sin, positions_i32, out_i8, out_sc, heads_per_group=heads_per_group
            )
            return out, True
        if cos_sin is not None and positions_i32 is not None:
            ext.rope_inplace(out, cos_sin, positions_i32, inverse=True)
            return out, True
        if cos_step is not None and neg_sin_step is not None:
            rot = torch_npu.npu_rotary_mul(
                out[..., -64:].unsqueeze(0),
                cos_step,
                neg_sin_step,
                rotary_mode="interleave",
            ).squeeze(0)
            out[..., -64:].copy_(rot)
            return out, True
        return out, False

    if (
        (ext is None or not ext.has_attn_sink_softmax_bf16())
        and _detect_soc_version().startswith("Ascend950")
        and num_seqs >= 1
        and 1 <= width <= 256
        and 0 < k_seq <= 768
        and dim == 512
        and q.device.type == "npu"
        and q.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16
        and valid_3d.dtype == torch.bool
        and out.is_contiguous()
    ):
        from xengine_worker.kernels_ascend.triton_mhc import (
            is_triton_mhc_available,
            triton_attn_sink_softmax_bf16,
            triton_inv_rope_64_inplace,
        )

        if is_triton_mhc_available():
            kv_3d = kv_seq.squeeze(2)
            q_2 = q.view(num_seqs, width * hq, dim)
            scores_bf16 = torch.bmm(q_2, kv_3d.transpose(1, 2))
            triton_attn_sink_softmax_bf16(
                scores_bf16,
                valid_3d,
                attn_sink,
                sm_scale=sm_scale,
            )
            out_3d = out.view(num_seqs, width * hq, dim)
            torch.bmm(scores_bf16, kv_3d, out=out_3d)
            if cos_sin is not None and positions_i32 is not None:
                triton_inv_rope_64_inplace(out, cos_sin, positions_i32)
                return out, True
            if cos_step is not None and neg_sin_step is not None:
                rot = torch_npu.npu_rotary_mul(
                    out[..., -64:].unsqueeze(0),
                    cos_step,
                    neg_sin_step,
                    rotary_mode="interleave",
                ).squeeze(0)
                out[..., -64:].copy_(rot)
                return out, True
            return out, False

    if (
        (ext is None or not ext.has_attn_sink_softmax_bf16())
        and not _detect_soc_version().startswith("Ascend950")
        and width >= 32
        and num_seqs <= 4
        and k_seq <= 512
        and dim == 512
    ):
        kv_3d = kv_seq.squeeze(2)  # [B, K_seq, 512]
        q_2 = q.view(num_seqs, width * hq, dim)
        scores = torch.bmm(q_2, kv_3d.transpose(1, 2)).view(num_seqs, width, hq, k_seq).float()
        scores.mul_(sm_scale)
        if attn_mask_add_pre is not None:
            scores.add_(attn_mask_add_pre)
        else:
            scores.masked_fill_(~valid_3d.unsqueeze(2), -1.0e30)
        sink = attn_sink.float().view(1, 1, hq, 1)
        m = torch.maximum(scores.amax(dim=-1, keepdim=True), sink)
        probs = torch.exp(scores - m)
        denom = probs.sum(dim=-1, keepdim=True) + torch.exp(sink - m)
        probs = probs / denom.clamp(min=1.0e-30)
        attn_out = torch.bmm(probs.to(q.dtype).view(num_seqs, width * hq, k_seq), kv_3d)
        out.copy_(attn_out.view(rows, hq, dim))
        if cos_step is not None and neg_sin_step is not None:
            rot = torch_npu.npu_rotary_mul(
                out[..., -64:].unsqueeze(0),
                cos_step,
                neg_sin_step,
                rotary_mode="interleave",
            ).squeeze(0)
            out[..., -64:].copy_(rot)
            return out, True
        if cos_sin is not None and positions_i32 is not None:
            apply_rope_inplace(out, cos_sin, positions_i32, rope_dim=64, inverse=True)
            return out, True
        return out, False

    if attn_mask_pre is not None and has_any_pre is not None:
        has_any = has_any_pre
        attn_mask = attn_mask_pre
    else:
        has_any = valid_3d.any(dim=-1)  # [B, W]
        mask_bool = ~valid_3d  # [B, W, K_seq]
        mask_bool[:, :, 0] = mask_bool[:, :, 0] & has_any
        attn_mask = mask_bool.unsqueeze(1)  # [B, 1, W, K_seq]

    ao_seq, lse_seq = torch_npu.npu_fused_infer_attention_score(
        q.view(num_seqs, width, hq, dim),
        kv_seq,
        kv_seq,
        atten_mask=attn_mask,
        num_heads=hq,
        num_key_value_heads=1,
        input_layout="BSND",
        scale=sm_scale,
        softmax_lse_flag=True,
    )
    if cos_sin is not None and positions_i32 is not None and dim == 512 and hq <= 16:
        if ext is not None:
            if want_quant and out_i8 is not None and out_sc is not None:
                ext.mla_sink_inv_rope_quant(
                    ao_seq,
                    lse_seq,
                    attn_sink,
                    has_any.reshape(rows),
                    cos_sin,
                    positions_i32,
                    out_i8,
                    out_sc,
                    num_rows=rows,
                    num_heads=hq,
                    width=width,
                    heads_per_group=heads_per_group,
                )
                return out, True
            ext.mla_sink_inv_rope(
                ao_seq,
                lse_seq,
                attn_sink,
                has_any.reshape(rows),
                cos_sin,
                positions_i32,
                out,
                width=width,
            )
            return out, True
    if (
        ao_seq.device.type == "npu"
        and ao_seq.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16
        and dim == 512
        and ao_seq.is_contiguous()
        and lse_seq.is_contiguous()
        and out.is_contiguous()
        and attn_sink.is_contiguous()
    ):
        from xengine_worker.kernels_ascend.triton_mhc import (
            is_triton_mhc_available,
            triton_mla_sink_inv_rope_64,
        )

        if is_triton_mhc_available():
            has_any_u8 = has_any.reshape(rows).contiguous().to(torch.int8)
            triton_mla_sink_inv_rope_64(
                ao_seq,
                lse_seq,
                attn_sink,
                has_any_u8,
                out,
                width=width,
                cos_sin=cos_sin,
                positions_i32=positions_i32,
            )
            return out, (cos_sin is not None and positions_i32 is not None)
    lse_2d = lse_seq.squeeze(-1).transpose(1, 2).reshape(rows, hq).float()
    sink_scale = torch.sigmoid(lse_2d - attn_sink.float().unsqueeze(0))
    sink_scale = torch.where(has_any.reshape(rows, 1), sink_scale, torch.zeros_like(sink_scale))
    out.copy_((ao_seq.reshape(rows, hq, dim).float() * sink_scale.unsqueeze(-1)).to(q.dtype))
    return out, False


def sparse_mla_forward(
    q: torch.Tensor,
    kv_arena: torch.Tensor,
    attn_sink: torch.Tensor,
    topk_idxs: torch.Tensor | None,
    *,
    out: torch.Tensor,
    sm_scale: float,
    part_o: torch.Tensor | None = None,
    part_m: torch.Tensor | None = None,
    part_l: torch.Tensor | None = None,
    backend: str = "auto",
    kv_gather_buf: torch.Tensor | None = None,
    cos_sin: torch.Tensor | None = None,
    positions_i32: torch.Tensor | None = None,
    out_i8: torch.Tensor | None = None,
    out_sc: torch.Tensor | None = None,
    heads_per_group: int = 8,
    mix_ws_buf: torch.Tensor | None = None,
    use_mix_sparse: bool = False,
    swa_base_i32: torch.Tensor | None = None,
    layer_swa_base: int = 0,
    k_topk: int = 0,
    fuse_q_rope: bool = False,
    all_topk_valid: bool = False,
    kv_arena_scale: torch.Tensor | None = None,
    max_active_blocks_hint: int | None = None,
    kv_3d_pre: torch.Tensor | None = None,
    valid_i8_pre: torch.Tensor | None = None,
) -> torch.Tensor | tuple[torch.Tensor, bool]:
    """Paged sparse MLA (`q: [M, Hq, 512]`, `kv_arena: [S, 1, 512]`, `topk_idxs: [M, K]`).

    When `use_mix_sparse=True` and `mix_ws_buf` is provided (`0 < Hq <= 64`, `0 < K <= 640`,
    `D == 512`, BF16), dispatches the single-kernel `KERNEL_TYPE_MIX_AIC_1_2` persistent
    3-slot KV ring `dsv41_mix_sparse_prefill_mla`. Otherwise falls back to FIA or AIV AscendC.
    """
    rows, hq, dim = q.shape
    if kv_3d_pre is not None:
        max_topk = int(kv_3d_pre.shape[1])
    elif k_topk > 0:
        max_topk = int(k_topk)
    elif swa_base_i32 is not None:
        max_topk = int(swa_base_i32.shape[1]) + (
            int(topk_idxs.shape[1]) if topk_idxs is not None else 0
        )
    else:
        assert topk_idxs is not None
        max_topk = int(topk_idxs.shape[1])
    if (
        use_mix_sparse
        and mix_ws_buf is not None
        and q.device.type == "npu"
        and backend == "auto"
        and dim == 512
        and 0 < hq <= 64
        and 0 < max_topk <= 640
        and q.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16
        and kv_arena.dtype == torch.bfloat16
    ):
        ext_mix = get_ascend_ops_extension()
        if (
            ext_mix is not None
            and ext_mix.has_mix_sparse_prefill_mla()
            and (swa_base_i32 is None or ext_mix.has_mix_sparse_prefill_mla_v2())
            and (int(mix_ws_buf.numel()) * int(mix_ws_buf.element_size()))
            >= mix_sparse_prefill_mla_ws_bytes(hq, max_topk)
        ):
            want_quant = (
                out_i8 is not None
                and out_sc is not None
                and cos_sin is not None
                and positions_i32 is not None
                and hq <= 16
                and 0 < heads_per_group <= 8
                and (hq % heads_per_group) == 0
                and ext_mix.has_inv_rope_quant()
            )
            fuse_rope = (not want_quant) and (cos_sin is not None) and (positions_i32 is not None)
            q_rope_mode = 0
            if (
                fuse_q_rope
                and cos_sin is not None
                and positions_i32 is not None
                and ext_mix.has_mix_sparse_prefill_mla_v2()
            ):
                q_rope_mode = 1 if fuse_rope else 2
            elif fuse_q_rope and cos_sin is not None and positions_i32 is not None:
                apply_rope_inplace(q, cos_sin, positions_i32, rope_dim=64, inverse=False)
            pass_cs_pos = fuse_rope or (q_rope_mode != 0)
            ext_mix.mix_sparse_prefill_mla(
                q,
                kv_arena,
                topk_idxs,
                attn_sink,
                out,
                mix_ws_buf,
                sm_scale=sm_scale,
                cos_sin_f32=cos_sin if pass_cs_pos else None,
                positions_i32=positions_i32 if pass_cs_pos else None,
                swa_base_i32=swa_base_i32,
                layer_swa_base=layer_swa_base,
                k_topk=max_topk,
                apply_q_rope=q_rope_mode,
            )
            if (
                want_quant
                and out_i8 is not None
                and out_sc is not None
                and cos_sin is not None
                and positions_i32 is not None
            ):
                ext_mix.inv_rope_quant(
                    out, cos_sin, positions_i32, out_i8, out_sc, heads_per_group=heads_per_group
                )
                return out, True
            if cos_sin is not None and positions_i32 is not None:
                return out, fuse_rope
            return out
    if fuse_q_rope and cos_sin is not None and positions_i32 is not None:
        apply_rope_inplace(q, cos_sin, positions_i32, rope_dim=64, inverse=False)
    assert topk_idxs is not None or (kv_3d_pre is not None and valid_i8_pre is not None)

    # Cube FIA (`npu_fused_infer_attention_score`) is 2.9ms across 40 layers even at B=1
    # (vs 19-57ms for AIV vector AscendC kernel), so default `auto` uses FIA for all batch sizes.
    use_ascendc = (
        q.device.type == "npu"
        and backend == "ascendc"
        and kv_arena.dtype == torch.bfloat16
        and kv_3d_pre is None
    )
    ext = get_ascend_ops_extension() if use_ascendc else None
    if ext is None:
        res_out, inv_done = _sparse_mla_eager_npu(
            q,
            kv_arena,
            attn_sink,
            topk_idxs,
            out=out,
            sm_scale=sm_scale,
            kv_gather_buf=kv_gather_buf,
            cos_sin=cos_sin,
            positions_i32=positions_i32,
            out_i8=out_i8,
            out_sc=out_sc,
            heads_per_group=heads_per_group,
            all_topk_valid=all_topk_valid,
            kv_arena_scale=kv_arena_scale,
            max_active_blocks_hint=max_active_blocks_hint,
            kv_3d_pre=kv_3d_pre,
            valid_i8_pre=valid_i8_pre,
        )
        if cos_sin is not None and positions_i32 is not None:
            return res_out, inv_done
        return res_out
    assert topk_idxs is not None

    kv_2d = kv_arena.view(-1, 512)
    idx_i32 = topk_idxs.to(torch.int32) if topk_idxs.dtype != torch.int32 else topk_idxs

    # Choose 48-core Split-K for low-batch decode with large K
    use_splitk = (
        rows <= 16
        and max_topk >= 128
        and part_o is not None
        and part_m is not None
        and part_l is not None
    )
    if use_splitk:
        num_splits = min(48 // max(rows, 1), max_topk // 8, 48)
        num_splits = max(num_splits, 1)
    else:
        num_splits = 1

    if hq <= 8:
        if use_splitk and num_splits > 1:
            ext.sparse_mla_splitk(
                q, kv_2d, attn_sink, idx_i32, part_o, part_m, part_l, out, num_splits, sm_scale
            )
        else:
            ext.sparse_mla_fwd(q, kv_2d, attn_sink, idx_i32, out, sm_scale)
        return out

    # Support world_size < 8 (e.g., world_size=1 -> Hq=64) by slicing 8 heads per launch.
    for h0 in range(0, hq, 8):
        h1 = min(h0 + 8, hq)
        q_sl = q[:, h0:h1, :].contiguous()
        sink_sl = attn_sink[h0:h1].contiguous()
        o_sl = torch.empty_like(q_sl)
        if use_splitk and num_splits > 1:
            ext.sparse_mla_splitk(
                q_sl,
                kv_2d,
                sink_sl,
                idx_i32,
                part_o,
                part_m,
                part_l,
                o_sl,
                num_splits,
                sm_scale,
            )
        else:
            ext.sparse_mla_fwd(q_sl, kv_2d, sink_sl, idx_i32, o_sl, sm_scale)
        out[:, h0:h1, :].copy_(o_sl)
    return out


# ---------------------------------------------------------------------------
# MXFP4 (E2M1 + UE8M0) On-Device Dequantization & Sparse MoE
# ---------------------------------------------------------------------------


def dequant_mxfp4_to_bf16(
    packed_u8: torch.Tensor,
    scale_u8: torch.Tensor,
) -> torch.Tensor:
    """Dequantize MXFP4 `[..., K//2]` uint8 + UE8M0 `[..., K//32]` uint8 -> `[..., K]` BF16."""
    lut = _get_e2m1_lut(packed_u8.device)
    s_lut = _get_ue8m0_lut(packed_u8.device)
    lo = (packed_u8 & 0x0F).to(torch.int64)
    hi = ((packed_u8 >> 4) & 0x0F).to(torch.int64)
    # Interleave even/odd elements along last dim -> [..., K]
    vals = torch.stack((lut[lo], lut[hi]), dim=-1).flatten(-2)
    # UE8M0 scale: 2^(scale - 127) applied per group of 32 via LUT
    exp_f32 = s_lut[scale_u8.to(torch.int64)]
    out = vals.view(*scale_u8.shape, 32) * exp_f32.unsqueeze(-1)
    return out.flatten(-2).to(torch.bfloat16)


# ---------------------------------------------------------------------------
# Stateless Engram V2 4-Gram Lookup + E4M3FN/UE8M0 Dequant & Gated Residual
# ---------------------------------------------------------------------------
