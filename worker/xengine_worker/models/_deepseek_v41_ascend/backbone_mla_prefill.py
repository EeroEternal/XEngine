# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Prefill, idle-DP, and decode/verify MLA attention paths for DeepSeekV41AscendStepRunner."""

from __future__ import annotations

from typing import Any
import numpy as np
import torch
from xengine_worker.kernels_ascend import dsv41_ascend_ops as ascend_ops
from xengine_worker.models._deepseek_v41_ascend_weights import _AscendLayerWeights as _AscendLayerWeights

from xengine_worker.models._deepseek_v41_ascend.backbone_mla_shared import _DeepSeekV41BackboneMlaSharedMixin

class _DeepSeekV41BackboneMlaPrefillMixin(_DeepSeekV41BackboneMlaSharedMixin):
    def _forward_mla_prefill_and_decode(
        self,
        *,
        lw: _AscendLayerWeights,
        q: torch.Tensor,
        attn_o: torch.Tensor,
        attn_o_i8: torch.Tensor | None,
        attn_o_sc: torch.Tensor | None,
        rows: int,
        eff_num_seqs: int,
        pos_i32: torch.Tensor,
        pos_np: np.ndarray | None,
        q_pos_t: torch.Tensor | None,
        cos_sin: torch.Tensor,
        cos_step: torch.Tensor | None,
        neg_sin_step: torch.Tensor | None,
        defer_q_rope: bool,
        ext_attn: Any,
        attn_backend: str,
        _has_triton_mhc: bool,
        _is_idle_dp_prefill: bool,
        _all_topk_valid_prefill: bool,
        layer_swa_base: int,
        max_seq_len_bound: int,
        mla_topk_epoch: int,
        prefill_active_end: int,
        prefill_seq_specs: list[Any] | None,
        prefill_cr_cache: dict[Any, Any],
        pf_mla_safe_cache: dict[Any, Any],
        live_mixed_mla_keys: dict[Any, Any],
        live_mla_buf_key: tuple[Any, ...] | None,
        base_swa_topk: torch.Tensor | None,
        base_swa_win_slots: torch.Tensor | None,
        phys_swa_p: torch.Tensor | None,
        safe_wp: torch.Tensor | None,
        seq_ids_2d: torch.Tensor | None,
        valid_swa: torch.Tensor | None,
        valid_win: torch.Tensor | None,
        win_p: torch.Tensor | None,
        minus_one_i32_scalar: torch.Tensor,
        zero_i32_scalar: torch.Tensor,
    ) -> tuple[bool, tuple[Any, ...] | None]:
        ran_seq_shared = False
        inv_rope_done = False
        if not ran_seq_shared and prefill_seq_specs is not None:
            cr_l = lw.compress_ratio if self.has_mla_compressor else 0
            cached_pf = prefill_cr_cache.get(cr_l)
            if cached_pf is None:
                if cr_l == 0:
                    can_prefill_shared = True
                    eff_max_c_l = 0
                    lat_pp_l = 1
                else:
                    lat_pp_l = 128 // cr_l
                    max_c_l = max_seq_len_bound // cr_l
                    pages_l = min(self.bt_width, (max_c_l + lat_pp_l - 1) // lat_pp_l)
                    eff_max_c_l = min(max_c_l, pages_l * lat_pp_l)
                    can_prefill_shared = eff_max_c_l <= self.index_topk
                if (
                    can_prefill_shared
                    and self._mix_sparse_prefill_enabled
                    and prefill_seq_specs
                ):
                    pf_max_k = (
                        max(int(sp[3].shape[1]) for sp in prefill_seq_specs) + eff_max_c_l
                    )
                    if pf_max_k > 640:
                        can_prefill_shared = False
                _can_950_pf_batched = bool(
                    can_prefill_shared
                    and not self._mix_mla_enabled
                    and ext_attn is None
                    and _has_triton_mhc
                    and self.device.type == "npu"
                    and self._mla_gather_kv_buf is not None
                    and int(self.kv_arena.shape[-1]) == 512
                    and (
                        self.kv_arena.dtype == torch.bfloat16
                        or (self._kv_fp8_enabled and self.kv_arena_scale is not None)
                    )
                    and self._mla_gather_kv_buf.dtype == torch.bfloat16
                    and self.kv_arena.storage_offset() == 0
                    and self._mla_gather_kv_buf.storage_offset() == 0
                    and ascend_ops._detect_soc_version().startswith("Ascend950")
                )
                pf_entries: list[
                    tuple[
                        int,
                        int,
                        torch.Tensor,
                        torch.Tensor,
                        torch.Tensor,
                        torch.Tensor | None,
                        torch.Tensor | None,
                        torch.Tensor,
                        torch.Tensor | None,
                        torch.Tensor | None,
                    ]
                ] = []
                if can_prefill_shared:
                    # Sub-tile long contiguous sequences (`q_len > pf_tile_w`, e.g. 2048-token
                    # prefill chunks across all 20 SWA-128 `cr_l==0` layers and short-context
                    # `cr_l in (2,4)` chunks) into `w=256` (`eff_max_c_l <= 384`, `k_tot <= 767`)
                    # or `w=128` (`384 < eff_max_c_l <= 512`, `k_tot <= 767`) query tiles so
                    # 950PR BatchedBMM + 56-AIV Triton sink-softmax + InvRoPE runs instead of
                    # `[1, 2048, 2175+]` dense-mask FIA (`5.68x` fewer SWA QK/PV FLOPs).
                    pf_tile_w = 256 if eff_max_c_l <= 384 else 128
                    c_offs_l = self._comp_arange_npu[:eff_max_c_l] if eff_max_c_l > 0 else None
                    c_i64_l = c_offs_l.to(torch.int64) if c_offs_l is not None else None
                    for (
                        s_i,
                        s_beg,
                        s_end,
                        swa_base_2d,
                        swa_valid_2d,
                        swa_valid_3d_s,
                        q_pos_t,
                    ) in prefill_seq_specs:
                        swa_rel_full = torch.where(
                            swa_valid_2d, swa_base_2d, minus_one_i32_scalar
                        )
                        if eff_max_c_l > 0 and c_offs_l is not None and c_i64_l is not None:
                            seq_phys_mla = self._remap_mla_pages_npu(
                                ascend_ops.gather_bt_2d(
                                    self.mla_bt_npu, s_i, c_i64_l // lat_pp_l
                                )
                            )
                            seq_mla_rel = (
                                seq_phys_mla * lat_pp_l + (c_i64_l % lat_pp_l).to(torch.int32)
                            ).unsqueeze(0)
                            seq_phys_mla_2d: torch.Tensor | None = seq_phys_mla.unsqueeze(0)
                            comp_lens_full = (q_pos_t + 1) // cr_l
                            seq_mla_valid_full: torch.Tensor | None = (
                                (c_offs_l[None, :] < comp_lens_full[:, None])
                                & (seq_phys_mla[None, :] > 0)
                            ).unsqueeze(0)
                        else:
                            seq_phys_mla_2d = None
                            seq_mla_rel = None
                            seq_mla_valid_full = None

                        seq_q_len = s_end - s_beg
                        if _can_950_pf_batched and pos_np is not None and seq_q_len > pf_tile_w:
                            seq_p_beg = int(pos_np[s_beg])
                            seq_swa_lo = max(0, seq_p_beg - 127)
                            for loc0 in range(0, seq_q_len, pf_tile_w):
                                loc1 = min(seq_q_len, loc0 + pf_tile_w)
                                p_sub_beg = seq_p_beg + loc0
                                p_sub_end = seq_p_beg + loc1 - 1
                                k_c0 = max(0, p_sub_beg - 127) - seq_swa_lo
                                k_c1 = (p_sub_end - seq_swa_lo) + 1
                                swa_b_sub = swa_base_2d[:, k_c0:k_c1]
                                swa_v_sub = swa_valid_2d[:, k_c0:k_c1]
                                swa_r_sub = swa_rel_full[:, k_c0:k_c1]
                                swa_v3_sub = swa_valid_3d_s[:, loc0:loc1, k_c0:k_c1]
                                if seq_mla_valid_full is not None:
                                    all_v_sub = torch.cat(
                                        (swa_v3_sub, seq_mla_valid_full[:, loc0:loc1, :]),
                                        dim=-1,
                                    )
                                else:
                                    all_v_sub = swa_v3_sub
                                pf_entries.append(
                                    (
                                        s_beg + loc0,
                                        s_beg + loc1,
                                        swa_b_sub,
                                        swa_v_sub,
                                        swa_r_sub,
                                        seq_phys_mla_2d,
                                        seq_mla_rel,
                                        all_v_sub,
                                        None,
                                        None,
                                    )
                                )
                        else:
                            if seq_mla_valid_full is not None:
                                seq_all_valid_s = torch.cat(
                                    (swa_valid_3d_s, seq_mla_valid_full), dim=-1
                                )
                            else:
                                seq_all_valid_s = swa_valid_3d_s
                            if _can_950_pf_batched:
                                mask_s_opt: torch.Tensor | None = None
                                has_any_opt: torch.Tensor | None = None
                            else:
                                has_any_s = seq_all_valid_s.any(dim=-1)
                                mask_b_s = ~seq_all_valid_s
                                mask_b_s[:, :, 0] = mask_b_s[:, :, 0] & has_any_s
                                mask_s_opt = mask_b_s.unsqueeze(1)
                                has_any_opt = has_any_s
                            pf_entries.append(
                                (
                                    s_beg,
                                    s_end,
                                    swa_base_2d,
                                    swa_valid_2d,
                                    swa_rel_full,
                                    seq_phys_mla_2d,
                                    seq_mla_rel,
                                    seq_all_valid_s,
                                    mask_s_opt,
                                    has_any_opt,
                                )
                            )
                pf_batched: (
                    tuple[
                        int,
                        int,
                        bool,
                        bool,
                        torch.Tensor,
                        torch.Tensor,
                        torch.Tensor,
                        torch.Tensor,
                        torch.Tensor | None,
                        torch.Tensor | None,
                        torch.Tensor,
                    ]
                    | None
                ) = None
                if (
                    _can_950_pf_batched
                    and len(pf_entries) >= 1
                    and self._mla_gather_kv_buf is not None
                ):
                    n_pf_b = len(pf_entries)
                    w_max_b = max(e[1] - e[0] for e in pf_entries)
                    k_swa_max_b = max(int(e[2].shape[1]) for e in pf_entries)
                    k_tot_b = k_swa_max_b + eff_max_c_l
                    if (
                        1 <= w_max_b <= 512
                        and 0 < k_tot_b <= 768
                        and n_pf_b * k_tot_b <= int(self._mla_gather_kv_buf.shape[0])
                    ):
                        q_pad_idx_b = torch.zeros(
                            (n_pf_b * w_max_b,), dtype=torch.int64, device=self.device
                        )
                        pad_src_parts: list[torch.Tensor] = []
                        valid_row_parts: list[torch.Tensor] = []
                        b_swa_rel = torch.full(
                            (n_pf_b, k_swa_max_b),
                            -1,
                            dtype=torch.int32,
                            device=self.device,
                        )
                        b_mla_phys = (
                            torch.zeros(
                                (n_pf_b, eff_max_c_l),
                                dtype=torch.int32,
                                device=self.device,
                            )
                            if eff_max_c_l > 0
                            else None
                        )
                        b_mla_rel = (
                            torch.zeros(
                                (n_pf_b, eff_max_c_l),
                                dtype=torch.int32,
                                device=self.device,
                            )
                            if eff_max_c_l > 0
                            else None
                        )
                        b_valid = torch.zeros(
                            (n_pf_b, w_max_b, k_tot_b),
                            dtype=torch.bool,
                            device=self.device,
                        )
                        is_prefix_contig = pf_entries[0][0] == 0
                        is_uniform_w = True
                        prev_se = 0
                        for idx_b, (
                            sb_b,
                            se_b,
                            swa_b2,
                            _swa_v2,
                            swa_r2,
                            mla_p2,
                            mla_r2,
                            all_v_s,
                            _mask_s,
                            _has_s,
                        ) in enumerate(pf_entries):
                            if idx_b > 0 and sb_b != prev_se:
                                is_prefix_contig = False
                            prev_se = se_b
                            ql_b = se_b - sb_b
                            if ql_b != w_max_b:
                                is_uniform_w = False
                            ks_b = int(swa_b2.shape[1])
                            r_ids = torch.arange(
                                sb_b, se_b, dtype=torch.int64, device=self.device
                            )
                            p_ids = torch.arange(
                                idx_b * w_max_b,
                                idx_b * w_max_b + ql_b,
                                dtype=torch.int64,
                                device=self.device,
                            )
                            q_pad_idx_b[idx_b * w_max_b : idx_b * w_max_b + ql_b] = r_ids
                            pad_src_parts.append(p_ids)
                            valid_row_parts.append(r_ids)
                            b_swa_rel[idx_b, :ks_b] = swa_r2[0]
                            b_valid[idx_b, :ql_b, :ks_b] = all_v_s[0, :, :ks_b]
                            if (
                                eff_max_c_l > 0
                                and b_mla_phys is not None
                                and b_mla_rel is not None
                                and mla_p2 is not None
                                and mla_r2 is not None
                            ):
                                b_mla_phys[idx_b] = mla_p2[0]
                                b_mla_rel[idx_b] = mla_r2[0]
                                b_valid[
                                    idx_b,
                                    :ql_b,
                                    k_swa_max_b : k_swa_max_b + eff_max_c_l,
                                ] = all_v_s[0, :, ks_b:]
                        if prev_se != prefill_active_end:
                            is_prefix_contig = False
                        is_uniform_contig = bool(
                            is_prefix_contig
                            and is_uniform_w
                            and prefill_active_end > 0
                            and (n_pf_b * w_max_b == prefill_active_end)
                        )
                        pf_batched = (
                            n_pf_b,
                            w_max_b,
                            is_prefix_contig,
                            is_uniform_contig,
                            q_pad_idx_b,
                            torch.cat(pad_src_parts, dim=0),
                            torch.cat(valid_row_parts, dim=0),
                            b_swa_rel,
                            b_mla_phys,
                            b_mla_rel,
                            b_valid,
                        )
                cached_pf = (can_prefill_shared, pf_entries, pf_batched)
                prefill_cr_cache[cr_l] = cached_pf
            can_prefill_shared, pf_entries, pf_batched = cached_pf
            if can_prefill_shared:
                if (
                    pf_batched is not None
                    and self._mla_gather_kv_buf is not None
                    and q.dtype == torch.bfloat16
                    and attn_o.dtype == torch.bfloat16
                    and attn_o.is_contiguous()
                    and attn_o_i8 is None
                ):
                    from xengine_worker.kernels_ascend.triton_mhc import (
                        triton_attn_sink_softmax_bf16,
                        triton_inv_rope_64_inplace,
                        triton_swa_mla_kv_gather,
                    )

                    (
                        n_pf_b,
                        w_max_b,
                        is_prefix_contig,
                        is_uniform_contig,
                        q_pad_idx_b,
                        pad_src_idx_b,
                        valid_rows_idx_b,
                        b_swa_rel,
                        b_mla_phys,
                        b_mla_rel,
                        b_valid,
                    ) = pf_batched
                    if live_mixed_mla_keys:
                        live_mixed_mla_keys[0] = None
                    pf_mla_safe: torch.Tensor | None = None
                    pf_mla_key: tuple[int, int] | None = None
                    pf_buf_key: tuple[str, int, int, int, int] | None = None
                    if cr_l > 0 and b_mla_phys is not None and b_mla_rel is not None:
                        pf_mla_key = (cr_l, lw.kv_src_idx)
                        pf_buf_key = (
                            "pf_batched",
                            n_pf_b,
                            int(b_swa_rel.shape[1]),
                            cr_l,
                            lw.kv_src_idx,
                        )
                        pf_mla_safe = pf_mla_safe_cache.get(pf_mla_key)
                        if pf_mla_safe is None:
                            pf_mla_safe = torch.where(
                                b_mla_phys > 0,
                                self.mla_arena_base[lw.kv_src_idx] + b_mla_rel,
                                zero_i32_scalar,
                            )
                            pf_mla_safe_cache[pf_mla_key] = pf_mla_safe
                    need_pf_mla = (
                        1 if (pf_mla_safe is not None and live_mla_buf_key != pf_buf_key) else 0
                    )
                    kv_seq_pf = triton_swa_mla_kv_gather(
                        self.kv_arena,
                        b_swa_rel,
                        pf_mla_safe,
                        self._mla_gather_kv_buf,
                        layer_swa_base=layer_swa_base,
                        copy_mla=need_pf_mla,
                        kv_arena_scale=self.kv_arena_scale,
                    )
                    live_mla_buf_key = pf_buf_key
                    kv_3d_pf = kv_seq_pf.squeeze(2)
                    if is_uniform_contig:
                        q_pad_pf = q[:prefill_active_end].view(
                            n_pf_b, w_max_b * self.local_heads, self.head_dim
                        )
                        scores_pf = torch.bmm(q_pad_pf, kv_3d_pf.transpose(1, 2))
                        triton_attn_sink_softmax_bf16(
                            scores_pf,
                            b_valid,
                            lw.attn_sink_f32,
                            sm_scale=self.sm_scale,
                        )
                        out_3d_pf = attn_o[:prefill_active_end].view(
                            n_pf_b, w_max_b * self.local_heads, self.head_dim
                        )
                        torch.bmm(scores_pf, kv_3d_pf, out=out_3d_pf)
                        triton_inv_rope_64_inplace(
                            attn_o[:prefill_active_end],
                            cos_sin,
                            pos_i32[:prefill_active_end],
                        )
                        if prefill_active_end < rows:
                            attn_o[prefill_active_end:rows].zero_()
                    else:
                        q_pad_pf = q.index_select(0, q_pad_idx_b).view(
                            n_pf_b, w_max_b * self.local_heads, self.head_dim
                        )
                        scores_pf = torch.bmm(q_pad_pf, kv_3d_pf.transpose(1, 2))
                        triton_attn_sink_softmax_bf16(
                            scores_pf,
                            b_valid,
                            lw.attn_sink_f32,
                            sm_scale=self.sm_scale,
                        )
                        ao_pad_pf = torch.bmm(scores_pf, kv_3d_pf).view(
                            n_pf_b * w_max_b, self.local_heads, self.head_dim
                        )
                        if is_prefix_contig:
                            if prefill_active_end > 0:
                                torch.index_select(
                                    ao_pad_pf,
                                    0,
                                    pad_src_idx_b,
                                    out=attn_o[:prefill_active_end],
                                )
                                triton_inv_rope_64_inplace(
                                    attn_o[:prefill_active_end],
                                    cos_sin,
                                    pos_i32[:prefill_active_end],
                                )
                            if prefill_active_end < rows:
                                attn_o[prefill_active_end:rows].zero_()
                        else:
                            if prefill_active_end < rows:
                                attn_o.zero_()
                            ao_sel = ao_pad_pf.index_select(0, pad_src_idx_b)
                            attn_o.index_copy_(0, valid_rows_idx_b, ao_sel)
                            triton_inv_rope_64_inplace(attn_o, cos_sin, pos_i32)
                    ran_seq_shared = True
                    inv_rope_done = True
                else:
                    live_mla_buf_key = None
                    if live_mixed_mla_keys:
                        live_mixed_mla_keys[0] = None
                    all_inv_done = True
                    mla_base_l = self.mla_arena_base[lw.kv_src_idx] if cr_l > 0 else 0
                    for (
                        s_beg,
                        s_end,
                        swa_base_2d,
                        swa_valid_2d,
                        swa_rel_2d,
                        seq_phys_mla_2d,
                        seq_mla_rel,
                        seq_all_valid_s,
                        attn_mask_s,
                        has_any_s,
                    ) in pf_entries:
                        seq_mla_safe = (
                            torch.where(
                                seq_phys_mla_2d > 0,
                                mla_base_l + seq_mla_rel,
                                zero_i32_scalar,
                            )
                            if (seq_phys_mla_2d is not None and seq_mla_rel is not None)
                            else None
                        )
                        use_mix_pf = (
                            self._mix_mla_enabled
                            and self._mla_mix_ws_buf is not None
                            and self.local_heads <= 16
                            and int(seq_all_valid_s.shape[2]) <= 640
                        )
                        if use_mix_pf:
                            seq_all_slots = None
                        else:
                            seq_swa_safe = torch.where(
                                swa_valid_2d,
                                swa_base_2d + layer_swa_base,
                                zero_i32_scalar,
                            )
                            seq_all_slots = (
                                torch.cat((seq_swa_safe, seq_mla_safe), dim=-1)
                                if seq_mla_safe is not None
                                else seq_swa_safe
                            )
                        _, done_s = ascend_ops.sparse_mla_seq_shared_npu(
                            q[s_beg:s_end],
                            self.kv_arena,
                            lw.attn_sink_f32,
                            seq_all_slots,
                            seq_all_valid_s,
                            out=attn_o[s_beg:s_end],
                            sm_scale=self.sm_scale,
                            kv_gather_buf=self._mla_gather_kv_buf,
                            cos_sin=cos_sin,
                            positions_i32=pos_i32[s_beg:s_end],
                            attn_mask_pre=attn_mask_s,
                            has_any_pre=has_any_s,
                            cos_step=cos_step[:, s_beg:s_end] if cos_step is not None else None,
                            neg_sin_step=(
                                neg_sin_step[:, s_beg:s_end]
                                if neg_sin_step is not None
                                else None
                            ),
                            out_i8=(
                                attn_o_i8[:, s_beg:s_end, :] if attn_o_i8 is not None else None
                            ),
                            out_sc=attn_o_sc[:, s_beg:s_end] if attn_o_sc is not None else None,
                            heads_per_group=8,
                            mix_ws_buf=self._mla_mix_ws_buf if use_mix_pf else None,
                            swa_rel_i32=swa_rel_2d if use_mix_pf else None,
                            mla_slots_i32=seq_mla_safe if use_mix_pf else None,
                            layer_swa_base=layer_swa_base,
                            use_mix_mla=use_mix_pf,
                            fuse_q_rope=defer_q_rope,
                            kv_arena_scale=self.kv_arena_scale,
                        )
                        all_inv_done = all_inv_done and done_s
                    if prefill_active_end < rows:
                        if attn_o_i8 is not None and attn_o_sc is not None:
                            attn_o_i8[:, prefill_active_end:rows, :].zero_()
                            attn_o_sc[:, prefill_active_end:rows].zero_()
                        else:
                            attn_o[prefill_active_end:rows].zero_()
                    ran_seq_shared = True
                    inv_rope_done = all_inv_done and (
                        len(pf_entries) > 0 or prefill_active_end == 0
                    )

        if not ran_seq_shared and _is_idle_dp_prefill:
            attn_o.zero_()
            inv_rope_done = True
        elif not ran_seq_shared:
            if live_mixed_mla_keys:
                live_mixed_mla_keys[0] = None
            if valid_swa is None or base_swa_win_slots is None or base_swa_topk is None:
                win_p = pos_i32[:, None] - 127 + self._w_offs_128[None, :]
                safe_wp = win_p.clamp(min=0)
                bt_cols_fb = max(1, int(self.swa_bt_npu.shape[1]))
                col_fb_i64 = (safe_wp // 128).to(torch.int64)
                valid_win = (win_p >= 0) & (col_fb_i64 < bt_cols_fb)
                seq_ids_2d = self.row_seq_ids_npu[:rows, None]
                phys_swa_p = ascend_ops.gather_bt_2d(
                    self.swa_bt_npu, seq_ids_2d, col_fb_i64.clamp(max=bt_cols_fb - 1)
                )
                valid_swa = valid_win & (phys_swa_p > 0)
                base_swa_win_slots = (phys_swa_p * 128 + (safe_wp % 128)).to(torch.int32)
                base_swa_topk = torch.where(valid_swa, base_swa_win_slots, minus_one_i32_scalar)
            max_c_layer = (
                min(self.index_topk, max_seq_len_bound // max(lw.compress_ratio, 1))
                if (lw.compress_ratio > 0 and self.has_mla_compressor)
                else 0
            )
            k_topk_layer = 128 + max_c_layer
            use_mix_sparse_swa = (
                base_swa_topk is not None
                and self._mix_sparse_prefill_enabled
                and self._mla_mix_ws_buf is not None
                and ext_attn is not None
                and ext_attn.has_mix_sparse_prefill_mla_v2()
                and attn_backend == "auto"
                and self.device.type == "npu"
                and 0 < self.local_heads <= 64
                and 0 < k_topk_layer <= 640
                and q.dtype == torch.bfloat16
                and attn_o.dtype == torch.bfloat16
                and self.kv_arena.dtype == torch.bfloat16
                and (
                    int(self._mla_mix_ws_buf.numel()) * int(self._mla_mix_ws_buf.element_size())
                )
                >= ascend_ops.mix_sparse_prefill_mla_ws_bytes(self.local_heads, k_topk_layer)
            )
            kv_3d_pre_pr: torch.Tensor | None = None
            valid_i8_pre_pr: torch.Tensor | None = None
            if use_mix_sparse_swa:
                live_mla_buf_key = None
                attn_topk_arg: torch.Tensor | None = (
                    self.shared_full_topk_buf[:rows, 128 : 128 + max_c_layer]
                    if max_c_layer > 0
                    else None
                )
                swa_base_arg: torch.Tensor | None = base_swa_topk
            elif (
                _has_triton_mhc
                and ext_attn is None
                and attn_backend in ("auto", "eager_bf16")
                and self.device.type == "npu"
                and base_swa_topk is not None
                and self._mla_gather_kv_buf is not None
                and 1 <= rows <= 128
                and 128 <= k_topk_layer <= 768
                and (k_topk_layer % 32) == 0
                and rows * k_topk_layer
                <= min(
                    int(self._mla_gather_kv_buf.shape[0]),
                    int(self._mla_per_row_valid_i8.numel()),
                )
                and self.head_dim == 512
                and q.dtype == torch.bfloat16
                and attn_o.dtype == torch.bfloat16
                and attn_o.is_contiguous()
                and (
                    self.kv_arena.dtype == torch.bfloat16
                    or (self._kv_fp8_enabled and self.kv_arena_scale is not None)
                )
                and self._mla_gather_kv_buf.dtype == torch.bfloat16
                and self.kv_arena.storage_offset() == 0
                and self._mla_gather_kv_buf.storage_offset() == 0
                and ascend_ops._detect_soc_version().startswith("Ascend950")
            ):
                from xengine_worker.kernels_ascend.triton_mhc import (
                    triton_per_row_swa_mla_kv_gather,
                )

                per_row_key = (
                    "per_row",
                    rows,
                    k_topk_layer,
                    lw.kv_src_idx if max_c_layer > 0 else -1,
                    mla_topk_epoch if max_c_layer > 0 else 0,
                )
                cache_hit = live_mla_buf_key == per_row_key
                kv_3d_pre_pr, valid_i8_pre_pr = triton_per_row_swa_mla_kv_gather(
                    self.kv_arena,
                    base_swa_topk,
                    self.shared_full_topk_buf if max_c_layer > 0 else None,
                    self._mla_gather_kv_buf,
                    self._mla_per_row_valid_i8,
                    rows=rows,
                    k_tot=k_topk_layer,
                    layer_swa_base=layer_swa_base,
                    mla_col_off=128,
                    copy_mla=1 if (max_c_layer > 0 and not cache_hit) else 0,
                    write_valid=0 if cache_hit else 1,
                    kv_arena_scale=self.kv_arena_scale,
                )
                live_mla_buf_key = per_row_key
                attn_topk_arg = None
                swa_base_arg = None
            else:
                live_mla_buf_key = None
                layer_swa_topk = torch.where(
                    valid_swa,
                    base_swa_win_slots + layer_swa_base,
                    minus_one_i32_scalar,
                )
                if max_c_layer > 0:
                    self.shared_full_topk_buf[:rows, :128].copy_(layer_swa_topk)
                    attn_topk_arg = self.shared_full_topk_buf[:rows, :k_topk_layer]
                else:
                    self.swa_topk_buf[:rows].copy_(layer_swa_topk)
                    attn_topk_arg = self.swa_topk_buf[:rows]
                swa_base_arg = None

            # Fragmentation-proof upper bound on distinct 64-slot blocks touched across BOTH
            # 64-aligned physical 128-token SWA pages (`<= (rows // 128) + 3 * s_cnt` pages,
            # at most 2 blocks/page) AND 64-aligned physical MLA pages (`<= (bound + 127) // 128 + 1`
            # pages/seq, 2 blocks/page for `cr==1` and 1 block/page for `cr >= 2` even when
            # every physical `cr=2/4` page is maximally scattered across distinct 64-slot blocks).
            if self.kv_arena_scale is not None:
                s_cnt = max(1, min(eff_num_seqs, rows))
                swa_blks_ub = 2 * ((rows // 128) + 3 * s_cnt) + 2
                if lw.compress_ratio > 0 and self.has_mla_compressor and max_c_layer > 0:
                    mla_pages_per_seq = ((max_seq_len_bound + 127) // 128) + 1
                    blks_per_mla_page = max(1, ((128 // lw.compress_ratio) + 63) // 64)
                    mla_blks_ub = (
                        min(
                            s_cnt * mla_pages_per_seq * blks_per_mla_page,
                            rows * max_c_layer,
                        )
                        + 2
                    )
                else:
                    mla_blks_ub = 0
                fp8_sfa_blks_hint: int | None = max(1, swa_blks_ub + mla_blks_ub)
            else:
                fp8_sfa_blks_hint = None
            res_mla = ascend_ops.sparse_mla_forward(
                q,
                self.kv_arena,
                lw.attn_sink_f32,
                attn_topk_arg,
                out=attn_o,
                sm_scale=self.sm_scale,
                part_o=self.mla_part_o,
                part_m=self.mla_part_m,
                part_l=self.mla_part_l,
                backend=attn_backend,
                kv_gather_buf=self._mla_gather_kv_buf,
                cos_sin=cos_sin,
                positions_i32=pos_i32,
                out_i8=attn_o_i8,
                out_sc=attn_o_sc,
                heads_per_group=8,
                mix_ws_buf=self._mla_mix_ws_buf,
                use_mix_sparse=self._mix_sparse_prefill_enabled,
                swa_base_i32=swa_base_arg,
                layer_swa_base=layer_swa_base,
                k_topk=k_topk_layer,
                fuse_q_rope=defer_q_rope,
                all_topk_valid=_all_topk_valid_prefill,
                kv_arena_scale=self.kv_arena_scale,
                max_active_blocks_hint=fp8_sfa_blks_hint,
                kv_3d_pre=kv_3d_pre_pr,
                valid_i8_pre=valid_i8_pre_pr,
            )
            if isinstance(res_mla, tuple):
                inv_rope_done = res_mla[1]
        return inv_rope_done, live_mla_buf_key
