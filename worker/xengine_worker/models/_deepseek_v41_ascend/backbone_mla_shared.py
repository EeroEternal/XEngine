# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Mixed and sequence-shared MLA attention paths for DeepSeekV41AscendStepRunner."""

from __future__ import annotations

from typing import Any
import torch
from xengine_worker.kernels_ascend import dsv41_ascend_ops as ascend_ops
from xengine_worker.models._deepseek_v41_ascend_weights import _AscendLayerWeights as _AscendLayerWeights

from xengine_worker.models._deepseek_v41_ascend.engram_indexer import _DeepSeekV41EngramIndexerMixin

class _DeepSeekV41BackboneMlaSharedMixin(_DeepSeekV41EngramIndexerMixin):
    def _forward_mla_shared_and_mixed(
        self,
        *,
        lw: _AscendLayerWeights,
        q: torch.Tensor,
        attn_o: torch.Tensor,
        attn_o_i8: torch.Tensor | None,
        attn_o_sc: torch.Tensor | None,
        pos_i32: torch.Tensor,
        pos_2d: torch.Tensor,
        cos_sin: torch.Tensor,
        cos_step: torch.Tensor | None,
        neg_sin_step: torch.Tensor | None,
        defer_q_rope: bool,
        ext_attn: Any,
        use_ascendc: bool,
        _has_triton_mhc: bool,
        layer_swa_base: int,
        max_seq_len_bound: int,
        use_mixed_shared: bool,
        use_seq_shared: bool,
        mixed_regions: list[Any],
        mixed_buf_slices: list[Any],
        mixed_cr_cache: dict[Any, Any],
        mixed_mla_safe_cache: dict[Any, Any],
        mixed_swa_rel_list: list[Any],
        live_mixed_mla_keys: dict[Any, Any],
        live_mla_buf_key: tuple[Any, ...] | None,
        seq_base_swa_slots: torch.Tensor | None,
        seq_ids_1d: torch.Tensor | None,
        seq_mla_safe_cache: dict[Any, Any],
        seq_shared_cr_cache: dict[Any, Any],
        seq_swa_rel_i32: torch.Tensor | None,
        seq_swa_valid_3d: torch.Tensor | None,
        seq_valid_swa: torch.Tensor | None,
        neg_inf_f32_scalar: torch.Tensor,
        zero_f32_scalar: torch.Tensor,
        zero_i32_scalar: torch.Tensor,
    ) -> tuple[bool, bool, tuple[Any, ...] | None]:
        ran_seq_shared = False
        inv_rope_done = False
        if use_mixed_shared and mixed_regions:
            cr_l = lw.compress_ratio if self.has_mla_compressor else 0
            all_mixed_inv = True
            all_mixed_ok = True
            for reg_idx, (
                r_beg,
                r_end,
                reg_pos_2d,
                reg_seq_ids,
                reg_valid_swa,
                reg_base_swa,
                reg_swa_valid_3d,
            ) in enumerate(mixed_regions):
                mk = (reg_idx, cr_l)
                cached_m = mixed_cr_cache.get(mk)
                if cached_m is None:
                    _skip_fia_m = bool(
                        _has_triton_mhc
                        and self.device.type == "npu"
                        and self.head_dim == 512
                        and not self._mix_mla_enabled
                        and (ext_attn is None or not ext_attn.has_attn_sink_softmax_bf16())
                        and ascend_ops._detect_soc_version().startswith("Ascend950")
                    )
                    if cr_l == 0:
                        if (
                            _skip_fia_m
                            and 1 <= int(reg_swa_valid_3d.shape[1]) <= 256
                            and 0 < int(reg_swa_valid_3d.shape[2]) <= 768
                        ):
                            attn_mask_m_c: torch.Tensor | None = None
                            has_any_m_c: torch.Tensor | None = None
                        else:
                            has_any_m_t = reg_swa_valid_3d.any(dim=-1)
                            mask_m = ~reg_swa_valid_3d
                            mask_m[:, :, 0] = mask_m[:, :, 0] & has_any_m_t
                            attn_mask_m_c = mask_m.unsqueeze(1)
                            has_any_m_c = has_any_m_t
                        mask_add_m = (
                            torch.where(
                                reg_swa_valid_3d, zero_f32_scalar, neg_inf_f32_scalar
                            ).unsqueeze(2)
                            if (
                                not _skip_fia_m
                                and reg_swa_valid_3d.shape[1] >= 32
                                and reg_swa_valid_3d.shape[0] <= 4
                                and reg_swa_valid_3d.shape[2] <= 512
                            )
                            else None
                        )
                        cached_m = (
                            True,
                            0,
                            None,
                            None,
                            reg_swa_valid_3d,
                            attn_mask_m_c,
                            has_any_m_c,
                            mask_add_m,
                        )
                    else:
                        lat_pp_l = 128 // cr_l
                        max_c_l = max_seq_len_bound // cr_l
                        pages_l = min(self.bt_width, (max_c_l + lat_pp_l - 1) // lat_pp_l)
                        eff_max_c_l = min(max_c_l, pages_l * lat_pp_l)
                        if eff_max_c_l <= self.index_topk:
                            if eff_max_c_l > 0:
                                c_offs_l = self._comp_arange_npu[:eff_max_c_l]
                                c_i64_l = c_offs_l.to(torch.int64)
                                reg_phys_mla = self._remap_mla_pages_npu(
                                    ascend_ops.gather_bt_2d(
                                        self.mla_bt_npu,
                                        reg_seq_ids[:, None],
                                        (c_i64_l // lat_pp_l)[None, :],
                                    )
                                )
                                reg_mla_rel = (
                                    reg_phys_mla * lat_pp_l
                                    + (c_i64_l % lat_pp_l).to(torch.int32)[None, :]
                                )
                                comp_lens_2d = (reg_pos_2d + 1) // cr_l
                                reg_mla_valid_3d = (
                                    c_offs_l[None, None, :] < comp_lens_2d[:, :, None]
                                ) & (reg_phys_mla[:, None, :] > 0)
                                reg_all_valid = torch.cat(
                                    (reg_swa_valid_3d, reg_mla_valid_3d), dim=-1
                                )
                            else:
                                reg_phys_mla = None
                                reg_mla_rel = None
                                reg_all_valid = reg_swa_valid_3d
                            if (
                                _skip_fia_m
                                and 1 <= int(reg_all_valid.shape[1]) <= 256
                                and 0 < int(reg_all_valid.shape[2]) <= 768
                            ):
                                attn_mask_m_c = None
                                has_any_m_c = None
                            else:
                                has_any_m_t = reg_all_valid.any(dim=-1)
                                mask_m = ~reg_all_valid
                                mask_m[:, :, 0] = mask_m[:, :, 0] & has_any_m_t
                                attn_mask_m_c = mask_m.unsqueeze(1)
                                has_any_m_c = has_any_m_t
                            mask_add_m = (
                                torch.where(
                                    reg_all_valid, zero_f32_scalar, neg_inf_f32_scalar
                                ).unsqueeze(2)
                                if (
                                    not _skip_fia_m
                                    and reg_all_valid.shape[1] >= 32
                                    and reg_all_valid.shape[0] <= 4
                                    and reg_all_valid.shape[2] <= 512
                                )
                                else None
                            )
                            cached_m = (
                                True,
                                eff_max_c_l,
                                reg_phys_mla,
                                reg_mla_rel,
                                reg_all_valid,
                                attn_mask_m_c,
                                has_any_m_c,
                                mask_add_m,
                            )
                        else:
                            cached_m = (
                                False,
                                eff_max_c_l,
                                None,
                                None,
                                reg_swa_valid_3d,
                                reg_swa_valid_3d,
                                reg_swa_valid_3d,
                                None,
                            )
                    mixed_cr_cache[mk] = cached_m
                (
                    can_m,
                    eff_max_c_m,
                    reg_phys_mla_m,
                    reg_mla_rel_m,
                    reg_all_valid_m,
                    attn_mask_m,
                    has_any_m,
                    attn_mask_add_m,
                ) = cached_m
                if not can_m:
                    all_mixed_ok = False
                    break
                reg_mla_safe: torch.Tensor | None = None
                mla_key_m: tuple[int, int] | None = None
                if eff_max_c_m > 0 and reg_phys_mla_m is not None and reg_mla_rel_m is not None:
                    mla_key_m = (cr_l, lw.kv_src_idx)
                    mmk = (reg_idx, cr_l, lw.kv_src_idx)
                    reg_mla_safe = mixed_mla_safe_cache.get(mmk)
                    if reg_mla_safe is None:
                        reg_mla_safe = torch.where(
                            reg_phys_mla_m > 0,
                            self.mla_arena_base[lw.kv_src_idx] + reg_mla_rel_m,
                            zero_i32_scalar,
                        )
                        mixed_mla_safe_cache[mmk] = reg_mla_safe
                reg_buf = (
                    mixed_buf_slices[reg_idx]
                    if reg_idx < len(mixed_buf_slices)
                    else self._mla_gather_kv_buf
                )
                if reg_buf is self._mla_gather_kv_buf:
                    live_mla_buf_key = None
                use_mix_m = (
                    self._mix_mla_enabled
                    and self._mla_mix_ws_buf is not None
                    and self.local_heads <= 16
                    and int(reg_all_valid_m.shape[2]) <= 640
                )
                if use_mix_m:
                    kv_seq_m = None
                    reg_all_slots = None
                elif (
                    ext_attn is not None
                    and self.kv_arena.dtype == torch.bfloat16
                    and ext_attn.has_swa_mla_kv_gather()
                    and reg_buf is not None
                ):
                    need_mla_m = (
                        1
                        if (
                            reg_mla_safe is not None
                            and live_mixed_mla_keys[reg_idx] != mla_key_m
                        )
                        else 0
                    )
                    kv_seq_m = ext_attn.swa_mla_kv_gather(
                        self.kv_arena,
                        mixed_swa_rel_list[reg_idx],
                        reg_mla_safe,
                        reg_buf,
                        layer_swa_base=layer_swa_base,
                        copy_mla=need_mla_m,
                    )
                    live_mixed_mla_keys[reg_idx] = mla_key_m
                    reg_all_slots = None
                else:
                    triton_kv_m_done = False
                    if (
                        reg_buf is not None
                        and int(mixed_swa_rel_list[reg_idx].shape[0]) >= 1
                        and int(self.kv_arena.shape[-1]) == 512
                        and (
                            self.kv_arena.dtype == torch.bfloat16
                            or (self._kv_fp8_enabled and self.kv_arena_scale is not None)
                        )
                        and reg_buf.dtype == torch.bfloat16
                        and self.kv_arena.storage_offset() == 0
                        and reg_buf.storage_offset() == 0
                    ):
                        from xengine_worker.kernels_ascend.triton_mhc import (
                            triton_swa_mla_kv_gather,
                        )

                        if _has_triton_mhc:
                            need_mla_m = (
                                1
                                if (
                                    reg_mla_safe is not None
                                    and live_mixed_mla_keys[reg_idx] != mla_key_m
                                )
                                else 0
                            )
                            kv_seq_m = triton_swa_mla_kv_gather(
                                self.kv_arena,
                                mixed_swa_rel_list[reg_idx],
                                reg_mla_safe,
                                reg_buf,
                                layer_swa_base=layer_swa_base,
                                copy_mla=need_mla_m,
                                kv_arena_scale=self.kv_arena_scale,
                            )
                            live_mixed_mla_keys[reg_idx] = mla_key_m
                            reg_all_slots = None
                            triton_kv_m_done = True
                    if not triton_kv_m_done:
                        kv_seq_m = None
                        live_mixed_mla_keys[reg_idx] = None
                        reg_swa_safe = torch.where(
                            reg_valid_swa,
                            reg_base_swa + layer_swa_base,
                            zero_i32_scalar,
                        )
                        reg_all_slots = (
                            torch.cat((reg_swa_safe, reg_mla_safe), dim=-1)
                            if reg_mla_safe is not None
                            else reg_swa_safe
                        )
                _, done_m = ascend_ops.sparse_mla_seq_shared_npu(
                    q[r_beg:r_end],
                    self.kv_arena,
                    lw.attn_sink_f32,
                    reg_all_slots,
                    reg_all_valid_m,
                    out=attn_o[r_beg:r_end],
                    sm_scale=self.sm_scale,
                    kv_gather_buf=reg_buf,
                    cos_sin=cos_sin if use_ascendc else None,
                    positions_i32=pos_i32[r_beg:r_end] if use_ascendc else None,
                    attn_mask_pre=attn_mask_m,
                    has_any_pre=has_any_m,
                    kv_seq_pre=kv_seq_m,
                    attn_mask_add_pre=attn_mask_add_m,
                    cos_step=cos_step[:, r_beg:r_end] if cos_step is not None else None,
                    neg_sin_step=(
                        neg_sin_step[:, r_beg:r_end] if neg_sin_step is not None else None
                    ),
                    out_i8=attn_o_i8[:, r_beg:r_end, :] if attn_o_i8 is not None else None,
                    out_sc=attn_o_sc[:, r_beg:r_end] if attn_o_sc is not None else None,
                    heads_per_group=8,
                    mix_ws_buf=self._mla_mix_ws_buf if use_mix_m else None,
                    swa_rel_i32=mixed_swa_rel_list[reg_idx] if use_mix_m else None,
                    mla_slots_i32=reg_mla_safe if use_mix_m else None,
                    layer_swa_base=layer_swa_base,
                    use_mix_mla=use_mix_m,
                    kv_arena_scale=self.kv_arena_scale,
                )
                all_mixed_inv = all_mixed_inv and done_m
            if all_mixed_ok:
                ran_seq_shared = True
                inv_rope_done = all_mixed_inv
        if not ran_seq_shared and use_seq_shared:
            assert (
                seq_valid_swa is not None
                and seq_base_swa_slots is not None
                and seq_swa_valid_3d is not None
                and seq_ids_1d is not None
                and pos_2d is not None
            )
            cr_l = lw.compress_ratio if self.has_mla_compressor else 0
            cached_ss = seq_shared_cr_cache.get(cr_l)
            if cached_ss is None:
                _skip_fia_ss = bool(
                    _has_triton_mhc
                    and self.device.type == "npu"
                    and self.head_dim == 512
                    and not self._mix_mla_enabled
                    and (ext_attn is None or not ext_attn.has_attn_sink_softmax_bf16())
                    and ascend_ops._detect_soc_version().startswith("Ascend950")
                )
                if cr_l == 0:
                    if (
                        _skip_fia_ss
                        and 1 <= int(seq_swa_valid_3d.shape[1]) <= 256
                        and 0 < int(seq_swa_valid_3d.shape[2]) <= 768
                    ):
                        attn_mask_ss_c: torch.Tensor | None = None
                        has_any_ss_c: torch.Tensor | None = None
                    else:
                        has_any_t = seq_swa_valid_3d.any(dim=-1)
                        mask_b = ~seq_swa_valid_3d
                        mask_b[:, :, 0] = mask_b[:, :, 0] & has_any_t
                        attn_mask_ss_c = mask_b.unsqueeze(1)
                        has_any_ss_c = has_any_t
                    cached_ss = (
                        True,
                        0,
                        None,
                        None,
                        seq_swa_valid_3d,
                        attn_mask_ss_c,
                        has_any_ss_c,
                    )
                else:
                    lat_pp_l = 128 // cr_l
                    max_c_l = max_seq_len_bound // cr_l
                    pages_l = min(self.bt_width, (max_c_l + lat_pp_l - 1) // lat_pp_l)
                    eff_max_c_l = min(max_c_l, pages_l * lat_pp_l)
                    if eff_max_c_l <= self.index_topk:
                        if eff_max_c_l > 0:
                            c_offs_l = self._comp_arange_npu[:eff_max_c_l]
                            c_i64_l = c_offs_l.to(torch.int64)
                            seq_phys_mla = self._remap_mla_pages_npu(
                                ascend_ops.gather_bt_2d(
                                    self.mla_bt_npu,
                                    seq_ids_1d[:, None],
                                    (c_i64_l // lat_pp_l)[None, :],
                                )
                            )
                            seq_mla_rel = (
                                seq_phys_mla * lat_pp_l
                                + (c_i64_l % lat_pp_l).to(torch.int32)[None, :]
                            )
                            comp_lens_2d = (pos_2d + 1) // cr_l
                            seq_mla_valid_3d = (
                                c_offs_l[None, None, :] < comp_lens_2d[:, :, None]
                            ) & (seq_phys_mla[:, None, :] > 0)
                            seq_all_valid_c = torch.cat(
                                (seq_swa_valid_3d, seq_mla_valid_3d), dim=-1
                            )
                        else:
                            seq_phys_mla = None
                            seq_mla_rel = None
                            seq_all_valid_c = seq_swa_valid_3d
                        if (
                            _skip_fia_ss
                            and 1 <= int(seq_all_valid_c.shape[1]) <= 256
                            and 0 < int(seq_all_valid_c.shape[2]) <= 768
                        ):
                            attn_mask_ss_c = None
                            has_any_ss_c = None
                        else:
                            has_any_t = seq_all_valid_c.any(dim=-1)
                            mask_b = ~seq_all_valid_c
                            mask_b[:, :, 0] = mask_b[:, :, 0] & has_any_t
                            attn_mask_ss_c = mask_b.unsqueeze(1)
                            has_any_ss_c = has_any_t
                        cached_ss = (
                            True,
                            eff_max_c_l,
                            seq_phys_mla,
                            seq_mla_rel,
                            seq_all_valid_c,
                            attn_mask_ss_c,
                            has_any_ss_c,
                        )
                    else:
                        cached_ss = (
                            False,
                            eff_max_c_l,
                            None,
                            None,
                            seq_swa_valid_3d,
                            seq_swa_valid_3d,
                            seq_swa_valid_3d,
                        )
                seq_shared_cr_cache[cr_l] = cached_ss
            (
                can_ss,
                eff_max_c_l,
                seq_phys_mla_c,
                seq_mla_rel_c,
                seq_all_valid_c,
                attn_mask_c,
                has_any_c,
            ) = cached_ss
            if can_ss:
                if live_mixed_mla_keys:
                    live_mixed_mla_keys[0] = None
                seq_mla_safe: torch.Tensor | None = None
                mla_key: tuple[int, int] | None = None
                ss_buf_key: tuple[str, int, int, int, int] | None = None
                if eff_max_c_l > 0 and seq_phys_mla_c is not None and seq_mla_rel_c is not None:
                    mla_key = (cr_l, lw.kv_src_idx)
                    ss_buf_key = (
                        "seq_shared",
                        int(seq_swa_rel_i32.shape[0]) if seq_swa_rel_i32 is not None else 0,
                        int(seq_swa_rel_i32.shape[1]) if seq_swa_rel_i32 is not None else 0,
                        cr_l,
                        lw.kv_src_idx,
                    )
                    seq_mla_safe = seq_mla_safe_cache.get(mla_key)
                    if seq_mla_safe is None:
                        seq_mla_safe = torch.where(
                            seq_phys_mla_c > 0,
                            self.mla_arena_base[lw.kv_src_idx] + seq_mla_rel_c,
                            zero_i32_scalar,
                        )
                        seq_mla_safe_cache[mla_key] = seq_mla_safe
                use_mix_ss = (
                    self._mix_mla_enabled
                    and self._mla_mix_ws_buf is not None
                    and seq_swa_rel_i32 is not None
                    and self.local_heads <= 16
                    and int(seq_all_valid_c.shape[0]) <= self._mix_mla_max_b
                    and int(seq_all_valid_c.shape[2]) <= 640
                )
                if use_mix_ss:
                    kv_seq_ss = None
                    seq_all_slots = None
                elif (
                    ext_attn is not None
                    and self.kv_arena.dtype == torch.bfloat16
                    and ext_attn.has_swa_mla_kv_gather()
                    and seq_swa_rel_i32 is not None
                    and self._mla_gather_kv_buf is not None
                ):
                    need_mla_copy = (
                        1
                        if (seq_mla_safe is not None and live_mla_buf_key != ss_buf_key)
                        else 0
                    )
                    kv_seq_ss = ext_attn.swa_mla_kv_gather(
                        self.kv_arena,
                        seq_swa_rel_i32,
                        seq_mla_safe,
                        self._mla_gather_kv_buf,
                        layer_swa_base=layer_swa_base,
                        copy_mla=need_mla_copy,
                    )
                    live_mla_buf_key = ss_buf_key
                    seq_all_slots = None
                else:
                    triton_kv_done = False
                    if (
                        seq_swa_rel_i32 is not None
                        and self._mla_gather_kv_buf is not None
                        and int(seq_swa_rel_i32.shape[0]) >= 1
                        and (
                            int(seq_swa_rel_i32.shape[0])
                            * (
                                int(seq_swa_rel_i32.shape[1])
                                + (
                                    int(seq_mla_safe.shape[1])
                                    if seq_mla_safe is not None
                                    else 0
                                )
                            )
                            <= int(self._mla_gather_kv_buf.shape[0])
                        )
                        and int(self.kv_arena.shape[-1]) == 512
                        and (
                            self.kv_arena.dtype == torch.bfloat16
                            or (self._kv_fp8_enabled and self.kv_arena_scale is not None)
                        )
                        and self._mla_gather_kv_buf.dtype == torch.bfloat16
                        and self.kv_arena.storage_offset() == 0
                        and self._mla_gather_kv_buf.storage_offset() == 0
                    ):
                        from xengine_worker.kernels_ascend.triton_mhc import (
                            is_triton_mhc_available,
                            triton_swa_mla_kv_gather,
                        )

                        if is_triton_mhc_available():
                            need_mla_copy = (
                                1
                                if (seq_mla_safe is not None and live_mla_buf_key != ss_buf_key)
                                else 0
                            )
                            kv_seq_ss = triton_swa_mla_kv_gather(
                                self.kv_arena,
                                seq_swa_rel_i32,
                                seq_mla_safe,
                                self._mla_gather_kv_buf,
                                layer_swa_base=layer_swa_base,
                                copy_mla=need_mla_copy,
                                kv_arena_scale=self.kv_arena_scale,
                            )
                            live_mla_buf_key = ss_buf_key
                            seq_all_slots = None
                            triton_kv_done = True
                    if not triton_kv_done:
                        kv_seq_ss = None
                        live_mla_buf_key = None
                        seq_swa_safe = torch.where(
                            seq_valid_swa,
                            seq_base_swa_slots + layer_swa_base,
                            zero_i32_scalar,
                        )
                        seq_all_slots = (
                            torch.cat((seq_swa_safe, seq_mla_safe), dim=-1)
                            if seq_mla_safe is not None
                            else seq_swa_safe
                        )
                _, inv_rope_done = ascend_ops.sparse_mla_seq_shared_npu(
                    q,
                    self.kv_arena,
                    lw.attn_sink_f32,
                    seq_all_slots,
                    seq_all_valid_c,
                    out=attn_o,
                    sm_scale=self.sm_scale,
                    kv_gather_buf=self._mla_gather_kv_buf,
                    cos_sin=cos_sin,
                    positions_i32=pos_i32,
                    attn_mask_pre=attn_mask_c,
                    has_any_pre=has_any_c,
                    kv_seq_pre=kv_seq_ss,
                    out_i8=attn_o_i8,
                    out_sc=attn_o_sc,
                    heads_per_group=8,
                    mix_ws_buf=self._mla_mix_ws_buf if use_mix_ss else None,
                    swa_rel_i32=seq_swa_rel_i32 if use_mix_ss else None,
                    mla_slots_i32=seq_mla_safe if use_mix_ss else None,
                    layer_swa_base=layer_swa_base,
                    use_mix_mla=use_mix_ss,
                    fuse_q_rope=defer_q_rope,
                    kv_arena_scale=self.kv_arena_scale,
                )
                ran_seq_shared = True
        return ran_seq_shared, inv_rope_done, live_mla_buf_key
