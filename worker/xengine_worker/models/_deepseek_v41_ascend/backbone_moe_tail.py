# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Per-layer MoE dispatch and DSpark/MTP tail projection for DeepSeekV41AscendStepRunner."""

from __future__ import annotations

from typing import Any
import torch
import torch.distributed as dist
from xengine_worker.ascend_config import w4a8_route_chunk_limit, w8a8_route_chunk_limit
from xengine_worker.kernels_ascend import dsv41_ascend_ops as ascend_ops
from xengine_worker.models._deepseek_v41_ascend_weights import _AscendLayerWeights as _AscendLayerWeights

from xengine_worker.models._deepseek_v41_ascend.backbone_mla_prefill import _DeepSeekV41BackboneMlaPrefillMixin

class _DeepSeekV41BackboneMoeTailMixin(_DeepSeekV41BackboneMlaPrefillMixin):
    def _forward_layer_moe(
        self,
        *,
        lw: _AscendLayerWeights,
        rows: int,
        is_prefill: bool = False,
        use_sp8: bool,
        use_sp8_ep8: bool,
        can_aux_overlap_ffn: bool,
        defer_ffn_sinkhorn_to_dp_moe: bool,
        use_fused_w8a8_sh: bool,
        moe_backend: str,
        ext_attn: Any,
        h_mid: torch.Tensor,
        ffn_post: torch.Tensor,
        ffn_comb: torch.Tensor,
        pm_nxt: torch.Tensor,
        mhc_rstd: torch.Tensor | None,
        mhc_proj: torch.Tensor | None,
        x_norm: torch.Tensor,
        x_norm_mhc: torch.Tensor,
        qx_slice: torch.Tensor | None,
        sx_slice: torch.Tensor | None,
        m_chunk: int,
        tok_beg: int,
        valid_sp: int,
        sp_tok_mask: torch.Tensor | None,
        sp_active_mask_i8: torch.Tensor | None,
        is_image_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        moe_sub2: torch.Tensor | None = None
        if use_sp8_ep8:
            assert lw.shared_w13_sp_bf16 is not None and lw.shared_w2_sp_bf16 is not None
            aux_ffn_sp_args = (
                (
                    h_mid,
                    lw.hc_ffn_fn_f32,
                    lw.hc_ffn_scale_f32,
                    lw.hc_ffn_base_f32,
                    pm_nxt,
                    ffn_post,
                    ffn_comb,
                    mhc_rstd,
                    mhc_proj,
                    lw.hc_ffn_fn_kn_nd,
                )
                if defer_ffn_sinkhorn_to_dp_moe
                else None
            )
            moe_red, moe_sub2 = self._run_sp8_ep8_moe_block(
                x_norm_mhc,
                m_chunk=m_chunk,
                moe_backend=moe_backend,
                gate_weight_f32=lw.gate_weight_f32,
                gate_bias_f32=lw.gate_bias_f32,
                gate_bias_vl_f32=lw.gate_bias_vl_f32,
                shared_w13_sp_bf16=lw.shared_w13_sp_bf16,
                shared_w2_sp_bf16=lw.shared_w2_sp_bf16,
                experts_w13_mxfp4_nz=lw.experts_w13_mxfp4_nz,
                experts_w13_mxfp4_sf=lw.experts_w13_mxfp4_sf,
                experts_w2_mxfp4_nz=lw.experts_w2_mxfp4_nz,
                experts_w2_mxfp4_sf=lw.experts_w2_mxfp4_sf,
                top_k=lw.top_k,
                expert_start_id=self.expert_start_id,
                expert_end_id=self.expert_end_id,
                sh_buf=self.shared_out_buf,
                sp_image_mask=(
                    is_image_mask[tok_beg : tok_beg + m_chunk].contiguous()
                    if is_image_mask is not None
                    else None
                ),
                aux_ffn_sinkhorn=aux_ffn_sp_args,
                valid_sp_rows=valid_sp,
            )
        elif use_sp8:
            x_slice = x_norm_mhc
            sh_sp = self.shared_out_buf[:m_chunk]
            valid_sp_rows = max(0, min(m_chunk, rows - tok_beg))
            has_vl_bias = is_image_mask is not None and lw.gate_bias_vl_f32 is not None
            sp_img_mask: torch.Tensor | None = None
            if has_vl_bias and is_image_mask is not None:
                sp_img_mask = torch.zeros((m_chunk,), dtype=torch.bool, device=self.device)
                if valid_sp_rows > 0:
                    sp_img_mask[:valid_sp_rows].copy_(
                        is_image_mask[tok_beg : tok_beg + valid_sp_rows]
                    )
            router_done = False
            if (
                not has_vl_bias
                and use_fused_w8a8_sh
                and ext_attn is not None
                and ext_attn.has_swiglu_quant_router_topk()
                and qx_slice is not None
                and sx_slice is not None
                and lw.shared_w2_i8 is not None
                and lw.shared_w2_i8_scale is not None
            ):
                qa_sh = self._sh_qa_buf[:m_chunk]
                sa_sh = self._sh_sa_buf[:m_chunk]
                topk_w_s = self._sh_topk_w_buf[:m_chunk]
                topk_ids_s = self._sh_topk_ids_buf[:m_chunk]
                assert lw.shared_w13_i8 is not None and lw.shared_w13_i8_scale is not None
                sh_gu = ascend_ops.dense_w8a8_gemm(
                    qx_slice,
                    lw.shared_w13_i8,
                    lw.shared_w13_i8_scale,
                    sx_slice,
                )
                r_logits = ascend_ops.dense_bf16_gemm(x_slice, lw.gate_weight_f32)
                ext_attn.swiglu_quant_router_topk(
                    sh_gu,
                    qa_sh,
                    sa_sh,
                    inter_dim=self.moe_inter_size,
                    swiglu_limit=self.swiglu_limit,
                    logits=r_logits,
                    bias=lw.gate_bias_f32,
                    topk_w=topk_w_s,
                    topk_ids=topk_ids_s,
                    logits_col_off=0,
                    num_experts=self.n_routed_experts,
                    top_k=lw.top_k,
                    valid_rows=valid_sp_rows,
                    route_scale=self.routed_scaling_factor,
                )
                sh_sp = ascend_ops.dense_w8a8_gemm(
                    qa_sh,
                    lw.shared_w2_i8,
                    lw.shared_w2_i8_scale,
                    sa_sh,
                )
                if self._cube_moe_enabled and valid_sp_rows < m_chunk:
                    topk_ids_s = topk_ids_s.clone()
                    topk_ids_s[valid_sp_rows:].fill_(-1)
                router_done = True
            elif lw.shared_w13_bf16.numel() > 0:
                sh_gu = (
                    ascend_ops.dense_bf16_gemm(x_slice, lw.shared_w13_bf16)
                    if lw.shared_w13_bf16.shape[0] == self.hidden_size
                    else ascend_ops.dense_bf16_gemm(x_slice, lw.shared_w13_bf16.t())
                )
                sh_act = ascend_ops.dsv41_swiglu_limited(sh_gu, swiglu_limit=self.swiglu_limit)
                if lw.shared_w2_bf16.shape[1] == self.hidden_size:
                    ascend_ops.dense_bf16_gemm(sh_act, lw.shared_w2_bf16, out=sh_sp)
                else:
                    ascend_ops.dense_bf16_gemm(sh_act, lw.shared_w2_bf16.t(), out=sh_sp)
            else:
                assert (
                    lw.shared_w13_i8 is not None
                    and lw.shared_w13_i8_scale is not None
                    and lw.shared_w2_i8 is not None
                    and lw.shared_w2_i8_scale is not None
                )
                qx_sh, sx_sh = ascend_ops.dense_dynamic_quant_i8(x_slice)
                sh_gu = ascend_ops.dense_w8a8_gemm(
                    qx_sh,
                    lw.shared_w13_i8,
                    lw.shared_w13_i8_scale,
                    sx_sh,
                )
                sh_act = ascend_ops.dsv41_swiglu_limited(sh_gu, swiglu_limit=self.swiglu_limit)
                qa_sh, sa_sh = ascend_ops.dense_dynamic_quant_i8(sh_act)
                ascend_ops.dense_w8a8_gemm(
                    qa_sh,
                    lw.shared_w2_i8,
                    lw.shared_w2_i8_scale,
                    sa_sh,
                    out=sh_sp,
                )
            if not router_done:
                topk_w_s, topk_ids_s = ascend_ops.dsv41_router_topk(
                    x_slice,
                    lw.gate_weight_f32,
                    lw.gate_bias_f32,
                    top_k=lw.top_k,
                    route_scale=self.routed_scaling_factor,
                    gate_bias_vl=lw.gate_bias_vl_f32 if has_vl_bias else None,
                    is_image_mask=sp_img_mask,
                )
                if tok_beg >= rows:
                    topk_w_s = torch.zeros_like(topk_w_s)
                    if self._cube_moe_enabled:
                        topk_ids_s = torch.full_like(topk_ids_s, -1)
                elif sp_tok_mask is not None:
                    topk_w_s.mul_(sp_tok_mask)
                    if self._cube_moe_enabled:
                        topk_ids_s = torch.where(sp_tok_mask > 0, topk_ids_s, -1)
            if self._cube_moe_enabled:
                if can_aux_overlap_ffn:
                    assert self._aux_ev_done is not None
                    torch.npu.current_stream(self.device).wait_event(self._aux_ev_done)
                cube_ext = ascend_ops.get_ascend_ops_extension()
                assert (
                    cube_ext is not None
                    and lw.cube_moe_w13_nz is not None
                    and lw.cube_moe_w2_nz is not None
                    and lw.cube_moe_w13_sc_f32 is not None
                    and lw.cube_moe_w2_sc_f32 is not None
                    and self._cube_x_pack_buf is not None
                    and self._cube_x_ag_buf is not None
                    and self._cube_slot_eid_buf is not None
                    and self._cube_slot_cnt_buf is not None
                    and self._cube_slot_tok_buf is not None
                    and self._cube_slot_xsc_buf is not None
                    and self._cube_tok_map_buf is not None
                    and self._cube_num_act_buf is not None
                    and self._cube_route_ws_buf is not None
                    and self._cube_a13_zz_buf is not None
                    and self._cube_c13_i32_buf is not None
                    and self._cube_a2_zz_buf is not None
                    and self._cube_a2_sc_buf is not None
                    and self._cube_c2_i32_buf is not None
                    and self._cube_y_all_buf is not None
                    and self._cube_moe_out_buf is not None
                    and self.hccl_group is not None
                )
                moe_slice = self._cube_moe_out_buf[:m_chunk]

                if (
                    self._rawops_w4a8_moe_enabled
                    and not is_prefill
                    and self._cube_ep_comm is not None
                    and self._cube_ep_comm.has_p2p_bf16_topk
                    and self._cube_x_all_bf16_buf is not None
                    and self._cube_topk_ids_all_buf is not None
                    and self._cube_topk_w_all_buf is not None
                    and lw.cube_moe_w13_sc_f32.ndim in (2, 3)
                    and lw.top_k <= self.num_experts_per_tok
                ):
                    max_m_raw = min(
                        128 // self.world_size,
                        512 // lw.top_k,
                        2048 // (self.world_size * lw.top_k),
                        max(
                            1,
                            (8 * max(0, self._cube_moe_max_slots - self.local_num_experts) + 8)
                            // (self.world_size * lw.top_k),
                        ),
                        (8 * 1024 * 1024) // (self.world_size * self.hidden_size * 2 + 8192),
                    )
                    for m0 in range(0, m_chunk, max_m_raw):
                        m1 = min(m_chunk, m0 + max_m_raw)
                        mc = m1 - m0
                        t_sub = mc * self.world_size
                        k_loc = lw.top_k
                        x_all = self._cube_x_all_bf16_buf[:t_sub]
                        ids_all = self._cube_topk_ids_all_buf.view(-1)[: t_sub * k_loc].view(
                            t_sub, k_loc
                        )
                        w_all = self._cube_topk_w_all_buf.view(-1)[: t_sub * k_loc].view(
                            t_sub, k_loc
                        )
                        self._cube_ep_comm.all_gather_bf16_topk(
                            x_slice[m0:m1].contiguous(),
                            topk_ids_s[m0:m1].contiguous(),
                            topk_w_s[m0:m1].contiguous(),
                            out_x=x_all,
                            out_ids=ids_all,
                            out_w=w_all,
                        )
                        y_all = self._cube_y_all_buf[:t_sub]
                        cube_ext.rawops_w4a8_moe(
                            x_all,
                            ids_all,
                            w_all,
                            lw.cube_moe_w13_nz,
                            lw.cube_moe_w13_sc_f32,
                            lw.cube_moe_w2_nz,
                            lw.cube_moe_w2_sc_f32,
                            self._cube_num_act_buf,
                            self._cube_slot_eid_buf,
                            self._cube_slot_cnt_buf,
                            self._cube_slot_xsc_buf,
                            self._cube_tok_map_buf[:t_sub],
                            self._cube_a13_zz_buf,
                            self._cube_c13_i32_buf,
                            self._cube_a2_zz_buf,
                            self._cube_a2_sc_buf,
                            self._cube_c2_i32_buf,
                            y_all,
                            hidden_size=self.hidden_size,
                            inter_dim=self.moe_inter_size,
                            e_lo=self.expert_start_id,
                            e_loc=self.local_num_experts,
                            top_k=lw.top_k,
                            max_slots=self._cube_moe_max_slots,
                            swiglu_limit=self.swiglu_limit,
                        )
                        self._cube_ep_comm.reduce_scatter_bf16(y_all, output=moe_slice[m0:m1])
                elif (
                    (
                        (self._cube_w4a8_enabled and cube_ext.has_mix_w4a8_moe())
                        or (not self._cube_w4a8_enabled and cube_ext.has_mix_w8a8_moe())
                    )
                    and self._cube_ep_comm is not None
                    and self._cube_ep_comm._p2p_enabled
                    and self._cube_ep_comm._p2p_peer_ptrs is not None
                    and self._cube_ep_comm._p2p_epoch is not None
                ):
                    _mix_fn = (
                        cube_ext.mix_w4a8_moe
                        if self._cube_w4a8_enabled
                        else cube_ext.mix_w8a8_moe
                    )
                    max_m_p2p = min(
                        (8 * 1024 * 1024) // (self.world_size * self.hidden_size * 2),
                        (8 * 1024 * 1024) // (self.world_size * (self.hidden_size + 64)),
                    )
                    _mix_max_slots = min(128, self._cube_moe_max_slots)
                    if self._cube_w4a8_enabled:
                        max_m_p2p = min(
                            max_m_p2p,
                            w4a8_route_chunk_limit(
                                world_size=self.world_size,
                                local_experts=self.local_num_experts,
                                max_e_loc=cube_ext.mix_w4a8_max_e_loc,
                                top_k=lw.top_k,
                                max_slots=_mix_max_slots,
                            ),
                        )
                    else:
                        max_m_p2p = min(
                            max_m_p2p,
                            w8a8_route_chunk_limit(
                                world_size=self.world_size,
                                local_experts=self.local_num_experts,
                                max_e_loc=cube_ext.mix_w8a8_max_e_loc,
                                top_k=lw.top_k,
                                max_slots=_mix_max_slots,
                            ),
                        )
                    for m0 in range(0, m_chunk, max_m_p2p):
                        m1 = min(m_chunk, m0 + max_m_p2p)
                        mc = m1 - m0
                        t_sub = mc * self.world_size
                        _mix_fn(
                            x_slice[m0:m1],
                            topk_ids_s[m0:m1],
                            topk_w_s[m0:m1],
                            lw.cube_moe_w13_nz,
                            lw.cube_moe_w13_sc_f32,
                            lw.cube_moe_w2_nz,
                            lw.cube_moe_w2_sc_f32,
                            self._cube_ep_comm._p2p_peer_ptrs,
                            self._cube_ep_comm._p2p_epoch,
                            self._cube_x_pack_buf[:mc],
                            self._cube_x_ag_buf[:t_sub],
                            self._cube_slot_eid_buf,
                            self._cube_slot_cnt_buf,
                            self._cube_slot_tok_buf,
                            self._cube_slot_xsc_buf,
                            self._cube_tok_map_buf[:t_sub],
                            self._cube_num_act_buf,
                            self._cube_route_ws_buf,
                            self._cube_a13_zz_buf,
                            self._cube_c13_i32_buf,
                            self._cube_a2_zz_buf,
                            self._cube_a2_sc_buf,
                            self._cube_c2_i32_buf,
                            self._cube_y_all_buf[:t_sub],
                            moe_slice[m0:m1],
                            hidden_size=self.hidden_size,
                            inter_dim=self.moe_inter_size,
                            rank=self.rank,
                            world_size=self.world_size,
                            e_lo=self.expert_start_id,
                            e_loc=self.local_num_experts,
                            top_k=lw.top_k,
                            max_slots=_mix_max_slots,
                            swiglu_limit=self.swiglu_limit,
                        )
                else:
                    _mix_max_slots = min(128, self._cube_moe_max_slots)
                    max_m_route = w8a8_route_chunk_limit(
                        world_size=self.world_size,
                        local_experts=self.local_num_experts,
                        max_e_loc=cube_ext.mix_w8a8_max_e_loc,
                        top_k=lw.top_k,
                        max_slots=_mix_max_slots,
                    )
                    for m0 in range(0, m_chunk, max_m_route):
                        m1 = min(m_chunk, m0 + max_m_route)
                        mc = m1 - m0
                        t_sub = mc * self.world_size
                        x_pack = self._cube_x_pack_buf[:mc]
                        x_ag = self._cube_x_ag_buf[:t_sub]
                        tok_map = self._cube_tok_map_buf[:t_sub]
                        y_all = self._cube_y_all_buf[:t_sub]
                        cube_ext.cube_moe_quant_pack_meta(
                            x_slice[m0:m1], topk_ids_s[m0:m1], topk_w_s[m0:m1], x_pack
                        )
                        if self._cube_ep_comm is not None:
                            self._cube_ep_comm.all_gather_bytes(x_pack, output=x_ag)
                        else:
                            dist.all_gather_into_tensor(x_ag, x_pack, group=self.hccl_group)
                        cube_ext.cube_moe_route_plan(
                            x_ag,
                            self._cube_slot_eid_buf,
                            self._cube_slot_cnt_buf,
                            self._cube_slot_tok_buf,
                            self._cube_slot_xsc_buf,
                            tok_map,
                            self._cube_num_act_buf,
                            self._cube_route_ws_buf,
                            hidden_size=self.hidden_size,
                            e_lo=self.expert_start_id,
                            e_loc=self.local_num_experts,
                            top_k=lw.top_k,
                            max_slots=_mix_max_slots,
                        )
                        cube_ext.cube_moe_gather_a_zz(
                            x_ag,
                            self._cube_slot_cnt_buf,
                            self._cube_slot_tok_buf,
                            self._cube_num_act_buf,
                            self._cube_a13_zz_buf,
                            hidden_size=self.hidden_size,
                        )
                        cube_ext.cube_w8a8_gmm(
                            self._cube_a13_zz_buf,
                            lw.cube_moe_w13_nz,
                            self._cube_slot_eid_buf,
                            self._cube_num_act_buf,
                            self._cube_c13_i32_buf,
                            N=2 * self.moe_inter_size,
                            K=self.hidden_size,
                        )
                        cube_ext.cube_moe_swiglu_quant_a2_zz(
                            self._cube_c13_i32_buf,
                            lw.cube_moe_w13_sc_f32,
                            self._cube_slot_eid_buf,
                            self._cube_slot_cnt_buf,
                            self._cube_slot_xsc_buf,
                            self._cube_num_act_buf,
                            self._cube_a2_zz_buf,
                            self._cube_a2_sc_buf,
                            inter_dim=self.moe_inter_size,
                            swiglu_limit=self.swiglu_limit,
                        )
                        cube_ext.cube_w8a8_gmm(
                            self._cube_a2_zz_buf,
                            lw.cube_moe_w2_nz,
                            self._cube_slot_eid_buf,
                            self._cube_num_act_buf,
                            self._cube_c2_i32_buf,
                            N=self.hidden_size,
                            K=self.moe_inter_size,
                        )
                        cube_ext.cube_moe_dequant_reduce(
                            self._cube_c2_i32_buf,
                            lw.cube_moe_w2_sc_f32,
                            self._cube_a2_sc_buf,
                            self._cube_slot_eid_buf,
                            tok_map,
                            x_ag,
                            y_all,
                            top_k=lw.top_k,
                        )
                        if self._cube_ep_comm is not None:
                            self._cube_ep_comm.reduce_scatter_bf16(y_all, output=moe_slice[m0:m1])
                        else:
                            dist.reduce_scatter_tensor(
                                moe_slice[m0:m1], y_all, group=self.hccl_group
                            )
            else:
                assert (
                    self._mega_moe_op is not None
                    and self._mega_moe_sym_buf is not None
                    and lw.mega_moe_w13_list is not None
                    and lw.mega_moe_w2_list is not None
                    and lw.mega_moe_w13_sc_i64_list is not None
                    and lw.mega_moe_w2_sc_i64_list is not None
                )
                if can_aux_overlap_ffn:
                    assert self._aux_ev_done is not None
                    torch.npu.current_stream(self.device).wait_event(self._aux_ev_done)
                wt_mm = (
                    296
                    if self._mega_mxfp4_enabled
                    else (None if lw.mega_moe_b13_list is not None else 258)
                )
                mm_active_mask = None if self._mega_mxfp4_enabled else sp_active_mask_i8
                if m_chunk <= self._mega_moe_call_chunk:
                    moe_slice, _ = self._mega_moe_op(
                        x_slice,
                        topk_ids_s,
                        topk_w_s,
                        lw.mega_moe_w13_list,
                        lw.mega_moe_w2_list,
                        self._mega_moe_sym_buf,
                        l1_weights_sf=lw.mega_moe_w13_sc_i64_list,
                        l2_weights_sf=lw.mega_moe_w2_sc_i64_list,
                        l1_bias=lw.mega_moe_b13_list,
                        l2_bias=lw.mega_moe_b2_list,
                        x_active_mask=mm_active_mask,
                        weight1_type=wt_mm,
                        weight2_type=wt_mm,
                        activation="swiglu",
                        activation_clamp=self.swiglu_limit,
                    )
                else:
                    mm_chunks: list[torch.Tensor] = []
                    for m0 in range(0, m_chunk, self._mega_moe_call_chunk):
                        m1 = min(m_chunk, m0 + self._mega_moe_call_chunk)
                        sub_mask = None if mm_active_mask is None else mm_active_mask[m0:m1]
                        c_out, _ = self._mega_moe_op(
                            x_slice[m0:m1],
                            topk_ids_s[m0:m1],
                            topk_w_s[m0:m1],
                            lw.mega_moe_w13_list,
                            lw.mega_moe_w2_list,
                            self._mega_moe_sym_buf,
                            l1_weights_sf=lw.mega_moe_w13_sc_i64_list,
                            l2_weights_sf=lw.mega_moe_w2_sc_i64_list,
                            l1_bias=lw.mega_moe_b13_list,
                            l2_bias=lw.mega_moe_b2_list,
                            x_active_mask=sub_mask,
                            weight1_type=wt_mm,
                            weight2_type=wt_mm,
                            activation="swiglu",
                            activation_clamp=self.swiglu_limit,
                        )
                        mm_chunks.append(c_out)
                    moe_slice = torch.cat(mm_chunks, dim=0)
            moe_red = moe_slice
            moe_sub2 = sh_sp
        elif self.use_dp_attn:
            aux_ffn_args = (
                (
                    h_mid,
                    lw.hc_ffn_fn_f32,
                    lw.hc_ffn_scale_f32,
                    lw.hc_ffn_base_f32,
                    pm_nxt,
                    ffn_post,
                    ffn_comb,
                    mhc_rstd,
                    mhc_proj,
                    lw.hc_ffn_fn_kn_nd,
                )
                if defer_ffn_sinkhorn_to_dp_moe
                else None
            )
            moe_red = self._run_dp_ep_moe_block(
                x_norm,
                rows=rows,
                moe_backend=moe_backend,
                gate_weight_f32=lw.gate_weight_f32,
                gate_bias_f32=lw.gate_bias_f32,
                gate_bias_vl_f32=lw.gate_bias_vl_f32,
                shared_w13_bf16=lw.shared_w13_bf16,
                shared_w2_bf16=lw.shared_w2_bf16,
                experts_w13_bf16=lw.experts_w13_bf16,
                experts_w2_bf16=lw.experts_w2_bf16,
                experts_w13_packed=lw.experts_w13_packed,
                experts_w13_scale=lw.experts_w13_scale,
                experts_w2_packed=lw.experts_w2_packed,
                experts_w2_scale=lw.experts_w2_scale,
                experts_w13_i8=lw.experts_w13_i8,
                experts_w13_i8_scale=lw.experts_w13_i8_scale,
                experts_w13_i8_scale_f32=lw.experts_w13_i8_scale_f32,
                experts_w13_i8_offset=lw.experts_w13_i8_offset,
                experts_w2_i8=lw.experts_w2_i8,
                experts_w2_i8_scale=lw.experts_w2_i8_scale,
                experts_w2_i8_offset=lw.experts_w2_i8_offset,
                experts_w13_mxfp4_nz=lw.experts_w13_mxfp4_nz,
                experts_w13_mxfp4_sf=lw.experts_w13_mxfp4_sf,
                experts_w2_mxfp4_nz=lw.experts_w2_mxfp4_nz,
                experts_w2_mxfp4_sf=lw.experts_w2_mxfp4_sf,
                top_k=lw.top_k,
                expert_start_id=self.expert_start_id if self.moe_ep_size > 1 else 0,
                expert_end_id=self.expert_end_id if self.moe_ep_size > 1 else 0,
                sh_buf=self.shared_out_buf,
                is_image_mask=is_image_mask,
                aux_ffn_sinkhorn=aux_ffn_args,
            )
        else:
            moe_local = self.sub_local_buf[:rows]
            ascend_ops.dsv41_moe_forward(
                x_norm,
                gate_weight_f32=lw.gate_weight_f32,
                gate_bias_f32=lw.gate_bias_f32,
                shared_w13_bf16=lw.shared_w13_bf16,
                shared_w2_bf16=lw.shared_w2_bf16,
                experts_w13_bf16=lw.experts_w13_bf16,
                experts_w2_bf16=lw.experts_w2_bf16,
                experts_w13_packed=lw.experts_w13_packed,
                experts_w13_scale=lw.experts_w13_scale,
                experts_w2_packed=lw.experts_w2_packed,
                experts_w2_scale=lw.experts_w2_scale,
                experts_w13_i8=lw.experts_w13_i8,
                experts_w13_i8_scale=lw.experts_w13_i8_scale,
                experts_w13_i8_scale_f32=lw.experts_w13_i8_scale_f32,
                experts_w13_i8_offset=lw.experts_w13_i8_offset,
                experts_w2_i8=lw.experts_w2_i8,
                experts_w2_i8_scale=lw.experts_w2_i8_scale,
                experts_w2_i8_offset=lw.experts_w2_i8_offset,
                experts_w13_mxfp4_nz=lw.experts_w13_mxfp4_nz,
                experts_w13_mxfp4_sf=lw.experts_w13_mxfp4_sf,
                experts_w2_mxfp4_nz=lw.experts_w2_mxfp4_nz,
                experts_w2_mxfp4_sf=lw.experts_w2_mxfp4_sf,
                top_k=lw.top_k,
                route_scale=self.routed_scaling_factor,
                swiglu_limit=self.swiglu_limit,
                out=moe_local,
                moe_backend=moe_backend,
                expert_start_id=self.expert_start_id if self.moe_ep_size > 1 else 0,
                expert_end_id=self.expert_end_id if self.moe_ep_size > 1 else 0,
                run_shared=(self.ep_rank == 0),
                gate_bias_vl=lw.gate_bias_vl_f32 if is_image_mask is not None else None,
                is_image_mask=is_image_mask,
            )
            moe_red = self.sub_red_buf[:rows]
            self.comm.all_reduce_bf16(moe_local, output=moe_red)
        return moe_red, moe_sub2

    def _forward_dspark_mtp_tail(
        self,
        *,
        final_h: torch.Tensor,
        final_precomputed: bool,
        use_sp8: bool,
        use_ascendc: bool,
        _has_triton_mhc: bool,
        rows: int,
        mhc_rows: int,
        pad_rows: int,
        pos_i32: torch.Tensor,
        swa_write_base: torch.Tensor,
    ) -> None:
        if (
            self.dspark_enabled
            and self.dspark_aux_cat_buf is not None
            and self.dspark_main_x_buf is not None
        ):
            if use_sp8:
                assert self._mm_out_ag_buf is not None
                if (
                    self.dspark_main_proj_mxfp8 is not None
                    and self.dspark_main_proj_mxfp8_sf is not None
                ):
                    mx_sp = ascend_ops.dense_mxfp8_gemm(
                        self.dspark_aux_cat_buf[:mhc_rows],
                        self.dspark_main_proj_mxfp8,
                        self.dspark_main_proj_mxfp8_sf,
                    )
                else:
                    mx_sp = self.sub_local_buf[:mhc_rows]
                    if self.dspark_main_proj_bf16.shape[1] == self.hidden_size:
                        ascend_ops.dense_bf16_gemm(
                            self.dspark_aux_cat_buf[:mhc_rows],
                            self.dspark_main_proj_bf16,
                            out=mx_sp,
                        )
                    else:
                        ascend_ops.dense_bf16_gemm(
                            self.dspark_aux_cat_buf[:mhc_rows],
                            self.dspark_main_proj_bf16.t(),
                            out=mx_sp,
                        )
                ascend_ops.rmsnorm_bf16(
                    mx_sp, self.dspark_main_norm_weight, eps=self.norm_eps, out=mx_sp
                )
                if (
                    final_precomputed
                    and self._mm_x_pad_buf is not None
                    and 2 * pad_rows <= int(self._mm_out_ag_buf.shape[0])
                    and 2 * mhc_rows <= int(self._mm_x_pad_buf.shape[0])
                ):
                    # Pack [final_h_sp, mx_sp] into ONE TP AllGather (saves 1 HCCS sync/step!).
                    tail_in = self._mm_x_pad_buf[: 2 * mhc_rows]
                    tail_in[:mhc_rows].copy_(self.normed_buf[:mhc_rows])
                    tail_in[mhc_rows:].copy_(mx_sp)
                    tail_ag = self._mm_out_ag_buf[: 2 * pad_rows]
                    self.tp_comm.all_gather_bf16(tail_in, output=tail_ag)
                    tail_4d = tail_ag.view(self.tp_size, 2, mhc_rows, self.hidden_size)
                    final_h.copy_(tail_4d[:, 0, :, :].reshape(pad_rows, self.hidden_size)[:rows])
                    mx = self.dspark_main_x_buf[:rows]
                    mx.copy_(tail_4d[:, 1, :, :].reshape(pad_rows, self.hidden_size)[:rows])
                else:
                    mx_ag = self._mm_out_ag_buf[:pad_rows]
                    self.tp_comm.all_gather_bf16(mx_sp, output=mx_ag)
                    mx = self.dspark_main_x_buf[:rows]
                    mx.copy_(mx_ag[:rows])
            else:
                mx = self.dspark_main_x_buf[:rows]
                if (
                    self.dspark_main_proj_mxfp8 is not None
                    and self.dspark_main_proj_mxfp8_sf is not None
                ):
                    mx_raw = ascend_ops.dense_mxfp8_gemm(
                        self.dspark_aux_cat_buf[:rows],
                        self.dspark_main_proj_mxfp8,
                        self.dspark_main_proj_mxfp8_sf,
                    )
                    ascend_ops.rmsnorm_bf16(
                        mx_raw, self.dspark_main_norm_weight, eps=self.norm_eps, out=mx
                    )
                else:
                    if self.dspark_main_proj_bf16.shape[1] == self.hidden_size:
                        ascend_ops.dense_bf16_gemm(
                            self.dspark_aux_cat_buf[:rows], self.dspark_main_proj_bf16, out=mx
                        )
                    else:
                        ascend_ops.dense_bf16_gemm(
                            self.dspark_aux_cat_buf[:rows], self.dspark_main_proj_bf16.t(), out=mx
                        )
                    ascend_ops.rmsnorm_bf16(
                        mx, self.dspark_main_norm_weight, eps=self.norm_eps, out=mx
                    )
            if self.mtp_layers:
                ext_mtp = ascend_ops.get_ascend_ops_extension() if use_ascendc else None
                kv_2d = self.kv_arena.view(-1, self.head_dim)
                kv3: torch.Tensor | None = None
                if self.mtp_wkv_fused_mxfp8 is not None and self.mtp_wkv_fused_mxfp8_sf is not None:
                    kv3 = ascend_ops.dense_mxfp8_gemm(
                        mx, self.mtp_wkv_fused_mxfp8, self.mtp_wkv_fused_mxfp8_sf
                    )
                elif self.mtp_wkv_fused_bf16 is not None and self._mtp_kv3_buf is not None:
                    kv3 = self._mtp_kv3_buf[:rows]
                    ascend_ops.dense_bf16_gemm(mx, self.mtp_wkv_fused_bf16, out=kv3)
                if kv3 is not None:
                    fused_mtp3_done = False
                    if (
                        ext_mtp is None
                        and _has_triton_mhc
                        and self.device.type == "npu"
                        and len(self.mtp_layers) == 3
                        and rows >= 1
                        and self.head_dim in (128, 256, 512)
                        and self.rope_dim == 64
                        and kv3.dtype == torch.bfloat16
                        and kv3.is_contiguous()
                    ):
                        from xengine_worker.kernels_ascend.triton_mhc import (
                            triton_mtp3_kv_norm_rope_scatter,
                        )

                        triton_mtp3_kv_norm_rope_scatter(
                            kv3[:rows],
                            self.mtp_layers[0].kv_norm_weight,
                            self.mtp_layers[1].kv_norm_weight,
                            self.mtp_layers[2].kv_norm_weight,
                            self.swa_cos_sin_npu,
                            pos_i32,
                            swa_write_base,
                            self.kv_arena,
                            base0=self.swa_arena_base[self.mtp_layers[0].arena_swa_layer_idx],
                            base1=self.swa_arena_base[self.mtp_layers[1].arena_swa_layer_idx],
                            base2=self.swa_arena_base[self.mtp_layers[2].arena_swa_layer_idx],
                            norm_eps=self.norm_eps,
                            arena_scale=self.kv_arena_scale,
                        )
                        fused_mtp3_done = True
                    for stg_i, stage in enumerate(self.mtp_layers if not fused_mtp3_done else ()):
                        mkv = self.kv_buf[:rows]
                        mkv.copy_(kv3[:, stg_i * self.head_dim : (stg_i + 1) * self.head_dim])
                        m_base = self.swa_arena_base[stage.arena_swa_layer_idx]
                        if ext_mtp is not None and self.kv_arena.dtype == torch.bfloat16:
                            ext_mtp.kv_norm_rope_scatter(
                                mkv,
                                stage.kv_norm_weight,
                                self.swa_cos_sin_npu,
                                pos_i32,
                                swa_write_base,
                                self.kv_arena,
                                arena_base=m_base,
                                eps=self.norm_eps,
                            )
                        else:
                            fused_mtp_kv = False
                            if (
                                rows >= 1
                                and self.head_dim in (128, 256, 512)
                                and self.rope_dim == 64
                                and mkv.dtype == torch.bfloat16
                                and mkv.is_contiguous()
                            ):
                                from xengine_worker.kernels_ascend.triton_mhc import (
                                    is_triton_mhc_available,
                                    triton_kv_norm_rope_scatter,
                                )

                                if is_triton_mhc_available():
                                    triton_kv_norm_rope_scatter(
                                        mkv,
                                        stage.kv_norm_weight,
                                        self.swa_cos_sin_npu,
                                        pos_i32,
                                        swa_write_base,
                                        self.kv_arena,
                                        arena_base=m_base,
                                        norm_eps=self.norm_eps,
                                        arena_scale=self.kv_arena_scale,
                                    )
                                    fused_mtp_kv = True
                            if not fused_mtp_kv:
                                ascend_ops.rmsnorm_bf16(
                                    mkv, stage.kv_norm_weight, eps=self.norm_eps, out=mkv
                                )
                                ascend_ops.apply_rope_inplace(
                                    mkv.unsqueeze(1),
                                    self.swa_cos_sin_npu,
                                    pos_i32,
                                    rope_dim=self.rope_dim,
                                    inverse=False,
                                )
                                mtp_slots_i64 = (m_base + swa_write_base).to(torch.int64)
                                if self.kv_arena_scale is not None:
                                    ascend_ops.quant_scatter_fp8_kv_rows(
                                        mkv, mtp_slots_i64, self.kv_arena, self.kv_arena_scale
                                    )
                                else:
                                    kv_2d.index_copy_(0, mtp_slots_i64, mkv)
                else:
                    for stage in self.mtp_layers:
                        mkv = self.kv_buf[:rows]
                        if stage.wkv_bf16.shape[0] == self.hidden_size:
                            torch.mm(mx, stage.wkv_bf16, out=mkv)
                        else:
                            torch.matmul(mx, stage.wkv_bf16.t(), out=mkv)
                        m_base = self.swa_arena_base[stage.arena_swa_layer_idx]
                        if ext_mtp is not None and self.kv_arena.dtype == torch.bfloat16:
                            ext_mtp.kv_norm_rope_scatter(
                                mkv,
                                stage.kv_norm_weight,
                                self.swa_cos_sin_npu,
                                pos_i32,
                                swa_write_base,
                                self.kv_arena,
                                arena_base=m_base,
                                eps=self.norm_eps,
                            )
                        else:
                            fused_mtp_kv = False
                            if (
                                rows >= 1
                                and self.head_dim in (128, 256, 512)
                                and self.rope_dim == 64
                                and mkv.dtype == torch.bfloat16
                                and mkv.is_contiguous()
                            ):
                                from xengine_worker.kernels_ascend.triton_mhc import (
                                    is_triton_mhc_available,
                                    triton_kv_norm_rope_scatter,
                                )

                                if is_triton_mhc_available():
                                    triton_kv_norm_rope_scatter(
                                        mkv,
                                        stage.kv_norm_weight,
                                        self.swa_cos_sin_npu,
                                        pos_i32,
                                        swa_write_base,
                                        self.kv_arena,
                                        arena_base=m_base,
                                        norm_eps=self.norm_eps,
                                        arena_scale=self.kv_arena_scale,
                                    )
                                    fused_mtp_kv = True
                            if not fused_mtp_kv:
                                ascend_ops.rmsnorm_bf16(
                                    mkv, stage.kv_norm_weight, eps=self.norm_eps, out=mkv
                                )
                                ascend_ops.apply_rope_inplace(
                                    mkv.unsqueeze(1),
                                    self.swa_cos_sin_npu,
                                    pos_i32,
                                    rope_dim=self.rope_dim,
                                    inverse=False,
                                )
                                mtp_slots_i64 = (m_base + swa_write_base).to(torch.int64)
                                if self.kv_arena_scale is not None:
                                    ascend_ops.quant_scatter_fp8_kv_rows(
                                        mkv, mtp_slots_i64, self.kv_arena, self.kv_arena_scale
                                    )
                                else:
                                    kv_2d.index_copy_(0, mtp_slots_i64, mkv)
