# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""DP/EP and SP8/EP8 MoE blocks, logits gathering, and LM head for DeepSeekV41AscendStepRunner."""

from __future__ import annotations

import numpy as np
import torch
from xengine_worker.ascend_config import (
    build_mega_moe_active_mask_slice,
    is_mxfp8_triton_aligned,
)
from xengine_worker.kernels_ascend import dsv41_ascend_ops as ascend_ops

from xengine_worker.models._deepseek_v41_ascend.backbone import _DeepSeekV41BackboneMixin

class _DeepSeekV41MoeBlocksMixin(_DeepSeekV41BackboneMixin):
    def _gather_tp_logits_for_sampler(self, local_logits: torch.Tensor) -> torch.Tensor:
        if self.tp_size <= 1:
            return local_logits
        num_rows, local_v = local_logits.shape
        gathered = torch.empty(
            (self.tp_size, num_rows, local_v),
            dtype=local_logits.dtype,
            device=local_logits.device,
        )
        self.tp_comm.all_gather_bf16(
            local_logits.contiguous(),
            output=gathered.view(self.tp_size * num_rows, local_v),
        )
        return gathered.permute(1, 0, 2).reshape(num_rows, self.tp_size * local_v)

    def _dp_allgather_top2(self, n_rows: int, parity: int) -> None:
        packed_all = self.dp_out_packed_all[parity][: self.dp_size * n_rows]
        self.dp_comm.all_gather_i32(self.dp_out_packed_local[parity][:n_rows], output=packed_all)
        self.out_tokens_npu[parity][: self.dp_size * n_rows].copy_(packed_all[:, :2])
        self.out_logprobs_npu[parity][: self.dp_size * n_rows].copy_(packed_all[:, 2:])

    def _compute_lm_head(
        self,
        hidden: torch.Tensor | None,
        *,
        out: torch.Tensor,
        qx: torch.Tensor | None = None,
        sx: torch.Tensor | None = None,
        for_dspark: bool = False,
    ) -> torch.Tensor:
        """Compute TP-sharded LM head logits (exact BF16 on backbone; W8A8 NZ on DSpark)."""
        if (
            for_dspark
            and self.dspark_lm_head_mxfp8 is not None
            and self.dspark_lm_head_mxfp8_sf is not None
        ):
            assert hidden is not None
            return ascend_ops.dense_mxfp8_gemm(
                hidden,
                self.dspark_lm_head_mxfp8,
                self.dspark_lm_head_mxfp8_sf,
            )
        if (
            for_dspark
            and self.dspark_lm_head_i8 is not None
            and self.dspark_lm_head_i8_scale is not None
        ):
            if qx is None or sx is None:
                assert hidden is not None
                qx, sx = ascend_ops.dense_dynamic_quant_i8(hidden)
            return ascend_ops.dense_w8a8_gemm(
                qx,
                self.dspark_lm_head_i8,
                self.dspark_lm_head_i8_scale,
                sx,
            )
        assert hidden is not None
        weight = self.dspark_head_weight if for_dspark else self.lm_head_weight
        ascend_ops.dense_bf16_gemm(hidden, weight.t(), out=out)
        return out

    def _ensure_dp_moe_fallback_buffers(self) -> None:
        """Lazily allocate non-MegaMoE DP MoE gather/reduce scratch if fallback is ever entered."""
        dp_max_r = self._dp_max_r
        if self.moe_x_all_buf is None:
            self.moe_x_all_buf = torch.zeros(
                (dp_max_r, self.hidden_size), dtype=torch.bfloat16, device=self.device
            )
        if self.moe_local_all_buf is None:
            self.moe_local_all_buf = torch.zeros(
                (dp_max_r, self.hidden_size), dtype=torch.bfloat16, device=self.device
            )
        if self.moe_red_all_buf is None:
            self.moe_red_all_buf = torch.zeros(
                (dp_max_r, self.hidden_size), dtype=torch.bfloat16, device=self.device
            )
        max_moe_top_k = max(
            self.num_experts_per_tok,
            self.dspark_top_k,
            *(m.top_k for m in self.mtp_layers),
        )
        if self._moe_y_pad_buf is None:
            self._moe_y_pad_buf = torch.zeros(
                (dp_max_r * max_moe_top_k + 1, self.hidden_size),
                dtype=torch.bfloat16,
                device=self.device,
            )
        if self._gmm_mxfp4_enabled and (self.hidden_size % 64) == 0:
            from xengine_worker.ascend_config import mxfp8_router_packed_bytes

            dp_packed_cols = mxfp8_router_packed_bytes(self.hidden_size, max_moe_top_k)
            if self._moe_dp_packed_loc_buf is None:
                self._moe_dp_packed_loc_buf = torch.zeros(
                    (dp_max_r // max(self.dp_size, 1), dp_packed_cols),
                    dtype=torch.int8,
                    device=self.device,
                )
            if self._moe_dp_packed_all_buf is None:
                self._moe_dp_packed_all_buf = torch.zeros(
                    (dp_max_r, dp_packed_cols), dtype=torch.int8, device=self.device
                )
            if self._moe_pre_x_fp8_buf is None:
                self._moe_pre_x_fp8_buf = torch.zeros(
                    (dp_max_r, self.hidden_size), dtype=torch.int8, device=self.device
                )
            if self._moe_pre_x_sf_buf is None:
                self._moe_pre_x_sf_buf = torch.zeros(
                    (dp_max_r, self.hidden_size // 32), dtype=torch.int8, device=self.device
                )
            if self._moe_pre_topk_ids_buf is None:
                self._moe_pre_topk_ids_buf = torch.zeros(
                    (dp_max_r, max_moe_top_k),
                    dtype=torch.int32,
                    device=self.device,
                )
            if self._moe_pre_topk_w_buf is None:
                self._moe_pre_topk_w_buf = torch.zeros(
                    (dp_max_r, max_moe_top_k),
                    dtype=torch.float32,
                    device=self.device,
                )
            if self.dp_size == 2 and self.tp_size == 4 and (self.hidden_size % 1024) == 0:
                loc_max_r = dp_max_r // 2
                hier_q_bytes = (loc_max_r * dp_packed_cols + 3) // 4
                hier_e_q = (loc_max_r * self.hidden_size + 3) // 4
                if self._moe_hier_dp_send_buf is None:
                    self._moe_hier_dp_send_buf = torch.zeros(
                        (hier_q_bytes,), dtype=torch.int8, device=self.device
                    )
                if self._moe_hier_dp_recv_buf is None:
                    self._moe_hier_dp_recv_buf = torch.zeros(
                        (2 * hier_q_bytes,), dtype=torch.int8, device=self.device
                    )
                if self._moe_hier_tp_send_buf is None:
                    self._moe_hier_tp_send_buf = torch.zeros(
                        (hier_q_bytes,), dtype=torch.int8, device=self.device
                    )
                if self._moe_hier_rs_tp_buf is None:
                    self._moe_hier_rs_tp_buf = torch.zeros(
                        (2 * hier_e_q,), dtype=torch.bfloat16, device=self.device
                    )
                if self._moe_hier_rs_dp_buf is None:
                    self._moe_hier_rs_dp_buf = torch.zeros(
                        (hier_e_q,), dtype=torch.bfloat16, device=self.device
                    )

    def _run_dp_ep_moe_block(
        self,
        x_norm: torch.Tensor,
        *,
        rows: int,
        moe_backend: str,
        gate_weight_f32: torch.Tensor,
        gate_bias_f32: torch.Tensor,
        gate_bias_vl_f32: torch.Tensor | None,
        shared_w13_bf16: torch.Tensor,
        shared_w2_bf16: torch.Tensor,
        experts_w13_bf16: torch.Tensor | None,
        experts_w2_bf16: torch.Tensor | None,
        experts_w13_packed: torch.Tensor | None,
        experts_w13_scale: torch.Tensor | None,
        experts_w2_packed: torch.Tensor | None,
        experts_w2_scale: torch.Tensor | None,
        experts_w13_i8: torch.Tensor | None,
        experts_w13_i8_scale: torch.Tensor | None,
        experts_w13_i8_scale_f32: torch.Tensor | None,
        experts_w13_i8_offset: torch.Tensor | None,
        experts_w2_i8: torch.Tensor | None,
        experts_w2_i8_scale: torch.Tensor | None,
        experts_w2_i8_offset: torch.Tensor | None,
        experts_w13_mxfp4_nz: torch.Tensor | None,
        experts_w13_mxfp4_sf: torch.Tensor | None,
        experts_w2_mxfp4_nz: torch.Tensor | None,
        experts_w2_mxfp4_sf: torch.Tensor | None,
        top_k: int,
        expert_start_id: int,
        expert_end_id: int,
        sh_buf: torch.Tensor,
        is_image_mask: torch.Tensor | None = None,
        aux_ffn_sinkhorn: tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor | None,
        ]
        | None = None,
    ) -> torch.Tensor:
        """Canonical DP x TP + EP MoE execution for 40L backbone & 3L DSpark.

        For `rows >= 64` on `DP=2 x TP=4 + EP=8`:
        - Overlaps `shared_experts` on `_aux_stream` across `DP2_AG + MoE + DP2_RS`.
        - Packs/unpacks `(x_fp8, x_sf, topk_ids, topk_w)` via 1-pass 32B-aligned Triton
          for any `0 < top_k <= num_experts_per_tok` (including DSpark `top_k=3`).
        - Executes minimal-collective `DP2_AG -> MoE -> DP2_RS -> +sh_out -> TP4_AR`.
        """
        from xengine_worker.ascend_config import mxfp8_router_packed_bytes
        from xengine_worker.kernels_ascend.triton_mhc import (
            is_triton_mhc_available,
            triton_unpack_mxfp8_router,
        )

        self._ensure_dp_moe_fallback_buffers()
        assert (
            self.moe_x_all_buf is not None
            and self.moe_local_all_buf is not None
            and self.moe_red_all_buf is not None
        )
        tot_moe_rows = rows * self.dp_size
        x_all = self.moe_x_all_buf[:tot_moe_rows]
        moe_local_all = self.moe_local_all_buf[:tot_moe_rows]

        sh_out = sh_buf[:rows]
        if (
            self._aux_stream is not None
            and self._aux_ev_start is not None
            and self._aux_ev_done is not None
        ):
            cur_s = torch.npu.current_stream(self.device)
            self._aux_ev_start.record(cur_s)
            with torch.npu.stream(self._aux_stream):
                self._aux_stream.wait_event(self._aux_ev_start)
                sh_gu = (
                    torch.mm(x_norm, shared_w13_bf16)
                    if shared_w13_bf16.shape[0] == self.hidden_size
                    else torch.matmul(x_norm, shared_w13_bf16.t())
                )
                sh_act = ascend_ops.dsv41_swiglu_limited(sh_gu, swiglu_limit=self.swiglu_limit)
                if shared_w2_bf16.shape[1] == self.hidden_size:
                    torch.mm(sh_act, shared_w2_bf16, out=sh_out)
                else:
                    torch.matmul(sh_act, shared_w2_bf16.t(), out=sh_out)
                if aux_ffn_sinkhorn is not None:
                    (
                        s_h,
                        s_fn,
                        s_sc,
                        s_bs,
                        s_pre,
                        s_post,
                        s_comb,
                        s_rstd,
                        s_proj,
                        s_fn_kn,
                    ) = aux_ffn_sinkhorn
                    ascend_ops.mhc_mixes_sinkhorn(
                        s_h,
                        s_fn,
                        s_sc,
                        s_bs,
                        pre_out=s_pre,
                        post_out=s_post,
                        comb_out=s_comb,
                        norm_eps=self.norm_eps,
                        hc_eps=self.hc_eps,
                        sinkhorn_iters=self.hc_sinkhorn_iters,
                        rstd_in=s_rstd,
                        proj_out=s_proj,
                        hc_fn_kn_nd=s_fn_kn,
                        aiv_max_rows=self._aux_mhc_aiv_max_rows,
                        allow_split=self._aux_mhc_allow_split,
                    )
                self._aux_ev_done.record(self._aux_stream)
        else:
            if aux_ffn_sinkhorn is not None:
                (
                    s_h,
                    s_fn,
                    s_sc,
                    s_bs,
                    s_pre,
                    s_post,
                    s_comb,
                    s_rstd,
                    s_proj,
                    s_fn_kn,
                ) = aux_ffn_sinkhorn
                ascend_ops.mhc_mixes_sinkhorn(
                    s_h,
                    s_fn,
                    s_sc,
                    s_bs,
                    pre_out=s_pre,
                    post_out=s_post,
                    comb_out=s_comb,
                    norm_eps=self.norm_eps,
                    hc_eps=self.hc_eps,
                    sinkhorn_iters=self.hc_sinkhorn_iters,
                    rstd_in=s_rstd,
                    proj_out=s_proj,
                    hc_fn_kn_nd=s_fn_kn,
                )
            sh_gu = (
                torch.mm(x_norm, shared_w13_bf16)
                if shared_w13_bf16.shape[0] == self.hidden_size
                else torch.matmul(x_norm, shared_w13_bf16.t())
            )
            sh_act = ascend_ops.dsv41_swiglu_limited(sh_gu, swiglu_limit=self.swiglu_limit)
            if shared_w2_bf16.shape[1] == self.hidden_size:
                torch.mm(sh_act, shared_w2_bf16, out=sh_out)
            else:
                torch.matmul(sh_act, shared_w2_bf16.t(), out=sh_out)

        use_fp8_dp_ag = (
            self._gmm_mxfp4_enabled
            and self._moe_dp_packed_loc_buf is not None
            and self._moe_dp_packed_all_buf is not None
            and rows >= 16
            and 0 < top_k <= self.num_experts_per_tok
            and (self.hidden_size % 64) == 0
        )
        pre_x_fp8_fb: torch.Tensor | None = None
        pre_x_sf_fb: torch.Tensor | None = None
        pre_topk_ids_fb: torch.Tensor | None = None
        pre_topk_w_fb: torch.Tensor | None = None
        use_hier_sys = False
        if use_fp8_dp_ag:
            assert (
                self._moe_dp_packed_loc_buf is not None and self._moe_dp_packed_all_buf is not None
            )
            use_triton_pack = (
                is_triton_mhc_available()
                and is_mxfp8_triton_aligned(self.hidden_size)
                and self._moe_pre_x_fp8_buf is not None
                and self._moe_pre_x_sf_buf is not None
                and self._moe_pre_topk_ids_buf is not None
                and self._moe_pre_topk_w_buf is not None
                and tot_moe_rows * top_k <= int(self._moe_pre_topk_ids_buf.numel())
                and (
                    tot_moe_rows * mxfp8_router_packed_bytes(self.hidden_size, top_k)
                    <= int(self._moe_dp_packed_all_buf.numel())
                )
            )
            if use_triton_pack:
                assert (
                    self._moe_pre_x_fp8_buf is not None
                    and self._moe_pre_x_sf_buf is not None
                    and self._moe_pre_topk_ids_buf is not None
                    and self._moe_pre_topk_w_buf is not None
                )
                packed_bytes = mxfp8_router_packed_bytes(self.hidden_size, top_k)
                n_loc_bytes = rows * packed_bytes
                packed_loc = self._moe_dp_packed_loc_buf.view(-1)[:n_loc_bytes].view(
                    rows, packed_bytes
                )
                ascend_ops.dsv41_router_topk_pack_mxfp8(
                    x_norm,
                    gate_weight_f32,
                    gate_bias_f32,
                    packed_loc,
                    top_k=top_k,
                    route_scale=self.routed_scaling_factor,
                    gate_bias_vl=(gate_bias_vl_f32 if is_image_mask is not None else None),
                    is_image_mask=is_image_mask,
                )
                use_hier_sys = (
                    rows >= 512
                    and (rows % 16) == 0
                    and not torch.npu.is_current_stream_capturing()
                    and self.dp_size == 2
                    and self.tp_size == 4
                    and expert_end_id > expert_start_id
                    and ((rows * self.hidden_size) % 4096) == 0
                    and ((n_loc_bytes // 4) % 32) == 0
                    and self._moe_hier_dp_send_buf is not None
                    and self._moe_hier_dp_recv_buf is not None
                    and self._moe_hier_tp_send_buf is not None
                    and self._moe_hier_rs_tp_buf is not None
                    and self._moe_hier_rs_dp_buf is not None
                )
                fp8_i8 = self._moe_pre_x_fp8_buf[:tot_moe_rows]
                sf_i8 = self._moe_pre_x_sf_buf[:tot_moe_rows]
                pre_topk_ids_fb = self._moe_pre_topk_ids_buf.view(-1)[: tot_moe_rows * top_k].view(
                    tot_moe_rows, top_k
                )
                pre_topk_w_fb = self._moe_pre_topk_w_buf.view(-1)[: tot_moe_rows * top_k].view(
                    tot_moe_rows, top_k
                )
                if use_hier_sys:
                    assert (
                        self._moe_hier_dp_send_buf is not None
                        and self._moe_hier_dp_recv_buf is not None
                        and self._moe_hier_tp_send_buf is not None
                    )
                    q_bytes = n_loc_bytes // 4
                    t_idx = self.tp_rank
                    dp_q_send = self._moe_hier_dp_send_buf[:q_bytes]
                    dp_q_send.copy_(packed_loc.view(-1)[t_idx * q_bytes : (t_idx + 1) * q_bytes])
                    dp_q_recv = self._moe_hier_dp_recv_buf[: 2 * q_bytes]
                    self.dp_comm.all_gather_bytes(dp_q_send, output=dp_q_recv)
                    if self.dp_rank == 1:
                        tp_q_src = dp_q_recv[:q_bytes]
                    else:
                        tp_q_src = self._moe_hier_tp_send_buf[:q_bytes]
                        tp_q_src.copy_(dp_q_recv[q_bytes : 2 * q_bytes])
                    peer_packed = self._moe_dp_packed_all_buf.view(-1)[:n_loc_bytes].view(
                        rows, packed_bytes
                    )
                    self.tp_comm.all_gather_bytes(tp_q_src, output=peer_packed.view(-1))
                    p0 = packed_loc if self.dp_rank == 0 else peer_packed
                    p1 = peer_packed if self.dp_rank == 0 else packed_loc
                    triton_unpack_mxfp8_router(
                        p0,
                        fp8_i8,
                        pre_topk_ids_fb,
                        pre_topk_w_fb,
                        hidden=self.hidden_size,
                        x_sf_out=sf_i8,
                        packed_peer=p1,
                    )
                else:
                    packed_all = self._moe_dp_packed_all_buf.view(-1)[
                        : tot_moe_rows * packed_bytes
                    ].view(tot_moe_rows, packed_bytes)
                    self.dp_comm.all_gather_bytes(packed_loc, output=packed_all)
                    triton_unpack_mxfp8_router(
                        packed_all,
                        fp8_i8,
                        pre_topk_ids_fb,
                        pre_topk_w_fb,
                        hidden=self.hidden_size,
                        x_sf_out=sf_i8,
                    )
                pre_x_fp8_fb = fp8_i8.view(torch.float8_e4m3fn)
                pre_x_sf_fb = sf_i8.view(tot_moe_rows, self.hidden_size // 64, 2).view(
                    torch.float8_e8m0fnu
                )
            else:
                import torch_npu

                loc_topk_w, loc_topk_ids = ascend_ops.dsv41_router_topk(
                    x_norm,
                    gate_weight_f32,
                    gate_bias_f32,
                    top_k=top_k,
                    route_scale=self.routed_scaling_factor,
                    gate_bias_vl=(gate_bias_vl_f32 if is_image_mask is not None else None),
                    is_image_mask=is_image_mask,
                )
                loc_x_fp8, loc_x_sf = torch_npu.npu_dynamic_mx_quant(
                    x_norm, dst_type=torch.float8_e4m3fn
                )
                h_dim = self.hidden_size
                sf_end = h_dim + h_dim // 32
                ids_end = sf_end + top_k * 4
                w_end = ids_end + top_k * 4
                packed_loc = self._moe_dp_packed_loc_buf.view(-1)[: rows * w_end].view(rows, w_end)
                packed_loc[:, :h_dim].copy_(loc_x_fp8.view(torch.int8))
                packed_loc[:, h_dim:sf_end].copy_(
                    loc_x_sf.view(torch.int8).reshape(rows, h_dim // 32)
                )
                packed_loc[:, sf_end:ids_end].copy_(
                    loc_topk_ids.contiguous().view(torch.int8).reshape(rows, top_k * 4)
                )
                packed_loc[:, ids_end:w_end].copy_(
                    loc_topk_w.contiguous().view(torch.int8).reshape(rows, top_k * 4)
                )
                packed_all = self._moe_dp_packed_all_buf.view(-1)[: tot_moe_rows * w_end].view(
                    tot_moe_rows, w_end
                )
                self.dp_comm.all_gather_bytes(packed_loc, output=packed_all)
                pre_x_fp8_fb = packed_all[:, :h_dim].contiguous().view(torch.float8_e4m3fn)
                pre_x_sf_fb = (
                    packed_all[:, h_dim:sf_end]
                    .contiguous()
                    .view(tot_moe_rows, h_dim // 64, 2)
                    .view(torch.float8_e8m0fnu)
                )
                pre_topk_ids_fb = (
                    packed_all[:, sf_end:ids_end]
                    .contiguous()
                    .view(torch.int32)
                    .view(tot_moe_rows, top_k)
                )
                pre_topk_w_fb = (
                    packed_all[:, ids_end:w_end]
                    .contiguous()
                    .view(torch.float32)
                    .view(tot_moe_rows, top_k)
                )
        else:
            self.dp_comm.all_gather_bf16(x_norm, output=x_all)
        ascend_ops.dsv41_moe_forward(
            x_all,
            gate_weight_f32=gate_weight_f32,
            gate_bias_f32=gate_bias_f32,
            shared_w13_bf16=shared_w13_bf16,
            shared_w2_bf16=shared_w2_bf16,
            experts_w13_bf16=experts_w13_bf16,
            experts_w2_bf16=experts_w2_bf16,
            experts_w13_packed=experts_w13_packed,
            experts_w13_scale=experts_w13_scale,
            experts_w2_packed=experts_w2_packed,
            experts_w2_scale=experts_w2_scale,
            experts_w13_i8=experts_w13_i8,
            experts_w13_i8_scale=experts_w13_i8_scale,
            experts_w13_i8_scale_f32=experts_w13_i8_scale_f32,
            experts_w13_i8_offset=experts_w13_i8_offset,
            experts_w2_i8=experts_w2_i8,
            experts_w2_i8_scale=experts_w2_i8_scale,
            experts_w2_i8_offset=experts_w2_i8_offset,
            experts_w13_mxfp4_nz=experts_w13_mxfp4_nz,
            experts_w13_mxfp4_sf=experts_w13_mxfp4_sf,
            experts_w2_mxfp4_nz=experts_w2_mxfp4_nz,
            experts_w2_mxfp4_sf=experts_w2_mxfp4_sf,
            top_k=top_k,
            route_scale=self.routed_scaling_factor,
            swiglu_limit=self.swiglu_limit,
            out=moe_local_all,
            moe_backend=moe_backend,
            expert_start_id=expert_start_id,
            expert_end_id=expert_end_id,
            run_shared=False,
            y_pad_buf=self._moe_y_pad_buf,
            gate_bias_vl=gate_bias_vl_f32 if is_image_mask is not None else None,
            is_image_mask=None,
            pre_x_fp8=pre_x_fp8_fb,
            pre_x_sf=pre_x_sf_fb,
            pre_topk_ids=pre_topk_ids_fb,
            pre_topk_w=pre_topk_w_fb,
            hier_tp4_dp2=use_hier_sys,
        )
        if use_hier_sys:
            assert self._moe_hier_rs_tp_buf is not None and self._moe_hier_rs_dp_buf is not None
            e_q = (rows * self.hidden_size) // 4
            rs_tp_out = self._moe_hier_rs_tp_buf[: 2 * e_q]
            self.tp_comm.reduce_scatter_bf16(moe_local_all.view(-1), output=rs_tp_out)
            rs_dp_out = self._moe_hier_rs_dp_buf[:e_q]
            self.dp_comm.reduce_scatter_bf16(rs_tp_out, output=rs_dp_out)
            if self._aux_stream is not None and self._aux_ev_done is not None:
                torch.npu.current_stream(self.device).wait_event(self._aux_ev_done)
            sh_rs_tp = self._moe_hier_rs_tp_buf[:e_q]
            self.tp_comm.reduce_scatter_bf16(sh_out.view(-1), output=sh_rs_tp)
            rs_dp_out.add_(sh_rs_tp)
            moe_red = self.sub_red_buf[:rows]
            self.tp_comm.all_gather_bf16(rs_dp_out, output=moe_red.view(-1))
            return moe_red
        if self._gmm_mxfp4_enabled and self.dp_size == 2 and self.dp_comm is not None and rows >= 1:
            moe_red = self.sub_red_buf[:rows]
            self.dp_comm.reduce_scatter_bf16(moe_local_all, output=moe_red)
            if self._aux_stream is not None and self._aux_ev_done is not None:
                torch.npu.current_stream(self.device).wait_event(self._aux_ev_done)
            moe_red.add_(sh_out)
            self.tp_comm.all_reduce_bf16(moe_red, output=moe_red)
            return moe_red
        if self._aux_stream is not None and self._aux_ev_done is not None:
            torch.npu.current_stream(self.device).wait_event(self._aux_ev_done)
        dp_lo = self.dp_rank * rows
        moe_local_all[dp_lo : dp_lo + rows].add_(sh_out)
        moe_red_all = self.moe_red_all_buf[:tot_moe_rows]
        self.comm.all_reduce_bf16(moe_local_all, output=moe_red_all)
        return moe_red_all[dp_lo : dp_lo + rows]

    def _run_sp8_ep8_moe_block(
        self,
        x_slice: torch.Tensor,
        *,
        m_chunk: int,
        moe_backend: str,
        gate_weight_f32: torch.Tensor,
        gate_bias_f32: torch.Tensor,
        gate_bias_vl_f32: torch.Tensor | None,
        shared_w13_sp_bf16: torch.Tensor,
        shared_w2_sp_bf16: torch.Tensor,
        experts_w13_mxfp4_nz: torch.Tensor | None,
        experts_w13_mxfp4_sf: torch.Tensor | None,
        experts_w2_mxfp4_nz: torch.Tensor | None,
        experts_w2_mxfp4_sf: torch.Tensor | None,
        top_k: int,
        expert_start_id: int,
        expert_end_id: int,
        sh_buf: torch.Tensor,
        sp_image_mask: torch.Tensor | None = None,
        aux_ffn_sinkhorn: tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor | None,
        ]
        | None = None,
        valid_sp_rows: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sequence-Parallel EP8 MoE (`EP8_AG -> MXFP4 GMM -> EP8_RS`, `Shared_SP` on `_aux_stream`).

        Eliminates redundant 4-lane cross-`SYS` `DP2_AG + DP2_RS + TP4_AR` traffic on
        `2x4 UB + SYS` topologies while running router, MXFP8 activation quantization,
        and `mHC` norms/mixes on `1/4` sequence-parallel shards (`m_chunk = rows // 4`).
        """
        from xengine_worker.ascend_config import mxfp8_router_packed_bytes
        from xengine_worker.kernels_ascend.triton_mhc import (
            is_triton_mhc_available,
            triton_unpack_mxfp8_router,
        )

        self._ensure_dp_moe_fallback_buffers()
        assert (
            self.moe_x_all_buf is not None
            and self.moe_local_all_buf is not None
            and self._moe_dp_packed_loc_buf is not None
            and self._moe_dp_packed_all_buf is not None
            and self._ep8_sp_packed_dp2_buf is not None
            and self._ep8_sp_rs_tp_buf is not None
            and self._moe_pre_x_fp8_buf is not None
            and self._moe_pre_x_sf_buf is not None
            and self._moe_pre_topk_ids_buf is not None
            and self._moe_pre_topk_w_buf is not None
        )
        dp2_moe_rows = m_chunk * self.dp_size
        tot_moe_rows = m_chunk * self.world_size
        x_all_dummy = self.moe_x_all_buf[:tot_moe_rows]
        moe_local_all = self.moe_local_all_buf[:tot_moe_rows]
        sh_sp = sh_buf[:m_chunk]

        if (
            self._aux_stream is not None
            and self._aux_ev_start is not None
            and self._aux_ev_done is not None
        ):
            cur_s = torch.npu.current_stream(self.device)
            self._aux_ev_start.record(cur_s)
            with torch.npu.stream(self._aux_stream):
                self._aux_stream.wait_event(self._aux_ev_start)
                sh_gu = (
                    torch.mm(x_slice, shared_w13_sp_bf16)
                    if shared_w13_sp_bf16.shape[0] == self.hidden_size
                    else torch.matmul(x_slice, shared_w13_sp_bf16.t())
                )
                sh_act = ascend_ops.dsv41_swiglu_limited(sh_gu, swiglu_limit=self.swiglu_limit)
                if shared_w2_sp_bf16.shape[1] == self.hidden_size:
                    torch.mm(sh_act, shared_w2_sp_bf16, out=sh_sp)
                else:
                    torch.matmul(sh_act, shared_w2_sp_bf16.t(), out=sh_sp)
                if aux_ffn_sinkhorn is not None:
                    (
                        s_h,
                        s_fn,
                        s_sc,
                        s_bs,
                        s_pre,
                        s_post,
                        s_comb,
                        s_rstd,
                        s_proj,
                        s_fn_kn,
                    ) = aux_ffn_sinkhorn
                    ascend_ops.mhc_mixes_sinkhorn(
                        s_h,
                        s_fn,
                        s_sc,
                        s_bs,
                        pre_out=s_pre,
                        post_out=s_post,
                        comb_out=s_comb,
                        norm_eps=self.norm_eps,
                        hc_eps=self.hc_eps,
                        sinkhorn_iters=self.hc_sinkhorn_iters,
                        rstd_in=s_rstd,
                        proj_out=s_proj,
                        hc_fn_kn_nd=s_fn_kn,
                        aiv_max_rows=self._aux_mhc_aiv_max_rows,
                        allow_split=self._aux_mhc_allow_split,
                    )
                self._aux_ev_done.record(self._aux_stream)
        else:
            if aux_ffn_sinkhorn is not None:
                (
                    s_h,
                    s_fn,
                    s_sc,
                    s_bs,
                    s_pre,
                    s_post,
                    s_comb,
                    s_rstd,
                    s_proj,
                    s_fn_kn,
                ) = aux_ffn_sinkhorn
                ascend_ops.mhc_mixes_sinkhorn(
                    s_h,
                    s_fn,
                    s_sc,
                    s_bs,
                    pre_out=s_pre,
                    post_out=s_post,
                    comb_out=s_comb,
                    norm_eps=self.norm_eps,
                    hc_eps=self.hc_eps,
                    sinkhorn_iters=self.hc_sinkhorn_iters,
                    rstd_in=s_rstd,
                    proj_out=s_proj,
                    hc_fn_kn_nd=s_fn_kn,
                )
            sh_gu = (
                torch.mm(x_slice, shared_w13_sp_bf16)
                if shared_w13_sp_bf16.shape[0] == self.hidden_size
                else torch.matmul(x_slice, shared_w13_sp_bf16.t())
            )
            sh_act = ascend_ops.dsv41_swiglu_limited(sh_gu, swiglu_limit=self.swiglu_limit)
            if shared_w2_sp_bf16.shape[1] == self.hidden_size:
                torch.mm(sh_act, shared_w2_sp_bf16, out=sh_sp)
            else:
                torch.matmul(sh_act, shared_w2_sp_bf16.t(), out=sh_sp)

        assert is_triton_mhc_available()
        packed_bytes = mxfp8_router_packed_bytes(self.hidden_size, top_k)
        packed_loc = self._moe_dp_packed_loc_buf.view(-1)[: m_chunk * packed_bytes].view(
            m_chunk, packed_bytes
        )
        ascend_ops.dsv41_router_topk_pack_mxfp8(
            x_slice,
            gate_weight_f32,
            gate_bias_f32,
            packed_loc,
            top_k=top_k,
            route_scale=self.routed_scaling_factor,
            valid_rows=valid_sp_rows,
            gate_bias_vl=(gate_bias_vl_f32 if sp_image_mask is not None else None),
            is_image_mask=sp_image_mask,
        )
        packed_dp2 = self._ep8_sp_packed_dp2_buf.view(-1)[: dp2_moe_rows * packed_bytes].view(
            dp2_moe_rows, packed_bytes
        )
        self.dp_comm.all_gather_bytes(packed_loc, output=packed_dp2)
        packed_all = self._moe_dp_packed_all_buf.view(-1)[: tot_moe_rows * packed_bytes].view(
            tot_moe_rows, packed_bytes
        )
        self.tp_comm.all_gather_bytes(packed_dp2, output=packed_all)
        fp8_i8 = self._moe_pre_x_fp8_buf[:tot_moe_rows]
        sf_i8 = self._moe_pre_x_sf_buf[:tot_moe_rows]
        all_topk_ids = self._moe_pre_topk_ids_buf.view(-1)[: tot_moe_rows * top_k].view(
            tot_moe_rows, top_k
        )
        all_topk_w = self._moe_pre_topk_w_buf.view(-1)[: tot_moe_rows * top_k].view(
            tot_moe_rows, top_k
        )
        triton_unpack_mxfp8_router(
            packed_all,
            fp8_i8,
            all_topk_ids,
            all_topk_w,
            hidden=self.hidden_size,
            x_sf_out=sf_i8,
        )
        ascend_ops.dsv41_moe_forward(
            x_all_dummy,
            gate_weight_f32=gate_weight_f32,
            gate_bias_f32=gate_bias_f32,
            shared_w13_bf16=shared_w13_sp_bf16,
            shared_w2_bf16=shared_w2_sp_bf16,
            experts_w13_bf16=None,
            experts_w2_bf16=None,
            experts_w13_packed=None,
            experts_w13_scale=None,
            experts_w2_packed=None,
            experts_w2_scale=None,
            experts_w13_i8=None,
            experts_w13_i8_scale=None,
            experts_w13_i8_scale_f32=None,
            experts_w13_i8_offset=None,
            experts_w2_i8=None,
            experts_w2_i8_scale=None,
            experts_w2_i8_offset=None,
            experts_w13_mxfp4_nz=experts_w13_mxfp4_nz,
            experts_w13_mxfp4_sf=experts_w13_mxfp4_sf,
            experts_w2_mxfp4_nz=experts_w2_mxfp4_nz,
            experts_w2_mxfp4_sf=experts_w2_mxfp4_sf,
            top_k=top_k,
            route_scale=self.routed_scaling_factor,
            swiglu_limit=self.swiglu_limit,
            out=moe_local_all,
            moe_backend=moe_backend,
            expert_start_id=expert_start_id,
            expert_end_id=expert_end_id,
            run_shared=False,
            y_pad_buf=self._moe_y_pad_buf,
            pre_x_fp8=fp8_i8.view(torch.float8_e4m3fn),
            pre_x_sf=sf_i8.view(tot_moe_rows, self.hidden_size // 64, 2).view(torch.float8_e8m0fnu),
            pre_topk_ids=all_topk_ids,
            pre_topk_w=all_topk_w,
        )
        moe_tp_rs = self._ep8_sp_rs_tp_buf[:dp2_moe_rows]
        self.tp_comm.reduce_scatter_bf16(moe_local_all, output=moe_tp_rs)
        moe_slice = self.sub_red_buf[:m_chunk]
        self.dp_comm.reduce_scatter_bf16(moe_tp_rs, output=moe_slice)
        if self._aux_stream is not None and self._aux_ev_done is not None:
            torch.npu.current_stream(self.device).wait_event(self._aux_ev_done)
        return moe_slice, sh_sp

    def _stage_mega_active_mask(
        self,
        *,
        pad_rows: int,
        parity: int,
        active_rows: int | None = None,
        active_indices: np.ndarray | None = None,
    ) -> None:
        """Async H2D stage `[m_chunk]` `DT_INT8` active mask (`1..512 B`) for `aclnnMegaMoe`.

        Caches `(pad_rows, active_rows)` across contiguous steps so steady-state `verify`
        and `decode` loops incur zero CPU/H2D overhead when the mask is unchanged.
        """
        if self._mega_active_mask_npu is None or self._h2d_mega_active_mask_cpu is None:
            return
        m_chunk = (pad_rows + self.tp_size - 1) // self.tp_size
        if m_chunk <= 0 or m_chunk > self._mega_moe_max_tok_per_die:
            return
        if active_indices is None:
            key = (pad_rows, active_rows)
            if self._last_mega_mask_key == key:
                return
            self._last_mega_mask_key = key
        else:
            self._last_mega_mask_key = None
        mask_np = build_mega_moe_active_mask_slice(
            pad_rows,
            self.tp_size,
            self.tp_rank,
            active_rows=active_rows,
            active_indices=active_indices,
        )
        h2d = self._h2d_mega_active_mask_cpu[parity][:m_chunk]
        h2d.copy_(torch.from_numpy(mask_np))
        self._mega_active_mask_npu[:m_chunk].copy_(h2d, non_blocking=True)
