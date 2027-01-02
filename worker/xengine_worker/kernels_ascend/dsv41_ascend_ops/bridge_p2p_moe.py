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

from typing import Any

import torch


from xengine_worker.ascend_config import cube_moe_route_ws_int32_elems
from xengine_worker.kernels_ascend.dsv41_ascend_ops.bridge_mla_mhc import _AscendCOpsBridgeMlaMixin


def _validate_cube_moe_route_ws(
    route_ws: torch.Tensor, *, max_e_loc: int, caller: str
) -> None:
    req = cube_moe_route_ws_int32_elems(max_e_loc)
    if route_ws.dtype != torch.int32:
        raise ValueError(f"{caller} requires int32 route_ws, got {route_ws.dtype}")
    if not route_ws.is_contiguous():
        raise ValueError(f"{caller} requires contiguous route_ws")
    if int(route_ws.numel()) < req:
        raise ValueError(
            f"{caller} route_ws too small for library max_e_loc={max_e_loc}: "
            f"need >= {req} int32 elements, got {int(route_ws.numel())}"
        )


class _AscendCOpsBridge(_AscendCOpsBridgeMlaMixin):
    def has_cube_w8a8_moe(self) -> bool:
        return hasattr(self._lib, "xengine_launch_cube_w8a8_gmm")

    def has_hccs_p2p(self) -> bool:
        return hasattr(self._lib, "xengine_launch_hccs_p2p_allgather") and hasattr(
            self._lib, "xengine_launch_hccs_p2p_reducescatter_bf16"
        )

    def hccs_p2p_allgather(
        self,
        local_in: torch.Tensor,
        out: torch.Tensor,
        peer_ptrs: torch.Tensor,
        epoch: torch.Tensor,
        *,
        rank: int,
        world_size: int,
        chunk_bytes: int,
    ) -> torch.Tensor:
        self._lib.xengine_launch_hccs_p2p_allgather(
            local_in.data_ptr(),
            out.data_ptr(),
            peer_ptrs.data_ptr(),
            epoch.data_ptr(),
            int(rank),
            int(world_size),
            int(chunk_bytes),
            self._async_stream_ptr(local_in.device),
        )
        return out

    def hccs_p2p_reducescatter_bf16(
        self,
        local_in: torch.Tensor,
        out: torch.Tensor,
        peer_ptrs: torch.Tensor,
        epoch: torch.Tensor,
        *,
        rank: int,
        world_size: int,
        slice_elems: int,
    ) -> torch.Tensor:
        self._lib.xengine_launch_hccs_p2p_reducescatter_bf16(
            local_in.data_ptr(),
            out.data_ptr(),
            peer_ptrs.data_ptr(),
            epoch.data_ptr(),
            int(rank),
            int(world_size),
            int(slice_elems),
            self._async_stream_ptr(local_in.device),
        )
        return out

    def has_hccs_p2p_allreduce_bf16(self) -> bool:
        return hasattr(self._lib, "xengine_launch_hccs_p2p_allreduce_bf16")

    def has_hccs_p2p_mc(self) -> bool:
        return hasattr(self._lib, "xengine_launch_hccs_p2p_allgather_mc") and hasattr(
            self._lib, "xengine_launch_hccs_p2p_reducescatter_bf16_mc"
        )

    def has_hccs_p2p_qx_sx(self) -> bool:
        return hasattr(self._lib, "xengine_launch_hccs_p2p_allgather_qx_sx")

    def hccs_p2p_allgather_qx_sx(
        self,
        qx_in: torch.Tensor,
        sx_in: torch.Tensor,
        qx_out: torch.Tensor,
        sx_out: torch.Tensor,
        peer_ptrs: torch.Tensor,
        epoch: torch.Tensor,
        *,
        rank: int,
        world_size: int,
        mhc_rows: int,
        qx_chunk_bytes: int,
        use_mc_layout: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self._lib.xengine_launch_hccs_p2p_allgather_qx_sx(
            qx_in.data_ptr(),
            sx_in.data_ptr(),
            qx_out.data_ptr(),
            sx_out.data_ptr(),
            peer_ptrs.data_ptr(),
            epoch.data_ptr(),
            int(rank),
            int(world_size),
            int(mhc_rows),
            int(qx_chunk_bytes),
            1 if use_mc_layout else 0,
            self._async_stream_ptr(qx_in.device),
        )
        return qx_out, sx_out

    def has_hccs_p2p_bf16_topk(self) -> bool:
        return hasattr(self._lib, "xengine_launch_hccs_p2p_allgather_bf16_topk")

    def hccs_p2p_allgather_bf16_topk(
        self,
        x_in: torch.Tensor,
        ids_in: torch.Tensor,
        w_in: torch.Tensor,
        x_out: torch.Tensor,
        ids_out: torch.Tensor,
        w_out: torch.Tensor,
        peer_ptrs: torch.Tensor,
        epoch: torch.Tensor,
        *,
        rank: int,
        world_size: int,
        meta_elems: int,
        x_chunk_bytes: int,
        use_mc_layout: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._lib.xengine_launch_hccs_p2p_allgather_bf16_topk(
            x_in.data_ptr(),
            ids_in.data_ptr(),
            w_in.data_ptr(),
            x_out.data_ptr(),
            ids_out.data_ptr(),
            w_out.data_ptr(),
            peer_ptrs.data_ptr(),
            epoch.data_ptr(),
            int(rank),
            int(world_size),
            int(meta_elems),
            int(x_chunk_bytes),
            1 if use_mc_layout else 0,
            self._async_stream_ptr(x_in.device),
        )
        return x_out, ids_out, w_out

    def hccs_p2p_allgather_mc(
        self,
        local_in: torch.Tensor,
        out: torch.Tensor,
        peer_ptrs: torch.Tensor,
        epoch: torch.Tensor,
        *,
        rank: int,
        world_size: int,
        chunk_bytes: int,
    ) -> torch.Tensor:
        self._lib.xengine_launch_hccs_p2p_allgather_mc(
            local_in.data_ptr(),
            out.data_ptr(),
            peer_ptrs.data_ptr(),
            epoch.data_ptr(),
            int(rank),
            int(world_size),
            int(chunk_bytes),
            self._async_stream_ptr(local_in.device),
        )
        return out

    def hccs_p2p_reducescatter_bf16_mc(
        self,
        local_in: torch.Tensor,
        out: torch.Tensor,
        peer_ptrs: torch.Tensor,
        epoch: torch.Tensor,
        *,
        rank: int,
        world_size: int,
        slice_elems: int,
    ) -> torch.Tensor:
        self._lib.xengine_launch_hccs_p2p_reducescatter_bf16_mc(
            local_in.data_ptr(),
            out.data_ptr(),
            peer_ptrs.data_ptr(),
            epoch.data_ptr(),
            int(rank),
            int(world_size),
            int(slice_elems),
            self._async_stream_ptr(local_in.device),
        )
        return out

    def hccs_p2p_allreduce_bf16(
        self,
        local_in: torch.Tensor,
        out: torch.Tensor,
        peer_ptrs: torch.Tensor,
        epoch: torch.Tensor,
        *,
        rank: int,
        world_size: int,
        num_elems: int,
    ) -> torch.Tensor:
        self._lib.xengine_launch_hccs_p2p_allreduce_bf16(
            local_in.data_ptr(),
            out.data_ptr(),
            peer_ptrs.data_ptr(),
            epoch.data_ptr(),
            int(rank),
            int(world_size),
            int(num_elems),
            self._async_stream_ptr(local_in.device),
        )
        return out

    def has_mix_w8a8_moe(self) -> bool:
        return hasattr(self._lib, "xengine_launch_mix_w8a8_moe")

    def has_mix_w4a8_moe(self) -> bool:
        from xengine_worker.kernels_ascend.dsv41_ascend_ops.ext_and_gemm import _detect_soc_version

        return (
            self._mix_w4a8 is not None
            and not _detect_soc_version().startswith("Ascend950")
        )

    def has_rawops_bf16_gemm(self) -> bool:
        return self._has_rawops_bf16_gemm

    def has_rawops_w4a8_moe(self) -> bool:
        return self._has_rawops_w4a8_moe

    def rawops_w4a8_moe(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_w: torch.Tensor,
        w13_nz: torch.Tensor,
        w13_sc: torch.Tensor,
        w2_nz: torch.Tensor,
        w2_sc: torch.Tensor,
        num_act: torch.Tensor,
        slot_eid: torch.Tensor,
        slot_cnt: torch.Tensor,
        slot_xsc: torch.Tensor,
        tok_map: torch.Tensor,
        a13_zz: torch.Tensor,
        c13_i32: torch.Tensor,
        a2_zz: torch.Tensor,
        a2_sc: torch.Tensor,
        c2_i32: torch.Tensor,
        out: torch.Tensor,
        *,
        hidden_size: int,
        inter_dim: int,
        e_lo: int,
        e_loc: int,
        top_k: int,
        max_slots: int,
        swiglu_limit: float = 10.0,
        shared_partial: torch.Tensor | None = None,
        shared_gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        planes = 2 if w13_sc.ndim == 3 else 1
        has_shared = 1 if (shared_partial is not None and shared_gate is not None) else 0
        sh_p = shared_partial.data_ptr() if has_shared and shared_partial is not None else 0
        sh_g = shared_gate.data_ptr() if has_shared and shared_gate is not None else 0
        T = int(x.shape[0])
        self._lib.xengine_launch_rawops_moe_w4a8(
            x.data_ptr(),
            topk_ids.data_ptr(),
            topk_w.data_ptr(),
            sh_p,
            sh_g,
            w13_nz.data_ptr(),
            w13_sc.data_ptr(),
            w2_nz.data_ptr(),
            w2_sc.data_ptr(),
            num_act.data_ptr(),
            slot_eid.data_ptr(),
            slot_cnt.data_ptr(),
            slot_xsc.data_ptr(),
            tok_map.data_ptr(),
            a13_zz.data_ptr(),
            c13_i32.data_ptr(),
            a2_zz.data_ptr(),
            a2_sc.data_ptr(),
            c2_i32.data_ptr(),
            out.data_ptr(),
            T,
            int(hidden_size),
            int(inter_dim),
            int(e_lo),
            int(e_loc),
            int(top_k),
            int(max_slots),
            int(planes),
            has_shared,
            float(swiglu_limit),
            self._async_stream_ptr(x.device),
        )
        return out

    def mix_w4a8_moe(
        self,
        x_slice: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_w: torch.Tensor,
        w13_nz: torch.Tensor,
        w13_sc: torch.Tensor,
        w2_nz: torch.Tensor,
        w2_sc: torch.Tensor,
        peer_ptrs: torch.Tensor,
        epoch: torch.Tensor,
        x_pack: torch.Tensor,
        x_ag: torch.Tensor,
        slot_eid: torch.Tensor,
        slot_cnt: torch.Tensor,
        slot_tok: torch.Tensor,
        slot_xsc: torch.Tensor,
        tok_map: torch.Tensor,
        num_act: torch.Tensor,
        route_ws: torch.Tensor,
        a13_zz: torch.Tensor,
        c13_i32: torch.Tensor,
        a2_zz: torch.Tensor,
        a2_sc: torch.Tensor,
        c2_i32: torch.Tensor,
        y_all: torch.Tensor,
        moe_out: torch.Tensor,
        *,
        hidden_size: int,
        inter_dim: int,
        rank: int,
        world_size: int,
        e_lo: int,
        e_loc: int,
        top_k: int,
        max_slots: int,
        swiglu_limit: float = 10.0,
    ) -> torch.Tensor:
        _validate_cube_moe_route_ws(
            route_ws, max_e_loc=self.mix_w4a8_max_e_loc, caller="mix_w4a8_moe"
        )
        if e_loc == 48 and self.mix_w4a8_max_e_loc < 48:
            tmp = torch.empty_like(moe_out)
            for lo in (0, 24):
                s = slice(lo, lo + 24)
                self.mix_w4a8_moe(
                    x_slice,
                    topk_ids,
                    topk_w,
                    w13_nz[s],
                    w13_sc[s],
                    w2_nz[s],
                    w2_sc[s],
                    peer_ptrs,
                    epoch,
                    x_pack,
                    x_ag,
                    slot_eid,
                    slot_cnt,
                    slot_tok,
                    slot_xsc,
                    tok_map,
                    num_act,
                    route_ws,
                    a13_zz,
                    c13_i32,
                    a2_zz,
                    a2_sc,
                    c2_i32,
                    y_all,
                    tmp if lo else moe_out,
                    hidden_size=hidden_size,
                    inter_dim=inter_dim,
                    rank=rank,
                    world_size=world_size,
                    e_lo=e_lo + lo,
                    e_loc=24,
                    top_k=top_k,
                    max_slots=max_slots,
                    swiglu_limit=swiglu_limit,
                )
            return moe_out.add_(tmp)
        planes = 2 if w13_sc.ndim == 3 else 1
        if planes == 2 and (
            not self.has_w4a8_bias
            or inter_dim != 2304
            or hidden_size != 5120
            or w13_sc.shape != (e_loc, 2, 2 * inter_dim)
            or w2_sc.shape != (e_loc, 2, hidden_size)
        ):
            raise ValueError("Expected V4.1 ModelSlim scale/bias planes and W4A8 v2 kernel")
        self._mix_w4a8(
            x_slice.data_ptr(),
            topk_ids.data_ptr(),
            topk_w.data_ptr(),
            w13_nz.data_ptr(),
            w13_sc.data_ptr(),
            w2_nz.data_ptr(),
            w2_sc.data_ptr(),
            peer_ptrs.data_ptr(),
            epoch.data_ptr(),
            x_pack.data_ptr(),
            x_ag.data_ptr(),
            slot_eid.data_ptr(),
            slot_cnt.data_ptr(),
            slot_tok.data_ptr(),
            slot_xsc.data_ptr(),
            tok_map.data_ptr(),
            num_act.data_ptr(),
            route_ws.data_ptr(),
            a13_zz.data_ptr(),
            c13_i32.data_ptr(),
            a2_zz.data_ptr(),
            a2_sc.data_ptr(),
            c2_i32.data_ptr(),
            y_all.data_ptr(),
            moe_out.data_ptr(),
            int(x_slice.shape[0]),
            int(hidden_size),
            int(inter_dim),
            int(rank),
            int(world_size),
            int(e_lo),
            int(e_loc),
            int(top_k),
            int(max_slots),
            *((planes,) if self.has_w4a8_bias else ()),
            float(swiglu_limit),
            self._stream_ptr(x_slice.device),
        )
        return moe_out

    def mix_w8a8_moe(
        self,
        x_slice: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_w: torch.Tensor,
        w13_nz: torch.Tensor,
        w13_sc: torch.Tensor,
        w2_nz: torch.Tensor,
        w2_sc: torch.Tensor,
        peer_ptrs: torch.Tensor,
        epoch: torch.Tensor,
        x_pack: torch.Tensor,
        x_ag: torch.Tensor,
        slot_eid: torch.Tensor,
        slot_cnt: torch.Tensor,
        slot_tok: torch.Tensor,
        slot_xsc: torch.Tensor,
        tok_map: torch.Tensor,
        num_act: torch.Tensor,
        route_ws: torch.Tensor,
        a13_zz: torch.Tensor,
        c13_i32: torch.Tensor,
        a2_zz: torch.Tensor,
        a2_sc: torch.Tensor,
        c2_i32: torch.Tensor,
        y_all: torch.Tensor,
        moe_out: torch.Tensor,
        *,
        hidden_size: int,
        inter_dim: int,
        rank: int,
        world_size: int,
        e_lo: int,
        e_loc: int,
        top_k: int,
        max_slots: int,
        swiglu_limit: float = 10.0,
    ) -> torch.Tensor:
        _validate_cube_moe_route_ws(
            route_ws, max_e_loc=self.mix_w8a8_max_e_loc, caller="mix_w8a8_moe"
        )
        if e_loc == 48 and self.mix_w8a8_max_e_loc < 48:
            tmp = torch.empty_like(moe_out)
            for lo in (0, 24):
                s = slice(lo, lo + 24)
                self.mix_w8a8_moe(
                    x_slice,
                    topk_ids,
                    topk_w,
                    w13_nz[s],
                    w13_sc[s],
                    w2_nz[s],
                    w2_sc[s],
                    peer_ptrs,
                    epoch,
                    x_pack,
                    x_ag,
                    slot_eid,
                    slot_cnt,
                    slot_tok,
                    slot_xsc,
                    tok_map,
                    num_act,
                    route_ws,
                    a13_zz,
                    c13_i32,
                    a2_zz,
                    a2_sc,
                    c2_i32,
                    y_all,
                    tmp if lo else moe_out,
                    hidden_size=hidden_size,
                    inter_dim=inter_dim,
                    rank=rank,
                    world_size=world_size,
                    e_lo=e_lo + lo,
                    e_loc=24,
                    top_k=top_k,
                    max_slots=max_slots,
                    swiglu_limit=swiglu_limit,
                )
            return moe_out.add_(tmp)
        if e_loc > self.mix_w8a8_max_e_loc:
            raise ValueError(
                f"mix_w8a8_moe requires e_loc <= {self.mix_w8a8_max_e_loc}, got {e_loc}"
            )
        self._lib.xengine_launch_mix_w8a8_moe(
            x_slice.data_ptr(),
            topk_ids.data_ptr(),
            topk_w.data_ptr(),
            w13_nz.data_ptr(),
            w13_sc.data_ptr(),
            w2_nz.data_ptr(),
            w2_sc.data_ptr(),
            peer_ptrs.data_ptr(),
            epoch.data_ptr(),
            x_pack.data_ptr(),
            x_ag.data_ptr(),
            slot_eid.data_ptr(),
            slot_cnt.data_ptr(),
            slot_tok.data_ptr(),
            slot_xsc.data_ptr(),
            tok_map.data_ptr(),
            num_act.data_ptr(),
            route_ws.data_ptr(),
            a13_zz.data_ptr(),
            c13_i32.data_ptr(),
            a2_zz.data_ptr(),
            a2_sc.data_ptr(),
            c2_i32.data_ptr(),
            y_all.data_ptr(),
            moe_out.data_ptr(),
            int(x_slice.shape[0]),
            int(hidden_size),
            int(inter_dim),
            int(rank),
            int(world_size),
            int(e_lo),
            int(e_loc),
            int(top_k),
            int(max_slots),
            float(swiglu_limit),
            self._stream_ptr(x_slice.device),
        )
        return moe_out

    def cube_w8a8_gmm(
        self,
        a_zz: torch.Tensor,
        b_nz: torch.Tensor,
        slot_eid: torch.Tensor,
        num_active: torch.Tensor,
        c_i32: torch.Tensor,
        *,
        N: int,
        K: int,
    ) -> torch.Tensor:
        self._lib.xengine_launch_cube_w8a8_gmm(
            a_zz.data_ptr(),
            b_nz.data_ptr(),
            slot_eid.data_ptr(),
            num_active.data_ptr(),
            c_i32.data_ptr(),
            int(N),
            int(K),
            self._stream_ptr(a_zz.device),
        )
        return c_i32

    def cube_moe_quant_pack_meta(
        self,
        x_bf16: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_w: torch.Tensor,
        x_packed_i8: torch.Tensor,
    ) -> None:
        self._lib.xengine_launch_cube_moe_quant_pack_meta(
            x_bf16.data_ptr(),
            topk_ids.data_ptr(),
            topk_w.data_ptr(),
            x_packed_i8.data_ptr(),
            int(x_bf16.shape[0]),
            int(x_bf16.shape[1]),
            int(topk_ids.shape[1]),
            self._stream_ptr(x_bf16.device),
        )

    def cube_moe_route_plan(
        self,
        x_ag_packed_i8: torch.Tensor,
        slot_eid: torch.Tensor,
        slot_count: torch.Tensor,
        slot_tok_idx: torch.Tensor,
        slot_x_sc: torch.Tensor,
        tok_slot_map: torch.Tensor,
        num_active: torch.Tensor,
        route_ws: torch.Tensor,
        *,
        hidden_size: int,
        e_lo: int,
        e_loc: int,
        top_k: int,
        max_slots: int,
    ) -> None:
        if e_loc > self.mix_w8a8_max_e_loc:
            raise ValueError(
                f"cube_moe_route_plan requires e_loc <= {self.mix_w8a8_max_e_loc}, got {e_loc} "
                "(non-P2P route_plan does not implement legacy 24+24 split; rebuild/upgrade "
                "libxengine_ascend_ops.so)"
            )
        _validate_cube_moe_route_ws(
            route_ws, max_e_loc=self.mix_w8a8_max_e_loc, caller="cube_moe_route_plan"
        )
        self._lib.xengine_launch_cube_moe_route_plan(
            x_ag_packed_i8.data_ptr(),
            slot_eid.data_ptr(),
            slot_count.data_ptr(),
            slot_tok_idx.data_ptr(),
            slot_x_sc.data_ptr(),
            tok_slot_map.data_ptr(),
            num_active.data_ptr(),
            route_ws.data_ptr(),
            int(x_ag_packed_i8.shape[0]),
            int(hidden_size),
            int(e_lo),
            int(e_loc),
            int(top_k),
            int(max_slots),
            self._stream_ptr(x_ag_packed_i8.device),
        )

    def cube_moe_gather_a_zz(
        self,
        x_ag_packed_i8: torch.Tensor,
        slot_count: torch.Tensor,
        slot_tok_idx: torch.Tensor,
        num_active: torch.Tensor,
        a_zz: torch.Tensor,
        *,
        hidden_size: int,
    ) -> None:
        self._lib.xengine_launch_cube_moe_gather_a_zz(
            x_ag_packed_i8.data_ptr(),
            slot_count.data_ptr(),
            slot_tok_idx.data_ptr(),
            num_active.data_ptr(),
            a_zz.data_ptr(),
            int(hidden_size),
            self._stream_ptr(x_ag_packed_i8.device),
        )

    def cube_moe_swiglu_quant_a2_zz(
        self,
        c13_i32: torch.Tensor,
        w13_sc: torch.Tensor,
        slot_eid: torch.Tensor,
        slot_count: torch.Tensor,
        slot_x_sc: torch.Tensor,
        num_active: torch.Tensor,
        a2_zz: torch.Tensor,
        a2_sc: torch.Tensor,
        *,
        inter_dim: int,
        swiglu_limit: float = 10.0,
    ) -> None:
        self._lib.xengine_launch_cube_moe_swiglu_quant_a2_zz(
            c13_i32.data_ptr(),
            w13_sc.data_ptr(),
            slot_eid.data_ptr(),
            slot_count.data_ptr(),
            slot_x_sc.data_ptr(),
            num_active.data_ptr(),
            a2_zz.data_ptr(),
            a2_sc.data_ptr(),
            int(inter_dim),
            float(swiglu_limit),
            self._stream_ptr(c13_i32.device),
        )

    def cube_moe_dequant_reduce(
        self,
        c2_i32: torch.Tensor,
        w2_sc: torch.Tensor,
        a2_sc: torch.Tensor,
        slot_eid: torch.Tensor,
        tok_slot_map: torch.Tensor,
        meta_ag: torch.Tensor,
        y_all: torch.Tensor,
        *,
        top_k: int,
    ) -> torch.Tensor:
        self._lib.xengine_launch_cube_moe_dequant_reduce(
            c2_i32.data_ptr(),
            w2_sc.data_ptr(),
            a2_sc.data_ptr(),
            slot_eid.data_ptr(),
            tok_slot_map.data_ptr(),
            meta_ag.data_ptr(),
            y_all.data_ptr(),
            int(y_all.shape[0]),
            int(y_all.shape[1]),
            int(top_k),
            self._stream_ptr(y_all.device),
        )
        return y_all

    def rmsnorm_bf16(
        self,
        x: Any,
        weight: Any,
        out: Any,
        *,
        eps: float = 1.0e-20,
        stream_ptr: int | None = None,
    ) -> Any:
        rows = int(x.numel() // x.shape[-1])
        hidden = int(x.shape[-1])
        s = self._stream_ptr(x.device) if stream_ptr is None else int(stream_ptr)
        self._lib.xengine_launch_rmsnorm_bf16(
            x.data_ptr(),
            weight.data_ptr(),
            out.data_ptr(),
            rows,
            hidden,
            float(eps),
            s,
        )
        return out

    def swiglu_limited_bf16(
        self,
        gate_up: Any,
        out: Any,
        *,
        limit: float = 10.0,
        stream_ptr: int | None = None,
    ) -> Any:
        inter = int(out.shape[-1])
        rows = int(out.numel() // inter)
        s = self._stream_ptr(gate_up.device) if stream_ptr is None else int(stream_ptr)
        self._lib.xengine_launch_swiglu_limited_bf16(
            gate_up.data_ptr(),
            out.data_ptr(),
            rows,
            inter,
            float(limit),
            s,
        )
        return out

    def dynamic_quant_i8(
        self,
        x: Any,
        qx: Any,
        scale: Any,
        *,
        stream_ptr: int | None = None,
    ) -> tuple[Any, Any]:
        k = int(x.shape[-1])
        rows = int(x.numel() // k)
        s = self._stream_ptr(x.device) if stream_ptr is None else int(stream_ptr)
        self._lib.xengine_launch_dynamic_quant_i8(
            x.data_ptr(),
            qx.data_ptr(),
            scale.data_ptr(),
            rows,
            k,
            s,
        )
        return qx, scale

    def cube_bf16_gemm(
        self,
        a: Any,
        b: Any,
        c: Any,
        *,
        batch: int = 1,
        m: int,
        n: int,
        k: int,
        trans_b: bool = False,
        b_is_nz: bool = False,
        out_f32: bool = False,
        stream_ptr: int | None = None,
    ) -> Any:
        if stream_ptr is not None:
            s = int(stream_ptr)
        elif self._cube_gemm_async_safe:
            s = self._async_stream_ptr(a.device)
        else:
            s = self._stream_ptr(a.device)
        tb_flags = (1 if trans_b else 0) | (2 if b_is_nz else 0)
        self._lib.xengine_launch_cube_bf16_gemm(
            a.data_ptr(),
            b.data_ptr(),
            c.data_ptr(),
            int(batch),
            int(m),
            int(n),
            int(k),
            tb_flags,
            1 if out_f32 else 0,
            s,
        )
        return c

    def mix_w8a8_gemm(
        self,
        x_i8: Any,
        w_i8: Any,
        x_sc: Any,
        w_sc: Any,
        ws_i32: Any,
        out: Any,
        *,
        m: int,
        n: int,
        k: int,
        trans_b: bool = True,
        w_sc_is_bf16: bool = True,
        stream_ptr: int | None = None,
    ) -> Any:
        s = self._stream_ptr(x_i8.device) if stream_ptr is None else int(stream_ptr)
        self._lib.xengine_launch_mix_w8a8_gemm(
            x_i8.data_ptr(),
            w_i8.data_ptr(),
            x_sc.data_ptr(),
            w_sc.data_ptr(),
            ws_i32.data_ptr(),
            out.data_ptr(),
            int(m),
            int(n),
            int(k),
            1 if trans_b else 0,
            1 if w_sc_is_bf16 else 0,
            s,
        )
        return out
