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

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch



from xengine_worker.kernels_ascend.qwen4_ascend_ops.bridge_qsa_moe import Qwen4AscendOps

def select_qwen4_wy_cube_scan_blk_sz(n_chunks: int) -> int:
    """Choose super-block size for 2-level Pure-AIC Cube WY-128 prefix scan."""
    nc = int(n_chunks)
    if nc >= 4 and (nc % 4) == 0:
        return 4
    if nc >= 2 and (nc % 2) == 0:
        return 2
    return 1


class Qwen4ApcGdnGraphCache:
    """Stateless multi-segment NPUGraph cache for APC chunked GDN prefill.

    When Ascend C WY Schur kernels are available and `node_tokens == 128`, captures
    Chunk-128 Block-16 Schur + Absorbed-S0 Pruned-M Hillis-Steele Parallel Prefix Scan WY
    Cube+AIV NPUGraphs for all `K in (32, 24, 16, 8, 4, 2, 1)` with fused conv-to-WY
    zero-padded packing, aliased scan/state workspaces, BF16 checkpoint emission, and fused
    WY unpack+gated RMSNorm.
    """

    def __init__(
        self,
        *,
        n_k: int,
        n_v: int,
        device: torch.device,
        node_tokens: int = 128,
        seg_counts: tuple[int, ...] = (32, 24, 16, 8, 4, 2, 1),
        ops: Qwen4AscendOps | None = None,
        allow_cube_wy: bool = True,
        enable_batched_multi_seq: bool = False,
        short_scan_limit: int = 8,
    ) -> None:
        self.n_k = int(n_k)
        self.n_v = int(n_v)
        self.device = device
        self.node_tokens = int(node_tokens)
        self.seg_counts = tuple(sorted((int(k) for k in seg_counts if int(k) > 0), reverse=True))
        self._ops = ops
        self.use_wy_graphs = bool(
            ops is not None
            and getattr(ops, "has_gdn_wy_kernels", False)
            and self.node_tokens == 128
            and self.n_k > 0
            and self.n_v > 0
            and (self.n_v % self.n_k) == 0
            and self.n_v <= 32
        )
        self.use_wy_fused_io = bool(
            self.use_wy_graphs
            and ops is not None
            and getattr(ops, "has_gdn_wy_fused_kernels", False)
        )
        self.use_wy_cube_schur_wu = bool(
            allow_cube_wy
            and self.use_wy_fused_io
            and ops is not None
            and getattr(ops, "has_gdn_wy_cube_schur_wu", False)
        )
        self.use_wy_cube_scan = bool(
            allow_cube_wy
            and self.use_wy_cube_schur_wu
            and ops is not None
            and getattr(ops, "has_gdn_wy_cube_scan", False)
        )
        self.enable_batched_multi_seq = bool(
            enable_batched_multi_seq and self.use_wy_fused_io and not self.use_wy_cube_scan
        )
        self.short_scan_limit = int(short_scan_limit)
        max_k = self.seg_counts[0] if self.seg_counts else 1
        max_tok = max_k * self.node_tokens
        self.s_in_buf = torch.zeros((1, self.n_v, 128, 128), dtype=torch.bfloat16, device=device)
        self.len_seg_t = torch.tensor([self.node_tokens], dtype=torch.int32, device=device)
        self.wy_k_set: set[int] = set()
        self.wy_chunk_keep_mask: torch.Tensor | None = None
        if self.use_wy_graphs:
            max_chunks = max_k
            bnk_max = max_chunks * self.n_k
            bnv_max = max_chunks * self.n_v
            # Keep every BMM input 100% contiguous (CANN aclnnBmm inserts hidden contiguous
            # copies on strided batch views, adding +0.56..0.88 ms/36L).
            self.wy_zero128 = torch.zeros((128, 128), dtype=torch.bfloat16, device=device)
            self.wy_eye64 = (
                torch.eye(64, dtype=torch.bfloat16, device=device)
                if self.use_wy_cube_scan
                else None
            )
            self.wy_g_diag16 = (
                torch.zeros((bnv_max, 16, 16), dtype=torch.bfloat16, device=device)
                if self.use_wy_cube_scan
                else None
            )
            if self.enable_batched_multi_seq:
                self.wy_chunk_keep_mask = torch.ones(
                    (max_chunks, 1, 1, 1), dtype=torch.bfloat16, device=device
                )
            if self.use_wy_fused_io:
                # Contiguous wy_k_nk + contiguous stacked [k_nk; q_nk] fuses kk+qk into 1 BMM
                # (0.321 ms vs 0.860 ms) with zero strided BMM inputs.
                self.wy_kq_nk = torch.empty((bnk_max, 256, 128), dtype=torch.bfloat16, device=device)
                self.wy_q_nk = self.wy_kq_nk[:, 128:, :]
                self.wy_k_nk = torch.empty((bnk_max, 128, 128), dtype=torch.bfloat16, device=device)
                self.wy_kkqk = torch.empty((bnk_max, 256, 128), dtype=torch.bfloat16, device=device)
                self.wy_kk = self.wy_kkqk[:, :128, :]
                self.wy_qk = self.wy_kkqk[:, 128:, :]
            else:
                self.wy_kq_nk = None
                self.wy_kkqk = None
                self.wy_q_nk = torch.empty((bnk_max, 128, 128), dtype=torch.bfloat16, device=device)
                self.wy_k_nk = torch.empty((bnk_max, 128, 128), dtype=torch.bfloat16, device=device)
                self.wy_kk = torch.empty((bnk_max, 128, 128), dtype=torch.bfloat16, device=device)
                self.wy_qk = torch.empty((bnk_max, 128, 128), dtype=torch.bfloat16, device=device)
            self.wy_q_decay = torch.empty((bnv_max, 128, 128), dtype=torch.bfloat16, device=device)
            self.wy_w = torch.empty((bnv_max, 128, 128), dtype=torch.bfloat16, device=device)
            self.wy_y1 = torch.empty((bnv_max, 128, 128), dtype=torch.bfloat16, device=device)
            self.wy_k_beta = torch.empty((bnv_max, 128, 128), dtype=torch.bfloat16, device=device)
            self.wy_v_beta = torch.empty((bnv_max, 128, 128), dtype=torch.bfloat16, device=device)
            self.wy_k_decay = torch.empty((max_chunks, self.n_v, 128, 128), dtype=torch.bfloat16, device=device)
            self.wy_g_cum = torch.empty((max_chunks, self.n_v, 128), dtype=torch.float32, device=device)
            self.wy_beta = torch.empty((max_chunks, self.n_v, 128), dtype=torch.float32, device=device)
            self.wy_g_last_exp = torch.empty((max_chunks, self.n_v, 1, 1), dtype=torch.bfloat16, device=device)
            self.wy_qkc = torch.empty((bnv_max, 128, 128), dtype=torch.bfloat16, device=device)
            # Block-16 -> 32 -> 64 -> 128 Schur complement buffers
            self.wy_t16_even = torch.empty((bnv_max * 4, 16, 16), dtype=torch.bfloat16, device=device)
            self.wy_t16_odd = torch.empty((bnv_max * 4, 16, 16), dtype=torch.bfloat16, device=device)
            self.wy_nb16 = torch.empty((bnv_max * 4, 16, 16), dtype=torch.bfloat16, device=device)
            self.wy_nb32 = torch.empty((bnv_max * 2, 32, 32), dtype=torch.bfloat16, device=device)
            self.wy_nb64 = torch.empty((bnv_max, 64, 64), dtype=torch.bfloat16, device=device)
            if not self.use_wy_cube_schur_wu:
                self.wy_tmp16 = torch.empty((bnv_max * 4, 16, 16), dtype=torch.bfloat16, device=device)
                self.wy_off16 = torch.empty((bnv_max * 4, 16, 16), dtype=torch.bfloat16, device=device)
                self.wy_t32_even = torch.empty((bnv_max * 2, 32, 32), dtype=torch.bfloat16, device=device)
                self.wy_t32_odd = torch.empty((bnv_max * 2, 32, 32), dtype=torch.bfloat16, device=device)
                self.wy_tmp32 = torch.empty((bnv_max * 2, 32, 32), dtype=torch.bfloat16, device=device)
                self.wy_off32 = torch.empty((bnv_max * 2, 32, 32), dtype=torch.bfloat16, device=device)
                self.wy_t64_even = torch.empty((bnv_max, 64, 64), dtype=torch.bfloat16, device=device)
                self.wy_t64_odd = torch.empty((bnv_max, 64, 64), dtype=torch.bfloat16, device=device)
                self.wy_tmp64 = torch.empty((bnv_max, 64, 64), dtype=torch.bfloat16, device=device)
                self.wy_off64 = torch.empty((bnv_max, 64, 64), dtype=torch.bfloat16, device=device)
            self.wy_t128 = torch.empty((bnv_max, 128, 128), dtype=torch.bfloat16, device=device)
            self.wy_u = torch.empty((bnv_max, 128, 128), dtype=torch.bfloat16, device=device)
            # Single contiguous state buffer [S_0, S_1, ..., S_{max_chunks}] so
            # wy_s_chunks = [S_0..S_{nc-1}] and wy_s_out_bf16 = [S_1..S_{nc}] alias zero-copy.
            self.wy_s_all = torch.empty(
                (max_chunks + 1, self.n_v, 128, 128), dtype=torch.bfloat16, device=device
            )
            self.wy_s_chunks = self.wy_s_all[:max_chunks]
            self.wy_s_out_bf16 = self.wy_s_all[1:]
            self.s_out_buf = self.wy_s_out_bf16
            if not self.use_wy_cube_scan:
                self.wy_vn = torch.empty((max_chunks, self.n_v, 128, 128), dtype=torch.bfloat16, device=device)
                self.wy_tmp_vn = torch.empty((self.n_v, 128, 128), dtype=torch.bfloat16, device=device)
                self.wy_tmp_ds = torch.empty((self.n_v, 128, 128), dtype=torch.bfloat16, device=device)
                self.wy_y2 = torch.empty((bnv_max, 128, 128), dtype=torch.bfloat16, device=device)
            else:
                self.wy_vn = None
                self.wy_tmp_vn = None
                self.wy_tmp_ds = None
                self.wy_y2 = None
            self.wy_eye = (
                torch.eye(128, dtype=torch.bfloat16, device=device)
                .view(1, 1, 128, 128)
                .expand(max_chunks, self.n_v, 128, 128)
                .contiguous()
                if not self.use_wy_fused_io
                else None
            )
            self.y_out_buf = torch.empty((0,), dtype=torch.bfloat16, device=device)
            self.q_buf = torch.empty((0,), dtype=torch.bfloat16, device=device)
            self.k_buf = torch.empty((0,), dtype=torch.bfloat16, device=device)
            self.v_buf = torch.empty((0,), dtype=torch.bfloat16, device=device)
            self.beta_buf = torch.empty((0,), dtype=torch.bfloat16, device=device)
            self.g_buf = torch.empty((0,), dtype=torch.float32, device=device)
        else:
            self.y_out_buf = torch.empty((max_tok, self.n_v, 128), dtype=torch.bfloat16, device=device)
            self.s_out_buf = torch.empty((max_k, self.n_v, 128, 128), dtype=torch.float32, device=device)
            self.q_buf = torch.empty((max_tok, self.n_k, 128), dtype=torch.bfloat16, device=device)
            self.k_buf = torch.empty((max_tok, self.n_k, 128), dtype=torch.bfloat16, device=device)
            self.v_buf = torch.empty((max_tok, self.n_v, 128), dtype=torch.bfloat16, device=device)
            self.beta_buf = torch.empty((max_tok, self.n_v), dtype=torch.bfloat16, device=device)
            self.g_buf = torch.empty((max_tok, self.n_v), dtype=torch.float32, device=device)
        self.graphs: dict[int, Any] = {}
        self.short_scan_graphs: dict[tuple[int, int], Any] = {}

    def clear(self) -> None:
        self.graphs.clear()
        self.short_scan_graphs.clear()
        self.wy_k_set.clear()

    def get_wy_graph(self, graph_k: int, max_seq_chunks: int) -> Any:
        if (
            self.short_scan_limit > 0
            and max_seq_chunks <= self.short_scan_limit
            and (graph_k, self.short_scan_limit) in self.short_scan_graphs
        ):
            return self.short_scan_graphs[(graph_k, self.short_scan_limit)]
        return self.graphs[graph_k]

    def capture(self, *, graph_pool: Any = None) -> None:
        import torch_npu

        self.graphs.clear()
        self.short_scan_graphs.clear()
        self.wy_k_set.clear()
        nt = self.node_tokens
        scale = 128.0**-0.5

        self.s_in_buf.zero_()

        wy_ops: Qwen4AscendOps | None = None
        if self.use_wy_graphs:
            assert self._ops is not None
            wy_ops = self._ops
            if self.wy_kq_nk is not None:
                self.wy_kq_nk.zero_()
            else:
                self.wy_q_nk.zero_()
            self.wy_k_nk.zero_()
            self.wy_k_beta.zero_()
            self.wy_v_beta.zero_()
            self.wy_k_decay.zero_()
            self.wy_q_decay.zero_()
            self.wy_g_cum.zero_()
            self.wy_beta.zero_()
            self.wy_g_last_exp.fill_(1.0)
            if self.wy_chunk_keep_mask is not None:
                self.wy_chunk_keep_mask.fill_(1.0)
            if self.wy_g_diag16 is not None:
                self.wy_g_diag16.copy_(
                    torch.eye(16, dtype=torch.bfloat16, device=self.device)
                    .unsqueeze(0)
                    .expand_as(self.wy_g_diag16)
                )
        else:
            self.q_buf.zero_()
            self.k_buf.zero_()
            self.v_buf.zero_()
            self.beta_buf.zero_()
            self.g_buf.zero_()

        for kseg in self.seg_counts:
            if self.use_wy_graphs:
                assert wy_ops is not None

                def _make_wy_body(
                    _k: int = kseg,
                    _scan_lim: int = kseg,
                    _ops: Qwen4AscendOps = wy_ops,
                ) -> Callable[[], None]:
                    def _wy_body() -> None:
                        nc = _k
                        scan_lim = min(nc, _scan_lim)
                        bnk = nc * self.n_k
                        bnv = nc * self.n_v
                        q_nk = self.wy_q_nk[:bnk]
                        k_nk = self.wy_k_nk[:bnk]
                        kk = self.wy_kk[:bnk]
                        qk = self.wy_qk[:bnk]
                        if self.wy_kq_nk is not None and self.wy_kkqk is not None:
                            torch.bmm(
                                self.wy_kq_nk[:bnk],
                                k_nk.transpose(1, 2),
                                out=self.wy_kkqk[:bnk],
                            )
                        else:
                            torch.bmm(k_nk, k_nk.transpose(1, 2), out=kk)
                            torch.bmm(q_nk, k_nk.transpose(1, 2), out=qk)
                        _ops.gdn_wy128_prep_schur(
                            kk,
                            qk,
                            self.wy_g_cum[:nc],
                            self.wy_beta[:nc],
                            self.wy_qkc[:bnv],
                            self.wy_t16_even[: bnv * 4],
                            self.wy_t16_odd[: bnv * 4],
                            self.wy_nb16[: bnv * 4],
                            self.wy_nb32[: bnv * 2],
                            self.wy_nb64[:bnv],
                            n_chunks=nc,
                            n_k=self.n_k,
                            n_v=self.n_v,
                            scale=scale,
                        )
                        if self.use_wy_cube_schur_wu:
                            # Single pure-AIC Cube kernel fuses Schur 16->32->64->128 + W & U
                            # in L1 FRACTAL_NZ (11 launches -> 1 launch, zero GM intermediates).
                            _ops.gdn_wy128_schur_wu_cube(
                                self.wy_zero128,
                                self.wy_t16_even[: bnv * 4],
                                self.wy_t16_odd[: bnv * 4],
                                self.wy_nb16[: bnv * 4],
                                self.wy_nb32[: bnv * 2],
                                self.wy_nb64[:bnv],
                                self.wy_k_beta[:bnv],
                                self.wy_v_beta[:bnv],
                                self.wy_w[:bnv],
                                self.wy_u[:bnv],
                                num_mats=bnv,
                            )
                        else:
                            # Schur merge 16 -> 32 -> 64 -> 128
                            m16 = bnv * 4
                            torch.bmm(
                                self.wy_nb16[:m16], self.wy_t16_even[:m16], out=self.wy_tmp16[:m16]
                            )
                            torch.bmm(
                                self.wy_t16_odd[:m16], self.wy_tmp16[:m16], out=self.wy_off16[:m16]
                            )
                            m32 = bnv * 2
                            _ops.gdn_wy_pack_2x2_tril(
                                self.wy_t16_even[:m16],
                                self.wy_t16_odd[:m16],
                                self.wy_off16[:m16],
                                self.wy_t32_even[:m32],
                                dst_odd=self.wy_t32_odd[:m32],
                                num_mats=m16,
                                s=16,
                            )
                            torch.bmm(
                                self.wy_nb32[:m32], self.wy_t32_even[:m32], out=self.wy_tmp32[:m32]
                            )
                            torch.bmm(
                                self.wy_t32_odd[:m32], self.wy_tmp32[:m32], out=self.wy_off32[:m32]
                            )
                            _ops.gdn_wy_pack_2x2_tril(
                                self.wy_t32_even[:m32],
                                self.wy_t32_odd[:m32],
                                self.wy_off32[:m32],
                                self.wy_t64_even[:bnv],
                                dst_odd=self.wy_t64_odd[:bnv],
                                num_mats=m32,
                                s=32,
                            )
                            torch.bmm(
                                self.wy_nb64[:bnv], self.wy_t64_even[:bnv], out=self.wy_tmp64[:bnv]
                            )
                            torch.bmm(
                                self.wy_t64_odd[:bnv], self.wy_tmp64[:bnv], out=self.wy_off64[:bnv]
                            )
                            _ops.gdn_wy_pack_2x2_tril(
                                self.wy_t64_even[:bnv],
                                self.wy_t64_odd[:bnv],
                                self.wy_off64[:bnv],
                                self.wy_t128[:bnv],
                                num_mats=bnv,
                                s=64,
                            )
                            torch.bmm(self.wy_t128[:bnv], self.wy_k_beta[:bnv], out=self.wy_w[:bnv])
                            torch.bmm(self.wy_t128[:bnv], self.wy_v_beta[:bnv], out=self.wy_u[:bnv])
                        if self.use_wy_cube_scan:
                            assert self.wy_eye64 is not None and self.wy_g_diag16 is not None
                            blk_sz = select_qwen4_wy_cube_scan_blk_sz(nc)
                            _ops.gdn_wy128_mb_blk_reduce_cube(
                                self.wy_zero128,
                                self.wy_eye64,
                                self.wy_g_diag16[:bnv],
                                self.wy_w[:bnv],
                                self.wy_u[:bnv],
                                self.wy_k_decay[:nc].view(bnv, 128, 128),
                                self.s_in_buf[0],
                                self.wy_s_all[: nc + 1].view((nc + 1) * self.n_v, 128, 128),
                                self.wy_t128[:bnv],
                                n_chunks=nc,
                                n_v=self.n_v,
                                blk_sz=blk_sz,
                            )
                            if nc // blk_sz > 1:
                                _ops.gdn_wy128_blk_scan_cube(
                                    self.wy_eye64,
                                    self.wy_t128[:bnv],
                                    self.wy_s_all[: nc + 1].view((nc + 1) * self.n_v, 128, 128),
                                    self.s_in_buf[0],
                                    n_chunks=nc,
                                    n_v=self.n_v,
                                    blk_sz=blk_sz,
                                )
                            _ops.gdn_wy128_prop_vny_cube(
                                self.wy_eye64,
                                self.wy_w[:bnv],
                                self.wy_u[:bnv],
                                self.wy_q_decay[:bnv],
                                self.wy_qkc[:bnv],
                                self.wy_t128[:bnv],
                                self.wy_s_all[: nc + 1].view((nc + 1) * self.n_v, 128, 128),
                                self.wy_y1[:bnv],
                                n_chunks=nc,
                                n_v=self.n_v,
                                blk_sz=blk_sz,
                            )
                            return
                        if nc == 1:
                            s_cur = self.s_in_buf[0]
                            self.wy_s_chunks[0].copy_(s_cur)
                            torch.bmm(self.wy_w[:bnv], s_cur.transpose(1, 2), out=self.wy_tmp_vn)
                            torch.sub(self.wy_u[:bnv], self.wy_tmp_vn, out=self.wy_vn[0])
                            torch.bmm(
                                self.wy_vn[0].transpose(1, 2),
                                self.wy_k_decay[0],
                                out=self.wy_tmp_ds,
                            )
                            s_cur.mul_(self.wy_g_last_exp[0]).add_(self.wy_tmp_ds)
                            self.wy_s_out_bf16[0].copy_(s_cur)
                            s_in_flat = self.wy_s_chunks[:nc].view(bnv, 128, 128)
                        else:
                            # Absorbed-S0 + Pruned-M In-Place Zero-Copy Hillis-Steele Parallel Prefix
                            # Scan: writes B directly into wy_s_out_bf16[:nc] and updates [step:nc]
                            # in-place after each BMM, eliminating all O(log nc) prefix copy_ calls.
                            m_a = self.wy_t128[:bnv].view(nc, self.n_v, 128, 128)
                            m_b = self.wy_v_beta[:bnv].view(nc, self.n_v, 128, 128)
                            tmp_b = self.wy_y2[:bnv].view(nc, self.n_v, 128, 128)
                            s_scan = self.wy_s_out_bf16[:nc]
                            kd_flat = self.wy_k_decay[:nc].view(bnv, 128, 128)
                            torch.bmm(
                                self.wy_w[:bnv].transpose(1, 2), kd_flat, out=m_a.view(bnv, 128, 128)
                            )
                            fuse_keep_mask_in_nad = bool(
                                self.use_wy_fused_io
                                and self.wy_chunk_keep_mask is not None
                                and _ops.has_gdn_wy_neg_add_diag_masked
                            )
                            if self.use_wy_fused_io:
                                _ops.gdn_wy_neg_add_diag(
                                    m_a.view(bnv, 128, 128),
                                    self.wy_g_last_exp[:nc],
                                    num_mats=bnv,
                                    keep_mask=(
                                        self.wy_chunk_keep_mask[:nc]
                                        if fuse_keep_mask_in_nad
                                        else None
                                    ),
                                    n_v=self.n_v,
                                )
                            else:
                                assert self.wy_eye is not None
                                m_a.neg_().add_(self.wy_eye[:nc] * self.wy_g_last_exp[:nc])
                            torch.bmm(
                                self.wy_u[:bnv].transpose(1, 2),
                                kd_flat,
                                out=s_scan.view(bnv, 128, 128),
                            )
                            self.wy_s_all[0].copy_(self.s_in_buf[0])
                            # Absorb S_0 into chunk 0 (s_scan[0] <- S_0 @ M_0 + B_0 = S_1).
                            # Chunk 0 always has keep_mask[0] == 1.0 in batched WY prefill.
                            torch.bmm(self.s_in_buf[0], m_a[0], out=self.wy_tmp_ds)
                            s_scan[0].add_(self.wy_tmp_ds)
                            if self.wy_chunk_keep_mask is not None and not fuse_keep_mask_in_nad:
                                m_a.mul_(self.wy_chunk_keep_mask[:nc])
                            cur_m, nxt_m = m_a, m_b
                            step = 1
                            while step < scan_lim:
                                n_rem = nc - step
                                rem_bnv = n_rem * self.n_v
                                torch.bmm(
                                    s_scan[:n_rem].view(rem_bnv, 128, 128),
                                    cur_m[step:].view(rem_bnv, 128, 128),
                                    out=tmp_b[:n_rem].view(rem_bnv, 128, 128),
                                )
                                s_scan[step:].add_(tmp_b[:n_rem])
                                if step * 2 < scan_lim:
                                    m_start = step * 2
                                    m_rem = nc - m_start
                                    m_bnv = m_rem * self.n_v
                                    torch.bmm(
                                        cur_m[step : nc - step].view(m_bnv, 128, 128),
                                        cur_m[m_start:].view(m_bnv, 128, 128),
                                        out=nxt_m[m_start:].view(m_bnv, 128, 128),
                                    )
                                    cur_m, nxt_m = nxt_m, cur_m
                                step *= 2
                            self.s_in_buf[0].copy_(s_scan[nc - 1])
                            if self.wy_chunk_keep_mask is not None:
                                s_in_work = self.wy_v_beta[:bnv].view(nc, self.n_v, 128, 128)
                                torch.mul(
                                    self.wy_s_chunks[:nc],
                                    self.wy_chunk_keep_mask[:nc],
                                    out=s_in_work,
                                )
                                s_in_flat = s_in_work.view(bnv, 128, 128)
                            else:
                                s_in_flat = self.wy_s_chunks[:nc].view(bnv, 128, 128)
                            torch.bmm(
                                self.wy_w[:bnv],
                                s_in_flat.transpose(1, 2),
                                out=self.wy_t128[:bnv],
                            )
                            torch.sub(
                                self.wy_u[:bnv],
                                self.wy_t128[:bnv],
                                out=self.wy_vn[:nc].view(bnv, 128, 128),
                            )
                        torch.bmm(
                            self.wy_q_decay[:bnv],
                            s_in_flat.transpose(1, 2),
                            out=self.wy_y1[:bnv],
                        )
                        torch.bmm(
                            self.wy_qkc[:bnv],
                            self.wy_vn[:nc].view(bnv, 128, 128),
                            out=self.wy_y2[:bnv],
                        )

                    return _wy_body

                def _capture_one(body_fn: Callable[[], None]) -> Any:
                    body_fn()
                    torch.npu.synchronize(self.device)
                    gr = torch.npu.NPUGraph()
                    ctx = (
                        torch.npu.graph(gr, pool=graph_pool)
                        if graph_pool is not None
                        else torch.npu.graph(gr)
                    )
                    with ctx:
                        body_fn()
                    gr.replay()
                    torch.npu.synchronize(self.device)
                    return gr

                self.graphs[kseg] = _capture_one(_make_wy_body(kseg, kseg, wy_ops))
                self.wy_k_set.add(kseg)
                if (
                    self.enable_batched_multi_seq
                    and self.short_scan_limit > 1
                    and kseg > self.short_scan_limit
                ):
                    self.short_scan_graphs[(kseg, self.short_scan_limit)] = _capture_one(
                        _make_wy_body(kseg, self.short_scan_limit, wy_ops)
                    )
                continue

            def _body(_k: int = kseg) -> None:
                cur = self.s_in_buf
                ys_list: list[torch.Tensor] = []
                cs_list: list[torch.Tensor] = []
                for idx in range(_k):
                    b0 = idx * nt
                    b1 = b0 + nt
                    ys, cur = torch_npu.npu_chunk_gated_delta_rule(
                        self.q_buf[b0:b1],
                        self.k_buf[b0:b1],
                        self.v_buf[b0:b1],
                        beta=self.beta_buf[b0:b1],
                        initial_state=cur,
                        actual_seq_lengths=self.len_seg_t,
                        scale=scale,
                        g=self.g_buf[b0:b1],
                    )
                    ys_list.append(ys)
                    cs_list.append(cur)
                if _k == 1:
                    self.y_out_buf[:nt].copy_(ys_list[0])
                    self.s_out_buf[0].copy_(cs_list[0][0])
                else:
                    torch.cat(ys_list, dim=0, out=self.y_out_buf[: _k * nt])
                    self.s_out_buf[:_k].copy_(torch.cat(cs_list, dim=0))
                self.s_in_buf[0].copy_(cur[0])

            _body()
            torch.npu.synchronize(self.device)
            gr = torch.npu.NPUGraph()
            ctx = (
                torch.npu.graph(gr, pool=graph_pool)
                if graph_pool is not None
                else torch.npu.graph(gr)
            )
            with ctx:
                _body()
            gr.replay()
            torch.npu.synchronize(self.device)
            self.graphs[kseg] = gr


def qwen4_gdn_chunk_prefill_npu(
    ops: Qwen4AscendOps,
    qkv_conv: torch.Tensor,
    qkvzba: torch.Tensor,
    ssm_states: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    req_slots_list: list[int],
    q_lens_list: list[int],
    start_pos_list: list[int],
    *,
    n_k: int,
    n_v: int,
    conv_dim: int,
    eps: float = 1.0e-6,
    gate_is_sigmoid: bool = True,
    actual_seq_lengths_npu: torch.Tensor | None = None,
    q_l2_buf: torch.Tensor | None = None,
    k_l2_buf: torch.Tensor | None = None,
    v_in_buf: torch.Tensor | None = None,
    beta_buf: torch.Tensor | None = None,
    g_buf: torch.Tensor | None = None,
    init_states_buf: torch.Tensor | None = None,
    out_buf: torch.Tensor | None = None,
    y_chunk_buf: torch.Tensor | None = None,
    apc_gdn_segments: list[tuple[int, int, list[tuple[int, int, int, torch.Tensor]]]] | None = None,
    apc_save_ssm_states: torch.Tensor | None = None,
    apc_gdn_graph_cache: Qwen4ApcGdnGraphCache | None = None,
    apc_gdn_chunk_plans: list[list[tuple[str, int, int, int, int, int, torch.Tensor | None]]] | None = None,
    apc_gdn_all_wy: bool = False,
    allow_cann_chunk_gdn: bool = True,
    positions_npu: torch.Tensor | None = None,
) -> torch.Tensor:
    """Prefill GDN via CANN `npu_chunk_gated_delta_rule` (Cube+Vector), Fused WY, or AOT recurrence."""
    total_tokens = int(qkv_conv.shape[0])
    device = qkv_conv.device
    scale = 128.0**-0.5

    # Fast path: single-pass Fused Conv-to-WY Parallel-Scan + WY-to-GatedRMSNorm
    # Completely skips gdn_prefill_prep, intermediate q/k/v/beta/g/y_chunk GM traffic,
    # and standalone gdn_rmsnorm_gated.
    if (
        apc_gdn_segments is not None
        and apc_save_ssm_states is not None
        and apc_gdn_graph_cache is not None
        and apc_gdn_graph_cache.use_wy_fused_io
        and bool(apc_gdn_graph_cache.graphs)
        and apc_gdn_chunk_plans is not None
        and len(apc_gdn_chunk_plans) == len(apc_gdn_segments)
        and apc_gdn_all_wy
    ):
        cache = apc_gdn_graph_cache
        if cache.wy_chunk_keep_mask is not None:
            cache.wy_chunk_keep_mask.fill_(1.0)
        out = (
            out_buf[:total_tokens]
            if out_buf is not None
            else torch.empty((total_tokens, n_v, 128), dtype=torch.bfloat16, device=device)
        )
        for (slot, spos, segments), chunk_plan in zip(
            apc_gdn_segments, apc_gdn_chunk_plans, strict=True
        ):
            if spos == 0:
                cache.s_in_buf.zero_()
            else:
                cache.s_in_buf[0].copy_(ssm_states[slot])
            last_valid_seg_idx = 0
            for _mode, seg_idx, seg_count, graph_k, n_ckpts, contig_cid0, ckpt_idx_t in chunk_plan:
                b0 = segments[seg_idx][0]
                b1 = segments[seg_idx + seg_count - 1][1]
                n_tok = b1 - b0
                ops.gdn_wy_pack_from_conv(
                    qkv_conv[b0:b1],
                    qkvzba[b0:b1],
                    a_log,
                    dt_bias,
                    cache.wy_q_nk,
                    cache.wy_k_nk,
                    cache.wy_k_beta,
                    cache.wy_v_beta,
                    cache.wy_k_decay,
                    cache.wy_q_decay,
                    cache.wy_g_cum,
                    cache.wy_beta,
                    cache.wy_g_last_exp,
                    g_diag16_out=cache.wy_g_diag16 if cache.use_wy_cube_scan else None,
                    valid_tokens=n_tok,
                    n_chunks=graph_k,
                    n_k=n_k,
                    n_v=n_v,
                    conv_dim=conv_dim,
                    scale=scale,
                )
                cache.graphs[graph_k].replay()
                ops.gdn_wy_unpack_add_rmsnorm_gated(
                    cache.wy_y1,
                    None if cache.use_wy_cube_scan else cache.wy_y2,
                    qkvzba[b0:b1],
                    norm_w,
                    out[b0:b1],
                    valid_tokens=n_tok,
                    n_chunks=graph_k,
                    n_v=n_v,
                    conv_dim=conv_dim,
                    eps=eps,
                    gate_is_sigmoid=gate_is_sigmoid,
                )
                if n_ckpts == 1 and contig_cid0 >= 0:
                    apc_save_ssm_states[contig_cid0].copy_(cache.s_out_buf[0])
                elif n_ckpts > 1 and contig_cid0 >= 0:
                    apc_save_ssm_states[contig_cid0 : contig_cid0 + n_ckpts].copy_(
                        cache.s_out_buf[:n_ckpts]
                    )
                elif n_ckpts > 0 and ckpt_idx_t is not None:
                    apc_save_ssm_states.index_copy_(
                        0, ckpt_idx_t, cache.s_out_buf[:n_ckpts].to(apc_save_ssm_states.dtype)
                    )
                last_valid_seg_idx = seg_count - 1
            ssm_states[slot].copy_(cache.s_out_buf[last_valid_seg_idx])
        return out.view(total_tokens, n_v * 128)

    if not allow_cann_chunk_gdn:
        out = (
            out_buf[:total_tokens]
            if out_buf is not None
            else torch.empty((total_tokens, n_v, 128), dtype=torch.bfloat16, device=device)
        )

        def _run_aot_segment(
            slot: int,
            seg_beg: int,
            seg_end: int,
            seg_start_pos: int,
            ckpt_id: int,
        ) -> None:
            seg_len = seg_end - seg_beg
            if seg_len <= 0:
                return
            qsl_1 = torch.tensor([0, seg_len], dtype=torch.int32, device=device)
            slot_1 = torch.tensor([slot], dtype=torch.int32, device=device)
            pos_seg = (
                positions_npu[seg_beg:seg_end]
                if positions_npu is not None
                else torch.arange(
                    seg_start_pos, seg_start_pos + seg_len, dtype=torch.int32, device=device
                )
            )
            y_raw_seg = (
                y_chunk_buf[:seg_len]
                if y_chunk_buf is not None and y_chunk_buf.shape[0] >= seg_len
                else None
            )
            ops.gdn_delta_recurrence_gated_norm(
                qkv_conv[seg_beg:seg_end],
                qkvzba[seg_beg:seg_end],
                ssm_states,
                a_log,
                dt_bias,
                norm_w,
                out[seg_beg:seg_end],
                qsl_1,
                slot_1,
                pos_seg,
                num_seqs=1,
                n_k=n_k,
                n_v=n_v,
                conv_dim=conv_dim,
                eps=eps,
                gate_is_sigmoid=gate_is_sigmoid,
                is_decode=False,
                y_raw=y_raw_seg,
                v_splits=1,
            )
            if ckpt_id >= 0 and apc_save_ssm_states is not None:
                apc_save_ssm_states[ckpt_id].copy_(ssm_states[slot])

        if apc_gdn_segments is not None and apc_save_ssm_states is not None:
            use_wy_cache = (
                apc_gdn_graph_cache is not None
                and apc_gdn_graph_cache.use_wy_fused_io
                and bool(apc_gdn_graph_cache.graphs)
                and apc_gdn_chunk_plans is not None
                and len(apc_gdn_chunk_plans) == len(apc_gdn_segments)
            )
            if use_wy_cache:
                assert apc_gdn_graph_cache is not None and apc_gdn_chunk_plans is not None
                cache = apc_gdn_graph_cache
                if cache.wy_chunk_keep_mask is not None:
                    cache.wy_chunk_keep_mask.fill_(1.0)
                wy_k_set = getattr(cache, "wy_k_set", ())
                for (slot, spos, segments), chunk_plan in zip(
                    apc_gdn_segments, apc_gdn_chunk_plans, strict=True
                ):
                    seq_beg = segments[0][0] if segments else 0
                    state_in_cache = False
                    has_prior_state = spos > 0
                    for mode, seg_idx, seg_count, graph_k, n_ckpts, contig_cid0, ckpt_idx_t in chunk_plan:
                        if mode == "wy" and graph_k in wy_k_set:
                            b0 = segments[seg_idx][0]
                            b1 = segments[seg_idx + seg_count - 1][1]
                            n_tok = b1 - b0
                            if not state_in_cache:
                                if not has_prior_state:
                                    cache.s_in_buf.zero_()
                                else:
                                    cache.s_in_buf[0].copy_(ssm_states[slot])
                            ops.gdn_wy_pack_from_conv(
                                qkv_conv[b0:b1],
                                qkvzba[b0:b1],
                                a_log,
                                dt_bias,
                                cache.wy_q_nk,
                                cache.wy_k_nk,
                                cache.wy_k_beta,
                                cache.wy_v_beta,
                                cache.wy_k_decay,
                                cache.wy_q_decay,
                                cache.wy_g_cum,
                                cache.wy_beta,
                                cache.wy_g_last_exp,
                                g_diag16_out=cache.wy_g_diag16 if cache.use_wy_cube_scan else None,
                                valid_tokens=n_tok,
                                n_chunks=graph_k,
                                n_k=n_k,
                                n_v=n_v,
                                conv_dim=conv_dim,
                                scale=scale,
                            )
                            cache.graphs[graph_k].replay()
                            ops.gdn_wy_unpack_add_rmsnorm_gated(
                                cache.wy_y1,
                                None if cache.use_wy_cube_scan else cache.wy_y2,
                                qkvzba[b0:b1],
                                norm_w,
                                out[b0:b1],
                                valid_tokens=n_tok,
                                n_chunks=graph_k,
                                n_v=n_v,
                                conv_dim=conv_dim,
                                eps=eps,
                                gate_is_sigmoid=gate_is_sigmoid,
                            )
                            if n_ckpts == 1 and contig_cid0 >= 0:
                                apc_save_ssm_states[contig_cid0].copy_(cache.s_out_buf[0])
                            elif n_ckpts > 1 and contig_cid0 >= 0:
                                apc_save_ssm_states[contig_cid0 : contig_cid0 + n_ckpts].copy_(
                                    cache.s_out_buf[:n_ckpts]
                                )
                            elif n_ckpts > 0 and ckpt_idx_t is not None:
                                apc_save_ssm_states.index_copy_(
                                    0,
                                    ckpt_idx_t,
                                    cache.s_out_buf[:n_ckpts].to(apc_save_ssm_states.dtype),
                                )
                            if seg_count < graph_k or cache.use_wy_cube_scan:
                                cache.s_in_buf[0].copy_(cache.s_out_buf[seg_count - 1])
                            state_in_cache = True
                            has_prior_state = True
                        else:
                            seg_beg, seg_end, ckpt_id, _ = segments[seg_idx]
                            if state_in_cache:
                                ssm_states[slot].copy_(cache.s_in_buf[0])
                                state_in_cache = False
                            _run_aot_segment(
                                slot, seg_beg, seg_end, spos + (seg_beg - seq_beg), ckpt_id
                            )
                            has_prior_state = True
                    if state_in_cache:
                        ssm_states[slot].copy_(cache.s_in_buf[0])
            else:
                for slot, spos, segments in apc_gdn_segments:
                    seq_beg = segments[0][0] if segments else 0
                    for seg_beg, seg_end, ckpt_id, _ in segments:
                        _run_aot_segment(
                            slot, seg_beg, seg_end, spos + (seg_beg - seq_beg), ckpt_id
                        )
        else:
            beg = 0
            for slot, ql, spos in zip(req_slots_list, q_lens_list, start_pos_list, strict=True):
                end = beg + int(ql)
                _run_aot_segment(int(slot), beg, end, int(spos), -1)
                beg = end
        return out.view(total_tokens, n_v * 128)

    import torch_npu

    q_l2 = (
        q_l2_buf[:total_tokens]
        if q_l2_buf is not None
        else torch.empty((total_tokens, n_k, 128), dtype=torch.bfloat16, device=device)
    )
    k_l2 = (
        k_l2_buf[:total_tokens]
        if k_l2_buf is not None
        else torch.empty((total_tokens, n_k, 128), dtype=torch.bfloat16, device=device)
    )
    v_in = (
        v_in_buf[:total_tokens]
        if v_in_buf is not None
        else torch.empty((total_tokens, n_v, 128), dtype=torch.bfloat16, device=device)
    )
    beta = (
        beta_buf[:total_tokens]
        if beta_buf is not None
        else torch.empty((total_tokens, n_v), dtype=torch.bfloat16, device=device)
    )
    g = (
        g_buf[:total_tokens]
        if g_buf is not None
        else torch.empty((total_tokens, n_v), dtype=torch.float32, device=device)
    )
    ops.gdn_prefill_prep(
        qkv_conv,
        qkvzba,
        a_log,
        dt_bias,
        q_l2,
        k_l2,
        v_in,
        beta,
        g,
        n_k=n_k,
        n_v=n_v,
        conv_dim=conv_dim,
    )
    # `ssm_states` is stored native V-major `[S, n_v, Dv=128, Dk=128]`, matching CANN chunk GDN.
    if apc_gdn_segments is not None and apc_save_ssm_states is not None:
        y_chunk = (
            y_chunk_buf[:total_tokens]
            if y_chunk_buf is not None and y_chunk_buf.shape[0] >= total_tokens
            else torch.empty((total_tokens, n_v, 128), dtype=torch.bfloat16, device=device)
        )
        use_graph_cache = (
            apc_gdn_graph_cache is not None
            and bool(apc_gdn_graph_cache.graphs)
            and apc_gdn_chunk_plans is not None
            and len(apc_gdn_chunk_plans) == len(apc_gdn_segments)
        )
        if use_graph_cache:
            assert apc_gdn_graph_cache is not None and apc_gdn_chunk_plans is not None
            cache = apc_gdn_graph_cache
            if cache.wy_chunk_keep_mask is not None:
                cache.wy_chunk_keep_mask.fill_(1.0)
            wy_k_set = getattr(cache, "wy_k_set", ())
            for (slot, spos, segments), chunk_plan in zip(
                apc_gdn_segments, apc_gdn_chunk_plans, strict=True
            ):
                if spos == 0:
                    cache.s_in_buf.zero_()
                else:
                    cache.s_in_buf[0].copy_(ssm_states[slot])
                cur_s = cache.s_in_buf
                for mode, seg_idx, seg_count, graph_k, n_ckpts, contig_cid0, ckpt_idx_t in chunk_plan:
                    if mode in ("wy", "graph"):
                        b0 = segments[seg_idx][0]
                        b1 = segments[seg_idx + seg_count - 1][1]
                        n_tok = b1 - b0
                        if cur_s.data_ptr() != cache.s_in_buf.data_ptr():
                            cache.s_in_buf[0].copy_(cur_s[0])
                        if graph_k in wy_k_set:
                            if cache.use_wy_fused_io:
                                ops.gdn_wy_pack_from_conv(
                                    qkv_conv[b0:b1],
                                    qkvzba[b0:b1],
                                    a_log,
                                    dt_bias,
                                    cache.wy_q_nk,
                                    cache.wy_k_nk,
                                    cache.wy_k_beta,
                                    cache.wy_v_beta,
                                    cache.wy_k_decay,
                                    cache.wy_q_decay,
                                    cache.wy_g_cum,
                                    cache.wy_beta,
                                    cache.wy_g_last_exp,
                                    g_diag16_out=(
                                        cache.wy_g_diag16 if cache.use_wy_cube_scan else None
                                    ),
                                    valid_tokens=n_tok,
                                    n_chunks=graph_k,
                                    n_k=n_k,
                                    n_v=n_v,
                                    conv_dim=conv_dim,
                                    scale=scale,
                                )
                            else:
                                ops.gdn_wy_pack(
                                    q_l2[b0:b1],
                                    k_l2[b0:b1],
                                    v_in[b0:b1],
                                    beta[b0:b1],
                                    g[b0:b1],
                                    cache.wy_q_nk,
                                    cache.wy_k_nk,
                                    cache.wy_k_beta,
                                    cache.wy_v_beta,
                                    cache.wy_k_decay,
                                    cache.wy_q_decay,
                                    cache.wy_g_cum,
                                    cache.wy_beta,
                                    cache.wy_g_last_exp,
                                    n_chunks=graph_k,
                                    n_k=n_k,
                                    n_v=n_v,
                                    scale=scale,
                                )
                            cache.graphs[graph_k].replay()
                            if cache.use_wy_cube_scan:
                                bnv_k = graph_k * n_v
                                y_fused = (
                                    cache.wy_y1[:bnv_k]
                                    .view(graph_k, n_v, 128, 128)
                                    .permute(0, 2, 1, 3)
                                    .reshape(graph_k * 128, n_v, 128)
                                )
                                y_chunk[b0:b1].copy_(y_fused[:n_tok])
                            elif n_tok == graph_k * cache.node_tokens:
                                assert cache.wy_y2 is not None
                                ops.gdn_wy_unpack_add(
                                    cache.wy_y1,
                                    cache.wy_y2,
                                    y_chunk[b0:b1],
                                    n_chunks=graph_k,
                                    n_v=n_v,
                                )
                            else:
                                assert cache.wy_y2 is not None
                                y_tmp = torch.empty(
                                    (graph_k * cache.node_tokens, n_v, 128),
                                    dtype=torch.bfloat16,
                                    device=device,
                                )
                                ops.gdn_wy_unpack_add(
                                    cache.wy_y1,
                                    cache.wy_y2,
                                    y_tmp,
                                    n_chunks=graph_k,
                                    n_v=n_v,
                                )
                                y_chunk[b0:b1].copy_(y_tmp[:n_tok])
                        else:
                            cache.q_buf[:n_tok].copy_(q_l2[b0:b1])
                            cache.k_buf[:n_tok].copy_(k_l2[b0:b1])
                            cache.v_buf[:n_tok].copy_(v_in[b0:b1])
                            cache.beta_buf[:n_tok].copy_(beta[b0:b1])
                            cache.g_buf[:n_tok].copy_(g[b0:b1])
                            cache.graphs[graph_k].replay()
                            y_chunk[b0:b1].copy_(cache.y_out_buf[:n_tok])
                        if n_ckpts == 1 and contig_cid0 >= 0:
                            apc_save_ssm_states[contig_cid0].copy_(cache.s_out_buf[0])
                        elif n_ckpts > 1 and contig_cid0 >= 0:
                            apc_save_ssm_states[contig_cid0 : contig_cid0 + n_ckpts].copy_(
                                cache.s_out_buf[:n_ckpts]
                            )
                        elif n_ckpts > 0 and ckpt_idx_t is not None:
                            apc_save_ssm_states.index_copy_(
                                0,
                                ckpt_idx_t,
                                cache.s_out_buf[:n_ckpts].to(apc_save_ssm_states.dtype),
                            )
                        if seg_count < graph_k:
                            cache.s_in_buf[0].copy_(cache.s_out_buf[seg_count - 1])
                        cur_s = cache.s_in_buf
                    else:
                        seg_beg, seg_end, ckpt_id, seg_len_t = segments[seg_idx]
                        y_seg, cur_s = torch_npu.npu_chunk_gated_delta_rule(
                            q_l2[seg_beg:seg_end],
                            k_l2[seg_beg:seg_end],
                            v_in[seg_beg:seg_end],
                            beta=beta[seg_beg:seg_end],
                            initial_state=cur_s,
                            actual_seq_lengths=seg_len_t,
                            scale=scale,
                            g=g[seg_beg:seg_end],
                        )
                        y_chunk[seg_beg:seg_end].copy_(y_seg)
                        if ckpt_id >= 0:
                            apc_save_ssm_states[ckpt_id].copy_(cur_s[0])
                ssm_states[slot].copy_(cur_s[0])
        else:
            init_1 = (
                init_states_buf[:1]
                if init_states_buf is not None and init_states_buf.shape[0] >= 1
                else torch.empty((1, n_v, 128, 128), dtype=torch.bfloat16, device=device)
            )
            y_parts: list[torch.Tensor] = []
            ckpt_states: list[torch.Tensor] = []
            ckpt_ids_flat: list[int] = []
            for slot, spos, segments in apc_gdn_segments:
                if spos == 0:
                    init_1.zero_()
                else:
                    init_1[0].copy_(ssm_states[slot])
                cur_s = init_1
                for seg_beg, seg_end, ckpt_id, seg_len_t in segments:
                    y_seg, cur_s = torch_npu.npu_chunk_gated_delta_rule(
                        q_l2[seg_beg:seg_end],
                        k_l2[seg_beg:seg_end],
                        v_in[seg_beg:seg_end],
                        beta=beta[seg_beg:seg_end],
                        initial_state=cur_s,
                        actual_seq_lengths=seg_len_t,
                        scale=128.0**-0.5,
                        g=g[seg_beg:seg_end],
                    )
                    y_parts.append(y_seg)
                    if ckpt_id >= 0:
                        ckpt_states.append(cur_s)
                        ckpt_ids_flat.append(ckpt_id)
                ssm_states[slot].copy_(cur_s[0])
            if len(y_parts) == 1:
                y_chunk = y_parts[0]
            else:
                torch.cat(y_parts, dim=0, out=y_chunk)
            if ckpt_states:
                if len(ckpt_states) == 1:
                    apc_save_ssm_states[ckpt_ids_flat[0]].copy_(ckpt_states[0][0])
                else:
                    stacked = torch.cat(ckpt_states, dim=0).to(apc_save_ssm_states.dtype)
                    if all(
                        ckpt_ids_flat[j] == ckpt_ids_flat[0] + j
                        for j in range(1, len(ckpt_ids_flat))
                    ):
                        apc_save_ssm_states[
                            ckpt_ids_flat[0] : ckpt_ids_flat[0] + len(ckpt_ids_flat)
                        ].copy_(stacked)
                    else:
                        idx_t = torch.tensor(ckpt_ids_flat, dtype=torch.int64, device=device)
                        apc_save_ssm_states.index_copy_(0, idx_t, stacked)
    else:
        num_seqs = len(req_slots_list)
        init_states = (
            init_states_buf[:num_seqs]
            if init_states_buf is not None and init_states_buf.shape[0] >= num_seqs
            else torch.empty((num_seqs, n_v, 128, 128), dtype=torch.bfloat16, device=device)
        )
        slots_i64 = (
            torch.tensor([int(s) for s in req_slots_list], dtype=torch.int64, device=device)
            if num_seqs > 1
            else None
        )
        if all(int(spos) == 0 for spos in start_pos_list):
            init_states.zero_()
        elif num_seqs == 1:
            init_states[0].copy_(ssm_states[int(req_slots_list[0])])
        else:
            assert slots_i64 is not None
            gathered = torch.index_select(ssm_states, 0, slots_i64).to(init_states.dtype)
            if any(int(spos) == 0 for spos in start_pos_list):
                nz_mask = torch.tensor(
                    [1 if int(spos) > 0 else 0 for spos in start_pos_list],
                    dtype=init_states.dtype,
                    device=device,
                ).view(num_seqs, 1, 1, 1)
                gathered = gathered * nz_mask
            init_states.copy_(gathered)
        # CANN `npu_chunk_gated_delta_rule` takes per-sequence lengths (not cumulative offsets).
        actual_seq_lengths = (
            actual_seq_lengths_npu
            if actual_seq_lengths_npu is not None
            else torch.tensor([int(ql) for ql in q_lens_list], dtype=torch.int32, device=device)
        )
        y_chunk, final_s = torch_npu.npu_chunk_gated_delta_rule(
            q_l2,
            k_l2,
            v_in,
            beta=beta,
            initial_state=init_states,
            actual_seq_lengths=actual_seq_lengths,
            scale=128.0**-0.5,
            g=g,
        )
        if num_seqs == 1:
            ssm_states[int(req_slots_list[0])].copy_(final_s[0])
        elif num_seqs > 1:
            assert slots_i64 is not None
            ssm_states.index_copy_(0, slots_i64, final_s.to(ssm_states.dtype))
    out = out_buf[:total_tokens] if out_buf is not None else torch.empty_like(y_chunk)
    ops.gdn_rmsnorm_gated(
        y_chunk,
        qkvzba,
        norm_w,
        out,
        n_v=n_v,
        conv_dim=conv_dim,
        eps=eps,
        gate_is_sigmoid=gate_is_sigmoid,
    )
    return out.view(total_tokens, n_v * 128)


@dataclass(frozen=True)
class Qwen4WyPrefillGroup:
    """Device-staged execution plan for one batched multi-sequence WY-128 prefill group."""

    graph_k: int
    used_chunks: int
    max_seq_chunks: int
    init_slot: int
    init_from_state: bool
    group_valid_tokens: int
    chunk_meta_npu: torch.Tensor
    keep_mask_npu: torch.Tensor | None
    save_pairs: tuple[tuple[int, int], ...]
    contig_save_slot0: int
    save_all_chunks_i64: torch.Tensor | None


def build_qwen4_wy_prefill_plan(
    req_slots_list: Sequence[int],
    q_lens_list: Sequence[int],
    start_pos_list: Sequence[int],
    cache: Qwen4ApcGdnGraphCache,
) -> list[Qwen4WyPrefillGroup]:
    """Build reusable device-staged WY-128 prefill groups once per forward step."""
    from xengine_worker.models._qwen4_common import plan_qwen4_wy_prefill_groups

    raw_groups = plan_qwen4_wy_prefill_groups(
        req_slots_list,
        q_lens_list,
        start_pos_list,
        graph_ks=tuple(cache.graphs.keys()),
        chunk_tokens=cache.node_tokens,
        allow_multi_seq=cache.enable_batched_multi_seq,
    )
    dev = cache.device
    staged: list[Qwen4WyPrefillGroup] = []
    for (
        graph_k,
        used_chunks,
        max_seq_chunks,
        init_slot,
        init_from_state,
        chunk_meta_flat,
        keep_mask_list,
        save_slots,
        save_chunks,
        group_valid_tokens,
    ) in raw_groups:
        chunk_meta_npu = torch.tensor(chunk_meta_flat, dtype=torch.int32, device=dev)
        keep_mask_npu = (
            torch.tensor(keep_mask_list, dtype=torch.bfloat16, device=dev).view(graph_k, 1, 1, 1)
            if cache.wy_chunk_keep_mask is not None
            else None
        )
        save_pairs = tuple(zip(save_slots, save_chunks, strict=True))
        if len(save_slots) > 1 and all(
            save_slots[j] == save_slots[0] + j for j in range(1, len(save_slots))
        ):
            contig_save_slot0 = save_slots[0]
            # Index into wy_s_all (storage_offset=0, s_out_buf[c] == wy_s_all[c + 1]).
            save_all_chunks_i64 = torch.tensor(
                [c + 1 for c in save_chunks], dtype=torch.int64, device=dev
            )
        else:
            contig_save_slot0 = -1
            save_all_chunks_i64 = None
        staged.append(
            Qwen4WyPrefillGroup(
                graph_k=graph_k,
                used_chunks=used_chunks,
                max_seq_chunks=max_seq_chunks,
                init_slot=init_slot,
                init_from_state=init_from_state,
                group_valid_tokens=group_valid_tokens,
                chunk_meta_npu=chunk_meta_npu,
                keep_mask_npu=keep_mask_npu,
                save_pairs=save_pairs,
                contig_save_slot0=contig_save_slot0,
                save_all_chunks_i64=save_all_chunks_i64,
            )
        )
    return staged


def qwen4_gdn_wy_prefill_npu(
    ops: Qwen4AscendOps,
    cache: Qwen4ApcGdnGraphCache,
    wy_plan: Sequence[Qwen4WyPrefillGroup],
    qkv_conv: torch.Tensor,
    qkvzba: torch.Tensor,
    ssm_states: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_w: torch.Tensor,
    *,
    n_k: int,
    n_v: int,
    conv_dim: int,
    eps: float = 1.0e-6,
    gate_is_sigmoid: bool = True,
    out_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute batched multi-sequence Pure-BMM WY-128 GDN prefill across all groups."""
    total_tokens = int(qkv_conv.shape[0])
    scale = 128.0**-0.5
    out = (
        out_buf[:total_tokens]
        if out_buf is not None
        else torch.empty((total_tokens, n_v, 128), dtype=torch.bfloat16, device=qkv_conv.device)
    )
    for grp in wy_plan:
        if grp.init_from_state:
            cache.s_in_buf[0].copy_(ssm_states[grp.init_slot])
        else:
            cache.s_in_buf.zero_()
        if cache.wy_chunk_keep_mask is not None and grp.keep_mask_npu is not None:
            cache.wy_chunk_keep_mask[: grp.graph_k].copy_(grp.keep_mask_npu)
        ops.gdn_wy_pack_from_conv(
            qkv_conv,
            qkvzba,
            a_log,
            dt_bias,
            cache.wy_q_nk,
            cache.wy_k_nk,
            cache.wy_k_beta,
            cache.wy_v_beta,
            cache.wy_k_decay,
            cache.wy_q_decay,
            cache.wy_g_cum,
            cache.wy_beta,
            cache.wy_g_last_exp,
            g_diag16_out=cache.wy_g_diag16 if cache.use_wy_cube_scan else None,
            chunk_meta=grp.chunk_meta_npu,
            valid_tokens=grp.group_valid_tokens,
            n_chunks=grp.graph_k,
            n_k=n_k,
            n_v=n_v,
            conv_dim=conv_dim,
            scale=scale,
        )
        cache.get_wy_graph(grp.graph_k, grp.max_seq_chunks).replay()
        ops.gdn_wy_unpack_add_rmsnorm_gated(
            cache.wy_y1,
            None if cache.use_wy_cube_scan else cache.wy_y2,
            qkvzba,
            norm_w,
            out,
            chunk_meta=grp.chunk_meta_npu,
            valid_tokens=grp.group_valid_tokens,
            n_chunks=grp.used_chunks,
            n_v=n_v,
            conv_dim=conv_dim,
            eps=eps,
            gate_is_sigmoid=gate_is_sigmoid,
        )
        if grp.contig_save_slot0 >= 0 and grp.save_all_chunks_i64 is not None:
            n_save = len(grp.save_pairs)
            ssm_states[grp.contig_save_slot0 : grp.contig_save_slot0 + n_save].copy_(
                cache.wy_s_all.index_select(0, grp.save_all_chunks_i64)
            )
        else:
            for sl, ch in grp.save_pairs:
                ssm_states[sl].copy_(cache.s_out_buf[ch])
    return out.view(total_tokens, n_v * 128)
