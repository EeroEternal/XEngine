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

from contextlib import suppress
import ctypes
from pathlib import Path

import torch

from xengine_worker.kernels_ascend.cabi_status import (
    bind_launch_restype,
    detect_launch_status_abi,
    get_registration_status,
)


class _AscendCOpsBridgeInit:
    """Thin ctypes wrapper around `libxengine_ascend_ops.so` (pure C ABI, NPUGraph-safe)."""

    def __init__(self, so_path: Path) -> None:
        lib = ctypes.CDLL(str(so_path))
        abi_version = detect_launch_status_abi(lib)
        self._launch_status_abi: int = abi_version
        lib.xengine_launch_sparse_mla_fwd.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        bind_launch_restype(lib.xengine_launch_sparse_mla_fwd, "xengine_launch_sparse_mla_fwd", abi_version=abi_version)

        lib.xengine_launch_sparse_mla_splitk.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        bind_launch_restype(lib.xengine_launch_sparse_mla_splitk, "xengine_launch_sparse_mla_splitk", abi_version=abi_version)

        lib.xengine_launch_mhc_post_add.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        bind_launch_restype(lib.xengine_launch_mhc_post_add, "xengine_launch_mhc_post_add", abi_version=abi_version)

        lib.xengine_launch_mhc_pre_rmsnorm.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        bind_launch_restype(lib.xengine_launch_mhc_pre_rmsnorm, "xengine_launch_mhc_pre_rmsnorm", abi_version=abi_version)

        lib.xengine_launch_mhc_post_pre_rmsnorm.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        bind_launch_restype(lib.xengine_launch_mhc_post_pre_rmsnorm, "xengine_launch_mhc_post_pre_rmsnorm", abi_version=abi_version)

        lib.xengine_launch_rope_inplace.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        bind_launch_restype(lib.xengine_launch_rope_inplace, "xengine_launch_rope_inplace", abi_version=abi_version)

        lib.xengine_launch_mla_sink_inv_rope.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        bind_launch_restype(lib.xengine_launch_mla_sink_inv_rope, "xengine_launch_mla_sink_inv_rope", abi_version=abi_version)

        if hasattr(lib, "xengine_launch_mla_sink_inv_rope_quant"):
            lib.xengine_launch_mla_sink_inv_rope_quant.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_mla_sink_inv_rope_quant, "xengine_launch_mla_sink_inv_rope_quant", abi_version=abi_version)

        if hasattr(lib, "xengine_launch_inv_rope_quant"):
            lib.xengine_launch_inv_rope_quant.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_inv_rope_quant, "xengine_launch_inv_rope_quant", abi_version=abi_version)

        lib.xengine_launch_mhc_sinkhorn.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        bind_launch_restype(lib.xengine_launch_mhc_sinkhorn, "xengine_launch_mhc_sinkhorn", abi_version=abi_version)

        lib.xengine_launch_mhc_sinkhorn_bf16_rstd.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        bind_launch_restype(lib.xengine_launch_mhc_sinkhorn_bf16_rstd, "xengine_launch_mhc_sinkhorn_bf16_rstd", abi_version=abi_version)

        lib.xengine_launch_mxfp4_gather_dequant.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        bind_launch_restype(lib.xengine_launch_mxfp4_gather_dequant, "xengine_launch_mxfp4_gather_dequant", abi_version=abi_version)

        if hasattr(lib, "xengine_launch_qkv_norm_rope_scatter"):
            lib.xengine_launch_qkv_norm_rope_scatter.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int64,
                ctypes.c_float,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_qkv_norm_rope_scatter, "xengine_launch_qkv_norm_rope_scatter", abi_version=abi_version)

        if hasattr(lib, "xengine_launch_qkv_norm_rope_scatter_v2"):
            lib.xengine_launch_qkv_norm_rope_scatter_v2.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int64,
                ctypes.c_float,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_qkv_norm_rope_scatter_v2, "xengine_launch_qkv_norm_rope_scatter_v2", abi_version=abi_version)

        if hasattr(lib, "xengine_launch_kv_norm_rope_scatter"):
            lib.xengine_launch_kv_norm_rope_scatter.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int64,
                ctypes.c_float,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_kv_norm_rope_scatter, "xengine_launch_kv_norm_rope_scatter", abi_version=abi_version)

        if hasattr(lib, "xengine_launch_comp_cr2_pool_norm_rope_scatter"):
            lib.xengine_launch_comp_cr2_pool_norm_rope_scatter.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int64,
                ctypes.c_float,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_comp_cr2_pool_norm_rope_scatter, "xengine_launch_comp_cr2_pool_norm_rope_scatter", abi_version=abi_version)

        if hasattr(lib, "xengine_launch_mhc_gemv_bf16_f32"):
            lib.xengine_launch_mhc_gemv_bf16_f32.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_mhc_gemv_bf16_f32, "xengine_launch_mhc_gemv_bf16_f32", abi_version=abi_version)

        if hasattr(lib, "xengine_launch_router_topk_bf16"):
            lib.xengine_launch_router_topk_bf16.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_float,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_router_topk_bf16, "xengine_launch_router_topk_bf16", abi_version=abi_version)

        if hasattr(lib, "xengine_launch_cube_w8a8_gmm"):
            lib.xengine_launch_cube_w8a8_gmm.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_cube_w8a8_gmm, "xengine_launch_cube_w8a8_gmm", abi_version=abi_version)

        if hasattr(lib, "xengine_launch_cube_moe_quant_pack_meta"):
            lib.xengine_launch_cube_moe_quant_pack_meta.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_cube_moe_quant_pack_meta, "xengine_launch_cube_moe_quant_pack_meta", abi_version=abi_version)

        if hasattr(lib, "xengine_launch_cube_moe_route_plan"):
            lib.xengine_launch_cube_moe_route_plan.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_cube_moe_route_plan, "xengine_launch_cube_moe_route_plan", abi_version=abi_version)

        if hasattr(lib, "xengine_launch_cube_moe_gather_a_zz"):
            lib.xengine_launch_cube_moe_gather_a_zz.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_cube_moe_gather_a_zz, "xengine_launch_cube_moe_gather_a_zz", abi_version=abi_version)

        if hasattr(lib, "xengine_launch_cube_moe_swiglu_quant_a2_zz"):
            lib.xengine_launch_cube_moe_swiglu_quant_a2_zz.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_float,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_cube_moe_swiglu_quant_a2_zz, "xengine_launch_cube_moe_swiglu_quant_a2_zz", abi_version=abi_version)

        if hasattr(lib, "xengine_launch_cube_moe_dequant_reduce"):
            lib.xengine_launch_cube_moe_dequant_reduce.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_cube_moe_dequant_reduce, "xengine_launch_cube_moe_dequant_reduce", abi_version=abi_version)

        if hasattr(lib, "xengine_launch_hccs_p2p_allgather"):
            lib.xengine_launch_hccs_p2p_allgather.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_hccs_p2p_allgather, "xengine_launch_hccs_p2p_allgather", abi_version=abi_version)

        if hasattr(lib, "xengine_launch_hccs_p2p_reducescatter_bf16"):
            lib.xengine_launch_hccs_p2p_reducescatter_bf16.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_hccs_p2p_reducescatter_bf16, "xengine_launch_hccs_p2p_reducescatter_bf16", abi_version=abi_version)

        if hasattr(lib, "xengine_launch_hccs_p2p_allreduce_bf16"):
            lib.xengine_launch_hccs_p2p_allreduce_bf16.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_hccs_p2p_allreduce_bf16, "xengine_launch_hccs_p2p_allreduce_bf16", abi_version=abi_version)

        if hasattr(lib, "xengine_launch_hccs_p2p_allgather_mc"):
            lib.xengine_launch_hccs_p2p_allgather_mc.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_hccs_p2p_allgather_mc, "xengine_launch_hccs_p2p_allgather_mc", abi_version=abi_version)

        if hasattr(lib, "xengine_launch_hccs_p2p_reducescatter_bf16_mc"):
            lib.xengine_launch_hccs_p2p_reducescatter_bf16_mc.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_hccs_p2p_reducescatter_bf16_mc, "xengine_launch_hccs_p2p_reducescatter_bf16_mc", abi_version=abi_version)

        if hasattr(lib, "xengine_launch_hccs_p2p_allgather_qx_sx"):
            lib.xengine_launch_hccs_p2p_allgather_qx_sx.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_hccs_p2p_allgather_qx_sx, "xengine_launch_hccs_p2p_allgather_qx_sx", abi_version=abi_version)
        if hasattr(lib, "xengine_launch_hccs_p2p_allgather_bf16_topk"):
            lib.xengine_launch_hccs_p2p_allgather_bf16_topk.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            bind_launch_restype(
                lib.xengine_launch_hccs_p2p_allgather_bf16_topk,
                "xengine_launch_hccs_p2p_allgather_bf16_topk",
                abi_version=abi_version,
            )

        if hasattr(lib, "xengine_launch_mix_w8a8_moe"):
            lib.xengine_launch_mix_w8a8_moe.argtypes = (
                [ctypes.c_void_p] * 25 + [ctypes.c_int32] * 9 + [ctypes.c_float, ctypes.c_void_p]
            )
            bind_launch_restype(lib.xengine_launch_mix_w8a8_moe, "xengine_launch_mix_w8a8_moe", abi_version=abi_version)
        self._mix_w4a8 = getattr(lib, "xengine_launch_mix_w4a8_moe_v2", None)
        self.has_w4a8_bias = self._mix_w4a8 is not None
        if not self.has_w4a8_bias:
            self._mix_w4a8 = getattr(lib, "xengine_launch_mix_w4a8_moe", None)
        if self._mix_w4a8 is not None:
            self._mix_w4a8.argtypes = (
                [ctypes.c_void_p] * 25
                + [ctypes.c_int32] * (10 if self.has_w4a8_bias else 9)
                + [ctypes.c_float, ctypes.c_void_p]
            )
            bind_launch_restype(
                self._mix_w4a8,
                "xengine_launch_mix_w4a8_moe_v2"
                if self.has_w4a8_bias
                else "xengine_launch_mix_w4a8_moe",
                abi_version=abi_version,
            )
        _max_e_fn = getattr(lib, "xengine_mix_w4a8_moe_max_e_loc", None)
        if _max_e_fn is not None:
            _max_e_fn.argtypes = []
            _max_e_fn.restype = ctypes.c_int32
            self.mix_w4a8_max_e_loc = int(_max_e_fn())
        else:
            self.mix_w4a8_max_e_loc = 32
        _w8_max_e_fn = getattr(lib, "xengine_mix_w8a8_moe_max_e_loc", None)
        if _w8_max_e_fn is not None:
            _w8_max_e_fn.argtypes = []
            _w8_max_e_fn.restype = ctypes.c_int32
            self.mix_w8a8_max_e_loc = int(_w8_max_e_fn())
        else:
            self.mix_w8a8_max_e_loc = 32
        if hasattr(lib, "xengine_launch_swa_mla_kv_gather"):
            lib.xengine_launch_swa_mla_kv_gather.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int64,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_swa_mla_kv_gather, "xengine_launch_swa_mla_kv_gather", abi_version=abi_version)
        if hasattr(lib, "xengine_launch_bf16_top2_pack"):
            lib.xengine_launch_bf16_top2_pack.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_bf16_top2_pack, "xengine_launch_bf16_top2_pack", abi_version=abi_version)
        if hasattr(lib, "xengine_launch_mhc_post_pre_rmsnorm_v2"):
            lib.xengine_launch_mhc_post_pre_rmsnorm_v2.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_float,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_mhc_post_pre_rmsnorm_v2, "xengine_launch_mhc_post_pre_rmsnorm_v2", abi_version=abi_version)
        if hasattr(lib, "xengine_launch_mhc_gemv_sinkhorn"):
            lib.xengine_launch_mhc_gemv_sinkhorn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_float,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_mhc_gemv_sinkhorn, "xengine_launch_mhc_gemv_sinkhorn", abi_version=abi_version)
        if hasattr(lib, "xengine_launch_swiglu_quant_router_topk"):
            lib.xengine_launch_swiglu_quant_router_topk.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_swiglu_quant_router_topk, "xengine_launch_swiglu_quant_router_topk", abi_version=abi_version)
        if hasattr(lib, "xengine_launch_bf16_add_top1_pack"):
            lib.xengine_launch_bf16_add_top1_pack.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_bf16_add_top1_pack, "xengine_launch_bf16_add_top1_pack", abi_version=abi_version)
        if hasattr(lib, "xengine_launch_attn_sink_softmax_bf16"):
            lib.xengine_launch_attn_sink_softmax_bf16.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_float,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_attn_sink_softmax_bf16, "xengine_launch_attn_sink_softmax_bf16", abi_version=abi_version)
        if hasattr(lib, "xengine_launch_mix_seq_shared_mla"):
            lib.xengine_launch_mix_seq_shared_mla.argtypes = [
                ctypes.c_void_p,  # q
                ctypes.c_void_p,  # kv_arena
                ctypes.c_void_p,  # swa_rel
                ctypes.c_void_p,  # mla_slots
                ctypes.c_void_p,  # valid
                ctypes.c_void_p,  # sink
                ctypes.c_void_p,  # cos_sin
                ctypes.c_void_p,  # positions
                ctypes.c_void_p,  # out
                ctypes.c_void_p,  # workspace
                ctypes.c_int32,  # B
                ctypes.c_int32,  # W
                ctypes.c_int32,  # H
                ctypes.c_int32,  # W_ext
                ctypes.c_int32,  # C_mla
                ctypes.c_int64,  # layer_swa_base
                ctypes.c_float,  # sm_scale
                ctypes.c_void_p,  # stream
            ]
            bind_launch_restype(lib.xengine_launch_mix_seq_shared_mla, "xengine_launch_mix_seq_shared_mla", abi_version=abi_version)
        if hasattr(lib, "xengine_launch_mix_seq_shared_mla_v2"):
            lib.xengine_launch_mix_seq_shared_mla_v2.argtypes = [
                ctypes.c_void_p,  # q
                ctypes.c_void_p,  # kv_arena
                ctypes.c_void_p,  # swa_rel
                ctypes.c_void_p,  # mla_slots
                ctypes.c_void_p,  # valid
                ctypes.c_void_p,  # sink
                ctypes.c_void_p,  # cos_sin
                ctypes.c_void_p,  # positions
                ctypes.c_void_p,  # out
                ctypes.c_void_p,  # workspace
                ctypes.c_int32,  # B
                ctypes.c_int32,  # W
                ctypes.c_int32,  # H
                ctypes.c_int32,  # W_ext
                ctypes.c_int32,  # C_mla
                ctypes.c_int64,  # layer_swa_base
                ctypes.c_float,  # sm_scale
                ctypes.c_int32,  # apply_q_rope
                ctypes.c_void_p,  # stream
            ]
            bind_launch_restype(lib.xengine_launch_mix_seq_shared_mla_v2, "xengine_launch_mix_seq_shared_mla_v2", abi_version=abi_version)
        if hasattr(lib, "xengine_launch_mix_sparse_prefill_mla"):
            lib.xengine_launch_mix_sparse_prefill_mla.argtypes = [
                ctypes.c_void_p,  # q
                ctypes.c_void_p,  # kv_arena
                ctypes.c_void_p,  # topk_idxs
                ctypes.c_void_p,  # sink
                ctypes.c_void_p,  # cos_sin
                ctypes.c_void_p,  # positions
                ctypes.c_void_p,  # out
                ctypes.c_void_p,  # workspace
                ctypes.c_int32,  # S
                ctypes.c_int32,  # H
                ctypes.c_int32,  # K_topk
                ctypes.c_float,  # sm_scale
                ctypes.c_void_p,  # stream
            ]
            bind_launch_restype(lib.xengine_launch_mix_sparse_prefill_mla, "xengine_launch_mix_sparse_prefill_mla", abi_version=abi_version)
        if hasattr(lib, "xengine_launch_mix_sparse_prefill_mla_v2"):
            lib.xengine_launch_mix_sparse_prefill_mla_v2.argtypes = [
                ctypes.c_void_p,  # q
                ctypes.c_void_p,  # kv_arena
                ctypes.c_void_p,  # topk_idxs
                ctypes.c_void_p,  # sink
                ctypes.c_void_p,  # cos_sin
                ctypes.c_void_p,  # positions
                ctypes.c_void_p,  # out
                ctypes.c_void_p,  # workspace
                ctypes.c_void_p,  # swa_base
                ctypes.c_int32,  # S
                ctypes.c_int32,  # H
                ctypes.c_int32,  # K_topk
                ctypes.c_int32,  # swa_len
                ctypes.c_int32,  # mla_stride
                ctypes.c_int64,  # layer_swa_base
                ctypes.c_float,  # sm_scale
                ctypes.c_int32,  # apply_q_rope
                ctypes.c_void_p,  # stream
            ]
            bind_launch_restype(lib.xengine_launch_mix_sparse_prefill_mla_v2, "xengine_launch_mix_sparse_prefill_mla_v2", abi_version=abi_version)
        if hasattr(lib, "xengine_launch_indexer_relu_wsum_bf16"):
            lib.xengine_launch_indexer_relu_wsum_bf16.argtypes = [
                ctypes.c_void_p,  # raw_sc
                ctypes.c_void_p,  # w_idx
                ctypes.c_void_p,  # out_scores
                ctypes.c_int32,  # rows
                ctypes.c_int32,  # H_loc
                ctypes.c_int32,  # N_c
                ctypes.c_float,  # weight_scale
                ctypes.c_void_p,  # stream
            ]
            bind_launch_restype(lib.xengine_launch_indexer_relu_wsum_bf16, "xengine_launch_indexer_relu_wsum_bf16", abi_version=abi_version)
        if hasattr(lib, "xengine_launch_indexer_topk_slots_f32"):
            lib.xengine_launch_indexer_topk_slots_f32.argtypes = [
                ctypes.c_void_p,  # scores
                ctypes.c_void_p,  # cand_mask
                ctypes.c_void_p,  # comp_lens
                ctypes.c_void_p,  # row_seq_ids
                ctypes.c_void_p,  # mla_bt
                ctypes.c_void_p,  # out_topk
                ctypes.c_int32,  # rows
                ctypes.c_int32,  # N_c
                ctypes.c_int32,  # cand_stride
                ctypes.c_int32,  # bt_width
                ctypes.c_int32,  # lat_pp
                ctypes.c_int32,  # mla_arena_base
                ctypes.c_int32,  # out_stride
                ctypes.c_int32,  # out_col_off
                ctypes.c_int32,  # K
                ctypes.c_void_p,  # stream
            ]
            bind_launch_restype(lib.xengine_launch_indexer_topk_slots_f32, "xengine_launch_indexer_topk_slots_f32", abi_version=abi_version)
        if hasattr(lib, "xengine_launch_tp_top1_reduce"):
            lib.xengine_launch_tp_top1_reduce.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_tp_top1_reduce, "xengine_launch_tp_top1_reduce", abi_version=abi_version)
        if hasattr(lib, "xengine_launch_tp_top2_reduce"):
            lib.xengine_launch_tp_top2_reduce.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_tp_top2_reduce, "xengine_launch_tp_top2_reduce", abi_version=abi_version)
        if hasattr(lib, "xengine_launch_engram_lookup_dequant"):
            lib.xengine_launch_engram_lookup_dequant.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int64,
                ctypes.c_int64,
                ctypes.c_int64,
                ctypes.c_int64,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_engram_lookup_dequant, "xengine_launch_engram_lookup_dequant", abi_version=abi_version)
        if hasattr(lib, "xengine_launch_engram_gated_residual"):
            lib.xengine_launch_engram_gated_residual.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_float,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_engram_gated_residual, "xengine_launch_engram_gated_residual", abi_version=abi_version)
        if hasattr(lib, "xengine_launch_rmsnorm_bf16"):
            lib.xengine_launch_rmsnorm_bf16.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_float,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_rmsnorm_bf16, "xengine_launch_rmsnorm_bf16", abi_version=abi_version)
        if hasattr(lib, "xengine_launch_swiglu_limited_bf16"):
            lib.xengine_launch_swiglu_limited_bf16.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_float,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_swiglu_limited_bf16, "xengine_launch_swiglu_limited_bf16", abi_version=abi_version)
        if hasattr(lib, "xengine_launch_dynamic_quant_i8"):
            lib.xengine_launch_dynamic_quant_i8.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_dynamic_quant_i8, "xengine_launch_dynamic_quant_i8", abi_version=abi_version)
        if hasattr(lib, "xengine_launch_cube_bf16_gemm"):
            lib.xengine_launch_cube_bf16_gemm.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_cube_bf16_gemm, "xengine_launch_cube_bf16_gemm", abi_version=abi_version)
        if hasattr(lib, "xengine_launch_mix_w8a8_gemm"):
            lib.xengine_launch_mix_w8a8_gemm.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_void_p,
            ]
            bind_launch_restype(lib.xengine_launch_mix_w8a8_gemm, "xengine_launch_mix_w8a8_gemm", abi_version=abi_version)
        self._rawops_abi: int = 0
        if hasattr(lib, "xengine_rawops_abi_version"):
            lib.xengine_rawops_abi_version.argtypes = []
            lib.xengine_rawops_abi_version.restype = ctypes.c_int32
            self._rawops_abi = int(lib.xengine_rawops_abi_version())
        elif hasattr(lib, "rawops_910c_abi_version"):
            lib.rawops_910c_abi_version.argtypes = []
            lib.rawops_910c_abi_version.restype = ctypes.c_int32
            self._rawops_abi = int(lib.rawops_910c_abi_version())
        if hasattr(lib, "xengine_launch_rawops_moe_w4a8"):
            lib.xengine_launch_rawops_moe_w4a8.argtypes = (
                [ctypes.c_void_p] * 20
                + [ctypes.c_int32] * 9
                + [ctypes.c_float, ctypes.c_void_p]
            )
            bind_launch_restype(
                lib.xengine_launch_rawops_moe_w4a8,
                "xengine_launch_rawops_moe_w4a8",
                abi_version=abi_version,
            )
        from xengine_worker.kernels_ascend.dsv41_ascend_ops.ext_and_gemm import _detect_soc_version

        _is_950 = _detect_soc_version().startswith("Ascend950")
        self._has_rawops_bf16_gemm: bool = (
            self._rawops_abi >= 5
            and hasattr(lib, "xengine_launch_cube_bf16_gemm")
            and not _is_950
        )
        self._has_rawops_w4a8_moe: bool = (
            self._rawops_abi >= 5
            and hasattr(lib, "xengine_launch_rawops_moe_w4a8")
            and not _is_950
        )
        self._cube_gemm_async_safe: bool = hasattr(lib, "xengine_launch_rawops_moe_w4a8")
        self._aiv_cores: int = 40
        if hasattr(lib, "xengine_set_max_aiv_cores"):
            lib.xengine_set_max_aiv_cores.argtypes = [ctypes.c_int32]
            lib.xengine_set_max_aiv_cores.restype = None
            vec_cores = 0
            if hasattr(torch, "npu") and hasattr(torch.npu, "get_device_properties"):
                with suppress(Exception):
                    props = torch.npu.get_device_properties(0)
                    vec_cores = int(getattr(props, "vector_core_num", 0) or 0)
            if vec_cores <= 0 and hasattr(lib, "xengine_rt_get_core_counts"):
                with suppress(Exception):
                    lib.xengine_rt_get_core_counts.argtypes = [
                        ctypes.c_int32,
                        ctypes.POINTER(ctypes.c_int32),
                        ctypes.POINTER(ctypes.c_int32),
                    ]
                    lib.xengine_rt_get_core_counts.restype = ctypes.c_int32
                    aic_c = ctypes.c_int32(0)
                    aiv_c = ctypes.c_int32(0)
                    if (
                        lib.xengine_rt_get_core_counts(0, ctypes.byref(aic_c), ctypes.byref(aiv_c))
                        == 0
                    ):
                        vec_cores = int(aiv_c.value)
            if vec_cores > 0:
                self._aiv_cores = vec_cores
                lib.xengine_set_max_aiv_cores(vec_cores)
        has_tq_sym = hasattr(lib, "xengine_has_torch_npu_async_taskq")
        tq_ready = False
        if has_tq_sym:
            lib.xengine_has_torch_npu_async_taskq.argtypes = []
            lib.xengine_has_torch_npu_async_taskq.restype = ctypes.c_int32
            tq_ready = int(lib.xengine_has_torch_npu_async_taskq()) == 1
        from xengine_worker.kernels_ascend.dsv41_ascend_ops.ext_and_gemm import is_ascend_no_aclnn_mode
        self._async_taskq_supported = bool(has_tq_sym and tq_ready and not is_ascend_no_aclnn_mode())
        self._use_async_taskq = False
        self._lib = lib
        self._so_path = so_path

    @staticmethod
    def _stream_ptr(device: torch.device) -> int:
        return int(torch.npu.current_stream(device).npu_stream)

    def _async_stream_ptr(self, device: torch.device) -> int:
        if self._use_async_taskq:
            return 0
        return self._stream_ptr(device)

    def has_swa_mla_kv_gather(self) -> bool:
        return hasattr(self._lib, "xengine_launch_swa_mla_kv_gather")

    def has_bf16_top2_pack(self) -> bool:
        return hasattr(self._lib, "xengine_launch_bf16_top2_pack")

    def has_bf16_add_top1_pack(self) -> bool:
        return hasattr(self._lib, "xengine_launch_bf16_add_top1_pack")

    def has_mhc_gemv_sinkhorn(self) -> bool:
        return hasattr(self._lib, "xengine_launch_mhc_gemv_sinkhorn")

    def has_swiglu_quant_router_topk(self) -> bool:
        return hasattr(self._lib, "xengine_launch_swiglu_quant_router_topk")

    def has_mhc_post_pre_rmsnorm_v2(self) -> bool:
        return hasattr(self._lib, "xengine_launch_mhc_post_pre_rmsnorm_v2")

    def has_attn_sink_softmax_bf16(self) -> bool:
        return hasattr(self._lib, "xengine_launch_attn_sink_softmax_bf16")

    def has_mix_seq_shared_mla(self) -> bool:
        return hasattr(self._lib, "xengine_launch_mix_seq_shared_mla")

    def has_mix_seq_shared_mla_v2(self) -> bool:
        return hasattr(self._lib, "xengine_launch_mix_seq_shared_mla_v2")

    def has_mix_sparse_prefill_mla(self) -> bool:
        return hasattr(self._lib, "xengine_launch_mix_sparse_prefill_mla")

    def has_mix_sparse_prefill_mla_v2(self) -> bool:
        return hasattr(self._lib, "xengine_launch_mix_sparse_prefill_mla_v2")

    def has_indexer_relu_wsum(self) -> bool:
        return hasattr(self._lib, "xengine_launch_indexer_relu_wsum_bf16")

    def has_indexer_topk_slots(self) -> bool:
        return hasattr(self._lib, "xengine_launch_indexer_topk_slots_f32")

    def has_tp_top1_reduce(self) -> bool:
        return hasattr(self._lib, "xengine_launch_tp_top1_reduce")

    def has_tp_top2_reduce(self) -> bool:
        return hasattr(self._lib, "xengine_launch_tp_top2_reduce")

    def has_engram_lookup_dequant(self) -> bool:
        return hasattr(self._lib, "xengine_launch_engram_lookup_dequant")

    def has_engram_gated_residual(self) -> bool:
        return hasattr(self._lib, "xengine_launch_engram_gated_residual")

    def has_rmsnorm_bf16(self) -> bool:
        return hasattr(self._lib, "xengine_launch_rmsnorm_bf16")

    def has_swiglu_limited_bf16(self) -> bool:
        return hasattr(self._lib, "xengine_launch_swiglu_limited_bf16")

    def has_dynamic_quant_i8(self) -> bool:
        return hasattr(self._lib, "xengine_launch_dynamic_quant_i8")

    def has_cube_bf16_gemm(self) -> bool:
        return hasattr(self._lib, "xengine_launch_cube_bf16_gemm")

    def has_mix_w8a8_gemm(self) -> bool:
        return hasattr(self._lib, "xengine_launch_mix_w8a8_gemm")

    def has_standalone_ops(self) -> bool:
        return (
            self.has_rmsnorm_bf16()
            and self.has_swiglu_limited_bf16()
            and self.has_dynamic_quant_i8()
            and self.has_cube_bf16_gemm()
            and self.has_mix_w8a8_gemm()
        )

    def has_thin_runtime(self) -> bool:
        return hasattr(self._lib, "xengine_rt_probe_caps")

    def launch_status_abi(self) -> int:
        return self._launch_status_abi

    def registration_status(self) -> int | None:
        return get_registration_status(self._lib)
