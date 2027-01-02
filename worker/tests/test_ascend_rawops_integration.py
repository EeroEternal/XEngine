# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Deterministic guards and compiled C++ behavioral tests for `deps/rawops` integration."""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
CSRC_DIR = REPO_ROOT / "worker" / "xengine_worker" / "kernels_ascend" / "csrc"
CMAKELISTS = CSRC_DIR / "CMakeLists.txt"
TORCH_BRIDGE = CSRC_DIR / "torch_bridge.cpp"
TORCH_BRIDGE_RAWOPS = CSRC_DIR / "torch_bridge_rawops.hpp"
GITMODULES = REPO_ROOT / ".gitmodules"


def test_rawops_submodule_and_cmake_wiring() -> None:
    gm = GITMODULES.read_text(encoding="utf-8")
    assert '[submodule "deps/rawops"]' in gm
    assert "path = deps/rawops" in gm
    assert "url = https://github.com/EeroEternal/rawops.git" in gm

    cmake = CMAKELISTS.read_text(encoding="utf-8")
    assert "option(XENGINE_USE_RAWOPS" in cmake
    assert 'NOT SOC_VERSION MATCHES "^Ascend950"' in cmake
    assert "RAWOPS_BUILD_BENCH OFF" in cmake
    assert "RAWOPS_BUILD_QWEN4 OFF" in cmake
    assert "RAWOPS_BUILD_Q4_CUBE_STATIC ON" in cmake
    assert "rawops_910c_static" in cmake
    assert "rawops_910c_q4_cube_static" in cmake
    assert "XENGINE_HAS_RAWOPS=1" in cmake
    assert "XENGINE_HAS_RAWOPS_Q4_CUBE=1" in cmake
    assert "XENGINE_RAWOPS_BUILD_AIC_CORES=" in cmake
    assert "-Wl,--wrap=RegisterAscendBinary" in cmake


def test_torch_bridge_rawops_guards_and_kill_switches() -> None:
    src = TORCH_BRIDGE.read_text(encoding="utf-8")

    # Exported ABI probe & single-owner stream workspace manager
    assert '#include "torch_bridge_rawops.hpp"' in src
    assert "int32_t xengine_rawops_abi_version(void)" in src
    assert "xengine_prealloc_rawops_q4_ws();" in src

    # Zero launch-time allocation; workspace bound per actual `_xe_s` inside XENGINE_DISPATCH_STREAM
    for fn_start, fn_end in (
        (
            "uint32_t xengine_launch_qwen4_gdn_delta_recurrence_splitv_gated_norm(",
            "uint32_t xengine_launch_qwen4_gdn_delta_recurrence_splitv_delta_gated_norm(",
        ),
        (
            "uint32_t xengine_launch_qwen4_qsa_idx_score(",
            "uint32_t xengine_launch_qwen4_qsa_tile_mean_idx_q(",
        ),
        (
            "uint32_t xengine_launch_qwen4_qsa_paged_gqa_fwd(",
            "uint32_t xengine_launch_qwen4_qsa_paged_gqa_splitk(",
        ),
    ):
        body = src.split(fn_start)[1].split(fn_end)[0]
        assert "aclrtMalloc" not in body
        assert "xengine_prealloc_rawops_q4_ws" not in body
        assert "xengine_acquire_rawops_q4_ws_for_stream(caller_dev, _xe_s)" in body
        assert "invoke_rawops_checked(" in body

    # All 6 runtime kill switches present
    for env_name in (
        "XENGINE_RAWOPS_GDN_CUBE",
        "XENGINE_RAWOPS_IDX_CUBE",
        "XENGINE_RAWOPS_QSA_CUBE",
        "XENGINE_RAWOPS_MOE",
        "XENGINE_RAWOPS_MOE_PF",
        "XENGINE_RAWOPS_GEMM",
    ):
        assert env_name in src, f"Missing kill-switch env var {env_name}"

    # Single-site rawops dispatches with upfront eligibility & zero post-launch native fallback
    assert len(re.findall(r"rawops_910c_gdn_prefill_cube\(", src)) == 1
    assert len(re.findall(r"rawops_910c_qsa_idx_score_cube\(", src)) == 1
    assert len(re.findall(r"rawops_910c_qsa_paged_gqa_cube\(", src)) == 1
    assert len(re.findall(r"rawops_910c_moe_w8a8\(", src)) == 2
    assert len(re.findall(r"rawops_910c_moe_w4a8\(", src)) == 1
    assert len(re.findall(r"rawops_910c_bf16_gemm_ex\(", src)) == 1
    assert len(re.findall(r"invoke_rawops_checked\(", src)) == 7

    # W4A8 MoE & fused BF16+TopK P2P AllGather dispatch asynchronously via XENGINE_DISPATCH_STREAM
    w4_fn = src.split("uint32_t xengine_launch_rawops_moe_w4a8(")[1].split(
        "uint32_t xengine_launch_mix_w8a8_moe("
    )[0]
    assert "XENGINE_DISPATCH_STREAM(" in w4_fn
    assert "can_use_moe_w4a8(" in w4_fn
    assert "invoke_rawops_checked(" in w4_fn

    p2p_bt_fn = src.split("uint32_t xengine_launch_hccs_p2p_allgather_bf16_topk(")[1].split(
        "uint32_t xengine_launch_rawops_moe_w4a8("
    )[0]
    assert "XENGINE_DISPATCH_STREAM(" in p2p_bt_fn

    # NZ BF16 GEMM rejection routes through finalize_launch_rc
    gemm_fn = src.split("uint32_t xengine_launch_cube_bf16_gemm(")[1].split(
        "uint32_t xengine_launch_mix_w8a8_gemm("
    )[0]
    assert "reject_unsupported_nz(" in gemm_fn
    assert "XENGINE_DISPATCH_STREAM(" in gemm_fn


def test_rawops_stream_isolation_eligibility_and_error_propagation(tmp_path: Path) -> None:
    compiler = shutil.which("g++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler unavailable for behavioral test")

    harness = tmp_path / "test_rawops_helpers.cpp"
    binary = tmp_path / "test_rawops_helpers"
    harness.write_text(
        r"""
#include "torch_bridge_rawops.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>

using namespace xengine_ascend_rawops;

int main() {
    alignas(64) static char buf0[64];
    alignas(64) static char buf1[64];
    alignas(64) static char dummy[64];
    void* const p = static_cast<void*>(dummy);
    void* const s1 = reinterpret_cast<void*>(static_cast<uintptr_t>(0x1000));
    void* const s2 = reinterpret_cast<void*>(static_cast<uintptr_t>(0x2000));

    // 1. Dual-stream workspace isolation & zero launch-time allocation
    RawopsQ4WsManager mgr;
    assert(mgr.acquire_for_stream(0, s1) == nullptr);  // no alloc before preallocate

    int alloc_count = 0;
    // Unaligned allocation must be rejected
    assert(mgr.preallocate(0, [&](uint64_t) -> void* {
        alloc_count++;
        return reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(buf0) + 8u);
    }) == nullptr);
    assert(alloc_count == 1);
    assert(mgr.acquire_for_stream(0, s1) == nullptr);

    // Valid aligned preallocation
    void* pre0 = mgr.preallocate(0, [&](uint64_t bytes) -> void* {
        assert(bytes == kQ4CubeWsBytes);
        alloc_count++;
        return static_cast<void*>(buf0);
    });
    assert(pre0 == static_cast<void*>(buf0));
    assert(alloc_count == 2);

    // Idempotent preallocate
    assert(mgr.preallocate(0, [&](uint64_t) -> void* {
        alloc_count++;
        return static_cast<void*>(buf1);
    }) == static_cast<void*>(buf0));
    assert(alloc_count == 2);

    // First stream binds ownership; second stream on same device falls back (nullptr)
    assert(mgr.acquire_for_stream(0, s1) == static_cast<void*>(buf0));
    assert(mgr.acquire_for_stream(0, s1) == static_cast<void*>(buf0));
    assert(mgr.acquire_for_stream(0, s2) == nullptr);
    assert(alloc_count == 2);

    // Separate device binds independently to s2
    assert(mgr.preallocate(1, [&](uint64_t) -> void* {
        alloc_count++;
        return static_cast<void*>(buf1);
    }) == static_cast<void*>(buf1));
    assert(mgr.acquire_for_stream(1, s2) == static_cast<void*>(buf1));
    assert(mgr.acquire_for_stream(1, s1) == nullptr);
    assert(mgr.acquire_for_stream(0, s1) == static_cast<void*>(buf0));
    assert(mgr.acquire_for_stream(-1, s1) == nullptr);
    assert(mgr.acquire_for_stream(kMaxDevices, s1) == nullptr);

    // 2. Eligibility predicates (shapes, ws alignment/bytes, max_slots, Stage-1 AIV cap)
    assert(can_use_gdn_prefill_cube(
        p, p, p, p, p, p, p, p, p, pre0, kQ4CubeWsBytes,
        64, 1, 2, 4, 1024, 1568, /*is_decode=*/0, /*has_save=*/0, 24, 24));
    assert(!can_use_gdn_prefill_cube(
        p, p, p, p, p, p, p, p, p, pre0, kQ4CubeWsBytes,
        63, 1, 2, 4, 1024, 1568, 0, 0, 24, 24));  // num_rows < 64
    assert(!can_use_gdn_prefill_cube(
        p, p, p, p, p, p, p, p, p, pre0, kQ4CubeWsBytes,
        64, 1, 2, 4, 1024, 1568, 1, 0, 24, 24));  // decode
    assert(!can_use_gdn_prefill_cube(
        p, p, p, p, p, p, p, p, p, pre0, 384ull * 1024ull - 1u,
        64, 1, 2, 4, 1024, 1568, 0, 0, 24, 24));  // ws_bytes too small

    assert(can_use_idx_score_cube(
        p, p, p, p, p, p, pre0, kQ4CubeWsBytes, 16, 64, 128, 0, 0, 24, 24));
    assert(!can_use_idx_score_cube(
        p, p, p, p, p, p, pre0, kQ4CubeWsBytes, 16, 64, 127, 0, 0, 24, 24));
    assert(!can_use_idx_score_cube(
        p, p, p, p, p, p, pre0, kQ4CubeWsBytes, 16, 64, 128, 1, 0, 24, 24));

    assert(!can_use_qsa_paged_gqa_cube(
        p, p, p, p, p, p, p, nullptr, p, pre0, kQ4CubeWsBytes, 1, 4, 8, 0, 0, 24, 24));  // short ctx
    assert(can_use_qsa_paged_gqa_cube(
        p, p, p, p, p, p, p, nullptr, p, pre0, kQ4CubeWsBytes, 8, 4, 8, 0, 0, 24, 24));
    assert(!can_use_qsa_paged_gqa_cube(
        p, p, p, p, p, p, p, nullptr, p, pre0, kQ4CubeWsBytes, 8, 4, 8, 64, 0, 24, 24));  // null sparse_blks
    assert(can_use_qsa_paged_gqa_cube(
        p, p, p, p, p, p, p, p, p, pre0, kQ4CubeWsBytes, 1, 4, 8, 64, 0, 24, 24));

    // MoE decode Stage-1 AIV cap check: T=64, top_k=8, E_loc=64 -> worst_slots = 64 + 511/16 = 95
    // cap=5 -> aiv_cores*8 = 80 < 95 (reject); cap=6 -> 96 >= 95 (accept)
    assert(!can_use_moe_w8a8(
        p, p, p, nullptr, nullptr, p, p, p, p, p, p, p, p, p, p, p, p, p, p, p,
        64, 64, 2048, 512, 64, 8, 256, 0, /*max_aic=*/5, 24));
    assert(can_use_moe_w8a8(
        p, p, p, nullptr, nullptr, p, p, p, p, p, p, p, p, p, p, p, p, p, p, p,
        64, 64, 2048, 512, 64, 8, 256, 0, /*max_aic=*/6, 24));

    // MoE prefill max_slots check: T=512, top_k=8, E_loc=48 -> worst_slots = 48 + 4095/16 = 303
    assert(!can_use_moe_w8a8(
        p, p, p, nullptr, nullptr, p, p, p, p, p, p, p, p, p, p, p, p, p, p, p,
        512, 2048, 2048, 512, 48, 8, /*max_slots=*/256, 0, 24, 24));
    assert(can_use_moe_w8a8(
        p, p, p, nullptr, nullptr, p, p, p, p, p, p, p, p, p, p, p, p, p, p, p,
        512, 2048, 2048, 512, 48, 8, /*max_slots=*/304, 0, 24, 24));
    assert(!can_use_moe_w8a8(
        p, p, p, nullptr, p, p, p, p, p, p, p, p, p, p, p, p, p, p, p, p,
        16, 64, 2048, 512, 48, 8, 256, /*has_shared=*/1, 24, 24));

    // MoE W4A8 eligibility (DeepSeek-V4.1 8-die E_loc=48 & 16-die E_loc=24, H=5120, I=2304)
    assert(can_use_moe_w4a8(
        p, p, p, nullptr, nullptr, p, p, p, p, p, p, p, p, p, p, p, p, p, p, p,
        48, 5120, 2304, 48, 6, 256, /*scale_planes=*/2, /*has_shared=*/0, 24, 24));
    assert(can_use_moe_w4a8(
        p, p, p, nullptr, nullptr, p, p, p, p, p, p, p, p, p, p, p, p, p, p, p,
        96, 5120, 2304, 24, 6, 256, /*scale_planes=*/2, /*has_shared=*/0, 20, 20));
    assert(!can_use_moe_w4a8(
        p, p, p, nullptr, nullptr, p, p, p, p, p, p, p, p, p, p, p, p, p, p, p,
        129, 5120, 2304, 48, 6, 256, 2, 0, 24, 24));  // T > 128
    assert(!can_use_moe_w4a8(
        p, p, p, nullptr, nullptr, p, p, p, p, p, p, p, p, p, p, p, p, p, p, p,
        48, 5120, 2304, 48, 6, 256, /*scale_planes=*/3, 0, 24, 24));
    assert(!can_use_moe_w4a8(
        p, p, p, nullptr, nullptr, p, p, p, p, p, p, p, p, p, p, p, p, p, p, p,
        48, 5120, 2304, 48, 6, /*max_slots=*/128, 2, 0, 24, 24));
    assert(!can_use_moe_w4a8(
        p, p, p, nullptr, p, p, p, p, p, p, p, p, p, p, p, p, p, p, p, p,
        48, 5120, 2304, 48, 6, 256, 2, /*has_shared=*/1, 24, 24));

    // BF16 GEMM eligibility
    assert(can_use_bf16_gemm(p, p, p, 1, 16, 2048, 2048, 1, 0, 0));
    assert(can_use_bf16_gemm(p, p, p, 1, 16, 131072, 2048, 0, 1, 0));   // NZ trans_b=0 allows N>65535
    assert(!can_use_bf16_gemm(p, p, p, 1, 16, 131072, 2048, 1, 1, 0));  // NZ trans_b=1 requires N<=65535
    assert(!can_use_bf16_gemm(p, p, p, 2, 16, 2048, 2048, 1, 0, 0));    // batch != 1
    assert(!can_use_bf16_gemm(p, p, p, 1, 16, 2048, 2048, 1, 0, 1));    // out_f32 != 0

    // 3. Failure propagation (zero silent fallback) & finalize_launch_rc priority
    auto healthy_finalize = [](uint32_t rc) -> uint32_t { return rc; };
    auto broken_reg_finalize = [](uint32_t rc) -> uint32_t { return rc ? rc : 107000u; };

    int raw_calls = 0;
    assert(invoke_rawops_checked(healthy_finalize, [&]() { raw_calls++; return 0; }) == 0u);
    assert(raw_calls == 1);

    // Non-zero rawops return MUST propagate non-zero error (never 0)
    assert(invoke_rawops_checked(healthy_finalize, [&]() { raw_calls++; return -1; }) == kErrRawopsLaunchFailed);
    assert(invoke_rawops_checked(healthy_finalize, [&]() { raw_calls++; return -2; }) == kErrRawopsLaunchFailed);
    assert(raw_calls == 3);

    // Broken binary registration fails fast BEFORE calling rawops
    assert(invoke_rawops_checked(broken_reg_finalize, [&]() { raw_calls++; return 0; }) == 107000u);
    assert(raw_calls == 3);

    // Unsupported NZ rejection goes through finalize_launch_rc
    assert(reject_unsupported_nz(healthy_finalize) == kErrRawopsUnsupportedNz);
    assert(reject_unsupported_nz(broken_reg_finalize) == 107000u);

    std::printf("RAWOPS_HELPERS_ALL_PASS\n");
    return 0;
}
""",
        encoding="utf-8",
    )

    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            f"-I{CSRC_DIR}",
            str(harness),
            "-o",
            str(binary),
        ],
        check=True,
    )
    proc = subprocess.run([str(binary)], check=True, capture_output=True, text=True)
    assert "RAWOPS_HELPERS_ALL_PASS" in proc.stdout
