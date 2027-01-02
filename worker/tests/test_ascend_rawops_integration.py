# Copyright (c) 2026 xengine Contributors
# SPDX-License-Identifier: MIT

"""Deterministic guards for optional `deps/rawops` Ascend 910C/910B4 integration."""

from __future__ import annotations

from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[2]
CSRC_DIR = REPO_ROOT / "worker" / "xengine_worker" / "kernels_ascend" / "csrc"
CMAKELISTS = CSRC_DIR / "CMakeLists.txt"
TORCH_BRIDGE = CSRC_DIR / "torch_bridge.cpp"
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
    assert "-Wl,--wrap=RegisterAscendBinary" in cmake


def test_torch_bridge_rawops_guards_and_kill_switches() -> None:
    src = TORCH_BRIDGE.read_text(encoding="utf-8")

    # Exported ABI probe & atomic workspace cache (zero data race)
    assert "int32_t xengine_rawops_abi_version(void)" in src
    assert "std::atomic<void*> g_rawops_q4_ws[32];" in src

    # Pre-allocation in xengine_set_max_aiv_cores; Indexer/QSA must never aclrtMalloc inside ACLGraph
    idx_fn = src.split("uint32_t xengine_launch_qwen4_qsa_idx_score(")[1].split(
        "uint32_t xengine_launch_qwen4_qsa_tile_mean_idx_q("
    )[0]
    assert "xengine_get_rawops_q4_ws(/*allow_alloc=*/false)" in idx_fn

    qsa_fn = src.split("uint32_t xengine_launch_qwen4_qsa_paged_gqa_fwd(")[1].split(
        "uint32_t xengine_launch_qwen4_qsa_paged_gqa_splitk("
    )[0]
    assert "xengine_get_rawops_q4_ws(/*allow_alloc=*/false)" in qsa_fn
    assert "num_rows >= 8 || max_pages >= 32 || max_sparse_blks >= 64" in qsa_fn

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

    # Only non-APC, non-delta splitv GDN launcher routes to rawops Cube GDN prefill
    assert len(re.findall(r"rawops_910c_gdn_prefill_cube\(", src)) == 1
    assert len(re.findall(r"rawops_910c_qsa_idx_score_cube\(", src)) == 1
    assert len(re.findall(r"rawops_910c_qsa_paged_gqa_cube\(", src)) == 1
    assert len(re.findall(r"rawops_910c_moe_w8a8\(", src)) == 2
    assert len(re.findall(r"rawops_910c_bf16_gemm_ex\(", src)) == 1

    # NZ BF16 GEMM must never fall back into ND-only dsv41_cube_bf16_gemm
    gemm_fn = src.split("uint32_t xengine_launch_cube_bf16_gemm(")[1].split(
        "uint32_t xengine_launch_mix_w8a8_gemm("
    )[0]
    assert "if (b_is_nz != 0)" in gemm_fn
