// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT
//
// Stream-isolated workspace management, upfront eligibility predicates, and
// non-zero launch error propagation for optional `deps/rawops` Ascend kernels.

#pragma once

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <mutex>

namespace xengine_ascend_rawops {

constexpr uint64_t kQ4CubeWsBytes = 24ull * 384ull * 1024ull;  // 9 MiB L2-resident per-AIC workspace
constexpr int32_t kMaxDevices = 32;
constexpr uint32_t kErrRawopsLaunchFailed = 507000u;
constexpr uint32_t kErrRawopsUnsupportedNz = 100000u;

#ifndef XENGINE_RAWOPS_BUILD_AIC_CORES
#define XENGINE_RAWOPS_BUILD_AIC_CORES 24
#endif

constexpr int32_t kBuildAicCores = XENGINE_RAWOPS_BUILD_AIC_CORES;

// Per-device single-owner-stream 9 MiB Cube workspace.
//
// Thread/stream safety contract:
//   - Device memory is pre-allocated ONLY via `preallocate(dev, alloc_fn)` during
//     worker initialization (`xengine_set_max_aiv_cores`), never inside kernel launch
//     entry points (0 `aclrtMalloc` calls during GDN / Indexer / QSA launches).
//   - `acquire_for_stream(dev, stream)` binds the workspace on first use to a single
//     owner `aclrtStream` (`_xe_s` resolved inside `XENGINE_DISPATCH_STREAM`). Any
//     other stream on the same device receives `nullptr` and falls back to XEngine's
//     native kernel, preventing concurrent cross-stream device workspace corruption.
//   - ACLGraph constraint: graphs captured using `rawops` Cube GDN/Indexer/QSA on the
//     owner stream MUST be replayed on that same owner stream and serialized against
//     eager calls on that stream (cross-stream replay of a captured graph sharing this
//     workspace is unsupported).
struct RawopsQ4WsManager {
    struct Slot {
        std::atomic<void*> ptr{nullptr};
        std::atomic<bool> bound{false};
        std::atomic<uintptr_t> owner_stream{0};
    };

    std::mutex mu;
    Slot slots[kMaxDevices];

    template <typename AllocFn>
    void* preallocate(int32_t dev, AllocFn&& alloc_fn) {
        if (dev < 0 || dev >= kMaxDevices) {
            return nullptr;
        }
        void* p = slots[dev].ptr.load(std::memory_order_acquire);
        if (p != nullptr) {
            return p;
        }
        std::lock_guard<std::mutex> lk(mu);
        p = slots[dev].ptr.load(std::memory_order_relaxed);
        if (p == nullptr) {
            void* mem = alloc_fn(kQ4CubeWsBytes);
            if (mem != nullptr && (reinterpret_cast<uintptr_t>(mem) & 63u) == 0u) {
                slots[dev].ptr.store(mem, std::memory_order_release);
                p = mem;
            }
        }
        return p;
    }

    void* acquire_for_stream(int32_t dev, void* stream) {
        if (dev < 0 || dev >= kMaxDevices) {
            return nullptr;
        }
        Slot& slot = slots[dev];
        void* p = slot.ptr.load(std::memory_order_acquire);
        if (p == nullptr || (reinterpret_cast<uintptr_t>(p) & 63u) != 0u) {
            return nullptr;
        }
        const uintptr_t cur = reinterpret_cast<uintptr_t>(stream);
        if (slot.bound.load(std::memory_order_acquire)) {
            return (slot.owner_stream.load(std::memory_order_relaxed) == cur) ? p : nullptr;
        }
        std::lock_guard<std::mutex> lk(mu);
        if (!slot.bound.load(std::memory_order_relaxed)) {
            slot.owner_stream.store(cur, std::memory_order_relaxed);
            slot.bound.store(true, std::memory_order_release);
            return p;
        }
        return (slot.owner_stream.load(std::memory_order_relaxed) == cur) ? p : nullptr;
    }
};

inline int32_t effective_aic_cap(int32_t max_aic, int32_t build_aic = kBuildAicCores) {
    if (build_aic <= 0) {
        return 0;
    }
    return (max_aic > 0 && max_aic <= build_aic) ? max_aic : build_aic;
}

inline bool can_use_gdn_prefill_cube(
    const void* qkv_conv,
    const void* qkvzba,
    const void* ssm_states,
    const void* a_log,
    const void* dt_bias,
    const void* y_raw,
    const void* qsl,
    const void* req_slots,
    const void* positions,
    const void* ws,
    uint64_t ws_bytes,
    int32_t num_rows,
    int32_t num_seqs,
    int32_t n_k,
    int32_t n_v,
    int32_t conv_dim,
    int32_t proj_dim,
    int32_t is_decode,
    int32_t has_save,
    int32_t max_aic,
    int32_t build_aic = kBuildAicCores)
{
    if (is_decode != 0 || has_save != 0 || num_rows < 64) return false;
    if (num_seqs <= 0 || num_seqs > (INT32_MAX - 16)) return false;
    if (n_k <= 0 || n_v <= 0 || n_v > 32 || n_k > n_v || (n_v % n_k) != 0) return false;
    if (conv_dim < (2 * n_k + n_v) * 128 || conv_dim > 1048576 || (conv_dim & 15) != 0) return false;
    if (proj_dim < conv_dim + n_v * 128 + 2 * n_v || proj_dim > (INT32_MAX / 2) || (proj_dim & 15) != 0) return false;
    if (max_aic < 0) return false;
    if (!qkv_conv || !qkvzba || !ssm_states || !a_log || !dt_bias ||
        !y_raw || !qsl || !req_slots || !positions || !ws) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(ws) & 63u) != 0u) return false;
    const int64_t total_tasks = static_cast<int64_t>(num_seqs) * static_cast<int64_t>(n_v);
    if (total_tasks > INT32_MAX) return false;
    const int32_t cap = effective_aic_cap(max_aic, build_aic);
    if (cap <= 0) return false;
    const uint64_t grid = static_cast<uint64_t>(total_tasks < cap ? total_tasks : cap);
    return ws_bytes >= grid * 384ull * 1024ull;
}

inline bool can_use_idx_score_cube(
    const void* idx_q,
    const void* idx_k_comp,
    const void* block_table,
    const void* positions,
    const void* tok_to_seq,
    const void* scores_out,
    const void* ws,
    uint64_t ws_bytes,
    int32_t num_rows,
    int32_t max_pages,
    int32_t max_blks,
    int32_t has_min_pos,
    int32_t group_q,
    int32_t max_aic,
    int32_t build_aic = kBuildAicCores)
{
    if (has_min_pos != 0 || max_blks < 128) return false;
    if (num_rows <= 0 || num_rows > (INT32_MAX - 48)) return false;
    if (max_pages <= 0 || max_pages > (INT32_MAX / 4)) return false;
    if (max_blks > (INT32_MAX - 511) || max_aic < 0) return false;
    if (!idx_q || !idx_k_comp || !block_table || !positions || !tok_to_seq || !scores_out || !ws) return false;
    if ((reinterpret_cast<uintptr_t>(ws) & 63u) != 0u) return false;

    const int32_t q_group = (group_q != 0) ? 16 : 1;
    const int64_t n_chunks = (static_cast<int64_t>(num_rows) + q_group - 1) / q_group;
    const int32_t n_tiles = (max_blks + 127) / 128;
    const int32_t cap = effective_aic_cap(max_aic, build_aic);
    if (cap <= 0) return false;
    int32_t tile_splits = 1;
    if (n_chunks < cap) {
        tile_splits = static_cast<int32_t>((cap + n_chunks - 1) / n_chunks);
    } else if (n_chunks < 2 * cap && n_tiles >= 2) {
        tile_splits = 2;
    }
    if (tile_splits > n_tiles) tile_splits = n_tiles;
    if (tile_splits < 1) tile_splits = 1;

    const int64_t total_tasks = n_chunks * static_cast<int64_t>(tile_splits);
    if (total_tasks > INT32_MAX) return false;
    const uint64_t grid = static_cast<uint64_t>(total_tasks < cap ? total_tasks : cap);
    return ws_bytes >= grid * 128ull * 1024ull;
}

inline bool can_use_qsa_paged_gqa_cube(
    const void* q,
    const void* gate,
    const void* k_cache,
    const void* v_cache,
    const void* block_table,
    const void* positions,
    const void* tok_to_seq,
    const void* sparse_blks,
    const void* out,
    const void* ws,
    uint64_t ws_bytes,
    int32_t num_rows,
    int32_t Hq,
    int32_t max_pages,
    int32_t max_sparse_blks,
    int32_t group_q,
    int32_t max_aic,
    int32_t build_aic = kBuildAicCores)
{
    if (!(num_rows >= 8 || max_pages >= 32 || max_sparse_blks >= 64)) return false;
    if (num_rows <= 0 || num_rows > (INT32_MAX - 16) || Hq <= 0 || Hq > 16) return false;
    if (max_pages <= 0 || max_pages > (INT32_MAX / 16) || max_aic < 0) return false;
    if (max_sparse_blks < 0 || max_sparse_blks > (INT32_MAX - 128) ||
        (max_sparse_blks > 0 && !sparse_blks)) {
        return false;
    }
    if (!q || !gate || !k_cache || !v_cache || !block_table || !positions || !tok_to_seq || !out || !ws) {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(ws) & 63u) != 0u) return false;

    const bool is_sparse = (sparse_blks != nullptr && max_sparse_blks > 0);
    const bool use_gq = (group_q != 0) && !is_sparse && Hq <= 8;
    const int32_t q_group = use_gq ? (16 / Hq) : 1;
    const int64_t n_chunks = (static_cast<int64_t>(num_rows) + q_group - 1) / q_group;
    if (n_chunks > INT32_MAX) return false;
    const int32_t cap = effective_aic_cap(max_aic, build_aic);
    if (cap <= 0) return false;
    const uint64_t grid = static_cast<uint64_t>(n_chunks < cap ? n_chunks : cap);
    return ws_bytes >= grid * 192ull * 1024ull;
}

inline bool can_use_moe_w8a8(
    const void* x,
    const void* topk_ids,
    const void* topk_w,
    const void* shared_partial,
    const void* shared_gate,
    const void* w13_nz,
    const void* w13_sc,
    const void* w2_nz,
    const void* w2_sc,
    const void* num_act,
    const void* slot_eid,
    const void* slot_cnt,
    const void* slot_xsc,
    const void* tok_map,
    const void* a13_zz,
    const void* c13_i32,
    const void* a2_zz,
    const void* a2_sc,
    const void* c2_i32,
    const void* out,
    int32_t T,
    int32_t T_max,
    int32_t H,
    int32_t I,
    int32_t E_loc,
    int32_t top_k,
    int32_t max_slots,
    int32_t has_shared,
    int32_t max_aic,
    int32_t build_aic = kBuildAicCores)
{
    if (!x || !topk_ids || !topk_w || !w13_nz || !w13_sc || !w2_nz || !w2_sc || !out) return false;
    if (!num_act || !slot_eid || !slot_cnt || !slot_xsc || !tok_map) return false;
    if (!a13_zz || !c13_i32 || !a2_zz || !a2_sc || !c2_i32) return false;
    if (has_shared != 0 && (!shared_partial || !shared_gate)) return false;
    if (T <= 0 || T > T_max || T > 2048 || E_loc <= 0 || E_loc > 128 || top_k <= 0 || top_k > 16) return false;
    if (H <= 0 || H > 4096 || (H & 255) != 0) return false;
    if (I <= 0 || I > 1024 || (I & 127) != 0 || ((2 * I) & 255) != 0) return false;
    if (max_slots < 256 || (max_slots & 7) != 0 || max_aic < 0) return false;

    const int32_t cap = effective_aic_cap(max_aic, build_aic);
    if (cap <= 0) return false;
    const int64_t n_hits = static_cast<int64_t>(T) * static_cast<int64_t>(top_k);
    if (T > 128 || n_hits > 1024) {
        if (max_slots > 2048) return false;
        const int64_t worst_slots = std::min<int64_t>(
            n_hits, static_cast<int64_t>(E_loc) + (n_hits - 1) / 16);
        return static_cast<int64_t>(max_slots) >= worst_slots;
    }
    const int64_t aiv_cores = static_cast<int64_t>(cap) * 2LL;
    const int64_t worst_slots = std::min<int64_t>(
        256, std::min<int64_t>(n_hits, static_cast<int64_t>(E_loc) + (n_hits - 1) / 16));
    return aiv_cores * 8LL >= worst_slots;
}

inline bool can_use_moe_w4a8(
    const void* x,
    const void* topk_ids,
    const void* topk_w,
    const void* shared_partial,
    const void* shared_gate,
    const void* w13_nz,
    const void* w13_sc,
    const void* w2_nz,
    const void* w2_sc,
    const void* num_act,
    const void* slot_eid,
    const void* slot_cnt,
    const void* slot_xsc,
    const void* tok_map,
    const void* a13_zz,
    const void* c13_i32,
    const void* a2_zz,
    const void* a2_sc,
    const void* c2_i32,
    const void* out,
    int32_t T,
    int32_t H,
    int32_t I,
    int32_t E_loc,
    int32_t top_k,
    int32_t max_slots,
    int32_t scale_planes,
    int32_t has_shared,
    int32_t max_aic,
    int32_t build_aic = kBuildAicCores)
{
    if (!x || !topk_ids || !topk_w || !w13_nz || !w13_sc || !w2_nz || !w2_sc || !out) return false;
    if (!num_act || !slot_eid || !slot_cnt || !slot_xsc || !tok_map) return false;
    if (!a13_zz || !c13_i32 || !a2_zz || !a2_sc || !c2_i32) return false;
    if (has_shared != 0 && (!shared_partial || !shared_gate)) return false;
    if (T <= 0 || T > 128 || E_loc <= 0 || E_loc > 128 || top_k <= 0 || top_k > 16) return false;
    if (H <= 0 || H > 5120 || (H & 255) != 0) return false;
    if (I <= 0 || I > 2560 || (I & 255) != 0) return false;
    if (scale_planes != 1 && scale_planes != 2) return false;
    if (max_slots < 256 || max_slots > 1024 || (max_slots & 7) != 0 || max_aic < 0) return false;
    if (effective_aic_cap(max_aic, build_aic) <= 0) return false;
    const int64_t n_hits = static_cast<int64_t>(T) * static_cast<int64_t>(top_k);
    const int64_t worst_slots = std::min<int64_t>(
        n_hits, static_cast<int64_t>(E_loc) + (n_hits - 1) / 8);
    return static_cast<int64_t>(max_slots) >= worst_slots;
}

inline bool can_use_bf16_gemm(
    const void* a,
    const void* b,
    const void* c,
    int32_t batch,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t is_trans_b,
    int32_t b_is_nz,
    int32_t out_f32)
{
    if (batch != 1 || out_f32 != 0) return false;
    if (!a || !b || !c || M <= 0 || N <= 0 || K <= 0) return false;
    if ((N & 15) != 0 || (K & 15) != 0 || K > 65535) return false;
    if (b_is_nz != 0) {
        if (is_trans_b != 0 && N > 65535) return false;
    } else {
        if (is_trans_b == 0 && N > 65535) return false;
    }
    return true;
}

// Execute an already-validated `rawops` call with `#160` launch-status semantics:
//   - Fails fast BEFORE invoking `rawops_fn` if Ascend binary registration failed.
//   - Never silently falls back to a native kernel on non-zero return (avoids masking
//     partial multi-stage submissions or genuine ACL launch errors).
template <typename FinalizeFn, typename RawopsFn>
inline uint32_t invoke_rawops_checked(FinalizeFn&& finalize_fn, RawopsFn&& rawops_fn) {
    uint32_t reg_rc = finalize_fn(0u);
    if (reg_rc != 0u) {
        return reg_rc;
    }
    int32_t rc = rawops_fn();
    if (rc != 0) {
        return finalize_fn(kErrRawopsLaunchFailed);
    }
    return finalize_fn(0u);
}

template <typename FinalizeFn>
inline uint32_t reject_unsupported_nz(FinalizeFn&& finalize_fn) {
    uint32_t reg_rc = finalize_fn(0u);
    if (reg_rc != 0u) {
        return reg_rc;
    }
    return finalize_fn(kErrRawopsUnsupportedNz);
}

}  // namespace xengine_ascend_rawops
