// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT
//
// Portable HGGC / CUDA kernels for T-Head Zhenwu 810E (`ppu001`).
// Uses zero NVIDIA-only PTX inline assembly so HGGC 12.3 compiles cleanly to native AIU code.

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#define XENGINE_SAIL_CUDA_CHECK(expr)                                                 \
    do {                                                                            \
        cudaError_t _err = (expr);                                                  \
        if (_err != cudaSuccess) {                                                  \
            throw std::runtime_error(                                               \
                std::string("SAIL CUDA error: ") + cudaGetErrorString(_err));       \
        }                                                                           \
    } while (0)

namespace {

constexpr int kRingSlots = 4;
constexpr int kMaxBlocks = 64;
constexpr int kMaxRanks = 8;
// 256 KiB arrival flags + 256 KiB completion flags, 64-byte cacheline isolated per flag.
constexpr int64_t kReadyFlagsBase = 0;
constexpr int64_t kDoneFlagsBase = 262144;
constexpr int64_t kDataBaseOffset = 524288;

__device__ __forceinline__ unsigned long long* flag_slot_ptr(
    char* ipc_base,
    int64_t region_base,
    int slot,
    int block_idx,
    int phase,
    int peer) {
    const int64_t idx =
        (((static_cast<int64_t>(slot) * kMaxBlocks + block_idx) * 2 + phase) * kMaxRanks + peer);
    return reinterpret_cast<unsigned long long*>(ipc_base + region_base + idx * 64);
}

__device__ __forceinline__ bool spin_wait_flag(
    unsigned long long* local_flag,
    unsigned long long target,
    const volatile uint64_t* abort_ptr) {
    uint32_t iters = 0;
    while (atomicAdd(local_flag, 0ULL) < target) {
        if ((++iters & 0xFFFU) == 0U && abort_ptr != nullptr && *abort_ptr != 0ULL) {
            return false;
        }
    }
    return true;
}

__device__ __forceinline__ uint4 ld_volatile_u4(const uint4* ptr) {
    const volatile uint32_t* p = reinterpret_cast<const volatile uint32_t*>(ptr);
    uint4 out;
    out.x = p[0];
    out.y = p[1];
    out.z = p[2];
    out.w = p[3];
    return out;
}

__device__ __forceinline__ void st_volatile_u4(uint4* ptr, const uint4& v) {
    volatile uint32_t* p = reinterpret_cast<volatile uint32_t*>(ptr);
    p[0] = v.x;
    p[1] = v.y;
    p[2] = v.z;
    p[3] = v.w;
}

__device__ __forceinline__ void unpack_bf16x8(const uint4& u, float out[8]) {
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(p[i]);
        out[2 * i + 0] = f.x;
        out[2 * i + 1] = f.y;
    }
}

__device__ __forceinline__ uint4 pack_bf16x8(const float in[8]) {
    uint4 u;
    __nv_bfloat162* p = reinterpret_cast<__nv_bfloat162*>(&u);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        p[i] = __floats2bfloat162_rn(in[2 * i + 0], in[2 * i + 1]);
    }
    return u;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFU, v, mask);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFU, v, mask));
    }
    return v;
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t u) {
    return u ? __uint_as_float(static_cast<uint32_t>(u) << 23) : 5.877471754111438e-39f;
}

__device__ __forceinline__ float fast_round_pow2_scale(float amax, float inv_max) {
    const float x = amax * inv_max;
    const uint32_t bits = __float_as_uint(x);
    const int exp_x = static_cast<int>((bits >> 23) & 0xFFU);
    const uint32_t man = bits & 0x7FFFFFU;
    const int ceil_log2 = exp_x - 127 + (man != 0U ? 1 : 0);
    const int biased = max(1, min(254, ceil_log2 + 127));
    return __uint_as_float(static_cast<uint32_t>(biased) << 23);
}

// Exact IEEE-style E4M3fn (1-4-3, bias 7, max 448.0, no inf) round-to-nearest-even -> float32.
__device__ __forceinline__ float round_via_e4m3fn(float x) {
    if (!(x == x)) return 0.0f;
    const uint32_t sign = __float_as_uint(x) & 0x80000000U;
    float ax = fabsf(x);
    if (ax >= 448.0f) {
        return __uint_as_float(sign | __float_as_uint(448.0f));
    }
    if (ax < 9.765625e-4f) {  // < 2^-10 -> subnormal in E4M3fn (step 2^-9 = 0.001953125)
        const float scaled = ax * 512.0f;
        int q = __float2int_rn(scaled);
        q = min(max(q, 0), 8);
        return __uint_as_float(sign | __float_as_uint(static_cast<float>(q) * 0.001953125f));
    }
    const uint32_t bits = __float_as_uint(ax);
    int f_exp = static_cast<int>((bits >> 23) & 0xFFU) - 127;
    f_exp = max(-6, min(8, f_exp));
    const float step = __uint_as_float(static_cast<uint32_t>((f_exp - 3) + 127) << 23);
    float rounded = static_cast<float>(__float2int_rn(ax / step)) * step;
    if (rounded > 448.0f) rounded = 448.0f;
    return __uint_as_float(sign | __float_as_uint(rounded));
}

// Exact E2M1fn round-to-nearest-even -> float32 in [-6.0, 6.0].
__device__ __forceinline__ float round_via_e2m1fn(float x) {
    const float sgn = x < 0.0f ? -1.0f : 1.0f;
    const float ax = fminf(fabsf(x), 6.0f);
    float mag;
    if (ax <= 0.25f) {
        mag = 0.0f;
    } else if (ax < 0.75f) {
        mag = 0.5f;
    } else if (ax <= 1.25f) {
        mag = 1.0f;
    } else if (ax < 1.75f) {
        mag = 1.5f;
    } else if (ax <= 2.5f) {
        mag = 2.0f;
    } else if (ax < 3.5f) {
        mag = 3.0f;
    } else if (ax <= 5.0f) {
        mag = 4.0f;
    } else {
        mag = 6.0f;
    }
    return mag == 0.0f ? 0.0f : copysignf(mag, sgn);
}

// ---------------------------------------------------------------------------
// 1. ICNLink P2P IPC Collectives (One-Shot + Two-Shot Push, CUDA-Graph-Safe)
// ---------------------------------------------------------------------------

}  // namespace
