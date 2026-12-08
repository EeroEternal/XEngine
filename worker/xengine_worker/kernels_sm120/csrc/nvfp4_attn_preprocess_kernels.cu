// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

namespace {

constexpr int kCvtFp4EltsPerThread = 16;

template <typename T>
struct PairTraits;

template <>
struct PairTraits<half> {
    using Pair = half2;
};

template <>
struct PairTraits<__nv_bfloat16> {
    using Pair = __nv_bfloat162;
};

template <typename T>
struct PackedVec16 {
    typename PairTraits<T>::Pair elts[8];
};

__device__ __forceinline__ float2 packed_pair_to_float2(half2 v) {
    return __half22float2(v);
}

__device__ __forceinline__ float2 packed_pair_to_float2(__nv_bfloat162 v) {
    return __bfloat1622float2(v);
}

template <typename T>
__device__ __forceinline__ typename PairTraits<T>::Pair float2_to_packed_pair(float2 v);

template <>
__device__ __forceinline__ half2 float2_to_packed_pair<half>(float2 v) {
    return __float22half2_rn(v);
}

template <>
__device__ __forceinline__ __nv_bfloat162 float2_to_packed_pair<__nv_bfloat16>(float2 v) {
    return __floats2bfloat162_rn(v.x, v.y);
}

__device__ __forceinline__ uint32_t fp32_vec8_to_e2m1(const float2* array) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint32_t val;
    asm volatile(
        "{\n"
        ".reg .b8 b0;\n"
        ".reg .b8 b1;\n"
        ".reg .b8 b2;\n"
        ".reg .b8 b3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "mov.b32 %0, {b0, b1, b2, b3};\n"
        "}"
        : "=r"(val)
        : "f"(array[0].x), "f"(array[0].y), "f"(array[1].x), "f"(array[1].y),
          "f"(array[2].x), "f"(array[2].y), "f"(array[3].x), "f"(array[3].y));
    return val;
#else
    (void)array;
    return 0u;
#endif
}

template <typename T>
__device__ __forceinline__ void mma_m16n8k16_f32_accum(
    float& d0,
    float& d1,
    float& d2,
    float& d3,
    uint32_t a0,
    uint32_t a1,
    uint32_t a2,
    uint32_t a3,
    uint32_t b0,
    uint32_t b1) {
    if constexpr (std::is_same_v<T, half>) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
    }
}

template <uint32_t kHeadDim, uint32_t kBlockSize, bool kComputeBlockMean, typename T>
__global__ void scaled_fp4_center_q_quant_kernel(
    const T* __restrict__ input,
    T* __restrict__ qm,
    uint8_t* __restrict__ output,
    uint8_t* __restrict__ output_sf,
    int num_tokens,
    int64_t stride_bz_in,
    int64_t stride_h_in,
    int64_t stride_seq_in,
    int64_t stride_bz_qm,
    int64_t stride_h_qm,
    int64_t stride_grp_qm,
    int64_t stride_bz_out,
    int64_t stride_h_out,
    int64_t stride_seq_out,
    int64_t stride_bz_sf,
    int64_t stride_h_sf,
    int64_t stride_seq_sf) {
    using PackedVecT = PackedVec16<T>;
    using PairType = typename PairTraits<T>::Pair;

    const int batch_id = blockIdx.y;
    const int head_id = blockIdx.z;
    const int token_block_id = blockIdx.x;

    constexpr uint32_t kThreadsPerToken = kHeadDim / kCvtFp4EltsPerThread;
    constexpr uint32_t kBlockThreads = kBlockSize * kThreadsPerToken;
    constexpr uint32_t kNumWarps = kBlockThreads / 32;

    const uint32_t local_token_id = threadIdx.x / kThreadsPerToken;
    const uint32_t col_vec = threadIdx.x % kThreadsPerToken;
    const int token_id = token_block_id * static_cast<int>(kBlockSize) +
                         static_cast<int>(local_token_id);

    PackedVecT in_vec;
#pragma unroll
    for (int i = 0; i < kCvtFp4EltsPerThread / 2; ++i) {
        reinterpret_cast<uint32_t&>(in_vec.elts[i]) = 0u;
    }

    if (token_id < num_tokens) {
        in_vec = reinterpret_cast<PackedVecT const*>(
            input + batch_id * stride_bz_in + head_id * stride_h_in +
            token_id * stride_seq_in + col_vec * kCvtFp4EltsPerThread)[0];
    }

    PackedVecT qm_vec;
    if constexpr (kComputeBlockMean) {
        __shared__ float smem_warp_sum[kNumWarps][kHeadDim];
        __shared__ alignas(16) PackedVecT smem_qm[kThreadsPerToken];

        const uint32_t warp_id = threadIdx.x / 32;
        const uint32_t lane_id = threadIdx.x % 32;
        float thread_sum[kCvtFp4EltsPerThread];
#pragma unroll
        for (int i = 0; i < kCvtFp4EltsPerThread / 2; ++i) {
            float2 f2 = packed_pair_to_float2(in_vec.elts[i]);
            thread_sum[2 * i] = f2.x;
            thread_sum[2 * i + 1] = f2.y;
        }
#pragma unroll
        for (int j = 0; j < kCvtFp4EltsPerThread; ++j) {
            thread_sum[j] += __shfl_down_sync(0xffffffff, thread_sum[j], 16);
            thread_sum[j] += __shfl_down_sync(0xffffffff, thread_sum[j], 8);
            if constexpr (kThreadsPerToken == 4) {
                thread_sum[j] += __shfl_down_sync(0xffffffff, thread_sum[j], 4);
            }
        }
        if (lane_id < kThreadsPerToken) {
#pragma unroll
            for (int j = 0; j < kCvtFp4EltsPerThread; ++j) {
                smem_warp_sum[warp_id][lane_id * kCvtFp4EltsPerThread + j] = thread_sum[j];
            }
        }
        __syncthreads();

        if (threadIdx.x < kHeadDim / 2) {
            const uint32_t pair_idx = threadIdx.x;
            float sum_x = 0.0f;
            float sum_y = 0.0f;
#pragma unroll
            for (uint32_t w = 0; w < kNumWarps; ++w) {
                sum_x += smem_warp_sum[w][2 * pair_idx];
                sum_y += smem_warp_sum[w][2 * pair_idx + 1];
            }
            constexpr float kInvBlock = 1.0f / static_cast<float>(kBlockSize);
            PairType mean_pair =
                float2_to_packed_pair<T>(make_float2(sum_x * kInvBlock, sum_y * kInvBlock));
            reinterpret_cast<PairType*>(smem_qm)[pair_idx] = mean_pair;
            reinterpret_cast<PairType*>(
                qm + batch_id * stride_bz_qm + head_id * stride_h_qm +
                token_block_id * stride_grp_qm)[pair_idx] = mean_pair;
        }
        __syncthreads();
        qm_vec = smem_qm[col_vec];
    } else {
        qm_vec = reinterpret_cast<PackedVecT const*>(
            qm + batch_id * stride_bz_qm + head_id * stride_h_qm +
            col_vec * kCvtFp4EltsPerThread)[0];
    }

#pragma unroll
    for (int i = 0; i < kCvtFp4EltsPerThread / 2; ++i) {
        in_vec.elts[i] = __hsub2(in_vec.elts[i], qm_vec.elts[i]);
    }

    auto local_max = __habs2(in_vec.elts[0]);
#pragma unroll
    for (int i = 1; i < kCvtFp4EltsPerThread / 2; ++i) {
        local_max = __hmax2(local_max, __habs2(in_vec.elts[i]));
    }
    float2 max_f2 = packed_pair_to_float2(local_max);
    float vec_max = fmaxf(max_f2.x, max_f2.y);
    float sf_val = vec_max / 6.0f;
    uint8_t sf_fp8;
    reinterpret_cast<__nv_fp8_e4m3&>(sf_fp8) = __nv_fp8_e4m3(sf_val);
    sf_val = float(reinterpret_cast<__nv_fp8_e4m3&>(sf_fp8));
    float sf_inv = (sf_val == 0.0f) ? 0.0f : 1.0f / sf_val;

    float2 fp2_vals[kCvtFp4EltsPerThread / 2];
#pragma unroll
    for (int i = 0; i < kCvtFp4EltsPerThread / 2; ++i) {
        fp2_vals[i] = packed_pair_to_float2(in_vec.elts[i]);
        fp2_vals[i].x *= sf_inv;
        fp2_vals[i].y *= sf_inv;
    }

    uint32_t e2m1_vals[2];
    e2m1_vals[0] = fp32_vec8_to_e2m1(fp2_vals);
    e2m1_vals[1] = fp32_vec8_to_e2m1(fp2_vals + 4);

    reinterpret_cast<uint64_t*>(
        output + batch_id * stride_bz_out + head_id * stride_h_out +
        token_id * stride_seq_out + col_vec * (kCvtFp4EltsPerThread / 2))[0] =
        reinterpret_cast<uint64_t*>(e2m1_vals)[0];

    uint8_t* sf_base = output_sf + batch_id * stride_bz_sf + head_id * stride_h_sf +
                       (token_id / 64) * 64 * stride_seq_sf;
    uint32_t tok_local = token_id % 64;
    uint32_t off_local = (col_vec / 4) * 256 + (tok_local % 16) * 16 +
                         (tok_local / 16) * 4 + (col_vec % 4);
    sf_base[off_local] = sf_fp8;
}

template <uint32_t kHeadDim, uint32_t kBlockSize, typename T>
__global__ void scaled_fp4_center_k_quant_permute_kernel(
    const T* __restrict__ input,
    const T* __restrict__ km,
    uint8_t* __restrict__ output,
    uint8_t* __restrict__ output_sf,
    int num_tokens,
    int64_t stride_bz_in,
    int64_t stride_h_in,
    int64_t stride_seq_in,
    int64_t stride_bz_km,
    int64_t stride_h_km,
    int64_t stride_bz_out,
    int64_t stride_h_out,
    int64_t stride_seq_out,
    int64_t stride_bz_sf,
    int64_t stride_h_sf,
    int64_t stride_seq_sf) {
    using PackedVecT = PackedVec16<T>;

    const int batch_id = blockIdx.y;
    const int head_id = blockIdx.z;
    const int token_block_id = blockIdx.x;

    constexpr uint32_t kThreadsPerToken = kHeadDim / kCvtFp4EltsPerThread;
    const uint32_t local_token_id = threadIdx.x / kThreadsPerToken;
    const uint32_t col_vec = threadIdx.x % kThreadsPerToken;
    const int token_id = token_block_id * static_cast<int>(kBlockSize) +
                         static_cast<int>(local_token_id);

    const uint32_t res = local_token_id % 32;
    const int load_token_id = token_block_id * static_cast<int>(kBlockSize) +
                              static_cast<int>((local_token_id / 32) * 32 +
                                               (res / 8) * 2 +
                                               ((res % 8) / 2) * 8 +
                                               (res % 8) % 2);

    PackedVecT in_vec;
#pragma unroll
    for (int i = 0; i < kCvtFp4EltsPerThread / 2; ++i) {
        reinterpret_cast<uint32_t&>(in_vec.elts[i]) = 0u;
    }

    if (load_token_id < num_tokens) {
        in_vec = reinterpret_cast<PackedVecT const*>(
            input + batch_id * stride_bz_in + head_id * stride_h_in +
            load_token_id * stride_seq_in + col_vec * kCvtFp4EltsPerThread)[0];
        PackedVecT km_vec = reinterpret_cast<PackedVecT const*>(
            km + batch_id * stride_bz_km + head_id * stride_h_km +
            col_vec * kCvtFp4EltsPerThread)[0];
#pragma unroll
        for (int i = 0; i < kCvtFp4EltsPerThread / 2; ++i) {
            in_vec.elts[i] = __hsub2(in_vec.elts[i], km_vec.elts[i]);
        }
    }

    auto local_max = __habs2(in_vec.elts[0]);
#pragma unroll
    for (int i = 1; i < kCvtFp4EltsPerThread / 2; ++i) {
        local_max = __hmax2(local_max, __habs2(in_vec.elts[i]));
    }
    float2 max_f2 = packed_pair_to_float2(local_max);
    float vec_max = fmaxf(max_f2.x, max_f2.y);
    float sf_val = vec_max / 6.0f;
    uint8_t sf_fp8;
    reinterpret_cast<__nv_fp8_e4m3&>(sf_fp8) = __nv_fp8_e4m3(sf_val);
    sf_val = float(reinterpret_cast<__nv_fp8_e4m3&>(sf_fp8));
    float sf_inv = (sf_val == 0.0f) ? 0.0f : 1.0f / sf_val;

    float2 fp2_vals[kCvtFp4EltsPerThread / 2];
#pragma unroll
    for (int i = 0; i < kCvtFp4EltsPerThread / 2; ++i) {
        fp2_vals[i] = packed_pair_to_float2(in_vec.elts[i]);
        fp2_vals[i].x *= sf_inv;
        fp2_vals[i].y *= sf_inv;
    }

    uint32_t e2m1_vals[2];
    e2m1_vals[0] = fp32_vec8_to_e2m1(fp2_vals);
    e2m1_vals[1] = fp32_vec8_to_e2m1(fp2_vals + 4);

    reinterpret_cast<uint64_t*>(
        output + batch_id * stride_bz_out + head_id * stride_h_out +
        token_id * stride_seq_out + col_vec * (kCvtFp4EltsPerThread / 2))[0] =
        reinterpret_cast<uint64_t*>(e2m1_vals)[0];

    uint8_t* sf_base = output_sf + batch_id * stride_bz_sf + head_id * stride_h_sf +
                       (token_id / 64) * 64 * stride_seq_sf;
    uint32_t tok_local = token_id % 64;
    uint32_t off_local = (col_vec / 4) * 256 + (tok_local % 16) * 16 +
                         (tok_local / 16) * 4 + (col_vec % 4);
    sf_base[off_local] = sf_fp8;
}

template <uint32_t kHeadDim, uint32_t kBlockSize, typename T>
__global__ void scaled_fp4_quant_trans_v_kernel(
    const T* __restrict__ input,
    uint8_t* __restrict__ output,
    uint8_t* __restrict__ output_sf,
    int num_tokens,
    int64_t stride_bz_in,
    int64_t stride_h_in,
    int64_t stride_seq_in,
    int64_t stride_bz_out,
    int64_t stride_h_out,
    int64_t stride_d_out,
    int64_t stride_bz_sf,
    int64_t stride_h_sf,
    int64_t stride_d_sf) {
    using PackedVecT = PackedVec16<T>;

    const int batch_id = blockIdx.y;
    const int head_id = blockIdx.z;
    const int token_block_id = blockIdx.x;

    constexpr uint32_t kThreadsPerToken = kHeadDim / kCvtFp4EltsPerThread;
    constexpr uint32_t kThreadsPerSeq = kBlockSize / kCvtFp4EltsPerThread;

    const int token_id = token_block_id * static_cast<int>(kBlockSize) +
                         static_cast<int>(threadIdx.x / kThreadsPerToken);

    PackedVecT in_vec;
#pragma unroll
    for (int i = 0; i < kCvtFp4EltsPerThread / 2; ++i) {
        reinterpret_cast<uint32_t&>(in_vec.elts[i]) = 0u;
    }

    if (token_id < num_tokens) {
        in_vec = reinterpret_cast<PackedVecT const*>(
            input + batch_id * stride_bz_in + head_id * stride_h_in +
            token_id * stride_seq_in +
            (threadIdx.x % kThreadsPerToken) * kCvtFp4EltsPerThread)[0];
    }

    __shared__ alignas(16) T shared_in[kBlockSize * kHeadDim];
    reinterpret_cast<PackedVecT*>(shared_in)[threadIdx.x] = in_vec;
    __syncthreads();

    const uint32_t row_d = threadIdx.x / kThreadsPerSeq;
    const uint32_t col_s = threadIdx.x % kThreadsPerSeq;
#pragma unroll
    for (int i = 0; i < kCvtFp4EltsPerThread / 2; ++i) {
        in_vec.elts[i].x = shared_in[row_d + (col_s * kCvtFp4EltsPerThread + 2 * i) * kHeadDim];
        in_vec.elts[i].y = shared_in[row_d + (col_s * kCvtFp4EltsPerThread + 2 * i + 1) * kHeadDim];
    }

    auto local_max = __habs2(in_vec.elts[0]);
#pragma unroll
    for (int i = 1; i < kCvtFp4EltsPerThread / 2; ++i) {
        local_max = __hmax2(local_max, __habs2(in_vec.elts[i]));
    }
    float2 max_f2 = packed_pair_to_float2(local_max);
    float vec_max = fmaxf(max_f2.x, max_f2.y);
    float sf_val = vec_max / 6.0f;
    uint8_t sf_fp8;
    reinterpret_cast<__nv_fp8_e4m3&>(sf_fp8) = __nv_fp8_e4m3(sf_val);
    sf_val = float(reinterpret_cast<__nv_fp8_e4m3&>(sf_fp8));
    float sf_inv = (sf_val == 0.0f) ? 0.0f : 1.0f / sf_val;

    float2 fp2_vals[kCvtFp4EltsPerThread / 2];
#pragma unroll
    for (int i = 0; i < kCvtFp4EltsPerThread / 2; ++i) {
        fp2_vals[i] = packed_pair_to_float2(in_vec.elts[i]);
        fp2_vals[i].x *= sf_inv;
        fp2_vals[i].y *= sf_inv;
    }

    uint32_t e2m1_vals[2];
    e2m1_vals[0] = fp32_vec8_to_e2m1(fp2_vals);
    e2m1_vals[1] = fp32_vec8_to_e2m1(fp2_vals + 4);

    reinterpret_cast<uint64_t*>(
        output + batch_id * stride_bz_out + head_id * stride_h_out +
        row_d * stride_d_out +
        (token_block_id * kBlockSize + col_s * kCvtFp4EltsPerThread) / 2)[0] =
        reinterpret_cast<uint64_t*>(e2m1_vals)[0];

    uint8_t* sf_base = output_sf + batch_id * stride_bz_sf + head_id * stride_h_sf +
                       (row_d / 64) * 64 * stride_d_sf;
    uint32_t row_local = row_d % 64;
    uint32_t col_local = token_block_id * (kBlockSize / kCvtFp4EltsPerThread) + col_s;
    uint32_t off_local = (col_local / 4) * 256 + (col_local % 4) +
                         (row_local / 16) * 4 + (row_local % 16) * 16;
    sf_base[off_local] = sf_fp8;
}

template <uint32_t kHeadDim, typename T>
__global__ void compute_qk_correction_kernel(
    const T* __restrict__ qm,
    const T* __restrict__ k,
    const T* __restrict__ km,
    float* __restrict__ qk_correction,
    int num_k_tokens,
    int padded_k_tokens,
    int rows_per_kv_head,
    int total_bh_kv) {
    using PackedVecT = PackedVec16<T>;

    constexpr int kEltsPerVec = kCvtFp4EltsPerThread;
    constexpr int kVecsPerRow = kHeadDim / kEltsPerVec;
    constexpr int kBlockThreads = 256;
    constexpr int kTileN = 128;
    constexpr int kTileR = 32;
    constexpr int kSmemStride = kHeadDim + 8;

    const int n_base = blockIdx.x * kTileN;

    __shared__ alignas(16) T smem_qm[kTileR][kSmemStride];
    __shared__ alignas(16) T smem_k[kTileN][kSmemStride];
    __shared__ alignas(16) PackedVecT smem_km[kVecsPerRow];

    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int gid = lane >> 2;
    const int tid = lane & 3;
    const int warp_r = warp_id / 4;
    const int warp_n = warp_id % 4;

    for (int bh_kv = blockIdx.z; bh_kv < total_bh_kv; bh_kv += gridDim.z) {
        if (threadIdx.x < kVecsPerRow) {
            smem_km[threadIdx.x] = reinterpret_cast<PackedVecT const*>(
                km + static_cast<int64_t>(bh_kv) * kHeadDim)[threadIdx.x];
        }
        __syncthreads();

        for (int vec_idx = threadIdx.x; vec_idx < kTileN * kVecsPerRow; vec_idx += kBlockThreads) {
            const int local_n = vec_idx / kVecsPerRow;
            const int col_vec = vec_idx % kVecsPerRow;
            const int global_n = n_base + local_n;
            PackedVecT kv;
#pragma unroll
            for (int i = 0; i < kEltsPerVec / 2; ++i) {
                reinterpret_cast<uint32_t&>(kv.elts[i]) = 0u;
            }
            if (global_n < num_k_tokens) {
                const int64_t k_row = static_cast<int64_t>(bh_kv) * num_k_tokens + global_n;
                kv = reinterpret_cast<PackedVecT const*>(
                    k + k_row * kHeadDim + col_vec * kEltsPerVec)[0];
                PackedVecT kmv = smem_km[col_vec];
#pragma unroll
                for (int i = 0; i < kEltsPerVec / 2; ++i) {
                    kv.elts[i] = __hsub2(kv.elts[i], kmv.elts[i]);
                }
            }
            reinterpret_cast<PackedVecT*>(&smem_k[local_n][col_vec * kEltsPerVec])[0] = kv;
        }
        __syncthreads();

        for (int r_base = 0; r_base < rows_per_kv_head; r_base += kTileR) {
            const int r_limit =
                (rows_per_kv_head - r_base < kTileR) ? (rows_per_kv_head - r_base) : kTileR;

            for (int vec_idx = threadIdx.x; vec_idx < kTileR * kVecsPerRow;
                 vec_idx += kBlockThreads) {
                const int r_local = vec_idx / kVecsPerRow;
                const int col_vec = vec_idx % kVecsPerRow;
                PackedVecT qv;
#pragma unroll
                for (int i = 0; i < kEltsPerVec / 2; ++i) {
                    reinterpret_cast<uint32_t&>(qv.elts[i]) = 0u;
                }
                if (r_local < r_limit) {
                    const int64_t qm_row =
                        static_cast<int64_t>(bh_kv) * rows_per_kv_head + r_base + r_local;
                    qv = reinterpret_cast<PackedVecT const*>(
                        qm + qm_row * kHeadDim + col_vec * kEltsPerVec)[0];
                }
                reinterpret_cast<PackedVecT*>(&smem_qm[r_local][col_vec * kEltsPerVec])[0] = qv;
            }
            __syncthreads();

            const int r0 = warp_r * 16;
            const int n0 = warp_n * 32;
            if (r0 < r_limit) {
                float acc[4][4];
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    acc[nt][0] = 0.0f;
                    acc[nt][1] = 0.0f;
                    acc[nt][2] = 0.0f;
                    acc[nt][3] = 0.0f;
                }

#pragma unroll
                for (int ks = 0; ks < static_cast<int>(kHeadDim) / 16; ++ks) {
                    const int ko = ks * 16;
                    const uint32_t a0 =
                        *reinterpret_cast<uint32_t const*>(&smem_qm[r0 + gid][ko + 2 * tid]);
                    const uint32_t a1 =
                        *reinterpret_cast<uint32_t const*>(&smem_qm[r0 + gid + 8][ko + 2 * tid]);
                    const uint32_t a2 =
                        *reinterpret_cast<uint32_t const*>(&smem_qm[r0 + gid][ko + 8 + 2 * tid]);
                    const uint32_t a3 =
                        *reinterpret_cast<uint32_t const*>(&smem_qm[r0 + gid + 8][ko + 8 + 2 * tid]);

#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int k_row_local = n0 + nt * 8 + gid;
                        const uint32_t b0 =
                            *reinterpret_cast<uint32_t const*>(&smem_k[k_row_local][ko + 2 * tid]);
                        const uint32_t b1 =
                            *reinterpret_cast<uint32_t const*>(&smem_k[k_row_local][ko + 8 + 2 * tid]);
                        mma_m16n8k16_f32_accum<T>(
                            acc[nt][0],
                            acc[nt][1],
                            acc[nt][2],
                            acc[nt][3],
                            a0,
                            a1,
                            a2,
                            a3,
                            b0,
                            b1);
                    }
                }

                const int row_lo = r0 + gid;
                const int row_hi = r0 + gid + 8;
                if (row_lo < r_limit) {
                    const int64_t out_row_lo =
                        static_cast<int64_t>(bh_kv) * rows_per_kv_head + r_base + row_lo;
                    float* out_ptr_lo = qk_correction + out_row_lo * padded_k_tokens + n_base + n0;
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        reinterpret_cast<float2*>(out_ptr_lo + nt * 8 + 2 * tid)[0] =
                            make_float2(acc[nt][0], acc[nt][1]);
                    }
                }
                if (row_hi < r_limit) {
                    const int64_t out_row_hi =
                        static_cast<int64_t>(bh_kv) * rows_per_kv_head + r_base + row_hi;
                    float* out_ptr_hi = qk_correction + out_row_hi * padded_k_tokens + n_base + n0;
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        reinterpret_cast<float2*>(out_ptr_hi + nt * 8 + 2 * tid)[0] =
                            make_float2(acc[nt][2], acc[nt][3]);
                    }
                }
            }
            __syncthreads();
        }
    }
}

#define DISPATCH_DTYPE_AND_HEAD_DIM(IS_BF16, HEAD_DIM, CTYPE, HD, ...) \
    do {                                                               \
        if (IS_BF16) {                                                 \
            using CTYPE = __nv_bfloat16;                               \
            if ((HEAD_DIM) == 128) {                                   \
                constexpr uint32_t HD = 128;                           \
                __VA_ARGS__;                                           \
            } else {                                                   \
                constexpr uint32_t HD = 64;                            \
                __VA_ARGS__;                                           \
            }                                                          \
        } else {                                                       \
            using CTYPE = half;                                        \
            if ((HEAD_DIM) == 128) {                                   \
                constexpr uint32_t HD = 128;                           \
                __VA_ARGS__;                                           \
            } else {                                                   \
                constexpr uint32_t HD = 64;                            \
                __VA_ARGS__;                                           \
            }                                                          \
        }                                                              \
    } while (0)

}  // namespace

void launch_nvfp4_center_q_quant_cuda(
    const void* input_ptr,
    void* qm_ptr,
    uint8_t* out_fp4_ptr,
    uint8_t* out_sf_ptr,
    int batch_size,
    int num_heads,
    int num_tokens,
    int head_dim,
    int is_bf16,
    int compute_block_mean,
    int64_t stride_bz_in,
    int64_t stride_h_in,
    int64_t stride_seq_in,
    int64_t stride_bz_qm,
    int64_t stride_h_qm,
    int64_t stride_grp_qm,
    int64_t stride_bz_out,
    int64_t stride_h_out,
    int64_t stride_seq_out,
    int64_t stride_bz_sf,
    int64_t stride_h_sf,
    int64_t stride_seq_sf,
    std::uintptr_t stream_handle) {
    constexpr uint32_t kBlockSize = 128;
    const int num_blocks = (num_tokens + static_cast<int>(kBlockSize) - 1) /
                           static_cast<int>(kBlockSize);
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);

    DISPATCH_DTYPE_AND_HEAD_DIM(is_bf16, head_dim, c_type, kHD, {
        dim3 block(kBlockSize * kHD / kCvtFp4EltsPerThread, 1, 1);
        dim3 grid(num_blocks, batch_size, num_heads);
        if (compute_block_mean) {
            scaled_fp4_center_q_quant_kernel<kHD, kBlockSize, true, c_type>
                <<<grid, block, 0, stream>>>(
                    reinterpret_cast<c_type const*>(input_ptr),
                    reinterpret_cast<c_type*>(qm_ptr),
                    out_fp4_ptr,
                    out_sf_ptr,
                    num_tokens,
                    stride_bz_in,
                    stride_h_in,
                    stride_seq_in,
                    stride_bz_qm,
                    stride_h_qm,
                    stride_grp_qm,
                    stride_bz_out,
                    stride_h_out,
                    stride_seq_out,
                    stride_bz_sf,
                    stride_h_sf,
                    stride_seq_sf);
        } else {
            scaled_fp4_center_q_quant_kernel<kHD, kBlockSize, false, c_type>
                <<<grid, block, 0, stream>>>(
                    reinterpret_cast<c_type const*>(input_ptr),
                    reinterpret_cast<c_type*>(qm_ptr),
                    out_fp4_ptr,
                    out_sf_ptr,
                    num_tokens,
                    stride_bz_in,
                    stride_h_in,
                    stride_seq_in,
                    stride_bz_qm,
                    stride_h_qm,
                    stride_grp_qm,
                    stride_bz_out,
                    stride_h_out,
                    stride_seq_out,
                    stride_bz_sf,
                    stride_h_sf,
                    stride_seq_sf);
        }
    });
}

void launch_nvfp4_center_k_quant_permute_cuda(
    const void* input_ptr,
    const void* km_ptr,
    uint8_t* out_fp4_ptr,
    uint8_t* out_sf_ptr,
    int batch_size,
    int num_heads,
    int num_tokens,
    int head_dim,
    int is_bf16,
    int64_t stride_bz_in,
    int64_t stride_h_in,
    int64_t stride_seq_in,
    int64_t stride_bz_km,
    int64_t stride_h_km,
    int64_t stride_bz_out,
    int64_t stride_h_out,
    int64_t stride_seq_out,
    int64_t stride_bz_sf,
    int64_t stride_h_sf,
    int64_t stride_seq_sf,
    std::uintptr_t stream_handle) {
    constexpr uint32_t kBlockSize = 128;
    const int num_blocks = (num_tokens + static_cast<int>(kBlockSize) - 1) /
                           static_cast<int>(kBlockSize);
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);

    DISPATCH_DTYPE_AND_HEAD_DIM(is_bf16, head_dim, c_type, kHD, {
        dim3 block(kBlockSize * kHD / kCvtFp4EltsPerThread, 1, 1);
        dim3 grid(num_blocks, batch_size, num_heads);
        scaled_fp4_center_k_quant_permute_kernel<kHD, kBlockSize, c_type>
            <<<grid, block, 0, stream>>>(
                reinterpret_cast<c_type const*>(input_ptr),
                reinterpret_cast<c_type const*>(km_ptr),
                out_fp4_ptr,
                out_sf_ptr,
                num_tokens,
                stride_bz_in,
                stride_h_in,
                stride_seq_in,
                stride_bz_km,
                stride_h_km,
                stride_bz_out,
                stride_h_out,
                stride_seq_out,
                stride_bz_sf,
                stride_h_sf,
                stride_seq_sf);
    });
}

void launch_nvfp4_quant_trans_v_cuda(
    const void* input_ptr,
    uint8_t* out_fp4_ptr,
    uint8_t* out_sf_ptr,
    int batch_size,
    int num_heads,
    int num_tokens,
    int head_dim,
    int is_bf16,
    int64_t stride_bz_in,
    int64_t stride_h_in,
    int64_t stride_seq_in,
    int64_t stride_bz_out,
    int64_t stride_h_out,
    int64_t stride_d_out,
    int64_t stride_bz_sf,
    int64_t stride_h_sf,
    int64_t stride_d_sf,
    std::uintptr_t stream_handle) {
    constexpr uint32_t kBlockSize = 128;
    const int num_blocks = (num_tokens + static_cast<int>(kBlockSize) - 1) /
                           static_cast<int>(kBlockSize);
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);

    DISPATCH_DTYPE_AND_HEAD_DIM(is_bf16, head_dim, c_type, kHD, {
        dim3 block(kBlockSize * kHD / kCvtFp4EltsPerThread, 1, 1);
        dim3 grid(num_blocks, batch_size, num_heads);
        scaled_fp4_quant_trans_v_kernel<kHD, kBlockSize, c_type><<<grid, block, 0, stream>>>(
            reinterpret_cast<c_type const*>(input_ptr),
            out_fp4_ptr,
            out_sf_ptr,
            num_tokens,
            stride_bz_in,
            stride_h_in,
            stride_seq_in,
            stride_bz_out,
            stride_h_out,
            stride_d_out,
            stride_bz_sf,
            stride_h_sf,
            stride_d_sf);
    });
}

void launch_nvfp4_qk_correction_cuda(
    const void* qm_ptr,
    const void* k_ptr,
    const void* km_ptr,
    float* qk_corr_ptr,
    int num_k_tokens,
    int padded_k_tokens,
    int head_dim,
    int rows_per_kv_head,
    int total_bh_kv,
    int is_bf16,
    std::uintptr_t stream_handle) {
    constexpr int kBlockSize = 128;
    auto stream = reinterpret_cast<cudaStream_t>(stream_handle);

    DISPATCH_DTYPE_AND_HEAD_DIM(is_bf16, head_dim, c_type, kHD, {
        dim3 block(256, 1, 1);
        dim3 grid(padded_k_tokens / kBlockSize, 1, std::min(total_bh_kv, 65535));
        compute_qk_correction_kernel<kHD, c_type><<<grid, block, 0, stream>>>(
            reinterpret_cast<c_type const*>(qm_ptr),
            reinterpret_cast<c_type const*>(k_ptr),
            reinterpret_cast<c_type const*>(km_ptr),
            qk_corr_ptr,
            num_k_tokens,
            padded_k_tokens,
            rows_per_kv_head,
            total_bh_kv);
    });
}
