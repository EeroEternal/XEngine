namespace {

__global__ void rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int dim,
    float eps) {
    __shared__ float s_warp[8];
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const __nv_bfloat16* row_x = x + row * dim;
    __nv_bfloat16* row_out = out + row * dim;

    float sq_sum = 0.0f;
    for (int j = tid; j < dim; j += blockDim.x) {
        const float v = __bfloat162float(row_x[j]);
        sq_sum += v * v;
    }
    sq_sum = warp_sum(sq_sum);
    if (lane == 0) s_warp[warp] = sq_sum;
    __syncthreads();
    if (warp == 0) {
        float block_sq = (lane < (blockDim.x >> 5)) ? s_warp[lane] : 0.0f;
        block_sq = warp_sum(block_sq);
        if (lane == 0) s_warp[0] = rsqrtf(block_sq / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv_rms = s_warp[0];
    for (int j = tid; j < dim; j += blockDim.x) {
        const float v = __bfloat162float(row_x[j]) * inv_rms * __bfloat162float(weight[j]);
        row_out[j] = __float2bfloat16(v);
    }
}

__device__ __forceinline__ void run_sinkhorn_row(
    const float raw_mixes[24],
    const float* hc_scale,
    const float* hc_base,
    float* pre_out,
    float* post_out,
    float* comb_out,
    float hc_eps,
    int sinkhorn_iters) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        pre_out[j] = (1.0f / (1.0f + expf(-(raw_mixes[j] * hc_scale[0] + hc_base[j])))) + hc_eps;
        post_out[j] = 2.0f / (1.0f + expf(-(raw_mixes[j + 4] * hc_scale[1] + hc_base[j + 4])));
    }
    float comb[4][4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float rmax = -1.0e38f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int idx = 8 + j * 4 + k;
            comb[j][k] = raw_mixes[idx] * hc_scale[2] + hc_base[idx];
            rmax = fmaxf(rmax, comb[j][k]);
        }
        float rsum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            comb[j][k] = expf(comb[j][k] - rmax);
            rsum += comb[j][k];
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            comb[j][k] = comb[j][k] / rsum + hc_eps;
        }
    }
    // Initial column normalization
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float csum = comb[0][k] + comb[1][k] + comb[2][k] + comb[3][k];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            comb[j][k] /= (csum + hc_eps);
        }
    }
    for (int iter = 0; iter < sinkhorn_iters - 1; ++iter) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float rsum = comb[j][0] + comb[j][1] + comb[j][2] + comb[j][3];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                comb[j][k] /= (rsum + hc_eps);
            }
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float csum = comb[0][k] + comb[1][k] + comb[2][k] + comb[3][k];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                comb[j][k] /= (csum + hc_eps);
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            comb_out[j * 4 + k] = comb[j][k];
        }
    }
}

// Fused decode/verify mHC mixes + Sinkhorn (`x: [rows, 20480] BF16`, `hc_fn: [24, 20480] FP32`).
__global__ void mhc_fused_mixes_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ hc_fn,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    float norm_eps,
    float hc_eps,
    int sinkhorn_iters) {
    constexpr int kHcDim = 20480;
    constexpr int kMixHc = 24;
    __shared__ float s_warp_sq[8];
    __shared__ float s_warp_dot[8][kMixHc];

    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const __nv_bfloat16* row_x = x + row * kHcDim;

    float sq = 0.0f;
    float dots[kMixHc];
    #pragma unroll
    for (int m = 0; m < kMixHc; ++m) dots[m] = 0.0f;

    for (int j = tid; j < kHcDim; j += 256) {
        const float xv = __bfloat162float(row_x[j]);
        sq += xv * xv;
        #pragma unroll
        for (int m = 0; m < kMixHc; ++m) {
            dots[m] += xv * hc_fn[m * kHcDim + j];
        }
    }
    sq = warp_sum(sq);
    if (lane == 0) s_warp_sq[warp] = sq;
    #pragma unroll
    for (int m = 0; m < kMixHc; ++m) {
        const float ms = warp_sum(dots[m]);
        if (lane == 0) s_warp_dot[warp][m] = ms;
    }
    __syncthreads();

    if (tid == 0) {
        float total_sq = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total_sq += s_warp_sq[w];
        const float inv_rms = rsqrtf(total_sq * (1.0f / 20480.0f) + norm_eps);
        float mixes[kMixHc];
        #pragma unroll
        for (int m = 0; m < kMixHc; ++m) {
            float s = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) s += s_warp_dot[w][m];
            mixes[m] = s * inv_rms;
        }
        run_sinkhorn_row(
            mixes,
            hc_scale,
            hc_base,
            pre_out + row * 4,
            post_out + row * 4,
            comb_out + row * 16,
            hc_eps,
            sinkhorn_iters);
    }
}

// Multi-CU Split-K Stage-1 for mHC (`grid = (rows, split_k)`, `block = 256`).
// Each block reduces `20480 / split_k` columns into `[sq, dots[0..23]]` (`25` FP32 floats).
__global__ void mhc_splitk_stage1_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ hc_fn,
    float* __restrict__ partial_out,
    int split_k) {
    constexpr int kHcDim = 20480;
    constexpr int kMixHc = 24;
    __shared__ float s_warp[8][kMixHc + 1];

    const int64_t row = blockIdx.x;
    const int sk = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int cols_per_split = kHcDim / split_k;
    const int j_start = sk * cols_per_split;
    const int j_end = j_start + cols_per_split;
    const __nv_bfloat16* row_x = x + row * kHcDim;

    float sq = 0.0f;
    float dots[kMixHc];
    #pragma unroll
    for (int m = 0; m < kMixHc; ++m) dots[m] = 0.0f;

    for (int j = j_start + tid; j < j_end; j += 256) {
        const float xv = __bfloat162float(row_x[j]);
        sq += xv * xv;
        #pragma unroll
        for (int m = 0; m < kMixHc; ++m) {
            dots[m] += xv * hc_fn[m * kHcDim + j];
        }
    }

    sq = warp_sum(sq);
    if (lane == 0) s_warp[warp][0] = sq;
    #pragma unroll
    for (int m = 0; m < kMixHc; ++m) {
        const float ms = warp_sum(dots[m]);
        if (lane == 0) s_warp[warp][1 + m] = ms;
    }
    __syncthreads();

    if (tid < (kMixHc + 1)) {
        float sum_v = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            sum_v += s_warp[w][tid];
        }
        partial_out[(row * split_k + sk) * (kMixHc + 1) + tid] = sum_v;
    }
}

__global__ void mhc_splitk_reduce_sinkhorn_kernel(
    const float* __restrict__ partial_out,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    int split_k,
    float norm_eps,
    float hc_eps,
    int sinkhorn_iters) {
    constexpr int kMixHc = 24;
    __shared__ float s_tot[kMixHc + 1];
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;

    if (tid < (kMixHc + 1)) {
        float acc = 0.0f;
        for (int sk = 0; sk < split_k; ++sk) {
            acc += partial_out[(row * split_k + sk) * (kMixHc + 1) + tid];
        }
        s_tot[tid] = acc;
    }
    __syncthreads();

    if (tid == 0) {
        const float inv_rms = rsqrtf(s_tot[0] * (1.0f / 20480.0f) + norm_eps);
        float mixes[kMixHc];
        #pragma unroll
        for (int m = 0; m < kMixHc; ++m) {
            mixes[m] = s_tot[1 + m] * inv_rms;
        }
        run_sinkhorn_row(
            mixes,
            hc_scale,
            hc_base,
            pre_out + row * 4,
            post_out + row * 4,
            comb_out + row * 16,
            hc_eps,
            sinkhorn_iters);
    }
}

__global__ void mhc_sinkhorn_from_proj_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ raw_proj,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ pre_out,
    float* __restrict__ post_out,
    float* __restrict__ comb_out,
    float norm_eps,
    float hc_eps,
    int sinkhorn_iters) {
    constexpr int kHcDim = 20480;
    __shared__ float s_warp_sq[8];
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const __nv_bfloat16* row_x = x + row * kHcDim;

    float sq = 0.0f;
    for (int j = tid; j < kHcDim; j += 256) {
        const float xv = __bfloat162float(row_x[j]);
        sq += xv * xv;
    }
    sq = warp_sum(sq);
    if (lane == 0) s_warp_sq[warp] = sq;
    __syncthreads();

    if (tid == 0) {
        float total_sq = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) total_sq += s_warp_sq[w];
        const float inv_rms = rsqrtf(total_sq * (1.0f / 20480.0f) + norm_eps);
        float mixes[24];
        #pragma unroll
        for (int m = 0; m < 24; ++m) {
            mixes[m] = raw_proj[row * 24 + m] * inv_rms;
        }
        run_sinkhorn_row(
            mixes,
            hc_scale,
            hc_base,
            pre_out + row * 4,
            post_out + row * 4,
            comb_out + row * 16,
            hc_eps,
            sinkhorn_iters);
    }
}

// Fuses `hc_pre` (`[rows, 4, dim]` -> BF16 `[rows, dim]`) + optional `aux_out = mean(dim=1)` + `RMSNorm`.
__global__ void mhc_pre_rmsnorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ pre_mix,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ normed_out,
    __nv_bfloat16* __restrict__ aux_out,
    int dim,
    int write_aux,
    float norm_eps) {
    __shared__ float s_warp[8];
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const float p0 = pre_mix[row * 4 + 0];
    const float p1 = pre_mix[row * 4 + 1];
    const float p2 = pre_mix[row * 4 + 2];
    const float p3 = pre_mix[row * 4 + 3];
    const __nv_bfloat16* rx0 = x + (row * 4 + 0) * dim;
    const __nv_bfloat16* rx1 = x + (row * 4 + 1) * dim;
    const __nv_bfloat16* rx2 = x + (row * 4 + 2) * dim;
    const __nv_bfloat16* rx3 = x + (row * 4 + 3) * dim;

    float sq_sum = 0.0f;
    for (int j = tid; j < dim; j += blockDim.x) {
        const float x0 = __bfloat162float(rx0[j]);
        const float x1 = __bfloat162float(rx1[j]);
        const float x2 = __bfloat162float(rx2[j]);
        const float x3 = __bfloat162float(rx3[j]);
        if (write_aux && aux_out != nullptr) {
            aux_out[row * dim + j] = __float2bfloat16(0.25f * (x0 + x1 + x2 + x3));
        }
        // Match `hc_pre` casting to BF16 before `RMSNorm`
        const float c_bf16 = __bfloat162float(
            __float2bfloat16(p0 * x0 + p1 * x1 + p2 * x2 + p3 * x3));
        sq_sum += c_bf16 * c_bf16;
    }
    sq_sum = warp_sum(sq_sum);
    if (lane == 0) s_warp[warp] = sq_sum;
    __syncthreads();
    if (warp == 0) {
        float bsq = (lane < (blockDim.x >> 5)) ? s_warp[lane] : 0.0f;
        bsq = warp_sum(bsq);
        if (lane == 0) s_warp[0] = rsqrtf(bsq / static_cast<float>(dim) + norm_eps);
    }
    __syncthreads();
    const float inv_rms = s_warp[0];

    __nv_bfloat16* out_row = normed_out + row * dim;
    for (int j = tid; j < dim; j += blockDim.x) {
        const float x0 = __bfloat162float(rx0[j]);
        const float x1 = __bfloat162float(rx1[j]);
        const float x2 = __bfloat162float(rx2[j]);
        const float x3 = __bfloat162float(rx3[j]);
        const float c_bf16 = __bfloat162float(
            __float2bfloat16(p0 * x0 + p1 * x1 + p2 * x2 + p3 * x3));
        out_row[j] = __float2bfloat16(c_bf16 * inv_rms * __bfloat162float(norm_weight[j]));
    }
}

// Fuses `hc_post`: `out[m, c, d] = post[m, c] * sub[m, d] + sum_{i=0..3} comb[m, i, c] * res[m, i, d]`.
__global__ void mhc_post_bf16_kernel(
    const __nv_bfloat16* __restrict__ sub_out,
    const __nv_bfloat16* __restrict__ residual,
    const float* __restrict__ post_mix,
    const float* __restrict__ comb_mix,
    __nv_bfloat16* __restrict__ out,
    int dim) {
    const int64_t row = blockIdx.x;
    const float ps0 = post_mix[row * 4 + 0];
    const float ps1 = post_mix[row * 4 + 1];
    const float ps2 = post_mix[row * 4 + 2];
    const float ps3 = post_mix[row * 4 + 3];
    const float* cb = comb_mix + row * 16;

    const __nv_bfloat16* r0 = residual + (row * 4 + 0) * dim;
    const __nv_bfloat16* r1 = residual + (row * 4 + 1) * dim;
    const __nv_bfloat16* r2 = residual + (row * 4 + 2) * dim;
    const __nv_bfloat16* r3 = residual + (row * 4 + 3) * dim;
    __nv_bfloat16* o0 = out + (row * 4 + 0) * dim;
    __nv_bfloat16* o1 = out + (row * 4 + 1) * dim;
    __nv_bfloat16* o2 = out + (row * 4 + 2) * dim;
    __nv_bfloat16* o3 = out + (row * 4 + 3) * dim;
    const __nv_bfloat16* sub = sub_out + row * dim;

    for (int j = blockIdx.y * blockDim.x + threadIdx.x; j < dim; j += gridDim.y * blockDim.x) {
        const float sv = __bfloat162float(sub[j]);
        const float rv0 = __bfloat162float(r0[j]);
        const float rv1 = __bfloat162float(r1[j]);
        const float rv2 = __bfloat162float(r2[j]);
        const float rv3 = __bfloat162float(r3[j]);
        o0[j] = __float2bfloat16(ps0 * sv + cb[0] * rv0 + cb[4] * rv1 + cb[8] * rv2 + cb[12] * rv3);
        o1[j] = __float2bfloat16(ps1 * sv + cb[1] * rv0 + cb[5] * rv1 + cb[9] * rv2 + cb[13] * rv3);
        o2[j] = __float2bfloat16(ps2 * sv + cb[2] * rv0 + cb[6] * rv1 + cb[10] * rv2 + cb[14] * rv3);
        o3[j] = __float2bfloat16(ps3 * sv + cb[3] * rv0 + cb[7] * rv1 + cb[11] * rv2 + cb[15] * rv3);
    }
}

__global__ void act_quant_ue8m0_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int64_t num_groups) {
    const int64_t g = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (g >= num_groups) return;
    const int lane = threadIdx.x & 31;
    const float v = __bfloat162float(src[g * 32 + lane]);
    const float amax = fmaxf(warp_max(fabsf(v)), 1.0e-4f);
    const float s = fast_round_pow2_scale(amax, 1.0f / 448.0f);
    const float q = round_via_e4m3fn(fminf(fmaxf(v / s, -448.0f), 448.0f));
    dst[g * 32 + lane] = __float2bfloat16(q * s);
}

__global__ void shared_swiglu_quant_bf16_kernel(
    const __nv_bfloat16* __restrict__ sh_gu,
    __nv_bfloat16* __restrict__ sh_act_out,
    int64_t total_groups,
    int groups_per_row,
    int inter_dim,
    float swiglu_limit,
    int do_ue8m0) {
    const int64_t g_idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (g_idx >= total_groups) return;
    const int lane = threadIdx.x & 31;
    const int64_t row = g_idx / groups_per_row;
    const int col = static_cast<int>((g_idx - row * groups_per_row) * 32 + lane);
    const __nv_bfloat16* row_gu = sh_gu + row * (2 * inter_dim);

    float g = __bfloat162float(row_gu[col]);
    float u = __bfloat162float(row_gu[inter_dim + col]);
    if (swiglu_limit > 0.0f) {
        g = fminf(g, swiglu_limit);
        u = fminf(fmaxf(u, -swiglu_limit), swiglu_limit);
    }
    const __nv_bfloat16 bf = __float2bfloat16((g / (1.0f + expf(-g))) * u);
    if (!do_ue8m0) {
        sh_act_out[row * inter_dim + col] = bf;
        return;
    }
    const float v = __bfloat162float(bf);
    const float amax = fmaxf(warp_max(fabsf(v)), 1.0e-4f);
    const float s = fast_round_pow2_scale(amax, 1.0f / 448.0f);
    const float q = round_via_e4m3fn(fminf(fmaxf(v / s, -448.0f), 448.0f));
    sh_act_out[row * inter_dim + col] = __float2bfloat16(q * s);
}

__global__ void inplace_fp4_quant_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    int64_t num_groups,
    int block_size,
    int is_e4m3_scale) {
    const int lane = threadIdx.x & 31;
    if (block_size == 32) {
        const int64_t g = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
        if (g >= num_groups) return;
        __nv_bfloat16* grp = x + g * 32;
        const float v = __bfloat162float(grp[lane]);
        float amax = warp_max(fabsf(v));
        float s;
        if (is_e4m3_scale) {
            amax = fmaxf(amax, 6.0f * 0.001953125f);
            s = round_via_e4m3fn(amax * (1.0f / 6.0f));
        } else {
            amax = fmaxf(amax, 6.0f * 1.1754943508222875e-38f);
            s = fast_round_pow2_scale(amax, 1.0f / 6.0f);
        }
        const float q = round_via_e2m1fn(fminf(fmaxf(v / s, -6.0f), 6.0f));
        grp[lane] = __float2bfloat16(q * s);
    } else {
        // block_size == 16: two groups per 32-lane warp
        const int half = lane >> 4;
        const int sub = lane & 15;
        const int64_t g = ((static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5) * 2 + half;
        if (g >= num_groups) return;
        __nv_bfloat16* grp = x + g * 16;
        const float v = __bfloat162float(grp[sub]);
        float amax = fabsf(v);
        #pragma unroll
        for (int mask = 8; mask > 0; mask >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, mask));
        }
        float s;
        if (is_e4m3_scale) {
            amax = fmaxf(amax, 6.0f * 0.001953125f);
            s = round_via_e4m3fn(amax * (1.0f / 6.0f));
        } else {
            amax = fmaxf(amax, 6.0f * 1.1754943508222875e-38f);
            s = fast_round_pow2_scale(amax, 1.0f / 6.0f);
        }
        const float q = round_via_e2m1fn(fminf(fmaxf(v / s, -6.0f), 6.0f));
        grp[sub] = __float2bfloat16(q * s);
    }
}

// `cos_sin` has shape `[max_pos, rope_dim]` storing `[cos_0, sin_0, cos_1, sin_1, ...]`.
__global__ void rope_inplace_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const float* __restrict__ cos_sin,
    const int32_t* __restrict__ positions,
    int num_heads,
    int head_dim,
    int rope_dim,
    int inverse) {
    const int64_t row = blockIdx.x;
    const int pos = positions[row];
    if (pos < 0) return;
    const float* cs = cos_sin + static_cast<int64_t>(pos) * rope_dim;
    const int half_rd = rope_dim >> 1;
    const int total_pairs = num_heads * half_rd;
    const int nope_dim = head_dim - rope_dim;

    for (int idx = threadIdx.x; idx < total_pairs; idx += blockDim.x) {
        const int h = idx / half_rd;
        const int p = idx - h * half_rd;
        __nv_bfloat16* pair_ptr = x + (row * num_heads + h) * head_dim + nope_dim + 2 * p;
        const float re = __bfloat162float(pair_ptr[0]);
        const float im = __bfloat162float(pair_ptr[1]);
        const float c = cs[2 * p + 0];
        const float s = inverse ? -cs[2 * p + 1] : cs[2 * p + 1];
        pair_ptr[0] = __float2bfloat16(re * c - im * s);
        pair_ptr[1] = __float2bfloat16(re * s + im * c);
    }
}

// ---------------------------------------------------------------------------
// 4. DeepSeek-V4.1 Router (`sqrtsoftplus` + unbiased gather) & MXFP4 MoE Kernels
// ---------------------------------------------------------------------------

}  // namespace
