// Copyright (c) 2026 xengine Contributors
// SPDX-License-Identifier: MIT

#include <torch/extension.h>
#include <cstdint>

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
    std::uintptr_t stream_handle);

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
    std::uintptr_t stream_handle);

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
    std::uintptr_t stream_handle);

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
    std::uintptr_t stream_handle);

namespace {

inline int check_fp16_or_bf16(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    if (t.scalar_type() == torch::kBFloat16) {
        return 1;
    }
    if (t.scalar_type() == torch::kFloat16) {
        return 0;
    }
    TORCH_CHECK(false, name, " must have dtype float16 or bfloat16");
    return 0;
}

}  // namespace

void launch_nvfp4_center_q_quant(
    torch::Tensor input,
    torch::Tensor qm,
    torch::Tensor output,
    torch::Tensor output_sf,
    bool compute_block_mean,
    int64_t stream_handle) {
    constexpr int64_t kBlockSize = 128;
    const int is_bf16 = check_fp16_or_bf16(input, "input");
    TORCH_CHECK(qm.is_cuda() && output.is_cuda() && output_sf.is_cuda(),
                "qm, output, and output_sf must be CUDA tensors");
    TORCH_CHECK(qm.scalar_type() == input.scalar_type(), "qm dtype must match input");
    TORCH_CHECK(output.scalar_type() == torch::kUInt8, "output must be uint8");
    TORCH_CHECK(output_sf.scalar_type() == torch::kFloat8_e4m3fn, "output_sf must be float8_e4m3fn");
    TORCH_CHECK(input.dim() == 4 && qm.dim() == 4 && output.dim() == 4 && output_sf.dim() == 4,
                "all tensors must be 4D [B, H, S, D]");
    TORCH_CHECK(input.stride(3) == 1 && qm.stride(3) == 1 &&
                output.stride(3) == 1 && output_sf.stride(3) == 1,
                "last dimension must be contiguous");

    const int64_t B = input.size(0);
    const int64_t H = input.size(1);
    const int64_t S = input.size(2);
    const int64_t D = input.size(3);
    TORCH_CHECK(D == 64 || D == 128, "head_dim must be 64 or 128");
    const int64_t num_blocks = (S + kBlockSize - 1) / kBlockSize;
    const int64_t S_pad = num_blocks * kBlockSize;
    const int64_t expected_groups = compute_block_mean ? num_blocks : 1;

    TORCH_CHECK(qm.sizes() == torch::IntArrayRef({B, H, expected_groups, D}), "qm shape mismatch");
    TORCH_CHECK(output.sizes() == torch::IntArrayRef({B, H, S_pad, D / 2}), "output shape mismatch");
    TORCH_CHECK(output_sf.sizes() == torch::IntArrayRef({B, H, S_pad, D / 16}),
                "output_sf shape mismatch");

    launch_nvfp4_center_q_quant_cuda(
        input.data_ptr(),
        qm.data_ptr(),
        output.data_ptr<uint8_t>(),
        reinterpret_cast<uint8_t*>(output_sf.data_ptr()),
        static_cast<int>(B),
        static_cast<int>(H),
        static_cast<int>(S),
        static_cast<int>(D),
        is_bf16,
        compute_block_mean ? 1 : 0,
        input.stride(0),
        input.stride(1),
        input.stride(2),
        qm.stride(0),
        qm.stride(1),
        qm.stride(2),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        output_sf.stride(0),
        output_sf.stride(1),
        output_sf.stride(2),
        static_cast<std::uintptr_t>(stream_handle));
}

void launch_nvfp4_center_k_quant_permute(
    torch::Tensor input,
    torch::Tensor km,
    torch::Tensor output,
    torch::Tensor output_sf,
    int64_t stream_handle) {
    constexpr int64_t kBlockSize = 128;
    const int is_bf16 = check_fp16_or_bf16(input, "input");
    TORCH_CHECK(km.is_cuda() && output.is_cuda() && output_sf.is_cuda(),
                "km, output, and output_sf must be CUDA tensors");
    TORCH_CHECK(km.scalar_type() == input.scalar_type(), "km dtype must match input");
    TORCH_CHECK(output.scalar_type() == torch::kUInt8, "output must be uint8");
    TORCH_CHECK(output_sf.scalar_type() == torch::kFloat8_e4m3fn, "output_sf must be float8_e4m3fn");
    TORCH_CHECK(input.dim() == 4 && km.dim() == 4 && output.dim() == 4 && output_sf.dim() == 4,
                "all tensors must be 4D");
    TORCH_CHECK(input.stride(3) == 1 && km.stride(3) == 1 &&
                output.stride(3) == 1 && output_sf.stride(3) == 1,
                "last dimension must be contiguous");

    const int64_t B = input.size(0);
    const int64_t H = input.size(1);
    const int64_t S = input.size(2);
    const int64_t D = input.size(3);
    TORCH_CHECK(D == 64 || D == 128, "head_dim must be 64 or 128");
    const int64_t S_pad = ((S + kBlockSize - 1) / kBlockSize) * kBlockSize;

    TORCH_CHECK(km.sizes() == torch::IntArrayRef({B, H, 1, D}), "km shape mismatch");
    TORCH_CHECK(output.sizes() == torch::IntArrayRef({B, H, S_pad, D / 2}), "output shape mismatch");
    TORCH_CHECK(output_sf.sizes() == torch::IntArrayRef({B, H, S_pad, D / 16}),
                "output_sf shape mismatch");

    launch_nvfp4_center_k_quant_permute_cuda(
        input.data_ptr(),
        km.data_ptr(),
        output.data_ptr<uint8_t>(),
        reinterpret_cast<uint8_t*>(output_sf.data_ptr()),
        static_cast<int>(B),
        static_cast<int>(H),
        static_cast<int>(S),
        static_cast<int>(D),
        is_bf16,
        input.stride(0),
        input.stride(1),
        input.stride(2),
        km.stride(0),
        km.stride(1),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        output_sf.stride(0),
        output_sf.stride(1),
        output_sf.stride(2),
        static_cast<std::uintptr_t>(stream_handle));
}

void launch_nvfp4_quant_trans_v(
    torch::Tensor input,
    torch::Tensor output,
    torch::Tensor output_sf,
    int64_t stream_handle) {
    constexpr int64_t kBlockSize = 128;
    const int is_bf16 = check_fp16_or_bf16(input, "input");
    TORCH_CHECK(output.is_cuda() && output_sf.is_cuda(),
                "output and output_sf must be CUDA tensors");
    TORCH_CHECK(output.scalar_type() == torch::kUInt8, "output must be uint8");
    TORCH_CHECK(output_sf.scalar_type() == torch::kFloat8_e4m3fn, "output_sf must be float8_e4m3fn");
    TORCH_CHECK(input.dim() == 4 && output.dim() == 4 && output_sf.dim() == 4,
                "all tensors must be 4D");
    TORCH_CHECK(input.stride(3) == 1 && output.stride(3) == 1 && output_sf.stride(3) == 1,
                "last dimension must be contiguous");

    const int64_t B = input.size(0);
    const int64_t H = input.size(1);
    const int64_t S = input.size(2);
    const int64_t D = input.size(3);
    TORCH_CHECK(D == 64 || D == 128, "head_dim must be 64 or 128");
    const int64_t S_pad = ((S + kBlockSize - 1) / kBlockSize) * kBlockSize;

    TORCH_CHECK(output.sizes() == torch::IntArrayRef({B, H, D, S_pad / 2}), "output shape mismatch");
    TORCH_CHECK(output_sf.sizes() == torch::IntArrayRef({B, H, D, S_pad / 16}),
                "output_sf shape mismatch");

    launch_nvfp4_quant_trans_v_cuda(
        input.data_ptr(),
        output.data_ptr<uint8_t>(),
        reinterpret_cast<uint8_t*>(output_sf.data_ptr()),
        static_cast<int>(B),
        static_cast<int>(H),
        static_cast<int>(S),
        static_cast<int>(D),
        is_bf16,
        input.stride(0),
        input.stride(1),
        input.stride(2),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        output_sf.stride(0),
        output_sf.stride(1),
        output_sf.stride(2),
        static_cast<std::uintptr_t>(stream_handle));
}

void launch_nvfp4_qk_correction(
    torch::Tensor qm,
    torch::Tensor k,
    torch::Tensor km,
    torch::Tensor qk_correction,
    int64_t stream_handle) {
    constexpr int64_t kBlockSize = 128;
    const int is_bf16 = check_fp16_or_bf16(k, "k");
    TORCH_CHECK(qm.is_cuda() && km.is_cuda() && qk_correction.is_cuda(),
                "qm, km, and qk_correction must be CUDA tensors");
    TORCH_CHECK(qm.is_contiguous() && k.is_contiguous() &&
                km.is_contiguous() && qk_correction.is_contiguous(),
                "qm, k, km, and qk_correction must be contiguous");
    TORCH_CHECK(qm.scalar_type() == k.scalar_type() && km.scalar_type() == k.scalar_type(),
                "qm, k, and km must have matching dtype");
    TORCH_CHECK(qk_correction.scalar_type() == torch::kFloat32, "qk_correction must be float32");
    TORCH_CHECK(qm.dim() == 4 && k.dim() == 4 && km.dim() == 4 && qk_correction.dim() == 4,
                "all tensors must be 4D");

    const int64_t B = qm.size(0);
    const int64_t H_qo = qm.size(1);
    const int64_t G = qm.size(2);
    const int64_t D = qm.size(3);
    const int64_t H_kv = k.size(1);
    const int64_t S_k = k.size(2);
    const int64_t S_k_pad = ((S_k + kBlockSize - 1) / kBlockSize) * kBlockSize;

    TORCH_CHECK(D == 64 || D == 128, "head_dim must be 64 or 128");
    TORCH_CHECK(k.size(0) == B && k.size(3) == D, "k batch/head_dim mismatch");
    TORCH_CHECK(H_kv > 0 && H_qo % H_kv == 0, "num_qo_heads must be divisible by num_kv_heads");
    TORCH_CHECK(km.sizes() == torch::IntArrayRef({B, H_kv, 1, D}), "km shape mismatch");
    TORCH_CHECK(qk_correction.sizes() == torch::IntArrayRef({B, H_qo, G, S_k_pad}),
                "qk_correction shape mismatch");

    const int rows_per_kv_head = static_cast<int>((H_qo / H_kv) * G);
    const int total_bh_kv = static_cast<int>(B * H_kv);

    launch_nvfp4_qk_correction_cuda(
        qm.data_ptr(),
        k.data_ptr(),
        km.data_ptr(),
        qk_correction.data_ptr<float>(),
        static_cast<int>(S_k),
        static_cast<int>(S_k_pad),
        static_cast<int>(D),
        rows_per_kv_head,
        total_bh_kv,
        is_bf16,
        static_cast<std::uintptr_t>(stream_handle));
}
