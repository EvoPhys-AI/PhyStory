// Hoisted P4-D forward with vectorized C/gate, additive, and output transactions.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <mma.h>

using Tensor = torch::Tensor;
using Low = __nv_bfloat16;
constexpr int D = 128, PITCH = 136, THREADS = 256;
constexpr int SHARED = 3 * D * PITCH * sizeof(Low);
constexpr float A1 = 0.49996419543247855f;
constexpr float A2 = 0.16606849104245758f;
constexpr float A3 = 0.039566397011471049f;
constexpr float A4 = 0.0055802728230956505f;

#include "exact_flow_mma_pair.cuh"

__global__ __launch_bounds__(THREADS) void exact_flow_mma_io_forward_kernel(
    const Low* correction, const Low* additive, const float* decay,
    Low* effective_correction, Low* effective_additive) {
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    int row = warp * 16;
    int64_t matrix_offset = int64_t(blockIdx.x) * D * D;
    correction += matrix_offset;
    additive += matrix_offset;
    decay += int64_t(blockIdx.x) * D;
    effective_correction += matrix_offset;
    effective_additive += matrix_offset;
    extern __shared__ __align__(32) unsigned char shared[];
    Low* n_or_p = reinterpret_cast<Low*>(shared);
    Low* t_or_a = n_or_p + D * PITCH;
    Low* r_or_n = t_or_a + D * PITCH;
    float scratch[8], second[8], generator[64];

    // Constant tile/j indices keep the FP32 generator in registers, not local memory.
    #pragma unroll
    for (int tile = 0; tile < 8; ++tile) {
        #pragma unroll
        for (int j = 0; j < 8; j += 2) {
            int r = element_row(row, j), c = element_col(tile * 16, j);
            float2 values = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(correction + r * D + c));
            float2 gates = *reinterpret_cast<const float2*>(decay + c);
            float n0 = values.x * gates.x + (r == c ? gates.x - 1.f : 0.f);
            float n1 = values.y * gates.y + (r == c + 1 ? gates.y - 1.f : 0.f);
            generator[tile * 8 + j] = n0;
            generator[tile * 8 + j + 1] = n1;
            *reinterpret_cast<__nv_bfloat162*>(n_or_p + r * PITCH + c) = __floats2bfloat162_rn(n0, n1);
        }
    }
    __syncthreads();

    // T = N @ N; form R before discarding the FP32 product accumulator.
    #pragma unroll
    for (int col = 0; col < D; col += 32) {
        product_tile_wide(n_or_p, n_or_p, scratch, second, row, col);
        #pragma unroll
        for (int part = 0; part < 2; ++part) {
            float* acc = part == 0 ? scratch : second;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int r = element_row(row, j), c = element_col(col + part * 16, j), index = r * PITCH + c;
                float t = acc[j];
                float n = generator[(col / 16 + part) * 8 + j];
                t_or_a[index] = __float2bfloat16_rn(t);
                r_or_n[index] = __float2bfloat16_rn(A3 * n + A4 * t);
            }
        }
        __syncwarp();
    }
    __syncthreads();

    // P = Phi - I = a1*N + a2*T + T@R. N storage is no longer an operand.
    #pragma unroll
    for (int col = 0; col < D; col += 32) {
        product_tile_wide(t_or_a, r_or_n, scratch, second, row, col);
        #pragma unroll
        for (int part = 0; part < 2; ++part) {
            float* acc = part == 0 ? scratch : second;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int r = element_row(row, j), c = element_col(col + part * 16, j), index = r * PITCH + c;
                float n = generator[(col / 16 + part) * 8 + j];
                float t = __bfloat162float(t_or_a[index]);
                n_or_p[index] = __float2bfloat16_rn(A1 * n + A2 * t + acc[j]);
            }
        }
        __syncwarp();
    }
    __syncthreads();

    // Reuse T for A and R for N once T@R is complete for the whole CTA.
    for (int i = tid * 8; i < D * D; i += THREADS * 8) {
        int r = i / D, c = i % D, index = r * PITCH + c;
        *reinterpret_cast<uint4*>(t_or_a + index) = *reinterpret_cast<const uint4*>(additive + i);
    }
    #pragma unroll
    for (int tile = 0; tile < 8; ++tile) {
        #pragma unroll
        for (int j = 0; j < 8; j += 2) {
            int r = element_row(row, j), c = element_col(tile * 16, j);
            *reinterpret_cast<__nv_bfloat162*>(r_or_n + r * PITCH + c) =
                __floats2bfloat162_rn(generator[tile * 8 + j], generator[tile * 8 + j + 1]);
        }
    }
    __syncthreads();

    // Ce = N + P@N and U = A + P@A share the left P operand.
    #pragma unroll
    for (int col = 0; col < D; col += 16) {
        product_tile_pair(n_or_p, r_or_n, t_or_a, scratch, second, row, col);
        #pragma unroll
        for (int j = 0; j < 8; j += 2) {
            int r = element_row(row, j), c = element_col(col, j);
            auto values = __floats2bfloat162_rn(
                generator[(col / 16) * 8 + j] + scratch[j],
                generator[(col / 16) * 8 + j + 1] + scratch[j + 1]);
            *reinterpret_cast<__nv_bfloat162*>(effective_correction + r * D + c) = values;
        }
        __syncwarp();
        #pragma unroll
        for (int j = 0; j < 8; j += 2) {
            int r = element_row(row, j), c = element_col(col, j);
            float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(t_or_a + r * PITCH + c));
            *reinterpret_cast<__nv_bfloat162*>(effective_additive + r * D + c) =
                __floats2bfloat162_rn(a.x + second[j], a.y + second[j + 1]);
        }
        __syncwarp();
    }
}

std::vector<Tensor> launch_exact_flow_mma_io_forward(Tensor correction, Tensor additive, Tensor decay) {
    TORCH_CHECK(correction.is_cuda() && additive.is_cuda() && decay.is_cuda(), "CUDA tensors required");
    TORCH_CHECK(correction.device() == additive.device() && correction.device() == decay.device(),
                "Inputs must be on the same CUDA device");
    TORCH_CHECK(correction.scalar_type() == at::kBFloat16 && additive.scalar_type() == at::kBFloat16,
                "Correction and additive must be BF16");
    TORCH_CHECK(decay.scalar_type() == at::kFloat, "Decay must be FP32");
    TORCH_CHECK(correction.is_contiguous() && additive.is_contiguous() && decay.is_contiguous(),
                "Inputs must be contiguous");
    TORCH_CHECK(correction.dim() == 4 && correction.size(2) == D && correction.size(3) == D,
                "Correction must have shape [BH, F, 128, 128]");
    TORCH_CHECK(additive.sizes() == correction.sizes(), "Additive must match correction shape");
    TORCH_CHECK(decay.dim() == 3 && decay.size(0) == correction.size(0) &&
                decay.size(1) == correction.size(1) && decay.size(2) == D,
                "Decay must have shape [BH, F, 128]");
    TORCH_CHECK(correction.size(0) > 0 && correction.size(1) > 0, "BH and F must be positive");
    c10::cuda::CUDAGuard guard(correction.device());
    auto ce = torch::empty_like(correction), u = torch::empty_like(additive);
    C10_CUDA_CHECK(cudaFuncSetAttribute(exact_flow_mma_io_forward_kernel,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize, SHARED));
    exact_flow_mma_io_forward_kernel<<<correction.size(0) * correction.size(1), THREADS, SHARED,
                               at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const Low*>(correction.data_ptr()),
        reinterpret_cast<const Low*>(additive.data_ptr()), decay.data_ptr<float>(),
        reinterpret_cast<Low*>(ce.data_ptr()), reinterpret_cast<Low*>(u.data_ptr()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {ce, u};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("forward", &launch_exact_flow_mma_io_forward); }
