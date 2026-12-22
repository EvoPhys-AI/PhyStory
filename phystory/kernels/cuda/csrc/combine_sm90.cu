#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <mma.h>

using T = torch::Tensor;
using Low = __nv_bfloat16;
constexpr int D = 128, PITCH = 136, THREADS = 256;
constexpr int SHARED = 3 * D * PITCH * sizeof(Low) + 8 * 256 * sizeof(float);

template<bool REVERSE>
__global__ __launch_bounds__(THREADS) void combine_kernel(
    const float* total, const Low* history, const Low* correction,
    const float* gates, const float* initial, Low* dc, Low* da, float* dg, int frames) {
    using namespace nvcuda;
    int state = blockIdx.x, frame = state % frames;
    int source = REVERSE ? state - 1 : state;
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    extern __shared__ __align__(32) unsigned char bytes[];
    Low* e = reinterpret_cast<Low*>(bytes);
    Low* h = e + D * PITCH;
    Low* c = h + D * PITCH;
    float* scratch = reinterpret_cast<float*>(c + D * PITCH) + warp * 256;
    for (int i = tid; i < D * D; i += THREADS) {
        int row = i / D, col = i % D;
        float grad = REVERSE && frame == 0 ? 0.f : total[int64_t(source) * D * D + i];
        e[row * PITCH + col] = __float2bfloat16_rn(grad);
        da[int64_t(state) * D * D + i] = __float2bfloat16_rn(grad);
        c[row * PITCH + col] = correction[int64_t(state) * D * D + i];
        if (!REVERSE && frame == 0)
            h[row * PITCH + col] = __float2bfloat16_rn(initial[int64_t(state / frames) * D * D + i]);
        else
            h[row * PITCH + col] = history[int64_t(REVERSE ? state : state - 1) * D * D + i];
    }
    __syncthreads();
    float sums[8] = {};
    int row = warp * 16;
    for (int col = 0; col < D; col += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, Low, wmma::row_major> ea;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, Low, wmma::col_major> ht;
        wmma::fragment<wmma::matrix_a, 16, 16, 16, Low, wmma::col_major> ct;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, Low, wmma::row_major> eb;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> product, adjoint;
        wmma::fill_fragment(product, 0.f);
        wmma::fill_fragment(adjoint, 0.f);
        for (int k = 0; k < D; k += 16) {
            wmma::load_matrix_sync(ea, e + row * PITCH + k, PITCH);
            wmma::load_matrix_sync(ht, h + col * PITCH + k, PITCH);
            wmma::mma_sync(product, ea, ht, product);
            wmma::load_matrix_sync(ct, c + k * PITCH + row, PITCH);
            wmma::load_matrix_sync(eb, e + k * PITCH + col, PITCH);
            wmma::mma_sync(adjoint, ct, eb, adjoint);
        }
        wmma::store_matrix_sync(scratch, product, 16, wmma::mem_row_major);
        __syncwarp();
        for (int j = 0; j < 8; ++j) {
            int i = lane + 32 * j;
            int output_row = row + i / 16, output_col = col + i % 16;
            float gate = gates[int64_t(state) * D + output_col];
            dc[(int64_t(state) * D + output_row) * D + output_col] =
                __float2bfloat16_rn(gate * scratch[i]);
        }
        __syncwarp();
        wmma::store_matrix_sync(scratch, adjoint, 16, wmma::mem_row_major);
        __syncwarp();
        for (int j = 0; j < 8; ++j) {
            int i = lane + 32 * j;
            int output_row = row + i / 16, output_col = col + i % 16;
            float grad = REVERSE && frame == 0 ? 0.f :
                total[(int64_t(source) * D + output_row) * D + output_col];
            sums[j] += __bfloat162float(h[output_row * PITCH + output_col]) * (grad + scratch[i]);
        }
        __syncwarp();
    }
    for (int j = 0; j < 8; ++j) {
        float sum = sums[j];
        for (int offset = 8; offset > 0; offset /= 2)
            sum += __shfl_down_sync(0xffffffff, sum, offset, 16);
        if (lane % 16 == 0)
            dg[int64_t(state) * D + row + lane / 16 + 2 * j] = sum;
    }
}

std::vector<T> combine(T total, T history, T correction, T gates, T initial, bool reverse) {
    c10::cuda::CUDAGuard guard(total.device());
    TORCH_CHECK(total.is_contiguous() && total.scalar_type() == at::kFloat);
    TORCH_CHECK(history.is_contiguous() && history.scalar_type() == at::kBFloat16);
    TORCH_CHECK(correction.is_contiguous() && correction.scalar_type() == at::kBFloat16);
    TORCH_CHECK(gates.is_contiguous() && gates.scalar_type() == at::kFloat);
    TORCH_CHECK(initial.is_contiguous() && initial.scalar_type() == at::kFloat);
    TORCH_CHECK(total.dim() == 4 && total.size(2) == D && total.size(3) == D);
    auto dc = torch::empty_like(correction), da = torch::empty_like(correction), dg = torch::empty_like(gates);
    auto kernel = reverse ? combine_kernel<true> : combine_kernel<false>;
    C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SHARED));
    kernel<<<total.size(0) * total.size(1), THREADS, SHARED, at::cuda::getCurrentCUDAStream()>>>(
        total.data_ptr<float>(), reinterpret_cast<const Low*>(history.data_ptr()),
        reinterpret_cast<const Low*>(correction.data_ptr()), gates.data_ptr<float>(), initial.data_ptr<float>(),
        reinterpret_cast<Low*>(dc.data_ptr()), reinterpret_cast<Low*>(da.data_ptr()), dg.data_ptr<float>(), total.size(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {dc, da, dg};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("combine", &combine); }
