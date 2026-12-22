// Forward-only coarse/fine gated merge (`fine + tanh(gate) * coarse`) for RoutedSparseAttention.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>

template <bool ScalarGate>
__global__ void merge_bf16_vector128(
    const uint4* fine, const uint4* coarse, const __nv_bfloat16* gate,
    const bool* valid, uint4* output, int N, int vectors) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= vectors) return;
    int channel_vector = index & 15;
    int row = index >> 4;
    int frame_token = row & 127;
    int block = (row >> 7) % N;
    if (!valid[block * 128 + frame_token]) {
        output[index] = make_uint4(0, 0, 0, 0);
        return;
    }
    union Vector { uint4 bits; __nv_bfloat16 values[8]; } f, co, result;
    f.bits = fine[index];
    co.bits = coarse[(row >> 7) * 16 + channel_vector];
    float scalar = 0.0f;
    if constexpr (ScalarGate) {
        if ((threadIdx.x & 15) == 0) scalar = tanhf(__bfloat162float(gate[row]));
        scalar = __shfl_sync(0xffffffff, scalar, 0, 16);
    }
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        float g = scalar;
        if constexpr (!ScalarGate)
            g = tanhf(__bfloat162float(gate[row * 128 + channel_vector * 8 + c]));
        result.values[c] = __float2bfloat16(__bfloat162float(f.values[c]) + g * __bfloat162float(co.values[c]));
    }
    output[index] = result.bits;
}

template <typename scalar_t>
__global__ void merge_forward_kernel(
    const scalar_t* fine, const scalar_t* coarse, const scalar_t* gate,
    const bool* valid, scalar_t* output,
    int H, int N, int T, int D, int G, int64_t elements,
    int64_t sB, int64_t sH, int64_t sN, int64_t sT) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= elements) return;
    int c = i % D, t = (i / D) % T, n = (i / (D * T)) % N;
    int h = (i / (int64_t(D) * T * N)) % H;
    int b = i / (int64_t(D) * T * N * H);
    if (!valid[(int64_t(b) * N + n) * T + t]) { output[i] = scalar_t(0); return; }
    int64_t row = i / D;
    float g = tanhf(float(gate[row * G + (G == 1 ? 0 : c)]));
    float f = float(fine[b * sB + h * sH + n * sN + t * sT + c]);
    float co = float(coarse[((int64_t(b) * H + h) * N + n) * D + c]);
    output[i] = scalar_t(f + g * co);
}

torch::Tensor forward(
    torch::Tensor fine, torch::Tensor coarse, torch::Tensor gate, torch::Tensor valid) {
    TORCH_CHECK(fine.is_cuda() && fine.dim() == 5 && fine.stride(4) == 1 && fine.size(4) <= 128,
                "Sparse merge requires CUDA [B,H,N,T,D<=128]");
    TORCH_CHECK(fine.scalar_type() == coarse.scalar_type() && fine.scalar_type() == gate.scalar_type(),
                "Sparse merge operands must share dtype");
    c10::cuda::CUDAGuard guard(fine.device());
    auto out = torch::empty(fine.sizes(), fine.options());
    int H = fine.size(1), N = fine.size(2), T = fine.size(3), D = fine.size(4), G = gate.size(4);
    auto stream = at::cuda::getCurrentCUDAStream();
    if (fine.size(0) == 1 && D == 128 && T == 128 && fine.is_contiguous() && fine.scalar_type() == at::kBFloat16) {
        int vectors = fine.numel() / 8;
        auto f = reinterpret_cast<const uint4*>(fine.data_ptr());
        auto co = reinterpret_cast<const uint4*>(coarse.data_ptr());
        auto g = reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr());
        auto y = reinterpret_cast<uint4*>(out.data_ptr());
        if (G == 1)
            merge_bf16_vector128<true><<<(vectors + 255) / 256, 256, 0, stream>>>(
                f, co, g, valid.data_ptr<bool>(), y, N, vectors);
        else
            merge_bf16_vector128<false><<<(vectors + 255) / 256, 256, 0, stream>>>(
                f, co, g, valid.data_ptr<bool>(), y, N, vectors);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return out;
    }
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, fine.scalar_type(), "phystory_sparse_merge", [&] {
        merge_forward_kernel<scalar_t><<<(fine.numel() + 255) / 256, 256, 0, stream>>>(
            fine.data_ptr<scalar_t>(), coarse.data_ptr<scalar_t>(), gate.data_ptr<scalar_t>(),
            valid.data_ptr<bool>(), out.data_ptr<scalar_t>(), H, N, T, D, G, fine.numel(),
            fine.stride(0), fine.stride(1), fine.stride(2), fine.stride(3));
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("forward", &forward); }
