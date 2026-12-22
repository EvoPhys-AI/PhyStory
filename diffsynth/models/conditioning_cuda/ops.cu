#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>

using BF = __nv_bfloat16;

__device__ float rounded(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

template<bool Gate>
__global__ void forward_kernel(const BF* x, const BF* a, const BF* b, BF* output,
                               int64_t count, int rows, int width, int split) {
    int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) return;
    int channel = index % width;
    int token = (index / width) % rows;
    int batch = index / (int64_t(rows) * width);
    int coefficient = (batch * 2 + (token < split ? 0 : 1)) * width + channel;
    float xv = __bfloat162float(x[index]);
    float av = __bfloat162float(a[coefficient]);
    float result;
    if (Gate) {
        float product = rounded(av * __bfloat162float(b[index]));
        result = xv + product;
    } else {
        float factor = rounded(1.f + __bfloat162float(b[coefficient]));
        result = rounded(xv * factor) + av;
    }
    output[index] = __float2bfloat16_rn(result);
}

void check(const torch::Tensor& x, const torch::Tensor& a, const torch::Tensor& b, int64_t split, bool gate) {
    TORCH_CHECK(x.is_cuda() && a.device() == x.device() && b.device() == x.device(), "conditioning requires one CUDA device");
    TORCH_CHECK(x.scalar_type() == at::kBFloat16 && a.scalar_type() == at::kBFloat16 && b.scalar_type() == at::kBFloat16,
                "conditioning requires BF16 tensors");
    TORCH_CHECK(x.dim() == 3 && a.dim() == 3 && b.dim() == 3 && x.is_contiguous() && a.is_contiguous() && b.is_contiguous(),
                "conditioning requires contiguous rank-three tensors");
    TORCH_CHECK(a.size(0) == x.size(0) && a.size(1) == 2 && a.size(2) == x.size(2), "coefficient shape must be [B,2,D]");
    TORCH_CHECK(b.sizes() == (gate ? x.sizes() : a.sizes()), "conditioning third-input shape mismatch");
    TORCH_CHECK(x.size(1) > 0 && x.size(2) > 0 && split >= 0 && split <= x.size(1), "invalid conditioning split");
}

torch::Tensor forward(torch::Tensor x, torch::Tensor a, torch::Tensor b, int64_t split, bool gate) {
    check(x, a, b, split, gate);
    c10::cuda::CUDAGuard guard(x.device());
    auto output = torch::empty_like(x);
    auto stream = at::cuda::getCurrentCUDAStream();
    int blocks = (x.numel() + 255) / 256;
    auto xp = reinterpret_cast<const BF*>(x.data_ptr());
    auto ap = reinterpret_cast<const BF*>(a.data_ptr());
    auto bp = reinterpret_cast<const BF*>(b.data_ptr());
    auto op = reinterpret_cast<BF*>(output.data_ptr());
    if (gate) forward_kernel<true><<<blocks, 256, 0, stream>>>(xp, ap, bp, op, x.numel(), x.size(1), x.size(2), split);
    else forward_kernel<false><<<blocks, 256, 0, stream>>>(xp, ap, bp, op, x.numel(), x.size(1), x.size(2), split);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("forward", &forward);
}
