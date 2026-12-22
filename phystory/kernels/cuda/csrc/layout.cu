#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <cstdint>

template <typename T> __device__ T zero_value() { return T(0); }
template <> __device__ uint4 zero_value<uint4>() { return make_uint4(0, 0, 0, 0); }

// Consecutive lanes move consecutive channel vectors; no arithmetic on values.
template <typename T>
__global__ void pack_kernel(const T* x, const int64_t* index, T* y,
                            int64_t L, int H, int64_t P, int C, int64_t size) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size) return;
    int c = i % C;
    int64_t p = (i / C) % P;
    int h = (i / (P * C)) % H;
    int64_t b = i / (int64_t(H) * P * C);
    int64_t token = index[p];
    y[i] = token < 0 ? zero_value<T>() : x[((b * L + token) * H + h) * C + c];
}

struct Strides { int64_t b, h, n, t, d; };

template <typename T>
__global__ void unpack_kernel(const T* x, const int64_t* inverse, T* y,
                              int64_t L, int H, int Toks, int C,
                              Strides strides, int64_t size) {
    int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size) return;
    int c = i % C;
    int h = (i / C) % H;
    int64_t token = (i / (int64_t(H) * C)) % L;
    int64_t b = i / (L * H * C);
    int64_t p = inverse[token];
    y[i] = x[b * strides.b + h * strides.h + (p / Toks) * strides.n
             + (p % Toks) * strides.t + c * strides.d];
}

void check_values(const torch::Tensor& x) {
    TORCH_CHECK(x.is_cuda(), "VSA2 layout requires CUDA values");
    TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kHalf
                || x.scalar_type() == at::kBFloat16, "VSA2 layout supports FP32/FP16/BF16");
}

void check_index(const torch::Tensor& index, const torch::Tensor& x, int dim) {
    TORCH_CHECK(index.device() == x.device() && index.is_contiguous()
                && index.scalar_type() == at::kLong && index.dim() == dim,
                "VSA2 layout indices must be contiguous CUDA int64 on the value device");
}

torch::Tensor pack_cuda(torch::Tensor x, torch::Tensor index) {
    check_values(x);
    TORCH_CHECK(x.dim() == 4 && x.is_contiguous(), "VSA2 pack input must be contiguous [B,L,H,D]");
    check_index(index, x, 2);
    c10::cuda::CUDAGuard guard(x.device());
    int64_t B = x.size(0), L = x.size(1), P = index.numel();
    int H = x.size(2), D = x.size(3);
    auto y = torch::empty({B, H, index.size(0), index.size(1), D}, x.options());
    if (y.numel() == 0) return y;
    int width = 16 / x.element_size();
    bool vectorized = D % width == 0 && uintptr_t(x.data_ptr()) % 16 == 0;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (vectorized) {
        int C = D / width;
        int64_t size = B * H * P * C;
        pack_kernel<uint4><<<(size + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(x.data_ptr()), index.data_ptr<int64_t>(),
            reinterpret_cast<uint4*>(y.data_ptr()), L, H, P, C, size);
    } else {
        AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "vsa2_pack", [&] {
            int64_t size = y.numel();
            pack_kernel<scalar_t><<<(size + 255) / 256, 256, 0, stream>>>(
                x.data_ptr<scalar_t>(), index.data_ptr<int64_t>(), y.data_ptr<scalar_t>(),
                L, H, P, D, size);
        });
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

torch::Tensor unpack_cuda(torch::Tensor x, torch::Tensor inverse) {
    check_values(x);
    TORCH_CHECK(x.dim() == 5, "VSA2 unpack input must be [B,H,N,T,D]");
    check_index(inverse, x, 1);
    c10::cuda::CUDAGuard guard(x.device());
    int64_t B = x.size(0), L = inverse.numel();
    int H = x.size(1), Toks = x.size(3), D = x.size(4);
    auto y = torch::empty({B, L, H, D}, x.options());
    if (y.numel() == 0) return y;
    int width = 16 / x.element_size();
    Strides strides{x.stride(0), x.stride(1), x.stride(2), x.stride(3), x.stride(4)};
    bool vectorized = D % width == 0 && uintptr_t(x.data_ptr()) % 16 == 0
        && strides.d == 1 && strides.b % width == 0 && strides.h % width == 0
        && strides.n % width == 0 && strides.t % width == 0;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (vectorized) {
        Strides vectors{strides.b / width, strides.h / width, strides.n / width,
                        strides.t / width, 1};
        int C = D / width;
        int64_t size = B * L * H * C;
        unpack_kernel<uint4><<<(size + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(x.data_ptr()), inverse.data_ptr<int64_t>(),
            reinterpret_cast<uint4*>(y.data_ptr()), L, H, Toks, C, vectors, size);
    } else {
        AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, x.scalar_type(), "vsa2_unpack", [&] {
            int64_t size = y.numel();
            unpack_kernel<scalar_t><<<(size + 255) / 256, 256, 0, stream>>>(
                x.data_ptr<scalar_t>(), inverse.data_ptr<int64_t>(), y.data_ptr<scalar_t>(),
                L, H, Toks, D, strides, size);
        });
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("pack", &pack_cuda);
    m.def("unpack", &unpack_cuda);
}
