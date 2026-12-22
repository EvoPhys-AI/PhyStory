// Forward-only scalar-per-head learned QKV block pooling for RoutedSparseAttention.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>
#include <vector>

namespace phystory_sparse {

template <typename T>
__device__ inline float as_float(T value) { return value; }
template <>
__device__ inline float as_float(__nv_bfloat16 value) { return __bfloat162float(value); }

template <typename T>
__device__ inline T from_float(float value) { return value; }
template <>
__device__ inline __nv_bfloat16 from_float(float value) { return __float2bfloat16_rn(value); }

__device__ inline float warp_sum(float value) {
    for (int d = 16; d > 0; d /= 2) value += __shfl_down_sync(0xffffffff, value, d);
    return value;
}

__device__ inline float warp_max(float value) {
    for (int d = 16; d > 0; d /= 2) value = fmaxf(value, __shfl_down_sync(0xffffffff, value, d));
    return value;
}

template <bool Maximum>
__device__ inline float block_reduce(float value, float* partial) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    value = Maximum ? warp_max(value) : warp_sum(value);
    if (lane == 0) partial[warp] = value;
    __syncthreads();
    if (warp == 0) {
        value = lane < 4 ? partial[lane] : (Maximum ? -INFINITY : 0.f);
        value = Maximum ? warp_max(value) : warp_sum(value);
        if (lane == 0) partial[0] = value;
    }
    __syncthreads();
    float result = partial[0];
    __syncthreads();
    return result;
}

template <typename Value, typename Score>
__global__ void pool_forward_kernel(
    const Value* q, const Value* k, const Value* v, const Score* logits,
    const bool* valid, Value* qc, Value* kc, Value* vc,
    int heads, int blocks, int dim) {
    __shared__ float weights[64], partial[4];
    int group = blockIdx.x, channel = threadIdx.x;
    int batch = group / (heads * blocks), cube = group % blocks;
    int64_t mask = (int64_t(batch) * blocks + cube) * 64;
    int64_t score = int64_t(group) * 64;
    bool live = channel < 64 && valid[mask + channel];
    float maximum = block_reduce<true>(live ? as_float(logits[score + channel]) : -INFINITY, partial);
    float weight = live ? expf(as_float(logits[score + channel]) - maximum) : 0.f;
    float denom = block_reduce<false>(weight, partial);
    float inv = denom > 0.f ? 1.f / denom : 0.f;
    if (channel < 64) weights[channel] = weight * inv;
    __syncthreads();
    if (channel >= dim) return;
    float sum_q = 0.f, sum_k = 0.f, sum_v = 0.f;
    for (int token = 0; token < 64; ++token) {
        if (!valid[mask + token]) continue;
        int64_t pos = (int64_t(group) * 64 + token) * dim + channel;
        float p = weights[token];
        sum_q += p * as_float(q[pos]);
        sum_k += p * as_float(k[pos]);
        sum_v += p * as_float(v[pos]);
    }
    int64_t out = int64_t(group) * dim + channel;
    qc[out] = from_float<Value>(sum_q);
    kc[out] = from_float<Value>(sum_k);
    vc[out] = from_float<Value>(sum_v);
}

}  // namespace phystory_sparse

template <typename Value, typename Score>
void launch_pool_forward(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor logits,
    torch::Tensor valid, torch::Tensor qc, torch::Tensor kc, torch::Tensor vc) {
    int B = q.size(0), H = q.size(1), N = q.size(2), D = q.size(4);
    phystory_sparse::pool_forward_kernel<Value, Score><<<B * H * N, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        static_cast<const Value*>(q.data_ptr()), static_cast<const Value*>(k.data_ptr()),
        static_cast<const Value*>(v.data_ptr()), static_cast<const Score*>(logits.data_ptr()),
        valid.data_ptr<bool>(), static_cast<Value*>(qc.data_ptr()), static_cast<Value*>(kc.data_ptr()),
        static_cast<Value*>(vc.data_ptr()), H, N, D);
}

std::vector<torch::Tensor> forward(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor logits, torch::Tensor valid) {
    TORCH_CHECK(q.is_cuda() && q.is_contiguous() && q.dim() == 5 && q.size(3) == 64,
                "Sparse pool requires contiguous CUDA QKV [B,H,N,64,D]");
    TORCH_CHECK((q.scalar_type() == at::kBFloat16 || q.scalar_type() == at::kFloat)
                && q.size(4) > 0 && q.size(4) <= 128, "Sparse pool supports BF16/FP32 and D <= 128");
    int B = q.size(0), H = q.size(1), N = q.size(2), D = q.size(4);
    c10::cuda::CUDAGuard guard(q.device());
    auto qc = torch::empty({B, H, N, D}, q.options());
    auto kc = torch::empty_like(qc), vc = torch::empty_like(qc);
    if (q.scalar_type() == at::kBFloat16) {
        if (logits.scalar_type() == at::kBFloat16)
            launch_pool_forward<__nv_bfloat16, __nv_bfloat16>(q, k, v, logits, valid, qc, kc, vc);
        else
            launch_pool_forward<__nv_bfloat16, float>(q, k, v, logits, valid, qc, kc, vc);
    } else {
        if (logits.scalar_type() == at::kBFloat16)
            launch_pool_forward<float, __nv_bfloat16>(q, k, v, logits, valid, qc, kc, vc);
        else
            launch_pool_forward<float, float>(q, k, v, logits, valid, qc, kc, vc);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {qc, kc, vc};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("forward", &forward); }
