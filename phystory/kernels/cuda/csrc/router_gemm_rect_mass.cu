#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cub/block/block_reduce.cuh>
#include <cmath>

struct Maximum {
    __device__ __forceinline__ float operator()(float left, float right) const {
        return fmaxf(left, right);
    }
};

template <int G, int ITEMS>
__global__ void row_probability_mass(
    const float* scores, const bool* valid_q, const bool* valid_k,
    float* mass, int* counts, int H, int Nq, int Nk, float scale) {
    using Reduce = cub::BlockReduce<float, 256>;
    __shared__ typename Reduce::TempStorage reduction;
    __shared__ float maximum, inverse;
    int qr = blockIdx.x, bh = blockIdx.y, batch = bh / H;
    int Mq = Nq * G, Mk = Nk * G, query_block = qr / G;
    int64_t row = int64_t(bh) * Mq + qr;
    int64_t qbase = int64_t(batch) * Mq, kbase = int64_t(batch) * Mk;
    if (threadIdx.x == 0 && bh % H == 0 && qr % G == 0) {
        int count = 0;
        #pragma unroll
        for (int g = 0; g < G; ++g) count += valid_q[qbase + query_block * G + g];
        counts[int64_t(batch) * Nq + query_block] = count;
    }
    if (!valid_q[qbase + qr]) {
        for (int key = threadIdx.x; key < Nk; key += 256) mass[row * Nk + key] = 0.0f;
        return;
    }
    float values[ITEMS];
    unsigned legal = 0;
    float local_maximum = -INFINITY;
    #pragma unroll
    for (int item = 0; item < ITEMS; ++item) {
        int col = threadIdx.x + item * 256;
        bool allowed = col < Mk && valid_k[kbase + col];
        values[item] = 0.0f;
        if (allowed) {
            values[item] = scores[row * Mk + col];
            legal |= 1u << item;
            local_maximum = fmaxf(local_maximum, values[item] * scale);
        }
    }
    float reduced_maximum = Reduce(reduction).Reduce(local_maximum, Maximum());
    if (threadIdx.x == 0) maximum = reduced_maximum;
    __syncthreads();
    float local_sum = 0.0f;
    #pragma unroll
    for (int item = 0; item < ITEMS; ++item) {
        values[item] = (legal & (1u << item)) ? expf(values[item] * scale - maximum) : 0.0f;
        local_sum += values[item];
    }
    float denominator = Reduce(reduction).Sum(local_sum);
    if (threadIdx.x == 0) inverse = denominator > 0.0f ? 1.0f / denominator : 0.0f;
    __syncthreads();
    #pragma unroll
    for (int item = 0; item < ITEMS; ++item) {
        float probability = values[item] * inverse;
        #pragma unroll
        for (int step = G / 2; step; step >>= 1)
            probability += __shfl_down_sync(0xffffffff, probability, step, G);
        int col = threadIdx.x + item * 256;
        if (threadIdx.x % G == 0 && col < Mk) mass[row * Nk + col / G] = probability;
    }
}

template <int G>
__global__ void mass_block_mean(const float* mass, const int* counts,
    const bool* valid_k, float* output, int H, int Nq, int Nk) {
    int edge = blockIdx.x * 128 + threadIdx.x, bh = blockIdx.y;
    if (edge >= Nq * Nk) return;
    int batch = bh / H, Mq = Nq * G, qb = edge / Nk, kb = edge % Nk;
    int key_count = 0;
    #pragma unroll
    for (int g = 0; g < G; ++g) key_count += valid_k[(int64_t(batch) * Nk + kb) * G + g];
    int denominator = counts[int64_t(batch) * Nq + qb] * key_count;
    float value = 0.0f;
    if (denominator > 0) {
        #pragma unroll
        for (int group = 0; group < G; ++group)
            value += mass[(int64_t(bh) * Mq + qb * G + group) * Nk + kb];
        value /= float(denominator);
    } else {
        value = -INFINITY;
    }
    output[(int64_t(bh) * Nq + qb) * Nk + kb] = value;
}

template <int G>
void launch_mass(torch::Tensor scores, torch::Tensor valid_q, torch::Tensor valid_k,
    torch::Tensor mass, torch::Tensor counts, torch::Tensor output,
    int H, int Nq, int Nk, float scale, cudaStream_t stream) {
    int Mq = Nq * G, Mk = Nk * G, BH = scores.size(0);
    #define ROWS(ITEMS) row_probability_mass<G, ITEMS><<<dim3(Mq, BH), 256, 0, stream>>>(scores.data_ptr<float>(), valid_q.data_ptr<bool>(), valid_k.data_ptr<bool>(), mass.data_ptr<float>(), counts.data_ptr<int>(), H, Nq, Nk, scale)
    if (Mk <= 256) { ROWS(1); }
    else if (Mk <= 512) { ROWS(2); }
    else if (Mk <= 1024) { ROWS(4); }
    else if (Mk <= 2048) { ROWS(8); }
    else if (Mk <= 4096) { ROWS(16); }
    else if (Mk <= 4608) { ROWS(18); }
    else { ROWS(32); }
    #undef ROWS
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    mass_block_mean<G><<<dim3((Nq * Nk + 127) / 128, BH), 128, 0, stream>>>(
        mass.data_ptr<float>(), counts.data_ptr<int>(), valid_k.data_ptr<bool>(), output.data_ptr<float>(), H, Nq, Nk);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor aggregate(torch::Tensor scores, torch::Tensor valid_q,
                        torch::Tensor valid_k, int G, double scale) {
    TORCH_CHECK(scores.is_cuda() && scores.is_contiguous() && scores.dim() == 3
                && scores.scalar_type() == at::kFloat, "Rectangular scores must be contiguous CUDA FP32 [BH,NqG,NkG]");
    TORCH_CHECK(valid_q.device() == scores.device() && valid_k.device() == scores.device()
                && valid_q.is_contiguous() && valid_k.is_contiguous()
                && valid_q.dim() == 3 && valid_k.dim() == 3
                && valid_q.scalar_type() == at::kBool && valid_k.scalar_type() == at::kBool,
                "Rectangular validity must be CUDA bool[B,Nq/Nk,G]");
    int B = valid_q.size(0), Nq = valid_q.size(1), Nk = valid_k.size(1);
    TORCH_CHECK(B > 0 && Nq > 0 && Nk > 0 && Nk * G <= 8192
                && valid_k.size(0) == B && valid_q.size(2) == G && valid_k.size(2) == G
                && scores.size(0) > 0 && scores.size(0) % B == 0
                && scores.size(1) == Nq * G && scores.size(2) == Nk * G,
                "Rectangular mass shapes disagree or NkG >8192");
    TORCH_CHECK(G == 1 || G == 2 || G == 4 || G == 8 || G == 16, "Router supports G1/G2/G4/G8/G16");
    c10::cuda::CUDAGuard guard(scores.device());
    int BH = scores.size(0), H = BH / B;
    auto mass = torch::empty({BH, Nq * G, Nk}, scores.options());
    auto counts = torch::empty({B, Nq}, scores.options().dtype(at::kInt));
    auto output = torch::empty({B, H, Nq, Nk}, scores.options());
    auto stream = at::cuda::getCurrentCUDAStream();
    #define LAUNCH(GROUPS) launch_mass<GROUPS>(scores, valid_q, valid_k, mass, counts, output, H, Nq, Nk, float(scale), stream)
    switch (G) {
        case 1: LAUNCH(1); break;
        case 2: LAUNCH(2); break;
        case 4: LAUNCH(4); break;
        case 8: LAUNCH(8); break;
        case 16: LAUNCH(16); break;
    }
    #undef LAUNCH
    return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("aggregate", &aggregate); }
