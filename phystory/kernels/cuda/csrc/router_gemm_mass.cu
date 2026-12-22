#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cub/block/block_reduce.cuh>
#include <cmath>
#include <cstdint>

struct Maximum {
    __device__ __forceinline__ float operator()(float left, float right) const {
        return fmaxf(left, right);
    }
};

__device__ __forceinline__ float normalized_exp(float value) {
    #ifdef VSA2_ROUTER_FAST_EXP
    return __expf(value);
    #else
    return expf(value);
    #endif
}

// One fine query owns a full-row softmax and emits mass per original key cube.
template <int G, int ITEMS>
__global__ void row_probability_mass(
    const float* scores, const bool* valid, const int* types,
    float* mass, int* counts, int H, int N, float scale) {
    using Reduce = cub::BlockReduce<float, 256>;
    __shared__ typename Reduce::TempStorage reduction;
    __shared__ float maximum, inverse;
    int qr = blockIdx.x, bh = blockIdx.y, batch = bh / H;
    int M = N * G, query_block = qr / G;
    int64_t row = int64_t(bh) * M + qr;
    int64_t mask_base = int64_t(batch) * M;
    if (threadIdx.x == 0 && bh % H == 0 && qr % G == 0) {
        int count = 0;
        #pragma unroll
        for (int g = 0; g < G; ++g) count += valid[mask_base + query_block * G + g];
        counts[int64_t(batch) * N + query_block] = count;
    }
    if (!valid[mask_base + qr]) {
        for (int key = threadIdx.x; key < N; key += 256) mass[row * N + key] = 0.0f;
        return;
    }
    bool memory_query = types[int64_t(batch) * N + query_block] == 0;
    float values[ITEMS];
    uint64_t legal = 0;
    float local_maximum = -INFINITY;
    #pragma unroll
    for (int item = 0; item < ITEMS; ++item) {
        int col = threadIdx.x + item * 256;
        bool allowed = col < M && valid[mask_base + col]
            && !(memory_query && types[int64_t(batch) * N + col / G] == 1);
        values[item] = 0.0f;
        if (allowed) {
            values[item] = scores[row * M + col];
            legal |= uint64_t(1) << item;
            local_maximum = fmaxf(local_maximum, values[item] * scale);
        }
    }
    float reduced_maximum = Reduce(reduction).Reduce(local_maximum, Maximum());
    if (threadIdx.x == 0) maximum = reduced_maximum;
    __syncthreads();
    float local_sum = 0.0f;
    #pragma unroll
    for (int item = 0; item < ITEMS; ++item) {
        values[item] = (legal & (uint64_t(1) << item)) ? normalized_exp(values[item] * scale - maximum) : 0.0f;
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
        if (threadIdx.x % G == 0 && col < M) mass[row * N + col / G] = probability;
    }
}

// Adjacent output edges read adjacent masses; no scores, exp or atomics here.
template <int G>
__global__ void mass_block_mean(
    const float* mass, const int* counts, const int* types,
    float* output, int H, int N) {
    int edge = blockIdx.x * 128 + threadIdx.x, bh = blockIdx.y;
    if (edge >= N * N) return;
    int batch = bh / H, M = N * G, qb = edge / N, kb = edge % N;
    bool visible = !(types[int64_t(batch) * N + qb] == 0
                     && types[int64_t(batch) * N + kb] == 1);
    int denominator = visible ? counts[int64_t(batch) * N + qb] * counts[int64_t(batch) * N + kb] : 0;
    float value = 0.0f;
    if (denominator > 0) {
        #pragma unroll
        for (int group = 0; group < G; ++group)
            value += mass[(int64_t(bh) * M + qb * G + group) * N + kb];
        value /= float(denominator);
    } else {
        value = -INFINITY;
    }
    output[(int64_t(bh) * N + qb) * N + kb] = value;
}

template <int G>
void launch_mass(torch::Tensor scores, torch::Tensor valid, torch::Tensor types,
                 torch::Tensor mass, torch::Tensor counts, torch::Tensor output,
                 int H, int N, float scale, cudaStream_t stream) {
    int M = N * G, BH = scores.size(0);
    #define ROWS(ITEMS) row_probability_mass<G, ITEMS><<<dim3(M, BH), 256, 0, stream>>>(scores.data_ptr<float>(), valid.data_ptr<bool>(), types.data_ptr<int>(), mass.data_ptr<float>(), counts.data_ptr<int>(), H, N, scale)
    if (M <= 256) { ROWS(1); }
    else if (M <= 512) { ROWS(2); }
    else if (M <= 1024) { ROWS(4); }
    else if (M <= 2048) { ROWS(8); }
    else if (M <= 4096) { ROWS(16); }
    else if (M <= 4608) { ROWS(18); }
    else if (M <= 8192) { ROWS(32); }
    else if (M <= 8704) { ROWS(34); }
    else { TORCH_CHECK(false, "GEMM mass router supports NG <= 8704"); }
    #undef ROWS
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    mass_block_mean<G><<<dim3((N * N + 127) / 128, BH), 128, 0, stream>>>(
        mass.data_ptr<float>(), counts.data_ptr<int>(), types.data_ptr<int>(), output.data_ptr<float>(), H, N);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor aggregate(torch::Tensor scores, torch::Tensor valid,
                        torch::Tensor types, int G, double scale) {
    TORCH_CHECK(scores.is_cuda() && scores.is_contiguous() && scores.dim() == 3
                && scores.scalar_type() == at::kFloat, "GEMM scores must be contiguous CUDA FP32 [BH,NG,NG]");
    TORCH_CHECK(valid.device() == scores.device() && valid.is_contiguous()
                && valid.dim() == 3 && valid.scalar_type() == at::kBool,
                "GEMM router validity must be contiguous bool [B,N,G]");
    int B = valid.size(0), N = valid.size(1), M = N * G;
    TORCH_CHECK(B > 0 && N > 0 && M <= 8704 && scores.size(0) > 0 && scores.size(0) % B == 0
                && valid.size(2) == G && scores.size(1) == M && scores.size(2) == M,
                "Mass GEMM router shapes disagree or NG > 8704");
    TORCH_CHECK(G == 1 || G == 2 || G == 4 || G == 8 || G == 16, "GEMM router supports G1/G2/G4/G8/G16");
    TORCH_CHECK(types.device() == scores.device() && types.is_contiguous() && types.scalar_type() == at::kInt
                && types.dim() == 2 && types.size(0) == B && types.size(1) == N, "GEMM router types must be int32 [B,N]");
    c10::cuda::CUDAGuard guard(scores.device());
    int BH = scores.size(0), H = BH / B;
    auto mass = torch::empty({BH, M, N}, scores.options());
    auto counts = torch::empty({B, N}, scores.options().dtype(at::kInt));
    auto output = torch::empty({B, H, N, N}, scores.options());
    auto stream = at::cuda::getCurrentCUDAStream();
    #define LAUNCH(GROUPS) launch_mass<GROUPS>(scores, valid, types, mass, counts, output, H, N, float(scale), stream)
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
