// Forward-only 4-tap depthwise temporal key convolution for FlowDelta inference.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <vector>

using Tensor = torch::Tensor;
using bf16 = __nv_bfloat16;

struct Strides { int64_t b, n, k, h, d; };
struct PrefixStrides { int64_t b, f, s; };

static inline Strides get_strides(const Tensor& x) {
    return {x.stride(0), x.stride(1), x.stride(2), x.stride(3), x.stride(4)};
}

static inline PrefixStrides get_prefix_strides(const Tensor& x) {
    return {x.stride(0), x.stride(1), x.stride(2)};
}

struct Region {
    int sample, frames, spatial, channels, dim, past, total_tokens, offset;
    const int64_t* order;
};

__device__ __forceinline__ int original_frame(Region r, int f) { return r.order ? r.order[f] : f; }
__device__ __forceinline__ int64_t token_idx(Region r, int f, int s) {
    return int64_t(r.offset) + int64_t(original_frame(r, f)) * r.spatial + s;
}
__device__ __forceinline__ int64_t qoffset(Strides x, Region r, int64_t n, int c) {
    return r.sample * x.b + n * x.n + x.k + (c / r.dim) * x.h + (c % r.dim) * x.d;
}

template <int VEC>
__device__ __forceinline__ float2 load_pair(const bf16* p) {
    if constexpr (VEC == 2) return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
    else return {__bfloat162float(*p), 0.f};
}

template <int VEC>
__device__ __forceinline__ void store_pair(bf16* p, float2 value) {
    if constexpr (VEC == 2) *reinterpret_cast<__nv_bfloat162*>(p) = __floats2bfloat162_rn(value.x, value.y);
    else *p = __float2bfloat16_rn(value.x);
}

template <int VEC>
__device__ __forceinline__ float2 key_at(
    const bf16* raw, const bf16* initial, PrefixStrides ps, Region r, int f, int s, int c) {
    if (f >= 0 && f < r.frames)
        return load_pair<VEC>(raw + (int64_t(r.sample) * r.total_tokens + token_idx(r, f, s)) * r.channels + c);
    if (f < 0 && f >= -r.past)
        return load_pair<VEC>(initial + r.sample * ps.b + (f + r.past) * ps.f + s * ps.s + c);
    return {0.f, 0.f};
}

template <int VEC>
__device__ __forceinline__ float2 tap_weight(const bf16* weight, int c, int tap, int64_t w0, int64_t w2) {
    float2 w = {__bfloat162float(weight[c * w0 + tap * w2]), 0.f};
    if constexpr (VEC == 2) w.y = __bfloat162float(weight[(c + 1) * w0 + tap * w2]);
    return w;
}

template <int VEC>
__global__ void raw_key_copy_kernel(
    const bf16* input, bf16* raw, Strides qs, int batch, int tokens, int channels, int dim) {
    int64_t row = int64_t(blockIdx.z) * 65535 + blockIdx.y;
    if (row >= int64_t(batch) * tokens) return;
    int c = VEC * (blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= channels) return;
    int b = row / tokens, n = row % tokens;
    const bf16* src = input + b * qs.b + int64_t(n) * qs.n + qs.k + (c / dim) * qs.h + (c % dim) * qs.d;
    bf16* dst = raw + row * channels + c;
    if constexpr (VEC == 8) *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
    else if constexpr (VEC == 2) *reinterpret_cast<unsigned*>(dst) = *reinterpret_cast<const unsigned*>(src);
    else *dst = *src;
}

template <bool CAUSAL, int VEC>
__global__ void temporal_key_conv_forward_kernel(
    bf16* packed, const bf16* raw, const bf16* weight, const bf16* initial,
    Strides qs, PrefixStrides ps, Region r, int64_t w0, int64_t w2) {
    int c = VEC * (blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= r.channels) return;
    int s = blockIdx.y, f0 = blockIdx.z * 8;
    float2 keys[8 + (CAUSAL ? 3 : 6)], w[4];
    #pragma unroll
    for (int tap = 0; tap < 4; ++tap) w[tap] = tap_weight<VEC>(weight, c, tap, w0, w2);
    #pragma unroll
    for (int i = 0; i < 8 + (CAUSAL ? 3 : 6); ++i) keys[i] = key_at<VEC>(raw, initial, ps, r, f0 + i - 3, s, c);
    #pragma unroll
    for (int o = 0; o < 8; ++o) {
        if (f0 + o >= r.frames) continue;
        float2 value = {0.f, 0.f};
        #pragma unroll
        for (int tap = 0; tap < 4; ++tap) {
            value.x += keys[o + tap].x * w[tap].x;
            if constexpr (VEC == 2) value.y += keys[o + tap].y * w[tap].y;
        }
        if constexpr (!CAUSAL) {
            #pragma unroll
            for (int tap = 0; tap < 3; ++tap) {
                value.x += keys[o + 6 - tap].x * w[tap].x;
                if constexpr (VEC == 2) value.y += keys[o + 6 - tap].y * w[tap].y;
            }
        }
        store_pair<VEC>(packed + qoffset(qs, r, token_idx(r, f0 + o, s), c), value);
    }
}

static inline bool is_paired(const Tensor& x) {
    return x.stride(4) == 1 && x.stride(3) == x.size(4) && x.size(4) % 2 == 0
           && x.stride(0) % 2 == 0 && x.stride(1) % 2 == 0 && x.stride(2) % 2 == 0 && x.storage_offset() % 2 == 0;
}

static inline Region make_memory_region(
    const Tensor& qkv, const Tensor& initial, const std::vector<Tensor>& orders,
    int sample, int mf, int ms, bool causal) {
    int frames = orders.empty() ? mf : static_cast<int>(orders[sample].numel());
    const int64_t* order = orders.empty() ? nullptr : orders[sample].data_ptr<int64_t>();
    return {sample, frames, ms, int(qkv.size(3) * qkv.size(4)), int(qkv.size(4)),
            causal ? int(initial.size(1)) : 0, int(qkv.size(1)), 0, order};
}

Tensor forward(Tensor qkv, Tensor weight, Tensor initial, std::vector<Tensor> orders,
               int mf, int ms, int tf, int ts, bool causal) {
    c10::cuda::CUDAGuard guard(qkv.device());
    auto out = qkv.clone(torch::MemoryFormat::Contiguous);
    auto raw = torch::empty({out.size(0), out.size(1), out.size(3), out.size(4)}, out.options());
    auto stream = at::cuda::getCurrentCUDAStream();
    int channels = static_cast<int>(out.size(3) * out.size(4));
    int rows = static_cast<int>(out.size(0) * out.size(1));
    bool vec8 = channels % 8 == 0 && out.size(4) % 8 == 0 && out.storage_offset() % 8 == 0
                && out.stride(0) % 8 == 0 && out.stride(1) % 8 == 0 && out.stride(2) % 8 == 0;
    auto copy = [&](auto vec) {
        constexpr int V = decltype(vec)::value;
        dim3 grid((channels + 256 * V - 1) / (256 * V), std::min(rows, 65535), (rows + 65534) / 65535);
        raw_key_copy_kernel<V><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const bf16*>(out.data_ptr()), reinterpret_cast<bf16*>(raw.data_ptr()),
            get_strides(out), int(out.size(0)), int(out.size(1)), channels, int(out.size(4)));
    };
    if (vec8) copy(std::integral_constant<int, 8>{});
    else if (is_paired(out)) copy(std::integral_constant<int, 2>{});
    else copy(std::integral_constant<int, 1>{});

    auto launch = [&](Region r, bool direction) {
        if (!r.frames) return;
        bool pair = is_paired(out) && is_paired(initial);
        auto typed = [&](auto ca, auto vec) {
            constexpr int V = decltype(vec)::value;
            dim3 grid((r.channels + 256 * V - 1) / (256 * V), r.spatial, (r.frames + 7) / 8);
            temporal_key_conv_forward_kernel<decltype(ca)::value, V><<<grid, 256, 0, stream>>>(
                reinterpret_cast<bf16*>(out.data_ptr()), reinterpret_cast<const bf16*>(raw.data_ptr()),
                reinterpret_cast<const bf16*>(weight.data_ptr()), reinterpret_cast<const bf16*>(initial.data_ptr()),
                get_strides(out), get_prefix_strides(initial), r, weight.stride(0), weight.stride(2));
        };
        if (direction) {
            if (pair) typed(std::true_type{}, std::integral_constant<int, 2>{});
            else typed(std::true_type{}, std::integral_constant<int, 1>{});
        } else {
            if (pair) typed(std::false_type{}, std::integral_constant<int, 2>{});
            else typed(std::false_type{}, std::integral_constant<int, 1>{});
        }
    };
    for (int b = 0; b < out.size(0); ++b) {
        if (mf) launch(make_memory_region(out, initial, orders, b, mf, ms, causal), causal);
        if (tf) launch({b, tf, ts, channels, int(out.size(4)), 0, int(out.size(1)), mf * ms, nullptr}, false);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("forward", &forward); }
