#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>

namespace {
union Pair {
    unsigned int bits;
    __nv_bfloat162 bf16;
};

template<bool Conjugate>
__global__ void rope_cast_rotate(
    const uint4* __restrict__ input, const float2* __restrict__ freqs,
    uint4* __restrict__ output, int vectors, int sequence_length, bool broadcast) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= vectors) return;
    const int row = index / 384;
    const int freq_row = broadcast ? row % sequence_length : row;
    const int freq_base = freq_row * 64 + (index % 16) * 4;
    const uint4 packed = input[index];
    unsigned int source[4] = {packed.x, packed.y, packed.z, packed.w};
    unsigned int rotated[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        Pair pair;
        pair.bits = source[j];
        const float2 value = __bfloat1622float2(pair.bf16);
        float2 phase = freqs[freq_base + j];
        if constexpr (Conjugate) phase.y = -phase.y;
        // Match the installed ATen complex multiply's FMUL + FFMA sequence.
        const float real = __fmaf_rn(value.x, phase.x, -__fmul_rn(value.y, phase.y));
        const float imag = __fmaf_rn(value.y, phase.x, __fmul_rn(value.x, phase.y));
        pair.bf16 = __floats2bfloat162_rn(real, imag);
        rotated[j] = pair.bits;
    }
    output[index] = make_uint4(rotated[0], rotated[1], rotated[2], rotated[3]);
}
}

at::Tensor rope_rotate(at::Tensor input, at::Tensor freqs, bool conjugate) {
    TORCH_CHECK(input.is_cuda() && input.scalar_type() == at::kBFloat16
                && input.is_contiguous() && input.dim() == 3 && input.size(2) == 3072,
                "RoPE requires contiguous CUDA BF16 [B,N,3072]");
    TORCH_CHECK(freqs.device() == input.device() && freqs.scalar_type() == at::kComplexFloat
                && freqs.is_contiguous() && freqs.dim() == 3 && freqs.size(2) == 64
                && freqs.size(1) == input.size(1)
                && (freqs.size(0) == 1 || freqs.size(0) == input.size(0)),
                "RoPE requires contiguous complex64 frequencies [1 or B,N,64]");
    c10::cuda::CUDAGuard guard(input.device());
    auto output = at::empty_like(input);
    const int vectors = input.numel() / 8;
    const int blocks = (vectors + 255) / 256;
    if (vectors == 0) return output;
    const auto stream = at::cuda::getCurrentCUDAStream();
    const uint4* x = reinterpret_cast<const uint4*>(input.data_ptr());
    const float2* f = reinterpret_cast<const float2*>(freqs.data_ptr());
    uint4* y = reinterpret_cast<uint4*>(output.data_ptr());
    if (conjugate) {
        rope_cast_rotate<true><<<blocks,256,0,stream>>>(
            x,f,y,vectors,input.size(1),freqs.size(0)==1);
    } else {
        rope_cast_rotate<false><<<blocks,256,0,stream>>>(
            x,f,y,vectors,input.size(1),freqs.size(0)==1);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
