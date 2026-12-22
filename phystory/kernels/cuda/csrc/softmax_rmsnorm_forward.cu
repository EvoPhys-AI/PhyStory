#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>

namespace {
union BFloatPair {
    unsigned int bits;
    __nv_bfloat162 values;
};

__global__ void rms_forward_original_tree(
    const uint2* __restrict__ input, uint2* __restrict__ output,
    float* __restrict__ rstd, int rows, float eps) {
    constexpr int vectors = 3072 / 4;
    const int lane = threadIdx.x;
    const int row = blockIdx.x * 16 + threadIdx.y;
    if (row >= rows) return;
    const int base = row * vectors;
    float v0=0.f, v1=0.f, v2=0.f, v3=0.f;
    // Match ATen Reduce.cuh inputvec4: four independent accumulators.
    #pragma unroll 1
    for (int index=lane; index<vectors; index+=32) {
        const uint2 packed=input[base+index];
        BFloatPair p0,p1;
        p0.bits=packed.x; p1.bits=packed.y;
        const float2 a=__bfloat1622float2(p0.values);
        const float2 b=__bfloat1622float2(p1.values);
        v0=__fadd_rn(v0,__fmul_rn(a.x,a.x));
        v1=__fadd_rn(v1,__fmul_rn(a.y,a.y));
        v2=__fadd_rn(v2,__fmul_rn(b.x,b.x));
        v3=__fadd_rn(v3,__fmul_rn(b.y,b.y));
    }
    float sum=__fadd_rn(__fadd_rn(__fadd_rn(v0,v1),v2),v3);
    #pragma unroll
    for (int offset=16; offset>0; offset>>=1) {
        sum=__fadd_rn(sum,__shfl_down_sync(0xffffffff,sum,offset));
    }
    const float mean=__fmul_rn(__shfl_sync(0xffffffff,sum,0),1.0f/3072.0f);
    const float inverse=rsqrtf(__fadd_rn(mean,eps));
    if (lane==0) rstd[row]=inverse;
    // Reload BF16 instead of retaining96values/thread or materializing FP32.
    #pragma unroll 1
    for (int index=lane; index<vectors; index+=32) {
        const uint2 packed=input[base+index];
        BFloatPair p0,p1;
        p0.bits=packed.x; p1.bits=packed.y;
        const float2 a=__bfloat1622float2(p0.values);
        const float2 b=__bfloat1622float2(p1.values);
        p0.values=__floats2bfloat162_rn(__fmul_rn(a.x,inverse),__fmul_rn(a.y,inverse));
        p1.values=__floats2bfloat162_rn(__fmul_rn(b.x,inverse),__fmul_rn(b.y,inverse));
        output[base+index]=make_uint2(p0.bits,p1.bits);
    }
}
}

std::vector<at::Tensor> softmax_rmsnorm_forward(at::Tensor x, double eps) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type()==at::kBFloat16 && x.is_contiguous()
                && reinterpret_cast<uintptr_t>(x.data_ptr())%8==0,
                "Contiguous8-byte-aligned BF16 CUDA input required");
    TORCH_CHECK(x.dim()==3 && x.size(-1)==3072 && x.numel()/3072>=16,
                "Expected[B,N,3072] with at least16rows for original warp reduction");
    c10::cuda::CUDAGuard guard(x.device());
    auto output=at::empty_like(x);
    auto shape=x.sizes().vec(); shape.back()=1;
    auto rstd=at::empty(shape,x.options().dtype(at::kFloat));
    const int rows=x.numel()/3072;
    rms_forward_original_tree<<<(rows+15)/16,dim3(32,16),0,at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const uint2*>(x.data_ptr()),reinterpret_cast<uint2*>(output.data_ptr()),
        rstd.data_ptr<float>(),rows,static_cast<float>(eps));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {output,rstd};
}
