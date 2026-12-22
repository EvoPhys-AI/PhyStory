#ifndef FINE_ROUTER_STANDALONE
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDABlas.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#endif
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cub/block/block_reduce.cuh>
#include <cmath>
#include <cstdint>

template <int G>
__global__ void pool_qk_kernel(const __nv_bfloat16* q, const __nv_bfloat16* k,
    const bool* valid, __nv_bfloat16* qr, __nv_bfloat16* kr, bool* pooled_valid,
    int H, int N) {
    int row = blockIdx.x, group = blockIdx.y, d = threadIdx.x;
    int b = row / (H * N), h = (row / N) % H, n = row % N;
    constexpr int R = 64 / G;
    float sumq = 0.f, sumk = 0.f;
    int count = 0;
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        int token = group * R + r;
        if (valid[(int64_t(b) * N + n) * 64 + token]) {
            int64_t index = (int64_t(row) * 64 + token) * 128 + d;
            sumq += __bfloat162float(q[index]);
            sumk += __bfloat162float(k[index]);
            ++count;
        }
    }
    int64_t output = (int64_t(row) * G + group) * 128 + d;
    qr[output] = __float2bfloat16_rn(count ? __fdiv_rn(sumq, float(count)) : 0.f);
    kr[output] = __float2bfloat16_rn(count ? __fdiv_rn(sumk, float(count)) : 0.f);
    if (h == 0 && d == 0) pooled_valid[(int64_t(b) * N + n) * G + group] = count > 0;
}

struct Maximum {
    __device__ float operator()(float a, float b) const { return fmaxf(a, b); }
};

template <int G, int ITEMS>
__global__ void probability_mass(const float* scores, const bool* qvalid,
    const bool* kvalid, const int* qtypes, const int* ktypes, float* mass,
    int H, int Nq, int Nk, int first, int rows) {
    using Reduce = cub::BlockReduce<float, 256>;
    __shared__ typename Reduce::TempStorage reduction;
    __shared__ float maximum, inverse;
    int local = blockIdx.x, qr = first + local, bh = blockIdx.y, b = bh / H;
    int M = Nk * G;
    int64_t qmask = int64_t(b) * Nq * G + qr, kmask = int64_t(b) * M;
    int64_t row = (int64_t(bh) * rows + local) * M;
    int64_t out = (int64_t(bh) * rows + local) * Nk;
    if (!qvalid[qmask]) {
        for (int key = threadIdx.x; key < Nk; key += 256) mass[out + key] = 0.f;
        return;
    }
    bool memory = qtypes[int64_t(b) * Nq + qr / G] == 0;
    float values[ITEMS];
    uint64_t legal = 0;
    float local_maximum = -INFINITY;
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        int col = threadIdx.x + i * 256;
        bool allowed = col < M && kvalid[kmask + col]
            && !(memory && ktypes[int64_t(b) * Nk + col / G] == 1);
        values[i] = 0.f;
        if (allowed) {
            values[i] = scores[row + col] * 0.08838834764831844f;
            legal |= uint64_t(1) << i;
            local_maximum = fmaxf(local_maximum, values[i]);
        }
    }
    float reduced = Reduce(reduction).Reduce(local_maximum, Maximum());
    if (threadIdx.x == 0) maximum = reduced;
    __syncthreads();
    float local_sum = 0.f;
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        values[i] = (legal & (uint64_t(1) << i)) ? __expf(values[i] - maximum) : 0.f;
        local_sum += values[i];
    }
    float denominator = Reduce(reduction).Sum(local_sum);
    if (threadIdx.x == 0) inverse = denominator > 0.f ? 1.f / denominator : 0.f;
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
        float p = values[i] * inverse;
        #pragma unroll
        for (int step = G / 2; step; step >>= 1)
            p += __shfl_down_sync(0xffffffff, p, step, G);
        int col = threadIdx.x + i * 256;
        if (threadIdx.x % G == 0 && col < M) mass[out + col / G] = p;
    }
}

template <int G>
__global__ void pack_key_bits(const bool* valid, const int* types, uint32_t* bits, int N) {
    int col=blockIdx.x*256+threadIdx.x, b=blockIdx.y, view=blockIdx.z;
    int M=N*G, words=(M+31)/32;
    bool allowed=col<M && valid[int64_t(b)*M+col]
        && !(view==0 && types[int64_t(b)*N+col/G]==1);
    uint32_t word=__ballot_sync(0xffffffff,allowed);
    if(threadIdx.x%32==0 && col<M) bits[(int64_t(b)*2+view)*words+col/32]=word;
}

template <int G,int VECTORS>
__global__ void probability_mass_vectorized(const float* __restrict__ scores,
    const bool* __restrict__ qvalid, const int* __restrict__ qtypes,
    const uint32_t* __restrict__ bits, float* __restrict__ mass,
    int H,int Nq,int Nk,int first,int rows) {
    using Reduce=cub::BlockReduce<float,256>;
    __shared__ typename Reduce::TempStorage reduction;
    __shared__ uint32_t allowed_keys[VECTORS*32];
    __shared__ float maximum,inverse;
    int local=blockIdx.x,qr=first+local,bh=blockIdx.y,b=bh/H,M=Nk*G,words=(M+31)/32;
    int64_t row=(int64_t(bh)*rows+local)*M,out=(int64_t(bh)*rows+local)*Nk;
    if(!qvalid[int64_t(b)*Nq*G+qr]) {
        for(int key=threadIdx.x;key<Nk;key+=256) mass[out+key]=0.f;
        return;
    }
    int view=qtypes[int64_t(b)*Nq+qr/G]==0 ? 0 : 1;
    for(int word=threadIdx.x;word<words;word+=256)
        allowed_keys[word]=bits[(int64_t(b)*2+view)*words+word];
    __syncthreads();
    float4 values[VECTORS];
    // Issue independent vector loads before consuming any score.
    #pragma unroll
    for(int i=0;i<VECTORS;++i) {
        int col=threadIdx.x*4+i*1024;
        float4 value=make_float4(0.f,0.f,0.f,0.f);
        if(col+3<M && M%4==0) value=__ldg(reinterpret_cast<const float4*>(scores+row+col));
        else {
            if(col<M) value.x=scores[row+col];
            if(col+1<M) value.y=scores[row+col+1];
            if(col+2<M) value.z=scores[row+col+2];
            if(col+3<M) value.w=scores[row+col+3];
        }
        values[i]=value;
    }
    float local_max=-INFINITY;
    #pragma unroll
    for(int i=0;i<VECTORS;++i) {
        int col=threadIdx.x*4+i*1024;
        uint32_t legal=col<M ? (allowed_keys[col/32]>>(col%32))&15 : 0;
        float4 value=values[i];
        value.x=(legal&1)?value.x*0.08838834764831844f:-INFINITY;
        value.y=(legal&2)?value.y*0.08838834764831844f:-INFINITY;
        value.z=(legal&4)?value.z*0.08838834764831844f:-INFINITY;
        value.w=(legal&8)?value.w*0.08838834764831844f:-INFINITY;
        local_max=fmaxf(local_max,fmaxf(fmaxf(value.x,value.y),fmaxf(value.z,value.w)));
        values[i]=value;
    }
    float reduced=Reduce(reduction).Reduce(local_max,Maximum());
    if(threadIdx.x==0) maximum=reduced;
    __syncthreads();
    if(maximum==-INFINITY) {
        for(int key=threadIdx.x;key<Nk;key+=256) mass[out+key]=0.f;
        return;
    }
    float local_sum=0.f;
    #pragma unroll
    for(int i=0;i<VECTORS;++i) {
        float4 value=values[i];
        value.x=__expf(value.x-maximum);value.y=__expf(value.y-maximum);
        value.z=__expf(value.z-maximum);value.w=__expf(value.w-maximum);
        local_sum+=(value.x+value.y)+(value.z+value.w);
        values[i]=value;
    }
    float denominator=Reduce(reduction).Sum(local_sum);
    if(threadIdx.x==0) inverse=1.f/denominator;
    __syncthreads();
    #pragma unroll
    for(int i=0;i<VECTORS;++i) {
        int col=threadIdx.x*4+i*1024;
        float4 value=values[i];
        if constexpr(G==2) {
            if(col<M) mass[out+col/2]=(value.x+value.y)*inverse;
            if(col+2<M) mass[out+col/2+1]=(value.z+value.w)*inverse;
        } else {
            float p=(value.x+value.y)+(value.z+value.w);
            if constexpr(G==8) p+=__shfl_down_sync(0xffffffff,p,1,2);
            if(col<M && threadIdx.x%(G/4)==0) mass[out+col/G]=p*inverse;
        }
    }
}

template <int G>
__global__ void aggregate_mass(const float* mass, const bool* qvalid,
    const bool* kvalid, const int* qtypes, const int* ktypes, float* output,
    int H, int Nq, int Nk, int first, int rows) {
    int edge = blockIdx.x * 128 + threadIdx.x, bh = blockIdx.y, b = bh / H;
    if (edge >= (rows / G) * Nk) return;
    int localq = edge / Nk, qb = first / G + localq, kb = edge % Nk;
    int qc = 0, kc = 0;
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        qc += qvalid[(int64_t(b) * Nq + qb) * G + g];
        kc += kvalid[(int64_t(b) * Nk + kb) * G + g];
    }
    bool visible = !(qtypes[int64_t(b) * Nq + qb] == 0 && ktypes[int64_t(b) * Nk + kb] == 1);
    float value = -INFINITY;
    if (visible && qc && kc) {
        value = 0.f;
        #pragma unroll
        for (int g = 0; g < G; ++g)
            value += mass[(int64_t(bh) * rows + localq * G + g) * Nk + kb];
        value /= float(qc * kc);
    }
    output[(int64_t(bh) * Nq + qb) * Nk + kb] = value;
}

#ifndef FINE_ROUTER_STANDALONE
template <int G>
void launch_reduce(torch::Tensor scores, torch::Tensor mass, torch::Tensor output,
    torch::Tensor qvalid, torch::Tensor kvalid, torch::Tensor qtypes, torch::Tensor ktypes,
    torch::Tensor bits, bool vectorized,
    int H, int Nq, int Nk, int first, int rows, cudaStream_t stream) {
    int BH = scores.size(0), M = Nk * G;
    if(vectorized) {
        #define VECTOR(V) probability_mass_vectorized<G,V><<<dim3(rows,BH),256,0,stream>>>(scores.data_ptr<float>(),qvalid.data_ptr<bool>(),qtypes.data_ptr<int>(),reinterpret_cast<const uint32_t*>(bits.data_ptr<int>()),mass.data_ptr<float>(),H,Nq,Nk,first,rows)
        if(M<=1024) { VECTOR(1); }
        else if(M<=2048) { VECTOR(2); }
        else if(M<=4096) { VECTOR(4); }
        else if(M<=8192) { VECTOR(8); }
        else { VECTOR(16); }
        #undef VECTOR
    } else {
    #define LAUNCH(I) probability_mass<G,I><<<dim3(rows,BH),256,0,stream>>>(scores.data_ptr<float>(),qvalid.data_ptr<bool>(),kvalid.data_ptr<bool>(),qtypes.data_ptr<int>(),ktypes.data_ptr<int>(),mass.data_ptr<float>(),H,Nq,Nk,first,rows)
    if (M <= 256) { LAUNCH(1); }
    else if (M <= 512) { LAUNCH(2); }
    else if (M <= 1024) { LAUNCH(4); }
    else if (M <= 2048) { LAUNCH(8); }
    else if (M <= 4096) { LAUNCH(16); }
    else if (M <= 8192) { LAUNCH(32); }
    else { LAUNCH(64); }
    #undef LAUNCH
    }
    aggregate_mass<G><<<dim3((rows / G * Nk + 127) / 128,BH),128,0,stream>>>(
        mass.data_ptr<float>(), qvalid.data_ptr<bool>(), kvalid.data_ptr<bool>(),
        qtypes.data_ptr<int>(), ktypes.data_ptr<int>(), output.data_ptr<float>(),
        H,Nq,Nk,first,rows);
}

std::vector<torch::Tensor> pool(torch::Tensor q, torch::Tensor k, torch::Tensor valid, int G) {
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kBFloat16 && q.dim() == 5
        && q.size(3) == 64 && q.size(4) == 128 && q.is_contiguous(), "Fine router Q must be BF16 [B,H,N,64,128]");
    TORCH_CHECK(k.sizes() == q.sizes() && k.is_contiguous() && k.scalar_type() == q.scalar_type(), "Fine router K must match Q");
    TORCH_CHECK(G == 2 || G == 4 || G == 8, "Fine router pool supports G2/G4/G8");
    c10::cuda::CUDAGuard guard(q.device());
    int B=q.size(0), H=q.size(1), N=q.size(2);
    auto qr=torch::empty({B,H,N,G,128},q.options()), kr=torch::empty_like(qr);
    auto vp=torch::empty({B,N,G},valid.options());
    auto stream=at::cuda::getCurrentCUDAStream();
    #define POOL(GROUPS) pool_qk_kernel<GROUPS><<<dim3(B*H*N,GROUPS),128,0,stream>>>(reinterpret_cast<const __nv_bfloat16*>(q.data_ptr()),reinterpret_cast<const __nv_bfloat16*>(k.data_ptr()),valid.data_ptr<bool>(),reinterpret_cast<__nv_bfloat16*>(qr.data_ptr()),reinterpret_cast<__nv_bfloat16*>(kr.data_ptr()),vp.data_ptr<bool>(),H,N)
    switch(G) { case 2: POOL(2); break; case 4: POOL(4); break; case 8: POOL(8); break; }
    #undef POOL
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {qr,kr,vp};
}

torch::Tensor scores(torch::Tensor q, torch::Tensor k, torch::Tensor qvalid,
    torch::Tensor kvalid, torch::Tensor qtypes, torch::Tensor ktypes, int chunk, bool vectorized) {
    TORCH_CHECK(q.is_cuda() && q.scalar_type()==at::kBFloat16 && q.dim()==5 && q.size(4)==128 && q.is_contiguous(), "Fine router requires BF16 [B,H,N,G,128]");
    int B=q.size(0), H=q.size(1), Nq=q.size(2), Nk=k.size(2), G=q.size(3), M=Nk*G;
    TORCH_CHECK(k.is_contiguous() && k.scalar_type()==q.scalar_type() && k.size(0)==B && k.size(1)==H && k.size(3)==G && k.size(4)==128, "Fine router Q/K shapes must agree");
    TORCH_CHECK((G==2 || G==4 || G==8) && M<=16384 && chunk>0 && chunk%G==0, "Fine router requires G2/4/8, NG<=16384 and aligned query chunks");
    c10::cuda::CUDAGuard guard(q.device());
    int capacity=std::min(chunk,Nq*G), BH=B*H;
    auto out=torch::empty({B,H,Nq,Nk},q.options().dtype(at::kFloat));
    auto work=torch::empty({BH,capacity,M},out.options());
    auto mass=torch::empty({BH,capacity,Nk},out.options());
    auto bits=torch::empty({B,2,(M+31)/32},ktypes.options());
    auto handle=at::cuda::getCurrentCUDABlasHandle();
    auto stream=at::cuda::getCurrentCUDAStream();
    if(vectorized) {
        #define PACK(GROUPS) pack_key_bits<GROUPS><<<dim3((M+255)/256,B,2),256,0,stream>>>(kvalid.data_ptr<bool>(),ktypes.data_ptr<int>(),reinterpret_cast<uint32_t*>(bits.data_ptr<int>()),Nk)
        switch(G) { case 2: PACK(2); break; case 4: PACK(4); break; case 8: PACK(8); break; }
        #undef PACK
    }
    float alpha=1.f,beta=0.f;
    for(int first=0;first<Nq*G;first+=capacity) {
        int rows=std::min(capacity,Nq*G-first);
        auto status=cublasGemmStridedBatchedEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,M,rows,128,
            &alpha,k.data_ptr(),CUDA_R_16BF,128,int64_t(M)*128,
            reinterpret_cast<const __nv_bfloat16*>(q.data_ptr())+int64_t(first)*128,
            CUDA_R_16BF,128,int64_t(Nq)*G*128,&beta,work.data_ptr(),CUDA_R_32F,M,
            int64_t(rows)*M,BH,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT);
        TORCH_CHECK(status==CUBLAS_STATUS_SUCCESS,"Fine router cuBLAS GEMM failed: ",int(status));
        #define REDUCE(GROUPS) launch_reduce<GROUPS>(work,mass,out,qvalid,kvalid,qtypes,ktypes,bits,vectorized,H,Nq,Nk,first,rows,stream)
        switch(G) { case 2: REDUCE(2); break; case 4: REDUCE(4); break; case 8: REDUCE(8); break; }
        #undef REDUCE
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
    m.def("pool",&pool);
    m.def("scores",&scores);
}
#endif
