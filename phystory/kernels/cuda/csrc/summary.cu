#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cute/tensor.hpp>
#include <cute/arch/mma_sm100_desc.hpp>
#include <cute/atom/mma_traits_sm100.hpp>
#include <cuda.h>

using namespace cute;
using T = torch::Tensor;
using BF = cutlass::bfloat16_t;
constexpr int D=128, THREADS=256;
using Matrix = decltype(tile_to_shape(UMMA::Layout_K_SW128_Atom<BF>{}, Shape<_128,_128>{}));
using Transpose = Layout<Shape<_128,_128>,Stride<_128,_1>>;

__device__ void load_tile(void* dst, const CUtensorMap* map, unsigned barrier, int column, int frame) {
    unsigned addr=unsigned(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0],[%1,{%3,0,%4}],[%2];"
                 ::"r"(addr),"l"(map),"r"(barrier),"r"(column),"r"(frame):"memory");
}

__device__ void wait_barrier(unsigned barrier) {
    asm volatile("{ .reg .pred p; wait_loop: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],0; @!p bra wait_loop; }"
                 ::"r"(barrier):"memory");
}

__device__ void mma(uint32_t output, uint64_t a, uint64_t b, uint32_t descriptor, int accumulate) {
    asm volatile("{ .reg .pred p; setp.ne.b32 p,%4,0; "
                 "tcgen05.mma.cta_group::1.kind::f16 [%0],%1,%2,%3,{%5,%5,%5,%5},p; }"
                 ::"r"(output),"l"(a),"l"(b),"r"(descriptor),"r"(accumulate),"r"(0):"memory");
}

__device__ void load_tmem(uint32_t addr, float* v) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},[%16];"
        :"=f"(v[0]),"=f"(v[1]),"=f"(v[2]),"=f"(v[3]),"=f"(v[4]),"=f"(v[5]),"=f"(v[6]),"=f"(v[7]),
         "=f"(v[8]),"=f"(v[9]),"=f"(v[10]),"=f"(v[11]),"=f"(v[12]),"=f"(v[13]),"=f"(v[14]),"=f"(v[15])
        :"r"(addr):"memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;":::"memory");
}

__global__ __launch_bounds__(THREADS,2) void summary_forward(
        const BF* beta, BF* correction, BF* additive, int spatial,
        const __grid_constant__ CUtensorMap key_map, const __grid_constant__ CUtensorMap value_map) {
    extern __shared__ __align__(1024) unsigned char bytes[];
    BF* base=reinterpret_cast<BF*>(bytes);
    auto sk=make_tensor(make_smem_ptr(base),Matrix{});
    auto sv=make_tensor(make_smem_ptr(base+D*D),Matrix{});
    auto sb=make_tensor(make_smem_ptr(base+2*D*D),Matrix{});
    auto kt=make_tensor(sk.data(),composition(sk.layout(),Transpose{}));
    auto vt=make_tensor(sv.data(),composition(sv.layout(),Transpose{}));
    auto bt=make_tensor(sb.data(),composition(sb.layout(),Transpose{}));
    __shared__ uint32_t tmem;
    __shared__ __align__(8) uint64_t loaded, computed;
    unsigned lb=unsigned(__cvta_generic_to_shared(&loaded));
    unsigned cb=unsigned(__cvta_generic_to_shared(&computed));
    int tid=threadIdx.x, frame=blockIdx.x;
    if(tid==0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0],1;"::"r"(lb):"memory");
        asm volatile("mbarrier.init.shared::cta.b64 [%0],1;"::"r"(cb):"memory");
        asm volatile("fence.mbarrier_init.release.cluster;":::"memory");
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _,[%0],%1;"
                     ::"r"(lb),"r"(unsigned(2*D*D*sizeof(BF))):"memory");
        load_tile(base,&key_map,lb,0,frame);
        load_tile(base+D*64,&key_map,lb,64,frame);
        load_tile(base+D*D,&value_map,lb,0,frame);
        load_tile(base+D*D+D*64,&value_map,lb,64,frame);
    }
    if(tid<32) {
        unsigned address=unsigned(__cvta_generic_to_shared(&tmem));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],256;"::"r"(address):"memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;":::"memory");
    }
    __syncthreads();
    wait_barrier(lb);
    #pragma unroll
    for(int chunk=0;chunk<8;++chunk) {
        int row=chunk*16+tid/16, col=(tid%16)*8;
        float scale=row<spatial?float(beta[int64_t(frame)*spatial+row]):0.f;
        uint4 key=*reinterpret_cast<const uint4*>(&sk(row,col));
        uint4 value=*reinterpret_cast<const uint4*>(&sv(row,col));
        uint4 bk,bv;
        #pragma unroll
        for(int j=0;j<8;++j) {
            reinterpret_cast<BF*>(&bk)[j]=BF(scale*float(reinterpret_cast<const BF*>(&key)[j]));
            reinterpret_cast<BF*>(&bv)[j]=BF(scale*float(reinterpret_cast<const BF*>(&value)[j]));
        }
        *reinterpret_cast<uint4*>(&sb(row,col))=bk;
        *reinterpret_cast<uint4*>(&sv(row,col))=bv;
    }
    asm volatile("fence.proxy.async.shared::cta;":::"memory");
    __syncthreads();
    constexpr auto major=UMMA::Major::MN;
    const uint32_t desc=uint32_t(UMMA::make_instr_desc<BF,BF,float,D,D,major,major>());
    if(tid==0) {
        #pragma unroll
        for(int index=0;index<8;++index) {
            if(index<((spatial+63)/64)*4) {
                auto a=local_tile(kt,Shape<_128,_16>{},make_coord(0,index));
                auto b=local_tile(bt,Shape<_128,_16>{},make_coord(0,index));
                auto v=local_tile(vt,Shape<_128,_16>{},make_coord(0,index));
                mma(tmem,UMMA::make_umma_desc<major>(a),UMMA::make_umma_desc<major>(b),desc,index!=0);
                mma(tmem+D,UMMA::make_umma_desc<major>(a),UMMA::make_umma_desc<major>(v),desc,index!=0);
            }
        }
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"::"r"(cb):"memory");
    }
    wait_barrier(cb);
    asm volatile("tcgen05.fence::after_thread_sync;":::"memory");
    if(tid<D) {
        #pragma unroll
        for(int col=0;col<D;col+=16) {
            float gram[16], update[16];
            load_tmem(tmem+col+((tid/32*32)<<16),gram);
            load_tmem(tmem+D+col+((tid/32*32)<<16),update);
            #pragma unroll
            for(int j=0;j<16;j+=8) {
                uint4 cc,aa;
                #pragma unroll
                for(int l=0;l<8;++l) {
                    reinterpret_cast<BF*>(&cc)[l]=BF(-gram[j+l]);
                    reinterpret_cast<BF*>(&aa)[l]=BF(update[j+l]);
                }
                int64_t pos=(int64_t(frame)*D+tid)*D+col+j;
                *reinterpret_cast<uint4*>(correction+pos)=cc;
                *reinterpret_cast<uint4*>(additive+pos)=aa;
            }
        }
    }
    asm volatile("tcgen05.fence::before_thread_sync;":::"memory");
    __syncthreads();
    if(tid<32)asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,256;"::"r"(tmem):"memory");
}

CUtensorMap tensor_map(T x) {
    CUtensorMap map;
    uint64_t s=x.size(2), states=x.size(0)*x.size(1);
    uint64_t dims[3]={D,s,states}, strides[2]={D*sizeof(BF),s*D*sizeof(BF)};
    uint32_t box[3]={64,D,1}, step[3]={1,1,1};
    auto status=cuTensorMapEncodeTiled(&map,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,x.data_ptr(),dims,strides,box,step,
        CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_NONE,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(status==CUDA_SUCCESS,"FlowDelta summary TMA descriptor failed: ",int(status));
    return map;
}

std::vector<T> summary_forward_entry(T k, T v, T beta) {
    TORCH_CHECK(k.is_cuda()&&k.scalar_type()==at::kBFloat16&&k.is_contiguous()&&k.dim()==4&&k.size(3)==D);
    TORCH_CHECK(v.sizes()==k.sizes()&&v.scalar_type()==at::kBFloat16&&v.is_contiguous()&&v.device()==k.device());
    TORCH_CHECK(beta.scalar_type()==at::kBFloat16&&beta.is_contiguous()&&beta.device()==k.device());
    TORCH_CHECK(beta.numel()==k.numel()/D&&k.size(2)>0&&k.size(2)<=D);
    c10::cuda::CUDAGuard guard(k.device());
    auto c=torch::empty({k.size(0),k.size(1),D,D},k.options());
    auto a=torch::empty_like(c);
    constexpr int shared=3*D*D*sizeof(BF);
    C10_CUDA_CHECK(cudaFuncSetAttribute(summary_forward,cudaFuncAttributeMaxDynamicSharedMemorySize,shared));
    summary_forward<<<k.size(0)*k.size(1),THREADS,shared,at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const BF*>(beta.data_ptr()),reinterpret_cast<BF*>(c.data_ptr()),
        reinterpret_cast<BF*>(a.data_ptr()),k.size(2),tensor_map(k),tensor_map(v));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {c,a};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) { m.def("forward",&summary_forward_entry); }
