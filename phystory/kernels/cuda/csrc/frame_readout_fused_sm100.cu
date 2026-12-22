#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cute/tensor.hpp>
#include <cute/arch/mma_sm100_desc.hpp>
#include <cute/atom/mma_traits_sm100.hpp>

using namespace cute;
using T = torch::Tensor;
using BF = cutlass::bfloat16_t;
constexpr int D = 128, THREADS = 128, SHARED = 2 * D * D * sizeof(BF);
using Matrix = decltype(tile_to_shape(UMMA::Layout_K_SW128_Atom<BF>{}, Shape<_128, _128>{}));
using Transpose = Layout<Shape<_128, _128>, Stride<_128, _1>>;

__device__ void copy16(void* dst, const void* src) {
    unsigned addr = unsigned(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(addr), "l"(src) : "memory");
}

__device__ void mma(uint32_t out, uint64_t a, uint64_t b, uint32_t desc, int accumulate) {
    asm volatile("{ .reg .pred p; setp.ne.b32 p, %4, 0;"
        "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, {%5,%5,%5,%5}, p; }"
        :: "r"(out), "l"(a), "l"(b), "r"(desc), "r"(accumulate), "r"(0) : "memory");
}

__device__ void load16(uint32_t addr, float* v) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
        : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]),
          "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7]),
          "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]),
          "=f"(v[12]), "=f"(v[13]), "=f"(v[14]), "=f"(v[15])
        : "r"(addr) : "memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

// One fixed algorithm per frame; total prefix length only selects addresses.
__global__ __launch_bounds__(THREADS) void frame_readout(
    const BF* q, const BF* history, float* out, int frames, int spatial, int heads,
    int64_t q_head_stride, int64_t q_frame_stride,
    int64_t h_head_stride, int64_t h_frame_stride) {
    int state = blockIdx.x, bh = state / frames, frame = state % frames, tid = threadIdx.x;
    int batch = bh / heads, head = bh % heads, tokens = frames * spatial;
    extern __shared__ __align__(128) unsigned char bytes[];
    BF* base = reinterpret_cast<BF*>(bytes);
    auto sq = make_tensor(make_smem_ptr(base), Matrix{});
    auto sh = make_tensor(make_smem_ptr(base + D * D), Matrix{});
    auto ht = make_tensor(sh.data(), composition(sh.layout(), Transpose{}));
    __shared__ uint32_t tmem;
    __shared__ __align__(8) uint64_t barrier;
    unsigned bar = unsigned(__cvta_generic_to_shared(&barrier));
    if (tid == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(bar) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (tid < 32) {
        unsigned addr = unsigned(__cvta_generic_to_shared(&tmem));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],128;"
                     :: "r"(addr) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }
    for (int i = tid * 8; i < D * D; i += THREADS * 8) {
        int row = i / D, column = i % D;
        if (row < spatial)
            copy16(&sq(row, column), q + bh * q_head_stride + frame * q_frame_stride + i);
        else
            *reinterpret_cast<uint4*>(&sq(row, column)) = make_uint4(0, 0, 0, 0);
        copy16(&sh(row, column), history + bh * h_head_stride + frame * h_frame_stride + i);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    const uint32_t desc = uint32_t(UMMA::make_instr_desc<BF, BF, float, D, D,
                                  UMMA::Major::K, UMMA::Major::MN>());
    if (tid == 0) {
        #pragma unroll
        for (int k = 0; k < D / 16; ++k) {
            auto a = local_tile(sq, Shape<_128, _16>{}, make_coord(0, k));
            auto b = local_tile(ht, Shape<_128, _16>{}, make_coord(0, k));
            mma(tmem, UMMA::make_umma_desc<UMMA::Major::K>(a),
                UMMA::make_umma_desc<UMMA::Major::MN>(b), desc, k != 0);
        }
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                     :: "r"(bar) : "memory");
    }
    asm volatile("{ .reg .pred p; wait_loop: mbarrier.try_wait.parity.shared::cta.b64 p,[%0],0;"
                 " @!p bra wait_loop; }" :: "r"(bar) : "memory");
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    #pragma unroll
    for (int column = 0; column < D; column += 16) {
        float values[16];
        load16(tmem + column + ((tid / 32 * 32) << 16), values);
        if (tid < spatial) {
            int64_t dst = ((int64_t(batch) * tokens + frame * spatial + tid) * heads + head) * D + column;
            #pragma unroll
            for (int j = 0; j < 16; j += 4) {
                // Preserve the native GEMM's BF16 output rounding before FP32.
                float4 packed = make_float4(float(BF(values[j])), float(BF(values[j+1])),
                                             float(BF(values[j+2])), float(BF(values[j+3])));
                *reinterpret_cast<float4*>(out + dst + j) = packed;
            }
        }
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    if (tid < 32)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,128;"
                     :: "r"(tmem) : "memory");
}

T readout_entry(T q, T history, int heads) {
    TORCH_CHECK(q.is_cuda() && q.scalar_type() == at::kBFloat16 && q.dim() == 4 && q.size(3) == D);
    TORCH_CHECK(history.device() == q.device() && history.scalar_type() == at::kBFloat16
        && history.dim() == 4 && history.size(0) == q.size(0) && history.size(1) == q.size(1)
        && history.size(2) == D && history.size(3) == D);
    TORCH_CHECK(heads > 0 && q.size(0) % heads == 0 && q.size(1) > 0 && q.size(2) > 0 && q.size(2) <= D);
    TORCH_CHECK(q.stride(3) == 1 && q.stride(2) == D && history.stride(3) == 1 && history.stride(2) == D);
    c10::cuda::CUDAGuard guard(q.device());
    auto out = torch::empty({q.size(0) / heads, q.size(1) * q.size(2), heads, D}, q.options().dtype(at::kFloat));
    C10_CUDA_CHECK(cudaFuncSetAttribute(frame_readout, cudaFuncAttributeMaxDynamicSharedMemorySize, SHARED));
    frame_readout<<<q.size(0) * q.size(1), THREADS, SHARED, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const BF*>(q.data_ptr()), reinterpret_cast<const BF*>(history.data_ptr()),
        out.data_ptr<float>(), q.size(1), q.size(2), heads, q.stride(0), q.stride(1),
        history.stride(0), history.stride(1));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("forward", &readout_entry); }
