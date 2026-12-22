// SM103 P4-D forward: N/T/R/P share three tiles; Ce and U share the P operand.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cute/tensor.hpp>
#include <cute/arch/mma_sm100_desc.hpp>
#include <cute/atom/mma_traits_sm100.hpp>

using namespace cute;
using TorchTensor = torch::Tensor;
using Low = cutlass::bfloat16_t;
constexpr int D = 128, THREADS = 256, COLUMNS = D / (THREADS / D);
constexpr int SHARED = 3 * D * D * sizeof(Low);
constexpr float A1 = 0.49996419543247855f, A2 = 0.16606849104245758f;
constexpr float A3 = 0.039566397011471049f, A4 = 0.0055802728230956505f;
using Matrix = decltype(tile_to_shape(UMMA::Layout_K_SW128_Atom<Low>{}, Shape<_128,_128>{}));
using Transpose = Layout<Shape<_128,_128>, Stride<_128,_1>>;

__device__ __forceinline__ float generator_value(unsigned packed, int half,
                                                  const float* gate, int row, int col) {
    float value = __bfloat162float(__ushort_as_bfloat16(static_cast<unsigned short>(packed >> (16*half))));
    return value * gate[col] + (row == col ? gate[col] - 1.f : 0.f);
}

__device__ __forceinline__ void copy16(void* dst, const void* src) {
    unsigned address = unsigned(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(address), "l"(src) : "memory");
}

__device__ __forceinline__ void store_bf16x16(Low* dst, uint4 lo, uint4 hi) {
    asm volatile("st.global.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
        :: "l"(dst), "r"(lo.x), "r"(lo.y), "r"(lo.z), "r"(lo.w),
           "r"(hi.x), "r"(hi.y), "r"(hi.z), "r"(hi.w) : "memory");
}

__device__ __forceinline__ void mma(uint32_t out, uint64_t a, uint64_t b,
                                     uint32_t desc, int accumulate) {
    asm volatile("{ .reg .pred p; setp.ne.b32 p, %4, 0;"
        "tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, {%5,%5,%5,%5}, p; }"
        :: "r"(out), "l"(a), "l"(b), "r"(desc), "r"(accumulate), "r"(0) : "memory");
}

__device__ __forceinline__ void load_tmem(uint32_t address, float* values) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
        : "=f"(values[0]), "=f"(values[1]), "=f"(values[2]), "=f"(values[3]),
          "=f"(values[4]), "=f"(values[5]), "=f"(values[6]), "=f"(values[7]),
          "=f"(values[8]), "=f"(values[9]), "=f"(values[10]), "=f"(values[11]),
          "=f"(values[12]), "=f"(values[13]), "=f"(values[14]), "=f"(values[15])
        : "r"(address) : "memory");
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

template<bool PAIR = false>
__device__ __forceinline__ void matrix_product(Low* left, Low* right, Low* other,
                                        uint32_t out, unsigned barrier, int phase) {
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) {
        auto a = make_tensor(make_smem_ptr(left), Matrix{});
        auto b0 = make_tensor(make_smem_ptr(right), Matrix{});
        auto b = make_tensor(b0.data(), composition(b0.layout(), Transpose{}));
        auto c0 = make_tensor(make_smem_ptr(other), Matrix{});
        auto c = make_tensor(c0.data(), composition(c0.layout(), Transpose{}));
        constexpr auto major = UMMA::Major::MN;
        const uint32_t desc = uint32_t(UMMA::make_instr_desc<Low, Low, float,
            D, D, UMMA::Major::K, major>());
        #pragma unroll
        for (int k = 0; k < D / 16; ++k) {
            auto aa = local_tile(a, Shape<_128,_16>{}, make_coord(0,k));
            auto bb = local_tile(b, Shape<_128,_16>{}, make_coord(0,k));
            auto ad = UMMA::make_umma_desc<UMMA::Major::K>(aa);
            mma(out, ad, UMMA::make_umma_desc<major>(bb), desc, k != 0);
            if constexpr (PAIR) {
                auto cc = local_tile(c, Shape<_128,_16>{}, make_coord(0,k));
                mma(out + D, ad, UMMA::make_umma_desc<major>(cc), desc, k != 0);
            }
        }
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
            :: "r"(barrier) : "memory");
    }
    asm volatile("{ .reg .pred ready; wait_loop: "
                 "mbarrier.try_wait.parity.shared::cta.b64 ready,[%0],%1; @!ready bra wait_loop; }"
                 :: "r"(barrier), "r"(phase) : "memory");
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

__global__ __launch_bounds__(THREADS, 2) void exact_flow_tcgen05_forward(
    const Low* correction, const Low* additive, const float* decay, Low* ce, Low* u) {
    const int tid = threadIdx.x, row = tid % D, col_base = (tid / D) * COLUMNS;
    const int64_t offset = int64_t(blockIdx.x) * D * D;
    correction += offset;
    additive += offset;
    ce += offset;
    u += offset;
    decay += int64_t(blockIdx.x) * D;
    extern __shared__ __align__(128) unsigned char bytes[];
    Low* sn = reinterpret_cast<Low*>(bytes);
    Low* st = sn + D * D;
    Low* sr = st + D * D;
    auto n = make_tensor(make_smem_ptr(sn), Matrix{});
    auto t = make_tensor(make_smem_ptr(st), Matrix{});
    auto r = make_tensor(make_smem_ptr(sr), Matrix{});
    __shared__ uint32_t tmem;
    __shared__ __align__(8) uint64_t barrier;
    __shared__ float gates[D];
    if (tid < D) gates[tid] = decay[tid];
    unsigned bar = unsigned(__cvta_generic_to_shared(&barrier));
    if (tid == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0],1;" :: "r"(bar) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (tid < 32) {
        unsigned addr = unsigned(__cvta_generic_to_shared(&tmem));
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0],256;"
                     :: "r"(addr) : "memory");
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
    }
    for (int i = tid * 8; i < D * D; i += THREADS * 8)
        copy16(&n(i/D,i%D), correction + i);
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    unsigned correction_words[COLUMNS / 2];
    #pragma unroll
    for (int base = 0; base < COLUMNS; base += 8) {
        const uint4 input = *reinterpret_cast<const uint4*>(&n(row,col_base+base));
        const unsigned* words = reinterpret_cast<const unsigned*>(&input);
        #pragma unroll
        for (int word = 0; word < 4; ++word) correction_words[base/2+word] = words[word];
        uint4 packed;
        Low* converted = reinterpret_cast<Low*>(&packed);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            converted[j] = Low(generator_value(words[j/2], j%2, gates, row,col_base+base+j));
        }
        *reinterpret_cast<uint4*>(&n(row,col_base+base)) = packed;
    }
    __syncthreads();
    matrix_product(sn, sn, sn, tmem, bar, 0);
    #pragma unroll
    for (int base = 0; base < COLUMNS; base += 16) {
        float values[16];
        load_tmem(tmem + col_base + base + ((row / 32 * 32) << 16), values);
        #pragma unroll
        for (int j = 0; j < 16; j += 8) {
            uint4 packed_t, packed_r;
            Low* tv = reinterpret_cast<Low*>(&packed_t);
            Low* rv = reinterpret_cast<Low*>(&packed_r);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                tv[k] = Low(values[j+k]);
                rv[k] = Low(A3 * generator_value(correction_words[(base+j+k)/2], (j+k)%2,
                                                 gates,row,col_base+base+j+k) + A4 * values[j+k]);
            }
            *reinterpret_cast<uint4*>(&t(row,col_base+base+j)) = packed_t;
            *reinterpret_cast<uint4*>(&r(row,col_base+base+j)) = packed_r;
        }
    }
    matrix_product(st, sr, sr, tmem, bar, 1);
    #pragma unroll
    for (int base = 0; base < COLUMNS; base += 16) {
        float values[16];
        load_tmem(tmem + col_base + base + ((row / 32 * 32) << 16), values);
        #pragma unroll
        for (int j = 0; j < 16; j += 8) {
            int col = col_base + base + j;
            const uint4 packed_t = *reinterpret_cast<const uint4*>(&t(row,col));
            const Low* tv = reinterpret_cast<const Low*>(&packed_t);
            uint4 packed;
            Low* pv = reinterpret_cast<Low*>(&packed);
            #pragma unroll
            for (int k = 0; k < 8; ++k)
                pv[k] = Low(A1 * generator_value(correction_words[(base+j+k)/2], (j+k)%2,
                                                 gates,row,col+k) + A2 * float(tv[k]) + values[j+k]);
            *reinterpret_cast<uint4*>(&n(row,col)) = packed;
            copy16(&t(row,col), additive + row*D + col);
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    // P is complete before T/R storage is reused for the two final right operands.
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < COLUMNS; j += 8) {
        uint4 packed;
        Low* values = reinterpret_cast<Low*>(&packed);
        #pragma unroll
        for (int k = 0; k < 8; ++k)
            values[k] = Low(generator_value(correction_words[(j+k)/2], k%2,gates,row,col_base+j+k));
        *reinterpret_cast<uint4*>(&r(row,col_base+j)) = packed;
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    matrix_product<true>(sn, sr, st, tmem, bar, 0);
    #pragma unroll
    for (int base = 0; base < COLUMNS; base += 16) {
        float nc[16], na[16];
        load_tmem(tmem + col_base + base + ((row / 32 * 32) << 16), nc);
        load_tmem(tmem + D + col_base + base + ((row / 32 * 32) << 16), na);
        uint4 output_c[2], output_a[2];
        #pragma unroll
        for (int j = 0; j < 16; j += 8) {
            uint4 packed_c, packed_a;
            Low* pc = reinterpret_cast<Low*>(&packed_c);
            Low* pa = reinterpret_cast<Low*>(&packed_a);
            const uint4 packed_t = *reinterpret_cast<const uint4*>(&t(row,col_base+base+j));
            const Low* tv = reinterpret_cast<const Low*>(&packed_t);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                pc[k] = Low(generator_value(correction_words[(base+j+k)/2], (j+k)%2,
                                            gates,row,col_base+base+j+k) + nc[j+k]);
                pa[k] = Low(float(tv[k]) + na[j + k]);
            }
            output_c[j/8] = packed_c;
            output_a[j/8] = packed_a;
        }
        store_bf16x16(ce + row * D + col_base + base, output_c[0], output_c[1]);
        store_bf16x16(u + row * D + col_base + base, output_a[0], output_a[1]);
    }
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    __syncthreads();
    if (tid < 32) asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0,256;"
                               :: "r"(tmem) : "memory");
}

std::vector<TorchTensor> launch_joint_forward(TorchTensor c, TorchTensor a, TorchTensor g) {
    TORCH_CHECK(c.is_cuda() && c.is_contiguous() && c.scalar_type() == at::kBFloat16 &&
                c.dim() == 4 && c.size(2) == D && c.size(3) == D,
                "Correction must be contiguous CUDA BF16 [BH,F,128,128]");
    TORCH_CHECK(a.device() == c.device() && a.is_contiguous() && a.scalar_type() == at::kBFloat16 &&
                a.sizes() == c.sizes(), "Additive must match correction");
    TORCH_CHECK(g.device() == c.device() && g.is_contiguous() && g.scalar_type() == at::kFloat &&
                g.dim() == 3 && g.size(0) == c.size(0) && g.size(1) == c.size(1) && g.size(2) == D,
                "Gate must be contiguous FP32 [BH,F,128]");
    c10::cuda::CUDAGuard guard(c.device());
    auto ce = torch::empty_like(c), u = torch::empty_like(a);
    C10_CUDA_CHECK(cudaFuncSetAttribute(exact_flow_tcgen05_forward,
        cudaFuncAttributeMaxDynamicSharedMemorySize, SHARED));
    C10_CUDA_CHECK(cudaFuncSetAttribute(exact_flow_tcgen05_forward,
        cudaFuncAttributePreferredSharedMemoryCarveout, 100));
    exact_flow_tcgen05_forward<<<c.size(0)*c.size(1), THREADS, SHARED,
                                at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const Low*>(c.data_ptr()), reinterpret_cast<const Low*>(a.data_ptr()),
        g.data_ptr<float>(), reinterpret_cast<Low*>(ce.data_ptr()), reinterpret_cast<Low*>(u.data_ptr()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {ce, u};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("forward", &launch_joint_forward); }
