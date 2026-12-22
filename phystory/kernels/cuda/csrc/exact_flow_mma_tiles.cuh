// Register-direct 16x16 product, using the documented m16n8k16 accumulator map.
#pragma once

__device__ __forceinline__ int element_row(int row, int j) {
    return row + (threadIdx.x % 32) / 4 + ((j % 4) / 2) * 8;
}

__device__ __forceinline__ int element_col(int col, int j) {
    return col + (threadIdx.x % 4) * 2 + j % 2 + (j / 4) * 8;
}

template<bool TRANSPOSE_LEFT = false, bool TRANSPOSE_RIGHT = false>
__device__ __forceinline__ void product_tile(
    const Low* left, const Low* right, float* acc, int row, int col) {
    const int lane = threadIdx.x % 32;
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.f;
    #pragma unroll
    for (int k = 0; k < D; k += 16) {
        unsigned a[4];
        if constexpr (TRANSPOSE_LEFT) {
            unsigned address = __cvta_generic_to_shared(
                left + (k + lane % 8 + (lane / 16) * 8) * PITCH + row + ((lane / 8) % 2) * 8);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(address));
        } else {
            unsigned address = __cvta_generic_to_shared(
                left + (row + lane % 16) * PITCH + k + (lane / 16) * 8);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(address));
        }
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            unsigned b[2];
            if constexpr (TRANSPOSE_RIGHT) {
                unsigned address = __cvta_generic_to_shared(
                    right + (col + half * 8 + lane % 8) * PITCH + k + ((lane / 8) % 2) * 8);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                    : "=r"(b[0]), "=r"(b[1]) : "r"(address));
            } else {
                unsigned address = __cvta_generic_to_shared(
                    right + (k + lane % 16) * PITCH + col + half * 8);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                    : "=r"(b[0]), "=r"(b[1]) : "r"(address));
            }
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(acc[half * 4]), "+f"(acc[half * 4 + 1]),
                  "+f"(acc[half * 4 + 2]), "+f"(acc[half * 4 + 3])
                : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
        }
    }
}
