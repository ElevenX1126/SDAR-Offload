// GB10 (SM121, 273 GB/s LPDDR5X) High-Bandwidth BF16 GEMV & Small-M Linear Kernels
// Zero temporary allocations, deterministic FP32 accumulation, 100% CUDA Graph safe.

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ uint4 load_u4_cs(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 load_u4_nc(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

template <bool USE_LDCS>
__device__ __forceinline__ uint4 load_w_u4(const uint4* ptr) {
    if constexpr (USE_LDCS) {
        return load_u4_cs(ptr);
    } else {
        return load_u4_nc(ptr);
    }
}

__device__ __forceinline__ float dot8_bf16_u4(uint4 a, uint4 b) {
    const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&a);
    const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&b);
    float2 fa0 = __bfloat1622float2(pa[0]);
    float2 fb0 = __bfloat1622float2(pb[0]);
    float2 fa1 = __bfloat1622float2(pa[1]);
    float2 fb1 = __bfloat1622float2(pb[1]);
    float2 fa2 = __bfloat1622float2(pa[2]);
    float2 fb2 = __bfloat1622float2(pb[2]);
    float2 fa3 = __bfloat1622float2(pa[3]);
    float2 fb3 = __bfloat1622float2(pb[3]);

    float acc = fa0.x * fb0.x + fa0.y * fb0.y;
    acc = fmaf(fa1.x, fb1.x, acc);
    acc = fmaf(fa1.y, fb1.y, acc);
    acc = fmaf(fa2.x, fb2.x, acc);
    acc = fmaf(fa2.y, fb2.y, acc);
    acc = fmaf(fa3.x, fb3.x, acc);
    acc = fmaf(fa3.y, fb3.y, acc);
    return acc;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

// ============================================================================
// Kernel 1: M=1 BF16 GEMV (x cached in shared memory, 128-bit streaming W loads)
// Each warp computes ROWS_PER_WARP output rows simultaneously, reusing x_vec in registers.
// K must be divisible by 256 (32 threads * 8 bf16 = 256 bf16 per warp step).
// ============================================================================
template <int WARPS_PER_CTA, int ROWS_PER_WARP, bool USE_LDCS>
__global__ void gemv_bf16_m1_kernel(
    const __nv_bfloat16* __restrict__ x,      // [1, K]
    const __nv_bfloat16* __restrict__ w,      // [N, K]
    __nv_bfloat16* __restrict__ out,          // [1, N]
    int N,
    int K) {
    constexpr int K_CHUNK = 2048;             // 4 KB shared memory per chunk
    constexpr int K_CHUNK_U4 = K_CHUNK / 8;   // 256 uint4s
    __shared__ uint4 smem_x[K_CHUNK_U4];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int base_row = (blockIdx.x * WARPS_PER_CTA + warp_id) * ROWS_PER_WARP;

    float acc[ROWS_PER_WARP];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        acc[r] = 0.0f;
    }

    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
    const int K_u4 = K >> 3;

    for (int k_base = 0; k_base < K_u4; k_base += K_CHUNK_U4) {
        const int chunk_u4 = min(K_CHUNK_U4, K_u4 - k_base);
        // Cooperatively load x chunk into shared memory
        for (int idx = tid; idx < chunk_u4; idx += WARPS_PER_CTA * 32) {
            smem_x[idx] = x_u4[k_base + idx];
        }
        __syncthreads();

        if (base_row < N) {
            const int valid_rows = min(ROWS_PER_WARP, N - base_row);
            if (valid_rows == ROWS_PER_WARP) {
                const uint4* w_rows[ROWS_PER_WARP];
#pragma unroll
                for (int r = 0; r < ROWS_PER_WARP; ++r) {
                    w_rows[r] = reinterpret_cast<const uint4*>(
                        w + static_cast<int64_t>(base_row + r) * K) + k_base;
                }
                for (int i = lane_id; i < chunk_u4; i += 32) {
                    const uint4 xv = smem_x[i];
#pragma unroll
                    for (int r = 0; r < ROWS_PER_WARP; ++r) {
                        uint4 wv = load_w_u4<USE_LDCS>(w_rows[r] + i);
                        acc[r] += dot8_bf16_u4(xv, wv);
                    }
                }
            } else {
                for (int i = lane_id; i < chunk_u4; i += 32) {
                    const uint4 xv = smem_x[i];
                    for (int r = 0; r < valid_rows; ++r) {
                        const uint4* wp = reinterpret_cast<const uint4*>(
                            w + static_cast<int64_t>(base_row + r) * K) + k_base;
                        uint4 wv = load_w_u4<USE_LDCS>(wp + i);
                        acc[r] += dot8_bf16_u4(xv, wv);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (base_row < N) {
        const int valid_rows = min(ROWS_PER_WARP, N - base_row);
#pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            if (r < valid_rows) {
                float sum = warp_reduce_sum(acc[r]);
                if (lane_id == 0) {
                    out[base_row + r] = __float2bfloat16(sum);
                }
            }
        }
    }
}

// ============================================================================
// Kernel 1B: Small-N M=1 GEMV (e.g., Router N=128, K=2048)
// 1 CTA per output row, WARPS_PER_ROW warps cooperatively reduce K in shared memory.
// Grid = (N,), saturates all 48 SMs on GB10 even for N=128!
// ============================================================================
template <int WARPS_PER_ROW, bool USE_LDCS>
__global__ void gemv_bf16_m1_small_n_kernel(
    const __nv_bfloat16* __restrict__ x,      // [1, K]
    const __nv_bfloat16* __restrict__ w,      // [N, K]
    __nv_bfloat16* __restrict__ out,          // [1, N]
    int N,
    int K) {
    const int row = blockIdx.x;
    if (row >= N) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int stride = WARPS_PER_ROW * 32;

    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(
        w + static_cast<int64_t>(row) * K);
    const int K_u4 = K >> 3;

    float acc = 0.0f;
    for (int i = tid; i < K_u4; i += stride) {
        uint4 xv = load_u4_nc(x_u4 + i);
        uint4 wv = load_w_u4<USE_LDCS>(w_u4 + i);
        acc += dot8_bf16_u4(xv, wv);
    }

    acc = warp_reduce_sum(acc);
    __shared__ float smem_warp[WARPS_PER_ROW];
    if (lane_id == 0) {
        smem_warp[warp_id] = acc;
    }
    __syncthreads();

    if (warp_id == 0) {
        float v = (lane_id < WARPS_PER_ROW) ? smem_warp[lane_id] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane_id == 0) {
            out[row] = __float2bfloat16(v);
        }
    }
}

// ============================================================================
// Kernel 2: Small-M (M <= 8, e.g. SDAR T=4, T=8) BF16 GEMM
// Reads W[n, :] ONCE from DRAM via __ldcs and dots against all M rows of X in shared memory!
// Uses K_CHUNK = 1024 (2 KB per row => max 16 KB smem for M=8) for high occupancy.
// ============================================================================
template <int M_FIXED, int WARPS_PER_CTA, int ROWS_PER_WARP, bool USE_LDCS>
__global__ void gemm_bf16_small_m_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M_FIXED, K]
    const __nv_bfloat16* __restrict__ w,      // [N, K]
    __nv_bfloat16* __restrict__ out,          // [M_FIXED, N]
    int N,
    int K) {
    constexpr int K_CHUNK = 1024;             // 128 uint4s per row
    constexpr int K_CHUNK_U4 = K_CHUNK / 8;   // 128
    __shared__ uint4 smem_x[M_FIXED][K_CHUNK_U4];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int base_row = (blockIdx.x * WARPS_PER_CTA + warp_id) * ROWS_PER_WARP;

    float acc[ROWS_PER_WARP][M_FIXED];
#pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
#pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            acc[r][m] = 0.0f;
        }
    }

    const int K_u4 = K >> 3;
    const int total_threads = WARPS_PER_CTA * 32;

    for (int k_base = 0; k_base < K_u4; k_base += K_CHUNK_U4) {
        const int chunk_u4 = min(K_CHUNK_U4, K_u4 - k_base);
        const int total_load = M_FIXED * chunk_u4;
        for (int idx = tid; idx < total_load; idx += total_threads) {
            int m = idx / chunk_u4;
            int c = idx - m * chunk_u4;
            const uint4* xm = reinterpret_cast<const uint4*>(
                x + static_cast<int64_t>(m) * K);
            smem_x[m][c] = xm[k_base + c];
        }
        __syncthreads();

        if (base_row < N) {
            const int valid_rows = min(ROWS_PER_WARP, N - base_row);
            for (int r = 0; r < valid_rows; ++r) {
                const uint4* wp = reinterpret_cast<const uint4*>(
                    w + static_cast<int64_t>(base_row + r) * K) + k_base;
                for (int i = lane_id; i < chunk_u4; i += 32) {
                    const uint4 wv = load_w_u4<USE_LDCS>(wp + i);
#pragma unroll
                    for (int m = 0; m < M_FIXED; ++m) {
                        acc[r][m] += dot8_bf16_u4(smem_x[m][i], wv);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (base_row < N) {
        const int valid_rows = min(ROWS_PER_WARP, N - base_row);
        for (int r = 0; r < valid_rows; ++r) {
#pragma unroll
            for (int m = 0; m < M_FIXED; ++m) {
                float sum = warp_reduce_sum(acc[r][m]);
                if (lane_id == 0) {
                    out[static_cast<int64_t>(m) * N + (base_row + r)] = __float2bfloat16(sum);
                }
            }
        }
    }
}

// Small-N Small-M Kernel (e.g., S2 Router N=128, M=4 or M=8): 1 CTA per output row, 4 warps across K
template <int M_FIXED, int WARPS_PER_ROW, bool USE_LDCS>
__global__ void gemm_bf16_small_m_small_n_kernel(
    const __nv_bfloat16* __restrict__ x,      // [M_FIXED, K]
    const __nv_bfloat16* __restrict__ w,      // [N, K]
    __nv_bfloat16* __restrict__ out,          // [M_FIXED, N]
    int N,
    int K) {
    const int row = blockIdx.x;
    if (row >= N) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int stride = WARPS_PER_ROW * 32;
    const int K_u4 = K >> 3;
    const uint4* w_u4 = reinterpret_cast<const uint4*>(
        w + static_cast<int64_t>(row) * K);

    float acc[M_FIXED];
#pragma unroll
    for (int m = 0; m < M_FIXED; ++m) acc[m] = 0.0f;

    for (int i = tid; i < K_u4; i += stride) {
        uint4 wv = load_w_u4<USE_LDCS>(w_u4 + i);
#pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            const uint4* xm = reinterpret_cast<const uint4*>(
                x + static_cast<int64_t>(m) * K);
            uint4 xv = load_u4_nc(xm + i);
            acc[m] += dot8_bf16_u4(xv, wv);
        }
    }

    __shared__ float smem_warp[M_FIXED][WARPS_PER_ROW];
#pragma unroll
    for (int m = 0; m < M_FIXED; ++m) {
        float s = warp_reduce_sum(acc[m]);
        if (lane_id == 0) smem_warp[m][warp_id] = s;
    }
    __syncthreads();

    if (warp_id == 0) {
#pragma unroll
        for (int m = 0; m < M_FIXED; ++m) {
            float v = (lane_id < WARPS_PER_ROW) ? smem_warp[m][lane_id] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane_id == 0) {
                out[static_cast<int64_t>(m) * N + row] = __float2bfloat16(v);
            }
        }
    }
}

}  // namespace

extern "C" int gemv_bf16_launch(
    const void* x_ptr,
    const void* w_ptr,
    void* out_ptr,
    int M,
    int N,
    int K,
    int variant,
    void* stream_ptr) {
    if (K <= 0 || N <= 0 || (K % 8) != 0) return -1;

    const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x_ptr);
    const auto* wp = reinterpret_cast<const __nv_bfloat16*>(w_ptr);
    auto* op = reinterpret_cast<__nv_bfloat16*>(out_ptr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);

    if (M == 1) {
        switch (variant) {
            case 0: {  // w4, r1, ldcs
                int blocks = (N + 4 - 1) / 4;
                gemv_bf16_m1_kernel<4, 1, true><<<blocks, 128, 0, stream>>>(xp, wp, op, N, K);
                break;
            }
            case 1: {  // w4, r2, ldcs
                int blocks = (N + 8 - 1) / 8;
                gemv_bf16_m1_kernel<4, 2, true><<<blocks, 128, 0, stream>>>(xp, wp, op, N, K);
                break;
            }
            case 2: {  // w4, r4, ldcs
                int blocks = (N + 16 - 1) / 16;
                gemv_bf16_m1_kernel<4, 4, true><<<blocks, 128, 0, stream>>>(xp, wp, op, N, K);
                break;
            }
            case 3: {  // w8, r1, ldcs
                int blocks = (N + 8 - 1) / 8;
                gemv_bf16_m1_kernel<8, 1, true><<<blocks, 256, 0, stream>>>(xp, wp, op, N, K);
                break;
            }
            case 4: {  // w8, r2, ldcs
                int blocks = (N + 16 - 1) / 16;
                gemv_bf16_m1_kernel<8, 2, true><<<blocks, 256, 0, stream>>>(xp, wp, op, N, K);
                break;
            }
            case 5: {  // w4, r2, ldnc (cached)
                int blocks = (N + 8 - 1) / 8;
                gemv_bf16_m1_kernel<4, 2, false><<<blocks, 128, 0, stream>>>(xp, wp, op, N, K);
                break;
            }
            case 6: {  // small-N: 1 CTA/row, 4 warps/row, ldcs
                gemv_bf16_m1_small_n_kernel<4, true><<<N, 128, 0, stream>>>(xp, wp, op, N, K);
                break;
            }
            case 7: {  // small-N: 1 CTA/row, 8 warps/row, ldcs
                gemv_bf16_m1_small_n_kernel<8, true><<<N, 256, 0, stream>>>(xp, wp, op, N, K);
                break;
            }
            default:
                return -2;
        }
    } else if (M == 4) {
        switch (variant) {
            case 0: {  // w4, r1, ldcs
                int blocks = (N + 4 - 1) / 4;
                gemm_bf16_small_m_kernel<4, 4, 1, true><<<blocks, 128, 0, stream>>>(xp, wp, op, N, K);
                break;
            }
            case 1: {  // w4, r2, ldcs
                int blocks = (N + 8 - 1) / 8;
                gemm_bf16_small_m_kernel<4, 4, 2, true><<<blocks, 128, 0, stream>>>(xp, wp, op, N, K);
                break;
            }
            case 2: {  // w8, r1, ldcs
                int blocks = (N + 8 - 1) / 8;
                gemm_bf16_small_m_kernel<4, 8, 1, true><<<blocks, 256, 0, stream>>>(xp, wp, op, N, K);
                break;
            }
            case 3: {  // w4, r1, ldnc
                int blocks = (N + 4 - 1) / 4;
                gemm_bf16_small_m_kernel<4, 4, 1, false><<<blocks, 128, 0, stream>>>(xp, wp, op, N, K);
                break;
            }
            case 6: {  // small-N: 1 CTA/row, 4 warps/row
                gemm_bf16_small_m_small_n_kernel<4, 4, true><<<N, 128, 0, stream>>>(xp, wp, op, N, K);
                break;
            }
            case 7: {  // small-N: 1 CTA/row, 8 warps/row
                gemm_bf16_small_m_small_n_kernel<4, 8, true><<<N, 256, 0, stream>>>(xp, wp, op, N, K);
                break;
            }
            default:
                return -2;
        }
    } else if (M == 8) {
        switch (variant) {
            case 0: {  // w4, r1, ldcs
                int blocks = (N + 4 - 1) / 4;
                gemm_bf16_small_m_kernel<8, 4, 1, true><<<blocks, 128, 0, stream>>>(xp, wp, op, N, K);
                break;
            }
            case 1: {  // w4, r2, ldcs
                int blocks = (N + 8 - 1) / 8;
                gemm_bf16_small_m_kernel<8, 4, 2, true><<<blocks, 128, 0, stream>>>(xp, wp, op, N, K);
                break;
            }
            case 2: {  // w8, r1, ldcs
                int blocks = (N + 8 - 1) / 8;
                gemm_bf16_small_m_kernel<8, 8, 1, true><<<blocks, 256, 0, stream>>>(xp, wp, op, N, K);
                break;
            }
            case 3: {  // w4, r1, ldnc
                int blocks = (N + 4 - 1) / 4;
                gemm_bf16_small_m_kernel<8, 4, 1, false><<<blocks, 128, 0, stream>>>(xp, wp, op, N, K);
                break;
            }
            case 6: {  // small-N: 1 CTA/row, 4 warps/row
                gemm_bf16_small_m_small_n_kernel<8, 4, true><<<N, 128, 0, stream>>>(xp, wp, op, N, K);
                break;
            }
            case 7: {  // small-N: 1 CTA/row, 8 warps/row
                gemm_bf16_small_m_small_n_kernel<8, 8, true><<<N, 256, 0, stream>>>(xp, wp, op, N, K);
                break;
            }
            default:
                return -2;
        }
    } else {
        return -3;
    }

    return static_cast<int>(cudaGetLastError());
}
