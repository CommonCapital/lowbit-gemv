// Fused low-bit GEMV kernel: one launch does
//   (1) fp16 activation -> int8 quantization into shared memory
//   (2) streaming low-bit weight reads, unpack, int8 dp4a dot products
//   (3) per-group scale/offset application and warp reduction -> fp16 output
#pragma once
#include "lowbit.cuh"
#include <cstdio>

namespace lowbit {

template <int BITS, int R, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
gemv_lowbit_kernel(const uint4* __restrict__ lo, const uint2* __restrict__ hi,
                   const __half2* __restrict__ sm, const __half* __restrict__ x,
                   __half* __restrict__ y, int N, int K) {
    constexpr int V = Fmt<BITS>::V;
    extern __shared__ uint4 smem[];
    const int C = K / CHUNK;
    const int S = (C + WARP - 1) / WARP;
    uint4* sx = smem;                                            // S*WARP*4 uint4
    float4* smeta = reinterpret_cast<float4*>(smem + S * WARP * 4);  // C float4

    // ---- (1) quantize activations once per block ----
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float v[CHUNK];
        const uint4* xp = reinterpret_cast<const uint4*>(x + (size_t)c * CHUNK);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint4 u = __ldg(xp + i);
            const __half2* h = reinterpret_cast<const __half2*>(&u);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __half22float2(h[k]);
                v[8 * i + 2 * k] = f.x;
                v[8 * i + 2 * k + 1] = f.y;
            }
        }
        uint32_t w[16];
        float d0, d1, sum, err;
        quantize_x64(v, w, d0, d1, sum, err);
        const int seg = c / WARP, ln = c % WARP;
#pragma unroll
        for (int q = 0; q < 4; ++q)
            sx[seg * WARP * 4 + q * WARP + ln] = make_uint4(w[4 * q], w[4 * q + 1], w[4 * q + 2], w[4 * q + 3]);
        smeta[c] = make_float4(d0, d1, sum, err);
    }
    __syncthreads();

    // ---- (2) each warp computes R output rows ----
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int row0 = (blockIdx.x * WARPS + warp) * R;
    if (row0 >= N) return;

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;

    const size_t rowLo = (size_t)C * V;
    for (int seg = 0; seg < S; ++seg) {
        const int c = seg * WARP + lane;
        if (c >= C) break;

        // Issue all global loads first (memory-level parallelism).
        uint4 wl[R][V];
        uint2 wh[R];
        __half2 ws[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = min(row0 + r, N - 1);
#pragma unroll
            for (int v = 0; v < V; ++v)
                wl[r][v] = __ldg(lo + row * rowLo + lo_index(c, v, C, V));
            if constexpr (Fmt<BITS>::HI) wh[r] = __ldg(hi + (size_t)row * C + c);
            ws[r] = __ldg(sm + (size_t)row * C + c);
        }
        uint32_t xw[16];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint4 u = sx[seg * WARP * 4 + q * WARP + lane];
            xw[4 * q] = u.x; xw[4 * q + 1] = u.y; xw[4 * q + 2] = u.z; xw[4 * q + 3] = u.w;
        }
        const float4 me = smeta[c];

#pragma unroll
        for (int r = 0; r < R; ++r) {
            uint32_t lw[4 * V];
#pragma unroll
            for (int v = 0; v < V; ++v) {
                lw[4 * v] = wl[r][v].x; lw[4 * v + 1] = wl[r][v].y;
                lw[4 * v + 2] = wl[r][v].z; lw[4 * v + 3] = wl[r][v].w;
            }
            uint32_t hw[2] = {0u, 0u};
            if constexpr (Fmt<BITS>::HI) { hw[0] = wh[r].x; hw[1] = wh[r].y; }
            const float2 sf = __half22float2(ws[r]);
            acc[r] += chunk_dot<BITS>(lw, hw, sf.x, sf.y, xw, me.x, me.y, me.z, me.w);
        }
    }

    // ---- (3) warp reduction + store ----
#pragma unroll
    for (int r = 0; r < R; ++r) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], off);
    }
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < R; ++r)
            if (row0 + r < N) y[row0 + r] = __float2half(acc[r]);
    }
}

// ---------------------------------------------------------------------------
// Launch configurations (autotuned per GPU / shape / bit-width).
// ---------------------------------------------------------------------------
struct Config { int rows_per_warp, warps; };
constexpr Config kConfigs[] = {{1, 4}, {2, 4}, {4, 4}, {8, 4}, {1, 8}, {2, 8}, {4, 8}, {8, 8}};
constexpr int kNumConfigs = sizeof(kConfigs) / sizeof(kConfigs[0]);

inline size_t smem_bytes(int K) {
    const int C = K / CHUNK, S = (C + WARP - 1) / WARP;
    return (size_t)S * WARP * 4 * sizeof(uint4) + (size_t)C * sizeof(float4);
}

template <int BITS, int R, int W>
inline void launch_one(const uint4* lo, const uint2* hi, const __half2* sm, const __half* x,
                       __half* y, int N, int K, cudaStream_t st) {
    const size_t sb = smem_bytes(K);
    static bool attr_set = false;
    if (!attr_set && sb > 48 * 1024) {
        cudaFuncSetAttribute(gemv_lowbit_kernel<BITS, R, W>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sb);
        attr_set = true;
    }
    const int rows_per_block = R * W;
    dim3 grid((N + rows_per_block - 1) / rows_per_block);
    gemv_lowbit_kernel<BITS, R, W><<<grid, W * 32, sb, st>>>(lo, hi, sm, x, y, N, K);
}

template <int BITS>
inline void launch_bits(int cfg, const uint4* lo, const uint2* hi, const __half2* sm,
                        const __half* x, __half* y, int N, int K, cudaStream_t st) {
    switch (cfg) {
        case 0: launch_one<BITS, 1, 4>(lo, hi, sm, x, y, N, K, st); break;
        case 1: launch_one<BITS, 2, 4>(lo, hi, sm, x, y, N, K, st); break;
        case 2: launch_one<BITS, 4, 4>(lo, hi, sm, x, y, N, K, st); break;
        case 3: launch_one<BITS, 8, 4>(lo, hi, sm, x, y, N, K, st); break;
        case 4: launch_one<BITS, 1, 8>(lo, hi, sm, x, y, N, K, st); break;
        case 5: launch_one<BITS, 2, 8>(lo, hi, sm, x, y, N, K, st); break;
        case 6: launch_one<BITS, 4, 8>(lo, hi, sm, x, y, N, K, st); break;
        default: launch_one<BITS, 8, 8>(lo, hi, sm, x, y, N, K, st); break;
    }
}

// Public entry point: y[N] = W[N,K] * x[K]  (W packed with pack_weights)
inline void gemv_lowbit(int bits, int cfg, const uint4* lo, const uint2* hi, const __half2* sm,
                        const __half* x, __half* y, int N, int K, cudaStream_t st = 0) {
    switch (bits) {
        case 4: launch_bits<4>(cfg, lo, hi, sm, x, y, N, K, st); break;
        case 3: launch_bits<3>(cfg, lo, hi, sm, x, y, N, K, st); break;
        case 2: launch_bits<2>(cfg, lo, hi, sm, x, y, N, K, st); break;
        default: fprintf(stderr, "unsupported bits %d\n", bits);
    }
}

}  // namespace lowbit
