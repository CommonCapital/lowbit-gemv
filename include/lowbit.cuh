// lowbit-gemv: shared format definitions, packing and per-chunk math.
//
// Everything in this header is __host__ __device__ so the exact same layout and
// arithmetic code runs in the CUDA kernel and in the CPU emulation test.
//
// Format (weight-only quantization, batch-1 decode GEMV  y = W x):
//   * W is N x K (row-major by output row), K % 64 == 0.
//   * Group size 64: each group of 64 weights along K has an fp16 scale s and
//     fp16 offset m, w ~= s * q + m with q in [0, 2^BITS - 1].
//   * Bits/weight incl. scales: 4-bit = 4.5, 3-bit = 3.5, 2-bit = 2.5.
//   * Activations x are quantized on the fly *inside the kernel* to int8 with
//     one scale per 32 values, so the inner loop is pure int8 dp4a.
//
// Bit layout inside one 64-weight chunk is chosen so that a single AND mask
// yields four weights that line up with four consecutive int8 activations:
//   4-bit : word j (0..7): low nibbles = w[8j+b], high nibbles = w[8j+4+b]
//   2-bit : word j (0..3): bits 2t..2t+1 of byte b = w[16j+4t+b]
//   3-bit : low 2 bits as 2-bit plane, plus a 1-bit plane of 2 words:
//           bit t of byte b of word h = high bit of w[32h+4t+b]
//
// Memory layout is pre-shuffled so every warp-wide load is fully coalesced.
#pragma once
#include <cstdint>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#ifdef __CUDACC__
#define LB_HD __host__ __device__ __forceinline__
#else
#define LB_HD inline
#endif

namespace lowbit {

constexpr int CHUNK = 64;  // weights per chunk == quantization group size
constexpr int WARP = 32;

template <int BITS> struct Fmt;
template <> struct Fmt<4> { static constexpr int V = 2; static constexpr bool HI = false; };
template <> struct Fmt<3> { static constexpr int V = 1; static constexpr bool HI = true;  };
template <> struct Fmt<2> { static constexpr int V = 1; static constexpr bool HI = false; };

// Index (in uint4 units, relative to the row start) of vector v of chunk c in
// the low plane. Chunks are grouped by 32 (one per lane); inside a group the
// layout is [v][lane] so each warp load instruction reads contiguous memory.
LB_HD int lo_index(int c, int v, int C, int V) {
    const int seg = c / WARP, lane = c % WARP;
    int nl = C - seg * WARP;
    if (nl > WARP) nl = WARP;
    return seg * WARP * V + v * nl + lane;
}

LB_HD int dp4a_(int a, int b, int c) {
#ifdef __CUDA_ARCH__
    return __dp4a(a, b, c);
#else
    for (int i = 0; i < 4; ++i)
        c += int(int8_t(uint8_t(uint32_t(a) >> (8 * i)))) * int(int8_t(uint8_t(uint32_t(b) >> (8 * i))));
    return c;
#endif
}

// Quantize 64 activations to int8 (two blocks of 32, one scale each).
// w[16]: packed int8 (w[i] holds x[4i..4i+3]). sum = exact fp32 sum of v.
// err = sum - (d0 * sum(xq[0:32]) + d1 * sum(xq[32:64])): quantization error of
// the sum, used to center the weight codes exactly (see chunk_dot).
LB_HD void quantize_x64(const float* v, uint32_t* w, float& d0, float& d1, float& sum, float& err) {
    float d[2];
    int qs[2] = {0, 0};
    sum = 0.f;
#pragma unroll
    for (int sb = 0; sb < 2; ++sb) {
        float amax = 0.f;
#pragma unroll
        for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(v[sb * 32 + i]));
        const float dd = amax / 127.f;
        const float inv = dd > 0.f ? 1.f / dd : 0.f;
        d[sb] = dd;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint32_t word = 0;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const float f = v[sb * 32 + 4 * i + b];
                sum += f;
                int q = (int)rintf(f * inv);
                q = q > 127 ? 127 : (q < -127 ? -127 : q);
                qs[sb] += q;
                word |= (uint32_t)(q & 0xFF) << (8 * b);
            }
            w[sb * 8 + i] = word;
        }
    }
    d0 = d[0];
    d1 = d[1];
    err = sum - (d0 * (float)qs[0] + d1 * (float)qs[1]);
}

// Dot product of one 64-weight chunk with its quantized activations.
// lo: 8 words (4-bit) or 4 words (2/3-bit); hi: 2 words (3-bit only).
//
// Math: w = s*q + m. Unsigned codes q (mean ~L/2) would amplify the int8
// rounding noise of x, so we compute the *centered* sum exactly:
//   sum_i (s*(q_i - o) ) * x_i + (m + o*s) * sum(x),   o = L/2
// = s * (d0*S0 + d1*S1 + o*err) + m * xsum
// where S0/S1 are the int dp4a sums and err is the precomputed rounding error
// of sum(x). One extra FMA per 64 weights, ~2-3x lower activation error.
template <int BITS>
LB_HD float chunk_dot(const uint32_t* lo, const uint32_t* hi, float s, float m,
                      const uint32_t* xw, float d0, float d1, float xsum, float xerr) {
    constexpr float OFF = 0.5f * (float)((1 << BITS) - 1);
    int s0 = 0, s1 = 0;
    if constexpr (BITS == 4) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s0 = dp4a_(int(lo[j] & 0x0F0F0F0Fu), int(xw[2 * j]), s0);
            s0 = dp4a_(int((lo[j] >> 4) & 0x0F0F0F0Fu), int(xw[2 * j + 1]), s0);
        }
#pragma unroll
        for (int j = 4; j < 8; ++j) {
            s1 = dp4a_(int(lo[j] & 0x0F0F0F0Fu), int(xw[2 * j]), s1);
            s1 = dp4a_(int((lo[j] >> 4) & 0x0F0F0F0Fu), int(xw[2 * j + 1]), s1);
        }
    } else {
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int t = 0; t < 4; ++t)
                s0 = dp4a_(int((lo[j] >> (2 * t)) & 0x03030303u), int(xw[4 * j + t]), s0);
#pragma unroll
        for (int j = 2; j < 4; ++j)
#pragma unroll
            for (int t = 0; t < 4; ++t)
                s1 = dp4a_(int((lo[j] >> (2 * t)) & 0x03030303u), int(xw[4 * j + t]), s1);
        if constexpr (BITS == 3) {
#pragma unroll
            for (int t = 0; t < 8; ++t)
                s0 = dp4a_(int(((hi[0] >> t) & 0x01010101u) << 2), int(xw[t]), s0);
#pragma unroll
            for (int t = 0; t < 8; ++t)
                s1 = dp4a_(int(((hi[1] >> t) & 0x01010101u) << 2), int(xw[8 + t]), s1);
        }
    }
    return s * (d0 * (float)s0 + d1 * (float)s1 + OFF * xerr) + m * xsum;
}

// Code of weight i (0..63) of a chunk. lo and hi as in chunk_dot.
template <int BITS>
LB_HD uint32_t unpack_code(const uint32_t* lo, const uint32_t* hi, int i) {
    const int b = 8 * (i % 4);
    if constexpr (BITS == 4) return (lo[i / 8] >> (b + 4 * (i / 4 % 2))) & 15u;
    uint32_t q = (lo[i / 16] >> (b + 2 * (i / 4 % 4))) & 3u;
    if constexpr (BITS == 3) q |= ((hi[i / 32] >> (b + i / 4 % 8)) & 1u) << 2;
    return q;
}

// Eight consecutive weights of a packed matrix: out[i] = W[row][8*k8 + i]. C = K / 64.
// Eight neighbouring threads cover one chunk, so warp-wide loads and stores are contiguous.
template <int BITS>
LB_HD void unpack8(const uint4* lo, const uint2* hi, const __half2* sm, int C, int row, int k8, float* out) {
    constexpr int V = Fmt<BITS>::V;
    const int c = k8 / 8, j = k8 % 8;
    const size_t at = (size_t)row * C;
    const int word = BITS == 4 ? j : j / 2;   // 8 weights in a word (4-bit) or 16
    const uint32_t lw = reinterpret_cast<const uint32_t*>(lo + at * V + lo_index(c, word / 4, C, V))[word % 4];
    uint32_t hw = 0;
    if constexpr (Fmt<BITS>::HI) hw = reinterpret_cast<const uint32_t*>(hi + at + c)[j / 4];
    const float2 s = __half22float2(sm[at + c]);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t q;
        if constexpr (BITS == 4) {
            q = (lw >> (8 * (i % 4) + 4 * (i / 4))) & 15u;
        } else {
            q = (lw >> (8 * (i % 4) + 2 * (2 * (j % 2) + i / 4))) & 3u;
            if constexpr (BITS == 3) q |= ((hw >> (8 * (i % 4) + 2 * (j % 4) + i / 4)) & 1u) << 2;
        }
        out[i] = s.x * (float)q + s.y;
    }
}

// ---------------------------------------------------------------------------
// Host-side quantizer / packer (round-to-nearest, min-max per group of 64).
// ---------------------------------------------------------------------------
struct Packed {
    int bits = 0, N = 0, K = 0, C = 0;
    std::vector<uint4> lo;       // N * C * V
    std::vector<uint2> hi;       // N * C (3-bit only)
    std::vector<__half2> sm;     // N * C  (scale, offset)
    std::vector<float> deq;      // N * K dequantized weights (reference only)
    size_t bytes() const {
        return lo.size() * sizeof(uint4) + hi.size() * sizeof(uint2) + sm.size() * sizeof(__half2);
    }
};


inline Packed pack_weights(const std::vector<float>& W, int N, int K, int bits, bool keep_deq = true) {
    if (bits < 2 || bits > 4)
        throw std::invalid_argument("pack_weights: bits must be 2, 3 or 4, got " + std::to_string(bits));
    if (N <= 0 || K <= 0 || K % CHUNK != 0)
        throw std::invalid_argument("pack_weights: need N > 0 and K a positive multiple of 64, got N=" +
                                    std::to_string(N) + " K=" + std::to_string(K));
    if (W.size() != (size_t)N * K)
        throw std::invalid_argument("pack_weights: W has " + std::to_string(W.size()) + " values, expected N*K=" +
                                    std::to_string((size_t)N * K));
    Packed P;
    P.bits = bits; P.N = N; P.K = K; P.C = K / CHUNK;
    const int C = P.C;
    const int V = (bits == 4) ? 2 : 1;
    const int L = (1 << bits) - 1;
    P.lo.assign((size_t)N * C * V, make_uint4(0, 0, 0, 0));
    if (bits == 3) P.hi.assign((size_t)N * C, make_uint2(0, 0));
    P.sm.resize((size_t)N * C);
    if (keep_deq) P.deq.resize((size_t)N * K);

    for (int n = 0; n < N; ++n) {
        for (int c = 0; c < C; ++c) {
            const float* g = &W[(size_t)n * K + (size_t)c * CHUNK];
            float mn = g[0], mx = g[0];
            for (int i = 1; i < CHUNK; ++i) { mn = fminf(mn, g[i]); mx = fmaxf(mx, g[i]); }
            float s = (mx - mn) / L;
            if (!(s > 0.f)) s = 1.f;
            const __half hs = __float2half(s), hm = __float2half(mn);
            const float sf = __half2float(hs), mf = __half2float(hm);
            uint32_t q[CHUNK];
            for (int i = 0; i < CHUNK; ++i) {
                int qi = (int)rintf((g[i] - mf) / sf);
                qi = qi < 0 ? 0 : (qi > L ? L : qi);
                q[i] = (uint32_t)qi;
                if (keep_deq) P.deq[(size_t)n * K + (size_t)c * CHUNK + i] = sf * qi + mf;
            }
            uint32_t w[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (bits == 4) {
                for (int j = 0; j < 8; ++j)
                    for (int b = 0; b < 4; ++b)
                        w[j] |= (q[8 * j + b] | (q[8 * j + 4 + b] << 4)) << (8 * b);
            } else {
                for (int j = 0; j < 4; ++j)
                    for (int t = 0; t < 4; ++t)
                        for (int b = 0; b < 4; ++b)
                            w[j] |= (q[16 * j + 4 * t + b] & 3u) << (8 * b + 2 * t);
                if (bits == 3) {
                    uint32_t h[2] = {0, 0};
                    for (int hh = 0; hh < 2; ++hh)
                        for (int t = 0; t < 8; ++t)
                            for (int b = 0; b < 4; ++b)
                                h[hh] |= ((q[32 * hh + 4 * t + b] >> 2) & 1u) << (8 * b + t);
                    P.hi[(size_t)n * C + c] = make_uint2(h[0], h[1]);
                }
            }
            for (int v = 0; v < V; ++v)
                P.lo[(size_t)n * C * V + lo_index(c, v, C, V)] =
                    make_uint4(w[4 * v], w[4 * v + 1], w[4 * v + 2], w[4 * v + 3]);
            __half2 h2;
            h2.x = hs;
            h2.y = hm;
            P.sm[(size_t)n * C + c] = h2;
        }
    }
    return P;
}

}  // namespace lowbit
