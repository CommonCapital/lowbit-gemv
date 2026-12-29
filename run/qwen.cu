// Qwen3 text generation with every weight matrix running through the lowbit kernel.
//
//   run_qwen MODEL bench [N] [REPS]      decode speed, N tokens from an empty context
//   run_qwen MODEL gen IDS N OUT         greedy generation; IDS/OUT are raw int32 token ids
//   run_qwen MODEL nll WINDOWS [MAXW]    mean loss per window (file: int32 count, length, ids)
//   run_qwen MODEL read N [REPS]         prompt reading speed, N tokens from an empty context
//   run_qwen MODEL compare WINDOWS [MAXW]  loss after reading in batches and one token at a time
//   run_qwen MODEL serve CTX [KEEP_MB]   answer requests from lowbit/engine.py on stdin (see serve())
//   run_qwen info                        list the GPUs and their measured memory speed
//
// Models are written by quality/export.py. Residual stream is fp32, matrix inputs/outputs fp16.
// Writing goes one token at a time through the low-bit kernel. A prompt is read up to BATCH
// tokens at a time: each matrix is unpacked to fp16 in a scratch buffer and multiplied by cuBLAS.
#include "../include/kernels.cuh"
#include <algorithm>
#include <chrono>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace lowbit;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)
#define CB(x) do { cublasStatus_t e_ = (x); if (e_ != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr, "cuBLAS error %s at %s:%d\n", cublasGetStatusString(e_), __FILE__, __LINE__); exit(1); } } while (0)

constexpr int HD = 128;  // head dimension of all Qwen3 models
constexpr int MAX_CTX = 8192;  // attention scores of all positions must fit in shared memory
constexpr int BATCH = 512;     // most prompt tokens read at once
constexpr int MIN_BATCH = 9;   // fewer are read one at a time. On a T4 with Qwen3 4B a batch wins from about 8 (int4) or 9 (int3)

// ---------------------------------------------------------------------------
// Device helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// Reduce over the whole block. part: shared scratch, one float per warp.
template <bool MAX>
__device__ float block_reduce(float v, float* part) {
    v = MAX ? warp_max(v) : warp_sum(v);
    __syncthreads();
    if (threadIdx.x % 32 == 0) part[threadIdx.x / 32] = v;
    __syncthreads();
    float r = part[0];
    for (int i = 1; i < (int)blockDim.x / 32; ++i) r = MAX ? fmaxf(r, part[i]) : r + part[i];
    __syncthreads();
    return r;
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------
// Whole packed matrix as fp16. Each thread writes 8 weights.
template <int BITS>
__global__ void unpack_matrix_kernel(const uint4* lo, const uint2* hi, const __half2* sm, int N, int K, __half* w) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, row = i / (K / 8);
    if (row >= N) return;
    float v[8];
    unpack8<BITS>(lo, hi, sm, K / CHUNK, row, i % (K / 8), v);
    alignas(16) __half2 h[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) h[j] = __floats2half2_rn(v[2 * j], v[2 * j + 1]);
    reinterpret_cast<uint4*>(w)[i] = *reinterpret_cast<const uint4*>(h);
}

// x[b] = row ids[b] of a packed matrix (token embeddings). blockIdx.y = b. Without ids: row 'row'.
template <int BITS>
__global__ void unpack_row_kernel(const uint4* lo, const uint2* hi, const __half2* sm, int row, const int* ids, int K, float* x) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= K) return;
    if (ids) { row = ids[blockIdx.y]; x += (size_t)blockIdx.y * K; }
    constexpr int V = Fmt<BITS>::V;
    const int C = K / CHUNK, c = k / CHUNK;
    uint32_t lw[4 * V], hw[2] = {0u, 0u};
    for (int v = 0; v < V; ++v) {
        const uint4 u = lo[(size_t)row * C * V + lo_index(c, v, C, V)];
        lw[4 * v] = u.x; lw[4 * v + 1] = u.y; lw[4 * v + 2] = u.z; lw[4 * v + 3] = u.w;
    }
    if constexpr (Fmt<BITS>::HI) { const uint2 h = hi[(size_t)row * C + c]; hw[0] = h.x; hw[1] = h.y; }
    const float2 s = __half22float2(sm[(size_t)row * C + c]);
    x[k] = s.x * (float)unpack_code<BITS>(lw, hw, k % CHUNK) + s.y;
}

// x += add (if given); out = RMSNorm(x) * g. One block per token.
__global__ void add_norm_kernel(float* x, const __half* add, const float* g, __half* out, int n, float eps) {
    __shared__ float part[32];
    const size_t at = (size_t)blockIdx.x * n;
    x += at; out += at;
    if (add) add += at;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = add ? x[i] + __half2float(add[i]) : x[i];
        x[i] = v;
        ss += v * v;
    }
    const float r = rsqrtf(block_reduce<false>(ss, part) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[i] = __float2half(x[i] * r * g[i]);
}

// Normalize one head vector and apply the rotary embedding for position pos. HD threads, one element each.
__device__ __forceinline__ float norm_rope(const __half* v, const float* g, const float* freq, float eps, int pos,
                                           float* tmp, float* part) {
    const int i = threadIdx.x;
    float e = 0.f;
    if (i < HD) e = __half2float(v[i]);
    const float r = rsqrtf(block_reduce<false>(e * e, part) / HD + eps);
    if (i < HD) tmp[i] = e * r * g[i];
    __syncthreads();
    if (i >= HD) return 0.f;
    const float a = pos * freq[i % (HD / 2)];
    return i < HD / 2 ? tmp[i] * cosf(a) - tmp[i + HD / 2] * sinf(a) : tmp[i] * cosf(a) + tmp[i - HD / 2] * sinf(a);
}

// Append keys and values to the cache. One block of HD threads per kv head (x) and token (y).
// Cache layout: [kv head][position][HD].
__global__ void kv_store_kernel(const __half* k, const __half* v, const float* kg, const float* freq, float eps,
                                int pos, int ctx, __half* K, __half* V) {
    __shared__ float tmp[HD], part[32];
    const int h = blockIdx.x, i = threadIdx.x;
    pos += blockIdx.y;
    k += (size_t)blockIdx.y * gridDim.x * HD; v += (size_t)blockIdx.y * gridDim.x * HD;
    const float e = norm_rope(k + h * HD, kg, freq, eps, pos, tmp, part);
    const size_t at = ((size_t)h * ctx + pos) * HD + i;
    K[at] = __float2half(e);
    V[at] = v[h * HD + i];
}

// Attention of the newest token over positions 0..pos. One block of 256 threads per head.
// Each warp takes every 8th position; a lane covers 4 of the HD elements.
constexpr int AW = 8;
__global__ void attn_kernel(const __half* q, const float* qg, const float* freq, float eps, int pos, int ctx,
                            int kv_ratio, const __half* K, const __half* V, __half* out) {
    extern __shared__ float smem[];
    float *sq = smem, *wacc = smem + HD, *score = smem + HD + AW * HD;
    __shared__ float part[32];
    const int h = blockIdx.x, warp = threadIdx.x / 32, lane = threadIdx.x % 32, T = pos + 1;
    const float e = norm_rope(q + h * HD, qg, freq, eps, pos, sq, part);
    __syncthreads();
    if (threadIdx.x < HD) sq[threadIdx.x] = e;
    __syncthreads();

    const uint2* k4 = reinterpret_cast<const uint2*>(K + (size_t)(h / kv_ratio) * ctx * HD) + lane;
    const uint2* v4 = reinterpret_cast<const uint2*>(V + (size_t)(h / kv_ratio) * ctx * HD) + lane;
    const float4 q4 = make_float4(sq[4 * lane], sq[4 * lane + 1], sq[4 * lane + 2], sq[4 * lane + 3]);
    float mx = -1e30f;
    for (int t = warp; t < T; t += AW) {
        const uint2 u = k4[(size_t)t * 32];
        const __half2* p = reinterpret_cast<const __half2*>(&u);
        const float2 a = __half22float2(p[0]), b = __half22float2(p[1]);
        const float s = warp_sum(q4.x * a.x + q4.y * a.y + q4.z * b.x + q4.w * b.y) * 0.08838834764831845f;  // 1/sqrt(HD)
        if (lane == 0) score[t] = s;
        mx = fmaxf(mx, s);
    }
    mx = block_reduce<true>(mx, part);
    float sum = 0.f;
    for (int t = threadIdx.x; t < T; t += AW * 32) {
        const float p = expf(score[t] - mx);
        score[t] = p;
        sum += p;
    }
    const float inv = 1.f / block_reduce<false>(sum, part);

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int t = warp; t < T; t += AW) {
        const uint2 u = v4[(size_t)t * 32];
        const __half2* p = reinterpret_cast<const __half2*>(&u);
        const float2 a = __half22float2(p[0]), b = __half22float2(p[1]);
        const float w = score[t] * inv;
        acc[0] += w * a.x; acc[1] += w * a.y; acc[2] += w * b.x; acc[3] += w * b.y;
    }
    for (int j = 0; j < 4; ++j) wacc[warp * HD + 4 * lane + j] = acc[j];
    __syncthreads();
    if (threadIdx.x < HD) {
        float s = 0.f;
        for (int w = 0; w < AW; ++w) s += wacc[w * HD + threadIdx.x];
        out[h * HD + threadIdx.x] = __float2half(s);
    }
}

// Batched attention, around two cuBLAS products per kv head: scores = q K^T and out = p V.
// Queries [token][head][HD] -> out [head][token][HD], normalized and rotated. One block per head (x) and token (y).
__global__ void query_kernel(const __half* q, const float* qg, const float* freq, float eps, int pos, __half* out) {
    __shared__ float tmp[HD], part[32];
    const int h = blockIdx.x, b = blockIdx.y;
    const float e = norm_rope(q + ((size_t)b * gridDim.x + h) * HD, qg, freq, eps, pos + b, tmp, part);
    out[((size_t)h * gridDim.y + b) * HD + threadIdx.x] = __float2half(e);
}

// p = softmax(s) over the positions a token may see. One block of 256 threads per row of T scores;
// row r belongs to token r % B, which sees positions 0..pos + r % B.
__global__ void softmax_kernel(const float* s, __half* p, int pos, int B, int T) {
    extern __shared__ float e[];
    __shared__ float part[32];
    const int n = pos + blockIdx.x % B + 1;
    s += (size_t)blockIdx.x * T; p += (size_t)blockIdx.x * T;
    float mx = -1e30f, sum = 0.f;
    for (int t = threadIdx.x; t < n; t += blockDim.x) { const float v = s[t]; e[t] = v; mx = fmaxf(mx, v); }
    mx = block_reduce<true>(mx, part);
    for (int t = threadIdx.x; t < n; t += blockDim.x) { const float v = expf(e[t] - mx); e[t] = v; sum += v; }
    const float inv = 1.f / block_reduce<false>(sum, part);
    for (int t = threadIdx.x; t < T; t += blockDim.x) p[t] = __float2half(t < n ? e[t] * inv : 0.f);
}

// [head][token][HD] -> [token][head][HD]. One block of HD threads per head (x) and token (y).
__global__ void gather_heads_kernel(const __half* in, __half* out) {
    out[((size_t)blockIdx.y * gridDim.x + blockIdx.x) * HD + threadIdx.x] =
        in[((size_t)blockIdx.x * gridDim.y + blockIdx.y) * HD + threadIdx.x];
}

// out = silu(g) * u
__global__ void silu_mul_kernel(const __half* g, const __half* u, __half* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = __half2float(g[i]);
    out[i] = __float2half(a / (1.f + expf(-a)) * __half2float(u[i]));
}

// Greedy choice and loss of a target token. One block.
struct Stats { int best; float nll; };
__global__ void stats_kernel(const __half* logits, int n, int target, Stats* out) {
    __shared__ float part[32];
    __shared__ int best;
    float mx = -1e30f;
    int at = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = __half2float(logits[i]);
        if (v > mx) { mx = v; at = i; }
    }
    const float top = block_reduce<true>(mx, part);
    if (threadIdx.x == 0) best = n;
    __syncthreads();
    if (mx == top) atomicMin(&best, at);
    float sum = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) sum += expf(__half2float(logits[i]) - top);
    sum = block_reduce<false>(sum, part);
    if (threadIdx.x == 0) {
        out->best = best;
        out->nll = top + logf(sum) - __half2float(logits[target]);
    }
}

// ---------------------------------------------------------------------------
// Host
// ---------------------------------------------------------------------------
struct Mat {
    int bits = 0, N = 0, K = 0, cfg = 7;
    uint4* lo = nullptr; uint2* hi = nullptr; __half2* sm = nullptr;
    void mul(const __half* x, __half* y) const { gemv_lowbit(bits, cfg, lo, hi, sm, x, y, N, K); }
};

struct Layer {
    float *in_norm, *q_norm, *k_norm, *post_norm;
    Mat q, k, v, o, gate, up, down;
    __half *K, *V;
};

struct Model {
    int vocab, hidden, ffn, layers, heads, kv_heads, head_dim, bits, head_bits, pad;
    float theta, eps;
    std::vector<Layer> L;
    float* norm;
    Mat head;
    int ctx;
    size_t weight_bytes = 0, keep_free = 0;
    float *x, *freq;
    __half *h, *qv, *kv, *vv, *av, *d, *gv, *uv, *mv, *logits;
    Stats* stats;
    int batch, *tokens;       // batched reading
    __half *w, *rq, *ao, *prob;
    float* score;
    size_t max_scores;
    cublasHandle_t blas;

    FILE* f;
    template <class T> T* read(size_t n) {
        std::vector<T> tmp(n);
        if (fread(tmp.data(), sizeof(T), n, f) != n) { fprintf(stderr, "model file is truncated\n"); exit(1); }
        T* p;
        CK(cudaMalloc(&p, n * sizeof(T)));
        CK(cudaMemcpy(p, tmp.data(), n * sizeof(T), cudaMemcpyHostToDevice));
        weight_bytes += n * sizeof(T);
        return p;
    }
    Mat matrix(int b, int N, int K) {
        Mat m;
        m.bits = b; m.N = N; m.K = K;
        const size_t C = (size_t)N * (K / CHUNK);
        m.lo = read<uint4>(C * (b == 4 ? 2 : 1));
        if (b == 3) m.hi = read<uint2>(C);
        m.sm = read<__half2>(C);
        return m;
    }
    template <class T> T* buffer(size_t n) {
        T* p;
        CK(cudaMalloc(&p, n * sizeof(T)));
        CK(cudaMemset(p, 0, n * sizeof(T)));
        return p;
    }

    void load(const char* path, int context) {
        f = fopen(path, "rb");
        char magic[4];
        if (!f || fread(magic, 1, 4, f) != 4 || memcmp(magic, "LBQ1", 4) || fread(&vocab, 4, 12, f) != 12) {
            fprintf(stderr, "cannot read %s\n", path); exit(1);
        }
        if (head_dim != HD) { fprintf(stderr, "head_dim %d is not supported\n", head_dim); exit(1); }
        ctx = context;
        batch = std::min(BATCH, ctx);
        const int qd = heads * HD, kd = kv_heads * HD;
        const size_t max_w = (size_t)std::max(ffn, qd) * hidden, B = batch;
        max_scores = (size_t)heads / kv_heads * B * ctx;   // at least one kv head at a time
        const double scratch = 2.0 * max_w + 6.0 * max_scores + 2.0 * B * (4.0 * hidden + 4.0 * qd + 2.0 * kd + 3.0 * ffn);
        size_t free_b, total;
        CK(cudaMemGetInfo(&free_b, &total));
        std::ifstream whole(path, std::ios::binary | std::ios::ate);   // ftell is 32-bit on Windows
        const double need = (double)whole.tellg() + 4.0 * layers * kd * ctx + scratch + (64 << 20) + keep_free;
        if (need > free_b) {
            fprintf(stderr, "not enough GPU memory: this needs %.1f GB and %.1f GB is free\n", need / (1 << 30), free_b / (double)(1 << 30));
            exit(1);
        }
        L.resize(layers);
        for (Layer& l : L) {
            l.in_norm = read<float>(hidden);
            l.q = matrix(bits, qd, hidden); l.k = matrix(bits, kd, hidden); l.v = matrix(bits, kd, hidden);
            l.q_norm = read<float>(HD); l.k_norm = read<float>(HD);
            l.o = matrix(bits, hidden, qd);
            l.post_norm = read<float>(hidden);
            l.gate = matrix(bits, ffn, hidden); l.up = matrix(bits, ffn, hidden); l.down = matrix(bits, hidden, ffn);
            l.K = buffer<__half>((size_t)kd * ctx); l.V = buffer<__half>((size_t)kd * ctx);
        }
        norm = read<float>(hidden);
        head = matrix(head_bits, vocab, hidden);
        if (fgetc(f) != EOF) { fprintf(stderr, "model file has extra data\n"); exit(1); }
        fclose(f);
        x = buffer<float>(B * hidden);
        h = buffer<__half>(B * hidden); d = buffer<__half>(B * hidden);
        qv = buffer<__half>(B * qd); av = buffer<__half>(B * qd); kv = buffer<__half>(B * kd); vv = buffer<__half>(B * kd);
        gv = buffer<__half>(B * ffn); uv = buffer<__half>(B * ffn); mv = buffer<__half>(B * ffn);
        w = buffer<__half>(max_w);
        rq = buffer<__half>(B * qd); ao = buffer<__half>(B * qd);
        score = buffer<float>(max_scores); prob = buffer<__half>(max_scores);
        tokens = buffer<int>(B);
        CB(cublasCreate(&blas));
        logits = buffer<__half>(vocab);
        stats = buffer<Stats>(1);
        std::vector<float> fr(HD / 2);
        for (int i = 0; i < HD / 2; ++i) fr[i] = std::pow((double)theta, -2.0 * i / HD);
        freq = buffer<float>(HD / 2);
        CK(cudaMemcpy(freq, fr.data(), fr.size() * 4, cudaMemcpyHostToDevice));
        tune();
    }

    // Pick the fastest launch configuration for each matrix shape, timed over all layers' matrices.
    void tune() {
        std::vector<std::vector<Mat*>> groups(6);
        for (Layer& l : L) {
            groups[0].push_back(&l.q);
            groups[1].push_back(&l.k); groups[1].push_back(&l.v);
            groups[2].push_back(&l.o);
            groups[3].push_back(&l.gate); groups[3].push_back(&l.up);
            groups[4].push_back(&l.down);
        }
        groups[5].push_back(&head);
        const int maxn = std::max(std::max(vocab, ffn), heads * HD), maxk = std::max(std::max(hidden, ffn), heads * HD);
        __half *tx = buffer<__half>(maxk), *ty = buffer<__half>(maxn);
        cudaEvent_t a, b;
        CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
        double total = 0;
        for (auto& g : groups) {
            float best = 1e30f;
            int cfg = 0;
            for (int c = 0; c < kNumConfigs; ++c) {
                const int reps = g.size() == 1 ? 20 : 3;
                float ms = 0;
                for (int r = 0; r <= reps; ++r) {   // first round is warm-up
                    if (r == 1) CK(cudaEventRecord(a));
                    for (Mat* m : g) { m->cfg = c; m->mul(tx, ty); }
                }
                CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
                CK(cudaEventElapsedTime(&ms, a, b)); CK(cudaGetLastError());
                if (ms / reps < best) { best = ms / reps; cfg = c; }
            }
            for (Mat* m : g) m->cfg = cfg;
            total += best;
            printf("  %6dx%-5d int%d  %7.1f us each, %dx%d\n", g[0]->N, g[0]->K, g[0]->bits, 1000 * best / g.size(),
                   kConfigs[cfg].rows_per_warp, kConfigs[cfg].warps);
        }
        printf("  weight products per token: %.2f ms\n", total);
        cudaEventDestroy(a); cudaEventDestroy(b);
        cudaFree(tx); cudaFree(ty);
    }

    // Y[b] = m X[b] for B vectors: unpack the matrix, then a cuBLAS product with fp32 accumulation.
    void mul_batch(const Mat& m, const __half* X, __half* Y, int B) {
        const int blocks = (int)(((size_t)m.N * m.K / 8 + 255) / 256);
        switch (m.bits) {
            case 4: unpack_matrix_kernel<4><<<blocks, 256>>>(m.lo, m.hi, m.sm, m.N, m.K, w); break;
            case 3: unpack_matrix_kernel<3><<<blocks, 256>>>(m.lo, m.hi, m.sm, m.N, m.K, w); break;
            default: unpack_matrix_kernel<2><<<blocks, 256>>>(m.lo, m.hi, m.sm, m.N, m.K, w);
        }
        const float one = 1.f, zero = 0.f;   // rows here are columns for cuBLAS
        CB(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, m.N, B, m.K, &one, w, CUDA_R_16F, m.K, X, CUDA_R_16F, m.K,
                        &zero, Y, CUDA_R_16F, m.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }

    // Attention of B new tokens, as many kv heads at once as the score buffer holds.
    void attention_batch(const Layer& l, int pos, int B) {
        const int T = pos + B, ratio = heads / kv_heads, rows = ratio * B;
        const float scale = 0.08838834764831845f, one = 1.f, zero = 0.f;   // 1/sqrt(HD)
        const long long each = (long long)rows * T, cache = (long long)ctx * HD, vecs = (long long)rows * HD;
        const int at_once = (int)std::min<long long>(kv_heads, max_scores / each);
        query_kernel<<<dim3(heads, B), HD>>>(qv, l.q_norm, freq, eps, pos, rq);
        for (int g = 0; g < kv_heads; g += at_once) {
            const int G = std::min(at_once, kv_heads - g);
            CB(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, T, rows, HD, &scale, l.K + g * cache, CUDA_R_16F, HD, cache,
                                          rq + g * vecs, CUDA_R_16F, HD, vecs, &zero, score, CUDA_R_32F, T, each, G,
                                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            softmax_kernel<<<G * rows, 256, T * sizeof(float)>>>(score, prob, pos, B, T);
            CB(cublasGemmStridedBatchedEx(blas, CUBLAS_OP_N, CUBLAS_OP_N, HD, rows, T, &one, l.V + g * cache, CUDA_R_16F, HD, cache,
                                          prob, CUDA_R_16F, T, each, &zero, ao + g * vecs, CUDA_R_16F, HD, vecs, G,
                                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        }
        gather_heads_kernel<<<dim3(heads, B), HD>>>(ao, av);
    }

    // Only fill the cache with n tokens from position pos. Does not wait for the GPU.
    void read_tokens(const int* ids, int n, int pos, int min_batch = MIN_BATCH) {
        while (n > 0) {
            const int B = std::min(n, batch);
            if (B < min_batch) {
                step(*ids++, pos++, 0, true); --n;
                continue;
            }
            CK(cudaMemcpy(tokens, ids, B * sizeof(int), cudaMemcpyHostToDevice));
            embed(0, tokens, B);
            const __half* add = nullptr;
            for (const Layer& l : L) {
                add_norm_kernel<<<B, 512>>>(x, add, l.in_norm, h, hidden, eps);
                mul_batch(l.k, h, kv, B); mul_batch(l.v, h, vv, B);
                kv_store_kernel<<<dim3(kv_heads, B), HD>>>(kv, vv, l.k_norm, freq, eps, pos, ctx, l.K, l.V);
                if (&l == &L.back()) break;   // nothing reads the rest
                mul_batch(l.q, h, qv, B);
                attention_batch(l, pos, B);
                mul_batch(l.o, av, d, B);
                add_norm_kernel<<<B, 512>>>(x, d, l.post_norm, h, hidden, eps);
                mul_batch(l.gate, h, gv, B); mul_batch(l.up, h, uv, B);
                silu_mul_kernel<<<(int)(((size_t)ffn * B + 255) / 256), 256>>>(gv, uv, mv, ffn * B);
                mul_batch(l.down, mv, d, B);
                add = d;
            }
            CK(cudaGetLastError());
            ids += B; pos += B; n -= B;
        }
    }

    // Embeddings of one token, or of B tokens given on the GPU.
    void embed(int token, const int* ids, int B) {
        const dim3 grid((hidden + 255) / 256, B);
        switch (head_bits) {
            case 4: unpack_row_kernel<4><<<grid, 256>>>(head.lo, head.hi, head.sm, token, ids, hidden, x); break;
            case 3: unpack_row_kernel<3><<<grid, 256>>>(head.lo, head.hi, head.sm, token, ids, hidden, x); break;
            default: unpack_row_kernel<2><<<grid, 256>>>(head.lo, head.hi, head.sm, token, ids, hidden, x);
        }
    }

    // Process one token at position pos. target: token whose loss is reported.
    // read_only: only fill the cache. Skips the lm_head and does not wait for the GPU.
    Stats step(int token, int pos, int target = 0, bool read_only = false) {
        const int ffn_blocks = (ffn + 255) / 256;
        embed(token, nullptr, 1);
        const size_t attn_smem = (HD + AW * HD + pos + 1) * sizeof(float);
        const __half* add = nullptr;
        for (const Layer& l : L) {
            add_norm_kernel<<<1, 512>>>(x, add, l.in_norm, h, hidden, eps);
            l.q.mul(h, qv); l.k.mul(h, kv); l.v.mul(h, vv);
            kv_store_kernel<<<kv_heads, HD>>>(kv, vv, l.k_norm, freq, eps, pos, ctx, l.K, l.V);
            if (read_only && &l == &L.back()) break;   // nothing reads the rest
            attn_kernel<<<heads, AW * 32, attn_smem>>>(qv, l.q_norm, freq, eps, pos, ctx, heads / kv_heads, l.K, l.V, av);
            l.o.mul(av, d);
            add_norm_kernel<<<1, 512>>>(x, d, l.post_norm, h, hidden, eps);
            l.gate.mul(h, gv); l.up.mul(h, uv);
            silu_mul_kernel<<<ffn_blocks, 256>>>(gv, uv, mv, ffn);
            l.down.mul(mv, d);
            add = d;
        }
        if (read_only) return {};
        add_norm_kernel<<<1, 512>>>(x, add, norm, h, hidden, eps);
        head.mul(h, logits);
        stats_kernel<<<1, 1024>>>(logits, vocab, target, stats);
        Stats s;
        CK(cudaMemcpy(&s, stats, sizeof s, cudaMemcpyDeviceToHost));
        CK(cudaGetLastError());
        return s;
    }
};

static std::vector<int> read_ids(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END);
    std::vector<int> v(ftell(f) / 4);
    rewind(f);
    if (fread(v.data(), 4, v.size(), f) != v.size()) { fprintf(stderr, "cannot read %s\n", path); exit(1); }
    fclose(f);
    return v;
}

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Pick a token from the logits of the last step: the top_k most likely, cut to a total chance of top_p.
static int sample(const Model& m, float temp, float top_p, int top_k, std::mt19937& rng) {
    static std::vector<__half> raw;
    raw.resize(m.vocab);
    CK(cudaMemcpy(raw.data(), m.logits, m.vocab * sizeof(__half), cudaMemcpyDeviceToHost));
    std::vector<std::pair<float, int>> best;   // min-heap of the top_k
    const auto more = std::greater<std::pair<float, int>>();
    for (int i = 0; i < m.vocab; ++i) {
        const float v = __half2float(raw[i]);
        if ((int)best.size() == top_k) {
            if (!(v > best[0].first)) continue;
            std::pop_heap(best.begin(), best.end(), more);
            best.pop_back();
        }
        best.emplace_back(v, i);
        std::push_heap(best.begin(), best.end(), more);
    }
    std::sort(best.begin(), best.end(), more);
    std::vector<double> p;
    double sum = 0, kept = 0;
    for (auto& b : best) { p.push_back(std::exp((b.first - best[0].first) / (double)temp)); sum += p.back(); }
    size_t n = 0;
    while (n < p.size() && (n == 0 || kept < top_p * sum)) kept += p[n++];
    double r = std::uniform_real_distribution<double>(0, kept)(rng);
    for (size_t i = 0; i < n; ++i) if ((r -= p[i]) < 0) return best[i].second;
    return best[0].second;
}

// One request per line, one answer per line:
//   F POS ID...                     read tokens into the cache from position POS  ->  OK
//   N POS ID TEMP TOP_P TOP_K       read one token and choose the next one        ->  T ID
// TEMP 0 is greedy. A bad request answers E and a message. Ends with the input.
static int serve(Model& m) {
    std::mt19937 rng(std::random_device{}());
    printf("READY %d\n", m.ctx);
    fflush(stdout);
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        char cmd = 0;
        int pos = -1, id = -1;
        in >> cmd >> pos;
        const auto ok = [&] { return pos >= 0 && pos < m.ctx && id >= 0 && id < m.vocab; };
        if (cmd == 'F') {
            const int from = pos;
            bool good = true;
            std::vector<int> ids;
            while (good && in >> id) { good = ok(); ids.push_back(id); ++pos; }
            if (good) m.read_tokens(ids.data(), (int)ids.size(), from);
            CK(cudaDeviceSynchronize());
            puts(good ? "OK" : "E position or token out of range");
        } else if (cmd == 'N') {
            float temp = 0, top_p = 1;
            int top_k = 1;
            if (!(in >> id >> temp >> top_p >> top_k) || !ok() || temp < 0 || top_k < 1) {
                puts("E bad request");
            } else {
                const int best = m.step(id, pos).best;
                printf("T %d\n", temp > 0 ? sample(m, temp, top_p, top_k, rng) : best);
            }
        } else {
            puts("E unknown request");
        }
        fflush(stdout);
    }
    return 0;
}

// Prints: GPU <index> <total bytes> <GB/s of a device copy, read plus write> <name>
static int info() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) { fprintf(stderr, "no NVIDIA GPU found\n"); return 1; }
    for (int g = 0; g < n; ++g) {
        CK(cudaSetDevice(g));
        cudaDeviceProp p;
        CK(cudaGetDeviceProperties(&p, g));
        size_t free_b = 0, total = 0;
        CK(cudaMemGetInfo(&free_b, &total));
        // Buffers far larger than any L2 cache, smaller when a model already fills the GPU.
        size_t bytes = std::min<size_t>(256u << 20, free_b / 4);
        double best = 0;
        char *a, *b;
        if (bytes >= (64u << 20) && cudaMalloc(&a, bytes) == cudaSuccess) {
            if (cudaMalloc(&b, bytes) == cudaSuccess) {
                CK(cudaMemset(a, 1, bytes));
                cudaEvent_t s, e;
                CK(cudaEventCreate(&s)); CK(cudaEventCreate(&e));
                for (int i = 0; i < 10; ++i) {
                    float ms = 0;
                    CK(cudaEventRecord(s)); CK(cudaMemcpy(b, a, bytes, cudaMemcpyDeviceToDevice)); CK(cudaEventRecord(e));
                    CK(cudaEventSynchronize(e)); CK(cudaEventElapsedTime(&ms, s, e));
                    best = std::max(best, 2.0 * bytes / (ms * 1e6));
                }
                cudaFree(b);
            }
            cudaFree(a);
        }
        printf("GPU %d %zu %.0f %s\n", g, total, best, p.name);
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 2 && !strcmp(argv[1], "info")) return info();
    const std::string mode = argc > 2 ? argv[2] : "";
    const bool gen = mode == "gen" && argc == 6, nll = mode == "nll" && argc >= 4, bench = mode == "bench";
    const bool serving = mode == "serve" && argc >= 4, reading = mode == "read" && argc >= 4;
    const bool compare = mode == "compare" && argc >= 4;
    if (!gen && !nll && !bench && !serving && !reading && !compare) {
        fprintf(stderr, "usage: %s MODEL bench [N] [REPS] | gen IDS N OUT | nll WINDOWS [MAXW] | read N [REPS] | compare WINDOWS [MAXW] | serve CTX [KEEP_MB]\n       %s info\n", argv[0], argv[0]);
        return 2;
    }
    std::vector<int> ids;
    if (gen || nll || compare) ids = read_ids(argv[3]);
    const int bench_n = bench && argc > 3 ? atoi(argv[3]) : 128, reps = bench && argc > 4 ? atoi(argv[4]) : 5;
    const int read_n = reading ? atoi(argv[3]) : 0, read_reps = reading && argc > 4 ? std::max(1, atoi(argv[4])) : 5;
    const int gen_n = gen ? atoi(argv[4]) : 0;
    if ((gen && (ids.empty() || gen_n < 1)) || ((nll || compare) && (ids.size() < 2 || ids.size() != 2 + (size_t)ids[0] * ids[1]))) {
        fprintf(stderr, "bad input file or count\n");
        return 2;
    }
    const int ctx = serving || reading ? atoi(argv[3]) : bench ? bench_n : gen ? (int)ids.size() + gen_n : ids[1];
    if (ctx < 1 || ctx > MAX_CTX) { fprintf(stderr, "context %d is not supported\n", ctx); return 2; }

    Model m;
    m.keep_free = serving && argc > 4 ? (size_t)std::max(0, atoi(argv[4])) << 20 : 0;
    m.load(argv[1], ctx);
    printf("%d layers, int%d, embedding/lm_head int%d, %.2f GB weights\n", m.layers, m.bits, m.head_bits, m.weight_bytes / 1e9);

    if (serving) return serve(m);
    if (bench) {
        double sum = 0, sq = 0;
        for (int r = -1; r < reps; ++r) {   // one warm-up run
            const double t0 = now();
            int tok = 9707;
            for (int i = 0; i < bench_n; ++i) tok = m.step(tok, i).best;
            const double tps = bench_n / (now() - t0);
            if (r >= 0) { sum += tps; sq += tps * tps; }
        }
        const double mean = sum / reps;
        printf("BENCH tg%d: %.2f +- %.2f tokens/s\n", bench_n, mean, std::sqrt(std::max(0.0, sq / reps - mean * mean)));
    } else if (reading) {
        // From an empty context to the first new token, like llama-bench -p.
        std::mt19937 rng(1);
        std::vector<int> t(read_n);
        for (int& i : t) i = rng() % 150000;
        for (const int least : {1, 1 << 30}) {
            if (least > 1 && read_n > 64) break;   // one at a time, only for short prompts
            double sum = 0, sq = 0;
            for (int r = -1; r < read_reps; ++r) {
                CK(cudaDeviceSynchronize());
                const double t0 = now();
                m.read_tokens(t.data(), read_n - 1, 0, least);
                m.step(t[read_n - 1], read_n - 1);
                const double tps = read_n / (now() - t0);
                if (r >= 0) { sum += tps; sq += tps * tps; }
            }
            const double mean = sum / read_reps;
            printf("READ pp%d %s: %.2f +- %.2f tokens/s, %.1f ms\n", read_n, least > 1 ? "one at a time" : "batched", mean,
                   std::sqrt(std::max(0.0, sq / read_reps - mean * mean)), 1000 * read_n / mean);
        }
    } else if (compare) {
        // Read the first half both ways, then score the second half one token at a time.
        const int W = argc > 4 ? std::min(atoi(argv[4]), ids[0]) : ids[0], T = ids[1], H = T / 2;
        for (int w = 0; w < W; ++w) {
            const int* t = &ids[2 + (size_t)w * T];
            std::vector<Stats> s[2];
            for (int way = 0; way < 2; ++way) {
                if (way == 0) for (int i = 0; i < H; ++i) m.step(t[i], i, 0, true);
                else { m.read_tokens(t, H / 3, 0, 1); m.read_tokens(t + H / 3, H - H / 3, H / 3, 1); }   // uneven pieces
                for (int i = H; i + 1 < T; ++i) s[way].push_back(m.step(t[i], i, t[i + 1]));
            }
            double a = 0, b = 0, diff = 0, first = 0;
            int same = 0;
            const int n = (int)s[0].size(), near = std::min(n, 32);
            for (int i = 0; i < n; ++i) {
                const double e = std::fabs(s[0][i].nll - s[1][i].nll);
                a += s[0][i].nll; b += s[1][i].nll; diff += e; same += s[0][i].best == s[1][i].best;
                if (i < near) first += e;
            }
            printf("COMPARE %d loss one at a time %.5f batched %.5f, mean change per token %.4f (first %d: %.4f), same choice %.1f%%\n",
                   w, a / n, b / n, diff / n, near, first / near, 100.0 * same / n);
            fflush(stdout);
        }
    } else if (gen) {
        int tok = 0, n = 0;
        m.read_tokens(ids.data(), (int)ids.size() - 1, 0);
        tok = m.step(ids.back(), (int)ids.size() - 1).best;
        std::vector<int> out;
        const double t0 = now();
        while (true) {
            out.push_back(tok);
            if (tok == 151643 || tok == 151645 || (int)out.size() == gen_n) break;   // end-of-text tokens
            tok = m.step(tok, (int)ids.size() + n++).best;
        }
        printf("generated %d tokens, %.1f tokens/s\n", (int)out.size(), n / (now() - t0));
        FILE* f = fopen(argv[5], "wb");
        if (!f || fwrite(out.data(), 4, out.size(), f) != out.size()) { fprintf(stderr, "cannot write %s\n", argv[5]); return 1; }
        fclose(f);
    } else {
        const int W = argc > 4 ? std::min(atoi(argv[4]), ids[0]) : ids[0], T = ids[1];
        double all = 0;
        for (int w = 0; w < W; ++w) {
            const int* t = &ids[2 + (size_t)w * T];
            double s = 0;
            for (int i = 0; i + 1 < T; ++i) s += m.step(t[i], i, t[i + 1]).nll;
            printf("NLL %d %.6f\n", w, s / (T - 1));
            fflush(stdout);
            all += s / (T - 1);
        }
        printf("PPL %.4f over %d windows of %d tokens\n", std::exp(all / W), W, T);
    }
    return 0;
}
