// Qwen3 text generation with every weight matrix running through the lowbit kernel.
//
//   run_qwen MODEL bench [N] [REPS]      decode speed, N tokens from an empty context
//   run_qwen MODEL gen IDS N OUT         greedy generation; IDS/OUT are raw int32 token ids
//   run_qwen MODEL nll WINDOWS [MAXW]    mean loss per window (file: int32 count, length, ids)
//
// Models are written by quality/export.py. Batch 1, one token at a time: a prompt
// is processed at decode speed. Residual stream is fp32, matrix inputs/outputs fp16.
#include "../include/kernels.cuh"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace lowbit;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

constexpr int HD = 128;  // head dimension of all Qwen3 models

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
// x = row of a packed matrix (token embedding).
template <int BITS>
__global__ void unpack_row_kernel(const uint4* lo, const uint2* hi, const __half2* sm, int row, int K, float* x) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= K) return;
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

// x += add (if given); out = RMSNorm(x) * g. One block.
__global__ void add_norm_kernel(float* x, const __half* add, const float* g, __half* out, int n, float eps) {
    __shared__ float part[32];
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

// Append this token's keys and values to the cache. One block of HD threads per kv head.
// Cache layout: [kv head][position][HD].
__global__ void kv_store_kernel(const __half* k, const __half* v, const float* kg, const float* freq, float eps,
                                int pos, int ctx, __half* K, __half* V) {
    __shared__ float tmp[HD], part[32];
    const int h = blockIdx.x, i = threadIdx.x;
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
    size_t weight_bytes = 0;
    float *x, *freq;
    __half *h, *qv, *kv, *vv, *av, *d, *gv, *uv, *mv, *logits;
    Stats* stats;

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
        const int qd = heads * HD, kd = kv_heads * HD;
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
        x = buffer<float>(hidden);
        h = buffer<__half>(hidden); d = buffer<__half>(hidden);
        qv = buffer<__half>(qd); av = buffer<__half>(qd); kv = buffer<__half>(kd); vv = buffer<__half>(kd);
        gv = buffer<__half>(ffn); uv = buffer<__half>(ffn); mv = buffer<__half>(ffn);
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

    // Process one token at position pos. target: token whose loss is reported.
    Stats step(int token, int pos, int target = 0) {
        const int row_blocks = (hidden + 255) / 256, ffn_blocks = (ffn + 255) / 256;
        switch (head_bits) {
            case 4: unpack_row_kernel<4><<<row_blocks, 256>>>(head.lo, head.hi, head.sm, token, hidden, x); break;
            case 3: unpack_row_kernel<3><<<row_blocks, 256>>>(head.lo, head.hi, head.sm, token, hidden, x); break;
            default: unpack_row_kernel<2><<<row_blocks, 256>>>(head.lo, head.hi, head.sm, token, hidden, x);
        }
        const size_t attn_smem = (HD + AW * HD + pos + 1) * sizeof(float);
        const __half* add = nullptr;
        for (const Layer& l : L) {
            add_norm_kernel<<<1, 512>>>(x, add, l.in_norm, h, hidden, eps);
            l.q.mul(h, qv); l.k.mul(h, kv); l.v.mul(h, vv);
            kv_store_kernel<<<kv_heads, HD>>>(kv, vv, l.k_norm, freq, eps, pos, ctx, l.K, l.V);
            attn_kernel<<<heads, AW * 32, attn_smem>>>(qv, l.q_norm, freq, eps, pos, ctx, heads / kv_heads, l.K, l.V, av);
            l.o.mul(av, d);
            add_norm_kernel<<<1, 512>>>(x, d, l.post_norm, h, hidden, eps);
            l.gate.mul(h, gv); l.up.mul(h, uv);
            silu_mul_kernel<<<ffn_blocks, 256>>>(gv, uv, mv, ffn);
            l.down.mul(mv, d);
            add = d;
        }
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

int main(int argc, char** argv) {
    const std::string mode = argc > 2 ? argv[2] : "";
    const bool gen = mode == "gen" && argc == 6, nll = mode == "nll" && argc >= 4, bench = mode == "bench";
    if (!gen && !nll && !bench) {
        fprintf(stderr, "usage: %s MODEL bench [N] [REPS] | gen IDS N OUT | nll WINDOWS [MAXW]\n", argv[0]);
        return 2;
    }
    std::vector<int> ids;
    if (gen || nll) ids = read_ids(argv[3]);
    const int bench_n = bench && argc > 3 ? atoi(argv[3]) : 128, reps = bench && argc > 4 ? atoi(argv[4]) : 5;
    const int gen_n = gen ? atoi(argv[4]) : 0;
    if ((gen && (ids.empty() || gen_n < 1)) || (nll && (ids.size() < 2 || ids.size() != 2 + (size_t)ids[0] * ids[1]))) {
        fprintf(stderr, "bad input file or count\n");
        return 2;
    }
    const int ctx = bench ? bench_n : gen ? (int)ids.size() + gen_n : ids[1];
    if (ctx < 1 || ctx > 8192) { fprintf(stderr, "context %d is not supported\n", ctx); return 2; }

    Model m;
    m.load(argv[1], ctx);
    printf("%d layers, int%d, embedding/lm_head int%d, %.2f GB weights\n", m.layers, m.bits, m.head_bits, m.weight_bytes / 1e9);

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
    } else if (gen) {
        int tok = 0, n = 0;
        for (size_t i = 0; i < ids.size(); ++i) tok = m.step(ids[i], (int)i).best;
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
