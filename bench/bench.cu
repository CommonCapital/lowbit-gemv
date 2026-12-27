// lowbit-gemv benchmark:
//   * correctness of every kernel config vs CPU reference
//   * autotuning (rows-per-warp x warps-per-block) per GPU, shape and bit-width
//   * speed vs cuBLAS FP16 GEMV (what PyTorch uses for unquantized decode)
//   * achieved memory bandwidth vs measured device copy bandwidth
//   * estimated per-token decode time for a Llama-3-8B-shaped model
//
// Timing rotates through enough weight copies to defeat the L2 cache, so
// numbers reflect real DRAM streaming like during actual model inference.
#include "../include/kernels.cuh"
#include <cublas_v2.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

using namespace lowbit;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)
#define CB(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)s_, __FILE__, __LINE__); exit(1); } } while (0)

struct Shape { const char* name; int N, K, per_layer; };
// Llama-3-8B / Llama-3.1-8B decoder layer (hidden 4096, GQA 8 KV heads, MLP 14336)
static const Shape kShapes[] = {
    {"attn q/o   4096x4096 ", 4096, 4096, 2},
    {"attn k/v   1024x4096 ", 1024, 4096, 2},
    {"mlp gate/up 14336x4096", 14336, 4096, 2},
    {"mlp down   4096x14336", 4096, 14336, 1},
};
static const int kLayers = 32;
static const size_t kRotateBytes = 96ull << 20;  // > 20x T4 L2

template <class F>
static float time_us(F&& fn, int iters) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    for (int i = 0; i < 10; ++i) fn(i);
    CK(cudaEventRecord(a));
    for (int i = 0; i < iters; ++i) fn(i);
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, a, b));
    CK(cudaGetLastError());
    cudaEventDestroy(a); cudaEventDestroy(b);
    return ms * 1000.f / iters;
}

static double copy_bandwidth_gbs() {
    const size_t bytes = 256ull << 20;
    void *src, *dst;
    CK(cudaMalloc(&src, bytes)); CK(cudaMalloc(&dst, bytes));
    CK(cudaMemset(src, 1, bytes));
    float us = time_us([&](int) { cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice); }, 20);
    cudaFree(src); cudaFree(dst);
    return 2.0 * bytes / (us * 1e-6) / 1e9;  // read + write
}

struct DevPacked {
    std::vector<uint4*> lo; std::vector<uint2*> hi; std::vector<__half2*> sm;
    size_t bytes = 0;
    void free_all() { for (auto p : lo) cudaFree(p); for (auto p : hi) cudaFree(p); for (auto p : sm) cudaFree(p); }
};

static DevPacked upload(const Packed& P) {
    DevPacked D;
    D.bytes = P.bytes();
    const int copies = (int)std::max<size_t>(1, std::min<size_t>(64, kRotateBytes / D.bytes + 1));
    for (int i = 0; i < copies; ++i) {
        uint4* lo; uint2* hi = nullptr; __half2* sm;
        CK(cudaMalloc(&lo, P.lo.size() * sizeof(uint4)));
        CK(cudaMemcpy(lo, P.lo.data(), P.lo.size() * sizeof(uint4), cudaMemcpyHostToDevice));
        if (!P.hi.empty()) {
            CK(cudaMalloc(&hi, P.hi.size() * sizeof(uint2)));
            CK(cudaMemcpy(hi, P.hi.data(), P.hi.size() * sizeof(uint2), cudaMemcpyHostToDevice));
        }
        CK(cudaMalloc(&sm, P.sm.size() * sizeof(__half2)));
        CK(cudaMemcpy(sm, P.sm.data(), P.sm.size() * sizeof(__half2), cudaMemcpyHostToDevice));
        D.lo.push_back(lo); D.hi.push_back(hi); D.sm.push_back(sm);
    }
    return D;
}

// Reference: exact double-precision dot of dequantized weights with fp16 x.
static std::vector<double> reference(const std::vector<float>& deq, const std::vector<float>& x, int N, int K) {
    std::vector<double> y(N);
    for (int n = 0; n < N; ++n) {
        double s = 0;
        const float* w = &deq[(size_t)n * K];
        for (int k = 0; k < K; ++k) s += (double)w[k] * x[k];
        y[n] = s;
    }
    return y;
}

static double rms_rel_err(const std::vector<__half>& got, const std::vector<double>& ref) {
    double se = 0, ss = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double g = __half2float(got[i]);
        if (!std::isfinite(g)) return 1e9;
        se += (g - ref[i]) * (g - ref[i]);
        ss += ref[i] * ref[i];
    }
    return std::sqrt(se / ss);
}

int main(int argc, char** argv) {
    const int iters = argc > 1 ? atoi(argv[1]) : 200;
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    const double peak_copy = copy_bandwidth_gbs();
    printf("GPU: %s | SMs %d | L2 %.1f MB | sm_%d%d\n", prop.name, prop.multiProcessorCount,
           prop.l2CacheSize / 1048576.0, prop.major, prop.minor);
    printf("Measured device copy bandwidth: %.1f GB/s (practical DRAM ceiling)\n\n", peak_copy);

    cublasHandle_t h;
    CB(cublasCreate(&h));

    std::mt19937 rng(42);
    std::normal_distribution<float> wd(0.f, 0.02f), xd(0.f, 1.f);

    double tok_us_fp16 = 0, tok_us[5] = {0, 0, 0, 0, 0};
    bool all_ok = true;
    FILE* csv = fopen("results.csv", "w");
    fprintf(csv, "gpu,shape,N,K,format,bpw,time_us,GBps,pct_of_copy_bw,speedup_vs_fp16,rms_err,best_cfg\n");

    printf("%-23s %-6s %5s %9s %8s %7s %9s %9s %s\n", "shape", "format", "bpw", "time(us)", "GB/s",
           "%peak", "vs fp16", "rms err", "cfg(rows x warps)");
    printf("%s\n", std::string(104, '-').c_str());

    for (const Shape& sh : kShapes) {
        const int N = sh.N, K = sh.K;
        std::vector<float> W((size_t)N * K), x(K);
        for (auto& w : W) w = wd(rng);
        std::vector<__half> xh(K);
        for (int k = 0; k < K; ++k) { xh[k] = __float2half(xd(rng)); x[k] = __half2float(xh[k]); }

        __half *dx, *dy;
        CK(cudaMalloc(&dx, K * sizeof(__half)));
        CK(cudaMalloc(&dy, N * sizeof(__half)));
        CK(cudaMemcpy(dx, xh.data(), K * sizeof(__half), cudaMemcpyHostToDevice));
        std::vector<__half> yh(N);

        // ---------------- cuBLAS FP16 baseline ----------------
        float t16;
        double err16;
        {
            std::vector<__half> Wh((size_t)N * K);
            std::vector<float> Wr((size_t)N * K);
            for (size_t i = 0; i < Wh.size(); ++i) { Wh[i] = __float2half(W[i]); Wr[i] = __half2float(Wh[i]); }
            const size_t bytes = Wh.size() * sizeof(__half);
            const int copies = (int)std::max<size_t>(1, kRotateBytes / bytes + 1);
            std::vector<__half*> dW(copies);
            for (auto& p : dW) {
                CK(cudaMalloc(&p, bytes));
                CK(cudaMemcpy(p, Wh.data(), bytes, cudaMemcpyHostToDevice));
            }
            const float alpha = 1.f, beta = 0.f;
            auto run = [&](int i) {
                CB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, N, 1, K, &alpha, dW[i % copies], CUDA_R_16F, K,
                                dx, CUDA_R_16F, K, &beta, dy, CUDA_R_16F, N, CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT));
            };
            run(0);
            CK(cudaMemcpy(yh.data(), dy, N * sizeof(__half), cudaMemcpyDeviceToHost));
            err16 = rms_rel_err(yh, reference(Wr, x, N, K));
            t16 = time_us(run, iters);
            for (auto p : dW) cudaFree(p);
            const double gbs = (bytes + 2.0 * (K + N)) / (t16 * 1e-6) / 1e9;
            printf("%-23s %-6s %5.2f %9.1f %8.1f %6.1f%% %8.2fx %9.1e %s\n", sh.name, "fp16", 16.0, t16, gbs,
                   100 * gbs / peak_copy, 1.0, err16, "cuBLAS");
            fprintf(csv, "%s,%s,%d,%d,fp16,16,%.2f,%.1f,%.1f,1.00,%.2e,cublas\n", prop.name, sh.name, N, K, t16,
                    gbs, 100 * gbs / peak_copy, err16);
            tok_us_fp16 += t16 * sh.per_layer * kLayers;
        }

        // ---------------- lowbit kernels ----------------
        for (int bits : {4, 3, 2}) {
            Packed P = pack_weights(W, N, K, bits);
            const std::vector<double> ref = reference(P.deq, x, N, K);
            DevPacked D = upload(P);
            const int copies = (int)D.lo.size();

            float best_t = 1e30f;
            int best_cfg = -1;
            double best_err = 0;
            for (int cfg = 0; cfg < kNumConfigs; ++cfg) {
                CK(cudaMemset(dy, 0xFF, N * sizeof(__half)));  // poison output
                gemv_lowbit(bits, cfg, D.lo[0], D.hi[0], D.sm[0], dx, dy, N, K);
                CK(cudaGetLastError());
                CK(cudaMemcpy(yh.data(), dy, N * sizeof(__half), cudaMemcpyDeviceToHost));
                const double err = rms_rel_err(yh, ref);
                if (!(err < 2e-2)) {
                    printf("  !! %d-bit cfg %d (%dx%d) FAILED correctness: rms err %.3e\n", bits, cfg,
                           kConfigs[cfg].rows_per_warp, kConfigs[cfg].warps, err);
                    all_ok = false;
                    continue;
                }
                const float t = time_us([&](int i) {
                    const int c = i % copies;
                    gemv_lowbit(bits, cfg, D.lo[c], D.hi[c], D.sm[c], dx, dy, N, K);
                }, iters);
                if (t < best_t) { best_t = t; best_cfg = cfg; best_err = err; }
            }
            D.free_all();
            if (best_cfg < 0) continue;
            const double bpw = 8.0 * P.bytes() / ((double)N * K);
            const double gbs = (P.bytes() + 2.0 * (K + N)) / (best_t * 1e-6) / 1e9;
            char fmt[8], cfgs[32];
            snprintf(fmt, sizeof fmt, "int%d", bits);
            snprintf(cfgs, sizeof cfgs, "%dx%d", kConfigs[best_cfg].rows_per_warp, kConfigs[best_cfg].warps);
            printf("%-23s %-6s %5.2f %9.1f %8.1f %6.1f%% %8.2fx %9.1e %s\n", sh.name, fmt, bpw, best_t, gbs,
                   100 * gbs / peak_copy, t16 / best_t, best_err, cfgs);
            fprintf(csv, "%s,%s,%d,%d,%s,%.2f,%.2f,%.1f,%.1f,%.2f,%.2e,%s\n", prop.name, sh.name, N, K, fmt, bpw,
                    best_t, gbs, 100 * gbs / peak_copy, t16 / best_t, best_err, cfgs);
            tok_us[bits] += best_t * sh.per_layer * kLayers;
        }
        cudaFree(dx); cudaFree(dy);
        printf("\n");
    }
    fclose(csv);

    printf("Llama-3-8B-shaped decode, weight matmuls of all 32 layers (excludes attention,\n"
           "norms, lm_head): time per token and the resulting upper bound on tokens/s\n");
    printf("  fp16 (cuBLAS) : %7.2f ms/token  -> %6.1f tok/s   (needs ~15 GB VRAM)\n", tok_us_fp16 / 1000,
           1e6 / tok_us_fp16);
    for (int bits : {4, 3, 2}) {
        if (tok_us[bits] <= 0) continue;
        const double gb = 7.0e9 * (bits + 0.5) / 8 / 1e9;
        printf("  int%d lowbit   : %7.2f ms/token  -> %6.1f tok/s   (%.2fx vs fp16, ~%.1f GB VRAM)\n", bits,
               tok_us[bits] / 1000, 1e6 / tok_us[bits], tok_us_fp16 / tok_us[bits], gb);
    }
    printf("\n%s\n", all_ok ? "CORRECTNESS: ALL CONFIGS PASS" : "CORRECTNESS: FAILURES (see above)");
    printf("Results written to results.csv\n");
    cublasDestroy(h);
    return all_ok ? 0 : 1;
}
