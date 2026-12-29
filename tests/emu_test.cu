// CPU emulation of the GEMV kernel's exact read path and math.
// Runs without a GPU: validates packing, pre-shuffled layout, bit tricks and
// the dp4a/scale arithmetic against a straightforward double-precision reference.
#include "../include/lowbit.cuh"
#include <cstdio>
#include <random>
#include <vector>

using namespace lowbit;

// Mirrors gemv_lowbit_kernel for one output row, lane by lane.
template <int BITS>
float emulate_row(const Packed& P, int row, const std::vector<uint32_t>& xq,
                  const std::vector<float>& meta) {
    constexpr int V = Fmt<BITS>::V;
    const int C = P.C, S = (C + WARP - 1) / WARP;
    float lane_acc[WARP] = {};
    for (int lane = 0; lane < WARP; ++lane) {
        for (int seg = 0; seg < S; ++seg) {
            const int c = seg * WARP + lane;
            if (c >= C) break;
            uint32_t lw[4 * V];
            for (int v = 0; v < V; ++v) {
                const uint4 u = P.lo[(size_t)row * C * V + lo_index(c, v, C, V)];
                lw[4 * v] = u.x; lw[4 * v + 1] = u.y; lw[4 * v + 2] = u.z; lw[4 * v + 3] = u.w;
            }
            uint32_t hw[2] = {0, 0};
            if (Fmt<BITS>::HI) { hw[0] = P.hi[(size_t)row * C + c].x; hw[1] = P.hi[(size_t)row * C + c].y; }
            const __half2 h = P.sm[(size_t)row * C + c];
            lane_acc[lane] += chunk_dot<BITS>(lw, hw, __half2float(h.x), __half2float(h.y),
                                              &xq[(size_t)c * 16], meta[4 * c], meta[4 * c + 1], meta[4 * c + 2], meta[4 * c + 3]);
        }
    }
    float s = 0.f;
    for (int l = 0; l < WARP; ++l) s += lane_acc[l];
    return s;
}

template <int BITS>
bool run_case(int N, int K, std::mt19937& rng) {
    std::normal_distribution<float> wd(0.f, 0.02f), xd(0.f, 1.f);
    std::vector<float> W((size_t)N * K), x(K);
    for (auto& w : W) w = wd(rng);
    for (auto& v : x) v = __half2float(__float2half(xd(rng)));  // x is fp16 in real use
    // Inject a few outliers to exercise scale handling.
    x[3] = 20.f; x[K - 1] = -15.f;

    Packed P = pack_weights(W, N, K, BITS);
    const int C = K / CHUNK;
    std::vector<uint32_t> xq((size_t)C * 16);
    std::vector<float> meta((size_t)C * 4);
    std::vector<float> xdeq(K);
    for (int c = 0; c < C; ++c) {
        float d0, d1, sum, err;
        quantize_x64(&x[(size_t)c * CHUNK], &xq[(size_t)c * 16], d0, d1, sum, err);
        meta[4 * c] = d0; meta[4 * c + 1] = d1; meta[4 * c + 2] = sum; meta[4 * c + 3] = err;
        for (int i = 0; i < CHUNK; ++i) {
            const int8_t q = int8_t(uint8_t(xq[(size_t)c * 16 + i / 4] >> (8 * (i % 4))));
            xdeq[(size_t)c * CHUNK + i] = q * (i < 32 ? d0 : d1);
        }
    }

    // Unpack check: decode q from the packed bits and compare to deq.
    double max_err_xq = 0, max_ref = 0, se_true = 0, ss_ref = 0;
    for (int n = 0; n < N; ++n) {
        double ref_xq = 0, ref_true = 0;
        // Reference with the same quantized x, centered codes (o = L/2):
        // dot = sum_g [ s * sum((q - o) * xq) + (m + o*s) * sum(x) ]
        const double o = 0.5 * ((1 << BITS) - 1);
        for (int c = 0; c < C; ++c) {
            const __half2 h = P.sm[(size_t)n * C + c];
            const double s = __half2float(h.x), m = __half2float(h.y);
            double a = 0, xs = 0;
            for (int i = 0; i < CHUNK; ++i) {
                const size_t k = (size_t)c * CHUNK + i;
                const double q = std::rint((P.deq[(size_t)n * K + k] - m) / s);
                a += (q - o) * xdeq[k];
                xs += x[k];
            }
            ref_xq += s * a + (m + o * s) * xs;
        }
        for (int k = 0; k < K; ++k) ref_true += (double)P.deq[(size_t)n * K + k] * x[k];
        const double got = emulate_row<BITS>(P, n, xq, meta);
        max_err_xq = std::max(max_err_xq, std::fabs(got - ref_xq));
        se_true += (got - ref_true) * (got - ref_true);
        ss_ref += ref_true * ref_true;
        max_ref = std::max(max_ref, std::fabs(ref_true));
    }
    // Every weight can be read back on its own.
    constexpr int V = Fmt<BITS>::V;
    bool codes_ok = true;
    for (int n = 0; n < N; ++n)
        for (int k = 0; k < K; ++k) {
            const int c = k / CHUNK;
            uint32_t lw[8] = {0}, hw[2] = {0, 0};
            for (int v = 0; v < V; ++v) {
                const uint4 u = P.lo[(size_t)n * C * V + lo_index(c, v, C, V)];
                lw[4 * v] = u.x; lw[4 * v + 1] = u.y; lw[4 * v + 2] = u.z; lw[4 * v + 3] = u.w;
            }
            if (Fmt<BITS>::HI) { hw[0] = P.hi[(size_t)n * C + c].x; hw[1] = P.hi[(size_t)n * C + c].y; }
            const __half2 h = P.sm[(size_t)n * C + c];
            const float w = __half2float(h.x) * unpack_code<BITS>(lw, hw, k % CHUNK) + __half2float(h.y);
            codes_ok &= std::fabs(w - P.deq[(size_t)n * K + k]) < 1e-6f;
        }

    for (int n = 0; n < N; ++n)
        for (int k8 = 0; k8 < K / 8; ++k8) {
            float w[8];
            unpack8<BITS>(P.lo.data(), P.hi.data(), P.sm.data(), C, n, k8, w);
            for (int i = 0; i < 8; ++i) codes_ok &= std::fabs(w[i] - P.deq[(size_t)n * K + 8 * (size_t)k8 + i]) < 1e-6f;
        }

    const double rel_xq = max_err_xq / max_ref, rel_true = std::sqrt(se_true / ss_ref);
    const bool ok = rel_xq < 1e-4 && rel_true < 2e-2 && codes_ok;
    printf("  %d-bit  N=%5d K=%5d  kernel-math max err=%.1e  int8-activation RMS err=%.2e  %s\n",
           BITS, N, K, rel_xq, rel_true, ok ? "PASS" : "FAIL");
    return ok;
}

// pack_weights must reject shapes it cannot represent instead of dropping weights.
bool rejects(size_t size, int N, int K, int bits) {
    bool threw = false;
    try { pack_weights(std::vector<float>(size, 0.01f), N, K, bits); }
    catch (const std::invalid_argument&) { threw = true; }
    printf("  reject N=%d K=%d bits=%d size=%zu  %s\n", N, K, bits, size, threw ? "PASS" : "FAIL");
    return threw;
}

int main() {
    std::mt19937 rng(1234);
    bool ok = true;
    printf("CPU emulation of lowbit GEMV kernel\n");
    // K values chosen to hit: single partial segment, exact segment, partial last segment.
    const int Ks[] = {64, 192, 2048, 4096 + 5 * 64, 11008};
    for (int K : Ks) {
        ok &= run_case<4>(37, K, rng);
        ok &= run_case<3>(37, K, rng);
        ok &= run_case<2>(37, K, rng);
    }
    ok &= rejects(100, 1, 100, 4);  // K not a multiple of 64
    ok &= rejects(32, 1, 32, 4);    // K smaller than one group
    ok &= rejects(64, 2, 64, 4);    // W smaller than N*K
    ok &= rejects(64, 1, 64, 5);    // unsupported bit width
    printf(ok ? "ALL PASS\n" : "SOME FAILED\n");
    return ok ? 0 : 1;
}
