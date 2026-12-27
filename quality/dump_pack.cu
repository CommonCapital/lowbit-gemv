// Runs pack_weights() on a raw fp32 matrix so quantize.py can be checked against it.
// Usage: dump_pack in.f32 out.f32 N K bits
#include "../include/lowbit.cuh"
#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
    if (argc != 6) { fprintf(stderr, "usage: %s in out N K bits\n", argv[0]); return 2; }
    const int N = atoi(argv[3]), K = atoi(argv[4]), bits = atoi(argv[5]);
    std::vector<float> W((size_t)N * K);
    FILE* f = fopen(argv[1], "rb");
    if (!f || fread(W.data(), sizeof(float), W.size(), f) != W.size()) { fprintf(stderr, "read failed\n"); return 1; }
    fclose(f);
    const lowbit::Packed P = lowbit::pack_weights(W, N, K, bits);
    f = fopen(argv[2], "wb");
    if (!f || fwrite(P.deq.data(), sizeof(float), P.deq.size(), f) != P.deq.size()) { fprintf(stderr, "write failed\n"); return 1; }
    fclose(f);
    return 0;
}
