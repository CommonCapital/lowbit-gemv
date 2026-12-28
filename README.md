# lowbit-gemv

Fused 2/3/4-bit CUDA kernels for running local LLMs faster on memory-limited
NVIDIA GPUs (laptop RTX 3050–4070, T4, etc.).

When a local LLM generates text, almost all of the time per token goes to
streaming the model's weights from VRAM through a matrix-vector multiply (GEMV).
The GPU's compute sits mostly idle and memory bandwidth is the limit. Fewer bits
per weight means fewer bytes, which means more tokens per second, but only if the
kernel unpacks those bits without becoming compute-bound.

## What's inside

- **Fused single-launch kernel.** fp16 activations are quantized to int8 in
  shared memory, low-bit weights are streamed and unpacked, int8 `dp4a` dot
  products run, scales are applied, and an fp16 result comes out. There is no
  separate activation-quantization kernel.
- **dp4a-friendly bit layouts.** One AND mask yields four weights already aligned
  with four int8 activations: 2 instructions per 4 weights at 4-bit and 2-bit.
- **Centered-code correction.** An exact per-chunk correction term cuts the
  activation-rounding error 2–3x at the cost of one FMA per 64 weights.
- **Pre-shuffled memory layout.** Every warp-wide load is fully coalesced.
- **Autotuning.** Rows-per-warp x warps-per-block are picked per GPU, shape and
  bit-width.
- **Honest benchmarking.** L2 cache is defeated by rotating weight copies,
  results are compared to cuBLAS FP16 and the measured DRAM copy bandwidth, and
  there is an optional head-to-head with llama.cpp on the identical matrix.

| Format | Bits/weight (incl. scales) | Group size |
|---|---|---|
| int4 | 4.5 | 64 |
| int3 | 3.5 | 64 |
| int2 | 2.5 | 64 |

## Status

| Check | Result |
|---|---|
| CPU emulation of the kernel's exact read path + math | **pass**, kernel math matches reference to ~1e-7 |
| Activation int8 error (RMS, with outlier stress) | 0.5–1.4% (same class as llama.cpp q8_1) |
| Compiles for sm_75 (T4), sm_86 (RTX 30), sm_89 (RTX 40) | **yes**, 0 register spills |
| Correctness on a real GPU (T4) | **pass**, all shapes, bit widths and configs |
| Speed vs llama.cpp (T4, one 4096x14336 product) | int4 1.07-1.39x, int3 2.25x, int2 1.35-2.14x faster |
| Quality vs llama.cpp (Qwen3-4B, GPTQ) | int4 slightly better, int3 better, int2 equal to q2_K |

Details, method and limits: [RESULTS.md](RESULTS.md).

## Run on Kaggle (free T4)

1. Kaggle → Create → Notebook → File → **Import notebook** → `kaggle_bench.ipynb`
2. Settings → Accelerator → **GPU T4 x2**
3. Run All

## Run on your own NVIDIA laptop

```bash
nvcc -std=c++17 -O2 -arch=native -o emu_test tests/emu_test.cu && ./emu_test
nvcc -std=c++17 -O3 -arch=native -o run_bench bench/bench.cu -lcublas && ./run_bench
```

## Limits (honest)

- `pack_weights` is plain round-to-nearest. The better quantizers (error-minimizing scales
  and GPTQ, in `quality/`) target the same format but do not write packed weights yet.
- There is no model loader or text generation yet, only the kernel and its benchmarks.
- This covers batch-1 decode GEMV only. Prompt processing (GEMM) is not covered yet.
- The per-token estimate counts weight matmuls only (no attention, norms or lm_head).

## Roadmap

1. Kaggle results → tune per GPU, beat llama.cpp on the shared shape
2. Better quantizer (error-minimizing scales, then GPTQ) and perplexity on a real model
3. Batch 2–8 kernels (speculative decoding), then GEMM for prompts
4. Integrate as a llama.cpp backend path / PR
5. Per-laptop-GPU tuning tables (RTX 3050/4050/4060/4070)

## License

MIT
# lowbit-gemv
