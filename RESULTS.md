# Results

Measured 2026-12-27/28 on a Kaggle Tesla T4. llama.cpp was the latest `master` at the
time (quality run: commit `fd36a77c`). Reproduce with `kaggle_bench.ipynb` (speed) and
`kaggle_quality.ipynb` (quality).

## Speed vs llama.cpp, one 4096x14336 matrix-vector product

| Ours | us | llama.cpp | us | Ours is faster by |
|---|---|---|---|---|
| int4 (4.5 bpw) | 144.2 | q4_0 (4.5) | 154.1 | 1.07x |
| int4 (4.5 bpw) | 144.2 | q4_K (4.5) | 200.8 | 1.39x |
| int3 (3.5 bpw) | 115.3 | q3_K (3.44) | 259.6 | 2.25x |
| int2 (2.5 bpw) | 84.1 | q2_K (2.63) | 180.3 | 2.14x |
| int2 (2.5 bpw) | 84.1 | q2_0 (2.25) | 113.2 | 1.35x |

## Quality, Qwen3-4B-Base, WikiText-2 test (32 x 2048 tokens)

Lower perplexity is better. +- is one standard error of the change.

| Format | bpw | Perplexity | vs fp16 |
|---|---|---|---|
| fp16 | 16 | 7.937 | |
| llama.cpp q4_0 | 4.5 | 8.408 | +5.9% +- 0.2 |
| llama.cpp q4_K | 4.5 | 8.127 | +2.4% +- 0.1 |
| **ours int4, GPTQ** | 4.5 | **8.079** | **+1.8% +- 0.1** |
| llama.cpp q3_K | 3.44 | 8.935 | +12.6% +- 0.3 |
| **ours int3, GPTQ** | 3.5 | **8.495** | **+7.0% +- 0.3** |
| llama.cpp q2_K | 2.63 | 12.040 | +51.7% +- 0.8 |
| **ours int2, GPTQ** | 2.5 | **11.957** | **+50.7% +- 1.3** |
| llama.cpp q2_0 | 2.25 | 988133 | broken |

Our formats without GPTQ (error-minimizing scales only): int4 8.489, int3 10.364, int2 264.

## Limits

- One GPU (T4), one matrix shape for the llama.cpp speed comparison, one model, one text source.
- llama.cpp reads and writes fp32 vectors and its timing includes its graph runtime. Our kernel
  uses fp16 vectors and is timed directly, with the best of 8 launch configurations.
- GPTQ and llama.cpp's importance matrix were both calibrated on WikiText-2 train, the same kind
  of text as the test. GPTQ may benefit more from that.
- Each llama.cpp type was applied to every layer. Its mixes (such as Q4_K_M) use more bits on some layers.
- Quality was measured in PyTorch with dequantized weights, without the kernel's int8 activation rounding.
- Speed varies between runs: two runs differed by up to 24% on the small attention shapes, 3% on the MLP shapes.
