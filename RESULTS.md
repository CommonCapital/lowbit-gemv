# Results

Measured 2026-12-27/28 on a Kaggle Tesla T4. llama.cpp was the latest `master` at the
time (quality run: commit `fd36a77c`). Reproduce with `kaggle_bench.ipynb` (speed) and
`kaggle_quality.ipynb` (quality).

## Whole model: Qwen3-4B-Base text generation, tokens per second

`run/qwen.cu` against `llama-bench` (commit `6a1e889f`, all layers on the GPU, CUDA built without
VMM) on the same Tesla T4, 2026-12-28. Batch 1, starting from an empty context, 3 repetitions.
Reproduce with `kaggle_e2e.ipynb`.

| Format | Size | 128 tokens, round 1 / 2 | 512 tokens, round 1 / 2 |
|---|---|---|---|
| **ours int4** | 2.26 GB | **86.6 / 78.9** | **78.2 / 74.4** |
| llama.cpp Q4_0 | 2.37 GB | 65.8 / 55.4 | 64.4 / 54.1 |
| llama.cpp Q4_K_M | 2.50 GB | 60.9 / 46.1 | 58.7 / 45.6 |
| **ours int3** | 1.81 GB | **94.3 / 83.9** | **88.4 / 81.2** |
| llama.cpp Q3_K_M | 2.08 GB | 51.7 / 44.9 | 49.6 / 44.6 |
| llama.cpp Q3_K_S | 1.89 GB | 47.2 / 43.8 | 44.5 / 43.6 |

Per round and length, int4 is 1.21-1.42x faster than Q4_0 and 1.33-1.71x faster than Q4_K_M.
int3 is 1.78-1.87x faster than Q3_K_M. int3 is only 6-13% faster than our own int4.

Everything slowed down in round 2, llama.cpp more than ours. Ours always ran first in a round,
so the order may favor us; the cause was not checked. The lower end of each range is the safer claim.

## Whole model: quality on three kinds of text

Rise in perplexity over fp16. +- is one standard error.

| Format | Articles (WikiText-2) | Code (HumanEval) | Chat (Dolly) |
|---|---|---|---|
| llama.cpp q4_K | +2.4% +- 0.1 | **+5.4% +- 0.5** | +1.8% +- 0.1 |
| ours int4, GPTQ | +2.1% +- 0.1 | +10.3% +- 0.7 | +1.9% +- 0.1 |
| llama.cpp q3_K | +12.6% +- 0.3 | **+25.7% +- 1.3** | +10.8% +- 0.3 |
| ours int3, GPTQ | **+7.3% +- 0.3** | +37.4% +- 2.0 | +9.3% +- 0.5 |

**Ours is clearly worse on code.** Two possible causes, neither tested yet: GPTQ was calibrated
only on Wikipedia text, and our rows also store the embedding/lm_head in int4, while the
llama.cpp rows here keep it in fp16.

The runner's loss, with int8 activations on the GPU, is within 0.003 of PyTorch on 4 windows.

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

- One GPU (T4), one model for the whole-model results. No RTX laptop GPU was tested.
- llama.cpp reads and writes fp32 vectors and its timing includes its graph runtime. Our kernel
  uses fp16 vectors and is timed directly, with the best of 8 launch configurations.
- GPTQ and llama.cpp's importance matrix were both calibrated on WikiText-2 train, the same kind
  of text as the test. GPTQ may benefit more from that.
- Each llama.cpp type was applied to every layer. Its mixes (such as Q4_K_M) use more bits on some layers.
- Quality was measured in PyTorch with dequantized weights, without the kernel's int8 activation
  rounding. The GPU runner, which has it, was compared on 4 article windows only.
- The runner reads prompts one token at a time. Prompt speed was not compared with llama.cpp.
- Speed varies between runs: two runs differed by up to 24% on the small attention shapes, 3% on the MLP shapes.
