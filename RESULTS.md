# Results

Measured 2026-12-27/28 on a Kaggle Tesla T4. llama.cpp was the latest `master` at the
time (quality run: commit `fd36a77c`). Reproduce with `kaggle_bench.ipynb` (speed) and
`kaggle_quality.ipynb` (quality).

## Whole model: Qwen3-4B-Base text generation, tokens per second

`run/qwen.cu` against `llama-bench` (commit `6a1e889f`, all layers on the GPU, CUDA built without
VMM) on the same Tesla T4, 2026-12-28. Batch 1, starting from an empty context, 3 repetitions.
Reproduce with `kaggle_e2e.ipynb`, which now calibrates on mixed text.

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

## Whole model: quality on four kinds of text

Rise in perplexity over fp16, Qwen3-4B-Base. Lower is better. +- is one standard error.
Every row except the last two was calibrated on the same mixed text: a third each WikiText-2 train, MBPP
(Python) and no_robots (chat). JavaScript is not in the mix. The word table (tied embedding/lm_head)
is compressed in every row: int4 in ours, q6_K in llama.cpp's.
llama.cpp commit `2da0b024`, 2026-12-28. Reproduce with `kaggle_calib.ipynb`.

| Format | Articles (WikiText-2) | Python (HumanEval) | JavaScript (HumanEvalPack) | Chat (Dolly) |
|---|---|---|---|---|
| llama.cpp q4_K | +2.9% +- 0.1 | **+5.4% +- 0.5** | +3.7% +- 0.4 | **+1.9% +- 0.1** |
| ours int4, GPTQ | **+2.3% +- 0.1** | +6.7% +- 0.5 | +3.9% +- 0.5 | +2.3% +- 0.2 |
| llama.cpp q3_K | +12.7% +- 0.3 | +23.7% +- 1.4 | +15.7% +- 0.8 | +11.0% +- 0.4 |
| ours int3, GPTQ | **+9.2% +- 0.3** | +24.2% +- 1.5 | +14.7% +- 1.0 | **+9.5% +- 0.5** |
| *ours int4, Wikipedia only* | +2.1% +- 0.1 | +10.3% +- 0.7 | +6.3% +- 0.5 | +1.9% +- 0.1 |
| *ours int3, Wikipedia only (earlier run)* | +7.3% +- 0.3 | +37.4% +- 2.0 | not measured | +9.3% +- 0.5 |

- **Wikipedia-only calibration caused most of our gap to llama.cpp on code.** Mixed text cut the int4 loss from
  10.3% to 6.7% on Python and from 6.3% to 3.9% on JavaScript, which it never saw.
- It costs a little elsewhere: int4 rises 0.2 points on articles and 0.4 on chat, int3 1.9 on articles.
- The word table is not the cause: storing ours in int4 adds at most about 0.5 points (up to 0.2 for llama.cpp's q6_K).
- int4 is still about 1 point behind q4_K on Python. Any 3-bit format, ours or theirs, loses a lot on code.
- The code scores rest on few windows (15 Python, 17 JavaScript).

The runner's loss, with int8 activations on the GPU, is within 0.003 of PyTorch on 4 windows.

## Engine: chatting with Qwen3-4B

`lowbit serve` over HTTP on one Tesla T4, 2026-12-29, 4096-token context, greedy answers. One run each.
The model is the chat version, Qwen3-4B, not the Base one above. Reproduce with `kaggle_engine.ipynb`.

| | int4 | int3 |
|---|---|---|
| Model file | 2.1 GiB | 1.7 GiB |
| Loading | 4 s | 2 s |
| Writing, three questions in a row | 78-84 tokens/s | 79-86 tokens/s |
| First word, same three questions | 0.21-0.33 s | 0.21-0.34 s |
| First word of the third, without reading ahead | 3.6 s | 4.7 s |
| Reading a 3022-token prompt, one token at a time (old) | 46 s | 44 s |
| Same prompt, read in batches (now) | 2.0 s | 2.1 s |

Reading ahead gave the same text as reading the conversation from scratch. Making each model took
about 24 minutes and 10.0 GiB of GPU memory. Only the last row was measured with batched reading.

## Reading prompts: Qwen3-4B, tokens per second

Up to 512 prompt tokens are read at once: each matrix is unpacked to fp16 and multiplied with cuBLAS.
Against `llama-bench` (commit `b20d25c0`, all layers on the GPU, CUDA built without VMM) on the same
Tesla T4, 2026-12-29. Two rounds, ours first in each. Reproduce with `kaggle_prompt.ipynb`.

| Prompt tokens, round 1 / 2 | 32 | 128 | 512 | 2048 | 4096 |
|---|---|---|---|---|---|
| ours int4 | 325 / - | 1144 / - | 2116 / 1909 | 1969 / 1713 | 1734 / 1506 |
| llama.cpp Q4_0 | 683 / 926 | 1885 / 1728 | 2204 / 2010 | 2057 / 1884 | 1863 / 1745 |
| llama.cpp Q4_K_M | 757 / 1050 | 1762 / 1665 | 2087 / 1924 | 1965 / 1795 | 1792 / 1634 |
| ours int3 | 329 / - | 1147 / - | 2064 / 1865 | 1881 / 1701 | 1647 / 1462 |
| llama.cpp Q3_K_M | 716 / 872 | 1753 / 1648 | 1998 / 1885 | 1873 / 1781 | 1698 / 1650 |

- **We do not beat llama.cpp here.** From 512 tokens on, ours is between 3% faster and 11% slower than the
  K_M type with the same number of bits, and 4-14% slower than Q4_0.
- Short prompts are clearly slower: 35-39% at 128 tokens, and less than half the speed at 32. A batch
  takes about 0.09 s however small it is, probably because every matrix is unpacked first.
- Before, one token at a time: 92 tokens/s (int4) and 107 (int3). At 512 tokens that is about 20 times slower.
- The loss stays the same within 0.02 per window, against reading one token at a time.
- Ours at 32 and 128 tokens was measured in one round only.

## The small model: Qwen3-0.6B

Same T4 type, 2026-12-29, with the small-model version of `kaggle_prompt.ipynb` (`tools/make_prompt_notebook.py --smoke`).
Not compared with llama.cpp.

| | int4 | int3 |
|---|---|---|
| Weights | 0.34 GB | 0.28 GB |
| Writing 128 tokens | 348 tokens/s | 358 tokens/s |
| Reading 512 / 4096 tokens | 9902 / 6604 tokens/s | 9994 / 6484 tokens/s |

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
- The WikiText-2-only table above was calibrated on WikiText-2 train, the same kind of text as its
  test, for both GPTQ and llama.cpp's importance matrix. GPTQ may benefit more from that.
- The whole-model speed run used files calibrated on Wikipedia only. Mixed calibration keeps the
  same size and format, but the speed run was not repeated with it.
- Each llama.cpp type was applied to every layer. Its mixes (such as Q4_K_M) use more bits on some layers.
- Quality was measured in PyTorch with dequantized weights, without the kernel's int8 activation
  rounding. The GPU runner, which has it, was compared on 4 article windows only.
- Prompts of 32 and 128 tokens were timed for ours in one round only, and prompt speed for one model and one GPU.
- Speed varies between runs: two runs differed by up to 24% on the small attention shapes, 3% on the MLP shapes.
