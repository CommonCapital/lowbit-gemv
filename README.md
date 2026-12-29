# lowbit

**LLM acceleration for NVIDIA GPUs. CUDA kernels written from scratch that write up to 1.87x faster than llama.cpp.**

| Qwen3 4B on a Tesla T4 | Writes faster than llama.cpp by | Smaller than the original by |
|---|---|---|
| **4-bit**, against Q4_K_M | **1.33-1.71x** | **3.6x** (8.05 to 2.26 GB) |
| **3-bit**, against Q3_K_M | **1.78-1.87x** | **4.4x** (8.05 to 1.81 GB) |

Same GPU, same model, 128 and 512 tokens, two rounds each. Free, open source (MIT) and fully local.

![The app shows what fits in your GPU's memory](ui/shot-memory.jpg)

*The app on a computer without a GPU: an example card, with an estimated top speed.*

## The idea

To write one word piece (a token), a GPU has to read the whole model from its memory. The math is quick; the reading is
the wait. So lowbit stores each weight in 4, 3 or 2 bits instead of 16, and its own GPU kernel unpacks them so fast
that memory stays the limit: it reached **86-96% of the T4's real memory speed**
with the matrices of an 8B-size model.

## What makes it fast

| | What lowbit does | Measured |
|---|---|---|
| **Fused CUDA kernel** | One GPU program per matrix does it all: input to int8, unpack, multiply, scale | One matrix: 1.07-1.39x llama.cpp in 4 bits, **2.25x** in 3 bits |
| **Memory at full speed** | Weights are stored in the exact order the GPU reads them | **86-96%** of the T4's real memory speed |
| **3 bits that pay off** | A layout that unpacks 3 bits almost as cheaply as 4 | **88 tokens/s**, against 50 for Q3_K_M |
| **Tunes itself to your GPU** | Tries 8 ways to run each matrix shape and keeps the fastest | At every start |
| **Smaller files** | Exactly 4.5, 3.5 or 2.5 bits a weight, scales included | 10% smaller than Q4_K_M, 13% than Q3_K_M |
| **Fast prompts** | Reads up to 512 tokens at once | **2,116 tokens/s**. A 3,022-token prompt went from 46 s to 2 s |
| **No GPU? Still works** | Runs on a free GPU in your own Kaggle account | 4B model made in 24 min |

**Where llama.cpp is better:** far more models, Mac, AMD and CPU support, and faster reading of short prompts.
We compared with llama.cpp only, not with ExLlamaV3, vLLM or TensorRT-LLM.

## The numbers

One Tesla T4 (16 GB), Qwen3 4B, 27-29 December 2026, all layers on the GPU. **Bold** is the best in its group.

**Writing speed.** Tokens a second over 512 tokens, in two rounds. Ours ran first in each, which may help it.

| Format | File | Round 1 | Round 2 |
|---|---|---|---|
| **lowbit 4-bit** | **2.26 GB** | **78.2** | **74.4** |
| llama.cpp Q4_0 | 2.37 GB | 64.4 | 54.1 |
| llama.cpp Q4_K_M | 2.50 GB | 58.7 | 45.6 |
| **lowbit 3-bit** | **1.81 GB** | **88.4** | **81.2** |
| llama.cpp Q3_K_M | 2.08 GB | 49.6 | 44.6 |

**Accuracy.** How much worse the model predicts text than the 16-bit original (rise in perplexity). Lower is better.

| Format | Articles | Python | JavaScript | Chat |
|---|---|---|---|---|
| lowbit 4-bit | **+2.3%** | +6.7% | +3.9% | +2.3% |
| llama.cpp q4_K | +2.9% | **+5.4%** | +3.7% | **+1.9%** |
| lowbit 3-bit | **+9.2%** | +24.2% | +14.7% | **+9.5%** |
| llama.cpp q3_K | +12.7% | +23.7% | +15.7% | +11.0% |

Not bold in either row is a tie: the gap is smaller than the error. 2-bit is for experiments only: +50.7% on articles.

**Reading prompts.** Tokens a second, the first of two rounds.

| Prompt tokens | 32 | 128 | 512 | 4096 |
|---|---|---|---|---|
| lowbit 4-bit | 325 | 1,144 | **2,116** | 1,734 |
| llama.cpp Q4_K_M | **757** | **1,762** | 2,087 | **1,792** |

In a chat, the first word came after 0.2-0.3 s, and after 2.0 s for a 3,022-token prompt.

All measurements, with methods and limits: **[RESULTS.md](RESULTS.md)**.

## Models

| Model | Original | 4-bit | 3-bit | State |
|---|---|---|---|---|
| Qwen3 4B | 8.05 GB | 2.26 GB | 1.81 GB | Measured fully, 78 tokens/s |
| Qwen3 0.6B | about 1.2 GB | 0.34 GB | 0.28 GB | Works, 348 tokens/s |
| Qwen3 1.7B | about 3.4 GB | about 1 GB | about 0.8 GB | Supported, not tested yet |

Speeds are for writing in 4 bits, over 512 tokens (4B) and 128 (0.6B). Conversations can be up to 8,192 tokens. Running the 4B model in 4 bits takes about 3 GB of GPU memory.

## Install

You need an NVIDIA GPU, the [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) and Python 3.9 or newer.
No NVIDIA GPU? Run only the first two lines, then go to [Kaggle](#no-nvidia-gpu-use-kaggle).

```bash
git clone https://github.com/CommonCapital/lowbit-gemv.git && cd lowbit-gemv
```
```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -e .
```
(On Windows, activate with `.venv\Scripts\activate`.)

```bash
lowbit build && lowbit doctor
```

`doctor` names anything that is missing. Then download a model and make it smaller:

```bash
pip install -e ".[compress]" && lowbit compress qwen3-4b --bits 4
```

For the 4B model this took 24 minutes and 10 GB of GPU memory on a T4. Too much for your GPU? Take `qwen3-0.6b`, or make it on Kaggle.

## Use it

**In the browser.** See what fits your GPU, start a model and chat:

```bash
lowbit serve --open
```

**In the terminal:**

```bash
lowbit chat qwen3-4b
```

**With Claude Code or Codex.** Open this folder and say "set up lowbit", or type `/lowbit` in Claude Code or `$lowbit` in
Codex. The skill is included. It installs and starts everything, and asks before it downloads a model.

**From your own programs.** While `lowbit serve` runs a model, it speaks OpenAI's chat format at `http://127.0.0.1:8765/v1`, without a key.

### No NVIDIA GPU? Use Kaggle

Jobs run as private notebooks in your own account, through [Kaggle's official tool](https://github.com/Kaggle/kaggle-cli).
Install it with `pipx install kaggle`, sign in with `kaggle auth login`, then use the Kaggle page of `lowbit serve --open` or:

```bash
lowbit kaggle check
```
```bash
lowbit kaggle make --model qwen3-4b --bits 4
```
```bash
lowbit kaggle ask --source USER/NOTEBOOK --question "Why is the sky blue?"
```

You see every file before it is uploaded, and nothing is sent without your yes. lowbit never sees your password. Jobs use
your weekly Kaggle GPU hours, and one that is cut off starts again from zero. lowbit is not made or endorsed by Kaggle.

### Private by design

No lowbit server, account or tracking. The page works only on your computer and loads nothing from other sites. The internet
is used only to install, to download a model, and for Kaggle jobs.

## How it works

| Step | Method | What it gave |
|---|---|---|
| Shrink | **GPTQ**: rounds weights in groups of 64 so that their errors cancel out | Loss on articles from +7.0% to **+1.8%** (4-bit), +31% to **+7.0%** (3-bit) |
| Calibrate | **Mixed text**: a third each of articles, Python and chat | Loss on Python from +10.3% to **+6.7%** (4-bit) |
| Write | **Fused kernel**: int8 inputs, `dp4a` products, weights stored in the order the GPU reads them | 1.07-2.25x faster than llama.cpp on one matrix |
| Correct | An exact term for each group of 64 removes most of the int8 rounding | 2-3x less rounding error |
| Read | **Batches** of up to 512 tokens through cuBLAS | A 3,022-token prompt from 46 s to **2.0 s** |

The Shrink row was calibrated on articles only, so it differs from the accuracy table.

## Tests

| Test | What it checks | Result |
|---|---|---|
| `tests/emu_test.cu` | The kernel's math, on the CPU and on a real T4: all shapes and bit widths | All pass |
| `tests/test_engine.py` | Engine, commands, local API, skills (15 tests) | All pass |
| `tests/test_jobs.py` | Kaggle jobs, your yes before uploads, no outside servers (30 tests) | All pass |
| `tests/test_kaggle.py` | The experimental live Kaggle link, `--kaggle-live` (8 tests) | All pass |
| Real Kaggle account | `check` in 48 s, and `make` with Qwen3 0.6B in 7 min plus waiting for a GPU | Both worked |

The Python tests need no GPU: `python3 tests/test_engine.py`. To repeat the measurements, import a notebook on Kaggle and choose GPU T4 x2:

| Notebook | Measures |
|---|---|
| `kaggle_bench.ipynb` | Kernel speed on one matrix |
| `kaggle_e2e.ipynb` | Writing speed against llama.cpp |
| `kaggle_prompt.ipynb` | Prompt reading against llama.cpp. Needs the output of `kaggle_engine.ipynb` |
| `kaggle_quality.ipynb`, `kaggle_calib.ipynb` | Accuracy, and the effect of the calibration text |
| `kaggle_engine.ipynb` | Making a model and chatting with it |

**Not tested yet:** RTX laptops (the app's speeds for them are estimates), Windows, and `lowbit kaggle ask` on a real account.

## Help wanted

The most useful thing you can do is run it on an RTX laptop. Then: Windows, more models, and fine-tuning. See [CONTRIBUTING.md](CONTRIBUTING.md).

[MIT License](LICENSE)
