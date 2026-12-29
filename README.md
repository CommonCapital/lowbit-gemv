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
| Whole-model speed vs llama.cpp (T4, Qwen3-4B) | int4 1.33-1.71x faster than Q4_K_M, int3 1.78-1.87x faster than Q3_K_M |
| Quality vs llama.cpp (Qwen3-4B, GPTQ, mixed calibration text) | int4: better on articles, level on JavaScript, **slightly worse on Python and chat**. int3: better on articles and chat, level on code |
| Engine and command line (T4, Qwen3-4B, real chat) | **works**: 78-84 tokens/s in int4. Prompts are read at only 65 tokens/s |

Details, method and limits: [RESULTS.md](RESULTS.md).

## Use it

Needs an NVIDIA GPU, its driver, the [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads)
(for `nvcc`) and Python 3.9 or newer.

```bash
pip install -e .
```
```bash
lowbit build
```
```bash
lowbit doctor
```

`doctor` lists anything that is missing. Then make a model, which downloads it from Hugging Face and
compresses it. This needs PyTorch with CUDA. For Qwen3 4B it used 10 GB of GPU memory and took about
24 minutes on a T4; running the finished 4-bit model needs about 3 GB:

```bash
pip install -e ".[compress]"
```
```bash
lowbit compress qwen3-4b --bits 4
```

No NVIDIA GPU? See [Use a Kaggle GPU](#use-a-kaggle-gpu).

If your GPU is too small for making models, run `kaggle_engine.ipynb` on Kaggle and copy its
`lowbit_home/models` output into `~/.lowbit/models`. Then either talk in the terminal or open the page:

```bash
lowbit chat
```
```bash
lowbit serve --open
```

`serve` opens the app at `http://127.0.0.1:8765/app.html`, on this computer only. The homepage is at `http://127.0.0.1:8765`. Programs that speak the OpenAI chat
format can use `http://127.0.0.1:8765/v1`. The page's Connect tab has a ready message for Claude Code
or Codex that does the whole installation.

Models: Qwen3 0.6B, 1.7B and 4B, up to 8192 tokens of conversation. When a conversation gets longer,
the oldest messages are left out. Thinking mode is off.

To test without a GPU: `python3 tests/test_engine.py` and `python3 tests/test_jobs.py`. To see the page with a fake model:
`python3 tests/test_engine.py --serve`.

### Use a Kaggle GPU

Works from any computer with Python, also without an NVIDIA GPU. Jobs run as private notebooks in your
own Kaggle account, through [Kaggle's official command-line tool](https://github.com/Kaggle/kaggle-cli).
You sign in with that tool; lowbit never asks for, reads or stores a password or token.

```bash
pipx install kaggle
```

(No `pipx`? [Install it first](https://pipx.pypa.io/stable/installation/).)

```bash
kaggle auth login
```
```bash
lowbit kaggle check
```

`check` is a tiny test without a GPU. `lowbit kaggle make --model qwen3-4b --bits 4` makes a model and
leaves it in the notebook's output. `lowbit kaggle ask --source USER/NOTEBOOK --question "..."` answers
questions with it. The Kaggle page of `lowbit serve` does the same.

- Before every upload you see the exact files, and nothing is sent without your yes.
- lowbit asks Kaggle about a job at most every 20 seconds, and goes on after a restart. Jobs are kept in `~/.lowbit/jobs.db`.
- To cancel a job, open its notebook on Kaggle. Kaggle's own limits on GPU hours and sessions apply.
- A job that is cut off starts again from zero: there are no checkpoints. The longest one, making the 4B model, took about 24 minutes.
- `--kaggle-live` on `chat` and `serve` is an experiment that chats with an open Kaggle session through its
  secret "VS Code Compatible URL". It is off by default and needs `pip install -e ".[kaggle-live]"`.

Tried for real on 29 December 2026: `check`, and `make` with Qwen3 0.6B in 4-bit (7 minutes on a T4, after waiting
for a GPU). `ask` and `--kaggle-live` were only tested without Kaggle.

lowbit is not made or endorsed by Kaggle.

### What uses the internet

Nothing, once lowbit is installed and a model is on your computer: there is no lowbit server, account,
or tracking, and the page loads only its own files. The browser is told to refuse anything else. These
use the internet, and only when you start them: `lowbit compress` downloads a model and texts from Hugging
Face, and the Kaggle features talk to Kaggle. `lowbit serve` also follows Kaggle jobs you have not finished.

## Benchmark on Kaggle (free T4)

1. Kaggle → Create → Notebook → File → **Import notebook** → `kaggle_bench.ipynb`
2. Settings → Accelerator → **GPU T4 x2**
3. Run All

## Benchmark on your own NVIDIA laptop

```bash
nvcc -std=c++17 -O2 -arch=native -o emu_test tests/emu_test.cu && ./emu_test
nvcc -std=c++17 -O3 -arch=native -o run_bench bench/bench.cu -lcublas && ./run_bench
```

## Limits (honest)

- `pack_weights` is plain round-to-nearest. For real models use GPTQ: `quality/eval_ppl.py --export`.
- Text generation (`run/`) supports Qwen3 models with tied embeddings only, such as 0.6B and 4B.
- The low-bit kernel covers batch-1 decode GEMV only. Prompts are read in batches through cuBLAS: on a T4 about as fast
  as llama.cpp from 512 tokens on (3% faster to 14% slower), and clearly slower for short prompts. See [RESULTS.md](RESULTS.md).
- The per-token estimate in `run_bench` counts weight matmuls only (no attention, norms or lm_head).

## Help wanted

Tests on RTX laptops and on Windows, more models, and fine-tuning. See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT
