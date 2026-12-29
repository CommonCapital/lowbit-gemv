# Contributing to lowbit-gemv

Help is welcome, also from people without an NVIDIA GPU. The four tasks below matter most. Open an issue
before you start a big one, so two people do not do the same work.

## Wanted

### 1. Test on a real RTX laptop (most wanted, no coding)

Everything so far was measured on Kaggle's Tesla T4. The laptop speeds in the app are estimates from
published memory speeds, times what our kernel reached on the T4.

1. Follow "Install" in the [README](README.md) up to `lowbit doctor`. It prints the memory speed of your GPU.
2. Plug the laptop in, close games and videos, and run the self-test and the benchmark:

   ```bash
   nvcc -std=c++17 -O2 -arch=native -o emu_test tests/emu_test.cu && ./emu_test
   ```
   ```bash
   nvcc -std=c++17 -O3 -arch=native -o run_bench bench/bench.cu -lcublas && ./run_bench
   ```
3. Make a model that fits, then measure how fast it writes and reads. For Qwen3 0.6B on Linux:

   ```bash
   lowbit compress qwen3-0.6b --bits 4
   ```
   ```bash
   ./run_qwen ~/.lowbit/models/qwen3-0.6b/int4.lbq bench 128 5
   ```
   ```bash
   ./run_qwen ~/.lowbit/models/qwen3-0.6b/int4.lbq read 512 5
   ```
4. Open an issue with the full output, the exact GPU name, its power limit (`nvidia-smi -q -d POWER`), the
   driver and CUDA versions, and your system. Slow and failed results are just as useful.

A comparison with llama.cpp on the same laptop is even better: same model, similar size, `llama-bench`
with all layers on the GPU. Say which commit you used.

### 2. Test on Windows

The code has Windows paths (`run_qwen.exe`, its own process group), but nobody has run it there.
Check that these work, and fix what does not:

- `lowbit build` and `lowbit doctor`, with Visual Studio's build tools and the CUDA Toolkit
- `lowbit chat`, and Ctrl+C stopping one answer without closing the model
- `lowbit serve --open`, stopping an answer on the page, and closing the server without leaving `run_qwen.exe` behind
- `python tests/test_engine.py`. `tests/test_jobs.py` uses a fake `kaggle` command that starts only on macOS and Linux, so it needs a Windows version

### 3. Support models other than Qwen3

Today: Qwen3 0.6B, 1.7B and 4B. The low-bit kernel works for any weight matrix; the rest of the
text generator is written for Qwen3.

- **A small first step: Qwen3 8B.** It has a separate output matrix, while `run/qwen.cu` and `quality/export.py` expect it to be shared with the input table ("tied").
- **Then another family,** such as Llama or Mistral. What differs: the head size is fixed at 128 (`HD` in `run/qwen.cu`), queries and keys are normalized, and the chat format is Qwen's (`Chat` in `lowbit/engine.py`).
- Add the model to `MODELS` in `lowbit/engine.py` and in `ui/facts.js`.

It is done when the generated tokens or the loss match the Hugging Face model with the same dequantized
weights, and speed and accuracy were measured. A model that only "looks fine" is not done.

### 4. Fine-tuning (the biggest one, needs a design first)

The goal is to train small adapters (LoRA) on top of low-bit weights, on a consumer GPU. Nothing exists
yet: the kernel only computes forward, one vector at a time. It needs at least the backward product
through a low-bit matrix, batches, and a way to use the adapter when generating. Please open an issue with
your plan and compare it with existing tools such as QLoRA before writing code.

## Working on the code

| Folder | What is in it |
|---|---|
| `include/` | The weight format and the GPU kernel |
| `run/` | The text generator |
| `quality/` | Making models smaller, and measuring what that costs |
| `lowbit/` | Engine, commands, local server, Kaggle jobs |
| `ui/` | The page. Plain HTML, CSS and JavaScript, no build step |
| `.claude/skills/`, `.agents/skills/` | The same skill for Claude Code and for Codex. Change both files together |
| `tools/` | Scripts that write the `kaggle_*.ipynb` notebooks. Change the script, not the notebook |

These tests need no GPU, no account and no internet:

```bash
python3 tests/test_engine.py
```
```bash
python3 tests/test_jobs.py
```

For changes in `include/` or `run/`, also run `emu_test` on a GPU. A free Kaggle T4 is enough.

## Rules

- **It stays local.** No servers, accounts, tracking, or files loaded from other sites. `tests/test_jobs.py` checks this.
- **Nothing is uploaded without a clear yes** from the person, and lowbit never asks for a password or token.
- **Every number has a source:** the GPU, the date, the command, and the version of whatever it is compared with. Estimates are called estimates.
- Add a test for a bug you fix. Keep changes small, and do one thing in each pull request.
- If an AI tool wrote part of a change, say so, and make sure you understand it.

By contributing you agree that your work is under the [MIT License](LICENSE).
