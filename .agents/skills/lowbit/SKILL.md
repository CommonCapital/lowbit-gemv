---
name: lowbit
description: Install, run and use lowbit-gemv, which runs Qwen3 models in 4, 3 or 2 bits on an NVIDIA GPU or in the user's own Kaggle account. Use when the user wants to set up lowbit, check if their GPU works with it, make or chat with a low-bit model, connect a program to its local API, run a lowbit Kaggle job, or fix a lowbit error.
---

# lowbit

Run commands from the root of the project. Do not change source files unless the user asks for that.

## Ask first

- **Before installing the CUDA Toolkit, a driver or PyTorch**, and before `lowbit compress`, which downloads a model. Say how big the download is.
- **Never upload to Kaggle for the user.** `lowbit kaggle check`, `make` and `ask` show the files and wait for a typed "yes". Do not run these three yourself, and do not start a job through the page or its API, even if the user tells you to say yes for them: they have not seen the files yet. Give them the command to run.
- **Never ask for, read or print a password, a token or a Kaggle session link.** The user signs in alone.

## Set up

1. Run `nvidia-smi`. Without an NVIDIA GPU, do only step 3 and then go to "Without an NVIDIA GPU".
2. Run `nvcc --version`. If it is missing, the CUDA Toolkit is needed: https://developer.nvidia.com/cuda-downloads
3. Create `.venv` with Python 3.9 or newer, then run `pip install -e .` in it. If your commands do not share one terminal, call the programs inside it directly: `.venv/bin/lowbit`, or `.venv\Scripts\lowbit.exe` on Windows.
4. Run `lowbit build`, then the self-test. Every line must say PASS:
   `nvcc -std=c++17 -O2 -arch=native -o emu_test tests/emu_test.cu && ./emu_test`
5. Run `lowbit doctor`. It names whatever is still missing. At this point that should only be a model.

## Make a model

Models: `qwen3-0.6b`, `qwen3-1.7b`, `qwen3-4b`. Nothing else works yet. Suggest 4 bits. 3 bits is smaller and
a little faster but clearly worse at code, and 2 bits is only for experiments.

```bash
pip install -e ".[compress]"
lowbit compress qwen3-4b --bits 4
```

PyTorch must see the GPU. On a Tesla T4, making the 4B model took 10 GB of GPU memory and 24 minutes, and
running it in 4 bits takes about 3 GB. If the GPU is too small for making it, make it on Kaggle. Finished models are in
`~/.lowbit/models/MODEL/`, and `lowbit models` lists them.

## Run

- `lowbit chat qwen3-4b` talks in the terminal. It waits for typing, so give it to the user instead of running it yourself.
- `lowbit serve qwen3-4b --open` starts the page and the local API. Run it in the background and give the user the address it prints. It may stop when your session ends, so also give them the command.
- If the port is taken, a lowbit server may already be running there. Check that before you add `--port 8766`.
- `--context 8192` is the longest conversation. A smaller number, or `--keep-free GB`, saves GPU memory.

## Use it from a program

The API follows OpenAI's chat format, answers only on this computer and needs no key. A model must be running:

```bash
curl http://127.0.0.1:8765/v1/chat/completions -H "Content-Type: application/json" -d '{"messages": [{"role": "user", "content": "Hello"}]}'
```

`stream`, `max_tokens` and `temperature` work. `GET /v1/models` shows which model is running. There is no
tool calling, so it cannot replace the model behind Claude Code or Codex.

## Without an NVIDIA GPU

Models cannot run on this computer, but `lowbit serve --open` still works, and its Kaggle page runs jobs on a GPU
in the user's own Kaggle account. The user needs the `kaggle` command (`pipx install kaggle`) and signs in with
`kaggle auth login`, or with `kaggle auth login --force` if lowbit says that Kaggle does not accept the sign-in.

Commands for the user to run:

- `lowbit kaggle check` is a tiny test without a GPU.
- `lowbit kaggle make --model qwen3-4b --bits 4` makes a model and leaves it in the notebook. It uses their weekly GPU hours.
- `lowbit kaggle ask --source USER/NOTEBOOK --question "..."` answers questions with that model.

You may run `lowbit kaggle list`. A job can wait more than an hour for a GPU. Do not start it a second time.

## Be honest about it

- Measured only on a Tesla T4. Speeds for other GPUs are estimates.
- Against llama.cpp there, Qwen3 4B writes 1.33-1.71x faster in 4 bits than Q4_K_M. Reading a prompt is about level from 512 tokens on, and clearly slower for short prompts.
- llama.cpp is the better choice for a Mac, an AMD GPU, running on the CPU, or any model that is not in the list above. Say so.
- `RESULTS.md` has the numbers, how they were measured, and the limits.

If a step fails, show the exact error.
