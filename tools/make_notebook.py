#!/usr/bin/env python3
"""Build a self-contained Kaggle notebook (kaggle_bench.ipynb) from the sources."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ["include/lowbit.cuh", "include/kernels.cuh", "tests/emu_test.cu", "bench/bench.cu"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip().splitlines(keepends=True)}


cells = [md("""
# lowbit-gemv: fused 2/3/4-bit GEMV kernels for local LLM decoding

**Setup:** Settings → Accelerator → **GPU T4 x2** (one GPU is used). Then *Run All*.

Steps:
1. CPU emulation test (layout + math)
2. GPU benchmark: correctness of every config, autotuning, speed vs cuBLAS FP16
3. *(optional, ~15 min)* head-to-head against llama.cpp's own CUDA kernels on the same shape
"""), code("!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv && nvcc --version | tail -2")]

for f in FILES:
    src = (ROOT / f).read_text()
    cells.append(code(f"import os; os.makedirs('{Path(f).parent}', exist_ok=True)"))
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": [f"%%writefile {f}\n"] + src.splitlines(keepends=True)})

cells += [
    md("## 1. CPU emulation test"),
    code("!nvcc -std=c++17 -O2 -arch=native -o emu_test tests/emu_test.cu && ./emu_test"),
    md("## 2. GPU benchmark (takes ~2–4 min, mostly CPU-side reference checks)"),
    code("!nvcc -std=c++17 -O3 -arch=native -o run_bench bench/bench.cu -lcublas && ./run_bench 200"),
    code("import pandas as pd; pd.read_csv('results.csv')"),
    md("""
## 3. (Optional) Head-to-head vs llama.cpp on the same shape

llama.cpp's built-in op benchmark runs `MUL_MAT m=4096, n=1, k=14336`. That is the
same matrix as our `mlp down 4096x14336` row. Compare its `us/run` with our `time(us)`.

Compare formats of similar size (bits per weight, including scales):

| Ours | llama.cpp |
|---|---|
| int4: 4.5 | q4_0, q4_K: 4.5 |
| int3: 3.5 | q3_K: 3.44 |
| int2: 2.5 | q2_K: 2.63, q2_0: 2.25 |

Note: llama.cpp reads fp32 activations and writes fp32, our kernel uses fp16 for both.

Building takes about 10–20 min on Kaggle. `GGML_CUDA_NO_VMM` skips a multi-GPU memory
feature whose driver library CMake cannot find on Kaggle.
"""),
    code("""
!git clone --depth 1 https://github.com/ggml-org/llama.cpp /kaggle/working/llama.cpp 2>&1 | tail -1
!cd /kaggle/working/llama.cpp && cmake -B build -DGGML_CUDA=ON -DGGML_CUDA_NO_VMM=ON -DCMAKE_CUDA_ARCHITECTURES=native -DLLAMA_CURL=OFF > /dev/null && cmake --build build --target test-backend-ops -j 4 2>&1 | tail -2
"""),
    code("""
!cd /kaggle/working/llama.cpp && ./build/bin/test-backend-ops perf -o MUL_MAT -b CUDA0 -p "type_a=(f16|q4_0|q4_K|q3_K|q2_K|q2_0|iq3_xxs|iq2_xxs),type_b=f32,m=4096,n=1,k=14336," 2>&1 | sed -E 's/,bs=.*\\)//'
"""),
    code("!rm -rf /kaggle/working/llama.cpp"),
    md("Please share the outputs of cells 1–3 so the kernels can be tuned further."),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
(ROOT / "kaggle_bench.ipynb").write_text(json.dumps(nb, indent=1))
print("wrote kaggle_bench.ipynb with", len(cells), "cells")
