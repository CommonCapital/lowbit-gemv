#!/usr/bin/env python3
"""Build kaggle_quality.ipynb: perplexity of a real model, our formats vs llama.cpp (needs GPU T4 x2)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ["include/lowbit.cuh", "quality/dump_pack.cu", "quality/quantize.py", "quality/ggml_quant.py", "quality/eval_ppl.py"]
MODEL = "Qwen/Qwen3-4B-Base"
LLAMA = """!git clone -q --depth 1 https://github.com/ggml-org/llama.cpp llama.cpp && git -C llama.cpp log -1 --format=%H
!cd llama.cpp && cmake -B build -DBUILD_SHARED_LIBS=ON > /dev/null && cmake --build build --target ggml-base -j 4 2>&1 | tail -1"""


def cell(kind, text):
    c = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
    return c if kind == "markdown" else {**c, "execution_count": None, "outputs": []}


cells = [cell("markdown", f"# lowbit-gemv quality: {MODEL} perplexity, our formats vs llama.cpp\n\n"
                          "Settings: GPU T4 x2, Internet on. The configs are split over both GPUs."),
         cell("code", "import os\nfor d in ('include', 'quality'): os.makedirs(d, exist_ok=True)")]
cells += [cell("code", f"%%writefile {f}\n" + (ROOT / f).read_text()) for f in FILES]
cells += [
    cell("markdown", "## 1. The Python quantizer matches pack_weights()"),
    cell("code", "!nvcc -std=c++17 -O2 -o dump_pack quality/dump_pack.cu && python quality/eval_ppl.py --check ./dump_pack"),
    cell("markdown", "## 2. llama.cpp's quantizers (small CPU library only)"),
    cell("code", LLAMA),
    cell("markdown", "## 3. Perplexity"),
    cell("code", f"""from huggingface_hub import snapshot_download
snapshot_download("{MODEL}", allow_patterns=["*.json", "*.safetensors", "*.txt"])
import subprocess
jobs = [["fp16", "gptq:4", "gptq:3", "gptq:2"],
        ["ggml:q4_0", "ggml:q4_K", "ggml:q3_K", "ggml:q2_K", "ggml:q2_0", "mse:4", "mse:3", "mse:2"]]
procs = [subprocess.Popen(["python", "quality/eval_ppl.py", "--model", "{MODEL}", "--calib-texts", "train", "--out", f"ppl{{g}}.json", "--configs", *c],
                          env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g)), stdout=open(f"log{{g}}.txt", "w"), stderr=subprocess.STDOUT)
         for g, c in enumerate(jobs)]
codes = [p.wait() for p in procs]
for g in range(2): print(open(f"log{{g}}.txt").read()[-3000:])
assert codes == [0, 0], codes"""),
    cell("code", """import json, math, statistics as st
R = {r["config"]: r for g in range(2) for r in json.load(open(f"ppl{g}.json"))["results"]}
base = R["fp16"]["nll"]
print(f"{'config':10s} {'bpw':>5s} {'ppl':>9s} {'vs fp16':>10s} {'+- (1 s.e.)':>11s} {'weight err':>10s}")
for c in ["fp16", "ggml:q4_0", "ggml:q4_K", "mse:4", "gptq:4", "ggml:q3_K", "mse:3", "gptq:3", "ggml:q2_K", "ggml:q2_0", "mse:2", "gptq:2"]:
    d = [x - y for x, y in zip(R[c]["nll"], base)]
    se = st.stdev(d) / math.sqrt(len(d))
    print(f"{c:10s} {R[c]['bpw']:5.2f} {R[c]['ppl']:9.3f} {100 * (math.exp(st.mean(d)) - 1):+9.1f}% {100 * se:10.2f}% {100 * R[c]['weight_err']:9.1f}%")
!rm -rf llama.cpp"""),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
(ROOT / "kaggle_quality.ipynb").write_text(json.dumps(nb, indent=1))
print("wrote kaggle_quality.ipynb with", len(cells), "cells")
