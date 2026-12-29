#!/usr/bin/env python3
"""Build kaggle_calib.ipynb: what makes our format lose on code? (needs GPU T4 x2)

Compares calibration on Wikipedia only with a mix of articles, Python tasks and
chat, and scores every format with and without a quantized embedding/lm_head.

--smoke builds a short version for a CPU: small model cut to two layers.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ["quality/quantize.py", "quality/ggml_quant.py", "quality/eval_ppl.py"]
ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--out", default=str(ROOT / "kaggle_calib.ipynb"))
a = ap.parse_args()
MODEL = "Qwen/Qwen3-0.6B-Base" if a.smoke else "Qwen/Qwen3-4B-Base"
SIZES = "--windows 2 --length 256 --calib 6 --max-layers 2" if a.smoke else "--windows 32 --calib 64"


def cell(kind, text):
    c = {"cell_type": kind, "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}
    return c if kind == "markdown" else {**c, "execution_count": None, "outputs": []}


cells = [
    cell("markdown", f"# Calibration text and quality on code: {MODEL}\n\nSettings: GPU T4 x2, Internet on."),
    cell("code", f'''
import os, subprocess, time, json, math, re, glob
os.makedirs("quality", exist_ok=True)
L, T0 = "/tmp/llama.cpp", time.time()
Q = "python quality/eval_ppl.py --model {MODEL} --texts test code js chat {SIZES} --head --llama " + L
MIX = "--calib-texts train mbpp robots"
def start(cmd, log, gpu):
    print(f"[{{time.time() - T0:.0f}}s] start {{log}}", flush=True)
    return log, subprocess.Popen(cmd, shell=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)), stdout=open(log, "w"), stderr=subprocess.STDOUT)
def finish(job):
    log, p = job
    code = p.wait()
    text = [l.split("\\r")[-1] for l in open(log).read().split("\\n")]
    text = [l for l in text if l.strip() and not re.search("Loading weights|examples/s|HF Hub|sequence length", l)]
    print(f"[{{time.time() - T0:.0f}}s] {{log}}: exit code {{code}}\\n" + "\\n".join(text[-30:]), flush=True)
'''),
]
cells += [cell("code", f"%%writefile {f}\n" + (ROOT / f).read_text()) for f in FILES]
cells += [
    cell("code", f'''
!git clone -q --depth 1 https://github.com/ggml-org/llama.cpp {{L}} && git -C {{L}} log -1 --format=%H
!cd {{L}} && cmake -B build -DBUILD_SHARED_LIBS=ON > /dev/null && cmake --build build --target ggml-base -j 4 2>&1 | tail -1
from huggingface_hub import snapshot_download
_ = snapshot_download("{MODEL}", allow_patterns=["*.json", "*.safetensors", "*.txt"])
'''),
    cell("code", '''
# Each GPU has its own queue. "a && b" would hide b if a fails, so use ";".
gpu0 = start(f"{Q} {MIX} --configs fp16 gptq:4 --out mix4.json; {Q} {MIX} --configs ggml:q4_K ggml:q3_K --out mixggml.json", "gpu0.log", 0)
gpu1 = start(f"{Q} {MIX} --configs gptq:3 --out mix3.json; {Q} --calib-texts train --configs gptq:4 --out wiki4.json", "gpu1.log", 1)
finish(gpu0); finish(gpu1)
'''),
    cell("code", '''
import statistics as st
R = [r for f in ("mix4.json", "mixggml.json", "mix3.json", "wiki4.json") if os.path.exists(f) for r in json.load(open(f))["results"]]
base = next(r for r in R if r["config"] == "fp16")["texts"]
print("windows:", {t: len(v) for t, v in base.items()})
print(f"{'calibration':12s}{'config':17s}" + "".join(f"{t:>16s}" for t in base))
def change(x, y):
    d = [p - q for p, q in zip(x, y)]
    return 100 * (math.exp(st.mean(d)) - 1), 100 * st.stdev(d) / math.sqrt(len(d))
for r in R:
    print(f"{'mix' if len(r['calib']) > 1 else 'wiki':12s}{r['config']:17s}" + "".join("%+9.1f%% +-%.1f" % change(r["texts"][t], base[t]) for t in base))
'''),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 5}
Path(a.out).write_text(json.dumps(nb, indent=1))
print(f"wrote {a.out} with {len(cells)} cells")
