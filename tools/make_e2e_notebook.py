#!/usr/bin/env python3
"""Build kaggle_e2e.ipynb: Qwen3 text generation on our kernel vs llama.cpp (needs GPU T4 x2).

--smoke builds a short version: small model, our side only.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ["include/lowbit.cuh", "include/kernels.cuh", "quality/dump_pack.cu", "quality/quantize.py", "quality/export.py",
         "quality/ggml_quant.py", "quality/eval_ppl.py", "run/qwen.cu", "run/generate.py"]
ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--out", default=str(ROOT / "kaggle_e2e.ipynb"))
a = ap.parse_args()
MODEL = "Qwen/Qwen3-0.6B-Base" if a.smoke else "Qwen/Qwen3-4B-Base"
SIZES = "--windows 4 --length 512 --calib 32" if a.smoke else "--windows 32 --calib 64"


def cell(kind, text):
    c = {"cell_type": kind, "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}
    return c if kind == "markdown" else {**c, "execution_count": None, "outputs": []}


cells = [
    cell("markdown", f"# lowbit-gemv end to end: {MODEL}\n\nSettings: GPU T4 x2, Internet on."),
    cell("code", f'''
import os, subprocess, time, json, math, re
for d in ("include", "quality", "run"): os.makedirs(d, exist_ok=True)
MODEL, SMOKE, L = "{MODEL}", {a.smoke}, "/tmp/llama.cpp"
T0 = time.time()
def start(cmd, log, gpu=""):
    print(f"[{{time.time() - T0:.0f}}s] start {{log}}", flush=True)
    return subprocess.Popen(cmd, shell=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)), stdout=open(log, "w"), stderr=subprocess.STDOUT)
def finish(p, log, lines=25):
    code = p.wait()
    text = [l.split("\\r")[-1] for l in open(log).read().split("\\n")]
    text = [l for l in text if l.strip() and not re.search("Loading weights|examples/s|HF Hub|sequence length", l)]
    print(f"[{{time.time() - T0:.0f}}s] {{log}}: exit code {{code}}\\n" + "\\n".join(text[-lines:]), flush=True)
def run(cmd, log, gpu="", lines=25): finish(start(cmd, log, gpu), log, lines)
'''),
]
cells += [cell("code", f"%%writefile {f}\n" + (ROOT / f).read_text()) for f in FILES]
cells += [
    cell("markdown", "## 1. Self-tests and build"),
    cell("code", '''
run("nvcc -std=c++17 -O2 -o dump_pack quality/dump_pack.cu && python quality/eval_ppl.py --check ./dump_pack", "check.log")
run("nvcc -std=c++17 -O3 -arch=native -o run_qwen run/qwen.cu -lcublas && ls -l run_qwen", "build.log", gpu=0)
from huggingface_hub import snapshot_download
SNAP = snapshot_download(MODEL, allow_patterns=["*.json", "*.safetensors", "*.txt"])
if not SMOKE:
    build = start(f"""git clone -q --depth 1 https://github.com/ggml-org/llama.cpp {L} && git -C {L} log -1 --format=%H && cd {L} &&
cmake -B build -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=ON -DGGML_CUDA_NO_VMM=ON -DCMAKE_CUDA_ARCHITECTURES=75 > /dev/null &&
nice -n 19 cmake --build build --target llama-bench llama-quantize -j 4 | tail -2""", "llama_build.log")
'''),
    cell("markdown", "## 2. GPTQ, packed export and quality"),
    cell("code", f'''
Q = f"python quality/eval_ppl.py --model {{MODEL}} --texts test code js chat {SIZES}"
p4 = start(f"{{Q}} --configs gptq:4 --export int4.lbq --save-windows windows.bin --out q4.json", "gptq4.log", 0)
p3 = start(f"{{Q}} --configs gptq:3 --export int3.lbq --out q3.json", "gptq3.log", 1)
finish(p4, "gptq4.log"); finish(p3, "gptq3.log")
'''),
    cell("markdown", "## 3. The runner gives the same loss as PyTorch, and llama.cpp quality"),
    cell("code", '''
if not SMOKE:
    finish(build, "llama_build.log")
    base = start(f"{Q} --configs fp16 ggml:q4_K ggml:q3_K --llama {L} --out base.json", "base.log", 0)
for b in (4, 3): run(f"./run_qwen int{b}.lbq nll windows.bin 4", f"nll{b}.log", 1)
for b in (4, 3):
    ref = json.load(open(f"q{b}.json"))["results"][0]["texts"]["test"]
    got = [float(l.split()[2]) for l in open(f"nll{b}.log") if l.startswith("NLL")]
    print(f"int{b} loss per window, runner vs PyTorch:", [(round(g, 4), round(r, 4)) for g, r in zip(got, ref)])
if not SMOKE:
    finish(base, "base.log")
    run(f"""pip install -q --no-deps {L}/gguf-py; python {L}/convert_hf_to_gguf.py {SNAP} --outtype f16 --outfile /tmp/f16.gguf 2>&1 | tail -2
for t in Q4_K_M Q4_0 Q3_K_M Q3_K_S; do {L}/build/bin/llama-quantize /tmp/f16.gguf /tmp/$t.gguf $t 2>&1 | tail -1; done; ls -l /tmp/*.gguf""", "gguf.log")
'''),
    cell("markdown", "## 4. Speed (nothing else running, two rounds)"),
    cell("code", '''
for r in range(1 if SMOKE else 2):
    for b in (4, 3):
        for n in (128, 512): run(f"./run_qwen int{b}.lbq bench {n} 3", f"bench{b}.log", 0, 8 if r == 0 and n == 128 else 1)
    if not SMOKE:
        models = " ".join(f"-m /tmp/{t}.gguf" for t in ("Q4_K_M", "Q4_0", "Q3_K_M", "Q3_K_S"))
        run(f"{L}/build/bin/llama-bench {models} -p 0 -n 128,512 -r 3 -ngl 99", "llama_bench.log", 0)
'''),
    cell("markdown", "## 5. Generated text"),
    cell("code", '''
prompts = ["The capital of Kazakhstan is", "def fibonacci(n):", "Question: Why is the sky blue?\\nAnswer:"]
for b in (4, 3):
    r = subprocess.run(["python", "run/generate.py", f"int{b}.lbq", *prompts, "-n", "80", "--tokenizer", MODEL],
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES="0"), capture_output=True, text=True)
    print(f"===== int{b} (exit code {r.returncode})\\n{r.stdout}{'' if r.returncode == 0 else r.stderr[-1500:]}")
'''),
    cell("code", '''
import statistics as st
R = {}
for f in ("base.json", "q4.json", "q3.json"):
    if os.path.exists(f): R.update({r["config"]: r for r in json.load(open(f))["results"]})
if "fp16" in R:
    print(f"{'config':10s}" + "".join(f"{t:>22s}" for t in ("test", "code", "js", "chat")))
    for c, r in R.items():
        row = f"{c:10s}"
        for t in ("test", "code", "js", "chat"):
            d = [x - y for x, y in zip(r["texts"][t], R["fp16"]["texts"][t])]
            row += f"{math.exp(st.mean(r['texts'][t])):9.3f} {100 * (math.exp(st.mean(d)) - 1):+6.1f}%+-{100 * st.stdev(d) / math.sqrt(len(d)):.1f}"
        print(row)
'''),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
Path(a.out).write_text(json.dumps(nb, indent=1))
print("wrote", a.out, "with", len(cells), "cells")
