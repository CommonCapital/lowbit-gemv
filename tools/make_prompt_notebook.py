#!/usr/bin/env python3
"""Build kaggle_prompt.ipynb: prompt reading in batches, checked against one token at a time and
compared with llama.cpp (needs GPU T4 x2). Add the output of kaggle_engine.ipynb as an input: it has the models.

--smoke uses the 0.6B model and leaves out llama.cpp.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ["pyproject.toml", "README.md", *(str(p.relative_to(ROOT)) for d, g in (("lowbit", "*.py"), ("include", "*.cuh"), ("ui", "*.*"))
                                          for p in sorted((ROOT / d).glob(g)) if p.suffix != ".jpg"),
         "run/qwen.cu", "tests/emu_test.cu", "tests/test_engine.py", "tests/fake_runner.py"]
ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--out", default=str(ROOT / "kaggle_prompt.ipynb"))
a = ap.parse_args()
MODEL, REPO = ("qwen3-0.6b", "Qwen/Qwen3-0.6B") if a.smoke else ("qwen3-4b", "Qwen/Qwen3-4B")


def cell(kind, text):
    c = {"cell_type": kind, "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}
    return c if kind == "markdown" else {**c, "execution_count": None, "outputs": []}


files = {f: (ROOT / f).read_text() for f in FILES}
cells = [
    cell("markdown", f"# lowbit: reading prompts in batches, {MODEL}\n\nSettings: GPU T4 x2, Internet on. Input: the output of the engine notebook."),
    cell("code", f"import os\nfiles = {files!r}\nfor name, text in files.items():\n    os.makedirs('lowbit_gemv/' + os.path.dirname(name), exist_ok=True)\n"
                 "    open('lowbit_gemv/' + name, 'w').write(text)\nos.chdir('lowbit_gemv')\nprint(len(files), 'files')"),
    cell("code", f'''
import glob, subprocess, sys, time, json
T0, L = time.time(), "/tmp/llama.cpp"
MODELS = os.path.dirname(glob.glob("/kaggle/input/**/models/{MODEL}/int4.lbq", recursive=True)[0])
os.makedirs("/tmp/home/models", exist_ok=True); os.symlink(MODELS, "/tmp/home/models/{MODEL}"); os.environ["LOWBIT_HOME"] = "/tmp/home"
def start(cmd, log, gpu=0):
    return subprocess.Popen(cmd, shell=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)), stdout=open(log, "w"), stderr=subprocess.STDOUT)
def finish(p, log, lines=30):
    code = p.wait()
    print(f"[{{time.time() - T0:.0f}}s] {{log}}: exit code {{code}}\\n" + "\\n".join([l for l in open(log).read().split("\\n") if l.strip()][-lines:]), flush=True)
    return code
def run(cmd, log, gpu=0, lines=30): return finish(start(cmd, log, gpu), log, lines)
print(MODELS, os.listdir(MODELS))
'''),
    cell("markdown", "## 1. Build and self-tests"),
    cell("code", '''
build = None
''' + ('' if a.smoke else '''
build = start(f"""git clone -q --depth 1 https://github.com/ggml-org/llama.cpp {L} && git -C {L} log -1 --format=%H && cd {L} &&
cmake -B build -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=ON -DGGML_CUDA_NO_VMM=ON -DCMAKE_CUDA_ARCHITECTURES=75 > /dev/null &&
nice -n 19 cmake --build build --target llama-bench llama-quantize -j 4 | tail -2""", "llama_build.log")
''') + '''
run("pip install -q -e . 2>&1 | tail -3; lowbit build && ldd run_qwen | grep -i blas", "build.log")
assert os.path.exists("run_qwen")
run("nvcc -std=c++17 -O2 -arch=native -o emu_test tests/emu_test.cu && ./emu_test | tail -5; python tests/test_engine.py 2>&1 | tail -3", "tests.log")
'''),
    cell("markdown", "## 2. Batches and one token at a time give the same results"),
    cell("code", f'''
import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer
text = "\\n\\n".join(load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"])
ids = np.array(Tokenizer.from_file(MODELS + "/tokenizer.json").encode(text, add_special_tokens=False).ids, dtype=np.int32)
def windows(name, count, length): np.concatenate([[count, length], ids[:count * length]]).astype(np.int32).tofile(name)
windows("short.bin", 4, 256); windows("mid.bin", {4 if a.smoke else 3}, 2048); windows("long.bin", 1, 8192)
for w in ("short", "mid"{', "long"' if a.smoke else ''}):
    jobs = [(b, start(f"./run_qwen {{MODELS}}/int{{b}}.lbq compare {{w}}.bin", f"compare{{b}}_{{w}}.log", 4 - b)) for b in (4, 3)]
    for b, p in jobs: finish(p, f"compare{{b}}_{{w}}.log", {4 if a.smoke else 3})
'''),
    cell("markdown", "## 3. Speed (nothing else running)"),
    cell("code", ('' if a.smoke else f'''
finish(build, "llama_build.log")
from huggingface_hub import snapshot_download
SNAP = snapshot_download("{REPO}", allow_patterns=["*.json", "*.safetensors", "*.txt"])
run(f"""pip install -q --no-deps {{L}}/gguf-py; python {{L}}/convert_hf_to_gguf.py {{SNAP}} --outtype f16 --outfile /tmp/f16.gguf 2>&1 | tail -2
for t in Q4_K_M Q4_0 Q3_K_M; do {{L}}/build/bin/llama-quantize /tmp/f16.gguf /tmp/$t.gguf $t 2>&1 | tail -1; done; ls -l /tmp/*.gguf""", "gguf.log")
''') + f'''
for r in range({1 if a.smoke else 2}):
    for b in (4, 3):
        for n in ((4, 8, 12, 16, 24, 32, 64, 128) if r == 0 else ()) + (512, 2048, 4096):
            run(f"./run_qwen {{MODELS}}/int{{b}}.lbq read {{n}} 3 | grep READ", f"read{{b}}.log")
''' + ('' if a.smoke else '''
    models = " ".join(f"-m /tmp/{t}.gguf" for t in ("Q4_K_M", "Q4_0", "Q3_K_M"))
    run(f"{L}/build/bin/llama-bench {models} -p 32,128,512,2048,4096 -n 0 -r 3 -ngl 99", "llama_bench.log")
''') + '''
for b in (4, 3): run(f"./run_qwen {MODELS}/int{b}.lbq bench 128 3 | tail -1", f"bench{b}.log")
'''),
    cell("markdown", "## 4. A long prompt through the engine"),
    cell("code", f'''
server = subprocess.Popen(["lowbit", "serve"], stdout=open("serve.log", "w"), stderr=subprocess.STDOUT)
import urllib.request
def call(path, body): return json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8765" + path, json.dumps(body).encode(), {{"Content-Type": "application/json"}}), timeout=600))
for _ in range(60):
    try: urllib.request.urlopen("http://127.0.0.1:8765/api/state"); break
    except OSError: time.sleep(1)
long = "The quick brown fox jumps over the lazy dog. " * 300
for b in (4, 3):
    for q in (long + "\\nWhich animal jumps? Answer with one word.", long[:len(long) // 2] + "The secret word is banana. " + long[len(long) // 2:] + "\\nWhat is the secret word? Answer with one word.", "Write a Python function that checks whether a string is a palindrome."):
        call("/api/start", dict(model="{MODEL}", bits=b, context=4096, gpu="0", keep_free=0))
        t = time.time(); r = call("/v1/chat/completions", dict(messages=[dict(role="user", content=q)], temperature=0, max_tokens=1)); t = time.time() - t
        r = call("/v1/chat/completions", dict(messages=[dict(role="user", content=q)], temperature=0, max_tokens=150))
        print(f"{{b}}-bit: {{r['usage']['prompt_tokens']}} prompt tokens, first token after {{t:.2f}} s: {{r['choices'][0]['message']['content']!r}}", flush=True)
        call("/api/stop", {{}})
server.terminate(); print("server exit code", server.wait(20))
!nvidia-smi --query-gpu=name,memory.used --format=csv
'''),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
Path(a.out).write_text(json.dumps(nb, indent=1))
print("wrote", a.out, "with", len(cells), "cells")
