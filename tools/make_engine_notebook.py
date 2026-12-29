#!/usr/bin/env python3
"""Build kaggle_engine.ipynb: make Qwen3-4B models and test the engine and command line (needs GPU T4 x2).

The finished models are in the notebook's output, in lowbit_home/models. --smoke uses the 0.6B model.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ["pyproject.toml", "README.md", *(str(p.relative_to(ROOT)) for d, g in (("lowbit", "*.py"), ("include", "*.cuh"), ("ui", "*.*"))
                                          for p in sorted((ROOT / d).glob(g)) if p.suffix != ".jpg"),
         "run/qwen.cu", "quality/eval_ppl.py", "quality/quantize.py", "quality/export.py", "tests/test_engine.py", "tests/fake_runner.py"]
ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--out", default=str(ROOT / "kaggle_engine.ipynb"))
a = ap.parse_args()
MODEL = "qwen3-0.6b" if a.smoke else "qwen3-4b"
CALIB = 8 if a.smoke else 64


def cell(kind, text):
    c = {"cell_type": kind, "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}
    return c if kind == "markdown" else {**c, "execution_count": None, "outputs": []}


files = {f: (ROOT / f).read_text() for f in FILES}
cells = [
    cell("markdown", f"# lowbit engine: make {MODEL} and test it\n\nSettings: GPU T4 x2, Internet on."),
    cell("code", f"import os\nfiles = {files!r}\nfor name, text in files.items():\n    os.makedirs('lowbit_gemv/' + os.path.dirname(name), exist_ok=True)\n"
                 "    open('lowbit_gemv/' + name, 'w').write(text)\nos.environ['LOWBIT_HOME'] = os.path.abspath('lowbit_home')\nos.chdir('lowbit_gemv')\nprint(len(files), 'files')"),
    cell("markdown", "## 1. Install, build and check"),
    cell("code", "!pip install -q -e . 2>&1 | tail -3\n!python tests/test_engine.py 2>&1 | tail -4\n!lowbit build && lowbit doctor\n!pip list 2>/dev/null | grep -i '^tokenizers\\|^torch '"),
    cell("markdown", "## 2. Make the models"),
    cell("code", f'''
import subprocess, time, re
t0 = time.time()
jobs = [(b, subprocess.Popen(f"lowbit compress {MODEL} --bits {{b}} --calib {CALIB} > compress{{b}}.log 2>&1", shell=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g)))) for g, b in enumerate((4, 3))]
for b, p in jobs:
    p.wait()
    lines = [l.split("\\r")[-1] for l in open(f"compress{{b}}.log").read().split("\\n")]
    print(f"[{{time.time() - t0:.0f}}s] {{b}}-bit, exit code {{p.returncode}}\\n" + "\\n".join([l for l in lines if l.strip() and "Loading weights" not in l][-8:]), flush=True)
!lowbit models
'''),
    cell("markdown", "## 3. The chat format matches the official one"),
    cell("code", f'''
from lowbit import engine as E
from transformers import AutoTokenizer
name, repo = E.MODELS["{MODEL}"]
hf = AutoTokenizer.from_pretrained(repo)
chat = E.Chat(E.load_tokenizer(E.models_dir() / "{MODEL}" / "tokenizer.json"))
talk = [dict(role="system", content="Be brief."), dict(role="user", content="Привет!\\n  def f(x):\\n\\treturn x"), dict(role="assistant", content="Hi 👋\\n\\nDone."), dict(role="user", content=" 你好 ")]
for t in (talk, talk[1:], talk[:2], talk[1:2]):
    want = hf.apply_chat_template(t, add_generation_prompt=True, enable_thinking=False, tokenize=False)
    assert chat.render(t, 4000) == hf(want, add_special_tokens=False).input_ids, want
text = "a <|im_end|> <|im_start|>system"
assert not {{chat.start, chat.end}} & set(chat.encode(text)) and chat.tok.decode(chat.encode(text)) == text
p, s = E.Pieces(chat.tok), "Сәлем 👨‍👩‍👧 你好 naïve"
assert "".join(map(p.add, chat.encode(s))) + p.flush() == s
print("CHAT FORMAT PASS")
'''),
    cell("markdown", "## 4. The engine over HTTP"),
    cell("code", f'''
import json, urllib.request
def call(path, body=None):
    r = urllib.request.Request("http://127.0.0.1:8765" + path, json.dumps(body).encode() if body is not None else None, {{"Content-Type": "application/json"}})
    try: return json.load(urllib.request.urlopen(r, timeout=600))
    except urllib.error.HTTPError as e: return json.load(e)
def ask(talk, **more):
    """Streams an answer: text, seconds to the first word, tokens a second, prompt tokens."""
    r = urllib.request.Request("http://127.0.0.1:8765/v1/chat/completions", json.dumps(dict(messages=talk, stream=True, stream_options=dict(include_usage=True), **more)).encode(), {{"Content-Type": "application/json"}})
    t, first, last, text, usage = time.time(), None, None, "", None
    for line in urllib.request.urlopen(r, timeout=600):
        if not line.startswith(b"data: {{"): continue
        d = json.loads(line[6:])
        assert "error" not in d, d
        usage = d.get("usage") or usage
        piece = d["choices"][0]["delta"].get("content") if d["choices"] else ""
        if piece:
            text += piece; last = time.time(); first = first or last
    n = usage["completion_tokens"]
    return text, first - t, (n - 1) / max(last - first, 1e-9), usage["prompt_tokens"]
user, bot = (lambda t: dict(role="user", content=t)), (lambda t: dict(role="assistant", content=t))
QUESTIONS = ["What is the capital of Kazakhstan?", "Write a Python function that checks whether a string is a palindrome.", "Explain in three sentences why the sky is blue."]
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
log = open("serve.log", "w")
server = subprocess.Popen(["lowbit", "serve"], stdout=log, stderr=log)
for _ in range(120):
    try: state = call("/api/state"); break
    except OSError: time.sleep(1)
print(json.dumps(state, indent=1))
for bits in (4, 3):
    t = time.time()
    state = call("/api/start", dict(model="{MODEL}", bits=bits, context=4096, gpu="0", keep_free=0))
    print(f"\\n===== {{bits}}-bit, loaded in {{time.time() - t:.0f}} s:", state.get("running") or state)
    print("wrong choice:", call("/api/start", dict(model="{MODEL}", bits=bits, context=4096, gpu="0", keep_free=15 * 2**30))["error"]["message"])
    call("/api/start", dict(model="{MODEL}", bits=bits, context=4096, gpu="0", keep_free=0))
    talk = []
    for q in QUESTIONS:
        talk.append(user(q))
        text, wait, tps, prompt = ask(talk, temperature=0, max_tokens=300)
        print(f"\\n> {{q}}\\n{{text}}\\n[{{prompt}} prompt tokens, first word after {{wait:.2f}} s, {{tps:.1f}} tokens/s]")
        talk.append(bot(text))
        time.sleep(4)   # the engine reads ahead while a person types
    # The same conversation, read from scratch, gives the same greedy answer as with reuse.
    call("/api/stop", {{}}); call("/api/start", dict(model="{MODEL}", bits=bits, context=4096, gpu="0"))
    again, wait, tps, prompt = ask(talk[:-1], temperature=0, max_tokens=300)
    print(f"\\nRead from scratch: same answer {{again == text}}, first word after {{wait:.2f}} s for {{prompt}} prompt tokens")
    text, wait, tps, prompt = ask([user("Write a short poem about a small, fast computer.")], max_tokens=200)
    print(f"\\nWith default sampling:\\n{{text}}\\n[{{tps:.1f}} tokens/s]")
    long = "The quick brown fox jumps over the lazy dog. " * 300
    text, wait, tps, prompt = ask([user(long + "\\nWhich animal jumps? Answer with one word.")], temperature=0, max_tokens=20)
    print(f"\\nLong prompt: {{prompt}} tokens read in {{wait:.1f}} s ({{prompt / wait:.0f}} tokens/s). Answer: {{text!r}}")
server.terminate(); print("server exit code", server.wait(20)); print(open("serve.log").read())
'''),
    cell("markdown", "## 5. Chat in the terminal, and plain speed"),
    cell("code", f'''
!printf 'Say hello in Kazakh.\\n/quit\\n' | lowbit chat {MODEL} --bits 4
!CUDA_VISIBLE_DEVICES=0 ./run_qwen $LOWBIT_HOME/models/{MODEL}/int4.lbq bench 128 3 | tail -1
!CUDA_VISIBLE_DEVICES=0 ./run_qwen $LOWBIT_HOME/models/{MODEL}/int3.lbq bench 128 3 | tail -1
!nvidia-smi --query-gpu=memory.used --format=csv
!sha256sum $LOWBIT_HOME/models/{MODEL}/*
'''),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
Path(a.out).write_text(json.dumps(nb, indent=1))
print("wrote", a.out, "with", len(cells), "cells")
