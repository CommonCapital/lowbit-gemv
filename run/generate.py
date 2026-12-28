#!/usr/bin/env python3
"""Generate text with run_qwen.  generate.py MODEL.lbq "prompt" [-n 100] [--tokenizer Qwen/Qwen3-4B-Base]"""
import argparse
import os
import subprocess
import tempfile

import numpy as np
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("prompts", nargs="+")
ap.add_argument("-n", type=int, default=100)
ap.add_argument("--tokenizer", default="Qwen/Qwen3-4B-Base")
ap.add_argument("--runner", default="./run_qwen")
a = ap.parse_args()
tok = AutoTokenizer.from_pretrained(a.tokenizer)
with tempfile.TemporaryDirectory() as d:
    i, o = os.path.join(d, "in.bin"), os.path.join(d, "out.bin")
    for p in a.prompts:
        np.array(tok(p).input_ids, np.int32).tofile(i)
        r = subprocess.run([a.runner, a.model, "gen", i, str(a.n), o], check=True, capture_output=True, text=True)
        print(f"--- {r.stdout.strip().splitlines()[-1]}\n{p}\033[1m{tok.decode(np.fromfile(o, np.int32), skip_special_tokens=True)}\033[0m\n", flush=True)
