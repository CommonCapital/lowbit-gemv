"""The work of a Kaggle job. Runs inside the person's Kaggle notebook, see lowbit/jobs.py."""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from . import engine as E


def command(*args):
    """Runs a lowbit command. Its last lines explain a failure."""
    r = subprocess.run([sys.executable, "-u", "-m", "lowbit", *args], cwd=E.ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    lines = [l for l in r.stdout.replace("\r", "\n").splitlines() if l.strip()]
    print("\n".join(lines[-40:]), flush=True)
    if r.returncode:
        raise RuntimeError(f"lowbit {args[0]} failed: " + " / ".join(lines[-3:]))


def make(s):
    """Downloads a model and makes it smaller. The model stays in the notebook's output."""
    command("compress", s["model"], "--bits", str(s["bits"]))
    f = E.model_file(s["model"], s["bits"])
    digest = hashlib.sha256()
    with open(f, "rb") as data:
        for part in iter(lambda: data.read(1 << 20), b""):
            digest.update(part)
    return {"bytes": f.stat().st_size, "sha256": digest.hexdigest()}


def ask(s):
    """Answers questions with a model from the attached notebook."""
    from . import worker
    if not os.environ.get("LOWBIT_RUNNER"):
        command("build")
    worker.find_models()
    if not E.model_file(s["model"], s["bits"]).is_file():
        raise RuntimeError(f"{s['source']} has no {s['model']} in {s['bits']}-bit in its output")
    engine = E.Engine()
    began = time.time()
    try:
        engine.start(s["model"], s["bits"], context=4096)
        loaded, answers = time.time() - began, []
        for q in s["questions"]:
            text, pieces = [], engine.loaded().answer([{"role": "user", "content": q}], max_tokens=s["max_tokens"])
            while True:
                try:
                    text.append(next(pieces))
                except StopIteration as e:
                    end = e.value
                    break
            answers.append({"text": "".join(text), "tokens": end["tokens"], "seconds": round(end["seconds"], 3), "cut": end["reason"] == "length"})
        return {"gpu": engine.gpus[0]["name"], "loaded": round(loaded, 1), "answers": answers}
    finally:
        engine._close()


def run(settings, digest):
    """Always ends normally: the outcome is in results.json or failure.json."""
    out = Path(os.environ.get("LOWBIT_WORKING", "/kaggle/working"))
    began = time.time()
    try:
        result = {"make": make, "ask": ask}[settings["kind"]](settings)
        name, value = "results.json", {"hash": digest, "kind": settings["kind"], "seconds": round(time.time() - began, 1), **result}
    except BaseException as e:
        name, value = "failure.json", {"hash": digest, "error": f"{type(e).__name__}: {e}"[:2000]}
    (out / name).write_text(json.dumps(value))
    print(name, flush=True)
