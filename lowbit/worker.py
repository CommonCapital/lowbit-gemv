"""Runs inside a Kaggle session and drives the engine there. lowbit/kaggle.py calls it.

Every answer is one line: MARK and JSON. Other printed lines are ignored.
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from . import engine as E

MARK = "\x1elowbit "
INPUT = Path(os.environ.get("LOWBIT_INPUT", "/kaggle/input"))
engine = None
job = None  # the model being made


def say(**value):
    print(MARK + json.dumps(value), flush=True)


def reports(f):
    """Sends problems back as a message instead of a traceback."""
    def run(*a, **k):
        try:
            f(*a, **k)
        except E.EngineError as e:
            say(error=str(e), status=e.status)
        except Exception as e:
            say(error=f"{type(e).__name__}: {e}", status=500)
    return run


def find_models():
    """Use finished models from notebooks or datasets the person attached to the session."""
    if not INPUT.is_dir():
        return
    for f in INPUT.rglob("int[234].lbq"):
        name, words = f.parent.name, f.parent / "tokenizer.json"
        target = E.models_dir() / name / f.name
        if name in E.MODELS and words.is_file() and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.unlink(missing_ok=True)  # a link to an input that was detached
            target.symlink_to(f)
            shutil.copyfile(words, target.parent / "tokenizer.json")


@reports
def setup():
    global engine
    fake = os.environ.get("LOWBIT_RUNNER")  # tests
    if not fake and not shutil.which("nvidia-smi"):
        raise E.EngineError("this Kaggle session has no GPU. In the notebook choose Settings, Accelerator, GPU T4 x2, start the session again and paste its new link", 503)
    try:
        import tokenizers  # noqa: F401
    except ImportError:
        say(step="Installing a Python package")
        if subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tokenizers"], capture_output=True).returncode:
            raise E.EngineError("a package could not be installed. Turn on Internet in the notebook's Session options", 503)
    try:
        E.runner_command()
    except E.EngineError:
        say(step="Building the GPU program, about a minute")
        r = subprocess.run([sys.executable, "-m", "lowbit", "build"], cwd=E.ROOT, capture_output=True, text=True)
        if r.returncode:
            raise E.EngineError("the GPU program could not be built: " + ((r.stderr or r.stdout).strip().splitlines() or ["no message"])[-1], 500)
    say(step="Looking for models and measuring the GPU")
    find_models()
    engine = E.Engine()
    say(ok=True)


def progress():
    if not job:
        return None
    code = job["process"].poll()
    out = {"model": job["model"], "bits": job["bits"], "seconds": int((job["ended"] or time.time()) - job["began"]), "done": code is not None, "error": None}
    if code is not None and not job["ended"]:
        job["ended"] = time.time()
    if code:
        lines = [l for l in job["log"].read_text(errors="replace").replace("\r", "\n").splitlines() if l.strip()]
        out["error"] = (lines or ["it stopped without a message"])[-1][:300]
    return out


@reports
def state():
    say(state={**engine.state(), "making": progress()})


@reports
def start(**plan):
    p = progress()
    if p and not p["done"] and job["gpu"] == str(plan.get("gpu")):
        raise E.EngineError("this GPU is busy making a model. Wait, or choose the other GPU", 409)
    engine.start(**plan)
    state()


@reports
def stop():
    engine.stop()
    state()


@reports
def make(model, bits):
    global job
    p = progress()
    if p and not p["done"]:
        raise E.EngineError("another model is being made", 409)
    if model not in E.MODELS or bits not in E.BITS:
        raise E.EngineError("the engine cannot make this model")
    gpu, s = engine.gpus[-1]["id"], engine.session
    if s and s.alive() and s.gpu == gpu:
        raise E.EngineError("a model is running on this GPU. Stop it first", 409)
    log = E.models_dir().parent / "compress.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        process = subprocess.Popen([sys.executable, "-m", "lowbit", "compress", model, "--bits", str(bits)], cwd=E.ROOT, stdout=f, stderr=f, start_new_session=True,
                                   env=dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=gpu, HF_HUB_DISABLE_PROGRESS_BARS="1"))
    job = {"model": model, "bits": bits, "gpu": gpu, "process": process, "log": log, "began": time.time(), "ended": None}
    state()


@reports
def answer(messages, options):
    # A stop is only noted, and acted on between tokens, so the model stays usable.
    stopped = []
    before = signal.signal(signal.SIGINT, lambda *_: stopped.append(1))
    pieces = engine.loaded().answer(messages, **options)
    try:
        while not stopped:
            try:
                say(text=next(pieces))
            except StopIteration as e:
                return say(end=e.value)
        say(stopped=True)
    finally:
        pieces.close()
        signal.signal(signal.SIGINT, before)


def close():
    if job and job["process"].poll() is None:
        os.killpg(job["process"].pid, signal.SIGKILL)
    if engine:
        engine._close()
