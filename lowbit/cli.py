"""The lowbit command."""
import argparse
import importlib.util
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import webbrowser
from pathlib import Path

from . import __version__
from .engine import BITS, MAX_CONTEXT, MODELS, ROOT, RUNNER, SOURCES, Engine, EngineError, list_gpus, model_file, models_dir, ready_models, runner_command


def gb(n):
    return f"{n / 2**30:.1f} GB"


def build(a):
    nvcc = shutil.which("nvcc")
    if not nvcc:
        raise EngineError("nvcc was not found. Install the NVIDIA CUDA Toolkit, then open a new terminal")
    print("Building the GPU program. This takes about a minute.", flush=True)
    part = RUNNER.with_name("new_" + RUNNER.name)
    libs = Path(nvcc).resolve().parent.parent / "lib64"  # so the program finds cuBLAS without extra settings
    find = ["-Xlinker", "-rpath", "-Xlinker", str(libs)] if os.name != "nt" and libs.is_dir() else []
    try:
        if subprocess.run([nvcc, "-std=c++17", "-O3", f"-arch={a.arch}", "-o", str(part), str(SOURCES[0]), "-lcublas", *find]).returncode:
            raise EngineError("the build failed, see the messages above")
        os.replace(part, RUNNER)
    finally:
        part.unlink(missing_ok=True)
    print(f"Built {RUNNER}")


def doctor(a):
    """Checks everything the engine needs. Exit code 1 if something is missing."""
    good = True

    def line(ok, text, fix=""):
        nonlocal good
        good &= ok
        print(f"{'ok     ' if ok else 'MISSING'}  {text}" + (f"\n         {fix}" if not ok and fix else ""))

    line(bool(shutil.which("nvidia-smi")), "NVIDIA driver", "Install the driver for your GPU.")
    line(bool(shutil.which("nvcc")) or RUNNER.is_file(), "CUDA Toolkit (nvcc)", "Install the NVIDIA CUDA Toolkit.")
    line(importlib.util.find_spec("tokenizers") is not None, "Python package tokenizers", "Run: pip install tokenizers")
    try:
        gpus = list_gpus()
        line(True, "GPU program")
        for g in gpus:
            line(True, f"GPU {g['id']}: {g['name']}, {gb(g['memory'])}, reads and writes {g['bandwidth']} GB/s")
    except EngineError as e:
        line(False, "GPU program", str(e))
    ready = ready_models()
    line(bool(ready), "Models: " + (", ".join(f"{m['id']} {m['bits']}-bit" for m in ready) or f"none in {models_dir()}"),
         "Make one with: lowbit compress qwen3-4b --bits 4")
    return 0 if good else 1


def models(a):
    ready = [(m["id"], m["bits"]) for m in ready_models()]
    for m, (name, _) in MODELS.items():
        have = [f"{b}-bit ({gb(model_file(m, b).stat().st_size)})" for b in BITS if (m, b) in ready]
        print(f"{m:12s} {name:12s} {', '.join(have) or 'not on this computer'}")
    print(f"\nFolder: {models_dir()}")


def compress(a):
    missing = [p for p in ("torch", "transformers", "datasets") if importlib.util.find_spec(p) is None]
    if missing:
        raise EngineError(f"compressing needs more Python packages. Run: pip install {' '.join(missing)}")
    import torch
    if not torch.cuda.is_available():
        raise EngineError("PyTorch does not see an NVIDIA GPU")
    folder, repo = models_dir() / a.model, MODELS[a.model][1]
    target = model_file(a.model, a.bits)
    if target.exists() and not a.force:
        raise EngineError(f"{target} exists already. Add --force to make it again")
    folder.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".part")
    try:
        with tempfile.TemporaryDirectory() as d:
            r = subprocess.run([sys.executable, str(ROOT / "quality/eval_ppl.py"), "--model", repo, "--configs", f"gptq:{a.bits}",
                                "--windows", "2", "--calib", str(a.calib), "--export", str(part), "--out", str(Path(d) / "ppl.json")])
        if r.returncode:
            raise EngineError("compressing failed, see the messages above")
        from huggingface_hub import hf_hub_download
        shutil.copyfile(hf_hub_download(repo, "tokenizer.json"), folder / "tokenizer.json")
        os.replace(part, target)
    finally:
        part.unlink(missing_ok=True)
    print(f"Ready: {target} ({gb(target.stat().st_size)})")


def load(engine, a):
    """Start the model named in the options, or the first one on this computer."""
    ready = [m for m in ready_models() if a.model in (None, m["id"]) and a.bits in (None, m["bits"])]
    if not ready:
        model, bits = a.model or "qwen3-4b", a.bits or 4
        raise EngineError(f"{MODELS[model][0]} in {bits}-bit is not on this computer yet. Make it with: lowbit compress {model} --bits {bits}")
    pick = next(m for m in ready if m["id"] == ready[-1]["id"])  # largest model, most bits
    print(f"Loading {MODELS[pick['id']][0]} in {pick['bits']}-bit.", flush=True)
    engine.start(pick["id"], pick["bits"], a.context, a.gpu, int(a.keep_free * 2**30))


def chat(a):
    engine = Engine()
    load(engine, a)
    session, log = engine.loaded(), []
    print("Ready. /new starts over, /quit leaves, Ctrl+C stops an answer.\n")
    try:
        while True:
            try:
                text = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if text == "/quit":
                return
            if text == "/new":
                log = []
                print("New conversation.\n")
                continue
            if not text:
                continue
            # Ctrl+C is only noted, and acted on between tokens, so the model stays usable.
            stopped = []
            before = signal.signal(signal.SIGINT, lambda *_: stopped.append(1))
            answer, said, end, began = session.answer([*log, {"role": "user", "content": text}]), [], None, time.monotonic()
            try:
                while not stopped:
                    try:
                        piece = next(answer)
                    except StopIteration as e:
                        end = e.value
                        break
                    said.append(piece)
                    print(piece, end="", flush=True)
            except EngineError as e:
                print(f"\n{e}")
                if not session.alive():
                    return 1
                continue
            finally:
                answer.close()
                signal.signal(signal.SIGINT, before)
            if said:
                log += [{"role": "user", "content": text}, {"role": "assistant", "content": "".join(said)}]
            if end and end["tokens"] > 1:
                wait = time.monotonic() - began - end["seconds"]
                print(f"\n[{end['tokens']} tokens, {(end['tokens'] - 1) / end['seconds']:.0f} tokens/s, first word after {wait:.1f} s"
                      + (", stopped at the length limit]\n" if end["reason"] == "length" else "]\n"))
            else:
                print("\n")
    finally:
        engine.stop()


def serve(a):
    from .server import Server
    engine = Engine()
    try:
        server = Server(engine, a.port)
    except OSError as e:
        raise EngineError(f"cannot use port {a.port}: {e.strerror}. Choose another with --port")

    def leave(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, leave)
    try:
        if a.model:
            load(engine, a)
        url = f"http://127.0.0.1:{a.port}/app.html"
        print(f"The engine is running. Open {url}\nOnly this computer can reach it. Ctrl+C stops it.", flush=True)
        if a.open:
            webbrowser.open(url)
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
        engine._close()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="lowbit", description="Run low-bit Qwen3 models on your NVIDIA GPU.")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def command(run, text):
        p = sub.add_parser(run.__name__, help=text, description=text)
        p.set_defaults(run=run)
        return p

    command(doctor, "check that this computer has everything")
    command(build, "compile the GPU program").add_argument("--arch", default="native", help="GPU architecture for nvcc, such as sm_86")
    command(models, "list the models on this computer")
    p = command(compress, "download a model and make it smaller")
    p.add_argument("model", choices=MODELS)
    p.add_argument("--bits", type=int, choices=BITS, default=4)
    p.add_argument("--calib", type=int, default=64, help="calibration windows. Fewer is faster and less accurate")
    p.add_argument("--force", action="store_true", help="replace an existing model file")
    for run, text in ((chat, "talk to a model in this terminal"), (serve, "run the engine and the browser page")):
        p = command(run, text)
        p.add_argument("model", nargs="?", choices=MODELS)
        p.add_argument("--bits", type=int, choices=BITS)
        p.add_argument("--context", type=int, default=4096, help=f"conversation length in tokens, up to {MAX_CONTEXT}")
        p.add_argument("--gpu", help="GPU number from lowbit doctor")
        p.add_argument("--keep-free", type=float, default=0, metavar="GB", help="GPU memory to leave unused")
        if run is serve:
            p.add_argument("--port", type=int, default=8765)
            p.add_argument("--open", action="store_true", help="open the page in the browser")
    a = ap.parse_args(argv)
    try:
        return a.run(a) or 0
    except EngineError as e:
        print(f"lowbit: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped.")
        return 130
