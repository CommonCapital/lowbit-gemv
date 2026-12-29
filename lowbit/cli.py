"""The lowbit command."""
import argparse
import getpass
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
from .engine import BITS, MAX_CONTEXT, MODELS, ROOT, RUNNER, SOURCES, EngineError, list_gpus, model_file, models_dir, ready_models, runner_command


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


def connect(a):
    """The engine: this computer's GPUs, and Kaggle's if asked."""
    from .kaggle import Places
    engine = Places(live=a.kaggle_live)
    if a.kaggle_live:
        print("On Kaggle: open a notebook, choose Settings, Accelerator, GPU T4 x2, then Run, Start Session.\n"
              "Then Run, Kaggle Jupyter Server, and copy the VS Code Compatible URL. It is a secret, so it stays hidden here.")
        link = os.environ.pop("LOWBIT_KAGGLE_LINK", None) or getpass.getpass("Link: ")
        engine.connect(link)
        step, k = None, engine.kaggle
        try:
            while k.status == "connecting":
                if k.step != step:
                    step = k.step
                    print(step + ".", flush=True)
                time.sleep(.2)
            k.ready()
        except BaseException:
            engine._close()
            raise
        print("Kaggle is connected.", flush=True)
    return engine


def load(engine, a):
    """Start the model named in the options, or the first one there is."""
    state, place = engine.state(), "in the Kaggle session" if a.kaggle_live else "on this computer"
    if not a.kaggle_live and not engine.here:
        raise EngineError(engine.problem + ". To use a Kaggle GPU, see: lowbit kaggle", 503)
    ready = [m for m in (state["kaggle"] if a.kaggle_live else state)["models"] if a.model in (None, m["id"]) and a.bits in (None, m["bits"])]
    if not ready:
        model, bits = a.model or "qwen3-4b", a.bits or 4
        raise EngineError(f"{MODELS[model][0]} in {bits}-bit is not {place} yet. "
                          + ("Make it on the page of lowbit serve, or attach a notebook that has it" if a.kaggle_live else f"Make it with: lowbit compress {model} --bits {bits}"))
    pick = next(m for m in ready if m["id"] == ready[-1]["id"])  # largest model, most bits
    print(f"Loading {MODELS[pick['id']][0]} in {pick['bits']}-bit.", flush=True)
    engine.start(pick["id"], bits=pick["bits"], context=a.context, gpu=f"kaggle:{a.gpu or 0}" if a.kaggle_live else a.gpu, keep_free=int(a.keep_free * 2**30))


def chat(a):
    engine = connect(a)
    try:
        load(engine, a)
    except BaseException:
        engine._close()
        raise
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
        engine._close()


def serve(a):
    from .jobs import Jobs
    from .kaggle import Places
    from .server import Server
    engine = Places(live=a.kaggle_live)  # the page asks for the live link
    a.kaggle_live = False
    jobs = Jobs()
    try:
        server = Server(engine, a.port, jobs)
    except OSError as e:
        engine._close()
        raise EngineError(f"cannot use port {a.port}: {e.strerror}. Choose another with --port")

    def leave(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, leave)
    try:
        if a.model:
            load(engine, a)
        url = f"http://127.0.0.1:{a.port}/app.html"
        print(f"The engine is running. Open {url}\nOnly this computer can reach it. Ctrl+C stops it.", flush=True)
        if not engine.state()["gpus"]:
            print(f"No GPU to use yet: {engine.problem}. You can plan on the page, and run jobs on your own Kaggle account.", flush=True)
        if a.open:
            webbrowser.open(url)
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        jobs.close()
        server.server_close()
        engine._close()


def kaggle(a):
    """Jobs on the person's own Kaggle account, through the official kaggle command."""
    from .jobs import EVERY, INSTALL, Jobs, installed
    jobs = Jobs(follow=False)

    def show(j):
        what = " ".join(str(x) for x in (j["settings"]["kind"], j["settings"].get("model"), j["settings"].get("bits") and f"{j['settings']['bits']}-bit") if x)
        print(f"{j['id']}  {j['state']:9s} {what}\n    {j['link']}" + (f"\n    {j['detail']}" if j["detail"] else ""))
        r = j["result"]
        if r and "answers" in r:
            for q, x in zip(j["settings"]["questions"], r["answers"]):
                print(f"\n> {q}\n{x['text']}\n[{x['tokens']} tokens, {x['tokens'] / max(x['seconds'], 1e-9):.0f} tokens/s on {r['gpu']}]")
        elif r:
            print("    " + (f"The model is in the notebook's output, {gb(r['bytes'])}" if "bytes" in r else f"Kaggle works: Python {r['python']}, {r['cpus']} CPUs"))

    def follow():
        """Until every job is finished. Ctrl+C only stops the watching."""
        last = {}
        print("Following. Ctrl+C stops the watching, not the job.")
        while any(j["open"] for j in jobs.state()["jobs"]):
            jobs.follow_once()
            for j in jobs.state()["jobs"]:
                if last.get(j["id"], j["state"] if not j["open"] else None) != j["state"]:
                    show(j)
                last[j["id"]] = j["state"]
            time.sleep(1)

    if not installed():
        raise EngineError("jobs need Kaggle's own command-line tool. In a terminal run:\n  " + "\n  ".join(INSTALL))
    if a.action == "list":
        for j in jobs.state()["jobs"]:
            show(j)
        return
    if a.action == "follow":
        return follow()
    if not sys.stdin.isatty():  # a script or a coding agent cannot say yes for a person
        raise EngineError("nothing was uploaded: only you can say yes to an upload, so run this yourself in a terminal", 403)
    name = a.user or input("Your Kaggle username: ")
    p = jobs.preview({"kind": a.action, "username": name, "model": a.model, "bits": a.bits, "questions": a.question, "source": a.source})
    print(f"\nThis would be uploaded to your Kaggle account as a private notebook:\n  {p['notebook']}\n"
          f"  GPU: {'T4 x2, uses your weekly GPU hours' if p['gpu'] else 'no'}. Internet: {'on' if p['internet'] else 'off'}. Stops after {p['longest'] // 60} minutes at most.\n  Command: {p['command']}")
    with tempfile.TemporaryDirectory() as d:
        for f in p["files"]:
            (Path(d) / f["name"]).write_text(f["text"], encoding="utf-8")
            print(f"  {f['name']}, {len(f['text'].encode()) / 1024:.0f} KB. Read it: {Path(d) / f['name']}")
        if input("\nType yes to upload and start it: ").strip().lower() != "yes":
            print("Nothing was uploaded.")
            return 1
    jobs.start(p["id"], p["digest"], True, wait=True)
    j = jobs.public(jobs.job(p["id"]))
    show(j)
    if j["open"]:
        follow()
    return 0 if jobs.job(p["id"])["state"] == "done" else 1


def main(argv=None):
    ap = argparse.ArgumentParser(prog="lowbit", description="Run low-bit Qwen3 models on your NVIDIA GPU, or on a Kaggle one.")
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
        p.add_argument("--kaggle-live", action="store_true", help="experimental: use a GPU in your open Kaggle session. Asks for its secret link")
        p.add_argument("--gpu", help="GPU number from lowbit doctor")
        p.add_argument("--keep-free", type=float, default=0, metavar="GB", help="GPU memory to leave unused")
        if run is serve:
            p.add_argument("--port", type=int, default=8765)
            p.add_argument("--open", action="store_true", help="open the page in the browser")
    p = command(kaggle, "run a job on your own Kaggle account, with Kaggle's official tool")
    p.add_argument("action", choices=("check", "make", "ask", "list", "follow"), help="check: a tiny test without GPU. make: make a model. ask: answer questions with a model you made")
    p.add_argument("--user", help="your Kaggle username")
    p.add_argument("--model", choices=MODELS, default="qwen3-4b")
    p.add_argument("--bits", type=int, choices=BITS, default=4)
    p.add_argument("--source", metavar="USER/NOTEBOOK", help="for ask: the notebook that has the model")
    p.add_argument("--question", action="append", help="for ask: a question. Can be given several times")
    a = ap.parse_args(argv)
    try:
        return a.run(a) or 0
    except EngineError as e:
        print(f"lowbit: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped.")
        return 130
