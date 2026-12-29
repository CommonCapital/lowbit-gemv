"""Loads a model into the GPU runner (run/qwen.cu) and turns chats into tokens."""
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from . import __version__

ROOT = Path(__file__).resolve().parent.parent
RUNNER = ROOT / ("run_qwen.exe" if os.name == "nt" else "run_qwen")
SOURCES = [ROOT / "run/qwen.cu", ROOT / "include/kernels.cuh", ROOT / "include/lowbit.cuh"]
MODELS = {  # id: (name, Hugging Face repository)
    "qwen3-0.6b": ("Qwen3 0.6B", "Qwen/Qwen3-0.6B"),
    "qwen3-1.7b": ("Qwen3 1.7B", "Qwen/Qwen3-1.7B"),
    "qwen3-4b": ("Qwen3 4B", "Qwen/Qwen3-4B"),
}
BITS = (4, 3, 2)
MAX_CONTEXT = 8192  # MAX_CTX in run/qwen.cu
CHUNK = 512         # prompt tokens read between two checks for a cancelled request. BATCH in run/qwen.cu


class EngineError(Exception):
    """A problem to show to the person. status is the HTTP status."""

    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


def models_dir():
    return Path(os.environ.get("LOWBIT_HOME") or Path.home() / ".lowbit") / "models"


def model_file(model, bits):
    return models_dir() / model / f"int{bits}.lbq"


def ready_models():
    return [{"id": m, "bits": b} for m in MODELS for b in BITS
            if model_file(m, b).is_file() and (models_dir() / m / "tokenizer.json").is_file()]


def runner_command():
    if os.environ.get("LOWBIT_RUNNER"):  # tests use a fake runner
        return [sys.executable, os.environ["LOWBIT_RUNNER"]]
    if not RUNNER.is_file():
        raise EngineError("the GPU program is not built yet. Run: lowbit build", 503)
    if any(s.stat().st_mtime > RUNNER.stat().st_mtime for s in SOURCES if s.exists()):
        raise EngineError("the GPU program is older than its source code. Run: lowbit build", 503)
    return [str(RUNNER)]


def list_gpus():
    if not os.environ.get("LOWBIT_RUNNER") and not shutil.which("nvidia-smi"):
        raise EngineError("no NVIDIA GPU found", 503)
    r = subprocess.run([*runner_command(), "info"], capture_output=True, text=True, timeout=120,
                       env=dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID"))
    gpus = []
    for line in r.stdout.splitlines():
        part = line.split(None, 4)
        if part and part[0] == "GPU":
            gpus.append({"id": part[1], "name": part[4], "memory": int(part[2]), "bandwidth": int(part[3])})
    if not gpus:
        raise EngineError((r.stderr.strip().splitlines() or ["no NVIDIA GPU found"])[-1], 503)
    return gpus


class Chat:
    """Qwen3's chat format, with thinking turned off. Same tokens as the official template."""

    def __init__(self, tokenizer):
        self.tok = tokenizer
        # Text such as <|im_end|> typed by a person stays plain text.
        self.tok.encode_special_tokens = True
        self.start, self.end = tokenizer.token_to_id("<|im_start|>"), tokenizer.token_to_id("<|im_end|>")
        self.stops = {self.end, tokenizer.token_to_id("<|endoftext|>")}

    def encode(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids

    def message(self, role, text):
        if role == "assistant" and "</think>" in text:
            text = text.split("</think>")[-1].lstrip("\n")
        return [self.start, *self.encode(f"{role}\n{text}"), self.end, *self.encode("\n")]

    def render(self, messages, limit, answer=True):
        """Tokens of a chat, at most limit. Leaves out the oldest messages if it is too long."""
        tail = [self.start, *self.encode("assistant\n<think>\n\n</think>\n\n")] if answer else []
        parts = [self.message(m["role"], m["content"]) for m in messages]
        system = parts.pop(0) if messages[0]["role"] == "system" else []
        room = limit - len(system) - len(tail)
        over = sum(map(len, parts)) - room
        if over > 0:
            # Leave out half a context at a time, so the next messages can reuse what the GPU has read.
            step = max(1, limit // 2)
            drop = -(-over // step) * step
            while len(parts) > 1 and drop > 0:
                drop -= len(parts.pop(0))
            if sum(map(len, parts)) > room:
                raise EngineError("this message is too long for the conversation length you chose")
        return [t for p in (system, *parts, tail) for t in p]


class Pieces:
    """Turns tokens into text, holding back characters that are not complete yet."""

    def __init__(self, tok):
        self.tok, self.held = tok, []

    def add(self, token):
        self.held.append(token)
        text = self.tok.decode(self.held)
        return "" if text.endswith("\ufffd") and len(self.held) < 8 else self.flush()

    def flush(self):
        text, self.held = self.tok.decode(self.held) if self.held else "", []
        return text


class Session:
    """One loaded model."""

    def __init__(self, gpu, model, bits, context, keep_free):
        self.gpu, self.model, self.bits, self.context = gpu, model, bits, context
        folder = models_dir() / model
        try:
            self.chat = Chat(load_tokenizer(folder / "tokenizer.json"))
        except EngineError:
            raise
        except Exception as e:
            raise EngineError(f"cannot read the tokenizer: {e}", 500)
        self.turn, self.waiting = threading.Lock(), 0
        self.cache = []  # tokens the GPU has read, by position
        self.errors = tempfile.TemporaryFile("w+")
        # Its own process group: Ctrl+C stops an answer, not the model.
        own = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
        self.process = subprocess.Popen(
            [*runner_command(), str(model_file(model, bits)), "serve", str(context), str(int(keep_free) >> 20)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.errors, text=True, bufsize=1,
            env=dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=gpu), **own)

    def wait_ready(self):
        for line in self.process.stdout:
            if line.startswith("READY"):
                return
        self.process.wait()
        self.errors.seek(0)
        lines = self.errors.read().strip().splitlines()
        raise EngineError(lines[-1] if lines else "the GPU program stopped while loading", 500)

    def alive(self):
        return self.process.poll() is None

    def close(self):
        self.process.kill()
        self.process.wait()
        # An answer in progress fails at its next token and lets go of the pipes.
        if self.turn.acquire(timeout=1):
            for f in (self.process.stdin, self.process.stdout, self.errors):
                try:
                    f.close()
                except OSError:
                    pass
            self.turn.release()

    def ask(self, line):
        try:
            self.process.stdin.write(line + "\n")
            self.process.stdin.flush()
            reply = self.process.stdout.readline().split(None, 1)
        except (OSError, ValueError):
            reply = []
        if not reply:
            raise EngineError("the model was stopped", 503)
        if reply[0] == "E":
            raise EngineError(f"the GPU program refused the request: {reply[1].strip()}", 500)
        return reply

    def read(self, ids):
        """Bring the cache to exactly ids, reusing what matches. Yields between chunks."""
        same = 0
        while same < min(len(ids), len(self.cache)) and ids[same] == self.cache[same]:
            same += 1
        del self.cache[same:]
        for i in range(same, len(ids), CHUNK):
            part = ids[i:i + CHUNK]
            self.ask(f"F {i} " + " ".join(map(str, part)))
            self.cache += part
            yield

    def generate(self, ids, most, temperature, top_p, top_k):
        """Yields None while reading the prompt, then tokens. Returns why it ended."""
        self.waiting += 1
        try:
            self.turn.acquire()
        finally:
            self.waiting -= 1
        try:
            yield from self.read(ids[:-1])
            token = ids[-1]
            for _ in range(most):
                new = int(self.ask(f"N {len(self.cache)} {token} {temperature} {top_p} {top_k}")[1])
                self.cache.append(token)
                if new in self.chat.stops:
                    return "stop"
                yield new
                token = new
            return "length"
        finally:
            self.turn.release()

    def read_ahead(self, messages):
        """Read a finished exchange while the person is typing, so the next answer starts sooner.

        The official format writes a past answer differently from the one being generated,
        so without this the last answer would be read again after the next message."""
        def work():
            with self.turn:
                try:
                    for _ in self.read(self.chat.render(messages, self.prompt_limit(), answer=False)):
                        if self.waiting:
                            return
                except EngineError:
                    pass
        threading.Thread(target=work, daemon=True).start()

    def prompt_limit(self):
        return self.context - min(512, self.context // 4)

    def answer(self, messages, max_tokens=None, temperature=0.7, top_p=0.8, top_k=20):
        """Yields text pieces ("" while reading the prompt). Returns {reason, prompt, tokens, seconds}."""
        ids = self.chat.render(messages, self.prompt_limit())
        most = min(max_tokens or self.context, self.context - len(ids))
        pieces, said, count, began = Pieces(self.chat.tok), [], 0, None
        stream = self.generate(ids, most, temperature, top_p, top_k)
        try:
            while True:
                try:
                    token = next(stream)
                except StopIteration as end:
                    reason = end.value
                    break
                text = ""
                if token is not None:
                    began = began or time.monotonic()
                    count += 1
                    text = pieces.add(token)
                    said.append(text)
                yield text
        finally:
            stream.close()
        took = time.monotonic() - began if began else 0
        rest = pieces.flush()
        if rest:
            said.append(rest)
            yield rest
        self.read_ahead([*messages, {"role": "assistant", "content": "".join(said)}])
        return {"reason": reason, "prompt": len(ids), "tokens": count, "seconds": took}


def load_tokenizer(path):
    try:
        from tokenizers import Tokenizer
    except ImportError:
        raise EngineError("the Python package tokenizers is missing. Run: pip install tokenizers", 500)
    return Tokenizer.from_file(str(path))


class Engine:
    def __init__(self):
        self.gpus = list_gpus()
        self.session = None
        self.changing = threading.Lock()

    def state(self):
        s = self.session
        running = {"model": s.model, "bits": s.bits, "context": s.context, "gpu": s.gpu} if s and s.alive() else None
        return {"version": __version__, "gpus": self.gpus, "running": running, "max_context": MAX_CONTEXT, "models": ready_models()}

    def start(self, model, bits=4, context=4096, gpu=None, keep_free=0):
        gpu = str(gpu if gpu is not None else self.gpus[0]["id"])
        if gpu not in [g["id"] for g in self.gpus]:
            raise EngineError(f"there is no GPU {gpu} here")
        if model not in MODELS:
            raise EngineError(f"unknown model {model}. Choose one of: {', '.join(MODELS)}")
        for value, name in ((bits, "bits"), (context, "context"), (keep_free, "keep_free")):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < 2 ** 50:
                raise EngineError(f"{name} must be a number")
        bits, context = int(bits), int(context)
        if bits not in BITS:
            raise EngineError("the engine runs 4, 3 and 2-bit weights")
        if not 256 <= context <= MAX_CONTEXT:
            raise EngineError(f"the conversation length must be 256 to {MAX_CONTEXT} tokens")
        if {"id": model, "bits": bits} not in ready_models():
            raise EngineError(f"{MODELS[model][0]} in {bits}-bit is not on this computer yet. Make it with: lowbit compress {model} --bits {bits}", 404)
        runner_command()
        if not self.changing.acquire(blocking=False):
            raise EngineError("another model is being loaded", 409)
        try:
            self._close()
            session = Session(gpu, model, bits, context, keep_free)
            try:
                session.wait_ready()
            except BaseException:
                session.close()
                raise
            self.session = session
        finally:
            self.changing.release()
        return self.state()

    def stop(self):
        if not self.changing.acquire(blocking=False):
            raise EngineError("a model is being loaded", 409)
        try:
            self._close()
        finally:
            self.changing.release()
        return self.state()

    def _close(self):
        session, self.session = self.session, None
        if session:
            session.close()

    def loaded(self):
        s = self.session
        if not s or not s.alive():
            raise EngineError("no model is running. Start one first", 503)
        return s
