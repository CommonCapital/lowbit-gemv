"""Local web server: the page in ui/ and an OpenAI-style chat address. This computer only."""
import json
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from .engine import ROOT, EngineError

TYPES = {".html": "text/html", ".css": "text/css", ".js": "text/javascript", ".svg": "image/svg+xml", ".png": "image/png", ".jpg": "image/jpeg", ".woff2": "font/woff2"}
LOCAL = {"127.0.0.1", "localhost", "::1"}
MAX_BODY = 4 << 20
# The browser refuses to load or send anything beyond this computer.
POLICY = ("default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self'; connect-src 'self'; "
          "base-uri 'none'; form-action 'self'; frame-ancestors 'none'")


def read_messages(body):
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise EngineError("messages must be a list with at least one message")
    out = []
    for i, m in enumerate(messages):
        role, text = (m.get("role"), m.get("content")) if isinstance(m, dict) else (None, None)
        if isinstance(text, list):
            if not all(isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str) for p in text):
                raise EngineError("only text messages are supported")
            text = "".join(p["text"] for p in text)
        if role == "developer":
            role = "system"
        if role not in ("user", "assistant") and not (role == "system" and i == 0) or not isinstance(text, str):
            raise EngineError("each message needs a role (user or assistant, or system for the first) and text")
        out.append({"role": role, "content": text})
    if out[-1]["role"] != "user":
        raise EngineError("the last message must be from the user")
    return out


def read_options(body):
    """Sampling options. Refuses what would silently change the answer."""
    for name in ("tools", "functions", "stop", "logprobs", "response_format"):
        if body.get(name) and body[name] != {"type": "text"}:
            raise EngineError(f"{name} is not supported yet")
    if body.get("n") not in (None, 1):
        raise EngineError("n must be 1")
    options = {}
    limits = {"max_tokens": (1, 1 << 20, int), "temperature": (0, 2, float), "top_p": (0, 1, float), "top_k": (1, 1000, int)}
    if body.get("max_completion_tokens") is not None:
        body = {**body, "max_tokens": body["max_completion_tokens"]}
    for name, (low, high, kind) in limits.items():
        v = body.get(name)
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not low <= v <= high or kind(v) != v:
            raise EngineError(f"{name} must be {'a whole number ' if kind is int else ''}from {low} to {high}")
        options[name] = kind(v)
    return options


class Handler(BaseHTTPRequestHandler):
    server_version, sys_version = "lowbit", ""

    def log_message(self, *args):
        pass

    # --- answers ---
    def send(self, status, kind, data):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", POLICY)
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def json(self, value, status=200):
        self.send(status, "application/json", json.dumps(value).encode())

    def error(self, message, status):
        self.json({"error": {"message": str(message), "type": "lowbit_error", "code": status}}, status)

    # --- requests ---
    def check_local(self):
        """Other websites must not reach the engine through the person's browser."""
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        try:
            name = urlsplit("//" + host).hostname
        except ValueError:
            name = None
        if name not in LOCAL or (origin is not None and origin != "http://" + host):
            raise EngineError("this address only answers its own page on this computer", 403)

    def body(self):
        if (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/json":
            raise EngineError("send JSON with Content-Type: application/json", 415)
        try:
            size = int(self.headers.get("Content-Length", ""))
        except ValueError:
            raise EngineError("Content-Length is missing", 411)
        if not 0 <= size <= MAX_BODY:
            raise EngineError("the request is too large", 413)
        try:
            value = json.loads(self.rfile.read(size))
        except ValueError:
            raise EngineError("the request is not valid JSON")
        if not isinstance(value, dict):
            raise EngineError("the request must be a JSON object")
        return value

    def handle_request(self, routes):
        try:
            self.check_local()
            path = urlsplit(self.path).path
            if path not in routes:
                raise EngineError("nothing at this address", 404)
            routes[path]()
        except EngineError as e:
            self.error(e, e.status)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        engine = self.server.engine
        routes = {"/" + f.name: lambda f=f: self.send(200, TYPES[f.suffix] + ("; charset=utf-8" if f.suffix in (".html", ".css", ".js") else ""), f.read_bytes())
                  for f in (ROOT / "ui").iterdir() if f.suffix in TYPES}
        if "/index.html" in routes:
            routes["/"] = routes["/index.html"]
        routes["/api/state"] = lambda: self.json(engine.state())
        routes["/v1/models"] = self.models
        routes["/api/jobs"] = lambda: self.json(self.jobs().state())
        self.handle_request(routes)

    do_HEAD = do_GET

    def do_POST(self):
        self.handle_request({"/api/start": self.start, "/api/stop": self.stop, "/api/make": self.make,
                             "/api/kaggle": self.kaggle, "/api/kaggle/off": self.kaggle_off, "/api/jobs/preview": self.job_preview, "/api/jobs/start": self.job_start, "/api/jobs/forget": self.job_forget,
                             "/v1/chat/completions": self.chat})

    def models(self):
        r = self.server.engine.state()["running"]
        self.json({"object": "list", "data": [{"id": r["model"], "object": "model", "owned_by": "lowbit"}] if r else []})

    def start(self):
        b = self.body()
        allowed = {k: b[k] for k in ("model", "bits", "context", "gpu", "keep_free") if k in b}
        if not isinstance(allowed.get("model"), str):
            raise EngineError("model is missing")
        self.json(self.server.engine.start(**allowed))

    def stop(self):
        self.body()
        self.json(self.server.engine.stop())

    def make(self):
        b = self.body()
        self.json(self.server.engine.make(b.get("model"), b.get("bits")))

    def jobs(self):
        if not self.server.jobs:
            raise EngineError("Kaggle jobs are not available here", 404)
        return self.server.jobs

    def job_preview(self):
        self.json(self.jobs().preview(self.body()))

    def job_start(self):
        b = self.body()
        self.json(self.jobs().start(b.get("id"), b.get("digest"), b.get("agree")))

    def job_forget(self):
        self.json(self.jobs().forget(self.body().get("id")))

    def kaggle(self):
        if not getattr(self.server.engine, "live", False):
            raise EngineError("live Kaggle links are off. Start lowbit serve with --kaggle-live to use them", 403)
        self.json(self.server.engine.connect(self.body().get("link", "")))

    def kaggle_off(self):
        self.body()
        self.json(self.server.engine.disconnect())

    def chat(self):
        b = self.body()
        messages, options = read_messages(b), read_options(b)
        session = self.server.engine.loaded()
        answer = session.answer(messages, **options)
        head = {"id": "chatcmpl-" + uuid.uuid4().hex, "created": int(time.time()), "model": session.model}
        usage = lambda end: {"prompt_tokens": end["prompt"], "completion_tokens": end["tokens"], "total_tokens": end["prompt"] + end["tokens"]}
        if not b.get("stream"):
            text = []
            while True:
                try:
                    text.append(next(answer))
                except StopIteration as e:
                    return self.json({**head, "object": "chat.completion", "usage": usage(e.value), "choices": [
                        {"index": 0, "finish_reason": e.value["reason"], "message": {"role": "assistant", "content": "".join(text)}}]})

        def event(value):
            self.wfile.write(f"data: {value if isinstance(value, str) else json.dumps(value)}\n\n".encode())

        def chunk(delta, reason=None):
            event({**head, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]})

        started = False
        try:
            while True:
                end = None
                try:
                    text = next(answer)
                except StopIteration as e:
                    text, end = "", e.value
                except EngineError as e:
                    if not started:
                        raise  # nothing sent yet, so this can be a normal error answer
                    return event({"error": {"message": str(e), "type": "lowbit_error", "code": e.status}})
                if not started:
                    started = True
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    chunk({"role": "assistant", "content": ""})
                if end:
                    chunk({}, end["reason"])
                    if (b.get("stream_options") or {}).get("include_usage"):
                        event({**head, "object": "chat.completion.chunk", "choices": [], "usage": usage(end)})
                    return event("[DONE]")
                if text:
                    chunk({"content": text})
                else:
                    self.wfile.write(b": reading\n\n")  # notices a closed page while the prompt is read
        finally:
            answer.close()


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, engine, port, jobs=None):
        self.engine, self.jobs = engine, jobs
        super().__init__(("127.0.0.1", port), Handler)
