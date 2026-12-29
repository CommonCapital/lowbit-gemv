"""Runs the engine on a Kaggle GPU, through Kaggle's own "Kaggle Jupyter Server" link.

Off unless the person starts lowbit with --kaggle-live. Jobs (lowbit/jobs.py) need no link.

The link opens the person's Kaggle session, so it is a secret: it is kept in memory only,
sent to Kaggle only, and never printed or returned to the page.
"""
import base64
import http.client
import http.cookiejar
import io
import json
import os
import threading
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from urllib.parse import parse_qs, quote, urlsplit

from .engine import ROOT, Engine, EngineError
from .worker import MARK

HOST = ".jupyter-proxy.kaggle.net"
FILES = (("lowbit", "*.py"), ("include", "*.cuh"), ("run", "qwen.cu"), ("quality", "*.py"))
LOST = "the link to Kaggle was lost. The session may have ended. Start it on Kaggle and paste its new link"
NAME = "lowbit-engine"  # marks our own kernels, so an old one can be found and closed


def check_link(link):
    """Splits a link into address and token. Refuses anything that is not Kaggle."""
    bad = EngineError("this is not a Kaggle link. Copy the VS Code Compatible URL from Run, Kaggle Jupyter Server")
    try:
        u = urlsplit(str(link).strip())
        host, port = u.hostname or "", u.port
    except ValueError:
        raise bad
    test = os.environ.get("LOWBIT_KAGGLE_TEST")  # tests use a Jupyter server on this computer
    if not (test and u.netloc == test) and not (u.scheme == "https" and host.endswith(HOST) and port in (None, 443) and not u.username):
        raise bad
    path = u.path.rstrip("/")
    for end in ("/tree", "/lab", "/api"):
        path = path[:-len(end)] if path.endswith(end) else path
    return f"{u.scheme}://{u.netloc}{path}", (parse_qs(u.query).get("token") or [""])[0]


class SameHost(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, url):
        if urlsplit(url).netloc != urlsplit(req.full_url).netloc:
            raise EngineError(LOST, 503)
        return super().redirect_request(req, fp, code, msg, headers, url)


class Link:
    """A Python process in the person's Kaggle session."""

    def __init__(self, link):
        self.base, self.token = check_link(link)
        self.jar = http.cookiejar.CookieJar()
        self.http = urllib.request.build_opener(SameHost, urllib.request.HTTPCookieProcessor(self.jar))
        self.kernel = self.session = self.ws = None
        self.me, self.used = uuid.uuid4().hex, 0

    def headers(self):
        h = {"User-Agent": "lowbit"}
        if self.token:
            h["Authorization"] = "token " + self.token
        for c in self.jar:
            if c.name == "_xsrf":
                h["X-XSRFToken"] = c.value
        return h

    def call(self, method, path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        r = urllib.request.Request(self.base + path, data, {**self.headers(), "Content-Type": "application/json"}, method=method)
        try:
            with self.http.open(r, timeout=30) as f:
                text = f.read()
        except urllib.error.HTTPError as e:
            e.close()
            raise EngineError(LOST if e.code in (401, 403, 404, 410, 502, 503) else f"Kaggle answered with error {e.code}", 503)
        except (OSError, http.client.HTTPException):
            raise EngineError("Kaggle cannot be reached. Check your internet connection", 503)
        try:
            return json.loads(text) if text else None
        except ValueError:
            raise EngineError(LOST, 503)

    def greet(self):
        """Gets the cookie that Jupyter wants to see again when we change something."""
        try:
            self.http.open(urllib.request.Request(self.base + "/tree", headers=self.headers()), timeout=30).close()
        except urllib.error.HTTPError as e:
            e.close()
        except (OSError, http.client.HTTPException):
            pass

    def open(self):
        self.greet()
        for s in self.call("GET", "/api/sessions"):
            if s.get("name") == NAME:
                self.call("DELETE", "/api/sessions/" + quote(s["id"]))
        s = self.call("POST", "/api/sessions", {"name": NAME, "path": NAME + "-" + self.me[:8], "type": "console", "kernel": {"name": "python3"}})
        self.session, self.kernel = s["id"], s["kernel"]["id"]

    def socket(self):
        if self.ws and time.monotonic() - self.used < 20:
            return self.ws
        self.drop()
        try:
            import websocket
        except ImportError:
            raise EngineError("the Python package websocket-client is missing. Run: pip install websocket-client", 500)
        url = f"ws{self.base[4:]}/api/kernels/{quote(self.kernel)}/channels?session_id={self.me}" + (f"&token={quote(self.token)}" if self.token else "")
        try:
            self.ws = websocket.create_connection(url, timeout=30, suppress_origin=True, header=[f"{k}: {v}" for k, v in self.headers().items()],
                                                  cookie="; ".join(f"{c.name}={c.value}" for c in self.jar) or None)
        except (OSError, websocket.WebSocketException):
            raise EngineError(LOST, 503)
        return self.ws

    def drop(self):
        ws, self.ws = self.ws, None
        if ws:
            try:
                ws.close(timeout=1)
            except Exception:
                pass

    def interrupt(self):
        self.call("POST", f"/api/kernels/{quote(self.kernel)}/interrupt", {})

    def run(self, code, patience=60):
        """Runs code and yields what the worker says. Closing it early stops the code.

        patience is how many seconds it may stay silent."""
        import websocket
        id = uuid.uuid4().hex
        message = json.dumps({"channel": "shell", "parent_header": {}, "metadata": {}, "buffers": [],
                              "header": {"msg_id": id, "msg_type": "execute_request", "username": "", "session": self.me, "version": "5.3", "date": ""},
                              "content": {"code": code, "silent": False, "store_history": False, "user_expressions": {}, "allow_stdin": False, "stop_on_error": False}})
        ws, done, rest = self.socket(), False, ""

        def read():
            """The next lines from the worker, or None at the end."""
            nonlocal done, rest
            quiet = time.monotonic()
            while True:
                try:
                    data = ws.recv()
                except websocket.WebSocketTimeoutException:
                    if time.monotonic() - quiet > patience:
                        raise EngineError("Kaggle stopped answering", 504)
                    ws.ping()
                    continue
                if not data:
                    raise websocket.WebSocketConnectionClosedException()
                m = json.loads(data)
                kind, c = m.get("msg_type") or m["header"]["msg_type"], m["content"]
                if kind == "status" and c["execution_state"] in ("dead", "restarting"):
                    raise EngineError("the Kaggle session ran out of memory or was restarted", 503)
                if m["parent_header"].get("msg_id") != id:
                    continue
                self.used = time.monotonic()
                if kind == "stream" and c["name"] == "stdout":
                    *lines, rest = (rest + c["text"]).split("\n")
                    found = [json.loads(l[len(MARK):]) for l in lines if l.startswith(MARK)]
                    if found:
                        return found
                elif kind == "error":
                    raise EngineError(f"the program on Kaggle failed: {c['ename']}: {c['evalue']}"[:300], 500)
                elif kind == "status" and c["execution_state"] == "idle":
                    done = True
                    return None

        try:
            ws.settimeout(10)
            ws.send(message)
            while (lines := read()) is not None:
                yield from lines
        except GeneratorExit:
            if not done:
                try:
                    self.interrupt()
                    while read() is not None:
                        pass
                except Exception:
                    self.drop()
            raise
        except (OSError, ValueError, KeyError, websocket.WebSocketException):
            self.drop()
            raise EngineError(LOST, 503)
        except EngineError:
            self.drop()
            raise

    def close(self):
        self.drop()
        if self.session:
            try:
                self.call("DELETE", "/api/sessions/" + quote(self.session))
            except EngineError:
                pass


def bundle():
    """The program's own files, as text."""
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for folder, pattern in FILES:
            for f in sorted((ROOT / folder).glob(pattern)):
                z.writestr(f"{folder}/{f.name}", f.read_bytes())
    return base64.b64encode(out.getvalue()).decode()


UNPACK = """
import base64, io, os, sys, zipfile
from pathlib import Path
_root = Path(os.environ.get("LOWBIT_SESSION", "/tmp")) / "lowbit_gemv"
with zipfile.ZipFile(io.BytesIO(base64.b64decode({data!r}))) as _z:
    for _n in _z.namelist():
        _f, _d = _root / _n, _z.read(_n)
        if not _f.is_file() or _f.read_bytes() != _d:  # an unchanged program is not built again
            _f.parent.mkdir(parents=True, exist_ok=True)
            _f.write_bytes(_d)
os.environ.setdefault("LOWBIT_HOME", "/kaggle/working/lowbit_home")
sys.path.insert(0, str(_root))
from lowbit import worker
worker.setup()
"""


class Kaggle:
    """The engine in a Kaggle session, with the same methods as Engine."""

    def __init__(self, link):
        self.link = Link(link)
        self.status, self.step, self.error = "connecting", "Opening the session", None
        self.known, self.turn = None, threading.Lock()
        self.answering = self.cancelled = self.closed = False
        threading.Thread(target=self._connect, daemon=True).start()

    def _connect(self):
        try:
            with self.turn:
                self.link.open()
                if self.closed:
                    return self.link.close()
                self.step = "Copying the engine to Kaggle"
                for m in self._lines(UNPACK.format(data=bundle()), 900):
                    self.step = m.get("step", self.step)
                self._state("worker.state()")
            self.status = "ready"
        except Exception as e:
            self._fail(e if isinstance(e, EngineError) else EngineError("connecting to Kaggle failed", 500))
            self.link.close()

    def _fail(self, e):
        if not self.closed:
            self.status, self.error = "failed", str(e)

    def _lines(self, code, patience=60):
        for m in self.link.run(code, patience):
            if "error" in m:
                raise EngineError(m["error"], m["status"])
            yield m

    def _state(self, code, patience=60):
        for m in self._lines(code, patience):
            self.known = m.get("state", self.known)

    def _ask(self, code, patience=60):
        """Ends an answer in progress, then asks for something that returns the new state."""
        self.ready()
        if self.answering:
            self.cancelled = True
            try:
                self.link.interrupt()
            except EngineError:
                pass
        if not self.turn.acquire(timeout=60):
            raise EngineError("Kaggle is busy. Try again in a moment", 409)
        try:
            self._state(code, patience)
        except EngineError as e:
            if str(e) == LOST:
                self._fail(e)
            raise
        finally:
            self.turn.release()

    def ready(self):
        if self.status != "ready":
            raise EngineError(self.error or "Kaggle is not connected yet", 503)

    def state(self):
        """What is known. Asks Kaggle again unless it is busy."""
        if self.status == "ready" and self.turn.acquire(blocking=False):
            try:
                self.link.call("GET", "/api/kernels/" + self.link.kernel)  # an ended session answers at once here
                self._state("worker.state()", 20)
            except EngineError as e:
                self._fail(e)
            finally:
                self.turn.release()
        return self.known

    def start(self, **plan):
        self._ask(f"worker.start(**{plan!r})", 600)

    def stop(self):
        self._ask("worker.stop()")

    def make(self, model, bits):
        self._ask(f"worker.make({model!r}, {bits!r})")

    # --- the running model, like Session ---
    @property
    def running(self):
        return self.known["running"] if self.status == "ready" and self.known else None

    @property
    def model(self):
        return self.running["model"] if self.running else None

    def alive(self):
        return bool(self.running)

    def answer(self, messages, **options):
        self.ready()
        with self.turn:
            self.answering, self.cancelled = True, False
            lines = self._lines(f"worker.answer({messages!r}, {options!r})", 300)
            try:
                for m in lines:
                    if "end" in m:
                        return m["end"]
                    if "stopped" in m:
                        break
                    yield m["text"]
                raise EngineError("the model was stopped", 503)
            except EngineError as e:
                if str(e) == LOST:
                    self._fail(e)
                raise
            finally:
                lines.close()
                self.answering = False

    def close(self):
        opened, self.closed, self.status = self.status == "ready", True, "off"

        def work():
            try:
                if self.answering:
                    self.link.interrupt()
                if opened and self.turn.acquire(timeout=5):
                    try:
                        for _ in self.link.run("worker.close()", 5):
                            pass
                    finally:
                        self.turn.release()
            except EngineError:
                pass
            self.link.close()
        t = threading.Thread(target=work, daemon=True)
        t.start()
        return t


class Places:
    """This computer's GPUs and Kaggle's, as one engine. Kaggle GPUs have ids like kaggle:0.

    One model runs at a time."""

    def __init__(self, live=False):
        self.live = live  # the person asked for live links
        self.kaggle, self.here, self.problem = None, None, None
        try:
            self.here = Engine()
        except EngineError as e:
            self.problem = str(e)

    def state(self):
        from . import __version__
        from .engine import MAX_CONTEXT
        s = self.here.state() if self.here else {"version": __version__, "gpus": [], "running": None, "max_context": MAX_CONTEXT, "models": []}
        k, far = self.kaggle, None
        if k:
            known = k.state()
            far = {"status": k.status, "step": k.step, "error": k.error, "models": [], "making": None}
            if k.status == "ready":
                s["gpus"] = s["gpus"] + [{**g, "id": "kaggle:" + g["id"], "name": g["name"] + " on Kaggle"} for g in known["gpus"]]
                far.update(models=known["models"], making=known["making"])
                if known["running"]:
                    s["running"] = {**known["running"], "gpu": "kaggle:" + known["running"]["gpu"]}
        return {**s, "problem": self.problem, "kaggle": far, "live": self.live}

    def start(self, model, gpu=None, **plan):
        if gpu is None:
            gpu = self.here.gpus[0]["id"] if self.here else "kaggle:0"
        gpu = str(gpu)
        if gpu.startswith("kaggle:"):
            if not self.kaggle:
                raise EngineError("Kaggle is not connected", 503)
            self.kaggle.start(model=model, gpu=gpu[7:], **plan)
            if self.here:
                self.here.stop()
        else:
            if not self.here:
                raise EngineError(self.problem, 503)
            self.here.start(model, gpu=gpu, **plan)
            if self.kaggle and self.kaggle.running:
                self.kaggle.stop()
        return self.state()

    def stop(self):
        if self.kaggle and self.kaggle.running:
            self.kaggle.stop()
        if self.here:
            self.here.stop()
        return self.state()

    def loaded(self):
        if self.kaggle and self.kaggle.running:
            return self.kaggle
        if self.here:
            return self.here.loaded()
        raise EngineError("no model is running. Start one first", 503)

    def connect(self, link):
        check_link(link)
        self.disconnect()
        self.kaggle = Kaggle(link)
        return self.state()

    def disconnect(self):
        k, self.kaggle = self.kaggle, None
        if k:
            k.close()
        return self.state()

    def make(self, model, bits):
        if not self.kaggle:
            raise EngineError("Kaggle is not connected", 503)
        self.kaggle.make(model, bits)
        return self.state()

    def _close(self):
        k, self.kaggle = self.kaggle, None
        if k:
            k.close().join(10)  # frees the Kaggle GPU memory
        if self.here:
            self.here._close()
