"""Runs jobs on the person's own Kaggle account, through Kaggle's official command-line tool.

The login stays with that tool: nothing here asks for, reads or stores a password or token.
Nothing is uploaded before Jobs.start gets a yes for exactly the files that Jobs.preview showed.
lowbit is not made or endorsed by Kaggle.
"""
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from .engine import BITS, MODELS, ROOT, EngineError, models_dir

INSTALL = ["pipx install kaggle", "kaggle auth login"]
FILES = (("lowbit", "*.py"), ("include", "*.cuh"), ("run", "qwen.cu"), ("quality", "*.py"))
LEFT_OUT = ("jobs.py", "kaggle.py", "server.py")  # only needed on this computer
KINDS = {  # kind: (GPU, Internet, longest run in seconds)
    "check": (False, False, 600),
    "make": (True, True, 3 * 3600),
    "ask": (True, False, 3600),
}
PUSH_TIMEOUT = 180
EVERY = 20           # seconds between two looks at one job
WAIT = 300           # after Kaggle says "too many requests"
DRAFT_LIFE = 3600    # a preview can be accepted for an hour
MAX_RESULT = 1 << 20
MAX_DOWNLOAD = 32 << 20  # with the log that the tool always adds
OPEN = ("starting", "unsure", "queued", "running", "unknown", "fetching")
NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]{0,49}")
NOTEBOOK = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]{0,49}/[a-z0-9][a-z0-9-]{2,99}")


class TooMany(EngineError):
    pass


class NotSignedIn(EngineError):
    pass


class TookTooLong(EngineError):
    pass


def tidy(text, most=400):
    """Kaggle's own words, safe to show: one line, no control characters."""
    lines = [l.strip() for l in text.splitlines() if l.strip() and "outdated `kaggle` version" not in l]
    return re.sub(r"[\x00-\x1f\x7f-\x9f]+", " ", " ".join(lines))[:most].strip(" .")


def installed():
    return shutil.which("kaggle") is not None


def kaggle(*args, timeout=60, watch=None):
    """Runs the official tool and returns what it printed. watch is a folder that must stay small."""
    program = shutil.which("kaggle")
    if not program:
        raise EngineError("the kaggle command was not found. In a terminal run: " + ", then: ".join(INSTALL), 503)
    with tempfile.TemporaryFile() as out:
        p = subprocess.Popen([program, *args], stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)
        end = time.monotonic() + timeout
        try:
            while True:
                try:
                    code = p.wait(.2)
                    break
                except subprocess.TimeoutExpired:
                    if time.monotonic() > end:
                        raise TookTooLong("Kaggle did not answer in time", 504)
                    if watch and sum(f.lstat().st_size for f in Path(watch).rglob("*")) > MAX_DOWNLOAD:
                        raise EngineError("the job's files are larger than expected, so they were not downloaded", 502)
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
        out.seek(0)
        text = out.read(1 << 20).decode(errors="replace")
    if re.search(r"\b429\b|too many requests", text, re.I) and (code or "push error" in text.lower()):
        raise TooMany("Kaggle got too many requests and asks to wait. lowbit pauses for a few minutes", 429)
    if code and re.search(r"authentication required|must log in|\b401\b|kaggle auth login", text, re.I):
        # Without --force the tool may say "already logged-in" although Kaggle no longer accepts it.
        raise NotSignedIn("Kaggle does not accept the sign-in of the kaggle command. In a terminal run: kaggle auth login --force", 401)
    if code:
        raise EngineError("Kaggle said: " + (tidy(text) or f"error {code}"), 502)
    return text


def signed_in():
    """The account name the tool is signed in with. This command prints no secrets."""
    m = re.search(r"^- username: (\S+)\s*$", kaggle("config", "view"), re.M)
    if not m or m[1] == "None":
        raise NotSignedIn("the kaggle command is not signed in. In a terminal run: kaggle auth login", 401)
    kaggle("kernels", "list", "--mine", "--page-size", "1")  # the name stays after a sign-in ends, so ask for something private
    return m[1]


def look(notebook):
    """(state, Kaggle's message) of a notebook's latest run."""
    text = kaggle("kernels", "status", notebook)
    m = re.search(r'has status "(?:\w+\.)?(\w+)"', text)
    word = m[1].upper() if m else ""
    state = {"QUEUED": "queued", "NEW_SCRIPT": "queued", "RUNNING": "running", "COMPLETE": "complete", "ERROR": "error"}.get(word)
    if not state:
        state = "cancelled" if word.startswith("CANCEL") else "unknown"
    m = re.search(r'Failure message: "(.*)"', text, re.S)
    return state, tidy(m[1]) if m else ""


def check_settings(b):
    """Refuses a bad job before it uses any GPU time."""
    kind = b.get("kind")
    if kind not in KINDS:
        raise EngineError(f"the kind of job must be one of: {', '.join(KINDS)}")
    s = {"kind": kind}
    if kind == "check":
        return s
    if b.get("model") not in MODELS or type(b.get("bits")) is not int or b["bits"] not in BITS:
        raise EngineError("choose a model and 4, 3 or 2-bit weights")
    s.update(model=b["model"], bits=b["bits"])
    if kind == "ask":
        q, source = b.get("questions"), b.get("source")
        if not isinstance(q, list) or not all(isinstance(x, str) and x.strip() for x in q) or not 1 <= len(q) <= 20:
            raise EngineError("write 1 to 20 questions")
        if sum(map(len, q)) > 20000 or max(map(len, q)) > 6000:
            raise EngineError("the questions are too long")
        if not isinstance(source, str) or not NOTEBOOK.fullmatch(source):
            raise EngineError("choose the Kaggle notebook that has the model, written as username/notebook-name")
        s.update(questions=[x.strip() for x in q], source=source, max_tokens=1024)
    return s


CHECK = '''import json, os, platform, time
began = time.time()
out = os.environ.get("LOWBIT_WORKING", "/kaggle/working")
try:
    name, value = "results.json", {"hash": HASH, "kind": "check", "python": platform.python_version(), "cpus": os.cpu_count(), "seconds": round(time.time() - began, 3)}
except Exception as e:
    name, value = "failure.json", {"hash": HASH, "error": str(e)[:2000]}
with open(os.path.join(out, name), "w") as f:
    json.dump(value, f)
print(name)'''
WORK = '''import os, sys
root = os.environ.get("LOWBIT_SESSION", "/tmp/lowbit_gemv")  # not in the notebook's output
for name, text in FILES.items():
    path = os.path.join(root, name)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
os.environ["CUDA_DEVICE_ORDER"], os.environ["CUDA_VISIBLE_DEVICES"] = "PCI_BUS_ID", "0"  # one of the two GPUs
os.environ["LOWBIT_HOME"] = HOME
sys.path.insert(0, root)
from lowbit import tasks
tasks.run(SETTINGS, HASH)'''


def build(owner, slug, settings, digest):
    """The two files that a job uploads."""
    gpu, internet, _ = KINDS[settings["kind"]]
    cells = [f"HASH = {digest!r}\nSETTINGS = {settings!r}"]
    if settings["kind"] == "check":
        cells.append(CHECK)
    else:
        files = {f"{d}/{f.name}": f.read_text(encoding="utf-8") for d, g in FILES for f in sorted((ROOT / d).glob(g)) if f.name not in LEFT_OUT}
        home = 'os.environ.get("LOWBIT_WORKING", "/kaggle/working") + "/lowbit_home"' if settings["kind"] == "make" else 'os.environ.get("LOWBIT_SESSION", "/tmp") + "/lowbit_home"'
        cells += ["FILES = " + repr(files), WORK.replace("HOME\n", home + "\n")]
    for i, c in enumerate(cells):
        compile(c, f"cell {i + 1}", "exec")
    notebook = {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": c.splitlines(keepends=True)} for c in cells],
                "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    meta = {"id": f"{owner}/{slug}", "title": slug.replace("-", " "), "code_file": "run.ipynb", "language": "python", "kernel_type": "notebook",
            "is_private": True, "enable_gpu": gpu, "enable_internet": internet, "dataset_sources": [], "competition_sources": [],
            "kernel_sources": [settings["source"]] if "source" in settings else []}
    return {"kernel-metadata.json": json.dumps(meta, indent=2), "run.ipynb": json.dumps(notebook, indent=1)}


def push_command(folder, settings):
    gpu, _, longest = KINDS[settings["kind"]]
    return ["kernels", "push", "-p", folder, "-t", str(longest), *(["--accelerator", "NvidiaTeslaT4"] if gpu else [])]


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def check_result(name, data, job):
    """Downloads are not trusted: right shape, right job, sensible sizes."""
    bad = EngineError("the job's result is not in the expected form", 502)
    try:
        v = json.loads(data)
    except (ValueError, RecursionError):
        raise bad
    if not isinstance(v, dict):
        raise bad
    if v.get("hash") != job["hash"]:
        raise EngineError("the result belongs to a different job, so it was not used", 502)
    num = lambda x: type(x) in (int, float) and 0 <= x < 1e15
    if name == "failure.json":
        if not isinstance(v.get("error"), str):
            raise bad
        return {"error": tidy(v["error"], 2000)}
    kind = job["settings"]["kind"]
    if v.get("kind") != kind or not num(v.get("seconds")):
        raise bad
    out = {"seconds": v["seconds"]}
    if kind == "check":
        if not isinstance(v.get("python"), str) or not num(v.get("cpus")):
            raise bad
        return {**out, "python": tidy(v["python"], 40), "cpus": v["cpus"]}
    if kind == "make":
        if not num(v.get("bytes")) or not re.fullmatch(r"[0-9a-f]{64}", str(v.get("sha256"))):
            raise bad
        return {**out, "bytes": v["bytes"], "sha256": v["sha256"]}
    a = v.get("answers")
    if not isinstance(v.get("gpu"), str) or not num(v.get("loaded")) or not isinstance(a, list) or len(a) != len(job["settings"]["questions"]):
        raise bad
    for x in a:
        if not isinstance(x, dict) or not isinstance(x.get("text"), str) or len(x["text"]) > 100000 or not num(x.get("tokens")) or not num(x.get("seconds")) or type(x.get("cut")) is not bool:
            raise bad
    return {**out, "gpu": tidy(v["gpu"], 80), "loaded": v["loaded"], "answers": [{k: x[k] for k in ("text", "tokens", "seconds", "cut")} for x in a]}


class Jobs:
    """The jobs of this computer, in a small local database. Unfinished ones are followed after a restart."""

    def __init__(self, follow=True):
        self.path = models_dir().parent / "jobs.db"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.db() as db:
            db.execute("CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, notebook TEXT, settings TEXT, hash TEXT, files TEXT, digest TEXT, created REAL, "
                       "state TEXT, detail TEXT DEFAULT '', result TEXT, changed REAL, looked REAL DEFAULT 0, tries INTEGER DEFAULT 0)")
            db.execute("CREATE TABLE IF NOT EXISTS notes (name TEXT PRIMARY KEY, value REAL)")
        self.closed = threading.Event()
        if follow:
            threading.Thread(target=self._follow, daemon=True).start()

    @contextmanager
    def db(self):
        db = sqlite3.connect(self.path, timeout=20)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def job(self, id):
        with self.db() as db:
            r = db.execute("SELECT * FROM jobs WHERE id=?", (str(id),)).fetchone()
        if not r:
            raise EngineError("there is no such job", 404)
        return {**dict(r), "settings": json.loads(r["settings"]), "files": json.loads(r["files"]), "result": json.loads(r["result"]) if r["result"] else None}

    def move(self, id, state, detail="", result=None, was=None):
        """Changes a job's state. With was, only if it is still in that state: True if it was."""
        with self.db() as db:
            n = db.execute("UPDATE jobs SET state=?, detail=?, result=COALESCE(?, result), changed=? WHERE id=?" + (" AND state=?" if was else ""),
                           (state, detail, json.dumps(result) if result is not None else None, time.time(), id, *([was] if was else []))).rowcount
        return n == 1

    def paused(self):
        with self.db() as db:
            r = db.execute("SELECT value FROM notes WHERE name='pause'").fetchone()
        return max(0, int(r["value"] - time.time())) if r else 0

    def _pause(self):
        with self.db() as db:
            db.execute("INSERT OR REPLACE INTO notes VALUES ('pause', ?)", (time.time() + WAIT,))

    def _wait_over(self):
        left = self.paused()
        if left:
            raise TooMany(f"Kaggle asked to wait. Try again in {left // 60 + 1} minutes", 429)

    def state(self):
        with self.db() as db:
            db.execute("DELETE FROM jobs WHERE state='draft' AND created<?", (time.time() - DRAFT_LIFE,))
            ids = [r["id"] for r in db.execute("SELECT id FROM jobs WHERE state!='draft' ORDER BY created DESC LIMIT 50")]
        return {"installed": installed(), "install": INSTALL, "paused": self.paused(), "jobs": [self.public(self.job(i)) for i in ids]}

    @staticmethod
    def public(j):
        return {**{k: j[k] for k in ("id", "notebook", "settings", "created", "state", "detail", "result")}, "open": j["state"] in OPEN,
                "link": "https://www.kaggle.com/code/" + j["notebook"]}

    # --- starting ---
    def preview(self, b):
        """Checks a job and shows exactly what it would upload. Uploads nothing."""
        s, name = check_settings(b), b.get("username")
        if not isinstance(name, str) or not NAME.fullmatch(name.strip()):
            raise EngineError("write your Kaggle username, the one in your profile's address")
        self._wait_over()
        self._account(name.strip())
        if s["kind"] == "ask":
            try:
                state = look(s["source"])[0]
            except (NotSignedIn, TooMany):
                raise
            except EngineError:
                raise EngineError(f"the notebook {s['source']} was not found, or your account cannot open it")
            if state != "complete":
                raise EngineError(f"the notebook {s['source']} has not finished a run, so it has no model yet")
        id = uuid.uuid4().hex[:10]
        s["job"] = id  # makes the settings, and their hash, belong to this job only
        h, slug = fingerprint(s), f"lowbit-{s['kind']}-{id}"
        files = build(name.strip().lower(), slug, s, h)
        digest = fingerprint([files, push_command("FOLDER", s)])
        with self.db() as db:
            db.execute("INSERT INTO jobs (id, notebook, settings, hash, files, digest, created, state, changed) VALUES (?,?,?,?,?,?,?,'draft',?)",
                       (id, f"{name.strip().lower()}/{slug}", json.dumps(s), h, json.dumps(files), digest, time.time(), time.time()))
        gpu, internet, longest = KINDS[s["kind"]]
        return {"id": id, "digest": digest, "notebook": f"{name.strip().lower()}/{slug}", "gpu": gpu, "internet": internet, "longest": longest,
                "command": "kaggle " + " ".join(push_command("FOLDER", s)), "files": [{"name": n, "text": t} for n, t in files.items()]}

    def _account(self, name):
        real = signed_in()
        if real.lower() != name.lower():
            raise EngineError(f"the kaggle command is signed in as {real}, not {name}. Use that name, or sign in to the other account with: kaggle auth login --force", 409)

    def start(self, id, digest, agree, wait=False):
        """Uploads and starts a job. Only with a yes, for exactly the files that were shown."""
        j = self.job(id)
        if agree is not True:
            raise EngineError("nothing was uploaded: it needs your yes first", 403)
        if not isinstance(digest, str) or digest != j["digest"] or digest != fingerprint([j["files"], push_command("FOLDER", j["settings"])]):
            raise EngineError("nothing was uploaded: these are not the files you were shown", 409)
        if time.time() - j["created"] > DRAFT_LIFE:
            raise EngineError("this preview is too old. Make a new one", 409)
        self._wait_over()
        if not self.move(id, "starting", was="draft"):  # a second click does not upload twice
            raise EngineError("this job was started already", 409)
        t = threading.Thread(target=self._push, args=(j,))
        t.start()
        if wait:
            t.join()
        return self.state()

    def _push(self, j):
        id = j["id"]
        try:
            self._account(j["notebook"].split("/")[0])
        except EngineError as e:
            if isinstance(e, TooMany):
                self._pause()
            return self.move(id, "refused", f"Not uploaded: {e}")
        try:
            with tempfile.TemporaryDirectory() as folder:
                for name, text in j["files"].items():
                    (Path(folder) / name).write_text(text, encoding="utf-8")
                text = kaggle(*push_command(folder, j["settings"]), timeout=PUSH_TIMEOUT)
        except TookTooLong:
            return self.move(id, "unsure", "The upload took too long. It may have started, so lowbit checks before anything else")
        except EngineError as e:
            if isinstance(e, TooMany):
                self._pause()
            return self.move(id, "refused", str(e))
        except Exception as e:
            return self.move(id, "unsure", f"The upload was interrupted ({type(e).__name__}). lowbit checks whether it started")
        # The tool can end normally although Kaggle refused, so only the notebook's own name counts.
        if "push error" in text.lower() or not re.search(re.escape(j["notebook"]) + r"(?![\w-])", text, re.I):
            reason = tidy(re.sub(r"(?i)kernel push error:", "", text)) or "no reason given"
            hint = ". You may need to verify your phone number in your Kaggle settings" if re.search("phone|verif", reason, re.I) else ""
            return self.move(id, "refused", f"Kaggle refused the job: {reason}{hint}")
        self.move(id, "queued")

    # --- following ---
    def _follow(self):
        while not self.closed.wait(1):
            try:
                self.follow_once()
            except Exception:  # a full disk or a locked database must not end the following
                self.closed.wait(EVERY)

    def follow_once(self):
        """Looks at the one unfinished job that has waited longest, if it is time."""
        if self.paused() or not installed():
            return
        now = time.time()
        with self.db() as db:
            r = db.execute(f"SELECT id, looked FROM jobs WHERE looked<? AND (state IN ({','.join('?' * (len(OPEN) - 1))}) OR state='starting' AND changed<?) ORDER BY looked LIMIT 1",
                           (now - EVERY, *OPEN[1:], now - PUSH_TIMEOUT - 60)).fetchone()  # starting for this long: lowbit was closed during the upload
            if not r or not db.execute("UPDATE jobs SET looked=? WHERE id=? AND looked=?", (now, r["id"], r["looked"])).rowcount:
                return  # another lowbit process looks at it
        self._look(self.job(r["id"]))

    def _look(self, j):
        id = j["id"]
        try:
            if j["state"] != "fetching":
                state, message = look(j["notebook"])
                if state == "error":
                    return self.move(id, "failed", "Kaggle stopped the job" + (f": {message}" if message else ". Its log is in the notebook"))
                if state == "cancelled":
                    return self.move(id, "cancelled", message)
                if state != "complete":
                    return self.move(id, state, message or ("Kaggle reported a state that lowbit does not know" if state == "unknown" else ""))
                self.move(id, "fetching")
            result = self._fetch(j)
            if "error" in result:
                return self.move(id, "failed", result["error"])
            self.move(id, "done", result=result)
        except TooMany:
            self._pause()
        except (NotSignedIn, TookTooLong) as e:
            with self.db() as db:
                db.execute("UPDATE jobs SET detail=? WHERE id=?", (str(e), id))  # try again later
        except EngineError as e:
            gone = bool(re.search(r"cannot access kernel|\b40[34]\b|not found", str(e), re.I))  # and not just no internet
            if gone:
                try:  # Kaggle says the same when the sign-in has ended
                    signed_in()
                except TooMany:
                    return self._pause()
                except EngineError as problem:
                    gone, e = False, problem
            with self.db() as db:
                db.execute("UPDATE jobs SET tries=?, detail=? WHERE id=?", (j["tries"] + 1 if gone else 0, str(e), id))
            if gone and j["tries"] + 1 >= 5 or e.status == 422:
                missing = j["state"] in ("starting", "unsure") and e.status != 422
                self.move(id, "refused" if missing else "failed", "Kaggle has no such notebook, so the upload did not start. You can make the job again" if missing else str(e))

    def _fetch(self, j):
        def final(e):
            return EngineError(str(e), 422)  # looking again would not help
        with tempfile.TemporaryDirectory() as folder:
            kaggle("kernels", "output", j["notebook"], "-p", folder, "--file-pattern", r"^(results|failure)\.json$", "-o", timeout=120, watch=folder)
            for name in ("results.json", "failure.json"):
                f = Path(folder) / name
                if f.is_symlink() or not f.is_file():
                    continue
                if f.stat().st_size > MAX_RESULT:
                    raise final("the job's result is larger than expected, so it was not used")
                try:
                    return check_result(name, f.read_bytes(), j)
                except EngineError as e:
                    raise final(e)
        raise final("the job ended without a result. Its log is in the notebook")

    def forget(self, id):
        """Removes a job from this computer's list. The notebook stays on Kaggle."""
        if self.job(id)["state"] in OPEN:
            raise EngineError("this job is not finished yet", 409)
        with self.db() as db:
            db.execute("DELETE FROM jobs WHERE id=?", (id,))
        return self.state()

    def close(self):
        self.closed.set()
