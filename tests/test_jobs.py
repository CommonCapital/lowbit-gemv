#!/usr/bin/env python3
"""Tests of the Kaggle jobs with a fake kaggle command, and that lowbit needs no other server.

Needs no GPU, no packages, no Kaggle account and no internet.
  python3 tests/test_jobs.py
  python3 tests/test_jobs.py --serve    serve the page with the fake command on port 8765
"""
import http.client
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from lowbit import jobs as J  # noqa: E402
from lowbit.engine import EngineError  # noqa: E402
from lowbit.kaggle import Places  # noqa: E402
from lowbit.server import Server  # noqa: E402
from test_kaggle import STARTUP  # noqa: E402


class Fake:
    """A folder with the fake command, first in PATH."""

    def __init__(self, folder):
        self.home = Path(folder)
        (self.home / "bin").mkdir()
        self.tool = self.home / "bin/kaggle"
        self.tool.write_text(f"#!{sys.executable}\n" + (HERE / "fake_kaggle.py").read_text())
        self.tool.chmod(0o755)
        (self.home / "before.py").write_text(STARTUP)
        f = self.home / "input/lowbit-make/lowbit_home/models/qwen3-4b/int4.lbq"
        f.parent.mkdir(parents=True)
        f.write_bytes(b"OK")
        (f.parent / "tokenizer.json").write_text("{}")
        self.plan()
        self.env = {"PATH": f"{self.home / 'bin'}{os.pathsep}/usr/bin{os.pathsep}/bin", "FAKE_KAGGLE": str(self.home), "LOWBIT_HOME": str(self.home / "local"), "LOWBIT_RUNNER": str(HERE / "fake_runner.py"), "FAKE_RUNNER": str(HERE / "fake_runner.py")}
        self.before = {k: os.environ.get(k) for k in self.env}
        os.environ.update(self.env)

    def plan(self, **how):
        (self.home / "plan.json").write_text(json.dumps(how))

    def calls(self, what=None):
        log = self.home / "calls.log"
        all = [json.loads(l) for l in log.read_text().splitlines()] if log.exists() else []
        return [c for c in all if what in (None, c[1])]

    def restore(self):
        for k, v in self.before.items():
            os.environ.pop(k, None) if v is None else os.environ.update({k: v})


class Test(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.fake = Fake(self.folder.name)
        self.numbers = J.EVERY, J.PUSH_TIMEOUT
        J.EVERY = -1  # do not wait between looks
        self.jobs = J.Jobs(follow=False)

    def tearDown(self):
        J.EVERY, J.PUSH_TIMEOUT = self.numbers
        self.fake.restore()
        self.folder.cleanup()

    def begin(self, **more):
        p = self.jobs.preview({"kind": "check", "username": "tester", **more})
        self.jobs.start(p["id"], p["digest"], True, wait=True)
        return p["id"]

    def follow(self, id, times=1):
        for _ in range(times):
            self.jobs.follow_once()
        return self.jobs.job(id)

    def refused(self, words, f, *a, **k):
        with self.assertRaises(EngineError) as e:
            f(*a, **k)
        self.assertIn(words, str(e.exception))

    # --- from start to finish ---
    def test_check_job(self):
        j = self.follow(self.begin())
        self.assertEqual((j["state"], j["result"]["cpus"]), ("done", os.cpu_count()), j)
        push = self.fake.calls("push")[0]
        self.assertNotIn("--accelerator", push)
        meta = json.loads((self.fake.home / j["notebook"].replace("/", "__") / "kernel-metadata.json").read_text())
        self.assertEqual((meta["is_private"], meta["enable_gpu"], meta["enable_internet"]), (True, False, False))
        self.assertEqual(self.fake.calls("output")[0][-3:], ["--file-pattern", r"^(results|failure)\.json$", "-o"])

    def test_ask_job_runs_the_engine(self):
        self.fake.plan(other={"tester/my-model": "COMPLETE"})
        q = ["Hello 👋", 'quotes " \' \\n {x}']
        j = self.follow(self.begin(kind="ask", model="qwen3-4b", bits=4, source="tester/my-model", questions=q))
        self.assertEqual((j["state"], [a["text"] for a in (j["result"] or {}).get("answers", [])]), ("done", ["You said: " + x for x in q]), j["detail"])
        self.assertIn("NvidiaTeslaT4", self.fake.calls("push")[0])
        self.assertIn('"CUDA_VISIBLE_DEVICES"] = "PCI_BUS_ID", "0"', "".join(json.loads(j["files"]["run.ipynb"])["cells"][-1]["source"]))

    def test_work_that_fails_ends_with_its_reason(self):
        j = self.follow(self.begin(kind="make", model="qwen3-4b", bits=4))  # there is no GPU or PyTorch here
        self.assertEqual(j["state"], "failed")
        self.assertIn("lowbit compress failed", j["detail"])

    # --- the person's yes ---
    def test_nothing_is_uploaded_without_a_yes(self):
        p = self.jobs.preview({"kind": "check", "username": "tester"})
        for agree in (None, False, "true", 1):
            self.refused("needs your yes", self.jobs.start, p["id"], p["digest"], agree)
        for digest in (None, "", "0" * 64):
            self.refused("not the files", self.jobs.start, p["id"], digest, True)
        files = {f["name"]: f["text"] for f in p["files"]}
        with self.jobs.db() as db:  # changed after the preview
            db.execute("UPDATE jobs SET files=?", (json.dumps({**files, "run.ipynb": files["run.ipynb"] + " "}),))
        self.refused("not the files", self.jobs.start, p["id"], p["digest"], True)
        self.refused("no such job", self.jobs.start, "x", p["digest"], True)
        self.assertEqual(self.jobs.state()["jobs"], [])
        self.assertEqual(self.fake.calls("push"), [])

    def test_an_old_preview_is_refused(self):
        p = self.jobs.preview({"kind": "check", "username": "tester"})
        with self.jobs.db() as db:
            db.execute("UPDATE jobs SET created=created-4000")
        self.refused("too old", self.jobs.start, p["id"], p["digest"], True)
        self.assertEqual(self.fake.calls("push"), [])

    def test_the_preview_is_what_gets_uploaded(self):
        p = self.jobs.preview({"kind": "check", "username": "Tester"})
        self.jobs.start(p["id"], p["digest"], True, wait=True)
        sent = self.fake.home / p["notebook"].replace("/", "__")
        self.assertEqual({f.name: f.read_text() for f in sent.iterdir()}, {f["name"]: f["text"] for f in p["files"]})

    def test_a_second_click_uploads_once(self):
        self.fake.plan(slow_push=.5)
        p = self.jobs.preview({"kind": "check", "username": "tester"})
        self.jobs.start(p["id"], p["digest"], True)
        self.refused("started already", self.jobs.start, p["id"], p["digest"], True)
        time.sleep(1.2)
        self.assertEqual((len(self.fake.calls("push")), self.jobs.job(p["id"])["state"]), (1, "queued"))

    # --- before starting ---
    def test_not_installed(self):
        self.fake.tool.unlink()
        s = self.jobs.state()
        self.assertEqual((s["installed"], s["install"]), (False, ["pipx install kaggle", "kaggle auth login"]))
        self.refused("pipx install kaggle", self.jobs.preview, {"kind": "check", "username": "tester"})

    def test_not_signed_in(self):
        self.fake.plan(signed_out=True)
        self.refused("kaggle auth login", self.jobs.preview, {"kind": "check", "username": "tester"})
        self.fake.plan(user="None")
        self.refused("kaggle auth login", self.jobs.preview, {"kind": "check", "username": "tester"})

    def test_signed_out_after_the_preview(self):
        p = self.jobs.preview({"kind": "check", "username": "tester"})
        self.fake.plan(user="somebody")
        self.jobs.start(p["id"], p["digest"], True, wait=True)
        self.assertEqual((self.jobs.job(p["id"])["state"], self.fake.calls("push")), ("refused", []))

    def test_another_account(self):
        self.refused("signed in as tester", self.jobs.preview, {"kind": "check", "username": "somebody"})

    def test_bad_jobs(self):
        good = {"kind": "ask", "username": "tester", "model": "qwen3-4b", "bits": 4, "source": "tester/my-model", "questions": ["hi"]}
        for more in ({"kind": "x"}, {"kind": None}, {"username": "a;rm -rf /"}, {"username": "--help"}, {"username": "a/b"}, {"username": ""}, {"username": None}, {"model": "x"}, {"bits": 16}, {"bits": True},
                     {"questions": []}, {"questions": [""]}, {"questions": "hi"}, {"questions": ["x" * 7000]}, {"questions": ["x"] * 21}, {"source": "../x"}, {"source": "--force"}, {"source": "a/b c"}):
            with self.assertRaises(EngineError, msg=more):
                self.jobs.preview({**good, **more})
        self.assertEqual(self.fake.calls(), [])  # refused before asking Kaggle anything
        self.refused("was not found", self.jobs.preview, good)
        self.fake.plan(other={"tester/my-model": "RUNNING"})
        self.refused("has not finished", self.jobs.preview, good)

    # --- Kaggle says no ---
    def test_refused_push_that_exits_normally(self):
        self.fake.plan(refuse="Maximum weekly GPU quota of 30.00 hours reached.")
        j = self.jobs.job(self.begin())
        self.assertEqual(j["state"], "refused")
        self.assertIn("Maximum weekly GPU quota", j["detail"])
        self.fake.plan(refuse="Phone verification is required to use Internet.")
        self.assertIn("verify your phone number", self.jobs.job(self.begin())["detail"])
        self.follow(j["id"], 3)
        self.assertEqual(self.fake.calls("status"), [])

    def test_success_needs_the_name_of_the_notebook(self):
        for says in ("Kaggle is down for maintenance.", "Kernel version 1 successfully pushed.  Please check progress at https://www.kaggle.com/code/tester/another"):
            self.fake.plan(says=says)
            self.assertEqual(self.jobs.job(self.begin())["state"], "refused", says)

    def test_push_timeout_that_had_started(self):
        J.PUSH_TIMEOUT = 1
        self.fake.plan(slow_push=9)
        id = self.begin()
        self.assertEqual(self.jobs.job(id)["state"], "unsure")
        self.fake.plan()
        self.assertEqual(self.follow(id)["state"], "done")
        self.assertEqual(len(self.fake.calls("push")), 1)

    def test_push_timeout_that_had_not_started(self):
        J.PUSH_TIMEOUT = 1
        self.fake.plan(slow_push=9, lose_push=True)
        id = self.begin()
        self.fake.plan()
        self.assertEqual(self.follow(id, 4)["state"], "unsure")
        j = self.follow(id)
        self.assertEqual((j["state"], len(self.fake.calls("push"))), ("refused", 1))
        self.assertIn("did not start", j["detail"])

    def test_too_many_requests(self):
        self.fake.plan(busy=["push"])
        id = self.begin()
        self.assertEqual(self.jobs.job(id)["state"], "refused")
        self.assertGreater(self.jobs.state()["paused"], 200)
        self.refused("asked to wait", self.jobs.preview, {"kind": "check", "username": "tester"})
        self.assertEqual(len(self.fake.calls("push")), 1)

    def test_too_many_requests_while_following(self):
        id = self.begin()
        self.fake.plan(busy=["status"])
        j = self.follow(id, 5)
        self.assertEqual((j["state"], len(self.fake.calls("status"))), ("queued", 1))  # one look, then it waits
        self.assertGreater(J.Jobs(follow=False).paused(), 200)  # also after a restart
        with self.jobs.db() as db:
            db.execute("UPDATE notes SET value=0")
        self.fake.plan()
        self.assertEqual(self.follow(id)["state"], "done")

    # --- following ---
    def test_states(self):
        id = self.begin()
        for word, state in (("QUEUED", "queued"), ("RUNNING", "running"), ("SOMETHING_NEW", "unknown"), ("RUNNING", "running")):
            self.fake.plan(status=word)
            self.assertEqual(self.follow(id)["state"], state)
        self.fake.plan(status="ERROR", message="Your notebook ran out of memory")
        j = self.follow(id)
        self.assertEqual(j["state"], "failed")
        self.assertIn("out of memory", j["detail"])
        id = self.begin()
        self.fake.plan(status="CANCEL_ACKNOWLEDGED")
        self.assertEqual(self.follow(id)["state"], "cancelled")

    def test_no_internet_for_a_while(self):
        id = self.begin()
        self.fake.plan(offline=["status"])
        self.assertEqual(self.follow(id, 8)["state"], "queued")
        self.fake.plan(offline=["output"])
        self.assertEqual(self.follow(id, 8)["state"], "fetching")
        self.fake.plan()
        self.assertEqual(self.follow(id)["state"], "done")

    def test_only_a_person_in_a_terminal_can_say_yes(self):
        command = [sys.executable, "-m", "lowbit", "kaggle", "check", "--user", "tester"]
        r = subprocess.run(command, input="yes\n", text=True, capture_output=True, timeout=30, cwd=HERE.parent)
        self.assertEqual(r.returncode, 1)
        self.assertIn("run this yourself in a terminal", r.stdout + r.stderr)
        self.assertEqual(self.fake.calls("push"), [])
        for answer, uploads in ("no", 0), ("yes", 1):
            screen, inside = os.openpty()
            p = subprocess.Popen(command, stdin=inside, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=HERE.parent)
            os.write(screen, answer.encode() + b"\n")
            end = time.time() + 25
            while time.time() < end and p.poll() is None and len(self.fake.calls("push")) < 1:
                time.sleep(.1)
            time.sleep(.2)
            p.terminate()
            p.communicate()
            os.close(screen), os.close(inside)
            self.assertEqual(len(self.fake.calls("push")), uploads)

    def test_a_sign_in_that_ends(self):
        id = self.begin()
        self.fake.plan(expired=True)
        j = self.follow(id, 8)
        self.assertEqual(j["state"], "queued")
        self.assertIn("kaggle auth login --force", j["detail"])
        self.refused("kaggle auth login", self.jobs.preview, {"kind": "check", "username": "tester"})
        self.fake.plan()
        self.assertEqual(self.follow(id)["state"], "done")

    def test_not_more_often_than_every_20_seconds(self):
        self.assertGreaterEqual(self.numbers[0], 20)
        J.EVERY = 20
        self.fake.plan(status="RUNNING")
        id = self.begin()
        self.follow(id, 10)
        J.Jobs(follow=False).follow_once()  # a second lowbit on the same computer
        self.assertEqual(len(self.fake.calls("status")), 1)

    def test_restart(self):
        self.fake.plan(status="RUNNING")
        id = self.begin()
        self.follow(id)
        self.fake.plan()
        again = J.Jobs()  # follows by itself
        for _ in range(100):
            if again.job(id)["state"] == "done":
                break
            time.sleep(.1)
        again.close()
        self.assertEqual((again.job(id)["state"], len(self.fake.calls("push"))), ("done", 1))

    def test_closed_during_the_upload(self):
        id = self.begin()
        self.jobs.move(id, "starting")
        self.assertEqual(self.follow(id)["state"], "starting")  # perhaps another lowbit is uploading
        with self.jobs.db() as db:
            db.execute("UPDATE jobs SET changed=changed-1000")
        self.assertEqual((self.follow(id)["state"], len(self.fake.calls("push"))), ("done", 1))

    # --- downloads are not trusted ---
    def test_bad_results(self):
        good = {"hash": "HASH", "kind": "check", "seconds": 1, "python": "3", "cpus": 4}
        for result, words in ((json.dumps({**good, "hash": "0" * 64}), "different job"), ("{", "expected form"), ("[]", "expected form"), (json.dumps({**good, "cpus": "4"}), "expected form"),
                              (json.dumps({**good, "kind": "make"}), "expected form"), (json.dumps({**good, "python": "x" * (2 << 20)}), "larger than expected")):
            id = self.begin()
            self.fake.plan(result=result)
            j = self.follow(id)
            self.fake.plan()
            self.assertEqual((j["state"], j["result"]), ("failed", None), result[:80])
            self.assertIn(words, j["detail"])

    def test_a_huge_download_is_stopped(self):
        id = self.begin()
        self.fake.plan(log=J.MAX_DOWNLOAD + 1, slow_output=20)
        t = time.time()
        self.follow(id)
        self.assertLess(time.time() - t, 10)
        self.assertIn("larger than expected", self.jobs.job(id)["detail"])

    def test_no_secrets_are_kept(self):
        self.follow(self.begin())
        data = (self.fake.home / "local/jobs.db").read_bytes().lower()
        for word in (b"kaggle_api_token", b"access_token", b"password"):
            self.assertNotIn(word, data)
        self.assertFalse([c for c in self.fake.calls() if "print-access-token" in c])


class LocalTest(unittest.TestCase):
    """lowbit is a program on this computer. It needs no server of anyone else."""

    def test_the_page_loads_nothing_from_outside(self):
        for f in (HERE.parent / "ui").iterdir():
            if f.suffix not in (".html", ".css", ".js"):
                continue
            text = f.read_text()
            for found in re.findall(r"""(?:src|srcset|action|data)\s*=\s*["']?\s*((?:https?:)?//[^"'\s>]+)|url\(\s*["']?((?:https?:)?//[^)]+)|@import|<link[^>]+href=["']((?:https?:)?//[^"']+)|(?:fetch|import|WebSocket|EventSource|sendBeacon)\(\s*["'`]((?:https?:|wss?:)?//[^"'`]+)""", text):
                self.fail(f"{f.name} uses {found}")
            self.assertIsNone(re.search(r"<script(?![^>]*\bsrc=)", text), f"{f.name} has a script inside the page")

    def test_the_server_uses_only_this_computer(self):
        asked, connect, resolve = [], socket.socket.connect, socket.getaddrinfo

        def watch(s, address):
            asked.append(address[0] if isinstance(address, tuple) else address)
            return connect(s, address)

        def name(host, *a, **k):
            asked.append(host)
            return resolve(host, *a, **k)
        with tempfile.TemporaryDirectory() as d:
            fake = Fake(d)
            socket.socket.connect, socket.getaddrinfo = watch, name
            try:
                engine, jobs = Places(), J.Jobs()
                server = Server(engine, 0, jobs)
                self.assertEqual(server.server_address[0], "127.0.0.1")
                threading.Thread(target=server.serve_forever, daemon=True).start()

                def call(path, body=None):
                    c = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=20)
                    c.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body), {} if body is None else {"Content-Type": "application/json"})
                    r = c.getresponse()
                    out = r.status, r.read(), r.headers
                    c.close()
                    return out
                for path in ("/", "/app.html", "/api/state", "/api/jobs"):
                    status, _, headers = call(path)
                    self.assertEqual(status, 200)
                    self.assertIn("default-src 'none'", headers["Content-Security-Policy"])
                    self.assertIn("connect-src 'self'", headers["Content-Security-Policy"])
                self.assertEqual(call("/api/kaggle", {"link": "https://a.jupyter-proxy.kaggle.net/k/1/x/proxy"})[0], 403)  # off unless asked for
                time.sleep(1.5)
                self.assertEqual(fake.calls(), [])  # Kaggle is not contacted before it is used
                status, data, _ = call("/api/jobs/preview", {"kind": "check", "username": "tester"})
                self.assertEqual(status, 200)
                self.assertEqual(call("/api/jobs/start", {"id": json.loads(data)["id"], "digest": json.loads(data)["digest"]})[0], 403)
                self.assertEqual(fake.calls("push"), [])
                jobs.close()
                server.shutdown()
                server.server_close()
                engine._close()
            finally:
                socket.socket.connect, socket.getaddrinfo = connect, resolve
                fake.restore()
        self.assertEqual(set(asked) - {"127.0.0.1", "localhost"}, set())


if __name__ == "__main__":
    if "--serve" in sys.argv:
        from lowbit.cli import main
        with tempfile.TemporaryDirectory() as d:
            fake = Fake(d)
            fake.plan(other={"tester/my-model": "COMPLETE"})
            os.environ.pop("LOWBIT_RUNNER") if "--no-gpu" in sys.argv else None
            J.EVERY = 2
            sys.exit(main(["serve", *[x for x in sys.argv[sys.argv.index("--serve") + 1:] if x != "--no-gpu"]]))
    unittest.main()
