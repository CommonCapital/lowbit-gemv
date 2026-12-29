#!/usr/bin/env python3
"""Tests the Kaggle connection against a real Jupyter server on this computer, with the fake GPU runner.

  pip install jupyter_server ipykernel websocket-client
  python3 tests/test_kaggle.py            run the tests
  python3 tests/test_kaggle.py --serve    also serve the page, and print a link to paste into it
"""
import http.client
import json
import os
import secrets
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
from lowbit import kaggle as K  # noqa: E402
from lowbit.engine import EngineError  # noqa: E402
from lowbit.server import Server  # noqa: E402

# Runs in the session before our code: a tokenizer whose tokens are bytes, and a stand-in for compressing.
STARTUP = '''
import sys, types
class Tokenizer:
    names = {"<|im_start|>": 256, "<|im_end|>": 257, "<|endoftext|>": 258}
    from_file = classmethod(lambda cls, path: cls())
    def token_to_id(self, name): return self.names[name]
    def encode(self, text, add_special_tokens=False): return types.SimpleNamespace(ids=list(text.encode()))
    def decode(self, ids): return bytes(i for i in ids if i < 256).decode(errors="replace")
sys.modules["tokenizers"] = types.ModuleType("tokenizers")
sys.modules["tokenizers"].Tokenizer = Tokenizer
'''


class Jupyter:
    """A Jupyter server like the one behind a Kaggle link: the secret is in the address."""

    def __init__(self, folder):
        self.home = Path(folder)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        start = self.home / "ipython/profile_default/startup"
        start.mkdir(parents=True)
        (start / "fake.py").write_text(STARTUP)
        for model, bits, data in (("qwen3-4b", 4, b"OK"), ("qwen3-4b", 3, b"BAD")):
            f = self.home / f"input/my-notebook/lowbit_home/models/{model}/int{bits}.lbq"
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(data)
            (f.parent / "tokenizer.json").write_text("{}")
        self.netloc, path = f"127.0.0.1:{port}", f"/k/12345/{secrets.token_hex(8)}/proxy"
        self.link = f"http://{self.netloc}{path}"
        env = dict(os.environ, IPYTHONDIR=str(self.home / "ipython"), LOWBIT_HOME=str(self.home / "home"), LOWBIT_INPUT=str(self.home / "input"),
                   LOWBIT_SESSION=str(self.home), LOWBIT_RUNNER=str(HERE / "fake_runner.py"), FAKE_DELAY="0.003", JUPYTER_CONFIG_DIR=str(self.home / "config"))
        self.log = open(self.home / "server.log", "w")
        self.process = subprocess.Popen([sys.executable, "-m", "jupyter_server", "--no-browser", f"--port={port}", f"--ServerApp.base_url={path}/", f"--ServerApp.root_dir={self.home}",
                                         "--IdentityProvider.token=", "--ServerApp.password="], env=env, stdout=self.log, stderr=self.log)
        os.environ["LOWBIT_KAGGLE_TEST"] = self.netloc
        for _ in range(200):
            try:
                socket.create_connection(("127.0.0.1", port), 1).close()
                return
            except OSError:
                time.sleep(.1)
        raise SystemExit((self.home / "server.log").read_text())

    def close(self):
        self.process.terminate()
        self.process.wait()
        self.log.close()


class LinkTest(unittest.TestCase):
    def test_only_kaggle_links(self):
        good = "https://kkb-production.jupyter-proxy.kaggle.net/k/1/ab.cd/proxy"
        self.assertEqual(K.check_link(f" {good}/tree?token=t1 "), (good, "t1"))
        self.assertEqual(K.check_link(good), (good, ""))
        for bad in ("", "hello", None, good.replace("https", "http"), "https://evil.example/k/1", "https://jupyter-proxy.kaggle.net.evil.example/", "https://xjupyter-proxy.kaggle.net/",
                    "https://a.jupyter-proxy.kaggle.net@evil.example/", "https://a.jupyter-proxy.kaggle.net:99/", "https://a:b@k.jupyter-proxy.kaggle.net/", "file:///etc/passwd", "https://[bad"):
            with self.assertRaises(EngineError, msg=bad):
                K.check_link(bad)


class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.jupyter = Jupyter(cls.folder.name)

    @classmethod
    def tearDownClass(cls):
        cls.jupyter.close()
        cls.folder.cleanup()

    def setUp(self):
        self.engine = K.Places(live=True)  # this computer has no GPU
        self.server = Server(self.engine, 0)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.engine._close()

    def call(self, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", self.server.server_address[1], timeout=60)
        c.request("GET" if body is None else "POST", path, None if body is None else json.dumps(body), {} if body is None else {"Content-Type": "application/json"})
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, json.loads(data) if "json" in r.getheader("Content-Type", "") else data

    def wait(self, ready):
        for _ in range(300):
            s = self.call("/api/state")[1]
            if ready(s):
                return s
            time.sleep(.1)
        self.fail(s)

    def connect(self):
        status, s = self.call("/api/kaggle", {"link": self.jupyter.link})
        self.assertEqual((status, s["kaggle"]["status"]), (200, "connecting"))
        s = self.wait(lambda s: s["kaggle"]["status"] != "connecting")
        self.assertEqual(s["kaggle"]["status"], "ready", s)
        return s

    def start(self, **more):
        return self.call("/api/start", {"model": "qwen3-4b", "bits": 4, "context": 1024, "gpu": "kaggle:0", "keep_free": 0, **more})

    def say(self, text, **more):
        return self.call("/v1/chat/completions", {"messages": [{"role": "user", "content": text}], **more})

    def kernels(self):
        c = K.Link(self.jupyter.link)
        return c.call("GET", "/api/kernels")

    def test_connect_chat_and_leave(self):
        self.assertEqual(self.call("/api/state")[1]["gpus"], [])
        self.assertEqual(self.start()[0], 503)
        s = self.connect()
        self.assertEqual((s["gpus"][0]["id"], s["gpus"][0]["name"]), ("kaggle:0", "Fake GPU 8 GB on Kaggle"))
        self.assertIn({"id": "qwen3-4b", "bits": 4}, s["kaggle"]["models"])  # found in the attached notebook
        self.assertEqual(s["models"], [])
        self.assertNotIn(self.jupyter.link.split("/")[-2], json.dumps(s))  # the link stays secret
        self.assertIn("not enough GPU memory", self.start(bits=3)[1]["error"]["message"])
        status, s = self.start()
        self.assertEqual(s["running"], {"model": "qwen3-4b", "bits": 4, "context": 1024, "gpu": "kaggle:0"})
        for text in ("Привет 👋", 'quotes " \' \\ {x}\n```'):
            status, reply = self.say(text)
            self.assertEqual((status, reply["choices"][0]["message"]["content"]), (200, "You said: " + text))
        data = self.say("streamed", stream=True)[1].decode()
        pieces = [json.loads(l[6:]) for l in data.split("\n") if l.startswith("data: {")]
        self.assertEqual("".join(p["choices"][0]["delta"].get("content", "") for p in pieces), "You said: streamed")
        self.assertGreater(len(pieces), 5)
        self.assertIsNone(self.call("/api/stop", {})[1]["running"])
        self.assertIsNone(self.call("/api/kaggle/off", {})[1]["kaggle"])
        for _ in range(100):
            if not self.kernels():
                return
            time.sleep(.1)
        self.fail("the Kaggle process is still there")

    def test_closed_page_stops_the_answer(self):
        self.connect()
        self.start(context=4096)
        c = http.client.HTTPConnection("127.0.0.1", self.server.server_address[1], timeout=20)
        c.request("POST", "/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": "y" * 1500}], "stream": True}), {"Content-Type": "application/json"})
        r = c.getresponse()
        while b'"content": "Y"' not in r.readline():
            pass
        r.close()
        c.close()
        t = time.time()
        self.assertEqual(self.say("next")[1]["choices"][0]["message"]["content"], "You said: next")
        self.assertLess(time.time() - t, 3.5)  # the long one would need 5 more seconds

    def test_stop_during_an_answer(self):
        self.connect()
        self.start(context=4096)
        got = []
        t = threading.Thread(target=lambda: got.append(self.say("z" * 1500, stream=True)))
        t.start()
        time.sleep(5.5)
        self.assertIsNone(self.call("/api/stop", {})[1]["running"])
        t.join(5)
        self.assertIn(b"the model was stopped", got[0][1])
        self.assertEqual(self.start()[0], 200)
        self.assertEqual(self.say("back")[1]["choices"][0]["message"]["content"], "You said: back")

    def test_the_session_ends(self):
        self.connect()
        self.start()
        link = K.Link(self.jupyter.link)
        link.greet()
        for s in link.call("GET", "/api/sessions"):
            link.call("DELETE", "/api/sessions/" + s["id"])
        s = self.call("/api/state")[1]
        self.assertEqual((s["kaggle"]["status"], s["gpus"], s["running"]), ("failed", [], None), s)
        self.assertTrue(s["kaggle"]["error"])
        self.connect()  # and a new link works

    def test_terminal_chat(self):
        def chat(*more, **env):
            return subprocess.run([sys.executable, "-m", "lowbit", "chat", *more], input="hello there\n/quit\n", text=True, capture_output=True, timeout=60, cwd=HERE.parent, env={**os.environ, **env})
        r = chat("--kaggle-live", LOWBIT_KAGGLE_LINK=self.jupyter.link)
        self.assertEqual((r.returncode, "You said: hello there" in r.stdout), (0, True), r)
        # The same on this computer's own GPU. The fake runner stands in; the tokenizer comes from the session's startup file.
        code = (self.jupyter.home / "ipython/profile_default/startup/fake.py").read_text() + "\nfrom lowbit.cli import main\nsys.exit(main(['chat']))"
        r = subprocess.run([sys.executable, "-c", code], input="hi\n/quit\n", text=True, capture_output=True, timeout=30, cwd=HERE.parent,
                           env={**os.environ, "LOWBIT_RUNNER": str(HERE / "fake_runner.py"), "LOWBIT_HOME": str(self.jupyter.home / "input/my-notebook/lowbit_home")})
        self.assertEqual((r.returncode, "You said: hi" in r.stdout), (0, True), r)

    def test_wrong_link(self):
        self.assertEqual(self.call("/api/kaggle", {"link": "https://example.com"})[0], 400)
        self.call("/api/kaggle", {"link": self.jupyter.link + "x"})
        s = self.wait(lambda s: s["kaggle"]["status"] != "connecting")
        self.assertEqual(s["kaggle"]["status"], "failed")

    def test_make_reports_a_failure(self):
        self.connect()
        status, s = self.call("/api/make", {"model": "qwen3-0.6b", "bits": 4})  # no GPU or PyTorch here
        self.assertEqual((status, s["kaggle"]["making"]["model"]), (200, "qwen3-0.6b"), s)
        s = self.wait(lambda s: s["kaggle"]["making"]["done"])
        self.assertIn("lowbit:", s["kaggle"]["making"]["error"])


if __name__ == "__main__":
    os.environ.pop("LOWBIT_RUNNER", None)
    if "--serve" in sys.argv:
        from lowbit.cli import main
        with tempfile.TemporaryDirectory() as d:
            j = Jupyter(d)
            print("Link to paste:", j.link)
            try:
                sys.exit(main(["serve", "--kaggle-live", *sys.argv[sys.argv.index("--serve") + 1:]]))
            finally:
                j.close()
    unittest.main()
