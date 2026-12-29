#!/usr/bin/env python3
"""Tests of the engine, server and command line with a fake GPU runner. Needs no GPU and no packages.

  python3 tests/test_engine.py            run the tests
  python3 tests/test_engine.py --serve    serve the page with the fake runner on port 8765
"""
import contextlib
import http.client
import io
import json
import os
import re
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
HOME = tempfile.TemporaryDirectory()
os.environ.update(LOWBIT_RUNNER=str(HERE / "fake_runner.py"), LOWBIT_HOME=HOME.name)
from lowbit import engine as E  # noqa: E402
from lowbit.server import Server  # noqa: E402


class FakeTokenizer:
    names = {"<|im_start|>": 256, "<|im_end|>": 257, "<|endoftext|>": 258}

    def token_to_id(self, name):
        return self.names[name]

    def encode(self, text, add_special_tokens=False):
        return type("Encoding", (), {"ids": list(text.encode())})

    def decode(self, ids):
        return bytes(i for i in ids if i < 256).decode(errors="replace")


E.load_tokenizer = lambda path: FakeTokenizer()
for model, bits, data in (("qwen3-4b", 4, b"OK"), ("qwen3-4b", 3, b"BAD"), ("qwen3-0.6b", 4, b"OK")):
    f = E.model_file(model, bits)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(data)
    (f.parent / "tokenizer.json").write_text("{}")


def user(text):
    return {"role": "user", "content": text}


class Test(unittest.TestCase):
    def setUp(self):
        self.engine = E.Engine()
        self.server = Server(self.engine, 0)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.engine._close()
        os.environ.pop("FAKE_DELAY", None)

    def call(self, method, path, body=None, headers=None, raw=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        h = {"Content-Type": "application/json", **(headers or {})} if method == "POST" else headers or {}
        c.request(method, path, raw if raw is not None else json.dumps(body) if body is not None else None, h)
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, json.loads(data) if "json" in r.getheader("Content-Type", "") else data

    def start(self, **more):
        return self.call("POST", "/api/start", {"gpu": "0", "model": "qwen3-4b", "bits": 4, "context": 1024, "keep_free": 0, **more})

    def say(self, *messages, **more):
        return self.call("POST", "/v1/chat/completions", {"messages": list(messages), **more})

    def text(self, reply):
        self.assertEqual(reply[0], 200, reply[1])
        return reply[1]["choices"][0]["message"]["content"]

    def quiet(self):
        """Wait until the engine has read ahead."""
        s = self.engine.session
        time.sleep(.05)
        for _ in range(200):
            if not s.turn.locked():
                return
            time.sleep(.02)
        self.fail("still busy")

    def test_page_and_state(self):
        status, page = self.call("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(b"lowbit", page)
        for path in ("/app.html", *("/" + f.name for f in (Path(__file__).resolve().parent.parent / "ui").iterdir() if f.name[0] != ".")):
            self.assertEqual(self.call("GET", path)[0], 200)
        for path in ("/../README.md", "/%2e%2e/README.md", "/nothing", "/lowbit/engine.py"):
            self.assertEqual(self.call("GET", path)[0], 404)
        state = self.call("GET", "/api/state")[1]
        self.assertEqual(state["gpus"], [{"id": "0", "name": "Fake GPU 8 GB", "memory": 8585740288, "bandwidth": 194}])
        self.assertIsNone(state["running"])
        self.assertIn({"id": "qwen3-4b", "bits": 4}, state["models"])

    def test_only_local_pages(self):
        for headers in ({"Host": "evil.example"}, {"Host": f"evil.example:{self.port}"}, {"Origin": "http://evil.example"},
                        {"Origin": "null"}, {"Origin": "http://127.0.0.1:1"}, {"Host": "127.0.0.1.evil.example"}):
            self.assertEqual(self.call("GET", "/api/state", headers=headers)[0], 403, headers)
            self.assertEqual(self.call("POST", "/api/stop", {}, headers)[0], 403, headers)
        good = {"Host": "localhost:9999", "Origin": "http://localhost:9999"}  # a tunnel may use another port
        self.assertEqual(self.call("GET", "/api/state", headers=good)[0], 200)
        self.assertEqual(self.call("POST", "/api/stop", {}, {"Content-Type": "text/plain"})[0], 415)

    def test_start_errors(self):
        for more, status, words in (({"model": "x"}, 400, "unknown model"), ({"bits": 16}, 400, "4, 3 and 2"), ({"bits": 2}, 404, "lowbit compress"),
                                    ({"context": 16384}, 400, "8192"), ({"context": "a"}, 400, "number"), ({"gpu": "7"}, 400, "no GPU"),
                                    ({"bits": 3}, 500, "not enough GPU memory")):
            got = self.start(**more)
            self.assertEqual(got[0], status, got)
            self.assertIn(words, got[1]["error"]["message"])
        self.assertEqual(self.say(user("hi"))[0], 503)

    def test_a_wrong_choice_keeps_the_running_model(self):
        self.start()
        self.start(bits=2)
        self.assertEqual(self.text(self.say(user("hi"))), "You said: hi")

    def test_chat_and_switch(self):
        status, state = self.start()
        self.assertEqual((status, state["running"]), (200, {"model": "qwen3-4b", "bits": 4, "context": 1024, "gpu": "0"}))
        reply = self.say(user("Привет 👋"))
        self.assertEqual(self.text(reply), "You said: Привет 👋")
        self.assertEqual(reply[1]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(self.start(model="qwen3-0.6b")[1]["running"]["model"], "qwen3-0.6b")
        self.assertIsNone(self.call("POST", "/api/stop", {})[1]["running"])

    def test_stream(self):
        self.start()
        status, data = self.say(user("é!"), stream=True, stream_options={"include_usage": True})
        lines = [l[6:] for l in data.decode().split("\n") if l.startswith("data: ")]
        self.assertEqual(lines[-1], "[DONE]")
        chunks = [json.loads(l) for l in lines[:-1]]
        text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
        self.assertEqual(text, "You said: é!")
        self.assertNotIn("\ufffd", text)
        self.assertEqual(chunks[-1]["usage"]["completion_tokens"], len("You said: é!".encode()))

    def test_token_limit(self):
        self.start()
        reply = self.say(user("hello"), max_tokens=4)
        self.assertEqual((self.text(reply), reply[1]["choices"][0]["finish_reason"]), ("You ", "length"))

    def test_bad_requests(self):
        self.start()
        for body in ({}, {"messages": []}, {"messages": ["x"]}, {"messages": [{"role": "tool", "content": "x"}]}, {"messages": [{"role": "assistant", "content": "x"}]},
                     {"messages": [user(None)]}, {"messages": [user("a")], "temperature": 9}, {"messages": [user("a")], "max_tokens": 1.5},
                     {"messages": [user("a")], "tools": [{}]}, {"messages": [user("a")], "n": 2}, {"messages": [user([{"type": "image_url"}])]}):
            self.assertEqual(self.call("POST", "/v1/chat/completions", body)[0], 400, body)
        self.assertEqual(self.call("POST", "/api/start", raw="{")[0], 400)
        self.assertEqual(self.call("POST", "/api/start", raw="[]")[0], 400)

    def test_next_message_reuses_what_was_read(self):
        self.start()
        self.assertEqual(self.text(self.say(user("one"))), "You said: one")
        self.quiet()
        session, sent = self.engine.session, []
        ask = session.ask
        session.ask = lambda line: (sent.append(line), ask(line))[1]
        self.text(self.say(user("one"), {"role": "assistant", "content": "You said: one"}, user("two")))
        fed = sum(len(l.split()) - 2 for l in sent if l[0] == "F")
        self.assertLess(fed, 60)  # only the new message, not the answer before it
        self.quiet()

    def test_long_conversation(self):
        self.start(context=512)
        log = []
        for i in range(30):
            self.assertEqual(self.text(self.say(*log, user(f"message {i}"))), f"You said: message {i}")
            log += [user(f"message {i}"), {"role": "assistant", "content": f"You said: message {i}"}]
        status, body = self.say(user("x" * 600))
        self.assertEqual(status, 400)
        self.assertIn("too long", body["error"]["message"])
        self.assertEqual(self.text(self.say(user("ok"))), "You said: ok")

    def test_closed_page_stops_the_answer(self):
        os.environ["FAKE_DELAY"] = "0.005"
        self.start()
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        c.request("POST", "/v1/chat/completions", json.dumps({"messages": [user("y" * 600)], "stream": True}), {"Content-Type": "application/json"})
        r = c.getresponse()
        r.read(20)
        r.close()
        c.close()
        t = time.time()
        self.assertEqual(self.text(self.say(user("next"))), "You said: next")
        self.assertLess(time.time() - t, 3)  # the long one would need 6 seconds

    def test_two_at_once(self):
        os.environ["FAKE_DELAY"] = "0.001"
        self.start()
        got = {}
        threads = [threading.Thread(target=lambda i=i: got.update({i: self.text(self.say(user(f"n{i}")))})) for i in range(5)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        self.assertEqual(got, {i: f"You said: n{i}" for i in range(5)})

    def test_stop_during_an_answer(self):
        os.environ["FAKE_DELAY"] = "0.01"
        self.start()
        got = []
        t = threading.Thread(target=lambda: got.append(self.say(user("z" * 300), stream=True)))
        t.start()
        for _ in range(500):  # the prompt is read, the answer has begun
            if self.engine.session.cache:
                break
            time.sleep(.01)
        time.sleep(.1)
        self.assertIsNone(self.call("POST", "/api/stop", {})[1]["running"])
        t.join(5)
        self.assertIn(b"the model was stopped", got[0][1])
        os.environ.pop("FAKE_DELAY")
        self.start()
        self.assertEqual(self.text(self.say(user("back"))), "You said: back")

    def test_skills(self):
        from lowbit.cli import main
        root = Path(__file__).resolve().parents[1]
        claude, codex = ((root / d / "skills/lowbit/SKILL.md").read_text(encoding="utf-8") for d in (".claude", ".agents"))
        self.assertEqual(claude, codex)
        self.assertRegex(claude, r"\A---\nname: lowbit\ndescription: .{1,1000}\n---\n")
        for model in E.MODELS:
            self.assertIn(f"`{model}`", claude)
        for command in set(re.findall(r"\blowbit ([a-z]+)\b(?= |`)", " ".join(re.findall(r"`[^`\n]+`|^lowbit.*$", claude, re.M)))):
            with self.subTest(command), self.assertRaises(SystemExit) as e, contextlib.redirect_stdout(io.StringIO()):
                main([command, "--help"])
            self.assertEqual(e.exception.code, 0)

    def test_model_crash(self):
        self.start()
        self.engine.session.process.kill()
        self.engine.session.process.wait()
        self.assertIsNone(self.call("GET", "/api/state")[1]["running"])
        self.assertEqual(self.say(user("hi"))[0], 503)
        self.assertEqual(self.start()[0], 200)


if __name__ == "__main__":
    if "--serve" in sys.argv:
        from lowbit.cli import main
        os.environ.setdefault("FAKE_DELAY", "0.02")
        sys.exit(main(["serve", *sys.argv[sys.argv.index("--serve") + 1:]]))
    unittest.main()
