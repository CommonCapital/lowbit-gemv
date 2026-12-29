"""Stands in for run_qwen in tests: same requests and answers, no GPU.

Tokens are bytes (see FakeTokenizer in test_engine.py). It answers "You said: " and the
last message. FAKE_DELAY slows every token down. It checks positions like the real one.
"""
import os
import sys
import time

if sys.argv[1] == "info":
    print("GPU 0 8585740288 194 Fake GPU 8 GB")
    raise SystemExit
path, _, ctx, keep_mb = sys.argv[1:5]
if open(path, "rb").read(3) == b"BAD":
    print("not enough GPU memory: this needs 9.0 GB and 7.0 GB is free", file=sys.stderr)
    raise SystemExit(1)
ctx, delay = int(ctx), float(os.environ.get("FAKE_DELAY", 0))
print("  loading\nREADY", ctx, flush=True)
seen, answer = [], []
START, END = 256, 257


def feed(pos, token):
    assert 0 <= pos <= len(seen) and pos < ctx and 0 <= token < 260, (pos, len(seen), token)
    del seen[pos:]
    seen.append(token)
    time.sleep(delay)


for line in sys.stdin:
    cmd, *n = line.split()
    if cmd == "F":
        for i, t in enumerate(n[1:]):
            feed(int(n[0]) + i, int(t))
        print("OK", flush=True)
    else:
        feed(int(n[0]), int(n[1]))
        last = len(seen) - 1 - seen[::-1].index(START)
        before = seen[:last]
        user = before[len(before) - before[::-1].index(START):before.index(END, len(before) - before[::-1].index(START))]
        reply = list(b"You said: ") + user[len(b"user\n"):] + [END]
        done = len(seen) - last - 1 - len(b"assistant\n<think>\n\n</think>\n\n")
        print("T", reply[done], flush=True)
