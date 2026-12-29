"""Stands in for Kaggle's command-line tool in tests. Its messages are copied from version 2.2.5.

The folder in FAKE_KAGGLE holds plan.json, which says how to behave, calls.log with every call,
and the pushed notebooks. A finished job really runs the uploaded notebook, on this computer.
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

home = Path(os.environ["FAKE_KAGGLE"])
plan = json.loads((home / "plan.json").read_text())
args = sys.argv[1:]
with open(home / "calls.log", "a") as f:
    f.write(json.dumps(args) + "\n")


def fail(text):
    print(text, file=sys.stderr)
    raise SystemExit(1)


if plan.get("signed_out"):
    fail("Authentication required to call the Kaggle API.\n\nTo log in, run:\n    kaggle auth login\n")
print("Warning: Looks like you're using an outdated `kaggle` version (installed: 2.2.5), please consider upgrading to the latest version (2.2.6)")
if args[:2] == ["config", "view"]:
    print(f"Configuration values from /home/x/.kaggle\n- username: {plan.get('user', 'tester')}\n- auth_method: OAUTH\n- path: None")
    raise SystemExit
what = args[1]
if plan.get("expired"):  # the name is still known, and private notebooks look missing
    fail("Authentication required to call the Kaggle API.\n    kaggle auth login" if what == "list" else f"Cannot access kernel '{args[2]}' (Permission 'kernels.get' was denied).")
if what == "list":
    print("No kernels found")
    raise SystemExit
for name in plan.get("busy", []):
    if name == what:
        fail("429 Client Error: Too Many Requests for url: https://api.kaggle.com/v1/kernels")
if what in plan.get("offline", []):
    fail("ConnectionError: HTTPSConnectionPool(host='api.kaggle.com', port=443): Max retries exceeded")
if what == "push":
    folder = Path(args[args.index("-p") + 1])
    meta = json.loads((folder / "kernel-metadata.json").read_text())
    assert meta["title"].lower().replace(" ", "-") == meta["id"].split("/")[1], "the title must turn into the id"
    if plan.get("refuse"):
        print("Kernel push error: " + plan["refuse"])
        raise SystemExit
    if plan.get("says"):  # no notebook, and nothing that looks like an error
        print(plan["says"])
        raise SystemExit
    if not plan.get("lose_push"):
        to = home / meta["id"].replace("/", "__")
        to.mkdir()
        for f in folder.iterdir():
            (to / f.name).write_text(f.read_text())
    time.sleep(plan.get("slow_push", 0))
    print(f"Kernel version 1 successfully pushed.  Please check progress at https://www.kaggle.com/code/{meta['id']}")
elif what == "status":
    if args[2] in plan.get("other", {}):
        print(f'{args[2]} has status "KernelWorkerStatus.{plan["other"][args[2]]}"')
    elif not (home / args[2].replace("/", "__")).is_dir():
        fail(f"Cannot access kernel '{args[2]}' (Permission 'kernels.get' was denied). The most likely cause is a wrong kernel slug.")
    else:
        print(f'{args[2]} has status "KernelWorkerStatus.{plan.get("status", "COMPLETE")}"')
        if plan.get("message"):
            print(f'Failure message: "{plan["message"]}"')
elif what == "output":
    job, out = home / args[2].replace("/", "__"), Path(args[args.index("-p") + 1])
    made = job / "working"
    if not made.is_dir():
        made.mkdir()
        cells = json.loads((job / "run.ipynb").read_text())["cells"]
        code = "\n".join("".join(c["source"]) for c in cells)
        subprocess.run([sys.executable, "-c", (home / "before.py").read_text() + "\n" + code], check=True, stdout=subprocess.DEVNULL,
                       env=dict(os.environ, LOWBIT_WORKING=str(made), LOWBIT_RUNNER=os.environ["FAKE_RUNNER"], LOWBIT_SESSION=str(job / "session"), LOWBIT_INPUT=str(home / "input")))
    pattern = re.compile(args[args.index("--file-pattern") + 1])
    for f in made.iterdir():
        if f.is_file() and pattern.search(f.name):
            text = plan.get("result", f.read_text())
            (out / f.name).write_text(text.replace("HASH", json.loads(f.read_text())["hash"]))
    (out / (args[2].split("/")[1] + ".log")).write_text("x" * plan.get("log", 10))  # the real tool adds this too
    time.sleep(plan.get("slow_output", 0))
