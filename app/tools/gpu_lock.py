#!/usr/bin/env python3
"""One heavy job at a time: a lock that background experiments wait on.

Restacks and renders (Siril, GraXpert, StarNet) fight over the GPU, the disk and the
memory when two run at once, and must never run beside the owner's own pipeline runs
(Recondition / Condition: rebuild_all, press_button, the app's System Actions). Every
experiment's heavy step goes through this:

    python tools/gpu_lock.py run --what "M 33 restack" -- <command> [args...]

It waits (in turn: a ticket queue, polling every 2 s) until no pipeline run is going and no other job holds
the lock, takes the lock (experiments/gpu.lock: pid, what, since), runs the command,
releases the lock and exits with the command's code. A lock whose pid is dead is stale
and taken over. From Python: `with gpu_lock.held("what"): ...`.

    python tools/gpu_lock.py status
"""
from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parent.parent
LOCK = ROOT / "experiments" / "gpu.lock"
QUEUE = ROOT / "experiments" / "gpu_queue"
PIPELINE_RUNS = ("rebuild_all", "press_button", "deposit_stage")   # the owner's runs come first


def pipeline_running() -> str | None:
    me = os.getpid()
    for p in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            args = list(p.info["cmdline"] or [])
            name = (p.info["name"] or "").lower()
        except (psutil.Error, TypeError):
            continue
        # a PYTHON process running one of the scripts as an argument -- not any process whose command
        # line merely mentions it (2026-11-29: a shell waiting to start rebuild_all AFTER a render
        # matched, and the render waited on it forever: a deadlock)
        if p.info["pid"] != me and name.startswith("python") \
                and any(Path(x).name.startswith(k) for x in args for k in PIPELINE_RUNS) \
                and not any(Path(x).name == "gpu_lock.py" for x in args):
            return " ".join(args)[:120]
    return None


def holder() -> dict | None:
    try:
        d = json.loads(LOCK.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return d if psutil.pid_exists(int(d.get("pid", -1))) else None


def acquire(what: str, poll: float = 2.0) -> None:
    """Wait for the lock FAIRLY: each waiter takes a ticket (experiments/gpu_queue/<ns>_<pid>)
    and only the oldest live ticket may take the lock, so a job that releases and asks
    again at once cannot starve the others (2026-11-27, two background forks)."""
    QUEUE.mkdir(parents=True, exist_ok=True)
    # GPU_LOCK_PRIORITY=1: an owner's top priority goes to the front ("0_" sorts first)
    pre = "0_" if os.environ.get("GPU_LOCK_PRIORITY") == "1" else ""
    ticket = QUEUE / f"{pre}{time.time_ns()}_{os.getpid()}"
    ticket.write_text(what, encoding="utf-8")
    said = ""
    try:
        while True:
            run = pipeline_running()
            h = holder()
            first = None
            for t in sorted(QUEUE.iterdir()):
                try:
                    if psutil.pid_exists(int(t.name.split("_")[-1])):
                        first = t
                        break
                    t.unlink(missing_ok=True)                 # a dead waiter's ticket
                except (ValueError, IndexError, OSError, OverflowError):
                    continue
            if not run and not h and first == ticket:
                LOCK.parent.mkdir(parents=True, exist_ok=True)
                try:
                    if LOCK.exists():
                        LOCK.unlink()                         # stale: its pid is dead
                    fd = os.open(str(LOCK), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                    with os.fdopen(fd, "w", encoding="utf-8") as f:
                        json.dump({"pid": os.getpid(), "what": what,
                                   "since": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
                    return
                except FileExistsError:
                    pass
            why = (f"waiting: pipeline run going ({run})" if run else
                   f"waiting: {h['what']} holds the lock" if h else "waiting: earlier jobs queued")
            if why != said:
                print(f"[gpu_lock] {why}", flush=True)
                said = why
            time.sleep(poll)
    finally:
        ticket.unlink(missing_ok=True)


def release() -> None:
    h = None
    try:
        h = json.loads(LOCK.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    if h and int(h.get("pid", -1)) == os.getpid():
        LOCK.unlink(missing_ok=True)


@contextlib.contextmanager
def held(what: str):
    acquire(what)
    try:
        yield
    finally:
        release()


def main() -> int:
    a = sys.argv[1:]
    if not a or a[0] == "status":
        h = holder()
        print(f"lock: {h['what']} (pid {h['pid']}, since {h['since']})" if h else "lock: free")
        print(f"pipeline run: {pipeline_running() or 'none'}")
        return 0
    if a[0] == "run" and "--" in a:
        i = a.index("--")
        opts, cmd = a[1:i], a[i + 1:]
        what = opts[opts.index("--what") + 1] if "--what" in opts else " ".join(cmd)[:80]
        with held(what):
            return subprocess.call(cmd)
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
