#!/usr/bin/env python3
"""Live progress of a render run, for THE APP's System Actions panel.

Owner 2026-11-29: "when rendering make sure the items show their progress in the system actions
panel ... I should see the progress and what image and what part of the pipeline the image is on."
The run's log could not answer that: a worker's output does not always reach the runner's pipe
(the album run's log held nothing but "... 6 target(s) still in flight" for its last 40 hours).

    data/render_progress/run.json     the run: order, estimates, finished photos (rebuild_all's main)
    data/render_progress/<tid>.json   the photo in flight: stage, step, detail (its worker + render)

One file per writer, so two processes never write the same file at once. serve.py reads them all
(snapshot()) for /system-status. Every write is best effort: progress never fails a run.
"""
from __future__ import annotations

import builtins
import json
import os
import re
import time
from pathlib import Path

DIR = Path(__file__).resolve().parent.parent / "data" / "render_progress"


def _write(path: Path, d: dict) -> None:
    try:
        DIR.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(d, indent=1), encoding="utf-8")
        tmp.replace(path)
    except OSError:
        pass


def _read(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


# ── the run (rebuild_all's main process) ────────────────────────────────────
def run_start(order: list[dict], jobs: int = 1, note: str = "") -> None:
    """order: [{"id", "name", "preset", "est"}] in run order; est = expected seconds or None."""
    try:
        DIR.mkdir(parents=True, exist_ok=True)
        for p in DIR.glob("*.json"):
            p.unlink(missing_ok=True)
    except OSError:
        pass
    _write(DIR / "run.json", {"state": "running", "started": time.time(), "pid": os.getpid(), "jobs": jobs,
                              "note": note, "total": len(order), "order": order, "done": [], "failed": []})


def run_result(tid: str, ok: bool, secs: float, stages: dict | None = None, error: str = "") -> None:
    p = DIR / "run.json"
    d = _read(p)
    if not d:
        return
    rec = {"id": tid, "secs": round(secs, 1), "stages": {k: round(v, 1) for k, v in (stages or {}).items()},
           "at": time.time()}
    if ok:
        d.setdefault("done", []).append(rec)
    else:
        rec["error"] = error[:300]
        d.setdefault("failed", []).append(rec)
    _write(p, d)
    # best effort, as the docstring promises: on 2026-11-30 00:56 the app was reading this file at the
    # moment it was removed, Windows refused (WinError 32, in use), and the error ended an 83-photo run
    try:
        (DIR / f"{tid}.json").unlink(missing_ok=True)
    except OSError:
        pass


def run_end(state: str = "finished") -> None:
    p = DIR / "run.json"
    d = _read(p)
    if d:
        d["state"], d["ended"] = state, time.time()
        _write(p, d)


# ── the photo in flight (worker and render processes) ───────────────────────
def stage(tid: str, name: str) -> None:
    """A top-level stage of one photo: stack, bgext, condition."""
    p = DIR / f"{tid}.json"
    d = _read(p)
    now = time.time()
    d.setdefault("id", tid)
    d.setdefault("since", now)
    d.update(stage=name, stage_since=now, step=None, step_since=now, detail="")
    _write(p, d)


def step(tid: str, name: str, detail: str = "") -> None:
    """A step inside a stage (register, cloud_stack, pcc, starnet ...); names are the Pipelines
    view's node ids, as step_timer records them."""
    p = DIR / f"{tid}.json"
    d = _read(p)
    if not d:
        d = {"id": tid, "since": time.time(), "stage": "condition", "stage_since": time.time()}
    d.update(step=name, step_since=time.time(), detail=detail)
    _write(p, d)


def trace(tid: str, summary: dict) -> None:
    """The node trace's live answer for this photo (pipeline/node_trace.py): the app's render
    panel shows "Node trace ✓ <number>" or "✗ diverged at <node>".  Best effort, like every write."""
    p = DIR / f"{tid}.json"
    d = _read(p)
    if not d:
        d = {"id": tid, "since": time.time(), "stage": "condition", "stage_since": time.time()}
    d["trace"] = {k: summary.get(k) for k in ("ok", "number", "expected", "diverged", "match", "start")}
    _write(p, d)


_last_detail = [0.0]


def detail(tid: str, text: str) -> None:
    """Progress inside a step ("frame 40/120"), at most every 2 s."""
    if time.time() - _last_detail[0] < 2.0:
        return
    _last_detail[0] = time.time()
    p = DIR / f"{tid}.json"
    d = _read(p)
    if d:
        d["detail"] = text
        _write(p, d)


_FRAME = re.compile(r"frame (\d+)/(\d+)")


def watch_prints(tid: str) -> None:
    """In a worker: lines like "frame 40/120" (the cloud-weighted stack) become the detail."""
    orig = builtins.print

    def tprint(*a, **k):
        try:
            s = " ".join(str(x) for x in a)
            m = _FRAME.search(s)
            if m:
                detail(tid, f"frame {m.group(1)} of {m.group(2)}")
        except Exception:                                      # noqa: BLE001
            pass
        orig(*a, **k)
    builtins.print = tprint


# ── the reader (serve.py) ────────────────────────────────────────────────────
def snapshot() -> dict:
    run = _read(DIR / "run.json")
    if not run:
        return {}
    cur = []
    for p in sorted(DIR.glob("*.json")):
        if p.name != "run.json":
            d = _read(p)
            if d:
                cur.append(d)
    run["current"] = cur
    run["now"] = time.time()
    return run
