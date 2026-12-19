#!/usr/bin/env python3
"""How long each pipeline step took, per photo (owner 2026-11-29: "What seems to be taking the most
time in the renders? Can the pipeline nodes in the album measure the time for us?").

data/step_timings.json: {target: {step: seconds, ...}}. Steps are named by the Pipelines view's node
ids (stack, supersample, bgext, pcc, denoise, stretch, starnet, finish, final_denoise, ...), so each
node shows its own time. A 2x render's passes are kept apart ("pcc@2x"). Writes never fail a run.
"""
from __future__ import annotations

import builtins
import json
import re
import time
from pathlib import Path

LOG = Path(__file__).resolve().parent.parent / "data" / "step_timings.json"

# the render's step markers ("[1/6] ...") -> node ids
MARKERS = [("2x 1/3", "pass_1x"), ("2x 2/3", "pass_2x"), ("2x 3/3", "shrink"), ("0/6", "production_pass"),
           ("1/6", "pcc"), ("1a/6", "sky_colour"), ("1b/6", "denoise"), ("1c/6", "clip_repair"), ("2-3/6", "stretch"), ("4/6", "starnet"),
           ("4b", "handback"), ("4c", "drop_stars"), ("4d", "starnet"), ("4e", "starless_clean"), ("5-7/7", "finish"), ("5-6/6", "finish"),
           ("7b/10", "brightness_floor"), ("8/10", "final_denoise"), ("8b/10", "final_denoise"), ("8c/10", "star_restore"), ("9/10", "disk_lift"), ("10/10", "sharpen"), ("11", "n2n"), ("12", "mscale_nr")]


def record(tid: str, step: str, seconds: float) -> None:
    try:
        d = json.loads(LOG.read_text(encoding="utf-8")) if LOG.exists() else {}
        e = d.setdefault(tid, {})
        e[step] = round(float(seconds), 1)
        e["date"] = time.strftime("%Y-%m-%d %H:%M")
        tmp = LOG.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=1, sort_keys=True), encoding="utf-8")
        tmp.replace(LOG)
    except (OSError, ValueError):
        pass


def install(tid: str, suffix: str = "") -> None:
    """Time the render's own step markers: each step = from its marker to the next (or the end)."""
    import atexit
    marks: list[tuple[str, float]] = []
    orig = builtins.print

    def tprint(*a, **k):
        s = " ".join(str(x) for x in a).lstrip("\n")
        m = re.match(r"\[([0-9a-z/ x-]+)\]", s)
        if m:
            key = next((node for tag, node in MARKERS if m.group(1).strip() == tag), None)
            if key:
                marks.append((key, time.time()))
                try:
                    import progress                    # THE APP's System panel: the step now running
                    progress.step(tid, key + suffix)
                except Exception:                      # noqa: BLE001
                    pass
        orig(*a, **k)

    def flush():
        end = time.time()
        for (key, t0), nxt in zip(marks, marks[1:] + [(None, end)]):
            record(tid, key + suffix, nxt[1] - t0)
    builtins.print = tprint
    atexit.register(flush)
