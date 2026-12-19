"""Blowout (core HDR) detail-gain fenceposts -> data/blowout_anchors.json, read by uniform_noise.blowout_detail.

Owner 2026-12-13: "Core HDR gives the weird look to NGC 6823 near the center, so it needs to be toned down for objects
like it and set as a fencepost that other images can interpolate between." (curves-with-anchors: every knob is a curve
over a MEASURED variable, pinned at the owner's verdicts.)

The variable is `top`: the auto shoulder's brightest base on the tone curve (0..1), i.e. how near white the core gets.
It is read from the target's newest render log line "core shoulder (auto): ... (the brightest base was X)". The gain is
linear in `top` between anchors and flat past the end ones; with fewer than two anchors the node keeps 2.5 everywhere.

    python tools/blowout_anchors.py list
    python tools/blowout_anchors.py add <target> <detail> [--top X] [--why "owner's words"]
    python tools/blowout_anchors.py seed            the bright end: M 42 (0.970 -> 2.5, owner 2026-11-23 core approved)
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "blowout_anchors.json"
PAT = re.compile(r"core shoulder \(auto\): knee [\d.]+, peak [\d.]+ \(the brightest base was ([\d.]+)\)")


def load() -> dict:
    return json.loads(P.read_text(encoding="utf-8")) if P.exists() else {
        "variable": "top: the auto shoulder's brightest base on the tone curve (0..1)", "anchors": []}


def top_of(tid: str) -> float | None:
    for d in sorted(glob.glob(str(ROOT / "experiments" / "app_runs" / f"*_{tid}")), key=os.path.getmtime, reverse=True):
        for f in glob.glob(os.path.join(d, "*.log")):
            m = PAT.findall(Path(f).read_text(encoding="utf-8", errors="replace"))
            if m:
                return float(m[-1])
    return None


def add(tid: str, detail: float, top: float | None, why: str) -> None:
    d = load()
    top = top if top is not None else top_of(tid)
    if top is None:
        raise SystemExit(f"no 'core shoulder (auto)' line in {tid}'s render logs: give --top")
    d["anchors"] = [a for a in d["anchors"] if a["target"] != tid] + [
        {"target": tid, "top": round(top, 3), "detail": detail, "why": why, "date": time.strftime("%Y-%m-%d")}]
    d["anchors"].sort(key=lambda a: a["top"])
    P.write_text(json.dumps(d, indent=1), encoding="utf-8")
    print(f"{tid}: top {top:.3f} -> detail {detail:g} ({len(d['anchors'])} anchor(s))")


def main() -> int:
    a = sys.argv[1:]
    if not a or a[0] == "list":
        for x in load()["anchors"]:
            print(f"{x['target']:10s} top {x['top']:.3f} -> detail {x['detail']:g}  {x.get('why', '')}")
        return 0
    if a[0] == "seed":
        add("m42", 2.5, 0.970, "owner 2026-11-23: M 42 core resolved with the shoulder + detail 2.5")
        return 0
    if a[0] == "add" and len(a) >= 3:
        top = float(a[a.index("--top") + 1]) if "--top" in a else None
        why = a[a.index("--why") + 1] if "--why" in a else ""
        add(a[1], float(a[2]), top, why)
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
