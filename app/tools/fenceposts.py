#!/usr/bin/env python3
"""Fencepost numbers from the owner's review (owner 2026-12-01: "improve the adaptive sky pipeline's fencepost
numbers with these new images, they should minimally change the confirmed images"; "more adaptive using all the
sensors").

Every image sensor (tools/image_sensors.py) on every reviewed render; then, per defect class, the sensors that
separate the photos the owner flagged for it from the photos he CONFIRMED, and the fencepost between them:
  separation  share of (flagged, confirmed) pairs where the flagged photo reads further in the defect's direction
              (1.0 = every flagged photo is past every confirmed one; 0.5 = no better than chance)
  fencepost   the value between the two groups: a fix must carry the flagged photos past it while the confirmed
              ones stay where they are

    python tools/fenceposts.py measure     # sensors on every render (cached by file checksum)
    python tools/fenceposts.py report      # per defect class, the separating sensors and their fenceposts
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "pipeline"), str(ROOT / "src")]
REVIEW = ROOT / "data" / "owner_review_2026-12-01.json"
CACHE = ROOT / "data" / "fenceposts_sensors.json"
OUT = ROOT / "data" / "fenceposts.json"
sys.path.insert(0, str(ROOT / "tools"))
from bins import CONFIRM as CONFIRMED, REVIEW as RERENDER


def render_of(tid: str) -> Path | None:
    for d in (CONFIRMED, RERENDER):
        p = d / f"{tid}.jpg"
        if p.exists():
            return p
    return None


def measure() -> dict:
    from image_sensors import sense
    import pipelines as P
    rev = json.loads(REVIEW.read_text(encoding="utf-8"))["photos"]
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    for tid in sorted(rev):
        p = render_of(tid)
        if p is None:
            continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        if cache.get(tid, {}).get("sha256") == h:
            continue
        im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
        t = P.TARGETS.get(tid)
        cache[tid] = {"sha256": h, "render": str(p.relative_to(ROOT)).replace("\\", "/"),
                      "preset": t.preset if t else "", "sensors": sense(im)}
        CACHE.write_text(json.dumps(cache, indent=1), encoding="utf-8")
        print(f"{tid:10s} measured", flush=True)
    return cache


def report() -> dict:
    rev = json.loads(REVIEW.read_text(encoding="utf-8"))["photos"]
    cache = json.loads(CACHE.read_text(encoding="utf-8"))
    conf = [t for t, v in rev.items() if v["verdict"] == "confirmed" and t in cache]
    classes = sorted({d for v in rev.values() for d in v.get("defects", [])})
    sensors = sorted(next(iter(cache.values()))["sensors"])
    out = {}
    for cls in classes:
        flagged = [t for t, v in rev.items() if cls in v.get("defects", []) and t in cache]
        if len(flagged) < 2:
            continue
        rows = []
        for s in sensors:
            for pool_name, pool in (("all", conf), ("same kind", None)):
                kinds = {cache[t]["preset"] for t in flagged}
                cpool = pool if pool is not None else [t for t in conf if cache[t]["preset"] in kinds]
                f = np.array([cache[t]["sensors"].get(s, np.nan) for t in flagged], float)
                c = np.array([cache[t]["sensors"].get(s, np.nan) for t in cpool], float)
                f, c = f[np.isfinite(f)], c[np.isfinite(c)]
                if len(f) < 2 or len(c) < 3:
                    continue
                gt = float((f[:, None] > c[None, :]).mean() + 0.5 * (f[:, None] == c[None, :]).mean())
                sep, direction = (gt, "higher") if gt >= 0.5 else (1 - gt, "lower")
                # the fencepost: between the confirmed group's edge and the flagged group's middle
                post = float((np.percentile(c, 90) + np.median(f)) / 2 if direction == "higher"
                             else (np.percentile(c, 10) + np.median(f)) / 2)
                rows.append({"sensor": s, "vs": pool_name, "separation": round(sep, 3), "flagged_reads": direction,
                             "flagged_median": round(float(np.median(f)), 4), "confirmed_median": round(float(np.median(c)), 4),
                             "fencepost": round(post, 4), "n_flagged": int(len(f)), "n_confirmed": int(len(c))})
        rows.sort(key=lambda r: -r["separation"])
        out[cls] = {"photos": flagged, "best": rows[:6]}
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for cls, v in out.items():
        print(f"\n{cls} ({len(v['photos'])} photos)")
        for r in v["best"][:4]:
            print(f"  {r['sensor']:20s} vs {r['vs']:9s} sep {r['separation']:.2f}  flagged {r['flagged_reads']:6s} "
                  f"{r['flagged_median']:9.4f} vs confirmed {r['confirmed_median']:9.4f}  fencepost {r['fencepost']:.4f}")
    return out


if __name__ == "__main__":
    {"measure": measure, "report": report}[sys.argv[1] if len(sys.argv) > 1 else "report"]()
