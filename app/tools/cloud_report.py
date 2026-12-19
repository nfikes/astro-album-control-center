#!/usr/bin/env python3
"""What the sky was doing, per night, for every stash folder a drop touched.

READ-ONLY. It moves nothing and writes nothing but its own cache and, if asked,
a json summary. The rejection itself happens at stack time
(pipelines.detect_and_reject_clouds).

This exists because the stacker's gate cannot speak for every photograph. A
target conditioned from the TELESCOPE'S own stack (Target.master_from, e.g.
NGC 6604's mosaic) is stacked on the device, so no sub-level rejection can
reach it. For those the only lever is which night's stack gets merged, and that
needs a verdict on the night — which is what this prints.

    python tools/cloud_report.py --since 20260915
    python tools/cloud_report.py                 # every folder, every night
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
import detect_cloud_frames as C                              # noqa: E402


def folder_report(d: Path, since: str) -> dict:
    paths = sorted(d.glob("*.fit"))
    if not paths:
        return {}
    measured = C.measure(paths, progress=False)
    rows = list(measured.values())
    C.group_tiles(rows)
    C.judge(rows)
    judged = [r for r in rows
              if not since or str(r.get("night", "")).startswith(since)]
    if not judged:
        return {}
    return {"folder": d.name, "subs": len(judged),
            "nights": C.night_verdicts(judged),
            "would_reject": sum(1 for r in judged if r["reject"]),
            "unreferenced": sum(1 for r in judged if not r["referenced"])}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--since", default="",
                    help="only nights on or after this stamp (YYYYMMDD)")
    ap.add_argument("--stash", type=Path, default=ROOT / "seestar_stash")
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()
    since = a.since.replace("-", "")[:8]

    if not a.stash.is_dir():
        print(f"no stash at {a.stash}")
        return 0
    folders = [d for d in sorted(a.stash.iterdir())
               if d.is_dir() and d.name.endswith("_sub")]
    if since:
        folders = [d for d in folders
                   if any(p.stem.split("_")[-1].startswith(since)
                          for p in d.glob("*.fit"))]
    if not folders:
        print(f"cloud report: no folder holds frames from {since or 'any night'}")
        return 0

    print(f"cloud report — {len(folders)} folder(s)"
          + (f" with frames from {since}" if since else "")
          + "\n  transparency is this tile's star count against its own clearest "
            "night; a tile seen on one night only has no reference")
    out = []
    hazy, rejects = [], 0
    for d in folders:
        rep = folder_report(d, since)
        if not rep:
            continue
        out.append(rep)
        rejects += rep["would_reject"]
        print(f"\n  {d.name}  ({rep['subs']} sub(s) judged)")
        for key, v in rep["nights"].items():
            if v["median_transparency"] is None:
                print(f"    {key:<18} {v['subs']:5d}   no cross-night reference")
                continue
            flag = ""
            if v["median_transparency"] < C.NIGHT_WARN:
                flag = "  << HAZY"
                hazy.append(f"{d.name} {key} at {v['median_transparency']:.0%}")
            print(f"    {key:<18} {v['subs']:5d}   transparency "
                  f"{v['median_transparency']:>4.0%} "
                  f"(p10 {v['p10']:.0%}, p90 {v['p90']:.0%}), sky "
                  f"{v['sky_vs_best'] - 1:+.0%}, {v['rejected']} would be "
                  f"rejected{flag}")
        if rep["unreferenced"]:
            print(f"    {rep['unreferenced']} sub(s) have no other night for "
                  f"their tile — kept, not judged")

    print(f"\n  {rejects} sub(s) would be rejected at stack time")
    if hazy:
        print("  hazy night(s):")
        for h in hazy:
            print(f"    {h}")
        print("  A hazy night is not rejected frame by frame — nothing stands "
              "out against its own run. Decide whether to stack it, and for a "
              "master_from target whether to merge that night's telescope "
              "stack at all.")
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(f"  wrote {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
