#!/usr/bin/env python3
"""Judge every target in the stash for cloud, and say which would gain.

Why this exists
---------------
    "Do a full sweep on the entire stash and look for clouds, we could
    rerender things without clouds as 10s of no clouds is better than 4
    hours with clouds."

That is not a figure of speech. M 31 was re-stacked tonight with 322 of
its 670 exposures held back for cloud, and the picture came out
MEASURABLY THE SAME — 4% fewer stars, 3% less extended structure, and
identical noise — on 52 minutes instead of 122.6. If those frames had
carried signal, removing 58% of the integration would have raised the
noise by about 40%. They were adding sky, not light.

So the question worth asking of every target is not "how much exposure
does it have" but "how much of that exposure is worth keeping". This runs
the album's own cloud test over every folder in the stash, changes
nothing, and ranks what it finds by how much a re-render would gain.

It is READ-ONLY. Nothing is moved, nothing is restacked; the output is a
list of candidates for a human to choose from.

Measurement is cached by frame name and size (the cloud detector's own
cache), so the first sweep is slow and every later one is nearly free.

Usage:
  python tools/cloud_sweep.py                 # every target
  python tools/cloud_sweep.py --min-frames 20 # ignore thin folders
  python tools/cloud_sweep.py --json out.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STASH = ROOT / "seestar_stash"
DETECT = ROOT / "pipeline" / "detect_cloud_frames.py"

# A night whose median transparency is under this is hazy throughout: the
# per-frame test cannot see it, because nothing stands out against its own
# run. The detector uses the same number.
HAZY = 0.80


def sweep_one(folder: Path, timeout: int) -> dict | None:
    """Run the album's cloud test over one folder, changing nothing."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "verdict.json"
        cmd = [sys.executable, str(DETECT), str(folder),
               "--report", "--quiet", "--json", str(out)]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True,
                               encoding="utf-8", errors="replace",
                               timeout=timeout, cwd=str(ROOT))
        except subprocess.TimeoutExpired:
            return {"folder": folder.name, "error": "timed out"}
        if not out.exists():
            first = (r.stderr or r.stdout or "").strip().split("\n")
            return {"folder": folder.name,
                    "error": (first[-1][:120] if first and first[-1] else
                              f"no verdict (rc={r.returncode})")}
        try:
            return json.loads(out.read_text(encoding="utf-8"))
        except ValueError:
            return {"folder": folder.name, "error": "unreadable verdict"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-frames", type=int, default=10,
                    help="skip folders thinner than this (default 10)")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--only", default="", help="substring of a folder name")
    a = ap.parse_args()

    folders = sorted(p for p in STASH.glob("*_sub") if p.is_dir())
    if a.only:
        want = a.only.lower().replace(" ", "")
        folders = [p for p in folders
                   if want in p.name.lower().replace(" ", "")]
    rows, t0 = [], time.time()
    print(f"sweeping {len(folders)} folder(s) — read-only, nothing is moved\n")

    for i, folder in enumerate(folders, 1):
        subs = list(folder.glob("*.fit"))
        if len(subs) < a.min_frames:
            continue
        print(f"  [{i:3d}/{len(folders)}] {folder.name}  ({len(subs)} subs)",
              flush=True)
        v = sweep_one(folder, a.timeout)
        if not v:
            continue
        if v.get("error"):
            print(f"        ! {v['error']}")
            rows.append({"folder": folder.name, "subs": len(subs),
                         "error": v["error"]})
            continue

        nights = v.get("nights") or {}
        rejected = len(v.get("rejected") or [])
        judged = v.get("judged") or 0
        hazy = [k for k, n in nights.items()
                if (n.get("median_transparency") or 1) < HAZY]
        # What a re-render would actually drop, counted ONCE per frame.
        #
        # A rejected frame usually sits inside a hazy night, so adding the
        # two together double-counts: M 31 came out at 105% of its own
        # exposure. Per night, a hazy one loses everything and a clear one
        # loses only what the per-frame test rejected.
        hazy_frames = sum(n.get("subs") or 0 for k, n in nights.items()
                          if k in hazy)
        # A HAZY NIGHT IS NOT A DROPPED NIGHT.
        #
        # This used to count every frame of a hazy night as lost. But haze
        # is the RESCUE case, not the reject case: detect_cloud_frames'
        # mark_hazy_rescue only ever upgrades a keep to a rescue, and a
        # rescued frame is kept and background-extracted. Nothing removes
        # it.
        #
        # Counting them as losses made the sweep read the album's deepest
        # work as mostly cloud — M 8 at 68%, NGC 6605 at 74%, the Cygnus
        # Loop at 51% — and restack_cloudy's "already done?" test compares
        # the master against `judged - wouldDrop`, so those masters looked
        # far too full and were queued for a re-stack they did not need.
        # Thirteen targets, hours of work, to fix one.
        #
        # What a re-render would actually remove is what the per-frame test
        # rejects, hazy night or not. The haze is still reported, in
        # hazyNights/hazyFrames, because it does change the render — it
        # turns on background extraction — it just does not cost frames.
        would_drop = sum(n.get("rejected") or 0 for n in nights.values())
        rows.append({
            "folder": folder.name, "subs": len(subs), "judged": judged,
            "rejected": rejected,
            "unreferenced": v.get("unreferenced") or 0,
            "hazyNights": hazy, "hazyFrames": hazy_frames,
            "wouldDrop": would_drop,
            "nights": {k: {"subs": n.get("subs"),
                           "median": n.get("median_transparency"),
                           "p10": n.get("p10"), "p90": n.get("p90"),
                           "sky": n.get("sky_vs_best"),
                           "reject": n.get("rejected")}
                       for k, n in nights.items()},
        })
        if rejected or hazy:
            print(f"        {rejected} frame(s) would be held"
                  + (f", {len(hazy)} hazy night(s) ({hazy_frames} frames)"
                     if hazy else ""))

    # ── what is worth re-rendering ────────────────────────────────────
    scored = []
    for r in rows:
        if r.get("error") or not r.get("judged"):
            continue
        loss = r.get("wouldDrop", 0)
        if not loss:
            continue
        scored.append((loss / max(r["judged"], 1), loss, r))
    # Sort on the numbers only. Two folders that tie on both fraction and
    # count sent the sort on to compare the row DICTS, which raises — so a
    # full sweep died at the very end, after all the measuring, while a
    # sweep narrowed with --only never had two rows to tie.
    scored.sort(key=lambda s: (s[0], s[1]), reverse=True)

    print(f"\n{'':2}swept {len(rows)} folder(s) in {(time.time() - t0) / 60:.1f} min\n")
    print("  WORTH RE-RENDERING — most compromised first")
    print(f"  {'target':<26} {'judged':>7} {'rejected':>9} {'hazy':>6} "
          f"{'would drop':>11}")
    for frac, loss, r in scored[:30]:
        print(f"  {r['folder'][:26]:<26} {r['judged']:>7} {r['rejected']:>9} "
              f"{r['hazyFrames']:>6} {frac:>10.0%}")
    if not scored:
        print("  nothing: no target has frames the cloud test would hold")

    clean = [r for r in rows if not r.get("error")
             and not r.get("rejected") and not r.get("hazyFrames")]
    print(f"\n  {len(clean)} target(s) came back clean")
    errs = [r for r in rows if r.get("error")]
    if errs:
        print(f"  {len(errs)} could not be judged:")
        for r in errs[:10]:
            print(f"    {r['folder']}: {r['error']}")

    if a.json:
        a.json.write_text(json.dumps({"swept": rows}, indent=1),
                          encoding="utf-8")
        print(f"\n  wrote {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
