#!/usr/bin/env python3
"""Re-stack the targets whose exposure is mostly cloud, and prove it helped.

Why this exists
---------------
    "Do a full sweep on the entire stash and look for clouds, we could
    rerender things without clouds as 10s of no clouds is better than 4
    hours with clouds."

That is not a figure of speech, and M 31 is the measurement behind it: 322
of its 670 exposures were held back for cloud and the picture came out the
same — 4% fewer stars, 3% less extended structure, identical noise — on 52
minutes instead of 122.6. Frames that carry sky instead of signal do not
make a photograph deeper, they make its published depth a lie.

Every stack ALREADY drops clouded subs: pipelines.stack() calls
detect_and_reject_clouds before a single frame is converted. So the targets
in the album that still carry cloud are simply the ones stacked before that
existed, and the fix is not new code — it is re-stacking them.

What this does NOT do is choose which ones by hand. tools/cloud_sweep.py
measured every folder in the stash; this reads that verdict and acts on it,
so the list cannot drift from the evidence. A target is re-stacked when the
sweep says the cloud test would hold back at least MIN_DROP of its frames.

Two kinds of target are refused rather than silently included:

  * one conditioned from the telescope's OWN stacks (`master_from`, e.g.
    NGC 6604). It does not stack subs at all, so a re-stack would not run
    the cloud test over anything. Its cloud handling is `master_merge_subs`,
    which already filters.
  * a folder no target owns (MilkyWay_sub, NGC 6494_sub). Nothing in the
    album is built from it.

It snapshots what each master holds BEFORE, so the gain is reported as a
measurement rather than claimed.

Usage:
  python tools/restack_cloudy.py                 # the plan, and nothing else
  python tools/restack_cloudy.py --run           # snapshot, re-stack, compare
  python tools/restack_cloudy.py --compare       # compare against the snapshot
  python tools/restack_cloudy.py --min-drop 0.25
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
SWEEP = ROOT / "data" / "cloud_sweep.json"
SNAP = ROOT / "data" / "cloud_restack.json"

# How much of a target's exposure the cloud test must want to hold before a
# re-stack is worth the hours. Low on purpose: the whole point is that the
# frames being dropped were never contributing.
MIN_DROP = 0.10


def targets_from_sweep(min_drop: float):
    """Which targets the sweep's own numbers call compromised."""
    import pipelines as P

    try:
        swept = json.loads(SWEEP.read_text(encoding="utf-8"))["swept"]
    except (OSError, ValueError, KeyError):
        return None, None, "no data/cloud_sweep.json — run tools/cloud_sweep.py"

    owner = {}
    for t in P.TARGETS.values():
        for f in [t.usb_folder] + list(t.also_folders or ()):
            owner[f] = t

    chosen, refused = {}, []
    for r in swept:
        if r.get("error") or not r.get("judged"):
            continue
        frac = r.get("wouldDrop", 0) / max(r.get("judged", 1), 1)
        if frac < min_drop:
            continue
        t = owner.get(r["folder"])
        if t is None:
            refused.append((r["folder"], frac, "no target owns this folder"))
            continue
        if getattr(t, "master_from", ""):
            refused.append((r["folder"], frac,
                            f"{t.id} is conditioned from the telescope's own "
                            f"stacks; it does not stack subs"))
            continue
        # Already done? The sweep measures the STASH, which still holds the
        # clouded frames whether or not the master kept them. M 31 was
        # re-stacked earlier and its folder still reads 57% — re-stacking it
        # again would spend an hour rejecting the same 384 frames and
        # arriving at the same master.
        #
        # The test is a measurement, not a flag: a master that already
        # filtered holds about what the sweep says is clean.
        st = master_state(t.id)
        clean = r.get("judged", 0) - r.get("wouldDrop", 0)
        held = st.get("subs") or 0
        if st.get("exists") and clean and abs(held - clean) <= 0.15 * clean:
            refused.append((r["folder"], frac,
                            f"{t.id} already holds {held} of {r['judged']} — "
                            f"about the {clean} the sweep calls clean"))
            continue
        cur = chosen.get(t.id)
        chosen[t.id] = max(cur or 0.0, frac)
    return chosen, refused, None


# What one sub costs in scratch while a target is stacked, measured on the
# night this tool first ran: m8 built 179 GB from 1,409 subs and ngc6605
# 160 GB from 1,514, so roughly 110-130 MB each. A registered drizzle frame
# at 2160x3840x3 in float32 is 99.5 MB on its own, which is most of it.
SCRATCH_GB_PER_SUB = 0.13

# How much of the free disk the concurrent stacks may occupy. The rest is
# for everything else on the machine, which is not optional: filling the
# volume took Siril down with "No space left on device" AND stopped it
# saving its own settings.
DISK_BUDGET = 0.70


def staged_count(tid: str) -> int:
    d = ROOT / "siril" / tid / "subs"
    try:
        return sum(1 for _ in d.glob("*.fit*"))
    except OSError:
        return 0


def free_gb() -> float:
    import shutil as _sh
    try:
        return _sh.disk_usage(str(ROOT)).free / 1e9
    except Exception:
        return 0.0


def plan_batches(ids: list[str], max_jobs: int):
    """Group targets so the concurrent scratch fits on the disk.

    The first run of this tool filled a 1.9 TB volume. It launched three
    targets of 1,400+ subs at once, each of which unpacks its subs into a
    registered drizzle sequence in work_clean — 179 GB, 161 GB, 160 GB —
    and rebuild_all does not delete one until it is finished. Preflight had
    reported 546 GB free and been right; nothing had related that number to
    what was about to be asked of it.

    So the size is estimated from the sub count, and targets are grouped
    into batches whose combined estimate fits a fraction of the free disk.
    A target too large to share goes in a batch of its own; one too large
    even alone is still attempted alone, with the shortfall printed, because
    refusing it outright would silently drop a target the sweep asked for.

    Yields (ids, jobs, estimated_peak_gb).
    """
    budget = free_gb() * DISK_BUDGET
    sized = [(tid, staged_count(tid) * SCRATCH_GB_PER_SUB) for tid in ids]
    # Biggest first: a batch is capped by what it already holds, so packing
    # the large ones first keeps the small ones from stranding them.
    sized.sort(key=lambda kv: -kv[1])

    batch, used = [], 0.0
    for tid, gb in sized:
        if batch and (used + gb > budget or len(batch) >= max_jobs):
            yield [t for t, _ in batch], min(len(batch), max_jobs), used
            batch, used = [], 0.0
        batch.append((tid, gb))
        used += gb
        if gb > budget:
            print(f"  ! {tid} alone wants ~{gb:.0f} GB of scratch and only "
                  f"~{budget:.0f} GB is spendable. Running it by itself; it "
                  f"may still run out, and that is a disk problem, not a "
                  f"stacking one.")
            yield [tid], 1, gb
            batch, used = [], 0.0
    if batch:
        yield [t for t, _ in batch], min(len(batch), max_jobs), used


def master_state(tid: str) -> dict:
    """What this target's master holds right now."""
    p = ROOT / "siril" / tid / "output" / f"{tid}_master.fits"
    if not p.exists():
        return {"exists": False}
    try:
        from astropy.io import fits
        h = fits.getheader(p)
        return {"exists": True,
                "subs": int(h.get("STACKCNT") or 0),
                "integration_s": float(h.get("LIVETIME") or 0),
                "mtime": p.stat().st_mtime}
    except Exception as e:
        return {"exists": True, "error": str(e)}


def clarity_of(tid: str) -> dict:
    """The album's own clarity score for this target's conditioned render."""
    try:
        cl = json.loads((ROOT / "data" / "clarity.json")
                        .read_text(encoding="utf-8")).get("byPath") or {}
    except (OSError, ValueError):
        return {}
    for path, rec in cl.items():
        stem = Path(path).stem.lower().replace(" ", "")
        if stem.endswith("_conditioned") and tid in stem.replace("_", ""):
            return {"path": path,
                    "score": rec.get("score") if isinstance(rec, dict) else rec}
    return {}


def snapshot(ids: list[str]) -> dict:
    return {tid: {"master": master_state(tid), "clarity": clarity_of(tid)}
            for tid in ids}


def report(before: dict, after: dict) -> None:
    print(f"\n  {'target':<12}{'subs before':>12}{'after':>8}"
          f"{'integration before':>20}{'after':>10}{'kept':>8}")
    print("  " + "-" * 72)
    for tid in sorted(after):
        b = (before.get(tid) or {}).get("master") or {}
        a = (after.get(tid) or {}).get("master") or {}
        if not a.get("exists"):
            print(f"  {tid:<12}  no master was written")
            continue
        bs, as_ = b.get("subs", 0), a.get("subs", 0)
        bi, ai = b.get("integration_s", 0), a.get("integration_s", 0)
        kept = f"{as_ / bs:.0%}" if bs else "—"
        print(f"  {tid:<12}{bs:>12}{as_:>8}"
              f"{bi / 3600:>17.2f} h{ai / 3600:>9.2f} h{kept:>8}")
    print("\n  The pictures still have to be LOOKED AT. A re-stack that "
          "dropped\n  the right frames keeps its stars and its structure and "
          "loses only\n  sky; that is a judgement made by eye, not by "
          "STACKCNT.")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true",
                    help="actually re-stack (hours)")
    ap.add_argument("--compare", action="store_true",
                    help="compare the current masters against the snapshot")
    ap.add_argument("--min-drop", type=float, default=MIN_DROP)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--only", default="",
                    help="comma-separated target ids, overriding the sweep")
    a = ap.parse_args()

    if a.compare:
        try:
            snap = json.loads(SNAP.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            print("no snapshot to compare against")
            return 2
        report(snap.get("before") or {}, snapshot(list(snap.get("before") or {})))
        return 0

    chosen, refused, err = targets_from_sweep(a.min_drop)
    if err:
        print(err)
        return 2

    ids = ([s.strip() for s in a.only.split(",") if s.strip()]
           if a.only else sorted(chosen, key=lambda k: -chosen[k]))
    if not ids:
        print("nothing in the sweep reaches the threshold — nothing to do")
        return 0

    print(f"the cloud sweep says these carry mostly cloud "
          f"(>= {a.min_drop:.0%} of frames would be held):\n")
    for tid in ids:
        st = master_state(tid)
        print(f"  {tid:<12} {chosen.get(tid, 0):>5.0%} would drop   "
              f"master holds {st.get('subs', 0)} sub(s), "
              f"{st.get('integration_s', 0) / 3600:.2f} h")
    if refused:
        print("\n  not re-stacked, and why:")
        for folder, frac, why in refused:
            print(f"    {folder:<24} {frac:>4.0%}  {why}")

    if not a.run:
        print(f"\n  {len(ids)} target(s). Nothing has been done — pass --run.")
        return 0

    SNAP.write_text(json.dumps(
        {"started": time.strftime("%Y-%m-%dT%H:%M:%S"),
         "minDrop": a.min_drop, "before": snapshot(ids)}, indent=1),
        encoding="utf-8")

    rc = 0
    for batch, jobs, gb in plan_batches(ids, a.jobs):
        print(f"\n  re-stacking {len(batch)} target(s) with {jobs} in "
              f"flight (~{gb:.0f} GB of scratch at peak): "
              f"{' '.join(batch)}\n")
        cmd = [sys.executable, str(ROOT / "pipeline" / "rebuild_all.py"),
               *batch, "--jobs", str(jobs)]
        r = subprocess.run(cmd, cwd=str(ROOT))
        rc = rc or r.returncode
        # The batch is done with its scratch, and the next one needs the
        # room. rebuild_all does not clear work_clean itself, so without
        # this the batching would only postpone filling the disk: three
        # batches of 160 GB still come to 480 GB if none of them let go.
        # work_clean is regenerable by definition (see tools/reclaim_disk).
        for tid in batch:
            wc = ROOT / "siril" / tid / "work_clean"
            if not wc.is_dir():
                continue
            try:
                size = sum(f.stat().st_size for f in wc.rglob("*")
                           if f.is_file()) / 1e9
            except OSError:
                size = 0.0
            shutil.rmtree(wc, ignore_errors=True)
            print(f"    released {size:.0f} GB of scratch from {tid}")
        print(f"    disk now {free_gb():.0f} GB free")
    snap = json.loads(SNAP.read_text(encoding="utf-8"))
    snap["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    snap["after"] = snapshot(ids)
    SNAP.write_text(json.dumps(snap, indent=1), encoding="utf-8")
    report(snap["before"], snap["after"])
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
