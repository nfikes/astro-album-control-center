#!/usr/bin/env python3
"""Rebuild the integration showcase of every target whose stack outgrew it.

    python tools/rebuild_showcases.py --dry-run     # what would rebuild, and whether it fits
    python tools/rebuild_showcases.py               # rebuild them, one at a time
    python tools/rebuild_showcases.py ngc6960       # just this target (a first showcase too)

The `showcase` stage behind the app's "Ship to album" button.

WHY THIS EXISTS
---------------
A showcase is the same field at 1/10/30/60/120/300/600 min, and its deepest
rung is meant to BE the photograph. Nothing rebuilt it when the photograph
got deeper, so it silently stopped short — the fault reported as "the
integration showcase only goes up to 3.1 hours" beside a 4.7 h render. It had
no button either, so the only way to fix it was a command typed in a shell.

A target is rebuilt when its master holds more than 15% more integration than
its deepest rung — read from the master's own header against showcase.json,
never from file times (plate solving rewrites the master's mtime).

WHAT IT GETS RIGHT THAT A HAND-RUN DID NOT
------------------------------------------
* **work_showcase is deleted first.** `--frame-from` only affects stacking and
  a milestone already stacked is reused, so without the delete the run
  re-renders the old pixels and reports success. That cost two rebuilds.
* **--frame-from comes from the target's own pin.** reference_frame.txt names
  the frame the render is registered to; its capture date is the session that
  must lead the showcase too, or the rungs sit at a different angle from the
  photograph (the Veil's were 46 deg off).
* **One target at a time, and disk is checked BEFORE a stack starts.** A deep
  rung wants its calibrated and drizzled sequences at once. On 2026-09-10 the
  1,829-sub rung wrote 365 GB, was still unfinished, and filled the disk to
  2.9 GB. A rung that will not fit is refused and reported, not attempted.
* **Regenerable scratch is reclaimed if that makes it fit** — work_clean,
  work_prot, work_showcase, via reclaim_disk. Nothing else is ever deleted.

Exit 0 when every candidate rebuilt (or there were none), 1 otherwise.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "tools"))
PY = sys.executable
SHOWCASE_DIR = ROOT / "photos" / "Showcase"

# Peak working disk per sub for the deepest rung, measured, not guessed: the
# 1,829-sub ngc6605 rung had written 365 GB and was still going when the disk
# ran out, so the peak is MORE than 0.20 GB/sub by an unknown amount.
# Preflight's 115 MB/sub predicts Siril's up-front request (205.5 GiB) but not
# the peak, because the calibrated and drizzled sequences coexist. The margin
# is on purpose: an underestimate here fills the disk, an overestimate only
# refuses a rung and says so.
GB_PER_SUB_PEAK = 0.26

# The same bar build_showcase uses to append a cap rung: a master holding
# more than 15% beyond the deepest rung has outgrown its ladder.
OUTGROWN = 1.15

# The album's promotion bar for a FIRST showcase: more than one hour.
PROMOTION_HOURS = 1


def free_gb() -> float:
    return shutil.disk_usage(ROOT).free / 1e9


def frame_from(tid: str) -> str | None:
    """The capture date of the frame this target's render is pinned to."""
    p = ROOT / "siril" / tid / "reference_frame.txt"
    try:
        first = p.read_text(encoding="utf-8").split("#")[0].strip()
    except OSError:
        return None
    m = re.search(r"_(\d{4})(\d{2})(\d{2})-\d{6}\.fits?$", first)
    return f"{m.group(1)}-{m.group(2)}-{m.group(3)}" if m else None


def newest_showcase(obj_name: str) -> float | None:
    times = [p.stat().st_mtime for p in SHOWCASE_DIR.glob(f"{obj_name}_*min.jpg")]
    return max(times) if times else None


SITE_SHOWCASES = {"M8"}   # owner 2026-12-04: publish.PIPELINE_SHOWCASE; name a target to build any other by hand


def candidates(only: list[str]) -> list[dict]:
    import pipelines as P
    try:
        sc = json.loads((ROOT / "data" / "showcase.json")
                        .read_text(encoding="utf-8"))["byObjId"]
    except Exception:
        sc = {}
    out = []
    for tid, t in P.TARGETS.items():
        if only and tid not in only:
            continue
        has = t.obj_name.replace(" ", "") in sc
        if not has and not only:
            continue            # first showcases are named, never swept in
        if not only and t.obj_name.replace(" ", "") not in SITE_SHOWCASES:
            continue            # 2026-12-04: the site shows one ladder (M 8, in the pipeline panel); the rest are not rebuilt
        master = ROOT / "siril" / tid / "output" / f"{tid}_master.fits"
        if not master.exists():
            continue
        deep = max((s.get("achieved_min") or 0
                    for s in (sc.get(t.obj_name.replace(" ", "")) or {})
                    .get("steps", [])), default=0)
        have = master_minutes(master)
        if not only and (have is None or have <= deep * OUTGROWN):
            continue
        out.append({"tid": tid, "t": t, "existing": has,
                    "deep_min": deep, "master_min": have})
    return out


def master_minutes(master: Path) -> float | None:
    """Integration the master holds, from its own header. NOT its mtime:
    plate solving writes WCS into the master, so on 2026-09-09 every solved
    master looked newer than its showcase and M 8 (566 min in the master,
    589 on the ladder) was queued for a 415 GB rebuild it did not need."""
    try:
        from astropy.io import fits
        h = fits.getheader(master)
    except Exception:
        return None
    if h.get("LIVETIME"):
        return float(h["LIVETIME"]) / 60
    if h.get("STACKCNT") and h.get("EXPTIME"):
        return float(h["STACKCNT"]) * float(h["EXPTIME"]) / 60
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("targets", nargs="*")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    from stage_subs import plan, stage
    todo = candidates(a.targets)
    if not todo:
        print("no showcase is older than its master — nothing to rebuild")
        return 0

    failed = []
    for c in todo:
        tid, t = c["tid"], c["t"]
        info = plan(tid, t)
        n = len(info.get("chosen") or [])
        ff = frame_from(tid)
        need = GB_PER_SUB_PEAK * n
        print(f"\n=== {tid}: {n} subs, frame-from {ff or '(no named pin)'}, "
              f"needs ~{need:.0f} GB, {free_gb():.0f} GB free", flush=True)
        if a.dry_run:
            print("    " + ("fits" if free_gb() >= need else
                           "would reclaim scratch; may still not fit"))
            continue

        if info.get("staged_now", 0) < n:
            print(f"    staging {n - info.get('staged_now', 0)} sub(s) first",
                  flush=True)
            stage(tid, t)

        if free_gb() < need:
            print("    short of space — reclaiming regenerable scratch",
                  flush=True)
            subprocess.run([PY, str(ROOT / "tools" / "reclaim_disk.py"),
                            "--only", "work", "--apply"], cwd=str(ROOT))
        if free_gb() < need:
            print(f"    ! does not fit: needs ~{need:.0f} GB, "
                  f"{free_gb():.0f} GB free. Refused rather than started — a "
                  f"deep rung that runs out of disk fills it.", flush=True)
            failed.append((tid, "disk"))
            continue

        # Clear the STACKING SCRATCH but keep the stacked rungs. The scratch is
        # the bulk of it (per-rung work dirs at ~409 MB each, work_clean at
        # ~713 MB) while a rung master is ~86 MB, and build_showcase reuses a
        # rung whose frame list still matches — which on a night that only
        # appends subs is every rung but the deepest. Deleting the lot is what
        # made the 2026-09-17 rebuild restack six identical rungs: 1,998 s of a
        # 2,101 s Ship.
        ws = ROOT / "siril" / tid / "work_showcase"
        for p in ws.glob("*"):
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
            elif not (p.name.startswith("master_")
                      and (p.suffix == ".fits" or p.name.endswith(".subs.json"))):
                try:
                    p.unlink()
                except OSError:
                    pass
        cmd = [PY, str(ROOT / "pipeline" / "build_showcase.py"), tid]
        if ff:
            cmd += ["--frame-from", ff]
        if not c["existing"]:
            cmd += ["--min-hours", str(PROMOTION_HOURS)]
        rc = subprocess.run(cmd, cwd=str(ROOT)).returncode
        if rc != 0:
            failed.append((tid, f"build_showcase rc={rc}"))

    if a.dry_run:
        return 0
    print()
    for tid, why in failed:
        print(f"  ! {tid}: {why}")
    print(f"{len(todo) - len(failed)} of {len(todo)} showcase(s) rebuilt")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
