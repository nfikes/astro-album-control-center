#!/usr/bin/env python3
"""Replace staged sub COPIES with hard links to their archive frames.

    python tools/dedupe_staged.py            # dry run: what would be linked, and the GB
    python tools/dedupe_staged.py --apply

A staged sub (siril/<id>/subs/*.fit) is a byte copy of a frame in the archive
(seestar_stash/, a junction to the backup on the same volume), and nothing in the
chain writes into a staged file: Siril converts them into work_clean/, the cloud
gate MOVES them, staging UNLINKS surplus ones. So a hard link behaves exactly like
the copy for every reader and costs nothing. Measured 2026-11-14: 168 GB of staged
copies, all duplicates. stage_subs.py links new frames from now on; this pass
converts the ones already staged.

Each candidate is matched by file name in the archive, then by size, then by MD5
of both files before the copy is replaced (link to a temp name, then os.replace,
so a crash leaves either the copy or the link, never nothing). Frames with no
archive twin, or whose twin differs, are left alone and listed.

Do not run it while Condition is stacking: Siril may have the files open.
"""
from __future__ import annotations
import argparse
import hashlib
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STASH = ROOT / "seestar_stash"


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb", buffering=0) as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--only", nargs="*", default=None, help="target ids to limit to")
    a = ap.parse_args()

    archive: dict[str, list[Path]] = defaultdict(list)
    for p in STASH.rglob("*.fit"):
        archive[p.name].append(p)
    print(f"archive: {sum(len(v) for v in archive.values()):,} frames under {STASH}")

    linked = already = 0
    linked_bytes = 0
    unmatched: list[str] = []
    for subs in sorted((ROOT / "siril").glob("*/subs")):
        tid = subs.parent.name
        if a.only and tid not in a.only:
            continue
        n_t = 0
        for f in sorted(subs.glob("*.fit")):
            twins = [t for t in archive.get(f.name, []) if t.stat().st_size == f.stat().st_size]
            if not twins:
                unmatched.append(f"{tid}/{f.name}: no archive frame of that name and size")
                continue
            twin = twins[0]
            try:
                if os.path.samefile(f, twin):
                    already += 1
                    continue
            except OSError:
                pass
            if md5(f) != md5(twin):
                unmatched.append(f"{tid}/{f.name}: archive frame differs (md5)")
                continue
            linked += 1
            n_t += 1
            linked_bytes += f.stat().st_size
            if a.apply:
                tmp = f.with_name(f.name + ".lnk")
                tmp.unlink(missing_ok=True)
                os.link(twin, tmp)
                os.replace(tmp, f)
        if n_t:
            print(f"  {tid:10} {n_t:5d} {'linked' if a.apply else 'to link'}")
    print(f"\n{linked:,} staged copies {'replaced by' if a.apply else 'would become'} hard links, "
          f"{linked_bytes / 1e9:.1f} GB; {already:,} already linked; {len(unmatched)} left alone")
    for u in unmatched[:20]:
        print("  ", u)
    if not a.apply:
        print("\n(dry run — nothing changed. Re-run with --apply, not while Condition is stacking)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
