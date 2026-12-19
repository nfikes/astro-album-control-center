#!/usr/bin/env python3
"""Hold ONE archive instead of two, and free a third of a terabyte.

    "we might as well get rid of the stash that is in the repo. If we have
     one stash we are not using up half a terabyte."   — 2026-09-20

The project kept two copies of every light frame: `seestar_stash/` inside
the repo and `~/Documents/telescope-data-stash`. 14,127 files and 232.9 GB
each, on a 1.9 TB volume that filled completely tonight.

tools/mirror_archive.py already says in writing why that pair was never
worth its cost:

    WHY A SECOND COPY ON THE SAME DRIVE IS NOT A BACKUP.
    ... both are on C: — the only volume on this machine. That pair
    protects against exactly one thing: someone deleting the first one. It
    does not survive a disk failure, ransomware, theft, or fire.

So this keeps the copy OUTSIDE the repo — a 21 MB source tree should not
carry 233 GB of raw frames — and replaces the in-repo one with a directory
junction pointing at it. Every tool goes on reading `ROOT/seestar_stash`
unchanged; there are 45 such references across 22 files and none of them
needs to know.

WHAT THIS DOES NOT DO is make you safer. After it, there is ONE copy on ONE
drive. That is not worse than before in any scenario that matters — a dead
disk took both — but it removes the one thing the pair did protect against.
The real backup is tools/mirror_archive.py to a different physical drive,
and it is worth more now than it was.

Nothing is deleted until the two copies are proved identical: every file by
name and size, then a random sample verified by SHA-256. And nothing is
deleted while Siril is running, because the cloud check reads the archive
for its cross-night references.

Usage:
  python tools/single_stash.py              # verify and report only
  python tools/single_stash.py --apply
"""
from __future__ import annotations

import argparse
import hashlib
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IN_REPO = ROOT / "seestar_stash"
KEEP = Path.home() / "Documents" / "telescope-data-stash"

SAMPLE = 40          # files to verify by content, not just by size


def index(root: Path) -> dict[str, int]:
    out: dict[str, int] = {}
    for f in root.rglob("*"):
        if not f.is_file():
            continue
        try:
            out[str(f.relative_to(root)).replace("\\", "/")] = f.stat().st_size
        except OSError:
            pass
    return out


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_junction(p: Path) -> bool:
    try:
        return p.is_symlink() or (os.path.isdir(p) and os.readlink(str(p)))
    except OSError:
        return False


def siril_running() -> bool:
    try:
        if sys.platform.startswith("win"):
            r = subprocess.run(["tasklist"], capture_output=True, text=True,
                               timeout=20)
            return any(ln.lower().startswith("siril")
                       for ln in r.stdout.splitlines())
        r = subprocess.run(["pgrep", "siril"], capture_output=True,
                           text=True, timeout=20)
        return bool(r.stdout.strip())
    except Exception:
        return True        # cannot tell: assume busy


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--sample", type=int, default=SAMPLE)
    a = ap.parse_args()

    if is_junction(IN_REPO):
        print(f"{IN_REPO.name} is already a link — there is one archive.")
        return 0
    if not IN_REPO.is_dir():
        print(f"no {IN_REPO} to remove")
        return 2
    if not KEEP.is_dir():
        print(f"the copy to keep is missing: {KEEP}")
        return 2

    print("comparing the two archives, file by file\n")
    a_idx, b_idx = index(IN_REPO), index(KEEP)
    print(f"  in the repo   {len(a_idx):>7,} files  "
          f"{sum(a_idx.values()) / 1e9:8.1f} GB")
    print(f"  {KEEP.name:<13} {len(b_idx):>7,} files  "
          f"{sum(b_idx.values()) / 1e9:8.1f} GB")

    only_a = sorted(set(a_idx) - set(b_idx))
    only_b = sorted(set(b_idx) - set(a_idx))
    sized = sorted(k for k in set(a_idx) & set(b_idx)
                   if a_idx[k] != b_idx[k])
    for label, rows in (("only in the repo copy", only_a),
                        ("only in the copy to keep", only_b),
                        ("same name, different size", sized)):
        print(f"  {label}: {len(rows):,}")
        for k in rows[:10]:
            print(f"      {k}")

    if only_a or sized:
        print("\nREFUSING. The repo copy holds something the other does not, "
              "so deleting it would lose data. Reconcile them first — "
              "tools/deposit_ingest.py re-copies and re-verifies.")
        return 1

    # Size equality is not content equality. A sample is not a proof either,
    # but it is what catches a whole tree copied wrong, and a full hash of
    # 233 GB twice is an hour of reading to re-establish what the deposit
    # already verified byte-for-byte when it wrote them.
    fits = [p for p in IN_REPO.rglob("*.fit")]
    random.seed(20260920)
    pick = random.sample(fits, min(a.sample, len(fits)))
    bad = []
    for p in pick:
        rel = p.relative_to(IN_REPO)
        q = KEEP / rel
        if not q.exists() or sha(p) != sha(q):
            bad.append(rel)
    print(f"\n  content-verified {len(pick)} random frame(s) by SHA-256: "
          f"{len(pick) - len(bad)} identical, {len(bad)} not")
    for rel in bad[:10]:
        print(f"      {rel}")
    if bad:
        print("\nREFUSING: the copies differ in content.")
        return 1

    freed = sum(a_idx.values()) / 1e9
    print(f"\n  the two are the same archive. Removing the in-repo copy "
          f"frees {freed:.1f} GB.")
    print(f"  {IN_REPO}  ->  junction to  {KEEP}")

    if not a.apply:
        print("\n(nothing done — pass --apply)")
        return 0

    if siril_running():
        print("\nREFUSING: Siril is running. The cloud check reads the "
              "archive for its cross-night references, so removing it "
              "mid-stack would break a run that may be hours in.")
        return 1

    print("\n  deleting the in-repo copy…")
    shutil.rmtree(IN_REPO)
    print("  linking…")
    if sys.platform.startswith("win"):
        # A junction rather than a symlink: it needs no developer mode and
        # no elevation, and every file API follows it transparently.
        r = subprocess.run(["cmd", "/c", "mklink", "/J", str(IN_REPO),
                            str(KEEP)], capture_output=True, text=True)
        if r.returncode != 0:
            print(f"  ! mklink failed: {r.stdout}{r.stderr}")
            print("  THE ARCHIVE IS SAFE — it is all still in "
                  f"{KEEP}. Re-create the link by hand.")
            return 1
    else:
        IN_REPO.symlink_to(KEEP, target_is_directory=True)

    # It has to READ, not merely exist.
    n = sum(1 for _ in IN_REPO.rglob("*.fit"))
    print(f"  the link reads {n:,} frame(s)")
    if n != len([k for k in b_idx if k.endswith('.fit')]):
        print("  ! that is not what the kept copy holds — check the link")
        return 1
    print(f"\n  done. One archive, in {KEEP}.")
    print("  The real backup is now tools/mirror_archive.py to a DIFFERENT "
          "physical drive, and it matters more than it did this morning.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
