#!/usr/bin/env python3
"""Copy the irreplaceable data to another drive, and prove it arrived.

WHAT IS ACTUALLY AT RISK, measured 2026-08-21:

  seestar_stash/          76.4 GB of .fit light frames — the only truly
                          irreplaceable data in the project
  photos/                 the conditioned renders; the published copies are
                          1600px q82 and cannot be worked from
  data/photos.json        the album manifest — which photograph is which
                          object, which pairs, which are new
  data/view_index.json    the stable per-object numbering. Lose it and every
                          published URL renumbers on the next build.
  siril/*/output/         the stack masters, which make re-conditioning a
                          two-minute job instead of a seven-minute one

None of it is in git. `.gitignore` excludes all of it deliberately and
correctly — a 21 MB source repository should not carry 76 GB of raw frames —
with the consequence that the private repo is NOT a backup of any of it.

WHY A SECOND COPY ON THE SAME DRIVE IS NOT A BACKUP.
`seestar_stash` and `~/Documents/telescope-data-stash` are byte-identical,
12,774 files each, and both are on C: — the only volume on this machine. That
pair protects against exactly one thing: someone deleting the first one. It
does not survive a disk failure, ransomware, theft, or fire. The deposit
skill already concedes the sharpest version in writing: the backup is copied
FROM the stash, so a bad USB read lands in both.

And the loss is not hypothetical. publish.py's preflight records NGC 7023's
conditioned render vanishing, with nothing anywhere recording that it should
have existed.

So this tool exists to make an EXTERNAL copy correct and checkable. It is
useful before the drive arrives too: --verify against the same-disk copy at
least proves the two agree.

RULES THIS TOOL FOLLOWS

  * It never deletes anything at the destination. Not with a flag. A mirror
    that can delete is one typo away from being the thing it protects
    against, and reclaiming space at the destination is a decision a person
    should make while looking at it.
  * A file is "present" only if the size matches. --verify additionally
    hashes, because a truncated or half-written copy has the wrong size but
    a silently corrupted one does not.
  * It reports what is NOT protected rather than only what is.

Usage:
  python tools/mirror_archive.py --to E:/astro-backup            # copy
  python tools/mirror_archive.py --to E:/astro-backup --verify   # + hashes
  python tools/mirror_archive.py --to E:/astro-backup --dry-run
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (label, source, what losing it costs)
SOURCES = [
    ("light frames", ROOT / "seestar_stash",
     "the only irreplaceable data here — every sub ever captured"),
    ("conditioned renders", ROOT / "photos",
     "the full-resolution finished pictures; the published copies are "
     "downsized and cannot be worked from"),
    ("album manifest", ROOT / "data" / "photos.json",
     "which photograph is which object; rebuilding it by hand is days"),
    ("view numbers", ROOT / "data" / "view_index.json",
     "stable published filenames; losing it renumbers every URL"),
    ("plate solves", ROOT / "data" / "astap_cache.json",
     "hours of solving, and the sky dome's geometry"),
]
# Stack masters, one directory per target.
MASTER_GLOB = "siril/*/output"

CHUNK = 1 << 20


def sha1(p: Path) -> str:
    h = hashlib.sha1()
    with p.open("rb") as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def human(n: int) -> str:
    return f"{n / 1e9:.2f} GB" if n >= 1e9 else f"{n / 1e6:.0f} MB"


def plan_one(src: Path, dst_root: Path, rel_base: Path) -> list[tuple[Path, Path, int]]:
    """[(source file, destination file, size)] for everything under src."""
    out = []
    if src.is_file():
        rel = src.relative_to(rel_base)
        out.append((src, dst_root / rel, src.stat().st_size))
        return out
    if not src.is_dir():
        return out
    for f in src.rglob("*"):
        if not f.is_file():
            continue
        try:
            out.append((f, dst_root / f.relative_to(rel_base), f.stat().st_size))
        except OSError:
            continue
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--to", required=True, help="destination root (an external drive)")
    ap.add_argument("--verify", action="store_true",
                    help="hash every file that is already there, not just size it")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    dst_root = Path(a.to)
    print(f"→ mirroring to {dst_root}")

    # Same-drive destination defeats the purpose. Say so; do not refuse,
    # because a same-drive staging copy is still a legitimate thing to want.
    try:
        if os.path.splitdrive(str(dst_root.resolve()))[0].upper() == \
           os.path.splitdrive(str(ROOT))[0].upper():
            print("  ! WARNING: the destination is on the SAME DRIVE as the "
                  "source.\n"
                  "    That protects against an accidental delete and "
                  "nothing else — not\n"
                  "    a disk failure, not ransomware, not theft. This is "
                  "already the\n"
                  "    situation with ~/Documents/telescope-data-stash.")
    except Exception:
        pass

    jobs: list[tuple[Path, Path, int]] = []
    print()
    for label, src, why in SOURCES:
        got = plan_one(src, dst_root, ROOT)
        size = sum(s for _, _, s in got)
        mark = "" if got else "   (not present)"
        print(f"  {label:22} {len(got):6} files  {human(size):>10}{mark}")
        if not got:
            print(f"      ! nothing to copy. If this should exist, that is "
                  f"the finding: {why}")
        jobs += got
    masters = []
    for d in sorted(ROOT.glob(MASTER_GLOB)):
        masters += plan_one(d, dst_root, ROOT)
    print(f"  {'stack masters':22} {len(masters):6} files  "
          f"{human(sum(s for _, _, s in masters)):>10}")
    jobs += masters

    total = sum(s for _, _, s in jobs)
    print(f"\n  {len(jobs)} files, {human(total)} to protect")

    if dst_root.exists():
        free = shutil.disk_usage(str(dst_root)).free
        print(f"  destination has {free / 1e9:.0f} GB free")
        if free < total:
            print(f"  ! the destination cannot hold this ({human(total)} "
                  f"needed). Nothing was copied.")
            return 1
    elif not a.dry_run:
        dst_root.mkdir(parents=True, exist_ok=True)

    copied = skipped = mismatched = failed = 0
    copied_bytes = 0
    bad: list[str] = []

    for i, (src, dst, size) in enumerate(jobs, 1):
        try:
            if dst.exists() and dst.stat().st_size == size:
                if a.verify:
                    # Size agreeing is not the same as content agreeing. This
                    # is the check that would catch a silently corrupted copy,
                    # which is the failure the same-disk mirror cannot see.
                    if sha1(src) != sha1(dst):
                        mismatched += 1
                        bad.append(str(dst))
                        print(f"  ! CONTENT DIFFERS: {dst}")
                        continue
                skipped += 1
                continue
            if a.dry_run:
                copied += 1
                copied_bytes += size
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            copied += 1
            copied_bytes += size
        except OSError as e:
            failed += 1
            bad.append(f"{src}: {e}")
            print(f"  ! failed {src}: {e}")
        if i % 500 == 0:
            print(f"    … {i}/{len(jobs)}")

    print(f"\n  copied {copied} ({human(copied_bytes)}), "
          f"already present {skipped}")
    if a.verify:
        print(f"  hash-verified {skipped} file(s) already at the destination")
    if mismatched:
        print(f"  ! {mismatched} file(s) exist at the destination with the "
              f"same size but DIFFERENT CONTENT. Nothing was overwritten — "
              f"decide which copy is right before doing anything else.")
    if failed:
        print(f"  ! {failed} file(s) could not be copied")

    if a.dry_run:
        print("\n(dry run — nothing was written)")
        return 0
    if mismatched or failed:
        return 1
    print(f"\n✓ {len(jobs)} file(s), {human(total)}, present at {dst_root}")
    print("  Re-run with --verify after the copy to hash every one of them.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
