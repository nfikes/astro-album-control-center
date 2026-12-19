#!/usr/bin/env python3
"""Post-ship QC on conditioned renders — catch a black frame before it publishes.

Why this exists
---------------
On 2026-08-18 NGC 891 shipped 88% pure black. The pipeline exited 0, the
publish succeeded, the deploy went live, and nothing anywhere said the
picture had no picture in it. It was found by a human opening the site.

The failure is well understood and documented in pipeline/target_recipe.py:
`--target-noise` is an ABSOLUTE post-stretch level, so a faint target needs
a harder stretch, which amplifies its noise, which makes the fixed target
demand heavy smoothing — and the subject goes into the black point with it.
The same mechanism drove NGC 6946 to 95.8% black.

The fix for an individual target is a per-target recipe
(`python pipeline/target_recipe.py <id> --args`). This script is the tripwire
that says one is needed.

What it flags
-------------
  CLIPPED   >2% of pixels are exactly 0. A healthy conditioned render has
            essentially none; the failures had 88% and 95.8%.
  DARK      median below 0.02. Healthy renders sit near 0.05, which is the
            house sky-target.
  FLAT      p99 is under 1.5x the median, i.e. 99% of the frame occupies a
            near-zero tonal range. Not necessarily broken — a genuinely
            faint target at low SNR looks like this — but it means the
            render is thin and worth a look before it fronts a card.

Thresholds are deliberately loose. This is a tripwire, not a judge; a
flagged image needs a human to open it, not an automatic rejection.

Usage:
    python tools/check_shipped.py                      # every jpg in photos/
    python tools/check_shipped.py --since 2026-08-18   # just this drop
    python tools/check_shipped.py "photos/NGC 891_2026-08-18_conditioned.jpg"
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
PHOTOS = ROOT / "photos"

CLIPPED_FRAC = 0.02
DARK_MEDIAN = 0.02
FLAT_RATIO = 1.5


def measure(path: Path) -> dict:
    a = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
    med = float(np.percentile(a, 50))
    p99 = float(np.percentile(a, 99))
    return {
        "path": path,
        "black": float((a == 0).mean()),
        "median": med,
        "p99": p99,
        "ratio": p99 / med if med > 1e-6 else float("inf"),
    }


def verdict(m: dict) -> list[str]:
    flags = []
    if m["black"] > CLIPPED_FRAC:
        flags.append(f"CLIPPED {m['black']*100:.1f}% pure black")
    if m["median"] < DARK_MEDIAN:
        flags.append(f"DARK median={m['median']:.4f}")
    # FLAT only for conditioned renders. A raw Seestar stack of a compact
    # target is flat by nature — M 15 and M 2 are a few arcminutes of cluster
    # on a frame of sky, and they tripped this at 1.45 and 1.49 with nothing
    # wrong. The tonal-collapse failure this looks for happens in the
    # conditioning chain, so that is where the check belongs; firing on raw
    # stacks just teaches you to ignore the output.
    if "_conditioned" in m["path"].name and m["ratio"] < FLAT_RATIO:
        flags.append(f"FLAT p99/median={m['ratio']:.2f}")
    return flags


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("paths", nargs="*", help="specific files (default: photos/*.jpg)")
    ap.add_argument("--since", default=None,
                    help="only files whose name contains a date >= this (YYYY-MM-DD)")
    ap.add_argument("--all", action="store_true", help="print every file, not just flagged")
    a = ap.parse_args()

    if a.paths:
        files = [Path(p) for p in a.paths]
    else:
        files = sorted(p for p in PHOTOS.glob("*.jpg") if not p.name.startswith("."))
        if a.since:
            import re
            keep = []
            for p in files:
                m = re.search(r"(\d{4}-\d{2}-\d{2})", p.name)
                if m and m.group(1) >= a.since:
                    keep.append(p)
            files = keep

    flagged = 0
    for p in files:
        try:
            m = measure(p)
        except Exception as e:
            print(f"  ?  {p.name}: unreadable ({e})")
            flagged += 1
            continue
        fl = verdict(m)
        if fl:
            flagged += 1
            print(f"  !  {p.name}\n       {'; '.join(fl)}")
        elif a.all:
            print(f"  ok {p.name}  median={m['median']:.4f} p99={m['p99']:.4f}")

    print(f"\nchecked {len(files)} file(s), {flagged} flagged")
    if flagged:
        print("A flagged conditioned render usually needs a per-target recipe:")
        print("  python pipeline/target_recipe.py <target> --args")
        print("  python pipeline/pipelines.py <target> --skip-copy <those flags>")
    return 1 if flagged else 0


if __name__ == "__main__":
    raise SystemExit(main())
