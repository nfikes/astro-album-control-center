#!/usr/bin/env python3
"""Scan a folder of Seestar S30 light frames and move any that show a
tree / building / horizon-obstruction contamination into a rejected/
subfolder. Detection is corner-based: trees make one corner significantly
darker than the sky-glow floor.

Usage:
    python3 pipeline/detect_tree_frames.py siril/m81/subs [--dry-run]

Criterion (per frame):
    For each of the 4 corners (25% × 25% patches):
      • measure the fraction of pixels below (median − 2·MAD·σ)
    If ANY corner exceeds 25% dark, the frame is flagged as
    contaminated and moved to rejected_tree/.

Threshold tuned on the M81 subs — the two known-good frames register
<5%, the known-tree frame registers >50%.
"""
from __future__ import annotations
import argparse, shutil, sys
from pathlib import Path

import numpy as np
from astropy.io import fits


CORNER_FRAC = 0.25         # 25% × 25% corner region
DARK_NSIGMA = 2.0          # "dark" = below median − N·MAD·σ
DARK_PCT_LIMIT = 25.0      # >25% dark in any corner → reject


def score_frame(path: Path) -> dict:
    data = fits.getdata(path).astype(np.float32)
    if data.ndim == 3:
        data = data.mean(axis=0)
    h, w = data.shape
    med = float(np.median(data))
    mad_sigma = float(np.median(np.abs(data - med))) * 1.4826
    dark_thresh = med - DARK_NSIGMA * mad_sigma
    ch, cw = int(h * CORNER_FRAC), int(w * CORNER_FRAC)
    corners = {
        "TL": data[:ch,   :cw],
        "TR": data[:ch,   -cw:],
        "BL": data[-ch:,  :cw],
        "BR": data[-ch:,  -cw:],
    }
    pct = {name: float((region < dark_thresh).sum()) / region.size * 100
           for name, region in corners.items()}
    return {"path": path, "med": med, "mad_sigma": mad_sigma, "pct": pct,
            "worst_pct": max(pct.values()), "worst_corner": max(pct, key=pct.get)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    fits_files = sorted(args.folder.glob("*.fit"))
    if not fits_files:
        print(f"No .fit files in {args.folder}", file=sys.stderr)
        sys.exit(1)

    reject_dir = args.folder / "rejected_tree"
    if not args.dry_run:
        reject_dir.mkdir(exist_ok=True)

    kept = 0
    rejected = 0
    for p in fits_files:
        r = score_frame(p)
        tag = "REJECT" if r["worst_pct"] > DARK_PCT_LIMIT else "keep  "
        print(f"  {tag}  {p.name}  worst={r['worst_corner']} {r['worst_pct']:5.1f}%  (all {' '.join(f'{k}:{v:.0f}%' for k,v in r['pct'].items())})")
        if r["worst_pct"] > DARK_PCT_LIMIT:
            rejected += 1
            if not args.dry_run:
                shutil.move(str(p), str(reject_dir / p.name))
        else:
            kept += 1

    print(f"\nTotal: {len(fits_files)}   Kept: {kept}   Rejected: {rejected}")
    if not args.dry_run and rejected:
        print(f"Rejected frames → {reject_dir}")


if __name__ == "__main__":
    main()
