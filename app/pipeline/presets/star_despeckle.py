#!/usr/bin/env python3
"""Remove noise specks from a StarNet star layer, in place.

StarNet classifies a lot of single-pixel noise as "stars"; screening the
star layer back over the denoised starless then re-injects that speckle
(visible as dense grain + rainbow-coloured dots in the sky). Real stars
from the Seestar PSF span >= ~4-5 px at any reasonable threshold, so a
size filter separates them cleanly.

Keeps a connected component if:
  area >= min_area                (real star-sized)
  OR peak >= keep_peak            (bright pixel, never delete)
Everything else is zeroed.

The original layer is preserved next to the input as *_raw.tif.
"""
from __future__ import annotations
import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stars_tif", type=Path)
    ap.add_argument("--min-area", type=int, default=4,
                    help="minimum connected-component area in px to keep")
    ap.add_argument("--threshold", type=float, default=0.015,
                    help="luma floor defining a component")
    ap.add_argument("--keep-peak", type=float, default=0.30,
                    help="components whose peak exceeds this are always kept")
    a = ap.parse_args()

    raw_backup = a.stars_tif.with_name(a.stars_tif.stem + "_raw.tif")
    if not raw_backup.exists():
        shutil.copy(a.stars_tif, raw_backup)

    img = cv2.imread(str(a.stars_tif), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise SystemExit(f"unreadable: {a.stars_tif}")
    orig_dtype = img.dtype
    scale = 65535.0 if img.dtype == np.uint16 else 255.0
    f = img.astype(np.float32) / scale
    luma = f.mean(axis=2) if f.ndim == 3 else f

    mask = (luma > a.threshold).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)

    peaks = np.zeros(n, dtype=np.float32)
    np.maximum.at(peaks, labels.ravel(), luma.ravel())
    areas = stats[:, cv2.CC_STAT_AREA]
    drop = (areas < a.min_area) & (peaks < a.keep_peak)
    drop[0] = False                                    # background label
    kill_mask = drop[labels]

    removed = int(drop.sum())
    kept = int(n - 1 - removed)
    f[kill_mask] = 0.0

    # Sub-threshold noise floor: pixels below `threshold` never join a
    # component, so they'd survive untouched and screen back over the
    # denoised starless as sky grain. Soft ramp (0 at threshold, 1 at
    # 2x threshold) suppresses the floor while keeping star wings.
    ramp = np.clip((luma - a.threshold) / max(a.threshold, 1e-6), 0.0, 1.0)
    f *= ramp[..., None] if f.ndim == 3 else ramp
    out = (np.clip(f, 0, 1) * scale).astype(orig_dtype)
    cv2.imwrite(str(a.stars_tif), out)
    print(f"star_despeckle: kept {kept} components, removed {removed} specks "
          f"({100.0 * kill_mask.mean():.3f}% of pixels zeroed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
