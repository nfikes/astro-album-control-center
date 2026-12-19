#!/usr/bin/env python3
"""StarNet's leftover specks out of the STARLESS layer, before it is lifted.

    python despeckle.py <in.fits> <out.fits> [--k 4]

Owner 2026-11-29 (dim subjects): the lift on the starless layer turned its leftovers into fake stars
(IC 1848) and a faint galaxy's knots into "a cluster of stars" (NGC 7793, NGC 6822). A speck is a
pixel standing more than k x the layer's own fine noise above the 5-px median around it; it is set to
that median. Only upward outliers, only that small: the nebula's own structure (wider than 5 px, or
not that far above its surroundings) is untouched.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--k", type=float, default=4.0)
    a = ap.parse_args()
    with fits.open(str(a.src)) as h:
        d = h[0].data.astype(np.float32)
        hdr = h[0].header.copy()
    planes = d if d.ndim == 3 else d[None]
    n = 0
    out = []
    for c in planes:
        m = cv2.medianBlur(np.ascontiguousarray(c), 5)
        hp = c - m
        s = 1.4826 * float(np.median(np.abs(hp - np.median(hp)))) or 1e-9
        sp = hp > a.k * s
        n += int(sp.sum())
        out.append(np.where(sp, m, c))
    res = np.stack(out) if d.ndim == 3 else out[0]
    fits.writeto(str(a.out), res.astype(np.float32), hdr, overwrite=True)
    print(f"  despeckle: {n} speck pixel(s) set to their 5-px median (> {a.k:g}x the layer's fine noise)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
