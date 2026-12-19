#!/usr/bin/env python3
"""Clipped star cores made white, on the LINEAR colour-calibrated frame (in place).

    python clip_repair.py <pcc.fits>

Owner 2026-11-29 (album review, 20 photos): "green sky around ... stars", "Is this cluster really that
green?", bright stars rendered green. Measured on NGC 7789: the channels saturate at DIFFERENT levels
in the master (green tops out at 0.83, red and blue at ~1.0), so a saturated core keeps a false colour,
the colour calibration turns it green, the colour smoothing spreads it 14-24 px out, and the star
colour limit later whitens only the core -- leaving a green ring (a* -13) round every bright star.

A channel counts as clipped when several stars' peaks bunch up under its maximum (>= MIN_PEAKS
peaks within 10% of it): stars do not share a brightness, a ceiling makes them. (A stack averages
the clipped values, so there is no exact flat top to find; every album master shows the bunching,
e.g. NGC 7789 G: 16 peaks within 10% of 0.825, R: 17 of 1.000.) One bright core alone (a
galaxy's) is not a bunch and keeps its colour. Where a pixel reaches its clipped channels' ceiling, its colour is
unknown, so it is set toward neutral at its brightest channel's level, by a smooth weight on how far
up the ceiling it is (no masks, no hard edge): w = smoothstep((v / ceiling - 0.85) / 0.13).
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits

MIN_PEAKS = 4
LO, SPAN = 0.85, 0.13


def repair(d: np.ndarray) -> tuple[np.ndarray, str]:
    """d: C x H x W linear. Returns the repaired frame and a one-line note."""
    if d.ndim != 3 or d.shape[0] < 3:
        return d, "not a colour frame: untouched"
    s = np.zeros(d.shape[1:], np.float32)
    clipped = []
    for c in range(3):
        top = float(d[c].max())
        if top <= 0:
            continue
        x = d[c]
        pk = (x == cv2.dilate(x, np.ones((9, 9), np.uint8))) & (x >= 0.9 * top)
        pile = int(pk.sum())
        if pile >= MIN_PEAKS:
            clipped.append((c, top, pile))
            s = np.maximum(s, d[c] / top)
    if not clipped:
        return d, "no channel clipped (no pile-up at any channel's top): untouched"
    t = np.clip((s - LO) / SPAN, 0, 1)
    w = t * t * (3 - 2 * t)
    n = d.max(axis=0)                                  # the neutral level: the pixel's brightest channel
    out = (d + w[None] * (n[None] - d)).astype(np.float32)
    touched = int((w > 0.01).sum())
    names = "RGB"
    return out, ("clipped channels " + ", ".join(f"{names[c]} at {top:.3f} ({pile} star peaks within 10%)" for c, top, pile in clipped)
                 + f"; {touched} px set toward white ({100 * touched / w.size:.3f}% of the frame)")


def main() -> int:
    p = Path(sys.argv[1])
    with fits.open(str(p)) as h:
        d = h[0].data.astype(np.float32)
        hdr = h[0].header.copy()
    out, said = repair(d)
    if out is not d:
        fits.writeto(str(p), out, hdr, overwrite=True)
    print(f"  clip repair: {said}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
