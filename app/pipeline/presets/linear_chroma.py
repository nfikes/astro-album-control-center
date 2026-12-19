#!/usr/bin/env python3
"""Smooth COLOUR ONLY on linear data, before the stretch. Luma untouched.

Why this exists, and why it is before the stretch instead of after:
the autostretch raises the sky level 21x, luminance noise 520x, and
pixel-scale CHROMA noise **8,559x** (measured, experiments/
PIPELINE_AUDIT.md round 8). Chroma blows up far harder than luminance
because at a sky level of ~0.003 a tiny absolute disagreement between R,
G and B is an enormous *relative* one, and that is what the stretch
amplifies. The result is the rainbow speckle.

Fixing it here is essentially free. Level-matched measurement, sky
pixel-scale noise after an identical stretch:

    sigma   chroma_hp   luma_hp
    0        2.89       0.02802
    3        0.74       0.02857
    6        0.26       0.02858

Colour carries no real detail at pixel scale in a galaxy field, so 11x
less chroma noise costs nothing in luminance structure. Doing it after
the stretch instead requires a 31px median + a guided sigma-40 blur + a
sigma-25 Gaussian + a sky desaturation, and STILL cannot win, because by
then the speckle is coherent and those filters merge it into filaments
rather than removing it.

Implemented as a smoothed per-channel ratio against luma, NOT via Lab: a
Lab round-trip at these levels loses precision and shifts the median,
which silently darkens the sky and fakes an improvement (dark pixels
carry little chroma). Here luma is re-imposed exactly.

Usage:
  python linear_chroma.py <linear.fits> [--sigma 4.0]
"""
from __future__ import annotations
import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits as pyfits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("fits_path", type=Path)
    ap.add_argument("--sigma", type=float, default=4.0,
                    help="chroma blur sigma in px (0 = skip)")
    a = ap.parse_args()
    if a.sigma <= 0:
        print("linear_chroma: sigma 0 — skipped")
        return 0

    # Idempotency: re-runs must smooth the pristine original, not an
    # already-smoothed copy from a previous run.
    backup = a.fits_path.with_name(a.fits_path.stem + "_prechroma.fits")
    if backup.exists() and backup.stat().st_mtime >= a.fits_path.stat().st_mtime:
        shutil.copy(backup, a.fits_path)
    else:
        shutil.copy(a.fits_path, backup)

    with pyfits.open(str(a.fits_path)) as h:
        orig_dtype = h[0].data.dtype
        data = h[0].data.astype(np.float32)
        header = h[0].header
    if data.ndim != 3:
        print("linear_chroma: mono image — nothing to do")
        return 0

    scale = 65535.0 if data.max() > 5.0 else 1.0
    f = np.moveaxis(data / scale, 0, -1)            # C,H,W -> H,W,C

    y = f.mean(axis=2, keepdims=True)
    ratio = f / np.maximum(y, 1e-8)
    ratio = cv2.GaussianBlur(ratio, (0, 0), a.sigma)
    out = np.clip(ratio * y, 0.0, None)             # luma preserved exactly

    before = float(np.std(f - cv2.GaussianBlur(f, (0, 0), 3), axis=-1).mean())
    after = float(np.std(out - cv2.GaussianBlur(out, (0, 0), 3), axis=-1).mean())
    print(f"  channel disagreement {before:.6f} -> {after:.6f} "
          f"({before / max(after, 1e-12):.1f}x less)")

    result = np.moveaxis(out, -1, 0) * scale
    if np.issubdtype(orig_dtype, np.integer):
        result = np.clip(result, 0, np.iinfo(orig_dtype).max)
    pyfits.writeto(str(a.fits_path), result.astype(orig_dtype), header,
                   overwrite=True)
    print(f"linear_chroma → {a.fits_path.name} (sigma {a.sigma})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
