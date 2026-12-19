#!/usr/bin/env python3
"""Which variance component does a denoiser actually remove?

Run the same scale decomposition on a file before and after a denoising
step and report the change per component. A denoiser that only touches the
fine band cannot fix mid-scale mottle no matter how hard it is driven, and
knowing which band each tool owns is what lets a mask be built per
component rather than one mask trying to cover all of them.

Compares on LINEAR data where possible: the stretch is nonlinear, so
measuring after it mixes the denoiser's effect with the curve's.

Usage:
  python denoiser_profile.py <before> <after> [--label "GraXpert 0.60"]
"""
from __future__ import annotations
import argparse
from pathlib import Path

import cv2
import numpy as np


def load(path: Path) -> np.ndarray:
    if path.suffix.lower() in (".fits", ".fit"):
        from astropy.io import fits
        d = fits.getdata(str(path)).astype(np.float32)
        if d.ndim == 3:
            d = np.moveaxis(d, 0, -1)[..., ::-1]
        else:
            d = np.dstack([d] * 3)
        return d / (65535.0 if d.max() > 5.0 else 1.0)
    im = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise SystemExit(f"unreadable: {path}")
    return im.astype(np.float32) / 255.0


def components(f: np.ndarray, sky: np.ndarray) -> dict:
    """Amplitude of each variance component, measured over sky pixels only —
    the object's own structure would otherwise swamp the mid and large bands
    and hide what the denoiser did."""
    g = f.mean(axis=2)
    g3 = cv2.GaussianBlur(g, (0, 0), 3)
    g6 = cv2.GaussianBlur(g, (0, 0), 6)
    g60 = cv2.GaussianBlur(g, (0, 0), 60)
    g200 = cv2.GaussianBlur(g, (0, 0), 200)
    hp3 = f - cv2.GaussianBlur(f, (0, 0), 3)

    fine = g - g6
    gx = cv2.Sobel(fine, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(fine, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.boxFilter(gx * gx, -1, (9, 9))
    jyy = cv2.boxFilter(gy * gy, -1, (9, 9))
    jxy = cv2.boxFilter(gx * gy, -1, (9, 9))
    coh = np.sqrt(np.maximum((jxx - jyy) ** 2 + 4 * jxy ** 2, 0)) / \
        np.maximum(jxx + jyy, 1e-12)

    return {
        "pixel <3px": float((g - g3)[sky].std()),
        "fine 3-6px": float((g3 - g6)[sky].std()),
        "mid 6-60px": float((g6 - g60)[sky].std()),
        "large 60-200px": float((g60 - g200)[sky].std()),
        "chroma": float(np.std(hp3, axis=-1)[sky].mean()),
        "anisotropy": float(coh[sky].mean()),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("before", type=Path)
    ap.add_argument("after", type=Path)
    ap.add_argument("--label", default="denoiser")
    a = ap.parse_args()

    b, f = load(a.before), load(a.after)
    if b.shape != f.shape:
        raise SystemExit(f"shape mismatch {b.shape} vs {f.shape}")

    # sky mask from the BEFORE image, used for both, so the two are measured
    # over identical pixels
    gb = b.mean(axis=2)
    blur = cv2.GaussianBlur(gb, (0, 0), 40)
    sky = blur <= np.percentile(blur, 40)

    cb, cf = components(b, sky), components(f, sky)
    print(f"\n{a.label}:  {a.before.name} -> {a.after.name}")
    print(f"(measured over sky pixels only, {100 * sky.mean():.0f}% of frame)\n")
    print(f"{'component':<18}{'before':>12}{'after':>12}{'change':>10}")
    for k in cb:
        ch = 100.0 * (cf[k] / max(cb[k], 1e-15) - 1.0)
        flag = ""
        if ch < -25:
            flag = "   <-- strongly targeted"
        elif ch < -8:
            flag = "   <-- partly targeted"
        elif ch > 8:
            flag = "   <-- INCREASED"
        print(f"{k:<18}{cb[k]:>12.6f}{cf[k]:>12.6f}{ch:>9.1f}%{flag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
