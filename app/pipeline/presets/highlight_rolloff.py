#!/usr/bin/env python3
"""Nothing the camera did not clip reaches white: a soft shoulder on brightness at the very end.

    python highlight_rolloff.py <in.fits> <out_stem> [--knee 0.85] [--top 0.96] [--jpg final.jpg]

Owner 2026-11-29 (M 63's core "way too blown out"; "it might be good to measure the core and see if the
pixels are clipping"): measured, M 63's core peaks at ~32% of the sensor's ceiling in the master -- NOT
clipped -- yet the finished photo had 23-63 pixels at 255 and a flat L ~76 plateau: the stretch did it.
Above `knee`, luminance Y is eased so 1.0 lands on `top` (a smooth curve with slope 1 at the knee, no
kink), the colour ratios kept; below the knee nothing changes. Bright cores keep gradation instead of a
white disc; a truly saturated star core lands at `top` (indistinguishable from white).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits


def rolloff(bgr: np.ndarray, knee: float = 0.85, top: float = 0.96) -> tuple[np.ndarray, int]:
    Y = (0.0722 * bgr[..., 0] + 0.7152 * bgr[..., 1] + 0.2126 * bgr[..., 2]).astype(np.float32)
    m = np.maximum(bgr.max(axis=2), Y)                 # the brightest channel decides how near white
    x = np.clip((m - knee) / (1 - knee), 0, None)      # 0 at the knee, 1 at white
    # y(x) = a x / (1 + b x): slope 1 at 0 (no kink at the knee), y(1) = (top - knee) / (1 - knee)
    r = (top - knee) / (1 - knee)
    b = 1.0 / r - 1.0
    y = x / (1 + b * x)
    m2 = np.where(m > knee, knee + y * (1 - knee), m)
    out = bgr * (m2 / np.maximum(m, 1e-6))[..., None]
    return np.clip(out, 0, 1).astype(np.float32), int((m >= 0.995).sum())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--knee", type=float, default=0.85)
    ap.add_argument("--top", type=float, default=0.96)
    ap.add_argument("--jpg", type=Path, default=None)
    ap.add_argument("--stars", type=Path, default=None,
                    help="the StarNet star layer: stars keep their brightness (owner: stars brighter, not capped)")
    a = ap.parse_args()
    d = fits.getdata(str(a.src)).astype(np.float32)
    d = d / 65535.0 if d.max() > 5 else d
    bgr = np.clip(np.moveaxis(d, 0, -1)[::-1][..., ::-1], 0, 1)
    out, n_white = rolloff(bgr, a.knee, a.top)
    if a.stars is not None and a.stars.exists():
        s = fits.getdata(str(a.stars)).astype(np.float32)
        s = s / 65535.0 if s.max() > 5 else s
        Ls = (s.mean(axis=0) if s.ndim == 3 else s)[::-1]
        if Ls.shape != out.shape[:2]:
            Ls = cv2.resize(Ls, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_AREA)
        t = np.clip((Ls - 0.04) / 0.16, 0, 1)
        w = cv2.GaussianBlur(cv2.dilate(t * t * (3 - 2 * t), np.ones((3, 3), np.uint8)), (0, 0), 1.5)
        out = (out + w[..., None] * (bgr - out)).astype(np.float32)
    fits.writeto(str(a.out.with_suffix(".fits")), np.moveaxis(out[::-1][..., ::-1], -1, 0).astype(np.float32),
                 overwrite=True)
    if a.jpg:
        cv2.imwrite(str(a.jpg), (out * 255 + 0.5).astype(np.uint8), ([cv2.IMWRITE_JPEG_QUALITY, 95] if str(a.jpg).lower().endswith(('.jpg', '.jpeg')) else []))
    print(f"  highlight rolloff: above {a.knee:g} eased so white lands at {a.top:g}; {n_white} px were at white")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
