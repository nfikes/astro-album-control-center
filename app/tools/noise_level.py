#!/usr/bin/env python3
"""Sky noise the way the reference photographs are measured (owner 2026-12-01: "I mainly want someone to
look at my image, and not immediately call out the noise").

The yardstick of experiments/n2n/scratch_tools/ref_compare.py: the image is downscaled until its median
star FWHM is STAR_FWHM px (a sharper or more zoomed picture is not penalised), then the sky's band-limited
noise is measured on the sky mask (tools/sky_flatness.masks). 17 APOD reference pictures measure, at
1-2 px: median 0.60, middle half 0.31-0.81, noisiest 1.10 (8-bit units). REF_TARGET is their upper
quartile: a picture there has noise like a published one.

    python tools/noise_level.py image.jpg [more.jpg ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sky_flatness import masks  # noqa: E402

STAR_FWHM = 4.0      # px: every picture is compared at this star size
REF_TARGET = 0.81    # 1-2 px sky noise, the references' upper quartile
REF_MEDIAN = 0.60


def star_fwhm(L: np.ndarray, sky: np.ndarray) -> float:
    """Median FWHM (px) of up to 600 unsaturated stars (experiments/n2n/scratch_tools/look_measure.py)."""
    sig = float(np.std(L[sky] - cv2.GaussianBlur(L, (0, 0), 2)[sky])) if sky.any() else 2.0
    bg = cv2.GaussianBlur(cv2.erode(L, np.ones((9, 9), np.uint8)), (0, 0), 8)
    s = cv2.GaussianBlur(L, (0, 0), 1)
    pk = (s == cv2.dilate(s, np.ones((7, 7), np.uint8))) & (s - bg > max(10 * sig, 12)) & (L < 235)
    ys, xs = np.nonzero(pk)
    h, w = L.shape
    keep = (ys > 12) & (ys < h - 12) & (xs > 12) & (xs < w - 12)
    ys, xs = ys[keep], xs[keep]
    if len(ys) > 600:
        o = np.argsort(-(s - bg)[ys, xs])[:600]
        ys, xs = ys[o], xs[o]
    fw = []
    for y, x in zip(ys, xs):
        win = L[y - 12:y + 13, x - 12:x + 13]
        b = bg[y, x]
        n, lab = cv2.connectedComponents((win > b + (L[y, x] - b) / 2).astype(np.uint8))
        a = int((lab == lab[12, 12]).sum())
        if 1 <= a < 300:
            fw.append(2 * np.sqrt(a / np.pi))
    return float(np.median(fw)) if len(fw) >= 8 else float("nan")


def sky_noise(bgr: np.ndarray) -> float:
    """1-2 px sky noise of a BGR image in 0..255 (float or uint8), at STAR_FWHM px stars."""
    im = bgr.astype(np.float32)
    sky, _ = masks(im)
    f = star_fwhm(im.mean(2), sky)
    if np.isfinite(f) and f > STAR_FWHM * 1.05:
        im = cv2.resize(im, None, fx=STAR_FWHM / f, fy=STAR_FWHM / f, interpolation=cv2.INTER_AREA)
        sky, _ = masks(im)
    if sky.mean() <= 0.03:
        return float("nan")
    L = im.mean(2)
    w = sky.astype(np.float32)
    b1 = cv2.GaussianBlur(L * w, (0, 0), 1) / np.maximum(cv2.GaussianBlur(w, (0, 0), 1), 1e-3)
    b2 = cv2.GaussianBlur(L * w, (0, 0), 2) / np.maximum(cv2.GaussianBlur(w, (0, 0), 2), 1e-3)
    return float(np.sqrt(((b1 - b2)[sky] ** 2).mean()))


if __name__ == "__main__":
    for p in sys.argv[1:]:
        im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
        print(f"{sky_noise(im):6.2f}  {p}")
