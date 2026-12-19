#!/usr/bin/env python3
"""Separate the image's variance into its distinct components.

A 5x5 kernel measures ONE thing: pixel-to-pixel scatter. But "noise" in a
stacked astro image is several unrelated phenomena living at different
scales, and a mask built to balance one is blind to the others. That is
why a region can look noisy while the fine-scale sigma map calls it clean.

The components, and what each physically is:

  fine    <6 px    photon + read noise. Uncorrelated between pixels.
                   Falls as sqrt(N) with more subs.
  mid     6-60 px  mottle / blotchiness. Comes from residual per-sub
                   gradients, imperfect background extraction, and
                   denoiser residue. Does NOT average away with more subs
                   if it is systematic, and it is the component the eye
                   most readily reads as "dirty".
  large   >60 px   gradients: light pollution, vignetting, amp glow,
                   sky gradient. Structural, not random.
  chroma           per-channel disagreement. Independent of luminance
                   noise, and much more visible per unit amplitude.
  aniso            directional coherence of the fine band. Photon noise is
                   isotropic (~0.35-0.42); worms, walking noise and
                   streaks are directional and push this up.

Each is written out as a map so the region you can see can be matched to
the component that explains it.

Usage:
  python variance_types.py <image> [--out <dir>] [--grid 8]
"""
from __future__ import annotations
import argparse
from pathlib import Path

import cv2
import numpy as np


def load(path: Path):
    if path.suffix.lower() in (".fits", ".fit"):
        from astropy.io import fits
        d = fits.getdata(str(path)).astype(np.float32)
        if d.ndim == 3:
            d = np.moveaxis(d, 0, -1)[..., ::-1]
        else:
            d = np.dstack([d] * 3)
        if d.max() > 5:
            d /= 65535.0
        return np.clip(d, 0, 1)
    im = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise SystemExit(f"unreadable: {path}")
    return im.astype(np.float32) / 255.0


def local_rms(x: np.ndarray, win: int) -> np.ndarray:
    """RMS amplitude of `x` in a local window — a spatial map, not a scalar."""
    mu = cv2.boxFilter(x, -1, (win, win))
    mu2 = cv2.boxFilter(x * x, -1, (win, win))
    return np.sqrt(np.maximum(mu2 - mu * mu, 0.0))


def norm_png(m: np.ndarray, lo_pct=1.0, hi_pct=99.0) -> np.ndarray:
    lo, hi = np.percentile(m, lo_pct), np.percentile(m, hi_pct)
    return (np.clip((m - lo) / max(hi - lo, 1e-12), 0, 1) * 255).astype(np.uint8)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--win", type=int, default=33,
                    help="window for the local RMS maps")
    ap.add_argument("--grid", type=int, default=6,
                    help="report a grid of this many rows/cols so a region "
                         "can be located by eye")
    a = ap.parse_args()

    f = load(a.image)
    g = f.mean(axis=2)
    H, W = g.shape

    # scale separation
    g6 = cv2.GaussianBlur(g, (0, 0), 6)
    g60 = cv2.GaussianBlur(g, (0, 0), 60)
    fine, mid = g - g6, g6 - g60
    large = g60 - cv2.GaussianBlur(g, (0, 0), 200)

    # chroma: per-channel disagreement after removing luminance
    hp3 = f - cv2.GaussianBlur(f, (0, 0), 3)
    chroma = np.std(hp3, axis=-1)

    # anisotropy of the fine band via the structure tensor
    gx = cv2.Sobel(fine, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(fine, cv2.CV_32F, 0, 1, ksize=3)
    jxx = cv2.boxFilter(gx * gx, -1, (9, 9))
    jyy = cv2.boxFilter(gy * gy, -1, (9, 9))
    jxy = cv2.boxFilter(gx * gy, -1, (9, 9))
    aniso = np.sqrt(np.maximum((jxx - jyy) ** 2 + 4 * jxy ** 2, 0)) / \
        np.maximum(jxx + jyy, 1e-12)

    maps = {
        "fine_lt6px": local_rms(fine, a.win),
        "mid_6to60px": local_rms(mid, a.win),
        "large_gt60px": local_rms(large, a.win),
        "chroma": cv2.boxFilter(chroma, -1, (a.win, a.win)),
        "aniso": cv2.boxFilter(aniso, -1, (a.win, a.win)),
    }

    print(f"{a.image.name}  {W}x{H}\n")
    print(f"{'component':<16}{'median':>11}{'p95':>11}{'max/med':>10}"
          f"{'spread':>9}")
    for k, m in maps.items():
        med = float(np.median(m))
        p95 = float(np.percentile(m, 95))
        p05 = float(np.percentile(m, 5))
        print(f"{k:<16}{med:>11.5f}{p95:>11.5f}"
              f"{p95 / max(med, 1e-12):>10.2f}{p95 / max(p05, 1e-12):>9.2f}x")

    # Grid report: which cell is worst for each component. Lets a region seen
    # by eye be matched to the component that explains it.
    print(f"\nworst {a.grid}x{a.grid} cell per component "
          f"(row 1 = top, col 1 = left):")
    for k, m in maps.items():
        ch, cw = H // a.grid, W // a.grid
        cells = np.array([[m[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw].mean()
                           for c in range(a.grid)] for r in range(a.grid)])
        r, c = np.unravel_index(int(np.argmax(cells)), cells.shape)
        rel = cells[r, c] / max(float(np.median(cells)), 1e-12)
        print(f"  {k:<16} row {r + 1}, col {c + 1}   "
              f"{rel:.2f}x the median cell")

    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        for k, m in maps.items():
            cv2.imwrite(str(a.out / f"VAR_{k}.png"), norm_png(m))
        print(f"\nmaps -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
