#!/usr/bin/env python3
"""Star reduction on StarNet's star layer (docs/LOOK_PLAN.md phase 1, owner 2026-11-25).

Measured against 17 well-known astrophotographers' pictures of our targets, our stars are
twice the size: median FWHM 0.28% of the frame width against 0.14% (nebulae 0.10%,
galaxies 0.14%). Our Seestar S30 Pro (160 mm, 3.7"/px) makes big stars; the references reduce them.

How. Each star's profile is narrowed around its OWN peak, brightness only, so nothing
else in the photo changes (the starless layer, nebula and galaxy are never touched):

    P      = local peak of the star layer's brightness (grey dilation over ~1 FWHM)
    factor = (L / P) ** (gamma - 1)            in [0, 1], never above 1
    stars' = stars * factor                    same factor on R, G, B: colour kept

The peak pixel keeps factor 1, so no star is deleted and no core is flattened; the wings
fall faster, so the half-maximum radius shrinks by sqrt(gamma) for a Gaussian star. No
value is ever raised or pushed below the layer's floor, so the stage cannot draw a dark
ring by itself (the evaluation still checks rings on the finished frame, because a smaller
star uncovers whatever the starless layer holds under it).

gamma is CHOSEN BY MEASUREMENT per frame: the layer's median star FWHM is measured, and
gamma = (FWHM_now / FWHM_target)^2, clamped to [1, --max-gamma]. A frame whose stars are
already at or under the target is left alone.

    python star_reduce.py stars.fits stars_reduced.fits --target-pct 0.18
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits


MIN_KEPT = 0.95   # share of the layer's stars that must stay detected


def star_fwhm(L: np.ndarray) -> tuple[float, int, float]:
    """(median FWHM px, star count, detection threshold) on a star layer's brightness."""
    lit = L[L > 0]
    if lit.size < 100:
        return float("nan"), 0, 0.0
    med = float(np.median(lit))
    mad = float(np.median(np.abs(lit - med))) * 1.4826
    thr = med + 8 * max(mad, 1e-6)
    s = cv2.GaussianBlur(L, (0, 0), 1)
    pk = (s == cv2.dilate(s, np.ones((7, 7), np.uint8))) & (s > thr) & (L < 0.98 * L.max())
    ys, xs = np.nonzero(pk)
    h, w = L.shape
    keep = (ys > 12) & (ys < h - 12) & (xs > 12) & (xs < w - 12)
    ys, xs = ys[keep], xs[keep]
    count = len(ys)
    if count > 800:
        o = np.argsort(-s[ys, xs])[:800]
        ys, xs = ys[o], xs[o]
    fw = []
    for y, x in zip(ys, xs):
        win = L[y - 12:y + 13, x - 12:x + 13]
        _, lab = cv2.connectedComponents((win > L[y, x] / 2).astype(np.uint8))
        a = int((lab == lab[12, 12]).sum())
        if 1 <= a < 300:
            fw.append(2 * np.sqrt(a / np.pi))
    return (float(np.median(fw)) if len(fw) >= 8 else float("nan")), count, thr


def reduce_layer(d: np.ndarray, gamma: float, fwhm: float, thr: float) -> np.ndarray:
    """d: (3, H, W) star layer in its own units; returns the narrowed layer.

    Only STARS are narrowed: where the local peak P is under the detection threshold
    (StarNet's faint carpet) the layer is left exactly as it was. Dimming the carpet too
    made the finisher's sky level re-centre and lift the whole photo by ~1 level
    (M 27, M 31, 2026-11-25); with the carpet untouched only the stars change."""
    L = np.clip(d.mean(axis=0), 0, None).astype(np.float32)
    r = max(1, int(np.ceil(fwhm)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    P = cv2.dilate(L, k)
    ratio = np.where(P > 0, L / np.maximum(P, 1e-12), 0.0)
    factor = np.clip(ratio, 0, 1) ** (gamma - 1.0)
    star = np.clip((P - thr) / max(thr, 1e-12), 0, 1)       # 0 on the carpet, 1 on a star
    factor = 1.0 - star * (1.0 - factor)
    return (d * factor[None]).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stars", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--target-pct", type=float, default=0.18,
                    help="target median star FWHM, %% of the frame width")
    ap.add_argument("--max-gamma", type=float, default=4.0,
                    help="cap: 4 halves a Gaussian star's FWHM")
    a = ap.parse_args()
    hdul = fits.open(str(a.stars))
    d = hdul[0].data.astype(np.float32)
    if d.ndim == 2:
        d = d[None]
    L = np.clip(d.mean(axis=0), 0, None)
    w = L.shape[1]
    fw0, n0, thr = star_fwhm(L)
    target = a.target_pct / 100.0 * w
    if not np.isfinite(fw0) or fw0 <= target:
        gamma = 1.0
    else:
        gamma = float(min(a.max_gamma, (fw0 / target) ** 2))
    # Faint stars must survive: every star found before must still stand above the same
    # threshold afterwards. In dense Milky Way fields a strong gamma let faint stars fall
    # under it (NGC 6960 61%, IC 1287 71%, M 8 82% in the layer; 83-94% kept at >= 70% of
    # their height in the finished photo, 2026-11-25), so gamma backs off until >= MIN_KEPT.
    s0 = cv2.GaussianBlur(L, (0, 0), 1)
    pk = (s0 == cv2.dilate(s0, np.ones((7, 7), np.uint8))) & (s0 > thr)
    g_asked = gamma
    while True:
        out = reduce_layer(d, gamma, fw0, thr) if gamma > 1.0 else d
        L1 = np.clip(out.mean(axis=0), 0, None)
        kept = float((cv2.GaussianBlur(L1, (0, 0), 1)[pk] > thr * 0.999).mean()) if pk.any() else 1.0
        if kept >= MIN_KEPT or gamma <= 1.0:
            break
        gamma = max(1.0, 1.0 + (gamma - 1.0) * 0.8)
        if gamma < 1.05:
            gamma = 1.0
    fw1, _, _ = star_fwhm(L1)
    fits.PrimaryHDU(out if hdul[0].data.ndim == 3 else out[0], header=hdul[0].header).writeto(
        str(a.output), overwrite=True, output_verify="fix")
    print(f"[star_reduce] FWHM {fw0:.2f} px ({100 * fw0 / w:.3f}% of width) -> {fw1:.2f} px "
          f"({100 * fw1 / w:.3f}%), target {a.target_pct:.3f}%: gamma {gamma:.2f}"
          f"{f' (backed off from {g_asked:.2f} to keep faint stars)' if gamma < g_asked else ''}; "
          f"{n0} stars, {100 * kept:.1f}% still detected", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
