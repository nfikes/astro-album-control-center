#!/usr/bin/env python3
"""Is a half-stack pair a valid Noise2Noise pair? Alignment, scale, and where the noise lives.

  shift     median offset of B's star centroids from A's (matched within 3 px);
            must be < 0.05 px or the network learns to blur. NOT cv2.phaseCorrelate:
            it reports (0, 0.5) px for an image against ITSELF on these frames.
  gain/off  per channel: gain = median flux ratio B/A over matched stars (aperture,
            local sky removed), offset = sky median of B minus gain x sky median of A.
            A straight regression of B on A is dominated by sky noise and returns a
            slope of ~0.4 (regression dilution), so it is not used.
  noise     the difference A-B (B matched to A), as the noise of ONE half, by band, in
            units of its total: the 2-24 px share is the murk the network must learn.

    python tools/n2n/check_pair.py experiments/n2n/pairs/m81/d60_A.fits [...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from scipy.spatial import cKDTree


def load(p: Path) -> np.ndarray:
    d = fits.getdata(str(p)).astype(np.float32)
    return d if d.ndim == 3 else d[None]


def centroids(img: np.ndarray, n: int = 600) -> np.ndarray:
    hp = img - cv2.GaussianBlur(img, (0, 0), 3)
    sm = cv2.GaussianBlur(hp, (0, 0), 1)
    mx = cv2.dilate(sm, np.ones((15, 15), np.uint8))
    ys, xs = np.nonzero((sm == mx) & (sm > np.percentile(sm, 99.9)))
    keep = (ys > 8) & (ys < img.shape[0] - 8) & (xs > 8) & (xs < img.shape[1] - 8)
    ys, xs = ys[keep], xs[keep]
    order = np.argsort(-sm[ys, xs])[:n]
    yy, xx = np.mgrid[-4:5, -4:5]
    out = []
    for y, x in zip(ys[order], xs[order]):
        p = hp[y - 4:y + 5, x - 4:x + 5].clip(0)
        s = p.sum()
        if s > 0:
            out.append((y + (p * yy).sum() / s, x + (p * xx).sum() / s))
    return np.array(out)


def match(A: np.ndarray, B: np.ndarray):
    """(ca, cb) matched centroid arrays on luminance."""
    ca, cb = centroids(A.mean(0)), centroids(B.mean(0))
    dist, idx = cKDTree(cb).query(ca, distance_upper_bound=3)
    ok = np.isfinite(dist)
    return ca[ok], cb[idx[ok]]


def star_flux(img: np.ndarray, cy: float, cx: float, r: int = 5) -> float:
    y, x = int(round(cy)), int(round(cx))
    p = img[y - 3 * r:y + 3 * r + 1, x - 3 * r:x + 3 * r + 1]
    yy, xx = np.mgrid[-3 * r:3 * r + 1, -3 * r:3 * r + 1]
    rr = np.hypot(yy, xx)
    return float((p[rr <= r] - np.median(p[(rr > 2 * r) & (rr <= 3 * r)])).sum())


def gain_offset(A: np.ndarray, B: np.ndarray, ca: np.ndarray):
    """Per channel (gain, offset) such that B ~ gain*A + offset."""
    keep = [(y, x) for y, x in ca if 20 < y < A.shape[1] - 20 and 20 < x < A.shape[2] - 20]
    out = []
    for c in range(A.shape[0]):
        ra = np.array([star_flux(A[c], y, x) for y, x in keep])
        rb = np.array([star_flux(B[c], y, x) for y, x in keep])
        good = (ra > np.percentile(ra, 50)) & (ra > 0)
        g = float(np.median(rb[good] / ra[good]))
        o = float(np.median(B[c]) - g * np.median(A[c]))
        out.append((g, o))
    return out


def main() -> int:
    for a_path in map(Path, sys.argv[1:]):
        b_path = a_path.with_name(a_path.name.replace("_A.", "_B."))
        A, B = load(a_path), load(b_path)
        ca, cb = match(A, B)
        dy, dx = np.median(cb - ca, axis=0)
        go = gain_offset(A, B, ca)
        Bm = np.stack([(B[c] - o) / g for c, (g, o) in enumerate(go)])
        La = A.mean(0)
        D = (A - Bm).mean(0) / np.sqrt(2)                 # the noise of ONE half
        bl = cv2.GaussianBlur(La, (0, 0), 20)
        sky = bl <= np.percentile(bl, 50)
        b1, b12 = cv2.GaussianBlur(D, (0, 0), 1.0), cv2.GaussianBlur(D, (0, 0), 12.0)
        bands = {"<2px": D - b1, "2-24px": b1 - b12, ">24px": b12}
        tot = float(np.sqrt((D[sky] ** 2).mean()))
        sh = {k: float(np.sqrt((v[sky] ** 2).mean())) / tot for k, v in bands.items()}
        lag1 = float(np.corrcoef(D[:, :-1][sky[:, :-1]], D[:, 1:][sky[:, :-1]])[0, 1])
        print(f"{a_path.parent.name}/{a_path.stem[:-2]}: {len(ca)} stars, shift dy {dy:+.3f} dx {dx:+.3f} px | "
              f"gain " + " ".join(f"{g:.3f}" for g, _ in go) + " | half-noise sigma "
              f"{tot:.2e} (sky {float(np.median(La[sky])):.4f}) by band "
              + "  ".join(f"{k} {v:.2f}" for k, v in sh.items()) + f" | lag-1 {lag1:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
