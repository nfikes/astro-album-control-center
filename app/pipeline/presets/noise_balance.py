#!/usr/bin/env python3
"""Measure noise vs brightness with a 5x5 kernel, then build a mask that
BALANCES the noise instead of merely suppressing it.

The idea (user's): brighter regions are brighter because more photons
landed, so they already carry less relative noise. A denoise mask should
therefore apply exactly enough smoothing at each brightness that what
remains is EVEN across the frame. Get that right and no transition can be
visible — not because the mask is soft, but because there is nothing on
either side of it to tell apart.

Measurement: a 5x5 sliding window gives local mean and local sigma at every
pixel, computed as sqrt(E[x^2] - E[x]^2) via box filters, so it is exact
and runs in one pass rather than looping. Windows containing stars are
rejected — a star is signal, and letting one into the sample inflates sigma
for that brightness bin and would tell us to over-smooth there.

Derivation of the mask: blending `out = (1-w)*orig + w*smooth`, and taking
the smoothed copy to be effectively noise-free in the fine band, gives

    sigma_out(b) ~= sigma(b) * (1 - w(b))

so holding sigma_out at a constant C requires

    w(b) = 1 - C / sigma(b)

which is high where the image is noisy and falls to zero where sigma
reaches C. C is set from the target range: the quietest measured bin gets
`floor`, the noisiest gets `ceil`. `--shift` then slides the whole curve up
or down for taste without changing its shape.

Usage:
  python noise_balance.py <image> [--floor 0.2] [--ceil 0.8] [--shift 0.0]
                          [--out mask.png] [--csv curve.csv]
"""
from __future__ import annotations
import argparse
from pathlib import Path

import cv2
import numpy as np


def load_luma(path: Path) -> np.ndarray:
    if path.suffix.lower() in (".fits", ".fit"):
        from astropy.io import fits
        d = fits.getdata(str(path)).astype(np.float32)
        if d.ndim == 3:
            d = d.mean(axis=0)
        return d / (65535.0 if d.max() > 5.0 else 1.0)
    im = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise SystemExit(f"unreadable: {path}")
    return im.astype(np.float32).mean(axis=2) / 255.0


def local_stats(g: np.ndarray, k: int = 5):
    """Local mean and sigma in a k x k window, at every pixel."""
    mu = cv2.boxFilter(g, -1, (k, k), normalize=True)
    mu2 = cv2.boxFilter(g * g, -1, (k, k), normalize=True)
    var = np.maximum(mu2 - mu * mu, 0.0)
    return mu, np.sqrt(var)


def star_reject(g: np.ndarray, k: int = 5) -> np.ndarray:
    """True where a window is clean enough to sample.

    A star inside the window is signal, not noise; including it inflates
    sigma for that brightness and would drive the mask to over-smooth.
    Detected as a strong positive local outlier, then dilated so the whole
    window around each star is excluded, not just its peak.
    """
    hp = g - cv2.GaussianBlur(g, (0, 0), 3)
    mad = 1.4826 * float(np.median(np.abs(hp - np.median(hp))))
    stars = (hp > 4.0 * max(mad, 1e-9)).astype(np.uint8)
    grown = cv2.dilate(stars, np.ones((k * 3, k * 3), np.uint8))
    return grown == 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path)
    ap.add_argument("--kernel", type=int, default=5)
    ap.add_argument("--bins", type=int, default=24)
    ap.add_argument("--floor", type=float, default=0.2)
    ap.add_argument("--ceil", type=float, default=0.8)
    ap.add_argument("--shift", type=float, default=0.0,
                    help="slide the whole curve up (+) or down (-)")
    ap.add_argument("--mask-blur", type=float, default=40.0,
                    help="blur on the brightness used to LOOK UP the curve; "
                         "the curve itself is measured on unblurred data")
    ap.add_argument("--from-sigma", action="store_true",
                    help="build the mask from the measured sigma MAP rather "
                         "than from the brightness curve. Sees noise that "
                         "brightness cannot predict — e.g. thin stack "
                         "coverage at the frame edges")
    ap.add_argument("--sigma-blur", type=float, default=60.0,
                    help="smoothing on the sigma map; it is itself a noisy "
                         "estimate and needs averaging before use")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--csv", type=Path, default=None)
    a = ap.parse_args()

    g = load_luma(a.image)
    mu, sig = local_stats(g, a.kernel)
    ok = star_reject(g, a.kernel)
    print(f"{a.image.name}: {g.shape[1]}x{g.shape[0]}, "
          f"{100 * float(ok.mean()):.1f}% of windows star-free\n")

    # Bin by brightness and take the MEDIAN sigma per bin — robust to the
    # few contaminated windows the star rejection misses.
    lo, hi = np.percentile(mu[ok], 0.5), np.percentile(mu[ok], 99.5)
    edges = np.linspace(lo, hi, a.bins + 1)
    centres, sigmas, counts = [], [], []
    idx = np.digitize(mu[ok], edges) - 1
    s_ok = sig[ok]
    for b in range(a.bins):
        sel = idx == b
        n = int(sel.sum())
        if n < 500:
            continue
        centres.append(0.5 * (edges[b] + edges[b + 1]))
        sigmas.append(float(np.median(s_ok[sel])))
        counts.append(n)
    centres = np.array(centres)
    sigmas = np.array(sigmas)

    print(f"{'brightness':>11}{'sigma':>10}{'rel sigma':>11}{'n px':>12}")
    for c, s, n in zip(centres, sigmas, counts):
        print(f"{c:>11.4f}{s:>10.5f}{s / max(c, 1e-9):>11.3f}{n:>12,}")

    if a.csv:
        a.csv.write_text("brightness,sigma,n\n" + "".join(
            f"{c:.6f},{s:.6f},{n}\n" for c, s, n in zip(centres, sigmas, counts)),
            encoding="utf-8")
        print(f"\ncurve -> {a.csv}")

    # w(b) = 1 - C/sigma(b), normalised so the quietest bin lands on `floor`
    # and the noisiest on `ceil`.
    smin, smax = float(sigmas.min()), float(sigmas.max())
    print(f"\nsigma ranges {smin:.5f} (quietest) .. {smax:.5f} (noisiest)"
          f"  = {smax / max(smin, 1e-12):.2f}x")
    if smax / max(smin, 1e-12) < 1.05:
        print("  ! noise is already flat across brightness — a balancing "
              "mask has almost nothing to do here")
    w_raw = 1.0 - (smin / np.maximum(sigmas, 1e-12))     # 0 at quietest
    w_raw /= max(float(w_raw.max()), 1e-12)              # -> 0..1
    w_curve = np.clip(a.floor + (a.ceil - a.floor) * w_raw + a.shift, 0.0, 1.0)

    print(f"\n{'brightness':>11}{'mask w':>9}")
    for c, w in zip(centres, w_curve):
        bar = "#" * int(round(w * 40))
        print(f"{c:>11.4f}{w:>9.3f}  {bar}")

    if a.out:
        if a.from_sigma:
            # Drive the mask from the MEASURED sigma map rather than from
            # brightness. Brightness is only a proxy for noise, and it is
            # blind wherever the two disagree — e.g. a patch of sky covered
            # by fewer subs (field rotation thins the edges of an alt-az
            # stack) is noisier than its brightness predicts, so a
            # brightness mask leaves it under-treated. Measuring sigma
            # directly sees it.
            #
            # Star windows are excluded and filled by a WEIGHTED blur, so
            # rejected pixels are interpolated from their neighbours instead
            # of punching holes into the mask.
            wgt = ok.astype(np.float32)
            num = cv2.GaussianBlur(sig * wgt, (0, 0), a.sigma_blur)
            den = cv2.GaussianBlur(wgt, (0, 0), a.sigma_blur)
            s_map = num / np.maximum(den, 1e-6)
            s_lo = float(np.percentile(s_map, 2))
            s_hi = float(np.percentile(s_map, 98))
            t = np.clip((s_map - s_lo) / max(s_hi - s_lo, 1e-9), 0.0, 1.0)
            t = t * t * (3.0 - 2.0 * t)               # smoothstep
            mask = np.clip(a.floor + (a.ceil - a.floor) * t + a.shift, 0, 1)
            print(f"\nsigma map: {s_lo:.5f} .. {s_hi:.5f} "
                  f"({s_hi / max(s_lo, 1e-12):.2f}x across the FRAME, "
                  f"blur {a.sigma_blur})")
        else:
            # Look the curve up per pixel. Brightness is blurred first so the
            # lookup is driven by the region a pixel is in, not by its own
            # noise — otherwise the mask would be modulated by the very thing
            # it is meant to balance.
            b = (cv2.GaussianBlur(g, (0, 0), a.mask_blur)
                 if a.mask_blur > 0 else g)
            mask = np.interp(b, centres, w_curve,
                             left=float(w_curve[0]), right=float(w_curve[-1]))
        a.out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(a.out),
                    (np.clip(mask, 0, 1) * 255).astype(np.uint8))
        print(f"\nmask -> {a.out}   "
              f"(range {mask.min():.3f}..{mask.max():.3f}, "
              f"mean {mask.mean():.3f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
