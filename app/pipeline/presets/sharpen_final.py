#!/usr/bin/env python3
"""Stage 9 of the protected galaxy chain: a small, print-safe sharpen on luminance only.

    python sharpen_final.py <in.fits> <out_stem> --amount 0.6 --sigma 3 [--jpg final.jpg]

Unsharp mask on CIELAB L (L + amount * (L - blur(L, sigma))), weighted by where the galaxy
is (a smoothstep of the 40-px brightness fraction between --sky-f, so the sky's grain is
never touched) and held off every star (DoG peaks above 4 MAD, dilated 9 px and feathered),
so no star gains a ring. Measured on the M 31 print (2026-10-25): on an AI-denoised frame a
1.5-px radius changes nothing (the finest real detail is a 3-px blur); 3 px at 0.6 lifts the
4-8 px lane band 12% with star FWHM, companions and sky unchanged. Writes <out_stem>.fits
and, with --jpg, the JPEG.
"""
from __future__ import annotations
import argparse
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits


def load_bgr(p: Path) -> np.ndarray:
    d = fits.getdata(str(p)).astype(np.float32)
    d = d / 65535.0 if d.max() > 5 else d
    return np.clip(np.moveaxis(d, 0, -1)[::-1][..., ::-1], 0, 1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path, help="output stem (.fits is added)")
    ap.add_argument("--amount", type=float, default=0.6)
    ap.add_argument("--sigma", type=float, default=3.0)
    ap.add_argument("--sigma-lo", type=float, default=0.0,
                    help="> 0: sharpen only the band between this and --sigma (leaves the finest grain alone); 0 = unsharp mask")
    ap.add_argument("--noise-gate", type=float, default=2.5,
                    help="sharpen only what stands above this many times the local grain (0 = the old, ungated sharpen)")
    ap.add_argument("--sky-f", type=float, nargs=2, default=(0.004, 0.02), metavar=("F0", "F1"))
    ap.add_argument("--jpg", type=Path, default=None)
    a = ap.parse_args()

    bgr = load_bgr(a.src)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab)
    L = lab[..., 0]
    g = 0.2126 * bgr[..., 2] + 0.7152 * bgr[..., 1] + 0.0722 * bgr[..., 0]
    bb = cv2.GaussianBlur(g, (0, 0), 40)
    sky = float(np.median(bb[bb <= np.percentile(bb, 40)]))
    cy, cx = np.unravel_index(int(np.argmax(bb)), bb.shape)
    f = (bb - sky) / max(float(bb[cy, cx]) - sky, 1e-6)
    f0, f1 = a.sky_f
    t = np.clip((f - f0) / max(f1 - f0, 1e-6), 0, 1)
    # a detection, not a fraction: on a faint target the sky's 40-px noise
    # crosses the fraction and sky patches were sharpened into blotches (M 63)
    sig_bb = 1.4826 * float(np.median(np.abs(bb[bb <= np.percentile(bb, 40)] - sky)))
    det = (t > 0) & (bb - sky > 5.0 * sig_bb)
    _, cc = cv2.connectedComponents(det.astype(np.uint8))
    t = t * (cc == cc[cy, cx])
    wgal = cv2.GaussianBlur(t * t * (3 - 2 * t), (0, 0), 20)
    dog = cv2.GaussianBlur(L, (0, 0), 1.5) - cv2.GaussianBlur(L, (0, 0), 5)
    mad = 1.4826 * float(np.median(np.abs(dog - np.median(dog))))
    stars = cv2.dilate((dog > 4 * max(mad, 1e-6)).astype(np.uint8), np.ones((9, 9), np.uint8))
    # the brightest stars' halos reach 20-40 px; without a skirt the halo of
    # the 1st-magnitude star in the M 31 field was sharpened (0.44 -> 0.39 at 15 px)
    from scipy.ndimage import maximum_filter
    pk = (L == maximum_filter(L, 9)) & (dog > 4 * max(mad, 1e-6)) & (L > 87.0)
    for yy_, xx_ in zip(*np.where(pk)):
        cv2.circle(stars, (int(xx_), int(yy_)), 40 if L[yy_, xx_] > 93.0 else 25, 1, -1)
    starw = np.clip(cv2.GaussianBlur(stars.astype(np.float32), (0, 0), 4), 0, 1)
    w = wgal * (1 - starw)
    # --sigma-lo > 0: a BAND sharpen (owner 2026-12-03, M 31): an unsharp mask boosts everything finer than --sigma,
    # the 1 px grain included (grain +2% per 0.6 of amount at ANY radius); a band from sigma-lo to sigma leaves it alone
    D = (cv2.GaussianBlur(L, (0, 0), a.sigma_lo) if a.sigma_lo > 0 else L) - cv2.GaussianBlur(L, (0, 0), a.sigma)
    gate = np.ones_like(D)
    if a.noise_gate > 0:
        # NOISE GATE (owner 2026-12-03, M 31: "it added a ton of noise pixels" -- this runs after the last denoise,
        # so the grain it lifts stays). The grain's local size from the finest band (little real structure lives at
        # 1 px after the AI denoise), scaled to this sharpen's band on the sky (pure grain there); a difference
        # passes only as far as it stands above k x that grain: lanes and knots do, grain does not.
        N1 = L - cv2.GaussianBlur(L, (0, 0), 0.8)
        skym = (wgal < 0.05) & (starw < 0.05)
        if skym.sum() > 1000:
            ratio = float(np.median(np.abs(D[skym])) / max(np.median(np.abs(N1[skym])), 1e-6))
        else:
            ratio = 1.0
        grain = cv2.GaussianBlur(np.abs(N1), (0, 0), 12) / 0.798 * ratio      # mean |x| = 0.798 sigma
        gate = 1 - np.exp(-(np.abs(D) / (a.noise_gate * np.maximum(grain, 1e-6))) ** 2)
    delta = a.amount * D * gate * w
    lab = lab.copy()
    lab[..., 0] = np.clip(L + delta, 0, 100)
    out = np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2BGR), 0, 1)

    fits.writeto(str(a.out.with_suffix(".fits")),
                 np.moveaxis(out[::-1][..., ::-1], -1, 0).astype(np.float32), overwrite=True)
    if a.jpg:
        a.jpg.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(a.jpg), (out[..., ::-1][..., ::-1] * 255 + 0.5).astype(np.uint8),
                    ([cv2.IMWRITE_JPEG_QUALITY, 95] if str(a.jpg).lower().endswith(('.jpg', '.jpeg')) else []))
    m = w > 0.5
    if a.noise_gate > 0 and m.any():
        print(f"sharpen noise gate {a.noise_gate}: keeps {100 * float((gate[m] * np.abs(D[m])).sum() / max(np.abs(D[m]).sum(), 1e-9)):.0f}% "
              f"of the difference inside the galaxy; {100 * float((gate[m] < 0.5).mean()):.0f}% of its pixels mostly held (grain)")
    print(f"sharpen: amount {a.amount} sigma {a.sigma} on {100 * float((w > 0.5).mean()):.1f}% of "
          f"the frame (galaxy f {f0}-{f1}, stars held); |delta L| 99th pct "
          f"{np.percentile(np.abs(delta), 99):.2f}, max {np.abs(delta).max():.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
