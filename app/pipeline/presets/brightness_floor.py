#!/usr/bin/env python3
"""The subject (and a cluster's stars) never end up dimmer than the owner's line -- one lift curve on
the FINISHED frame, before the final AI denoise (owner 2026-11-29: "denoising needs to be after stretch
steps ... denoising at the end cleans up").

    python brightness_floor.py <finished.fits> <out_stem> [--subject-floor 19] [--star-floor 66] [--jpg f]

The lines are the owner's album review as anchor points (tools/album_measure.py, 2026-11-29):
  subject  the brightest 0.1% of a 24-px blur, CIELAB L above the sky. Galaxies: all 11 flagged "subject
           too dim" <= 17.8, M 81 / NGC 1055 / M 33 unflagged at 19 / 22 / 40 -> 19. Nebulae: flagged
           <= 15, M 27 / M 16 / NGC 6960 / M 17 / M 8 / M 42 fine at >= 21.7 -> 20.
  stars    the 100 brightest stars' peaks, L above the starless picture under them (a cluster IS its
           stars; galaxies and nebulae get theirs from the star layer, uniform_noise --star-floor) -> 66.
The curve, on luminance with the colour ratios kept: above the sky, y = (Y - sky) / (1 - sky) becomes
y (1 + k) / (1 + k y) -- the sky's level stays where it is, the faint subject rises most, and the top
is compressed rather than clipped (a bright core is pushed toward white more gently, never past it).
k is the smallest that meets every line it is given (bisection); a photo above its lines is untouched.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits

K_MAX = 3.0
REF_LONG = 3640.0


def load_bgr(p: Path) -> np.ndarray:
    d = fits.getdata(str(p)).astype(np.float32)
    d = d / 65535.0 if d.max() > 5 else d
    return np.clip(np.moveaxis(d, 0, -1)[::-1][..., ::-1], 0, 1)


def _L8(bgr: np.ndarray) -> np.ndarray:
    """CIELAB L (0-100) as the measurement reads a shipped JPEG."""
    return cv2.cvtColor((np.clip(bgr, 0, 1) * 255 + 0.5).astype(np.uint8), cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32) * (100 / 255)


def _lum(bgr: np.ndarray) -> np.ndarray:
    return (0.0722 * bgr[..., 0] + 0.7152 * bgr[..., 1] + 0.2126 * bgr[..., 2]).astype(np.float32)


def lift(bgr: np.ndarray, sky: float, k: float, yn: float = 0.0, guide: float = 0.0) -> np.ndarray:
    """yn: the sky's noise in y units. The lift fades in from 2 to 5 noise above the sky (a toe), so
    the sky and its own grain keep their level -- the owner: "brighten them up without brightening
    up the sky" (IC 1848)."""
    if k <= 0:
        return bgr
    Y = _lum(bgr)
    y = np.clip((Y - sky) / max(1 - sky, 1e-6), 0, None)
    # WHERE to lift is read off a slightly blurred copy (owner 2026-11-29, M 10: "amplified the weird
    # noise artifacts" -- a toe on the pixel itself lifted the sky's 3-5 sigma noise spikes into fake
    # stars): a one-pixel spike all but vanishes in the blur, a star (a few px wide) keeps its peak.
    # The gain found there multiplies the pixel's own brightness above the sky.
    yg = (np.clip((cv2.GaussianBlur(Y, (0, 0), guide) - sky) / max(1 - sky, 1e-6), 0, None)
          if guide > 0 else y)
    gl = yg * (1 + k) / (1 + k * yg)
    gain = gl / np.maximum(yg, 1e-6)
    if yn > 0:
        t = np.clip((yg - 3 * yn) / (3 * yn), 0, 1)
        gain = 1 + (gain - 1) * (t * t * (3 - 2 * t))
    y2 = np.minimum(y * gain, 1.0)
    Y2 = np.where(Y > sky, sky + y2 * (1 - sky), Y)
    out = bgr * (Y2 / np.maximum(Y, 1e-6))[..., None]
    m = out.max(axis=2, keepdims=True)
    return np.where(m > 1, out / np.maximum(m, 1e-6), out).astype(np.float32)      # hue kept at the top


def solve(bgr: np.ndarray, subject_floor: float = 0.0, star_floor: float = 0.0) -> tuple[np.ndarray, str]:
    """The lifted frame and a note: the smallest k meeting every line given (see the module text)."""
    H, W = bgr.shape[:2]
    sc = max(H, W) / REF_LONG
    small = cv2.resize(bgr, (int(W / sc), int(H / sc)), interpolation=cv2.INTER_AREA) if sc > 1.2 else bgr
    Y = _lum(small)
    yb = cv2.GaussianBlur(Y, (0, 0), 32)
    skyp = yb <= np.percentile(yb, 40)
    sky = float(np.median(Y[skyp]))
    GUIDE = 1.5                                              # px at the 1x scale the lines were drawn on
    Yg = cv2.GaussianBlur(Y, (0, 0), GUIDE)
    hp = Yg - cv2.GaussianBlur(Yg, (0, 0), 4)
    yn = 1.4826 * float(np.median(np.abs(hp[skyp] - np.median(hp[skyp])))) / max(1 - sky, 1e-6)   # the GUIDE's noise
    L0 = _L8(small)
    sl0 = cv2.medianBlur((L0 * 2.55).astype(np.uint8), 9).astype(np.float32) / 2.55
    ex = cv2.GaussianBlur(L0 - sl0, (0, 0), 1.0)
    pk = (ex == cv2.dilate(ex, np.ones((9, 9), np.uint8))) & (ex > 10)
    ys, xs = np.nonzero(pk)
    top = np.argsort(ex[ys, xs])[::-1][:100]
    ys, xs = ys[top], xs[top]

    def subject(k: float) -> float:
        Lk = _L8(lift(small, sky, k, yn, GUIDE))
        return float(np.percentile(cv2.GaussianBlur(Lk, (0, 0), 24), 99.9)) - float(np.median(Lk[skyp]))

    def stars(k: float) -> float:
        if len(ys) < 20:
            return 1e9
        Lk = _L8(lift(small, sky, k, yn, GUIDE))
        base = cv2.medianBlur((Lk * 2.55).astype(np.uint8), 9).astype(np.float32) / 2.55
        return float(np.median(Lk[ys, xs] - base[ys, xs]))

    k, said = 0.0, []
    for name, f, floor in (("subject", subject, subject_floor), ("stars", stars, star_floor)):
        if floor <= 0:
            continue
        v0 = f(0.0)
        if v0 >= floor:
            said.append(f"{name} {v0:.1f} >= {floor:g}")
            continue
        lo, hi = 0.0, K_MAX
        if f(hi) < floor:
            kk = hi
        else:
            for _ in range(10):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if f(mid) < floor else (lo, mid)
            kk = hi
        k = max(k, kk)
        said.append(f"{name} {v0:.1f} < {floor:g}")
    if k <= 0:
        return bgr, "brightness floor: " + "; ".join(said) + ": untouched"
    note = (f"brightness floor: {'; '.join(said)}; lift k {k:.2f} (toe at 3-6x the noise of a 1.5-px blur) -> subject "
            f"{subject(k):.1f}, stars {stars(k):.1f}" + (" (limit)" if k >= K_MAX else ""))
    return lift(bgr, sky, k, yn, GUIDE * sc), note


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--subject-floor", type=float, default=0.0)
    ap.add_argument("--star-floor", type=float, default=0.0)
    ap.add_argument("--jpg", type=Path, default=None)
    a = ap.parse_args()
    bgr = load_bgr(a.src)
    out, note = solve(bgr, a.subject_floor, a.star_floor)
    fits.writeto(str(a.out.with_suffix(".fits")), np.moveaxis(out[::-1][..., ::-1], -1, 0).astype(np.float32),
                 overwrite=True)
    if a.jpg:
        cv2.imwrite(str(a.jpg), (out * 255 + 0.5).astype(np.uint8), ([cv2.IMWRITE_JPEG_QUALITY, 95] if str(a.jpg).lower().endswith(('.jpg', '.jpeg')) else []))
    print(f"  {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
