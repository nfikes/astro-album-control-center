#!/usr/bin/env python3
"""Mid-scale (6-60 px) mottle: measure it, mask it, filter it.

Why this stage exists. Decomposing the image by scale showed the mid band
varies 9.7x across the frame — the most uneven component after gradients —
and its worst region is the top-left sky, which is exactly where mottle is
visible. Meanwhile GraXpert (measured) changes the mid band by -0.6%, and
P8's small Gaussian is a fine-scale tool. So nothing in the chain has ever
pointed at this component.

The danger, and why a flat multiplier is not used. An earlier version of
this pipeline attenuated the fine band by a constant factor
(`--pro-grain-sky 0.30`) and erased real galaxy structure along with the
noise. Dust lanes, star clouds and spiral structure ALSO live at 6-60 px,
so a blind mid-band attenuation would be that mistake again, one octave up.

What separates mottle from real structure here is not amplitude but
LOCATION: empty sky contains no genuine 6-60 px structure, so mid-band
amplitude there is defect by definition; inside the galaxy it is signal.
The mask therefore combines two measured terms:

    w = normalised(mid-band sigma) * darkness

so the filter acts only where the mid band is BOTH energetic AND in the
sky. Both terms are smooth and derived, so no threshold is placed by hand.

Usage:
  python mid_scale.py <in> <out.jpg> [--dump-mask m.png] [--floor 0.0]
                      [--ceil 0.85] [--band-smooth 18]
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
        if d.max() > 5:
            d /= 65535.0
        return np.clip(d[::-1], 0, 1)
    im = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise SystemExit(f"unreadable: {path}")
    return im.astype(np.float32) / 255.0


def attenuate_mid(img, fine_ratio, band_lo=4.0, band_hi=60.0,
                  band_smooth=30.0, sigma_win=45, star_grow=25,
                  protect_bright=1.0, cap=0.85, strength=1.0,
                  use_amp=False, protect=None):
    """Filter the mid band by as much as the FINE band was already filtered.

    This exists because a finisher that smooths only the fine band does not
    make an image quieter — it makes it MURKY. Measured on the M17 nebula,
    the M31 galaxy and the NGC 6866 cluster, all three finishers cut the
    <1 px band by 3-6x, left 4-8 px untouched and moved 8-64 px by +5 to
    +17%; the share of sky variance sitting at 4-64 px therefore went from
    ~7-20% before the finisher to 53-64% after it. Removing the grain is
    what MAKES the mottle the visible texture of the image.

    So the strength here is not a new taste knob: it is read off what the
    fine band actually received.  `fine_ratio` is the ratio the fine band
    was reduced to (0.2 = cut to a fifth), scalar or per-pixel, and the mid
    band is asked for the same treatment. That keeps the noise spectrum the
    shape it already had instead of inverting it, and it cannot run away —
    a finisher that smooths nothing drives this to zero as well.

    Two protections, both from mid_scale.py's own reasoning:
      * `protect_bright` tapers the filter off over the subject, because
        dust lanes, star clouds and HII filaments live in this band too.
        What
        separates mottle from structure here is location, not amplitude:
        empty sky contains no genuine structure at this scale.
      * stars (dilated by `star_grow`) are excluded from the amplitude
        measurement, or the mask lights up on every star halo and the
        filter smooths halos instead of mottle.

    `protect` replaces the brightness term with an explicit per-pixel
    "how much may this pixel be filtered" array (1 = fully, 0 = leave alone).
    The STAR layer needs it: brightness is the wrong protection there,
    because what must survive is the stars themselves, not the bright parts
    of a nebula. Measured on M17, that layer carries 71% of the final sky
    mottle at 8-16 px and 89% at 32-64 px, so filtering the starless alone
    reaches barely a quarter of the defect.

    `use_amp` additionally scales the mask by how energetic the mid band is
    relative to the rest of the FRAME. That is the right weighting when the
    question is "which region is worst" (mid_scale.py's own CLI), and the
    wrong one for a policy: the amplitude ranking is relative, so it quietly
    spares the median of the sky even though the whole sky is equally
    not-real at this scale. Measured on M17 it held the mask to 0.27 in the
    sky and delivered -16% where the policy asks for ~0.8. Off by default.

    Returns (out, stats).
    """
    g = img.mean(axis=2)
    lo = cv2.GaussianBlur(img, (0, 0), band_lo)
    hi = cv2.GaussianBlur(img, (0, 0), band_hi)
    fine, mid, large = img - lo, lo - hi, hi

    # is this sky, where structure at this scale cannot be real
    b = cv2.GaussianBlur(g, (0, 0), 40)
    b_lo, b_hi = np.percentile(b, 25), np.percentile(b, 90)
    tb = np.clip((b - b_lo) / max(b_hi - b_lo, 1e-12), 0, 1)
    dark = 1.0 - (tb * tb * (3.0 - 2.0 * tb))
    w_dark = 1.0 - protect_bright * (1.0 - dark)

    want = np.clip(1.0 - np.asarray(fine_ratio, dtype=np.float32), 0.0, 1.0)
    w = strength * want * (w_dark if protect is None else
                           np.asarray(protect, dtype=np.float32))

    if use_amp:
        # how energetic is the band here, relative to the rest of the frame.
        # Stars are excluded from the measurement and their gaps filled by a
        # weighted Gaussian, or the map lights up on every star halo.
        hp = g - cv2.GaussianBlur(g, (0, 0), 3)
        mad = 1.4826 * float(np.median(np.abs(hp - np.median(hp))))
        keep = (cv2.dilate((np.abs(hp) > 3.0 * max(mad, 1e-9)).astype(np.uint8),
                           np.ones((star_grow, star_grow), np.uint8)) == 0
                ).astype(np.float32)
        m1 = mid.mean(axis=2)
        sw = sigma_win / 3.0
        den = cv2.GaussianBlur(keep, (0, 0), sw)
        mu = cv2.GaussianBlur(m1 * keep, (0, 0), sw) / np.maximum(den, 1e-6)
        mu2 = cv2.GaussianBlur(m1 * m1 * keep, (0, 0), sw) / np.maximum(den, 1e-6)
        amp = np.sqrt(np.maximum(mu2 - mu * mu, 0.0))
        a_lo, a_hi = np.percentile(amp, 5), np.percentile(amp, 95)
        t = np.clip((amp - a_lo) / max(a_hi - a_lo, 1e-12), 0, 1)
        w = w * (t * t * (3.0 - 2.0 * t))

    w = np.clip(w, 0.0, cap).astype(np.float32)

    mid_s = cv2.GaussianBlur(mid, (0, 0), band_smooth)
    out = np.clip(large + mid * (1 - w[..., None]) + mid_s * w[..., None]
                   + fine, 0, 1)

    sky = b <= np.percentile(b, 40)
    obj = b >= np.percentile(b, 88)

    def _band(x, m):
        gg = x.mean(axis=2)
        return float((cv2.GaussianBlur(gg, (0, 0), band_lo)
                      - cv2.GaussianBlur(gg, (0, 0), band_hi))[m].std())

    def _fine(x, m):
        gg = x.mean(axis=2)
        return float((gg - cv2.GaussianBlur(gg, (0, 0), band_lo))[m].std())

    st = {"w_mean": float(w.mean()), "w_sky": float(w[sky].mean()),
          "w_obj": float(w[obj].mean()),
          "mid_sky_before": _band(img, sky), "mid_sky_after": _band(out, sky),
          "mid_obj_before": _band(img, obj), "mid_obj_after": _band(out, obj),
          "fine_obj_before": _fine(img, obj), "fine_obj_after": _fine(out, obj)}
    return out, st


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--band-lo", type=float, default=6.0)
    ap.add_argument("--band-hi", type=float, default=60.0)
    ap.add_argument("--band-smooth", type=float, default=18.0,
                    help="smoothing applied WITHIN the mid band where the "
                         "mask is high. Sits between band-lo and band-hi so "
                         "it removes mottle without touching either "
                         "neighbouring scale")
    ap.add_argument("--sigma-win", type=int, default=45,
                    help="window for measuring mid-band amplitude — must be "
                         "comparable to the band itself, which is why a 5x5 "
                         "kernel cannot see this component at all")
    ap.add_argument("--star-grow", type=int, default=25,
                    help="dilate the star mask by this many px before "
                         "excluding, so a star halo is excluded too")
    ap.add_argument("--floor", type=float, default=0.0)
    ap.add_argument("--ceil", type=float, default=0.85)
    ap.add_argument("--protect-bright", type=float, default=1.0,
                    help="0 = ignore brightness (filter the galaxy too), "
                         "1 = full protection of bright regions")
    ap.add_argument("--dump-mask", type=Path, default=None)
    a = ap.parse_args()

    f = load(a.src)
    g = f.mean(axis=2)
    lo = cv2.GaussianBlur(f, (0, 0), a.band_lo)
    hi = cv2.GaussianBlur(f, (0, 0), a.band_hi)
    fine = f - lo
    mid = lo - hi
    large = hi

    # ── term 1: where is the mid band energetic? ─────────────────────
    # GAUSSIAN weighting, not a box filter. A box kernel is square with hard
    # edges, so its response to any strong feature is a square — which shows
    # up as visible rectangular blocks in the mask, and then as rectangular
    # patches of differing noise in the output. A Gaussian is isotropic and
    # falls off smoothly, so it cannot imprint its own shape.
    m1 = mid.mean(axis=2)
    s = a.sigma_win / 3.0            # sigma giving ~the same effective reach

    # Stars must be excluded, or the mask measures THEM. A star's halo
    # carries strong 6-60 px energy, so an unmasked amplitude map lights up
    # on every star and the filter ends up smoothing star halos instead of
    # mottle — the mask reads as a field of round blobs, one per star.
    # Rejected pixels are filled by a WEIGHTED Gaussian from their
    # neighbours, so they are interpolated rather than punched out.
    hp = g - cv2.GaussianBlur(g, (0, 0), 3)
    mad = 1.4826 * float(np.median(np.abs(hp - np.median(hp))))
    stars = (hp > 3.0 * max(mad, 1e-9)).astype(np.uint8)
    keep = (cv2.dilate(stars, np.ones((a.star_grow, a.star_grow), np.uint8))
            == 0).astype(np.float32)
    print(f"star rejection: {100 * (1 - keep.mean()):.1f}% of pixels excluded")

    num = cv2.GaussianBlur(m1 * keep, (0, 0), s)
    den = cv2.GaussianBlur(keep, (0, 0), s)
    mu = num / np.maximum(den, 1e-6)
    num2 = cv2.GaussianBlur(m1 * m1 * keep, (0, 0), s)
    mu2 = num2 / np.maximum(den, 1e-6)
    amp = np.sqrt(np.maximum(mu2 - mu * mu, 0.0))
    a_lo, a_hi = np.percentile(amp, 5), np.percentile(amp, 95)
    t = np.clip((amp - a_lo) / max(a_hi - a_lo, 1e-12), 0, 1)
    w_amp = t * t * (3.0 - 2.0 * t)

    # ── term 2: is this sky, where 6-60 px structure cannot be real? ──
    b = cv2.GaussianBlur(g, (0, 0), 40)
    b_lo, b_hi = np.percentile(b, 25), np.percentile(b, 90)
    tb = np.clip((b - b_lo) / max(b_hi - b_lo, 1e-12), 0, 1)
    dark = 1.0 - (tb * tb * (3.0 - 2.0 * tb))
    w_dark = 1.0 - a.protect_bright * (1.0 - dark)

    w = np.clip(a.floor + (a.ceil - a.floor) * w_amp * w_dark, 0, 1)
    if a.dump_mask:
        a.dump_mask.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(a.dump_mask), (w * 255).astype(np.uint8))

    mid_s = cv2.GaussianBlur(mid, (0, 0), a.band_smooth)
    out = np.clip(large + mid * (1 - w[..., None]) + mid_s * w[..., None]
                  + fine, 0, 1)

    # honest accounting, split by region
    sky = b <= np.percentile(b, 40)
    obj = b >= np.percentile(b, 88)

    def band_rms(x, m):
        gg = x.mean(axis=2)
        return float((cv2.GaussianBlur(gg, (0, 0), a.band_lo)
                      - cv2.GaussianBlur(gg, (0, 0), a.band_hi))[m].std())

    def fine_rms(x, m):
        gg = x.mean(axis=2)
        return float((gg - cv2.GaussianBlur(gg, (0, 0), a.band_lo))[m].std())

    print(f"mask: mean {w.mean():.3f}, sky {w[sky].mean():.3f}, "
          f"object {w[obj].mean():.3f}")
    print(f"  mid band  SKY    {band_rms(f, sky):.5f} -> {band_rms(out, sky):.5f}"
          f"  ({100 * (band_rms(out, sky) / max(band_rms(f, sky), 1e-12) - 1):+.0f}%)")
    print(f"  mid band  OBJECT {band_rms(f, obj):.5f} -> {band_rms(out, obj):.5f}"
          f"  ({100 * (band_rms(out, obj) / max(band_rms(f, obj), 1e-12) - 1):+.0f}%)")
    print(f"  fine band OBJECT {fine_rms(f, obj):.5f} -> {fine_rms(out, obj):.5f}"
          f"  (should be unchanged)")

    a.dst.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(a.dst), (out * 255).astype(np.uint8),
                [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"mid_scale -> {a.dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
