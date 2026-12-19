#!/usr/bin/env python3
"""P8 — smooth the image without removing detail.

Every previous attempt at this in the pipeline failed in a specific,
diagnosed way, and this stage is shaped to avoid all of them:

  flat fine-scale multiply   erased real galaxy structure along with the
    (`--pro-grain-sky`)      noise, and the sky/galaxy ratio became a
                             visible seam
  a-trous wavelet threshold  wove a cross-hatch into smooth bright areas
                             (separable axis-aligned kernels), and removed
                             <1% of the noise
  NLM / patch denoisers at   smeared coherent speckle into filaments
    display levels           ("worms") rather than removing it
  BM3D per channel           denoised each channel against its own sigma,
                             so channels diverged into colour speckle

The method here is an **SNR-adaptive shrinkage** (a local Wiener / Lee
filter). Measure the noise variance in the sky; then per pixel compare the
LOCAL variance against it:

    w = noise_var / (local_var + noise_var)
    out = original*(1 - w) + smoothed*w

Where local variance is at the noise floor, w -> 1 and the pixel is fully
smoothed. Where there is real structure, local_var >> noise_var, so w -> 0
and the pixel is left ALONE — detail is protected by construction, not by
a tuned threshold. It is MSE-optimal for additive noise, it is a per-pixel
blend of two images with no patch matching and no directional kernel, so
it cannot produce worms or hatching, and w varies smoothly so it cannot
produce a seam.

Runs on the STARLESS, before stars are screened back, so star cores and
profiles are mathematically untouched.

Usage (also called from minimal_finish.py):
  python detail_smooth.py <in.jpg|fits> <out.jpg> [--sigma 2.0]
                          [--strength 1.0] [--bm3d 0]
"""
from __future__ import annotations
import argparse
from pathlib import Path

import cv2
import numpy as np


def luminance_mask(img: np.ndarray, lo_pct: float = 20.0,
                   hi_pct: float = 80.0, blur: float = 40.0,
                   floor: float = 0.2, ceil: float = 0.8,
                   feather: float = 0.0) -> np.ndarray:
    """Continuous 0..1 mask: 1 where the image is DARK, 0 where it is BRIGHT.

    Brightness is a direct proxy for SNR — a bright pixel is bright because
    photons landed there, while a dark one is mostly noise. So denoising can
    be spent in the dark and withheld from the bright, which is where the
    detail worth keeping lives.

    Built from a heavily blurred luminance (default sigma 40) for two
    reasons: the mask must carry no noise of its own, or it modulates the
    blend with the very thing it is meant to suppress; and it must vary
    slowly, because a steep mask is a visible seam. This pipeline has
    already produced that seam once — the old `grain_sky`/`grain_disk`
    ratio put a hard step at the galaxy/sky interface.

    Uses smoothstep rather than a linear ramp so the derivative is zero at
    both ends, which removes the two faint contour lines a linear ramp
    leaves where it meets its clamps.

    `lo_pct`/`hi_pct` set how LONG the gradient is — a wider span means the
    mask changes more slowly across the frame. `floor`/`ceil` compress the
    output range so the mask never fully commits: at ceil=0.8 the darkest
    sky still keeps 20% of its original noise rather than being wholly
    replaced by the smoothed version, and at floor=0.2 the brightest core
    still receives a light touch. Both ends matter — a mask that reaches a
    hard 0 or 1 has a region where it stops varying, and the boundary of
    that flat region is itself an edge.
    """
    g = img.mean(axis=2).astype(np.float32)
    b = cv2.GaussianBlur(g, (0, 0), blur)
    lo, hi = np.percentile(b, lo_pct), np.percentile(b, hi_pct)
    t = np.clip((b - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
    bright = t * t * (3.0 - 2.0 * t)          # smoothstep
    w = 1.0 - bright                           # 1 = dark = denoise fully
    if feather > 0:
        w = feather_mask(w, feather)           # widen the band, keep the edge
    return floor + (ceil - floor) * w          # compressed into [floor, ceil]


def feather_mask(m: np.ndarray, width: float) -> np.ndarray:
    """Widen a mask's transition band symmetrically, in PIXELS, without
    moving its boundary or shrinking anything.

    Blur and percentile-remapping both fail at this and in different ways:
    a Gaussian is isotropic and size-dependent, so it erases small features
    (M110 is ~60 px and simply vanishes by sigma 250); widening the
    brightness percentiles moves where the threshold falls, so the region
    itself grows or shrinks.

    This instead takes the 0.5 crossing as fixed, measures each pixel's
    signed distance to it, and maps distance -> mask value over +/- `width`.
    The result: the boundary stays exactly where it was, the far interior
    stays fully dark, the far exterior stays fully light, and everything
    within `width` of the edge becomes a smooth grey ramp. A feature
    narrower than `width` does not disappear — it stays a local minimum,
    just a greyer one.
    """
    if width <= 0:
        return m
    inside = (m > 0.5).astype(np.uint8)
    if inside.all() or not inside.any():
        return m
    # distance (px) from every pixel to the nearest boundary, on each side
    d_in = cv2.distanceTransform(inside, cv2.DIST_L2, 5)
    d_out = cv2.distanceTransform(1 - inside, cv2.DIST_L2, 5)
    signed = d_in - d_out                    # >0 inside the mask, <0 outside
    t = np.clip((signed + width) / (2.0 * width), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)   # smoothstep


def smooth_preserving_detail(img: np.ndarray, sky_mask: np.ndarray,
                             sigma: float = 2.0, strength: float = 1.0,
                             bm3d_sigma: float = 0.0,
                             win: int = 7,
                             mask_mode: str = "variance",
                             lum_lo_pct: float = 20.0,
                             lum_hi_pct: float = 80.0,
                             mask_blur: float = 40.0,
                             mask_feather: float = 0.0,
                             mask_floor: float = 0.2,
                             mask_ceil: float = 0.8,
                             mask_file=None,
                             dump_mask=None) -> tuple[np.ndarray, dict]:
    """Return (smoothed image, stats). img is HxWx3 float 0..1.

    mask_mode:
      variance   w from local variance vs the noise floor (structure-aware,
                 the original behaviour)
      luminance  w from brightness alone — dark gets denoised, bright kept
      both       w = variance * luminance, so a pixel is only smoothed when
                 it is BOTH featureless AND dark. Strictly the most
                 conservative, and the one that protects a faint dust
                 filament sitting against a dark sky — which neither mask
                 manages on its own.
    """
    y = img.mean(axis=2).astype(np.float32)

    # Noise floor from the sky, via MAD so stars do not inflate it.
    hp = y - cv2.GaussianBlur(y, (0, 0), 3)
    r = hp[sky_mask]
    n_sigma = 1.4826 * float(np.median(np.abs(r - np.median(r))))
    n_var = max((n_sigma * strength) ** 2, 1e-12)

    # Local variance at a small window: E[x^2] - E[x]^2
    mu = cv2.boxFilter(y, -1, (win, win))
    mu2 = cv2.boxFilter(y * y, -1, (win, win))
    local_var = np.maximum(mu2 - mu * mu, 0.0)

    # Shrinkage weight: 1 where the neighbourhood is pure noise, 0 where
    # there is structure. Smooth by construction, so no seam is possible.
    w_var = n_var / (local_var + n_var)
    w_lum = luminance_mask(img, lum_lo_pct, lum_hi_pct, blur=mask_blur,
                           floor=mask_floor, ceil=mask_ceil,
                           feather=mask_feather)
    if mask_file is not None:
        # A measured noise-balancing curve beats any threshold picked by
        # eye: it is derived from this image's own sigma-vs-brightness
        # relation, so the residual noise comes out flat by construction.
        mf = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)
        if mf is None:
            raise SystemExit(f'could not read mask {mask_file}')
        if mf.shape != y.shape:
            mf = cv2.resize(mf, (y.shape[1], y.shape[0]),
                            interpolation=cv2.INTER_LINEAR)
        w = mf.astype(np.float32) / 255.0
    elif mask_mode == "luminance":
        w = w_lum
    elif mask_mode == "both":
        w = w_var * w_lum
    else:
        w = w_var
    if dump_mask is not None:
        cv2.imwrite(str(dump_mask),
                    (np.clip(w, 0, 1) * 255).astype(np.uint8))

    if bm3d_sigma > 0:
        import bm3d as _bm3d
        base = np.dstack([
            _bm3d.bm3d(img[..., c], sigma_psd=bm3d_sigma / 255.0,
                       stage_arg=_bm3d.BM3DStages.ALL_STAGES).astype(np.float32)
            for c in range(3)])
    else:
        base = cv2.GaussianBlur(img, (0, 0), sigma)

    out = np.clip(img * (1.0 - w[..., None]) + base * w[..., None], 0, 1)

    # honest accounting: noise should fall, structure should not
    def fine(a, m):
        g = a.mean(axis=2)
        return float((g - cv2.GaussianBlur(g, (0, 0), 3))[m].std())
    obj = ~sky_mask
    return out, {"noise_sigma": n_sigma,
                 "sky_before": fine(img, sky_mask), "sky_after": fine(out, sky_mask),
                 "obj_before": fine(img, obj), "obj_after": fine(out, obj),
                 "w_sky": float(w[sky_mask].mean()), "w_obj": float(w[obj].mean())}


def _load(p: Path) -> np.ndarray:
    if p.suffix.lower() in (".fits", ".fit"):
        from astropy.io import fits as pyfits
        d = pyfits.getdata(str(p)).astype(np.float32)
        if d.ndim == 3:
            d = np.moveaxis(d, 0, -1)[..., ::-1]
        else:
            d = np.dstack([d] * 3)
        if d.max() > 5:
            d /= 65535.0
        return np.clip(d[::-1], 0, 1)
    im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    f = im.astype(np.float32)
    if f.ndim == 2:
        f = np.dstack([f] * 3)
    return np.clip(f / (65535.0 if im.dtype == np.uint16 else 255.0), 0, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--sigma", type=float, default=2.0)
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--bm3d", type=float, default=0.0)
    ap.add_argument("--win", type=int, default=7)
    a = ap.parse_args()

    img = _load(a.src)
    blur = cv2.GaussianBlur(img.mean(axis=2), (0, 0), 40)
    sky = blur <= np.percentile(blur, 50)
    out, st = smooth_preserving_detail(img, sky, a.sigma, a.strength,
                                       a.bm3d, a.win)
    print(f"  noise sigma {st['noise_sigma']:.5f}   "
          f"mean weight: sky {st['w_sky']:.2f} object {st['w_obj']:.2f}")
    print(f"  sky noise  {st['sky_before']:.5f} -> {st['sky_after']:.5f}  "
          f"({100 * (1 - st['sky_after'] / max(st['sky_before'], 1e-9)):+.0f}%)")
    print(f"  object detail {st['obj_before']:.5f} -> {st['obj_after']:.5f}  "
          f"({100 * (st['obj_after'] / max(st['obj_before'], 1e-9) - 1):+.0f}%)")
    cv2.imwrite(str(a.dst), (out * 255).astype(np.uint8),
                [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"detail_smooth → {a.dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
