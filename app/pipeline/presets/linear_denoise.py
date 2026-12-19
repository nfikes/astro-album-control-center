#!/usr/bin/env python3
"""BM3D denoise on the LINEAR bg-extracted FITS, before any stretch.

Why here: the noise audit (experiments/noise_audit.py) showed the
autostretch amplifies sky-level noise ~220x while amplifying sky signal
only ~40x — the sky floor sits on the steepest part of the stretch
curve. Once stretched, the noise is large and spatially correlated and
no denoiser can fully remove it without eating detail. At the linear
stage the noise is small and near-white — BM3D's ideal case — so every
unit removed here is ~5x cheaper than removing it later.

Noise sigma is estimated per channel from the data (MAD of the
high-pass residual), then scaled by --strength. In place; the original
is kept as *_prelinear.fits alongside.

Usage:
  python linear_denoise.py <linear.fits> [--strength 1.0]
"""
from __future__ import annotations
import argparse
import shutil
from pathlib import Path

import bm3d
import cv2
import numpy as np
from astropy.io import fits as pyfits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("fits_path", type=Path)
    ap.add_argument("--strength", type=float, default=1.0,
                    help="multiplier on the estimated noise sigma (0 = no-op)")
    ap.add_argument("--mask", action="store_true",
                    help="inverse-luminance weighting: full denoise on sky, "
                         "ramping to none on the object (canonical linear-NR "
                         "practice; protects galaxy texture)")
    a = ap.parse_args()
    if a.strength <= 0:
        print("linear_denoise: strength 0 — skipped")
        return 0

    backup = a.fits_path.with_name(a.fits_path.stem + "_prelinear.fits")
    if backup.exists() and backup.stat().st_mtime >= a.fits_path.stat().st_mtime:
        # Idempotency: re-runs must denoise the pristine original, not
        # an already-denoised copy from a previous run.
        shutil.copy(backup, a.fits_path)
    else:
        # Input is fresh (new stack/bgext upstream) — refresh the backup.
        shutil.copy(a.fits_path, backup)

    with pyfits.open(str(a.fits_path)) as hdul:
        orig_dtype = hdul[0].data.dtype
        data = hdul[0].data.astype(np.float32)
        header = hdul[0].header
    scale = 65535.0 if data.max() > 5.0 else 1.0
    f = data / scale

    chans = f if f.ndim == 3 else f[None, ...]
    out = np.empty_like(chans)
    for i, c in enumerate(chans):
        resid = c - cv2.GaussianBlur(c, (0, 0), 3)
        sigma_est = 1.4826 * float(np.median(np.abs(resid - np.median(resid))))
        sigma_use = max(sigma_est * a.strength, 1e-6)
        out[i] = bm3d.bm3d(c, sigma_psd=sigma_use,
                           stage_arg=bm3d.BM3DStages.ALL_STAGES)
        print(f"  ch{i}: sigma_est={sigma_est:.6f} applied={sigma_use:.6f}")

    if a.mask:
        # Inverse-luminance mask on heavily blurred luma: w=1 (full
        # denoise) at the sky floor, w=0 at the object's bright level.
        luma = chans.mean(axis=0)
        blur = cv2.GaussianBlur(luma, (0, 0), 40)
        lo = float(np.percentile(blur, 50))
        hi = float(np.percentile(blur, 99.5))
        w = 1.0 - np.clip((blur - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        out = out * w[None, ...] + chans * (1.0 - w[None, ...])
        print(f"  mask: sky_ref={lo:.6f} obj_ref={hi:.6f}")

    result = (out if f.ndim == 3 else out[0]) * scale
    if np.issubdtype(orig_dtype, np.integer):
        result = np.clip(result, 0, np.iinfo(orig_dtype).max)
    pyfits.writeto(str(a.fits_path), result.astype(orig_dtype), header,
                   overwrite=True)
    print(f"linear_denoise → {a.fits_path.name} (strength {a.strength})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
