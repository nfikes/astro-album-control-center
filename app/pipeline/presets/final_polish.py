#!/usr/bin/env python3
"""Single-pass final polish for conditioned images.

Replaces the old stage 8a/8/9 chain (BM3D jpg → chroma-blur jpg →
sky-neutralize jpg), which re-encoded JPEG three times and let block
artifacts back into the sky between passes. This operates once on the
16-bit TIF and writes the final JPG exactly once.

Order of operations (all classical, zero AI):
  1. BM3D luminance denoise (protect top-N% bright structure)
  2. Lab a/b chroma smooth (pixel-scale color speckle)
  3. Sky darkening (luminance-targeted scale, chroma-preserving)
  4. Sky neutralization (pull sky chroma toward gray)
  5. Bright-weighted vibrance (saturation for galaxy/stars, NOT sky)

Usage:
  python final_polish.py in_16bit.tif out.jpg [--bm3d-sigma 12] ...
"""
from __future__ import annotations
import argparse
from pathlib import Path

import cv2
import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input_tif", type=Path)
    ap.add_argument("output_jpg", type=Path)
    ap.add_argument("--bm3d-sigma", type=float, default=12.0,
                    help="final BM3D sigma in 0-255 space (0 = skip)")
    ap.add_argument("--protect-pct", type=float, default=97.0,
                    help="luminance percentile above which BM3D is not applied")
    ap.add_argument("--chroma-sigma", type=float, default=8.0,
                    help="Lab a/b Gaussian sigma (0 = skip)")
    ap.add_argument("--sky-darken", type=float, default=0.85,
                    help="scale factor for sky-level luminance (1 = off)")
    ap.add_argument("--sky-darken-y", type=float, default=0.35,
                    help="luminance by which darkening ramps back to 1.0")
    ap.add_argument("--sky-neutralize", type=float, default=0.6,
                    help="pull sky chroma toward gray (0 = off, 1 = full)")
    ap.add_argument("--sky-neutralize-y", type=float, default=0.30)
    ap.add_argument("--vibrance", type=float, default=0.35,
                    help="bright-weighted saturation boost (0 = off)")
    ap.add_argument("--vibrance-y0", type=float, default=0.16,
                    help="luminance where the vibrance ramp starts (just above "
                         "sky level pulls faint spiral arms into the boost)")
    ap.add_argument("--jpg-quality", type=int, default=95)
    ap.add_argument("--bin", type=int, default=1, choices=[1, 2],
                    help="2 = output at half resolution via area averaging "
                         "(SNR x2; gallery serves <=1600px so nothing visible is lost)")
    ap.add_argument("--chroma-scale", type=float, default=1.0,
                    help="uniform Lab a/b scale applied last (match a reference's "
                         "overall color intensity; 1.0 = off)")
    ap.add_argument("--ref-lut", type=Path, default=None,
                    help="npz from ref_match_affine.py — remap tone + chroma to "
                         "match a plate/anchor-aligned reference image")
    a = ap.parse_args()

    img = cv2.imread(str(a.input_tif), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise SystemExit(f"unreadable: {a.input_tif}")
    scale = 65535.0 if img.dtype == np.uint16 else 255.0
    f = np.clip(img.astype(np.float32) / scale, 0.0, 1.0)      # BGR

    def luma(x):
        return 0.2126 * x[..., 2] + 0.7152 * x[..., 1] + 0.0722 * x[..., 0]

    # 1 ── BM3D luminance, bright-protected
    if a.bm3d_sigma > 0:
        import bm3d as _bm3d
        ycc = cv2.cvtColor(f, cv2.COLOR_BGR2YCrCb)
        y = ycc[..., 0]
        y_d = _bm3d.bm3d(y, sigma_psd=a.bm3d_sigma / 255.0,
                         stage_arg=_bm3d.BM3DStages.ALL_STAGES).astype(np.float32)
        thresh = float(np.percentile(y, a.protect_pct))
        margin = max(0.04, thresh * 0.15)
        w = np.clip((thresh + margin - y) / (2 * margin), 0.0, 1.0)  # 1 = denoise
        ycc[..., 0] = np.clip(y_d * w + y * (1 - w), 0.0, 1.0)
        f = np.clip(cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR), 0.0, 1.0)

    # 2 ── chroma smooth
    if a.chroma_sigma > 0:
        lab = cv2.cvtColor(f, cv2.COLOR_BGR2Lab)
        lab[..., 1] = cv2.GaussianBlur(lab[..., 1], (0, 0), a.chroma_sigma)
        lab[..., 2] = cv2.GaussianBlur(lab[..., 2], (0, 0), a.chroma_sigma)
        f = np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2BGR), 0.0, 1.0)

    # 3 ── sky darkening: scale dark-end luminance by sky_darken,
    # ramping to 1.0 by sky_darken_y. Chroma-preserving (RGB scaled
    # together), no clipping — floor keeps its texture.
    if a.sky_darken < 1.0:
        y = luma(f)
        ramp = np.clip(y / max(a.sky_darken_y, 1e-4), 0.0, 1.0)
        gain = a.sky_darken + (1.0 - a.sky_darken) * ramp
        f = np.clip(f * gain[..., None], 0.0, 1.0)

    # 4 ── sky neutralization (gray pull, feathered by luminance)
    if a.sky_neutralize > 0:
        y = luma(f)
        w = np.clip(1.0 - (y - a.sky_neutralize_y) / 0.06, 0.0, 1.0) * a.sky_neutralize
        f = f * (1 - w[..., None]) + y[..., None] * w[..., None]

    # 5 ── structure-weighted vibrance: boosts arms/disk, fades out at
    # the bright core (reference astrophotos keep cores creamy-white,
    # not saturated) and stays zero in the sky.
    if a.vibrance > 0:
        y = luma(f)
        w_up = np.clip((y - a.vibrance_y0) / 0.12, 0.0, 1.0)
        w_down = np.clip((0.85 - y) / 0.20, 0.0, 1.0)
        w = w_up * w_down
        lab = cv2.cvtColor(np.clip(f, 0, 1), cv2.COLOR_BGR2Lab)
        # float32 Lab in OpenCV: a/b are centered at 0 (uint8 uses +128)
        boost = 1.0 + a.vibrance * w
        lab[..., 1] *= boost
        lab[..., 2] *= boost
        f = np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2BGR), 0.0, 1.0)

    # 6 ── reference LUT: tone + chroma learned from an aligned reference
    # (ref_match_affine.py). Applied last so the LUT's input domain
    # matches the polished state it was learned from.
    if a.ref_lut is not None:
        d = np.load(str(a.ref_lut))
        lut_x, lut_y = d["lut_x"], d["lut_y"]
        cg = np.clip(d["cgain"], 0.5, 2.0)   # tame the near-zero-denominator sky bins
        y = luma(f)
        new_y = np.interp(y, lut_x, lut_y,
                          left=lut_y[0], right=lut_y[-1]).astype(np.float32)
        gain = np.interp(y, lut_x, cg).astype(np.float32)
        f = np.clip(f * (new_y / np.maximum(y, 1e-4))[..., None], 0.0, 1.0)
        lab = cv2.cvtColor(f.astype(np.float32), cv2.COLOR_BGR2Lab)
        lab[..., 1] *= gain
        lab[..., 2] *= gain
        f = np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2BGR), 0.0, 1.0)

    if a.chroma_scale != 1.0:
        lab = cv2.cvtColor(f.astype(np.float32), cv2.COLOR_BGR2Lab)
        lab[..., 1] *= a.chroma_scale
        lab[..., 2] *= a.chroma_scale
        f = np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2BGR), 0.0, 1.0)

    if a.bin == 2:
        h, w2 = f.shape[:2]
        f = cv2.resize(f, (w2 // 2, h // 2), interpolation=cv2.INTER_AREA)

    out8 = (f * 255.0).astype(np.uint8)
    cv2.imwrite(str(a.output_jpg), out8,
                [cv2.IMWRITE_JPEG_QUALITY, int(a.jpg_quality)])
    print(f"final_polish → {a.output_jpg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
