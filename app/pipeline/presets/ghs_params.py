#!/usr/bin/env python3
"""Measure GHS stretch parameters from the LINEAR starless + starmask.

Robust to the object filling a large frame fraction (M31): the sky
statistics come from the darkest half of a heavily blurred luminance
map (definitely background), the object level from its bright end.

Prints JSON: {sp, lp, d, b, hp, star_floor, star_d, star_sp} — the
driver substitutes these into galaxy_ghs_stage2b.ssf. Every value can
be overridden by driver knobs; this provides sane data-driven defaults.

Usage:
  python ghs_params.py <work_dir> <label> [--d 0] [--b 0] ...
  (0 = auto for each)
"""
from __future__ import annotations
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits as pyfits


def load_fits(path: Path) -> np.ndarray:
    data = pyfits.getdata(str(path)).astype(np.float32)
    if data.ndim == 3:
        data = np.moveaxis(data, 0, -1)
    else:
        data = np.stack([data] * 3, axis=-1)
    if data.max() > 5:
        data /= 65535.0
    return np.clip(data, 0, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("work", type=Path)
    ap.add_argument("label")
    ap.add_argument("--d", type=float, default=0)
    ap.add_argument("--b", type=float, default=0)
    ap.add_argument("--sp", type=float, default=0)
    ap.add_argument("--lp", type=float, default=0)
    ap.add_argument("--hp", type=float, default=0)
    ap.add_argument("--lp-sigma", type=float, default=3.0,
                    help="LP = sky_median + this many sky sigmas")
    ap.add_argument("--target-bg", type=float, default=0.14,
                    help="approximate post-stretch sky level the driver aims for")
    ap.add_argument("--measure", type=Path, default=None,
                    help="just measure this FITS: print {obj, sky} JSON and exit")
    a = ap.parse_args()

    if a.measure:
        img = load_fits(a.measure)
        luma = 0.2126 * img[..., 0] + 0.7152 * img[..., 1] + 0.0722 * img[..., 2]
        blur = cv2.GaussianBlur(luma, (0, 0), 40)
        print(json.dumps({
            "obj": round(float(np.percentile(blur, 99.5)), 5),
            "sky": round(float(np.median(blur[blur <= np.percentile(blur, 50)])), 5),
            # unblurred bright-end level — meaningful for star layers,
            # where blurring erases the point sources
            "stars": round(float(np.percentile(luma, 99.99)), 5),
        }))
        return 0

    starless = load_fits(a.work / f"starless_{a.label}_lincal.fits")
    starmask = load_fits(a.work / f"starmask_{a.label}_lincal.fits")

    luma = 0.2126 * starless[..., 0] + 0.7152 * starless[..., 1] + 0.0722 * starless[..., 2]
    blur = cv2.GaussianBlur(luma, (0, 0), 40)

    # Sky stats: darkest 50% of the blurred map is background by
    # construction, even with M31 filling half the frame.
    sky_mask = blur <= np.percentile(blur, 50)
    sky_pix = luma[sky_mask]
    sky_med = float(np.median(sky_pix))
    sky_mad = float(np.median(np.abs(sky_pix - sky_med))) * 1.4826

    # Object level: bright end of the blurred map (extended structure,
    # stars removed) — where GHS contrast should be focused. p99.9
    # rather than p99.5: for a frame-filling object like M31, p99.5
    # lands in the faint halo barely above the sky, which would place
    # SP at the sky and stretch the background at full slope.
    obj_level = float(np.percentile(blur, 99.9))

    # LP must sit ABOVE the sky level: GHS keeps [0, LP] on the linear
    # low-slope segment, so sky < LP is what actually protects the
    # background's SNR through the stretch.
    lp = a.lp or max(sky_med + a.lp_sigma * sky_mad, sky_med * 1.15)
    sp = a.sp or max(obj_level, lp * 2.0)
    lp = min(lp, sp * 0.9)
    # HP 0.65: hold the core on the linear top segment from the very
    # first stretch — reference images (e.g. the Wikipedia Andromeda)
    # keep the core creamy with smooth falloff, never a white wall.
    hp = a.hp or 0.65

    # D: pick so the object level lands in visible midtones. GHS D is
    # exponential-ish; a data-driven first guess maps ln of the needed
    # gain. Clamped to sane range; tune by eye afterwards.
    if a.d:
        d = a.d
    else:
        needed_gain = a.target_bg / max(sky_med, 1e-5)
        d = min(max(math.log(max(needed_gain, 2.0)), 1.0), 10.0)
    b = a.b or 6.0

    # Star params: floor from the starmask's own sky region; gentle
    # modasinh centered low (stars are compact bright structure).
    star_pix = (0.2126 * starmask[..., 0] + 0.7152 * starmask[..., 1]
                + 0.0722 * starmask[..., 2])[sky_mask]
    star_med = float(np.median(star_pix))
    star_mad = float(np.median(np.abs(star_pix - star_med))) * 1.4826
    star_floor = star_med + 3.0 * star_mad
    star_d = 2.5
    star_sp = 0.02

    print(json.dumps({
        "sp": round(sp, 5), "lp": round(lp, 5), "hp": round(hp, 3),
        "d": round(d, 2), "b": round(b, 2),
        "star_floor": round(star_floor, 6),
        "star_d": star_d, "star_sp": star_sp,
        "diag": {"sky_med": round(sky_med, 6), "sky_mad": round(sky_mad, 6),
                 "obj_level": round(obj_level, 5)},
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
