#!/usr/bin/env python3
"""Disk lift for galaxies of any size, on the STARLESS layer (candidate, row 24, off by
default: run_galaxy_protected --zone-lift).

Owner 2026-11-26: "Disk lift could be applied to small galaxies, trying to lift their small
disks so you can see them easier" and "disk lift seems like a nebulosity (starless) only
operation that should be in the split pipeline". So:

  WHERE    the galaxy's own zone: its catalogue size and angle (OpenNGC major/minor axis)
           placed by the plate solve -- the DBE geometry (pipelines._dbe_*), not a
           brightness guess. r = elliptical radius, 1 = the catalogue edge.
  WHAT     the large-scale light only: L' = L + (g - 1) * (field - sky), where `field` is
           the starless luminance blurred at a scale tied to the galaxy's size. The pixel
           noise and the fine structure ride on top unchanged, so noise is never lifted.
  HOW MUCH the gain by brightness of the accepted M 31 print (the --lum-map shape: 1 at the
           sky, up to ~2.5 across the mid disk, back to 1 at the nucleus), as a fraction of
           the galaxy's own core height; and only where the field is a DETECTION (smooth
           3 -> 6 sigma of the blurred sky's own noise), feathered off from r = 1.0 to 1.4.
  COLOUR   a*/b* kept: luminance only. On the starless layer there are no stars to hold.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

# the accepted M 31 print's lift (pipelines.PER_TARGET_ARGS["m31"] --lum-map)
MAP = [(0, 1), (0.025, 1), (0.035, 1.22), (0.045, 1.46), (0.058, 1.74), (0.073, 1.98),
       (0.09, 2.15), (0.115, 2.29), (0.145, 2.54), (0.18, 2.49), (0.225, 2.37), (0.285, 2.26),
       (0.36, 2.08), (0.45, 1.91), (0.565, 1.72), (0.715, 1.54), (0.85, 1.41), (0.95, 1.3),
       (1.05, 1.15), (1.15, 1.0), (1.5, 1.0)]


def r_map(tid: str, shape: tuple[int, int]) -> tuple[np.ndarray | None, float, str]:
    """(elliptical radius on the (H, W) frame in FITS row order, the semi-major axis in px,
    what) -- or (None, 0, why) without a catalogue size or plate solve."""
    import math
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "pipeline"))
    import pipelines as P
    from astropy.io import fits
    from astropy.wcs.utils import proj_plane_pixel_scales
    t = P.TARGETS.get(tid)
    if t is None:
        return None, 0.0, "not a target"
    size = P._dbe_body(t)
    if size is None:
        return None, 0.0, "no catalogue size"
    maj_am, min_am, body = size
    H, W = shape
    master = root / "siril" / tid / "output" / f"{tid}_master.fits"
    wcs, s = P._dbe_wcs(t, master, (H, W))
    if wcs is None:
        return None, 0.0, "no plate solve"
    sc = float(np.mean(proj_plane_pixel_scales(wcs))) * 3600.0 / s
    x0, y0 = (float(v) for v in wcs.world_to_pixel_values(float(body["ra"]) * 15.0, float(body["dec"])))
    x0, y0 = (x0 + 0.5) * s - 0.5, (y0 + 0.5) * s - 0.5
    a, b = maj_am * 60 / sc / 2, min_am * 60 / sc / 2
    ang, how = 0.0, "circle"
    if t.preset == "galaxy" and min_am < 0.8 * maj_am and master.exists():
        g = max(8, int(round(max(H, W) / 455)))
        lum = fits.getdata(str(master)).astype(np.float32).mean(axis=0)
        lum_g = cv2.resize(lum, (W // g, H // g), interpolation=cv2.INTER_AREA)
        ang = P._dbe_angle(lum_g, (x0 + 0.5) / g - 0.5, (y0 + 0.5) / g - 0.5, b / g)
        how = "ellipse"
    else:
        b = a
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u = (xx - x0) * math.cos(ang) + (yy - y0) * math.sin(ang)
    v = -(xx - x0) * math.sin(ang) + (yy - y0) * math.cos(ang)
    r = np.sqrt((u / a) ** 2 + (v / b) ** 2).astype(np.float32)
    return r, a, (f"{how} {maj_am:g}' x {(min_am if how == 'ellipse' else maj_am):g}'"
                  + (f" at {math.degrees(ang):.0f} deg" if how == "ellipse" else "")
                  + f", semi-major {a:.0f} px")


def lift(img: np.ndarray, r: np.ndarray, a_px: float, log=print, strength: float = 1.0,
         reach: float = 1.4, inner: float = 0.0, cap: float = 0.0) -> np.ndarray:
    """img: the starless layer (H, W, 3 BGR, 0..1, picture rows); r in the same rows."""
    lab = cv2.cvtColor(np.clip(img, 0, 1).astype(np.float32), cv2.COLOR_BGR2Lab)
    L = lab[..., 0] / 100.0
    s = float(np.clip(0.08 * a_px, 3.0, 40.0))
    field = cv2.GaussianBlur(L, (0, 0), s)
    skym = r > 2.0
    if skym.mean() < 0.05:
        skym = r >= np.percentile(r, 80)
    sky = float(np.median(field[skym]))
    sig = 1.4826 * float(np.median(np.abs(field[skym] - sky)))
    ex = field - sky
    core = float(np.percentile(ex[r <= 0.15], 99)) if (r <= 0.15).any() else float(np.percentile(ex, 99.9))
    fr = ex / max(core, 1e-6)
    fs, gs = zip(*MAP)
    g = np.interp(fr, fs, gs).astype(np.float32)
    det = np.clip((ex - 3 * sig) / max(3 * sig, 1e-6), 0, 1)
    det = det * det * (3 - 2 * det)
    zone = np.clip((reach - r) / max(reach - 1.0, 1e-3), 0, 1)
    zone = zone * zone * (3 - 2 * zone)
    w = det * zone
    if inner > 0:
        # the FAINT OUTER disk only (owner 2026-11-27: "Disk lifting probably needs to be more
        # subtle"): nothing inside `inner` catalogue radii, full from inner + 0.2
        ti = np.clip((r - inner) / 0.2, 0, 1)
        w = w * (ti * ti * (3 - 2 * ti))
    add = strength * (g - 1.0) * np.maximum(ex, 0) * w
    if cap > 0:
        # the galaxy level above the sky (mean large-scale light inside 1 catalogue radius)
        # may rise by at most `cap` (0.25 = +25 pct)
        zn = r <= 1.0
        lvl = float(np.mean(np.maximum(ex[zn], 0))) if zn.any() else 0.0
        rise = float(np.mean(add[zn])) if zn.any() else 0.0
        if rise > cap * lvl > 0:
            add = add * (cap * lvl / rise)
        log(f"  zone lift cap: galaxy level above the sky {lvl:.4f}, lift adds {min(rise, cap * lvl):.4f} "
            f"(+{100 * min(rise, cap * lvl) / max(lvl, 1e-9):.0f} pct, cap +{100 * cap:.0f} pct)")
    L2 = np.clip(L + add, 0, 1)
    fine = L - field
    noise0 = 1.4826 * float(np.median(np.abs(fine[skym] - np.median(fine[skym]))))
    ann = (r >= 0.5) & (r <= 1.0)
    c0 = float(np.median(ex[ann])) / max(noise0, 1e-9) if ann.any() else 0.0
    c1 = float(np.median((field + add - sky)[ann])) / max(noise0, 1e-9) if ann.any() else 0.0
    lab[..., 0] = L2 * 100.0
    out = np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2BGR), 0, 1).astype(np.float32)
    fine2 = cv2.cvtColor(out, cv2.COLOR_BGR2Lab)[..., 0] / 100.0
    fine2 = fine2 - cv2.GaussianBlur(fine2, (0, 0), s)
    n_in0 = 1.4826 * float(np.median(np.abs(fine[ann] - np.median(fine[ann])))) if ann.any() else 0.0
    n_in1 = 1.4826 * float(np.median(np.abs(fine2[ann] - np.median(fine2[ann])))) if ann.any() else 0.0
    log(f"  zone lift (starless): blur {s:.0f} px; outer disk (r 0.5-1) {c0:.1f} -> {c1:.1f} x the sky's "
        f"pixel noise; gain > 1.5 on {100 * float(((g > 1.5) & (w > 0.5)).mean()):.2f}% of the frame; "
        f"pixel noise in the outer disk {n_in0:.5f} -> {n_in1:.5f}; strength {strength:g}, faded out by r "
        f"{reach:g}; sky beyond untouched")
    return out
