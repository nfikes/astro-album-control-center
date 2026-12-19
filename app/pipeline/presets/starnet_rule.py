"""StarNet's adaptive rule: upscale or not, per image (owner 2026-12-07: "Research about Starnet if we are using it wrong per
image" -> "Yes do some testing so that node is adaptive" -> "go with what you recommend").

Research: Siril documents `starnet -upscale` for very tight stars (4x the time, may hurt very large stars); the StarNet
README: a very busy image can leave small stars. Ours are tight everywhere (median FWHM 2.3-3.0 px at 1x).

Test (experiments/m31_colour/starnet_adaptive.py, 7 targets, base vs upscale, same stack and flags):
  bright stars/Mpx  leftover stars in the starless sky   colour in star holes vs open sky
  NGC 6960  698     4 -> 1                               0.94 -> 0.97
  NGC 6871  606     8 -> 0                               0.99 -> 1.03
  NGC 7000  333     399 -> 312 (nebula knots, not stars) 1.18 -> 1.34  worse
  M 33      322     1 -> 0                               1.22 -> 1.22
  IC 434    135     9 -> 8                               1.32 -> 1.46  worse
  NGC 891   143     0 -> 0                               0.92 -> 0.83
  M 81       81     0 -> 0                               1.06 -> 0.92
and NGC 6960's finished sky: colour murk 0.60 -> 0.53, sky L 9.2 -> 7.3 (the album's 7.5).
Rule: upscale where the field is crowded, >= 500 bright stars per Mpx (the two fields where it removed the leftover
stars at no colour cost); everywhere else the plain split.

Bright star = a local peak 30 sigma above its 20 px background, below half the frame's peak, on the LINEAR calibrated
frame (scale-free: sigma is the frame's own MAD).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

CROWDED = 500.0          # bright stars per Mpx


def bright_star_density(fits_path: Path) -> float:
    from astropy.io import fits
    f = np.asarray(fits.getdata(str(fits_path)), dtype=np.float32)
    L = f.mean(axis=0) if f.ndim == 3 else f
    L = np.ascontiguousarray(np.nan_to_num(L))
    B = cv2.GaussianBlur(cv2.medianBlur(L, 5), (0, 0), 20)
    x = L - B
    sig = 1.4826 * float(np.median(np.abs(x - np.median(x))))
    pk = (x == cv2.dilate(x, np.ones((15, 15), np.uint8))) & (x > 30 * sig) & (x < 0.5 * float(x.max()))
    return float(pk.sum()) / (L.size / 1e6)


def decide(mode: str, fits_path: Path, log=print) -> bool:
    """mode off / on / auto -> upscale?"""
    if mode in ("on", "off"):
        log(f"  StarNet upscale: {mode} (manual)")
        return mode == "on"
    try:
        d = bright_star_density(fits_path)
    except Exception as e:                                   # noqa: BLE001
        log(f"  StarNet upscale: auto -> off (star count failed: {type(e).__name__}: {e})")
        return False
    up = d >= CROWDED
    log(f"  StarNet upscale: auto -> {'ON' if up else 'off'} ({d:.0f} bright stars per Mpx; on from {CROWDED:.0f})")
    return up
