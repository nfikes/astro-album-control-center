#!/usr/bin/env python3
"""How flat is the sky? The owner's measure (2026-11-24), on a finished render.

"Take the stars out of the photo, take the average color of the image, then
take the mean squared error of the entire image; it ideally should be pretty
low. Only point where this shouldn't happen is near nebula where we need the
color to change around rapidly." What the eye objects to is "small hills and
valleys where the only hills we should generally see are stars".

So: stars are masked (detected peaks, dilated), the SUBJECT is masked (light
standing significantly above the sky at 6 px, dilated), and what is left is
sky. Its error from its own mean colour, as RMS in 8-bit levels, split by
spatial scale so a number says WHERE the error lives:

  grain   < ~2 px      pixel noise; reads as fine texture
  hills   ~2-24 px     the clumps and dimples; reads as murk / "hills and valleys"
  swells  > ~24 px     gradients and large blotches

  rms     all of it, per the owner's definition (sqrt of the MSE)

    python tools/sky_flatness.py IMG [IMG ...]          # table
    python tools/sky_flatness.py IMG --json out.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def masks(im: np.ndarray, subject_sigma: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
    """(sky, subject) boolean masks for a BGR float image in 0..255."""
    L = im.mean(axis=2)
    # stars: compact peaks over a 3 px blur, dilated to cover their wings
    hp = L - cv2.GaussianBlur(L, (0, 0), 3)
    s_hp = 1.4826 * float(np.median(np.abs(hp - np.median(hp))))
    star = hp > max(5.0 * s_hp, 2.0)
    star = cv2.dilate(star.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    # subject: 6 px luminance significantly above the sky, stars excluded
    g6 = cv2.GaussianBlur(L, (0, 0), 6)
    b40 = cv2.GaussianBlur(L, (0, 0), 40)
    skr = (b40 <= np.percentile(b40, 40)) & ~star
    lvl = float(np.median(g6[skr]))
    s6 = 1.4826 * float(np.median(np.abs(g6[skr] - lvl)))
    # a big blob of star light is not a subject; require it to survive the star mask
    subj = ((g6 - lvl) > subject_sigma * max(s6, 1e-6))
    subj &= ~cv2.dilate(star.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    subj = cv2.morphologyEx(subj.astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    subj = cv2.dilate(subj, np.ones((61, 61), np.uint8)).astype(bool)
    # the outer 2% of the frame is coverage-edge territory, measured separately
    m = int(0.02 * min(L.shape))
    edge = np.ones(L.shape, bool)
    edge[m:-m, m:-m] = False
    sky = ~star & ~subj & ~edge
    return sky, subj


def measure(im: np.ndarray) -> dict:
    sky, subj = masks(im)
    out = {"sky_frac": float(sky.mean()), "subject_frac": float(subj.mean())}
    if sky.sum() < 1000:
        return out
    # fill the masked pixels with the sky mean before band-passing, so a star
    # hole does not ring into its neighbours
    mean = im[sky].mean(axis=0)
    f = np.where(sky[..., None], im, mean[None, None, :]).astype(np.float32)
    w = sky.astype(np.float32)

    def wblur(x, s):
        return cv2.GaussianBlur(x * w[..., None], (0, 0), s) / \
            np.maximum(cv2.GaussianBlur(w, (0, 0), s), 1e-3)[..., None]
    b2, b24 = wblur(f, 1.0), wblur(f, 12.0)
    bands = {"grain": f - b2, "hills": b2 - b24, "swells": b24 - mean}
    for k, v in bands.items():
        out[k] = float(np.sqrt((v[sky] ** 2).mean()))
    out["rms"] = float(np.sqrt(((im[sky] - mean) ** 2).mean()))
    lab = cv2.cvtColor((im / 255.0).astype(np.float32), cv2.COLOR_BGR2Lab)
    out["sky_chroma"] = float(np.hypot(lab[..., 1], lab[..., 2])[sky].mean())
    out["sky_level"] = float(im[sky].mean())
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    rows = {}
    print(f"{'render':48} {'rms':>6} {'grain':>6} {'hills':>6} {'swells':>6} "
          f"{'chroma':>6} {'level':>6} {'sky%':>5}")
    for p in a.images:
        im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
        if im is None:
            print(f"{p.name}: unreadable")
            continue
        r = measure(im.astype(np.float32))
        rows[str(p)] = r
        if "rms" in r:
            print(f"{p.name[:48]:48} {r['rms']:6.2f} {r['grain']:6.2f} {r['hills']:6.2f} "
                  f"{r['swells']:6.2f} {r['sky_chroma']:6.2f} {r['sky_level']:6.1f} "
                  f"{100 * r['sky_frac']:5.1f}")
        else:
            print(f"{p.name[:48]:48} too little sky ({100 * r['sky_frac']:.1f}%)")
    if a.json:
        a.json.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
