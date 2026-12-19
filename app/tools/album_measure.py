#!/usr/bin/env python3
"""Measure every finished render on what the owner judges (data/owner_feedback.json), so each
reviewed photo becomes an anchor point: its measured value, and whether the owner wanted more,
less, or the same. Owner 2026-11-29: "This feedback ... should stand as support vectors for the
curves that condition them ... Some statements are blanket though and can be measurable for every
image."

Per render (8-bit JPEG, CIELAB L 0..100):
  sky_L        median L of the star-free sky (the darkest 40% of a 32-px smoothed frame)
  n1..n32      sky texture rms (L) per octave band: 0-1, 1-2, 2-4, 4-8, 8-16, 16-32 px
  chroma       sky colour-noise rms (a*, b*) over 2-16 px
  chroma_lf    sky colour wander rms (a*, b*) over 32-256 px (the "not straight black" sky)
  subject      a 24-px blur's 99.5th-percentile L above the sky (the subject with its stars)
  glow         the starless frame's 99.5th-percentile L above the sky
  stars        median peak L above the sky of the 100 brightest stars
  n_stars      stars standing 10 L above their surroundings
  core_peak    the starless frame's peak L; core: % of the frame within 4 L of it (a plateau)

usage: album_measure.py [DIR] [--out data/album_measure.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEF_DIR = ROOT / "shipping_review" / "2026-11-28_album_pipeline" / "6_full_album"
BANDS = [0, 1, 2, 4, 8, 16, 32]


def measure(path: Path) -> dict:
    bgr = cv2.imread(str(path))
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[..., 0] * (100 / 255)
    a, b = lab[..., 1] - 128, lab[..., 2] - 128
    # stars out: a 9-px median is the starless proxy, a star is what stands above it
    starless = cv2.medianBlur(lab[..., 0].astype(np.uint8), 9).astype(np.float32) * (100 / 255)
    excess = L - starless
    starmask = cv2.dilate((excess > 6).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    sm = cv2.GaussianBlur(starless, (0, 0), 32)
    sky = (sm <= np.percentile(sm, 40)) & ~starmask
    w = cv2.erode(sky.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
    if w.sum() < 0.02 * w.size:                      # a crowded field: no erosion
        w = sky.astype(np.float32)
    inner = w > 0.5

    wb: dict = {}                                    # the weight's blur, once per sigma (12-11 speed audit: it was
                                                     # recomputed for L, a and b -- 4 extra sigma-256 blurs a call)

    def nb(img, s):
        if s == 0:
            return img
        if s not in wb:
            wb[s] = np.maximum(cv2.GaussianBlur(w, (0, 0), s), 1e-3)
        return cv2.GaussianBlur(img * w, (0, 0), s) / wb[s]

    sv = L[sky]
    out = {"sky_L": round(float(sv[sv <= np.percentile(sv, 90)].mean()), 2)}
    B = [nb(L, s) for s in BANDS]
    for lo, hi, x, y in zip(BANDS[:-1], BANDS[1:], B[:-1], B[1:]):
        out[f"n{hi}"] = round(float(np.std((x - y)[inner])), 3)
    ca = [nb(a, 2) - nb(a, 16), nb(b, 2) - nb(b, 16)]
    out["chroma"] = round(float(np.sqrt(np.mean([np.var(c[inner]) for c in ca]))), 3)
    cl = [nb(a, 32) - nb(a, 256), nb(b, 32) - nb(b, 256)]
    out["chroma_lf"] = round(float(np.sqrt(np.mean([np.var(c[inner]) for c in cl]))), 3)
    # the subject WITH its stars (a cluster is its stars): the brightest 0.5% of a 24-px blur
    out["subject"] = round(float(np.percentile(cv2.GaussianBlur(L, (0, 0), 24), 99.5)) - out["sky_L"], 2)
    out["glow"] = round(float(np.percentile(starless, 99.5)) - out["sky_L"], 2)      # its starless light
    # a blown core is a flat plateau at the top: the area within 4 L of the starless peak
    s3 = cv2.GaussianBlur(starless, (0, 0), 3)
    peak = float(np.percentile(s3, 99.995))
    out["core_peak"] = round(peak, 1)
    out["core"] = round(100 * float((s3 >= peak - 4).mean()), 4)
    # stars: local maxima of the excess, the 100 brightest by peak L above the starless frame
    ex = cv2.GaussianBlur(excess, (0, 0), 1.0)
    pk = (ex == cv2.dilate(ex, np.ones((9, 9), np.uint8))) & (ex > 10)
    vals = np.sort(L[pk] - starless[pk])[::-1]
    out["n_stars"] = int(pk.sum())
    out["stars"] = round(float(np.median(vals[:100])), 2) if len(vals) else 0.0
    out["size"] = [int(bgr.shape[1]), int(bgr.shape[0])]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", nargs="?", default=str(DEF_DIR))
    ap.add_argument("--out", default=str(ROOT / "data" / "album_measure.json"))
    a = ap.parse_args()
    fb = {}
    try:
        fb = json.loads((ROOT / "data" / "owner_feedback.json").read_text(encoding="utf-8"))["photos"]
    except (OSError, ValueError, KeyError):
        pass
    res = {}
    for p in sorted(Path(a.dir).glob("*.jpg")):
        try:
            res[p.stem] = measure(p)
        except Exception as e:                       # noqa: BLE001
            print(f"{p.stem}: {type(e).__name__}: {e}", file=sys.stderr)
            continue
        f = fb.get(p.stem) or {}
        res[p.stem]["owner"] = {k: v for k, v in f.items() if k in ("verdict", "subject", "stars", "core", "sky", "noise", "flags")}
    Path(a.out).write_text(json.dumps({"dir": str(a.dir), "photos": res}, indent=1), encoding="utf-8")
    print(f"{len(res)} renders measured -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
