#!/usr/bin/env python3
"""The photo DESIGN numbers of any finished picture -- ours or a reference photographer's -- measured the same way
(owner 2026-12-01: "all I want is a balanced picture of red and blue from the hydrogen and oxygen being balanced,
still sort of dark and stars pushed back so that everything has a chance to shine through"; "design measurement
systems to look at the reference photos and see if you can get the images closer").

Per picture, in OKLab (the colour space built to match the eye), stars set aside by a median filter:
  sky       lightness of the darkest 20% (how dark the picture is)
  nebula    lightness of the brightest 15% of the starless picture, above the sky (how bright the gas is)
  balance   red vs cyan of the nebula (relative to neutral grey): (red - cyan) / (red + cyan) of its colour along the H-alpha <-> OIII axis,
            weighted by lightness; +1 all red, -1 all cyan, 0 even
  cyan      the share of the nebula's colour on the cyan (OIII) side, 0..1
  chroma    median colourfulness of the nebula
  stars     the stars' prominence: median star peak above its surroundings, over the nebula's level

    python tools/look_design.py image.jpg [more ...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pipeline"))
from line_bend import _oklab  # noqa: E402

RED, CYAN = (1.0, 0.36, 0.37), (0.05, 1.0, 1.0)     # H-alpha's true colour; OIII's cyan (line_bend.PINK / CYAN)


def measure(bgr: np.ndarray, max_side: int = 1600) -> dict:
    s = max_side / max(bgr.shape[:2])
    if s < 1:
        bgr = cv2.resize(bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    rgb = bgr[..., ::-1].astype(np.float32) / 255
    k = max(3, int(round(min(rgb.shape[:2]) / 250)) | 1)               # star-sized median, scale-free
    sl = cv2.medianBlur((rgb * 255).astype(np.uint8), k).astype(np.float32) / 255
    lab = _oklab(sl.reshape(-1, 3)).reshape(sl.shape)
    L = lab[..., 0]
    sky_m = L <= np.percentile(L, 20)
    sky = float(np.median(L[sky_m]))
    sky_ab = np.median(lab[..., 1:][sky_m], axis=0)
    neb_m = L >= np.percentile(L, 85)
    neb = float(np.median(L[neb_m]) - sky)
    g = np.array([0.35, 0.35, 0.35])
    hue = lambda v: (lambda d: d / np.linalg.norm(d))(_oklab((g + 0.3 * np.asarray(v) / np.sum(v))[None, :])[0][1:] - _oklab(g[None, :])[0][1:])
    ax = hue(RED) - hue(CYAN)
    ax /= np.linalg.norm(ax)
    ab = lab[..., 1:][neb_m]                         # relative to NEUTRAL grey: a field filled with faint gas has a coloured "sky"
    w = np.clip(L[neb_m] - sky, 0, None)
    proj = ab @ ax * w
    red, cyan = float(proj[proj > 0].sum()), float(-proj[proj < 0].sum())
    chroma = float(np.median(np.hypot(ab[:, 0], ab[:, 1])))
    # stars: peaks of the full picture above the starless one, against the nebula's level
    full = _oklab(rgb.reshape(-1, 3)).reshape(rgb.shape)[..., 0]
    exc = full - L
    pk = (exc == cv2.dilate(exc, np.ones((5, 5), np.uint8))) & (exc > 0.05)
    stars = float(np.median(exc[pk])) / max(neb, 1e-3) if pk.any() else 0.0
    return dict(sky=round(sky, 3), nebula=round(neb, 3), balance=round((red - cyan) / max(red + cyan, 1e-9), 3),
                cyan=round(cyan / max(red + cyan, 1e-9), 3), chroma=round(chroma, 4), stars=round(stars, 2),
                star_count_per_mpx=round(float(pk.sum()) / (pk.size / 1e6), 0))


if __name__ == "__main__":
    print(f"{'image':44s} {'sky':>6s} {'nebula':>7s} {'balance':>8s} {'cyan':>6s} {'chroma':>7s} {'stars':>6s} {'stars/Mpx':>9s}")
    for p in sys.argv[1:]:
        im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
        m = measure(im)
        print(f"{Path(p).name[:44]:44s} {m['sky']:6.3f} {m['nebula']:7.3f} {m['balance']:+8.3f} {m['cyan']:6.3f} "
              f"{m['chroma']:7.4f} {m['stars']:6.2f} {m['star_count_per_mpx']:9.0f}")
