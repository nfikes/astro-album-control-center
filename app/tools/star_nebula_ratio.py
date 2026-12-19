#!/usr/bin/env python3
"""How bright the stars are against the nebula, on a finished JPEG (owner 2026-11-28: "the star /
dust split in the pipeline to probably proportion the star brightness in respects to the nebula
brightness. Having the stars too bright takes away from the nebula").

    star level   the median peak of the detected stars over their local background (a 15 px
                 median, which holds no stars), on the luminance
    nebula level the bright end of the star-free picture (99th percentile of the 15 px median)
                 over its sky (its 10th percentile)
    ratio        star level / nebula level: over 1, a typical star outshines the nebula's
                 bright parts

    python tools/star_nebula_ratio.py <jpg> [...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np


def measure(path: Path, long_side: int = 1600) -> dict:
    im = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    s = long_side / max(im.shape[:2])
    if s < 1:
        im = cv2.resize(im, (int(im.shape[1] * s), int(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
    L = im.astype(np.float32).mean(axis=2) / 255.0
    bg = cv2.medianBlur((L * 255).astype(np.uint8), 15).astype(np.float32) / 255.0
    exc = L - bg
    sig = 1.4826 * float(np.median(np.abs(exc - np.median(exc)))) or 1e-3
    peaks = (exc == cv2.dilate(exc, np.ones((5, 5), np.uint8))) & (exc > 6 * sig)
    stars = exc[peaks]
    sky = float(np.percentile(bg, 10))
    neb = float(np.percentile(bg, 99)) - sky
    star = float(np.median(stars)) if stars.size else 0.0
    bright = float(np.percentile(stars, 90)) if stars.size else 0.0
    return {"stars": int(stars.size), "star": star, "bright_star": bright, "nebula": neb,
            "ratio": star / max(neb, 1e-3), "bright_ratio": bright / max(neb, 1e-3)}


if __name__ == "__main__":
    for a in sys.argv[1:]:
        m = measure(Path(a))
        print(f"{Path(a).name:44s} stars {m['stars']:5d}  star {m['star']:.3f}  nebula {m['nebula']:.3f}  "
              f"ratio {m['ratio']:.2f}  bright-star ratio {m['bright_ratio']:.2f}")
