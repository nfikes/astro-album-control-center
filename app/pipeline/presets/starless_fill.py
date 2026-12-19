"""Colour under removed stars (owner 2026-12-07, NGC 6960: "I want to preserve the faint details but I feel like there
is color murk noise").

Cause, measured on NGC 6960's starless ('tone' stage, sky = darkest 40%, colour across the gas axis at 4-16 px): where
StarNet removed a star the colour noise is 0.40-0.42, 6+ px from any star 0.37. The pre-stretch colour cleaner
(--pre-stretch-condition 2) brings the far sky down to 0.26 but the star spots stay at 0.40: that colour is not in the
data, StarNet paints it when it fills the hole. In a Milky Way field 22% of the sky is star spots and 91% is within 6 px
of one, so the fill colour IS the sky's colour murk there; a galaxy field has few stars, which is why its sky is black.

Fix at the cause: inside each star spot the starless keeps StarNet's brightness, and its colour (each channel's offset
from the channel mean) is taken from the measured sky round the spot (normalized convolution of the non-star pixels).
The channel mean is kept exactly; nothing outside star spots changes; one rule for every star.
"""
from __future__ import annotations

import cv2
import numpy as np


def _nc(d: np.ndarray, w: np.ndarray, s: float):
    num = np.stack([cv2.GaussianBlur(d[..., c] * w, (0, 0), s) for c in range(d.shape[2])], -1)
    den = cv2.GaussianBlur(w, (0, 0), s)
    return num / np.maximum(den, 1e-6)[..., None], den


def fill_colour(starless: np.ndarray, stars: np.ndarray, strength: float = 1.0, log=print) -> np.ndarray:
    S = stars.max(axis=2).astype(np.float32)
    med = float(np.median(S)); mad = float(np.median(np.abs(S - med))) * 1.4826
    thr = max(0.03, med + 6 * mad)                       # above StarNet's carpet in the star layer
    m = np.clip(S / thr, 0, 1)
    m = np.maximum(m, cv2.dilate(m, np.ones((3, 3), np.uint8)))          # the spot's 1 px rim too
    m = cv2.GaussianBlur(m, (0, 0), 0.7)
    x = starless.astype(np.float32)
    Y = x.mean(axis=2, keepdims=True)
    d = x - Y                                            # colour: sums to zero over the channels
    w = (1.0 - m) ** 2
    near, wn = _nc(d, w, 4.0)
    far, _ = _nc(d, w, 16.0)                             # big spots: the wider ring
    k = np.clip((wn - 0.05) / 0.15, 0, 1)[..., None]
    fill = k * near + (1 - k) * far
    a = (strength * m)[..., None]
    out = Y + (1 - a) * d + a * fill

    def noise(img, msk):
        dd = img - img.mean(axis=2, keepdims=True)
        b = np.stack([cv2.GaussianBlur(dd[..., c], (0, 0), 2) - cv2.GaussianBlur(dd[..., c], (0, 0), 8) for c in range(3)], -1)
        return float(np.median(np.abs(b).sum(axis=2)[msk]))
    Ls = cv2.GaussianBlur(Y[..., 0], (0, 0), 16)
    sky = Ls < np.percentile(Ls, 40)
    spot, away = sky & (m > 0.5), sky & (cv2.dilate((m > 0.05).astype(np.uint8), np.ones((13, 13), np.uint8)) == 0)
    if spot.sum() > 100 and away.sum() > 100:
        log(f"  starless fill colour {strength:g}: star spots {100 * float((m > 0.5).mean()):.1f}% of the frame; sky colour "
            f"noise 4-16 px at star spots {noise(x, spot):.4f} -> {noise(out, spot):.4f} (sky away from stars "
            f"{noise(x, away):.4f}); channel mean kept (except where clipped at black)")
    else:
        log(f"  starless fill colour {strength:g}: star spots {100 * float((m > 0.5).mean()):.1f}% of the frame")
    return np.clip(out, 0, None).astype(np.float32)
