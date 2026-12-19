#!/usr/bin/env python3
"""Saturated star cores get their star's own colour back (candidate, row 19c; uniform_noise
--star-core-colour, off by default).

Owner 2026-11-26: the stars "should get some love too ... recalibrating star colors". A
bright star's core clips to white in the stretch while its unsaturated edge keeps the star's
colour, so the eye reads a white dot in a coloured ring. On the STAR LAYER (before the
screen; the starless layer is never touched): each clipped core (all three channels at or
above CLIP) takes the hue and chroma of its own unsaturated edge (the ring 2-6 px outside
the core where the layer is between 20% and 80% of white), luminance kept. A core with no
clean edge (a neighbour, the frame edge) is left alone.
"""
from __future__ import annotations

import cv2
import numpy as np

CLIP = 0.95


def colour_cores(stars: np.ndarray, log=print) -> np.ndarray:
    if float(stars.max()) < CLIP:
        log("  star cores: no clipped core in the star layer")
        return stars
    core = (stars.min(axis=2) >= CLIP).astype(np.uint8)
    n, lab_id, st, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
    if n <= 1:
        log("  star cores: no clipped core in the star layer")
        return stars
    lab = cv2.cvtColor(np.clip(stars, 0, 1).astype(np.float32), cv2.COLOR_BGR2Lab)
    L = stars.mean(axis=2)
    out_lab = lab.copy()
    done, c_before, c_after = 0, [], []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area > 4000:                                   # not a star core (a saturated blob)
            continue
        pad = 8
        y0, y1 = max(0, y - pad), min(stars.shape[0], y + h + pad)
        x0, x1 = max(0, x - pad), min(stars.shape[1], x + w + pad)
        m = (lab_id[y0:y1, x0:x1] == i).astype(np.uint8)
        ring = (cv2.dilate(m, np.ones((13, 13), np.uint8)) - cv2.dilate(m, np.ones((5, 5), np.uint8))) > 0
        Lw = L[y0:y1, x0:x1]
        edge = ring & (Lw > 0.2) & (Lw < 0.8)
        if edge.sum() < 6:
            continue
        a_e = float(np.median(lab[y0:y1, x0:x1, 1][edge]))
        b_e = float(np.median(lab[y0:y1, x0:x1, 2][edge]))
        sel = m > 0
        c_before.append(float(np.hypot(lab[y0:y1, x0:x1, 1][sel], lab[y0:y1, x0:x1, 2][sel]).mean()))
        out_lab[y0:y1, x0:x1, 1][sel] = a_e
        out_lab[y0:y1, x0:x1, 2][sel] = b_e
        c_after.append(float(np.hypot(a_e, b_e)))
        done += 1
    if not done:
        log(f"  star cores: {n - 1} clipped core(s), none with a clean edge to take colour from")
        return stars
    out = np.clip(cv2.cvtColor(out_lab, cv2.COLOR_Lab2BGR), 0, 1).astype(np.float32)
    # luminance kept: rescale each core pixel to its old brightness
    sel = core > 0
    old, new = stars.mean(axis=2), out.mean(axis=2)
    k = np.where(sel & (new > 1e-6), old / np.maximum(new, 1e-6), 1.0)[..., None]
    out = np.where(sel[..., None], np.clip(out * k, 0, 1), stars).astype(np.float32)
    log(f"  star cores: {done} of {n - 1} clipped cores took their own edge's colour; core chroma "
        f"{np.median(c_before):.2f} -> {np.median(c_after):.2f} (median)")
    return out
