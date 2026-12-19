"""Haze relief (owner 2026-12-04, recipe book "haze_relief"; built 2026-12-07 on M 33's blue star).

Haze = a star that refuses to drop off. StarNet keeps a bright star's core and leaves the round glow round it in the
STARLESS layer, so the stretch, saturation and sharpen treat it as nebula and boost it. On M 33 a blue star's glow
read wing chroma 31.5 round a near-white core (the star limit is 6.5): the star-layer limiter could not reach it.

The step hands that round glow back to the star layer, so the star steps that already exist own it: the star
colour toward grey, the wing-chroma limit, and the star dynamic-range curve (which shrinks it). The composite is
unchanged at the moment of the hand-back (screen blend solved exactly); only the star steps then change it.

Per bright star (from the star layer):
  * the starless round it, minus a plane fitted to a far ring (the galaxy or nebula slope under the star);
  * rings x 12 sectors, per-channel medians; a ring's haze is its 2nd-LOWEST sector -- haze is round, so it is in
    every sector, while a nebula knot or arm beside the star is in a few (the Trapezium caveat of 11-30);
  * made non-increasing outward (from the outside in), never more than the pixel's own excess.
One rule for every bright star; the sky and the subject away from stars are not touched (no zones).
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

NSEC = 12


def _stars(stars: np.ndarray, top: int):
    L = cv2.GaussianBlur(stars.mean(axis=2).astype(np.float32), (0, 0), 1.0)
    n, lbl, st, _ = cv2.connectedComponentsWithStats((L > 0.25).astype(np.uint8))
    out = []
    for i in range(1, n):
        if st[i, 4] < 12:
            continue
        x0, y0, w, h = st[i, :4]
        sub = np.where(lbl[y0:y0 + h, x0:x0 + w] == i, L[y0:y0 + h, x0:x0 + w], 0)
        yy, xx = np.unravel_index(int(np.argmax(sub)), sub.shape)
        out.append((float(sub.sum()), x0 + xx, y0 + yy, float(np.sqrt(st[i, 4] / np.pi))))
    out.sort(reverse=True)
    return out[:top]


def relieve(starless: np.ndarray, stars: np.ndarray, strength: float, top: int = 60, log=print):
    """Move `strength` of each bright star's round haze from the starless into the star layer (screen-exact)."""
    H, W = starless.shape[:2]
    haze = np.zeros_like(starless, dtype=np.float32)
    found = _stars(stars, top)
    rep = []
    for flux, x, y, rc in found:
        R = int(np.clip(10 * rc, 20, 200))
        y0, y1, x0, x1 = max(0, y - R - 8), min(H, y + R + 9), max(0, x - R - 8), min(W, x + R + 9)
        win = starless[y0:y1, x0:x1].astype(np.float32)
        Y, X = np.mgrid[y0:y1, x0:x1]
        dx, dy = (X - x).astype(np.float32), (Y - y).astype(np.float32)
        r = np.hypot(dx, dy)
        far = (r >= R) & (r < R + 8)
        if far.sum() < 50:
            continue
        A = np.stack([np.ones(int(far.sum())), dx[far], dy[far]], 1)
        plane = np.stack([np.linalg.lstsq(A, win[..., c][far], rcond=None)[0] @ np.stack([np.ones_like(dx), dx, dy]).reshape(3, -1)
                          for c in range(3)], -1).reshape(win.shape)
        ex = win - plane
        edges = np.unique(np.round(np.concatenate([[0], np.geomspace(1, R, 36)])).astype(int))
        ring = np.digitize(r, edges) - 1                      # 0 .. len(edges)-2 inside R
        inside = r < R
        sec = ((np.arctan2(dy, dx) + np.pi) / (2 * np.pi) * NSEC).astype(int) % NSEC
        lab = np.where(inside, ring * NSEC + sec + 1, 0)
        nr = len(edges) - 1
        idx = np.arange(1, nr * NSEC + 1)
        cnt = ndimage.sum(inside, lab, idx).reshape(nr, NSEC)
        hz = np.zeros((nr, 3), np.float32)
        for c in range(3):
            med = np.asarray(ndimage.median(ex[..., c], lab, idx), np.float32).reshape(nr, NSEC)
            med[cnt < 1] = np.nan
            srt = np.sort(med, axis=1)                        # NaNs last
            ok = (~np.isnan(med)).sum(axis=1) >= 8            # a ring cut by the frame edge needs 8 of 12 sectors
            hz[:, c] = np.where(ok, np.nan_to_num(srt[:, 1]), 0)
        # non-increasing outward, built from the OUTSIDE in: the core rings (too few pixels for 8 sectors, or StarNet's
        # dark/white core residue) take the ring outside them instead of cutting the whole profile to zero
        hz = np.maximum.accumulate(np.clip(hz, 0, None)[::-1], axis=0)[::-1]
        if float(hz.max()) < 0.01:                            # under ~2.5/255: nothing to relieve
            continue
        mid = 0.5 * (edges[:-1] + edges[1:]).astype(np.float32)
        h = np.stack([np.interp(r, np.append(mid, R), np.append(hz[:, c], 0), right=0) for c in range(3)], -1)
        h = np.minimum(h, np.clip(ex, 0, None))
        haze[y0:y1, x0:x1] = np.maximum(haze[y0:y1, x0:x1], h)
        r10 = float(np.interp(0.1 * hz.max(), hz.max(axis=1)[::-1], mid[::-1]))
        rep.append((float(hz.max()), x, y, r10, hz[0]))
    if not rep:
        log(f"  haze relief: no round haze over 0.01 round {len(found)} bright stars -- nothing moved")
        return starless, stars
    h = (strength * haze).astype(np.float32)
    s2 = np.clip(starless - h, 0, 1)
    st2 = 1.0 - (1.0 - starless) * (1.0 - stars) / np.maximum(1.0 - s2, 1e-6)  # composite unchanged (screen)
    st2 = np.clip(st2, 0, 1).astype(np.float32)
    rep.sort(reverse=True)
    top3 = "; ".join(f"({x},{y}) {a:.3f} to {r10:.0f} px, inner RGB {c0[2]:.3f}/{c0[1]:.3f}/{c0[0]:.3f}"
                     for a, x, y, r10, c0 in rep[:3])
    log(f"  haze relief {strength:.2f}: round haze moved to the star layer at {len(rep)} of {len(found)} bright stars "
        f"({np.mean(h.max(axis=2) > 0.002):.2%} of the frame); strongest: {top3}")
    return s2.astype(np.float32), st2
