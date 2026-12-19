#!/usr/bin/env python3
"""Local-structure sensors: the defects a whole-frame statistic cannot see (owner 2026-12-13: "My annotations on images
should train the image sensors so they can see these defects too").

image_sensors.sense() reads the frame as sky / nebula / stars in bulk. The owner's pins point at things that live in a
few hundred pixels: a ring round a star ("halos around stars", "strong halos"), a band along one edge ("Edge anomaly",
"strange edge"), a corner ("corner", "edges and corner defect"), straight lines and shapes ("Lines", "geometric
shapes."). These read them, on the 8-bit picture as shipped (full resolution, no rescale):

  halo_light    bright stars' near ring (8-16 px) above their far ring (28-44 px), in sky-noise units, 80th percentile
                of the 40 brightest separated stars: a pale disc round stars
  halo_dark     the deepest dip of the near rings (4-16 px, ring by ring) below the far ring, same units, 80th percentile
                (positive = a dark moat round stars; StarNet's hole not refilled)
  edge_band     the strongest step between a 24 px border band and the band 48-120 px inside it, over 4 sides, in sky
                noise units (a frame edge that is brighter, darker or a different colour)
  corner_excess the strongest 160 px corner box against its two neighbouring edge boxes, sky-noise units
  halo_*_ratio  the same ring measures as a share of the star's own core excess (a natural star's 8-16 px wing is a
                tiny share of its core; a pale disc is not), so bright-nebula fields with big stars do not read as halos
  (a straight-line detector was tried 12-13 and found nothing on any photo, flagged or clean: not a sensor yet)

at(bgr, x, y) reads the same quantities in a 120 px neighbourhood of one point (a pin), for the pin check in
tools/defect_training.py.
"""
from __future__ import annotations

import cv2
import numpy as np

NEAR, FAR = (8, 16), (28, 44)
DIP_RINGS = ((4, 7), (7, 10), (10, 13), (13, 16))
N_STARS, SEP, BORDER = 40, 48, 60


def _lum(bgr: np.ndarray) -> np.ndarray:
    return bgr[..., :3].astype(np.float32).mean(2)


def _noise(L: np.ndarray) -> float:
    hp = L - cv2.GaussianBlur(L, (0, 0), 2.0)
    return float(max(1.4826 * np.median(np.abs(hp - np.median(hp))), 0.25))


def _rings(L: np.ndarray, x: int, y: int) -> tuple[float, float] | None:
    r0 = FAR[1] + 1
    if not (r0 <= x < L.shape[1] - r0 and r0 <= y < L.shape[0] - r0):
        return None
    patch = L[y - r0:y + r0 + 1, x - r0:x + r0 + 1]
    yy, xx = np.mgrid[-r0:r0 + 1, -r0:r0 + 1]
    rr = np.hypot(xx, yy)
    far = patch[(rr >= FAR[0]) & (rr <= FAR[1])]
    f_med = float(np.median(far))
    f_sig = float(max(1.4826 * np.median(np.abs(far - f_med)), 0.5))
    near = float(np.median(patch[(rr >= NEAR[0]) & (rr <= NEAR[1])]))
    dip = min(float(np.median(patch[(rr >= a) & (rr < b)])) for a, b in DIP_RINGS)
    core = max(float(patch[rr <= 1.5].mean()) - f_med, 1.0)
    return (near - f_med) / f_sig, (f_med - dip) / f_sig, (near - f_med) / core, (f_med - dip) / core


def _bright_stars(L: np.ndarray, n: int = N_STARS) -> list[tuple[int, int]]:
    sm = cv2.GaussianBlur(L, (0, 0), 1.5)
    mx = cv2.dilate(sm, np.ones((9, 9), np.uint8))
    sky, sig = float(np.median(sm)), _noise(L)
    ys, xs = np.nonzero((sm == mx) & (sm > sky + 12 * sig))
    order = np.argsort(-sm[ys, xs])
    keep: list[tuple[int, int]] = []
    for i in order:
        x, y = int(xs[i]), int(ys[i])
        if not (BORDER <= x < L.shape[1] - BORDER and BORDER <= y < L.shape[0] - BORDER):
            continue
        if all((x - a) ** 2 + (y - b) ** 2 >= SEP ** 2 for a, b in keep):
            keep.append((x, y))
            if len(keep) >= n:
                break
    return keep


def halos(L: np.ndarray) -> dict:
    vals = [r for r in (_rings(L, x, y) for x, y in _bright_stars(L)) if r is not None]
    keys = ("halo_light", "halo_dark", "halo_light_ratio", "halo_dark_ratio")
    if len(vals) < 5:
        return {k: float("nan") for k in keys}
    a = np.array(vals)
    return {k: float(np.percentile(a[:, i], 80)) for i, k in enumerate(keys)}


def edges(bgr: np.ndarray, L: np.ndarray) -> dict:
    sig = _noise(L)
    lab = cv2.cvtColor(bgr[..., :3], cv2.COLOR_BGR2LAB).astype(np.float32)
    H, W = L.shape
    steps = []
    for side in range(4):
        if side == 0:
            o, i = np.s_[:24, :], np.s_[48:120, :]
        elif side == 1:
            o, i = np.s_[H - 24:, :], np.s_[H - 120:H - 48, :]
        elif side == 2:
            o, i = np.s_[:, :24], np.s_[:, 48:120]
        else:
            o, i = np.s_[:, W - 24:], np.s_[:, W - 120:W - 48]
        dl = abs(float(np.median(L[o])) - float(np.median(L[i])))
        dc = float(np.hypot(np.median(lab[..., 1][o]) - np.median(lab[..., 1][i]),
                            np.median(lab[..., 2][o]) - np.median(lab[..., 2][i])))
        steps.append(max(dl, dc) / sig)
    c, corners = 160, []
    for cy, cx in ((0, 0), (0, W - c), (H - c, 0), (H - c, W - c)):
        box = float(np.median(L[cy:cy + c, cx:cx + c]))
        ny = cy + c if cy == 0 else cy - c
        nx = cx + c if cx == 0 else cx - c
        ref = (float(np.median(L[ny:ny + c, cx:cx + c])) + float(np.median(L[cy:cy + c, nx:nx + c]))) / 2
        corners.append(abs(box - ref) / sig)
    return {"edge_band": float(max(steps)), "corner_excess": float(max(corners))}


def sense(bgr: np.ndarray) -> dict:
    L = _lum(bgr)
    return {**halos(L), **edges(bgr, L)}


def at(bgr: np.ndarray, x: float, y: float, r: int = 60) -> dict:
    """The local sensors round one point: the brightest star within r px (its rings), and the patch's own texture."""
    L = _lum(bgr)
    H, W = L.shape
    x0, x1, y0, y1 = max(int(x) - r, 0), min(int(x) + r + 1, W), max(int(y) - r, 0), min(int(y) + r + 1, H)
    patch = cv2.GaussianBlur(L[y0:y1, x0:x1], (0, 0), 1.5)
    py, px = np.unravel_index(int(np.argmax(patch)), patch.shape)
    ring = _rings(L, x0 + int(px), y0 + int(py))
    sig = _noise(L)
    hp = L[y0:y1, x0:x1] - cv2.GaussianBlur(L[y0:y1, x0:x1], (0, 0), 2.0)
    border = min(x, y, W - 1 - x, H - 1 - y)
    nan = float("nan")
    return {"ring_light": ring[0] if ring else nan, "ring_dark": ring[1] if ring else nan,
            "ring_light_ratio": ring[2] if ring else nan, "ring_dark_ratio": ring[3] if ring else nan,
            "texture": float(hp.std() / sig), "level": float((np.median(L[y0:y1, x0:x1]) - np.median(L)) / sig),
            "border_px": float(border)}


if __name__ == "__main__":
    import sys
    for f in sys.argv[1:]:
        im = cv2.imdecode(np.fromfile(f, np.uint8), 1)
        print(f, {k: round(v, 2) for k, v in sense(im).items()})
