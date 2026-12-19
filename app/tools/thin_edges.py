"""Thin stack edges SEEN in the picture, where the signature goes (owner 2026-12-13, NGC 2244 review: "that border
artifact is making it hard to see my signature").

The review crop measures coverage from the registration record, but a review photo can be an ASIP 3 render stacked on
an older pin (NGC 2244: stacked 12-12 on the old pin, re-pinned 12-13 06:19), so its thin edges sit elsewhere. A thin
edge is noisy (few frames, no averaging) in fine colour; nebulosity and galaxies are smooth in colour at 1 px.

tile_noise(bgr)      fine colour noise per 40 px tile
corner_mask(bgr)     border-connected noisy tiles inside the signature corner (bottom 25%, right 20%)
edge_mask(bgr)       border-connected noisy tiles anywhere on the border (per photo only, see edge_mask)
"""
from __future__ import annotations

import cv2
import numpy as np

T = 40


def tile_noise(bgr: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    a, b = lab[..., 1], lab[..., 2]
    hp = np.hypot(a - cv2.GaussianBlur(a, (0, 0), 1.0), b - cv2.GaussianBlur(b, (0, 0), 1.0))
    H, W = hp.shape
    th, tw = H // T, W // T
    return np.median(hp[:th * T, :tw * T].reshape(th, T, tw, T), axis=(1, 3))


def _border_noise(bgr: np.ndarray, k: float, min_tiles: int) -> tuple[np.ndarray, np.ndarray]:
    n = tile_noise(bgr)
    bad = (n > k * float(np.median(n))).astype(np.uint8)
    cnt, lab, stats, _ = cv2.connectedComponentsWithStats(bad, connectivity=4)
    th, tw = n.shape
    keep = np.zeros_like(bad)
    for i in range(1, cnt):
        x, y, w, h, area = stats[i]
        if area >= min_tiles and (x == 0 or y == 0 or x + w == tw or y + h == th):
            keep[lab == i] = 1
    return keep, n


def _full(bgr: np.ndarray, keep: np.ndarray) -> np.ndarray:
    th, tw = keep.shape
    full = np.zeros(bgr.shape[:2], bool)
    full[:th * T, :tw * T] = np.kron(keep, np.ones((T, T), np.uint8)).astype(bool)
    return full


def edge_mask(bgr: np.ndarray, k: float = 2.0, min_tiles: int = 3) -> np.ndarray:
    """Thin-edge noise anywhere on the border, full resolution: the same test as corner_mask without the corner limit.
    For the photos the owner denied for an edge streak only (pipelines.THIN_EDGES_EVERYWHERE): album-wide on 12-18 it
    changed 5 of 31 ASIP 3 crops, M 31's to no crop at all (34% kept) and three uncropped photos to 58-89% crops over a
    few stray tiles, so it is not the default. NGC 6791: 10.6% of the frame, kept 61% -> 55% with none of it inside."""
    keep, _ = _border_noise(bgr, k, min_tiles)
    return _full(bgr, keep)


def corner_mask(bgr: np.ndarray, k: float = 2.0, min_tiles: int = 3) -> np.ndarray:
    """Thin-edge noise in the SIGNATURE corner (bottom 25%, right 20%) only, full resolution. A tile is noisy when its
    fine colour noise is > k x the frame's median tile; a noisy region counts only if it touches the frame border.
    Nebulosity and galaxies are smooth in colour at 1 px, so this does not fire on the subject (tested 12-13 on every
    ASIP 3 main: only NGC 2244's wedge reaches the signature corner)."""
    keep, _ = _border_noise(bgr, k, min_tiles)
    th, tw = keep.shape
    keep[:int(th * 0.75), :] = 0
    keep[:, :int(tw * 0.80)] = 0
    return _full(bgr, keep)
