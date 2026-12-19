#!/usr/bin/env python3
"""The star catalogue the dome's frames are matched with, and the one curve each frame needs.

Owner 2026-12-14: "make the sky dome renderer extremely good at matching seams". Measured that day on 583 overlaps: the
sky levels agreed (0.85 of 255), but the SAME STARS were 1.7 times brighter in one photo than in its neighbour (median;
up to 7), because every photo has a stretch of its own. A frame then stands out as a rectangle however its edge fades.

A stretch (Siril's and the Seestar's alike) is a midtones curve. Counted from the sky level its inverse is
    light = gain * e / (1 - k * e)            e = what the picture shows above its sky
so a frame has two numbers, gain and k. They are read off the frame's own stars: with the right k the light of a star is
in proportion to its catalogue brightness from the faint ones to the bright, and the proportion is the gain. Putting every
frame through its inverse and then through ONE common curve gives each star one brightness wherever it was photographed.
The three channels are scaled together, so no colour changes.

Catalogue: ASTAP's D50 (Gaia), read straight from its .1476 files.
"""
from __future__ import annotations

import math
import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

ASTAP = Path(os.environ.get("ASTAP_DIR") or r"C:\Program Files\astap")


def read_tile(p: Path, limit: int | None = None) -> np.ndarray:
    """[ra, dec, mag] (radians, magnitudes), brightest first. 5 bytes a star: ra (3), dec (2 low bytes); a record whose ra
    is FFFFFF is a header for those after it: dec's high byte and the magnitude."""
    b = np.fromfile(p, np.uint8)
    n = int(b[109])
    r = b[110:110 + (len(b) - 110) // n * n].reshape(-1, n).astype(np.int64)
    if limit:
        r = r[:limit]
    ra = r[:, 0] | r[:, 1] << 8 | r[:, 2] << 16
    head = ra == 0xFFFFFF
    at = np.maximum.accumulate(np.where(head, np.arange(len(r)), 0))
    hi, mag = r[at, 3] - 128, (r[at, 4] - 16) / 10.0
    dec = (hi << 16) + (r[:, 4] << 8) + r[:, 3]
    k = ~head
    return np.column_stack([ra[k] * (2 * math.pi / (2 ** 24 - 1)), dec[k] * (math.pi / 2 / (128 * 65536 - 1)), mag[k]])


def _vec(ra, dec):
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], -1)


@lru_cache(1)
def _index():
    out = []
    for p in sorted(ASTAP.glob("d50_*.1476")):
        s = read_tile(p, 400)
        v = _vec(s[:, 0], s[:, 1])
        c = v.mean(0)
        c /= np.linalg.norm(c)
        out.append((p, c, float(np.arccos(np.clip(v @ c, -1, 1)).max()) + 0.01))
    return out


@lru_cache(64)
def _tile(p: Path, top: float) -> np.ndarray:
    s = read_tile(p)
    return s[s[:, 2] <= top]


def stars(centre: np.ndarray, radius: float, top: float = 14.0) -> np.ndarray:
    near = [_tile(p, top) for p, c, r in _index() if math.acos(min(1, max(-1, float(c @ centre)))) < radius + r]
    if not near:
        return np.zeros((0, 3))
    s = np.vstack(near)
    return s[_vec(s[:, 0], s[:, 1]) @ centre > math.cos(radius)]


def light(e: np.ndarray, k: float) -> np.ndarray:
    return e / np.maximum(1 - k * e, 0.02)


def fit_frame(rgb: np.ndarray, valid: np.ndarray, x, y, mag, arcsec: float) -> dict | None:
    """gain and k of one frame. rgb 0-1; x, y = catalogue stars in its pixels."""
    L = rgb.mean(2).astype(np.float32)
    h, w = L.shape
    R = max(3, round(15.0 / arcsec))                           # 15" holds the star, whatever the seeing
    B = R * 3
    ok = (x > B + 2) & (x < w - B - 3) & (y > B + 2) & (y < h - B - 3)
    x, y, mag = x[ok], y[ok], mag[ok]
    # alone in its circle: nothing within 1.5 magnitudes inside 2.2 radii
    o = np.argsort(mag)
    x, y, mag = x[o], y[o], mag[o]
    if len(x) < 40:
        return None
    grid: dict = {}
    for i, (a, b) in enumerate(zip((x // (2.2 * R)).astype(int), (y // (2.2 * R)).astype(int))):
        grid.setdefault((a, b), []).append(i)
    keep = []
    for i in range(len(x)):
        a, b = int(x[i] // (2.2 * R)), int(y[i] // (2.2 * R))
        near = [j for da in (-1, 0, 1) for db in (-1, 0, 1) for j in grid.get((a + da, b + db), ())
                if j != i and mag[j] < mag[i] + 1.5 and (x[j] - x[i]) ** 2 + (y[j] - y[i]) ** 2 < (2.2 * R) ** 2]
        if not near:
            keep.append(i)
        if len(keep) >= 2500:
            break
    x, y, mag = x[keep], y[keep], mag[keep]
    g = np.arange(-B, B + 1)
    gx, gy = np.meshgrid(g, g)
    rr = np.hypot(gx, gy)
    core, ring = rr <= R, (rr > 1.7 * R) & (rr <= B)
    xi, yi = np.round(x).astype(int), np.round(y).astype(int)
    cut = L[yi[:, None, None] + gy, xi[:, None, None] + gx]
    good = valid[yi[:, None, None] + gy, xi[:, None, None] + gx].all((1, 2))
    sky = np.median(cut[:, ring], 1)
    c = cut[:, core] - sky[:, None]
    noise = np.median(np.abs(cut[:, ring] - sky[:, None]), 1) * 1.4826
    peak = cut[:, core].max(1)
    full = min(0.97, float(np.percentile(L[valid], 99.995)))   # where this frame is white
    good &= (c.sum(1) > 6 * noise * math.sqrt(core.sum())) & (peak < 0.88 * full) & (peak - sky > 5 * noise)
    if good.sum() < 25:
        return None
    c, mag, peak = c[good], mag[good], peak[good]
    best = None
    for k in np.concatenate([[0], np.linspace(0.1, 0.985, 60)]) / full:
        f = light(c, k).sum(1)
        r = np.log10(np.maximum(f, 1e-9)) + 0.4 * mag
        m = np.median(r)
        s = 1.4826 * np.median(np.abs(r - m))
        u = np.abs(r - m) < 3 * s + 1e-6
        # the proportion must hold at every brightness: bright and faint halves agree
        sl = np.polyfit(mag[u], r[u], 1)[0] if u.sum() > 20 else 9
        cost = abs(sl)
        if best is None or cost < best[0]:
            best = (cost, float(k), float(m), float(s), int(u.sum()), float(sl))
    return {"k": best[1], "gain": best[2], "scatter": best[3], "stars": best[4], "slope": best[5], "full": full,
            "mags": [float(np.percentile(mag, 5)), float(np.percentile(mag, 95))]}
