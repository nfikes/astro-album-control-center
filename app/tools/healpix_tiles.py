"""HEALPix in one file: the continuous face mapping (healpix_base xyf2loc / loc2xyf) the sky dome's tiles use.

Owner 2026-12-13: the new dome must be "one big picture rendered in sections the way nasa does it" with "empty sections
[having an] alpha mask so that they are see through". NASA/CDS skies (HiPS) cut the sphere into HEALPix faces: 12 equal-
area base faces, each split 2^k x 2^k at order k. A tile is (order k, face f, tx, ty); its pixel (col i, row j) of T
is the face point x = (tx + (i + 0.5) / T) / 2^k, y = (ty + (j + 0.5) / T) / 2^k. sky_dome.js uses the same two
functions (xyf2ang) to place each tile's mesh, so Python and JS agree by construction.

Angles: phi = right ascension (radians, 0..2pi), z = sin(declination).
    python tools/healpix_tiles.py        round-trip self-test (exit 0 when every point returns to itself)
"""
from __future__ import annotations

import math
import sys

import numpy as np

JRLL = np.array([2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4], np.float64)
JPLL = np.array([1, 3, 5, 7, 0, 2, 4, 6, 1, 3, 5, 7], np.float64)
HALFPI = math.pi / 2


def xyf2ang(x, y, f):
    """Face coordinates (x, y in [0, 1], face 0..11) -> (ra, dec) radians. Vectorised."""
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    f = np.broadcast_to(np.asarray(f), x.shape)
    jr = JRLL[f] - x - y
    nr = np.where(jr < 1, jr, np.where(jr > 3, 4 - jr, 1.0))
    z = np.where(jr < 1, 1 - nr * nr / 3, np.where(jr > 3, nr * nr / 3 - 1, (2 - jr) * 2 / 3))
    tmp = JPLL[f] * nr + x - y
    tmp = np.where(tmp < 0, tmp + 8, tmp)
    tmp = np.where(tmp >= 8, tmp - 8, tmp)
    phi = np.where(nr < 1e-15, 0.0, (0.5 * HALFPI * tmp) / np.maximum(nr, 1e-15))
    return np.mod(phi, 2 * math.pi), np.arcsin(np.clip(z, -1, 1))


def ang2xyf(ra, dec):
    """(ra, dec) radians -> (x, y, face). Vectorised."""
    phi, z = np.asarray(ra, np.float64), np.sin(np.asarray(dec, np.float64))
    za = np.abs(z)
    tt = np.mod(phi / HALFPI, 4.0)
    # equatorial
    jp, jm = 0.5 + tt - 0.75 * z, 0.5 + tt + 0.75 * z
    ifp, ifm = np.floor(jp).astype(int), np.floor(jm).astype(int)
    fe = np.where(ifp == ifm, ifp | 4, np.where(ifp < ifm, ifp, ifm + 8))
    xe, ye = jm - ifm, 1 - (jp - ifp)
    # polar
    ntt = np.minimum(3, np.floor(tt).astype(int))
    tp = tt - ntt
    t2 = np.sqrt(3 * (1 - za))
    jpp, jmp = np.minimum(tp * t2, 1.0), np.minimum((1 - tp) * t2, 1.0)
    north = z >= 0
    fp = np.where(north, ntt, ntt + 8)
    xp = np.where(north, 1 - jmp, jpp)
    yp = np.where(north, 1 - jpp, jmp)
    eq = za <= 2 / 3
    return np.where(eq, xe, xp), np.where(eq, ye, yp), np.where(eq, fe, fp).astype(int)


def tile_pixels(k: int, f: int, tx: int, ty: int, T: int):
    """(ra, dec) of every pixel centre of tile (k, f, tx, ty), shape (T, T), row j = axis 0, column i = axis 1."""
    n = 2 ** k
    i = (np.arange(T) + 0.5) / T
    x = (tx + i[None, :]) / n
    y = (ty + i[:, None]) / n
    return xyf2ang(np.broadcast_to(x, (T, T)), np.broadcast_to(y, (T, T)), f)


def tile_of(ra, dec, k: int):
    """Tile index (face, tx, ty) at order k of each sky point, plus the point's pixel position inside its tile (0..1)."""
    x, y, f = ang2xyf(ra, dec)
    n = 2 ** k
    tx, ty = np.minimum(np.floor(x * n), n - 1).astype(int), np.minimum(np.floor(y * n), n - 1).astype(int)
    return f, tx, ty, x * n - tx, y * n - ty


def pixel_arcsec(k: int, T: int) -> float:
    return math.sqrt(4 * math.pi / (12 * (T * 2 ** k) ** 2)) * 180 / math.pi * 3600


def vec(ra, dec):
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], -1)


def selftest() -> int:
    rng = np.random.default_rng(1)
    ra = rng.uniform(0, 2 * math.pi, 200000)
    dec = np.arcsin(rng.uniform(-1, 1, 200000))
    x, y, f = ang2xyf(ra, dec)
    r2, d2 = xyf2ang(x, y, f)
    err = np.degrees(np.arccos(np.clip((vec(ra, dec) * vec(r2, d2)).sum(-1), -1, 1))) * 3600
    inside = bool(((x >= 0) & (x <= 1) & (y >= 0) & (y <= 1)).all())
    counts = np.bincount(f, minlength=12)
    eq_area = counts.min() / counts.max()
    print(f"round trip: worst {err.max():.2e} arcsec over {ra.size} points; x,y inside [0,1]: {inside}; "
          f"face counts min/max {eq_area:.3f} (equal area -> ~1); order 6 pixel {pixel_arcsec(6, 512):.2f} arcsec")
    ok = err.max() < pixel_arcsec(7, 512) / 100 and inside and eq_area > 0.95     # 1/100 of the finest pixel; a wrong face is degrees
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(selftest())
