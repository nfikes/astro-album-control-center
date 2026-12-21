#!/usr/bin/env python3
"""The sky dome made from raw data: every raw sub, on one scale, added to one sky that only ever gets deeper.

Owner 2026-12-14: "I feel like the sky dome should be made from raw data so that it is as uniform as can be." and "It should
be a lifetime operation where I take my telescope out and at least get a target SNR per quadrant in the sky dome".

A finished photo has a stretch, a sky and a colour balance of its own, so two of them never quite meet. Raw subs do: each
one is the same sky seen through some haze on top of some glow. Both are measured, sub by sub, and taken out; what is left
is the sky itself, in the same unit everywhere, and it adds up.

  measure   each sub by itself, once (data/.raw_sky/subs.sqlite):
              where it lies   its stars matched to Gaia from the header's pointing: a cubic from the sky to its pixels
              how clear       its stars' counts against what Gaia says they are (raw_sky_cat.py), per channel, and over the
                              frame, so a tree or a cloud in one corner weighs nothing there
              how bright the sky, in 18 x 32 cells; the noise; the sharpness
  level     the glow: one smooth surface per sub, all solved together. Where subs of different nights see the same sky, what
            they agree on is the sky, what they do not is glow.
  add       the light itself, into sections of the sky (HEALPix order 7, 512 px, 3.2"/px): running mean and weight,
            IRCUT and LP kept apart. A sub weighs by how much it knows: its clearness squared over its noise squared.
            Satellites go by comparing a dozen subs at a time.
  (draw)    raw_sky_draw.py: one curve for the whole sky.

A sub is added once. The next night only adds. Never prints where the telescope stood.

    python tools/raw_sky.py measure [--only FOLDER,...] [--limit N]
    python tools/raw_sky.py smear [--limit N]      # subs measured before 12-17: add the field turn (same numbers measure stores)
    python tools/raw_sky.py level [--full]
    python tools/raw_sky.py add [--region ra,dec,radius]
    python tools/raw_sky.py report
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import re
import sqlite3
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools")]
import raw_sky_cat as C  # noqa: E402

OUT = C.OUT
DB = Path(os.environ.get("RAW_SKY_DB") or OUT / "subs.sqlite")
STASH = ROOT / "seestar_stash"
# Owner 12-20 ("the dome should use our own sub organization system to make sure it isn't including bad frames"): one
# verdict per sub that the album and the dome both read. path -> {"cover": % of the frame, "mask": hex of a 64 x 36 bit
# grid (row-major, the sub's own rows and columns at 1/30 scale), "why": ...}. Written by a repair, never by `measure`.
OBSTRUCTED = ROOT / "data" / "sub_obstructions.json"
CODE = "m1"                                    # a change to what `measure` stores: raise it
BIN = 7.324 / 3600                             # degrees a pixel, 2 x 2 binned (one pixel of each colour)
W2, H2 = 1080, 1920
CELLX, CELLY = 18, 32                          # sky cells, 60 binned pixels = 7.3'
TX, TY = 6, 10                                 # clearness cells


def wl(p, text):
    print(f"@@WL {p:.0f} {text}", flush=True)


def db() -> sqlite3.Connection:
    OUT.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB, timeout=60)
    c.execute("create table if not exists subs(path text primary key, code text, ok int, night text, filter text, ra real, dec real, rec blob)")
    return c


def subs_on_disk() -> list[str]:
    out = []
    for d in sorted(os.scandir(STASH), key=lambda e: e.name):
        if d.is_dir() and d.name.endswith("_sub"):
            out += sorted(f"{d.name}/{f.name}" for f in os.scandir(d.path) if f.name.lower().endswith(".fit"))
    return out + stacks_on_disk()


def _night(name: str) -> str | None:
    """The observing night (noon to noon, local) of a file named ..._YYYYMMDD-HHMMSS."""
    m = re.search(r"_(\d{8})-(\d{6})", name)
    if not m:
        return None
    from datetime import datetime, timedelta
    return (datetime.strptime(m[1] + m[2], "%Y%m%d%H%M%S") - timedelta(hours=12)).strftime("%Y-%m-%d")


def stacks_on_disk() -> list[str]:
    """The telescope's own stacks where its subs were never kept. Owner 2026-12-16: "I expect the sky dome to be a nearly
    perfect monolithic image of the sky." 2,203 of the dome's 11,687 finest sections had no raw sub, only an album photo
    under the raw layer, with its own curve and its own sky: every such place drew as a box with an edge (M 8's west
    side). A Stacked_*.fit is linear, 16-bit, the mean of its subs (same counts per 10 s as one sub) and carries the
    pointing, so it is measured against Gaia, leveled and poured like a sub; its weight (1 / noise^2) makes 150 subs
    count as about 150. The device saves a stack every so often through a session and each holds the ones before, so
    only the deepest per object, night and filter is taken, and none for a night whose subs are on disk."""
    best: dict = {}
    dirs = {d.name: d for d in os.scandir(STASH) if d.is_dir()}
    for name, d in sorted(dirs.items()):
        if name.endswith("_sub") or "_mosaic" in name:
            continue
        sub = dirs.get(name + "_sub")
        kept = {_night(f.name) for f in os.scandir(sub.path)} if sub else set()
        for f in os.scandir(d.path):
            m = re.match(r"Stacked_(\d+)_.*_(IRCUT|LP)_\d{8}-\d{6}\.fit$", f.name)
            night = _night(f.name)
            if not m or night is None or night in kept:
                continue
            k = (name, night, m[2])
            if int(m[1]) > best.get(k, (0, ""))[0]:
                best[k] = (int(m[1]), f"{name}/{f.name}")
    return sorted(p for _, p in best.values())


# -- one sub ------------------------------------------------------------------------------------------------------------
def read(path: str):
    """(header, raw uint16 [3840, 2160]) with the header's keys this module needs."""
    with open(STASH / path, "rb") as f:
        h, n = {}, 0
        while True:
            b = f.read(2880)
            n += 2880
            if len(b) < 2880:
                raise ValueError("no end of header")
            for i in range(0, 2880, 80):
                k = b[i:i + 8].decode("latin1").strip()
                if k == "END" and h.get("NAXIS") == 3.0 and h.get("NAXIS3") == 3.0:
                    # the telescope's own stack (stacks_on_disk): R, G, B planes, put back into the sensor's GRBG
                    # pattern so that everything after this reads it as it reads a sub
                    a = np.fromfile(f, ">i2", 3 * 3840 * 2160)
                    if a.size != 3 * 3840 * 2160 or (h.get("NAXIS1"), h.get("NAXIS2")) != (2160.0, 3840.0):
                        raise ValueError("not a telescope stack")
                    c = (a.astype(np.int32) + 32768).astype(np.uint16).reshape(3, 3840, 2160)
                    m = np.empty((3840, 2160), np.uint16)
                    m[0::2, 1::2], m[0::2, 0::2] = c[0, 0::2, 1::2], c[1, 0::2, 0::2]
                    m[1::2, 1::2], m[1::2, 0::2] = c[1, 1::2, 1::2], c[2, 1::2, 0::2]
                    return h, m
                if k == "END":
                    a = np.fromfile(f, ">i2", 3840 * 2160)
                    if a.size != 3840 * 2160 or (h.get("NAXIS1"), h.get("NAXIS2")) != (2160.0, 3840.0):
                        raise ValueError("not a telescope sub")
                    return h, (a.astype(np.int32) + 32768).astype(np.uint16).reshape(3840, 2160)
                if b[i + 8:i + 10] == b"= ":
                    v = b[i + 10:i + 80].decode("latin1").split("/")[0].strip()
                    if v.startswith("'"):
                        h[k] = v.strip("' ")
                    else:
                        try:
                            h[k] = float(v)
                        except ValueError:
                            h[k] = v


def binned(a: np.ndarray) -> np.ndarray:
    """GRBG -> [1920, 1080, 3] R G B."""
    f = a.astype(np.float32)
    return np.stack([f[0::2, 1::2], (f[0::2, 0::2] + f[1::2, 1::2]) / 2, f[1::2, 0::2]], -1)


def detect(Y: np.ndarray, n: int = 1500, k: float = 6):
    s = cv2.GaussianBlur(cv2.medianBlur(cv2.resize(Y, None, fx=1 / 8, fy=1 / 8, interpolation=cv2.INTER_AREA), 5), (0, 0), 2)
    d = Y - cv2.resize(s, (Y.shape[1], Y.shape[0]), interpolation=cv2.INTER_LINEAR)
    g = cv2.GaussianBlur(d, (0, 0), 1.0)
    q = g[::7, ::7]
    sg = 1.4826 * float(np.median(np.abs(q - np.median(q)))) + 1e-6
    pk = (g >= cv2.dilate(g, np.ones((7, 7), np.uint8))) & (g > k * sg)
    pk[:6] = pk[-6:] = 0
    pk[:, :6] = pk[:, -6:] = 0
    y, x = np.nonzero(pk)
    o = np.argsort(-g[y, x])[:n]
    y, x = y[o], x[o]
    gy, gx = np.mgrid[-3:4, -3:4]
    c = np.maximum(d[y[:, None, None] + gy, x[:, None, None] + gx], 0)
    dx = dy = np.zeros((len(x), 1, 1))
    for _ in range(4):
        w = np.exp(-((gx - dx) ** 2 + (gy - dy) ** 2) / 4.5) * c
        t = w.sum((1, 2), keepdims=True) + 1e-9
        dx, dy = np.clip((w * gx).sum((1, 2), keepdims=True) / t, -2, 2), np.clip((w * gy).sum((1, 2), keepdims=True) / t, -2, 2)
    rr = ((gx - dx) ** 2 + (gy - dy) ** 2) * np.exp(-((gx - dx) ** 2 + (gy - dy) ** 2) / 18) * c
    size = np.sqrt(rr.sum((1, 2)) / (c.sum((1, 2)) + 1e-9))
    return x + dx[:, 0, 0], y + dy[:, 0, 0], g[y, x] / sg, size


SMEAR_WIN = 4.0          # px: the Gaussian window of the star moments in smear(); measured variances are corrected for it


def smear(Y: np.ndarray, det) -> dict:
    """How far the field turned during the exposure, from the stars alone (owner 2026-12-17: "Sky dome frames near 75
    degrees or higher get weird stars stretching at the corners"). An alt-az mount turns the field about the frame centre,
    fastest near the zenith; in one exposure a star at radius r draws an arc of length theta * r, which adds
    (theta r)^2 / 12 to its variance ALONG the circle and nothing across it. So theta^2 = 12 * median((var_along -
    var_across) / r^2) over the outer stars -- no site, no clock, no pointing needed. Also the centre stars' own variance
    (the star with no arc), which raw_sky_add weighs the arc against."""
    x, y = det[0], det[1]
    H, W = Y.shape
    xi, yi = np.round(x).astype(int), np.round(y).astype(int)
    k = (xi > 9) & (yi > 9) & (xi < W - 10) & (yi < H - 10)
    xi, yi = xi[k][:700], yi[k][:700]
    if len(xi) < 40:
        return {"smear": 0.0, "psf_var": float("nan")}
    gy, gx = np.mgrid[-8:9, -8:9]
    cut = Y[yi[:, None, None] + gy, xi[:, None, None] + gx].astype(np.float64)
    rim = np.concatenate([cut[:, 0], cut[:, -1], cut[:, :, 0], cut[:, :, -1]], 1)
    base = np.median(rim, 1)
    noise = 1.4826 * np.median(np.abs(rim - base[:, None]), 1) + 1e-6
    ok = (cut.max((1, 2)) < 40000) & (cut.max((1, 2)) > base)
    bright = ok & (cut.max((1, 2)) - base > 40 * noise)          # the star's own width: noise in the box would widen it
    cut = cut - base[:, None, None]
    w = np.clip(cut, 0, None) * np.exp(-(gx ** 2 + gy ** 2) / (2 * SMEAR_WIN ** 2))
    s = w.sum((1, 2)) + 1e-9
    mx, my = (w * gx).sum((1, 2)) / s, (w * gy).sum((1, 2)) / s
    dx, dy = gx - mx[:, None, None], gy - my[:, None, None]
    vxx, vyy, vxy = (w * dx * dx).sum((1, 2)) / s, (w * dy * dy).sum((1, 2)) / s, (w * dx * dy).sum((1, 2)) / s
    rx, ry = xi + mx - (W - 1) / 2, yi + my - (H - 1) / 2
    r = np.hypot(rx, ry) + 1e-9
    ux, uy = rx / r, ry / r
    across = vxx * ux * ux + 2 * vxy * ux * uy + vyy * uy * uy       # radial: across the arc
    along = vxx * uy * uy - 2 * vxy * ux * uy + vyy * ux * ux        # tangential: along the arc
    w2 = SMEAR_WIN ** 2                                              # a Gaussian window turns V into V w2 / (V + w2)
    across, along = (v * w2 / np.maximum(w2 - v, 0.05 * w2) for v in (across, along))
    rmax = math.hypot(W / 2, H / 2)
    out, cen = ok & (r > 0.45 * rmax), bright & (r < 0.3 * rmax)
    th2 = 12 * float(np.median((along[out] - across[out]) / r[out] ** 2)) if out.sum() >= 15 else 0.0
    v0 = float(np.median((along[cen] + across[cen]) / 2)) if cen.sum() >= 10 else float("nan")
    return {"smear": math.degrees(math.sqrt(max(th2, 0.0))), "psf_var": v0}


def tan(ra, dec, ra0, dec0):
    r, d, r0, d0 = np.radians(ra), np.radians(dec), math.radians(ra0), math.radians(dec0)
    c = math.sin(d0) * np.sin(d) + math.cos(d0) * np.cos(d) * np.cos(r - r0)
    c = np.where(c > 0.2, c, np.nan)
    return np.degrees(np.cos(d) * np.sin(r - r0) / c), np.degrees((math.cos(d0) * np.sin(d) - math.sin(d0) * np.cos(d) * np.cos(r - r0)) / c)


def poly(x, y, order: int = 3):
    t = [np.ones_like(x), x, y]
    if order >= 2:
        t += [x * x, x * y, y * y]
    if order >= 3:
        t += [x ** 3, x * x * y, x * y * y, y ** 3]
    return np.stack(t, -1)


def solve(h: dict, det) -> dict | None:
    from footprint import header_frame
    F = header_frame(h)
    if not F:
        return None
    x, y, f, _ = det
    cat = C.cone(F["ra"], F["dec"], 2.9, 13.0)
    xi, et = tan(cat["ra"], cat["dec"], F["ra"], F["dec"])
    o = np.argsort(-cat["f"][:, 1])
    n = min(150, len(x))
    if n < 12:
        return None
    X, Y = x[:n] - (W2 - 1) / 2, y[:n] - (H2 - 1) / 2
    best = (0,)
    for top, turns in ((300, np.arange(-2.5, 2.51, 0.5)), (120, np.arange(-180, 180, 0.5))):
        a, b = xi[o[:top]], et[o[:top]]
        for dr in turns:
            r = math.radians(F["rot"] + dr)
            u, v = (a * math.cos(r) + b * math.sin(r)) / BIN, (-a * math.sin(r) + b * math.cos(r)) / BIN
            dx, dy = (X[:, None] - u).ravel(), (Y[:, None] - v).ravel()
            k = (np.abs(dx) < 600) & (np.abs(dy) < 600)
            H = np.histogram2d(dx[k], dy[k], bins=150, range=[[-600, 600]] * 2)[0]
            if H.max() > best[0]:
                i = np.unravel_index(H.argmax(), H.shape)
                best = (int(H.max()), r, i[0] * 8 - 596, i[1] * 8 - 596)
        if best[0] >= max(9, 0.12 * n):
            break
    else:
        return None
    _, r, dx, dy = best
    px = (xi * math.cos(r) + et * math.sin(r)) / BIN + dx + (W2 - 1) / 2
    py = (-xi * math.sin(r) + et * math.cos(r)) / BIN + dy + (H2 - 1) / 2
    from scipy.spatial import cKDTree
    tree = cKDTree(np.column_stack([x, y]))
    co = None
    for reach, order in ((9, 1), (4, 1), (2.5, 2), (1.5, 3), (1.2, 3)):
        k = np.isfinite(px) & (px > -20) & (px < W2 + 20) & (py > -20) & (py < H2 + 20)
        d, j = tree.query(np.column_stack([px[k], py[k]]), distance_upper_bound=reach)
        m = np.isfinite(d)
        if m.sum() < 12:
            return None
        order = order if m.sum() > 60 * order else 1
        P = poly(xi[k][m], et[k][m], order)
        T = np.column_stack([x[j[m]], y[j[m]]])
        w = np.ones(len(P))
        for _ in range(4):
            co = np.linalg.lstsq(P * w[:, None], T * w[:, None], rcond=None)[0]
            e = np.hypot(*(T - P @ co).T)
            s = 1.4826 * np.median(e) + 0.02
            w = 1 / np.maximum(1, e / (1.5 * s))
        px, py = (poly(xi, et, order) @ co).T
    full = np.zeros((10, 2))
    full[:len(co)] = co
    inside = np.isfinite(px) & (px > 8) & (px < W2 - 9) & (py > 8) & (py < H2 - 9)
    return {"ra0": F["ra"], "dec0": F["dec"], "co": full, "rms": float(np.median(e)) * 7.324, "n": int(m.sum()), "votes": best[0],
            "cat": {"x": px[inside], "y": py[inside], "f": cat["f"][inside], "mag": cat["mag"][inside]}}


def photometry(B: np.ndarray, cat: dict, lp: bool) -> dict | None:
    """Counts against Gaia: the clearness per channel and over the frame."""
    x, y, f, mag = cat["x"], cat["y"], cat["f"][:, 3:6] if lp else cat["f"][:, 0:3], cat["mag"]
    o = np.argsort(mag)
    x, y, f, mag = x[o], y[o], f[o], mag[o]
    from scipy.spatial import cKDTree
    t = cKDTree(np.column_stack([x, y]))
    alone = np.ones(len(x), bool)
    for a, b in t.query_pairs(8.0):                            # a brighter than b (sorted)
        alone[b] = False
        if mag[b] < mag[a] + 2.0:
            alone[a] = False
    k = np.flatnonzero(alone & (mag > 7.5) & (mag < 12.8))[:2500]
    if len(k) < 12:
        return None
    x, y, f, mag = x[k], y[k], f[k], mag[k]
    xi, yi = np.round(x).astype(int), np.round(y).astype(int)
    gy, gx = np.mgrid[-8:9, -8:9]
    ok = (xi > 8) & (xi < W2 - 9) & (yi > 8) & (yi < H2 - 9)
    x, y, f, mag, xi, yi = x[ok], y[ok], f[ok], mag[ok], xi[ok], yi[ok]
    cut = B[yi[:, None, None] + gy, xi[:, None, None] + gx]    # n, 17, 17, 3
    rr = np.hypot(gx - (x - xi)[:, None, None], gy - (y - yi)[:, None, None])
    ap, ring = np.clip(3.5 + 0.5 - rr, 0, 1), (rr > 5.5) & (rr < 8)
    c = cut.reshape(len(x), -1, 3)
    r = np.where(ring.reshape(len(x), -1, 1), c, np.nan)
    sky = np.nanmedian(r, 1)
    sd = 1.4826 * np.nanmedian(np.abs(r - sky[:, None]), 1)
    flux = ((c - sky[:, None]) * ap.reshape(len(x), -1, 1)).sum(1)
    err = sd * np.sqrt(ap.sum((1, 2)))[:, None]
    good = (c.max((1, 2)) < 45000) & (flux[:, 1] > 8 * err[:, 1]) & (flux > 3 * err).all(1) & (f > 0).all(1)
    if good.sum() < 12:
        return None
    L = np.log10(flux[good] / f[good])
    w = 1 / (0.02 ** 2 + (0.434 * err[good] / flux[good]) ** 2)
    zp, sc = np.zeros(3), np.zeros(3)
    for ch in range(3):
        # what clouds take away is no outlier to be proud of: the zero is the frame's upper half, the map says where it is less
        m = np.median(L[:, ch])
        for _ in range(5):
            u = w[:, ch] / np.maximum(1, np.abs(L[:, ch] - m) / 0.06)
            m = float((u * L[:, ch]).sum() / u.sum())
        zp[ch], sc[ch] = m, 1.4826 * float(np.median(np.abs(L[:, ch] - m)))
    R = (L - zp)[:, :2].mean(1)                                # red and green together: the steadier two
    cx, cy = np.minimum(x[good] * TX // W2, TX - 1).astype(int), np.minimum(y[good] * TY // H2, TY - 1).astype(int)
    tr, cn = np.full((TY, TX), np.nan, np.float32), np.zeros((TY, TX), np.int16)
    for j in range(TY):
        for i in range(TX):
            z = R[(cx == i) & (cy == j)]
            cn[j, i] = len(z)
            if len(z) >= 3:
                tr[j, i] = 10 ** np.median(z)
    # colour term: does this sub see blue stars and red stars alike?
    bv = np.log10(f[good][:, 2] / f[good][:, 0])
    slope = float(np.polyfit(bv, (L[:, 2] - zp[2]) - (L[:, 0] - zp[0]), 1)[0]) if np.ptp(bv) > 0.1 else 0.0
    return {"zp": zp, "scatter": sc, "stars": int(good.sum()), "map": tr, "map_n": cn, "colour": slope}


def measure(path: str) -> tuple[str, dict]:
    cv2.setNumThreads(1)
    try:
        h, a = read(path)
    except (OSError, ValueError) as e:
        return path, {"why": str(e)[:80]}
    if h.get("WIDECAM"):
        return path, {"why": "wide camera"}
    base = {"filter": str(h.get("FILTER") or ""), "time": str(h.get("DATE-OBS") or ""), "exp": float(h.get("EXPTIME") or h.get("EXPOSURE") or 0)}
    B = binned(a)
    det = detect(B.mean(-1))
    base.update(smear(B.mean(-1), det))
    s = solve(h, det)
    if not s:
        return path, {**base, "why": "stars not matched", "found": len(det[0])}
    cat = s.pop("cat")
    p = photometry(B, cat, base["filter"] == "LP")
    if not p:
        return path, {**base, "why": "too few stars to measure", "found": len(det[0])}
    cells = np.median(B[:CELLY * 60, :CELLX * 60].reshape(CELLY, 60, CELLX, 60, 3).transpose(0, 2, 1, 3, 4).reshape(CELLY, CELLX, 3600, 3), 2)
    n = [1.4826 * float(np.median(np.abs(d - np.median(d)))) / math.sqrt(2) for d in (B[::3, 2::4, ch] - B[::3, 0:-2:4, ch] for ch in range(3))]
    # the raw pixel's noise: green is averaged from two here
    return path, {**base, **s, **p, "cells": cells.astype(np.float32), "noise": np.array([n[0], n[1] * math.sqrt(2), n[2]]),
                  "fwhm": float(np.median(det[3][:200])) * 7.324, "found": len(det[0])}


def cmd_measure(a) -> int:
    from concurrent.futures import ProcessPoolExecutor
    if not C.CAT.exists():
        C.build()
    c = db()
    have = {p for p, in c.execute("select path from subs where code=?", (CODE,))}
    todo = [p for p in subs_on_disk() if p not in have and (not a.only or p.split("/")[0] in a.only.split(","))]
    if a.limit:
        todo = todo[:: max(1, len(todo) // a.limit)][:a.limit]
    print(f"{len(have)} subs measured already, {len(todo)} to measure", flush=True)
    t0, bad = time.time(), 0
    with ProcessPoolExecutor(a.jobs) as ex:
        for n, (p, r) in enumerate(ex.map(measure, todo, chunksize=8), 1):
            ok = int("zp" in r)
            bad += not ok
            c.execute("insert or replace into subs values(?,?,?,?,?,?,?,?)",
                      (p, CODE, ok, r.get("time", "")[:10], r.get("filter", ""), r.get("ra0"), r.get("dec0"), pickle.dumps(r, 5)))
            if n % 100 == 0:
                c.commit()
                wl(100 * n / len(todo), f"sub {n}/{len(todo)} measured, {bad} unusable")
    c.commit()
    print(f"{len(todo)} subs in {time.time() - t0:.0f} s, {bad} unusable")
    return 0


def smear_of(path: str) -> tuple[str, dict]:
    """The field turn of a sub measured before smear() existed: the same read, bin and detection as measure()."""
    cv2.setNumThreads(1)
    try:
        h, a = read(path)
    except (OSError, ValueError) as e:
        return path, {"why": str(e)[:80]}
    B = binned(a)
    Y = B.mean(-1)
    return path, smear(Y, detect(Y))


def cmd_smear(a) -> int:
    """Owner 2026-12-17 (stretched corner stars from 75 deg up): every usable sub gets its field turn, so the pour can
    prefer short arcs everywhere, not only on nights measured after the sensor was built. Changes nothing else."""
    from concurrent.futures import ProcessPoolExecutor
    c = db()
    todo = [p for p, b in c.execute("select path, rec from subs where code=? and ok=1", (CODE,)) if "smear" not in pickle.loads(b)]
    if a.limit:
        todo = todo[:: max(1, len(todo) // a.limit)][:a.limit]
    print(f"{len(todo)} usable subs without a field turn", flush=True)
    t0, bad = time.time(), 0
    with ProcessPoolExecutor(a.jobs) as ex:
        for n, (p, s) in enumerate(ex.map(smear_of, todo, chunksize=8), 1):
            if "smear" not in s:
                bad += 1
                continue
            r = pickle.loads(c.execute("select rec from subs where path=? and code=?", (p, CODE)).fetchone()[0])
            r.update(s)
            c.execute("update subs set rec=? where path=? and code=?", (pickle.dumps(r, 5), p, CODE))
            if n % 200 == 0:
                c.commit()
                wl(100 * n / len(todo), f"field turn {n}/{len(todo)}, {bad} unreadable")
    c.commit()
    print(f"{len(todo)} subs in {time.time() - t0:.0f} s, {bad} unreadable", flush=True)
    return 0


def records(where: str = "ok=1", args=()) -> dict[str, dict]:
    out = {p: pickle.loads(b) for p, b in db().execute(f"select path, rec from subs where code=? and {where}", (CODE, *args))}
    for p, o in obstructions().items():
        if p in out:
            out[p]["dark_cover"] = float(o.get("cover") or 0)
            if o.get("mask"):
                out[p]["dark"] = np.unpackbits(np.frombuffer(bytes.fromhex(o["mask"]), np.uint8))[:64 * 36].reshape(64, 36).astype(bool)
    return out


def obstructions() -> dict:
    """The shared obstruction verdicts (OBSTRUCTED); read-only here, attached to records only in memory."""
    if not OBSTRUCTED.exists():
        return {}
    return json.loads(OBSTRUCTED.read_text(encoding="utf-8")).get("subs", {})


_LOCK = None


def alone() -> bool:
    """One run at a time writes the sky. The lock is the open file's: it ends with the process, however that ends."""
    global _LOCK
    DB.parent.mkdir(parents=True, exist_ok=True)
    _LOCK = open(DB.parent / "lock", "a+b")
    try:
        if os.name == "nt":
            import msvcrt
            _LOCK.seek(0)
            msvcrt.locking(_LOCK.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(_LOCK, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["measure", "smear", "level", "add", "report"])
    ap.add_argument("--only")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--region")
    ap.add_argument("--full", action="store_true", help="level: forget the sky and start again from every sub")
    ap.add_argument("--stars", action="store_true", help="add: the subs kept out for their sky give their stars only")
    ap.add_argument("--refill", help="add: a JSON {\"sections\": [[sum, face, tx, ty], ...]}: those sections again, from every sub touching them")
    a = ap.parse_args()
    if a.cmd != "report" and not alone():
        print("another run is working on the sky: try again when it has finished")
        return 1
    if a.cmd == "measure":
        return cmd_measure(a)
    if a.cmd == "smear":
        return cmd_smear(a)
    import raw_sky_add as A
    return getattr(A, "cmd_" + a.cmd)(a)


if __name__ == "__main__":
    raise SystemExit(main())
