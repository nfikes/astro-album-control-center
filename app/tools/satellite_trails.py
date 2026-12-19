#!/usr/bin/env python3
"""Find satellite and plane trails in raw subs, so the sub-organization step can discard them.

Owner 2026-12-01, on NGC 7000's thin vertical line: "Thin vertical line is a sattelite that got
through, it should have been discarded at the sub organization step." The stacker's per-pixel
rejection (cloud_weight_stack: median of <= 64 frames, K_REJECT) misses a faint trail when the stack
is thin and a few clear frames carry most of the weight (NGC 7000: 46 subs of 20 s, harvest weights).

Per sub (the raw CFA frame, 2x2-binned to luminance):
  1. sky removed (a heavily smoothed copy), in units of its own noise (MAD)
  2. stars removed: everything round a bright core (> 8 sigma) is zeroed, so star chains cannot pose
     as lines
  3. a binary of the lightly smoothed frame above 1.5 sigma, probabilistic Hough for straight runs of
     >= MIN_LEN binned px
  4. each candidate checked on the frame itself: the median excess ON the line (3 px wide) over its two
     flanks (6-10 px out) must be >= MIN_EXCESS sigma along its whole length; collinear pieces merged

Cached by file name + size (data/satellite_trails.json), like the cloud check, so a night costs its
new subs once.

    python tools/satellite_trails.py ngc7000            # report the subs with trails
    python tools/satellite_trails.py ngc7000 --preview  # + a JPG of each hit in the scratch dir
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "satellite_trails.json"
VERSION = 4
MIN_LEN = 250          # binned px (500 raw): a trail crosses much of the frame; star chains do not
MIN_EXCESS = 0.8       # sigma, median along the line, after the 1 px smoothing
STAR_CORE = 8.0        # sigma: cores masked with STAR_R
STAR_R = 7
THIN_STACK = 300       # targets with at most this many subs have EVERY sub scanned when staged (thin stacks are
                       # where trails get through); bigger ones scan only their new subs
REPEAT = 3             # a line at the same place (2 deg, 10 px) in this many subs is sky (a filament), not a trail

# Endpoint/details geometry. Detector coordinates are 2x2-binned (green) pixels;
# the public x0/y0/x1/y1 are FULL-RESOLUTION raw sub pixels, 0-based, x=column
# (left to right) and y=FITS row (0 = first array row = bottom of the frame),
# the same row order astropy.io.fits/WCS uses. A binned pixel (i,j) is the
# 2x2 block whose centre is full-res (2i+0.5, 2j+0.5).
EDGE_PX = 8.0          # full-res px: an end this close to the frame or a zero border is "at the edge"
WIDTH_HALF = 14        # binned px sampled either side of the line for the width
PROFILE_SEGMENTS = 16


def luminance(p: Path) -> np.ndarray:
    d = np.asarray(fits.getdata(p), np.float32)
    if d.ndim == 3:
        return d.mean(0)
    return d[0::2, 0::2] + d[0::2, 1::2] + d[1::2, 0::2] + d[1::2, 1::2]


def _z(L: np.ndarray) -> np.ndarray:
    small = cv2.resize(L, None, fx=1 / 16, fy=1 / 16, interpolation=cv2.INTER_AREA)
    bg = cv2.resize(cv2.GaussianBlur(small, (0, 0), 2), (L.shape[1], L.shape[0]), interpolation=cv2.INTER_CUBIC)
    r = L - bg
    noise = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-6
    return r / noise


def _profile(z: np.ndarray, x0, y0, x1, y1) -> float:
    """Median over the line of (on-line mean, 5 px) - (flank mean, 14-22 px each side)."""
    n = int(math.hypot(x1 - x0, y1 - y0))
    if n < 10:
        return 0.0
    t = np.linspace(0, 1, n)
    xs, ys = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
    nx, ny = -(y1 - y0) / n, (x1 - x0) / n                       # unit normal
    def samp(off):
        xi = np.clip(np.round(xs + nx * off).astype(int), 0, z.shape[1] - 1)
        yi = np.clip(np.round(ys + ny * off).astype(int), 0, z.shape[0] - 1)
        return z[yi, xi]
    on = np.mean([samp(o) for o in (-2, -1, 0, 1, 2)], 0)
    # flanks well clear of the trail: NGC 7000's is ~10 binned px wide (flanks at 6-10 px sat inside it)
    fl = np.mean([samp(o) for o in (-22, -18, -14, 14, 18, 22)], 0)
    return float(np.median(on - fl))


def _prep(p: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Luminance, its sigma image, the smoothed image and the star mask (all binned)."""
    L = luminance(p)
    z = _z(L)
    zs = cv2.GaussianBlur(z, (0, 0), 1.0)
    # star cores only: a bright TRAIL is above STAR_CORE too, and masking it hid NGC 7000's (v1 found
    # 0 of 46); a core is a compact blob, a trail is long
    n, lab, st, _ = cv2.connectedComponentsWithStats((z > STAR_CORE).astype(np.uint8), connectivity=8)
    compact = np.zeros(n, bool)
    compact[1:] = np.maximum(st[1:, cv2.CC_STAT_WIDTH], st[1:, cv2.CC_STAT_HEIGHT]) <= 25
    stars = cv2.dilate(compact[lab].astype(np.uint8),
                       cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * STAR_R + 1,) * 2))
    return L, z, zs, stars


def _nanmed(a, axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(a, axis=axis)


def _line_matrix(z: np.ndarray, x0, y0, x1, y1, offsets: np.ndarray):
    """(samples, valid, xs, ys, nx, ny) with samples shape (n_along, n_offsets)."""
    n = max(8, int(round(math.hypot(x1 - x0, y1 - y0))))
    t = np.linspace(0.0, 1.0, n)
    xs = x0 + t * (x1 - x0)
    ys = y0 + t * (y1 - y0)
    length = max(math.hypot(x1 - x0, y1 - y0), 1e-9)
    nx, ny = -(y1 - y0) / length, (x1 - x0) / length
    gx = xs[:, None] + nx * offsets[None, :]
    gy = ys[:, None] + ny * offsets[None, :]
    valid = (((gx >= 0) & (gx < z.shape[1]) & (gy >= 0) & (gy < z.shape[0]))
             .mean(axis=0) >= 0.6)
    px = np.clip(np.round(gx).astype(int), 0, z.shape[1] - 1)
    py = np.clip(np.round(gy).astype(int), 0, z.shape[0] - 1)
    return z[py, px], valid, xs, ys, nx, ny


def _zero_border(L: np.ndarray) -> tuple[int, int, int, int]:
    """Thickness (left, right, bottom, top) of the all-zero border, in binned px."""
    zero = np.abs(L) < 1e-6
    rows = zero.mean(axis=1) > 0.995
    cols = zero.mean(axis=0) > 0.995

    def run(a):
        k = 0
        while k < len(a) and a[k]:
            k += 1
        return k
    return run(cols), run(cols[::-1]), run(rows), run(rows[::-1])


def _at_edge(xf: float, yf: float, shape: tuple[int, int], zb: tuple[int, int, int, int]) -> bool:
    """True when a full-res point is within EDGE_PX of the frame or the zero border."""
    left, right, bottom, top = (v * 2.0 for v in zb)
    x_lo, x_hi = left, shape[1] * 2.0 - 1.0 - right
    y_lo, y_hi = bottom, shape[0] * 2.0 - 1.0 - top
    return min(xf - x_lo, x_hi - xf, yf - y_lo, y_hi - yf) <= EDGE_PX


def _details_from_line(L: np.ndarray, zs: np.ndarray, stars: np.ndarray,
                       x0, y0, x1, y1, excess: float | None = None) -> dict:
    """Endpoint/width/profile measurements for one line, on the binned image.

    Endpoints are ordered so (x0, y0) is the lexicographically smaller end
    (lower row first); direction is resolved later, across subs.
    """
    z = np.where(stars > 0, np.nan, zs)
    if (y0, x0) > (y1, x1):
        x0, y0, x1, y1 = x1, y1, x0, y0

    offsets = np.arange(-WIDTH_HALF, WIDTH_HALF + 1, dtype=float)
    mat, valid, *_ = _line_matrix(z, x0, y0, x1, y1, offsets)
    on = _nanmed(mat[:, (offsets >= -2) & (offsets <= 2)], axis=1)
    flank = _nanmed(mat[:, np.abs(offsets) >= 8], axis=1)
    exc = on - flank

    seg = np.array_split(exc, PROFILE_SEGMENTS)
    profile = [round(float(np.nanmedian(s)), 2) if np.isfinite(s).any() else 0.0 for s in seg]
    peak = round(float(max(profile)), 2) if profile else 0.0

    med_off = _nanmed(mat, axis=0)
    usable = valid & np.isfinite(med_off)
    if usable.sum() < 5:
        width_bin = 2.0
    else:
        outer = usable & (np.abs(offsets) >= 8)
        base_vals = med_off[outer] if outer.sum() >= 2 else med_off[usable][-4:]
        base = float(np.median(base_vals))
        sig = np.where(usable, med_off - base, np.nan)
        if not np.isfinite(sig).any():
            width_bin = 2.0
        else:
            imax = int(np.nanargmax(sig))
            if sig[imax] <= 0.15:
                width_bin = 2.0
            else:
                half = sig[imax] / 2.0
                lo = imax
                while lo > 0 and np.isfinite(sig[lo - 1]) and sig[lo - 1] >= half:
                    lo -= 1
                hi = imax
                while hi < len(sig) - 1 and np.isfinite(sig[hi + 1]) and sig[hi + 1] >= half:
                    hi += 1
                width_bin = float(offsets[hi] - offsets[lo] + 1.0)
    width_bin = min(max(width_bin, 1.0), 2.0 * WIDTH_HALF)
    zb = _zero_border(L)
    xf0, yf0 = 2.0 * x0 + 0.5, 2.0 * y0 + 0.5
    xf1, yf1 = 2.0 * x1 + 0.5, 2.0 * y1 + 0.5
    return {
        "x0": round(xf0, 2), "y0": round(yf0, 2), "x1": round(xf1, 2), "y1": round(yf1, 2),
        "edge0": bool(_at_edge(xf0, yf0, L.shape, zb)),
        "edge1": bool(_at_edge(xf1, yf1, L.shape, zb)),
        "width_px": round(width_bin * 2.0, 2),
        "profile": profile,
        "peak": peak,
    }


def _fill_details(L, zs, stars, rec: dict) -> dict:
    if "x0" in rec:
        return rec
    ends = rec.get("ends_binned")
    if not ends:
        return rec
    rec.update(_details_from_line(L, zs, stars, *[float(v) for v in ends],
                                  excess=rec.get("excess")))
    return rec


def trails(p: Path) -> list[dict]:
    L, _zimg, zs, stars = _prep(p)
    bw = ((zs > 1.5) & (stars == 0)).astype(np.uint8) * 255
    segs = cv2.HoughLinesP(bw, 1, np.pi / 360, threshold=int(MIN_LEN * 0.6), minLineLength=MIN_LEN, maxLineGap=20)
    found: list[dict] = []
    for x0, y0, x1, y1 in ([] if segs is None else segs.reshape(-1, 4)):   # (N,4) in OpenCV 5, (N,1,4) before
        ex = _profile(np.where(stars > 0, 0, zs), x0, y0, x1, y1)
        if ex < MIN_EXCESS:
            continue
        ang = math.degrees(math.atan2(y1 - y0, x1 - x0)) % 180
        rho = x0 * math.sin(math.radians(ang)) - y0 * math.cos(math.radians(ang))
        length = int(math.hypot(x1 - x0, y1 - y0))
        for f in found:                                              # merge collinear pieces
            if abs((f["angle"] - ang + 90) % 180 - 90) < 2 and abs(f["rho"] - rho) < 6:
                if length > f["length"]:                             # keep the longest piece's ends
                    f["length"] = length
                    f["ends_binned"] = [int(x0), int(y0), int(x1), int(y1)]
                f["excess"] = max(f["excess"], round(ex, 2))
                break
        else:
            found.append({"angle": round(ang, 1), "rho": round(rho, 1), "excess": round(ex, 2),
                          "length": length,
                          "ends_binned": [int(x0), int(y0), int(x1), int(y1)]})
    for f in found:
        _fill_details(L, zs, stars, f)
    return found


def cache_key(p: Path) -> str:
    return f"{p.name}|{p.stat().st_size}"


def details_for(p: Path, rec: dict) -> dict:
    """Fill one record's endpoint fields from its stored Hough ends (no re-detection)."""
    if "x0" in rec:
        return rec
    L, _zimg, zs, stars = _prep(p)
    return _fill_details(L, zs, stars, rec)


def segments(p: Path) -> list[dict]:
    """Cached trail segments with full-res endpoints, lazily filling old records."""
    p = Path(p)
    if not CACHE.exists():
        return []
    try:
        cache = json.loads(CACHE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    recs = cache.get(cache_key(p)) or []
    changed = False
    for rec in recs:
        if "error" in rec:
            continue
        if "x0" not in rec:
            try:
                details_for(p, rec)
                changed = True
            except Exception:  # noqa: BLE001 — a broken record must not stop photometry
                continue
    if changed:
        CACHE.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    return [r for r in recs if "error" not in r and "x0" in r]


def scan(files: list[Path], use_cache: bool = True, details: bool = False) -> dict[str, list[dict]]:
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if (use_cache and CACHE.exists()) else {}
    if cache.get("_version") != VERSION:
        cache = {"_version": VERSION}
    out = {}
    for i, f in enumerate(files, 1):
        key = cache_key(f)
        if key not in cache:
            try:
                cache[key] = trails(f)
            except Exception as e:                                   # noqa: BLE001
                cache[key] = [{"error": str(e)}]
        if details:
            prep = None
            for rec in cache[key]:
                if "error" in rec or "x0" in rec:
                    continue
                try:
                    if prep is None:
                        prep = _prep(f)
                    _fill_details(prep[0], prep[2], prep[3], rec)
                except Exception:  # noqa: BLE001
                    pass
        out[f.name] = cache[key]
        if i % 50 == 0:
            print(f"  {i}/{len(files)}", flush=True)
    if use_cache:
        sys.path.insert(0, str(ROOT / "tools"))
        CACHE.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    return out


def reject(files: list[Path], keep: str | None = None) -> dict[str, list[dict]]:
    """{sub name: its trails} for the subs to discard: a line found in the sub, not repeated at the same
    place in REPEAT or more subs (that is sky structure), never the pinned reference `keep`."""
    res = scan(files)
    lines = [(k, t) for k, v in res.items() for t in v if "error" not in t]
    out: dict[str, list[dict]] = {}
    for k, t in lines:
        same = sum(1 for k2, t2 in lines if k2 != k and abs((t2["angle"] - t["angle"] + 90) % 180 - 90) < 2
                   and abs(t2["rho"] - t["rho"]) < 10)
        if same + 1 >= REPEAT or k == keep:
            continue
        out.setdefault(k, []).append(t)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("target", help="a target id (scans siril/<id>/subs) or a folder of .fit subs")
    ap.add_argument("--preview", type=Path, help="write a JPG per hit into this folder")
    ap.add_argument("--no-cache", action="store_true")
    a = ap.parse_args()
    d = Path(a.target) if Path(a.target).is_dir() else ROOT / "siril" / a.target / "subs"
    files = sorted(d.glob("*.fit")) + sorted(d.glob("*.fits"))
    res = scan(files, not a.no_cache)
    errs = {k: v[0]["error"] for k, v in res.items() if v and "error" in v[0]}
    for k, e in errs.items():
        print(f"{k}: ERROR {e}")                       # never silent: v3 hid an OpenCV shape change as "no trail"
    hits = {k: v for k, v in res.items() if v and "error" not in v[0]}
    for k, v in hits.items():
        print(f"{k}: " + "; ".join(f"{t['length']} px at {t['angle']} deg, +{t['excess']} sigma" for t in v))
        if a.preview:
            a.preview.mkdir(parents=True, exist_ok=True)
            z = np.clip(_z(luminance(d / k)) * 25 + 60, 0, 255).astype(np.uint8)
            z = cv2.cvtColor(z, cv2.COLOR_GRAY2BGR)
            for t in v:
                x0, y0, x1, y1 = t["ends_binned"]
                cv2.line(z, (x0 + 12, y0), (x1 + 12, y1), (0, 0, 255), 1)
            cv2.imwrite(str(a.preview / (Path(k).stem + ".jpg")), cv2.resize(z, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
    print(f"{len(hits)} of {len(files)} subs have a trail")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
