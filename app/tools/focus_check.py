#!/usr/bin/env python3
"""Star focus per sub, measured against the archive's absolute best sub.

    python tools/focus_check.py NGC 7000
    python tools/focus_check.py --night 2026-12-08
    python tools/focus_check.py --all
    python tools/focus_check.py --selftest

Owner 2026-12-08: "we probably need a sensor for defocus (star radius)
compared across all subs (we can find the absolute best sub for star focus to
compare with)".  So the reference is the sharpest sub in the whole archive,
per filter (IRCUT, LP), not tonight's own median.  A night in which every sub
is soft therefore cannot define "normal".

What is measured, on each sub's own pixels (2x2 green superpixels, the repo's
usual green plane; GRBG green at (0,0)+(1,1)):

  fwhm_px / fwhm_arcsec   median star FWHM (second-moment, background
                          subtracted, adaptive patch)
  hfr_px / hfr_arcsec     median half-flux radius
  eccentricity            median star ellipticity
  n_stars                 accepted stars (>=30 needed to be a reference)
  hfr_fwhm, ring_dip,     profile-shape tests: flat-topped vs ring vs Gaussian
  flat_frac
  sky, sky_sigma          median green sky and its high-pass noise

The header keys read are exactly DATE-OBS, EXPTIME, FILTER, FOCUSPOS,
CCD-TEMP, XPIXSZ, FOCALLEN, NAXIS1, NAXIS2, NAXIS.  No position or location
key is read, printed or written; the cause test therefore says "airmass-like
time trend" rather than inventing an airmass.

Outputs (all under data/focus/, per-person, git-ignored):
  cache.json              per-sub measurements, cached by name+size+mtime
  <target id>.json        every measured sub of that target, with ratio
  reference.json          {filter: absolute best sub}, >=30 stars
  summary.json            per target+filter: hours per class and retake_hours
  nights/<night>.json     one night's per-target/per-hour report
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics as st
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "focus"
CACHE = DATA / "cache.json"
REFERENCE = DATA / "reference.json"
SUMMARY = DATA / "summary.json"
THRESHOLDS = DATA / "thresholds.json"
ARCHIVE_DEFAULT = Path(os.environ.get(
    "ASTRO_FOCUS_ARCHIVE", str(Path.home() / "Documents" / "telescope-data-stash")))

# Bump when a measurement changes shape or a bug is fixed: every sub is then
# re-measured once.  The cache key itself is name+size+mtime, as the brief asks.
CODE_VERSION = "focus-2026-12-08.5"
MIN_REF_STARS = 30
SATURATED_RAW = 59000
# Measure a central 1600x1600 native-pixel field (800x800 green superpixels):
# the full 2160x3840 frame costs 16.6 MB of I/O per sub and the archive holds
# 20 000 of them.  A sparse field that cannot find 30 stars there is re-read
# whole, so the >=30-star reference guard still sees every star.
MEASURE_CROP = 1600

# The twelve allowed header keys.  Anything else stays in the FITS file.
ALLOWED_HEADER_KEYS = (
    "DATE-OBS", "EXPTIME", "FILTER", "FOCUSPOS", "CCD-TEMP",
    "XPIXSZ", "FOCALLEN", "NAXIS1", "NAXIS2", "NAXIS",
)

# Class cuts are the experiment's job (task 3).  Until thresholds.json exists,
# the tool reports ratio only and leaves the hours-per-class fields null.
DEFAULT_THRESHOLDS = None


# ── small JSON helpers ──────────────────────────────────────────────
def _read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return default


def _write_json(path: Path, doc) -> None:
    """Project rule: indent=1, LF, finite numbers only."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False, allow_nan=False) + "\n",
                   encoding="utf-8", newline="\n")
    tmp.replace(path)


def _iso_now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _finite(v) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and math.isfinite(float(v))


def _round(v, n=4):
    return round(float(v), n) if _finite(v) else None


def _median(vals):
    a = [float(v) for v in vals if _finite(v)]
    return float(st.median(a)) if a else None


def _pct(vals, q):
    a = sorted(float(v) for v in vals if _finite(v))
    if not a:
        return None
    k = (len(a) - 1) * q / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    if lo == hi:
        return a[lo]
    return a[lo] + (a[hi] - a[lo]) * (k - lo)


# ── target ids (the repo's science index, then a stable fallback) ───
def _slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "", str(name).lower())
    return s or "unknown"


def _science_names() -> list[tuple[str, str]]:
    idx = _read_json(ROOT / "data" / "science" / "index.json", {}) or {}
    out = []
    for t in idx.get("targets") or []:
        tid, name = str(t.get("id") or ""), str(t.get("name") or "")
        if tid and name:
            out.append((name, tid))
    out.sort(key=lambda p: -len(p[0]))
    return out


def target_id_for(token: str, folder: str = "") -> str:
    """The science id for a Seestar target token/folder, else a stable slug.

    "NGC 2244 Satellite Cluster" is the Seestar's folder for the science target
    ngc2244, so an index name that prefixes the token with a space or a suffix
    still matches.  This is what keeps the per-target files the review expects:
    ngc7000.json, ngc6871.json, m33.json, ngc2244.json.
    """
    names = _science_names()
    for cand in (token, folder[:-4] if folder.endswith("_sub") else folder):
        c = str(cand or "").strip()
        if not c:
            continue
        for name, tid in names:
            if c == name or c.lower() == name.lower():
                return tid
        for name, tid in names:
            if c.lower().startswith(name.lower() + " "):
                return tid
    return _slug(token or folder.replace("_sub", ""))


def _target_display(tid: str, token: str = "") -> str:
    for name, sid in _science_names():
        if sid == tid:
            return name
    return token or tid


# ── the star measurement ────────────────────────────────────────────
def _shape_stats(qq: np.ndarray, xx: np.ndarray, yy: np.ndarray, peak: float,
                 fwhm: float) -> tuple[float, float, float]:
    """Half-flux radius, ring dip and flat-top fraction for one star patch."""
    s = float(qq.sum())
    if s <= 0:
        return float("nan"), float("nan"), float("nan")
    rr = np.hypot(xx, yy)
    order = np.argsort(rr.ravel())
    cr = np.cumsum(qq.ravel()[order]) / s
    k = int(np.searchsorted(cr, 0.5))
    k = min(k, len(order) - 1)
    hfr = float(rr.ravel()[order][k])

    # radial profile in 0.5-px bins: a ring has a bright annulus and a dim centre
    rb = np.floor(rr / 0.5).astype(np.int32)
    cnt = np.bincount(rb.ravel(), minlength=1)
    prof = np.bincount(rb.ravel(), weights=qq.ravel(), minlength=1) / np.maximum(cnt, 1)
    peak_r = float(np.nanmax(prof)) if prof.size else 1.0
    centre = float(prof[0]) if prof.size else 0.0
    dip = max(0.0, (peak_r - centre) / peak_r) if peak_r > 0 else 0.0

    inner = rr <= max(0.5 * fwhm, 0.5)
    if inner.any():
        top = qq[(inner) & (qq > 0.8 * peak)].sum()
        flat = float(top / max(qq[inner].sum(), 1e-12))
    else:
        flat = 0.0
    return hfr, dip, flat


def measure_stars(g: np.ndarray, rawmax: np.ndarray | None = None,
                  detect_sigma: float = 8.0, peak_sigma: float = 10.0) -> dict:
    """Measure the stars on a green (2x2-binned or master) image.

    Blob detection at 8 sigma, then a background-subtracted second-moment
    width on a patch sized from the blob.  Blobs are used instead of local
    maxima because a defocused star is a disc or a ring: its centre is not
    necessarily the brightest pixel, and a plateau has many equal maxima.
    """
    g = np.asarray(g, np.float32)
    if g.ndim != 2 or min(g.shape) < 40:
        return {"n_stars": 0}
    cv2.setNumThreads(1)
    bg = cv2.GaussianBlur(g, (0, 0), 6)
    hp = g - bg
    med = float(np.median(hp))
    sig = 1.4826 * float(np.median(np.abs(hp - med)))
    if not np.isfinite(sig) or sig <= 0:
        return {"n_stars": 0, "sky": _round(np.median(g)), "sky_sigma": None}
    bw = (hp > detect_sigma * sig).astype(np.uint8)
    nlab, lab, stats, cents = cv2.connectedComponentsWithStats(bw, 8)
    H, W = g.shape
    border = 14
    out = []
    for i in range(1, nlab):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area < 3 or area > 2500:
            continue
        if x < border or y < border or x + w > W - border or y + h > H - border:
            continue
        comp = lab[y:y + h, x:x + w] == i
        peak_hp = float(hp[y:y + h, x:x + w][comp].max())
        if peak_hp < peak_sigma * sig:
            continue
        cx, cy = cents[i]
        xi, yi = int(round(cx)), int(round(cy))
        if xi < border or yi < border or xi >= W - border or yi >= H - border:
            continue
        if rawmax is not None:
            if float(rawmax[yi, xi]) >= SATURATED_RAW:
                continue
            if float(rawmax[yi - 3:yi + 4, xi - 3:xi + 4].max()) >= SATURATED_RAW:
                continue
        # patch radius from the blob's size, not from its half-max plateau
        r = int(min(10, max(4, math.ceil(0.80 * max(w, h)))))
        ww = g[yi - 10:yi + 11, xi - 10:xi + 11].astype(np.float64)
        if ww.shape != (21, 21):
            continue
        ring = np.r_[ww[:3].ravel(), ww[-3:].ravel(),
                     ww[3:-3, :3].ravel(), ww[3:-3, -3:].ravel()]
        b = float(np.median(ring))
        q = ww - b
        p = q[10 - r:10 + r + 1, 10 - r:10 + r + 1]
        yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
        mask = (xx * xx + yy * yy) <= r * r
        corner = ~mask
        sigl = (1.4826 * float(np.median(np.abs(p[corner] - np.median(p[corner]))))
                if corner.any() else sig)
        qq = np.where(mask, np.clip(p - 1.0 * sigl, 0, None), 0.0)
        s = float(qq.sum())
        if s <= 0:
            continue
        peak = float(qq.max())
        if peak <= 0:
            continue
        mx = float((qq * xx).sum() / s)
        my = float((qq * yy).sum() / s)
        sx2 = float((qq * (xx - mx) ** 2).sum() / s)
        sy2 = float((qq * (yy - my) ** 2).sum() / s)
        sxy = float((qq * (xx - mx) * (yy - my)).sum() / s)
        tr = sx2 + sy2
        det = sx2 * sy2 - sxy * sxy
        disc = math.sqrt(max(tr * tr / 4.0 - det, 0.0))
        l1 = tr / 2.0 + disc
        l2 = max(tr / 2.0 - disc, 1e-9)
        fwhm = 2.3548 * math.sqrt(max((l1 + l2) / 2.0, 0.0))
        if not (0.4 <= fwhm <= 2.2 * r):
            continue
        ecc = math.sqrt(max(1.0 - l2 / l1, 0.0))
        if not np.isfinite(ecc) or ecc > 0.97:
            continue
        hfr, dip, flat = _shape_stats(qq, xx, yy, peak, fwhm)
        if not np.isfinite(hfr) or hfr > r:
            continue
        out.append((fwhm, ecc, hfr, peak_hp / sig, dip, flat))
    if not out:
        return {"n_stars": 0, "sky": _round(np.median(g)), "sky_sigma": _round(sig)}
    a = np.asarray(out, dtype=float)
    return {
        "n_stars": int(len(a)),
        "fwhm_px": _round(np.median(a[:, 0])),
        "fwhm_p16": _round(_pct(a[:, 0], 16)),
        "fwhm_p84": _round(_pct(a[:, 0], 84)),
        "ecc": _round(np.median(a[:, 1])),
        "hfr_px": _round(np.median(a[:, 2])),
        "peak_snr": _round(np.median(a[:, 3])),
        "ring_dip": _round(np.median(a[:, 4])),
        "flat_frac": _round(np.median(a[:, 5])),
        "hfr_fwhm": _round(np.median(a[:, 2] / np.maximum(a[:, 0], 1e-9))),
        "sky": _round(np.median(g)),
        "sky_sigma": _round(sig),
    }


# ── per-sub measurement ─────────────────────────────────────────────
def _parse_name(name: str) -> dict | None:
    m = re.match(r"^(?:Light_)(?:mosaic_)?(?P<target>.+?)_(?P<exp>[0-9.]+)s_"
                 r"(?P<filter>IRCUT|LP)_(?P<ts>\d{8}-\d{6})\.fit$",
                 Path(str(name)).name, re.IGNORECASE)
    if not m:
        return None
    try:
        dt = datetime.strptime(m.group("ts"), "%Y%m%d-%H%M%S")
    except ValueError:
        return None
    return {"token": m.group("target").strip(), "filter": m.group("filter").upper(),
            "exptime": float(m.group("exp")), "dt": dt}


def _night_of(dt: datetime) -> str:
    from datetime import timedelta
    return (dt - timedelta(hours=12)).date().isoformat()


def _hour_of(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:00")


def _header_allowed(path: Path) -> tuple[dict, int, dict | None]:
    """The whitelisted header values, the data offset and the array layout.

    Opening the HDU (not its data) gives the offset without reading the 16 MB
    array; only these allowed keys are ever kept.  The Seestar writes 16-bit
    unsigned data as signed + BZERO 32768; that layout is inferred from the
    file size and the whitelisted NAXIS1/NAXIS2, so BITPIX/BSCALE/BZERO are
    never read.  Anything that is not that layout falls back to astropy.
    """
    with fits.open(path, memmap=False, ignore_missing_end=True) as hd:
        h = hd[0].header
        allowed = {k: h.get(k) for k in ALLOWED_HEADER_KEYS}
        off = int(hd[0]._data_offset)
    n1, n2 = int(allowed.get("NAXIS1") or 0), int(allowed.get("NAXIS2") or 0)
    layout = None
    if n1 > 0 and n2 > 0:
        nbytes = (Path(path).stat().st_size - off) // (n1 * n2)
        if nbytes == 2:                       # Seestar: signed int16 + 32768
            layout = {"dtype": ">i2", "bzero": 32768.0, "bscale": 1.0}
    return allowed, off, layout


def _read_crop(path: Path, off: int, layout: dict, shape: tuple[int, int],
               crop: tuple[int, int, int, int] | None) -> np.ndarray:
    """Read only the requested rows/cols of the uncompressed 16-bit array.

    A memmap of the data block, sliced: the operating system reads the pages
    the crop touches, not the other 16 MB.  BZERO is applied exactly as
    astropy would for the Seestar's 16-bit unsigned encoding.
    """
    raw = np.memmap(path, dtype=layout["dtype"], mode="r", offset=off, shape=shape)
    if crop is not None:
        r0, r1, c0, c1 = crop
        raw = raw[r0:r1, c0:c1]
    d = np.asarray(raw, dtype=np.float32)
    if layout["bzero"]:
        d += layout["bzero"]
    if layout["bscale"] != 1.0:
        d *= layout["bscale"]
    return d


def _crop_box(h: int, w: int) -> tuple[int, int, int, int] | None:
    """A centered, even-aligned MEASURE_CROP square, or None for a small frame."""
    if h <= MEASURE_CROP and w <= MEASURE_CROP:
        return None
    ch, cw = min(MEASURE_CROP, h), min(MEASURE_CROP, w)
    r0 = ((h - ch) // 2) // 2 * 2
    c0 = ((w - cw) // 2) // 2 * 2
    return (r0, r0 + ch - ch % 2, c0, c0 + cw - cw % 2)


def _green(d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The 2x2 green superpixel plane and its saturated-value map (GRBG)."""
    h2, w2 = (d.shape[0] // 2) * 2, (d.shape[1] // 2) * 2
    g = d[0:h2:2, 0:w2:2] + d[1:h2:2, 1:w2:2]
    rawd = cv2.dilate(d, np.ones((5, 5), np.uint8))
    rawmax = np.maximum(rawd[0:h2:2, 0:w2:2], rawd[1:h2:2, 1:w2:2])
    return g, rawmax


def measure_sub(path: Path) -> dict:
    """Measure one archive sub.  Returns a JSON-safe record."""
    p = Path(path)
    name = p.name
    parse = _parse_name(name)
    h, off, layout = _header_allowed(p)
    token = parse["token"] if parse else p.parent.name.replace("_sub", "")
    filt = (parse["filter"] if parse else str(h.get("FILTER") or "?").upper())
    if filt not in ("IRCUT", "LP"):
        filt = str(h.get("FILTER") or "?").upper()
    if parse:
        dt = parse["dt"]
        night, hour = _night_of(dt), _hour_of(dt)
        local = dt.isoformat(timespec="seconds")
    else:
        do = str(h.get("DATE-OBS") or "")
        try:
            dt = datetime.fromisoformat(do)
            night, hour = _night_of(dt), _hour_of(dt)
            local = dt.isoformat(timespec="seconds")
        except ValueError:
            night, hour, local = "", "", ""
    shape = (int(h.get("NAXIS2") or 0), int(h.get("NAXIS1") or 0))
    if shape[0] < 100 or shape[1] < 100:
        return {"name": name, "target_token": token,
                "target_id": target_id_for(token, p.parent.name),
                "filter": filt, "night": night, "hour": hour, "local": local,
                "ok": False, "error": f"shape {shape}"}
    field = "full"
    try:
        crop = _crop_box(*shape)
        if layout is None:                   # not the Seestar 16-bit layout: astropy
            d = fits.getdata(p).astype(np.float32)
            crop = None
        else:
            d = _read_crop(p, off, layout, shape, crop)
        if d.ndim == 3:                      # a cube: astropy does the colour mean
            d = fits.getdata(p).astype(np.float32).mean(axis=0)
        # GRBG: the two green samples of a 2x2 cell at (0,0) and (1,1)
        g, rawmax = _green(d)
        m = measure_stars(g, rawmax)
        if crop is not None and m.get("n_stars", 0) < MIN_REF_STARS:
            # a sparse field: read it whole so the >=30-star guard still sees every star
            d = _read_crop(p, off, layout, shape, None)
            g, rawmax = _green(d)
            m2 = measure_stars(g, rawmax)
            if m2.get("n_stars", 0) >= m.get("n_stars", 0):
                m, crop = m2, None
        if crop is not None:
            field = f"center {crop[1] - crop[0]}x{crop[3] - crop[2]}"
    except Exception as e:  # noqa: BLE001 — one unreadable sub must not stop a run
        return {"name": name, "target_token": token,
                "target_id": target_id_for(token, p.parent.name),
                "filter": filt, "night": night, "hour": hour, "local": local,
                "ok": False, "error": f"{type(e).__name__}: {e}"}
    xp, fl = h.get("XPIXSZ"), h.get("FOCALLEN")
    try:
        pix = 2.0 * float(xp) * 1e-3 / float(fl) * 206264.806
    except (TypeError, ValueError, ZeroDivisionError):
        pix = 7.48
    rec = {
        "name": name,
        "target_token": token,
        "target_id": target_id_for(token, p.parent.name),
        "filter": filt,
        "night": night,
        "hour": hour,
        "local": local,
        "date_obs": h.get("DATE-OBS"),
        "exptime": _round(h.get("EXPTIME"), 3),
        "focuspos": int(h["FOCUSPOS"]) if _finite(h.get("FOCUSPOS")) else None,
        "ccd_temp": _round(h.get("CCD-TEMP"), 2),
        "naxis1": shape[1],
        "naxis2": shape[0],
        "pix_arcsec": _round(pix, 4),
        "field": field,
        "ok": bool(m.get("n_stars", 0) > 0),
        "v": CODE_VERSION,
    }
    rec.update(m)
    if rec.get("fwhm_px") and pix:
        rec["fwhm_arcsec"] = _round(float(rec["fwhm_px"]) * pix, 3)
    if rec.get("hfr_px") and pix:
        rec["hfr_arcsec"] = _round(float(rec["hfr_px"]) * pix, 3)
    return rec


def _cache_key(p: Path) -> str:
    s = p.stat()
    return f"{p.name}|{int(s.st_size)}|{int(s.st_mtime)}"


def _worker(path_text: str) -> dict:
    return measure_sub(Path(path_text))


# ── archive scan, cache, parallel measurement ───────────────────────
def archive_subs(root: Path) -> list[Path]:
    root = Path(root)
    if not root.exists():
        raise SystemExit(f"archive not found: {root}")
    out = []
    for p in root.rglob("Light*.fit"):
        if p.is_file() and p.name.lower().startswith("light_"):
            out.append(p)
    out.sort(key=lambda p: (p.parent.name.lower(), p.name))
    return out


def load_cache() -> dict:
    doc = _read_json(CACHE, {}) or {}
    if isinstance(doc, dict) and "subs" in doc and isinstance(doc["subs"], dict):
        if doc.get("v") == CODE_VERSION:
            return doc["subs"]
    return {}


def save_cache(cache: dict) -> None:
    _write_json(CACHE, {"v": CODE_VERSION, "generated": _iso_now(), "subs": cache})


def measure_paths(paths: list[Path], cache: dict, workers: int = 4,
                  log=print) -> dict:
    """Measure paths not in cache (or stale), in parallel; update cache."""
    todo, hits = [], 0
    for p in paths:
        key = _cache_key(p)
        if key in cache and cache[key].get("v") == CODE_VERSION:
            hits += 1
        else:
            todo.append((p, key))
    if hits:
        log(f"  cache: {hits} sub(s) already measured")
    if not todo:
        return cache
    workers = max(1, min(int(workers), len(todo)))
    log(f"  measuring {len(todo)} new sub(s) with {workers} worker(s)")
    done = 0
    t0 = time.time()
    if workers == 1:
        for p, key in todo:
            cache[key] = measure_sub(p)
            done += 1
            if done % 100 == 0 or done == len(todo):
                save_cache(cache)
                rate = done / max(time.time() - t0, 1e-6)
                log(f"  {done}/{len(todo)}  {rate:.1f} sub/s")
        return cache
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_worker, str(p)): key for p, key in todo}
        for fut in as_completed(futs):
            key = futs[fut]
            try:
                cache[key] = fut.result()
            except Exception as e:  # noqa: BLE001
                cache[key] = {"name": Path(key.split("|")[0]).name, "ok": False,
                              "error": f"{type(e).__name__}: {e}", "v": CODE_VERSION}
            done += 1
            if done % 200 == 0 or done == len(todo):
                save_cache(cache)
                rate = done / max(time.time() - t0, 1e-6)
                log(f"  {done}/{len(todo)}  {rate:.1f} sub/s")
    save_cache(cache)
    return cache


def cached_records(cache: dict, paths: list[Path] | None = None) -> list[dict]:
    recs = []
    if paths is None:
        recs = [r for r in cache.values() if isinstance(r, dict) and r.get("v") == CODE_VERSION]
    else:
        for p in paths:
            r = cache.get(_cache_key(p))
            if isinstance(r, dict) and r.get("v") == CODE_VERSION:
                recs.append(r)
    recs.sort(key=lambda r: (str(r.get("local") or ""), str(r.get("name") or "")))
    return recs


# ── reference and ratio ─────────────────────────────────────────────
def build_reference(records: list[dict]) -> dict:
    ref = {"generated": _iso_now(), "definition":
           "absolute sharpest archive sub per filter; median star FWHM of a sub with >=30 stars"}
    for filt in ("IRCUT", "LP"):
        cand = [r for r in records if r.get("filter") == filt and r.get("ok")
                and int(r.get("n_stars") or 0) >= MIN_REF_STARS
                and _finite(r.get("fwhm_px")) and float(r["fwhm_px"]) >= 0.5]
        if not cand:
            continue
        best = min(cand, key=lambda r: (float(r["fwhm_px"]), -int(r.get("n_stars") or 0)))
        ref[filt] = {
            "best_sub": best.get("name"),
            "night": best.get("night"),
            "target": _target_display(str(best.get("target_id") or ""),
                                      str(best.get("target_token") or "")),
            "target_id": best.get("target_id"),
            "fwhm_px": _round(best.get("fwhm_px")),
            "fwhm_arcsec": _round(best.get("fwhm_arcsec")),
            "hfr_px": _round(best.get("hfr_px")),
            "ecc": _round(best.get("ecc")),
            "n_stars": int(best.get("n_stars") or 0),
            "pix_arcsec": _round(best.get("pix_arcsec")),
            "candidates": len(cand),
            "measured": _iso_now(),
        }
    return ref


def load_reference() -> dict:
    doc = _read_json(REFERENCE, {}) or {}
    return {k: v for k, v in doc.items()
            if k in ("IRCUT", "LP") and isinstance(v, dict) and v.get("fwhm_px")}


def decorate(records: list[dict], ref: dict) -> list[dict]:
    for r in records:
        e = ref.get(str(r.get("filter")))
        r["ratio"] = (_round(float(r["fwhm_px"]) / float(e["fwhm_px"]), 4)
                      if e and _finite(r.get("fwhm_px")) and float(e["fwhm_px"]) > 0 else None)
    return records


def own_best(records: list[dict]) -> dict:
    out = {}
    for filt in ("IRCUT", "LP"):
        cand = [r for r in records if r.get("filter") == filt and r.get("ok")
                and int(r.get("n_stars") or 0) >= MIN_REF_STARS and _finite(r.get("fwhm_px"))]
        if cand:
            b = min(cand, key=lambda r: float(r["fwhm_px"]))
            out[filt] = {"best_sub": b.get("name"), "night": b.get("night"),
                         "fwhm_px": _round(b.get("fwhm_px")),
                         "hfr_px": _round(b.get("hfr_px")),
                         "n_stars": int(b.get("n_stars") or 0)}
    return out


# ── classification and cause ────────────────────────────────────────
def load_thresholds():
    t = _read_json(THRESHOLDS, None)
    if isinstance(t, dict) and _finite(t.get("sharp_max")) and _finite(t.get("defocus_min")):
        return {"sharp_max": float(t["sharp_max"]),
                "defocus_min": float(t["defocus_min"]),
                "source": t.get("source") or "experiment"}
    return DEFAULT_THRESHOLDS


def classify(ratio, thresholds) -> str:
    if not _finite(ratio):
        return "unknown"
    if not thresholds:
        return "unclassified"
    if float(ratio) <= thresholds["sharp_max"]:
        return "sharp"
    if float(ratio) <= thresholds["defocus_min"]:
        return "soft"
    return "defocused"


def _rho(a, b) -> float | None:
    """Spearman rank correlation, without requiring scipy."""
    pairs = [(float(x), float(y)) for x, y in zip(a, b) if _finite(x) and _finite(y)]
    if len(pairs) < 4:
        return None
    xs = sorted(range(len(pairs)), key=lambda i: pairs[i][0])
    ys = sorted(range(len(pairs)), key=lambda i: pairs[i][1])
    rx = [0] * len(pairs)
    ry = [0] * len(pairs)
    for rank, i in enumerate(xs):
        rx[i] = rank
    for rank, i in enumerate(ys):
        ry[i] = rank
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((x - mx) * (y - my) for x, y in zip(rx, ry))
    den = math.sqrt(sum((x - mx) ** 2 for x in rx) * sum((y - my) ** 2 for y in ry))
    return num / den if den > 0 else None


def _binned_medians(records: list[dict], field: str, minutes: int = 10):
    """Time-ordered (datetime, median field) in fixed bins."""
    vals = defaultdict(list)
    for r in records:
        dt = _dt_of(r)
        if dt is None or not _finite(r.get(field)):
            continue
        key = dt.replace(minute=(dt.minute // minutes) * minutes, second=0, microsecond=0)
        vals[key].append(float(r[field]))
    return [(k, _median(v)) for k, v in sorted(vals.items())]


def _dt_of(r: dict) -> datetime | None:
    try:
        return datetime.fromisoformat(str(r.get("local")))
    except (TypeError, ValueError):
        return None


def diagnose_cause(records: list[dict]) -> dict:
    """Step, thermal/focus drift, or an airmass-like smooth trend; shape test."""
    recs = [r for r in records if _finite(r.get("ratio"))]
    if not recs:
        return {"primary": "unmeasured", "tests": []}
    recs = sorted(recs, key=lambda r: str(r.get("local") or ""))
    t = [_dt_of(r) for r in recs]
    ratio = [float(r["ratio"]) for r in recs]
    temp = [r.get("ccd_temp") for r in recs]
    fpos = [r.get("focuspos") for r in recs]
    tests = []
    r_time = _rho([x.timestamp() for x in t if x], ratio) if all(t) else None
    r_temp = _rho(temp, ratio)
    r_fpos = _rho(fpos, ratio)
    fpos_span = (max(v for v in fpos if _finite(v)) - min(v for v in fpos if _finite(v))
                 if sum(1 for v in fpos if _finite(v)) >= 2 else 0.0)
    temp_span = (max(v for v in temp if _finite(v)) - min(v for v in temp if _finite(v))
                 if sum(1 for v in temp if _finite(v)) >= 2 else 0.0)
    if r_time is not None:
        tests.append(f"ratio vs time rho={r_time:+.2f}")
    if r_temp is not None:
        tests.append(f"ratio vs CCD-TEMP rho={r_temp:+.2f} (span {temp_span:.1f} C)")
    if r_fpos is not None:
        tests.append(f"ratio vs FOCUSPOS rho={r_fpos:+.2f} (span {fpos_span:.0f})")

    # a step: adjacent 10-minute medians, compared with the local scatter
    bins = _binned_medians(recs, "ratio", 10)
    steps = []
    for (t0, a), (t1, b) in zip(bins, bins[1:]):
        if a is None or b is None:
            continue
        gap = (t1 - t0).total_seconds() / 60.0
        if gap <= 30:
            steps.append((abs(b - a), b - a, t1))
    step = max(steps, key=lambda x: x[0]) if steps else (0.0, 0.0, None)
    if step[0] >= 0.20:
        tests.append(f"step {step[1]:+.2f} at {step[2].isoformat(timespec='minutes') if step[2] else '?'}")

    worst = [r for r in recs if float(r["ratio"]) >= _pct(ratio, 75)]
    best = [r for r in recs if float(r["ratio"]) <= _pct(ratio, 25)]
    shape = {
        "hfr_fwhm_worst": _median([r.get("hfr_fwhm") for r in worst]),
        "hfr_fwhm_best": _median([r.get("hfr_fwhm") for r in best]),
        "ring_dip_worst": _median([r.get("ring_dip") for r in worst]),
        "flat_frac_worst": _median([r.get("flat_frac") for r in worst]),
        "flat_frac_best": _median([r.get("flat_frac") for r in best]),
        "ecc_worst": _median([r.get("ecc") for r in worst]),
    }
    ring = _finite(shape["ring_dip_worst"]) and float(shape["ring_dip_worst"]) > 0.25
    flat = _finite(shape["flat_frac_worst"]) and _finite(shape["flat_frac_best"]) and \
        float(shape["flat_frac_worst"]) > float(shape["flat_frac_best"]) + 0.15
    if ring:
        shape["profile"] = "ring (radial centre dip > 0.25)"
    elif flat:
        shape["profile"] = "flat-topped (flat fraction rose)"
    else:
        shape["profile"] = "Gaussian-like (no centre dip, no flat-top rise)"

    primary = "defocus, cause unresolved"
    if step[0] >= 0.20 and r_time is not None and abs(r_time) < 0.55:
        primary = "step at a target/session start (autofocus missed or focus moved)"
    elif (r_temp is not None and abs(r_temp) >= 0.45 and temp_span >= 0.5) or \
         (r_fpos is not None and abs(r_fpos) >= 0.45 and fpos_span >= 15):
        primary = "thermal/focus drift (ratio follows CCD-TEMP or FOCUSPOS)"
    elif r_time is not None and abs(r_time) >= 0.45:
        primary = "smooth time trend (altitude/airmass-like; airmass not computed)"
    elif _finite(ratio[0]) and float(ratio[0]) > 1.3 and abs(ratio[-1] - ratio[0]) < 0.25:
        primary = ("defocused from the first sub of the target (autofocus missed at the target "
                   "start), no drift within the target")
    if shape["profile"].startswith("ring"):
        primary += "; profile is a ring"
    elif shape["profile"].startswith("flat"):
        primary += "; profile is flat-topped"
    return {"primary": primary, "tests": tests, "shape": shape,
            "ratio_median": _round(_median(ratio)),
            "ratio_first": _round(ratio[0]), "ratio_last": _round(ratio[-1])}


def diagnose_hour(records: list[dict], prev: dict | None = None) -> dict:
    """One hour's cause, from the tests it can actually run in an hour.

    step   the hour's median ratio against the previous hour's (>= 0.20)
    drift  Spearman ratio vs CCD-TEMP / FOCUSPOS inside the hour
    trend  Spearman ratio vs time; a smooth Gaussian profile is altitude/seeing,
           a ring or flat top is focus
    """
    recs = sorted([r for r in records if _finite(r.get("ratio"))],
                  key=lambda r: str(r.get("local") or ""))
    if not recs:
        return {"primary": "unmeasured", "tests": []}
    ratio = [float(r["ratio"]) for r in recs]
    med = _median(ratio)
    t = [_dt_of(r) for r in recs]
    temp = [r.get("ccd_temp") for r in recs]
    fpos = [r.get("focuspos") for r in recs]
    r_time = _rho([x.timestamp() for x in t if x], ratio) if all(t) else None
    r_temp = _rho(temp, ratio)
    r_fpos = _rho(fpos, ratio)
    tests = []
    if r_time is not None:
        tests.append(f"ratio vs time rho={r_time:+.2f}")
    temp_span = (max(v for v in temp if _finite(v)) - min(v for v in temp if _finite(v))
                 if sum(1 for v in temp if _finite(v)) >= 2 else 0.0)
    fpos_span = (max(v for v in fpos if _finite(v)) - min(v for v in fpos if _finite(v))
                 if sum(1 for v in fpos if _finite(v)) >= 2 else 0.0)
    if r_temp is not None:
        tests.append(f"ratio vs CCD-TEMP rho={r_temp:+.2f} (span {temp_span:.1f} C)")
    if r_fpos is not None:
        tests.append(f"ratio vs FOCUSPOS rho={r_fpos:+.2f} (span {fpos_span:.0f})")
    step = (float(med) - float(prev["median_ratio"])
            if prev and _finite(prev.get("median_ratio")) and _finite(med) else None)
    if step is not None:
        tests.append(f"hour median vs previous hour {step:+.2f}")
    ring = _finite(_median([r.get("ring_dip") for r in recs])) and \
        float(_median([r.get("ring_dip") for r in recs])) > 0.25
    flat = _finite(_median([r.get("flat_frac") for r in recs])) and \
        _finite(_median([r.get("hfr_fwhm") for r in recs])) and \
        float(_median([r.get("hfr_fwhm") for r in recs])) > 0.62
    profile = ("ring (radial centre dip > 0.25)" if ring
               else "flat-topped (HFR/FWHM > 0.62)" if flat else "Gaussian-like")
    if step is not None and abs(step) >= 0.20:
        primary = "step at an hour/target boundary (autofocus missed or focus moved)"
    elif r_temp is not None and abs(r_temp) >= 0.45 and temp_span >= 0.5:
        primary = "thermal/focus drift (ratio follows CCD-TEMP)"
    elif r_fpos is not None and abs(r_fpos) >= 0.45 and fpos_span >= 15:
        primary = "focuser drift (ratio follows FOCUSPOS)"
    elif r_time is not None and abs(r_time) >= 0.45:
        primary = "smooth time trend (altitude/airmass/seeing; airmass not computed)"
    elif _finite(med) and float(med) > 1.3:
        primary = "persistent defocus from the first sub (no drift within the hour)"
    else:
        primary = "stable focus"
    if ring:
        primary += "; profile is a ring"
    elif flat:
        primary += "; profile is flat-topped"
    return {"primary": primary, "profile": profile, "tests": tests}


def hourly(records: list[dict], thresholds) -> list[dict]:
    by = defaultdict(list)
    for r in records:
        if r.get("hour"):
            by[str(r["hour"])].append(r)
    out = []
    prev = None
    for hour in sorted(by):
        rs = by[hour]
        ratios = [r.get("ratio") for r in rs if _finite(r.get("ratio"))]
        cls = [classify(r, thresholds) for r in ratios]
        n = len(rs)
        exp = sum(float(r.get("exptime") or 0) for r in rs) / 3600.0
        rec = {
            "hour": hour,
            "n_subs": n,
            "n_measured": len(ratios),
            "integration_hours": round(exp, 4),
            "median_ratio": _round(_median(ratios)),
            "median_fwhm_px": _round(_median([r.get("fwhm_px") for r in rs])),
            "median_fwhm_arcsec": _round(_median([r.get("fwhm_arcsec") for r in rs])),
            "median_hfr_px": _round(_median([r.get("hfr_px") for r in rs])),
            "median_n_stars": _round(_median([r.get("n_stars") for r in rs]), 1),
            "median_ecc": _round(_median([r.get("ecc") for r in rs])),
            "median_hfr_fwhm": _round(_median([r.get("hfr_fwhm") for r in rs])),
            "median_ring_dip": _round(_median([r.get("ring_dip") for r in rs])),
            "median_flat_frac": _round(_median([r.get("flat_frac") for r in rs])),
            "median_ccd_temp": _round(_median([r.get("ccd_temp") for r in rs]), 2),
            "median_focuspos": _median([r.get("focuspos") for r in rs]),
            "median_sky": _round(_median([r.get("sky") for r in rs])),
        }
        if thresholds:
            rec["sharp_frac"] = round(cls.count("sharp") / max(len(cls), 1), 4)
            rec["soft_frac"] = round(cls.count("soft") / max(len(cls), 1), 4)
            rec["defocused_frac"] = round(cls.count("defocused") / max(len(cls), 1), 4)
            rec["sharp_hours"] = round(sum(float(r.get("exptime") or 0) for r, c in zip(rs, cls)
                                           if c == "sharp") / 3600.0, 4)
            rec["soft_hours"] = round(sum(float(r.get("exptime") or 0) for r, c in zip(rs, cls)
                                          if c == "soft") / 3600.0, 4)
            rec["defocused_hours"] = round(sum(float(r.get("exptime") or 0) for r, c in zip(rs, cls)
                                               if c == "defocused") / 3600.0, 4)
            rec["retake_hours"] = round(rec["soft_hours"] + rec["defocused_hours"], 4)
        rec["cause"] = diagnose_hour(rs, prev)
        out.append(rec)
        prev = rec
    return out


def target_report(target_id: str, records: list[dict], ref: dict, thresholds) -> dict:
    records = decorate(records, ref)
    filters = {}
    for filt in ("IRCUT", "LP"):
        rs = [r for r in records if r.get("filter") == filt]
        if not rs:
            continue
        ratios = [r.get("ratio") for r in rs if _finite(r.get("ratio"))]
        cls = [classify(r, thresholds) for r in ratios]
        hours = hourly(rs, thresholds)
        e = ref.get(filt) or {}
        entry = {
            "reference": {"best_sub": e.get("best_sub"), "fwhm_px": e.get("fwhm_px"),
                          "night": e.get("night"), "n_stars": e.get("n_stars")},
            "n_subs": len(rs),
            "n_measured": len(ratios),
            "median_ratio": _round(_median(ratios)),
            "median_fwhm_px": _round(_median([r.get("fwhm_px") for r in rs])),
            "median_fwhm_arcsec": _round(_median([r.get("fwhm_arcsec") for r in rs])),
            "median_hfr_px": _round(_median([r.get("hfr_px") for r in rs])),
            "median_ecc": _round(_median([r.get("ecc") for r in rs])),
            "cause": diagnose_cause(rs),
            "hours": hours,
        }
        if thresholds:
            entry["sharp_frac"] = round(cls.count("sharp") / max(len(cls), 1), 4)
            entry["soft_frac"] = round(cls.count("soft") / max(len(cls), 1), 4)
            entry["defocused_frac"] = round(cls.count("defocused") / max(len(cls), 1), 4)
            for c in ("sharp", "soft", "defocused"):
                entry[f"{c}_hours"] = round(sum(float(r.get("exptime") or 0)
                                                for r, cc in zip(rs, cls) if cc == c) / 3600.0, 4)
            entry["retake_hours"] = round(entry["soft_hours"] + entry["defocused_hours"], 4)
        filters[filt] = entry
    return {
        "target": _target_display(target_id, records[0].get("target_token") if records else target_id),
        "target_id": target_id,
        "generated": _iso_now(),
        "thresholds": thresholds,
        "reference": {f: ref.get(f) for f in ("IRCUT", "LP") if ref.get(f)},
        "own_best": own_best(records),
        "subs": records,
        "filters": filters,
    }


def build_summary(records: list[dict], ref: dict, thresholds) -> dict:
    groups = defaultdict(list)
    for r in records:
        groups[(str(r.get("target_id")), str(r.get("filter")))].append(r)
    targets = {}
    total_retake = 0.0
    for (tid, filt), rs in sorted(groups.items()):
        t = targets.setdefault(tid, {"name": _target_display(tid, rs[0].get("target_token")),
                                     "target_id": tid, "filters": {}})
        tr = target_report(tid, rs, ref, thresholds)["filters"].get(filt, {})
        t["filters"][filt] = {k: v for k, v in tr.items() if k != "hours"}
        t["filters"][filt]["hours"] = tr.get("hours", [])
        if _finite(tr.get("retake_hours")):
            total_retake += float(tr["retake_hours"])
    return {
        "generated": _iso_now(),
        "archive": str(ARCHIVE_DEFAULT),
        "definition": ("ratio = sub median star FWHM / the sharpest archive sub's median FWHM, "
                       "per filter; classes use the experiment's thresholds; retake_hours = "
                       "integration hours in soft + defocused subs"),
        "reference": {f: ref.get(f) for f in ("IRCUT", "LP") if ref.get(f)},
        "thresholds": thresholds,
        "retake_hours": round(total_retake, 3),
        "targets": targets,
    }


# ── printing ────────────────────────────────────────────────────────
def print_night(doc: dict, night: str) -> None:
    print(f"{night}: {doc.get('n_subs', 0)} sub(s), {len(doc.get('targets') or {})} target(s)")
    for tid, t in (doc.get("targets") or {}).items():
        for filt, f in (t.get("filters") or {}).items():
            print(f"  {t.get('name', tid):28s} {filt:5s} n={f.get('n_subs', 0):4d} "
                  f"median ratio {f.get('median_ratio')}  "
                  f"cause: {f.get('cause', {}).get('primary', '')}")
            for h in f.get("hours") or []:
                print(f"      {h['hour'][-5:]}  n={h['n_subs']:3d}  ratio {h.get('median_ratio')}  "
                      f"FWHM {h.get('median_fwhm_arcsec')}\"")


# ── selftest ────────────────────────────────────────────────────────
def _fake_frame(kind: str, seed: int = 7, nstars: int = 45,
                shape=(520, 720)) -> np.ndarray:
    rng = np.random.default_rng(seed)
    H, W = shape
    g = np.full((H, W), 500.0, np.float32)
    Y, X = np.mgrid[0:H, 0:W]
    for _ in range(nstars):
        cx, cy = rng.uniform(30, W - 30), rng.uniform(30, H - 30)
        r = np.hypot(X - cx, Y - cy)
        if kind == "gaussian":
            prof = np.exp(-0.5 * (r / 2.0) ** 2)
        elif kind == "disc":
            prof = 1.0 / (1.0 + np.exp(np.clip((r - 5.0) / 0.8, -40, 40)))
        else:
            prof = (np.exp(-0.5 * ((r - 7.0) / 1.4) ** 2)
                    + 0.20 * np.exp(-0.5 * (r / 1.2) ** 2))
        g += (2200.0 * prof).astype(np.float32)
    g += rng.normal(0.0, 4.0, g.shape).astype(np.float32)
    return g


def selftest() -> int:
    fails = []

    def check(name, ok, detail=""):
        print(f"{'PASS' if ok else 'FAIL'} {name}{': ' + str(detail) if detail else ''}")
        if not ok:
            fails.append(name)

    g = _fake_frame("gaussian")
    d = _fake_frame("disc")
    r = _fake_frame("ring")
    mg, md, mr = measure_stars(g), measure_stars(d), measure_stars(r)
    expect = 2.3548 * 2.0
    check("Gaussian stars found", mg.get("n_stars", 0) >= 30, mg.get("n_stars"))
    check("disc stars found", md.get("n_stars", 0) >= 30, md.get("n_stars"))
    check("ring stars found", mr.get("n_stars", 0) >= 30, mr.get("n_stars"))
    if mg.get("fwhm_px"):
        err = abs(float(mg["fwhm_px"]) - expect) / expect
        check("known Gaussian FWHM recovered within 5%", err <= 0.05,
              f"{mg['fwhm_px']:.3f} vs {expect:.3f} ({100 * err:.1f}%)")
    else:
        check("known Gaussian FWHM recovered within 5%", False, "no measurement")
    check("defocused disc is broader than the Gaussian",
          bool(md.get("fwhm_px")) and float(md["fwhm_px"]) > 1.15 * float(mg.get("fwhm_px") or 1),
          f"{md.get('fwhm_px')} vs {mg.get('fwhm_px')}")
    check("defocused ring is broader than the Gaussian",
          bool(mr.get("fwhm_px")) and float(mr["fwhm_px"]) > 1.15 * float(mg.get("fwhm_px") or 1),
          f"{mr.get('fwhm_px')} vs {mg.get('fwhm_px')}")
    check("ranking is Gaussian < disc < ring",
          float(mg.get("fwhm_px") or 1e9) < float(md.get("fwhm_px") or 0)
          < float(mr.get("fwhm_px") or 0),
          (mg.get("fwhm_px"), md.get("fwhm_px"), mr.get("fwhm_px")))
    check("Gaussian HFR/FWHM is near 0.5", abs(float(mg.get("hfr_fwhm") or 0) - 0.5) < 0.08,
          mg.get("hfr_fwhm"))
    check("ring shows a radial centre dip", float(mr.get("ring_dip") or 0) > 0.25,
          mr.get("ring_dip"))
    check("classifier is ratio-only without thresholds", classify(1.8, None) == "unclassified")
    check("classifier splits at the experiment cuts",
          classify(1.1, {"sharp_max": 1.3, "defocus_min": 2.2}) == "sharp"
          and classify(1.6, {"sharp_max": 1.3, "defocus_min": 2.2}) == "soft"
          and classify(2.5, {"sharp_max": 1.3, "defocus_min": 2.2}) == "defocused")
    check("target id mapping keeps the review ids",
          target_id_for("NGC 7000", "NGC 7000_sub") == "ngc7000"
          and target_id_for("NGC 6871", "NGC 6871_sub") == "ngc6871"
          and target_id_for("M 33", "M 33_sub") == "m33"
          and target_id_for("NGC 2244 Satellite Cluster", "NGC 2244 Satellite Cluster_sub") == "ngc2244")
    print("SELFTEST OK" if not fails else "SELFTEST FAILED: " + ", ".join(fails))
    return 0 if not fails else 1


# ── CLI ─────────────────────────────────────────────────────────────
def _all_targets(records: list[dict]) -> dict[str, list[dict]]:
    out = defaultdict(list)
    for r in records:
        out[str(r.get("target_id") or "unknown")].append(r)
    return out


def _resolve_target(name: str, all_paths: list[Path]) -> tuple[str, list[Path]]:
    want = str(name).strip()
    wid = target_id_for(want, want + "_sub" if not want.endswith("_sub") else want)
    paths = []
    for p in all_paths:
        parse = _parse_name(p.name)
        token = parse["token"] if parse else p.parent.name.replace("_sub", "")
        tid = target_id_for(token, p.parent.name)
        if tid == wid or token.lower() == want.lower() or p.parent.name.lower() == want.lower():
            paths.append(p)
    if not paths:
        raise SystemExit(f"no archive subs for target {name!r} (resolved id {wid})")
    return wid, paths


def main(argv=None) -> int:
    global ARCHIVE_DEFAULT
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("target", nargs="?", default=None)
    ap.add_argument("--night", help="observing night YYYY-MM-DD")
    ap.add_argument("--all", action="store_true", help="measure every sub in the archive")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--root", type=Path, default=None, help="archive root")
    ap.add_argument("--workers", type=int, default=min(6, max(1, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--limit", type=int, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()

    archive = Path(a.root) if a.root else ARCHIVE_DEFAULT
    ARCHIVE_DEFAULT = archive
    DATA.mkdir(parents=True, exist_ok=True)
    paths = archive_subs(archive)
    if a.limit:
        paths = paths[:a.limit]
    if not paths:
        raise SystemExit(f"no Light subs under {archive}")
    cache = load_cache()

    if a.all:
        print(f"{archive}: {len(paths)} sub(s)")
        measure_paths(paths, cache, a.workers)
        records = decorate(cached_records(cache, paths), {})
        ref = build_reference(records)
        _write_json(REFERENCE, ref)
        thresholds = load_thresholds()
        # per-target files
        for tid, rs in _all_targets(records).items():
            doc = target_report(tid, rs, ref, thresholds)
            _write_json(DATA / f"{tid}.json", doc)
        summ = build_summary(records, ref, thresholds)
        _write_json(SUMMARY, summ)
        print(f"reference: " + ", ".join(
            f"{f} {ref[f]['fwhm_px']} px ({ref[f]['best_sub']}, {ref[f]['night']})"
            for f in ("IRCUT", "LP") if f in ref))
        print(f"{len(records)} measured sub(s), {len(_all_targets(records))} target file(s) -> {DATA}")
        return 0

    if a.night:
        if not re.match(r"^\d{4}-\d{2}-\d{2}$", a.night):
            raise SystemExit("--night must be YYYY-MM-DD")
        night_paths = []
        for p in paths:
            parse = _parse_name(p.name)
            if parse and _night_of(parse["dt"]) == a.night:
                night_paths.append(p)
        if not night_paths:
            raise SystemExit(f"no subs for night {a.night}")
        measure_paths(night_paths, cache, a.workers)
        ref = load_reference()
        if not ref:
            raise SystemExit("no reference.json: run --all first")
        thresholds = load_thresholds()
        records = decorate(cached_records(cache, night_paths), ref)
        targets = {}
        for tid, rs in _all_targets(records).items():
            tr = target_report(tid, rs, ref, thresholds)
            targets[tid] = {"name": tr["target"], "filters": tr["filters"]}
        doc = {"night": a.night, "generated": _iso_now(), "n_subs": len(records),
               "reference": ref, "thresholds": thresholds, "targets": targets,
               "subs": records}
        _write_json(DATA / "nights" / f"{a.night}.json", doc)
        print_night(doc, a.night)
        print(f"-> {DATA / 'nights' / (a.night + '.json')}")
        return 0

    if not a.target:
        ap.print_help()
        return 2
    tid, tpaths = _resolve_target(a.target, paths)
    measure_paths(tpaths, cache, a.workers)
    ref = load_reference()
    if not ref:
        raise SystemExit("no reference.json: run --all first")
    thresholds = load_thresholds()
    records = decorate(cached_records(cache, tpaths), ref)
    doc = target_report(tid, records, ref, thresholds)
    _write_json(DATA / f"{tid}.json", doc)
    print(f"{doc['target']} ({tid}): {len(records)} sub(s)")
    for filt, f in doc["filters"].items():
        print(f"  {filt}: median ratio {f.get('median_ratio')}, FWHM {f.get('median_fwhm_arcsec')}\", "
              f"cause {f.get('cause', {}).get('primary')}")
        for h in f.get("hours") or []:
            print(f"      {h['hour'][-5:]} n={h['n_subs']:3d} ratio {h.get('median_ratio')}")
    print(f"-> {DATA / (tid + '.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
