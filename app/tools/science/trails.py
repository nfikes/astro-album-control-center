"""Satellite trail log: every trail as a sky track, with time and pass linking.

    python -m tools.science.trails m31
    python -m tools.science.trails --all
    python -m tools.science.trails --selftest

The detector (tools/satellite_trails.py) already finds the line in each sub.
This module turns its endpoints into ICRS RA/Dec with the SAME sub <-> master
mapping measure.py uses (the affine M in the per-sub science record, then the
master's WCS), assigns the exposure time window, and links pieces of one object
seen in consecutive subs into a pass.

Outputs (git-ignored, per person):
  data/science/trails/<target>.json   one row per trail
  data/science/trail_passes.json      one row per linked pass
  data/science/trails/transforms.json cached sub->master affine for subs that
                                       have no science record (rejected subs)

PRIVACY: sub headers are read only through common.allowed_header(). The site
coordinates are NEVER read here; only sat_match.py reads them, in memory, via
common.site_for_compute().
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import satellite_trails as S  # noqa: E402
from tools.science import common as C  # noqa: E402

TRAILS_DIR = C.DATA / "trails"
PASSES = C.DATA / "trail_passes.json"
TRANSFORMS = TRAILS_DIR / "transforms.json"

PASS_GC_TOL_DEG = 0.05
PASS_RATE_TOL = 0.30          # fractional rate agreement for passing a piece along


# ── small geometry helpers ────────────────────────────────────────────────

def _uv(ra_deg, dec_deg):
    ra, dec = math.radians(ra_deg), math.radians(dec_deg)
    return np.array([math.cos(dec) * math.cos(ra),
                     math.cos(dec) * math.sin(ra),
                     math.sin(dec)], float)


def _ang_deg(a, b) -> float:
    d = float(np.clip(np.dot(a, b), -1.0, 1.0))
    return math.degrees(math.acos(d))


def _sep_deg(ra0, dec0, ra1, dec1) -> float:
    return _ang_deg(_uv(ra0, dec0), _uv(ra1, dec1))


def _pa_deg(ra0, dec0, ra1, dec1) -> float:
    from astropy.coordinates import SkyCoord
    c0 = SkyCoord(ra0, dec0, unit="deg")
    c1 = SkyCoord(ra1, dec1, unit="deg")
    return float(c0.position_angle(c1).deg) % 360.0


def _row_normal(row: dict):
    if row.get("ra0") is None:
        return None
    n = np.cross(_uv(row["ra0"], row["dec0"]), _uv(row["ra1"], row["dec1"]))
    ln = float(np.linalg.norm(n))
    return n / ln if ln > 1e-12 else None


def _row_mid(row: dict):
    a, b = _uv(row["ra0"], row["dec0"]), _uv(row["ra1"], row["dec1"])
    m = a + b
    n = float(np.linalg.norm(m))
    if n < 1e-9:
        return a
    return m / n


def _row_tangent(row: dict):
    a, b = _uv(row["ra0"], row["dec0"]), _uv(row["ra1"], row["dec1"])
    m = _row_mid(row)
    t = b - a
    t = t - m * float(np.dot(t, m))
    n = float(np.linalg.norm(t))
    return t / n if n > 1e-12 else None


def _gc_sep(n1, n2) -> float:
    return math.degrees(math.acos(float(np.clip(abs(np.dot(n1, n2)), 0.0, 1.0))))


def _iso(t: Time) -> str:
    return t.utc.isot


def _utc_pair(date_obs: str, exptime: float):
    t0 = Time(date_obs, scale="utc")
    t1 = t0 + dt.timedelta(seconds=float(exptime))
    return t0, t1


# ── transforms: sub green pixels -> ICRS ──────────────────────────────────

_MASTER_CACHE: dict[str, WCS] = {}


def _master_wcs(tid: str) -> WCS:
    if tid not in _MASTER_CACHE:
        from astropy.io import fits as _fits
        h = _fits.getheader(C.master_path(tid), ignore_missing_end=True)
        _MASTER_CACHE[tid] = WCS(h).celestial
    return _MASTER_CACHE[tid]


def _science_record(tid: str, stem: str):
    for p in (C.SUBS / tid / f"{stem}.json.gz", C.SUBS / tid / f"{stem}.json"):
        if p.exists():
            return C.read_sub(p)
    return None


def _transform_cache() -> dict:
    return C.read_json(TRANSFORMS) or {}


def _save_transform(name: str, M: np.ndarray, source: str) -> None:
    d = _transform_cache()
    d[name] = {"M": [round(float(v), 6) for v in M.reshape(-1)], "source": source}
    C.write_json(TRANSFORMS, d)


def get_transform(tid: str, sub: Path) -> np.ndarray | None:
    """The affine master/2 -> sub-green map, exactly as measure.py resolves it."""
    rec = _science_record(tid, sub.stem)
    if rec and rec.get("M") and len(rec["M"]) == 6:
        return np.array(rec["M"], float).reshape(2, 3)
    cached = _transform_cache().get(sub.name)
    if cached and len(cached.get("M") or []) == 6:
        return np.array(cached["M"], float).reshape(2, 3)
    # A rejected sub has no science record (measure never ran on it). ASTAP's
    # solve of a temporary copy + the master's stars is the same map measure uses.
    try:
        from tools.science import measure as M
        ref = C.read_json(C.DATA / f"refstars_{tid}.json")
        if not ref or not ref.get("stars"):
            ref = M.load_references(tid)
        h = C.allowed_header(sub)
        d = fits.getdata(sub).astype(np.float32)
        g = d[0::2, 0::2] + d[1::2, 1::2]
        hp = cv2.GaussianBlur(g - cv2.blur(g, (61, 61)), (0, 0), 1.0)
        sky = float(1.4826 * np.median(np.abs(hp - np.median(hp))))
        peaks = M._sub_peaks(hp, sky)
        ref_xy = np.array([[s["x"] / 2.0, s["y"] / 2.0] for s in ref["stars"]], np.float32)
        Mt, _n, _method = C.resolve_transform(
            ref_xy, peaks, None, None, C.sub_date(sub), ref, sub, h,
            astap_dir=C.DATA / ".astap")
        if Mt is None:
            return None
        _save_transform(sub.name, Mt, "astap")
        return Mt
    except Exception:  # noqa: BLE001 — a missing map is reported on the row, not fatal
        return None


def pixel_to_sky(M: np.ndarray, w: WCS, x_full, y_full):
    """Full-res sub pixel (x, y) -> ICRS (ra_deg, dec_deg).

    Detector coordinates are 2x2-binned. A binned pixel (i, j) is the 2x2 block
    whose full-res centre is (2i+0.5, 2j+0.5), so the green coordinate is
    ((x-0.5)/2, (y-0.5)/2). M maps master/2 -> sub green; the master WCS is at
    full master pixels, hence the factor 2 after inverting M.
    """
    gx = (np.asarray(x_full, float) - 0.5) / 2.0
    gy = (np.asarray(y_full, float) - 0.5) / 2.0
    Minv = cv2.invertAffineTransform(M)
    xm = Minv[0, 0] * gx + Minv[0, 1] * gy + Minv[0, 2]
    ym = Minv[1, 0] * gx + Minv[1, 1] * gy + Minv[1, 2]
    ra, dec = w.pixel_to_world_values(2.0 * xm, 2.0 * ym)
    return float(ra) % 360.0, float(dec)


# ── flashing / kind features ──────────────────────────────────────────────

def flashing_from_profile(profile) -> tuple[bool, dict]:
    """Periodic brightness along the trail (a tumbling object), from the 16 segments."""
    p = np.asarray(profile, float)
    p = p[np.isfinite(p)]
    if len(p) < 8:
        return False, {"reason": "profile too short"}
    mean = float(np.mean(p))
    if mean <= 0:
        return False, {"reason": "no positive profile"}
    q = p - np.convolve(p, np.ones(3) / 3.0, mode="same")
    var = float(np.sum(q * q))
    if var <= 0:
        return False, {"reason": "flat profile"}
    ac = np.correlate(q, q, mode="full")[len(q) - 1:]
    ac /= ac[0]
    best_lag, best_val = 0, 0.0
    for lag in range(2, len(q) // 2 + 1):
        if ac[lag] > ac[lag - 1] and (lag + 1 >= len(ac) or ac[lag] >= ac[lag + 1]):
            if ac[lag] > best_val:
                best_lag, best_val = lag, float(ac[lag])
    repeats = 0
    if best_lag:
        for k in (1, 2, 3):
            lag = best_lag * k
            if lag < len(ac) and ac[lag] > 0.20:
                repeats += 1
    variation = float(np.ptp(p) / abs(mean)) if mean else 0.0
    ok = bool(best_val >= 0.40 and repeats >= 2 and variation >= 0.10)
    return ok, {"lag_segments": int(best_lag), "autocorr": round(best_val, 3),
                "repeats": int(repeats), "ptp_over_mean": round(variation, 3)}


def _bayer_colour(sub: Path, rec: dict) -> float | None:
    """Colour spread of the trail across the 4 Bayer channels (GRBG), or None."""
    try:
        d = np.asarray(fits.getdata(sub), np.float32)
        if d.ndim != 2:
            return None
        x0, y0, x1, y1 = rec["x0"], rec["y0"], rec["x1"], rec["y1"]
        n = max(20, int(math.hypot(x1 - x0, y1 - y0)))
        t = np.linspace(0.1, 0.9, n)
        xs = x0 + t * (x1 - x0)
        ys = y0 + t * (y1 - y0)
        vals = []
        for oy, ox in ((0, 0), (0, 1), (1, 0), (1, 1)):
            xi = np.clip(np.round(xs).astype(int) + ox, 0, d.shape[1] - 1)
            yi = np.clip(np.round(ys).astype(int) + oy, 0, d.shape[0] - 1)
            vals.append(float(np.median(d[yi, xi])))
        med = float(np.median(vals))
        if med <= 0:
            return None
        return float((max(vals) - min(vals)) / med)
    except Exception:  # noqa: BLE001
        return None


# ── one trail row ─────────────────────────────────────────────────────────

def row_from_rec(tid: str, sub: Path, rec: dict, M: np.ndarray, w: WCS,
                 index: int = 0) -> dict:
    h = C.allowed_header(sub)
    exptime = float(h.get("EXPTIME") or 0.0)
    date_obs = str(h.get("DATE-OBS") or "")
    filt = C.filter_of(sub)
    if filt == "?":
        filt = str(h.get("FILTER") or "").strip()
    t0, t1 = _utc_pair(date_obs, exptime)
    ra0, dec0 = pixel_to_sky(M, w, rec["x0"], rec["y0"])
    ra1, dec1 = pixel_to_sky(M, w, rec["x1"], rec["y1"])
    length_deg = _sep_deg(ra0, dec0, ra1, dec1)
    both_inside = (not rec["edge0"]) and (not rec["edge1"])
    rate = round(length_deg / exptime, 7) if both_inside and exptime > 0 else None
    flash, flash_details = flashing_from_profile(rec.get("profile") or [])
    colour = _bayer_colour(sub, rec)
    length_px = math.hypot(rec["x1"] - rec["x0"], rec["y1"] - rec["y0"])
    prof = rec.get("profile") or []
    features = {
        "length_deg": round(length_deg, 6),
        "length_px": round(float(length_px), 1),
        "rate_deg_s": rate,
        "width_px": rec.get("width_px"),
        "peak_sigma": rec.get("peak"),
        "edge0": bool(rec["edge0"]),
        "edge1": bool(rec["edge1"]),
        "both_ends_inside": bool(both_inside),
        "profile_mean": round(float(np.mean(prof)), 3) if prof else None,
        "profile_ptp": round(float(np.ptp(prof)), 3) if prof else None,
        "bayer_colour_spread": round(colour, 3) if colour is not None else None,
        "flash": flash_details,
    }
    night = date_obs[:10]
    row = {
        "id": f"{tid}-{sub.stem[-15:]}-{index}",
        "target": tid,
        "night": night,
        "sub": sub.name,
        "date_obs": date_obs,
        "exptime": exptime,
        "filter": filt,
        "utc_start": _iso(t0),
        "utc_end": _iso(t1),
        "x0": rec["x0"], "y0": rec["y0"], "x1": rec["x1"], "y1": rec["y1"],
        "edge0": bool(rec["edge0"]), "edge1": bool(rec["edge1"]),
        "width_px": rec.get("width_px"),
        "profile": rec.get("profile") or [],
        "peak": rec.get("peak"),
        "length_px": round(float(length_px), 2),
        "angle_deg": rec.get("angle"),
        "rho": rec.get("rho"),
        "excess_sigma": rec.get("excess"),
        "ra0": round(ra0, 7), "dec0": round(dec0, 7),
        "ra1": round(ra1, 7), "dec1": round(dec1, 7),
        "rate_deg_s": rate,
        # An inside end can be the exposure start or end (or a shadow entry/exit).
        "time_candidates0": ([] if rec["edge0"] else [_iso(t0), _iso(t1)]),
        "time_candidates1": ([] if rec["edge1"] else [_iso(t0), _iso(t1)]),
        "utc0": None, "utc1": None,
        "direction_resolved": False,
        "pass_id": None,
        "time_uncertainty_s": round(exptime / 2.0, 3) if (not rec["edge0"] or not rec["edge1"]) else None,
        "flashing": bool(flash),
        "features": features,
        "match": None,
        "match_status": None,
        "match_candidates": [],
        "kind_guess": None,
    }
    return row


def _rate_consistent(a, b) -> bool:
    if a is None or b is None:
        return True
    hi, lo = max(float(a), float(b)), min(float(a), float(b))
    if hi <= 0:
        return True
    return (hi - lo) <= max(PASS_RATE_TOL * hi, 0.01)


# ── pass linking ──────────────────────────────────────────────────────────

def link_rows(rows: list[dict]) -> list[dict]:
    """Greedy link of consecutive pieces into passes, then direction/time resolve."""
    out: list[dict] = []
    by_target: dict[str, list[dict]] = {}
    for r in rows:
        by_target.setdefault(r.get("target") or "?", []).append(r)
    for tid, rr in by_target.items():
        rr = sorted(rr, key=lambda z: (z.get("date_obs") or "", z.get("id") or ""))
        chains: list[list[dict]] = []
        for row in rr:
            best, best_gap = None, None
            if row.get("ra0") is None:
                chains.append([row])
                continue
            nrow = _row_normal(row)
            try:
                trow = Time(row["utc_start"], scale="utc")
            except Exception:  # noqa: BLE001
                chains.append([row])
                continue
            for ch in chains:
                last = ch[-1]
                if last.get("ra0") is None:
                    continue
                try:
                    tlast = Time(last["utc_start"], scale="utc")
                    gap = float((trow - tlast).sec)
                except Exception:  # noqa: BLE001
                    continue
                expt = max(float(last.get("exptime") or row.get("exptime") or 0.0),
                           float(row.get("exptime") or 0.0))
                if gap < -0.5 or gap > 2.0 * expt + 5.0:
                    continue
                nlast = _row_normal(last)
                if nrow is None or nlast is None or _gc_sep(nrow, nlast) > PASS_GC_TOL_DEG:
                    continue
                if not _rate_consistent(last.get("rate_deg_s"), row.get("rate_deg_s")):
                    continue
                if best_gap is None or gap < best_gap:
                    best, best_gap = ch, gap
            if best is None:
                chains.append([row])
            else:
                best.append(row)
        for i, ch in enumerate(chains, 1):
            out.append(_make_pass(tid, ch, i))
    return out


def _make_pass(tid: str, chain: list[dict], index: int) -> dict:
    resolved = False
    dvec = None
    if len(chain) >= 2 and all(r.get("ra0") is not None for r in chain):
        m0, m1 = _row_mid(chain[0]), _row_mid(chain[-1])
        if _ang_deg(m0, m1) > math.radians(0.02):
            dvec = m1 - m0
            dvec = dvec - m0 * float(np.dot(dvec, m0))
            n = float(np.linalg.norm(dvec))
            if n > 1e-12:
                dvec /= n
                resolved = True
    oriented: list[tuple[dict, bool]] = []    # (row, swap ends)
    for r in chain:
        swap = False
        if resolved:
            t = _row_tangent(r)
            if t is not None and float(np.dot(t, dvec)) < 0:
                swap = True
        oriented.append((r, swap))

    track: list[list] = []
    times: list[Time] = []
    for r, swap in oriented:
        if r.get("ra0") is None:
            continue
        t0 = Time(r["utc_start"], scale="utc")
        t1 = Time(r["utc_end"], scale="utc")
        expt = float(r.get("exptime") or 0.0)
        ends = [("tail", r["ra0"], r["dec0"], r["edge0"], t0),
                ("head", r["ra1"], r["dec1"], r["edge1"], t1)]
        if swap:
            ends = [("head", r["ra1"], r["dec1"], r["edge1"], t1),
                    ("tail", r["ra0"], r["dec0"], r["edge0"], t0)]
        assigned: dict[str, str | None] = {"tail": None, "head": None}
        if resolved:
            if not r["edge0"] and not r["edge1"]:
                assigned["tail"], assigned["head"] = _iso(t0), _iso(t1)
            elif r["edge0"] and not r["edge1"]:
                # the inside end is where the object was at exposure end
                assigned["head"] = _iso(t1)
            elif not r["edge0"] and r["edge1"]:
                assigned["tail"] = _iso(t0)
        # write back to the stored endpoint order (x0/y0 first)
        if not swap:
            r["utc0"], r["utc1"] = assigned["tail"], assigned["head"]
        else:
            r["utc0"], r["utc1"] = assigned["head"], assigned["tail"]
        r["direction_resolved"] = bool(resolved)
        for _name, ra, dec, _edge, _t in ends:
            utc = assigned["tail"] if _name == "tail" else assigned["head"]
            track.append([round(float(ra), 7), round(float(dec), 7), utc])
            if utc:
                times.append(Time(utc, scale="utc"))
        if not resolved:
            # a piece without direction still covers its whole exposure window
            if expt > 0:
                times.extend([t0, t1])
    if not track:
        return {}

    rates = [float(r["rate_deg_s"]) for r in chain if r.get("rate_deg_s") is not None]
    rate = float(np.median(rates)) if rates else None
    if rate is None and len(chain) >= 2 and all(r.get("ra0") is not None for r in chain):
        try:
            ta = Time(chain[0]["utc_start"], scale="utc") + dt.timedelta(seconds=float(chain[0]["exptime"]) / 2)
            tb = Time(chain[-1]["utc_start"], scale="utc") + dt.timedelta(seconds=float(chain[-1]["exptime"]) / 2)
            dts = abs(float((tb - ta).to_sec))
            if dts > 0:
                rate = _ang_deg(_row_mid(chain[0]), _row_mid(chain[-1])) / dts
        except Exception:  # noqa: BLE001
            rate = None
    tmin = min(times).isot if times else chain[0].get("utc_start")
    tmax = max(times).isot if times else chain[-1].get("utc_end")

    pa = None
    if len(track) >= 2 and track[0][0] is not None and track[-1][0] is not None:
        pa = round(_pa_deg(track[0][0], track[0][1], track[-1][0], track[-1][1]), 2)
    matches = [r.get("match") for r in chain if r.get("match")]
    kinds = [r.get("kind_guess") for r in chain if r.get("kind_guess")]
    statuses = [r.get("match_status") for r in chain if r.get("match_status")]
    expt = max((float(r.get("exptime") or 0.0) for r in chain), default=0.0)
    if resolved and any((not r["edge0"]) or (not r["edge1"]) for r in chain):
        unc = round(max(0.25, expt * 0.02), 3)
    else:
        unc = round(expt / 2.0, 3) if expt else None
    pid = f"{tid}-{str(chain[0].get('night') or '').replace('-', '')}-{index:03d}"
    for r in chain:
        r["pass_id"] = pid
    return {
        "id": pid,
        "target": tid,
        "night": chain[0].get("night"),
        "utc_first": tmin,
        "utc_last": tmax,
        "time_uncertainty_s": unc,
        "track": track,
        "rate_deg_s": round(rate, 7) if rate is not None else None,
        "pa_deg": pa,
        "direction_resolved": bool(resolved),
        "n_subs": len({r.get("sub") for r in chain}),
        "n_trails": len(chain),
        "peak": max((float(r.get("peak") or 0.0) for r in chain), default=None),
        "flashing": any(bool(r.get("flashing")) for r in chain),
        "match": matches[0] if len(matches) == 1 else None,
        "match_status": ("ambiguous" if len({m.get("norad") for m in matches}) > 1
                         else (statuses[0] if statuses else None)),
        "kind_guess": kinds[0] if len(kinds) == 1 else None,
    }


# ── target discovery and processing ──────────────────────────────────────

def _folder_map() -> dict[str, str]:
    out = {}
    try:
        from pipeline.pipelines import TARGETS
        for tid, t in TARGETS.items():
            for f in [getattr(t, "usb_folder", None)] + list(getattr(t, "also_folders", ()) or ()):
                if f:
                    out[str(f)] = tid
    except Exception:  # noqa: BLE001
        pass
    return out


_FOLDERS: dict[str, str] | None = None


def tid_for_path(p: Path) -> str | None:
    global _FOLDERS
    p = Path(p)
    if p.parent.name == "subs" and p.parent.parent.parent.name == "siril":
        return p.parent.parent.name
    if _FOLDERS is None:
        _FOLDERS = _folder_map()
    return _FOLDERS.get(p.parent.name)


def find_sub(name: str, tid_hint: str | None = None) -> Path | None:
    if tid_hint:
        p = ROOT / "siril" / tid_hint / "subs" / name
        if p.exists():
            return p
    for d in sorted((ROOT / "siril").glob("*/subs")):
        p = d / name
        if p.exists():
            return p
    for p in sorted((ROOT / "seestar_stash").glob(f"*/{name}")):
        if p.is_file():
            return p
    for p in sorted((ROOT / "archive").glob(f"**/{name}")):
        if p.is_file():
            return p
    return None


def trailed_subs(target: str | None = None) -> list[tuple[str, Path, list[dict]]]:
    """Every cached sub with a trail, its target and records with endpoint fields."""
    if not S.CACHE.exists():
        return []
    try:
        cache = json.loads(S.CACHE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    out = []
    changed = False
    for key, recs in cache.items():
        if key == "_version" or not recs:
            continue
        if any("error" in r for r in recs):
            continue
        name = key.split("|", 1)[0]
        tid = None
        p = find_sub(name)
        if p is None:
            continue
        tid = tid_for_path(p)
        if tid is None:
            continue
        if target and tid != target:
            continue
        fixed = []
        for rec in recs:
            if "x0" not in rec:
                try:
                    S.details_for(p, rec)
                    changed = True
                except Exception:  # noqa: BLE001
                    continue
            if "x0" in rec:
                fixed.append(rec)
        if fixed:
            out.append((tid, p, fixed))
    if changed:
        try:
            S.CACHE.write_text(json.dumps(cache, indent=1), encoding="utf-8")
        except OSError:
            pass
    return out


def build_target(tid: str, force: bool = False, passes: bool = True) -> dict:
    p_out = TRAILS_DIR / f"{tid}.json"
    doc = C.read_json(p_out) or {"target": tid, "trails": []}
    rows = doc.setdefault("trails", [])
    if force:
        rows = []
        doc["trails"] = rows
    done = {r.get("sub") for r in rows if not r.get("error")}
    w = None
    added = 0
    for t, sub, recs in trailed_subs(tid):
        if sub.name in done and not force:
            continue
        try:
            M = get_transform(tid, sub)
            if M is None:
                for i, rec in enumerate(recs):
                    rows.append({
                        "id": f"{tid}-{sub.stem[-15:]}-{i}", "target": tid, "sub": sub.name,
                        "date_obs": str(C.allowed_header(sub).get("DATE-OBS") or ""),
                        "error": "no sub->master transform",
                        "x0": rec.get("x0"), "y0": rec.get("y0"),
                        "x1": rec.get("x1"), "y1": rec.get("y1"),
                        "match": None, "match_status": "unmatchable",
                    })
                added += len(recs)
                continue
            if w is None:
                w = _master_wcs(tid)
            for i, rec in enumerate(recs):
                rows.append(row_from_rec(tid, sub, rec, M, w, i))
            added += len(recs)
        except Exception as e:  # noqa: BLE001 — one bad sub must not stop a target
            print(f"  ! {tid} {sub.name}: {type(e).__name__}: {e}", flush=True)
            rows.append({"id": f"{tid}-{sub.stem[-15:]}-0", "target": tid, "sub": sub.name,
                         "error": f"{type(e).__name__}: {e}", "match": None,
                         "match_status": "unmatchable"})
    rows.sort(key=lambda r: (r.get("date_obs") or "", r.get("sub") or "", r.get("id") or ""))
    if not rows and not p_out.exists() and not force:
        return doc
    doc["target"] = tid
    doc["n_trails"] = len([r for r in rows if not r.get("error")])
    doc["generated_utc"] = Time.now().utc.isot
    C.write_json(p_out, doc)
    if passes:
        build_passes()
    print(f"{tid}: {len(rows)} trail rows ({added} new) -> {p_out.relative_to(ROOT)}", flush=True)
    return doc


def _trail_docs() -> list[tuple[str, dict]]:
    out = []
    if not TRAILS_DIR.exists():
        return out
    for p in sorted(TRAILS_DIR.glob("*.json")):
        if p.name == "transforms.json":
            continue
        d = C.read_json(p)
        if d and isinstance(d.get("trails"), list):
            out.append((p.stem, d))
    return out


def build_passes() -> dict:
    all_passes: list[dict] = []
    trail_counts: dict[str, int] = {}
    n_trails = 0
    for tid, doc in _trail_docs():
        valid = [r for r in doc.get("trails", []) if not r.get("error") and r.get("ra0") is not None]
        for r in valid:
            r["pass_id"] = None
            r["direction_resolved"] = False
            r["utc0"] = None
            r["utc1"] = None
        passes = link_rows(valid)
        all_passes.extend(passes)
        n_trails += len(valid)
        local_counts: dict[str, int] = {}
        for r in valid:
            key = r.get("match_status") or "none"
            local_counts[key] = local_counts.get(key, 0) + 1
            trail_counts[key] = trail_counts.get(key, 0) + 1
        doc["n_trails"] = len(valid)
        doc["match_counts"] = local_counts
        C.write_json(TRAILS_DIR / f"{tid}.json", doc)
    all_passes.sort(key=lambda p: (p.get("utc_first") or "", p.get("target") or "", p.get("id") or ""))
    pass_counts: dict[str, int] = {}
    for p in all_passes:
        key = p.get("match_status") or "none"
        pass_counts[key] = pass_counts.get(key, 0) + 1
    counts = {"passes": len(all_passes), "trails": n_trails,
              "pass_match": pass_counts, "trail_match": trail_counts}
    doc = {"generated_utc": Time.now().utc.isot, "counts": counts, "passes": all_passes}
    C.write_json(PASSES, doc)
    print(f"passes: {len(all_passes)} from {n_trails} trail rows -> {PASSES.relative_to(ROOT)}", flush=True)
    return doc


# ── DATE-OBS semantics ────────────────────────────────────────────────────

def date_obs_evidence(max_targets: int = 10, per_target: int = 120) -> dict:
    """Does DATE-OBS mark the exposure start, middle or end?

    Compares DATE-EXP - DATE-OBS with EXPTIME (start -> ratio ~1, middle ~0.5,
    end ~0) and consecutive-sub spacing with EXPTIME. Header keys are read only
    through allowed_header().
    """
    gaps, ratios, fracs = [], [], []
    dec_places = 0
    dirs = sorted((ROOT / "siril").glob("*/subs"))[:max_targets]
    for d in dirs:
        rows = []
        for p in sorted(d.glob("*.fit"))[:per_target]:
            try:
                h = C.allowed_header(p)
                raw = str(h["DATE-OBS"])
                if "." in raw:
                    dec_places = max(dec_places, len(raw.split(".")[1]))
                d0 = dt.datetime.fromisoformat(raw)
                ex = float(h.get("EXPTIME") or 0.0)
                de = h.get("DATE-EXP")
            except Exception:  # noqa: BLE001
                continue
            if ex <= 0:
                continue
            rows.append((d0, ex, de))
            if de:
                try:
                    dif = (dt.datetime.fromisoformat(str(de)) - d0).total_seconds()
                    ratios.append(dif / ex)
                    fracs.append(dif)
                except ValueError:
                    pass
        for (t0, e0, _), (t1, _e1, _) in zip(rows, rows[1:]):
            gap = (t1 - t0).total_seconds()
            if 0 < gap < 10 * e0:
                gaps.append(gap / e0)
    return {
        "subs_sampled": len(ratios),
        "median_dateexp_minus_dateobs_over_exptime": round(float(np.median(ratios)), 4) if ratios else None,
        "median_consecutive_gap_over_exptime": round(float(np.median(gaps)), 4) if gaps else None,
        "median_dateexp_minus_dateobs_s": round(float(np.median(fracs)), 3) if fracs else None,
        "dateobs_decimal_places": dec_places,
        "finding": ("DATE-OBS marks the exposure START"
                    if ratios and float(np.median(ratios)) > 0.9 else
                    "DATE-OBS marks the exposure MIDDLE"
                    if ratios and float(np.median(ratios)) > 0.3 else
                    "DATE-OBS marks the exposure END" if ratios else "no DATE-EXP"),
    }


# ── cross-check: credible tags with an extreme point under a trail ─────────

def credible_tag_trail_hits() -> dict:
    """Count credible tags whose extreme point falls under a trail, no re-measure.

    This reuses the per-sub records and the same outlier rule as vet.py; it
    only asks whether the star's green-pixel position lies inside the trail's
    masking radius on that sub.
    """
    from tools.science import measure as M
    from tools.science import vet
    hit_tags = 0
    hit_points = 0
    by_target: dict[str, int] = {}
    examples = []
    index = C.read_json(C.DATA / "index.json") or {}
    total_credible = sum(int(t.get("n_credible") or 0) for t in (index.get("targets") or []))
    tids = sorted({t for t, _p, _r in trailed_subs()})
    for tid in tids:
        tags = C.read_json(C.DATA / f"tags_{tid}.json") or {}
        cat = C.read_json(C.DATA / f"catalogue_{tid}.json") or {}
        stars = cat.get("stars") or {}
        wanted = set()
        rows = []
        for key, lst in (tags.get("tags") or {}).items():
            for row in lst:
                if not row.get("credible"):
                    continue
                idx = (stars.get(str(row.get("id"))) or {}).get("idx")
                if idx is not None:
                    wanted.add(int(idx))
                    rows.append((key, row, int(idx)))
        if not rows:
            continue
        points, _cal, _nm = vet._collect_points(tid, wanted)
        for key, row, idx in rows:
            pts = points.get(idx) or []
            if not pts:
                continue
            mags = np.asarray([p["mag"] for p in pts], float)
            med = float(np.median(mags))
            sig = max(float(C.robust_sigma(mags)),
                      float(np.median([p["err"] for p in pts])), 0.004)
            if key == "transit_candidate":
                try:
                    start = float(row.get("start_mjd"))
                    dur = float(row.get("duration_h") or 0.0)
                    lo, hi = start - 0.003, start + max(dur / 24.0, 0.02) + 0.003
                    out = [p for p in pts if lo <= p["mjd"] <= hi and (p["mag"] - med) > 3.0 * sig]
                except (TypeError, ValueError):
                    out = []
                if not out:
                    out = [p for p in pts if (p["mag"] - med) > 3.0 * sig]
            else:
                out = [p for p in pts if abs(p["mag"] - med) > 3.0 * sig]
            hit = False
            for p in out:
                subp = find_sub(p.get("sub") or "", tid)
                if subp is None:
                    continue
                segs = S.segments(subp)
                if not segs:
                    continue
                under, _n = M.mask_stars_under_trails([p["x"]], [p["y"]], segs, 3.0)
                if bool(under[0]):
                    hit = True
                    hit_points += 1
                    if len(examples) < 12:
                        examples.append({"target": tid, "tag": row.get("id"),
                                         "sub": p.get("sub"), "night": p.get("night"),
                                         "x": round(float(p["x"]), 2),
                                         "y": round(float(p["y"]), 2)})
            if hit:
                hit_tags += 1
                by_target[tid] = by_target.get(tid, 0) + 1
    return {"credible_tags_total": total_credible,
            "credible_tags_under_trail": hit_tags,
            "extreme_points_under_trail": hit_points,
            "by_target": by_target, "examples": examples}


# ── selftest ──────────────────────────────────────────────────────────────

def _selftest_subs(n: int = 2):
    """Real subs with a science record + M, and their matching sub files.

    For n=2 it returns a genuinely consecutive pair (gap within the pass rule),
    not merely the first two files, so the pass test is not data-order luck.
    """
    for tid in ("ngc7000", "ngc6871", "ngc1365", "m31", "m8"):
        found = []
        for p in sorted((ROOT / "siril" / tid / "subs").glob("*.fit")):
            rec = _science_record(tid, p.stem)
            if rec and rec.get("ok") and rec.get("M") and len(rec["M"]) == 6:
                found.append((tid, p, rec))
        if n == 1 and found:
            return found[:1]
        for a, b in zip(found, found[1:]):
            try:
                gap = (C.sub_date(b[1]) - C.sub_date(a[1])).total_seconds()
                expt = max(float(a[2].get("exptime") or 0.0), float(b[2].get("exptime") or 0.0))
            except Exception:  # noqa: BLE001
                continue
            if 0 < gap <= 2.0 * expt + 5.0:
                return [a, b]
    return []


def _inject(path: Path, x0, y0, x1, y1, amp=500.0, width=2.0) -> None:
    with fits.open(path) as hdul:
        d = hdul[0].data
        header = hdul[0].header.copy()
    a = d.astype(np.float32)
    mask = np.zeros(a.shape, np.float32)
    cv2.line(mask, (int(round(x0)), int(round(y0))), (int(round(x1)), int(round(y1))), 1.0, 1)
    mask = cv2.GaussianBlur(mask, (0, 0), float(width))
    mx = float(mask.max()) or 1.0
    a = a + amp * (mask / mx)
    fits.writeto(path, np.clip(a, 0, 65535).astype(d.dtype), header=header, overwrite=True)


def _test_endpoints_and_rate(tmp: Path) -> bool:
    got = _selftest_subs(1)
    if not got:
        print("FAIL selftest: no real sub with a science transform", flush=True)
        return False
    tid, real, rec = got[0]
    copy = tmp / "endpoint.fit"
    copy.write_bytes(real.read_bytes())
    M = np.array(rec["M"], float).reshape(2, 3)
    w = _master_wcs(tid)
    # a reference star near the middle, so the same line also tests the mask
    xs, ys = rec.get("x") or [], rec.get("y") or []
    if not xs:
        print("FAIL selftest: science record has no measured stars", flush=True)
        return False
    k = int(np.argmin([(x - 540) ** 2 + (y - 960) ** 2 for x, y in zip(xs, ys)]))
    sx, sy = 2.0 * xs[k] + 0.5, 2.0 * ys[k] + 0.5
    x0, y0 = sx - 320.0, sy - 460.0
    x1, y1 = sx + 320.0, sy + 460.0
    _inject(copy, x0, y0, x1, y1)
    recs = S.trails(copy)
    if not recs:
        print("FAIL selftest: synthetic trail not detected", flush=True)
        return False
    det = max(recs, key=lambda r: r["length"])
    e0 = math.hypot(det["x0"] - x0, det["y0"] - y0)
    e1 = math.hypot(det["x1"] - x1, det["y1"] - y1)
    er0 = math.hypot(det["x0"] - x1, det["y0"] - y1)
    er1 = math.hypot(det["x1"] - x0, det["y1"] - y0)
    end_err = min(max(e0, e1), max(er0, er1))
    if end_err > 3.0:
        print(f"FAIL selftest: endpoint error {end_err:.2f} px > 3 px", flush=True)
        return False
    # expected sky from the same mapping, computed explicitly here
    def expect(x, y):
        return pixel_to_sky(M, w, x, y)
    er = expect(x0, y0)
    er2 = expect(x1, y1)
    row = row_from_rec(tid, copy, det, M, w)
    ra_err = _sep_deg(row["ra0"], row["dec0"], er[0], er[1]) * 3600.0
    ra_err2 = _sep_deg(row["ra1"], row["dec1"], er2[0], er2[1]) * 3600.0
    ra_err = min(max(ra_err, ra_err2), _sep_deg(row["ra0"], row["dec0"], er2[0], er2[1]) * 3600.0,
                 _sep_deg(row["ra1"], row["dec1"], er[0], er[1]) * 3600.0)
    if ra_err > 15.0:
        print(f"FAIL selftest: RA/Dec error {ra_err:.1f} arcsec > 15", flush=True)
        return False
    rate = _sep_deg(er[0], er[1], er2[0], er2[1]) / float(rec.get("exptime") or 20.0)
    if row["edge0"] or row["edge1"]:
        print("FAIL selftest: injected trail was not both-ends-inside", flush=True)
        return False
    if row["rate_deg_s"] is None:
        print("FAIL selftest: both-ends-inside rate missing", flush=True)
        return False
    rerr = abs(row["rate_deg_s"] - rate) / rate if rate else 1.0
    if rerr > 0.05:
        print(f"FAIL selftest: rate error {100 * rerr:.2f}% > 5%", flush=True)
        return False
    # mask: a star on the line must be gone from the measured ids
    from tools.science import measure
    ref = C.read_json(C.DATA / f"refstars_{tid}.json")
    out = tmp / "mask"
    mrec = measure.measure_one(tid, copy, ref, M, save=True, out_dir=out, trail_segments=[det])
    star_id = None
    for s in ref.get("stars", []):
        if abs(s["x"] / 2.0 - xs[k]) < 0.8 and abs(s["y"] / 2.0 - ys[k]) < 0.8:
            star_id = int(s.get("idx"))
            break
    masked = int(mrec.get("stars_trail_masked") or 0)
    if masked < 1 or (star_id is not None and star_id in set(mrec.get("ids") or [])):
        print(f"FAIL selftest: star under trail not masked (masked={masked}, id={star_id})", flush=True)
        return False
    print(f"PASS endpoints {end_err:.2f} px, RA/Dec {ra_err:.1f} arcsec, rate {100 * rerr:.2f}%, "
          f"stars_trail_masked {masked}", flush=True)
    return True


def _test_pass(tmp: Path) -> bool:
    got = _selftest_subs(2)
    if len(got) < 2:
        print("FAIL selftest: need two consecutive real subs for the pass test", flush=True)
        return False
    tid, p1, r1 = got[0]
    _tid2, p2, r2 = got[1]
    if p2.parent != p1.parent:
        print("FAIL selftest: pass test subs are not from one target", flush=True)
        return False
    a, b = tmp / "pass_a.fit", tmp / "pass_b.fit"
    a.write_bytes(p1.read_bytes())
    b.write_bytes(p2.read_bytes())
    # two collinear pieces, second shifted along the line: one pass, right direction
    ax0, ay0, ax1, ay1 = 650.0, 1000.0, 1050.0, 1700.0
    bx0, by0, bx1, by1 = 1050.0, 1700.0, 1450.0, 2400.0
    _inject(a, ax0, ay0, ax1, ay1)
    _inject(b, bx0, by0, bx1, by1)
    w = _master_wcs(tid)
    rows = []
    for sub, (x0, y0, x1, y1), rec in ((a, (ax0, ay0, ax1, ay1), r1),
                                       (b, (bx0, by0, bx1, by1), r2)):
        dets = S.trails(sub)
        if not dets:
            print(f"FAIL selftest: pass piece not detected in {sub.name}", flush=True)
            return False
        det = max(dets, key=lambda r: r["length"])
        M = np.array(rec["M"], float).reshape(2, 3)
        row = row_from_rec(tid, sub, det, M, w)
        rows.append(row)
    passes = link_rows(rows)
    if len(passes) != 1:
        print(f"FAIL selftest: {len(passes)} passes, expected 1", flush=True)
        return False
    p = passes[0]
    if p.get("n_subs") != 2 or not p.get("direction_resolved"):
        print(f"FAIL selftest: n_subs={p.get('n_subs')} direction={p.get('direction_resolved')}",
              flush=True)
        return False
    times = [t[2] for t in p.get("track") or [] if t[2]]
    if len(times) < 2 or times != sorted(times):
        print(f"FAIL selftest: pass track times not ordered: {times}", flush=True)
        return False
    # first timed point must be on piece A's side, last on piece B's side
    A = _row_mid(rows[0])
    B = _row_mid(rows[1])
    first = _uv(p["track"][0][0], p["track"][0][1])
    last = _uv(p["track"][-1][0], p["track"][-1][1])
    if _ang_deg(first, A) > _ang_deg(first, B) or _ang_deg(last, B) > _ang_deg(last, A):
        print("FAIL selftest: pass direction is reversed", flush=True)
        return False
    print(f"PASS pass n_subs={p['n_subs']} direction={p['direction_resolved']} "
          f"pa={p['pa_deg']}", flush=True)
    return True


def selftest() -> int:
    ok = True
    # the sandbox allows writes under the workspace; a plain mkdir here also
    # avoids the restrictive ACL that tempfile.mkdtemp gives a new directory
    tmp = C.DATA / "trail_selftest"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        ok &= _test_endpoints_and_rate(tmp)
        ok &= _test_pass(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    try:
        from tools.science import sat_match
        ok &= sat_match.selftest()
    except Exception as e:  # noqa: BLE001
        print(f"FAIL sat_match selftest: {type(e).__name__}: {e}", flush=True)
        ok = False
    return 0 if ok else 1


# ── CLI ───────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description="Sky tracks, times and passes of every detected trail.")
    ap.add_argument("target", nargs="?", help="one target id")
    ap.add_argument("--all", action="store_true", help="every target with a cached trail")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--force", action="store_true", help="rewrite rows for subs already recorded")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.all:
        ev = date_obs_evidence()
        print(f"DATE-OBS: {ev['finding']}; DATE-EXP-DATE-OBS/EXPTIME median "
              f"{ev['median_dateexp_minus_dateobs_over_exptime']}, gap/EXPTIME median "
              f"{ev['median_consecutive_gap_over_exptime']} (n={ev['subs_sampled']})", flush=True)
        tids = sorted({t for t, _p, _r in trailed_subs()})
        if not tids:
            print("no cached trails", flush=True)
            return 0
        for tid in tids:
            build_target(tid, force=a.force, passes=False)
        build_passes()
        hits = credible_tag_trail_hits()
        print(f"credible tags with an extreme point under a trail: "
              f"{hits['credible_tags_under_trail']} of {hits['credible_tags_total']} "
              f"({hits['extreme_points_under_trail']} points) {hits['by_target']}", flush=True)
        return 0
    if not a.target:
        ap.print_help()
        return 2
    build_target(a.target, force=a.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
