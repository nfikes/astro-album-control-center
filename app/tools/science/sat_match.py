"""Match measured satellite trails against the on-disk CelesTrak element sets.

    python -m tools.science.sat_match m31
    python -m tools.science.sat_match --all
    python -m tools.science.sat_match --selftest

For every trail row written by tools/science/trails.py this predicts each
element set's topocentric ICRS track over the exposure window, prefilters by
field position, and accepts a candidate only when its track lies along the
measured trail (cross-track separation + position angle) and, when an end is
inside the frame, its time agrees too. Ambiguity is recorded, never forced.

The observing site is read ONLY by common.site_for_compute() and used in
memory. It is never printed, logged, written to a file or sent anywhere.

Leftovers get a kind_guess from measured features (profile periodicity, Bayer
colour spread, length, peak shape, rate) with the values that drove it.
"""
from __future__ import annotations

import argparse
import datetime as dt
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.science import common as C  # noqa: E402
from tools.science import trails as T  # noqa: E402

ORBITS = C.DATA / "orbits"
MAX_ELEMENTS_AGE_D = 3.0
FIELD_MARGIN_DEG = 3.0
TOL_SEP_DEG = 0.10
TOL_PA_DEG = 10.0
TOL_DT_S = 10.0
COARSE_N = 21


# ── snapshots and element sets ────────────────────────────────────────────

def _day(p: Path) -> dt.date | None:
    try:
        return dt.date.fromisoformat(p.name)
    except ValueError:
        return None


def snapshot_days() -> list[tuple[dt.date, Path]]:
    out = []
    if not ORBITS.exists():
        return out
    for p in ORBITS.iterdir():
        d = _day(p)
        if d is not None and p.is_dir() and any(p.glob("*.tle")):
            out.append((d, p))
    return sorted(out)


def nearest_snapshot(night: str):
    """(snapshot date, directory, age_days) nearest a trail's UTC date, or None."""
    try:
        nd = dt.date.fromisoformat(str(night)[:10])
    except ValueError:
        return None
    best = None
    for d, p in snapshot_days():
        age = abs((nd - d).days)
        if best is None or age < best[2]:
            best = (d, p, age)
    if best is None or best[2] > MAX_ELEMENTS_AGE_D:
        return None
    return best


def _ts():
    from skyfield.api import load
    return load.timescale()


def load_elements(day_dir: Path, ts=None) -> list[dict]:
    """Every unique NORAD element set in a snapshot directory."""
    from skyfield.api import EarthSatellite
    ts = ts or _ts()
    out: dict[int, dict] = {}
    for p in sorted(Path(day_dir).glob("*.tle")):
        group = p.stem
        try:
            lines = [ln.strip() for ln in p.read_text(encoding="ascii", errors="replace").splitlines()]
        except OSError:
            continue
        i = 0
        while i + 2 < len(lines):
            name, l1, l2 = lines[i], lines[i + 1], lines[i + 2]
            i += 3
            if not (l1.startswith("1 ") and l2.startswith("2 ") and len(l1) >= 69 and len(l2) >= 69):
                continue
            try:
                norad = int(l1[2:7])
            except ValueError:
                continue
            if norad in out:
                continue
            try:
                sat = EarthSatellite(l1, l2, name or str(norad), ts)
                epoch = sat.epoch.utc_datetime()
            except Exception:  # noqa: BLE001 — a malformed set is skipped, not fatal
                continue
            out[norad] = {"norad": norad, "name": name or str(norad), "group": group,
                          "sat": sat, "epoch": epoch}
    return list(out.values())


def _one_element(day_dir: Path, ts=None) -> dict:
    els = load_elements(day_dir, ts)
    if not els:
        raise RuntimeError(f"no element sets in {day_dir}")
    return els[0]


# ── geometry ──────────────────────────────────────────────────────────────

def _uv(ra_deg, dec_deg):
    ra, dec = math.radians(ra_deg), math.radians(dec_deg)
    return np.array([math.cos(dec) * math.cos(ra),
                     math.cos(dec) * math.sin(ra),
                     math.sin(dec)], float)


def _sep(a, b) -> float:
    return math.degrees(math.acos(float(np.clip(np.dot(a, b), -1.0, 1.0))))


def _pa(ra0, dec0, ra1, dec1) -> float:
    from astropy.coordinates import SkyCoord
    return float(SkyCoord(ra0, dec0, unit="deg").position_angle(
        SkyCoord(ra1, dec1, unit="deg")).deg) % 360.0


def _tangent(ra, dec, ra0, dec0):
    """Gnomonic tangent-plane coordinates (degrees) about (ra0, dec0)."""
    c0 = _uv(ra0, dec0)
    z = np.array([0.0, 0.0, 1.0])
    east = np.cross(z, c0)
    ne = float(np.linalg.norm(east))
    if ne < 1e-9:
        east = np.array([1.0, 0.0, 0.0])
    else:
        east /= ne
    north = np.cross(c0, east)
    ra = np.asarray(ra, float)
    dec = np.asarray(dec, float)
    v = np.stack([np.cos(np.radians(dec)) * np.cos(np.radians(ra)),
                  np.cos(np.radians(dec)) * np.sin(np.radians(ra)),
                  np.sin(np.radians(dec))], axis=-1)
    den = np.clip(v @ c0, 1e-9, None)
    x = np.degrees((v @ east) / den)
    y = np.degrees((v @ north) / den)
    return x, y


def _point_seg_dist(px, py, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    L2 = vx * vx + vy * vy
    if L2 <= 1e-12:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / L2))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def _polyline_seg_dist(xs, ys, ax, ay, bx, by) -> float:
    best = min(_point_seg_dist(float(xs[i]), float(ys[i]), ax, ay, bx, by) for i in range(len(xs)))
    # and the measured ends against the predicted polyline
    for px, py in ((ax, ay), (bx, by)):
        for i in range(len(xs) - 1):
            best = min(best, _point_seg_dist(px, py, float(xs[i]), float(ys[i]),
                                             float(xs[i + 1]), float(ys[i + 1])))
    return best


# ── prediction and evaluation ─────────────────────────────────────────────

def _site(site):
    from skyfield.api import wgs84
    lat, lon, elev = site
    return wgs84.latlon(float(lat), float(lon), elevation_m=float(elev))


def _observer_pos(observer, ts, t):
    return observer.at(t).position.km


def _sky_time(ts, iso):
    d = dt.datetime.fromisoformat(str(iso))
    if d.tzinfo is None:
        d = d.replace(tzinfo=dt.timezone.utc)
    return ts.from_datetime(d)


def _predict_track(sat, observer, ts, t0, t1, n=COARSE_N):
    times = ts.linspace(t0, t1, n)
    op = observer.at(times).position.km
    sp = sat.at(times).position.km
    p = sp - op
    ra = np.degrees(np.arctan2(p[1], p[0])) % 360.0
    dec = np.degrees(np.arctan2(p[2], np.hypot(p[0], p[1])))
    return times, ra, dec


def _candidate(trail: dict, sat, observer, ts, t0_t, t1_t):
    times, ra, dec = _predict_track(sat, observer, ts, t0_t, t1_t)
    ra0, dec0 = float(trail["ra0"]), float(trail["dec0"])
    ra1, dec1 = float(trail["ra1"]), float(trail["dec1"])
    cmid = _uv(ra0, dec0) + _uv(ra1, dec1)
    n = float(np.linalg.norm(cmid))
    if n < 1e-9:
        return None
    cmid /= n
    cra, cdec = math.degrees(math.atan2(cmid[1], cmid[0])) % 360.0, math.degrees(math.asin(cmid[2]))
    tx, ty = _tangent(np.array([ra0, ra1]), np.array([dec0, dec1]), cra, cdec)
    px, py = _tangent(ra, dec, cra, cdec)
    sep = _polyline_seg_dist(px, py, float(tx[0]), float(ty[0]), float(tx[1]), float(ty[1]))
    pa_pred = _pa(float(ra[0]), float(dec[0]), float(ra[-1]), float(dec[-1]))
    pa_meas = _pa(ra0, dec0, ra1, dec1)
    pa_diff = min(abs(pa_pred - pa_meas), 180.0 - abs(pa_pred - pa_meas))
    # time constraint when an end is inside the frame
    dt_s = None
    if not trail.get("edge0") and not trail.get("edge1"):
        t0 = _sky_time(ts, trail["utc_start"])
        tgt = [(cra, cdec, t0 + float(trail.get("exptime") or 0.0) / 2.0 / 86400.0)]
    elif not trail.get("edge0") or not trail.get("edge1"):
        tgt = []
        if not trail.get("edge0"):
            tgt.append((float(ra0), float(dec0), _sky_time(ts, trail["utc_start"])))
            tgt.append((float(ra0), float(dec0), _sky_time(ts, trail["utc_end"])))
        if not trail.get("edge1"):
            tgt.append((float(ra1), float(dec1), _sky_time(ts, trail["utc_start"])))
            tgt.append((float(ra1), float(dec1), _sky_time(ts, trail["utc_end"])))
    else:
        tgt = []
    for tra, tdec, tt in tgt:
        txx, tyy = _tangent(np.array([tra]), np.array([tdec]), cra, cdec)
        d2 = np.hypot(px - float(txx[0]), py - float(tyy[0]))
        k = int(np.argmin(d2))
        cand_dt = abs(float(times[k] - tt)) * 86400.0
        dt_s = cand_dt if dt_s is None else min(dt_s, cand_dt)
    return {"norad": sat.model.satnum, "name": sat.name, "group": None,
            "sep_deg": sep, "pa_diff_deg": pa_diff, "dt_s": dt_s}


def match_trail(trail: dict, elements: list[dict], site, ts, field: dict) -> dict:
    """Return {match, status, candidates} for one trail row."""
    out = {"match": None, "match_status": "none", "candidates": []}
    if trail.get("ra0") is None or not elements or site is None:
        out["match_status"] = "unmatchable" if not elements else "none"
        return out
    try:
        t0 = _sky_time(ts, trail["utc_start"])
        t1 = _sky_time(ts, trail["utc_end"])
        tmid = ts.from_datetime(t0.utc_datetime()
                                + (t1.utc_datetime() - t0.utc_datetime()) / 2.0)
    except Exception:  # noqa: BLE001
        out["match_status"] = "unmatchable"
        return out
    observer = _site(site)
    try:
        obs_mid = _observer_pos(observer, ts, tmid)
    except Exception:  # noqa: BLE001
        out["match_status"] = "unmatchable"
        return out
    # cheap prefilter: one topocentric position per set at the exposure midpoint
    radius = float(field.get("radius_deg") or 3.0)
    cra, cdec = float(field["ra_deg"]), float(field["dec_deg"])
    short = []
    for el in elements:
        try:
            p = el["sat"].at(tmid).position.km - obs_mid
            ra = math.degrees(math.atan2(float(p[1]), float(p[0]))) % 360.0
            dec = math.degrees(math.atan2(float(p[2]), math.hypot(float(p[0]), float(p[1]))))
        except Exception:  # noqa: BLE001
            continue
        if _sep(_uv(ra, dec), _uv(cra, cdec)) <= radius:
            short.append(el)
    cands = []
    for el in short:
        try:
            c = _candidate(trail, el["sat"], observer, ts, t0, t1)
        except Exception:  # noqa: BLE001
            continue
        if c is None:
            continue
        c["group"] = el.get("group")
        try:
            c["elements_age_d"] = round(abs((tmid.utc_datetime() - el["epoch"]).total_seconds()) / 86400.0, 3)
        except Exception:  # noqa: BLE001
            c["elements_age_d"] = None
        if c["sep_deg"] > TOL_SEP_DEG or c["pa_diff_deg"] > TOL_PA_DEG:
            continue
        if c["dt_s"] is not None and c["dt_s"] > TOL_DT_S:
            continue
        cands.append(c)
    cands.sort(key=lambda c: (c["sep_deg"], c["pa_diff_deg"], c["dt_s"] or 0.0))
    out["candidates"] = cands[:4]
    if not cands:
        return out
    distinct = {c["norad"] for c in cands}
    if len(distinct) >= 2:
        out["match_status"] = "ambiguous"
        return out
    c = cands[0]
    out["match"] = {k: (round(c[k], 6) if isinstance(c[k], float) else c[k])
                    for k in ("norad", "name", "group", "sep_deg", "pa_diff_deg",
                              "dt_s", "elements_age_d")}
    out["match_status"] = "matched"
    return out


# ── kind_guess for leftovers ──────────────────────────────────────────────

def kind_guess(row: dict) -> dict:
    f = dict(row.get("features") or {})
    prof = [float(v) for v in (row.get("profile") or []) if v is not None]
    feats = {
        "length_deg": f.get("length_deg"),
        "rate_deg_s": f.get("rate_deg_s"),
        "peak_sigma": f.get("peak_sigma"),
        "profile_ptp": f.get("profile_ptp"),
        "profile_mean": f.get("profile_mean"),
        "bayer_colour_spread": f.get("bayer_colour_spread"),
        "flashing": bool(row.get("flashing")),
        "edge0": row.get("edge0"),
        "edge1": row.get("edge1"),
    }
    if row.get("flashing") and (f.get("profile_ptp") or 0) > 0.5:
        return {"kind": "aircraft", "features": feats,
                "reason": "periodic/dashed profile (strobe-like)"}
    if (f.get("bayer_colour_spread") or 0.0) >= 0.35:
        return {"kind": "aircraft", "features": feats,
                "reason": "strong per-Bayer-channel colour spread"}
    length = f.get("length_deg")
    peak = f.get("peak_sigma") or 0.0
    if prof and length is not None and length < 0.25:
        mean = float(np.mean(prof)) if prof else 0.0
        imax = int(np.argmax(prof))
        near_ends = imax <= 1 or imax >= len(prof) - 2
        lit = sum(1 for v in prof if v > 0.3 * peak) / max(len(prof), 1)
        if lit <= 0.30 and peak > max(4.0, 2.0 * abs(mean)):
            return {"kind": "glint", "features": feats,
                    "reason": "short, one bright segment, rest near the sky level"}
        if not near_ends and peak > max(3.0, 1.5 * abs(mean)):
            return {"kind": "meteor", "features": feats,
                    "reason": "short with a single rise-then-fade profile"}
    rate = f.get("rate_deg_s")
    if rate is not None and rate < 0.02:
        return {"kind": "slow_mover", "features": feats,
                "reason": "rate is in the GEO/high-orbit range"}
    return {"kind": "unknown", "features": feats,
            "reason": "no feature supports a type"}


# ── target / all ──────────────────────────────────────────────────────────

def _field(tid: str, fallback_ra=None, fallback_dec=None) -> dict:
    try:
        fi = C.field_info(tid)
        ra, dec = fi.get("ra_deg"), fi.get("dec_deg")
        w, h = fi.get("width_deg") or 2.0, fi.get("height_deg") or 3.0
        if ra is not None and dec is not None:
            return {"ra_deg": float(ra), "dec_deg": float(dec),
                    "radius_deg": 0.5 * math.hypot(float(w), float(h)) + FIELD_MARGIN_DEG}
    except Exception:  # noqa: BLE001
        pass
    if fallback_ra is not None:
        return {"ra_deg": float(fallback_ra), "dec_deg": float(fallback_dec),
                "radius_deg": 2.0 + FIELD_MARGIN_DEG}
    return {"ra_deg": 0.0, "dec_deg": 0.0, "radius_deg": FIELD_MARGIN_DEG}


def match_target(tid: str, force: bool = False, ts=None, site_override=None,
                 elements_override=None) -> dict:
    path = T.TRAILS_DIR / f"{tid}.json"
    doc = C.read_json(path)
    if not doc:
        return {"target": tid, "error": "no trail rows"}
    ts = ts or _ts()
    counts = {"matched": 0, "ambiguous": 0, "unmatchable": 0, "none": 0}
    for row in doc.get("trails", []):
        if row.get("error") or row.get("ra0") is None:
            row["match_status"] = "unmatchable"
            row["match"] = None
            counts["unmatchable"] += 1
            continue
        if row.get("match_status") and not force:
            # still allow a new kind_guess for a row already processed
            if row.get("kind_guess") is None and row.get("match") is None \
                    and row.get("match_status") != "ambiguous":
                row["kind_guess"] = kind_guess(row)
            counts[row.get("match_status") or "none"] = counts.get(
                row.get("match_status") or "none", 0) + 1
            continue
        snap = nearest_snapshot(row.get("night"))
        if elements_override is not None:
            elements, snap_age = elements_override, 0.0
        elif snap is None:
            elements, snap_age = [], None
        else:
            elements = load_elements(snap[1], ts)
            snap_age = float(snap[2])
        site = site_override
        if site is None:
            sub = T.find_sub(row.get("sub") or "", tid)
            site = C.site_for_compute(sub) if sub is not None else None
        field = _field(tid)
        if not elements:
            res = {"match": None, "match_status": "unmatchable", "candidates": []}
            res["note"] = "no orbit snapshot within 3 days"
        elif site is None:
            res = {"match": None, "match_status": "unmatchable", "candidates": []}
            res["note"] = "no site for prediction"
        else:
            res = match_trail(row, elements, site, ts, field)
        row["match"] = res.get("match")
        row["match_status"] = res.get("match_status")
        row["match_candidates"] = res.get("candidates") or []
        row["elements_snapshot_age_d"] = snap_age
        if row["match"] is None and row.get("match_status") != "ambiguous":
            row["kind_guess"] = kind_guess(row)
        else:
            row["kind_guess"] = None
        counts[row["match_status"] or "none"] = counts.get(row["match_status"] or "none", 0) + 1
    doc["n_trails"] = len(doc.get("trails", []))
    doc["match_counts"] = counts
    C.write_json(path, doc)
    T.build_passes()
    print(f"{tid}: matched={counts.get('matched', 0)} ambiguous={counts.get('ambiguous', 0)} "
          f"unmatchable={counts.get('unmatchable', 0)} leftover={counts.get('none', 0)}", flush=True)
    return counts


def match_all(force: bool = False) -> dict:
    ts = _ts()
    total = {"matched": 0, "ambiguous": 0, "unmatchable": 0, "none": 0}
    for tid in sorted({t for t, _p, _r in T.trailed_subs()}):
        c = match_target(tid, force=force, ts=ts)
        for k in total:
            total[k] += int(c.get(k, 0))
    print(f"ALL matched={total['matched']} ambiguous={total['ambiguous']} "
          f"unmatchable={total['unmatchable']} leftover={total['none']}", flush=True)
    return total


# ── selftest ──────────────────────────────────────────────────────────────

def selftest() -> bool:
    days = snapshot_days()
    if not days:
        print("FAIL sat_match selftest: no orbit snapshot", flush=True)
        return False
    day, day_dir = days[-1]
    ts = _ts()
    els = load_elements(day_dir, ts)
    if not els:
        print("FAIL sat_match selftest: snapshot has no element sets", flush=True)
        return False
    # a real element set, a FAKE site (0, 0, 0), and a time inside the snapshot
    el = next((e for e in els if e["sat"].model.satnum), els[0])
    site = (0.0, 0.0, 0.0)
    observer = _site(site)
    try:
        epoch = el["epoch"]
        t0 = ts.from_datetime(epoch)
        t1 = ts.from_datetime(epoch + dt.timedelta(seconds=20))
        times, ra, dec = _predict_track(el["sat"], observer, ts, t0, t1)
    except Exception as e:  # noqa: BLE001
        print(f"FAIL sat_match selftest: prediction {type(e).__name__}: {e}", flush=True)
        return False
    # use a 12 s piece in the middle of the window
    i0, i1 = 4, 16
    ra0, dec0, ra1, dec1 = float(ra[i0]), float(dec[i0]), float(ra[i1]), float(dec[i1])
    utc0 = times[i0].utc_datetime().isoformat()
    utc1 = times[i1].utc_datetime().isoformat()
    sep_track = T._sep_deg(ra0, dec0, ra1, dec1)
    expt = float(times[i1] - times[i0]) * 86400.0
    u = T._uv(float(ra[i0]), float(dec[i0])) + T._uv(float(ra[i1]), float(dec[i1]))
    u = u / float(np.linalg.norm(u))
    cra = math.degrees(math.atan2(u[1], u[0])) % 360.0
    cdec = math.degrees(math.asin(u[2]))
    row = {
        "target": "selftest", "night": day.isoformat(), "sub": "synthetic.fit",
        "utc_start": utc0, "utc_end": utc1, "exptime": expt,
        "ra0": round(ra0, 7), "dec0": round(dec0, 7),
        "ra1": round(ra1, 7), "dec1": round(dec1, 7),
        "edge0": False, "edge1": False,
        "rate_deg_s": sep_track / expt if expt else None,
        "features": {"length_deg": sep_track, "rate_deg_s": sep_track / expt if expt else None,
                     "profile_ptp": 0.1, "profile_mean": 1.0, "bayer_colour_spread": 0.0,
                     "peak_sigma": 5.0, "edge0": False, "edge1": False},
        "flashing": False, "profile": [1.0] * 16,
    }
    field = {"ra_deg": cra, "dec_deg": cdec, "radius_deg": 3.0}
    res = match_trail(row, els, site, ts, field)
    if not res["match"] or int(res["match"]["norad"]) != int(el["norad"]):
        print(f"FAIL sat_match selftest: matched {res.get('match')} not NORAD {el['norad']}",
              flush=True)
        return False
    # a synthetic track with no orbit behind it: offset the field, one set only
    miss = dict(row)
    miss["ra0"] = round((ra0 + 20.0) % 360.0, 7)
    miss["ra1"] = round((ra1 + 20.0) % 360.0, 7)
    field2 = {"ra_deg": (cra + 20.0) % 360.0, "dec_deg": cdec, "radius_deg": 3.0}
    res2 = match_trail(miss, [el], site, ts, field2)
    if res2["match"] is not None:
        print("FAIL sat_match selftest: an unmatched synthetic track found a satellite", flush=True)
        return False
    dtxt = ("None" if res["match"]["dt_s"] is None
            else f"{res['match']['dt_s']:.2f} s")
    print(f"PASS sat_match: NORAD {el['norad']} sep={res['match']['sep_deg']:.4f} deg "
          f"pa_diff={res['match']['pa_diff_deg']:.3f} deg dt={dtxt}; "
          f"no-orbit trail -> no match (tolerances {TOL_SEP_DEG} deg, {TOL_PA_DEG} deg, {TOL_DT_S} s)",
          flush=True)
    return True


# ── CLI ───────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("target", nargs="?")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return 0 if selftest() else 1
    if a.all:
        match_all(force=a.force)
        return 0
    if not a.target:
        ap.print_help()
        return 2
    match_target(a.target, force=a.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
