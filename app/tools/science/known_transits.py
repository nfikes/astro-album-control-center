"""Known transiting exoplanets a Seestar can measure, and the transit predictor.

Fetches the NASA Exoplanet Archive `pscomppars` table over TAP, keeps the
confirmed transiting planets whose host is bright enough for the Seestar but
not so bright that a 10-20 s sub saturates (V or Gaia G 9.5-13.5) and whose
transit is deep enough to see (>= 0.8 %), and writes
`data/science/known_transits.json`.  That directory is per-user Science data
and is git-ignored; the browser only ever reads the JSON file.

The module is also the Python twin of the browser predictor used by
`web/transit_planner.js`:

    predict(planet, start_utc, end_utc)
        -> [{n, ingress_jd, mid_jd, egress_jd, ...}]

Each mid is T0 + n*P.  Its ephemeris uncertainty is

    sqrt(sigma_T0**2 + (n * sigma_P)**2)   minutes

where both sigmas are in days in the archive.

    python tools/science/known_transits.py --refresh
    python tools/science/known_transits.py --selftest
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import html
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "science" / "known_transits.json"

# This network inspects TLS; the repo's serve.py and fetch tools delegate
# verification to the OS store for exactly this reason.  Optional, and the
# fetch below retries through truststore if the first attempt fails.
try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
COLUMNS = (
    "pl_name,hostname,ra,dec,sy_vmag,sy_gaiamag,pl_orbper,pl_orbpererr1,"
    "pl_tranmid,pl_tranmiderr1,pl_trandur,pl_trandep,pl_ratror"
)
QUERY = f"select {COLUMNS} from pscomppars where tran_flag=1"
# Every published solution's ephemeris (owner 2026-12-17, WASP-93 b): the composite table's mid-time and period come from
# one default paper, often the discovery one. Hay et al. 2016 put WASP-93 b's 2026-12-17 transit at 02:33 +- 5.6 min;
# ExoClock (Kokori 2023) and Yalcinkaya 2024 agree on 02:50 +- 0.7 min -- the old period had run 17 min off in 1,944
# orbits. So the ephemeris kept is the published one with the smallest mid-time uncertainty carried to the coming year.
EPH_QUERY = ("select pl_name,pl_orbper,pl_orbpererr1,pl_tranmid,pl_tranmiderr1,pl_refname from ps "
             "where tran_flag=1 and pl_tranmid is not null and pl_orbper is not null")

MAG_MIN, MAG_MAX = 9.5, 13.5
DEPTH_MIN_PCT = 0.8

JD_UNIX_EPOCH = 2440587.5
DEG = math.pi / 180.0


# ---------------------------------------------------------------------------
# archive fetch / filter
# ---------------------------------------------------------------------------

def _request_json(url: str, params: dict) -> object:
    """GET a TAP query, with a truststore retry for TLS-inspecting networks."""
    import requests

    try:
        r = requests.get(url, params=params, timeout=180, headers={"User-Agent": "generic-client"})
    except requests.exceptions.SSLError:
        # The repo's serve.py does the same: this machine's network replaces
        # the certificate chain, so delegate verification to the OS store.
        try:
            import truststore
            truststore.inject_into_ssl()
        except ImportError:
            raise
        r = requests.get(url, params=params, timeout=180, headers={"User-Agent": "generic-client"})
    r.raise_for_status()
    return r.json()


def fetch_rows() -> list[dict]:
    data = _request_json(TAP_URL, {"query": QUERY, "format": "json"})
    if not isinstance(data, list):
        raise RuntimeError(f"unexpected TAP response: {str(data)[:200]}")
    return data


def adopted_mag(row: dict) -> tuple[float | None, str]:
    """The magnitude the Seestar cares about: V when published, else Gaia G."""
    v = row.get("sy_vmag")
    g = row.get("sy_gaiamag")
    if v is not None:
        return float(v), "V"
    if g is not None:
        return float(g), "Gaia G"
    return None, ""


def transit_depth_pct(row: dict) -> float | None:
    """pl_trandep is already a depth in percent; fall back to pl_ratror**2."""
    dep = row.get("pl_trandep")
    if dep is not None:
        try:
            dep = float(dep)
        except (TypeError, ValueError):
            dep = None
        if dep is not None and dep > 0:
            return dep
    ratio = row.get("pl_ratror")
    if ratio is not None:
        try:
            ratio = float(ratio)
        except (TypeError, ValueError):
            return None
        if ratio > 0:
            return 100.0 * ratio * ratio
    return None


def _num(v) -> float | None:
    if v is None:
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def clean_planet(row: dict) -> dict | None:
    """One archive row -> one compact planet record, or None if filtered out."""
    mag, band = adopted_mag(row)
    if mag is None or not (MAG_MIN <= mag <= MAG_MAX):
        return None
    depth = transit_depth_pct(row)
    if depth is None or depth < DEPTH_MIN_PCT:
        return None
    period = _num(row.get("pl_orbper"))
    tranmid = _num(row.get("pl_tranmid"))
    duration_h = _num(row.get("pl_trandur"))
    if not period or period <= 0 or tranmid is None or not duration_h or duration_h <= 0:
        return None
    ra = _num(row.get("ra"))
    dec = _num(row.get("dec"))
    if ra is None or dec is None:
        return None
    name = str(row.get("pl_name") or "").strip()
    host = str(row.get("hostname") or "").strip()
    if not name or not host:
        return None
    return {
        "pl_name": name,
        "hostname": host,
        "ra": ra,
        "dec": dec,
        # the two archive magnitudes are kept as published
        "sy_vmag": _num(row.get("sy_vmag")),
        "sy_gaiamag": _num(row.get("sy_gaiamag")),
        # the magnitude the filters actually used
        "mag": round(mag, 3),
        "mag_band": band,
        "pl_orbper": period,
        "pl_orbpererr1": _num(row.get("pl_orbpererr1")) or 0.0,
        "pl_tranmid": tranmid,
        "pl_tranmiderr1": _num(row.get("pl_tranmiderr1")) or 0.0,
        "pl_trandur": duration_h,
        "pl_trandep": _num(row.get("pl_trandep")),
        "pl_ratror": _num(row.get("pl_ratror")),
        "depth_pct": round(depth, 3),
    }


def keep_planets(rows: list[dict]) -> list[dict]:
    by_name: dict[str, dict] = {}
    for row in rows:
        p = clean_planet(row)
        if p is not None:
            by_name.setdefault(p["pl_name"], p)
    return sorted(by_name.values(), key=lambda p: (p["hostname"].lower(), p["pl_name"].lower()))


def fetch_ephemerides() -> dict[str, list[dict]]:
    data = _request_json(TAP_URL, {"query": EPH_QUERY, "format": "json"})
    if not isinstance(data, list):
        raise RuntimeError(f"unexpected TAP response: {str(data)[:200]}")
    out: dict[str, list[dict]] = {}
    for row in data:
        out.setdefault(str(row.get("pl_name")), []).append(row)
    return out


def best_ephemeris(planet: dict, solutions: list[dict], when_jd: float) -> dict | None:
    """The published solution whose mid-time is known best at `when_jd` (sigma(n) = hypot(s_T0, n s_P)). Solutions
    without both uncertainties, or whose period or predicted mid-time disagree grossly with the composite (a typo, a
    different planet), are passed over."""
    p0, t00 = float(planet["pl_orbper"]), float(planet["pl_tranmid"])
    best = None
    try:                                                         # the composite stands unless a solution beats it
        s00, sp0 = abs(float(planet["pl_tranmiderr1"])), abs(float(planet["pl_orbpererr1"]))
        if s00 > 0 and sp0 > 0:
            best = (math.hypot(s00, round((when_jd - t00) / p0) * sp0), None)
    except (KeyError, TypeError, ValueError):
        pass
    for s in solutions:
        try:
            t0, p = float(s["pl_tranmid"]), float(s["pl_orbper"])
            s0, sp = abs(float(s["pl_tranmiderr1"])), abs(float(s["pl_orbpererr1"]))
        except (KeyError, TypeError, ValueError):
            continue
        if not (s0 > 0 and sp > 0 and p > 0) or abs(p - p0) > 1e-3 * p0:
            continue
        n = round((when_jd - t0) / p)
        n0 = round((when_jd - t00) / p0)
        if abs((t0 + n * p) - (t00 + n0 * p0)) > 0.25:              # a typo or another planet; a stale composite is not
            continue
        sig = math.hypot(s0, n * sp)
        if best is None or sig < best[0]:
            best = (sig, {"pl_tranmid": t0, "pl_tranmiderr1": s0, "pl_orbper": p, "pl_orbpererr1": sp,
                          "ephemeris_ref": html.unescape(re.sub(r"<[^>]+>", "", str(s.get("pl_refname") or ""))).strip(),
                          "ephemeris_sigma_min": round(sig * 1440, 2)})
    return best[1] if best and best[1] else None


def build_document(rows: list[dict], ephemerides: dict[str, list[dict]] | None = None) -> dict:
    planets = keep_planets(rows)
    if ephemerides:
        when = jd_from_datetime(dt.datetime.now(dt.timezone.utc)) + 182.0
        for p in planets:
            b = best_ephemeris(p, ephemerides.get(p["pl_name"], []), when)
            if b:
                p.update(b)
    return {
        "fetched_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "NASA Exoplanet Archive TAP, pscomppars, tran_flag=1; ephemeris: the ps solution known best half a year on",
        "filters": {
            "mag_band": "V, else Gaia G",
            "mag_min": MAG_MIN,
            "mag_max": MAG_MAX,
            "depth_min_pct": DEPTH_MIN_PCT,
            "depth_missing_from": "pl_ratror**2",
        },
        "count": len(planets),
        "planets": planets,
    }


def refresh() -> dict:
    doc = build_document(fetch_rows(), fetch_ephemerides())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, indent=1, ensure_ascii=False, allow_nan=False)
        fh.write("\n")
    return doc


# ---------------------------------------------------------------------------
# time and transit prediction
# ---------------------------------------------------------------------------

def jd_from_datetime(value: dt.datetime) -> float:
    if value.tzinfo is None:
        value = value.replace(tzinfo=dt.timezone.utc)
    return value.timestamp() / 86400.0 + JD_UNIX_EPOCH


def datetime_from_jd(jd: float) -> dt.datetime:
    return dt.datetime.fromtimestamp((float(jd) - JD_UNIX_EPOCH) * 86400.0, tz=dt.timezone.utc)


def to_jd(value) -> float:
    """Accept a JD float, a datetime, or an ISO-8601 string."""
    if isinstance(value, dt.datetime):
        return jd_from_datetime(value)
    if isinstance(value, dt.date) and not isinstance(value, dt.datetime):
        return jd_from_datetime(dt.datetime(value.year, value.month, value.day))
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    return jd_from_datetime(dt.datetime.fromisoformat(text))


def _iso(jd: float) -> str:
    return datetime_from_jd(jd).strftime("%Y-%m-%dT%H:%M:%SZ")


def bjd_minus_utc_days(jd: float, ra_deg: float, dec_deg: float) -> float:
    """BJD_TDB - UTC in days for a star at (ra, dec) -- owner 2026-12-17: "make sure that we are looking at the transit
    frames correctly". Published mid-times are barycentric (BJD_TDB); clocks and FITS headers read UTC. The light reaches
    the Earth up to 8.3 min before or after it reaches the Sun's side of the orbit, plus TDB - UTC = 69.184 s (37 leap
    seconds). WASP-93 on 2026-12-17: +4.9 min. Low-precision Sun (Astronomical Almanac), within ~5 s of astropy; the
    same formula as web/transit_planner.js bjdMinusUtcDays."""
    n = float(jd) - 2451545.0
    g = math.radians(357.528 + 0.9856003 * n)
    lam = math.radians(280.460 + 0.9856474 * n + 1.915 * math.sin(g) + 0.020 * math.sin(2 * g))
    r = 1.00014 - 0.01671 * math.cos(g) - 0.00014 * math.cos(2 * g)
    eps = math.radians(23.439 - 0.0000004 * n)
    try:
        ra, dec = math.radians(float(ra_deg)), math.radians(float(dec_deg))
    except (TypeError, ValueError):
        return 69.184 / 86400
    if not (math.isfinite(ra) and math.isfinite(dec)):
        return 69.184 / 86400
    ex, ey, ez = -r * math.cos(lam), -r * math.cos(eps) * math.sin(lam), -r * math.sin(eps) * math.sin(lam)
    dot = ex * math.cos(dec) * math.cos(ra) + ey * math.cos(dec) * math.sin(ra) + ez * math.sin(dec)
    return (dot * 499.004784 + 69.184) / 86400


def bjd_to_utc_jd(bjd: float, ra_deg: float, dec_deg: float) -> float:
    jd = bjd - bjd_minus_utc_days(bjd, ra_deg, dec_deg)
    return bjd - bjd_minus_utc_days(jd, ra_deg, dec_deg)


def predict(planet: dict, start_utc, end_utc) -> list[dict]:
    """Every transit that overlaps [start_utc, end_utc].

    `planet` is a record from known_transits.json (or the same fields).
    Times are Julian dates on the UTC scale.  Mid = T0 + n*P in BJD_TDB, turned
    into UTC for the host's position (bjd_to_utc_jd); the ingress and
    egress are half a published duration either side.  The ephemeris
    uncertainty follows the quadratic n*sigma_P growth.
    """
    t0 = float(planet["pl_tranmid"])
    period = float(planet["pl_orbper"])
    duration_days = float(planet["pl_trandur"]) / 24.0
    if period <= 0 or duration_days <= 0:
        return []
    start_jd, end_jd = to_jd(start_utc), to_jd(end_utc)
    if end_jd < start_jd:
        start_jd, end_jd = end_jd, start_jd
    s0 = float(planet.get("pl_tranmiderr1") or 0.0)
    sp = float(planet.get("pl_orbpererr1") or 0.0)
    half = duration_days / 2.0
    n_first = math.floor((start_jd - half - t0) / period) - 1
    n_last = math.ceil((end_jd + half - t0) / period) + 1
    out = []
    for n in range(n_first, n_last + 1):
        mid = bjd_to_utc_jd(t0 + n * period, planet.get("ra"), planet.get("dec"))
        ingress = mid - half
        egress = mid + half
        if egress < start_jd or ingress > end_jd:
            continue
        unc_min = math.sqrt(s0 * s0 + (n * sp) ** 2) * 1440.0
        out.append({
            "n": n,
            "ingress_jd": ingress,
            "mid_jd": mid,
            "egress_jd": egress,
            "ingress_utc": _iso(ingress),
            "mid_utc": _iso(mid),
            "egress_utc": _iso(egress),
            "duration_h": duration_days * 24.0,
            "uncertainty_min": unc_min,
        })
    out.sort(key=lambda t: t["mid_jd"])
    return out


# ---------------------------------------------------------------------------
# small astronomy helpers (light curve windows and the report example)
# ---------------------------------------------------------------------------

def gmst_hours(jd: float) -> float:
    t = (jd - 2451545.0) / 36525.0
    gmst = (280.46061837 + 360.98564736629 * (jd - 2451545.0)
            + 0.000387933 * t * t - t * t * t / 38710000.0)
    return (gmst % 360.0) / 15.0


def alt_az_deg(ra_deg: float, dec_deg: float, jd: float, lat: float, lon: float) -> tuple[float, float]:
    lst = (gmst_hours(jd) + lon / 15.0) % 24.0
    ha = ((lst - ra_deg / 15.0) % 24.0) * 15.0 * DEG
    dec = dec_deg * DEG
    latr = lat * DEG
    sin_alt = math.sin(dec) * math.sin(latr) + math.cos(dec) * math.cos(latr) * math.cos(ha)
    alt = math.asin(max(-1.0, min(1.0, sin_alt)))
    cos_az = (math.sin(dec) - math.sin(alt) * math.sin(latr)) / (
        math.cos(alt) * math.cos(latr) or 1e-12)
    az = math.acos(max(-1.0, min(1.0, cos_az)))
    if math.sin(ha) > 0:
        az = 2.0 * math.pi - az
    return alt / DEG, az / DEG


def sun_geocentric_deg(jd: float) -> tuple[float, float]:
    t = (jd - 2451545.0) / 36525.0
    l0 = (280.46646 + 36000.76983 * t + 0.0003032 * t * t) % 360.0
    m = (357.52911 + 35999.05029 * t - 0.0001537 * t * t) % 360.0
    mr = m * DEG
    c = ((1.914602 - 0.004817 * t - 0.000014 * t * t) * math.sin(mr)
         + (0.019993 - 0.000101 * t) * math.sin(2 * mr)
         + 0.000289 * math.sin(3 * mr))
    true_lon = l0 + c
    omega = 125.04 - 1934.136 * t
    app_lon = true_lon - 0.00569 - 0.00478 * math.sin(omega * DEG)
    eps = 23.439291 - 0.0130042 * t + 0.00256 * math.cos(omega * DEG)
    lonr, epsr = app_lon * DEG, eps * DEG
    ra = math.atan2(math.cos(epsr) * math.sin(lonr), math.cos(lonr)) / DEG % 360.0
    dec = math.asin(math.sin(epsr) * math.sin(lonr)) / DEG
    return ra, dec


def sun_alt_deg(jd: float, lat: float, lon: float) -> float:
    ra, dec = sun_geocentric_deg(jd)
    return alt_az_deg(ra, dec, jd, lat, lon)[0]


def moon_ra_dec_deg(jd: float) -> tuple[float, float]:
    t = (jd - 2451545.0) / 36525.0
    L = (218.3164477 + 481267.88123421 * t) % 360.0
    D = (297.8501921 + 445267.1114034 * t) % 360.0
    M = (357.5291092 + 35999.0502909 * t) % 360.0
    Mp = (134.9633964 + 477198.8675055 * t) % 360.0
    F = (93.2720950 + 483202.0175233 * t) % 360.0
    lon = (L + 6.289 * math.sin(Mp * DEG) - 1.274 * math.sin((2 * D - Mp) * DEG)
           + 0.658 * math.sin(2 * D * DEG) - 0.186 * math.sin(M * DEG)
           - 0.059 * math.sin((2 * Mp - 2 * D) * DEG)
           - 0.057 * math.sin((Mp + 2 * D - M * Mp / 1e6) * DEG)
           + 0.053 * math.sin((Mp + 2 * D) * DEG)
           + 0.046 * math.sin((2 * D - M) * DEG)
           + 0.041 * math.sin((Mp - M) * DEG)
           - 0.035 * math.sin(D * DEG)
           - 0.031 * math.sin((Mp + M) * DEG))
    lat = (5.128 * math.sin(F * DEG) + 0.281 * math.sin((Mp + F) * DEG)
           + 0.278 * math.sin((Mp - F) * DEG) + 0.173 * math.sin((2 * D - F) * DEG))
    eps = (23.439291 - 0.0130042 * t) * DEG
    lonr, latr = lon * DEG, lat * DEG
    ra = math.atan2(math.sin(lonr) * math.cos(eps) - math.tan(latr) * math.sin(eps),
                    math.cos(lonr)) / DEG % 360.0
    dec = math.asin(math.sin(latr) * math.cos(eps)
                    + math.cos(latr) * math.sin(eps) * math.sin(lonr)) / DEG
    return ra, dec


def angular_sep_deg(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    r1, r2 = ra1 * DEG, ra2 * DEG
    d1, d2 = dec1 * DEG, dec2 * DEG
    c = math.sin(d1) * math.sin(d2) + math.cos(d1) * math.cos(d2) * math.cos(r1 - r2)
    return math.acos(max(-1.0, min(1.0, c))) / DEG


def moon_sep_deg(ra_deg: float, dec_deg: float, jd: float) -> float:
    mra, mdec = moon_ra_dec_deg(jd)
    return angular_sep_deg(ra_deg, dec_deg, mra, mdec)


def dark_window_jd(start_jd: float, lat: float, lon: float, sun_max: float = -6.0,
                   step_min: float = 5.0) -> tuple[float, float] | None:
    """The first unbroken run with the Sun below `sun_max`, scanning 24 h."""
    step = step_min / 1440.0
    inside = []
    jd = float(start_jd)
    end = jd + 1.0
    while jd <= end:
        if sun_alt_deg(jd, lat, lon) < sun_max:
            inside.append(jd)
        jd += step
    if not inside:
        return None
    runs = []
    run = [inside[0]]
    for x in inside[1:]:
        if x - run[-1] > step * 1.5:
            runs.append(run)
            run = [x]
        else:
            run.append(x)
    runs.append(run)
    run = max(runs, key=len)
    return run[0], run[-1]


# ---------------------------------------------------------------------------
# selftest
# ---------------------------------------------------------------------------

def selftest() -> int:
    fails = []
    def check(name, ok, detail=""):
        print(f"{'PASS' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}", flush=True)
        if not ok:
            fails.append(name)

    # filters: bright host kept, too bright dropped, shallow dropped, missing
    # depth recovered from pl_ratror**2.
    base = {
        "pl_name": "Test b", "hostname": "Test", "ra": 10.0, "dec": 20.0,
        "sy_vmag": 11.0, "sy_gaiamag": 10.8, "pl_orbper": 3.0,
        "pl_orbpererr1": 1e-6, "pl_tranmid": 2460000.0,
        "pl_tranmiderr1": 1e-4, "pl_trandur": 2.5, "pl_trandep": 1.2,
        "pl_ratror": 0.1,
    }
    p = clean_planet(base)
    check("filter keeps a V 11, 1.2 % transit", p is not None and p["mag_band"] == "V")
    check("filter drops a V 8 host", clean_planet({**base, "sy_vmag": 8.0}) is None)
    check("filter drops a 0.5 % transit",
          clean_planet({**base, "pl_trandep": 0.5, "pl_ratror": 0.05}) is None)
    q = clean_planet({**base, "pl_trandep": None, "pl_ratror": 0.1})
    check("missing pl_trandep uses pl_ratror**2", q is not None and abs(q["depth_pct"] - 1.0) < 1e-9)

    # predictor: every mid is exactly T0 + n*P, and the n uncertainty grows
    t0, per, dur = 2460000.0, 2.15, 3.0
    planet = {**base, "pl_tranmid": t0, "pl_orbper": per, "pl_trandur": dur,
              "pl_tranmiderr1": 1e-4, "pl_orbpererr1": 1e-6}
    out = predict(planet, t0 + 1000 * per + 0.3, t0 + 1000 * per + 10.3)
    check("predict returns 4 or 5 transits in a 10-day window", len(out) in (4, 5), str(len(out)))
    check("predict mids sit on T0 + n*P",
          all(abs(((t["mid_jd"] - t0) / per) - round((t["mid_jd"] - t0) / per)) < 1e-6 for t in out))
    if out:
        n = out[0]["n"]
        want = math.sqrt((1e-4) ** 2 + (n * 1e-6) ** 2) * 1440.0
        check("predict uncertainty is sqrt(sT0^2 + (n*sP)^2)",
              abs(out[0]["uncertainty_min"] - want) < 1e-7)
        check("predict sets ingress before mid before egress",
              out[0]["ingress_jd"] < out[0]["mid_jd"] < out[0]["egress_jd"])

    if OUT.exists():
        doc = json.loads(OUT.read_text(encoding="utf-8"))
        rows = doc.get("planets", [])
        check("known_transits.json has at least 50 planets", len(rows) >= 50, str(len(rows)))
        by = {r["pl_name"].replace(" ", "").lower(): r for r in rows}
        check("HAT-P-32 b is present", "hat-p-32b" in by)
        check("every planet has a positive depth and duration",
              all(r.get("depth_pct", 0) >= DEPTH_MIN_PCT and r.get("pl_trandur", 0) > 0 for r in rows))
    else:
        print("SKIP known_transits.json checks (run --refresh first)")

    print("SELFTEST PASSED" if not fails else f"SELFTEST FAILED: {len(fails)}")
    return 0 if not fails else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--refresh", action="store_true",
                    help="fetch the archive again and rewrite data/science/known_transits.json")
    ap.add_argument("--selftest", action="store_true", help="run the offline checks")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest()

    if args.refresh or not OUT.exists():
        try:
            doc = refresh()
        except Exception as e:                       # noqa: BLE001
            print(f"fetch failed: {type(e).__name__}: {e}", file=sys.stderr)
            return 1
        print(f"wrote {OUT.relative_to(ROOT)}: {doc['count']} planets")
        return 0

    doc = json.loads(OUT.read_text(encoding="utf-8"))
    print(f"{OUT.relative_to(ROOT)}: {len(doc.get('planets', []))} planets "
          f"(fetched {doc.get('fetched_utc', '?')}); use --refresh to update")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
