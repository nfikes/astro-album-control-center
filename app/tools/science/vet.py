"""Candidate vetting: the flags that separate a measurement from an artefact.

    python tools/science/vet.py m31

Phase 1's two M 31 candidates were a variable sitting in M 32's glow and a
one-night transit on a G 9.9 star. Both are measurements; neither is credible
without saying so. Every tag therefore carries:

  near_extended  within the halo of a catalogued galaxy/nebula or a bright star
  saturated      the star's peak is near full scale in a sub it uses
  edge           within 60 px of the frame edge in >= 30% of its points
  one_night      every dip/outlier point comes from one night
  cloudy         those subs' zero point is > 0.3 mag below the night median
  known_variable Gaia DR3 phot_variable_flag = VARIABLE

A tag is credible only with no flags. The flags are evidence, not a verdict:
the UI shows them in words and lists credible tags first.
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.science import common as C  # noqa: E402

FLAG_ORDER = ("near_extended", "saturated", "edge", "one_night", "cloudy",
              "field_dimmed", "known_variable", "not_sustained")

# Field-dimming sensor (owner 2026-12-09: "not sure how it picked that one when
# all the other stars did it").  A transit dims ONE star; cloud dims the field.
FIELD_RADIUS_DEG = 0.5      # neighbours within this distance of the candidate
FIELD_MAX_STARS = 40        # nearest usable neighbours
FIELD_MIN_DIM = 0.02        # the field itself must fall at least 2 % ...
FIELD_SHARE = 0.5           # ... and by at least half of the candidate's own fall


def _neighbours(tag: dict, cat: dict, tagged: set[str]) -> list[int]:
    stars = cat.get("stars", {})
    try:
        ra0, dec0 = float(tag["ra"]), float(tag["dec"])
    except (KeyError, TypeError, ValueError):
        return []
    pool = []
    for sid, v in stars.items():
        if str(sid) == str(tag.get("id")) or str(sid) in tagged:
            continue
        if v.get("idx") is None or v.get("ra") is None or v.get("g") is None:
            continue
        if not (8.0 <= float(v["g"]) <= 13.5) or float(v.get("scatter") or 0) > 0.10:
            continue
        sep = _sep_arcmin(ra0, dec0, float(v["ra"]), float(v["dec"])) / 60.0
        if sep <= FIELD_RADIUS_DEG:
            pool.append((sep, int(v["idx"])))
    pool.sort()
    return [i for _, i in pool[:FIELD_MAX_STARS]]


def _field_dim(tag: dict, points: list[dict], neigh: list[list[dict]]) -> None:
    """Flag a transit whose dip the neighbouring stars share (cloud, not a planet).

    Uses instrumental brightness (zero point removed), each star normalised to
    its own median on the candidate's night(s).  In the candidate's in-transit
    subs, the target fall D_T and the field fall D_F (median over neighbours)
    are compared: D_F >= 2 % and D_F >= 0.5 * D_T means the field explains it.
    """
    if not points or not neigh:
        return
    try:
        first, last = float(tag["first_mjd"]), float(tag["last_mjd"])
    except (KeyError, TypeError, ValueError):
        return
    mags = np.array([p["mag"] for p in points])
    med = float(np.median(mags))
    sig = max(float(C.robust_sigma(mags)), float(np.median([p["err"] for p in points])), 0.004)
    out = {p["sub"] for p in points
           if first - 1e-4 <= p["mjd"] <= last + 1e-4 and (p["mag"] - med) > 3.0 * sig}
    nights = {p["night"] for p in points if p["sub"] in out}
    if len(out) < 3 or not nights:
        return

    def rel(pts):
        pts = [p for p in pts if p["night"] in nights]
        if len(pts) < 6:
            return None
        inst = {p["sub"]: p["mag"] - p["zp"] for p in pts}
        base = float(np.median(list(inst.values())))
        return {k: 10 ** (-0.4 * (v - base)) for k, v in inst.items()}

    t = rel(points)
    if not t:
        return
    ns = [r for r in (rel(n) for n in neigh) if r]
    if len(ns) < 5:
        return
    subs_in = [k for k in out if k in t]
    d_t = 1.0 - float(np.median([t[k] for k in subs_in]))
    per_star = []
    for r in ns:
        v = [r[k] for k in subs_in if k in r]
        if len(v) >= 3:
            per_star.append(1.0 - float(np.median(v)))
    if len(per_star) < 5:
        return
    d_f = float(np.median(per_star))
    n_dim = int(sum(1 for x in per_star if x >= FIELD_SHARE * d_t))
    tag.setdefault("vetting", {})["field_dimmed"] = {
        "star_fall_pct": round(100 * d_t, 1), "field_fall_pct": round(100 * d_f, 1),
        "n_stars": len(per_star), "n_dimmed": n_dim, "radius_deg": FIELD_RADIUS_DEG,
        "n_subs": len(subs_in)}
    if d_f >= FIELD_MIN_DIM and d_f >= FIELD_SHARE * d_t:
        flags = set(tag.get("flags") or []) | {"field_dimmed"}
        tag["flags"] = [f for f in FLAG_ORDER if f in flags]
        tag.setdefault("flag_text", []).append(
            f"the whole field dimmed at the same time: in its {len(subs_in)} dip subs, "
            f"{n_dim} of {len(per_star)} stars within {FIELD_RADIUS_DEG:g} deg fell too "
            f"(median {100 * d_f:.0f} %, this star {100 * d_t:.0f} %); cloud, not a transit")
        tag["credible"] = False
        tag["verdict"] = "not_transit"
        tag["verdict_text"] = "Not a transit: the whole field dimmed (cloud)"
    else:
        tag.pop("verdict", None)
        tag.pop("verdict_text", None)


def _norm(s: object) -> str:
    return "".join(ch for ch in str(s or "").upper() if ch.isalnum())


def _sep_arcmin(ra1, dec1, ra2, dec2) -> float:
    ra1, dec1, ra2, dec2 = map(math.radians, (ra1, dec1, ra2, dec2))
    dra = ra2 - ra1
    sd = math.sin((dec2 - dec1) / 2.0) ** 2 + \
        math.cos(dec1) * math.cos(dec2) * math.sin(dra / 2.0) ** 2
    return math.degrees(2.0 * math.asin(min(1.0, math.sqrt(sd)))) * 60.0


_EXT_CACHE: list[dict] | None = None


def _target_names(target: str) -> set[str]:
    names = {_norm(target)}
    try:
        from pipeline.pipelines import TARGETS
        t = TARGETS.get(target)
        if t is not None:
            names |= {_norm(t.id), _norm(t.obj_name), _norm(t.usb_folder)}
    except Exception:  # noqa: BLE001 — vetting must work without the registry
        pass
    return {n for n in names if n}


def _target_radec(target: str) -> tuple[float | None, float | None]:
    try:
        from pipeline.pipelines import TARGETS
        t = TARGETS.get(target)
        if t is not None:
            from astropy.coordinates import Angle
            return (float(Angle(t.ra, unit="hourangle").deg),
                    float(Angle(t.dec, unit="deg").deg))
    except Exception:  # noqa: BLE001
        pass
    return None, None


def extended_objects() -> list[dict]:
    """Catalogued galaxies and nebulae with a usable angular size.

    OpenNGC gives the sizes; data/catalog.json fills objects OpenNGC lacks
    (notably M 45). The target's own object is excluded by the vetting call so
    a star in M 31 is not flagged merely for being in M 31.
    """
    global _EXT_CACHE
    if _EXT_CACHE is not None:
        return _EXT_CACHE
    out: list[dict] = []
    try:
        d = json.loads((C.ROOT / "data" / "openngc.json").read_text(encoding="utf-8"))
        for o in d.get("objects", []):
            typ = str(o.get("type") or "").lower()
            if "galaxy" not in typ and "nebula" not in typ:
                continue
            maj = o.get("majAxisArcmin")
            mn = o.get("minAxisArcmin")
            maj = float(maj) if maj not in (None, "") else 0.0
            mn = float(mn) if mn not in (None, "") else 0.0
            out.append({
                "id": o.get("id"), "name": o.get("name") or o.get("id"),
                "aliases": o.get("aliases") or [], "type": o.get("type"),
                # OpenNGC and data/catalog.json both store RA in decimal HOURS.
                "ra": float(o["ra"]) * 15.0, "dec": float(o["dec"]),
                "maj": maj, "min": mn,
            })
    except (OSError, ValueError, KeyError, TypeError):
        pass
    try:
        d = json.loads((C.ROOT / "data" / "catalog.json").read_text(encoding="utf-8"))
        for o in d.get("objects", []):
            typ = str(o.get("type") or "").lower()
            if "galaxy" not in typ and "nebula" not in typ:
                continue
            ra, dec = o.get("ra"), o.get("dec")
            if ra is None or dec is None:
                continue
            # OpenNGC already has this object under an NGC/IC id: do not double
            # count it with a catalogue.json name and a guessed size.
            if any(_sep_arcmin(ra, dec, z["ra"], z["dec"]) < 1.0 for z in out):
                continue
            out.append({
                "id": o.get("id"), "name": o.get("name") or o.get("id"),
                "aliases": o.get("aliases") or [], "type": o.get("type"),
                "ra": float(ra) * 15.0, "dec": float(dec), "maj": 0.0, "min": 0.0,
            })
    except (OSError, ValueError, KeyError, TypeError):
        pass
    _EXT_CACHE = out
    return out


def _is_target_object(obj: dict, target: str) -> bool:
    names = _target_names(target)
    keys = {_norm(obj.get("id")), _norm(obj.get("name"))}
    keys |= {_norm(a) for a in obj.get("aliases") or []}
    return bool(names & keys)


def _halo_arcmin(obj: dict) -> float:
    maj = max(float(obj.get("maj") or 0.0) / 2.0, 1.0)
    mn = max(float(obj.get("min") or 0.0) / 2.0, 0.5)
    # Three radii: the visible halo plus the wings that make a faint variable
    # hard to measure. M 32's 7.7' major axis gives an 11.6' halo, which is why
    # phase 1's candidate at 7.5' is flagged.
    return 3.0 * max(maj, mn) + 0.5


def _gaia_sources(target: str) -> dict[str, dict]:
    d = C.read_json(C.DATA / f"gaia_{target}.json") or {}
    return {str(z.get("source_id")): z for z in d.get("sources", [])}


def _night_gate(target: str) -> dict[str, dict]:
    d = C.read_json(C.DATA / "nights.json") or {}
    rows = (d.get("targets") or {}).get(target, {}) or {}
    out = {}
    for key, row in rows.items():
        date = str(key).split()[0]
        if len(date) == 8 and date.isdigit():
            iso = f"{date[:4]}-{date[4:6]}-{date[6:]}"
            if iso not in out or "IRCUT" in str(key):
                out[iso] = row
    return out


def _master_wcs(target: str):
    from astropy.io import fits
    from astropy.wcs import WCS
    p = C.master_path(target)
    h = fits.getheader(p, ignore_missing_end=True)
    return WCS(h).celestial, int(h.get("NAXIS1") or 0), int(h.get("NAXIS2") or 0)


def _utc(mjd) -> str | None:
    try:
        from astropy.time import Time
        return Time(float(mjd), format="mjd", scale="utc").isot
    except Exception:  # noqa: BLE001
        return None


def _collect_points(target: str, wanted_idx: set[int]):
    """Per-star calibrated IRCUT points, with the sub and night they came from."""
    calib = C.read_json(C.DATA / f"calib_{target}.json") or {}
    cal = {s.get("sub"): s for s in calib.get("subs", [])}
    night_zp: dict[str, list[float]] = defaultdict(list)
    for s in calib.get("subs", []):
        if s.get("night") and s.get("zp") is not None:
            night_zp[s["night"]].append(float(s["zp"]))
    night_med = {k: float(np.median(v)) for k, v in night_zp.items() if v}
    points: dict[int, list[dict]] = defaultdict(list)
    if not wanted_idx:
        return points, cal, night_med
    for f in C.sub_files(C.SUBS / target):
        s = C.read_sub(f)
        if not s or not s.get("ok") or not s.get("M"):
            continue
        filt = str(s.get("filter") or "").upper()
        if not filt or filt == "?":
            filt = C.filter_of(Path(s.get("sub") or f.name))
        if filt != "IRCUT":
            continue
        sub = s.get("sub")
        c = cal.get(sub)
        if not c or c.get("zp") is None or not c.get("used", True):
            continue
        zp = float(c["zp"])
        exptime = float(s.get("exptime") or 1.0)
        ids = np.asarray(s.get("ids", []), int)
        flux = np.asarray(s.get("flux", []), float)
        err = np.asarray(s.get("err", []), float)
        xs = np.asarray(s.get("x", []), float)
        ys = np.asarray(s.get("y", []), float)
        sat = {int(v) for v in s.get("sat", [])}
        gw = int(s.get("gw") or 1080)
        gh = int(s.get("gh") or 1920)
        night = s.get("night") or str(s.get("date_obs") or "")[:10]
        mjd = s.get("mjd")
        if mjd is None:
            continue
        for idx in wanted_idx:
            k = int(np.searchsorted(ids, idx))
            if k >= len(ids) or int(ids[k]) != idx:
                continue
            fl = float(flux[k])
            if not np.isfinite(fl) or fl <= 0:
                continue
            mag = -2.5 * math.log10(fl / max(exptime, 1e-6)) + zp
            points[idx].append({
                "mjd": float(mjd), "mag": float(mag),
                "err": float(1.0857 * max(float(err[k]), 1.0) / fl),
                "sub": sub, "night": night, "x": float(xs[k]), "y": float(ys[k]),
                "gw": gw, "gh": gh, "sat": idx in sat, "zp": zp,
                "night_zp": night_med.get(night),
            })
    return points, cal, night_med


def _near_extended(ra, dec, target: str, gaia: dict) -> dict | None:
    best = None
    for obj in extended_objects():
        if _is_target_object(obj, target):
            continue
        sep = _sep_arcmin(ra, dec, obj["ra"], obj["dec"])
        radius = _halo_arcmin(obj)
        if sep <= radius and (best is None or sep / radius < best["sep"] / best["radius"]):
            aliases = obj.get("aliases") or []
            short = next((a for a in aliases if a.upper().startswith("M")), None)
            best = {"kind": "extended",
                    "name": short or obj.get("name") or obj.get("id"),
                    "catalogue_name": obj.get("name") or obj.get("id"),
                    "type": obj.get("type"), "sep": round(sep, 2),
                    "radius": round(radius, 2)}
    # A bright star's wings are the other classic false-variable source.
    for sid, z in gaia.items():
        g = z.get("g")
        if g is None or float(g) > 6.0:
            continue
        sep = _sep_arcmin(ra, dec, z["ra"], z["dec"])
        if sep <= 5.0 and (best is None or sep < best["sep"]):
            best = {"kind": "bright_star", "name": sid, "g": round(float(g), 2),
                    "sep": round(sep, 2), "radius": 5.0}
    return best


def _vet_star(tag: dict, points: list[dict], gaia: dict, target: str) -> dict:
    flags, texts, details = [], [], {}
    ra, dec = float(tag["ra"]), float(tag["dec"])
    ext = _near_extended(ra, dec, target, gaia)
    if ext:
        flags.append("near_extended")
        details["near_extended"] = ext
        if ext["kind"] == "extended":
            texts.append(f"near {ext['name']} ({ext['type']}; {ext['sep']:.1f}′ "
                         f"from its centre, halo {ext['radius']:.1f}′)")
        else:
            texts.append(f"near bright star Gaia {ext['name']} "
                         f"(G {ext['g']:.1f}, {ext['sep']:.1f}′ away)")

    if points:
        n_sat = sum(1 for p in points if p["sat"])
        if n_sat:
            flags.append("saturated")
            details["saturated"] = {"n_subs": n_sat, "n": len(points)}
            texts.append(f"saturated in {n_sat} of {len(points)} measured subs")
        frac_edge = sum(1 for p in points
                        if p["x"] < 60 or p["y"] < 60
                        or p["x"] > p["gw"] - 60 or p["y"] > p["gh"] - 60) / len(points)
        if frac_edge >= 0.30:
            flags.append("edge")
            details["edge"] = {"fraction": round(frac_edge, 3), "n": len(points)}
            texts.append(f"within 60 px of the frame edge in {100 * frac_edge:.0f}% of its points")
        mags = np.asarray([p["mag"] for p in points], float)
        med = float(np.median(mags))
        sig = max(float(C.robust_sigma(mags)),
                  float(np.median([p["err"] for p in points])), 0.004)
        transit = str(tag.get("_kind")) == "transit"
        out = []
        if transit:
            # Judge the transit event itself, not every cloudy point in five
            # months of light curve: the tag names a start and a duration.
            try:
                start = float(tag.get("start_mjd"))
                dur = float(tag.get("duration_h") or 0.0)
                lo = start - 0.003
                hi = start + max(dur / 24.0, 0.02) + 0.003
                out = [p for p in points
                       if lo <= p["mjd"] <= hi and (p["mag"] - med) > 3.0 * sig]
            except (TypeError, ValueError):
                out = []
            if not out:
                out = [p for p in points if (p["mag"] - med) > 3.0 * sig]
        else:
            out = [p for p in points if abs(p["mag"] - med) > 3.0 * sig]
        if out:
            nights = sorted({p["night"] for p in out})
            if len(nights) == 1:
                flags.append("one_night")
                details["one_night"] = {"n_outliers": len(out), "nights": nights}
                texts.append(f"all {len(out)} {('in-transit ' if transit else '')}"
                             f"outlier points are from {nights[0]}")
            cloudy = [p for p in out if p["night_zp"] is not None
                      and p["zp"] < p["night_zp"] - 0.30]
            if cloudy:
                flags.append("cloudy")
                details["cloudy"] = {"n_subs": len(cloudy), "n_outliers": len(out),
                                     "nights": sorted({p["night"] for p in cloudy})}
                texts.append(f"{len(cloudy)} of {len(out)} outlier subs are more than "
                             f"0.3 mag below that night's zero point")
            if transit:
                gate = _night_gate(target)
                bad = [n for n in nights
                       if gate.get(n) is not None and not gate[n].get("photometric")]
                if len(nights) < 2 or bad:
                    why = []
                    if len(nights) < 2:
                        why.append(f"only {'/'.join(nights) or 'one night'}")
                    for n in bad:
                        why.append(f"{n} is not photometric ({gate[n].get('reason')})")
                    if "not_sustained" not in flags:
                        flags.append("not_sustained")
                    details["not_sustained"] = {
                        "nights": nights,
                        "not_photometric": bad,
                        "reason": "; ".join(why),
                    }
                    texts.append("transit is not sustained across nights: "
                                 + "; ".join(why))
        if transit and out:
            first = min(p["mjd"] for p in out)
            last = max(p["mjd"] for p in out)
        else:
            first = min(p["mjd"] for p in points)
            last = max(p["mjd"] for p in points)
    else:
        first = tag.get("first_mjd") or tag.get("start_mjd")
        last = tag.get("last_mjd")
        if first is not None and last is None:
            last = first

    sid = str(tag.get("id"))
    gz = gaia.get(sid)
    gvar = (gz or {}).get("variable")
    if gvar in (None, "", "NOT_AVAILABLE"):
        gvar = tag.get("gaia_variable")
    if str(gvar or "").upper() == "VARIABLE":
        flags.append("known_variable")
        details["known_variable"] = {"flag": "VARIABLE"}
        texts.append("Gaia DR3 phot_variable_flag = VARIABLE")

    if first is not None:
        tag["first_mjd"] = round(float(first), 5)
        tag["first_utc"] = _utc(first)
    if last is not None:
        tag["last_mjd"] = round(float(last), 5)
        tag["last_utc"] = _utc(last)
    tag["flags"] = [f for f in FLAG_ORDER if f in flags]
    tag["flag_text"] = texts
    tag["credible"] = not flags
    tag["vetting"] = details
    return tag


def _vet_extra(tag: dict, target: str, cal: dict, night_med: dict, goal: str) -> dict:
    flags, texts, details = [], [], {}
    ra, dec = float(tag["ra"]), float(tag["dec"])
    gaia = _gaia_sources(target)
    ext = _near_extended(ra, dec, target, gaia)
    if ext:
        flags.append("near_extended")
        details["near_extended"] = ext
        if ext["kind"] == "extended":
            texts.append(f"near {ext['name']} ({ext['type']}; {ext['sep']:.1f}′ "
                         f"from its centre, halo {ext['radius']:.1f}′)")
        else:
            texts.append(f"near bright star Gaia {ext['name']} "
                         f"(G {ext['g']:.1f}, {ext['sep']:.1f}′ away)")
    if tag.get("mag") is not None and float(tag["mag"]) < 8.5:
        flags.append("saturated")
        details["saturated"] = {"mag": tag["mag"]}
        texts.append("brighter than G 8.5, where the 20 s subs saturate")
    # Extra detections are not one star followed through the frame: use the
    # nights recorded with the track/event.
    nights = tag.get("nights_list") or []
    if len(nights) <= 1:
        flags.append("one_night")
        details["one_night"] = {"nights": nights}
        texts.append(f"only detected on {nights[0] if nights else 'one night'}")
    subs = tag.get("subs_list") or []
    cloudy = []
    for sub in subs:
        c = cal.get(sub)
        if not c or c.get("zp") is None or not c.get("night"):
            continue
        med = night_med.get(c["night"])
        if med is not None and float(c["zp"]) < med - 0.30:
            cloudy.append(sub)
    if cloudy:
        flags.append("cloudy")
        details["cloudy"] = {"n_subs": len(cloudy), "nights": sorted({cal[s]["night"] for s in cloudy})}
        texts.append(f"{len(cloudy)} of its subs are more than 0.3 mag below "
                     f"that night's zero point")
    # A tag near the master's edge is an edge risk even without per-point x/y.
    try:
        w, W, H = _master_wcs(target)
        px, py = w.world_to_pixel_values(ra, dec)
        if 0 <= px < W and 0 <= py < H and (px < 60 or py < 60 or px > W - 60 or py > H - 60):
            flags.append("edge")
            details["edge"] = {"pixel": [round(float(px), 1), round(float(py), 1)]}
            texts.append("its position is within 60 px of the frame edge")
    except Exception:  # noqa: BLE001
        pass
    first = tag.get("first_mjd")
    last = tag.get("last_mjd")
    if first is not None:
        tag["first_utc"] = _utc(first)
    if last is not None:
        tag["last_utc"] = _utc(last)
    tag["flags"] = [f for f in FLAG_ORDER if f in flags]
    tag["flag_text"] = texts
    tag["credible"] = not flags
    tag["vetting"] = details
    return tag


def vet_tags(target: str, tags: dict, cat: dict) -> dict:
    """Add flags/credible to every tag; returns the same document, updated."""
    gaia = _gaia_sources(target)
    stars = cat.get("stars", {})
    wanted: set[int] = set()
    key_idx: dict[str, int] = {}
    for key, rows in (tags.get("tags") or {}).items():
        for row in rows:
            idx = stars.get(str(row.get("id")), {}).get("idx")
            if idx is not None:
                wanted.add(int(idx))
                key_idx[str(row.get("id"))] = int(idx)
    tagged_ids = {str(r.get("id")) for rows in (tags.get("tags") or {}).values() for r in rows}
    field: dict[str, list[int]] = {}
    for row in (tags.get("tags") or {}).get("transit_candidate") or []:
        nb = _neighbours(row, cat, tagged_ids)
        field[str(row.get("id"))] = nb
        wanted.update(nb)
    points, cal, night_med = _collect_points(target, wanted)
    counts_credible = {}
    for key, rows in (tags.get("tags") or {}).items():
        for row in rows:
            row["_kind"] = ("transit" if key == "transit_candidate" else
                            "variable" if key == "variable" else key)
            idx = key_idx.get(str(row.get("id")))
            if idx is not None:
                _vet_star(row, points.get(idx, []), gaia, target)
                if key == "transit_candidate":
                    _field_dim(row, points.get(idx, []),
                               [points.get(n, []) for n in field.get(str(row.get("id")), [])])
            else:
                _vet_extra(row, target, cal, night_med, key)
            row.pop("_kind", None)
        counts_credible[key] = sum(1 for r in rows if r.get("credible"))
    tags["counts_credible"] = counts_credible
    tags["n_credible"] = sum(counts_credible.values())
    # A tag ruled out by a sensor (verdict not_transit) stays listed with its
    # evidence but no longer counts as a candidate anywhere (owner 2026-12-09).
    ruled = {key: sum(1 for r in rows if r.get("verdict") == "not_transit")
             for key, rows in (tags.get("tags") or {}).items()}
    tags["counts_ruled_out"] = {k: v for k, v in ruled.items() if v}
    tags["counts"] = {key: len(rows) - ruled.get(key, 0)
                      for key, rows in (tags.get("tags") or {}).items()}
    tags["vetting_rule"] = {
        "credible": "no flags",
        "flags": list(FLAG_ORDER),
        "near_extended": "within 3 half-axes of a catalogued galaxy/nebula or 5 arcmin of a G<=6 star",
        "edge": "within 60 px of the frame edge in >= 30% of the points",
        "one_night": "every dip/outlier point comes from one night",
        "cloudy": "those subs' zero point is > 0.3 mag below the night median",
        "field_dimmed": "in the dip subs the stars within 0.5 deg fell >= 2 % and >= half as much: cloud, not a transit",
        "not_sustained": "a transit is seen on one night only, or on a night the photometric gate rejects",
    }
    return tags


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Vet the tags of one target (flags + credible).")
    ap.add_argument("target", nargs="?", default="m31")
    a = ap.parse_args()
    target = a.target
    tags = C.read_json(C.DATA / f"tags_{target}.json")
    cat = C.read_json(C.DATA / f"catalogue_{target}.json")
    if not tags or not cat:
        print(f"no tags/catalogue for {target}", file=sys.stderr)
        return 2
    vet_tags(target, tags, cat)
    C.write_json(C.DATA / f"tags_{target}.json", tags)
    print(f"vetted {sum(len(v) for v in tags.get('tags', {}).values())} tags; "
          f"{tags.get('n_credible', 0)} credible", flush=True)
    for key, rows in (tags.get("tags") or {}).items():
        for r in rows:
            print(f"  {key:18s} {r.get('id')}  credible={r.get('credible')}  "
                  f"flags={','.join(r.get('flags') or []) or '-'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
