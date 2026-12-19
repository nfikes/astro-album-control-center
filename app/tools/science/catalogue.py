"""Cross-match the master star list to Gaia DR3 and calibrate every sub.

Gaia: the project's local Siril catalogue is a spectrophotometric extract of the
127 brightest Gaia sources per HEALPix-8 cell. It is deliberately density-limited
and carries no source_id, so it is not a science catalogue. We therefore query
Gaia DR3 through its TAP service and cache the field to
data/science/gaia_<target>.json. Without a network the run can reuse that cache.

    python tools/science/catalogue.py m31
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
from astropy import units as u

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.science import common as C  # noqa: E402

TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
GAIA_COLUMNS = ("source_id", "ra", "dec", "phot_g_mean_mag", "phot_bp_mean_mag",
                "phot_rp_mean_mag", "ruwe", "phot_variable_flag")


def _tap(query: str) -> dict:
    url = TAP + "?" + urllib.parse.urlencode({
        "REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "json",
        "MAXREC": "50000", "QUERY": query,
    })
    with urllib.request.urlopen(url, timeout=180) as r:
        return json.loads(r.read().decode("utf-8"))


def _field_box(target: str) -> tuple[float, float, float, float, float, float]:
    mg, w, h = C.master_green(target)
    H, W = mg.shape
    ra, dec = w.pixel_to_world_values([0, W, 0, W], [0, 0, H, H])
    ra = np.asarray(ra, float)
    dec = np.asarray(dec, float)
    return float(ra.min()), float(ra.max()), float(dec.min()), float(dec.max()), \
        float(ra.mean()), float(dec.mean())


def load_gaia(target: str, force: bool = False) -> dict:
    p = C.DATA / f"gaia_{target}.json"
    if p.exists() and not force:
        d = C.read_json(p)
        if d and d.get("sources"):
            return d
    ra0, ra1, de0, de1, cra, cde = _field_box(target)
    pad = 0.08
    q = (f"SELECT {', '.join(GAIA_COLUMNS)} FROM gaiadr3.gaia_source "
         f"WHERE phot_g_mean_mag < 16.0 "
         f"AND ra BETWEEN {ra0 - pad:.6f} AND {ra1 + pad:.6f} "
         f"AND dec BETWEEN {de0 - pad:.6f} AND {de1 + pad:.6f}")
    print(f"querying Gaia DR3 around RA {cra:.3f} Dec {cde:.3f} (field "
          f"{ra0:.2f}..{ra1:.2f}, {de0:.2f}..{de1:.2f})", flush=True)
    try:
        j = _tap(q)
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"Gaia TAP query failed ({type(e).__name__}: {e}); "
                           f"no cached field at {p}") from e
    names = [m["name"] for m in j.get("metadata", [])]
    rows = j.get("data", [])
    idx = {n: i for i, n in enumerate(names)}
    sources = []
    for r in rows:
        g = r[idx["phot_g_mean_mag"]]
        if g is None:
            continue
        sources.append({
            "source_id": str(r[idx["source_id"]]),
            "ra": round(float(r[idx["ra"]]), 7),
            "dec": round(float(r[idx["dec"]]), 7),
            "g": round(float(g), 4),
            "bp_rp": (round(float(r[idx["phot_bp_mean_mag"]] - r[idx["phot_rp_mean_mag"]]), 4)
                      if r[idx["phot_bp_mean_mag"]] is not None and r[idx["phot_rp_mean_mag"]] is not None else None),
            "ruwe": (round(float(r[idx["ruwe"]]), 3) if r[idx["ruwe"]] is not None else None),
            "variable": r[idx["phot_variable_flag"]],
        })
    d = {
        "target": target,
        "catalogue": "Gaia DR3 (gaiadr3.gaia_source) via TAP",
        "columns": list(GAIA_COLUMNS),
        "query": q,
        "retrieved_utc": C.Time.now().isot,
        "n": len(sources),
        "sources": sources,
    }
    C.write_json(p, d)
    print(f"Gaia cache: {len(sources)} sources -> {p.name}", flush=True)
    return d


def match_references(ref: dict, gaia: dict) -> list[dict | None]:
    rr = np.array([[s["ra"], s["dec"]] for s in ref["stars"]], float)
    gr = np.array([[s["ra"], s["dec"]] for s in gaia["sources"]], float)
    cat = SkyCoord(ra=gr[:, 0] * u.deg, dec=gr[:, 1] * u.deg, frame="icrs")
    me = SkyCoord(ra=rr[:, 0] * u.deg, dec=rr[:, 1] * u.deg, frame="icrs")
    i, sep, _ = me.match_to_catalog_sky(cat)
    sep = sep.arcsec
    out: list[dict | None] = []
    for k in range(len(rr)):
        if sep[k] <= 4.0:
            src = gaia["sources"][int(i[k])]
            out.append({"gaia": True, "source_id": src["source_id"], "sep": float(sep[k]),
                        "g": src["g"], "bp_rp": src["bp_rp"], "ruwe": src["ruwe"],
                        "variable": src["variable"]})
        else:
            out.append(None)
    return out


def _sub_files(target: str, out_dir: Path | None = None) -> list[Path]:
    """IRCUT records only: LP subs are measured for astrometry/time/sky and
    must never enter the Gaia calibration or a light curve."""
    d = out_dir or (C.SUBS / target)
    out = []
    for f in C.sub_files(d):
        s = C.read_sub(f)
        if not s:
            continue
        filt = str(s.get("filter") or "").upper()
        if not filt or filt == "?":
            filt = C.filter_of(Path(s.get("sub") or f.name))
        if filt == "IRCUT":
            out.append(f)
    return out


def calibrate(target: str, out_dir: Path | None = None, force_gaia: bool = False,
              write: bool = True, max_zp_scatter: float | None = None) -> dict:
    """Calibrate a target's IRCUT subs and build its star catalogue.

    The zero-point quality cut is 0.25 mag for M 31 (phase 1's number, kept so a
    later --all run does not silently change the phase-1 result) and 0.45 mag
    elsewhere (a crowded nebula field needs the looser end; see IC 1287).
    """
    if max_zp_scatter is None:
        max_zp_scatter = 0.25 if target == "m31" else 0.45
    from tools.science.measure import load_references
    ref = load_references(target)
    gaia = load_gaia(target, force=force_gaia)
    match = match_references(ref, gaia)
    n_match = sum(1 for m in match if m)
    print(f"reference stars: {len(ref['stars'])}; Gaia-matched within 4\": {n_match} "
          f"({100.0 * n_match / max(len(match), 1):.1f}%)", flush=True)

    files = _sub_files(target, out_dir)
    mags: list[list[float]] = [[] for _ in ref["stars"]]
    calib = []
    nok = 0
    for n, f in enumerate(files, 1):
        s = C.read_sub(f)
        if not s or not s.get("ok"):
            continue
        nok += 1
        exptime = float(s.get("exptime") or 0)
        ids = np.asarray(s.get("ids", []), int)
        flux = np.asarray(s.get("flux", []), float)
        err = np.asarray(s.get("err", []), float)
        fw = np.asarray([np.nan if v is None else float(v) for v in s.get("fwhm", [])], float)
        sat = set(int(v) for v in s.get("sat", []))
        good = (flux > 0) & np.isfinite(flux) & (ids >= 0) & (ids < len(ref["stars"]))
        if not good.any():
            continue
        m_inst = np.full(len(ids), np.nan)
        m_inst[good] = -2.5 * np.log10(flux[good] / max(exptime, 1e-6))
        # calibration stars: bright enough to be linear, faint enough not to saturate,
        # compact, and with a real Gaia G
        use = np.zeros(len(ids), bool)
        for j, sid in enumerate(ids):
            if not good[j]:
                continue
            mt = match[int(sid)] if 0 <= int(sid) < len(match) else None
            if not mt or mt.get("g") is None:
                continue
            if int(sid) in sat:
                continue
            if not (8.5 <= mt["g"] <= 12.5):
                continue
            if not (0.4 <= fw[j] <= 6.0) or not np.isfinite(m_inst[j]):
                continue
            if err[j] / flux[j] > 0.15:
                continue
            use[j] = True
        if use.sum() >= 8:
            res = np.array([match[int(ids[j])]["g"] for j in np.nonzero(use)[0]]) - m_inst[use]
            med = float(np.median(res))
            for _ in range(3):
                sc = C.robust_sigma(res)
                keep = np.abs(res - med) < max(3.0 * sc, 0.05)
                if keep.sum() < 8:
                    break
                med = float(np.median(res[keep]))
                res = res[keep]
            zp = med
            zps = float(C.robust_sigma(res))
        else:
            # no Gaia stars this sub (clouded, or a very short test frame): use the
            # previous sub's zero point rather than inventing one
            zp = calib[-1]["zp"] if calib else None
            zps = None
        if zp is None:
            continue
        # Store calibrated magnitudes for every measured star, but only from a
        # sub whose zero point is trustworthy (clouds and a bad header would
        # otherwise put a whole night at the wrong magnitude). 0.45 mag is the
        # loose end of that cut: a crowded nebula field (IC 1287) has a high
        # per-star residual scatter even on a good night, and a 0.25 cut threw
        # every one of its subs away. M 31 keeps its phase-1 0.25 mag cut. The
        # zero-point *median* is still robust; the scatter is reported per sub
        # so the UI can show the poor field.
        good_cal = zps is not None and zps <= max_zp_scatter and use.sum() >= 20
        if good_cal:
            for j, sid in enumerate(ids[good]):
                jj = int(np.nonzero(good)[0][j])
                if jj in sat:
                    continue
                mags[int(sid)].append(float(m_inst[jj] + zp))
        area = float(s.get("area_arcsec2") or 55.8)
        sky_adu = float(s.get("sky_adu") or 0.0)
        if sky_adu > 0 and exptime > 0:
            sky_mag = float(-2.5 * np.log10(sky_adu / exptime / area) + zp)
        else:
            sky_mag = None
        calib.append({
            "sub": s.get("sub"), "night": s.get("night"), "mjd": s.get("mjd"),
            "exptime": exptime, "filter": s.get("filter"),
            "zp": round(float(zp), 5), "zp_scatter": (round(zps, 5) if zps is not None else None),
            "n_cal": int(use.sum()), "n_meas": int(good.sum()),
            "n_match": int(s.get("n_match") or 0), "method": s.get("method"),
            "used": bool(good_cal),
            "sky_adu": sky_adu, "sky_mag": (round(sky_mag, 4) if sky_mag is not None else None),
            "fwhm_med": s.get("fwhm_med"), "rot_deg": s.get("rot_deg"),
        })
        if n % 100 == 0 or n == len(files):
            print(f"@@WL {100.0 * n / max(len(files), 1):.1f} calibrating {n}/{len(files)}", flush=True)

    stars = {}
    for k, s in enumerate(ref["stars"]):
        a = np.asarray(mags[k], float)
        a = a[np.isfinite(a)]
        if len(a) < 2:
            continue
        med = float(np.median(a))
        if len(a) >= 3:
            sc = float(C.robust_sigma(a))
            keep = np.abs(a - med) < max(4.0 * sc, 0.08)
            if keep.sum() >= 2:
                med = float(np.median(a[keep]))
                sc = float(C.robust_sigma(a[keep]))
                a = a[keep]
        else:
            sc = 0.0
        mt = match[k]
        sid = mt["source_id"] if mt else f"S{k:05d}"
        stars[str(sid)] = {
            "idx": k,
            "ra": s["ra"], "dec": s["dec"],
            "g": (mt["g"] if mt else None),
            "bp_rp": (mt.get("bp_rp") if mt else None),
            "ruwe": (mt.get("ruwe") if mt else None),
            "gaia_variable": (mt.get("variable") if mt else None),
            "gaia": bool(mt),
            "sep_arcsec": (round(mt["sep"], 3) if mt else None),
            "mag": round(med, 4),
            "scatter": round(sc, 4),
            "n": int(len(a)),
            "amplitude": round(float(np.percentile(a, 95) - np.percentile(a, 5)), 4),
        }
    n_gaia = sum(1 for v in stars.values() if v["gaia"])
    nights = sorted({c["night"] for c in calib if c.get("night")})
    n_used = sum(1 for c in calib if c.get("used"))
    try:
        field = C.field_info(target)
    except Exception:  # noqa: BLE001 — a missing master is reported by run_all
        field = {"ra_deg": None, "dec_deg": None, "width_deg": None,
                 "height_deg": None, "pa_deg": None,
                 "pixel_scale_arcsec": None, "width_px": None, "height_px": None}
    used_cal = [c for c in calib if c.get("used")]
    mjds = [c["mjd"] for c in used_cal if c.get("mjd") is not None]
    hours = sum(float(c.get("exptime") or 0.0) for c in used_cal) / 3600.0
    cat = {
        "target": {"m31": "M 31", "m33": "M 33", "m81": "M 81"}.get(target, target.upper()),
        "id": target,
        "catalogue": "Gaia DR3",
        "generated_utc": C.Time.now().isot,
        "field": field,
        "n_subs": nok,
        "n_subs_used": n_used,
        "n_nights": len(nights),
        "nights": nights,
        "first_mjd": (round(min(mjds), 6) if mjds else None),
        "last_mjd": (round(max(mjds), 6) if mjds else None),
        "hours": round(hours, 3),
        "n_stars": len(stars),
        "n_gaia": n_gaia,
        "gaia_fraction": round(n_gaia / max(len(stars), 1), 4),
        "calibration": {
            "zp_median": round(float(np.median([c["zp"] for c in calib])), 4) if calib else None,
            "zp_scatter_median": round(float(np.median([c["zp_scatter"] for c in calib
                                                       if c["zp_scatter"] is not None])), 4)
            if any(c["zp_scatter"] is not None for c in calib) else None,
        },
        "stars": stars,
    }
    if write:
        C.write_json(C.DATA / f"catalogue_{target}.json", cat)
        C.write_json(C.DATA / f"calib_{target}.json", {
            "target": target, "generated_utc": C.Time.now().isot, "subs": calib,
        })
        print(f"catalogue: {len(stars)} stars, {n_gaia} Gaia-matched, "
              f"{nok} subs, {len(nights)} nights -> catalogue_{target}.json", flush=True)
    return {"catalogue": cat, "calib": calib, "match": match, "ref": ref, "gaia": gaia}


def main() -> int:
    ap = argparse.ArgumentParser(description="Cross-match to Gaia DR3 and calibrate subs.")
    ap.add_argument("target", nargs="?", default="m31")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--force-gaia", action="store_true")
    a = ap.parse_args()
    calibrate(a.target, out_dir=a.out, force_gaia=a.force_gaia)
    return 0


if __name__ == "__main__":
    sys.exit(main())
