"""Per-target data for the Science window: sub metadata, pointing and light curves.

    python tools/science/target_data.py m31

Writes, for one target:
  data/science/subs_<id>.json       one row per sub (time, filter, pointing,
                                    zero point, sky, FWHM, matched stars)
  data/science/series_<id>.json     the light-curve manifest (star id -> chunk)
  data/science/series/<id>/*.json   chunks of per-star light curves

The light curves are chunked so a 10,000-star target is not one download: the
window fetches the manifest with the target and only the chunk for the star the
user picks. `si` in each point indexes the `subs` array in the manifest, which
is how the hover text can name the sub without repeating its filename in every
point.
"""
from __future__ import annotations

import argparse
import json
import sys
from array import array
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.science import common as C  # noqa: E402

CHUNK_STARS = 200
MIN_POINTS = 5


def _master_wcs(target: str):
    from astropy.io import fits
    from astropy.wcs import WCS
    p = C.master_path(target)
    h = fits.getheader(p, ignore_missing_end=True)
    return WCS(h).celestial, int(h.get("NAXIS1") or 0), int(h.get("NAXIS2") or 0)


def _registration_pointing(w, M, gw: int, gh: int):
    """Where this sub's own frame centre sits on the master's WCS.

    The mount's RA/DEC in the header is the target, not the sub's actual
    pointing, and it is identical for every sub of a night. The registration
    affine is the honest per-sub pointing: it sees the dither and the field
    rotation.
    """
    try:
        A = np.array([[M[0], M[1], M[2]], [M[3], M[4], M[5]], [0.0, 0.0, 1.0]], float)
        inv = np.linalg.inv(A)
        xm, ym, _ = inv @ np.array([gw / 2.0, gh / 2.0, 1.0], float)
        ra, dec = w.pixel_to_world_values(2.0 * xm, 2.0 * ym)
        ra, dec = float(ra), float(dec)
        if np.isfinite(ra) and np.isfinite(dec):
            return ra, dec
    except Exception:  # noqa: BLE001 — a bad affine falls back to the header
        pass
    return None, None


def _sub_header_pointing(target: str, sub_name: str):
    """RA/Dec of a legacy record from only the allowed header keys."""
    try:
        h = C.allowed_header(ROOT / "siril" / target / "subs" / sub_name)
        ra = h.get("RA")
        dec = h.get("DEC")
        return (float(ra) if ra is not None else None,
                float(dec) if dec is not None else None)
    except Exception:  # noqa: BLE001
        return None, None


def build(target: str) -> dict:
    cat = C.read_json(C.DATA / f"catalogue_{target}.json")
    if not cat:
        raise FileNotFoundError(f"no catalogue for {target}")
    calib = C.read_json(C.DATA / f"calib_{target}.json") or {"subs": []}
    cal = {s.get("sub"): s for s in calib.get("subs", [])}
    field = cat.get("field") or {}
    if field.get("ra_deg") is None:
        try:
            field = C.field_info(target)
        except Exception:  # noqa: BLE001
            field = {}
    ra0, dec0 = field.get("ra_deg"), field.get("dec_deg")
    gate = C.read_json(C.DATA / "nights.json") or {}
    gate_rows = (gate.get("targets") or {}).get(target, {}) or {}
    gate_by_date: dict[str, dict] = {}
    for key, row in gate_rows.items():
        date = str(key).split()[0]
        if len(date) != 8 or not date.isdigit():
            continue
        iso = f"{date[:4]}-{date[4:6]}-{date[6:]}"
        # Prefer the IRCUT verdict; a night's LP row must not make an IRCUT
        # transit night look photometric.
        if iso not in gate_by_date or "IRCUT" in str(key):
            gate_by_date[iso] = row

    try:
        master_wcs, _, _ = _master_wcs(target)
    except Exception:  # noqa: BLE001
        master_wcs = None
    rows: list[dict] = []
    phot: list[dict] = []
    for f in C.sub_files(C.SUBS / target):
        s = C.read_sub(f)
        if not s:
            continue
        ok = bool(s.get("ok") and s.get("M"))
        filt = str(s.get("filter") or "").upper()
        if not filt or filt == "?":
            filt = C.filter_of(Path(s.get("sub") or f.name))
        ra, dec = s.get("ra"), s.get("dec")
        if ra is None or dec is None:
            ra, dec = _sub_header_pointing(target, s.get("sub") or f.name)
        if ok and master_wcs is not None and s.get("M"):
            gw = int(s.get("gw") or 1080)
            gh = int(s.get("gh") or 1920)
            pra, pdec = _registration_pointing(master_wcs, s["M"], gw, gh)
            if pra is not None:
                ra, dec = pra, pdec
        dx = dy = None
        if ra is not None and dec is not None and ra0 is not None and dec0 is not None:
            dra = ((float(ra) - float(ra0) + 180.0) % 360.0) - 180.0
            dx = dra * np.cos(np.radians(float(dec0))) * 60.0
            dy = (float(dec) - float(dec0)) * 60.0
        c = cal.get(s.get("sub")) or {}
        row = {
            "sub": s.get("sub") or f.name,
            "night": s.get("night") or str(s.get("date_obs") or "")[:10],
            "date_obs": s.get("date_obs"),
            "mjd": s.get("mjd"),
            "exptime": s.get("exptime"),
            "filter": filt,
            "ra": (round(float(ra), 6) if ra is not None else None),
            "dec": (round(float(dec), 6) if dec is not None else None),
            "dx_arcmin": (round(float(dx), 4) if dx is not None else None),
            "dy_arcmin": (round(float(dy), 4) if dy is not None else None),
            "zp": c.get("zp"),
            "sky_mag": c.get("sky_mag"),
            "sky_adu": s.get("sky_adu"),
            "fwhm": s.get("fwhm_med"),
            "n_match": s.get("n_match"),
            "n_meas": s.get("n_meas"),
            "method": s.get("method"),
            "used": bool(c.get("used", False)),
            "ok": ok,
        }
        si = len(rows)
        rows.append(row)
        if ok and filt == "IRCUT" and c.get("used") and c.get("zp") is not None:
            ids = np.asarray(s.get("ids", []), np.int32)
            flux = np.asarray(s.get("flux", []), np.float32)
            err = np.asarray(s.get("err", []), np.float32)
            if len(ids):
                phot.append({
                    "si": si, "mjd": float(s.get("mjd") or 0.0),
                    "exptime": float(s.get("exptime") or 1.0),
                    "zp": float(c["zp"]), "ids": ids, "flux": flux, "err": err,
                    "sat": {int(v) for v in s.get("sat", [])},
                })

    # Sort subs by time so the timeline and the light-curve sub index agree.
    order = sorted(range(len(rows)),
                   key=lambda i: (rows[i].get("mjd") or 0.0, rows[i]["sub"]))
    remap = {old: new for new, old in enumerate(order)}
    rows = [rows[i] for i in order]
    for p in phot:
        p["si"] = remap[p["si"]]

    # Night totals, used by the Time and Overview pages.
    by_night: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_night[r.get("night") or "?"].append(r)
    nights = []
    for night in sorted(by_night):
        rs = by_night[night]
        g = gate_by_date.get(night) or {}
        nights.append({
            "night": night,
            "n": len(rs),
            "n_ir": sum(1 for r in rs if r.get("filter") == "IRCUT"),
            "n_lp": sum(1 for r in rs if r.get("filter") == "LP"),
            "hours": round(sum(float(r.get("exptime") or 0.0) for r in rs) / 3600.0, 3),
            "first_utc": min((r.get("date_obs") for r in rs if r.get("date_obs")),
                             default=None),
            "last_utc": max((r.get("date_obs") for r in rs if r.get("date_obs")),
                            default=None),
            "photometric": (bool(g.get("photometric")) if g else None),
            "photometric_reason": g.get("reason"),
        })
    point_xy = [(r["dx_arcmin"], r["dy_arcmin"]) for r in rows
                if r.get("dx_arcmin") is not None and r.get("dy_arcmin") is not None]
    stats = {}
    if point_xy:
        a = np.asarray(point_xy, float)
        stats = {
            "n_pointings": len(a),
            "dx_median": round(float(np.median(a[:, 0])), 3),
            "dy_median": round(float(np.median(a[:, 1])), 3),
            "dx_sigma": round(float(C.robust_sigma(a[:, 0])), 3),
            "dy_sigma": round(float(C.robust_sigma(a[:, 1])), 3),
            "radius_max": round(float(np.max(np.hypot(a[:, 0], a[:, 1]))), 3),
        }
    meta = {
        "id": target,
        "target": cat.get("target", target.upper()),
        "generated_utc": C.Time.now().isot,
        "field": field,
        "n_subs": len(rows),
        "n_ir": sum(1 for r in rows if r.get("filter") == "IRCUT"),
        "n_lp": sum(1 for r in rows if r.get("filter") == "LP"),
        "hours": round(sum(float(r.get("exptime") or 0.0) for r in rows) / 3600.0, 3),
        "nights_photometric": [n["night"] for n in nights if n.get("photometric")],
        "nights_not_photometric": [n["night"] for n in nights if n.get("photometric") is False],
        "stats": stats,
        "nights": nights,
        "subs": rows,
    }
    C.write_json(C.DATA / f"subs_{target}.json", meta)

    # Light curves, grouped per star and written in chunks.
    idx_to_sid = {int(v["idx"]): sid for sid, v in cat.get("stars", {}).items()
                  if v.get("idx") is not None}
    t0 = min((p["mjd"] for p in phot), default=0.0)
    series = defaultdict(lambda: [array("f"), array("f"), array("f"), array("i")])
    for p in phot:
        dt = array("f", [p["mjd"] - t0])
        exptime = max(p["exptime"], 1e-6)
        zp = p["zp"]
        sat = p["sat"]
        for k, idx in enumerate(p["ids"]):
            sid = idx_to_sid.get(int(idx))
            if sid is None or int(idx) in sat:
                continue
            fl = float(p["flux"][k])
            if not np.isfinite(fl) or fl <= 0:
                continue
            mag = -2.5 * np.log10(fl / exptime) + zp
            err = 1.0857 * max(float(p["err"][k]), 1.0) / fl
            a = series[sid]
            a[0].append(dt[0])
            a[1].append(round(float(mag), 3))
            a[2].append(round(float(err), 3))
            a[3].append(int(p["si"]))
    usable = [(sid, v) for sid, v in series.items() if len(v[0]) >= MIN_POINTS]
    usable.sort(key=lambda z: int(cat["stars"].get(z[0], {}).get("idx", 10 ** 9)))
    out_dir = C.DATA / "series" / target
    C._mkdir(out_dir)
    # Remove stale chunks from an earlier run so the manifest cannot point at
    # a chunk that still holds an old target's stars.
    for old in out_dir.glob("chunk_*.json"):
        try:
            old.unlink()
        except OSError:
            pass
    chunks, star_chunk = [], {}
    for ci in range(0, len(usable), CHUNK_STARS):
        part = usable[ci:ci + CHUNK_STARS]
        stars = {}
        for sid, a in part:
            v = cat["stars"].get(sid, {})
            stars[sid] = {
                "ra": v.get("ra"), "dec": v.get("dec"),
                "g": v.get("g"), "bp_rp": v.get("bp_rp"),
                "n": len(a[0]),
                "dt": [round(float(x), 5) for x in a[0]],
                "mag": [round(float(x), 3) for x in a[1]],
                "err": [round(float(x), 3) for x in a[2]],
                "si": list(a[3]),
            }
            star_chunk[sid] = len(chunks)
        name = f"chunk_{len(chunks):03d}.json"
        C._mkdir(out_dir)
        text = json.dumps({"id": target, "chunk": len(chunks), "stars": stars},
                          separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        (out_dir / name).write_text(text, encoding="utf-8", newline="\n")
        chunks.append({"file": f"data/science/series/{target}/{name}",
                       "n": len(stars)})
    manifest = {
        "id": target,
        "target": cat.get("target", target.upper()),
        "generated_utc": C.Time.now().isot,
        "t0_mjd": round(float(t0), 6),
        "n_stars": len(usable),
        "chunk_stars": CHUNK_STARS,
        "subs": [r["sub"] for r in rows],
        "chunks": chunks,
        "stars": star_chunk,
    }
    C.write_json(C.DATA / f"series_{target}.json", manifest)
    print(f"subs {len(rows)} ({meta['n_ir']} IRCUT, {meta['n_lp']} LP), "
          f"series {len(usable)} stars in {len(chunks)} chunk(s)", flush=True)
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description="Build per-target sub metadata and light-curve series.")
    ap.add_argument("target", nargs="?", default="m31")
    a = ap.parse_args()
    try:
        build(a.target)
    except FileNotFoundError as e:
        print(str(e), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
