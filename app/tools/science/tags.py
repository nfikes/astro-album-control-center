"""Tags and light curves from the measured subs.

    python tools/science/tags.py m31

Tags: variable, mover, new source, transit candidate. Every entry carries the
evidence numbers, not a prose verdict. Light curves are written for every tagged
star plus 20 bright constant comparison stars.
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.science import common as C  # noqa: E402


class UnionFind:
    def __init__(self, n):
        self.p = np.arange(n)

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def _xy_arcsec(ra, dec, ra0, dec0):
    return np.c_[(np.asarray(ra) - ra0) * np.cos(np.radians(dec0)) * 3600.0,
                 (np.asarray(dec) - dec0) * 3600.0]


def _cluster(points_xy: np.ndarray, eps: float) -> np.ndarray:
    """Union-find grid clustering; returns a label per point (-1 = singleton)."""
    n = len(points_xy)
    uf = UnionFind(n)
    cell = defaultdict(list)
    q = np.floor(points_xy / eps).astype(np.int64)
    for i, (cx, cy) in enumerate(q):
        cell[(cx, cy)].append(i)
    for i, (cx, cy) in enumerate(q):
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in cell.get((cx + dx, cy + dy), ()):
                    if j <= i:
                        continue
                    if np.hypot(*(points_xy[i] - points_xy[j])) <= eps:
                        uf.union(i, j)
    labels = np.array([uf.find(i) for i in range(n)], int)
    return labels


def load_all(target: str):
    calib = C.read_json(C.DATA / f"calib_{target}.json") or {}
    cal = {s["sub"]: s for s in calib.get("subs", [])}
    ref = C.read_json(C.DATA / f"refstars_{target}.json") or {"stars": []}
    mg, w, h = C.master_green(target)
    ra0, dec0 = w.pixel_to_world_values(mg.shape[1] / 2, mg.shape[0] / 2)
    ra0, dec0 = float(ra0), float(dec0)
    pts = defaultdict(lambda: [[], [], []])
    extras = []
    subs = []
    for f in C.sub_files(C.SUBS / target):
        s = C.read_sub(f)
        if not s or not s.get("ok") or not s.get("M"):
            continue
        filt = str(s.get("filter") or "").upper()
        if not filt or filt == "?":
            filt = C.filter_of(Path(s.get("sub") or f.name))
        if filt != "IRCUT":
            continue          # LP is astrometry/time/sky only, never a light curve
        c = cal.get(s.get("sub"))
        if not c or c.get("zp") is None or not c.get("used", True):
            continue
        zp = float(c["zp"])
        exptime = float(s.get("exptime") or 1.0)
        mjd = float(s.get("mjd") or 0.0)
        night = s.get("night")
        ids = np.asarray(s.get("ids", []), int)
        flux = np.asarray(s.get("flux", []), float)
        err = np.asarray(s.get("err", []), float)
        fw = np.asarray([np.nan if v is None else float(v) for v in s.get("fwhm", [])], float)
        sat = set(int(v) for v in s.get("sat", []))
        good = (flux > 0) & np.isfinite(flux) & np.isfinite(err) & (ids >= 0)
        mag = np.full(len(ids), np.nan)
        emag = np.full(len(ids), np.nan)
        mag[good] = -2.5 * np.log10(flux[good] / exptime) + zp
        emag[good] = 1.0857 * err[good] / flux[good]
        for j, sid in enumerate(ids):
            if not good[j] or int(sid) in sat or not np.isfinite(mag[j]):
                continue
            pts[int(sid)][0].append(mjd)
            pts[int(sid)][1].append(float(mag[j]))
            pts[int(sid)][2].append(float(emag[j]))
        M = np.asarray(s["M"], float).reshape(2, 3)
        Minv = cv2.invertAffineTransform(M)
        for e in s.get("extra", []):
            if len(e) < 5:
                continue
            x, y, fl, er, fwhm = e[:5]
            if not np.isfinite(fl) or fl <= 0 or not np.isfinite(fwhm) or fwhm >= 3.5:
                continue
            xm, ym = Minv @ np.array([x, y, 1.0])
            ra, dec = w.pixel_to_world_values(2.0 * xm, 2.0 * ym)
            if not (np.isfinite(ra) and np.isfinite(dec)):
                continue
            m = -2.5 * np.log10(fl / exptime) + zp
            if m > 15.5:
                continue
            px, py = w.world_to_pixel_values(ra, dec)
            in_field = bool(0 <= px < mg.shape[1] and 0 <= py < mg.shape[0])
            extras.append({
                "ra": float(ra) % 360.0, "dec": float(dec), "mjd": mjd, "night": night,
                "mag": float(m), "err": float(1.0857 * max(er, 1.0) / fl),
                "fwhm": float(fwhm), "sub": s.get("sub"), "in_field": in_field,
            })
        subs.append(s)
    return {"target": target, "ref": ref, "w": w, "ra0": ra0, "dec0": dec0, "pts": pts,
            "extras": extras, "subs": subs, "calib": cal}


def find_variables(cat: dict) -> list[dict]:
    stars = cat.get("stars", {})
    cand = [v for v in stars.values()
            if v.get("gaia") and v.get("g") is not None and v.get("n", 0) >= 10
            and 8.5 <= v["g"] <= 14.0 and np.isfinite(v.get("scatter", np.nan))]
    if not cand:
        return []
    g = np.array([v["g"] for v in cand])
    sc = np.array([v["scatter"] for v in cand])
    edges = np.arange(8.5, 14.5, 0.5)
    centers, med = [], []
    for lo in edges[:-1]:
        sel = (g >= lo) & (g < lo + 0.5)
        if sel.sum() >= 5:
            centers.append(lo + 0.25)
            med.append(float(np.median(sc[sel])))
    if not centers:
        return []
    exp = np.interp(g, centers, med)
    ratio = sc / np.maximum(exp, 1e-4)
    amp = np.array([v.get("amplitude", 0.0) for v in cand])
    sel = (ratio >= 4.0) & (sc >= 0.04) & (amp >= 3.0 * exp)
    out = []
    for k in np.nonzero(sel)[0]:
        v = cand[k]
        out.append({
            "id": next((sid for sid, z in stars.items() if z is v), f"idx{v.get('idx')}"),
            "ra": v["ra"], "dec": v["dec"], "g": round(v["g"], 3),
            "mag": v["mag"], "n": v["n"], "scatter": v["scatter"],
            "expected": round(float(exp[k]), 4), "ratio": round(float(ratio[k]), 2),
            "amplitude": v.get("amplitude", 0.0), "ruwe": v.get("ruwe"),
            "gaia_variable": v.get("variable"),
        })
    out.sort(key=lambda z: -z["ratio"])
    return out[:50]


def find_transits(data: dict, cat: dict) -> list[dict]:
    stars = cat.get("stars", {})
    out = []
    for sid, v in stars.items():
        if not v.get("gaia") or v.get("n", 0) < 20 or v.get("g") is None:
            continue
        # bright stars sit near saturation in the 20 s subs: their "dips" are
        # non-linearity, not transits
        if not (9.5 <= v["g"] <= 14.0):
            continue
        if v.get("scatter", 0) > 0.08:
            continue
        t, m, e = data["pts"].get(v["idx"], ([], [], []))
        if len(t) < 20:
            continue
        t, m, e = np.array(t), np.array(m), np.array(e)
        o = np.argsort(t); t, m, e = t[o], m[o], e[o]
        med = float(np.median(m))
        sig = max(float(C.robust_sigma(m)), float(np.median(e)), 1e-4)
        hi = m > med + 3.0 * sig
        if hi.sum() < 3:
            continue
        idx = np.nonzero(hi)[0]
        runs = []
        cur = [idx[0]]
        for j in idx[1:]:
            if t[j] - t[cur[-1]] < 0.02:
                cur.append(j)
            else:
                runs.append(cur); cur = [j]
        runs.append(cur)
        best = None
        for run in runs:
            if len(run) < 3:
                continue
            t0, t1 = t[run[0]], t[run[-1]]
            dur = (t1 - t0) * 24.0
            if not (0.05 <= dur <= 8.0):
                continue
            depth = float(np.median(m[run]) - med)          # positive = fainter
            # a planetary transit is 0.3-8%; 0.3 mag means saturation or a cloud
            if not (0.003 <= depth <= 0.08):
                continue
            if depth < 3.0 * sig:
                continue
            before = np.sum((t < t0) & (t > t0 - 0.25))
            after = np.sum((t > t1) & (t < t1 + 0.25))
            if before < 2 or after < 2:
                continue
            signif = depth / max(sig / np.sqrt(len(run)), 1e-5)
            if signif < 4.5:
                continue
            cand = {
                "id": sid, "ra": v["ra"], "dec": v["dec"], "g": round(v["g"], 3),
                "mag": v["mag"], "n": v["n"], "scatter": v["scatter"],
                "depth_mag": round(depth, 4),
                "depth_pct": round(100 * (1 - 10 ** (-depth / 2.5)), 3),
                "duration_h": round(dur, 2), "n_in": len(run), "significance": round(signif, 2),
                "start_mjd": round(float(t0), 5),
            }
            if best is None or cand["significance"] > best["significance"]:
                best = cand
        if best:
            out.append(best)
    # a weather event is shared by many stars; a transit is not. Drop any
    # start time claimed by more than two candidates.
    starts = {}
    for z in out:
        k = round(z["start_mjd"] * 100)          # 0.01 d bins
        starts.setdefault(k, []).append(z)
    out = [z for z in out if len(starts[round(z["start_mjd"] * 100)]) <= 2]
    out.sort(key=lambda z: -z["significance"])
    return out[:20]


def find_new_sources(data: dict, cat: dict) -> list[dict]:
    ex = [x for x in data["extras"] if x.get("in_field", True)]
    # only a faint, compact, transient detection can be a new source. Bright
    # detections in these subs are saturated stars and their ghosts.
    ex = [x for x in ex if 11.0 <= x["mag"] <= 15.5 and 1.2 <= x["fwhm"] <= 2.8]
    if not ex:
        return []
    ra = np.array([x["ra"] for x in ex])
    dec = np.array([x["dec"] for x in ex])
    xy = _xy_arcsec(ra, dec, data["ra0"], data["dec0"])
    lab = _cluster(xy, 6.0)
    gaia = C.read_json(C.DATA / f"gaia_{data.get('target', 'm31')}.json") or {"sources": []}
    gra = np.array([z["ra"] for z in gaia["sources"]], float)
    gde = np.array([z["dec"] for z in gaia["sources"]], float)
    gg = np.array([z["g"] for z in gaia["sources"]], float)
    gxy = _xy_arcsec(gra, gde, data["ra0"], data["dec0"])
    gtree = cKDTree(gxy)
    n_total = max(len(data["subs"]), 1)
    n_nights_total = len({s.get("night") for s in data["subs"]})
    out = []
    for L in set(lab.tolist()):
        j = np.nonzero(lab == L)[0]
        if len(j) < 4 or len(j) > 150:
            continue
        nights = {ex[k]["night"] for k in j}
        if len(nights) < 2 or len(nights) >= n_nights_total:
            continue
        mags = np.array([ex[k]["mag"] for k in j])
        fw = np.array([ex[k]["fwhm"] for k in j])
        if np.median(fw) < 1.2 or np.median(fw) > 2.8:
            continue
        if C.robust_sigma(mags) > 0.30:
            continue
        gd, gi = gtree.query(xy[j].mean(0))
        # a bright Gaia star within 15" explains a ghost/diffraction spike; a
        # Gaia star at the exact position means it is not a new source
        if (gd < 15.0 and gg[gi] < 13.0) or ((gd < 6.0) and gg[gi] < 15.0):
            continue
        # a persistent source in every night is a catalogue star the master
        # happened to miss, not a new event
        if len(nights) > 4:
            continue
        ra_m, de_m = float(np.median(ra[j])), float(np.median(dec[j]))
        out.append({
            "id": f"NEW-{L}", "ra": round(ra_m, 6), "dec": round(de_m, 6),
            "n_subs": int(len(j)), "n_nights": int(len(nights)),
            "nights_list": sorted(nights),
            "subs_list": sorted({ex[k]["sub"] for k in j})[:300],
            "mag": round(float(np.median(mags)), 3),
            "scatter": round(float(C.robust_sigma(mags)), 3),
            "fwhm": round(float(np.median(fw)), 2),
            "first_night": min(nights), "last_night": max(nights),
            "first_mjd": round(float(min(t[k] for k in j)), 5),
            "last_mjd": round(float(max(t[k] for k in j)), 5),
            "nearest_gaia_sep": round(float(gd), 2),
            "nearest_gaia_g": (round(float(gg[gi]), 2) if np.isfinite(gg[gi]) else None),
        })
    out.sort(key=lambda z: (-z["n_nights"], -z["n_subs"]))
    return out[:30]


def find_movers(data: dict) -> list[dict]:
    ex = [x for x in data["extras"]
          if x.get("in_field", True) and 11.5 <= x["mag"] <= 15.5 and 1.2 <= x["fwhm"] <= 3.0]
    if len(ex) < 8:
        return []
    ra = np.array([x["ra"] for x in ex])
    dec = np.array([x["dec"] for x in ex])
    xy = _xy_arcsec(ra, dec, data["ra0"], data["dec0"])
    gaia = C.read_json(C.DATA / f"gaia_{data.get('target', 'm31')}.json") or {"sources": []}
    if gaia.get("sources"):
        gra = np.array([z["ra"] for z in gaia["sources"]], float)
        gde = np.array([z["dec"] for z in gaia["sources"]], float)
        gg = np.array([z["g"] for z in gaia["sources"]], float)
        gtree = cKDTree(_xy_arcsec(gra, gde, data["ra0"], data["dec0"]))
        gd, gi = gtree.query(xy)
        keep = ~((gd < 15.0) & (gg[gi] < 12.0))
        ex = [x for k, x in enumerate(ex) if keep[k]]
        ra, dec, xy = ra[keep], dec[keep], xy[keep]
    if len(ex) < 8:
        return []
    t = np.array([x["mjd"] for x in ex])
    uf = UnionFind(len(ex))
    order = np.argsort(t)
    # connect detections in consecutive subs within 4 arcsec
    by_sub = defaultdict(list)
    for k in order:
        by_sub[ex[k]["sub"]].append(k)
    subs_order = sorted(by_sub, key=lambda s: min(t[k] for k in by_sub[s]))
    for a, b in zip(subs_order[:-1], subs_order[1:]):
        ia, ib = by_sub[a], by_sub[b]
        ta = np.median(t[ia]); tb = np.median(t[ib])
        if not (0 < (tb - ta) < 180.0 / 86400.0):
            continue
        tree = cKDTree(xy[ib])
        for k in ia:
            for j in tree.query_ball_point(xy[k], 4.0):
                uf.union(k, ib[j])
    labels = np.array([uf.find(i) for i in range(len(ex))])
    out = []
    for L in set(labels.tolist()):
        j = np.nonzero(labels == L)[0]
        if len(j) < 4:
            continue
        tt = t[j] - t[j].min()
        span_min = float(tt.max() * 24 * 60)
        if span_min < 1.5:
            continue
        x, y = xy[j, 0], xy[j, 1]
        px = np.polyfit(tt, x, 1)
        py = np.polyfit(tt, y, 1)
        rx = x - np.polyval(px, tt); ry = y - np.polyval(py, tt)
        resid = float(np.sqrt(np.mean(rx * rx + ry * ry)))
        disp = float(np.hypot(x.max() - x.min(), y.max() - y.min()))
        if disp < 4.0 or resid > 2.5:
            continue
        vx, vy = px[0] * 86400.0, py[0] * 86400.0        # arcsec/day
        vel_min = float(np.hypot(vx, vy) / 1440.0)        # arcsec/min
        if not (0.02 <= vel_min <= 60.0):
            continue
        fw = np.median([ex[k]["fwhm"] for k in j])
        mag = np.median([ex[k]["mag"] for k in j])
        if fw > 3.2 or mag > 15.5:
            continue
        mid = j[np.argmin(np.abs(tt - tt.max() / 2))]
        nights_m = sorted({ex[k]["night"] for k in j})
        out.append({
            "id": f"MOV-{L}", "ra": round(float(ra[mid]), 6), "dec": round(float(dec[mid]), 6),
            "n": int(len(j)), "span_min": round(span_min, 1),
            "n_nights": len(nights_m), "nights_list": nights_m,
            "subs_list": sorted({ex[k]["sub"] for k in j})[:300],
            "first_mjd": round(float(t[j].min()), 5),
            "last_mjd": round(float(t[j].max()), 5),
            "displacement_arcsec": round(disp, 1),
            "velocity_arcsec_min": round(vel_min, 3),
            "pa_deg": round(float(np.degrees(np.arctan2(vy, vx)) % 180.0), 1),
            "residual_arcsec": round(resid, 2),
            "mag": round(float(mag), 2), "fwhm": round(float(fw), 2),
        })
    out.sort(key=lambda z: -z["n"])
    return out[:20]


def comparison_stars(cat: dict, tagged: set[str]) -> list[str]:
    cand = [(sid, v) for sid, v in cat.get("stars", {}).items()
            if v.get("gaia") and v.get("g") is not None and v.get("n", 0) >= 20
            and 9.0 <= v["g"] <= 11.0 and np.isfinite(v.get("scatter", np.nan))
            and sid not in tagged]
    cand.sort(key=lambda z: z[1]["scatter"])
    # spread the 20 over the quiet half of the brightness range
    quiet = cand[:max(20, len(cand) // 2)]
    if len(quiet) <= 20:
        return [sid for sid, _ in quiet]
    idx = np.linspace(0, len(quiet) - 1, 20).astype(int)
    return [quiet[i][0] for i in idx]


def build(target: str) -> dict:
    """Find tags, vet every one, write tags_ and lightcurves_ JSON."""
    cat = C.read_json(C.DATA / f"catalogue_{target}.json")
    if not cat:
        raise FileNotFoundError(f"no catalogue for {target}; run catalogue.py first")
    data = load_all(target)
    print(f"loaded {len(data['subs'])} subs, {len(data['extras'])} extra detections", flush=True)
    variables = find_variables(cat)
    print(f"variables: {len(variables)}", flush=True)
    transits = find_transits(data, cat)
    print(f"transit candidates: {len(transits)}", flush=True)
    news = find_new_sources(data, cat)
    print(f"new sources: {len(news)}", flush=True)
    movers = find_movers(data)
    print(f"movers: {len(movers)}", flush=True)
    counts = {"variable": len(variables), "mover": len(movers),
              "new_source": len(news), "transit_candidate": len(transits)}
    tags = {
        "target": cat.get("target"), "id": target,
        "generated_utc": C.Time.now().isot,
        "counts": counts,
        "tags": {"variable": variables, "mover": movers,
                 "new_source": news, "transit_candidate": transits},
    }
    # Candidate vetting: every tag gets flags and a credible boolean. A tag is
    # credible only with no flags. See vet.py and docs/SCIENCE_SECTION.md.
    from tools.science.vet import vet_tags
    tags = vet_tags(target, tags, cat)
    C.write_json(C.DATA / f"tags_{target}.json", tags)

    tagged = {v["id"] for v in variables} | {v["id"] for v in transits}
    comp = comparison_stars(cat, tagged)
    lc = {"target": cat.get("target"), "id": target, "generated_utc": C.Time.now().isot,
          "stars": {}}
    for sid in list(tagged) + comp:
        v = cat["stars"].get(sid)
        if not v:
            continue
        t, m, e = data["pts"].get(v["idx"], ([], [], []))
        if not t:
            continue
        pts = [[round(float(t[k]), 5), round(float(m[k]), 4), round(float(e[k]), 4)]
               for k in range(len(t))]
        tag = ("variable" if sid in {z["id"] for z in variables}
               else "transit candidate" if sid in {z["id"] for z in transits}
               else "comparison")
        lc["stars"][sid] = {"ra": v["ra"], "dec": v["dec"], "g": v["g"],
                            "mag": v["mag"], "scatter": v["scatter"], "tag": tag,
                            "points": pts}
    C.write_json(C.DATA / f"lightcurves_{target}.json", lc)
    print(f"light curves: {len(lc['stars'])} stars -> lightcurves_{target}.json", flush=True)
    return tags


def main() -> int:
    ap = argparse.ArgumentParser(description="Tag variables, movers, new sources and transits; write light curves.")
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
