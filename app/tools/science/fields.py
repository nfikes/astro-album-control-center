"""Science on any sub, marked or not (owner 2026-12-16: "Make sure that the app when doing science will be able to do it
on unmarked subs").

The album's Science registers each sub to its target's solved master, so a night shot for something that is not an album
target (WASP-93 b's transit, 12-16) had no way in. Here no master is needed: the Deposit's sky-dome step has already
plate-solved every sub against Gaia (data/.raw_sky/subs.sqlite, the cubic `co` from the tangent plane to binned pixels).

For every known transiting host (data/science/known_transits.json) that falls inside a sub, each night is measured:
the host and up to COMP_MAX isolated comparison stars of similar brightness (Gaia, tools/raw_sky_cat.py), with the
album's aperture photometry (common.measure_positions); comparison stars that wander are dropped from the ensemble.
Written per host and night: data/science/fields/<host>/<night>_<filter>.json (+ .png): the relative flux of every sub,
the predicted ingress / mid / egress, the measured dip against the published depth, and the gaps where the telescope
dropped frames. data/science/fields/index.json lists them all.

PRIVACY: the site keys in a sub's header are never read out of memory, printed or written; no airmass is computed.

    python tools/science/fields.py [--host "WASP-93"] [--night 2026-12-16] [--force]
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import raw_sky as R  # noqa: E402
import raw_sky_cat as CAT  # noqa: E402
from tools.science import common as C  # noqa: E402
from tools.science import known_transits as KT  # noqa: E402

OUT = C.DATA / "fields"
MARGIN = 30            # binned px kept clear of the frame edge (the aperture's sky ring reaches 10 px)
FRAME_R = 1.4          # deg: a frame centre farther than this from a host cannot hold it (1.30 x 2.30 deg frame)
MIN_SUBS = 10          # a night with fewer subs on a host is not a light curve
COMP_MAX = 25
COMP_BRIGHT, COMP_FAINT = 1.5, 1.2     # comparison stars from host - 1.5 mag to host + 1.2 mag
ISOLATE_ARCSEC, ISOLATE_DMAG = 25.0, 2.5
BIN_MIN = 5.0          # the binned light curve
MIN_TRANS = 0.5       # subs whose comparison stars kept under half their usual light (cloud) are left out
EDGE_MIN = 10.0        # minutes inside ingress / egress left out of "in transit" and "out of transit"


def sky2pix(co: np.ndarray, ra0: float, dec0: float, ra, dec):
    """Degrees -> the dome's binned pixel (x along the 1080 side, y along the 1920 side): its cubic, forwards."""
    a, d = np.radians(np.asarray(ra, float)), np.radians(np.asarray(dec, float))
    a0, d0 = math.radians(ra0), math.radians(dec0)
    cosc = math.sin(d0) * np.sin(d) + math.cos(d0) * np.cos(d) * np.cos(a - a0)
    xi = np.degrees(np.cos(d) * np.sin(a - a0) / cosc)
    eta = np.degrees((math.cos(d0) * np.sin(d) - math.sin(d0) * np.cos(d) * np.cos(a - a0)) / cosc)
    p = co[0] + np.stack([xi, eta], -1) @ co[1:3] + R.poly(xi, eta)[..., 3:] @ co[3:]
    return p[..., 0], p[..., 1]


def inside(x, y) -> np.ndarray:
    return (x > MARGIN) & (x < R.W2 - MARGIN) & (y > MARGIN) & (y < R.H2 - MARGIN)


def planets() -> list[dict]:
    d = C.read_json(C.DATA / "known_transits.json") or {}
    return [p for p in d.get("planets", []) if p.get("ra") is not None and p.get("dec") is not None]


def sub_jd(rec: dict) -> float:
    """Mid-exposure, Julian date (UTC)."""
    return float(C.Time(str(rec["time"]), scale="utc").jd) + float(rec.get("exp") or 0) / 2 / 86400


def visits(recs: dict, pls: list[dict]) -> dict:
    """(host, night, filter) -> [(path, rec)] for every sub whose frame holds the host clear of the edge."""
    paths = [p for p in recs if Path(p).name.startswith("Light_") and recs[p].get("co") is not None]
    if not paths:
        return {}
    ra0 = np.radians([recs[p]["ra0"] for p in paths])
    de0 = np.radians([recs[p]["dec0"] for p in paths])
    out = defaultdict(list)
    for pl in pls:
        a, d = math.radians(pl["ra"]), math.radians(pl["dec"])
        cosd = np.sin(de0) * math.sin(d) + np.cos(de0) * math.cos(d) * np.cos(ra0 - a)
        for i in np.flatnonzero(cosd > math.cos(math.radians(FRAME_R))):
            r = recs[paths[i]]
            x, y = sky2pix(np.asarray(r["co"]), r["ra0"], r["dec0"], pl["ra"], pl["dec"])
            if inside(np.atleast_1d(x), np.atleast_1d(y))[0]:
                out[(pl["hostname"], R._night(Path(paths[i]).name), r.get("filter") or "?")].append((paths[i], r))
    return {k: sorted(v, key=lambda t: t[1]["time"]) for k, v in out.items() if len(v) >= MIN_SUBS}


def comparisons(pl: dict, ref: dict) -> dict:
    """Isolated Gaia stars of the host's brightness inside the middle sub, nearest in magnitude first."""
    m0 = float(pl.get("sy_gaiamag") or pl.get("mag") or 12)
    cat = CAT.cone(pl["ra"], pl["dec"], FRAME_R, m0 + COMP_FAINT + ISOLATE_DMAG)
    ra, dec, mag = cat["ra"], cat["dec"], cat["mag"]
    v = np.stack([np.cos(np.radians(dec)) * np.cos(np.radians(ra)), np.cos(np.radians(dec)) * np.sin(np.radians(ra)),
                  np.sin(np.radians(dec))], -1)
    from scipy.spatial import cKDTree
    tree = cKDTree(v)
    host_v = np.array([math.cos(math.radians(pl["dec"])) * math.cos(math.radians(pl["ra"])),
                       math.cos(math.radians(pl["dec"])) * math.sin(math.radians(pl["ra"])), math.sin(math.radians(pl["dec"]))])
    sep = np.degrees(np.arccos(np.clip(v @ host_v, -1, 1))) * 3600
    x, y = sky2pix(np.asarray(ref["co"]), ref["ra0"], ref["dec0"], ra, dec)
    ok = (mag >= m0 - COMP_BRIGHT) & (mag <= m0 + COMP_FAINT) & (sep > 60) & inside(x, y)
    rad = 2 * math.sin(math.radians(ISOLATE_ARCSEC / 3600) / 2)
    for i in np.flatnonzero(ok):
        near = [j for j in tree.query_ball_point(v[i], rad) if j != i]
        if any(mag[j] < mag[i] + ISOLATE_DMAG for j in near):
            ok[i] = False
    k = np.flatnonzero(ok)
    k = k[np.argsort(np.abs(mag[k] - m0))][:COMP_MAX]
    return {"ra": ra[k], "dec": dec[k], "mag": mag[k], "host_mag": m0}


# fields-5 (2026-12-17): published mid-times are BJD_TDB, now turned into UTC by known_transits.predict (WASP-93: +4.9
# min); a night measured by an older code is measured again on the next run, so the windows follow the fix.
CODE = "fields-5"
RADII = (2.0, 2.5, 3.0, 4.0, 5.0, 6.0)   # binned px; the night keeps the one with the quietest out-of-transit curve
PSF = len(RADII)                   # the last column: each star weighted by the frame's own star shape (Naylor 1998)
ANNULUS = (11.0, 16.0)
SUPER = 5                          # each pixel cut 5 x 5 for the aperture's edge


def apertures(g: np.ndarray, x: np.ndarray, y: np.ndarray, fwhm: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Flux [n, len(RADII)] in exact sub-pixel circles at (x, y), less the annulus median; and the annulus spread.

    The album's Science sums whole pixels inside r = 3 around the nearest pixel: with stars 2.5-3.5 px wide, half a pixel
    of offset moves 3-6 % of the light in or out. Measured on WASP-35, 12-07: 4.9 % scatter per sub, at 30,000 ADU."""
    h = int(math.ceil(ANNULUS[1])) + 1
    xi = np.clip(np.rint(x).astype(int), h, g.shape[1] - h - 1)
    yi = np.clip(np.rint(y).astype(int), h, g.shape[0] - h - 1)
    off = np.arange(-h, h + 1)
    p = g[yi[:, None, None] + off[None, :, None], xi[:, None, None] + off[None, None, :]]
    dx, dy = (x - xi)[:, None, None], (y - yi)[:, None, None]
    u = (np.arange(SUPER) + 0.5) / SUPER - 0.5
    gx = (off[None, None, :, None, None] + u[None, None, None, None, :]) - dx[..., None, None]
    gy = (off[None, :, None, None, None] + u[None, None, None, :, None]) - dy[..., None, None]
    d2 = gx * gx + gy * gy
    rc = np.hypot(off[None, None, :] - dx, off[None, :, None] - dy)
    ring = (rc >= ANNULUS[0]) & (rc <= ANNULUS[1])
    bg = np.array([np.median(p[k][ring[k]]) for k in range(len(x))])
    sd = np.array([1.4826 * np.median(np.abs(p[k][ring[k]] - bg[k])) for k in range(len(x))])
    out = np.empty((len(x), len(RADII) + 1))
    for j, r in enumerate(RADII):
        w = (d2 <= r * r).mean((-1, -2))
        out[:, j] = (w * p).sum((1, 2)) - bg * w.sum((1, 2))
    # sky-limited stars: a whole-pixel sum adds the sky of every pixel at full weight, the star's own shape does not
    s2 = 2 * (max(fwhm, 1.5) / 2.3548) ** 2
    P = (np.exp(-d2 / s2).mean((-1, -2)) / (np.pi * s2)) * (rc <= 2.5 * max(fwhm, 1.5))
    out[:, PSF] = (P * (p - bg[:, None, None])).sum((1, 2)) / np.maximum((P * P).sum((1, 2)), 1e-12)
    return out, sd


def photometry(subs: list, pl: dict, comp: dict) -> dict:
    """Aperture photometry of the host (row 0) and the comparison stars in every sub, at every radius in RADII."""
    import cv2
    ap = C.Aperture()
    ras = np.concatenate([[pl["ra"]], comp["ra"]])
    decs = np.concatenate([[pl["dec"]], comp["dec"]])
    rows = []
    for i, (path, r) in enumerate(subs, 1):
        try:
            h, raw = R.read(path)
        except (OSError, ValueError) as e:
            rows.append({"path": path, "ok": False, "why": f"{type(e).__name__}"})
            continue
        d = raw.astype(np.float32)
        g = d[0::2, 0::2] + d[1::2, 1::2]
        hp = cv2.GaussianBlur(g - cv2.blur(g, (61, 61)), (0, 0), 1.0)
        sig = float(1.4826 * np.median(np.abs(hp - np.median(hp))))
        x, y = sky2pix(np.asarray(r["co"]), r["ra0"], r["dec0"], ras, decs)
        res = C.measure_positions(g, hp, d, sig, x, y, float(h.get("GAIN") or 200.0), ap, refine=True)
        # the solve is good to ~0.3 px; one common shift from the stars' own centroids takes out what is left
        sx, sy = res["x"][1:] - x[1:], res["y"][1:] - y[1:]
        k = np.hypot(sx, sy) < 1.5
        if k.sum() >= 3:
            x, y = x + np.median(sx[k]), y + np.median(sy[k])
        inside_ok = inside(x, y)
        fw = float(np.nanmedian(res["fwhm"][1:])) if np.isfinite(res["fwhm"][1:]).any() else 3.0
        flux, sd = apertures(g, x, y, fw)
        area = np.pi * np.square(list(RADII) + [fw])[None, :]
        err = np.sqrt(np.maximum(flux, 0) + area * sd[:, None] ** 2 * (1 + area / (np.pi * (ANNULUS[1] ** 2 - ANNULUS[0] ** 2))))
        rows.append({"path": path, "ok": True, "jd": sub_jd(r), "flux": flux, "err": err,
                     "sat": res["sat"], "inside": inside_ok, "fwhm": float(np.nanmedian(res["fwhm"]))})
        if i % 25 == 0 or i == len(subs):
            print(f"@@WL {100 * i / len(subs):.0f} {pl['hostname']}: sub {i}/{len(subs)}", flush=True)
        del h
    return {"rows": rows}


def predicted(pl: dict, jd0: float, jd1: float) -> list[dict]:
    t = lambda jd: C.Time(jd, format="jd", scale="utc")      # noqa: E731
    out = []
    for w in KT.predict(pl, t(jd0).datetime, t(jd1).datetime):
        out.append({k: w[k] for k in ("ingress_jd", "mid_jd", "egress_jd")} | {"unc_min": round(float(w.get("uncertainty_min") or 0), 1)})
    return out


def ensemble(F: np.ndarray, E: np.ndarray, ok: np.ndarray, base: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Host over the sum of its comparison stars, normalised out of transit; comparison stars that wander dropped."""
    use = list(range(1, F.shape[1]))
    for _ in range(4):
        tot = F[:, use].sum(1)
        scat = []
        for j in use:
            q = F[:, j] / (tot - F[:, j])
            q = q[ok] / np.nanmedian(q[ok])
            scat.append(1.4826 * np.nanmedian(np.abs(q - 1)))
        scat = np.array(scat)
        keep = scat < 3 * np.nanmedian(scat)
        if keep.all() or keep.sum() < 3:
            break
        use = [j for j, k in zip(use, keep) if k]
    # a sub missing one comparison star (an edge, a satellite) keeps the others, scaled by their usual share
    Fu, Eu = F[:, use], E[:, use]
    have = np.isfinite(Fu)
    share = np.nanmedian(Fu / np.nansum(Fu, 1, keepdims=True), 0)
    cover = (have * share[None, :]).sum(1)
    tot = np.where(cover >= 0.7, np.nansum(Fu, 1) / np.maximum(cover, 1e-9), np.nan)
    etot = np.sqrt(np.nansum(Eu ** 2, 1)) / np.maximum(cover, 1e-9)
    rel = F[:, 0] / tot
    norm = np.nanmedian(rel[ok & base]) if (ok & base).sum() >= 5 else np.nanmedian(rel[ok])
    rel = rel / norm
    err = np.abs(rel) * np.sqrt((E[:, 0] / F[:, 0]) ** 2 + (etot / tot) ** 2)
    return rel, err, use, tot / np.nanmedian(tot)


def light_curve(pl: dict, night: str, flt: str, subs: list) -> dict:
    ref = subs[len(subs) // 2][1]
    comp = comparisons(pl, ref)
    if len(comp["ra"]) < 3:
        return {"host": pl["hostname"], "night": night, "filter": flt, "n_subs": len(subs), "ok": False,
                "why": f"only {len(comp['ra'])} isolated comparison stars of its brightness in the frame"}
    rows = photometry(subs, pl, comp)["rows"]
    good = [r for r in rows if r["ok"]]
    jd = np.array([r["jd"] for r in good])
    FF = np.array([r["flux"] for r in good], float)            # [sub, star, radius]
    EE = np.array([r["err"] for r in good], float)
    bad = (np.array([r["sat"] | ~r["inside"] for r in good])[..., None] | ~np.isfinite(FF) | (FF <= 0))
    FF[bad], EE[bad] = np.nan, np.nan
    win = predicted(pl, jd.min() - 0.2, jd.max() + 0.2)
    e = EDGE_MIN / 1440
    intr, base = np.zeros(len(jd), bool), np.ones(len(jd), bool)
    for w in win:
        intr |= (jd > w["ingress_jd"] + e) & (jd < w["egress_jd"] - e)
        base &= (jd < w["ingress_jd"] - e) | (jd > w["egress_jd"] + e)
    best = None
    tried = {}
    for j, rad in enumerate(list(RADII) + ["psf"]):
        F, E = FF[..., j], EE[..., j]
        ok = np.isfinite(F[:, 0])
        colok = np.isfinite(F[:, 1:]).mean(0) >= 0.9
        if colok.sum() < 3 or ok.sum() < MIN_SUBS:
            continue
        F = np.concatenate([F[:, :1], F[:, 1:][:, colok]], 1)
        E = np.concatenate([E[:, :1], E[:, 1:][:, colok]], 1)
        rel, err, use, trans = ensemble(F, E, ok, base)
        # a sub through cloud that took half the comparison stars' light is not weighed in (decided before any depth was seen)
        ok = ok & np.isfinite(rel) & np.isfinite(err) & (trans >= MIN_TRANS)
        m = ok & (base if (ok & base).sum() >= MIN_SUBS else ~intr if (ok & ~intr).sum() >= MIN_SUBS else ok)
        sc = float(1.4826 * np.median(np.abs(rel[m] - np.median(rel[m])))) if m.sum() >= 5 else np.inf
        tried[str(rad)] = round(sc * 100, 3) if np.isfinite(sc) else None
        if best is None or sc < best[0]:
            best = (sc, rad, rel, err, ok, use, trans)
    if best is None:
        return {"host": pl["hostname"], "night": night, "filter": flt, "n_subs": len(subs), "ok": False,
                "why": "fewer than 3 comparison stars measured in 90 % of the subs"}
    _, rad, rel, err, ok, use, trans = best
    res = summarise(pl, night, flt, subs, good, jd, rel, err, ok, intr, base, win, len(use))
    res["cloudy_subs"] = int((np.isfinite(trans) & (trans < MIN_TRANS)).sum())
    for q, t in zip(res["points"], trans):
        q["trans"] = round(float(t), 3) if np.isfinite(t) else None
    res["aperture_px"], res["scatter_by_aperture_pct"] = rad, tried
    res["fwhm_px"] = round(float(np.nanmedian([r["fwhm"] for r in good])), 2)
    return res


def summarise(pl, night, flt, subs, good, jd, rel, err, ok, intr, base, win, n_comp) -> dict:
    dt = np.diff(np.sort(jd)) * 86400
    cad = float(np.median(dt)) if len(dt) else 0.0
    gaps = [{"from_jd": float(jd[i]), "to_jd": float(jd[i + 1]), "missing": int(round(s / cad)) - 1}
            for i, s in enumerate(dt) if cad and s > max(3 * cad, 60)]
    for g in gaps:
        g["at_edge"] = any(abs(g["from_jd"] - w[k]) * 1440 < 15 or abs(g["to_jd"] - w[k]) * 1440 < 15 or g["from_jd"] < w[k] < g["to_jd"]
                           for w in win for k in ("ingress_jd", "egress_jd"))
    depth = depth_err = beta = None
    if (ok & intr).sum() >= 5 and (ok & base).sum() >= 5:
        # a box with the published times: mean out minus mean in, 4-sigma clipped; the error from the scatter, widened by
        # how much more 5-minute bins scatter than the single subs promise (slow drifts: clouds, airmass, the flat)
        # each sub weighed by its own expected noise (1 / err^2), so a thin-cloud sub counts for less
        a, b = rel[ok & intr], rel[ok & base]
        wa, wb = 1 / err[ok & intr] ** 2, 1 / err[ok & base] ** 2
        for _ in range(3):
            s = 1.4826 * np.median(np.abs(np.r_[a - np.median(a), b - np.median(b)]))
            ka, kb = np.abs(a - np.median(a)) < 4 * s, np.abs(b - np.median(b)) < 4 * s
            a, b, wa, wb = a[ka], b[kb], wa[ka], wb[kb]
        ma, mb = float((wa * a).sum() / wa.sum()), float((wb * b).sum() / wb.sum())
        chi = math.sqrt(float(((wa * (a - ma) ** 2).sum() + (wb * (b - mb) ** 2).sum()) / max(len(a) + len(b) - 2, 1)))
        depth = float((mb - ma) / mb * 100)
        s = float(np.std(np.r_[a - ma, b - mb]))
        resid = np.where(intr, rel - ma, rel - mb)
        bins = [resid[ok & (jd >= t) & (jd < t + BIN_MIN / 1440)] for t in np.arange(jd.min(), jd.max(), BIN_MIN / 1440)]
        bins = [q for q in bins if len(q) >= 3]
        if len(bins) >= 6:
            n_bin = float(np.mean([len(q) for q in bins]))
            beta = max(1.0, float(np.std([q.mean() for q in bins])) / (s / math.sqrt(n_bin)))
        depth_err = float(math.sqrt(1 / wa.sum() + 1 / wb.sum()) * chi * (beta or 1.0) / mb * 100)
    scatter = float(1.4826 * np.nanmedian(np.abs(rel[ok & ~intr] - np.nanmedian(rel[ok & ~intr])))) if (ok & ~intr).sum() > 5 else None
    t0 = jd.min()
    edges = np.arange(t0, jd.max() + BIN_MIN / 1440, BIN_MIN / 1440)
    binned = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = ok & (jd >= lo) & (jd < hi)
        if m.sum() >= 3:
            binned.append({"jd": round(float(jd[m].mean()), 6), "rel": round(float(np.median(rel[m])), 5),
                           "err": round(float(1.2533 * np.std(rel[m]) / math.sqrt(m.sum())), 5), "n": int(m.sum())})
    return {"host": pl["hostname"], "planet": pl.get("pl_name"), "night": night, "filter": flt, "ok": True,
            "n_subs": len(subs), "n_measured": int(ok.sum()), "n_comparison": int(n_comp), "cadence_s": round(cad, 1),
            "scatter_pct": round(scatter * 100, 3) if scatter is not None else None,
            "predicted": win, "depth_published_pct": pl.get("depth_pct"),
            "depth_measured_pct": round(depth, 3) if depth is not None else None,
            "depth_err_pct": round(depth_err, 3) if depth_err is not None else None,
            "depth_sigma": round(depth / depth_err, 1) if depth_err else None, "red_noise_beta": round(beta, 2) if beta else None,
            "in_transit_subs": int((ok & intr).sum()), "baseline_subs": int((ok & base).sum()), "gaps": gaps,
            "points": [{"jd": round(float(j), 6), "rel": (round(float(v), 5) if np.isfinite(v) else None),
                        "err": (round(float(s), 5) if np.isfinite(s) else None)} for j, v, s in zip(jd, rel, err)],
            "binned": binned, "made": time.strftime("%Y-%m-%d %H:%M"), "code": CODE}


def clean(o):
    """JSON has no NaN: a value that could not be measured is null."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


def plot(res: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t0 = math.floor(res["points"][0]["jd"] - 0.5) + 0.5
    hrs = lambda jd: (jd - t0) * 24                          # noqa: E731
    fig, ax = plt.subplots(figsize=(10, 4.5), dpi=110)
    p = [q for q in res["points"] if q["rel"] is not None]
    ax.plot([hrs(q["jd"]) for q in p], [q["rel"] for q in p], ".", ms=3, color="#9aa4b1", label="each sub")
    ax.errorbar([hrs(b["jd"]) for b in res["binned"]], [b["rel"] for b in res["binned"]], [b["err"] for b in res["binned"]],
                fmt="o", ms=4, color="#e0a040", label=f"{BIN_MIN:.0f}-min bins")
    for w in res["predicted"]:
        ax.axvspan(hrs(w["ingress_jd"]), hrs(w["egress_jd"]), color="#4060a0", alpha=0.15, label="predicted transit")
        ax.axvline(hrs(w["mid_jd"]), color="#4060a0", lw=0.8)
    for g in res["gaps"]:
        ax.axvspan(hrs(g["from_jd"]), hrs(g["to_jd"]), color="#c04040", alpha=0.25)
    if res.get("depth_published_pct"):
        ax.axhline(1 - res["depth_published_pct"] / 100, color="#4060a0", ls="--", lw=0.8, label="published depth")
    lo = [q["rel"] for q in p]
    ax.set_ylim(np.percentile(lo, 1) - 0.01, np.percentile(lo, 99) + 0.01)
    ax.set_xlabel(f"hours after JD {t0:.1f} (UTC noon)")
    ax.set_ylabel("relative flux")
    dm = res.get("depth_measured_pct")
    ax.set_title(f"{res['planet'] or res['host']}  {res['night']}  {res['filter']}  ·  {res['n_measured']} subs, {res['n_comparison']} comparison stars"
                 + (f"  ·  dip {dm:.2f} ± {res['depth_err_pct']:.2f} % (published {res['depth_published_pct']:.2f} %)" if dm is not None else ""))
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--host")
    ap.add_argument("--night")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    pls = {p["hostname"]: p for p in planets()}
    if a.host:
        pls = {k: v for k, v in pls.items() if k.lower() == a.host.lower()}
    vis = visits(R.records(), list(pls.values()))
    if a.night:
        vis = {k: v for k, v in vis.items() if k[1] == a.night}
    print(f"{len(vis)} host-night(s) with >= {MIN_SUBS} subs", flush=True)
    index = C.read_json(OUT / "index.json") or {"results": {}}
    for (host, night, flt), subs in sorted(vis.items()):
        key = f"{host}/{night}_{flt}"
        p = OUT / host.replace(" ", "_") / f"{night}_{flt}.json"
        old = (C.read_json(p) or {}) if p.exists() else {}
        if old and not a.force and old.get("n_subs") == len(subs) and old.get("code") == CODE:
            continue
        t = time.time()
        try:
            res = clean(light_curve(pls[host], night, flt, subs))
        except Exception as e:  # noqa: BLE001 -- one host-night must never stop the rest
            res = {"host": host, "night": night, "filter": flt, "n_subs": len(subs), "ok": False, "why": f"{type(e).__name__}: {e}"}
        C.write_json(p, res)
        if res.get("ok"):
            plot(res, p.with_suffix(".png"))
        index["results"][key] = {k: res.get(k) for k in ("host", "planet", "night", "filter", "n_subs", "n_measured",
                                                        "depth_measured_pct", "depth_err_pct", "depth_sigma", "depth_published_pct",
                                                        "scatter_pct", "ok", "why")} | {
            "file": str(p.relative_to(ROOT)).replace("\\", "/"), "gaps": len(res.get("gaps") or []),
            "folders": sorted({Path(s[0]).parts[0] for s in subs}),
            "png": str(p.with_suffix(".png").relative_to(ROOT)).replace("\\", "/") if res.get("ok") else None}
        print(f"{key}: {res.get('n_measured', 0)}/{len(subs)} subs, scatter {res.get('scatter_pct')} %, dip {res.get('depth_measured_pct')} "
              f"+- {res.get('depth_err_pct')} % (published {res.get('depth_published_pct')}), {len(res.get('gaps', []))} gap(s), "
              f"{time.time() - t:.0f} s{'' if res.get('ok') else ' -- ' + str(res.get('why'))}", flush=True)
    index["made"] = time.strftime("%Y-%m-%d %H:%M")
    C.write_json(OUT / "index.json", index)
    return 0


if __name__ == "__main__":
    sys.exit(main())
