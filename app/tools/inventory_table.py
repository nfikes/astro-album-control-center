#!/usr/bin/env python3
"""The Collection -> Inventory table (owner 2026-12-11: "make a new button on collection called inventory ... opens a
full screen just like the planner ... SNR, sub count, filter proportions, full time, frame overlap, etc ... which ones
have reached a certain benchmark").

One row per pipeline target, from files the app already keeps:

  in the master   subs, hours and the IRCUT / LP split the production master HOLDS (data/filter_inventory.json
                  "production", from the master's own manifest -- owner 2026-09-15: integration credit is what the
                  stack kept, never a sub count)
  captured        every filter's subs and hours on disk ("captured")
  not stacked     owner 2026-12-11: "the subs are meant for it but were never added to its original named photo" --
                  the subs the staging step (tools/stage_subs.plan) assigns to THIS photo that its master does not
                  hold. Subs of its folder that another photo claims (M 17's 09-08/09 nights are the Eagle + Omega
                  field, NGC 6605's photo) are listed as "elsewhere", other pointings and rejected subs apart.
  SNR             the subject SNR measured on the master, the goal (data/integration_needs.json) and the hours to it
  frame overlap   from the master's registration (siril/<id>/output/<id>_master.reg.json): each sub's transform onto
                  the pin gives the share of the stacked frame it covers -- the median sub's share, and the share of
                  the stacked time taken in subs that cover >= 90% of the frame (alt-az rotation and drift cost both)
  benchmark       the tier and its hour goal (data/lifetime_targets.json: lifetime 100 h, interesting 5 h, small 1-2 h)
                  and whether the master has reached it

Writes data/inventory_table.json.  Runs in the deposit's data layer after integration_needs.py.

    python tools/inventory_table.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import os as _os_aw
import sys as _sys_aw
if _os_aw.path.join(str(ROOT), "tools") not in _sys_aw.path:
    _sys_aw.path.append(_os_aw.path.join(str(ROOT), "tools"))
from jsonfile import atomic_write_text  # noqa: E402 -- one crash-safe writer for data files (watertight 12-18)
sys.path[:0] = [str(ROOT / "pipeline"), str(ROOT / "tools")]
OUT = ROOT / "data" / "inventory_table.json"
FULL = 0.90


def _load(name: str) -> dict:
    p = ROOT / "data" / name
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _poly_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _clip(poly: np.ndarray, w: float, h: float) -> np.ndarray:
    """Sutherland-Hodgman: the polygon clipped to the frame [0,w] x [0,h]."""
    def cut(pts, inside, inter):
        out = []
        for i in range(len(pts)):
            a, b = pts[i - 1], pts[i]
            if inside(b):
                if not inside(a):
                    out.append(inter(a, b))
                out.append(b)
            elif inside(a):
                out.append(inter(a, b))
        return out

    def ix(a, b, x):
        t = (x - a[0]) / (b[0] - a[0])
        return (x, a[1] + t * (b[1] - a[1]))

    def iy(a, b, y):
        t = (y - a[1]) / (b[1] - a[1])
        return (a[0] + t * (b[0] - a[0]), y)

    pts = [tuple(p) for p in poly]
    for inside, inter in ((lambda p: p[0] >= 0, lambda a, b: ix(a, b, 0)),
                          (lambda p: p[0] <= w, lambda a, b: ix(a, b, w)),
                          (lambda p: p[1] >= 0, lambda a, b: iy(a, b, 0)),
                          (lambda p: p[1] <= h, lambda a, b: iy(a, b, h))):
        pts = cut(pts, inside, inter)
        if not pts:
            return np.zeros((0, 2))
    return np.array(pts, float)


def overlap(tid: str) -> dict | None:
    """Median share of the stacked frame each sub covers; share of the stacked time in subs covering >= 90%."""
    reg = ROOT / "siril" / tid / "output" / f"{tid}_master.reg.json"
    try:
        d = json.loads(reg.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    w, h = float(d.get("w") or 0), float(d.get("h") or 0)
    Hs = d.get("H") or {}
    if not (w > 0 and h > 0 and Hs):
        return None
    corners = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], float)
    share, secs = [], []
    for name, H in Hs.items():
        M = np.array(H, float).reshape(3, 3)
        p = corners @ M.T
        p = p[:, :2] / p[:, 2:3]
        share.append(_poly_area(_clip(p, w, h)) / (w * h) if len(p) else 0.0)
        try:                                                # "Light_M 31_20.0s_IRCUT_..." -> 20 s
            secs.append(float(name.split("_")[2].rstrip("s")))
        except (IndexError, ValueError):
            secs.append(1.0)
    share, secs = np.array(share), np.array(secs)
    return {"median_sub_share": round(float(np.median(share)), 3),
            "time_in_full_subs": round(float(secs[share >= FULL].sum() / max(secs.sum(), 1e-9)), 3),
            "subs": int(share.size)}


POINT_CACHE = ROOT / "siril" / "_inventory_pointings.json"   # git-ignored; display only, rebuilt on any miss


def _cached_reader(cache: dict):
    """stage_subs.read_pointings with each sub's header pointing kept by (size, mtime): the stash never changes in
    place, and a stale entry could only mislabel this table (the staging step itself reads every header)."""
    import stage_subs as SS
    orig = SS.read_pointings

    def read(files):
        keyed, miss = [], []
        for p in files:
            try:
                st = p.stat()
            except OSError:
                continue
            key = f"{p.parent.name}/{p.name}"
            c = cache.get(key)
            ok = bool(c) and c[0] == st.st_size and c[1] == st.st_mtime_ns
            keyed.append((p, key, ok))
            if not ok:
                miss.append(p)
        got = {g[0]: g for g in orig(miss)} if miss else {}
        out = []
        for p, key, ok in keyed:
            if ok:
                c = cache[key]
                out.append((p, c[2], c[3], c[4], c[5]))
            elif p in got:
                st = p.stat()
                g = got[p]
                cache[key] = [st.st_size, st.st_mtime_ns, g[1], g[2], g[3], g[4]]
                out.append(g)
        return out
    return read


def unstacked(tid: str, t, targets) -> dict:
    """What is meant for this photo and not in it (see the module docstring)."""
    import stage_subs as SS
    import sub_filter as SF
    import detect_cloud_frames as DC
    info = SS.plan(tid, t)
    if info.get("error"):
        return {"error": info["error"]}
    out_dir = ROOT / "siril" / tid / "output"
    meant = [p.name for p, _n, _e in info["chosen"]]
    held: set[str] = set()
    for name in (f"{tid}_cloud.json", f"{tid}_trails.json"):
        try:
            held |= set(json.loads((out_dir / name).read_text(encoding="utf-8")).get("rejected") or [])
        except (OSError, ValueError, AttributeError):
            pass
    held |= {p.name for p in DC.held_dir(ROOT / "siril" / tid / "subs").glob("*.fit*")}
    in_master = set(SF.manifest_names(out_dir / f"{tid}_master.subs.json"))
    estimated = bool(in_master) and not (in_master & set(meant)) and len(in_master) < 10   # merged masters
    todo = [n for n in meant if n not in held and (estimated or n not in in_master)]
    rejected = [n for n in meant if n in held and n not in in_master]
    folders = [t.usb_folder, *(getattr(t, "also_folders", ()) or ())]
    allnames = {p.name for fo in folders if (ROOT / "seestar_stash" / fo).is_dir()
                for p in (ROOT / "seestar_stash" / fo).glob("*.fit*")}
    others = [p.name for p, _n, _e in info["other_groups"]]
    yielded = sorted(allnames - set(meant) - set(others))

    def sum_h(names):
        return round(sum(SF.exposure_seconds(n) for n in names) / 3600, 2)

    ns = {"subs": len(todo), "hours": sum_h(todo), "filters": SF.breakdown_names(todo), "_names": todo,
          "rejected": {"subs": len(rejected), "hours": sum_h(rejected)},
          "other_pointings": {"subs": len(others), "hours": sum_h(others)}, "elsewhere": []}
    if estimated:                                             # the manifest names merged masters, not subs
        ns["estimated"] = True
    if yielded and info.get("owned_by"):
        o = targets.get(info["owned_by"])
        ns["elsewhere"].append({"id": info["owned_by"], "name": o.obj_name if o else info["owned_by"],
                                "subs": len(yielded), "hours": sum_h(yielded)})
    return ns


# ── the row's detail (owner 2026-12-11: "Clicking an item in the inventory should expand a preview image below that
# row containing more information like SNR dynamic range, noise level, frame rotation principal components (like how
# much are they aligned), sky quality level for the sub group, etc. ... also shows what data the APP uses to choose
# planned targets") ──────────────────────────────────────────────────────────────────────────────────────────────

def master_stats(tid: str, cache: dict) -> dict | None:
    """Background, sky noise, bright end and dynamic range of the production master (cached by size + mtime).
    Noise = MAD of neighbouring-pixel differences / sqrt 2 (a gradient does not count as noise); the bright end is
    the 99.99th percentile, so one saturated star does not set it; dynamic range = log2((bright - sky) / noise)."""
    p = ROOT / "siril" / tid / "output" / f"{tid}_master.fits"
    if not p.exists():
        return None
    st = p.stat()
    key = f"master/{tid}"
    c = cache.get(key)
    if c and c[0] == st.st_size and c[1] == st.st_mtime_ns:
        return c[2]
    from astropy.io import fits
    try:
        with fits.open(p, memmap=True) as h:
            a = np.asarray(h[0].data, dtype=np.float32)
    except Exception:                                         # noqa: BLE001
        return None
    lum = a[:, ::4, :].mean(axis=0) if a.ndim == 3 else a[::4, :]
    d = lum[:, 1:] - lum[:, :-1]
    ok = (lum[:, 1:] > 0) & (lum[:, :-1] > 0)
    v = lum[lum > 0]
    if v.size < 1000 or not ok.any():
        return None
    dd = d[ok]
    noise = float(1.4826 * np.median(np.abs(dd - np.median(dd))) / np.sqrt(2))
    bg = float(np.median(v))
    bright = float(np.percentile(v, 99.99))
    top = float(v.max())
    out = {"background": round(bg, 6), "noise": round(noise, 7), "bright": round(bright, 5), "max": round(top, 5),
           "clipped_frac": round(float(np.mean(v >= 0.98 * top)), 6),
           "dynamic_range_stops": round(float(np.log2(max(bright - bg, 1e-9) / max(noise, 1e-12))), 2),
           "snr_bright": round((bright - bg) / max(noise, 1e-12), 1)}
    cache[key] = [st.st_size, st.st_mtime_ns, out]
    return out


def rotation(tid: str) -> dict | None:
    """How the subs sit on the reference frame (siril/<id>/output/<id>_master.reg.json): each sub's rotation and
    where its frame centre lands. aligned = mean resultant length of the rotations (1 = all the same way); groups =
    runs of rotations with no gap over 8 deg (an alt-az mount's field turns through the night, a meridian or a
    re-framed night makes a second group); drift = principal components of the frame-centre scatter."""
    reg = ROOT / "siril" / tid / "output" / f"{tid}_master.reg.json"
    try:
        d = json.loads(reg.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    H, w, h = d.get("H") or {}, float(d.get("w") or 0), float(d.get("h") or 0)
    if len(H) < 3 or not w:
        return None
    import sub_filter as SF
    names = list(H)
    M = np.array([H[n] for n in names], dtype=np.float64)
    wt = np.array([max(SF.exposure_seconds(n), 1e-3) for n in names])
    th = np.arctan2(M[:, 3], M[:, 0])
    z = np.sum(wt * np.exp(1j * th)) / wt.sum()
    mean = float(np.angle(z))
    cen = (np.degrees(th - mean) + 180.0) % 360.0 - 180.0
    o = np.argsort(cen)
    cs, ws = cen[o], wt[o]
    cuts = np.where(np.diff(cs) > 8.0)[0]
    groups = []
    for seg_c, seg_w in zip(np.split(cs, cuts + 1), np.split(ws, cuts + 1)):
        share = float(seg_w.sum() / ws.sum())
        if share >= 0.03:
            groups.append({"deg": round(float((np.degrees(mean) + np.median(seg_c) + 180) % 360 - 180), 1),
                           "width_deg": round(float(seg_c.max() - seg_c.min()), 1), "share": round(share, 3)})
    x0, y0 = w / 2.0, h / 2.0
    den = M[:, 6] * x0 + M[:, 7] * y0 + M[:, 8]
    xs = (M[:, 0] * x0 + M[:, 1] * y0 + M[:, 2]) / den
    ys = (M[:, 3] * x0 + M[:, 4] * y0 + M[:, 5]) / den
    cov = np.cov(np.vstack([xs, ys]), aweights=wt)
    ev, evec = np.linalg.eigh(cov)
    major, minor = float(np.sqrt(max(ev[1], 0))), float(np.sqrt(max(ev[0], 0)))
    fw = d.get("wfwhm") or {}
    rd = d.get("round") or {}
    fv = np.array([fw[n] for n in names if n in fw], dtype=float)
    rv = np.array([rd[n] for n in names if n in rd], dtype=float)
    return {"subs": len(names), "aligned": round(float(abs(z)), 3),
            "spread_deg": round(float(np.percentile(cen, 95) - np.percentile(cen, 5)), 1),
            "groups": sorted(groups, key=lambda g: -g["share"])[:4],
            "drift_px": {"major": round(major, 1), "minor": round(minor, 1),
                         "axis_deg": round(float(np.degrees(np.arctan2(evec[1, 1], evec[0, 1]))), 1),
                         "major_frac_of_width": round(major / w, 3)},
            "fwhm_px": {"median": round(float(np.median(fv)), 2), "p90": round(float(np.percentile(fv, 90)), 2)}
            if fv.size else None,
            "roundness": round(float(np.median(rv)), 3) if rv.size else None,
            "_fwhm_by": {n: fw[n] for n in names if n in fw}}


def nights_and_sky(tid: str, ns_names: list[str], rot: dict | None) -> tuple[list, dict]:
    """Per night and filter: what the master holds and what is still to stack, with the cloud gate's sky readings
    (siril/<id>/output/<id>_cloud.json: median transparency, its p10/p90, sky brightness vs the target's darkest
    night, rejected subs) and the night's median star FWHM."""
    import sub_filter as SF
    out_dir = ROOT / "siril" / tid / "output"
    in_master = SF.manifest_names(out_dir / f"{tid}_master.subs.json")
    try:
        cloud = json.loads((out_dir / f"{tid}_cloud.json").read_text(encoding="utf-8")).get("nights") or {}
    except (OSError, ValueError, AttributeError):
        cloud = {}
    fwhm_by = (rot or {}).get("_fwhm_by") or {}
    rows: dict[tuple, dict] = {}
    for names, where in ((in_master, "master"), (ns_names, "to_stack")):
        for n in names:
            night = Path(n).stem.split("_")[-1][:8]
            filt = SF.filter_of(n) or "?"
            r = rows.setdefault((night, filt), {"night": night, "filter": filt, "master_subs": 0, "master_hours": 0.0,
                                                "to_stack_subs": 0, "to_stack_hours": 0.0, "_fw": []})
            r[f"{where}_subs"] += 1
            r[f"{where}_hours"] += SF.exposure_seconds(n) / 3600
            if n in fwhm_by:
                r["_fw"].append(fwhm_by[n])
    out = []
    for (night, filt), r in sorted(rows.items()):
        c = cloud.get(f"{night} {filt}") or {}
        r["master_hours"], r["to_stack_hours"] = round(r["master_hours"], 2), round(r["to_stack_hours"], 2)
        r["fwhm_px"] = round(float(np.median(r["_fw"])), 2) if r["_fw"] else None
        del r["_fw"]
        for k_out, k_in in (("transparency", "median_transparency"), ("p10", "p10"), ("p90", "p90"),
                            ("sky_vs_best", "sky_vs_best")):
            r[k_out] = round(float(c[k_in]), 3) if c.get(k_in) is not None else None
        r["rejected"] = c.get("rejected")
        out.append(r)
    meas = [r for r in out if r["transparency"] is not None and r["master_subs"]]
    if meas:
        wsum = sum(r["master_hours"] for r in meas) or 1.0
        tr = sum(r["transparency"] * r["master_hours"] for r in meas) / wsum
        sk = [r["sky_vs_best"] for r in meas if r["sky_vs_best"] is not None]
        best = max(meas, key=lambda r: r["transparency"])
        worst = min(meas, key=lambda r: r["transparency"])
        sky = {"transparency": round(tr, 3), "sky_vs_best_median": round(float(np.median(sk)), 3) if sk else None,
               "nights_measured": len(meas), "nights": len({r["night"] for r in out}),
               "best": f"{best['night']} {best['filter']}", "worst": f"{worst['night']} {worst['filter']}",
               "rejected": sum(int(r["rejected"] or 0) for r in meas)}
    else:
        sky = {"transparency": None, "nights_measured": 0, "nights": len({r["night"] for r in out})}
    return out, sky


def planner_inputs(nd: dict, goal_snr: float | None, m_hours: float, ns: dict | None) -> dict:
    """What the app's planner reads for this target (web/app.js needsMoreTime / the night plan): measured SNR and
    the hours behind it, the SNR goal, and SNR ~ sqrt(hours) -- the gain one more 4-hour night buys. The live
    parts (hours up tonight from the balcony, the size weight) are worked out by the app itself."""
    snr, hrs = nd.get("snr"), nd.get("hours")
    g = float(goal_snr or 24)
    out = {"snr": snr, "snr_hours": hrs, "goal_snr": g, "hours_to_goal": nd.get("hours_to_goal"),
           "at_goal": bool(snr and snr >= g), "subject_radius_px": nd.get("radius_px")}
    if snr and hrs:
        out["gain_4h"] = round(min(3.0, (((hrs + 4) / hrs) ** 0.5) - 1), 3)
        out["snr_after_4h"] = round(snr * ((hrs + 4) / hrs) ** 0.5, 1)
        out["need"] = round(max(0.0, 1 - snr / g), 3)
        if ns and ns.get("hours"):                            # stacking what is already shot, before shooting more
            out["snr_if_stacked"] = round(snr * ((hrs + ns["hours"]) / hrs) ** 0.5, 1)
    return out


def build() -> dict:
    import pipelines as P
    import stage_subs as SS
    try:
        cache = json.loads(POINT_CACHE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cache = {}
    SS.read_pointings = _cached_reader(cache)
    finv = _load("filter_inventory.json").get("targets", {})
    needs = _load("integration_needs.json")
    life = _load("lifetime_targets.json")
    goals = life.get("goals", {})
    rows = []
    for tid, t in sorted(P.TARGETS.items()):
        fi = finv.get(tid, {})
        prod = fi.get("production") or {}
        cap = (fi.get("captured") or {}).get("filters") or {}
        nd = (needs.get("targets") or {}).get(tid, {})
        g = goals.get(tid, {})
        m_hours = float(prod.get("hours") or 0.0) if prod.get("exists") else 0.0
        cap_hours = round(sum(float(v.get("hours") or 0) for v in cap.values()), 2)
        goal = g.get("goal_hours")
        rows.append({
            "id": tid, "name": t.obj_name, "class": t.preset,
            "tier": g.get("tier", ""), "goal_hours": goal,
            "master": {"subs": int(prod.get("subs") or 0) if prod.get("exists") else 0, "hours": round(m_hours, 2),
                       "filters": {f: {"subs": int(v.get("subs") or 0), "hours": round(float(v.get("hours") or 0), 2)}
                                   for f, v in (prod.get("filters") or {}).items()} if prod.get("exists") else {},
                       "source": prod.get("source", "")},
            "captured": {"hours": cap_hours,
                         "filters": {f: {"subs": int(v.get("subs") or 0), "hours": round(float(v.get("hours") or 0), 2)}
                                     for f, v in cap.items()},
                         "not_in_master_hours": round(max(0.0, cap_hours - m_hours), 2)},
            "snr": nd.get("snr"), "snr_measured": nd.get("measured"), "hours_to_snr_goal": nd.get("hours_to_goal"),
            "overlap": overlap(tid),
            "not_stacked": unstacked(tid, t, P.TARGETS),
            "detail": {"_tid": tid, "_nd": nd},
            "reached": bool(goal and m_hours >= float(goal)),
            "progress": round(min(1.0, m_hours / float(goal)), 4) if goal else None,
        })
    for gid, g in sorted(goals.items()):                      # benchmark targets not shot yet (the Heart, 12-11)
        if gid not in P.TARGETS:
            rows.append({"id": gid, "name": g.get("name", gid), "class": g.get("class", ""), "tier": g.get("tier", ""),
                         "goal_hours": g.get("goal_hours"), "master": {"subs": 0, "hours": 0.0, "filters": {}, "source": ""},
                         "captured": {"hours": 0.0, "filters": {}, "not_in_master_hours": 0.0}, "snr": None,
                         "snr_measured": None, "hours_to_snr_goal": None, "overlap": None, "reached": False,
                         "not_stacked": None,
                         "progress": 0.0 if g.get("goal_hours") else None, "not_shot": True})
    for r in rows:                                            # merged masters: meant hours minus what the master holds
        ns = r.get("not_stacked") or {}
        if ns.get("estimated"):
            ns["hours"] = round(max(0.0, ns["hours"] - r["master"]["hours"]), 2)
    for r in rows:                                            # the expanding row's detail
        det = r.get("detail")
        if not isinstance(det, dict):
            continue
        tid, nd = det.pop("_tid"), det.pop("_nd")
        ns = r.get("not_stacked") or {}
        rot = rotation(tid)
        nights, sky = nights_and_sky(tid, ns.get("_names") or [], rot)
        ms = master_stats(tid, cache)
        if rot:
            rot.pop("_fwhm_by", None)
        det.update({
            "dynamic_range_stops": (ms or {}).get("dynamic_range_stops"),
            "master": ms,
            "noise": {"subject_sigma": nd.get("noise"), "sky": nd.get("sky"), "signal": nd.get("signal"),
                      "noise_vs_sky": round(nd["noise"] / nd["sky"], 4) if nd.get("noise") and nd.get("sky") else None,
                      "sky_sigma_master": (ms or {}).get("noise")},
            "rotation": rot,
            "sky_quality": sky,
            "nights": nights,
            "planner": planner_inputs(nd, needs.get("goal_snr"), r["master"]["hours"], ns),
        })
    for r in rows:
        ns = r.get("not_stacked")
        if isinstance(ns, dict):
            ns.pop("_names", None)
    try:
        atomic_write_text(POINT_CACHE, json.dumps(cache, separators=(",", ":")), encoding="utf-8")
    except OSError:
        pass
    for r in rows:                                            # a registration from another stack is said, not hidden
        ov = r.get("overlap")
        if ov:
            ov["same_stack"] = ov["subs"] == r["master"]["subs"]
    return {"generated": time.strftime("%Y-%m-%d %H:%M"), "goal_snr": needs.get("goal_snr"),
            "tiers": life.get("tiers", {}), "full_share": FULL,
            "sources": {"master": "data/filter_inventory.json (production master manifest)",
                        "snr": "data/integration_needs.json", "goals": "data/lifetime_targets.json",
                        "overlap": "siril/<id>/output/<id>_master.reg.json"},
            "rows": rows}


def main() -> int:
    d = build()
    atomic_write_text(OUT, json.dumps(d, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    n = len(d["rows"])
    print(f"inventory: {n} targets, {sum(r['reached'] for r in d['rows'])} at their benchmark, "
          f"{sum(1 for r in d['rows'] if r['overlap'])} with frame overlap -> {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
