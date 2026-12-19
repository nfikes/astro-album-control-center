#!/usr/bin/env python3
"""Every pipeline step's measured readings, per photo, for the Pipelines view's scatter
plots across ALL photos (owner 2026-11-26: "for every single image in our system the
scatter plot of data and how the system for that step handles each one ... settings
for each step based on empirical readings").

One record per photo, data/step_readings/<id>.json:
  {"target", "made", "class", "two_x", "overrides": {node: [flags]},
   "nodes": {node: {reading: value}}, "subs": [per-sub rows for the Subs strip chart]}
and data/step_readings.json, every record together (what the app loads).

Stack-level readings come from the master and its records (any time); render-level ones
from the render's own files, so a render records them as it ends
(run_galaxy_protected.step_readings) and `--all` fills in what is on disk.

The same measurement for every image so a step's before and after compare:
  fine    pixel noise on the sky (spread of the image minus its 3 px median), 1:1 pixels
  mid     the 4-32 px band on the sky (difference of Gaussians), 1:1 pixels
  chroma  a*/b* high-frequency noise on the sky (display images only)
  sky, subject, gap   sky median, the subject's level (99th percentile of the star-free
          image inside its catalogue zone placed by the plate solve; the frame's central
          fifth without one) and the gap in sky-noise sigmas (= the subject SNR)

    python tools/step_readings.py --all       # every target (stack level + what is on disk)
    python tools/step_readings.py ngc253 m33
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "step_readings"
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "tools"))

FINISH = ("tone", "min_smooth", "blowout", "balance", "midband", "saturation", "carpet", "recombine",
          "starcolour")


# ----------------------------------------------------------------------------- measures
def _rgb(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, np.float32)
    if a.ndim == 3 and a.shape[0] in (1, 3):
        a = np.moveaxis(a, 0, -1)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, axis=2)
    return a


def read_fits(p: Path) -> np.ndarray:
    """FITS as H x W x 3 float32, picture orientation (FITS rows are bottom-up)."""
    return _rgb(fits.getdata(str(p)))[::-1]


def read_jpeg(p: Path) -> np.ndarray:
    im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    return im[..., ::-1].astype(np.float32) / 255.0


def _sky(lum: np.ndarray) -> np.ndarray:
    small = cv2.resize(lum, (max(lum.shape[1] // 8, 8), max(lum.shape[0] // 8, 8)), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(small, (0, 0), 3)
    m = (g <= np.percentile(g, 40)).astype(np.uint8)
    return cv2.resize(m, (lum.shape[1], lum.shape[0]), interpolation=cv2.INTER_NEAREST) > 0


def _spread(x: np.ndarray) -> float:
    """Spread of a residual: the standard deviation of its middle 96% (a median-based
    spread reads 8-bit JPEG noise as exactly one grey step, 1/255)."""
    x = x.ravel()
    if x.size < 16:
        return 0.0
    lo, hi = np.percentile(x, (2, 98))
    return float(np.std(x[(x >= lo) & (x <= hi)]))


def measure(img: np.ndarray, zone: np.ndarray | None = None, display: bool = False) -> dict:
    """The standard measures of one image (H x W x 3, picture orientation)."""
    lum = img.mean(axis=2).astype(np.float32)
    sky = _sky(lum)
    r = lum - cv2.medianBlur(lum, 3)
    fine = _spread(r[sky])
    band = cv2.GaussianBlur(lum, (0, 0), 2) - cv2.GaussianBlur(lum, (0, 0), 16)
    mid = _spread(band[sky])
    out = {"fine": fine, "mid": mid, "sky": float(np.median(lum[sky]))}
    clean = cv2.medianBlur(lum, 5)
    if zone is not None and zone.shape != lum.shape:
        zone = cv2.resize(zone.astype(np.uint8), (lum.shape[1], lum.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    if zone is None or not zone.any():
        h, w = lum.shape
        zone = np.zeros(lum.shape, bool)
        zone[int(h * 0.4):int(h * 0.6), int(w * 0.4):int(w * 0.6)] = True
    out["subject"] = float(np.percentile(clean[zone], 99))
    out["gap"] = (out["subject"] - out["sky"]) / max(fine, 1e-12)
    if display:
        lab = cv2.cvtColor(np.clip(img, 0, 1).astype(np.float32), cv2.COLOR_RGB2Lab)
        ch = []
        for c in (1, 2):
            d = lab[..., c] - cv2.medianBlur(lab[..., c], 5)
            ch.append(_spread(d[sky]))
        out["chroma"] = math.hypot(*ch)
        out["subject_chroma"] = float(np.median(np.hypot(lab[..., 1], lab[..., 2])[zone]))
    sm = np.median(img[sky].reshape(-1, 3), axis=0)
    g = float(sm[1]) if abs(float(sm[1])) > 1e-12 else 1e-12
    out["sky_r_g"], out["sky_b_g"] = float(sm[0]) / g, float(sm[2]) / g
    return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in out.items()}


def zone_of(tid: str, shape: tuple[int, int]) -> tuple[np.ndarray | None, dict]:
    """The subject's catalogue zone (x1, no margin) on a `shape` frame in picture
    orientation, placed by the plate solve; (None, {}) without a size or a solve."""
    import pipelines as P
    from astropy.wcs.utils import proj_plane_pixel_scales
    t = P.TARGETS.get(tid)
    if t is None:
        return None, {}
    size = P._dbe_body(t)
    if size is None:
        return None, {}
    maj_am, min_am, body = size
    H, W = shape
    m1 = ROOT / "siril" / tid / "output" / f"{tid}_master.fits"
    w, s = P._dbe_wcs(t, m1, (H, W), solve=False)
    if w is None:
        return None, {"catalogue_arcmin": maj_am}
    sc = float(np.mean(proj_plane_pixel_scales(w))) * 3600.0 / s
    x0, y0 = (float(v) for v in w.world_to_pixel_values(float(body["ra"]) * 15.0, float(body["dec"])))
    x0, y0 = (x0 + 0.5) * s - 0.5, (y0 + 0.5) * s - 0.5
    a, b = maj_am * 60 / sc / 2, (min_am if t.preset == "galaxy" else maj_am) * 60 / sc / 2
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    z = ((xx - x0) / a) ** 2 + ((yy - y0) / b) ** 2 <= 1.0      # angle left out: a reading, not a mask
    frac = maj_am * 60 / sc / min(H, W)
    return z[::-1], {"catalogue_arcmin": maj_am, "subject_frac": round(frac, 4), "arcsec_px": round(sc, 3)}


# ----------------------------------------------------------------------------- stack level
_TIME = re.compile(r"(\d{8})-(\d{6})")
_EXP = re.compile(r"_(\d+(?:\.\d+)?)s_")


def _when(name: str) -> datetime | None:
    m = _TIME.search(name)
    return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S") if m else None


def _exp(name: str, default: float) -> float:
    m = _EXP.search(name)
    return float(m.group(1)) if m else default


def _json(p: Path) -> dict:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def stack_level(tid: str) -> tuple[dict, list]:
    import registration_record as RR
    out = ROOT / "siril" / tid / "output"
    master = out / f"{tid}_master.fits"
    hdr = fits.getheader(str(master)) if master.exists() else {}
    man = _json(out / f"{tid}_master.subs.json")
    kept = list(man.get("subs") or [])
    if not kept:                                     # older stacks: the staged subs
        kept = sorted(p.name for p in (ROOT / "siril" / tid / "subs").glob("*.fit*"))
    cloud = _json(out / f"{tid}_cloud.json")
    rej = list(cloud.get("rejected") or [])
    exp0 = float(hdr.get("EXPTIME", 10.0) or 10.0)
    nodes: dict = {}
    allsubs = kept + [r for r in rej if r not in kept]
    nights = sorted({(w - timedelta(hours=12)).strftime("%Y-%m-%d") for w in map(_when, allsubs) if w})
    tot = sum(_exp(n, exp0) for n in allsubs)
    kep = sum(_exp(n, exp0) for n in kept)
    nodes["subs"] = {"subs": len(allsubs), "exposure_s": exp0, "nights": len(nights),
                     "integration_s": round(tot, 1)}
    nodes["discard"] = {"total": len(allsubs), "dropped": len(rej), "kept": len(kept),
                        "integration_before_s": round(tot, 1), "integration_after_s": round(kep, 1),
                        "lost_pct": round(100 * (1 - kep / tot), 2) if tot else 0.0}
    tr = [v.get("median_transparency") for v in (cloud.get("nights") or {}).values() if isinstance(v, dict)]
    tr = [x for x in tr if x is not None]
    if tr:
        nodes["discard"]["transparency"] = round(float(np.mean(tr)), 4)
    # registration: rotation, pointing, the pin against the median sub, coverage
    rec = RR.load(tid, ROOT)
    pin = man.get("pin")
    if pin and str(pin).isdigit():
        try:
            first = (ROOT / "siril" / tid / "reference_frame.txt").read_text(encoding="utf-8").split("#")[0].strip()
            pin = first.splitlines()[0].strip() if first else None
        except OSError:
            pin = None
    if rec and rec.get("H"):
        keep = {n: rec["H"][n] for n in kept if n in rec["H"]} or rec["H"]
        sub = dict(rec, H=keep)
        T = RR.onto(sub, sub["ref"])
        rot = np.array([math.degrees(math.atan2(m[1, 0], m[0, 0])) for m in T.values()])
        c = np.array([sub["w"] / 2, sub["h"] / 2, 1.0])
        xy = np.array([(m @ c)[:2] / (m @ c)[2] for m in T.values()])
        reg = {"registered": len(keep), "rotation_span_deg": round(float(np.ptp(rot)), 2),
               "pointing_spread_px": round(float(np.hypot(*np.std(xy, axis=0))), 1)}
        try:
            med = RR.median_ref(sub)
            if pin in T:
                Tm = RR.onto(sub, med)[pin]
                reg["pin_rot_from_median_deg"] = round(math.degrees(math.atan2(Tm[1, 0], Tm[0, 0])), 2)
                p = Tm @ c
                reg["pin_offset_from_median_px"] = round(float(math.hypot(p[0] / p[2] - c[0], p[1] / p[2] - c[1])), 1)
                reg["covered95_pct"] = round(100 * float((RR.coverage(sub, pin) >= 0.95).mean()), 1)
            reg["covered95_median_pct"] = round(100 * float((RR.coverage(sub, med) >= 0.95).mean()), 1)
        except Exception:                                         # noqa: BLE001
            pass
        nodes["register"] = reg
        wf = [rec["wfwhm"][n] for n in keep if n in rec.get("wfwhm", {})]
        rd = [rec["round"][n] for n in keep if n in rec.get("round", {})]
    else:
        wf, rd = [], []
    st = {"stacked": int(hdr.get("STACKCNT", 0) or 0), "integration_s": float(hdr.get("LIVETIME", 0) or 0),
          "recipe": man.get("recipe", "")}
    if kept and st["stacked"]:
        st["stack_dropped"] = max(len(kept) - st["stacked"], 0)
    if wf:
        st["fwhm_px"], st["round"] = round(float(np.median(wf)), 3), round(float(np.median(rd)), 3)
    if master.exists():
        m = read_fits(master)
        z, zi = zone_of(tid, m.shape[:2])
        st.update({k: v for k, v in measure(m, z).items() if k in ("fine", "sky", "subject", "gap")})
        st["snr"] = st.pop("gap")
        nodes["bgext"] = dict(zi)
        nodes["supersample"] = dict(zi, two_x=int((out / f"{tid}_master_2x.fits").exists()))
        del m
    nodes["stack"] = st
    # per-sub rows for the Subs strip chart (the gate's own cache)
    cache = _json(ROOT / "data" / "deposit_logs" / "cloud_cache.json")
    by = {}
    for key, row in cache.items():
        if isinstance(row, dict):
            by.setdefault(key.split("|")[0], row)
    rows = []
    rs = set(rej)
    for n in sorted(allsubs, key=lambda n: _when(n) or datetime.min):
        w, r = _when(n), by.get(n, {})
        rows.append({"t": w.strftime("%Y-%m-%d %H:%M:%S") if w else "", "kept": n not in rs,
                     "stars": r.get("stars"), "sky": r.get("sky"), "snr": r.get("snr")})
    return nodes, rows


# ----------------------------------------------------------------------------- render level
def render_level(tid: str, label: str, work: Path, final: Path | None, nodes: dict) -> None:
    def f(name):                                     # a render file, when on disk
        p = work / name
        return p if p.exists() else None

    z_cache: dict = {}

    def zone(shape):
        if shape not in z_cache:
            z_cache[shape] = zone_of(tid, shape)[0]
        return z_cache[shape]

    def meas(p: Path | None, display: bool, how: str = "fits"):
        if p is None:
            return None
        im = read_fits(p) if how == "fits" else read_jpeg(p)
        r = measure(im, zone(im.shape[:2]), display)
        return r

    bg = meas(f(f"{label}_bgext.fits"), False)
    pcc = meas(f(f"{label}_pcc.fits"), False)
    den = meas(f(f"{label}_pccden.fits"), False)
    stc = meas(f(f"{label}_stretched.fits"), True)
    if bg:
        nodes.setdefault("bgext", {}).update({"sky_mid_x_fine": round(bg["mid"] / max(bg["fine"], 1e-12), 4),
                                              "sky_r_g": bg["sky_r_g"], "sky_b_g": bg["sky_b_g"]})
        try:
            nodes["bgext"]["method"] = fits.getheader(str(work / f"{label}_bgext.fits")).get("BGMETHOD", "graxpert")
        except OSError:
            pass
    if pcc:
        nodes["pcc"] = {"sky_r_g_in": bg["sky_r_g"] if bg else None, "sky_b_g_in": bg["sky_b_g"] if bg else None,
                        "sky_r_g": pcc["sky_r_g"], "sky_b_g": pcc["sky_b_g"]}
        nodes["sky_colour"] = {"cast_pct": round(100 * max(abs(pcc["sky_r_g"] - 1), abs(pcc["sky_b_g"] - 1)), 2)}
    if pcc and den:
        nodes["denoise"] = {"noise_in": pcc["fine"], "noise_out": den["fine"],
                            "removed_pct": round(100 * (1 - den["fine"] / max(pcc["fine"], 1e-12)), 2),
                            "snr_in": round(pcc["gap"], 2), "snr_out": round(den["gap"], 2)}
    if stc:
        nodes["stretch"] = {"chroma": stc["chroma"], "fine": stc["fine"], "mid": stc["mid"], "sky": stc["sky"],
                            "snr": round(stc["gap"], 2), "snr_in": round(den["gap"], 2) if den else None}
    # the finisher's steps: their 1:1 noise crops and 900 px snapshots
    sd = work / "stages"
    s2 = work / "ss_2x" / "stages"
    if s2.is_dir() and any(s2.glob("*.jpg")) and (not sd.is_dir() or s2.stat().st_mtime >= sd.stat().st_mtime):
        sd = s2
    prev = stc
    for k in FINISH:
        pz, pv = sd / f"{k}_zoom.png", sd / f"{k}.jpg"
        if not pz.exists():
            pz = sd / f"{k}_zoom.jpg"
        if not pv.exists():
            continue
        lv = measure(read_jpeg(pv), zone(read_jpeg(pv).shape[:2]), True)
        nz = measure(read_jpeg(pz), None, True) if pz.exists() else lv
        cur = {"fine": nz["fine"], "mid": nz["mid"], "chroma": nz["chroma"], "sky": lv["sky"],
               "subject": lv["subject"], "subject_chroma": lv["subject_chroma"],
               "snr": round((lv["subject"] - lv["sky"]) / max(nz["fine"], 1e-12), 2)}
        if prev:
            cur.update({f"{m}_in": prev.get(m) for m in ("fine", "mid", "chroma", "subject_chroma")})
        nodes["minimal" if k == "min_smooth" else k] = cur
        prev = cur
    final_level(tid, final, nodes, zone)


def final_level(tid: str, final: Path | None, nodes: dict, zone=None) -> None:
    """The final JPEG and the crop: measurable for every photo with a render."""
    if zone is None:
        zone = lambda shape: zone_of(tid, shape)[0]
    if final is not None and final.exists():
        im = read_jpeg(final)
        m = measure(im, zone(im.shape[:2]), True)
        nodes["output"] = {"fine": m["fine"], "chroma": m["chroma"], "sky": m["sky"], "snr": round(m["gap"], 2),
                           "px": f"{im.shape[1]}x{im.shape[0]}", "kb": round(final.stat().st_size / 1024)}
    c = _json(ROOT / "data" / "coverage_crop.json").get(tid) or {}
    if c:
        nodes["crop"] = {"kept_pct": round(100 * c.get("kept", 1), 1), "held": bool(c.get("review"))}


# ----------------------------------------------------------------------------- records
def _overrides(tid: str) -> dict:
    import pipelines as P
    import pipeline_recipe as R
    per = list(P.PER_TARGET_ARGS.get(tid) or [])
    flags = [x for x in per if x.startswith("--")]
    out: dict = {}
    for nid, n in R.NODES.items():
        hit = [fl for fl in flags if fl in (n.get("flags") or [])]
        if hit:
            out[nid] = hit
    return out


def record(tid: str, label: str | None = None, work: Path | None = None, final: Path | None = None,
           two_x: bool | None = None) -> dict:
    import pipelines as P
    label = label or f"{tid}full"
    work = work or ROOT / "siril" / tid / "work_prot"
    final = final or ROOT / "siril" / tid / "output" / f"{label}_protected.jpg"
    t = P.TARGETS.get(tid)
    old = _json(OUT / f"{tid}.json")
    nodes, subs = stack_level(tid)
    if work.is_dir():
        render_level(tid, label, work, final, nodes)
    else:                                                # keep what an earlier render recorded
        for k, v in (old.get("nodes") or {}).items():
            nodes.setdefault(k, v)
        final_level(tid, final, nodes)
    two = (ROOT / "siril" / tid / "output" / f"{tid}_master_2x.fits").exists() if two_x is None else two_x
    rec = {"target": tid, "name": t.obj_name if t else tid, "made": time.strftime("%Y-%m-%d %H:%M:%S"),
           "class": t.preset if t else "", "two_x": bool(two), "overrides": _overrides(tid),
           "nodes": nodes, "subs": subs}
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / f"{tid}.json.tmp"
    tmp.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    tmp.replace(OUT / f"{tid}.json")
    combine()
    return rec


def combine() -> None:
    """data/step_readings.json: every record together, without the per-sub rows."""
    allr = {}
    for p in sorted(OUT.glob("*.json")):
        d = _json(p)
        if d.get("target"):
            allr[d["target"]] = {k: v for k, v in d.items() if k != "subs"}
    dest = ROOT / "data" / "step_readings.json"
    tmp = dest.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "targets": allr}, indent=1),
                   encoding="utf-8")
    tmp.replace(dest)


def main() -> int:
    import pipelines as P
    a = sys.argv[1:]
    ids = sorted(t for t in P.TARGETS if (ROOT / "siril" / t / "output" / f"{t}_master.fits").exists()) \
        if "--all" in a else [x for x in a if not x.startswith("--")]
    t0 = time.time()
    for i, tid in enumerate(ids, 1):
        try:
            r = record(tid)
            print(f"  [{i}/{len(ids)}] {tid}: {len(r['nodes'])} steps", flush=True)
        except Exception as e:                                    # noqa: BLE001
            print(f"  [{i}/{len(ids)}] {tid}: FAILED ({type(e).__name__}: {e})", flush=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min -> data/step_readings.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
