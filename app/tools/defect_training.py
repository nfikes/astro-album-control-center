#!/usr/bin/env python3
"""Bank the owner's ratings and annotations as the defect sensors' training set, and learn each defect's detector from
them (owner 2026-12-03: "Bank their ratings to help improve the sensors"; 2026-12-13: "My annotations on images should
train the image sensors so they can see these defects too").

    python tools/defect_training.py            # rebuild data/defect_training.json, learn the detectors, report
    python tools/defect_training.py --queued   # the app's call after a rating: retrain until no newer rating waits

Rows: one per rated render (keyed by its sha256, so a re-render is a new row), from EVERY rating record under
shipping_review/ (review, confirm, deny and their _older / archive copies) plus the 12-01 review:
  a confirmed photo                  -> CLEAN for every defect class it has no confirmed label for
  a confirmed label                  -> FLAGGED for that class
  a removed (denied) label           -> CLEAN for that class
  a crosshair whose note names a defect ("strong halos", "Edge anomaly", "corner") -> FLAGGED for that class
Until 12-13 a record counted only if the scan had stored sensor readings in it, and the app's ratings never carry
them: 0 of the 191 app records were banked. Now every render's sensors are read here (tools/image_sensors.py for the
frame, tools/local_sensors.py for halos / edges / corners) and cached by sha256 in data/sensor_cache.json.

Detectors: for every class, the one sensor (and fencepost) that best separates flagged from clean, judged
HELD OUT -- each photo's renders are scored by a fencepost fitted without that photo, so a sensor cannot pass by
memorising a target (self-blind-verification rule). A detector is live (defect_scan auto-flags with it) when its
held-out balanced accuracy is >= 0.85 on >= 5 flagged renders of >= 3 photos. Crosshairs are also checked one by one:
does the local sensor at the pin stand out from the same sensor on confirmed photos (its percentile)?
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "pipeline"), str(ROOT / "src")]
import defect_scan as D
from bins import CONFIRM, SHIPPING

OUT = ROOT / "data" / "defect_training.json"
CACHE = ROOT / "data" / "sensor_cache.json"
REQUEST = ROOT / "data" / "defect_training.request"          # the app touches this on every rating
LOCK = ROOT / "data" / "defect_training.lock"
SENSOR_V = 2                                                  # bump when a sensor changes: the cache re-reads
LIVE_BA, LIVE_F, LIVE_T = 0.85, 5, 3

# a crosshair's note -> the defect it points at (first match wins); an unmatched note stays a plain pin. M 31's
# "star streak" is not a satellite trail (star-smear-trace: a saturated star's tail in the stack): no class yet
# owner 12-13: "If a crosshair has corner written it isn't the alt az error. It is some monochromatic geometric shape
# there." -- corner / geometric / shape / lines = geometric_shape (checked before "edge": "edges and corner defect")
PIN_CLASSES = [(r"over.?process|overdone|too processed", "overprocessed"), (r"halo", "star_halo"), (r"corner|geometric|shapes?\b|lines?\b", "geometric_shape"),
               (r"\bedges?\b", "edge_streak"),
               (r"popcorn|balls", "popcorn"), (r"noise|grain", "noise"),
               (r"seam|quilt|tile", "quilt"), (r"band", "cloud_banding")]


# The sensors that physically read each defect. 12-13 first run: picked from ALL sensors, five classes went live on
# proxies (corner glow / core blowout by LOW fine colour grain, dim by star moats) -- the clean side was mostly the newest
# confirmed photos, so a sensor that dates a render (older renders were smoother) separated them. A detector may only
# use a sensor that measures its defect; the best proxy is still reported, never used.
PLAUSIBLE = {
    "noise": ("noise_1_2px", "noise_2_4px", "colour_noise_fine", "popcorn"),
    "popcorn": ("popcorn", "colour_noise_mottle"),
    "colour_mottle": ("colour_noise_mottle", "popcorn"),
    "corner_glow": ("corner_excess", "sky_gradient", "edge_band"),
    "edge_streak": ("edge_band", "sky_gradient", "corner_excess"),
    "obstruction": ("corner_excess", "edge_band", "sky_gradient"),
    "star_halo": ("halo_light", "halo_dark", "halo_light_ratio", "halo_dark_ratio", "star_chroma"),
    "overprocessed": ("deny_count", "noise_1_2px", "noise_2_4px", "colour_noise_mottle", "popcorn"),
    "haze": ("halo_light", "halo_light_ratio", "star_prominence", "star_fwhm_pct"),
    "star_imbalance": ("star_prominence", "stars_per_mpx", "star_fwhm_pct"),
    "soft_stars": ("star_fwhm_pct",),
    "dim": ("nebula_L", "sky_L", "crush_pct"),
    "core_blowout": ("clip_pct",),
    "cloud_banding": ("nebula_detail", "noise_8_16px", "noise_4_8px", "sky_gradient"),
    "quilt": ("noise_4_8px", "noise_8_16px", "sky_gradient", "edge_band"),
    "pastel_detail": ("nebula_chroma", "subject_mean_chroma", "colour_dynamics", "colour_dull_at"),
    "colour_error": ("colour_dynamics", "sky_cast", "subject_hue_deg", "cyan_share"),
    "geometric_shape": ("edge_band", "corner_excess", "noise_4_8px", "noise_8_16px", "sky_gradient"),
}


def _load(p, default):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def pin_class(note: str) -> str | None:
    n = (note or "").lower()
    return next((c for rx, c in PIN_CLASSES if re.search(rx, n)), None)


def read_sensors(jpg: Path, sha: str, cache: dict) -> dict:
    hit = cache.get(sha)
    if hit and hit.get("v") == SENSOR_V:
        return hit["sensors"]
    import cv2
    import image_sensors as IS
    import local_sensors as LS
    im = cv2.imdecode(np.fromfile(str(jpg), np.uint8), cv2.IMREAD_COLOR)
    s = {k: float(v) for k, v in {**IS.sense(im), **LS.sense(im)}.items() if isinstance(v, (int, float))}
    cache[sha] = {"v": SENSOR_V, "sensors": s, "file": jpg.relative_to(ROOT).as_posix()}
    return s


def _records():
    """Every rating record under shipping_review/ with the render it rates."""
    for side in sorted(SHIPPING.rglob("*.defects.json")):
        d = _load(side, {})
        if not isinstance(d, dict) or not d.get("id"):
            continue
        jpg = side.with_name(side.name[: -len(".defects.json")] + ".jpg")
        if not jpg.exists():
            jpg = side.parent / str(d.get("render") or "")
        if jpg.is_file():
            yield side, d, jpg


def _decision(d: dict) -> str | None:
    w = d.get("decision")
    if isinstance(w, dict):
        return w.get("what")
    return d.get("status") if d.get("status") in ("confirmed", "denied") and w else None


def build(log=print) -> dict:
    classes = [t["key"] for t in _load(ROOT / "data" / "glossary.json", {}).get("terms", []) if t.get("kind") == "defect"]
    cache = _load(CACHE, {})
    rows, n_new = {}, 0
    for side, d, jpg in _records():
        flagged = {D.ALIAS.get(t["defect"], t["defect"]) for t in d.get("tags", []) if t.get("status") == "confirmed"}
        denied = {D.ALIAS.get(t["defect"], t["defect"]) for t in d.get("tags", []) if t.get("status") == "denied"}
        pins = [{"x": q.get("x"), "y": q.get("y"), "note": q.get("note") or "", "class": pin_class(q.get("note"))}
                for q in d.get("pins", [])]
        # a drawn edge (owner 12-13, tools/shape_probe.py) counts like a crosshair at its middle point
        for q in d.get("edges", []):
            if q.get("pts"):
                mx, my = q["pts"][len(q["pts"]) // 2]
                pins.append({"x": mx, "y": my, "note": q.get("note") or "", "class": pin_class(q.get("note")), "edge": True})
        flagged |= {q["class"] for q in pins if q["class"]}
        flagged -= {None}
        denied -= {None}
        what = _decision(d)
        if what is None and not flagged and not denied:
            continue                                             # nothing said about it yet
        sha = _sha(jpg)
        n_new += sha not in cache or cache[sha].get("v") != SENSOR_V
        sens = read_sensors(jpg, sha, cache)
        clean = set(denied) | ((set(classes) - flagged) if what == "confirmed" else set())
        key = f"{d['id']}@{sha[:12]}"
        old = rows.get(key)
        if old:                                                  # the same render rated in two places: one row
            flagged |= set(old["flagged"])
            clean |= set(old["clean"])
            pins = old["pins"] + pins
        rows[key] = {"id": d["id"], "sha256": sha, "source": side.parent.relative_to(SHIPPING).as_posix(),
                     "file": jpg.relative_to(ROOT).as_posix(), "decision": what, "flagged": sorted(flagged),
                     "clean": sorted(clean - flagged), "pins": pins, "sensors": sens}
    CACHE.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    log(f"{len(rows)} app-rated renders ({n_new} read fresh)")
    rev = _load(D.REVIEW, {}).get("photos", {})                  # the 12-01 review, on the renders he judged then
    for tid, v in rev.items():
        p = (CONFIRM / f"{tid}.jpg") if v["verdict"] == "confirmed" else D.JUDGED_1201 / f"{tid}.jpg"
        if not p.exists():
            continue
        sha = _sha(p)
        key = f"{tid}@{sha[:12]}"
        if key in rows:
            continue
        flagged = sorted({D.ALIAS.get(x, x) for x in v.get("defects", [])} - {None})
        rows[key] = {"id": tid, "sha256": sha, "source": "12-01 review", "file": p.relative_to(ROOT).as_posix(),
                     "decision": v["verdict"], "flagged": flagged,
                     "clean": sorted(set(classes) - set(flagged)) if v["verdict"] == "confirmed" else [], "pins": [],
                     "sensors": read_sensors(p, sha, cache)}
    CACHE.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    return {"_about": __doc__.split("\n\n")[0], "built": dt.datetime.now().isoformat(timespec="seconds"),
            "classes": classes, "rows": rows}


def _fit(f: np.ndarray, c: np.ndarray) -> tuple[str, float, float]:
    """The direction and fencepost with the best balanced accuracy on these examples."""
    v = np.unique(np.concatenate([f, c]))
    cuts = (v[:-1] + v[1:]) / 2 if len(v) > 1 else v
    best = ("higher", float(cuts[0]), 0.0)
    for cut in cuts:
        hi = 0.5 * ((f > cut).mean() + (c <= cut).mean())
        for dirn, ba in (("higher", hi), ("lower", 1.0 - hi)):
            if ba > best[2]:
                best = (dirn, float(cut), float(ba))
    return best


def _heldout(rows: list, s: str, cls: str) -> tuple[float, int, int] | None:
    """Balanced accuracy of sensor s on class cls, each photo scored by a fencepost fitted without it."""
    ex = [(r["id"], r["sensors"].get(s), cls in r["flagged"]) for r in rows if cls in r["flagged"] or cls in r["clean"]]
    ex = [(t, float(x), y) for t, x, y in ex if x is not None and np.isfinite(x)]
    tp = fn = tn = fp = 0
    for t in {e[0] for e in ex}:
        tr = [e for e in ex if e[0] != t]
        f = np.array([x for _, x, y in tr if y]); c = np.array([x for _, x, y in tr if not y])
        if len(f) < 2 or len(c) < 3:
            continue
        dirn, cut, _ = _fit(f, c)
        for _, x, y in (e for e in ex if e[0] == t):
            hit = x > cut if dirn == "higher" else x < cut
            tp += hit and y; fn += (not hit) and y; tn += (not hit) and (not y); fp += hit and (not y)
    if tp + fn == 0 or tn + fp == 0:
        return None
    return 0.5 * (tp / (tp + fn) + tn / (tn + fp)), tp + fn, tn + fp


def learn(doc: dict) -> dict:
    rows = list(doc["rows"].values())
    sensors = sorted({k for r in rows for k, v in r["sensors"].items() if isinstance(v, (int, float))})
    out = {}
    for cls in doc["classes"]:
        F = [r for r in rows if cls in r["flagged"]]
        C = [r for r in rows if cls in r["clean"]]
        nT = len({r["id"] for r in F})
        if len(F) < 3 or len(C) < 5 or nT < 2:
            out[cls] = {"flagged": len(F), "flagged_photos": nT, "clean": len(C), "live": False,
                        "why": "too few examples yet (needs 3 flagged renders of 2 photos and 5 clean)"}
            continue
        scored = []
        for s in sensors:
            h = _heldout(rows, s, cls)
            if h:
                scored.append((h[0], s))
        scored.sort(reverse=True)
        proxy = scored[0] if scored else None
        scored = [x for x in scored if x[1] in PLAUSIBLE.get(cls, ())]
        if not scored:
            out[cls] = {"flagged": len(F), "flagged_photos": nT, "clean": len(C), "live": False,
                        "why": "no sensor that measures this defect yet",
                        "best_proxy": {"sensor": proxy[1], "heldout": round(proxy[0], 3)} if proxy else None}
            continue
        ba, s = scored[0]
        f = np.array([r["sensors"][s] for r in F if np.isfinite(r["sensors"].get(s, np.nan))])
        c = np.array([r["sensors"][s] for r in C if np.isfinite(r["sensors"].get(s, np.nan))])
        dirn, cut, ba_in = _fit(f, c)
        live = ba >= LIVE_BA and len(F) >= LIVE_F and nT >= LIVE_T
        out[cls] = {"sensor": s, "direction": dirn, "fencepost": round(cut, 4), "heldout": round(ba, 3),
                    "insample": round(ba_in, 3), "flagged": len(F), "flagged_photos": nT, "clean": len(C), "live": live,
                    "runners_up": [{"sensor": s2, "heldout": round(b2, 3)} for b2, s2 in scored[1:3]],
                    "best_proxy": {"sensor": proxy[1], "heldout": round(proxy[0], 3)} if proxy and proxy[1] != s else None}
        if not live:
            out[cls]["why"] = (f"held out it agrees {ba:.0%} (needs {LIVE_BA:.0%})" if ba < LIVE_BA
                               else f"needs {LIVE_F} flagged renders of {LIVE_T} photos")
    return out


def pin_check(doc: dict, n_ref: int = 12) -> list:
    """Each classed crosshair: the local sensor at the pin against the same sensor on confirmed photos."""
    import cv2
    import local_sensors as LS
    ref_rows = [r for r in doc["rows"].values() if r["decision"] == "confirmed" and (ROOT / r["file"]).exists()][:n_ref]
    rng = np.random.default_rng(0)
    ref = {}
    for r in ref_rows:
        im = cv2.imdecode(np.fromfile(str(ROOT / r["file"]), np.uint8), cv2.IMREAD_COLOR)
        L = LS._lum(im)
        for x, y in LS._bright_stars(L, 20):
            for k, v in LS.at(im, x, y).items():
                ref.setdefault("star:" + k, []).append(v)
        H, W = L.shape
        for _ in range(20):
            for k, v in LS.at(im, rng.uniform(0, W), rng.uniform(0, H)).items():
                ref.setdefault("any:" + k, []).append(v)
    want = {"star_halo": ("star", ("ring_light_ratio", "ring_dark_ratio")),
            "corner_glow": ("any", ("level", "texture")), "edge_streak": ("any", ("level", "texture")),
            "quilt": ("any", ("texture", "level")), "geometric_shape": ("any", ("level", "texture"))}
    out = []
    for r in doc["rows"].values():
        pins = [q for q in r["pins"] if q["class"] in want]
        if not pins or not (ROOT / r["file"]).exists():
            continue
        im = cv2.imdecode(np.fromfile(str(ROOT / r["file"]), np.uint8), cv2.IMREAD_COLOR)
        for q in pins:
            kind, keys = want[q["class"]]
            loc = LS.at(im, q["x"], q["y"])
            pct = {}
            for k in keys:
                a = np.array([v for v in ref.get(f"{kind}:{k}", []) if np.isfinite(v)])
                v = loc[k]
                if len(a) and np.isfinite(v):
                    pct[k] = round(float((np.abs(a) < abs(v)).mean() * 100), 1)
            sees = bool(pct) and max(pct.values()) >= 90
            out.append({"id": r["id"], "file": r["file"], "note": q["note"], "class": q["class"],
                        "at": [q["x"], q["y"]], "local": {k: round(float(v), 3) for k, v in loc.items()},
                        "percentile_vs_confirmed": pct, "sensor_sees_it": sees})
    return out


def agreement(doc: dict) -> dict:
    """Kept for the old report shape: per class, the best-separating sensors in sample."""
    return {k: {"flagged": v["flagged"], "clean": v["clean"],
                "best": ([{"sensor": v["sensor"], "agreement": v["insample"], "defect_reads": v["direction"]}]
                         if v.get("sensor") else None)} for k, v in doc["detectors"].items()}


def run(log=print) -> dict:
    doc = build(log)
    doc["detectors"] = learn(doc)
    doc["agreement"] = agreement(doc)
    doc["pins_checked"] = pin_check(doc)
    tmp = OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    os.replace(tmp, OUT)
    return doc


def report(doc: dict) -> None:
    rows = doc["rows"]
    print(f"{len(rows)} rated renders banked -> {OUT.relative_to(ROOT).as_posix()}")
    for cls, a in sorted(doc["detectors"].items(), key=lambda kv: -kv[1].get("heldout", 0)):
        if a.get("sensor"):
            print(f"  {'LIVE' if a['live'] else '    '} {cls:15} {a['flagged']:3d} flagged ({a['flagged_photos']} photos) "
                  f"{a['clean']:4d} clean  {a['sensor']} {a['direction']} {a['fencepost']}  held out {a['heldout']:.0%} "
                  f"(in sample {a['insample']:.0%})")
        else:
            print(f"       {cls:15} {a['flagged']:3d} flagged {a['clean']:4d} clean  {a['why']}")
    for p in doc["pins_checked"]:
        print(f"  pin {p['id']:9} {p['class']:12} '{p['note'][:28]}' -> {p['percentile_vs_confirmed']} "
              f"{'SEEN' if p['sensor_sees_it'] else 'not seen'}")


def queued() -> None:
    """After a rating: retrain, and again while newer ratings arrived during the run. One trainer at a time."""
    if LOCK.exists() and time.time() - LOCK.stat().st_mtime < 900:
        return                                                   # a trainer is running and will pick this up
    LOCK.write_text(str(os.getpid()), encoding="utf-8")
    try:
        for _ in range(5):
            seen = REQUEST.stat().st_mtime if REQUEST.exists() else 0
            time.sleep(10)                                       # let a burst of clicks land first
            run(log=lambda *a: None)
            if (REQUEST.stat().st_mtime if REQUEST.exists() else 0) == seen:
                break
    finally:
        LOCK.unlink(missing_ok=True)


if __name__ == "__main__":
    if "--queued" in sys.argv:
        queued()
    else:
        report(run())
