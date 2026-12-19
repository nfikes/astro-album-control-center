#!/usr/bin/env python3
"""What the subs say the sky was, per imaging hour of a night.

    python tools/day_score_measure.py 2026-12-01
    python tools/day_score_measure.py --all
    python tools/day_score_measure.py --selftest

Owner 2026-12-08: "Cache the day score next to the day and for subs that come
back for that day, you can update the day score with respect to the sub
quality, that means the day score will be calibrated over time."

For every local clock hour of a night this reads that night's subs from ALL
targets and BOTH filters and writes, into `data/day_scores/<night>.json`:

  n_subs        frames in the hour
  clear_frac    0-1, the mean per-frame clearness weight.  A frame the cloud
                gate rejected weighs 0; otherwise its weight is its relative
                transparency.  This is the "mean clearness weight" form the
                brief allows, and 100 * (1 - clear_frac) is the measured cloud
                the calibration compares a forecast against.
  transparency  0-1, median per-frame transparency relative to the clearest
                subs of the same target + filter on ANY night.  The zero point
                (Science) is used when present because it is linear in
                magnitude; otherwise the cloud gate's matched star count.
  fwhm          median FWHM (arcsec) where Science measured it
  measured_score 0-100 on the Day Score's scale: the app's own cloud ceiling
                curve applied to the measured cloud, times a small transparency
                and seeing factor.  100 = a clear, transparent hour at the
                target's normal FWHM.

The snapshot list already in the file is kept untouched: this only fills
`measured`.  Nights with subs but no forecast log get measured too, so past
nights count.
"""
from __future__ import annotations

import argparse
import math
import statistics as st
import sys
from datetime import datetime
from itertools import pairwise
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import day_score_common as C

# The transparency factor: a perfectly clear hour is 1; a thick one tends to 0.
TRANS_FLOOR = 0.70
# Seeing costs at most 15 points at twice the target's normal FWHM.
SEEING_WEIGHT = 0.15
# A frame whose star count is this share of the field's clearest is "clear"
# for the fallback raw measurement when no cloud-gate verdict names it.
RAW_CLEAR_STARS = 0.75


REF_MIN_NIGHTS = 2       # a frame is scored against its target's clearest frames from at least this many nights
# Owner 2026-12-16 ("the frames we get in will calibrate the day / hour scores"): a target with fewer nights is scored
# against Gaia instead (tools/day_score_gaia.py: the dome's per-sub zero point against the telescope's clear-sky line,
# airmass included), so a new object or a transit is measured on its first night rather than counted unmeasured.


def percentile(values, p: float) -> float | None:
    vals = sorted(float(v) for v in values if isinstance(v, (int, float)) and math.isfinite(v))
    if not vals:
        return None
    if len(vals) == 1:
        return vals[0]
    k = (len(vals) - 1) * p / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    if lo == hi:
        return vals[lo]
    return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)


def median(values) -> float | None:
    vals = [float(v) for v in values if isinstance(v, (int, float)) and math.isfinite(v)]
    return float(st.median(vals)) if vals else None


def score_for_quality(clear_frac: float, quality: float) -> int:
    """The Day Score's cloud ceiling at the measured cloud, times a quality factor."""
    cf = max(0.0, min(1.0, float(clear_frac)))
    cloud = 100.0 * (1.0 - cf)
    return round(max(0.0, min(100.0, C.cloud_ceiling(cloud) * float(quality))))


def score_from(clear_frac: float, transparency: float | None,
               fwhm: float | None, fwhm_ref: float | None) -> int:
    """The measured hour on the Day Score's scale (100 = clear and transparent)."""
    t = 1.0 if transparency is None else max(0.0, min(1.0, float(transparency)))
    factor = TRANS_FLOOR + (1.0 - TRANS_FLOOR) * t
    if fwhm and fwhm_ref and fwhm > 0 and fwhm_ref > 0:
        factor *= 1.0 - SEEING_WEIGHT * max(0.0, min(2.0, fwhm / fwhm_ref - 1.0))
    return score_for_quality(clear_frac, factor)


def _target_key(row: dict) -> str:
    return str(row.get("target") or row.get("target_token") or "?")


def _references(rows: list[dict]) -> dict:
    """Per target + filter: the clearest zero point / star count and normal FWHM."""
    groups: dict[tuple, dict] = {}
    for r in rows:
        key = (_target_key(r), str(r.get("filter") or "?"))
        g = groups.setdefault(key, {"zp": [], "stars": [], "fwhm": [], "nights": set()})
        if r.get("night"):
            g["nights"].add(r["night"])
        for field in ("zp", "stars", "fwhm"):
            v = r.get(field)
            if isinstance(v, (int, float)) and math.isfinite(v) and v > 0:
                g[field].append(float(v))
    return {
        key: {
            "zp_ref": percentile(g["zp"], 90),
            "stars_ref": percentile(g["stars"], 90),
            "fwhm_ref": median(g["fwhm"]),
            "nights": len(g["nights"]),
        }
        for key, g in groups.items()
    }


def _frame_values(row: dict, refs: dict) -> tuple[float | None, float]:
    """(transparency 0-1, quality factor) for one frame."""
    key = (_target_key(row), str(row.get("filter") or "?"))
    ref = refs.get(key) or {}
    t = None
    zp, zp_ref = row.get("zp"), ref.get("zp_ref")
    tg = float(row["tg"]) if isinstance(row.get("tg"), (int, float)) else None
    if ref.get("nights", 2) < REF_MIN_NIGHTS and tg is not None:
        zp = None                                        # its own best frames prove nothing: Gaia says how clear it was
    if isinstance(zp, (int, float)) and isinstance(zp_ref, (int, float)) and zp > 0:
        # Zero point falls with cloud; 1 mag = 2.512x fainter.
        t = 10.0 ** (-0.4 * max(0.0, float(zp_ref) - float(zp)))
    elif tg is not None:
        # Owner 2026-12-16: Gaia before the star count. Against the calibrated zero point (~5,000 subs) Gaia agrees
        # clear / not clear on 91.0 %, median difference 0.045; the star-count ratio on 84.7 %, 0.059.
        t = tg
    elif isinstance(row.get("stars"), (int, float)) and isinstance(ref.get("stars_ref"), (int, float)):
        stars_ref = float(ref["stars_ref"])
        t = float(row["stars"]) / stars_ref if stars_ref > 0 else None
    if t is not None:
        t = max(0.0, min(1.0, t))
    fwhm, fwhm_ref = row.get("fwhm"), ref.get("fwhm_ref")
    q = TRANS_FLOOR + (1.0 - TRANS_FLOOR) * (1.0 if t is None else t)
    if (isinstance(fwhm, (int, float)) and isinstance(fwhm_ref, (int, float))
            and fwhm > 0 and fwhm_ref > 0):
        q *= 1.0 - SEEING_WEIGHT * max(0.0, min(2.0, float(fwhm) / float(fwhm_ref) - 1.0))
    return t, q


def _hour_record(rows: list[dict], refs: dict, key: str) -> dict:
    weights, transparencies, fwhms, qualities, targets = [], [], [], [], set()
    filters: dict[str, int] = {}
    unmeasured = 0
    for r in rows:
        ref = refs.get((_target_key(r), str(r.get("filter") or "?"))) or {}
        if r.get("verdict") is None and ref.get("nights", 2) < REF_MIN_NIGHTS and r.get("tg") is None:
            # owner 2026-12-13 ("I doubt there are no subs from 01:00 to 03:00"): a target seen on this night only
            # (M 34, NGC 1647, M 48) has no clearer night to be compared with -- its reference is its own best frames,
            # so its hour would read clear by construction. Counted, not scored.
            unmeasured += 1
            continue
        t, q = _frame_values(r, refs)
        transparency = t if t is not None else 1.0
        verdict = r.get("verdict")
        weight = 0.0 if verdict == "reject" else transparency
        weights.append(weight)
        transparencies.append(transparency)
        qualities.append(q)
        if isinstance(r.get("fwhm"), (int, float)):
            fwhms.append(float(r["fwhm"]))
        targets.add(_target_key(r))
        filt = str(r.get("filter") or "?")
        filters[filt] = filters.get(filt, 0) + 1
    clear_frac = sum(weights) / len(weights) if weights else 0.0
    trans = median(transparencies)
    fwhm = median(fwhms)
    quality = median(qualities) or 1.0
    measured_cloud = 100.0 * (1.0 - clear_frac)
    score = score_for_quality(clear_frac, quality)
    return {
        "time": key,
        "n_subs": len(rows) - unmeasured,
        "unmeasured_subs": unmeasured,
        "clear_frac": round(clear_frac, 4),
        "transparency": round(trans, 4) if trans is not None else None,
        "fwhm": round(fwhm, 3) if fwhm is not None else None,
        "measured_cloud": round(measured_cloud, 2),
        "measured_score": score,
        "targets": sorted(targets),
        "filters": dict(sorted(filters.items())),
    }


def aggregate_rows(rows: list[dict], refs: dict | None = None) -> dict[str, dict]:
    """Group measured rows into nights -> hours -> measured block.

    `refs` may be the references from the whole archive: a single-night run must
    measure the same night exactly as `--all` does, so its transparency is
    always relative to the same target + filter's clearest subs on ANY night.
    """
    if refs is None:
        refs = _references(rows)
    by_night: dict[str, list[dict]] = {}
    for r in rows:
        by_night.setdefault(str(r["night"]), []).append(r)
    out: dict[str, dict] = {}
    for night, nrows in by_night.items():
        by_hour: dict[str, list[dict]] = {}
        for r in nrows:
            by_hour.setdefault(str(r["hour"]), []).append(r)
        every = [_hour_record(by_hour[k], refs, k) for k in sorted(by_hour)]
        hours = [h for h in every if h["n_subs"] > 0]          # an hour of new targets only is not a cloudy hour
        unmeasured = [{"time": h["time"], "subs": h["unmeasured_subs"]} for h in every if h["unmeasured_subs"]]
        if not hours:
            continue
        scores = [h["measured_score"] for h in hours]
        total = sum(h["n_subs"] for h in hours) or 1
        clear = sum(h["clear_frac"] * h["n_subs"] for h in hours) / total
        trans_vals = [h["transparency"] for h in hours if h["transparency"] is not None]
        fwhm_vals = [h["fwhm"] for h in hours if h["fwhm"] is not None]
        starts = sorted(str(r["dt"].isoformat(timespec="seconds")) for r in nrows)
        filters = sorted({str(r.get("filter") or "?") for r in nrows})
        targets = sorted({_target_key(r) for r in nrows})
        out[night] = {
            "definition": ("clear_frac = mean per-frame clearness (cloud-gate reject = 0, else relative "
                           "transparency); measured_cloud = 100*(1-clear_frac); measured_score = "
                           "cloudCeiling(measured_cloud) * (0.70+0.30*transparency) * seeing factor"),
            "generated": C.iso_now(),
            "score": round(sum(scores) / len(scores)),
            "score_median": round(st.median(scores)),
            "score_min": int(min(scores)),
            "score_max": int(max(scores)),
            "clear_frac": round(clear, 4),
            "transparency": round(median(trans_vals), 4) if trans_vals else None,
            "fwhm": round(median(fwhm_vals), 3) if fwhm_vals else None,
            "n_subs": sum(h["n_subs"] for h in hours),
            "n_targets": len(targets),
            "n_filters": len(filters),
            "filters": filters,
            "targets": targets,
            "first_sub": starts[0] if starts else None,
            "last_sub": starts[-1] if starts else None,
            "hours": hours,
            "unmeasured": unmeasured,       # subs of targets with no other night to compare with
        }
    return out


def _measure_raw(path: Path) -> dict:
    """Cheap fallback for a sub nothing has measured yet: 2x2-binned stars + sky.

    Only the ratios matter here (stars against the same target + filter's
    clearest night), so a 2x2 sum is plenty and is ~4x cheaper than the full
    frame.  No header except DATE-OBS is ever read, and only when the filename
    has no timestamp.
    """
    import numpy as np
    from astropy.io import fits

    data = fits.getdata(path).astype(np.float32)
    if data.ndim == 3:
        data = data.mean(axis=0)
    h, w = data.shape
    h2, w2 = (h // 2) * 2, (w // 2) * 2
    b = (data[0:h2:2, 0:w2:2] + data[1:h2:2, 0:w2:2]
         + data[0:h2:2, 1:w2:2] + data[1:h2:2, 1:w2:2])
    med = float(np.median(b))
    mad = float(np.median(np.abs(b - med))) * 1.4826
    stars = int((b > med + 8.0 * max(mad, 1e-6)).sum())
    return {"stars": max(0, stars), "zp": None, "fwhm": None}


def collect_rows(root: Path = ROOT, verbose: bool = False, night: str | None = None,
                 all_nights: bool = False) -> list[dict]:
    """Every sub measurement available, unioned and deduped by filename. The stash is read for `night`, or for
    every night with all_nights (owner 2026-12-16: "Make sure every night is calibrating the score")."""
    rows: dict[str, dict] = {}
    science = C.load_science_subs(root)
    cache = C.load_cloud_cache(root)
    verdicts = C.load_cloud_verdicts(root)
    token_to_id = {name: tid for tid, name in C.target_name_map(root).items()}

    for name, r in cache.items():
        rows[name] = dict(r)
    for name, s in science.items():
        r = rows.setdefault(name, dict(s))
        r.update({k: v for k, v in s.items() if v is not None})
        r["stars"] = r.get("stars")
    for name, r in rows.items():
        if not r.get("target"):
            r["target"] = token_to_id.get(r.get("target_token") or "", r.get("target_token") or "?")
        r["verdict"] = verdicts.get(name)

    # A staged sub with no Science record and no cloud-cache row: measure it
    # cheaply, so a fresh deposit is not invisible until the next Science run.
    from tools import day_score_gaia as G
    tg = G.transparencies(verbose)
    missing = [p for p in C.raw_sub_paths(root) if p.name not in rows]
    if night or all_nights:
        # owner 2026-12-13: the 12-12 night measured 744 of its 1,262 subs -- only STAGED subs were read, and Condition
        # stages later (and never stages a new target's subs). The night being measured comes from the stash too.
        seen = {p.name for p in missing} | set(rows)
        for p in sorted((Path(root) / "seestar_stash").rglob("Light_*.fit")):
            if p.name in seen:
                continue
            ps = C.parse_sub_name(p.name)
            if ps and (all_nights or C.night_of(ps["dt"]) == night):
                missing.append(p)
                seen.add(p.name)
    cheap = 0
    for i, p in enumerate(missing, 1):
        parse = C.parse_sub_name(p.name)
        if not parse:
            continue
        if p.name in tg:
            m, source = {"stars": None}, "gaia"           # the dome measured it against Gaia: no frame to open
        else:
            if verbose:
                print(f"  cheap measure {i}/{len(missing)}: {p.name}", flush=True)
            try:
                m, source = _measure_raw(p), "cheap-raw"
                cheap += 1
            except Exception as e:  # noqa: BLE001 — one unreadable frame must not stop a night
                print(f"  ! {p.name}: {type(e).__name__}: {e}", flush=True)
                continue
        rows[p.name] = {
            "name": p.name, "target": token_to_id.get(parse["target_token"], parse["target_token"]),
            "target_token": parse["target_token"], "filter": parse["filter"], "dt": parse["dt"],
            "night": C.night_of(parse["dt"]), "hour": C.hour_of(parse["dt"]),
            "zp": None, "fwhm": None, "stars": m["stars"], "source": source,
            "verdict": verdicts.get(p.name),
        }
    if missing and verbose:
        print(f"  {len(missing)} sub(s) had no cached measurement; {cheap} opened for a star count", flush=True)
    for name, r in rows.items():
        r["tg"] = tg.get(name)
    return list(rows.values())


def measure_all(root: Path = ROOT, verbose: bool = False) -> dict:
    # the stash too: staged subs alone left a night half measured (a new target is never staged), and the Science
    # run's --all then wrote that half over the deposit's full measure
    rows = collect_rows(root, verbose=verbose, all_nights=True)
    nights = aggregate_rows(rows, refs=_references(rows))
    d = Path(root) / "data" / "day_scores"
    d.mkdir(parents=True, exist_ok=True)
    keys = sorted(nights)
    for i, night in enumerate(keys, 1):
        doc = C.read_json(d / f"{night}.json", {}) or {}
        doc["night"] = night
        doc.setdefault("snapshots", [])
        doc["measured"] = nights[night]
        C.write_json(d / f"{night}.json", doc)
        pct = 100.0 * i / max(len(keys), 1)
        print(f"@@WL {pct:.1f} measured {night} ({i}/{len(keys)})", flush=True)
        if verbose:
            m = nights[night]
            print(f"  {night}: {m['n_subs']} subs, {len(m['hours'])} h, "
                  f"score {m['score']} (clear {m['clear_frac']:.2f}, trans {m['transparency']})",
                  flush=True)
    C.write_summary(root)
    print(f"measured {len(nights)} night(s) from {len(rows)} sub(s) -> {d}", flush=True)
    return nights


def measure_night(night: str, root: Path = ROOT, verbose: bool = False) -> dict | None:
    if not C.NIGHT_RE.match(night):
        raise SystemExit(f"night must be YYYY-MM-DD, not {night!r}")
    all_rows = collect_rows(root, verbose=verbose, night=night)
    rows = [r for r in all_rows if r.get("night") == night]
    if not rows:
        print(f"no subs for {night}; nothing measured", flush=True)
        return None
    # References from the whole archive, so <night> and --all agree.
    refs = _references(all_rows)
    m = aggregate_rows(rows, refs=refs)[night]
    d = Path(root) / "data" / "day_scores"
    d.mkdir(parents=True, exist_ok=True)
    doc = C.read_json(d / f"{night}.json", {}) or {}
    doc["night"] = night
    doc.setdefault("snapshots", [])
    doc["measured"] = m
    C.write_json(d / f"{night}.json", doc)
    C.write_summary(root)
    print(f"@@WL 100.0 measured {night} 100/100", flush=True)
    print(f"{night}: {m['n_subs']} subs over {len(m['hours'])} h, score {m['score']} "
          f"(clear {m['clear_frac']:.2f}, transparency {m['transparency']})", flush=True)
    return m


# ── selftest ────────────────────────────────────────────────────────
def selftest() -> int:
    fails = []

    def check(name, ok, detail=""):
        print(f"{'PASS' if ok else 'FAIL'} {name}{': ' + str(detail) if detail else ''}", flush=True)
        if not ok:
            fails.append(name)

    a = C.parse_sub_name("Light_M 31_20.0s_IRCUT_20261201-215258.fit")
    b = C.parse_sub_name("Light_M 31_20.0s_IRCUT_20261202-000028.fit")
    check("sub name parses", bool(a and b))
    check("evening frame keeps its evening", C.night_of(a["dt"]) == "2026-12-01", C.night_of(a["dt"]))
    check("after-midnight frame folds to the same night", C.night_of(b["dt"]) == "2026-12-01",
          C.night_of(b["dt"]))
    check("hour key is the local clock hour", C.hour_of(a["dt"]) == "2026-12-01T21:00",
          C.hour_of(a["dt"]))

    scores = [score_from(cf, 0.7, 6.0, 6.0) for cf in (0.1, 0.25, 0.5, 0.75, 0.9)]
    check("measured_score rises with clear_frac", all(x < y for x, y in pairwise(scores)), scores)
    check("measured_score does not fall at a perfectly clear hour",
          score_from(1.0, 0.7, 6.0, 6.0) >= scores[-1], scores[-1])
    check("perfect hour scores 100", score_from(1.0, 1.0, 6.0, 6.0) == 100,
          score_from(1.0, 1.0, 6.0, 6.0))

    # Clear night vs cloudy night for the same target + filter.  The cloudy
    # night has a lower zero point and fewer stars, so it must measure lower.
    def row(night, hour, stars, zp, fwhm=5.0):
        dt = datetime.fromisoformat(f"{night}T{hour}:00:00")
        return {"target": "m31", "filter": "IRCUT", "dt": dt, "night": night,
                "hour": C.hour_of(dt), "stars": stars, "zp": zp, "fwhm": fwhm, "verdict": None}

    rows = [row("2026-01-01", "22", 1000, 18.5) for _ in range(4)]
    rows += [row("2026-01-02", "22", 250, 17.0, 6.0) for _ in range(4)]
    agg = aggregate_rows(rows)
    clear = agg["2026-01-01"]["hours"][0]
    cloudy = agg["2026-01-02"]["hours"][0]
    check("clear_frac is near 1 on the clear night", clear["clear_frac"] > 0.99, clear["clear_frac"])
    check("clear_frac collapses on the cloudy night", cloudy["clear_frac"] < 0.4, cloudy["clear_frac"])
    check("measured_score orders clear above cloudy", clear["measured_score"] > cloudy["measured_score"],
          f"{clear['measured_score']} > {cloudy['measured_score']}")

    snaps = [
        {"fetchedAt": 1764716400000, "headline": {"score": 70}},   # 2026-12-02 17:00 local-ish
        {"fetchedAt": 1764727200000, "headline": {"score": 40}},
    ]
    # Use the function's own local-time conversion to make the fixture stable.
    t0 = C.snapshot_local_time(snaps[0])
    t1 = C.snapshot_local_time(snaps[1])
    if t0 and t1:
        check("forecast selection compares local times", t0 < t1, f"{t0} < {t1}")

    print("SELFTEST OK" if not fails else "SELFTEST FAILED: " + ", ".join(fails))
    return 0 if not fails else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("night", nargs="?", default=None, help="the observing night (YYYY-MM-DD)")
    ap.add_argument("--all", action="store_true", help="every night that has subs")
    ap.add_argument("--selftest", action="store_true", help="synthetic checks, no real data written")
    ap.add_argument("--verbose", action="store_true", help="print each night / cheaply measured frame")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    if a.all:
        measure_all(verbose=a.verbose)
        return 0
    if not a.night:
        # 12-12: the deposit's data step (tools/deposit_stage.py data_steps) calls this with no night. It measured
        # the stash's newest night only, so a drive carrying two nights left the older one unmeasured. Owner
        # 2026-12-16: "Make sure every night is calibrating the score as I keep taking photos." -- every night.
        print("no night given: measuring every night in the stash", flush=True)
        measure_all(verbose=a.verbose)
        return 0
    measure_night(a.night, verbose=a.verbose)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
