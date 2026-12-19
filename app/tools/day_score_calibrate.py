#!/usr/bin/env python3
"""Calibrate the Day Score against the subs that came back.

    python tools/day_score_calibrate.py
    python tools/day_score_calibrate.py --selftest

Across nights that have BOTH a forecast log (the last snapshot fetched before
that night's first sub) and a `measured` block from day_score_measure.py:

  per-model skill   cloud error against the measured cloud, 100*(1-clear_frac),
                    on the imaged hours;
  per-model weight  shrunk toward equal while nights are few:
                    w = n/(n+k) * skill_weight + k/(n+k) * equal, k = 5;
  cloud map         forecast cloud -> expected score.  It starts from today's
                    cloudCeiling() curve as the prior and moves toward the
                    binned measured scores by n/(n+k).  It is kept monotone.

The honesty check is leave-one-night-out: fit on every other night, predict the
held-out night, and compare the calibrated map with the prior.  If the
calibrated version is worse, the prior map and equal weights are kept.

Writes data/day_scores/calibration.json:
  {nights_used, k, weights, cloud_map, mae_before, mae_after, updated, ...}
and refreshes data/day_scores/summary.json for the Science calendar.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import math
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import day_score_common as C

K = 5                 # nights of shrinkage: one night is only 1/6 of the answer
ERROR_FLOOR = 5.0     # +5 cloud-% so a perfect model does not divide by zero
BIN_WIDTH = 15.0      # cloud-% around each prior knot used for the data median


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(v)


def equal_weights() -> dict:
    return {m: 1.0 / len(C.MODELS) for m in C.MODELS}


def blend_cloud(model_cloud: dict | None, weights: dict | None) -> float | None:
    """The weighted model cloud for one hour, renormalised over what is present."""
    if not model_cloud:
        return None
    total = weight = 0.0
    for m in C.MODELS:
        v = model_cloud.get(m)
        w = (weights or {}).get(m)
        if _is_num(v) and _is_num(w) and w > 0:
            total += float(v) * float(w)
            weight += float(w)
    if weight > 0:
        return max(0.0, min(100.0, total / weight))
    vals = [float(v) for v in model_cloud.values() if _is_num(v)]
    return max(0.0, min(100.0, sum(vals) / len(vals))) if vals else None


def model_mae(nights: list[dict]) -> dict:
    errs = {m: [] for m in C.MODELS}
    for n in nights:
        for h in n.get("hours") or []:
            mc = h.get("model_cloud") or {}
            y = h.get("measured_cloud")
            if not _is_num(y):
                continue
            for m in C.MODELS:
                v = mc.get(m)
                if _is_num(v):
                    errs[m].append(abs(float(v) - float(y)))
    return {m: (sum(v) / len(v) if v else None) for m, v in errs.items()}


def fit_weights(nights: list[dict], k: int = K) -> dict:
    """Inverse-error skill weights, shrunk toward equal by n/(n+k)."""
    equal = equal_weights()
    if not nights:
        return equal
    mae = model_mae(nights)
    raw = {m: (1.0 / ((mae[m] if mae[m] is not None else 100.0) + ERROR_FLOOR))
           for m in C.MODELS}
    total = sum(raw.values()) or 1.0
    skill = {m: raw[m] / total for m in C.MODELS}
    n = len(nights)
    shrink = n / (n + k)
    w = {m: shrink * skill[m] + (1.0 - shrink) * equal[m] for m in C.MODELS}
    s = sum(w.values()) or 1.0
    return {m: round(w[m] / s, 6) for m in C.MODELS}


def _pava_decreasing(vals: list[float], weights: list[float]) -> list[float]:
    """Pool adjacent violators so the result is non-increasing (weighted)."""
    blocks: list[list[float]] = []      # [start, end, sum_w, sum_wy]
    for i, v in enumerate(vals):
        w = max(float(weights[i]), 1e-9)
        blocks.append([i, i, w, w * float(v)])
        while len(blocks) >= 2:
            a, b = blocks[-2], blocks[-1]
            if a[3] / a[2] >= b[3] / b[2] - 1e-15:
                break
            blocks[-2:] = [[a[0], b[1], a[2] + b[2], a[3] + b[3]]]
    out = [0.0] * len(vals)
    for s, e, sw, swy in blocks:
        mean = swy / sw
        for i in range(int(s), int(e) + 1):
            out[i] = mean
    return out


def cloud_map_from(nights: list[dict], weights: dict, k: int = K) -> list[list[float]]:
    """Prior curve moved toward the binned measured scores, then made monotone."""
    prior = C.prior_map()
    if not nights:
        return prior
    points = []
    for n in nights:
        for h in n.get("hours") or []:
            x = blend_cloud(h.get("model_cloud"), weights)
            y = h.get("measured_score")
            if x is not None and _is_num(y):
                points.append((float(x), float(y)))
    n_frames = sum(1 for n in nights if any(_is_num(h.get("measured_score")) for h in n.get("hours") or []))
    shrink = n_frames / (n_frames + k)                 # a station night says nothing about the score
    vals, ws = [], []
    for x0, y0 in prior:
        near = [y for x, y in points if abs(x - x0) <= BIN_WIDTH]
        if near:
            y_data = float(st.median(near))
            y = shrink * y_data + (1.0 - shrink) * float(y0)
            w = len(near) + 1.0
        else:
            y = float(y0)
            w = 1.0
        vals.append(y)
        ws.append(w)
    vals = _pava_decreasing(vals, ws)
    return [[float(x), round(max(0.0, min(100.0, v)), 2)] for (x, _), v in zip(prior, vals)]


def _loo(nights: list[dict], k: int = K) -> tuple[float | None, float | None]:
    """(prior MAE, calibrated MAE) with each night predicted by the others."""
    if not nights:
        return None, None
    before, after = [], []
    equal = equal_weights()
    prior = C.prior_map()
    for i, held in enumerate(nights):
        train = nights[:i] + nights[i + 1:]
        f = fit(train, k, do_loo=False)
        for h in held.get("hours") or []:
            y = h.get("measured_score")
            if not _is_num(y):
                continue
            x0 = blend_cloud(h.get("model_cloud"), equal)
            if x0 is not None:
                before.append(abs(C.interp_points(prior, x0) - float(y)))
            x1 = blend_cloud(h.get("model_cloud"), f["weights"])
            if x1 is not None:
                after.append(abs(C.interp_points(f["cloud_map"], x1) - float(y)))
    mb = sum(before) / len(before) if before else None
    ma = sum(after) / len(after) if after else None
    return mb, ma


def fit(nights: list[dict], k: int = K, do_loo: bool = True) -> dict:
    """Fit weights and the cloud map; revert to the prior if LOO gets worse."""
    weights = fit_weights(nights, k)
    cmap = cloud_map_from(nights, weights, k)
    mae_before = mae_after = None
    if do_loo:
        mae_before, mae_after = _loo(nights, k)
    kept_prior = False
    if (mae_before is not None and mae_after is not None
            and mae_after > mae_before + 1e-9):
        weights = equal_weights()
        cmap = C.prior_map()
        mae_after = mae_before
        kept_prior = True
    mae = model_mae(nights)
    hours_used = sum(len(n.get("hours") or []) for n in nights)
    station = [n for n in nights if n.get("truth") == "station"]
    return {
        "nights_used": len(nights),
        "frame_nights": len(nights) - len(station),
        "station_nights": len(station),
        "station_hours": sum(len(n.get("hours") or []) for n in station),
        "k": k,
        "weights": {m: round(float(weights[m]), 6) for m in C.MODELS},
        "cloud_map": cmap,
        "mae_before": (round(mae_before, 2) if mae_before is not None else None),
        "mae_after": (round(mae_after, 2) if mae_after is not None else None),
        "hours_used": hours_used,
        "model_mae": {m: (round(mae[m], 2) if mae[m] is not None else None) for m in C.MODELS},
        "kept_prior": kept_prior,
    }


def _first_sub(measured: dict) -> object | None:
    first = measured.get("first_sub")
    t = C.parse_hour_key(first) if first else None
    if t is not None:
        return t
    hours = measured.get("hours") or []
    if hours:
        return C.parse_hour_key(hours[0].get("time"))
    return None


def _model_cloud(sh: dict) -> dict:
    """The forecast's cloud per model for one hour of a snapshot."""
    mc = {}
    cloud = sh.get("cloud") or {}
    if _is_num(cloud.get("cloud")):
        mc["primary"] = float(cloud["cloud"])
    per_model = sh.get("modelCloud") or {}
    for m in C.MODELS[1:]:
        c = (per_model.get(m) or {}).get("cloud")
        if _is_num(c):
            mc[m] = float(c)
    return mc


def station_hours(snaps: list) -> list[dict]:
    """A night without frames, judged by the nearest weather station (owner 2026-12-16: "Make sure every night is
    calibrating the score as I keep taking photos. Nights are discarded everytime there is a new deposit and there
    are no frames for them."). Every forecast the app logs carries the station's latest cloud report (serve.py
    /observed-sky); an hour with a report is scored against the last forecast logged BEFORE that hour began. Such an
    hour says which weather model was right about the clouds -- it feeds the model weights -- but not what the
    telescope would have scored, so its measured_score is None and the cloud -> score map never sees it."""
    by_hour: dict = {}
    for s in snaps or []:
        o = s.get("observed") or {}
        if not (_is_num(o.get("cover")) and o.get("time")):
            continue
        try:
            t = datetime.fromisoformat(str(o["time"]).replace("Z", "+00:00")).astimezone().replace(tzinfo=None)
        except ValueError:
            continue
        by_hour.setdefault(t.replace(minute=0, second=0, microsecond=0), {})[t] = float(o["cover"])
    hours = []
    for ts in sorted({str(h.get("time")) for s in snaps or [] for h in s.get("hours") or []}):
        try:
            t_h = datetime.fromisoformat(ts)
        except ValueError:
            continue
        covers = list((by_hour.get(t_h) or {}).values())
        s_h = C.last_snapshot_before(snaps, t_h) if covers else None
        sh = {str(x.get("time")): x for x in (s_h or {}).get("hours") or []}.get(ts)
        mc = _model_cloud(sh) if sh else {}
        if mc:
            hours.append({"time": ts, "forecast_at": s_h.get("loggedAt"), "model_cloud": mc, "truth": "station",
                          "measured_cloud": max(0.0, min(100.0, sum(covers) / len(covers))), "measured_score": None})
    return hours


def collect_nights(root: Path = ROOT) -> tuple[list[dict], list[dict]]:
    """Nights with a usable forecast and something that measured them: the subs, or else the weather station."""
    nights, skipped = [], []
    d = Path(root) / "data" / "day_scores"
    for p in sorted(d.glob("20*.json")):
        doc = C.read_json(p, {}) or {}
        night = str(doc.get("night") or p.stem)
        measured = doc.get("measured") or {}
        mh = measured.get("hours") or []
        if not mh:
            arch = (C.read_json(d / "archive" / f"{night}.json", {}) or {}).get("snapshots") or []
            sh = station_hours((doc.get("snapshots") or []) + arch)
            if sh:
                nights.append({"night": night, "snapshot": "per hour", "late": True, "truth": "station", "hours": sh})
            else:
                skipped.append({"night": night, "why": "no frames and no station report under a logged forecast"})
            continue
        first = _first_sub(measured)
        if first is None:
            skipped.append({"night": night, "why": "no first-sub time"})
            continue
        # the side archive (tools/day_score_keep.py, 12-11) holds the night's forecast the app's file rolled past
        arch = (C.read_json(d / "archive" / f"{night}.json", {}) or {}).get("snapshots") or []
        snaps_all = (doc.get("snapshots") or []) + arch
        snap = C.last_snapshot_before(snaps_all, first)
        # Owner 2026-12-11 ("Last time we didn't" keep the hour scores): 58 of 60 nights were skipped for want of a
        # forecast from before the first sub. The decision-time forecast stays first choice; when the app was opened
        # only after imaging began, each hour is judged by the last forecast logged BEFORE THAT HOUR began, so a
        # forecast is never scored against an hour it had already seen.
        late = snap is None
        if late and not snaps_all:
            skipped.append({"night": night, "why": "no snapshot before the first sub"})
            continue
        _by: dict = {}

        def by_time_of(sn):
            k = id(sn)
            if k not in _by:
                _by[k] = {str(x.get("time")): x for x in sn.get("hours") or []}
            return _by[k]
        hours = []
        for h in mh:
            s_h = snap
            if late:
                try:
                    t_h = datetime.fromisoformat(str(h.get("time")))
                except ValueError:
                    continue
                s_h = C.last_snapshot_before(snaps_all, t_h)
                if s_h is None:
                    continue
            sh = by_time_of(s_h).get(str(h.get("time")))
            if not sh:
                continue
            mc = _model_cloud(sh)
            cf = h.get("clear_frac")
            measured_cloud = (100.0 * (1.0 - float(cf)) if _is_num(cf)
                              else h.get("measured_cloud"))
            ms = h.get("measured_score")
            if not mc or not _is_num(measured_cloud) or not _is_num(ms):
                continue
            hours.append({
                "time": str(h.get("time")),
                **({"forecast_at": s_h.get("loggedAt")} if late else {}),
                "model_cloud": mc,
                "measured_cloud": max(0.0, min(100.0, float(measured_cloud))),
                "measured_score": float(ms),
            })
        if not hours:
            skipped.append({"night": night, "why": ("no snapshot before the first sub or any measured hour" if late
                                                     else "no forecast hour matches a measured hour")})
            continue
        nights.append({"night": night, "snapshot": "per hour" if late else snap.get("loggedAt"),
                       "late": late, "hours": hours,
                       "station_cloud": {h["time"]: h["measured_cloud"] for h in station_hours(snaps_all)}})
    return nights, skipped


STATION_MIN_HOURS = 12   # hours a night with frames AND station reports must supply before the station can be judged


def station_gate(nights: list[dict]) -> dict:
    """May the station judge a night without frames? Only once, on the hours that have both, it has been closer to
    the cloud the subs measured than the best forecast model was: a judge no better than the forecasts cannot rank
    them, it would teach the score the station's sky instead of the telescope's. Re-tested on every calibration."""
    st_err, model_err = [], {m: [] for m in C.MODELS}
    for n in nights:
        sc = n.get("station_cloud") or {}
        for h in n.get("hours") or []:
            if n.get("truth") != "station" and h["time"] in sc:
                st_err.append(abs(sc[h["time"]] - h["measured_cloud"]))
                for m, v in (h.get("model_cloud") or {}).items():
                    model_err.setdefault(m, []).append(abs(v - h["measured_cloud"]))
    mae = {m: round(sum(v) / len(v), 1) for m, v in model_err.items() if v}
    best = min(mae.items(), key=lambda kv: kv[1]) if mae else None
    st_mae = round(sum(st_err) / len(st_err), 1) if st_err else None
    ok = len(st_err) >= STATION_MIN_HOURS and best is not None and st_mae < best[1]
    if len(st_err) < STATION_MIN_HOURS:
        why = f"{len(st_err)} of {STATION_MIN_HOURS} hours with both subs and a station report"
    else:
        why = (f"station {st_mae} cloud-% off the subs vs {best[0]} {best[1]} over {len(st_err)} h"
               + ("" if ok else ": no better than the forecast"))
    return {"ok": ok, "hours": len(st_err), "station_mae": st_mae, "model_mae": mae, "why": why}


def calibrate(root: Path = ROOT) -> dict:
    nights, skipped = collect_nights(root)
    gate = station_gate(nights)
    if not gate["ok"]:
        skipped += [{"night": n["night"], "why": f"no frames; the station waits: {gate['why']}"}
                    for n in nights if n.get("truth") == "station"]
        nights = [n for n in nights if n.get("truth") != "station"]
    res = fit(nights)
    res["station_gate"] = gate
    res["updated"] = C.iso_now()
    res["nights"] = [n["night"] for n in nights]
    res["skipped"] = skipped
    d = Path(root) / "data" / "day_scores"
    C.write_json(d / "calibration.json", res)
    C.write_summary(root)
    print(f"@@WL 100.0 calibrated {len(nights)} night(s)", flush=True)
    print(f"nights_used={res['nights_used']} k={res['k']} "
          f"mae {res['mae_before']} -> {res['mae_after']}"
          f"{' (prior kept)' if res['kept_prior'] else ''}", flush=True)
    print("weights " + ", ".join(f"{m} {w:.3f}" for m, w in res["weights"].items()), flush=True)
    if skipped:
        first = skipped[0]
        print(f"  skipped {len(skipped)} night(s); e.g. {first['night']}: {first['why']}",
              flush=True)
    return res


# ── selftest ────────────────────────────────────────────────────────
def _synthetic(n_nights: int) -> list[dict]:
    """Model A tracks the measured cloud; model B is 40 cloud-% points off."""
    nights = []
    for i in range(n_nights):
        hours = []
        for j in range(6):
            measured = 5.0 + 13.0 * j                    # 5 .. 70 %
            model = {m: measured for m in C.MODELS}
            model["gfs_global"] = min(100.0, measured + 40.0)
            hours.append({
                "time": f"2026-01-{i + 1:02d}T{19 + j:02d}:00",
                "model_cloud": model,
                "measured_cloud": measured,
                "measured_score": C.cloud_ceiling(measured),
            })
        nights.append({"night": f"2026-01-{i + 1:02d}", "hours": hours})
    return nights


def selftest() -> int:
    fails = []

    def check(name, ok, detail=""):
        print(f"{'PASS' if ok else 'FAIL'} {name}{': ' + str(detail) if detail else ''}", flush=True)
        if not ok:
            fails.append(name)

    one = fit(_synthetic(1))
    check("one night keeps weights close to equal",
          max(abs(w - 0.2) for w in one["weights"].values()) < 0.08,
          {m: round(w, 3) for m, w in one["weights"].items()})
    check("one night's LOO does not beat the prior", one["mae_after"] <= one["mae_before"] + 1e-9,
          f"{one['mae_before']} -> {one['mae_after']}")

    many = fit(_synthetic(6))
    check("after several nights model A outweighs model B",
          many["weights"]["primary"] > many["weights"]["gfs_global"] + 0.05,
          f"A={many['weights']['primary']:.3f} B={many['weights']['gfs_global']:.3f}")
    check("leave-one-out does not get worse than the prior",
          many["mae_after"] <= many["mae_before"] + 1e-9,
          f"{many['mae_before']} -> {many['mae_after']}")

    cm = many["cloud_map"]
    check("cloud map is monotone", all(cm[i][1] >= cm[i + 1][1] - 1e-9 for i in range(len(cm) - 1)),
          cm)
    check("cloud map keeps the prior's ends", cm[0][1] == 100 and cm[-1][1] == 0, (cm[0], cm[-1]))

    empty = fit([])
    check("no nights means today's behaviour", empty["nights_used"] == 0
          and empty["cloud_map"] == C.prior_map()
          and max(abs(w - 0.2) for w in empty["weights"].values()) < 1e-9,
          empty["weights"])

    # The file format the app writes: the snapshot chosen must be the last one
    # fetched BEFORE the first sub, and only measured hours it contains count.
    import os
    import shutil
    from datetime import datetime as _dt
    C.DAY_SCORES.mkdir(parents=True, exist_ok=True)
    tmp = C.DAY_SCORES / f".selftest-{os.getpid()}"
    if tmp.exists():
        shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    try:
        d = tmp / "data" / "day_scores"
        d.mkdir(parents=True)
        early = _dt(2026, 1, 1, 18, 0).timestamp() * 1000
        late = _dt(2026, 1, 1, 21, 0).timestamp() * 1000
        doc = {
            "night": "2026-01-01",
            "snapshots": [
                {"fetchedAt": early, "hours": [
                    {"time": "2026-01-01T20:00", "cloud": {"cloud": 20},
                     "modelCloud": {m: {"cloud": 20} for m in C.MODELS[1:]}}]},
                {"fetchedAt": late, "hours": [
                    {"time": "2026-01-01T20:00", "cloud": {"cloud": 90},
                     "modelCloud": {m: {"cloud": 90} for m in C.MODELS[1:]}}]},
            ],
            "measured": {"first_sub": "2026-01-01T19:30:00", "hours": [
                {"time": "2026-01-01T20:00", "clear_frac": 0.9, "measured_score": 95}]},
        }
        C.write_json(d / "2026-01-01.json", doc)
        picked, skipped = collect_nights(tmp)
        check("collect_nights uses the snapshot before the first sub", len(picked) == 1,
              skipped)
        if picked:
            h = picked[0]["hours"][0]
            check("collect_nights reads the early forecast", h["model_cloud"]["primary"] == 20,
                  h["model_cloud"]["primary"])
            check("collect_nights derives measured cloud from clear_frac",
                  abs(h["measured_cloud"] - 10.0) < 1e-9, h["measured_cloud"])
        # the app opened only after the first sub: each later hour uses the last forecast before that hour
        mid = _dt(2026, 1, 2, 19, 45).timestamp() * 1000
        doc2 = {
            "night": "2026-01-02",
            "snapshots": [{"fetchedAt": mid, "hours": [
                {"time": f"2026-01-02T{hh}:00", "cloud": {"cloud": 30},
                 "modelCloud": {m: {"cloud": 30} for m in C.MODELS[1:]}} for hh in ("19", "20")]}],
            "measured": {"first_sub": "2026-01-02T19:10:00", "hours": [
                {"time": "2026-01-02T19:00", "clear_frac": 0.5, "measured_score": 50},
                {"time": "2026-01-02T20:00", "clear_frac": 0.8, "measured_score": 80}]},
        }
        C.write_json(d / "2026-01-02.json", doc2)
        picked, skipped = collect_nights(tmp)
        late = [n for n in picked if n["night"] == "2026-01-02"]
        check("a night opened after its first sub keeps the hours forecast beforehand",
              len(late) == 1 and [h["time"] for h in late[0]["hours"]] == ["2026-01-02T20:00"], late or skipped)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("SELFTEST OK" if not fails else "SELFTEST FAILED: " + ", ".join(fails))
    return 0 if not fails else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--selftest", action="store_true", help="synthetic checks, no real data written")
    a = ap.parse_args(argv)
    if a.selftest:
        return selftest()
    calibrate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
