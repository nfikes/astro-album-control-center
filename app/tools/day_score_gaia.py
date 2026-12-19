#!/usr/bin/env python3
"""Clearness of each sub against Gaia: the Day Score's absolute sensor.

Owner 2026-12-16: "Today the frames we get in will calibrate the day / hour scores. So make sure that is primed up."
The Day Score (tools/day_score_measure.py) judges a sub against its own target's clearest frames from at least two
nights, so a target seen once (tonight's WASP-93 b transit, any new object) was counted and never scored. The sky dome
already measures every sub against Gaia (tools/raw_sky.py measure, run by the Deposit button's dome step): zp = log10 of
the counts per Gaia flux, the same scale for every target. Here:

  zs = mean(zp red, zp green) - log10(exposure)          counts per second per unit of Gaia flux
  X  = airmass at mid-exposure (the sub's own header site; used in memory, never stored)
  clear sky, per filter: zs_clear(X) = a - k (X - 1), the upper envelope (CLEAR_PCT) of every sub in airmass bins
  transparency = 10 ** min(0, zs - zs_clear(X))

The cache (data/.raw_sky/day_score_gaia.json, git-ignored) keeps only filter, zs and X per sub name.
    python tools/day_score_gaia.py            # refresh the cache and print the clear-sky lines and a summary
"""
from __future__ import annotations

import json
import math
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(Path(__file__).resolve().parent)]

CACHE = ROOT / "data" / ".raw_sky" / "day_score_gaia.json"
CLEAR_PCT = 90            # the clear-sky envelope: this percentile of each airmass bin (clouds only ever take light away)
BINS = (1.0, 1.1, 1.25, 1.45, 1.7, 2.1, 3.0)
MIN_BIN = 40              # subs a bin needs to count in the fit
MIN_SUBS = 300            # a filter with fewer measured subs has no clear-sky line
# Owner 2026-12-16 ("make sure every night is calibrating the score"): the clearest June-August subs read 8-20 % below
# December's in both filters (98th percentile of the residual -0.03 to -0.10 dex), a slow drift -- summer haze or the
# instrument -- that no cloud forecast predicts. So "clear" is the CLEAR_PCT envelope of the subs within WINDOW_DAYS of
# the sub's own night (widened until it holds WINDOW_MIN subs). Against the calibrated zero point (4,972 subs): global
# line 91.0 % agreement, median difference 0.045; +-60 days 92.1 %, 0.029 (summer 84.7 -> 86.6 %, autumn 99.5 % both).
WINDOW_DAYS = 60
WINDOW_MIN = 300


def _airmass(h, ra: float, dec: float) -> float | None:
    """Kasten-Young airmass at mid-exposure from the header's site and time; None when the header has no site."""
    try:
        lat, lon = float(h["SITELAT"]), float(h["SITELONG"])
    except (KeyError, TypeError, ValueError):
        return None
    from datetime import datetime, timezone
    t = str(h.get("DATE-OBS") or "")
    try:
        dt = datetime.fromisoformat(t.replace("Z", "")).replace(tzinfo=timezone.utc)
    except ValueError:
        return None
    exp = float(h.get("EXPTIME") or h.get("EXPOSURE") or 0)
    jd = dt.timestamp() / 86400 + 2440587.5 + exp / 2 / 86400
    lst = (280.46061837 + 360.98564736629 * (jd - 2451545.0) + lon) % 360
    ha, d, p = math.radians(lst - ra), math.radians(dec), math.radians(lat)
    s = math.sin(d) * math.sin(p) + math.cos(d) * math.cos(p) * math.cos(ha)
    alt = math.degrees(math.asin(max(-1.0, min(1.0, s))))
    if alt <= 2:
        return None
    return 1.0 / (math.sin(math.radians(alt)) + 0.50572 * (alt + 6.07995) ** -1.6364)


def refresh(verbose: bool = False) -> dict:
    """The cache, brought up to date with every sub the dome has measured."""
    import raw_sky as R
    from astropy.io import fits
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    rows = R.db().execute("select path, filter, rec from subs where ok=1 and code=?", (R.CODE,)).fetchall()
    new = [(p, f, b) for p, f, b in rows if Path(p).name not in cache]
    for i, (p, f, b) in enumerate(new, 1):
        rec = pickle.loads(b)
        zp, exp = rec.get("zp"), float(rec.get("exp") or 0)
        x = None
        try:
            x = _airmass(fits.getheader(R.STASH / p), float(rec["ra0"]), float(rec["dec0"]))
        except (OSError, KeyError, ValueError):
            pass
        if zp is None or exp <= 0 or x is None:
            cache[Path(p).name] = None
            continue
        cache[Path(p).name] = [str(f or rec.get("filter") or "?"), round(float(zp[0] + zp[1]) / 2 - math.log10(exp), 4), round(x, 3)]
        if verbose and i % 2000 == 0:
            print(f"  {i}/{len(new)}", flush=True)
    if new:
        CACHE.write_text(json.dumps(cache, separators=(",", ":")), encoding="utf-8")
    return cache


def clear_lines(cache: dict) -> dict:
    """Per filter: (a, k, n) of the clear-sky envelope zs_clear(X) = a - k (X - 1)."""
    import numpy as np
    out = {}
    by: dict[str, list] = {}
    for v in cache.values():
        if v:
            by.setdefault(v[0], []).append((v[1], v[2]))
    for f, vals in by.items():
        if len(vals) < MIN_SUBS:
            continue
        a = np.array(vals)
        xs, ys, ws = [], [], []
        for lo, hi in zip(BINS, BINS[1:]):
            m = (a[:, 1] >= lo) & (a[:, 1] < hi)
            if m.sum() >= MIN_BIN:
                xs.append(float(np.median(a[m, 1]))); ys.append(float(np.percentile(a[m, 0], CLEAR_PCT))); ws.append(math.sqrt(m.sum()))
        if not xs:
            continue
        if len(xs) >= 2:
            slope, icpt = np.polyfit(np.array(xs) - 1, ys, 1, w=ws)
            k = max(0.0, -float(slope))                       # extinction never makes a lower sky brighter
            a0 = float(np.average(np.array(ys) + k * (np.array(xs) - 1), weights=ws))
        else:
            k, a0 = 0.0, ys[0]
        out[f] = (a0, k, len(vals))
    return out


def transparencies(verbose: bool = False) -> dict[str, float]:
    """Sub name -> transparency 0-1 against Gaia, for every sub the dome measured with a clear-sky line for its filter."""
    try:
        cache = refresh(verbose)
    except Exception as e:  # noqa: BLE001 -- no dome database on this computer: the Day Score keeps its own measure
        if verbose:
            print(f"  Gaia clearness unavailable: {type(e).__name__}: {e}", flush=True)
        return {}
    import re
    from datetime import date
    import numpy as np
    lines = clear_lines(cache)
    res: dict[str, list] = {}
    for name, v in cache.items():
        m = re.search(r"_(\d{4})(\d{2})(\d{2})-\d{6}", name)
        if v and v[0] in lines and m:
            a, k, _ = lines[v[0]]
            res.setdefault(v[0], []).append((name, date(int(m[1]), int(m[2]), int(m[3])).toordinal(), v[1] - (a - k * (v[2] - 1))))
    out = {}
    for f, items in res.items():
        ds = np.array([d for _, d, _ in items])
        rs = np.array([r for _, _, r in items])
        off = {}
        for d in set(ds.tolist()):
            w = WINDOW_DAYS
            while True:
                near = np.abs(ds - d) <= w
                if near.sum() >= WINDOW_MIN or w > 400:
                    break
                w *= 2
            off[d] = float(np.percentile(rs[near], CLEAR_PCT))
        for name, d, r in items:
            out[name] = round(10 ** min(0.0, r - off[d]), 4)
    return out


if __name__ == "__main__":
    c = refresh(verbose=True)
    lines = clear_lines(c)
    for f, (a, k, n) in sorted(lines.items()):
        print(f"{f}: clear sky zs = {a:.3f} - {k:.3f} (X - 1) from {n} subs (extinction {2.5 * k:.2f} mag per airmass)")
    t = transparencies()
    vals = sorted(t.values())
    if vals:
        q = lambda p: vals[min(len(vals) - 1, int(p * len(vals)))]
        print(f"{len(t)} subs: transparency median {q(0.5):.2f}, 10th percentile {q(0.1):.2f}, under 0.5: {sum(v < 0.5 for v in vals)}")
