#!/usr/bin/env python3
"""How deep the raw sky is, patch by patch, for the app's nightly sky-dome pick (web/sky_plan.js).

Owner 2026-12-14: "It should be a lifetime operation where I take my telescope out and at least get a target SNR per
quadrant in the sky dome and the system can reccomend 1 sky dome image per night", then "What about 8 frames a day at 10
minutes each?".

A patch is one section of the dome (27.5' across). Its depth is the summed knowledge of its subs, 1 / variance of a pixel;
signal to noise goes with the square root. TARGET is where the grain of the blank sky falls to a fiftieth of the screen's
range without any denoising: ~15 minutes on an ordinary night of the owner's, 6 on the clearest.

Writes data/sky_plan.json: the patches that hold anything, how fast a minute deepens them here, and where the camera's
frame lies around the coordinates the telescope is sent to. No place, no names.
    python tools/raw_sky_plan.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

import raw_sky as R
import raw_sky_add as A

TARGET = 120.0
# Owner 2026-12-17: "Sky dome frames near 75 degrees or higher get weird stars stretching at the corners". A sub counts
# toward a patch only where the field turn drew an arc of at most this many binned px (the arc is the turn the sub's
# own stars show, raw_sky.smear, times the distance from the frame centre): sky that only zenith frames saw stays wanted
# (12-17: 16 sq deg sat at the target through stretched subs alone, 140 got under half their depth from sharp ones).
ARC_SHARP_PX = 1.5
OUT = Path(__file__).resolve().parents[1] / "data" / "sky_plan.json"


def main() -> int:
    L = dict(np.load(A.LEVEL, allow_pickle=True))
    rec = R.records()
    gx, gy = A.cell_grid()
    r_cell = np.hypot(gx - (R.W2 - 1) / 2, gy - (R.H2 - 1) / 2).ravel()
    n9 = 12 * A.NS ** 2
    W, Wall, light = np.zeros(n9), np.zeros(n9), np.zeros(n9)
    rate = {"IRCUT": [], "LP": []}
    off, scale = [], []
    for p, w, f in zip(L["paths"].tolist(), L["w"], L["filter"]):
        r = rec[p]
        ra, dec = A.tan2sky(*A.pix2tan(r["co"], gx, gy), r["ra0"], r["dec0"])
        fa, tx, ty, _, _ = A.HP.tile_of(ra.ravel(), dec.ravel(), 9)
        cell = (fa * A.NS + ty) * A.NS + tx
        at = np.unique(cell)
        Wall[at] += w
        W[np.unique(cell[np.radians(r.get("smear") or 0.0) * r_cell <= ARC_SHARP_PX])] += w
        light[at] += r["exp"]
        rate[str(f)].append(w / r["exp"] * 60)
        off.append(r["co"][0])
        scale.append(np.sqrt(abs(np.linalg.det(r["co"][1:3]))))
    f, q = np.divmod(np.arange(n9), A.NS ** 2)
    ty, tx = np.divmod(q, A.NS)
    sec = (f * 128 + ty // 4) * 128 + tx // 4
    # a patch is as deep as its sixteen cells on average, each counted to the target at most
    deep = np.bincount(sec, np.minimum(W, 4 * TARGET), 12 * 128 * 128) / 16
    deep_all = np.bincount(sec, np.minimum(Wall, 4 * TARGET), 12 * 128 * 128) / 16
    minutes = np.bincount(sec, light, 12 * 128 * 128) / 16 / 60
    k = np.flatnonzero(deep_all > 0)
    nights = {str(rec[p]["time"])[:10] for p in L["paths"].tolist()}
    first, last = min(nights), max(nights)
    days = (np.datetime64(last) - np.datetime64(first)).astype(int) + 1
    o = np.median(off, 0)
    # the sub length the planner's twist rule needs (web/sky_plan.js: a frame counts where one sub's arc <= arc_px)
    sub_s = float(np.median([rec[p]["exp"] for p in L["paths"].tolist() if str(rec[p]["time"])[:10] == last] or [20.0]))
    out = {"made": time.strftime("%Y-%m-%d %H:%M"), "order": 7, "target": TARGET,
           "patch": k.tolist(), "depth": [round(float(x), 1) for x in deep[k]],
           "rate": {f: [round(float(x), 2) for x in np.percentile(z, [10, 50, 90])] for f, z in rate.items() if z},
           "frame": {"px_deg": round(float(1 / np.median(scale)), 7), "w": R.W2, "h": R.H2,
                     "dx": round(float(o[0] - (R.W2 - 1) / 2), 1), "dy": round(float(o[1] - (R.H2 - 1) / 2), 1)},
           "sub_s": round(sub_s, 1), "arc_px": ARC_SHARP_PX,
           "area": round(float((light > 0).sum()) * 41252.96 / n9, 1),
           "nights": len(nights), "days": int(days), "subs": len(L["paths"]), "hours": round(sum(rec[p]["exp"] for p in L["paths"].tolist()) / 3600, 1)}
    OUT.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    sq = 41252.96 / (12 * 128 * 128)
    print(f"{((deep_all >= TARGET) & (deep < TARGET)).sum() * sq:.0f} sq deg wait for sharp frames (at the target only with"
          f" stretched subs)")
    print(f"{len(k) * sq:.0f} sq deg hold light, {(deep >= TARGET).sum() * sq:.0f} are at the target; median {np.median(minutes[k]):.1f} min; "
          f"a minute adds {out['rate']}; {out['subs']} subs, {out['hours']} h, {out['nights']} nights in {days} days; frame {out['frame']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
