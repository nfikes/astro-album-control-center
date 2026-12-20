"""Where the sky is interesting, patch by patch, for the dome planner's bias (web/sky_plan.js) and neighborhood shots.

Owner 2026-12-19: "if we bias the dome to interesting spots, it can open up a large enough area for me to plan what I call a
neighborhood shot, a fixed seestar mosaic ... that I can place in the dome and get a ton of items".

Interest comes from the catalogues the app already ships: data/openngc.json (10,016 objects with sizes) and the app's own
data/catalog.json (645 objects; it holds the big nebulae OpenNGC's magnitude cut drops, e.g. the Flame and the Rosette).
Each object spreads its weight over the patches it covers: nebulae count most (the Seestar's wide field is made for them),
clusters and planetaries less, galaxies by their size (M 31 is large, a 2' galaxy is a speck). A patch's interest is
1 - exp(-sum), so one full-weight 1-degree nebula gives 0.63 and two overlapping give 0.86.

Check (the owner's own examples, 12-19: Horsehead, Orion, Flame, Christmas Tree, Rosette): all five sit in the top 5% of
the sky north of dec -40. Writes data/sky_interest.json (the same order-7 patches as data/sky_plan.json).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import healpix_tiles as H  # noqa: E402

N = 128
OUT = ROOT / "data" / "sky_interest.json"
NEBULA = {"Nebula", "HII Region", "Emission Nebula", "Reflection Nebula", "Emission/Reflection Nebula", "Supernova Remnant",
          "Cluster + Nebula", "Open Cluster + Nebula", "Dark Nebula", "Galactic Region", "Star Cloud"}
TYPE_W = {**{t: 1.0 for t in NEBULA}, "Planetary Nebula": 0.35, "Open Cluster": 0.35, "Stellar Association": 0.3,
          "Globular Cluster": 0.3, "Galaxy": 0.5, "Galaxy Pair": 0.5, "Galaxy Triplet": 0.5}
NO_SIZE_DEG = {"nebula": 0.8, "other": 0.25}        # catalog.json gives no sizes: a typical extent by kind
FULL_DEG = 1.0                                        # an object this wide (or wider) counts its whole type weight
EXAMPLES = {"Horsehead (IC 434)": (85.25, -2.46), "Orion Nebula": (83.82, -5.39), "Flame": (85.42, -1.85),
            "Christmas Tree": (100.25, 9.9), "Rosette": (98.0, 4.95)}


def patch_of(ra_deg, dec_deg):
    x, y, f = H.ang2xyf(np.radians(ra_deg), np.radians(dec_deg))
    i = lambda v: np.clip(np.floor(np.asarray(v) * N).astype(int), 0, N - 1)  # noqa: E731
    return (np.asarray(f) * N + i(y)) * N + i(x)


def objects() -> list[tuple[float, float, float, float]]:
    """(ra deg, dec deg, radius deg, weight) for every deep-sky object; OpenNGC's size wins where both list one."""
    out, seen = [], set()
    for o in json.loads((ROOT / "data/openngc.json").read_text(encoding="utf-8"))["objects"]:
        w = TYPE_W.get(o["type"])
        if not w:
            continue
        maj = float(o.get("majAxisArcmin") or 0) / 60
        size = maj if maj > 0 else NO_SIZE_DEG["nebula" if o["type"] in NEBULA else "other"]
        # a galaxy counts by its own size with no floor: the Coma cluster's hundreds of 1' galaxies are no Seestar field
        floor = 0.0 if o["type"].startswith("Galaxy") else 0.05
        out.append((o["ra"] * 15, o["dec"], max(size / 2, 0.2), w * min(1.0, max(floor, size / FULL_DEG))))
        seen.add(o["id"])
    for o in json.loads((ROOT / "data/catalog.json").read_text(encoding="utf-8"))["objects"]:
        t = o["type"].split(" (")[0]
        w = TYPE_W.get(t)
        if not w or o["id"] in seen or o.get("computeAtRuntime"):
            continue
        size = NO_SIZE_DEG["nebula" if t in NEBULA else "other"]
        out.append((o["ra"] * 15, o["dec"], size / 2, w * min(1.0, size / FULL_DEG)))
    return out


def main() -> int:
    t0 = time.time()
    f, q = np.divmod(np.arange(12 * N * N), N * N)
    y, x = np.divmod(q, N)
    ra, dec = H.xyf2ang((x + 0.5) / N, (y + 0.5) / N, f)
    ra, dec = np.degrees(ra) % 360, np.degrees(dec)
    v = np.stack([np.cos(np.radians(dec)) * np.cos(np.radians(ra)), np.cos(np.radians(dec)) * np.sin(np.radians(ra)), np.sin(np.radians(dec))], 1)
    order = np.argsort(dec)
    ds = dec[order]
    S = np.zeros(12 * N * N)
    objs = objects()
    for r0, d0, rad, w in objs:
        reach = rad + 0.5                                       # full weight inside the object, fading to 0 half a degree out
        lo, hi = np.searchsorted(ds, d0 - reach), np.searchsorted(ds, d0 + reach)
        idx = order[lo:hi]
        c = np.array([math.cos(math.radians(d0)) * math.cos(math.radians(r0)), math.cos(math.radians(d0)) * math.sin(math.radians(r0)), math.sin(math.radians(d0))])
        sep = np.degrees(np.arccos(np.clip(v[idx] @ c, -1, 1)))
        k = sep < reach
        S[idx[k]] += w * np.clip((reach - sep[k]) / 0.5, 0, 1)
    I = 1 - np.exp(-S)
    keep = np.flatnonzero(I > 0.01)
    OUT.write_text(json.dumps({"made": time.strftime("%Y-%m-%d %H:%M"), "order": 7,
                               "_about": "tools/sky_interest.py: 0-1 interest per order-7 patch from data/openngc.json + data/catalog.json",
                               "objects": len(objs), "patch": keep.tolist(), "interest": [round(float(a), 3) for a in I[keep]]}, indent=1), encoding="utf-8")
    north = I[dec > -40]
    ok = True
    for name, (r0, d0) in EXAMPLES.items():
        p = float(patch_of(r0, d0))
        pct = 100 * float((north < I[int(p)]).mean())
        ok &= pct >= 95
        print(f"{name:20s} interest {I[int(p)]:.2f}  top {100 - pct:.2f}% of the sky north of dec -40")
    print(f"{len(objs)} objects, {len(keep)} patches hold interest, {time.time() - t0:.1f} s -> {OUT.relative_to(ROOT)}")
    print("CHECK", "PASS" if ok else "FAIL", "(the owner's five examples in the top 5%)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
