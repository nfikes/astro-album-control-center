#!/usr/bin/env python3
"""The album's milestones, for the Collection box (owner 2026-11-29: "put inside the collection box
milestones like how many hours of sky I've taken, how much of the sky I've covered, other nice
milestones").

    python tools/milestones.py          # writes data/milestones.json

Everything is counted from what is on disk, never from a hand-kept number:
  hours, subs, nights  every sub in seestar_stash/ (the deposit's copy of the telescope), its exposure
                       read from the Seestar's file name (Light_<target>_<exp>s_<filter>_<date>-<time>);
                       a night is the date 12 hours before the frame's time, so 01:00 counts with the
                       evening it belongs to
  sky covered          the plate solves (data/astap_cache.json): each solved frame's field, painted on a
                       0.5-degree equal-area grid, so overlapping frames count once
  deepest stack        the photo whose master holds the most integration (data/frame_depth.json)
  targets, photos      siril/<id>/ folders with a master, and conditioned photos in photos/
"""
from __future__ import annotations

import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
import os as _os_aw
import sys as _sys_aw
if _os_aw.path.join(str(ROOT), "tools") not in _sys_aw.path:
    _sys_aw.path.append(_os_aw.path.join(str(ROOT), "tools"))
from jsonfile import atomic_write_text  # noqa: E402 -- one crash-safe writer for data files (watertight 12-18)
NAME = re.compile(r"^Light_(?P<t>.+?)_(?P<exp>\d+(?:\.\d+)?)s_.*?_(?P<d>\d{8})-(?P<h>\d{6})\.fits?$", re.I)
SKY_DEG2 = 41252.96


def stash_subs() -> dict:
    stash = (ROOT / "seestar_stash").resolve()
    n, secs, nights, per_target = 0, 0.0, set(), defaultdict(float)
    for p in stash.rglob("*.fit*"):
        m = NAME.match(p.name)
        if not m:
            continue
        exp = float(m["exp"])
        t = time.strptime(m["d"] + m["h"], "%Y%m%d%H%M%S")
        night = time.strftime("%Y-%m-%d", time.localtime(time.mktime(t) - 12 * 3600))
        n += 1
        secs += exp
        nights.add(night)
        per_target[m["t"]] += exp
    first = min(nights) if nights else None
    return {"subs": n, "hours": round(secs / 3600, 1), "nights": len(nights), "first_light": first,
            "last_night": max(nights) if nights else None,
            "longest_target": max(per_target.items(), key=lambda kv: kv[1])[0] if per_target else None,
            "longest_target_hours": round(max(per_target.values()) / 3600, 1) if per_target else 0}


def sky_covered() -> dict:
    """Equal-area grid: 0.5 deg dec bands, RA cells widened by 1/cos(dec)."""
    try:
        cache = json.loads((ROOT / "data" / "astap_cache.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"deg2": 0, "pct": 0}
    step = 0.5
    cells = set()
    for rec in cache.values():
        r = (rec or {}).get("result") or {}
        if not r.get("solved") or not r.get("crval") or not r.get("cd") or not r.get("image_size"):
            continue
        ra0, dec0 = (float(v) for v in r["crval"])
        (a11, a12), (a21, a22) = r["cd"]
        det = a11 * a22 - a12 * a21
        if not det:
            continue
        w, h = r["image_size"]
        c1, c2 = r.get("crpix") or (w / 2, h / 2)
        # the frame's centre on the sky (tangent-plane offsets from crval), and how far its corners reach
        cx, cy = w / 2 - c1, h / 2 - c2
        xi_c, eta_c = a11 * cx + a12 * cy, a21 * cx + a22 * cy
        reach = math.hypot(w, h) / 2 * math.sqrt(abs(det)) * 1.05
        for dd in _frange(eta_c - reach, eta_c + reach, step / 2):
            dec = dec0 + dd
            if dec < -90 or dec > 90:
                continue
            cosd = max(math.cos(math.radians(dec)), 1e-3)
            for xi in _frange(xi_c - reach, xi_c + reach, step / 2):
                # tangent offsets -> pixel through the inverse CD matrix
                px = (a22 * xi - a12 * dd) / det + c1
                py = (-a21 * xi + a11 * dd) / det + c2
                if 0 <= px <= w and 0 <= py <= h:
                    band = int((dec + 90) / step)
                    nra = max(1, int(round(360 * cosd / step)))
                    cells.add((band, int(((ra0 + xi / cosd) % 360) / 360 * nra)))
    deg2 = len(cells) * step * step
    return {"deg2": round(deg2), "pct": round(deg2 / SKY_DEG2 * 100, 2)}


def _frange(a: float, b: float, s: float):
    x = a
    while x <= b:
        yield x
        x += s


def deepest() -> dict:
    try:
        d = json.loads((ROOT / "data" / "frame_depth.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    best = max(d.items(), key=lambda kv: (kv[1] or {}).get("integration_s") or 0, default=None)
    if not best:
        return {}
    name = Path(best[0]).name.split("_")[0]
    return {"deepest_photo": name, "deepest_hours": round((best[1].get("integration_s") or 0) / 3600, 1),
            "deepest_subs": best[1].get("subs")}


def main() -> int:
    out = {"computed": time.strftime("%Y-%m-%d %H:%M")}
    out.update(stash_subs())
    out["sky"] = sky_covered()
    out.update(deepest())
    out["targets"] = sum(1 for p in (ROOT / "siril").glob("*/output/*master*.fit*")) and \
        len({p.parts[-3] for p in (ROOT / "siril").glob("*/output/*master*.fit*")})
    out["photos"] = sum(1 for _ in (ROOT / "photos").glob("*_conditioned.jp*g"))
    atomic_write_text((ROOT / "data" / "milestones.json"), json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
