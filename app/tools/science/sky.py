"""Per-night sky brightness from every measured sub.

    python tools/science/sky.py m31

The background of each green superpixel is converted with the same zero point
that calibrates the stars, so the unit is Gaia-G mag/arcsec^2. The master darks
supply the bias+dark level (pixel values only; no header key is read).
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.science import common as C  # noqa: E402


def build(target: str) -> dict:
    cal = C.read_json(C.DATA / f"calib_{target}.json") or {"subs": []}
    subs = [s for s in cal.get("subs", []) if s.get("sky_mag") is not None]
    # LP is a different band: its background is recorded for the time/sky log
    # but it is never turned into a Gaia-G mag/arcsec^2 and never mixed in.
    lp = defaultdict(list)
    for f in C.sub_files(C.SUBS / target):
        s = C.read_sub(f)
        if not s or not s.get("ok"):
            continue
        filt = str(s.get("filter") or "").upper()
        if not filt or filt == "?":
            filt = C.filter_of(Path(s.get("sub") or f.name))
        if filt == "LP" and s.get("sky_adu") is not None:
            lp[s.get("night")].append(float(s["sky_adu"]))
    by = defaultdict(list)
    for s in subs:
        by[s.get("night")].append(s)
    nights = []
    for night in sorted(set(by) | set(lp)):
        v = np.array([s["sky_mag"] for s in by.get(night, [])], float)
        v = v[np.isfinite(v)]
        lp_v = np.asarray(lp.get(night, []), float)
        row = {
            "night": night,
            "n": int(len(v)),
            "n_lp": int(len(lp_v)),
            "sky_mag": (round(float(np.median(v)), 3) if len(v) else None),
            "scatter": (round(float(C.robust_sigma(v)), 3) if len(v) else None),
            "min": (round(float(np.min(v)), 3) if len(v) else None),
            "max": (round(float(np.max(v)), 3) if len(v) else None),
            "sky_adu_lp": (round(float(np.median(lp_v)), 1) if len(lp_v) else None),
        }
        if len(v) or len(lp_v):
            nights.append(row)
    out = {
        "target": {"m31": "M 31", "m33": "M 33", "m81": "M 81"}.get(target, target.upper()),
        "id": target,
        "generated_utc": C.Time.now().isot,
        "unit": "mag/arcsec2 (Gaia G)",
        "n_subs": len(subs),
        "nights": nights,
        "subs": [{
            "sub": s.get("sub"), "night": s.get("night"), "mjd": s.get("mjd"),
            "exptime": s.get("exptime"), "sky_mag": round(float(s["sky_mag"]), 3),
            "sky_adu": s.get("sky_adu"), "zp": s.get("zp"),
        } for s in subs],
    }
    C.write_json(C.DATA / f"sky_{target}.json", out)
    print(f"sky: {len(subs)} subs, {len(nights)} nights -> sky_{target}.json", flush=True)
    for n in nights:
        sky = f"{n['sky_mag']:.2f}" if n.get("sky_mag") is not None else "—"
        scat = f"{n['scatter']:.2f}" if n.get("scatter") is not None else "—"
        print(f"  {n['night']}  n {n['n']:4d}  {sky} mag/arcsec2  "
              f"(scatter {scat}; LP {n.get('n_lp', 0)})", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Per-night sky brightness from the measured subs.")
    ap.add_argument("target", nargs="?", default="m31")
    a = ap.parse_args()
    build(a.target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
