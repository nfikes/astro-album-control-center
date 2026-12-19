#!/usr/bin/env python3
"""Which photos most need more time on them, measured on their stacked masters (owner 2026-11-29:
"Tonight's Best should have a list of 3 items that the system thinks we need to add more time to using
math from the images").

    python tools/integration_needs.py            # writes data/integration_needs.json
    python tools/integration_needs.py m31 ic1712 # just these (printed, file merged)

Per target, on siril/<id>/output/<id>_master.fits (LINEAR, so the noise is the real noise -- a finished
JPEG's stretch hides it):
  hours    LIVETIME (the subs the master really holds)
  sky      median of the frame, 4x4-binned luminance
  noise    the sky's noise: robust spread (MAD) of the binned frame minus a 15-block median, over the
           darker 60% of it (sky, not stars or subject)
  signal   the subject: 80th percentile of a circle at the target's position (its plate solve, <id>_master.wcs;
           the frame centre without one), half the catalogue size across, minus the sky
  snr      signal / noise, per 4x4 block
SNR grows with the square root of the time, so reaching the goal takes  hours x (goal / snr)^2.
Open clusters and single stars are left out: their subject is stars, not a faint body.
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
OUT = ROOT / "data" / "integration_needs.json"
GOAL = 24.0            # SNR per 4x4 block on the subject that reads clean: M 31, the album's showcase, measures 24


MEASURE_V = 2   # bump when measure() changes, so the Categorize button re-measures every master once
                # (v2, 12-01: cluster-classed nebulae judged on their nebula)


def _catalog() -> dict:
    """The album's catalogue, with OpenNGC's sizes (majAxisArcmin) folded in by any shared name."""
    cat = json.loads((ROOT / "data" / "catalog.json").read_text(encoding="utf-8"))["objects"]
    ngc = json.loads((ROOT / "data" / "openngc.json").read_text(encoding="utf-8"))["objects"]
    by = {}
    for o in cat + ngc:
        for k in [o["id"], *(o.get("aliases") or [])]:
            key = re.sub(r"\s+", "", k).upper()
            if key in by:
                if o.get("majAxisArcmin") and not by[key].get("majAxisArcmin"):
                    by[key] = {**by[key], "majAxisArcmin": o["majAxisArcmin"]}
            else:
                by[key] = o
    return by


def _size_arcmin(o: dict | None) -> float | None:
    if not o:
        return None
    for k in ("majAxisArcmin", "size_arcmin"):
        v = o.get(k)
        if isinstance(v, (int, float)) and v > 0:
            return float(v)
    return None


def measure(tid: str, cat: dict) -> dict | None:
    import pipelines as P
    from astropy.io import fits
    t = P.TARGETS[tid]
    m = ROOT / "siril" / tid / "output" / f"{tid}_master.fits"
    if not m.exists():
        return None
    obj = cat.get(re.sub(r"\s+", "", t.obj_name).upper())
    kind = (obj or {}).get("type", "") if obj else ""
    if t.preset == "cluster" and "globular" not in kind.lower():
        # Owner 12-18: "it keeps reccomending M35, I feel like it is done". The skip carried no name, so the app could
        # not match it and planned the cluster as never photographed (catalogue size and brightness: M 35 ranks high).
        # Named, it reads as done: more time adds no structure to a field of stars.
        return {"skip": "open cluster: its subject is stars", "done": "open cluster already shot: its subject is stars",
                "name": t.obj_name, "cat_id": re.sub(r"\s+", "", t.obj_name), "class": t.preset, "type": kind}
    with fits.open(m, memmap=True) as hd:
        h = hd[0].header
        d = np.asarray(hd[0].data, dtype=np.float32)
    lum = d.mean(axis=0) if d.ndim == 3 else d
    H, W = lum.shape
    b = 4
    Lb = lum[: H // b * b, : W // b * b].reshape(H // b, b, W // b, b).mean(axis=(1, 3))
    import cv2
    # the sky: the darkest 40% of the frame, so a subject that fills much of it is never taken for sky
    dark = Lb <= np.percentile(Lb, 40)
    sky = float(np.median(Lb[dark]))
    hp = Lb - cv2.GaussianBlur(Lb.astype(np.float32), (0, 0), 4)     # the fine noise, not the gradients
    noise = float(1.4826 * np.median(np.abs(hp[dark] - np.median(hp[dark]))))
    # where the target is
    cx, cy = Lb.shape[1] / 2, Lb.shape[0] / 2
    wcs_file = m.with_suffix(".wcs")
    pix = None
    if wcs_file.exists():
        try:
            from astropy.wcs import WCS
            from astropy.coordinates import SkyCoord
            import astropy.units as u
            # ASTAP writes one card per line (CRLF), unpadded
            hdr = fits.Header.fromstring(wcs_file.read_text(encoding="latin-1").replace("\r", ""), sep="\n")
            w = WCS(hdr).celestial
            c = SkyCoord(t.ra, t.dec, unit=(u.hourangle, u.deg))
            x, y = w.world_to_pixel(c)
            if 0 <= x < W and 0 <= y < H:
                cx, cy = float(x) / b, float(y) / b
            pix = abs(w.proj_plane_pixel_scales()[0].to_value(u.arcsec))
        except Exception:                                  # noqa: BLE001 -- the frame centre then
            pass
    pix = pix or 3.74
    size = _size_arcmin(obj)
    # half the object's radius, but never past a sixth of the frame: a big object is judged on its body
    r = (size * 60 / pix / b / 4) if size else 20.0
    r = max(6.0, min(r, min(Lb.shape) / 6))
    yy, xx = np.ogrid[: Lb.shape[0], : Lb.shape[1]]
    inner = (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r
    # the 80th percentile: a filament nebula (the Veil) is mostly dark sky between its filaments, so the
    # median would call 8 hours of data noise; for a galaxy body the two are close
    signal = float(np.percentile(Lb[inner], 80) - sky)
    if t.preset == "nebula" and "cluster" in kind.lower():
        # A cluster the owner classed NEBULA (NGC 6871, NGC 6604: "most of the frame" is nebula) is judged on its
        # nebula, not on the cluster's small catalogue circle: that circle made NGC 6871 read SNR 3.5 and
        # "208 hours to goal" with 5 hours of data. The brightest 10% of the starless-ish frame (stars medianed
        # out, smoothed) is its subject.
        sm = cv2.GaussianBlur(cv2.medianBlur(Lb.astype(np.float32), 5), (0, 0), 3)
        signal = float(np.percentile(sm, 90) - sky)
        cx, cy, r = Lb.shape[1] / 2, Lb.shape[0] / 2, min(Lb.shape) / 2
    hours = float(h.get("LIVETIME") or 0) / 3600 or float(h.get("STACKCNT") or 0) * float(h.get("EXPTIME") or 10) / 3600
    snr = signal / noise if noise > 0 else 0.0
    return {"name": t.obj_name, "cat_id": re.sub(r"\s+", "", t.obj_name), "class": t.preset, "type": kind,
            "hours": round(hours, 2), "subs": int(h.get("STACKCNT") or 0), "snr": round(snr, 2),
            "sky": round(sky, 6), "noise": round(noise, 7), "signal": round(signal, 7),
            "at": [round(cx * b), round(cy * b)], "radius_px": round(r * b),
            "measured": time.strftime("%Y-%m-%d %H:%M")}


def main() -> int:
    import pipelines as P
    only = [a for a in sys.argv[1:] if not a.startswith("-")]
    cat = _catalog()
    res = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    res = res.get("targets", {}) if "targets" in res else res
    for tid in (only or list(P.TARGETS)):
        m = ROOT / "siril" / tid / "output" / f"{tid}_master.fits"
        mt = m.stat().st_mtime if m.exists() else None
        if not only and mt and res.get(tid, {}).get("mtime") == mt and res.get(tid, {}).get("v") == MEASURE_V:
            continue                                   # the master and the measure have not changed since
        try:
            r = measure(tid, cat)
        except Exception as e:                             # noqa: BLE001 -- one bad master must not stop the rest
            r = {"skip": f"could not measure: {e}"}
        if r is None:
            continue
        r["mtime"] = mt
        r["v"] = MEASURE_V
        res[tid] = r
        if only:
            print(tid, json.dumps(r))
    for r in res.values():
        if "snr" in r and r["snr"] > 0 and r["hours"] > 0:
            r["hours_to_goal"] = round(max(0.0, r["hours"] * (GOAL / r["snr"]) ** 2 - r["hours"]), 1)
    OUT.write_text(json.dumps({"goal_snr": GOAL, "computed": time.strftime("%Y-%m-%d %H:%M"), "targets": res},
                              indent=1), encoding="utf-8")
    if not only:
        good = sorted((r for r in res.values() if "snr" in r), key=lambda r: r["snr"])
        print(f"{len(good)} measured; lowest SNR:", [(r["name"], r["snr"], r["hours"]) for r in good[:8]])
        print("highest:", [(r["name"], r["snr"], r["hours"]) for r in good[-6:]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
