#!/usr/bin/env python3
"""What a dome snapshot holds: the integration behind its region, written beside the JPEG as a .txt.

Owner 2026-12-20, of a snapshot of the Galactic Center: "what is the cumulative hours on that frame there? Can you
calculate it? Snapshots could save with some information txt file."

The dome's sky is the raw sky (tools/raw_sky.py, raw_sky_add.py): every sub in its level file, each with its own
solved frame. For the snapshot's region (the dome's capture region: centre c, width axis r, up u, half sizes in
radians on the tangent plane) this counts every sub whose frame reaches into it, and samples the region every
0.05 deg to say how many hours of subs lie on each point. Nothing about the place is written: sky positions,
nights, hours and object names only.

    python tools/snapshot_info.py data/.dome_capture/job.json [snapshots/NAME.jpg]
    (dome_capture.py calls write() after every capture)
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

STEP_DEG = 0.05                       # region sampling step
D = math.pi / 180


def _unit(ra, dec):
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], -1)


def _hms(ra_deg: float) -> str:
    h = (ra_deg % 360) / 15
    return f"{int(h):02d}h{int(h * 60 % 60):02d}m{h * 3600 % 60:04.1f}s"


def _dms(dec: float) -> str:
    s = "-" if dec < 0 else "+"
    a = abs(dec)
    return f"{s}{int(a):02d}°{int(a * 60 % 60):02d}'{a * 3600 % 60:02.0f}\""


def region_samples(reg: dict):
    """The region on a STEP_DEG grid of its own tangent plane: unit vectors (n, 3)."""
    c, r, u = (np.asarray(reg[k], float) for k in ("c", "r", "u"))
    tw, th = math.tan(reg["hwRad"]), math.tan(reg["hhRad"])
    nx = max(2, int(math.degrees(2 * tw) / STEP_DEG)); ny = max(2, int(math.degrees(2 * th) / STEP_DEG))
    x = (np.arange(nx) + .5) / nx * 2 * tw - tw
    y = (np.arange(ny) + .5) / ny * 2 * th - th
    X, Y = np.meshgrid(x, y)
    v = c + X[..., None] * r + Y[..., None] * u
    return (v / np.linalg.norm(v, axis=-1, keepdims=True)).reshape(-1, 3)


def inside(reg: dict, v: np.ndarray) -> np.ndarray:
    c, r, u = (np.asarray(reg[k], float) for k in ("c", "r", "u"))
    k = v @ c
    ok = k > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        return ok & (np.abs((v @ r) / k) <= math.tan(reg["hwRad"])) & (np.abs((v @ u) / k) <= math.tan(reg["hhRad"]))


def measure(reg: dict) -> dict:
    import raw_sky as R
    import raw_sky_add as A
    t0 = time.time()
    L = dict(np.load(A.LEVEL, allow_pickle=True))
    rec = R.records()
    S = region_samples(reg)
    c = np.asarray(reg["c"], float)
    reach = math.acos(1 / math.sqrt(1 + math.tan(reg["hwRad"]) ** 2 + math.tan(reg["hhRad"]) ** 2)) + 3.0 * D
    secs = np.zeros(len(S))
    subs, by_filter, nights = 0, {}, set()
    for p, f in zip(L["paths"].tolist(), L["filter"].tolist()):
        q = rec.get(p)
        if not q:
            continue
        ra0, dec0 = math.radians(q["ra0"]), math.radians(q["dec0"])
        v0 = np.array([math.cos(dec0) * math.cos(ra0), math.cos(dec0) * math.sin(ra0), math.sin(dec0)])
        if math.acos(max(-1.0, min(1.0, float(v0 @ c)))) > reach:
            continue
        near = np.flatnonzero(S @ v0 > math.cos(3.2 * D))           # region samples within the frame's reach
        if not near.size:
            continue
        v = S[near]
        # sky -> the sub's tangent plane (degrees) -> its binned pixels (the forward of raw_sky_add.pix2tan)
        ra, dec = np.arctan2(v[:, 1], v[:, 0]), np.arcsin(np.clip(v[:, 2], -1, 1))
        cosc = math.sin(dec0) * np.sin(dec) + math.cos(dec0) * np.cos(dec) * np.cos(ra - ra0)
        xi = np.degrees(np.cos(dec) * np.sin(ra - ra0) / cosc)
        et = np.degrees((math.cos(dec0) * np.sin(dec) - math.sin(dec0) * np.cos(dec) * np.cos(ra - ra0)) / cosc)
        co = np.asarray(q["co"], float)
        t = np.stack([xi, et], -1)
        pix = co[0] + t @ co[1:3] + R.poly(xi, et)[..., 3:] @ co[3:]
        hit = (cosc > 0) & (pix[:, 0] >= 0) & (pix[:, 0] < R.W2) & (pix[:, 1] >= 0) & (pix[:, 1] < R.H2)
        if not hit.any():
            continue
        secs[near[hit]] += float(q["exp"])
        subs += 1
        by_filter[str(f)] = by_filter.get(str(f), 0.0) + float(q["exp"])
        nights.add(str(q["time"])[:10])
    h = secs / 3600
    cov = h > 0
    return {"subs": subs, "hours": round(sum(by_filter.values()) / 3600, 2),
            "by_filter": {k: round(v / 3600, 2) for k, v in sorted(by_filter.items())},
            "nights": sorted(nights), "covered": round(float(cov.mean()), 3),
            "point_hours": {"median": round(float(np.median(h[cov])), 2) if cov.any() else 0,
                            "p90": round(float(np.percentile(h[cov], 90)), 2) if cov.any() else 0,
                            "max": round(float(h.max()), 2)},
            "frame_equiv_hours": round(float(h.mean()), 2), "seconds": round(time.time() - t0, 1)}


def objects_inside(reg: dict, limit: int = 30) -> list[str]:
    rows, seen = [], set()
    for fn in ("catalog.json", "openngc.json"):
        try:
            objs = json.loads((ROOT / "data" / fn).read_text(encoding="utf-8")).get("objects", [])
        except Exception:
            continue
        for o in objs:
            if not isinstance(o.get("ra"), (int, float)) or not isinstance(o.get("dec"), (int, float)):
                continue
            if str(o.get("type", "")).lower().startswith(("star", "constellation", "double", "galaxy", "variable", "field")):
                continue
            if str(o.get("id", "")).upper().startswith(("FLD", "UNKNOWN")) or str(o.get("catalog", "")).lower() in ("field", "region", "variable star"):
                continue
            key = str(o.get("id", "")).replace(" ", "").upper()
            if key in seen:
                continue
            v = _unit(np.radians(o["ra"] * 15), np.radians(o["dec"]))[None]
            if inside(reg, v)[0]:
                seen.add(key)
                for a in o.get("aliases") or []:
                    seen.add(str(a).replace(" ", "").upper())
                rows.append((0 if o.get("name") and o.get("name") != o.get("id") else 1,
                             o.get("magnitude") if isinstance(o.get("magnitude"), (int, float)) else 99,
                             f"{o.get('name')} ({o.get('id')})" if o.get("name") and o.get("name") != o.get("id") else str(o.get("id"))))
    rows.sort()
    return [r[2] for r in rows[:limit]]


def text(reg: dict, jpg: Path | None, m: dict) -> str:
    c = np.asarray(reg["c"], float); r = np.asarray(reg["r"], float)
    ra, dec = math.degrees(math.atan2(c[1], c[0])) % 360, math.degrees(math.asin(max(-1, min(1, c[2]))))
    east = np.array([-math.sin(math.radians(ra)), math.cos(math.radians(ra)), 0.0])
    north = np.cross(c, east)
    pa = math.degrees(math.atan2(float(r @ north), float(r @ east))) % 180
    w, h = 2 * math.degrees(reg["hwRad"]), 2 * math.degrees(reg["hhRad"])          # degrees across, as the dome names it
    size = ""
    if jpg and jpg.exists():
        try:
            from PIL import Image
            Image.MAX_IMAGE_PIXELS = None                          # our own capture, not a stranger's file
            with Image.open(jpg) as im:
                size = f"{im.width:,} x {im.height:,} px ({im.width * im.height / 1e6:.0f} MP), {w * 3600 / im.width:.2f}\"/px"
        except Exception:
            pass
    n = m["nights"]
    lines = [
        f"Snapshot: {jpg.name if jpg else '(region only)'}",
        f"Written: {time.strftime('%Y-%m-%d %H:%M')}",
        f"Centre: RA {_hms(ra)}  Dec {_dms(dec)}  (J2000; {ra:.4f}, {dec:.4f})",
        f"Size: {w:.2f} x {h:.2f} deg across; width axis at {pa:.1f} deg from east toward north",
    ] + ([f"Image: {size}"] if size else []) + [
        "",
        f"Cumulative integration: {m['hours']:.2f} h from {m['subs']:,} subs whose frames reach into it"
        + (" (" + ", ".join(f"{k} {v:.2f} h" for k, v in m["by_filter"].items()) + ")" if m["by_filter"] else ""),
        f"Nights: {len(n)}" + (f", {n[0]} to {n[-1]}" if n else ""),
        f"Depth on each point: median {m['point_hours']['median']:.2f} h, 90% of points under {m['point_hours']['p90']:.2f} h, "
        f"deepest {m['point_hours']['max']:.2f} h; {m['covered'] * 100:.1f}% of the frame has any sub",
        f"Frame-equivalent: {m['frame_equiv_hours']:.2f} h (the mean hours on a point, as if the whole frame were one exposure)",
        "",
        "Objects inside: " + (", ".join(objects_inside(reg)) or "none in the catalogues"),
        "",
        "From the raw sky dome's subs (tools/snapshot_info.py); every sub counted where its own solved frame lands.",
    ]
    return "\n".join(lines) + "\n"


def write(reg: dict, jpg: Path) -> Path:
    out = jpg.with_suffix(".txt")
    out.write_text(text(reg, jpg, measure(reg)), encoding="utf-8")
    return out


def main() -> int:
    job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    reg = job.get("region") or job
    jpg = Path(sys.argv[2]) if len(sys.argv) > 2 else (Path(job["out"]) if job.get("out") else None)
    if jpg is None:
        print(text(reg, None, measure(reg)))
        return 0
    print(write(reg, jpg))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
