#!/usr/bin/env python3
"""Where a Seestar sub's frame lies on the sky, from its FITS header alone.

    from footprint import header_frame, coverage
    ref = header_frame(fits.getheader(pinned_sub))
    sub = header_frame(fits.getheader(candidate))
    coverage(sub, ref, ref_crop=True)     # fraction of the stacked frame it covers

WHY THIS EXISTS
---------------
A stacked frame is only as even as its subs' coverage of it. NGC 6604 on
2026-09-11 was stacked from 53 subs that each covered 81-85% of the pinned
frame: August's 30 turned 22 deg away, and a mosaic's neighbouring tiles
0.45 deg off. Every group left its own edge, and the render showed tilted
wedges of different depth ("like something got stacked in way off its
rotation"). Selecting by distance from the pin could not see that; only
coverage can.

The Seestar is ALT-AZ, so a sub's rotation is not in its header and changes
through the night. It does not need a plate solve either: the frame turns
with the parallactic angle. Fitted on 56 plate-solved NGC 6604 subs from
two nights (2026-08-19 and 2026-09-10):

    rotation = -parallactic_angle + ROT_OFFSET_DEG
    residual: median 0.48 deg, max 0.68 deg

using the header's own SITELAT, SITELONG, DATE-OBS, RA and DEC. The header
pointing is ~0.37 deg from the solved centre, but by the same amount for
every sub (0.354-0.403 over six solves), so it cancels when one sub is
measured against another: coverage is always RELATIVE to a reference sub's
header, never against a catalogue position.
"""
from __future__ import annotations

import math

# rotation = -parallactic + ROT_OFFSET_DEG, see the module note. It is a
# property of this telescope's camera mounting, not of a target.
ROT_OFFSET_DEG = -179.76

# The S30 Pro sensor at its plate scale (3.662"/px), and the pipeline's crop.
PX_DEG = 3.662 / 3600.0
SUB_W, SUB_H = 2160, 3840
CROP_W, CROP_H = 1960, 3640


def parallactic_deg(ra_deg: float, dec_deg: float, date_obs: str,
                    lat_deg: float, lon_deg: float) -> float:
    from astropy.time import Time
    from astropy.utils import iers
    import astropy.units as u
    # 2026-12-02, M 31's Condition: "interpolating from IERS_Auto using predictive values that are more than 30.0
    # days old" -- this network cannot refresh astropy's Earth-orientation table. UT1-UTC stays under 1 s, i.e.
    # 0.004 deg of hour angle: nothing for a parallactic angle. Use the table we have and warn instead of failing.
    iers.conf.auto_max_age = None
    iers.conf.iers_degraded_accuracy = "warn"
    t = Time(date_obs, scale="utc")
    lst = t.sidereal_time("apparent", longitude=lon_deg * u.deg).deg
    ha = math.radians(((lst - ra_deg) + 180.0) % 360.0 - 180.0)
    phi, dec = math.radians(lat_deg), math.radians(dec_deg)
    return math.degrees(math.atan2(
        math.sin(ha), math.tan(phi) * math.cos(dec) - math.sin(dec) * math.cos(ha)))


def header_frame(h) -> dict | None:
    """{'ra','dec','rot','filter','exp','time'} for one sub, or None when the
    header lacks what the prediction needs."""
    try:
        ra, dec = float(h["RA"]), float(h["DEC"])
        lat, lon = float(h["SITELAT"]), float(h["SITELONG"])
        when = str(h["DATE-OBS"])
    except (KeyError, TypeError, ValueError):
        return None
    rot = (-parallactic_deg(ra, dec, when, lat, lon) + ROT_OFFSET_DEG) % 360.0
    return {"ra": ra, "dec": dec, "rot": rot, "time": when,
            "filter": str(h.get("FILTER") or ""),
            "exp": float(h.get("EXPTIME") or 0.0)}


def rot_diff(a: dict, b: dict) -> float:
    return abs(((a["rot"] - b["rot"]) + 180.0) % 360.0 - 180.0)


def grid(sub: dict, ref: dict, ref_crop: bool = True, n: int = 24):
    """Which points of an n x 2n grid over `ref`'s frame `sub` covers (bool, n x 2n) -- the
    coverage map Sub organization counts (pipelines.organize_subs)."""
    import numpy as np
    rw = (CROP_W if ref_crop else SUB_W) * PX_DEG
    rh = (CROP_H if ref_crop else SUB_H) * PX_DEG
    sw, sh = SUB_W * PX_DEG, SUB_H * PX_DEG
    dx = (sub["ra"] - ref["ra"]) * math.cos(math.radians(ref["dec"]))
    dy = sub["dec"] - ref["dec"]
    tr, ts = math.radians(ref["rot"]), math.radians(sub["rot"])
    u = (np.arange(n) + 0.5) / n - 0.5
    v = (np.arange(2 * n) + 0.5) / (2 * n) - 0.5
    U, V = np.meshgrid(u, v, indexing="ij")
    px, py = U * rw, V * rh
    x = px * math.cos(tr) - py * math.sin(tr)
    y = px * math.sin(tr) + py * math.cos(tr)
    qx, qy = x - dx, y - dy
    aa = qx * math.cos(ts) + qy * math.sin(ts)
    bb = -qx * math.sin(ts) + qy * math.cos(ts)
    return (np.abs(aa) <= sw / 2) & (np.abs(bb) <= sh / 2)


def coverage(sub: dict, ref: dict, ref_crop: bool = True, n: int = 24) -> float:
    """Fraction of `ref`'s frame (the pipeline's crop by default) that `sub`
    covers. A grid of n x 2n points in the reference frame, each tested
    against the sub's rotated rectangle on the tangent plane at the
    reference pointing."""
    rw = (CROP_W if ref_crop else SUB_W) * PX_DEG
    rh = (CROP_H if ref_crop else SUB_H) * PX_DEG
    sw, sh = SUB_W * PX_DEG, SUB_H * PX_DEG
    dx = (sub["ra"] - ref["ra"]) * math.cos(math.radians(ref["dec"]))
    dy = sub["dec"] - ref["dec"]
    tr, ts = math.radians(ref["rot"]), math.radians(sub["rot"])
    cr, sr = math.cos(tr), math.sin(tr)
    cs, ss = math.cos(ts), math.sin(ts)
    inside = total = 0
    for i in range(n):
        u = (i + 0.5) / n - 0.5
        for j in range(2 * n):
            v = (j + 0.5) / (2 * n) - 0.5
            # point in the reference frame -> sky offset
            px, py = u * rw, v * rh
            x = px * cr - py * sr
            y = px * sr + py * cr
            # sky offset -> the sub's own axes
            qx, qy = x - dx, y - dy
            a = qx * cs + qy * ss
            b = -qx * ss + qy * cs
            total += 1
            inside += (abs(a) <= sw / 2 and abs(b) <= sh / 2)
    return inside / total
