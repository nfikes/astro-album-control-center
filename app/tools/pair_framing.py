#!/usr/bin/env python3
"""Do two album photographs show the same framing? Decided by their plate solves.

    from pair_framing import agree
    ok, why = agree("photos/M 31_2026-08-01.jpg", "photos/M 31_2026-08-01_conditioned.jpg")

WHY THIS EXISTS
---------------
A before/after slider is only honest when both sides are the same field in
the same orientation. Pairs were chosen by capture DATE, and nothing checked
the pictures. On 2026-09-13 the live site had sliders showing two different
photographs:

    IC 1318B render    <- the Sadr Region export       1.51 deg away, 86 deg turned
    NGC 6866 (08-01)   <- NGC 6866_2026-08-18.jpg      158 deg turned
    NGC 6791 (08-18)   <- NGC 6791_2026-08-18.jpg      0.42 deg away, 25 deg turned
    NGC 6604 render    <- NGC 6604_2026-08-19.jpg      0.41 deg away, 22 deg turned
    NGC 6960 Enhanced  <- a different night's export   1.01 deg away

publish's ORB registration refuses anything over 20 deg or 15% scale and
then published the slider unregistered anyway. Every place that forms or
checks a pair now asks this one function, so they cannot disagree.

Tolerances are what ORB registration closes with no visible jump: centres
within 0.10 deg (~100 px at 3.66"/px), rotation within 5 deg, same
handedness, and the same ANGULAR FIELD within 12%. Field, not pixel scale: a
Seestar "Enhanced" export is the same sky at 2x or 3x the pixels of the
stack beside it, and our 1960x3640 crop of a 2160x3840 frame is 5.5%
smaller, and neither is a different picture.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "astap_cache.json"

MAX_CENTRE_DEG = 0.10
MAX_ROT_DEG = 5.0
MAX_FIELD_RATIO = 1.12

_cache: dict | None = None


def _solves() -> dict:
    global _cache
    if _cache is None:
        try:
            _cache = json.loads(CACHE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            _cache = {}
    return _cache


def framing(path: str, cache: dict | None = None) -> dict | None:
    """{'ra','dec','rot','parity','scale','fw','fh'} from a cached plate solve."""
    rec = ((cache if cache is not None else _solves()).get(path) or {})
    r = rec.get("result") or {}
    if not r.get("solved") or not r.get("cd") or not r.get("crval"):
        return None
    cd = r["cd"]
    det = cd[0][0] * cd[1][1] - cd[0][1] * cd[1][0]
    scale = math.sqrt(abs(det)) * 3600.0
    w, h = (r.get("image_size") or [0, 0])[:2]
    return {"ra": float(r["crval"][0]), "dec": float(r["crval"][1]),
            "rot": math.degrees(math.atan2(cd[1][0], cd[0][0])),
            "parity": 1 if det > 0 else -1, "scale": scale,
            "fw": scale * w / 3600.0, "fh": scale * h / 3600.0}


def _sep(a: dict, b: dict) -> float:
    ra1, d1, ra2, d2 = map(math.radians, (a["ra"], a["dec"], b["ra"], b["dec"]))
    c = (math.sin(d1) * math.sin(d2)
         + math.cos(d1) * math.cos(d2) * math.cos(ra1 - ra2))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def _ratio(x: float, y: float) -> float:
    lo = min(x, y)
    return max(x, y) / lo if lo > 0 else float("inf")


def compare(a: dict, b: dict) -> tuple[bool, str]:
    """The test itself, on two framing() dicts."""
    d = _sep(a, b)
    rot = abs(((a["rot"] - b["rot"]) + 180.0) % 360.0 - 180.0)
    field = max(_ratio(a["fw"], b["fw"]), _ratio(a["fh"], b["fh"]))
    why = (f"centre {d:.3f} deg, rotation {rot:.1f} deg, field "
           f"{a['fw']:.2f}x{a['fh']:.2f} vs {b['fw']:.2f}x{b['fh']:.2f} deg")
    if a["parity"] != b["parity"]:
        return False, why + ", mirrored"
    if d > MAX_CENTRE_DEG or rot > MAX_ROT_DEG or field > MAX_FIELD_RATIO:
        return False, why
    return True, why


def agree(path_a: str, path_b: str, cache: dict | None = None) -> tuple[bool, str]:
    """(True, summary) when both photos are plate-solved and share a framing;
    (False, reason) otherwise. Unsolved counts as NOT agreeing: a slider that
    cannot be shown to match is not published as if it did."""
    a, b = framing(path_a, cache), framing(path_b, cache)
    if a is None or b is None:
        which = " and ".join(Path(p).name for p, g in ((path_a, a), (path_b, b))
                             if g is None)
        return False, f"not plate-solved: {which}"
    return compare(a, b)
