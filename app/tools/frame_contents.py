#!/usr/bin/env python3
"""What is actually IN each frame — every catalogue object inside its footprint.

The album files one object per image, taken from the filename. A frame holds
more than that: M 8's 238-exposure stack has the Trifid in it too, and the
M 24 mosaic spans a field full of clusters. So "what is this a picture of"
and "what does this picture contain" are different questions, and only the
first was ever answered. On the sky dome, where frames of different objects
overlap the same sky, that is what makes them read as folding into one
another — nothing says which frame is showing what.

This answers the second question from the plate solves that already exist:
for every solved frame, project each catalogue object through that frame's
WCS and keep the ones that land inside it. Writes data/frame_contents.json:

    { "photos/M 8_2026-08-21_conditioned.jpg": {
        "centre": [270.9, -24.4],
        "field_deg": [1.99, 3.70],
        "contains": [ {"id": "NGC6523", "name": "Lagoon Nebula",
                       "type": "Nebula", "mag": 5.0,
                       "u": 0.51, "v": 0.62, "sep_deg": 0.08}, ... ] } }

`u`/`v` are fractional image coordinates, so a caller can label the object
where it actually sits in the frame rather than at the frame's centre.

Usage:
  python tools/frame_contents.py                 # write the file
  python tools/frame_contents.py --show "M 8"    # print one frame's contents
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "astap_cache.json"
OUT = ROOT / "data" / "frame_contents.json"

# Below this the catalogue is mostly anonymous galaxies that no viewer is
# looking for, and every wide frame would list hundreds. 13 keeps the things
# a person would name.
MAG_LIMIT = 13.0
# Objects with no magnitude at all (many nebulae, all constellations) are kept
# only if they are reasonably large — an unmeasured speck is noise here.
MIN_ARCMIN_IF_NO_MAG = 3.0


def load_catalogue() -> list[dict]:
    objs: list[dict] = []
    for name in ("openngc.json", "catalog.json"):
        p = ROOT / "data" / name
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        got = d.get("objects", d) if isinstance(d, dict) else d
        objs.extend(got if isinstance(got, list) else list(got.values()))
    # catalog.json is hand-curated and wins on a clash of ids.
    seen, out = set(), []
    for o in reversed(objs):
        i = str(o.get("id") or "")
        if not i or i in seen:
            continue
        seen.add(i)
        out.append(o)
    return out


def interesting(o: dict) -> bool:
    t = str(o.get("type") or "").lower()
    if "constellation" in t:
        return False              # a whole constellation is not "in" a frame
    m = o.get("magnitude")
    if isinstance(m, (int, float)):
        return m <= MAG_LIMIT
    size = o.get("majAxisArcmin") or o.get("size_arcmin") or 0
    try:
        return float(size) >= MIN_ARCMIN_IF_NO_MAG
    except (TypeError, ValueError):
        return False


def project(ra_deg, dec_deg, crval, cd_inv, size):
    """Sky -> fractional image coords through a TAN solve, or None if behind."""
    a0, d0 = math.radians(crval[0]), math.radians(crval[1])
    a, d = math.radians(ra_deg), math.radians(dec_deg)
    cosc = (math.sin(d0) * math.sin(d)
            + math.cos(d0) * math.cos(d) * math.cos(a - a0))
    if cosc <= 0:
        return None
    xi = math.cos(d) * math.sin(a - a0) / cosc
    eta = (math.cos(d0) * math.sin(d)
           - math.sin(d0) * math.cos(d) * math.cos(a - a0)) / cosc
    x, y = math.degrees(xi), math.degrees(eta)
    dx = cd_inv[0][0] * x + cd_inv[0][1] * y
    dy = cd_inv[1][0] * x + cd_inv[1][1] * y
    return (dx + size[0] / 2.0) / size[0], (dy + size[1] / 2.0) / size[1]


def invert2(m):
    det = m[0][0] * m[1][1] - m[0][1] * m[1][0]
    if abs(det) < 1e-18:
        return None
    return [[m[1][1] / det, -m[0][1] / det], [-m[1][0] / det, m[0][0] / det]]


def build() -> dict:
    cache = json.loads(CACHE.read_text(encoding="utf-8"))
    cat = [o for o in load_catalogue() if interesting(o)]
    out = {}
    for path, entry in cache.items():
        r = entry.get("result", {})
        if not r.get("solved"):
            continue
        crval, size, cd = r.get("crval"), r.get("image_size"), r.get("cd")
        scale = r.get("scale_arcsec_per_pixel")
        if not (crval and size and cd and scale):
            continue
        cd_inv = invert2(cd)
        if cd_inv is None:
            continue
        fw, fh = size[0] * scale / 3600.0, size[1] * scale / 3600.0
        reach = math.hypot(fw, fh) / 2.0 + 0.5      # cheap pre-filter
        hits = []
        for o in cat:
            try:
                ra = float(o["ra"]) * 15.0          # catalogue ra is in HOURS
                dec = float(o["dec"])
            except (KeyError, TypeError, ValueError):
                continue
            sep = math.hypot((ra - crval[0])
                             * math.cos(math.radians(crval[1])), dec - crval[1])
            if sep > reach:
                continue
            uv = project(ra, dec, crval, cd_inv, size)
            if uv is None:
                continue
            u, v = uv
            if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
                continue
            hits.append({
                "id": o.get("id"), "name": o.get("name") or o.get("id"),
                "type": o.get("type"), "mag": o.get("magnitude"),
                "u": round(u, 4), "v": round(v, 4), "sep_deg": round(sep, 3),
            })
        # Brightest first; unmagnituded objects last, largest of those first.
        hits.sort(key=lambda h: (h["mag"] is None,
                                 h["mag"] if h["mag"] is not None else 0,
                                 h["sep_deg"]))
        out[path] = {"centre": [round(crval[0], 4), round(crval[1], 4)],
                     "field_deg": [round(fw, 3), round(fh, 3)],
                     "contains": hits}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", default=None, help="print frames matching this")
    a = ap.parse_args()
    data = build()
    if a.show:
        n = 0
        for k, v in sorted(data.items()):
            if a.show.lower() not in k.lower():
                continue
            n += 1
            print(f"\n{k}\n  centre {v['centre']}  field "
                  f"{v['field_deg'][0]} x {v['field_deg'][1]} deg  "
                  f"— {len(v['contains'])} cataloged object(s)")
            for h in v["contains"][:14]:
                m = f"mag {h['mag']}" if h["mag"] is not None else "mag  -  "
                print(f"    {str(h['id']):10} {str(h['name'])[:26]:28}"
                      f"{str(h['type'])[:16]:18}{m:10} at u={h['u']:.2f} v={h['v']:.2f}")
        if not n:
            print(f"nothing matching {a.show!r}")
        return 0
    OUT.write_text(json.dumps(data, indent=1), encoding="utf-8")
    tot = sum(len(v["contains"]) for v in data.values())
    multi = sum(1 for v in data.values() if len(v["contains"]) > 1)
    print(f"wrote {OUT.relative_to(ROOT)} — {len(data)} solved frames, "
          f"{tot} object placements, {multi} frames holding more than one")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
