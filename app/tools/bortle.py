#!/usr/bin/env python3
"""Bortle class for a latitude/longitude, offline.

Why offline
-----------
There is no free, key-less light-pollution API to depend on. NOAA's ArcGIS
server carries no VIIRS night-lights service; lightpollutionmap and BortleBuddy
are interactive maps with a `?lat=&lng=` URL and no documented endpoint; the
VIIRS source at EOG needs registration. An observing site is also exactly where
a network dependency is least likely to work, so the data is bundled.

The data
--------
`data/lightpollution/world2025.png` — David Lorenz's 2025 world light-pollution
atlas, itself derived from VIIRS. It is a PALETTE image with 15 discrete
brightness classes, so sampling it is an exact class lookup rather than a colour
match against a photograph. 14400 x 5600 at 0.025 deg/px, about 2.8 MB.

    https://djlorenz.github.io/astronomy/lp2025/

Projection, established by measurement, not assumption
-------------------------------------------
Equirectangular, longitude -180..180, latitude **+75..-65** — the usual VIIRS
span, not a full -90..90. That was determined by sampling sites whose darkness
is not in question and checking which assumption produced sense:

    site                assumed +75..-65     assumed +/-90
    Times Square        class 14 (brightest) class 2 (darkest)   <- wrong
    Central London      class 14 (brightest) class 7
    Cherry Springs SP   class 3  (dark)      class 8
    Central Sahara      class 2  (darkest)   class 2
    Mid-Pacific         class 2  (darkest)   class 2

Only the first column is coherent, and it is coherent at both extremes.

The Bortle mapping is APPROXIMATE
---------------------------------
The atlas measures artificial sky brightness; Bortle is a visual scale. The
mapping below is monotonic across the 15 classes and anchored at three sites
whose class is not in dispute — Sahara/Pacific (darkest, Bortle 1), Cherry
Springs State Park (a designated dark-sky park, widely reported Bortle 2), and
Times Square (Bortle 9). Between those anchors it interpolates, so a returned
value can reasonably be one class off. Treat it as "which end of the scale am I
at", not as a measurement, and it stays a starting point the observer can
override — which is why the app keeps the manual control.

Usage:
    python tools/bortle.py 41.6628 -77.8261      # Cherry Springs State Park (a reference site)
    from tools.bortle import bortle_for
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ATLAS = ROOT / "data" / "lightpollution" / "world2025.png"

LON_MIN, LON_MAX = -180.0, 180.0
LAT_MAX, LAT_MIN = 75.0, -65.0

# Palette indices ordered DARKEST -> BRIGHTEST. Read off the palette itself
# rather than assumed: the file stores them in an arbitrary order, so index 2
# is black and index 14 is white.
CLASS_ORDER = [2, 0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]

# rank (0 = darkest of 15) -> Bortle. Monotonic, anchored as described above.
RANK_TO_BORTLE = [1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 7, 8, 8, 9]

_atlas = None


def _load():
    global _atlas
    if _atlas is None:
        from PIL import Image
        im = Image.open(ATLAS)
        if im.mode != "P":
            raise SystemExit(f"{ATLAS} is mode {im.mode}, expected palette 'P'")
        _atlas = im
    return _atlas


def sample_class(lat: float, lon: float) -> int | None:
    """Palette index at a coordinate, or None if outside the atlas."""
    if not (LAT_MIN <= lat <= LAT_MAX):
        return None
    lon = ((lon + 180.0) % 360.0) - 180.0
    im = _load()
    W, H = im.size
    x = int((lon - LON_MIN) / (LON_MAX - LON_MIN) * W)
    y = int((LAT_MAX - lat) / (LAT_MAX - LAT_MIN) * H)
    x = min(max(x, 0), W - 1)
    y = min(max(y, 0), H - 1)
    return int(im.getpixel((x, y)))


def bortle_for(lat: float, lon: float) -> dict:
    """{'bortle': 1-9, 'rank': 0-14, 'class': palette index} or an error dict.

    `rank` is the honest quantity — it is what the atlas actually stores.
    `bortle` is the interpretation, and is reported alongside so a caller can
    show the atlas class if it would rather not commit to the visual scale.
    """
    idx = sample_class(lat, lon)
    if idx is None:
        return {"error": f"latitude {lat} is outside the atlas "
                         f"({LAT_MIN}..{LAT_MAX})"}
    if idx not in CLASS_ORDER:
        return {"error": f"unexpected palette index {idx}"}
    rank = CLASS_ORDER.index(idx)
    return {
        "bortle": RANK_TO_BORTLE[rank],
        "rank": rank,
        "ranks": len(CLASS_ORDER),
        "class": idx,
        "source": "Lorenz 2025 world atlas (VIIRS)",
        "approximate": True,
    }


# Sites used to anchor and check the mapping. Kept in the module so the
# calibration is runnable, not a claim in a comment.
REFERENCE = [
    ("Central Sahara",        23.4162,  12.0000, 1),
    ("Mid-Pacific",            0.0000, -140.0000, 1),
    ("Cherry Springs SP",     41.6628, -77.8261, 2),
    ("Times Square NYC",      40.7580, -73.9855, 9),
    ("Central London",        51.5074,  -0.1278, 9),
]


def self_test() -> int:
    print(f"{'site':22s} {'lat':>9s} {'lon':>10s} {'class':>6s} {'rank':>5s} "
          f"{'bortle':>7s} {'expect':>7s}")
    print("-" * 74)
    bad = 0
    for name, la, lo, exp in REFERENCE:
        r = bortle_for(la, lo)
        got = r.get("bortle")
        ok = got is not None and abs(got - exp) <= 1
        if not ok:
            bad += 1
        print(f"{name:22s} {la:9.4f} {lo:10.4f} {r.get('class','-'):>6} "
              f"{r.get('rank','-'):>5} {str(got):>7s} {exp:>7d}"
              f"{'' if ok else '   <== OFF BY MORE THAN 1'}")
    print(f"\n{len(REFERENCE) - bad}/{len(REFERENCE)} within one class")
    return 1 if bad else 0


def main() -> int:
    if len(sys.argv) == 2 and sys.argv[1] == "--self-test":
        return self_test()
    if len(sys.argv) != 3:
        print(__doc__.split("Usage:")[-1].strip())
        return 2
    r = bortle_for(float(sys.argv[1]), float(sys.argv[2]))
    print(json.dumps(r, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
