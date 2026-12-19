#!/usr/bin/env python3
"""Put a crosshair on every planet, not just the one that was placed by hand.

Why this exists
---------------
The observer, looking at the live site: "I noticed a bug on the site too
where the crosshairs would not work for certain images, it should work for
all."

It was not a drawing bug. A solar-system body has no fixed RA/Dec, so the
gallery cannot project one out of the catalogue the way it does for a
galaxy — it can only draw a marker that something wrote down for that
photograph. Exactly one had ever been written down, by hand, for Pluto. So
the crosshair worked on precisely one frame in the album and nowhere else.

This writes the rest of them, the same way that one was made:

  * the body's position comes from THE APP's own ephemeris — the JPL
    low-precision Keplerian elements in app.js, run through
    tools/planet_ephem.js rather than re-implemented here, so the album has
    one source for these numbers and not two that can drift;
  * the capture time comes from the photograph's EXIF, or from the
    timestamp its own filename carries, or from the telescope's frames for
    that night in the stash — the same place the Pluto callout's time came
    from;
  * the position is projected into the frame through that frame's own plate
    solve, gnomonic, the same transcription tools/build_families.py uses.

A HAND-PLACED CALLOUT IS NEVER OVERWRITTEN. Where one already exists this
prints how far the computed position lands from it, which is the useful
number: on Pluto the two agree to about an arcminute, and that agreement is
the reason to trust the computed ones anywhere else.

Frames that cannot be projected into
------------------------------------
Four of the eight fall back, for two different reasons. Jupiter's frame
does not solve — the disc is most of the exposure and there are too few
stars to make a quad. The other three have no capture time recoverable
anywhere: not in EXIF, not in the filename, and not in the stash, which
holds no frames for those nights at all, so there is no epoch to compute a
position for.

Both cases fall back to the FRAME CENTRE, recorded as
`"from": "mount-centre"` so it is never mistaken for astrometry. The justification is measured rather than assumed: the
Seestar centres what it tracks, and on Pluto — where we can check, because
that frame does solve — the computed position lands 1.7 arcmin from centre
in a frame 2.2 degrees across. That is the accuracy this fallback claims,
and it is enough to say which dot on a planet close-up.

Usage:
  python tools/build_planet_callouts.py               # write what is missing
  python tools/build_planet_callouts.py --dry-run     # say what it would write
  python tools/build_planet_callouts.py --overwrite   # replace hand-placed ones too
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from jsonfile import edit  # noqa: E402

PHOTOS_JSON = ROOT / "data" / "photos.json"
CATALOG_JSON = ROOT / "data" / "catalog.json"
ASTAP_JSON = ROOT / "data" / "astap_cache.json"
CALLOUTS_JSON = ROOT / "data" / "photo_callouts.json"
STASH = ROOT / "seestar_stash"
EPHEM = ROOT / "tools" / "planet_ephem.js"

# The observing site's own clock. Every filename the telescope writes is in
# local time; every ephemeris takes UTC. Getting this wrong moves a planet
# by hours of its own motion — for the Moon, most of a degree.
SITE_TZ = ZoneInfo("America/New_York")

# Their disc IS the frame: there is nothing to point at, and the Moon's
# hand-placed callouts already name what is beside it.
FRAME_FILLING = {"Moon", "Sun"}

TS_RE = re.compile(r"(\d{8})-(\d{6})")


def load_json(p: Path, default):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def project(ra_deg: float, dec_deg: float, wcs: dict):
    """(ra, dec) -> pixel, gnomonic through ASTAP's CD matrix.

    The same transcription as tools/build_families.py, Y flip included:
    ASTAP writes FITS convention (origin bottom-left), everything here
    counts from the top.
    """
    d = math.pi / 180
    ra, dec = ra_deg * d, dec_deg * d
    ra0, dec0 = wcs["crval"][0] * d, wcs["crval"][1] * d
    cos_c = (math.sin(dec0) * math.sin(dec)
             + math.cos(dec0) * math.cos(dec) * math.cos(ra - ra0))
    if cos_c <= 0:
        return None
    xi = math.cos(dec) * math.sin(ra - ra0) / cos_c / d
    eta = ((math.cos(dec0) * math.sin(dec)
            - math.sin(dec0) * math.cos(dec) * math.cos(ra - ra0)) / cos_c / d)
    cd = wcs["cd"]
    det = cd[0][0] * cd[1][1] - cd[0][1] * cd[1][0]
    if abs(det) < 1e-12:
        return None
    dx = (cd[1][1] * xi - cd[0][1] * eta) / det
    dy = (-cd[1][0] * xi + cd[0][0] * eta) / det
    return wcs["crpix"][0] + dx, wcs["image_size"][1] - (wcs["crpix"][1] + dy)


def local_to_utc(stamp: str) -> datetime:
    """'20260826-004550' (site local) -> aware UTC datetime."""
    t = datetime.strptime(stamp, "%Y%m%d-%H%M%S").replace(tzinfo=SITE_TZ)
    return t.astimezone(timezone.utc)


def capture_time(rel: str, entry: dict, obj_id: str) -> tuple[datetime | None, str]:
    """When this photograph was taken, in UTC, and where that came from."""
    ex = entry.get("exif") or {}
    raw = ex.get("captured_at")
    if raw:
        # "2026-06-22 01:53:00 +0000"
        try:
            t = datetime.strptime(raw.strip(), "%Y-%m-%d %H:%M:%S %z")
            return t.astimezone(timezone.utc), "exif"
        except ValueError:
            pass

    m = TS_RE.search(Path(rel).name)
    if m:
        return local_to_utc(f"{m.group(1)}-{m.group(2)}"), "filename"

    # The telescope's own frames for that night. This is where the Pluto
    # callout's time came from, and for a published render whose name kept
    # only a date it is the only place the hour survives.
    date = (entry.get("date") or "").replace("-", "")
    if date:
        stamps = []
        for folder in (STASH / obj_id, STASH / f"{obj_id}_sub"):
            if not folder.is_dir():
                continue
            for f in folder.iterdir():
                mm = TS_RE.search(f.name)
                if mm and mm.group(1) == date:
                    stamps.append(f"{mm.group(1)}-{mm.group(2)}")
        if stamps:
            stamps.sort()
            # The middle of the run: a stack's epoch is its midpoint, and
            # over a few minutes of planet motion any of them would do.
            return local_to_utc(stamps[len(stamps) // 2]), "stash"
    return None, "unknown"


def ephemeris(pairs: list[tuple[str, datetime]]) -> dict:
    """{(body, iso): {raDeg, decDeg}} from THE APP's own ephemeris."""
    if not pairs:
        return {}
    args = [[b, t.strftime("%Y-%m-%dT%H:%M:%SZ")] for b, t in pairs]
    out = subprocess.run(["node", str(EPHEM), "--json", json.dumps(args)],
                         capture_output=True, text=True, cwd=str(ROOT))
    if out.returncode != 0:
        raise SystemExit(f"planet_ephem.js failed:\n{out.stderr[:800]}")
    res = {}
    for row in json.loads(out.stdout or "[]"):
        if "error" not in row:
            res[(row["body"], row["when"])] = row
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--overwrite", action="store_true",
                    help="replace hand-placed callouts as well (they are "
                         "kept by default, and only compared against)")
    a = ap.parse_args()

    photos = load_json(PHOTOS_JSON, {}).get("byObject", {})
    catalog = {o["id"]: o for o in load_json(CATALOG_JSON, {}).get("objects", [])}
    solves = load_json(ASTAP_JSON, {})
    existing = (load_json(CALLOUTS_JSON, {}).get("byPath") or {})

    # Everything that moves, except the two whose disc is the frame.
    bodies = {oid for oid, o in catalog.items()
              if (o.get("catalog") == "Solar System" or o.get("computeAtRuntime"))
              and oid not in FRAME_FILLING}

    todo, when_of, why_of = [], {}, {}
    for obj_id in sorted(bodies & set(photos)):
        for e in photos[obj_id]:
            rel = e.get("path")
            if not rel:
                continue
            t, why = capture_time(rel, e, obj_id)
            # No time is not a reason to skip: it only rules out projecting
            # a computed position, and the centre fallback never needed one.
            todo.append((rel, obj_id, t))
            when_of[rel] = t
            why_of[rel] = why

    eph = ephemeris([(oid, t) for _, oid, t in todo if t is not None])

    written, kept, centred, outside = 0, 0, 0, 0
    updates: dict[str, dict] = {}

    for rel, obj_id, t in todo:
        row = (eph.get((obj_id, t.strftime("%Y-%m-%dT%H:%M:%SZ")))
               if t is not None else None)
        solve = (solves.get(rel) or {}).get("result") or {}
        size = solve.get("image_size") or [0, 0]
        source = "solve"
        if row and solve.get("solved") and size[0] and size[1]:
            p = project(row["raDeg"], row["decDeg"], solve)
            if p is None:
                continue
            xpct, ypct = (p[0] / size[0]) * 100.0, (p[1] / size[1]) * 100.0
            if not (0 <= xpct <= 100 and 0 <= ypct <= 100):
                # Computed to be outside this frame. Saying nothing is the
                # honest answer; a marker clamped to an edge would be a lie
                # about where the planet is.
                print(f"  - {obj_id:<9} computed outside the frame "
                      f"({xpct:.0f}%, {ypct:.0f}%) — no marker: {rel}")
                outside += 1
                continue
        else:
            # No solve, or no capture time to project with. The mount
            # centres what it tracks; see the module docstring for the
            # arcminute this claims and where it was measured.
            xpct = ypct = 50.0
            source = "mount-centre"
            centred += 1

        hand = existing.get(rel, {})
        old = next((c for c in hand.get("callouts", [])
                    if c.get("id") == obj_id), None)
        if old and not a.overwrite:
            dx = (old.get("xPct", 0) - xpct) / 100.0 * (size[0] or 1)
            dy = (old.get("yPct", 0) - ypct) / 100.0 * (size[1] or 1)
            scale = solve.get("scale_arcsec_per_pixel") or 0
            off = (math.hypot(dx, dy) * scale / 60.0) if scale else 0
            print(f"  = {obj_id:<9} hand-placed kept; computed lands "
                  f"{off:.1f}' away  ({why_of[rel]} time)")
            kept += 1
            continue

        rec = dict(hand)
        others = [c for c in rec.get("callouts", []) if c.get("id") != obj_id]
        rec["callouts"] = others + [{
            "id": obj_id,
            "xPct": round(xpct, 2),
            "yPct": round(ypct, 2),
            "isCenter": True,
            "from": source,
            "computedFor": (t.strftime("%Y-%m-%dT%H:%M:%SZ")
                            if t is not None else "unknown capture time"),
        }]
        updates[rel] = rec
        written += 1
        print(f"  + {obj_id:<9} {xpct:5.1f}% {ypct:5.1f}%  [{source}, "
              f"{why_of[rel]} time]  {rel}")

    print(f"\ncallouts written: {written}   hand-placed kept: {kept}   "
          f"centred for want of a solve: {centred}   outside frame: {outside}")

    if a.dry_run:
        print("(dry run — nothing written)")
        return 0
    if not updates:
        print("nothing to write")
        return 0

    def apply(d):
        d.setdefault("byPath", {})
        for rel, rec in updates.items():
            d["byPath"][rel] = rec
        d["byPath"] = dict(sorted(d["byPath"].items()))

    edit(CALLOUTS_JSON, apply)
    print(f"wrote {CALLOUTS_JSON.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
