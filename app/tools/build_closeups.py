#!/usr/bin/env python3
"""Cut a close-up of every object too small to admire at page size.

Why this exists
---------------
From the observer's list:

    "Add a button called (close up) that replaces (s) that provides a close
    up image of some objects that are pretty small and image compression
    the website requires gets in the way of admiring them."

A published photograph is downscaled and JPEG-compressed so the site stays
small — a cold visitor downloads 0.74 MB before anything paints, and that
budget is the reason the album is usable on a phone. It is also why a
planetary nebula 40 arcseconds across arrives as a smudge forty pixels
wide: the compression is spending its bits on four thousand pixels of empty
sky around it.

So the small objects get a second image: a crop taken from the album's own
full-size photograph at 1:1, around the object and nothing else. The same
number of bits now describes only the part anyone wants to look at.

How the box is chosen
---------------------
From the plate solve and the catalogue, not by eye:

  * the object's position comes from its own solve (`data/astap_cache.json`)
    projected through the WCS, or from a hand-placed callout
    (`data/photo_callouts.json`) for a body that moves and therefore has no
    catalogue position — which is the only way Pluto can be found at all;
  * its SIZE comes from the catalogue's major axis in arcminutes and the
    solve's arcseconds per pixel;
  * the crop is that size with room around it (CROP_FACTOR), never smaller
    than MIN_CROP_PX so a tiny target still arrives as a real picture, and
    it is clamped inside the frame rather than padded.

A crop is only written when the object really is small in its frame — over
BIG_FRACTION of the short side and there is nothing to reveal, because the
photograph already is the close-up.

Output: `photos/Closeups/Closeup_<objId>.jpg` and `data/closeups.json`.
publish.py copies them beside the hand-made screenshots, so both appear
behind the one "Close up" button.

Usage:
  python tools/build_closeups.py                # write what is missing
  python tools/build_closeups.py --all          # redo every crop
  python tools/build_closeups.py --dry-run      # say what it would cut
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

PHOTOS_JSON = ROOT / "data" / "photos.json"
CATALOG_JSON = ROOT / "data" / "catalog.json"
OPENNGC_JSON = ROOT / "data" / "openngc.json"
ASTAP_JSON = ROOT / "data" / "astap_cache.json"
CALLOUTS_JSON = ROOT / "data" / "photo_callouts.json"
OUT_DIR = ROOT / "photos" / "Closeups"
OUT_JSON = ROOT / "data" / "closeups.json"

# How much sky to keep around the object, as a multiple of its major axis.
# Four shows the object and its immediate neighbourhood: three is too tight
# to see what it sits in, and five is the original photograph again.
CROP_FACTOR = 4.0
# The smallest box worth cutting, and it sets the LARGEST enlargement:
# OUT_PX / this = 2x, no more. A 220 px box was tried first, which for a
# seven-pixel planetary on a nine-sub stack meant 4.5x — and 4.5x of a thin
# stack is a screenful of magnified noise with the object no easier to see.
# A close-up should reveal pixels that the page's downscale was throwing
# away, not invent ones that were never there.
MIN_CROP_PX = 500
# The largest. Past this a crop is a megabyte in the deploy and no more
# legible on the screen anyone will look at it on.
MAX_CROP_PX = 1600
# Every close-up is delivered at this size, whatever box it was cut from.
# A box smaller than this is ENLARGED, which adds no information and is
# not meant to: the information is already in the album's full-resolution
# photograph, and what stops anyone seeing it is the downscale the page
# needs. This shows those same pixels at a size a person can look at.
OUT_PX = 1000
# A body placed by hand has no catalogue size — a planet is a point at
# this focal length — so its box is fixed: wide enough to recognise the
# field around it, tight enough to say which dot.
CALLOUT_BOX_PX = 600
# An object filling more than this of the frame's short side is already the
# picture; a crop of it reveals nothing.
BIG_FRACTION = 0.28
# What a crop is saved at. High, because the entire point is to stop
# spending the compression budget on empty sky.
JPEG_QUALITY = 92

HEADER = (
    "Close-up crops, cut at 1:1 from the album's own photographs around "
    "objects too small to admire at page size. Written by "
    "tools/build_closeups.py; the box comes from each object's plate solve "
    "and its catalogue size, never from eye. The website build copies these beside "
    "the hand-made screenshots so both sit behind the Close up button."
)


def load_catalog() -> dict:
    cat = json.loads(CATALOG_JSON.read_text(encoding="utf-8")).get("objects", [])
    by_id = {}
    for o in cat:
        by_id[o["id"]] = o
    if OPENNGC_JSON.exists():
        try:
            extra = json.loads(OPENNGC_JSON.read_text(encoding="utf-8"))
            for o in extra.get("objects", []):
                cur = by_id.get(o["id"])
                if cur is None:
                    by_id[o["id"]] = o
                else:
                    # The curated entry wins, but OpenNGC often carries the
                    # size the curated one leaves out.
                    for k in ("majAxisArcmin", "minAxisArcmin", "type"):
                        if k not in cur and k in o:
                            cur[k] = o[k]
        except (OSError, ValueError):
            pass
    return by_id


def project(ra_deg: float, dec_deg: float, wcs: dict):
    """(ra, dec) -> pixel, gnomonic through ASTAP's CD matrix.

    The same transcription as tools/build_families.py, including its Y flip:
    ASTAP writes FITS convention (origin bottom-left) and everything here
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


def place(rel: str, obj_id: str, obj: dict, solves: dict, callouts: dict):
    """Where the object is in this photograph, and how big, in PIXELS of
    the photograph as it sits on disk.

    Returns (cx, cy, size_px, why) or None. Positions arrive as fractions of
    the frame so the caller can apply them to the real file, whose size may
    differ from the solve's.
    """
    rec = (callouts.get("byPath") or {}).get(rel) or {}
    for c in rec.get("callouts") or []:
        if c.get("id") == obj_id and isinstance(c.get("xPct"), (int, float)):
            # A body that moves: its place was computed for the capture
            # time and written down. No solve is involved, and no catalogue
            # size either — a planet is a point at this focal length.
            return (c["xPct"] / 100.0, c["yPct"] / 100.0, None, "callout")

    solve = (solves.get(rel) or {}).get("result") or {}
    if not solve.get("solved"):
        return None
    size = solve.get("image_size") or [0, 0]
    if not size[0] or not size[1]:
        return None
    ra, dec = obj.get("ra"), obj.get("dec")
    if not isinstance(ra, (int, float)) or not isinstance(dec, (int, float)):
        return None
    p = project(ra * 15.0, dec, solve)
    if not p:
        return None
    px, py = p
    if not (0 <= px <= size[0] and 0 <= py <= size[1]):
        return None
    maj = obj.get("majAxisArcmin")
    scale = solve.get("scale_arcsec_per_pixel") or 0
    size_px = None
    if isinstance(maj, (int, float)) and maj > 0 and scale > 0:
        size_px = (maj * 60.0) / scale
    return (px / size[0], py / size[1],
            (size_px / size[0]) if size_px else None, "solve")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="redo every crop")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    photos = json.loads(PHOTOS_JSON.read_text(encoding="utf-8")).get("byObject", {})
    catalog = load_catalog()
    solves = json.loads(ASTAP_JSON.read_text(encoding="utf-8")) if ASTAP_JSON.exists() else {}
    callouts = json.loads(CALLOUTS_JSON.read_text(encoding="utf-8")) if CALLOUTS_JSON.exists() else {}

    out: dict[str, dict] = {}
    cut = skipped_big = skipped_noplace = skipped_pointlike = 0

    for obj_id, entries in photos.items():
        obj = catalog.get(obj_id)
        if not obj:
            continue
        # The deepest conditioned photo if there is one, else the first.
        best = None
        for e in entries:
            if (e.get("device") or "").lower() == "conditioned":
                best = e
                break
        best = best or (entries[0] if entries else None)
        if not best or not best.get("path"):
            continue
        rel = best["path"]
        src = ROOT / rel
        if not src.exists():
            continue

        found = place(rel, obj_id, obj, solves, callouts)
        if not found:
            skipped_noplace += 1
            continue
        fx, fy, fsize, why = found

        # A crop needs a reason to exist: a real angular size. A galaxy, a
        # planetary nebula, a small cluster — something with STRUCTURE that
        # the page's compression is flattening and that a 1:1 cut brings
        # back. A point source is not that: a close-up of one dot is one
        # dot in a smaller square. Without this rule the first run cut 151
        # crops, most of them stars, and put every one in the deploy.
        #
        # A BODY THAT MOVES no longer qualifies either. It used to, on the
        # grounds that the crop shows WHICH dot, but the results were the
        # argument against it — the observer, 2026-09-20:
        #
        #     "Planets probably don't need close ups. Since we have the
        #      exact locations of galaxies those are better for closeups."
        #
        # And they are worse than they look. A hand-placed body has no
        # catalogue size, so its box fell through to a FIXED 600 px — the
        # exact mistake this module's CROP_FACTOR was written to fix — and
        # Saturn's disc is 34 px in its frame. It arrived as a 60 px
        # ellipse in a 1000 px square, off-centre, because the callout it
        # was cut around is the frame CENTRE and the planet is up to 126 px
        # away from that. Cropping tighter would break the 2x rule above,
        # which is worth more than these four crops.
        if not fsize:
            skipped_pointlike += 1
            continue

        with Image.open(src) as im:
            W, H = im.size
            short = min(W, H)
            obj_px = (fsize * W) if fsize else 0.0
            if obj_px and obj_px > BIG_FRACTION * short:
                skipped_big += 1
                continue
            # The box follows the OBJECT. A fixed box was the first
            # version's mistake: 700 px around a seven-pixel planetary is
            # a seven-pixel planetary.
            box = (obj_px * CROP_FACTOR) if obj_px else CALLOUT_BOX_PX
            box = max(MIN_CROP_PX, min(box, MAX_CROP_PX, short * 0.95))
            half = box / 2.0
            cx, cy = fx * W, fy * H
            left = int(round(max(0, min(W - box, cx - half))))
            top = int(round(max(0, min(H - box, cy - half))))
            right, bottom = int(round(left + box)), int(round(top + box))
            if right - left < 64 or bottom - top < 64:
                skipped_noplace += 1
                continue
            name = f"Closeup_{obj_id}.jpg"
            dst = OUT_DIR / name
            if dst.exists() and not a.all:
                out[obj_id] = {"path": f"photos/Closeups/{name}",
                               "source": rel, "from": why}
                continue
            if not a.quiet:
                mag = OUT_PX / max(1, right - left)
                print(f"  {obj_id:<14} {why:<8} {right-left}px box -> "
                      f"{OUT_PX}px  ({mag:.1f}x)  {rel}")
            if not a.dry_run:
                OUT_DIR.mkdir(parents=True, exist_ok=True)
                cropped = im.convert("RGB").crop((left, top, right, bottom))
                # LANCZOS in both directions: enlarging a small box is the
                # whole point for the smallest objects, and shrinking a
                # large one keeps the deploy honest about its size.
                cropped = cropped.resize((OUT_PX, OUT_PX), Image.LANCZOS)
                cropped.save(dst, "JPEG", quality=JPEG_QUALITY,
                             subsampling=0, optimize=True)
            out[obj_id] = {"path": f"photos/Closeups/{name}",
                           "source": rel, "from": why,
                           "boxPx": right - left,
                           "magnification": round(OUT_PX / max(1, right - left), 2)}
            cut += 1

    print(f"close-ups cut: {cut}   already present: {len(out) - cut}")
    print(f"  skipped — already fills its frame: {skipped_big}   "
          f"point source, nothing to enlarge: {skipped_pointlike}   "
          f"no position: {skipped_noplace}")

    # A crop nothing refers to any more is deleted, not left lying in the
    # deploy. The rule that cuts them can change — it just did, when bodies
    # that move stopped qualifying — and without this the four planetary
    # crops would stay on disk, ship to the live site, and be findable by
    # anyone reading a directory listing while the album no longer offers
    # them anywhere. Only this tool's own output is ever removed: the name
    # pattern is the one it writes, in the directory it owns.
    orphans = []
    if OUT_DIR.is_dir():
        live = {Path(r["path"]).name for r in out.values()}
        for f in sorted(OUT_DIR.glob("Closeup_*.jpg")):
            if f.name not in live:
                orphans.append(f)

    if a.dry_run:
        print("(dry run — nothing written)")
        for f in orphans:
            print(f"  would remove (nothing refers to it): {f.name}")
        return 0

    for f in orphans:
        f.unlink()
        print(f"  removed (nothing refers to it): {f.name}")

    OUT_JSON.write_text(
        json.dumps({"note": HEADER, "byObjId": dict(sorted(out.items()))},
                   ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {OUT_JSON.relative_to(ROOT)} ({len(out)} objects)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
