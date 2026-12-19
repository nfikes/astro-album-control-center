#!/usr/bin/env python3
"""What to call a frame the telescope could not name.

    python tools/field_identity.py 18.28 -16.7      # one pointing
    python tools/field_identity.py --folder Unknown_mosaic

THE PROBLEM
-----------
The Seestar names a folder after the object it THINKS it is on, and writes
"Unknown" whenever it cannot decide. Those folders arrive in the album with
no identity at all -- `deposit_inventory.py` prints `??` -- and an object
with no name cannot be filed, searched for, or put on a card. Tonight's drop
had 690 subs under one such folder.

THE RULE
--------
A frame is named for what is at its CENTRE:

  * a major catalogued object (Messier, NGC, IC, Caldwell) within
    NEAR_CENTRE_DEG of the middle, preferring the largest and most
    celebrated one rather than merely the closest -- M 18 sits nearer the
    centre of tonight's Sagittarius mosaic than M 17 does, but the frame is
    obviously a photograph of the Omega Nebula;

  * otherwise the coordinate itself: `Field 18h17m -16.7 deg`.

Mosaics are named as ONE object from the centre of the whole mosaic. They
are deliberately NOT split by pointing: a mosaic is a single photograph that
happens to have been captured in tiles, and taking it apart to satisfy a
naming rule would destroy the thing being named.

THE FORMAT IS NOT NEW
---------------------
`data/catalog.json` already carries eleven of these, added by hand:
`FLD1732N311` / `Field 17h32m +31.1 deg`. This reproduces that convention
exactly rather than inventing a second one -- including the typographic
minus (U+2212) in the name, which is what the existing entries use.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# How close to the middle a catalogued object must be to give the frame its
# name. 1.5 deg matches the tolerance deposit_inventory.py already uses to
# decide that two pointings are the same pointing.
NEAR_CENTRE_DEG = 1.5

# The catalogues whose names are worth borrowing. Stars, constellations and
# planets are deliberately absent: "Gamma Scuti" tells you less about a
# deep-sky frame than its coordinates do, and a constellation is not an
# object in a frame at all.
NAMING_CATALOGUES = {"messier", "ngc", "ic", "caldwell"}

# A field this close to one already in the catalogue IS that field. Without
# this, re-shooting the same patch a degree off mints FLD1827S077 beside the
# existing FLD1826S077 and the album grows two cards for one piece of sky.
# 1 deg is under a Seestar frame's own width, so nothing distinguishable is
# ever folded together.
FIELD_REUSE_DEG = 1.0

# Two tiles belong to the same mosaic when they are within this of another
# tile in it.
#
# Measured off the raw sub headers, not off deposit_inventory's pointing
# groups: those are already merged at 1.5 deg, so measuring them reports the
# grouping tolerance back at you (1.58-2.04 deg) rather than the telescope's
# behaviour. The real step across tonight's 589 subs -- 416 distinct
# pointings -- is a median of 0.12 deg and never more than 0.90. The gaps
# BETWEEN separate captures sharing the "Unknown" folder are 8 deg and up.
# 2.5 sits clear of both, and is applied to grouped pointings, which are
# themselves at least 1.5 deg apart.
TILE_LINK_DEG = 2.5

MINUS = "−"          # U+2212, as the existing catalogue entries use
DEGREE = "°"


# ── the coordinate identity ──────────────────────────────────────────────
def field_id(ra_hours: float, dec_deg: float) -> str:
    """`FLD1732N311` — the id form used by the entries already shipped."""
    ra_hours = ra_hours % 24
    hh = int(ra_hours)
    mm = int((ra_hours - hh) * 60)          # truncated, as the existing ids are
    hemi = "S" if dec_deg < 0 else "N"
    dd = round(abs(dec_deg), 1)
    return f"FLD{hh:02d}{mm:02d}{hemi}{int(round(dd * 10)):03d}"


def field_name(ra_hours: float, dec_deg: float) -> str:
    """`Field 17h32m +31.1°` — note the typographic minus, not a hyphen."""
    ra_hours = ra_hours % 24
    hh = int(ra_hours)
    mm = int((ra_hours - hh) * 60)
    d = round(dec_deg, 1)
    sign = MINUS if d < 0 else "+"
    return f"Field {hh:02d}h{mm:02d}m {sign}{abs(d):.1f}{DEGREE}"


# ── the sky ──────────────────────────────────────────────────────────────
def sep_deg(ra1_h: float, dec1: float, ra2_h: float, dec2: float) -> float:
    a, b = math.radians(ra1_h * 15), math.radians(dec1)
    c, d = math.radians(ra2_h * 15), math.radians(dec2)
    v = math.sin(b) * math.sin(d) + math.cos(b) * math.cos(d) * math.cos(a - c)
    return math.degrees(math.acos(max(-1.0, min(1.0, v))))


def centre_of(pointings: list[tuple[float, float, int]]) -> tuple[float, float]:
    """Weighted centre of several pointings, as (ra_hours, dec_deg).

    Averaged as unit vectors, not as numbers: a mosaic that straddles 0h
    would otherwise average to 12h — the exact opposite side of the sky.
    """
    x = y = z = 0.0
    for ra_h, dec, w in pointings:
        ra, d = math.radians(ra_h * 15), math.radians(dec)
        x += w * math.cos(d) * math.cos(ra)
        y += w * math.cos(d) * math.sin(ra)
        z += w * math.sin(d)
    if x == y == z == 0:
        return 0.0, 0.0
    ra = math.degrees(math.atan2(y, x)) % 360
    dec = math.degrees(math.atan2(z, math.hypot(x, y)))
    # Normalised into [0, 24) so a centre just below 0h reads "00h", not
    # "24h" -- which would print as an hour that does not exist.
    return (ra / 15.0) % 24, dec


# ── the catalogue ────────────────────────────────────────────────────────
def load_bodies() -> tuple[list[dict], set[str]]:
    """Every catalogued object, plus the ids the curated catalogue holds.

    Same merge order as tools/frame_contents.py: OpenNGC for coverage and
    angular size, the hand-curated catalog.json last so its names win.
    """
    def rows_of(name: str) -> list[dict]:
        p = ROOT / "data" / name
        if not p.exists():
            return []
        d = json.loads(p.read_text(encoding="utf-8"))
        got = d.get("objects", d) if isinstance(d, dict) else d
        rows = got if isinstance(got, list) else list(got.values())
        return [r for r in rows if isinstance(r, dict)]

    bodies: dict[str, dict] = {str(o["id"]): dict(o) for o in rows_of("openngc.json")
                              if o.get("id")}
    curated: set[str] = set()

    # The curated catalogue keeps the names the album uses, and almost never
    # a size. The sizes live in OpenNGC under a DIFFERENT id: "Omega Nebula"
    # is M17 here and NGC6618 there. Merging by id alone therefore leaves
    # every Messier object sizeless, and a sizeless object loses every
    # comparison of which one a frame is really of -- which is how the
    # Sagittarius mosaic first came out named for M 18 (6 arcmin, and not
    # what anyone photographed) over the Omega Nebula (12.6 arcmin, and
    # what everyone did). So aliases are followed, and the OpenNGC twin is
    # absorbed rather than left to compete under its own name.
    for o in rows_of("catalog.json"):
        i = str(o.get("id") or "")
        if not i:
            continue
        curated.add(i)
        entry = dict(o)
        twins = [str(a) for a in (o.get("aliases") or [])]
        for t in [i] + twins:
            twin = bodies.get(t)
            if twin is None or t == i:
                continue
            for k in ("majAxisArcmin", "minAxisArcmin", "magnitude",
                      "constellation", "ra", "dec"):
                if entry.get(k) is None and twin.get(k) is not None:
                    entry[k] = twin[k]
            del bodies[t]          # it is the same object, under two names
        old = bodies.get(i)
        if old:
            for k, v in old.items():
                if entry.get(k) is None and v is not None:
                    entry[k] = v
        bodies[i] = entry
    return list(bodies.values()), curated


def _size_arcmin(o: dict) -> float:
    for k in ("majAxisArcmin", "size_arcmin", "sizeArcmin"):
        v = o.get(k)
        try:
            if v is not None:
                return float(v)
        except (TypeError, ValueError):
            pass
    return 0.0


def major_near(ra_hours: float, dec_deg: float, bodies: list[dict],
               curated: set[str],
               radius_deg: float = NEAR_CENTRE_DEG) -> dict | None:
    """The object a human would say the frame is of, or None.

    Ranked by celebrity before proximity: curated first (that is the album's
    own list of things worth photographing), then by angular size, and only
    then by distance from the centre. Closest-wins would have called
    tonight's Sagittarius mosaic "M 18" — a 9-arcminute cluster 0.8 deg out —
    while the Omega Nebula sat 1.0 deg away filling the frame.
    """
    best = None
    for o in bodies:
        cat = str(o.get("catalog") or "").strip().lower()
        if cat not in NAMING_CATALOGUES:
            continue
        try:
            ra, dec = float(o["ra"]), float(o["dec"])
        except (KeyError, TypeError, ValueError):
            continue
        if ra > 24.5:                       # stored in degrees
            ra /= 15.0
        d = sep_deg(ra_hours, dec_deg, ra, dec)
        if d > radius_deg:
            continue
        key = (0 if str(o.get("id")) in curated else 1, -_size_arcmin(o), d)
        if best is None or key < best[0]:
            best = (key, o, d)
    if best is None:
        return None
    out = dict(best[1])
    out["_sep_deg"] = round(best[2], 3)
    return out


# ── the answer ───────────────────────────────────────────────────────────
def identify(ra_hours: float, dec_deg: float, bodies=None, curated=None,
             radius_deg: float = NEAR_CENTRE_DEG) -> dict:
    """(id, name, source) for a frame centred here."""
    if bodies is None:
        bodies, curated = load_bodies()
    hit = major_near(ra_hours, dec_deg, bodies, curated or set(), radius_deg)
    if hit:
        return {
            "id": str(hit.get("id")),
            "name": str(hit.get("name") or hit.get("id")),
            "source": "catalogue",
            "catalog": hit.get("catalog"),
            "sep_deg": hit.get("_sep_deg"),
            "ra": ra_hours, "dec": dec_deg,
        }
    known = existing_field(ra_hours, dec_deg, bodies)
    if known:
        return {
            "id": str(known.get("id")),
            "name": str(known.get("name") or known.get("id")),
            "source": "coordinates (already catalogued)",
            "catalog": "Field",
            "sep_deg": known.get("_sep_deg"),
            "ra": ra_hours, "dec": dec_deg,
        }
    return {
        "id": field_id(ra_hours, dec_deg),
        "name": field_name(ra_hours, dec_deg),
        "source": "coordinates",
        "catalog": "Field",
        "sep_deg": None,
        "ra": ra_hours, "dec": dec_deg,
    }


def existing_field(ra_hours: float, dec_deg: float, bodies: list[dict],
                   radius_deg: float = FIELD_REUSE_DEG) -> dict | None:
    """A Field already in the catalogue covering this patch of sky."""
    best = None
    for o in bodies:
        if str(o.get("catalog") or "").strip().lower() != "field":
            continue
        try:
            ra, dec = float(o["ra"]), float(o["dec"])
        except (KeyError, TypeError, ValueError):
            continue
        if ra > 24.5:
            ra /= 15.0
        d = sep_deg(ra_hours, dec_deg, ra, dec)
        if d <= radius_deg and (best is None or d < best[0]):
            best = (d, o)
    if best is None:
        return None
    out = dict(best[1])
    out["_sep_deg"] = round(best[0], 3)
    return out


def cluster_pointings(pointings: list[tuple[float, float, int]],
                      link_deg: float = TILE_LINK_DEG
                      ) -> list[list[tuple[float, float, int]]]:
    """Split (ra_hours, dec, weight) pointings into separate mosaics.

    This does NOT split a mosaic. It separates mosaics that were never one:
    the Seestar files every field it cannot name under "Unknown", so a single
    "Unknown_mosaic" folder can hold six unrelated captures made on six
    nights. Averaging those to one centre puts the name at a coordinate
    nobody photographed -- tonight's folder averaged to 18h21m -4.1 deg,
    which is empty sky between three regions.

    Tiles of one real mosaic are adjacent by construction, so single-link at
    a distance just above the tile step keeps every genuine mosaic whole.
    """
    groups = [[t] for t in pointings]
    merged = True
    while merged:
        merged = False
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                if any(sep_deg(a[0], a[1], b[0], b[1]) <= link_deg
                       for a in groups[i] for b in groups[j]):
                    groups[i] += groups[j]
                    del groups[j]
                    merged = True
                    break
            if merged:
                break
    return sorted(groups, key=lambda g: -sum(t[2] for t in g))


# ── reading a stash folder ───────────────────────────────────────────────
STASH = ROOT / "seestar_stash"


def pointings_of(folder: str, tol_deg: float = 1.5
                 ) -> list[tuple[float, float, int]]:
    """(RA hours, Dec deg, subs) for each pointing in a `<folder>_sub` dir.

    Pre-grouped at the same 1.5 deg deposit_inventory.py uses, so this and
    the Categorize report cannot describe the same folder differently.
    """
    from astropy.io import fits
    d = STASH / f"{folder}_sub"
    if not d.is_dir():
        d = STASH / folder
    if not d.is_dir():
        raise SystemExit(f"no such folder in the stash: {folder}")
    groups: list[list[float]] = []          # [ra_h, dec, n]
    for f in sorted(d.rglob("*.fit*")):
        try:
            h = fits.getheader(str(f))
            ra, dec = float(h["RA"]) / 15.0, float(h["DEC"])
        except Exception:
            continue
        for g in groups:
            if sep_deg(ra, dec, g[0], g[1]) < tol_deg:
                g[2] += 1
                break
        else:
            groups.append([ra, dec, 1])
    return [(g[0], g[1], g[2]) for g in groups]


def mosaics_of(folder: str) -> list[dict]:
    """One identity per mosaic in a folder. Splits nothing on disk."""
    bodies, curated = load_bodies()
    out = []
    for g in cluster_pointings(pointings_of(folder)):
        ra, dec = centre_of(g)
        d = identify(ra, dec, bodies, curated)
        d["subs"] = sum(t[2] for t in g)
        d["tiles"] = len(g)
        out.append(d)
    return out


# ── writing one back to the catalogue ────────────────────────────────────
def _constellation(ra_hours: float, dec_deg: float) -> str | None:
    """Whose constellation this field falls in, by IAU boundary."""
    try:
        from astropy.coordinates import SkyCoord, get_constellation
        import astropy.units as u
        return str(get_constellation(
            SkyCoord(ra=ra_hours * 15 * u.deg, dec=dec_deg * u.deg)))
    except Exception:
        return None


def register(ra_hours: float, dec_deg: float, dry_run: bool = False) -> dict:
    """Put a coordinate identity into data/catalog.json, once.

    Written through tools/jsonfile.py, which preserves this file's unusual
    indent=1 by round-trip detection. A plain json.dump here rewrote the
    whole 4,400-line catalogue for a four-entry change once already.

    An identity that resolves to a real object, or to a field already
    catalogued, is not added -- there is nothing to add.
    """
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parent))
    from jsonfile import edit

    bodies, curated = load_bodies()
    got = identify(ra_hours, dec_deg, bodies, curated)
    if got["source"] != "coordinates":
        return {**got, "added": False,
                "why": "already named — " + got["source"]}

    entry = {
        "id": got["id"],
        "aliases": [got["name"]],
        "name": got["name"],
        "catalog": "Field",
        "type": "Sky Field",
        "ra": round(ra_hours, 5),
        "dec": round(dec_deg, 4),
        "magnitude": None,
        "constellation": _constellation(ra_hours, dec_deg),
        "size_arcmin": None,
    }
    if dry_run:
        return {**got, "added": False, "why": "dry run", "entry": entry}

    def add(d):
        if any(o.get("id") == entry["id"] for o in d["objects"]):
            return
        d["objects"].append(entry)

    edit(str(ROOT / "data" / "catalog.json"), add)
    return {**got, "added": True, "entry": entry}


def selftest() -> int:
    """Check the rule against the entries a human already wrote by hand."""
    fails: list[str] = []

    def ok(name, cond, detail=""):
        print(f"  {'ok  ' if cond else 'FAIL'} {name}"
              f"{'  -- ' + str(detail) if detail else ''}")
        if not cond:
            fails.append(name)

    print("the coordinate format, against the entries already shipped:")
    cat = json.loads((ROOT / "data" / "catalog.json").read_text(encoding="utf-8"))
    rows = cat if isinstance(cat, list) else (cat.get("objects") or list(cat.values()))
    fields = [o for o in rows if str(o.get("catalog")) == "Field"
              and str(o.get("id", "")).startswith("FLD")]
    bad = [o for o in fields
           if field_id(float(o["ra"]), float(o["dec"])) != o["id"]]
    ok(f"every FLD id regenerates from its own coordinates ({len(fields)})",
       not bad, "; ".join(str(o["id"]) for o in bad[:3]))
    # Names too, except the one that carries an extra parenthetical.
    badn = [o for o in fields
            if field_name(float(o["ra"]), float(o["dec"])) != o["name"]
            and "(" not in str(o["name"])]
    ok("and so does every name", not badn,
       "; ".join(f'{o["id"]}: {o["name"]!r}' for o in badn[:3]))

    print("\n the format itself:")
    ok("a negative dec uses a typographic minus, not a hyphen",
       field_name(18.0, -13.6) == "Field 18h00m " + MINUS + "13.6" + DEGREE,
       field_name(18.0, -13.6))
    ok("RA minutes truncate", field_id(17.99, 0) == "FLD1759N000",
       field_id(17.99, 0))
    ok("dec rounds to a tenth", field_id(0, -18.089) == "FLD0000S181",
       field_id(0, -18.089))
    ok("RA wraps at 24h", field_id(24.5, 10) == "FLD0030N100", field_id(24.5, 10))

    print("\n a centre that straddles 0h:")
    ra, dec = centre_of([(23.9, 10.0, 1), (0.1, 10.0, 1)])
    ok("averages across the wrap, not to the far side of the sky",
       ra > 23.9 or ra < 0.1, f"{ra:.3f}h — 12h would be the bug")
    ok("and stays inside [0, 24)", 0 <= ra < 24, f"{ra:.3f}h")

    bodies, curated = load_bodies()

    print("\n which object names a frame:")
    got = identify(18.283, -16.7, bodies, curated)
    ok("the Sagittarius mosaic is the Omega Nebula, not nearer-but-smaller M18",
       got["name"] == "Omega Nebula", f'{got["id"]} {got["name"]}')
    got2 = identify(17.5, 31.1, bodies, curated)
    ok("empty sky falls back to its coordinates",
       got2["source"].startswith("coordinates"), got2["name"])
    # A bright star must never name a deep-sky frame.
    star = [o for o in bodies if str(o.get("catalog")).lower() in
            ("stars", "star", "variable star")]
    ok("stars and constellations are not naming catalogues",
       all(str(o.get("catalog", "")).lower() not in NAMING_CATALOGUES
           for o in star), f"{len(star)} star entries ignored")

    print("\n not minting a twin of a field already catalogued:")
    known = next(o for o in bodies if str(o.get("id")) == "FLD1826S077")
    kra = float(known["ra"]); kra = kra / 15.0 if kra > 24.5 else kra
    near = identify(kra + 0.02, float(known["dec"]) + 0.1, bodies, curated)
    ok("a centre a fraction off reuses the existing id",
       near["id"] == "FLD1826S077", near["id"])

    print("\n keeping mosaics whole:")
    # A 3x3 grid at the measured 1.8 deg step is ONE mosaic.
    grid = [(18.0 + (i % 3) * 0.12, -16.0 + (i // 3) * 1.8, 10) for i in range(9)]
    ok("a contiguous grid stays one mosaic",
       len(cluster_pointings(grid)) == 1, f"{len(cluster_pointings(grid))} group(s)")
    # The same grid plus a capture 50 deg away is two.
    ok("a capture in another part of the sky is a second mosaic",
       len(cluster_pointings(grid + [(17.5, 31.1, 10)])) == 2)
    ok("and the bigger one is reported first",
       sum(t[2] for t in cluster_pointings(grid + [(17.5, 31.1, 10)])[0]) == 90)

    print()
    if fails:
        print(f"{len(fails)} FAILED: " + "; ".join(fails[:5]))
        return 1
    print("all field-identity checks passed")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ra", nargs="?", type=float, help="RA in hours")
    ap.add_argument("dec", nargs="?", type=float, help="Dec in degrees")
    ap.add_argument("--radius", type=float, default=NEAR_CENTRE_DEG,
                    help=f"how near the centre counts (default {NEAR_CENTRE_DEG} deg)")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--selftest", action="store_true",
                    help="check the rule against the hand-written entries")
    ap.add_argument("--folder", default=None,
                    help="a stash folder; names each mosaic it holds")
    ap.add_argument("--register", action="store_true",
                    help="write new coordinate identities into "
                         "data/catalog.json")
    ap.add_argument("--dry-run", action="store_true",
                    help="with --register: show the entries, write nothing")
    a = ap.parse_args()
    if a.selftest:
        return selftest()

    if a.folder:
        found = mosaics_of(a.folder)
        print(f"{a.folder}: {len(found)} mosaic(s)")
        for d in found:
            print(f"  {d['subs']:4d} subs {d['tiles']:2d} tile(s)  "
                  f"{d['id']:12s} {d['name']:24s} [{d['source']}]")
            if a.register:
                r = register(d["ra"], d["dec"], a.dry_run)
                if r.get("added"):
                    print(f"       added to catalog.json"
                          f" ({r['entry']['constellation'] or 'no constellation'})")
                elif a.dry_run and r.get("entry"):
                    print(f"       would add: {json.dumps(r['entry'], ensure_ascii=False)}")
                else:
                    print(f"       not added — {r.get('why')}")
        return 0

    if a.ra is None or a.dec is None:
        ap.error("give RA (hours) and Dec (degrees), or --folder")
    if a.register:
        r = register(a.ra, a.dec, a.dry_run)
        if r.get("added"):
            print(f"added {r['id']}  {r['name']}")
        elif a.dry_run and r.get("entry"):
            print(f"would add: {json.dumps(r['entry'], ensure_ascii=False)}")
        else:
            print(f"not added — {r.get('why')}")
        return 0
    got = identify(a.ra, a.dec, radius_deg=a.radius)
    if a.json:
        print(json.dumps(got))
    else:
        why = (f"{got['catalog']} {got['sep_deg']} deg from centre"
               if got["source"] == "catalogue" else "no major object near centre")
        print(f"{got['id']:14s} {got['name']}   ({why})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
