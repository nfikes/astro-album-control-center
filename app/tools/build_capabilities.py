#!/usr/bin/env python3
"""One record per published image, saying exactly what that image supports.

Why this exists
---------------
The observer found four faults in one sitting and they were all the same
fault: the page offers a control and then cannot honour it. Circles that do
nothing. Circles computed from a DIFFERENT photograph's plate solve. A vote
that lands on a photograph other than the one in view. A "Goto Sky Dome"
button on a frame that cannot be placed, which then flies somewhere else.

(That third one was first read as "the vote should belong to the picture",
and the id was made per-image. The observer settled it the other way on
2026-09-20: the vote belongs to the OBJECT, and what had to be fixed was
only that it follows what is on screen. See voteId below.)

    "If I share this website with thousands of people, under the scrutiny
    of everyone, this website would be picked apart for errors."

The common cause is that the unit of truth was the OBJECT and the unit on
screen is the IMAGE. A target has four photographs; they have different
framings, different plate solves, and three of them are not what you are
looking at.

So each published image gets a record, written here, and the client renders
a control if and only if the record says so. No projection at runtime, no
fallback chains, no inference from a sibling.

What a record says
------------------
    objId      the target this image belongs to
    voteId     the OBJECT this image is shown as — the family where
               there is one — so every view of one subject collects
               one number instead of splitting its support
    solved     does THIS image have a plate solve
    skyDome    can THIS image be placed on the sky (never a sibling)
    closeUp    the crop, or null
    wikipedia  a CONFIRMED article URL, or null
    inFrame    bodies in THIS image, at THIS image's coordinates, capped
    focusPct   where the subject matter actually is, for cropping

Everything is computed from data already in the repo — `astap_cache.json`
for solves, the catalogue for positions and sizes, `closeups.json`,
`photo_callouts.json` for bodies that move. The one thing that reaches the
network is the Wikipedia check, and it is cached in the output so it runs
once per object ever.

Usage:
  python tools/build_capabilities.py
  python tools/build_capabilities.py --no-wiki     # skip the network check
  python tools/build_capabilities.py --dry-run
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
import os as _os_aw
import sys as _sys_aw
if _os_aw.path.join(str(ROOT), "tools") not in _sys_aw.path:
    _sys_aw.path.append(_os_aw.path.join(str(ROOT), "tools"))
from jsonfile import atomic_write_text  # noqa: E402 -- one crash-safe writer for data files (watertight 12-18)
sys.path.insert(0, str(ROOT / "tools"))

PHOTOS_JSON = ROOT / "data" / "photos.json"
CATALOG_JSON = ROOT / "data" / "catalog.json"
OPENNGC_JSON = ROOT / "data" / "openngc.json"
ASTAP_JSON = ROOT / "data" / "astap_cache.json"
CALLOUTS_JSON = ROOT / "data" / "photo_callouts.json"
CLOSEUPS_JSON = ROOT / "data" / "closeups.json"
SHOWCASE_JSON = ROOT / "data" / "showcase.json"
VIEWS_JSON = ROOT / "data" / "view_index.json"
FAMILIES_JSON = ROOT / "data" / "families.json"
OUT_JSON = ROOT / "data" / "capabilities.json"

# The in-frame row is a fixed 5 x 10 grid. What does not fit is not shown:
# a control that reflows the page under the reader is worse than a control
# that is absent, and this row was the page's last remaining source of
# vertical jitter during a slideshow.
IN_FRAME_CAP = 50

# A body smaller than this fraction of the frame's short edge is a dot with
# a label, not something a circle helps anyone find. Matches the gallery's
# own long-standing rule for what is worth labelling.
MIN_BODY_FRAC = 0.004

USER_AGENT = "astro-album-control-center/1.0 (+https://github.com/nfikes/astro-album-control-center)"

HEADER = (
    "What each PUBLISHED IMAGE supports — its own plate solve, its own "
    "bodies in frame, whether it can be placed on the sky, its close-up, "
    "its confirmed Wikipedia article, and the id a vote for it carries. "
    "The gallery renders a control if and only if the record for the image "
    "ON SCREEN says it is supported; it does not project, infer, or fall "
    "back to a sibling photograph. Written by tools/build_capabilities.py. "
    "Keyed by ORIGINAL path; the website build rewrites the keys to the published "
    "paths, as it does for photo_options.json."
)


def load(p: Path, default):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def load_catalog() -> dict:
    by_id = {}
    for o in load(CATALOG_JSON, {}).get("objects", []):
        by_id[o["id"]] = o
    for o in load(OPENNGC_JSON, {}).get("objects", []):
        cur = by_id.get(o["id"])
        if cur is None:
            by_id[o["id"]] = o
        else:
            for k in ("majAxisArcmin", "minAxisArcmin", "type", "name",
                      "magnitude"):
                if k not in cur and k in o:
                    cur[k] = o[k]
    return by_id


def project(ra_deg: float, dec_deg: float, wcs: dict):
    """(ra, dec) -> pixel, gnomonic through ASTAP's CD matrix.

    The same transcription as build_families.py and build_closeups.py, Y
    flip included: ASTAP writes FITS convention (origin bottom-left) and
    everything here counts from the top.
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


def wiki_title(obj_id: str, name: str) -> str:
    """The title Wikipedia would use, before checking that it exists."""
    m = re.match(r"^M\s*(\d+)$", obj_id, re.I)
    if m:
        return f"Messier {m.group(1)}"
    m = re.match(r"^(NGC|IC)\s*(\d+)$", obj_id, re.I)
    if m:
        return f"{m.group(1).upper()} {m.group(2)}"
    return (name or "").strip() or obj_id


WIKI_BATCH = 50          # the MediaWiki API's own limit per query


def wiki_lookup_all(titles: list[str], cache: dict) -> dict:
    """Confirm a batch of article titles. Returns {title: url or None}.

    IN BULK, because the first version asked once per object as fast as it
    could and Wikipedia answered 429 after twenty-six of them. 166 objects
    is four requests.

    AND A REFUSAL IS NOT AN ANSWER. Anything that is not a reply about that
    specific title — a 429, a timeout, a DNS failure — leaves the title
    UNKNOWN and out of the cache, so the next run asks again. Writing "no
    article" for Arcturus because the server was busy is the kind of error
    that survives forever and looks like a considered decision.

    A redirect is followed (M 31 -> Andromeda Galaxy). A disambiguation
    page is refused, and so is a redirect that lands on a LIST — both are
    Wikipedia saying "no article for this", and a link to a table of a
    thousand rows is worse than no link.
    """
    want = [t for t in dict.fromkeys(titles) if t and t not in cache]
    for i in range(0, len(want), WIKI_BATCH):
        chunk = want[i:i + WIKI_BATCH]
        api = ("https://en.wikipedia.org/w/api.php?action=query&redirects=1"
               "&prop=pageprops&format=json&formatversion=2&titles="
               + urllib.parse.quote("|".join(chunk), safe="|"))
        try:
            req = urllib.request.Request(api, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=25) as r:
                data = json.loads(r.read().decode("utf-8"))
        except (urllib.error.URLError, ValueError, TimeoutError) as exc:
            print(f"  ! Wikipedia did not answer for {len(chunk)} title(s) "
                  f"({exc}) — left unknown, not recorded as absent")
            continue

        q = data.get("query") or {}
        # Requested title -> the title the API actually looked up.
        alias = {}
        for kind in ("normalized", "redirects"):
            for m in q.get(kind) or []:
                alias[m.get("from")] = m.get("to")

        def final(t):
            seen = set()
            while t in alias and t not in seen:
                seen.add(t)
                t = alias[t]
            return t

        by_title = {p.get("title"): p for p in q.get("pages") or []}
        for t in chunk:
            page = by_title.get(final(t))
            if page is None:
                cache[t] = None                     # answered: not there
                continue
            if page.get("missing"):
                cache[t] = None
                continue
            if "disambiguation" in (page.get("pageprops") or {}):
                cache[t] = None
                continue
            real = page.get("title") or t
            # A LIST is not an article about this object. NGC 6743 redirects
            # to "List of NGC objects (6001-7000)", a table of a thousand
            # rows, and the album was linking to it as though it said
            # something about NGC 6743. The redirect is Wikipedia's way of
            # saying "there is no article for this", and it has to be read
            # that way rather than followed.
            if real.lower().startswith("list of"):
                cache[t] = None
                continue
            cache[t] = ("https://en.wikipedia.org/wiki/"
                        + urllib.parse.quote(real.replace(" ", "_")))
        time.sleep(1.0)          # be a good citizen between batches
    return cache


def in_frame_for(rel: str, obj_id: str, catalog: dict, solve: dict,
                 callouts: dict) -> tuple[list, dict | None]:
    """Bodies inside THIS image, at THIS image's coordinates.

    Returns (entries, focusPct). Hand-placed callouts come first and are
    kept whether or not the frame is solved — they ARE the position, which
    is the only way a moving body can be named at all.
    """
    out, seen = [], set()
    rec = (callouts.get("byPath") or {}).get(rel) or {}
    for c in rec.get("callouts") or []:
        cid = c.get("id")
        if not cid or cid in seen:
            continue
        if not isinstance(c.get("xPct"), (int, float)):
            continue
        seen.add(cid)
        entry = {"id": cid, "xPct": round(float(c["xPct"]), 2),
                 "yPct": round(float(c["yPct"]), 2),
                 "isCenter": bool(c.get("isCenter")),
                 "from": c.get("from", "callout")}
        if isinstance(c.get("rPctW"), (int, float)):
            entry["rPctW"] = round(float(c["rPctW"]), 2)
        out.append(entry)

    size = (solve or {}).get("image_size") or [0, 0]
    if solve and solve.get("solved") and size[0] and size[1]:
        scale = solve.get("scale_arcsec_per_pixel") or 0
        short = min(size)
        for o in catalog.values():
            if o.get("computeAtRuntime"):
                continue          # it moves; only a callout can place it
            if o["id"] in seen:
                continue
            ra, dec = o.get("ra"), o.get("dec")
            if not isinstance(ra, (int, float)) or not isinstance(dec, (int, float)):
                continue
            p = project(ra * 15.0, dec, solve)
            if not p:
                continue
            px, py = p
            if not (0 <= px <= size[0] and 0 <= py <= size[1]):
                continue
            maj = o.get("majAxisArcmin")
            frac = ((maj * 60.0 / scale) / short) if (maj and scale) else 0.0
            is_centre = o["id"] == obj_id
            if not is_centre and frac < MIN_BODY_FRAC:
                continue
            entry = {"id": o["id"], "xPct": round(px / size[0] * 100, 2),
                     "yPct": round(py / size[1] * 100, 2),
                     "isCenter": is_centre, "from": "solve",
                     "frac": round(frac, 5)}
            if frac:
                entry["rPctW"] = round(min(frac * 100 * 0.75, 40.0), 2)
            out.append(entry)

    # Centre first, then biggest first: what survives the cap is what a
    # person would have picked out anyway.
    out.sort(key=lambda e: (0 if e.get("isCenter") else 1,
                            -float(e.get("frac", 0) or 0)))
    dropped = max(0, len(out) - IN_FRAME_CAP)
    out = out[:IN_FRAME_CAP]
    for e in out:
        e.pop("frac", None)

    # Where the subject matter is, for anything that has to crop this image
    # (the hero does). The centroid of what is in frame, weighted towards
    # the centre object; the middle of the frame when nothing is known.
    focus = None
    if out:
        wx = wy = wsum = 0.0
        for e in out:
            w = 3.0 if e.get("isCenter") else 1.0
            wx += e["xPct"] * w
            wy += e["yPct"] * w
            wsum += w
        focus = {"xPct": round(wx / wsum, 2), "yPct": round(wy / wsum, 2)}
    return out, focus, dropped


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-wiki", action="store_true",
                    help="skip the Wikipedia confirmation (keeps whatever "
                         "the previous run confirmed)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    photos = load(PHOTOS_JSON, {}).get("byObject", {})
    catalog = load_catalog()
    solves = load(ASTAP_JSON, {})
    callouts = load(CALLOUTS_JSON, {})
    closeups = (load(CLOSEUPS_JSON, {}).get("byObjId") or {})
    families = load(FAMILIES_JSON, {})
    # path -> the family it is shown under, which is the
    # subject a visitor is actually looking at.
    family_of = families.get("byPath") or {}
    views = load(VIEWS_JSON, {})
    view_of = views.get("byPath", views) if isinstance(views, dict) else {}

    previous = load(OUT_JSON, {})
    wiki_cache = dict(previous.get("wikiCache") or {})

    out: dict[str, dict] = {}
    stats = {"solved": 0, "dome": 0, "closeup": 0, "wiki": 0, "inframe": 0,
             "dropped": 0}

    titles = {oid: wiki_title(oid, (catalog.get(oid) or {}).get("name") or "")
              for oid in photos}
    if not a.no_wiki:
        before = len(wiki_cache)
        wiki_lookup_all(sorted(set(titles.values())), wiki_cache)
        print(f"  Wikipedia: {len(wiki_cache) - before} title(s) checked, "
              f"{len(wiki_cache)} known")

    for obj_id, entries in photos.items():
        obj = catalog.get(obj_id) or {}
        title = titles[obj_id]
        wiki = wiki_cache.get(title)

        for e in entries:
            rel = e.get("path")
            if not rel:
                continue
            solve = (solves.get(rel) or {}).get("result") or {}
            solved = bool(solve.get("solved"))
            bodies, focus, dropped = in_frame_for(rel, obj_id, catalog,
                                                  solve, callouts)
            # A vote belongs to the OBJECT, not to the picture and not to
            # what happens to be in frame. The observer's rule, 2026-09-20:
            #
            #   "Votes go for their object, not whatever is in the picture.
            #    The picture goes with the object, so if someone votes for
            #    the cygnus loops, it doesn't go to both veils, it goes to
            #    that object."
            #
            # So every view of one subject — raw, conditioned, each showcase
            # rung — shares a vote id and they add up, instead of splitting
            # one subject's support across however many times it has been
            # photographed. This replaces a per-IMAGE id keyed on the
            # published view number.
            #
            # A family wins over its members, because the family IS the
            # object the album presents: a Cygnus Loop photograph is shown
            # on the Cygnus Loop card, so its vote is the Cygnus Loop's and
            # not NGC 6960's and NGC 6992's separately.
            vote_id = family_of.get(rel) or obj_id
            cu = closeups.get(obj_id) or {}
            cu_path = cu.get("path") if cu.get("source") == rel else None

            rec = {
                "objId": obj_id,
                "voteId": vote_id,
                "solved": solved,
                # No fallback chain: this image, or nothing.
                "skyDome": solved,
                "closeUp": cu_path,
                "wikipedia": wiki,
                "inFrame": bodies,
            }
            if focus:
                rec["focusPct"] = focus
            out[rel] = rec

            stats["solved"] += solved
            stats["dome"] += solved
            stats["closeup"] += bool(cu_path)
            stats["wiki"] += bool(wiki)
            stats["inframe"] += len(bodies)
            stats["dropped"] += dropped

    print(f"images described: {len(out)}")
    print(f"  with a plate solve (and therefore a sky-dome button): "
          f"{stats['solved']}")
    print(f"  with a close-up:            {stats['closeup']}")
    print(f"  with a confirmed Wikipedia: {stats['wiki']}"
          f"   (of {len(photos)} objects)")
    print(f"  bodies in frame:            {stats['inframe']}"
          f"   ({stats['dropped']} beyond the {IN_FRAME_CAP} cap, not shown)")
    unchecked = sorted({oid for oid, t in titles.items()
                        if t not in wiki_cache})
    if unchecked:
        print(f"  NOT CHECKED (will be asked again next run): "
              f"{len(unchecked)} object(s)")
    no_wiki = sorted({r["objId"] for r in out.values()
                      if not r["wikipedia"] and titles.get(r["objId"]) in wiki_cache})
    if no_wiki and not a.quiet:
        print(f"  no article, so no link: {', '.join(no_wiki[:12])}"
              + (f" and {len(no_wiki) - 12} more" if len(no_wiki) > 12 else ""))

    if a.dry_run:
        print("(dry run — nothing written)")
        return 0
    atomic_write_text(OUT_JSON, json.dumps(
        {"note": HEADER, "inFrameCap": IN_FRAME_CAP,
         "wikiCache": dict(sorted(wiki_cache.items())),
         "byPath": dict(sorted(out.items()))},
        ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {OUT_JSON.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
