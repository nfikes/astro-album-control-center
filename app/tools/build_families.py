#!/usr/bin/env python3
"""Generate/refresh data/families.json — the album's "family photos".

WHAT A FAMILY PHOTO IS
----------------------
The site files every photograph under exactly one object, and it picks that
object from the FILENAME. That is right for almost everything and wrong for
the long ones. A ten-hour mosaic of the Lagoon is not a photograph of the
Lagoon that happens to contain the Trifid; at that depth both are subjects,
and a reader hunting the Trifid was being shown a card labelled "M 8 —
Lagoon Nebula" with no explanation of why it answered.

So a photograph GRADUATES to a family photo when it carries real integration
AND holds more than one body big enough in the frame to be a subject of it.
The family becomes a target in its own right: its own card, its own section,
and it answers a search for any of its members.

THE RULE
--------
Two gates, both of which have to pass:

  integration >= MIN_HOURS (4 h by default), and
  >= 2 MAJOR bodies in the frame

"Major" is deliberately measured against THIS FRAME rather than against the
sky, because that is the question being asked — is this thing a subject of
this photograph, or a detail in it? A body counts when its catalogue major
axis is at least MAJOR_FRAC (8%) of the frame's SHORT edge. Measured on the
real album that reads:

    M 8   45.0'  of a 119' frame → 38%   subject
    M 20  28.0'                  → 23%   subject
    M 21   6.0'                  →  5%   detail
    M 31 177.8'  of a 120' frame → 149%  subject
    M 110 16.2'                  → 14%   subject
    M 32   7.7'                  →  6%   detail

which is exactly the split a person would draw by eye: Lagoon + Trifid, and
Andromeda + its big satellite. The frame's short edge is the reference and
not its diagonal or its area so that a tall mosaic — which is what these
deep frames are — does not become harder to qualify for by being tall.

Catalogue entries are CLUSTERED before the size test. M 8 and NGC 6523 are
one nebula filed twice, and counting both would let any single object pass
the "two major bodies" gate on its own. Anything within MERGE_SEP_DEG of
another entry is folded into one body, keeping the curated id (M 8 over
NGC 6523) and the largest size any of the duplicates carries — which also
repairs the fact that the curated entries have no size at all and the
OpenNGC ones do.

Size alone is not quite enough. A body must ALSO be something the album
would name: in the curated catalogue, or carrying a proper name of its own.
NGC 6604 is what found this — an OpenNGC open cluster called "NGC6604",
sitting 8.0% across a frame against a floor of 8.0%, which would have made
the coming Eagle + Omega photograph a family of THREE and titled it after a
cluster nobody pointed the telescope at. The size test asks whether a body
is big enough to be a subject; this asks whether it is a subject at all.
Both of the reference cases pass it the other way: M 110's name is just its
id, but it is in the curated catalogue, and NGC 6523's name is "Lagoon
Nebula" though it is not.

HAND EDITS SURVIVE
------------------
Same contract as tools/build_photo_options.py. This script fills in what is
missing and never overwrites what is there:

  * `title` is never written over — the generated one is a fallback.
  * a family with `"auto": false` is DECLARED and is never removed, whatever
    the detector thinks. Andromeda + M 110 is one of these: it is a family
    at 2.2 h, below the global floor, because the pair is the point of the
    photograph. Give a declared family its own `minIntegrationHours` or its
    thin frames join it too and the member's own card empties out.
  * `photos` is an explicit list that is always honoured, for a frame the
    detector cannot see (no plate solve) or would not pick.

`byPath` is DERIVED and rewritten on every run. It is the map the gallery
actually reads, and publish.py rewrites its keys onto the published names.

Usage:
  python tools/build_families.py [--dry-run] [--prune] [--suggest]
                                 [--hours 4] [--frac 0.08]
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
import os as _os_aw
import sys as _sys_aw
if _os_aw.path.join(str(ROOT), "tools") not in _sys_aw.path:
    _sys_aw.path.append(_os_aw.path.join(str(ROOT), "tools"))
from jsonfile import atomic_write_text  # noqa: E402 -- one crash-safe writer for data files (watertight 12-18)
CATALOG_JSON = ROOT / "data" / "catalog.json"
OPENNGC_JSON = ROOT / "data" / "openngc.json"
ASTAP_JSON = ROOT / "data" / "astap_cache.json"
PHOTOS_JSON = ROOT / "data" / "photos.json"
DEPTH_JSON = ROOT / "data" / "frame_depth.json"
STACK_META_JSON = ROOT / "data" / "stack_meta.json"
OPTIONS_JSON = ROOT / "data" / "photo_options.json"
OUT_JSON = ROOT / "data" / "families.json"

# Defaults. Overridable on the command line; whatever was used is written
# into the file's `rule` block so the site can say what the threshold is
# rather than hard-coding a second copy of it.
MIN_HOURS = 4.0
MAJOR_FRAC = 0.08
MERGE_SEP_DEG = 0.10

HEADER = (
    "Family photos: one entry per set of objects that share a single deep "
    "photograph. A photo graduates to a family when it carries at least "
    "`rule.minIntegrationHours` of integration AND holds two or more bodies "
    "whose catalogue size is at least `rule.majorFrameFraction` of the "
    "frame's short edge. The gallery gives each family its own card, its own "
    "section, and makes it answer a search for any member. "
    "Hand-editable: `title` is never overwritten, a family with "
    "\"auto\": false is declared and never removed, and an explicit `photos` "
    "list is always honoured. `byPath` is derived — the website build rewrites its "
    "keys onto the published photo names. Written by tools/build_families.py."
)


# ── catalogue ───────────────────────────────────────────────────────
def load_bodies() -> tuple[dict[str, dict], set[str]]:
    """Merged catalogue keyed by id, plus the set of curated ids.

    Mirrors gallery.js's mergeOpenNgc for the three fields that matter here
    (position and size), because the detector has to agree with what the
    site will draw. The curated set is kept because it is what decides which
    id survives a merge: the album's own catalogue is the one that names
    things the way the album names them.
    """
    cat = json.loads(CATALOG_JSON.read_text(encoding="utf-8"))
    curated = {o["id"] for o in cat["objects"]}
    bodies = {o["id"]: dict(o) for o in cat["objects"]}
    if OPENNGC_JSON.exists():
        extra = json.loads(OPENNGC_JSON.read_text(encoding="utf-8"))
        for o in extra.get("objects", []):
            cur = bodies.get(o["id"])
            if cur is None:
                bodies[o["id"]] = dict(o)
                continue
            for k in ("ra", "dec", "magnitude", "constellation"):
                if cur.get(k) is None and o.get(k) is not None:
                    cur[k] = o[k]
            # Size always wins from OpenNGC — the curated entries mostly
            # have none, and a body with no size can never be major.
            if o.get("majAxisArcmin") is not None:
                cur["majAxisArcmin"] = o["majAxisArcmin"]
    return bodies, curated


def sep_deg(a: dict, b: dict) -> float:
    """Angular separation, degrees. RA is stored in hours."""
    d = math.pi / 180
    ra1, dec1 = a["ra"] * 15 * d, a["dec"] * d
    ra2, dec2 = b["ra"] * 15 * d, b["dec"] * d
    cos = (math.sin(dec1) * math.sin(dec2)
           + math.cos(dec1) * math.cos(dec2) * math.cos(ra1 - ra2))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def project(ra_deg: float, dec_deg: float, wcs: dict):
    """(ra, dec) → pixel, gnomonic through ASTAP's CD matrix.

    A transcription of gallery.js's wcsProject, including its Y flip: ASTAP
    writes FITS convention (origin bottom-left) and everything downstream
    here counts from the top. Getting that wrong would mirror the frame
    about its midline, which for a two-object frame is exactly the error
    that still finds both objects and puts them in the wrong places.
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


def has_substance(o: dict, curated: set[str]) -> bool:
    """Is this body something the album would name?

    True when it is in the hand-curated catalogue, or when it carries a
    proper name rather than a repeat of its own id. Whitespace is squashed
    before the comparison because OpenNGC writes "NGC 6939" for an id of
    "NGC6939" and that is the same string saying nothing new.
    """
    if o["id"] in curated:
        return True
    name = (o.get("name") or "").replace(" ", "").lower()
    return bool(name) and name != o["id"].replace(" ", "").lower()


def natural_key(obj_id: str):
    """M8 before M20 before M110. Plain string order puts M110 first."""
    parts = re.findall(r"\d+|\D+", obj_id)
    return [(1, int(p)) if p.isdigit() else (0, p.lower()) for p in parts]


# ── detection ───────────────────────────────────────────────────────
def majors_in_frame(wcs: dict, bodies: dict[str, dict], curated: set[str],
                    frac: float, relaxed: bool = False) -> list[dict]:
    """The bodies this frame is a photograph OF.

    Returns `[{id, name, arcmin, pct}]`, largest first, where `pct` is the
    body's size as a percentage of the frame's short edge.

    `relaxed` drops the substance gate and is used only by --suggest, to
    say which frames are held back by an unnamed catalogue entry rather
    than by their size — otherwise that diagnosis is invisible and the fix
    (name the object in catalog.json) is unguessable.
    """
    w, h = wcs["image_size"]
    scale = wcs.get("scale_arcsec_per_pixel")
    if not w or not h or not scale:
        return []
    short_arcmin = min(w, h) * scale / 60.0

    inside = []
    for o in bodies.values():
        if o.get("computeAtRuntime"):
            continue
        if not isinstance(o.get("ra"), (int, float)):
            continue
        if not isinstance(o.get("dec"), (int, float)):
            continue
        p = project(o["ra"] * 15, o["dec"], wcs)
        if p is None:
            continue
        x, y = p
        # Centre inside the frame, with no inset. An inset was tried and
        # rejected: the Trifid sits at 90% of the width of the Lagoon
        # mosaic and is unmistakably in the picture.
        if x < 0 or y < 0 or x > w or y > h:
            continue
        inside.append(o)

    # Fold duplicate catalogue entries for one physical body together.
    groups: list[list[dict]] = []
    for o in inside:
        for g in groups:
            if sep_deg(o, g[0]) <= MERGE_SEP_DEG:
                g.append(o)
                break
        else:
            groups.append([o])

    out = []
    for g in groups:
        arcmin = max((m.get("majAxisArcmin") or 0.0) for m in g)
        if arcmin <= 0:
            continue                       # no size known — cannot be major
        pct = arcmin / short_arcmin * 100.0
        if pct < frac * 100.0:
            continue
        if not relaxed and not any(has_substance(m, curated) for m in g):
            continue
        best = sorted(g, key=lambda m: (m["id"] not in curated,
                                        not m["id"].startswith("M"),
                                        natural_key(m["id"])))[0]
        out.append({"id": best["id"], "name": best.get("name") or best["id"],
                    "arcmin": round(arcmin, 1), "pct": round(pct)})
    out.sort(key=lambda m: -m["arcmin"])
    return out


def fmt_hms(seconds: float) -> str:
    h, m = divmod(int(round(seconds / 60)), 60)
    return f"{h} h {m:02d} m" if h else f"{m} min"


def family_id(members: list[str]) -> str:
    return "FAM-" + "-".join(members)


def default_title(members: list[str], bodies: dict[str, dict]) -> str:
    names = [(bodies.get(m) or {}).get("name") or m for m in members]
    if len(names) == 1:
        return names[0]
    return " & ".join(names[:-1]) + " & " + names[-1] if len(names) > 2 \
        else f"{names[0]} & {names[1]}"


def _load(path: Path, default):
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def integration_of(photo: dict, obj_id: str, depth: dict, stack_meta: dict,
                   opts: dict) -> float:
    """How long this photograph was exposed, as the SITE will print it.

    Deliberately the same precedence publish.scrub_photos_json uses, in the
    same order, because the threshold decided here and the number rendered
    on the card have to be the same number. Take frame_depth alone — which
    this did at first — and the Lagoon reads 9 h 49 m here and 9 h 26 m on
    the site, because the conditioned render's figure comes from the Siril
    master's LIVETIME rather than from the sum of the subs. Harmless at
    9 h; not harmless at 4, where the two sources straddle the floor and
    the album shows a card saying 3.9 h in a section that just told the
    reader a family needs 4.

    Later sources fill only what is missing; the hand override wins outright.
    """
    seconds = (photo.get("exif") or {}).get("exposure_s")
    if not seconds and (photo.get("device") or "").lower() == "conditioned":
        m = (stack_meta.get("byObjId") or {}).get(obj_id) or {}
        # Same rule as publish: a figure read from the render's own master
        # header beats the stack_meta snapshot.
        if (depth.get(photo.get("path")) or {}).get("source") == "master header":
            m = {}
        if isinstance(m.get("exposure_s"), (int, float)):
            seconds = m["exposure_s"]
    if not seconds:
        d = (depth.get(photo.get("path")) or {}).get("integration_s")
        if isinstance(d, (int, float)) and d > 0:
            seconds = d
    override = ((opts.get("byPath") or {}).get(photo.get("path")) or {}) \
        .get("exposureS")
    if isinstance(override, (int, float)) and override > 0:
        seconds = override
    return float(seconds) if isinstance(seconds, (int, float)) else 0.0


def scan(bodies, curated, frac) -> list[dict]:
    """Every solved photograph, with its integration and its major bodies."""
    photos = json.loads(PHOTOS_JSON.read_text(encoding="utf-8"))
    astap = json.loads(ASTAP_JSON.read_text(encoding="utf-8"))
    depth = _load(DEPTH_JSON, {})
    stack_meta = _load(STACK_META_JSON, {})
    opts = _load(OPTIONS_JSON, {})

    seen: set[str] = set()
    rows = []
    for obj_id, lst in (photos.get("byObject") or {}).items():
        for p in lst:
            path = p.get("path")
            if not path or path in seen or p.get("isNearby"):
                continue
            seen.add(path)
            wcs = (astap.get(path) or {}).get("result") or {}
            solved = bool(wcs.get("solved") and wcs.get("crval"))
            rows.append({
                "path": path, "objId": obj_id,
                "integration_s": integration_of(p, obj_id, depth,
                                                stack_meta, opts),
                "solved": solved,
                "majors": majors_in_frame(wcs, bodies, curated, frac)
                          if solved else [],
                "majorsRelaxed": majors_in_frame(wcs, bodies, curated, frac,
                                                 relaxed=True) if solved else [],
            })
    return rows


def write_family_showcases(out_fams: dict, by_path: dict, rows: list) -> int:
    """Give each family the integration showcase of the photograph it is of.

    Showcases are keyed byObjId and a family's id is its own (FAM-M16-M17),
    so a family matched none — even though the frame it is built on usually
    carries the deepest showcase in the album. That is backwards: a family
    exists BECAUSE the photograph holds a lot of integration, so it is the
    last card that should be missing the mode which shows integration.

    Written as real data rather than resolved in the gallery, for two
    reasons. The rung paths then exist for anything that reads
    showcase.json, not only the client; and public_gallery/tests/
    gallery_harness.js derives what each mode may offer for download
    INDEPENDENTLY from this file — a client-side inference is invisible to
    it, so the check would pass while the buttons were wrong.

    The showcase is the same photograph at several depths and the family IS
    that photograph, so this is an alias, not an approximation. Where a
    family draws on more than one target the deepest showcase wins.

    build_showcase.py only ever sets its own byObjId key, so these survive
    its next run.
    """
    import sys as _sys
    _sys.path.insert(0, str(ROOT / "tools"))
    from jsonfile import edit                                # noqa: E402

    sc_path = ROOT / "data" / "showcase.json"
    if not sc_path.exists():
        return 0
    obj_of = {r["path"]: r.get("objId") for r in rows}

    def depth_of(entry) -> float:
        steps = (entry or {}).get("steps") or []
        if not steps:
            return -1.0
        try:
            return float(steps[-1].get("achieved_min") or 0)
        except (TypeError, ValueError):
            return -1.0

    changed = [0]

    def apply(idx: dict) -> None:
        by_obj = idx.setdefault("byObjId", {})
        # A family that no longer exists must not keep a showcase.
        for k in [k for k in list(by_obj)
                  if str(k).startswith("FAM-") and k not in out_fams]:
            del by_obj[k]
            changed[0] += 1
        for fid in out_fams:
            srcs = {obj_of.get(path) for path, f in by_path.items() if f == fid}
            cands = sorted(
                ((depth_of(by_obj.get(o)), o) for o in srcs
                 if o and by_obj.get(o) and depth_of(by_obj.get(o)) >= 0),
                reverse=True)
            if not cands:
                if fid in by_obj:
                    del by_obj[fid]
                    changed[0] += 1
                continue
            best = cands[0][1]
            entry = dict(by_obj[best])
            entry["aliasOf"] = best
            if by_obj.get(fid) != entry:
                by_obj[fid] = entry
                changed[0] += 1

    edit(str(sc_path), apply)
    return changed[0]


# ── merge + write ───────────────────────────────────────────────────
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--hours", type=float, default=MIN_HOURS,
                    help=f"integration floor for a family (default {MIN_HOURS})")
    ap.add_argument("--frac", type=float, default=MAJOR_FRAC,
                    help="a major body's size as a fraction of the frame's "
                         f"short edge (default {MAJOR_FRAC})")
    ap.add_argument("--prune", action="store_true",
                    help="drop auto families the detector no longer finds "
                         "(declared ones are never dropped)")
    ap.add_argument("--suggest", action="store_true",
                    help="list frames with two major bodies that are below "
                         "the integration floor — future families")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    for p in (CATALOG_JSON, ASTAP_JSON, PHOTOS_JSON):
        if not p.exists():
            print(f"error: missing {p.relative_to(ROOT)}")
            return 1

    bodies, curated = load_bodies()
    rows = scan(bodies, curated, a.frac)
    floor_s = a.hours * 3600.0

    existing = {}
    if OUT_JSON.exists():
        existing = (json.loads(OUT_JSON.read_text(encoding="utf-8"))
                    .get("families") or {})

    # Auto-detected families, keyed by their member set.
    found: dict[str, dict] = {}
    for r in rows:
        if r["integration_s"] < floor_s or len(r["majors"]) < 2:
            continue
        members = sorted((m["id"] for m in r["majors"]), key=natural_key)
        fid = family_id(members)
        why = (f"{fmt_hms(r['integration_s'])} of integration; "
               + ", ".join(f"{m['id']} at {m['pct']}% of the frame"
                           for m in r["majors"]))
        found.setdefault(fid, {"members": members, "why": why})

    # Merge: hand edits win, declared families always survive.
    out_fams: dict[str, dict] = {}
    added = kept = 0
    for fid, det in found.items():
        prev = existing.get(fid)
        if prev is None:
            out_fams[fid] = {
                "members": det["members"],
                "title": default_title(det["members"], bodies),
                "auto": True,
                "why": det["why"],
            }
            added += 1
        else:
            rec = dict(prev)
            rec["members"] = prev.get("members") or det["members"]
            rec.setdefault("title", default_title(rec["members"], bodies))
            rec.setdefault("auto", True)
            # `why` is a statement of fact about the current data, so it is
            # the one generated field that IS refreshed — a stale one would
            # quote an integration time the album no longer has.
            if rec.get("auto"):
                rec["why"] = det["why"]
            out_fams[fid] = rec
            kept += 1
    dropped = 0
    for fid, rec in existing.items():
        if fid in out_fams:
            continue
        if rec.get("auto") and a.prune:
            dropped += 1
            continue
        out_fams[fid] = rec
        kept += 1

    # byPath, derived. Each family takes the frames that hold all of its
    # members and clear ITS OWN floor — a declared family below the global
    # one (Andromeda + M 110 at 2.2 h) sets `minIntegrationHours` so its
    # thin frames stay on the member's own card instead of joining it.
    #
    # DECLARED families claim first. A deepening frame crosses the auto floor
    # and the detector sees whatever else is in it: on 2026-09-15 the Cygnus
    # Loop reached 4 h 38 m, picked up NGC 6995 at 10% of the frame, and the
    # new auto family (first in dict order) took the frame and emptied the
    # declared "The Cygnus Loop", renaming its showcase with it.
    by_path: dict[str, str] = {}
    counts: dict[str, int] = {fid: 0 for fid in out_fams}
    unsolved_deep = []
    for fid in sorted(out_fams, key=lambda f: bool(out_fams[f].get("auto"))):
        rec = out_fams[fid]
        want = set(rec.get("members") or [])
        fam_floor = float(rec.get("minIntegrationHours", a.hours)) * 3600.0
        for r in rows:
            if r["path"] in by_path:
                continue
            if r["integration_s"] < fam_floor:
                continue
            if not want.issubset({m["id"] for m in r["majors"]}):
                continue
            by_path[r["path"]] = fid
            counts[fid] += 1
        # Hand-forced frames, always honoured — the escape hatch for a
        # mosaic with no plate solve, which the detector cannot see at all.
        for path in rec.get("photos") or []:
            if by_path.get(path) != fid:
                by_path[path] = fid
                counts[fid] += 1

    # A family photograph's RAW PARTNER joins the family with it.
    #
    # The integration floor above decides what counts AS a family
    # photograph, and it is the right rule for that. It is the wrong rule
    # for a frame the album has already declared to be the same picture:
    # the Cygnus Loop's family held only its conditioned render, because
    # the raw stack of that identical framing is 118 x 20 s = 39 minutes
    # and the family's floor is an hour. The card titled "The Cygnus Loop"
    # therefore had no RAW STACK view at all, while the object card beside
    # it had two.
    #
    # The pairing is not guessed here: it is read from photo_options.json,
    # where publish writes the pairs that tools/pair_framing.py has checked
    # by plate solve. If the album is willing to show them side by side in
    # the before/after slider, they belong to the same family.
    pairs = 0
    opts = {}
    opts_p = ROOT / "data" / "photo_options.json"
    if opts_p.exists():
        try:
            opts = (json.loads(opts_p.read_text(encoding="utf-8"))
                    .get("byPath") or {})
        except ValueError:
            opts = {}
    for path, fid in list(by_path.items()):
        for spec in (opts.get(path) or {}).get("downloads") or []:
            other = spec.get("path")
            if not other or other == path or other in by_path:
                continue
            by_path[other] = fid
            counts[fid] = counts.get(fid, 0) + 1
            pairs += 1
    if pairs:
        print(f"  + {pairs} raw partner(s) joined their family")
    for r in rows:
        if not r["solved"] and r["integration_s"] >= floor_s:
            unsolved_deep.append(r["path"])
    # An auto family the detector still finds, but whose every frame went to
    # a declared family, has no photograph of its own. It is subsumed, not a
    # family: keeping it would only leave an empty card and a warning. That
    # holds whether it is new or an earlier run already wrote it (the run
    # before this fix wrote the Cygnus Loop's).
    for fid in [f for f, rec in out_fams.items()
                if rec.get("auto") and f in found and counts[f] == 0]:
        del out_fams[fid], counts[fid]
        if fid in existing:
            kept -= 1
        else:
            added -= 1

    payload = {
        "note": HEADER,
        "rule": {
            "minIntegrationHours": a.hours,
            "majorFrameFraction": a.frac,
            "mergeSeparationDeg": MERGE_SEP_DEG,
        },
        "families": dict(sorted(out_fams.items())),
        "byPath": dict(sorted(by_path.items())),
    }

    print(f"scanned {len(rows)} photographs "
          f"({sum(1 for r in rows if r['solved'])} plate-solved)")
    print(f"families: {len(out_fams)}  (new {added}, kept {kept}"
          + (f", pruned {dropped}" if dropped else "") + ")")
    for fid, rec in payload["families"].items():
        mark = "auto" if rec.get("auto") else "declared"
        print(f"  {fid:<22} {counts.get(fid, 0)} photo(s)  [{mark}]  "
              f"{rec.get('title')}")
        if rec.get("why"):
            print(f"      {rec['why']}")
    if counts and min(counts.values()) == 0:
        for fid, n in counts.items():
            if n == 0:
                print(f"  warn: {fid} has no photographs — the card will not "
                      f"render. Lower its minIntegrationHours or list "
                      f"`photos` by hand.")
    if unsolved_deep:
        print(f"  warn: {len(unsolved_deep)} photograph(s) past the floor "
              f"have no plate solve and could not be checked:")
        for p in unsolved_deep[:5]:
            print(f"      {p}")

    if a.suggest:
        near = [r for r in rows
                if len(r["majors"]) >= 2 and r["integration_s"] < floor_s]
        near.sort(key=lambda r: -r["integration_s"])
        print(f"\nbelow the {a.hours} h floor, but already two subjects "
              f"({len(near)} frames) — these graduate as integration grows:")
        shown: set[str] = set()
        for r in near:
            key = family_id(sorted((m["id"] for m in r["majors"]),
                                   key=natural_key))
            if key in shown or key in out_fams:
                continue
            shown.add(key)
            print(f"  {fmt_hms(r['integration_s']):>10}  {key:<22} "
                  + ", ".join(f"{m['id']} ({m['pct']}%)" for m in r["majors"]))

        # Frames big enough on both counts but held back by an unnamed
        # catalogue entry. The blocker is data, not depth, so it is worth
        # saying out loud — the fix is a `name` in data/catalog.json.
        blocked: dict[str, list[str]] = {}
        for r in rows:
            if len(r["majors"]) >= 2 or len(r["majorsRelaxed"]) < 2:
                continue
            for m in r["majorsRelaxed"]:
                if not any(x["id"] == m["id"] for x in r["majors"]):
                    blocked.setdefault(m["id"], []).append(r["path"])
        if blocked:
            print("\nin frame and large enough, but not a subject the album "
                  "names — give these a `name` in data/catalog.json to let "
                  "them found a family:")
            for oid, paths in sorted(blocked.items()):
                print(f"  {oid:<12} {len(paths)} frame(s)")

    if a.dry_run:
        print("(dry run — nothing written)")
        return 0
    atomic_write_text(OUT_JSON, json.dumps(payload, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    print(f"wrote {OUT_JSON.relative_to(ROOT)}")

    n = write_family_showcases(out_fams, by_path, rows)
    if n:
        print(f"showcase.json: {n} family showcase alias(es) updated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
