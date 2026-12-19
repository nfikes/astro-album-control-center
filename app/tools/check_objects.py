#!/usr/bin/env python3
"""The album's own rules, written down as code that can fail.

Why this exists
---------------
This project has conventions that live in prose — in CONVENTIONS.md, in the
deposit skill, in the comments of the tool that implements each one. Prose
cannot fail. An object quietly arrives without a raw stack, a two-hour
target quietly has no showcase, a plate-solved frame quietly has nothing to
circle, and none of it surfaces until someone is looking at the site with
an audience behind them.

    "If I share this website with thousands of people, under the scrutiny
    of everyone, this website would be picked apart for errors."

So every rule the album already follows gets a check here, and a check that
fails names the objects rather than a count.

This is NOT tools/deposit_check.py. That one guards the PIPELINE — stale
solves, pairs that lost their partner, a ledger that drifted, the version.
This one guards the CONTENT MODEL: what an object must have to be a
complete object.

Exceptions
----------
Some objects break a rule on purpose, and a rule with no way to say so is a
rule that gets deleted the first time it is inconvenient. `data/
check_exceptions.json` carries them, each with a reason and who decided:

    { "raw-exists": { "Jupiter": "iPhone capture; no stack exists" } }

An exception without a reason is refused, because the reason is the whole
point.

Usage
-----
    python tools/check_objects.py                 # every rule
    python tools/check_objects.py --only showcase-deep,raw-exists
    python tools/check_objects.py --json          # for the app
    python tools/check_objects.py --list          # what it checks and why

Exit codes: 0 everything holds, 1 a rule was broken, 2 could not run.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
EXCEPTIONS = DATA / "check_exceptions.json"

# Two hours is the album's own bar for "deep enough that showing the climb
# is worth it" — deposit_stage promotes a target to a showcase past an hour
# of exposure, and the observer's rule is two.
SHOWCASE_HOURS = 2.0

# How close the deepest rung of a showcase has to be to the photograph it
# stands beside. A ladder that stops well short of the picture tells the
# visitor the wrong story about what the exposure bought.
RUNG_TOLERANCE = 0.25


def load(name: str, default):
    try:
        return json.loads((DATA / name).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


class Album:
    """Everything the rules read, loaded once."""

    def __init__(self):
        self.photos = load("photos.json", {}).get("byObject", {})
        self.depth = load("frame_depth.json", {})
        self.depth = self.depth.get("byPath", self.depth)
        self.showcase = load("showcase.json", {}).get("byObjId", {})
        self.caps = load("capabilities.json", {}).get("byPath", {})
        # The curated catalogue AND OpenNGC, because the gallery merges
        # them at load (mergeOpenNgc) and an object present in either is an
        # object the album can name, size and place.
        self.catalog = {o["id"]: o for o in load("catalog.json", {}).get("objects", [])}
        self.openngc = {o["id"] for o in load("openngc.json", {}).get("objects", [])}
        self.families = load("families.json", {})
        self.options = load("photo_options.json", {}).get("byPath", {})
        self.callouts = load("photo_callouts.json", {}).get("byPath", {})
        self.closeups = load("closeups.json", {}).get("byObjId", {})
        self.solves = load("astap_cache.json", {})
        self.skip = set((load("solve_skip.json", {}).get("paths") or {}).keys())

    # ── small helpers the rules share ─────────────────────────────────
    def entries(self, obj_id):
        return self.photos.get(obj_id, [])

    def is_conditioned(self, e):
        """Did OUR pipeline make this?

        Not the same as the `conditioned` device label, which covers two
        different things. rescan.py tags Enhanced_Stacked_* files
        `conditionedBy: "seestar"` — they are the telescope app's own AI
        enhance step, a finished stack that arrived that way — and our own
        renders `conditionedBy: "custom"`. Rules about masters, partners
        and depth-from-header are about OUR renders; a device stack has no
        master to read a header from and no raw sibling by nature, and
        treating it as ours reported six faults that were not faults.
        """
        if (e.get("device") or "").lower() != "conditioned":
            return False
        return e.get("conditionedBy", "custom") == "custom"

    def seconds(self, path):
        return float((self.depth.get(path) or {}).get("integration_s") or 0)

    def deepest_seconds(self, obj_id):
        return max((self.seconds(e["path"]) for e in self.entries(obj_id)
                    if e.get("path")), default=0.0)

    def is_family(self, obj_id):
        return obj_id in (self.families.get("families") or {})


# ── the rules ─────────────────────────────────────────────────────────
# Each returns a list of (subject, why) for everything that breaks it.
RULES = []


def rule(rid, statement, because):
    def deco(fn):
        RULES.append({"id": rid, "statement": statement, "because": because,
                      "fn": fn})
        return fn
    return deco


@rule("showcase-deep",
      f"RETIRED 2026-12-04: an object past {SHOWCASE_HOURS:g} h of integration has a showcase",
      "the climb from thin to deep is the album's whole argument, and it is "
      "exactly the objects with the most exposure where it is worth making")
def _showcase_deep(a: Album):
    # RETIRED 2026-12-04 (owner): the site carries no per-object showcases any more -- one ladder (M 8) is shown in
    # the Image Pipeline panel, to keep the site under GitHub Pages' 1 GB. Nothing past 2 h needs one.
    return []
    bad = []
    for obj_id in a.photos:
        secs = a.deepest_seconds(obj_id)
        if secs >= SHOWCASE_HOURS * 3600 and obj_id not in a.showcase:
            bad.append((obj_id, f"{secs / 3600:.1f} h and no showcase"))
    return bad


# What counts as a deep-sky subject, from the catalogue's own `type`
# string. That field is free text and always has been — "Open Cluster",
# "Emission Nebula", "Cluster + Nebula", "Supernova Remnant", "Galactic
# Region" — so this matches WORDS rather than pretending an enum exists.
# A Star, a Planet, a Sky Field or the Moon is none of these, and none of
# them is expected to carry a conditioned render.
DEEP_SKY_WORDS = ("nebula", "galaxy", "galactic", "cluster",
                  "supernova remnant", "star cloud", "association")


def is_deep_sky(a, obj_id) -> bool:
    if a.is_family(obj_id):
        return True          # a family is a frame of deep-sky subjects
    rec = a.catalog.get(obj_id) or {}
    t = (rec.get("type") or "").lower()
    return any(w in t for w in DEEP_SKY_WORDS)


def _stash_subs_for(a: Album, obj_id: str) -> int:
    """How many light frames the archive holds for this object.

    A conditioned render is made FROM subs. Where the album holds only the
    telescope's own stacked export and no frames behind it, there is
    nothing to condition and the rule is asking for something that cannot
    be made — 35 of the 86 objects it flagged were in exactly that state,
    which would have left it permanently red and therefore ignored.
    """
    import re
    stash = ROOT / "seestar_stash"
    if not stash.is_dir():
        return 0
    rec = a.catalog.get(obj_id) or {}
    name = rec.get("name") or obj_id
    # "NGC6624" -> "NGC 6624", which is how the telescope names its
    # folder, so the archive is still found for an id written
    # without the space.
    spaced = re.sub(r"([A-Za-z]+)(\d+)", r"\1 \2", obj_id)
    for cand in (f"{name}_sub", f"{obj_id}_sub", f"{spaced}_sub"):
        d = stash / cand
        if d.is_dir():
            return sum(1 for _ in d.glob("*.fit"))
    return 0


@rule("deep-sky-conditioned",
      "a nebula, galaxy or cluster we have frames for has a conditioned "
      "photograph",
      "these are the subjects the pipeline exists for — a deep-sky object "
      "shown only as the telescope's own stack, when the archive holds the "
      "frames to do better, is the album not doing its job")
def _deep_sky_conditioned(a: Album):
    bad = []
    for obj_id, entries in a.photos.items():
        if not is_deep_sky(a, obj_id):
            continue
        if any(a.is_conditioned(e) for e in entries):
            continue
        # Only where the raw material exists. Otherwise this is a note
        # about the observing log, not a fault in the album.
        n = _stash_subs_for(a, obj_id)
        if n == 0:
            continue
        rec = a.catalog.get(obj_id) or {}
        bad.append((obj_id, f"{rec.get('type') or 'deep sky'}, {n} sub(s) in "
                            f"the archive and no conditioned render"))
    return bad


@rule("export-only-is-declared",
      "an object shown only as the telescope's own stack has no subs to do "
      "better with",
      "the album's argument is that conditioning earns something; an object "
      "presented only as the device made it should be one where we could not "
      "have done otherwise, not one nobody got round to")
def _export_only_is_declared(a: Album):
    """Reported, not failed, when the archive genuinely holds nothing.

    Split out of deep-sky-conditioned so the two states stay distinguishable:
    "we have the frames and have not processed them" is work, and "the
    telescope's export is all that exists" is history.
    """
    bad = []
    for obj_id, entries in a.photos.items():
        if not is_deep_sky(a, obj_id) or a.is_family(obj_id):
            continue
        if any(a.is_conditioned(e) for e in entries):
            continue
        if _stash_subs_for(a, obj_id) == 0:
            continue
        bad.append((obj_id, "has subs but no conditioned render"))
    return []          # informational: deep-sky-conditioned owns the failure


# "any conditioned photo should have a before and after" is checked, and
# it is checked by tools/deposit_check.py's `compare pairs`, not here. That
# one reads where a pair is actually DECLARED — the two `downloads` entries
# in photo_options.json, with a date-bucket fallback and `standaloneWhy`
# for a render nothing shares a framing with — and then goes further than
# existence: it plate-solves both sides and fails a pair whose two halves
# show different framings, which is what five sliders on the live site were
# doing.
#
# A first version of the rule lived here and read `pair` off the photo
# entry, which is not where pairs live. It reported 44 failures against a
# check that was passing, on data that was correct. Two implementations of
# one rule do not make it twice as checked; they make it ambiguous which
# answer is the album's.

@rule("every-object-has-raw",
      "every object shows a RAW STACK on its card",
      "the raw stack is the evidence: it is what the sky actually gave, "
      "and every other view of the object is a claim about it")
def _every_object_has_raw(a: Album):
    """Asked the way the ALBUM asks it, which is not the way this used to.

    gallery.js files a photograph in one line:

        if (it.device === "conditioned") add(s, "conditioned", it);
        else add(s, "raw", it);

    so a card offers RAW STACK exactly when the object has an entry whose
    device is not "conditioned". This rule used to test `is_conditioned`
    instead — PROVENANCE, "did our pipeline make it" — and the two part
    company on the telescope's own AI-enhanced exports. rescan tags an
    `Enhanced_Stacked_*` file device="conditioned" (it is a finished
    picture, so the album files it as the conditioned side) but
    conditionedBy="seestar" (we did not make it). By provenance it counted
    as a raw and the rule passed; on the card there was no RAW STACK at
    all.

    M 52 is the whole album's only photograph, an Enhanced_Stacked export,
    and it passed both raw rules while its card had nothing to compare
    against. `raw-exists` below still asks the provenance question, which
    is a different and also worth asking; this one asks what is on screen.
    """
    bad = []
    for obj_id, entries in a.photos.items():
        if not any((e.get("device") or "").lower() != "conditioned"
                   for e in entries):
            bad.append((obj_id, f"{len(entries)} photo(s), none of which the "
                                f"card can show as a raw stack"))
    return bad


@rule("family-has-all-three",
      "a family photograph has a raw and a conditioned (showcases retired 2026-12-04)",
      "a family is only declared for a frame worth presenting as one "
      "picture, so it is held to the whole ladder rather than part of it")
def _family_all_three(a: Album):
    bad = []
    for obj_id, entries in a.photos.items():
        if not a.is_family(obj_id):
            continue
        missing = []
        if not any(a.is_conditioned(e) for e in entries):
            missing.append("conditioned")
        if not any(not a.is_conditioned(e) for e in entries):
            missing.append("raw")
        # (a showcase is no longer required: retired 2026-12-04, see _showcase_deep)
        if missing:
            bad.append((obj_id, "missing " + ", ".join(missing)))
    return bad


@rule("raw-exists",
      "every object has a photograph our pipeline did not make",
      "the conditioned render is an argument about processing; without the "
      "stack it came from there is nothing to check it against")
def _raw_exists(a: Album):
    """PROVENANCE, deliberately — not what the card shows.

    The sibling rule above asks whether a RAW STACK appears on the card.
    This one asks whether anything in the object is not our own work, which
    is the question a render has to answer to. A telescope export passes
    here and fails there, and that is correct: it is honest evidence about
    the sky, and it is not a raw stack.
    """
    bad = []
    for obj_id, entries in a.photos.items():
        if not entries:
            bad.append((obj_id, "no photographs at all"))
            continue
        if not any(not a.is_conditioned(e) for e in entries):
            bad.append((obj_id,
                        f"{len(entries)} photo(s), every one of them ours"))
    return bad


@rule("solved-has-circles",
      "a plate-solved image names at least one body in frame",
      "a solve means the sky is identified; if nothing can be circled after "
      "that, either the capability record is stale or the solve is wrong")
def _solved_has_circles(a: Album):
    bad = []
    for path, rec in a.caps.items():
        if rec.get("solved") and not (rec.get("inFrame") or []):
            bad.append((path, "solved, but nothing in frame"))
    return bad


@rule("multi-has-master",
      "an object with several photographs has exactly one master",
      "the card opens on the master and it is the copy that ships at full "
      "size; with none the choice is arbitrary, with two it is ambiguous")
def _multi_has_master(a: Album):
    bad = []
    for obj_id, entries in a.photos.items():
        if len(entries) < 2:
            continue
        marked = [e["path"] for e in entries
                  if (a.options.get(e.get("path")) or {}).get("master")]
        if len(marked) > 1:
            bad.append((obj_id, f"{len(marked)} marked master"))
            continue
        if marked:
            continue
        # No hand override: the automatic rule must be able to choose, which
        # it cannot if nothing has a measured depth.
        if all(a.seconds(e.get("path")) == 0 for e in entries):
            bad.append((obj_id,
                        f"{len(entries)} photos, none with an integration "
                        "time, so no master can be chosen"))
    return bad


@rule("conditioned-has-partner",
      "a conditioned render has a raw partner, or says why not",
      "the before/after slider is the one control that demonstrates what "
      "the pipeline does; a pair that lost its partner silently loses it")
def _conditioned_has_partner(a: Album):
    bad = []
    for obj_id, entries in a.photos.items():
        for e in entries:
            if not a.is_conditioned(e):
                continue
            path = e.get("path")
            opt = a.options.get(path) or {}
            downloads = opt.get("downloads") or []
            others = [d.get("path") for d in downloads if d.get("path") != path]
            if others or opt.get("standaloneWhy"):
                continue
            bad.append((path, "conditioned, no raw partner and no reason given"))
    return bad


# What a conditioned render's depth may be derived from. The master's
# header is the baseline — the observer's rule, that credit is what the
# master actually HOLDS. "mosaic coverage" is admitted because it is
# stricter, not looser: where the telescope panned, the header's LIVETIME
# is a sum no pixel received, and tools/mosaic_depth.py replaces it with
# the exposure every part of the picture actually got (NGC 6604: 5.29 h
# summed, 1.43 h measured). It is only ever written for a set of subs that
# reconciles with that same header, so it cannot drift away from it
# unnoticed.
DEPTH_SOURCES = ("master header", "mosaic coverage")


@rule("depth-from-master",
      "a conditioned render's depth is measured, not guessed",
      "integration credit is what the master actually holds — the observer's "
      "rule — and a depth guessed from a filename outlives the stack")
def _depth_from_master(a: Album):
    bad = []
    for obj_id, entries in a.photos.items():
        for e in entries:
            if not a.is_conditioned(e):
                continue
            rec = a.depth.get(e.get("path")) or {}
            if not rec:
                bad.append((e.get("path"), "no depth recorded"))
            elif rec.get("source") not in DEPTH_SOURCES:
                bad.append((e.get("path"),
                            f"depth from {rec.get('source')!r}, which is "
                            f"neither the master nor a measurement"))
    return bad


# How far a photograph's plate-solved centre may sit from the object's
# catalogued position and still be a photograph OF it. Generous: a Seestar
# frame is 2.2 x 3.9 degrees, and a target deliberately placed off-centre
# to hold a companion in frame is normal practice here, not an error.
DOME_POINTING_DEG = 2.5


def _solve_of(a, path):
    rec = (a.solves.get(path) or {}).get("result") or {}
    return rec if rec.get("solved") else None


@rule("circles-own-object",
      "an image's circles include the object the slide is about",
      "circles are the album's claim about what is in this frame; if the "
      "object the slide is named for is not among them, either the circles "
      "belong to another photograph or the slide does")
def _circles_own_object(a: Album):
    bad = []
    fam = a.families.get("byPath") or {}
    for obj_id, entries in a.photos.items():
        if a.is_family(obj_id):
            continue                    # checked by family-whole
        for e in entries:
            path = e.get("path")
            rec = a.caps.get(path) or {}
            bodies = rec.get("inFrame") or []
            if not bodies:
                continue                # solved-has-circles owns the empty case
            ids = {b.get("id") for b in bodies}
            if obj_id in ids:
                continue
            # Same exemption as the dome: a wide region is not one of the
            # things in its own frame, it is the frame.
            cat = a.catalog.get(obj_id) or {}
            if (cat.get("type") or "") in ("Galactic Region", "Constellation"):
                continue
            # A family frame is filed under the family, and its members are
            # what is circled — the object id on the entry is only where the
            # filename pointed.
            if fam.get(path):
                continue
            bad.append((path, f"circles name {sorted(ids)[:4]}, not {obj_id}"))
    return bad


@rule("download-owns-object",
      "a download hands over a photograph of the same object",
      "the button is the one place a visitor leaves with a file, and a file "
      "of the wrong object is an error they take away with them")
def _download_owns_object(a: Album):
    bad = []
    by_path_obj = {}
    for obj_id, entries in a.photos.items():
        for e in entries:
            if e.get("path"):
                by_path_obj[e["path"]] = obj_id
    for path, rec in a.options.items():
        owner = by_path_obj.get(path)
        if owner is None:
            continue
        for d in (rec.get("downloads") or []):
            target = d.get("path")
            if not target:
                continue
            got = by_path_obj.get(target)
            if got is None:
                bad.append((path, f"download points at {target!r}, which the "
                                  f"album does not list"))
            elif got != owner:
                bad.append((path, f"download hands over {got}'s photograph, "
                                  f"not {owner}'s"))
    return bad


def _project(ra_deg, dec_deg, wcs):
    """(ra, dec) -> pixel on this photograph, or None if it is behind us.

    The same gnomonic transcription as tools/build_capabilities.py, CD
    matrix and Y flip included — ASTAP writes FITS convention with the
    origin bottom-left and everything here counts from the top. Shared
    deliberately: the dome button and the circles are answering the same
    question about the same frame and should not have two answers.
    """
    import math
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
    cd = wcs.get("cd")
    if not cd:
        return None
    det = cd[0][0] * cd[1][1] - cd[0][1] * cd[1][0]
    if abs(det) < 1e-12:
        return None
    dx = (cd[1][1] * xi - cd[0][1] * eta) / det
    dy = (-cd[1][0] * xi + cd[0][0] * eta) / det
    size = wcs.get("image_size") or [0, 0]
    return wcs["crpix"][0] + dx, size[1] - (wcs["crpix"][1] + dy)


@rule("dome-points-at-object",
      "a sky-dome button lands on a photograph that holds the object",
      "the button promises to show where this photograph sits; one that "
      "flies somewhere the object is not is worse than no button, because "
      "the visitor believes what it shows them")
def _dome_points_at_object(a: Album):
    bad = []
    for path, rec in a.caps.items():
        if not rec.get("skyDome"):
            continue
        obj_id = rec.get("objId")
        cat = a.catalog.get(obj_id) or {}
        ra_h, dec = cat.get("ra"), cat.get("dec")
        if ra_h is None or dec is None:
            continue                    # nothing to check it against
        # A Galactic Region or a Constellation spans tens of degrees, so
        # its catalogued position is a label's anchor, not a target.
        if (cat.get("type") or "") in ("Galactic Region", "Constellation"):
            continue
        solve = _solve_of(a, path)
        if not solve:
            bad.append((path, "offers the sky dome but has no solve"))
            continue
        size = solve.get("image_size") or [0, 0]
        if not (size[0] and size[1]):
            continue
        # catalog.json keeps RA in HOURS; a solve's crval is in degrees.
        px = _project(float(ra_h) * 15.0, float(dec), solve)
        if px is None:
            bad.append((path, f"{obj_id} does not project onto this frame"))
            continue
        x, y = px
        # A tenth of the frame outside the edge still counts: a target
        # deliberately placed at the very edge to hold a companion in view
        # is normal practice here, and the dome flies to the FRAME.
        mx, my = size[0] * 0.10, size[1] * 0.10
        if not (-mx <= x <= size[0] + mx and -my <= y <= size[1] + my):
            bad.append((path, f"{obj_id} lands at ({x:.0f}, {y:.0f}) on a "
                              f"{size[0]}x{size[1]} frame — off the picture"))
    return bad


@rule("wikipedia-is-an-article",
      "a Wikipedia link goes to an article, not to a list or a menu",
      "the article is the one thing here the album does not author, and a "
      "link that lands on an index of a thousand objects has answered "
      "nothing while looking like it answered something")
def _wikipedia_is_an_article(a: Album):
    """What can honestly be checked from here, and what cannot.

    The ask was "the wikipedia article actually talks about the Object".
    Reading the article is not something this can do, and the first
    version pretended otherwise: it compared the page title against the
    catalogue's names and reported eight failures, of which seven were
    CORRECT links it could not recognise. IC 1805 really is the Heart
    Nebula, IC 1848 really is Westerhout 5, and Kaus Borealis really is
    Lambda Sagittarii — those are redirects to the common name, which is
    the lookup working. It had no names to compare at all for most of
    them, because IC and NGC objects live in openngc.json and only their
    ids are loaded here.

    So this checks what a title alone can prove: that the target is an
    ARTICLE. A list page and a disambiguation page are the two ways the
    lookup is known to go wrong — it already refuses disambiguation pages
    at build time, and NGC 6743 still shipped a link to "List of NGC
    objects (6001-7000)", which is the failure this exists to catch.

    Whether the prose is about the right object is a human question, and
    saying so is better than a check that answers it wrongly.
    """
    import urllib.parse
    bad = []
    for path, rec in a.caps.items():
        url = rec.get("wikipedia")
        if not url:
            continue
        title = urllib.parse.unquote(url.rsplit("/", 1)[-1]).replace("_", " ")
        low = title.lower()
        if low.startswith("list of") or "(disambiguation)" in low:
            bad.append((path, f"links to {title!r}, which is not an article "
                              f"about {rec.get('objId')}"))
    return bad


@rule("controls-are-backed",
      "every control a record advertises has the data behind it",
      "a button that is offered and then does nothing is the worst kind of "
      "error here: the visitor believes it, presses it, and learns that the "
      "album does not know what it is talking about")
def _controls_are_backed(a: Album):
    """Boolean by boolean, is the claim true?

    Asked for after V379 Vulpeculae: "if it really doesn't have a plate
    solve, the button shouldn't be available. Simple code checks on the
    JSON should confirm this. Boolean true or false if the Object supports
    that button."

    What this cannot see is the LAST step — the sky map is built by
    publish.py, and a frame can be solved and still not be on it, which is
    what made that button fly nowhere. publish.py now withdraws skyDome
    against the map it has just written, and says how many it withdrew.
    This checks everything that is decidable from the repo.
    """
    bad = []
    for path, rec in a.caps.items():
        if rec.get("skyDome") and not rec.get("solved"):
            bad.append((path, "offers the sky dome without a plate solve"))
        if rec.get("closeUp") and not (ROOT / str(rec["closeUp"])).exists():
            bad.append((path, f"offers a close-up that is not on disk"))
        w = rec.get("wikipedia")
        if w and not str(w).startswith("http"):
            bad.append((path, f"wikipedia is {w!r}, which is not a link"))
        # A body that MOVES is placed by hand (data/photo_callouts.json)
        # and has no plate solve by nature — that is the whole reason
        # callouts exist. Only a body claimed from astrometry needs one.
        astro = [b for b in (rec.get("inFrame") or [])
                 if b.get("from") not in ("callout", "mount-centre")]
        if astro and not rec.get("solved"):
            bad.append((path, f"names {len(astro)} body(ies) from astrometry "
                              f"without a plate solve"))
    return bad


@rule("catalogued",
      "every object in the album is in a catalogue",
      "the catalogue is what gives an object a name, a position and a size; "
      "without an entry it cannot be found, circled or placed on the sky")
def _catalogued(a: Album):
    return [(obj_id, "in neither catalog.json nor openngc.json")
            for obj_id in a.photos
            if obj_id not in a.catalog and obj_id not in a.openngc
            and not a.is_family(obj_id)]


@rule("files-exist",
      "every photograph the album lists is on disk",
      "a missing file is a broken image on the site and a 404 in a download")
def _files_exist(a: Album):
    bad = []
    for obj_id, entries in a.photos.items():
        for e in entries:
            p = e.get("path")
            if p and not (ROOT / p).exists():
                bad.append((p, "listed but not on disk"))
    return bad


@rule("caps-cover",
      "every photograph has a capability record",
      "the gallery renders a control only when the record says so, so a "
      "photograph without one silently loses all of its controls")
def _caps_cover(a: Album):
    if not a.caps:
        return [("(all)", "data/capabilities.json is missing or empty")]
    bad = []
    for obj_id, entries in a.photos.items():
        for e in entries:
            p = e.get("path")
            if p and p not in a.caps:
                bad.append((p, "no capability record"))
    return bad


@rule("vote-is-the-object",
      "an image's vote id is the subject it is shown as",
      "a vote is for the OBJECT, so every photograph of one subject has to "
      "carry the same id or its support is split across its own versions")
def _vote_is_the_object(a: Album):
    """The inverse of the rule this replaces, and deliberately so.

    That rule required every image to have a DISTINCT vote id, from a
    reading of "the image in view needs to be the one that the vote goes
    to" as meaning the vote belongs to the picture. The observer's rule of
    2026-09-20 settles it the other way:

        "Votes go for their object, not whatever is in the picture. The
         picture goes with the object, so if someone votes for the cygnus
         loops, it doesn't go to both veils, it goes to that object."

    So sharing an id is now the correct state and a distinct one is the
    fault. What the earlier rule was really protecting — that the vote
    follows what is ON SCREEN rather than some other photograph — still
    holds: the id comes from the displayed image's own record.
    """
    bad = []
    for path, rec in a.caps.items():
        vid = rec.get("voteId")
        if not vid:
            bad.append((path, "no vote id"))
            continue
        want = (a.families.get("byPath") or {}).get(path) or rec.get("objId")
        if want and vid != want:
            bad.append((path, f"votes as {vid!r}, but the album shows it "
                              f"as {want!r}"))
    return bad


@rule("family-whole",
      "a family has at least two members and at least one photograph",
      "a family exists to say two objects are in one frame; with no frame "
      "it is a card that cannot render, with one member it is an object")
def _family_whole(a: Album):
    bad = []
    fams = a.families.get("families") or {}
    by_path = a.families.get("byPath") or {}
    for fid, rec in fams.items():
        members = rec.get("members") or []
        if len(members) < 2:
            bad.append((fid, f"{len(members)} member(s)"))
        n = sum(1 for f in by_path.values() if f == fid)
        if n == 0:
            bad.append((fid, "no photographs assigned"))
    return bad


@rule("showcase-reaches",
      "a showcase's deepest rung is close to the photograph it stands beside",
      "the ladder is a claim about what exposure bought; one that stops well "
      "short of the finished picture tells the visitor the wrong story")
def _showcase_reaches(a: Album):
    bad = []
    for obj_id, rec in a.showcase.items():
        steps = rec.get("steps") or []
        if not steps:
            bad.append((obj_id, "showcase with no steps"))
            continue
        mins = [float(s.get("minutes") or 0) for s in steps]
        if any(b < x for x, b in zip(mins, mins[1:])):
            bad.append((obj_id, "rungs are not in ascending order"))
        deepest_rung = max(mins) * 60.0
        photo = a.deepest_seconds(obj_id)
        if photo and deepest_rung and deepest_rung < photo * (1 - RUNG_TOLERANCE):
            bad.append((obj_id,
                        f"deepest rung {deepest_rung / 60:.0f} min against a "
                        f"{photo / 60:.0f} min photograph"))
    return bad


@rule("moving-body-marked",
      "every photograph of a moving body carries a callout",
      "a planet has no catalogue position, so a hand-placed or computed "
      "callout is the only thing that can say which dot it is")
def _moving_body_marked(a: Album):
    bad = []
    for obj_id, entries in a.photos.items():
        obj = a.catalog.get(obj_id) or {}
        if not (obj.get("computeAtRuntime") or obj.get("catalog") == "Solar System"):
            continue
        if obj_id in {"Moon", "Sun"}:
            continue                 # the disc IS the frame; nothing to point at
        for e in entries:
            p = e.get("path")
            ids = {c.get("id") for c in (a.callouts.get(p) or {}).get("callouts", [])}
            if obj_id not in ids:
                bad.append((p, f"{obj_id} is not marked in its own photograph"))
    return bad


@rule("closeup-real",
      "every close-up the album promises is on disk",
      "a Close up button that opens nothing is worse than no button")
def _closeup_real(a: Album):
    bad = []
    for obj_id, rec in a.closeups.items():
        p = rec.get("path")
        if p and not (ROOT / p).exists():
            bad.append((obj_id, f"{p} is missing"))
    return bad


@rule("solve-skip-honoured",
      "nothing the observer excluded from plate solving has a solve",
      "data/solve_skip.json records a person's decision; a later run that "
      "solves it anyway overrides them silently")
def _solve_skip(a: Album):
    bad = []
    for p in a.skip:
        r = (a.solves.get(p) or {}).get("result") or {}
        if r.get("solved"):
            bad.append((p, "excluded from solving, but solved"))
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma-separated rule ids")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--list", action="store_true",
                    help="print the rules and why they exist")
    ap.add_argument("--quiet", action="store_true",
                    help="only the rules that were broken")
    a = ap.parse_args()

    if a.list:
        for r in RULES:
            print(f"{r['id']:<22} {r['statement']}")
            print(f"{'':22} because {r['because']}")
        return 0

    album = Album()
    if not album.photos:
        print("! no data/photos.json — cannot check anything")
        return 2

    raw_exc = load("check_exceptions.json", {})
    exceptions, refused = {}, []
    for rid, entries in raw_exc.items():
        if rid.startswith("_"):
            continue
        for subject, reason in (entries or {}).items():
            if not str(reason).strip():
                refused.append(f"{rid}/{subject}")
                continue
            exceptions.setdefault(rid, {})[subject] = reason

    only = {x.strip() for x in a.only.split(",") if x.strip()}
    results, broken = [], 0
    for r in RULES:
        if only and r["id"] not in only:
            continue
        found = r["fn"](album)
        allowed = exceptions.get(r["id"], {})
        kept = [(s, w) for s, w in found if s not in allowed]
        waived = [(s, allowed[s]) for s, _w in found if s in allowed]
        results.append({"id": r["id"], "statement": r["statement"],
                        "broken": [{"subject": s, "why": w} for s, w in kept],
                        "waived": [{"subject": s, "reason": w} for s, w in waived]})
        if kept:
            broken += 1

    if a.json:
        print(json.dumps({"ok": broken == 0, "rules": results,
                          "refusedExceptions": refused}, indent=1))
        return 1 if broken else 0

    for res in results:
        n = len(res["broken"])
        if n == 0 and a.quiet:
            continue
        mark = "FAIL" if n else "ok  "
        extra = f"   ({len(res['waived'])} waived)" if res["waived"] else ""
        print(f"  {mark} {res['id']:<22} {res['statement']}{extra}")
        for b in res["broken"][:12]:
            print(f"         {b['subject']}: {b['why']}")
        if n > 12:
            print(f"         … and {n - 12} more")

    if refused:
        print(f"\n! {len(refused)} exception(s) with no reason given, ignored: "
              + ", ".join(refused))
    print(f"\n{broken} rule(s) broken of {len(results)} checked")
    return 1 if broken else 0


if __name__ == "__main__":
    raise SystemExit(main())
