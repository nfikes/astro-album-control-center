#!/usr/bin/env python3
"""What a night actually delivered — and the NEW_OBJECT_IDS block for it.

Why this exists
---------------
Writing up a drop needs the same handful of facts every time: which targets
came in, how many exposures each got tonight versus across all nights, how many
minutes that is, which are new to the album and which are re-shoots, and which
cross the ~30-sub line into the deep path. On the 2026-08-19/20 deposit all of
that was assembled by hand, and it is exactly the kind of counting that is
tedious to do and easy to get subtly wrong.

Two traps this removes:

  * **Catalogue aliases.** The telescope writes "NGC 6494", the album files it
    under "M23". Three of sixteen targets that night were aliased, and a
    hand-built NEW_OBJECT_IDS listing the NGC names would have badged nothing
    while publish cheerfully reported "16 marked new".
  * **Depth is cumulative.** A target with 9 new subs looks thin and is not, if
    the stash holds 15 from an earlier night. Both NGC 6664 and NGC 6712
    arrived that way and both belong in the deep path once merged.

Usage
-----
    python tools/deposit_inventory.py --since 2026-08-19
    python tools/deposit_inventory.py --since 2026-08-19 --ids-only
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import field_identity            # noqa: E402
STASH = ROOT / "seestar_stash"

DEEP_SUBS = 30          # the classification line in the skill
# The main camera writes `Light_<Target>_10.0s_IRCUT_20260903-001349.fit`.
# The WIDE camera writes `20260903-001349.fit` — no `Light_` prefix, no
# exposure token, and no leading underscore before the date.  Requiring that
# underscore made MilkyWay's 301 subs invisible on 2026-09-03: no row, no
# warning, and nothing anywhere to notice.  Match either shape.
SUB_RE = re.compile(r"(?:^|_)(\d{8})-(\d{6})\.fit$")
WIDE_RE = re.compile(r"^\d{8}-\d{6}\.fit$")
EXP_RE = re.compile(r"_(\d+(?:\.\d+)?)s_")


def _sub_exposure(name: str, default: float = 10.0) -> float:
    """One sub's OWN exposure, read from its filename.

    Read per sub rather than once per folder.  A re-shot target legitimately
    mixes lengths — M 8 is 238 x 10 s plus 449 x 20 s — and sampling the first
    sub then multiplying by the cumulative count read 229.0 min against a true
    189.3 on 2026-08-29, 21% high.  Wide-camera names carry no exposure token
    at all, which is what the default is for; EXPTIME reads 10.0 in every wide
    sub header measured so far.
    """
    m = EXP_RE.search(name)
    return float(m.group(1)) if m else default


def _photos() -> dict:
    p = ROOT / "data" / "photos.json"
    if not p.exists():
        raise SystemExit("no data/photos.json — run rescan.py first")
    return json.loads(p.read_text(encoding="utf-8"))


def obj_id_for(folder: str, by_object: dict) -> str | None:
    """Resolve a telescope folder name to the album's object id.

    Done by looking up a photo file the album already indexed rather than by
    parsing the name, because the album applies catalogue aliases that the
    telescope does not: "NGC 6494" is filed as "M23", "IC 4725" as "M25",
    "NGC 6694" as "M26". Guessing from the folder name gets those wrong.
    """
    prefix = f"photos/{folder}_"
    for oid, entries in by_object.items():
        for e in entries:
            if (e.get("path") or "").startswith(prefix):
                return oid
    return None


def _pointing_groups(subs, tol_deg: float = 1.5) -> list[tuple]:
    """Distinct sky pointings inside one _sub folder.

    The Seestar names a folder after the object it THINKS it is on, and it
    reuses "Unknown" for every pointing it cannot identify. So one folder can
    hold frames of completely unrelated sky — on 2026-08-21, Unknown_sub held
    83 subs across FOUR fields (Cas 23h+62, Oph 17h-03, Lyr 18h+40, and that
    night's Sgr 18h-17). Cumulative depth is meaningless across those, and
    stacking the folder as one target would register unrelated frames
    together.

    Cheap to detect: the mount writes RA/DEC into every sub's header.
    """
    from collections import defaultdict
    try:
        from astropy.io import fits
    except Exception:
        return []
    groups = defaultdict(int)
    for f in subs:
        try:
            h = fits.getheader(str(f))
            ra, dec = float(h.get("RA")), float(h.get("DEC"))
        except Exception:
            continue
        for (gra, gdec) in list(groups):
            import math
            if math.hypot((ra - gra) * math.cos(math.radians(dec)),
                          dec - gdec) < tol_deg:
                groups[(gra, gdec)] += 1
                break
        else:
            groups[(round(ra, 2), round(dec, 2))] += 1
    return sorted(groups.items(), key=lambda kv: -kv[1])


def _centre_of_pointings(pointings) -> tuple[float, float] | None:
    """(RA hours, Dec deg) at the middle of everything this folder shot."""
    if not pointings:
        return None
    return field_identity.centre_of(
        [(ra / 15.0, dec, n) for (ra, dec), n in pointings])


def identities_for(row: dict, bodies=None, curated=None) -> list[dict]:
    """What to call a folder the album has no object for.

    The Seestar writes "Unknown" whenever it cannot name what it is looking
    at, so these arrive with no identity and print as `??`. A frame always
    has one fact that cannot be unknown -- where it was pointed -- so that
    is what names it, unless something famous is sitting in the middle.

    Returns one entry per MOSAIC, not per tile. A folder normally holds one;
    "Unknown" folders hold several, because the name is reused for every
    field the telescope could not identify, and those captures can be
    months and sixty degrees apart. Naming them from a single averaged
    centre puts the label on empty sky between them. Nothing is split on
    disk -- each mosaic stays whole, and this only says what each one is.
    """
    if row.get("objId"):
        return []
    pts = row.get("pointings") or []
    if not pts:
        return []
    P = [(ra / 15.0, dec, n) for (ra, dec), n in pts]
    out = []
    for g in field_identity.cluster_pointings(P):
        ra_h, dec = field_identity.centre_of(g)
        ident = field_identity.identify(ra_h, dec, bodies, curated)
        ident["subs"] = sum(t[2] for t in g)
        ident["tiles"] = len(g)
        out.append(ident)
    return out


def _night_key(m: "re.Match") -> str:
    """YYYYMMDD of the OBSERVING night a sub belongs to (noon to noon)."""
    from datetime import datetime, timedelta
    t = datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
    return (t - timedelta(hours=12)).strftime("%Y%m%d")


def newest_night(max_age_days: int = 14) -> str | None:
    """The most recent observing night the stash holds, as YYYY-MM-DD.

    A deposit is not always the same day as the night it carries. On
    2026-09-20 the telescope was plugged in at midday holding frames shot on
    the evening of the 18th, and Categorize failed outright — "no captures on
    or after 2026-09-20" — because the window was derived from the clock
    rather than from the data. observing_night() already corrects for a press
    after midnight; it cannot correct for a press two days later.

    Bounded by max_age_days on purpose. Falling back to whatever is newest
    with no limit would mean a deposit that added nothing quietly re-reports
    a night from weeks ago as "what tonight delivered", which is worse than
    saying there is nothing new. Outside the window this returns None and the
    caller keeps the clock's answer.
    """
    if not STASH.is_dir():
        return None
    from datetime import datetime, timedelta
    best = ""
    for sub_dir in STASH.glob("*_sub"):
        for f in sub_dir.glob("*.fit"):
            m = SUB_RE.search(f.name)
            if m:
                k = _night_key(m)
                if k > best:
                    best = k
    if not best:
        return None
    try:
        when = datetime.strptime(best, "%Y%m%d")
    except ValueError:
        return None
    if datetime.now() - when > timedelta(days=max_age_days):
        return None
    return when.date().isoformat()


def scan(since: str) -> list[dict]:
    if not STASH.is_dir():
        raise SystemExit(f"no stash at {STASH}")
    since_key = since.replace("-", "")
    by_object = _photos().get("byObject", {})
    rows = []
    for sub_dir in sorted(STASH.glob("*_sub")):
        folder = sub_dir.name[:-4]
        subs = sorted(sub_dir.glob("*.fit"))
        if not subs:
            continue
        # By OBSERVING night (noon to noon), not the calendar date in the
        # name. The night before's after-midnight frames carry the next day's
        # date, and counted that way the 2026-09-10 inventory reported 193
        # NGC 6960 subs as "tonight" that were shot the previous night.
        tonight = [f for f in subs
                   if (m := SUB_RE.search(f.name)) and _night_key(m) >= since_key]
        if not tonight:
            continue
        exp = _sub_exposure(tonight[0].name)
        # Sum each sub's own exposure instead of scaling one sample, and keep
        # the distinct lengths so a mixed-exposure re-shoot is visible rather
        # than merely wrong.
        exposures = sorted({_sub_exposure(f.name) for f in subs})
        minutes = sum(_sub_exposure(f.name) for f in subs) / 60.0
        tonight_min = sum(_sub_exposure(f.name) for f in tonight) / 60.0
        # The wide camera is a DIFFERENT INSTRUMENT (6 mm, 55"/px over
        # 33 x 59 deg).  It goes through tools/wide_field.py and never through
        # pipeline/pipelines.py, so sub count must not route it deep.
        wide = all(WIDE_RE.match(f.name) for f in subs)
        # stack() refuses a mosaic folder outright — the Seestar stitches on
        # device and its own export is the image that ships.  Sub count alone
        # put a 121-sub mosaic in the deep column.
        mosaic = "mosaic" in folder.lower()
        oid = obj_id_for(folder, by_object)
        entries = by_object.get(oid, []) if oid else []
        dates = sorted({e.get("date") for e in entries if e.get("date")})
        earlier = [d for d in dates if d < since]
        # Does this target ALREADY have a conditioned render in the album?
        # If so it must be re-conditioned from every night stacked together,
        # whatever tonight's count was — otherwise the thinner night ships a
        # worse picture and publish refuses the deploy for exactly that.
        had_render = any(
            (e.get("device") or "").lower() == "conditioned"
            or "_conditioned" in Path(e.get("path", "")).stem
            for e in entries if (e.get("date") or "") < since)
        rows.append({
            "folder": folder,
            "objId": oid,
            "tonight": len(tonight),
            "total": len(subs),
            "exp": exp,
            "exposures": exposures,
            "minutes": minutes,
            "tonight_min": tonight_min,
            "wide": wide,
            "mosaic": mosaic,
            "reshot": bool(earlier),
            "earlier": earlier,
            "had_render": had_render,
            "deep": (len(subs) >= DEEP_SUBS or had_render)
                    and not wide and not mosaic,
            "pointings": (_pts := _pointing_groups(subs)),
            # The centre of everything this folder points at, weighted by how
            # many subs went to each tile. One value for a mosaic, because a
            # mosaic is ONE photograph -- see tools/field_identity.py.
            "centre": _centre_of_pointings(_pts),
        })
    rows.sort(key=lambda r: -r["minutes"])
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--since", default=None,
                    help="first calendar date of the drop, YYYY-MM-DD "
                         "(the EARLIER date when the session crosses midnight)")
    ap.add_argument("--ids-only", action="store_true",
                    help="print just the NEW_OBJECT_IDS block")
    a = ap.parse_args()

    if not a.since:
        ap.error("--since is required unless --new-band is given")

    rows = scan(a.since)
    if not rows:
        print(f"no captures on or after {a.since} in {STASH}")
        return 1

    # Name whatever the album has no object for, before anything is printed.
    if any(not r["objId"] for r in rows):
        _bodies, _curated = field_identity.load_bodies()
        for r in rows:
            r["_identities"] = identities_for(r, _bodies, _curated)

    if not a.ids_only:
        print(f"{'target':14s} {'objId':10s} {'tonight':>7} {'all':>5} "
              f"{'min':>6}  {'route':<6} {'status'}")
        print("-" * 70)
        for r in rows:
            route = "deep" if r["deep"] else "thin"
            if r["deep"] and r["had_render"] and r["total"] < DEEP_SUBS:
                route = "deep*"          # forced by an existing render, not by count
            if r["mosaic"]:
                route = "mosaic"         # ship the Seestar export; stack() refuses
            if r["wide"]:
                route = "wide"           # tools/wide_field.py, not pipelines.py
            ids = r.get("_identities") or []
            shown = (r["objId"] or (f"~{len(ids)} mosaics" if len(ids) > 1
                                    else ("~" + ids[0]["id"]) if ids else "??"))
            print(f"{r['folder']:14s} {shown:10s} "
                  f"{r['tonight']:7d} {r['total']:5d} {r['minutes']:6.1f}  "
                  f"{route:<6} "
                  f"{'RE-SHOT ' + ','.join(r['earlier']) if r['reshot'] else 'new'}")
        # A MOSAIC is many pointings on purpose and they are meant to be
        # combined; a reused folder name is many pointings by accident and
        # they are not. Same measurement, opposite conclusions, so say which.
        mixed = [r for r in rows if len(r.get("pointings") or []) > 1]
        for r in mixed:
            is_mosaic = "mosaic" in r["folder"].lower()
            print()
            if is_mosaic:
                print(f"  ~ {r['folder']}_sub is a MOSAIC: {len(r['pointings'])} "
                      f"tiles, combined on purpose. Listed so the tile pattern "
                      f"is visible, not as a problem:")
            else:
                print(f"  !! {r['folder']}_sub holds {len(r['pointings'])} DIFFERENT "
                      f"pointings and is NOT named as a mosaic. The Seestar "
                      f"reuses a folder name (notably 'Unknown') for unrelated "
                      f"sky, so cumulative depth is meaningless here and "
                      f"stacking the folder would register unrelated fields "
                      f"together:")
            for (ra, dec), n in r["pointings"]:
                h = ra / 15.0
                print(f"       {n:4d} subs at {int(h):02d}h{int((h % 1) * 60):02d}m "
                      f"{dec:+.1f} deg")
            if not is_mosaic:
                print(f"       Use ONLY the current pointing as this target's subs.")
        if any(r["had_render"] and r["total"] < DEEP_SUBS for r in rows):
            print(f"\n  deep* = under {DEEP_SUBS} subs but ALREADY has a conditioned "
                  f"render, so it must be re-conditioned from every night stacked\n"
                  f"          together — a thinner night alone ships a worse picture "
                  f"and publish refuses the deploy.")

        wide_rows = [r for r in rows if r["wide"]]
        if wide_rows:
            names = ", ".join(r["folder"] for r in wide_rows)
            print()
            print(f"  wide = the 6 mm WIDE camera ({names}). A different "
                  f"instrument: 55 arcsec/px over")
            print(f"         33 x 59 deg, homography registration, and it goes "
                  f"through tools/wide_field.py —")
            print(f"         never pipeline/pipelines.py.")
        mosaic_rows = [r for r in rows if r["mosaic"]]
        if mosaic_rows:
            names = ", ".join(r["folder"] for r in mosaic_rows)
            print()
            print(f"  mosaic = stitched on device ({names}). stack() refuses "
                  f"these, so the Seestar's own")
            print(f"           export is what ships — and then "
                  f"tools/mosaic_warp.py, always.")
        for r in [r for r in rows if len(r["exposures"]) > 1]:
            lens = ", ".join(f"{e:g}s" for e in r["exposures"])
            print()
            print(f"  ~ {r['folder']} mixes exposures: {lens}. Cumulative "
                  f"minutes are summed per sub,")
            print(f"       not scaled from one. Beware that '10.0s' sorts "
                  f"before '20.0s', so a")
            print(f"       reference_frame.txt index puts the OLD night first.")

        subs_tonight = sum(r["tonight"] for r in rows)
        mins_tonight = sum(r["tonight_min"] for r in rows)
        deep = [r for r in rows if r["deep"]]
        reshot = [r for r in rows if r["reshot"]]
        unknown = [r for r in rows if not r["objId"]]
        print(f"\n{len(rows)} targets, {subs_tonight} subs tonight, "
              f"{mins_tonight:.1f} min of new exposure")
        print(f"  deep (>= {DEEP_SUBS} subs, cumulative): {len(deep)} — "
              f"{', '.join(r['folder'] for r in deep) or 'none'}")
        print(f"  re-shot (stack ALL nights, --stack-preview): {len(reshot)} — "
              f"{', '.join(r['folder'] for r in reshot) or 'none'}")
        if unknown:
            print(f"  ! not yet in the album, run rescan.py after ingest: "
                  f"{', '.join(r['folder'] for r in unknown)}")
            print(f"    named from the centre of the frame (~ = derived, "
                  f"not the telescope's):")
            for r in unknown:
                ids = r.get("_identities") or []
                if not ids:
                    print(f"      {r['folder']:20s} no pointing in the headers "
                          f"— cannot be named")
                    continue
                if len(ids) > 1:
                    print(f"      {r['folder']} holds {len(ids)} SEPARATE "
                          f"mosaics — the Seestar reuses this folder name for "
                          f"every field it cannot identify. Each stays whole; "
                          f"they are only named apart:")
                for d in ids:
                    ra_h, dec = d["ra"], d["dec"]
                    where = (f"{int(ra_h):02d}h{int((ra_h % 1) * 60):02d}m "
                             f"{dec:+.1f} deg")
                    why = (f"{d['catalog']} {d['sep_deg']} deg off centre"
                           if d["source"] == "catalogue"
                           else "already in the catalogue"
                           if "already" in d["source"]
                           else "nothing major within "
                                f"{field_identity.NEAR_CENTRE_DEG} deg")
                    head = r["folder"] if len(ids) == 1 else ""
                    print(f"      {head:20s} {d['id']:12s} {d['name']}")
                    print(f"      {'':20s} {d['subs']:4d} subs, "
                          f"{d['tiles']} tile(s), centre {where} — {why}")
        aliased = [r for r in rows
                   if r["objId"] and r["objId"] != r["folder"].replace(" ", "")]
        if aliased:
            print(f"  aliases the album applies (use the objId, not the folder): "
                  + ", ".join(f"{r['folder']}->{r['objId']}" for r in aliased))
        print()

    print("// array order IS grid order")
    print("const NEW_OBJECT_IDS = [")
    print(f"  // {a.since} drop. Deepest first.")
    shown_thin = False
    for r in rows:
        if not r["objId"]:
            continue
        if not r["deep"] and not shown_thin:
            print("  // Shipped as the telescope delivered them:")
            shown_thin = True
        note = (f"{r['total']} x {r['exp']:g} s"
                + (", both nights stacked" if r["reshot"] else ""))
        print(f'  "{r["objId"]}",'.ljust(14) + f"// {r['folder']} — {note}")
    print("];")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
