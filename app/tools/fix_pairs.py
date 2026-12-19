#!/usr/bin/env python3
"""Repair every before/after pair whose two sides show different framings.

    python tools/fix_pairs.py --dry-run
    python tools/fix_pairs.py

Runs in the `ship` stage behind "Ship to album", after ship_rebuilt, so a
re-framed render gets an honest "before" in the same press that ships it.

Every conditioned render (deposit_check's own test) is given the "before"
the Check button would see: a declared pair in photo_options.json, else a
same-date raw. When that before is missing or its framing disagrees
(tools/pair_framing.py):

  1. another photo of the object that DOES share the render's framing
     becomes the before, the same capture date preferred;
  2. else, when the target's master still has the render's framing, our own
     unconditioned preview of that master is exported
     (stack_preview.ship_stack_preview) as a NEW file,
     photos/<stem>_<date>_raw.jpg. Same pixels before conditioning, so the
     slider is exact. Never over the declared raw: pipelines._preview_dst
     writes in place, and for NGC 6604 that raw is the telescope's own
     August photograph;
  3. else the render stands alone, and the row records why
     (`standaloneWhy`), which the Check button reads as a reviewed state
     rather than a missing pair. Running this again leaves it alone.

Exporting a preview is not conditioning (no stack, no restack): it reads a
master that already exists, so the Condition gate does not apply.

The pairs this was written for, found on the live site 2026-09-13:
IC 1318B paired with the Sadr Region, NGC 6866 (08-01) with a frame turned
158 deg, NGC 6791 (08-18) and NGC 6604 with frames 0.4 deg away and ~24 deg
turned, NGC 6791 (08-04) with a raw turned 7 deg while another raw matched
it exactly, and an NGC 6960 Enhanced export with a different night.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))   # config, solve_missing
OPTS = ROOT / "data" / "photo_options.json"
PHOTOS = ROOT / "data" / "photos.json"
CACHE = ROOT / "data" / "astap_cache.json"
RENDER = re.compile(r"^(?P<stem>.+)_(?P<date>\d{4}-\d{2}-\d{2})_conditioned\.jpg$")


def pair_row(raw: str, render: str) -> list[dict]:
    return [{"path": raw, "label": "↓", "title": "Download raw image"},
            {"path": render, "label": "↓★", "title": "Download conditioned image"}]


def solo_row(render: str) -> list[dict]:
    return [{"path": render, "label": "↓ Download", "title": "Download this image"}]


def target_for(stem: str):
    import pipelines as P
    for tid, t in P.TARGETS.items():
        if (t.ship_stem or t.obj_name) == stem:
            return tid, t
    return None, None


def master_agrees(tid: str, render: str, cache: dict) -> tuple[bool, str]:
    """Plate-solve the target's master and compare it with the render."""
    import solve_missing as S
    from pair_framing import compare, framing
    rf = framing(render, cache)
    master = ROOT / "siril" / tid / "output" / f"{tid}_master.fits"
    if rf is None or not master.exists():
        return False, "no solved render or no master"
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "master.fit"          # ASTAP will not solve a .fits name
        shutil.copy2(master, p)
        r = S.solve_one(p, rf["ra"], rf["dec"], fov_deg=0, radius=10)
        if not r.get("solved"):
            r = S.solve_one(p, rf["ra"], rf["dec"], fov_deg=0, radius=10,
                            downsample=0, max_stars=1000)
    mf = framing("master", {"master": {"result": r}})
    if mf is None:
        return False, "master does not plate-solve"
    return compare(mf, rf)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--keep-telescope-before", action="store_true",
                    help="leave a telescope export as the before (the default replaces it with our stack)")
    a = ap.parse_args()

    from deposit_check import _is_conditioned, raw_stack_exempt
    from pair_framing import agree
    cache = json.loads(CACHE.read_text(encoding="utf-8"))
    photos = json.loads(PHOTOS.read_text(encoding="utf-8"))
    opts = (json.loads(OPTS.read_text(encoding="utf-8")).get("byPath") or {})
    exempt = raw_stack_exempt()

    changes: dict[str, tuple[list[dict], str | None, str]] = {}
    for oid, entries in photos.get("byObject", {}).items():
        if oid in exempt:
            continue
        for e in entries:
            if not _is_conditioned(e):
                continue
            render = e["path"]
            rec = opts.get(render) or {}
            dl = rec.get("downloads") or []
            # The before the Check button sees: declared, else same date.
            raw = None
            if len(dl) == 2 and dl[0].get("path") and dl[0]["path"] != render:
                raw = dl[0]["path"]
            elif rec.get("standaloneWhy"):
                continue                      # reviewed: nothing shares it
            else:
                same = [o for o in entries if not _is_conditioned(o)
                        and o.get("date") == e.get("date")]
                raw = same[0]["path"] if same else None
            # 0. OUR stack is the before (owner 2026-11-30: "raw stacks should be recomputed with the
            #    start of the adaptive sky pipeline meaning the raw stacks are touched up a little bit
            #    before being simply stacked and stretched"). The master is that: the subs organised,
            #    cloud-weighted and held out by the pipeline's first steps, then stacked; the preview
            #    only colour-calibrates and stretches it. A telescope export as the before is replaced
            #    whenever the master still has the render's framing (ship_rebuilt refreshes ours on
            #    every later ship). The telescope's file stays in photos/, only the pair changes.
            m0 = RENDER.match(Path(render).name)
            if m0 and not (raw or "").endswith("_raw.jpg") and not a.keep_telescope_before:
                tid0, t0 = target_for(m0.group("stem"))
                if tid0 and (ROOT / "siril" / tid0 / "output" / f"{tid0}_master.fits").exists():
                    good, mwhy = master_agrees(tid0, render, cache)
                    if good:
                        dst = ROOT / "photos" / f"{m0.group('stem')}_{m0.group('date')}_raw.jpg"
                        print(f"{Path(render).name}: before {Path(raw).name if raw else '(none)'} -> "
                              f"our stack {dst.name} (master matches: {mwhy})")
                        try:
                            if not a.dry_run:
                                from stack_preview import ship_stack_preview
                                ship_stack_preview(tid0, t0.obj_name, t0.ra, t0.dec, dst=dst)
                            changes[render] = (pair_row(f"photos/{dst.name}", render), None, oid)
                            continue
                        except (Exception, SystemExit) as ex:     # noqa: BLE001 -- keep the old before
                            print(f"  our stack preview failed ({ex}); the before is unchanged")
            if raw and (ROOT / raw).exists():
                ok, why = agree(raw, render, cache)
                if ok:
                    # AGREEING IS NOT THE SAME AS BEING WRITTEN DOWN.
                    #
                    # `raw` here may be a declared pair, or it may be a
                    # same-date raw that merely happens to match. For the
                    # second kind nothing was recorded, and the site builds
                    # its before/after slider from photo_options.json — so
                    # twenty renders shipped on 2026-09-21 had a perfectly
                    # good partner sitting beside them and no slider,
                    # because ship dates a first-time render from the
                    # object's raw stack and the two therefore always share
                    # a date. Silent agreement, no control on screen.
                    #
                    # So when the match is implicit, make it explicit.
                    if len(dl) == 2:
                        continue
                    print(f"\n{Path(render).name}\n"
                          f"  before {Path(raw).name}: matches but was never "
                          f"written down — recording the pair")
                    changes[render] = (pair_row(raw, render), None, oid)
                    continue
            else:
                why = "no before" if not raw else f"{Path(raw).name} is missing"
            name = Path(render).name
            print(f"\n{name}\n  before {Path(raw).name if raw else '(none)'}: {why}")

            # 1. a sibling that matches
            m = RENDER.match(name)
            date = m.group("date") if m else e.get("date")
            matches = [o for o in entries if o["path"] != render
                       and not _is_conditioned(o)
                       and agree(o["path"], render, cache)[0]]
            matches.sort(key=lambda o: (o.get("date") != date, o.get("date") or ""))
            if matches:
                pick = matches[0]["path"]
                print(f"  -> re-paired with {Path(pick).name} (same framing)")
                changes[render] = (pair_row(pick, render), None, oid)
                continue

            # 2. our own preview of a master that still has this framing
            tid, t = target_for(m.group("stem")) if m else (None, None)
            if tid:
                good, mwhy = master_agrees(tid, render, cache)
                if good:
                    dst = ROOT / "photos" / f"{m.group('stem')}_{date}_raw.jpg"
                    print(f"  -> export our stack preview of {tid} as {dst.name} "
                          f"(master matches: {mwhy})")
                    if not a.dry_run:
                        from stack_preview import ship_stack_preview
                        ship_stack_preview(tid, t.obj_name, t.ra, t.dec, dst=dst)
                    changes[render] = (pair_row(f"photos/{dst.name}", render),
                                       None, oid)
                    continue
                why = f"its master {tid} no longer has this framing ({mwhy})"

            # 3. stand alone, and say why
            print(f"  -> shown alone: no photo shares its framing")
            changes[render] = (solo_row(render),
                               f"no photo shares its framing; was {why}", oid)

    print(f"\n{len(changes)} pair(s) repaired")
    if a.dry_run or not changes:
        return 0
    from jsonfile import edit

    def apply(d):
        for render, (row, why, oid) in changes.items():
            rec = d["byPath"].setdefault(render, {"objId": oid})
            rec["downloads"] = row
            if why:
                rec["standaloneWhy"] = why
            else:
                rec.pop("standaloneWhy", None)
    edit(str(OPTS), apply)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
