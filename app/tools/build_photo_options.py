#!/usr/bin/env python3
"""Generate/refresh data/photo_options.json — one entry per published photo.

Two problems this solves.

**Notes were per-object.** `data/notes.json` is keyed `byObjId`, so every
photo of an object shared one note. Saturn has a wide-field Seestar stack
and a 914-frame lucky-imaging stack from video; one note cannot describe
both, and the note that showed read as generic filler on whichever image
it did not fit.

**The option row was inferred, not declared.** The raw/conditioned pair
that drives the two download buttons is matched *by date*: a photo whose
device is "conditioned" pairs with whatever raw shares its capture date.
That is a guess. It silently mispairs when an object has several photos on
one date, and it produces no pair at all when the conditioned copy was
re-rendered on a later date than its raw — which is exactly what happened
to M 63 (raw 07-23, conditioned 07-31).

So every photo now gets an explicit entry saying what belongs beneath it.

The file is **hand-editable and this script preserves hand edits**: it only
fills in entries that are missing, and never overwrites a key that is
already present. Run it after adding photos; commit the result.

**--refresh** exists because "never overwrite" has one failure mode. A row
is written the first time its photo is seen, and it describes the siblings
that existed AT THAT MOMENT. Deposit a conditioned render on Monday and its
raw stack on Tuesday and the Monday row still says "Download this image" —
a lone unlabelled button where every other conditioned photo in the album
offers raw + conditioned, and no before/after slider either, because
publish.py reads the same two-entry row to register the pair. Nothing ever
revisited it. Measured: five photos had rotted this way (NGC 281, NGC 6940,
IC 1805, NGC 6633 and the Lagoon), which is what "I can't download the
conditioned image" turned out to mean.

--refresh re-derives ONLY rows that are still the generated single-button
default and whose photo has since gained a raw sibling. That shape —
one entry, pointing at the photo itself, titled "Download this image" — is
what this script writes when it has nothing better to say; a human who
meant it would have had no reason to type it. Anything else, including a
hand-written row that names other files, is left exactly as it is.

Usage:
  python tools/build_photo_options.py [--prune] [--refresh] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
import os as _os_aw
import sys as _sys_aw
if _os_aw.path.join(str(ROOT), "tools") not in _sys_aw.path:
    _sys_aw.path.append(_os_aw.path.join(str(ROOT), "tools"))
from jsonfile import atomic_write_text  # noqa: E402 -- one crash-safe writer for data files (watertight 12-18)
PHOTOS_JSON = ROOT / "data" / "photos.json"
NOTES_JSON = ROOT / "data" / "notes.json"
OUT_JSON = ROOT / "data" / "photo_options.json"

HEADER = (
    "Per-photo author's notes and the option row rendered beneath each "
    "image. Keyed by ORIGINAL photo path; the website build rewrites the keys to "
    "the published barebones paths. Hand-edit freely — "
    "tools/build_photo_options.py only fills in what is missing and never "
    "overwrites an existing value. `downloads` is an explicit list so the "
    "buttons stop being guessed from capture dates; `note` is per photo, "
    "so two images of the same object can say different things."
)


def derive_downloads(entry: dict, siblings: list[dict]) -> list[dict]:
    """Default option row for one photo, matching the old inferred rules.

    Kept identical to the previous client-side behaviour so regenerating
    this file changes nothing on its own; the value is that each row is
    now written down and can be corrected per photo.
    """
    path = entry["path"]
    dev = (entry.get("device") or "").lower()
    if dev == "conditioned":
        # Only a raw showing the SAME framing can be the slider's other side
        # (tools/pair_framing.py). Date alone paired IC 1318B with the Sadr
        # Region and NGC 6866 with a frame turned 158 deg.
        from pair_framing import agree
        raws = [s for s in siblings
                if (s.get("device") or "").lower() != "conditioned"
                and s.get("path")
                and agree(s["path"], path)[0]]
        # Prefer a raw from the same date, then the most recent raw taken
        # ON OR BEFORE the conditioning date, then simply the most recent.
        #
        # Same-date-only was the old rule and it fails whenever a photo is
        # re-conditioned later than its source — measured: M31, M81, M63 and
        # NGC 6960 all had a raw sibling and all silently lost their
        # before/after slider, which is the one control that demonstrates
        # what the pipeline does.
        same = [r for r in raws if r.get("date") == entry.get("date")]
        pick = None
        if same:
            pick = same[0]
        elif raws:
            cd = entry.get("date") or ""
            earlier = sorted((r for r in raws if (r.get("date") or "") <= cd),
                             key=lambda r: r.get("date") or "")
            pick = earlier[-1] if earlier else sorted(
                raws, key=lambda r: r.get("date") or "")[-1]
        if pick:
            return [
                {"path": pick["path"], "label": "↓",
                 "title": "Download raw image"},
                {"path": path, "label": "↓★",
                 "title": "Download conditioned image"},
            ]
    return [{"path": path, "label": "↓ Download",
             "title": "Download this image"}]


def is_generated_solo(row: object, path: str) -> bool:
    """Is this row the single-button default this script writes?

    One entry, pointing at the photo itself, with the wording from
    derive_downloads. That combination is only ever produced here — it is
    the row for "this photo stands alone", and a person editing the file
    by hand had no reason to type it out. So it is safe to re-derive, and
    it is the only row --refresh will touch.
    """
    if not isinstance(row, list) or len(row) != 1:
        return False
    only = row[0]
    return (isinstance(only, dict)
            and only.get("path") == path
            and only.get("title") == "Download this image")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prune", action="store_true",
                    help="drop entries whose photo no longer exists")
    ap.add_argument("--refresh", action="store_true",
                    help="re-derive download rows that are still the "
                         "generated single-button default but whose photo "
                         "has since gained a raw sibling (see module docstring)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    photos = json.loads(PHOTOS_JSON.read_text(encoding="utf-8"))
    by_object = photos.get("byObject") or {}

    old_notes = {}
    if NOTES_JSON.exists():
        old_notes = (json.loads(NOTES_JSON.read_text(encoding="utf-8"))
                     .get("byObjId") or {})

    existing = {}
    if OUT_JSON.exists():
        existing = (json.loads(OUT_JSON.read_text(encoding="utf-8"))
                    .get("byPath") or {})

    out: dict[str, dict] = {}
    added = filled = kept = refreshed = 0
    live_paths = set()

    for obj_id, entries in by_object.items():
        for e in entries:
            path = e.get("path")
            if not path:
                continue
            live_paths.add(path)
            rec = dict(existing.get(path) or {})
            if path not in existing:
                added += 1
            else:
                kept += 1
            # objId is written in so the file is readable on its own and
            # so a human editing it can see what they are annotating.
            #
            # CORRECTED rather than defaulted, because photos.json is the
            # authority on which object a photograph belongs to and this is
            # only a copy of that for the reader. A rename leaves the copy
            # behind: naming the two "Unknown" fields on 2026-09-20 moved
            # these rows to their new keys and left objId saying "Unknown",
            # which deposit_check caught as a ledger gap — the new object
            # was in the album with no row claiming it.
            if rec.get("objId") != obj_id:
                if "objId" in rec:
                    print(f"  objId corrected: {path}\n"
                          f"      was: {rec['objId']}   now: {obj_id}")
                rec["objId"] = obj_id
            # A generated download row that points at a file which is not
            # this photograph is a rename left half-done, and it ships a
            # button that 404s. It carries no hand edit by construction
            # (is_generated_solo), so re-deriving it loses nothing. This is
            # repaired on every run, not just under --refresh: a broken
            # button is not a preference.
            dl = rec.get("downloads")
            if (isinstance(dl, list) and len(dl) == 1
                    and isinstance(dl[0], dict)
                    and dl[0].get("title") == "Download this image"
                    and dl[0].get("path") != path
                    and not (ROOT / str(dl[0].get("path"))).exists()):
                print(f"  download repaired: {path}\n"
                      f"      was: {dl[0].get('path')}   now: {path}")
                rec["downloads"] = derive_downloads(e, entries)
                refreshed += 1
            if "downloads" not in rec:
                rec["downloads"] = derive_downloads(e, entries)
                filled += 1
            elif a.refresh and is_generated_solo(rec["downloads"], path):
                # Only a stale default, and only when re-deriving actually
                # says something new — a solo photo that is still solo keeps
                # the row it has and is not counted as a refresh.
                fresh = derive_downloads(e, entries)
                if len(fresh) > 1:
                    print(f"  refreshed: {path}\n"
                          f"      was: [{rec['downloads'][0]['path']}]\n"
                          f"      now: {[d['path'] for d in fresh]}")
                    rec["downloads"] = fresh
                    refreshed += 1
            # NOTE: this script deliberately does NOT write `note`.
            #
            # Author's notes are the owner's writing and are the one thing
            # here a tool must not invent or copy around. A photo with no
            # per-photo note falls back to the per-object note from
            # notes.json in the gallery, so leaving the slot empty loses
            # nothing on screen — it just means no note is attributed to
            # this specific image until the author writes one
            # (tools/set_photo_note.py).
            out[path] = rec

    if not a.prune:
        for path, rec in existing.items():
            if path in live_paths:
                continue
            # An orphan row that is nothing but this script's own generated
            # default carries no hand edit, so keeping it protects nothing and
            # leaves a download button pointing at a missing file — which
            # deposit_check FAILS. That is what holding a photo back did on
            # 2026-09-18 (Bochum 13). A row a person touched is still kept, and
            # still flagged, because that one is theirs to decide.
            if (isinstance(rec, dict) and set(rec) <= {"objId", "downloads"}
                    and is_generated_solo(rec.get("downloads"), path)):
                continue
            out[path] = rec

    dropped = len(existing) - sum(1 for p in existing if p in out)
    payload = {"note": HEADER, "byPath": dict(sorted(out.items()))}

    print(f"photos: {len(live_paths)}   entries written: {len(out)}")
    print(f"  new entries: {added}   pre-existing kept: {kept}   "
          f"download rows filled: {filled}")
    if a.refresh:
        print(f"  stale default rows refreshed: {refreshed}")
    if a.prune and dropped:
        print(f"  pruned (photo gone): {dropped}")
    inherited = sum(1 for r in out.values()
                    if r.get("noteInheritedFromObject"))
    have_note = sum(1 for r in out.values() if r.get("note"))
    print(f"  notes: {have_note} total, {inherited} still inherited from the "
          f"object (rewrite these to be image-specific)")

    if a.dry_run:
        print("(dry run — nothing written)")
        return 0
    atomic_write_text(OUT_JSON, 
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {OUT_JSON.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
