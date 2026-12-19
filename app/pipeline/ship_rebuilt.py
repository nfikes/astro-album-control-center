#!/usr/bin/env python3
"""Ship the rebuilt renders into photos/, replacing each in place.

Runs AFTER pipeline/rebuild_all.py, and only once its output has been verified
(experiments/verify_rebuild.py). Nothing here re-renders anything.

Two jobs, and the second is the one that is easy to forget:

  1. `pipelines.ship()` copies each rebuilt preview over the render already in
     photos/. It keeps the EXISTING filename, so data/photo_options.json
     entries and the compare pair stay attached instead of being orphaned
     beside a new date.

  2. Any target whose slider "before" is OUR stack preview needs that preview
     regenerated. The 2026-08-20 rebuild changed the framing (CFA drizzle
     moved the registration reference; MURK.md 21), so a preview exported
     from the old master no longer aligns with the new render — and the pair
     would ship visibly rotated. Targets whose "before" is the Seestar's own
     JPG are unaffected here: that pair was always cross-crop and publish
     registers it with ORB.

Which targets need (2) is read from data/photo_options.json rather than
guessed, because the raw half of a declared pair is an arbitrary path.

Usage:
  python pipeline/ship_rebuilt.py --dry-run
  python pipeline/ship_rebuilt.py
  python pipeline/ship_rebuilt.py m17 ngc891
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import pipelines as P                                        # noqa: E402

ROOT = HERE.parent
import os as _os_aw
import sys as _sys_aw
if _os_aw.path.join(str(ROOT), "tools") not in _sys_aw.path:
    _sys_aw.path.append(_os_aw.path.join(str(ROOT), "tools"))
from jsonfile import atomic_write_text  # noqa: E402 -- one crash-safe writer for data files (watertight 12-18)


def our_preview_targets() -> dict[str, str]:
    """{shipped conditioned path -> raw path} where the raw half is OUR stack
    preview, i.e. a file this repo produces rather than a Seestar export."""
    opts = ROOT / "data" / "photo_options.json"
    out: dict[str, str] = {}
    if not opts.exists():
        return out
    bp = (json.loads(opts.read_text(encoding="utf-8")).get("byPath") or {})
    for path, v in bp.items():
        dl = (v or {}).get("downloads") or []
        if len(dl) != 2:
            continue
        raw = (dl[0] or {}).get("path") or ""
        # Our previews are the ones stack_preview.py writes: "<stem>_<date>_raw.jpg".
        # A Seestar export is either "<stem>_<date>.jpg" or "Stacked_*"/"Enhanced_*".
        if raw.endswith("_raw.jpg"):
            out[path] = raw
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("targets", nargs="*")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--add-new", action="store_true",
                    help="also ship a render for a target that has no "
                         "conditioned photograph yet. ADDS an image to the "
                         "album, which is an editorial act — see below")
    a = ap.parse_args()

    needs_preview = our_preview_targets()
    CROPS = ROOT / "data" / "crops.json"
    RAWREC = ROOT / "data" / "raw_previews.json"
    crops = json.loads(CROPS.read_text(encoding="utf-8")) if CROPS.exists() else {}
    rawrec = json.loads(RAWREC.read_text(encoding="utf-8")) if RAWREC.exists() else {}
    # Only renders the Condition gate produced from NEW data ship
    # (data/gate_passed.json). Shipping every render in siril/*/output would
    # publish re-renders nobody asked for: a run stopped on 2026-09-11 left
    # 17 of them, newer than the published files and made from the same
    # masters. Naming targets overrides the list.
    sys.path.insert(0, str(ROOT / "tools"))
    from new_data_gate import clear_shippable, shippable
    # THE FLOW (owner 2026-12-13): "Condition new images go to the review, you confirm or deny them, confirm bucket
    # gets sent to album and deletes itself, deny gets redone to be rerated, repeat." Ship ships the CONFIRM bin: a
    # render that only passed the Condition gate is in review/ to be rated (the condition stage's --out), never
    # straight into the album. Naming targets still overrides.
    # owner 2026-12-13: "For every image in our pipeline we should watermark the edge with ASIP 2 or ASIP 3. Mind going
    # through our album and doing that?" -- photos/ has one door, this one: every untagged album render whose version
    # is known gets its faint ASIP tag (tools/asip_tag_album.py; held ones are named), on every press, Confirm or not
    if not a.dry_run:
        try:
            import asip_tag_album
            _tg = asip_tag_album.apply()
            print(f"ASIP tag: {len(_tg['tagged'])} album photos tagged, {len(_tg['held'])} held, {len(_tg['failed'])} failed")
        except Exception as e:                                # noqa: BLE001
            print(f"! ASIP tag pass skipped ({type(e).__name__}: {e})")
    from bins import CONFIRM as _CB
    _inbin = json.loads((_CB / "confirmed.json").read_text(encoding="utf-8")).get("photos", {}) \
        if (_CB / "confirmed.json").exists() else {}
    ids = a.targets or sorted(_inbin)
    if not ids:
        print("the Confirm bin is empty — nothing to ship (confirm photos in the Image inspector first)")
        return 0
    shipped, previews, skipped = [], [], []
    ready, album_of = {}, {}                                # finished in review (<id>.album.json); album file shipped

    # RENDERS HELD BACK BY EYE. The gate proves a render was made from
    # data nothing else has; it cannot say whether the picture is any
    # good. On 2026-09-21, eight of twenty-five thin renders were not
    # publishable — blotched colour on low Sagittarius fields, a frame
    # with foliage in it, two with nothing visible at all — and the only
    # way to know was to look.
    #
    # Kept as a FILE rather than done by deleting a render or quietly
    # clearing the gate, so the decision has a reason attached, survives
    # the next press, and can be argued with.
    held = {}
    hold_file = ROOT / "data" / "render_hold.json"
    if hold_file.exists():
        try:
            held = json.loads(hold_file.read_text(encoding="utf-8")).get("held", {})
        except ValueError as e:
            print(f"! {hold_file.name} is not valid JSON ({e}) — "
                  f"refusing to ship rather than ignore it")
            return 1

    # THE OWNER'S BUCKETS (2026-12-04). The confirm bucket is the decision: a confirmed photo ships the
    # exact file he confirmed (shipping_review/confirm, sha256 in confirmed.json), not whatever render
    # siril/<id>/output holds now -- 28 of 115 confirmed files differed from it (star-level picks, M 8's
    # coverage DBE, NGC 7000's render from before its shared-sky re-stack). A confirm is a later eye
    # than a hold, so it lifts the hold. keep_album.json: he chose the album's current photo -- never replaced.
    from bins import CONFIRM
    confirmed = json.loads((CONFIRM / "confirmed.json").read_text(encoding="utf-8")).get("photos", {})         if (CONFIRM / "confirmed.json").exists() else {}
    kp = ROOT / "shipping_review" / "keep_album.json"
    keep = json.loads(kp.read_text(encoding="utf-8")).get("photos", {}) if kp.exists() else {}
    if confirmed and not a.targets:
        ids = sorted(set(ids) | set(confirmed))

    for tid in ids:
        t = P.TARGETS.get(tid)
        if t is None:
            skipped.append((tid, "unknown target"))
            continue
        if tid in keep:
            skipped.append((tid, "owner kept the album's photo (shipping_review/keep_album.json)"))
            continue
        if tid in confirmed:
            preview = CONFIRM / Path(confirmed[tid].get("render", f"{tid}.jpg")).name
            if not preview.exists():
                skipped.append((tid, f"confirmed file missing: {preview.name}"))
                continue
            want = confirmed[tid].get("sha256")
            if want:
                import hashlib
                if hashlib.sha256(preview.read_bytes()).hexdigest() != want:
                    skipped.append((tid, "confirmed file changed since the owner confirmed it (sha256)"))
                    continue
            _side = CONFIRM / f"{tid}.album.json"            # finished for the album in review: ship it verbatim
            if _side.exists():
                try:
                    import hashlib as _hl
                    _r = json.loads(_side.read_text(encoding="utf-8"))
                    if _r.get("sha256") == _hl.sha256(preview.read_bytes()).hexdigest():
                        ready[tid] = _r
                except ValueError:
                    pass
        elif tid in held:
            skipped.append((tid, f"held by eye: {held[tid]}"))
            continue
        else:
            preview = ROOT / "siril" / tid / "output" / f"{tid}full_protected.jpg"
        if not preview.exists():
            skipped.append((tid, "no rebuilt render"))
            continue
        stem = t.ship_stem or t.obj_name
        existing = sorted((ROOT / "photos").glob(f"{stem}_*_conditioned.jpg"))
        if not existing and not a.add_new:
            skipped.append((tid, "not currently published as a conditioned "
                                 "render — shipping it would ADD an image, "
                                 "which this script does not do without "
                                 "--add-new"))
            continue
        if not existing:
            # ADDING, on purpose.
            #
            # The refusal above is right by default: which photographs an
            # album contains is a decision, not a consequence of a render
            # having been produced. It is taken here because it was made
            # explicitly on 2026-09-21 — "you can condition as many photos
            # as you would like. They must be Galaxy, Nebula/supernova/
            # planetary, star clusters/starfields, to earn a condition" —
            # and the 21 targets authored that day are exactly those.
            #
            # ship() already handles a first-time target: it dates the file
            # from the object's RAW stack rather than from the clock, so
            # the new render pairs with the picture it is to be compared
            # against instead of claiming to be a fresh observation.
            print(f"  {tid:10} ADDING — no conditioned render published yet")
        dst = existing[-1] if existing else None
        raw = needs_preview.get(f"photos/{dst.name}") if dst else None
        if a.dry_run:
            print(f"  {tid:10} -> {dst.name if dst else '(new file)'}"
                  + (f"   + regenerate preview {Path(raw).name}" if raw else ""))
            shipped.append(tid)
            if raw:
                previews.append(tid)
            continue

        out = P.ship(t, preview, ready=ready.get(tid))
        shipped.append(tid)
        album_of[tid] = out.name
        clear_shippable(tid)
        print(f"  {tid:10} shipped -> {out.name}")
        # THE RAW PIPELINE (owner 2026-12-04: "a uneditable system pipeline that is the most barebones ever, it simply
        # stacks the images ... stretch so you can see it"; with colour calibration, his pick): EVERY shipped photo gets
        # its raw -- the slider's "before" -- from our own master, cropped with the photo's own box so the pair shares a
        # framing (16 photos had none: new photos, and every cropped one, whose full-frame raw no longer matched).
        # Remade only when its master or crop box changed (data/raw_previews.json), so a Ship stays quick.
        rp = Path(raw) if raw else None
        if rp is not None and not rp.is_absolute():
            rp = ROOT / rp
        if rp is None:
            m_ = re.search(r"_(\d{4}-\d{2}-\d{2})_conditioned", out.stem)
            rp = ROOT / "photos" / f"{stem}_{m_.group(1)}_raw.jpg" if m_ else None
        if rp is not None:
            master = ROOT / "siril" / tid / "output" / f"{tid}_master.fits"
            crops = json.loads(CROPS.read_text(encoding="utf-8")) if CROPS.exists() else {}   # P.ship just wrote its crop
            cbox = crops.get(out.name) or {}
            box = cbox if cbox.get("crop") else None
            want = {"master_mtime": round(master.stat().st_mtime, 1) if master.exists() else None,
                    "box": [box["left"], box["top"], box["width"], box["height"]] if box else None}
            have = rawrec.get(rp.name) or {}
            if not (rp.exists() and {k: have.get(k) for k in want} == want):
                from stack_preview import ship_stack_preview
                import time as _time
                for attempt in range(4):
                    try:
                        if box:                         # the record FIRST: stack_preview crops by it
                            crops[rp.name] = dict(box, target=tid, date=_time.strftime("%Y-%m-%d"), raw_of=out.name)
                        elif (crops.get(rp.name) or {}).get("crop"):
                            crops[rp.name] = {"crop": False, "why": "its photo is full frame", "target": tid,
                                              "date": _time.strftime("%Y-%m-%d")}
                        atomic_write_text(CROPS, json.dumps(crops, indent=1), encoding="utf-8")
                        ship_stack_preview(t.id, stem, t.ra, t.dec, dst=rp)
                        rawrec[rp.name] = dict(want, photo=out.name, made=_time.strftime("%Y-%m-%d %H:%M"))
                        previews.append(tid)
                        print(f"  {tid:10} raw (Raw pipeline) -> {rp.name}" + (" (cropped like its photo)" if box else ""))
                        break
                    except SystemExit as e:                  # Siril failed on this stack (12-04: NGC 457's SPCC
                        skipped.append((tid, f"raw not made: {e}"))   # crashed): reported, the Ship goes on
                        print(f"  ! {tid}: raw not made ({str(e).splitlines()[0]})")
                        break
                    except OSError as e:
                        # 2026-12-04: Windows refused to overwrite NGC 6743's preview while something held it open
                        # (WinError 1224) and the whole Ship stopped there: retried, then reported, Ship goes on
                        if attempt == 3:
                            skipped.append((tid, f"raw not made, file held open: {e}"))
                            print(f"  ! {tid}: raw left as it was ({e})")
                        else:
                            _time.sleep(3 * (attempt + 1))
                atomic_write_text(CROPS, json.dumps(crops, indent=1), encoding="utf-8")
                atomic_write_text(RAWREC, json.dumps(rawrec, indent=1), encoding="utf-8")

    # THE BIN EMPTIES ITSELF (owner 2026-12-13): every confirmed photo that shipped leaves confirm/ for the Recycle
    # Bin (the album holds it) and its record moves to confirmed.json "shipped"; one that did not ship stays, with its
    # skip reason below, so confirming another render of it says so.
    if not a.dry_run:
        from bins import empty_confirm
        gone = empty_confirm({t: album_of[t] for t in shipped if t in confirmed and t in album_of})
        print(f"\nConfirm bin: {len(gone)} shipped photo(s) cleared"
              + (f"; {len(confirmed) - len(gone)} stay (not shipped, see skips)" if len(confirmed) > len(gone) else ""))
    print(f"\n{len(shipped)} shipped, {len(previews)} previews regenerated, "
          f"{len(skipped)} skipped")
    for tid, why in skipped:
        print(f"  skip {tid:10} {why}")
    if previews:
        print("\nPreviews regenerated for: " + ", ".join(previews))
    print("\nNext: rescan.py, build_photo_options.py, sync_manifest.py, "
          "src/solve_missing.py, then tools/deposit_check.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
