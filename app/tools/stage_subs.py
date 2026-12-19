#!/usr/bin/env python3
"""Put the right subs from the stash into siril/<target>/subs/.

    python tools/stage_subs.py --list              # what would be staged
    python tools/stage_subs.py ngc6605             # stage one target
    python tools/stage_subs.py --all --dry-run     # every target, no writes

WHY THIS EXISTS
---------------
The deposit archives the telescope into `seestar_stash/`, and the Condition
button runs `rebuild_all.py --skip-stack`, which re-conditions each target
from the master it already has. Nothing in between ever moves a sub. So a
night could be copied, verified, categorised and named, and still not reach
a single render: `siril/ngc6605/subs` held 0 files while the stash held 576.

`pipelines.copy_subs()` does exist, but it copies from `SEESTAR_USB` -- the
drive, which holds one session and is usually unplugged by the time anyone
conditions anything. The stash is the cumulative archive, which is what
"stack all the nights" needs, so that is what this reads.

WHY IT DOES NOT JUST COPY THE FOLDER
------------------------------------
Because the folder is not always one target. pipelines.py records the case
in full: "IC 4604_sub" holds TWO pointings 1.55 deg apart -- 18 subs on one
night centred on the nebula, 29 on another sitting 1.55 deg south --
overlapping by 43%. Stacking that folder registers two different fields
together. The Seestar also reuses "Unknown" for everything it cannot name.

So the subs are grouped by where the mount was actually pointed, and only
the group matching the target's OWN declared position is staged. Same
clustering the naming rule uses -- see tools/field_identity.py.

THE PINNED REFERENCE
--------------------
`reference_frame.txt` stores a 1-based INDEX into the sorted sub list, and
its whole job is that re-stacking never reframes the target. Adding subs can
therefore move it silently onto a different frame. This records which file
the index points at before staging and checks it still points there after,
because a pin that quietly slid is exactly the kind of failure that is only
visible months later in a photograph that no longer matches its pair.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "tools"))

import field_identity as FI                                    # noqa: E402

STASH = ROOT / "seestar_stash"
SIRIL = ROOT / "siril"

# Two pointings are the SAME FIELD, and may be stacked together, when they
# are within this of each other.
#
# Deliberately tighter than field_identity.TILE_LINK_DEG (2.5), which exists
# to separate whole mosaic sessions 8 deg apart. Deciding "is this the same
# target" is a finer question, and 2.5 gets it wrong: it merges IC 4604's
# two pointings, which pipelines.py records as 1.55 deg apart and
# overlapping by only 43%.
#
# Chosen from the frames themselves, not from a rule of thumb. The widest
# legitimate dither measured across the album is NGC 6605 at 0.73 deg
# between its two nights, and M 8 at 1.06 deg across five (largest single
# step 0.61). The narrowest split that must happen is IC 4604 at 1.55. So
# 1.0 sits clear of both, and is under half the frame's 2.2 deg short side,
# meaning anything kept together still overlaps by well over half.
SAME_FIELD_DEG = 1.0


def _targets():
    import pipelines as P
    return P.TARGETS


def _hms_to_hours(s: str) -> float:
    h, m, sec = (list(str(s).split(":")) + ["0", "0"])[:3]
    return abs(float(h)) + float(m) / 60 + float(sec) / 3600 * (1 if float(h) >= 0 else 1)


def _dms_to_deg(s: str) -> float:
    parts = str(s).split(":")
    d = float(parts[0])
    m = float(parts[1]) if len(parts) > 1 else 0.0
    sec = float(parts[2]) if len(parts) > 2 else 0.0
    sign = -1 if str(parts[0]).strip().startswith("-") else 1
    return sign * (abs(d) + m / 60 + sec / 3600)


def read_pointings(files: list[Path]) -> list[tuple[Path, float, float, str, float]]:
    """(path, ra_hours, dec_deg, night, exposure) for each readable sub."""
    from astropy.io import fits
    out = []
    for f in files:
        try:
            h = fits.getheader(str(f))
            out.append((f, float(h["RA"]) / 15.0, float(h["DEC"]),
                        str(h.get("DATE-OBS", ""))[:10],
                        float(h.get("EXPTIME") or h.get("EXPOSURE") or 0)))
        except Exception:
            continue
    return out


_CENTRE_CACHE: dict = {}


def _own_field_centre(tid: str, t):
    """Where a target's OWN folder actually points (ra_hours, dec_deg).

    Reads only `t.usb_folder`, never the also_folders, so an owner asking
    where it points cannot recurse back into the folder it is claiming.
    """
    if tid in _CENTRE_CACHE:
        return _CENTRE_CACHE[tid]
    d = STASH / t.usb_folder
    out = None
    if d.is_dir():
        read = read_pointings(sorted(d.glob("*.fit*")))
        if read:
            groups = FI.cluster_pointings(
                [(ra, dec, 1) for _, ra, dec, _, _ in read],
                link_deg=SAME_FIELD_DEG)
            t_ra, t_dec = _hms_to_hours(t.ra), _dms_to_deg(t.dec)
            best, bd = None, None
            for g in groups:
                cra, cdec = FI.centre_of(g)
                sep = FI.sep_deg(t_ra, t_dec, cra, cdec)
                if bd is None or sep < bd:
                    best, bd = (cra, cdec), sep
            out = best
    _CENTRE_CACHE[tid] = out
    return out


def _owner_of(folder: str, targets) -> "tuple[str, object] | None":
    """The target that has claimed `folder` through also_folders, if any.

    A folder can be claimed by only one target — two owners would make
    "who gets these subs" order-dependent, which is the kind of silent
    reshuffle this module exists to prevent.
    """
    found = None
    for otid, ot in targets.items():
        if folder in tuple(getattr(ot, "also_folders", ()) or ()):
            if found is not None:
                raise SystemExit(
                    f"{folder!r} is claimed by both {found[0]} and {otid}; "
                    f"a stash folder may have only one owner")
            found = (otid, ot)
    return found


def plan(tid: str, t) -> dict:
    """Which stash subs belong to this target, and what is already staged."""
    import pipelines as _P
    src = STASH / t.usb_folder
    dst = SIRIL / tid / "subs"
    info = {"tid": tid, "folder": t.usb_folder, "src": src, "dst": dst,
            "chosen": [], "other_groups": [], "staged_now": 0, "error": None,
            "extra": [], "yielded": 0}
    if not src.is_dir():
        info["error"] = "no such folder in the stash"
        return info
    info["staged_now"] = len(list(dst.glob("*.fit*"))) if dst.is_dir() else 0

    subs = sorted(src.glob("*.fit*"))
    # Folders holding more of this same field, named on the Target.
    for extra in tuple(getattr(t, "also_folders", ()) or ()):
        d = STASH / extra
        if d.is_dir():
            found = sorted(d.glob("*.fit*"))
            subs += found
            info["extra"].append((extra, len(found)))
        else:
            info["extra"].append((extra, 0))
    read = read_pointings(subs)
    if not read:
        info["error"] = "no readable pointings"
        return info

    # Group by where the mount was pointed, then keep the group nearest this
    # target's own declared position.
    pts = [(ra, dec, 1) for _, ra, dec, _, _ in read]
    groups = FI.cluster_pointings(pts, link_deg=SAME_FIELD_DEG)
    t_ra, t_dec = _hms_to_hours(t.ra), _dms_to_deg(t.dec)
    best, best_d = None, None
    centres = []
    for g in groups:
        cra, cdec = FI.centre_of(g)
        d = FI.sep_deg(t_ra, t_dec, cra, cdec)
        centres.append((d, cra, cdec, len(g)))
        if best_d is None or d < best_d:
            best, best_d = (cra, cdec), d
    info["centres"] = sorted(centres)
    info["sep_deg"] = round(best_d, 3) if best_d is not None else None

    # If ANOTHER target owns this folder, it takes the subs on its field
    # first and this target keeps only what is left. Without this the same
    # frames stack into two photographs of one field, and neither is deep.
    owner = _owner_of(t.usb_folder, _P.TARGETS)
    o_ra = o_dec = None
    if owner and owner[0] != tid:
        # Claim against where the owner ACTUALLY points, not its catalogue
        # position. ngc6605 is named for a cluster 0.8 deg off its own frame
        # centre, so its declared position sits 0.937 deg from these subs —
        # inside a 1.0 deg test by 0.06 deg, which is no margin at all. Its
        # real field centre is 0.13 deg away.
        oc = _own_field_centre(owner[0], owner[1])
        if oc:
            o_ra, o_dec = oc
            info["owned_by"] = owner[0]

    # A target may measure its field from its PINNED FRAME instead
    # (Target.field_radius_deg). A mosaic folder's pointings sit ~0.45 deg
    # apart and chain into one group, so the group centre is the middle of
    # the whole mosaic and "1 deg from it" takes tiles that only cover a
    # corner of the frame being stacked. The pinned frame is the frame; the
    # subs near ITS pointing are the ones that cover it.
    radius = float(getattr(t, "field_radius_deg", 0) or 0)
    if radius > 0:
        pin = _pinned_name(tid)
        hit = next(((ra, dec) for f, ra, dec, _n, _e in read
                     if pin and f.name == pin), None)
        if hit is None:
            info["error"] = (f"field_radius_deg is set but the pinned frame "
                             f"{pin!r} is not among the {len(read)} readable "
                             f"subs — it needs a NAMED pin present in the stash")
            return info
        best = hit
        info["field_from"] = pin
    else:
        radius = SAME_FIELD_DEG

    for f, ra, dec, night, exp in read:
        if o_ra is not None and FI.sep_deg(ra, dec, o_ra, o_dec) <= SAME_FIELD_DEG:
            info["yielded"] += 1
            continue
        if FI.sep_deg(ra, dec, best[0], best[1]) <= radius:
            info["chosen"].append((f, night, exp))
        else:
            info["other_groups"].append((f, night, exp))

    # COVERAGE, for a target that measures its field from its pin. Distance
    # passed 53 NGC 6604 subs that each covered only 81-85% of the frame, and
    # the render showed every one's edge. tools/footprint.py predicts each
    # sub's frame from its header (rotation from the parallactic angle, fitted
    # to 0.5 deg on 56 plate solves) and keeps those covering min_coverage.
    min_cov = float(getattr(t, "min_coverage", 0) or 0)
    if float(getattr(t, "field_radius_deg", 0) or 0) > 0 and min_cov > 0 \
            and info["chosen"]:
        from astropy.io import fits
        from footprint import coverage, header_frame
        pin_path = next((f for f, *_ in read if f.name == info.get("field_from")),
                        None)
        ref = header_frame(fits.getheader(str(pin_path))) if pin_path else None
        if ref is None:
            info["error"] = ("min_coverage is set but the pinned frame's header "
                             "cannot place it (needs RA, DEC, SITELAT, SITELONG, "
                             "DATE-OBS)")
            return info
        keep, dropped = [], []
        for f, night, exp in info["chosen"]:
            try:
                fr = header_frame(fits.getheader(str(f)))
            except Exception:
                fr = None
            ok = fr is not None and coverage(fr, ref) >= min_cov
            (keep if ok else dropped).append((f, night, exp))
        info["chosen"] = keep
        info["other_groups"] += dropped
        info["coverage_dropped"] = len(dropped)
    return info


def _pinned_name(tid: str) -> str | None:
    """The sub filename reference_frame.txt pins, or None for an index/none."""
    p = SIRIL / tid / "reference_frame.txt"
    try:
        raw = p.read_text(encoding="utf-8").split("#")[0].strip()
    except OSError:
        return None
    return raw if raw and not raw.isdigit() else None


def pinned_ref(tid: str) -> int | None:
    p = SIRIL / tid / "reference_frame.txt"
    if not p.exists():
        return None
    try:
        return int(p.read_text(encoding="utf-8").split()[0])
    except Exception:
        return None


def _sorted_subs(dst: Path) -> list[Path]:
    return sorted(dst.glob("*.fit*"))


def stage(tid: str, t, dry_run: bool = False) -> dict:
    info = plan(tid, t)
    if info["error"]:
        return info
    dst = info["dst"]

    # What the pinned reference currently points at, by NAME.
    ref = pinned_ref(tid)
    before = _sorted_subs(dst)
    ref_name = (before[ref - 1].name
                if ref and 1 <= ref <= len(before) else None)

    copied = skipped = 0
    if not dry_run:
        dst.mkdir(parents=True, exist_ok=True)
    # A frame the cloud gate moved to subs/discard/ is not missing, it
    # is HELD, and the gate owns it: its --restore puts back whatever a later
    # test lets through. Re-copying it every night only recreated a duplicate
    # the gate then moved out again ("moved 19 frames" every night since
    # 2026-09-16), and on 2026-09-18 the duplicate broke a Condition run.
    import detect_cloud_frames as _C               # held subs live in disposal/
    held_names = {p.name for p in _C.held_dir(dst).glob("*.fit")}
    # The gate's own verdict names the frames it rejected, so a purged
    # disposal/ (2026-11-14, to reclaim disk) does not put them back on the
    # table: without this every rejected frame was re-copied and re-judged.
    verdict = dst.parent / "output" / f"{t.id}_cloud.json"
    try:
        held_names |= set(json.loads(verdict.read_text(encoding="utf-8")).get("rejected") or [])
    except (OSError, ValueError, AttributeError):
        pass
    # Subs with a satellite or plane trail are discarded here (owner 2026-12-01: "it should have been
    # discarded at the sub organization step"); their verdict file keeps them out on later nights.
    trails_f = dst.parent / "output" / f"{t.id}_trails.json"
    try:
        trail_rec = json.loads(trails_f.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        trail_rec = {"rejected": {}}
    held_names |= set(trail_rec.get("rejected") or {})
    new_names = set()
    for f, _night, _exp in info["chosen"]:
        target = dst / f.name
        if f.name in held_names:
            skipped += 1
            continue
        if target.exists() and target.stat().st_size == f.stat().st_size:
            skipped += 1
            continue
        copied += 1
        new_names.add(f.name)
        if not dry_run:
            # A staged sub is a byte copy of its archive frame and nothing
            # writes into it, so on the same volume it is a HARD LINK: the
            # 168 GB of staged copies measured on 2026-11-14 were all
            # duplicates. A link across volumes is impossible, so copy then.
            try:
                os.link(f, target)
            except OSError:
                shutil.copy2(f, target)
    info["copied"], info["skipped"] = copied, skipped

    # The trail check (tools/satellite_trails.py): every sub of a thin target, else the new ones. A
    # trailed sub is removed from the STAGED set only (a hard link; the archive keeps the original), never
    # the pinned reference, and named in output/<id>_trails.json so it is not staged again.
    if not dry_run:
        import satellite_trails as _S
        staged = sorted(dst.glob("*.fit"))
        look = staged if len(staged) <= _S.THIN_STACK else [q for q in staged if q.name in new_names]
        rej = _S.reject(look, keep=ref_name) if look else {}
        for name, tr in rej.items():
            (dst / name).unlink(missing_ok=True)
            trail_rec.setdefault("rejected", {})[name] = tr
        if rej:
            trails_f.parent.mkdir(parents=True, exist_ok=True)
            trails_f.write_text(json.dumps(trail_rec, indent=1), encoding="utf-8")
        info["trails_scanned"], info["trails_rejected"] = len(look), sorted(rej)

    # A target that measures its field from its pin (field_radius_deg) owns
    # EXACTLY its chosen set. Staging only ever added, so when the pin moved
    # the subs chosen for the OLD pin stayed staged and the next stack took
    # them anyway: the re-seeded NGC 6604 stacked 77 subs on 2026-09-11 where
    # its selection was 62. They are copies; the archive keeps the originals.
    if not dry_run and float(getattr(t, "field_radius_deg", 0) or 0) > 0:
        keep = {f.name for f, _n, _e in info["chosen"]}
        pruned = 0
        for q in dst.glob("*.fit*"):
            if q.name not in keep:
                q.unlink()
                pruned += 1
        info["pruned"] = pruned

    if not dry_run and ref_name:
        after = _sorted_subs(dst)
        now = (after[ref - 1].name if 1 <= ref <= len(after) else None)
        info["ref_index"] = ref
        info["ref_was"] = ref_name
        info["ref_now"] = now
        info["ref_moved"] = (now != ref_name)
        if info["ref_moved"]:
            try:
                new_idx = [p.name for p in after].index(ref_name) + 1
                info["ref_fix"] = new_idx
            except ValueError:
                info["ref_fix"] = None
    return info


def describe(info: dict) -> None:
    tid = info["tid"]
    if info["error"]:
        print(f"  {tid:12s} — {info['error']} ({info['folder']})")
        return
    nights = Counter(n for _, n, _ in info["chosen"])
    exps = Counter(round(e, 1) for _, _, e in info["chosen"])
    mins = sum(e for _, _, e in info["chosen"]) / 60
    print(f"  {tid:12s} {len(info['chosen']):4d} subs  {mins:6.1f} min  "
          f"{info['sep_deg']:.2f} deg from its declared position")
    print(f"  {'':12s} nights {dict(sorted(nights.items()))}  "
          f"exposures {dict(sorted(exps.items()))}")
    if info["other_groups"]:
        print(f"  {'':12s} ! {len(info['other_groups'])} sub(s) in this folder "
              f"point elsewhere and are NOT staged")
        for d, cra, cdec, n in info.get("centres", [])[1:4]:
            print(f"  {'':12s}   {n:4d} at {int(cra):02d}h{int((cra%1)*60):02d}m "
                  f"{cdec:+.1f}, {d:.2f} deg away")
    if len(exps) > 1:
        print(f"  {'':12s} ! mixed exposures — cumulative minutes are summed "
              f"per sub, not scaled from one")
    if "copied" in info:
        print(f"  {'':12s} staged {info['copied']} new, {info['skipped']} "
              f"already there (was {info['staged_now']})")
    if info.get("trails_rejected"):
        print(f"  {'':12s} trails: {len(info['trails_rejected'])} of {info['trails_scanned']} scanned subs "
              f"discarded ({', '.join(info['trails_rejected'][:3])}{' ...' if len(info['trails_rejected']) > 3 else ''})")
    if info.get("ref_moved"):
        print(f"  {'':12s} !! PINNED REFERENCE MOVED: index {info['ref_index']} "
              f"was {info['ref_was']}, now {info['ref_now']}")
        if info.get("ref_fix"):
            print(f"  {'':12s}    the same frame is now index "
                  f"{info['ref_fix']} — repin before stacking or the target "
                  f"reframes")
    elif info.get("ref_was"):
        print(f"  {'':12s} pinned reference still {info['ref_was']} "
              f"(index {info['ref_index']}) — framing preserved")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("targets", nargs="*", help="target ids; default none")
    ap.add_argument("--all", action="store_true", help="every known target")
    ap.add_argument("--list", action="store_true",
                    help="show what would be staged, write nothing")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only-new", action="store_true",
                    help="only targets whose stash holds more than is staged")
    a = ap.parse_args()

    T = _targets()
    # --only-new IS a scope: "every target the stash has outgrown". Requiring
    # --all beside it made `stage_subs.py --only-new` an argparse error, and
    # the Condition button ran exactly that — so nothing was ever staged, the
    # step was recorded as failed, and rebuild_all went on to restack from
    # the PREVIOUS night's staged subs. Green logs, old data.
    ids = a.targets or (list(T) if (a.all or a.list or a.only_new) else [])
    if not ids:
        ap.error("name a target, or pass --all / --list")
    unknown = [i for i in ids if i not in T]
    if unknown:
        ap.error(f"unknown target(s): {', '.join(unknown)}")

    dry = a.dry_run or a.list
    print(f"{'planning' if dry else 'staging'} {len(ids)} target(s) "
          f"from {STASH.name}/\n")
    total_new = 0
    staged_into: dict[str, int] = {}
    for tid in ids:
        info = plan(tid, T[tid]) if dry else stage(tid, T[tid])
        if a.only_new and not info["error"]:
            if len(info["chosen"]) <= info["staged_now"]:
                continue
        if dry and not info["error"]:
            info["copied"] = sum(
                1 for f, _, _ in info["chosen"]
                if not (info["dst"] / f.name).exists())
            info["skipped"] = len(info["chosen"]) - info["copied"]
        describe(info)
        total_new += info.get("copied", 0)
        if not dry and info.get("copied"):
            staged_into[tid] = info["copied"]
    print(f"\n{total_new} sub(s) {'would be ' if dry else ''}staged")

    # Record WHICH targets actually received frames, because the timestamp
    # test alone can be defeated.
    #
    # rebuild_all --restack-new asks whether the stash holds subs captured
    # after the master was built. Rebuild that master for any reason without
    # staging first — which is exactly what happened on 2026-09-09 when this
    # tool failed on an argparse error and the restack ran anyway — and the
    # master becomes NEWER than the subs it does not contain. The check then
    # reports the target as up to date forever, and the frames never land.
    #
    # This says plainly "these targets were given frames at this time", so a
    # master built before that time is out of date whatever its header says.
    if not dry:
        import datetime as _dt
        import json as _json
        p = ROOT / "data" / "staged_new.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        # UTC, because it is compared against a master's FITS `DATE` card and
        # Siril writes that in UTC. Local time here made a master built at
        # 02:25 local read as 06:25 against a staging stamp of 02:44, so
        # ngc6605 — 517 subs freshly staged — came back "already current".
        p.write_text(_json.dumps(
            {"generated": _dt.datetime.now(_dt.timezone.utc)
                             .replace(tzinfo=None).isoformat(timespec="seconds"),
             "generatedIsUTC": True,
             "targets": staged_into}, indent=1), encoding="utf-8")
        if staged_into:
            print(f"  recorded in {p.relative_to(ROOT)}: "
                  + ", ".join(f"{k} +{v}" for k, v in sorted(staged_into.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
