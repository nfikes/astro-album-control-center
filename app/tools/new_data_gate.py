#!/usr/bin/env python3
"""The Condition gate: which targets hold NEW data, proven by checksum, that covers their field.

    python tools/new_data_gate.py            # every target's verdict
    python tools/new_data_gate.py ngc6604    # just these

THE RULE (2026-09-11)
---------------------
Nothing is stacked or conditioned without valid evidence that its data
differs from what its render was built from, and that the difference
overlaps the target. Before this, Condition re-conditioned EVERY target on
every press and restacked any whose working folder had changed. On
2026-09-11 that spent 80 minutes re-rendering 43 targets nothing had been
added to, and restacked M10 from 90 July subs it already had, because its
working folder had been emptied to free disk and re-filled with the same
files. Folder times and sub counts are evidence about files. This is
evidence about what is in them.

A target PASSES when it has at least one sub that

  1. covers its field. It is among what stage_subs.plan() would stage:
     pointing within the target's field, or within field_radius_deg of its
     pinned frame. A new sub pointing somewhere else is not new data for
     this picture.
  2. differs from what the master was built from. By SHA-1 against the
     master's manifest (siril/<id>/output/<id>_master.subs.json, written by
     every stack from 2026-09-11 on). A master older than manifests falls
     back to "captured after the master was built" (header DATE-OBS against
     the master's DATE), and even then a sub byte-identical to one captured
     before the master does not count.

or its pinned reference frame changed since the master was built (the same
subs, framed differently), or it has no master yet. Every other target is
left alone.

Renders the gate lets through are recorded in data/gate_passed.json, and
pipeline/ship_rebuilt.py ships exactly those, so a render made without evidence
never reaches the album either.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
import os as _os_aw
import sys as _sys_aw
if _os_aw.path.join(str(ROOT), "tools") not in _sys_aw.path:
    _sys_aw.path.append(_os_aw.path.join(str(ROOT), "tools"))
from jsonfile import atomic_write_text  # noqa: E402 -- one crash-safe writer for data files (watertight 12-18)
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "pipeline"))
PASSED = ROOT / "data" / "gate_passed.json"
# The per-frame quality test a master was stacked with. Bump it when the TEST
# changes (a new rule, a moved threshold) and every master built with the old
# one re-stacks. The test's verdict on a given frame also drifts on its own,
# because its reference is relative (the tile's best frames): a new clear
# night or a pruned archive moves the bar, and frames near the threshold flip.
# That drift is not a stricter test, and on 2026-11-14 it queued 27 re-stacks
# of ~200 GB scratch and hours each for 5 to 37 marginal frames per master.
QUALITY_TEST = "snr+cloud-edge 2026-10-09"
EXP_RE = re.compile(r"_(\d+(?:\.\d+)?)s_")


def manifest_path(tid: str) -> Path:
    return ROOT / "siril" / tid / "output" / f"{tid}_master.subs.json"


def write_manifest(tid: str, subs_dir: Path) -> Path:
    """Record the checksum of every sub a fresh master was stacked from."""
    from sub_fingerprints import fingerprints
    import pipelines as P
    t = P.TARGETS.get(tid)
    p = manifest_path(tid)
    src = getattr(t, "master_from", "") if t else ""
    if src:
        # A master made from the telescope's own stacks records WHICH stacks,
        # by checksum; its subs are not what it was built from.
        sources, _paths, sha = _telescope_sources(t)
        atomic_write_text(p, json.dumps({
            "written": dt.datetime.now().isoformat(timespec="seconds"),
            "source": sources[0], "merged": sources[1:],
            "source_sha": sha,
        }, indent=1), encoding="utf-8")
        return p
    fp = fingerprints(sorted(Path(subs_dir).glob("*.fit")))
    subs = {Path(rel).name: sha for rel, sha in sorted(fp.items())}
    atomic_write_text(p, json.dumps({
        "written": dt.datetime.now().isoformat(timespec="seconds"),
        # as a NAME: a first stack's pin file still holds Siril's position
        "pin": _manifest_pin({"pin": _pin_name(tid), "subs": subs}),
        # WHAT IT WAS MADE WITH, so a recipe change is visible to the gate
        # the way a new sub or a moved pin already is.
        "recipe": P.stack_recipe(len(fp), classic=P.uses_classic(tid, len(fp)), sky=P.uses_frame_sky(tid)),
        "subsky": bool(getattr(P, "PER_FRAME_SUBSKY", False)),
        "quality_test": QUALITY_TEST,
        "subs": {Path(rel).name: sha for rel, sha in sorted(fp.items())},
    }, indent=1), encoding="utf-8")
    rq = requests()
    if rq.pop(tid, None) is not None:                    # the requested re-stack is done
        atomic_write_text(REQUESTS, json.dumps(rq, indent=1, sort_keys=True), encoding="utf-8")
    return p


def _telescope_sources(t) -> tuple[list[str], list[Path], str | None]:
    """The telescope stacks a master_from target is made of, and one checksum
    for the set: the file's own SHA-1 for a single stack (so a manifest from
    before merges still compares), a SHA-1 of the sorted SHA-1s for several."""
    import hashlib
    from sub_fingerprints import fingerprints
    sources = [t.master_from] + list(getattr(t, "master_merge", ()) or ())
    paths = [ROOT / "seestar_stash" / s for s in sources]
    # Clean subs merged onto the canvas are part of what the master is made
    # of, so they belong in its key. Without them a night that contributes
    # only subs — its own telescope stack being too clouded to merge — would
    # look like no new data at all and never be stacked.
    for spec in tuple(getattr(t, "master_merge_subs", ()) or ()):
        try:
            import pipelines as P
            sel, _note = P._clean_subs_for(spec)
        except Exception:                                    # noqa: BLE001
            return sources, paths, None
        sources.append(f"{spec}: {len(sel)} clean sub(s)")
        paths.extend(sel)
    present = [p for p in paths if p.exists()]
    if len(present) != len(paths):
        return sources, paths, None
    fps = fingerprints(present)
    shas = sorted(v for v in fps.values() if v)
    if len(shas) == 1:
        return sources, paths, shas[0]
    return sources, paths, hashlib.sha1("|".join(shas).encode()).hexdigest()


def _still_rejected(tid: str) -> set:
    """Frames held in subs/discard/ that the quality test STILL rejects.

    A held frame is accounted for only while the current test agrees it should
    be held. On 2026-09-18 the test was corrected (tiles now match on exposure)
    and 90 good 10 s frames of the Cygnus Loop became acceptable again; had the
    folder simply been trusted, the gate would have seen no new data and those
    frames would never have been stacked.

    Falls back to trusting the folder if the judgement cannot be made, which is
    the old, conservative behaviour.
    """
    import detect_cloud_frames as C
    import pipelines as _P
    if _P.USE_PLAN:                 # the plan discards nothing for cloud (cloud_weight_stack)
        return set()
    held = C.held_dir(ROOT / "siril" / tid / "subs")
    if not held.is_dir():
        return set()
    try:
        import pipelines as P
        t = P.TARGETS[tid]
        refs = [ROOT / "seestar_stash" / f
                for f in (t.usb_folder, *(getattr(t, "also_folders", ()) or ()))
                if (ROOT / "seestar_stash" / f).is_dir()]
        pin = _pin_name(tid)
        keep = (pin,) if pin and not pin.isdigit() else ()
        # The target's subs dir, not the held dir's parent: once the held
        # folder moved under disposal/, held.parent was disposal/ itself and
        # this looked for its discards in disposal/disposal/ and found none.
        return C.still_rejected(ROOT / "siril" / tid / "subs", refs, keep)
    except Exception as e:                                   # noqa: BLE001
        print(f"  ({tid}: could not re-judge held frames: {e}; trusting the folder)")
        return {p.name for p in held.glob("*.fit")}


def _test_rejects(tid: str, paths) -> set:
    """Names among `paths` the CURRENT quality test discards.

    Judged with the target's archive folders as the tile reference, as the
    stack's own gate does, so the verdict is the one the stack would reach.
    """
    import detect_cloud_frames as C
    import pipelines as P
    if P.USE_PLAN:                  # the plan discards nothing for cloud (cloud_weight_stack)
        return set()
    t = P.TARGETS[tid]
    refs = [ROOT / "seestar_stash" / f
            for f in (t.usb_folder, *(getattr(t, "also_folders", ()) or ()))
            if (ROOT / "seestar_stash" / f).is_dir()]
    pin = _pin_name(tid)
    keep = (pin,) if pin and not pin.isdigit() else ()
    return C.rejects(ROOT / "siril" / tid / "subs", refs, keep, paths=list(paths))


def _manifest_pin(man: dict) -> str | None:
    """The manifest's pin as a frame NAME.

    The first stack of a target records the pin as Siril's 1-based position
    in the converted sequence (_record_ref); the file is rewritten as a name
    later. Siril converts the subs in name order and the manifest lists the
    same subs, so the position resolves to the name without a re-stack. M 33
    and NGC 1365 read "moved" on 2026-11-15 for exactly this.
    """
    return _pin_as_name(man.get("pin"), sorted(man.get("subs") or {}))


def _pin_as_name(pin, names: list) -> str | None:
    """A pin given as a 1-based position, resolved against the name-sorted
    subs it indexes (Siril converts in name order); a name passes through."""
    if pin is not None and str(pin).isdigit():
        i = int(pin) - 1
        return names[i] if 0 <= i < len(names) else str(pin)
    return pin


def _current_rejects(tid: str) -> set:
    """Every staged or held frame the CURRENT quality test discards."""
    import pipelines as P
    import detect_cloud_frames as C
    if P.USE_PLAN:                  # the plan discards nothing for cloud (cloud_weight_stack)
        return set()
    t = P.TARGETS[tid]
    subs = ROOT / "siril" / tid / "subs"
    if not subs.is_dir():
        return set()
    refs = [ROOT / "seestar_stash" / f
            for f in (t.usb_folder, *(getattr(t, "also_folders", ()) or ()))
            if (ROOT / "seestar_stash" / f).is_dir()]
    pin = _pin_name(tid)
    keep = (pin,) if pin and not pin.isdigit() else ()
    return C.rejects(subs, refs, keep)


_STASH_NAMES: set | None = None


def _stash_names() -> set:
    """Every sub-frame name still in the archive, read once per process."""
    global _STASH_NAMES
    if _STASH_NAMES is None:
        _STASH_NAMES = {p.name for p in (ROOT / "seestar_stash").rglob("*.fit")}
    return _STASH_NAMES


def _pin_name(tid: str) -> str | None:
    """What reference_frame.txt pins (a sub name or an index), or None."""
    p = ROOT / "siril" / tid / "reference_frame.txt"
    try:
        raw = p.read_text(encoding="utf-8").split("#")[0].strip()
    except OSError:
        return None
    return raw or None


def _parse(s) -> dt.datetime | None:
    try:
        return dt.datetime.fromisoformat(str(s).replace("Z", ""))
    except Exception:
        return None


def _minutes(paths) -> float:
    s = 0.0
    for p in paths:
        m = EXP_RE.search(Path(p).name)
        s += float(m.group(1)) if m else 10.0
    return round(s / 60, 1)


HOLDS = ROOT / "data" / "gate_holds.json"


def holds() -> dict:
    """The owner's editorial holds: {tid: {"why", "since"}}. Empty when the file is absent."""
    try:
        return json.loads(HOLDS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


REQUESTS = ROOT / "data" / "restack_requests.json"


def requests() -> dict:
    """The owner's RE-STACK requests: {tid: {"why", "since"}} -- the mirror of a hold. A fix to the
    stack itself (no new subs) reaches a photo only through a re-stack, and the gate otherwise passes
    only new data, a moved pin or a changed recipe. Owner 2026-12-02: the alt-az border fix
    (sky_background.samples) for the photos with the white side streaks. write_manifest drops a
    target's request once its fresh master exists. Empty when the file is absent."""
    try:
        return json.loads(REQUESTS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def verdict(tid: str, t) -> dict:
    """The gate's verdict, with the owner's holds applied.

    A HOLD is the owner's call that a target's new data is not worth its re-stack
    yet. 2026-11-25: NGC 7293 had +10 subs (+3.3 min on ~7.9 h, +0.7%) from a hazy
    night, against ~204 GB of scratch and hours. The data is still counted and
    reported, so the hold stays visible every night (stale check: "Held"); only
    the re-stack waits. Release a hold by deleting its entry from
    data/gate_holds.json.
    """
    v = _verdict(tid, t)
    rq = requests().get(tid)
    if rq and not v.get("pass") and not getattr(t, "master_from", ""):
        staged = [p for p in (ROOT / "siril" / tid / "subs").glob("*.fit") if p.is_file()]
        if staged:                                       # the newer owner call: it wins over a hold
            return {"pass": True, "new": len(staged), "new_min": _minutes(staged), "examples": [],
                    "basis": f"re-stack requested by the owner {rq.get('since', '?')}: {rq.get('why', '')}"}
    h = holds().get(tid)
    if h and v.get("pass"):
        v = dict(v, **{"pass": False, "held": True,
                       "why": f"held by the owner since {h.get('since', '?')}: "
                              f"{h.get('why', '')} ({v['new']} new sub(s), "
                              f"+{v['new_min']} min waiting)"})
    return v


def _verdict(tid: str, t) -> dict:
    """{'pass', 'new', 'new_min', 'basis', 'why', 'examples'} for one target."""
    from astropy.io import fits
    from stage_subs import plan
    from sub_fingerprints import fingerprints

    # A target conditioned from the telescope's OWN stack (Target.master_from)
    # has one input, that stack. Its evidence is that the master has not yet
    # been made from that exact file, by checksum.
    src = getattr(t, "master_from", "") or ""
    if src:
        sources, paths, sha = _telescope_sources(t)
        missing = [s for s, p in zip(sources, paths) if not p.exists()]
        if missing:
            return {"pass": False, "new": 0,
                    "why": f"telescope stack not in the stash: {missing[0]}"}
        mf = manifest_path(tid)
        man = json.loads(mf.read_text(encoding="utf-8")) if mf.exists() else {}
        if sha and man.get("source_sha") == sha:
            return {"pass": False, "new": 0, "basis": "telescope stack",
                    "why": "master already made from these telescope stacks"}
        heads = [fits.getheader(str(p)) for p in paths]
        return {"pass": True,
                "new": sum(int(h.get("STACKCNT") or 0) for h in heads),
                "new_min": round(sum(float(h.get("TOTALEXP") or 0) for h in heads) / 60, 1),
                "basis": "master comes from the telescope's own stack"
                         + ("s " if len(paths) > 1 else " ")
                         + " + ".join(Path(s).name for s in sources),
                "examples": []}

    info = plan(tid, t)
    if info.get("error"):
        return {"pass": False, "new": 0, "why": f"cannot plan: {info['error']}"}
    chosen = [f for f, _n, _e in info["chosen"]]
    if not chosen:
        return {"pass": False, "new": 0, "why": "no subs cover its field"}
    # repo_rel, not resolve().relative_to(ROOT): the archive is a link
    # now, and resolving it walks out of the repo (see repo_rel).
    from sub_fingerprints import repo_rel as rel

    master = ROOT / "siril" / tid / "output" / f"{tid}_master.fits"
    if not master.exists():
        return {"pass": True, "new": len(chosen), "new_min": _minutes(chosen),
                "basis": "no master yet", "examples": [p.name for p in chosen[:3]]}

    # A MASTER WITH NO RENDER: the stack finished and conditioning failed
    # after it, before the manifest was written. With no manifest the check
    # below falls to "captured after the master", finds nothing, and every
    # later press read "no data its master lacks" — so the failure was never
    # retried. NGC 7293's 7.4 hours on 2026-10-07, after StarNet's path was
    # blanked. Times are no use here: later steps rewrite the master's header
    # without restacking, so a current render can be older than its master.
    if not any((ROOT / "siril" / tid / "output").glob(f"{tid}full_*.jpg")):
        return {"pass": True, "new": 0, "new_min": 0.0,
                "basis": "master has no render: the last conditioning "
                         "did not finish", "examples": []}

    mf = manifest_path(tid)
    if mf.exists():
        man = json.loads(mf.read_text(encoding="utf-8"))
        # A NEW REFERENCE FRAME is a difference too: the same subs, framed
        # differently. On 2026-09-11 NGC 6604 was re-seeded on the frame of
        # the telescope's 45-minute stack to leave M 16 out of the picture,
        # and a gate that counted only subs would have held it. A manifest
        # written before the "pin" field existed is compared by time: the
        # pin file edited after the manifest was written means it moved.
        ref_file = ROOT / "siril" / tid / "reference_frame.txt"
        if "pin" in man:
            # both sides as NAMES: a pin file still holding Siril's position
            # indexes the subs the next stack converts, in name order
            moved = (_pin_as_name(_pin_name(tid), sorted(p.name for p in chosen))
                     != _manifest_pin(man))
        else:
            moved = (ref_file.exists()
                     and ref_file.stat().st_mtime > mf.stat().st_mtime)
        if moved:
            return {"pass": True, "new": len(chosen),
                    "new_min": _minutes(chosen),
                    "basis": f"reference frame changed to {_pin_name(tid)}",
                    "examples": []}

        # A CHANGED RECIPE is the third way a master stops being what the
        # target should be, after new subs and a moved pin. It is the one
        # that was invisible: on 2026-09-21 the drizzle footprint was
        # changed because a fixed pixfrac of 0.7 put a visible dark band
        # across every stack thin enough for its output grid to come up
        # short, and without this the fix would have sat in the code while
        # every existing master went on carrying the band.
        #
        # A manifest with no "recipe" was written by the code that had one
        # fixed recipe, so LEGACY_RECIPE is a fact about those files, not a
        # default. Comparing against it re-stacks exactly the masters the
        # change affects and leaves the rest alone.
        #
        # Counted from the MANIFEST's own subs, not from `chosen`. The two
        # differ whenever the cloud pass moved a frame out of subs/ — the
        # manifest records what the drizzle actually saw, `chosen` is what
        # covers the field before that. Comparing them would mismatch on
        # every cloudy target and re-stack it on every press, forever.
        # Reaching this line already means the subs are unchanged, so the
        # manifest's count is also the count a fresh stack would use.
        import pipelines as P
        # A master stacked through the per-frame background fit, which ate
        # extended subjects (M 31). The manifest says so from 2026-10-09 on;
        # before that, the cloud verdict's rescued list is the record.
        if "subsky" not in man and not getattr(P, "PER_FRAME_SUBSKY", False):
            try:
                cv = json.loads((ROOT / "siril" / tid / "output" / f"{tid}_cloud.json")
                                .read_text(encoding="utf-8"))
                had = cv.get("rescued")
                had = len(had) if isinstance(had, list) else 0
            except (OSError, ValueError):
                had = 0
            if had:
                return {"pass": True, "new": len(chosen),
                        "new_min": _minutes(chosen),
                        "basis": f"stacked with per-frame background fits "
                                 f"({had} frame(s)); that step is off now",
                        "examples": []}
        was = man.get("recipe") or P.LEGACY_RECIPE
        now = P.stack_recipe(len(man["subs"]), classic=P.uses_classic(tid, len(man["subs"])), sky=P.uses_frame_sky(tid))
        if was != now:
            return {"pass": True, "new": len(chosen),
                    "new_min": _minutes(chosen),
                    "basis": f"stacking recipe changed: {was} -> {now}",
                    "examples": []}
        # A master built from subs the selection NO LONGER takes differs from
        # what the target should be: a tightened rule (min_coverage) drops
        # subs without adding any, and a gate counting only additions would
        # keep the old, uneven stack forever.
        chosen_names = {p.name for p in chosen}
        stale = [n for n in man["subs"] if n not in chosen_names]
        # ...but a sub that no longer EXISTS anywhere in the archive was pruned
        # as a frame that adds nothing (tools/prune_clouded_archive.py: 80%
        # cloud cover and up, the owner's rule). Taking it out cannot change a
        # picture the owner accepted, and the 2026-11-14 prune made this rule
        # queue 27 re-stacks of ~200 GB scratch and hours each, which filled
        # the disk twice. Only a frame that is still there and no longer
        # selected means the selection rule changed.
        gone = [n for n in stale if n not in _stash_names()]
        if gone:
            stale = [n for n in stale if n in _stash_names()]
            print(f"  ({tid}: master holds {len(gone)} frame(s) since pruned from "
                  f"the archive; not a reason to re-stack)")
        if stale:
            return {"pass": True, "new": len(chosen),
                    "new_min": _minutes(chosen),
                    "basis": f"master holds {len(stale)} sub(s) the selection "
                             f"no longer takes",
                    "examples": stale[:3]}
        # A master built from frames the quality test now DISCARDS: a stricter
        # test takes data out without adding any, and the checks above only
        # ever see additions. 2026-10-09: the SNR rule replaced the star-pixel
        # count, which kept frames that made the picture worse.
        # Only when the test itself changed (QUALITY_TEST). A manifest without
        # the field was written before it existed, by a master that every
        # press since 2026-10-09 has let through: it was built with this test.
        out = []
        if man.get("quality_test", QUALITY_TEST) != QUALITY_TEST:
            try:
                cur = _current_rejects(tid)
                out = [n for n in man["subs"] if n in cur]
            except Exception as e:                           # noqa: BLE001
                print(f"  ({tid}: could not run the quality test: {e})")
        if out:
            return {"pass": True, "new": len(chosen),
                    "new_min": _minutes(chosen),
                    "basis": f"master holds {len(out)} sub(s) the quality "
                             f"test now discards",
                    "examples": out[:3]}
        known = set(man["subs"].values())
        fp = fingerprints(chosen)
        # A sub the quality test moved to subs/discard/ is ACCOUNTED FOR,
        # not missing: the master excluded it on purpose. It is in the stash
        # and not in the manifest, so counting it as new data would re-stack
        # the target on every night that followed, for frames already judged.
        # Judged on the candidates themselves, with the archive folders as
        # the reference, exactly as the stack's own gate judges them; so it
        # holds whether the discarded copy still sits in disposal/ or was
        # purged (owner's rule, 2026-11-14). The folder-based check it
        # replaces had looked in the wrong place since the discards moved
        # to disposal/ on 2026-10-09, and every discarded frame counted as
        # new data on every press: 12 re-stacks for 6 targets of new data on
        # 2026-11-02, then 27 on 2026-11-14, 14 of them re-done the next
        # morning and queued AGAIN the same afternoon.
        try:
            skip = _test_rejects(tid, chosen)
        except Exception as e:                               # noqa: BLE001
            print(f"  ({tid}: could not judge the candidates: {e}; "
                  f"trusting the held folder)")
            skip = _still_rejected(tid)
        # A SATELLITE-TRAILED sub is accounted for too: stage_subs unlinks it from subs/ and names it in
        # output/<id>_trails.json, so it never reaches the manifest. 2026-12-02: one trailed sub each made
        # NGC 6871 (1060 subs) and NGC 7000 re-stack on every Condition press, and the second press
        # ran out of memory on NGC 6871.
        try:
            tr = json.loads((ROOT / "siril" / tid / "output" / f"{tid}_trails.json").read_text(encoding="utf-8"))
            skip = set(skip) | set(tr.get("rejected", {}))
        except (OSError, ValueError):
            pass
        new = [p for p in chosen
               if fp.get(rel(p)) not in known and p.name not in skip]
        basis = "checksums not in the master's manifest"
    else:
        # A MASTER OLDER THAN MANIFESTS was made with the legacy recipe too,
        # and the recipe check above never reached it: it lived inside the
        # manifest branch. Eleven such masters were stacked thin at pixfrac
        # 0.7 — NGC 6742 from six frames, NGC 6712 from nine — and would
        # have carried that forever. The frame count a restack would use is
        # what is staged now; if that still wants 0.70, nothing changes.
        import pipelines as P
        staged = [p for p in (ROOT / "siril" / tid / "subs").glob("*.fit")
                  if p.is_file()]
        # No manifest says which subs this master holds, but it was stacked
        # from what sits in subs/, and a frame the quality test discards is
        # moved OUT of subs/ when it acts. So a discard still in subs/ is one
        # this master was built with. 18 of 2026-10-09's 49 targets were
        # missed by the manifest check above for exactly this reason.
        try:
            live = {p.name for p in staged}
            out = sorted(n for n in _current_rejects(tid) if n in live)
        except Exception as e:                               # noqa: BLE001
            print(f"  ({tid}: could not run the quality test: {e})")
            out = []
        if out:
            return {"pass": True, "new": len(chosen),
                    "new_min": _minutes(chosen),
                    "basis": f"master predates manifests and holds {len(out)} "
                             f"sub(s) the quality test now discards",
                    "examples": out[:3]}
        now = P.stack_recipe(len(staged), classic=P.uses_classic(tid, len(staged)), sky=P.uses_frame_sky(tid))
        # Not for a mosaic: stack() refuses one (it would crop the picture
        # to a single tile), so passing it here only fails the Condition
        # press. Sadr and M 24 are mosaics and ship the telescope's own.
        mosaic = ("mosaic" in (getattr(t, "usb_folder", "") or "").lower()
                  and not getattr(P, "_MOSAIC_OK", False))
        if staged and not mosaic and now != P.LEGACY_RECIPE:
            return {"pass": True, "new": len(chosen),
                    "new_min": _minutes(chosen),
                    "basis": f"stacking recipe changed: {P.LEGACY_RECIPE} "
                             f"-> {now} (master predates manifests)",
                    "examples": []}
        built = _parse(fits.getheader(str(master)).get("DATE"))
        if built is None:
            return {"pass": False, "new": 0, "why": "master has no DATE"}
        # mtime is only a prefilter (the copy keeps capture time), and a day
        # of slack covers DATE being UTC while file times are local.
        cut = built.timestamp() - 86400
        cand = []
        for p in chosen:
            if p.stat().st_mtime <= cut:
                continue
            try:
                obs = _parse(fits.getheader(str(p)).get("DATE-OBS"))
            except Exception:
                continue
            if obs and obs > built:
                cand.append(p)
        new = []
        if cand:
            fp = fingerprints(chosen)
            before = {fp.get(rel(p)) for p in chosen if p not in cand}
            new = [p for p in cand if fp.get(rel(p)) not in before]
        basis = ("captured after the master (it predates manifests), "
                 "checksum-deduplicated")
    if not new:
        return {"pass": False, "new": 0, "basis": basis,
                "why": "no data its master lacks"}
    return {"pass": True, "new": len(new), "new_min": _minutes(new),
            "basis": basis, "examples": [p.name for p in new[:3]]}


def gate(ids=None) -> dict[str, dict]:
    import pipelines as P
    out = {}
    for tid in (ids or list(P.TARGETS)):
        t = P.TARGETS.get(tid)
        if t is None:
            continue
        try:
            out[tid] = verdict(tid, t)
        except Exception as e:                               # noqa: BLE001
            out[tid] = {"pass": False, "new": 0,
                        "why": f"gate error: {type(e).__name__}: {e}"}
    return out


def _passed() -> dict:
    try:
        return json.loads(PASSED.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def mark_shippable(tid: str, why: str) -> None:
    d = _passed()
    d[tid] = {"when": dt.datetime.now().isoformat(timespec="seconds"),
              "why": why}
    atomic_write_text(PASSED, json.dumps(d, indent=1, sort_keys=True), encoding="utf-8")


def shippable() -> set[str]:
    return set(_passed())


def clear_shippable(tid: str) -> None:
    d = _passed()
    if d.pop(tid, None) is not None:
        atomic_write_text(PASSED, json.dumps(d, indent=1, sort_keys=True),
                          encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("targets", nargs="*")
    a = ap.parse_args()
    res = gate(a.targets or None)
    passed = {k: v for k, v in res.items() if v.get("pass")}
    print(f"{len(res)} target(s) checked, {len(passed)} pass the gate\n")
    for tid, v in sorted(res.items(), key=lambda kv: not kv[1].get("pass")):
        if v.get("pass"):
            print(f"  PASS {tid:12s} {v['new']:4d} new sub(s), "
                  f"+{v['new_min']} min — {v['basis']}")
        elif a.targets:
            print(f"  hold {tid:12s} {v.get('why')}")
    # A GATE ERROR IS NOT "NO NEW DATA". Both hold the target, and that is
    # the safe direction, but this line used to count them together — so
    # on 2026-09-21, 49 of 91 targets that could not be judged at all were
    # reported as "no evidence of new data", and a deposit with real new
    # frames for any of them would have conditioned nothing and said so
    # calmly. Named separately, with the first error, and a non-zero exit.
    errors = {k: v for k, v in res.items()
              if not v.get("pass") and str(v.get("why", "")).startswith("gate error")}
    if not a.targets:
        quiet = len(res) - len(passed) - len(errors)
        print(f"\n  {quiet} held: no evidence of new data")
    if errors:
        first = next(iter(errors.items()))
        print(f"\n  {len(errors)} held because the gate could not judge them — "
              f"this is a fault, not a verdict. First: {first[0]}: "
              f"{first[1]['why']}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
