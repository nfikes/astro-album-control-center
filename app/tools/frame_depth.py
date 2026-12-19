#!/usr/bin/env python3
"""How much integration time is behind each photo — the dome's tie-breaker.

The sky dome composites overlapping footprints as a coverage-weighted
average (`a.rgb / a.a` in sky_dome.js). That is right for two frames of
comparable quality — it hides the seam and averages down the noise — and
wrong when one frame is far deeper than the other, because the deep one
gets diluted by the shallow one at 50/50.

It shows up as frames "folding into one another". The clearest case:
the Lagoon/Trifid field carries a 238x10s stack (39.7 min) and a 75x10s
one (12.5 min) at almost the same centre, and the dome drew them half
each, so the deep stack was nowhere visibly "there".

So every frame gets an integration time, and the dome weights the average
by it. Four sources, in order — each is exact where it applies:

  1. The Seestar writes the sub count and the exposure into its own
     filename: `Stacked_238_M 8_10.0s_LP_...jpg` -> 2380 s.
  2. A frame shipped under an album name is a COPY of one of those, so it
     is matched back by content fingerprint (size + first 256 KB).
  3. A planetary still is lucky-stacked from a VIDEO, so its integration is
     that recording's length — read out of the MP4's own mvhd box. Its EXIF
     exposure is one FRAME (Venus 2026-08-28 says 0.006 s) and describes
     nothing a viewer cares about. Checked before source 4, because that one
     is blind to dates: it credited `Saturn_2026-07-31.jpg`, a video stack,
     with the 6 x 10 s subs shot on 07-30.
  4. Our own products — conditioned renders and `_raw` stack previews —
     have no such ancestor: they are built from `seestar_stash/<Obj>_sub/`,
     so the subs are counted there and the exposure SUMMED per sub. This is
     cumulative across nights, which is the honest number: that is what went
     into the stack. Summed rather than one-sub-times-count because a
     re-shoot routinely mixes exposure lengths — M 8 is 238 x 10 s plus
     449 x 20 s, and multiplying got it 33% wrong.
  5. ...except where that target's master exists: a conditioned render or a
     `_raw` preview is then credited what the master HOLDS (its STACKCNT and
     LIVETIME), because registration and the quality filter drop subs and
     the staged set is only what went in. See from_master.

Anything still unknown gets no weight and the dome falls back to treating
it as average — never zero, or the frame would vanish.

Usage:
  python tools/frame_depth.py                 # write data/frame_depth.json
  python tools/frame_depth.py --show M8       # explain one object
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
import os as _os_aw
import sys as _sys_aw
if _os_aw.path.join(str(ROOT), "tools") not in _sys_aw.path:
    _sys_aw.path.append(_os_aw.path.join(str(ROOT), "tools"))
from jsonfile import atomic_write_text  # noqa: E402 -- one crash-safe writer for data files (watertight 12-18)
STASH = ROOT / "seestar_stash"
OUT = ROOT / "data" / "frame_depth.json"

# `Stacked_238_M 8_10.0s_LP_20260820-233834.jpg`, and the Enhanced_ variant.
STACKED = re.compile(r"^(?:Enhanced_)?Stacked_(\d+)_.*?_([\d.]+)s_", re.I)
# `Light_M 8_10.0s_LP_20260820-233834.fit`
SUB_EXP = re.compile(r"_([\d.]+)s_", re.I)


def fingerprint(p: Path) -> str:
    """Size plus the first 256 KB — enough to identify a copied JPEG."""
    h = hashlib.sha1()
    h.update(str(p.stat().st_size).encode())
    with open(p, "rb") as f:
        h.update(f.read(262144))
    return h.hexdigest()


def stash_index() -> dict[str, tuple[int, float]]:
    idx: dict[str, tuple[int, float]] = {}
    if not STASH.exists():
        return idx
    for p in STASH.rglob("*.jpg"):
        m = STACKED.match(p.name)
        if not m:
            continue
        try:
            idx[fingerprint(p)] = (int(m.group(1)), float(m.group(2)))
        except (OSError, ValueError):
            continue
    return idx


# `2026-08-28-205100-Venus.jpg`, `2026-08-28-204527-Venus.mp4`
MEDIA_STAMP = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})-(\d{6})-(.+?)(?:-RAW|-timelapse)?\.(?:jpg|mp4)$",
    re.I)
VIDEO_DIRS = ("Planetary_video", "Lunar_video")
STILL_DIRS = ("Planetary_photo", "Lunar_photo")


def mp4_duration(path: Path) -> float | None:
    """Seconds, walked out of the MP4 moov/mvhd box.

    Parsed here rather than shelled out to ffprobe, which is not on PATH on
    this machine. A naive search for the b'mvhd' bytes finds nothing on these
    files — the box has to be reached by walking the top-level atoms.
    """
    import struct

    def boxes(f, end):
        while f.tell() < end:
            st = f.tell()
            hdr = f.read(8)
            if len(hdr) < 8:
                return
            size, typ = struct.unpack(">I4s", hdr)
            if size == 1:
                size = struct.unpack(">Q", f.read(8))[0]
            elif size == 0:
                size = end - st
            if size < 8:
                return
            yield st, size, typ
            f.seek(st + size)

    try:
        total = path.stat().st_size
        with open(path, "rb") as f:
            for st, size, typ in boxes(f, total):
                if typ != b"moov":
                    continue
                f.seek(st + 8)
                for st2, _s2, typ2 in boxes(f, st + size):
                    if typ2 != b"mvhd":
                        continue
                    f.seek(st2 + 8)
                    ver = f.read(1)[0]
                    f.read(3)
                    if ver == 1:
                        f.read(16)
                        ts = struct.unpack(">I", f.read(4))[0]
                        du = struct.unpack(">Q", f.read(8))[0]
                    else:
                        f.read(8)
                        ts = struct.unpack(">I", f.read(4))[0]
                        du = struct.unpack(">I", f.read(4))[0]
                    return du / ts if ts else None
    except (OSError, ValueError, IndexError, struct.error):
        return None
    return None


def _stamp(name: str):
    m = MEDIA_STAMP.match(name)
    if not m:
        return None
    y, mo, d, hms, obj = m.groups()
    return f"{y}-{mo}-{d}", int(hms), obj.strip()


def video_index() -> list[tuple[str, int, str, float]]:
    """[(date, hhmmss, object, seconds)] for every planetary/lunar video."""
    out = []
    for sub in VIDEO_DIRS:
        d = STASH / sub
        if not d.is_dir():
            continue
        for p in d.glob("*.mp4"):
            st = _stamp(p.name)
            if not st:
                continue
            dur = mp4_duration(p)
            if dur:
                out.append((st[0], st[1], st[2].lower(), dur))
    return out


def still_index() -> dict[str, tuple[str, int, str]]:
    """fingerprint -> (date, hhmmss, object) for planetary/lunar STILLS."""
    idx = {}
    for sub in STILL_DIRS:
        d = STASH / sub
        if not d.is_dir():
            continue
        for p in d.glob("*.jpg"):
            if "_thn" in p.name:
                continue
            st = _stamp(p.name)
            if not st:
                continue
            try:
                idx[fingerprint(p)] = st
            except OSError:
                continue
    return idx


def from_video(still: tuple[str, int, str],
               vids: list[tuple[str, int, str, float]]) -> float | None:
    """Integration for a planetary still = the length of the video it stacked.

    The Seestar records a video, lucky-stacks it, and writes the result out a
    couple of minutes later, so the still's own EXIF exposure is one FRAME
    (Venus 2026-08-28 reads 0.006 s) and is not what the picture represents.
    The integration is the video's duration — 180.4 s for that night.

    Matched on the same object and date, taking the latest video that STARTED
    at or before the still was written. Falls back to the nearest same-day
    video of that object, since a still is occasionally stamped a second
    ahead of the recording it came from.
    """
    date, hms, obj = still
    same = [v for v in vids if v[0] == date and v[2] == obj.lower()]
    if not same:
        return None
    before = [v for v in same if v[1] <= hms]
    if before:
        pick = max(before, key=lambda v: v[1])
    else:
        pick = min(same, key=lambda v: abs(v[1] - hms))
    return pick[3]


# Bodies whose stills are ALWAYS lucky-stacked from a video. Deliberately
# not "Moon": lunar videos exist on nights that also produced unrelated
# single stills, so matching those by date alone would attribute a
# recording's length to a picture that did not come from it.
PLANETS = {"venus", "saturn", "jupiter", "mars", "mercury",
           "uranus", "neptune"}
# `Venus_2026-08-23.jpg`, `Saturn_2026-07-31.jpg`
ALBUM_PLANET = re.compile(r"^([A-Za-z]+)_(\d{4}-\d{2}-\d{2})", re.I)


def from_video_by_name(name: str,
                       vids: list[tuple[str, int, str, float]]) -> float | None:
    """Same as from_video, but keyed off the ALBUM filename.

    The fingerprint route only works while the shipped file is still a byte
    copy of the telescope's own still. Venus 2026-08-23 and Saturn
    2026-07-31 were both re-saved at some point and lost their EXIF, so they
    no longer match, and they were exactly the two frames showing no
    integration time at all. Name plus date is enough for a planet, because
    a night yields one recording of it.
    """
    m = ALBUM_PLANET.match(name)
    if not m:
        return None
    obj, date = m.group(1).lower(), m.group(2)
    if obj not in PLANETS:
        return None
    same = [v for v in vids if v[0] == date and v[2] == obj]
    if not same:
        return None
    return max(same, key=lambda v: v[3])[3]


def from_subs(obj_display: str) -> tuple[int, float, float, str | None] | None:
    """Count `seestar_stash/<Obj>_sub/*.fit` and total the exposure across them.

    Returns (count, modal exposure, TRUE total seconds, newest observing night).

    Summing per sub rather than reading one and multiplying: a re-shot target
    is routinely stacked from nights that used DIFFERENT sub lengths, and this
    read the exposure off the first sub it found and applied it to the whole
    cumulative count. M 8 stacked 238 x 10 s (2026-08-20/21) with 449 x 20 s
    (2026-08-28/29); the old rule called all 687 ten-second frames and
    reported 114.5 min against a true 189.3 — a 33% under-count.

    That is not cosmetic. publish.py picks which photograph LEADS a card by
    integration_s, so the under-count put the Seestar's single-night JPG
    (8980 s) AHEAD of our own 687-sub render, and the sky dome weights
    overlapping footprints by the same field. For a uniform-exposure target
    the total is exactly count x exposure, so nothing else moves.
    """
    # A target conditioned from the telescope's OWN stack (Target.master_from)
    # holds exactly that stack's integration. Its staged subs are leftovers
    # from before, and counting them would state a depth the picture lacks.
    try:
        import sys as _sys
        _sys.path.insert(0, str(ROOT / "pipeline"))
        import pipelines as _P
        from astropy.io import fits as _fits
        for _t in _P.TARGETS.values():
            if _t.usb_folder == f"{obj_display}_sub" and getattr(_t, "master_from", ""):
                srcs = [STASH / s for s in
                        [_t.master_from] + list(getattr(_t, "master_merge", ()) or ())]
                heads = [_fits.getheader(str(s)) for s in srcs]
                n = sum(int(h.get("STACKCNT") or 0) for h in heads)
                exp = float(heads[0].get("EXPTIME") or 0)
                total = sum(float(h.get("TOTALEXP")
                                  or int(h.get("STACKCNT") or 0) * float(h.get("EXPTIME") or 0))
                            for h in heads)
                # A night can reach this master as SUBS rather than as its own
                # telescope stack (Target.master_merge_subs, used when cloud
                # ran through that night). Those nights deepened the picture
                # too, and publish.arrival_date reads this date: without them
                # NGC 6604 was dated 2026-09-14 on a night it gained 109 subs.
                last = _last_night(srcs)
                for spec in getattr(_t, "master_merge_subs", ()) or ():
                    night = spec.partition("@")[2]
                    if len(night) == 8 and night.isdigit():
                        d = f"{night[:4]}-{night[4:6]}-{night[6:]}"
                        if last is None or d > last:
                            last = d
                return n, exp, total, last
    except Exception:                                        # noqa: BLE001
        pass

    d = STASH / f"{obj_display}_sub"
    if not d.is_dir():
        return None

    # A folder's subs are not always this object's. When another target has
    # claimed the folder (Target.also_folders — the Eagle-and-Omega field
    # arrives as both "NGC 6605_sub" and "M 17_sub"), those frames stack into
    # THAT target's photograph, and crediting them here states an integration
    # the picture does not have: M 17's renders are built from 36 subs / 6
    # min, and counting the folder called them 523 subs / 2.81 h. publish.py
    # ranks cards by integration_s, so a false depth also reorders the album.
    #
    # What this object actually keeps is what stage_subs staged for it, so
    # that is what gets counted.
    owner = None
    try:
        import sys as _sys
        _sys.path.insert(0, str(ROOT / "pipeline"))
        import pipelines as _P
        folder = f"{obj_display}_sub"

        # The OWNER of extra folders is credited with what it actually
        # stacked, which spans them. ngc6605's render is built from 1,374
        # subs across "NGC 6605_sub" and "M 17_sub"; counting only its own
        # folder called a 7.26 h photograph 4.68 h. Understating is as wrong
        # as overstating, and publish.py ranks cards by integration_s either
        # way.
        #
        # Staged is the right set for both sides of the claim: it is exactly
        # what the master was built from. Before the deep render shipped this
        # deliberately did NOT apply — crediting 7.5 h to a 697-frame master
        # would have been the same error pointing the other way.
        for otid, ot in _P.TARGETS.items():
            if ot.usb_folder == folder and tuple(getattr(ot, "also_folders", ()) or ()):
                staged = ROOT / "siril" / otid / "subs"
                subs = list(staged.glob("*.fit")) if staged.is_dir() else []
                if subs:
                    exps = [float(m.group(1)) if (m := SUB_EXP.search(s.name))
                            else 10.0 for s in subs]
                    return (len(subs), max(set(exps), key=exps.count),
                            sum(exps), _last_night(subs))

        for otid, ot in _P.TARGETS.items():
            if folder in tuple(getattr(ot, "also_folders", ()) or ()):
                owner = otid
                break
        if owner:
            mine = None
            for tid, t in _P.TARGETS.items():
                if t.usb_folder == folder:
                    mine = tid
                    break
            staged = (ROOT / "siril" / mine / "subs") if mine else None
            if staged and staged.is_dir():
                subs = list(staged.glob("*.fit"))
                if subs:
                    exps = [float(m.group(1)) if (m := SUB_EXP.search(s.name))
                            else 10.0 for s in subs]
                    return (len(subs), max(set(exps), key=exps.count),
                            sum(exps), _last_night(subs))
                return None
    except Exception:                                        # noqa: BLE001
        pass

    cal = _calibration_frames()                              # once, not once per sub (12-11 speed audit: 36,901 globs,
    subs = [p for p in d.glob("*.fit") if p.name not in cal]   # 42.6 s of the data stage -> ~5 s)
    if not subs:
        return None
    exps: list[float] = []
    for s in subs:
        m = SUB_EXP.search(s.name)
        exps.append(float(m.group(1)) if m else 10.0)
    total = sum(exps)
    modal = max(set(exps), key=exps.count)
    return len(subs), modal, total, _staged_last_night(obj_display)


def from_master(obj_display: str) -> tuple[int, float] | None:
    """(subs, seconds) that this folder's target's master actually holds.

    Read from the master's own header, STACKCNT and LIVETIME, which the stack
    writes from the frames it kept. Counting subs states what went IN, and a
    stack keeps fewer: on 2026-09-15 the Cygnus Loop's folder counted 941 subs
    / 4 h 38 m while its master held 643 / 3 h 34 m, and the night before the
    album published 3 h 31 m for a master of 447 subs / 2 h 29 m. The user
    chose the master's number. None when there is no master or its header
    lacks either count, and the caller keeps the sub count.
    """
    try:
        import sys as _sys
        _sys.path.insert(0, str(ROOT / "pipeline"))
        import pipelines as _P
        from astropy.io import fits as _fits
    except Exception:                                        # noqa: BLE001
        return None
    for tid, t in _P.TARGETS.items():
        if t.usb_folder != f"{obj_display}_sub":
            continue
        master = ROOT / "siril" / tid / "output" / f"{tid}_master.fits"
        if not master.exists():
            return None
        try:
            h = _fits.getheader(str(master))
            n, secs = int(h.get("STACKCNT") or 0), float(h.get("LIVETIME") or 0)
        except Exception:                                    # noqa: BLE001
            return None
        return (n, secs) if n > 0 and secs > 0 else None
    return None


def _calibration_frames() -> set[str]:
    """Names of every frame archived as a calibration sub.

    Darks land in the stash beside light frames — the Seestar files them under
    whatever it was pointed at, which is "Unknown_sub" with the lens cap on —
    and a folder count would credit them to that folder's photograph as
    integration time. 50 darks shot on 2026-09-16 would have added 16.7 min to
    `Unknown_2026-08-23.jpg`. build_master_dark.py archives what it accepted
    under siril/calibration/darks_*/, so that is the list.
    """
    names: set[str] = set()
    for d in (ROOT / "siril" / "calibration").glob("darks_*"):
        if d.is_dir():
            names.update(p.name for p in d.glob("*.fit"))
    return names


def _staged_last_night(obj_display: str) -> str | None:
    """The newest night among the subs STAGED for this folder's target.

    Never from the folder count above. A folder holds subs no render
    contains: one stray 2026-09-07 frame in `Unknown_sub` dated the
    2026-08-23 photo `Unknown_2026-08-23.jpg` into the next week's band.
    Staged subs are what a master is built from, so only they can say when
    a render's data arrived; a folder with no target says nothing.
    """
    try:
        import sys as _sys
        _sys.path.insert(0, str(ROOT / "pipeline"))
        import pipelines as _P
    except Exception:                                        # noqa: BLE001
        return None
    for tid, t in _P.TARGETS.items():
        if t.usb_folder == f"{obj_display}_sub":
            staged = ROOT / "siril" / tid / "subs"
            if staged.is_dir():
                return _last_night(list(staged.glob("*.fit")))
    return None


def _last_night(subs) -> str | None:
    """The CALENDAR date of the newest capture among these subs.

    Recorded so a render deepened later can say when its new data arrived.
    Its filename date is when the photograph first appeared and never moves
    (renaming would detach its compare pair and its public URL), so by date
    alone the Eagle and Omega, taken from 7.3 h to 10 h in the week of
    2026-09-07, was not new that week. publish.arrival_date reads this.

    Calendar, not the observing night, because it is compared against the
    album's own dates, and those take a session that crosses midnight as the
    LATER day (the changelog entry, a telescope export's filename). The
    observing night put the 2026-09-13 session, which ran until 01:40 on the
    14th, a day early: the week the 09-14 changelog entry anchored (Mon 14 -
    Sun 20) would have left tonight's deepened Cygnus Loop out of its own
    new-arrivals band.
    """
    best = None
    for s in subs:
        m = re.search(r"_(\d{8})-(\d{6})\.fits?$", s.name)
        if not m:
            continue
        d = f"{m.group(1)[:4]}-{m.group(1)[4:6]}-{m.group(1)[6:]}"
        if best is None or d > best:
            best = d
    return best


def album_stem(name: str) -> str:
    """`M 8_2026-08-21_raw.jpg` -> `M 8` (the stash folder's display name)."""
    stem = Path(name).stem
    for suf in ("_conditioned", "_raw"):
        if stem.endswith(suf):
            stem = stem[: -len(suf)]
    return re.sub(r"_\d{4}-\d{2}-\d{2}$", "", stem)


def stash_display(stem: str) -> str:
    """The stash folder's display name for an album stem.

    Usually the same string. Not when the telescope named the folder
    differently from the album: M 10 is shot into `NGC 6254_sub` and NGC 6946
    into `C 12_sub`, so looking for `M 10_sub` found nothing and both photos
    carried no integration at all. The Target that ships under this name knows
    its folder.
    """
    if (STASH / f"{stem}_sub").is_dir():
        return stem
    try:
        import sys as _sys
        _sys.path.insert(0, str(ROOT / "pipeline"))
        import pipelines as _P
    except Exception:                                        # noqa: BLE001
        return stem
    for t in _P.TARGETS.values():
        if stem in (t.obj_name, t.ship_stem) and t.usb_folder.endswith("_sub"):
            return t.usb_folder[: -len("_sub")]
    return stem


def raw_previews() -> set[str]:
    """Photos a conditioned render offers as its raw download.

    Those are our own previews of the same master, whatever they are named:
    13 shipped without the `_raw` suffix (`OCl 1039_2026-08-24.jpg`), so the
    suffix test alone credited them every staged sub (67) instead of what the
    master kept (61).
    """
    try:
        by = json.loads((ROOT / "data" / "photo_options.json")
                        .read_text(encoding="utf-8")).get("byPath") or {}
    except (OSError, ValueError):
        return set()
    out: set[str] = set()
    for rel, opt in by.items():
        if not rel.endswith("_conditioned.jpg") or not isinstance(opt, dict):
            continue
        for d in opt.get("downloads") or []:
            if isinstance(d, dict) and d.get("path") and d["path"] != rel:
                out.add(d["path"])
    return out


def _filter_credit(folder: str, photo: Path, n: int, secs: float) -> dict | None:
    """The same integration credit split by IRCUT / LP.

    Read from the target's master manifest (the frames it actually stacked),
    never from a raw sub header.  Falls back to the photo's own name tag for a
    telescope stack with no manifest.  The total above is deliberately left
    unchanged: this is a breakdown beside it, not a new ranking number.
    """
    try:
        import sys as _sys
        _sys.path.insert(0, str(ROOT / "pipeline"))
        import sub_filter as SF
    except Exception:                                        # noqa: BLE001
        return None
    try:
        import pipelines as _P
        for tid, t in _P.TARGETS.items():
            if t.usb_folder != f"{folder}_sub":
                continue
            master = ROOT / "siril" / tid / "output" / f"{tid}_master.fits"
            names = SF.manifest_names(master.with_suffix(".subs.json"))
            if not names and getattr(t, "master_from", ""):
                names = [Path(x).name for x in
                         [t.master_from] + list(getattr(t, "master_merge", ()) or ())]
            if names:
                by = SF.breakdown_names(names)
                if by:
                    return {"by_filter": by, "by_filter_source": "master manifest"}
            break
    except Exception:                                        # noqa: BLE001
        pass
    f = SF.filter_of(photo.name)
    if f in SF.FILTERS and n > 0:
        return {"by_filter": {f: {"subs": n, "hours": round(secs / 3600.0, 2)}},
                "by_filter_source": "photo filename"}
    return None


def build() -> dict:
    photos = json.loads((ROOT / "data" / "photos.json").read_text(encoding="utf-8"))
    previews = raw_previews()
    idx = stash_index()
    prov_path = ROOT / "data" / "frame_provenance.json"
    try:
        prov = json.loads(prov_path.read_text(encoding="utf-8")) if prov_path.exists() else {}
    except (OSError, ValueError):
        prov = {}
    vids = video_index()
    stills = still_index()
    out: dict[str, dict] = {}
    for _oid, entries in photos.get("byObject", {}).items():
        for e in entries:
            rel = e["path"]
            p = ROOT / rel
            if not p.exists():
                continue
            last = None
            folder = stash_display(album_stem(p.name))
            m = STACKED.match(p.name)
            if m:
                n, exp, how = int(m.group(1)), float(m.group(2)), "filename"
            else:
                got = idx.get(fingerprint(p))
                if got:
                    (n, exp), how = got, "stash copy"
                elif prov.get(rel, {}).get("prewarp_fingerprint") in idx:
                    # The file was rewritten in place by tools/mosaic_warp.py,
                    # so its bytes no longer match the telescope's export. The
                    # recorded pre-warp fingerprint still does. Without this a
                    # warped mosaic loses its depth entirely, and the dome
                    # weights overlapping footprints by depth — an unweighted
                    # deep stack reads as ABSENT (the Lagoon/Trifid fault).
                    (n, exp) = idx[prov[rel]["prewarp_fingerprint"]]
                    how = "stash copy (pre-warp)"
                else:
                    # 4. A planetary or lunar still, lucky-stacked from a
                    # VIDEO. Its own EXIF exposure is one frame (Venus
                    # 2026-08-28 reads 0.006 s), so the integration is the
                    # recording's length.
                    #
                    # Checked BEFORE the sub count, not after. `from_subs` is
                    # cumulative over `<Obj>_sub/` and knows nothing about
                    # dates, so it credited `Saturn_2026-07-31.jpg` — a video
                    # stack — with the 6 x 10 s subs shot on 07-30, a
                    # different night and a different picture. The video match
                    # is dated and object-specific, so it is the better answer
                    # wherever it applies.
                    st = stills.get(fingerprint(p))
                    dur = from_video(st, vids) if st else None
                    if dur is None:
                        dur = from_video_by_name(p.name, vids)
                    if dur:
                        n, exp, total, how = 1, round(dur, 1), dur, "video length"
                    else:
                        got = from_subs(folder)
                        if got:
                            (n, exp, total, last), how = got, "sub count"
                            # A render made FROM a master holds what the master
                            # kept, not every sub staged for it (from_master).
                            # So does its preview, however it is named.
                            if (Path(p.name).stem.endswith(("_conditioned", "_raw"))
                                    or rel in previews):
                                held = from_master(folder)
                                if held:
                                    (n, total), how = held, "master header"
                        else:
                            continue
            # `total` is only set on the sub-count, master and video routes;
            # the filename and stash-copy routes describe ONE stacked export,
            # whose subs all share an exposure by construction.
            secs = (total if how in ("sub count", "master header", "video length")
                    else n * exp)
            out[rel] = {"subs": n, "exposure_s": exp,
                        "integration_s": round(secs, 1), "source": how}
            fb = _filter_credit(folder, p, n, secs)
            if fb:
                out[rel].update(fb)
            if last:
                out[rel]["lastNight"] = last

    apply_mosaic_coverage(out)
    return out


def apply_mosaic_coverage(out: dict) -> None:
    """Source 6: a mosaic's depth is MEASURED, not summed.

    Every source above answers "how much exposure went into this stack",
    which for a mosaic is not the same question as "how deep is this
    picture". NGC 6604's master holds 952 exposures of 20 s and source 5
    credits it 5.29 h, but the telescope PANNED while shooting them: over
    the published frame the deepest point received 4.19 h, the middle 3.07,
    and the thinnest 31 minutes. No pixel got 5.29.

    tools/mosaic_depth.py measures the coverage — each sub is a rectangle
    turned by its parallactic angle, and the published frame is sampled to
    ask how many contain each point — and records the result in
    data/mosaic_depth.json. It only records a target whose contributing
    subs reconcile with the master's own STACKCNT, so a measurement is
    either checkable or absent.

    The depth quoted is the light EVERY part of the picture got: the 95th
    percentile of coverage, in full frames. This is the only source that
    can LOWER a depth, so the sum it replaces is kept beside it.
    """
    try:
        measured = json.loads((ROOT / "data" / "mosaic_depth.json")
                              .read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    for rel, m in measured.items():
        cur = out.get(rel)
        if not cur:
            continue
        cur.update({k: m[k] for k in
                    ("subs", "exposure_s", "integration_s", "sumOfSubsS",
                     "medianS", "deepestS", "thinnestS", "subsTaken", "why")
                    if k in m})
        cur["source"] = "mosaic coverage"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", default=None)
    a = ap.parse_args()
    data = build()
    if a.show:
        for k, v in sorted(data.items()):
            if a.show.lower() in k.lower():
                print(f"  {k:52} {v['integration_s']/60:7.1f} min "
                      f"({v['subs']}x{v['exposure_s']}s, {v['source']})")
        return 0
    atomic_write_text(OUT, json.dumps(data, indent=1) + "\n", encoding="utf-8", newline="\n")
    photos = json.loads((ROOT / "data" / "photos.json").read_text(encoding="utf-8"))
    total = sum(len(v) for v in photos.get("byObject", {}).values())
    by = {}
    for v in data.values():
        by[v["source"]] = by.get(v["source"], 0) + 1
    print(f"wrote {OUT.relative_to(ROOT)} — {len(data)}/{total} photos have an "
          f"integration time")
    for k, v in sorted(by.items(), key=lambda kv: -kv[1]):
        print(f"    {k:12} {v}")
    unknown = total - len(data)
    if unknown:
        print(f"    {'unknown':12} {unknown}  (dome treats these as average)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
