#!/usr/bin/env python3
"""Find cloud- and haze-contaminated Seestar light frames, judged against the
SAME PATCH OF SKY on its clearest night.

THE PHYSICS
-----------
A tree makes a corner DARK; cloud makes the whole frame BRIGHT — it scatters
ground light back down — while extinguishing the stars behind it. Siril's own
-filter-wfwhm cannot see either: cloud costs TRANSPARENCY, not sharpness, so a
clouded frame can be perfectly sharp and still carry a tenth of the photons.

So the measurement is a pair, sky level and star-pixel count. What changed on
2026-09-15 is what they are compared AGAINST.

WHY THE REFERENCE IS OTHER NIGHTS, NOT THIS ONE
-----------------------------------------------
The first version referenced a target's own best frames of the same run: the
90th percentile of star count, the 10th percentile of sky. A night that is
uniformly hazy has a hazy reference, so nothing stands out — measured on the
real data, it rejected 1 frame of 359 on a mosaic the observer called "riddled
with clouds", and 0 of 221 on a Cygnus Loop night that was 24% down.

The album re-shoots fields, and a mosaic revisits its tiles, so a better
reference exists: the same pointing on its clearest night, in the same filter.
Measured that way (2026-09-15, tiles seen on 2+ nights):

    NGC 6604 mosaic  09-10  median transparency 44%, 97% of subs under 65%
                     09-13                      73%, 30%
                     09-14                      88%, 13%
    Cygnus Loop      09-14                      76%, p10 71% p90 80%  (uniform)
                     09-15                      98%

Two different faults fall out, and they need different answers:

  * VARIABLE cloud (NGC 6604 on 09-10): individual subs collapse to 24% of what
    that tile reaches on a clear night. Reject those subs.
  * UNIFORM haze (the Cygnus Loop on 09-14): every sub sits at 71-80%, so no sub
    is an outlier and per-frame rejection is blind by construction. That is a
    verdict on the NIGHT, reported for the operator — a 76% night still carries
    real signal, and throwing an hour away is the observer's call, not this
    script's.

Sky level barely moves under thin cloud at a dark site (+0 to +5% on all of the
above), so star loss alone carries the verdict once the reference is a different
night. A sky rise is kept as a second, independent trigger for the thick case.

A tile seen on only ONE night has no cross-night reference. It scores 100% by
construction, so it is counted and reported separately rather than called clean.

Usage:
    python pipeline/detect_cloud_frames.py "seestar_stash/NGC 6960_sub" --report
    python pipeline/detect_cloud_frames.py <staged subs dir> --ref-dir <stash dir>
    python pipeline/detect_cloud_frames.py <dir> --since 20260915 --json out.json
Nothing is moved without --apply.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from astropy.io import fits

try:
    import sub_filter
except ImportError:                                          # `python -m pipeline.detect_cloud_frames`
    from pipeline import sub_filter

ROOT = Path(__file__).resolve().parent.parent
CACHE_PATH = ROOT / "data" / "deposit_logs" / "cloud_cache.json"

DECIMATE = 4          # stride when sampling; stats unchanged, IO 16x cheaper
STAR_NSIGMA = 8.0     # "star pixel" = this far above the sky's own MAD sigma
TILE_DEG = 0.20       # pointings within this are the same tile (mosaic step ~0.45)
VISIT_DEG = 1.00      # ...but only a MOSAIC needs its tiles kept apart. A
                      # target shot on one pointing is the same patch of sky
                      # every night; the telescope simply re-centres it, and
                      # IC 1287's two IRCUT nights came back 0.356 deg apart
                      # — inside the 1.99 x 3.70 deg frame by a wide margin
                      # and plainly the same field, but outside TILE_DEG. So
                      # each night became its own tile, no tile held two
                      # nights, all 338 subs were "unreferenced", and the
                      # gate passed a cloudy night reporting "rejected: []".
                      # Still well inside the frame's short axis, so two
                      # genuinely different fields cannot merge.
HARD_FRAC = 0.45      # REJECT: stars below this fraction of the tile's best
                      # night. Heavy cloud — the signal is not there, and no
                      # amount of background work puts it back.
SOFT_FRAC = 0.65      # RESCUE, not reject: between HARD and SOFT with a
                      # raised sky is light cloud. The frame still holds most
                      # of its stars and what is wrong with it is a GRADIENT,
                      # which is a thing you subtract rather than a reason to
                      # throw an exposure away. pipelines.stack() runs a
                      # per-frame background extraction over the sequence
                      # when any frame lands here.
SKY_RISE = 1.15       # sky above this multiple of the tile's clearest
NIGHT_WARN = 0.80     # a night whose median transparency is under this is hazy
MIN_KEEP = 3          # never strip a target below this many frames

# THE DISCARD RULE (2026-10-09). The star-pixel count above collapses far
# faster than the light does: NGC 7293's hazy 10-09 night read 7% on it and
# measured 16% on star flux and 20% on the nebula. So a frame is judged on
# its SNR from real pixels -- star-core flux over sky noise -- relative to
# the median frame of its own tile. The floor is derived, not chosen: adding
# a frame of noise s to an equal-weight mean of N frames lowers the stack's
# noise only while s^2 < 2 * mean(s^2), i.e. SNR above 1/sqrt(2) of typical.
# Below that the frame makes the picture worse, so it is discarded.
SNR_FLOOR = 0.71
# A cloud EDGE inside the frame: sky spread across a 4x4 grid that a plane
# cannot explain (a light-pollution slope is removable; a cloud is a lump),
# against the tile's median. Set from the archive, 2026-10-09, 11,093 frames:
# the bulk falls off steeply to 2.5, and above it the count per bin goes flat
# (about 100-120 frames per bin out past 20x) -- a separate population. A
# contact sheet of each band shows clean frames below, and visible cloud
# lanes from 2.5 up (shipping_review/2026-10-09_sub_quality/edge_score_sheet.jpg).
PATCH_MAX = 2.5
TOP_PIXELS = 2000     # star cores summed for the flux
MEASURE_V = 2         # bump when _measure_file changes; older cache rows re-measure
DISC_FRAC = 1.00      # disc diameter / short side: the inscribed circle. Measured
                      # 2026-10-09: star shape in single subs is flat to the corners
                      # (166 subs, 62k stars); stacked masters (24) are flat to r 1.2
                      # x half the short side, then noise rises to +6% median and
                      # +19% p90 at the long-axis ends, where alt-az rotation leaves
                      # fewer subs. The inscribed circle is inside the flat zone and
                      # is the sky every rotated sub shares.
HELD_NAME = "discard"            # the folder's name inside subs/ (2026-10-09, briefly)
LEGACY_HELD = "rejected_cloud"   # ...and before that
DISPOSAL = ROOT / "disposal" / "discarded_subs"


def held_dir(subs_dir: Path) -> Path:
    """Where a target's discarded subs are held: disposal/discarded_subs/<id>/.

    Everything waiting to be deleted by hand lives under disposal/ (owner's
    rule, 2026-10-09), one folder per target so a corrected test can still
    put a sub back in its own subs/. Takes over the older in-place folders,
    subs/discard/ and subs/rejected_cloud/, by moving their files here.
    Nothing is deleted: tools/clear_discard.py does that, on request.
    """
    held = DISPOSAL / subs_dir.parent.name
    for name in (HELD_NAME, LEGACY_HELD):
        old = subs_dir / name
        if not old.is_dir():
            continue
        held.mkdir(parents=True, exist_ok=True)
        for f in old.iterdir():
            if not (held / f.name).exists():
                shutil.move(str(f), str(held / f.name))
        if not any(old.iterdir()):
            old.rmdir()
    return held


# ── measurement ─────────────────────────────────────────────────────
def _edge(cells: list, g: int) -> float:
    """Sky spread across the grid that a PLANE cannot explain.

    A light-pollution gradient is a slope, and background extraction takes
    a slope off; a cloud edge is a lump. Fit the plane, keep the residual.
    """
    yy, xx = np.mgrid[:g, :g]
    A = np.c_[yy.ravel(), xx.ravel(), np.ones(g * g)]
    c = np.asarray(cells, float)
    res = c - A @ np.linalg.lstsq(A, c, rcond=None)[0]
    return float(np.percentile(res, 90) - np.percentile(res, 10))


def _measure_file(p: Path) -> dict:
    """Sky level, star-pixel count and pointing for one frame."""
    with fits.open(p) as hd:
        h = hd[0].header
        d = hd[0].data
    full = np.asarray(d, dtype=np.float32)
    if full.ndim == 3:
        full = full.mean(axis=0)
    d = full[::DECIMATE, ::DECIMATE]
    med = float(np.median(d))
    mad = float(np.median(np.abs(d - med))) * 1.4826
    # SNR and the cloud-edge spread come from the CENTRAL DISC only. The
    # Seestar is alt-az: the field turns during an exposure, so stars trail
    # in proportion to their distance from the centre, and across a night the
    # corners leave the frame. Edge blur says nothing about the sky.
    fy, fx = full.shape
    rad = DISC_FRAC * min(fy, fx) / 2
    yy, xx = np.ogrid[:fy, :fx]
    disc = full[(yy - fy / 2) ** 2 + (xx - fx / 2) ** 2 <= rad * rad]
    dmed = float(np.median(disc))
    dmad = float(np.median(np.abs(disc[::DECIMATE * DECIMATE] - dmed))) * 1.4826
    # Star cores at full resolution: a stride would step over most of them.
    flux = float((np.partition(disc, -TOP_PIXELS)[-TOP_PIXELS:] - dmed).sum())
    # 4x4 sky cells over the square inscribed in the disc
    side = int(rad * 2 ** 0.5)
    y0, x0 = fy // 2 - side // 2, fx // 2 - side // 2
    sq = full[y0:y0 + side:DECIMATE, x0:x0 + side:DECIMATE]
    g, n = 4, sq.shape[0]
    cells = [float(np.median(sq[i * n // g:(i + 1) * n // g, j * n // g:(j + 1) * n // g]))
             for i in range(g) for j in range(g)]
    return {"v": MEASURE_V, "sky": med,
            "stars": int((d > med + STAR_NSIGMA * mad).sum()),
            "noise": dmad,
            "snr": flux / max(dmad, 1e-9),
            "patch": _edge(cells, g) / max(abs(dmed), 1e-9),
            "ra": float(h.get("RA", 0.0) or 0.0),
            "dec": float(h.get("DEC", 0.0) or 0.0),
            "filter": sub_filter.filter_of(p),
            "exp": float(h.get("EXPTIME", 0.0) or 0.0),
            "night": p.stem.split("_")[-1][:8],
            # A mosaic's frames are the one case where two pointings of the
            # same target are genuinely different sky.
            "mosaic": "_mosaic_" in p.name.lower()}


def _exposure(row: dict) -> float:
    """The frame's exposure, from the cache or else from its filename.

    Rows cached before exposure was recorded carry no "exp"; the Seestar writes
    it into every sub's name (`..._20.0s_LP_...`), so nothing is re-measured.
    """
    if row.get("exp"):
        return float(row["exp"])
    m = re.search(r"_([0-9.]+)s_", row.get("name", ""))
    return float(m.group(1)) if m else 0.0


def measure(paths: list[Path], progress: bool = False) -> dict[str, dict]:
    """Measure every frame, cached by NAME AND SIZE.

    Name+size rather than the full path on purpose: a staged sub in
    siril/<id>/subs is a byte copy of the stash frame, and the gate measures
    both sets. Keying on content identity measures each frame once.
    """
    cache: dict = {}
    if CACHE_PATH.exists():
        try:
            cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cache = {}
    out, new = {}, 0
    for i, p in enumerate(paths):
        key = f"{p.name}|{p.stat().st_size}"
        if key not in cache or cache[key].get("v") != MEASURE_V:   # older entries re-measure
            try:
                cache[key] = _measure_file(p)
            except Exception as e:                           # noqa: BLE001
                print(f"  ! unreadable, skipped: {p.name} ({e})")
                continue
            new += 1
            if progress and new % 50 == 0:
                print(f"  measured {new} new frame(s) ({i + 1}/{len(paths)})",
                      flush=True)
        out[str(p)] = dict(cache[key], path=str(p), name=p.name,
                           filter=sub_filter.filter_of(p))   # the name wins over a copied header
    if new:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = CACHE_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(cache), encoding="utf-8")
        tmp.replace(CACHE_PATH)
    return out


# ── tiles ───────────────────────────────────────────────────────────
def group_tiles(rows: list[dict]) -> list[dict]:
    """Cluster pointings into tiles, per filter AND per exposure.

    Per filter because throughput is not comparable across them: the 2026-09-10
    NGC 6604 run holds both IRCUT and LP, and an LP frame is not evidence about
    an IRCUT one.

    Per exposure for the same reason, found the hard way on 2026-09-18: a 10 s
    frame detects fewer stars than a 20 s frame through the same clear sky, so
    judged against a 20 s tile it reads as cloud. The Cygnus Loop's first night
    (90 x 10 s, 2026-06-30) measured "40% transparent" the moment a 20 s night
    overlapped its tile, and 89 of its 90 frames were moved out as cloudy. M 8
    and NGC 6605 mix 10 s and 20 s subs the same way.

    By POINTING only when the target is a mosaic. Everywhere else the
    pointing split has nothing to protect and quietly costs the gate its
    whole reference: see VISIT_DEG.
    """
    for r in rows:
        r["exp"] = _exposure(r)
    # One decision for the run, and the cautious way round: if any frame is a
    # mosaic frame, every tile is kept tight. A target with both kinds —
    # NGC 6604 has a plain run and a mosaic run — must not have its mosaic
    # tiles merged just because the plain frames outnumber them.
    mosaic = any(r.get("mosaic") or "_mosaic_" in (r.get("name") or "").lower()
                 for r in rows)
    span = TILE_DEG if mosaic else VISIT_DEG
    tiles: list[dict] = []
    for r in rows:
        for t in tiles:
            if (t["filter"] == r["filter"] and abs(t["exp"] - r["exp"]) < 0.5
                    and math.hypot(
                        (r["ra"] - t["ra"]) * math.cos(math.radians(r["dec"])),
                        r["dec"] - t["dec"]) <= span):
                t["rows"].append(r)
                r["tile"] = t
                break
        else:
            t = {"id": len(tiles), "ra": r["ra"], "dec": r["dec"],
                 "filter": r["filter"], "exp": r["exp"], "rows": [r]}
            tiles.append(t)
            r["tile"] = t
    for t in tiles:
        stars = np.array([x["stars"] for x in t["rows"]], float)
        sky = np.array([x["sky"] for x in t["rows"]], float)
        t["nights"] = sorted({x["night"] for x in t["rows"]})
        t["star_ref"] = float(np.percentile(stars, 90))
        t["sky_ref"] = float(np.percentile(sky, 10))
        t["snr_ref"] = float(np.median([x["snr"] for x in t["rows"]]))
        t["patch_ref"] = float(np.median([x["patch"] for x in t["rows"]]))
    for r in rows:
        t = r["tile"]
        r["transparency"] = r["stars"] / max(t["star_ref"], 1e-9)
        r["sky_ratio"] = r["sky"] / max(t["sky_ref"], 1e-9)
        r["snr_rel"] = r["snr"] / max(t["snr_ref"], 1e-9)
        r["patch_rel"] = r["patch"] / max(t["patch_ref"], 1e-9)
        r["referenced"] = len(t["nights"]) >= 2
    return tiles


def judge(rows: list[dict], keep: tuple[str, ...] = ()) -> None:
    """Mark each row reject/keep. Only rows with a cross-night reference can be
    rejected: without one the tile's 'best' is the frame's own night.

    `keep` names frames that must survive whatever they measure. The pinned
    reference frame is one: framing is decided entirely by which frame
    registration aligns to, `_pinned_ref(strict=True)` refuses to stack when
    the named file is absent, and a cloudy night could otherwise move it out
    and break the target's stack instead of just thinning it.
    """
    for r in rows:
        why = []
        if r["name"] in keep:
            r["why"] = "kept: pinned reference frame"
            r["reject"] = False
            continue
        r["rescue"] = False
        # Judged against the tile's own median frame, so it needs no second
        # night: a frame at half its own night's SNR hurts that stack too.
        if r["snr_rel"] < SNR_FLOOR:
            why.append(f"SNR {r['snr_rel']:.0%} of this tile's median frame")
        if r["patch_rel"] > PATCH_MAX:
            why.append(f"cloud edge: sky spread {r['patch_rel']:.1f}x the tile's")
        if not why and r["referenced"]:
            if (r["transparency"] < SOFT_FRAC and r["sky_ratio"] > SKY_RISE):
                # Light cloud. Kept, and flagged for background extraction.
                r["rescue"] = True
                r["why"] = (f"light cloud: stars {r['transparency']:.0%} with "
                            f"sky +{r['sky_ratio'] - 1:.0%} — background "
                            f"extracted rather than dropped")
                r["reject"] = False
                continue
        r["why"] = "; ".join(why)
        r["reject"] = bool(why)


def mark_hazy_rescue(rows: list[dict]) -> int:
    """Flag every frame of a hazy night for background extraction.

    Called after judge(), because it only ever UPGRADES a keep to a
    rescue: a frame already rejected on its own merits stays rejected, and
    nothing here can save a night whose frames individually failed.

    Returns how many frames were newly marked.
    """
    verdicts = night_verdicts(rows)
    hazy = {k for k, v in verdicts.items()
            if (v.get("median_transparency") or 1.0) < NIGHT_WARN}
    if not hazy:
        return 0
    n = 0
    for r in rows:
        key = f"{r.get('night', '')} {r.get('filter', '')}".strip()
        if key not in hazy or r.get("reject") or r.get("rescue"):
            continue
        if not r.get("referenced"):
            continue          # no other night to call this one hazy against
        r["rescue"] = True
        r["why"] = (f"hazy night ({verdicts[key]['median_transparency']:.0%} "
                    f"of this field's best) — background extracted rather "
                    f"than dropped")
        n += 1
    return n


def night_verdicts(rows: list[dict]) -> dict[str, dict]:
    """Per night and filter: the median transparency of REFERENCED frames.

    This is what catches uniform haze, which no per-frame test can see.
    """
    out: dict[str, dict] = {}
    for night in sorted({r["night"] for r in rows}):
        for filt in sorted({r["filter"] for r in rows if r["night"] == night}):
            g = [r for r in rows if r["night"] == night and r["filter"] == filt]
            ref = [r for r in g if r["referenced"]]
            key = f"{night} {filt}".strip()
            tr = np.array([r["transparency"] for r in ref], float)
            out[key] = {
                "subs": len(g), "referenced": len(ref),
                "median_transparency": float(np.median(tr)) if len(tr) else None,
                "p10": float(np.percentile(tr, 10)) if len(tr) else None,
                "p90": float(np.percentile(tr, 90)) if len(tr) else None,
                "rejected": sum(1 for r in g if r["reject"]),
                "rescued": sum(1 for r in g if r.get("rescue")),
                "sky_vs_best": float(np.median([r["sky_ratio"] for r in ref]))
                if ref else None,
            }
    return out


def still_rejected(subs_dir: Path, ref_dirs: list, keep: tuple = ()) -> set:
    """Names in subs_dir/discard/ that the CURRENT test still rejects.

    tools/new_data_gate.py counts a held frame as accounted for only while this
    holds. That makes correcting the test its own evidence to restack: frames
    it now lets through are data the master does not hold. Without it the gate
    saw nothing new and the restore — which runs inside a restack — never ran.
    """
    held = held_dir(subs_dir)
    held_paths = sorted(held.glob("*.fit")) if held.is_dir() else []
    if not held_paths:
        return set()
    paths = list(dict.fromkeys(sorted(subs_dir.glob("*.fit")) + held_paths
                               + [p for d in ref_dirs for p in sorted(Path(d).glob("*.fit"))]))
    measured = measure(paths)
    rows, seen = [], set()
    for p in paths:
        r = measured.get(str(p))
        if r is None or r["name"] in seen:
            continue
        seen.add(r["name"])
        rows.append(r)
    group_tiles(rows)
    judge(rows, tuple(keep))
    mark_hazy_rescue(rows)
    # By NAME: a held frame may also have been re-staged into subs/, and its
    # verdict is the same whichever copy the row was built from.
    verdict = {r["name"]: r for r in rows}
    return {p.name for p in held_paths if verdict.get(p.name, {}).get("reject")}


def rejects(subs_dir: Path, ref_dirs: list, keep: tuple = (), paths: list | None = None) -> set:
    """Every frame, live or held, that the CURRENT test discards.

    The gate needs the live half too: a stricter test discards frames a
    master was built from, and a gate that only looked at the discard
    folder would never restack to take them out.
    """
    held = held_dir(subs_dir)
    # `paths` names the frames to judge instead of the staged + held ones:
    # the gate judges its CANDIDATES (archive frames), so a frame the test
    # discards is accounted for whether its held copy exists or was purged.
    if paths is None:
        own = sorted(subs_dir.glob("*.fit")) + (sorted(held.glob("*.fit")) if held.is_dir() else [])
    else:
        own = list(paths)
    paths = list(dict.fromkeys(own + [p for d in ref_dirs for p in sorted(Path(d).glob("*.fit"))]))
    measured = measure(paths)
    rows, seen = [], set()
    for p in paths:
        r = measured.get(str(p))
        if r is None or r["name"] in seen:
            continue
        seen.add(r["name"])
        rows.append(r)
    group_tiles(rows)
    judge(rows, tuple(keep))
    names = {p.name for p in own}
    return {r["name"] for r in rows if r["name"] in names and r.get("reject")}


def rescued_names(held_paths, verdict) -> set:
    """Frames kept DESPITE light cloud, which want a background extraction.

    Separate from the rejected set so a caller can act on one without the
    other: these frames go into the stack, they simply go in after their
    gradient has been taken off.
    """
    return {p.name for p in held_paths
            if verdict.get(p.name, {}).get("rescue")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("subs_dir", type=Path, help="the frames to JUDGE")
    ap.add_argument("--ref-dir", type=Path, action="append", default=[],
                    help="more folders of the same target, used only as "
                         "reference (the stash folder, when judging staged subs)")
    ap.add_argument("--since", default="",
                    help="judge only frames whose timestamp starts with this")
    ap.add_argument("--apply", action="store_true",
                    help="move rejects to discard/ (default: report only)")
    ap.add_argument("--dry-run", action="store_true", help="alias for report")
    ap.add_argument("--report", action="store_true", help="print and move nothing")
    ap.add_argument("--json", type=Path, default=None, help="write the verdicts here")
    ap.add_argument("--quiet", action="store_true", help="summary only, no frame list")
    ap.add_argument("--keep", action="append", default=[],
                    help="a filename that must never be rejected (the pinned "
                         "reference frame); repeatable")
    ap.add_argument("--restore", action="store_true",
                    help="re-judge subs_dir/discard/ too, and with "
                         "--apply move back every frame that now passes")
    a = ap.parse_args()

    held = held_dir(a.subs_dir)
    judged_paths = sorted(a.subs_dir.glob("*.fit"))
    # A rejection is a JUDGEMENT, and judgements get corrected: on 2026-09-18
    # 89 good 10 s frames were moved out as cloud by a test that compared them
    # with 20 s ones. Without re-judging the held frames, fixing the test would
    # leave them stranded — the gate counts rejected_cloud/ as accounted for.
    if a.restore and held.is_dir():
        judged_paths += sorted(held.glob("*.fit"))
    if a.since:
        judged_paths = [p for p in judged_paths
                        if p.stem.split("_")[-1].startswith(a.since)]
    if not judged_paths:
        print(f"no .fit frames to judge in {a.subs_dir}")
        return 0
    ref_paths = [p for d in a.ref_dir for p in sorted(Path(d).glob("*.fit"))]
    all_paths = list(dict.fromkeys(judged_paths + ref_paths))

    t0 = time.time()
    measured = measure(all_paths, progress=not a.quiet)
    # One row per FRAME, not per path. A staged sub is a byte copy of its stash
    # original, and counting both put every staged frame into its tile's
    # statistics twice. Judged paths come first, so theirs is the row kept.
    rows, seen = [], set()
    for p in all_paths:
        r = measured.get(str(p))
        if r is None or r["name"] in seen:
            continue
        seen.add(r["name"])
        rows.append(r)
    tiles = group_tiles(rows)
    judge(rows, tuple(a.keep))
    mark_hazy_rescue(rows)
    # ONE verdict per frame name. The same frame can be both staged and held:
    # stage_subs --only-new re-copies anything missing from subs/, including
    # frames this script moved out, so a held frame reappears in subs/ on the
    # next run. Its verdict is its name's, whichever copy is on disk.
    verdict = {r["name"]: r for r in rows}
    judged_names = list(dict.fromkeys(p.name for p in judged_paths))
    judged = [verdict[n] for n in judged_names if n in verdict]
    verdicts = night_verdicts(judged)

    shared = sum(1 for t in tiles if len(t["nights"]) >= 2)
    print(f"{a.subs_dir.name}: judging {len(judged)} frame(s) against "
          f"{len(rows)} measured, {len(tiles)} tile(s), {shared} with a "
          f"cross-night reference  ({time.time() - t0:.0f}s)")

    if not a.quiet:
        print(f"  {'frame':<18} {'sky':>7} {'stars':>6} {'vs best':>8}  verdict")
        for r in judged:
            ts = r["name"].rsplit("_", 1)[-1].split(".")[0]
            if not r["referenced"]:
                v = "keep (no other night for this tile)"
            else:
                v = ("REJECT " + r["why"]) if r["reject"] else "keep"
            print(f"  {ts:<18} {r['sky']:>7.0f} {r['stars']:>6.0f} "
                  f"{r['transparency']:>7.0%}  {v}")

    rej = [r for r in judged if r["reject"]]
    unref = [r for r in judged if not r["referenced"]]
    print(f"\n  {'night/filter':<18} {'subs':>5} {'median':>7} {'p10':>6} "
          f"{'p90':>6} {'sky':>6} {'reject':>7}")
    for key, v in verdicts.items():
        if v["median_transparency"] is None:
            print(f"  {key:<18} {v['subs']:5d}      no cross-night reference")
            continue
        print(f"  {key:<18} {v['subs']:5d} {v['median_transparency']:6.0%} "
              f"{v['p10']:5.0%} {v['p90']:5.0%} {v['sky_vs_best'] - 1:+5.0%} "
              f"{v['rejected']:7d}")
        if v["median_transparency"] < NIGHT_WARN:
            print(f"      !! HAZY NIGHT — the whole run is "
                  f"{1 - v['median_transparency']:.0%} down on this field's best. "
                  f"Per-frame rejection cannot see this; it is a judgement about "
                  f"the night.")
    if unref:
        print(f"  {len(unref)} frame(s) have no other night for their tile and "
              f"were kept unjudged")

    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(
            {"dir": str(a.subs_dir), "judged": len(judged),
             "rejected": [r["name"] for r in rej],
             # Kept, but carrying light cloud: the stack extracts their
             # background per frame before registering them. Named rather
             # than counted, so a later run can see WHICH frames were
             # treated and not merely how many.
             "rescued": [r["name"] for r in judged if r.get("rescue")],
             "unreferenced": len(unref), "nights": verdicts}, indent=1),
            encoding="utf-8")
        print(f"  wrote {a.json}")

    # Make the two folders agree with the verdicts: a rejected frame is held, a
    # passing frame is live, and a held copy of a frame that is also live is a
    # leftover from re-staging.
    live = {p.name: p for p in sorted(a.subs_dir.glob("*.fit"))}
    kept = {p.name: p for p in sorted(held.glob("*.fit"))} if held.is_dir() else {}
    out = [n for n in judged_names if n in live and verdict.get(n, {}).get("reject")]
    back = [n for n in judged_names if n in kept and n not in live
            and not verdict.get(n, {}).get("reject")]
    stale = [n for n in judged_names if n in kept and n in live
             and not verdict.get(n, {}).get("reject")]

    if not out and not back and not stale:
        print("  nothing to move")
        return 0

    # Never strip a target below a stackable minimum: an all-cloud target is a
    # judgement for the observer, not something to silently empty.
    if len(judged) - len(rej) < MIN_KEEP:
        print(f"  refusing to move {len(rej)} of {len(judged)} frame(s): that "
              f"would leave fewer than {MIN_KEEP}. This target's whole run is "
              f"suspect — decide by hand.")
        return 0

    if a.report or a.dry_run or not a.apply:
        print(f"  {len(out)} frame(s) would be rejected and {len(back)} restored "
              f"(nothing moved; pass --apply)")
        return 0

    if out:
        held.mkdir(parents=True, exist_ok=True)
        for n in out:
            os.replace(live[n], held / n)       # replaces a held copy if any
        print(f"  moved {len(out)} frame(s) to {held}")
    for n in back:
        # A discarded sub's only copy is the held one (consolidate_discards.py
        # removes the archive's), so a sub that passes again goes back into
        # the archive as well as into subs/.
        obj = n.split("_")[1] if n.count("_") >= 2 else ""
        homes = [Path(d) for d in a.ref_dir if Path(d).name == f"{obj}_sub"] or                 [Path(d) for d in a.ref_dir]
        if homes and not (homes[0] / n).exists():
            shutil.copy2(kept[n], homes[0] / n)
        os.replace(kept[n], a.subs_dir / n)
    if back:
        print(f"  restored {len(back)} frame(s) that now pass")
    for n in stale:
        kept[n].unlink()
    if stale:
        print(f"  dropped {len(stale)} held duplicate(s) of frames that pass")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
