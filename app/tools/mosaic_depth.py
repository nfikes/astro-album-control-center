#!/usr/bin/env python3
"""How deep a MOSAIC is, everywhere — not how many subs went into it.

Why this exists
---------------
A mosaic's integration time is the one number in this album that a sum gets
wrong. NGC 6604's master records 952 exposures of 20 s, and quoting their
total — 5.3 hours — describes a photograph that does not exist. The
telescope PANNED while shooting them. No pixel of the published frame
received 5.3 hours; the deepest point got 4.2, the middle got 3.1, and the
thinnest corner got 33 minutes.

    "NGC6604 should have a measurement of how many full bins of frames
    cover the mosaic. Then you can calculate off that the closest
    integration time per full frame."

So this measures COVERAGE, which is the only thing that answers it. Each sub
is a real rectangle on the sky — the Seestar is alt-az, so the rectangle is
turned by the parallactic angle, which tools/footprint.py derives from the
header without needing a plate solve. The published frame is sampled on a
grid, and every sample point is asked how many subs contain it.

Two numbers come out, and the distance between them is the point:

    full bins       the coverage 95% of the picture reaches or exceeds.
                    This is "how many complete layers of frames cover the
                    mosaic" — the light EVERY part of the picture got.
    total exposure  the sum of every sub, which is what a naive count
                    prints and what no pixel actually received.

Four corrections this tool needed, every one found by checking it against
the pipeline rather than trusting what it printed
------------------------------------------------------------------------
1. It sampled the bounding box of every sub's footprint. For NGC 6604 that
   is 50 square degrees, while the published frame is 1.99 x 3.70 — one
   frame's field. A ragged fringe was setting the depth for a centre covered
   500 deep. The canvas is now the published photograph's own plate solve.

2. It measured EVERY sub in the stash folder. NGC 6604's folder holds 1,499,
   and the master was built from 952: this target is conditioned from the
   telescope's own stacks (`master_from` / `master_merge`), and two whole
   nights of IRCUT plus 201 cloudy frames never reached it. Measuring the
   folder answered a question nobody asked and read 12% deep. The
   contributing set is now derived from the target's own merge sources.

3. It measured the TARGET, and wrote the answer to one path. A target ships
   several photographs of the same sky — our render of the master, its
   unconditioned preview, and the telescope's own export from each night —
   with different canvases and different frames behind them. Measuring one
   left the album printing 1.43 h and 5.29 h for the same stack. The unit
   is a published FRAME.

4. Blank sky is not a depth of zero. Taking the percentile over the whole
   canvas wrote 0.00 h for M 24, whose 8-tile sheet is 22% corners the
   telescope never pointed at, and that figure would have told the album
   the photograph has no exposure behind it. The statistic describes the
   part of the frame that has a picture on it; how much does not is
   reported beside it.

Every figure is reconciled against what the picture itself claims — the
master's STACKCNT, or the count in the telescope's own filename — and
nothing is written for a set that does not match. A depth nobody can check
is worse than the naive sum, which at least declares what it is.

Why 95% and not the strict minimum: a mosaic's edge is ragged by
construction, and a handful of points in the outermost fringe would
otherwise set the figure for the whole picture. The strict minimum is
printed beside it so the choice is visible rather than hidden.

Where this is NOT the whole answer: on a wide multi-tile sheet the 95%
figure lands on the seams between tiles and can differ from the median by
3x (M 24: 1.3 min against 4.2). Both are printed. Which one an album should
quote there is an editorial call, so those targets are measured and
reported but not written without being asked for.

Usage:
  python tools/mosaic_depth.py                    # every mosaic frame
  python tools/mosaic_depth.py ngc6604
  python tools/mosaic_depth.py ngc6604 --write    # record for frame_depth
  python tools/mosaic_depth.py --json
  python tools/mosaic_depth.py --grid 320         # finer sampling
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "pipeline"))
STASH = ROOT / "seestar_stash"
CACHE = ROOT / "data" / "mosaic_footprints.json"

EXP_RE = re.compile(r"_(\d+(?:\.\d+)?)s_")
# Stacked_362_mosaic_NGC 6604_20.0s_LP_20260914-000811.fit
STACK_RE = re.compile(
    r"^(?:Enhanced_)?Stacked_(\d+)_(.+)_(\d{8}-\d{6})\.(?:fits?|jpg)$")
# Light_mosaic_NGC 6604_20.0s_LP_20260914-000313.fit
SUB_RE = re.compile(r"^Light_(.+)_(\d{8}-\d{6})\.fits?$")

# What fraction of the picture has to reach a depth for it to count as the
# picture's depth. See the note above.
COVERED_FRACTION = 0.95


def exposure_of(name: str, default: float = 10.0) -> float:
    m = EXP_RE.search(name)
    return float(m.group(1)) if m else default


def load_cache() -> dict:
    try:
        return json.loads(CACHE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


# ── which subs actually built the master ──────────────────────────────

def sub_folders(t) -> list[Path]:
    names = [t.usb_folder] + list(getattr(t, "also_folders", ()) or ())
    return [STASH / n for n in names if (STASH / n).is_dir()]


def subs_behind_stack(stack_name: str, folders: list[Path]) -> list[Path]:
    """The exposures the telescope averaged into one of its own stacks.

    A Seestar stack is named for the number of frames in it and the moment
    it was written, and its subs share the rest of the name exactly:

        Stacked_362_mosaic_NGC 6604_20.0s_LP_20260914-000811.fit
        Light_______mosaic_NGC 6604_20.0s_LP_20260914-000313.fit

    So the frames behind it are the LAST N of that same tail written at or
    before that moment. This is what lets the three merged stacks be told
    apart when two of them were shot on the same night: 09-14's 359 LP subs
    are 15 belonging to the stack written at 00:08 and 344 to the one
    written at 23:56.
    """
    m = STACK_RE.match(Path(stack_name).name)
    if not m:
        return []
    n, tail, ts = int(m.group(1)), m.group(2), m.group(3)
    cands = []
    for d in folders:
        for f in d.glob("*.fit"):
            sm = SUB_RE.match(f.name)
            if sm and sm.group(1) == tail and sm.group(2) <= ts:
                cands.append((sm.group(2), f))
    cands.sort()
    return [f for _, f in cands[-n:]]


def contributing_subs(t) -> tuple[list[Path], list[str]]:
    """Every exposure that reached this target's master, and how we know.

    For a target conditioned from the telescope's own stacks this walks the
    same sources the pipeline walks. For an ordinary one it is the folder.
    """
    folders = sub_folders(t)
    notes, out = [], []
    if not getattr(t, "master_from", ""):
        for d in folders:
            out += sorted(d.glob("*.fit"))
        notes.append(f"every sub in {', '.join(d.name for d in folders)}")
        return out, notes

    for src in (t.master_from,) + tuple(getattr(t, "master_merge", ()) or ()):
        got = subs_behind_stack(src, folders)
        out += got
        notes.append(f"{len(got):>4} behind {Path(src).name}")
    for spec in tuple(getattr(t, "master_merge_subs", ()) or ()):
        try:
            import pipelines
            got, note = pipelines._clean_subs_for(spec)
        except Exception as e:                       # the cloud check needs
            got, note = [], f"{spec}: {e}"           # every sub present
        out += list(got)
        notes.append(f"{len(got):>4} from {note}")
    return out, notes


def stash_mosaic_stacks() -> dict[str, str]:
    """fingerprint -> the Seestar mosaic stack a published JPEG is a copy of.

    The album ships the telescope's own exports under album names, so
    `NGC 6604_2026-09-14.jpg` carries no hint of the 344 frames behind it.
    frame_depth.py already identifies them this way (size + first 256 KB);
    the same fingerprint gives back the ORIGINAL NAME, and that name is what
    says which subs went in.
    """
    import frame_depth as FD
    idx = {}
    if not STASH.exists():
        return idx
    for f in STASH.rglob("*.jpg"):
        if "mosaic" not in f.name or not STACK_RE.match(f.name):
            continue
        try:
            idx[FD.fingerprint(f)] = f.name
        except OSError:
            continue
    return idx


def published_frames(t, stacks: dict[str, str]) -> list[dict]:
    """Every published photograph of this target whose depth is a sum.

    Two kinds, and they are measured differently because they ARE different
    pictures:

      * the conditioned render and its `_raw` preview. Both are the master,
        so both take the master's contributing subs, on the master's own
        canvas. Measuring one and not the other would have the album print
        1.43 h and 5.29 h for the same stack.
      * a Seestar mosaic export shipped under an album name. Its own
        filename names the frames behind it, and it has its OWN canvas —
        the telescope's mosaic sheet, not our crop of it.
    """
    import frame_depth as FD
    try:
        cache = json.loads((ROOT / "data" / "astap_cache.json")
                           .read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []

    want = t.obj_name.lower().replace(" ", "")
    folders = sub_folders(t)
    master_subs, master_notes = contributing_subs(t)
    stackcnt, _ = master_count(t)
    out = []

    for rel, rec in sorted(cache.items()):
        name = Path(rel).name
        if not name.lower().replace(" ", "").startswith(want + "_"):
            continue
        r = rec.get("result") or {}
        size = r.get("image_size") or [0, 0]
        scale = r.get("scale_arcsec_per_pixel") or 0
        if not (r.get("solved") and size[0] and size[1] and scale):
            continue
        canvas = {"path": rel, "ra": r["crval"][0], "dec": r["crval"][1],
                  "w": size[0] * scale / 3600.0,
                  "h": size[1] * scale / 3600.0,
                  "rot": r.get("rotation_deg", 0.0)}

        stem = Path(rel).stem
        if stem.endswith(("_conditioned", "_raw")):
            if not getattr(t, "master_from", ""):
                continue                  # not a mosaic master; sums are fine
            out.append({"path": rel, "canvas": canvas, "subs": master_subs,
                        "notes": list(master_notes), "expect": stackcnt,
                        "kind": "our render of the mosaic master"})
            continue

        # A shipped copy of one of the telescope's own mosaic stacks.
        f = ROOT / rel
        if not f.exists():
            continue
        try:
            orig = stacks.get(FD.fingerprint(f))
        except OSError:
            orig = None
        if not orig:
            continue
        m = STACK_RE.match(orig)
        subs = subs_behind_stack(orig, folders)
        out.append({"path": rel, "canvas": canvas, "subs": subs,
                    "notes": [f"{len(subs)} behind {orig}"],
                    "expect": int(m.group(1)) if m else 0,
                    "kind": "the telescope's own mosaic export"})
    return out


def master_count(t) -> tuple[int, float]:
    """What the master itself says went into it: frames, and seconds."""
    p = ROOT / "siril" / t.id / "output" / f"{t.id}_master.fits"
    if not p.exists():
        return 0, 0.0
    try:
        from astropy.io import fits
        h = fits.getheader(p)
        return int(h.get("STACKCNT") or 0), float(h.get("LIVETIME") or 0)
    except Exception:
        return 0, 0.0


# ── footprints and coverage ───────────────────────────────────────────

def frames_for(paths: list[Path], cache: dict, quiet: bool) -> tuple[list, int]:
    """Each sub's footprint: centre, half-extents in degrees, rotation.

    Cached by name and size, because reading a thousand FITS headers is a
    minute the second run should not spend.
    """
    from astropy.io import fits
    import footprint

    out, read = [], 0
    for f in paths:
        try:
            key = f"{f.name}|{f.stat().st_size}"
        except OSError:
            continue
        rec = cache.get(key)
        if rec is None:
            try:
                fr = footprint.header_frame(fits.getheader(f))
            except Exception:
                fr = None
            if fr is None:
                cache[key] = False        # remembered as unusable
                continue
            # The frame's SIZE is a property of the telescope, not of the
            # header: footprint.py carries the Seestar's pixel scale and
            # sensor. 2160 x 3840 at 3.662"/px is 2.20 x 3.91 degrees.
            rec = {
                "ra": float(fr["ra"]), "dec": float(fr["dec"]),
                "rot": float(fr.get("rot", 0.0) or 0.0),
                "w": footprint.SUB_W * footprint.PX_DEG,
                "h": footprint.SUB_H * footprint.PX_DEG,
                "exp": float(fr.get("exp") or exposure_of(f.name)),
            }
            cache[key] = rec
            read += 1
            if not quiet and read % 250 == 0:
                print(f"    read {read} header(s)…")
        if rec:
            out.append(rec)
    return out, read


def published_canvas(t) -> dict | None:
    """The rectangle the published photograph actually shows.

    Taken from the photograph's own plate solve, so it is the picture, not
    an assumption about the picture. The conditioned render is preferred:
    it is the one the depth figure is attached to.
    """
    try:
        cache = json.loads((ROOT / "data" / "astap_cache.json")
                           .read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    want = t.obj_name.lower().replace(" ", "")
    best = None
    for path, rec in cache.items():
        stem = Path(path).name.lower().replace(" ", "")
        if not stem.startswith(want + "_"):
            continue
        r = rec.get("result") or {}
        size, scale = r.get("image_size") or [0, 0], r.get("scale_arcsec_per_pixel") or 0
        if not (r.get("solved") and size[0] and size[1] and scale):
            continue
        cand = {"path": path, "ra": r["crval"][0], "dec": r["crval"][1],
                "w": size[0] * scale / 3600.0, "h": size[1] * scale / 3600.0,
                "rot": r.get("rotation_deg", 0.0),
                "rank": (2 if "conditioned" in path else 1, size[0] * size[1])}
        if best is None or cand["rank"] > best["rank"]:
            best = cand
    return best


def coverage_map(frames: list, grid: int, canvas: dict) -> list:
    """How many subs cover each sample point of the published frame."""
    if not frames or not canvas:
        return []
    cosd = max(math.cos(math.radians(canvas["dec"])), 1e-6)
    cx, cy = canvas["ra"] * cosd, canvas["dec"]
    ca = math.radians(canvas.get("rot", 0.0) or 0.0)

    counts = []
    for iy in range(grid):
        v = ((iy + 0.5) / grid - 0.5) * canvas["h"]
        for ix in range(grid):
            u = ((ix + 0.5) / grid - 0.5) * canvas["w"]
            # The sample point, in the sky's coordinates.
            px = cx + u * math.cos(ca) - v * math.sin(ca)
            py = cy + u * math.sin(ca) + v * math.cos(ca)
            n = 0
            for f in frames:
                dx, dy = px - f["ra"] * cosd, py - f["dec"]
                a = math.radians(f["rot"])
                fu = dx * math.cos(a) + dy * math.sin(a)
                fv = -dx * math.sin(a) + dy * math.cos(a)
                if abs(fu) <= f["w"] / 2 and abs(fv) <= f["h"] / 2:
                    n += 1
            counts.append(n)
    return counts


def mosaic_targets(want: str) -> list:
    import pipelines
    out = []
    for t in pipelines.TARGETS.values():
        folders = [t.usb_folder] + list(getattr(t, "also_folders", ()) or ())
        if not any("mosaic" in f for f in folders):
            continue
        if want and want.lower().replace(" ", "") not in (
                t.id + t.obj_name).lower().replace(" ", ""):
            continue
        out.append(t)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("target", nargs="?", default="")
    ap.add_argument("--grid", type=int, default=160,
                    help="samples per side of the picture (default 160)")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--write", action="store_true",
                    help="record the measurements in data/mosaic_depth.json")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    targets = mosaic_targets(a.target)
    if not targets:
        print("no mosaic target matched")
        return 2

    cache = load_cache()
    stacks = stash_mosaic_stacks()
    out = []
    for t in targets:
        if not a.quiet:
            print(f"\n{t.id} — {t.obj_name}")
        shots = published_frames(t, stacks)
        if not shots:
            print("  no published frame of this target is a mosaic sum")
            continue

        for shot in shots:
            frames, _ = frames_for(shot["subs"], cache, a.quiet)
            canvas = shot["canvas"]
            if not frames:
                print(f"  {Path(shot['path']).name}: no usable headers "
                      f"behind it")
                continue
            counts = sorted(coverage_map(frames, a.grid, canvas))
            if not counts or counts[-1] == 0:
                print(f"  {Path(shot['path']).name}: not covered by the "
                      f"frames behind it at all")
                continue

            # Blank sky is not a depth of zero. The telescope's own mosaic
            # sheet is a rectangle with unpointed corners — M 24's is 4.4 x
            # 7.8 deg from 101 subs — and taking a percentile over the whole
            # rectangle reads the corners, not the photograph.
            covered = [c for c in counts if c > 0]
            empty = 1.0 - len(covered) / len(counts)
            n = len(covered)
            full = covered[int(n * (1 - COVERED_FRACTION))]
            exp = sum(f["exp"] for f in frames) / len(frames)
            total = sum(f["exp"] for f in frames)
            expect = shot.get("expect") or 0
            rec = {
                "id": t.id, "name": t.obj_name,
                "canvas": shot["path"], "kind": shot["kind"],
                "subs": len(frames), "expected": expect,
                "canvasDeg2": round(canvas["w"] * canvas["h"], 2),
                "exposureS": round(exp, 1),
                "fullBins": full,
                "fullCoverageS": round(full * exp, 1),
                "strictMinBins": covered[0],
                "medianBins": covered[n // 2],
                "maxBins": covered[-1],
                "emptyFraction": round(empty, 4),
                "totalExposureS": round(total, 1),
                "sources": shot["notes"],
                # Does the set we measured match what the picture itself
                # says went into it — the master's STACKCNT, or the count
                # in the telescope's own filename? Only a reconciled
                # measurement may be written: a depth nobody can check is
                # worse than the naive sum, because the sum at least
                # declares what it is.
                "reconciled": bool(expect) and abs(expect - len(frames)) <= 1,
            }
            out.append(rec)
            if a.json:
                continue

            print(f"\n  {Path(shot['path']).name}  ({shot['kind']})")
            for note in shot["notes"]:
                print(f"      {note}")
            if not rec["reconciled"]:
                print(f"    ! it says {expect} frames, this found "
                      f"{len(frames)} — the set is a GUESS and nothing "
                      f"will be written for it")
            print(f"    canvas {canvas['w']:.2f} x {canvas['h']:.2f} deg"
                  + (f", {empty:.0%} of it never pointed at" if empty > 0.005
                     else "") + f"; layers {rec['strictMinBins']} thinnest / "
                  f"{rec['medianBins']} median / {rec['maxBins']} deepest")
            print(f"    FULL BINS {full} -> {rec['fullCoverageS'] / 60:.1f} "
                  f"min ({rec['fullCoverageS'] / 3600:.2f} h), against a sum "
                  f"of {total / 3600:.2f} h")

    CACHE.write_text(json.dumps(cache, indent=0), encoding="utf-8")

    if a.write:
        write_depths(out)
    if a.json:
        print(json.dumps(out, indent=1))
    return 0


def write_depths(recs: list) -> None:
    """Record the measurement where frame_depth.py will read it.

    NOT into data/frame_depth.json. That file is rebuilt from scratch by
    tools/frame_depth.py on every Categorize press, so a depth written
    there directly survives until the next night and then silently reverts
    to the naive sum — which is the worst of both, because the album would
    have shown two different numbers for the same photograph with nothing
    recording why.

    So the measurement is an INPUT. frame_depth keeps its job of building
    the depths; this gives it the one fact it cannot derive from a header.
    """
    from jsonfile import edit
    path = ROOT / "data" / "mosaic_depth.json"
    if not path.exists():
        path.write_text("{}\n", encoding="utf-8")

    def apply(d):
        for r in recs:
            if not r.get("reconciled"):
                print(f"  refusing {Path(r['canvas']).name}: measured "
                      f"{r['subs']} frames, it says {r['expected']}. Nothing "
                      f"is written for a set that cannot be checked.")
                continue
            d[r["canvas"]] = {
                "subs": r["fullBins"],
                "subsTaken": r["subs"],
                "kind": r["kind"],
                "exposure_s": r["exposureS"],
                "integration_s": r["fullCoverageS"],
                "sumOfSubsS": r["totalExposureS"],
                "medianS": round(r["medianBins"] * r["exposureS"], 1),
                "deepestS": round(r["maxBins"] * r["exposureS"], 1),
                "thinnestS": round(r["strictMinBins"] * r["exposureS"], 1),
                "canvasDeg2": r["canvasDeg2"],
                "emptyFraction": r.get("emptyFraction", 0),
                "why": (
                    f"The telescope panned while shooting this. Its "
                    f"{r['subs']} exposures sum to "
                    f"{r['totalExposureS'] / 3600:.2f} h, but no pixel "
                    f"received that. Measured over the published frame, "
                    f"{COVERED_FRACTION:.0%} of the picture reaches "
                    f"{r['fullBins']} layers, the middle reaches "
                    f"{r['medianBins']} and the deepest point "
                    f"{r['maxBins']}. The depth quoted is the light EVERY "
                    f"part of the picture got"
                    + (f"; {r['emptyFraction']:.0%} of this frame is sheet "
                       f"the telescope never pointed at, and is not counted."
                       if r.get("emptyFraction", 0) > 0.005 else ".")),
            }
            print(f"  {r['canvas']}: {r['fullCoverageS'] / 3600:.2f} h "
                  f"(the sum of its subs is "
                  f"{r['totalExposureS'] / 3600:.2f} h)")

    edit(path, apply)


if __name__ == "__main__":
    raise SystemExit(main())
