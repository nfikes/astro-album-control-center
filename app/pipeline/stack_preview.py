#!/usr/bin/env python3
"""Ship an autostretched JPG of the STACK ITSELF — the honest "before".

Why this exists
---------------
The compare slider pairs a conditioned render against a raw stack. Until
2026-08-18 the raw member was whatever the Seestar had written for that
target on that date, and that was fine while the two came from the same
frames.

It stopped being fine when targets began to be conditioned from several
nights stacked together. NGC 6791's conditioned render is built from 21
exposures across two nights; the Seestar stack it was paired against is
tonight's 6. Two things went wrong at once:

  * **The slider lied.** It showed conditioning *plus* 3.5x more data and
    credited all of it to conditioning.
  * **It would not align.** `stack_auto.ssf` crops the master to
    1960x3640 out of the sensor's 2160x3840 and mirrors it, so our stack
    and the Seestar's do not share a frame. publish.py registers pair
    members with ORB and, for NGC 6791 and NGC 6866, could not solve a
    transform at all — the "before" then shipped at its native width
    against a narrower "after", which is the visible misalignment.

Exporting the before from OUR master fixes both. It is the same frames,
the same crop, the same orientation — so the comparison isolates
conditioning, and alignment is exact by construction rather than
estimated by feature matching.

The stretch
-----------
`autostretch -linked -2.8 0.25` — Siril's own screen-transfer default,
and deliberately NOT the preset chains' values (`-1.0 0.10` for galaxy,
`-2.5 0.03` for cluster). Those clamp the background low because a lot
more stretching follows them. Here nothing follows, so the image has to
be viewable on its own, which is exactly the job the Seestar's JPG was
doing before.

Linked so the channels keep their relative scaling: an unlinked stretch
neutralises colour as a side effect, which would be a conditioning step
smuggled into the "before".

Usage:
    python siril/stack_preview.py ngc6791            # ship for one target
    python siril/stack_preview.py ngc6791 --date 2026-08-18
    python siril/stack_preview.py --all ngc188 ngc6791 ngc6866 ngc7261
"""
from __future__ import annotations
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))   # for astap_presolve
from config import SIRIL_CLI

SHADOW_CLIP_MAD = -2.8
# 0.15, not Siril's usual 0.25. This image fills the album's "raw stack" role
# beside the Seestar's own JPGs, and those land near 0.15 (measured: NGC 891
# 0.152, NGC 663 0.150). The sky dome normalises every frame to DOME_SKY so it
# cannot tell the difference, but the card and the compare slider show photos/
# directly — at 0.25 these four targets read as visibly brighter than every
# other stack in the album for no reason a viewer could infer.
TARGET_BACKGROUND = 0.15
JPG_QUALITY = 95

# Rig constants, matching siril/presets/run_galaxy_protected.py and
# siril/build_showcase.py. The S30 Pro reports 2.9 um pixels at 160 mm, which
# is the IMX662. If the rig changes these move in all three places.
FOCAL_MM = 160
PIXEL_UM = 2.9
import osc_sensor as _osc   # SPCC sensor read from the data (12-07; was "Sony IMX662", the plain S30's)

SSF = """requires 1.4.0
setext fits
load {master}
platesolve {ra} {dec} -focal={focal} -pixelsize={pix}
spcc_list oscsensor
spcc_list oscfilter
spcc "-oscsensor={sensor}" "-oscfilter={filt}"
autostretch -linked {mad} {bg}
savejpg {out} {q}
close
"""


def spcc_filter(master: Path) -> str:
    """SPCC filter from the master's TRUE filter.

    Never from one frame's copied FILTER keyword.  Siril copies that keyword
    from whichever frame it used for the header, so a mixed master can say
    IRCUT over 777 LP subs (NGC 6871, 2026-12-01).  The stack's own manifest
    holds the frames it actually stacked, and their majority is the truth;
    a per-filter cache master carries its deliberately written FILTER.
    """
    try:
        import sub_filter
        filt = sub_filter.stacked_filter(master)
        if filt == "LP":
            return "ZWO Seestar LP"
        if filt == "IRCUT":
            return "UV/IR Block"
        print(f"    (FILTER unknown for {Path(master).name}; assuming UV/IR Block)")
    except Exception as e:
        print(f"    (could not read FILTER: {e}; assuming UV/IR Block)")
    return "UV/IR Block"


def ship_stack_preview(target_id: str, obj_name: str, ra: str, dec: str,
                       date: str | None = None,
                       dst: Path | None = None,
                       quality: int = JPG_QUALITY) -> Path:
    """Colour-calibrate and autostretch the master, then ship it into photos/.

    SPCC is not optional here, and the first version of this script omitted
    it. `autostretch -linked` preserves channel ratios by design, so a linear
    master keeps the full light-pollution cast: measured on the published sky
    dome, the four frames exported without SPCC averaged R/B 2.48 against
    1.01 for every other stack, with NGC 188 at 6.74. The dome subtracts a
    LUMINANCE surface from all three channels equally, so a colour cast
    survives flattening and clipping exaggerates it — those frames read as
    red patches on the sphere.
    """
    tdir = ROOT / "siril" / target_id
    master = tdir / "output" / f"{target_id}_master.fits"
    if not master.exists():
        raise SystemExit(f"no master for {target_id}: {master}\n"
                         f"Run siril/pipelines.py {target_id} first.")

    # Same pre-solve as the conditioning chain, for the same reason: this
    # script's `platesolve` goes through tapvizier.u-strasbg.fr, which
    # returned 403 for every catalogue on 2026-09-04.  A failed solve here is
    # fatal by design — SPCC cannot run without it and an uncalibrated
    # preview ships as a red patch on the dome — so removing the network
    # dependency is worth the third of a second it costs.
    from astap_presolve import presolve as _astap_presolve
    _astap_presolve(master, ra, dec)

    filt = spcc_filter(master)
    out_stem = tdir / "output" / f"{target_id}_stackpreview"
    ssf = tdir / "stack_preview.ssf"
    ssf.write_text(SSF.format(master=master.resolve(), ra=ra, dec=dec,
                              focal=FOCAL_MM, pix=PIXEL_UM, sensor=_osc.for_target(target_id, master)[0],
                              filt=filt, mad=SHADOW_CLIP_MAD,
                              bg=TARGET_BACKGROUND, out=out_stem.resolve(),
                              q=quality), encoding="utf-8")

    print(f"→ {target_id}: SPCC ({filt}) + autostretch "
          f"{SHADOW_CLIP_MAD} {TARGET_BACKGROUND} → jpg")
    r = subprocess.run([str(SIRIL_CLI), "-s", str(ssf)],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=900)
    produced = out_stem.with_suffix(".jpg")
    if r.returncode != 0 or not produced.exists():
        sys.stderr.write(r.stdout[-2500:] + "\n" + r.stderr[-2500:] + "\n")
        # Deliberately fatal rather than falling back to an uncalibrated
        # stretch. The fallback is exactly the bug this replaced, and it
        # fails silently — a red frame on the dome that nothing reports.
        raise SystemExit(
            f"siril failed for {target_id} (rc={r.returncode}). SPCC needs a "
            f"plate solve; if this target is in the known-unsolvable set it "
            f"cannot get a calibrated preview and should keep the Seestar's "
            f"own stack instead.")

    if dst is not None:
        # Caller resolved the exact slot this preview has to occupy to become
        # a compare-slider "before" (see pipelines._preview_dst). Trust it —
        # a declared pair in photo_options.json names a fixed raw path that is
        # routinely dated differently from the render, so re-deriving a date
        # here would miss it.
        dst = Path(dst)
    elif date is None:
        # NEVER fall straight through to the clock. publish.py buckets a
        # compare pair by date (publish.py:379), so this preview only becomes
        # the slider's "before" if it carries the SAME date as the conditioned
        # render it belongs to. Conditioning that finishes after midnight —
        # routine, the session itself crosses midnight — makes the clock give
        # the wrong answer, and the failure is silent: the pair still renders,
        # just against the Seestar's single-night JPG instead of ours.
        # Prefer the render on disk; fall back to the clock only with a shout.
        cand = sorted((ROOT / "photos").glob(f"{obj_name}_*_conditioned.jpg"))
        if cand:
            date = cand[-1].stem.split("_")[-2]
            print(f"  date {date} taken from {cand[-1].name}")
        else:
            date = time.strftime("%Y-%m-%d")
            print(f"  ! no conditioned render for {obj_name!r} to date against; "
                  f"using the clock ({date}). If a render ships later with a "
                  f"different date, this preview will NOT pair with it.")
    if dst is None:
        dst = ROOT / "photos" / f"{obj_name}_{date}.jpg"
    existed = dst.exists()
    shutil.copy2(produced, dst)
    verb = "replaced" if existed else "shipped"
    print(f"  {verb}: {dst.name}")
    _apply_photo_crop(dst)
    return dst


def _apply_photo_crop(dst: Path) -> None:
    """The Raw pipeline's raw is cropped exactly like its photo (data/crops.json[raw name], written by Ship).
    HERE, not in the caller: every route that exports a raw -- Ship, and fix_pairs re-pairing a slider -- comes
    through this function, and on 2026-12-04 fix_pairs re-exported NGC 6811's raw full frame beside its cropped
    photo, which cost the photo its before/after slider."""
    import json
    try:
        c = json.loads((ROOT / "data" / "crops.json").read_text(encoding="utf-8")).get(dst.name) or {}
    except (OSError, ValueError):
        return
    if not c.get("crop"):
        return
    from PIL import Image, JpegImagePlugin
    im = Image.open(dst)
    W, H = (c.get("of") or im.size)[:2]
    if im.size != (W, H):
        return                                                  # not the master's grid: leave it alone
    kw = dict(qtables=im.quantization, subsampling=JpegImagePlugin.get_sampling(im))
    im.crop((c["left"], c["top"], c["left"] + c["width"], c["top"] + c["height"])).save(dst, "JPEG", **kw)
    print(f"  cropped like its photo: {c['width']} x {c['height']}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("targets", nargs="+", help="target id(s) from pipelines.TARGETS")
    ap.add_argument("--date", default=None,
                    help="date stamp for the shipped file (default: the date of this target's conditioned render, else today)")
    ap.add_argument("--all", action="store_true",
                    help="accepted for symmetry; targets are always explicit")
    a = ap.parse_args()

    from siril.pipelines import TARGETS
    for tid in a.targets:
        if tid not in TARGETS:
            raise SystemExit(f"unknown target {tid!r}; known: {sorted(TARGETS)}")
        t = TARGETS[tid]
        ship_stack_preview(tid, t.ship_stem or t.obj_name, t.ra, t.dec, a.date)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
