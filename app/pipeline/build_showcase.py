#!/usr/bin/env python3
"""Integration-time showcase — the same target at increasing exposure.

The point is to show what integration buys. Until 2026-08-29 that was read as
"do not condition at all", and the rungs shipped as bare stretched stacks.
That was half right. The danger is real but it lives in TWO knobs, not in the
whole chain:

  --target-noise    an ABSOLUTE post-stretch noise target, so the uniform
                    finisher smooths a shallow stack harder to reach it and
                    the rungs converge
  --graxpert-denoise
                    an adaptive AI denoiser, which hits the noisiest rung
                    hardest. At the album's 0.40 the 1-minute M 8 rung came
                    back with its sky noise COLLAPSED — qc_report could not
                    compute H1 at all. That is the "blurry rather than noisy"
                    failure, and it is what the old docstring was describing.

Pin those two (`--finish minimal`, `--graxpert-denoise 0`) and the rest of the
chain is not merely safe, it is the point. Measured on M 8, 1 -> 120 min:

  unconditioned   subject lift H2  0.171 -> 0.200   (1.17x — invisible)
  conditioned     subject lift H2  0.208 -> 0.519   (2.5x, monotonic)

What a viewer reads as "better" is the subject standing off the sky, not the
sky's sigma, and unconditioned rungs barely move it. So rungs are CONDITIONED
by default now; `--raw-rungs` restores the old behaviour.

So each milestone gets:
  * the same subs, taken in capture order — what you would have had if you
    had packed up after N minutes, not the best N minutes cherry-picked
  * the same stack recipe, dark-calibrated, pinned to the same registration
    reference so every step lands on one pixel grid
  * ONE fixed tone curve, solved once against the deepest stack and frozen
  * each step's own sky neutralised — per step, not frozen, because Siril
    normalises per channel per sequence so the stacks do not share a colour
    balance to begin with. That is a nuisance correction, the colour
    counterpart of the photometric level match
  * ONE colour calibration, solved by PCC against the deepest stack and
    frozen, applied identically to every step

and then the class preset's conditioning, identical at every rung — stretch,
tone, star handling, colour, saturation, chroma smoothing — with the noise
balance and the AI denoiser switched OFF. Nothing in the chain is allowed to
measure a rung and compensate for it, so the only variable is still photons.
`--raw-rungs` skips conditioning entirely and restores the frozen-curve
render described above.

On the colour calibration: sky neutralisation alone left the object green,
and it is worth being precise about why. Making the sky grey with per-channel
GAINS forces gain_c ∝ 1/sky_c, and the sky is skyglow and light pollution —
a different spectrum from the object. Get the sky right that way and the
object is wrong by the ratio between the two spectra, which on this sensor
lands green. PCC solves offset AND gain from star photometry against a
catalogue, so it fixes the object rather than the background. Running it once
on the deepest stack and freezing the result keeps the comparison controlled:
every step gets the same numbers, so photons remain the only variable.

Milestones are labelled with the integration the stack actually ACHIEVED
(LIVETIME from the stacked header), not the figure that was requested —
frames are rejected during registration, so asking for 30 minutes does not
give you 30 minutes.

Usage:
  python pipeline/build_showcase.py m31
  python pipeline/build_showcase.py m31 --dry-run
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))   # config, solve_missing
from config import SIRIL_CLI                              # noqa: E402

sys.path.insert(0, str(ROOT / "pipeline"))
import pipelines as P                                     # noqa: E402

# The ladder from the feature request. Anything above the target's available
# integration is simply not built.
LADDER_MIN = [1, 10, 30, 60, 120, 300, 600, 3000, 6000]
STAMP = re.compile(r"_([\d.]+)s_\w+_(\d{8})-(\d{6})\.fit$")
SKY_TARGET = 0.06          # where the deepest stack's sky is placed
OUT_SUBDIR = "Showcase"
DEG = math.pi / 180


def subs_in_capture_order(subs_dir: Path) -> list[tuple[float, float, Path]]:
    """[(exposure_s, sort_key, path)] sorted by capture time."""
    out = []
    for f in subs_dir.glob("*.fit"):
        m = STAMP.search(f.name)
        if not m:
            continue
        out.append((float(m.group(1)), float(m.group(2) + m.group(3)), f))
    out.sort(key=lambda r: r[1])
    return out


def select(subs: list, minutes: float) -> list[Path]:
    """First N subs whose exposures sum to `minutes`."""
    want = minutes * 60.0
    got, picked = 0.0, []
    for exp, _key, path in subs:
        if got >= want:
            break
        picked.append(path)
        got += exp
    return picked


def _selection_path(work: Path, minutes: int) -> Path:
    return work / f"master_{minutes}min.subs.json"


def _write_selection(work: Path, minutes: int, picked: list[Path]) -> None:
    """Record exactly which frames a rung was stacked from, so the next run can
    tell whether it still stands."""
    _selection_path(work, minutes).write_text(
        json.dumps({"subs": [p.name for p in picked]}, indent=1),
        encoding="utf-8")


def _same_selection(work: Path, minutes: int, picked: list[Path]) -> bool:
    """Whether the stacked rung was built from exactly these frames.

    No record means no reuse: a rung stacked before this existed cannot prove
    what went into it.
    """
    try:
        rec = json.loads(_selection_path(work, minutes).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return rec.get("subs") == [p.name for p in picked]


def stack_subset(tid: str, picked: list[Path], work: Path) -> Path | None:
    """Stack exactly these subs, dark-calibrated, keeping every one of them.

    The main pipeline's `-filter-round=3k -filter-wfwhm=3k` is deliberately
    absent. Those thresholds are relative to each sequence's own
    distribution, so they reject a different FRACTION at every depth —
    measured on M 31: 7% of the 556-sub window, 3% of the 204, 1% of the
    114. A comparison whose rejection rate varies with the thing being
    compared is not a controlled comparison. Keeping every frame in the
    window is also the more honest reading of "what you would have had if
    you had stopped after N minutes".

    It also removes a hard failure: on the 54-sub window Siril's chosen
    registration reference was itself filtered out, and seqapplyreg aborted
    with "reference image is not included in the filtered list".

    `setref ... 1` pins every milestone to the SAME registration reference.
    Without it Siril picks its own per stack, so the milestones come out on
    different pixel grids — measured, up to 409 px of shift and 9 deg of
    rotation apart, which then has to be undone downstream and costs most
    of the frame to a common crop. The subsets are nested by construction
    (1 min is a prefix of 10 min is a prefix of 30 min...), so frame 1 is
    present in every one of them and is a legal reference for all.
    """
    sub_dir = work / "subs"
    if sub_dir.exists():
        shutil.rmtree(sub_dir)
    sub_dir.mkdir(parents=True)
    for i, f in enumerate(picked):
        # hardlink where possible: these sets overlap heavily and copying
        # every one of them again would cost gigabytes for no reason
        #
        # PREFIXED with the position in `picked`, because Siril's `convert`
        # walks the directory in ALPHABETICAL order and `setref ... 1` means
        # "whatever sorted first", not "the first one we chose". The Seestar
        # names subs `Light_M 8_10.0s_...` and `Light_M 8_20.0s_...`, so a
        # mixed-exposure re-shoot sorts the OLD night first however the
        # caller ordered it. On M 8 that put the 189 min rung on the
        # 2026-08-20 frame while every shallower rung sat on 08-28 — and an
        # alt-az mount rotates the field between nights, so the rungs came
        # out 26.1 deg apart and the warp left black wedges across half of
        # each shallow frame. The fixed 12 px trim cannot cut that.
        dst = sub_dir / f"{i:05d}_{f.name}"
        try:
            import os
            os.link(f, dst)
        except OSError:
            shutil.copy2(f, dst)

    clean = work / "work_clean"
    if clean.exists():
        shutil.rmtree(clean)
    clean.mkdir(parents=True)
    master = work / f"{tid}_master.fits"
    dark = ROOT / "siril" / "calibration" / "master_dark_10s.fits"
    cal = (f"calibrate {tid} -dark={dark.resolve()} -cc=dark -cfa -debayer\n"
           if dark.exists() else "")
    seq = f"pp_{tid}" if dark.exists() else tid
    ssf = work / "stack.ssf"
    ssf.write_text(f"""requires 1.4.0
setext fits
cd "{sub_dir.resolve()}"
convert {tid} -out={clean.resolve()} -fitseq
cd "{clean.resolve()}"
{cal}setref {seq} 1
register {seq}
stack r_{seq} rej w 3 3 -norm=addscale -output_norm -weight=wfwhm -32b -out={tid}_master
load {tid}_master
mirrorx
crop 100 100 1960 3640
save {master.with_suffix('').resolve()}
close
""", encoding="utf-8")
    r = subprocess.run([SIRIL_CLI, "-d", str(work.resolve()),
                        "-s", str(ssf.resolve())],
                       capture_output=True, text=True, timeout=7200,
                       encoding="utf-8", errors="replace")
    if not master.exists():
        tail = (r.stdout or "")[-700:] + (r.stderr or "")[-400:]
        print(f"    ! stack produced nothing\n{tail}")
        # Hand back the working sequence before returning.
        #
        # A failed deep stack leaves the whole drizzled sequence behind —
        # 198 GB for ngc6605's 1,829 subs, measured 2026-09-10. Since disk
        # is the usual reason a deep rung fails in the first place, keeping
        # that debris guarantees the retry fails too, and for MORE space
        # than the first attempt. It took three runs to notice: 197 GiB
        # free, then 100.9, then 97.4, each time "needing 169.6".
        #
        # Only on failure. A successful stack's work_clean is left for the
        # next milestone to reuse.
        try:
            if clean.exists():
                freed = sum(f.stat().st_size for f in clean.rglob("*")
                            if f.is_file())
                shutil.rmtree(clean, ignore_errors=True)
                print(f"    (released {freed/1e9:.0f} GB of working sequence)")
        except OSError:
            pass
        return None
    return master


def load_rgb(p: Path) -> np.ndarray:
    d = fits.getdata(str(p)).astype(np.float32)
    if d.ndim == 3:
        d = np.moveaxis(d, 0, -1)[..., ::-1]
    else:
        d = np.dstack([d] * 3)
    if d.max() > 5:
        d /= 65535.0
    return np.clip(d[::-1], 0, 1)


def mtf(x, lo, m):
    y = np.clip((x - lo) / max(1.0 - lo, 1e-9), 0, 1)
    return y if abs(m - 0.5) < 1e-9 else ((m - 1) * y) / ((2 * m - 1) * y - m)


def derive_curve(ref: np.ndarray, colour: dict | None = None) -> dict:
    """Solve white balance + tone curve ONCE, against the deepest stack.

    Everything downstream reuses these numbers verbatim. This is the whole
    reason the showcase works: an adaptive curve re-solved per milestone
    would hide the very difference being shown (PIPELINE_PRINCIPLES
    principle 2 — an adaptive stretch cancels whatever came before it).
    """
    lo_pct = np.percentile(ref.reshape(-1, 3), 40, axis=0)
    ref_sky = np.array([np.median(ref[..., c][ref[..., c] <= lo_pct[c]])
                        for c in range(3)])
    gains = float(ref_sky.mean()) / np.maximum(ref_sky, 1e-9)

    bal = apply_colour(np.clip(ref * gains, 0, 1), colour)
    L = bal.mean(axis=2)
    sky = float(np.median(L[L <= np.percentile(L, 40)]))
    mad = 1.4826 * float(np.median(np.abs(L - np.median(L))))
    black = max(0.0, sky - 2.8 * mad)
    # midtone that lands the reference sky on SKY_TARGET
    lo_m, hi_m = 1e-4, 0.9999
    for _ in range(60):
        mid = 0.5 * (lo_m + hi_m)
        if float(mtf(np.array([sky]), black, mid)[0]) < SKY_TARGET:
            hi_m = mid
        else:
            lo_m = mid
    return {"gains": gains.tolist(), "black": black,
            "midtone": 0.5 * (lo_m + hi_m), "ref_sky_linear": sky}


def anchors(im: np.ndarray) -> tuple[float, float]:
    """(sky, bright) in linear units — the two points a photometric match
    is pinned to. The bright anchor rejects stars, so it tracks the
    object's own brightness rather than whichever star happened to be
    brightest (principle 14)."""
    L = im.mean(axis=2)
    sky = float(np.median(L[L <= np.percentile(L, 40)]))
    star = (L - cv2.GaussianBlur(L, (0, 0), 3)) > 0.004
    star = cv2.dilate(star.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    body = L[~star]
    bright = float(np.percentile(body, 99.9)) if body.size else float(np.percentile(L, 99.9))
    return sky, bright


def sky_gains(im: np.ndarray) -> np.ndarray:
    """Per-channel gains that put THIS frame's sky at neutral grey.

    Computed per step, not frozen from the reference. Siril normalises each
    stack against its own reference frame, and the colour balance that
    falls out is not the same from one sub-count to the next — measured,
    a single frozen set of gains left the 60-minute step visibly red while
    its neighbours were green. Equalising each step's own sky is the colour
    equivalent of the photometric level match below: it removes a stacking
    artifact so the only thing left varying is photons.

    This is the nuisance correction only. The colour CALIBRATION that makes
    the object the right colour is a separate, frozen transform solved once
    by PCC on the deepest stack — see pcc_colour_transform().
    """
    flat = im.reshape(-1, 3)
    lo = np.percentile(flat, 40, axis=0)
    sky = np.array([np.median(flat[:, c][flat[:, c] <= lo[c]]) for c in range(3)])
    g = float(sky.mean()) / np.maximum(sky, 1e-9)

    # Deliberately the SKY only, and deliberately per step.
    #
    # Two better-sounding alternatives were tried and are worse. Balancing
    # on stars as well neutralises the galaxy, but the faint steps have
    # fewer and noisier stars so each lands somewhere different and the
    # series drifts green-to-magenta. Freezing one balance from the deepest
    # stack is worse still: Siril normalises per channel per sequence, so
    # the stacks do not share a balance to begin with — measured, the frozen
    # set left the 60-minute sky at (0.103, 0.003, 0.048).
    #
    # Equalising each step's own sky is the colour counterpart of the
    # photometric level match: it removes a stacking artifact so the only
    # thing varying is photons. What it does NOT do is calibrate colour —
    # that is pcc_colour_transform(), which runs once and is frozen.
    return g


def pcc_colour_transform(master: Path, t, work: Path) -> dict | None:
    """One PCC solve on the deepest stack -> a frozen per-channel affine map.

    Returns {"a": [3], "b": [3]} taking the SKY-NEUTRALISED deepest stack to
    the PCC-calibrated one, or None if Siril would not solve it.

    Why an affine map and not gains. PCC does two things: it neutralises the
    background (a per-channel OFFSET) and white-balances from star photometry
    (a per-channel GAIN). sky_gains() can only do the first, and only with a
    gain, which is exactly why the object came out green. Fitting a*x+b per
    channel recovers both halves of what PCC did.

    Why it is fitted rather than read out of Siril. Siril reports its PCC
    coefficients against its own internal working state, not against the
    array this script loaded; fitting the two images it actually produced is
    the same answer without depending on that.

    Cached in the work directory: re-rendering must stay cheap, and this is
    the only step in the render path that costs a Siril launch.
    """
    cache = work / "pcc_transform.json"
    if cache.exists():
        try:
            tf = json.loads(cache.read_text(encoding="utf-8"))
            if "a" in tf and "b" in tf:
                print(f"colour calibration: reusing {cache.name} "
                      f"a={[round(x, 4) for x in tf['a']]} "
                      f"b={[round(x, 5) for x in tf['b']]}")
                return tf
        except Exception:
            pass

    out = work / "master_pcc.fits"
    if out.exists():
        out.unlink()
    ssf = work / "pcc.ssf"
    ssf.write_text(f"""requires 1.4.0
setext fits
cd "{work.resolve()}"
load {master.stem}
platesolve {t.ra} {t.dec} -focal=160 -pixelsize=2.9
pcc
save {out.with_suffix('').resolve()}
close
""", encoding="utf-8")
    r = subprocess.run([SIRIL_CLI, "-d", str(work.resolve()),
                        "-s", str(ssf.resolve())],
                       capture_output=True, text=True, timeout=1800,
                       encoding="utf-8", errors="replace")
    if not out.exists():
        tail = (r.stdout or "")[-700:] + (r.stderr or "")[-400:]
        print(f"  ! PCC would not solve — steps keep the sky-neutral colour"
              f"\n{tail}")
        return None

    raw = load_rgb(master)
    neutral = np.clip(raw * sky_gains(raw), 0, 1)
    cal = load_rgb(out)
    if cal.shape != neutral.shape:
        print(f"  ! PCC output is {cal.shape}, expected {neutral.shape}"
              f" — colour left uncalibrated")
        return None

    # Least squares per channel over the whole frame. Every pixel is a
    # legitimate sample here: the two images are the same photons, so the
    # relationship is exact up to the transform being recovered, and using
    # all of them makes the fit indifferent to which pixels are object.
    a, b = [], []
    for c in range(3):
        x = neutral[..., c].ravel()
        y = cal[..., c].ravel()
        A = np.vstack([x, np.ones_like(x)]).T
        sol, *_ = np.linalg.lstsq(A, y, rcond=None)
        a.append(float(sol[0]))
        b.append(float(sol[1]))
    resid = float(np.abs(apply_colour(neutral, {"a": a, "b": b}) - cal).mean())
    tf = {"a": a, "b": b, "fit_mean_abs_err": round(resid, 6),
          "solved_on": master.name}
    cache.write_text(json.dumps(tf, indent=1), encoding="utf-8")
    print(f"colour calibration: PCC on {master.name} -> "
          f"a={[round(x, 4) for x in a]} b={[round(x, 5) for x in b]} "
          f"(fit err {resid:.2e})")
    return tf


def apply_colour(im: np.ndarray, tf: dict | None) -> np.ndarray:
    """The frozen PCC map. Identical numbers for every milestone."""
    if not tf:
        return im
    return np.clip(im * np.asarray(tf["a"], np.float32)
                   + np.asarray(tf["b"], np.float32), 0, 1)


def render(master: Path, curve: dict, dst: Path,
           ref_anchors: tuple[float, float] | None = None,
           gains: np.ndarray | None = None,
           colour: dict | None = None) -> dict:
    # ONE white balance, solved on the deepest stack and frozen — the same
    # rule as the tone curve. Solving it per step was tried and is worse:
    # the faint steps have fewer and noisier stars to balance against, so
    # each landed on a different answer and the series drifted from green
    # at 1 minute to magenta at 60. A frozen balance can be slightly wrong,
    # but it is wrong identically everywhere, which is what a controlled
    # comparison needs.
    raw = load_rgb(master)
    im = np.clip(raw * (sky_gains(raw) if gains is None else gains), 0, 1)

    # Photometric match to the reference stack BEFORE the shared curve.
    #
    # Siril normalises each stack against its own reference frame, so the
    # output level depends on how many subs went in: measured on M 31 the
    # same frozen curve put the five milestones at sky 0.06 / 0.12 / 0.16 /
    # 0.21 / 0.29. Stepping through that shows brightness flicker, not
    # depth. An affine map pinned to (sky, object-brightness) removes a
    # stacking artifact — it is not conditioning, and it cannot hide noise,
    # because scaling signal scales its noise with it.
    if ref_anchors is not None:
        s, b = anchors(im)
        rs, rb = ref_anchors
        if abs(b - s) > 1e-9:
            a = (rb - rs) / (b - s)
            im = np.clip(a * im + (rs - a * s), 0, 1)

    # Colour LAST of the linear stages, and specifically after the level
    # match above. The frozen map is affine — it carries per-channel offsets
    # from PCC's background neutralisation — and an offset only means what
    # it meant on the stack it was fitted to. Applied before the level match,
    # each step met the same absolute offset at a different height, and the
    # series drifted red-to-neutral with depth: measured G/(R+B)/2 across the
    # ladder ran 0.554 / 0.875 / 0.738 / 0.832 / 0.944. Level-matching first
    # puts every step in the reference's units, where the offsets are valid,
    # and the drift is a stacking artifact rather than something to show.
    im = apply_colour(im, colour)

    out = mtf(im, curve["black"], curve["midtone"])
    out = np.clip(out, 0, 1)
    L = out.mean(axis=2)
    sky = float(np.median(L[L <= np.percentile(L, 40)]))
    hp = L - cv2.GaussianBlur(L, (0, 0), 6)
    noise = float(hp[L <= np.percentile(L, 60)].std())
    dst.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".jpg", (out[..., ::-1] * 255).astype(np.uint8),
                           [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        raise RuntimeError(f"encode failed for {dst}")
    buf.tofile(str(dst))
    return {"sky": round(sky, 5), "sky_noise": round(noise, 5)}


def largest_rect(mask: np.ndarray, step: int = 4) -> tuple[int, int, int, int]:
    """Largest all-true axis-aligned rectangle in `mask` -> (y0, y1, x0, x1).

    Standard largest-rectangle-in-histogram sweep. Worth doing properly:
    the obvious greedy alternative — walk in from the bounding box a row or
    column at a time — degenerates badly. On this data it returned a
    1904x23 sliver of a 1960x3640 frame, because it could only ever eat
    rows once the offending pixels were mid-edge.

    Searched on a decimated mask for speed, then scaled back; a few pixels
    of slack at the border costs nothing here.
    """
    m = mask[::step, ::step]
    h, w = m.shape
    heights = np.zeros(w, dtype=np.int64)
    best = (0, 0, 0, 0, 0)          # area, y0, y1, x0, x1
    for r in range(h):
        heights = np.where(m[r], heights + 1, 0)
        stack: list[int] = []        # indices of strictly increasing heights
        for c in range(w + 1):
            cur = int(heights[c]) if c < w else 0
            while stack and int(heights[stack[-1]]) > cur:
                ht = int(heights[stack.pop()])
                left = stack[-1] + 1 if stack else 0
                area = ht * (c - left)
                if area > best[0]:
                    best = (area, r - ht + 1, r, left, c - 1)
            stack.append(c)
    _, y0, y1, x0, x1 = best
    return (y0 * step, min(mask.shape[0] - 1, (y1 + 1) * step - 1),
            x0 * step, min(mask.shape[1] - 1, (x1 + 1) * step - 1))


def subject_centre(w_ref: dict, t, W: int, H: int) -> tuple[float, float]:
    """Where the target sits in the reference frame, in crop pixels."""
    rh, dd = t.ra.split(":"), t.dec.split(":")
    ra = math.radians((float(rh[0]) + float(rh[1]) / 60 + float(rh[2]) / 3600) * 15)
    sign = -1.0 if t.dec.strip().startswith("-") else 1.0
    dec = math.radians(sign * (abs(float(dd[0])) + float(dd[1]) / 60
                               + float(dd[2]) / 3600))
    px, py = _sky_to_pix(np.array([ra]), np.array([dec]), w_ref)
    sx, sy = W / w_ref["image_size"][0], H / w_ref["image_size"][1]
    x, y = float(px[0]) * sx, float(py[0]) * sy
    if not (0 <= x < W and 0 <= y < H):     # solve puts it off-frame
        return W / 2.0, H / 2.0
    return x, y


def centred_rect(mask: np.ndarray, cx: float, cy: float,
                 aspect: float) -> tuple[int, int, int, int]:
    """Largest all-true rectangle CONTAINING (cx, cy).

    Grown outward from the subject a step at a time, always taking whichever
    side can still move. Deliberately not a centred box binary-searched for
    size: that version clamped its candidate to the image bounds and then
    validated the clamped box, so when the subject sat near an edge the
    search happily "succeeded" on a window that had slid off the subject
    entirely — measured, it returned a 1604x1004 crop of M 31 with no M 31
    in it.

    Maximal rather than maximum, which is the right trade: the guarantee
    that matters is that the subject is inside.
    """
    H, W = mask.shape
    cx = int(min(max(cx, 0), W - 1))
    cy = int(min(max(cy, 0), H - 1))
    integral = mask.astype(np.int64).cumsum(0).cumsum(1)

    def all_true(y0, y1, x0, x1):
        if y0 < 0 or x0 < 0 or y1 >= H or x1 >= W or y1 < y0 or x1 < x0:
            return False
        tot = integral[y1, x1]
        if y0:
            tot -= integral[y0 - 1, x1]
        if x0:
            tot -= integral[y1, x0 - 1]
        if y0 and x0:
            tot += integral[y0 - 1, x0 - 1]
        return tot == (y1 - y0 + 1) * (x1 - x0 + 1)

    if not mask[cy, cx]:
        return 0, H - 1, 0, W - 1        # subject not in the common area
    y0 = y1 = cy
    x0 = x1 = cx
    # Coarse to fine, so a big box is found without a million probes.
    for grow in (64, 16, 4, 1):
        moved = True
        while moved:
            moved = False
            for dy0, dy1, dx0, dx1 in ((-grow, 0, 0, 0), (0, grow, 0, 0),
                                       (0, 0, -grow, 0), (0, 0, 0, grow)):
                ny0, ny1 = y0 + dy0, y1 + dy1
                nx0, nx1 = x0 + dx0, x1 + dx1
                if all_true(ny0, ny1, nx0, nx1):
                    y0, y1, x0, x1 = ny0, ny1, nx0, nx1
                    moved = True
    return y0, y1, x0, x1


# ── Alignment by plate solve ──────────────────────────────────────────
def solve_render(path: Path, t) -> dict | None:
    """ASTAP-solve one step. Returns its WCS, or None.

    Prefers the rung's MASTER FITS over any rendered JPEG, and this is the
    house rule rather than a local optimisation: a conditioned image is never
    plate-solved, because conditioning re-synthesises the star layer that
    ASTAP works from while never moving the geometry. See CONVENTIONS.md
    section 8.

    The JPEG path also carried a wrong hint. `fov_deg=2.5` is neither edge of
    a 1.99 x 3.70 deg frame; solving the FITS with `-fov 0` reads the true
    scale from the header instead, and ASTAP says so when it has to correct
    it ("scale was inaccurate! Set FOV=3.70d"). Measured 2026-09-06 on
    NGC 6605: the 576-sub master solved in 0.5 s while every JPEG render of
    that identical pixel grid refused, which had cost the 60, 120 and 187
    minute rungs their place in the showcase.
    """
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "src"))   # config, solve_missing
    from solve_missing import solve_one                    # noqa: E402
    ra_h, dec_d = t.ra.split(":"), t.dec.split(":")
    ra_deg = (float(ra_h[0]) + float(ra_h[1]) / 60 + float(ra_h[2]) / 3600) * 15
    sign = -1.0 if t.dec.strip().startswith("-") else 1.0
    dec_deg = sign * (abs(float(dec_d[0])) + float(dec_d[1]) / 60
                      + float(dec_d[2]) / 3600)
    # fov 0 = take the scale from the FITS header; a JPEG has none, so it
    # keeps the old hint.
    is_fits = path.suffix.lower() in (".fit", ".fits")
    r = solve_one(path, ra_deg, dec_deg,
                  fov_deg=0 if is_fits else 2.5, radius=15)
    return r if r.get("solved") else None


def _sky_to_pix(ra, dec, w):
    """RA/Dec (radians) -> pixel, top-left origin. Mirrors gallery.js."""
    ra0, dec0 = w["crval"][0] * DEG, w["crval"][1] * DEG
    cosc = (math.sin(dec0) * np.sin(dec)
            + math.cos(dec0) * np.cos(dec) * np.cos(ra - ra0))
    xi = np.cos(dec) * np.sin(ra - ra0) / cosc / DEG
    eta = (math.cos(dec0) * np.sin(dec)
           - math.sin(dec0) * np.cos(dec) * np.cos(ra - ra0)) / cosc / DEG
    cd = w["cd"]
    det = cd[0][0] * cd[1][1] - cd[0][1] * cd[1][0]
    dx = (cd[1][1] * xi - cd[0][1] * eta) / det
    dy = (-cd[1][0] * xi + cd[0][0] * eta) / det
    return w["crpix"][0] + dx, w["image_size"][1] - (w["crpix"][1] + dy)


def _pix_to_sky(px, py, w):
    """Pixel (top-left origin) -> RA/Dec in radians."""
    fy = w["image_size"][1] - py
    dx, dy = px - w["crpix"][0], fy - w["crpix"][1]
    xi = (w["cd"][0][0] * dx + w["cd"][0][1] * dy) * DEG
    eta = (w["cd"][1][0] * dx + w["cd"][1][1] * dy) * DEG
    ra0, dec0 = w["crval"][0] * DEG, w["crval"][1] * DEG
    rho = np.hypot(xi, eta)
    c = np.arctan(rho)
    sc, cc = np.sin(c), np.cos(c)
    safe = np.where(rho < 1e-12, 1.0, rho)
    dec = np.arcsin(np.clip(cc * math.sin(dec0)
                            + eta * sc * math.cos(dec0) / safe, -1, 1))
    ra = ra0 + np.arctan2(xi * sc,
                          safe * math.cos(dec0) * cc - eta * math.sin(dec0) * sc)
    return np.where(rho < 1e-12, ra0, ra), np.where(rho < 1e-12, dec0, dec)


def wcs_align(path: Path, w_src: dict | None, w_ref: dict) -> str:
    """Warp `path` onto the reference solve's pixel grid.

    An affine is fitted from a grid of correspondences rather than derived
    from the CD matrices directly: it absorbs the small scale and rotation
    differences between two independent solves in one step, and a residual
    falls out of the fit as a free check that the answer is sane.
    """
    if w_src is None:
        return "would not solve — left unaligned"
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return "unreadable"
    h, wd = img.shape[:2]
    sx, sy = w_src["image_size"][0] / wd, w_src["image_size"][1] / h
    rx, ry = w_ref["image_size"][0] / wd, w_ref["image_size"][1] / h

    gx, gy = np.meshgrid(np.linspace(0, wd - 1, 12), np.linspace(0, h - 1, 12))
    gx, gy = gx.ravel(), gy.ravel()
    ra, dec = _pix_to_sky(gx * sx, gy * sy, w_src)
    tx, ty = _sky_to_pix(ra, dec, w_ref)
    dstp = np.stack([tx / rx, ty / ry], axis=1).astype(np.float32)
    srcp = np.stack([gx, gy], axis=1).astype(np.float32)
    ok = np.isfinite(dstp).all(axis=1)
    if ok.sum() < 6:
        return "too few valid correspondences — left unaligned"
    M, _ = cv2.estimateAffinePartial2D(srcp[ok], dstp[ok], method=cv2.LMEDS)
    if M is None:
        return "affine fit failed — left unaligned"
    shift = math.hypot(M[0, 2], M[1, 2])
    scale = math.hypot(M[0, 0], M[0, 1])
    rot = math.degrees(math.atan2(M[1, 0], M[0, 0]))
    # Scale is the real check — the same target through the same optics
    # cannot change size, so anything off 1.0 means a bad solve. Rotation
    # is NOT suspicious here: the Seestar is alt-az, so the field turns
    # through a session, and milestone stacks built from different subsets
    # genuinely sit at different angles. Measured on M 31, the 30- and
    # 10-minute windows come out 6.7 deg off the full stack and the
    # 1-minute window 9.0 deg. That is the sky rotating, not an error.
    if abs(scale - 1) > 0.02 or abs(rot) > 30:
        return f"rejected (scale {scale:.3f}, rot {rot:+.2f} deg) — left unaligned"
    warped = cv2.warpAffine(img, M, (wd, h), flags=cv2.INTER_LANCZOS4,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    resid = float(np.abs(cv2.transform(srcp[ok].reshape(-1, 1, 2), M).reshape(-1, 2)
                         - dstp[ok]).max())
    ok2, buf = cv2.imencode(".jpg", warped, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok2:
        return "re-encode failed — left unaligned"
    buf.tofile(str(path))
    return (f"WCS-aligned: shift {shift:.1f} px, rot {rot:+.3f} deg, "
            f"residual {resid:.2f} px")



# ── conditioned rungs ──────────────────────────────────────────────────
# The rungs used to ship UNCONDITIONED, on the reasoning that the
# conditioning chain equalises them. That reasoning was right about the
# chain and wrong about the conclusion. Measured on M 8 (2026-08-29), the
# unconditioned ladder moves subject lift H2 from 0.171 to 0.200 across
# 1 -> 120 min — 1.17x, which a viewer cannot see. The same rungs
# conditioned move it 0.208 -> 0.519, a monotonic 2.5x, because what reads
# as "better" is the subject standing off the sky, not the sky's sigma.
#
# Two knobs decide whether this stays honest:
#
#   --finish minimal   fixed curve, no solver, NO NOISE BALANCE. The
#                      uniform finisher's --target-noise is an absolute
#                      post-stretch target, so it smooths a shallow stack
#                      HARDER to reach it and the rungs converge.
#   --graxpert-denoise 0
#                      the AI denoiser is adaptive and hits the noisiest
#                      rung hardest. With it at the album's 0.40 the
#                      1-minute rung came back with its sky noise
#                      COLLAPSED — qc_report could not compute H1 at all —
#                      which is the "blurry rather than noisy" failure.
#                      Off, the 1-minute rung keeps H1 42.03 and looks
#                      like what one minute actually is.
#
# Everything else is the target's own class preset, so the rungs look like
# the rest of the album: stretch, tone, star handling, colour calibration,
# saturation and chroma smoothing all run. Only the two knobs that would
# hide the difference are pinned.
COND_KNOBS = ["--finish", "minimal", "--graxpert-denoise", "0.0"]


def condition_step(t, master: Path, work: Path, out_dir: Path,
                   label: str) -> Path | None:
    """Background-extract then condition one rung. Returns the JPG."""
    import pipelines as _P
    bg = work / f"{label}_bgext.fits"
    if not bg.exists():
        _P.graxpert_bgext(master, bg)
    preset = list(_P.PROTECTED_PRESET_ARGS[t.preset])
    # Drop the uniform-finisher-only knobs; they are errors under minimal
    # and they are the adaptive ones we are deliberately not using.
    drop = {"--subject-target", "--min-snr", "--target-noise"}
    knobs, skip = [], False
    for a in preset:
        if skip:
            skip = False
            continue
        if a in drop:
            skip = True
            continue
        knobs.append(a)
    driver = ROOT / "pipeline" / "presets" / "run_galaxy_protected.py"
    cmd = [sys.executable, str(driver), "--label", label,
           "--work", str(work / f"w_{label}"), "--out", str(work),
           f"--ra={t.ra}", f"--dec={t.dec}",
           "--input-fits", str(bg)] + knobs + COND_KNOBS
    r = subprocess.run(cmd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=5400)
    src = work / f"{label}_protected.jpg"
    if not src.exists():
        sys.stderr.write((r.stdout or "")[-1500:] + (r.stderr or "")[-800:])
        return None
    return src


def measure_jpg(p: Path) -> dict:
    """sky level and sky noise off a rendered rung, for showcase.json."""
    im = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
    g = im[:, :, 1].astype(np.float64) / 255.0
    m = g <= np.percentile(g, 60)
    d = np.diff(g, axis=0)
    dm = d[m[:-1]]
    return {"sky": round(float(np.median(g[m])), 4),
            "sky_noise": round(float(np.median(np.abs(dm - np.median(dm))) * 1.4826), 5)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("target", choices=sorted(P.TARGETS))
    # The bar is rungs, not hours. An hour of integration was the old
    # test and only M 31 clears it, which is why the album shipped exactly
    # one showcase; but what makes the feature worth opening is watching
    # the picture change across several steps, and that is a property of
    # how many milestones fit under the total. Three rungs (>= 30 min)
    # spans 30x in integration and shows a real progression. Two rungs is
    # a before/after, which the album already has its own control for.
    ap.add_argument("--min-steps", type=int, default=3,
                    help="fewest ladder milestones worth promoting (default 3)")
    ap.add_argument("--min-hours", type=float, default=0.0,
                    help="additional floor on total integration, in hours")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--frame-from", metavar="YYYY-MM-DD", dest="frame_from",
                    help="frame the whole showcase on the session starting "
                         "this date, WITHOUT discarding the earlier nights. "
                         "Every rung is pinned to the first sub in capture "
                         "order, so on a re-shot target whose nights point "
                         "differently the oldest night decides the framing: "
                         "M 8's showcase came out on the 2026-08-20 pointing, "
                         "the Lagoon half out of frame, while the album's own "
                         "render sits 0.95 deg away on the 08-28 pointing. "
                         "This moves the named session to the FRONT of the "
                         "capture order, so it supplies the reference frame "
                         "and the framing; the earlier nights follow and "
                         "still add their signal at the deep rungs")
    ap.add_argument("--raw-rungs", action="store_true",
                    help="ship UNCONDITIONED rungs (the pre-2026-08-29 "
                         "behaviour). Rungs are conditioned by default")

    a = ap.parse_args()

    t = P.TARGETS[a.target]
    subs_dir = ROOT / "siril" / t.id / "subs"
    subs = subs_in_capture_order(subs_dir)
    if a.frame_from:
        cut = float(a.frame_from.replace("-", "") + "000000")
        newer = [r for r in subs if r[1] >= cut]
        older = [r for r in subs if r[1] < cut]
        if not newer:
            raise SystemExit(f"--frame-from {a.frame_from}: no subs that new")
        print(f"  --frame-from {a.frame_from}: {len(newer)} sub(s) lead and "
              f"set the framing, {len(older)} earlier sub(s) follow "
              f"(all {len(subs)} still used)")
        subs = newer + older
    if not subs:
        raise SystemExit(f"no subs at {subs_dir}")
    total_min = sum(e for e, _, _ in subs) / 60.0
    print(f"{t.obj_name}: {len(subs)} subs, {total_min:.1f} min available")
    if a.min_hours and total_min < a.min_hours * 60:
        print(f"  below the {a.min_hours:g} h promotion bar — not a showcase target")
        return 0

    steps = [m for m in LADDER_MIN if m <= total_min + 1e-6]
    # The ladder is a fixed set of round numbers, so its top rung is
    # rarely the target's actual depth — M 8 has 189 min and the ladder
    # stops at 120. Add a final rung at everything the target has, so
    # the showcase ends where the album's own render does.
    if steps and total_min > steps[-1] * 1.15:
        steps.append(int(round(total_min)))

    if len(steps) < a.min_steps:
        print(f"  {len(steps)} milestone(s) available ({', '.join(str(s) for s in steps) or 'none'}) "
              f"— below the {a.min_steps}-step bar, not a showcase target")
        return 0
    print(f"  milestones: {', '.join(str(s) for s in steps)} min")
    if a.dry_run:
        for m in steps:
            print(f"    {m:>5} min -> {len(select(subs, m))} subs")
        return 0

    work = ROOT / "siril" / t.id / "work_showcase"
    work.mkdir(parents=True, exist_ok=True)
    out_dir = ROOT / "photos" / OUT_SUBDIR

    # Deepest first: its stack defines the one curve everything else uses.
    order = sorted(steps, reverse=True)
    masters: dict[int, Path] = {}
    failed: list[tuple[int, int]] = []
    for m in order:
        keep = work / f"master_{m}min.fits"
        picked = select(subs, m)
        # Stacking is by far the expensive part — 1,998 s of a 2,101 s Ship on
        # 2026-09-17 — so a milestone already stacked FROM THESE SAME FRAMES is
        # reused. Re-rendering (curve, alignment, JPEG) is cheap.
        #
        # The frame list is what decides it, not the file's existence. select()
        # takes the first N subs, so a night that only appends leaves every rung
        # below the deepest untouched; but a night that REMOVES frames from the
        # front shifts all of them — the cloud gate moved 19 subs out of
        # 2026-09-09, which --frame-from puts first, and every rung's selection
        # changed with it.
        if keep.exists() and _same_selection(work, m, picked):
            h = fits.getheader(keep)
            print(f"\n[{m} min] reusing existing master "
                  f"({int(h.get('STACKCNT', 0))} frames, "
                  f"{float(h.get('LIVETIME', 0.0))/60:.1f} min)")
            masters[m] = keep
            continue
        if keep.exists():
            print(f"\n[{m} min] its frames changed since it was stacked — "
                  f"restacking", flush=True)
        print(f"\n[{m} min] stacking {len(picked)} subs …", flush=True)
        t0 = time.time()
        mp = stack_subset(t.id, picked, work)
        if mp is None:
            # Remembered, not just skipped. A milestone that fails to stack
            # used to drop out of the ladder silently and the run still
            # exited 0 — so a showcase missing its DEEPEST rung reported
            # success, which is how one came to claim 3 h for a 4.7 h
            # photograph. On 2026-09-10 the 600 min rung failed on disk
            # space (169.6 GiB needed, 100.9 free) and six rungs shipped as
            # if complete.
            failed.append((m, len(picked)))
            continue
        shutil.move(str(mp), str(keep))
        _write_selection(work, m, picked)
        masters[m] = keep
        lt = fits.getheader(keep).get("LIVETIME", 0.0)
        cnt = fits.getheader(keep).get("STACKCNT", 0)
        print(f"    {cnt} frames, LIVETIME {lt/60:.1f} min "
              f"({(time.time()-t0)/60:.1f} min elapsed)")

    if not masters:
        raise SystemExit("no milestone stacked")

    # Colour first: the tone curve is solved on colour-calibrated data, so
    # the black point and midtone match what actually ships.
    colour = pcc_colour_transform(masters[max(masters)], t, work)
    curve = derive_curve(load_rgb(masters[max(masters)]), colour)
    print(f"\ncurve solved on the {max(masters)} min stack and frozen: "
          f"black={curve['black']:.5f} midtone={curve['midtone']:.4f} "
          f"gains={[round(g,3) for g in curve['gains']]}")

    # Siril chooses its own registration reference for each stack, so the
    # milestones land a few pixels apart. Clicking between frames that jump
    # reads as camera shake rather than as depth, so every step is put onto
    # the deepest one's pixel grid.
    #
    # Aligned by PLATE SOLVE, not by matching pixels. Image correlation is
    # the obvious approach and it fails exactly where it is needed most:
    # measured on the 1-minute step (11 subs), ORB found too few features
    # and phase correlation returned responses of 0.0103 and -0.0005 —
    # no usable signal either way — because the frame has too few stars
    # above its own noise. ASTAP works from star POSITIONS against a
    # catalogue, so it does not care how noisy the frame is, and it solves
    # these in well under a second.
    deepest = max(masters)

    entries = []
    ref_path = out_dir / f"{t.obj_name}_{deepest}min.jpg"
    # Deepest first so it exists as the alignment reference for the rest.
    # Measured in sky-neutral space, which is where each step's own
    # anchors are measured too — the colour map comes after this.
    _ref_raw = load_rgb(masters[deepest])
    ref_anchors = anchors(np.clip(_ref_raw * sky_gains(_ref_raw), 0, 1))
    print(f"photometric anchors from the {deepest} min stack: "
          f"sky={ref_anchors[0]:.5f} object={ref_anchors[1]:.5f}")

    rendered: dict[int, dict] = {}
    # Where each rung should be plate-solved FROM. For a raw showcase that is
    # the shipped file itself; for a conditioned one it is the raw render.
    solve_src: dict[int, Path] = {}
    ladder = [deepest] + sorted((x for x in masters if x != deepest), reverse=True)
    for m in ladder:
        dst = out_dir / f"{t.obj_name}_{m}min.jpg"
        if a.raw_rungs:
            rendered[m] = render(masters[m], curve, dst, ref_anchors=ref_anchors,
                                 colour=colour)
            solve_src[m] = dst
            continue
        # Conditioned rung. The driver does its own colour calibration and
        # tone, so the frozen curve/anchors above are not applied here —
        # what keeps the rungs comparable instead is that every one of them
        # gets the SAME fixed knobs (see COND_KNOBS).
        print(f"[{m} min] conditioning …", flush=True)
        t0 = time.time()
        # Solve the RAW render, not the conditioned one. Conditioning does
        # not move the geometry — same master, same crop, same pixel grid —
        # but it removes and re-synthesises the star layer, and ASTAP works
        # from star positions. On M 8 the 189 min rung failed to solve while
        # every other rung solved, which cost the deepest rung its place in
        # the showcase. The raw render always solves, and its WCS is exactly
        # as true of the conditioned frame beside it.
        solve_src[m] = work / f"_solve_{m}min.jpg"
        render(masters[m], curve, solve_src[m], ref_anchors=ref_anchors,
               colour=colour)
        src = condition_step(t, masters[m], work, out_dir,
                             f"{t.id}sc{m}")
        if src is None:
            print(f"    ! conditioning failed for the {m} min rung")
            continue
        shutil.copy2(src, dst)
        rendered[m] = measure_jpg(dst)
        print(f"    -> {dst.name} ({time.time()-t0:.0f}s)", flush=True)
    # A rung that failed to condition has no image; drop it rather than
    # index a path that is not there.
    for m in [k for k in list(masters) if k not in rendered]:
        masters.pop(m, None)
    ladder = [m for m in ladder if m in rendered]


    # The master each rung was stacked from is the thing to solve — same
    # pixel grid as the render beside it, and it still has its star layer.
    solves = {m: solve_render(
        masters.get(m) or solve_src.get(m, out_dir / f"{t.obj_name}_{m}min.jpg"),
        t) for m in ladder}
    # The deepest rung is the natural reference, but it is not guaranteed to
    # solve. On M 8 (2026-08-29) the 189 min rung — the only one blending two
    # nights whose pointings sit ~0.95 deg apart — failed while every other
    # rung solved, and the build then shipped SIX UNALIGNED steps with one
    # warning line. Unaligned steps make the slider jump, which reads as
    # camera shake rather than depth: the exact fault the alignment exists to
    # remove. So fall back to the deepest rung that DID solve.
    unaligned: list[int] = []
    ref_m = next((m for m in ladder if solves.get(m) is not None), None)
    if ref_m is not None and ref_m != deepest:
        print(f"  ! the {deepest} min rung would not solve — using the "
              f"{ref_m} min rung as the alignment reference instead")
    deepest = ref_m if ref_m is not None else deepest
    ref_wcs = solves.get(deepest)
    if ref_wcs is None:
        print("  ! NO rung would solve — steps left unaligned. The slider "
              "will jump between them; do not ship this.")
    else:
        for m in ladder:
            if m == deepest:
                print(f"  {m:>5} min  reference grid")
                continue
            dst = out_dir / f"{t.obj_name}_{m}min.jpg"
            if solves.get(m) is None:
                # Cannot be put on the reference grid, so it would sit at a
                # different pointing from its neighbours under the slider.
                # Drop it rather than index a step that jumps.
                print(f"  {m:>5} min  ! would not solve — DROPPED from the "
                      f"showcase (it would jump against the others)")
                unaligned.append(m)
                continue
            res = wcs_align(dst, solves[m], ref_wcs)
            print(f"  {m:>5} min  {res}")

        # With the registration reference pinned the steps arrive within a
        # third of a pixel of each other, so the only invalid area a warp
        # can introduce is a hairline at the border. Trim a small fixed
        # margin and stop.
        #
        # An earlier version cropped to the region valid in EVERY step,
        # detecting validity as "not black". That was wrong twice over: the
        # photometric match legitimately clips some dark pixels to zero, so
        # the test flagged real sky as missing, and the resulting box —
        # 1604x1004 of 1960x3640 — did not even contain M 31. Both masters
        # and warps are 100% valid here; there is nothing to crop around.
        MARGIN = 12
        ladder = [m for m in ladder if m not in unaligned]
        paths = [out_dir / f"{t.obj_name}_{m}min.jpg" for m in ladder]
        probe = cv2.imdecode(np.fromfile(paths[0], dtype=np.uint8),
                             cv2.IMREAD_COLOR)
        common = np.zeros(probe.shape[:2], bool)
        common[MARGIN:-MARGIN, MARGIN:-MARGIN] = True
        # Largest-AREA is not largest-USEFUL: with the field rotated up to
        # 9 deg the biggest rectangle that fits is a 628x3416 sliver, which
        # frames the galaxy badly and risks clipping it. Take instead the
        # biggest rectangle of the ORIGINAL aspect centred on the target,
        # so every step is the same familiar framing, just smaller.
        H0, W0 = common.shape
        cx, cy = subject_centre(ref_wcs, t, W0, H0)
        y0, y1, x0, x1 = centred_rect(common, cx, cy, W0 / H0)
        if (y1 - y0) < H0 // 8 or (x1 - x0) < W0 // 8:
            # Degenerate — fall back to the raw maximum rather than ship
            # a postage stamp, and say so.
            print("  ! centred crop came out tiny; falling back to max-area")
            y0, y1, x0, x1 = largest_rect(common)
        kept = 100.0 * ((y1 - y0 + 1) * (x1 - x0 + 1)) / (H0 * W0)
        print(f"  common frame: {x1-x0+1}x{y1-y0+1} of {W0}x{H0} "
              f"({kept:.1f}% kept, trimmed to what every step covers)")
        for p in paths:
            im = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
            ok, buf = cv2.imencode(".jpg", im[y0:y1 + 1, x0:x1 + 1],
                                   [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if ok:
                buf.tofile(str(p))

    for m in sorted(m for m in masters if m not in unaligned):
        h = fits.getheader(masters[m])
        live = float(h.get("LIVETIME", 0.0))
        dst = out_dir / f"{t.obj_name}_{m}min.jpg"
        stats = rendered[m]
        entries.append({
            "requested_min": m,
            "achieved_min": round(live / 60.0, 1),
            "frames": int(h.get("STACKCNT", 0)),
            "path": f"photos/{OUT_SUBDIR}/{dst.name}",
            **stats,
        })
        print(f"  {m:>5} min -> {dst.name}  achieved {live/60:5.1f} min "
              f"({int(h.get('STACKCNT',0)):3d} frames)  "
              f"sky={stats['sky']:.4f} sky-noise={stats['sky_noise']:.5f}")

    idx_path = ROOT / "data" / "showcase.json"
    idx = json.loads(idx_path.read_text(encoding="utf-8")) if idx_path.exists() else {}
    idx.setdefault("byObjId", {})
    obj_id = t.obj_name.replace(" ", "")
    idx["byObjId"][obj_id] = {
        "objName": t.obj_name,
        "note": ("Identical stack recipe and identical conditioning at every "
                 "step; the only difference is how many exposures went in. "
                 "The noise balance and the AI denoiser are switched off, "
                 "because both would smooth the shallow steps harder and "
                 "hide the very difference this is here to show.")
                if not a.raw_rungs else
                ("Identical stack recipe, colour calibration and tone curve "
                 "at every step; the only difference is how many exposures "
                 "went in."),
        "curve": {k: v for k, v in curve.items() if k != "ref_sky_linear"},
        "steps": entries,
    }
    idx_path.write_text(json.dumps(idx, indent=1), encoding="utf-8")
    print(f"\nwrote {idx_path.relative_to(ROOT)} ({len(entries)} steps for {obj_id})")

    # What was written is still worth keeping — a partial ladder beats none,
    # and the next run fills the gap because a stacked milestone is reused.
    # But the RUN must not report success, or a showcase that stops short of
    # its own photograph looks finished.
    if failed:
        print("\n! these milestones did NOT stack and are missing from the "
              "ladder:")
        for m, n in sorted(failed, reverse=True):
            print(f"    {m:>5} min ({n} subs)")
        print("  The deepest rung failing is the case that matters: the "
              "showcase then understates the photograph it belongs to.")
        print("  Disk is the usual cause — the deep rung wants roughly "
              "115 MB per sub of drizzle scratch. Free some and re-run; the "
              "rungs that DID stack are reused, so only the missing ones "
              "cost anything.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
