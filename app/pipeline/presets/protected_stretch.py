#!/usr/bin/env python3
"""THE stretch: shadow-protected, plus the colour smoothing that precedes it.

Replaces `autostretch -linked` (stage 06) and `subsky -rbf` (stage 07).

Why a protected curve instead of a global MTF or a gentler MTF. A global
MTF has its steepest slope AT THE SKY LEVEL, because that is where the
histogram sits — so it spends nearly all its gain amplifying background
noise and is already compressing by the time it reaches the galaxy.
Measured on M31 (experiments/stretch_lab.py), detail-per-noise vs the
current global MTF 0.20:

    global MTF 0.35 ("just stretch less")   DNR -18%   <- worse
    mask-blended selective stretch          DNR -27%   <- worse
    shadow-protected, LP = sky + 3*sigma    DNR +47%   <- this
    shadow-protected, LP = sky + 6*sigma    DNR +45%

Below the pivot the transfer is LINEAR THROUGH THE ORIGIN. A linear map
multiplies signal and noise by the same constant, so background SNR is
preserved exactly rather than destroyed. Above the pivot the normal curve
runs, joined continuously at the pivot so there is no step.

The protected sky lands at mid-grey. That is intended and is not a
problem: sky brightness is a LEVEL, and a level shift (done in
minimal_finish.py) costs no noise, whereas getting the level from a
curve's shape costs noise proportional to the curve's slope.

Colour is smoothed first, and deliberately AFTER PCC in the pipeline: the
stretch amplifies pixel-scale chroma noise 8,559x against luminance's
520x, but PCC applies per-channel gains and offsets, so smoothing before
PCC lets PCC re-introduce the divergence. Right operation, right place.

Usage:
  python protected_stretch.py <linear_pcc.fits> <out_stretched.fits>
                              [--chroma-sigma 4] [--lp-sigmas 3]
                              [--target 0.20]
"""
from __future__ import annotations
import argparse
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits as pyfits


def mtf(x: np.ndarray, m: float) -> np.ndarray:
    """Midtone transfer on x already normalised to 0..1."""
    if abs(m - 0.5) < 1e-9:
        return x
    return ((m - 1) * x) / ((2 * m - 1) * x - m)


def build_curve(g: np.ndarray, target: float, shadow_k: float = 2.8,
                level_ref: np.ndarray | None = None):
    """Solve a Siril-like autostretch from the luminance histogram.

    Returns (apply, lo, mid). The midtone clamp floor must sit far below
    the data's own midtone: on linear data the normalised median is ~2e-4
    and the solved midtone ~1e-3..1e-4, so a 1e-3 floor silently collapses
    every target onto the same curve.

    `level_ref` separates the two things this curve is made of.

    WIDTH comes from `g` and is what --curve-from exists to freeze: an
    autostretch sets its shadow clip at median-2.8*MAD, so a denoiser that
    shrinks MAD first makes the curve steeper and amplifies the reduced
    noise straight back. Freezing MAD pre-denoise is what makes upstream
    noise reduction survive to the output.

    POSITION must come from the data actually being stretched, and used not
    to. Freezing both assumed denoise changes noise but not level — and
    GraXpert does change level, on some targets by a factor of three:

        target    pcc median -> denoised median   % of data below frozen lo
        NGC 6946    0.003306 -> 0.001209                     99.48%
        NGC 891     0.004360 -> 0.001363                     99.65%
        M 63        0.003673 -> 0.003672                      0.00%
        M 81        0.001762 -> 0.001760                      0.00%

    On those two the frozen shadow clip sat above almost every pixel and
    the stretch emitted a black frame with a few stars in it — measured, 99%
    of the output was exactly 0.0. The finisher then lifted that constant to
    --sky-target, which is why the render read as a flat grey field with no
    noise at all and H1 divided by zero.

    Anchoring position to the applied data is a no-op wherever denoise left
    the level alone, which is every target that was already working — so
    this cannot move M 31, M 81 or M 63.
    """
    med = float(np.median(g))
    mad = 1.4826 * float(np.median(np.abs(g - med)))
    base = g if level_ref is None else level_ref
    med_applied = med if level_ref is None else float(np.median(base))
    lo = max(med_applied - shadow_k * mad, 0.0)
    span = max(1.0 - lo, 1e-9)
    m = float(np.median(np.clip((base - lo) / span, 0.0, 1.0)))
    if not (0.0 < m < 1.0):
        return (lambda z: np.clip((z - lo) / span, 0, 1)), lo, 0.5, med_applied, mad
    mid = float(np.clip((m * (target - 1)) / (2 * target * m - target - m),
                        1e-7, 1 - 1e-7))
    return ((lambda z: np.clip(mtf(np.clip((z - lo) / span, 0.0, 1.0), mid),
                               0, 1)),
            lo, mid, med_applied, mad)


def faint_chroma(ratio: np.ndarray, y: np.ndarray, lo: float, max_sigma: float) -> tuple[np.ndarray, str]:
    """Calm the COLOUR PUDDLES of thin stacks (owner 2026-11-26: "colorful puddles of muck
    on the sky"; NGC 253, 15 subs). Only colour at the puddles' size is removed, and only
    where the light is faint, so the subject's colour and every colour structure LARGER than
    the puddles (faint spiral-arm colour, M 33) is kept:
        ratio' = ratio - w * (blur(ratio, lo) - blur(ratio, S))
    w = 1 where the luma is within ~3 sigma of the sky, 0 from ~10 sigma up. S is chosen
    per frame by measurement: it grows (8, 12, 16, 24, 32, 48 px) while each step still
    removes >= 15% more of the sky's colour mottle, and stops at the first that does not.
    ratio: (H, W, 3) colour ratio, already smoothed at `lo`; y: luma."""
    bg = float(np.percentile(y, 30))
    r = y - cv2.GaussianBlur(y, (0, 0), 3)
    sig = 1.4826 * float(np.median(np.abs(r - np.median(r))))
    snr = (cv2.GaussianBlur(y, (0, 0), 2) - bg) / max(sig, 1e-12)
    w = np.clip((10.0 - snr) / 7.0, 0.0, 1.0).astype(np.float32)[..., None]
    sky = snr < 3.0
    if sky.mean() < 0.05:
        return ratio, "faint colour: too little sky to measure, left alone"

    def mottle(rt):
        d = rt - rt.mean(axis=2, keepdims=True)
        band = cv2.GaussianBlur(d, (0, 0), 6) - cv2.GaussianBlur(d, (0, 0), 40)
        return float(np.sqrt((band[sky] ** 2).mean()))
    m0 = mottle(ratio)
    base = cv2.GaussianBlur(ratio, (0, 0), lo) if lo > 0 else ratio
    # every size up to the cap, then the KNEE: the smallest size past which one more step
    # removes < 5% of the original mottle (NGC 253, 2026-11-26: a 15%-per-step rule stopped
    # at the first, thinnest step and left every frame alone)
    tried = []
    for S in (8.0, 12.0, 16.0, 24.0, 32.0, 48.0):
        if S > max_sigma:
            break
        cand = ratio - w * (base - cv2.GaussianBlur(ratio, (0, 0), S))
        tried.append((S, mottle(cand), cand))
    best, best_m, chosen = ratio, m0, 0.0
    for i, (S, m, cand) in enumerate(tried):
        best, best_m, chosen = cand, m, S
        if i + 1 == len(tried) or m - tried[i + 1][1] < 0.05 * m0:
            break
    if best_m > 0.90 * m0:
        return ratio, (f"faint colour: sky mottle {m0:.2e}, best {best_m:.2e} at {chosen:g} px "
                       f"(< 10% less) - left alone")
    return best, (f"faint colour: sky mottle {m0:.2e} -> {best_m:.2e} ({100 * (1 - best_m / m0):.0f}% less), "
                  f"puddle sizes up to {chosen:g} px, {100 * float((w[..., 0] > 0.5).mean()):.0f}% of the frame faint")


def adaptive_colour(f: np.ndarray, skc: np.ndarray, skm: np.ndarray, k: float, T: float,
                    sig_max: float) -> tuple[np.ndarray, np.ndarray, str]:
    """Colour ratios ABOVE the sky, each pixel's from light smoothed at the SMALLEST scale whose colour noise is below
    T (owner 2026-12-12, M 31: "the galaxy should gain bluish arms and red nebula knots").

    A fixed colour blur cannot serve both: M 31's 8 px blur spread a 2-3 px H-alpha knot's red over ~25x its area
    (gone), while the per-pixel SNR gate greyed the faint outer disk whose blue the linear stack holds (+17..+36 %
    B/R over the same isophote) -- its single pixels sit at SNR 0.7-8 but at 16 px at 11-127.  So the scale follows
    the measured noise, pixel by pixel: bright compact colour keeps its own size, faint colour comes from the scale
    where it is measurable.  POINTWISE rules only (no regions): the noise model is n^2 = n0^2 + alpha x light
    (sky fine-scale noise + shot noise fitted on brightness bins), the gate reads SNR at the largest scale.
    Returns (ratios 3xHxW, gate 1xHxW in 0..1, a log line)."""
    d = f - skc[:, None, None]
    y = d.mean(axis=0)

    def mad(x):
        return 1.4826 * float(np.median(np.abs(x - np.median(x))))

    hp = y - cv2.GaussianBlur(y, (0, 0), 6.0)
    n0 = max(mad(hp[skm]), 1e-12)
    ys = cv2.GaussianBlur(y, (0, 0), 8.0)
    lit = ys > 3.0 * n0
    alpha = 0.0
    if lit.sum() > 50000:
        qs = np.quantile(ys[lit], np.linspace(0.02, 0.98, 25))
        xs, vs = [], []
        for lo, hi in zip(qs[:-1], qs[1:]):
            m = (ys >= lo) & (ys < hi)
            if m.sum() > 2000:
                xs.append(float(np.median(ys[m]))); vs.append(mad(hp[m]) ** 2 - n0 ** 2)
        xs, vs = np.array(xs), np.array(vs)
        alpha = max(float((xs * vs).sum() / max((xs * xs).sum(), 1e-30)), 0.0)
    lad, sg = [], 0.7
    while sg <= 3.0 * max(sig_max, 1.0) + 1e-6:
        lad.append(sg); sg *= 2.0
    R = gate = used = None
    for sg in reversed(lad):
        A = np.stack([cv2.GaussianBlur(c, (0, 0), sg) for c in d])
        Y = A.mean(axis=0)
        ks = mad((cv2.GaussianBlur(y, (0, 0), sg) - cv2.GaussianBlur(y, (0, 0), 4.0 * sg + 6.0))[skm]) / n0
        nY = np.sqrt(n0 ** 2 + alpha * np.clip(Y, 0.0, None)) * ks
        r = np.clip(A / np.maximum(Y, 1e-12)[None], 0.0, 3.0)
        if R is None:                                   # the largest scale: everywhere, and the gate's SNR
            R = r
            gate = np.clip((Y / np.maximum(nY, 1e-12) - k) / k, 0.0, 1.0)
            used = np.full(Y.shape, sg, np.float32)
        else:                                           # a finer scale wins wherever its colour noise is below T
            rel = np.sqrt(3.0) * nY / np.maximum(Y, 1e-12)
            w = np.clip(np.log(T / np.maximum(rel, 1e-12)) / np.log(2.0) + 0.5, 0.0, 1.0)
            R = R + w[None] * (r - R)
            used = used + w * (sg - used)
    on = gate >= 1.0
    note = (f"colour scale by SNR (T {T:g}): ratios above the sky from {lad[0]:g}-{lad[-1]:g} px light; where "
            f"coloured, median scale {float(np.median(used[on])) if on.any() else 0:.1f} px, "
            f"{100 * float((used[on] <= 1.5).mean()) if on.any() else 0:.0f}% at <= 1.4 px; gate full from {2 * k:g} "
            f"sigma at {lad[-1]:g} px ({100 * float(on.mean()):.1f}% of pixels); noise {n0:.3g} + shot {alpha:.3g}")
    return R.astype(np.float32), gate[None, ...].astype(np.float32), note


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--chroma-sigma", type=float, default=4.0,
                    help="colour-only blur before the stretch (0 = off)")
    ap.add_argument("--gamut-knee", type=float, default=1.0,
                    help="colour-preserve: ease colour softly from this share of the gamut room (gamut.py) instead "
                         "of pinning out-of-gamut pixels to white (1.0 = the old hard fit, exactly)")
    ap.add_argument("--sky-pct", type=float, default=40.0,
                    help="with --colour-above-sky: the sky pedestal = median of the darkest this-%% of the frame. 40 = "
                         "the original rule (raw pixels). Below 40 the light is smoothed first and empty edges are "
                         "skipped -- a frame-FILLING nebula's darkest 40%% is nebula (NGC 7000: 1.5%% of pixels got "
                         "colour), its darkest few %% is the sky")
    ap.add_argument("--blue-gain", type=float, default=1.0,
                    help="colour bias (experiment): blue ABOVE the sky pedestal x this, LINEAR, before the "
                         "stretch -- a white-point shift of stars and subject, sky untouched (1.0 = off)")
    ap.add_argument("--colour-above-sky", type=float, default=0.0,
                    help="with --colour-preserve: take the colour ratios ABOVE the sky pedestal, fading in from K "
                         "to 2K luminance sigma above the sky (0 = off: ratios of the whole pixel, pedestal "
                         "included, which greys a faint core -- M 33's sits only 1.7x above its sky)")
    ap.add_argument("--colour-scale-snr", type=float, default=0.0,
                    help="candidate (owner 2026-12-12, M 31 knots + blue outer ring): with --colour-preserve and "
                         "--colour-above-sky, each pixel's colour comes from light smoothed at the smallest scale "
                         "(0.7 px .. 3x --chroma-sigma) whose colour noise is below T (relative to the light above "
                         "the sky), and the colour gate reads SNR at the largest scale (adaptive_colour). 0 = off")
    ap.add_argument("--psf-match", action="store_true",
                    help="candidate (12-07, M 33's blue rings): colour from channels matched to the widest channel's star "
                         "(blue is out of focus vs green in every sub); luminance kept sharp. Off by default")
    ap.add_argument("--chroma-faint", type=float, default=0.0,
                    help="largest colour-puddle size (px) removed where the light is faint, "
                         "chosen per frame by measurement (0 = off); see faint_chroma")
    ap.add_argument("--luma-bm3d", type=float, default=1.0,
                    help="luminance-only BM3D on the linear data, as a "
                         "multiple of the measured noise sigma (0 = off). "
                         "This is the only thing that can separate sky noise "
                         "from faint signal — a tone curve cannot.")
    ap.add_argument("--lp-sigmas", type=float, default=0.0,
                    help="shadow-protection pivot in sky sigmas. DEFAULT 0 "
                         "(off): measured, ANY protection costs ~18x of the "
                         "faint-halo contrast to buy 1.7x less sky noise, "
                         "because sky noise and faint signal are at the same "
                         "level. Use the luma denoise instead.")
    ap.add_argument("--target", type=float, default=0.20,
                    help="autostretch target median (Siril's --midtone)")
    ap.add_argument("--colour-preserve", type=float, default=0.0,
                    help="0..1. Stretch LUMINANCE and re-impose the linear "
                         "colour ratios, instead of running the curve on "
                         "each channel. 0 = today's behaviour exactly; 1 = "
                         "hue and saturation carried through the stretch "
                         "untouched. Measured on M 81: the per-channel "
                         "stretch takes M 82's saturation 0.25 -> 0.10 and "
                         "its R/B 1.21 -> 1.06, which is most of why a "
                         "dust-reddened starburst renders grey")
    ap.add_argument("--sky-cast", action="store_true",
                    help="LINEAR: remove the sky's overall colour cast with one offset per "
                         "channel (background neutralisation). Gradients and every colour "
                         "structure are kept. The chain turns it on away from the Milky Way.")
    ap.add_argument("--sky-neutral", type=float, default=0.0,
                    help="LINEAR, before the stretch: equalise the channels where "
                         "the 6 px luminance is less than this many sky sigmas "
                         "above the sky (full colour from twice that), so no "
                         "later curve, shift or saturation has sky colour to "
                         "amplify. 0 = off")
    ap.add_argument("--sky-neutral-zone", type=Path, default=None,
                    help="with --sky-neutral: a weight map (.npy, FITS rows, 1 = deep sky, 0 = the "
                         "subject's catalogue zone, feathered) so the sky is neutralised only AWAY "
                         "from the subject (candidate, owner 2026-11-27). Off by default")
    ap.add_argument("--chroma-octaves", type=float, default=0.0,
                    help="candidate (owner 2026-11-27, pre-stretch conditioner): shrink the colour at "
                         "4-64 px octave by octave to its own deep-sky noise (Wiener, k x noise), "
                         "luminance exactly kept (conditioners.prestretch_chroma). 0 = off")
    ap.add_argument("--chroma-zone", type=Path, default=None,
                    help="with --chroma-octaves: deep-sky weight map (.npy, FITS rows, 1 = deep sky)")
    ap.add_argument("--curve-from", type=Path, default=None,
                    help="derive the stretch curve from THIS file's "
                         "statistics instead of the input's. Use the "
                         "pre-denoise frame: an autostretch sets its shadow "
                         "clip at median-2.8*MAD, so denoising first shrinks "
                         "the MAD, steepens the curve, and amplifies the "
                         "remaining noise straight back — cancelling the "
                         "denoise entirely (measured: GraXpert at 0.60 left "
                         "sky noise slightly WORSE than no denoise at all).")
    a = ap.parse_args()

    with pyfits.open(str(a.src)) as h:
        data = h[0].data.astype(np.float32)
        header = h[0].header
    scale = 65535.0 if data.max() > 5.0 else 1.0
    f = data / scale                              # (C,H,W) or (H,W)
    mono = f.ndim == 2
    if mono:
        f = f[None, ...]
    f = np.clip(f, 0.0, None)

    # ── colour bias (owner 2026-12-06, "color bias node", EXPERIMENT, off at 1.0): a white-point shift of the
    # SIGNAL toward blue. Blue above the sky pedestal is multiplied by --blue-gain; the sky itself is untouched
    # (pedestal = blue's median over the darkest 30% of the frame). M 31: field stars sit ~1.8 b* warmer than a
    # cooler-balanced reference (gain 1.12 matches them); the galaxy's bluest tenth needs ~1.35.
    if a.blue_gain != 1.0 and f.shape[0] == 3:
        lum = f.mean(0)
        ped = float(np.median(f[2][lum <= np.percentile(lum, 30)]))
        f[2] = ped + a.blue_gain * (f[2] - ped)
        f = np.clip(f, 0.0, None)
        print(f"  colour bias: blue x{a.blue_gain:g} above the sky pedestal {ped:.6f}")

    # ── 0. neutral sky, LINEAR, before anything can amplify it ────────
    # Owner, 2026-11-24: "when we stretch colors or saturation boost or shift
    # things then the sky picks that up if it had an unbalanced color. If it
    # was balanced gray or black, then it is more safe." sky_colour.py already
    # makes the sky's LARGE-scale colour one neutral level; what was left is
    # colour at pixel-to-blotch scale, and every later step multiplied it
    # (NGC 246: sky chroma round the nebula 1.80 in the finished frame). Where
    # the 6 px luminance is not significantly above the sky, by the sky's own
    # scatter at that scale, the channels are set equal to their mean: no
    # colour left to amplify, luminance exactly unchanged. Full colour from
    # twice the threshold, smooth between; stars and the subject sit far above.
    if a.sky_cast and f.shape[0] == 3:
        # True-colour sky (owner 2026-11-26: "I just don't want the sky to look an unnatural
        # colour"; NGC 246's sky came out slightly blue, b* -0.56). The darkest 30% of the
        # frame at 8 px, minus anything standing out from it, is the sky; each channel's
        # median there is moved to the three channels' mean, so empty sky is grey. One
        # constant per channel: nebula and galaxy colours, and gradients, are untouched.
        g6 = cv2.GaussianBlur(f.mean(axis=0), (0, 0), 8)
        skm = g6 <= np.percentile(g6, 30)
        meds = np.array([float(np.median(f[c][skm])) for c in range(3)])
        off = meds - meds.mean()
        f = f - off[:, None, None].astype(f.dtype)
        print(f"  sky cast removed (linear): channel offsets {off[0]:+.2e} {off[1]:+.2e} {off[2]:+.2e} "
              f"(sky level {meds.mean():.2e})")

    # pre-stretch colour conditioning BEFORE the neutral pass: it measures each octave's colour
    # noise on the deep sky, which the neutral pass would already have zeroed
    if a.chroma_octaves > 0 and f.shape[0] == 3:
        import conditioners
        deep = None
        if a.chroma_zone is not None:
            dz = np.load(str(a.chroma_zone)).astype(np.float32)
            deep = dz if dz.shape == f.shape[1:] else None
        f = conditioners.prestretch_chroma(f, a.chroma_octaves, deep)

    if a.sky_neutral > 0 and f.shape[0] == 3:
        g = f.mean(axis=0)
        g6 = cv2.GaussianBlur(g, (0, 0), 6)
        b40 = cv2.GaussianBlur(g, (0, 0), 40)
        skm = b40 <= np.percentile(b40, 40)
        lvl = float(np.median(g6[skm]))
        s6 = 1.4826 * float(np.median(np.abs(g6[skm] - lvl)))
        t = np.clip(((g6 - lvl) / max(s6, 1e-12) - a.sky_neutral) / a.sky_neutral,
                    0.0, 1.0)
        keep = (t * t * (3.0 - 2.0 * t)).astype(np.float32)
        if a.sky_neutral_zone is not None:
            # only away from the subject: inside its catalogue zone the faint disk keeps its
            # colour (M 33's zone chroma 1.95 -> 1.52 with the plain pass, 1.92 with the zone)
            wz = np.load(str(a.sky_neutral_zone)).astype(np.float32)
            if wz.shape == keep.shape:
                keep = 1.0 - wz * (1.0 - keep)
                print(f"  neutral sky only outside the subject's zone ({100 * float((wz > 0.5).mean()):.0f}% "
                      f"of the frame is deep sky)")
            else:
                print(f"  neutral sky zone map {wz.shape} does not fit the frame {keep.shape}: applied everywhere")
        dev = f - g[None, ...]
        before = float(np.abs(dev[:, skm]).mean())
        f = g[None, ...] + dev * keep[None, ...]
        print(f"  neutral sky (linear): channels equalised below {a.sky_neutral:g} "
              f"sigma above sky (6 px), full colour from {2 * a.sky_neutral:g}; "
              f"{100 * float((keep < 0.5).mean()):.1f}% of the frame; sky channel "
              f"spread {before:.2e} -> {float(np.abs((f - g[None])[:, skm]).mean()):.2e}")

    # ── 0b. colour from PSF-matched channels (the blue halo's cause, not its look) ──
    if a.psf_match and f.shape[0] == 3:
        import psf_match
        f = np.moveaxis(psf_match.apply(np.moveaxis(f, 0, -1).astype(np.float32)), -1, 0)

    f_raw = f.copy() if (a.colour_scale_snr > 0 and a.colour_above_sky > 0 and f.shape[0] == 3) else None
    # ── 1. colour-only smoothing (luma preserved exactly) ─────────────
    if a.chroma_sigma > 0 and f.shape[0] == 3:
        img = np.moveaxis(f, 0, -1)
        y = img.mean(axis=2, keepdims=True)
        before = float(np.std(img - cv2.GaussianBlur(img, (0, 0), 3),
                              axis=-1).mean())
        ratio = cv2.GaussianBlur(img / np.maximum(y, 1e-8), (0, 0),
                                 a.chroma_sigma)
        if a.chroma_faint > 0:
            ratio, note = faint_chroma(ratio, y[..., 0], 6.0, a.chroma_faint)
            print(f"  {note}")
        img = np.clip(ratio * y, 0.0, None)
        after = float(np.std(img - cv2.GaussianBlur(img, (0, 0), 3),
                             axis=-1).mean())
        f = np.moveaxis(img, -1, 0)
        print(f"  chroma: channel disagreement {before:.6f} -> {after:.6f} "
              f"({before / max(after, 1e-12):.1f}x less)")

    # ── 1b. luminance denoise, on LINEAR data, chroma re-imposed ──────
    # This is the operation the chain never had. A tone curve CANNOT
    # separate sky noise from faint galaxy signal, because they sit at the
    # same level — that is why every stretch variant trades one for the
    # other (shadow protection buys 1.7x less sky noise for an 18x loss of
    # faint-halo contrast; a gentler curve just does less of everything).
    # Only a SPATIAL operation can tell them apart: noise is uncorrelated
    # between pixels, faint nebulosity is spatially extended.
    #
    # Linear domain, because noise there is close to white — BM3D's ideal
    # case — and it has not yet been amplified 520x by the stretch.
    # LUMINANCE ONLY: linear_denoise.py denoised each channel against its
    # own sigma estimate, so the channels diverged and it re-created the
    # colour speckle the chroma pass had just removed (rejected twice).
    # Denoising luma and re-imposing the original colour ratios cannot
    # diverge channels by construction.
    # Solve the stretch curve from the PRE-denoise statistics.
    #
    # This ordering is load-bearing. An autostretch is adaptive: it sets its
    # shadow clip at median-2.8*MAD and solves its midtone from the measured
    # histogram. So if a denoiser lowers the MAD first, the curve simply
    # becomes steeper and amplifies the reduced noise straight back to the
    # same visible level. Measured: luma BM3D cut linear sky sigma 2.8x and
    # the stretched sky noise went 0.0499 -> 0.0520 — i.e. nothing gained.
    # Every pre-stretch denoise attempt in this pipeline's history was being
    # cancelled by exactly this. Freezing the curve first is what makes
    # upstream noise reduction actually survive to the output.
    if a.curve_from and a.curve_from.exists():
        with pyfits.open(str(a.curve_from)) as h:
            ref = h[0].data.astype(np.float32)
        ref = ref / (65535.0 if ref.max() > 5.0 else 1.0)
        ref_lum = ref.mean(axis=0) if ref.ndim == 3 else ref
        applied_lum = f.mean(axis=0)
        curve, lo, mid, med, mad = build_curve(np.clip(ref_lum, 0, None),
                                               a.target,
                                               level_ref=np.clip(applied_lum, 0, None))
        ref_med = float(np.median(np.clip(ref_lum, 0, None)))
        print(f"  curve frozen from {a.curve_from.name} (pre-denoise): "
              f"sigma={mad:.6f} (frozen) sky={med:.5f} (from the data)")
        # A level shift big enough to matter is worth naming. It is the thing
        # that produced two black renders, and it is invisible otherwise.
        if ref_med > 0 and abs(med - ref_med) > 0.25 * ref_med:
            print(f"  ! denoise moved the level {ref_med:.5f} -> {med:.5f} "
                  f"({med / max(ref_med, 1e-12):.2f}x). Shadow clip is anchored "
                  f"to the denoised data; freezing it would have clipped the "
                  f"background away.")
    else:
        curve, lo, mid, med, mad = build_curve(f.mean(axis=0), a.target)

    # The Stretch node's RECORDED curve (owner 2026-12-10: "converted with EXACTLY the curves the main image
    # got: the Stretch node's recorded curve, then Tone solve's own").  The tone solve's second, LINEAR input
    # reads this beside the stretched frame; a normal render writes only the FITS it always wrote.
    try:
        import json as _json
        rec = {"lo": float(lo), "mid": float(mid), "target": float(a.target),
               "colour_preserve": float(np.clip(a.colour_preserve, 0.0, 1.0)),
               "lp_sigmas": float(a.lp_sigmas), "med": float(med), "mad": float(mad),
               "version": 1, "source": "pipeline/presets/protected_stretch.py"}
        Path(str(a.dst) + ".curve.json").write_text(_json.dumps(rec, indent=1) + "\n", encoding="utf-8", newline="\n")
    except Exception as e:                                    # noqa: BLE001 -- a missing record must not stop the stretch
        print(f"  stretch curve not recorded ({type(e).__name__}: {e})")

    if a.luma_bm3d > 0 and f.shape[0] == 3:
        import bm3d as _bm3d
        img = np.moveaxis(f, 0, -1)
        y = img.mean(axis=2)
        resid = y - cv2.GaussianBlur(y, (0, 0), 3)
        # MAD, not std: the high-pass residual is dominated by stars, whose
        # amplitude is orders of magnitude above the sky. MAD is robust to
        # them and so estimates the SKY noise, which is what we are removing.
        sigma = 1.4826 * float(np.median(np.abs(resid - np.median(resid))))
        # Rescale before denoising. Linear sky noise is ~4e-5 on data
        # spanning 0..1.4; handed a sigma that small, BM3D returns the input
        # essentially unchanged. Mapping the noise to ~0.01 puts it in the
        # range the transform-domain thresholds actually bite in, then the
        # scaling is undone exactly (it is a pure multiply, so it cannot
        # change what is signal and what is noise).
        k = 0.01 / max(sigma, 1e-12)
        y_d = _bm3d.bm3d(y * k, sigma_psd=0.01 * a.luma_bm3d,
                         stage_arg=_bm3d.BM3DStages.ALL_STAGES
                         ).astype(np.float32) / k
        ratio = img / np.maximum(y[..., None], 1e-8)   # colour, luma-free
        f = np.moveaxis(np.clip(ratio * y_d[..., None], 0.0, None), -1, 0)
        # report the SKY noise (MAD-based) before/after, not the
        # star-dominated std, which cannot show a sky improvement at all
        r2 = y_d - cv2.GaussianBlur(y_d, (0, 0), 3)
        s2 = 1.4826 * float(np.median(np.abs(r2 - np.median(r2))))
        print(f"  luma BM3D: sky sigma {sigma:.6f} -> {s2:.6f} "
              f"({sigma / max(s2, 1e-12):.1f}x less, rescaled by {k:.0f}x)")

    # ── 2. the stretch, using the frozen pre-denoise curve ────────────
    g = f.mean(axis=0)
    apply = curve
    out = apply(f)

    # Colour through the stretch. Running the curve per channel is what
    # every autostretch does, and it is why bright galaxy cores come out
    # pale: the curve is steep at the bottom and flat at the top, so two
    # channels that differ by 20% in the linear data differ by far less
    # after it. Stretching the luminance instead and multiplying the
    # original ratios back in moves every pixel along its own colour
    # vector, so hue and saturation survive by construction.
    #
    # Blended rather than switched, because full ratio preservation also
    # keeps the noise's colour, and the faint end is where chroma noise
    # lives. w is the knob.
    if a.colour_preserve > 0 and f.shape[0] == 3:
        w = float(np.clip(a.colour_preserve, 0.0, 1.0))
        y_out = apply(g)
        ratio = f / np.maximum(g[None, ...], 1e-8)
        if a.colour_above_sky > 0:
            # owner 2026-12-03 (M 33 "the core is not colourful"): the whole-pixel ratio is diluted by the sky
            # pedestal under a faint subject; above-sky ratios carry the subject's own colour. Faded in by SNR
            # so the sky itself keeps the whole-pixel (neutral) ratio, never its noise's colour.
            if a.sky_pct == 40.0:
                skm = g <= np.percentile(g, 40)
            else:
                gs = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 4.0)
                lit = g > 0
                skm = lit & (gs <= np.percentile(gs[lit], a.sky_pct))
            skc = np.array([float(np.median(c[skm])) for c in f], np.float32)
            above = np.clip(g - float(skc.mean()), 0.0, None)
            rat_a = np.clip(f - skc[:, None, None], 0.0, None) / np.maximum(above[None, ...], 1e-8)
            k = a.colour_above_sky
            noise = mad
            if a.sky_pct != 40.0:
                # the frame-wide MAD is the subject's STRUCTURE when a nebula fills the frame (NGC 7000: 2.2% of
                # pixels passed 6 sigma); the sky's own pixel-to-pixel scatter is the noise the threshold is about
                hp = g - cv2.GaussianBlur(g.astype(np.float32), (0, 0), 2.0)
                noise = 1.4826 * float(np.median(np.abs(hp[skm] - np.median(hp[skm]))))
                print(f"  colour above the sky: noise from the sky's fine scale {noise:.3g} (frame MAD {mad:.3g})")
            t = np.clip((above / max(noise, 1e-12) - k) / k, 0.0, 1.0)[None, ...]
            ratio = rat_a                                   # used only where t > 0 (blend below)
            print(f"  colour above the sky: pedestal {np.round(skc, 5).tolist()}, full from {2 * k:g} sigma "
                  f"({100 * float((t >= 1).mean()):.1f}% of pixels)")
            if f_raw is not None:
                ratio, t, note = adaptive_colour(f_raw, skc, skm, k, a.colour_scale_snr, a.chroma_sigma)
                f_raw = None
                print(f"  {note}")
        cp = np.clip(ratio * y_out[None, ...], 0.0, None)
        # Fit to white, do not clip. Where the stretched luminance is near 1
        # the dominant channel of the re-imposed ratio lands above 1, and
        # clipping it alone changes the HUE: M 31's nucleus (linear R/G 1.21)
        # came out R 1.000 G 0.945 — R/G 1.06, a green-yellow core where the
        # data says orange. Pulling such a pixel toward its own luminance
        # just far enough to fit keeps R:G:B exact and lets the very top go
        # pale, which is what a bright core looks like. Pixels that fit are
        # untouched, so this does nothing below the top of the range.
        top = cp.max(axis=0)
        over = top > 1.0
        if a.gamut_knee < 1.0:
            import gamut
            cp, n_e, r_top = gamut.fit(y_out, cp, a.gamut_knee, axis=0)
            print(f"  colour-preserve: {n_e} px eased from {a.gamut_knee:g} of the gamut room (soft, none pinned; "
                  f"largest use {r_top:.3f})")
        elif over.any():
            k = np.ones_like(top)
            k[over] = (1.0 - y_out[over]) / np.maximum(top[over] - y_out[over], 1e-8)
            k = np.clip(k, 0.0, 1.0)
            cp = y_out[None, ...] + (cp - y_out[None, ...]) * k[None, ...]
            print(f"  colour-preserve: {int(over.sum())} px fitted to white "
                  f"instead of clipped (top {float(top.max()):.3f})")
        if a.colour_above_sky > 0:
            w = w * t                                       # below K sigma the pixel keeps today's stretch exactly
        out = (1.0 - w) * out + w * cp
        print(f"  colour-preserve {float(np.clip(a.colour_preserve, 0.0, 1.0)):.2f}: curve on luminance, "
              f"linear colour ratios re-imposed")
    if a.lp_sigmas > 0:
        lp = med + a.lp_sigmas * mad
        y_lp = float(apply(np.array([lp], np.float32))[0])
        # linear through the origin, matched to the curve at the pivot, so
        # sky signal and sky noise get the SAME gain -> SNR preserved.
        lin = f * (y_lp / max(lp, 1e-12))
        out = np.where(g[None, ...] < lp, lin, out)
        print(f"  protected: sky={med:.5f} sigma={mad:.6f} "
              f"pivot={lp:.5f} -> {y_lp:.4f}  "
              f"(linear gain {y_lp / max(lp, 1e-12):.1f}x below pivot, "
              f"MTF slope at 0 would be {(1 - mid) / max(mid, 1e-12):.0f}x)")
    out = np.clip(out, 0.0, 1.0)

    gg = out.mean(axis=0)
    blur = cv2.GaussianBlur(gg, (0, 0), 40)
    sky = blur <= np.percentile(blur, 40)
    hp = gg - cv2.GaussianBlur(gg, (0, 0), 3)
    print(f"  result: sky={float(np.median(gg[sky])):.4f} "
          f"sky_noise={float(hp[sky].std()):.5f}")

    a.dst.parent.mkdir(parents=True, exist_ok=True)
    pyfits.writeto(str(a.dst), (out[0] if mono else out).astype(np.float32),
                   header, overwrite=True)
    print(f"protected_stretch → {a.dst.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
