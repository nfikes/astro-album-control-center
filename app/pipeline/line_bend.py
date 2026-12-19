#!/usr/bin/env python3
"""Line bend: dual-band false colour by a SLIGHT bend of each emission line's colour (owner 2026-11-30).

Owner: "take each emission line before stretching, slightly bend the color a bit, then reform" /
"Emphasis on slightly bend." / "hydrogen should be a more pink and OIII should be more cyan" /
"I think they just need to be bent a bit not fully redefined." Approved on NGC 7000
(shipping_review/2026-11-30_full_rerender/_false_colour_test/ngc7000_split.jpg), then "I want to make
this a node."

Only for DUAL-BAND data (FILTER contains LP): the Seestar LP passes two windows, 645-670 nm (H-alpha,
[NII]) and 478-510 nm (H-beta, OIII). Broadband (IRCUT) data has no line windows: the node does nothing.

The method, on the stretched starless (after the StarNet split, before the finisher):
  1. Excess over the sky, per channel. The chain's stretch is not pointwise (a pccden pixel cannot be
     un-stretched), but faint gas sits on the near-straight part of the curve, so its excess is linear
     in the line strengths.
  2. TWO components. Through a dual-band filter white light enters only by the same two windows, so a
     third "continuum" component would be a mix of these two (tried: near-singular, noise exploded).
       hydrogen  colour MEASURED on the photo: the reddest 10% of its bright gas (smoothed). The same
                 rule on every photo; the chain's colour steps make the physical colour useless here.
                 Guard: G/R and B/R are capped at 0.5 (M 42's white core measured 0.64, NGC 246's OIII
                 shell 0.80). A cap, not a switch to the physical column: that switch made M 42's core
                 read as strong OIII and turned it cyan, a redefinition rather than a bend.
       OIII      its physical G:B split (Seestar LP x IMX662 curves from Siril's SPCC database), as is.
                 Scaling it by the stretch's slope at the sky was tried: fine on NGC 7000 (slopes ~equal),
                 but M 42's core-HDR stretch gave 1585/519/206 and the core went "super duper blue".
  3. The bend: each column moves a fraction t toward its palette hue (hydrogen -> pink, OIII -> cyan),
     the weaker line raised until the two contest AS SEEN (v8, seen_gains). The CHANGE is computed from the components smoothed (sigma 3 px) and
     floored at 2 sigma of their own noise, then added to the original pixels: colour is low-resolution,
     and a per-pixel line map is popcorn. t = 0 returns the input exactly.

No regions or masks: the same per-pixel rule everywhere.

    python pipeline/line_bend.py siril/ngc7000/work_prot ngc7000full [--t 0.3 --oiii 1.5] [--jpg DIR]
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits

VERSION = 28        # 12-12: the finisher's cyan solve honours OWNER_GAIN (it ignored it since v26)
DB = Path.home() / "AppData/Local/siril/siril-spcc-database"
PINK = (1.0, 0.36, 0.37)        # hydrogen's hue: its TRUE colour (H-alpha + H-beta through the Seestar LP x IMX585, white-
                                # balanced). Was (1.0, 0.45, 0.65) for the owner's 11-30 "hydrogen should be a more pink";
                                # 12-01, after v16 turned NGC 6604 and the Veil magenta: "Yeah stray away from pink".
CYAN = (0.05, 1.0, 1.0)         # owner: OIII "more cyan"
HYDROGEN_MAX_GB = 0.5           # a measured hydrogen colour with G/R or B/R above this is not hydrogen
BRIGHT_FROM, BRIGHT_AT, BRIGHT_MIN = 0.68, 0.82, 0.25  # bright targets bend less (see run)
SEEN_AIM = 0.993  # "contested" on seen_measure's -1 (all cyan) .. +1 (all pink) scale, refitted 12-01 on the owner's NGC
                  # 6871 tuner anchor (data/dualband_anchors.json: v8 style, t 0.32, OIII x1.3 -> seen 0.9928). The old
                  # 0.55 came from the Veil with PINK hydrogen and pushed every red field to OIII x2.5.
LEFTOVER_KEEP = 32.0   # px: clean_leftover keeps the leftover's part smoother than this (the fit's misfit)
EXCLUDE_STARLIGHT = True    # v11: the part of each line map that follows the stars is not a line (starlight_part)
STARLIGHT_SIGMAS = (16.0, 48.0, 120.0)   # px at 3640 rows: halo, wide halo, Milky Way glow scales
HALO_STARS, HALO_R = 12, 320.0           # v12: the brightest stars' own round halos, out to HALO_R px at 3640 rows
MIX_BAND = 0.3      # v19: full colour once a line leads by this share (f 0.35 / 0.65); neutral at even
COLOUR_FROM, COLOUR_AT, COLOUR_MIN = 0.03, 0.10, 0.35   # v22 anchors: full bend at <= 3% cyan share (NGC 6871, NGC 7000,
                                                     # M 8, NGC 6605, IC 434 approved), 35% from 10% (the Veil, the owner's
                                                     # 0.35); the Skull's hydrogen x2.5 then lands at x1.5, its approved value
import os as _os
if _os.environ.get("LINE_BEND_TEST_PINK"):     # calibration sweeps only (like LINE_BEND_TEST_OIII): the hydrogen hue
    PINK = tuple(float(x) for x in _os.environ["LINE_BEND_TEST_PINK"].split(","))
LINE_COLOUR_MEDIAN, LINE_COLOUR_SIGMA = 7.0, 3.0   # v27, px at 3640 rows: the colour's resolution = the ASIP 2
                                                  # milestones' boost recipe (dualband_boost: 7 px median + 3 px blur)
COMPOSE = "v8"      # v24: "v8" = v8's colour ratios (compose_v8); "hue" = the v16-v23 dynamic hue mix (compose_hue)
CYAN_EXTRA = 2.0    # v23: OIII-led places move their hue up to 3x as far as the rest (owner: "more blue")
HUE_SMOOTH, HUE_WEIGHT = 4.0, 0.3   # v16: the line ratio's smoothing (half-size px) and how far the hue moves to it
OIII_DENOISE = 0.9      # v15: GraXpert strength on the OIII line map only (0 = off)
LINEAR_EXTRACT = True   # v14: both lines extracted alike from the linear stack (linear_lines)
KEEP_LUMINANCE = True   # v9: the node moves colour, never brightness (see bend)
GAIN_MAX = 2.5   # the ceiling for any line gain, adaptive or owner (owner 2026-12-01: "We can cap x2.5 as the limit for dual-band bias pushing"; was 2.0, NGC 6871's first sweep)
                                                     # ("2.0 might be as far as I would want to go")
# Owner overrides, per target, multiplying the measured scale (the owner's word only, never a tuning knob):
OWNER_SCALE = {     # (none: v22 measures "already colourful" instead)
}
OWNER_GAIN = {      # owner overrides of the line gains, per target (otherwise seen_gains decides)
    # owner 2026-12-12 "M8 has a bit too much blue inside the lagoon": the cyan band asked x2.2 (core a* +5.2, 25% teal);
    # his milestone's core a* +16.2 sits at x1.48 on the measured sweep (x1.0 +23.5, x1.4 +17.4, x1.8 +11.4)
    "m8": {"oiii": 1.5},
}


# The telescope's sensor, by the subs' TELESCOP header (research point 2: the unmixing is per SENSOR). The S30 Pro
# is the IMX585 (3840x2160, 2.9 um); v1-v14 used the IMX662 (the plain S30's) for every Seestar.
SENSOR_BY_SCOPE = (("S30 Pro", "Sony_IMX585"), ("S30", "Sony_IMX662"), ("S50", "Sony_IMX462"), ("DWARF", "Sony_IMX678"))


def sensor_for(fits_path: Path | None) -> str:
    try:
        scope = str(fits.getheader(fits_path).get("TELESCOP", "")) if fits_path else ""
    except Exception:                                                        # noqa: BLE001
        scope = ""
    return next((s for k, s in SENSOR_BY_SCOPE if scope.upper().startswith(k.upper())), "Sony_IMX585")


def physical_columns(sensor: str = "Sony_IMX585") -> tuple[np.ndarray, np.ndarray]:
    """Unit R:G:B response to H-alpha (+ H-beta at the case-B ratio) and to OIII 5007 (+ 4959 at 1/3),
    through the Seestar LP filter and the given sensor, white-balanced as SPCC does (flat spectrum neutral)."""
    L = lambda p: (lambda x: x if isinstance(x, list) else [x])(json.loads((DB / p).read_text()))
    c = lambda x: (np.array(x["wavelength"]["value"], float), np.array(x["values"]["value"], float))
    fw, fv = c(L("osc_filters/ZWO_Seestar_LP.json")[0])
    sens = {x["channel"][0]: c(x) for x in L(f"osc_sensors/{sensor}.json")}
    lam = np.arange(380, 720, 0.5)
    resp = {k: np.interp(lam, fw, fv) * np.interp(lam, *sens[k]) for k in "RGB"}
    gain = {k: 1 / np.trapezoid(resp[k], lam) for k in "RGB"}
    line = lambda l: np.array([gain[k] * np.interp(l, lam, resp[k]) for k in "RGB"])
    h = line(656.3) + line(486.1) / 2.86
    o = line(500.7) + line(495.9) / 3.0
    return h / h.sum(), o / o.sum()


def _load(p: Path) -> np.ndarray:
    return np.moveaxis(np.asarray(fits.getdata(p), np.float32), 0, -1)        # FITS row order, H x W x 3


def _slope_at_sky(lin: np.ndarray, st: np.ndarray, sky: np.ndarray) -> np.ndarray:
    """The chain's stretch, per channel, as the median stretched value per linear quantile bin; its
    slope at the sky level."""
    out = []
    for c in range(3):
        x, y = lin[..., c].ravel(), st[..., c].ravel()
        q = np.percentile(x, np.linspace(0.5, 99.9, 400))
        idx = np.digitize(x, q) - 1
        ok = (idx >= 0) & (idx < len(q) - 1)
        med = np.full(len(q) - 1, np.nan)
        order = np.argsort(idx[ok], kind="stable")
        ii, yy = idx[ok][order], y[ok][order]
        cuts = np.flatnonzero(np.diff(ii)) + 1
        for k, g in zip(ii[np.r_[0, cuts]], np.split(yy, cuts)):
            med[k] = np.median(g)
        xs = 0.5 * (q[:-1] + q[1:]); good = np.isfinite(med)
        ys = np.maximum.accumulate(med[good]); xs = xs[good]
        d = np.diff(ys) / np.maximum(np.diff(xs), 1e-12)
        out.append(float(np.interp(sky[c], ys[1:], d)))
    return np.array(out)


def columns(L: np.ndarray, lin: np.ndarray, st: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """(A: 3x2 hydrogen/OIII columns in stretched-excess units, sky: per-channel sky, readings)."""
    h_phys, o_phys = physical_columns()
    sky = np.array([np.percentile(cv2.GaussianBlur(np.ascontiguousarray(L[..., c]), (0, 0), 8), 20) for c in range(3)])
    slope = _slope_at_sky(lin, st, sky)
    E = L - sky
    Es = np.dstack([cv2.GaussianBlur(np.ascontiguousarray(E[..., c]), (0, 0), 8) for c in range(3)])
    sel = Es[..., 0] > np.percentile(Es[..., 0], 90)
    gR = float(np.percentile(Es[..., 1][sel] / Es[..., 0][sel], 10))
    bR = float(np.percentile(Es[..., 2][sel] / Es[..., 0][sel], 10))
    capped = max(gR, bR) > HYDROGEN_MAX_GB
    g2, b2 = float(np.clip(gR, 0, HYDROGEN_MAX_GB)), float(np.clip(bR, 0, HYDROGEN_MAX_GB))
    h = np.array([1, g2, b2]) / (1 + g2 + b2)
    o = o_phys                  # physical G:B split as is: the slope-at-sky fit is unreliable where the stretch
                                # is not pointwise (M 42: 1585/519/206 per channel made OIII green-heavy)
    rd = {"hydrogen_colour": [1.0, round(h[1] / h[0], 3), round(h[2] / h[0], 3)],
          "hydrogen_from": "measured (reddest 10% of the bright gas)" + (
                           f", capped from 1:{gR:.2f}:{bR:.2f}" if capped else ""),
          "slope_at_sky": slope.round(2).tolist()}
    return np.c_[h, o], sky, rd


def starlight_part(cs: np.ndarray, star: np.ndarray) -> np.ndarray:
    """The part of each smoothed line map that FOLLOWS THE STARS (v11, owner 2026-12-01: "figure out why the
    OIII is so weird"). Starlight (bright stars' halos, the Milky Way's unresolved glow) is a continuum: through
    a dual-band filter it enters by the same two windows, and for blue-white stars mostly by the OIII one, so
    the colour split calls it OIII. Measured: a starlight model explains 29% of NGC 7000's OIII map, 30% of
    NGC 6871's, 20% of IC 434's, but 2% of the Veil's (real OIII) and 1-8% of any hydrogen map. Fitted per
    photo, non-negatively, from the StarNet star layer spread at halo and glow scales (a smooth per-pixel model,
    no mask): that light stays in the picture as it was, it is just not raised or recoloured as a line."""
    from scipy.optimize import nnls
    H = star.shape[0]
    feats = [cv2.GaussianBlur(np.ascontiguousarray(star, np.float32), (0, 0), s * H / 3640) for s in STARLIGHT_SIGMAS]
    X = np.stack([f.ravel() for f in feats] + [np.ones(star.size, np.float32), -np.ones(star.size, np.float32)], 1)
    sub = slice(None, None, 37)
    out = np.zeros_like(cs)
    for k in range(2):
        coef, _ = nnls(X[sub].astype(np.float64), cs[..., k].ravel()[sub].astype(np.float64))
        out[..., k] = np.clip((X[:, :-2] @ coef[:-2]).reshape(star.shape), 0, None)
    # v12: the brightest stars' own halos. Their cores are clipped in the star layer, so its blur cannot predict
    # how far their halos reach (NGC 7000 v11: the 2-3 brightest stars kept big cyan halos, owner: "They still
    # look weird"). A halo is ROUND about its star and gas is not, so the halo is the median of the line map in
    # rings about the star (the median ignores one-sided gas), above the outermost ring, never rising outward.
    rest = cs - out
    for (y, x) in _bright_stars(star):
        for k in range(2):
            out[..., k] += _ring_profile(rest[..., k], y, x, int(HALO_R * H / 3640))
            rest[..., k] = cs[..., k] - out[..., k]
    return out


def _bright_stars(star: np.ndarray) -> list[tuple[int, int]]:
    """Centres of the HALO_STARS brightest stars of the star layer (by light within a few px)."""
    H = star.shape[0]
    s = cv2.GaussianBlur(np.ascontiguousarray(star, np.float32), (0, 0), 4 * H / 3640)
    pk = (s == cv2.dilate(s, np.ones((15, 15), np.uint8))) & (s > 0.15)
    ys, xs = np.nonzero(pk)
    o = np.argsort(-s[ys, xs])[:HALO_STARS]
    return [(int(ys[i]), int(xs[i])) for i in o]


def _ring_profile(m: np.ndarray, y: int, x: int, R: int) -> np.ndarray:
    """The round part of map m about (y, x): ring medians out to R above the outer ring, non-increasing."""
    H, W = m.shape
    y0, y1, x0, x1 = max(y - R, 0), min(y + R + 1, H), max(x - R, 0), min(x + R + 1, W)
    yy, xx = np.mgrid[y0:y1, x0:x1]
    r = np.hypot(yy - y, xx - x)
    step = max(1.0, R / 120)
    idx = (r / step).astype(int)
    n = int(R / step) + 1
    win = m[y0:y1, x0:x1]
    med = np.array([np.median(win[idx == i]) if np.any(idx == i) else np.nan for i in range(n)])
    med = np.nan_to_num(med, nan=np.nanmin(med))
    base = np.median(med[-max(3, n // 10):])
    # never rising outward, built from the OUTSIDE in: the halo at r is at least anything further out. Built
    # inside-out, StarNet's dark hole at the core capped the whole profile and left a bright ring behind.
    prof = np.maximum.accumulate(np.clip(med - base, 0, None)[::-1])[::-1]
    full = np.zeros_like(m)
    inside = idx < n
    full[y0:y1, x0:x1][inside] = prof[idx[inside]]
    return full


def line_light(L: np.ndarray, A: np.ndarray, sky: np.ndarray, smooth: float = 3.0,
               floor_sigma: float = 2.0, star: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(components per pixel H x W x 2, the same smoothed and floored at 2 sigma of their own noise:
    what the bend moves). With `star` (the star layer's luminance), the part that follows the stars is set
    aside first (starlight_part)."""
    E = (L - sky).reshape(-1, 3)
    comp = (E @ np.linalg.pinv(A).T).astype(np.float32).reshape(L.shape[0], L.shape[1], 2)
    cs = np.dstack([cv2.GaussianBlur(np.ascontiguousarray(comp[..., k]), (0, 0), smooth) for k in range(2)])
    if star is not None and EXCLUDE_STARLIGHT:
        cs = cs - starlight_part(cs, star)
    # v13 (owner 2026-12-01: "Do you notice how many islands there are for OIII? ... Hydrogen is all nice and
    # shapy while OIII is all patchy and both are gas"). A weak line CUT at 2 sigma breaks into islands wherever
    # the noise pushes it over, so the floor is a soft ramp (0 at 1 sigma, full at 3 sigma), not a cut. No extra
    # smoothing (owner: "We should not be smoothing it. It should just come right from the data"); the deeper
    # fix is extracting both lines alike (owner: "The way we extract it is probably the bug").
    for k in range(2):
        c = cs[..., k]
        f = c[c < np.percentile(c, 50)]
        med = np.median(f); noise = 1.4826 * np.median(np.abs(f - med)) + 1e-12
        z = np.clip(((c - med) / noise - (floor_sigma - 1)) / 2, 0, 1)   # 0 at floor-1 sigma, 1 at floor+1
        cs[..., k] = np.clip(c - med, 0, None) * z * z * (3 - 2 * z)
    return comp, cs


def _oklab(rgb: np.ndarray) -> np.ndarray:
    """sRGB-encoded (the stretched layer) -> OKLab, the colour space built to match the eye."""
    x = np.clip(rgb, 0, 1).astype(np.float64)
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    m1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                   [0.0883024619, 0.2817188376, 0.6299787005]])
    m2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                   [0.0259040371, 0.7827717662, -0.8086757660]])
    return np.cbrt(lin @ m1.T) @ m2.T


def _from_oklab(lab: np.ndarray) -> np.ndarray:
    """OKLab -> sRGB-encoded, the inverse of _oklab."""
    m2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                   [0.0259040371, 0.7827717662, -0.8086757660]])
    m1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                   [0.0883024619, 0.2817188376, 0.6299787005]])
    lin = np.clip((lab @ np.linalg.inv(m2).T) ** 3 @ np.linalg.inv(m1).T, 0, 1)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)


def seen_measure(L: np.ndarray, A: np.ndarray, sky: np.ndarray, t: float = 0.3, star: np.ndarray | None = None):
    """seen(h_gain, oiii_gain): the balance the eye sees in the bent result, MEASURED
    sees it (v8; owner 2026-12-01, the Veil at OIII x2.0 by the luminance rule: "it actually looks too blue
    dominant to my eye" / "You can probably measure"). On a half-size copy: the subject (the brightest 10%
    of the line light) in OKLab, each pixel's colour change from the sky projected on the pink(+) / cyan(-)
    axis, weighted by its lightness above the sky; returned as (pink - cyan) / (pink + cyan), relative so a
    faint dull subject reads like a bright one (an absolute sum sent every faint field to hydrogen x2.0).
    seen_gains raises the weaker line (1 .. GAIN_MAX, bisection) to SEEN_AIM; a line is never lowered."""
    h2, w2 = L.shape[0] // 2 * 2, L.shape[1] // 2 * 2
    Ls = sum(L[a:h2:2, b:w2:2] for a in (0, 1) for b in (0, 1)) * 0.25
    Ss = None if star is None else sum(star[a:h2:2, b:w2:2] for a in (0, 1) for b in (0, 1)) * 0.25
    comp, cs = line_light(Ls, A, sky, smooth=1.5, star=Ss)
    y = np.array([0.2126, 0.7152, 0.0722]) @ (A / A.sum(0))
    tot = cs[..., 0] * y[0] + cs[..., 1] * y[1]
    sel = tot > np.percentile(tot, 90)
    unit = lambda v: np.asarray(v, np.float64) / np.sum(v)
    sky_lab = _oklab(sky[None, :])[0]
    hue = lambda v: _oklab((sky + t * unit(v))[None, :])[0][1:] - sky_lab[1:]
    axis = hue(PINK) / np.linalg.norm(hue(PINK)) - hue(CYAN) / np.linalg.norm(hue(CYAN))
    axis /= np.linalg.norm(axis)

    def seen(hg: float, og: float) -> float:
        lab = _oklab(bend(Ls, A, sky, t, og, smooth=1.5, h_gain=hg, star=Ss)[0][sel])
        wgt = np.clip(lab[:, 0] - sky_lab[0], 0, None)
        proj = (lab[:, 1:] - sky_lab[1:]) @ axis * wgt
        pink, cyan = float(proj[proj > 0].sum()), float(-proj[proj < 0].sum())
        return (pink - cyan) / max(pink + cyan, 1e-12)        # -1 all cyan .. +1 all pink: RELATIVE, so a
                                                              # faint, dull subject reads like a bright one

    return seen


def seen_gains(L: np.ndarray, A: np.ndarray, sky: np.ndarray, t: float = 0.3,
               aim: float | None = None, star: np.ndarray | None = None) -> tuple[float, float, float]:
    """The gains that bring seen() to AIM (the owner's "contested"), raising only the weaker line."""
    seen = seen_measure(L, A, sky, t, star)
    aim = SEEN_AIM if aim is None else aim
    v0 = seen(1.0, 1.0)
    raise_o = v0 > aim                                   # hydrogen dominates what the eye sees: raise OIII
    f = (lambda g: seen(1.0, g) - aim) if raise_o else (lambda g: aim - seen(g, 1.0))
    if f(GAIN_MAX) > 0:
        g = GAIN_MAX
    else:
        lo, hi = 1.0, GAIN_MAX
        for _ in range(7):
            m = (lo + hi) / 2
            lo, hi = (m, hi) if f(m) > 0 else (lo, m)
        g = (lo + hi) / 2
    return (1.0, g, v0) if raise_o else (g, 1.0, v0)


def linear_lines(work: Path, label: str, oiii_denoise: float | None = None) -> dict:
    """v14 (owner 2026-12-01: "The way we extract it is probably the bug" / "Fix the node so it operates how we
    would want it"). BOTH lines extracted ALIKE, from the LINEAR colour-calibrated stack, with their physical
    filter x sensor colours -- the way dual-band users unmix OSC data (DBXtract, Siril's Ha/OIII extraction).
    Before, hydrogen's colour was measured on the STRETCHED starless while OIII used its physical (linear)
    colour on that same stretched data; the mismatch landed in OIII (signal/noise NGC 7000 1.9 -> 2.5, the
    Veil 2.4 -> 4.6 when extracted alike). Half size. The linear light is StarNet's starless taken back through
    the chain's own stretch curve (inpainting stars out of the linear frame missed the faint ones)."""
    def q(name):
        d = fits.getdata(work / name, memmap=True)
        h2, w2 = d.shape[1] // 2 * 2, d.shape[2] // 2 * 2
        return np.moveaxis(sum(np.asarray(d[:, a:h2:2, b:w2:2], np.float32) for a in (0, 1) for b in (0, 1)) * 0.25, 0, -1)
    P = q(f"{label}_pccden.fits")
    Lst = np.clip(q(f"starless_{label}_stretched.fits"), 0, 1)
    St = np.clip(q(f"starmask_{label}_stretched.fits"), 0, 1).mean(-1)
    Lfull = np.clip(q(f"{label}_stretched.fits"), 0, 1)
    # The chain's stretch, per channel, as a monotone curve fitted on pixels with no star (star layer < 0.02):
    # linear -> stretched. Its inverse turns StarNet's starless (every star out, faint ones too) back into
    # linear light, and its slope there carries a line's linear colour into the picture.
    clear = St < 0.02
    P_sl = np.empty_like(Lst); s = np.empty_like(Lst)
    for c in range(3):
        x, y = P[..., c][clear][::5].astype(np.float64), Lfull[..., c][clear][::5].astype(np.float64)
        qs = np.linspace(0.2, 99.8, 300)
        xb = np.percentile(x, qs)
        idx = np.clip(np.digitize(x, xb) - 1, 0, len(xb) - 2)
        yb = np.array([np.median(y[idx == i]) if np.any(idx == i) else np.nan for i in range(len(xb) - 1)])
        xm = 0.5 * (xb[:-1] + xb[1:]); ok = np.isfinite(yb)
        xm, yb = xm[ok], np.maximum.accumulate(yb[ok])
        yb, u = np.unique(yb, return_index=True); xm = xm[u]
        P_sl[..., c] = np.interp(Lst[..., c], yb, xm)                       # stretched starless -> linear
        d = np.gradient(yb) / np.maximum(np.gradient(xm), 1e-12)
        s[..., c] = np.interp(Lst[..., c], yb, cv2.GaussianBlur(d.reshape(1, -1).astype(np.float32), (0, 0), 3).ravel())
    sky_lin = np.array([np.median(P_sl[..., c][P_sl[..., c] < np.percentile(P_sl[..., c], 40)]) for c in range(3)])
    hp, op = physical_columns(sensor_for(work / f"{label}_pccden.fits"))
    A = np.c_[hp, op]
    comp = ((P_sl - sky_lin).reshape(-1, 3) @ np.linalg.pinv(A).T).reshape(P.shape[0], P.shape[1], 2).astype(np.float32)
    if (OIII_DENOISE if oiii_denoise is None else oiii_denoise) > 0:   # v15: the noisy line denoised before it is blended
        comp[..., 1] = _ai_denoise_line(np.ascontiguousarray(comp[..., 1]),
                                        OIII_DENOISE if oiii_denoise is None else oiii_denoise)
    cs = np.dstack([cv2.GaussianBlur(np.ascontiguousarray(comp[..., k]), (0, 0), 1.5) for k in range(2)])
    if EXCLUDE_STARLIGHT:
        cs = cs - starlight_part(cs, St)
    for k in range(2):                                   # the soft floor (v13): no cut edges, no islands
        c = cs[..., k]; f = c[c < np.percentile(c, 50)]
        med = np.median(f); noise = 1.4826 * np.median(np.abs(f - med)) + 1e-12
        z = np.clip(((c - med) / noise - 1) / 2, 0, 1)
        cs[..., k] = np.clip(c - med, 0, None) * z * z * (3 - 2 * z)
    return dict(cs=cs.astype(np.float32), A=A, s=s, Lst=Lst, St=St)


TAP_VERSION = 1
TAP_TYPES = ("HC", "OC")


def tap_path(work: Path, label: str, typ: str, out_dir: Path | None = None) -> Path:
    """The linear channel file the node writes when a downstream node asks for it."""
    d = Path(out_dir) if out_dir is not None else Path(work)
    return d / f"{label}_{typ}.fits"


def _tap_header(src: Path, typ: str, label: str, placement: str) -> object:
    hdr = fits.getheader(src).copy()
    for k in list(hdr.keys()):
        if str(k).startswith("NAXIS"):
            del hdr[k]
    hdr["TAPTYPE"] = (typ, "Dual-band bias: outgoing channel (HC = hydrogen, OC = oxygen)")
    hdr["TAPSTATE"] = ("linear", "the stage's own linear line-light state (no stretch, no display curve)")
    hdr["LINEAR"] = (True, "linear data: safe as a linear pipe into a nonlinear socket only through a declared conversion")
    hdr["TAPSRC"] = (src.name, "the linear frame the channel was extracted from")
    hdr["LBVER"] = (VERSION, "line_bend algorithm version")
    hdr["HISTORY"] = f"line_bend tap {typ} ({placement}): linear line-light channel, no stretch"
    return hdr


def _flatten_line(x: np.ndarray, star: np.ndarray | None = None) -> np.ndarray:
    """Remove a smooth residual sky from one line map (robust 2-D polynomial on its own faint pixels).
    The line extraction already removes the global sky; this is the node's own light conditioning, so the
    channel that leaves the tap is flat at zero and can be mixed by a ratio without carrying a gradient."""
    H, W = x.shape
    yy, xx = np.mgrid[0:H, 0:W]
    xn = ((xx - W / 2.0) / max(W / 2.0, 1.0)).astype(np.float64)
    yn = ((yy - H / 2.0) / max(H / 2.0, 1.0)).astype(np.float64)
    m = np.isfinite(x) & (x != 0) if star is None else np.isfinite(x) & (x != 0) & ~star
    if m.sum() < 500:
        return x
    idx = np.flatnonzero(m.ravel())
    if idx.size > 200000:
        idx = idx[:: max(1, idx.size // 200000)]
    a = np.stack([np.ones(idx.size), xn.ravel()[idx], yn.ravel()[idx],
                  (xn * xn).ravel()[idx], (yn * yn).ravel()[idx], (xn * yn).ravel()[idx]], 1)
    b = x.ravel()[idx].astype(np.float64)
    w = np.ones_like(b)
    coef = np.zeros(6)
    for _ in range(3):                       # down-weight the line's own bright knots, never the sky
        coef = np.linalg.lstsq(a * w[:, None], b * w, rcond=None)[0]
        res = b - a @ coef
        sig = 1.4826 * float(np.median(np.abs(res - np.median(res)))) + 1e-12
        w = np.where((res - np.median(res)) < 2.0 * sig, 1.0, 0.05)
    bg = (coef[0] + coef[1] * xn + coef[2] * yn + coef[3] * xn * xn +
          coef[4] * yn * yn + coef[5] * xn * yn)
    return np.clip(x - bg, 0, None).astype(np.float32)


def write_taps(work: Path, label: str, out_dir: Path | None = None, D: dict | None = None,
               placement: str = "starnet") -> dict[str, str]:
    """Write <label>_HC.fits / <label>_OC.fits beside the work (or in out_dir): the node's two linear channels.

    Only called when something downstream asks (the tap plan / the editor's HC-OC pipes), so a normal render
    writes exactly the files it wrote before.  The channels are the linear line-light maps `linear_lines`
    extracts -- the same hydrogen / oxygen separation the bend uses -- upsampled to the master's full grid and
    flattened by the node's own polynomial.  The header says `TAPSTATE=linear`; the pipe carries HC / OC."""
    work, out_dir = Path(work), Path(out_dir) if out_dir is not None else Path(work)
    out_dir.mkdir(parents=True, exist_ok=True)
    lin = work / f"{label}_pccden.fits"
    if not lin.exists():
        raise FileNotFoundError(f"{lin} is missing: no linear frame to tap")
    D = D if D is not None else linear_lines(work, label, oiii_denoise=0)   # taps are the linear channels, not a denoised preview
    H, W = np.asarray(fits.getdata(lin, memmap=True)).shape[1:]
    star = D.get("St")
    written: dict[str, str] = {}
    for k, typ in enumerate(TAP_TYPES):
        arr = D["cs"][..., k]
        if arr.shape != (H, W):
            arr = cv2.resize(arr.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
        sm = None if star is None else cv2.resize(star.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) > 0.05
        arr = _flatten_line(arr, sm)
        p = tap_path(work, label, typ, out_dir)
        fits.writeto(p, arr.astype(np.float32), _tap_header(lin, typ, label, placement), overwrite=True)
        written[typ] = str(p)
    return written


def _mtf(x: np.ndarray, m: float) -> np.ndarray:
    if abs(m - 0.5) < 1e-9:
        return x
    return ((m - 1) * x) / ((2 * m - 1) * x - m)


def _quick_stretch(lin: np.ndarray) -> np.ndarray:
    """A throwaway display stretch for the node's own star detection / line extraction.  It is not the
    chain's stretch: it is inverted again before any linear channel or A leaves the node."""
    y = np.clip(lin.mean(-1) if lin.ndim == 3 else lin, 0, None)
    med = float(np.median(y))
    mad = 1.4826 * float(np.median(np.abs(y - med)))
    lo = max(med - 2.8 * mad, 0.0)
    span = max(1.0 - lo, 1e-9)
    x = np.clip((y - lo) / span, 0, 1)
    m = float(np.median(x))
    if not (0.0 < m < 1.0):
        return np.clip((lin - lo) / span, 0, 1).astype(np.float32)
    mid = float(np.clip((m * (0.2 - 1)) / (2 * 0.2 * m - 0.2 - m), 1e-7, 1 - 1e-7))
    yout = np.clip(_mtf(x, mid), 0, 1)
    # Colour-preserving, as the chain's nebula stretch: one curve on luminance, the linear colour ratios
    # re-imposed.  A per-channel quick curve would change the photo's existing colour and make "already
    # colourful" (v22) measure the throwaway curve instead of the data.
    if lin.ndim != 3:
        return yout.astype(np.float32)
    ratio = np.clip(lin, 0, None) / np.maximum(y[..., None], 1e-8)
    return np.clip(ratio * yout[..., None], 0, 1).astype(np.float32)


def _own_star_mask(st: np.ndarray) -> np.ndarray:
    """The node's own star rejection from its throwaway stretch: a strong fine-scale high-pass, grown.
    (No main-chain StarNet layer is required; this is deliberately independent of the split's placement.)"""
    L = st.mean(-1)
    hp = L - cv2.GaussianBlur(np.ascontiguousarray(L, np.float32), (0, 0), 4)
    v = hp[np.isfinite(hp)]
    sig = 1.4826 * float(np.median(np.abs(v - np.median(v)))) + 1e-12 if v.size else 1.0
    m = (hp > 6.0 * sig).astype(np.uint8)
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
    return m.astype(np.float32)


def _starnet_split(st: np.ndarray, tmp: Path) -> tuple[np.ndarray, np.ndarray] | None:
    """Siril StarNet on the node's throwaway stretch: (starless, star layer), or None when StarNet is unavailable.
    Owner 2026-12-11 (M 8 "leopard spots"): the own high-pass mask (> 6 sigma) misses faint stars; their light
    unmixed as gas and the low-resolution colour spread it into pools -- 45-51% of the core's red pools sat on
    stars (chance 18%, the StarNet-based milestone 3-5%). StarNet takes the faint ones too, and its continuous
    star layer is what starlight_part was written for."""
    import subprocess
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    import config as _cfg
    tmp = Path(tmp).resolve()
    qs = tmp / "lb_quickstretch.fits"
    out = tmp / "lb_quickstretch_starless.fits"
    out.unlink(missing_ok=True)                              # the only proof StarNet ran is a fresh file
    fits.writeto(qs, np.moveaxis(st.astype(np.float32), -1, 0), overwrite=True)
    exe = f"set core.starnet_exe={_cfg.STARNET_EXE}\n" if getattr(_cfg, "STARNET_EXE", "") else ""
    ssf = tmp / "lb_starnet.ssf"
    ssf.write_text(f"requires 1.4.0\nsetext fits\n{exe}load lb_quickstretch\nstarnet -nostarmask\n"
                   f"save lb_quickstretch_starless\nclose\n", encoding="utf-8")
    try:
        subprocess.run([_cfg.SIRIL_CLI, "-d", str(tmp), "-s", str(ssf)], capture_output=True, text=True, timeout=1800)
    except Exception:                                        # noqa: BLE001
        return None
    if not out.exists():
        return None
    sl = np.moveaxis(np.asarray(fits.getdata(out), np.float32), 0, -1)
    if sl.shape != st.shape:
        return None
    sl = np.clip(sl, 0, 1)
    return sl, np.clip(st - sl, 0, 1).mean(-1)


def linear_work(work: Path, label: str, tmp: Path) -> Path:
    """A throwaway work folder for the LINEAR placement: the LP stack itself, its own stretch and its own
    star mask.  `linear_lines` then extracts both channels from the LINEAR stack, not from the main split."""
    work, tmp = Path(work), Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    src = work / f"{label}_pccden.fits"
    if not src.exists():
        raise FileNotFoundError(f"{src} is missing: the linear LP stack is not in the work folder")
    lin = _load(src)
    st = _quick_stretch(lin)
    mask = _own_star_mask(st)
    split = _starnet_split(st, tmp)
    if split is not None:
        # StarNet's starless and its continuous star layer (12-11 fix: faint stars no longer leak in as gas)
        starless, layer = split
        mask = np.maximum(layer, 0).astype(np.float32)
        print("  dual-band linear placement: stars removed by StarNet (faint ones included)", flush=True)
    else:
        # Fallback, StarNet unavailable: the own mask, the stars inpainted out before the line extraction and
        # the brightness scale, so a bright star cannot make the node think the whole subject is blown out.
        print("  dual-band linear placement: StarNet unavailable -- own star mask + inpainting (faint stars leak)",
              flush=True)
        sm = (mask > 0.5).astype(np.uint8)
        starless = st.copy()
        if sm.any():
            for c in range(3):
                starless[..., c] = cv2.inpaint(np.ascontiguousarray(st[..., c], np.float32), sm, 3, cv2.INPAINT_TELEA)
    shutil.copy2(src, tmp / src.name)
    fits.writeto(tmp / f"{label}_stretched.fits", np.moveaxis(st, -1, 0), fits.getheader(src), overwrite=True)
    fits.writeto(tmp / f"starless_{label}_stretched.fits", np.moveaxis(np.clip(starless, 0, 1), -1, 0),
                 fits.getheader(src), overwrite=True)
    fits.writeto(tmp / f"starmask_{label}_stretched.fits", np.moveaxis(np.dstack([mask] * 3), -1, 0),
                 fits.getheader(src), overwrite=True)
    shutil.copy2(src, tmp / f"{label}_prot_starless.fits")
    return tmp


def a_from_main(work: Path, label: str, out_a: Path, t: float = 0.3) -> dict:
    """The LINEAR form of today's v25 colour change: solve the node on the main chain's stretched (pre-tone)
    starless, then carry the result back through the EXACT inverse of the recorded Stretch curve
    (linear_socket.inverse_stretch).  At Tone solve, Stretch -> Tone gives back the tone picture with today's
    change (up to the curve ordering).  This is the A side; the HC / OC taps are the node's own LINEAR extraction."""
    work = Path(work)
    sl = work / f"starless_{label}_stretched.fits"
    lin = work / f"{label}_pccden.fits"
    if not (sl.exists() and lin.exists()):
        return {"skipped": "the main stretched starless is not in the work folder"}
    global OIII_DENOISE
    keep = OIII_DENOISE
    OIII_DENOISE = 0.0
    try:
        P = line_pack(work, label)
        if P is None:
            return {"skipped": "broadband data (FILTER is not LP)"}
        L = _load(sl)[::-1]                               # top-down, the finisher's orientation
        bent_td, rd = solve_in_finisher(np.clip(L, 0, 1), P)
    finally:
        OIII_DENOISE = keep
    bent = bent_td[::-1]                                  # back to FITS row order for the inverse
    # A is the LINEAR frame whose Stretch curve is today's v25 stretched result, so Tone solve's own curve
    # gives back the tone picture with today's change.  The inverse is built from the SAME recorded curve
    # (linear_socket.inverse_stretch), not a quantile LUT: a LUT collapsed A to its sky level (v25 debug).
    import linear_socket as LS
    spec = LS.read_curve(work / f"{label}_stretched.fits.curve.json")
    if not spec:
        spec = LS.read_curve(work / "ngc7000_stretch_curve.json")
    if not spec:
        return {"skipped": "the Stretch node's recorded curve is missing"}
    res = LS.inverse_stretch(np.clip(bent, 0, 1), spec)
    hdr = fits.getheader(lin)
    hdr["HISTORY"] = f"line_bend v{VERSION} A linear from today's v25 change (inverse Stretch curve)"
    fits.writeto(out_a, np.moveaxis(np.clip(res, 0, None).astype(np.float32), -1, 0), hdr, overwrite=True)
    out = dict(rd or {})
    out.update({"a": str(out_a), "a_from": "main v25 colour change, inverse Stretch curve",
                "placement": "linear", "tone_ready": True})
    return out


def linear_placement(work: Path, label: str, out_a: Path, out_dir: Path | None = None,
                     t: float = 0.3, reference_stretch: Path | None = None) -> dict:
    """The LINEAR placement (owner 2026-12-10): read the linear LP stack, do the node's own conditioning
    (throwaway stretch, own star mask, both line maps extracted from the linear stack), write the linear HC /
    OC taps, and write A as a LINEAR RGB frame.  A is not stretched: Tone solve converts it through the
    Stretch node's recorded curve and its own curve, exactly as the main picture was."""
    import os
    import time
    global OIII_DENOISE
    work = Path(work)
    out_a = Path(out_a)
    info: dict = {"placement": "linear", "a": str(out_a), "taps": {}}
    td = out_a.parent / f"_line_bend_linear_{os.getpid()}_{time.time_ns() // 1_000_000}"
    try:
        tmp = linear_work(work, label, td)
        # A is today's v25 stretched result carried back to LINEAR through the chain's own recorded Stretch
        # curve (a_from_main).  Tone solve then applies that curve and its own, so the ratio mixer's output
        # and A both continue the main chain; the HC / OC taps stay the node's OWN linear extraction below.
        rd = a_from_main(work, label, out_a, t=t)
        info.update(rd if isinstance(rd, dict) else {})
        # The HC / OC taps are the node's OWN linear extraction (own stretch, own star rejection, own flatten).
        info["taps"] = write_taps(tmp, label, out_dir=out_dir if out_dir is not None else out_a.parent,
                                  placement="linear")
    finally:
        shutil.rmtree(td, ignore_errors=True)
    hdr = fits.getheader(out_a)
    hdr["PLACEMENT"] = ("linear", "Dual-band bias: linear placement (HC/OC taps; A stays linear)")
    hdr["TAPSTATE"] = ("linear", "A is linear: Tone solve converts it through the recorded Stretch then Tone curves")
    fits.setval(str(out_a), "PLACEMENT", value="linear")
    fits.setval(str(out_a), "TAPSTATE", value="linear")
    return info


def _ai_denoise_line(x: np.ndarray, strength: float) -> np.ndarray:
    """GraXpert's AI denoise on ONE line map (research point 4: dual-band users denoise the noisy OIII before
    blending; owner 2026-12-01: "I can allow a special denoise on OIII before blending. Because it is an actual
    tactic"). It touches only the map that decides colour, never the picture, so the photo's own denoises stay
    two. Mapped to 0..1 for GraXpert and back."""
    import subprocess, tempfile
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    from config import GRAXPERT, GRAXPERT_GPU
    lo, hi = float(np.percentile(x, 0.05)), float(np.percentile(x, 99.99))
    if hi <= lo:
        return x
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp) / "oiii.fits", Path(tmp) / "oiii_dn"
        fits.writeto(src, np.clip((x - lo) / (hi - lo), 0, 1).astype(np.float32))
        for gpu in (["true", "false"] if GRAXPERT_GPU else ["false"]):
            subprocess.run([GRAXPERT, str(src), "-cli", "-cmd", "denoising", "-strength", str(strength),
                            "-gpu", gpu, "-output", str(out)], capture_output=True, timeout=1800)
            if out.with_suffix(".fits").exists():
                d = fits.getdata(out.with_suffix(".fits")).astype(np.float32)
                d = d[0] if d.ndim == 3 else d
                d = d / 65535.0 if d.max() > 5 else d
                return (lo + d * (hi - lo)).astype(np.float32)
    print("  OIII denoise: GraXpert produced nothing; the map is used as it was")
    return x


def delta_lines(D: dict, t: float, o3_gain: float, h_gain: float) -> np.ndarray:
    """The bend's change to the (half-size) stretched starless, from linear line amounts: each line's colour in
    the picture is its physical colour through the local stretch, moved a fraction t toward its palette hue and
    scaled by its gain."""
    unit = lambda v: np.asarray(v, np.float32) / np.sum(v)
    out = np.zeros(D["Lst"].shape, np.float32)
    for k, g, hue in ((0, h_gain, PINK), (1, o3_gain, CYAN)):
        Ak = D["s"] * D["A"][:, k].astype(np.float32)[None, None, :]
        Bk = g * ((1 - t) * Ak + t * Ak.sum(-1, keepdims=True) * unit(hue)[None, None, :])
        out += D["cs"][..., k:k + 1] * (Bk - Ak)
    return out


def _colour_only(L: np.ndarray, out: np.ndarray) -> np.ndarray:
    """v9 + v10: each pixel keeps its brightness (OKLab L) and at least its chroma; only the hue moves."""
    a, b = _oklab(L.reshape(-1, 3)), _oklab(np.clip(out, 0, 1).reshape(-1, 3))
    c0, c1 = np.hypot(a[:, 1], a[:, 2]), np.hypot(b[:, 1], b[:, 2])
    b[:, 0] = a[:, 0]
    b[:, 1:] *= (np.maximum(c0, c1) / np.maximum(c1, 1e-9))[:, None]
    return np.clip(_from_oklab(b).reshape(L.shape), 0, 1).astype(np.float32)


def _colour_res(cs: np.ndarray) -> np.ndarray:
    """The line maps at the colour's resolution (v27): median then blur, scaled to the map's size."""
    from scipy.ndimage import median_filter
    sc = cs.shape[0] / 3640
    size = max(3, int(round(LINE_COLOUR_MEDIAN * sc)) | 1)
    return np.dstack([cv2.GaussianBlur(median_filter(np.ascontiguousarray(cs[..., k], np.float32), size=size), (0, 0),
                                       max(LINE_COLOUR_SIGMA * sc, 0.5)) for k in range(cs.shape[-1])]).astype(np.float32)


def compose_v8(D: dict, t: float, o3_gain: float, h_gain: float) -> np.ndarray:
    """v24: v8's COLOUR RATIOS on the fixed OIII channel (owner 2026-12-01: "Again V8 I think has the best color
    ratios but we fixed the OIII channel"). v8's recipe -- each line's colour moved a fraction t toward its hue and
    scaled by its gain, the CHANGE added on top of the picture -- with the line amounts from v14/v15 (both lines
    alike from linear light, starlight set aside, OIII denoised). Brightness is kept per pixel (v9: adding light
    made the tone step skip its stretch); v10's per-pixel colourfulness floor is NOT used (it made the leopard
    print on the fixed channel)."""
    L = D["Lst"]
    # v27 (owner 2026-12-12, NGC 7000: "all these red dots"; M 8 "leopard spots"): the colour follows the line maps at
    # the milestones' LOW resolution.  At 1.5 px the un-denoised hydrogen map's grain became 1-3 px red specks with no
    # star under them (NGC 7000 443 vs the milestone's 222 per Mpx, M 8 187 vs 46).  Brightness is kept per pixel
    # below, so this smooths colour only: no detail is lost.
    out = np.clip(L + delta_lines(dict(D, cs=_colour_res(D["cs"])), t, o3_gain, h_gain), 0, 1)
    a, b = _oklab(L.reshape(-1, 3)), _oklab(out.reshape(-1, 3))
    b[:, 0] = a[:, 0]
    return np.clip(_from_oklab(b).reshape(L.shape), 0, 1).astype(np.float32)


def compose(D: dict, t: float, o3_gain: float, h_gain: float) -> np.ndarray:
    return compose_v8(D, t, o3_gain, h_gain) if COMPOSE == "v8" else compose_hue(D, t, o3_gain, h_gain)


def compose_hue(D: dict, t: float, o3_gain: float, h_gain: float) -> np.ndarray:
    """v16, the bent (half-size) stretched starless by a DYNAMIC MIX (research point 4, the HOO "Foraxx" idea):
    the HUE at each place comes from the ratio of the two smooth line maps -- pink where hydrogen leads, cyan
    where OIII leads, between them where they are even -- while every pixel keeps its own brightness and its
    own colourfulness. Owner 2026-12-01: the v15 render had "leopard prints" although "the OIII in that image
    ... has zero leopard prints in either channel". Measured: v10's per-pixel chroma floor rescaled pixels
    whose red-plus-cyan sum landed near grey, where the hue is noise, to full colour (blotchiness 0.44 ->
    0.68); taking the hue from the smooth maps cannot pick a colour from noise."""
    L = D["Lst"]
    lab = _oklab(L.reshape(-1, 3)).reshape(L.shape)
    y = np.array([0.2126, 0.7152, 0.0722]) @ (D["A"] / D["A"].sum(0))
    H = cv2.GaussianBlur(np.ascontiguousarray(D["cs"][..., 0]), (0, 0), HUE_SMOOTH) * y[0] * h_gain
    O = cv2.GaussianBlur(np.ascontiguousarray(D["cs"][..., 1]), (0, 0), HUE_SMOOTH) * y[1] * o3_gain
    tot = H + O
    f = O / np.maximum(tot, 1e-12)                                # OIII's share of the line light seen
    sky = np.array([np.percentile(L[..., c], 20) for c in range(3)])
    hue_ab = lambda v: (lambda d: d / np.linalg.norm(d))(
        _oklab((sky + 0.3 * np.asarray(v) / np.sum(v))[None, :])[0][1:] - _oklab(sky[None, :])[0][1:])
    # v19: the LEADING line's hue at full strength, fading to neutral only where the two are within MIX_BAND of even.
    # Red and cyan are near-opposite hues: turning between them went through olive green (v17); a straight blend
    # (v18) made every mixed place grey, and in the Cygnus clouds hydrogen is under nearly all the OIII, so WR 134's
    # crescent and the OIII clouds of NGC 6871 went grey (owner: "Why does NGC6871 look so gray and not the blue?").
    # v21: the hue turns from red to cyan the VIOLET way round (never through yellow-green), at full colour.
    # Owner anchor: the v10 NGC 6871 render (tone 0.08/+0.40), "seems to have a good mix of them" -- red
    # filaments, teal WR 134, violet where the lines mix; v18's neutral mixes read grey ("so gray and not the
    # blue"), v20's floor put cyan blotches in the faint gas.
    hr, hc = hue_ab(PINK), hue_ab(CYAN)
    ar, ac = np.arctan2(hr[1], hr[0]), np.arctan2(hc[1], hc[0])
    d = (ac - ar + np.pi) % (2 * np.pi) - np.pi                        # the short way round ...
    if np.sin(ar + d / 2) > 0:                                          # ... unless it passes yellow (b > 0)
        d = d - np.sign(d) * 2 * np.pi
    ang = ar + f * d
    u = np.stack([np.cos(ang), np.sin(ang)], -1)
    # where the lines stand (soft, from the smooth total against its own spread); elsewhere nothing changes
    nz = 1.4826 * np.median(np.abs(tot - np.median(tot))) + 1e-12
    pres = np.clip((tot - np.median(tot)) / (4 * nz), 0, 1)
    # v23: where OIII LEADS its cyan moves further than the rest (owner 2026-12-01 on NGC 6871 toned down: "I want
    # to see more blue"): the weight rises with OIII's lead, up to (1 + CYAN_EXTRA) x, capped at full colour
    olead = np.clip((2 * f - 1) / MIX_BAND, 0, 1)
    w = np.clip(np.clip(t / 0.3, 0, 1) * HUE_WEIGHT * pres * (1 + CYAN_EXTRA * olead), 0, 1)[..., None]
    c = np.hypot(lab[..., 1], lab[..., 2])[..., None]           # each pixel's own colourfulness
    lab[..., 1:] = (1 - w) * lab[..., 1:] + w * c * u
    return np.clip(_from_oklab(lab.reshape(-1, 3)).reshape(L.shape), 0, 1).astype(np.float32)


def already_colourful(D: dict) -> float:
    """v22: how colourful the photo ALREADY is in true colour -- the share of its brightest line light (top 10%)
    whose colour already sits on the OIII (cyan) side, weighted by lightness (OKLab). Owner 2026-12-01: "The node
    just has to adapt" (no per-photo overrides). Measured: NGC 6871 / NGC 7000 / M 8 / NGC 6605 0.0-0.7%,
    IC 434 2.9%, the Veil 10.3% ("It already comes in colorful"), M 27 51%, the Skull 86%."""
    L = D["Lst"]
    ok = _oklab(L.reshape(-1, 3)).reshape(L.shape)
    y = np.array([0.2126, 0.7152, 0.0722]) @ (D["A"] / D["A"].sum(0))
    tot = D["cs"][..., 0] * y[0] + D["cs"][..., 1] * y[1]
    sel = tot > np.percentile(tot, 90)
    sky = np.array([np.percentile(L[..., c], 20) for c in range(3)])
    sl = _oklab(sky[None, :])[0]
    hue = lambda v: (lambda d: d / np.linalg.norm(d))(_oklab((sky + 0.3 * np.asarray(v) / np.sum(v))[None, :])[0][1:] - sl[1:])
    ax = hue(PINK) - hue(CYAN)
    ax /= np.linalg.norm(ax)
    proj = ((ok[..., 1:] - sl[1:]) @ ax)[sel]
    w = np.clip(ok[..., 0] - sl[0], 0, None)[sel]
    return float((-proj[proj < 0] * w[proj < 0]).sum() / max((np.abs(proj) * w).sum(), 1e-12))


def colour_scale(share: float) -> float:
    """Full bend for a photo that is not yet colourful, COLOUR_MIN once it already is (COLOUR_FROM .. COLOUR_AT)."""
    return float(np.clip(1 - (1 - COLOUR_MIN) * (share - COLOUR_FROM) / (COLOUR_AT - COLOUR_FROM), COLOUR_MIN, 1))


def seen_gains_linear(D: dict, t: float = 0.3) -> tuple[float, float, float]:
    """seen_gains for the v14 line maps: the same OKLab pink/cyan balance, brought to SEEN_AIM by raising the
    weaker line only (at most GAIN_MAX)."""
    Lh = D["Lst"]
    y = np.array([0.2126, 0.7152, 0.0722]) @ (D["A"] / D["A"].sum(0))
    tot = D["cs"][..., 0] * y[0] + D["cs"][..., 1] * y[1]
    sel = tot > np.percentile(tot, 90)
    sky = np.array([np.percentile(Lh[..., c], 20) for c in range(3)])
    unit = lambda v: np.asarray(v, np.float64) / np.sum(v)
    sky_lab = _oklab(sky[None, :])[0]
    hue = lambda v: _oklab((sky + t * unit(v))[None, :])[0][1:] - sky_lab[1:]
    axis = hue(PINK) / np.linalg.norm(hue(PINK)) - hue(CYAN) / np.linalg.norm(hue(CYAN))
    axis /= np.linalg.norm(axis)

    def seen(hg: float, og: float) -> float:
        lab = _oklab(compose(D, t, og, hg)[sel])
        wgt = np.clip(lab[:, 0] - sky_lab[0], 0, None)
        proj = (lab[:, 1:] - sky_lab[1:]) @ axis * wgt
        pink, cyan = float(proj[proj > 0].sum()), float(-proj[proj < 0].sum())
        return (pink - cyan) / max(pink + cyan, 1e-12)

    v0 = seen(1.0, 1.0)
    raise_o = v0 > SEEN_AIM
    f = (lambda g: seen(1.0, g) - SEEN_AIM) if raise_o else (lambda g: SEEN_AIM - seen(g, 1.0))
    if f(GAIN_MAX) > 0:
        g = GAIN_MAX
    else:
        lo, hi = 1.0, GAIN_MAX
        for _ in range(7):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
        g = (lo + hi) / 2
    return (1.0, g, v0) if raise_o else (g, 1.0, v0)


def clean_leftover(L: np.ndarray, Lb: np.ndarray, A: np.ndarray, sky: np.ndarray, comp: np.ndarray,
                   keep_sigma: float = LEFTOVER_KEEP) -> tuple[np.ndarray, float]:
    """Remove the FINE part of what the two lines cannot explain (owner 2026-12-01: "if we remove both Ha/Hb
    and OIII from an image, what is even left?" -> "see how we can use it to help out"). Through the LP
    filter every photon came by one of the two windows, so colour off the hydrogen/OIII plane is not light:
    it is the green-purple colour mottle (the crunch's colour half) plus, at large scales, the two-line
    fit's own misfit (the capped hydrogen colour on the Helix). Only the part finer than keep_sigma is
    removed; the smooth part stays, so a misfit colour is never shifted. Measured on six LP targets: sky
    colour noise -16..-33% fine, -11..-38% mottle (4-32 px); the subject's colour moves dE 0.15-0.27
    (OKLab x100, a just-noticeable step is ~2). Removing ALL of it moved the Helix and IC 434 by dE 1.8.
    Returns (cleaned, share of the subject's light removed)."""
    R = ((L - sky).reshape(-1, 3) - comp.reshape(-1, 2) @ A.T).reshape(L.shape).astype(np.float32)
    fine = R - cv2.GaussianBlur(R, (0, 0), keep_sigma)
    tot = np.linalg.norm(L - sky, axis=2)
    s = tot > np.percentile(tot, 90)
    share = float(np.linalg.norm(fine[s]) / max(np.linalg.norm((L - sky)[s]), 1e-12))
    return np.clip(Lb - fine, 0, 1).astype(np.float32), round(share, 4)


def bend(L: np.ndarray, A: np.ndarray, sky: np.ndarray, t: float = 0.3, o3_gain: float = 1.5,
         smooth: float = 3.0, floor_sigma: float = 2.0, h_gain: float = 1.0,
         star: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(bent starless, components H x W x 2). t = 0 and both gains 1 return L unchanged."""
    comp, cs = line_light(L, A, sky, smooth, floor_sigma, star=star)
    unit = lambda v: np.asarray(v, np.float64) / np.sum(v)
    B = A.copy()
    B[:, 0] = h_gain * ((1 - t) * A[:, 0] + t * unit(PINK))
    B[:, 1] = o3_gain * ((1 - t) * A[:, 1] + t * unit(CYAN))
    out = np.clip(L + (cs.reshape(-1, 2) @ (B - A).T).reshape(L.shape), 0, 1)
    if KEEP_LUMINANCE:
        # COLOUR only (v9): each pixel keeps its brightness (OKLab L), so the chain's tone step decides
        # brightness exactly as without the node. v8 added the raised line's light; the tone solve then saw
        # the subject already bright (+0.339 >= +0.30 on NGC 6871), skipped its stretch (black 0.11, midtone
        # 0.485) and the picture came out dimmer and greyer (chroma 0.012 against 0.015 without the node).
        # v10: and never LESS colourful: the hue moves, the chroma is at least what the pixel had (v9 alone
        # paled NGC 6871's deep red toward pink and greyed red areas with cyan: chroma 0.013).
        a, b = _oklab(L.reshape(-1, 3)), _oklab(out.reshape(-1, 3))
        c0, c1 = np.hypot(a[:, 1], a[:, 2]), np.hypot(b[:, 1], b[:, 2])
        g = np.maximum(c0, c1) / np.maximum(c1, 1e-9)
        b[:, 0] = a[:, 0]
        b[:, 1:] *= g[:, None]
        out = _from_oklab(b).reshape(L.shape)
    return np.clip(out, 0, 1).astype(np.float32), comp


def is_dual_band(fits_path: Path) -> bool:
    try:
        return "LP" in str(fits.getheader(fits_path).get("FILTER", "")).upper()
    except Exception:                                                        # noqa: BLE001
        return False


def run(work: Path, label: str, t: float = 0.3, o3_gain: float | None = None, out: Path | None = None,
        jpg_dir: Path | None = None, jpg_name: str | None = None, filt: str = "auto",
        panels: bool = False, clean: bool = False, bright_override: float | None = None,
        colour_scale_on: bool = True, gains: tuple[float, float] | None = None) -> dict:
    """Bend <work>/starless_<label>_stretched.fits; write `out` (default: in place, the input kept as
    *_prebend.fits). Returns readings for the Pipelines view."""
    sl = work / f"starless_{label}_stretched.fits"
    lin_p, st_p = work / f"{label}_pccden.fits", work / f"{label}_stretched.fits"
    # filt: "auto" reads the master's FILTER; "dual" / "broad" say it outright (the setup's filter type,
    # or a mixed stack whose header names its minority filter: NGC 6871's says IRCUT, 777 of its 792
    # subs are LP, because the header comes from its pinned frame)
    dual = is_dual_band(lin_p) if filt == "auto" else filt == "dual"
    if not dual:
        return {"skipped": "broadband data (FILTER is not LP): no line windows to bend"}
    hdr = fits.getheader(sl)
    L = np.clip(_load(sl), 0, 1)
    A, sky, rd = columns(L, _load(lin_p), _load(st_p))
    # Owner 2026-11-30: "for very bright targets we might want to tone it down a little bit", then
    # "M27 needs the same treatment". One number per TARGET (not per region): the subject's PEAK, the
    # maximum of its starless luminance smoothed at sigma 8 (size-independent: a p99.5 of the frame
    # missed M 27, which is small). Measured: M 42 0.99, IC 434 0.96, M 27 0.84 (owner: tone down);
    # M 17 0.65, M 20 0.62, NGC 7000 0.46, the rest <= 0.42 (owner: fine at full). Full bend up to
    # BRIGHT_FROM, a quarter at BRIGHT_AT and above, linear between.
    bright = (float(bright_override) if bright_override is not None else
              float(cv2.GaussianBlur(np.ascontiguousarray(L.mean(-1)), (0, 0), 8).max()))
    tid = label[:-4] if label.endswith("full") else label
    owner = OWNER_SCALE.get(tid, 1.0)
    sp = work / f"starmask_{label}_stretched.fits"
    star = np.clip(_load(sp), 0, 1).mean(-1) if sp.exists() else None
    D = linear_lines(work, label) if (LINEAR_EXTRACT and sp.exists()) else None
    if D is not None:
        h_gain, a_o3, v_seen = seen_gains_linear(D, t)
        rd["hydrogen_from"] = "physical (v14: both lines extracted alike from the linear stack)"
    else:
        h_gain, a_o3, v_seen = seen_gains(L, A, sky, t, star=star)
    own = OWNER_GAIN.get(tid, {})
    h_gain = own.get("h", h_gain if "oiii" not in own else 1.0)
    o3_gain = own.get("oiii", o3_gain if o3_gain is not None else (a_o3 if "h" not in own else 1.0))
    if gains is not None:                                                   # the LINEAR placement uses v25's own gains
        h_gain, o3_gain = float(gains[0]), float(gains[1])
        rd["gains_from"] = "v25 (the Stretch-placement solve)"
    import os
    if os.environ.get("LINE_BEND_TEST_OIII"):                               # test sweeps only: no file edits mid-run
        o3_gain, own = float(os.environ["LINE_BEND_TEST_OIII"]), {"test": True}
    h_gain, o3_gain = min(h_gain, GAIN_MAX), min(o3_gain, GAIN_MAX)         # the owner's ceiling binds overrides too
    k = owner * float(np.clip(1 - (1 - BRIGHT_MIN) * (bright - BRIGHT_FROM) / (BRIGHT_AT - BRIGHT_FROM), BRIGHT_MIN, 1))
    if D is not None and colour_scale_on:                                   # v22: already colourful -> bend less
        share = already_colourful(D)
        rd.update({"already_colourful": round(share, 4), "colour_scale": round(colour_scale(share), 3)})
        k *= colour_scale(share)
    if os.environ.get("LINE_BEND_TEST_SCALE"):                              # test sweeps only
        k *= float(os.environ["LINE_BEND_TEST_SCALE"])
    t, o3_gain, h_gain = t * k, 1 + (o3_gain - 1) * k, 1 + (h_gain - 1) * k
    if D is not None:
        # v16: the change is made at half size by compose_hue and carried to full size as a change in colour
        # only (OKLab a, b), so the full-size pixels keep their own brightness and detail
        Bh = compose(D, t, o3_gain, h_gain)
        dab = _oklab(Bh.reshape(-1, 3)).reshape(Bh.shape)[..., 1:] - _oklab(D["Lst"].reshape(-1, 3)).reshape(Bh.shape)[..., 1:]
        dab = cv2.resize(dab.astype(np.float32), (L.shape[1], L.shape[0]), interpolation=cv2.INTER_LINEAR)
        lab = _oklab(L.reshape(-1, 3)).reshape(L.shape)
        lab[..., 1:] += dab
        Lb = np.clip(_from_oklab(lab.reshape(-1, 3)).reshape(L.shape), 0, 1).astype(np.float32)
        comp = cv2.resize(D["cs"], (L.shape[1], L.shape[0]), interpolation=cv2.INTER_LINEAR)
        comp = comp if not clean else bend(L, A, sky, 0.0, 1.0, star=star)[1]   # the leftover is a stretched-space measure
    else:
        Lb, comp = bend(L, A, sky, t, o3_gain, h_gain=h_gain, star=star)
    if clean:
        Lb, rd["leftover_removed"] = clean_leftover(L, Lb, A, sky, comp)
    rd.update({"version": VERSION, "subject_brightness": round(bright, 3), "bright_scale": round(k, 3), "owner_scale": owner,
               "t": round(t, 3), "oiii_gain": round(o3_gain, 3), "h_gain": round(h_gain, 3),
               "balance_seen_before": round(v_seen, 4),
               "gains_from": "v25 (the Stretch-placement solve)" if gains is not None else ("owner" if own else "adaptive"),
               "mean_shift": float(np.abs(Lb - L).mean().round(5)),
               "max_shift": float(np.abs(Lb - L).max().round(4))})
    if out is None:
        keep = sl.with_name(sl.stem + "_prebend.fits")
        if not keep.exists():
            sl.replace(keep)
        out = sl
    hdr["HISTORY"] = f"line_bend v{VERSION}: t={t} oiii={o3_gain} h={h_gain} hydrogen {rd['hydrogen_from']}"
    fits.writeto(out, np.moveaxis(Lb, -1, 0), hdr, overwrite=True)
    if jpg_dir is not None:
        S = np.clip(_load(work / f"starmask_{label}_stretched.fits"), 0, 1)
        scr = lambda a: 1 - (1 - a) * (1 - S)
        u8 = lambda a: (np.clip(a, 0, 1)[::-1, :, ::-1] * 255).astype(np.uint8)
        name = jpg_name or label
        jpg_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(jpg_dir / f"{name}_1_original.jpg"), u8(scr(L)), [cv2.IMWRITE_JPEG_QUALITY, 92])
        cv2.imwrite(str(jpg_dir / f"{name}_2_line_bend.jpg"), u8(scr(Lb)), [cv2.IMWRITE_JPEG_QUALITY, 92])
        if panels:                      # original | hydrogen only | OIII only | bent (the owner's 4-panel view)
            def mono(k):
                x = cv2.GaussianBlur(np.ascontiguousarray(comp[..., k]), (0, 0), 1.5)
                f = x[x < np.percentile(x, 50)]; med = np.median(f); top = np.percentile(x, 99.8) - med
                y = np.clip(np.arcsinh(8 * np.clip(x - med, 0, None) / max(top, 1e-6)) / np.arcsinh(8), 0, 1)
                return np.dstack([y, y, y])
            tiles = []
            for img, lab in ((scr(L), "original"), (mono(0), "hydrogen only"), (mono(1), "OIII only"),
                             (scr(Lb), f"dual-band bias (t {t:.2f}, H x{h_gain:.2f}, OIII x{o3_gain:.2f})")):
                u = np.ascontiguousarray(u8(img))
                cv2.putText(u, lab, (12, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
                tiles.append(np.hstack([u, np.full((u.shape[0], 8, 3), 90, np.uint8)]))
            cv2.imwrite(str(jpg_dir / f"{name}_split.jpg"), cv2.resize(np.hstack(tiles), None, fx=0.4, fy=0.4,
                        interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 90])
    return rd


def _quick_inverse(img_stretched: np.ndarray, lin_linear: np.ndarray) -> np.ndarray:
    """EXACT inverse of `_quick_stretch` for a picture in its space: luma through the inverse MTF, colour
    ratios kept.  Unlike a quantile LUT this resolves every pixel, so a faint line's change is not rounded
    away by the sparse tail of the histogram (the v25 linear placement's first A collapsed to ~1% of the
    subject that way)."""
    y = np.clip(np.asarray(lin_linear, np.float32), 0, None).mean(-1)
    med = float(np.median(y))
    mad = 1.4826 * float(np.median(np.abs(y - med)))
    lo = max(med - 2.8 * mad, 0.0)
    span = max(1.0 - lo, 1e-9)
    x = np.clip((y - lo) / span, 0, 1)
    m = float(np.median(x))
    mid = float(np.clip((m * (0.2 - 1)) / (2 * 0.2 * m - 0.2 - m), 1e-7, 1 - 1e-7))
    def inv_mtf(v):
        v = np.clip(np.asarray(v, np.float32), 0, 1)
        return v if abs(mid - 0.5) < 1e-9 else np.clip(v * mid / (v * (2 * mid - 1) - (mid - 1)), 0, 1)
    src = np.clip(np.asarray(img_stretched, np.float32), 0, None)
    lb = src.mean(-1) if src.ndim == 3 else src
    y_lin = lo + inv_mtf(lb) * span
    if src.ndim == 2:
        return np.clip(y_lin, 0, None).astype(np.float32)
    ratio = src / np.maximum(lb[..., None], 1e-8)
    return np.clip(ratio * y_lin[..., None], 0, None).astype(np.float32)


def into_linear(work: Path, label: str, starless: Path, out: Path, t: float = 0.3, clean: bool = False,
                bright_override: float | None = None, colour_scale_on: bool = True,
                gains: tuple[float, float] | None = None, exact: bool = False) -> dict:
    """The node IN the chain (--line-bend in presets/run_galaxy_protected.py, default off): bend the stretched
    starless, where the two-line colour model holds, and carry only the CHANGE back to the chain's linear
    starless (`starless`, the layer the finisher gets) through StarNet's own stretch between the two. That
    stretch is a per-pixel curve per channel (NGC 6871: median 1e-4 off one monotone curve), so its inverse
    is a lookup; a pixel the bend does not touch is left exactly as it was."""
    import os, time
    sl_st = work / f"starless_{label}_stretched.fits"
    lin_ref = work / f"{label}_prot_starless.fits"                   # the linear twin of sl_st
    td = Path(out).parent / f"_lb_bent_{os.getpid()}_{time.time_ns() // 1_000_000}"
    try:
        td.mkdir(parents=True, exist_ok=True)
        bent = td / "bent.fits"
        rd = run(work, label, t=t, out=bent, clean=clean, bright_override=bright_override,
                 colour_scale_on=colour_scale_on, gains=gains)
        if "skipped" in rd:
            return rd
        y0 = _load(sl_st); y1 = _load(bent)
    finally:
        shutil.rmtree(td, ignore_errors=True)
    x_ref = _load(lin_ref); cur = _load(starless)
    if exact:
        # The quick work's own stretch is known exactly, so its inverse is analytic.  A is the node's bent
        # picture carried back to LINEAR with every pixel's colour ratio kept (the LINEAR placement's A).
        res = _quick_inverse(y1, x_ref)
    else:
        res = np.empty_like(cur)
        for c in range(3):
            x, y = x_ref[::3, ::3, c].ravel().astype(np.float64), y0[::3, ::3, c].ravel().astype(np.float64)
            o = np.argsort(y); ys, xs = y[o], x[o]
            q = np.linspace(0, 1, 801)
            yb = np.quantile(ys, q); xb = np.maximum.accumulate(np.interp(q, np.linspace(0, 1, len(xs)), xs))
            yb, idx = np.unique(yb, return_index=True); xb = xb[idx]
            inv = lambda v: np.interp(v, yb, xb)
            res[..., c] = cur[..., c] + (inv(y1[..., c]) - inv(y0[..., c]))
    hdr = fits.getheader(starless)
    hdr["HISTORY"] = f"line_bend v{VERSION} into_linear: H x{rd['h_gain']} OIII x{rd['oiii_gain']} t {rd['t']}"
    fits.writeto(out, np.moveaxis(np.clip(res, 0, None).astype(np.float32), -1, 0), hdr, overwrite=True)
    rd["into_linear"] = str(out)
    return rd


LINE_NOISE_K = 4.5           # line light counts above this many x its own pixel noise (see line_coverage)
COVER_FIT_DN = 0.40          # the linear GraXpert strength WIDE_COVER / LINE_NOISE_K were fitted at (nebula class)


def line_coverage(work: Path, label: str, linear_dn: float = COVER_FIT_DN) -> float:
    """Share of the frame where emission-line light stands above its own noise (quarter size). Owner
    2026-12-01: the brighter tone is "for all big frame nebula"; this measures "big frame" (m8 0.33,
    ngc7000 0.31, ngc6871 0.22, the Veil 0.20 against m27 0.01, ngc281 0.02, m17 0.03). Background glow
    cannot fake it the way a plain brightness threshold could (that read NGC 246's edge arcs as nebula)."""
    q = lambda p: np.moveaxis(np.asarray(fits.getdata(p, memmap=True)[:, ::4, ::4], np.float32), 0, -1)
    L = np.clip(q(work / f"starless_{label}_stretched.fits"), 0, 1)
    A, sky, _ = columns(L, q(work / f"{label}_pccden.fits"), q(work / f"{label}_stretched.fits"))
    _, cs = line_light(L, A, sky, smooth=0.75)
    y = np.array([0.2126, 0.7152, 0.0722]) @ (A / A.sum(0))
    tot = np.ascontiguousarray(cs[..., 0] * y[0] + cs[..., 1] * y[1], np.float32)
    # ABOVE ITS OWN NOISE (2026-12-02): the fixed 0.01 let the dual-band sky's colour mottle count as line
    # light -- on 12-02's files M 27 0.33, NGC 281 0.34, M 17 0.34, NGC 246 0.40 all read "big frame", and
    # NGC 246 (a small planetary) got sky 0.10 / +0.47: lifted, blue-purple mottle everywhere. The threshold
    # is now LINE_NOISE_K x the map's own pixel noise (MAD of its 4-px high-pass): m8 0.37, ngc7000 0.36,
    # ngc6871 0.28, the Veil 0.15 against m27 0.00, ngc281 0.01, m17 0.02, ngc246 0.05 (WIDE_COVER 0.09).
    hp = tot - cv2.GaussianBlur(tot, (0, 0), 4)
    nz = 1.4826 * float(np.median(np.abs(hp - np.median(hp))))
    nz *= _noise_to_fit(work, label, linear_dn)
    return float(np.mean(cv2.GaussianBlur(tot, (0, 0), 2) > max(0.01, LINE_NOISE_K * nz)))


def _noise_to_fit(work: Path, label: str, s: float) -> float:
    """ANCHORED TO THE STACK (owner 2026-12-03, GraXpert moved to the linear data: 0.40 -> 0.80). "Above its own
    noise" read the cleaner map as MORE nebula -- NGC 6823 7% -> 17%, past WIDE_COVER, and the big-frame tone lifted
    it ~2x into pastel. The thresholds were fitted at COVER_FIT_DN, so the noise is put back to what that strength
    would have left. GraXpert's strength is a straight blend, r(s) = (1 - s) + s*k (k: what its full pass keeps),
    and r is measured here per photo as pccden/pcc sky noise; then r_fit = (1 - s_fit) + s_fit*k. At the fitted
    strength the factor is exactly 1, so every photo rendered at 0.40 reads the same coverage as before."""
    if abs(s - COVER_FIT_DN) < 1e-6 or s <= 0:
        return 1.0
    anc = work / f"{label}_noise_anchor.json"
    if anc.exists():
        # exact: the line-light noise the fit strength would have left, from the blend (run_galaxy_protected)
        try:
            return float(json.loads(anc.read_text(encoding="utf-8")).get("chroma", 1.0))
        except (OSError, ValueError):
            pass
    a, b = work / f"{label}_pcc.fits", work / f"{label}_pccden.fits"
    if not (a.exists() and b.exists()):
        return 1.0

    def sky_nz(p):
        d = np.asarray(fits.getdata(p, memmap=True)[:, ::4, ::4], np.float32).mean(0)
        hp = d - cv2.GaussianBlur(d, (0, 0), 4)
        hs = hp[d <= np.percentile(d, 40)]
        return 1.4826 * float(np.median(np.abs(hs - np.median(hs))))
    r = sky_nz(b) / max(sky_nz(a), 1e-12)
    k = float(np.clip((r - (1 - s)) / s, 0, 1))
    r_fit = (1 - COVER_FIT_DN) + COVER_FIT_DN * k
    return r_fit / max(r, 1e-6)


def finish_dab(work: Path, label: str, t: float = 0.3) -> tuple[np.ndarray | None, dict]:
    """v25 (owner 2026-12-01: the tuner and the render must agree -- the node's change applied BEFORE the finisher
    was amplified x1.56 by its saturation, so every tuner setting landed "off"). The node's colour change as an
    OKLab (a, b) delta at half size, TOP-DOWN (the finisher's orientation), for uniform_noise --dualband-dab to add
    to the finished starless picture just before the stars are screened back -- exactly what the tuner shows.
    Same gains as run(): the balancer, the brightness scale, the colourfulness scale, owner overrides."""
    lin_p = work / f"{label}_pccden.fits"
    if not is_dual_band(lin_p):
        return None, {"skipped": "broadband data (FILTER is not LP)"}
    D = linear_lines(work, label)
    L = D["Lst"]
    bright = float(cv2.GaussianBlur(np.ascontiguousarray(L.mean(-1)), (0, 0), 4).max())
    tid = label[:-4] if label.endswith("full") else label
    owner = OWNER_SCALE.get(tid, 1.0)
    hg, og, v0 = seen_gains_linear(D, t)
    own = OWNER_GAIN.get(tid, {})
    hg, og = own.get("h", hg), own.get("oiii", og)
    import os
    if os.environ.get("LINE_BEND_TEST_OIII"):
        og = float(os.environ["LINE_BEND_TEST_OIII"])
    hg, og = min(hg, GAIN_MAX), min(og, GAIN_MAX)
    share = already_colourful(D)
    k = owner * colour_scale(share) * float(np.clip(1 - (1 - BRIGHT_MIN) * (bright - BRIGHT_FROM) / (BRIGHT_AT - BRIGHT_FROM), BRIGHT_MIN, 1))
    if os.environ.get("LINE_BEND_TEST_SCALE"):
        k *= float(os.environ["LINE_BEND_TEST_SCALE"])
    tt, og, hg = t * k, 1 + (og - 1) * k, 1 + (hg - 1) * k
    bent = compose(D, tt, og, hg)
    dab = _oklab(bent.reshape(-1, 3)).reshape(bent.shape)[..., 1:] - _oklab(L.reshape(-1, 3)).reshape(L.shape)[..., 1:]
    rd = {"version": VERSION, "t": round(tt, 3), "oiii_gain": round(og, 3), "h_gain": round(hg, 3),
          "already_colourful": round(share, 4), "colour_scale": round(colour_scale(share), 3),
          "subject_brightness": round(bright, 3), "balance_seen_before": round(v0, 4), "applied": "finisher, before the stars"}
    return np.ascontiguousarray(dab[::-1]).astype(np.float32), rd


CYAN_BAND = (0.08, 0.20)   # v26: the finished nebula's cyan share (tools/look_design.py) that reference photographers keep:
                           # IC 434 0.20, M 27 0.18, Helix 0.16, Veil 0.23, Wizard 0.075, M 8/M 20 0.004-0.06, M 42 0.03
                           # (APOD references, 12-01). Inside the band the photo keeps its true colour balance.


def line_pack(work: Path, label: str) -> dict | None:
    """What the finisher needs to solve and apply the node itself (v26): the half-size line maps, the local stretch
    slope, the stretched starless and the line columns, TOP-DOWN (the finisher's orientation)."""
    if not is_dual_band(work / f"{label}_pccden.fits"):
        return None
    D = linear_lines(work, label)
    L = D["Lst"]
    bright = float(cv2.GaussianBlur(np.ascontiguousarray(L.mean(-1)), (0, 0), 4).max())
    k = float(np.clip(1 - (1 - BRIGHT_MIN) * (bright - BRIGHT_FROM) / (BRIGHT_AT - BRIGHT_FROM), BRIGHT_MIN, 1))
    return {"Lst": np.ascontiguousarray(L[::-1]), "cs": np.ascontiguousarray(D["cs"][::-1]),
            "s": np.ascontiguousarray(D["s"][::-1]), "A": D["A"], "t": 0.3 * k, "bright": bright,
            "tid": label[:-4] if label.endswith("full") else label}


def solve_in_finisher(out: np.ndarray, P: dict, band: tuple = CYAN_BAND) -> tuple[np.ndarray, dict]:
    """v26 (owner 2026-12-01: "all I want is a balanced picture of red and blue"): on the FINISHED starless picture
    (top-down RGB 0..1) raise the weaker line until the nebula's cyan share (tools/look_design.measure, the same
    number measured on the reference photos) is inside `band`; a photo already inside keeps its true colours (gains
    1, only the small hue bend). Returns (picture with the change, readings)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
    from look_design import measure
    D = {k: P[k] for k in ("Lst", "cs", "s", "A")}
    t = float(P["t"])
    base = _oklab(D["Lst"].reshape(-1, 3)).reshape(D["Lst"].shape)[..., 1:]
    big = _oklab(np.clip(out, 0, 1).reshape(-1, 3)).reshape(out.shape)

    def apply(og: float, hg: float) -> np.ndarray:
        bent = compose(D, t, og, hg)
        dab = _oklab(bent.reshape(-1, 3)).reshape(bent.shape)[..., 1:] - base
        lab = big.copy()
        lab[..., 1:] += cv2.resize(dab.astype(np.float32), (out.shape[1], out.shape[0]), interpolation=cv2.INTER_LINEAR)
        return np.clip(_from_oklab(lab.reshape(-1, 3)).reshape(out.shape), 0, 1).astype(np.float32)

    def cyan(img: np.ndarray) -> float:
        return float(measure((np.clip(img, 0, 1)[..., ::-1] * 255).astype(np.uint8), max_side=900)["cyan"])

    c0 = cyan(apply(1.0, 1.0))
    og = hg = 1.0
    import os
    if os.environ.get("LINE_BEND_TEST_OIII"):                    # calibration sweeps only: a fixed OIII gain
        og = float(os.environ["LINE_BEND_TEST_OIII"])
    elif c0 < band[0] or c0 > band[1]:
        goal, raise_o = (band[0], True) if c0 < band[0] else (band[1], False)
        f = (lambda g: cyan(apply(g, 1.0)) - goal) if raise_o else (lambda g: goal - cyan(apply(1.0, g)))
        if f(GAIN_MAX) < 0:
            g = GAIN_MAX
        else:
            lo, hi = 1.0, GAIN_MAX
            for _ in range(7):
                mid = (lo + hi) / 2
                lo, hi = (lo, mid) if f(mid) >= 0 else (mid, hi)
            g = (lo + hi) / 2
        og, hg = (g, 1.0) if raise_o else (1.0, g)
    # the owner's word for this target wins over the band (v28, owner 2026-12-12 on M 8: "a bit too much blue inside
    # the lagoon nebula"): the v26 solve never read OWNER_GAIN, so an override had no way in on the linear placement
    own = OWNER_GAIN.get(str(P.get("tid", "")), {})
    if own and not os.environ.get("LINE_BEND_TEST_OIII"):
        og, hg = min(float(own.get("oiii", og)), GAIN_MAX), min(float(own.get("h", hg)), GAIN_MAX)
    res = apply(og, hg)
    bal = blue_balance(res, D)
    if bal["shift"] > 0:
        res = bal.pop("picture")
    else:
        bal.pop("picture", None)
    return res, {"version": VERSION, "cyan_before": round(c0, 3), "cyan_after": round(cyan(res), 3), "band": list(band),
                 "oiii_gain": round(og, 3), "h_gain": round(hg, 3), "t": round(t, 3), "blue_balance": bal}


# FENCEPOST (owner 2026-12-03, NGC 7000 against the Sky & Telescope Cygnus Wall: "pushing the blue up will help balance
# it out between blue and red"; "try to get close to the color"): the nebula's blue/red balance, as the median CIE b*
# of the brighter half of the finished starless picture. The reference reads 2.3; ours read 8.6 with the node off --
# the yellow comes in at the stretch (+2.8) and the tone curve (+3.8), not from the lines (OIII x2.5 changed nothing:
# NGC 7000's OIII map is near zero). One anchor so far; add one per owner verdict.
BLUE_BALANCE_B = 2.3


def blue_balance(rgb: np.ndarray, D: dict, target: float = BLUE_BALANCE_B) -> dict:
    """Lower b* (yellow -> blue) in proportion to each pixel's own line light until the brighter half's median b*
    reaches `target`; pictures already at or below it are untouched. The same rule at every pixel (weighted by the
    nebula's emission, as the node's colour change itself is), brightness kept."""
    x = np.clip(rgb, 0, 1).astype(np.float32)
    lab = cv2.cvtColor(np.ascontiguousarray(x[..., ::-1]), cv2.COLOR_BGR2Lab)
    L, b = lab[..., 0], lab[..., 2]
    half = cv2.GaussianBlur(L, (0, 0), 6) > np.percentile(L, 50)
    b0 = float(np.median(b[half]))
    out = {"b_before": round(b0, 2), "target": target, "shift": 0.0}
    if b0 <= target:
        return out
    tot = np.ascontiguousarray(D["cs"][..., 0] + D["cs"][..., 1], np.float32)
    w = cv2.resize(cv2.GaussianBlur(tot, (0, 0), 4), (x.shape[1], x.shape[0]), interpolation=cv2.INTER_LINEAR)
    w = np.clip(w / max(float(np.percentile(w, 95)), 1e-9), 0, 1)
    wm = float(np.median(w[half])) or 1.0
    shift = (b0 - target) / wm                       # the brighter half's median reaches the target
    lab[..., 2] = b - shift * w
    res = cv2.cvtColor(lab, cv2.COLOR_Lab2BGR)[..., ::-1]
    out.update(shift=round(shift, 2), b_after=round(float(np.median(lab[..., 2][half])), 2),
               picture=np.clip(res, 0, 1).astype(np.float32))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("work", type=Path)
    ap.add_argument("label")
    ap.add_argument("--t", type=float, default=0.3, help="how far each line's colour bends (0 = none)")
    ap.add_argument("--oiii", type=float, default=None, help="OIII gain (default: the adaptive rule)")
    ap.add_argument("--out", type=Path, help="write here instead of in place")
    ap.add_argument("--jpg", type=Path, help="also write original/bent JPGs (stars on) into this folder")
    ap.add_argument("--name", help="JPG name prefix")
    ap.add_argument("--filter", choices=("auto", "dual", "broad"), default="auto",
                    help="auto = the master's FILTER keyword; dual / broad = say it outright")
    ap.add_argument("--panels", action="store_true", help="also the 4-panel original | H | OIII | bent JPG")
    ap.add_argument("--clean-leftover", action="store_true",
                    help="also remove the fine colour mottle the two lines cannot explain (under test)")
    ap.add_argument("--into-linear", type=Path, metavar="STARLESS",
                    help="the chain's mode: bend, and write the change onto this LINEAR starless at --out")
    ap.add_argument("--coverage", action="store_true", help="print line_coverage and stop")
    ap.add_argument("--taps", nargs="?", const=".", metavar="DIR",
                    help="write the LINEAR HC / OC channels (<label>_HC.fits, <label>_OC.fits) into DIR and stop")
    ap.add_argument("--linear-denoise", type=float, default=COVER_FIT_DN,
                    help="the linear GraXpert strength this frame got (coverage is anchored to COVER_FIT_DN)")
    ap.add_argument("--dab", type=Path, metavar="NPY", help="write the colour change for uniform_noise --dualband-dab")
    a = ap.parse_args()
    if a.dab:
        P = line_pack(a.work, a.label)                 # v26: the finisher solves and applies it (solve_in_finisher)
        if P is not None:
            np.savez(a.dab, **{k: (np.asarray(v) if not np.isscalar(v) else np.array(v)) for k, v in P.items()})
            print(json.dumps({"version": VERSION, "pack": str(a.dab), "t": round(P["t"], 3), "subject_brightness": round(P["bright"], 3)}))
        else:
            print(json.dumps({"skipped": "broadband data (FILTER is not LP)"}))
        return 0
    if a.coverage:
        print(json.dumps({"line_coverage": round(line_coverage(a.work, a.label, a.linear_denoise), 4)}))
        return 0
    if a.taps is not None:
        d = a.work if a.taps in ("", ".") else Path(a.taps)
        print(json.dumps(write_taps(a.work, a.label, out_dir=d)))
        return 0
    if a.into_linear:
        print(json.dumps(into_linear(a.work, a.label, a.into_linear, a.out, a.t, a.clean_leftover)))
        return 0
    rd = run(a.work, a.label, a.t, a.oiii, a.out, a.jpg, a.name, a.filter, a.panels, a.clean_leftover)
    print(json.dumps(rd))
    return 0


if __name__ == "__main__":
    sys.exit(main())
