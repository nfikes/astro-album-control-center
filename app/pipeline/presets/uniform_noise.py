#!/usr/bin/env python3
"""Bring the WHOLE frame to one measured noise level.

The target is not "less noise" but "the same noise everywhere", and the
level to match is the one the data already achieves at its best point: the
galaxy centre of the UNDENOISED image, where the most photons landed.

That fixes every free parameter. Given a local noise map sigma(x,y) and a
target C, blending `out = (1-w)*orig + w*smooth` leaves residual noise of
roughly sigma*(1-w) in the fine band, so holding it at C requires

    w = 1 - C / sigma(x,y)        clipped to [0, 1]

There is no floor, ceiling, percentile or threshold to choose. Regions
already at or below C get w = 0 and are untouched; noisier regions get
exactly enough smoothing to reach C and no more.

Because w is a continuous function of a smoothly-varying sigma map, the
result cannot contain a step: a discontinuity in the output would require
a discontinuity in measured noise, and the map is Gaussian-smoothed. Any
seam that survives is therefore evidence the sigma map is wrong, not that
the blend is — which makes the failure mode diagnosable instead of a
matter of taste.

Stars are excluded from the measurement and filled by a weighted Gaussian:
a star is signal, and letting one into the window inflates sigma there and
would over-smooth exactly where detail matters.

Usage:
  python uniform_noise.py <starless> <stars> <out.jpg> [--target-from centre]
                          [--dump-mask m.png] [--dump-sigma s.png]
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parent))
from mid_scale import attenuate_mid          # noqa: E402


def load(p: Path) -> np.ndarray:
    if p.suffix.lower() in (".fits", ".fit"):
        from astropy.io import fits
        d = fits.getdata(str(p)).astype(np.float32)
        if d.ndim == 3:
            d = np.moveaxis(d, 0, -1)[..., ::-1]
        else:
            d = np.dstack([d] * 3)
        if d.max() > 5:
            d /= 65535.0
        return np.clip(d[::-1], 0, 1)
    im = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise SystemExit(f"unreadable: {p}")
    return im.astype(np.float32) / 255.0


def mtf(x, lo, m):
    y = np.clip((x - lo) / max(1.0 - lo, 1e-9), 0, 1)
    return y if abs(m - 0.5) < 1e-9 else ((m - 1) * y) / ((2 * m - 1) * y - m)


def sigma_map(g: np.ndarray, win: float, star_k: int = 11):
    """Local fine-band noise, stars excluded and gaps interpolated."""
    hp = g - cv2.GaussianBlur(g, (0, 0), 3)
    mad = 1.4826 * float(np.median(np.abs(hp - np.median(hp))))
    keep = (cv2.dilate((np.abs(hp) > 4 * max(mad, 1e-9)).astype(np.uint8),
                       np.ones((star_k, star_k), np.uint8)) == 0
            ).astype(np.float32)
    s = win / 3.0
    num = cv2.GaussianBlur(hp * hp * keep, (0, 0), s)
    den = cv2.GaussianBlur(keep, (0, 0), s)
    return np.sqrt(np.maximum(num / np.maximum(den, 1e-6), 0.0)), keep


def highlight_expand(img, pivot, gain, knee=0.06, centre=0.0):
    """Brightness-DEPENDENT contrast, expanding ABOUT a centre, not upward.

    Every other knob in this chain is global. Measured on M 8 at 6h48m against
    a 32-inch reference of the same field (experiments/core_ref), the only
    global knob that widened the core also cost the outskirts in proportion:
    --tone-midtone 0.60 bought +38% core detail for -14% of the outer
    nebulosity. The core is not clipped — no pixel reaches 0.90 — it is
    COMPRESSED.

    THE FIRST VERSION OF THIS FUNCTION WAS WRONG and the harness caught it.
    It expanded upward from the pivot, which pushes the brightest tones into
    the 1.0 ceiling and COMPRESSES them: qc_report A2 (top-10% gradation)
    fell from 0.0560 to 0.0151 at gain 1.8, and D2 failed at 28-54 px because
    a lifted starless layer saturates the stars screened over it. Expanding
    toward a ceiling cannot widen the thing it is pressing against. That is
    also why --tone-midtone works at all: it DARKENS, and the headroom it
    opens is what the core then spreads into.

    So this expands about `centre`: below it tones move down, above it up, and
    below `pivot` nothing moves at all. Headroom is created rather than
    consumed. `knee` blends the effect in above the pivot so the join has no
    slope break. Applied to LUMINANCE with channel ratios re-imposed, for the
    reason colour_preserve exists.
    """
    if pivot <= 0 or gain <= 1.0:
        return img
    c = centre if centre > 0 else pivot + 0.20
    g = img.mean(axis=2) if img.ndim == 3 else img
    t = np.clip((g - pivot) / max(knee, 1e-6), 0.0, 1.0)
    w = t * t * (3.0 - 2.0 * t)                 # smoothstep: C1 at the join
    y = c + (g - c) * (1.0 + (gain - 1.0) * w)
    # Never let the expansion itself darken below the pivot, which is the one
    # promise this function makes.
    y = np.where(g <= pivot, g, y)
    y = np.clip(y, 0.0, 1.0)
    if img.ndim != 3:
        return y.astype(np.float32)
    ratio = y / np.maximum(g, 1e-8)
    return np.clip(img * ratio[..., None], 0.0, 1.0).astype(np.float32)


def blowout_detail(top: float) -> tuple[float, str]:
    """Blowout's detail gain from the owner's fenceposts: linear in the core's brightness `top` between anchors,
    flat past the end ones. data/blowout_anchors.json {"anchors": [{"target", "top", "detail", ...}]}."""
    import json as _json
    p = Path(__file__).resolve().parents[2] / "data" / "blowout_anchors.json"
    try:
        an = sorted(((float(x["top"]), float(x["detail"])) for x in _json.loads(p.read_text(encoding="utf-8"))["anchors"]))
    except (OSError, ValueError, KeyError, TypeError):
        an = []
    if len(an) < 2:
        return 2.5, "2.5 (no fencepost curve)"
    return float(np.interp(top, [t for t, _ in an], [d for _, d in an])), f"fencepost curve, {len(an)} anchors"


def core_hdr(img, black, midtone, knee_out, ratio, sigma, peak_out=0.0, detail=1.0):
    """Compress the LARGE-SCALE brightness of a core brighter than the tone
    curve can hold, keeping its fine structure. M 42 (2026-11-23): one curve
    rendered the Huygens region as a flat pale plate (core detail 0.96 vs
    1.90 at a gentler midtone, which then lost a third of the faint nebula).

    Base/detail split in log luminance: an edge-aware (bilateral) base at
    1/4 scale; where the base sits above the input that the curve maps to
    `knee_out`, its excess is scaled by `ratio`. The correction is a single
    gain per pixel, applied to all three channels (colour ratios kept), and
    it is exactly 1 below the knee, so sky and faint nebula cannot change.
    Run on the STARLESS layer, so no star gets a halo."""
    g = img.mean(axis=2) if img.ndim == 3 else img
    h, w = g.shape
    xs = np.linspace(0.0, 1.0, 4097)
    knee_in = float(np.interp(knee_out, mtf(xs, black, midtone), xs))
    eps = 1e-4
    lg = np.log(np.clip(g, 0.0, None) + eps).astype(np.float32)
    small = cv2.resize(lg, (max(w // 4, 1), max(h // 4, 1)), interpolation=cv2.INTER_AREA)
    base = cv2.bilateralFilter(small, -1, 0.4, max(sigma / 4.0, 1.0))
    lk = np.log(knee_in + eps)
    e = np.maximum(base - lk, 0.0)
    emax = float(np.percentile(e, 99.95))
    if peak_out > 0:
        # SOFT SHOULDER (owner, 2026-11-23: the fixed ratio looked flat; the
        # old bright core "popped"). Slope 1 at the knee, so the ramp toward
        # the centre carries on unbroken, bending over so the brightest base
        # lands at `peak_out` instead of a plate: e' = E (1 - exp(-e / E)).
        tgt = float(np.log(np.interp(peak_out, mtf(xs, black, midtone), xs) + eps)) - lk
        if 0 < tgt < emax:
            lo_e, hi_e = tgt, 1e3
            for _ in range(80):
                mid_e = 0.5 * (lo_e + hi_e)
                if mid_e * (1 - np.exp(-emax / mid_e)) > tgt:
                    hi_e = mid_e
                else:
                    lo_e = mid_e
            E = 0.5 * (lo_e + hi_e)
            corr = E * (1.0 - np.exp(-e / E)) - e
        else:
            corr = np.zeros_like(e)
        mode = f"shoulder to peak {peak_out:.2f}"
    else:
        corr = -(1.0 - ratio) * e
        mode = f"ratio {ratio:.2f}"
    up = lambda z: cv2.resize(z.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    corr = np.minimum(cv2.GaussianBlur(up(corr), (0, 0), 2.0), 0.0)
    if detail != 1.0 and emax > 0:
        # Detail gain where the base was compressed: the top of the curve is
        # where fine structure is squeezed, so give it back there only.
        wgt = np.clip(cv2.GaussianBlur(up(e / emax), (0, 0), 2.0), 0.0, 1.0)
        corr = corr + (detail - 1.0) * wgt * (lg - up(base))
    k = np.exp(corr)
    print(f"core-hdr: knee {knee_out:.2f} out = {knee_in:.4f} in, {mode}, detail x{detail:.2f}, "
          f"sigma {sigma:.0f} px; {100 * (k < 0.99).mean():.2f}% of the frame dimmed, "
          f"deepest x{k.min():.3f}")
    return img * (k[..., None] if img.ndim == 3 else k)


def solve_disk_core(small, core_yx, black: float, target: float,
                    fallback: float) -> float:
    """Midtone that puts the subject's disk `target` of the core's height
    above sky. Scanned, not bisected; the ratio falls steadily with midtone
    on every galaxy measured (M 31 0.160 -> 0.125, M 81 0.130 -> 0.110 over
    midtone 0.42 -> 0.52)."""
    g = cv2.GaussianBlur(small.mean(axis=2), (0, 0), 2.5)
    sy, sx = core_yx
    sky = float(np.median(g[g <= np.percentile(g, 40)]))
    f = (g - sky) / max(float(g[sy, sx]) - sky, 1e-9)
    disk = (f >= 0.05) & (f <= 0.50)
    if disk.sum() < 50:
        print("tone: disk too small to measure — keeping --midtone")
        return fallback
    grid = np.linspace(0.30, 0.70, 41)
    vals = []
    for m in grid:
        t = cv2.GaussianBlur(mtf(small, black, m).mean(axis=2), (0, 0), 2.5)
        s0 = float(np.median(t[t <= np.percentile(t, 40)]))
        vals.append((float(np.median(t[disk])) - s0) / max(float(t[sy, sx]) - s0, 1e-9))
    j = int(np.argmin(np.abs(np.array(vals) - target)))
    print(f"tone: disk/core {vals[int(np.argmin(np.abs(grid - fallback)))]:.3f} at "
          f"--midtone {fallback:.2f}; solved midtone {grid[j]:.3f} -> "
          f"{vals[j]:.3f} (want {target:.3f})")
    return float(grid[j])


def _srgb_to_lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _lin_to_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055).astype(np.float32)


_LUMA_BGR = np.array([0.0722, 0.7152, 0.2126], np.float32)


GAMUT_KNEE = 1.0          # --gamut-knee (gamut.py); 1.0 = the old hard ease to the gamut edge


def _lin_saturate(bgr, k):
    """Push each pixel along its own line from grey in LINEAR light, luminance kept.
    Physically that line is the colour's direction: adding or removing white moves a
    colour along it, so its dominant wavelength stays put. A gain that would leave the
    gamut is eased to the edge along the same line instead of clipping per channel."""
    lin = _srgb_to_lin(bgr)
    Y = lin @ _LUMA_BGR
    d = lin - Y[..., None]
    with np.errstate(divide="ignore", invalid="ignore"):
        up = np.where(d > 1e-7, (1.0 - Y[..., None]) / d, np.inf)
        dn = np.where(d < -1e-7, Y[..., None] / -d, np.inf)
    kmax = np.minimum(up, dn).min(axis=-1)
    if GAMUT_KNEE < 1.0:                              # gamut.py: soft shoulder, the boost never pins at the edge
        import gamut
        kk = np.where(kmax >= 1.0, kmax * gamut.ease(np.asarray(k / np.maximum(kmax, 1e-12), np.float32), GAMUT_KNEE),
                      np.minimum(k, 1.0))
        return _lin_to_srgb(Y[..., None] + kk[..., None] * d), float((k > GAMUT_KNEE * kmax + 1e-6).mean())
    kk = np.minimum(k, np.maximum(kmax, 1.0))
    return _lin_to_srgb(Y[..., None] + kk[..., None] * d), float((k > kmax + 1e-6).mean())


def linear_saturation(out, lab, gain, wsat, boost: float = 1.0):
    """--sat-space linear. The gain map is the lab path's (same weighting, same map); its
    strength is scaled by measurement so the subject's mean CIELAB chroma comes out what
    the lab path gives it: the owner signed off 1.8's AMOUNT of colour, and only its
    direction changes."""
    rng = np.random.default_rng(0)
    idx = np.flatnonzero(wsat.ravel() > 0.3)
    if idx.size == 0:
        print("  saturation (linear light): no subject weight, nothing to do")
        return out
    idx = rng.choice(idx, size=min(300_000, idx.size), replace=False)
    px = out.reshape(-1, 3)[idx][None]
    g = gain.ravel()[idx][None]
    lab_s = lab.reshape(-1, 3)[idx][None].copy()
    lab_s[..., 1:] *= g[..., None]
    ref = np.clip(cv2.cvtColor(lab_s, cv2.COLOR_Lab2BGR), 0, 1)

    def chroma(bgr):
        L = cv2.cvtColor(bgr.astype(np.float32), cv2.COLOR_BGR2Lab)
        return float(np.hypot(L[..., 1], L[..., 2]).mean())

    target = chroma(ref) * boost             # boost > 1: more colour than the lab path (C15)
    lo, hi = 0.0, 4.0
    for _ in range(18):
        m = 0.5 * (lo + hi)
        if chroma(_lin_saturate(px, 1.0 + (g - 1.0) * m)[0]) < target:
            lo = m
        else:
            hi = m
    m = 0.5 * (lo + hi)
    res, eased = _lin_saturate(out, 1.0 + (gain - 1.0) * m)
    print(f"  saturation in linear light: gain x{m:.2f} gives the lab path's subject chroma "
          f"{target:.2f} (from {chroma(px):.2f}); {100 * eased:.2f}% of pixels eased at the gamut edge")
    return res


def _star_nebula(img: np.ndarray) -> tuple[float, float]:
    """(typical star peak over its local background, the nebula's bright level over the sky) on a
    display image at the shipped size: tools/star_nebula_ratio.py's measure, the same one the
    references were read with."""
    L = img.mean(axis=2)
    s = 1600.0 / max(L.shape)
    if s < 1:
        L = cv2.resize(L, (int(L.shape[1] * s), int(L.shape[0] * s)), interpolation=cv2.INTER_AREA)
    bg = cv2.medianBlur((np.clip(L, 0, 1) * 255).astype(np.uint8), 15).astype(np.float32) / 255.0
    exc = L - bg
    sig = 1.4826 * float(np.median(np.abs(exc - np.median(exc)))) or 1e-3
    pk = (exc == cv2.dilate(exc, np.ones((5, 5), np.uint8))) & (exc > 6 * sig)
    star = float(np.median(exc[pk])) if pk.any() else 0.0
    neb = float(np.percentile(bg, 99)) - float(np.percentile(bg, 10))
    return star, max(neb, 1e-3)


P_DIM_CROWDED, CROWD_FROM, CROWD_AT = 3.5, 0.05, 0.15   # star_balance: a crowded field may be dimmed further (anchor: NGC 6871 at 15% -> the owner's L^3.5)
P_LIFT, P_DIM = 0.6, 1.5        # the tuned curve's range (owner: "I don't want the stars to be too dim either")


def _star_peaks(stars: np.ndarray, n: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """The n brightest stars of the star layer: their peak pixels (rows, cols)."""
    sl = cv2.GaussianBlur(stars.mean(axis=2).astype(np.float32), (0, 0), 1.0)
    pk = (sl == cv2.dilate(sl, np.ones((9, 9), np.uint8))) & (sl > 0.02)
    ys, xs = np.nonzero(pk)
    if len(ys) == 0:
        return ys, xs
    top = np.argsort(sl[ys, xs])[::-1][:n]
    return ys[top], xs[top]


def _lab_L(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.clip(bgr, 0, 1).astype(np.float32).reshape(-1, 1, 3), cv2.COLOR_BGR2Lab)[:, 0, 0]   # the finisher works in BGR (load())


def star_floor(starless: np.ndarray, stars: np.ndarray, floor: float) -> np.ndarray:
    """The stars never end up dimmer than the owner's line (2026-11-29 album review, as anchor
    points: every nebula flagged "stars +" measured below 63 -- CIELAB L of the 100 brightest stars'
    peaks above the starless picture under them, tools/album_measure.py -- and every one called fine
    or great 65 or more). Measured here the same way on the screened picture; when short, ONE curve
    on the whole star layer, L -> L^p with p < 1 (faint stars and wings rise most, cores stay
    cores), p by bisection to just reach `floor`. Above the line it does nothing."""
    ys, xs = _star_peaks(stars)
    if len(ys) < 20:
        return stars
    base = _lab_L(starless[ys, xs])
    L = np.clip(stars.mean(axis=2), 0, 1)

    def peak(pw: float) -> float:
        f = np.power(np.maximum(L[ys, xs], 1e-6), pw - 1.0)
        s = np.clip(stars[ys, xs] * f[:, None], 0, 1)
        return float(np.median(_lab_L(1.0 - (1.0 - starless[ys, xs]) * (1.0 - s)) - base))

    p0 = peak(1.0)
    if p0 >= floor:
        print(f"  star floor: the brightest stars at L {p0:.1f} above their background (floor {floor:g}): kept")
        return stars
    lo, hi = P_LIFT, 1.0
    if peak(lo) < floor:
        pw = lo
    else:
        for _ in range(12):                                   # peak falls as p rises
            mid = 0.5 * (lo + hi)
            if peak(mid) >= floor:
                lo = mid
            else:
                hi = mid
        pw = lo
    f = np.power(np.maximum(L, 1e-6), pw - 1.0)
    print(f"  star floor: the brightest stars at L {p0:.1f} above their background, under the floor {floor:g}: "
          f"curve L^{pw:.2f} -> {peak(pw):.1f}" + (" (limit)" if pw == P_LIFT else ""))
    return np.clip(stars * f[..., None], 0, 1).astype(np.float32)


def star_balance(starless: np.ndarray, stars: np.ndarray, target: float, floor: float = 0.0,
                 fixed: float = 0.0) -> np.ndarray:
    """The STAR DYNAMIC RANGE, tuned per photo by the rule (owner 2026-11-28: "Dynamic range just
    needs to be tuned so it follows this rule to allow the nebula to show through the stars"):
    one curve on the whole star layer, L -> L^p with colour ratios kept (no masks). p is found
    by bisection so a typical star lands on `target` of the nebula's bright level in the screened
    picture: p > 1 when the stars outshine the nebula (faint wings and faint stars go down far more
    than the cores: stars shrink to points, bright ones stay bright -- one flat gain instead gave
    "polka dots"), p < 1 when they sit below it (faint stars lifted, as the dynamic-range step
    meant, but only up to the line). p stays within [P_LIFT, P_DIM]."""
    L = np.clip(stars.mean(axis=2), 0, 1)
    # the limit follows how CROWDED the star field is (owner 2026-12-01, NGC 6871: "the stars are crowding maybe
    # tone the stars way down"; earlier, on normal fields, "I don't want the stars to be too dim either"): the
    # share of the frame the star layer covers (eased 0.04-0.20, as star_restore measures it). NGC 6871 27%,
    # NGC 6604 13%, NGC 7000 3%. Up to CROWD_FROM the limit stays P_DIM; from CROWD_AT it is P_DIM_CROWDED.
    tt = np.clip((L - 0.04) / 0.16, 0, 1)
    crowd = float((tt * tt * (3 - 2 * tt) > 0.5).mean())
    p_dim = P_DIM + (P_DIM_CROWDED - P_DIM) * float(np.clip((crowd - CROWD_FROM) / (CROWD_AT - CROWD_FROM), 0, 1))

    def apply(pw: float) -> np.ndarray:
        f = np.power(np.maximum(L, 1e-6), pw - 1.0)
        return np.clip(stars * f[..., None], 0, 1).astype(np.float32)

    def ratio(pw: float) -> float:
        st, nb = _star_nebula(1.0 - (1.0 - starless) * (1.0 - apply(pw)))
        return st / nb
    r1 = ratio(1.0)
    if fixed > 0:                                             # --star-curve: the owner's p, not tuned
        print(f"  star dynamic range (fixed): stars {r1:.2f} of the nebula's bright level -> {ratio(fixed):.2f}: "
              f"curve L^{fixed:.2f} (star field covers {crowd:.0%})")
        return apply(fixed)
    lo, hi = (1.0, p_dim) if r1 > target else (P_LIFT, 1.0)
    if r1 > target and ratio(p_dim) > target:
        pw = p_dim
    elif r1 <= target and ratio(P_LIFT) <= target:
        pw = P_LIFT
    else:
        for _ in range(10):                                   # ratio falls as p rises
            mid = 0.5 * (lo + hi)
            if ratio(mid) > target:
                lo = mid
            else:
                hi = mid
        pw = hi if r1 > target else lo
    print(f"  star dynamic range (tuned): stars {r1:.2f} of the nebula's bright level -> {ratio(pw):.2f} "
          f"(target {target:.2f}): curve L^{pw:.2f}"
          + (f" (limit; star field covers {crowd:.0%})" if pw in (P_LIFT, p_dim) else f" (star field covers {crowd:.0%})") + (" -- faint stars lifted" if pw < 1 else ""))
    return apply(pw)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("starless", type=Path)
    ap.add_argument("stars", type=Path)
    ap.add_argument("--highlight-pivot", type=float, default=0.0,
                    help="brightness-dependent core contrast: below this "
                         "level the output is identical to the input, above "
                         "it contrast is multiplied by --highlight-gain. "
                         "0 = off. See highlight_expand()")
    ap.add_argument("--highlight-gain", type=float, default=1.0,
                    help="contrast multiplier above --highlight-pivot. "
                         "1.0 = off")
    ap.add_argument("--highlight-knee", type=float, default=0.06,
                    help="blend width above the pivot, so the join has no "
                         "visible slope break")
    ap.add_argument("--highlight-centre", type=float, default=0.0,
                    help="brightness the expansion pivots ABOUT: below it "
                         "tones move down, above it up, so headroom is made "
                         "rather than consumed. 0 = pivot + 0.20")
    ap.add_argument("out", type=Path)
    ap.add_argument("--midtone", type=float, default=0.42)
    ap.add_argument("--black", type=float, default=0.0)
    ap.add_argument("--saturation", type=float, default=1.50)
    ap.add_argument("--sat-weight", choices=["percentile", "subject"],
                    default="percentile",
                    help="where saturation applies: frame brightness "
                         "percentiles (55..97), or the subject's own height "
                         "above sky (galaxies; see the saturation stage)")
    ap.add_argument("--colour-preserve", type=float, default=0.0,
                    help="0..1. Run the tone curve on LUMINANCE and re-impose "
                         "the pre-tone colour ratios. 0 = today's behaviour. "
                         "This is the SECOND per-channel curve in the chain — "
                         "protected_stretch has one too — and both flatten "
                         "R:G:B toward grey wherever the curve is steep, "
                         "which is most of why a dust-reddened galaxy renders "
                         "blue-white")
    ap.add_argument("--sat-curve", type=float, nargs=4, default=None,
                    metavar=("L0", "L1", "L2", "L3"),
                    help="saturation gain by brightness: none below L0, full "
                         "between L1 and L2, none above L3 (luminance 0..1 of "
                         "the 40 px-blurred frame). Unset = off (production)")
    ap.add_argument("--sat-map", nargs="+", default=None, metavar="F:M",
                    help="chroma multiplier by brightness as f:m pairs (f = "
                         "fraction of the core's height above sky, m = "
                         "multiplier, may be < 1), piecewise linear. Unset = off")
    ap.add_argument("--sat-disk-boost", type=float, default=1.0,
                    help="extra saturation gain on the disk band only (5-50%% "
                         "of the core's height), not the bulge or the sky; "
                         "1.0 = off (default, every production render)")
    ap.add_argument("--sat-space", choices=["lab", "linear"], default="lab",
                    help="where the saturation gain is applied. lab = CIELAB a*/b* "
                         "(production). linear = along each pixel's own line from grey "
                         "in linear light, luminance kept, eased instead of clipped at "
                         "the gamut edge, scaled to give the lab path's colour "
                         "(owner 2026-11-26: the Flame's orange went red at 1.8)")
    ap.add_argument("--sat-rolloff", type=float, default=0.0,
                    help="ease the saturation gain off above this CIELAB "
                         "L (0..1) so the brightest core goes pale instead "
                         "of deeper in colour or clipped. 0 = off (default, "
                         "every production render)")
    ap.add_argument("--sky-target", type=float, default=0.05)
    ap.add_argument("--win", type=float, default=65.0,
                    help="window for the noise map. Large enough to be a "
                         "stable estimate, small enough to resolve a hotspot")
    ap.add_argument("--smooth-sigma", type=float, default=3.0,
                    help="the smoothed copy that w blends toward")
    ap.add_argument("--black-sigmas", type=float, default=2.8,
                    help="black point at sky_median - N*MAD, solved when "
                         "--subject-target is on")
    ap.add_argument("--subject-target", type=float, default=0.30,
                    help="solve the tone curve so the subject 99th pct "
                         "lands this far above sky. 0 = use --midtone "
                         "fixed. This is what lets one recipe serve "
                         "galaxies, nebulae and clusters.")
    ap.add_argument("--disk-core", type=float, default=0.0,
                    help="for a subject that already clears --subject-target, "
                         "solve the midtone so the DISK sits this fraction of "
                         "the core's height above sky, instead of keeping the "
                         "fixed --midtone. The disk is the subject's own "
                         "5-50%% band, so it scales to any galaxy. 0 = off. "
                         "Why: the fixed midtone was signed off on stacks that "
                         "still held hazy subs; once those were discarded "
                         "(2026-10-09) the same curve lifted M 31's inner "
                         "disk 5-9%% and read as a glowing core. 0.138 is the "
                         "signed-off M 31 2026-08-01 render, measured.")
    ap.add_argument("--pyramid", type=int, default=4,
                    help="levels of increasingly smoothed copies. More "
                         "levels let a short stack reach a target that a "
                         "single blur cannot")
    ap.add_argument("--target-noise", type=float, default=0.0,
                    help="absolute noise target, e.g. taken from a "
                         "deeper image. 0 = measure it from this image's "
                         "own galaxy centre. Setting it makes every "
                         "target land on the SAME noise level regardless "
                         "of integration time.")
    ap.add_argument("--mid-scale", type=float, default=1.0,
                    help="also filter the mid band, by as much as the "
                         "fine band was filtered, where mid-scale structure "
                         "cannot be real. 0 = off (the pre-2026-08-20 "
                         "behaviour). This stage is why the sky reads as "
                         "MURKY rather than as grainy: smoothing only the "
                         "fine band does not remove the mottle, it promotes "
                         "it from 7%% of the sky variance to 57%%")
    ap.add_argument("--star-carpet", type=float, default=1.0,
                    help="gain applied to the star layer where it is NOT a "
                         "star. StarNet returns stars plus a carpet of "
                         "misclassified sky noise; screening that back "
                         "supplies +0.16 of the final image's lag-1 noise "
                         "correlation (measured, M17). It is SCALED, not "
                         "blurred — blurring noise is what makes clumps in "
                         "the first place. "
                         "DEFAULT 1.0 = OFF, and that is a measured verdict, "
                         "not an oversight: protecting every faint star means "
                         "protecting most of the carpet, because in this data "
                         "the carpet largely IS faint stars near 3 sigma. At "
                         "0.35 it buys lag-1 0.866 -> 0.855 and costs D1 star "
                         "falloff -7 pct. Poor trade; kept because it is the only "
                         "handle on this term if a deeper stack changes it")
    ap.add_argument("--star-pct", type=float, default=99.0,
                    help="percentile of the star layer treated as real stars "
                         "and protected from the mid-band filter. Everything "
                         "below it is StarNet's carpet")
    ap.add_argument("--mid-band-lo", type=float, default=4.0,
                    help="lower edge of the filtered band. Everything finer "
                         "is left exactly as the fine-band stages left it")
    ap.add_argument("--mid-band-smooth", type=float, default=30.0,
                    help="smoothing applied WITHIN the band, so what it "
                         "removes is --mid-band-lo..this and the rest of the "
                         "band is left alone. 18 barely moved 16-32 px")
    ap.add_argument("--target-scale", type=float, default=1.0,
                    help="multiply the measured target; >1 allows more noise "
                         "everywhere (gentler), <1 demands a quieter image")
    ap.add_argument("--core-hdr", type=float, default=1.0,
                    help="0..1: scale the log-brightness a core's large-scale "
                         "base holds above --core-hdr-knee by this. 1 = off. "
                         "For a core brighter than one curve can hold (M 42)")
    ap.add_argument("--core-hdr-knee", type=float, default=0.60,
                    help="output brightness (after the curve) above which "
                         "--core-hdr compresses")
    ap.add_argument("--core-hdr-peak", type=float, default=0.0,
                    help="output brightness the core's brightest base lands "
                         "at, through a soft shoulder that keeps the ramp "
                         "(replaces the fixed --core-hdr ratio). 0 = ratio mode")
    ap.add_argument("--core-hdr-detail", type=float, default=1.0,
                    help="fine-structure gain inside the compressed core; 1 = off")
    ap.add_argument("--core-hdr-sigma", type=float, default=32.0,
                    help="px scale of the base --core-hdr compresses; "
                         "structure finer than this is kept")
    ap.add_argument("--highlight-ceiling", type=float, default=0.80,
                    help="the subject core must not exceed this after the "
                         "tone curve. Measured house style: the signed-off "
                         "M31 and M81 renders peak at 0.82 and 0.81")
    ap.add_argument("--max-mottle", type=float, default=0.0,
                    help="ceiling on the 4-32 px sky mottle the solved curve "
                         "may leave; a thin stack stops stretching there. 0 = off")
    ap.add_argument("--snr-anchor", type=float, default=1.0,
                    help="the subject SNR is divided by this before the --min-snr gate: the linear denoise's gain "
                         "over the strength the gate was fitted at (run_galaxy_protected.noise_anchor)")
    ap.add_argument("--max-hump", type=float, default=0.0,
                    help="ceiling on the fine popcorn the solved curve may leave: median height (Lab L) "
                         "of the 1-2.5 px humps on the frame-centre crop. 0 = off (experiment, 2026-12-03)")
    ap.add_argument("--tone-floor", action="store_true",
                    help="the mottle ceiling may stop a rescue early but never undo it: the solved "
                         "subject lift never ends below what the fixed --midtone curve gives "
                         "(owner 2026-11-30; NGC 7000 went 0.42 -> 0.76 without it)")
    ap.add_argument("--min-snr", type=float, default=6.0,
                    help="refuse to solve the tone curve unless the subject "
                         "rises this many sky-sigmas above sky. Guards "
                         "against stretching pure noise up to the target")
    ap.add_argument("--sky-grey", action="store_true",
                    help="land EACH channel's sky on --sky-target, so the empty sky is grey "
                         "(the chain asks for it away from the Milky Way)")
    ap.add_argument("--level-stars", type=Path, default=None,
                    help="the UNREDUCED star layer: the sky level is measured with it, so "
                         "star reduction changes only the stars")
    ap.add_argument("--star-chroma-max", type=float, default=0.0,
                    help="limit the bright stars' median WING chroma to this "
                         "(star_chroma.py); chroma is scaled inside the star "
                         "layer's footprint only. 0 = off")
    ap.add_argument("--chroma-smooth", type=float, default=0.0,
                    help="Saturation prep: colour averaged by a lightness-guided filter of this radius, the same "
                         "everywhere, before --chroma-value (owner 12-12: M 8 leopard spots); 0 = off")
    ap.add_argument("--chroma-value", type=float, default=0.0,
                    help="candidate (plan v2): colour noise shrunk by VALUE before saturation, the same "
                         "function at every pixel (conditioners.value_chroma, k x the frame's colour "
                         "noise). 0 = off")
    ap.add_argument("--starless-sharpen", type=float, default=0.0,
                    help="candidate (plan v2): whole-layer 2-8 px sharpen of the starless layer before the "
                         "stars are screened back (conditioners.starless_sharpen). 0 = off")
    ap.add_argument("--carpet-no-dip", action="store_true",
                    help="candidate (owner 2026-11-27, dark rings round stars): after the star layer "
                         "carpet / mid-band treatment, no pixel may fall below the layer's own local "
                         "background unless it already did. Off by default")
    ap.add_argument("--presat-clean", type=float, default=0.0,
                    help="candidate (owner 2026-11-27, pre-saturation conditioner): luminance-guided "
                         "colour smoothing of the starless layer by local SNR before saturation "
                         "(conditioners.presat_chroma; k = the SNR below which colour is smoothed). 0 = off")
    ap.add_argument("--star-core-colour", action="store_true",
                    help="candidate, row 19c (star_cores.py): clipped white star cores take the "
                         "colour of their own unsaturated edge, on the star layer. Off by default")
    ap.add_argument("--sat-linear-boost", type=float, default=1.0,
                    help="candidate C15: with --sat-space linear, the subject's chroma target is "
                         "the lab path's times this (owner: smart saturation good but too weak). "
                         "1.0 = the same amount of colour as the lab path")
    ap.add_argument("--one-step-balance", type=float, default=0.0,
                    help="candidate, row 16: noise balance and mid band as ONE step: every band "
                         "below this many px (Gaussian sigma; 60 = the mid band's upper edge) "
                         "scaled by the same local ratio `need`, i.e. a blend toward a copy "
                         "smoothed at it. 0 = off (two steps, as today)")
    ap.add_argument("--one-step-feather", type=float, default=0.0,
                    help="with --one-step-balance: the Gaussian feather of its noise-target field, px "
                         "(0 = twice the step's width)")
    ap.add_argument("--zone-lift-r", type=Path, default=None,
                    help="candidate, row 24 (zone_lift.py): the galaxy's elliptical radius map "
                         "(.npy, picture rows, 1 = catalogue edge); lifts its disk on the "
                         "starless layer before the screen. Off by default")
    ap.add_argument("--zone-lift-strength", type=float, default=1.0,
                    help="with --zone-lift-r: scale on the lift (1 = the M 31 print's gain shape)")
    ap.add_argument("--zone-lift-reach", type=float, default=1.4,
                    help="with --zone-lift-r: the lift fades out from 1.0 to this many catalogue radii")
    ap.add_argument("--zone-lift-inner", type=float, default=0.0,
                    help="with --zone-lift-r: no lift inside this many catalogue radii (faint outer disk only)")
    ap.add_argument("--zone-lift-cap", type=float, default=0.0,
                    help="with --zone-lift-r: the galaxy level above the sky rises at most this much (0.25 = +25 pct)")
    ap.add_argument("--zone-lift-a", type=float, default=0.0,
                    help="the galaxy's catalogue semi-major axis in px (with --zone-lift-r)")
    ap.add_argument("--core-hdr-auto", action="store_true",
                    help="candidate (owner 2026-11-28): set the core shoulder's knee and peak from the photo's "
                         "own brightest 3%% (overrides --core-hdr-knee/--core-hdr-peak); off by default")
    ap.add_argument("--core-hdr-auto-detail", type=float, default=-1.0,
                    help="pin the auto core shoulder's detail gain (owner 12-13 NGC 6823 fencepost tests); "
                         "-1 = from the fencepost curve data/blowout_anchors.json over the core's brightness")
    ap.add_argument("--core-hdr-min-off", type=float, default=0.05,
                    help="--core-hdr-auto takes at least this fraction off the top (owner 2026-11-29: galaxy cores "
                         "blown on M 63 / NGC 1055 / M 33 / M 81 while the auto rule took 5-15%% off cores short of white)")
    ap.add_argument("--star-wing-cap", type=float, default=0.0,
                    help="candidate (12-07, M 33's blue halo): a star wing's saturation capped at its core's + this (0 = off)")
    ap.add_argument("--starless-fill-colour", type=float, default=0.0,
                    help="candidate (owner 12-07, NGC 6960 colour murk): inside star spots the starless takes its colour "
                         "from the sky round the spot, not StarNet's fill (starless_fill.py; brightness kept; 0 = off)")
    ap.add_argument("--haze-relief", type=float, default=0.0,
                    help="candidate (owner 12-04 haze relief, built 12-07): move this share of each bright star's round "
                         "haze from the starless into the star layer, so the star colour/limit/curve steps own it (0 = off)")
    ap.add_argument("--star-curve", type=float, default=0.0,
                    help="candidate (owner 2026-12-07, NGC 6871: 'Try a 3.0 curve for the stars'): the star "
                         "dynamic-range curve L^p fixed at this p instead of tuned by --star-balance (0 = off)")
    ap.add_argument("--star-balance", type=float, default=0.0,
                    help="stars against the nebula (owner 2026-11-28: 'having the nebula probably more visible "
                         "than the stars is better'): the whole star layer is dimmed by ONE gain until a typical "
                         "star's peak is at most this fraction of the nebula's bright level, measured per photo "
                         "(tools/star_nebula_ratio.py: APOD nebulae 0.15-0.33). 0 = off")
    ap.add_argument("--star-balance-floor", type=float, default=0.4,
                    help="the star layer is never dimmed below this fraction")
    ap.add_argument("--subject-floor", type=float, default=0.0,
                    help="the subject (brightest 0.1%% of a 24-px blur) at least this L above the sky, by one "
                         "lift curve on the starless picture with the sky's level kept (brightness_floor.py). 0 = off")
    ap.add_argument("--star-floor", type=float, default=0.0,
                    help="the 100 brightest stars at least this CIELAB L above their background "
                         "(the owner's anchor line, 2026-11-29); lifted by one curve when short. 0 = off")
    ap.add_argument("--star-dr", type=float, default=0.0,
                    help="candidate (owner 2026-11-28, row 39): star dynamic range, asinh(k L)/asinh(k) "
                         "on the whole star layer (faint stars lifted, bright ones compressed; no masks). "
                         "0 = off (default)")
    ap.add_argument("--gamut-knee", type=float, default=1.0,
                    help="tone colour-preserve and linear saturation: ease colour softly from this share of the "
                         "gamut room (gamut.py) instead of pinning at the edge; 1.0 = the old hard rule")
    ap.add_argument("--star-colour-scale", type=float, default=1.0,
                    help="every star's colour in the star layer x this, toward its own grey, before the "
                         "colour limit (star_chroma.scale_layer); 1.0 = off")
    ap.add_argument("--star-colour-layer", action="store_true",
                    help="candidate (owner 2026-11-26, row 22): make the star colour limit a "
                         "star-only process: cut it in the star layer before the screen "
                         "(star_chroma.limit_layer) instead of in the finished frame. Off by default")
    ap.add_argument("--dualband-dab", type=Path, default=None,
                    help="the dual-band bias node's OKLab (a, b) change (line_bend.py --dab), added before the stars")
    ap.add_argument("--linear-input", type=Path, default=None,
                    help="the tone solve's LINEAR socket: a linear RGB frame converted through the Stretch node's "
                         "recorded curve, then this node's own tone curve, then blended (colour only) before the stars")
    ap.add_argument("--linear-ref", type=Path, default=None,
                    help="with --linear-input: the main picture's own LINEAR frame (the same scene), so the blend is "
                         "the converted input's colour CHANGE, not its absolute colour")
    ap.add_argument("--stretch-curve", type=Path, default=None,
                    help="the Stretch node's recorded curve (<stretched>.curve.json)")
    ap.add_argument("--linear-strength", type=float, default=1.0,
                    help="with --linear-input: blend strength (1 = the converted colour change once)")
    ap.add_argument("--dump-fits", type=Path, default=None,
                    help="also write the finished frame as float FITS (RGB, "
                         "bottom-up) for a stage that runs after this one")
    ap.add_argument("--dump-stars-fits", type=Path, default=None,
                    help="also write the star layer exactly as it was screened on (same "
                         "convention), so a later stage can lift the dust under the stars")
    ap.add_argument("--stage-dir", type=Path, default=None,
                    help="write a small JPEG after each finisher step into this folder "
                         "(tools/stage_previews.py shows them in the app's recipe book)")
    ap.add_argument("--dump-mask", type=Path, default=None)
    ap.add_argument("--dump-sigma", type=Path, default=None)
    a = ap.parse_args()
    global GAMUT_KNEE
    GAMUT_KNEE = a.gamut_knee

    zc: dict = {}

    def snap(name: str, img: np.ndarray) -> None:
        """A small JPEG of this step's result for the recipe book (--stage-dir), plus a
        crop at the frame's own resolution (<name>_zoom.jpg) to see the noise itself.
        The crop is the same patch for every step: a tenth of the frame's long side,
        centred just off the subject's brightest region (chosen once, kept in
        zoom.json; tools/stage_previews.py crops its own stages there too).
        Never allowed to fail the render."""
        full = os.environ.get("STAGE_FULL_DIR")    # experiments only: every step at full size
        if full:
            try:
                Path(full).mkdir(parents=True, exist_ok=True)
                np.save(str(Path(full) / f"{name}.npy"), img.astype(np.float16))
            except Exception as e:                 # noqa: BLE001
                print(f"  full-size step {name} not saved ({type(e).__name__}: {e})")
        if a.stage_dir is None:
            return
        try:
            a.stage_dir.mkdir(parents=True, exist_ok=True)
            h, w = img.shape[:2]
            # owner 2026-12-13 (NGC 6604 in the locked ASIP 3): "Make sure each picture is truthful so I know where the pastel
            # defect comes from." STAGE_TRUTH=1: every step also saved LOSSLESS (PNG) at 1600 px -- a 900 px JPEG halves the colour
            # resolution (4:2:0), which is itself a pastel look -- and the recipe book reads those.
            truth = os.environ.get("STAGE_TRUTH") == "1"
            s = (1600 if truth else 900) / max(h, w)
            im = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
            q = [cv2.IMWRITE_JPEG_QUALITY, 95]   # 85 drew 8 px JPEG blocks in the 'took out' views
            cv2.imwrite(str(a.stage_dir / f"{name}.jpg"), (np.clip(im, 0, 1) * 255 + 0.5).astype(np.uint8), q)
            if truth:
                cv2.imwrite(str(a.stage_dir / f"{name}.png"), (np.clip(im, 0, 1) * 255 + 0.5).astype(np.uint8))
            if name in ("stars_in", "carpet"):     # a star layer: no noise crop, and its
                return                             # brightest spot is a star, not the subject
            if "at" not in zc:
                # The frame centre: the Seestar centres its target, so the crop holds the
                # subject and the sky round it. (The brightest smoothed spot was tried and
                # landed in NGC 246's glowing corner.)
                zc["at"] = (0.5, 0.5)
                (a.stage_dir / "zoom.json").write_text(json.dumps({"centre": zc["at"]}))
            side = max(16, int(0.1 * max(h, w)))
            y = min(max(int(zc["at"][0] * h) - side // 2, 0), h - side)
            x = min(max(int(zc["at"][1] * w) - side // 2, 0), w - side)
            z = cv2.resize(img[y:y + side, x:x + side], (360, 360), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(a.stage_dir / f"{name}_zoom.png"), (np.clip(z, 0, 1) * 255 + 0.5).astype(np.uint8))   # lossless 1:1
        except Exception as e:                     # noqa: BLE001
            print(f"  stage snapshot {name} not saved ({type(e).__name__}: {e})")

    starless, stars = load(a.starless), load(a.stars)
    if a.starless_fill_colour > 0 and starless.ndim == 3 and float(stars.max()) > 0:
        import starless_fill
        starless = starless_fill.fill_colour(starless, stars, a.starless_fill_colour, log=print)
    snap("stars_in", stars)

    # Tone: solve the curve so the SUBJECT lands at a chosen level, rather
    # than fixing the midtone and hoping.
    #
    # The fixed-midtone version only ever worked on M31, whose bulge sits
    # far above sky. Measured on the same settings: M31's subject reaches
    # 0.313 above sky, but M63 0.017, M56 0.019 and M10 0.019 — all of which
    # read as black. Sky level was correct in every case; nothing checked
    # the other end. Solving for the subject makes the stage adapt to how
    # bright the target actually is, which is what differs between a galaxy
    # bulge, a nebula and a cluster.
    if a.subject_target > 0:
        # Solve the BLACK POINT first. With black=0 the curve has to lift the
        # sky and the subject together, so a faint target never separates —
        # measured: the midtone search saturated at its bound for M63, M56
        # and M10 and still could not reach the target. Clipping just below
        # the sky floor is what gives the curve room to work, and it is
        # standard practice for exactly this reason.
        # Locate the subject ONCE, and measure it there.
        #
        # A global percentile does not work: it assumes the subject occupies
        # a decent share of the frame. Measured object fractions — M31 13.6%,
        # M20 5.6%, M16 1.0%, M81 0.8%, M63 0.1%, M56/M10 0.0% — so for
        # everything except M31 the 99th percentile of a sigma-40 blur is
        # simply sky, and the solver was chasing a number that could never
        # move. Small subjects are also diluted by a wide blur, so the
        # locating blur is modest and the sample is taken from the subject's
        # own neighbourhood.
        # Solve on a downsampled copy. Tone is a global, low-frequency
        # decision, so quarter resolution gives the same answer for ~16x less
        # work — the full-resolution nested search took minutes.
        SS = 4
        small = cv2.resize(starless, (starless.shape[1] // SS,
                                      starless.shape[0] // SS),
                           interpolation=cv2.INTER_AREA)
        gl0 = cv2.GaussianBlur(small.mean(axis=2), (0, 0), 10.0 / SS)
        syo, sxo = np.unravel_index(int(np.argmax(gl0)), gl0.shape)
        rr = max(2, int(min(gl0.shape) * 0.03))
        print(f"tone: subject at ({sxo * SS}, {syo * SS}), "
              f"solving at 1/{SS} scale")

        # Solve BOTH ends together. Solving only the subject and then forcing
        # the sky with an additive shift is self-defeating: an aggressive
        # curve lifts the sky too, and subtracting a large constant to bring
        # it back to --sky-target crushes everything beneath it to black.
        # (Measured: M63/M56/M10 came out completely black exactly this way.)
        #
        # Black point controls where the sky lands; midtone controls the
        # lift above it. They interact, so alternate a few rounds.
        def measure(bp, mid):
            """Sky, subject lift above it, and the subject's core peak.

            The peak is taken UNBLURRED — the blurred copy is right for sky
            and for the disk level, but it averages the core away, which is
            exactly the value that must not be allowed to clip.
            """
            t = mtf(small, bp, mid).mean(axis=2)
            gt = cv2.GaussianBlur(t, (0, 0), 10.0 / SS)
            sky = float(np.median(gt[gt <= np.percentile(gt, 40)]))
            box = (slice(max(0, syo - rr), syo + rr),
                   slice(max(0, sxo - rr), sxo + rr))
            lift = float(np.percentile(gt[box], 90)) - sky
            return sky, lift, float(np.percentile(t[box], 99.9))

        def mottle(bp, mid):
            """Large-scale sky blotchiness this curve would leave: robust
            sigma of the 32-128 px band over the darkest 40%. Measured on the
            finished renders, a thin stack differs from a deep one HERE, not
            at fine or mid scale: IC 4604 (16 subs, 5 min) 0.32 vs M 63
            (82 subs, 14 min) 0.12 at equal fine and 4-32 px noise. Frame-to-
            frame sky variation does not average out over few frames, and a
            hard solve (IC 4604: midtone 0.42 -> 0.198) turns it into blotches."""
            t = mtf(small, bp, mid).mean(axis=2)
            band = cv2.GaussianBlur(t, (0, 0), 32.0 / SS) - cv2.GaussianBlur(t, (0, 0), 128.0 / SS)
            gt = cv2.GaussianBlur(t, (0, 0), 10.0 / SS)
            sk = band[gt <= np.percentile(gt, 40)]
            return float(1.4826 * np.median(np.abs(sk - np.median(sk))))

        # POPCORN (owner 2026-12-03, "find where it first shows up"): the stack's own 1-2.5 px noise humps,
        # made tall. Traced stage by stage on 79 photos with the owner's sensor (black and white, every small
        # hump, bright stars out): the TONE SOLVE is where they grow -- x1.5-2.3 on 8 of the 25 popcorn
        # denials, including the 6 worst, and on none of the confirmed photos (the fixed curve gives x1.15).
        # After tone every confirmed photo sits at or under 1.58 L; most denials sit at 1.85-3.7 L. The
        # quarter-scale copy cannot see a 1-2 px hump, so this measures the frame-centre crop at full size,
        # exactly as the stage zoom shows it (tools/stage_previews.py fitted the ceiling there).
        _H0, _W0 = starless.shape[:2]
        _hs = max(16, int(0.1 * max(_H0, _W0)))
        _hcrop = starless[(_H0 - _hs) // 2:(_H0 - _hs) // 2 + _hs, (_W0 - _hs) // 2:(_W0 - _hs) // 2 + _hs]

        def hump(bp, mid):
            """Median height of the fine humps this curve would leave (the popcorn sensor, Lab L)."""
            from scipy.ndimage import maximum_filter
            z = cv2.resize(mtf(_hcrop, bp, mid).astype(np.float32), (360, 360), interpolation=cv2.INTER_AREA)
            z = np.round(np.clip(z, 0, 1) * 255) / 255                       # as the 8-bit zoom it was fitted on
            L = cv2.cvtColor(z.astype(np.float32), cv2.COLOR_BGR2Lab)[..., 0]
            b = cv2.GaussianBlur(L, (0, 0), 1.0) - cv2.GaussianBlur(L, (0, 0), 2.5)
            st = cv2.dilate((L > 85).astype(np.uint8), np.ones((11, 11), np.uint8)).astype(bool)
            h = (b == maximum_filter(b, 3)) & (b > 0) & ~st
            return float(np.median(b[h])) if h.sum() > 50 else 0.0

        # Refuse to solve against a subject that is not actually detected.
        #
        # A target the solver must hit is dangerous: if the subject barely
        # rises above sky, the only way to reach +0.30 is to stretch until
        # the NOISE reaches +0.30. Measured on M56 and M10, the solver drove
        # the midtone to 0.021 and produced solid chroma speckle with no
        # visible cluster — it hit the number exactly and destroyed the image.
        # So measure the subject's significance in the INPUT first: how far
        # it rises above sky in units of the sky's own noise.
        sg = small.mean(axis=2)
        sky_in = float(np.median(sg[sg <= np.percentile(sg, 40)]))
        n_in = 1.4826 * float(np.median(np.abs(sg - np.median(sg))))
        pin = sg[max(0, syo - rr):syo + rr, max(0, sxo - rr):sxo + rr]
        snr = (float(np.percentile(pin, 90)) - sky_in) / max(n_in, 1e-9)
        if abs(a.snr_anchor - 1.0) > 1e-6:
            print(f"tone: subject SNR {snr:.1f} here, {snr / a.snr_anchor:.1f} as at the gate's fit denoise "
                  f"(anchor /{a.snr_anchor:.2f})")
            snr = snr / a.snr_anchor
        print(f"tone-depth: snr {snr:.3f}")        # the photo's depth, for run_galaxy_protected's later stages
        if snr < a.min_snr:
            print(f"tone: subject SNR {snr:.1f} < {a.min_snr:.1f} — NOT "
                  f"separable from sky. Refusing to solve (that would "
                  f"stretch noise to the target); using --midtone "
                  f"{a.midtone:.2f} unchanged.")
            a.subject_target = 0.0
        else:
            # Only ever RESCUE a dim target; never darken one that already
            # clears the target. M31 and M81 rise far above the bar, and
            # letting the solver pull them back down to exactly +0.30 would
            # regress two renders that are already signed off.
            fixed_lift = measure(a.black, a.midtone)[1]
            if fixed_lift >= a.subject_target and a.disk_core > 0:
                a.midtone = solve_disk_core(small, (syo, sxo), a.black,
                                            a.disk_core, a.midtone)
                a.subject_target = 0.0
            elif fixed_lift >= a.subject_target:
                print(f"tone: subject SNR {snr:.1f}, fixed curve already "
                      f"gives +{fixed_lift:.3f} >= +{a.subject_target:.2f} "
                      f"— keeping --midtone {a.midtone:.2f}")
                a.subject_target = 0.0
            else:
                print(f"tone: subject SNR {snr:.1f}, fixed curve only gives "
                      f"+{fixed_lift:.3f} — solving")

    fixed_state = (a.black, a.midtone, a.sky_target)
    if a.subject_target > 0:
        sky_hi = float(np.percentile(small.mean(axis=2), 99))
        floor_hit = False
        for _ in range(4):
            # black point -> sky lands on sky_target (raising it darkens)
            lo_b, hi_b = 0.0, sky_hi
            for _ in range(24):
                bp = 0.5 * (lo_b + hi_b)
                if measure(bp, a.midtone)[0] > a.sky_target:
                    lo_b = bp
                else:
                    hi_b = bp
            a.black = 0.5 * (lo_b + hi_b)
            # midtone -> subject lands subject_target above the sky.
            #
            # Scan, do not bisect. Lift is NOT monotonic in midtone: a harder
            # curve lifts the subject until the point where sky and subject
            # both clip to white, after which the gap between them collapses
            # again. Measured on M31, lift peaks near 0.83 and falls to 0.045
            # at midtone 0.002 — so a bisection walks straight off the far
            # side of the peak and returns the most blown-out curve available.
            # Scan the whole range, then choose on the gentle branch only.
            grid = np.geomspace(0.002, 0.95, 56)
            got = [measure(a.black, m) for m in grid]
            lifts = np.array([x[1] for x in got])
            peaks = np.array([x[2] for x in got])
            pk = int(np.argmax(lifts))
            idx = np.arange(pk, len(grid))    # gentle side of the peak
            # Never let the core clip. The lift target alone is a bright-END
            # constraint applied to a MID statistic, so for a small, sharply
            # concentrated galaxy the only way to raise p90 to +0.30 is to
            # throw the core past white — measured on M63: peak 0.993, where
            # the two signed-off renders (M31, M81) top out at 0.82 and 0.81.
            ok = idx[peaks[idx] <= a.highlight_ceiling]
            if (a.max_mottle > 0 or a.max_hump > 0) and ok.size:
                # SPARSE DATA: stretch only as far as the sky mottle allows.
                # Deep stacks never reach the ceiling; a thin one stops early
                # and keeps a darker, cleaner sky instead of a subject on target.
                # --max-hump does the same at the 1-2.5 px scale (popcorn).
                good = np.ones(ok.size, bool)
                if a.max_mottle > 0:
                    good &= np.array([mottle(a.black, float(grid[i])) for i in ok]) <= a.max_mottle
                if a.max_hump > 0:
                    good &= np.array([hump(a.black, float(grid[i])) for i in ok]) <= a.max_hump
                calm = ok[good]
                if a.tone_floor:
                    # FLOOR (owner 2026-11-30): the ceiling may stop the rescue early, never undo
                    # it. Without this the guard chose curves GENTLER than the fixed one -- NGC 7000
                    # (a nebula filling the frame, read as blotches) went midtone 0.42 -> 0.76 and
                    # its subject lift +0.288 -> +0.133, darker than not solving at all.
                    floor = ok[lifts[ok] >= fixed_lift - 1e-6]
                    calm = calm[lifts[calm] >= fixed_lift - 1e-6]
                    if not calm.size and floor.size:
                        calm = floor[[int(np.argmin(lifts[floor]))]]   # the gentlest curve AT the floor
                        floor_hit = True
                ok = calm if calm.size else ok[-1:]
            if ok.size:
                j = ok[int(np.argmin(np.abs(lifts[ok] - a.subject_target)))]
            elif a.subject_target >= lifts[pk]:
                j = pk                        # target unreachable; best effort
            else:
                j = idx[int(np.argmin(np.abs(lifts[idx] - a.subject_target)))]
            a.midtone = float(grid[j])

        sky_f, lift_f, peak_f = measure(a.black, a.midtone)
        if floor_hit:
            print(f"tone: the {'mottle/hump' if a.max_hump > 0 else 'mottle'} ceiling would have left the subject below the fixed curve's "
                  f"+{fixed_lift:.3f}; held at the floor (--tone-floor)")
        print(f"tone: black {a.black:.5f} midtone {a.midtone:.4f} -> "
              f"sky {sky_f:.4f}, subject +{lift_f:.4f}, core {peak_f:.3f} "
              f"(want +{a.subject_target:.2f}), sky mottle "
              f"{mottle(a.black, a.midtone):.5f}"
              + (f" (ceiling {a.max_mottle:.5f})" if a.max_mottle > 0 else "")
              + (f", popcorn humps {hump(a.black, a.midtone):.2f} L (ceiling {a.max_hump:.2f})"
                 if a.max_hump > 0 else ""))
        # Both ends are now solved into the curve itself. The additive
        # sky shift further down would undo it: it was written for a fixed
        # curve, and subtracting a constant after an aggressive solve is
        # exactly what crushed M63/M56/M10 to black.
        a.sky_target = 0.0
        # A RESCUE NEVER ENDS DIMMER than the curve it replaces (node datasheet, 2026-12-01): M 27 asked for +0.60
        # under a fixed curve giving +0.586; the highlight ceiling left only gentler curves and the solve took
        # +0.543 -- darker than asking for +0.50, where the fixed curve is kept. The same rule as --tone-floor,
        # which only guards the mottle-ceiling branch.
        lift_solved = measure(a.black, a.midtone)[1]
        if "fixed_lift" in locals() and lift_solved < fixed_lift - 1e-6 and not floor_hit:
            print(f"tone: the solve reached only +{lift_solved:.3f}, below the fixed curve's +{fixed_lift:.3f} "
                  f"-- keeping the fixed curve")
            a.black, a.midtone, a.sky_target = fixed_state
            a.subject_target = 0.0

    if "mottle" in locals() and a.subject_target == 0:
        print(f"tone: fixed curve kept, sky mottle {mottle(a.black, a.midtone):.5f}")
    # The decision in one machine-readable line: run_galaxy_protected freezes a
    # DSND render's tone to production's from it (a cleaner sky must not make the
    # solve stretch harder: NGC 7380 SNR 4.7 refused -> 11.7 solved, 2026-11-25).
    print(f"tone-final: black {a.black:.6f} midtone {a.midtone:.6f} "
          f"sky_target {a.sky_target:.6f}")
    if a.stage_dir is not None:
        snap("tone", mtf(starless, a.black, a.midtone))      # the curve alone, before core HDR
    if a.core_hdr_auto and a.core_hdr >= 1.0:
        # set the shoulder from THIS photo's own light (owner 2026-11-28: "M 27 needs different
        # settings for its core. It has a different light level than the orion nebula"): on the
        # starless layer as the tone curve will show it, the knee where the brightest 3% begins,
        # the peak 10-40% of the way down from the brightest base to the knee (more the nearer white the
        # core gets); no bright core = off
        gl = starless.mean(axis=2) if starless.ndim == 3 else starless
        disp = mtf(np.clip(cv2.resize(gl, (max(gl.shape[1] // 4, 1), max(gl.shape[0] // 4, 1)),
                                      interpolation=cv2.INTER_AREA), 0, 1), a.black, a.midtone)
        disp = cv2.GaussianBlur(disp.astype(np.float32), (0, 0), max(a.core_hdr_sigma / 4.0, 1.0))
        k_auto, top = float(np.percentile(disp, 97)), float(np.percentile(disp, 99.95))
        if top - k_auto >= 0.05:
            # how much comes off the top depends on how near white the core gets: 40% for a core at
            # 0.9+ (M 42, 0.96: matches its hand-measured shoulder, detail/level 32.7 vs 33.1%), only
            # 5% for a dim core at 0.6- (owner 2026-11-28: M 27 at 40% was too dim, "a bit brighter")
            f = float(np.clip(0.95 - 0.35 * (top - 0.6) / 0.3, 0.6, 1.0 - a.core_hdr_min_off))   # dim cores: 5% (owner: "a little too dim")
            a.core_hdr_knee, a.core_hdr_peak = k_auto, k_auto + f * (top - k_auto)
            # The detail gain was 2.5 everywhere. Owner 12-13: "Core HDR gives the weird look to NGC 6823 near the
            # center, so it needs to be toned down for objects like it and set as a fencepost that other images can
            # interpolate between." A dim "core" (NGC 6823's brightest base 0.33 vs M 42's 0.97) puts the knee at
            # 0.14, so the gain lands on the faint nebula itself. Now a curve over `top` through the owner's
            # fenceposts (data/blowout_anchors.json, tools/blowout_anchors.py); fewer than two anchors = 2.5 as before.
            det, why = blowout_detail(top)
            if a.core_hdr_auto_detail >= 0:
                det, why = a.core_hdr_auto_detail, "pinned"
            a.core_hdr_detail = det if why != "2.5 (no fencepost curve)" else max(a.core_hdr_detail, 2.5)
            print(f"  core shoulder (auto): knee {a.core_hdr_knee:.3f}, peak {a.core_hdr_peak:.3f} "
                  f"(the brightest base was {top:.3f}), detail {a.core_hdr_detail:g} [{why}]")
        else:
            print(f"  core shoulder (auto): no bright core (top {top:.3f} vs {k_auto:.3f}): off")
    if a.core_hdr < 1.0 or a.core_hdr_peak > 0:
        starless = core_hdr(starless, a.black, a.midtone, a.core_hdr_knee,
                            a.core_hdr, a.core_hdr_sigma, a.core_hdr_peak,
                            a.core_hdr_detail)
    toned = mtf(starless, a.black, a.midtone)

    # Colour through the tone curve. The curve is steep at the bottom and
    # flat at the top, so applied per channel it pulls bright pixels toward
    # grey — measured on M 82, R/B 1.21 linear -> 0.90 rendered. Curving the
    # luminance and multiplying the original ratios back in moves each pixel
    # along its own colour vector instead.
    if a.colour_preserve > 0 and starless.ndim == 3 and starless.shape[2] == 3:
        w = float(np.clip(a.colour_preserve, 0.0, 1.0))
        g_in = starless.mean(axis=2)
        y_out = mtf(g_in, a.black, a.midtone)
        ratio = starless / np.maximum(g_in[..., None], 1e-8)
        cp = np.clip(ratio * y_out[..., None], 0.0, None)
        # Fit to white rather than clip (same reasoning as protected_stretch):
        # a channel clipped on its own changes the hue of the brightest
        # pixels — M 31's orange nucleus went green-yellow. Pull such a pixel
        # toward its own luminance just far enough to fit; everything that
        # already fits is untouched.
        top = cp.max(axis=2)
        over = top > 1.0
        if a.gamut_knee < 1.0:
            import gamut
            cp, n_e, r_top = gamut.fit(y_out, cp, a.gamut_knee)
            over = np.zeros_like(over)
            print(f"tone: colour-preserve eased {n_e} px from {a.gamut_knee:g} of the gamut room (soft, none pinned; "
                  f"largest use {r_top:.3f})")
        if over.any():
            k = np.ones_like(top)
            k[over] = (1.0 - y_out[over]) / np.maximum(top[over] - y_out[over], 1e-8)
            k = np.clip(k, 0.0, 1.0)
            cp = y_out[..., None] + (cp - y_out[..., None]) * k[..., None]
            print(f"tone: colour-preserve fitted {int(over.sum())} px to white "
                  f"instead of clipping a channel (top {float(top.max()):.3f})")
        cp = np.clip(cp, 0.0, 1.0)
        toned = (1.0 - w) * toned + w * cp
        print(f"tone: colour-preserve {w:.2f} — curve on luminance, "
              f"pre-tone colour ratios re-imposed")
    snap("blowout", toned)                         # the curve with core HDR (and colour-preserve)

    if a.linear_input is not None and a.linear_input.exists():
        # THE TONE SOLVE'S LINEAR SOCKET (owner 2026-12-10): A arrives LINEAR; convert it with the Stretch node's
        # RECORDED curve and then this node's own solved tone curve, exactly as the main picture was converted.
        # It rejoins HERE, on the starless side of the tone solve, so the later saturation/noise steps act on it
        # as they do on the main picture (the brief's "applied linearly, later saturation multiplied it").
        _sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        import linear_socket as LS
        spec = LS.read_curve(a.stretch_curve)
        # load() gives BGR top-down (its FITS reader reverses the planes); LinearSocket works in RGB, like the
        # node's maps and OKLab.  Handed BGR, it read the red nebula as cyan and painted the frame blue.
        ref = (np.ascontiguousarray(load(a.linear_ref)[..., ::-1])
               if a.linear_ref is not None and a.linear_ref.exists() else None)
        lin = np.ascontiguousarray(load(a.linear_input)[..., ::-1])
        out_rgb, lr = LS.blend(np.ascontiguousarray(toned[..., ::-1]), lin, ref, spec,
                               a.black, a.midtone, a.linear_strength)
        toned = np.ascontiguousarray(out_rgb[..., ::-1])
        snap("dualband_linear", toned)
        print(f"  tone linear socket: A converted through Stretch (lo {spec.get('lo')}, mid {spec.get('mid')}) "
              f"then Tone (black {a.black:.5f}, midtone {a.midtone:.4f}), strength {lr['strength']:g}; "
              f"colour delta mean {lr['delta_ab_mean']:.4f}, p99 {lr['delta_ab_p99']:.4f}")

    g = toned.mean(axis=2)

    sig, keep = sigma_map(g, a.win)

    # Target: the noise at the galaxy centre, where SNR is highest. Located
    # from the brightest region of the heavily blurred luminance so it is the
    # object's core rather than a bright star.
    b = cv2.GaussianBlur(g, (0, 0), 60)
    cy, cx = np.unravel_index(int(np.argmax(b)), b.shape)
    r = int(min(g.shape) * 0.06)
    core = sig[max(0, cy - r):cy + r, max(0, cx - r):cx + r]
    C = (a.target_noise if a.target_noise > 0
         else float(np.median(core))) * a.target_scale
    print(f"galaxy centre at ({cx}, {cy}), sampling radius {r} px")
    print(f"target noise C = {C:.5f}   "
          f"(frame sigma spans {np.percentile(sig, 2):.5f}"
          f"..{np.percentile(sig, 98):.5f})")

    # w = 1 - C/sigma. No floor, ceiling or threshold: the mask is fully
    # determined by the measurement and the target.
    w = np.clip(1.0 - C / np.maximum(sig, 1e-9), 0.0, 1.0).astype(np.float32)
    print(f"mask: mean {w.mean():.3f}, "
          f"min {w.min():.3f}, max {w.max():.3f}, "
          f"{100 * float((w <= 0.001).mean()):.1f}% of frame untouched")

    if a.dump_mask:
        cv2.imwrite(str(a.dump_mask), (w * 255).astype(np.uint8))
    if a.dump_sigma:
        lo, hi = np.percentile(sig, 2), np.percentile(sig, 98)
        cv2.imwrite(str(a.dump_sigma), cv2.applyColorMap(
            (np.clip((sig - lo) / max(hi - lo, 1e-12), 0, 1) * 255
             ).astype(np.uint8), cv2.COLORMAP_TURBO))

    # A single smoothed copy cannot reach an arbitrary target. At w=1 the
    # output IS that copy, so its noise sets a floor: if a sigma-3 blur only
    # gets a region to 0.02 and the target is 0.01, the region stays at 0.02
    # no matter what the mask says. That is exactly what happens on a short
    # stack, where the required attenuation is much larger than on a deep
    # one — the pipeline silently under-delivers instead of adapting.
    #
    # Fix: a small pyramid of increasingly smoothed copies. Each pixel is
    # blended toward whichever level actually achieves its required
    # attenuation, so the depth of smoothing adapts to how noisy that region
    # is — and therefore to integration time, without knowing the sub count.
    levels = [a.smooth_sigma * (2 ** i) for i in range(a.pyramid)]
    blurs = [cv2.GaussianBlur(toned, (0, 0), s) for s in levels]
    # measured noise-reduction factor of each level, so the choice is based
    # on what the blur actually does rather than on theory
    rs = []
    for bl in blurs:
        gb = bl.mean(axis=2)
        hpb = gb - cv2.GaussianBlur(gb, (0, 0), 3)
        rs.append(float(hpb.std()) / max(float(
            (g - cv2.GaussianBlur(g, (0, 0), 3)).std()), 1e-12))
    print("  smoothing pyramid: " + ", ".join(
        f"sigma{s:g}->{r:.3f}x noise" for s, r in zip(levels, rs)))

    need = np.clip(C / np.maximum(sig, 1e-9), 0.0, 1.0)   # wanted noise ratio
    out = toned.copy()
    prev_r = 1.0
    for bl, r in zip(blurs, rs):
        # pixels whose requirement falls between this level and the previous
        band = (need < prev_r) & (need >= r)
        if band.any():
            # interpolate within the band so there is no step between levels
            f_in = np.clip((prev_r - need) / max(prev_r - r, 1e-9), 0, 1)
            m = (band[..., None] * f_in[..., None]).astype(np.float32)
            out = out * (1 - m) + bl * m
        prev_r = r
    deepest = need < rs[-1]
    if deepest.any():
        out = np.where(deepest[..., None], blurs[-1], out)
        print(f"  {100 * float(deepest.mean()):.1f}% of frame needs MORE "
              f"smoothing than sigma{levels[-1]:g} provides — target not "
              f"reachable there without more integration")
    out = np.clip(out, 0, 1)
    snap("balance", out)

    # ── the SAME attenuation, one octave up ───────────────────────────
    # Everything above balances the FINE band and nothing else, which is
    # not the same thing as balancing the noise. Measured through this
    # finisher on M17: <1 px x0.16, 4-8 px x0.95, 8-64 px x1.11-1.14 — the
    # grain goes and the mottle stays, so 4-64 px rises from 7% of the sky
    # variance to 57% and the sky reads as murk. `need` is exactly the
    # ratio the fine band was asked for, so asking the mid band for the
    # same ratio keeps the spectrum the shape it had. Nothing new is
    # chosen here: at --target-scale 100 (no fine smoothing) need -> 1 and
    # this does nothing either.
    if a.mid_scale > 0:
        out, ms = attenuate_mid(out, need, band_lo=a.mid_band_lo,
                                band_smooth=a.mid_band_smooth,
                                strength=a.mid_scale)
        print(f"  mid band ({a.mid_band_lo:g}-60px): mask mean {ms['w_mean']:.3f} "
              f"(sky {ms['w_sky']:.3f}, object {ms['w_obj']:.3f})")
        print(f"    SKY    {ms['mid_sky_before']:.5f} -> {ms['mid_sky_after']:.5f}"
              f"  ({100 * (ms['mid_sky_after'] / max(ms['mid_sky_before'], 1e-12) - 1):+.0f}%)")
        print(f"    OBJECT {ms['mid_obj_before']:.5f} -> {ms['mid_obj_after']:.5f}"
              f"  ({100 * (ms['mid_obj_after'] / max(ms['mid_obj_before'], 1e-12) - 1):+.0f}%)"
              f"   fine {ms['fine_obj_before']:.5f} -> {ms['fine_obj_after']:.5f}")
        snap("midband", out)

    if a.one_step_balance > 0:
        # ONE step (owner 2026-11-26: "See if those midband and noise balance steps can just
        # be combined to one step"): the balance asks each pixel for the noise ratio `need`
        # in the fine band and the mid band asks the same ratio 4-60 px, so together they
        # scale every band below ~60 px by `need`. Done directly that is one blend toward a
        # copy smoothed at 60 px: no blur-clumps are made for a second step to take out.
        # ONE SMOOTH noise-target field (owner 2026-11-27: "midband murk is creating noise
        # boundaries"): `need` feathered at twice the step's width, far above the 4-64 px
        # mottle, so no mask edge can draw a step in the local noise.
        feather = a.one_step_feather if a.one_step_feather > 0 else 2.0 * a.one_step_balance
        need_s = np.clip(cv2.GaussianBlur(need.astype(np.float32), (0, 0), feather), 0.0, 1.0)
        # ONLY WHERE IT IS NOISE (owner 2026-11-27: the first version flattened M 33's arms,
        # 8-64 px detail -53%, and the halo light StarNet leaves round stars, which drew a dark
        # ring): the fine band (0-4 px, grain) is scaled by `need`; the 4-60 px band is scaled by
        # `need` only where its local variance sits at the band's own noise floor (measured on
        # the star-free sky) and is kept where it stands above it (arms, HII, star halos): a
        # continuous weight from the local band SNR (2x the floor -> attenuate, 4x -> keep).
        big = cv2.GaussianBlur(toned, (0, 0), a.one_step_balance)
        f4 = cv2.GaussianBlur(toned, (0, 0), 4)
        fine, mid = toned - f4, f4 - big
        ml = mid.mean(axis=2)
        V = cv2.GaussianBlur(ml * ml, (0, 0), 32)
        gl = toned.mean(axis=2)
        b40 = cv2.GaussianBlur(gl, (0, 0), 40)
        hp = gl - cv2.GaussianBlur(gl, (0, 0), 4)
        mad = 1.4826 * float(np.median(np.abs(hp - np.median(hp))))
        skym = (b40 <= np.percentile(b40, 40)) & ~(cv2.dilate((hp > 4 * mad).astype(np.uint8),
                                                              np.ones((15, 15), np.uint8)) > 0)
        floor = float(np.median(V[skym])) if skym.any() else float(np.median(V))
        snr = V / max(floor, 1e-12)
        tt = np.clip((snr - 2.0) / 2.0, 0.0, 1.0)
        keep = (tt * tt * (3.0 - 2.0 * tt)).astype(np.float32)
        w_mid = need_s + (1.0 - need_s) * keep
        out = np.clip(big + w_mid[..., None] * mid + need_s[..., None] * fine, 0, 1)
        print(f"  one-step balance: grain (0-4 px) scaled by the local need (feathered {feather:g} px, "
              f"mean {float(need_s.mean()):.3f}); 4-{a.one_step_balance:g} px scaled only where it is "
              f"at its noise floor: kept on {100 * float((keep > 0.5).mean()):.1f}% of the frame "
              f"(local band SNR >= 3 x the sky)")
        snap("balance_one", out)

    if a.chroma_smooth > 0:                       # Saturation prep, first: even out the colour blotches
        import conditioners
        out = conditioners.smooth_chroma(out, a.chroma_smooth)
        snap("chroma_smooth", out)
    if a.chroma_value > 0:
        import conditioners
        out = conditioners.value_chroma(out, a.chroma_value)
        snap("chroma_value", out)                  # colour noise shrunk by value
    if a.presat_clean > 0:
        import conditioners
        out = conditioners.presat_chroma(out, a.presat_clean)
        snap("presat_clean", out)                  # the colour saturation will multiply
    if a.saturation != 1.0 or a.sat_map:
        lab = cv2.cvtColor(out.astype(np.float32), cv2.COLOR_BGR2Lab)
        bb = cv2.GaussianBlur(out.mean(axis=2), (0, 0), 40)
        if a.sat_weight == "subject":
            # Weighted by the SUBJECT's own height above sky, not by frame
            # percentiles. The percentile ramp put M 31's faint outer disk
            # part-way up, and where it landed moved with the data: on the
            # clean 2026-10-09 stack the disk edges came out 25-28% less
            # colourful than the signed-off 08-01 render. Full weight from
            # 5% of the core's height above sky, none below 1%: the whole
            # disk is saturated alike and the sky's chroma noise is not.
            sky2 = float(np.median(bb[bb <= np.percentile(bb, 40)]))
            core2 = float(np.percentile(bb, 99.9))
            frac = (bb - sky2) / max(core2 - sky2, 1e-6)
            wsat = np.clip((frac - 0.01) / 0.04, 0, 1)
        else:
            lo2, hi2 = np.percentile(bb, 55), np.percentile(bb, 97)
            wsat = np.clip((bb - lo2) / max(hi2 - lo2, 1e-6), 0, 1)
        if a.sat_curve:
            # Saturation by BRIGHTNESS (owner, 2026-10-24: "saturate based on
            # brightness value because the core looks oversaturated, then drop
            # it off for really dark regions"). Four luminance levels L0 < L1
            # <= L2 < L3 on the 40 px-blurred frame: no gain below L0, full
            # gain between L1 and L2, none above L3, smooth joins. The sky
            # stays neutral, the disk and lanes take the colour, the bulge and
            # nucleus are eased off instead of painted deeper.
            # Brightness is taken as the fraction of the core's height above
            # the sky (0 = sky, 1 = the nucleus), so the same four numbers mean
            # the same thing whatever the stretch put the sky at.
            L0, L1, L2, L3 = a.sat_curve
            skyc = float(np.median(bb[bb <= np.percentile(bb, 40)]))
            corec = float(np.percentile(bb, 99.9))
            fr = (bb - skyc) / max(corec - skyc, 1e-6)
            up = np.clip((fr - L0) / max(L1 - L0, 1e-6), 0, 1)
            down = np.clip((L3 - fr) / max(L3 - L2, 1e-6), 0, 1)
            curve = (up * up * (3 - 2 * up)) * (down * down * (3 - 2 * down))
            wsat = wsat * curve
            print(f"  saturation by brightness (fraction of core height): 0 below {L0:.2f}, "
                  f"full {L1:.2f}-{L2:.2f}, 0 above {L3:.2f}; full gain on "
                  f"{100 * float((curve > 0.9).mean()):.1f}% of the frame")
        if a.sat_disk_boost > 1.0:
            # Extra colour gain on the DISK only (5-50% of the core's height
            # above sky), fading out toward the bulge and toward the sky. The
            # subject weighting saturates bulge and disk alike, so raising it
            # paints the bulge deeper (M 31: 28 -> 39) while the dust lanes,
            # whose chroma is a tenth of the bulge's, barely move (1.3 -> 1.7).
            # Default 1.0 = off (production).
            band = np.clip((frac - 0.02) / 0.06, 0, 1) * np.clip((0.55 - frac) / 0.15, 0, 1) \
                if a.sat_weight == "subject" else np.zeros_like(wsat)
            wsat = wsat * (1.0 + (a.sat_disk_boost - 1.0) * band)
            print(f"  saturation disk boost x{a.sat_disk_boost:.2f} on "
                  f"{100 * float((band > 0.5).mean()):.1f}% of the frame")
        if a.sat_rolloff > 0:
            # Ease the gain off toward white. A bright core's chroma is
            # highest exactly where the channels have the least room, so a
            # uniform gain there either clips (hue shift) or paints the
            # nucleus a deeper yellow than the bulge around it — M 31
            # measured C 40 at the nucleus against 28 in the bulge, where a
            # reference render falls from 26 to 12. Per pixel, on the
            # un-blurred L, so a star inside the galaxy is treated like the
            # core and not like its neighbourhood.
            t = np.clip((lab[..., 0] / 100.0 - a.sat_rolloff)
                        / max(1.0 - a.sat_rolloff, 1e-6), 0.0, 1.0)
            roll = 1.0 - t * t * (3.0 - 2.0 * t)
            print(f"  saturation roll-off above L {a.sat_rolloff:.2f}: "
                  f"{100 * float((roll < 0.999).mean()):.2f}% of the frame eased")
            wsat = wsat * roll
        gain = (1.0 + (a.saturation - 1.0) * wsat).astype(np.float32)
        if a.sat_map:
            # A chroma MULTIPLIER as a function of brightness, given as
            # "f:m" pairs (f = fraction of the core's height above sky,
            # m = multiplier on a*/b*), piecewise linear between them. Unlike
            # a gain that only adds colour, m < 1 is allowed, so the nucleus
            # can be paler than the bulge the way a real galaxy core is: the
            # reference's chroma RISES from 9 at the nucleus to 26 at the
            # outer bulge, while a flat gain on this data peaks at the nucleus.
            # Default unset = off (production).
            pts = sorted((float(p.split(":")[0]), float(p.split(":")[1])) for p in a.sat_map)
            fs, ms = [p[0] for p in pts], [p[1] for p in pts]
            skym = float(np.median(bb[bb <= np.percentile(bb, 40)]))
            corem = float(np.percentile(bb, 99.9))
            frm = (bb - skym) / max(corem - skym, 1e-6)
            mult = np.interp(frm, fs, ms).astype(np.float32)
            gain = gain * mult
            print(f"  saturation map by brightness: " + ", ".join(f"{f:.2f}:x{m:.2f}" for f, m in pts))
        if a.sat_space == "linear":
            out = linear_saturation(out.astype(np.float32), lab, gain, wsat, a.sat_linear_boost)
        else:
            lab[..., 1:] *= gain[..., None]
            out = np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2BGR), 0, 1)
        snap("saturation", out)
    if a.starless_sharpen > 0:
        import conditioners
        out = conditioners.starless_sharpen(out, a.starless_sharpen)
        snap("starless_sharpen", out)              # the starless layer, sharpened whole
    if a.zone_lift_r is not None:
        import zone_lift
        out = zone_lift.lift(out, np.load(str(a.zone_lift_r)), a.zone_lift_a,
                             strength=a.zone_lift_strength, reach=a.zone_lift_reach,
                             inner=a.zone_lift_inner, cap=a.zone_lift_cap)
        snap("zone_lift", out)                     # the starless layer, disk lifted

    # ── the star layer's own mottle ───────────────────────────────────
    # StarNet does not return stars; it returns stars plus a carpet of
    # whatever it decided was not sky. Measured on M17, with the actual
    # point sources rejected, that carpet supplies 46% of the final sky's
    # 4-8 px energy, 71% at 8-16 px and 89% at 32-64 px. It is screened back
    # after every smoothing stage in this file, so until now nothing in the
    # galaxy or nebula chain has ever touched the dominant term in the
    # mottle the eye actually sees.
    #
    # Protection here is "is this a star", not "is this bright sky": the
    # layer's bright pixels ARE the thing to keep. It is selected by
    # BRIGHTNESS PERCENTILE, not by a MAD threshold — the layer is mostly
    # zeros, so the sigma estimate collapses and a 4-sigma cut flags the
    # whole frame as star (measured: mask 0.135, mid band -4%). This is the
    # same failure minimal_finish records for wavelet thresholding on this
    # layer, arrived at independently.
    # Attenuate the carpet BEFORE the mid-band pass, so that pass only has to
    # deal with what is left. Scaling, not smoothing: a Gaussian applied to
    # noise does not remove it, it converts pixel grain into clumps at the
    # blur's own scale — which is the whole mechanism behind the murk (the
    # finisher's sigma-3 blend takes lag-1 correlation from 0.38 to 0.68 on
    # its own). Real stars sit at k -> 1 and keep their full brightness and
    # their profile, so this removes no star and puts no edge in one.
    def _prep_stars(st, say=print):
        # the star layer's carpet and mid-band treatment, as one function so the
        # unreduced layer (--level-stars) can get exactly the same treatment
        if a.star_carpet < 1.0 and float(st.max()) > 0:
            sg = st.mean(axis=2)
            thr = float(np.percentile(sg, a.star_pct))
            # A star is a compact PEAK; the carpet is diffuse. Amplitude alone
            # cannot tell them apart in a dense field — a 99th-percentile cut
            # with a 5x5 dilate marked essentially the whole frame as star and
            # attenuated the carpet by 2%. Peakedness can: a star has most of
            # its light inside a few px, so it survives a small unsharp, and
            # diffuse carpet does not.
            peak = sg - cv2.GaussianBlur(sg, (0, 0), 3.0)
            # SIGNIFICANCE, not a top percentile. Scaling by the 99.5th
            # percentile makes k < 1 for every star below it, so the faint ones
            # get dimmed — measured, real star pixels came through at 0.90 and
            # D1 fell 19%. That is --pro-star-suppress all over again. Against
            # the carpet's own scatter instead, anything at 3 sigma or more is a
            # star and reaches exactly 1.0, however faint it is.
            lit = peak[sg > 0]
            pmad = 1.4826 * float(np.median(np.abs(lit - np.median(lit))))             if lit.size else 0.0
            k = np.clip(peak / max(3.0 * pmad, 1e-9), 0.0, 1.0)
            k = k * k * (3.0 - 2.0 * k)                    # smoothstep, no edge
            # Feather OUTWARD only. Plain blurring averages the mask down against
            # the zeros around an isolated star, which dimmed real st to 0.84
            # of their brightness — a star-suppression bug of exactly the kind
            # --pro-star-suppress 1.7 was removed for. Taking the max keeps every
            # peak at its own value and only extends protection into the halo.
            k = np.maximum(k, cv2.GaussianBlur(k, (0, 0), 3.0))
            gain = (a.star_carpet + (1.0 - a.star_carpet) * k).astype(np.float32)
            before_c = float(sg[sg < thr].std())
            st = (st * gain[..., None]).astype(np.float32)
            after_c = float(st.mean(axis=2)[sg < thr].std())
            say(f"  star-layer carpet gain {a.star_carpet}: carpet scatter "
                  f"{before_c:.5f} -> {after_c:.5f} "
                  f"({100 * (after_c / max(before_c, 1e-12) - 1):+.0f}%), "
                  f"star pixels kept at {float(gain[sg >= thr].mean()):.3f}")

        if a.mid_scale > 0 and float(st.max()) > 0:
            sg = st.mean(axis=2)
            hit = cv2.dilate((sg >= np.percentile(sg, a.star_pct)).astype(np.uint8),
                             np.ones((21, 21), np.uint8)).astype(np.float32)
            prot = cv2.GaussianBlur(1.0 - hit, (0, 0), 12.0)
            st, ms2 = attenuate_mid(st, need, band_lo=a.mid_band_lo,
                                       band_smooth=a.mid_band_smooth,
                                       strength=a.mid_scale, protect=prot)
            say(f"  star-layer carpet: mask mean {ms2['w_mean']:.3f}; "
                  f"mid band {ms2['mid_sky_before']:.5f} -> "
                  f"{ms2['mid_sky_after']:.5f} "
                  f"({100 * (ms2['mid_sky_after'] / max(ms2['mid_sky_before'], 1e-12) - 1):+.0f}%)")

        return st

    stars_in = stars
    stars = _prep_stars(stars)
    if a.carpet_no_dip and float(stars.max()) > 0:
        # the carpet gain / mid-band attenuation left the layer BELOW its own background round
        # stars (a dip at 6-13 px: the dark ring); the local background is a 31 px grey opening
        # of the treated layer, and no pixel ends below it unless the input already was
        k31 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
        bgl = cv2.dilate(cv2.erode(stars, k31), k31)
        floor_ = np.minimum(stars_in, bgl)
        n_low = int((stars < floor_ - 1e-6).any(axis=2).sum())
        stars = np.maximum(stars, floor_).astype(np.float32)
        print(f"  star layer: {n_low} px lifted back to their local background (no dip round stars)")
    snap("carpet", stars)
    if a.haze_relief > 0 and float(stars.max()) > 0:
        import haze_relief
        out, stars = haze_relief.relieve(out, stars, a.haze_relief, log=print)
    if a.star_colour_scale < 1.0 and float(stars.max()) > 0:
        import star_chroma
        stars = star_chroma.scale_layer(stars, a.star_colour_scale)
    if a.star_wing_cap > 0 and float(stars.max()) > 0:
        import star_chroma
        stars = star_chroma.cap_wings(stars, a.star_wing_cap)
    if a.star_colour_layer and a.star_chroma_max > 0 and float(stars.max()) > 0:
        import star_chroma
        stars = star_chroma.limit_layer(out, stars, a.star_chroma_max)
        snap("starcolour", stars)                  # the star layer after its colour limit
    if a.star_dr > 0 and a.star_balance <= 0 and float(stars.max()) > 0:   # tuned instead when balanced
        # Star dynamic range (owner 2026-11-28, row 39: "Boosting up faint stars and tamping
        # down really bright stars"): ONE curve on the whole star layer by each pixel's own
        # brightness (no masks): asinh(k L)/asinh(k) lifts faint stars and compresses bright
        # ones; colour ratios kept. The lift fades in between 2 and 5 x the layer's own noise,
        # so StarNet's speckle in the layer is not raised with the stars.
        L = stars.mean(axis=2)
        bgv = L[L <= np.percentile(L, 60)]
        nz = 1.4826 * float(np.median(np.abs(bgv - np.median(bgv)))) if bgv.size else 0.0
        k = float(a.star_dr)
        g = np.arcsinh(k * L) / np.arcsinh(k)
        w = np.clip((L - 2 * nz) / max(3 * nz, 1e-6), 0, 1)
        w = w * w * (3 - 2 * w)                        # smoothstep
        L2 = L + (g - L) * w
        before_hi = float((L > 0.9).mean())
        stars = np.clip(stars * (L2 / np.maximum(L, 1e-6))[..., None], 0, 1).astype(np.float32)
        Lq = L[L > 5 * nz] if nz > 0 else L[L > 0]
        lift = float(np.median(L2[L > 5 * nz] / np.maximum(Lq, 1e-6))) if Lq.size else 1.0
        print(f"  star dynamic range (k {k:g}): faint stars x{lift:.2f} (median, above 5x the layer noise "
              f"{nz:.4f}); pixels above 0.9: {100 * before_hi:.3f}% -> {100 * float((stars.mean(axis=2) > 0.9).mean()):.3f}%")
        snap("star_dr", stars)                     # the star layer after its dynamic-range curve
    if a.star_core_colour and float(stars.max()) > 0:
        import star_cores
        stars = star_cores.colour_cores(stars)
        snap("star_cores", stars)                  # the star layer, cores coloured
    if (a.star_balance > 0 or a.star_curve > 0) and float(stars.max()) > 0:
        stars = star_balance(out, stars, a.star_balance, fixed=a.star_curve)
        snap("star_dr", stars)                     # the star layer after its tuned dynamic-range curve
    if a.subject_floor > 0:
        # the subject up to the owner's line on the STARLESS picture, before the stars go back on, so
        # the star floor below still measures the stars against the lifted background (brightness_floor.py)
        import brightness_floor as BF
        out, _note = BF.solve(out, subject_floor=a.subject_floor)
        print(f"  {_note}")
        snap("subject_floor", out)
    if a.star_floor > 0 and float(stars.max()) > 0:
        stars = star_floor(out, stars, a.star_floor)
        snap("star_dr", stars)
    lstars = (_prep_stars(load(a.level_stars), say=lambda *x, **k: None)
              if a.level_stars is not None else None)
    if a.dualband_dab is not None and a.dualband_dab.exists():
        # the dual-band bias node's colour change (pipeline/line_bend.py finish_dab), on the FINISHED starless
        # picture right before the stars go back: the point tools/dualband_tuner.py previews, so its sliders and
        # the render agree (before the finisher, its saturation multiplied the change x1.56)
        # v26: the node SOLVES here, on this finished starless picture, to the cyan share reference photos keep
        _sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        from line_bend import solve_in_finisher
        with np.load(str(a.dualband_dab)) as z:
            pack = {k: (z[k].item() if z[k].ndim == 0 else z[k]) for k in z.files}
        # CHANNEL ORDER (2026-12-03): the finisher's pictures are BGR (load() reverses the FITS planes, as cv2 does);
        # the node's maps, OKLab and cyan sensor are RGB. Handed BGR, the node read NGC 7000's red nebula as cyan
        # (share 0.204 vs 0.002 true) and boosted hydrogen x1.73 -- the opposite of the OIII balance it exists for.
        out_rgb, rd = solve_in_finisher(np.ascontiguousarray(out[..., ::-1]), pack)
        out = np.ascontiguousarray(out_rgb[..., ::-1])
        snap("dualband", out)
        print(f"  dual-band bias v{rd['version']}: nebula cyan share {rd['cyan_before']} -> {rd['cyan_after']} "
              f"(reference band {rd['band'][0]}-{rd['band'][1]}): OIII x{rd['oiii_gain']}, hydrogen x{rd['h_gain']}, bend {rd['t']}"
              f"; blue balance {rd.get('blue_balance')}")
    pre_screen = out
    out = np.clip(1.0 - (1.0 - out) * (1.0 - stars), 0, 1)

    # Brightness-dependent core contrast, applied to the COMPOSED image and
    # held off the stars.
    #
    # Applying it to the starless layer instead — which is where it sat first
    # — lifts the base that stars are then screened onto, and they saturate:
    # qc_report D2 (star plateau) failed at 30-39 px against a limit of 12 in
    # every setting tried. Doing it after the screen, with the star layer
    # masked out the way attenuate_mid already protects stars from the
    # mid-band filter, leaves the star profiles exactly as the chain built
    # them and still reaches the nebulosity between them.
    if a.highlight_pivot > 0 and a.highlight_gain > 1.0:
        before = out.mean(axis=2)
        exp = highlight_expand(out, a.highlight_pivot, a.highlight_gain,
                               a.highlight_knee, a.highlight_centre)
        if float(stars.max()) > 0:
            sg = stars.mean(axis=2)
            hit = cv2.dilate((sg >= np.percentile(sg, a.star_pct)).astype(np.uint8),
                             np.ones((15, 15), np.uint8)).astype(np.float32)
            prot = cv2.GaussianBlur(hit, (0, 0), 6.0)[..., None]
            out = np.clip(exp * (1.0 - prot) + out * prot, 0, 1)
        else:
            out = exp
        after = out.mean(axis=2)
        lo = before <= a.highlight_pivot
        print(f"highlight: pivot {a.highlight_pivot:.3f} centre "
              f"{(a.highlight_centre or a.highlight_pivot + 0.20):.3f} gain "
              f"{a.highlight_gain:.2f} -> below the pivot "
              f"{100*float(lo.mean()):.1f}% of the frame moved by "
              f"{float(np.abs(after-before)[lo].max()):.5f} at worst; "
              f"p99 {float(np.percentile(before,99)):.4f} -> "
              f"{float(np.percentile(after,99)):.4f}")

    if a.sky_target > 0 or a.sky_grey:
        ref = out
        if lstars is not None:
            # star reduction (docs/LOOK_PLAN.md phase 1): the sky is measured the way
            # the render with the UNREDUCED stars measures it. Smaller stars put less
            # light into the darkest 40%, and the level re-centred the whole photo
            # by +1/255 (M 27, M 8, 2026-11-25); now only the stars change.
            ref = np.clip(1.0 - (1.0 - pre_screen) * (1.0 - lstars), 0, 1)
        gg = ref.mean(axis=2)
        bl = cv2.GaussianBlur(gg, (0, 0), 40)
        skym = bl <= np.percentile(bl, 40)
        if a.sky_grey:
            # TRUE-COLOUR SKY (owner 2026-11-26: "I just don't want the sky to look an
            # unnatural color"). Each channel's sky lands on the target, so the finished
            # empty sky is grey: NGC 246's came out slightly blue (b* -0.51). A linear-stage
            # neutralisation measured WORSE (the stretch re-tinted it: M 63 b* -0.36 ->
            # -1.97), so it is done here, on the finished frame. The chain asks for it only
            # away from the Milky Way, where the background has no colour of its own.
            med = [float(np.median(ref[..., c][skym])) for c in range(3)]
            # with the sky placed by the black point (sky_target 0: NGC 246, NGC 253) the
            # channels are only evened out, the sky's brightness is left where the solve put it
            lvl = a.sky_target if a.sky_target > 0 else float(np.mean(med))
            offs = [lvl - m for m in med]
            out = np.clip(out + np.array(offs, np.float32)[None, None, :], 0, 1)
            print(f"  sky made grey: channel shifts {offs[2]:+.4f} R {offs[1]:+.4f} G {offs[0]:+.4f} B")
        else:
            out = np.clip(out + (a.sky_target - float(np.median(gg[skym]))), 0, 1)
    snap("recombine", out)                         # stars screened back, highlights, sky level

    # Star colour limit (star_chroma.py), last, on the finished frame: the sky
    # shift above lowers the floor under the star wings and so raises their
    # relative colour, and that is part of what is being measured.
    if a.star_chroma_max > 0 and not (a.star_colour_layer and float(stars.max()) > 0):
        import star_chroma
        mask = (star_chroma.mask_from_layer(stars) if float(stars.max()) > 0
                else star_chroma.mask_from_peaks(out))
        out = star_chroma.limit(out, mask, a.star_chroma_max)
        snap("starcolour", out)

    # verify against the goal rather than asserting it
    g2 = out.mean(axis=2)
    sig2, _ = sigma_map(g2, a.win)
    p2, p98 = np.percentile(sig2, 2), np.percentile(sig2, 98)
    print(f"\nresult: noise spans {p2:.5f}..{p98:.5f} "
          f"= {p98 / max(p2, 1e-12):.2f}x across the frame "
          f"(was {np.percentile(sig, 98) / max(np.percentile(sig, 2), 1e-12):.2f}x)")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(a.out), (out * 255).astype(np.uint8),
                ([cv2.IMWRITE_JPEG_QUALITY, 95] if str(a.out).lower().endswith(('.jpg', '.jpeg')) else []))
    if a.dump_fits:
        # The finished frame at float precision, in the chain's FITS
        # convention (RGB, bottom-up), for a stage that runs AFTER this
        # finisher — the owner's rule is that AI denoise is the very last
        # step, and it should not be fed an 8-bit JPEG.
        from astropy.io import fits as _fits
        _fits.writeto(str(a.dump_fits),
                      np.moveaxis(out[::-1][..., ::-1], -1, 0).astype(np.float32),
                      overwrite=True)
        print(f"uniform_noise -> {a.dump_fits} (float, for a final stage)")
    if a.dump_stars_fits:
        from astropy.io import fits as _fits
        _fits.writeto(str(a.dump_stars_fits),
                      np.moveaxis(np.clip(stars, 0, 1)[::-1][..., ::-1], -1, 0).astype(np.float32),
                      overwrite=True)
        print(f"uniform_noise -> {a.dump_stars_fits} (the star layer as screened)")
    print(f"uniform_noise -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
