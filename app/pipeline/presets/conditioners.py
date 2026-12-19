#!/usr/bin/env python3
"""Conditioning steps that prepare the image for the stretch and for saturation (candidates,
owner 2026-11-27, off by default):

  "Put something behind the stretch step that will condition the image to work better with
   the stretch. Same with the saturation, something needs to go behind it to prepare for
   saturation so we aren't getting artifacts."

prestretch_chroma(f, k, deep)   LINEAR, just before protected_stretch's curve. The per-channel
    stretch turns a 1% channel difference in the faint sky into 4-64 px colour blotches. The
    colour differences d_c = f_c - L (L = the channels' mean, so luminance is exactly kept) are
    split into octaves 4-8 / 8-16 / 16-32 / 32-64 px; each octave is shrunk by one Wiener gain
    g = E / (E + (k s)^2), E = that octave's local colour energy (all three channels, smoothed at
    its own scale), s = the octave's own colour noise measured on the deep sky. The same g for
    the three channels keeps sum(d) = 0, so luminance is untouched; real colour (E >> s^2) keeps
    g ~ 1. With a deep-sky weight map (1 = deep sky, 0 = the subject's catalogue zone) the gain
    only acts away from the subject.

presat_chroma(img, k)   on the STARLESS layer just before saturation (display space, BGR 0..1).
    Saturation multiplies whatever colour is there, noise included (+83% sky colour noise on
    M 33). a* and b* are smoothed by a guided filter with the luminance as guide (edges of real
    structure kept), at 8 px then 32 px, and the result is blended in by local SNR: low-SNR
    (sky, faint) pixels take the smoothed colour, high-SNR (subject) keep theirs; the weight is
    feathered at 32 px so it draws no boundary.
"""
from __future__ import annotations

import cv2
import numpy as np

EDGES = (4, 8, 16, 32, 64)


def _box(x: np.ndarray, r: int) -> np.ndarray:
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1))


def guided(I: np.ndarray, p: np.ndarray, r: int, eps: float) -> np.ndarray:
    """He et al.'s guided filter (grey guide), box radius r."""
    mI, mp = _box(I, r), _box(p, r)
    cov = _box(I * p, r) - mI * mp
    var = _box(I * I, r) - mI * mI
    a = cov / (var + eps)
    b = mp - a * mI
    return (_box(a, r) * I + _box(b, r)).astype(np.float32)


def prestretch_chroma(f: np.ndarray, k: float, deep: np.ndarray | None = None, log=print) -> np.ndarray:
    """f: (3, H, W) linear; deep: (H, W) 1 = deep sky, 0 = subject zone (or None)."""
    L = f.mean(axis=0)
    d = f - L[None]
    b40 = cv2.GaussianBlur(L, (0, 0), 40)
    sky = b40 <= np.percentile(b40, 40)
    if deep is not None:
        sky &= deep > 0.5
    blur = {s: np.stack([cv2.GaussianBlur(d[c], (0, 0), s) for c in range(3)]) for s in EDGES}
    out = blur[EDGES[-1]].copy()                    # the colour above 64 px: kept as it is
    fine = d - blur[EDGES[0]]                       # below 4 px: the existing chroma smoothing's job
    rep = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        B = blur[lo] - blur[hi]
        s = float(np.sqrt(np.mean([np.median(B[c][sky] ** 2) for c in range(3)])))
        E = cv2.GaussianBlur((B * B).sum(axis=0), (0, 0), lo)
        g = E / (E + (k * s) ** 2 * 3.0 + 1e-30)
        if deep is not None:
            g = 1.0 - deep * (1.0 - g)
        out += B * g[None].astype(np.float32)
        rep.append(f"{lo}-{hi}px x{float(np.median(g[sky])):.2f}")
    res = (L[None] + out + fine).astype(np.float32)
    log(f"  pre-stretch colour conditioning (k {k:g}): deep-sky colour gain by octave " + ", ".join(rep)
        + "; luminance exactly kept")
    return res


def presat_chroma(img: np.ndarray, k: float, log=print) -> np.ndarray:
    lab = cv2.cvtColor(np.clip(img, 0, 1).astype(np.float32), cv2.COLOR_BGR2Lab)
    L = lab[..., 0] / 100.0
    L8 = cv2.GaussianBlur(L, (0, 0), 8)
    b40 = cv2.GaussianBlur(L, (0, 0), 40)
    skm = b40 <= np.percentile(b40, 40)
    sky = float(np.median(L8[skm]))
    s8 = 1.4826 * float(np.median(np.abs(L8[skm] - sky)))
    fineL = L - cv2.GaussianBlur(L, (0, 0), 2)
    sL = 1.4826 * float(np.median(np.abs(fineL[skm] - np.median(fineL[skm]))))
    snr = (L8 - sky) / max(s8, 1e-9)
    t = np.clip((snr - k) / max(k, 1e-6), 0, 1)
    keep = t * t * (3 - 2 * t)                       # 0 below k sigma, 1 from 2k
    keep = np.maximum(keep, cv2.GaussianBlur(keep, (0, 0), 32))   # feathered outward, no edge
    w = (1.0 - keep).astype(np.float32)
    before = [float(lab[..., c][skm].std()) for c in (1, 2)]
    for c in (1, 2):
        ch = lab[..., c]
        sm = guided(L, ch, 8, (3 * sL) ** 2)
        sm = guided(L, sm, 32, (3 * sL) ** 2)
        lab[..., c] = ch * (1 - w) + sm * w
    after = [float(lab[..., c][skm].std()) for c in (1, 2)]
    out = np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2BGR), 0, 1).astype(np.float32)
    log(f"  pre-saturation colour conditioning (k {k:g}): smoothed (guided by luminance, 8 + 32 px) on "
        f"{100 * float((w > 0.5).mean()):.0f}% of the frame (SNR under {k:g}-{2 * k:g}); sky a*/b* spread "
        f"{before[0]:.3f}/{before[1]:.3f} -> {after[0]:.3f}/{after[1]:.3f}")
    return out


def smooth_chroma(img: np.ndarray, r: float, log=print) -> np.ndarray:
    """Colour noise averaged away, guided by the picture's own brightness -- the same filter at every pixel (owner
    2026-11-28: no keep-out regions or masks). Owner 2026-12-12: "I see the leopard spots they come from saturation
    prep" -- the Stretch turns the linear frame's colour noise into 2-12 px pink/cyan blotches; Saturation prep's
    by-value shrink then greys the colour between them, so the blotches stand out as islands. Averaging the colour
    first (a guided filter on a*/b* with lightness as the guide, radius r) leaves colour edges that follow brightness
    edges and evens out colour on flat sky; lightness is untouched. M 8 lossless crop: blotches 0.43 -> 0.16 at r 12,
    large-scale colour unchanged (1.392 -> 1.395)."""
    lab = cv2.cvtColor(np.clip(img, 0, 1).astype(np.float32), cv2.COLOR_BGR2Lab)
    L = lab[..., 0] / 100.0
    fineL = L - cv2.GaussianBlur(L, (0, 0), 2)
    sL = 1.4826 * float(np.median(np.abs(fineL - np.median(fineL))))      # the grain of lightness: an edge must beat it
    before = [float((cv2.GaussianBlur(lab[..., c], (0, 0), 2) - cv2.GaussianBlur(lab[..., c], (0, 0), 12)).std())
              for c in (1, 2)]
    for c in (1, 2):
        lab[..., c] = guided(L, lab[..., c], int(round(r)), (3 * sL) ** 2)
    after = [float((cv2.GaussianBlur(lab[..., c], (0, 0), 2) - cv2.GaussianBlur(lab[..., c], (0, 0), 12)).std())
             for c in (1, 2)]
    log(f"  colour smoothing (guided by lightness, r {r:g}, the same everywhere): 2-12 px colour blotches "
        f"a* {before[0]:.2f} -> {after[0]:.2f}, b* {before[1]:.2f} -> {after[1]:.2f}; lightness untouched")
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2BGR), 0, 1).astype(np.float32)


def value_chroma(img: np.ndarray, k: float, log=print) -> np.ndarray:
    """Colour noise shrunk BY VALUE, the same function at every pixel (owner 2026-11-28: no
    keep-out regions or masks). Each pixel's CIELAB chroma C is scaled by C^2 / (C^2 + T^2),
    T = k x the colour noise per channel measured once on the frame's darkest 40% (a global
    statistic): colour at the noise level shrinks, real colour (C >> T) is kept, hue kept,
    lightness untouched."""
    lab = cv2.cvtColor(np.clip(img, 0, 1).astype(np.float32), cv2.COLOR_BGR2Lab)
    L = lab[..., 0]
    dark = cv2.GaussianBlur(L, (0, 0), 8) <= np.percentile(cv2.GaussianBlur(L, (0, 0), 8), 40)
    s = float(np.mean([1.4826 * np.median(np.abs(lab[..., c][dark] - np.median(lab[..., c][dark]))) for c in (1, 2)]))
    T = k * s
    C2 = lab[..., 1] ** 2 + lab[..., 2] ** 2
    f = (C2 / (C2 + T * T + 1e-12)).astype(np.float32)
    lab[..., 1] *= f
    lab[..., 2] *= f
    log(f"  colour noise by value (k {k:g}): chroma x C^2/(C^2+T^2), T = {T:.2f} (colour noise {s:.2f} per "
        f"channel); a pixel at the noise level keeps {1 / (1 + k * k):.0%} of its colour, real colour kept")
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2BGR), 0, 1).astype(np.float32)


def starless_sharpen(img: np.ndarray, amount: float, log=print) -> np.ndarray:
    """Whole-layer multi-scale sharpen of the STARLESS layer (owner 2026-11-28: "maybe we can handle
    sharpness in the split stage"; stars are separate, so no halos): L += amount x (G1 - G8), the
    2-8 px band (the < 2 px grain is not boosted), lightness only, the same everywhere."""
    lab = cv2.cvtColor(np.clip(img, 0, 1).astype(np.float32), cv2.COLOR_BGR2Lab)
    L = lab[..., 0]
    band = cv2.GaussianBlur(L, (0, 0), 1) - cv2.GaussianBlur(L, (0, 0), 8)
    lab[..., 0] = np.clip(L + amount * band, 0, 100)
    log(f"  starless sharpen: 2-8 px band x{1 + amount:g} on the whole starless layer (lightness only)")
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2BGR), 0, 1).astype(np.float32)
