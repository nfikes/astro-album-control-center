"""Colour from PSF-matched channels (owner 2026-12-07, M 33's blue star: "still a blue ring, see what is causing it
instead of band aiding it").

Cause, measured on M 33's subs (scratchpad blue_halo_subs.py): the blue channel's stars are wider than green's in
EVERY sub of every night -- blue wing/core over green's 1.25-2.2, highest when green is sharpest (good seeing), with
the focuser fixed per night. Autofocus focuses green; blue comes to focus a little behind it (the lens's colour
focus). So a star's wing holds more blue than its core: in the linear master the blue star's core is neutral
(B/G 1.05) and its 4-8 px wing B/G 2.8. Every colour step after that (colour-preserve, saturation) only shows it.

Fix at the cause: each channel is blurred to the WIDEST channel's star (a sharp part + a broad halo part, fitted
on the frame's own mean star profile), the colour RATIOS are taken from those matched channels, and the
luminance stays the sharp original. A star's colour is then the same across its whole profile; nothing is masked,
capped or invented (the light is only redistributed between channels' colour, never added).
"""
from __future__ import annotations

import cv2
import numpy as np


def _mean_star(img: np.ndarray, n: int = 150, R: int = 30):
    L = cv2.GaussianBlur(img.mean(axis=2).astype(np.float32), (0, 0), 1.5)
    loc = (L == cv2.dilate(L, np.ones((2 * R + 1, 2 * R + 1), np.uint8))) & (L > np.percentile(L, 99.8))
    ys, xs = np.nonzero(loc)
    sat = 0.9 * np.array([float(np.percentile(img[..., c], 99.999)) for c in range(3)])
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]; r = np.hypot(xx, yy)
    bgr = r >= R - 4
    acc, cand = np.zeros((2 * R + 1, 2 * R + 1, 3), np.float64), []
    for y, x in zip(ys, xs):
        if not (R < x < img.shape[1] - R - 1 and R < y < img.shape[0] - R - 1):
            continue
        s = img[y - R:y + R + 1, x - R:x + R + 1].astype(np.float64)
        if (s.max(axis=(0, 1)) >= sat).any():                     # saturated cores have no true profile
            continue
        s = s - np.median(s[bgr], axis=0)
        tot = s[r < R / 2].sum(axis=0)
        if (tot <= 0).any():
            continue
        cand.append((float(tot.sum()), s))          # flux-weighted: the bright stars carry the faint halo
    cand.sort(key=lambda t: -t[0])
    for _, s in cand[:n]:
        acc += s
    acc /= np.maximum(acc[r < R / 2].sum(axis=0), 1e-12)        # each channel's star to unit light
    return acc.astype(np.float32), r, len(cand[:n])


def _hwhm(p: np.ndarray, r: np.ndarray) -> float:
    pk = float(p[r < 1.0].mean())
    rs = np.arange(0.5, r.max(), 0.5)
    prof = np.array([p[(r >= a - 0.5) & (r < a + 0.5)].mean() for a in rs])
    below = np.nonzero(prof < 0.5 * pk)[0]
    return float(rs[below[0]]) if len(below) else 3.0


def _blur(x: np.ndarray, s: float) -> np.ndarray:
    return cv2.GaussianBlur(x, (0, 0), s) if s > 0.05 else x


def _k(x: np.ndarray, s1: float, s2: float, a: float) -> np.ndarray:
    """The matching kernel: a sharp part (Gaussian s1) and a broad halo part (Gaussian s2) holding share a."""
    return (1 - a) * _blur(x, s1) + a * _blur(x, s2)


def kernels(img: np.ndarray, log=print):
    """Per channel (s1, s2, a) that turns its mean star into the WIDEST channel's (most light outside the core):
    the blue star is green's with ~15% of its light moved to a halo out to ~12 px (M 33), which one Gaussian cannot
    fit (the inner rings matched while the 4-8 px wing stayed 2.7x blue)."""
    S, r, n = _mean_star(img)
    if n < 10:
        log(f"  PSF match: only {n} clean stars -- off")
        return None
    h = _hwhm(S[..., 1], r)
    edges = [0, 1.5 * h, 3 * h, 5 * h, 8 * h, 12 * h, 18 * h, 24 * h]
    prof = lambda p: np.array([p[(r >= lo) & (r < hi)].sum() for lo, hi in zip(edges[:-1], edges[1:])])
    out_share = [1 - prof(S[..., c])[0] / max(prof(S[..., c]).sum(), 1e-12) for c in range(3)]
    t = int(np.argmax(out_share))
    tgt = prof(S[..., t])
    ks = []
    for c in range(3):
        if c == t:
            ks.append((0.0, 0.0, 0.0)); continue
        best = (1e9, (0.0, 0.0, 0.0))
        for s1 in np.arange(0.0, 1.6 * h, 0.1 * h):
            for s2 in np.arange(1.0 * h, 14.0 * h, 0.5 * h):
                for a in np.arange(0.0, 0.61, 0.02):
                    e = float(((prof(_k(S[..., c], s1, s2, a)) / np.maximum(tgt, 1e-6) - 1) ** 2).sum())   # every ring alike
                    if e < best[0]:
                        best = (e, (float(s1), float(s2), float(a)))
        ks.append(best[1])
    fit = [prof(_k(S[..., c], *ks[c])) for c in range(3)]
    names = "RGB"
    log(f"  PSF match: {n} clean stars, green HWHM {h:.1f} px; widest channel {names[t]} (light outside the core "
        f"R {out_share[0]:.2f} G {out_share[1]:.2f} B {out_share[2]:.2f}); kernels (sharp s, halo s, halo share) "
        + ", ".join(f"{names[c]} {ks[c][0]:.1f}/{ks[c][1]:.1f}/{ks[c][2]:.2f}" for c in range(3) if c != t)
        + "; worst ring off by " + ", ".join(f"{names[c]} {100 * np.abs(fit[c] / np.maximum(tgt, 1e-6) - 1).max():.0f}%" for c in range(3) if c != t))
    return ks


def apply(img: np.ndarray, log=print) -> np.ndarray:
    """img: H x W x 3 LINEAR. Colour ratios from PSF-matched channels; luminance (channel mean) kept sharp."""
    ks = kernels(img, log)
    if ks is None or all(k[2] <= 0 and k[0] <= 0.05 for k in ks):
        return img
    m = np.stack([_k(img[..., c].astype(np.float32), *ks[c]) for c in range(3)], -1)
    y = img.mean(axis=2, keepdims=True)
    ym = m.mean(axis=2, keepdims=True)
    return np.clip(m / np.maximum(ym, 1e-12) * y, 0.0, None).astype(np.float32)
