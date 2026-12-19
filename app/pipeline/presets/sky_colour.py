#!/usr/bin/env python3
"""Make the SKY one colour everywhere, on the linear, colour-calibrated frame.

WHY
===
IC 4604 (2026-11-24): a magenta band along the bottom edge. Traced stage by
stage: after background extraction and PCC the bottom rows are only ~1% short
of blue (B/G 0.992 against 1.002 mid-frame), the horizon glow GraXpert leaves
behind. A hard stretch magnifies a small linear colour difference sitting at
the black point: by the stretched frame it is 5.7% (B/G 0.946), and saturation
does the rest. Nothing downstream can tell that band from nebula.

WHAT
====
Sky glow is ADDITIVE, so it is removed by subtraction, per channel:

  * 64 px block medians of each channel and of their mean (medians shrug off
    stars).
  * Sky blocks only: the dimmer half by luminance. Subjects, nebula cores and
    bright stars never enter the model.
  * Each channel's offset from the common sky level, fitted over the sky
    blocks with a degree-4 polynomial surface.
  * Subtract it. The three offsets are forced to sum to zero, so LUMINANCE IS
    UNCHANGED everywhere; only the sky's colour cast goes.

A POLYNOMIAL, not a smooth local model, on purpose. A Gaussian-smoothed model
(tried first) also modelled IC 4604's own faint blue reflection glow as sky
and halved its blue excess (+0.0059 -> +0.0028). A degree-4 surface follows
gradients and edge glow but is too stiff to fit a glow a few hundred pixels
across. Measured on IC 4604: band B/G bottom-vs-middle 0.0095 -> 0.0017
(deg 2: 0.0042, deg 3: 0.0027), glow blue excess +0.0045 -> +0.0053 (kept).

    python pipeline/presets/sky_colour.py IN.fits [OUT.fits] [--degree 4]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits

BLOCK = 64


def flatten_sky_colour(d: np.ndarray, degree: int = 4, sky_pct: float = 50.0):
    """d: (3, H, W) linear. Returns (corrected, per-channel offset model)."""
    _, H, W = d.shape
    hb, wb = H // BLOCK, W // BLOCK
    crop = d[:, :hb * BLOCK, :wb * BLOCK].reshape(3, hb, BLOCK, wb, BLOCK)
    blk = np.nanmedian(crop, axis=(2, 4)).astype(np.float64)             # (3, hb, wb)
    lum = blk.mean(axis=0)
    sky = lum <= np.percentile(lum, sky_pct)

    def terms(x, y):
        return [x ** i * y ** j for i in range(degree + 1) for j in range(degree + 1 - i)]
    yb, xb = np.mgrid[:hb, :wb]
    yb = (yb + 0.5) * BLOCK / H * 2 - 1
    xb = (xb + 0.5) * BLOCK / W * 2 - 1
    A = np.stack(terms(xb[sky], yb[sky]), 1)
    Y, X = np.mgrid[:H, :W].astype(np.float32)
    Y = (Y + 0.5) / H * 2 - 1
    X = (X + 0.5) / W * 2 - 1
    T = terms(X, Y)
    model = np.zeros((3, H, W), np.float32)
    for c in range(3):
        coef, *_ = np.linalg.lstsq(A, (blk[c] - lum)[sky], rcond=None)
        for k, t in zip(coef, T):
            model[c] += np.float32(k) * t
    model -= model.mean(axis=0, keepdims=True)                          # luminance kept
    return d - model, model


def edge_residual(d: np.ndarray, zone: float = 0.10, block: int = 32, sigma: float = 2.0,
                  sky_pct: float = 50.0):
    """Remove the background residual background extraction leaves AT THE
    FRAME EDGES, and nothing else.

    IC 4604 (2026-11-24): the stack carries horizon glow along one edge (red
    +0.019 over the mid-frame sky, ~75% of the sky level). GraXpert takes most
    of it but leaves +0.003 in the last rows; a hard stretch makes that +29
    8-bit levels of red. It is brightness as well as colour, so the colour
    step alone cannot reach it.

    No sky selection by brightness: the sky here is so uniform that the
    edge blocks, only 0.0014 brighter, rank at the 97-99th percentile and any
    "dimmer part" cut throws exactly them away (tried first). Instead, per
    edge and channel: medians of 8 px strips over six wide segments along the
    edge (a median over ~300 px ignores stars and anything compact), minus the
    sky just inside the zone, smoothed, faded to 0 at `zone` of the short side
    and subtracted. Edges are done one after another, so corners are not
    corrected twice. The interior is untouched by construction."""
    out = d.copy()
    z = int(zone * min(d.shape[1:]))
    strip, nseg = 8, 6
    worst = 0.0
    # (flip-to-bottom, flip-back): bring each edge to row 0, correct, restore
    views = [lambda x: x, lambda x: x[:, ::-1],
             lambda x: np.swapaxes(x, 1, 2), lambda x: np.swapaxes(x, 1, 2)[:, ::-1]]
    for v in views:
        e = v(out)                         # a view: writes land in `out`
        _, h, w = e.shape
        ns = z // strip
        segs = np.array_split(np.arange(w), nseg)
        cx = np.array([s.mean() for s in segs])
        # Full correction over most of the zone, fading only in its inner
        # fifth so there is no seam. A taper over the WHOLE zone took off only
        # half the residual mid-zone, and IC 4604's glow residual fades over
        # ~25% of the frame height, not a thin band.
        dd = (np.arange(ns) * strip + strip / 2) / z
        taper = np.where(dd < 0.8, 1.0, 0.5 * (1 + np.cos(np.pi * (dd - 0.8) / 0.2)))
        segf = np.array_split(np.arange(w), 24)
        cxf = np.array([s.mean() for s in segf])
        xn = cxf / max(w - 1, 1) * 2 - 1
        for c in range(3):
            # GLOW IS SMOOTH ALONG THE EDGE; AN OBSTRUCTION IS NOT. Each strip's
            # 24 narrow-segment medians get a degree-2 curve along the edge,
            # refitted with segments that stand ABOVE it rejected (lit foliage,
            # a bright cluster). The curve is the glow; what was rejected is
            # left alone, and nothing spreads sideways. Segment interpolation
            # (tried first) spread NGC 1365's foliage onto the sky beside it
            # and darkened it to 0.75 of the sky.
            ref = _robust_curve(xn, np.array([np.median(e[c, z:z + 64][:, s]) for s in segf]))
            fine = np.array([[np.median(e[c, i * strip:(i + 1) * strip][:, s]) for s in segf]
                             for i in range(ns)]) - ref[None, :]
            glow = np.array([_robust_curve(xn, r) for r in fine])
            k = np.exp(-0.5 * (np.arange(-3, 4) / 1.0) ** 2); k /= k.sum()
            glow = np.stack([np.convolve(np.pad(col, 3, mode="edge"), k, "valid") for col in glow.T], 1)
            # Only what RISES TOWARD THE EDGE, and never added light. Glow and
            # gradients brighten monotonically to the border; nebulosity that
            # merely sits near an edge does not, so a running minimum from the
            # edge inward keeps it out of the correction (M 42, the Veil and
            # other frame-filling nebulae must not be flattened at their edges).
            glow = np.maximum(np.minimum.accumulate(glow, axis=0), 0.0) * taper[:, None]
            # and never more than the spot's own excess (no darkening below sky)
            glow = np.minimum(glow, np.maximum(fine, 0.0))
            rows = np.repeat(glow, strip, axis=0)
            corr = np.stack([np.interp(np.arange(w), cxf, r) for r in rows])
            e[c, :ns * strip] -= corr.astype(e.dtype)
            worst = max(worst, float(np.abs(corr).max()))
    return out, worst


def _robust_curve(x: np.ndarray, y: np.ndarray, deg: int = 2, k: float = 2.5) -> np.ndarray:
    """Degree-`deg` fit of y(x), refitted with points standing more than k
    robust sigmas ABOVE the curve rejected. Returns the curve at x."""
    keep = np.ones(y.shape, bool)
    co = np.polyfit(x, y, deg)
    for _ in range(5):
        r = y - np.polyval(co, x)
        s = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep]))) + 1e-12
        new = r < k * s
        if new.sum() < deg + 3 or (new == keep).all():
            break
        keep = new
        co = np.polyfit(x[keep], y[keep], deg)
    return np.polyval(co, x)


def _bg_ratio(d: np.ndarray, lo: float, hi: float) -> float:
    H = d.shape[1]
    b = d[:, int(lo * H):int(hi * H)]
    return float(np.median(b[2]) / max(np.median(b[1]), 1e-9))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path, nargs="?")
    ap.add_argument("--degree", type=int, default=4,
                    help="polynomial degree of the sky-colour surface; 0 = skip")
    ap.add_argument("--edge-zone", type=float, default=0.40,
                    help="edge residual pass: fade-out depth as a fraction of "
                         "the short side; 0 = skip")
    a = ap.parse_args()
    with fits.open(a.src) as hdul:
        hdr = hdul[0].header.copy()
        d = hdul[0].data.astype(np.float32)
    if d.ndim != 3 or d.shape[0] != 3:
        print(f"sky-colour: {a.src.name} is not a 3-channel frame; left as is")
        return 0
    sky = float(np.median(d.mean(axis=0)))
    # FITS rows are bottom-up: row 0 is the BOTTOM of the picture.
    edge = lambda x: (float(np.median(x.mean(axis=0)[:int(0.02 * x.shape[1])]) / sky),
                      float(np.median(x.mean(axis=0)[-int(0.02 * x.shape[1]):]) / sky))
    out = d
    if a.edge_zone > 0:
        e0 = edge(out)
        out, worst = edge_residual(out, a.edge_zone, sky_pct=75.0)
        e1 = edge(out)
        print(f"sky-colour: edge residual removed (largest {worst / max(sky, 1e-9) * 100:.1f}% "
              f"of the sky); bottom/top 2% brightness vs sky {e0[0]:.3f}/{e0[1]:.3f}"
              f" -> {e1[0]:.3f}/{e1[1]:.3f}")
    if a.degree > 0:
        before = (_bg_ratio(out, 0.0, 0.03), _bg_ratio(out, 0.45, 0.55), _bg_ratio(out, 0.97, 1.0))
        out, model = flatten_sky_colour(out, a.degree)
        after = (_bg_ratio(out, 0.0, 0.03), _bg_ratio(out, 0.45, 0.55), _bg_ratio(out, 0.97, 1.0))
        print(f"sky-colour: largest channel offset removed {np.abs(model).max() / max(sky, 1e-9) * 100:.2f}% "
              f"of the sky; B/G bottom/middle/top {before[0]:.4f}/{before[1]:.4f}/{before[2]:.4f}"
              f" -> {after[0]:.4f}/{after[1]:.4f}/{after[2]:.4f}")
    fits.writeto(a.out or a.src, out.astype(np.float32), hdr, overwrite=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
