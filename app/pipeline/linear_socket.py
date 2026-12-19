#!/usr/bin/env python3
"""The LINEAR socket on a nonlinear node (owner 2026-12-10: "Can the tone solve also have a linear data input?").

Tone solve keeps its nonlinear main input (the starless picture) and accepts a second, LINEAR input.  The
linear frame is converted with EXACTLY the curves the main picture got:

    Stretch node's recorded curve  (protected_stretch writes <stretched>.curve.json)
    then Tone solve's own          (--black / --midtone, after the solve)

Only then is it blended in.  The blend is a colour reference against the MAIN PICTURE: the converted
linear frame's OKLab (a, b) minus the finished starless's (a, b), added back with the starless's own
brightness kept.  The main chain's own chroma smoothing / StarNet split are already in that picture, so
they cannot leak into the change.  That is the same place and the same colour-only rule as the dual-band
bias v25 change (finisher, just before the stars); brightness, noise and structure stay the main chain's.
`inverse_stretch` builds the linear A back from today's stretched v25 result with the same recorded curve.

A pipe that carries linear data into a nonlinear socket without declaring this conversion is an error
(web/pipeline_nodes.js and tools/pipeline_test.py check it), never silently accepted.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

VERSION = 2


def mtf(x: np.ndarray, lo: float, m: float) -> np.ndarray:
    y = np.clip((x - lo) / max(1.0 - lo, 1e-9), 0, 1)
    return y if abs(m - 0.5) < 1e-9 else ((m - 1) * y) / ((2 * m - 1) * y - m)


def read_curve(path: Path | None) -> dict:
    if path is None:
        return {}
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def apply_stretch(rgb: np.ndarray, spec: dict) -> np.ndarray:
    """The Stretch node's recorded curve on a linear RGB frame (H, W, 3, 0..1-ish).

    This is the same curve protected_stretch applied to the main image, not a per-channel approximation:
    the MTF runs on LUMINANCE and the linear colour ratios are re-imposed when `colour_preserve` is on, and
    the shadow-protection pivot (when `lp_sigmas` > 0) is the linear-through-the-origin branch below it.
    """
    if not spec:
        return np.clip(rgb, 0, 1).astype(np.float32)
    x = np.clip(np.asarray(rgb, np.float32), 0, None)
    lo, mid = float(spec.get("lo", 0.0)), float(spec.get("mid", 0.5))
    span = max(1.0 - lo, 1e-9)
    g = x.mean(-1) if x.ndim == 3 else x
    y = np.clip(mtf(np.clip((g - lo) / span, 0, 1), 0.0, mid), 0, 1)
    w = float(np.clip(spec.get("colour_preserve", 0.0), 0.0, 1.0))
    if w > 0 and x.ndim == 3:
        ratio = x / np.maximum(g[..., None], 1e-8)
        cp = np.clip(ratio * y[..., None], 0, 1)
        per = np.clip(mtf(np.clip((x - lo) / span, 0, 1), 0.0, mid), 0, 1)
        y = (1.0 - w) * per + w * cp
    elif x.ndim == 3:
        y = np.clip(mtf(np.clip((x - lo) / span, 0, 1), 0.0, mid), 0, 1)
    lp = float(spec.get("lp_sigmas", 0.0))
    if lp > 0:
        med, mad = float(spec.get("med", 0.0)), float(spec.get("mad", 0.0))
        pivot = med + lp * mad
        yl = float(mtf(np.array([np.clip((pivot - lo) / span, 0, 1)], np.float32), 0.0, mid)[0])
        lin = x * (yl / max(pivot, 1e-12))
        y = np.where((g < pivot)[..., None], lin, y) if x.ndim == 3 else np.where(g < pivot, lin, y)
    return np.clip(y, 0, 1).astype(np.float32)


def apply_tone(rgb: np.ndarray, black: float, midtone: float) -> np.ndarray:
    return np.clip(mtf(np.clip(rgb, 0, 1), float(black), float(midtone)), 0, 1).astype(np.float32)


def inverse_stretch(rgb: np.ndarray, spec: dict) -> np.ndarray:
    """Inverse of apply_stretch on a stretched RGB frame: the LINEAR frame whose Stretch curve gives `rgb`.

    Both operations are monotone in luminance (colour-preserve) or per channel (colour-preserve 0), so the
    inverse is a 1-D lookup built from the SAME `apply_stretch`, not an approximation.  Used to turn today's
    v25 stretched result into the linear A that Tone solve will convert back."""
    y = np.clip(np.asarray(rgb, np.float32), 0, 1)
    if not spec:
        return y.astype(np.float32)
    grid = np.linspace(0, 1, 8193, dtype=np.float32)
    if float(spec.get("colour_preserve", 0.0)) > 0 and y.ndim == 3:
        fwd = apply_stretch(grid[:, None, None], spec)[:, 0, 0]
        luma = y.mean(-1)
        lin_luma = np.interp(luma, fwd, grid).astype(np.float32)
        return np.clip(lin_luma[..., None] * (y / np.maximum(luma[..., None], 1e-8)), 0, None).astype(np.float32)
    out = np.empty_like(y)
    if y.ndim == 2:
        fwd = apply_stretch(grid[:, None], spec)[:, 0]
        return np.interp(y, fwd, grid).astype(np.float32)
    fwd = apply_stretch(grid[:, None], spec)[:, 0]
    for c in range(3):
        out[..., c] = np.interp(y[..., c], fwd, grid)
    return np.clip(out, 0, None).astype(np.float32)


def converted_colour(linear: np.ndarray, spec: dict, black: float, midtone: float) -> np.ndarray:
    """LINEAR -> Stretch curve -> Tone curve.  This is the exact conversion the main image got."""
    return apply_tone(apply_stretch(linear, spec), black, midtone)


def _fit(img: np.ndarray, H: int, W: int) -> np.ndarray:
    x = np.asarray(img, np.float32)
    if x.shape[:2] != (H, W):
        x = cv2.resize(x, (W, H), interpolation=cv2.INTER_AREA)
    return np.clip(x, 0, 1)


def blend(out: np.ndarray, linear_a: np.ndarray, linear_main: np.ndarray | None, spec: dict,
          black: float, midtone: float, strength: float = 1.0) -> tuple[np.ndarray, dict]:
    """Add the converted linear input's colour change to `out` (H, W, 3, top-down RGB); brightness kept.

    A is converted by the Stretch node's recorded curve and then Tone solve's own curve.  Its OKLab (a, b) is
    compared with the MAIN PICTURE'S (not with a converted raw linear reference): the main chain's own chroma
    smoothing and StarNet split are already in `out`, and subtracting a converted reference would inject their
    difference into the blend.  `linear_main` is used only to find the stars in the reference, so a residual
    star in A can never paint a star back into the starless picture."""
    from line_bend import _oklab, _from_oklab
    H, W = out.shape[:2]
    a = _fit(linear_a, H, W)
    ca = converted_colour(a, spec, black, midtone)
    lab_out = _oklab(np.clip(out, 0, 1).reshape(-1, 3)).reshape(out.shape)
    lab_a = _oklab(ca.reshape(-1, 3)).reshape(out.shape)
    delta = np.clip(lab_a[..., 1:] - lab_out[..., 1:], -0.25, 0.25)
    if linear_main is not None:
        # The main picture at Tone solve is STARLESS; the linear reference still contains its stars.  A star
        # core in A can differ by orders of magnitude more than any line colour, so keep the main picture's
        # colour there: the blend is a colour reference, never a way to put a star back.
        r = _fit(linear_main, H, W)
        L = r.mean(-1)
        hp = L - cv2.GaussianBlur(np.ascontiguousarray(L, np.float32), (0, 0), 3)
        v = hp[np.isfinite(hp)]
        sig = 1.4826 * float(np.median(np.abs(v - np.median(v)))) + 1e-12 if v.size else 1.0
        star = cv2.dilate((hp > 6.0 * sig).astype(np.uint8),
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0
        delta[star] = 0.0
    s = float(np.clip(strength, 0.0, 4.0))
    res = lab_out.copy()
    res[..., 1:] = np.clip(res[..., 1:] + s * delta, -0.5, 0.5)
    pic = np.clip(_from_oklab(res.reshape(-1, 3)).reshape(out.shape), 0, 1).astype(np.float32)
    rep = {"version": VERSION, "strength": s, "converted": "Stretch recorded curve, then Tone solve",
           "reference": "the main tone-solved starless (not a converted raw linear frame)",
           "delta_ab_mean": round(float(np.abs(s * delta).mean()), 6),
           "delta_ab_p99": round(float(np.percentile(np.abs(s * delta), 99)), 6),
           "a_linear": True, "curve": {k: spec.get(k) for k in ("lo", "mid", "target", "colour_preserve", "lp_sigmas")},
           "tone": {"black": float(black), "midtone": float(midtone)}}
    return pic, rep


def declare(pipe_type: str, socket: str) -> bool:
    """A linear pipe is legal into a nonlinear socket only where the socket declares a conversion."""
    return str(pipe_type).upper() == "F" and str(socket).lower() in ("linear", "linear-convert", "dualband-linear")
