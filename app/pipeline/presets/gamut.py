"""Gamut-safe colour: ONE rule for every step that re-imposes or boosts colour (owner 2026-12-06: M 8 "ultra
saturated and saturation is clipping meaning there is pixel detail loss ... make sure the rest of the pipeline can
deal with not clipping the pixels when applying its saturation boost").

A pixel is its luminance y plus a colour offset d (cp = y + d). r = how much of the room inside [0, 1] the offset
uses along its own line from grey (r > 1 = out of gamut). The old rule (knee 1.0) pins every r > 1 to exactly 1 --
"fitted to white": hue kept, but a whole patch of different r all land on the same edge and its detail is gone
(M 8 / M 42: ~690k px each). Below `knee` a pixel is untouched; above it r is eased with a rational shoulder (x/(1+x)) that only
approaches 1, so neighbouring pixels stay ordered and distinct. Luminance is never changed. knee 1.0 reproduces
the old hard fit exactly (so renders made before this keep their pixels).

Used by protected_stretch (colour-preserve), uniform_noise tone (colour-preserve) and uniform_noise's linear
saturation.
"""
from __future__ import annotations

import numpy as np


def ease(r: np.ndarray, knee: float) -> np.ndarray:
    """gamut use r -> r' <= 1: identity below the knee, rational shoulder above it (knee >= 1: hard cap at 1)."""
    if knee >= 1.0:
        return np.minimum(r, 1.0)
    out = r.astype(np.float32, copy=True)
    hi = r > knee
    x = (r[hi] - knee) / (1.0 - knee)
    out[hi] = knee + (1.0 - knee) * x / (1.0 + x)        # rational shoulder: still separates values far out
    return out


def room(y: np.ndarray, d: np.ndarray) -> np.ndarray:
    """largest scale s of the colour offset d (channel-last) keeping y + s*d inside [0, 1] (inf = no colour)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        up = np.where(d > 1e-7, (1.0 - y[..., None]) / d, np.inf)
        dn = np.where(d < -1e-7, y[..., None] / -d, np.inf)
    return np.minimum(up, dn).min(axis=-1)


def fit(y: np.ndarray, cp: np.ndarray, knee: float = 1.0, axis: int = -1):
    """cp (colour, channels on `axis`) pulled toward its own luminance y so every channel stays in [0, 1]; softly
    from `knee` of the room. Returns (colour, pixels eased, largest r)."""
    c = np.moveaxis(cp, axis, -1)
    yy = np.clip(y, 0.0, 1.0).astype(np.float32)
    d = c - yy[..., None]
    kmax = room(yy, d)
    r = np.where(np.isfinite(kmax), 1.0 / np.maximum(kmax, 1e-12), 0.0).astype(np.float32)
    s = np.where(r > 0, ease(r, knee) / np.maximum(r, 1e-12), 1.0)
    s = np.minimum(s, 1.0)
    out = yy[..., None] + d * s[..., None]
    return np.moveaxis(out, -1, axis), int((r > min(knee, 1.0)).sum()), float(r.max(initial=0.0))
