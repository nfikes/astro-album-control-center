#!/usr/bin/env python3
"""The Seestar's own residual pattern (tools/instrument_template.py) taken off every sub, in place on
Siril's converted sequence, BEFORE registration -- where the pattern still sits at the same sensor spot
on every frame (owner 2026-11-29: frame edges, "Make sure that everything is golden"). Each frame is
divided by (1 + template), colour plane by colour plane, like a flat-field touch-up.

The converted frame is checked against the raw sub it came from (the conversion list): same rows, or
rows flipped; anything else and the correction is skipped and says so.
"""
from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "data" / "instrument" / "seestar_s30pro_residual.npz"
ENABLED = False                          # OFF 2026-11-29: the raw subs carry no border pattern (edges +-0.03%); the template is the targets themselves (every sub centred on its target) -- see data/instrument/seestar_s30pro_residual.json


def _gain(shape: tuple[int, int], pat: str) -> np.ndarray | None:
    if not TEMPLATE.exists():
        return None
    z = np.load(TEMPLATE)
    names = [str(x) for x in z["names"]]
    H, W = shape
    g = np.zeros(shape, np.float32)
    seen = set()
    for k, (dy, dx) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        c = pat[k]
        name = c + ("1" if c == "G" and "G1" not in seen else ("2" if c == "G" else ""))
        seen.add(name)
        if name not in names:
            return None
        ph, pw = len(range(dy, H, 2)), len(range(dx, W, 2))
        t = z[name]
        b = int(z["block"])
        up = cv2.resize(t, (t.shape[1] * b, t.shape[0] * b), interpolation=cv2.INTER_CUBIC)
        full = np.zeros((ph, pw), np.float32)
        full[:min(ph, up.shape[0]), :min(pw, up.shape[1])] = up[:ph, :pw]
        if up.shape[0] < ph:                                  # the last partial block: hold the edge value
            full[up.shape[0]:, :] = full[up.shape[0] - 1:up.shape[0], :]
        if up.shape[1] < pw:
            full[:, up.shape[1]:] = full[:, up.shape[1] - 1:up.shape[1]]
        g[dy::2, dx::2] = full
    return g


def apply(work: Path, seq: str, log=print) -> str:
    """work: the folder holding <seq>.fits (Siril's -fitseq conversion) and <seq>_conversion.txt."""
    if not ENABLED:
        return "instrument correction: off"
    fseq, conv = work / f"{seq}.fits", work / f"{seq}_conversion.txt"
    if not (fseq.exists() and conv.exists() and TEMPLATE.exists()):
        return "instrument correction: skipped (no converted sequence, list or template)"
    m = re.match(r"'(.+?)' -> '.+?' image 0", conv.read_text(encoding="utf-8", errors="replace").splitlines()[0])
    if not m:
        return "instrument correction: skipped (conversion list unreadable)"
    raw0 = fits.getdata(m.group(1))
    pat = (fits.getheader(m.group(1)).get("BAYERPAT") or "RGGB").strip()
    gain = _gain(raw0.shape, pat)
    if gain is None:
        return "instrument correction: skipped (template does not fit this camera)"
    with fits.open(fseq, memmap=True) as h:
        n = len(h)
        locs = [(hd.fileinfo()["datLoc"], hd.header["BITPIX"], float(hd.header.get("BZERO", 0)),
                 float(hd.header.get("BSCALE", 1)), hd.data.shape) for hd in h]
        d0 = np.asarray(h[0].data)
    if d0.shape != raw0.shape:
        return "instrument correction: skipped (frame size differs from the raw sub)"
    if np.array_equal(d0, raw0):
        gmap = gain
    elif np.array_equal(d0, raw0[::-1]):
        gmap = gain[::-1]
    else:
        return "instrument correction: skipped (converted frame is neither the raw sub nor its flip)"
    f = 1.0 / (1.0 + gmap)
    dt = {16: ">i2", -32: ">f4", 32: ">i4", 8: "u1"}
    for loc, bitpix, bzero, bscale, shape in locs:
        if bitpix not in dt:
            return f"instrument correction: stopped (BITPIX {bitpix})"
        mm = np.memmap(fseq, dtype=dt[bitpix], mode="r+", offset=loc, shape=shape)
        phys = mm.astype(np.float32) * bscale + bzero
        out = phys * f
        if bitpix > 0:
            lo, hi = np.iinfo(np.dtype(dt[bitpix])).min, np.iinfo(np.dtype(dt[bitpix])).max
            mm[...] = np.clip(np.round((out - bzero) / bscale), lo, hi).astype(dt[bitpix])
        else:
            mm[...] = ((out - bzero) / bscale).astype(dt[bitpix])
        mm.flush()
        del mm
    return (f"instrument correction: {n} frames divided by the Seestar's residual pattern "
            f"({100 * float(gmap.min()):+.2f}% .. {100 * float(gmap.max()):+.2f}%)")
