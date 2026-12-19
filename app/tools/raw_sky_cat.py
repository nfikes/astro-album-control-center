#!/usr/bin/env python3
"""What every Gaia star should measure through THIS telescope: red, green and blue, with either filter.

Part of the sky dome made from raw data (tools/raw_sky.py; owner 2026-12-14: "the sky dome should be made from raw data so
that it is as uniform as can be"). A raw sub is a count of light times something nobody knows: the haze that night, the
height above the horizon, the filter. Its own stars say what that something is, as long as we know what they should read.
Gaia measured the spectrum of 29.8 million of them, and Siril keeps that catalogue on this disk for SPCC. Here each
spectrum is put through the sensor's curve and the filter's, which gives the star's counts in each channel.

    python tools/raw_sky_cat.py            # once; ~3 minutes; data/.raw_sky/gaia_rgb.npz

Units: a white star (white = an average spiral galaxy, the white reference of the album's own colour calibration) of G
magnitude 15 is 1.0 in every channel of both filters.

Siril's file: 128 bytes of header, 16384 running counts (HEALPix level 8, nested, this file's 1/48 of the sky), then 701
bytes a star: ra, dec (int32, 360/2^31 deg), proper motion (int16 x 2, mas/yr), magnitude (int16, 0.001), an exponent
(int8) and 343 fluxes (float16, 336-1020 nm in steps of 2, W/m2/nm x 10^-exponent).
"""
from __future__ import annotations

import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get("RAW_SKY") or ROOT / "data" / ".raw_sky")
CAT = OUT / "gaia_rgb.npz"
XP = Path(os.path.expanduser("~/.local/share/siril/gaia_photometric.dat"))
CURVES = Path(os.path.expanduser("~/AppData/Local/siril-spcc-database"))
FAINT = 14.2
WL = np.arange(336, 1021, 2, dtype=np.float64)
FILTERS = ("IRCUT", "LP")
REC = np.dtype([("ra", "<i4"), ("dec", "<i4"), ("pra", "<i2"), ("pdec", "<i2"), ("mag", "<i2"), ("exp", "i1"), ("f", "<f2", 343)])


def _curve(o: dict) -> np.ndarray:
    w, v = np.asarray(o["wavelength"]["value"], float), np.asarray(o["values"]["value"], float)
    if str(o["wavelength"].get("units", "nm")).lower().startswith("ang"):
        w = w / 10
    return np.interp(WL, w, v / float(o["values"].get("range") or 1), left=0, right=0)


def _read(p: str) -> list:
    d = json.loads((CURVES / p).read_text(encoding="utf-8"))
    return d if isinstance(d, list) else [d]


def weights() -> np.ndarray:
    """[343, 6]: spectrum -> counts of R, G, B with IRCUT then R, G, B with LP, white-balanced."""
    sens = {o["channel"]: _curve(o) for o in _read("osc_sensors/ZWO_Seestar_S30.json")}
    filt = {"IRCUT": _curve(_read("osc_filters/UV-IR-Block.json")[0]), "LP": _curve(_read("osc_filters/ZWO_Seestar_LP.json")[0])}
    white = _curve(_read("wb_refs/Average_spiral_galaxy.json")[0])
    cols = []
    for f in FILTERS:
        for c in ("RED", "GREEN", "BLUE"):
            k = sens[c] * filt[f] * WL                         # photons, not energy
            cols.append(k / (white @ k))
    W = np.stack(cols, 1)
    # how bright a white source of G = 15 is: Gaia's G is close to flat in photons over 400-900 nm
    g = np.clip(np.minimum((WL - 330) / 120, (1000 - WL) / 250), 0, 1) * 0.7 * WL
    return W * (white @ g), g


def build() -> None:
    from concurrent.futures import ThreadPoolExecutor
    W, g = weights()
    W32 = np.column_stack([W, g]).astype(np.float32)
    t0 = time.time()

    def one(n: int):
        p = XP / f"siril_cat1_healpix8_xpsamp_{n}.dat"
        head = np.fromfile(p, "<u4", 16384, offset=128)
        out, pix = [], np.repeat(np.arange(16384), np.diff(np.r_[0, head.astype(np.int64)])) + n * 16384
        for a in range(0, int(head[-1]), 200000):
            b = np.fromfile(p, REC, min(200000, int(head[-1]) - a), offset=128 + 65536 + a * REC.itemsize)
            k = np.flatnonzero(b["mag"] <= FAINT * 1000)
            if not len(k):
                continue
            s = b[k]
            f = np.nan_to_num(s["f"].astype(np.float32)) * (10.0 ** (16 - s["exp"].astype(np.float64)))[:, None].astype(np.float32)
            out.append(np.column_stack([s["ra"] * (360 / 2 ** 31), s["dec"] * (360 / 2 ** 31), s["pra"], s["pdec"], s["mag"] / 1000,
                                        f @ W32, pix[a:a + 200000][k]]))
        return np.vstack(out) if out else np.zeros((0, 13))
    with ThreadPoolExecutor(4) as ex:
        parts = []
        for n, r in enumerate(ex.map(one, range(48))):
            parts.append(r)
            print(f"@@WL {100 * (n + 1) / 48:.0f} Gaia chunk {n + 1}/48", flush=True)
    a = np.vstack(parts)
    # the zero: synthetic G against the catalogue's own G
    zp = np.median(np.log10(np.maximum(a[:, 11], 1e-12)) + 0.4 * (a[:, 4] - 15))
    f = (a[:, 5:11] / 10 ** zp).astype(np.float32)
    sc = 1.4826 * np.median(np.abs(np.log10(np.maximum(a[:, 11], 1e-12)) + 0.4 * (a[:, 4] - 15) - zp)) * 2.5
    OUT.mkdir(parents=True, exist_ok=True)
    idx = np.searchsorted(a[:, 12], np.arange(48 * 16384 + 1))
    np.savez(CAT, ra=a[:, 0], dec=a[:, 1], pm=a[:, 2:4].astype(np.float32), mag=a[:, 4].astype(np.float32), f=f, idx=idx)
    print(f"{len(a)} stars to G {FAINT}, synthetic G agrees to {sc:.3f} mag, {time.time() - t0:.0f} s")


@lru_cache(1)
def load() -> dict:
    z = np.load(CAT)
    d = {k: z[k] for k in z.files}
    r, c = np.radians(d["ra"]), np.radians(d["dec"])
    d["v"] = np.column_stack([np.cos(c) * np.cos(r), np.cos(c) * np.sin(r), np.sin(c)]).astype(np.float32)
    v = np.zeros((48 * 64, 3))                                 # level-4 cells: centre and reach, for a quick cone search
    lo = d["idx"][::256]
    for i in range(48 * 64):
        s = d["v"][lo[i]:lo[i + 1]]
        if len(s):
            v[i] = s.mean(0)
    d["cell"], d["lo"] = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9), lo
    return d


def cone(ra: float, dec: float, radius: float, faint: float = FAINT, year: float = 2026.8) -> dict:
    """Stars within `radius` degrees: ra, dec (deg, moved to `year`), mag, f [n, 6]."""
    d = load()
    r, c = np.radians(ra), np.radians(dec)
    p = np.array([np.cos(c) * np.cos(r), np.cos(c) * np.sin(r), np.sin(c)])
    near = np.flatnonzero(d["cell"] @ p > np.cos(np.radians(min(179, radius + 4.5))))
    k = np.concatenate([np.arange(d["lo"][i], d["lo"][i + 1]) for i in near]) if len(near) else np.zeros(0, int)
    k = k[(d["v"][k] @ p > np.cos(np.radians(radius))) & (d["mag"][k] <= faint)]
    dt = (year - 2016.0) / 3.6e6
    dd = d["dec"][k] + d["pm"][k, 1] * dt
    return {"ra": d["ra"][k] + d["pm"][k, 0] * dt / np.cos(np.radians(dd)), "dec": dd, "mag": d["mag"][k], "f": d["f"][k]}


if __name__ == "__main__":
    build()
    sys.exit(0)
