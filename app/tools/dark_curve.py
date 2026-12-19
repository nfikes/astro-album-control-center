#!/usr/bin/env python3
"""Dark curve: how a camera's dark frames change with sensor temperature (owner 2026-12-03: "making a dark curve?
Temperature to different qualities? ... for other telescopes without automatic darks, building your own dark library
is important to getting good pictures").

    python tools/dark_curve.py seestar_stash/darklibrary            # any folder of dark FITS (recursive)
    python tools/dark_curve.py <folder> --out data/dark_curve_lx90  # another camera's library

Reads each dark's sensor temperature, exposure, gain and stack count from its header (CCD-TEMP / SET-TEMP /
TEMPERAT, EXPTIME, GAIN, STACKCNT) or, failing that, its file name (..._20.0s_14.6C_...). Raw (Bayer) frames are
measured on same-colour neighbours, so the colour filter pattern never reads as noise.

Per dark, in ADU (the camera's raw units):
  level        median of the frame: the bias pedestal plus the dark current (what a dark subtracts)
  noise        per-pixel noise of the frame (same-colour neighbour differences / sqrt 2, robust); x sqrt(stack)
               = one sub's dark noise
  hot / warm   pixels above level + 10 / 5 noise, per million pixels (hot pixels grow with heat)
  glow         the brightest edge band (5% of the frame) above the centre: amplifier / sensor glow
  banding      spread of the row and the column means after their smooth trend: fixed-pattern stripes
Per group (exposure + gain), fitted over temperature: dark current doubling temperature (level = c + k*2^(T/Td))
and hot-pixel growth per degree. Writes <out>.json and <out>.png.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def _meta(p: Path, h) -> dict:
    def hv(*keys):
        for k in keys:
            if k in h and h[k] not in (None, ""):
                return float(h[k])
        return None
    t = hv("CCD-TEMP", "SET-TEMP", "TEMPERAT", "SENSOR-T")
    if t is None and (m := re.search(r"_(-?\d+(?:\.\d+)?)C_", p.name)):
        t = float(m.group(1))
    e = hv("EXPTIME", "EXPOSURE")
    if e is None and (m := re.search(r"_(\d+(?:\.\d+)?)s_", p.name)):
        e = float(m.group(1))
    return {"temp_c": t, "exposure_s": e, "gain": hv("GAIN"), "stack": int(hv("STACKCNT", "NCOMBINE") or 1)}


def measure(p: Path) -> dict:
    from astropy.io import fits
    import cv2
    h = fits.getheader(p)
    d = fits.getdata(p).astype(np.float32)
    if d.ndim == 3:
        d = d.mean(0)
    m = _meta(p, h)
    level = float(np.median(d))
    mean = float(np.mean(d[d < 65500]))
    # same-colour neighbours: two columns apart (a 2x2 Bayer repeats every 2 px)
    diff = (d[:, 2:] - d[:, :-2]) / math.sqrt(2)
    # sigma-clipped std (hot pixels out): the MAD of integer data comes in steps (the Seestar's read 23.44, 30.47,
    # 30.47, 37.51 ...), too coarse to fit a curve through
    v = diff[np.isfinite(diff)].ravel()
    mu, sd = float(np.median(v)), float(v.std())
    for _ in range(5):
        k = v[np.abs(v - mu) < 4 * sd]
        mu, sd = float(k.mean()), float(k.std())
    noise = sd
    over = d - level
    hot = int((over > 10 * noise).sum())
    warm = int((over > 5 * noise).sum())
    H, W = d.shape
    b = max(8, int(0.05 * min(H, W)))
    centre = float(np.median(d[H // 3:2 * H // 3, W // 3:2 * W // 3]))
    edges = {"top": d[:b], "bottom": d[-b:], "left": d[:, :b], "right": d[:, -b:]}
    glow = {k: float(np.median(v)) - centre for k, v in edges.items()}
    gk = max(glow, key=glow.get)
    rows, cols = np.median(d, 1), np.median(d, 0)
    def detrend(v):
        return v - cv2.GaussianBlur(v.reshape(-1, 1).astype(np.float32), (0, 0), 25).ravel()
    mpx = H * W / 1e6
    return {"file": p.name, **m, "level": round(level, 1), "mean": round(mean, 1), "noise": round(noise, 2),
            "noise_per_sub": round(noise * math.sqrt(m["stack"]), 2),
            "hot_per_mpx": round(hot / mpx, 1), "warm_per_mpx": round(warm / mpx, 1),
            "glow": round(glow[gk], 2), "glow_edge": gk,
            "banding_rows": round(float(np.std(detrend(rows))), 3), "banding_cols": round(float(np.std(detrend(cols))), 3),
            "saturated": int((d >= 65500).sum())}


def fit(rows: list) -> dict:
    """Dark current from the NOISE: a CMOS dark's median sits on a fixed pedestal (the Seestar's stays at 1104-1110 ADU
    from 15 to 28 C), but dark current adds shot noise, so noise^2 = read^2 + k * 2^(T/Td); Td = doubling temperature."""
    T = np.array([r["temp_c"] for r in rows], float)
    V = np.array([r["noise_per_sub"] ** 2 for r in rows], float)
    out = {}
    if len(T) >= 3:
        best = None
        for td in np.arange(2.0, 30.0, 0.1):
            x = 2 ** (T / td)
            A = np.vstack([np.ones_like(x), x]).T
            coef, *_ = np.linalg.lstsq(A, V, rcond=None)
            err = float(np.sum((A @ coef - V) ** 2))
            if coef[1] > 0 and coef[0] >= 0 and (best is None or err < best[0]):
                best = (err, td, coef)
        if best:
            err, td, (c, k) = best
            out["noise_fit"] = {"read_noise_adu": round(math.sqrt(c), 1), "k": float(k), "doubling_temp_c": round(float(td), 1)}
        hp = np.array([max(r["hot_per_mpx"], 0.1) for r in rows])
        sl, _ = np.polyfit(T, np.log(hp), 1)
        out["hot_growth_per_c"] = round(float(math.exp(sl) - 1), 3)          # 0.11 = +11% hot pixels per degree
        out["hot_doubling_c"] = round(float(math.log(2) / sl), 1) if sl > 0 else None
    return out


def chart(groups: dict, png: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("noise_per_sub", "Dark noise per sub (ADU)"), ("mean", "Mean dark level (ADU)"),
              ("hot_per_mpx", "Hot pixels per megapixel"), ("warm_per_mpx", "Warm pixels per megapixel"),
              ("glow", "Edge glow over centre (ADU)"), ("banding_rows", "Row banding (ADU)")]
    ink, grid, hue = "#1f2430", "#d9dde5", "#2f6fdb"
    fig, axs = plt.subplots(2, 3, figsize=(12, 6.4), dpi=120)
    for (key, title), ax in zip(panels, axs.ravel()):
        for gname, g in groups.items():
            rows = sorted(g["darks"], key=lambda r: r["temp_c"])
            T = [r["temp_c"] for r in rows]; V = [r[key] for r in rows]
            ax.plot(T, V, "-", color=hue, lw=2, zorder=2)
            ax.plot(T, V, "o", ms=7, color=hue, mec="white", mew=2, zorder=3)
            if key == "noise_per_sub" and "noise_fit" in g["fit"]:
                f = g["fit"]["noise_fit"]; t = np.linspace(min(T), max(T), 100)
                ax.plot(t, np.sqrt(f["read_noise_adu"] ** 2 + f["k"] * 2 ** (t / f["doubling_temp_c"])), "--", color=hue, lw=1, alpha=.6, zorder=1)
                ax.annotate(f"dark current doubles every {f['doubling_temp_c']} °C", (0.03, 0.9), xycoords="axes fraction", color=ink, fontsize=9)
            if key == "hot_per_mpx" and g["fit"].get("hot_doubling_c"):
                ax.annotate(f"+{g['fit']['hot_growth_per_c']:.0%} per °C (doubles every {g['fit']['hot_doubling_c']} °C)",
                            (0.03, 0.9), xycoords="axes fraction", color=ink, fontsize=9)
        ax.set_title(title, fontsize=10, color=ink, loc="left")
        ax.set_xlabel("sensor °C", fontsize=8, color="#5a6070")
        ax.grid(True, color=grid, lw=.6); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(grid)
        ax.tick_params(colors="#5a6070", labelsize=8)
    g0 = next(iter(groups))
    fig.suptitle(f"Dark curve · {g0} · {len(groups[g0]['darks'])} master darks", x=0.01, ha="left", fontsize=12, color=ink)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(png, facecolor="white")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "dark_curve")
    a = ap.parse_args()
    files = sorted(p for p in a.folder.rglob("*") if p.suffix.lower() in (".fit", ".fits", ".fts"))
    rows = [measure(p) for p in files]
    rows = [r for r in rows if r["temp_c"] is not None]
    groups = {}
    for r in rows:
        k = f"{r['exposure_s']:g} s, gain {r['gain']:g}" if r["gain"] is not None else f"{r['exposure_s']:g} s"
        groups.setdefault(k, {"darks": []})["darks"].append(r)
    for g in groups.values():
        g["darks"].sort(key=lambda r: r["temp_c"])
        g["fit"] = fit(g["darks"])
    a.out.with_suffix(".json").write_text(json.dumps({"folder": str(a.folder), "groups": groups}, indent=1), encoding="utf-8")
    chart(groups, a.out.with_suffix(".png"))
    for k, g in groups.items():
        print(f"{k}: {len(g['darks'])} darks  fit {g['fit']}")
        for r in g["darks"]:
            print(f"  {r['temp_c']:5.1f} °C  level {r['level']:7.1f}  mean {r['mean']:7.1f}  noise/sub {r['noise_per_sub']:5.2f}  hot {r['hot_per_mpx']:6.1f}/Mpx"
                  f"  warm {r['warm_per_mpx']:6.1f}/Mpx  glow {r['glow']:+6.2f} ({r['glow_edge']})  bands {r['banding_rows']:.2f}/{r['banding_cols']:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
