#!/usr/bin/env python3
"""The Seestar's own residual brightness pattern across the sensor, measured from raw subs of many
different fields (owner 2026-11-29: frame edges -- "Make sure that everything is golden").

Each raw CFA sub, per colour plane (R, G1, G2, B at half size): 8x8-px block medians (stars drop out of a
block median), divided by the sub's own smooth sky (a 2nd-order surface, sigma-clipped) -> its relative
residual. The fields differ from sub to sub, so the sky's own structure lands somewhere else every time;
what stays put on the sensor is the instrument: the border brightening, amp glow, flat residual. The
template is the per-block MEDIAN over all subs. A split-half check (two disjoint sets of targets) shows
whether it is the instrument (the halves agree) or noise.

    python tools/instrument_template.py [--per 8] [--out data/instrument/seestar_s30pro_residual.npz]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

ROOT = Path(__file__).resolve().parent.parent
STASH = ROOT / "seestar_stash"
B = 8                                   # block size, CFA-plane px


def planes(d: np.ndarray, pat: str) -> dict[str, np.ndarray]:
    out = {}
    for k, (dy, dx) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        name = pat[k] + ("1" if pat[k] == "G" and "G1" not in out else ("2" if pat[k] == "G" else ""))
        out[name] = d[dy::2, dx::2].astype(np.float32)
    return out


def block_median(p: np.ndarray) -> np.ndarray:
    h, w = (p.shape[0] // B) * B, (p.shape[1] // B) * B
    return np.median(p[:h, :w].reshape(h // B, B, w // B, B).transpose(0, 2, 1, 3).reshape(h // B, w // B, B * B), axis=2)


def smooth_sky(m: np.ndarray) -> np.ndarray:
    h, w = m.shape
    yy, xx = np.mgrid[0:h, 0:w]
    y, x = (yy / h - 0.5).ravel(), (xx / w - 0.5).ravel()
    A = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], axis=1)
    v = m.ravel().astype(np.float64)
    use = np.isfinite(v)
    for _ in range(6):
        c, *_ = np.linalg.lstsq(A[use], v[use], rcond=None)
        r = v - A @ c
        s = 1.4826 * np.median(np.abs(r[use] - np.median(r[use]))) or 1e-9
        use = np.isfinite(v) & (np.abs(r) < 3 * s)
    return (A @ c).reshape(h, w)


def residual(f: Path) -> dict[str, np.ndarray] | None:
    try:
        d = fits.getdata(str(f))
        h = fits.getheader(str(f))
    except Exception:                                    # noqa: BLE001
        return None
    if d is None or d.ndim != 2:
        return None
    pat = (h.get("BAYERPAT") or "RGGB").strip()
    out = {}
    for name, p in planes(d, pat).items():
        m = block_median(p)
        sky = smooth_sky(m)
        out[name] = (m / np.maximum(sky, 1e-6) - 1.0).astype(np.float32)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=8, help="subs per target folder")
    ap.add_argument("--out", default=str(ROOT / "data" / "instrument" / "seestar_s30pro_residual.npz"))
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT / "pipeline"))
    import pipelines as P
    folders = sorted({t.usb_folder for t in P.TARGETS.values() if t.usb_folder.endswith("_sub")})
    shape = None
    sets: list[list[dict]] = [[], []]
    used = 0
    for i, fo in enumerate(folders):
        subs = sorted((STASH / fo).glob("Light_*.fit"))
        if len(subs) < 4:
            continue
        pick = subs[:: max(1, len(subs) // a.per)][:a.per]
        for f in pick:
            r = residual(f)
            if r is None:
                continue
            if shape is None:
                shape = next(iter(r.values())).shape
            if next(iter(r.values())).shape != shape:
                continue                                  # another camera / binning: not this instrument
            sets[i % 2].append(r)
            used += 1
        print(f"  {fo}: {len(pick)} subs", flush=True)
    names = list(sets[0][0].keys())
    T, halves = {}, []
    for half in sets:
        halves.append({n: np.median(np.stack([r[n] for r in half]), axis=0) for n in names})
    for n in names:
        T[n] = np.median(np.stack([r[n] for r in sets[0] + sets[1]]), axis=0).astype(np.float32)
    agree = {n: float(np.corrcoef(halves[0][n].ravel(), halves[1][n].ravel())[0, 1]) for n in names}
    edge = {n: [round(float(np.median(T[n][:, :4])) * 100, 2), round(float(np.median(T[n][:, -4:])) * 100, 2),
                round(float(np.median(T[n][:4, :])) * 100, 2), round(float(np.median(T[n][-4:, :])) * 100, 2)]
            for n in names}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, block=B, names=np.array(names), **T)
    meta = {"subs": used, "targets": len(folders), "block_px": B, "plane_shape": list(shape),
            "split_half_correlation": {n: round(v, 3) for n, v in agree.items()},
            "edge_percent_left_right_top_bottom": edge,
            "range_percent": {n: [round(float(T[n].min()) * 100, 2), round(float(T[n].max()) * 100, 2)] for n in names}}
    Path(a.out).with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
