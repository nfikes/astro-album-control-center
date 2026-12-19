#!/usr/bin/env python3
"""Every dome frame brought to ONE brightness scale, one sky and one grain, so a seam has nothing left to show.

Owner 2026-12-14: "make the sky dome renderer extremely good at matching seams". Between dome_survey.py (each photo
flattened, in today's look) and dome_tiles.py (the sections). Per frame, in this order:
  1. the curve: the same star has the same brightness in every frame (tools/dome_stars.py, read off ~1,900 catalogue
     stars a frame). The three channels move together: no colour changes. The common scale is a deep frame's (the
     brightest quarter begins there), so the shallow ones come up to the good ones and nothing good is dimmed.
  2. the sky: what still differs where frames overlap is taken out with one smooth surface per frame and channel
     (a quadratic), solved for ALL overlaps at once, robustly (a nebula one filter sees and the other does not, does not
     bend the sky).
  3. the grain: a short exposure lifted to its neighbours' brightness carries their noise several times over. Detail that
     does not rise above the frame's own noise is drawn back until its grain is the common one. Stars and structure that do
     rise above it pass untouched; nothing is added.

Frames that did not change keep their numbers, so a new photo is matched to its neighbours and only its own sections are
baked again; --full solves everything anew.
    python tools/dome_match.py [--full]
"""
from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools")]
import dome_stars as ST  # noqa: E402
import dome_survey as DS  # noqa: E402

OUT = DS.OUT / "match"
PARAMS = DS.OUT / "match.json"
CELL = 16                      # pixels of a 3.7"/px frame in one sky cell (a minute of arc)
LIFT = 6.0                     # the most a frame is lifted or lowered
DEEP = 75                      # percentile of the frames' own scales that becomes the common one
GRAIN = 5.0 / 255              # the common grain, as the picture shows it
RIDGE = 0.004                  # how strongly a surface stays flat where no neighbour says otherwise
NB3 = np.array([1, 4, 6, 4, 1], np.float32) / 16


def centre_of(w: dict):
    iw, ih = w["image_size"]
    xs, ys = np.array([0, iw - 1, 0, iw - 1, (iw - 1) / 2], float), np.array([0, 0, ih - 1, ih - 1, (ih - 1) / 2], float)
    v = ST._vec(*DS.pix2sky(xs, ys, w))
    return v[4], float(np.arccos(np.clip(v[:4] @ v[4], -1, 1)).max())


def load(entry: dict):
    a = cv2.imdecode(np.fromfile(str(DS.TEX / entry["file"]), np.uint8), cv2.IMREAD_UNCHANGED)
    return a[..., 2::-1].astype(np.float32) / 255, a[..., 3] > 127


def curve(L: np.ndarray, p: dict, com: dict) -> np.ndarray:
    """What the picture shows above its sky -> the same on the common scale."""
    e = L - p["sky"]
    x = e * p["lift"] / np.maximum(1 - p["k"] * e, 0.02)
    return np.where(x > 0, x / (1 + com["k"] * np.maximum(x, 0)), x)


def measure(f: dict, entry: dict) -> dict:
    """Steps 1's numbers and the sky cells of one frame."""
    cv2.setNumThreads(2)
    rgb, v = load(entry)
    c, rad = centre_of(f["w"])
    s = ST.stars(c, rad)
    x, y = DS.sky2pix(s[:, 0][None], s[:, 1][None], f["w"])
    sx = rgb.shape[1] / f["w"]["image_size"][0]
    fit = ST.fit_frame(rgb, v, (x[0] + .5) * sx - .5, (y[0] + .5) * sx - .5, s[:, 2], f["arcsec"] / sx)
    L = rgb.mean(2)
    sky = float(np.median(L[v][::37]))
    n = max(4, round(CELL * 3.7 / (f["arcsec"] / sx)))
    H, W = (L.shape[0] // n) * n, (L.shape[1] // n) * n
    b = rgb[:H, :W].reshape(H // n, n, W // n, n, 3).transpose(0, 2, 1, 3, 4).reshape(H // n, W // n, n * n, 3)
    full = v[:H, :W].reshape(H // n, n, W // n, n).min((1, 3))
    return {"fit": fit, "sky": sky, "cells": np.median(b, 2).astype(np.float32), "ok": full, "n": n, "sx": sx}


def basis(u, v):
    return np.stack([np.ones_like(u), u, v, u * u, u * v, v * v], -1)


def solve(F, M, P, com, fixed: set) -> None:
    """One surface per frame and channel from every overlap at once."""
    C, V = [], []
    for f in F:
        m, p = M[f["path"]], P[f["path"]]
        L = m["cells"].mean(2)
        e = L - p["sky"]
        s = np.where(np.abs(e) > 1e-4, curve(L, p, com) / np.where(np.abs(e) > 1e-4, e, 1), p["lift"])
        C.append(((m["cells"] - p["sky"]) * s[..., None]).astype(np.float32))
        c, rad = centre_of(f["w"])
        V.append((c, rad))
    rows = []
    for i in range(len(F)):
        h, w = C[i].shape[:2]
        n, sx = M[F[i]["path"]]["n"], M[F[i]["path"]]["sx"]
        gx, gy = np.meshgrid(np.arange(1, w, 3), np.arange(1, h, 3))
        ok = M[F[i]["path"]]["ok"][gy, gx]
        gx, gy = gx[ok], gy[ok]
        ra, dec = DS.pix2sky((gx + .5) * n / sx - .5, (gy + .5) * n / sx - .5, F[i]["w"])
        for j in range(len(F)):
            if j == i or math.acos(min(1, max(-1, float(V[i][0] @ V[j][0])))) > V[i][1] + V[j][1]:
                continue
            if F[i]["path"] in fixed and F[j]["path"] in fixed:
                continue
            mj = M[F[j]["path"]]
            hj, wj = C[j].shape[:2]
            x, y = DS.sky2pix(ra, dec, F[j]["w"])
            X, Y = np.floor((x + .5) * mj["sx"] / mj["n"]).astype(int), np.floor((y + .5) * mj["sx"] / mj["n"]).astype(int)
            k = (X >= 0) & (Y >= 0) & (X < wj) & (Y < hj)
            k[k] = mj["ok"][Y[k], X[k]]
            if k.sum() < 12:
                continue
            a, b = C[i][gy[k], gx[k]], C[j][Y[k], X[k]]
            rows.append((i, j, basis(gx[k] / w * 2 - 1, gy[k] / h * 2 - 1), basis(X[k] / wj * 2 - 1, Y[k] / hj * 2 - 1), b - a))
    print(f"{len(rows)} overlaps, {sum(len(r[4]) for r in rows)} sky cells", flush=True)
    N = len(F) * 6
    free = np.repeat([f["path"] not in fixed for f in F], 6)
    reg = np.tile([1, 2, 2, 6, 6, 6], len(F)) * RIDGE
    for ch in range(3):
        S = np.concatenate([np.asarray(P[f["path"]].get("surf") or np.zeros((3, 6)))[ch] for f in F]) * ~free
        for it in range(8):
            A, B, cells = np.zeros((N, N)), np.zeros(N), 0
            for i, j, bi, bj, d in rows:
                J = np.concatenate([bi, -bj], 1)
                at = np.r_[i * 6:i * 6 + 6, j * 6:j * 6 + 6]
                r = d[:, ch] - J @ S[at]
                w = 1 / np.maximum(1, np.abs(r) / (1.5 / 255)) if it else np.ones(len(r))
                w = w / math.sqrt(len(r))                      # a large overlap counts more, not in proportion
                A[np.ix_(at, at)] += J.T @ (J * w[:, None])
                B[at] += J.T @ (w * d[:, ch])
            A[np.arange(N), np.arange(N)] += reg * 100
            B -= A[:, ~free] @ S[~free]
            S[free] = np.linalg.solve(A[np.ix_(free, free)], B[free])
        for n, f in enumerate(F):
            P[f["path"]].setdefault("surf", [[0] * 6] * 3)
            P[f["path"]]["surf"] = [list(x) for x in P[f["path"]]["surf"]]
            P[f["path"]]["surf"][ch] = [round(float(z), 6) for z in S[n * 6:n * 6 + 6]]


def atrous(a: np.ndarray, j: int) -> np.ndarray:
    k = np.zeros(4 * 2 ** j + 1, np.float32)
    k[::2 ** j] = NB3
    return cv2.sepFilter2D(a, -1, k, k, borderType=cv2.BORDER_REFLECT)


def quiet(a: np.ndarray, v: np.ndarray, want: float, lift: float = 1.0, levels: int = 6) -> tuple[np.ndarray, float, float]:
    """Draw back what does not rise above the noise, just as far as the common grain asks."""
    pl, c = [], a
    for j in range(levels):
        s = atrous(c, j)
        pl.append(c - s)
        c = s
    mad = lambda z: 1.4826 * float(np.median(np.abs(z[v][::29])))                                  # noqa: E731
    s0 = mad(pl[0])
    ratio = (0.889, 0.200, 0.086, 0.041, 0.020, 0.010)         # white noise in each plane
    # real noise is not white: mottle and bands carry more at the coarse end, the more so the harder a frame was lifted
    more = 1.8 * min(3.0, max(1.0, lift / 1.5))
    sig = [min(mad(p), s0 / ratio[0] * r * (1.8 if j < 2 else more)) for j, (p, r) in enumerate(zip(pl, ratio))]
    had = mad(pl[0] + pl[1])
    if had <= want:
        return a, had, had
    h, w = a.shape
    box = np.s_[h // 4:3 * h // 4, w // 4:3 * w // 4]
    shrink = lambda p, t: p * np.maximum(0, 1 - t * t / np.maximum(p * p, 1e-12))                   # noqa: E731
    lo, hi = 0.0, 4.0
    for _ in range(7):
        t = (lo + hi) / 2
        z = shrink(pl[0][box], t * sig[0]) + shrink(pl[1][box], t * sig[1])
        left = float(np.sqrt(np.mean(np.minimum(np.abs(z), 4 * sig[0]) ** 2)))
        lo, hi = (t, hi) if left > want else (lo, t)
    out = c
    for p, s in zip(pl, sig):
        out = out + shrink(p, hi * s)
    return out, had, hi


def write(f: dict, entry: dict, p: dict, com: dict) -> tuple[str, dict]:
    cv2.setNumThreads(2)
    rgb, v = load(entry)
    h, w = v.shape
    L = rgb.mean(2)
    e = L - p["sky"]
    s = np.where(np.abs(e) > 1e-4, curve(L, p, com) / np.where(np.abs(e) > 1e-4, e, 1), p["lift"])
    x = (rgb - p["sky"]) * s[..., None]
    u, t = np.meshgrid(np.linspace(-1, 1, w, dtype=np.float32), np.linspace(-1, 1, h, dtype=np.float32))
    x += (basis(u, t) @ np.asarray(p["surf"], np.float32).T)
    x[~v] = 0
    Y = x.mean(2)
    Y2, had, t = quiet(Y, v, GRAIN, p["lift"])
    c = x - Y[..., None]
    for ch in range(3):                                        # colour grain is never detail: the same test, firmly
        c[..., ch] = quiet(c[..., ch], v, GRAIN * 0.35, p["lift"])[0]
    c -= c.mean(2, keepdims=True)
    out = np.clip(com["sky"] + Y2[..., None] + c, 0, 1)
    b = np.dstack([out[..., ::-1], v.astype(np.float32)])
    b = (b * 65535 + 0.5).astype(np.uint16)
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", b, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tofile(str(OUT / entry["file"]))
    return f["path"], {"grain": round(had * 255, 2), "drawn_back": round(float(t), 2), "file": entry["file"],
                       "tex": hashlib.sha1(b.tobytes()).hexdigest()[:16]}


def main() -> int:
    from concurrent.futures import ProcessPoolExecutor, as_completed
    idx = DS._jl(DS.OUT / "index.json").get("frames") or {}
    F = [f for f in DS.dome_frames() if f["path"] in idx and f["kind"] != "wide"]
    code = hashlib.sha1("".join(inspect.getsource(x) for x in (ST.fit_frame, curve, measure, solve, quiet, write)).encode()
                        + repr((CELL, LIFT, GRAIN, RIDGE, DEEP)).encode()).hexdigest()[:8]
    was = DS._jl(PARAMS)
    if "--full" in sys.argv or was.get("code") != code:
        was = {}
    old, com = was.get("frames") or {}, was.get("common")
    same = {f["path"] for f in F if (old.get(f["path"]) or {}).get("from") == idx[f["path"]].get("tex") and old[f["path"]].get("w") == f["w"]["crval"]}
    new = [f for f in F if f["path"] not in same]
    print(f"{len(F)} frames: {len(same)} matched already, {len(new)} to match", flush=True)
    t0, M = time.time(), {}
    if new:
        near = set()                                           # the sky of the new ones' neighbours is needed too
        V = {f["path"]: centre_of(f["w"]) for f in F}
        for a in new:
            near |= {b["path"] for b in F if float(np.arccos(np.clip(V[a["path"]][0] @ V[b["path"]][0], -1, 1))) < V[a["path"]][1] + V[b["path"]][1]}
        G = [f for f in F if f["path"] in near]
        with ProcessPoolExecutor(4) as ex:
            jobs = {ex.submit(measure, f, idx[f["path"]]): f for f in G}
            for n, fut in enumerate(as_completed(jobs), 1):
                M[jobs[fut]["path"]] = fut.result()
                DS.wl(25 * n / len(G), f"frame {n}/{len(G)}: its stars against the catalogue")
        if not com:
            R = [m["fit"] for m in M.values() if m["fit"]]
            com = {"gain": float(os.environ.get("DOME_COMMON") or np.percentile([r["gain"] for r in R], DEEP)), "k": float(np.median([r["k"] for r in R])),
                   "sky": float(np.median([m["sky"] for m in M.values()]))}
        P = {}
        for f in G:
            if f["path"] in same:
                P[f["path"]] = old[f["path"]]
                continue
            m = M[f["path"]]
            r = m["fit"] or {"gain": com["gain"], "k": com["k"], "stars": 0, "scatter": None}
            P[f["path"]] = {"lift": float(np.clip(10 ** (com["gain"] - r["gain"]), 1 / LIFT, LIFT)), "k": r["k"], "sky": m["sky"],
                            "stars": r["stars"], "scatter": r["scatter"], "from": idx[f["path"]].get("tex"), "w": f["w"]["crval"]}
        solve(G, M, P, com, same)
    else:
        P = old
    done = {}
    for f in F:
        p = P.get(f["path"]) or old[f["path"]]
        key = hashlib.sha1(json.dumps([code, p["from"], p["lift"], p["k"], p["sky"], p["surf"], com], sort_keys=True).encode()).hexdigest()[:16]
        prev = old.get(f["path"]) or {}
        done[f["path"]] = {**p, "key": key, **({k: prev[k] for k in ("grain", "drawn_back", "file", "tex")}
                                               if prev.get("key") == key and (OUT / prev.get("file", "?")).exists() else {})}
    todo = [f for f in F if "tex" not in done[f["path"]]]
    with ProcessPoolExecutor(3) as ex:
        for n, fut in enumerate(as_completed([ex.submit(write, f, idx[f["path"]], done[f["path"]], com) for f in todo]), 1):
            path, e = fut.result()
            done[path].update(e)
            DS.wl(30 + 70 * n / len(todo), f"frame {n}/{len(todo)} matched")
    keep = {e["file"] for e in done.values()}
    for x in OUT.glob("*.png"):                                # my own output of frames that are gone
        if x.name not in keep:
            x.unlink()
    PARAMS.write_text(json.dumps({"made": time.strftime("%Y-%m-%d %H:%M:%S"), "code": code, "common": com,
                                  "frames": dict(sorted(done.items()))}, indent=1), encoding="utf-8")
    z = list(done.values())
    print(f"{len(todo)} written, {time.time() - t0:.0f} s; lift {np.percentile([e['lift'] for e in z], [3, 50, 97]).round(2)}, "
          f"grain before {np.percentile([e['grain'] for e in z], [3, 50, 97]).round(1)} of 255", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
