#!/usr/bin/env python3
"""Cloud-weighted stacking: every sub counts, each part by how clear it was there.

Owner 2026-11-28: "is there something we can do to harvest the good data from them and allow
the bad data to contribute less? I don't want to remove images because they just had a couple
clouds roll in ... For some thin objects with few subs we want to help them out as much as we can."

Input: Siril's registered sequence (r_<seq>.fits after seqapplyreg; one HDU per frame, each
carrying its sub's FILENAME). Siril still registers and still drops TRAILED frames (its
roundness/FWHM filters); nothing is dropped for cloud.

Per frame, from the frame itself (no region is drawn anywhere):
  sky S_i(x,y)     the smooth sky glow (pipeline/sky_background.fit: star-free samples, a smooth
                   surface; clouds brighten the sky by scattering ground light, so this follows them)
  clearness T_i    its stars' brightness against the same stars on the clear frames (aperture
                   photometry at one star list, the frames being registered), as a smooth map:
                   cloud dims the stars behind it, so T is ~1 where clear and ~0.1 under thick cloud
  noise sigma_i    its pixel noise, rising with the square root of the local sky
Each pixel of the stack is then the weighted mean of (frame - sky) / T over the frames, with
weight T^2 / sigma^2 (the inverse variance of that estimate) times a sharpness factor
(median FWHM / the frame's FWHM)^2, so a clouded patch still adds what got through, in
proportion to how much did. Outliers (planes, satellites, hot pixels) are rejected per pixel
against the frames' median at 3 x max(the frame's expected noise, the pixels' own spread).
The weight maps are smooth (a coarse grid of star ratios, blurred), so the stack shows no edge
of any cloud: the noise follows where the clear data is, gradually, as it really does.

    python pipeline/cloud_weight_stack.py <r_seq.seq> <out.fits>
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sky_background as SB      # noqa: E402

GRID = (10, 6)          # clearness grid, cells along (long, short) side
K_REJECT = 3.0
STRIP_BYTES = 6e8       # memory for one strip of every frame (estimates + weights)
MEASURE_LONG = 4000     # frames longer than this are MEASURED on a copy shrunk by 2 (the 2x stacks):
                        # sky, clearness and glow are smooth maps, a half-size copy holds them exactly,
                        # at a quarter of the work (NGC 7293's 2x batch, 472 frames: most of a day)
# SPEED (2026-12-11, owner: "really figure out what takes long and speed things up"): the per-frame passes run in
# worker processes, the combine streams frames through tall strips on threads. Same arithmetic in the same order:
# the masters are bit-identical (checked against the serial code on real sequences). ASIP_STACK_WORKERS=1 and
# ASIP_STACK_COMBINE=classic bring the old paths back for an A/B.
STACK_WORKERS = int(os.environ.get("ASIP_STACK_WORKERS", "4") or 4)
COMBINE_THREADS = int(os.environ.get("ASIP_STACK_THREADS", "4") or 4)
COMBINE_ROWS = 64
MEDIAN_FRAMES = 64      # the rejection's per-pixel middle and spread from at most this many frames
SKY_WAVES = None        # each frame's sky fit (None = sky_background.WAVES); clusters: 5 (stack(sky_waves=))
OUTPUT_EPOCH = "2026-12-08 02:18"   # a master stacked before this predates a change to what a master HOLDS (12-06 shared
#                                   sky removed; 12-08 22d3c3d the border-profile fix). filter_split.base_current never
#                                   reuses an older master as a current base. BUMP IT when a stacker change alters masters.
# shared sky ("keep common sky") REMOVED 2026-12-06, owner: "it is not official Astro code. We want to keep non
# official methods to a minimum". A frame-filling nebula's glow is kept the documented way (Siril: level per sub,
# gradients once after the stack); see git history before this date for the old code.
T_MIN, T_MAX = 0.05, 1.3
# Each frame's own border, feathered (owner 2026-11-29, the album review: "frame rotation edges being
# boosted" on 11 photos): a Seestar frame is brighter in a ~60-120 px strip along its edges (seen as
# straight bright bands wherever the edges of frames shot at other rotations land, NGC 7160 / 6791 /
# 6802, IC 1712). A frame's weight rises from EDGE_FLOOR at its edge to 1 over EDGE_FRAC of the long
# side (a raised cosine): a per-frame weight like clearness, not a region of the picture.
# The noise evened by coverage (owner 2026-11-29, frame edges on 11 photos): where fewer frames cover
# the sky (one night's footprint outside the overlap of two) the noise is higher (IC 1712: 1.5x), and
# at a black sky the stretch clips more of its low tail, so those areas render as LIGHTER bands along
# each night's edge. Each pixel's noise follows 1/sqrt(its summed weight); the pixels short of the
# best-covered level are blended toward a 1.5-px blur by just the amount that brings their noise down
# to it (white-noise variance algebra), and not on stars (the blend fades where the pixel stands > 4x
# its noise above the blur). One rule at every pixel, from the stack's own weights.
EVEN_NOISE = True
# Frames that cover too little of the pinned frame are left out (owner 2026-11-29, IC 1712: "We need to
# find a frame with the least amount of other frames crossing over ... Or we can drop some frames as it
# might actually make the image better"). IC 1712: 15 subs upright on the pin, 10 from another night
# turned 37 deg and ~1000 px off; their footprint's edge was the "frame edge" band (25 frames on one side,
# 15 on the other, that night's sky colour). A frame's coverage = the share of the pinned frame it lands
# on after registration; below MIN_COVERAGE it is out, as long as at least MIN_KEEP of the frames stay.
# Owner (same day): "For a target this thin, dropping subs like this (just holding onto them and not
# letting them participate ... simply wait until we take another image of the target) where the pipeline
# can adapt if new data comes in and bridges the gaps ... Some longer integration stacks have more slewed
# ALT AZ swing ... No crop can fix that." So the rule is the coverage STEP, not a frame's share: inside the
# picture, the most the frame count falls across STEP_PX (3% of the long side) as a share of the frames.
# While it is above STEP_MAX, the least-covering frame is held out (never deleted: it stays staged and is
# re-judged on every re-stack, so new subs that bridge the gap bring it back). A long swung stack's edges
# fall everywhere, its count changes gently and nothing is held; a thin stack with one odd night is.
STEP_MAX = 0.2
STEP_FRAC = 0.03
MIN_KEEP = 0.4
CLOUD_POWER = 2.0                  # weight ~ clearness^p (2 = noise-optimal). 12-04 NGC 7331: 4 and 6 changed the bands nothing
EDGE_PROFILE = True
EDGE_PROFILE_MODE = "pooled"         # "pooled": one instrument profile; "frame": each frame its own
EDGE_STEP = 10                     # measuring px per bin
EDGE_BINS = list(range(40))        # 0-400 px from the frame's edge; the last bin is the open interior (not corrected)
EDGE_BASE_BINS = list(range(30, 39))   # the profile's zero: the 300-390 px ring (2026-12-07, NGC 7293's window)
EDGE_FRAC = 0.04
EDGE_FLOOR = 1.0                   # the border fade is OFF (2026-11-29): it did nothing for the band and gave a
                                   # lone frame's faint satellite trail most of the weight where others' borders met


def _fwhm(seqf: Path, n: int) -> np.ndarray:
    R = [ln.split() for ln in seqf.read_text(encoding="utf-8", errors="replace").splitlines()
         if ln.startswith("R")]
    f = np.array([float(r[1]) for r in R[:n]]) if len(R) >= n else np.full(n, np.nan)
    return np.where(np.isfinite(f) & (f > 0), f, np.nanmedian(f) if np.isfinite(f).any() else 1.0)


def _frame(h) -> np.ndarray:
    d = np.asarray(h.data, dtype=np.float32)
    return d[None] if d.ndim == 2 else d


_F = 1                  # the measuring shrink of the current stack (set in stack())


def _mframe(h) -> np.ndarray:
    """A frame for MEASURING: holes filled, shrunk by _F (the 2x stacks). A hole stays a hole
    (exact 0) only where the whole block was empty."""
    if _F == 1:
        return _filled(_frame(h))
    # SPEED (2026-11-29): shrink first, each colour averaged over its own covered pixels -- the
    # holes vanish in the average, so the full-size hole fill (3 blurs of a 2x frame per read) goes
    # A 2x CFA drizzle covers each colour SPARSELY (red/blue land on ~1 output pixel in 4-6), so a
    # shrunk pixel is that colour's covered pixels averaged, and one with none of them is filled
    # from its neighbours as _filled does; 0 only outside the frame. (The first version demanded
    # 20% coverage per shrunk pixel: most of NGC 6946's 2x frames read as empty, 0 stars were
    # found and every frame came out "clear" -- caught by the old-vs-new test, 2026-11-29.)
    img = _frame(h)
    C, H, W = img.shape
    sz = (W // _F, H // _F)
    out = []
    for c in img:
        m = (c != 0).astype(np.float32)
        ms = cv2.resize(m, sz, interpolation=cv2.INTER_AREA)
        cs = cv2.resize(c, sz, interpolation=cv2.INTER_AREA)          # = covered mean x coverage
        num = cv2.GaussianBlur(cs, (0, 0), 1.5)
        den = cv2.GaussianBlur(ms, (0, 0), 1.5)
        out.append(np.where(ms > 0, cs / np.maximum(ms, 1e-6),
                            np.where(den > 0.05, num / np.maximum(den, 1e-6), 0)))
    return np.stack(out).astype(np.float32)


def _small(a: np.ndarray, f: int = 8) -> np.ndarray:
    H, W = a.shape[-2:]
    sz = (max(W // f, 2), max(H // f, 2))
    return np.stack([cv2.resize(c, sz, interpolation=cv2.INTER_AREA) for c in a])


def _rows(a: np.ndarray, H: int, W: int, r0: int, r1: int, interp=cv2.INTER_CUBIC) -> np.ndarray:
    """cv2.resize(a, (W, H), interp)[r0:r1] for a 2-D map, computing ONLY rows r0:r1 (remap with
    resize's own coordinate rule; equal to the slice within 6e-7 of the map). SPEED 2026-11-29: the
    combine works in ~55-row strips, and enlarging every frame's sky, glow, clearness and edge maps
    to the whole 2x frame per strip, to keep 55 rows of it, was ~20 of NGC 6946's 30 stack minutes."""
    if r0 <= 0 and r1 >= H:
        return cv2.resize(a, (W, H), interpolation=interp)
    hs, ws = a.shape
    ys = (np.arange(r0, r1, dtype=np.float32) + 0.5) * (hs / H) - 0.5
    xs = (np.arange(W, dtype=np.float32) + 0.5) * (ws / W) - 0.5
    mx, my = np.meshgrid(xs, ys)
    return cv2.remap(np.ascontiguousarray(a, dtype=np.float32), mx, my, interp, borderMode=cv2.BORDER_REPLICATE)


def _up(a: np.ndarray, H: int, W: int, r0: int, r1: int) -> np.ndarray:
    return np.stack([_rows(c, H, W, r0, r1) for c in a])


def _stars(lum: np.ndarray, sig: float, valid: np.ndarray, rawmax: np.ndarray, most: int = 2000) -> np.ndarray:
    """(y, x) of isolated, unsaturated stars (sky removed); rawmax = the frame's brightest channel."""
    peak = (lum == cv2.dilate(lum, np.ones((9, 9), np.uint8))) & (lum > 15 * sig) & valid
    sat = 0.9 * float(rawmax.max())
    peak &= cv2.dilate(rawmax, np.ones((5, 5), np.uint8)) < sat     # no saturated pixel near the peak
    ys, xs = np.nonzero(peak)
    H, W = lum.shape
    m = (ys > 12) & (ys < H - 12) & (xs > 12) & (xs < W - 12)
    ys, xs = ys[m], xs[m]
    order = np.argsort(-lum[ys, xs])
    ys, xs = ys[order], xs[order]
    keep, taken = [], np.zeros((H // 8 + 2, W // 8 + 2), bool)   # isolation: one star per 8 px cell + neighbours
    for y, x in zip(ys, xs):
        cy, cx = y // 8, x // 8
        if taken[max(cy - 1, 0):cy + 2, max(cx - 1, 0):cx + 2].any():
            continue
        taken[cy, cx] = True
        keep.append((y, x))
        if len(keep) >= most:
            break
    return np.array(keep, dtype=int).reshape(-1, 2)


def _phot(lum: np.ndarray, st: np.ndarray) -> np.ndarray:
    """Aperture flux (9x9 box) minus the ring median (13x13 less the box) at each star."""
    out = np.full(len(st), np.nan, np.float32)
    for k, (y, x) in enumerate(st):
        cut = lum[y - 6:y + 7, x - 6:x + 7]
        if cut.shape != (13, 13) or (cut == 0).any():
            continue
        ring = np.concatenate([cut[:2].ravel(), cut[-2:].ravel(), cut[2:-2, :2].ravel(), cut[2:-2, -2:].ravel()])
        out[k] = float(cut[2:-2, 2:-2].sum() - 81 * np.median(ring))
    return out


def _clear_map(st: np.ndarray, ratio: np.ndarray, H: int, W: int) -> np.ndarray:
    """A smooth clearness map (1/8 size) from star ratios: grid medians, gaps filled, blurred."""
    gl, gs = GRID
    gy, gx = (gl, gs) if H >= W else (gs, gl)
    ok = np.isfinite(ratio)
    glob = float(np.median(ratio[ok])) if ok.sum() else 1.0
    grid = np.full((gy, gx), np.nan, np.float32)
    if ok.sum() >= 15:
        cy = np.minimum(st[ok, 0] * gy // H, gy - 1)
        cx = np.minimum(st[ok, 1] * gx // W, gx - 1)
        r = ratio[ok]
        for i in range(gy):
            for j in range(gx):
                v = r[(cy == i) & (cx == j)]
                if v.size >= 3:
                    grid[i, j] = np.median(v)
    if not np.isfinite(grid).any():
        grid[:] = glob
    for _ in range(gy + gx):                                    # fill empty cells from their neighbours
        nan = ~np.isfinite(grid)
        if not nan.any():
            break
        pad = np.pad(grid, 1, constant_values=np.nan)
        nb = np.stack([pad[1 + dy:gy + 1 + dy, 1 + dx:gx + 1 + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
        with np.errstate(all="ignore"):
            fill = np.nanmean(nb, axis=0)
        grid = np.where(nan & np.isfinite(fill), fill, grid)
    grid = np.where(np.isfinite(grid), grid, glob).astype(np.float32)
    small = cv2.resize(grid, (max(W // 8, 2), max(H // 8, 2)), interpolation=cv2.INTER_CUBIC)
    cell = max(H, W) / 8 / max(gy, gx)
    small = cv2.GaussianBlur(small, (0, 0), cell)
    return np.clip(small, T_MIN, T_MAX)


def _filled(img: np.ndarray) -> np.ndarray:
    """A copy with each channel's holes (exact 0 inside the frame: CFA drizzle) filled from its
    neighbours, for MEASURING only; the empty border stays 0."""
    m = img != 0
    if m.all() or not m.any():
        return img
    out = img.copy()
    for c in range(img.shape[0]):
        mc = m[c].astype(np.float32)
        if mc.min() == 1:
            continue
        num = cv2.GaussianBlur(img[c] * mc, (0, 0), 1.5)
        den = cv2.GaussianBlur(mc, (0, 0), 1.5)
        out[c] = np.where(m[c], img[c], np.where(den > 0.05, num / np.maximum(den, 1e-6), 0))
    return out


def _glow(resid: np.ndarray, valid: np.ndarray, f: int = 4) -> np.ndarray:
    """A frame's cloud glow (C x h/f x w/f) from its residual against the clear reference:
    masked average down to 1/f, a 5-cell median (star residuals out), blur ~24 px at full size."""
    H, W = valid.shape
    sz = (max(W // f, 2), max(H // f, 2))
    m = cv2.resize(valid.astype(np.float32), sz, interpolation=cv2.INTER_AREA)
    out = []
    ok = (m > 0.5).astype(np.float32)
    for c in resid:
        v = cv2.resize(c, sz, interpolation=cv2.INTER_AREA) / np.maximum(m, 1e-3)
        v = np.where(ok > 0, v, 0).astype(np.float32)
        # outside the frame is NOT zero glow: fill it from the frame's own cells before the median and
        # the blur (2026-11-29: zeros there pulled every frame's glow estimate toward 0 along its own
        # border, so each frame kept its glow at its edges -- a band wherever only borders cover the sky)
        num = cv2.GaussianBlur(v * ok, (0, 0), 3)
        den = cv2.GaussianBlur(ok, (0, 0), 3)
        v = np.where(ok > 0, v, num / np.maximum(den, 1e-3)).astype(np.float32)
        v = cv2.medianBlur(v, 5)
        num = cv2.GaussianBlur(v * ok, (0, 0), 24 / f)
        den = cv2.GaussianBlur(ok, (0, 0), 24 / f)
        out.append((num / np.maximum(den, 1e-3)).astype(np.float32))
    return np.stack(out)


def _dz_rows(dz, i: int, r0: int, r1: int, wo: int):
    """Frame i's drizzle coverage (0..1 per colour) for rows r0:r1, or None (classic stack)."""
    if dz is None:
        return None
    f = dz.get(i)
    if f is None:
        return None
    w = np.asarray(f[0].data[..., r0:r1, :wo], dtype=np.float32) / 255.0
    return w[None] if w.ndim == 2 else w


def _edge_ramp(valid: np.ndarray, H: int, W: int) -> np.ndarray:
    """A frame's border feather (see EDGE_FRAC), at 1/8 of the measuring size."""
    v = np.pad(valid.astype(np.uint8), 1)                    # the frame's outer edge counts as an edge
    d = cv2.distanceTransform(v, cv2.DIST_L2, 5)[1:-1, 1:-1]
    r = np.clip(d * (max(H, W) / max(valid.shape)) / (EDGE_FRAC * max(H, W)), 0, 1)
    w = np.where(valid, EDGE_FLOOR + (1 - EDGE_FLOOR) * (0.5 - 0.5 * np.cos(np.pi * r)), 0).astype(np.float32)
    return _small(w[None])[0]


def _even_noise(res: np.ndarray, wsum: np.ndarray, noise: float) -> tuple[np.ndarray, str]:
    """res: C x H x W stack, wsum: H x W summed weights, noise: the best-covered pixel noise."""
    cov = wsum > 0
    if cov.sum() < 1000:
        return res, "no coverage map"
    wref = float(np.percentile(wsum[cov], 90))
    r = np.where(cov, np.sqrt(wref / np.maximum(wsum, 1e-30)), 1.0)
    r = np.clip(r, 1.0, 3.0).astype(np.float32)
    s = 1.5
    f, g0 = 1.0 / (4 * np.pi * s * s), 1.0 / (2 * np.pi * s * s)
    qa, qb = 1 + f - 2 * g0, 2 * g0 - 2
    qc = 1 - 1 / (r * r)
    alpha = ((-qb - np.sqrt(np.maximum(qb * qb - 4 * qa * qc, 0))) / (2 * qa)).astype(np.float32)
    out = res.copy()
    for c in range(res.shape[0]):
        b = cv2.GaussianBlur(res[c], (0, 0), s)
        d = res[c] - b
        keep = np.exp(-(d / (4 * noise * r)) ** 2)          # a star's own pixels are not blended
        out[c] = np.where(cov, res[c] - alpha * keep * d, res[c])
    short = float((r > 1.1).mean())
    return out, f"noise evened by coverage: {100 * short:.1f}% of the frame was > 1.1x noisier (up to {float(r.max()):.2f}x)"


def _measure_img(img: np.ndarray):
    """A measuring frame's valid mask, sky model, sky-free luminance and pixel noise."""
    valid = img.min(axis=0) != 0
    model, _info = SB.fit(img, waves=SKY_WAVES or SB.WAVES)
    lum = np.where(valid, (img - model).mean(axis=0), 0).astype(np.float32)
    hp = lum - cv2.medianBlur(lum, 5)
    s_ = 1.4826 * float(np.median(np.abs(hp[valid]))) * 1.2 or 1e-6
    return img, valid, model, lum, s_


def _pass1(img: np.ndarray, st: np.ndarray, H: int, W: int, Hm: int, Wm: int, want_edges: bool) -> dict:
    """Pass 1 for one frame: its sky, noise, coverage, border profile and star photometry (all small)."""
    img, valid, model, lum, s_ = _measure_img(img)
    r = {"sig": s_, "cover": float(valid.mean()),
         "vsm": cv2.resize(valid.astype(np.float32), (max(Wm // 8, 2), max(Hm // 8, 2)),
                           interpolation=cv2.INTER_AREA) > 0.5,
         "sky": _small(model), "edge": _edge_ramp(valid, H, W) if want_edges else None}
    if EDGE_PROFILE:
        d = cv2.distanceTransform(np.pad(valid.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
        res_ = img[:, ::4, ::4] - model[:, ::4, ::4]             # every 4th pixel: plenty for a smooth profile
        lq, vq, dq = lum[::4, ::4], valid[::4, ::4], d[::4, ::4]
        sf = vq & (lq <= np.percentile(lq[vq], 60)) if vq.any() else vq
        b = np.minimum((dq / EDGE_STEP).astype(int), len(EDGE_BINS) - 1)
        row = np.full((img.shape[0], len(EDGE_BINS)), np.nan, np.float32)
        for k in range(len(EDGE_BINS)):
            m = sf & (b == k)
            if m.sum() > 50:
                row[:, k] = np.median(res_[:, m], axis=1)
        r["prof"] = row
        r["dsm"] = _small(d[None])[0]
    r["lvl"] = float(np.median(model.mean(axis=0)[valid]))
    r["F"] = _phot(lum, st)
    return r


def _glow_frame(img: np.ndarray, Ti: np.ndarray, sky: np.ndarray, R: np.ndarray, Hm: int, Wm: int) -> np.ndarray:
    valid = img.min(axis=0) != 0
    t = np.clip(cv2.resize(Ti, (Wm, Hm), interpolation=cv2.INTER_CUBIC), T_MIN, T_MAX)
    resid = np.where(valid[None], img - _up(sky, Hm, Wm, 0, Hm) - t[None] * R, 0).astype(np.float32)
    return _glow(resid, valid, f=max(4 // _F, 1))


# ---- worker processes (pass 1 and the glow pass). A worker re-imports this module, so the settings a caller
# changed on it (SKY_WAVES, T_MIN, EDGE_PROFILE, CLOUD_POWER ... and sky_background's) are handed over explicitly.
_W: dict = {}


def _settings() -> tuple[dict, dict]:
    import types
    def pick(mod):
        return {k: v for k, v in vars(mod).items() if (k.isupper() or k == "_F") and not callable(v)
                and not isinstance(v, types.ModuleType)}
    return pick(sys.modules[__name__]), pick(SB)


def _w_init(mine: dict, sb: dict, fpath: str) -> None:
    me = sys.modules[__name__]
    for k, v in mine.items():
        setattr(me, k, v)
    for k, v in sb.items():
        setattr(me.SB, k, v)
    cv2.setNumThreads(2)
    _W["hd"] = fits.open(fpath, memmap=True, mode="denywrite")     # read-only map (12-13 commit hog, see stack())


def _w_pass1(args):
    i, st, H, W, Hm, Wm, want_edges = args
    return _pass1(_mframe(_W["hd"][i]), st, H, W, Hm, Wm, want_edges)


def _w_glow(args):
    i, Ti, sky, rpath, Hm, Wm = args
    if _W.get("rpath") != rpath:
        _W["R"], _W["rpath"] = np.load(rpath, mmap_mode="r"), rpath
    return _glow_frame(_mframe(_W["hd"][i]), Ti, sky, _W["R"], Hm, Wm)


def _pool(fpath: Path, n: int):
    """A process pool for the per-frame passes, or None (serial): one worker, few frames, or a main script that
    would re-run itself in every worker (no __main__ guard)."""
    if STACK_WORKERS <= 1 or n < 8:
        return None
    m = sys.modules.get("__main__")
    mf = getattr(m, "__file__", None)
    try:
        if mf and Path(mf).exists() and "__name__" not in Path(mf).read_text(encoding="utf-8", errors="replace"):
            return None
    except OSError:
        return None
    try:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        mine, sb = _settings()
        return ProcessPoolExecutor(max_workers=min(STACK_WORKERS, os.cpu_count() or 4),
                                   mp_context=mp.get_context("spawn"), initializer=_w_init,
                                   initargs=(mine, sb, str(fpath)))
    except Exception:                                       # noqa: BLE001 -- the serial path is always there
        return None


def _nanmedian0(a: np.ndarray) -> np.ndarray:
    """np.nanmedian(a, axis=0), the same values (equal middle pair kept as is, NaN where a column is empty), by a
    sort: under 600 frames numpy takes its slow masked path (~6x slower)."""
    s = np.sort(a, axis=0)                                   # NaN sorts last
    k = (~np.isnan(a)).sum(axis=0)
    lo = np.take_along_axis(s, ((np.maximum(k, 1) - 1) // 2)[None], 0)[0]
    hi = np.take_along_axis(s, (np.maximum(k, 1) // 2)[None], 0)[0]
    out = (lo + hi) / np.asarray(2, a.dtype)
    out = np.where(lo == hi, lo, out)
    out[k == 0] = np.nan
    return out.astype(a.dtype)


def _combine(hd, skies, glows, T, sig, lvl, sharp, H, W, C, use, median: bool = False,
             shrink: int = 1, dz=None, edges=None) -> tuple[np.ndarray, np.ndarray]:
    """Weighted mean of (frame - sky [- glow]) / clearness over the frames in `use` (all if None),
    each CHANNEL only where that frame has it, outliers rejected per pixel and channel.

    SPEED (2026-12-11): per strip of COMBINE_ROWS rows, the <= MEDIAN_FRAMES median frames first (the rejection's
    middle and spread), then every frame streamed through the rejection into running sums -- the same arithmetic in
    the same frame order as _combine_classic, without holding every frame's strip at once (at 1,500 frames those
    strips were 8 rows tall: 2.2 M small reads a pass); strips run on COMBINE_THREADS threads."""
    idx = [i for i in range(len(hd)) if use is None or use[i]]
    n = len(idx)
    if n < 3 or os.environ.get("ASIP_STACK_COMBINE") == "classic":
        return _combine_classic(hd, skies, glows, T, sig, lvl, sharp, H, W, C, use, median, shrink, dz, edges)
    f = max(int(shrink), 1)
    Ho, Wo = H // f, W // f
    res = np.zeros((C, Ho, Wo), np.float32)
    wsum = np.zeros((C, Ho, Wo), np.float32)
    rows = max(COMBINE_ROWS - COMBINE_ROWS % f, f)
    sub = idx if n <= MEDIAN_FRAMES else [idx[j] for j in np.linspace(0, n - 1, MEDIAN_FRAMES).astype(int)]
    for i in idx:                                            # memmaps opened here, not raced by the threads
        _ = hd[i].data
        if dz is not None and dz.get(i) is not None:
            _ = dz[i][0].data

    def frame(i, r0, r1, h, a0, a1, need_e):
        img = np.asarray(hd[i].data[..., r0:r1, :Wo * f], dtype=np.float32)
        img = img[None] if img.ndim == 2 else img
        cov = _dz_rows(dz, i, r0, r1, Wo * f)
        if cov is not None:
            img = np.where(cov > 0, img, 0)
        if f > 1:
            m = (img != 0).astype(np.float32)
            ms = np.stack([cv2.resize(c, (Wo, h), interpolation=cv2.INTER_AREA) for c in m])
            img = np.stack([cv2.resize(c * mc, (Wo, h), interpolation=cv2.INTER_AREA)
                            for c, mc in zip(img, m)]) / np.maximum(ms, 1e-6)
            img = np.where(ms > 0.2, img, 0).astype(np.float32)
        S0 = _up(skies[i], Ho, Wo, a0, a1)
        t = np.clip(_rows(T[i], Ho, Wo, a0, a1), T_MIN, T_MAX)
        s_i = sig[i] * (_F / f) * np.sqrt(np.clip(S0.mean(axis=0) / max(lvl[i], 1e-6), 0.25, 16))
        E = D = None
        if need_e:
            S = S0 + _up(glows[i], Ho, Wo, a0, a1) if glows is not None else S0
            E = ((img - S) / t).astype(np.float32)
            D = (s_i / t).astype(np.float32)
        Wc = np.where(img != 0, (t ** CLOUD_POWER / s_i ** 2 * sharp[i])[None], 0).astype(np.float32)
        if edges is not None:
            Wc *= np.clip(_rows(edges[i], Ho, Wo, a0, a1, cv2.INTER_LINEAR), EDGE_FLOOR, 1)[None]
        if cov is not None:
            Wc *= cov if f == 1 else np.stack([cv2.resize(c, (Wo, h), interpolation=cv2.INTER_AREA) for c in cov])
        return E, D, Wc

    def strip(r0):
        r1 = min(Ho * f, r0 + rows)
        h = (r1 - r0) // f
        a0, a1 = r0 // f, r0 // f + h
        got = {i: frame(i, r0, r1, h, a0, a1, True) for i in sub}            # the median frames first
        Em = np.where(np.stack([got[i][2] for i in sub]) > 0, np.stack([got[i][0] for i in sub]), np.nan)
        with np.errstate(all="ignore"):
            med = _nanmedian0(Em)
            if median:
                res[:, a0:a1] = np.nan_to_num(med)
            else:
                spread = np.nan_to_num(1.4826 * _nanmedian0(np.abs(Em - med)))
        del Em
        num = np.zeros((C, h, Wo), np.float32)
        ws = np.zeros((C, h, Wo), np.float32)
        for i in idx:                                                          # then every frame, in order
            E, D, Wc = got.pop(i) if i in got else frame(i, r0, r1, h, a0, a1, not median)
            if not median:
                with np.errstate(all="ignore"):
                    Wc = np.where(np.abs(E - med) > K_REJECT * np.maximum(D[None], spread), 0, Wc)
                num += E * Wc
            ws += Wc
        if not median:
            with np.errstate(all="ignore"):
                res[:, a0:a1] = np.where(ws > 0, num / np.maximum(ws, 1e-30), 0)
        wsum[:, a0:a1] = ws

    starts = list(range(0, Ho * f, rows))
    if COMBINE_THREADS > 1:
        with ThreadPoolExecutor(COMBINE_THREADS) as ex:
            list(ex.map(strip, starts))
    else:
        for r0 in starts:
            strip(r0)
    return res, wsum


def _combine_classic(hd, skies, glows, T, sig, lvl, sharp, H, W, C, use, median: bool = False,
                     shrink: int = 1, dz=None, edges=None) -> tuple[np.ndarray, np.ndarray]:
    """The pre-12-11 combine (every frame's strip held at once): fewer than 3 frames, and the A/B reference."""
    idx = [i for i in range(len(hd)) if use is None or use[i]]
    n = len(idx)
    f = max(int(shrink), 1)
    Ho, Wo = H // f, W // f                                  # the output size (the reference: shrunk)
    res = np.zeros((C, Ho, Wo), np.float32)
    wsum = np.zeros((C, Ho, Wo), np.float32)
    rows = int(max(8, min(H, STRIP_BYTES / (n * C * (W // f) * 4 * 3.5))))
    rows -= rows % f
    sub = idx if n <= MEDIAN_FRAMES else [idx[j] for j in np.linspace(0, n - 1, MEDIAN_FRAMES).astype(int)]
    for r0 in range(0, Ho * f, rows):
        r1 = min(Ho * f, r0 + rows)
        h = (r1 - r0) // f
        E = np.empty((n, C, h, Wo), np.float32)
        Wc = np.empty((n, C, h, Wo), np.float32)
        D = np.empty((n, h, Wo), np.float32)
        for k, i in enumerate(idx):
            img = np.asarray(hd[i].data[..., r0:r1, :Wo * f], dtype=np.float32)
            img = img[None] if img.ndim == 2 else img
            cov = _dz_rows(dz, i, r0, r1, Wo * f)            # Siril's drizzle coverage of each pixel
            if cov is not None:
                img = np.where(cov > 0, img, 0)
            if f > 1:                                        # shrunk, holes kept out of the average
                m = (img != 0).astype(np.float32)
                ms = np.stack([cv2.resize(c, (Wo, h), interpolation=cv2.INTER_AREA) for c in m])
                img = np.stack([cv2.resize(c * mc, (Wo, h), interpolation=cv2.INTER_AREA)
                                for c, mc in zip(img, m)]) / np.maximum(ms, 1e-6)
                # a colour's block = the average of the pixels that DO cover it (as _mframe). 2x CFA
                # drizzle covers each colour sparsely (R ~40%, G ~76%, B ~46% of pixels), so no frame
                # ever fills a whole block: "> 0.99" emptied the clear reference, the cloud glow was then
                # measured as each frame's own stars and nebula and subtracted -- dark discs round bright
                # stars, the Pacman nebula gone (2026-11-29, NGC 129 / 7063 / 281)
                img = np.where(ms > 0.2, img, 0).astype(np.float32)
            a0, a1 = r0 // f, r0 // f + h
            S0 = _up(skies[i], Ho, Wo, a0, a1)
            S = S0 + _up(glows[i], Ho, Wo, a0, a1) if glows is not None else S0
            t = np.clip(_rows(T[i], Ho, Wo, a0, a1), T_MIN, T_MAX)
            s_i = sig[i] * (_F / f) * np.sqrt(np.clip(S0.mean(axis=0) / max(lvl[i], 1e-6), 0.25, 16))   # full-size noise
            E[k] = (img - S) / t
            D[k] = s_i / t
            # weight = clearness^CLOUD_POWER / noise^2. 2 is the noise-optimal (inverse variance) power; a higher one
            # hands less of the stack to clouded frames, whose glow never subtracts perfectly (owner 2026-12-04,
            # NGC 7331 banding "happens at the stack side": 16 of 25 frames clouded, a third of the weight)
            Wc[k] = np.where(img != 0, (t ** CLOUD_POWER / s_i ** 2 * sharp[i])[None], 0)
            if edges is not None:                            # the frame's own border, feathered
                Wc[k] *= np.clip(_rows(edges[i], Ho, Wo, a0, a1, cv2.INTER_LINEAR), EDGE_FLOOR, 1)[None]
            if cov is not None:
                # a pixel a frame only partly covered counts only as much as it covered, colour by
                # colour, as Siril's own drizzle stack does. Ignoring the maps left thin 2x stacks
                # magenta/green-blotched (NGC 6645) and 2.3x Siril's row bands (omi Cas, 2026-11-28)
                cw = cov if f == 1 else np.stack([cv2.resize(c, (Wo, h), interpolation=cv2.INTER_AREA) for c in cov])
                Wc[k] *= cw
        if n >= 3 and median:
            ks = [idx.index(i) for i in sub]                 # the reference: a median of <= 64 frames
            Em = np.where(Wc[ks] > 0, E[ks], np.nan)
            with np.errstate(all="ignore"):
                res[:, r0 // f:r0 // f + h] = np.nan_to_num(np.nanmedian(Em, axis=0))
            wsum[:, r0 // f:r0 // f + h] = Wc.sum(axis=0)
            continue
        if n >= 3:
            # outliers against the per-pixel MEDIAN of <= 64 frames (a 2026-11-29 speed-up that used
            # weighted clipping instead let satellite trails through where few frames overlap -- IC 1712
            # showed two that the album never had; reverted the same day: a trail pulls a mean, not a median)
            ks = [idx.index(i) for i in sub]
            Em = np.where(Wc[ks] > 0, E[ks], np.nan)
            with np.errstate(all="ignore"):
                med = np.nanmedian(Em, axis=0)
                spread = np.nan_to_num(1.4826 * np.nanmedian(np.abs(Em - med), axis=0))
                Wc = np.where(np.abs(E - med) > K_REJECT * np.maximum(D[:, None], spread[None]), 0, Wc)
        ws = Wc.sum(axis=0)
        a0, a1 = r0 // f, r0 // f + h
        with np.errstate(all="ignore"):
            if median:                                        # (fewer than 3 frames) the plain median
                res[:, a0:a1] = np.nan_to_num(np.nanmedian(np.where(Wc > 0, E, np.nan), axis=0))
            else:
                res[:, a0:a1] = np.where(ws > 0, (E * Wc).sum(axis=0) / np.maximum(ws, 1e-30), 0)
        wsum[:, a0:a1] = ws
    return res, wsum


def stack(rseq: Path, out: Path, discarded: set[str] | frozenset = frozenset(), log=print, hold=frozenset(),
          sheet: Path | None = None, filter: str = "all") -> dict:
    """Stack the registered sequence, optionally only one FILTER.

    `filter` is "all" (the default: every frame, exactly the old behaviour),
    "LP" or "IRCUT".  A per-filter stack keeps only that filter's frames in
    the combine, counts and header; the master's FILTER is set to the filter
    rather than inherited from whichever frame Siril happened to copy.
    """
    want = str(filter or "all").strip().upper()
    if want == "ALL":
        want = "all"
    if want not in ("all", "LP", "IRCUT"):
        raise ValueError(f"filter must be all, LP or IRCUT, not {filter!r}")
    rseq = Path(rseq)
    fpath = rseq.with_suffix(".fits") if rseq.suffix == ".seq" else rseq
    # owner 2026-12-13 ("What is hogging the memory?"): astropy's default mode='readonly' maps the file COPY-ON-WRITE
    # (mmap access 3), and Windows reserves the WHOLE file against the commit limit in every process that opens it --
    # M 33's 339-frame LP sequence (~34 GB) in the main process and each worker took the 79 GB limit and all three
    # knot renders died of MemoryError with 15-20 GB of RAM free. 'denywrite' is a true read-only map (access 1): it
    # reserves nothing. The stacker only reads its frames, so nothing changes but the commit charge.
    hd = fits.open(fpath, memmap=True, mode="denywrite")
    n = len(hd)
    names = [str(h.header.get("FILENAME", f"frame {i}")) for i, h in enumerate(hd)]
    fwhm = _fwhm(rseq.with_suffix(".seq"), n)
    C, H, W = _frame(hd[0]).shape
    # Siril's per-frame drizzle coverage maps (drizztmp/r_<seq><n>.fit, uint8), when the stack drizzled
    dzdir = fpath.parent / "drizztmp"
    dz = None
    if dzdir.is_dir():
        dz = {i: fits.open(dzdir / f"{fpath.stem}{i}.fit", memmap=True, mode="denywrite") for i in range(n)
              if (dzdir / f"{fpath.stem}{i}.fit").exists()}
        dz = dz if len(dz) == n else None
        if dz:
            log(f"  drizzle coverage maps: {n} (each pixel weighted by how much of it each frame covered)")
    global _F
    _F = 2 if max(H, W) > MEASURE_LONG else 1
    Hm, Wm = H // _F, W // _F               # the measuring size
    if _F > 1:
        log(f"  {W}x{H} frames: measured on a copy shrunk by {_F}; stacked at full size")

    # pass 1: per frame, sky (small), noise, star fluxes. A CFA-drizzled frame has HOLES: output
    # pixels no input pixel of that colour landed on are 0 in that channel (Siril's own stacker
    # fills them from the other frames). Taken as data they tinted NGC 6946 magenta and laid a
    # plaid over it (2026-11-28). Measurements run on a hole-filled copy; the stack takes each
    # channel only where that frame has it.
    # SPEED (2026-11-29): the star list from up to 8 probe frames spread through the set (the one
    # with the most stars), then ONE read per frame for its sky, noise and star photometry (was two)
    def measure(i):
        return _measure_img(_mframe(hd[i]))
    st, best = None, 0
    for i in sorted(set(np.linspace(0, n - 1, min(n, 8)).astype(int).tolist())):
        img, valid, model, lum, s_ = measure(i)
        cand = _stars(lum, s_, valid, img.max(axis=0), most=4000)
        if st is None or len(cand) > len(st):
            st, best = cand, i
    skies, sig, lvl = [], np.zeros(n), np.zeros(n)
    nstars = [0] * n
    nstars[best] = len(st)
    F = np.zeros((n, len(st)), np.float32)
    edges = []
    cover = np.zeros(n)
    vsm = []
    # The frames' own border brightening, measured and taken off (owner 2026-11-29, frame edges: in
    # IC 1712 the strip that only the frames' borders cover sat ~2% brighter -- every Seestar frame is
    # brighter along its edge, and where nothing else covers the sky no fade can hide it). Per frame,
    # the star-free residual against its sky fit by distance from its own edge (EDGE_BINS, measuring px);
    # the instrument's profile = the median over all frames; it is added to every frame's sky model.
    prof, dsm = [], []
    want_edges = EDGE_FLOOR < 1                                  # at 1 the feather multiplies by exactly 1: skipped
    pool = _pool(fpath, n)
    p1 = (pool.map(_w_pass1, [(i, st, H, W, Hm, Wm, want_edges) for i in range(n)], chunksize=2) if pool
          else (_pass1(_mframe(hd[i]), st, H, W, Hm, Wm, want_edges) for i in range(n)))
    for i, r in enumerate(p1):
        sig[i], cover[i] = r["sig"], r["cover"]
        vsm.append(r["vsm"])
        skies.append(r["sky"])
        edges.append(r["edge"])
        if EDGE_PROFILE:
            prof.append(r["prof"])
            dsm.append(r["dsm"])
        lvl[i] = r["lvl"]
        F[i] = r["F"]
        if i % 10 == 0 or i == n - 1:
            log(f"  frame {i + 1}/{n}: sky {lvl[i]:.4f}, noise {sig[i]:.5f}")
    if EDGE_PROFILE and prof:
        with np.errstate(all="ignore"):
            P = np.nanmedian(np.stack(prof), axis=0)            # C x bins: the instrument's border profile
            # Relative to a RING just inside the profile (EDGE_BASE_BINS, 300-390 px), not the open last bin:
            # that bin is the whole interior, subject included, and its faint halo raised its median. On NGC 7293
            # (2026-12-07, owner: "a window inset from the edges") every bin sat 1e-5 under it, so each frame's
            # whole 0-390 px border was lifted by 1e-5 (0.5 x the master's pixel noise): a rectangle ~300 px in.
            base = np.nanmedian(P[:, EDGE_BASE_BINS], axis=1, keepdims=True)
        P = np.nan_to_num(P - base)
        P[:, -1] = 0.0                                          # the interior itself is never corrected
        x = (np.arange(len(EDGE_BINS)) + 0.5) * EDGE_STEP
        for i in range(n):
            Pi = P
            if EDGE_PROFILE_MODE == "frame":                    # the frame's own profile (its own sky fit's
                with np.errstate(all="ignore"):                # edge error), the pooled one where it has no data;
                    fi = prof[i] - np.nanmedian(prof[i][:, EDGE_BASE_BINS], axis=1, keepdims=True)   # same ring zero
                fi[:, -1] = 0.0
                fi = np.where(np.isfinite(fi), fi, P)
                from scipy.ndimage import median_filter
                Pi = median_filter(fi, size=(1, 3), mode="nearest")
            add = np.stack([np.interp(dsm[i], x, Pi[c]) for c in range(Pi.shape[0])]).astype(np.float32)
            skies[i] = (skies[i] + np.where(dsm[i][None] > 0, add, 0)).astype(np.float32)
        log("  frame border profile (instrument, median of all frames): "
            + ", ".join(f"{int(x[k])} px {1e3 * float(P.mean(axis=0)[k]):+.2f}e-3" for k in range(0, len(x), 4)))
    with np.errstate(all="ignore"):
        ref = np.nanpercentile(F, 80, axis=0)                 # each star's clear-sky flux
    good = np.isfinite(ref) & (ref > 20 * np.median(sig) * 9)
    st_g, F_g, ref_g = st[good], F[:, good], ref[good]
    T = []
    for i in range(n):
        with np.errstate(all="ignore"):
            T.append(_clear_map(st_g, F_g[i] / ref_g, Hm, Wm))
    T = np.stack(T)                                           # n x h8 x w8
    sharp = np.clip((np.median(fwhm) / fwhm) ** 2, 0.25, 4.0)
    log(f"  {len(st_g)} photometry stars; clearness per frame (median): "
        + " ".join(f"{float(np.median(t)):.2f}" for t in T[:40]) + (" ..." if n > 40 else ""))

    # pass 2: the CLEAR reference -- the clearest frames stacked (median clearness >= 0.9, or the
    # clearest 30%). Pass 3: each frame's cloud GLOW = what is left after its smooth sky and its
    # clearness x the reference (subject and stars cancel; cloud lit by the ground does not),
    # median-filtered and smoothed at ~24 px. A per-frame smooth sky alone left NGC 6469's cloud
    # banks standing (2026-11-28). Then every frame stacked without its glow.
    tmed = np.array([float(np.median(t)) for t in T])
    k30 = max(1, int(np.ceil(0.3 * n)))
    use = tmed >= 0.9
    if use.sum() < k30:
        use = tmed >= np.sort(tmed)[::-1][k30 - 1]
    # with 7+ frames the reference is the per-pixel MEDIAN of every frame: whatever only some
    # frames carry (lit foliage, a passing cloud) is not in it. The clearest-frames mean let
    # M 81's lit tree into the reference -- the tree frames measure CLEAR, lit leaves hardly dim
    # the stars -- and the stack inherited it as a blue band (2026-11-28).
    # Sub organization (pipelines.organize_subs) decided which subs take part; matched by file name
    keep = np.array([Path(nm).name not in hold for nm in names], bool)
    if want != "all":
        # A per-filter stack never mixes the other filter in, whatever the
        # hold-out rules say.  The name is the tag every Seestar sub carries.
        try:
            import sub_filter as SF
        except ImportError:                                  # `python -m pipeline.cloud_weight_stack`
            from pipeline import sub_filter as SF
        fmask = np.array([SF.filter_of(Path(nm).name) == want for nm in names], bool)
        if not fmask.any():
            raise ValueError(f"no {want} frame in {fpath.name}")
        keep &= fmask
        log(f"  filter {want}: {int(keep.sum())} of {n} registered frames")
        if not keep.any():
            raise ValueError(f"every {want} frame was held out of {fpath.name}")
        # Keep the mask even when it is every frame: it states the filter count.
    elif keep.all() or keep.sum() < 3:
        keep = None
    else:
        log(f"  {int((~keep).sum())} of {n} frames held out by sub organization")
    if keep is not None:
        use = use & keep
        if not use.any():
            use = keep.copy()
    robust = (n if keep is None else int(keep.sum())) >= 7
    R, _w = _combine(hd, skies, None, T, sig, lvl, sharp, H, W, C, (keep if robust else use), median=robust,
                     shrink=_F * 2, dz=dz)
    R = np.stack([cv2.resize(c, (Wm, Hm), interpolation=cv2.INTER_LINEAR) for c in R])   # to the measuring size
    # a clear reference with holes in it would make "cloud glow" the subject itself: then glow is NOT removed
    empty = float((np.asarray(_w).min(axis=0) == 0).mean()) if _w is not None else 0.0
    glows = [] if empty <= 0.05 else None
    if glows is None:
        log(f"  ! the clear reference is empty on {100 * empty:.0f}% of the frame: cloud glow NOT removed")
    rpath = None
    try:
        if glows is not None and pool:
            rpath = fpath.parent / f"_ref_{os.getpid()}.npy"       # the reference for the workers, read-only
            np.save(rpath, R)
            glows = list(pool.map(_w_glow, [(i, T[i], skies[i], str(rpath), Hm, Wm) for i in range(n)], chunksize=2))
        elif glows is not None:
            glows = [_glow_frame(_mframe(hd[i]), T[i], skies[i], R, Hm, Wm) for i in range(n)]
    finally:
        if pool:
            pool.shutdown()                                   # the workers let go of the reference file first
        if rpath is not None:
            rpath.unlink(missing_ok=True)
    del R
    log(f"  reference: {'the median of all ' + str(n) + ' frames' if robust else 'the clearest ' + str(int(use.sum())) + ' of ' + str(n)}; "
        f"cloud glow measured per frame")
    sky_src = skies if keep is None else [skies[i] for i in range(n) if keep[i]]
    sky_ref = np.median(np.stack([s.reshape(C, -1).mean(axis=1) for s in sky_src]), axis=0)
    res, wsum = _combine(hd, skies, glows, T, sig, lvl, sharp, H, W, C, keep, dz=dz,
                         edges=edges if want_edges else None)
    wsum = wsum.min(axis=0)                                   # covered = every colour has data
    if EVEN_NOISE:
        _hp = res.mean(axis=0) - cv2.GaussianBlur(res.mean(axis=0), (0, 0), 2)
        _best = wsum >= np.percentile(wsum[wsum > 0], 90) if (wsum > 0).any() else wsum > 0
        _nz = 1.4826 * float(np.median(np.abs(_hp[_best] - np.median(_hp[_best])))) or 1e-9
        res, _said = _even_noise(res, wsum, _nz)
        log(f"  {_said}")
    res += sky_ref[:, None, None] * (wsum > 0)                # the sky level kept, as a stack would have it
    # rescaled to 0..1 over the covered pixels, as Siril's -output_norm does (the chain expects it:
    # unscaled, the stars ran to 1.2 and plate solving failed on the render's linear frame)
    cov = wsum > 0
    lo, hi = float(res[:, cov].min()), float(res[:, cov].max())
    res = np.where(cov[None], (res - lo) / max(hi - lo, 1e-12), 0).astype(np.float32)
    # weights summary
    Wf = np.array([float(np.mean((t ** 2))) / sig[i] ** 2 * sharp[i] for i, t in enumerate(T)])
    if want != "all" and keep is not None:
        Wf = Wf[keep]                                          # only this filter's frames
    n_eff = float(Wf.sum() ** 2 / (Wf ** 2).sum()) if Wf.sum() > 0 else 0.0
    src = int(np.argmax(nstars))
    if want != "all" and keep is not None and not keep[src]:
        src = int(np.flatnonzero(keep)[0])                     # a header from THIS filter
    hdr = hd[src].header.copy()
    for k in ("FILENAME",):
        hdr.pop(k, None)
    nk = n if keep is None else int(keep.sum())                # what the master holds (integration credit)
    if want != "all":
        hdr["FILTER"] = (want, "the filter every stacked sub was taken through")
    hdr["STACKCNT"] = (nk, "frames stacked (cloud-weighted, none discarded for cloud)")
    hdr["CLOUDWT"] = ("v3", "cloud_weight_stack: clearness^2/noise^2 x sharpness")
    hdr["NEFF"] = (round(n_eff, 2), "effective number of frames after weighting")
    exp = [float(h.header.get("EXPTIME") or 0) for h in hd]
    hdr["LIVETIME"] = (float(sum(e for i, e in enumerate(exp) if keep is None or keep[i])),
                       "[s] exposure of every frame stacked")
    fits.writeto(str(out), res if C > 1 else res[0], hdr, overwrite=True)
    if sheet is not None:
        _sheet(T, names, discarded, sheet)
    tmed = np.array([float(np.median(t)) for t in T])
    tmin = np.array([float(np.percentile(t, 2)) for t in T])
    hd.close()
    return {"n_used": nk, "held": [names[i] for i in range(n) if keep is not None and not keep[i]], "names": names, "clear_median": float(np.median(tmed)),
            "n_clouded": int((tmin < 0.7).sum()), "n_eff": n_eff, "stars": int(len(st_g)),
            "frames": [{"name": nm, "clear_median": round(float(a), 3), "clear_min": round(float(b), 3),
                        "fwhm": round(float(f), 2), "returned": nm in discarded}
                       for nm, a, b, f in zip(names, tmed, tmin, fwhm)],
            "sheet": str(sheet) if sheet else ""}


def _sheet(T: np.ndarray, names: list[str], discarded, dst: Path, cols: int = 12) -> None:
    """Every frame's clearness map (white = clear, black = clouded), the returned ones outlined."""
    n = len(T)
    th = 150
    tw = max(1, round(T.shape[2] * th / T.shape[1]))
    rows = (n + cols - 1) // cols
    sheet = np.full((rows * (th + 22) + 8, cols * (tw + 8) + 8, 3), 30, np.uint8)
    for k in range(n):
        r, c = divmod(k, cols)
        y, x = 8 + r * (th + 22), 8 + c * (tw + 8)
        g = cv2.resize(np.clip(T[k] / 1.0, 0, 1), (tw, th), interpolation=cv2.INTER_AREA)
        g = cv2.flip(g, 0)                                    # FITS rows are bottom-up: picture orientation
        sheet[y:y + th, x:x + tw] = (g[..., None] * 255).astype(np.uint8)
        if names[k] in discarded:
            cv2.rectangle(sheet, (x - 3, y - 3), (x + tw + 2, y + th + 2), (0, 165, 255), 2)
        cv2.putText(sheet, f"{k + 1}: {float(np.median(T[k])):.2f}", (x, y + th + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.imwrite(str(dst), sheet)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Cloud-weighted stack one registered Siril sequence.")
    ap.add_argument("rseq", type=Path, help="the registered sequence (r_<seq>.seq or its .fits)")
    ap.add_argument("out", type=Path, help="the master to write")
    ap.add_argument("--filter", default="all", choices=("all", "LP", "IRCUT"),
                    help="stack every frame (default: today's behaviour) or only one filter's frames")
    a = ap.parse_args()
    print(stack(a.rseq, a.out, sheet=a.out.with_suffix(".png"), filter=a.filter))
