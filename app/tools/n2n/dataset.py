#!/usr/bin/env python3
"""Noise2Noise pair discovery, G1 validation, gain matching, cache and crops.

Every constant is from docs/archive/n2n_phase1/BRIEF.md or measured by this file (see the `measured`
keys of the cache index):
  * pair layout (3, 3640, 1960) float32, FITS planes R,G,B, rows bottom-up;
  * held-out targets: ngc246 ngc7293 m42 ngc6823 ic4604 m63 ngc7023;
  * B' = (B - offset) / gain, gain/offset from check_pair.gain_offset()
    (matched-star flux ratios, never a regression: dilution gives ~0.4);
  * G1 (v2, 2026-11-24): |shift| < 0.05 px, >= 20 matched stars, every
    channel gain in [0.5, 2.0], and residual structure R (see
    residual_structure) <= 1.5 x the median R of pairs of similar depth, and
    the halves' fine sky noise uncorrelated (shared_noise rho <= 0.10, depth
    <= 10 only).
    v1 also demanded gain in [0.85, 1.15] and channel spread <= 0.02; both
    only measure transparency and its colour, which the per-channel gain
    already corrects, and they threw out 9 pairs whose A - B' was as clean
    as the kept ones (R 0.94-1.12 x median);
  * normalisation per crop from the INPUT only:
        m = per-channel median(x)
        s = 1.4826 * MAD(x - GaussianBlur(x, sigma=3))
        u = asinh((x - m) / (8 s))
    inverse x = m + 8 s sinh(u).

    python tools/n2n/dataset.py --build --run phase1
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# N2N_PAIRS / N2N_CACHE select another pair set (pairs_time: early/late halves)
PAIRS_DIR = Path(os.environ.get("N2N_PAIRS", ROOT / "experiments" / "n2n" / "pairs"))
CACHE_DIR = Path(os.environ.get("N2N_CACHE", ROOT / "experiments" / "n2n" / "cache"))
RUNS_DIR = ROOT / "experiments" / "n2n" / "runs"
HELD_OUT = ("ngc246", "ngc7293", "m42", "ngc6823", "ic4604", "m63", "ngc7023")
SHAPE = (3, 3640, 1960)
# 3*3640*1960*4 bytes = 85,612,800; a FITS header adds a little.  A file
# smaller than this is a partial write, not a pair half.
MIN_BYTES = 85_000_000
NORM_SIGMA = 8.0          # BRIEF section 4.1: u = asinh((x-m)/(8 s))
SKY_SIGMA = 3.0           # BRIEF section 4.1: highpass sigma for the MAD
SHIFT_MAX = 0.05          # BRIEF G1
GAIN_MIN, GAIN_MAX = 0.5, 2.0     # G1 v2: sanity only (a half lost > 50 %)
RESID_MAX = 1.5           # G1 v2: x the depth-bucket median R.  Measured
# 2026-11-24 on all 46 pairs: clean pairs 0.94-1.38 x median, then a gap to
# 1.55 (ngc6624_d35), 1.78 (ic4604), 1.86 (m31_d150, misregistered), 2.06
# (ocl1039_d8, gain 0.81 = cloud).


def depth_bucket(depth: int) -> str:
    return "thin" if depth <= 10 else ("mid" if depth <= 60 else "deep")


def _blocks(x: np.ndarray, b: int) -> np.ndarray:
    h, w = (x.shape[0] // b) * b, (x.shape[1] // b) * b
    return x[:h, :w].reshape(h // b, b, w // b, b).mean(axis=(1, 3))


def _mstd(x: np.ndarray) -> float:
    return float(1.4826 * np.median(np.abs(x - np.median(x))))


SHARED_MAX = 0.10         # G1 v2: correlation of the two halves' fine sky noise,
SHARED_DEPTH = 10         # tested on pairs of depth <= 10 only.
# N2N needs independent noise.  Measured 2026-11-24: an 8-sub pair with the pin
# stacked into both halves 0.20 (ngc246 d8), the same pair pin-free -0.014;
# 0.10 is halfway.  A shared frame's share falls as ~1.8/(d+1), so past d 10
# it is <= 0.045 and real faint stars dominate rho instead (it RISES with depth:
# ic1287 0.002 / 0.034 / 0.071 at d8 / 40 / 150), so deeper pairs are not tested.


def shared_noise(A: np.ndarray, B: np.ndarray) -> float:
    """Correlation of A and B in the 0.7-2 px band on empty sky, stars filled.

    Stars are replaced by the local sky first (normalised convolution) and the
    sky is taken > 30 px from every bright star: a band-pass draws rings round
    stars that both halves share, which read as 0.5-0.97 'shared' otherwise.
    """
    a, b = A.mean(axis=0), B.mean(axis=0)
    S = 0.5 * (a + b)
    hp = S - cv2.GaussianBlur(S, (0, 0), 3)
    s = _mstd(hp)
    core = cv2.dilate((hp > 3 * s).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    far = (cv2.dilate((hp > 12 * s).astype(np.uint8), np.ones((61, 61), np.uint8)) > 0) |           (cv2.dilate(core.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0)
    w = (~core).astype(np.float32)
    nw = np.maximum(cv2.GaussianBlur(w, (0, 0), 8), 1e-3)
    b40 = cv2.GaussianBlur(S, (0, 0), 40)
    sky = (b40 <= np.percentile(b40, 40)) & ~far
    sky[:80] = sky[-80:] = False
    sky[:, :80] = sky[:, -80:] = False
    bands = []
    for x in (a, b):
        x = np.where(core, cv2.GaussianBlur(x * w, (0, 0), 8) / nw, x)
        v = (cv2.GaussianBlur(x, (0, 0), 0.7) - cv2.GaussianBlur(x, (0, 0), 2))[sky]
        bands.append(v - v.mean())
    u, v = bands
    return float((u * v).mean() / np.sqrt((u * u).mean() * (v * v).mean()))


def residual_structure(A: np.ndarray, B: np.ndarray, gains, offsets) -> float:
    """Max over channels of R = std(32-px block means of D) / (std(4-px block
    means of D) / 8), D = A - B' with a residual gain term fitted out.

    N2N needs A - B' to be noise only.  Short-correlation noise gives R ~ 1
    (1.05-1.45 measured, thin stacks higher); haze, cloud, gradients and
    misregistration add 32-px structure and push it up.
    """
    worst = 0.0
    for c in range(A.shape[0]):
        D = A[c] - (B[c] - offsets[c]) / gains[c]
        s = _mstd(D)
        D = np.clip(D - np.median(D), -5 * s, 5 * s)
        d4, d32, a32 = _blocks(D, 4), _blocks(D, 32), _blocks(A[c], 32)
        X = np.c_[a32.ravel() - np.median(a32), np.ones(a32.size)]
        y = d32.ravel()
        ok = np.ones(y.size, bool)
        for _ in range(3):                   # clipped least squares
            coef = np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]
            r = y - X @ coef
            ok = np.abs(r) < 4 * _mstd(r)
        den = _mstd(d4) / 8
        worst = max(worst, _mstd(r) / den if den > 0 else float("inf"))   # a flat (clipped) channel: no noise to learn
    return worst


# --------------------------------------------------------------------------- io
def load_fits(path: Path) -> np.ndarray:
    """FITS -> native little-endian float32 (3, H, W); never flip or reorder."""
    with fits.open(str(path), memmap=False) as hdul:
        d = np.asarray(hdul[0].data, dtype=np.float32)
    if d.ndim == 2:
        d = d[None]
    return np.ascontiguousarray(d)


def discover_pairs(pairs_dir: Path = PAIRS_DIR) -> list[dict]:
    """Complete pairs only: A, B and the json written last all present."""
    out = []
    for jp in sorted(Path(pairs_dir).glob("*/d*.json")):
        target, depth = jp.parent.name, int(jp.stem[1:])
        a = jp.with_name(f"d{depth}_A.fits")
        b = jp.with_name(f"d{depth}_B.fits")
        if not (a.exists() and b.exists()):
            continue
        if a.stat().st_size < MIN_BYTES or b.stat().st_size < MIN_BYTES:
            continue
        try:
            meta = json.loads(jp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        out.append({"target": target, "depth": depth, "classic": bool(meta.get("classic")),
                    "A": str(a), "B": str(b), "json": str(jp),
                    "key": f"{target}_d{depth}"})
    return out


def split_pairs(pairs: list[dict]) -> dict:
    """Held-out targets never train; every other target with a complete pair does."""
    train = sorted({p["target"] for p in pairs if p["target"] not in HELD_OUT})
    held = sorted({p["target"] for p in pairs if p["target"] in HELD_OUT})
    return {"train_targets": train, "held_out_targets": held,
            "missing_held_out_targets": [t for t in HELD_OUT if t not in held],
            "train_pairs": sorted(p["key"] for p in pairs if p["target"] in train),
            "held_out_pairs": sorted(p["key"] for p in pairs if p["target"] in held)}


def run_dir(name: str) -> Path:
    d = RUNS_DIR / name
    d.mkdir(parents=True, exist_ok=True)
    return d


# --------------------------------------------------------------------- G1 check
def validate_pair(pair: dict) -> dict:
    """G1: alignment and per-channel scale.  Import check_pair, never copy it.

    # fails when: shift >= 0.05 px, a gain outside [0.5, 2.0] (a misaligned
    # or broken pair) or, at depth <= 10, the halves' fine sky noise correlates
    # > 0.10 (a frame stacked into both).  The residual-structure limit is applied across pairs
    # in build_cache (it is relative to the depth bucket's median).
    """
    sys.path.insert(0, str(HERE))
    from check_pair import gain_offset, match  # noqa: E402  (BRIEF: import, do not copy)

    t0 = time.time()
    res = {"key": pair["key"], "target": pair["target"], "depth": pair["depth"],
           "classic": pair["classic"], "ok": False, "reasons": []}
    try:
        A, B = load_fits(Path(pair["A"])), load_fits(Path(pair["B"]))
    except (OSError, ValueError) as exc:
        res["reasons"].append(f"unreadable: {exc}")
        return res
    if A.shape != B.shape or tuple(A.shape) != SHAPE:
        res["reasons"].append(f"shape {A.shape} vs {B.shape}")
        return res
    ca, cb = match(A, B)
    res["stars"] = int(len(ca))
    if len(ca) < 20:                    # E4: too few samples cannot be a PASS
        res["reasons"].append(f"only {len(ca)} matched stars")
        return res
    d = np.median(cb - ca, axis=0)
    shift = float(np.hypot(d[0], d[1]))
    go = gain_offset(A, B, ca)
    gains = [float(g) for g, _ in go]
    offsets = [float(o) for _, o in go]
    spread = float(max(gains) - min(gains))
    res.update({"shift_px": shift, "shift_yx": [float(d[0]), float(d[1])],
                "gains": gains, "offsets": offsets, "gain_spread": spread,
                "seconds": round(time.time() - t0, 1)})
    if not np.isfinite(shift) or shift >= SHIFT_MAX:
        res["reasons"].append(f"shift {shift:.3f} px >= {SHIFT_MAX}")
    if not all(np.isfinite(g) and GAIN_MIN <= g <= GAIN_MAX for g in gains):
        res["reasons"].append(f"gain outside [{GAIN_MIN}, {GAIN_MAX}]")
    if not res["reasons"]:
        res["shared_rho"] = round(shared_noise(A, B), 4)
        if pair["depth"] <= SHARED_DEPTH and res["shared_rho"] > SHARED_MAX:
            res["reasons"].append(f"halves share noise: rho {res['shared_rho']:.3f} > {SHARED_MAX}")
    if not res["reasons"]:
        res["resid_R"] = round(residual_structure(A, B, gains, offsets), 4)
    res["ok"] = not res["reasons"]
    return res


# ------------------------------------------------------------------------ cache
def _cache_paths(key: str) -> tuple[Path, Path]:
    return CACHE_DIR / f"{key}_A.npy", CACHE_DIR / f"{key}_B.npy"


def cache_pair(pair: dict, g1: dict) -> dict:
    """Write A and the gain-matched B' as native float32 .npy; reuse if present."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ca, cb = _cache_paths(pair["key"])
    out = dict(g1)
    out["cache_a"], out["cache_b"] = str(ca), str(cb)
    if ca.exists() and cb.exists() and ca.stat().st_size > 0 and cb.stat().st_size > 0:
        out["cached"] = "reused"
        return out
    A, B = load_fits(Path(pair["A"])), load_fits(Path(pair["B"]))
    Bp = np.empty_like(B)
    for c in range(3):
        g, o = float(g1["gains"][c]), float(g1["offsets"][c])
        np.subtract(B[c], o, out=Bp[c])
        np.divide(Bp[c], g, out=Bp[c])
    np.save(ca, np.ascontiguousarray(A, dtype="<f4"))
    np.save(cb, np.ascontiguousarray(Bp, dtype="<f4"))
    out["cached"] = "written"
    return out


def build_cache(run: str = "phase1", workers: int = 3, force: bool = False) -> dict:
    """Validate every complete pair, cache the valid ones, write split.json/index.json."""
    rd = run_dir(run)
    pairs = discover_pairs()
    index_path = CACHE_DIR / "index.json"
    index = {"pairs": {}, "split": split_pairs(pairs)}
    if index_path.exists() and not force:
        try:
            index = json.loads(index_path.read_text(encoding="utf-8"))
        except ValueError:
            index = {"pairs": {}, "split": split_pairs(pairs)}
    index.setdefault("pairs", {})
    todo = [p for p in pairs if force or p["key"] not in index["pairs"]]
    known = sum(1 for p in pairs if index["pairs"].get(p["key"], {}).get("ok"))
    print(f"[cache] {len(pairs)} complete pairs, {len(todo)} to validate, "
          f"{known} already valid", flush=True)
    results = list(todo)
    if todo and workers > 1:
        try:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                results = list(ex.map(validate_pair, todo))
        except Exception as exc:                       # pragma: no cover
            print(f"[cache] parallel validation failed ({exc}); serial", flush=True)
            results = [validate_pair(p) for p in todo]
    elif todo:
        results = [validate_pair(p) for p in todo]
    apply_residual_limit(results, index["pairs"])
    for g1 in results:
        pair = next(p for p in pairs if p["key"] == g1["key"])
        index["pairs"][g1["key"]] = g1 if not g1["ok"] else cache_pair(pair, g1)
        print(f"[cache] {g1['key']}: {'OK' if g1['ok'] else 'EXCLUDED'} "
              f"{'' if g1['ok'] else '; '.join(g1['reasons'])}", flush=True)
    index["split"] = split_pairs(pairs)
    index["held_out"] = list(HELD_OUT)
    index["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    index_path.write_text(json.dumps(index, indent=1), encoding="utf-8")
    (rd / "split.json").write_text(json.dumps(index["split"], indent=1), encoding="utf-8")
    (rd / "cache_build.json").write_text(json.dumps(
        {"pairs": {k: {"ok": v["ok"], "reasons": v.get("reasons", []),
                       "shift_px": v.get("shift_px"), "gains": v.get("gains"),
                       "gain_spread": v.get("gain_spread")}
                   for k, v in index["pairs"].items()}}, indent=1), encoding="utf-8")
    print(f"[cache] wrote {index_path} and {rd / 'split.json'}", flush=True)
    return index


def apply_residual_limit(results: list[dict], known: dict) -> None:
    """G1 v2 cross-pair rule: R > RESID_MAX x the bucket median fails."""
    pool = {r["key"]: r for r in known.values() if r.get("resid_R") is not None}
    pool.update({r["key"]: r for r in results if r.get("resid_R") is not None})
    med = {}
    for b in ("thin", "mid", "deep"):
        v = [r["resid_R"] for r in pool.values() if depth_bucket(r["depth"]) == b]
        med[b] = float(np.median(v)) if v else None
    for r in results:
        m = med.get(depth_bucket(r["depth"])) if r.get("resid_R") is not None else None
        if m:
            r["resid_ratio"] = round(r["resid_R"] / m, 3)
            if r["resid_ratio"] > RESID_MAX:
                r["reasons"].append(f"residual structure {r['resid_ratio']:.2f} x "
                                    f"bucket median > {RESID_MAX}")
                r["ok"] = False
    print(f"[cache] residual-structure medians {med}", flush=True)


def load_index() -> dict:
    p = CACHE_DIR / "index.json"
    if not p.exists():
        raise SystemExit(f"{p} missing: run `python tools/n2n/dataset.py --build` first")
    return json.loads(p.read_text(encoding="utf-8"))


def valid_pairs(index: dict, subset: str = "all") -> list[dict]:
    """Cache-valid pairs; subset = all | train | held_out."""
    split = index["split"]
    names = {"train": set(split["train_pairs"]),
             "held_out": set(split["held_out_pairs"])}.get(subset)
    out = []
    for key, p in sorted(index["pairs"].items()):
        if not p.get("ok"):
            continue
        if names is not None and key not in names:
            continue
        out.append(p)
    return out


# -------------------------------------------------------------- normalisation
def channel_stats(x: np.ndarray, sigma: float = SKY_SIGMA) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel (median, 1.4826*MAD of x-GaussianBlur(x, sigma)).  BRIEF 4.1."""
    m = np.empty(x.shape[0], np.float32)
    s = np.empty(x.shape[0], np.float32)
    for c in range(x.shape[0]):
        hp = x[c] - cv2.GaussianBlur(x[c], (0, 0), sigma)
        m[c] = np.median(x[c])
        s[c] = 1.4826 * np.median(np.abs(hp - np.median(hp)))
    return m, np.maximum(s, np.float32(1e-6))


def normalise(x: np.ndarray, m: np.ndarray, s: np.ndarray) -> np.ndarray:
    """u = asinh((x-m)/(8s)); m/s may be per channel (3,) or per pixel (3,H,W)."""
    mm = m[:, None, None] if m.ndim == 1 else m
    ss = s[:, None, None] if s.ndim == 1 else s
    return np.arcsinh((x - mm) / (NORM_SIGMA * ss)).astype(np.float32)


def denormalise(u: np.ndarray, m: np.ndarray, s: np.ndarray) -> np.ndarray:
    mm = m[:, None, None] if m.ndim == 1 else m
    ss = s[:, None, None] if s.ndim == 1 else s
    return (mm + NORM_SIGMA * ss * np.sinh(u)).astype(np.float32)


def stats_maps(img: np.ndarray, block: int = 512, stride: int = 256,
               smooth: float = 64.0) -> tuple[np.ndarray, np.ndarray]:
    """Smooth per-pixel (m, s) from overlapping block statistics of the INPUT.

    This is the inference normalisation allowed by the resume note: a smooth
    function of position, so two tile grids see the same value at the same
    pixel and a tile boundary cannot change the output.  Block statistics are
    the same robust ones training uses, then bilinearly upsampled and smoothed.

    # fails when: the maps depend on the tile grid (seams) or are not smooth.
    """
    h, w = int(img.shape[1]), int(img.shape[2])
    by, bx = min(block, h), min(block, w)
    ys = list(range(0, h - by + 1, max(1, stride)))
    xs = list(range(0, w - bx + 1, max(1, stride)))
    if ys[-1] != h - by:
        ys.append(h - by)
    if xs[-1] != w - bx:
        xs.append(w - bx)
    gm = np.empty((len(ys), len(xs), 3), np.float32)
    gs = np.empty_like(gm)
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            m, s = channel_stats(img[:, y:y + by, x:x + bx])
            gm[i, j], gs[i, j] = m, s
    maps = []
    for grid in (gm, gs):
        arr = np.stack([cv2.resize(grid[:, :, c], (w, h),
                                   interpolation=cv2.INTER_LINEAR) for c in range(3)])
        if smooth > 0:
            arr = np.stack([cv2.GaussianBlur(arr[c], (0, 0), smooth) for c in range(3)])
        maps.append(np.asarray(arr, np.float32))
    return maps[0], np.maximum(maps[1], np.float32(1e-6))


def dihedral(x: np.ndarray, k: int, flip: int) -> np.ndarray:
    y = np.rot90(x, k, axes=(1, 2))
    return y[:, :, ::-1] if flip else y


AGREE_BLOCK = 32          # px
AGREE_MAX = 3.0           # x the pair's median block MSE.  Measured 2026-11-24
# (identity MSE, 256 px tiles, normalised): clean tiles 0.026-0.05, coverage
# edges where one half holds frames the other lacks 0.72 (m8 d8) and 8.27
# (ic1287 d40) -- one such crop outweighs a whole batch.


def agreement_mask(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """True per AGREE_BLOCK block where A and B' agree as noise should.

    N2N needs E[B'|A] = the clean image; where coverage differs between the
    halves it is not, so those blocks are never sampled.  Invalid blocks are
    dilated by one block.
    Each block's difference power is judged against its OWN expected noise,
    the high-pass power of both halves: shot noise in a bright nebula raises
    both, a coverage or level mismatch raises only the difference.
    """
    h, w = A.shape[1] // AGREE_BLOCK, A.shape[2] // AGREE_BLOCK
    num = np.zeros((h, w), np.float64)
    den = np.zeros((h, w), np.float64)
    for c in range(A.shape[0]):
        a = np.asarray(A[c], dtype=np.float32)
        b = np.asarray(B[c], dtype=np.float32)
        ha = a - cv2.GaussianBlur(a, (0, 0), SKY_SIGMA)
        hb = b - cv2.GaussianBlur(b, (0, 0), SKY_SIGMA)
        num += _blocks((a - b) ** 2, AGREE_BLOCK)[:h, :w]
        den += _blocks(ha * ha + hb * hb, AGREE_BLOCK)[:h, :w]
    acc = num / np.maximum(den, 1e-30)
    bad = (acc > AGREE_MAX * np.median(acc)).astype(np.uint8)
    return cv2.dilate(bad, np.ones((3, 3), np.uint8)) == 0


def load_agreement(cache_a: str, cache_b: str) -> np.ndarray:
    """The pair's agreement mask, computed once and kept beside the cache."""
    path = Path(cache_a.replace("_A.npy", "_ok.npy"))
    if path.exists():
        return np.load(path)
    m = agreement_mask(np.load(cache_a, mmap_mode="r"), np.load(cache_b, mmap_mode="r"))
    np.save(path, m)
    return m


def crop_ok(mask: np.ndarray, y: int, x: int, size: int) -> bool:
    b = AGREE_BLOCK
    return bool(mask[y // b:(y + size - 1) // b + 1, x // b:(x + size - 1) // b + 1].all())


def sample_crop(cache_a: str, cache_b: str, size: int, rng: np.random.Generator) -> tuple:
    """One random crop from two cached arrays on disk (convenience wrapper)."""
    return sample_crop_arrays(np.load(cache_a, mmap_mode="r"),
                              np.load(cache_b, mmap_mode="r"), size, rng)


def sample_crop_arrays(A: np.ndarray, B: np.ndarray, size: int,
                       rng: np.random.Generator) -> tuple:
    """One random crop from two in-memory arrays, one of 8 flips/rotations."""
    h, w = int(A.shape[1]), int(A.shape[2])
    if h < size or w < size:
        raise ValueError(f"crop {size} larger than pair {h}x{w}")
    y = int(rng.integers(0, h - size + 1))
    x = int(rng.integers(0, w - size + 1))
    a = np.array(A[:, y:y + size, x:x + size], dtype=np.float32)
    b = np.array(B[:, y:y + size, x:x + size], dtype=np.float32)
    if rng.integers(2):
        a, b = b, a
    k, flip = int(rng.integers(4)), int(rng.integers(2))
    a, b = dihedral(a, k, flip), dihedral(b, k, flip)
    m, s = channel_stats(a)
    return normalise(a, m, s), normalise(b, m, s)


class StripSource:
    """Sequential 256-row strips from one cached pair, many crops per read.

    A random 256x256 window touches 1 KB of each 4 KB page; a full-width strip
    reads the same bytes sequentially, so one 12 MB read feeds ~7 crops.  This
    keeps RAM at one strip (BRIEF: never load all pairs at once).
    """

    def __init__(self, cache_a: str, cache_b: str, size: int):
        self.A = np.load(cache_a, mmap_mode="r")
        self.B = np.load(cache_b, mmap_mode="r")
        self.ok = load_agreement(cache_a, cache_b)
        self.size, self.a, self.b, self.left, self.y = size, None, None, 0, 0

    def reload(self, rng: np.random.Generator) -> None:
        h, w = int(self.A.shape[1]), int(self.A.shape[2])
        self.y = int(rng.integers(0, h - self.size + 1))
        self.a = np.array(self.A[:, self.y:self.y + self.size, :], dtype=np.float32)
        self.b = np.array(self.B[:, self.y:self.y + self.size, :], dtype=np.float32)
        self.left = max(1, w // self.size)

    def crop(self, rng: np.random.Generator) -> tuple:
        for _ in range(200):               # only where the halves agree (agreement_mask)
            if self.a is None or self.left <= 0:
                self.reload(rng)
            self.left -= 1
            w = int(self.a.shape[2])
            x = int(rng.integers(0, w - self.size + 1))
            if crop_ok(self.ok, self.y, x, self.size):
                break
        a = np.array(self.a[:, :, x:x + self.size], dtype=np.float32)
        b = np.array(self.b[:, :, x:x + self.size], dtype=np.float32)
        if rng.integers(2):
            a, b = b, a
        k, flip = int(rng.integers(4)), int(rng.integers(2))
        a, b = dihedral(a, k, flip), dihedral(b, k, flip)
        m, s = channel_stats(a)
        return normalise(a, m, s), normalise(b, m, s)


def fixed_crops(pairs: list[dict], size: int = 256, count: int = 2) -> list[tuple]:
    """Deterministic crops for validation: same content every evaluation."""
    out = []
    for p in pairs:
        A = np.load(p["cache_a"], mmap_mode="r")
        h, w = int(A.shape[1]), int(A.shape[2])
        ok = load_agreement(p["cache_a"], p["cache_b"])
        cand = [(y, x) for y in range(0, h - size + 1, AGREE_BLOCK)
                for x in range(0, w - size + 1, AGREE_BLOCK) if crop_ok(ok, y, x, size)]
        if not cand:
            continue
        pick = np.linspace(0, len(cand) - 1, count + 2, dtype=int)[1:-1]
        for i, (y, x) in enumerate(cand[j] for j in pick):
            rng = np.random.default_rng(1234 + i)
            a = np.array(A[:, y:y + size, x:x + size], dtype=np.float32)
            b = np.array(np.load(p["cache_b"], mmap_mode="r")[:, y:y + size, x:x + size],
                         dtype=np.float32)
            if i % 2:
                a, b = b, a
            m, s = channel_stats(a)
            out.append((normalise(a, m, s), normalise(b, m, s)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--build", action="store_true", help="validate + cache all complete pairs")
    ap.add_argument("--run", default="phase1")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.build:
        build_cache(a.run, a.workers, a.force)
    else:
        pairs = discover_pairs()
        print(json.dumps(split_pairs(pairs), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
