#!/usr/bin/env python3
"""
image_inspect — internal API for astro-image analysis and diagnostics.

Consolidates the inspection primitives developed during the M56 iteration
series so they can be reused for any target (M31, M20, NGC-anything).

USAGE (from Python):
    from image_inspect import (
        find_puddles, blotchiness_metric, blotchiness_compare, chroma_report,
        star_align, cluster_core_stats, sky_stats,
        render_zoom_grid, render_puddle_overlay, render_sxs,
        preview_brightness_curve, apply_brightness_lut,
    )

USAGE (from shell):
    python3 image_inspect.py puddles     <img.jpg>
    python3 image_inspect.py blotchiness  <iter.jpg> <benchmark.jpg>
    python3 image_inspect.py chroma       <img.jpg>
    python3 image_inspect.py stats        <img.jpg>
    python3 image_inspect.py align        <iter.jpg> <bench.jpg>
    python3 image_inspect.py zoom-grid    <iter.jpg> <bench.jpg> [<out.png>]

All functions accept float32 RGB arrays in [0,1]. Loader helpers are
provided (load_rgb) so the primitives work regardless of file format.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter, label as ndi_label, median_filter, maximum_filter
try:
    import astroalign as aa
    HAS_ASTROALIGN = True
except ImportError:
    HAS_ASTROALIGN = False


# ── I/O helpers ────────────────────────────────────────────────────────────

def load_rgb(path) -> np.ndarray:
    """Load any image as float32 RGB in [0,1]."""
    return np.asarray(Image.open(str(path)), dtype=np.float32) / 255.0


def save_rgb(rgb: np.ndarray, path, quality: int = 97) -> None:
    """Save float32 [0,1] RGB. JPEG uses quality; PNG is lossless."""
    im = Image.fromarray(np.clip(rgb * 255, 0, 255).astype(np.uint8))
    path = str(path)
    if path.lower().endswith((".jpg", ".jpeg")):
        im.save(path, quality=quality, subsampling=1, optimize=True)
    else:
        im.save(path, optimize=True)


def luminance(rgb: np.ndarray) -> np.ndarray:
    """BT.709 luminance from float RGB."""
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


# ── Puddle detection (blotchy denoise artefact quantification) ────────────

def find_puddles(
    rgb: np.ndarray,
    local_sigma: float = 6,
    dev_threshold_ratio: float = 0.5,
    min_puddle_px: int = 25,
    star_mask_y: float = 0.25,
) -> tuple[np.ndarray, dict]:
    """Detect regions where pixels are unusually similar to their neighbors.

    Puddles are the visible signature of collaborative-filter denoisers
    (BM3D/NLM/bilateral/DA3D) that group similar patches and average them.

    Returns (mask, stats) — boolean puddle mask + dict of statistics.
    """
    Y = luminance(rgb)
    sky_mask = Y < star_mask_y
    local_mean = gaussian_filter(Y, sigma=local_sigma)
    deviation = np.abs(Y - local_mean)
    global_dev = float(np.median(deviation[sky_mask])) if sky_mask.any() else 0.0
    if global_dev == 0:
        return np.zeros_like(Y, dtype=bool), {
            "total_puddles": 0, "total_puddle_px": 0,
            "largest_puddle_px": 0, "puddle_area_frac": 0.0, "global_dev": 0.0,
        }
    candidate = (deviation < global_dev * dev_threshold_ratio) & sky_mask
    labeled, _ = ndi_label(candidate)
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    valid_ids = np.where(sizes >= min_puddle_px)[0]
    final_mask = np.isin(labeled, valid_ids)
    return final_mask, {
        "total_puddles":     int(len(valid_ids)),
        "total_puddle_px":   int(final_mask.sum()),
        "largest_puddle_px": int(sizes[valid_ids].max()) if len(valid_ids) else 0,
        "puddle_area_frac":  float(final_mask.sum() / max(sky_mask.sum(), 1)),
        "global_dev":        global_dev,
    }


def render_puddle_overlay(rgb: np.ndarray, mask: np.ndarray, red_strength: float = 0.9) -> Image.Image:
    """Render puddle mask as red overlay on the source image."""
    img = rgb.copy()
    img[..., 0] = np.maximum(img[..., 0], mask * red_strength)
    img[..., 1] = img[..., 1] * (1 - mask * 0.5)
    img[..., 2] = img[..., 2] * (1 - mask * 0.5)
    return Image.fromarray((img * 255).clip(0, 255).astype(np.uint8))


# ── Blotchiness (variance of local variance) ──────────────────────────────

def blotchiness_metric(rgb: np.ndarray, sky_cx: int = 400, sky_cy: int = 400,
                       patch: int = 400, sigmas: tuple = (3, 8, 15),
                       pixel_scale: float = 1.0) -> dict:
    """Multi-scale blotchiness — variance of local variance.

    Higher values at a given sigma = more clumping at that scale. Compared
    against a benchmark's same metric, a ratio > 1.10 means noticeably
    blotchier at that scale.

    pixel_scale multiplies each sigma so the measured feature size stays
    fixed in physical units when images differ in resolution. For raw
    per-image use leave it at 1.0; for cross-image comparison prefer
    blotchiness_compare(), which resamples to a common grid.
    """
    Y = luminance(rgb)
    Y_patch = Y[sky_cy - patch//2:sky_cy + patch//2, sky_cx - patch//2:sky_cx + patch//2]
    result = {"pixel_scale": float(pixel_scale),
              "patch_shape": [int(Y_patch.shape[0]), int(Y_patch.shape[1])]}
    for sigma in sigmas:
        eff = float(sigma) * float(pixel_scale)
        local_mean = gaussian_filter(Y_patch.astype(np.float32), eff)
        local_var  = gaussian_filter((Y_patch - local_mean) ** 2, eff)
        result[f"sigma_{sigma}"] = float(local_var.std())
    return result


def _resize_rgb(rgb: np.ndarray, target_hw: tuple) -> np.ndarray:
    th, tw = target_hw
    im = Image.fromarray(np.clip(rgb * 255, 0, 255).astype(np.uint8))
    im = im.resize((int(tw), int(th)), Image.LANCZOS)
    return np.asarray(im, dtype=np.float32) / 255.0


def blotchiness_compare(iter_rgb: np.ndarray, bench_rgb: np.ndarray,
                        sky_cx: int = 400, sky_cy: int = 400,
                        patch: int = 400, sigmas: tuple = (3, 8, 15)) -> dict:
    """Scale-aware blotchiness comparison.

    The higher-resolution image is downsampled to the lower one before
    measuring, so each sigma refers to the same physical scale. Sky-patch
    coordinates and `patch` are interpreted in the (common) low-res grid.

    Returns per-image metrics, iter/bench ratios, and the resample factor.
    """
    ih, iw = iter_rgb.shape[:2]
    bh, bw = bench_rgb.shape[:2]
    iter_area  = ih * iw
    bench_area = bh * bw
    if iter_area >= bench_area:
        iter_use  = _resize_rgb(iter_rgb, (bh, bw))
        bench_use = bench_rgb
        factor    = float(iw) / float(bw)
        downsampled = "iter"
    else:
        iter_use  = iter_rgb
        bench_use = _resize_rgb(bench_rgb, (ih, iw))
        factor    = float(bw) / float(iw)
        downsampled = "bench"
    iter_m  = blotchiness_metric(iter_use,  sky_cx, sky_cy, patch, sigmas)
    bench_m = blotchiness_metric(bench_use, sky_cx, sky_cy, patch, sigmas)
    ratios = {f"sigma_{s}":
              iter_m[f"sigma_{s}"] / max(bench_m[f"sigma_{s}"], 1e-12)
              for s in sigmas}
    return {
        "iter":            iter_m,
        "bench":           bench_m,
        "ratios":          ratios,
        "resample_factor": factor,
        "downsampled":     downsampled,
        "common_shape":    [int(min(ih, bh)), int(min(iw, bw))],
        "iter_shape":      [ih, iw],
        "bench_shape":     [bh, bw],
    }


# ── PSF measurement (shared by cluster_finish + galaxy_finish) ─────────────

def measure_psf(rgb: np.ndarray, min_h: float = 0.30, min_prom: float = 0.08,
                max_stars: int = 40, box: int = 12,
                isolation_factor: float = 3.0) -> Optional[float]:
    """Estimate the source PSF σ from a handful of bright isolated stars.

    Method: pick the brightest peaks that satisfy the isolation criterion
    (no other star within `isolation_factor × box` pixels), then estimate
    each star's FWHM by counting pixels above half-max in a `box × 2`
    window centered on the peak. σ = FWHM / 2.3548 (gaussian identity).
    Median across all fitted stars is returned as the source PSF.

    Returns None if fewer than 5 usable stars are found (fallback to the
    caller's default).
    """
    Y = luminance(rgb).astype(np.float32)
    med_bg = median_filter(Y, size=11)
    peaks_bool = ((maximum_filter(Y, size=5) == Y) &
                   (Y > min_h) & ((Y - med_bg) > min_prom))
    ys, xs = np.where(peaks_bool)
    if len(xs) < 5:
        return None
    heights = Y[ys, xs]
    order = np.argsort(-heights)
    xs, ys, heights = xs[order], ys[order], heights[order]
    # Isolation filter: keep peaks whose nearest neighbor is > box × factor away
    try:
        from scipy.spatial import cKDTree
        tree = cKDTree(np.column_stack([xs, ys]))
        d, _ = tree.query(np.column_stack([xs, ys]), k=2)
        isolated = d[:, 1] > isolation_factor * box
    except ImportError:
        # Fallback: pairwise (slower but always works)
        isolated = np.ones(len(xs), dtype=bool)
        for i in range(len(xs)):
            for j in range(i):
                if abs(xs[i]-xs[j]) < isolation_factor*box and abs(ys[i]-ys[j]) < isolation_factor*box:
                    isolated[i] = False; break
    xs, ys, heights = xs[isolated], ys[isolated], heights[isolated]
    xs, ys, heights = xs[:max_stars], ys[:max_stars], heights[:max_stars]
    H, W = Y.shape
    sigmas = []
    for x, y, h in zip(xs, ys, heights):
        if x - box < 0 or x + box >= W or y - box < 0 or y + box >= H:
            continue
        patch = Y[y-box:y+box+1, x-box:x+box+1]
        floor = float(np.percentile(patch, 25))
        peak  = float(patch.max())
        if peak - floor < min_prom:
            continue
        half = floor + (peak - floor) * 0.5
        n_above = int((patch > half).sum())
        if n_above < 3:
            continue
        # FWHM = diameter of half-max region (assume disc); σ = FWHM/2.3548
        fwhm = 2.0 * np.sqrt(n_above / np.pi)
        sigma = fwhm / 2.3548
        if 0.3 < sigma < 6.0:      # sanity
            sigmas.append(sigma)
    if len(sigmas) < 5:
        return None
    return float(np.median(sigmas))


# ── Noise correlation (the real blotchiness metric) ────────────────────────

def noise_correlation_length(rgb: np.ndarray,
                              patch_cx: int = 300, patch_cy: int = 300,
                              patch_size: int = 400,
                              max_lag: int = 25,
                              acf_threshold: float = 0.1) -> dict:
    """Radial noise autocorrelation and the correlation length.

    Pure photon noise has ACF ≈ 0 at every non-zero lag. Over-denoised
    (BM3D-smoothed) noise stays positive out to many pixels — that is
    the *blotchiness signature*. This metric tracks it directly.

    Returns the ACF profile, the correlation length (lag at which ACF
    first drops below acf_threshold), and lag-1 ACF (the headline
    number: 0.0 = clean, 1.0 = fully smoothed).
    """
    Y = luminance(rgb).astype(np.float32)
    h, w = Y.shape
    half = patch_size // 2
    y0 = max(0, patch_cy - half); y1 = min(h, patch_cy + half)
    x0 = max(0, patch_cx - half); x1 = min(w, patch_cx + half)
    patch = Y[y0:y1, x0:x1]
    # High-pass to remove smooth signal (leaves noise only)
    patch = patch - gaussian_filter(patch, sigma=8.0)
    v = patch - patch.mean()
    F = np.fft.fft2(v)
    acf = np.real(np.fft.ifft2(F * np.conj(F)))
    acf = np.fft.fftshift(acf)
    peak = acf.max()
    if peak <= 0:
        return {"lag_1_acf": 0.0, "correlation_length_px": 0,
                "profile": [], "patch_shape": [int(patch.shape[0]), int(patch.shape[1])]}
    acf = acf / peak
    cy, cx = acf.shape[0]//2, acf.shape[1]//2
    yy, xx = np.indices(acf.shape)
    r = np.sqrt((yy-cy)**2 + (xx-cx)**2)
    profile = []
    for lag in range(max_lag + 1):
        m = (r >= lag - 0.5) & (r < lag + 0.5)
        profile.append(float(acf[m].mean()) if m.sum() else float("nan"))
    corr_len = max_lag
    for lag, val in enumerate(profile):
        if val < acf_threshold:
            corr_len = lag
            break
    return {
        "lag_1_acf":             float(profile[1]) if len(profile) > 1 else 0.0,
        "correlation_length_px": int(corr_len),
        "profile":               [float(p) for p in profile],
        "patch_shape":           [int(patch.shape[0]), int(patch.shape[1])],
        "acf_threshold":         float(acf_threshold),
    }


def blotchiness_acf_map(rgb: np.ndarray, tile: int = 48, stride: int = 24,
                        sky_y_max: float = 0.22) -> dict:
    """Tile-wise lag-1 noise ACF over the whole image — the blotchiness
    heatmap. Sky-only tiles contribute; bright tiles are skipped.

    Returns a 2D map (NaN for skipped tiles), summary stats, and the
    tile grid coordinates so callers can overlay it on the source.
    """
    Y = luminance(rgb).astype(np.float32)
    hp = Y - gaussian_filter(Y, sigma=8.0)
    H, W = Y.shape
    ys = list(range(0, H - tile, stride))
    xs = list(range(0, W - tile, stride))
    m = np.full((len(ys), len(xs)), np.nan, dtype=np.float32)
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            if float(np.median(Y[y:y+tile, x:x+tile])) >= sky_y_max:
                continue
            p = hp[y:y+tile, x:x+tile]
            p = p - p.mean()
            den = float(np.mean(p * p))
            if den < 1e-12:
                continue
            num = float(np.mean(p[:, :-1] * p[:, 1:]))
            m[i, j] = num / den
    valid = m[~np.isnan(m)]
    return {
        "map":                m,
        "grid_y":              ys,
        "grid_x":              xs,
        "tile":                int(tile),
        "mean_acf1":           float(valid.mean()) if len(valid) else float("nan"),
        "median_acf1":         float(np.median(valid)) if len(valid) else float("nan"),
        "p95_acf1":            float(np.percentile(valid, 95)) if len(valid) else float("nan"),
        "severe_blotch_frac":  float((valid > 0.5).mean()) if len(valid) else 0.0,
        "n_tiles":             int(len(valid)),
    }


def render_blotchiness_overlay(rgb: np.ndarray, acf_result: dict,
                                threshold: float = 0.3) -> Image.Image:
    """Paint red on tiles whose ACF(1) exceeds `threshold` — the
    blotchiness map visualized on the source image."""
    img = rgb.copy()
    m, ys, xs, tile = (acf_result["map"], acf_result["grid_y"],
                       acf_result["grid_x"], acf_result["tile"])
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            v = m[i, j]
            if np.isnan(v) or v < threshold:
                continue
            r = min(1.0, (v - threshold) / max(1.0 - threshold, 1e-6))
            img[y:y+tile, x:x+tile, 0] = np.maximum(img[y:y+tile, x:x+tile, 0], r * 0.85)
            img[y:y+tile, x:x+tile, 2] = img[y:y+tile, x:x+tile, 2] * (1 - r*0.4)
    return Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))


# ── Blotchiness score (rebuilt Jul-2026 — catches tessellation) ─────────

def _local_sigma_tiles(rgb: np.ndarray, tile: int, stride: int,
                        sky_y_max: float = 0.22) -> np.ndarray:
    """Per-tile std of high-passed luminance, sky-only tiles."""
    Y = luminance(rgb).astype(np.float32)
    hp = Y - gaussian_filter(Y, sigma=8.0)
    H, W = Y.shape
    sigmas = []
    for y in range(0, H - tile, stride):
        for x in range(0, W - tile, stride):
            if float(np.median(Y[y:y+tile, x:x+tile])) >= sky_y_max:
                continue
            sigmas.append(float(hp[y:y+tile, x:x+tile].std()))
    return np.array(sigmas, dtype=np.float32)


def blotchiness_score(rgb: np.ndarray,
                      tile_sizes: tuple = (16, 32, 64),
                      sky_y_max: float = 0.22) -> dict:
    """Composite blotchiness score. Higher = more artificial/blotchy.

    Rebuilt Jul-2026 after the previous `find_puddles`-only metric was
    proven to give false negatives on tessellation patterns (the
    "grey_opening block signature": worst image visually scored best).

    Method: coefficient-of-variation of per-tile local σ, averaged
    across multiple tile sizes.
        - Real photon noise: local σ varies naturally between tiles
          → high CoV → clean.
        - Over-smoothing / block tessellation: local σ collapses to a
          near-uniform low value across all tiles → low CoV → blotchy.

    The score is `(1 - CoV) * 100` on a 0-100 scale where the M56
    benchmark reads ~35 and the worst-observed tessellated output
    reads ~57.

    Validation: Spearman ρ = +0.86 vs visual ranking across 7 M56
    denoise variants (bench, A-F).
    """
    covs = []
    per_scale = {}
    for tile in tile_sizes:
        stride = max(1, tile // 2)
        sigmas = _local_sigma_tiles(rgb, tile, stride, sky_y_max)
        if len(sigmas) < 10:
            per_scale[tile] = {"cov": float("nan"), "n_tiles": int(len(sigmas))}
            continue
        cov = float(sigmas.std() / max(sigmas.mean(), 1e-9))
        per_scale[tile] = {"cov": cov, "n_tiles": int(len(sigmas)),
                            "sigma_mean": float(sigmas.mean()),
                            "sigma_std":  float(sigmas.std())}
        covs.append(cov)
    if not covs:
        return {"score": float("nan"), "cov_avg": float("nan"),
                "per_scale": per_scale, "interpretation": "insufficient sky"}
    cov_avg = float(np.mean(covs))
    score = float((1.0 - cov_avg) * 100.0)
    if   score < 40:  interp = "clean"
    elif score < 48:  interp = "mild blotch"
    elif score < 54:  interp = "visible blotch"
    else:             interp = "severe blotch / tessellation"
    return {
        "score":          score,
        "cov_avg":        cov_avg,
        "per_scale":      per_scale,
        "interpretation": interp,
    }


def blotch_gate(rgb: np.ndarray, config: dict) -> dict:
    """Gate: fail if blotchiness_score exceeds max_score.

    Recommended thresholds by preset:
        cluster / globular:  max_score 42 (bench ~35, C ~35)
        nebula:              max_score 45 (more texture natural)
        galaxy:              max_score 40
    """
    max_score = float(config.get("max_score", 42.0))
    result = blotchiness_score(rgb)
    score = result["score"]
    verdict = "PASS" if score < max_score else "FAIL"
    suggestions = []
    if verdict == "FAIL":
        if score > 54:
            suggestions.append({
                "action": "increase",
                "parameter": "cluster_finish.py:STAR_BG_BM3D_SIGMA",
                "reason": "severe blotch/tessellation — heavier BM3D needed",
            })
        elif score > 48:
            suggestions.append({
                "action": "reduce",
                "parameter": "cluster_finish.py:BM3D_TEXTURE_MIX",
                "reason": "some mid-scale texture is artificial; reduce mix-back",
            })
    return {
        "verdict":      verdict,
        "measurements": {"score": score, "cov_avg": result["cov_avg"],
                          "interpretation": result["interpretation"]},
        "thresholds":   {"max_score": max_score},
        "suggestions":  suggestions,
    }


# ── Chroma per luminance-band report ───────────────────────────────────────

def chroma_report(rgb: np.ndarray, band_edges: tuple = (0.0, 0.10, 0.30, 0.55, 0.80, 1.0)) -> dict:
    """Per-Y-band chroma bias measurements.

    For each luminance band, report Cb and Cr deviation from neutral (0.5)
    and per-channel medians. Reveals systematic colour cast in sky/halo/
    star bands separately.
    """
    Y  =  0.2126*rgb[...,0] + 0.7152*rgb[...,1] + 0.0722*rgb[...,2]
    Cb = -0.1146*rgb[...,0] - 0.3854*rgb[...,1] + 0.5000*rgb[...,2] + 0.5
    Cr =  0.5000*rgb[...,0] - 0.4542*rgb[...,1] - 0.0458*rgb[...,2] + 0.5
    bands = {}
    for i in range(len(band_edges) - 1):
        lo, hi = band_edges[i], band_edges[i+1]
        m = (Y >= lo) & (Y < hi)
        if m.sum() < 100:
            bands[f"{lo:.2f}-{hi:.2f}"] = {"n_px": int(m.sum()), "skipped": True}
            continue
        bands[f"{lo:.2f}-{hi:.2f}"] = {
            "n_px":       int(m.sum()),
            "cb_delta":   float(np.median(Cb[m])) - 0.5,
            "cr_delta":   float(np.median(Cr[m])) - 0.5,
            "r_median":   float(np.median(rgb[..., 0][m])),
            "g_median":   float(np.median(rgb[..., 1][m])),
            "b_median":   float(np.median(rgb[..., 2][m])),
            "r_minus_b":  float(np.median(rgb[..., 0][m]) - np.median(rgb[..., 2][m])),
        }
    return bands


# ── Sky + cluster region statistics ────────────────────────────────────────

def sky_stats(rgb: np.ndarray, sky_patch: Optional[tuple] = None) -> dict:
    """Basic sky-region statistics — luminance median, std, neutrality."""
    Y = luminance(rgb)
    if sky_patch is None:
        h, w = Y.shape
        sky_patch = (200, min(800, h - 200), 200, min(800, w - 200))
    y0, y1, x0, x1 = sky_patch
    sky = Y[y0:y1, x0:x1]
    dark = Y < 0.10
    R = float(np.median(rgb[..., 0][dark])) if dark.sum() > 1000 else 0.0
    G = float(np.median(rgb[..., 1][dark])) if dark.sum() > 1000 else 0.0
    B = float(np.median(rgb[..., 2][dark])) if dark.sum() > 1000 else 0.0
    return {
        "y_median": float(np.median(Y)),
        "y_p99":    float(np.percentile(Y, 99)),
        "sky_std":  float(sky.std()),
        "dark_r":   R, "dark_g": G, "dark_b": B,
        "dark_r_minus_b": R - B,
    }


def cluster_core_stats(rgb: np.ndarray, cx: int, cy: int, size: int = 60) -> dict:
    """Cluster-core region: Y max/mean, saturation, R-B bias."""
    core = rgb[cy - size//2:cy + size//2, cx - size//2:cx + size//2]
    Y = luminance(core)
    bright = Y > 0.20
    r_mean = float(np.mean(core[..., 0][bright])) if bright.sum() > 10 else 0
    b_mean = float(np.mean(core[..., 2][bright])) if bright.sum() > 10 else 0
    return {
        "y_max":       float(Y.max()),
        "y_median":    float(np.median(Y)),
        "n_bright_px": int(bright.sum()),
        "r_bright":    r_mean,
        "b_bright":    b_mean,
        "r_minus_b":   r_mean - b_mean,
    }


# ── Astrometric alignment (bench → iter frame) ────────────────────────────

def star_align(bench_rgb: np.ndarray, iter_rgb: np.ndarray) -> tuple[np.ndarray, dict]:
    """Warp benchmark to match iter's frame using star triangles.

    Returns (aligned_bench, info) — info contains scale, rotation, translation.
    """
    if not HAS_ASTROALIGN:
        raise RuntimeError("astroalign not installed. pip install astroalign")
    tform, (src, dst) = aa.find_transform(luminance(bench_rgb * 255),
                                          luminance(iter_rgb * 255))
    aligned = np.zeros_like(iter_rgb)
    for c in range(3):
        aligned[..., c], _ = aa.apply_transform(tform, bench_rgb[..., c] * 255,
                                                iter_rgb[..., c] * 255)
    aligned = aligned / 255
    rms = float(np.sqrt(np.mean((tform(src) - dst) ** 2)))
    return aligned, {
        "matched_stars":  int(len(src)),
        "rms_residual_px": rms,
        "scale":          float(tform.scale),
        "rotation_deg":   float(np.degrees(tform.rotation)),
        "translation":    tform.translation.tolist(),
    }


# ── Rendering utilities ────────────────────────────────────────────────────

def _font(size: int = 18):
    try:
        return ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", size)
    except Exception:
        return ImageFont.load_default()


def render_sxs(images: list, labels: list, out_path=None, tile_size: int = 500,
               pad: int = 12, bg=(12, 14, 20)) -> Image.Image:
    """Render N images side-by-side with labels."""
    n = len(images)
    canvas = Image.new("RGB", (n * (tile_size + pad) + pad, tile_size + 40 + pad), bg)
    d = ImageDraw.Draw(canvas)
    font = _font(18)
    for i, (img, label) in enumerate(zip(images, labels)):
        if isinstance(img, np.ndarray):
            img = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
        img_sized = img.resize((tile_size, tile_size), Image.LANCZOS)
        x0 = pad + i * (tile_size + pad)
        canvas.paste(img_sized, (x0, 40))
        d.text((x0 + 6, 12), label, fill=(230, 230, 255), font=font)
    if out_path:
        canvas.save(str(out_path))
    return canvas


def render_zoom_grid(bench_rgb, iter_rgb, sky_cx, sky_cy,
                     out_path=None, iter_label: str = "iter") -> Image.Image:
    """3-zoom grid: 1×, 2× lanczos, 5× nearest — reveals denoise at every scale."""
    def crop(rgb, cx, cy, s):
        return rgb[max(0, cy - s//2):cy + s//2, max(0, cx - s//2):cx + s//2]

    def upscale(arr, factor, method):
        im = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))
        return np.asarray(im.resize((im.width * factor, im.height * factor), method))

    zooms = [
        ("1x (400 px)",       crop(bench_rgb, sky_cx, sky_cy, 400) * 255,
                              crop(iter_rgb,  sky_cx, sky_cy, 400) * 255),
        ("2x (200->400)",     upscale(crop(bench_rgb, sky_cx, sky_cy, 200) * 255, 2, Image.LANCZOS),
                              upscale(crop(iter_rgb,  sky_cx, sky_cy, 200) * 255, 2, Image.LANCZOS)),
        ("5x (80->400 NN)",   upscale(crop(bench_rgb, sky_cx, sky_cy, 80) * 255, 5, Image.NEAREST),
                              upscale(crop(iter_rgb,  sky_cx, sky_cy, 80) * 255, 5, Image.NEAREST)),
    ]
    W, H = 820, 1260
    canvas = Image.new("RGB", (W, H), (12, 14, 20))
    d = ImageDraw.Draw(canvas)
    font = _font(18)
    for row, (label, b, i) in enumerate(zooms):
        y = row * 420 + 40
        b_im = Image.fromarray(np.clip(b, 0, 255).astype(np.uint8))
        i_im = Image.fromarray(np.clip(i, 0, 255).astype(np.uint8))
        canvas.paste(b_im.resize((400, 400), Image.LANCZOS), (0, y))
        canvas.paste(i_im.resize((400, 400), Image.LANCZOS), (420, y))
        d.text((10, y - 22), f"BENCH — {label}", fill=(220, 220, 255), font=font)
        d.text((430, y - 22), f"{iter_label} — {label}", fill=(220, 255, 220), font=font)
    if out_path:
        canvas.save(str(out_path))
    return canvas


# ── Brightness curve utilities ─────────────────────────────────────────────

def apply_brightness_lut(rgb: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Apply a 256-sample LUT to Y, scaling RGB proportionally (color-preserving)."""
    Y = luminance(rgb)
    idx = np.clip(Y * (len(lut) - 1), 0, len(lut) - 1).astype(np.int32)
    Y_new = lut[idx]
    scale = Y_new / np.maximum(Y, 1e-6)
    return np.clip(rgb * scale[..., None], 0, 1)


def hubble_levels(rgb: np.ndarray, black_point: float = 0.11,
                  white_point: float = 1.0, gamma: float = 0.5) -> np.ndarray:
    """Classic Hubble-look levels+gamma: crush blacks, gamma-boost mids,
       optional soft white clip."""
    Y = luminance(rgb)
    Y_norm = np.maximum(Y - black_point, 0) / max(white_point - black_point, 1e-6)
    Y_new = np.power(np.clip(Y_norm, 0, 1), gamma)
    scale = Y_new / np.maximum(Y, 1e-6)
    return np.clip(rgb * scale[..., None], 0, 1)


# ── M0 gate analyzers ──────────────────────────────────────────────────────
#
# Each gate takes (rgb, config) and returns a dict:
#   passed:       bool
#   verdict:      "PASS" or "FAIL"
#   measurements: dict of raw numbers
#   thresholds:   dict of expected ranges
#   suggestions:  list of {parameter, action, from_value, to_value, rationale}
#
# Gates are lightweight wrappers around the primitives above. The pipeline
# runner calls them and writes results to gate_report.json.

def puddle_gate(rgb: np.ndarray, config: dict) -> dict:
    """Fail if collaborative-filter denoise produced excessive puddles."""
    max_area_frac = config.get("max_puddle_area_frac", 0.15)
    max_largest   = config.get("max_largest_puddle_px", 2500)
    _, stats = find_puddles(rgb)
    area = stats["puddle_area_frac"]
    largest = stats["largest_puddle_px"]
    passed = area <= max_area_frac and largest <= max_largest
    suggestions = []
    if not passed:
        # Puddles come from collaborative-filter denoise; recommend
        # reducing GraXpert strength first, downstream BM3D sigma second.
        if area > max_area_frac * 1.5:
            suggestions.append({
                "parameter": "run_preset.sh:DENOISE_STRENGTH (GraXpert)",
                "action":    "reduce",
                "from_value":"0.25 (typical)",
                "to_value":  "0.10-0.15",
                "rationale": f"puddle area {area*100:.1f}% >> threshold {max_area_frac*100:.1f}%; upstream AI denoise is producing patches"
            })
        elif largest > max_largest * 1.5:
            suggestions.append({
                "parameter": "cluster_finish.py:STAR_BG_BM3D_SIGMA",
                "action":    "reduce",
                "from_value":"0.08 (default)",
                "to_value":  "0.02-0.04",
                "rationale": f"largest puddle {largest} px suggests downstream BM3D is clumping"
            })
        else:
            suggestions.append({
                "parameter": "dither injection (cluster_finish.py end-of-pipeline)",
                "action":    "add",
                "from_value":"none",
                "to_value":  "±0.006 uniform noise on Y<0.25 pixels",
                "rationale": "moderate excess puddling — dither fragments large patches into small ones without heavy denoise re-tuning"
            })
    return {
        "gate":         "puddle_gate",
        "passed":       bool(passed),
        "verdict":      "PASS" if passed else "FAIL",
        "measurements": {
            "puddle_area_frac":  round(area, 4),
            "largest_puddle_px": largest,
            "total_puddles":     stats["total_puddles"],
        },
        "thresholds": {
            "max_puddle_area_frac":  max_area_frac,
            "max_largest_puddle_px": max_largest,
        },
        "suggestions": suggestions,
    }


def sky_neutrality_gate(rgb: np.ndarray, config: dict) -> dict:
    """Fail if dark sky is not R=G=B neutral (per DESIGN_NOTES sky-neutrality rule)."""
    max_rb_delta = config.get("max_dark_rb_delta", 0.005)
    max_rg_delta = config.get("max_dark_rg_delta", 0.005)
    s = sky_stats(rgb)
    R, G, B = s["dark_r"], s["dark_g"], s["dark_b"]
    rb = abs(R - B)
    rg = abs(R - G)
    gb = abs(G - B)
    passed = rb <= max_rb_delta and rg <= max_rg_delta and gb <= max_rg_delta
    suggestions = []
    if not passed:
        # Determine which channel is off and by how much
        if R - B > max_rb_delta:
            suggestions.append({
                "parameter": "cluster_finish.py:WARM_MULT",
                "action":    "reduce warm shift",
                "from_value":"(1.10, 1.00, 0.90)",
                "to_value":  f"(~{1.0 + (R-B)*3:.2f}, 1.00, ~{1.0 - (R-B)*3:.2f})",
                "rationale": f"dark sky R-B = +{R-B:.4f} > {max_rb_delta}; already too warm, pull multiplier back"
            })
        elif B - R > max_rb_delta:
            suggestions.append({
                "parameter": "cluster_finish.py:WARM_MULT",
                "action":    "increase warm shift",
                "from_value":"(1.10, 1.00, 0.90)",
                "to_value":  f"(~{1.0 + (B-R)*3:.2f}, 1.00, ~{1.0 - (B-R)*3:.2f})",
                "rationale": f"dark sky R-B = {R-B:.4f} < -{max_rb_delta}; blue cast, boost warm correction"
            })
        elif rg > max_rg_delta or gb > max_rg_delta:
            suggestions.append({
                "parameter": "cluster_finish.py:WARM_MULT (G channel)",
                "action":    "adjust G channel multiplier",
                "from_value":"1.00 (G unchanged)",
                "to_value":  f"~{1.0 + (R+B)/2 - G:.3f}",
                "rationale": f"green cast: R-G={R-G:+.4f}, G-B={G-B:+.4f}"
            })
    return {
        "gate":         "sky_neutrality_gate",
        "passed":       bool(passed),
        "verdict":      "PASS" if passed else "FAIL",
        "measurements": {
            "dark_r": round(R, 4), "dark_g": round(G, 4), "dark_b": round(B, 4),
            "r_minus_b": round(R - B, 4),
            "r_minus_g": round(R - G, 4),
            "g_minus_b": round(G - B, 4),
        },
        "thresholds": {
            "max_dark_rb_delta": max_rb_delta,
            "max_dark_rg_delta": max_rg_delta,
        },
        "suggestions": suggestions,
    }


def stretch_headroom_gate(rgb: np.ndarray, config: dict) -> dict:
    """Measure sky-Y vs signal-Y separation to predict brightness-transform safety.

    Key metric for whether Hubble D (bp=0.11, gamma=0.5) or similar aggressive
    brightness curves will amplify sky-noise into visible artifacts (which is
    exactly what iter 38 → iter 39 diagnostics revealed).

    Computes:
      - sky_p95:      95th percentile of dark-sky Y — where sky "reaches up to"
      - signal_p5:    5th percentile of signal Y — where signal "starts"
      - gap:          signal_p5 - sky_p95
      - safe_bp:      recommended black_point for a subsequent Hubble curve
                      (sits between sky_p99 and signal_p1 with margin)
    """
    min_gap = config.get("min_stretch_gap", 0.05)
    sky_max_y = config.get("sky_max_y", 0.15)   # Y below this = definitely sky
    signal_min_y = config.get("signal_min_y", 0.25)  # Y above this = definitely signal
    margin = config.get("safe_bp_margin", 0.010)

    Y = luminance(rgb)
    sky_mask = Y < sky_max_y
    signal_mask = Y > signal_min_y

    # Guard against masks being empty
    if sky_mask.sum() < 1000 or signal_mask.sum() < 100:
        return {
            "gate": "stretch_headroom_gate",
            "passed": False,
            "verdict": "FAIL",
            "measurements": {"error": "insufficient sky or signal pixels for measurement"},
            "thresholds": {"min_stretch_gap": min_gap},
            "suggestions": [{
                "parameter": "n/a", "action": "recompute", "from_value": "", "to_value": "",
                "rationale": "image histogram is too concentrated to distinguish sky from signal — check stretch stage",
            }],
        }

    sky_p95 = float(np.percentile(Y[sky_mask], 95))
    sky_p99 = float(np.percentile(Y[sky_mask], 99))
    signal_p1 = float(np.percentile(Y[signal_mask], 1))
    signal_p5 = float(np.percentile(Y[signal_mask], 5))
    gap = signal_p5 - sky_p95
    safe_bp = sky_p99 + margin

    passed = gap >= min_gap
    suggestions = []
    if not passed:
        if gap < 0:
            suggestions.append({
                "parameter": "stretch stage (autostretch + GHT)",
                "action":    "re-tune stretch to separate sky from signal",
                "from_value":"current stretch produces overlap",
                "to_value":  f"aim for signal_p5 > sky_p95 + 0.05 (currently gap = {gap:+.4f})",
                "rationale": "sky and signal Y ranges OVERLAP — a black-point crush would eat signal, a gamma boost would amplify sky noise",
            })
        else:
            suggestions.append({
                "parameter": "upstream denoise (GraXpert)",
                "action":    "increase strength moderately",
                "from_value":"0.10 (iter 39A)",
                "to_value":  "0.20-0.25",
                "rationale": f"gap {gap:.4f} < {min_gap} — sky std is wide enough to overlap signal. More upstream denoise tightens sky std.",
            })
        suggestions.append({
            "parameter": "brightness_transform:black_point (Hubble D)",
            "action":    "use suggested safe_bp",
            "from_value":"0.11 (default)",
            "to_value":  f"{safe_bp:.3f}",
            "rationale": f"safe_bp = sky_p99 ({sky_p99:.3f}) + margin ({margin}) = {safe_bp:.3f}; crushing above this crushes noise but not signal",
        })

    return {
        "gate":         "stretch_headroom_gate",
        "passed":       bool(passed),
        "verdict":      "PASS" if passed else "FAIL",
        "measurements": {
            "sky_p95":    round(sky_p95, 4),
            "sky_p99":    round(sky_p99, 4),
            "signal_p1":  round(signal_p1, 4),
            "signal_p5":  round(signal_p5, 4),
            "gap":        round(gap, 4),
            "safe_bp":    round(safe_bp, 4),
        },
        "thresholds": {
            "min_stretch_gap": min_gap,
            "sky_max_y":       sky_max_y,
            "signal_min_y":    signal_min_y,
        },
        "suggestions": suggestions,
    }


# Gate registry — pipeline_runner discovers gates via this dict
GATES = {
    "puddle":           puddle_gate,
    "sky_neutrality":   sky_neutrality_gate,
    "stretch_headroom": stretch_headroom_gate,
    "blotch":           blotch_gate,
}


# ── M3: mode detection + pre-processed probe ──────────────────────────────
#
# The pipeline supports three input modes:
#   STACK       — N sub-frames in FITS format, must be calibrated+registered+stacked
#   SINGLE_FIT  — one raw sub in FITS format, skip stacking, still process linearly
#   SINGLE_JPG  — one already-processed image (JPEG/TIFF/PNG). Skip most stages.
#
# `detect_mode` classifies by looking at the input path (dir vs file, extension,
# file count). `pre_processed_probe` looks at pixel distribution to decide if
# further processing would over-cook an already-processed image.

# Recognised extensions
FITS_EXTS  = {".fit", ".fits"}
LINEAR_EXTS = {".tif", ".tiff"}
DISPLAY_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def detect_mode(input_path) -> dict:
    """Classify input as stack | single_fit | single_jpg | single_tif | single_raw.

    Returns dict with:
        mode: one of "stack", "single_fit", "single_tif", "single_jpg", "empty"
        n_subs: file count if directory, 1 if single file
        extension: primary file extension
        pipeline_hint: which stages to enable/skip
    """
    from pathlib import Path
    p = Path(str(input_path)).expanduser()
    result = {
        "mode": "empty", "n_subs": 0, "extension": "",
        "input_path": str(p), "pipeline_hint": {},
    }
    if not p.exists():
        return result

    if p.is_dir():
        subs = sorted([f for f in p.iterdir()
                        if f.is_file() and f.suffix.lower() in FITS_EXTS])
        if len(subs) == 0:
            result["mode"] = "empty"
        elif len(subs) == 1:
            result["mode"] = "single_fit"
            result["extension"] = subs[0].suffix.lower()
            result["input_path"] = str(subs[0])
        else:
            result["mode"] = "stack"
            result["extension"] = subs[0].suffix.lower()
        result["n_subs"] = len(subs)
    else:
        ext = p.suffix.lower()
        result["extension"] = ext
        result["n_subs"] = 1
        if ext in FITS_EXTS:
            result["mode"] = "single_fit"
        elif ext in LINEAR_EXTS:
            result["mode"] = "single_tif"
        elif ext in DISPLAY_EXTS:
            result["mode"] = "single_jpg"
        else:
            result["mode"] = "empty"

    # Pipeline hints: which stages to skip
    hint = {}
    if result["mode"] == "stack":
        hint = {"skip_stages": []}
    elif result["mode"] == "single_fit":
        hint = {"skip_stages": ["link", "stack"]}
    elif result["mode"] == "single_tif":
        hint = {"skip_stages": ["link", "stack", "bge", "denoise"]}
    elif result["mode"] == "single_jpg":
        # Already-display-space JPEG — skip everything up to finish
        hint = {"skip_stages": ["link", "stack", "bge", "denoise", "render"]}
    result["pipeline_hint"] = hint
    return result


def pre_processed_probe(rgb: np.ndarray) -> dict:
    """Detect if an image has already been processed (stretched, black-point
    lifted, bit depth truncated). If so, downstream BGE/denoise/PCC should
    be skipped or softened to avoid over-cooking.

    Signals of pre-processing:
      1. Black point > 0.01 (raw data typically has near-zero blacks)
      2. No pixels at exact 0 (raw data has some by shot noise, unless
         processed)
      3. Highly non-linear histogram (mode near midtones = stretched)
      4. Bit depth truncation (Y values quantized to 8-bit steps)

    Returns dict with per-signal flags + a composite is_pre_processed bool.
    """
    Y = luminance(rgb)
    signals = {}

    # 1. Black point
    y_p1 = float(np.percentile(Y, 1))
    signals["black_point_lifted"] = y_p1 > 0.01
    signals["y_p1"] = round(y_p1, 4)

    # 2. Fraction at exactly 0
    zero_frac = float((Y < 1/255).sum() / Y.size)
    signals["no_true_black"] = zero_frac < 0.0001
    signals["zero_pixel_frac"] = round(zero_frac, 6)

    # 3. Histogram mode location — stretched images have mode in mid-tones
    #    while raw astro data has mode near black.
    hist, bin_edges = np.histogram(Y, bins=256, range=(0, 1))
    mode_bin = int(np.argmax(hist))
    mode_y = float(bin_edges[mode_bin])
    signals["mode_y"] = round(mode_y, 3)
    signals["mode_in_midtones"] = mode_y > 0.05

    # 4. Bit-depth truncation: measure Y quantization step
    #    A 16-bit image has ~65k unique Y values in a natural sky patch.
    #    An 8-bit image has ~256 at most, usually much less in dim regions.
    y_uint8 = (Y * 255).astype(np.uint8)
    unique_vals = np.unique(y_uint8[Y < 0.5])  # dim region
    signals["n_unique_dim_values"] = int(len(unique_vals))
    signals["bit_depth_truncated"] = len(unique_vals) < 40  # heuristic

    # Composite verdict: pre-processed if ≥2 signals agree
    flags = [signals["black_point_lifted"], signals["no_true_black"],
             signals["mode_in_midtones"], signals["bit_depth_truncated"]]
    signals["is_pre_processed"] = sum(flags) >= 2
    signals["n_signals_positive"] = sum(flags)
    return signals


# Extend GATES with the M3 mode-detection stubs (they behave as gates that
# always PASS but emit diagnostic info; pipeline_runner treats their output
# specially — it uses it to plan the pipeline, not to gate).
def mode_gate(rgb: np.ndarray, config: dict) -> dict:
    """Reports pre-processing probe as an informational (always-pass) gate."""
    probe = pre_processed_probe(rgb)
    return {
        "gate":         "mode_gate",
        "passed":       True,  # informational — never fails
        "verdict":      "INFO",
        "measurements": probe,
        "thresholds":   {},
        "suggestions":  [] if not probe["is_pre_processed"] else [{
            "parameter": "pipeline mode",
            "action":    "consider single-image mode",
            "from_value":"stack",
            "to_value":  "single_jpg",
            "rationale": f"probe detected pre-processing "
                        f"({probe['n_signals_positive']}/4 signals positive)",
        }],
    }


GATES["mode"] = mode_gate


# ── CLI ────────────────────────────────────────────────────────────────────

def _main() -> int:
    if len(sys.argv) < 2:
        print(__doc__.split("\n\n")[0])
        print("Commands: puddles blotchiness chroma stats align zoom-grid", file=sys.stderr)
        return 2
    cmd = sys.argv[1]
    if cmd == "puddles":
        for p in sys.argv[2:]:
            rgb = load_rgb(p)
            _, stats = find_puddles(rgb)
            print(f"{Path(p).name}: {stats['total_puddles']} puddles, "
                  f"{stats['puddle_area_frac']*100:.1f}% area, "
                  f"largest={stats['largest_puddle_px']}px")
    elif cmd == "blotchiness":
        iter_p, bench_p = sys.argv[2], sys.argv[3]
        cmp = blotchiness_compare(load_rgb(iter_p), load_rgb(bench_p))
        print(f"  resample: downsampled {cmp['downsampled']} "
              f"(factor {cmp['resample_factor']:.3f}, "
              f"iter {cmp['iter_shape']} → bench {cmp['bench_shape']} "
              f"→ common {cmp['common_shape']})")
        for k, r in cmp["ratios"].items():
            print(f"  {k}: iter={cmp['iter'][k]:.6f}  bench={cmp['bench'][k]:.6f}  ratio={r:.2f}x")
    elif cmd == "chroma":
        report = chroma_report(load_rgb(sys.argv[2]))
        for band, s in report.items():
            print(f"  Y {band}: n={s['n_px']}", end="")
            if not s.get("skipped"):
                print(f"  R-B={s['r_minus_b']:+.4f}  Cb Δ{s['cb_delta']:+.4f}  Cr Δ{s['cr_delta']:+.4f}")
            else:
                print("  (skipped)")
    elif cmd == "stats":
        s = sky_stats(load_rgb(sys.argv[2]))
        for k, v in s.items():
            print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
    elif cmd == "align":
        b = load_rgb(sys.argv[3]); i = load_rgb(sys.argv[2])
        _, info = star_align(b, i)
        for k, v in info.items():
            print(f"  {k}: {v}")
    elif cmd == "zoom-grid":
        b = load_rgb(sys.argv[3]); i = load_rgb(sys.argv[2])
        aligned, _ = star_align(b, i)
        out_path = sys.argv[4] if len(sys.argv) > 4 else Path(sys.argv[2]).with_suffix(".zoom.png")
        h, w = i.shape[:2]
        render_zoom_grid(aligned, i, sky_cx=w//4, sky_cy=h//2,
                         out_path=out_path, iter_label=Path(sys.argv[2]).stem)
        print(f"saved {out_path}")
    else:
        print(f"unknown command: {cmd}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
