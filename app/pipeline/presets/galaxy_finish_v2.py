#!/usr/bin/env python3
"""
galaxy_finish_v2.py — post-stretch conditioning for extended galaxies.

Fundamentally different from galaxy_finish.py (v1) which inherited the
cluster/nebula chroma neutralization stage. On extended objects like M31
that stage destroys the bulge color gradient and desaturates every bright
star. This v2 replaces the entire pipeline based on the standard
PixInsight/Siril galaxy workflow (see research notes in DESIGN_NOTES.md).

Order (all masked):
  1. Body mask       — luminance-thresholded galaxy extent + soft edge
  2. Star mask       — for use in halo-fit avoidance and later sharpening
  3. Halo subtract   — per-channel wide-blur estimate on avoidance region,
                       subtract weighted by (1 - body_mask). Preserves color
                       because R, G, B are fit independently.
  4. HDR compress    — local-mean division on Y, applied ONLY inside body
                       AND above a range threshold. Preserves bulge detail.
  5. Sky denoise     — BM3D on Y<0.20 pixels outside body.

Deliberately NOT included (all present in v1, all wrong for galaxies):
  - Chroma neutralization (desaturates extended emission and star halos)
  - Global highlight compression (flattens bulge shoulder detail)
  - Shadow lift (creates non-smooth transitions at MAX_Y boundary)
  - Star brighten (galaxies have embedded stars, cannot separate safely)

Env vars (defaults chosen for M31; tune per target via env in preset yaml):
  GALAXY_HALO_STRENGTH         halo subtract fraction (0=off, 1=full)  [0.9]
  GALAXY_HALO_BLUR_SIGMA       gaussian sigma for halo estimate (px)   [100]
  GALAXY_HDR_THRESHOLD         Y above which HDR compression applies   [0.75]
  GALAXY_HDR_STRENGTH          local-mean division strength (0=off)    [0.3]
  GALAXY_HDR_SIGMA_LARGE       large-scale sigma for local mean (px)   [40]
  GALAXY_BODY_THRESH_MARGIN    Y above sky-floor that counts as body   [0.04]
  GALAXY_BODY_DILATE_PX        dilation iterations for body mask       [15]
  GALAXY_BODY_EDGE_SIGMA       soft-edge gaussian for body mask (px)   [25]
  GALAXY_SKY_DENOISE_SIGMA     BM3D sigma on sky pixels (0=off)        [0.030]
  GALAXY_SKY_DENOISE_MAX_Y     upper Y for sky-denoise mask            [0.20]
  GALAXY_DEBUG_SAVE_MASKS      if 1, save mask visualisations           [0]

Usage:
    galaxy_finish_v2.py <input.jpg> <output.jpg>
"""
from __future__ import annotations
import os
import sys
from pathlib import Path

def _env(name: str, default):
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    try:
        if isinstance(default, bool):
            return v.lower() in ("1", "true", "yes")
        if isinstance(default, int):
            return int(float(v))
        if isinstance(default, float):
            return float(v)
    except (ValueError, TypeError):
        return default
    return v


import numpy as np
from PIL import Image
from scipy.ndimage import (median_filter, gaussian_filter, binary_dilation,
                            maximum_filter, label, center_of_mass)
try:
    import bm3d
except ImportError:
    bm3d = None
try:
    from astropy.io import fits
except ImportError:
    fits = None


def read_input(path: Path) -> tuple[np.ndarray, bool]:
    """Read RGB from FIT (raw linear stack), TIFF (post-stretch 16-bit
    from Siril), or JPG/PNG (post-stretch 8-bit).

    Returns (rgb_float32_HWC, is_linear). is_linear=True means the
    pipeline should apply its own stretch. For TIFF/JPG (already stretched)
    is_linear=False and the pipeline goes straight to masking + halo.

    TIFF is the recommended input for galaxies where we want Siril's
    calibration + stretch but need 16-bit precision to avoid quantization
    steps that cause brightness-continuity artefacts in the JPG path.
    """
    suffix = path.suffix.lower()
    if suffix in (".fit", ".fits"):
        if fits is None:
            raise ImportError("astropy required to read FIT — pip install astropy")
        with fits.open(path) as h:
            data = h[0].data
        if data.ndim == 3 and data.shape[0] in (1, 3):
            rgb = np.transpose(data, (1, 2, 0)).astype(np.float32)
        elif data.ndim == 3 and data.shape[-1] in (1, 3):
            rgb = data.astype(np.float32)
        elif data.ndim == 2:
            rgb = np.stack([data.astype(np.float32)] * 3, axis=-1)
        else:
            raise ValueError(f"Unsupported FIT shape {data.shape}")
        if rgb.shape[-1] == 1:
            rgb = np.repeat(rgb, 3, axis=-1)
        rgb = np.clip(rgb, 0.0, None)
        if rgb.max() > 1.5:
            rgb = rgb / rgb.max()
        return rgb, True
    elif suffix in (".tif", ".tiff"):
        # 16-bit TIFF from Siril: post-stretched, already visible, but
        # 65,536 levels — no 8-bit quantization steps
        im = Image.open(path)
        arr = np.asarray(im)
        if arr.dtype == np.uint16:
            rgb = arr.astype(np.float32) / 65535.0
        elif arr.dtype == np.uint8:
            rgb = arr.astype(np.float32) / 255.0
        else:
            rgb = arr.astype(np.float32)
            if rgb.max() > 1.5:
                rgb = rgb / rgb.max()
        if rgb.ndim == 2:
            rgb = np.stack([rgb] * 3, axis=-1)
        elif rgb.shape[-1] == 4:  # RGBA → RGB
            rgb = rgb[..., :3]
        return rgb, False
    else:
        im = Image.open(path)
        if im.mode != "RGB":
            im = im.convert("RGB")
        rgb = np.asarray(im, dtype=np.float32) / 255.0
        return rgb, False


def stretch_linear(rgb: np.ndarray, stretch_a: float,
                     bg_subtract: bool = True) -> tuple[np.ndarray, dict]:
    """Take linear-space RGB and produce a nonlinear stretched result.

    Uses MTF (Midtones Transfer Function) — Siril/PixInsight's standard
    astro stretch. Simpler and better-conditioned than asinh for images
    where most pixels are near zero.

    Steps:
      1. Per-channel BG subtract: sky lands at 0 per channel.
      2. Auto-set black point at N sigma below sky mean (clips residual
         negatives) and midtone `m` so the sky median maps to Y≈0.10.
      3. MTF on Y (luminance) only:
           y = (m-1)·x / ((2m-1)·x - m)
         Then scale R/G/B by Y_new/Y_old so colour balance is preserved.
         This is exactly what PixInsight's MaskedStretch does.

    `stretch_a` overrides the target midtone Y (default target Y=0.10
    for sky). Not used with MTF directly — kept in env var for
    compatibility; the actual midtone is derived automatically.
    """
    stats = {}
    Y_lin = luminance(rgb)
    sky_thr_lin = float(np.percentile(Y_lin, 25))
    stats["sky_thr_lin"] = sky_thr_lin

    # 1. Per-channel BG subtract — sky at 0 per channel
    if bg_subtract:
        sky_pix = Y_lin < sky_thr_lin
        sky_floor_ch = np.zeros(3)
        for c in range(3):
            sky_floor_ch[c] = float(np.median(rgb[..., c][sky_pix]))
            rgb[..., c] = np.maximum(rgb[..., c] - sky_floor_ch[c], 0.0)
        stats["sky_floor_ch"] = sky_floor_ch.tolist()

    # 2. Per-channel peak normalize — this handles color balance in one
    # step. Each channel's 99.99%ile becomes 1.0. Since the bulge core
    # is the brightest thing in every channel (saturated in original
    # capture), this brings channels to a common bright reference.
    peak_ch = np.zeros(3)
    for c in range(3):
        peak_ch[c] = float(np.percentile(rgb[..., c], 99.99))
        if peak_ch[c] > 0:
            rgb[..., c] = np.clip(rgb[..., c] / peak_ch[c], 0.0, 1.0)
    stats["peak_ch"] = peak_ch.tolist()

    # 3. MTF stretch on luminance with a fixed midtone that matches
    # what Siril produces on typical astro images. m=0.075 gives:
    #   x=0.01 (sky) → y=0.11
    #   x=0.05 (arm) → y=0.39
    #   x=0.90 (bulge) → y=0.99
    # Scale RGB by Y_new/Y_old so per-channel colour is preserved.
    m = float(stretch_a) if 0.01 <= stretch_a <= 0.5 else 0.075

    def mtf(x, m):
        num = (m - 1.0) * x
        den = (2.0 * m - 1.0) * x - m
        return np.divide(num, den, out=np.zeros_like(x), where=(den != 0))

    Y_lin_norm = luminance(rgb)
    Y_new = mtf(Y_lin_norm, m)
    scale = np.where(Y_lin_norm > 1e-6, Y_new / np.maximum(Y_lin_norm, 1e-6), 1.0)
    out = np.clip(rgb * scale[..., None], 0.0, 1.0)
    stats["mtf_m"] = m
    stats["stretch_a"] = stretch_a
    return out.astype(np.float32), stats


def luminance(rgb: np.ndarray) -> np.ndarray:
    return (0.2126 * rgb[..., 0] +
            0.7152 * rgb[..., 1] +
            0.0722 * rgb[..., 2]).astype(np.float32)


def build_body_mask(rgb: np.ndarray, thresh_margin: float,
                     dilate_iters: int, edge_sigma: float) -> np.ndarray:
    """Threshold + connected-component to isolate the galaxy body.

    Both bugs from earlier iterations:
      1. Star spikes fooling the median filter — leaves stars in body_mask
      2. Diffuse fog raising local sky above threshold in far-field regions
         with clustered stars — leaves entire fog patches in body_mask

    Fix approach:
      A. Suppress bright stars via local sky substitution (kills bug #1)
      B. Threshold, then take only the CONNECTED COMPONENT containing the
         brightest pixel — this is the galaxy. Everything else with the
         same threshold-crossing but disconnected from the bulge (fog
         patches around clustered stars) is dropped (kills bug #2)
    """
    Y = luminance(rgb)
    sky_floor = float(np.percentile(Y, 25))

    # A. Star suppression before threshold
    bright = Y > 0.4
    bright_wide = binary_dilation(bright, iterations=6)
    non_bright = (~bright_wide).astype(np.float32)
    Y_local = gaussian_filter(Y * non_bright, sigma=30)
    W_local = gaussian_filter(non_bright, sigma=30)
    Y_sky_est = Y_local / np.maximum(W_local, 0.02)
    Y_no_stars = np.where(bright_wide, Y_sky_est, Y).astype(np.float32)
    Y_smooth = median_filter(Y_no_stars, size=9)

    # B. Threshold + connected-component isolate to the galaxy body
    body_bin = (Y_smooth > sky_floor + thresh_margin)
    labels, n_labels = label(body_bin)
    if n_labels == 0:
        return np.zeros_like(Y, dtype=np.float32)
    # Pick the connected component containing the brightest pixel in the
    # star-suppressed image (the galaxy bulge).
    peak_y, peak_x = np.unravel_index(np.argmax(Y_no_stars), Y_no_stars.shape)
    peak_label = int(labels[peak_y, peak_x])
    if peak_label == 0:
        # Peak isn't above threshold; fall back to largest component
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        peak_label = int(np.argmax(sizes))
    body_bin = (labels == peak_label).astype(np.float32)
    body_bin = binary_dilation(body_bin, iterations=dilate_iters).astype(np.float32)
    body_soft = gaussian_filter(body_bin, sigma=edge_sigma)
    return np.clip(body_soft, 0.0, 1.0)


def build_star_mask(Y: np.ndarray, body_mask: np.ndarray,
                     min_prom: float = 0.03,
                     dilate_iters: int = 12,
                     abs_Y_thresh: float = 0.60) -> np.ndarray:
    """Detect ALL bright objects for use in halo-fit avoidance AND
    subtract-application protection.

    Two-part detection:
    1. Prominence-based (Y - median > min_prom) — catches non-saturated stars
    2. Absolute-Y threshold (Y > abs_Y_thresh) — catches SATURATED stars
       whose neighbourhood is also saturated (prominence = 0 there)

    Body pixels are EXCLUDED — the galaxy bulge would otherwise all count
    as "star". `body_mask` is subtracted so only pixels outside the galaxy
    body qualify as stars.

    The mask is dilated WIDE (default 12 iterations = ~24 px) because
    bright saturated stars have PSF wings that extend far beyond their
    centre. Over-masking stars is safer than under-masking.
    """
    # Wider median (15px) rejects the star's own pixels from the
    # local reference — a 5-pixel star only fills 25 of a 15×15
    # window's 225 pixels, so median = surrounding value, and
    # prominence rises even for stars up to ~7 px wide. Narrow
    # (size=5) median failed for stars embedded in bright regions
    # because the star's own bright pixels dominated the small window.
    Y_med = median_filter(Y, size=15)
    prom = Y - Y_med
    local_max = maximum_filter(Y, size=5) == Y
    # Prominence-based stars are body-agnostic: a point-like source in
    # the galaxy disk is still a foreground star and needs the same
    # protection as one in the sky.
    stars_prom = (prom > min_prom) & local_max
    # Absolute-Y threshold IS body-excluded: otherwise the bulge itself
    # (bright extended structure) would count as a star.
    stars_abs = (Y > abs_Y_thresh) & (body_mask < 0.30)
    stars = stars_prom | stars_abs
    return binary_dilation(stars, iterations=dilate_iters)


def halo_subtract(rgb: np.ndarray, body_mask: np.ndarray,
                    star_mask: np.ndarray, blur_sigma: float,
                    strength: float,
                    galaxy_center: tuple = None) -> tuple[np.ndarray, dict]:
    """Per-channel diffuse halo subtraction — STAR-AWARE both ways.

    The halo estimate is computed from pixels that are neither in the
    body mask nor in the (wide-dilated) star mask. Star wing light is
    therefore not in the estimate.

    Subtraction is then applied ONLY to pixels that are outside the body
    AND outside the star mask. Stars themselves are untouched — no
    donut artifacts, no per-channel differential dimming on saturated
    star cores.

    An additional per-pixel safety cap ensures the subtracted amount
    can never exceed the pixel's own brightness above the local sky
    floor. This prevents any bright pixel that slipped through the
    star mask from being crushed below sky level.
    """
    star_float = star_mask.astype(np.float32)
    avoid_mask = 1.0 - np.maximum(body_mask, star_float)
    weight_blur = gaussian_filter(avoid_mask, sigma=blur_sigma)
    # Apply weight: outside body AND outside stars. Ramp softly at star edges
    # so we don't introduce a sharp boundary right next to a star.
    star_soft = gaussian_filter(star_float, sigma=3.0)
    apply_weight = np.clip(1.0 - body_mask - star_soft, 0.0, 1.0)

    # Far-corner mask: pixels far from the galaxy AND well away from any
    # detected source. Used to measure the TRUE sky level per channel so
    # sky_target isn't influenced by residual halo.
    # Also compute a distance-based falloff so subtract tapers to zero
    # beyond r=1500 — user directive: crush halo, don't crush true sky.
    if galaxy_center is not None:
        cy, cx = galaxy_center
        yy, xx = np.mgrid[0:rgb.shape[0], 0:rgb.shape[1]]
        d_center = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        far = d_center > 1500
        far_sky = far & (avoid_mask > 0.9)
        # Full weight for r<1300, ramp to 0 by r=1800
        far_falloff = np.clip((1800.0 - d_center) / 500.0, 0.0, 1.0)
        apply_weight = apply_weight * far_falloff
    else:
        far_sky = avoid_mask > 0.95

    out = rgb.copy()
    stats = {}
    for c, name in enumerate("RGB"):
        ch = rgb[..., c]
        # Halo estimate: wide blur of masked channel, normalized by mask weight
        masked = ch * avoid_mask
        blurred = gaussian_filter(masked, sigma=blur_sigma)
        halo_est = blurred / np.maximum(weight_blur, 0.02)
        # Post-smooth to kill body-edge spikes (0/0 division artefacts)
        halo_est = gaussian_filter(halo_est, sigma=30.0)
        # True sky level: measure directly from far corners, NOT halo_est
        # (halo_est in near-field is contaminated by the halo itself)
        if far_sky.any():
            sky_target = float(np.median(ch[far_sky]))
        else:
            sky_target = float(np.percentile(halo_est, 5))
        excess = np.maximum(halo_est - sky_target, 0.0)
        # Brightness-based signal protection: any pixel significantly
        # above sky is REAL SIGNAL (arm, star wing, PSF halo) and must
        # not be subtracted from. Halo is by definition dim — it never
        # reaches more than ~2× sky level.
        signal = np.clip((ch - sky_target) / 0.20, 0.0, 1.0)
        signal_protect = 1.0 - signal
        subtract = excess * apply_weight * strength * signal_protect
        # Safety cap: never subtract more than (pixel - sky_target) * 0.9
        max_sub = np.maximum(ch - sky_target, 0.0) * 0.9
        subtract = np.minimum(subtract, max_sub)
        out[..., c] = np.clip(ch - subtract, 0.0, 1.0)
        stats[name] = {
            "sky_target": sky_target,
            "halo_excess_max": float(excess.max()),
            "mean_subtract_applied": float(
                (subtract * (apply_weight > 0.01)).sum() /
                max((apply_weight > 0.01).sum(), 1.0)),
        }
    return out.astype(np.float32), stats


def local_contrast_enhance(rgb: np.ndarray, body_mask: np.ndarray,
                             amount: float, sigma_small: float = 3.0,
                             sigma_large: float = 40.0) -> tuple[np.ndarray, dict]:
    """Wavelet-style local contrast enhancement (LCE) on the body region.

    Unsharp-mask difference between a small-scale and large-scale blur of
    luminance. Adds MID-SCALE structure (arms, dust lanes) without touching
    fine noise or global brightness. Applied as a Y-only adjustment with
    per-channel rescale to preserve colour.

    `amount` = 0 disables, 0.15 subtle, 0.30 revealing. Anything above 0.5
    starts looking overprocessed (against the [[feedback_galaxy_restraint_check]]
    Seestar reference).
    """
    if amount <= 0:
        return rgb.astype(np.float32), {"applied": False}
    Y = luminance(rgb)
    Y_small = gaussian_filter(Y, sigma=sigma_small)
    Y_large = gaussian_filter(Y, sigma=sigma_large)
    # Difference = mid-scale structure (arms, dust lanes, HII regions).
    # Positive where the local mean drops (dust lane between arms → dark → after LCE brighter differential).
    # Actually: high-freq (small_blur) minus low-freq (large_blur) picks up structure at scales
    # between sigma_small and sigma_large.
    detail = Y_small - Y_large
    # Only enhance inside the body — the sky doesn't need LCE and would just amplify noise
    Y_new = np.clip(Y + amount * detail * body_mask, 0.0, 1.0)
    scale = np.where(Y > 1e-6, Y_new / np.maximum(Y, 1e-6), 1.0)
    out = np.clip(rgb * scale[..., None], 0.0, 1.0).astype(np.float32)
    return out, {
        "applied": True,
        "amount": amount,
        "detail_max": float(detail.max()),
        "detail_std_in_body": float(detail[body_mask > 0.5].std()) if (body_mask > 0.5).any() else 0.0,
    }


def hdr_compress_masked(rgb: np.ndarray, body_mask: np.ndarray,
                          threshold: float, strength: float,
                          sigma_large: float,
                          star_mask: np.ndarray = None) -> tuple[np.ndarray, dict]:
    """Local-mean-division HDR compression, masked to bulge only.

    Uses the multiscale-inspired approach: compute a large-scale local mean
    of Y, then divide by that mean where Y is above `threshold` AND inside
    the body mask. Range mask ramps from 0 at threshold to 1 at threshold+0.1
    so no hard boundary is introduced.

    Applied Y-only (via luminance scaling) so R/G/B ratio is preserved — the
    warm bulge stays warm, just less blown out.

    strength=0.3 compresses lightly; strength=0.6 is aggressive.
    """
    if strength <= 0:
        return rgb.astype(np.float32), {"applied": False}
    Y = luminance(rgb)
    # Range mask: 0 below threshold, ramps to 1 at threshold + 0.10
    range_mask = np.clip((Y - threshold) / 0.10, 0.0, 1.0)
    apply_weight = range_mask * body_mask
    # Exclude stars: a bright foreground star embedded in the galaxy
    # disk region shouldn't get its Y compressed just because it happens
    # to sit inside the body mask.
    if star_mask is not None:
        apply_weight = apply_weight * (1.0 - star_mask.astype(np.float32))
    if apply_weight.max() < 0.01:
        return rgb.astype(np.float32), {"applied": False, "reason": "no eligible pixels"}
    # Local mean at large scale — reference for compression
    Y_local = gaussian_filter(Y, sigma=sigma_large)
    # Compression: Y_new = Y / (Y_local + eps) ** alpha, then re-scale so
    # the reference remains at Y_local
    alpha = strength
    Y_ratio = Y / np.maximum(Y_local, 0.01)
    Y_ratio_comp = np.power(Y_ratio, 1.0 - alpha)
    Y_new = Y_local * Y_ratio_comp
    # Blend by apply_weight so only bulge-highlights get compressed
    Y_final = Y + apply_weight * (Y_new - Y)
    # Clamp — never brighten (safety), and never below 50% of original
    Y_final = np.clip(Y_final, Y * 0.5, Y)
    scale = np.where(Y > 1e-6, Y_final / np.maximum(Y, 1e-6), 1.0)
    out = np.clip(rgb * scale[..., None], 0.0, 1.0).astype(np.float32)
    return out, {
        "applied": True,
        "eligible_pixels": int((apply_weight > 0.01).sum()),
        "peak_Y_before": float(Y.max()),
        "peak_Y_after": float(Y_final.max()),
    }


def sky_denoise(rgb: np.ndarray, body_mask: np.ndarray,
                  max_Y: float, sigma: float) -> tuple[np.ndarray, dict]:
    """BM3D on sky pixels (Y < max_Y AND outside body). Sky-only, so no
    galaxy detail is smoothed. Uses same pattern as cluster_finish."""
    if sigma <= 0 or bm3d is None:
        return rgb.astype(np.float32), {"applied": False}
    Y = luminance(rgb)
    sky_pix = (Y < max_Y) & (body_mask < 0.10)
    if sky_pix.mean() < 0.01:
        return rgb.astype(np.float32), {"applied": False, "reason": "too few sky pixels"}
    # BM3D on the full image, then blend by sky_pix mask
    denoised = np.stack([
        bm3d.bm3d(rgb[..., c].astype(np.float32), sigma_psd=sigma)
        for c in range(3)
    ], axis=-1).astype(np.float32)
    mask_soft = gaussian_filter(sky_pix.astype(np.float32), sigma=2.0)
    out = rgb * (1.0 - mask_soft[..., None]) + denoised * mask_soft[..., None]
    return out.astype(np.float32), {
        "applied": True,
        "sky_frac": float(sky_pix.mean()),
        "sigma": sigma,
    }


def main() -> int:
    if len(sys.argv) < 3:
        print("usage: galaxy_finish_v2.py <input> <output>", file=sys.stderr)
        return 1
    src = Path(sys.argv[1])
    dst = Path(sys.argv[2])

    rgb, is_linear = read_input(src)
    H, W = rgb.shape[:2]
    print(f"galaxy_finish_v2: input {W}x{H}  {'LINEAR FIT' if is_linear else 'STRETCHED JPG'}")

    STRETCH_A       = float(_env("GALAXY_STRETCH_A", 150.0))
    STRETCH_BG_SUB  = int(_env("GALAXY_STRETCH_BG_SUB", 1))

    # Own the stretch when starting from a linear FIT — do not trust an
    # externally-stretched JPG for extended galaxies. The pipeline needs
    # smooth control of the transfer curve to avoid the bulge-to-arm
    # continuity discontinuities that Siril's asinh+MTF leaves behind.
    if is_linear:
        rgb, stretch_stats = stretch_linear(rgb, STRETCH_A, bool(STRETCH_BG_SUB))
        print(f"  stretch: asinh a={stretch_stats['stretch_a']:.0f}  "
              f"bg_sub sky_thr={stretch_stats.get('sky_thr_lin', 0):.4f}")
        if "sky_floor_ch" in stretch_stats:
            sf = stretch_stats["sky_floor_ch"]
            print(f"  bg_sub sky_floor RGB: ({sf[0]:.4f}, {sf[1]:.4f}, {sf[2]:.4f})")
        pk = stretch_stats.get('peak_ch', [1,1,1])
        print(f"  post-stretch: peak_ch=({pk[0]:.4f},{pk[1]:.4f},{pk[2]:.4f})  "
              f"mtf_m={stretch_stats.get('mtf_m', 0.5):.4f}")

    HALO_STRENGTH   = float(_env("GALAXY_HALO_STRENGTH", 0.9))
    HALO_SIGMA      = float(_env("GALAXY_HALO_BLUR_SIGMA", 100.0))
    HDR_THRESHOLD   = float(_env("GALAXY_HDR_THRESHOLD", 0.75))
    HDR_STRENGTH    = float(_env("GALAXY_HDR_STRENGTH", 0.30))
    HDR_SIGMA_LARGE = float(_env("GALAXY_HDR_SIGMA_LARGE", 40.0))
    LCE_AMOUNT      = float(_env("GALAXY_LCE_AMOUNT", 0.0))
    LCE_SIGMA_SMALL = float(_env("GALAXY_LCE_SIGMA_SMALL", 3.0))
    LCE_SIGMA_LARGE = float(_env("GALAXY_LCE_SIGMA_LARGE", 40.0))
    BODY_MARGIN     = float(_env("GALAXY_BODY_THRESH_MARGIN", 0.04))
    BODY_DILATE     = int(_env("GALAXY_BODY_DILATE_PX", 15))
    BODY_EDGE       = float(_env("GALAXY_BODY_EDGE_SIGMA", 25.0))
    SKY_SIGMA       = float(_env("GALAXY_SKY_DENOISE_SIGMA", 0.030))
    SKY_MAX_Y       = float(_env("GALAXY_SKY_DENOISE_MAX_Y", 0.20))
    DEBUG_MASKS     = int(_env("GALAXY_DEBUG_SAVE_MASKS", 0))

    Y_in = luminance(rgb)
    sky_floor = float(np.percentile(Y_in, 25))
    print(f"  sky_floor Y (25%ile) = {sky_floor:.4f}")

    # 1. Body mask (connected component from brightest pixel)
    body = build_body_mask(rgb, BODY_MARGIN, BODY_DILATE, BODY_EDGE)
    print(f"  body_mask: coverage={body.mean()*100:.1f}%  max={body.max():.3f}")

    # Locate galaxy center: brightest pixel in the star-suppressed image.
    # Used by halo_subtract to distinguish near-halo from true far sky.
    body_bin = body > 0.5
    if body_bin.any():
        cy_g, cx_g = np.unravel_index(np.argmax(Y_in * body_bin), Y_in.shape)
        galaxy_center = (int(cy_g), int(cx_g))
        print(f"  galaxy center at ({cx_g}, {cy_g})")
    else:
        galaxy_center = (H // 2, W // 2)

    # 2. Star mask (body-aware, catches saturated stars via absolute Y)
    stars = build_star_mask(Y_in, body)
    print(f"  star_mask: {int(stars.sum())} pixels ({stars.mean()*100:.1f}%)")

    # 3. Halo subtract (the big win — the "fog" fix)
    if HALO_STRENGTH > 0:
        rgb, halo_stats = halo_subtract(rgb, body, stars, HALO_SIGMA,
                                          HALO_STRENGTH, galaxy_center)
        for ch in "RGB":
            s = halo_stats[ch]
            print(f"  halo {ch}: sky_target={s['sky_target']:.4f}  "
                  f"max_excess={s['halo_excess_max']:.4f}  "
                  f"mean_subtract={s['mean_subtract_applied']:.4f}")
    else:
        print("  halo_subtract: OFF")

    # 4a. Local contrast enhancement — reveals arm/dust-lane structure
    # in the body without changing global brightness. Skipped by default;
    # enable via GALAXY_LCE_AMOUNT for raw-input pipelines that need to
    # reveal disk structure the MTF stretch alone can't produce.
    if LCE_AMOUNT > 0:
        rgb, lce_stats = local_contrast_enhance(rgb, body, LCE_AMOUNT,
                                                  LCE_SIGMA_SMALL, LCE_SIGMA_LARGE)
        if lce_stats.get("applied"):
            print(f"  lce: amount={lce_stats['amount']:.2f}  "
                  f"detail_std={lce_stats['detail_std_in_body']:.4f}")

    # 4. HDR compression (masked to bulge, stars excluded)
    rgb, hdr_stats = hdr_compress_masked(rgb, body, HDR_THRESHOLD,
                                          HDR_STRENGTH, HDR_SIGMA_LARGE,
                                          star_mask=stars)
    if hdr_stats.get("applied"):
        print(f"  hdr_compress: pixels={hdr_stats['eligible_pixels']}  "
              f"peak {hdr_stats['peak_Y_before']:.3f}→{hdr_stats['peak_Y_after']:.3f}")
    else:
        print(f"  hdr_compress: skipped ({hdr_stats.get('reason', 'strength=0')})")

    # 5. Sky denoise
    rgb, sky_stats = sky_denoise(rgb, body, SKY_MAX_Y, SKY_SIGMA)
    if sky_stats.get("applied"):
        print(f"  sky_denoise: BM3D σ={sky_stats['sigma']:.3f} on "
              f"{sky_stats['sky_frac']*100:.1f}% of pixels")
    else:
        print(f"  sky_denoise: skipped ({sky_stats.get('reason', 'sigma=0')})")

    # Save
    out8 = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(out8).save(dst, quality=95, subsampling=1)
    print(f"galaxy_finish_v2: written → {dst}")

    # Optional mask viz for debugging
    if DEBUG_MASKS:
        dbg_dir = dst.parent
        Image.fromarray((body * 255).astype(np.uint8)).save(dbg_dir / f"{dst.stem}_bodymask.png")
        Image.fromarray((stars * 255).astype(np.uint8)).save(dbg_dir / f"{dst.stem}_starmask.png")
        print(f"  debug masks written to {dbg_dir}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
