#!/usr/bin/env python3
"""
Cluster finish: chroma-only YCbCr denoise + dark-sky chroma neutralization.

Extends nebula_finish.py's YCbCr chroma denoise with a second step that
forces the darkest 30% of pixels to zero chroma. This kills the residual
blue tint that iter 4 showed in the M56 sky — the wildfire-smoke shot's
atmospheric extinction leaves a blue cast that survives PCC + Siril's
per-channel denoise, and the standard YCbCr median+gaussian can only
smooth it, not eliminate it.

Since a cluster shot's dark regions are supposed to be pure black sky
(no diffuse structure to preserve), we can be aggressive: any pixel dim
enough to be sky just has its Cb and Cr snapped to neutral.

Usage:
    cluster_finish.py <input.jpg> <output.jpg>
"""
from __future__ import annotations
import os
import sys
from pathlib import Path

# ── M2: config overrides via env vars ─────────────────────────────────────
# The pipeline runner sets these before invoking cluster_finish.py so the
# tuning engine can adjust parameters without editing this file.
def _env(name: str, default):
    """Read env var override; coerce to same type as default."""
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
try:
    import imageio.v3 as iio
except ImportError:
    import imageio as iio                    # type: ignore
from PIL import Image
from scipy.ndimage import median_filter, gaussian_filter, grey_opening, maximum_filter, uniform_filter
try:
    import cv2       # for bilateral filter (edge-preserving smooth)
except ImportError:
    cv2 = None
try:
    import bm3d     # for collaborative-filter denoise — no clumping signature
except ImportError:
    bm3d = None

# Same params as nebula_finish.py — proven on M20 chroma noise.
MEDIAN_SIZE  = 9
GAUSSIAN_SIGMA = 5.5

# Iter 19: chroma neutralization NARROWED to Y<0.12 (was 0.25). Wider
# threshold was stripping colour from star halos + faint stars. Narrow
# threshold keeps colour visible everywhere except the true dark sky.
# Sky (Y ≈ 0.11) still fully neutralized. Any star pixel above 0.12
# keeps its natural colour → BM3D-flat sky + vibrant star field.
DARK_SKY_LUMINANCE_MAX = 0.12
DARK_SKY_BLEND_WIDTH   = 0.03

# Iter 9: warm-shift bumped. Iter 8 measured halo R-B = 0.0000 vs
# benchmark's +0.0139. Push R up more, B down more to close the gap.
# Still gentle enough not to make the image look tinted.
WARM_SHIFT = (+0.030, +0.000, -0.020)   # legacy additive shift; used only if WARM_MULT is None.
# Iter 32: multiplicative color correction. The wildfire-smoke atmospheric
# bias makes the blue channel proportionally hot — additive shift is
# helpless against multiplicative boost amplification. Instead we scale
# R up and B down BY RATIO. Applied AFTER above-sky boost so it fixes
# the boost-amplified imbalance directly.
# M2: individual R/G/B multipliers are env-overridable so tuning engine can
# adjust color balance without editing this file. Defaults unchanged.
WARM_MULT = (
    _env("WARM_MULT_R", 1.10),
    _env("WARM_MULT_G", 1.00),
    _env("WARM_MULT_B", 0.90),
)

# Iter 13 tool swap: bilateral filter → Non-Local Means (NLM).
#
# Why: bilateral is edge-preserving — it smooths LESS in regions with
# local features (near stars, near cluster edge) and MORE in empty sky.
# That's exactly wrong for our goal — the user's iter-11 feedback was
# "not perfectly uniform". NLM instead finds SIMILAR PATCHES across the
# whole image and averages them. Empty sky patches all match each other
# → uniformly averaged. Star pixels have no matching patches → left
# alone. Perfect uniformity in sky, edges intact.
#
# Params: h controls filter strength. h=10-15 typical for astro sky.
# templateWindowSize=7 (small local patch signature), searchWindowSize=21
# (searches a 21x21 area for similar patches).
NLM_H                 = 8      # denoising strength (unused when BM3D active)
NLM_TEMPLATE_WINDOW   = 7      # local patch size (px)
NLM_SEARCH_WINDOW     = 21     # search radius for matches (px)
NLM_STAR_MASK_Y       = 0.30   # Y > threshold → keep original (star region)
NLM_BLEND_WIDTH       = 0.08   # smooth transition

# Iter 18: BM3D (Block-Matching 3D) — the gold-standard classical denoiser
# that most modern learned denoisers were trained to imitate. Groups
# similar patches from across the image, filters them collaboratively in
# the DCT/wavelet transform domain, then aggregates back. Result: uniform
# noise reduction with NO patch-boundary artefacts, NO clumping.
# sigma_psd: noise standard deviation of the sky. Iter 16 sky stddev
# measured ~0.03 in Y — this is the natural setting.
BM3D_SIGMA            = 0.055  # iter 28: 0.045 → 0.055 for more upstream cleanup. BM3D scales gracefully.
BM3D_STAR_MASK_Y      = 0.30   # Y > threshold → keep original
BM3D_BLEND_WIDTH      = 0.08

# Iter 28: post-boost BM3D pass. The above-sky boost amplifies whatever
# sky noise sits in the ramp zone; this second pass smooths that
# amplified noise WITHOUT touching the now-brighter cluster/stars.
# Lower sigma than the pre-pass because boosted-sky noise is small.
BM3D_POST_SIGMA       = _env("BM3D_POST_SIGMA", 0.030)  # 0 disables the pass

# Iter 35: BM3D on Cb and Cr chroma channels. The Y-channel denoise
# was leaving visible blue/green chroma PATCHES in the sky glow region
# (Y > 0.12, above the dark-sky chroma neutralization threshold).
# Wildfire smoke leaves structured chroma noise that median+gaussian
# (nebula_finish.py style) misses. BM3D on Cb/Cr smooths those patches
# without touching star colours (chroma of star pixels is a small area
# with unique signature — BM3D leaves it as-is).
BM3D_CHROMA_SIGMA     = float(_env("BM3D_CHROMA_SIGMA", 0.008))
# Dropped from 0.020 → 0.008 default: heavier chroma BM3D was washing
# out star colors visibly (M56 cluster core reads "gray mush" instead of
# bluish/orange point stars). 0 disables the pass entirely.

# Iter 35 star-mask separation. Decouple stars/cluster from background:
#   1. background = grey_opening(Y, size N) — removes bright small
#      features (stars) via erode-then-dilate. Cluster core survives
#      if larger than the SE; individual bright stars vanish.
#   2. stars = Y - background — the "star only" layer.
#   3. denoise background aggressively (bigger BM3D sigma, no worries
#      about touching stars because they're not in this layer).
#   4. recombine: Y_final = background_denoised + stars.
# Result: perfectly flat sky + stars preserved at full definition.
# M2: env-overridable so tuning engine can rescue puddle_gate failures.
STAR_MASK_SIZE        = _env("STAR_MASK_SIZE",       5)
STAR_BG_BM3D_SIGMA    = _env("STAR_BG_BM3D_SIGMA",   0.000)   # iter 39A default
STAR_MASK_MIN_HEIGHT  = _env("STAR_MASK_MIN_HEIGHT", 0.012)
# Iter 38: feather width for star-background boundary. Small blur at the
# recombination boundary gives smooth star-to-sky continuity (avoids the
# hard edges star-mask separation can create).
STAR_FEATHER_SIZE     = float(_env("STAR_FEATHER_SIZE", 0.4))  # Feather σ.
# Rebuilt Jul-2026 from 1.5 default — at 1.5 the feather diffused star
# peaks by ~40% (measured on M56/M10 conditioning: peak Y 0.226 → 0.127).
# 0.4 is just enough to soften the grey_opening's hard 5-px cutoff at
# each star's edge without materially dimming the peak.

# Iter 18: masked saturation boost. User feedback: "seems dull". Even
# with satu=0.30 in Siril, downstream chroma neutralization + Y-channel
# denoising were suppressing perceived colour. This applies a final HSV
# saturation multiplier ONLY to non-sky pixels (weighted by Y ramp), so
# stars/cluster gain vibrancy while sky stays perfectly neutral.
SATURATION_BOOST      = _env("SATURATION_BOOST", 1.00)  # M2: env-overridable
SAT_BOOST_MASK_Y_LOW  = 0.10   # weight 0 below this (sky untouched)
SAT_BOOST_MASK_Y_HIGH = 0.20   # weight 1 above this (full boost on stars)

# Above-sky luminance boost. For every pixel above the sky floor, expand
# its distance-above-floor by this multiplier. Sky pixels are UNTOUCHED
# (Y stays at its natural level). Stars, cluster diffuse, halos — all
# rise proportionally. This is the "brighten what's above the sky" tool
# that asinh and mtf-highlight failed to do without side effects
# (both of those lifted the sky itself).
ABOVE_SKY_BOOST       = _env("ABOVE_SKY_BOOST", 1.0)   # M2: env-overridable
ABOVE_SKY_FLOOR       = _env("ABOVE_SKY_FLOOR", 0.20)
ABOVE_SKY_BLEND_WIDTH = _env("ABOVE_SKY_BLEND_WIDTH", 0.03)

# Iter 16: median filter PRE-PASS on Y. Median produces uniformly-flat
# regions with no blotch signature — perfect for a globular's dark sky
# where the goal is a perfectly uniform noise floor. NLM after this
# just cleans up residual outliers. Applied only to sky (Y < mask).
MEDIAN_SKY_SIZE       = 5      # median kernel diameter (odd)
MEDIAN_SKY_MASK_Y     = 0.28   # Y > threshold → skip median (protect star edges)
MEDIAN_SKY_BLEND      = 0.05

# Iter 36 Filmic-log tone transform (Hable / Uncharted-2). Applied as
# the FINAL luminance step. Rescales Y with a smooth curve that has:
#   • Soft toe — deep shadows crushed but smoothly (no visible kink)
#   • Log-like mid — compresses dynamic range so faint targets read
#     brighter without amplifying sky
#   • Soft shoulder — highlights asymptote to 1.0 (never clips)
# Applied luminance-preserving: compute new Y, scale RGB proportionally.
FILMIC_ENABLED        = bool(_env("FILMIC_ENABLED", 0))   # M2: env-overridable
FILMIC_EXPOSURE       = _env("FILMIC_EXPOSURE", 2.4)
FILMIC_WHITE          = _env("FILMIC_WHITE", 11.2)


def hable_filmic(x: np.ndarray) -> np.ndarray:
    """John Hable's Uncharted-2 filmic tone operator. Soft toe + linear
    mid + soft shoulder. Preserves luminance shape without any clipping."""
    A, B, C, D, E, F = 0.15, 0.50, 0.10, 0.20, 0.02, 0.30
    return ((x*(A*x + C*B) + D*E) / (x*(A*x + B) + D*F)) - E/F


def apply_filmic(y: np.ndarray, exposure: float = 2.4, white: float = 11.2) -> np.ndarray:
    """Apply Hable-filmic to luminance array (values in [0,1]).
    exposure scales input, white normalizes output so filmic(white) → 1.
    """
    x = y * exposure
    curr = hable_filmic(x)
    white_scale = 1.0 / hable_filmic(np.array([white], dtype=np.float32))[0]
    return np.clip(curr * white_scale, 0.0, 1.0)


def rgb_to_ycbcr(rgb: np.ndarray):
    """BT.709 with Cb/Cr biased +0.5 so both live in [0,1]."""
    Y  =  0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    Cb = -0.1146 * rgb[..., 0] - 0.3854 * rgb[..., 1] + 0.5000 * rgb[..., 2] + 0.5
    Cr =  0.5000 * rgb[..., 0] - 0.4542 * rgb[..., 1] - 0.0458 * rgb[..., 2] + 0.5
    return Y, Cb, Cr


def ycbcr_to_rgb(Y, Cb, Cr):
    Cb = Cb - 0.5
    Cr = Cr - 0.5
    R = Y + 1.5748 * Cr
    G = Y - 0.1873 * Cb - 0.4681 * Cr
    B = Y + 1.8556 * Cb
    return np.stack([R, G, B], axis=-1)


def main() -> int:
    if len(sys.argv) != 3:
        print(f"usage: {sys.argv[0]} <input.jpg> <output.jpg>", file=sys.stderr)
        return 2

    src = Path(sys.argv[1])
    dst = Path(sys.argv[2])

    rgb = np.asarray(iio.imread(str(src)), dtype=np.float32) / 255.0
    if rgb.ndim == 2:
        rgb = np.stack([rgb, rgb, rgb], axis=-1)
    rgb = rgb[..., :3]

    # Iter 7: global warm shift. User perception says iter 6 read more
    # blue than iter 5 despite mathematically neutral median. Measure the
    # colour of the darkest-sky pixels (definitely just background) and
    # subtract that per-channel offset from the whole image. This is a
    # "sky-white-balance" pass — after it, the true background is black
    # and any residual per-channel bias in stars/cluster is gone.
    Y_test = 0.2126*rgb[...,0] + 0.7152*rgb[...,1] + 0.0722*rgb[...,2]
    sky_mask = Y_test < np.percentile(Y_test, 30)
    if sky_mask.sum() > 100:
        sky_r = float(np.median(rgb[..., 0][sky_mask]))
        sky_g = float(np.median(rgb[..., 1][sky_mask]))
        sky_b = float(np.median(rgb[..., 2][sky_mask]))
        # Anchor to the darkest channel — subtract the OFFSET (not scale
        # by ratio, which would boost noise). Anything above the darkest
        # channel's sky level is a per-channel bias to zero out.
        floor = min(sky_r, sky_g, sky_b)
        print(f"cluster_finish: sky channel medians "
              f"R={sky_r:.4f} G={sky_g:.4f} B={sky_b:.4f}  "
              f"→ subtracting offsets ({sky_r - floor:+.4f}, "
              f"{sky_g - floor:+.4f}, {sky_b - floor:+.4f})")
        rgb[..., 0] = np.clip(rgb[..., 0] - (sky_r - floor), 0, 1)
        rgb[..., 1] = np.clip(rgb[..., 1] - (sky_g - floor), 0, 1)
        rgb[..., 2] = np.clip(rgb[..., 2] - (sky_b - floor), 0, 1)

    Y, Cb, Cr = rgb_to_ycbcr(rgb)

    # Iter 17: median filter pre-pass REMOVED. It was creating visible
    # patches (piecewise-constant regions on the amplified sky noise).
    # With mtf midtone reverted to 0.5 the underlying noise level is
    # much lower, so NLM alone at moderate strength handles it cleanly.

    # Iter 35: STAR-MASK SEPARATION replaces the Y-only BM3D. Same idea
    # as StarNet++/StarXTerminator but classical (no ML). We decouple
    # stars from background so each can be processed independently:
    #   1. background = grey_opening(Y, size) — erode-then-dilate removes
    #      bright features smaller than the SE (stars). Result: starless.
    #   2. stars_layer = original_Y - background — the "stars only" layer
    #      at exact original pixel values.
    #   3. Denoise the pure background AGGRESSIVELY. No stars to preserve,
    #      so BM3D can smooth the sky HARD to true flat.
    #   4. Recombine: Y_final = background_denoised + stars_layer.
    #   Perfect flat sky + stars preserved at full definition.
    if bm3d is not None:
        # Star extraction via morphological opening.
        background = grey_opening(Y, size=STAR_MASK_SIZE).astype(np.float32)
        stars_layer = np.maximum(Y - background, 0)
        # Threshold: only clear peaks are "real" stars.
        stars_layer = np.where(stars_layer > STAR_MASK_MIN_HEIGHT, stars_layer, 0)
        # Iter 38: feather the star layer's edges with a small Gaussian.
        # This gives smooth star-to-background continuity at the boundary
        # (satisfies the "gradual brightness increase to stars" goal).
        stars_layer = gaussian_filter(stars_layer, sigma=STAR_FEATHER_SIZE)

        # Iter 38: LIGHT denoise on background (goal: reduce noise but
        # preserve original texture). Not "aggressive flattening" — some
        # residual noise is DESIRED so the image doesn't look artificial.
        bg_denoised = bm3d.bm3d(background.astype(np.float64),
                                sigma_psd=STAR_BG_BM3D_SIGMA)
        bg_denoised = np.clip(bg_denoised, 0.0, 1.0).astype(np.float32)
        # Blend BM3D-smoothed background with actual natural photon-noise
        # (Y minus its gaussian-smoothed self), NOT the grey_opening
        # residual. The old approach mixed back `background` — which is
        # blocky by construction (grey_opening is min-then-max over a 5x5
        # window, producing piecewise-flat plateaus). Those plateaus were
        # visible as small square patches at zoom. Using Y - Y_smooth as
        # the noise source restores the same "keep natural texture" win
        # without the block signature.
        BM3D_TEXTURE_MIX = float(_env("BM3D_TEXTURE_MIX", 0.20))
        Y_smooth        = gaussian_filter(Y, sigma=2.0)
        natural_noise   = Y - Y_smooth
        # Gate by inverse star mask so star-edge high-freq isn't
        # double-counted (stars_layer already carries it).
        star_soft   = np.clip(stars_layer / max(STAR_MASK_MIN_HEIGHT, 1e-6), 0.0, 1.0)
        sky_noise   = natural_noise * (1.0 - star_soft)
        bg_final    = bg_denoised + BM3D_TEXTURE_MIX * sky_noise

        # Reconstruct — star layer overlaid on lightly-denoised BG
        Y_new = bg_final + stars_layer

        # Apply only in sky region; cluster core (Y>threshold) passes
        # through unchanged.
        low  = BM3D_STAR_MASK_Y - BM3D_BLEND_WIDTH
        high = BM3D_STAR_MASK_Y
        w_smooth = np.clip((high - Y) / max(BM3D_BLEND_WIDTH, 1e-6), 0.0, 1.0)
        Y = Y_new * w_smooth + Y * (1.0 - w_smooth)
        n_star_px = int((stars_layer > 0).sum())
        print(f"cluster_finish: star-mask sep — LIGHT BM3D (sigma={STAR_BG_BM3D_SIGMA}) "
              f"+ 20% original texture kept + feathered stars overlaid")
    elif cv2 is not None:
        # Fallback to NLM if BM3D isn't installed.
        Y8 = (Y * 255.0).astype(np.uint8)
        Y_smooth8 = cv2.fastNlMeansDenoising(
            Y8, None,
            h=NLM_H,
            templateWindowSize=NLM_TEMPLATE_WINDOW,
            searchWindowSize=NLM_SEARCH_WINDOW,
        )
        Y_smooth = Y_smooth8.astype(np.float32) / 255.0
        low  = NLM_STAR_MASK_Y - NLM_BLEND_WIDTH
        high = NLM_STAR_MASK_Y
        w_smooth = np.clip((high - Y) / max(NLM_BLEND_WIDTH, 1e-6), 0.0, 1.0)
        Y = Y_smooth * w_smooth + Y * (1.0 - w_smooth)
        print(f"cluster_finish: NLM fallback (h={NLM_H})")
    else:
        print("cluster_finish: no denoise backend available")

    # Iter 35: BM3D on Cb and Cr channels — kills the large-scale
    # blue/green chroma patches that median+gaussian couldn't reach.
    # Star pixels have unique chroma signatures that BM3D preserves
    # (they have no matching patches elsewhere to average against).
    # Legacy chroma-smoothing + dark-sky neutralization chain. Designed
    # for wildfire smoke removal but unconditionally smears star colors
    # (a bright bluish/orange star gets its chroma averaged with sky).
    # Default OFF; the newer SYNTH_CHROMA_F path with per-star protection
    # handles sky neutralization without eating star vibrancy.
    LEGACY_CHROMA_SMOOTH = int(_env("LEGACY_CHROMA_SMOOTH", 0))
    if LEGACY_CHROMA_SMOOTH:
        if bm3d is not None and BM3D_CHROMA_SIGMA > 0:
            Cb_bm = bm3d.bm3d(Cb.astype(np.float64), sigma_psd=BM3D_CHROMA_SIGMA)
            Cr_bm = bm3d.bm3d(Cr.astype(np.float64), sigma_psd=BM3D_CHROMA_SIGMA)
            Cb_smooth = gaussian_filter(median_filter(Cb_bm.astype(np.float32), size=MEDIAN_SIZE), sigma=GAUSSIAN_SIGMA)
            Cr_smooth = gaussian_filter(median_filter(Cr_bm.astype(np.float32), size=MEDIAN_SIZE), sigma=GAUSSIAN_SIGMA)
            print(f"cluster_finish: legacy BM3D+median+gauss chroma smooth (sigma={BM3D_CHROMA_SIGMA})")
        else:
            Cb_smooth = gaussian_filter(median_filter(Cb, size=MEDIAN_SIZE), sigma=GAUSSIAN_SIGMA)
            Cr_smooth = gaussian_filter(median_filter(Cr, size=MEDIAN_SIZE), sigma=GAUSSIAN_SIGMA)
            print(f"cluster_finish: legacy median+gauss chroma smooth (no BM3D)")
        # Dark-sky chroma neutralization: snap dark pixels' chroma to 0.5.
        lo = DARK_SKY_LUMINANCE_MAX - DARK_SKY_BLEND_WIDTH
        hi = DARK_SKY_LUMINANCE_MAX
        weight = np.clip((hi - Y) / max(DARK_SKY_BLEND_WIDTH, 1e-6), 0.0, 1.0)
        Cb_out = Cb_smooth * (1.0 - weight) + 0.5 * weight
        Cr_out = Cr_smooth * (1.0 - weight) + 0.5 * weight
    else:
        # No smoothing, no dark-sky neutralization at this stage —
        # the SYNTH_CHROMA_F path handles sky neutralization later.
        Cb_out, Cr_out = Cb, Cr

    rgb_out = ycbcr_to_rgb(Y, Cb_out, Cr_out)

    # Iter 32: MULTIPLICATIVE color correction (replaces additive shift).
    # Scales R up 10%, B down 10% for pixels above Y=0.10. This fixes
    # the ratio at ALL brightness levels — a boost-amplified blue pixel
    # gets the same 10% B reduction as a dim one. The additive shift
    # was helpless against the boost's proportional amplification.
    Y_out = 0.2126*rgb_out[..., 0] + 0.7152*rgb_out[..., 1] + 0.0722*rgb_out[..., 2]
    # Two-sided window: ramps up over the sky-glow range then ramps back
    # DOWN for bright pixels (stars, cluster cores). WARM_MULT was cutting
    # blue-star chroma by ~60% because it applied R×1.10 / B×0.90 to
    # bright pixels too. Now it only touches the sky-glow band.
    WARM_MULT_HIGH_Y = float(_env("WARM_MULT_HIGH_Y", 0.28))
    WARM_MULT_HIGH_BLEND = float(_env("WARM_MULT_HIGH_BLEND", 0.08))
    w_low  = np.clip((Y_out - 0.10) / 0.08, 0.0, 1.0)
    w_high = np.clip((WARM_MULT_HIGH_Y - Y_out) / max(WARM_MULT_HIGH_BLEND, 1e-6),
                      0.0, 1.0)
    w = w_low * w_high
    mR, mG, mB = WARM_MULT
    # Blend between unchanged (weight 0) and multiplicative (weight 1)
    rgb_out[..., 0] = rgb_out[..., 0] * (1 + w * (mR - 1))
    rgb_out[..., 1] = rgb_out[..., 1] * (1 + w * (mG - 1))
    rgb_out[..., 2] = rgb_out[..., 2] * (1 + w * (mB - 1))

    # Iter 24: above-sky luminance boost. For every pixel above the
    # measured sky floor, expand its distance-above-floor. Sky pixels
    # unchanged. Preserves per-pixel color ratio by scaling all three
    # channels proportionally — no chroma shift. This is the correct
    # "brighten what's above the sky" tool.
    if ABOVE_SKY_BOOST > 1.0:
        Y_pre = 0.2126*rgb_out[..., 0] + 0.7152*rgb_out[..., 1] + 0.0722*rgb_out[..., 2]
        # Smooth ramp: weight 0 at (floor - blend), 1 at floor
        w = np.clip((Y_pre - (ABOVE_SKY_FLOOR - ABOVE_SKY_BLEND_WIDTH))
                    / max(ABOVE_SKY_BLEND_WIDTH, 1e-6), 0.0, 1.0)
        # Above-floor distance, boosted, then SOFT-CLIPPED to 0.92 max.
        # Prevents cluster cores from being pushed to pure white (loss
        # of detail). Uses tanh compression above 0.7, linear below.
        above = np.maximum(Y_pre - ABOVE_SKY_FLOOR, 0.0)
        Y_new = Y_pre + w * above * (ABOVE_SKY_BOOST - 1.0)
        # Soft-clip above 0.7 via tanh — compresses highlights instead
        # of clipping them. Result asymptotes to 0.92, never hitting 1.0.
        highlight = 0.7
        excess = np.maximum(Y_new - highlight, 0.0)
        Y_new = np.where(Y_new > highlight,
                         highlight + np.tanh(excess * 5.0) / 5.0 * 0.22,
                         Y_new)
        # Scale RGB proportionally to preserve color
        scale = Y_new / np.maximum(Y_pre, 1e-6)
        for c in range(3):
            rgb_out[..., c] = rgb_out[..., c] * scale
        print(f"cluster_finish: above-sky boost x{ABOVE_SKY_BOOST} on "
              f"{(w > 0.5).mean()*100:.1f}% of pixels (above Y={ABOVE_SKY_FLOOR})")

    # Iter 18: masked saturation boost. Star pixels (Y > 0.20) get their
    # colour intensity multiplied by SATURATION_BOOST while sky pixels
    # (Y < 0.10) stay untouched (uniform neutral black rule). HSV-space
    # multiplication of S channel; only colourful star spectra amplified.
    if SATURATION_BOOST > 1.0:
        Y_final = 0.2126*rgb_out[..., 0] + 0.7152*rgb_out[..., 1] + 0.0722*rgb_out[..., 2]
        w_sat = np.clip(
            (Y_final - SAT_BOOST_MASK_Y_LOW)
            / max(SAT_BOOST_MASK_Y_HIGH - SAT_BOOST_MASK_Y_LOW, 1e-6),
            0.0, 1.0,
        )
        # Compute per-pixel effective boost factor
        boost = 1.0 + (SATURATION_BOOST - 1.0) * w_sat
        # Amplify chroma around the per-pixel mean (luminance-preserving)
        mean_rgb = (rgb_out[..., 0] + rgb_out[..., 1] + rgb_out[..., 2]) / 3.0
        for c in range(3):
            delta = rgb_out[..., c] - mean_rgb
            rgb_out[..., c] = mean_rgb + delta * boost
        print(f"cluster_finish: saturation boost ×{SATURATION_BOOST} on "
              f"{(w_sat > 0.5).mean()*100:.1f}% of pixels (stars/cluster region)")

    # Iter 36: Filmic-log tone transform. Applied luminance-preserving —
    # compute new Y via Hable-filmic, then scale RGB proportionally. This
    # gives us: soft shadow crush + log mid compression + soft highlight
    # roll-off, all in one smooth curve with no clipping.
    if FILMIC_ENABLED:
        Y_pre = 0.2126*rgb_out[..., 0] + 0.7152*rgb_out[..., 1] + 0.0722*rgb_out[..., 2]
        Y_new = apply_filmic(Y_pre, exposure=FILMIC_EXPOSURE, white=FILMIC_WHITE)
        scale = Y_new / np.maximum(Y_pre, 1e-6)
        for c in range(3):
            rgb_out[..., c] = rgb_out[..., c] * scale
        print(f"cluster_finish: filmic-log (exp={FILMIC_EXPOSURE}, white={FILMIC_WHITE}) applied")

    # Iter 28: post-boost BM3D pass on sky region only. The above-sky
    # boost amplified noise in the ramp zone; this cleans it while
    # leaving the now-brighter cluster/stars untouched via the same
    # star-mask ramp. This is the "second wipe" that reconciles
    # brightness push with clean sky.
    if bm3d is not None and BM3D_POST_SIGMA > 0:
        Y_now = 0.2126*rgb_out[..., 0] + 0.7152*rgb_out[..., 1] + 0.0722*rgb_out[..., 2]
        Y_clean = bm3d.bm3d(Y_now.astype(np.float64), sigma_psd=BM3D_POST_SIGMA)
        Y_clean = np.clip(Y_clean, 0.0, 1.0).astype(np.float32)
        low  = BM3D_STAR_MASK_Y - BM3D_BLEND_WIDTH
        high = BM3D_STAR_MASK_Y
        w_post = np.clip((high - Y_now) / max(BM3D_BLEND_WIDTH, 1e-6), 0.0, 1.0)
        # Scale RGB by the ratio Y_clean / Y_now so colour is preserved
        scale = Y_clean / np.maximum(Y_now, 1e-6)
        scale = 1.0 + (scale - 1.0) * w_post  # only apply in sky region
        for c in range(3):
            rgb_out[..., c] = rgb_out[..., c] * scale
        print(f"cluster_finish: post-boost BM3D (sigma={BM3D_POST_SIGMA}) applied to "
              f"{(w_post > 0.5).mean()*100:.1f}% of pixels (sky region)")

    # Neighborhood interpolation: edge-preserving bilateral filter.
    # Softens per-pixel roughness WITHOUT merging neighboring smooth
    # patches into bigger clumps (gaussian's failure mode). Bilateral
    # smooths only pixels within a similar-intensity neighborhood, so
    # blotch boundaries stay sharp instead of dissolving into puddles.
    # Star/cluster pixels are protected via the same Y-ramp used by BM3D.
    POST_INTERP_SIGMA = float(_env("POST_INTERP_SIGMA", 0.0))
    POST_INTERP_RANGE = float(_env("POST_INTERP_RANGE", 0.03))
    if POST_INTERP_SIGMA > 0:
        try:
            import cv2
            Y_now = 0.2126*rgb_out[..., 0] + 0.7152*rgb_out[..., 1] + 0.0722*rgb_out[..., 2]
            w_interp = np.clip((BM3D_STAR_MASK_Y - Y_now) / max(BM3D_BLEND_WIDTH, 1e-6),
                                0.0, 1.0)
            d = max(3, int(POST_INTERP_SIGMA * 3) | 1)  # odd diameter
            rgb_smoothed = cv2.bilateralFilter(
                rgb_out.astype(np.float32), d=d,
                sigmaColor=POST_INTERP_RANGE, sigmaSpace=POST_INTERP_SIGMA,
            )
            rgb_out = rgb_out * (1 - w_interp[..., None]) + rgb_smoothed * w_interp[..., None]
            print(f"cluster_finish: neighborhood interpolation (bilateral σ_space={POST_INTERP_SIGMA} "
                  f"σ_range={POST_INTERP_RANGE}) applied to {(w_interp > 0.5).mean()*100:.1f}% "
                  f"of pixels (sky region)")
        except ImportError:
            print("cluster_finish: cv2 unavailable — skipping bilateral interpolation")

    # Star brightening — additive gaussian at each detected star.
    # Simple and controlled: detect stars, place a wider gaussian at
    # each position (σ = STAR_BRIGHTEN_PSF), scale by STAR_BRIGHTEN_STRENGTH
    # times the star's peak Y, add to R/G/B equally (color preserved).
    # Result: star peaks brighter AND surrounding glow wider.
    # STRENGTH=0.0 disables. Runs independently of the SYNTH_MODULATION_F
    # path — this is a targeted improvement, not the full synth pipeline.
    STAR_BRIGHTEN_STRENGTH = float(_env("STAR_BRIGHTEN_STRENGTH", 0.0))
    STAR_BRIGHTEN_PSF      = float(_env("STAR_BRIGHTEN_PSF",      3.0))
    STAR_BRIGHTEN_MIN_Y    = float(_env("STAR_BRIGHTEN_MIN_Y",    0.15))
    STAR_BRIGHTEN_MIN_PROM = float(_env("STAR_BRIGHTEN_MIN_PROM", 0.025))
    if STAR_BRIGHTEN_STRENGTH > 0:
        Y_in = 0.2126*rgb_out[..., 0] + 0.7152*rgb_out[..., 1] + 0.0722*rgb_out[..., 2]
        Y_in = Y_in.astype(np.float32)
        med_b = median_filter(Y_in, size=11)
        stars = ((maximum_filter(Y_in, size=3) == Y_in) &
                  (Y_in > STAR_BRIGHTEN_MIN_Y) &
                  ((Y_in - med_b) > STAR_BRIGHTEN_MIN_PROM))
        sy, sx = np.where(stars)
        sh = Y_in[sy, sx]
        H, W = Y_in.shape
        s = STAR_BRIGHTEN_PSF
        r = int(3*s) + 1
        boost = np.zeros_like(Y_in)
        for x, y, h in zip(sx, sy, sh):
            y0, y1 = max(0, y-r), min(H, y+r+1)
            x0, x1 = max(0, x-r), min(W, x+r+1)
            ly = np.arange(y0, y1)[:, None] - y
            lx = np.arange(x0, x1)[None, :] - x
            boost[y0:y1, x0:x1] += (h * STAR_BRIGHTEN_STRENGTH) * \
                np.exp(-(ly*ly + lx*lx) / (2 * s * s))
        rgb_out = rgb_out + boost[..., None]
        print(f"cluster_finish: star brighten strength={STAR_BRIGHTEN_STRENGTH:.2f} "
              f"PSF={STAR_BRIGHTEN_PSF:.1f}px  ({len(sx):,} stars widened)")

        # POST-BRIGHTEN black-point pull. The additive gaussians slightly
        # lifted the sky (each star's tail overlaps into surrounding sky).
        # Compensate by re-anchoring black — measure sky floor at a low
        # percentile, subtract a fraction, rescale to preserve stars.
        # STRENGTH ∈ [0,1]: 0 = no pull, 1.0 = pull sky_p5 to true black.
        POST_STAR_BLACKPOINT = float(_env("POST_STAR_BLACKPOINT", 0.0))
        if POST_STAR_BLACKPOINT > 0:
            Y_now = 0.2126*rgb_out[...,0] + 0.7152*rgb_out[...,1] + 0.0722*rgb_out[...,2]
            sky_p5 = float(np.percentile(Y_now, 5))
            bp = sky_p5 * POST_STAR_BLACKPOINT
            rgb_out = np.clip((rgb_out - bp) / max(1.0 - bp, 1e-6), 0.0, 1.0)
            print(f"cluster_finish: post-brighten blackpoint pull "
                  f"strength={POST_STAR_BLACKPOINT:.2f}  "
                  f"sky_p5={sky_p5:.4f} → bp={bp:.4f}")

        # POST-BRIGHTEN sky denoise. Star gaussians spread light into
        # neighboring pixels, lifting the sky noise floor. This pass
        # applies BM3D to the Y channel, then blends the smoothed version
        # into sky-only pixels (Y < POST_BRIGHTEN_MASK_Y). Stars and
        # cluster core pass through untouched.
        POST_BRIGHTEN_BM3D_SIGMA = float(_env("POST_BRIGHTEN_BM3D_SIGMA", 0.0))
        POST_BRIGHTEN_MASK_Y     = float(_env("POST_BRIGHTEN_MASK_Y",     0.20))
        POST_BRIGHTEN_BLEND      = float(_env("POST_BRIGHTEN_BLEND",      0.04))
        if POST_BRIGHTEN_BM3D_SIGMA > 0 and bm3d is not None:
            Y_now = 0.2126*rgb_out[..., 0] + 0.7152*rgb_out[..., 1] + 0.0722*rgb_out[..., 2]
            Y_now = Y_now.astype(np.float32)
            Y_clean = bm3d.bm3d(Y_now.astype(np.float64),
                                 sigma_psd=POST_BRIGHTEN_BM3D_SIGMA)
            Y_clean = np.clip(Y_clean, 0.0, 1.0).astype(np.float32)
            # Sky mask ramp: 1 at Y=0 (deep sky), 0 at Y=POST_BRIGHTEN_MASK_Y
            # (star/cluster). Wide blend to avoid a hard edge on the mask.
            lo = POST_BRIGHTEN_MASK_Y - POST_BRIGHTEN_BLEND
            hi = POST_BRIGHTEN_MASK_Y
            w = np.clip((hi - Y_now) / max(POST_BRIGHTEN_BLEND, 1e-6), 0.0, 1.0)
            # Scale RGB by ratio Y_clean/Y_now so color is preserved
            scale = np.where(Y_now > 1e-6, Y_clean / np.maximum(Y_now, 1e-6), 1.0)
            scale = 1.0 + (scale - 1.0) * w    # only apply in sky region
            rgb_out = rgb_out * scale[..., None]
            n_sky = int((w > 0.5).sum())
            print(f"cluster_finish: post-brighten sky denoise "
                  f"σ={POST_BRIGHTEN_BM3D_SIGMA:.3f} on "
                  f"{n_sky/(Y_now.size)*100:.1f}% of pixels (Y<{POST_BRIGHTEN_MASK_Y:.2f})")

    # Synthetic brightness modulation.
    #
    # Every star gets an idealized 2D gaussian at constant PSF width
    # (physical stars share one PSF — brightness = height, not width;
    # overlapping stars sum linearly). We render Σ h_i · G(x-x_i, y-y_i; σ)
    # onto a level plane at the measured sky floor. Then blend the real
    # image toward that ideal by factor F ∈ [0,1].
    #
    # False-star rejection: a candidate at (x,y) is only synthesized if
    # its height stands out from the LOCAL sky by ≥ K·σ_local. Below
    # that, the peak is likely a noise spike and its position is left
    # untouched (returns to sky floor under F=1). Precision over recall:
    # we lose the faintest real stars in exchange for zero fake ones.
    SYNTH_MODULATION_F     = float(_env("SYNTH_MODULATION_F",     0.0))
    SYNTH_PSF_SIGMA        = float(_env("SYNTH_PSF_SIGMA",        2.0))
    SYNTH_PSF_AUTO         = int  (_env("SYNTH_PSF_AUTO",         1))
    SYNTH_PSF_BLOOM        = float(_env("SYNTH_PSF_BLOOM",        0.5))
    SYNTH_REJECT_K         = float(_env("SYNTH_REJECT_K",         5.0))
    SYNTH_MIN_Y            = float(_env("SYNTH_MIN_Y",            0.15))
    SYNTH_MIN_PROM         = float(_env("SYNTH_MIN_PROM",         0.025))
    SYNTH_STAR_SAT_BOOST   = float(_env("SYNTH_STAR_SAT_BOOST",   0.35))
    # Cluster-glow protection. Globulars are thousands of unresolved
    # stars whose SUM produces a diffuse envelope; the star-by-star
    # synth misses this signal and the F-blend crushes it toward the
    # flat sky. Fix: locate the cluster and attenuate F inside a soft
    # radial mask around it, so the glow rides through untouched.
    SYNTH_CLUSTER_RADIUS   = float(_env("SYNTH_CLUSTER_RADIUS",   300.0))
    SYNTH_CLUSTER_PROTECT  = float(_env("SYNTH_CLUSTER_PROTECT",  0.85))
    SYNTH_CLUSTER_AUTO     = int  (_env("SYNTH_CLUSTER_AUTO",     1))
    SYNTH_CLUSTER_CX       = float(_env("SYNTH_CLUSTER_CX",       -1.0))
    SYNTH_CLUSTER_CY       = float(_env("SYNTH_CLUSTER_CY",       -1.0))
    if SYNTH_MODULATION_F > 0:
        try:
            Y_in = 0.2126*rgb_out[..., 0] + 0.7152*rgb_out[..., 1] + 0.0722*rgb_out[..., 2]
            Y_in = Y_in.astype(np.float32)
            H, W = Y_in.shape

            # 1. Detect star candidates. Thresholds are tuned for restraint:
            # SYNTH_MIN_Y (absolute brightness floor) and SYNTH_MIN_PROM
            # (prominence over local median) both need to be crossed.
            # Losing the faintest real stars is acceptable — false-star
            # rejection can't fix a too-loose front end.
            med = median_filter(Y_in, size=11)
            candidates = ((maximum_filter(Y_in, size=3) == Y_in) &
                            (Y_in > SYNTH_MIN_Y) &
                            ((Y_in - med) > SYNTH_MIN_PROM))
            sy, sx = np.where(candidates)
            sh = Y_in[sy, sx]

            # 2. Inpaint stars to reveal the true sky floor
            mask = np.zeros_like(Y_in, bool); mask[sy, sx] = True
            mask = maximum_filter(mask.astype(np.float32), size=17) > 0.5  # dilate 8
            Y_sky = Y_in.copy()
            for _ in range(4):
                so = np.where(mask, np.nan, Y_sky)
                so_f = np.where(np.isnan(so),
                                 float(np.nanmedian(so)) if np.any(~mask) else 0.1, so)
                Y_sky = np.where(mask, gaussian_filter(so_f, sigma=10.0), Y_sky)
            sky_mean = float(np.mean(Y_sky[~mask])) if (~mask).any() else float(np.mean(Y_sky))

            # 3. False-star rejection via local-SNR gate.
            # Local sky σ from windowed variance of the (star-inpainted) sky.
            WIN = 25
            m_map = uniform_filter(Y_sky, size=WIN)
            v_map = uniform_filter(Y_sky*Y_sky, size=WIN) - m_map*m_map
            sky_sigma_map = np.sqrt(np.maximum(v_map, 0)).astype(np.float32)
            local_mean = Y_sky[sy, sx]
            local_sigma = np.maximum(sky_sigma_map[sy, sx], 1e-6)
            snr = (sh - local_mean) / local_sigma
            keep = snr >= SYNTH_REJECT_K
            n_kept, n_reject = int(keep.sum()), int((~keep).sum())
            sx_ok, sy_ok, sh_ok = sx[keep], sy[keep], sh[keep]

            # 4. Synthesize: constant PSF σ (auto-measured + bloom margin
            # so synthetic stars are slightly wider than natural — otherwise
            # F-blend visibly shrinks the star field), heights above sky
            # floor, stack additively.
            h_above = np.maximum(sh_ok - sky_mean, 0.0)
            synth = np.zeros_like(Y_in)
            if SYNTH_PSF_AUTO:
                sys.path.insert(0, str(Path(__file__).parent))
                from image_inspect import measure_psf
                measured = measure_psf(rgb_out)
                if measured is not None:
                    s = float(measured) + SYNTH_PSF_BLOOM
                    print(f"cluster_finish: PSF auto σ={measured:.2f}px + bloom {SYNTH_PSF_BLOOM:.2f}px → {s:.2f}px")
                else:
                    s = SYNTH_PSF_SIGMA
                    print(f"cluster_finish: PSF auto-measure returned nothing, falling back to σ={s:.2f}px")
            else:
                s = SYNTH_PSF_SIGMA
            r = int(3*s) + 1
            for x, y, h in zip(sx_ok, sy_ok, h_above):
                y0, y1 = max(0, y-r), min(H, y+r+1)
                x0, x1 = max(0, x-r), min(W, x+r+1)
                ly = np.arange(y0, y1)[:, None] - y
                lx = np.arange(x0, x1)[None, :] - x
                synth[y0:y1, x0:x1] += h * np.exp(-(ly*ly + lx*lx) / (2 * s * s))

            # 5. Cluster-glow protection mask. Locate the cluster's peak
            # brightness on a heavily-smoothed starless map (removes noise
            # + individual stars, leaves only broad structure). Build a
            # radial gaussian around that peak; attenuate F where the
            # mask is high so the diffuse envelope survives the blend.
            if SYNTH_CLUSTER_AUTO and (SYNTH_CLUSTER_CX < 0 or SYNTH_CLUSTER_CY < 0):
                # Auto-locate: max of a 30-px smoothed starless luminance,
                # weighted by a broad center prior to reject edge artifacts.
                # Without the prior, saturated near-edge stars / bright rows
                # near the crop border win over the actual cluster.
                Y_broad = gaussian_filter(Y_sky, sigma=30.0)
                # Center prior: 2D gaussian at image center, σ = 0.35 × half-diag
                yy = np.arange(H, dtype=np.float32)[:, None] - (H / 2.0)
                xx = np.arange(W, dtype=np.float32)[None, :] - (W / 2.0)
                sigma_prior = 0.35 * np.hypot(W, H) / 2.0
                center_prior = np.exp(-(xx*xx + yy*yy) / (2 * sigma_prior * sigma_prior))
                Y_weighted = Y_broad * center_prior
                if float(Y_broad.max() - Y_broad.min()) < 0.01:
                    cx_cl, cy_cl = W // 2, H // 2
                    cluster_note = "no clear peak, using image center"
                else:
                    cy_cl, cx_cl = np.unravel_index(int(np.argmax(Y_weighted)), Y_weighted.shape)
                    cluster_note = f"auto-located at ({cx_cl}, {cy_cl}) [center-weighted]"
            elif SYNTH_CLUSTER_CX >= 0 and SYNTH_CLUSTER_CY >= 0:
                cx_cl, cy_cl = int(SYNTH_CLUSTER_CX), int(SYNTH_CLUSTER_CY)
                cluster_note = f"env-set at ({cx_cl}, {cy_cl})"
            else:
                cx_cl = cy_cl = None
                cluster_note = "disabled"
            F_map = np.full_like(Y_in, SYNTH_MODULATION_F, dtype=np.float32)
            if cx_cl is not None and SYNTH_CLUSTER_PROTECT > 0:
                # Gaussian radial mask: value 1 at cluster core, → 0 far.
                # σ = RADIUS/2 so 1σ is half the radius, 2σ = full radius.
                sigma_r = max(SYNTH_CLUSTER_RADIUS / 2.0, 1.0)
                yy = np.arange(H, dtype=np.float32)[:, None] - cy_cl
                xx = np.arange(W, dtype=np.float32)[None, :] - cx_cl
                d2 = xx*xx + yy*yy
                cluster_mask = np.exp(-d2 / (2.0 * sigma_r * sigma_r))
                # F_effective = F_base × (1 - PROTECT × mask). At the
                # cluster core the mask is 1 → F is scaled to (1-PROTECT)
                # of base (default 15%). Far away, mask ≈ 0 → full F.
                F_map = F_map * (1.0 - SYNTH_CLUSTER_PROTECT * cluster_mask)

            # 5b. Per-star protection. The synth array itself is a soft
            # gaussian at each kept star position — clip it to a 0-1
            # mask and use as an inverse F multiplier. F is attenuated
            # by SYNTH_STAR_F_PROTECT_MAX at star centers (1.0 = full
            # protection = raw star passes through; <1.0 lets some
            # synth blend in to widen the star into a bloomed shape).
            SYNTH_STAR_F_PROTECT_MAX = float(_env("SYNTH_STAR_F_PROTECT_MAX", 1.0))
            star_F_protect = np.clip(synth / max(STAR_MASK_MIN_HEIGHT, 1e-6),
                                       0.0, 1.0).astype(np.float32)
            star_F_protect = star_F_protect * SYNTH_STAR_F_PROTECT_MAX
            F_map = F_map * (1.0 - star_F_protect)

            # 6. Lift synth to sky floor and blend luminance (per-pixel F)
            synth_lifted = synth + sky_mean
            Y_target = (1.0 - F_map) * Y_in + F_map * synth_lifted
            delta = Y_target - Y_in
            # Additive Y-offset per channel preserves color
            rgb_out = rgb_out + delta[..., None]
            print(f"cluster_finish: synth-modulation F={SYNTH_MODULATION_F:.2f} "
                  f"PSF={s:.1f}px  K_reject={SYNTH_REJECT_K:.1f}σ  "
                  f"kept={n_kept:,}  rejected={n_reject:,} (real/fake filter)  "
                  f"sky_floor={sky_mean:.4f}")
            print(f"cluster_finish: cluster-glow protection {cluster_note}, "
                  f"radius={SYNTH_CLUSTER_RADIUS:.0f}px  attenuate={SYNTH_CLUSTER_PROTECT:.2f} "
                  f"→ F ranges [{float(F_map.min()):.3f}, {float(F_map.max()):.3f}]")

            # 6. Chroma modulation — reuse the synth as a star-protection
            # mask. Compute average sky chroma; push each pixel's Cb/Cr
            # toward that average by F_chroma × (1 − star_protection),
            # where star_protection is a soft gaussian mask that's 1 at
            # star centers and 0 in pure sky. Result: uniform-color sky
            # + stars keep their spectral color. Y is untouched.
            SYNTH_CHROMA_F = float(_env("SYNTH_CHROMA_F", 0.0))
            SYNTH_CHROMA_PROTECT = float(_env("SYNTH_CHROMA_PROTECT", 0.05))
            if SYNTH_CHROMA_F > 0:
                # Star-protection weight from synth: 0 in sky, →1 at stars
                star_protect = np.clip(synth / max(SYNTH_CHROMA_PROTECT, 1e-6),
                                        0.0, 1.0).astype(np.float32)
                # Combine star protection with the cluster-glow protection
                # so the diffuse envelope keeps its color too. A cluster
                # pixel with cluster_mask=1 gets protect=1 regardless of
                # per-star signal.
                combined_protect = star_protect
                if cx_cl is not None and SYNTH_CLUSTER_PROTECT > 0:
                    combined_protect = np.maximum(star_protect,
                                                    SYNTH_CLUSTER_PROTECT * cluster_mask)
                sky_correct = (1.0 - combined_protect) * SYNTH_CHROMA_F
                # YCbCr on current rgb_out (post-Y-modulation)
                R, G, B = rgb_out[..., 0], rgb_out[..., 1], rgb_out[..., 2]
                Cb =  -0.1146*R - 0.3854*G + 0.5*B + 0.5
                Cr =   0.5*R    - 0.4542*G - 0.0458*B + 0.5
                Y_now = 0.2126*R + 0.7152*G + 0.0722*B
                # Neutralization target. Default TRUE NEUTRAL (Cb=Cr=0.5)
                # to fully null any global sky cast — earlier "median"
                # mode pushed sky toward its own mean, so a blue sky
                # stayed blue at F=0.5. Env override:
                # SYNTH_CHROMA_TARGET=median for old behavior.
                SYNTH_CHROMA_TARGET = str(_env("SYNTH_CHROMA_TARGET", "neutral"))
                if SYNTH_CHROMA_TARGET == "median":
                    sky_pix = ~mask
                    if sky_pix.any():
                        Cb_sky = float(Cb[sky_pix].mean())
                        Cr_sky = float(Cr[sky_pix].mean())
                    else:
                        Cb_sky, Cr_sky = 0.5, 0.5
                else:
                    Cb_sky, Cr_sky = 0.5, 0.5
                Cb_new = Cb + (Cb_sky - Cb) * sky_correct
                Cr_new = Cr + (Cr_sky - Cr) * sky_correct
                # Reconstruct RGB from (kept Y, new Cb, new Cr)
                R_new = Y_now +                          1.5748*(Cr_new - 0.5)
                G_new = Y_now - 0.1873*(Cb_new - 0.5) - 0.4681*(Cr_new - 0.5)
                B_new = Y_now + 1.8556*(Cb_new - 0.5)
                rgb_out = np.stack([R_new, G_new, B_new], axis=-1).astype(np.float32)
                print(f"cluster_finish: synth-chroma F={SYNTH_CHROMA_F:.2f} "
                      f"protect_thresh={SYNTH_CHROMA_PROTECT:.3f}  "
                      f"sky_chroma target=(Cb={Cb_sky:.4f}, Cr={Cr_sky:.4f})  "
                      f"sky_correct_avg={float(sky_correct.mean()):.3f}")

                # 7. Star vibrancy boost — enhance chroma of star pixels.
                # Uses the same combined star+cluster mask so star centers
                # get amped color while sky stays neutral. Multiplies each
                # pixel's chroma deviation from neutral by (1 + boost·mask).
                if SYNTH_STAR_SAT_BOOST > 0:
                    R2, G2, B2 = rgb_out[..., 0], rgb_out[..., 1], rgb_out[..., 2]
                    Y2  = 0.2126*R2 + 0.7152*G2 + 0.0722*B2
                    Cb2 = -0.1146*R2 - 0.3854*G2 + 0.5*B2 + 0.5
                    Cr2 =  0.5*R2   - 0.4542*G2 - 0.0458*B2 + 0.5
                    boost_map = combined_protect * SYNTH_STAR_SAT_BOOST
                    Cb2_new = 0.5 + (Cb2 - 0.5) * (1 + boost_map)
                    Cr2_new = 0.5 + (Cr2 - 0.5) * (1 + boost_map)
                    R2n = Y2 +                            1.5748*(Cr2_new - 0.5)
                    G2n = Y2 - 0.1873*(Cb2_new - 0.5) - 0.4681*(Cr2_new - 0.5)
                    B2n = Y2 + 1.8556*(Cb2_new - 0.5)
                    rgb_out = np.stack([R2n, G2n, B2n], axis=-1).astype(np.float32)
                    print(f"cluster_finish: star vibrancy boost {SYNTH_STAR_SAT_BOOST:.2f} "
                          f"applied to star-mask region")
        except Exception as e:
            print(f"cluster_finish: synth-modulation failed: {e}")

    rgb_out = np.clip(rgb_out, 0.0, 1.0)
    out8 = (rgb_out * 255.0 + 0.5).astype(np.uint8)

    # Save the processed output. When called with a JPEG target, ALSO
    # save a PNG sibling — otherwise the PNG that Siril wrote at savepng
    # is the raw stretched image without BM3D + sat boost + warm shift +
    # chroma neutralization. Lossless PNG comparison needs the same
    # processing as the JPEG.
    out_img = Image.fromarray(out8)
    ext = dst.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        out_img.save(dst, quality=95, subsampling=1, optimize=True)
        png_dst = dst.with_suffix(".png")
        out_img.save(png_dst, optimize=True)
        print(f"cluster_finish: processed → JPEG {dst}  +  PNG {png_dst}")
    elif ext == ".png":
        out_img.save(dst, optimize=True)
        jpg_dst = dst.with_suffix(".jpg")
        out_img.save(jpg_dst, quality=95, subsampling=1, optimize=True)
        print(f"cluster_finish: processed → PNG {dst}  +  JPEG {jpg_dst}")
    else:
        out_img.save(dst)
        print(f"cluster_finish: processed → {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
