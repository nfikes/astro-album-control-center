#!/usr/bin/env python3
"""
galaxy_finish — conditioning stage for extended objects (M31, M51, M101, ...).

Unlike `cluster_finish`, which treats every star as a point signal and
flattens everything else to a sky floor, this stage assumes the target
is an EXTENDED body with diffuse structure that must be preserved:

  * bulge / core         — asymptotic highlight compression, no clipping
  * spiral arms          — mostly untouched, mild denoise allowed
  * dust lanes           — preserved with structure-preserving denoise
  * sky halo             — free to flatten + neutralize chroma
  * stars in the field   — protected by a per-star gaussian so their
                            color isn't neutralized alongside the sky

The single spatial knob is a soft radial mask centered on the galaxy's
brightness peak (auto-detected via broad-luminance argmax with a
center-weighted prior). Combined with per-star protection, this gives
us a clean mask of "signal to preserve" vs "sky to correct."

Env-var configuration (all optional, sensible defaults):
    GALAXY_MASK_AUTO         auto-detect body center (1/0)   [1]
    GALAXY_CX, GALAXY_CY     explicit body center            [-1,-1]
    GALAXY_MASK_RADIUS       body-mask half-width in px      [400]
    GALAXY_CHROMA_F          sky-chroma neutralization       [0.6]
    GALAXY_CHROMA_PROTECT    body chroma preservation floor  [0.9]
    GALAXY_CHROMA_TARGET     "neutral" or "median"           [neutral]
    GALAXY_STAR_MIN_Y        star detection Y threshold      [0.30]
    GALAXY_STAR_MIN_PROM     star detection prominence       [0.05]
    GALAXY_STAR_PSF          star-protection radius (px)     [3.0]
    GALAXY_HIGHLIGHT_THRESH  Y above which compression kicks [0.55]
    GALAXY_HIGHLIGHT_STRENGTH  rolloff strength (0=off, 1.5 recommended) [1.5]
"""
from __future__ import annotations
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter, median_filter


def _env(name: str, default):
    v = os.environ.get(name)
    return v if v is not None else default


def luminance(rgb: np.ndarray) -> np.ndarray:
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def locate_galaxy_body(Y: np.ndarray) -> tuple[int, int]:
    """Center-weighted broad-luminance argmax. Rejects edge peaks."""
    Y_broad = gaussian_filter(Y, sigma=40.0)
    H, W = Y.shape
    yy = np.arange(H, dtype=np.float32)[:, None] - (H / 2.0)
    xx = np.arange(W, dtype=np.float32)[None, :] - (W / 2.0)
    sigma_prior = 0.40 * np.hypot(W, H) / 2.0
    center_prior = np.exp(-(xx * xx + yy * yy) / (2 * sigma_prior * sigma_prior))
    weighted = Y_broad * center_prior
    cy, cx = np.unravel_index(int(np.argmax(weighted)), weighted.shape)
    return int(cx), int(cy)


def body_mask(shape: tuple, cx: int, cy: int, radius: float) -> np.ndarray:
    """Radial gaussian centered on the body — 1 at core, → 0 far away."""
    H, W = shape
    sigma_r = max(radius / 2.0, 1.0)
    yy = np.arange(H, dtype=np.float32)[:, None] - cy
    xx = np.arange(W, dtype=np.float32)[None, :] - cx
    d2 = xx * xx + yy * yy
    return np.exp(-d2 / (2.0 * sigma_r * sigma_r))


def build_star_protection(Y: np.ndarray, min_h: float, min_prom: float,
                            psf_sigma: float) -> tuple[np.ndarray, int]:
    """Detect star peaks; build a per-star gaussian protection map so
    the chroma neutralization stops at their edges instead of eating
    into the star color. Returns (map, n_stars).

    The map ranges 0-∞ (unclipped); callers should threshold or normalize.
    """
    med = median_filter(Y, size=11)
    peaks = ((maximum_filter(Y, size=5) == Y) &
              (Y > min_h) &
              ((Y - med) > min_prom))
    ys, xs = np.where(peaks)
    heights = Y[ys, xs]
    H, W = Y.shape
    synth = np.zeros_like(Y)
    r = int(3 * psf_sigma) + 1
    for x, y, h in zip(xs, ys, heights):
        y0, y1 = max(0, y - r), min(H, y + r + 1)
        x0, x1 = max(0, x - r), min(W, x + r + 1)
        ly = np.arange(y0, y1)[:, None] - y
        lx = np.arange(x0, x1)[None, :] - x
        synth[y0:y1, x0:x1] += h * np.exp(-(ly*ly + lx*lx) / (2 * psf_sigma * psf_sigma))
    return synth, int(len(xs))


def sky_chroma_neutralize(rgb: np.ndarray, protect: np.ndarray, F: float,
                            protect_floor: float,
                            target_mode: str = "neutral") -> tuple:
    """Push non-protected pixels' Cb/Cr toward the target chroma. Y stays
    untouched. `protect` is 0 in pure sky, →1 in protected regions
    (galaxy body + star centers)."""
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    Y  =  0.2126 * R + 0.7152 * G + 0.0722 * B
    Cb = -0.1146 * R - 0.3854 * G + 0.5000 * B + 0.5
    Cr =  0.5000 * R - 0.4542 * G - 0.0458 * B + 0.5
    if target_mode == "median":
        sky_bool = protect < 0.10
        if sky_bool.any():
            Cb_sky = float(np.median(Cb[sky_bool]))
            Cr_sky = float(np.median(Cr[sky_bool]))
        else:
            Cb_sky, Cr_sky = 0.5, 0.5
    else:
        Cb_sky, Cr_sky = 0.5, 0.5
    # Protect scales the mask so even weak edge signal is defended.
    correct = (1.0 - np.clip(protect / max(1 - protect_floor, 1e-3), 0, 1)) * F
    # Chroma-content skip: pixels that already have strong Cb/Cr deviation
    # from neutral are DEFINITELY not sky — skip neutralization on them so
    # bright colored stars (blue O/B stars, red giants) don't lose their
    # hue to the pull-toward-neutral. Falloff starts at 0.03 Cb/Cr distance
    # from 0.5, full skip by 0.08.
    chroma_dist = np.sqrt((Cb - 0.5) ** 2 + (Cr - 0.5) ** 2)
    color_keep = np.clip((chroma_dist - 0.03) / 0.05, 0.0, 1.0)
    correct = correct * (1.0 - color_keep)
    Cb_new = Cb + (Cb_sky - Cb) * correct
    Cr_new = Cr + (Cr_sky - Cr) * correct
    R_new = Y + 1.5748 * (Cr_new - 0.5)
    G_new = Y - 0.1873 * (Cb_new - 0.5) - 0.4681 * (Cr_new - 0.5)
    B_new = Y + 1.8556 * (Cb_new - 0.5)
    return (np.stack([R_new, G_new, B_new], axis=-1).astype(np.float32),
            (Cb_sky, Cr_sky, correct))


def compress_highlights(rgb: np.ndarray, threshold: float,
                          strength: float,
                          ceiling: float = 1.0,
                          mode: str = "luminance") -> np.ndarray:
    """Asymptotic highlight rolloff toward `ceiling`.

    mode = "luminance": compress Y, then scale R,G,B by Y_new/Y_old.
      Preserves color ratio — a warm bulge stays warm, just dimmer.
      This is what you want when the input has color to preserve.

    mode = "per-channel": apply the curve independently to R,G,B.
      Compresses each channel toward `ceiling`, which desaturates hot
      pixels because higher channels get compressed proportionally
      more than lower ones. Use only when the source is already
      near-white and you're happy losing hue.

    Formula (both modes):
        y = threshold + (ceiling − threshold) · (1 − exp(−x · strength))
    where x = (Y − threshold) / (1 − threshold).
    """
    if strength <= 0:
        return rgb
    if mode == "luminance":
        Y = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
        x = np.maximum(Y - threshold, 0) / max(1 - threshold, 1e-6)
        rolled = 1.0 - np.exp(-x * strength)
        Y_new = np.where(Y > threshold,
                          threshold + (ceiling - threshold) * rolled,
                          Y)
        scale = np.where(Y > 1e-6, Y_new / np.maximum(Y, 1e-6), 1.0)
        return rgb * scale[..., None]
    # per-channel
    out = rgb.copy()
    for c in range(3):
        Y = out[..., c]
        x = np.maximum(Y - threshold, 0) / max(1 - threshold, 1e-6)
        rolled = 1.0 - np.exp(-x * strength)
        out[..., c] = np.where(Y > threshold,
                                threshold + (ceiling - threshold) * rolled,
                                Y)
    return out


def main() -> int:
    if len(sys.argv) < 3:
        print("usage: galaxy_finish.py <input.jpg|.png> <output.jpg|.png>",
              file=sys.stderr)
        return 2
    src = Path(sys.argv[1]); dst = Path(sys.argv[2])
    im = Image.open(src)
    if im.mode != "RGB":
        im = im.convert("RGB")
    rgb = np.asarray(im, dtype=np.float32) / 255.0
    H, W = rgb.shape[:2]

    GALAXY_MASK_AUTO       = int(_env("GALAXY_MASK_AUTO",       1))
    GALAXY_CX              = float(_env("GALAXY_CX",             -1.0))
    GALAXY_CY              = float(_env("GALAXY_CY",             -1.0))
    GALAXY_MASK_RADIUS     = float(_env("GALAXY_MASK_RADIUS",    400.0))
    GALAXY_CHROMA_F        = float(_env("GALAXY_CHROMA_F",       0.6))
    GALAXY_CHROMA_PROTECT  = float(_env("GALAXY_CHROMA_PROTECT", 0.9))
    GALAXY_CHROMA_TARGET   = str(_env("GALAXY_CHROMA_TARGET",   "neutral"))
    GALAXY_STAR_MIN_Y      = float(_env("GALAXY_STAR_MIN_Y",     0.30))
    GALAXY_STAR_MIN_PROM   = float(_env("GALAXY_STAR_MIN_PROM",  0.05))
    GALAXY_STAR_PSF        = float(_env("GALAXY_STAR_PSF",       3.0))
    GALAXY_HIGHLIGHT_THRESH   = float(_env("GALAXY_HIGHLIGHT_THRESH",   0.55))
    GALAXY_HIGHLIGHT_STRENGTH = float(_env("GALAXY_HIGHLIGHT_STRENGTH", 1.5))
    GALAXY_HIGHLIGHT_CEILING  = float(_env("GALAXY_HIGHLIGHT_CEILING",  1.0))
    # Shadow lift — brighten dim body pixels (arms, dust lanes) without
    # touching the bulge core. Luminance-mode so color ratio survives.
    # STRENGTH=0.0 disables. MAX_Y is the ceiling of the lift window;
    # pixels dimmer than this get lifted more, pixels near/above it are
    # unchanged. Recommended: STRENGTH=0.20, MAX_Y=0.45.
    GALAXY_SHADOW_LIFT_STRENGTH = float(_env("GALAXY_SHADOW_LIFT_STRENGTH", 0.0))
    GALAXY_SHADOW_LIFT_MAX_Y    = float(_env("GALAXY_SHADOW_LIFT_MAX_Y",   0.45))

    # 1. Highlight compression FIRST — reins in the core clipping and
    # ball-glow halo before any chroma work. Applied per-channel so
    # bright colored features don't desaturate.
    if GALAXY_HIGHLIGHT_STRENGTH > 0:
        rgb = compress_highlights(rgb, GALAXY_HIGHLIGHT_THRESH,
                                    GALAXY_HIGHLIGHT_STRENGTH,
                                    GALAXY_HIGHLIGHT_CEILING)
        peak_out = (GALAXY_HIGHLIGHT_THRESH +
                     (GALAXY_HIGHLIGHT_CEILING - GALAXY_HIGHLIGHT_THRESH) *
                     (1 - np.exp(-GALAXY_HIGHLIGHT_STRENGTH)))
        print(f"galaxy_finish: highlight compression thresh={GALAXY_HIGHLIGHT_THRESH:.2f} "
              f"strength={GALAXY_HIGHLIGHT_STRENGTH:.2f}  "
              f"ceiling={GALAXY_HIGHLIGHT_CEILING:.2f}  "
              f"(Y=1 → {peak_out:.3f})")

    Y = luminance(rgb).astype(np.float32)

    # 2. Locate body
    if GALAXY_MASK_AUTO and (GALAXY_CX < 0 or GALAXY_CY < 0):
        cx, cy = locate_galaxy_body(Y)
        loc_note = f"auto ({cx}, {cy})"
    elif GALAXY_CX >= 0 and GALAXY_CY >= 0:
        cx, cy = int(GALAXY_CX), int(GALAXY_CY)
        loc_note = f"env-set ({cx}, {cy})"
    else:
        cx, cy = W // 2, H // 2
        loc_note = f"defaulted to image center ({cx}, {cy})"
    print(f"galaxy_finish: body at {loc_note}  radius={GALAXY_MASK_RADIUS:.0f}px")

    # 3. Body mask + star protection → combined protection
    b_mask = body_mask((H, W), cx, cy, GALAXY_MASK_RADIUS)
    star_synth, n_stars = build_star_protection(
        Y, GALAXY_STAR_MIN_Y, GALAXY_STAR_MIN_PROM, GALAXY_STAR_PSF)
    # Normalize star_synth so a bright-star peak = 1.0
    star_map = np.clip(star_synth / max(GALAXY_STAR_MIN_Y, 1e-3), 0, 1)
    combined_protect = np.maximum(b_mask, star_map).astype(np.float32)
    print(f"galaxy_finish: {n_stars} stars protected by per-star PSF σ={GALAXY_STAR_PSF:.1f}px")

    # 3b. Body-scoped shadow lift — pulls dim body pixels up so arms and
    # dust lanes are visible against the sky. Weight = body_mask *
    # (1 - Y/MAX_Y)^2, so bright bulge is untouched and only pixels below
    # MAX_Y move. Applied via Y-scale to preserve R:G:B color ratio,
    # which is what makes the middle-ring warm tint show up against the
    # newly-lifted darker arms.
    if GALAXY_SHADOW_LIFT_STRENGTH > 0:
        Y_cur = luminance(rgb).astype(np.float32)
        # Content-driven region: pixels above the sky floor. Broader
        # than the tight radial body_mask — lifts arms and outer dust
        # lanes that sit well outside the b_mask's Gaussian sigma.
        sky_Y = float(np.percentile(Y_cur, 20))
        content = np.clip(
            (Y_cur - sky_Y) / max(GALAXY_SHADOW_LIFT_MAX_Y - sky_Y, 1e-4),
            0.0, 1.0)
        # Y falloff — full weight at sky_Y, zero at MAX_Y and above.
        # Linear (not squared) so the arms actually move.
        y_falloff = np.clip(
            (GALAXY_SHADOW_LIFT_MAX_Y - Y_cur) / GALAXY_SHADOW_LIFT_MAX_Y,
            0.0, 1.0)
        # Widen the body mask envelope so arms at 2-3× radius still
        # get partial weight. b_mask^0.35 turns σ=200 Gaussian into
        # ~σ=340 effective coverage without losing the core preference.
        wide_body = b_mask ** 0.35
        # Also protect any star pixels from being lifted (they'd bloom).
        star_avoid = 1.0 - star_map
        shadow_weight = (content * y_falloff * wide_body * star_avoid *
                          GALAXY_SHADOW_LIFT_STRENGTH)
        Y_new = Y_cur + shadow_weight * (1.0 - Y_cur)
        scale = np.where(Y_cur > 1e-6,
                          Y_new / np.maximum(Y_cur, 1e-6),
                          1.0).astype(np.float32)
        rgb = np.clip(rgb * scale[..., None], 0.0, 1.0)
        n_lifted = int((shadow_weight > 0.02).sum())
        avg_lift = float(shadow_weight[shadow_weight > 0.02].mean()) if n_lifted else 0.0
        print(f"galaxy_finish: shadow lift strength={GALAXY_SHADOW_LIFT_STRENGTH:.2f} "
              f"max_Y={GALAXY_SHADOW_LIFT_MAX_Y:.2f}  "
              f"sky_Y={sky_Y:.3f}  "
              f"({n_lifted} px lifted, avg weight={avg_lift:.3f})")

    # 4. Sky-only chroma neutralization (uses combined protection)
    if GALAXY_CHROMA_F > 0:
        rgb, (Cb_sky, Cr_sky, correct) = sky_chroma_neutralize(
            rgb, combined_protect, GALAXY_CHROMA_F, GALAXY_CHROMA_PROTECT,
            target_mode=GALAXY_CHROMA_TARGET)
        print(f"galaxy_finish: chroma-neutralize F={GALAXY_CHROMA_F:.2f} "
              f"protect={GALAXY_CHROMA_PROTECT:.2f}  mode={GALAXY_CHROMA_TARGET}  "
              f"target=(Cb={Cb_sky:.4f}, Cr={Cr_sky:.4f})  "
              f"sky_correct_avg={float(correct.mean()):.3f}")

    # 5. Star brighten — same additive gaussian trick as cluster_finish,
    # but only for stars OUTSIDE the galaxy body (body_mask < 0.15).
    # Otherwise bright arm knots and HII regions get treated as stars
    # and puff up under the brighten pass.
    STAR_BRIGHTEN_STRENGTH = float(_env("STAR_BRIGHTEN_STRENGTH", 0.0))
    STAR_BRIGHTEN_PSF      = float(_env("STAR_BRIGHTEN_PSF",      3.0))
    STAR_BRIGHTEN_MIN_Y    = float(_env("STAR_BRIGHTEN_MIN_Y",    0.30))
    STAR_BRIGHTEN_MIN_PROM = float(_env("STAR_BRIGHTEN_MIN_PROM", 0.08))
    if STAR_BRIGHTEN_STRENGTH > 0:
        Y_in = luminance(rgb).astype(np.float32)
        med_b = median_filter(Y_in, size=11)
        stars_mask = ((maximum_filter(Y_in, size=3) == Y_in) &
                        (Y_in > STAR_BRIGHTEN_MIN_Y) &
                        ((Y_in - med_b) > STAR_BRIGHTEN_MIN_PROM) &
                        (b_mask < 0.15))            # ← galaxy body excluded
        sy_b, sx_b = np.where(stars_mask)
        sh_b = Y_in[sy_b, sx_b]
        H2, W2 = Y_in.shape
        s = STAR_BRIGHTEN_PSF
        r = int(3*s) + 1
        boost = np.zeros_like(Y_in)
        for x, y, h in zip(sx_b, sy_b, sh_b):
            y0, y1 = max(0, y-r), min(H2, y+r+1)
            x0, x1 = max(0, x-r), min(W2, x+r+1)
            ly = np.arange(y0, y1)[:, None] - y
            lx = np.arange(x0, x1)[None, :] - x
            boost[y0:y1, x0:x1] += (h * STAR_BRIGHTEN_STRENGTH) * \
                np.exp(-(ly*ly + lx*lx) / (2 * s * s))
        rgb = rgb + boost[..., None]
        print(f"galaxy_finish: star brighten strength={STAR_BRIGHTEN_STRENGTH:.2f} "
              f"PSF={STAR_BRIGHTEN_PSF:.1f}px  ({len(sx_b):,} field stars widened, "
              f"body pixels excluded)")

        # 6. Post-brighten sky denoise (only in the sky, not body).
        POST_BRIGHTEN_BM3D_SIGMA = float(_env("POST_BRIGHTEN_BM3D_SIGMA", 0.0))
        POST_BRIGHTEN_MASK_Y     = float(_env("POST_BRIGHTEN_MASK_Y",     0.20))
        POST_BRIGHTEN_BLEND      = float(_env("POST_BRIGHTEN_BLEND",      0.04))
        if POST_BRIGHTEN_BM3D_SIGMA > 0:
            try:
                import bm3d as _bm3d
                Y_now = luminance(rgb).astype(np.float32)
                Y_clean = _bm3d.bm3d(Y_now.astype(np.float64),
                                       sigma_psd=POST_BRIGHTEN_BM3D_SIGMA)
                Y_clean = np.clip(Y_clean, 0.0, 1.0).astype(np.float32)
                lo = POST_BRIGHTEN_MASK_Y - POST_BRIGHTEN_BLEND
                hi = POST_BRIGHTEN_MASK_Y
                w = np.clip((hi - Y_now) / max(POST_BRIGHTEN_BLEND, 1e-6), 0.0, 1.0)
                # Body-protection: also block the denoise from body pixels
                # so arm/dust-lane structure isn't smoothed away.
                w = w * (1.0 - b_mask)
                scale = np.where(Y_now > 1e-6, Y_clean / np.maximum(Y_now, 1e-6), 1.0)
                scale = 1.0 + (scale - 1.0) * w
                rgb = rgb * scale[..., None]
                print(f"galaxy_finish: post-brighten sky denoise "
                      f"σ={POST_BRIGHTEN_BM3D_SIGMA:.3f} "
                      f"({(w > 0.5).mean()*100:.1f}% of pixels)")
            except ImportError:
                print("galaxy_finish: bm3d not installed — skip post-brighten denoise")

    # Save
    rgb = np.clip(rgb, 0.0, 1.0)
    out8 = (rgb * 255.0 + 0.5).astype(np.uint8)
    out_img = Image.fromarray(out8)
    ext = dst.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        out_img.save(dst, quality=95, subsampling=1, optimize=True)
        png_dst = dst.with_suffix(".png")
        out_img.save(png_dst, optimize=True)
    elif ext == ".png":
        out_img.save(dst, optimize=True)
        jpg_dst = dst.with_suffix(".jpg")
        out_img.save(jpg_dst, quality=95, subsampling=1, optimize=True)
    else:
        out_img.save(dst)
    print(f"galaxy_finish: processed → {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
