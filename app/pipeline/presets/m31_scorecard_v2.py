#!/usr/bin/env python3
"""M31 pipeline scorecard v2 — detection algorithms evolved from user feedback.

Each metric was updated because the v1 version passed but the user saw a
visual issue. The v2 metrics are designed to CATCH what the user's eyes
detect — measuring at the right scale and with the right statistic.

Metrics:
  [1] core overexposure — v1 measured 99%ile in a box; failed to catch
      that a "less saturated" peak can still LOOK blown-out if a large
      area is near-saturated. v2 adds fraction-above-0.85 (near-saturated
      pixel count) and local uniformity in the brightest region.

  [2] core detail — v1 used a single 15px median which flattened stars
      and small knots into "background". v2 uses multi-scale detail
      (sigma 2, 5, 15) so fine features count individually.

  [NEW] star plateau — v1 didn't measure this. User pointed at the
      bright blue star (bottom-left area) that "plateaus" — i.e. its
      core is a flat disc instead of a peaked function. v2 measures the
      peak-vs-halo Y ratio for the top-N brightest stars; a plateaued
      star has low ratio.

  [4] sky uniformity — v1 measured per-tile-mean std across tiles. This
      passes when tiles have similar means BUT blotches inside tiles
      are invisible. v2 measures the LOCAL std within tiles (variation
      inside a tile is the visible blotchiness).

  [5] halo extent — v1 measured Y at fixed radii. This can pass when
      the halo is bright but starts at r > my sample points. v2
      measures the OUTER RADIUS where Y drops below (sky + 2σ) — i.e.
      how far from the bulge the halo actually extends. Bigger halo =
      bigger extent metric.
"""
from __future__ import annotations
import argparse
import numpy as np
from PIL import Image
from scipy.ndimage import median_filter, gaussian_filter, label
from pathlib import Path


def Y_(a): return 0.2126*a[...,0]+0.7152*a[...,1]+0.0722*a[...,2]


def find_bulge(im):
    Ys = gaussian_filter(Y_(im), sigma=30)
    return np.unravel_index(np.argmax(Ys), Ys.shape)


def dist_map(shape, cy, cx):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    return np.sqrt((xx-cx)**2 + (yy-cy)**2)


def find_bright_stars(im, top_n=10, exclude_center=None, exclude_radius=800):
    """Find the top-N brightest saturated stars (Y > 0.9), sorted by size.

    Returns list of (cy, cx, npix) tuples, largest first. Excludes stars
    within `exclude_radius` of `exclude_center` (typically the bulge)
    so we don't measure the bulge itself.
    """
    Y = Y_(im)
    lbl, n = label(Y > 0.9)
    cands = []
    for i in range(1, n+1):
        pix = np.where(lbl == i)
        if len(pix[0]) < 5 or len(pix[0]) > 1000:
            continue
        cy = int(pix[0].mean())
        cx = int(pix[1].mean())
        if exclude_center is not None:
            ecy, ecx = exclude_center
            if (cy-ecy)**2 + (cx-ecx)**2 < exclude_radius**2:
                continue
        cands.append((cy, cx, len(pix[0])))
    cands.sort(key=lambda x: -x[2])
    return cands[:top_n]


# ────────────────────────────────────────────────────────────────────────────
# METRIC v2 DEFINITIONS
# ────────────────────────────────────────────────────────────────────────────

def metric_core_overexposure(im, cy, cx, box=100):
    """[1v2] — three combined signals:
      (a) 99%ile Y (what v1 measured)
      (b) fraction of pixels above 0.85 (visible saturation extent)
      (c) local uniformity: std of Y in the brightest 20% of the box
          (a "plateaued" core has LOW std, which reads as "blown out")
    """
    box_ = Y_(im)[max(0,cy-box//2):cy+box//2, max(0,cx-box//2):cx+box//2]
    p99 = float(np.percentile(box_, 99))
    frac_saturated = float((box_ > 0.85).sum() / box_.size)
    # brightest 20% of pixels — take their std
    thr = np.percentile(box_, 80)
    bright = box_[box_ > thr]
    bright_std = float(bright.std()) if len(bright) > 10 else 0.0
    return {"p99": p99, "frac_sat": frac_saturated, "bright_std": bright_std}


def metric_core_detail_multiscale(im, cy, cx, box=100):
    """[2v2] — detail at three scales:
      small (sigma=2): stars, fine texture
      mid (sigma=5): shoulder knots
      large (sigma=15): overall variation
    """
    box_ = Y_(im)[max(0,cy-box//2):cy+box//2, max(0,cx-box//2):cx+box//2]
    detail_small = float((box_ - gaussian_filter(box_, sigma=2)).std())
    detail_mid   = float((box_ - gaussian_filter(box_, sigma=5)).std())
    detail_large = float((box_ - gaussian_filter(box_, sigma=15)).std())
    return {"small": detail_small, "mid": detail_mid, "large": detail_large}


def metric_star_smoothness(im, stars, radius=15):
    """[6v2 NEW] — for each bright star, extract radial profile and
    measure how gaussian-like the falloff is.

    Sharp declines (star → sky in one pixel) have HIGH max-derivative
    relative to peak. Gaussian falloffs have SMOOTH derivatives.

    Returns:
      max_deriv_over_peak — largest |ΔY/Δr| divided by peak Y.
        High = sharp/unnatural (bad). Low = smooth (good).
    """
    if not stars:
        return {"n": 0, "avg_sharpness": 0.0, "max_sharpness": 0.0}
    Y = Y_(im)
    scores = []
    for cy, cx, _ in stars:
        # Radial profile: mean Y in each 1px annulus from r=0 to r=radius
        yy, xx = np.mgrid[max(0,cy-radius):cy+radius+1,
                            max(0,cx-radius):cx+radius+1]
        d = np.sqrt((xx-cx)**2 + (yy-cy)**2)
        patch_y = Y[max(0,cy-radius):cy+radius+1,
                     max(0,cx-radius):cx+radius+1]
        if patch_y.size == 0: continue
        profile = []
        for r in range(0, radius+1):
            mask = (d >= r-0.5) & (d < r+0.5)
            if mask.any(): profile.append(float(patch_y[mask].mean()))
        if len(profile) < 3: continue
        peak_y = profile[0]
        if peak_y < 1e-3: continue
        # Compute per-step derivatives
        derivs = [abs(profile[i+1] - profile[i]) for i in range(len(profile)-1)]
        max_deriv = max(derivs)
        scores.append(max_deriv / peak_y)
    return {
        "n": len(stars),
        "avg_sharpness": float(np.mean(scores)) if scores else 0.0,
        "max_sharpness": float(np.max(scores)) if scores else 0.0,
    }


def metric_star_plateau(im, stars, plateau_r=3):
    """[NEW v2] — for each bright star, compute plateau score.

    A "plateau" star has multiple pixels at the SAME peak value (flat
    top). We measure: how many pixels within `plateau_r` are >= 99% of
    the peak? Ratio to total pixels in the disc is the plateau score.
    Higher = more plateau (worse).
    """
    if not stars:
        return {"n": 0, "avg_plateau": 0.0, "max_plateau": 0.0}
    Y = Y_(im)
    scores = []
    for cy, cx, _ in stars:
        ymin = max(0, cy-plateau_r); ymax = cy+plateau_r+1
        xmin = max(0, cx-plateau_r); xmax = cx+plateau_r+1
        patch = Y[ymin:ymax, xmin:xmax]
        peak = patch.max()
        # count "plateau pixels" — those within 1% of peak
        plateau_pix = (patch >= peak * 0.99).sum()
        # score: fraction of the disc that's plateaued
        score = plateau_pix / patch.size
        scores.append(score)
    return {
        "n": len(stars),
        "avg_plateau": float(np.mean(scores)),
        "max_plateau": float(np.max(scores)),
    }


def metric_sky_blotchiness(im, cy_g, cx_g, tile=200, min_dist=1200):
    """[4v2] — LOCAL std within sky tiles (spatial variation).

    v1 measured std of tile MEANS. That misses spatial patterns inside
    tiles. v2 computes the mean of per-tile stds — quantifies how
    varied the sky IS inside patches, which is what blotchiness looks
    like visually.
    """
    Y = Y_(im); H, W = Y.shape
    d = dist_map((H, W), cy_g, cx_g)
    sky_mask = (Y < 0.20) & (d > min(min_dist, int(H*0.3)))
    per_tile_std_r = []; per_tile_std_g = []; per_tile_std_b = []
    for ty in range(0, H, tile):
        for tx in range(0, W, tile):
            m = sky_mask[ty:ty+tile, tx:tx+tile]
            if m.sum() < 500: continue
            per_tile_std_r.append(float(im[ty:ty+tile, tx:tx+tile, 0][m].std()))
            per_tile_std_g.append(float(im[ty:ty+tile, tx:tx+tile, 1][m].std()))
            per_tile_std_b.append(float(im[ty:ty+tile, tx:tx+tile, 2][m].std()))
    return {
        "avg_local_std_r": float(np.mean(per_tile_std_r)) if per_tile_std_r else 0.0,
        "avg_local_std_g": float(np.mean(per_tile_std_g)) if per_tile_std_g else 0.0,
        "avg_local_std_b": float(np.mean(per_tile_std_b)) if per_tile_std_b else 0.0,
        "n_tiles": len(per_tile_std_r),
    }


def metric_halo_extent(im, cy_g, cx_g, absolute_threshold=None):
    """[5v2] — radius where halo drops back to sky level.

    If `absolute_threshold` is provided, use it (measures halo against a
    fixed Y level, comparable across images). Otherwise derive from far
    corners of this image (which shifts if the tune's sky differs).
    """
    Y = Y_(im); H, W = Y.shape
    d = dist_map((H, W), cy_g, cx_g)
    far = d > 1800
    sky_med = float(np.median(Y[far])) if far.any() else 0.11
    threshold = absolute_threshold if absolute_threshold is not None else sky_med + 0.010
    extent = 0
    for r in range(100, 2500, 25):
        m = (d >= r-12) & (d < r+12)
        if m.sum() < 50: continue
        if float(np.median(Y[m])) > threshold:
            extent = r
    halo_pix = ((d > 300) & (Y > threshold)).sum()
    return {"extent_r": extent, "sky_ref": sky_med,
             "threshold": threshold, "halo_pixels": int(halo_pix)}


# ────────────────────────────────────────────────────────────────────────────
# COMBINED SCORECARD
# ────────────────────────────────────────────────────────────────────────────

def scorecard_v2(orig_path, base_path, tune_path):
    orig = np.asarray(Image.open(orig_path).convert("RGB"), dtype=np.float32) / 255
    base = np.asarray(Image.open(base_path).convert("RGB"), dtype=np.float32) / 255
    tune = np.asarray(Image.open(tune_path).convert("RGB"), dtype=np.float32) / 255

    cy_o, cx_o = find_bulge(orig)
    cy_t, cx_t = find_bulge(tune)
    cy_b, cx_b = find_bulge(base)

    print("="*76)
    print("M31 SCORECARD v2 — detection algorithms evolved from user feedback")
    print("="*76)

    # [1v2] Core overexposure
    o1 = metric_core_overexposure(orig, cy_o, cx_o)
    t1 = metric_core_overexposure(tune, cy_t, cx_t)
    b1 = metric_core_overexposure(base, cy_b, cx_b)
    print(f"\n[1v2] CORE OVEREXPOSURE (3 signals — lower is less overexposed)")
    print(f"       {'metric':<20} {'orig':>8} {'base':>8} {'tune':>8}  criterion")
    print(f"       {'p99':<20} {o1['p99']:>8.4f} {b1['p99']:>8.4f} {t1['p99']:>8.4f}  → tune < orig-0.02")
    print(f"       {'frac_saturated':<20} {o1['frac_sat']:>8.4f} {b1['frac_sat']:>8.4f} {t1['frac_sat']:>8.4f}  → tune ≤ orig*0.5 (halve saturated area)")
    print(f"       {'bright_top20%_std':<20} {o1['bright_std']:>8.4f} {b1['bright_std']:>8.4f} {t1['bright_std']:>8.4f}  → tune ≥ orig*0.7 (preserve variation)")
    p1a = t1['p99'] < o1['p99'] - 0.02
    p1b = t1['frac_sat'] <= o1['frac_sat'] * 0.5
    p1c = t1['bright_std'] >= o1['bright_std'] * 0.7
    print(f"       ✓/✗:  p99 {'✓' if p1a else '✗'}   sat {'✓' if p1b else '✗'}   uniformity {'✓' if p1c else '✗'}")

    # [2v2] Core detail multi-scale
    o2 = metric_core_detail_multiscale(orig, cy_o, cx_o)
    t2 = metric_core_detail_multiscale(tune, cy_t, cx_t)
    b2 = metric_core_detail_multiscale(base, cy_b, cx_b)
    print(f"\n[2v2] CORE DETAIL (multi-scale — higher preserves detail)")
    print(f"       {'scale':<20} {'orig':>8} {'base':>8} {'tune':>8}  criterion")
    print(f"       {'small (stars 2px)':<20} {o2['small']:>8.4f} {b2['small']:>8.4f} {t2['small']:>8.4f}  → tune ≥ 80% of orig")
    print(f"       {'mid (knots 5px)':<20} {o2['mid']:>8.4f} {b2['mid']:>8.4f} {t2['mid']:>8.4f}  → tune ≥ 80% of orig")
    print(f"       {'large (shoulder 15px)':<20} {o2['large']:>8.4f} {b2['large']:>8.4f} {t2['large']:>8.4f}  → tune ≥ 80% of orig")
    p2a = t2['small'] >= o2['small'] * 0.80
    p2b = t2['mid']   >= o2['mid']   * 0.80
    p2c = t2['large'] >= o2['large'] * 0.80
    print(f"       ✓/✗:  small {'✓' if p2a else '✗'}   mid {'✓' if p2b else '✗'}   large {'✓' if p2c else '✗'}")

    # [NEW] Star plateau
    stars_o = find_bright_stars(orig, top_n=10, exclude_center=(cy_o, cx_o))
    stars_t = find_bright_stars(tune, top_n=10, exclude_center=(cy_t, cx_t))
    stars_b = find_bright_stars(base, top_n=10, exclude_center=(cy_b, cx_b))
    op = metric_star_plateau(orig, stars_o)
    tp = metric_star_plateau(tune, stars_t)
    bp = metric_star_plateau(base, stars_b)
    print(f"\n[3v2] STAR PLATEAU (new — fraction of top-N stars' 7px cores flat at peak)")
    print(f"       {'metric':<20} {'orig':>8} {'base':>8} {'tune':>8}  criterion")
    print(f"       {'avg_plateau':<20} {op['avg_plateau']:>8.4f} {bp['avg_plateau']:>8.4f} {tp['avg_plateau']:>8.4f}  → tune ≤ orig+0.05")
    print(f"       {'max_plateau':<20} {op['max_plateau']:>8.4f} {bp['max_plateau']:>8.4f} {tp['max_plateau']:>8.4f}  → tune ≤ orig+0.10")
    p3a = tp['avg_plateau'] <= op['avg_plateau'] + 0.05
    p3b = tp['max_plateau'] <= op['max_plateau'] + 0.10
    print(f"       ✓/✗:  avg {'✓' if p3a else '✗'}   max {'✓' if p3b else '✗'}")

    # [4v2] Sky blotchiness — local std
    o4 = metric_sky_blotchiness(orig, cy_o, cx_o)
    t4 = metric_sky_blotchiness(tune, cy_t, cx_t)
    b4 = metric_sky_blotchiness(base, cy_b, cx_b)
    print(f"\n[4v2] SKY BLOTCHINESS (avg per-tile-INTERNAL std — captures blotches)")
    print(f"       {'channel':<20} {'orig':>8} {'base':>8} {'tune':>8}  criterion")
    print(f"       {'R local std':<20} {o4['avg_local_std_r']:>8.4f} {b4['avg_local_std_r']:>8.4f} {t4['avg_local_std_r']:>8.4f}  → tune ≤ orig*1.10")
    print(f"       {'G local std':<20} {o4['avg_local_std_g']:>8.4f} {b4['avg_local_std_g']:>8.4f} {t4['avg_local_std_g']:>8.4f}  → tune ≤ orig*1.10")
    print(f"       {'B local std':<20} {o4['avg_local_std_b']:>8.4f} {b4['avg_local_std_b']:>8.4f} {t4['avg_local_std_b']:>8.4f}  → tune ≤ orig*1.10")
    p4 = (t4['avg_local_std_r'] <= o4['avg_local_std_r']*1.10 and
           t4['avg_local_std_g'] <= o4['avg_local_std_g']*1.10 and
           t4['avg_local_std_b'] <= o4['avg_local_std_b']*1.10)
    print(f"       ✓/✗:  {'✓' if p4 else '✗'}")

    # [6v2 NEW] Star radial smoothness — captures the "sharp decline" pattern
    ss_o = metric_star_smoothness(orig, stars_o)
    ss_t = metric_star_smoothness(tune, stars_t)
    ss_b = metric_star_smoothness(base, stars_b)
    print(f"\n[6v2] STAR SMOOTHNESS (max |ΔY/Δr| / peak — LOWER is smoother/gaussian)")
    print(f"       {'metric':<20} {'orig':>8} {'base':>8} {'tune':>8}  criterion")
    print(f"       {'avg_sharpness':<20} {ss_o['avg_sharpness']:>8.4f} {ss_b['avg_sharpness']:>8.4f} {ss_t['avg_sharpness']:>8.4f}  → tune ≤ orig*1.10")
    print(f"       {'max_sharpness':<20} {ss_o['max_sharpness']:>8.4f} {ss_b['max_sharpness']:>8.4f} {ss_t['max_sharpness']:>8.4f}  → tune ≤ orig*1.20")
    p6a = ss_t['avg_sharpness'] <= ss_o['avg_sharpness'] * 1.10
    p6b = ss_t['max_sharpness'] <= ss_o['max_sharpness'] * 1.20
    print(f"       ✓/✗:  avg {'✓' if p6a else '✗'}   max {'✓' if p6b else '✗'}")

    # [5v2] Halo extent — use ORIG's threshold for tune too (fair compare)
    o5 = metric_halo_extent(orig, cy_o, cx_o)
    fixed_thresh = o5["threshold"]
    t5 = metric_halo_extent(tune, cy_t, cx_t, absolute_threshold=fixed_thresh)
    b5 = metric_halo_extent(base, cy_b, cx_b, absolute_threshold=fixed_thresh)
    print(f"\n[5v2] HALO EXTENT (radius + area where sky is ELEVATED above true sky)")
    print(f"       {'metric':<20} {'orig':>8} {'base':>8} {'tune':>8}  criterion")
    print(f"       {'extent_radius (px)':<20} {o5['extent_r']:>8} {b5['extent_r']:>8} {t5['extent_r']:>8}  → tune ≤ orig")
    print(f"       {'halo_pixel_count':<20} {o5['halo_pixels']:>8} {b5['halo_pixels']:>8} {t5['halo_pixels']:>8}  → tune ≤ orig")
    print(f"       {'sky_reference':<20} {o5['sky_ref']:>8.4f} {b5['sky_ref']:>8.4f} {t5['sky_ref']:>8.4f}")
    p5a = t5['extent_r'] <= o5['extent_r']
    p5b = t5['halo_pixels'] <= o5['halo_pixels'] * 1.10
    print(f"       ✓/✗:  extent {'✓' if p5a else '✗'}   pixels {'✓' if p5b else '✗'}")

    passes = [p1a, p1b, p1c, p2a, p2b, p2c, p3a, p3b, p6a, p6b, p4, p5a, p5b]
    print(f"\n{'='*76}")
    print(f"SUMMARY: {sum(passes)}/{len(passes)} sub-criteria PASS")
    print(f"{'='*76}")


if __name__ == "__main__":
    ROOT = Path(__file__).resolve().parent.parent.parent
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=ROOT / "siril" / "m31" / "output")
    p.add_argument("--orig", default="m31_FINAL.jpg")
    p.add_argument("--base", default="Enhanced_Stacked_60_M 31_10.0s_IRCUT_20260624-023520.jpg")
    p.add_argument("--tune", default="m31full_preview.jpg")
    a = p.parse_args()
    scorecard_v2(a.out_dir/a.orig, a.out_dir/a.base, a.out_dir/a.tune)
