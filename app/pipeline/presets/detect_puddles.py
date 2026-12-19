#!/usr/bin/env python3
"""
detect_puddles.py — quantify blotchy denoise artefacts.

A "puddle" is a connected region of pixels whose deviation from the local
mean is unusually LOW (below what pure random noise would produce). This
is the signature of collaborative-filter denoisers (BM3D, NLM, bilateral,
DA3D) that group similar patches and average them together — creating
visible "puddles" of similar values in what should be uniform noise.

The detector:
  1. Compute Y-channel luminance
  2. Local mean via Gaussian blur
  3. Deviation = |Y - local_mean|
  4. Puddle candidates: deviation < ratio × global_median_deviation
  5. Connected components; keep those ≥ min_puddle_px in size
  6. Report count, total area, largest, and % of sky area affected

Usage:
    detect_puddles.py <image.jpg> [<image2.jpg> ...]

Outputs:
  - Stdout: per-image puddle statistics
  - <image>_puddles.png: red-overlay visualization of detected puddles
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, label as ndi_label


def find_puddles(
    rgb: np.ndarray,
    local_sigma: float = 6,
    dev_threshold_ratio: float = 0.5,
    min_puddle_px: int = 25,
    star_mask_y: float = 0.25,
) -> tuple[np.ndarray, dict]:
    """Detect blotchy regions where pixels are unusually similar to neighbors.

    Args:
        rgb: image (H,W,3) in [0,1] range
        local_sigma: spatial scale for local-mean calculation (px)
        dev_threshold_ratio: puddle iff |Y - local_mean| <
            ratio × global_median_deviation. Lower = stricter.
        min_puddle_px: minimum connected-region size to count
        star_mask_y: pixels above this Y (stars, cluster) excluded

    Returns:
        (mask, stats) — boolean puddle mask + statistics dict
    """
    Y = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    sky_mask = Y < star_mask_y
    local_mean = gaussian_filter(Y, sigma=local_sigma)
    deviation = np.abs(Y - local_mean)
    global_dev = float(np.median(deviation[sky_mask]))
    candidate = (deviation < global_dev * dev_threshold_ratio) & sky_mask
    labeled, n = ndi_label(candidate)
    sizes = np.bincount(labeled.ravel())
    sizes[0] = 0
    valid_ids = np.where(sizes >= min_puddle_px)[0]
    final_mask = np.isin(labeled, valid_ids)
    stats = {
        "total_puddles":     int(len(valid_ids)),
        "total_puddle_px":   int(final_mask.sum()),
        "largest_puddle_px": int(sizes[valid_ids].max()) if len(valid_ids) > 0 else 0,
        "puddle_area_frac":  float(final_mask.sum() / max(sky_mask.sum(), 1)),
        "global_dev":        global_dev,
    }
    return final_mask, stats


def render_overlay(rgb: np.ndarray, mask: np.ndarray) -> Image.Image:
    """Render puddle mask as red overlay on the source image."""
    img = rgb.copy()
    img[..., 0] = np.maximum(img[..., 0], mask * 0.9)
    img[..., 1] = img[..., 1] * (1 - mask * 0.5)
    img[..., 2] = img[..., 2] * (1 - mask * 0.5)
    return Image.fromarray((img * 255).clip(0, 255).astype(np.uint8))


def main() -> int:
    if len(sys.argv) < 2:
        print(f"usage: {sys.argv[0]} <image.jpg> [<image2.jpg> ...]", file=sys.stderr)
        return 2
    print(f"{'FILE':30s}  {'PUDDLES':>8s}  {'PX':>10s}  {'LARGEST':>8s}  {'% SKY':>6s}")
    for path_str in sys.argv[1:]:
        path = Path(path_str)
        rgb = np.asarray(Image.open(path), dtype=np.float32) / 255
        mask, stats = find_puddles(rgb)
        overlay_path = path.with_name(path.stem + "_puddles.png")
        render_overlay(rgb, mask).save(overlay_path)
        print(f"{path.name[:30]:30s}  {stats['total_puddles']:>8d}  "
              f"{stats['total_puddle_px']:>10,d}  {stats['largest_puddle_px']:>8,d}  "
              f"{stats['puddle_area_frac']*100:>5.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
