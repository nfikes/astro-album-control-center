#!/usr/bin/env python3
"""
Nebula finish: chroma-only YCbCr denoise.

The final stage of the nebula pipeline, after Siril + GraXpert. Preserves
the luminance channel (all structural detail) while heavily smoothing
Cb + Cr chroma channels — the fix for the blue-channel noise excess
that atmospheric extinction leaves on low-altitude Sagittarius targets
like M20 shot from northern latitudes.

Usage:
    nebula_finish.py <input.jpg> <output.jpg>

Was iter 18 / 19 in the M20 iteration series. Numeric result: blue
channel noise dropped from 2.5× M31 (iter 17, after GraXpert only)
to 1.3× M31 (iter 19). Median filter size + gaussian sigma tuned so
the Trifid reflection lobe's blue color survives while sky chroma
speckle is crushed.
"""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
try:
    import imageio.v3 as iio
except ImportError:
    import imageio as iio                    # type: ignore
from PIL import Image
from scipy.ndimage import median_filter, gaussian_filter

# Iter-19 parameters — the point where sky roughness matched M31 without
# washing out the reflection lobe. Bumping further starts to soften color.
MEDIAN_SIZE  = 9
GAUSSIAN_SIGMA = 5.5


def rgb_to_ycbcr(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """BT.709 with Cb/Cr biased +0.5 so both live in [0,1]."""
    Y  =  0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    Cb = -0.1146 * rgb[..., 0] - 0.3854 * rgb[..., 1] + 0.5000 * rgb[..., 2] + 0.5
    Cr =  0.5000 * rgb[..., 0] - 0.4542 * rgb[..., 1] - 0.0458 * rgb[..., 2] + 0.5
    return Y, Cb, Cr


def ycbcr_to_rgb(Y: np.ndarray, Cb: np.ndarray, Cr: np.ndarray) -> np.ndarray:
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
    if not src.exists():
        print(f"input not found: {src}", file=sys.stderr)
        return 1

    print(f"[nebula_finish] chroma denoise on {src.name}")

    # Load — detect bit depth. TIFFs may be 16-bit; JPEGs are always 8-bit.
    if src.suffix.lower() in (".tif", ".tiff"):
        raw = iio.imread(src)
        if raw.dtype == np.uint16:
            max_in = 65535.0
        else:
            max_in = 255.0
        arr = raw.astype(np.float32) / max_in
    else:
        arr = np.array(Image.open(src).convert("RGB"), dtype=np.float32) / 255.0
        max_in = 255.0

    Y, Cb, Cr = rgb_to_ycbcr(arr)
    print(f"                Cb std before: {Cb.std():.4f}")
    Cb = gaussian_filter(median_filter(Cb, size=MEDIAN_SIZE), sigma=GAUSSIAN_SIGMA)
    Cr = gaussian_filter(median_filter(Cr, size=MEDIAN_SIZE), sigma=GAUSSIAN_SIGMA)
    print(f"                Cb std after:  {Cb.std():.4f}")

    rgb = np.clip(ycbcr_to_rgb(Y, Cb, Cr), 0.0, 1.0)

    # Preserve bit depth on output. imageio handles 16-bit RGB tif cleanly.
    if dst.suffix.lower() in (".tif", ".tiff"):
        iio.imwrite(dst, (rgb * 65535).astype(np.uint16))
    else:
        Image.fromarray((rgb * 255).astype(np.uint8)).save(dst, quality=94, subsampling=1)
    print(f"[nebula_finish] wrote {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
