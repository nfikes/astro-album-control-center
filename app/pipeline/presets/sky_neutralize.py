#!/usr/bin/env python3
"""Post-process sky-blue neutralization.

The Siril + Cosmic Clarity pipeline leaves a residual blue cast in the
sky (Y < ~0.15) even after color denoise. This does a targeted per-pixel
pull: where Y is below the sky threshold, the B channel gets averaged
with (R+G)/2, making the sky neutral. Above the threshold, colours are
untouched — so stars and galaxy body keep their true chroma.

Usage:  sky_neutralize.py <input.jpg> <output.jpg> [--strength 0.5] [--y-thresh 0.15]
"""
import argparse
import numpy as np
from PIL import Image
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--strength", type=float, default=0.7,
                    help="Blue pull strength (0=off, 1=full pull to R/G avg)")
    p.add_argument("--y-thresh", type=float, default=0.15,
                    help="Y level below which sky-pull applies")
    p.add_argument("--y-ramp", type=float, default=0.05,
                    help="Soft ramp width (0 = hard cutoff)")
    p.add_argument("--mode", choices=["blue", "gray"], default="gray",
                    help="blue: legacy B→(R+G)/2 pull. gray: pull ALL channels "
                         "toward luma — neutralizes any cast (purple, green, ...)")
    args = p.parse_args()

    im = np.asarray(Image.open(args.input).convert("RGB"), dtype=np.float32) / 255
    R, G, B = im[..., 0], im[..., 1], im[..., 2]
    Y = 0.2126*R + 0.7152*G + 0.0722*B

    # Sky weight: 1 where Y < y-thresh, ramps down to 0 by y-thresh+y-ramp
    sky_w = np.clip(1.0 - (Y - args.y_thresh) / max(args.y_ramp, 1e-4), 0.0, 1.0)
    sky_w = sky_w * args.strength

    if args.mode == "gray":
        # Pull every channel toward luma in sky regions — removes any
        # residual cast/rainbow tint, leaves bright structure untouched.
        R_new = R * (1 - sky_w) + Y * sky_w
        G_new = G * (1 - sky_w) + Y * sky_w
        B_new = B * (1 - sky_w) + Y * sky_w
        out = np.stack([R_new, G_new, B_new], axis=-1)
    else:
        # Target for B in sky pixels: average of R and G (neutralizes blue cast)
        rg_avg = 0.5 * (R + G)
        B_new = B * (1 - sky_w) + rg_avg * sky_w
        out = np.stack([R, G, B_new], axis=-1)
    out = np.clip(out, 0, 1)
    Image.fromarray((out*255).astype(np.uint8)).save(args.output,
                                                       quality=95, subsampling=1)

    # Report
    sky_mask = Y < args.y_thresh
    if sky_mask.any():
        before = [float(c[sky_mask].mean()) for c in (R, G, B)]
        after = [float(out[..., i][sky_mask].mean()) for i in range(3)]
        print(f"sky pixels: {sky_mask.sum()} ({sky_mask.mean()*100:.1f}%)")
        print(f"  RGB in sky: {before[0]:.4f}/{before[1]:.4f}/{before[2]:.4f} → "
              f"{after[0]:.4f}/{after[1]:.4f}/{after[2]:.4f}")


if __name__ == "__main__":
    main()
