#!/usr/bin/env python3
"""Blend two FINISHED renders of the same frame by how bright the region is.

WHY THIS IS A SEPARATE STEP AND NOT A PIPELINE STAGE
====================================================
A bright emission nebula wants a harder tone curve than the faint sky around
it. One midtone cannot serve both: measured on M 8 at 6h48m against a 32-inch
reference of the same field (experiments/core_ref), midtone 0.42 leaves the
Lagoon's core a flat mass at 0.44x the reference's tonal span, while 0.70
reads the core properly and costs 28.5% of the faint cloud signal at the frame
edges.

The obvious fix — blend the two CURVES inside uniform_noise, before the rest
of the chain runs — was built, measured and REMOVED. Two faults, both from
blending mid-pipeline:

  * A dark moat around every nebula. The region mask is a blurred blob whose
    edge does not follow the nebulosity, and across that edge the output
    swings between mtf(x, 0.70) and mtf(x, 0.40) while the data barely
    changes. The brightness step follows the mask, not the sky. Softening the
    mask to a non-saturating sigmoid fixed this one.
  * Pure black around the core. NOT from the blend — a convex combination of
    two curves cannot fall below either of them. The last stage places the sky
    by SUBTRACTING a constant, `out + (target - median(sky))`, and a hybrid
    image has a sky the constant was not computed for, so the subtraction runs
    long and clips. Proven: identical render with the shift off has 0.000%
    pure black against 0.169%.

Blending two FINISHED images has neither problem, because there is no stage
left afterwards to react. Each endpoint went through the whole chain and had
its own sky placed by its own correctly-sized constant, so neither has crushed
blacks — and a convex blend of two valid images is bounded by two valid
images. Measured on M 8: 20 pass / 0 warn / 0 fail, pure black 0.016% against
0.030% and 0.044% for the two endpoints it is made from.

    python pipeline/core_blend.py FAINT.jpg BRIGHT.jpg OUT.jpg \
        [--k 3] [--sigma 120] [--centre-pct 88] [--dump-mask M.png]

FAINT is the gentler render (lower midtone), BRIGHT the harder one. The mask
is computed from the BRIGHT render's own luminance.
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np


def region_mask(g: np.ndarray, sigma: float, k: float, centre_pct: float) -> np.ndarray:
    """0-1 weight for how bright the REGION is. 1 = take the bright render.

    Three properties, all of them measurable and all of them required — a
    percentile-and-clip mask fails every one and digs the moat above:

      low borders        no visible edge anywhere
      extremes only      no large blobs of pure white or pure black
      gradual gradients  the hand-over is a ramp, not a boundary

    A logistic on a robustly-scaled variable has no clip in it, so it cannot
    produce a flat region at either end. Measured on M 8 at sigma 200 k 6:
    0.00% pure black, 0.00% pure white, 100% of the frame partially blended,
    steepest gradient 0.017/px against the percentile mask's 0.153.

    `k` is in robust sigmas so it self-scales per image. Larger k is gentler,
    and gentler also means weaker — the softest masks tested reached only
    0.70x the reference core span against 0.87x for a hard one, so this is a
    real trade rather than a free parameter.
    """
    b = cv2.GaussianBlur(g, (0, 0), sigma)
    med = float(np.median(b))
    scale = float(np.median(np.abs(b - med))) * 1.4826 or 1e-6
    c = float(np.percentile(b, centre_pct))
    z = (b - c) / (max(k, 1e-6) * scale)
    return (1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))).astype(np.float32)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("faint", type=Path, help="the gentler render (lower midtone)")
    p.add_argument("bright", type=Path, help="the harder render (higher midtone)")
    p.add_argument("out", type=Path)
    p.add_argument("--k", type=float, default=3.0,
                   help="mask softness in robust sigmas; larger is gentler "
                        "AND weaker (default 3)")
    p.add_argument("--sigma", type=float, default=120.0,
                   help="blur, in px, at which 'bright region' is judged. "
                        "Large on purpose: it has to describe a "
                        "neighbourhood, not a pixel (default 120)")
    p.add_argument("--centre-pct", type=float, default=88.0,
                   help="percentile the hand-over sits at (default 88)")
    p.add_argument("--dump-mask", type=Path, default=None)
    a = p.parse_args()

    f = cv2.imread(str(a.faint))
    b = cv2.imread(str(a.bright))
    if f is None or b is None:
        print(f"! could not read {a.faint if f is None else a.bright}")
        return 1
    if f.shape != b.shape:
        print(f"! the two renders differ in shape: {f.shape} vs {b.shape}. "
              f"They must be the same frame from the same master.")
        return 1

    F = f.astype(np.float32) / 255.0
    B = b.astype(np.float32) / 255.0
    w = region_mask(B.mean(axis=2), a.sigma, a.k, a.centre_pct)
    out = np.clip(B * w[..., None] + F * (1.0 - w[..., None]), 0.0, 1.0)

    # Report the three mask properties, so a bad mask is visible in the log
    # rather than only in the picture.
    gr = (np.abs(cv2.Sobel(w, cv2.CV_32F, 1, 0, ksize=3))
          + np.abs(cv2.Sobel(w, cv2.CV_32F, 0, 1, ksize=3)))
    print(f"mask: {100*float((w<=0.01).mean()):.2f}% pure faint, "
          f"{100*float((w>=0.99).mean()):.2f}% pure bright, "
          f"{100*float(((w>0.01)&(w<0.99)).mean()):.1f}% blended, "
          f"steepest gradient {gr.max():.5f}/px")
    for name, im in (("faint ", F), ("bright", B), ("blend ", out)):
        l = im.max(axis=2)
        print(f"  {name}: sky p20 {np.percentile(l,20):.4f}  "
              f"pure black {100*float((l<=0.002).mean()):.3f}%  max {l.max():.4f}")

    if a.dump_mask:
        a.dump_mask.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(a.dump_mask), (w * 255).astype(np.uint8))
        print(f"mask -> {a.dump_mask}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(a.out), (out * 255).astype(np.uint8),
                [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"core_blend -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
