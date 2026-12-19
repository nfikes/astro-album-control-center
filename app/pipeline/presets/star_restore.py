#!/usr/bin/env python3
"""The stars as they were before the final AI denoise (owner 2026-11-29: "stars too dim" on 28 photos).

    python star_restore.py <denoised.fits> <before.fits> <stars.fits> <out_stem> [--jpg final.jpg]

The stars measure L 72-77 above their background at the star layer and lose ~14 L by the shipped JPEG:
the final AI denoise passes soften every peak. Where the StarNet star layer has a star (its luminance,
eased from 0.04 to 0.20, grown 1 px and feathered 1.5 px), the pixel is taken back from the frame before
the denoise; everywhere else the denoised frame stays. The star layer is the split the owner allows
(StarNet), not a drawn region. All three inputs share the frame's layout (C x H x W, bottom-up); a star
layer of another size (the 2x pass) is resized to the frame.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits


CROWDED = 0.10                 # share of the frame the usual star restore would take back
CROWDED_EASE = (0.10, 0.30)    # star-layer luminance eased over this range in a crowded field (else 0.04-0.20)


def _load(p: Path) -> np.ndarray:
    d = fits.getdata(str(p)).astype(np.float32)
    d = d / 65535.0 if d.max() > 5 else d
    return d if d.ndim == 3 else d[None].repeat(3, axis=0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("denoised", type=Path)
    ap.add_argument("before", type=Path)
    ap.add_argument("stars", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--jpg", type=Path, default=None)
    a = ap.parse_args()
    dn, pre, st = _load(a.denoised), _load(a.before), _load(a.stars)
    H, W = dn.shape[1:]
    Ls = st.mean(axis=0)
    if Ls.shape != (H, W):
        Ls = cv2.resize(Ls, (W, H), interpolation=cv2.INTER_AREA)
    def weight(lo: float, hi: float) -> np.ndarray:
        t = np.clip((Ls - lo) / (hi - lo), 0, 1)
        return cv2.GaussianBlur(cv2.dilate(t * t * (3 - 2 * t), np.ones((3, 3), np.uint8)), (0, 0), 1.5)
    w = weight(0.04, 0.20)
    if float((w > 0.5).mean()) > CROWDED:
        # CROWDED FIELD (owner 2026-12-01, noise): in a dense Milky Way field the faint stars and the sky between
        # them were taken back un-denoised (NGC 6871: 27% of the frame, NGC 7000: 3%). There only clearly
        # visible stars come back: sky noise 1.39 -> 1.23 at the same denoise, no rings at 2x.
        print(f"  crowded field: {100 * float((w > 0.5).mean()):.1f}% would come back; stars from L {CROWDED_EASE[0]} only")
        w = weight(*CROWDED_EASE)
    out = (dn + w[None] * (pre - dn)).astype(np.float32)
    fits.writeto(str(a.out.with_suffix(".fits")), out, overwrite=True)
    if a.jpg:
        bgr = np.clip(np.moveaxis(out, 0, -1)[::-1][..., ::-1], 0, 1)
        cv2.imwrite(str(a.jpg), (bgr * 255 + 0.5).astype(np.uint8), ([cv2.IMWRITE_JPEG_QUALITY, 95] if str(a.jpg).lower().endswith(('.jpg', '.jpeg')) else []))
    print(f"  star restore: {100 * float((w > 0.5).mean()):.2f}% of the frame taken back from before the final denoise")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
