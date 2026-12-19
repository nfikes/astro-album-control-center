#!/usr/bin/env python3
"""Multiscale noise reduction on the finished frame, every class (owner 2026-11-29 review of the
album run: noise flagged on every photo, "keep the sharpness ... while getting rid of the noise").

    python multiscale_nr.py <in.fits> <out_stem> [--strength 1.0] [--jpg final.jpg]

The picture is split into octave bands (1-2, 2-4 ... 64-128 px, relative to a 3640-px frame, so a
2x render treats the same sky sizes) and each band's coefficients are shrunk by their own SNR:
c * c^2 / (c^2 + (k sigma_band)^2). sigma_band is the band's noise, measured once over the frame's
darker half; the shrink is then the same rule at every pixel -- no regions, no masks (the no-visible-
regions rule): a star, a dust lane or a nebula edge stands far above its band's noise and passes,
the sky's grain and mottle do not. Luminance and colour apart:
  L      bands 2-4 .. 16-32 px (the "murk", 4-64 px, that GraXpert's AI denoiser cannot reach); the
         finest grain (<2 px) is kept, as NASA's renders keep it, and the broad bands are the sky
         fit's job (shrinking them thinned faint galaxy halos: M 63 glow -19% at 64-128 px)
  colour every band 1-128 px, harder: the sky's green/magenta wander ("the sky color looks a bit
         colorful though and not straight black", M 45) is colour noise at the broad end
Prototype on the album JPEGs (2026-11-29): M 42 4-32 px sky texture 0.305/0.222/0.165/0.113 ->
0.178/0.106/0.077/0.069 L, stars 47.8 -> 48.2; M 63 colour wander 0.73 -> 0.24.
Writes <out_stem>.fits (float, same layout as the input) and, with --jpg, the JPEG.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits

SIG = [1, 2, 4, 8, 16, 32, 64, 128]                # band edges, px at 3640 px on the long side
K_L = [0.0, 1.5, 2.5, 3.0, 3.0, 2.0, 0.0, 0.0]      # luminance: bands 0-1 .. 64-128 px
K_C = [2.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0]      # colour
REF_LONG = 3640.0


def _shrink(x: np.ndarray, sky: np.ndarray, ks: list[float], sig: list[float]) -> tuple[np.ndarray, list]:
    G = [x] + [cv2.GaussianBlur(x, (0, 0), s) for s in sig]
    out = G[-1].copy()
    said = []
    for i, k in enumerate(ks):
        d = G[i] - G[i + 1]
        if k <= 0:
            out += d
            continue
        v = d[sky]
        s = 1.4826 * float(np.median(np.abs(v - np.median(v)))) or 1e-9
        t2 = (k * s) ** 2
        out += d * (d * d) / (d * d + t2)
        said.append(round(s, 4))
    return out, said


def nr_bgr(bgr: np.ndarray, strength: float = 1.0) -> tuple[np.ndarray, dict]:
    """bgr: H x W x 3 float in 0..1. Returns the reduced frame and the band noises measured."""
    H, W = bgr.shape[:2]
    scale = max(H, W) / REF_LONG
    sig = [s * scale for s in SIG]
    lab = cv2.cvtColor(bgr.astype(np.float32), cv2.COLOR_BGR2Lab)
    lum = cv2.GaussianBlur(lab[..., 0], (0, 0), 16 * scale)
    sky = lum <= np.percentile(lum, 50)            # where each band's noise is MEASURED only
    L, nL = _shrink(lab[..., 0], sky, [k * strength for k in K_L], sig)
    lab[..., 0] = np.clip(L, 0, 100)
    nC = []
    for c in (1, 2):
        v, n = _shrink(lab[..., c], sky, [k * strength for k in K_C], sig)
        lab[..., c] = v
        nC.append(n)
    out = np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2BGR), 0, 1)
    return out, {"scale": round(scale, 2), "noise_L": nL, "noise_ab": nC}


def load_bgr(p: Path) -> np.ndarray:
    d = fits.getdata(str(p)).astype(np.float32)
    d = d / 65535.0 if d.max() > 5 else d
    return np.clip(np.moveaxis(d, 0, -1)[::-1][..., ::-1], 0, 1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path, help="output stem (.fits is added)")
    ap.add_argument("--strength", type=float, default=1.0, help="multiplies every band's k (0 = off)")
    ap.add_argument("--jpg", type=Path, default=None)
    a = ap.parse_args()
    bgr = load_bgr(a.src)
    out, info = nr_bgr(bgr, a.strength)
    fits.writeto(str(a.out.with_suffix(".fits")),
                 np.moveaxis(out[::-1][..., ::-1], -1, 0).astype(np.float32), overwrite=True)
    if a.jpg:
        a.jpg.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(a.jpg), (out * 255 + 0.5).astype(np.uint8), ([cv2.IMWRITE_JPEG_QUALITY, 95] if str(a.jpg).lower().endswith(('.jpg', '.jpeg')) else []))
    print(f"multiscale noise reduction (strength {a.strength}, scale x{info['scale']}): band noise L "
          f"{info['noise_L']}, colour {info['noise_ab'][0][:4]}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
