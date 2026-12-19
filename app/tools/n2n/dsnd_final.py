#!/usr/bin/env python3
"""DSND as the final denoiser on STRETCHED data (owner 2026-12-04: "DSND needs to be added after pretty much
everything is finished as it is going to be a denoiser operating on stretched data" / "final AI denoise should be
removed because DSND will replace it as the post linear data denoiser").

The phase-4 net (trained on time-split pairs through GraXpert 0.80 + one shared production stretch) runs on the
finished picture in 512 px tiles (GPU calls stay tile-sized). BRIGHTNESS ONLY: the net's change in luminance is added
to all three channels alike, so the colours are never touched (owner 11-24: it "messes with color").

    python tools/n2n/dsnd_final.py IN.(jpg|png|fits) OUT.jpg [--ckpt runs/phase4/final.pt] [--strength 1.0]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
CKPT = ROOT / "experiments" / "n2n" / "runs" / "phase4" / "final.pt"


def load_rgb01(p: Path) -> np.ndarray:
    """(3, H, W) float32 RGB in 0..1, rows top-down."""
    if p.suffix.lower() in (".fits", ".fit"):
        from astropy.io import fits
        d = fits.getdata(str(p)).astype(np.float32)
        d = d[None] if d.ndim == 2 else d
        d = d / (65535.0 if d.max() > 5 else 1.0)
        return np.ascontiguousarray(np.clip(d[:, ::-1], 0, 1))            # FITS rows are bottom-up
    im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_UNCHANGED)
    im = im.astype(np.float32) / (65535.0 if im.dtype == np.uint16 or im.max() > 255 else 255.0)
    return np.ascontiguousarray(np.moveaxis(im[..., :3][..., ::-1], -1, 0))


def denoise(rgb: np.ndarray, ckpt: Path = CKPT, strength: float = 1.0, fine: float = 1.2) -> np.ndarray:
    import torch
    import infer as I
    from model import load_model
    model, _cfg = load_model(str(ckpt), "cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    with torch.no_grad():
        out, _secs = I.infer_array(model, rgb)
    dL = out.mean(axis=0) - rgb.mean(axis=0)            # brightness only: colour untouched
    if fine > 0:
        # only the net's FINE change (< ~2 px, the grain the owner rejects): at full strength it also smeared NGC 7000's
        # dust filaments (subject 2-8 px kept 0.67); fine-only kept 0.87-0.96 with 0-1 px grain 6.24 -> 1.09 (12-04)
        dL = dL - cv2.GaussianBlur(dL, (0, 0), fine)
    return np.clip(rgb + strength * dL[None], 0, 1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--ckpt", type=Path, default=CKPT)
    ap.add_argument("--strength", type=float, default=1.0)
    ap.add_argument("--fine", type=float, default=1.2, help="keep only the net's change finer than this blur (px); 0 = all")
    a = ap.parse_args()
    rgb = load_rgb01(a.src)
    out = denoise(rgb, a.ckpt, a.strength, a.fine)
    bgr = (np.moveaxis(out, 0, -1)[..., ::-1] * 255 + 0.5).astype(np.uint8)
    ext = Path(a.dst).suffix.lower() or ".jpg"          # owner 2026-12-11: PNG between steps (each JPEG re-save stacked boxes round the stars); the format follows the name
    cv2.imencode(ext, bgr, [cv2.IMWRITE_JPEG_QUALITY, 95] if ext in (".jpg", ".jpeg") else [])[1].tofile(str(a.dst))
    print(f"dsnd_final: {a.src.name} -> {a.dst.name} (strength {a.strength}, {a.ckpt.parent.name}/{a.ckpt.name})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
