#!/usr/bin/env python3
"""Apply the N2N net to the black sky only; stars and nebula keep the production denoise.

Why (owner, 2026-11-24, on the album-wide render): the net "makes the images look much
nicer" but "messes with color a bit", "struggles to keep nebula sharp" and feels "out of
focus" -- "its application needs to just be applied around the stars and nebula to just
the black sky." The net is trained to remove noise; where there is real faint structure
it returns a smoothed estimate of it. In empty sky there is nothing to smooth away.

Mask, measured per image, no per-photo knob:
  * The noise the reader would see at scale s is what the net removed there:
    n_s = robust sigma of blur_s(input - net).
  * Stars: signal net - blur_12(net) at s = 1 px, against the noise the net removed at
    1 px (there the removed part IS the noise).
  * Nebula/galaxy: blur_16(net) - sky, against the sky's OWN 16-64 px variation on the
    darkest quarter of the frame. That variation is the mottle; measured against the
    removed part instead (tiny at 16 px), the mask tripped on the mottle itself and came
    out as a patchwork (IC 1287, 2026-11-24). Sky = median of that darkest quarter; the
    frame was background-extracted before this.
  * subject = smoothstep((signal / noise - 2) / 3): 0 below 2 sigma, 1 above 5 sigma
    (the usual detection band). Stars: dilate 2 px, feather 3 px. Nebula: feather
    16 px, so it follows whole regions and the seam is soft. Max of the two.
  * out = subject * base + (1 - subject) * net. Base is the production denoise
    (GraXpert), so on stars and nebula the photo is exactly what ships today.

    python tools/n2n/sky_blend.py --input pcc.fits --net net.fits --base gx.fits \
        --output blended.fits [--mask-png mask.png]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits

LO, HI = 2.0, 5.0          # detection band, in sigma of the noise at that scale
STAR_S, NEB_S = 1.0, 16.0  # signal scales (px)
STAR_BG = 12.0             # local background under a star (px)
GROW, FEATHER = 2, 3.0     # px (stars)
NEB_FEATHER = 16.0         # px (nebula)
LEVEL_SCALE = 64.0         # px: above it the base sets the level, below it the net gives texture


def read(p: Path) -> tuple[np.ndarray, fits.Header]:
    with fits.open(str(p), memmap=False) as h:
        d = np.asarray(h[0].data, dtype=np.float32)
        hd = h[0].header.copy()
    return (d[None] if d.ndim == 2 else d), hd


def rsig(x: np.ndarray) -> float:
    v = x[::2, ::2].ravel()
    return 1.4826 * float(np.median(np.abs(v - np.median(v))))


def smooth01(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def subject_mask(inp: np.ndarray, net: np.ndarray) -> tuple[np.ndarray, dict]:
    a, d = inp.mean(axis=0), net.mean(axis=0)
    r = a - d
    b = cv2.GaussianBlur
    n_star = rsig(b(r, (0, 0), STAR_S))
    star_sig = b(d, (0, 0), STAR_S) - b(d, (0, 0), STAR_BG)
    b16 = b(d, (0, 0), NEB_S)
    b32 = b(d, (0, 0), 32)
    dark = b32 <= np.percentile(b32, 25)
    sky = float(np.median(b32[dark]))
    mott = (b16 - b(d, (0, 0), 64))[dark]
    n_neb = 1.4826 * float(np.median(np.abs(mott - np.median(mott))))
    neb_sig = b16 - sky
    m_star = smooth01((star_sig / max(n_star, 1e-12) - LO) / (HI - LO))
    m_neb = smooth01((neb_sig / max(n_neb, 1e-12) - LO) / (HI - LO))
    k = 2 * GROW + 1
    ms = np.clip(b(cv2.dilate(m_star, np.ones((k, k), np.uint8)), (0, 0), FEATHER), 0, 1)
    mn = np.clip(b(m_neb, (0, 0), NEB_FEATHER), 0, 1)
    m = np.maximum(ms, mn).astype(np.float32)
    st = {"noise_star": n_star, "noise_neb": n_neb, "sky": sky,
          "subject_frac": float((m > 0.5).mean()), "star_frac": float((m_star > 0.5).mean()),
          "neb_frac": float((m_neb > 0.5).mean())}
    return m, st


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", required=True, type=Path, help="pre-denoise linear frame")
    ap.add_argument("--net", required=True, type=Path, help="N2N output")
    ap.add_argument("--base", required=True, type=Path, help="production denoise (GraXpert)")
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--mask-png", type=Path, default=None)
    ap.add_argument("--whole", action="store_true",
                    help="no subject mask: the net applies to the whole image")
    ap.add_argument("--colour", choices=("base", "net"), default="base",
                    help="base: the net changes brightness only, colour stays the production "
                         "denoise's (default); net: the net's colour too, on the sky")
    a = ap.parse_args()
    inp, hd = read(a.input)
    net, _ = read(a.net)
    base, _ = read(a.base)
    if not (inp.shape == net.shape == base.shape):
        raise SystemExit(f"shape mismatch: {inp.shape} {net.shape} {base.shape}")
    m, st = subject_mask(inp, net)
    if a.whole:
        # the WHOLE image, uniformly (owner 2026-11-25: a sky-only mask "looks like there
        # are denoised spots and not denoised spots"); no subject is held back
        m = np.zeros_like(m)
        st = dict(st, subject_frac=0.0, star_frac=0.0, neb_frac=0.0)
    # Level first. GraXpert's denoise can move the background level (protected_stretch:
    # NGC 6946 0.0033 -> 0.0012); the net does not. Blended as they came, Gamma CrA's sky
    # (net, 0.0141) sat beside a subject at GraXpert's level (0.0081): a patchwork of two
    # levels, and the stretch anchored on the wrong one -> grey fog with dark discs round
    # the stars (2026-11-25). So the net gives TEXTURE only: its large-scale level is
    # replaced by the base's, per channel.
    lvl = []
    for c in range(net.shape[0]):
        bn = cv2.GaussianBlur(net[c], (0, 0), LEVEL_SCALE)
        bb = cv2.GaussianBlur(base[c], (0, 0), LEVEL_SCALE)
        lvl.append(float(np.median(bn - bb)))
        net[c] = net[c] - bn + bb
    print(f"[sky_blend] net level matched to the base at {LEVEL_SCALE:g} px "
          f"(median offset per channel {', '.join(f'{x:+.5f}' for x in lvl)})", flush=True)
    if a.colour == "base":
        # brightness from the net, colour from the production denoise: R-G and B-G are
        # the base's exactly, everywhere. Measured on IC 1287 (linear, 2026-11-25): the
        # net kept 88-89% of the faint subject's colour signal and turned its hue +4-6
        # deg; GraXpert kept 93-96% with no turn. Stars were not softened (peaks within
        # 1%, FWHM within 0.02 px), so the subject's loss was colour, not focus.
        dl = (net.mean(axis=0) - base.mean(axis=0)) * (1.0 - m)
        out = base + dl[None]
    else:
        out = m[None] * base + (1.0 - m[None]) * net
    fits.PrimaryHDU(np.ascontiguousarray(out, dtype=np.float32), header=hd).writeto(
        str(a.output), overwrite=True, output_verify="fix")
    if a.mask_png:
        cv2.imwrite(str(a.mask_png), (m[::-1] * 255).astype(np.uint8))   # FITS rows bottom-up
    print(f"[sky_blend] net on sky only: subject {100 * st['subject_frac']:.1f}% of frame "
          f"(stars {100 * st['star_frac']:.1f}%, nebula/galaxy {100 * st['neb_frac']:.1f}%), "
          f"noise star-scale {st['noise_star']:.3g}, nebula-scale {st['noise_neb']:.3g}",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
