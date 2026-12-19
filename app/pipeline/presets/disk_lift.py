#!/usr/bin/env python3
"""Stage 9 of the protected galaxy chain: lift the disk relative to the core, luminance only.

    python disk_lift.py <in.fits> <out_stem> --map F:G ... [--jpg final.jpg]

A luminance GAIN by brightness: "f:g" pairs, f = fraction of the core's height above sky on
the 40-px field (0 sky, 1 core, above 1 the nucleus), g = multiplier on the sky-subtracted
light, piecewise linear between them. It is the disk tone of the accepted M 31 print
(2026-10-25), where a GHS render's tone was transferred onto the chain's render; measured
there, the gain rises from 1 at the sky edge to 2.5 across the mid disk and falls back to 1 at
the nucleus, so the sky, the core and the highlight ceiling are unchanged.

Runs AFTER the AI denoise, as the print did: lifting first and denoising after left the lanes
25-35% murkier (GraXpert keeps more texture where the signal is brighter). So the stars are
already screened in and are HELD: DoG peaks (4 MAD, dilated 9 px) with 25 / 40-px skirts for
the brightest, and the large-scale field is built from a star-inpainted copy so a bright
star's halo never inflates the lift around it (it came back as a 60-px glow otherwise).
Companion galaxies (secondary peaks with a local prominence above 0.03) keep their own fine
structure on a lifted surround; lifting them with the disk clipped M 32's core. Colour
(a*/b*) is put back as it was: the lift changes L alone. Writes <out_stem>.fits and, with
--jpg, the JPEG.
"""
from __future__ import annotations
import argparse
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from scipy.ndimage import maximum_filter


def load_bgr(p: Path) -> np.ndarray:
    d = fits.getdata(str(p)).astype(np.float32)
    d = d / 65535.0 if d.max() > 5 else d
    return np.clip(np.moveaxis(d, 0, -1)[::-1][..., ::-1], 0, 1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path, help="output stem (.fits is added)")
    ap.add_argument("--map", nargs="+", required=True, metavar="F:G")
    ap.add_argument("--jpg", type=Path, default=None)
    ap.add_argument("--screened-stars", type=Path, default=None,
                    help="the star layer the finisher screened on (uniform_noise "
                         "--dump-stars-fits): lift ONLY the dust under the stars, then screen "
                         "the same stars back. Off by default (2026-11-26: lifting the finished "
                         "frame put a grey glow round M 31's bright stars)")
    a = ap.parse_args()

    bgr = load_bgr(a.src)
    star_layer = None
    if a.screened_stars is not None:
        # undo the screen: finished = 1 - (1 - dust)(1 - stars), so dust = 1 - (1 - finished)
        # / (1 - stars). Where a star is near white the division is unstable; the dust there
        # is whatever it is, the star covers it again when it is screened back on.
        star_layer = np.clip(load_bgr(a.screened_stars), 0, 0.98)
        bgr = np.clip(1.0 - (1.0 - bgr) / (1.0 - star_layer), 0, 1).astype(np.float32)
    lab_pre = cv2.cvtColor(bgr, cv2.COLOR_BGR2Lab)
    L = lab_pre[..., 0]
    y = bgr.mean(axis=2)
    h, w = y.shape

    # the galaxy's centre, before anything is masked: the nucleus is the
    # brightest peak in the frame and must not be taken for a star
    gy, gx = np.mgrid[0:h, 0:w]
    cy, cx = np.unravel_index(int(np.argmax(cv2.GaussianBlur(y, (0, 0), 25))), y.shape)
    rad = np.hypot(gy - cy, gx - cx)

    # ── stars: held, and inpainted out of the large-scale field ──────────
    dog = cv2.GaussianBlur(L, (0, 0), 1.5) - cv2.GaussianBlur(L, (0, 0), 5)
    mad = 1.4826 * float(np.median(np.abs(dog - np.median(dog))))
    stars = cv2.dilate((dog > 4 * max(mad, 1e-6)).astype(np.uint8), np.ones((9, 9), np.uint8))
    patch = stars.copy()
    pk = (L == maximum_filter(L, 9)) & (dog > 4 * max(mad, 1e-6)) & (L > 87.0) & (rad > 60)
    n_big = 0
    for yy_, xx_ in zip(*np.where(pk)):
        top = L[yy_, xx_] > 93.0
        cv2.circle(stars, (int(xx_), int(yy_)), 40 if top else 25, 1, -1)
        cv2.circle(patch, (int(xx_), int(yy_)), 100 if top else 50, 1, -1)
        n_big += 1
    patch[rad < 60] = 0                       # the core is galaxy, not a star to fill in
    u8 = (np.clip(y, 0, 1) * 255).astype(np.uint8)

    def field(mask):
        """40-px large-scale luminance with the masked objects inpainted out."""
        filled = np.where(mask > 0, cv2.inpaint(u8, mask, 5, cv2.INPAINT_TELEA).astype(np.float32) / 255, y)
        return cv2.GaussianBlur(filled, (0, 0), 40)

    bb = field(patch)
    sky = float(np.median(bb[bb <= np.percentile(bb, 40)]))

    # ── companions: compact objects of their own. Their fine structure is
    # held, and they are inpainted out of the field too, so the gain around
    # them is the host's disk at that spot and not their own brightness
    # (M 110 came out 1.3x brighter than the print with its own light counted).
    hold = stars.copy()
    comp_mask = np.zeros((h, w), np.uint8)
    pk2 = (bb == maximum_filter(bb, 151)) & (bb > sky + 0.03)
    n_comp = 0
    for yy_, xx_ in zip(*np.where(pk2)):
        if np.hypot(xx_ - cx, yy_ - cy) < 150:
            continue
        y0, y1 = max(0, yy_ - 150), min(h, yy_ + 151)
        x0, x1 = max(0, xx_ - 150), min(w, xx_ + 151)
        win = bb[y0:y1, x0:x1]
        rr = np.hypot(gy[y0:y1, x0:x1] - yy_, gx[y0:y1, x0:x1] - xx_)
        bg = float(np.median(win[(rr >= 80) & (rr < 120)]))
        prom = float(bb[yy_, xx_]) - bg
        if prom < 0.03:
            continue
        _, cc3 = cv2.connectedComponents(((win - bg) > 0.25 * prom).astype(np.uint8))
        comp = cv2.dilate((cc3 == cc3[yy_ - y0, xx_ - x0]).astype(np.uint8), np.ones((41, 41), np.uint8))
        hold[y0:y1, x0:x1] = np.maximum(hold[y0:y1, x0:x1], comp)
        comp_mask[y0:y1, x0:x1] = np.maximum(comp_mask[y0:y1, x0:x1], comp)
        n_comp += 1
    if n_comp:
        bb = field(np.maximum(patch, comp_mask))
        sky = float(np.median(bb[bb <= np.percentile(bb, 40)]))

    # ── the gain field, from the star- and companion-free luminance ──────
    pts = sorted((float(p.split(":")[0]), float(p.split(":")[1])) for p in a.map)
    fs, gs = [p[0] for p in pts], [p[1] for p in pts]
    core = float(np.percentile(bb, 99.9))
    fr = (bb - sky) / max(core - sky, 1e-6)
    gain = np.interp(fr, fs, gs).astype(np.float32)
    f_on = next((f for f, g_ in pts if g_ > 1.0), fs[-1])
    # The region must be a DETECTION, not a fraction: on a faint target (M 63)
    # the sky's own 40-px noise reaches a few per cent of the core's height,
    # so a fraction alone lifted sky patches into blotches. Five sigma of the
    # field's sky noise, connected to the nucleus; M 31 is unaffected.
    sig_bb = 1.4826 * float(np.median(np.abs(bb[bb <= np.percentile(bb, 40)] - sky)))
    det = (fr > f_on * 0.5) & (bb - sky > 5.0 * sig_bb)
    _, cc = cv2.connectedComponents(det.astype(np.uint8))
    region = cv2.GaussianBlur((cc == cc[cy, cx]).astype(np.float32), (0, 0), 20)
    gain = 1.0 + (gain - 1.0) * region
    holdw = np.clip(cv2.GaussianBlur(hold.astype(np.float32), (0, 0), 6), 0, 1)
    gain_fine = 1.0 + (gain - 1.0) * (1.0 - holdw)

    # ── the lift: large scale everywhere, fine structure where not held ──
    y_new = sky + (bb - sky) * gain + (y - bb) * gain_fine
    # A held star on a lifted disk still gains the disk's offset under it, and
    # the brightest cores went past white (877 px on M 31). A soft knee above
    # 0.96 keeps every pixel below white without a flat top.
    knee = 0.96
    over = y_new > knee
    y_new = np.where(over, knee + (1 - knee) * (1 - np.exp(-(y_new - knee) / (1 - knee))), y_new)
    scale = np.clip(y_new, 0, 1) / np.maximum(y, 1e-6)
    # the scale is per channel, so cap it by the brightest channel too
    scale = np.minimum(scale, 0.999 / np.maximum(bgr.max(axis=2), 1e-6))
    out = np.clip(bgr * scale[..., None], 0, 1)
    lab_post = cv2.cvtColor(out.astype(np.float32), cv2.COLOR_BGR2Lab)
    lab_post[..., 1:] = lab_pre[..., 1:]                   # luminance only
    out = np.clip(cv2.cvtColor(lab_post, cv2.COLOR_Lab2BGR), 0, 1)
    if star_layer is not None:
        out = np.clip(1.0 - (1.0 - out) * (1.0 - star_layer), 0, 1)   # the same stars, back on

    g2 = out.mean(axis=2)
    prof = [float(np.median(g2[(rad >= q - 2.5) & (rad < q + 2.5)])) for q in range(30, 801, 10)]
    prof = np.convolve(prof, np.ones(3) / 3, mode="valid")

    fits.writeto(str(a.out.with_suffix(".fits")),
                 np.moveaxis(out[::-1][..., ::-1], -1, 0).astype(np.float32), overwrite=True)
    if a.jpg:
        a.jpg.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(a.jpg), (out * 255 + 0.5).astype(np.uint8), ([cv2.IMWRITE_JPEG_QUALITY, 95] if str(a.jpg).lower().endswith(('.jpg', '.jpeg')) else []))
    print(f"disk lift: " + ", ".join(f"{f:.2f}:x{g_:.2f}" for f, g_ in pts)
          + f"; gain > 1.5 on {100 * float((gain > 1.5).mean()):.1f}% of the frame; stars held "
          f"({n_big} with skirts), {n_comp} companion(s) held; nucleus ({cx},{cy}) "
          f"{float(y[cy, cx]):.3f} -> {float(g2[cy, cx]):.3f}; {int((out >= 0.999).any(axis=2).sum())} px at white "
          f"(input {int((bgr >= 0.999).any(axis=2).sum())}); "
          f"largest upward radial step beyond 30 px {float(np.max(np.diff(prof))):+.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
