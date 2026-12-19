#!/usr/bin/env python3
"""Give the galaxy back to the starless layer, and tighten star halos.

StarNet returns two layers, "stars" and "starless", and the finisher screens
the first over the second after shaping each. On M 31 the star layer is not
only stars: measured on the 2026-10-09 split, 28% of the star layer's light
within 400 px of the nucleus is EXTENDED (wider than any star), and at the
nucleus itself the layer carries 0.40 of luminance on top of a starless
core already at 0.97. The bulge, M 32 and M 110 were all classed as stars.
Screened back as "soft stars", that extended light is the glowing halo the
inner disk disappears into, and because the finisher holds its core-contrast
expansion off anything it thinks is a star, the nucleus is also exactly where
that expansion never reaches.

This stage splits the star layer into a COMPACT part and an EXTENDED part
with a grey opening (a disc the size of a star's halo), then:

  * inside the GALAXY REGION (the connected extended light of the starless
    layer, found against the sky), the extended part — and any compact peak
    sitting on the galaxy's white plateau, which is the nucleus — is moved
    into the starless layer, where the tone curve treats it as galaxy;
  * outside it, the extended part is star halos, and is kept at
    --halo-keep of its brightness. The compact part (the star itself) is
    never touched, so no star loses its core or gains an edge.

Branch of the galaxy chain for M 31 only (2026-10-23). The production driver
does not call this; `run_m31_branch.py` does, on a private copy of the split.

    python split_recover.py <work_dir> <label> [--open-radius 12]
                            [--halo-keep 1.0] [--suffix fixed] [--report-dir d]
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits


def load(p: Path) -> np.ndarray:
    """(H, W, 3) float32, FITS orientation and channel order unchanged."""
    d = fits.getdata(str(p)).astype(np.float32)
    if d.ndim == 3:
        d = np.moveaxis(d, 0, -1)
    else:
        d = np.dstack([d] * 3)
    return d


def save_like(src: Path, dest: Path, rgb: np.ndarray) -> None:
    """Write (H, W, 3) back in the source's (3, H, W) layout with its header."""
    hdr = fits.getheader(str(src))
    data = np.moveaxis(rgb.astype(np.float32), -1, 0)
    fits.writeto(str(dest), data, header=hdr, overwrite=True)


def luma(rgb: np.ndarray) -> np.ndarray:
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def galaxy_region(starless: np.ndarray, sigmas: float, min_area: int,
                  grow: int, feather: float):
    """Connected extended light of the starless layer, against its sky.

    Blurred so stars' residue does not count; components below `min_area`
    px are dropped (a bright star's StarNet residue is a few hundred px, a
    galaxy is tens of thousands); then grown and feathered so the hand-over
    has no edge. Returns (weight 0..1, component count, area px, sky, noise).
    """
    g = cv2.GaussianBlur(luma(starless), (0, 0), 15)
    sky = float(np.median(g[g <= np.percentile(g, 40)]))
    nz = 1.4826 * float(np.median(np.abs(g - np.median(g))))
    m = (g > sky + sigmas * max(nz, 1e-9)).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros_like(m)
    kept = 0
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep[lab == i] = 1
            kept += 1
    if grow > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1,) * 2)
        keep = cv2.dilate(keep, k)
    w = cv2.GaussianBlur(keep.astype(np.float32), (0, 0), feather) if feather > 0 \
        else keep.astype(np.float32)
    return np.clip(w, 0, 1), kept, int(keep.sum()), sky, nz


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("work", type=Path)
    ap.add_argument("label")
    ap.add_argument("--open-radius", type=int, default=12,
                    help="grey-opening disc radius, px. A star's whole halo "
                         "must fit inside it or the star is called extended")
    ap.add_argument("--halo-keep", type=float, default=1.0,
                    help="outside the galaxy region, keep this fraction of "
                         "the star layer's extended part (star halos). 1 = "
                         "untouched")
    ap.add_argument("--region-sigmas", type=float, default=5.0)
    ap.add_argument("--region-min-area", type=int, default=5000)
    ap.add_argument("--region-grow", type=int, default=30)
    ap.add_argument("--region-feather", type=float, default=20.0)
    ap.add_argument("--plateau", type=float, default=0.85,
                    help="starless luminance above which a compact peak in "
                         "the galaxy region is the nucleus, not a star")
    ap.add_argument("--keep-star-halos", action="store_true",
                    help="do not hand back extended light CENTRED ON A STAR (a peak whose "
                         "sharp core outshines its own extended light): that is the star's "
                         "halo, not galaxy. Off by default (2026-11-26: M 31's hand-back moved "
                         "a bright star's halo into the starless as a round blob)")
    ap.add_argument("--halo-radius", type=int, default=0,
                    help="radius kept round each such star, px (0 = 3 x --open-radius)")
    ap.add_argument("--knots", type=Path, default=None,
                    help="the Filter conditioner's knot-gate layer (FITS rows, > 0 = an H-alpha knot): StarNet puts a "
                         "compact knot's light in the star layer (M 31 2026-12-13: ~100%%), where the star nodes cap "
                         "its colour; the knots' star-layer light goes to the starless like the galaxy's")
    ap.add_argument("--suffix", default="fixed")
    ap.add_argument("--report-dir", type=Path, default=None)
    a = ap.parse_args()

    starless_p = a.work / f"{a.label}_prot_starless.fits"
    stars_p = a.work / f"starmask_{a.label}_stretched.fits"
    starless = np.clip(load(starless_p), 0, 1)
    stars = np.clip(load(stars_p), 0, None)

    # compact / extended split of the star layer
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * a.open_radius + 1,) * 2)
    extended = np.stack([cv2.morphologyEx(stars[..., c], cv2.MORPH_OPEN, k)
                         for c in range(3)], -1)
    extended = np.stack([cv2.GaussianBlur(extended[..., c], (0, 0), 3)
                         for c in range(3)], -1)
    extended = np.minimum(extended, stars)
    compact = np.clip(stars - extended, 0, None)

    region, ncomp, area, sky, nz = galaxy_region(
        starless, a.region_sigmas, a.region_min_area, a.region_grow, a.region_feather)
    print(f"galaxy region: {ncomp} component(s), {area} px "
          f"({100 * area / region.size:.1f}% of the frame); starless sky {sky:.4f}, "
          f"noise {nz:.4f}")

    # the nucleus: compact light on the galaxy's plateau
    ls = luma(starless)
    plateau = cv2.GaussianBlur((ls >= a.plateau).astype(np.float32), (0, 0), 4) * region
    nucleus = compact * plateau[..., None]

    n_kept = 0
    if a.keep_star_halos:
        # A STAR is a compact peak whose sharp core outshines the extended light under
        # it; a galaxy's centre (the nucleus, M 32, M 110) is the other way round, its
        # extended light dominates. Round each star, its extended light stays a star halo.
        from scipy.ndimage import maximum_filter
        lc, lx = luma(compact), luma(extended)
        noise_c = 1.4826 * float(np.median(np.abs(lc - np.median(lc))))
        rad = a.halo_radius or 3 * a.open_radius
        # A HALO is extended light that PEAKS at the star: a round bump standing above the
        # extended light around it. Galaxy light StarNet put in the star layer is smooth
        # under a star; protecting every star there (2102 on M 31) blocked 99% of the
        # hand-back. So: the extended light at the peak must be at least twice its own
        # surroundings (measured on a ring outside the halo), and the star a clear one.
        ring = cv2.GaussianBlur(lx, (0, 0), 2.0 * rad)
        peaks = (lc == maximum_filter(lc, 9)) & (lc > lx) & (lc > 10 * max(noise_c, 1e-6)) \
            & (lx > 2.0 * ring) & (lx - ring > 0.02) & (plateau < 0.05) & (region > 0.5)
        keep = np.zeros(region.shape, np.float32)
        for y_, x_ in zip(*np.where(peaks)):
            cv2.circle(keep, (int(x_), int(y_)), rad, 1.0, -1)
            n_kept += 1
        keep = np.clip(cv2.GaussianBlur(keep, (0, 0), max(2.0, rad / 6)), 0, 1)
        region = region * (1.0 - keep)
        print(f"star halos kept: {n_kept} star(s) inside the galaxy region keep the extended "
              f"light within {rad} px of them")

    moved = extended * region[..., None] + nucleus
    halo_w = (region + (1.0 - region) * a.halo_keep)[..., None]
    stars_fixed = np.clip(compact - nucleus + extended * (1.0 - region[..., None]) * a.halo_keep, 0, None)
    n_knot_px = 0
    if a.knots is not None and a.knots.exists():
        kl = np.nan_to_num(np.asarray(fits.getdata(str(a.knots)), np.float32))
        kl = kl if kl.ndim == 2 else kl[0]
        if kl.shape == region.shape:
            km = cv2.dilate((kl > 0).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32)
            kw = np.clip(cv2.GaussianBlur(km, (0, 0), 1.0) * 1.5, 0, 1)[..., None]
            knot_part = np.clip(compact - nucleus, 0, None) * kw
            moved = moved + knot_part
            stars_fixed = np.clip(stars_fixed - knot_part, 0, None)
            n_knot_px = int((km > 0).sum())
            print(f"knots handed back: {n_knot_px} px of the knot gate's knots leave the star layer "
                  f"({100 * float(luma(knot_part).sum()) / max(float(luma(stars).sum()), 1e-9):.2f}% of its light)")
        else:
            print(f"knot layer {kl.shape} is not this split's {region.shape}: not used")
    starless_fixed = np.clip(1.0 - (1.0 - starless) * (1.0 - moved), 0, 1)

    lm, lt, le = luma(moved), luma(stars), luma(extended)
    inside = region > 0.5
    rep = {
        "moved_light_pct_of_star_layer": 100 * float(lm.sum()) / max(float(lt.sum()), 1e-9),
        "moved_light_pct_inside_region": 100 * float(lm[inside].sum()) / max(float(lt[inside].sum()), 1e-9),
        "halo_light_outside_region": float((le * (1 - region))[~inside].sum()),
        "halo_light_outside_after": float((le * (1 - region) * a.halo_keep)[~inside].sum()),
        "nucleus_light": float(luma(nucleus).sum()),
        "region_px": area, "region_components": ncomp,
        "open_radius": a.open_radius, "halo_keep": a.halo_keep,
        "star_halos_kept": n_kept, "knot_px_handed_back": n_knot_px,
    }
    print(f"moved into the starless: {rep['moved_light_pct_of_star_layer']:.1f}% of the star "
          f"layer's light overall, {rep['moved_light_pct_inside_region']:.1f}% of it inside "
          f"the region; nucleus light {rep['nucleus_light']:.1f}")
    print(f"star halos outside the region: {rep['halo_light_outside_region']:.1f} -> "
          f"{rep['halo_light_outside_after']:.1f} (x{a.halo_keep})")

    out_starless = a.work / f"{a.label}_prot_starless_{a.suffix}.fits"
    out_stars = a.work / f"starmask_{a.label}_stretched_{a.suffix}.fits"
    save_like(starless_p, out_starless, starless_fixed)
    save_like(stars_p, out_stars, stars_fixed)
    print(f"wrote {out_starless.name}, {out_stars.name}")

    if a.report_dir:
        a.report_dir.mkdir(parents=True, exist_ok=True)
        (a.report_dir / f"split_recover_{a.suffix}.json").write_text(
            json.dumps(rep, indent=1), encoding="utf-8")
        # the region, as a small picture
        small = cv2.resize(region, (region.shape[1] // 4, region.shape[0] // 4))
        cv2.imwrite(str(a.report_dir / f"region_{a.suffix}.png"),
                    (small * 255).astype(np.uint8))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
