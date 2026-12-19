#!/usr/bin/env python3
"""Plate-solve a Seestar WIDE-CAM field by solving many small regions of it,
then warp the whole thing onto one clean TAN so the sky dome can draw it.

The problem
-----------
"MilkyWay" has been in this album's known-unsolvable set since the beginning,
and the reason is geometry, not data quality. The wide camera images
**33 x 59 degrees** in one frame. ASTAP will not solve that in one go — it
says so itself, `Large FOV, use G05 database!` — and even if it did, the sky
dome draws every frame through ONE TAN projection plus a linear CD matrix
(`publish._pix_to_vec`, and the same inverse gnomonic in `sky_dome.js`). No
linear CD matrix describes a 59 degree field.

`mosaic_warp.py` solves exactly this shape of problem for the 4.4 x 7.8 deg
Seestar mosaics, and this is its bigger sibling. Two things it cannot reuse:

1. **There is no whole-frame solve to hint from.** `mosaic_warp` starts from
   an existing single solve and refines it. This has never had one, so the
   first job is to bootstrap: solve a few seed tiles against the mount's own
   reported pointing over a wide search radius, then fit a provisional TAN
   from those and predict the rest.

2. **ASTAP cannot see the stars until the background is flattened.** This
   is the whole difference between working and not. Handed a raw tile of
   this frame, ASTAP detects **4 to 57** stars and fails; handed the same
   tile minus a morphological-opening background, it detects **87 to 434**
   and solves. The cloud gradient across a tile defeats a global background
   estimate — and the flattening is for DETECTION only: the geometry, and
   the pixels that get warped, are untouched.

D50 is the only database installed, and it is built for ~5 deg fields, so the
tiles are small: 250 px is 3.8 deg here and solves, where 400 px (6.1 deg)
did not. That is measured, not assumed.

Verification that a solve is real, not spurious: the first tile that solved
sits 720 px from the frame centre, which at 55"/px is 10.4 deg, and it
solved 10.47 deg from the header pointing. A wrong solve does not do that.

    python tools/wide_solve.py siril/_widefield/MilkyWay_2026-09-02.fits
    python tools/wide_solve.py <img> --dry-run     # solve + measure, no warp
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))   # config, solve_missing
sys.path.insert(0, str(ROOT / "tools"))

import config  # noqa: E402
from mosaic_warp import (parse_ini, pix_to_sky, sky_to_plane,  # noqa: E402
                         plane_to_sky, fit_poly, eval_poly, _terms)

DEG = math.pi / 180.0
CACHE = ROOT / "data" / "astap_cache.json"


# ------------------------------------------------------------------- images

def load_mono(path):
    """Mono float32 for solving, plus the RGB for warping."""
    p = str(path)
    if p.lower().endswith((".fit", ".fits")):
        d = fits.getdata(p).astype(np.float32)
        rgb = np.moveaxis(d, 0, -1) if d.ndim == 3 else np.repeat(d[..., None], 3, 2)
    else:
        rgb = np.asarray(Image.open(p).convert("RGB")).astype(np.float32)
    return rgb.mean(2), rgb


def flatten(a, k=31):
    """Background by grey opening: erosion then dilation removes anything
    smaller than the kernel — the stars — and leaves the cloud field, which
    is then subtracted. For DETECTION only."""
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return a - cv2.morphologyEx(a, cv2.MORPH_OPEN, ker)


# ------------------------------------------------------------------ solving

def solve_tile(mono, cx, cy, T, scale, ra_deg, dec_deg, radius, tmp, idx):
    """Solve one square tile centred at (cx, cy) in image pixels."""
    y0, x0 = int(cy - T // 2), int(cx - T // 2)
    y0 = max(0, min(mono.shape[0] - T, y0))
    x0 = max(0, min(mono.shape[1] - T, x0))
    sub = mono[y0:y0 + T, x0:x0 + T]
    if sub.shape != (T, T):
        return None, (x0, y0)
    a = flatten(sub)
    a = a - a.min()
    p = tmp / f"t{idx:03d}.fits"
    fits.PrimaryHDU(a.astype(np.float32)).writeto(str(p), overwrite=True)
    ini = p.with_suffix(".ini")
    if ini.exists():
        ini.unlink()
    cmd = [str(config.ASTAP), "-f", str(p),
           "-ra", f"{ra_deg / 15.0:.6f}", "-spd", f"{90.0 + dec_deg:.6f}",
           "-r", str(radius), "-fov", f"{T * scale / 3600.0:.4f}", "-z", "0"]
    try:
        subprocess.run(cmd, capture_output=True, timeout=600)
    except (subprocess.TimeoutExpired, OSError):
        return None, (x0, y0)
    return parse_ini(ini, (T, T)), (x0, y0)


def anchored_model(seed, cx, cy, ra0, dec0, W, H, scale_hint):
    """A provisional TAN from the MOUNT POINTING plus ONE solved tile.

    Bootstrapping by brute-force seeding does not work here: 8 of 9 seed
    positions returned no solution, because a 3.8 deg tile of a 55"/px frame
    holds only a few dozen stars that D50 can match and most tiles do not
    have enough. But one solve is all that is needed. The mount says where
    the frame CENTRE is; the seed says where one other point is; and the
    only remaining unknowns are the rotation, the exact scale, and whether
    the frame is mirrored — three parameters, two of them continuous, all
    three cheap to scan.

    On this frame that came out at PA 323.0 deg, 55.25 "/px, mirrored, and
    it reproduced the seed to 1.35 arcmin. That is close enough to hint
    every remaining tile at a 4-5 deg search radius instead of 35, which is
    both far faster and far more likely to land.
    """
    sx, sy, sra, sdec = seed

    def build(scale, pa_deg, flip):
        s = scale / 3600.0
        t = math.radians(pa_deg)
        c, sn = math.cos(t), math.sin(t)
        cd = [[flip * -s * c, flip * s * sn], [s * sn, s * c]]
        return {"solved": True, "crpix": [cx, H - cy], "crval": [ra0, dec0],
                "cd": cd, "image_size": [W, H],
                "scale_arcsec_per_pixel": scale}

    def err(m):
        r, d = pix_to_sky(sx, sy, m)
        return math.degrees(math.acos(max(-1, min(1,
            math.sin(math.radians(float(d))) * math.sin(math.radians(sdec)) +
            math.cos(math.radians(float(d))) * math.cos(math.radians(sdec)) *
            math.cos(math.radians(float(r) - sra))))))

    best = None
    for flip in (1, -1):
        for pa in np.arange(0, 360, 1.0):
            m = build(scale_hint, pa, flip)
            e = err(m)
            if best is None or e < best[0]:
                best = (e, flip, float(pa), scale_hint)
    e, flip, pa, sc = best
    for s in np.arange(scale_hint - 5, scale_hint + 5, 0.25):
        for p in np.arange(pa - 6, pa + 6, 0.25):
            m = build(s, float(p), flip)
            v = err(m)
            if v < e:
                e, pa, sc = v, float(p), float(s)
    print(f"anchored model: PA {pa:.2f} deg, {sc:.2f} \"/px, "
          f"{'mirrored' if flip < 0 else 'direct'} — "
          f"reproduces the seed to {e*60:.2f}'")
    return build(sc, pa, flip)


def fit_tan(cps, W, H, scale_hint):
    """Provisional whole-frame TAN from control points (x, y, ra, dec).

    Iterated twice: the tangent point has to be the sky position that lands
    at the frame centre, and that is not known until the linear part is
    fitted, which in turn depends on the tangent point."""
    x, y, ra, dec = (np.asarray(c, float) for c in zip(*cps))
    crval = [float(np.median(ra)), float(np.median(dec))]
    crpix = [W / 2.0, H / 2.0]
    cd = None
    for _ in range(3):
        xi, eta = sky_to_plane(ra, dec, crval)
        dx = x - crpix[0]
        dy = (H - y) - crpix[1]
        A = np.stack([dx, dy, np.ones_like(dx)], -1)
        cx_, *_ = np.linalg.lstsq(A, xi, rcond=None)
        cy_, *_ = np.linalg.lstsq(A, eta, rcond=None)
        cd = [[float(cx_[0]), float(cx_[1])], [float(cy_[0]), float(cy_[1])]]
        # push the residual offset into crval so the tangent point IS the centre
        nra, ndec = plane_to_sky(cx_[2], cy_[2], crval)
        crval = [float(nra), float(ndec)]
    return {"solved": True, "crpix": crpix, "crval": crval, "cd": cd,
            "image_size": [W, H],
            "scale_arcsec_per_pixel": math.sqrt(
                abs(cd[0][0] * cd[1][1] - cd[0][1] * cd[1][0])) * 3600}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--tile", type=int, default=250, help="tile size in px (3.8 deg)")
    ap.add_argument("--grid", default="6x11", help="tiles across x down")
    ap.add_argument("--degree", type=int, default=4)
    ap.add_argument("--scale", type=float, default=None,
                    help="arcsec/px hint (default: from the FITS header)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--model", default=None,
                    help="JSON model to skip the bootstrap with. A single seed "
                         "cannot fix the HANDEDNESS — a reflection about the axis "
                         "through that one point fits it equally well — so the "
                         "bootstrap needs >=3 solves, or this.")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    img_path = (ROOT / a.image) if not Path(a.image).is_absolute() else Path(a.image)
    mono, rgb = load_mono(img_path)
    H, W = mono.shape
    hdr = fits.getheader(str(img_path)) if str(img_path).lower().endswith((".fit", ".fits")) else {}
    scale = a.scale or (206.265 * float(hdr.get("XPIXSZ", 1.6))
                        / float(hdr.get("FOCALLEN", 6.0)))
    ra0 = float(hdr.get("RA", 0.0))
    dec0 = float(hdr.get("DEC", 0.0))
    print(f"{img_path.name}: {W} x {H}, {scale:.2f} \"/px "
          f"-> {W*scale/3600:.1f} x {H*scale/3600:.1f} deg")
    print(f"mount pointing: RA {ra0:.4f}  Dec {dec0:.4f}")

    nx, ny = (int(v) for v in a.grid.lower().split("x"))
    T = a.tile
    xs = np.linspace(T / 2, W - T / 2, nx)
    ys = np.linspace(T / 2, H - T / 2, ny)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        # ---- bootstrap: seeds against the mount pointing, wide search ------
        print(f"\n--- seed solves (tile {T}px = {T*scale/3600:.2f} deg, "
              f"radius 35 deg) " + "-" * 12)
        # ONE seed is enough — see anchored_model. Walk candidate positions
        # until something lands; most tiles will not, and that is expected:
        # 8 of the first 9 tried returned no solution on this frame.
        seed = None
        order = [(0.5, 0.65), (0.5, 0.35), (0.5, 0.5), (0.5, 0.2), (0.3, 0.4),
                 (0.7, 0.4), (0.5, 0.8), (0.3, 0.25), (0.7, 0.25),
                 (0.35, 0.6), (0.65, 0.6), (0.5, 0.45), (0.5, 0.75),
                 (0.3, 0.7), (0.7, 0.7), (0.4, 0.9), (0.6, 0.15)]
        if a.model:
            model = json.loads(Path(a.model).read_text(encoding="utf-8"))
            print(f"  using supplied model: crval "
                  f"{model['crval'][0]:.4f} {model['crval'][1]:+.4f}, "
                  f"{model['scale_arcsec_per_pixel']:.3f} arcsec/px")
            order = []
        for i, (fx, fy) in enumerate(order):
            w, (x0, y0) = solve_tile(mono, fx * W, fy * H, T, scale,
                                     ra0, dec0, 35, tmp, 900 + i)
            cx_, cy_ = x0 + T / 2, y0 + T / 2
            if w:
                seed = (cx_, cy_, w["crval"][0], w["crval"][1])
                print(f"  seed @({cx_:6.0f},{cy_:6.0f})  RA {w['crval'][0]:8.3f} "
                      f"Dec {w['crval'][1]:+7.3f}  "
                      f"{w['scale_arcsec_per_pixel']:.2f} arcsec/px")
                break
            print(f"  seed @({cx_:6.0f},{cy_:6.0f})  no solution")
        if seed is None and not a.model:
            print("\nno seed solved — aborting", file=sys.stderr)
            return 1
        # The mount pointing lands at the ORIGINAL frame centre, which the
        # clean-stack crop has moved.
        cxp, cyp = W / 2.0, H / 2.0
        rp = img_path.with_name(img_path.stem + "_report.json")
        if rp.exists():
            try:
                cr = json.loads(rp.read_text(encoding="utf-8")).get("crop")
                if cr:
                    cxp, cyp = 1080.0 - cr[0], 1920.0 - cr[1]
                    print(f"  mount centre sits at cropped pixel "
                          f"({cxp:.0f}, {cyp:.0f})")
            except (OSError, ValueError):
                pass
        if not a.model:
            model = anchored_model(seed, cxp, cyp, ra0, dec0, W, H, scale)

        # ---- full grid, predicted centres, tight radius --------------------
        print(f"\n--- grid {nx}x{ny} = {nx*ny} tiles (radius 4 deg) " + "-" * 22)
        cps, solved, failed = [], 0, []
        idx = 0
        for cy in ys:
            row = ""
            for cx in xs:
                idx += 1
                pr, pd = pix_to_sky(cx, cy, model)
                w, (x0, y0) = solve_tile(mono, cx, cy, T, scale,
                                         float(pr), float(pd), 4, tmp, idx)
                if not w:
                    failed.append((int(cx), int(cy)))
                    row += " ."
                    continue
                solved += 1
                row += " #"
                for fy in (0.25, 0.5, 0.75):
                    for fx in (0.25, 0.5, 0.75):
                        px, py = fx * T, fy * T
                        r, d = pix_to_sky(px, py, w)
                        cps.append((x0 + px, y0 + py, float(r), float(d)))
            print(f"   {row}")
        print(f"\n{solved}/{nx*ny} tiles solved, {len(cps)} control points")
        if solved < max(6, nx * ny // 3):
            print("too few tiles solved to trust a warp — aborting", file=sys.stderr)
            return 1

    # ---- refit the target TAN on every control point ----------------------
    model = fit_tan(cps, W, H, scale)
    print(f"refined TAN: crval {model['crval'][0]:.4f} {model['crval'][1]:+.4f}, "
          f"{model['scale_arcsec_per_pixel']:.4f} \"/px")

    cp = np.array(cps)
    xs_, ys_, ras, decs = cp[:, 0], cp[:, 1], cp[:, 2], cp[:, 3]

    # How far is the frame from being a plain TAN? This is the number that
    # says whether the warp is needed at all.
    pr, pd = pix_to_sky(xs_, ys_, model)
    sep = np.degrees(np.arccos(np.clip(
        np.sin(np.radians(pd)) * np.sin(np.radians(decs)) +
        np.cos(np.radians(pd)) * np.cos(np.radians(decs)) *
        np.cos(np.radians(pr - ras)), -1, 1))) * 60
    print(f"\nsingle-TAN error against tile truth: median {np.median(sep):.2f}' "
          f"90th {np.percentile(sep,90):.2f}' max {sep.max():.2f}'")

    # ---- target grid ------------------------------------------------------
    # A clean TAN big enough to hold every control point. TAN stretches with
    # radius (1/cos^2), so the output is taller and wider than the source.
    xi, eta = sky_to_plane(ras, decs, model["crval"])
    sx = math.hypot(model["cd"][0][0], model["cd"][1][0])
    sy = math.hypot(model["cd"][0][1], model["cd"][1][1])
    pxdeg = math.sqrt(sx * sy)
    ang = math.atan2(model["cd"][1][0], model["cd"][0][0])
    ca, sa = math.cos(-ang), math.sin(-ang)
    u = (ca * xi - sa * eta) / pxdeg
    v = (sa * xi + ca * eta) / pxdeg
    pad = 4
    u0, u1 = u.min() - pad, u.max() + pad
    v0, v1 = v.min() - pad, v.max() + pad
    OW, OH = int(round(u1 - u0)), int(round(v1 - v0))
    print(f"output TAN grid: {OW} x {OH} px "
          f"({OW*pxdeg:.2f} x {OH*pxdeg:.2f} deg) at {pxdeg*3600:.3f} \"/px")

    tu = u - u0
    tv = (v1 - v)          # FITS y up -> array row down
    for deg in range(2, a.degree + 1):
        cxp, cyp = fit_poly(tu / OW, tv / OH, xs_, ys_, deg)
        px_, py_ = eval_poly(tu / OW, tv / OH, cxp, cyp, deg)
        r = np.hypot(px_ - xs_, py_ - ys_)
        print(f"   degree {deg}: fit residual median {np.median(r):.3f} px "
              f"90th {np.percentile(r,90):.3f} max {r.max():.3f}")
    cxp, cyp = fit_poly(tu / OW, tv / OH, xs_, ys_, a.degree)

    if a.dry_run:
        return 0

    # ---- resample ---------------------------------------------------------
    print("\nresampling…")
    gy, gx = np.mgrid[0:OH, 0:OW].astype(np.float64)
    mx, my = eval_poly(gx.ravel() / OW, gy.ravel() / OH, cxp, cyp, a.degree)
    mapx = mx.reshape(OH, OW).astype(np.float32)
    mapy = my.reshape(OH, OW).astype(np.float32)
    out = np.zeros((OH, OW, 3), np.float32)
    for c in range(3):
        out[..., c] = cv2.remap(rgb[..., c], mapx, mapy, cv2.INTER_CUBIC,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    dst = Path(a.out) if a.out else img_path.with_name(img_path.stem + "_tan.fits")
    if not dst.is_absolute():
        dst = ROOT / dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    nh = fits.Header()
    for k in ("EXPTIME", "TOTALEXP", "STACKCNT", "DATE-OBS", "RA", "DEC",
              "FOCALLEN", "XPIXSZ", "TELESCOP", "CREATOR"):
        if k in hdr:
            nh[k] = hdr[k]
    cdt = [[pxdeg * math.cos(0.0), 0.0], [0.0, pxdeg]]
    nh["CTYPE1"] = "RA---TAN"; nh["CTYPE2"] = "DEC--TAN"
    nh["CRPIX1"] = OW / 2.0;   nh["CRPIX2"] = OH / 2.0
    nh["CRVAL1"] = model["crval"][0]; nh["CRVAL2"] = model["crval"][1]
    nh["CD1_1"] = -pxdeg; nh["CD1_2"] = 0.0
    nh["CD2_1"] = 0.0;    nh["CD2_2"] = pxdeg
    nh["HISTORY"] = f"wide_solve.py: {solved} tile solves, degree {a.degree} warp"
    fits.PrimaryHDU(np.moveaxis(out, -1, 0).astype(np.float32),
                    header=nh).writeto(str(dst), overwrite=True)
    meta = {"crval": model["crval"], "crpix": [OW / 2.0, OH / 2.0],
            "cd": [[-pxdeg, 0.0], [0.0, pxdeg]], "image_size": [OW, OH],
            "scale_arcsec_per_pixel": pxdeg * 3600, "tiles_solved": solved,
            "control_points": len(cps),
            "single_tan_error_arcmin": {"median": float(np.median(sep)),
                                        "p90": float(np.percentile(sep, 90)),
                                        "max": float(sep.max())}}
    json.dump(meta, open(str(dst.with_suffix("")) + "_wcs.json", "w", encoding="utf-8"), indent=1)
    print(f"wrote {dst}")
    print(f"wrote {dst.with_suffix('')}_wcs.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
