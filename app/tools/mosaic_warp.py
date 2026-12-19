#!/usr/bin/env python3
"""Re-solve a wide mosaic against MANY reference points, then warp it so a
plain TAN projection describes it exactly.

Why this exists
---------------
The sky dome draws every frame through one TAN projection plus a linear CD
matrix (`publish._pix_to_vec`, and the same inverse gnomonic in sky_dome.js).
That is exact for a normal frame. It is NOT exact for a Seestar mosaic: a
4.4 x 7.8 deg image stitched from ten tiles carries real optical distortion
plus per-tile registration error, and no single linear CD matrix can absorb
either.

Measured on `V4381 Sagittarii_2026-08-26.jpg` (8834 star pairs cross-matched
against 11 overlapping album frames), the disagreement GREW with distance from
the mosaic centre:

    radius (frac of half-diagonal)    median sep    90th pct
    0.00 - 0.25                          0.14'        0.20'
    0.25 - 0.50                          0.14'        1.45'
    0.50 - 0.75                          0.21'        1.20'
    0.75 - 1.00                          0.35'        2.71'

The Lagoon Nebula sits in the extreme corner of that mosaic, which is why it
was the thing that visibly doubled on the dome against the dedicated M 8
frames. Nothing reported it: the solve "succeeded", `deposit_check` passed,
and the error is only visible where two frames overlap.

ASTAP also warns `Large FOV, use G05 database!` when handed the whole mosaic —
only D50 is installed here, and D50 is built for ~5 deg fields.

What this does
--------------
1. Cuts the mosaic into a grid of overlapping sub-tiles, each small enough
   that TAN really is accurate over it and that D50 can solve it well.
2. Solves each tile with ASTAP, hinted from the existing whole-frame solve.
3. Turns every solved tile into a patch of control points — mosaic pixel
   against true sky position.
4. Fits a polynomial from the target projection plane back to source pixels,
   and resamples the image through it.

The output is an image whose true geometry IS a clean TAN, so the existing
renderer becomes exact with no change to publish.py or sky_dome.js. That
matters: a renderer change would have put all 160+ other frames at risk to fix
two.

Usage
-----
    python tools/mosaic_warp.py "photos/V4381 Sagittarii_2026-08-26.jpg"
    python tools/mosaic_warp.py <photo> --dry-run     # solve + report, no write
    python tools/mosaic_warp.py <photo> --grid 3x5 --degree 3

Writes the warped image in place and updates `data/astap_cache.json` with the
constructed WCS, so `solve_missing.py` will not throw it away. The original is
kept under `siril/_mosaic_prewarp/` (NOT beside the photo: rescan.py scans all
of photos/, and a `<name>.prewarp.jpg` there classifies as a real album photo
of the same object, silently doubling its card).

Also records the pre-warp content fingerprint to `data/frame_provenance.json`
so `frame_depth.py` can still recover the frame's integration time — the sky
dome weights overlapping footprints by it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))   # config, solve_missing
import config  # noqa: E402

Image.MAX_IMAGE_PIXELS = None
ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "astap_cache.json"
DEG = math.pi / 180.0


# ---------------------------------------------------------------- projection
# These two mirror publish.py's convention EXACTLY, including the y flip
# (`fy = image_height - y`), which exists because the JPG is stored top-down
# while the WCS is bottom-up. Getting this wrong is silent: the warp would
# still look plausible and would sit mirrored on the dome.

def pix_to_sky(x, y, w):
    ih = w["image_size"][1]
    fy = ih - np.asarray(y, dtype=float)
    dx = np.asarray(x, dtype=float) - w["crpix"][0]
    dy = fy - w["crpix"][1]
    cd = w["cd"]
    xi = (cd[0][0] * dx + cd[0][1] * dy) * DEG
    eta = (cd[1][0] * dx + cd[1][1] * dy) * DEG
    ra0, dec0 = w["crval"][0] * DEG, w["crval"][1] * DEG
    rho = np.hypot(xi, eta)
    c = np.arctan(rho)
    sc, cc = np.sin(c), np.cos(c)
    safe = np.maximum(rho, 1e-12)
    dec = np.arcsin(np.clip(cc * np.sin(dec0) + eta * sc * np.cos(dec0) / safe, -1, 1))
    ra = ra0 + np.arctan2(xi * sc,
                          safe * np.cos(dec0) * cc - eta * np.sin(dec0) * sc)
    return (np.degrees(ra) % 360.0), np.degrees(dec)


def sky_to_plane(ra, dec, crval):
    """RA/Dec -> TAN intermediate plane coords (xi, eta) in DEGREES."""
    ra = np.asarray(ra, dtype=float) * DEG
    dec = np.asarray(dec, dtype=float) * DEG
    ra0, dec0 = crval[0] * DEG, crval[1] * DEG
    cosc = (np.sin(dec0) * np.sin(dec)
            + np.cos(dec0) * np.cos(dec) * np.cos(ra - ra0))
    cosc = np.where(np.abs(cosc) < 1e-12, 1e-12, cosc)
    xi = np.cos(dec) * np.sin(ra - ra0) / cosc
    eta = (np.cos(dec0) * np.sin(dec)
           - np.sin(dec0) * np.cos(dec) * np.cos(ra - ra0)) / cosc
    return np.degrees(xi), np.degrees(eta)


def plane_to_sky(xi_deg, eta_deg, crval):
    """TAN plane coords (degrees) -> RA/Dec. Inverse of sky_to_plane."""
    xi = np.asarray(xi_deg, dtype=float) * DEG
    eta = np.asarray(eta_deg, dtype=float) * DEG
    ra0, dec0 = crval[0] * DEG, crval[1] * DEG
    rho = np.hypot(xi, eta)
    c = np.arctan(rho)
    sc, cc = np.sin(c), np.cos(c)
    safe = np.maximum(rho, 1e-12)
    dec = np.arcsin(np.clip(cc * np.sin(dec0) + eta * sc * np.cos(dec0) / safe, -1, 1))
    ra = ra0 + np.arctan2(xi * sc, safe * np.cos(dec0) * cc - eta * np.sin(dec0) * sc)
    return (np.degrees(ra) % 360.0), np.degrees(dec)


def best_fit_tan(xs, ys, ras, decs, W, H, crval_guess, iters=4):
    """The clean TAN that best describes the pixels AS THEY ALREADY ARE.

    Used by --wcs-only, where the image is not being resampled, so the WCS has
    to be fitted to the existing geometry rather than chosen freely. Deriving
    it from the previous whole-frame solve instead would just inherit that
    solve's error — which is the thing being fixed.

    crpix is pinned to the image centre and crval/CD are solved by alternating
    a linear least-squares fit of the CD matrix with a re-centring of crval,
    which converges in two or three passes.
    """
    crpix = [W / 2.0, H / 2.0]
    crval = [float(crval_guess[0]), float(crval_guess[1])]
    fy = H - np.asarray(ys, dtype=float)
    dx = np.asarray(xs, dtype=float) - crpix[0]
    dy = fy - crpix[1]
    A = np.column_stack([dx, dy, np.ones_like(dx)])
    cd = [[1.0, 0.0], [0.0, 1.0]]
    for _ in range(iters):
        xi, eta = sky_to_plane(ras, decs, crval)
        p1, *_ = np.linalg.lstsq(A, xi, rcond=None)
        p2, *_ = np.linalg.lstsq(A, eta, rcond=None)
        cd = [[float(p1[0]), float(p1[1])], [float(p2[0]), float(p2[1])]]
        # The constant terms say where the image centre really points; move
        # crval there and refit, so they fall to ~0.
        nra, ndec = plane_to_sky(p1[2], p2[2], crval)
        crval = [float(nra), float(ndec)]
    return {
        "solved": True,
        "crpix": crpix,
        "crval": crval,
        "cd": cd,
        "image_size": [W, H],
        "rotation_deg": math.degrees(math.atan2(cd[1][0], cd[1][1])),
        "scale_arcsec_per_pixel": math.sqrt(
            abs(cd[0][0] * cd[1][1] - cd[0][1] * cd[1][0])) * 3600,
    }


def angsep(r1, d1, r2, d2):
    a, b = np.asarray(d1) * DEG, np.asarray(d2) * DEG
    cs = (np.sin(a) * np.sin(b)
          + np.cos(a) * np.cos(b) * np.cos((np.asarray(r1) - np.asarray(r2)) * DEG))
    return np.degrees(np.arccos(np.clip(cs, -1, 1)))


# -------------------------------------------------------------------- solving

def parse_ini(ini: Path, size: tuple[int, int]) -> dict | None:
    if not ini.exists():
        return None
    kv = {}
    for line in ini.read_text(errors="replace", encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip()
    if kv.get("PLTSOLVD", "").upper() != "T":
        return None
    try:
        cd = [[float(kv["CD1_1"]), float(kv["CD1_2"])],
              [float(kv["CD2_1"]), float(kv["CD2_2"])]]
        return {
            "solved": True,
            "crpix": [float(kv["CRPIX1"]), float(kv["CRPIX2"])],
            "crval": [float(kv["CRVAL1"]), float(kv["CRVAL2"])],
            "cd": cd,
            "image_size": [size[0], size[1]],
            "rotation_deg": float(kv.get("CROTA2", 0.0)),
            "scale_arcsec_per_pixel": math.sqrt(
                abs(cd[0][0] * cd[1][1] - cd[0][1] * cd[1][0])) * 3600,
        }
    except (KeyError, ValueError):
        return None


def solve_tile(img: Image.Image, box, hint, tmpdir: Path, idx: int, radius=3.0):
    """Solve one sub-tile. box is (x0, y0, x1, y1) top-down in mosaic pixels."""
    x0, y0, x1, y1 = box
    tile = img.crop(box)
    tw, th = tile.size
    p = tmpdir / f"tile_{idx:02d}.jpg"
    tile.convert("RGB").save(p, quality=95)
    fov = th * hint["scale_arcsec_per_pixel"] / 3600.0
    cmd = [str(config.ASTAP), "-f", str(p),
           "-ra", f"{hint['ra'] / 15.0:.6f}",
           "-spd", f"{90.0 + hint['dec']:.6f}",
           "-r", str(radius),
           "-fov", f"{fov:.4f}",
           "-z", "0"]
    try:
        subprocess.run(cmd, capture_output=True, timeout=180)
    except (subprocess.TimeoutExpired, OSError):
        return None
    return parse_ini(p.with_suffix(".ini"), (tw, th))


# ------------------------------------------------------------------ poly fit

def _terms(u, v, degree):
    cols = []
    for i in range(degree + 1):
        for j in range(degree + 1 - i):
            cols.append((u ** i) * (v ** j))
    return np.column_stack(cols)


def fit_poly(u, v, tx, ty, degree):
    A = _terms(u, v, degree)
    cx, *_ = np.linalg.lstsq(A, tx, rcond=None)
    cy, *_ = np.linalg.lstsq(A, ty, rcond=None)
    return cx, cy


def eval_poly(u, v, cx, cy, degree):
    A = _terms(u, v, degree)
    return A @ cx, A @ cy


# ---------------------------------------------------------------------- main

def content_id(p: Path) -> str:
    """Byte-identical to solve_missing._content_id: size, first 256 KB, last
    256 KB. It MUST match exactly. When it did not, solve_missing saw a file it
    did not recognise, re-solved the warped mosaic with one whole-frame fit and
    silently overwrote the tile-derived WCS this tool had just built — undoing
    the entire fix while reporting success."""
    n = p.stat().st_size
    h = hashlib.sha1(str(n).encode())
    with p.open("rb") as f:
        h.update(f.read(262144))
        if n > 524288:
            f.seek(-262144, 2)
            h.update(f.read(262144))
    return h.hexdigest()


def depth_fingerprint(p: Path) -> str:
    """Byte-identical to tools/frame_depth.py's `fingerprint` — size plus the
    first 256 KB. Kept in step with it deliberately: see record_provenance."""
    h = hashlib.sha1()
    h.update(str(p.stat().st_size).encode())
    with p.open("rb") as f:
        h.update(f.read(262144))
    return h.hexdigest()


def record_provenance(rel: str, pre_fp: str) -> None:
    """Remember what this file's bytes used to fingerprint as.

    `frame_depth.py` recovers a frame's integration time by matching its
    content against the telescope's own export in seestar_stash. Warping
    rewrites every pixel, so that match breaks and the frame silently loses
    its depth — which matters because the sky dome WEIGHTS overlapping
    footprints by integration time, and an unweighted deep stack reads as
    absent. That is the Lagoon/Trifid fault, and the warp would have
    re-created it on the very mosaic that overlaps them.
    """
    path = ROOT / "data" / "frame_provenance.json"
    try:
        db = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except (OSError, ValueError):
        db = {}
    db.setdefault(rel, {})["prewarp_fingerprint"] = pre_fp
    path.write_text(json.dumps(db, indent=1, sort_keys=True), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photo")
    ap.add_argument("--grid", default="3x5", help="tiles across x down (default 3x5)")
    ap.add_argument("--degree", type=int, default=3)
    ap.add_argument("--overlap", type=float, default=0.18,
                    help="fractional tile overlap (default 0.18)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--wcs-only", action="store_true",
                    help="solve tiles and rewrite the cached WCS without "
                         "resampling — for an image already warped once whose "
                         "solve was later clobbered")
    ap.add_argument("--no-backup", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()

    photo = (ROOT / a.photo) if not Path(a.photo).is_absolute() else Path(a.photo)
    if not photo.exists():
        print(f"no such photo: {photo}", file=sys.stderr)
        return 2
    rel = photo.relative_to(ROOT).as_posix()

    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    ent = cache.get(rel, {}).get("result")
    if not ent or not ent.get("solved") or "cd" not in ent:
        print(f"{rel} has no usable existing solve to hint from — run solve_missing.py first",
              file=sys.stderr)
        return 2

    pre_fp = depth_fingerprint(photo)   # BEFORE any write; see record_provenance
    img = Image.open(photo).convert("RGB")
    W, H = img.size
    print(f"{rel}\n  {W} x {H}, scale {ent['scale_arcsec_per_pixel']:.3f} \"/px, "
          f"field {W*ent['scale_arcsec_per_pixel']/3600:.2f} x {H*ent['scale_arcsec_per_pixel']/3600:.2f} deg")

    nx, ny = (int(v) for v in a.grid.lower().split("x"))
    tw, th = int(W / nx * (1 + a.overlap)), int(H / ny * (1 + a.overlap))
    print(f"  solving {nx}x{ny} = {nx*ny} tiles of {tw}x{th} px "
          f"({tw*ent['scale_arcsec_per_pixel']/3600:.2f} x {th*ent['scale_arcsec_per_pixel']/3600:.2f} deg)\n")

    cps = []          # (x_src, y_src, ra, dec)
    solved = 0
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        idx = 0
        for iy in range(ny):
            for ix in range(nx):
                idx += 1
                x0 = int(ix * (W - tw) / max(nx - 1, 1))
                y0 = int(iy * (H - th) / max(ny - 1, 1))
                box = (x0, y0, x0 + tw, y0 + th)
                cx_, cy_ = x0 + tw / 2, y0 + th / 2
                hr, hd = pix_to_sky(cx_, cy_, ent)
                w = solve_tile(img, box, {"ra": float(hr), "dec": float(hd),
                                          "scale_arcsec_per_pixel": ent["scale_arcsec_per_pixel"]},
                               tmp, idx)
                if not w:
                    print(f"  tile {idx:02d} @({x0:5d},{y0:5d})  FAILED")
                    continue
                solved += 1
                # a 3x3 patch of control points inside this tile
                for fy in (0.2, 0.5, 0.8):
                    for fx in (0.2, 0.5, 0.8):
                        px, py = fx * tw, fy * th
                        r, d = pix_to_sky(px, py, w)
                        cps.append((x0 + px, y0 + py, float(r), float(d)))
                dr = angsep(hr, hd, w["crval"][0], w["crval"][1]) * 60
                print(f"  tile {idx:02d} @({x0:5d},{y0:5d})  solved, "
                      f"centre moved {dr:.2f}' from the whole-frame guess")

    print(f"\n  {solved}/{nx*ny} tiles solved, {len(cps)} control points")
    if solved < max(4, nx * ny // 2):
        print("  too few tiles solved to trust a warp — aborting", file=sys.stderr)
        return 1

    cps = np.array(cps)
    xs, ys, ras, decs = cps[:, 0], cps[:, 1], cps[:, 2], cps[:, 3]

    # Target: a clean TAN keeping the original scale/orientation, centred on
    # the sky position the control points put at the image centre.
    ra_c, dec_c = pix_to_sky(W / 2.0, H / 2.0, ent)
    target = {
        "solved": True,
        "crpix": [W / 2.0, H / 2.0],
        "crval": [float(ra_c), float(dec_c)],
        "cd": ent["cd"],
        "image_size": [W, H],
        "rotation_deg": ent.get("rotation_deg", 0.0),
        "scale_arcsec_per_pixel": ent["scale_arcsec_per_pixel"],
    }

    # residual of the OLD single solve, against the tile-solved truth
    old_r, old_d = pix_to_sky(xs, ys, ent)
    old_sep = angsep(old_r, old_d, ras, decs) * 60
    print(f"\n  existing single-TAN solve vs tile truth:")
    print(f"    median {np.median(old_sep):.2f}'   90th {np.percentile(old_sep, 90):.2f}'   "
          f"max {old_sep.max():.2f}'")

    # Fit the backward map: target plane (xi, eta) -> source pixel
    xi, eta = sky_to_plane(ras, decs, target["crval"])
    cx, cy = fit_poly(xi, eta, xs, ys, a.degree)
    fx, fy_ = eval_poly(xi, eta, cx, cy, a.degree)
    fit_rms = float(np.sqrt(np.mean((fx - xs) ** 2 + (fy_ - ys) ** 2)))
    print(f"  degree-{a.degree} backward fit residual: {fit_rms:.2f} px "
          f"({fit_rms * ent['scale_arcsec_per_pixel'] / 60:.3f}')")

    if a.dry_run:
        print("\n  --dry-run: nothing written")
        return 0

    if a.wcs_only:
        # Fit the WCS to the pixels as they are — see best_fit_tan.
        fitted = best_fit_tan(xs, ys, ras, decs, W, H, target["crval"])
        fr, fd = pix_to_sky(xs, ys, fitted)
        fsep = angsep(fr, fd, ras, decs) * 60
        print(f"\n  best-fit TAN to the tile truth:")
        print(f"    median {np.median(fsep):.3f}'   90th {np.percentile(fsep, 90):.3f}'   "
              f"max {fsep.max():.3f}'")
        if np.median(fsep) > np.median(old_sep):
            print("    fit is no better than the existing solve — keeping the existing one",
                  file=sys.stderr)
            return 1
        fitted["content_id"] = content_id(photo)
        fitted["solve_time_sec"] = 0.0
        fitted["warped_from_tiles"] = solved
        cache[rel] = {"mtime": photo.stat().st_mtime, "result": fitted}
        CACHE.write_text(json.dumps(cache, indent=1), encoding="utf-8")
        print(f"  --wcs-only: rewrote the cached WCS from {solved} tile "
              f"solve(s); the image itself is untouched")
        return 0

    # ---- warp
    #
    # Done in horizontal strips on purpose. A degree-3 fit has 10 terms, so
    # evaluating the polynomial over all 33 Mpx at once would allocate the
    # design matrix as 10 x 33.2M x 8 bytes = 2.6 GB and thrash or die. Strips
    # keep it to a couple of hundred MB and cost nothing in quality: the map is
    # evaluated per pixel either way.
    print("  resampling...")
    cdm = target["cd"]
    src = np.asarray(img)
    out = np.empty_like(src)
    STRIP = 512
    for y0 in range(0, H, STRIP):
        y1 = min(y0 + STRIP, H)
        Y, X = np.mgrid[y0:y1, 0:W]
        dx = X - target["crpix"][0]
        dy = (H - Y) - target["crpix"][1]
        gxi = cdm[0][0] * dx + cdm[0][1] * dy
        geta = cdm[1][0] * dx + cdm[1][1] * dy
        del X, Y, dx, dy
        sx, sy = eval_poly(gxi.ravel(), geta.ravel(), cx, cy, a.degree)
        del gxi, geta
        sx = sx.reshape(y1 - y0, W)
        sy = sy.reshape(y1 - y0, W)
        for ch in range(3):
            out[y0:y1, :, ch] = ndimage.map_coordinates(
                src[:, :, ch], [sy, sx], order=1, mode="constant", cval=0
            ).astype(np.uint8)
        del sx, sy
        print(f"    rows {y0:5d}-{y1:5d}", end="\r", flush=True)
    print(" " * 40, end="\r")
    del src

    dst = Path(a.out) if a.out else photo
    if dst == photo and not a.no_backup:
        # NOT next to the original. `rescan.py` scans all of photos/, and
        # `photos/<name>.prewarp.jpg` classifies as a REAL photo of the same
        # object (device ".prewarp"), which silently doubles the card and adds
        # the full-size file to the build. Backups live outside the scan.
        bakdir = ROOT / "siril" / "_mosaic_prewarp"
        bakdir.mkdir(parents=True, exist_ok=True)
        bak = bakdir / photo.name
        if not bak.exists():
            shutil.copy2(photo, bak)
            print(f"  original kept at {bak.relative_to(ROOT).as_posix()}")
    Image.fromarray(out).save(dst, quality=93, subsampling=1)
    print(f"  wrote {dst.relative_to(ROOT).as_posix() if dst.is_relative_to(ROOT) else dst}")

    # ---- cache the constructed WCS, so solve_missing keeps it
    if dst == photo:
        target["content_id"] = content_id(photo)
        target["solve_time_sec"] = 0.0
        target["warped_from_tiles"] = solved
        cache[rel] = {"mtime": photo.stat().st_mtime, "result": target}
        CACHE.write_text(json.dumps(cache, indent=1), encoding="utf-8")
        print(f"  updated data/astap_cache.json ({solved} tile solve(s) behind it)")
        record_provenance(rel, pre_fp)
        print("  recorded pre-warp fingerprint -> data/frame_provenance.json "
              "(keeps frame_depth's integration time)")

    print(f"\n  expected residual now ~{fit_rms * ent['scale_arcsec_per_pixel'] / 60:.3f}' "
          f"(was {np.median(old_sep):.2f}' median / {old_sep.max():.2f}' max)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
