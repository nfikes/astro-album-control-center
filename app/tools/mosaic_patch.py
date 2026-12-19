#!/usr/bin/env python3
"""Repair a foreground obstruction (a tree, a wire, a roof edge) in a Seestar
mosaic by replacing the contaminated area with the SAME sky taken from clean
subs shot earlier in the session.

The Seestar stitches its mosaics on-device, so a sub that caught a branch is
already baked into the export and cannot be dropped by re-running the stack.
But a mosaic revisits its tiles, and an obstruction that rises into the field
late in a session was usually imaged cleanly earlier at the same pointing.
This tool finds those clean frames, reprojects them onto the mosaic's own
pixel grid through independent plate solves, matches them photometrically to
the surrounding sky and feathers them in.

Every replaced pixel is real signal from the same night and the same sky.
Nothing is inpainted, cloned or generated.

    python tools/mosaic_patch.py "seestar_stash/X_mosaic/Stacked_...jpg" \
        --subs "seestar_stash/X_mosaic_sub" --out photos/X_2026-09-01.jpg

    --dry-run   detect and measure only; write nothing
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from PIL import Image
from scipy.ndimage import median_filter

Image.MAX_IMAGE_PIXELS = None
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))   # config, solve_missing
sys.path.insert(0, str(ROOT / "tools"))

import config  # noqa: E402
from mosaic_warp import parse_ini, pix_to_sky, sky_to_plane  # noqa: E402

DEG = np.pi / 180.0


# ---------------------------------------------------------------- detection

def obstruction_score(jpg: Path) -> float:
    """Percent of frame covered by a LARGE non-stellar bright object.

    Stars are a few pixels across; a branch is hundreds. Thresholding on
    brightness alone flags every rich star field, so the count is restricted
    to pixels whose whole neighbourhood is also lit.
    """
    im = Image.open(jpg).convert("RGB")
    im.thumbnail((270, 480))
    a = np.asarray(im).astype(np.float32)
    lum = a.mean(axis=2)
    sky = np.median(lum)
    mad = np.median(np.abs(lum - sky)) + 1e-6
    hot = ((lum - sky) / mad > 6).astype(np.float32)
    box = cv2.blur(hot, (5, 5))
    return float((box > 0.7).mean() * 100)


def find_obstructed(sub_dir: Path, thresh: float = 0.5):
    jpgs = sorted(p for p in sub_dir.glob("*.jpg")
                  if not p.name.endswith("_thn.jpg"))
    scored = [(obstruction_score(p), p.stem[-15:]) for p in jpgs]
    bad = sorted(t for s, t in scored if s > thresh)
    clean = sorted(t for s, t in scored if s <= thresh)
    return bad, clean, dict((t, s) for s, t in scored)


def contamination_mask(a: np.ndarray, grow: int = 45, warm_min: float = 8.0):
    """Mask the obstruction in the stitched mosaic.

    Foliage is both brighter than sky and WARM where the sky is not.

    The test used to be greenness, `G - max(R, B)`, and that was wrong: it
    caught the lit green heart of the tree and missed a thinner orange flake
    of the same tree lower down, which is RED-dominant (R 74, G 64, B 41) and
    so scores -10 on greenness. Warmth, `(R+G)/2 - B`, is 47 on the green
    core and 22 on the orange flake against 0.2-2.3 for sky — one number for
    both, because vegetation lit by ground light is warm whatever its hue.

    Real nebulosity does NOT trip it: the Milky Way dust lane through this
    field reads 1.5. A tile seam is a brightness step with no colour excess
    and is likewise left alone.
    """
    H, W = a.shape[:2]
    lum = a.mean(axis=2)
    warm = (a[..., 0] + a[..., 1]) / 2 - a[..., 2]
    s = cv2.resize(lum, (W // 32, H // 32), interpolation=cv2.INTER_AREA)
    sky = cv2.resize(median_filter(s, size=25, mode="nearest").astype(np.float32),
                     (W, H), interpolation=cv2.INTER_LINEAR)
    res = cv2.GaussianBlur(lum - sky, (0, 0), 15)
    wsm = cv2.GaussianBlur(warm, (0, 0), 15)
    noise = 1.4826 * np.median(np.abs(res - np.median(res)))
    m = ((res > 2.5 * noise) & (wsm > warm_min)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((81, 81), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((25, 25), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 5000]
    if not keep:
        return None, []
    core = np.isin(lab, keep).astype(np.uint8)
    grown = cv2.dilate(core, np.ones((121, 121), np.uint8))
    grown = cv2.morphologyEx(grown, cv2.MORPH_CLOSE, np.ones((201, 201), np.uint8))
    grown = cv2.dilate(grown, np.ones((grow, grow), np.uint8))
    boxes = [tuple(stats[i, :4]) for i in
             sorted(keep, key=lambda i: -stats[i, cv2.CC_STAT_AREA])]
    return grown.astype(bool), boxes


# ------------------------------------------------------------------ solving

def solve_file(src: Path, work: Path, ra_h: float, dec: float,
               radius: float = 6.0) -> dict | None:
    """Solve a copy of `src` (ASTAP writes its .ini beside the input)."""
    dst = work / src.name
    if not dst.exists():
        shutil.copy2(src, dst)
    ini = dst.with_suffix(".ini")
    if not ini.exists():
        cmd = [str(config.ASTAP), "-f", str(dst),
               "-ra", f"{ra_h:.6f}", "-spd", f"{90.0 + dec:.6f}",
               "-r", str(radius), "-fov", "0", "-z", "0"]
        try:
            subprocess.run(cmd, capture_output=True, timeout=180)
        except (subprocess.TimeoutExpired, OSError):
            return None
    if src.suffix.lower() in (".fit", ".fits"):
        h = fits.getheader(src)
        size = (h["NAXIS1"], h["NAXIS2"])
    else:
        size = Image.open(src).size
    return parse_ini(ini, size)


def debayer(path: Path, pattern_code) -> np.ndarray:
    """CFA .fit -> float32 RGB in TOP-DOWN row order."""
    d = fits.getdata(path)
    d = np.ascontiguousarray(np.flipud(d))          # FITS is bottom-up
    rgb = cv2.cvtColor(d, pattern_code)             # returns RGB
    return rgb.astype(np.float32)


# -------------------------------------------------------------- reprojection

def reproject(sub_rgb, sub_wcs, out_wcs, out_shape):
    """Sample `sub_rgb` onto the output grid through both plate solves."""
    Hh, Ww = out_shape
    yy, xx = np.mgrid[0:Hh, 0:Ww].astype(np.float64)
    ra, dec = pix_to_sky(xx, yy, out_wcs)
    xi, eta = sky_to_plane(ra, dec, sub_wcs["crval"])
    cd = np.array(sub_wcs["cd"], dtype=float)
    inv = np.linalg.inv(cd)
    dx = inv[0, 0] * xi + inv[0, 1] * eta
    dy = inv[1, 0] * xi + inv[1, 1] * eta
    sx = dx + sub_wcs["crpix"][0]
    fy = dy + sub_wcs["crpix"][1]
    sy = sub_wcs["image_size"][1] - fy               # back to top-down rows
    ih, iw = sub_rgb.shape[:2]
    valid = (sx >= 2) & (sx < iw - 2) & (sy >= 2) & (sy < ih - 2)
    out = cv2.remap(sub_rgb, sx.astype(np.float32), sy.astype(np.float32),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0)
    out[~valid] = np.nan
    return out


def quantile_match(src, ref, sel):
    """Map src onto ref's tone scale, per channel, using their shared sky.

    A linear fit is not enough: the Seestar's export is already stretched, so
    the relation between a linear sub and the mosaic bends at the bright end.
    Matching quantiles follows that curve without assuming its shape.
    """
    out = np.empty_like(src)
    qs = np.linspace(0.5, 99.5, 60)
    for c in range(3):
        s = src[..., c][sel]
        r = ref[..., c][sel]
        s = s[np.isfinite(s)]
        r = r[np.isfinite(r)]
        if s.size < 500 or r.size < 500:
            return None
        xp = np.percentile(s, qs)
        fp = np.percentile(r, qs)
        keep = np.concatenate([[True], np.diff(xp) > 1e-9])
        xp, fp = xp[keep], fp[keep]
        if xp.size < 5:
            return None
        out[..., c] = np.interp(src[..., c], xp, fp)
    return out


# ------------------------------------------------------------------- driver

BAYER = {"GRBG": cv2.COLOR_BayerGB2RGB, "RGGB": cv2.COLOR_BayerBG2RGB,
         "BGGR": cv2.COLOR_BayerRG2RGB, "GBRG": cv2.COLOR_BayerGR2RGB}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mosaic")
    ap.add_argument("--subs", required=True)
    ap.add_argument("--out")
    ap.add_argument("--margin", type=int, default=340,
                    help="px of clean sky kept around the mask for matching")
    ap.add_argument("--max-subs", type=int, default=14)
    ap.add_argument("--thresh", type=float, default=0.5)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    mos_path = Path(a.mosaic)
    sub_dir = Path(a.subs)
    work = Path(tempfile.mkdtemp(prefix="mosaic_patch_"))

    print(f"mosaic : {mos_path.name}")
    print(f"subs   : {sub_dir}")

    # ---- 1. which subs caught the obstruction
    bad, clean, scores = find_obstructed(sub_dir, a.thresh)
    print(f"\nscanned {len(bad) + len(clean)} subs for a foreground obstruction")
    print(f"  obstructed: {len(bad)}   clean: {len(clean)}")
    for t in bad:
        print(f"    OBSTRUCTED {t}  blob {scores[t]:.2f}%")
    nxt = max((scores[t] for t in clean), default=0.0)
    print(f"  worst clean sub scores {nxt:.3f}%  (threshold {a.thresh})")
    if not bad:
        print("nothing to repair")
        return 0

    # ---- 2. where it landed in the stitched mosaic
    img = Image.open(mos_path).convert("RGB")
    W, H = img.size
    arr = np.asarray(img).astype(np.float32)
    mask, boxes = contamination_mask(arr)
    if mask is None:
        print("! subs are obstructed but nothing survived into the mosaic")
        return 0
    ys, xs = np.nonzero(mask)
    print(f"\ncontaminated area in the {W}x{H} mosaic: "
          f"{mask.sum()} px ({mask.sum() / (W * H) * 100:.3f}%)")
    print(f"  bbox x {xs.min()}-{xs.max()}  y {ys.min()}-{ys.max()}")

    x0 = max(0, xs.min() - a.margin); x1 = min(W, xs.max() + 1 + a.margin)
    y0 = max(0, ys.min() - a.margin); y1 = min(H, ys.max() + 1 + a.margin)
    cw, ch = x1 - x0, y1 - y0
    print(f"  work crop x {x0}-{x1}  y {y0}-{y1}  ({cw}x{ch})")

    # ---- 3. the mosaic's own geometry, solved locally
    hdrs = {}
    for f in sorted(sub_dir.glob("*.fit")):
        h = fits.getheader(f)
        hdrs[f.stem[-15:]] = (f, h["RA"], h["DEC"])
    ra_c = float(np.mean([v[1] for v in hdrs.values()]))
    dec_c = float(np.mean([v[2] for v in hdrs.values()]))

    crop = img.crop((x0, y0, x1, y1))
    cpath = work / "mosaic_crop.jpg"
    crop.save(cpath, quality=95)
    mw = solve_file(cpath, work, ra_c / 15.0, dec_c, radius=8.0)
    if not mw:
        print("!! could not plate-solve the mosaic around the obstruction")
        return 1
    print(f"\nmosaic crop solved: {mw['crval'][0]:.4f} {mw['crval'][1]:.4f}  "
          f"{mw['scale_arcsec_per_pixel']:.2f}\"/px  rot {mw['rotation_deg']:.2f}")

    # ---- 4. which clean subs actually cover the damage
    mask_c = mask[y0:y1, x0:x1]
    myy, mxx = np.nonzero(mask_c)
    step = max(1, myy.size // 3000)
    mra, mdec = pix_to_sky(mxx[::step].astype(float),
                           myy[::step].astype(float), mw)

    pat = fits.getheader(hdrs[clean[0]][0]).get("BAYERPAT", "GRBG").strip()
    code = BAYER.get(pat, cv2.COLOR_BayerGB2RGB)
    print(f"CFA pattern {pat}")

    cands = []
    for t in clean:
        f, ra, dec = hdrs[t]
        d = np.degrees(np.arccos(np.clip(
            np.sin(np.radians(dec)) * np.sin(np.radians(mdec.mean())) +
            np.cos(np.radians(dec)) * np.cos(np.radians(mdec.mean())) *
            np.cos(np.radians(ra - mra.mean())), -1, 1)))
        cands.append((d, t, f, ra, dec))
    cands.sort()

    covering = []
    print("\nchecking clean subs for coverage of the damaged sky:")
    for d, t, f, ra, dec in cands[:40]:
        w = solve_file(f, work, ra / 15.0, dec, radius=5.0)
        if not w:
            continue
        xi, eta = sky_to_plane(mra, mdec, w["crval"])
        cd = np.linalg.inv(np.array(w["cd"], dtype=float))
        dx = cd[0, 0] * xi + cd[0, 1] * eta
        dy = cd[1, 0] * xi + cd[1, 1] * eta
        sx = dx + w["crpix"][0]
        sy = w["image_size"][1] - (dy + w["crpix"][1])
        inside = ((sx >= 40) & (sx < w["image_size"][0] - 40) &
                  (sy >= 40) & (sy < w["image_size"][1] - 40)).mean()
        if inside > 0.995:
            covering.append((t, f, w))
            print(f"   {t}  {d:.3f} deg away  covers {inside * 100:.1f}%")
        if len(covering) >= a.max_subs:
            break
    if not covering:
        print("!! no clean sub covers the damaged area - cannot repair")
        return 1
    print(f"\n{len(covering)} clean sub(s) fully cover the damage")

    if a.dry_run:
        print("\n--dry-run: nothing written")
        return 0

    # ---- 5. reproject and combine
    stack = []
    for t, f, w in covering:
        rgb = debayer(f, code)
        stack.append(reproject(rgb, w, mw, (ch, cw)))
    cube = np.stack(stack)
    with np.errstate(all="ignore"):
        med = np.nanmedian(cube, axis=0)
        sd = np.nanstd(cube, axis=0)
        keep = np.abs(cube - med) < 2.5 * np.maximum(sd, 1e-6)
        cube = np.where(keep, cube, np.nan)
        comb = np.nanmean(cube, axis=0)
    got = np.isfinite(comb).all(axis=2)
    print(f"combined {len(stack)} frames; "
          f"{got[mask_c].mean() * 100:.2f}% of the damaged pixels have data")
    if got[mask_c].mean() < 0.999:
        print("!! the clean subs do not cover every damaged pixel")
        return 1

    # ---- 6. align the patch to the mosaic itself
    # Two independent plate solves leave a couple of pixels between them.
    # That is under the seeing disc so it does not double a star, but the
    # mosaic is the thing being blended into, so match it directly.
    ref = arr[y0:y1, x0:x1]
    clean = np.isfinite(comb).all(axis=2) & ~mask_c

    def hp(z):
        z = np.nan_to_num(z.mean(axis=2)).astype(np.float32)
        return z - cv2.GaussianBlur(z, (0, 0), 12)

    win = clean.astype(np.float32)
    A = hp(ref) * win
    B = hp(comb) * win
    (sx_, sy_), resp = cv2.phaseCorrelate(A.astype(np.float64),
                                          B.astype(np.float64))
    print(f"patch alignment vs mosaic: dx {-sx_:+.2f} dy {-sy_:+.2f} px "
          f"(response {resp:.3f})")
    if abs(sx_) < 12 and abs(sy_) < 12:
        M = np.float32([[1, 0, -sx_], [0, 1, -sy_]])
        comb = cv2.warpAffine(comb, M, (comb.shape[1], comb.shape[0]),
                              flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT,
                              borderValue=(np.nan,) * 3)
        got = np.isfinite(comb).all(axis=2)
    else:
        print("!! alignment shift implausible - left unshifted")

    # ---- 7. match it to the surrounding sky, then feather in
    ring = cv2.dilate(mask_c.astype(np.uint8), np.ones((161, 161), np.uint8)).astype(bool)
    ann = ring & ~mask_c & got
    print(f"photometric match on {ann.sum()} px of shared clean sky")
    matched = quantile_match(comb, ref, ann)
    if matched is None:
        print("!! not enough shared sky to match tone")
        return 1

    soft = cv2.GaussianBlur(mask_c.astype(np.float32), (0, 0), 24)[..., None]
    soft = np.clip(soft, 0, 1)
    out = ref * (1 - soft) + np.nan_to_num(matched, nan=0.0) * soft

    res = arr.copy()
    res[y0:y1, x0:x1] = out
    dst = Path(a.out) if a.out else mos_path.with_name(mos_path.stem + "_patched.jpg")
    dst.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(res, 0, 255).astype(np.uint8)).save(dst, quality=95,
                                                                subsampling=0)
    print(f"\nwrote {dst}")

    def _warm(z):
        return cv2.GaussianBlur((z[..., 0] + z[..., 1]) / 2 - z[..., 2], (0, 0), 9)

    # Warmth, not greenness: the first version of this reported greenness and
    # said 0.4 for a frame that still carried an orange flake of the same tree.
    print(f"warm excess in the repaired area: "
          f"was {_warm(arr)[mask].max():.1f}  now {_warm(res)[mask].max():.1f}")
    shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
