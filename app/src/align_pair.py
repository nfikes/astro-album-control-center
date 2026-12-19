#!/usr/bin/env python3
"""Register (align) one image to another's pixel frame using both images'
ASTAP WCS solutions from data/astap_cache.json.

Use case: the public-gallery compare slider swaps between two images of
the same target — raw+conditioned pair OR short+long exposure pair. If
the two frames were captured with even slightly different pointings,
the galaxy jumps when the slider crosses. This helper reprojects the
SOURCE image onto the REFERENCE image's pixel grid so the two align.

Approach: sample 9 anchor points in the reference's frame, project each
to (RA, Dec) via the reference WCS, then project back to source-pixel
coords via the source WCS. Fit an affine (2×3) that maps reference-pixel
→ source-pixel, then use cv2.warpAffine with the inverse to render the
source in reference-frame coords.

Output preserves the reference image's dimensions so the slider swap is
1:1 without any additional letterboxing.
"""
from __future__ import annotations
import json, math, sys
from pathlib import Path

import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]
CACHE_PATH = ROOT / "data" / "astap_cache.json"


def wcs_pixel_to_world(px, py, wcs):
    """FITS-convention pixel (1-indexed, y increases up) → (ra_deg, dec_deg)."""
    crpix1, crpix2 = wcs["crpix"]
    crval1, crval2 = wcs["crval"]
    (cd11, cd12), (cd21, cd22) = wcs["cd"]
    dx = px - crpix1
    dy = py - crpix2
    xi_deg  = cd11 * dx + cd12 * dy
    eta_deg = cd21 * dx + cd22 * dy
    D = math.pi / 180.0
    xi = xi_deg * D
    eta = eta_deg * D
    ra0 = crval1 * D
    dec0 = crval2 * D
    rho = math.hypot(xi, eta)
    if rho < 1e-15:
        return crval1, crval2
    c = math.atan(rho)
    sinC = math.sin(c); cosC = math.cos(c)
    dec = math.asin(cosC * math.sin(dec0) + eta * sinC * math.cos(dec0) / rho)
    ra_off = math.atan2(xi * sinC, rho * math.cos(dec0) * cosC - eta * math.sin(dec0) * sinC)
    ra = (ra0 + ra_off) / D
    dec = dec / D
    return ra, dec


def wcs_world_to_pixel(ra_deg, dec_deg, wcs):
    """(ra_deg, dec_deg) → FITS-convention pixel (1-indexed, y up)."""
    crpix1, crpix2 = wcs["crpix"]
    crval1, crval2 = wcs["crval"]
    (cd11, cd12), (cd21, cd22) = wcs["cd"]
    D = math.pi / 180.0
    ra = ra_deg * D
    dec = dec_deg * D
    ra0 = crval1 * D
    dec0 = crval2 * D
    cosC = math.sin(dec0) * math.sin(dec) + math.cos(dec0) * math.cos(dec) * math.cos(ra - ra0)
    if cosC <= 0:
        return None
    xi = math.cos(dec) * math.sin(ra - ra0) / cosC
    eta = (math.cos(dec0) * math.sin(dec) - math.sin(dec0) * math.cos(dec) * math.cos(ra - ra0)) / cosC
    xi_deg = xi / D
    eta_deg = eta / D
    det = cd11 * cd22 - cd12 * cd21
    if abs(det) < 1e-15:
        return None
    dx = ( cd22 * xi_deg - cd12 * eta_deg) / det
    dy = (-cd21 * xi_deg + cd11 * eta_deg) / det
    return crpix1 + dx, crpix2 + dy


def fits_to_browser_y(fits_y, image_h):
    """FITS y (bottom-left origin, +y up) → browser/OpenCV y (top-left, +y down)."""
    return image_h - fits_y


def browser_to_fits_y(browser_y, image_h):
    return image_h - browser_y


def compute_affine(src_wcs, ref_wcs, ref_w, ref_h):
    """Sample a 3×3 grid of anchors in the REFERENCE image (browser pixel
    space), map each through both WCS to get the corresponding coord in
    SRC. Least-squares fit an affine that takes REF pixels → SRC pixels.
    Returned as a 2×3 matrix suitable for cv2.warpAffine's WARP_INVERSE_MAP
    flag.
    """
    src_h_ref = src_wcs["image_size"][1]
    src_w_ref = src_wcs["image_size"][0]
    ref_pts = []
    src_pts = []
    for i in range(3):
        for j in range(3):
            # browser coords
            xb = (j + 1) * ref_w / 4
            yb = (i + 1) * ref_h / 4
            # to FITS
            yf = browser_to_fits_y(yb, ref_h)
            ra, dec = wcs_pixel_to_world(xb + 1, yf, ref_wcs)   # FITS 1-indexed
            proj = wcs_world_to_pixel(ra, dec, src_wcs)
            if proj is None:
                continue
            sx_fits, sy_fits = proj
            sx = sx_fits - 1                          # to 0-indexed
            sy = fits_to_browser_y(sy_fits, src_h_ref)
            if not (0 <= sx <= src_w_ref and 0 <= sy <= src_h_ref):
                continue
            ref_pts.append([xb, yb])
            src_pts.append([sx, sy])
    if len(ref_pts) < 4:
        return None
    ref_pts = np.array(ref_pts, dtype=np.float32)
    src_pts = np.array(src_pts, dtype=np.float32)
    # cv2.estimateAffine2D returns (2×3 matrix, inliers). RANSAC handles
    # any WCS outliers gracefully.
    M, _ = cv2.estimateAffine2D(ref_pts, src_pts, method=cv2.RANSAC,
                                ransacReprojThreshold=2.0)
    return M


def align_image(src_path: Path, ref_path: Path, out_path: Path,
                cache: dict) -> bool:
    """Warp src_path onto ref_path's frame; write to out_path.
    Returns True on success, False if either WCS is missing or fit fails.
    """
    src_abs = src_path.resolve()
    ref_abs = ref_path.resolve()
    src_key = str(src_abs.relative_to(ROOT).as_posix())
    ref_key = str(ref_abs.relative_to(ROOT).as_posix())
    src_entry = cache.get(src_key) or {}
    ref_entry = cache.get(ref_key) or {}
    src_wcs = (src_entry.get("result") or {})
    ref_wcs = (ref_entry.get("result") or {})
    if not (src_wcs.get("solved") and ref_wcs.get("solved")):
        return False
    src_img = cv2.imread(str(src_path), cv2.IMREAD_UNCHANGED)
    ref_img = cv2.imread(str(ref_path), cv2.IMREAD_UNCHANGED)
    if src_img is None or ref_img is None:
        return False
    ref_h, ref_w = ref_img.shape[:2]
    src_h, src_w = src_img.shape[:2]
    # The WCS is over the ORIGINAL FIT frame (e.g. 2160×3840). The JPG
    # files may be downscaled/rotated. Compute the JPG-scale factor by
    # comparing wcs.image_size to the JPG dims.
    src_scale_x = src_w / src_wcs["image_size"][0]
    src_scale_y = src_h / src_wcs["image_size"][1]
    ref_scale_x = ref_w / ref_wcs["image_size"][0]
    ref_scale_y = ref_h / ref_wcs["image_size"][1]
    # Compute affine in WCS-frame coords, then re-scale to JPG coords.
    M_wcs = compute_affine(src_wcs, ref_wcs, ref_wcs["image_size"][0], ref_wcs["image_size"][1])
    if M_wcs is None:
        return False
    # Turn M_wcs (ref_wcs_px → src_wcs_px) into (ref_jpg_px → src_jpg_px).
    #   ref_jpg = ref_scale * ref_wcs
    #   src_jpg = src_scale * src_wcs = src_scale * (M_wcs @ ref_wcs)
    #           = src_scale * M_wcs @ (ref_jpg / ref_scale)
    Sx_ref, Sy_ref = ref_scale_x, ref_scale_y
    Sx_src, Sy_src = src_scale_x, src_scale_y
    a, b, tx = M_wcs[0]
    c, d, ty = M_wcs[1]
    M_jpg = np.array([
        [Sx_src * a / Sx_ref, Sx_src * b / Sy_ref, Sx_src * tx],
        [Sy_src * c / Sx_ref, Sy_src * d / Sy_ref, Sy_src * ty],
    ], dtype=np.float32)
    warped = cv2.warpAffine(
        src_img, M_jpg, (ref_w, ref_h),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
    )

    # ── Refinement pass: ORB feature match ─────────────────────────────
    # The WCS-based warp gets us within ~100 px on the S30 (WCS solve
    # precision + affine-only approximation of the plate). Chain an ORB
    # feature-match pass on top so pinpoint stars line up to sub-pixel
    # accuracy — the actual image content is a much better alignment
    # signal than the WCS metadata alone.
    try:
        ref_gray  = cv2.cvtColor(ref_img,  cv2.COLOR_BGR2GRAY)
        warp_gray = cv2.cvtColor(warped,   cv2.COLOR_BGR2GRAY)
        orb = cv2.ORB_create(nfeatures=3000, scaleFactor=1.2, nlevels=8)
        kp1, des1 = orb.detectAndCompute(ref_gray,  None)
        kp2, des2 = orb.detectAndCompute(warp_gray, None)
        if des1 is not None and des2 is not None and len(kp1) > 20 and len(kp2) > 20:
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            matches = bf.match(des1, des2)
            matches = sorted(matches, key=lambda m: m.distance)[:200]
            if len(matches) >= 20:
                dst_pts = np.array([kp1[m.queryIdx].pt for m in matches], dtype=np.float32)
                src_pts = np.array([kp2[m.trainIdx].pt for m in matches], dtype=np.float32)
                M_ref, _ = cv2.estimateAffine2D(src_pts, dst_pts,
                                                method=cv2.RANSAC,
                                                ransacReprojThreshold=3.0,
                                                maxIters=2000, confidence=0.99)
                if M_ref is not None:
                    # Sanity: reject wild refinements (e.g. rotation >20°
                    # or scale >1.15) — those are usually match-inversions
                    # rather than genuine misalignment on top of WCS.
                    import math as _math
                    rot_deg = abs(_math.degrees(_math.atan2(M_ref[1][0], M_ref[0][0])))
                    scale = _math.hypot(M_ref[0][0], M_ref[1][0])
                    if rot_deg <= 20 and 0.85 <= scale <= 1.15:
                        warped = cv2.warpAffine(
                            warped, M_ref, (ref_w, ref_h),
                            flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
                        )
    except Exception:
        pass   # Refinement is best-effort; WCS-only alignment still shipped.

    cv2.imwrite(str(out_path), warped, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return True


def main():
    if len(sys.argv) < 4:
        print("usage: align_pair.py <src.jpg> <ref.jpg> <out.jpg>", file=sys.stderr)
        sys.exit(2)
    cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    ok = align_image(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), cache)
    print("OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
