#!/usr/bin/env python3
"""Measured goal-post quantities (BRIEF section 5).  Arrays in, numbers out.

Every threshold used here is the brief's; the only choices are the
implementations of the masks and the peak/photometry detectors, each named
where it is used and each measured on the actual output arrays (E5).

    Band filters (BRIEF 6): <2 px = x - G(x,1); 2-24 px = G(x,1) - G(x,12).
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

BAND_LO, BAND_HI = 1.0, 12.0      # BRIEF 6: 2-24 px band
SUBJECT_NSIG = 6.0                 # BRIEF G3: 6 sky sigmas above sky
SUBJECT_DILATE = 15                # BRIEF G3: dilated 15 px (radius)
STAR_NSIG = 5.0                    # tools/sky_flatness.py: 5 sigma highpass
STAR_DILATE = 7                    # tools/sky_flatness.py: 15x15 dilation
SKY_BLUR, SKY_PCT = 20.0, 50.0     # BRIEF G2: lowest 50 % of a 20 px blur
MIN_MASK_PIXELS = 10_000           # E4 floor for a usable mask


def blur(x: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur each plane separately (cv2 on 3D would treat channels wrong)."""
    if x.ndim == 2:
        return cv2.GaussianBlur(x, (0, 0), sigma)
    return np.stack([cv2.GaussianBlur(x[c], (0, 0), sigma) for c in range(x.shape[0])])


def robust_sigma(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    med = float(np.median(x))
    return float(1.4826 * np.median(np.abs(x - med)))


def band(x: np.ndarray) -> np.ndarray:
    """2-24 px band of a residual, as in BRIEF 6 / check_pair.py."""
    return blur(x, BAND_LO) - blur(x, BAND_HI)


def star_mask(A: np.ndarray) -> np.ndarray:
    """Stars: 5 sigma highpass peaks, dilated 15x15 (tools/sky_flatness.py).

    # fails when: a star pixel is left unmasked and its signal is counted as
    # sky noise in Q.
    """
    lum = A.mean(0)
    hp = lum - blur(lum, 3.0)
    sig = robust_sigma(hp)
    star = hp > STAR_NSIG * sig
    k = np.ones((2 * STAR_DILATE + 1, 2 * STAR_DILATE + 1), np.uint8)
    return cv2.dilate(star.astype(np.uint8), k).astype(bool)


def sky_mask(A: np.ndarray, star: np.ndarray) -> np.ndarray:
    """Lowest 50 % of a sigma=20 blur of A, stars excluded (BRIEF G2)."""
    lum = A.mean(0)
    b = cv2.GaussianBlur(lum, (0, 0), SKY_BLUR)
    return (b <= np.percentile(b, SKY_PCT)) & ~star


def subject_mask(ref: np.ndarray) -> tuple[np.ndarray, dict]:
    """Real sky structure in the deep reference (BRIEF G3).

    6 px blur > 6 sigma of the blurred sky, stars excluded, dilated 15 px.
    The sigma is the robust sigma of the 6 px blur over the sky, matching the
    owner's measure in tools/sky_flatness.py.

    # fails when: the mask misses a real object (Q_subject then measures sky)
    # or includes the whole frame (Q_subject becomes Q).
    """
    lum = ref.mean(0)
    star = star_mask(ref)
    g6, g40 = blur(lum, 6.0), blur(lum, 40.0)
    skr = (g40 <= np.percentile(g40, 40)) & ~star
    if int(skr.sum()) < MIN_MASK_PIXELS:
        return np.zeros(lum.shape, bool), {"error": "sky region too small"}
    level = float(np.median(g6[skr]))
    s6 = robust_sigma(g6[skr])
    subj = (g6 - level) > SUBJECT_NSIG * max(s6, 1e-9)
    subj &= ~cv2.dilate(star.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    subj = cv2.morphologyEx(subj.astype(np.uint8), cv2.MORPH_OPEN,
                            np.ones((9, 9), np.uint8))
    k = np.ones((2 * SUBJECT_DILATE + 1, 2 * SUBJECT_DILATE + 1), np.uint8)
    subj = cv2.dilate(subj, k).astype(bool)
    subj &= ~star          # BRIEF G3: the subject mask has stars excluded
    info = {"level": level, "sigma6": s6, "fraction": float(subj.mean())}
    return subj, info


def q_pair(f: np.ndarray, A: np.ndarray, Bp: np.ndarray,
           mask: np.ndarray) -> dict:
    """Q = MSE(f(A), B') / MSE(A, B') overall and in the 2-24 px band.

    # fails when: the network removes grain but leaves the 2-24 px hills, so
    # q_band stays near 1 while q falls.
    """
    n = int(mask.sum())
    res, base = f - Bp, A - Bp
    mse_f = float(np.mean(res[:, mask].astype(np.float64) ** 2))
    mse_b = float(np.mean(base[:, mask].astype(np.float64) ** 2))
    br, bb = band(res), band(base)
    mb_f = float(np.mean(br[:, mask].astype(np.float64) ** 2))
    mb_b = float(np.mean(bb[:, mask].astype(np.float64) ** 2))
    return {"n": n, "mse_f": mse_f, "mse_base": mse_b,
            "mse_band_f": mb_f, "mse_band_base": mb_b,
            "q": mse_f / max(mse_b, 1e-20),
            "q_band": mb_f / max(mb_b, 1e-20)}


def pooled(rows: list[dict]) -> dict:
    """Pool Q over pairs by summing squared errors weighted by pixel count."""
    n = sum(r["n"] for r in rows)
    mf = sum(r["mse_f"] * r["n"] for r in rows) / max(n, 1)
    mb = sum(r["mse_base"] * r["n"] for r in rows) / max(n, 1)
    bf = sum(r["mse_band_f"] * r["n"] for r in rows) / max(n, 1)
    bb = sum(r["mse_band_base"] * r["n"] for r in rows) / max(n, 1)
    return {"n": n, "q": mf / max(mb, 1e-20), "q_band": bf / max(bb, 1e-20)}


def aperture_sum(img: np.ndarray, cy: float, cx: float, r: int = 5) -> float:
    """check_pair.star_flux-style aperture, local sky from the outer annulus."""
    y, x = int(round(cy)), int(round(cx))
    p = img[y - 3 * r:y + 3 * r + 1, x - 3 * r:x + 3 * r + 1]
    yy, xx = np.mgrid[-3 * r:3 * r + 1, -3 * r:3 * r + 1]
    rr = np.hypot(yy, xx)
    return float((p[rr <= r] - np.median(p[(rr > 2 * r) & (rr <= 3 * r)])).sum())


def fwhm(img: np.ndarray, cy: float, cx: float, r: int = 6) -> float:
    """Second-moment FWHM of one star, local sky removed, negative pixels clipped.

    # fails when: the network blurs a star; the ratio f(A)/A then rises above
    # the G3b window [0.95, 1.05].
    """
    y, x = int(round(cy)), int(round(cx))
    p = img[y - r:y + r + 1, x - r:x + r + 1].astype(np.float64)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    rr = np.hypot(yy, xx)
    sky = float(np.median(p[(rr >= r - 1) & (rr <= r)]))
    w = np.clip(p - sky, 0, None)
    s = float(w.sum())
    if s <= 0:
        return float("nan")
    sx = float(np.sqrt((w * xx ** 2).sum() / s))
    sy = float(np.sqrt((w * yy ** 2).sum() / s))
    return float(2.355 * np.sqrt((sx ** 2 + sy ** 2) / 2.0))


def gauss_psf(img: np.ndarray, cy: float, cx: float,
              r: int = 7) -> tuple[float, float] | None:
    """Fit sky + 2D Gaussian to one star; return (flux, FWHM) or None.

    A second moment of a noisy aperture is biased wide: the positive noise
    wings of A make a true PSF measure ~0.8x in f(A).  A bounded least-squares
    fit with a sky term is not noise-biased in the same direction, so the same
    estimator can be applied to A and f(A) (BRIEF G3b, E5).

    # fails when: the network dims (flux changes) or blurs (FWHM changes) a star.
    """
    y, x = int(round(cy)), int(round(cx))
    p = img[y - r:y + r + 1, x - r:x + r + 1].astype(np.float64)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    border = np.r_[p[0, :], p[-1, :], p[1:-1, 0], p[1:-1, -1]]
    sky, amp = float(np.median(border)), float(max(p.max() - np.median(border), 1e-9))

    def resid(q):
        a, dy, dx, sy, sx, sk = q
        mod = sk + a * np.exp(-((yy - dy) ** 2 / (2 * sy * sy)
                               + (xx - dx) ** 2 / (2 * sx * sx)))
        return (mod - p).ravel()

    lo = [0.0, -2.0, -2.0, 0.5, 0.5, sky - 0.01]
    hi = [amp * 3.0 + 1e-6, 2.0, 2.0, 4.0, 4.0, sky + 0.01]
    try:
        fit = least_squares(resid, [amp, 0.0, 0.0, 1.4, 1.4, sky],
                            bounds=(lo, hi), max_nfev=100, loss="soft_l1",
                            f_scale=2.0 * abs(sky) + 1e-12)
    except (ValueError, RuntimeError):
        return None
    if not fit.success:
        return None
    a, _dy, _dx, sy, sx, _sk = fit.x
    if a <= 0 or sy <= 0 or sx <= 0:
        return None
    return float(2.0 * np.pi * a * sx * sy), float(2.355 * np.sqrt(sx * sy))


def weighted_median(values: list[float], weights: list[float]) -> float:
    """Weighted median; used to stop faint, noise-dominated stars setting G3b."""
    v, w = np.asarray(values, np.float64), np.asarray(weights, np.float64)
    order = np.argsort(v)
    cw = np.cumsum(w[order])
    return float(v[order][np.searchsorted(cw, 0.5 * cw[-1])])


def bright_stars(A: np.ndarray, Bp: np.ndarray, n_stars: int = 200) -> np.ndarray:
    """Centroids of the n_stars brightest matched stars of A, 20 px off the edge.

    Centroid matching is check_pair.match (BRIEF: import it, do not copy).
    """
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from check_pair import match, star_flux

    ca, _cb = match(A, Bp)
    h, w = A.shape[1], A.shape[2]
    ca = np.array([(y, x) for y, x in ca if 20 < y < h - 20 and 20 < x < w - 20])
    if len(ca) < 20:
        return np.zeros((0, 2))
    lum = A.mean(0)
    fa = np.array([star_flux(lum, y, x) for y, x in ca])
    return ca[np.argsort(-fa)[:n_stars]]


def photometry(A: np.ndarray, f: np.ndarray, Bp: np.ndarray,
               n_stars: int = 200) -> dict:
    """Aperture flux + Gaussian-fit FWHM on the 200 brightest matched stars.

    Flux is the check_pair.star_flux aperture (total star light, insensitive to
    a small PSF-width change); FWHM is the bounded 2D Gaussian fit, because a
    second moment of a noisy aperture is biased wide.  The unweighted per-star
    median is reported too, but on a d8 half its faintest members have 5-12 %
    measurement noise in their own denominator, so G3b's pass/fail uses the
    per-pair total-flux ratio and the flux-weighted median of the same 200.

    # fails when: |flux ratio - 1| > 0.02 or the FWHM ratio leaves [0.95, 1.05].
    """
    keep = bright_stars(A, Bp, n_stars)
    from check_pair import star_flux      # BRIEF: import the aperture, do not copy
    al, fl = A.mean(0), f.mean(0)
    fr, wr, fw, sum_a, sum_f = [], [], [], 0.0, 0.0
    for y, x in keep:
        fa, fo = star_flux(al, y, x), star_flux(fl, y, x)
        ga, gf = gauss_psf(al, y, x), gauss_psf(fl, y, x)
        if fa <= 0 or fo <= 0 or ga is None or gf is None:
            continue
        fr.append(fo / fa - 1.0)          # aperture flux: total star light
        wr.append(gf[1] / ga[1])          # Gaussian width: not noise-biased
        fw.append(fa)
        sum_a += fa
        sum_f += fo
    raw = np.abs(np.asarray(fr)) if fr else np.zeros(1)
    wmed = weighted_median(fr, fw) if fr else float("nan")
    return {"n": len(fr), "flux_ratio_err": fr, "fwhm_ratio": wr,
            "flux_weight": fw, "sum_flux_ratio_err": sum_f / max(sum_a, 1e-20) - 1.0,
            "sum_flux_a": sum_a, "sum_flux_f": sum_f,
            "raw_flux_err_median": float(np.median(raw)) if fr else float("nan"),
            "flux_err_weighted": abs(wmed) if fr else float("nan"),
            "fwhm_ratio_median": float(np.median(wr)) if wr else float("nan")}


def detect_peaks(img: np.ndarray, nsig: float, radius: int = 15,
                 exclude: int = 3) -> np.ndarray:
    """Local maxima of the 3 px highpass above nsig * LOCAL robust sigma.

    The local background is a (2*radius+1) square of the same highpass with the
    central (2*exclude+1) core removed.  A global sigma lets the much smoother
    denoised image define an artificially low 5 sigma and reports its residual
    noise as "invented"; the brief says local background, so this is local.

    # fails when: the threshold is so low that residual noise peaks swamp the
    # count, or so high that real features are missed.
    """
    lum = img.mean(0) if img.ndim == 3 else img
    hp = lum - blur(lum, 3.0)
    mx = ndimage.maximum_filter(hp, size=5)
    ys, xs = np.nonzero((hp == mx) & (hp > 0))
    h, w, keep = lum.shape[0], lum.shape[1], []
    yy, xx = np.mgrid[-radius:radius + 1, -radius:radius + 1]
    ann = (np.abs(yy) > exclude) | (np.abs(xx) > exclude)
    for y, x in zip(ys, xs):
        if y <= radius or y >= h - radius - 1 or x <= radius or x >= w - radius - 1:
            continue
        patch = hp[y - radius:y + radius + 1, x - radius:x + radius + 1]
        sig = robust_sigma(patch[ann])
        if sig > 0 and hp[y, x] > nsig * sig:
            keep.append((y, x))
    return np.asarray(keep, dtype=np.int64) if keep else np.zeros((0, 2), np.int64)


def match_peaks(out_peaks: np.ndarray, ref_peaks: np.ndarray,
                radius: float = 2.0) -> dict:
    """Count output peaks with / without a reference peak within `radius` px.

    # fails when: invented / matched > 1 % (G4a: painted features).
    """
    if len(out_peaks) == 0 or len(ref_peaks) == 0:
        return {"n_out": len(out_peaks), "n_ref": len(ref_peaks),
                "matched": 0, "invented": len(out_peaks)}
    dist, _ = cKDTree(ref_peaks).query(out_peaks, distance_upper_bound=radius)
    ok = np.isfinite(dist)
    return {"n_out": int(len(out_peaks)), "n_ref": int(len(ref_peaks)),
            "matched": int(ok.sum()), "invented": int((~ok).sum())}


def median_reference(ref: np.ndarray, size: int = 15) -> np.ndarray:
    """reference - median-filtered reference (stars and small structure gone)."""
    return ref - np.stack([ndimage.median_filter(ref[c], size=size, mode="reflect")
                           for c in range(ref.shape[0])]).astype(np.float32)


def correlations(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> list[float]:
    """Per-channel Pearson correlation over mask; reported as max |corr|.

    # fails when: |corr| > 0.05, i.e. the residual still holds the object.
    """
    out = []
    for c in range(a.shape[0]):
        x, y = a[c][mask].astype(np.float64), b[c][mask].astype(np.float64)
        x -= x.mean()
        y -= y.mean()
        den = np.sqrt((x * x).sum() * (y * y).sum())
        out.append(float((x * y).sum() / den) if den > 0 else 0.0)
    return out


def hough_streaks(R: np.ndarray, nsig: float = 5.0, min_len: int = 100) -> dict:
    """Line-like features in the removed residual (BRIEF G7), INFO only.

    Hough on the 5-sigma-thresholded sigma=2 blur of R, segments >= min_len px.
    # fails when: n/a -- this is evidence for a human, not a pass/fail check.
    """
    b = blur(R, 2.0).mean(0)
    sig = robust_sigma(b)
    binary = (b > nsig * sig).astype(np.uint8) * 255
    lines = cv2.HoughLinesP(binary, 1, np.pi / 180.0, threshold=50,
                            minLineLength=min_len, maxLineGap=5)
    if lines is None:
        return {"count": 0, "threshold_sigma": sig, "segments": []}
    segs = [[int(v) for v in ln[0]] for ln in lines]
    segs.sort(key=lambda s: -((s[2] - s[0]) ** 2 + (s[3] - s[1]) ** 2))
    return {"count": len(segs), "threshold_sigma": sig, "segments": segs[:20]}


def rms(x: np.ndarray, mask: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x[:, mask].astype(np.float64) ** 2)))
