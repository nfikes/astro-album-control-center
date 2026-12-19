#!/usr/bin/env python3
"""Continuum subtraction (CS) -- owner 2026-12-11: "improve the ASIP pipeline to do continuum subtraction (add a node for
it)", after "search online how to add DualBand filter image data to broadband IRCUT filter images".

The dual-band (LP) red channel holds H-alpha PLUS the same starlight and galaxy light the broadband (IRCUT) red holds.
This node removes that continuum the way practitioners do (docs/PLAN_lp_integration.md):

  1. ONE GRID.  The LP supplement must lie on the base master's grid.  Measured (ORB + RANSAC on both stacks); beyond
     0.3 deg / 1.5 px the node refuses.  12-11: a stacker bug left M 31's base 27 deg off its LP supplement and the old
     knot step painted 4,598 star residues red -- this check stops that before any colour is touched.
  1b. SUB-PIXEL ALIGNMENT (v4).  The grid check allows 1.5 px; a star's residue is a +/- dipole for any offset at all, and
     a blend that keeps only the + half turns it into a ring (12-11 M 31 warped test: 0.9 px left 33% of stars ringed
     > 1 sigma).  The LP stacks are shifted by the median centroid offset of hundreds of stars (Lanczos).
  2. MATCHED STAR SHARPNESS.  The two stacks come from different nights; the sharper one is blurred to the softer one's
     star width (Gaussian, measured on the same stars), so a star cancels instead of leaving a ring.  No star mask.
  3. k FROM STAR PHOTOMETRY.  Stars have no H-alpha line, so LP_R / IRCUT_R over hundreds of unsaturated stars IS the
     continuum ratio.  Each LP half gets its own k (each half is its own integration).
  4. Ha = (LP_R - k IRCUT_R) / (1 - k): the subtraction also removed the H-alpha the IRCUT red itself holds; in a linear
     model with one photometric scale the PHANGS iteration converges to exactly this factor.
  5. STAR REPLACEMENT (v5; v2-v4 cancelled the flux only).  One k leaves each star a residue of (k_i - k) x its light -- k_i scatters ~2% from star
     to star -- and both LP halves agree on it, so a split-half test keeps it as "signal" (12-11 M 31: 8% of stars kept
     a ring, 52% after the blend).  Each star whose own LP/IRCUT ratio is continuum-like (within 25% of k: an H-alpha
     knot sits far above) has its footprint in the layer replaced by its own surroundings (the diffuse H-alpha under
     it stays).  Removing only its flux (v2-v4) left the SHAPE: two nights' star profiles differ across the field, so
     a 3,000-sigma star kept tens of sigma at its core and the blend kept the positive ones (12-11: 32% of stars).
     The footprint is where the star's own light falls to 1 sigma; the brighter star owns shared pixels.  This is
     not a star mask: a star is replaced only when its own LP/IRCUT ratio proves it is continuum.
     Saturated star cores carry no ratio at all: the layer is faded to zero there (the star is white anyway).

Writes beside the base master: <stem>_cs_HC.fits (+ _a, _b halves), <stem>_cs_stars.npz (the star photometry
Galaxy light correction refits), <stem>_cs_HC.json (every number).  Never touches the base pixels; Filter combine
blends the layer.  Runs inside Filter combine's hook (head of background extraction) where the pipeline has it on.

    python pipeline/continuum_subtraction.py <master.fits> [--target m31]
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
NODE = "continuum_subtraction"
VERSION = 5
GRID_MAX_DEG, GRID_MAX_PX = 0.3, 1.5
AP_R, ANN_IN, ANN_OUT, HALF = 6, 10, 15, 15        # aperture photometry radii (px)
STAR_NSIG = 12.0
N_STARS = 900
N_CANCEL = 4000          # stars whose residue is cancelled (the brightest; fainter ones sit below the noise)
CANCEL_TOL = 0.25        # a star is continuum-like when |k_i / k - 1| < this (an H-alpha knot is far above)
CANCEL_R, CANCEL_TAPER = 8, 15


def _cv():
    import cv2
    return cv2


def test_on(node: str) -> bool:
    """Test renders only (never a production switch): ASIP_TEST_NODES_ON=a,b turns those nodes on for one process."""
    return node in {x.strip() for x in os.environ.get("ASIP_TEST_NODES_ON", "").split(",") if x.strip()}


def node_active(preset: str, node: str) -> bool:
    import filter_split as FS
    return test_on(node) or FS.node_on(preset, node)


def settings() -> dict:
    import filter_split as FS
    return {"mode": FS.setting(NODE, "mode"), "psf_match": FS.setting(NODE, "psf_match"), "k": FS.setting(NODE, "k")}


def layer_path(master: Path, kind: str = "cs", half: str = "") -> Path:
    m = Path(master)
    return m.with_name(f"{m.stem}_{kind}_HC{('_' + half) if half else ''}.fits")


def stars_path(master: Path) -> Path:
    m = Path(master)
    return m.with_name(f"{m.stem}_cs_stars.npz")


def active(master: Path, target: str | None = None):
    """(target, LP supplement paths) when this node applies (galaxy lane: IRCUT base, LP supplement), else None."""
    import filter_split as FS
    import pipelines as P
    m = Path(master)
    t = P.TARGETS.get(target or m.parent.parent.name)
    mode = settings()["mode"]
    if t is None or not node_active(t.preset, NODE) or mode == "off":
        return None
    if mode != "on" and str(t.preset) == "galaxy":
        # owner 2026-12-13: a galaxy with LP + IRCUT subs takes the Filter conditioner's knot gate (the M 31 x10 look),
        # not the continuum-subtracted layer; "on" brings this node back
        return None
    got = FS.available(m)
    if not got or got[0] != "LP":
        return None
    return t, got[1]


def stamp_inactive(master: Path, target: str | None = None) -> None:
    """Trace stamp when active() said no (12-13: the knot-gate default left this node unstamped on M 31 / M 63, a
    trace gap at its graph position)."""
    try:
        import node_trace as NT
        import pipelines as P
        t = P.TARGETS.get(target or Path(master).parent.parent.name)
        why = ("off in this pipeline" if settings()["mode"] == "off" else
               "auto: a galaxy with LP + IRCUT subs takes the Filter conditioner's knot gate (owner 2026-12-13)"
               if t is not None and str(t.preset) == "galaxy" else "no LP supplement for this target")
        NT.skip(NODE, why)
    except Exception:                                          # noqa: BLE001 -- a stamp never stops a render
        pass


def cache_key(preset: str) -> str:
    """For run_pipeline's split cache: these nodes' on/off, settings and code versions (a split made without them, or
    by older code, is never reused for a render that has them)."""
    import filter_combine as FC
    import galaxy_light_correction as GLC
    on = [n for n in (NODE, GLC.NODE) if node_active(preset, n)]
    if not on:
        return "off"
    return json.dumps({"on": on, "cs": settings(), "glc": GLC.settings(), "v": [VERSION, GLC.VERSION, FC.VERSION]},
                      sort_keys=True)


# ── measurements ─────────────────────────────────────────────────────────────

def _stretch8(L: np.ndarray, valid: np.ndarray) -> np.ndarray:
    v = L[valid]
    lo, hi = np.percentile(v, 5), np.percentile(v, 99.7)
    return (np.clip((L - lo) / max(hi - lo, 1e-12), 0, 1) ** 0.5 * 255).astype(np.uint8)


def grid_check(base: np.ndarray, supp: np.ndarray, valid: np.ndarray) -> dict:
    """Rotation / shift of the supplement against the base, from ORB features + RANSAC (stars dominate)."""
    cv2 = _cv()
    a, b = _stretch8(base.mean(0), valid), _stretch8(supp.mean(0), valid)
    orb = cv2.ORB_create(6000)
    ka, da = orb.detectAndCompute(a, None)
    kb, db = orb.detectAndCompute(b, None)
    if da is None or db is None:
        return {"ok": False, "why": "no features"}
    m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    if len(m) < 30:
        return {"ok": False, "why": f"only {len(m)} feature matches"}
    pa = np.float32([ka[x.queryIdx].pt for x in m])
    pb = np.float32([kb[x.trainIdx].pt for x in m])
    M, inl = cv2.estimateAffinePartial2D(pa, pb, method=cv2.RANSAC, ransacReprojThreshold=2.0)
    if M is None:
        return {"ok": False, "why": "no affine fit"}
    rot = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    sh = float(np.hypot(M[0, 2], M[1, 2]))
    ok = abs(rot) <= GRID_MAX_DEG and sh <= GRID_MAX_PX and int(inl.sum()) >= 30
    return {"ok": bool(ok), "rotation_deg": round(rot, 3), "shift_px": round(sh, 2), "inliers": int(inl.sum()),
            "matches": len(m), "limits": [GRID_MAX_DEG, GRID_MAX_PX]}


def find_stars(L: np.ndarray, valid: np.ndarray, n_max: int = N_STARS) -> tuple[np.ndarray, np.ndarray]:
    """Unsaturated, isolated stars (y, x) on the base luminance: local maxima of a 4-px high-pass above 12 sigma."""
    cv2 = _cv()
    hp = L - cv2.GaussianBlur(L, (0, 0), 4)
    v = hp[valid]
    ns = 1.4826 * float(np.median(np.abs(v - np.median(v)))) + 1e-12
    mx = cv2.dilate(hp, np.ones((2 * ANN_IN + 1, 2 * ANN_IN + 1), np.uint8))
    sat = 0.8 * float(np.percentile(L[valid], 99.999))
    cand = (hp == mx) & (hp > STAR_NSIG * ns) & valid & (L < sat)
    H, W = L.shape
    ys, xs = np.where(cand)
    keep = (ys >= HALF) & (ys < H - HALF) & (xs >= HALF) & (xs < W - HALF)
    ys, xs = ys[keep], xs[keep]
    order = np.argsort(-hp[ys, xs])[:n_max]
    return ys[order], xs[order]


_YY, _XX = np.mgrid[-HALF:HALF + 1, -HALF:HALF + 1]
_RR = np.hypot(_YY, _XX)
_AP, _ANN = _RR <= AP_R, (_RR >= ANN_IN) & (_RR <= ANN_OUT)


def photometry(img: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(flux, sigma-width) per star: aperture sum minus the annulus median; width from the second moment."""
    flux = np.empty(len(ys), np.float64)
    wid = np.empty(len(ys), np.float64)
    for i, (y, x) in enumerate(zip(ys, xs)):
        p = img[y - HALF:y + HALF + 1, x - HALF:x + HALF + 1].astype(np.float64)
        bg = float(np.median(p[_ANN]))
        q = np.clip(p - bg, 0, None) * _AP
        s = q.sum()
        flux[i] = float((p[_AP] - bg).sum())
        wid[i] = float(np.sqrt((q * _RR ** 2).sum() / (2 * s))) if s > 0 else np.nan
    return flux, wid


def _robust(x: np.ndarray) -> tuple[float, float, int]:
    x = x[np.isfinite(x)]
    if x.size < 10:
        return float("nan"), float("nan"), int(x.size)
    for _ in range(3):
        med = float(np.median(x))
        mad = 1.4826 * float(np.median(np.abs(x - med))) + 1e-12
        x = x[np.abs(x - med) < 3 * mad]
    return float(np.median(x)), 1.4826 * float(np.median(np.abs(x - np.median(x)))), int(x.size)


OPEN_PX = 15             # grey opening that removes stars (FWHM ~3.7 px) and keeps the smooth light


def smooth_light(img: np.ndarray) -> np.ndarray:
    """The starless (smooth) light: a 15-px grey opening, lightly blurred."""
    cv2 = _cv()
    el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OPEN_PX, OPEN_PX))
    return cv2.GaussianBlur(cv2.morphologyEx(img.astype(np.float32), cv2.MORPH_OPEN, el), (0, 0), 2)


def star_radius(peak_sigma: np.ndarray, psf_sigma: float) -> np.ndarray:
    """Footprint radius: where a Gaussian star of this peak (in IRCUT noise units) falls to 1 sigma, + 1.5 px of wing."""
    return np.clip(1.5 + psf_sigma * np.sqrt(2 * np.log(np.maximum(peak_sigma, np.e))), 3, HALF - 1)


def replace_stars(layer: np.ndarray, ys, xs, ok, flux, radius) -> tuple[np.ndarray, np.ndarray]:
    """Each continuum-like star's footprint in the H-alpha layer becomes its surroundings (the 10-15 px median: the
    diffuse H-alpha under it stays); feathered over 1.5 px; the brighter star owns shared pixels.  Returns (layer,
    the replaced-weight map)."""
    H, W = layer.shape
    tgt = np.zeros((H, W), np.float32)
    wt = np.zeros((H, W), np.float32)
    for i in np.argsort(flux):
        if not ok[i]:
            continue
        y, x = int(ys[i]), int(xs[i])
        if not (HALF <= y < H - HALF and HALF <= x < W - HALF):
            continue
        p = layer[y - HALF:y + HALF + 1, x - HALF:x + HALF + 1]
        w = np.clip((radius[i] + 1.5 - _RR) / 1.5, 0, 1).astype(np.float32)
        sl = (slice(y - HALF, y + HALF + 1), slice(x - HALF, x + HALF + 1))
        m = w > 0
        tgt[sl][m] = float(np.median(p[_ANN]))
        wt[sl][m] = w[m]
    return (layer * (1 - wt) + tgt * wt).astype(np.float32), wt


def saturated_fade(L: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """1 everywhere, fading to 0 on saturated star cores (+6 px): no LP/IRCUT ratio exists there."""
    cv2 = _cv()
    top = float(np.percentile(L[valid], 99.999))
    sat = (L >= 0.98 * top).astype(np.uint8)
    if not sat.any():
        return np.ones(L.shape, np.float32)
    sat = cv2.dilate(sat, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    return (1 - cv2.GaussianBlur(sat.astype(np.float32), (0, 0), 3)).clip(0, 1).astype(np.float32)


def centroids(img: np.ndarray, ys, xs, r: int = 5) -> np.ndarray:
    """(dy, dx) of each star's light centre from its detected pixel (first moments, own surroundings removed)."""
    yy, xx = _YY, _XX
    w0 = _RR <= r
    out = np.full((len(ys), 2), np.nan)
    for i, (y, x) in enumerate(zip(ys, xs)):
        p = img[y - HALF:y + HALF + 1, x - HALF:x + HALF + 1].astype(np.float64)
        q = np.clip(p - float(np.median(p[_ANN])), 0, None) * w0
        s = q.sum()
        if s > 0:
            out[i] = ((q * yy).sum() / s, (q * xx).sum() / s)
    return out


def shift(a: np.ndarray, dy: float, dx: float) -> np.ndarray:
    cv2 = _cv()
    M = np.float32([[1, 0, dx], [0, 1, dy]])
    one = lambda p: cv2.warpAffine(p, M, (p.shape[1], p.shape[0]), flags=cv2.INTER_LANCZOS4,   # noqa: E731
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return np.stack([one(c) for c in a]) if a.ndim == 3 else one(a)


def _blur(a: np.ndarray, s: float) -> np.ndarray:
    if s <= 0.05:
        return a
    cv2 = _cv()
    return np.stack([cv2.GaussianBlur(c, (0, 0), s) for c in a]) if a.ndim == 3 else cv2.GaussianBlur(a, (0, 0), s)


def subtract(base: np.ndarray, supp: np.ndarray, sa: np.ndarray, sb: np.ndarray, log=print, k_pin=None,
             psf_match: bool = True) -> tuple[dict | None, dict]:
    """The CS core.  Returns ({'full','a','b','ir','lp','lpa','lpb','stars','cov','valid'}, report) or (None, report)."""
    import filter_conditioner as FCO
    sys.path.insert(0, str(ROOT / "experiments" / "galaxy_fork" / "lp"))
    import lp_common as LC
    valid = FCO._common_valid([base, supp, sa, sb], erode=41)
    if valid.mean() < 0.05:
        return None, {"skipped": "the LP supplement hardly overlaps the base"}
    rep: dict = {"valid_frac": round(float(valid.mean()), 4)}
    g = grid_check(base, supp, valid)
    rep["grid"] = g
    if not g.get("ok"):
        return None, {**rep, "skipped": f"LP and IRCUT are NOT on one grid ({g}); no layer (a stacking fault upstream)"}
    ir, _ = LC.sky_subtract(base, valid)
    lp, _ = LC.sky_subtract(supp, valid)
    la, _ = LC.sky_subtract(sa, valid)
    lb, _ = LC.sky_subtract(sb, valid)
    ys, xs = find_stars(ir.mean(0), valid)
    if len(ys) < 40:
        return None, {**rep, "skipped": f"only {len(ys)} usable stars for the continuum ratio"}
    c_ir, c_lp = centroids(ir[0], ys, xs), centroids(lp[0], ys, xs)
    d = c_lp - c_ir
    d = d[np.all(np.isfinite(d), 1) & (np.abs(d) < 2).all(1)]
    dy, dx = (float(np.median(d[:, 0])), float(np.median(d[:, 1]))) if len(d) >= 30 else (0.0, 0.0)
    rep["subpixel_offset_px"] = {"dy": round(dy, 3), "dx": round(dx, 3), "stars": int(len(d))}
    if np.hypot(dy, dx) > 0.03:
        lp, la, lb = shift(lp, -dy, -dx), shift(la, -dy, -dx), shift(lb, -dy, -dx)
        d2 = centroids(lp[0], ys, xs) - c_ir
        d2 = d2[np.all(np.isfinite(d2), 1) & (np.abs(d2) < 2).all(1)]
        rep["subpixel_offset_after_px"] = {"dy": round(float(np.median(d2[:, 0])), 3),
                                           "dx": round(float(np.median(d2[:, 1])), 3)}
    _, w_ir = photometry(ir[0], ys, xs)
    _, w_lp = photometry(lp[0], ys, xs)
    s_ir, _, _ = _robust(w_ir)
    s_lp, _, _ = _robust(w_lp)
    rep["star_width_px"] = {"ircut": round(s_ir, 3), "lp": round(s_lp, 3)}
    blur_ir = blur_lp = 0.0
    if psf_match and np.isfinite(s_ir) and np.isfinite(s_lp):
        d = s_lp ** 2 - s_ir ** 2
        if d > 0:
            blur_ir = float(np.sqrt(d))
        else:
            blur_lp = float(np.sqrt(-d))
    ir_m = _blur(ir, blur_ir)
    lp_m, la_m, lb_m = _blur(lp, blur_lp), _blur(la, blur_lp), _blur(lb, blur_lp)
    rep["psf_match"] = {"blur_ircut_sigma": round(blur_ir, 3), "blur_lp_sigma": round(blur_lp, 3)}
    F_ir = {c: photometry(ir_m[i], ys, xs)[0] for i, c in enumerate("RGB")}
    F_lp = photometry(lp_m[0], ys, xs)[0]
    F_la = photometry(la_m[0], ys, xs)[0]
    F_lb = photometry(lb_m[0], ys, xs)[0]
    good = (F_ir["R"] > 0) & (F_ir["G"] > 0) & (F_ir["B"] > 0) & (F_lp > 0)
    if good.sum() > 50:
        good &= F_ir["R"] > np.percentile(F_ir["R"][good], 20)
    k, k_sig, n = _robust(F_lp[good] / F_ir["R"][good])
    ka, _, _ = _robust(F_la[good] / F_ir["R"][good])
    kb, _, _ = _robust(F_lb[good] / F_ir["R"][good])
    if k_pin not in (None, "", "auto"):
        f = float(k_pin) / k
        k, ka, kb = k * f, ka * f, kb * f
        rep["k_pinned"] = float(k_pin)
    if not (np.isfinite(k) and 0 < k < 1):
        return None, {**rep, "skipped": f"continuum ratio from stars is {k} (needs 0 < k < 1)"}
    rep.update(k=round(k, 6), k_sigma=round(k_sig, 6), k_stars=n, k_a=round(ka, 6), k_b=round(kb, 6),
               stars_found=int(len(ys)))
    scale = 1.0 / (1.0 - k)
    full = ((lp_m[0] - k * ir_m[0]) * scale).astype(np.float32)
    ha_a = ((la_m[0] - ka * ir_m[0]) * scale).astype(np.float32)
    ha_b = ((lb_m[0] - kb * ir_m[0]) * scale).astype(np.float32)
    cov = FCO._common_valid([base, supp, sa, sb], erode=21).astype(np.float32)
    cov = _cv().GaussianBlur(cov, (0, 0), 3) * saturated_fade(ir.mean(0), valid)
    full, ha_a, ha_b = full * cov, ha_a * cov, ha_b * cov
    # star residue before cancellation: how much of each star's continuum is left (0 = a clean cancel)
    res = photometry(full, ys, xs)[0] / np.maximum(k * F_ir["R"] * scale, 1e-12)
    r_med, r_sig, _ = _robust(res[good])
    rep["star_residue_one_k"] = {"median_frac": round(r_med, 4), "sigma_frac": round(r_sig, 4)}
    cy, cx = find_stars(ir.mean(0), valid, n_max=N_CANCEL)
    Fc_ir = photometry(ir_m[0], cy, cx)[0]
    Fc = {h: photometry(img, cy, cx)[0] for h, img in (("full", lp_m[0]), ("a", la_m[0]), ("b", lb_m[0]))}
    with np.errstate(divide="ignore", invalid="ignore"):
        ki = Fc["full"] / Fc_ir
    ok = (Fc_ir > 0) & np.isfinite(ki) & (np.abs(ki / k - 1) < CANCEL_TOL)
    ir_s = smooth_light(ir_m[0])
    star_part = np.clip(ir_m[0] - ir_s, 0, None) * cov
    vs = ir_m[0][valid]
    n_ir = 1.4826 * float(np.median(np.abs(vs - np.median(vs)))) + 1e-12
    peak = np.array([star_part[y, x] for y, x in zip(cy, cx)]) / n_ir
    psf_s = max(s_ir, s_lp) if np.isfinite(s_ir) and np.isfinite(s_lp) else 1.6
    rad = star_radius(peak, psf_s)
    layers = {}
    for h, lay in (("full", full), ("a", ha_a), ("b", ha_b)):
        layers[h], wt = replace_stars(lay, cy, cx, ok, Fc_ir, rad)
    full, ha_a, ha_b = layers["full"], layers["a"], layers["b"]
    n_c = int(ok.sum())
    rep["star_footprint_frac"] = round(float((wt > 0.5)[valid].mean()), 5)
    res = photometry(full, ys, xs)[0] / np.maximum(k * F_ir["R"] * scale, 1e-12)
    r_med, r_sig, _ = _robust(res[good])
    rep["star_residue"] = {"median_frac": round(r_med, 4), "sigma_frac": round(r_sig, 4)}
    rep["stars_cancelled"] = {"cancelled": int(n_c), "found": int(len(cy)),
                              "left_as_line_sources": int(((Fc_ir > 0) & np.isfinite(ki) & (ki / k - 1 >= CANCEL_TOL)).sum())}
    rep["phangs_scale"] = round(scale, 5)
    stars = {"y": ys, "x": xs, "good": good, "F_ir_R": F_ir["R"], "F_ir_G": F_ir["G"], "F_ir_B": F_ir["B"],
             "F_lp": F_lp, "F_la": F_la, "F_lb": F_lb, "cy": cy, "cx": cx, "cok": ok, "c_ir": Fc_ir,
             "c_lp": Fc["full"], "c_la": Fc["a"], "c_lb": Fc["b"], "c_rad": rad}
    return {"full": full, "a": ha_a, "b": ha_b, "ir": ir_m, "lp": lp_m[0], "lpa": la_m[0], "lpb": lb_m[0],
            "stars": stars, "cov": cov, "valid": valid, "ir_smooth": ir_s, "star_part": star_part}, rep


# ── node plumbing ────────────────────────────────────────────────────────────

def signature(master: Path, paths: dict) -> str:
    st = settings()
    return json.dumps({"v": VERSION, "master": Path(master).stat().st_mtime,
                       **{k: p.stat().st_mtime for k, p in paths.items()},
                       "psf_match": st["psf_match"], "k": st["k"]}, sort_keys=True)


def _write(path: Path, arr: np.ndarray, hdr, note: str) -> None:
    from astropy.io import fits
    h = hdr.copy()
    for k in list(h.keys()):
        if str(k).startswith("NAXIS"):
            del h[k]
    h["CSNODE"] = (note, "Continuum subtraction layer")
    h["CSVER"] = (VERSION, "Continuum subtraction version")
    fits.writeto(path, arr.astype(np.float32), h, overwrite=True)


def run(master: Path, target: str | None = None, log=print, keep: bool = False):
    """Write (or reuse) the CS layers.  Returns (layer path, report) or (None, report).  keep=True also returns
    the in-memory arrays (Galaxy light correction reuses them in the same process)."""
    import filter_conditioner as FCO
    master = Path(master)
    act = active(master, target)
    if not act:
        return None, {"skipped": "not active (node off, or no LP supplement beside an IRCUT base)"}
    t, paths = act
    out, side = layer_path(master), layer_path(master).with_suffix(".json")
    sig = signature(master, paths)
    if not keep and out.exists() and side.exists():
        try:
            old = json.loads(side.read_text(encoding="utf-8"))
            if old.get("sig") == sig and all(layer_path(master, "cs", h).exists() for h in ("a", "b")):
                log(f"  continuum subtraction: k {old.get('k')} (unchanged) -> {out.name}")
                return out, old
        except ValueError:
            pass
    t0 = time.time()
    base, hdr = FCO._read_rgb(master)
    supp, _ = FCO._read_rgb(paths["full"])
    sa, _ = FCO._read_rgb(paths["a"])
    sb, _ = FCO._read_rgb(paths["b"])
    if not (supp.shape == base.shape == sa.shape == sb.shape):
        return None, {"skipped": f"shapes differ: base {base.shape}, LP {supp.shape}"}
    st = settings()
    res, rep = subtract(base, supp, sa, sb, log=log, k_pin=st["k"], psf_match=st["psf_match"] != "off")
    if res is None:
        log(f"  continuum subtraction: {rep.get('skipped')}")
        side.write_text(json.dumps({**rep, "sig": sig, "layer": None}, indent=1) + "\n", encoding="utf-8")
        return None, rep
    _write(out, res["full"], hdr, "Ha = (LP_R - k IRCUT_R)/(1-k)")
    _write(layer_path(master, "cs", "a"), res["a"], hdr, "half a")
    _write(layer_path(master, "cs", "b"), res["b"], hdr, "half b")
    np.savez_compressed(stars_path(master), **res["stars"])
    rep.update(sig=sig, version=VERSION, node=NODE, target=t.id, base=master.name,
               supplement={k: p.name for k, p in paths.items()}, seconds=round(time.time() - t0, 1),
               layer=out.name)
    side.write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    log(f"  continuum subtraction: one grid ({rep['grid']['rotation_deg']} deg, {rep['grid']['shift_px']} px; "
        f"sub-pixel {rep['subpixel_offset_px']['dy']}, {rep['subpixel_offset_px']['dx']} px corrected); "
        f"stars {rep['k_stars']}: k {rep['k']} +- {rep['k_sigma']}; star widths IRCUT {rep['star_width_px']['ircut']} / "
        f"LP {rep['star_width_px']['lp']} px; star residue {rep['star_residue_one_k']['median_frac']} -> "
        f"{rep['star_residue']['median_frac']} ({rep['stars_cancelled']['cancelled']} stars cancelled, "
        f"{rep['stars_cancelled']['left_as_line_sources']} left as line sources, {rep['star_footprint_frac']:.2%} of "
        f"the frame replaced) -> {out.name}")
    if keep:
        rep["_arrays"] = res
    return out, rep


def prepare(master: Path, target: str | None = None, log=print):
    out, rep = run(master, target, log=log)
    try:
        import node_trace as NT
        NT.stamp_if(NODE, "ran" if out else "skipped",
                    f"Ha layer {Path(out).name}, k {rep.get('k')}" if out else rep.get("skipped", "not applicable"))
    except Exception:                                          # noqa: BLE001 -- a stamp never stops a render
        pass
    return out, rep


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("master")
    ap.add_argument("--target")
    a = ap.parse_args()
    os.environ.setdefault("ASIP_TEST_NODES_ON", NODE)
    print(run(Path(a.master), a.target)[1])
