#!/usr/bin/env python3
"""Filter conditioner (owner 2026-12-10): "a node after the Stack for LP subs in the Galaxy fork that gets whatever those
subs are for the filter combiner ... if it consumes LP subs and is set to Galaxy, it knows what it needs to do, and if it
consumes IRCUT and is set to Nebula, it knows what to do there."

It conditions the SECONDARY filter's stack (the lane Filter split does not use as the base) before Filter combine mixes
it into the base image.  One layer is written beside the base master, `"<stem>_cond_<TYPE>.fits"`, with a `.json` sidecar
holding every fitted number.  Filter combine reads that layer; this node never touches the base pixels.

Modes (type of the outgoing pipe in brackets):
  LP -> galaxy      HC   continuum-subtracted H-alpha: R_LP - k*R_IRCUT, k fitted as in experiments/galaxy_fork/lp/
                        lp_common.py (bright continuum, star-wing cross-check); the same evidence rule the 12-09 combine
                        used -- a knot must stand in BOTH halves (> 3.5 sigma each) and in the full stack (> 6 sigma),
                        and never on a star.
  IRCUT -> nebula   F    the broadband continuum: true star colour, reflection and dust.  The IRCUT stack is colour
                        calibrated as broadband (Siril's offline SPCC with the UV/IR Block filter when it can run on the
                        supplement, else a fit to Gaia DR3 star colours), background-flattened and level-matched to the
                        LP base (LP = k*IRCUT on the continuum).  Weighted only by where the IRCUT data exists.
  Ha/OIII/SII mono  HC/OC/SC
                        background-flattened and normalised to the base.  Synthetic tests only: Filter split has no
                        mono lane yet.
  anything else          no layer, one log line why, never a failure.

Runs at the head of Background extraction (pipeline/pipelines.py graxpert_bgext), inside the same hook as Filter combine,
and only where the chosen pipeline has this node ON.  A cached layer is reused when its signature (base + supplement
mtimes, settings, algorithm version) is unchanged.

    python pipeline/filter_conditioner.py <master.fits>        # what it would do (writes the layer)
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
NODE = "filter_conditioner"
VERSION = 1
SNR_DETECT, SNR_HALF, SNR_FULL = 3.5, 3.5, 6.0     # the 12-09 evidence rule, moved here from filter_combine
STAR_HP_SIGMA, STAR_HP_NSIG, STAR_GROW = 6.0, 8.0, 9
# Star mask (owner 2026-12-11: "why the LP subs are not adding the nebula knots to where some of my crosshairs are").
# "detect" = every compact high-pass spot in the IRCUT base is a star. In M 31's disk the knots and clusters are compact
# spots too: the mask covered 42% of the bright disk and dropped 943 of the 1,005 knots that passed the both-halves
# evidence (4 of the owner's 6 knot crosshairs). "gaia" = a spot is a star only if a Gaia catalogue star sits in it.
STAR_MASK = "detect"
# "ew" (owner 2026-12-13, held back: "every single star has a red halo inside the galaxy, and the knots are not that
# visible"): the knot GATE scored against the 2025 CC0 reference (experiments/asip3_render/m31_knot_gate.py). The LP
# stacks are moved onto the IRCUT grid (phase correlation, M 31: 0.51 px) and blurred to its star width, then a blob that
# passes the both-halves evidence is kept only when its SIGNED net line flux (aperture r 3 px minus the 6-9 px annulus)
# is at least EW_MIN of its own compact continuum: a star's residue nets to ~0 whatever its ring looks like (Gaia disk
# stars p99 0.26), a knot keeps its line flux (owner's knot crosshairs 0.72-2.24). Blobs inside a bright star's reach
# (Gaia G < HALO_MAG) are refused: the dual-band filter's own halos (crosshairs #7 #9 #15, 0.42-0.58). M 31: 59 knots,
# 79% red in the reference (chance 11%), 0.3% of the disk's Gaia stars touched, the owner's knots #1 #2 #6 #8 #16 kept.
EW_MIN, HALO_MAG = 0.6, 10.0
# 2026-12-13 test renders x10/x20 broke (sky level /30, noise x20): with no plate solve on the render's master no star
# was zoned, and 8 blobs sat on SATURATED star cores (IRCUT 0.93-0.97 of full scale, 21x the frame's p99.9) where
# LP - k*IR leaves 0.05-0.45 -- real knots are ~6e-5. A knot never sits on light brighter than BRIGHT_X x p99.9.
BRIGHT_X = 3.0
HALO_REACH = 3.5   # x the Gaia star-colour disc radius: M 31's G 8.7 star (crosshair #7) rings a 309-px arc 28 px out
TILE = 64
MONO_TYPES = {"Ha": "HC", "OIII": "OC", "SII": "SC"}
CLASS_ALIAS = {"galaxy": "galaxy", "cluster": "galaxy", "nebula": "nebula"}


def _cv():
    import cv2
    return cv2


def _fits():
    from astropy.io import fits
    return fits


def settings() -> dict:
    """The node's Pinned controls (Pipelines -> node -> Controls)."""
    import filter_split as FS
    return {"mode": FS.setting(NODE, "mode"),
            "into": FS.setting(NODE, "into"),
            "filter": FS.setting(NODE, "filter"),
            "evidence": FS.setting(NODE, "evidence", "2.5/4.0"),
            "star_mask": FS.setting(NODE, "star_mask", "auto"),
            "knot_feather": FS.setting(NODE, "knot_feather", "auto"),
            "knot_scale": FS.setting(NODE, "knot_scale", "16")}


def star_mask_for(preset: str, supp: str | None) -> str:
    """The Star mask the node uses for this target. auto (owner 2026-12-13, after the M 31 knot gate x10: "that should be
    how the real ASIP pipeline treats galaxies with both LP and IRCUT subs") = the knot gate (ew) for a galaxy whose
    supplement is LP, detect for everything else; a pinned value wins."""
    sm = str(settings().get("star_mask") or "auto")
    if sm in ("detect", "gaia", "ew"):
        return sm
    return "ew" if str(preset) == "galaxy" and str(supp or "").upper() == "LP" else "detect"


def _apply_evidence() -> None:
    """The node's Knot evidence control sets the both-halves rule (owner 2026-12-10: "I don't see nebula knots" at
    3.5/6.0, which kept 4 of M 31's 2,753 candidates). Read before the cache signature, so a new value re-conditions."""
    global SNR_DETECT, SNR_HALF, SNR_FULL, STAR_MASK
    sm = str(settings().get("star_mask") or "auto")
    STAR_MASK = sm if sm in ("detect", "gaia", "ew") else "detect"     # auto: set per target in _prepare (star_mask_for)
    try:
        h, f = (float(x) for x in str(settings().get("evidence") or "").split("/"))
    except (ValueError, TypeError):
        return
    if 0 < h <= f:
        SNR_HALF, SNR_FULL, SNR_DETECT = h, f, min(3.5, f)


def layer_type(into: str, filt: str) -> str | None:
    """The outgoing channel type for this pair, or None when the pair has no defined mode."""
    into, filt = str(into), str(filt)
    if filt == "LP" and into == "galaxy":
        return "HC"
    if filt == "IRCUT" and into == "nebula":
        return "F"
    if filt in MONO_TYPES:
        return MONO_TYPES[filt]
    return None


def layer_path(master: Path, typ: str) -> Path:
    m = Path(master)
    return m.with_name(f"{m.stem}_cond_{typ}.fits")


def sidecar_path(master: Path, typ: str) -> Path:
    return layer_path(master, typ).with_suffix(".json")


def _read_rgb(path: Path) -> tuple[np.ndarray, object]:
    """(3,H,W) float32 in 0..1-ish units, and the FITS header.  A 2-D file becomes one plane repeated."""
    fits = _fits()
    with fits.open(str(path), memmap=False) as hd:
        a = np.asarray(hd[0].data, dtype=np.float32)
        hdr = hd[0].header.copy()
    if a.ndim == 2:
        a = np.stack([a] * 3)
    elif a.ndim == 3 and a.shape[0] not in (3, 4) and a.shape[-1] in (3, 4):
        a = np.moveaxis(a, -1, 0)
    if a.ndim != 3 or a.shape[0] not in (3, 4):
        raise ValueError(f"{Path(path).name}: not a 3-plane RGB image: {a.shape}")
    a = a[:3]
    if float(np.nanmax(a)) > 5.0:
        a = a / 65535.0
    return np.nan_to_num(a.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), hdr


def _common_valid(arrays: list[np.ndarray], erode: int = 41) -> np.ndarray:
    cv2 = _cv()
    v = np.all([(np.isfinite(a) & (a != 0)).all(0) for a in arrays], 0)
    if erode > 0:
        v = cv2.erode(v.astype(np.uint8), np.ones((erode, erode), np.uint8)) > 0
    return v


def _coverage(arr: np.ndarray, erode: int = 7, feather: float = 1.5) -> np.ndarray:
    """Where this stack actually has data: finite, non-zero, its own border eroded and softly feathered."""
    cv2 = _cv()
    v = (np.isfinite(arr) & (arr != 0)).all(0) if arr.ndim == 3 else (np.isfinite(arr) & (arr != 0))
    if erode > 0:
        v = cv2.erode(v.astype(np.uint8), np.ones((erode, erode), np.uint8)) > 0
    w = v.astype(np.float32)
    if feather > 0:
        w = cv2.GaussianBlur(w, (0, 0), feather)
    return np.clip(w, 0, 1)


def _star_mask(base_rgb: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, float]:
    """The 12-09 combine's star mask: a strong 6-px high-pass on the base, grown 9 px."""
    cv2 = _cv()
    L = base_rgb.mean(0)
    hp = L - cv2.GaussianBlur(L, (0, 0), STAR_HP_SIGMA)
    v = hp[valid]
    ns = 1.4826 * float(np.median(np.abs(v - np.median(v)))) + 1e-12 if v.size else 1e-12
    star = cv2.dilate((hp > STAR_HP_NSIG * ns).astype(np.uint8),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (STAR_GROW, STAR_GROW))) > 0
    return star, ns


def _local_sigma(b: np.ndarray, star: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """A smooth per-pixel noise statistic (64-px robust tiles), not a zone."""
    cv2 = _cv()
    H, W = b.shape
    hy, wx = max(1, H // TILE), max(1, W // TILE)
    s = np.full((hy, wx), np.nan, np.float32)
    for i in range(hy):
        for j in range(wx):
            sl = np.s_[i * TILE:(i + 1) * TILE, j * TILE:(j + 1) * TILE]
            v = b[sl][~star[sl] & valid[sl]]
            if v.size > 200:
                s[i, j] = 1.4826 * float(np.median(np.abs(v - np.median(v))))
    s = np.where(np.isfinite(s), s, np.nanmedian(s) if np.isfinite(s).any() else 1.0)
    if min(s.shape) >= 3:
        s = cv2.medianBlur(s.astype(np.float32), 3)
    return np.maximum(cv2.resize(s, (W, H), interpolation=cv2.INTER_CUBIC), 1e-12)


def _band(x: np.ndarray, hi: float = 16) -> np.ndarray:
    cv2 = _cv()
    return cv2.GaussianBlur(x, (0, 0), 1.0) - cv2.GaussianBlur(x, (0, 0), hi)


# ── LP -> galaxy: the continuum-subtracted hydrogen channel ─────────────────

def _gaia_confirm(star: np.ndarray, wcs, log=print) -> tuple[np.ndarray, dict]:
    """Keep only the star-mask blobs that hold a Gaia catalogue star (Siril's offline XP catalogue, G < ~17.6).
    A knot or a cluster in a galaxy is not a catalogue star, so it is no longer masked as one."""
    cv2 = _cv()
    H, W = star.shape
    if wcs is None:
        return star, {"star_mask": "detect", "gaia": "no plate solve on the base: kept every detected spot"}
    sys.path.insert(0, str(ROOT / "experiments" / "m31_colour"))
    import gaia_star_colour as GSC
    corners = wcs.pixel_to_world_values(np.array([0, W, 0, W]), np.array([0, 0, H, H]))
    box = (min(corners[0]) - 0.1, max(corners[0]) + 0.1, min(corners[1]) - 0.1, max(corners[1]) + 0.1)
    try:
        s = GSC.load_field(box)
    except Exception as e:                                   # noqa: BLE001 -- no catalogue: the old rule
        return star, {"star_mask": "detect", "gaia": f"catalogue unreadable ({type(e).__name__}): kept every detected spot"}
    px, py = wcs.world_to_pixel_values(s["ra"] * GSC.K % 360, s["dec"] * GSC.K)   # array rows = FITS rows
    ok = np.isfinite(px) & np.isfinite(py) & (px >= 0) & (px < W) & (py >= 0) & (py < H)
    xi, yi = np.round(px[ok]).astype(int).clip(0, W - 1), np.round(py[ok]).astype(int).clip(0, H - 1)
    n, lab = cv2.connectedComponents(star.astype(np.uint8), connectivity=8)
    hit = np.zeros(n, bool)
    hit[np.unique(lab[yi, xi])] = True
    hit[0] = False
    out = hit[lab]
    rep = {"star_mask": "gaia", "gaia_stars_on_frame": int(ok.sum()), "spots_detected": int(n - 1),
           "spots_with_a_gaia_star": int(hit.sum()), "mask_px_before": int(star.sum()), "mask_px_after": int(out.sum())}
    log(f"  filter conditioner: star mask by Gaia: {hit.sum()} of {n - 1} spots hold a catalogue star "
        f"({ok.sum()} Gaia stars on the frame); the rest are not masked as stars")
    return out, rep


def condition_hc(base: np.ndarray, supp: np.ndarray, sa: np.ndarray | None, sb: np.ndarray | None,
                 log=print, wcs=None, tid: str = "") -> tuple[np.ndarray | None, dict]:
    """HC: R_LP - k*R_IRCUT, kept only where both halves and the full stack agree, never on a star."""
    cv2 = _cv()
    if STAR_MASK == "ew" and sa is not None and sb is not None:
        return _knot_gate(base, supp, sa, sb, log=log, wcs=wcs, tid=tid)
    sys.path.insert(0, str(ROOT / "experiments" / "galaxy_fork" / "lp"))
    import lp_common as LC
    arrays = [base, supp] + [a for a in (sa, sb) if a is not None]
    valid = _common_valid(arrays, erode=41)
    if valid.mean() < 0.05:
        return None, {"skipped": "the supplement hardly overlaps the base"}
    H, W = base.shape[1:]
    lp_s, lp_sky = LC.sky_subtract(supp, valid)
    ir_s, ir_sky = LC.sky_subtract(base, valid)
    la_s = lb_s = None
    ka = kb = None
    ca = cb = 0.0
    if sa is not None:
        la_s, la_sky = LC.sky_subtract(sa, valid)
    if sb is not None:
        lb_s, lb_sky = LC.sky_subtract(sb, valid)
    star, hp_ns = _star_mask(ir_s, valid)
    star_rep = {"star_mask": "detect"}
    if STAR_MASK == "gaia":
        star, star_rep = _gaia_confirm(star, wcs, log=log)
    irr = ir_s[0][valid & ~star]
    if irr.size < 500:
        return None, {"skipped": "too few continuum pixels in the base"}
    p80, p995 = np.percentile(irr, [80.0, 99.5])
    bright = valid & ~star & (ir_s[0] > p80) & (ir_s[0] < p995)
    rep: dict = {**star_rep, "valid_px": int(valid.sum()), "valid_frac": round(float(valid.mean()), 4),
                 "star_px": int(star.sum()), "bright_px": int(bright.sum()),
                 "lp_sky": [round(float(x), 8) for x in lp_sky], "ir_sky": [round(float(x), 8) for x in ir_sky]}
    try:
        k_disk, c, fit = LC.fit_k_intercept(lp_s[0], ir_s[0], bright)
        rep["k_disk"] = round(float(k_disk), 6)
        rep["k_intercept"] = round(float(c), 8)
        rep["k_fit"] = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in fit.items()}
    except Exception as e:                                   # noqa: BLE001 -- fall back to the star wings
        k_disk, c, fit = None, 0.0, {"error": f"{type(e).__name__}: {e}"}
        rep["k_disk"] = None
        rep["k_intercept"] = 0.0
        rep["k_fit"] = fit
    try:
        k_star, star_fit = LC.star_wing_k(lp_s[0], ir_s[0], base)
        rep["k_star"] = round(float(k_star), 6)
        rep["k_star_fit"] = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in star_fit.items()}
    except Exception as e:                                   # noqa: BLE001
        k_star, star_fit = None, {"error": f"{type(e).__name__}: {e}"}
        rep["k_star"] = None
        rep["k_star_fit"] = star_fit
    k = k_disk if k_disk is not None else k_star
    if k is None or not np.isfinite(k) or k <= 1e-6:
        return None, {**rep, "skipped": "could not fit the continuum (no bright stars or disk)"}
    k = float(np.clip(k, 1e-4, 5.0))
    rep["k"] = round(k, 6)
    ha = lp_s[0] - k * ir_s[0] - float(c)
    B = cv2.GaussianBlur(_band(ha), (0, 0), 1.2)
    snr = B / _local_sigma(B, star, valid)
    if sa is None or sb is None:
        return None, {**rep, "skipped": "the two half stacks are needed for the both-halves rule"}
    # each half is its own integration: it carries its own gain, so fit its own continuum k/c on the same bright pixels
    for name, arr in (("a", la_s), ("b", lb_s)):
        try:
            kh, ch, fith = LC.fit_k_intercept(arr[0], ir_s[0], bright)
            if name == "a":
                ka, ca = float(kh), float(ch)
            else:
                kb, cb = float(kh), float(ch)
            rep[f"k_half_{name}"] = round(float(kh), 6)
            rep[f"c_half_{name}"] = round(float(ch), 8)
            rep[f"k_half_{name}_fit"] = {k_: (round(v_, 6) if isinstance(v_, float) else v_) for k_, v_ in fith.items()}
        except Exception as e:                               # noqa: BLE001 -- use the full-stack fit
            if name == "a":
                ka, ca = k, float(c)
            else:
                kb, cb = k, float(c)
            rep[f"k_half_{name}_error"] = f"{type(e).__name__}: {e}"
    ka = k if ka is None else ka
    kb = k if kb is None else kb
    ha_a = la_s[0] - ka * ir_s[0] - float(ca)
    ha_b = lb_s[0] - kb * ir_s[0] - float(cb)
    ba, bb = _band(ha_a), _band(ha_b)
    sa_snr = cv2.GaussianBlur(ba, (0, 0), 1.2) / _local_sigma(ba, star, valid)
    sb_snr = cv2.GaussianBlur(bb, (0, 0), 1.2) / _local_sigma(bb, star, valid)
    det = (snr > SNR_DETECT) & valid
    n, lab = cv2.connectedComponents(det.astype(np.uint8), connectivity=8)

    def lab_max(v):
        m = np.full(n, -np.inf)
        np.maximum.at(m, lab[det], v[det])
        return m

    a_max, b_max, f_max = lab_max(sa_snr), lab_max(sb_snr), lab_max(snr)
    on_star = np.zeros(n, bool)
    on_star[np.unique(lab[det & star])] = True
    both = (a_max > SNR_HALF) & (b_max > SNR_HALF) & (f_max > SNR_FULL)
    keep = both & ~on_star
    keep[0] = False
    km = keep[lab] & det
    w = np.clip((snr - SNR_DETECT) / 1.5, 0, 1) * (cv2.dilate(km.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    lay = (np.clip(B, 0, None) * w).astype(np.float32)
    rep.update({
        "knots_found": int(n - 1), "kept": int(keep.sum()),
        "dropped_one_half": int((~both[1:]).sum()), "dropped_star": int((both & on_star)[1:].sum()),
        "knot_px": int(km.sum()),
        "split_half_corr": (round(float(np.corrcoef(sa_snr[km], sb_snr[km])[0, 1]), 3) if km.sum() > 10 else None),
        "layer_max": round(float(np.max(lay)), 8), "layer_sum": round(float(np.sum(lay)), 4),
        "star_hp_sigma": STAR_HP_SIGMA, "star_hp_ns": round(float(hp_ns), 10)})
    return lay, rep


# a photo's own knot edge softness when the node's Knot edge softness is "auto" (owner 2026-12-13 on M 33: "nebula knots
# are good on M33 but they still stick out like sore thumbs" -> sweep 1.2 / 3 / 6 / 10 px -> "I think feather 6 is good."
# / "swap it in review and then I will confirm it."); every other photo keeps the 1.2 px edge it always had
KNOT_FEATHER_BY_TARGET = {"m33": 6.0}


def _knot_gate(base: np.ndarray, supp: np.ndarray, sa: np.ndarray, sb: np.ndarray, log=print,
               wcs=None, tid: str = "") -> tuple[np.ndarray | None, dict]:
    """STAR_MASK "ew": aligned, PSF-matched LP minus k x IRCUT (k from star photometry); both-halves evidence; each blob
    kept only by its signed net-flux equivalent width and outside bright stars' reaches (see EW_MIN above)."""
    cv2 = _cv()
    import continuum_subtraction as CSN
    valid = _common_valid([base, supp, sa, sb], erode=41)
    if valid.mean() < 0.05:
        return None, {"skipped": "the supplement hardly overlaps the base"}
    H, W = base.shape[1:]
    ir = np.nan_to_num(base[0]).astype(np.float32)

    def hp(x):
        x = x.astype(np.float64)
        h = x - cv2.GaussianBlur(x, (0, 0), 4)
        return np.clip(h, 0, np.percentile(h, 99.9))
    win = cv2.createHanningWindow((W, H), cv2.CV_64F)
    lps, shifts = {}, {}
    for name, arr in (("full", supp), ("a", sa), ("b", sb)):
        r = np.nan_to_num(arr[0]).astype(np.float32)
        (dx, dy), resp = cv2.phaseCorrelate(hp(ir), hp(r), win)
        if resp > 0.3 and abs(dx) < 2 and abs(dy) < 2:
            r = cv2.warpAffine(r, np.float32([[1, 0, -dx], [0, 1, -dy]]), (W, H), flags=cv2.INTER_LANCZOS4,
                               borderMode=cv2.BORDER_REFLECT)
        shifts[name] = [round(float(dx), 3), round(float(dy), 3), round(float(resp), 3)]
        lps[name] = r
    ys, xs = CSN.find_stars(np.nan_to_num(base).mean(0), valid)    # the same stars Continuum subtraction measures
    F_ir, w_ir = CSN.photometry(ir, ys, xs)
    _, w_lp = CSN.photometry(lps["full"], ys, xs)
    s_ir, s_lp = CSN._robust(w_ir)[0], CSN._robust(w_lp)[0]
    blur = float(np.sqrt(max(s_ir ** 2 - s_lp ** 2, 0.0))) if np.isfinite(s_ir) and np.isfinite(s_lp) else 0.0
    if blur > 0.05:
        lps = {k_: cv2.GaussianBlur(v, (0, 0), blur) for k_, v in lps.items()}
    F_lp = CSN.photometry(lps["full"], ys, xs)[0]
    good = (F_ir > 0) & (F_lp > 0)
    if good.sum() < 30:
        return None, {"skipped": f"too few stars for the continuum ratio ({int(good.sum())})"}
    good &= F_ir > np.percentile(F_ir[good], 20)
    k = CSN._robust(F_lp[good] / F_ir[good])[0]
    if not (np.isfinite(k) and 0 < k < 1):
        return None, {"skipped": f"continuum ratio from stars is {k}"}
    ha = {k_: v - k * ir for k_, v in lps.items()}
    det, hp_ns = _star_mask(base, valid)                   # only so the noise tiles leave the stars out
    snr = {}
    for k_, v in ha.items():
        b = _band(v)
        bb = cv2.GaussianBlur(b, (0, 0), 1.2)
        snr[k_] = bb / _local_sigma(b, det, valid)
        if k_ == "full":
            B = bb
    ev = valid & (snr["full"] > SNR_FULL) & (snr["a"] > SNR_HALF) & (snr["b"] > SNR_HALF)
    n, lab, st, cen = cv2.connectedComponentsWithStats(ev.astype(np.uint8), connectivity=8)
    dd = np.hypot(*np.mgrid[-9:10, -9:10])
    A_, Ann = dd <= 3, (dd >= 6) & (dd <= 9)
    C = ir * k

    def net(img, x, y):
        xi, yi = int(round(x)), int(round(y))
        if not (9 <= xi < W - 9 and 9 <= yi < H - 9):
            return 0.0
        q = img[yi - 9:yi + 10, xi - 9:xi + 10]
        return float((q[A_] - np.median(q[Ann])).sum())
    pool = np.argwhere(valid)
    pick = pool[np.random.default_rng(3).choice(len(pool), min(3000, len(pool)), replace=False)]
    ns = np.array([net(ha["full"], x, y) for y, x in pick])
    nsig = 1.4826 * float(np.median(np.abs(ns - np.median(ns)))) + 1e-12
    zone = np.zeros((H, W), np.uint8)
    n_bright = 0
    if wcs is not None and HALO_MAG > 0:
        try:
            sys.path.insert(0, str(ROOT / "experiments" / "m31_colour"))
            import gaia_star_colour as GSC
            corners = wcs.pixel_to_world_values(np.array([0, W, 0, W]), np.array([0, 0, H, H]))
            s = GSC.load_field((min(corners[0]) - 0.1, max(corners[0]) + 0.1, min(corners[1]) - 0.1, max(corners[1]) + 0.1))
            px, py = wcs.world_to_pixel_values(s["ra"] * GSC.K % 360, s["dec"] * GSC.K)   # array rows = FITS rows
            mag = s["mag"] / 1000.0
            for x, y, m in zip(px, py, mag):
                if np.isfinite(x) and np.isfinite(y) and m < HALO_MAG and -50 < x < W + 50 and -50 < y < H + 50:
                    rad = float(np.clip(2.5 + 2.2 * (12.5 - m), 2.5, 40))
                    cv2.circle(zone, (int(round(x)), int(round(y))), int(round(HALO_REACH * rad)), 1, -1)
                    n_bright += 1
        except Exception as e:                               # noqa: BLE001 -- no catalogue: no halo zones
            log(f"  filter conditioner: knot gate without bright-star zones ({type(e).__name__}: {e})")
    in_zone = np.bincount(lab.ravel(), weights=zone.ravel().astype(np.float64), minlength=n) > 0
    from scipy import ndimage as _nd
    Lb = np.nan_to_num(base).mean(0)
    bright_cut = BRIGHT_X * float(np.percentile(Lb[valid], 99.9))
    on_core = np.asarray(_nd.maximum(Lb, lab, index=np.arange(n)), float) > bright_cut
    on_core[0] = False
    keep = np.zeros(n, bool)
    ews = np.zeros(n)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 2 or in_zone[i] or on_core[i]:
            continue
        ews[i] = net(ha["full"], *cen[i]) / max(net(C, *cen[i]), 3 * nsig)
        keep[i] = ews[i] > EW_MIN
    km = keep[lab] & (lab > 0)
    # owner 12-13 (M 33 knots "stick out like sore thumbs"): the layer's edge softness and the largest scale of hydrogen
    # light it carries are node settings; 1.2 / 16 reproduce every earlier render exactly (detection above keeps 16)
    st_ = settings()
    fs_ = str(st_.get("knot_feather") or "auto")
    feather = float(fs_) if fs_ != "auto" else float(KNOT_FEATHER_BY_TARGET.get(tid, 1.2))
    scale = float(st_.get("knot_scale") or 16)
    if scale != 16:
        B = cv2.GaussianBlur(_band(ha["full"], scale), (0, 0), 1.2)
    soft = np.clip(cv2.GaussianBlur(cv2.dilate(km.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32),
                                    (0, 0), feather) * 1.5, 0, 1)
    lay = (np.clip(B, 0, None) * soft).astype(np.float32)
    rep = {"star_mask": "ew", "knot_feather": feather, "knot_scale": scale, "ew_min": EW_MIN, "halo_mag": HALO_MAG, "halo_reach": HALO_REACH, "bright_stars_zoned": n_bright,
           "subpixel_shift": shifts, "star_width_px": {"ircut": round(float(s_ir), 3), "lp": round(float(s_lp), 3)},
           "psf_blur_lp": round(blur, 3), "k": round(float(k), 6), "k_stars": int(good.sum()),
           "valid_px": int(valid.sum()), "knots_found": int(n - 1), "kept": int(keep.sum()),
           "dropped_halo_zone": int(in_zone[1:].sum()), "bright_x": BRIGHT_X, "bright_cut": round(bright_cut, 6),
           "dropped_bright_core": int((on_core[1:] & ~in_zone[1:]).sum()),
           "dropped_ew": int(((~keep[1:]) & (~in_zone[1:]) & (~on_core[1:]) & (st[1:, cv2.CC_STAT_AREA] >= 2)).sum()),
           "knot_px": int(km.sum()),
           "split_half_corr": (round(float(np.corrcoef(snr["a"][km], snr["b"][km])[0, 1]), 3) if km.sum() > 10 else None),
           "layer_max": round(float(np.max(lay)), 8), "layer_sum": round(float(np.sum(lay)), 4),
           "star_hp_ns": round(float(hp_ns), 10)}
    log(f"  filter conditioner: knot gate (EW > {EW_MIN:g}, no knot inside {n_bright} bright stars' reach, "
        f"{int((on_core[1:] & ~in_zone[1:]).sum())} on saturated cores dropped): "
        f"{int(keep.sum())} knots of {n - 1} evidenced blobs, layer max {float(np.max(lay)):.3g} (LP moved {shifts['full'][0]:+.2f},{shifts['full'][1]:+.2f} px, "
        f"blurred {blur:.2f} px to the IRCUT star width; k {k:.4f} from {int(good.sum())} stars)")
    return lay, rep


SAVED_KNOTS = "knot_layer_HC.fits"            # the copy a render's work folder keeps, so a cached split carries it


def knot_layer_for(bgext: Path, tid: str, work: Path | None = None) -> Path | None:
    """This render's HC layer, ONLY when the knot gate (star_mask "ew") made it -- the knot pipe the hand-back and Star
    colour from Gaia read (owner 2026-12-13: StarNet puts ~100% of a knot's light in the star layer, where the star nodes
    cap its colour and Gaia greys it). Beside the render's own master first, then the target's. None unless the node's
    Star mask pin is "ew" NOW: a gate layer left by an earlier render never reaches a render that does not gate."""
    import pipelines as P
    # an HC layer is only ever LP conditioned into a galaxy, so its presence answers "LP supplement?" for auto
    t = P.TARGETS.get(tid)
    if star_mask_for(getattr(t, "preset", ""), "LP") != "ew":
        return None
    if work is not None and (Path(work) / SAVED_KNOTS).exists():
        return Path(work) / SAVED_KNOTS          # this render's own (a cached split re-runs the nodes after StarNet)
    for p in (Path(bgext).parent / tid / "output" / f"{tid}_master_cond_HC.fits",
              ROOT / "siril" / tid / "output" / f"{tid}_master_cond_HC.fits"):
        side = p.with_suffix(".json")
        if p.exists() and side.exists():
            try:
                return p if json.loads(side.read_text(encoding="utf-8")).get("star_mask") == "ew" else None
            except ValueError:
                return None
    return None


# ── IRCUT -> nebula: the broadband continuum ────────────────────────────────

def _flatten(rgb: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, dict]:
    """Subtract each channel's own smooth sky (a robust 2-D polynomial on its sky pixels, no zone).

    A low-order surface follows the light-pollution gradient and the frame's own vignetting but not a reflection
    nebula or dust lane: the robust fit down-weights positive residuals (light the sky does not have), so a broad
    reflection stays above the surface instead of being fitted away."""
    H, W = rgb.shape[1:]
    yy, xx = np.mgrid[0:H, 0:W]
    xn = ((xx - W / 2.0) / max(W / 2.0, 1.0)).astype(np.float32)
    yn = ((yy - H / 2.0) / max(H / 2.0, 1.0)).astype(np.float32)
    m = cov > 0.5
    flat = rgb.copy()
    rep: dict = {"flatten_model": "2-D polynomial (1,x,y,x^2,y^2,xy), robust sky mask",
                 "background_levels": [], "background_sky_px": [], "background_residual_sigma": []}
    for c in range(3):
        idx = np.flatnonzero(m.ravel())
        if idx.size > 200000:
            idx = idx[:: max(1, idx.size // 200000)]
        x = xn.ravel()[idx].astype(np.float64)
        y = yn.ravel()[idx].astype(np.float64)
        a = np.stack([np.ones_like(x), x, y, x * x, y * y, x * y], 1)
        b = rgb[c].ravel()[idx].astype(np.float64)
        w = np.ones_like(b)
        coef = np.zeros(6, np.float64)
        for _ in range(5):
            coef = np.linalg.lstsq(a * w[:, None], b * w, rcond=None)[0]
            res = b - a @ coef
            med = float(np.median(res))
            sig = 1.4826 * float(np.median(np.abs(res - med))) + 1e-12
            # asymmetric: a nebula/star only adds light, so positive residuals are down-weighted hard; the
            # negative side is symmetric noise (a 4-sigma guard only)
            w = np.where((res - med) < 2.0 * sig, 1.0, 0.03)
            w = np.where((res - med) < -4.0 * sig, 0.2, w)
        bg = (coef[0] + coef[1] * xn + coef[2] * yn + coef[3] * xn * xn +
              coef[4] * yn * yn + coef[5] * xn * yn).astype(np.float32)
        flat[c] = rgb[c] - bg
        res = (rgb[c] - bg)[m]
        rep["background_levels"].append(round(float(np.median(bg[m])), 8) if m.any() else 0.0)
        rep["background_sky_px"].append(int(idx.size))
        rep["background_residual_sigma"].append(
            round(float(1.4826 * np.median(np.abs(res - np.median(res)))), 8) if res.size else 0.0)
        rep.setdefault("background_coeff", []).append([round(float(x), 6) for x in coef])
    return flat.astype(np.float32), rep


def _same_grid_production(master: Path) -> Path | None:
    """The target's production master, when the render's own master has no plate solve but sits on the SAME pixel grid
    (stacks are pinned to the reference frame by name; measured 12-13 on M 31: shift 0.00 px, response 0.99-1.00).
    Checked here on a central crop every time, so a different framing never borrows a wrong solve."""
    import cv2
    tid = Path(master).stem.split("_master")[0]
    prod = ROOT / "siril" / tid / "output" / f"{tid}_master.fits"
    if not prod.exists() or Path(master).resolve() == prod.resolve():
        return None
    try:
        fits = _fits()
        if not fits.getheader(str(prod)).get("CTYPE1"):
            return None
        a = np.nan_to_num(np.asarray(fits.getdata(str(prod)), np.float32))
        b = np.nan_to_num(np.asarray(fits.getdata(str(master)), np.float32))
        a, b = (x.mean(0) if x.ndim == 3 else x for x in (a, b))
        if a.shape != b.shape:
            return None
        H, W = a.shape
        y0, x0, s = H // 2 - 450, W // 2 - 450, 900
        hp = [x[y0:y0 + s, x0:x0 + s] - cv2.GaussianBlur(x[y0:y0 + s, x0:x0 + s], (0, 0), 6) for x in (a, b)]
        hp = [np.clip(x, -5 * x.std(), 5 * x.std()).astype(np.float32) for x in hp]
        (dx, dy), resp = cv2.phaseCorrelate(hp[0], hp[1], cv2.createHanningWindow((s, s), cv2.CV_32F))
        return prod if (resp > 0.3 and abs(dx) < 0.5 and abs(dy) < 0.5) else None
    except Exception:                                        # noqa: BLE001 -- no proof of the same grid: no borrowed solve
        return None


def _wcs_for(*paths: Path):
    from astropy.wcs import WCS
    fits = _fits()
    for p in paths:
        if p is None:
            continue
        try:
            h = fits.getheader(str(p))
            if not h.get("CTYPE1"):
                continue
            w = WCS(h).celestial
            if w.has_celestial:
                return w
        except Exception:                                    # noqa: BLE001
            continue
    return None


def _try_spcc(supp_path: Path | None, base_path: Path | None, tid: str, log=print) -> tuple[np.ndarray | None, dict]:
    """Run Siril's offline SPCC (UV/IR Block) on a copy of the supplement.  None when it cannot run."""
    if supp_path is None or base_path is None:
        return None, {"method": "none", "why": "no file paths"}
    try:
        cat = Path.home() / ".local/share/siril/gaia_photometric.dat"
        if not (cat / "tiles.complete").exists():
            return None, {"method": "none", "why": "the offline Gaia catalogue is not complete"}
        import pipelines as P
        siril = Path(P.SIRIL_CLI)
        if not siril.exists():
            return None, {"method": "none", "why": "Siril CLI not installed"}
        fits = _fits()
        h = fits.getheader(str(supp_path))
        if not h.get("CTYPE1"):
            return None, {"method": "none", "why": "the supplement has no WCS for SPCC"}
        import osc_sensor as OS
        sensor, why = OS.for_frame(Path(base_path), ROOT / "siril" / tid / "subs")
        work = ROOT / "experiments" / "filter_conditioner" / "work"
        work.mkdir(parents=True, exist_ok=True)
        td = work / f"spcc_{os.getpid()}_{int(time.time() * 1000)}"   # mkdtemp's ACL is refused by the sandbox
        td.mkdir(parents=True, exist_ok=True)
        try:
            src = td / "supp.fits"
            shutil.copy2(supp_path, src)
            ssf = td / "spcc.ssf"
            ssf.write_text("requires 1.4.0\nsetext fits\n"
                           f'cd "{td.resolve().as_posix()}"\n'
                           "load supp\n"
                           "spcc_list oscsensor\n"
                           "spcc_list oscfilter\n"
                           f'spcc "-oscsensor={sensor}" "-oscfilter=UV/IR Block"\n'
                           "save cal\n", encoding="utf-8", newline="\n")
            r = subprocess.run([str(siril), "-s", str(ssf)], capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=900)
            out = next((p for p in (td / "cal.fits", td / "cal.fit") if p.exists()), None)
            if r.returncode != 0 or out is None:
                tail = (r.stdout + r.stderr).strip().splitlines()[-3:]
                return None, {"method": "siril-spcc", "why": f"Siril SPCC refused (rc {r.returncode})",
                              "log_tail": tail}
            a, _ = _read_rgb(out)
            return a, {"method": "siril-spcc", "filter": "UV/IR Block", "sensor": sensor,
                       "sensor_from": why}
        finally:
            shutil.rmtree(td, ignore_errors=True)
    except subprocess.TimeoutExpired:
        return None, {"method": "siril-spcc", "why": "Siril SPCC timed out"}
    except Exception as e:                                   # noqa: BLE001 -- fall back to the Gaia fit
        return None, {"method": "siril-spcc", "why": f"{type(e).__name__}: {e}"}


def _gaia_matrix(supp: np.ndarray, wcs, cache_dir: Path | None, log=print) -> tuple[np.ndarray | None, dict]:
    """Fit a 3x3 colour matrix from the observed star chromaticities to Gaia DR3 true colours."""
    if wcs is None:
        return None, {"method": "gaia", "why": "no WCS"}
    try:
        sys.path.insert(0, str(ROOT / "experiments" / "m31_colour"))
        import gaia_star_colour as G
        H, W = supp.shape[1:]
        cx = wcs.pixel_to_world_values(np.array([0, W - 1, 0, W - 1]), np.array([0, 0, H - 1, H - 1]))
        box = (float(np.min(cx[0])) - 0.1, float(np.max(cx[0])) + 0.1,
               float(np.min(cx[1])) - 0.1, float(np.max(cx[1])) + 0.1)
        cache = (cache_dir or Path(tempfile.gettempdir()) / "astip_filter_conditioner")
        cache.mkdir(parents=True, exist_ok=True)
        key = hashlib.sha1(json.dumps([round(v, 3) for v in box]).encode()).hexdigest()[:16]
        cf = cache / f"gaia_{key}.npy"
        s = np.load(cf) if cf.exists() else G.load_field(box)
        if not cf.exists():
            np.save(cf, s)
        px, py = wcs.world_to_pixel_values(s["ra"] * G.K % 360, s["dec"] * G.K)
        # FITS arrays are already bottom-up: no row flip here (the JPEG scripts flip their top-down images)
        flux = s["flux"].view(np.float16).astype(np.float64)
        ok = (px >= 0) & (px < W) & (py >= 0) & (py < H) & np.all(np.isfinite(flux), 1)
        s, px, py, flux = s[ok], px[ok], py[ok], flux[ok]
        if len(px) < 8:
            return None, {"method": "gaia", "why": f"only {len(px)} Gaia stars on the frame"}
        exp = G.spectrum_rgb(flux)
        exp = np.clip(exp, 1e-6, None)
        exp = exp / exp.sum(1, keepdims=True)
        mag = s["mag"] / 1000.0
        L = supp.mean(0)
        v = L[np.isfinite(L)]
        noise = 1.4826 * float(np.median(np.abs(v - np.median(v)))) + 1e-12 if v.size else 1e-12
        obs, tgt, used = [], [], []
        for i in np.argsort(mag)[:120]:
            x, y = int(round(px[i])), int(round(py[i]))
            if not (6 <= x < W - 6 and 6 <= y < H - 6):
                continue
            win = L[y - 4:y + 5, x - 4:x + 5]
            dy, dx = np.unravel_index(int(np.argmax(win)), win.shape)
            yy, xx = y - 4 + dy, x - 4 + dx
            peak = float(L[yy, xx])
            if not (peak > 20 * noise and peak < 0.95):
                continue
            patch = supp[:, yy - 2:yy + 3, xx - 2:xx + 3].reshape(3, -1)
            med = np.median(patch, 1)
            if not np.isfinite(med).all() or med.sum() <= 1e-8:
                continue
            obs.append(med / med.sum())
            tgt.append(exp[i])
            used.append(float(mag[i]))
        if len(obs) < 8:
            return None, {"method": "gaia", "why": f"only {len(obs)} usable Gaia stars"}
        A = np.asarray(obs, np.float64)
        E = np.asarray(tgt, np.float64)
        lam = 1e-3 * float(np.trace(A.T @ A)) / 3.0 + 1e-9
        M = np.empty((3, 3), np.float64)
        for c in range(3):
            M[c] = np.linalg.solve(A.T @ A + lam * np.eye(3), A.T @ E[:, c])
        # a colour matrix is a white balance: a grey star must stay grey, so each row sums to one
        M = M / np.maximum(M.sum(1, keepdims=True), 1e-9)
        pred = A @ M.T
        pred = pred / np.maximum(pred.sum(1, keepdims=True), 1e-12)
        err0 = float(np.median(np.linalg.norm(A - E, axis=1)))
        err1 = float(np.median(np.linalg.norm(pred - E, axis=1)))
        method = "gaia-3x3"
        if not np.isfinite(M).all() or err1 > err0 * 1.05:
            ratio = np.median(E / np.maximum(A, 1e-12), 0)
            ratio = ratio / max(float(np.prod(ratio)) ** (1 / 3), 1e-9)
            M = np.diag(ratio)
            pred = A @ M.T
            pred = pred / np.maximum(pred.sum(1, keepdims=True), 1e-12)
            err1 = float(np.median(np.linalg.norm(pred - E, axis=1)))
            method = "gaia-diagonal"
            if err1 > err0 * 1.05:
                return None, {"method": "gaia", "why": "the Gaia fit did not improve the star colours",
                              "error_before": round(err0, 4), "error_after": round(err1, 4)}
        return M, {"method": method, "stars": len(obs), "mag_range": [round(min(used), 2), round(max(used), 2)],
                   "chromaticity_error_before": round(err0, 4), "chromaticity_error_after": round(err1, 4),
                   "matrix": [[round(float(x), 6) for x in row] for row in M]}
    except Exception as e:                                   # noqa: BLE001
        return None, {"method": "gaia", "why": f"{type(e).__name__}: {e}"}


def _calibrate(supp: np.ndarray, supp_path: Path | None, base_path: Path | None, tid: str,
               valid: np.ndarray, log=print) -> tuple[np.ndarray, np.ndarray | None, dict]:
    """SPCC first (the brief's offline path), then the Gaia star-colour fit, else the data as it is."""
    spcc, spcc_rep = _try_spcc(supp_path, base_path, tid, log)
    if spcc is not None and spcc.shape == supp.shape:
        return spcc, None, spcc_rep
    wcs = _wcs_for(supp_path, base_path)
    M, rep = _gaia_matrix(supp, wcs, None, log)
    rep = {**rep, "spcc": spcc_rep}
    if M is None:
        return supp, None, {**rep, "method": "none"}
    cal = np.einsum("ij,jhw->ihw", M, supp).astype(np.float32)
    neg = float((cal < 0).mean())
    cal = np.clip(np.nan_to_num(cal, nan=0.0, posinf=0.0, neginf=0.0), 0, None)
    rep["clipped_negative_frac"] = round(neg, 5)
    return cal, M, rep


def _level_k(base: np.ndarray, flat: np.ndarray, cov: np.ndarray, supp_for_stars: np.ndarray,
             log=print) -> tuple[np.ndarray, dict]:
    """LP = k*IRCUT per channel on the continuum.  Star wings first (a nebula has no galaxy disk), disk fit next."""
    sys.path.insert(0, str(ROOT / "experiments" / "galaxy_fork" / "lp"))
    import lp_common as LC
    ir_l = flat.mean(0)
    star, _ = _star_mask(supp_for_stars, cov > 0.5)
    vals = ir_l[cov > 0.5]
    if vals.size < 500:
        raise ValueError("too few continuum pixels for the level fit")
    p80, p995 = np.percentile(vals, [80.0, 99.5])
    bright = (cov > 0.5) & ~star & (ir_l > p80) & (ir_l < p995)
    k = np.ones(3, np.float32)
    rep: dict = {"bright_px": int(bright.sum()), "channels": {}}
    for c in range(3):
        row: dict = {}
        try:
            kd, cd, sd = LC.fit_k_intercept(base[c], flat[c], bright)
            row.update(disk_k=round(float(kd), 6), disk_c=round(float(cd), 8),
                       disk_sigma=round(float(sd.get("res_sigma", 0.0)), 8), disk_n=int(sd.get("n", 0)))
        except Exception as e:                               # noqa: BLE001
            kd, row["disk_error"] = None, f"{type(e).__name__}: {e}"
        try:
            ks, ss = LC.star_wing_k(base[c], flat[c], supp_for_stars)
            row.update(star_k=round(float(ks), 6),
                       star_p10=round(float(ss.get("p10", ks)), 6), star_p90=round(float(ss.get("p90", ks)), 6),
                       star_n=int(ss.get("n_stars", 0)))
        except Exception as e:                               # noqa: BLE001
            ks, row["star_error"] = None, f"{type(e).__name__}: {e}"
        use = ks if ks is not None else kd
        if use is None or not np.isfinite(use) or use <= 0:
            use = 1.0
            row["fallback"] = "no fit: k = 1"
        k[c] = float(np.clip(use, 0.01, 10.0))
        row["used_k"] = round(float(k[c]), 6)
        rep["channels"][["R", "G", "B"][c]] = row
    return k.astype(np.float32), rep


def condition_f(base: np.ndarray, supp: np.ndarray, sa: np.ndarray | None, sb: np.ndarray | None,
                supp_path: Path | None = None, base_path: Path | None = None, tid: str = "",
                log=print) -> tuple[np.ndarray | None, dict]:
    """F: the calibrated, flattened, level-matched broadband continuum, weighted by IRCUT coverage."""
    H, W = base.shape[1:]
    cov = _coverage(supp)
    valid = _common_valid([base, supp], erode=41)
    if cov.mean() < 0.01:
        return None, {"skipped": "the IRCUT supplement has almost no data"}
    cal, matrix, calrep = _calibrate(supp, supp_path, base_path, tid, valid, log)
    if cal.shape != supp.shape:
        return None, {"skipped": f"the calibrated supplement changed shape ({cal.shape} vs {supp.shape})"}
    flat, bgrep = _flatten(cal, cov)
    k, krep = _level_k(base, cal, cov, supp, log)
    F = (flat * k[:, None, None] * cov[None]).astype(np.float32)
    rep: dict = {"calibration": calrep, **bgrep, "level": krep,
                 "k_R": round(float(k[0]), 6), "k_G": round(float(k[1]), 6), "k_B": round(float(k[2]), 6),
                 "coverage_px": int((cov > 0.5).sum()), "coverage_frac": round(float((cov > 0.5).mean()), 4),
                 "valid_frac": round(float(valid.mean()), 4),
                 "layer_min": round(float(np.min(F)), 8), "layer_max": round(float(np.max(F)), 8),
                 "layer_median": round(float(np.median(F[:, cov > 0.5])), 8)}
    # QA: the two IRCUT halves, with the same calibration/level, where both cover
    if sa is not None and sb is not None and matrix is not None:
        try:
            ca = np.einsum("ij,jhw->ihw", matrix, sa).astype(np.float32)
            cb = np.einsum("ij,jhw->ihw", matrix, sb).astype(np.float32)
            va, vb = _coverage(sa), _coverage(sb)
            fa, _ = _flatten(ca, va)
            fb, _ = _flatten(cb, vb)
            Fa, Fb = fa * k[:, None, None] * va, fb * k[:, None, None] * vb
            m = (va > 0.5) & (vb > 0.5) & (cov > 0.5)
            m = _cv().erode(m.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
            rep["split_half_corr"] = (round(float(np.corrcoef(Fa[0][m], Fb[0][m])[0, 1]), 3)
                                      if m.sum() > 1000 else None)
            rep["split_half_px"] = int(m.sum())
        except Exception as e:                               # noqa: BLE001 -- QA only
            rep["split_half_corr"] = None
            rep["split_half_error"] = f"{type(e).__name__}: {e}"
    else:
        rep["split_half_corr"] = None
        rep["split_half_note"] = "no matrix calibration (SPCC) or no halves"
    return F, rep


# ── Ha / OIII / SII mono: flatten + normalise to the base ───────────────────

def condition_mono(base: np.ndarray, layer: np.ndarray, typ: str, log=print) -> tuple[np.ndarray | None, dict]:
    """HC/OC/SC from a mono stack: background-flattened and scaled to the base's own continuum (star wings)."""
    if layer.ndim != 2:
        layer = layer[0]
    cov = _coverage(layer)
    if cov.mean() < 0.01:
        return None, {"skipped": "the mono layer has almost no data"}
    lay3 = np.stack([layer] * 3)
    flat3, bgrep = _flatten(lay3, cov)
    base3, _ = _flatten(base, cov)
    flat = flat3[0]
    ch = 1 if typ == "OC" else 0
    bf = base3[ch]
    m = cov > 0.5
    sys.path.insert(0, str(ROOT / "experiments" / "galaxy_fork" / "lp"))
    import lp_common as LC
    gain, fit = None, {}
    try:
        gain, fit = LC.star_wing_k(bf, flat, lay3)
        fit = {"method": "star-wing", **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in fit.items()}}
    except Exception as e:                                   # noqa: BLE001 -- fall back to the bright pixels
        fit["star_error"] = f"{type(e).__name__}: {e}"
        try:
            bright = m & (flat > np.percentile(flat[m], 90))
            gain, c, st = LC.fit_k_intercept(bf, flat, bright)
            fit.update({"method": "bright-pixels", "intercept": round(float(c), 8),
                        **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in st.items()}})
        except Exception as e2:                              # noqa: BLE001
            fit["bright_error"] = f"{type(e2).__name__}: {e2}"
    if gain is None or not np.isfinite(gain) or abs(gain) < 1e-6:
        lo, hi = np.percentile(flat[m], [99.0, 99.9])
        blo, bhi = np.percentile(bf[m], [99.0, 99.9])
        gain = float((bhi - blo) / max(hi - lo, 1e-9)) if bhi > blo and hi > lo else 1.0
        fit["method"] = "percentile-fallback"
    gain = float(np.clip(gain, 0.02, 50.0))
    out = (flat * gain * cov).astype(np.float32)
    lo, hi = np.percentile(flat[m], [50.0, 99.9])
    blo, bhi = np.percentile(bf[m], [50.0, 99.9])
    rep = {"type": typ, "channel": ["R", "G", "B"][ch], **bgrep, "gain": round(gain, 6), "gain_fit": fit,
           "layer_p50": round(float(lo), 8), "layer_p999": round(float(hi), 8),
           "base_p50": round(float(blo), 8), "base_p999": round(float(bhi), 8),
           "coverage_frac": round(float(m.mean()), 4), "layer_max": round(float(np.max(out)), 8)}
    return out, rep


def condition_tap(base: np.ndarray, layer: np.ndarray, typ: str, log=print) -> tuple[np.ndarray | None, dict]:
    """A DUAL-BAND TAP (HC / OC) as the conditioner's mono layer.

    A tap is already a LINEAR line-light map in the base master's own units, with its sky removed by
    line_bend.  It is NOT a separate mono stack: it must not be scaled to the base's continuum (the
    star-wing gain would multiply it ~50x and paint the stars and frame edge).  Flatten it, keep its
    scale, and let Filter combine's ratio do the mixing.
    """
    if layer.ndim != 2:
        layer = layer[0]
    cov = _coverage(layer)
    if cov.mean() < 0.01:
        return None, {"skipped": "the tap layer has almost no data"}
    flat3, bgrep = _flatten(np.stack([layer] * 3), cov)
    flat = flat3[0]
    out = (flat * cov).astype(np.float32)
    m = cov > 0.5
    rep = {"type": typ, "channel": "tap", "mode": "tap-mono", **bgrep, "gain": 1.0,
           "gain_fit": {"method": "none (the tap is already in the base's linear units)"},
           "layer_p50": round(float(np.percentile(flat[m], 50)), 8) if m.any() else 0.0,
           "layer_p999": round(float(np.percentile(flat[m], 99.9)), 8) if m.any() else 0.0,
           "coverage_frac": round(float(m.mean()), 4), "layer_max": round(float(np.max(out)), 8)}
    return out, rep


# ── node plumbing ───────────────────────────────────────────────────────────

def active(master: Path):
    """(target, actual supplement filter, paths, into, declared filter, layer type) or None."""
    import filter_split as FS
    import pipelines as P
    m = Path(master)
    t = P.TARGETS.get(m.parent.parent.name)
    if t is None or not FS.node_on(t.preset, NODE) or settings()["mode"] == "off":
        return None
    got = FS.available(m)
    if not got:
        return None
    supp, paths = got
    st = settings()
    into = st["into"] if st["into"] in ("galaxy", "nebula") else CLASS_ALIAS.get(t.preset, "galaxy")
    filt = st["filter"] if st["filter"] not in ("auto", "", None) else supp
    return t, supp, paths, into, filt, layer_type(into, filt)


def _signature(master: Path, paths: dict[str, Path], into: str, filt: str, typ: str) -> str:
    return json.dumps({"v": VERSION, "master": Path(master).stat().st_mtime,
                       **{k: p.stat().st_mtime for k, p in paths.items()},
                       "into": into, "filter": filt, "type": typ,
                       "rule": [SNR_DETECT, SNR_HALF, SNR_FULL], "tile": TILE,
                       **({"star_mask": STAR_MASK} if STAR_MASK != "detect" else {})}, sort_keys=True)


def _prepare(master: Path, log=print) -> Path | None:
    """Write (or reuse) the conditioner layer beside `master`; return its path, or None when it does not apply."""
    master = Path(master)
    _apply_evidence()
    try:
        act = active(master)
    except Exception as e:                                   # noqa: BLE001 -- this node never stops a run
        log(f"  filter conditioner: not read ({type(e).__name__}: {e})")
        return None
    if not act:
        return None
    t, supp, paths, into, filt, typ = act
    global STAR_MASK
    STAR_MASK = star_mask_for(getattr(t, "preset", ""), supp)    # auto: the knot gate for a galaxy with an LP supplement
    if typ is None:
        log(f"  filter conditioner: {filt} into {into} has no mode (the supplementary {supp} stack is not used)")
        return None
    out = layer_path(master, typ)
    side = out.with_suffix(".json")
    sig = _signature(master, paths, into, filt, typ)
    if out.exists() and side.exists():
        try:
            if json.loads(side.read_text(encoding="utf-8")).get("sig") == sig:
                log(f"  filter conditioner: {filt} -> {into} {typ} (unchanged) -> {out.name}")
                return out
        except ValueError:
            pass
    t0 = time.time()
    try:
        base, hdr = _read_rgb(master)
        supp_img, _ = _read_rgb(paths["full"])
        sa, sb = _read_rgb(paths["a"])[0], _read_rgb(paths["b"])[0]
        if supp_img.shape != base.shape or sa.shape != base.shape or sb.shape != base.shape:
            log(f"  filter conditioner: the {supp} stacks are {supp_img.shape}, the base {base.shape}: "
                "not on one grid; no layer")
            return None
        if typ == "HC":
            lay, rep = condition_hc(base, supp_img, sa, sb, log=log,
                                    wcs=_wcs_for(master, paths["full"], _same_grid_production(master))
                                    if STAR_MASK in ("gaia", "ew") else None, tid=t.id)
        elif typ == "F":
            lay, rep = condition_f(base, supp_img, sa, sb, supp_path=paths["full"],
                                   base_path=master, tid=t.id, log=log)
        else:
            lay, rep = condition_mono(base, supp_img[0], typ, log=log)
        if lay is None:
            log(f"  filter conditioner: {filt} -> {into} {typ}: {rep.get('skipped', 'no layer')}")
            return None
        fits = _fits()
        hdr = hdr.copy()
        if lay.ndim == 2:                                    # HC/OC/SC are single-plane: no stale NAXIS3 from the base
            for k in list(hdr.keys()):
                if str(k).startswith("NAXIS"):
                    del hdr[k]
        hdr["FCOND"] = (f"{filt}->{into}", "Filter conditioner: layer type")
        hdr["FCONDTYP"] = (typ, "Filter conditioner: outgoing channel")
        hdr["FCONDVER"] = (VERSION, "Filter conditioner algorithm version")
        fits.writeto(out, lay.astype(np.float32), hdr, overwrite=True)
        rep.update(sig=sig, version=VERSION, node=NODE, type=typ, into=into, filter=filt,
                   actual_supplement=supp, target=t.id, base=master.name,
                   supplement={k: p.name for k, p in paths.items()},
                   seconds=round(time.time() - t0, 1))
        side.write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        extra = (f", {rep.get('kept')} knots kept of {rep.get('knots_found')}" if typ == "HC" else
                 f", coverage {rep.get('coverage_frac')}, k {rep.get('k_R')}/{rep.get('k_G')}/{rep.get('k_B')}"
                 if typ == "F" else f", gain {rep.get('gain')}")
        log(f"  filter conditioner: {filt} -> {into} {typ}{extra} -> {out.name}")
        return out
    except Exception as e:                                   # noqa: BLE001 -- a conditioner never stops a run
        log(f"  filter conditioner: not written ({type(e).__name__}: {e}); the base master as it is")
        return None


def prepare(master: Path, log=print) -> Path | None:
    """The node's entry point, with its ACTUAL stamp for the node trace (owner 2026-12-10).

    It is reached whenever the chosen pipeline has the node on; running out of something to do
    (no supplementary stack, fewer than MIN_SUPP second-filter subs, no layer for this pair)
    still stamps, as ``skipped: <reason>``."""
    master = Path(master)
    out = _prepare(master, log=log)
    try:
        import node_trace as NT
        if out is not None:
            NT.stamp_if(NODE, "ran", f"conditioned layer {Path(out).name}")
        else:
            try:
                act = active(master)
                why = ("no supplementary stack (single filter, or fewer than the minimum second-filter subs)"
                       if act is None else "the supplementary stack has no usable layer for this pair")
            except Exception:                                  # noqa: BLE001
                why = "no supplementary stack / conditioner not applicable"
            NT.stamp_if(NODE, "skipped", why)
    except Exception:                                          # noqa: BLE001 -- a stamp never stops a render
        pass
    return out


if __name__ == "__main__":
    print(prepare(Path(sys.argv[1])))
