#!/usr/bin/env python3
"""Sky-only background extraction (owner 2026-11-28): "I just want DBE to remove sky glow
and ignore the higher frequency content. AKA I don't want any of the dots and nebula in the
DBE extraction" -- and no focus region.

No AI model and no catalogue zone. From the linear master itself:
  1. samples: a grid of boxes (~1/40 of the frame's long side); each box's sky value is the
     median of its star-free pixels (the box after a 5 px median filter, its lower 60%);
  2. a smooth surface: a 2D cosine series up to WAVES waves across the frame per axis, plus
     edge-tilt terms (glow still rising at an edge), fitted to the samples by least squares;
  3. rejection by VALUE, not region: samples standing more than K sigma above the surface
     (nebula, galaxy, a bright star's halo) are dropped and the surface refitted, until
     none move; empty borders never count.
The surface is subtracted with its median added back (the sky level is kept), so the model
can hold only slow sky glow: no stars, no nebula detail, no edge of any region.

    python pipeline/sky_background.py <master.fits> <out.fits> [--model model.png]
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import warnings

import numpy as np
from astropy.io import fits

COVER_TERMS = "auto"  # alt-az rotation triangles (owner 12-04). "auto": the global coverage terms in fit(), kept per
                      # photo only when cover_gate's sensors say they help; True forces them; False = none.
                      # "gauss" / "auto-gauss": the Gaussian streak model (streak_model, from the coverage heatmap),
                      # forced / gated -- HELD BACK: the owner judged M 8 and the Helix "slightly worse" with it (12-04,
                      # experiments/last_picks/*_confirmed_vs_gauss.jpg); "we will test later".
                      # Album survey 12-04 (experiments/coverage_dbe_survey, 23 photos with triangles):
                      #   global terms   step better 9 / worse 10, ripple worse 7, subject light taken 3 (Helix 1.52
                      #                  of 2.68 sigma), triangle nebula taken 6, blew up on tiny triangles
                      #   Gaussian       step better 13 / worse 1, ripple worse 0, subject light taken 0, triangle
                      #                  nebula taken 3 (NGC 7000 11%, M 31 6%, NGC 6871 6%); median |step| 0.35 -> 0.22
                      # Tried and dropped: global terms in the coverage shortfall (identical) and one curve fitted on
                      # the triangles' residual (the triangles' offsets differ in sign; one curve cannot fit them).
COVER_MIN_PCT = 0.5     # "auto": below this share of the frame under-covered (< 85%), no correction
COVER_GUARD = 0.0   # 0 = off; else sample boxes need >= this share of full coverage (owner 12-03, alt-az)
LOCAL_BOXES = -1   # -1 = the photo's own (pipelines.DBE_LOCAL_BOXES_TARGETS), else the class; > 0: the LOCAL sky (fit_local) with this many boxes along the long side, any class (run flag
                   # --bgext-local). 0 = as the class chooses. 2026-12-14, owner "6 deny items that I want you to
                   # figure out": IC 1712's stray-light strip 4.1 -> 0.6x the box noise and NGC 869's cloud 1.9 -> 0.9x at
                   # 160, bright objects' flux 1.00x (experiments/deny_round/bg_models.py). For small subjects only: a
                   # nebula or a big galaxy would be taken for sky.
WAVES = 1.5        # up to one and a half waves across the frame per axis (k <= 3)
K = 2.0            # one-sided rejection: samples > K sigma above the surface are not sky
BOXES = 40         # boxes along the long side
SEGMENTS = 8       # remove_row_bands reads each row in this many stretches and keeps the band they agree on


def _terms(y: np.ndarray, x: np.ndarray, kmax: int) -> np.ndarray:
    """The surface's terms at points (y, x as 0..1 fractions): a 2D cosine series up to kmax half-waves,
    plus EDGE TILT terms (u, v, u^2, v^2, uv, u^3, v^3 on -1..1). A cosine series is flat at the frame's
    edges by construction, so horizon glow still rising toward an edge was left standing there: M 56
    (2026-11-28, owner: "Is something artificial making the bottom of the image slightly brighter?")
    kept +6.7 sigma in its bottom 3% and -2.9 at the top; with the tilt terms every band is within 0.4."""
    cos = [np.cos(np.pi * a * y) * np.cos(np.pi * b * x) for a in range(kmax + 1) for b in range(kmax + 1)]
    u, v = 2 * y - 1, 2 * x - 1
    return np.stack(cos + [u, v, u * u, v * v, u * v, u ** 3, v ** 3], -1)


def _basis(h: int, w: int, kmax: int) -> np.ndarray:
    y = ((np.arange(h) + 0.5) / h)[:, None] * np.ones((1, w))
    x = ((np.arange(w) + 0.5) / w)[None, :] * np.ones((h, 1))
    return _terms(y, x, kmax)


def samples(img: np.ndarray, boxes: int = BOXES) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(box centre y, x as fractions, per-channel sky value, valid) for a C x H x W frame."""
    C, H, W = img.shape
    b = max(8, max(H, W) // boxes)
    ny, nx = H // b, W // b
    lum = img.mean(axis=0)
    # THE FRAME'S OWN PIXELS ONLY (owner 2026-12-02, the alt-az white streaks: "any white streaks on the
    # side is that ALT AZ error with the side brightness"). A registered frame turned by the alt-az field
    # has an empty (0) wedge outside it; a box up to 20% empty was sampled WITH its zeros, and they always
    # fall in the "darkest 60%", so every edge box read low and the sky fit sagged along the frame's edge:
    # +0.45 x pixel noise in a 10-100 px strip at 37 deg (real IC 434 subs, 0 at 0 deg). The same sign in
    # every frame, so no stack averages it out, and only frame edges reach the stack's border: the arcs.
    # The 2-px interpolated rim (dimmed by the zeros beside it) is left out too.
    px = cv2.erode((lum != 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    med = cv2.medianBlur(lum.astype(np.float32), 5)
    ys, xs, vals, ok = [], [], [], []
    for i in range(ny):
        for j in range(nx):
            sl = np.s_[i * b:(i + 1) * b, j * b:(j + 1) * b]
            m = med[sl]
            v = px[sl]
            if v.mean() < 0.8:                                     # empty (drizzle/rotation) border
                ys.append((i + 0.5) * b / H); xs.append((j + 0.5) * b / W)
                vals.append([0.0] * C); ok.append(False)
                continue
            keep = v & (m <= np.percentile(m[v], 60))              # star-free part of the box's own pixels
            ys.append((i + 0.5) * b / H); xs.append((j + 0.5) * b / W)
            vals.append([float(np.median(img[c][sl][keep])) for c in range(C)]); ok.append(True)
    return np.array(ys), np.array(xs), np.array(vals), np.array(ok)


EDGE_GLOW_MIN = 0.006     # an edge glow covers at least this fraction of the sky boxes


def _edge_glow(rej: np.ndarray) -> np.ndarray:
    """Rejected boxes (ny x nx) that are a broad glow coming in from the frame's edge: a connected
    group touching the border, at least EDGE_GLOW_MIN of the boxes, and NOT reaching the frame's middle
    (where the subject is). Owner 2026-11-29: "artificial blue glow in the lower left corner" (M 81):
    the fit rejected the glow's boxes as subject (too bright), so nothing ever took it out."""
    ny, nx = rej.shape
    n, lab = cv2.connectedComponents(rej.astype(np.uint8), connectivity=4)
    mid = np.zeros_like(rej)
    mid[int(ny * 0.3):int(np.ceil(ny * 0.7)), int(nx * 0.3):int(np.ceil(nx * 0.7))] = True
    border = np.zeros_like(rej)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    glow = np.zeros_like(rej)
    for c in range(1, n):
        m = lab == c
        if m.sum() >= max(3, EDGE_GLOW_MIN * rej.size) and (m & border).any() and not (m & mid).any():
            glow |= m
    return glow


def fit(img: np.ndarray, waves: float = WAVES, k: float = K, edge_glow: bool = False,
        cover: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
    """The smooth sky surface (C x H x W) and what the fit did. edge_glow (galaxies): a broad glow
    coming in from an edge is sky too -- its boxes are taken as sky samples, and since a smooth surface
    cannot bend into a corner, their own residual is added to the model there, eased out over ~2 boxes
    (as a DBE sample placed on the glow would)."""
    C, H, W = img.shape
    kmax = int(round(2 * waves))
    ys, xs, vals, ok = samples(img)
    if cover is not None and COVER_GUARD > 0:
        # owner 2026-12-03 ("DBE causes [the alt-az streaks] to be bigger"): the under-covered frame edges
        # carry a sharp coverage step a smooth surface cannot follow; fitted, it spreads into a wide band.
        # Their boxes are not sky samples (DBE's own sample choice), so the surface never chases the step.
        cy = np.clip((ys * cover.shape[0]).astype(int), 0, cover.shape[0] - 1)
        cx = np.clip((xs * cover.shape[1]).astype(int), 0, cover.shape[1] - 1)
        full = float(np.percentile(cover, 95))
        good = cover[cy, cx] >= COVER_GUARD * full
        print(f"  coverage guard: {int((ok & ~good).sum())} of {int(ok.sum())} sample boxes on under-covered "
              f"edges (< {COVER_GUARD:g} of full coverage) left out", flush=True)
        ok = ok & good
    A = _terms(ys, xs, kmax)
    nb = A.shape[1]
    cterm = cover is not None and COVER_TERMS is True
    if cterm:
        # owner 2026-12-04 ("the DBE takes away the nebula and increases the ALT AZ border errors"): the coverage map
        # (how many frames cover each spot, from the registration record) joins the fit as two terms, so the border
        # step is fitted in its own sharp shape and taken out exactly, instead of a smooth surface smearing it
        full = float(np.percentile(cover, 95)) or 1.0
        cy = np.clip((ys * cover.shape[0]).astype(int), 0, cover.shape[0] - 1)
        cx = np.clip((xs * cover.shape[1]).astype(int), 0, cover.shape[1] - 1)
        cs = np.clip(cover[cy, cx] / full, 0, 1.5)
        cfull = np.clip(cv2.resize(cover.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) / full, 0, 1.5)
        A = np.concatenate([A, cs[:, None], (cs * cs)[:, None]], axis=1)
    lum = vals.mean(axis=1)
    use = ok.copy()
    for _ in range(20):
        coef, *_ = np.linalg.lstsq(A[use], lum[use], rcond=None)
        r = lum - A @ coef
        s = 1.4826 * float(np.median(np.abs(r[use] - np.median(r[use])))) or 1e-12
        new = ok & (r <= k * s)
        if np.array_equal(new, use):
            break
        use = new
    model = np.empty_like(img)
    h8, w8 = max(H // 8, 2), max(W // 8, 2)                 # smooth by construction: 1/8 then upscale
    Bf = _basis(h8, w8, kmax).reshape(-1, nb)
    b = max(8, max(H, W) // BOXES)
    ny, nx = H // b, W // b
    glow = _edge_glow((ok & ~use).reshape(ny, nx)) if edge_glow else None
    for c in range(C):
        cc, *_ = np.linalg.lstsq(A[use], vals[use, c], rcond=None)
        model[c] = cv2.resize((Bf @ cc[:nb]).reshape(h8, w8).astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC)
        if cterm:                                       # the coverage step, at full resolution (sharp, as it is)
            model[c] += (cc[nb] * cfull + cc[nb + 1] * cfull * cfull).astype(np.float32)
        if glow is not None and glow.any():
            rc = (vals[:, c] - A @ cc).reshape(ny, nx).astype(np.float32)
            g = glow.astype(np.float32)
            num = cv2.GaussianBlur(np.where(glow, rc, 0).astype(np.float32), (0, 0), 1.0)
            den = cv2.GaussianBlur(g, (0, 0), 1.0)
            t = np.clip(den / 0.3, 0, 1)
            corr = num / np.maximum(den, 1e-6) * (t * t * (3 - 2 * t))
            full = np.zeros((H, W), np.float32)
            full[:ny * b, :nx * b] = cv2.resize(corr, (nx * b, ny * b), interpolation=cv2.INTER_CUBIC)
            model[c] += full
    if cterm:
        cc0, *_ = np.linalg.lstsq(A[use], lum[use], rcond=None)
        info_cov = {"cover_terms": [round(float(cc0[nb]), 7), round(float(cc0[nb + 1]), 7)]}
    info = {"samples": int(ok.sum()), "sky_samples": int(use.sum()),
            "rejected_pct": round(100 * (1 - use.sum() / max(ok.sum(), 1)), 1), "terms": int(A.shape[1])}
    if glow is not None:
        info["edge_glow_pct"] = round(100 * float(glow.mean()), 2)
    if cterm:
        info.update(info_cov)
    return model, info


def fit_local(img: np.ndarray, k: float = 6.0, boxes: int = 80) -> tuple[np.ndarray, dict]:
    """A sky that follows the star-free sky itself (clusters, 2026-11-28: thin cloudy stacks kept
    200-400 px cloud blotches a smooth surface cannot follow): the box samples, rejected by VALUE
    against a 5-box median of their neighbours (k sigma above it = subject: a globular's core), the
    gaps filled from their neighbours, a 3-box median and a blur, upsampled. Follows cloud of any
    shape down to ~2 boxes (~100 px); the same everywhere, no regions. Points of light (a cluster)
    are not in it by construction: each box's value is its star-free lower 60%."""
    C, H, W = img.shape
    ys, xs, vals, ok = samples(img, boxes)
    b = max(8, max(H, W) // boxes)
    ny, nx = H // b, W // b
    grid = vals.reshape(ny, nx, C).astype(np.float32)
    okg = ok.reshape(ny, nx)
    lum = grid.mean(axis=2)
    filled = np.where(okg, lum, np.nan).astype(np.float32)
    med = cv2.medianBlur(np.nan_to_num(filled, nan=float(np.nanmedian(filled))).astype(np.float32), 5)
    r = lum - med
    s = 1.4826 * float(np.nanmedian(np.abs(r[okg] - np.nanmedian(r[okg])))) or 1e-12
    use = okg & (r <= k * s)
    # a SMOOTH fill (normalised convolution: the sky boxes blurred, divided by their blurred
    # weight): gaps and the box grid vanish together. A 0.7-box blur over nearest-neighbour gap
    # fills kept the boxes' straight edges, and the stretch drew them as green rectangles
    # (NGC 6469, 2026-11-28).
    # ADAPTIVE (owner 2026-11-28: "Our own pipeline should have curves for each image with
    # measurements so it can be adaptive in reducing these artifacts"): the blur is chosen PER
    # PHOTO from a curve -- for each candidate, the cloud left (the residual's spread at 150 px)
    # and the grid (the model's step at box edges against mid-box); the most flexible blur with
    # no grid, past which the cloud left stops falling by 10%.
    wgt = use.astype(np.float32)
    lum_img = img.mean(axis=0)
    inner = (slice(H // 20, -H // 20), slice(W // 20, -W // 20))

    def model_for(sig: float) -> np.ndarray:
        den = cv2.GaussianBlur(wgt, (0, 0), sig)
        m = np.empty_like(img)
        for c in range(C):
            num = cv2.GaussianBlur(np.where(use, grid[..., c], 0).astype(np.float32), (0, 0), sig)
            glob = float(np.median(grid[..., c][use])) if use.any() else float(np.median(grid[..., c]))
            g = np.where(den > 1e-3, num / np.maximum(den, 1e-6), glob).astype(np.float32)
            m[c] = cv2.resize(g, (W, H), interpolation=cv2.INTER_CUBIC)
        return m

    curve = []
    for sig in (3.0, 2.0, 1.5, 1.0, 0.8, 0.6):
        m = model_for(sig)
        ml = m.mean(axis=0)
        left = float(np.std(cv2.blur(np.where(lum_img != 0, lum_img - ml, 0), (151, 151))[inner]))
        d = np.abs(np.diff(ml, axis=1))
        grid_ratio = float(np.median(d[:, b - 1::b]) / max(np.median(d[:, b // 2::b]), 1e-12))
        curve.append({"blur_boxes": sig, "cloud_left": left, "grid": round(grid_ratio, 3)})
    ok_rows = [r for r in curve if r["grid"] <= 1.15]
    pick = ok_rows[0] if ok_rows else curve[0]
    for r in ok_rows[1:]:
        if r["cloud_left"] < 0.9 * pick["cloud_left"]:
            pick = r                                          # still paying: more flexible
        else:
            break
    model = model_for(pick["blur_boxes"])
    return model, {"samples": int(ok.sum()), "sky_samples": int(use.sum()), "mode": "local",
                   "blur_boxes": pick["blur_boxes"], "box_px": b, "curve": curve}



def remove_row_bands(img: np.ndarray, lo_px: float = 100.0, hi_px: float = 1000.0) -> tuple[np.ndarray, dict]:
    """Horizontal banding (2026-11-28: the owner counted ~11-12 crests along the long side; the
    averaged 2D spectrum of 55 renders put the wave energy on rows, 8-12 crests; Siril's own stack has
    it too, so it comes with the data: the sensor's row pattern, kept by a field that barely rotates).
    Each row's sky from its own star- and subject-free pixels (below the frame's 55th percentile of
    the background-subtracted luminance), per colour; only the 100-1000 px part of that profile is
    taken (the broader sky is the background fit's job, finer is noise); subtracted from every pixel
    of the row. One rule for every row: no regions."""
    C, H, W = img.shape
    L = img.mean(axis=0)
    valid = L != 0
    if valid.sum() < 1000:
        return img, {"rows": False}
    # Sky chosen on a SMOOTHED copy, measured on the raw pixels (2026-12-01): cut on the raw pixels, a row's
    # median depends on its NOISE as well as its sky -- the cut truncates the noise -- and an alt-az stack's noise
    # steps at every sub's edge (coverage). The remover read those steps as brightness and drew dark lines along
    # them: NGC 4236's column 962 went -0.8 -> -4.5 sd in this pass alone (the owner's "black lines" and "quilt").
    Ls = cv2.GaussianBlur(np.where(valid, L, float(np.median(L[valid]))).astype(np.float32), (0, 0), 4)
    thr = float(np.percentile(Ls[valid], 55))
    sky = valid & (Ls <= thr)
    out = img.copy()
    amp = []
    # SEGMENTS (2026-12-01, owner's review: black lines through NGC 247 / 4236 / 7261 / 7789 and the "quilt"
    # on NGC 188, 654, 6229 ...): a row's sky taken over the WHOLE row picks up a subject's faint halo (its
    # pixels sit just under the threshold), and subtracting that from the whole row drew a dark line straight
    # through the subject -- the master has none, the extraction made them. The sensor's banding runs the full
    # width; a subject sits in one or two stretches. So each row is read in SEGMENTS stretches and only the
    # band they agree on (the median) is taken.
    edges = np.linspace(0, W, SEGMENTS + 1).astype(int)
    y = np.arange(H)
    for c in range(C):
        ch = np.where(sky, img[c], np.nan)
        bands = []
        for s0, s1 in zip(edges[:-1], edges[1:]):
            seg = ch[:, s0:s1]
            enough = np.isfinite(seg).sum(axis=1) >= 0.15 * (s1 - s0)
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)          # an all-masked row is expected
                prof = np.nanmedian(seg, axis=1)
            prof = np.where(enough & np.isfinite(prof), prof, np.nan)
            good = np.isfinite(prof)
            if good.sum() < H // 4:
                continue
            prof = np.interp(y, y[good], prof[good]).astype(np.float32)
            broad = cv2.GaussianBlur(prof[:, None], (0, 0), sigmaX=0.1, sigmaY=hi_px / 4)[:, 0]
            fine = cv2.GaussianBlur(prof[:, None], (0, 0), sigmaX=0.1, sigmaY=lo_px / 8)[:, 0]
            bands.append(fine - broad)
        if len(bands) < 3:
            return img, {"rows": False}
        band = np.median(np.stack(bands), axis=0).astype(np.float32)
        out[c] = np.where(img[c] != 0, img[c] - band[:, None], 0)
        amp.append(float(np.std(band)))
    hp = L - cv2.GaussianBlur(L, (0, 0), 2)
    noise = 1.4826 * float(np.median(np.abs(hp[valid] - np.median(hp[valid])))) or 1e-9
    return out, {"rows": True, "band_rms": round(float(np.mean(amp)), 8), "band_over_noise": round(float(np.mean(amp)) / noise, 4)}


def coverage_for(master: Path) -> np.ndarray | None:
    """Share of the subs covering each cell of this target's master (FITS rows), from its registration record;
    None when there is no record."""
    import json
    tid = master.parent.parent.name
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
        import registration_record as RR
        out = master.parent
        if not (out / f"{tid}_master.reg.json").exists():          # a working copy: the target's own record
            out = Path(__file__).resolve().parents[1] / "siril" / tid / "output"
        rec = json.loads((out / f"{tid}_master.reg.json").read_text(encoding="utf-8"))
        pin = json.loads((out / f"{tid}_master.subs.json").read_text(encoding="utf-8")).get("pin")
        h = fits.getheader(str(out / f"{tid}_master.fits"))
        return RR.coverage(rec, pin if pin in rec["H"] else rec["ref"], int(h["NAXIS1"]), int(h["NAXIS2"]))
    except Exception as e:                                  # noqa: BLE001
        print(f"  coverage guard: no coverage map ({type(e).__name__}: {e})", flush=True)
        return None


STREAK_SIGMA = 0.05   # Gaussian window, share of the frame's long side (~180 px on a 3640 px master)
STREAK_EPS = 2e-3     # coverage variance below which a window has no colour change to learn from


def streak_model(img: np.ndarray, model: np.ndarray, cover: np.ndarray) -> tuple[np.ndarray, dict]:
    """Owner 12-04: "make a Gaussian for where the colors change in that heatmap to target DBE at Alt Az streaks ...
    calculated right from that map." The pin node's coverage heatmap c (1 = full coverage). Around every spot a
    Gaussian window learns, from the SKY pixels only, how the sky after DBE moves with c there:  R ~ a + b c.
    The streak is b (c - 1): zero wherever coverage is full, and each triangle gets its own b, so triangles offset
    in opposite directions are each taken out. b fades to zero where a window sees no colour change (var c << EPS)
    or no sky. Returns the correction to ADD to the DBE model (C, H, W)."""
    C, H, W = img.shape
    k = 4
    h, w = max(H // k, 8), max(W // k, 8)
    full = float(np.percentile(cover, 95)) or 1.0
    c_full = np.clip(cv2.resize(cover.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) / full, 0, 1)
    c = cv2.resize(c_full, (w, h), interpolation=cv2.INTER_AREA)
    R = np.stack([cv2.resize(img[i] - model[i], (w, h), interpolation=cv2.INTER_AREA) for i in range(C)])
    L = cv2.medianBlur(R.mean(0).astype(np.float32), 5)
    med = float(np.median(L)); mad = 1.4826 * float(np.median(np.abs(L - med))) or 1e-9
    m = ((L <= med + 1.5 * mad) & (c > 0.05)).astype(np.float32)          # sky: no subject, no stars
    sg = STREAK_SIGMA * max(h, w)
    G = lambda a: cv2.GaussianBlur(a.astype(np.float32), (0, 0), sg)
    wsum = G(m)
    wn = np.maximum(wsum, 1e-6)
    Ec, Ecc = G(m * c) / wn, G(m * c * c) / wn
    var = np.maximum(Ecc - Ec * Ec, 0)
    conf = (var / (var + STREAK_EPS)) * (wsum / (wsum + 0.2))             # a colour change seen, and sky to see it in
    out = np.empty_like(img)
    bs = []
    for i in range(C):
        Ri = cv2.medianBlur(R[i].astype(np.float32), 5)
        ER, EcR = G(m * Ri) / wn, G(m * c * Ri) / wn
        b = (EcR - Ec * ER) / (var + STREAK_EPS) * conf
        bs.append(float(np.percentile(np.abs(b), 99)))
        out[i] = cv2.resize(b.astype(np.float32), (W, H), interpolation=cv2.INTER_CUBIC) * (c_full - 1.0)
    return out, {"streak_b_p99": [round(x, 7) for x in bs], "streak_sky_pct": round(100 * float(m.mean()), 1)}


def cover_gate(img: np.ndarray, cover: np.ndarray, m_off: np.ndarray, m_on: np.ndarray) -> dict:
    """The sensors that decide "auto" coverage terms (owner 12-04: "measure the improvements albumwide using some
    of our image sensors"; decisions by sensors). On the linear master, luminance, both DBE models:
      step    alt-az sensor: sky in the under-covered band (20-85% of full) minus the covered sky (>= 95%), in the
              master's fine-noise sigma -- the rotation triangles' offset; closer to 0 is better
      ripple  p99 - p1 of the 25 px-smoothed sky residual
      glow    subject (top 3% of the smoothed covered frame) minus covered sky, sigma -- light the fit may take
      bandglow  nebula inside the triangles (top 3% of the smoothed band) over the band's sky, sigma
    Kept when: under-covered >= COVER_MIN_PCT of the frame, |step| improves by > 0.05 sigma, ripple rises < 1%,
    the subject loses <= 2% of its glow (or <= 0.1 sigma) and the triangles' nebula <= 5% (or <= 0.1 sigma)."""
    X = img.mean(0)
    H, W = X.shape
    full = float(np.percentile(cover, 95)) or 1.0
    c = cv2.resize(cover.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST) / full
    hf = X - cv2.GaussianBlur(X, (0, 0), 1.5)
    sig = 1.4826 * float(np.median(np.abs(hf - np.median(hf)))) or 1e-9
    band, core = (c < 0.85) & (c > 0.2), c >= 0.95
    sky = X < np.percentile(X, 60)
    g = {"under_pct": round(100 * float((c < 0.85).mean()), 1)}
    if g["under_pct"] < COVER_MIN_PCT or (band & sky).sum() < 100 or not (core & sky).any():
        g["use"] = False
        g["why"] = "no rotation triangles to fit"
        return g
    sm = cv2.GaussianBlur(cv2.medianBlur(X, 5), (0, 0), 8)
    subj = core & (sm >= np.percentile(sm[core], 97))
    for lab, m in (("off", m_off), ("on", m_on)):
        res = cv2.medianBlur(X - m.mean(0), 5)
        rs = cv2.GaussianBlur(res, (0, 0), 25)
        csky = float(np.median(res[core & sky]))
        g[f"step_{lab}"] = round((float(np.median(res[band & sky])) - csky) / sig, 3)
        g[f"ripple_{lab}"] = round(float(np.percentile(rs[sky], 99) - np.percentile(rs[sky], 1)) / sig, 3)
        g[f"glow_{lab}"] = round((float(np.median(res[subj])) - csky) / sig, 3)
        bsub = band & (sm >= np.percentile(sm[band], 97))            # nebula INSIDE the triangles
        g[f"bandglow_{lab}"] = round((float(np.median(res[bsub])) - float(np.median(res[band & sky]))) / sig, 3)
    loss = g["glow_off"] - g["glow_on"]
    why = []
    if not abs(g["step_on"]) < abs(g["step_off"]) - 0.05:
        why.append("step not better")
    if g["ripple_on"] > g["ripple_off"] * 1.01:
        why.append("ripple worse")
    if loss > max(0.02 * abs(g["glow_off"]), 0.1):
        why.append(f"takes subject light ({loss:.2f} of {g['glow_off']:.2f} sigma)")
    bl = g["bandglow_off"] - g["bandglow_on"]
    if bl > max(0.05 * abs(g["bandglow_off"]), 0.1):
        why.append(f"takes nebula in the triangles ({bl:.2f} of {g['bandglow_off']:.2f} sigma)")
    g["use"] = not why
    g["why"] = "; ".join(why) or "triangles' step reduced, sky and subject kept"
    return g


def extract(master: Path, out: Path, model_png: Path | None = None, waves: float = WAVES,
            local: bool = False, edge_glow: bool = False) -> dict:
    img = fits.getdata(str(master)).astype(np.float32)
    hdr = fits.getheader(str(master))
    if img.ndim == 2:
        img = img[None]
    global COVER_TERMS
    local = local or LOCAL_BOXES > 0
    cover = coverage_for(master) if (COVER_GUARD > 0 or COVER_TERMS) and not local else None
    if not local and cover is not None and COVER_TERMS in ("auto-gauss", "gauss"):   # the Gaussian streak model (held back)
        mode = COVER_TERMS
        try:
            COVER_TERMS = False
            m_off, i_off = fit(img, waves=waves, edge_glow=edge_glow, cover=cover)
        finally:
            COVER_TERMS = mode
        corr, sinfo = streak_model(img, m_off, cover)
        m_g = m_off + corr
        del corr
        gate = cover_gate(img, cover, m_off, m_g)
        use = gate["use"] or mode == "gauss"
        model, info = (m_g, {**i_off, **sinfo}) if use else (m_off, i_off)
        del m_off, m_g
        info["cover_gate"] = {**gate, "mode": mode, "applied": use}
        print(f"  DBE alt-az streaks (Gaussian from the coverage heatmap, {mode}): {'ON' if use else 'off'} -- "
              f"{gate['why']}" + (f" (step {gate['step_off']:+.2f} -> {gate['step_on']:+.2f} sigma)" if "step_on" in gate else ""),
              flush=True)
    elif not local and cover is not None and COVER_TERMS == "auto":      # the global coverage terms, by the sensors
        try:
            COVER_TERMS = False
            m_off, i_off = fit(img, waves=waves, edge_glow=edge_glow, cover=cover)
            COVER_TERMS = True
            m_on, i_on = fit(img, waves=waves, edge_glow=edge_glow, cover=cover)
        finally:
            COVER_TERMS = "auto"
        gate = cover_gate(img, cover, m_off, m_on)
        model, info = (m_on, i_on) if gate["use"] else (m_off, i_off)
        del m_off, m_on
        info["cover_gate"] = {**gate, "mode": "auto", "applied": gate["use"]}
        print(f"  DBE coverage terms (auto): {'ON' if gate['use'] else 'off'} -- {gate['why']}"
              + (f" (step {gate['step_off']:+.2f} -> {gate['step_on']:+.2f} sigma)" if "step_on" in gate else ""), flush=True)
    else:
        model, info = fit_local(img, boxes=LOCAL_BOXES if LOCAL_BOXES > 0 else 80) if local else fit(img, waves=waves, edge_glow=edge_glow,
                                                      cover=cover if COVER_TERMS is True or COVER_GUARD > 0 else None)
    level = np.median(model.reshape(model.shape[0], -1), axis=1)[:, None, None]
    res = np.where(img != 0, img - model + level, 0.0).astype(np.float32)
    res, info["row_bands"] = remove_row_bands(res)               # the sensor's row banding (every class)
    # and the same along columns (owner 2026-11-29: NGC 7789 kept a straight vertical green stripe
    # once its rows were clean): the identical rule on the transposed frame
    ct, info["col_bands"] = remove_row_bands(np.ascontiguousarray(res.transpose(0, 2, 1)))
    res = np.ascontiguousarray(ct.transpose(0, 2, 1))
    hdr["BGMETHOD"] = ("skyfit2", "sky-only background: smooth fit to star-free sky samples")
    fits.writeto(str(out), res if res.shape[0] > 1 else res[0], hdr, overwrite=True)
    if model_png is not None:
        m = (model - level).mean(axis=0)[::-1]
        s = float(np.percentile(np.abs(m), 99.5)) or 1e-9
        cv2.imwrite(str(model_png), (np.clip(0.5 + 0.5 * m / s, 0, 1) * 255).astype(np.uint8))
    return info


if __name__ == "__main__":
    a = sys.argv[1:]
    mp = Path(a[a.index("--model") + 1]) if "--model" in a else None
    print(extract(Path(a[0]), Path(a[1]), mp))
