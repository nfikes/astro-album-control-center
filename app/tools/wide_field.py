#!/usr/bin/env python3
"""Clean-stack a Seestar WIDE-CAM field: drop the spoilt subs, subtract the
cloud, and keep only sky that was actually recorded.

Why this is not `pipeline/pipelines.py`
------------------------------------
The wide camera is a different instrument. `WIDECAM=1`, FOCALLEN 6 mm,
1.6 um pixels -> **55 arcsec/px, a 33 x 59 degree field**. That is ~1900
deg^2 in one exposure, against 2.2 x 3.9 deg for the main optic. Three
consequences, and each one breaks something that works everywhere else:

1. **Registration is a HOMOGRAPHY, not a similarity.** Under a gnomonic
   (TAN) projection a 3D rotation of the sky is exactly a projective
   transform, and only approximately a rotation-plus-shift. Over 2.2 deg
   the difference is invisible. Over 59 deg it is not: measured on this
   night, a similarity fit that put frame centres within 0.2-1.0 px left
   the top-left corner **72 px** out, and the fitted "rotation" was not
   even monotonic in time. The same frames under a homography come back
   at 0.65-1.31 px across every band of the frame that holds stars.

2. **The stacker's tree detector is blind here** — as it was on the
   2026-09-01 mosaic, and for a second reason. `detect_tree_frames.py`
   scores corner DARKNESS; `mosaic_patch.obstruction_score` scores large
   bright non-stellar area and gives these tree frames **0.019%** against
   its 0.5% threshold, because a canopy along the bottom edge of a
   3840 px frame is a tiny fraction of it. What separates them is warmth
   AND position: the tree is a warm blob of 867-980 px sitting at
   y ~ 99% of frame height, where the largest warm blob anywhere else is
   256 px at y <= 84% — and that one is cloud, which is warm too.

3. **Cloud can be subtracted, but only where some frame was clear.**
   Cloud and the Milky Way are both large-scale, so no spatial filter
   separates them. What separates them is that the Milky Way is fixed to
   the stars and cloud is not: once the frames are registered, the
   cloud-free value of a pixel is the LOW percentile of that pixel over
   time. Cloud above that floor is scattered light, which is additive and
   comes back off. Where every frame was clouded the floor is itself
   cloud, nothing is recoverable, and this writes a coverage map saying
   so rather than inventing sky.

Nothing is inpainted, cloned or generated. Every output pixel is a mean of
real exposures that were clear at that point.

    python tools/wide_field.py --night 2026-09-02
    python tools/wide_field.py --night 2026-09-02 --dry-run   # score only
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from PIL import Image
from scipy.spatial import cKDTree

Image.MAX_IMAGE_PIXELS = None
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# The Seestar writes GRBG in the header, but the array astropy hands back
# debayers correctly as GB. Established by correlating the warmth of each
# candidate against the Seestar's OWN jpg preview of the same sub: GB2RGB
# is the only variant that correlates positively (+0.386), and its mirror
# GR2RGB is the most negative (-0.502) — the antisymmetry that confirms the
# pair is the right one and the sign is the only question.
BAYER = cv2.COLOR_BayerGB2RGB

STAR_KERNEL = 11        # px, half-res: morphological opening that defines "background"
CLOUD_SCALE = 4         # cloud maps are built at 1/CLOUD_SCALE resolution


# ------------------------------------------------------------------ loading

def load_raw(path):
    """Full-resolution RGB float32 from a Seestar CFA sub, or the stack."""
    d = fits.getdata(path).astype(np.float32)
    if d.ndim == 3:                       # already-stacked RGB (plane-major)
        return np.ascontiguousarray(np.moveaxis(d, 0, -1))
    u16 = np.clip(d, 0, 65535).astype(np.uint16)
    return cv2.cvtColor(u16, BAYER).astype(np.float32)


def load_half(path):
    """Half-res mono, by 2x2 superpixel. Averaging the Bayer quad kills the
    CFA checkerboard outright, which is what lets star detection work: the
    interpolated alternative leaves a grid that the detector reads as
    structure."""
    d = fits.getdata(path).astype(np.float32)
    if d.ndim == 3:
        return d.mean(0)[::2, ::2]
    return 0.25 * (d[0::2, 0::2] + d[0::2, 1::2] + d[1::2, 0::2] + d[1::2, 1::2])


def highpass(a, k=STAR_KERNEL):
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return a - cv2.morphologyEx(a, cv2.MORPH_OPEN, ker)


def detect_stars(img, nmax=900, thr=4.0):
    """Compact sources, ranked by FLUX.

    Ranking by blob AREA instead — the obvious thing — selects cloud edges,
    not stars, and collapses the match to a handful of inliers. That cost an
    afternoon; it is why the flux sum is here and the area is only a filter.
    """
    hp = highpass(img)
    med = np.median(hp)
    mad = np.median(np.abs(hp - med)) * 1.4826 + 1e-6
    snr = (hp - med) / mad
    m = (snr > thr).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m, 8)
    rows = []
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA]
        w, h = st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]
        if not (2 <= a <= 60) or max(w, h) > 12:
            continue
        rows.append((float(snr[lab == i].sum()), cen[i][0], cen[i][1]))
    rows.sort(key=lambda t: -t[0])
    return np.array([(x, y) for _, x, y in rows[:nmax]], np.float32)


# ----------------------------------------------------------------- scoring

def score_sub(jpg):
    """Per-sub defect scores, from the Seestar's own preview jpg."""
    im = Image.open(jpg).convert("RGB")
    small = im.copy(); small.thumbnail((270, 480))
    a = np.asarray(small).astype(np.float32)
    lum = a.mean(2)
    H, W = lum.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); yy /= H; xx /= W
    A = np.stack([np.ones_like(xx), xx, yy, xx * xx, yy * yy, xx * yy], -1).reshape(-1, 6)
    coef, *_ = np.linalg.lstsq(A, lum.reshape(-1), rcond=None)
    r = (lum.reshape(-1) - A @ coef).reshape(H, W)
    rs = cv2.GaussianBlur(r, (0, 0), 4)
    cloud_amp = float(np.percentile(rs, 98) - np.percentile(rs, 20))

    med = cv2.medianBlur(lum.astype(np.uint8), 5).astype(np.float32)
    hp = lum - med
    mad = np.median(np.abs(hp - np.median(hp))) + 1e-6
    stars = int((hp / (1.4826 * mad) > 6).sum())

    # streak: a long straight ridge in the high-pass
    big = im.copy(); big.thumbnail((540, 960))
    lb = np.asarray(big.convert("L")).astype(np.float32)
    hb = lb - cv2.GaussianBlur(lb, (0, 0), 3)
    mm = np.median(np.abs(hb - np.median(hb))) * 1.4826 + 1e-6
    edges = ((hb / mm) > 4).astype(np.uint8) * 255
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 360, threshold=40,
                            minLineLength=110, maxLineGap=6)
    streak = 0.0
    if lines is not None:
        L = np.asarray(lines).reshape(-1, 4)
        streak = max(float(np.hypot(q[2] - q[0], q[3] - q[1])) for q in L)

    # tree: warm ((R+G)/2 - B) mass, and WHERE it sits. Warmth alone cannot
    # do it — cloud lit from below is warm too, at 300-751 px. Position is
    # what separates them: foliage rises through the bottom EDGE.
    ab = np.asarray(big).astype(np.float32)
    warm = (ab[..., 0] + ab[..., 1]) / 2 - ab[..., 2]
    lb2 = ab.mean(2)
    sky = np.median(lb2); mad2 = np.median(np.abs(lb2 - sky)) + 1e-6
    mask = ((warm > 10) & ((lb2 - sky) / mad2 > 3)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(mask, 8)
    tree_px, tree_y = 0, 0.0
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] > tree_px:
            tree_px = int(st[i, cv2.CC_STAT_AREA])
            tree_y = float(cen[i][1]) / mask.shape[0] * 100.0
    return dict(cloud_amp=cloud_amp, stars=stars, streak=streak,
                tree_px=tree_px, tree_y=tree_y)


def verdict(s, tree_px_min=500, tree_y_min=95.0, streak_min=100.0):
    """Why a sub is dropped, or None to keep it. Measured thresholds, each
    with a wide margin on this night's data — see the module docstring."""
    if s["streak"] >= streak_min:
        return f"streak ({s['streak']:.0f}px)"
    if s["tree_px"] >= tree_px_min and s["tree_y"] >= tree_y_min:
        return f"tree ({s['tree_px']}px at y={s['tree_y']:.0f}%)"
    return None


# ------------------------------------------------------------ registration

def pose_cluster(sa, sb, C, amax=8.0, astep=0.25, binsz=6.0, span=400):
    """Coarse rotation+shift by voting in offset space.

    Rotation-invariant by construction, which is the point: the field turns
    ~5 deg over the session and phase correlation cannot follow that, while a
    parallactic-angle prior turned out to be good to only ~1 deg and put
    several frames on a false peak.
    """
    best = (0, 0.0, np.zeros(2, np.float32))
    nb = int(2 * span / binsz) + 1
    for th_deg in np.arange(-amax, amax + 1e-9, astep):
        th = math.radians(th_deg)
        c, s = math.cos(th), math.sin(th)
        R = np.array([[c, -s], [s, c]], np.float32)
        ra = (sa - C) @ R.T + C
        dx = (sb[None, :, 0] - ra[:, None, 0]).ravel()
        dy = (sb[None, :, 1] - ra[:, None, 1]).ravel()
        k = (np.abs(dx) < span) & (np.abs(dy) < span)
        if not k.any():
            continue
        ix = ((dx[k] + span) / binsz).astype(np.int32)
        iy = ((dy[k] + span) / binsz).astype(np.int32)
        h = np.bincount(iy * nb + ix, minlength=nb * nb)
        j = int(h.argmax()); v = int(h[j])
        if v > best[0]:
            oy, ox = divmod(j, nb)
            best = (v, th_deg, np.array([ox * binsz - span, oy * binsz - span], np.float32))
    return best


def register(ref_stars, sub_stars, C):
    """Homography from the reference grid to this sub. Returns (H, n, resid)."""
    v, th, off = pose_cluster(ref_stars, sub_stars, C)
    if v < 20:
        return None, 0, 99.0
    t = math.radians(th); c, s = math.cos(t), math.sin(t)
    R = np.array([[c, -s], [s, c]], np.float32)
    M = np.hstack([R, (C - R @ C + off).reshape(2, 1)])
    Hm = np.vstack([M, [0, 0, 1]]).astype(np.float64)
    tree = cKDTree(sub_stars)
    nin, res = 0, 99.0
    for rad in (12, 6, 3, 2):
        p = cv2.perspectiveTransform(ref_stars.reshape(-1, 1, 2).astype(np.float64),
                                     Hm).reshape(-1, 2)
        d, i = tree.query(p, distance_upper_bound=rad)
        ok = np.isfinite(d)
        if ok.sum() < 20:
            break
        H2, inl = cv2.findHomography(ref_stars[ok], sub_stars[i[ok]], cv2.RANSAC,
                                     max(1.5, rad / 3), maxIters=5000)
        if H2 is None or inl is None or int(inl.sum()) < 12:
            break
        Hm = H2
        nin = int(inl.sum())
        pp = cv2.perspectiveTransform(ref_stars[ok].reshape(-1, 1, 2).astype(np.float64),
                                      Hm).reshape(-1, 2)
        res = float(np.median(np.linalg.norm(pp - sub_stars[i[ok]], axis=1)[inl.ravel() > 0]))
    return (Hm, nin, res) if nin >= 12 else (None, nin, res)


def half_to_full(H):
    """Lift a half-res homography to full res. Superpixel (i,j) is the mean of
    the 2x2 block at (2i,2j), so its centre is full-res 2i+0.5."""
    T = np.array([[2, 0, 0.5], [0, 2, 0.5], [0, 0, 1]], np.float64)
    return T @ H @ np.linalg.inv(T)


# --------------------------------------------------------------- stacking

def warp_strip(src, Hfull, W, y0, y1):
    """Render output rows [y0,y1) of `src` under Hfull (output -> source)."""
    Tr = np.array([[1, 0, 0], [0, 1, y0], [0, 0, 1]], np.float64)
    M = Hfull @ Tr
    return cv2.warpPerspective(src, M, (W, y1 - y0),
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subs", default="seestar_stash/MilkyWay_sub")
    ap.add_argument("--ref", default=None,
                    help="reference stack .fit (defaults to newest in MilkyWay/)")
    ap.add_argument("--night", default=None, help="YYYY-MM-DD; subs from this night "
                                                  "and the following morning")
    ap.add_argument("--out", default=None)
    ap.add_argument("--cloud-reject", type=float, default=0.12,
                    help="mask a frame's pixel when its cloud excess exceeds "
                         "this fraction of the clear-sky level")
    ap.add_argument("--cloud-floor", type=float, default=20.0,
                    help="percentile over TIME taken as the cloud-free sky "
                         "(lower removes more cloud; the Milky Way is constant "
                         "in time and survives any percentile)")
    ap.add_argument("--strip", type=int, default=128)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    subs_dir = ROOT / a.subs
    if a.ref:
        ref_path = Path(a.ref)
    else:
        cands = sorted((ROOT / a.subs.replace("_sub", "")).glob("*.fit"))
        if not cands:
            sys.exit("no reference stack found")
        ref_path = cands[-1]

    if a.night:
        d0 = datetime.fromisoformat(a.night)
        pats = [d0.strftime("%Y%m%d"),
                datetime.fromordinal(d0.toordinal() + 1).strftime("%Y%m%d")]
        files = sorted(p for pat in pats for p in glob.glob(str(subs_dir / f"{pat}-*.fit")))
    else:
        files = sorted(glob.glob(str(subs_dir / "*.fit")))
    if not files:
        sys.exit("no subs matched")

    print(f"reference : {ref_path.name}")
    print(f"subs      : {len(files)} from {subs_dir}")

    # ---- 1. score + reject -------------------------------------------------
    print("\n--- per-sub scores " + "-" * 52)
    print(f"{'sub':>8} {'cloud':>7} {'stars':>6} {'streak':>7} {'treePx':>7} "
          f"{'treeY%':>7}  verdict")
    kept, dropped, scores = [], [], {}
    for f in files:
        jpg = f[:-4] + ".jpg"
        if not os.path.exists(jpg):
            continue
        s = score_sub(jpg)
        scores[os.path.basename(f)] = s
        why = verdict(s)
        t = os.path.basename(f)[9:15]
        print(f"{t:>8} {s['cloud_amp']:7.2f} {s['stars']:6d} {s['streak']:7.0f} "
              f"{s['tree_px']:7d} {s['tree_y']:7.1f}  {why or 'keep'}")
        (dropped if why else kept).append((f, why))
    print(f"\nkeeping {len(kept)} of {len(files)}; dropping {len(dropped)}:")
    for f, why in dropped:
        print(f"   {os.path.basename(f)[9:15]}  {why}")
    if a.dry_run:
        return

    # ---- 2. register -------------------------------------------------------
    print("\n--- registration (homography) " + "-" * 41)
    ref_half = load_half(ref_path)
    ref_stars = detect_stars(ref_half)
    Hh, Wh = ref_half.shape
    C = np.array([Wh / 2, Hh / 2], np.float32)
    print(f"reference: {Wh}x{Hh} half-res, {len(ref_stars)} stars")
    reg = []
    for f, _ in kept:
        st = detect_stars(load_half(f))
        H, n, res = register(ref_stars, st, C)
        if H is None:
            print(f"   {os.path.basename(f)[9:15]}  FAILED to register — dropped")
            continue
        reg.append((f, half_to_full(H), n, res))
    print(f"registered {len(reg)}/{len(kept)}; "
          f"median inliers {int(np.median([r[2] for r in reg]))}, "
          f"median residual {np.median([r[3] for r in reg]):.2f} px (half-res)")

    ref_full = load_raw(ref_path)
    H, W = ref_full.shape[:2]

    # ---- 3. cloud model, at 1/CLOUD_SCALE ---------------------------------
    print("\n--- cloud model " + "-" * 55)
    cw, ch = W // CLOUD_SCALE, H // CLOUD_SCALE
    bgs = np.zeros((len(reg), ch, cw, 3), np.float32)
    cov0 = np.zeros((len(reg), ch, cw), bool)
    for k, (f, Hf, _, _) in enumerate(reg):
        img = load_raw(f)
        small = cv2.resize(img, (cw, ch), interpolation=cv2.INTER_AREA)
        Sc = np.array([[1 / CLOUD_SCALE, 0, 0], [0, 1 / CLOUD_SCALE, 0], [0, 0, 1]])
        Hs = Sc @ Hf @ np.linalg.inv(Sc)
        w = cv2.warpPerspective(small, Hs, (cw, ch),
                                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                borderValue=0)
        ones = cv2.warpPerspective(np.ones((ch, cw), np.float32), Hs, (cw, ch),
                                   flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                                   borderValue=0)
        cov0[k] = ones > 0.5
        # large-scale only: cloud and Milky Way both live here, and the
        # separation is temporal, not spatial.
        bgs[k] = cv2.GaussianBlur(w, (0, 0), 6)
        bgs[k][~cov0[k]] = np.nan

    # The cloud-free floor: what this pixel reads when nothing is in the way.
    #
    # A LOW percentile over TIME, and the low-ness is the whole point. Cloud is
    # additive scattered light, so every frame reads at or above the true sky;
    # the temporal minimum is therefore the best estimator of it. Crucially
    # this does NOT eat the Milky Way: the band is fixed to the stars and so is
    # present in EVERY frame, which means it survives a minimum intact, while
    # cloud drifts and does not. Anything constant in time is kept by
    # construction; only what moves is removed.
    #
    # 20, and LOWER IS NOT BETTER — that was measured, not assumed.
    #
    # The argument for a lower percentile is sound in the abstract: the 20th
    # leaves a fifth of the cloud standing by definition. Tried at 5 on this
    # night it made the finished dome texture WORSE in every band —
    # x2.88 / x1.18 / x2.08 / x1.33 against the Seestar's own stack, where 20
    # gives x0.58 / x0.15 / x0.58 / x0.89.
    #
    # The reason is coverage, not the idea. Where the frames overlap least,
    # a 5th percentile is taken over a handful of samples and lands on the
    # noise floor rather than on clear sky, so `excess` is over-estimated and
    # the correction INJECTS structure. The percentile has to stay above the
    # point where it is measuring noise, and 20 is comfortably above it while
    # 5 is not.
    floor = np.nanpercentile(bgs, a.cloud_floor, axis=0)
    excess = bgs - floor[None]
    lev = np.nanmedian(floor)
    thresh = a.cloud_reject * float(lev)
    # A SOFT weight, not a hard mask.
    #
    # The hard version worked where some subs were clear and made the worst
    # band WORSE: measured on this night, cloud amplitude as a fraction of
    # sky fell 0.44x and 0.38x in the two middle bands but rose 1.24x along
    # the bottom, where nearly every sub was clouded. With a hard cut the
    # set of surviving frames changes from pixel to neighbouring pixel, and
    # each set carries a different residual, so the selection itself prints
    # a patchwork on the very region that had the least to give.
    #
    # A weight that falls off smoothly removes the discontinuity: a frame
    # that was slightly hazy at a point still contributes, a little.
    with np.errstate(invalid="ignore"):
        ex = np.nanmax(excess, axis=3)
    wgt = np.exp(-np.square(np.maximum(ex, 0.0) / max(thresh, 1e-6)))
    wgt[~cov0] = 0.0
    wgt[~np.isfinite(wgt)] = 0.0
    masked = wgt < 0.05          # only for reporting + the coverage map
    print(f"clear-sky level {lev:.0f} ADU; weight falls to 1/e at +{thresh:.0f} "
          f"ADU ({a.cloud_reject:.0%})")
    print(f"mean cloud weight across frame-pixels: {wgt.mean():.3f}")
    coverage = (~masked).sum(0)
    for q in (0, 1, 5, 25, 50):
        print(f"   {q:2d}th pct of per-pixel frame count: "
              f"{int(np.percentile(coverage, q))} of {len(reg)}")

    # ---- 4. stack ----------------------------------------------------------
    #
    # Each sub is debayered and warped ONCE, into a memory-mapped cache, and
    # the statistics then run in strips off that. The obvious loop — warp
    # every frame inside every strip — re-reads the whole night once per
    # strip: 30 strips x 72 subs is 2160 debayer-and-warps for a job that
    # needs 72.
    print("\n--- warping " + "-" * 59)
    cache = ROOT / "siril" / "_widefield" / ".warp_cache"
    cache.parent.mkdir(parents=True, exist_ok=True)
    n = len(reg)
    px = np.lib.format.open_memmap(str(cache) + "_px.npy", mode="w+",
                                   dtype=np.uint16, shape=(n, H, W, 3))
    gm = np.lib.format.open_memmap(str(cache) + "_ok.npy", mode="w+",
                                   dtype=bool, shape=(n, H, W))
    wk = np.lib.format.open_memmap(str(cache) + "_w.npy", mode="w+",
                                   dtype=np.float32, shape=(n, H, W))
    for k, (f, Hf, _, _) in enumerate(reg):
        img = load_raw(f)
        px[k] = np.clip(warp_strip(img, Hf, W, 0, H), 0, 65535).astype(np.uint16)
        # Erode the footprint. warpPerspective interpolates against the zero
        # border, so the outermost row or two of a warped frame is a blend of
        # real data and nothing — darker than sky, and a `> 0.5` test on the
        # warped ones-mask keeps it. Ninety frames each contributing their own
        # partial rim is what drew the bright and dark lines down the edges.
        ok = warp_strip(np.ones(img.shape[:2], np.float32), Hf, W, 0, H) > 0.999
        ok = cv2.erode(ok.astype(np.uint8),
                       np.ones((7, 7), np.uint8)).astype(bool)
        gm[k] = ok
        wk[k] = cv2.resize(wgt[k], (W, H), interpolation=cv2.INTER_LINEAR) * ok
        if (k + 1) % 10 == 0 or k == n - 1:
            print(f"   warped {k+1}/{n}")
    px.flush(); gm.flush(); wk.flush()

    print("\n--- stacking " + "-" * 58)
    out = np.zeros((H, W, 3), np.float32)
    covfull = np.zeros((H, W), np.uint16)     # cloud-WEIGHTED: what the sky gave
    geofull = np.zeros((H, W), np.uint16)     # GEOMETRIC: how many frames reached
    # Cloud excess, upsampled once per frame band as needed.
    exc_full = [cv2.resize(np.nan_to_num(excess[k]), (W, H),
                           interpolation=cv2.INTER_LINEAR) for k in range(n)]
    for y0 in range(0, H, a.strip):
        y1 = min(H, y0 + a.strip)
        A = np.empty((n, y1 - y0, W, 3), np.float32)
        G = np.empty((n, y1 - y0, W), bool)
        Wt = np.empty((n, y1 - y0, W), np.float32)
        for k in range(n):
            A[k] = px[k, y0:y1].astype(np.float32) - exc_full[k][y0:y1]
            G[k] = gm[k, y0:y1]
            Wt[k] = wk[k, y0:y1]
        Am = np.where(G[..., None], A, np.nan)
        # Sigma-clip about the MEDIAN: catches any transient the per-sub
        # streak test missed — a second satellite, a plane, a cosmic ray —
        # without needing to know what it was. Clipping about the mean would
        # let the very outlier it is hunting drag the centre onto itself.
        with np.errstate(all="ignore"):
            med = np.nanmedian(Am, axis=0)
            sd = np.nanstd(Am, axis=0)
            keep = np.abs(Am - med[None]) <= (3.0 * sd[None] + 1e-3)
            keep &= G[..., None]
            ww = np.where(keep, Wt[..., None], 0.0)
            s = np.nansum(np.where(keep, Am, 0) * ww, axis=0)
            c = ww.sum(0)
            out[y0:y1] = np.where(c > 1e-6, s / np.maximum(c, 1e-6),
                                  np.nan_to_num(med))
        covfull[y0:y1] = (Wt * G).sum(0).astype(np.uint16)
        geofull[y0:y1] = G.sum(0).astype(np.uint16)
        print(f"   rows {y0:5d}-{y1:5d}  effective frames/px {c.mean():5.1f}")
    del px, gm
    del wk
    for suffix in ("_px.npy", "_ok.npy", "_w.npy"):
        try:
            os.remove(str(cache) + suffix)
        except OSError:
            pass

    # ---- 4b. colour ---------------------------------------------------------
    # Our stack is raw debayered data. The Seestar's own export has already
    # had the device's colour calibration applied — its channel means come
    # out R/G 1.001, B/G 1.000 — and ours has not, so it lands green.
    #
    # That is not cosmetic. `flatten_for_dome` subtracts a LUMINANCE surface
    # from all three channels, so a cast survives it and shows on the sphere
    # as a coloured patch; four frames shipped that way once and averaged
    # R/B 2.48 against 1.01 for every other stack.
    #
    # Both images are the same sky on the same grid, so a per-channel gain
    # and offset regressed against the reference transfers the device's
    # calibration onto our deeper data — no second colour model, and no
    # claim to have measured anything the Seestar did not.
    print("\n--- colour " + "-" * 60)
    good = (geofull >= int(0.9 * geofull.max()))
    for c in range(3):
        x = out[..., c][good]
        y = ref_full[..., c][good]
        A_ = np.vstack([x, np.ones_like(x)]).T
        g, o = np.linalg.lstsq(A_, y, rcond=None)[0]
        out[..., c] = out[..., c] * g + o
        print(f"   channel {'RGB'[c]}: gain {g:.4f} offset {o:+.1f}")
    m = [float(out[..., c][good].mean()) for c in range(3)]
    print(f"   channel means R/G={m[0]/m[1]:.3f} B/G={m[2]/m[1]:.3f} "
          f"(reference R/G={ref_full[...,0][good].mean()/ref_full[...,1][good].mean():.3f})")

    # ---- 4c. crop to real coverage -----------------------------------------
    # The frames turn ~5 deg against each other, so the union of their
    # footprints has ragged edges where only a few subs reached. Those rows
    # are real data but far shallower than the rest, and they read as bright
    # and dark bands around the border — which is what made the top band's
    # cloud metric go UP while the picture plainly got cleaner.
    # Crop on GEOMETRIC coverage, never on the cloud-weighted count. Cropping
    # on the weighted one throws away sky for having been HAZY rather than for
    # being outside the union of the frames — it cut the field from 29x47 deg
    # to 18x42 on this night, which is a large piece of real Milky Way
    # discarded for the wrong reason.
    prof_r = np.median(geofull, axis=1)
    prof_c = np.median(geofull, axis=0)
    lim = 0.9 * geofull.max()
    rr = np.where(prof_r >= lim)[0]
    cc = np.where(prof_c >= lim)[0]
    y0c, y1c = (int(rr[0]), int(rr[-1]) + 1) if len(rr) else (0, H)
    x0c, x1c = (int(cc[0]), int(cc[-1]) + 1) if len(cc) else (0, W)
    # A few pixels more. The coverage test is a median over a whole row, so a
    # rim only a couple of pixels deep survives it — and a rim is exactly what
    # warping 72 frames against a zero border leaves.
    INSET = 12
    y0c, y1c = y0c + INSET, y1c - INSET
    x0c, x1c = x0c + INSET, x1c - INSET
    print(f"\n--- crop " + "-" * 62)
    print(f"   full {W}x{H} -> {x1c-x0c}x{y1c-y0c} "
          f"(x {x0c}..{x1c}, y {y0c}..{y1c}) at >= 90% of peak coverage")
    out = out[y0c:y1c, x0c:x1c]
    covfull = covfull[y0c:y1c, x0c:x1c]
    geofull = geofull[y0c:y1c, x0c:x1c]

    # ---- 5. write ----------------------------------------------------------
    stem = a.out or f"siril/_widefield/MilkyWay_{a.night or 'all'}"
    dst = ROOT / stem
    dst.parent.mkdir(parents=True, exist_ok=True)
    hdr = fits.getheader(ref_path)
    hdr["STACKCNT"] = len(reg)
    hdr["TOTALEXP"] = float(hdr.get("EXPTIME", 10.0)) * len(reg)
    hdr["HISTORY"] = f"wide_field.py: {len(reg)}/{len(files)} subs, cloud-rejected"
    fits.PrimaryHDU(np.moveaxis(out, -1, 0).astype(np.float32),
                    header=hdr).writeto(str(dst) + ".fits", overwrite=True)
    np.save(str(dst) + "_coverage.npy", covfull)
    rep = dict(reference=ref_path.name, subs=len(files), kept=len(kept),
               registered=len(reg),
               dropped=[{"sub": os.path.basename(f), "why": w} for f, w in dropped],
               cloud_threshold_adu=thresh, clear_level_adu=float(lev),
               coverage_pct={str(q): int(np.percentile(coverage, q))
                             for q in (0, 1, 5, 25, 50)},
               crop=[x0c, y0c, x1c, y1c], size=[int(out.shape[1]), int(out.shape[0])],
               scores=scores,
               registration=[{"sub": os.path.basename(f), "inliers": n,
                              "resid_px": r} for f, _, n, r in reg])
    json.dump(rep, open(str(dst) + "_report.json", "w", encoding="utf-8"), indent=1)
    print(f"\nwrote {dst}.fits  ({len(reg)} subs, "
          f"{float(hdr['TOTALEXP'])/60:.1f} min)")
    print(f"wrote {dst}_coverage.npy, {dst}_report.json")


if __name__ == "__main__":
    main()
