#!/usr/bin/env python3
"""Local normalisation of registered frames: each frame's own sky anomaly out.

Rejection works per pixel: a value unlike the same pixel in the other frames
is dropped. Moving cloud and light-pollution gradients are not like that --
they cover many frames and drift -- and on an alt-az mount each frame's
gradient lands at a different rotation, so the stack keeps them as streaks
and colour washes (NGC 7331's red bands, M 63's tint, NGC 869's brown glow;
2026-10-22). Measured on the subs: NGC 7331 frames differ from their median
by up to 36% of the sky with a red-lit cloud passing; M 63 carries an almost
planar twilight gradient; NGC 869's cloud sits in nearly every frame.

Runs on Siril's REGISTERED frames, between seqapplyreg and stack
(pipelines._run_stack_script), following the established method (PixInsight
LocalNormalization / NormalizeScaleGradient):

  1. normalise  per frame and channel: offset from the sky median, scale k
                (transparency) from STAR flux -- a sky-pixel fit has nothing
                to pin the slope and lets the subject leak in (v5)
  2. reference  median of the normalised frames, refined twice
  3. difference D = frame - (k * ref + offset) as 32-px block medians, stars
                and bright structure masked; the subject cancels in D
  4. model      degree-2 surface + a smoothed residual (~100 px) that fades
                back to the surface where the evidence is thin -- the smooth
                anomaly is interpolated, never the sky, so no ring (v1-v2)
  5. subtract   on covered pixels only (drizzle holes, rotated borders)

Limit: cloud present in most frames is in the reference and cannot be
removed this way; that is the discard rule's job. Attempts and numbers:
shipping_review/2026-10-22_frame_sky/ATTEMPTS.md.

Only for pipelines.FRAME_SKY_TARGETS.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import os

import numpy as np
from astropy.io import fits

VERSION = 19          # bump when the cleaning changes: the recipe restacks
#   19 (2026-11-26): clusters protect 256 px round the subject, not 96 (a globular's halo)
BLOCK = 32            # block size, px
SKY_PCT = 25          # block sky = this percentile of its unmasked pixels
RESID_SIGMA = 50.0    # smoothed-residual scale, px (v7: 100 left NGC 7331's narrow cloud filaments)
MIN_USE = 0.15        # a block needs this fraction of usable pixels (CFA drizzle R/B are sparse)
FADE = 0.3            # residual fades to the surface below this evidence


def _frames(hdul):
    return [h for h in hdul if h.data is not None and h.data.ndim >= 2]


def _phys(h, raw):
    return raw.astype(np.float32) * float(h.header.get("BSCALE", 1.0)) + float(h.header.get("BZERO", 0.0))


def _planes(d: np.ndarray) -> list[np.ndarray]:
    if d.ndim == 3:
        return [d[c] for c in range(d.shape[0])]
    return [d[i::2, j::2] for i in (0, 1) for j in (0, 1)]


def _starfree_blocks(p: np.ndarray, use: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Block sky from a STAR-FREE copy of the plane.

    Shrink 4x (averaging only usable pixels, so drizzle holes and the zero
    border do not darken it), then a 5x5 median (~20 px): points of light --
    stars, and a clump of faint stars -- vanish, diffuse cloud and glow stay.
    That is the one property that separates them: both are static across
    frames, so v12's frame-vs-median test removed the clump hole in NGC 7331
    but let NGC 884's and M 22's washes back.
    """
    f = 4
    H, W = p.shape
    sh, sw = H // f, W // f
    u = use.astype(np.float32)
    num = cv2.resize(np.where(use, p, 0.0).astype(np.float32), (sw, sh), interpolation=cv2.INTER_AREA)
    den = cv2.resize(u, (sw, sh), interpolation=cv2.INTER_AREA)
    ps = num / np.maximum(den, 1e-6)
    ps = cv2.medianBlur(ps.astype(np.float32), 5)
    # any usable pixel underneath: num/den already normalises for holes. At 0.5
    # (v13) CFA drizzle's sparse R and B lost most blocks, kept their wash while
    # G was cleaned, and NGC 884 came out magenta (tint 1.05 -> 3.25)
    ok = den >= 0.1
    n = BLOCK // f
    by, bx = sh // n, sw // n
    q = ps[:by * n, :bx * n].reshape(by, n, bx, n).swapaxes(1, 2).reshape(by, bx, -1)
    o = ok[:by * n, :bx * n].reshape(by, n, bx, n).swapaxes(1, 2).reshape(by, bx, -1)
    frac = o.mean(axis=2)
    med = np.full((by, bx), np.nan, np.float32)
    good = frac >= MIN_USE
    if good.any():
        med[good] = np.nanmedian(np.where(o, q, np.nan)[good], axis=1)
    return med, frac


def _blocks(p: np.ndarray, use: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Block medians of usable pixels, and the usable fraction per block."""
    H, W = p.shape
    by, bx = H // BLOCK, W // BLOCK
    q = p[:by * BLOCK, :bx * BLOCK].reshape(by, BLOCK, bx, BLOCK).swapaxes(1, 2).reshape(by, bx, -1)
    u = use[:by * BLOCK, :bx * BLOCK].reshape(by, BLOCK, bx, BLOCK).swapaxes(1, 2).reshape(by, bx, -1)
    frac = u.mean(axis=2)
    med = np.full((by, bx), np.nan, np.float32)
    ok = frac >= MIN_USE
    if ok.any():
        qq = np.where(u, q, np.nan)[ok]
        # 25th percentile, not median: faint stars below the mask lift a
        # median (a star clump in NGC 7331's sky became a 150 px hole in v8/v9);
        # cloud and glow lift the whole floor, so a low percentile still sees them
        med[ok] = np.nanpercentile(qq, SKY_PCT, axis=1)
    return med, frac


def _surface(z: np.ndarray, ok: np.ndarray) -> np.ndarray:
    by, bx = z.shape
    yy, xx = np.mgrid[:by, :bx]
    y, x = yy / max(by - 1, 1) - 0.5, xx / max(bx - 1, 1) - 0.5
    A = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)
    coef, *_ = np.linalg.lstsq(A[ok], z[ok], rcond=None)
    return A @ coef


def _model(D: np.ndarray, frac: np.ndarray) -> np.ndarray:
    ok = np.isfinite(D) & (frac >= MIN_USE)
    if ok.sum() < 12:
        return np.zeros_like(D)
    surf = _surface(D, ok)
    res = np.where(ok, D - surf, 0.0).astype(np.float32)
    w = ok.astype(np.float32)
    s = RESID_SIGMA / BLOCK
    num = cv2.GaussianBlur(res, (0, 0), s)
    den = cv2.GaussianBlur(w, (0, 0), s)
    sm = num / np.maximum(den, 1e-6)
    fade = np.clip(den / FADE, 0, 1)
    return surf + sm * fade




# ── v7: each frame's OWN sky out, subject protected by a data-driven mask ──
#
# v3-v6 (consensus) only remove how frames differ from each other, and the
# defects that show are mostly COMMON to all frames (NGC 869's cloud is in
# every frame; light pollution is shared). v1 removed each frame's whole sky
# and scored best, but protected the subject with a catalogue circle: a ring
# at the edge (model guessed inside) and a dimmed halo (catalogue size stops
# short of it). v7 keeps v1's idea and replaces the circle:
#
#   mask   from the median of the registered frames: blocks significantly
#          above a smooth sky surface (galaxy, halo, nebulosity, a cluster's
#          crowded core), grown by MASK_GROW blocks
#   model  per frame and channel: degree-2 surface fitted OUTSIDE the mask,
#          plus a smoothed residual that fades to zero toward the mask, so
#          under the subject only the smooth surface is subtracted -- no
#          step, no guessed fill, no ring
#   holes  block medians use real pixels only (CFA drizzle leaves R and B
#          full of empty pixels); no transparency estimate is needed

SUBJECT_SIGMA = 3.0   # block significance that marks the subject
MASK_GROW = 3         # blocks (96 px) of margin round the subject: halos
# A CLUSTER's protected margin, in px on a 3840-px-long frame (scaled with the frame, so a
# 2x stack protects the same patch of sky). Owner 2026-11-26: frame sky "got rid of the
# bright spot that makes a cluster pop". Measured on NGC 7078 (contrast of each ring vs the
# next, against the plain stack): with 96 px the halo at 160-300 px kept 23% and at
# 300-500 px 10%; with 256 px 137% and 43%; cloud wash 33.8 -> 1.5 vs 2.1.
# experiments/review_fixes_2026-11-26/fs_cluster_test.py
CLUSTER_GROW_PX = 256
# Which target classes each version's change actually alters: a master built with an older
# version is restacked by Recondition only when a version since then changed ITS class
# (pipeline/rebuild_all.py --restack-sky-stale). v19 changed clusters only.
CHANGED_FOR = {19: {"cluster"}}
CENTRE_FRAC = 0.5     # subject = mask components reaching this central disc (fraction of the short side)


def _subject_mask(R: np.ndarray, grow: int = MASK_GROW) -> np.ndarray:
    ok = np.isfinite(R)
    if ok.sum() < 12:
        return np.zeros_like(R, bool)
    resid = R - _surface(R, ok)
    s = 1.4826 * float(np.nanmedian(np.abs(resid[ok] - np.nanmedian(resid[ok]))))
    subj = ok & (resid > SUBJECT_SIGMA * max(s, 1e-12))
    subj |= ~ok                                         # a crowded core masked to nothing
    # ONLY WHAT TOUCHES THE TARGET. A bright cloud is significant too: v8
    # took NGC 884's red cloud for subject, protected it, and left a
    # hard-edged red blob. The target sits near the frame centre (it is on
    # its pin), so keep the components that reach a central region.
    n, lab = cv2.connectedComponents(subj.astype(np.uint8), connectivity=8)
    by, bx = subj.shape
    cy, cx, r = by / 2, bx / 2, CENTRE_FRAC * min(by, bx) / 2
    yy, xx = np.mgrid[:by, :bx]
    centre = (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r
    keep = set(np.unique(lab[centre & subj]).tolist()) - {0}
    subj = np.isin(lab, list(keep))
    k = np.ones((2 * grow + 1, 2 * grow + 1), np.uint8)
    return cv2.dilate(subj.astype(np.uint8), k) > 0


def _smooth_resid(B: np.ndarray, ok: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Degree-2 surface, the smoothed residual above it, and the evidence weight."""
    surf = _surface(B, ok)
    res = np.where(ok, B - surf, 0.0).astype(np.float32)
    s = RESID_SIGMA / BLOCK
    num = cv2.GaussianBlur(res, (0, 0), s)
    den = cv2.GaussianBlur(ok.astype(np.float32), (0, 0), s)
    return surf, num / np.maximum(den, 1e-6), den


def _own_sky_model(B: np.ndarray, frac: np.ndarray, subj: np.ndarray,
                   R: np.ndarray | None = None) -> np.ndarray:
    """LARGE scale: the whole of this frame's sky surface (common gradients and
    broad glow included). SMALL scale: only where this frame differs from the
    median of all frames (R). A static feature -- a faint star clump, a small
    galaxy, real sky structure -- is in R and cancels, so it is never cut out:
    v9-v11 dug a 150 px hole in NGC 7331 where a faint star clump sat. Moving
    cloud is not in R and still goes."""
    ok = np.isfinite(B) & (frac >= MIN_USE) & ~subj
    if ok.sum() < 12:
        return np.zeros_like(B)
    surf, sm, den = _smooth_resid(B, ok)
    if R is not None:
        okr = ok & np.isfinite(R)
        if okr.sum() >= 12:
            _, sm_r, _ = _smooth_resid(R, okr)
            sm = sm - sm_r
    # UNDER THE MASK, CONTINUE THE CORRECTION FROM THE SKY AROUND IT. Up to
    # v14 the residual was faded to zero near the subject, so the masked area
    # kept local glow its surroundings lost and read as a soft bright halo
    # (owner, 2026-10-23: NGC 7078's cluster and a bright star). The residual
    # is a normalised average of sky blocks only, so it already extends into
    # the mask from outside; where the mask is too big for that reach, blend
    # into a wider average of the same sky so there is no step (v1's ring).
    s = RESID_SIGMA / BLOCK
    res = np.where(ok, B - surf, 0.0).astype(np.float32)
    num_w = cv2.GaussianBlur(res, (0, 0), s * 4)
    den_w = cv2.GaussianBlur(ok.astype(np.float32), (0, 0), s * 4)
    wide = num_w / np.maximum(den_w, 1e-6)
    w = np.clip(den / FADE, 0, 1)
    if R is None:
        fill = w * sm + (1 - w) * wide
    else:
        fill = sm * w                                   # v12 path, unused
    reach = np.clip(den_w / FADE, 0, 1)                 # beyond any sky: no fill
    return surf + fill * reach


# C7 candidate (2026-11-27, off): the subject protected by its CATALOGUE zone placed by the
# plate solve (the DBE geometry, x CAT_MARGIN) instead of the 3-sigma blob mask, which on
# M 31 / M 33 / M 42 covered 41-47% of the frame in irregular blobs (the DBE investigation).
# Production: the target comes from the work path (siril/<id>/work_clean); an experiment
# sets FRAME_SKY_CATALOGUE_TID. Either way only when SUBJECT_FROM_CATALOGUE is on or the
# environment variable is set.
SUBJECT_FROM_CATALOGUE = False
CAT_MARGIN = 1.75


def _catalogue_subject(tid: str, reg_shape: tuple[int, int], block_shape: tuple[int, int]):
    """The catalogue zone on the block grid of the REGISTERED frame. The master is that
    frame mirrored top-bottom (Siril mirrorx) and cropped 100 px a side, so the master's
    radius map is flipped back and padded by 100 px."""
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parent / "presets"))
    import zone_lift
    H, W = reg_shape
    r, _a, what = zone_lift.r_map(tid, (H - 200, W - 200))
    if r is None:
        return None, what
    rr = np.pad(r[::-1], 100, mode="edge")
    z = (rr <= CAT_MARGIN).astype(np.float32)
    zb = cv2.resize(z, (block_shape[1], block_shape[0]), interpolation=cv2.INTER_AREA) > 0
    return zb, f"{what} x{CAT_MARGIN:g}"


def clean_registered(work: Path, seq: str, diag: Path | None = None,
                     grow_px: float | None = None) -> tuple[int, int]:
    """Remove each registered frame's own sky structure in place. `grow_px`: the margin
    round the subject, in px on a 3840-px-long frame (default MASK_GROW blocks)."""
    import warnings
    path = next((p for p in (work / f"r_{seq}.fits", work / f"r_{seq}.fit") if p.exists()), None)
    if path is None:
        raise RuntimeError(f"frame_sky: no registered sequence r_{seq} in {work}")
    log = []
    with fits.open(path, mode="update", memmap=True, do_not_scale_image_data=True) as hdul, \
            warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        frs = _frames(hdul)
        log.append(f"frames {len(frs)}  shape {frs[0].data.shape}  dtype {frs[0].data.dtype}")
        p0 = np.mean(_planes(_phys(frs[0], frs[0].data)), axis=0)
        hp = p0 - cv2.GaussianBlur(p0, (0, 0), 15)
        c0 = p0 > 0
        sig = 1.4826 * float(np.median(np.abs(hp[c0] - np.median(hp[c0]))))
        # 3 sigma, 7 px: v10 tried 2 sigma + 11 px and masked crowded fields
        # almost entirely -- NGC 869 and NGC 7078 got no correction, M 22 a wild one
        bright = cv2.dilate((hp > 3 * sig).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        B, F = [], []
        for h in frs:
            bs, fs = [], []
            for p in _planes(_phys(h, h.data)):
                b, f = _starfree_blocks(p, (p > 0) & ~bright)
                bs.append(b - np.nanmedian(b)); fs.append(f)
            B.append(bs); F.append(fs)
        B, F = np.array(B), np.array(F)                 # N, C, by, bx
        R = np.nanmedian(B, axis=0)                     # C, by, bx
        long_side = max(frs[0].data.shape[-2:])
        grow = MASK_GROW if grow_px is None else max(1, int(round(grow_px * long_side / 3840 / BLOCK)))
        subj = _subject_mask(np.nanmean(R, axis=0), grow)
        log.append(f"subject mask (data-driven, +{grow * BLOCK} px margin): "
                   f"{100 * float(subj.mean()):.0f}% of the frame")
        cat_tid = os.environ.get("FRAME_SKY_CATALOGUE_TID", "")
        if not cat_tid and SUBJECT_FROM_CATALOGUE:
            parts = [q.lower() for q in Path(work).resolve().parts]
            if "siril" in parts and len(parts) > parts.index("siril") + 1:
                cat_tid = Path(work).resolve().parts[parts.index("siril") + 1]
        if cat_tid:
            zb, what = _catalogue_subject(cat_tid, frs[0].data.shape[-2:], subj.shape)
            if zb is not None:
                subj = zb
                log.append(f"subject from the catalogue zone ({what}): {100 * float(subj.mean()):.0f}% of the frame")
            else:
                log.append(f"catalogue zone not available ({what}): the data-driven mask stays")
        amps, done = [], 0
        for fi, h in enumerate(frs):
            raw = h.data
            phys = _phys(h, raw)
            amp = []
            for c, p in enumerate(_planes(phys)):
                m = _own_sky_model(B[fi, c], F[fi, c], subj)   # v12's R test off: the washes are static too
                m -= float(np.nanmedian(m[~subj])) if (~subj).any() else 0.0
                m = np.nan_to_num(m)
                amp.append(float(np.percentile(m, 95) - np.percentile(m, 5)))
                big = cv2.resize(m.astype(np.float32), (p.shape[1], p.shape[0]),
                                 interpolation=cv2.INTER_CUBIC)
                p[...] = np.where(p > 0, p - big, 0.0)
            amps.append(amp)
            bscale = float(h.header.get("BSCALE", 1.0))
            bzero = float(h.header.get("BZERO", 0.0))
            new = (phys - bzero) / bscale
            if np.issubdtype(raw.dtype, np.integer):
                info = np.iinfo(raw.dtype)
                new = np.clip(np.rint(new), info.min, info.max)
            raw[...] = new.astype(raw.dtype)
            done += 1
        hdul.flush()
        if diag is not None:
            v = (subj * 255).astype(np.uint8)
            cv2.imwrite(str(diag.with_suffix(".mask.png")), cv2.resize(v, (v.shape[1] * 4, v.shape[0] * 4),
                                                                       interpolation=cv2.INTER_NEAREST))
    log.append("own sky removed (p95-p5), median over frames, per channel: "
               + "  ".join(f"{x:.4g}" for x in np.median(np.array(amps), 0)))
    for ln in log:
        print(f"  frame sky: {ln}")
    if diag is not None:
        diag.write_text("\n".join(log) + "\n", encoding="utf-8")
    return done, 0


# ── empirical A/B: keep the cleaning only where it measurably helps ────
#
# Owner's verdict on v15 (2026-10-23): it works very well on lone galaxies
# and clusters on plain sky and NOT on nebula fields or dense star fields,
# so it cannot be applied blindly. The pipeline stacks each eligible target
# twice -- registered frames as they are (A) and cleaned (B) -- stretches
# both masters identically, measures them, and keeps B only when it is
# clearly better and no worse anywhere.

IMPROVE = 0.90        # B must cut wash or tint by at least 10%...
TOLERANCE = 1.05      # ...and stay within 5% on wash, tint and blotchiness
SPOT_TOL = 1.15       # ...and within 15% on its deepest dip and brightest bump


def _flatten(c: np.ndarray) -> np.ndarray:
    """Subtract a degree-2 surface fitted to the faint half of 64 px block
    medians, as the chain's background extraction would. Without it the
    plain master's gradient clipped its faint sky to black, and clipped
    black has no texture, so plain scored falsely clean on blotch, dip and
    bump (NGC 884 and M 22, 2026-11-19)."""
    h, w = c.shape
    B = 64
    hb, wb = h // B, w // B
    blk = np.nanmedian(c[:hb * B, :wb * B].reshape(hb, B, wb, B), axis=(1, 3))
    yy, xx = np.mgrid[0:hb, 0:wb]
    yy = (yy + 0.5) * B / h - 0.5; xx = (xx + 0.5) * B / w - 0.5
    ok = blk <= np.nanpercentile(blk, 50)
    A = np.stack([np.ones_like(xx), xx, yy, xx * xx, xx * yy, yy * yy], -1)
    coef, *_ = np.linalg.lstsq(A[ok], blk[ok], rcond=None)
    Y, X = np.mgrid[0:h, 0:w].astype(np.float32)
    X = (X + 0.5) / w - 0.5; Y = (Y + 0.5) / h - 0.5
    surf = (coef[0] + coef[1] * X + coef[2] * Y + coef[3] * X * X
            + coef[4] * X * Y + coef[5] * Y * Y)
    return c - surf.astype(np.float32) + float(np.nanmedian(blk[ok]))


def master_preview(path: Path, params=None):
    """8-bit BGR preview of a linear master, and the stretch it used. Pass the
    first master's params to stretch the second identically."""
    d = fits.getdata(path).astype(np.float32)
    d = d if d.ndim == 3 else np.stack([d] * 3)
    d = np.stack([_flatten(c) for c in d])
    # Shared SCALE, own BLACK POINT: the cleaned master has its sky pedestal
    # removed (~0.017 lower), so the plain master's black point clipped its
    # whole background to 0 and it measured perfectly clean (M 22, 10-23).
    meds = [float(np.median(c)) for c in d]
    if params is None:
        params = [float(np.percentile(c, 99.5)) - m for c, m in zip(d, meds)]
    out = []
    for c, med, span in zip(d, meds, params):
        x = np.clip((c - med) / max(span, 1e-9), 0, None)
        out.append(np.clip(np.arcsinh(20 * x) / np.arcsinh(20), 0, 1))
    rgb = (np.stack(out, -1) * 255).astype(np.uint8)
    return rgb[..., ::-1].copy(), params


def linear_texture(off_path: Path, on_path: Path) -> tuple[dict, dict]:
    """blotch / dip / bump in the 20-80 px band on the UNSTRETCHED masters,
    both flattened the same way, on one sky mask taken from the plain one.
    Measured on the stretched previews they mostly measured WHERE the sky
    sat on the asinh curve: the cleaned sky sits at the black point where
    noise is magnified most, so it always lost (M 22, 2026-11-19: stretched
    blotch 2.8 -> 6.5, linear 0.59 -> 0.39)."""
    import cv2

    def lum(path):
        d = fits.getdata(path).astype(np.float32)
        d = d if d.ndim == 3 else d[None]
        d = np.stack([_flatten(c) for c in d]).mean(0)
        return cv2.resize(d, (d.shape[1] // 4, d.shape[0] // 4),
                          interpolation=cv2.INTER_AREA)
    a, b = lum(off_path), lum(on_path)
    sky = a <= np.percentile(a, 80)
    sky &= cv2.erode(sky.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    wt = {s: np.maximum(cv2.GaussianBlur(sky.astype(np.float32), (0, 0), s), 1e-3)
          for s in (5, 20)}

    def tex(x):
        x = np.where(sky, x, 0).astype(np.float32)
        y = (cv2.GaussianBlur(x, (0, 0), 5) / wt[5]
             - cv2.GaussianBlur(x, (0, 0), 20) / wt[20])[sky] * 1e4
        return {"blotch": float(y.std()), "dip": float(np.percentile(y, 0.5)),
                "bump": float(np.percentile(y, 99.5))}
    return tex(a), tex(b)


def decide(off: dict, on: dict) -> tuple[bool, str]:
    # A truly blank master measures as perfectly clean; never keep one.
    if on["bump"] <= 0 and on["blotch"] <= 0:
        return False, ("keep plain (cleaned master is blank or flat: "
                       f"blotch {off['blotch']:.3g}->{on['blotch']:.3g})")
    better = on["wash"] <= IMPROVE * off["wash"] or on["tint"] <= IMPROVE * off["tint"]
    worse = [k for k in ("wash", "tint", "blotch") if on[k] > TOLERANCE * off[k]]
    if on["dip"] < SPOT_TOL * off["dip"]:              # dips are negative
        worse.append("dip")
    if on["bump"] > SPOT_TOL * off["bump"]:
        worse.append("bump")
    nums = "  ".join(f"{k} {off[k]:.3g}->{on[k]:.3g}" for k in ("wash", "tint", "blotch", "dip", "bump"))
    if better and not worse:
        return True, f"KEEP cleaned: {nums}"
    why = "no 10% gain on wash or tint" if not better else "worse on " + ", ".join(worse)
    return False, f"keep plain ({why}): {nums}"
