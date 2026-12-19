#!/usr/bin/env python3
"""Star colour limit — measured on the finished frame, applied inside stars only.

WHY
===
Owner, 2026-11-24: NGC 6823, NGC 7023 and NGC 7261 have "crunchy
over-saturated stars with colour fringes". Measured on the 40-80 brightest
isolated stars of every render: the median chroma of a star's WINGS (between
half and a tenth of its peak) is 8.5 / 12.5 / 8.5 on those three, against
2.9 (M 22), 4.3 (M 63) and 5.8 (the Helix) on renders the owner holds up as
right. Core chroma is low on all of them, so what the eye reads is a pale
core inside a saturated ring.

The ring is in the data. In the LINEAR frame a star's wings are already more
coloured than its core (NGC 7023: R/G 1.16 core vs 1.40 wing on a red star),
because the PSF is not the same width in every channel. The stretch then
flattens the core toward white and leaves the wing colour standing. Nothing
upstream can take it out without also taking colour out of the nebula: a
colour-preserving stretch at full weight turned NGC 7023's blue reflection
nebula grey (frame chroma p95 4.5 -> 0.1).

WHAT
====
One number decides: the median wing chroma of the bright stars. At or below
`limit` nothing happens. Above it, chroma (CIELAB a*, b*) is scaled down
inside star footprints only, by the one factor that brings the measure to the
limit (bisection). Luminance is never touched, the sky and nebula outside the
footprints are never touched, and the hue of every pixel is kept.

The footprint is the StarNet star layer where there is one (galaxy and
nebula: it holds stars and nothing else), and a peak mask where there is not
(clusters skip StarNet; a cluster field has no nebula for the mask to catch).
"""
from __future__ import annotations

import cv2
import numpy as np

R = 14            # stamp radius, px


def _lab(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.clip(img, 0, 1).astype(np.float32), cv2.COLOR_BGR2Lab)


def _background(L: np.ndarray) -> np.ndarray:
    h, w = L.shape
    small = cv2.resize(L, (max(1, w // 8), max(1, h // 8)), interpolation=cv2.INTER_AREA)
    bgs = cv2.medianBlur((np.clip(small, 0, 1) * 255).astype(np.uint8), 9).astype(np.float32) / 255
    return cv2.resize(bgs, (w, h), interpolation=cv2.INTER_LINEAR)


def find_stars(img: np.ndarray, n: int = 80) -> list[tuple[int, int, float, float, float]]:
    """The n brightest isolated stars: (y, x, peak, r50, r10) on the frame's
    luminance above its local background."""
    L = img.mean(axis=2)
    hp = L - _background(L)
    sm = cv2.GaussianBlur(hp, (0, 0), 1.0)
    mx = cv2.dilate(sm, np.ones((11, 11), np.uint8))
    pk = (sm == mx) & (sm > 0.06)
    pk[:R + 1] = pk[-R - 1:] = False
    pk[:, :R + 1] = pk[:, -R - 1:] = False
    ys, xs = np.nonzero(pk)
    order = np.argsort(-sm[ys, xs])[: 2 * n]
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    rr = np.hypot(yy, xx)
    out = []
    for i in order:
        y, x = int(ys[i]), int(xs[i])
        p = hp[y - R:y + R + 1, x - R:x + R + 1]
        peak = float(p[R - 1:R + 2, R - 1:R + 2].max())
        if peak <= 0.05 or p[rr > 6].max() > 0.6 * peak:      # a neighbour in the stamp
            continue
        prof = np.array([p[(rr >= k - 0.5) & (rr < k + 0.5)].mean() for k in range(R + 1)])
        prof = np.maximum.accumulate(prof[::-1])[::-1]
        def rad(fr):
            idx = np.nonzero(prof < fr * peak)[0]
            return float(idx[0]) if idx.size else float(R)
        out.append((y, x, peak, rad(0.5), rad(0.1)))
        if len(out) >= n:
            break
    return out


def wing_chroma(img: np.ndarray, stars) -> tuple[float, float]:
    """Median (wing chroma, core chroma) over the stars, on stamps only."""
    if not stars:
        return 0.0, 0.0
    L = img.mean(axis=2)
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    rr = np.hypot(yy, xx)
    wings, cores = [], []
    for y, x, peak, r50, r10 in stars:
        st = img[y - R:y + R + 1, x - R:x + R + 1]
        lab = _lab(st)
        C = np.hypot(lab[..., 1], lab[..., 2])
        p = L[y - R:y + R + 1, x - R:x + R + 1]
        p = p - float(np.median(p[rr > R - 2]))
        wing = C[(rr > r50) & (rr <= r10) & (p > 0.1 * peak)]
        core = C[rr <= max(r50 - 0.5, 1.0)]
        if wing.size >= 4:
            wings.append(float(np.median(wing)))
            cores.append(float(np.median(core)))
    if not wings:
        return 0.0, 0.0
    return float(np.median(wings)), float(np.median(cores))


def _significance_mask(x: np.ndarray, floor: float, sigma: float) -> np.ndarray:
    """0 below 3 sigma above `floor`, 1 from 6 sigma, smooth between, then
    feathered OUTWARD only (max with a blur) so a wing is covered and no
    star's own value is lowered."""
    t = np.clip((x - floor - 3.0 * sigma) / max(3.0 * sigma, 1e-6), 0.0, 1.0)
    m = t * t * (3.0 - 2.0 * t)
    return np.maximum(m, cv2.GaussianBlur(m, (0, 0), 2.0)).astype(np.float32)


def mask_from_layer(stars_layer: np.ndarray) -> np.ndarray:
    """Footprint from StarNet's star layer: what stands clearly above the
    layer's own noise carpet. The carpet covers most of the frame at a
    non-zero level, so it is measured as a level plus a spread — a threshold
    on the raw value put 55% of NGC 7023's frame inside the 'stars'."""
    sg = stars_layer.mean(axis=2)
    lit = sg[sg > 0]
    if lit.size == 0:
        return np.zeros(sg.shape, np.float32)
    med = float(np.median(lit))
    mad = 1.4826 * float(np.median(np.abs(lit - med)))
    return _significance_mask(sg, med, max(mad, 1e-4))


def mask_from_peaks(img: np.ndarray) -> np.ndarray:
    """Footprint with no star layer (clusters): luminance standing above the
    ~70 px local background by 3-6 sigma of the fine-scale noise."""
    L = img.mean(axis=2)
    hp = L - _background(L)
    fine = hp - cv2.GaussianBlur(hp, (0, 0), 3.0)
    s = 1.4826 * float(np.median(np.abs(fine - np.median(fine))))
    return _significance_mask(hp, float(np.median(hp)), max(s, 1e-4))


def as_shipped(img: np.ndarray, quality: int = 95) -> np.ndarray:
    """The frame as the JPEG that ships. The measure is calibrated on shipped
    JPEGs, and JPEG's chroma subsampling mixes a star's core and wing colour:
    NGC 7023 reads wing 13.9 / core 1.3 on the float frame and 11.5 / 3.6 in
    its JPEG. The eye sees the JPEG."""
    ok, buf = cv2.imencode(".jpg", (np.clip(img, 0, 1) * 255).astype(np.uint8),
                           [cv2.IMWRITE_JPEG_QUALITY, quality])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR).astype(np.float32) / 255.0


def scale_chroma(img: np.ndarray, mask: np.ndarray, k: float) -> np.ndarray:
    lab = _lab(img)
    g = (1.0 - (1.0 - k) * mask)[..., None]
    lab[..., 1:] *= g
    out = np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2BGR), 0, 1)
    # Outside the footprint the pixel is returned exactly: the Lab round trip
    # alone moves near-black values by ~1e-4 and clips some to 0, which QC
    # B1b counted as 0.3% more pure-black pixels on NGC 7261.
    return np.where(mask[..., None] > 0, out, img).astype(img.dtype)


def limit(img: np.ndarray, mask: np.ndarray, max_wing: float, log=print, reach: bool = False) -> np.ndarray:
    """Bring the bright stars' median wing chroma down to `max_wing`, inside
    `mask` only. Returns img unchanged when it is already at or below.

    reach (owner 2026-12-13, M 39 / M 46 "too far from NGC 752"): the footprint is the stars' wings out to ~1.5x the
    median star radius, but a hot star's blue glow reaches further, so on M 46 the limit hit its x0.05 floor and still
    left wing chroma 11.2 against its 6.5 target. With reach the footprint widens (x2, x3) until the target is met."""
    shipped = as_shipped(img)
    stars = find_stars(shipped)
    w0, c0 = wing_chroma(shipped, stars)
    cover = 100 * float((mask > 0.5).mean())
    if len(stars) < 10 or w0 <= max_wing:
        log(f"  star colour: wing chroma {w0:.2f} (core {c0:.2f}, {len(stars)} stars) "
            f"<= {max_wing:.2f} — left alone")
        return img
    # BRIGHT STARS ONLY: the defect was crunchy colour round bright, white-cored
    # stars, and that is the population measured above. The mask covered every
    # faint star too, and in a Milky Way field the field's colour IS thousands of
    # faint stars: IC 1287's colour 5.75 -> 7.70 with the limit off (2026-11-25,
    # owner: "bright stars only"). So the cut applies to stars at least as bright as
    # the faintest measured one, out to their wings, and to nothing fainter.
    L = img.mean(axis=2)
    sm = cv2.GaussianBlur(L - _background(L), (0, 0), 1.0)
    peak_min = min(s[2] for s in stars)
    rw0 = int(np.ceil(1.5 * float(np.median([s[4] for s in stars])))) + 2
    cores = (sm >= peak_min).astype(np.uint8)
    mask0, cover_all = mask, cover
    for widen in ((1, 2, 3) if reach else (1,)):
        rw = rw0 * widen
        bright = cv2.dilate(cores, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rw + 1, 2 * rw + 1)))
        bright = np.maximum(bright.astype(np.float32),
                            cv2.GaussianBlur(bright.astype(np.float32), (0, 0), max(rw / 3.0, 1.0)))
        mask = (mask0 * np.clip(bright, 0, 1)).astype(np.float32)
        cover = 100 * float((mask > 0.5).mean())
        log(f"  star colour: bright stars only (peak >= {peak_min:.3f}, wings {rw} px): "
            f"footprint {cover_all:.2f}% -> {cover:.2f}% of the frame")
        # Chroma scaled inside the mask scales the stamps' chroma almost in
        # proportion, so start there and correct twice on the shipped measure.
        k_next = max_wing / w0
        for _ in range(3):
            k = k_next
            out = scale_chroma(img, mask, k)
            w, c1 = wing_chroma(as_shipped(out), stars)
            if abs(w - max_wing) < 0.05:
                break
            k_next = float(np.clip(k * max_wing / max(w, 1e-6), 0.05, 1.0))
        if w <= max_wing + 0.25:
            break
        if reach and widen < 3:
            log(f"  star colour: wing {w:.2f} still over {max_wing:.2f} at wings {rw} px -- widening the footprint")
    log(f"  star colour: wing chroma {w0:.2f} > {max_wing:.2f} ({len(stars)} stars) — "
        f"star chroma x{k:.2f} inside {cover:.2f}% of the frame; "
        f"wing {w0:.2f} -> {w:.2f}, core {c0:.2f} -> {c1:.2f}")
    return out


def scale_layer(stars_layer: np.ndarray, k: float, log=print) -> np.ndarray:
    """EVERY star's colour pushed back by one factor (owner 2026-12-06, M 31: "keep the crazy star colors, I just
    want them to be pushed back slightly" -- limit_layer() reaches only the ~80 brightest stars, the population it
    measures, so the thousands of fainter coloured stars never moved). Each star-layer pixel moves toward its own
    grey (mean of its channels, so its brightness is kept) by k; the galaxy under the stars is a different layer
    and is never touched. k = 1 returns the layer unchanged."""
    if k >= 1.0 or float(stars_layer.max()) <= 0:
        return stars_layer
    grey = stars_layer.mean(axis=2, keepdims=True)
    log(f"  star colour (whole star layer): every star's colour x{k:g} toward its own grey")
    return np.clip(grey + k * (stars_layer - grey), 0, 1).astype(stars_layer.dtype)


def limit_layer(base: np.ndarray, stars_layer: np.ndarray, max_wing: float, log=print) -> np.ndarray:
    """STAR-LAYER-ONLY colour limit (owner 2026-11-26: "Star color limit should be a star
    only process"; candidate, uniform_noise --star-colour-layer, off by default).

    The same measure as limit() -- the bright stars' median wing chroma on the shipped
    JPEG of the SCREENED frame, the number the owner approved at 6.5 -- but the cut is
    made in the star layer before it is screened on: every star-layer pixel inside the
    bright-star footprint moves toward its own grey by one factor (its brightness kept),
    so the nebula or galaxy under and around a star is never touched. If the wings still
    read above the limit with the star layer fully grey, the rest is the subject's own
    colour under the star and is left alone (logged)."""
    if float(stars_layer.max()) <= 0:
        return stars_layer

    def comp(st: np.ndarray) -> np.ndarray:
        return np.clip(1.0 - (1.0 - base) * (1.0 - st), 0, 1)

    shipped = as_shipped(comp(stars_layer))
    found = find_stars(shipped)
    w0, c0 = wing_chroma(shipped, found)
    lay0, _ = wing_chroma(as_shipped(np.clip(stars_layer, 0, 1)), found)
    if len(found) < 10 or w0 <= max_wing:
        log(f"  star colour (star layer): wing chroma {w0:.2f} (core {c0:.2f}, {len(found)} stars) "
            f"<= {max_wing:.2f} — left alone")
        return stars_layer
    # bright stars only, the population measured (as limit())
    img = comp(stars_layer)
    L = img.mean(axis=2)
    sm = cv2.GaussianBlur(L - _background(L), (0, 0), 1.0)
    peak_min = min(s[2] for s in found)
    rw = int(np.ceil(1.5 * float(np.median([s[4] for s in found])))) + 2
    bright = cv2.dilate((sm >= peak_min).astype(np.uint8),
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rw + 1, 2 * rw + 1)))
    bright = np.maximum(bright.astype(np.float32),
                        cv2.GaussianBlur(bright.astype(np.float32), (0, 0), max(rw / 3.0, 1.0)))
    m = (mask_from_layer(stars_layer) * np.clip(bright, 0, 1)).astype(np.float32)[..., None]
    # toward the LUMINANCE-weighted grey (BGR: 0.114 B + 0.587 G + 0.299 R), so a star's perceived
    # brightness is kept exactly: the plain channel mean made blue stars brighter (green rose; the
    # owner saw one in IC 1287, L* +1.8, 2026-11-27)
    grey = (0.114 * stars_layer[..., 0:1] + 0.587 * stars_layer[..., 1:2] + 0.299 * stars_layer[..., 2:3])

    def scaled(k: float) -> np.ndarray:
        return (grey + (stars_layer - grey) * (1.0 - (1.0 - k) * m)).astype(np.float32)

    lo, hi = 0.0, 1.0
    w_lo, _ = wing_chroma(as_shipped(comp(scaled(0.0))), found)
    if w_lo > max_wing:
        k, w = 0.0, w_lo
        note = f"; the rest ({w_lo:.2f}) is the subject's own colour under the stars, left alone"
    else:
        note = ""
        for _ in range(12):                      # bisection: wing chroma rises with k
            mid = 0.5 * (lo + hi)
            wm, _ = wing_chroma(as_shipped(comp(scaled(mid))), found)
            if wm > max_wing:
                hi = mid
            else:
                lo = mid
            if hi - lo < 0.01:
                break
        k = lo
        w, _ = wing_chroma(as_shipped(comp(scaled(k))), found)
    out = scaled(k)
    lay1, _ = wing_chroma(as_shipped(np.clip(out, 0, 1)), found)
    log(f"  star colour (star layer only): wing chroma {w0:.2f} > {max_wing:.2f} ({len(found)} stars) — "
        f"star-layer colour x{k:.2f} inside {100 * float((m[..., 0] > 0.5).mean()):.2f}% of the frame; "
        f"screened wing {w0:.2f} -> {w:.2f}; the star layer's own wing {lay0:.2f} -> {lay1:.2f}{note}")
    return out


def cap_wings(stars_layer: np.ndarray, margin: float, sigma: float = 4.0, log=print) -> np.ndarray:
    """A star's wing may not be more saturated than its own core + `margin` (owner 2026-12-07, M 33's blue star: "It
    has some weird halo"; candidate, uniform_noise --star-wing-cap, off by default). Star layer only.

    StarNet's wing of a bright blue star read 0.07/0.16/0.95 round a 0.84/0.88/1.00 core: the blue light spreads wider
    than red and green (a chromatic halo), so the wing is far more saturated than any star's own colour. Each pixel's
    saturation (max-min)/max is capped at its core's -- the L^4-weighted average saturation within `sigma` px, so the
    core dominates -- plus `margin`, moving toward its own luminance grey (brightness kept). A wing that matches its
    core is untouched, so star colour is kept (M 33: median star-pixel chroma 0.042 -> 0.041)."""
    Yw = np.array([0.114, 0.587, 0.299], np.float32)          # BGR luminance weights
    st = stars_layer.astype(np.float32)
    Ly = st @ Yw
    s = (st.max(axis=2) - st.min(axis=2)) / np.maximum(st.max(axis=2), 1e-6)
    w = np.power(np.clip(Ly, 0, 1), 4)
    den = cv2.GaussianBlur(w, (0, 0), sigma)
    sc = cv2.GaussianBlur(s * w, (0, 0), sigma) / np.maximum(den, 1e-12)
    smax = np.where(den > 1e-7, sc + margin, 1.0)
    f = np.clip(smax / np.maximum(s, 1e-6), 0, 1)[..., None]
    out = np.clip(Ly[..., None] + f * (st - Ly[..., None]), 0, 1).astype(np.float32)
    log(f"  star wings: saturation capped at the core's +{margin:.2f} on {np.mean(f[..., 0] < 0.999):.2%} of the frame "
        f"({np.mean(np.abs(out - st).max(axis=2) > 0.02):.2%} moved > 0.02)")
    return out
