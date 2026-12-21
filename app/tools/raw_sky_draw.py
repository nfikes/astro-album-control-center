#!/usr/bin/env python3
"""The raw sky's last step: one curve, the same everywhere, from summed light to the picture (see raw_sky.py).

Nothing here looks at a photo or at a neighbour: a pixel's brightness and colour follow from its light alone, so the same
star looks the same wherever it was photographed, in however many subs. What differs from place to place is only how deep
the sky is, and that shows as grain; where the grain would show more than GRAIN it is drawn back, by exactly as much as
the section's own weight says is noise. Stars and structure above the noise pass untouched; nothing is added.

The stars are taken out whole before the grain step and put back after it (owner 12-15: "stars look like eyeballs").
Drawn back plane by plane, a star came back as its broad blob: faint stars bloated, and the colour half spread a star's
colour into a ring round a white core. A star is found by its own significance (stars_apart), so nothing else changes.
"""
from __future__ import annotations

import hashlib
import inspect
import math
import os
import sys
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent)]
import dome_match as DM  # noqa: E402
import raw_sky_add as A  # noqa: E402

T, K = A.T, A.K
PAD = 32                                       # a section is drawn with its neighbours' edge, so the grain step has no seam
GAIN = 0.55                                    # display units (0-1) for light 1.0, before the curve bends
BEND = 1.15                                    # x / (1 + BEND x)
# The sky's own level on screen. 0 since 2026-12-14: a raised floor on photographed sky alone drew every frame as a grey
# box on the black around it and on the sky-subtracted photos under it (owner 12-14: "I looked at the sky dome and it
# looks very weird"; it was 0.0575).
SKY = np.array([0.0, 0.0, 0.0], np.float32)
GRAIN = 4.5 / 255
COLOUR = 0.55                                  # light has its colours further apart than a screen's values: x^(1/2.2) brings c to c / 2.2
NOISE = (0.60, 0.30, 0.135, 0.070, 0.036, 0.018, 0.009)  # one pixel's noise in each detail plane (blank sky; the last two halve on)
LP_SHARE = 1.0
FLOOR = 1.0                                    # the weight that counts as photographed: about one 20 s sub of an ordinary night
THIN = 0.4                                     # under this share of FLOOR a place is not shown at all, then it fades in (smoothstep) to
                                               # FLOOR. Owner 12-15: lit tree trunks low in the south came from the faded edges of a few
                                               # subs (weight 0.3) drawn at full brightness, see-through; ~2% of the covered sky is that thin
STAR_Z = 5.0                                   # a star: its 1.5 px matched-filter peak this many of the sky's own noise widths up
# Owner 2026-12-16: "I also see way less stars in the dome itself ... I know for a fact that the middle of the milkyway is
# filled with stars." The noise width above was the section's own spread, and in a crowded field the stars ARE the
# spread: Sagittarius' star cloud read 4.7x its noise, Scutum 2.3x, and the detector found 307 and 284 of the 553 and 529
# Gaia stars (G < 15) there; the rest became sky and the grain step took them. A star is now ALSO a peak STAR_Z widths
# of the matched filter's real noise (NOISE_G, from the weights; the quietest quarter of 60 sections) that is compact
# (1.5 px response > SHARP x the 3 px one: a point, not a nebula's ripple): 429 and 426 Gaia stars; M 42's nebula, all
# texture, 199 -> 215 stars only. Everything found before is still found.
NOISE_G, SHARP = 0.293, 1.8
# The same message: stars are "getting washed out". The curve bends the sky's light, and a star on bright sky was bent
# with it: on the Milky Way's 0.3-0.4 display the curve's slope is 0.4, so its stars kept 40 % of the contrast they
# have on dark sky. Stars are now screened over the bent sky (1 - (1 - sky)(1 - star), as a starless picture and its
# stars are put back together): on dark sky the same as before, on bright sky the star keeps its own height.
STAR_SCREEN = True
R0, R_GROW, R_MAX = 2.5, 1.5, 16               # its reach in px: R0 at STAR_Z, + R_GROW per doubling of its peak
STAR_K = 1.5                                   # a star pixel counts by what stands above its own noise (the wing under it is sky)
STAR_CK = 3.0                                  # a star's colour at full strength from this many noise widths up (fainter: noise)
STAR_COLOUR = 1.5                              # a star's colour is its own, averaged over this many px
BG_SIGMA = 6.0                                 # the sky under a star: the light round it, star pixels left out
# Owner 12-16: "parts of the sky dome look dusty or highly blotchy which is not at all what the photos look like".
# Measured on 13 sections (Sgr star cloud, Scutum, the Sgr dark lanes at weight 3, M 8/16/17/20/27/31/42, Veil, IC 1396,
# NGC 7000; experiments/dome_capture/blotch_measure.py): three causes, each fixed where it starts.
STAR_SMOOTH = 0.7                              # (1) a star was cut pixel by pixel at 1.5 noise widths: its faint wing went
STAR_SURE = 2.0                                #     to nothing and it came out ragged and square, its ring 4-13/255 under the
                                               #     raw's. Now: the star lightly smoothed, then faded by ITS OWN signal over
                                               #     STAR_SURE of that smoothed noise. Ring within 1.4/255 of the raw everywhere,
                                               #     roundness 0.29-0.49 -> 0.21-0.38.
FINE_MAX = None                                # owner 12-17 ("flaky" stars; NGC 6603 "just looks like dusty cloud when there are
                                               # supposed to be thousands of stars"): the sky's 1-2 px planes are cut at up to
                                               # 4.5 noise widths (strength), so a star below STAR_Z loses its point and its
                                               # 4-32 px remains stand as blobs. A number caps that depth on the LIGHT only
                                               # (colour keeps its own); None = as before. experiments/dome_capture/faint_star_check.py
# Owner 12-17 on the NGC 6603 trial (FINE_MAX 1.0-1.5 with a sky floor): "The second trial image has weird black spots."
# The cut on the 1-2 px planes keeps what stands past it on BOTH sides; lowered, it let the rare deep negative noise
# through as lone near-black pixels on the smooth floor (dark pits 8/255 down: 572 -> 11,678 per sq deg at 1.0), where the
# album shows soft grain on both sides. At 1-2 px the sky's only real detail is stars, which are light, so True keeps the
# lowered cut on the light side and the full cut on the dark side. False = both sides alike (as before).
FINE_DARK = False
MID_SOFT = 9.0                                 # (2) the sky's 4-32 px planes were cut hard: what passed stood alone as smudges
                                               #     and holes (the "dust"). There a plane is now scaled by its signal-to-noise
                                               #     (p^3 / (p^2 + MID_SOFT * lim)), never cut: blob kurtosis 37.8 -> 7.5 at
                                               #     weight 3, dark pits 531 -> 111 in Scutum. The 1-2 px planes keep the hard cut:
                                               #     scaled, their negative noise clips to black pepper on the 0 sky.
COLOUR_LEVELS, COARSE_K = 7, 3.0               # (3) colour noise past 32 px was never touched: brown and purple patches where
                                               #     few subs reach (chroma 1.05 -> 0.21 at weight 3). The two new planes cut at
                                               #     most COARSE_K noise widths, so a nebula's colour stays (M 20: 0.6/255 at most).


# Owner 2026-12-17: "When actual photos are crisp. It seems like the dome rendering seems to be off." The same 1,050 stars
# (D50 G 9-13, alone; 7 album fields) are 10.9" wide at half height in the summed light, 18.2" through the curve, 19.6"
# drawn, 15.0" in the album photos (experiments/dome_capture/star_width.py): the curve lifts a star's wing more than its
# core, so it widens it. A star is now drawn at its own height, curve(peak), with the shape of its own light raised to
# STAR_Q (1: the light's own shape; smaller: towards the curve's), and never wider than the curve draws it. The peak a
# pixel answers to is the brightest light near it less a Gaussian of the distance (STAR_PEAK_R px): a flat "brightest
# within 3 px" left a ring of specks at 4 px round bright stars, where the wing suddenly answered to itself again: a faint star sits where the curve is still straight, and its
# own shape to a power under 1 would widen it (trial: STAR_Q 0.7 alone lost 20 Gaia stars and added 2.7 % peaks with no
# Gaia star). None: as before. Trial (experiments/dome_capture/star_tone_trial.py, speck_check.py against full Gaia DR3):
# 0.8 draws the stars 1.03x the photos' width (was 1.34x), Gaia stars shown 21,091 -> 21,111, specks beside bright stars
# 42 -> 58 in 5 sections at the same share of peaks (11 %); the owner chose it (12-17: "I'd like the dome to be closer to
# the album photo ... I just don't like the way it makes the stars look weird when they look perfectly fine in the album
# photos"). Gate: experiments/dome_capture/crisp_gate.py.
STAR_Q = 0.8
STAR_PEAK_R = 3.0
# Which peak a pixel answers to. "gauss": the brightest light near it less a Gaussian of the distance (peak_seen). The
# whole-dome bake at 0.8 with it (add_1217/crisp/crisp_gate.json) lost 4-8 Gaia stars in 28 crowded sections (140 gained):
# a faint star beside a brighter one answered to the brighter one and was drawn as its wing. "climb": the peak of the
# star the pixel belongs to, reached by stepping uphill on the light smoothed to a star's size (CLIMB_SIGMA px), so a
# faint star keeps its own height and a noise bump smaller than a star climbs on into its star (peak_climb).
STAR_PEAK = "gauss"
CLIMB_SIGMA = 1.2


def peak_seen(Ys, s):
    """Per pixel, max over y of Ys(y) x exp(-|x - y|^2 / 2 s^2): a parabola dilation in log light, rows then columns."""
    L = np.log(np.maximum(Ys, 1e-12)).astype(np.float32)
    for ax in (0, 1):
        out = L.copy()
        for d in range(1, int(3 * s) + 1):
            pen = np.float32(d * d / (2 * s * s))
            out = np.maximum(out, np.maximum(np.roll(L, d, ax), np.roll(L, -d, ax)) - pen)
        L = out
    return np.exp(L)


def peak_climb(Ys, s):
    """Per pixel, the height of the star it belongs to: step to the brightest of the 3 x 3 neighbours on Ys smoothed by
    a Gaussian of s px until no neighbour is brighter (pointer jumping, 2^11 steps), then take Ys's brightest pixel
    within 1 px of that summit."""
    h, w = Ys.shape
    S = cv2.GaussianBlur(Ys.astype(np.float32), (0, 0), s)
    P = np.pad(S, 1, mode="edge")
    ii, jj = np.mgrid[0:h, 0:w]
    best, bv = ii * w + jj, S.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                v = P[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
                m = v > bv
                bv = np.where(m, v, bv)
                best = np.where(m, np.clip(ii + dy, 0, h - 1) * w + np.clip(jj + dx, 0, w - 1), best)
    nxt = best.ravel()
    for _ in range(11):
        nxt = nxt[nxt]
    top = cv2.dilate(Ys.astype(np.float32), np.ones((3, 3), np.uint8))
    return top.ravel()[nxt].reshape(h, w)


def star_tone(Ys):
    """A star's display brightness from its light: curve(Ys) when STAR_Q is None, else the lesser of that and
    curve(its peak) x (Ys/peak)^STAR_Q."""
    c = curve(Ys)
    if STAR_Q is None:
        return c
    A = peak_climb(Ys, CLIMB_SIGMA) if STAR_PEAK == "climb" else peak_seen(Ys, STAR_PEAK_R)
    return np.minimum(c, curve(A) * np.clip(Ys / np.maximum(A, 1e-12), 0, 1) ** STAR_Q)


# Owner 2026-12-17: "spots that should have way more stars". The subs kept out of the sky for their sky give their stars
# (raw_sky_add.STARS): below a star's size the section is the weighted mean of both sums, above it the usable subs' alone.
STAR_FINE = 2.5                                # px: the split, a Gaussian this wide (a star's own width is ~1.75 px)


def curve(x):
    return np.where(x > 0, x / (1 + BEND * np.maximum(x, 0)), x)


def light(key, filters=("IRCUT", "LP"), suffix=""):
    """(mean light, weight) of one section with both filters, or None. suffix=raw_sky_add.STARS: the stars-only sum."""
    m, w = None, None
    for f in filters:
        p = A.Sections.file(f + suffix, key)
        if not p.exists():
            continue
        z = np.load(p)
        a, b = z["m"].astype(np.float32), z["w"].astype(np.float32) * (LP_SHARE if f == "LP" else 1)
        if m is None:
            m, w = a * b[..., None], b
        else:
            m, w = m + a * b[..., None], w + b
    if m is None or w.max() <= 0:
        return None
    return m / np.maximum(w, 1e-9)[..., None], w


def around(key, get):
    """The section with PAD pixels of what lies next to it on its face."""
    f, tx, ty = key
    n = 2 ** K
    M, W = np.zeros((T + 2 * PAD, T + 2 * PAD, 3), np.float32), np.zeros((T + 2 * PAD, T + 2 * PAD), np.float32)
    for j in (-1, 0, 1):
        for i in (-1, 0, 1):
            if not (0 <= tx + i < n and 0 <= ty + j < n):
                continue
            g = get((f, tx + i, ty + j))
            if g is None:
                continue
            ys = (slice(T - PAD, T), slice(0, T), slice(0, PAD))[j + 1]
            xs = (slice(T - PAD, T), slice(0, T), slice(0, PAD))[i + 1]
            yd = (slice(0, PAD), slice(PAD, PAD + T), slice(PAD + T, None))[j + 1]
            xd = (slice(0, PAD), slice(PAD, PAD + T), slice(PAD + T, None))[i + 1]
            M[yd, xd], W[yd, xd] = g[0][ys, xs], g[1][ys, xs]
    return M, W


def _ell(n: int):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))


def stars_apart(Y, have, sig):
    """(F the stars' soft footprint 0-1, bg the sky under them, free the starless sky) of luminance Y; sig = one pixel's
    noise. A star is a 1.5 px matched-filter peak STAR_Z noise widths up; its reach is round and grows with its peak."""
    bg = Y
    for j in range(4):
        bg = DM.atrous(bg, j)
    for _ in range(2):                                   # the second pass takes the sky from round the stars only
        d = np.where(have, Y - bg, 0).astype(np.float32)
        b1 = cv2.GaussianBlur(d, (0, 0), 1.5)
        g = b1 / np.maximum(sig, 1e-9)
        q = g[have][::3]
        z = g / (1.4826 * float(np.median(np.abs(q - np.median(q)))) + 1e-9)
        point = (g > STAR_Z * NOISE_G) & (b1 > SHARP * np.maximum(cv2.GaussianBlur(d, (0, 0), 3.0), 1e-12))
        fp8 = np.zeros(z.shape, np.uint8)
        for yy, xx in zip(*np.nonzero((z >= cv2.dilate(z, _ell(5))) & ((z > STAR_Z) | point))):
            cv2.circle(fp8, (int(xx), int(yy)), int(round(min(R_MAX, R0 + R_GROW * math.log2(max(z[yy, xx], STAR_Z) / STAR_Z)))), 1, -1)
        fp = fp8.astype(np.float32)
        free = have * (1 - fp)
        wsum = cv2.GaussianBlur(free, (0, 0), BG_SIGMA)
        bg = np.where(wsum > 1e-3, cv2.GaussianBlur(np.where(have, Y, 0) * free, (0, 0), BG_SIGMA) / np.maximum(wsum, 1e-6),
                      cv2.GaussianBlur(np.where(have, Y, 0), (0, 0), BG_SIGMA * 3)).astype(np.float32)
    F = np.clip(cv2.GaussianBlur(fp, (0, 0), 0.8) * 1.6, 0, 1) * have
    return F.astype(np.float32), bg, free.astype(np.float32)


def fine_from_stars(M, W, Mh, Wh):
    """(light, weight below a star's size): the usable subs' broad light; finer than STAR_FINE the weighted mean of both
    sums. Each sum is split over where it holds light only, so an edge of either makes no step."""
    def fine(a, w):
        c = (w > 0).astype(np.float32)
        den = cv2.GaussianBlur(c, (0, 0), STAR_FINE)
        return a - cv2.GaussianBlur(a * c[..., None], (0, 0), STAR_FINE) / np.maximum(den, 1e-6)[..., None]
    share = np.where(W > 0, Wh / np.maximum(W + Wh, 1e-9), 0).astype(np.float32)
    return (M + share[..., None] * (fine(Mh, Wh) - fine(M, W))).astype(np.float32), (W + np.where(W > 0, Wh, 0)).astype(np.float32)


# Owner 2026-12-17/18 on NGC 6603: "It almost looks like the sky dome is overprocessed", "the whole frame is murky and not
# crisp at all", then, shown the summed light through the curve alone beside the album render: "I want plain sum 3x with
# minimal cleanup." The summed light is as sharp as the album (isolated Gaia stars 13.7" vs 13.7", round, their colour, no
# faint cliff; experiments/dome_capture/crisp_probe.py); the star split, grain and mid cuts and star tone of draw() made it
# soft blobs, merged pairs and lost faint stars. PLAIN draws the light through the same curve with only an even,
# depth-aware garrote on the finest planes (PLAIN_K noise widths on the light's 1-2 px, PLAIN_CK on the colour's 1-8 px),
# no star split, no region treated apart. False = draw() as before.
# Measured 12-18 at NGC 6603 (isolated Gaia stars; album 13.65", grain 3.16) and the thin Sgr lanes (weight ~3):
#   PLAIN_K 0     13.65", grain 6.1, every faint star; grain stays Gaussian (kurtosis ~0) on thin sky: no dust
#   PLAIN_K 0.5   13.76", grain 5.4;  PLAIN_K 1.0  14.05", grain 4.6, and thin sky gets lone black dots (pits 12k -> 5k
#                 of them standing alone, as the garrote takes the grain round them)
#   PLAIN_DARK 3  dots gone, but stars 14.77": it also takes the dark ring that makes a star sharp
# Owner 12-18: "The dome is a fundamentally different beast than the main photos. So we want to not over process it
# anywhere because of how dynamic it's subs can be." So the light is left alone (PLAIN_K 0) and only the colour
# speckle of the 1-8 px colour planes is cut (PLAIN_CK).
# Owner 12-18, shown the Sagittarius star cloud 2 x 2 deg both ways (experiments/dome_capture/large_section.py): "Yes it
# does look much better, get it done overnight." PLAIN is the dome's draw from then on; draw() stays for the trials.
PLAIN = True
PLAIN_K = 0.0
PLAIN_CK = 1.5
# The sky floor PLAIN adds after the curve (draw() keeps SKY = 0): 31/255, the album's own dark sky being 33-39/255 at
# NGC 6603. With no floor half the grain clipped to black there (31.8 % pure black): the "dusty" look of 12-17. Where the
# raw sky ends the floor fades out with the coverage (FADE_DEG), as the light does.
PLAIN_SKY = 0.12
# Owner 12-17 on the first un-dust trial: "The second trial image has weird black spots." The same in PLAIN on thin sky:
# the garrote takes the small dips and leaves the rare deep ones standing alone as black dots. At 1-2 px the sky's only
# real detail is stars (always above the sky), so the dark side takes PLAIN_DARK noise widths; None = as the light side.
PLAIN_DARK = None


def draw_plain(M, W, floor: float, Wf=None):
    """draw() for PLAIN: the summed light through the curve, an even garrote on its finest planes, the sky floor."""
    have = W > 0
    x = np.where(have[..., None], M * GAIN, 0).astype(np.float32)
    Y = x.mean(-1)
    sig = GAIN / np.sqrt(np.maximum(W, 1e-6)) / math.sqrt(2)
    sigf = sig if Wf is None else GAIN / np.sqrt(np.maximum(Wf, 1e-6)) / math.sqrt(2)

    def garrote(a, k, levels, dark=None):
        c, out = a, 0
        for j in range(levels):
            s = DM.atrous(c, j)
            p = c - s
            lim = (k * (sigf if j < 2 else sig) * NOISE[j]) ** 2
            if dark is not None:
                lim = np.where(p < 0, (dark * sigf * NOISE[j]) ** 2, lim)
            out = out + p * np.maximum(0, 1 - lim / np.maximum(p * p, 1e-12))
            c = s
        return out + c
    Yq = garrote(Y, PLAIN_K, 2, PLAIN_DARK) if PLAIN_K > 0 else Y
    col = x - Y[..., None]
    colq = np.stack([garrote(col[..., c], PLAIN_CK, 4) if PLAIN_CK > 0 else col[..., c] for c in range(3)], -1)
    colq -= colq.mean(-1, keepdims=True)
    cy = curve(Yq)
    s = np.where(np.abs(Yq) > 1e-4, cy / np.where(np.abs(Yq) > 1e-4, Yq, 1), 1.0)
    out = (Yq[..., None] + COLOUR * colq) * s[..., None] + PLAIN_SKY
    over = out.max(-1)
    k = np.clip((over - 1) / np.maximum(over - out.mean(-1), 1e-4), 0, 1)[..., None]
    out = out * (1 - k) + out.mean(-1, keepdims=True) * k
    t = np.clip((W / floor - THIN) / (1 - THIN), 0, 1)
    return np.clip(out, 0, 1), t * t * (3 - 2 * t)


def draw(M, W, floor: float, Wf=None):
    """Light and weight -> (rgb 0-1, coverage 0-1). `floor` = the weight at which a place counts as photographed.
    Wf: the weight below a star's size when the stars-only sum adds to it (fine_from_stars); None = W."""
    if PLAIN:
        return draw_plain(M, W, floor, Wf)
    have = W > 0
    x = M * GAIN
    Y = x.mean(-1)
    sig = GAIN / np.sqrt(np.maximum(W, 1e-6)) / math.sqrt(2)   # of the mean of three colours, as light
    sigf = sig if Wf is None else GAIN / np.sqrt(np.maximum(Wf, 1e-6)) / math.sqrt(2)
    F, bg, free = stars_apart(Y, have, sigf)
    Ysky = np.where(have, Y * (1 - F) + bg * F, 0).astype(np.float32)
    Ystar = (Y - bg) * F
    Ys = cv2.GaussianBlur(Ystar, (0, 0), STAR_SMOOTH)
    ss = sigf * 0.5 / (math.sqrt(math.pi) * STAR_SMOOTH)       # one pixel's noise after that smoothing
    Ystar = np.maximum(Ys, 0) * Ys * Ys / (Ys * Ys + (STAR_SURE * ss) ** 2 + 1e-12)
    slope = 1 / (1 + BEND * np.maximum(cv2.GaussianBlur(Ysky, (0, 0), 1.2), 0)) ** 2

    def strength(s):
        need = np.clip(s * slope * NOISE[0] * 1.25 / GRAIN, 0, 20)
        return np.where(need > 1, 1.2 + 1.1 * np.log2(np.maximum(need, 1)), 0).clip(0, 4.5) * np.clip((need - 0.8) / 0.4, 0, 1)
    t = strength(sig)
    tf = t if Wf is None else strength(sigf)                    # the 1-2 px planes: as deep as both sums

    def quiet(a, k, levels=5, soft=False, dark_tf=None):
        c, out = a, 0
        for j in range(levels):
            s = DM.atrous(c, j)
            p = c - s
            lim = ((k * (tf if j < 2 else t) if j < 5 else np.minimum(k * t, COARSE_K)) * (sigf if j < 2 else sig) * NOISE[j]) ** 2
            if dark_tf is not None and j < 2:                  # FINE_DARK: the dark side keeps the full cut
                lim = np.where(p < 0, (k * dark_tf * sigf * NOISE[j]) ** 2, lim)
            if soft and j >= 2:
                out = out + p * p * p / (p * p + MID_SOFT * lim + 1e-12)
            else:
                out = out + p * np.maximum(0, 1 - lim / np.maximum(p * p, 1e-12))
            c = s
        return out + c
    tf_all = tf
    if FINE_MAX is not None:                                   # the light's 1-2 px planes only; colour below keeps tf_all
        tf = np.minimum(tf, FINE_MAX)
    Ysq = quiet(Ysky, 1.0, soft=True, dark_tf=tf_all if (FINE_MAX is not None and FINE_DARK) else None)
    tf = tf_all
    Yq = Ysq + Ystar
    col = x - Y[..., None]
    tc = np.maximum(t, 1.5)
    t0, t = t, tc
    tf = tc if Wf is None else np.maximum(tf, 1.5)
    sure = Ystar ** 2 / (Ystar ** 2 + (STAR_CK * sigf) ** 2 + 1e-12)
    colq = []
    for c in range(3):
        cc = np.where(have, col[..., c], 0).astype(np.float32)
        cbg = cv2.GaussianBlur(cc * free, (0, 0), BG_SIGMA) / np.maximum(cv2.GaussianBlur(free, (0, 0), BG_SIGMA), 1e-6)
        st = cv2.GaussianBlur((cc - cbg) * F, (0, 0), STAR_COLOUR) / np.maximum(cv2.GaussianBlur(F, (0, 0), STAR_COLOUR), 1e-3) * F
        colq.append(quiet((cc * (1 - F) + cbg * F).astype(np.float32), 1.6, COLOUR_LEVELS) + st * sure)
    colq = np.stack(colq, -1)
    colq -= colq.mean(-1, keepdims=True)
    if STAR_SCREEN:
        cs = curve(Ysq)
        cy = cs + star_tone(Ystar) * (1 - np.clip(cs, 0, 1))
    else:
        cy = curve(Yq)
    s = cy / np.where(np.abs(Yq) > 1e-4, Yq, 1)
    s = np.where(np.abs(Yq) > 1e-4, s, 1.0)
    rgb = (Yq[..., None] + COLOUR * colq) * s[..., None]
    out = rgb + SKY
    over = out.max(-1)                                         # a colour too bright for the screen goes towards white, not flat
    k = np.clip((over - 1) / np.maximum(over - out.mean(-1), 1e-4), 0, 1)[..., None]
    out = out * (1 - k) + out.mean(-1, keepdims=True) * k
    t = np.clip((W / floor - THIN) / (1 - THIN), 0, 1)
    return np.clip(out, 0, 1), t * t * (3 - 2 * t)


# -- for the dome's section builder (dome_tiles.py) ------------------------------------------------------------------------
_L: OrderedDict = OrderedDict()


def _get(key):
    if key not in _L:
        _L[key] = light(key)
        while len(_L) > 90:
            _L.popitem(last=False)
    _L.move_to_end(key)
    return _L[key]


_LS: OrderedDict = OrderedDict()
HARVEST = os.environ.get("DOME_HARVEST", "1") != "0"         # 0: draw without the stars-only sum


def _get_stars(key):
    if key not in _LS:
        _LS[key] = light(key, suffix=A.STARS)
        while len(_LS) > 90:
            _LS.popitem(last=False)
    _LS.move_to_end(key)
    return _LS[key]


# Owner 12-20/21, the V on the RA 0/6/12/18 h lines (experiments/dome_crisp/texel_grain.py): on the polar caps a pixel is
# a slanted parallelogram, and the display's bilinear filter blurs each texel along its own long diagonal, so magnified the
# grain leans opposite ways on the two faces of a border. EQUALIZE blurs a section along its short pixel axis by this
# share of what makes bilinear's blur round on the sky. With the tile shader's Catmull-Rom sampling
# (public_gallery/sky_dome.js FS_TILE), 0.5 measured V 0.00-0.01 (0.05-0.13 before), stars 0 to -3 %, grain +6-15 %.
# None: as before.
EQUALIZE = 0.5


def pixel_axes(f: int, x: float, y: float, h: float) -> np.ndarray:
    """Columns: a pixel's x and y axes on the sky, (east, north) arcsec, at face position (x, y); h = one pixel."""
    def en(xx, yy):
        r, d = A.HP.xyf2ang(np.array([xx]), np.array([yy]), f)
        return float(r[0]), float(d[0])
    r0, d0 = en(x, y)
    cols = []
    for dx, dy in ((h, 0), (0, h)):
        r1, d1 = en(x + dx, y + dy)
        cols.append([((r1 - r0 + math.pi) % (2 * math.pi) - math.pi) * math.cos(d0) * 206265, (d1 - d0) * 206265])
    return np.array(cols).T


def jac(key, k: int = K) -> np.ndarray:
    """pixel_axes in the middle of section `key` of order k."""
    f, tx, ty = key
    n = 1 << k
    return pixel_axes(f, (tx + 0.5) / n, (ty + 0.5) / n, 1 / (n * T))


def equalize(img, J, alpha=1.0):
    """Blur along the pixels' short axis so bilinear's own blur (texel cov I/6) comes out round on the sky:
    C = alpha (lmax (J^T J)^-1 - I) / 6 in texel coordinates (J X J^T = lmax/6 I with X = I/6 + C). Done in frequency
    space: C is singular along the long axis, and a sampled 9 x 9 kernel collapsed to a point (12-20). The FFT wraps
    round, so give it a margin (section: PAD; a coarse tile: a reflected border)."""
    G = J.T @ J
    lmax = float(np.linalg.eigvalsh(G)[-1])
    C = alpha * (lmax * np.linalg.inv(G) - np.eye(2)) / 6
    h, w = img.shape[:2]
    kx, ky = np.fft.fftfreq(w)[None, :], np.fft.fftfreq(h)[:, None]
    H = np.exp(-2 * math.pi ** 2 * (C[0, 0] * kx * kx + 2 * C[0, 1] * kx * ky + C[1, 1] * ky * ky))
    return np.stack([np.real(np.fft.ifft2(np.fft.fft2(img[..., c]) * H)) for c in range(img.shape[2])], -1).astype(np.float32)


def section(key):
    """(rgb, alpha) of one finest section, or None when no raw sub reaches it."""
    if _get(key) is None:
        return None
    M, W = around(key, _get)
    Wf = None
    if HARVEST:
        Mh, Wh = around(key, _get_stars)
        if Wh[PAD:PAD + T, PAD:PAD + T].max() > 0:
            M, Wf = fine_from_stars(M, W, Mh, Wh)
    rgb, a = draw(M, W, FLOOR, Wf)
    if EQUALIZE:                                  # on the padded section: the FFT's wrap lands in the margin
        rgb = np.clip(equalize(rgb.astype(np.float32), jac(key), EQUALIZE), 0, 1)
    c = slice(PAD, PAD + T)
    rgb, a = rgb[c, c], a[c, c]
    fd = edge_fade(key)
    return rgb, (a if fd is None else a * fd)


# -- where the raw sky ends -----------------------------------------------------------------------------------------------
# Owner 2026-12-16: "Fix the rim too, every edge should be seamless." Where the sky ends, the last strip is seen by the
# frame edges of one pointing only, and no other sub ever checked its glow there: M 8's west side brightened 18 -> 35/255
# over the last 0.25 deg (one night's outer cells 0.19-0.21 against 0.09 a little further in; five nights' outer cells
# there disagree by +-0.15 where they overlap), and 10.9 % of the 1,466 sections where the sky ends showed a band over
# 4/255 brighter than the sky behind it. Inside the sky the same edge cells are as good as the middle (spread 0.019
# against 0.019-0.021, deep cells), because other subs check them. So the sky fades out over FADE_DEG before it ends
# instead of stopping on its least-known strip: of 120 sections where the sky ends, 17 % had a rim, reaching 0.11 deg
# in (median), 0.18 deg (p90); a 0.18 deg fade left p90 8.5/255 of rim, 0.25 deg 5.4. The distance is taken on the sphere (cells of EDGE_ORDER, 3.4 arcmin, neighbours found
# by stepping on the sky), so a HEALPix face's border is no end; a small empty patch inside the sky is no end either.
FADE_DEG = 0.25
EDGE_ORDER = 10
EDGE_HOLE = 5                                  # an empty cell is the sky's end only with this many empty cells round it
EDGE = A.OUT / "edge.npz"
_EDGE = None


def _vec(ra, dec):
    ra, dec = np.asarray(ra, np.float64), np.asarray(dec, np.float64)
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], -1)


def _cells_at(v):
    v = v / np.linalg.norm(v, axis=-1, keepdims=True)
    f, tx, ty, _, _ = A.HP.tile_of(np.arctan2(v[..., 1], v[..., 0]).ravel(), np.arcsin(np.clip(v[..., 2], -1, 1)).ravel(), EDGE_ORDER)
    n = 2 ** EDGE_ORDER
    return ((f.astype(np.int64) * n + ty) * n + tx).reshape(v.shape[:-1])


def _round(ids):
    """The eight cells round each cell (ids of order EDGE_ORDER), found one cell's width away on the sky."""
    n = 2 ** EDGE_ORDER
    f, r = np.divmod(ids, n * n)
    ty, tx = np.divmod(r, n)
    ra, dec = A.HP.xyf2ang((tx + .5) / n, (ty + .5) / n, f)
    v = _vec(ra, dec)
    e1 = np.stack([-np.sin(ra), np.cos(ra), np.zeros_like(ra)], -1)
    e2 = np.cross(v, e1)
    step = math.sqrt(4 * math.pi / (12 * n * n))
    return np.stack([_cells_at(v + step * (a * e1 + b * e2))
                     for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1), (.75, .75), (.75, -.75), (-.75, .75), (-.75, -.75))], -1)


def coverage_edge():
    """(tree of the centres of the empty cells where the raw sky ends, their ids, one cell's width in radians). Kept in
    data/.raw_sky/edge.npz while the sums stay as they are."""
    global _EDGE
    if _EDGE is not None:
        return _EDGE
    from scipy.spatial import cKDTree
    h = hashlib.sha1(repr((EDGE_ORDER, EDGE_HOLE, THIN, FLOOR, LP_SHARE, inspect.getsource(_round))).encode())
    files = sorted(p for f in ("IRCUT", "LP") for p in (A.SUM / f).rglob("*.npz"))
    for p in files:
        st = p.stat()
        h.update(f"{p}{st.st_mtime_ns}{st.st_size}".encode())
    sig, ids = h.hexdigest()[:16], None
    if EDGE.exists():
        z = np.load(EDGE)
        if str(z["sig"]) == sig:
            ids = z["ids"]
    n = 2 ** EDGE_ORDER
    if ids is None:
        n9 = 2 ** (EDGE_ORDER - K)
        b = T // n9
        Wk: dict = {}
        for p in files:
            key = (int(p.parent.name[1:]),) + tuple(int(x) for x in p.stem.split("_"))
            w = np.load(p)["w"].astype(np.float32) * (LP_SHARE if p.parent.parent.name == "LP" else 1)
            Wk[key] = Wk[key] + w if key in Wk else w
        cov = []
        for (f, tx, ty), w in Wk.items():
            jb, ib = np.nonzero((w >= THIN * FLOOR).reshape(n9, b, n9, b).mean((1, 3)) >= 0.5)
            cov.append((np.int64(f) * n + ty * n9 + jb) * n + tx * n9 + ib)
        cov = np.unique(np.concatenate(cov)) if cov else np.zeros(0, np.int64)
        nb = _round(cov)
        ids = np.unique(nb[~np.isin(nb, cov)])
        if len(ids):
            ids = ids[(~np.isin(_round(ids), cov)).sum(1) >= EDGE_HOLE]
        np.savez(EDGE, sig=np.array(sig), ids=ids.astype(np.int64))
    f, r = np.divmod(ids, n * n)
    ty, tx = np.divmod(r, n)
    tree = cKDTree(_vec(*A.HP.xyf2ang((tx + .5) / n, (ty + .5) / n, f))) if len(ids) else None
    _EDGE = (tree, ids, math.sqrt(4 * math.pi / (12 * n * n)))
    return _EDGE


def edge_fade(key):
    """0-1 over a section: the raw sky brought to nothing over FADE_DEG before it ends; None where no end is near."""
    tree, ids, cell = coverage_edge()
    if tree is None:
        return None
    v = _vec(*A.HP.tile_pixels(K, *key, 33))
    fade = math.radians(FADE_DEG)
    if 2 * math.asin(min(1.0, tree.query(v[16, 16])[0] / 2)) > fade + cell + math.radians(0.36):   # half a diagonal: 0.33 deg
        return None
    d = 2 * np.arcsin(np.minimum(1.0, tree.query(v.reshape(-1, 3))[0] / 2)).reshape(33, 33) - 0.5 * cell
    t = np.clip(d / fade, 0, 1)
    return cv2.resize((t * t * (3 - 2 * t)).astype(np.float32), (T, T), interpolation=cv2.INTER_LINEAR)


def stamps() -> dict:
    """Every section that holds light: key -> what it was made of. A section's edge comes from its neighbours too."""
    own: dict = {}
    for f in ("IRCUT", "LP"):
        for p in (A.SUM / f).rglob("*.npz"):
            st = p.stat()
            tx, ty = p.stem.split("_")
            own.setdefault((int(p.parent.name[1:]), int(tx), int(ty)), []).append(f"{f}{st.st_mtime_ns}{st.st_size}")
    for f in (("IRCUT", "LP") if HARVEST else ()):              # the stars-only sum redraws only where the sky is
        for p in (A.SUM / (f + A.STARS)).rglob("*.npz"):
            tx, ty = p.stem.split("_")
            k = (int(p.parent.name[1:]), int(tx), int(ty))
            if k in own:
                st = p.stat()
                own[k].append(f"{f}{A.STARS}{st.st_mtime_ns}{st.st_size}")
    tree, ids, cell = coverage_edge()
    near: dict = {}
    if tree is not None:                        # a section's fade comes from where the sky ends, up to FADE_DEG away
        keys = list(own)
        cen = np.stack([_vec(*A.HP.tile_pixels(K, *k, 1))[0, 0] for k in keys])
        for k, js in zip(keys, tree.query_ball_point(cen, 2 * math.sin((math.radians(FADE_DEG + 0.4) + cell) / 2))):
            if js:
                near[k] = hashlib.sha1(np.sort(ids[js]).tobytes()).hexdigest()[:8]
    code = hashlib.sha1(("".join(inspect.getsource(x) for x in (curve, light, around, stars_apart, fine_from_stars, draw, section, DM.atrous,
                                                                    coverage_edge, edge_fade, _round, _cells_at, star_tone, peak_seen, peak_climb,
                                                                    pixel_axes, jac, equalize))
                         + repr((PAD, GAIN, BEND, SKY.tolist(), GRAIN, NOISE, LP_SHARE, FLOOR, THIN, COLOUR, STAR_Z, NOISE_G, SHARP, R0, R_GROW, R_MAX,
                                 STAR_K, STAR_CK, STAR_COLOUR, BG_SIGMA, FADE_DEG, EDGE_ORDER, EDGE_HOLE, STAR_SCREEN, STAR_FINE, HARVEST,
                                 STAR_Q, STAR_PEAK_R, STAR_PEAK, CLIMB_SIGMA, FINE_MAX, FINE_DARK,
                                 PLAIN, PLAIN_K, PLAIN_CK, PLAIN_DARK, PLAIN_SKY, inspect.getsource(draw_plain), EQUALIZE))).encode()).hexdigest()[:8]
    return {k: hashlib.sha1((code + near.get(k, "") + "".join("".join(own.get((k[0], k[1] + i, k[2] + j), [])) for j in (-1, 0, 1) for i in (-1, 0, 1))).encode()).hexdigest()[:12]
            for k in own}
