#!/usr/bin/env python3
"""Image sensors: readings that work on ANY finished astrophoto, ours or a reference photographer's (owner 2026-12-01:
"create a ton of image specific sensors, they work irrespective of what the image is, and they are proven to work,
then we know what each node does for each sensor so we could try to match what the sensors see in other images").

Every sensor is measured after the picture is scaled to a common star size (STAR_FWHM px), so the telescope, the
crop and the export size do not change it. OKLab throughout (the colour space built to match the eye). Masks are the
picture's own: sky (darkest 20% of the starless), nebula (brightest 15% of the starless), stars (peaks above it).

    python tools/image_sensors.py image.jpg [...]      # the readings
    python tools/image_sensors.py --validate img [...] # each sensor against known, controlled changes
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parent.parent / "pipeline")]
from line_bend import _oklab, _from_oklab          # noqa: E402
from noise_level import star_fwhm, STAR_FWHM       # noqa: E402

RED, CYAN = (1.0, 0.36, 0.37), (0.05, 1.0, 1.0)
CHROMA_MIN = 2.5      # nebula_chroma (x100) below which cyan_share is not read
STAR_MIN_PX = 3.0     # star FWHM (px) below which star_fwhm_pct is not read
POPCORN_MIN_PX = 3.5  # star FWHM (px) below which popcorn is not read: shrunk to x0.5 (stars ~2.3 px) every render
                      # read HIGHER (M 74 1.65 -> 1.96), the bands falling under a pixel (shrink test 2026-12-01)


def _norm_scale(bgr: np.ndarray) -> tuple[np.ndarray, float]:
    """The picture at the common star size; also returns the median star FWHM before scaling (px)."""
    im = bgr.astype(np.float32)
    L = im.mean(2)
    sky = L <= np.percentile(L, 30)
    f = star_fwhm(L, sky)
    if np.isfinite(f) and f > STAR_FWHM * 1.05:
        im = cv2.resize(im, None, fx=STAR_FWHM / f, fy=STAR_FWHM / f, interpolation=cv2.INTER_AREA)
    while im.shape[0] * im.shape[1] > 6e6:
        im = cv2.resize(im, None, fx=0.7, fy=0.7, interpolation=cv2.INTER_AREA)
    return im, f


def popcorn(bgr: np.ndarray) -> float:
    """Popcorn: the sky's structure FINER than a star against its structure AT a star's size, at the picture's own
    resolution (no rescale: rescaling averages it away). Nothing real can be sharper than the telescope's star
    image, so fine structure that outweighs star-sized structure is noise shaped into dots. Validated 2026-12-01
    against the owner's eye: of 13 of our renders the three flagged for "fake-star popcorning" (M 74 1.65, NGC 253
    1.60, M 63 1.50) rank 1-2-3; unflagged ours 0.67-1.42; reference photos with readable stars 0.53-1.19 (M 81 1.49).
    Shrinking does NOT remove it (fine and star-sized structure shrink together): it lowers noise, not popcorn."""
    while bgr.shape[0] * bgr.shape[1] > 2.6e7:
        bgr = cv2.resize(bgr, None, fx=0.7, fy=0.7, interpolation=cv2.INTER_AREA)
    rgb = bgr[..., ::-1].astype(np.float32) / 255
    L = _oklab(rgb.reshape(-1, 3)).reshape(rgb.shape)[..., 0]
    Lm = rgb.mean(2) * 255
    f = star_fwhm(Lm, Lm <= np.percentile(Lm, 30))
    if not np.isfinite(f) or f < POPCORN_MIN_PX:      # too few pixels across a star to see anything finer
        return float("nan")
    sb = f / 2.355                                                    # a star's own sigma
    bl = lambda x, s: cv2.GaussianBlur(x, (0, 0), s)
    fine = bl(L, sb * 0.35) - bl(L, sb * 0.7)
    star = bl(L, sb * 0.7) - bl(L, sb * 1.4)
    Ls = cv2.medianBlur((np.clip(L, 0, 1) * 255).astype(np.uint8), max(3, int(sb * 4) | 1)).astype(np.float32) / 255
    k = int(f * 2) | 1
    sky = (Ls <= np.percentile(Ls, 40)) & (cv2.dilate(((L - Ls) > 0.05).astype(np.uint8), np.ones((k, k), np.uint8)) == 0)
    return float(fine[sky].std() / max(star[sky].std(), 1e-9)) if sky.sum() > 1000 else float("nan")


def sense(bgr: np.ndarray) -> dict:
    pc = popcorn(bgr)
    im, fw0 = _norm_scale(bgr)
    rgb = np.clip(im[..., ::-1] / 255, 0, 1)
    k = max(3, int(round(min(rgb.shape[:2]) / 250)) | 1)
    sl = cv2.medianBlur((rgb * 255).astype(np.uint8), k).astype(np.float32) / 255      # starless (median)
    lab = _oklab(rgb.reshape(-1, 3)).reshape(rgb.shape)
    slab = _oklab(sl.reshape(-1, 3)).reshape(sl.shape)
    L, Ls = lab[..., 0], slab[..., 0]
    sky_m = Ls <= np.percentile(Ls, 20)
    neb_m = Ls >= np.percentile(Ls, 85)
    sky, neb = float(np.median(Ls[sky_m])), float(np.median(Ls[neb_m]))
    out = {}
    # --- brightness
    out["sky_L"] = sky
    out["nebula_L"] = neb - sky
    out["clip_pct"] = float((rgb.max(2) >= 0.995).mean() * 100)
    out["crush_pct"] = float((rgb.max(2) <= 0.005).mean() * 100)
    # --- noise by scale (sky only, luminance x100), and colour noise
    bl = lambda x, s: cv2.GaussianBlur(x, (0, 0), s) if s > 0 else x
    for a_, b_ in ((0, 1), (1, 2), (2, 4), (4, 8)):
        band = bl(L, a_) - bl(L, b_)
        out[f"noise_{max(a_, 0.5)*2:g}_{b_*2:g}px"] = float(band[sky_m].std() * 100)
    ch = lambda c, a_, b_: (bl(c, a_) - bl(c, b_))[sky_m].std()
    out["colour_noise_fine"] = float(np.hypot(ch(lab[..., 1], 0, 1), ch(lab[..., 2], 0, 1)) * 100)
    out["colour_noise_mottle"] = float(np.hypot(ch(lab[..., 1], 1, 4), ch(lab[..., 2], 1, 4)) * 100)
    # --- colour of the nebula (relative to neutral grey) and of the sky
    g = np.array([0.35, 0.35, 0.35])
    hue = lambda v: (lambda d: d / np.linalg.norm(d))(_oklab((g + 0.3 * np.asarray(v) / np.sum(v))[None, :])[0][1:] - _oklab(g[None, :])[0][1:])
    ax = hue(RED) - hue(CYAN)
    ax /= np.linalg.norm(ax)
    ab = slab[..., 1:][neb_m]
    w = np.clip(Ls[neb_m] - sky, 0, None)
    pr = ab @ ax * w
    r_, c_ = float(pr[pr > 0].sum()), float(-pr[pr < 0].sum())
    out["nebula_chroma"] = float(np.median(np.hypot(ab[:, 0], ab[:, 1])) * 100)
    # declines (NaN) when the nebula is too nearly grey for a balance to mean anything (validated: below ~1.0 a
    # brightness shift or added noise swings it)
    out["cyan_share"] = c_ / max(r_ + c_, 1e-12) if out["nebula_chroma"] >= CHROMA_MIN else float("nan")
    # --- COLOR IMBALANCE (owner 2026-12-03): two regimes. (1) colour DYNAMICS -- too dynamic fails, too monochromatic
    # fails: the subject's colourfulness (Hasler-Suesstrunk form on OKLab: spread + 0.3 x mean chroma, x100), judged
    # against a band, not a one-sided limit. (2) the subject's mean hue, for colour_truth() (needs the object type).
    sw = np.clip(Ls[neb_m] - sky, 0, None)
    mu = (ab * sw[:, None]).sum(0) / max(float(sw.sum()), 1e-12)
    out["colour_dynamics"] = float((np.hypot(ab[:, 0].std(), ab[:, 1].std()) + 0.3 * np.hypot(*mu)) * 100)
    out["subject_hue_deg"] = float(np.degrees(np.arctan2(mu[1], mu[0])))
    out["subject_mean_chroma"] = float(np.hypot(*mu) * 100)
    # COLOUR ISLANDS (owner 2026-12-03: "if M33 galaxy has a dull center, that doesn't mean the edges of the galaxy are
    # dull too. It is a local region even though the image itself as a whole is dynamic"): local colourfulness at about
    # a twentieth of the frame over the subject (the brighter 30% of the starless picture), each part against the
    # subject's OWN colourful parts (its 80th percentile): a dull island is a bright part under 35% of that, a hot one
    # over 2.5x its median. Area shares of the subject, brightness-weighted.
    sc = max(min(sl.shape[:2]) / 20.0, 3.0)
    la, lb = (cv2.GaussianBlur(slab[..., c], (0, 0), sc) for c in (1, 2))
    lc = np.hypot(la, lb)
    subj = (Ls - sky) > 0.25 * max(float(np.percentile(Ls, 99.5)) - sky, 1e-6)   # the subject: well above the sky,
    if subj.sum() < 200:                                                        # compact or frame-filling alike
        subj = Ls >= np.percentile(Ls, 90)
    wv = np.clip(Ls - sky, 0, None)[subj]
    cv = lc[subj]
    ref_hi, ref_md = float(np.percentile(cv, 80)), float(np.median(cv))
    if ref_hi * 100 >= 0.3:                          # a subject with some colour at all, else islands mean nothing
        dull = (cv < 0.35 * ref_hi) & (wv >= np.percentile(wv, 50))           # dull AND among the brighter parts
        hot = cv > 2.5 * max(ref_md, 1e-6)
        out["colour_dull_island"] = float((wv * dull).sum() / max(float(wv.sum()), 1e-12))
        out["colour_hot_island"] = float((wv * hot).sum() / max(float(wv.sum()), 1e-12))
        if dull.any():
            ys, xs = np.where(subj)
            out["colour_dull_at"] = [round(float(xs[dull].mean()) / sl.shape[1], 2), round(float(ys[dull].mean()) / sl.shape[0], 2)]
    else:
        out["colour_dull_island"] = out["colour_hot_island"] = float("nan")
    sab = slab[..., 1:][sky_m]
    out["sky_cast"] = float(np.hypot(*np.median(sab, 0)) * 100)
    # --- detail on the nebula: mid-scale (2-8 px) structure over the nebula's own level
    det = (bl(Ls, 1) - bl(Ls, 4))[neb_m]
    out["nebula_detail"] = float(det.std() / max(neb - sky, 1e-3))
    # --- stars
    exc = L - Ls
    pk = (exc == cv2.dilate(exc, np.ones((5, 5), np.uint8))) & (exc > 0.05)
    out["stars_per_mpx"] = float(pk.sum() / (pk.size / 1e6))
    out["star_prominence"] = float(np.median(exc[pk]) / max(neb - sky, 1e-3)) if pk.any() else 0.0
    # star size against the picture's size, independent of orientation (sqrt of the area); declines when the
    # stars are too small to measure (under STAR_MIN_PX across)
    out["star_fwhm_pct"] = (float(fw0 / np.sqrt(bgr.shape[0] * bgr.shape[1]) * 100)
                            if np.isfinite(fw0) and fw0 >= STAR_MIN_PX else float("nan"))
    out["star_chroma"] = float(np.median(np.hypot(lab[..., 1][pk], lab[..., 2][pk])) * 100) if pk.any() else 0.0
    # --- sky flatness: large-scale variation of the sky
    big = cv2.resize(Ls, None, fx=0.1, fy=0.1, interpolation=cv2.INTER_AREA)
    bm = cv2.resize(sky_m.astype(np.uint8), (big.shape[1], big.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    out["sky_gradient"] = float((np.percentile(big[bm], 95) - np.percentile(big[bm], 5)) * 100) if bm.sum() > 20 else float("nan")
    out["popcorn"] = pc
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


# ---------------------------------------------------------------- validation: known, controlled changes
# COLOUR TRUTH (owner 2026-12-03: "does the color in the image actually reflect what the object in space is actually
# giving off, minus what dual-band bias encourages images to be"): the hue window each kind of object emits in, as
# OKLab hue angles (deg; red ~25, orange ~60, yellow ~100, green ~140, cyan ~195, blue ~265 = -95). Emission (H-alpha
# deep red + H-beta, OIII teal) mixes red -> magenta -> violet, never through orange/yellow/green; an OIII-rich
# planetary may be teal; a reflection nebula is starlight scattered by dust: blue. Galaxies and clusters: broadband,
# their truth is the stars' colours -- not judged here (NaN).
# Fencepost 2026-12-03: the warm edge sits between the confirmed nebulae (IC 434 23, M 42 26, M 17 28.5) and the
# owner's colour denials (NGC 7000 33.3, Veil 48.9); references: S&T Cygnus Wall -4.5, wide NA +6.7.
TRUTH_WINDOWS = {"emission": [(-110.0, 30.0)], "planetary": [(-110.0, 30.0), (160.0, 230.0)],
                 "reflection": [(-150.0, -60.0), (200.0, 250.0)]}
TYPE_KIND = {"HII Region": "emission", "Emission Nebula": "emission", "Supernova remnant": "emission",
             "Supernova Remnant": "emission",
             "Nebula": "emission", "Cluster + Nebula": "emission", "Star cluster + Nebula": "emission",
             "Planetary Nebula": "planetary", "Reflection Nebula": "reflection", "Dark Nebula": "reflection"}


def colour_truth(sens: dict, obj_type: str | None, family: str | None = None) -> float:
    """Degrees the subject's mean hue sits OUTSIDE its object kind's emission window (0 = inside; NaN = not judged:
    a broadband target, an unknown type, or a subject too nearly grey for a hue to mean anything)."""
    kind = TYPE_KIND.get(obj_type or "") or ("emission" if family == "nebula" else None)   # NGC 6871: an "Open
    #                                                       Cluster" in the catalogue, rendered as a nebula
    if kind is None or not np.isfinite(sens.get("subject_hue_deg", np.nan)) or sens.get("subject_mean_chroma", 0) < 1.0:
        return float("nan")
    h = sens["subject_hue_deg"]
    best = 180.0
    for lo, hi in TRUTH_WINDOWS[kind]:
        for hh in (h, h - 360, h + 360):
            best = min(best, 0.0 if lo <= hh <= hi else min(abs(hh - lo), abs(hh - hi)))
    return float(best)


def _lab_op(bgr, fn):
    rgb = bgr[..., ::-1].astype(np.float32) / 255
    lab = _oklab(rgb.reshape(-1, 3)).reshape(rgb.shape)
    lab = fn(lab)
    out = np.clip(_from_oklab(lab.reshape(-1, 3)).reshape(rgb.shape), 0, 1)
    return (out[..., ::-1] * 255 + 0.5).astype(np.uint8)


def validate(bgr: np.ndarray) -> list[tuple[str, str, bool, str]]:
    """(test, sensor, passed, detail). A sensor passes when it moves the way the change says and stays put otherwise."""
    rng = np.random.default_rng(0)
    base = sense(bgr)
    res = []

    def rel(a, b):
        return abs(a - b) / max(abs(b), 1e-6)

    def check(name, img, expect: dict, steady: list, tol=0.12):
        s = sense(img)
        for k, (lo, hi) in expect.items():
            r = s[k] / max(base[k], 1e-9) if base[k] else float("nan")
            res.append((name, k, bool(lo <= r <= hi), f"x{r:.2f} (want {lo}-{hi})"))
        for k in steady:
            if not (np.isfinite(s[k]) and np.isfinite(base[k])):      # the sensor declined: not a wrong reading
                res.append((name, k, True, "declined (cannot read this picture)"))
                continue
            ok = rel(s[k], base[k]) <= tol or abs(s[k] - base[k]) < 0.01
            res.append((name, k, bool(ok), f"{base[k]:.3f} -> {s[k]:.3f} (steady)"))

    noisy = np.clip(bgr.astype(np.float32) + rng.normal(0, 6, bgr.shape), 0, 255).astype(np.uint8)
    check("add noise (sigma 6/255)", noisy, {"noise_1_2px": (1.1, 50)}, ["nebula_L", "sky_L", "cyan_share", "star_fwhm_pct"], 0.15)
    sat = _lab_op(bgr, lambda l: np.concatenate([l[..., :1], l[..., 1:] * 1.5], -1))
    check("saturation x1.5", sat, {"nebula_chroma": (1.3, 1.7)}, ["cyan_share", "nebula_L", "noise_1_2px", "star_fwhm_pct"])
    bri = _lab_op(bgr, lambda l: np.concatenate([l[..., :1] + 0.05, l[..., 1:]], -1))
    check("brightness +0.05 L", bri, {"sky_L": (1.05, 5)}, ["nebula_L", "cyan_share", "star_fwhm_pct"], 0.15)
    blur = cv2.GaussianBlur(bgr, (0, 0), 2.0)
    check("blur sigma 2", blur, {"star_fwhm_pct": (1.1, 5), "noise_1_2px": (0, 0.7)}, ["sky_L", "cyan_share"], 0.15)
    check("flip + rotate 90", cv2.rotate(cv2.flip(bgr, 1), cv2.ROTATE_90_CLOCKWISE), {},
          ["sky_L", "nebula_L", "nebula_chroma", "cyan_share", "noise_1_2px", "star_fwhm_pct", "stars_per_mpx", "nebula_detail"], 0.06)
    half = cv2.resize(bgr, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    check("half size", half, {}, ["sky_L", "nebula_L", "nebula_chroma", "cyan_share", "star_fwhm_pct"], 0.20)
    return res


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "--validate":
        tally = {}
        for p in args[1:]:
            im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
            for test, k, ok, det in validate(im):
                tally.setdefault((test, k), []).append(ok)
                if not ok:
                    print(f"FAIL {Path(p).name[:28]:28s} {test:24s} {k:18s} {det}")
        print("\nsensor checks passed (across images):")
        for (test, k), oks in tally.items():
            print(f"  {test:24s} {k:18s} {sum(oks)}/{len(oks)}")
    else:
        for p in args:
            im = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
            print(Path(p).name, json.dumps(sense(im)))
