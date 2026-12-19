#!/usr/bin/env python3
"""What each Pipelines step shows beyond its own image (owner 2026-11-26: every step
shows information purely important to that step, measured, so a defect can be traced
to its step; docs/pipeline_suggestions.md). Used by tools/stage_previews.py.

  pin_frames()     the pinned reference against the first shot: both frames' outlines
                   and crosshairs from the plate-solved registration (row 2)
  sky_swatches()   the sky's colour as flat boxes: average and at the edges (row 7)
  took()           what a step took out: after minus before, grey = nothing (C1)
  curve()          a step's measured transfer curve, histograms and detail ratio (rows
                   13, 14, C12): output against input, binned, from the two images
  detail_crop()    where a step changed the image most, 1:1 (row 25)
  pixel_blocks()   2x2 pixels becoming 1, drawn big (row 26)
  facts()          each step's own measured numbers (rows 1, 3, 5, 9, 13, 17, 27, ...)
  timings()        how long each step took, from its files' times (C3)
  made_with()      the code version and date behind the images (C2)
"""
from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "pipeline"))


def _json(p: Path) -> dict:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _fit(img: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    return img if img.shape[:2] == shape else cv2.resize(img, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)


# ----------------------------------------------------------------------------- register
def pin_frames(tid: str, pin: str | None, pin_img: np.ndarray | None) -> tuple[np.ndarray | None, list]:
    """The pinned reference and the collection's first shot, as they lie on the sky:
    the pinned sub's image in its own frame (yellow outline and crosshair), the first
    sub's frame and crosshair (white) where the registration puts it."""
    import registration_record as RR
    rec = RR.load(tid, ROOT)
    if not rec or not rec.get("H") or pin not in rec["H"]:
        return None, [["registration", "no plate-solved registration record for this stack"]]
    names = sorted(rec["H"], key=lambda n: (re.search(r"\d{8}-\d{6}", n) or re.search("", n)).group(0) or n)
    first = names[0]
    T = RR.onto(rec, pin)[first]                 # first sub's pixels -> the pin's pixels (FITS, y up)
    w, h = rec["w"], rec["h"]

    def mp(x, y):
        p = T @ np.array([x, y, 1.0])
        return p[0] / p[2], p[1] / p[2]
    fc = [mp(0, 0), mp(w, 0), mp(w, h), mp(0, h)]
    fx = [mp(0, h / 2), mp(w, h / 2)]
    fy = [mp(w / 2, 0), mp(w / 2, h)]
    xs = [p[0] for p in fc] + [0, w]
    ys = [p[1] for p in fc] + [0, h]
    pad = 0.04 * max(w, h)
    x0, x1, y0, y1 = min(xs) - pad, max(xs) + pad, min(ys) - pad, max(ys) + pad
    s = 900.0 / max(x1 - x0, y1 - y0)
    W, H = int((x1 - x0) * s), int((y1 - y0) * s)
    can = np.full((H, W, 3), 0.08, np.float32)

    def P(x, y):                                  # FITS px -> canvas px (picture orientation)
        return int(round((x - x0) * s)), int(round((y1 - y) * s))
    if pin_img is not None:
        a, b = P(0, h), P(w, 0)                   # top-left, bottom-right of the pinned frame
        can[a[1]:b[1], a[0]:b[0]] = cv2.resize(np.clip(pin_img, 0, 1), (b[0] - a[0], b[1] - a[1]),
                                               interpolation=cv2.INTER_AREA)
    lw = max(2, W // 300)
    cv2.polylines(can, [np.array([P(*p) for p in fc], np.int32)], True, (1, 1, 1), lw, cv2.LINE_AA)
    cv2.line(can, P(*fx[0]), P(*fx[1]), (1, 1, 1), lw, cv2.LINE_AA)
    cv2.line(can, P(*fy[0]), P(*fy[1]), (1, 1, 1), lw, cv2.LINE_AA)
    pc = [(0, 0), (w, 0), (w, h), (0, h)]
    cv2.polylines(can, [np.array([P(*p) for p in pc], np.int32)], True, (1, 0.85, 0.1), lw, cv2.LINE_AA)
    cv2.line(can, P(0, h / 2), P(w, h / 2), (1, 0.85, 0.1), lw, cv2.LINE_AA)
    cv2.line(can, P(w / 2, 0), P(w / 2, h), (1, 0.85, 0.1), lw, cv2.LINE_AA)
    rot = math.degrees(math.atan2(T[1, 0], T[0, 0]))
    cx, cy = mp(w / 2, h / 2)
    allrot = [math.degrees(math.atan2(m[1, 0], m[0, 0])) for m in RR.onto(rec, pin).values()]
    facts = [["pinned reference (yellow)", pin], ["first shot (white)", first],
             ["first shot turned against the pin", f"{rot:+.2f} deg"],
             ["first shot's centre offset", f"{math.hypot(cx - w / 2, cy - h / 2):.0f} px"],
             ["field rotation over the whole collection", f"{max(allrot) - min(allrot):.2f} deg ({len(allrot)} subs)"]]
    try:
        med = RR.median_ref(rec)
        Tm = RR.onto(rec, med)[pin]
        p = Tm @ np.array([w / 2, h / 2, 1.0])
        facts.append(["pin against the median sub (the accepted reference)",
                      f"{math.degrees(math.atan2(Tm[1, 0], Tm[0, 0])):+.2f} deg, "
                      f"{math.hypot(p[0] / p[2] - w / 2, p[1] / p[2] - h / 2):.0f} px ({med})"])
    except Exception:                                             # noqa: BLE001
        pass
    return can, facts


# ----------------------------------------------------------------------------- colour
def sky_swatches(rgb: np.ndarray, to_display) -> tuple[np.ndarray, list]:
    """The sky's colour on a linear frame as flat boxes: the whole sky's average, then
    the top, bottom, left and right edges and the centre (what the dark-sky colour pass
    makes uniform). `to_display` maps linear RGB to 0..1 with the shared linear stretch."""
    lum = rgb.mean(axis=2)
    g = cv2.GaussianBlur(cv2.resize(lum, (lum.shape[1] // 8, lum.shape[0] // 8), interpolation=cv2.INTER_AREA), (0, 0), 3)
    sky = cv2.resize((g <= np.percentile(g, 40)).astype(np.uint8), (lum.shape[1], lum.shape[0]),
                     interpolation=cv2.INTER_NEAREST) > 0
    h, w = lum.shape
    e = 0.2
    zones = {"whole sky": np.ones_like(sky), "top": np.s_[:int(h * e), :], "bottom": np.s_[int(h * (1 - e)):, :],
             "left": np.s_[:, :int(w * e)], "right": np.s_[:, int(w * (1 - e)):],
             "centre": np.s_[int(h * 0.4):int(h * 0.6), int(w * 0.4):int(w * 0.6)]}
    boxes, facts = [], []
    for name, z in zones.items():
        m = np.zeros_like(sky)
        m[z] = True
        m &= sky
        if m.sum() < 50:
            continue
        c = np.median(rgb[m].reshape(-1, 3), axis=0)
        gch = float(c[1]) or 1e-12
        disp = np.clip(to_display(c.reshape(1, 1, 3).astype(np.float32)), 0, 1).reshape(3)
        boxes.append((name, disp))
        facts.append([f"sky {name} R : G : B", f"{c[0] / gch:.3f} : 1 : {c[2] / gch:.3f}"])
    bw, bh, gap = 150, 150, 12
    can = np.full((bh + 40, len(boxes) * (bw + gap) + gap, 3), 31, np.uint8)   # text needs 8-bit
    for i, (name, c) in enumerate(boxes):
        x = gap + i * (bw + gap)
        can[8:12 + bh, x - 2:x + bw + 2] = 150                 # a light frame: the sky is near black
        can[10:10 + bh, x:x + bw] = (np.asarray(c) * 255).round().astype(np.uint8)
        cv2.putText(can, name, (x, bh + 32), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
    return can.astype(np.float32) / 255.0, facts


# ----------------------------------------------------------------------------- took / curve
def took(before: np.ndarray, after: np.ndarray) -> tuple[np.ndarray, str]:
    """after minus before as grey +/- (grey = untouched; darker = taken out)."""
    after = _fit(after, before.shape[:2])
    d = (after - before).mean(axis=2)
    s = float(np.percentile(np.abs(d), 99.5)) or 1e-9
    img = np.repeat((0.5 + 0.5 * np.clip(d / s, -1, 1))[..., None], 3, axis=2)
    changed = float((np.abs(d) > 0.02 * s).mean())
    return img, f"grey = untouched, darker = taken out, brighter = added (+/-{s:.4f}); {100 * changed:.0f}% of the frame changed"


def curve(before: np.ndarray, after: np.ndarray, chroma: bool = False) -> dict:
    """The step's measured transfer curve: the median output brightness (or chroma) per
    input bin, the histograms before/after, and the detail ratio per input bin (fine
    contrast after / before: 1 = kept, under 1 = flattened, over 1 = sharpened)."""
    after = _fit(after, before.shape[:2])
    if chroma:
        lb = cv2.cvtColor(np.clip(before, 0, 1).astype(np.float32), cv2.COLOR_RGB2Lab)
        la = cv2.cvtColor(np.clip(after, 0, 1).astype(np.float32), cv2.COLOR_RGB2Lab)
        xi, yo = np.hypot(lb[..., 1], lb[..., 2]), np.hypot(la[..., 1], la[..., 2])
        lo, hi = 0.0, float(np.percentile(xi, 99.9)) or 1.0
    else:
        xi, yo = before.mean(axis=2), after.mean(axis=2)
        lo, hi = float(np.percentile(xi, 0.1)), float(np.percentile(xi, 99.95))
        if hi <= lo:
            hi = lo + 1e-6
    nb = 40
    edges = np.linspace(lo, hi, nb + 1)
    idx = np.clip(np.digitize(xi.ravel(), edges) - 1, 0, nb - 1)
    yv = yo.ravel()
    med = [float(np.median(yv[idx == i])) if (idx == i).sum() >= 20 else None for i in range(nb)]
    out = {"x": [round(float(v), 6) for v in (edges[:-1] + edges[1:]) / 2], "y": [None if v is None else round(v, 6) for v in med],
           "x_label": "chroma in" if chroma else "brightness in", "y_label": "chroma out" if chroma else "brightness out"}
    hb = np.histogram(xi, bins=60, range=(lo, hi))[0]
    ylo, yhi = float(np.percentile(yo, 0.1)), float(np.percentile(yo, 99.95))
    ha = np.histogram(yo, bins=60, range=(ylo, max(yhi, ylo + 1e-6)))[0]
    out["hist_in"], out["hist_out"] = hb.tolist(), ha.tolist()
    out["hist_out_range"] = [round(ylo, 6), round(yhi, 6)]
    if not chroma:
        fb = np.abs(xi - cv2.GaussianBlur(xi.astype(np.float32), (0, 0), 1.5))
        fa = np.abs(yo - cv2.GaussianBlur(yo.astype(np.float32), (0, 0), 1.5))
        slope = np.gradient(np.array([m if m is not None else np.nan for m in med]), edges[1] - edges[0])
        det = []
        for i in range(nb):
            sel = idx == i
            if sel.sum() < 50 or not np.isfinite(slope[i]) or abs(slope[i]) < 1e-9:
                det.append(None)
                continue
            # fine contrast out over (fine contrast in x the curve's own slope): what the
            # curve alone would give is 1; above it the step adds local detail
            det.append(round(float(np.mean(fa.ravel()[sel]) / (np.mean(fb.ravel()[sel]) * slope[i] + 1e-12)), 3))
        out["detail"] = det
    return out


# ----------------------------------------------------------------------------- close-ups
def detail_crop(before: np.ndarray, after: np.ndarray, side: int = 360) -> tuple[np.ndarray, np.ndarray, list, tuple]:
    """1:1 crops of before/after where the step changed fine detail most."""
    after = _fit(after, before.shape[:2])
    d = np.abs((after - before).mean(axis=2))
    d = cv2.GaussianBlur(d, (0, 0), 1) - cv2.GaussianBlur(d, (0, 0), 8)
    e = cv2.boxFilter(np.abs(d), -1, (side, side))
    h, w = d.shape
    e[:side // 2], e[-side // 2:], e[:, :side // 2], e[:, -side // 2:] = 0, 0, 0, 0
    y, x = np.unravel_index(int(np.argmax(e)), e.shape)
    y0, x0 = max(0, y - side // 2), max(0, x - side // 2)
    sl = np.s_[y0:y0 + side, x0:x0 + side]
    return before[sl], after[sl], [["close-up at", f"{(x0 + side / 2) / w:.0%} across, {(y0 + side / 2) / h:.0%} down"]], (x0 / w, y0 / h, side / w, side / h)


def star_profile(img: np.ndarray, n: int = 30) -> tuple[float | None, float | None]:
    """Median FWHM (px, second moments) of the n brightest isolated stars and the
    darkest ring round them against the local sky (negative = a dark ring)."""
    lum = img.mean(axis=2).astype(np.float32)
    bg = cv2.medianBlur(lum, 5)
    hp = lum - cv2.GaussianBlur(lum, (0, 0), 6)
    pk = (hp == cv2.dilate(hp, np.ones((9, 9), np.uint8))) & (hp > np.percentile(hp, 99.7))
    ys, xs = np.nonzero(pk)
    order = np.argsort(-hp[ys, xs])[:n * 3]
    fw, ring = [], []
    for i in order:
        y, x = ys[i], xs[i]
        if y < 10 or x < 10 or y >= lum.shape[0] - 10 or x >= lum.shape[1] - 10:
            continue
        p = lum[y - 7:y + 8, x - 7:x + 8] - float(np.median(bg[y - 9:y + 10, x - 9:x + 10]))
        if p.max() <= 0 or p.max() >= 0.98:
            continue
        w = np.clip(p, 0, None)
        yy, xx = np.mgrid[-7:8, -7:8]
        s = w.sum()
        var = float(((xx ** 2 + yy ** 2) * w).sum() / s) / 2
        fw.append(2.355 * math.sqrt(max(var, 1e-6)))
        rr = np.hypot(yy, xx)
        ring.append(float(p[(rr >= 3) & (rr <= 6)].min() / p.max()))
        if len(fw) >= n:
            break
    if not fw:
        return None, None
    return round(float(np.median(fw)), 2), round(float(np.median(ring)), 3)


def pixel_blocks(big: np.ndarray, small: np.ndarray, cells: int = 6, scale: int = 40) -> tuple[np.ndarray, list]:
    """A 2*cells square of the 2x image drawn as big blocks with a grid, beside the
    cells square it became; one 2x2 block outlined with its values and their average.
    Taken at the sharpest spot (a star's edge) so the averaging shows."""
    lum = small.mean(axis=2)
    g = cv2.Laplacian(lum.astype(np.float32), cv2.CV_32F)
    h, w = lum.shape
    g[:cells, :], g[-cells:, :], g[:, :cells], g[:, -cells:] = 0, 0, 0, 0
    y, x = np.unravel_index(int(np.argmax(np.abs(g))), g.shape)
    y0, x0 = y - cells // 2, x - cells // 2
    s1 = small[y0:y0 + cells, x0:x0 + cells]
    b2 = big[2 * y0:2 * y0 + 2 * cells, 2 * x0:2 * x0 + 2 * cells]
    if b2.shape[:2] != (2 * cells, 2 * cells) or s1.shape[:2] != (cells, cells):
        return None, []
    L = cells * scale
    left = cv2.resize(b2, (L, L), interpolation=cv2.INTER_NEAREST)
    right = cv2.resize(s1, (L, L), interpolation=cv2.INTER_NEAREST)
    for im, n in ((left, 2 * cells), (right, cells)):
        st = L // n
        for k in range(n + 1):
            cv2.line(im, (k * st, 0), (k * st, L), (0.35, 0.35, 0.35), 1)
            cv2.line(im, (0, k * st), (L, k * st), (0.35, 0.35, 0.35), 1)
    c = cells // 2
    cv2.rectangle(left, (2 * c * (L // (2 * cells)), 2 * c * (L // (2 * cells))),
                  ((2 * c + 2) * (L // (2 * cells)), (2 * c + 2) * (L // (2 * cells))), (1, 0, 1), 3)
    cv2.rectangle(right, (c * (L // cells), c * (L // cells)), ((c + 1) * (L // cells), (c + 1) * (L // cells)), (1, 0, 1), 3)
    can = np.concatenate([left, np.full((L, 24, 3), 1.0, np.float32), right], axis=1)
    four = (b2[2 * c:2 * c + 2, 2 * c:2 * c + 2].mean(axis=2) * 255).round().astype(int).ravel().tolist()
    one = int(round(float(s1[c, c].mean()) * 255))
    return can, [["the outlined 2x2 (2x render, 0-255)", " ".join(map(str, four))],
                 ["their average", f"{sum(four) / 4:.1f}"], ["the 1 pixel it became", str(one)],
                 ["where", f"{x / w:.0%} across, {y / h:.0%} down (the sharpest edge: a star)"],
                 ["note", "both images are JPEGs: compression moves single values by a few, so the "
                          "average and the pixel can differ slightly"]]


def dbe_zone(tid: str, bgext_pv: np.ndarray, master_pv: np.ndarray | None) -> tuple[np.ndarray | None, str]:
    """DBE's subject zone on a preview (picture orientation), with the same geometry,
    margin and sky-floor rule as pipelines.dbe_background."""
    import pipelines as P
    from astropy.wcs.utils import proj_plane_pixel_scales
    t = P.TARGETS.get(tid)
    size = P._dbe_body(t) if t else None
    if size is None:
        return None, "no catalogue size: GraXpert's own model"
    maj_am, min_am, body = size
    lum = bgext_pv.mean(axis=2)[::-1].astype(np.float32)            # FITS orientation, as DBE sees it
    H, W = lum.shape
    w, s = P._dbe_wcs(t, ROOT / "siril" / tid / "output" / f"{tid}_master.fits", (H, W), solve=False)
    if w is None:
        return None, "no plate solve: GraXpert's own model"
    sc = float(np.mean(proj_plane_pixel_scales(w))) * 3600.0 / s
    x0, y0 = (float(v) for v in w.world_to_pixel_values(float(body["ra"]) * 15.0, float(body["dec"])))
    x0, y0 = (x0 + 0.5) * s - 0.5, (y0 + 0.5) * s - 0.5
    maj, mn = maj_am * 60 / sc, min_am * 60 / sc
    ang, how = 0.0, "circle"
    if t.preset == "galaxy" and mn < 0.8 * maj:
        g = max(1, int(round(max(H, W) / 455)))
        lg = cv2.resize(lum, (W // g, H // g), interpolation=cv2.INTER_AREA)
        ang, how = P._dbe_angle(lg, x0 / g, y0 / g, mn / 2 / g), "ellipse"
    else:
        mn = maj
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u = (xx - x0) * math.cos(ang) + (yy - y0) * math.sin(ang)
    v = -(xx - x0) * math.sin(ang) + (yy - y0) * math.cos(ang)
    r2 = (u / (maj / 2)) ** 2 + (v / (mn / 2)) ** 2
    valid = (master_pv.mean(axis=2)[::-1] != 0) if master_pv is not None and master_pv.shape[:2] == (H, W) \
        else np.ones((H, W), bool)
    k = P.DBE_MARGIN
    while True:
        z = r2 <= k * k
        sky = float((valid & ~z).sum()) / max(float(valid.sum()), 1.0)
        if sky >= P.DBE_MIN_SKY or k <= 1.0:
            break
        k = round(max(1.0, k - 0.1), 2)
    if sky < P.DBE_MIN_SKY:
        return None, f"the subject leaves only {100 * sky:.0f}% sky: GraXpert's own model"
    line = (f"{how} {maj_am:g}' x {(min_am if how == 'ellipse' else maj_am):g}' x{k:g}"
            + (f" at {math.degrees(ang):.0f} deg" if how == "ellipse" else "")
            + f": {100 * float(z.mean()):.0f}% of the frame protected, {100 * sky:.0f}% sky fitted")
    return z[::-1], line


# ----------------------------------------------------------------------------- numbers
def readings(tid: str) -> dict:
    return _json(ROOT / "data" / "step_readings" / f"{tid}.json")


def _t(s: float) -> str:
    s = float(s)
    return f"{s / 3600:.2f} h" if s >= 3600 else f"{s / 60:.1f} min" if s >= 120 else f"{s:.0f} s"


def facts(k: str, tid: str, R: dict, m: dict, extra: dict) -> list:
    """Each step's own numbers. R: the photo's step readings; m: the standard measures
    of the images shown (step key -> measures); extra: what make() knows besides."""
    n = R.get("nodes") or {}
    F: list = []
    g = lambda node, key: (n.get(node) or {}).get(key)
    if k == "subs":
        s = n.get("subs") or {}
        F += [["subs in the collection", s.get("subs")], ["nights", s.get("nights")],
              ["exposure", f"{s.get('exposure_s')} s"], ["integration (all subs)", _t(s.get("integration_s") or 0)]]
        F += extra.get("sub_header", [])
    elif k == "discard":
        d = n.get("discard") or {}
        if d:
            F += [["subs in total", d.get("total")], ["dropped", d.get("dropped")], ["kept", d.get("kept")],
                  ["integration", f"{_t(d.get('integration_before_s') or 0)} -> {_t(d.get('integration_after_s') or 0)} "
                                  f"(-{d.get('lost_pct', 0):.1f}%)"]]
            if d.get("transparency") is not None:
                F.append(["the night's median transparency (gate)", d["transparency"]])
    elif k == "coverage":
        r = n.get("register") or {}
        if r:
            F += [["frame covered by >= 95% of the subs (today's pin)", f"{r.get('covered95_pct', '-')}%"],
                  ["with the median sub as reference", f"{r.get('covered95_median_pct', '-')}%"],
                  ["pointing spread", f"{r.get('pointing_spread_px')} px"]]
    elif k == "master1x":
        s = n.get("stack") or {}
        F += [["frames stacked", s.get("stacked")], ["dropped by the stack's own checks", s.get("stack_dropped", 0)],
              ["integration", _t(s.get("integration_s") or 0)], ["recipe", s.get("recipe") or "-"],
              ["median FWHM", f"{s.get('fwhm_px', '-')} px"], ["median roundness", s.get("round", "-")],
              ["subject SNR (subject above the sky, in sky-noise sigmas)", f"{(s.get('snr') or 0):.1f}"]]
        F += extra.get("master_header", [])
    elif k == "master2x":
        F += [["2x master", extra.get("master2x_size", "-")]]
    elif k in ("bgext", "bg_model"):
        b = n.get("bgext") or {}
        F += [["method", extra.get("bgmethod", b.get("method", "-"))],
              ["subject's catalogue size", f"{b.get('catalogue_arcmin', '-')}'"],
              ["subject size / frame's short side", b.get("subject_frac", "-")]]
        if extra.get("dbe_line"):
            F.append(["DBE", extra["dbe_line"]])
    elif k == "pcc":
        p = n.get("pcc") or {}
        if p:
            F += [["sky R : G : B going in", f"{p.get('sky_r_g_in')} : 1 : {p.get('sky_b_g_in')}"],
                  ["sky R : G : B after calibration", f"{p.get('sky_r_g')} : 1 : {p.get('sky_b_g')}"]]
        F += extra.get("filter", [])
    elif k == "pccden":
        d = n.get("denoise") or {}
        if d:
            F += [["sky noise", f"{d.get('noise_in')} -> {d.get('noise_out')} (-{d.get('removed_pct')}%)"],
                  ["subject SNR", f"{d.get('snr_in')} -> {d.get('snr_out')}"]]
    elif k == "stretched":
        s = n.get("stretch") or {}
        if s:
            F += [["sky chroma noise (a*/b*)", s.get("chroma")], ["sky level", s.get("sky")],
                  ["subject SNR", f"{s.get('snr_in')} -> {s.get('snr')}"]]
        ov = (R.get("overrides") or {}).get("stretch")
        F.append(["this photo's own settings", " ".join(ov) if ov else "none (class defaults)"])
    elif k in ("tone", "blowout", "balance", "midband", "saturation", "min_smooth", "carpet", "recombine",
               "starcolour"):
        r = n.get("minimal" if k == "min_smooth" else k) or {}
        if r:
            if k == "tone":
                F += [["sky level", r.get("sky")], ["subject level (99th pct in its zone, stars out)", r.get("subject")],
                      ["gap", f"{(r.get('subject') or 0) - (r.get('sky') or 0):.3f} = {r.get('snr')} sky-noise sigmas"]]
            if k in ("balance", "midband", "min_smooth", "tone"):
                F += [["fine noise (1:1)", f"{r.get('fine_in')} -> {r.get('fine')}"],
                      ["4-32 px mottle (1:1)", f"{r.get('mid_in')} -> {r.get('mid')}"]]
            if k == "saturation":
                si, so = r.get("subject_chroma_in") or 0, r.get("subject_chroma") or 0
                ci, co = r.get("chroma_in") or 0, r.get("chroma") or 0
                F += [["subject colour (median chroma)", f"{si:.2f} -> {so:.2f} ({100 * (so / si - 1) if si else 0:+.0f}%)"],
                      ["sky chroma noise", f"{ci:.4f} -> {co:.4f} ({100 * (co / ci - 1) if ci else 0:+.0f}%)"]]
    elif k == "sharpen":
        F += extra.get("sharpen", [])
    elif k == "final":
        o = n.get("output") or {}
        F += [["size", o.get("px", extra.get("final_px", "-"))], ["file", f"{extra.get('final_kb', o.get('kb', '-'))} KB, JPEG quality 95"],
              ["rendered", extra.get("final_date", "-")], ["processing", "2x (drizzle), shrunk to 1x" if R.get("two_x") else "1x"],
              ["settings", f"{R.get('class', '-')} class" + (f" + this photo's own: {', '.join(sorted({f for v in (R.get('overrides') or {}).values() for f in v}))}"
                                                            if R.get("overrides") else "")],
              ["integration", _t(g("stack", "integration_s") or 0)], ["frames stacked", g("stack", "stacked")],
              ["subject SNR in the final", o.get("snr", "-")], ["sky noise in the final", o.get("fine", "-")]]
    elif k == "crop":
        c = n.get("crop") or {}
        if c:
            F += [["kept", f"{c.get('kept_pct')}% of the frame"], ["held back (would cut the subject)", c.get("held")]]
    return [[a, b] for a, b in F if b is not None]


def timings(work: Path, label: str) -> list:
    """How long each step took: the gap between its file and the one before it."""
    seq = [("DBE", f"{label}_bgext.fits"), ("plate solve + colour", f"{label}_pcc.fits"),
           ("AI denoise", f"{label}_pccden.fits"), ("colour smooth + stretch", f"{label}_stretched.fits"),
           ("StarNet split", f"starless_{label}_stretched.fits"), ("protect / hand-back", f"{label}_prot_starless.fits")]
    sd = work / "stages"
    for k in ("tone", "min_smooth", "blowout", "balance", "midband", "saturation", "carpet", "recombine", "starcolour"):
        seq.append((k, f"stages/{k}.jpg"))
    seq += [("final AI denoise", f"{label}_finished_dn.fits"), ("disk lift", f"{label}_finished_lift.fits"),
            ("sharpen", f"{label}_finished_sharp.fits")]
    s2 = work / "ss_2x" / "stages"
    t = []
    for n, f in seq:
        q = work / f
        if f.startswith("stages/") and (s2 / f[7:]).exists():
            q = s2 / f[7:]                         # a 2x render's finisher ran in its 2x pass
        if q.exists():
            t.append((n, q.stat().st_mtime))
    t.sort(key=lambda x: x[1])
    # only the LAST unbroken run: files from an earlier render or a later re-run are not
    # part of it (a gap over 15 min means another session)
    k = len(t) - 1
    while k > 0 and t[k][1] - t[k - 1][1] < 900:
        k -= 1
    t = t[k:]
    return [[t[i][0], round(t[i][1] - t[i - 1][1], 1)] for i in range(1, len(t))]


def made_with(final: Path | None) -> dict:
    """The code behind the images and whether the shipped render predates it."""
    try:
        h = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                           text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        h = ""
    code = [p for p in list((ROOT / "pipeline").glob("*.py")) + list((ROOT / "pipeline" / "presets").glob("*.py"))]
    newest = max(code, key=lambda p: p.stat().st_mtime) if code else None
    d = {"commit": h, "made": time.strftime("%Y-%m-%d %H:%M"),
         "code_changed": time.strftime("%Y-%m-%d %H:%M", time.localtime(newest.stat().st_mtime)) if newest else "",
         "code_file": str(newest.relative_to(ROOT)) if newest else ""}
    if final is not None and final.exists():
        d["render"] = time.strftime("%Y-%m-%d %H:%M", time.localtime(final.stat().st_mtime))
        if newest and final.stat().st_mtime < newest.stat().st_mtime:
            d["warn"] = (f"the shipped render ({d['render']}) predates a pipeline change "
                         f"({d['code_changed']}, {d['code_file']}): re-render to see today's chain")
    return d
