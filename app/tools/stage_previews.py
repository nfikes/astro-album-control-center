#!/usr/bin/env python3
"""Small previews of every pipeline stage of one photo, for the app's recipe book.

Normally made by the render itself (run_galaxy_protected.stage_previews, via
make()) while its intermediates still exist; a 2x render makes them from its
2x pass. By hand, from what the last render left on disk:

  python tools/stage_previews.py ngc246            # one target
  python tools/stage_previews.py --all             # every target with a render
  python tools/stage_previews.py ngc246 --sheet    # also a contact sheet

Writes data/stage_previews/<id>/:
  NN_<stage>.jpg        about 900 px on the long side (tens to ~150 KB)
  NN_<stage>_zoom.png   noise steps only (PNG: JPEG blocks would show in noise): a 1:1 crop of the same sky-and-subject
                        patch at every one of them, to see the noise itself
  index.json            the stages in pipeline order: key, title, what it does
and adds the target to data/stage_previews/index.json (album name -> id).

Display rules, so a preview never invents or hides a change:
  - the LINEAR stages (background extracted, colour calibrated, denoised) share
    ONE stretch, solved on the denoised frame, linked across channels; a raw
    sub and the masters (sky glow still in) get their own;
  - "background removed" is the model's shape, each channel about its median;
  - display-space stages (stretched and after) are shown as they are.
FITS rows are stored bottom-up; previews are flipped to match the JPEG.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits

ROOT = Path(__file__).resolve().parent.parent
LONG = 640           # owner 2026-11-29: "purely for inspection ... KB levels" (was 900)
# owner 2026-12-13 (NGC 6604 in the locked ASIP 3): "Make sure each picture is truthful so I know where the pastel
# defect comes from." STAGE_TRUTH=1: every step also saved LOSSLESS (PNG) at 1600 px -- a 900 px JPEG halves the colour
# resolution (4:2:0), which is itself a pastel look -- and the recipe book reads those.
# Here: previews 1600 px at quality 100 with full colour resolution (4:4:4), finisher steps read from their PNGs.
import os as _os
TRUTH = _os.environ.get("STAGE_TRUTH") == "1"
if TRUTH:
    LONG = 1600
ZOOM = 360            # side of the 1:1 noise crop, in the frame's own pixels

# key, title, what it does, kind. Order = the order the data flows.
STAGES = [
    ("bayer", "Raw sub, Bayer matrix (close-up)", "The telescope's raw FITS: every pixel sits under ONE "
     "colour filter (red, green or blue, in a repeating 2x2 pattern). Shown at 1 photosite = 9 px, "
     "each coloured by its filter, round a star near the centre.", "map"),
    ("subs", "One raw sub", "An ordinary sub as the telescope delivered it (the kept sub with the median "
     "signal-to-noise), debayered (each 2x2 Bayer cell -> one colour pixel): what one exposure holds. "
     "Cropped in round the magenta box, where the Bayer close-up was taken.", "sub"),
    ("sub_frame", "One raw sub (whole frame)", "The same ordinary sub, the whole frame: what the stack, frame "
     "sky and the discard compare against.", "sub"),
    ("discard", "Sub organization: a sub set aside", "The rejected frame with the fewest stars the sub-quality gate "
     "found (cloud, trees, haze), on the same stretch as the kept sub.", "sub"),
    ("skyglow", "Frame sky's own-sky model", "What frame sky takes out of a sub: its large-scale "
     "sky (glow, gradient) outside the protected subject, continued smoothly under it.", "model"),
    ("sub_noglow", "One sub, own sky removed", "The sub minus frame sky's own-sky model "
     "(level kept), on the same stretch.", "sub"),
    ("fs_mask", "Frame sky: protected subject", "What frame sky leaves alone: the blocks it finds 3 sigma "
     "above the sky surface round the target (a galaxy, a halo, a cluster's core), +96 px. Inside, the sky "
     "is continued from around it, never cut out.", "map"),
    ("pin_cross", "Pinned reference vs the first shot", "The frame every sub is registered onto (yellow "
     "outline and crosshair, its own image inside) and the collection's FIRST shot (white) where the "
     "plate-solved registration puts it: the real turn and shift between them.", "map"),
    ("coverage", "Sub coverage", "What share of the subs covers each spot after registration "
     "(alt-az field rotation): yellow = every sub, dark = few. The box is the measured border crop.", "map"),
    ("master1x", "Stack (1x master)", "All subs registered and stacked; linear, sky glow still in. Its "
     "colour cast is the glow's colour plus the camera's raw (unbalanced) Bayer response.", "linear"),
    ("master2x", "2x master (drizzle x2)", "The same subs drizzled onto a grid twice as fine; this is "
     "what the render works on.", "linear"),
    ("bg_model", "DBE: background removed", "The shape of what DBE subtracted: GraXpert's sky model outside "
     "the subject's zone (outlined: its catalogue size placed by the plate solve, x1.75), the smoothest "
     "surface under it.", "model"),
    ("bgext", "DBE: background extracted", "DBE - Dynamic Background Extraction: the glow's gradient AND its "
     "colour removed (the sky comes out neutral), the subject's own light kept; the overall sky level is kept.",
     "linear"),
    ("pcc", "Colour calibrated", "SPCC: star colours matched to Gaia (and the dark-sky colour pass, "
     "when it is on).", "linear"),
    ("sky_swatch", "Sky colour", "The sky's average colour as flat boxes, then at the frame's edges and "
     "centre: what the dark-sky colour pass makes uniform (on for IC 4604 only).", "map"),
    ("pccden", "Denoised (linear)", "AI noise reduction on the linear, colour-calibrated frame.", "linear"),
    ("took_pccden", "What AI denoise took out", "The denoised frame minus the calibrated one.", "model"),
    ("stretched", "Stretched", "Colour smoothing and the tone curve: faint signal lifted.", "display"),
    ("stars", "Stars only (StarNet)", "The star layer, put back near the end.", "display"),
    ("starless", "Starless (StarNet)", "Stars removed: the dust and nebula layer, worked on alone.", "display"),
    ("starless_done", "Starless, protected", "The starless layer as it leaves the split, before any "
     "hand-back.", "display"),
    ("handback", "Starless after hand-back", "StarNet hand-back: extended light the star layer took "
     "(a galaxy's bulge, wide halos) returned to the starless layer. This is what the finisher gets.", "display"),
    ("handback_moved", "What was handed back", "Light moved from the star layer to the starless "
     "(grey = nothing moved; brighter = more). A round spot on a star = a star halo moved, not galaxy light.", "model"),
    ("stars_handback", "Stars after hand-back", "The star layer with that light taken out.", "display"),
    ("tone", "Tone curve", "The tone curve alone, on the starless layer.", "stage"),
    ("min_smooth", "Detail-preserving smooth", "Clusters (minimal finisher): noise shrunk only where the "
     "local variance sits at the noise floor; stars and structure untouched.", "stage"),
    ("took_min_smooth", "Where it smoothed", "The smoothed frame minus the one going in: what the "
     "detail-preserving smooth took (grey = left alone).", "model"),
    ("blowout", "Core HDR", "The tone curve with the bright-core shoulder.", "stage"),
    ("balance", "Noise balance", "Noise evened out to the subject's own level (fine band).", "stage"),
    ("midband", "Mid-band (murk)", "The same attenuation one octave up: the 4-64 px mottle.", "stage"),
    ("took_midband", "What mid-band took out", "After minus before the mid-band step.", "model"),
    ("chroma_smooth", "Colour smoothing (guided)", "Colour averaged by a filter guided by the picture's own "
     "brightness, the same everywhere: colour edges that follow brightness stay, colour blotches on flat sky even "
     "out (owner 12-12: M 8 leopard spots).", "stage"),
    ("chroma_value", "Colour clean-up (by value)", "Colour noise shrunk by each pixel's own value against the "
     "frame's colour noise, the same everywhere (no regions): saturation then multiplies real colour.", "stage"),
    ("saturation", "Saturation", "Colour, weighted toward the subject.", "stage"),
    ("starless_sharpen", "Starless sharpen", "The starless layer sharpened whole, 2-8 px (stars are separate, so "
     "no halos).", "stage"),
    ("carpet", "Star layer, carpet removed", "StarNet's diffuse carpet scaled down; stars kept.", "stage"),
    ("took_carpet", "What the carpet step took out", "The star layer after minus before.", "model"),
    ("star_dr", "Star layer, dynamic range", "The star layer after its dynamic-range curve: faint stars lifted, "
     "bright ones compressed (one curve by brightness, no masks).", "stage"),
    ("recombine", "Stars screened back", "Stars back over the dust layer, highlights, sky level.", "stage"),
    ("starcolour", "Star colour limit", "Over-saturated star wings brought back to white.", "stage"),
    ("took_starcolour", "What the star colour limit changed", "After minus before (brightness).", "model"),
    ("final_denoise", "Final AI denoise", "GraXpert denoise on the finished frame.", "display"),
    ("took_final_denoise", "What the final denoise took out", "After minus before.", "model"),
    ("mscale_nr", "Multiscale noise reduction", "Each octave band shrunk by its own SNR (the last step).", "display"),
    ("took_mscale_nr", "What the noise reduction took out", "After minus before.", "model"),
    ("disk_lift", "Disk lift", "Luminance lift of a galaxy's faint disk, stars held.", "display"),
    ("sharpen", "Sharpen", "Luminance sharpen, galaxy only, stars held.", "display"),
    ("sharpen_detail", "Sharpen: where it changed most (1:1)", "A 1:1 close-up where sharpening changed fine "
     "detail the most, before and after.", "display"),
    ("took_sharpen", "What sharpen added", "After minus before.", "model"),
    ("shrink_px", "Bin 2x2 -> 1: the pixels", "The 2x render's pixels drawn big beside the final's: every 2x2 "
     "block becomes their average (INTER_AREA on an exact half).", "map"),
    ("final", "Final", "The render as it ships (a 2x render, shrunk back to 1x).", "jpeg"),
    ("crop", "Alt-az border crop", "The final with the measured border crop drawn on it "
     "(tools/coverage_crop.py; not applied yet).", "map"),
    ("signature", "Signed", "The final as it ships: the owner's English and Japanese signature, an L "
     "in the bottom-left corner (pipeline/signature.py), on the shipped photo only.", "jpeg"),
    ("signature_corner", "Signature (1:1)", "The bottom-left corner at full resolution, signed.", "display"),
    ("album", "In the album now", "The photo the album shows today: what shipping replaces.", "jpeg"),
    ("raw", "Raw (the album's before)", "The Raw system pipeline's output: our stack, colour-calibrated (SPCC) and "
     "display-stretched -- nothing else. The slider's 'before' in the album.", "jpeg"),
]
NO_ZOOM = {"bg_model", "stars", "carpet", "skyglow", "handback_moved", "stars_handback", "sky_swatch",
           "shrink_px", "pin_cross", "sharpen_detail", "signature_corner"}
DISCARD_NOTE: dict[str, str] = {}
PIN_NAME: dict[str, str | None] = {}   # tid -> the pinned reference sub's name
BAYER_AT: dict[str, tuple] = {}     # tid -> where the Bayer close-up was taken (fractions)
DBE_ZONE: dict[str, tuple] = {}     # tid -> (DBE's zone on the previews, its description)


def _extra_facts(tid: str, src: dict, final: Path, work: Path, label: str) -> dict:
    """Header facts the steps show (the raw sub's, the master's, the extraction's method)."""
    out: dict = {}

    def hdr(p):
        try:
            return fits.getheader(str(p))
        except Exception:                          # noqa: BLE001
            return {}
    if "subs" in src:
        h = hdr(src["subs"][1])
        out["sub_header"] = [[k, h.get(k)] for k in ("TELESCOP", "INSTRUME", "EXPTIME", "GAIN", "FILTER", "CCD-TEMP",
                                                      "BAYERPAT") if h.get(k) is not None]
        if h.get("NAXIS1"):
            out["sub_header"].append(["sensor frame", f"{h.get('NAXIS1')} x {h.get('NAXIS2')} px"])
    h = hdr(ROOT / "siril" / tid / "output" / f"{tid}_master.fits")
    out["master_header"] = [[a, h.get(b)] for a, b in (("filter", "FILTER"), ("gain", "GAIN"),
                                                       ("sensor temperature", "CCD-TEMP"),
                                                       ("exposure per sub (s)", "EXPTIME")) if h.get(b) is not None]
    if h.get("FILTER"):
        out["filter"] = [["filter (calibrated as)", h.get("FILTER")]]
    h2 = hdr(ROOT / "siril" / tid / "output" / f"{tid}_master_2x.fits")
    if h2.get("NAXIS1"):
        out["master2x_size"] = f"{h2.get('NAXIS1')} x {h2.get('NAXIS2')} px"
    if "bgext" in src:
        out["bgmethod"] = hdr(src["bgext"][1]).get("BGMETHOD", "GraXpert's own (made before DBE)")
    if final.exists():
        out["final_kb"] = round(final.stat().st_size / 1024)
        out["final_date"] = time.strftime("%Y-%m-%d %H:%M", time.localtime(final.stat().st_mtime))
    return out


def mark_sample(img: np.ndarray, where: tuple) -> np.ndarray:
    """Box the Bayer close-up's patch on the sub, with a ring round it: the patch is
    only ~20 px of a 900 px preview."""
    out = np.ascontiguousarray(img.copy())
    h, w = out.shape[:2]
    x0, y0, x1, y1 = (int(where[0] * w), int(where[1] * h), int(where[2] * w), int(where[3] * h))
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    half = max(5, (x1 - x0) // 2, (y1 - y0) // 2)
    col = (1.0, 0.25, 0.85)
    cv2.rectangle(out, (cx - half, cy - half), (cx + half, cy + half), col, 1, cv2.LINE_AA)
    cv2.circle(out, (cx, cy), half * 3 + 8, col, 1, cv2.LINE_AA)
    return out


def read_fits(p: Path) -> np.ndarray:
    d = fits.getdata(str(p)).astype(np.float32)
    if d.ndim == 3 and d.shape[0] in (1, 3):
        d = np.moveaxis(d, 0, -1)
    if d.ndim == 2:
        d = d[..., None]
    if d.shape[-1] == 1:
        d = np.repeat(d, 3, axis=-1)
    return d[::-1]                                  # FITS rows are bottom-up


def read_sub(p: Path) -> np.ndarray:
    """A raw CFA sub, debayered by 2x2 superpixel (half size, no interpolation)."""
    with fits.open(str(p)) as h:
        d = h[0].data.astype(np.float32)
        pat = str(h[0].header.get("BAYERPAT", "GRBG")).strip().upper()[:4]
    q = {(0, 0): d[0::2, 0::2], (0, 1): d[0::2, 1::2], (1, 0): d[1::2, 0::2], (1, 1): d[1::2, 1::2]}
    pos = [(0, 0), (0, 1), (1, 0), (1, 1)]
    r = q[pos[pat.index("R")]]
    b = q[pos[pat.index("B")]]
    g = [q[pos[i]] for i, c in enumerate(pat) if c == "G"]
    rgb = np.dstack([r, (g[0] + g[1]) / 2, b])
    return rgb[::-1]


def bayer_closeup(p: Path, cells: int = 40, scale: int = 9) -> np.ndarray:
    """The raw CFA round a star near the centre, each photosite painted with its own
    filter's colour (R site -> red, G -> green, B -> blue), 1 photosite = `scale` px."""
    with fits.open(str(p)) as h:
        d = h[0].data.astype(np.float32)
        pat = str(h[0].header.get("BAYERPAT", "GRBG")).strip().upper()[:4]
    H, W = d.shape
    g = cv2.GaussianBlur(d[0::2, 0::2] + d[1::2, 1::2], (0, 0), 1.0)     # any two sites, half size
    y0, y1, x0, x1 = int(g.shape[0] * 0.35), int(g.shape[0] * 0.65), int(g.shape[1] * 0.3), int(g.shape[1] * 0.7)
    c = g[y0:y1, x0:x1]
    # a clear but unsaturated star: the brightest peak below the frame's top 0.1%
    ok = c < np.percentile(g, 99.95)
    cy, cx = np.unravel_index(int(np.argmax(np.where(ok, c, 0))), c.shape)
    cy, cx = 2 * (cy + y0), 2 * (cx + x0)
    half = cells // 2
    cy, cx = min(max(cy, half), H - half), min(max(cx, half), W - half)
    cy -= cy % 2                                    # keep the 2x2 pattern in phase
    cx -= cx % 2
    crop = d[cy - half:cy + half, cx - half:cx + half]
    lo, hi = float(np.percentile(crop, 5)), float(crop.max())
    v = np.clip((crop - lo) / max(hi - lo, 1e-9), 0, 1) ** 0.5
    rgb = np.zeros(crop.shape + (3,), np.float32)
    for i, ch in enumerate(pat):
        dy, dx = divmod(i, 2)
        rgb[dy::2, dx::2, "RGB".index(ch)] = v[dy::2, dx::2]
    rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    rgb[::scale, :] *= 0.55                         # faint photosite grid
    rgb[:, ::scale] *= 0.55
    # where it came from, as fractions of the picture (rows flipped like the display)
    where = ((cx - half) / W, 1 - (cy + half) / H, (cx + half) / W, 1 - (cy - half) / H)
    return rgb[::-1], where                         # bottom-up rows, like every FITS here


def sky_glow(rgb: np.ndarray, cluster: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """The sky model pipeline/frame_sky.py would take out of this sub, computed by its own
    functions: star-free 32 px blocks, the data-driven SUBJECT MASK (blocks 3 sigma above
    the sky surface that reach the frame centre, +96 px), and the own-sky model that
    continues the sky under the mask from around it. (A coarse median stood in for it
    until 2026-11-26 and ate a globular's bright core: frame sky protects that core.)
    Returns (model, subject mask) at this image's size; the sub is half size, debayered,
    so it is worked on at full size, as frame_sky sees registered frames."""
    sys.path.insert(0, str(ROOT / "pipeline"))
    import frame_sky as FS
    h, w = rgb.shape[:2]
    full = cv2.resize(rgb, (w * 2, h * 2), interpolation=cv2.INTER_CUBIC)
    planes = [np.ascontiguousarray(full[..., c]) for c in range(3)]
    p0 = np.mean(planes, axis=0)
    hp = p0 - cv2.GaussianBlur(p0, (0, 0), 15)
    c0 = p0 > 0
    sig = 1.4826 * float(np.median(np.abs(hp[c0] - np.median(hp[c0]))))
    bright = cv2.dilate((hp > 3 * sig).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    B, F = [], []
    for pl in planes:
        b, f = FS._starfree_blocks(pl, (pl > 0) & ~bright)
        B.append(b - np.nanmedian(b))
        F.append(f)
    grow = FS.MASK_GROW
    if cluster:                                  # as clean_registered does for a cluster
        grow = max(1, int(round(FS.CLUSTER_GROW_PX * max(full.shape[:2]) / 3840 / FS.BLOCK)))
    subj = FS._subject_mask(np.nanmean(np.array(B), axis=0), grow)
    model = np.zeros_like(full)
    for c in range(3):
        m = FS._own_sky_model(B[c], F[c], subj)
        m -= float(np.nanmedian(m[~subj])) if (~subj).any() else 0.0
        model[..., c] = cv2.resize(np.nan_to_num(m).astype(np.float32), (w * 2, h * 2),
                                   interpolation=cv2.INTER_CUBIC)
    model = cv2.resize(model, (w, h), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(subj.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    return model, mask


def crosshair(img: np.ndarray) -> np.ndarray:
    out = np.ascontiguousarray(img.copy())
    h, w = out.shape[:2]
    cx, cy, r = w // 2, h // 2, max(6, w // 20)
    col = (1.0, 0.85, 0.2)
    cv2.line(out, (cx, 0), (cx, cy - r), col, 1, cv2.LINE_AA)
    cv2.line(out, (cx, cy + r), (cx, h - 1), col, 1, cv2.LINE_AA)
    cv2.line(out, (0, cy), (cx - r, cy), col, 1, cv2.LINE_AA)
    cv2.line(out, (cx + r, cy), (w - 1, cy), col, 1, cv2.LINE_AA)
    cv2.circle(out, (cx, cy), r, col, 1, cv2.LINE_AA)
    return out


def read_jpeg(p: Path) -> np.ndarray:
    im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    return im[..., ::-1].astype(np.float32) / 255.0


def small(img: np.ndarray) -> np.ndarray:
    s = LONG / max(img.shape[:2])
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img


def solve_stretch(rgb: np.ndarray) -> tuple[float, float, float]:
    """Linked autostretch: black just under the sky, sky median to 0.15."""
    lum = rgb.mean(axis=-1)
    med = float(np.median(lum))
    mad = float(np.median(np.abs(lum - med))) * 1.4826
    black = max(med - 2.8 * mad, float(lum.min()))
    white = float(np.percentile(lum, 99.98))
    x = (med - black) / max(white - black, 1e-9)
    t = 0.15
    m = x * (t - 1) / (2 * t * x - t - x) if 0 < x < 1 else 0.5
    return black, white, float(np.clip(m, 1e-4, 0.9999))


def sky_noise(rgb: np.ndarray) -> float:
    """Pixel-to-pixel noise of the luminance (a 2 px high-pass), blind to gradients:
    a stack's glow gradient must not count as noise (M 33's did, and its sky washed out)."""
    lum = rgb.mean(axis=-1)
    hp = lum - cv2.GaussianBlur(lum, (0, 0), 2.0)
    return 1.4826 * float(np.median(np.abs(hp - np.median(hp)))) * 1.25


def on_own_sky(rgb: np.ndarray, ref: tuple[float, float, float], offset: float) -> tuple[float, float, float]:
    """ONE mapping for every linear stage, placed on each frame's sky BRIGHTNESS: black
    `offset` under its luminance sky, the same range and curve. Background extraction
    keeps the sky's brightness and changes only its colour and gradient, so the stack and
    the extracted frame show the same sky level and the change you see is the change in
    the data. `offset` is sized from the NOISIEST linear frame, so no frame's noise is
    clipped at black (that clipping painted NGC 246's neutral extracted sky red; a black
    point taken under the stack's lowest channel washed M 33's stack to lavender). A tint
    stronger than that margin shows at full strength: its weakest channel sits at black."""
    black = float(np.median(rgb.mean(axis=-1))) - offset
    return black, black + (ref[1] - ref[0]), ref[2]


def balance(rgb: np.ndarray) -> str:
    """Measured colour balance, sky (darkest 40%) and stars (brightest 0.1%), as R:G:B with G = 1."""
    L = rgb.mean(axis=-1)
    out = []
    for name, m in (("sky", L <= np.percentile(L, 40)), ("stars", L >= np.percentile(L, 99.9))):
        c = [float(np.median(rgb[..., i][m])) for i in range(3)]
        out.append(f"{name} R:G:B {c[0] / max(c[1], 1e-9):.2f} : 1 : {c[2] / max(c[1], 1e-9):.2f}")
    return " · ".join(out)


def stretch_keep_colour(rgb: np.ndarray, black: float, white: float, m: float) -> np.ndarray:
    """Stretch the BRIGHTNESS only and keep every pixel's own R:G:B ratio, as measured.
    A per-channel stretch is steepest at black, exactly where a sky's tint lives, so it
    blew M 33's purple sky (1.20 : 1 : 1.31 in the data) up to 6 : 1 : 8 on screen and sat
    whole channels at black. This shows the tint as it is: a stack's sky, its extracted
    and its calibrated versions at one brightness, each in its true colour."""
    L = rgb.mean(axis=-1)
    Ld = apply_stretch(L, black, white, m)
    ratio = np.clip(rgb / np.maximum(L, 1e-9)[..., None], 0.0, 3.0)
    return np.clip(Ld[..., None] * ratio, 0.0, 1.0)


def apply_stretch(rgb: np.ndarray, black: float, white: float, m: float) -> np.ndarray:
    x = np.clip((rgb - black) / max(white - black, 1e-9), 0, 1)
    return ((m - 1) * x) / ((2 * m - 1) * x - m)


def to_jpeg(rgb01: np.ndarray, path: Path) -> int:
    """JPEG for whole frames; PNG (lossless) when the path says .png: 1:1 close-ups and
    'what this step took out' images are noise, and JPEG stamps its 8x8 blocks into
    noise (owner 2026-11-27 read them as blocky artifacts; the FITS have none)."""
    bgr = (np.clip(rgb01, 0, 1)[..., ::-1] * 255 + 0.5).astype(np.uint8)
    if path.suffix == ".png":
        cv2.imencode(".png", bgr, [cv2.IMWRITE_PNG_COMPRESSION, 9])[1].tofile(str(path))
    else:
        q = ([cv2.IMWRITE_JPEG_QUALITY, 100, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
             if TRUTH else [cv2.IMWRITE_JPEG_QUALITY, 80])
        cv2.imencode(".jpg", bgr, q)[1].tofile(str(path))
    return path.stat().st_size


def crop(img: np.ndarray, at: tuple[float, float]) -> np.ndarray:
    """The noise crop: a tenth of the frame's long side around `at` (1:1 on a 1x frame;
    a 2x frame's crop is the same patch of sky), shown at ZOOM px. uniform_noise.py's
    snapshots crop the same way, so every stage shows the same patch."""
    h, w = img.shape[:2]
    side = max(16, int(0.1 * max(h, w)))
    y = min(max(int(at[0] * h) - side // 2, 0), h - side)
    x = min(max(int(at[1] * w) - side // 2, 0), w - side)
    return cv2.resize(img[y:y + side, x:x + side], (ZOOM, ZOOM), interpolation=cv2.INTER_AREA)


def sources(tid: str, label: str, work: Path, final: Path, two_x: bool,
            bgext: Path | None) -> dict[str, tuple[str, Path]]:
    """stage key -> (how to read it, path)."""
    base = ROOT / "siril" / tid
    src = {
        "master1x": ("fits", base / "output" / f"{tid}_master.fits"),
        "bgext": ("fits", bgext or work / f"{label}_bgext.fits"),
        "pcc": ("fits", work / f"{label}_pcc.fits"),
        "pccden": ("fits", work / f"{label}_pccden.fits"),
        "stretched": ("fits", work / f"{label}_stretched.fits"),
        "stars": ("fits", work / f"starmask_{label}_stretched.fits"),
        "starless": ("fits", work / f"starless_{label}_stretched.fits"),
        "starless_done": ("fits", work / f"{label}_prot_starless.fits"),
        # StarNet hand-back (--recover-split): the finisher is fed these instead
        "handback": ("fits", work / f"{label}_prot_starless_recovered.fits"),
        "stars_handback": ("fits", work / f"starmask_{label}_stretched_recovered.fits"),
        # the finisher's own output (no stage image of its own): the lossless "before" of the
        # final denoise, instead of a compressed snapshot
        "finished": ("fits", work / f"{label}_finished.fits"),
        "final_denoise": ("fits", work / f"{label}_finished_dn.fits"),
        "disk_lift": ("fits", work / f"{label}_finished_lift.fits"),
        "sharpen": ("fits", work / f"{label}_finished_sharp.fits"),
        "mscale_nr": ("fits", work / f"{label}_finished_mnr.fits"),
        "final": ("jpeg", final),
    }
    # the 2x master whenever there is one (the 2x processing node's own image), not only
    # when this call came from a 2x render
    src["master2x"] = ("fits", base / "output" / f"{tid}_master_2x.fits")
    for k in ("tone", "min_smooth", "blowout", "balance", "midband", "chroma_smooth", "chroma_value", "saturation", "starless_sharpen",
              "carpet", "star_dr", "recombine", "starcolour"):
        src[k] = ("jpeg", work / "stages" / f"{k}.jpg")
    def find_sub(name: str) -> Path | None:
        # thrown-out subs live in disposal/discarded_subs/<id>/ (the sub-quality gate)
        hit = [base / "subs" / name, ROOT / "disposal" / "discarded_subs" / tid / name] + \
            list((ROOT / "seestar_stash").glob(f"*/{name}"))
        return next((p for p in hit if p.exists()), None)

    man = base / "output" / f"{tid}_master.subs.json"
    pin = None
    try:
        pin = json.loads(man.read_text(encoding="utf-8")).get("pin")
    except (OSError, ValueError):
        pass
    if not pin:                                    # older stacks: the pin file, by name
        try:
            first = (base / "reference_frame.txt").read_text(encoding="utf-8").split("#")[0].strip()
            pin = first.splitlines()[0].strip() if first else None
        except OSError:
            pass
    if pin and str(pin).isdigit():                 # older stacks recorded a POSITION: its name is
        try:                                       # frozen in reference_frame.txt (_pinned_ref)
            first = (base / "reference_frame.txt").read_text(encoding="utf-8").split("#")[0].strip()
            pin = first.splitlines()[0].strip() if first else pin
        except OSError:
            pass
    if pin and not pin.isdigit() and (p := find_sub(pin)):
        src["pin"] = ("sub", p)                    # the Register step's own image
    PIN_NAME[tid] = pin if pin and not pin.isdigit() else None
    # the Subs step shows an ORDINARY sub (owner 2026-11-26: the pin belongs to Register):
    # the kept sub with the median signal-to-noise by the gate's own measurement
    try:
        kept = list(json.loads(man.read_text(encoding="utf-8")).get("subs") or [])
    except (OSError, ValueError):
        kept = []
    kept = kept or sorted(q.name for q in (base / "subs").glob("*.fit*"))
    snr: dict[str, float] = {}
    cache = ROOT / "data" / "deposit_logs" / "cloud_cache.json"
    if kept and cache.exists():
        want = set(kept)
        for key, row in json.loads(cache.read_text(encoding="utf-8")).items():
            name = key.split("|")[0]
            if name in want and isinstance(row, dict) and row.get("snr") is not None:
                snr[name] = float(row["snr"])
    order = sorted(kept, key=lambda n: snr.get(n, 0.0)) if snr else kept
    for name in order[len(order) // 2:] + order[:len(order) // 2][::-1]:
        if p := find_sub(name):
            src["subs"] = ("sub", p)
            break
    try:
        rej = json.loads((base / "output" / f"{tid}_cloud.json").read_text(encoding="utf-8")).get("rejected") or []
        # the WORST one: fewest stars by the gate's own measurement (its cache, name|size) -- among the frames with a
        # normal sky (at most 1.5x the kept reference sub's). Owner 2026-12-14: "Sub organization for the galaxy side is
        # nearly pure white": M 31's fewest-stars frame was one of ten from a bright-sky night (sky 4,600 against the
        # kept 1,800), which on the kept sub's stretch is a white card; a clouded frame under a normal sky shows WHY a
        # sub is set aside. A bright-sky frame is still chosen when no other was thrown out.
        stars: dict[str, int] = {}
        sky: dict[str, float] = {}
        ref_name = src["subs"][1].name if "subs" in src else ""
        ref_sky = 0.0
        cache = ROOT / "data" / "deposit_logs" / "cloud_cache.json"
        if rej and cache.exists():
            want = set(rej)
            for key, row in json.loads(cache.read_text(encoding="utf-8")).items():
                name = key.split("|")[0]
                if not isinstance(row, dict):
                    continue
                if name in want and "stars" in row:
                    stars[name] = min(stars.get(name, 1 << 30), int(row["stars"]))
                    if row.get("sky"):
                        sky[name] = float(row["sky"])
                if ref_name and name == ref_name and row.get("sky"):
                    ref_sky = float(row["sky"])
        lim = 1.5 * (ref_sky or (float(np.median(list(sky.values()))) if sky else 0.0))
        normal = (lambda n: sky.get(n, 0.0) <= lim) if lim else (lambda n: True)
        for name in sorted(rej, key=lambda n: (not normal(n), stars.get(n, 1 << 30))):
            if p := find_sub(name):
                src["discard"] = ("sub", p)
                DISCARD_NOTE[tid] = (f"{stars[name]} stars found, the fewest of the {len(rej)} thrown out"
                                     + (" under a normal sky" if lim and normal(name) else "")
                                     if name in stars else f"one of the {len(rej)} thrown out")
                break
    except (OSError, ValueError):
        pass
    album = sorted((ROOT / "photos").glob(f"{_stem(tid)}_*_conditioned.jpg"))
    if album:
        src["album"] = ("jpeg", album[-1])
        if (r := album_raw(album[-1])) is not None:
            src["raw"] = ("jpeg", r)
    return src


def album_raw(conditioned: Path) -> Path | None:
    """The raw paired with an album photo (data/photo_options.json: the 'before' of its slider)."""
    try:
        bp = json.loads((ROOT / "data" / "photo_options.json").read_text(encoding="utf-8")).get("byPath") or {}
        dl = (bp.get(f"photos/{conditioned.name}") or {}).get("downloads") or []
        if len(dl) == 2 and dl[0].get("path") and (ROOT / dl[0]["path"]).exists():
            return ROOT / dl[0]["path"]
    except (OSError, ValueError):
        pass
    return None


def _stem(tid: str) -> str:
    sys.path.insert(0, str(ROOT / "pipeline"))
    import pipelines as P
    t = P.TARGETS.get(tid)
    return (t.ship_stem or t.obj_name) if t else tid


def coverage_image(tid: str, final_pv: np.ndarray | None) -> tuple[np.ndarray | None, str]:
    """The sub-coverage map (tools/coverage_crop.py's model, from the sub headers) with
    the measured crop as a box; ('', note) when the headers are not on disk."""
    try:
        sys.path.insert(0, str(ROOT / "tools"))
        import coverage_crop as CC
        import footprint as F
        mp = ROOT / "siril" / tid / "output" / f"{tid}_master.subs.json"
        if mp.exists():
            m = json.loads(mp.read_text(encoding="utf-8"))
        else:                                       # older stacks: every staged sub, the pin file
            first = ""
            try:
                first = (ROOT / "siril" / tid / "reference_frame.txt").read_text(encoding="utf-8").split("#")[0].strip()
            except OSError:
                pass
            m = {"subs": sorted(q.name for q in (ROOT / "siril" / tid / "subs").glob("*.fit")),
                 "pin": first.splitlines()[0].strip() if first else None}
        names = list(m.get("subs") or [])
        idx = {p.name: p for p in (ROOT / "siril" / tid / "subs").glob("*.fit")}
        stash = {}
        frames = []
        for n in names:
            p = idx.get(n)
            if p is None:
                if not stash:
                    stash = {q.name: q for q in (ROOT / "seestar_stash").glob("*/*.fit")}
                p = stash.get(n)
            if p is not None and (f := F.header_frame(fits.getheader(p))):
                frames.append(f)
        if not frames:
            return None, "no sub headers on disk"
        pin = m.get("pin")
        pp = idx.get(pin) or stash.get(pin) if pin else None
        ref = (F.header_frame(fits.getheader(pp)) if pp else None) or frames[0]
        cov = CC.coverage_map(frames, ref)
    except Exception as e:                          # noqa: BLE001
        return None, f"coverage not computed ({type(e).__name__}: {e})"
    h, w = (final_pv.shape[:2] if final_pv is not None else (900, int(900 * 1960 / 3640)))
    heat = cv2.applyColorMap((np.clip(cov, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    img = cv2.resize(heat, (w, h), interpolation=cv2.INTER_NEAREST)[..., ::-1].astype(np.float32) / 255
    note = f"{len(frames)} subs; {100 * float((cov < 0.6).mean()):.0f}% of the frame under 60% covered"
    return _box(img, tid), note


def _plan_crop(tid: str) -> dict:
    """The plan's crop for this photo: the native frame shape, from its registration record
    (registration_record.native_crop, as pipelines._crop_shipped applies it)."""
    try:
        import registration_record as RR
        from astropy.io import fits as _f
        rec = RR.load(tid, ROOT)
        sub = next(iter(sorted((ROOT / "siril" / tid / "subs").glob("*.fit*"))), None)
        if not rec or not rec.get("H") or sub is None:
            return {"crop": False, "why": "no registration record"}
        h = _f.getheader(str(sub))
        cov = RR.coverage(rec, rec["ref"])
        hard = None
        sys.path.insert(0, str(ROOT / "pipeline"))
        import pipelines as _P
        fin = ROOT / "siril" / tid / "output" / f"{tid}full_protected.jpg"
        if fin.exists():                                 # as _crop_shipped does (every class)
            import obstruction as OB
            m = OB.detect(cv2.imdecode(np.fromfile(str(fin), np.uint8), cv2.IMREAD_COLOR))
            hard = OB.cells(m, cov.shape) if m.any() else None
        return RR.native_crop(cov, h["NAXIS1"] / h["NAXIS2"], hard=hard)
    except Exception as e:                                    # noqa: BLE001
        return {"crop": False, "why": f"{type(e).__name__}: {e}"}


def _box(img: np.ndarray, tid: str) -> np.ndarray:
    """Draw data/coverage_crop.json's box (in the 1960x3640 picture frame) on img."""
    try:
        c = json.loads((ROOT / "data" / "coverage_crop.json").read_text(encoding="utf-8")).get(tid)
    except (OSError, ValueError):
        c = None
    if not c or c.get("review") or not any(c.get(k) for k in ("left", "right", "top", "bottom")):
        return img
    h, w = img.shape[:2]
    sx, sy = w / 1960, h / 3640
    out = np.ascontiguousarray(img.copy())
    cv2.rectangle(out, (int(c["left"] * sx), int(c["top"] * sy)),
                  (w - 1 - int(c["right"] * sx), h - 1 - int(c["bottom"] * sy)), (1.0, 1.0, 1.0), 2)
    return out


def why_absent(k: str, tid: str) -> str:
    """Why stage `k` has no image for this photo, in the owner's words."""
    base = ROOT / "siril" / tid
    if k == "discard":
        try:
            rej = json.loads((base / "output" / f"{tid}_cloud.json").read_text(encoding="utf-8")).get("rejected") or []
        except (OSError, ValueError):
            rej = None
        return ("no sub was thrown out for this photo" if rej == [] else
                "the thrown-out subs are no longer on disk" if rej else "no record of thrown-out subs")
    if k in ("subs", "bayer", "skyglow", "sub_noglow", "fs_mask", "pin_cross"):
        return "the pinned reference sub is not on disk"
    if k == "master2x":
        return "no 2x master: this photo renders at 1x"
    if k == "coverage":
        return "the subs' headers are not on disk"
    if k == "album":
        return "not in the album yet"
    if k == "raw":
        return "no raw paired with the album photo yet (Ship makes it from the Raw pipeline)"
    if k in ("crop", "final"):
        return "no render on disk"
    return "this photo's chain does not make it (the step is off, or not part of its finisher)"


def make(tid: str, label: str | None = None, work: Path | None = None, final: Path | None = None,
         two_x: bool = False, bgext: Path | None = None, sheet: bool = False, remade: str = "") -> int:
    label = label or f"{tid}full"
    work = work or ROOT / "siril" / tid / "work_prot"
    final = final or ROOT / "siril" / tid / "output" / f"{tid}full_protected.jpg"
    out = OUT_ROOT / tid
    out.mkdir(parents=True, exist_ok=True)
    src = {k: v for k, v in sources(tid, label, work, final, two_x, bgext).items() if v[1].exists()}
    try:
        status = target_status(tid, plan=PLAN)
    except Exception as e:                         # noqa: BLE001
        print(f"  status: {type(e).__name__}: {e}")
        status = {}
    if status.get("handback") == "off":            # left over from an older render: not used now
        for k in ("handback", "stars_handback"):
            src.pop(k, None)
    stage_dir = work / "stages"
    # a 2x render's finisher snapshots are in its 2x pass's folder (only that pass's FITS
    # are deleted); prefer them, unless a later re-run made fresher ones at 1x
    s2 = work / "ss_2x" / "stages"
    if s2.is_dir() and any(s2.glob("*.jpg")) and (
            not stage_dir.is_dir() or s2.stat().st_mtime >= stage_dir.stat().st_mtime):
        stage_dir = s2
        for k in ("tone", "min_smooth", "blowout", "balance", "midband", "chroma_smooth", "chroma_value", "saturation",
                  "starless_sharpen", "carpet", "star_dr", "recombine", "starcolour"):
            if (stage_dir / f"{k}.jpg").exists():
                src[k] = ("jpeg", stage_dir / f"{k}.jpg")
            else:
                src.pop(k, None)

    if TRUTH:                                       # the finisher's lossless steps, never its JPEG snapshots
        for k, (how, p) in list(src.items()):
            if how == "jpeg" and Path(p).suffix == ".jpg" and Path(p).with_suffix(".png").exists():
                src[k] = (how, Path(p).with_suffix(".png"))
    # the crop centre: the finisher's (zoom.json), else the frame centre, as it uses
    try:
        at = tuple(json.loads((stage_dir / "zoom.json").read_text(encoding="utf-8"))["centre"])
    except (OSError, ValueError, KeyError):
        at = (0.5, 0.5)

    # Read each stage once: keep a preview-size copy, cut the noise crop from the full
    # resolution frame right away and let the frame go (a 2x frame is ~400 MB).
    pv: dict[str, np.ndarray] = {}
    zooms: dict[str, np.ndarray] = {}
    for k, (how, p) in list(src.items()):
        try:
            img = read_fits(p) if how == "fits" else read_sub(p) if how == "sub" else read_jpeg(p)
        except Exception as e:                     # noqa: BLE001
            print(f"  {k}: unreadable ({type(e).__name__}: {e})")
            continue
        pv[k] = small(img)
        zf = stage_dir / f"{k}_zoom.png"          # the finisher's lossless 1:1 crop, else its JPEG
        if not zf.exists():
            zf = stage_dir / f"{k}_zoom.jpg"
        if k not in NO_ZOOM:
            # finisher steps are 900 px snapshots: their crop was cut at full size by the finisher
            zooms[k] = read_jpeg(zf) if how == "jpeg" and zf.exists() else \
                (crop(img, at) if how != "jpeg" or k == "final" else None)
        if k == "subs":
            # the pinned sub also gives: its raw Bayer close-up, its sky glow, the sub with
            # that glow removed, and the reference frame with the stacking grid's centre
            try:
                pv["bayer"], BAYER_AT[tid] = bayer_closeup(p)
            except Exception as e:                 # noqa: BLE001
                print(f"  bayer: {type(e).__name__}: {e}")
            pv["subs_full"] = pv["subs"]
            pv["sub_frame"] = pv["subs"]
            src.setdefault("sub_frame", src["subs"])
            if zooms.get("subs") is not None:
                zooms["sub_frame"] = zooms["subs"]
            if tid in BAYER_AT:                    # owner: the raw sub "zoomed in a bit", round the box
                x0f, y0f, x1f, y1f = BAYER_AT[tid]
                cw = ch = 0.5
                ox = min(max((x0f + x1f) / 2 - cw / 2, 0.0), 1 - cw)
                oy = min(max((y0f + y1f) / 2 - ch / 2, 0.0), 1 - ch)
                H_, W_ = img.shape[:2]
                pv["subs"] = small(img[int(oy * H_):int((oy + ch) * H_), int(ox * W_):int((ox + cw) * W_)])
                BAYER_AT[tid] = ((x0f - ox) / cw, (y0f - oy) / ch, (x1f - ox) / cw, (y1f - oy) / ch)
            sys.path.insert(0, str(ROOT / "pipeline"))
            import pipelines as _P
            glow, fs_mask = sky_glow(img, cluster=_P.TARGETS[tid].preset == "cluster")
            pv["skyglow"] = small(glow)
            ng = img - glow
            pv["sub_noglow"] = small(ng)
            pv["fs_mask"] = small(fs_mask.astype(np.float32))
            zooms["sub_noglow"] = crop(ng, at)
            src.setdefault("fs_mask", src["subs"])
            src.setdefault("bayer", src["subs"])
            src.setdefault("sub_noglow", src["subs"])
            src.setdefault("skyglow", src["subs"])
            del glow, ng
        del img
    zooms = {k: v for k, v in zooms.items() if v is not None}
    ref = pv.get("pccden", pv.get("pcc", pv.get("bgext")))
    # ONE fixed mapping for every linear stage of this photo (masters, extracted, calibrated,
    # denoised): the same black, white and curve for all, so a pixel value means the same on
    # every one and the before/after shows only what the data did. Black sits 2.8 x the
    # noisiest frame's noise under the DARKEST smoothed sky of any of them: nothing clips,
    # not the dark end of a stack's glow gradient (NGC 246's top half went black when black
    # was measured from the frame's middle) and not a tinted channel. The curve puts the
    # denoised frame's sky at 0.15. Colour is kept as measured (stretch_keep_colour).
    stretch = None
    lin_keys = [k for k, *_r, kd in STAGES if kd == "linear" and k in pv]
    if ref is not None and lin_keys:
        noise = max(sky_noise(pv[k]) for k in lin_keys)
        darkest = min(float(np.percentile(cv2.GaussianBlur(pv[k].mean(axis=-1), (0, 0), 6), 1))
                      for k in lin_keys)
        b0 = darkest - 2.8 * noise
        w0 = float(np.percentile(ref.mean(axis=-1), 99.98))
        x = (float(np.median(ref.mean(axis=-1))) - b0) / max(w0 - b0, 1e-9)
        t = 0.15
        m = x * (t - 1) / (2 * t * x - t - x) if 0 < x < 1 else 0.5
        stretch = (b0, w0, float(np.clip(m, 1e-4, 0.9999)))
    # one stretch for every single-sub image (kept, thrown out, glow removed): a cloudy
    # sub then LOOKS cloudy next to the kept one instead of being re-stretched to match
    sub_stretch = solve_stretch(pv.get("subs_full", pv.get("subs"))) if "subs" in pv else None
    sys.path.insert(0, str(ROOT / "pipeline"))
    import pipelines as P
    import stage_extras as SE
    fs_on = P.uses_frame_sky(tid)
    EX: dict = {}           # step key -> (image, note): images made here, not read
    FX: dict = {}           # step key -> its own measured facts
    CV: dict = {}           # step key -> its measured transfer curve
    ZX: dict = {}           # step key -> its 1:1 close-up made here
    R = SE.readings(tid)
    extra = _extra_facts(tid, src, final, work, label)

    def _try(what, fn):
        try:
            return fn()
        except Exception as e:                     # noqa: BLE001
            print(f"  {what}: {type(e).__name__}: {e}")
            return None
    # Register: the pinned reference against the first shot (owner, row 2)
    pin_img = np.clip(apply_stretch(pv["pin"], *(sub_stretch or solve_stretch(pv["pin"]))), 0, 1) if "pin" in pv else None
    got = _try("pin frames", lambda: SE.pin_frames(tid, PIN_NAME.get(tid), pin_img))
    if got and got[0] is not None:
        EX["pin_cross"] = (got[0], "yellow = the pinned reference (its own image inside), white = the first shot")
    elif pin_img is not None:
        EX["pin_cross"] = (crosshair(pin_img), "no plate-solved registration record: the pin and its centre")
    if got:
        FX["pin_cross"] = got[1]
    if "pin" in src:
        src.setdefault("pin_cross", src["pin"])
    # Dark-sky colour: the sky's colour as flat boxes (row 7)
    if "pcc" in pv and stretch:
        got = _try("sky swatches", lambda: SE.sky_swatches(pv["pcc"], lambda c: stretch_keep_colour(c, *stretch)))
        if got:
            EX["sky_swatch"] = (got[0], "dark-sky colour pass " + ("ON" if status.get("sky_colour") == "on" else
                                "off: the sky colour passes through unchanged") + " for this photo")
            FX["sky_swatch"] = got[1]
            src.setdefault("sky_swatch", src["pcc"])
    # What each subtractive step took out (C1)
    first = lambda *ks: next((k for k in ks if k in pv), None)
    for key, b, a in (("took_pccden", first("pcc"), "pccden"), ("took_min_smooth", first("tone"), "min_smooth"),
                      ("took_midband", first("balance"), "midband"),
                      ("took_carpet", first("stars_handback", "stars"), "carpet"),
                      ("took_starcolour", first("recombine"), "starcolour"),
                      ("took_final_denoise", first("finished", "starcolour", "recombine"), "final_denoise"),
                      ("took_sharpen", first("disk_lift", "final_denoise", "starcolour"), "sharpen"),
                      ("took_mscale_nr", first("sharpen", "disk_lift", "final_denoise", "finished", "starcolour"),
                       "mscale_nr")):
        if b and a in pv:
            got = _try(key, lambda: SE.took(pv[b], pv[a]))
            if got:
                EX[key] = got
                src.setdefault(key, src[a])
                if zooms.get(b) is not None and zooms.get(a) is not None and zooms[b].shape == zooms[a].shape:
                    ZX[key] = SE.took(zooms[b], zooms[a])[0]
    # measured transfer curves (rows 13, 14, C12)
    for key, b, a, chroma in (("stretched", first("pccden", "pcc"), "stretched", False),
                              ("tone", first("handback", "starless_done", "starless"), "tone", False),
                              ("blowout", first("tone"), "blowout", False),
                              ("saturation", first("midband", "balance", "min_smooth", "tone"), "saturation", True)):
        if b and a in pv:
            c = _try(f"{key} curve", lambda: SE.curve(pv[b], pv[a], chroma))
            if c:
                CV[key] = dict(c, before=b)
    # DBE: its zone on the model (row 5)
    if "bgext" in pv:
        got = _try("dbe zone", lambda: SE.dbe_zone(tid, pv["bgext"], pv.get("master1x")))
        if got:
            DBE_ZONE[tid] = got
            extra["dbe_line"] = got[1]
    # Sharpen: its own close-up where it changed most, and the stars (rows 25, C14)
    sb = next((k for k in ("disk_lift", "final_denoise") if k in src), None)
    if "sharpen" in src and sb:
        def _sharp():
            b_, a_ = read_fits(src[sb][1]), read_fits(src["sharpen"][1])
            cb, ca, fx, _w = SE.detail_crop(b_, a_)
            fb, rb = SE.star_profile(b_)
            fa, ra = SE.star_profile(a_)
            del b_, a_
            return cb, ca, fx + [["star FWHM (held stars)", f"{fb} -> {fa} px"],
                                 ["darkest ring round stars (vs the star's peak)", f"{rb} -> {ra}"]]
        got = _try("sharpen close-up", _sharp)
        if got:
            cb, ca, fx = got
            sep = np.ones((cb.shape[0], 8, 3), np.float32)
            EX["sharpen_detail"] = (np.clip(np.concatenate([cb, sep, ca], axis=1), 0, 1), "left: before, right: after (1:1)")
            FX["sharpen_detail"] = fx
            extra["sharpen"] = fx[1:]
            src.setdefault("sharpen_detail", src["sharpen"])
    # Bin 2x2 -> 1: the pixels (row 26)
    big = work / "ss_2x" / f"{label}_protected.jpg"
    if big.exists() and final.exists():
        got = _try("pixel blocks", lambda: SE.pixel_blocks(read_jpeg(big), read_jpeg(final)))
        if got and got[0] is not None:
            EX["shrink_px"] = (got[0], "left: the 2x render's pixels; right: the final's (one 2x2 block outlined)")
            FX["shrink_px"] = got[1]
            src.setdefault("shrink_px", ("jpeg", big))

    for old in list(out.glob("*.jpg")) + list(out.glob("*.png")):
        old.unlink()
    index, tiles = [], []
    for n, (k, title, does, kind) in enumerate(STAGES):
        img, note = None, ""
        if k == "coverage":
            img, note = coverage_image(tid, pv.get("final"))
        elif k in ("signature", "signature_corner") and "final" in pv:
            try:
                sys.path.insert(0, str(ROOT / "pipeline"))
                import signature as SG
                fin = np.clip(pv["final"], 0, 1)
                if k == "signature_corner" and Path(final).exists():   # 1:1 = the full-size final
                    full = cv2.imdecode(np.fromfile(str(final), np.uint8), cv2.IMREAD_COLOR)
                    if full is not None:
                        fin = full[..., ::-1].astype(np.float32) / 255.0
                if PLAN:                                      # shipping crops first, then signs
                    c = _plan_crop(tid)
                    if c.get("crop"):
                        h, w = fin.shape[:2]
                        sx, sy = w / c["of"][0], h / c["of"][1]
                        fin = fin[int(c["top"] * sy):int((c["top"] + c["height"]) * sy),
                                  int(c["left"] * sx):int((c["left"] + c["width"]) * sx)]
                sg = SG.sign_array(fin)
                # shown as the website shows it: a portrait frame turned a quarter clockwise
                # (publish turns the file the same way), the signature upright at bottom left
                land = np.ascontiguousarray(np.rot90(sg, k=-1)) if sg.shape[0] > sg.shape[1] else sg
                Hl, Wl = land.shape[:2]
                lay = SG._layout(Wl, Hl, SG.marks())
                if not lay:
                    note = "no signature yet (signature/marks/ is empty)"
                elif k == "signature":
                    img, note = land, ("as published: landscape, signed bottom left; on the shipped photo only "
                                       "(the render and the sky dome stay clean)")
                else:
                    x1 = max(x + a.shape[1] for x, _, a in lay)
                    y0 = min(y for _, y, _ in lay)
                    pad = int(0.03 * min(Hl, Wl))
                    img = land[max(y0 - pad, 0):, :min(x1 + 4 * pad, Wl)]
                    note = f"1:1, landscape as published; the signature's corner of a {Wl} x {Hl} photo"
            except Exception as e:                            # noqa: BLE001
                note = f"signature preview failed ({type(e).__name__}: {e})"
        elif k == "crop" and "final" in pv and PLAN:
            c = _plan_crop(tid)
            img = np.ascontiguousarray(np.clip(pv["final"], 0, 1).copy())
            if c.get("crop"):
                h, w = img.shape[:2]
                sx, sy = w / c["of"][0], h / c["of"][1]
                cv2.rectangle(img, (int(c["left"] * sx), int(c["top"] * sy)),
                              (int((c["left"] + c["width"]) * sx) - 1, int((c["top"] + c["height"]) * sy) - 1),
                              (1.0, 1.0, 1.0), 3)
                note = (f"the telescope's own frame shape ({c['aspect']:.4f}): keeps {100 * c['kept']:.0f}% of the "
                        f"frame, {100 * c['bad_inside']:.0f}% of the poorly covered edge left in (up to 45% allowed)")
            else:
                note = "no crop: " + c.get("why", "")
        elif k == "crop" and "final" in pv:
            img = _box(np.clip(pv["final"], 0, 1), tid)
            try:
                c = json.loads((ROOT / "data" / "coverage_crop.json").read_text(encoding="utf-8")).get(tid) or {}
            except (OSError, ValueError):
                c = {}
            note = ("no crop measured" if not c else "model and data disagree: flagged, not cropped"
                    if c.get("review") else f"keeps {100 * c.get('kept', 1):.0f}% of the frame")
        elif k == "skyglow" and "skyglow" in pv:
            g = pv["skyglow"] - np.median(pv["skyglow"].reshape(-1, 3), axis=0)
            s = float(np.percentile(np.abs(g), 99.5)) or 1e-9
            img = 0.5 + 0.5 * np.clip(g / s, -1, 1)
            note = ("frame sky is ON for this target: it removes glow like this from every registered sub"
                    if fs_on else "illustration: frame sky is OFF for this target (nebula fields keep "
                    "their own glow); background extraction on the stack handles it instead")
        elif k in ("bayer", "pin_cross") and k in pv:
            img = np.clip(pv[k], 0, 1)
        elif k == "fs_mask" and "fs_mask" in pv and "subs" in pv and sub_stretch:
            base = np.clip(apply_stretch(pv.get("subs_full", pv["subs"]), *sub_stretch), 0, 1)
            m = pv["fs_mask"][..., None] > 0.5
            img = np.where(m, base * 0.55 + np.array([0.0, 0.45, 0.15], np.float32), base * 0.6)
            note = (f"protected: {100 * float(m.mean()):.0f}% of the frame (green); "
                    + ("frame sky is ON for this target" if fs_on else "frame sky is OFF for this target: shown as it would be"))
        elif kind == "sub" and k in pv and sub_stretch:
            img = apply_stretch(pv[k], *sub_stretch)
            note = DISCARD_NOTE.get(tid, "") if k == "discard" else "same stretch as the kept sub"
            if k == "subs" and tid in BAYER_AT:
                img = mark_sample(np.clip(img, 0, 1), BAYER_AT[tid])
                note = "magenta box (ringed): where the Bayer close-up was taken"
            if k == "sub_noglow" and not fs_on:
                note = "illustration: frame sky is OFF for this target"
        elif k == "handback_moved" and "handback" in pv and "starless_done" in pv \
                and pv["handback"].shape == pv["starless_done"].shape:
            dm = (pv["handback"] - pv["starless_done"]).mean(axis=2)
            s = float(np.percentile(np.abs(dm), 99.9)) or 1e-9
            img = np.repeat((0.5 + 0.5 * np.clip(dm / s, -1, 1))[..., None], 3, axis=2)
            yy, xx = np.unravel_index(int(np.argmax(cv2.GaussianBlur(dm, (0, 0), 3))), dm.shape)
            note = (f"most light moved at ({xx / dm.shape[1]:.0%} across, {yy / dm.shape[0]:.0%} down); "
                    f"scale +/-{s:.4f}")
        elif k == "bg_model":
            # the extraction is of the 1x master: the 2x (drizzle) master's sharper stars would show
            # as dots in the difference that the background never had (owner 2026-11-28)
            mk = "master1x" if "master1x" in pv else "master2x"
            if mk in pv and "bgext" in pv and pv[mk].shape == pv["bgext"].shape:
                diff = pv[mk] - pv["bgext"]
                diff = diff - np.median(diff.reshape(-1, 3), axis=0)
                s = float(np.percentile(np.abs(diff), 99.5)) or 1e-9
                img = 0.5 + 0.5 * np.clip(diff / s, -1, 1)
                note = f"grey = average; brighter = more removed (+/-{s:.5f} of full scale)"
                z_, line_ = DBE_ZONE.get(tid, (None, ""))
                if z_ is not None and z_.shape == img.shape[:2]:
                    img = np.ascontiguousarray(img.astype(np.float32))
                    cs_, _h = cv2.findContours(z_.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                    cv2.drawContours(img, cs_, -1, (1.0, 0.8, 0.1), 2, cv2.LINE_AA)
                    note += "; yellow = the subject's zone (DBE keeps GraXpert's model only outside it)"
        elif k in EX:
            img, note = EX[k]
        elif k in pv:
            if kind == "own":
                img = apply_stretch(pv[k], *solve_stretch(pv[k]))
                note = "own stretch (linear; the sky glow is still in)"
            elif kind == "linear" and stretch:
                img = stretch_keep_colour(pv[k], *stretch)
                note = balance(pv[k]) + "  (one fixed mapping for every linear stage; colour as measured)"
            else:
                img = np.clip(pv[k], 0, 1)
        if img is None:
            continue
        f = out / f"{n:02d}_{k}.{'png' if k.startswith('took_') or kind == 'model' else 'jpg'}"
        kb = to_jpeg(img, f) / 1024
        entry = {"key": k, "title": title, "does": does, "file": f.name, "kb": round(kb), "note": note,
                 "source": str(src[k][1].relative_to(ROOT)) if k in src and src[k][1].is_relative_to(ROOT) else "",
                 "made": src[k][1].stat().st_mtime if k in src else 0}
        fx = list(FX.get(k) or []) + (_try("facts", lambda: SE.facts(k, tid, R, {}, extra)) or [])
        if fx:
            entry["facts"] = [[str(a), str(b)] for a, b in fx]
        if kind == "linear" and k in pv:
            # owner 2026-12-04: the album's pipeline gets the user pipelines' stretch switch -- the node shows its EXACT
            # output (linear, near black) and the switch shows the stretched view above
            ef = out / f"{n:02d}_{k}_exact.jpg"
            to_jpeg(np.clip(pv[k], 0, 1), ef)
            entry["exact"] = ef.name
        if k in CV:
            entry["curve"] = CV[k]
        if k in ZX:
            zf = out / f"{n:02d}_{k}_zoom.png"
            entry["zoom"] = zf.name
            entry["kb"] += round(to_jpeg(np.clip(ZX[k], 0, 1), zf) / 1024)
        if k in zooms:
            z = zooms[k]
            if kind == "linear" and stretch:
                z = stretch_keep_colour(z, *stretch)
            elif kind == "own":
                z = apply_stretch(z, *solve_stretch(pv[k]))
            elif kind == "sub" and sub_stretch:
                z = apply_stretch(z, *sub_stretch)
            zf = out / f"{n:02d}_{k}_zoom.png"
            entry["zoom"] = zf.name
            entry["kb"] += round(to_jpeg(np.clip(z, 0, 1), zf) / 1024)
        index.append(entry)
        tiles.append((title, img))

    have = {e["key"] for e in index}
    absent = {k: why_absent(k, tid) for k, *_r in STAGES if k not in have}
    (out / "index.json").write_text(json.dumps(
        {"target": tid, "format": FORMAT, "two_x": two_x, "status": status, "stages": index,
         # every step the chain ran has its image (its own files were on disk, or re-made)
         "complete": all(k in src for k in CHAIN_FILES), "remade": remade, "absent": absent,
         "linear_stretch": stretch, "made_with": _try("made with", lambda: SE.made_with(final)) or {},
         "timings": _try("timings", lambda: SE.timings(work, label)) or [],
         "zoom": {"centre": list(at), "fraction": 0.1, "px": ZOOM}}, indent=1), encoding="utf-8")
    if sheet and tiles:
        _sheet(out, tiles)
    _register(tid)
    kb = sum(s["kb"] for s in index)
    print(f"  stage previews: {tid}: {len(index)} stages, {kb} KB -> {out.relative_to(ROOT)}")
    return len(index)


FORMAT = 22           # bump when the set of stages or their display changes
# THE PLAN's own stage images (owner 2026-11-28: "make sure in the APP everything is up to date
# ... shows exactly what runs for the exact pipeline we have established"): `--plan` re-runs the
# whole chain from the master with pipelines.plan_args + the plan's background (the sky-only fit)
# into data/stage_previews_plan/<id>/, the folder the Pipelines view reads in its Plan view; the
# crop and signature stages show the plan's native-shape crop and the signature on top of it.
OUT_ROOT = ROOT / "data" / "stage_previews"
PLAN = False
CHAIN_FILES = ("bgext", "pcc", "pccden", "stretched")     # the render's own intermediates
REGEN_FREE = 15e9     # disk a 1x re-run may use (a 1x chain writes ~1-2 GB)


def regenerate(tid: str, plan: bool = False) -> tuple[str, Path | None]:
    """The render's own files are gone (work_prot cleaned): re-run the WHOLE chain at 1x
    from the 1x master into siril/<id>/_stage_regen -- background extraction as the
    pipeline does it, then the render with the target's own settings -- so every stage it
    runs gets its image (owner 2026-11-26: "ensure that everything gets calculated and
    picture added to the pipeline when I request that image"). The shipped render and its
    files are never touched; the caller deletes the scratch once the previews are made."""
    import shutil
    import subprocess
    sys.path.insert(0, str(ROOT / "pipeline"))
    import pipelines as P
    plan = plan or bool(getattr(P, "USE_PLAN", False))       # production runs the plan
    t = P.TARGETS.get(tid)
    if t is None or t.preset not in P.PROTECTED_PRESET_ARGS:
        return "no protected-chain settings for this target", None
    master = ROOT / "siril" / tid / "output" / f"{tid}_master.fits"
    if not master.exists():
        return "no master on disk to re-run the chain from", None
    if shutil.disk_usage(str(master.parent)).free < REGEN_FREE:
        return f"not re-run: under {REGEN_FREE / 1e9:.0f} GB free", None
    reg = ROOT / "siril" / tid / ("_stage_regen_plan" if plan else "_stage_regen")
    shutil.rmtree(reg, ignore_errors=True)
    (reg / "work").mkdir(parents=True)
    label = f"{tid}full"
    bg = reg / "work" / f"{label}_bgext.fits"
    print("  the render's files are gone: re-running the chain at 1x from the master", flush=True)
    print("  background extraction…", flush=True)
    P.graxpert_bgext(master, bg, method=P.PLAN_BGEXT if plan else "")
    if not bg.exists():
        return "background extraction made nothing", None
    cmd = [sys.executable, str(ROOT / "pipeline" / "presets" / "run_galaxy_protected.py"),
           "--label", label, "--work", str(reg / "work"), "--out", str(reg),
           f"--ra={t.ra}", f"--dec={t.dec}", "--input-fits", str(bg)]
    cmd += list(P.PROTECTED_PRESET_ARGS[t.preset]) + list(P.PER_TARGET_ARGS.get(tid) or [])
    if plan:
        cmd += P.plan_args(tid)
    cmd += ["--no-stage-previews"]
    print(f"  render ({t.preset} settings{' + the plan' if plan else ''})…", flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace")
    last = ""
    for ln in p.stdout:                                  # type: ignore[union-attr]
        if ln.strip().startswith("["):                   # the chain's step lines, for the app
            print(f"  {ln.strip()[:150]}", flush=True)
        last = ln.strip() or last
    if p.wait() != 0 or not (reg / f"{label}_protected.jpg").exists():
        return "the chain re-run failed: " + last[:200], None
    return "every step re-made: the whole chain re-run at 1x from the master", reg


def target_status(tid: str, plan: bool = False) -> dict[str, str]:
    """Each recipe node's state FOR THIS PHOTO (the recipe book shows the family's):
    the family's knobs plus the photo's own overrides, through pipeline_recipe.status;
    frame sky and 2x by what this photo actually gets."""
    sys.path.insert(0, str(ROOT / "tools"))
    import pipeline_recipe as R
    P = R.P
    plan = plan or bool(getattr(P, "USE_PLAN", False))       # production runs the plan
    t = P.TARGETS[tid]
    eff = dict(R.chain_defaults())
    # owner 2026-12-13 ("why is GAIA node off in ASIP 3, doesn't it run on nebula to fix the stars"): the class knobs AS
    # THE CHOSEN PIPELINE EDITS THEM (pipelines.chosen_recipe, the same call a render makes; ASIP_PIPELINE names it in a
    # pipeline's own render). Reading the album's knobs alone showed ASIP 3's Gaia star colour "off" on NGC 6604 while
    # its render log says it ran (13,290 Gaia stars). The album (builtin) has no edits: unchanged there.
    knobs = list(P.PROTECTED_PRESET_ARGS.get(t.preset, []))
    try:
        _rn, _ed, _rm = P.chosen_recipe(t.preset)
        knobs, _used = P._apply_recipe(knobs, _ed, _rm)
        knobs += [x for k, v in _ed.items() if k not in _used for x in v]   # edits the class list never had (as condition_knobs)
    except (Exception, SystemExit) as e:                 # noqa: BLE001 -- the album's knobs, said
        print(f"  status: pipeline edits not read ({type(e).__name__}: {e}); the album's knobs", flush=True)
    eff.update(R.parse_args(knobs))
    eff.update(R.parse_args(list(P.PER_TARGET_ARGS.get(tid) or [])))
    if plan:
        pa = R.parse_args(list(P.plan_args(tid)))
        eff.update(pa)
        st = {nid: R.plan_status(nid, t.preset, eff, set(), set(pa)) for nid in R.NODES}
        if getattr(P, "USE_PLAN", False):
            st = {k: ("on" if v == "new" else v) for k, v in st.items()}
    else:
        st = {nid: R.status(nid, t.preset, eff, set()) for nid in R.NODES}
    st["frame_sky"] = "on" if P.uses_frame_sky(tid) else "off"
    two = (ROOT / "siril" / tid / "output" / f"{tid}_master_2x.fits").exists()
    st["supersample"] = st["shrink"] = "on" if two else "off"
    return st


def up_to_date(tid: str) -> bool:
    """This target's previews are newer than everything they are made from, and of
    this format: picking it again shows them at once instead of re-making them."""
    idx = OUT_ROOT / tid / "index.json"
    try:
        if json.loads(idx.read_text(encoding="utf-8")).get("format") != FORMAT:
            return False
    except (OSError, ValueError):
        return False
    t = idx.stat().st_mtime
    base = ROOT / "siril" / tid
    deps = [base / "output" / f"{tid}full_protected.jpg", base / "output" / f"{tid}_master.fits",
            base / "output" / f"{tid}_master_2x.fits", base / "work_prot" / "stages",
            base / "work_prot" / "ss_2x" / "stages", base / "work_prot" / f"{tid}full_pccden.fits"]
    if PLAN:                    # the plan's set is made from the master by the plan's own code
        deps = [base / "output" / f"{tid}_master.fits", base / "output" / f"{tid}_master.reg.json"] + [
            ROOT / "pipeline" / f for f in ("pipelines.py", "sky_background.py", "signature.py",
                                            "presets/uniform_noise.py", "presets/run_galaxy_protected.py")]
    return all(not p.exists() or p.stat().st_mtime <= t for p in deps)


def ensure_snapshots(tid: str) -> str:
    """The finisher's step snapshots for this target, made now if the last render did
    not leave them (it predates them, or they are older than the render). Re-runs ONLY
    the finisher and the steps after it, from the split the render saved in work_prot,
    with the target's own settings (pipelines.PROTECTED_PRESET_ARGS + PER_TARGET_ARGS),
    into a scratch folder: the shipped render is never touched."""
    import subprocess
    sys.path.insert(0, str(ROOT / "pipeline"))
    import pipelines as P
    t = P.TARGETS.get(tid)
    if t is None or t.preset not in P.PROTECTED_PRESET_ARGS:
        return "no protected-chain settings for this target"
    label, work = f"{tid}full", ROOT / "siril" / tid / "work_prot"
    final = ROOT / "siril" / tid / "output" / f"{label}_protected.jpg"
    have = [d for d in (work / "ss_2x" / "stages", work / "stages") if (d / "tone.jpg").exists()
            or (d / "balance.jpg").exists()]
    if have and final.exists() and max(d.stat().st_mtime for d in have) >= final.stat().st_mtime - 7200:
        return "snapshots from the render"
    need = [work / f"{label}_prot_starless.fits", work / f"starmask_{label}_stretched.fits"]
    if not all(p.exists() for p in need):
        return "the render's split is not on disk (work_prot cleaned?)"
    scratch = work / "_snapshot_out"
    cmd = [sys.executable, str(ROOT / "pipeline" / "presets" / "run_galaxy_protected.py"),
           "--label", label, "--work", str(work), "--out", str(scratch),
           f"--ra={t.ra}", f"--dec={t.dec}", "--input-fits", str(work / f"{label}_bgext.fits")]
    cmd += list(P.PROTECTED_PRESET_ARGS[t.preset]) + list(P.PER_TARGET_ARGS.get(tid) or [])
    cmd += ["--reuse-split"]
    print(f"  re-running the finisher for its step images ({t.preset} settings)…", flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=1800)
    if r.returncode != 0:
        return "finisher re-run failed: " + (r.stdout + r.stderr).strip().splitlines()[-1][:200]
    return "snapshots re-made (finisher re-run at 1x from the saved split)"


def _register(tid: str) -> None:
    """Add the target to data/stage_previews/index.json (album name -> id)."""
    sys.path.insert(0, str(ROOT / "pipeline"))
    import pipelines as P
    t = P.TARGETS.get(tid)
    if t is None:
        return
    top = OUT_ROOT / "index.json"
    idx = json.loads(top.read_text(encoding="utf-8")) if top.exists() else {}
    idx.setdefault("byStem", {})[t.ship_stem or t.obj_name] = tid
    idx.setdefault("byName", {})[t.obj_name] = tid
    tmp = top.with_suffix(".tmp")
    tmp.write_text(json.dumps(idx, indent=1, sort_keys=True), encoding="utf-8")
    tmp.replace(top)


def _sheet(out: Path, tiles: list) -> None:
    h, cols = 600, 6
    row = []
    for title, img in tiles:
        t = cv2.resize(img, (int(img.shape[1] * h / img.shape[0]), h), interpolation=cv2.INTER_AREA)
        t = (np.clip(t, 0, 1)[..., ::-1] * 255).astype(np.uint8).copy()
        cv2.putText(t, title, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
        row.append(t)
    wmax = max(r.shape[1] for r in row)
    row = [np.pad(r, ((0, 0), (0, wmax - r.shape[1]), (0, 0))) for r in row]
    while len(row) % cols:
        row.append(np.zeros_like(row[0]))
    sheet = np.concatenate([np.concatenate(row[i:i + cols], axis=1) for i in range(0, len(row), cols)], axis=0)
    cv2.imwrite(str(out / "_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("targets", nargs="*")
    ap.add_argument("--all", action="store_true", help="every target with a render")
    ap.add_argument("--sheet", action="store_true")
    ap.add_argument("--plan", action="store_true",
                    help="the plan's stage images (data/stage_previews_plan/): the chain re-run with the plan")
    ap.add_argument("--force", action="store_true",
                    help="with --all: remake even previews the render itself made")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT / "pipeline"))
    import pipelines as P
    ids = sorted(P.TARGETS) if a.all else a.targets
    if a.plan:
        global PLAN, OUT_ROOT
        PLAN, OUT_ROOT = True, ROOT / "data" / "stage_previews_plan"
        import shutil
        for tid in ids:
            if up_to_date(tid) and not a.force:
                print(f"  plan stage previews: {tid}: up to date", flush=True)
                continue
            msg, reg = regenerate(tid, plan=True)
            print(f"  {msg}", flush=True)
            if reg is None:
                return 1
            try:
                make(tid, work=reg / "work", final=reg / f"{tid}full_protected.jpg",
                     bgext=reg / "work" / f"{tid}full_bgext.fits", sheet=a.sheet,
                     remade="the plan: the whole chain re-run at 1x from the master with the plan's settings "
                            "and background; crop and signature as shipping applies them")
            finally:
                shutil.rmtree(reg, ignore_errors=True)
        return 0
    for tid in ids:
        fin = ROOT / "siril" / tid / "output" / f"{tid}full_protected.jpg"
        if not fin.exists():
            continue
        idx = ROOT / "data" / "stage_previews" / tid / "index.json"
        if a.all and not a.force and idx.exists() and idx.stat().st_mtime >= fin.stat().st_mtime:
            # the render made these itself, from its real (2x) pass; from what is left on
            # disk only the 1x pass's files could be read: keep the render's
            continue
        try:
            if not a.all:                            # on demand: one target, every step
                try:
                    done = json.loads(idx.read_text(encoding="utf-8")).get("complete")
                except (OSError, ValueError):
                    done = False
                if done and up_to_date(tid) and not a.force:
                    print(f"  stage previews: {tid}: up to date", flush=True)
                    continue
                work = ROOT / "siril" / tid / "work_prot"
                if any(not (work / f"{tid}full_{k}.fits").exists() for k in CHAIN_FILES):
                    msg, reg = regenerate(tid)
                    print(f"  {msg}", flush=True)
                    if reg is not None:
                        try:
                            make(tid, work=reg / "work", final=fin, bgext=reg / "work" / f"{tid}full_bgext.fits",
                                 sheet=a.sheet, remade="re-made at 1x from the master (the render's own files "
                                 "were cleaned); the final is the shipped render")
                        finally:
                            import shutil
                            shutil.rmtree(reg, ignore_errors=True)
                        continue
                else:
                    print(f"  {ensure_snapshots(tid)}", flush=True)
            make(tid, sheet=a.sheet)
        except Exception as e:                       # one bad target must not stop --all
            print(f"{tid}: skipped ({type(e).__name__}: {e})")
            if not a.all:
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
