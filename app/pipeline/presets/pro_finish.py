#!/usr/bin/env python3
"""Professional sky finish: star-split the FINISHED image, smooth the
starless sky hard (correlated worm texture cannot be removed by
patch denoisers — it must be low-passed), feather by luminance so the
galaxy is untouched, screen the stars back.

Professional deep-sky images have essentially structureless sky; the
stars and object carry all the detail. This reproduces that on any
tone-mapped 16-bit master.

Usage:
  python pro_finish.py <in_16bit.tif> <out.jpg>
      [--sky-y 0.06] [--feather 0.08] [--lp-sigma 10]
      [--bp 0] [--scale 1] [--ca 1] [--cb 1]   (optional linear match)
"""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))   # config, solve_missing
from config import SIRIL_CLI


def atrous(img: np.ndarray, nscales: int) -> list[np.ndarray]:
    """B3-spline a-trous wavelet transform → [w1..wn, residual].

    Classical multiscale astro decomposition: each layer holds structure
    at one spatial scale, layers sum exactly back to the image.
    """
    base = np.array([1, 4, 6, 4, 1], np.float32) / 16.0
    cur = img.astype(np.float32)
    layers = []
    for s in range(nscales):
        step = 2 ** s
        k = np.zeros((len(base) - 1) * step + 1, np.float32)
        k[::step] = base
        sm = cv2.sepFilter2D(cur, -1, k, k, borderType=cv2.BORDER_REFLECT)
        layers.append(cur - sm)
        cur = sm
    layers.append(cur)
    return layers


def wavelet_denoise(img: np.ndarray, ks: list[float],
                    weight: np.ndarray | None = None) -> np.ndarray:
    """Per-scale soft-threshold at k*sigma (sigma from MAD of the layer).

    Removes what is statistically noise at each scale while leaving
    real structure at full amplitude — unlike a flat multiply, which
    shrinks signal and noise equally. `weight` (0..1) scales the
    threshold spatially (e.g. denoise the sky harder than the object).
    """
    out = np.zeros_like(img, dtype=np.float32)
    for c in range(img.shape[2]):
        layers = atrous(img[..., c], len(ks))
        rec = layers[-1]
        for i, k in enumerate(ks):
            lay = layers[i]
            sigma = 1.4826 * np.median(np.abs(lay - np.median(lay)))
            t = k * sigma
            if weight is not None:
                t = t * weight
            lay = np.sign(lay) * np.maximum(np.abs(lay) - t, 0.0)
            rec = rec + lay
        out[..., c] = rec
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input_tif", type=Path)
    ap.add_argument("output_jpg", type=Path)
    ap.add_argument("--sky-y", type=float, default=0.06,
                    help="luminance below which the sky is fully smoothed")
    ap.add_argument("--feather", type=float, default=0.08,
                    help="width of the smooth→untouched ramp above sky-y")
    ap.add_argument("--lp-sigma", type=float, default=10.0,
                    help="low-pass sigma for the sky (structureless but keeps gradients)")
    ap.add_argument("--star-floor", type=float, default=0.01)
    ap.add_argument("--global-chroma-sigma", type=float, default=4.0,
                    help="chroma-only Gaussian over the whole frame (0 = off)")
    ap.add_argument("--starless-in", type=Path, default=None,
                    help="reuse an existing starless (skip the internal StarNet split)")
    ap.add_argument("--stars-in", type=Path, default=None,
                    help="reuse an existing star layer (with --starless-in)")
    ap.add_argument("--mode", choices=["continuous", "glass"], default="continuous",
                    help="continuous = uniform smoothly-varying grain (no "
                         "sky/galaxy texture discontinuity); glass = sterile sky")
    ap.add_argument("--grain-sky", type=float, default=0.30,
                    help="fraction of fine-scale texture kept in the sky")
    ap.add_argument("--grain-disk", type=float, default=1.0,
                    help="fraction of fine-scale texture kept in the object. "
                         "1.0 = untouched: inside the galaxy the fine scale is "
                         "real structure (star clouds, dust filaments), not "
                         "noise, so only the background should ever be "
                         "attenuated. Lower values measurably erase detail "
                         "(0.4 left the galaxy at half the reference's texture).")
    ap.add_argument("--star-min-area", type=int, default=5,
                    help="drop star-layer blobs smaller than this (px); 0 = off")
    ap.add_argument("--star-suppress", type=float, default=1.0,
                    help="exponent on the star layer: >1 dims faint stars "
                         "(1.6 ~ matches the gallery image's star density). "
                         "Removes real stars — aesthetic, not denoising.")
    ap.add_argument("--starless-bm3d", type=float, default=10.0,
                    help="BM3D sigma (0-255 scale) on the starless — the real "
                         "noise reduction; 0 = off")
    ap.add_argument("--bm3d-protect-pct", type=float, default=99.0,
                    help="luminance percentile above which BM3D is feathered off")
    ap.add_argument("--star-smooth", type=float, default=2.2,
                    help="Gaussian sigma applied to the STAR layer's faint "
                         "regions (halos) — cores stay sharp; 0 = off")
    ap.add_argument("--star-core", type=float, default=0.30,
                    help="star-layer luma treated as core (fully protected)")
    ap.add_argument("--star-chroma-sigma", type=float, default=5.0,
                    help="chroma blur on the star layer (kills colour speckle "
                         "in halos; small enough to keep per-star colour)")
    ap.add_argument("--star-thresh", type=float, default=0.04,
                    help="luma defining a star blob / the noise-carpet ramp")
    ap.add_argument("--star-keep-peak", type=float, default=0.30,
                    help="blobs peaking above this are always kept")
    ap.add_argument("--mid-sky", type=float, default=0.45,
                    help="fraction of the 6-60px band kept in the sky "
                         "(the blotchy-noise band; real sky has little here)")
    ap.add_argument("--mid-disk", type=float, default=1.0,
                    help="fraction of the 6-60px band kept in the object "
                         "(1.0 = dust lanes untouched)")
    ap.add_argument("--sky-desat", type=float, default=0.0,
                    help="fraction of chroma removed where sky dominates "
                         "(tapers off over the object; 0 = off)")
    ap.add_argument("--chroma-guided-sigma", type=float, default=40.0,
                    help="luminance-guided chroma smoothing scale — removes "
                         "coloured rings around bright bodies (0 = off)")
    ap.add_argument("--chroma-median", type=int, default=31,
                    help="median filter size on Lab a/b — removes coloured "
                         "fringe arcs around bright bodies (0/1 = off)")
    ap.add_argument("--wavelet-k", default="",
                    help="per-scale soft-threshold in sigmas, finest first. "
                         "OFF by default: measured <1%% noise gain and its "
                         "axis-aligned kernel weaves cross-hatch into smooth "
                         "bright structure (visible on M110).")
    ap.add_argument("--wavelet-sky-bias", type=float, default=0.45,
                    help="threshold multiplier inside the object (1.0 = clean "
                         "object as hard as sky; lower preserves galaxy texture)")
    ap.add_argument("--flatten-sigma", type=float, default=180.0,
                    help="sky-only background model scale (0 = off)")
    ap.add_argument("--flatten-strength", type=float, default=1.0,
                    help="how much of the modelled background deviation to remove")
    ap.add_argument("--bp", type=float, default=0.0)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--ca", type=float, default=1.0)
    ap.add_argument("--cb", type=float, default=1.0)
    ap.add_argument("--jpg-quality", type=int, default=95)
    ap.add_argument("--dump-dir", type=Path, default=None,
                    help="write a JPEG after each sub-step so the finish can "
                         "be inspected stage by stage")
    a = ap.parse_args()

    work = a.input_tif.parent
    stem = a.input_tif.stem

    # Sub-step dumps. Numbered so they sort in execution order and slot in
    # after the Siril stages (which stop at 27) in dump_stages.py output.
    _dump_n = [30]

    def dump(img, name: str) -> None:
        if a.dump_dir is None:
            return
        a.dump_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(a.dump_dir / f"{_dump_n[0]}_finish_{name}.jpg"),
                    np.clip(np.asarray(img) * 255, 0, 255).astype(np.uint8),
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f"  dump {_dump_n[0]}_finish_{name}")
        _dump_n[0] += 1

    # 1 ── StarNet split of the finished image (Siril re-saves the
    # StarNet outputs as FITS; accept either container)
    def _pick(prefix):
        for ext in (".fits", ".fit", ".tif"):
            p = work / f"{prefix}_{stem}{ext}"
            if p.exists():
                return p
        return work / f"{prefix}_{stem}.fits"

    if a.starless_in and a.stars_in:
        starless_p, starmask_p = a.starless_in, a.stars_in
    else:
        starless_p = _pick("starless")
        starmask_p = _pick("starmask")
    if not (starless_p.exists() and starmask_p.exists()):
        ssf = work / "pro_split.ssf"
        ssf.write_text(f"requires 1.4.0\ncd \"{work.resolve()}\"\n"
                       f"load {a.input_tif.name}\nstarnet\nclose\n", encoding="utf-8")
        r = subprocess.run([SIRIL_CLI, "-d", str(work.resolve()),
                            "-s", str(ssf.resolve())],
                           capture_output=True, text=True, timeout=1800,
                           encoding="utf-8", errors="replace")
        starless_p = _pick("starless")
        starmask_p = _pick("starmask")
        if not starless_p.exists():
            print(r.stdout[-800:])
            raise SystemExit("starnet split failed")

    def load(p):
        if p.suffix in (".fits", ".fit"):
            from astropy.io import fits as pyfits
            d = pyfits.getdata(str(p)).astype(np.float32)
            if d.ndim == 3:
                d = np.moveaxis(d, 0, -1)
            if d.max() > 5:
                d /= 65535.0
            return np.clip(d[::-1, :, ::-1], 0, 1)   # rows + RGB→BGR
        img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        f = img.astype(np.float32)
        return f / (65535.0 if img.dtype == np.uint16 else 255.0)

    starless = load(starless_p)
    stars = load(starmask_p)

    def luma(x):
        return 0.2126 * x[..., 2] + 0.7152 * x[..., 1] + 0.0722 * x[..., 0]

    # 2 ── noise shaping
    y = cv2.GaussianBlur(luma(starless), (0, 0), 6)
    w = np.clip(1.0 - (y - a.sky_y) / max(a.feather, 1e-4), 0.0, 1.0)
    dump(starless, "00_starless_in")
    dump(stars, "01_stars_in")
    dump(np.dstack([w] * 3), "02_sky_weight_w")

    # 1a ── BM3D on the starless, at display levels. This is the only
    # real denoiser in the chain: a flat grain multiplier cannot tell a
    # dust filament from noise, so it either keeps both or erases both.
    # BM3D groups similar patches and shrinks in the transform domain —
    # structure survives at full amplitude, noise does not, and it
    # cannot invent detail. Runs on the STARLESS so stars are untouched,
    # and after tone mapping so nothing downstream re-amplifies it.
    # Bright regions are feather-protected to keep core texture.
    if a.starless_bm3d > 0:
        import bm3d as _bm3d
        ycc = cv2.cvtColor(np.clip(starless, 0, 1).astype(np.float32),
                           cv2.COLOR_BGR2YCrCb)
        y_ch = ycc[..., 0]
        y_d = _bm3d.bm3d(y_ch, sigma_psd=a.starless_bm3d / 255.0,
                         stage_arg=_bm3d.BM3DStages.ALL_STAGES).astype(np.float32)
        thr = float(np.percentile(y_ch, a.bm3d_protect_pct))
        margin = max(0.04, thr * 0.15)
        wd = np.clip((thr + margin - y_ch) / (2 * margin), 0.0, 1.0)
        ycc[..., 0] = np.clip(y_d * wd + y_ch * (1 - wd), 0.0, 1.0)
        starless = np.clip(cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR), 0, 1)
        print(f"  starless BM3D sigma={a.starless_bm3d} (protect>{a.bm3d_protect_pct}%)")
        dump(starless, "03_after_starless_bm3d")

    # 1b ── wavelet noise removal (classical multiscale thresholding).
    # Threshold scales with `w` so the sky is cleaned hardest and the
    # galaxy keeps its intrinsic texture; real structure survives at
    # full amplitude at every scale (unlike a flat fine-layer multiply).
    if a.wavelet_k:
        ks = [float(x) for x in a.wavelet_k.split(",")]
        tw = a.wavelet_sky_bias + (1.0 - a.wavelet_sky_bias) * w
        starless = np.clip(wavelet_denoise(starless, ks, weight=tw), 0, 1)
    if a.mode == "glass":
        # binary look: glass sky, untouched object (discontinuous)
        lowpass = cv2.GaussianBlur(starless, (0, 0), a.lp_sigma)
        out = lowpass * w[..., None] + starless * (1.0 - w[..., None])
    else:
        # continuous: split scales — fine (worms+grain), mid (dust
        # lanes/halo, kept fully), large (gradients + FPN clouds).
        # Retain a smoothly varying FRACTION of the fine scale so
        # texture flows unbroken from sky into the galaxy.
        g6 = cv2.GaussianBlur(starless, (0, 0), 6)
        g60 = cv2.GaussianBlur(starless, (0, 0), 60)
        g150 = cv2.GaussianBlur(starless, (0, 0), 150)
        fine = starless - g6
        mid = g6 - g60
        # FPN clouds flattened only where sky dominates (w→1)
        large = g150 * w[..., None] + g60 * (1.0 - w[..., None])
        k = (a.grain_disk + (a.grain_sky - a.grain_disk) * w)[..., None]
        # Mid band (6-60px) carries the blotchy noise. Real sky has
        # almost no structure at this scale, but galaxy dust lanes do —
        # so attenuate it in the sky and keep it fully in the object.
        km = (a.mid_disk + (a.mid_sky - a.mid_disk) * w)[..., None]
        out = np.clip(large + mid * km + fine * k, 0, 1)
    dump(out, "04_after_band_shaping")

    # flatten sky chroma completely in the smoothed zone
    lab = cv2.cvtColor(np.clip(out, 0, 1).astype(np.float32), cv2.COLOR_BGR2Lab)
    lab[..., 1] *= (1.0 - 0.85 * w)
    lab[..., 2] *= (1.0 - 0.85 * w)
    out = np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2BGR), 0, 1)
    dump(out, "05_after_sky_chroma_kill")

    # 2a2 ── background flatten. Models the background from SKY pixels
    # only (weighted blur, extrapolated under the object) and subtracts
    # its deviation from its own median. Removes large-scale murk
    # (patches of dark/light) and softens the artificial halo skirt the
    # mask composite leaves around the galaxy — without touching the
    # object's own structure.
    if a.flatten_sigma > 0:
        num = cv2.GaussianBlur(out * w[..., None], (0, 0), a.flatten_sigma)
        den = cv2.GaussianBlur(w, (0, 0), a.flatten_sigma)[..., None]
        bg = num / np.maximum(den, 1e-5)
        bg_med = np.median(bg.reshape(-1, 3), axis=0)
        out = np.clip(out - (bg - bg_med) * a.flatten_strength, 0, 1)
        dump(out, "06_after_background_flatten")

    # 2b ── global chroma-only smooth: colored speckle is never real at
    # this image scale; luminance grain (real star-cloud texture) stays.
    if a.global_chroma_sigma > 0 or a.chroma_median > 1:
        lab = cv2.cvtColor(np.clip(out, 0, 1).astype(np.float32), cv2.COLOR_BGR2Lab)
        if a.chroma_median > 1:
            # Median first: the coloured fringe arcs around galaxy bodies
            # are a systematic offset from the tone chain's two-layer
            # composite, not pixel noise — a Gaussian only smears them
            # wider, a median removes them without bleeding core colour.
            k = int(a.chroma_median) | 1
            for ch in (1, 2):
                u8 = np.clip(lab[..., ch] + 128.0, 0, 255).astype(np.uint8)
                lab[..., ch] = cv2.medianBlur(u8, k).astype(np.float32) - 128.0
            dump(np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2BGR), 0, 1),
                 "07_after_chroma_median")
        if a.chroma_guided_sigma > 0:
            # Luminance-GUIDED chroma smoothing. A plain blur averages
            # neutral sky into an object's edge, which is what leaves a
            # coloured ring around galaxy bodies. Weighting the blur by
            # luminance propagates each object's own colour outward
            # instead, so the ring has nothing to form from.
            gw = np.clip(lab[..., 0] / 100.0, 0, 1) ** 2 + 1e-4
            den = cv2.GaussianBlur(gw, (0, 0), a.chroma_guided_sigma)
            for ch in (1, 2):
                num = cv2.GaussianBlur(lab[..., ch] * gw, (0, 0), a.chroma_guided_sigma)
                lab[..., ch] = num / np.maximum(den, 1e-6)
            dump(np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2BGR), 0, 1),
                 "08_after_chroma_guided")
        if a.global_chroma_sigma > 0:
            lab[..., 1] = cv2.GaussianBlur(lab[..., 1], (0, 0), a.global_chroma_sigma)
            lab[..., 2] = cv2.GaussianBlur(lab[..., 2], (0, 0), a.global_chroma_sigma)
        out = np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2BGR), 0, 1)
        dump(out, "09_after_chroma_gaussian")

    # 2c ── sky desaturation. Background sky should be near-neutral;
    # any residual channel imbalance there is instrumental, not signal.
    # Tapers to zero over the object so galaxy colour is untouched.
    if a.sky_desat > 0:
        lab = cv2.cvtColor(np.clip(out, 0, 1).astype(np.float32), cv2.COLOR_BGR2Lab)
        keep = 1.0 - a.sky_desat * w
        lab[..., 1] *= keep
        lab[..., 2] *= keep
        out = np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2BGR), 0, 1)

    # 3 ── stars: despeckle, floor-subtract, screen back.
    # StarNet classifies single-pixel noise as "stars"; screened back it
    # is the dominant remaining texture (measured: star layer mid-band
    # 0.032 vs starless 0.010). Size-filter it: real stars span several
    # px, noise specks do not.
    if a.star_min_area > 0:
        sl = 0.2126 * stars[..., 2] + 0.7152 * stars[..., 1] + 0.0722 * stars[..., 0]
        mask = (sl > a.star_thresh).astype(np.uint8)
        n, lab_im, st_stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        peaks = np.zeros(n, dtype=np.float32)
        np.maximum.at(peaks, lab_im.ravel(), sl.ravel())
        drop = (st_stats[:, cv2.CC_STAT_AREA] < a.star_min_area) & (peaks < a.star_keep_peak)
        drop[0] = False
        killed = drop[lab_im]
        stars = stars * (~killed)[..., None]
        # soft-suppress the sub-threshold carpet as well
        ramp = np.clip(sl / max(a.star_thresh, 1e-6), 0, 1)
        stars = stars * ramp[..., None]
        print(f"  star despeckle: removed {int(drop.sum())} specks "
              f"({100.0 * killed.mean():.2f}% of px)")
        dump(stars, "10_stars_after_despeckle")

    # Clean the star layer itself. Real stars are smooth compact PSFs;
    # everything fine-scale in this layer is noise riding in their
    # halos. Nothing else in the chain touches it (the starless wavelet
    # pass and the chroma blur both run before stars are screened back),
    # so without this the halos arrive speckled and colour-mottled.
    # NB: wavelet/MAD thresholding is useless on this layer — it is
    # mostly zeros, so the per-scale sigma estimate collapses and the
    # threshold never bites. A core-preserving smooth is the right tool:
    # real PSFs are ~3-4px FWHM and smooth, so a small blur applied
    # only where the layer is faint (the halos) removes 1px noise
    # without touching star cores.
    if a.star_smooth > 0:
        sl = 0.2126 * stars[..., 2] + 0.7152 * stars[..., 1] + 0.0722 * stars[..., 0]
        sm = cv2.GaussianBlur(stars, (0, 0), a.star_smooth)
        keep = np.clip(sl / max(a.star_core, 1e-4), 0, 1)[..., None]
        stars = sm * (1.0 - keep) + stars * keep
        dump(stars, "11_stars_after_core_preserving_smooth")
    if a.star_chroma_sigma > 0:
        lab = cv2.cvtColor(np.clip(stars, 0, 1).astype(np.float32), cv2.COLOR_BGR2Lab)
        lab[..., 1] = cv2.GaussianBlur(lab[..., 1], (0, 0), a.star_chroma_sigma)
        lab[..., 2] = cv2.GaussianBlur(lab[..., 2], (0, 0), a.star_chroma_sigma)
        stars = np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2BGR), 0, 1)
        dump(stars, "12_stars_after_chroma_blur")

    # Star reduction. Our field is genuinely deeper than the reference's,
    # and a dense carpet of faint stars reads as grain at display scale.
    # An exponent >1 suppresses the faint end while leaving bright stars
    # essentially untouched (0.1^1.6=0.025 but 0.9^1.6=0.84). This
    # removes real signal — it is an aesthetic choice, not denoising.
    if a.star_suppress != 1.0:
        stars = np.clip(stars, 0, 1) ** a.star_suppress
        dump(stars, "13_stars_after_suppress")

    st = np.clip(stars - a.star_floor, 0, 1) / max(1 - a.star_floor, 1e-4)
    out = 1.0 - (1.0 - out) * (1.0 - st)
    dump(out, "14_after_stars_screened_back")

    # 4 ── optional linear match
    if a.bp or a.scale != 1.0:
        out = np.clip((out - a.bp) * a.scale, 0, 1)
        dump(out, "15_after_black_point_and_scale")
    if a.ca != 1.0 or a.cb != 1.0:
        lab = cv2.cvtColor(out.astype(np.float32), cv2.COLOR_BGR2Lab)
        lab[..., 1] *= a.ca
        lab[..., 2] *= a.cb
        out = np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2BGR), 0, 1)

    cv2.imwrite(str(a.output_jpg), (out * 255).astype(np.uint8),
                [cv2.IMWRITE_JPEG_QUALITY, int(a.jpg_quality)])
    print(f"pro_finish → {a.output_jpg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
