#!/usr/bin/env python3
"""The whole post-StarNet finish, in four operations.

Replaces: post_crush, the ^0.5 lift, mask_src, mask, lift_mask, the
masked lift, satu, the screen composite, the sky pedestal, mtf SKY_MID,
StarNet #2, star despeckle, the threshold ramp, NLM, stars^STAR_GAMMA,
the screen, asinh, Reinhard, and pro_finish's fifteen sub-steps.

  1. tone      one bounded-slope curve on the starless
  2. stars     one soft Gaussian, then screen back
  3. level     one black point + scale
  4. write

Design rules this encodes, each learned from a measured failure:

* **No power laws on image data.** `x^g` for g<1 has unbounded slope at
  black, so it amplifies faint-end noise without limit, and applied per
  RGB channel it makes the channels diverge into rainbow speckle. Siril's
  MTF has slope `(1-m)/m` at zero — bounded — and m=0.25 maps 0.25->0.50
  exactly as sqrt does, so it matches the look through the mid range.
* **One compressor, not four.** The lift, asinh and Reinhard each
  compressed the bright end; stacked, they flattened the bulge into a
  narrow band (QC A2). A single curve leaves the core gradation intact.
* **Stars get a Gaussian, not a threshold.** Every hard-edged star
  operation (floor subtraction, `min_area` despeckle, the
  `clip(luma/thresh)` ramp, the `star_core` core-preserving blend) puts a
  discontinuity into a star's brightness profile, which is what reads as
  a hard dot with a pasted-on halo. A plain small blur has no edges in
  it, so it cannot introduce one.
* **No chroma filtering here at all.** It happens once, on linear data,
  in linear_chroma.py, where the same result costs 11x less.

Usage:
  python minimal_finish.py <starless.fits> <stars.fits> <out.jpg>
"""
from __future__ import annotations
import argparse
from pathlib import Path

import cv2
import numpy as np


STAR_DENSITY_REF = 7843   # confirmed clusters' median detectable stars per megapixel (12-04)


def load(p: Path) -> np.ndarray:
    if p.suffix.lower() in (".fits", ".fit"):
        from astropy.io import fits as pyfits
        d = pyfits.getdata(str(p)).astype(np.float32)
        if d.ndim == 3:
            d = np.moveaxis(d, 0, -1)[..., ::-1]        # RGB planes -> BGR
        else:
            d = np.dstack([d] * 3)
        if d.max() > 5:
            d /= 65535.0
        return np.clip(d[::-1], 0, 1)                   # Siril row order
    im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    f = im.astype(np.float32)
    if f.ndim == 2:
        f = np.dstack([f] * 3)
    return np.clip(f / (65535.0 if im.dtype == np.uint16 else 255.0), 0, 1)


def mtf(x: np.ndarray, lo: float, m: float, hi: float = 1.0) -> np.ndarray:
    """Siril's midtone transfer function. Slope at x=lo is (1-m)/m — finite,
    unlike a power law, which is the entire reason this is used instead."""
    y = np.clip((x - lo) / max(hi - lo, 1e-9), 0.0, 1.0)
    if abs(m - 0.5) < 1e-9:
        return y
    return ((m - 1) * y) / ((2 * m - 1) * y - m)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("starless", type=Path)
    ap.add_argument("stars", type=Path)
    ap.add_argument("out_jpg", type=Path)
    ap.add_argument("--black", type=float, default=0.02,
                    help="shadow clip for the tone curve")
    ap.add_argument("--midtone", type=float, default=0.30,
                    help="tone curve midtone; lower = brighter faint end. "
                         "0.25 matches the old sqrt through the mid range, "
                         "0.5 = no change")
    ap.add_argument("--star-blur", type=float, default=0.0,
                    help="soft Gaussian on the star layer (px). One "
                         "operation, no thresholds, so no discontinuity")
    ap.add_argument("--star-push", default="0",
                    help="faint-star push-back threshold in sky-noise units (0 = off); see step 3b")
    ap.add_argument("--star-push-sky", choices=["keep", "drop"], default="keep",
                    help="keep (default, owner 2026-12-13): the sky stays at the level step 3 set; drop: the old "
                         "push-back, which also pushed the sky noise down to the opening floor (M 35/M 39/M 46 crushed)")
    ap.add_argument("--star-scale", type=float, default=1.0,
                    help="star layer brightness before screening back")
    ap.add_argument("--bp", type=float, default=0.0,
                    help="final black point")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="final white scale")
    ap.add_argument("--sky-target", type=float, default=0.0,
                    help="if >0, set the final sky median to this by a "
                         "LEVEL shift. Sky brightness is a level, not "
                         "something to get as a side effect of a curve")
    ap.add_argument("--saturation", type=float, default=1.50,
                    help="colour boost, ramped by signal so it lands on the "
                         "galaxy and not on sky noise. 1.0 = off")
    ap.add_argument("--smooth", type=float, default=3.0,
                    help="P8 detail-preserving smooth: multiplier on the "
                         "measured noise sigma. Higher smooths more of the "
                         "borderline pixels. 0 = off")
    ap.add_argument("--smooth-sigma", type=float, default=3.0,
                    help="P8 base blur sigma (used where w->1)")
    ap.add_argument("--smooth-bm3d", type=float, default=0.0,
                    help="P8: use BM3D as the smoother instead of a Gaussian")
    ap.add_argument("--smooth-win", type=int, default=7,
                    help="P8 local-variance window in px")
    ap.add_argument("--mask-mode", choices=["variance", "luminance", "both"],
                    default="both",
                    help="what drives the noisy/denoised blend mask. "
                         "luminance = dark denoised, bright kept sharp; "
                         "both = only where featureless AND dark")
    ap.add_argument("--lum-lo-pct", type=float, default=20.0)
    ap.add_argument("--lum-hi-pct", type=float, default=80.0)
    ap.add_argument("--mask-blur", type=float, default=40.0,
                    help="sigma of the blur behind the mask. Larger = the "
                         "mask varies more slowly across the frame, i.e. a "
                         "gentler gradient in SPACE (the percentiles set "
                         "how gentle it is in BRIGHTNESS)")
    ap.add_argument("--mask-file", type=Path, default=None,
                    help="use this PNG as the blend mask (white = "
                         "denoise). Overrides --mask-mode; pair with "
                         "noise_balance.py")
    ap.add_argument("--mask-feather", type=float, default=0.0,
                    help="widen the mask transition band by this many px, "
                         "symmetrically, WITHOUT moving the boundary or "
                         "shrinking small features (signed distance ramp)")
    ap.add_argument("--mask-floor", type=float, default=0.2,
                    help="least denoise applied, at the brightest pixels")
    ap.add_argument("--mask-ceil", type=float, default=0.8,
                    help="most denoise applied, at the darkest pixels")
    ap.add_argument("--dump-mask", type=Path, default=None,
                    help="write the blend mask as a PNG so it can be tuned by eye")
    ap.add_argument("--mid-scale", type=float, default=1.0,
                    help="also filter the mid band, by as much as P8 "
                         "filtered the fine band, where mid-scale structure "
                         "cannot be real. 0 = off (pre-2026-08-20 behaviour)")
    ap.add_argument("--mid-band-lo", type=float, default=4.0,
                    help="lower edge of the filtered band")
    ap.add_argument("--mid-band-smooth", type=float, default=30.0,
                    help="smoothing applied WITHIN the band, so what it "
                         "removes is --mid-band-lo..this")
    ap.add_argument("--star-denoise", type=float, default=0.0,
                    help="P8b: same shrinkage applied to the STAR layer's "
                         "noise carpet, which holds ~86%% of the final "
                         "image's fine-scale noise. Removes no real stars. "
                         "0 = off")
    ap.add_argument("--star-denoise-sigma", type=float, default=2.0,
                    help="P8b base blur sigma for the star layer")
    ap.add_argument("--stage-dir", type=Path, default=None,
                    help="write a small JPEG (and a 1:1 noise crop) after each step, for the "
                         "app's recipe book (tools/stage_previews.py)")
    ap.add_argument("--dump-presmooth", type=Path, default=None,
                    help="write the pre-P8 frame here, so P7 and P8 are\n                         separate inspectable stages")
    ap.add_argument("--jpg-quality", type=int, default=95)
    ap.add_argument("--dump-fits", type=Path, default=None,
                    help="also write the finished frame as float FITS (for the later stages)")
    ap.add_argument("--star-chroma-reach", action="store_true",
                    help="owner 2026-12-13 (M 39/M 46): widen the bright-star footprint until the wing target is met")
    ap.add_argument("--star-chroma-max", type=float, default=0.0,
                    help="limit the bright stars' median WING chroma to this "
                         "(star_chroma.py); chroma is scaled inside stars only. "
                         "0 = off")
    a = ap.parse_args()
    import sys as _sys
    _sys.path.insert(0, str(Path(__file__).resolve().parent))

    starless = load(a.starless)
    stars = load(a.stars)

    def snap(name: str, img: np.ndarray, zoom: bool = True) -> None:
        """A small JPEG of this step, plus a crop at full resolution (a tenth of the long
        side, frame centre) to see the noise. Never allowed to fail the render."""
        _full = __import__("os").environ.get("STAGE_FULL_DIR")   # experiments only
        if _full:
            try:
                Path(_full).mkdir(parents=True, exist_ok=True)
                np.save(str(Path(_full) / f"{name}.npy"), img.astype(np.float16))
            except Exception as e:                 # noqa: BLE001
                print(f"  full-size step {name} not saved ({type(e).__name__}: {e})")
        if a.stage_dir is None:
            return
        try:
            import json as _json
            a.stage_dir.mkdir(parents=True, exist_ok=True)
            h, w = img.shape[:2]
            truth = __import__("os").environ.get("STAGE_TRUTH") == "1"      # see uniform_noise.snap: lossless steps for the owner
            s_ = (1600 if truth else 900) / max(h, w)
            im = cv2.resize(img, None, fx=s_, fy=s_, interpolation=cv2.INTER_AREA) if s_ < 1 else img
            q = [cv2.IMWRITE_JPEG_QUALITY, 95]   # 85 drew 8 px JPEG blocks in the 'took out' views
            cv2.imwrite(str(a.stage_dir / f"{name}.jpg"), (np.clip(im, 0, 1) * 255 + 0.5).astype(np.uint8), q)
            if truth:
                cv2.imwrite(str(a.stage_dir / f"{name}.png"), (np.clip(im, 0, 1) * 255 + 0.5).astype(np.uint8))
            (a.stage_dir / "zoom.json").write_text(_json.dumps({"centre": [0.5, 0.5]}))
            if zoom:
                side = max(16, int(0.1 * max(h, w)))
                y, x = h // 2 - side // 2, w // 2 - side // 2
                z = cv2.resize(img[y:y + side, x:x + side], (360, 360), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(a.stage_dir / f"{name}_zoom.png"), (np.clip(z, 0, 1) * 255 + 0.5).astype(np.uint8))   # lossless 1:1
        except Exception as e:                     # noqa: BLE001
            print(f"  stage snapshot {name} not saved ({type(e).__name__}: {e})")

    snap("stars_in", stars, zoom=False)

    # 1 ── tone: one bounded-slope curve, applied to all channels alike so
    # no hue shift is possible.
    out = mtf(starless, a.black, a.midtone)
    snap("tone", out)

    # 1b ── P8: smooth without removing detail. SNR-adaptive shrinkage, so
    # only pixels whose local variance sits at the noise floor are touched.
    # Runs HERE — on the starless, before stars are screened back — so star
    # cores and profiles are mathematically untouched. See detail_smooth.py
    # for why every earlier approach (flat fine-scale multiply, wavelet
    # thresholding, NLM, per-channel BM3D) failed.
    if a.smooth > 0:
        from detail_smooth import smooth_preserving_detail
        if a.dump_presmooth:
            # emit the pre-smooth frame so P7 and P8 can be compared as
            # separate stages rather than only as a parameter change
            pre = 1.0 - (1.0 - out) * (1.0 - cv2.GaussianBlur(
                stars, (0, 0), max(a.star_blur, 1e-6)))
            cv2.imwrite(str(a.dump_presmooth),
                        (np.clip(pre, 0, 1) * 255).astype(np.uint8),
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
        blur = cv2.GaussianBlur(out.mean(axis=2), (0, 0), 40)
        sky_m = blur <= np.percentile(blur, 50)
        out, st = smooth_preserving_detail(
            out, sky_m, sigma=a.smooth_sigma, strength=a.smooth,
            bm3d_sigma=a.smooth_bm3d, win=a.smooth_win,
            mask_mode=a.mask_mode, lum_lo_pct=a.lum_lo_pct,
            lum_hi_pct=a.lum_hi_pct, mask_blur=a.mask_blur, mask_feather=a.mask_feather, mask_file=a.mask_file,
            mask_floor=a.mask_floor,
            mask_ceil=a.mask_ceil, dump_mask=a.dump_mask)
        print(f"  P8 smooth: sky noise {st['sky_before']:.5f} -> "
              f"{st['sky_after']:.5f} "
              f"({100 * (1 - st['sky_after'] / max(st['sky_before'], 1e-9)):+.0f}%), "
              f"object detail {st['obj_before']:.5f} -> {st['obj_after']:.5f} "
              f"({100 * (st['obj_after'] / max(st['obj_before'], 1e-9) - 1):+.0f}%)")
        snap("min_smooth", out)

    # 1b2 ── the same attenuation, one octave up.
    #
    # P8 above measures and shrinks the FINE band only, and a finisher that
    # smooths only the fine band does not make an image quieter — it makes
    # it MURKY. Measured through THIS finisher on the NGC 6866 cluster:
    # <1 px x0.32, 4-8 px x0.99, 8-32 px x1.06-1.08. The grain goes, the
    # mottle stays, and 4-64 px rises from 20% of the sky variance to 64%,
    # which is the "murky noise" complaint. uniform_noise.py carried the
    # identical defect, so this is one bug in two finishers, not two.
    #
    # The strength is read off what P8 actually achieved rather than chosen,
    # so a run that smooths nothing filters nothing here either.
    if a.mid_scale > 0 and a.smooth > 0:
        from mid_scale import attenuate_mid
        ratio = st["sky_after"] / max(st["sky_before"], 1e-12)
        out, ms = attenuate_mid(out, ratio, band_lo=a.mid_band_lo,
                                band_smooth=a.mid_band_smooth,
                                strength=a.mid_scale)
        print(f"  mid band ({a.mid_band_lo:g}-60px): fine band reached "
              f"x{ratio:.2f}, mask mean {ms['w_mean']:.3f} "
              f"(sky {ms['w_sky']:.3f}, object {ms['w_obj']:.3f})")
        print(f"    SKY    {ms['mid_sky_before']:.5f} -> {ms['mid_sky_after']:.5f}"
              f"  ({100 * (ms['mid_sky_after'] / max(ms['mid_sky_before'], 1e-12) - 1):+.0f}%)")
        print(f"    OBJECT {ms['mid_obj_before']:.5f} -> {ms['mid_obj_after']:.5f}"
              f"  ({100 * (ms['mid_obj_after'] / max(ms['mid_obj_before'], 1e-12) - 1):+.0f}%)")
        snap("midband", out)

    # 1c ── saturation. The chain had NO colour boost at all, which is why
    # galaxies read flat: the tone curve is applied to all channels alike,
    # so it preserves hue and never deepens it.
    #
    # Scaled by signal, not applied globally. Chroma in the sky is noise and
    # residual gradient, and multiplying it is exactly how the old chain
    # produced its coloured speckle; chroma in the galaxy is real dust and
    # star-cloud colour. `w` ramps from 0 at the sky level to 1 over the
    # object, so the boost lands only where there is something to saturate.
    #
    # Done on the STARLESS, before stars are screened back, so star colour
    # is left exactly as StarNet found it.
    if a.saturation != 1.0:
        lab = cv2.cvtColor(np.clip(out, 0, 1).astype(np.float32),
                           cv2.COLOR_BGR2Lab)
        g = out.mean(axis=2)
        blur = cv2.GaussianBlur(g, (0, 0), 40)
        lo = float(np.percentile(blur, 55))
        hi = float(np.percentile(blur, 97))
        w = np.clip((blur - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
        k = (1.0 + (a.saturation - 1.0) * w)[..., None]
        lab[..., 1:] *= k
        out = np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2BGR), 0, 1)
        C = np.hypot(lab[..., 1], lab[..., 2])
        obj = blur >= hi
        print(f"  saturation x{a.saturation} (ramped): object chroma "
              f"{float(C[obj].mean()):.2f}, sky chroma "
              f"{float(C[blur <= lo].mean()):.2f}")
        snap("saturation", out)

    # 2 ── stars: one soft Gaussian, then screen. Screen (rather than add)
    # keeps bright cores from clipping.
    st = stars

    # 2a ── the star layer's own noise carpet. StarNet classifies sky noise
    # as "stars", and measured in an empty-sky region that carpet carries
    # MORE fine-scale scatter than the starless does (0.046 vs 0.021): even
    # with the starless perfectly blurred, it alone sets a floor at 86% of
    # the final image's noise. So smoothing the starless can never get past
    # about -14%, which is exactly why P8 saturated around -8%.
    #
    # Treated with the SAME shrinkage rather than with suppression: real
    # stars have high local variance so w->0 and they are left alone at full
    # brightness, while the carpet sits at the noise floor so w->1 and it is
    # smoothed away. Unlike `--pro-star-suppress` this removes no real
    # stars, and unlike a min-area despeckle it introduces no threshold
    # edge into any star's brightness profile.
    if a.star_denoise > 0:
        from detail_smooth import smooth_preserving_detail
        sl = st.mean(axis=2)
        carpet = sl <= np.percentile(sl, 90)      # where the noise lives
        st, sst = smooth_preserving_detail(
            st, carpet, sigma=a.star_denoise_sigma, strength=a.star_denoise,
            win=a.smooth_win)
        print(f"  P8b star-layer: carpet noise {sst['sky_before']:.5f} -> "
              f"{sst['sky_after']:.5f} "
              f"({100 * (1 - sst['sky_after'] / max(sst['sky_before'], 1e-9)):+.0f}%), "
              f"star cores {sst['obj_before']:.5f} -> {sst['obj_after']:.5f} "
              f"({100 * (sst['obj_after'] / max(sst['obj_before'], 1e-9) - 1):+.0f}%)")

    if a.star_blur > 0:
        st = cv2.GaussianBlur(st, (0, 0), a.star_blur)
    if a.star_scale != 1.0:
        st = np.clip(st * a.star_scale, 0, 1)
    out = np.clip(1.0 - (1.0 - out) * (1.0 - st), 0, 1)

    # 3 ── level. A shift, never a curve: curves cost noise, shifts do not.
    if a.sky_target > 0:
        g = out.mean(axis=2)
        blur = cv2.GaussianBlur(g, (0, 0), 40)
        sky = blur <= np.percentile(blur, 40)
        lvl = float(np.median(g[sky]))
        out = np.clip(out + (a.sky_target - lvl), 0, 1)
        print(f"  sky level {lvl:.4f} -> {a.sky_target:.4f} (shift)")
    if a.bp or a.scale != 1.0:
        out = np.clip((out - a.bp) * a.scale, 0, 1)
    snap("recombine", out)

    g = out.mean(axis=2)
    blur = cv2.GaussianBlur(g, (0, 0), 40)
    sky = blur <= np.percentile(blur, 40)
    hp = out - cv2.GaussianBlur(out, (0, 0), 3)
    print(f"  sky={float(np.median(g[sky])):.4f}  "
          f"luma_hp={float((g - cv2.GaussianBlur(g, (0, 0), 3))[sky].std()):.5f}  "
          f"ch_disagree={float(np.std(hp, axis=-1)[sky].mean()):.6f}")

    # 3b ── faint-star push-back (owner 2026-12-04: clusters' star imbalance "too much ... need to be pushed back").
    # Each star's height h above its local background is scaled by h^2 / (h^2 + T^2), T = star_push x sky noise:
    # stars near the threshold drop back hard, bright cluster members barely move. One rule on every pixel, colour
    # ratios kept (the whole pixel is scaled). NGC 6624 had ~2x the confirmed clusters' detectable stars.
    push = a.star_push
    if str(push).lower() == "auto":
        # owner 2026-12-04 ("decisions ... auto supported by image sensors"): the strength from the field's star density
        # against the confirmed clusters' median (7,843 detectable stars per megapixel at 2000 px, 8 sigma, 12-04);
        # a field at or under it is left alone, 1.5x gets 20, capped at 25. Calibrate with the owner's verdicts.
        g8 = cv2.resize((out.mean(axis=2) * 255).astype(np.float32), None, fx=2000 / max(out.shape[:2]),
                        fy=2000 / max(out.shape[:2]), interpolation=cv2.INTER_AREA)
        hp8 = g8 - cv2.medianBlur(np.clip(g8, 0, 255).astype(np.uint8), 21).astype(np.float32)
        sk8 = g8 <= np.percentile(g8, 50)
        s8 = max(1.4826 * float(np.median(np.abs(hp8[sk8] - np.median(hp8[sk8])))), 0.5)
        dens = float(((hp8 == cv2.dilate(hp8, np.ones((5, 5), np.uint8))) & (hp8 > 8 * s8)).sum()) / (g8.size / 1e6)
        push = float(np.clip((dens / STAR_DENSITY_REF - 1.0) * 40.0, 0.0, 25.0))
        print(f"  star density {dens:.0f}/Mpx vs {STAR_DENSITY_REF} (confirmed clusters): push-back {push:.1f}")
    else:
        push = float(push)
    if push > 0:
        g = out.mean(axis=2)
        bgk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        bg = cv2.GaussianBlur(cv2.morphologyEx(g, cv2.MORPH_OPEN, bgk), (0, 0), 2)
        h = np.clip(g - bg, 0, None)
        r = g - cv2.GaussianBlur(g, (0, 0), 1.5)
        skm = g <= np.percentile(g, 40)
        sn = 1.4826 * float(np.median(np.abs(r[skm] - np.median(r[skm])))) or 1e-4
        T = push * sn
        gn = bg + h * (h * h / (h * h + T * T))
        lvl0 = float(np.median(g[skm]))
        out = np.clip(out * (gn / np.maximum(g, 1e-6))[..., None], 0, 1)
        print(f"  faint stars pushed back: threshold {push:g} x sky noise ({T:.4f})")
        # owner 2026-12-13 (M 35/M 39/M 46 vs NGC 752): "It is like the sky is crushed all the way to black." bg is a
        # morphological OPENING, which sits under the sky median, so the sky noise counted as faint stars and was pushed
        # down to that floor (0.05 -> ~0.016, a fifth of the frame under 4/255). The push is for stars: the sky goes
        # back to the level step 3 set (a shift, like step 3).
        if a.star_push_sky == "keep":
            lvl1 = float(np.median(out.mean(axis=2)[skm]))
            out = np.clip(out + (lvl0 - lvl1), 0, 1)
            print(f"  sky kept at {lvl0:.4f} (the push-back had moved it to {lvl1:.4f})")
        snap("star_push", out)

    # 4 ── star colour limit (star_chroma.py), on the finished frame. A
    # cluster skips StarNet, so its star layer is zero and the footprint comes
    # from the peaks instead; a cluster field has no nebula for that to catch.
    if a.star_chroma_max > 0:
        import star_chroma
        mask = (star_chroma.mask_from_layer(stars) if float(stars.max()) > 0
                else star_chroma.mask_from_peaks(out))
        out = star_chroma.limit(out, mask, a.star_chroma_max, reach=a.star_chroma_reach)
        snap("starcolour", out)

    if a.dump_fits:
        from astropy.io import fits
        fits.writeto(str(a.dump_fits), np.moveaxis(np.clip(out, 0, 1)[::-1][..., ::-1], -1, 0).astype(np.float32),
                     overwrite=True)
    a.out_jpg.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(a.out_jpg), (out * 255).astype(np.uint8),
                ([cv2.IMWRITE_JPEG_QUALITY, int(a.jpg_quality)] if str(a.out_jpg).lower().endswith(('.jpg', '.jpeg')) else []))
    print(f"minimal_finish → {a.out_jpg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
