#!/usr/bin/env python3
"""Lucky-imaging stack of a planet from a video.

This is a different problem from the deep-sky chain and shares none of its
stages. There is no sky background to model, no stars to reject, and no
stretch to solve: the planet is a small, bright, high-contrast object and
the enemy is atmospheric seeing, which varies frame to frame.

The method is therefore "lucky imaging": most frames are blurred by the
atmosphere, a minority are sharp, and the sharp ones are found and kept.

  1. locate    the planet in each frame by centre of mass, which is
               subpixel and far steadier on a small disk than argmax
  2. upsample  BEFORE aligning, so shifts finer than a source pixel can be
               applied at all. Saturn spans only ~24 px here, so subpixel
               alignment is most of the available detail
  3. align     by phase correlation against a reference. Saturn's rings
               make this reliable: an asymmetric shape gives the
               correlation a unique peak, where a bare disk would not
  4. grade     every frame for sharpness and keep the best fraction
  5. stack     the keepers by mean, which is what buys the SNR
  6. undisperse  re-register the colour channels onto each other. The
               atmosphere is a weak prism, so a low target arrives with
               its red image displaced from its blue one. This is
               measured, not assumed, and skipped when it is negligible

Whether stage 6 does anything is a property of the night, not the planet.
Measured on these two clips, red-to-blue separation was 0.14 px for Saturn
(high, and below the point of caring) and 1.64 px for Venus (low in the
west, ~6% of its 28 px disk — visible as a red fringe on one limb and a
blue fringe on the other).

Field rotation is ignored deliberately. An alt-az mount rotates the field
up to ~0.25 deg/min, so over a 50 s clip that is ~0.2 deg — under one pixel
at this planet's radius, and correcting it would cost an interpolation.

Usage:
  python planetary_stack.py <video> <out.png> [--keep 0.5] [--upsample 4]
"""
from __future__ import annotations
import argparse
from pathlib import Path

import cv2
import numpy as np


def locate(gray: np.ndarray) -> tuple[float, float]:
    """Subpixel centre of the planet by centre of mass above a threshold."""
    bl = cv2.GaussianBlur(gray, (0, 0), 2)
    thr = 0.25 * float(bl.max())
    m = bl > thr
    if m.sum() < 4:
        cy, cx = np.unravel_index(int(np.argmax(bl)), bl.shape)
        return float(cx), float(cy)
    w = np.where(m, bl, 0.0)
    ys, xs = np.nonzero(m)
    tot = float(w[m].sum())
    return float((xs * w[m]).sum() / tot), float((ys * w[m]).sum() / tot)


def sharpness(crop: np.ndarray) -> float:
    """Seeing quality proxy: energy in the high-frequency band.

    Laplacian variance over the whole crop would mostly measure the empty
    background, so it is taken over the planet's own footprint.
    """
    g = crop.astype(np.float32)
    m = g > 0.25 * g.max()
    if m.sum() < 4:
        return 0.0
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
    return float((lap[m] ** 2).mean())


def dispersion(stack: np.ndarray) -> list[tuple[float, float]]:
    """Displacement of each channel from green, in upsampled pixels.

    Phase correlation rather than centre of mass: the channels differ in
    brightness and in how much of the limb clips, and a centroid answers
    to both of those, where a correlation peak answers only to position.

    Measured on the stack, not per frame. Dispersion is set by the target's
    altitude, which over a one-minute clip is constant to far better than
    the pixel this is trying to resolve — and the stack is where the noise
    is lowest. A constant shift also commutes with the averaging, so
    correcting here is equivalent to having corrected every frame.
    """
    g = stack[..., 1].astype(np.float64)
    han = cv2.createHanningWindow((g.shape[1], g.shape[0]), cv2.CV_64F)
    out = []
    for ch in (0, 1, 2):
        if ch == 1:
            out.append((0.0, 0.0))
            continue
        (dx, dy), _ = cv2.phaseCorrelate(g, stack[..., ch].astype(np.float64), han)
        out.append((dx, dy))
    return out


def undisperse(stack: np.ndarray, offs: list[tuple[float, float]]) -> np.ndarray:
    """Shift each channel back onto green."""
    out = np.empty_like(stack)
    for ch, (dx, dy) in enumerate(offs):
        M = np.float32([[1, 0, -dx], [0, 1, -dy]])
        out[..., ch] = cv2.warpAffine(stack[..., ch], M,
                                      (stack.shape[1], stack.shape[0]),
                                      flags=cv2.INTER_LANCZOS4,
                                      borderMode=cv2.BORDER_REPLICATE)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--box", type=int, default=96,
                    help="source-pixel half-size of the crop around the planet")
    ap.add_argument("--upsample", type=int, default=4,
                    help="upsample factor applied before alignment, so "
                         "subpixel shifts are representable")
    ap.add_argument("--keep", type=float, default=0.5,
                    help="fraction of frames to keep, best-sharpness first")
    ap.add_argument("--deconv", type=int, default=30,
                    help="Richardson-Lucy iterations on the STACK. 0 = off. "
                         "Stacking cannot sharpen; this is what recovers "
                         "the detail the averaged seeing blurred away")
    ap.add_argument("--psf", type=float, default=1.6,
                    help="assumed gaussian psf sigma, in SOURCE pixels")
    ap.add_argument("--full-frame", type=Path, default=None,
                    help="also write the whole sensor frame at native "
                         "resolution, planet replaced by the stack")
    ap.add_argument("--dispersion", choices=("auto", "off"), default="auto",
                    help="re-register the colour channels onto each other. "
                         "'auto' measures the separation and applies the "
                         "correction only when it exceeds --dispersion-min")
    ap.add_argument("--dispersion-min", type=float, default=0.3,
                    help="source pixels of red-to-blue separation below "
                         "which the correction is not worth an interpolation")
    ap.add_argument("--sat", type=float, default=254.0,
                    help="level at or above which a pixel is taken as "
                         "clipped and withheld from the deconvolution")
    ap.add_argument("--max-frames", type=int, default=0)
    a = ap.parse_args()

    cap = cv2.VideoCapture(str(a.video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {a.video}")

    B, U = a.box, a.upsample
    crops, scores, cents = [], [], []
    src_h = src_w = 0
    n = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        n += 1
        if a.max_frames and n > a.max_frames:
            break
        src_h, src_w = fr.shape[:2]
        g = fr.mean(axis=2).astype(np.float32)
        cx, cy = locate(g)
        x0, y0 = int(round(cx)) - B, int(round(cy)) - B
        if x0 < 0 or y0 < 0 or y0 + 2 * B > fr.shape[0] or x0 + 2 * B > fr.shape[1]:
            continue
        c = fr[y0:y0 + 2 * B, x0:x0 + 2 * B].astype(np.float32)
        # shift the residual fraction of a pixel out now, so the upsampled
        # copy starts already centred to better than a source pixel
        M = np.float32([[1, 0, (B - (cx - x0))], [0, 1, (B - (cy - y0))]])
        c = cv2.warpAffine(c, M, (2 * B, 2 * B), flags=cv2.INTER_LANCZOS4,
                           borderMode=cv2.BORDER_REPLICATE)
        big = cv2.resize(c, (2 * B * U, 2 * B * U),
                         interpolation=cv2.INTER_LANCZOS4)
        crops.append(big)
        cents.append((cx, cy))
        scores.append(sharpness(big.mean(axis=2)))
    cap.release()

    if not crops:
        raise SystemExit("no usable frames")
    scores = np.array(scores)
    order = np.argsort(scores)[::-1]
    k = max(1, int(round(a.keep * len(crops))))
    keep = order[:k]
    print(f"frames read {n}, usable {len(crops)}, keeping best {k} "
          f"({100 * k / len(crops):.0f}%)")
    print(f"sharpness: best {scores.max():.1f}, kept-min "
          f"{scores[keep].min():.1f}, worst {scores.min():.1f} "
          f"-> discarding the blurriest {100 * (1 - a.keep):.0f}%")

    # Reference is the mean of the very best few: sharper than any single
    # frame's noise, and already close to the final alignment.
    ref = np.mean([crops[i] for i in order[:max(3, k // 10)]], axis=0)
    ref_g = ref.mean(axis=2)

    acc = np.zeros_like(ref, dtype=np.float64)
    used, shifts = 0, []
    # Window the correlation. The planet is a small blob in a large black
    # field, and an unwindowed FFT treats the crop edges as a step, which
    # puts a spurious component into the correlation peak.
    han = cv2.createHanningWindow((ref_g.shape[1], ref_g.shape[0]), cv2.CV_64F)
    for i in keep:
        g = crops[i].mean(axis=2)
        (dx, dy), resp = cv2.phaseCorrelate(ref_g.astype(np.float64),
                                            g.astype(np.float64), han)
        if abs(dx) > 8 * U or abs(dy) > 8 * U:
            continue                      # correlation failed; drop it
        M = np.float32([[1, 0, -dx], [0, 1, -dy]])
        acc += cv2.warpAffine(crops[i], M, (g.shape[1], g.shape[0]),
                              flags=cv2.INTER_LANCZOS4,
                              borderMode=cv2.BORDER_REPLICATE)
        shifts.append((dx, dy))
        used += 1

    cen = np.array([cents[i] for i in keep])
    med_cx, med_cy = float(np.median(cen[:, 0])), float(np.median(cen[:, 1]))
    stack = acc / max(used, 1)
    sh = np.array(shifts)
    print(f"aligned and stacked {used} frames; alignment corrections applied "
          f"had rms {np.sqrt((sh ** 2).sum(axis=1).mean()) / U:.2f} source px")

    # Undisperse before deconvolving, so that RL is handed three channels
    # that agree about where the planet is. Deconvolution is per channel
    # and would otherwise happily sharpen each one about its own centre,
    # locking the fringes in at higher contrast than they arrived with.
    if a.dispersion == "auto":
        offs = dispersion(stack)
        rb = np.hypot(offs[2][0] - offs[0][0], offs[2][1] - offs[0][1]) / U
        print(f"dispersion: red-to-blue separation {rb:.2f} source px "
              f"(R {offs[2][0] / U:+.2f},{offs[2][1] / U:+.2f}  "
              f"B {offs[0][0] / U:+.2f},{offs[0][1] / U:+.2f} from green)")
        if rb >= a.dispersion_min:
            stack = undisperse(stack, offs)
            print(f"  -> corrected; above the {a.dispersion_min} px threshold")
        else:
            print(f"  -> left alone; below the {a.dispersion_min} px threshold")

    # Deconvolve. Stacking buys signal-to-noise and buys NOTHING in
    # sharpness — averaging frames of differing seeing yields the AVERAGE
    # PSF, which is broader than the best single frame's. That is why an
    # unsharpened stack looks softer than the sharpest frame that went into
    # it, and why every planetary workflow ends in deconvolution.
    #
    # Richardson-Lucy, because it is non-negative and flux-conserving, which
    # suits a bright object on a black field. It is run on the stack rather
    # than any single frame precisely because RL amplifies noise, and the
    # stack is where the noise is lowest.
    if a.deconv > 0:
        psf = cv2.getGaussianKernel(int(6 * a.psf * U) | 1, a.psf * U)
        psf = (psf @ psf.T).astype(np.float64)
        psf /= psf.sum()
        flip = psf[::-1, ::-1]
        dec = np.empty_like(stack)
        clipped = 0
        for ch in range(stack.shape[2]):
            obs = stack[..., ch] / 255.0
            # Withhold saturated pixels from the update. Where the sensor
            # hit its ceiling the recorded value is a lower bound, not a
            # measurement, and RL — which believes what it is shown — will
            # invent the missing flux as a bright overshoot around the
            # core. Forcing the ratio to 1 there says "no information"
            # instead of "this is the truth".
            sat = obs >= (a.sat / 255.0)
            clipped += int(sat.sum())
            # Start from the observation, not a flat field. From flat, RL
            # spends its whole budget rebuilding the blurry image before it
            # begins to sharpen — measured, 40 iterations moved the result
            # by a mean of 0.31/255, i.e. visually nothing.
            est = obs.copy()
            for _ in range(a.deconv):
                conv = cv2.filter2D(est, -1, psf, borderType=cv2.BORDER_REPLICATE)
                rel = obs / np.maximum(conv, 1e-6)
                rel[sat] = 1.0
                est *= cv2.filter2D(rel, -1, flip, borderType=cv2.BORDER_REPLICATE)
                est = np.clip(est, 0, 4.0)
            dec[..., ch] = est * 255.0
        stack = dec
        print(f"deconvolved: {a.deconv} Richardson-Lucy iterations, "
              f"gaussian psf sigma {a.psf} source px"
              + (f"; {clipped} clipped px withheld" if clipped else ""))

    out = np.clip(stack, 0, 255).astype(np.uint8)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(a.out.suffix, out)[1].tofile(str(a.out))
    print(f"wrote {a.out}")

    # Full sensor frame, at the camera's own resolution.
    #
    # Nothing is stacked outside the planet because there IS nothing: the
    # Seestar's planetary mode zeroes the rest of the sensor (measured —
    # exactly 0 non-zero pixels outside Saturn, not merely dark). So the
    # honest reconstruction is the stacked planet returned to native
    # sampling and placed back at the position it actually occupied.
    if a.full_frame:
        native = cv2.resize(stack, (stack.shape[1] // U, stack.shape[0] // U),
                            interpolation=cv2.INTER_AREA)
        full = np.zeros((src_h, src_w, 3), np.float32)
        px, py = int(round(med_cx)), int(round(med_cy))
        hh, ww = native.shape[0] // 2, native.shape[1] // 2
        y0, x0 = py - hh, px - ww
        ys0, xs0 = max(0, y0), max(0, x0)
        ys1, xs1 = min(src_h, y0 + native.shape[0]), min(src_w, x0 + native.shape[1])
        full[ys0:ys1, xs0:xs1] = native[ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0]
        ff = np.clip(full, 0, 255).astype(np.uint8)
        fp = a.full_frame
        fp.parent.mkdir(parents=True, exist_ok=True)
        params = ([int(cv2.IMWRITE_JPEG_QUALITY), 95]
                  if fp.suffix.lower() in (".jpg", ".jpeg") else [])
        cv2.imencode(fp.suffix, ff, params)[1].tofile(str(fp))
        print(f"wrote {fp}  ({src_w}x{src_h}, planet at "
              f"({px}, {py}), native sampling)")

    # A single frame at the same scale, for an honest before/after.
    one = np.clip(crops[int(order[0])], 0, 255).astype(np.uint8)
    ref_path = a.out.with_name(a.out.stem + "_bestsingle" + a.out.suffix)
    cv2.imencode(a.out.suffix, one)[1].tofile(str(ref_path))
    print(f"wrote {ref_path}  (best single frame, same scale)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
