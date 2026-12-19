#!/usr/bin/env python3
"""Stage 8 of the protected galaxy chain: GraXpert's AI denoiser on the FINISHED frame.

    python final_denoise.py <finished.fits> <out_stem> --strength 0.9 [--jpg final.jpg]

The owner's rule (2026-10-24): AI denoise is the very last step. Measured on M 31 against
the no-degradation gate it halves the sky ripple and takes the sky's colour undulation
0.27 -> 0.07 while lanes and stars stay put; run BEFORE the finisher it cost lane contrast.
The input is the finisher's float dump (uniform_noise.py --dump-fits), never an 8-bit JPEG.
Writes <out_stem>.fits (GraXpert's own output) and, with --jpg, the JPEG the album ships.
GPU first; if that produces nothing, CPU (the outputs are bit-identical, config.py).
"""
from __future__ import annotations
import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

PRESETS = Path(__file__).resolve().parent
sys.path.insert(0, str(PRESETS.parent.parent))
sys.path.insert(0, str(PRESETS.parent.parent / "src"))   # config, solve_missing
try:
    from config import GRAXPERT, GRAXPERT_GPU   # noqa: E402
except Exception:                                # standalone fallback
    import shutil
    GRAXPERT = shutil.which("graxpert") or str(Path.home() / "AppData/Local/Programs/GraXpert/GraXpert.exe")
    GRAXPERT_GPU = True


def fits_to_jpg(fits_path: Path, jpg: Path) -> None:
    import cv2
    from astropy.io import fits
    d = fits.getdata(str(fits_path)).astype(np.float32)
    d = d / 65535.0 if d.max() > 5 else d
    bgr = np.clip(np.moveaxis(d, 0, -1)[::-1][..., ::-1], 0, 1)
    jpg.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(jpg), (bgr * 255 + 0.5).astype(np.uint8), ([cv2.IMWRITE_JPEG_QUALITY, 95] if str(jpg).lower().endswith(('.jpg', '.jpeg')) else []))


def ballness(bgr: np.ndarray, free: np.ndarray) -> float:
    """The popcorn shape (owner 2026-12-03): robust sigma of the 1-2.5 px band over that of the pixel grain (< 0.7 px),
    on Lab L, star-free pixels only. Plain grain reads ~0.9-1.0 at every stage up to here; GraXpert turned Pac-Man's
    into balls (1.0 -> 2.6) and NGC 6823's (1.3 -> 3.1), where the confirmed photos grow x1.1-1.3."""
    import cv2
    L = cv2.cvtColor(np.clip(bgr, 0, 1).astype(np.float32), cv2.COLOR_BGR2Lab)[..., 0]
    mad = lambda x: 1.4826 * float(np.median(np.abs(x[free] - np.median(x[free]))))
    fine = mad(L - cv2.GaussianBlur(L, (0, 0), 0.7))
    return mad(cv2.GaussianBlur(L, (0, 0), 1.0) - cv2.GaussianBlur(L, (0, 0), 2.5)) / max(fine, 1e-6)


def popcorn_check(a, result: Path, strength: float) -> float | str:
    """Measure what the AI pass did to the shape of the star-free grain; with --popcorn-switch, swap the denoiser."""
    import cv2
    from astropy.io import fits
    unit = lambda d: d / 65535.0 if d.max() > 5 else d
    bgr = lambda d: np.moveaxis(unit(d.astype(np.float32)), 0, -1)[..., ::-1]
    O, R = bgr(fits.getdata(str(a.src))), bgr(fits.getdata(str(result)))
    st = unit(fits.getdata(str(a.stars)).astype(np.float32))
    Ls = st.mean(axis=0) if st.ndim == 3 else st
    if Ls.shape != O.shape[:2]:
        Ls = cv2.resize(Ls, (O.shape[1], O.shape[0]), interpolation=cv2.INTER_AREA)
    free = cv2.dilate((Ls > 0.02).astype(np.uint8), np.ones((7, 7), np.uint8)) == 0
    if free.mean() < 0.2:
        print(f"  popcorn check: only {100 * free.mean():.0f}% of the frame is star-free -- not judged")
        return strength
    b0, b1 = ballness(O, free), ballness(R, free)
    grow = b1 / max(b0, 1e-6)
    print(f"  popcorn check: star-free ballness {b0:.2f} -> {b1:.2f} (x{grow:.2f})"
          + (f", switch at x{a.popcorn_switch:.2f}" if a.popcorn_switch > 0 else ""))
    if a.popcorn_switch <= 0 or grow <= a.popcorn_switch:
        return strength
    from multiscale_nr import nr_bgr
    out, info = nr_bgr(np.clip(O, 0, 1), 1.0)
    hdr = fits.getheader(str(result))
    fits.writeto(str(result), np.moveaxis(out[..., ::-1], -1, 0).astype(np.float32), hdr, overwrite=True)
    b2 = ballness(out, free)
    print(f"  POPCORN: GraXpert made balls (x{grow:.2f}); multiscale noise reduction instead "
          f"(ballness {b0:.2f} -> {b2:.2f}, band noise L {info['noise_L']})")
    return "multiscale (popcorn switch)"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("src", type=Path, help="the finisher's float FITS")
    ap.add_argument("out", type=Path, help="output stem; GraXpert writes <stem>.fits")
    ap.add_argument("--strength", type=float, default=0.9)
    ap.add_argument("--jpg", type=Path, default=None, help="also write this JPEG")
    ap.add_argument("--level-band", type=str, default="",
                    help="LEVELLED (owner 2026-12-01): 'LO,HI' sky noise band (tools/noise_level.py). Owner: "
                         "\"a target range of noise to be around 0.6-1.2 and that be what all images go towards. "
                         "Too much like <0.6 and we are loosing detail, too little [>1.2] we are probably seeing "
                         "more noise than detail.\" Inside the band --strength stands; above HI the strength rises "
                         "(to --level-max), below LO it falls (to --level-min). Still ONE AI pass: run at "
                         "--level-max, then blended. Empty = off")
    ap.add_argument("--level-max", type=float, default=0.95,
                    help="the cap: past it the AI pass smooths real faint structure and adds its own texture")
    ap.add_argument("--level-min", type=float, default=0.30)
    ap.add_argument("--ai-model", default="",
                    help="GraXpert denoise model version; empty = the version pinned in Pipelines "
                         "(data/node_settings.json final_denoise.ai_model, default 'latest')")
    ap.add_argument("--stars", type=Path, default=None,
                    help="the star layer from the split (starmask_*): the popcorn check measures only where it is empty")
    ap.add_argument("--popcorn-switch", type=float, default=0.0,
                    help="experiment 2026-12-03 (owner: \"use a different denoiser if the popcorn comes up\"): when "
                         "GraXpert grows the star-free ballness by more than this factor, its result is thrown away "
                         "and multiscale_nr.py denoises the same input instead. 0 = off (the ballness is still logged)")
    a = ap.parse_args()
    band = tuple(float(x) for x in a.level_band.split(",")) if a.level_band else None
    if not a.ai_model:
        try:
            import node_settings
            a.ai_model = node_settings.get("final_denoise", "ai_model") or "latest"
        except Exception:                          # noqa: BLE001 -- never fail the render over a pin
            a.ai_model = "latest"
    ver = [] if a.ai_model in ("", "latest") else ["-ai_version", a.ai_model]
    result = a.out.with_suffix(".fits")
    result.unlink(missing_ok=True)                 # freshness, not existence
    t0 = time.time()
    run_s = max(a.strength, a.level_max) if band else a.strength
    order = ["true", "false"] if GRAXPERT_GPU else ["false"]
    for gpu in order:
        cmd = [GRAXPERT, str(a.src), "-cli", "-cmd", "denoising", "-strength", str(run_s),
               "-gpu", gpu, "-output", str(a.out), *ver]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=3600)
        if result.exists():
            break
        print(f"  GraXpert on gpu={gpu} produced no output: " + (r.stdout or r.stderr or "")[-300:])
    if not result.exists():
        raise SystemExit("final denoise produced no output")
    if band:
        # GraXpert's strength is a straight blend, out(s) = s*full + (1-s)*input (measured on NGC 7000: grain
        # 4.87 / 3.43 / 1.96 at 0.6 / 0.75 / 0.9), so every strength up to run_s comes from this one pass.
        # The strength moves from --strength only as far as the band needs: least change, least AI texture.
        import cv2
        from astropy.io import fits
        sys.path.insert(0, str(PRESETS.parent.parent / "tools"))
        from noise_level import sky_noise
        hdr = fits.getheader(str(result))
        unit = lambda d: d / 65535.0 if d.max() > 5 else d          # both readers downstream accept 0..1
        R = unit(fits.getdata(str(result)).astype(np.float32))
        O = unit(fits.getdata(str(a.src)).astype(np.float32))
        full = (R - (1 - run_s) * O) / run_s
        to8 = lambda x: np.clip(np.moveaxis(x, 0, -1)[::-1][..., ::-1], 0, 1) * 255
        lo, hi = band
        noise = lambda s: sky_noise(to8(s * full + (1 - s) * O))
        seen, chosen = [], a.strength
        n0 = noise(a.strength)
        seen.append(f"{a.strength:.2f}:{n0:.2f}")
        if np.isfinite(n0) and n0 > hi:                     # noisier than the band: denoise more
            chosen = run_s
            for s in np.arange(a.strength + 0.05, run_s + 1e-6, 0.05):
                n = noise(float(s)); seen.append(f"{s:.2f}:{n:.2f}")
                if np.isfinite(n) and n <= hi:
                    chosen = float(s)
                    break
        elif np.isfinite(n0) and n0 < lo:                   # smoother than the band: give detail back
            chosen = a.level_min
            for s in np.arange(a.strength - 0.05, a.level_min - 1e-6, -0.05):
                n = noise(float(s)); seen.append(f"{s:.2f}:{n:.2f}")
                if np.isfinite(n) and n >= lo:
                    chosen = float(s)
                    break
        fits.writeto(str(result), (chosen * full + (1 - chosen) * O).astype(np.float32), hdr, overwrite=True)
        print(f"  levelled: sky noise by strength {' '.join(seen)} -> {chosen:.2f} (band {lo}-{hi}, "
              f"range {a.level_min}-{run_s})")
        a.strength = chosen
    if a.stars is not None and a.stars.exists():
        a.strength = popcorn_check(a, result, a.strength)
    if a.jpg:
        fits_to_jpg(result, a.jpg)
    print(f"final denoise {a.strength} (model {a.ai_model}) -> {result.name}"
          f"{' and ' + a.jpg.name if a.jpg else ''} ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
