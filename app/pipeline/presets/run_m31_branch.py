#!/usr/bin/env python3
"""M 31 branch of the protected galaxy chain (2026-10-23).

Stages 1-4 of run_galaxy_protected.py (pcc, denoise, stretch, StarNet) are
REUSED from a private copy of the production split; nothing in the shared
chain is run or written. This script adds one stage and then runs the
production finisher with M 31's own production knobs:

  4b  split_recover.py    give the bulge / M 32 / M 110 back to the starless
                          layer; tighten star halos        (--halo-keep,
                          --open-radius, --plateau; --no-recover = control)
  5-7 uniform_noise.py    unchanged, with pipelines.py's galaxy preset +
                          PER_TARGET_ARGS["m31"] reproduced here, and any
                          override given on this command line winning

With --no-recover and no overrides the output must equal the production
render byte for byte apart from JPEG encoding; that is the control that
proves the branch is the same chain.

    python run_m31_branch.py --variant control --no-recover
    python run_m31_branch.py --variant recover
    python run_m31_branch.py --variant vivid --saturation 1.7 --colour-preserve 0.5
"""
from __future__ import annotations
import argparse
import subprocess
import sys
import time
from pathlib import Path

PRESETS = Path(__file__).resolve().parent
ROOT = PRESETS.parent.parent
DEFAULT_WORK = ROOT / "siril" / "m31" / "work_m31branch"
DEFAULT_OUT = ROOT / "shipping_review" / "2026-10-23_m31_vibrance_halo"
LABEL = "m31full"

# pipelines.py PROTECTED_PRESET_ARGS["galaxy"] + PER_TARGET_ARGS["m31"], as
# run_galaxy_protected.py hands them to uniform_noise.py (driver defaults
# for everything the preset does not name). Copied, not imported, so the
# branch cannot drift the production file and the production file cannot
# silently change what this control means.
PRODUCTION = {
    "--black": "0.0",
    "--midtone": "0.42",
    "--sky-target": "0.05",
    "--saturation": "1.30",          # m31 override of the class 1.50
    "--smooth-sigma": "3.0",
    "--subject-target": "0.30",
    "--disk-core": "0.092",          # m31 override
    "--sat-weight": "subject",
    "--min-snr": "6.0",
    "--target-noise": "0.016",
    "--colour-preserve": "0.0",
    "--target-scale": "1.0",
    "--pyramid": "4",
    "--mid-scale": "1.0",
    "--mid-band-lo": "4.0",
    "--mid-band-smooth": "30.0",
    "--highlight-ceiling": "0.80",
    "--highlight-pivot": "0.0",
    "--highlight-gain": "1.0",
    "--highlight-knee": "0.06",
    "--highlight-centre": "0.0",
    "--sat-rolloff": "0.0",          # branch knob; 0 = production behaviour
    "--sat-disk-boost": "1.0",       # branch knob; 1 = production behaviour
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, help="output name: m31_<variant>.jpg")
    ap.add_argument("--work", type=Path, default=DEFAULT_WORK)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--no-recover", action="store_true",
                    help="skip stage 4b: finish the production split as is (control)")
    ap.add_argument("--open-radius", type=int, default=12)
    ap.add_argument("--halo-keep", type=float, default=1.0)
    ap.add_argument("--plateau", type=float, default=0.85)
    ap.add_argument("--region-sigmas", type=float, default=5.0)
    # ── stages 2-4 from the original stack: re-stretch the calibrated linear
    # master and split it again. Nothing is applied to a finished picture;
    # the curve itself changes, and everything downstream follows.
    ap.add_argument("--restretch", action="store_true",
                    help="run protected_stretch + StarNet on the private copy's "
                         "calibrated linear master before the finisher")
    ap.add_argument("--target", type=float, default=0.20,
                    help="[--restretch] autostretch target median (production 0.20)")
    ap.add_argument("--lp-sigmas", type=float, default=0.0,
                    help="[--restretch] shadow-protection pivot in sky sigmas (production 0)")
    ap.add_argument("--stretch-colour-preserve", type=float, default=0.0,
                    help="[--restretch] stretch luminance and re-impose the LINEAR colour "
                         "ratios (production 0). The finisher's own --colour-preserve is "
                         "a separate override")
    ap.add_argument("--chroma-sigma", type=float, default=4.0,
                    help="[--restretch] colour-only blur before the stretch (production 4)")
    ap.add_argument("--final-denoise", type=float, default=0.0,
                    help="GraXpert AI denoise strength (0-1) applied to the FINISHED "
                         "frame as the very last stage, from the finisher's float FITS. "
                         "0 = off (production). Owner's rule: AI denoise is the last step; "
                         "measured 2026-10-24 on M 31, 0.9 halves sky ripple and keeps the "
                         "core, lanes and stars")
    ap.add_argument("--sat-curve", type=float, nargs=4, default=None, metavar=("L0", "L1", "L2", "L3"),
                    help="finisher saturation by brightness: none below L0, full L1-L2, none above L3 "
                         "(40 px-blurred luminance, 0..1). Unset = production")
    ap.add_argument("--sat-map", nargs="+", default=None, metavar="F:M",
                    help="finisher chroma multiplier by brightness, f:m pairs (m may be < 1). Unset = production")
    ap.add_argument("--split-from", default=None, metavar="VARIANT",
                    help="finish the split a previous --restretch VARIANT kept, instead "
                         "of the production split (finisher-only retune, seconds)")
    a, overrides = ap.parse_known_args()
    if len(overrides) % 2:
        raise SystemExit(f"overrides must be --flag value pairs: {overrides}")
    for f in overrides[::2]:
        if f not in PRODUCTION:
            raise SystemExit(f"unknown finisher override {f}; known: {sorted(PRODUCTION)}")

    a.out.mkdir(parents=True, exist_ok=True)
    log = a.out / f"{a.variant}.log"
    lines = [f"# m31 branch variant {a.variant}  {time.strftime('%Y-%m-%d %H:%M:%S')}"]

    # Every split has its own label, so no variant can overwrite the
    # production split (`m31full`) or another variant's. A re-stretch writes
    # `m31full_<variant>_stretched.fits` and its StarNet pair; --split-from
    # reads another variant's pair back.
    src_label = LABEL
    if a.split_from:
        src_label = f"{LABEL}_{a.split_from}"
        lines.append(f"split from variant {a.split_from}")
    if a.restretch:
        src_label = f"{LABEL}_{a.variant}"
    starless = a.work / f"{src_label}_prot_starless.fits"
    stars = a.work / f"starmask_{src_label}_stretched.fits"
    if a.split_from and not (starless.exists() and stars.exists()):
        raise SystemExit(f"no kept split for variant {a.split_from!r} in {a.work}")

    if a.restretch:
        sys.path.insert(0, str(ROOT))
        sys.path.insert(0, str(ROOT / "src"))   # config, solve_missing
        import config as _cfg                                   # noqa: E402
        pcc = a.work / f"{LABEL}_pcc.fits"
        den = a.work / f"{LABEL}_pccden.fits"
        stretched = a.work / f"{src_label}_stretched.fits"
        src = den if den.exists() else pcc
        if not src.exists():
            raise SystemExit(f"no calibrated linear master in {a.work}")
        # exactly the driver's call: chroma smooth, no BM3D, curve frozen on
        # the pre-denoise statistics, applied to the denoised data
        cmd = [sys.executable, str(PRESETS / "protected_stretch.py"), str(src), str(stretched),
               "--chroma-sigma", str(a.chroma_sigma), "--luma-bm3d", "0.0",
               "--lp-sigmas", str(a.lp_sigmas),
               "--colour-preserve", str(a.stretch_colour_preserve),
               "--target", str(a.target)] + (["--curve-from", str(pcc)] if src is den else [])
        lines.append("$ " + " ".join(cmd[1:]))
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        lines.append(r.stdout + r.stderr + f"\nstretch {time.time() - t0:.0f}s rc={r.returncode}")
        if r.returncode or not stretched.exists():
            log.write_text("\n".join(lines), encoding="utf-8")
            raise SystemExit(f"protected_stretch failed, see {log}")
        # StarNet, through Siril, as production part B does — on THIS work dir
        tpl = (PRESETS / "galaxy_protected_b.ssf").read_text(encoding="utf-8")
        ssf = tpl.replace("{{WORK}}", str(a.work.resolve())).replace("{{LABEL}}", src_label)
        if _cfg.STARNET_EXE:
            ssf = ssf.replace("\nstarnet\n",
                              f"\nset core.starnet_exe={_cfg.STARNET_EXE}\nstarnet\n", 1)
        ssf_b = a.work / "prot_b_branch.ssf"
        ssf_b.write_text(ssf, encoding="utf-8")
        for f in (starless, stars, a.work / f"starless_{src_label}_stretched.fits"):
            f.unlink(missing_ok=True)                           # no stale split, ever
        cmd = [_cfg.SIRIL_CLI, "-d", str(a.work.resolve()), "-s", str(ssf_b.resolve())]
        lines.append("$ " + " ".join(cmd))
        t0 = time.time()
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        lines.append((r.stdout or "")[-1500:] + (r.stderr or "")[-500:]
                     + f"\nstarnet {time.time() - t0:.0f}s rc={r.returncode}")
        if not (starless.exists() and stars.exists()):
            log.write_text("\n".join(lines), encoding="utf-8")
            raise SystemExit(f"StarNet produced no split, see {log}")
        lines.append(f"split kept as {src_label}_* for --split-from {a.variant}")
    if not a.no_recover:
        cmd = [sys.executable, str(PRESETS / "split_recover.py"), str(a.work), src_label,
               "--open-radius", str(a.open_radius), "--halo-keep", str(a.halo_keep),
               "--plateau", str(a.plateau), "--region-sigmas", str(a.region_sigmas),
               "--suffix", a.variant, "--report-dir", str(a.out)]
        lines.append("$ " + " ".join(cmd[1:]))
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        lines.append(r.stdout + r.stderr)
        if r.returncode:
            log.write_text("\n".join(lines), encoding="utf-8")
            raise SystemExit(f"split_recover failed, see {log}")
        starless = a.work / f"{src_label}_prot_starless_{a.variant}.fits"
        stars = a.work / f"starmask_{src_label}_stretched_{a.variant}.fits"

    knobs = dict(PRODUCTION)
    for f, v in zip(overrides[::2], overrides[1::2]):
        knobs[f] = v
    final = a.out / f"m31_{a.variant}.jpg"
    cmd = [sys.executable, str(PRESETS / "uniform_noise.py"), str(starless), str(stars), str(final)]
    for f, v in knobs.items():
        cmd += [f, v]
    finished_fits = a.work / f"m31_{a.variant}_finished.fits"
    if a.final_denoise > 0:
        cmd += ["--dump-fits", str(finished_fits)]
    if a.sat_curve:
        cmd += ["--sat-curve"] + [str(v) for v in a.sat_curve]
    if a.sat_map:
        cmd += ["--sat-map"] + list(a.sat_map)
    lines.append("$ " + " ".join(cmd[1:]))
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    lines.append(r.stdout + r.stderr)
    lines.append(f"finisher {time.time() - t0:.0f}s rc={r.returncode}")
    log.write_text("\n".join(lines), encoding="utf-8")
    if r.returncode or not final.exists():
        raise SystemExit(f"finisher failed, see {log}")

    if a.final_denoise > 0:
        # The very last stage: GraXpert's denoiser on the finished frame at
        # float precision. GPU first, CPU if the GPU run produced nothing.
        sys.path.insert(0, str(ROOT))
        sys.path.insert(0, str(ROOT / "src"))   # config, solve_missing
        import config as _cfg                                   # noqa: E402
        import cv2
        import numpy as np
        from astropy.io import fits as _fits
        denoised = a.work / f"m31_{a.variant}_finished_dn"
        t1 = time.time()
        for gpu in ("true", "false"):
            cmd = [_cfg.GRAXPERT, str(finished_fits), "-cli", "-cmd", "denoising",
                   "-strength", str(a.final_denoise), "-gpu", gpu, "-output", str(denoised)]
            lines.append("$ " + " ".join(cmd))
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                               errors="replace", timeout=3600)
            if denoised.with_suffix(".fits").exists():
                break
            lines.append(f"  GraXpert on gpu={gpu} produced no output; "
                         + (r.stdout or r.stderr or "")[-300:])
        if not denoised.with_suffix(".fits").exists():
            log.write_text("\n".join(lines), encoding="utf-8")
            raise SystemExit(f"final denoise produced no output, see {log}")
        d = _fits.getdata(str(denoised.with_suffix(".fits"))).astype(np.float32)
        d = d / 65535.0 if d.max() > 5 else d
        bgr = np.clip(np.moveaxis(d, 0, -1)[::-1][..., ::-1], 0, 1)
        cv2.imwrite(str(final), (bgr * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])
        lines.append(f"final denoise {a.final_denoise} -> {final.name} ({time.time() - t1:.0f}s)")
        log.write_text("\n".join(lines), encoding="utf-8")
    changed = {f: v for f, v in knobs.items() if PRODUCTION[f] != v}
    print(f"{final.name}: recover={'no' if a.no_recover else f'halo-keep {a.halo_keep}'}"
          f"{' ' + ' '.join(f'{k} {v}' for k, v in changed.items()) if changed else ''}"
          f"{f' final-denoise {a.final_denoise}' if a.final_denoise > 0 else ''}"
          f"{f' sat-curve {a.sat_curve}' if a.sat_curve else ''}"
          f"{f' sat-map {a.sat_map}' if a.sat_map else ''}"
          f"  ({time.time() - t0:.0f}s, log {log.name})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
