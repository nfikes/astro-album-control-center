#!/usr/bin/env python3
"""Minimal galaxy conditioning chain — the whole pipeline, six operations.

Built 2026-07-29 after a stage-by-stage inspection (experiments/stages)
showed everything through the PCC step was clean and everything after it
was doing far more work than the image needed. Operation count from the
bg-extracted linear master to the final JPEG: 6, against ~30 before.

  1  linear_chroma.py        smooth colour only, on linear data
  2  platesolve + pcc        colour calibration (Siril)
  3  autostretch -linked     THE stretch — one nonlinear op
  4  subsky -rbf             residual gradient removal
  5  starnet                 one star/starless split
  6  minimal_finish.py       one tone curve + soft stars + one level

Everything removed and the measured reason is in each module's header and
in experiments/PIPELINE_AUDIT.md round 8.

Usage:
  python run_galaxy_minimal.py --label m31full --work <dir> --out <dir>
                               --ra=00:42:44 --dec=+41:16:09
"""
from __future__ import annotations
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

PRESETS = Path(__file__).resolve().parent
SIRIL_CLI = shutil.which("siril-cli") or r"C:\Program Files\Siril\bin\siril-cli.exe"


def run(cmd: list[str], timeout: int = 1800, check: bool = True):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                       encoding="utf-8", errors="replace")
    if r.returncode != 0:
        tail = (r.stdout or "")[-1500:] + (r.stderr or "")[-800:]
        if check:
            raise RuntimeError(f"failed ({r.returncode}): {cmd[0]}\n{tail}")
        print(f"  ! nonzero exit {r.returncode} (tolerated)\n{tail[-500:]}")
    return r


def render(template: Path, dest: Path, subs: dict) -> None:
    txt = template.read_text(encoding="utf-8")
    for k, v in subs.items():
        txt = txt.replace(f"{{{{{k}}}}}", str(v))
    dest.write_text(txt, encoding="utf-8")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--label", required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ra", required=True)
    p.add_argument("--dec", required=True)
    p.add_argument("--input-fits", type=Path, default=None,
                   help="linear bg-extracted master; defaults to "
                        "<work>/<label>_denoised.fits from a previous run")
    # the six knobs, one per stage that has one
    p.add_argument("--chroma-sigma", type=float, default=4.0)
    p.add_argument("--midtone", type=float, default=0.10,
                   help="autostretch target (Siril)")
    p.add_argument("--tone-black", type=float, default=0.02)
    p.add_argument("--tone-midtone", type=float, default=0.30)
    p.add_argument("--star-blur", type=float, default=1.2)
    p.add_argument("--star-scale", type=float, default=1.0)
    p.add_argument("--sky-target", type=float, default=0.06)
    p.add_argument("--reuse-split", action="store_true",
                   help="skip stages 1-5 and re-run only the finish "
                        "(seconds instead of minutes)")
    a = p.parse_args()

    work, out = a.work, a.out
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    target = work / f"{a.label}_denoised.fits"
    starless = work / f"{a.label}_min_starless.fits"
    stars = work / f"starmask_{a.label}_min.fits"

    if not a.reuse_split:
        if a.input_fits:
            shutil.copy2(a.input_fits, target)
        if not target.exists():
            raise SystemExit(f"missing linear input: {target}")

        print(f"\n[1/6] linear chroma smooth (sigma={a.chroma_sigma}) — "
              f"the rainbow fix, 8559x cheaper here than after the stretch")
        r = run([sys.executable, str(PRESETS / "linear_chroma.py"),
                 str(target), "--sigma", str(a.chroma_sigma)])
        print(r.stdout.strip())

        print("\n[2-5/6] Siril: pcc -> autostretch -> subsky -> starnet")
        ssf = work / "minimal_stage2.ssf"
        render(PRESETS / "galaxy_minimal_stage2.ssf", ssf,
               {"WORK": work.resolve(), "LABEL": a.label,
                "TARGET_RA": a.ra, "TARGET_DEC": a.dec,
                "MIDTONE": a.midtone})
        # siril-cli 1.4.4 can segfault in PCC aperture photometry; the
        # script still completes the stretch/split, so tolerate it and
        # verify by checking the outputs exist.
        run([SIRIL_CLI, "-d", str(work.resolve()), "-s", str(ssf.resolve())],
            timeout=3600, check=False)
        if not (starless.exists() and stars.exists()):
            raise SystemExit(f"Siril stage did not produce {starless.name} "
                             f"and {stars.name}")

    print("\n[6/6] minimal finish: one tone curve + soft stars + one level")
    final = out / f"{a.label}_minimal.jpg"
    r = run([sys.executable, str(PRESETS / "minimal_finish.py"),
             str(starless), str(stars), str(final),
             "--black", str(a.tone_black),
             "--midtone", str(a.tone_midtone),
             "--star-blur", str(a.star_blur),
             "--star-scale", str(a.star_scale),
             "--sky-target", str(a.sky_target)])
    print(r.stdout.strip())
    print(f"\n✓ done in {(time.time() - t0) / 60:.1f} min → {final}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
