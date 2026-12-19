#!/usr/bin/env python3
"""Auto DBE a THIN target's Seestar stack before it ships.

Why this exists
---------------
A thin target (under ~30 subs) normally ships as the Seestar's own stacked
JPG, untouched. That is fine on a clear night. It is not fine on a cloudy
one: cloud scatters ground light back into the frame as a large, smooth,
strongly coloured gradient, and the sky dome cannot absorb that.

`flatten_for_dome` subtracts a LUMINANCE surface from all three channels
equally, so a colour gradient survives flattening — the same mechanism that
put red patches on the sphere when four frames shipped without SPCC. A
clouded frame lands on the dome as a bright, tinted blob against its
neighbours.

So the two things that make a frame fit the dome are done here, on the
LINEAR master rather than on the already-stretched JPG:

  1. **Auto DBE** — GraXpert AI background extraction, the same
     `graxpert_bgext()` the deep chain uses at stage 4. Never a separate
     DBE step; this repo has exactly one background extractor.
  2. **SPCC** — colour calibration, then `autostretch -linked`, which
     preserves channel ratios by design and would otherwise preserve the
     whole light-pollution cast along with them.

Run on the linear .fit, not the .jpg: background extraction models an
additive sky, and a JPG has already had a non-linear tone curve applied,
so the model no longer describes the thing it is fitting.

Usage:
    python pipeline/thin_autodbe.py "seestar_stash/Kaus Borealis"
    python pipeline/thin_autodbe.py "seestar_stash/M 22" --out "photos/M 22_2026-08-23.jpg"
    python pipeline/thin_autodbe.py <dir> --dry-run
"""
from __future__ import annotations
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))   # config, solve_missing
from config import SIRIL_CLI, GRAXPERT, GRAXPERT_GPU        # noqa: E402

# Matched to stack_preview.py deliberately — these frames sit beside its
# output in photos/ and on the dome, and a different background target would
# read as "brighter for no reason" on the card.
SHADOW_CLIP_MAD = -2.8
TARGET_BACKGROUND = 0.15
JPG_QUALITY = 95
FOCAL_MM = 160
PIXEL_UM = 2.9
import osc_sensor as _osc   # SPCC sensor read from the data (12-07; was "Sony IMX662", the plain S30's)

# Paths are QUOTED. Target names here come from the Seestar's own folders
# and routinely contain spaces ("Kaus Borealis", "M 22"), and siril's script
# parser splits an unquoted argument on whitespace — it then reports rc=0
# having loaded nothing, so the failure is silent apart from a missing file.
# stack_preview.py never hit this because its paths are siril/<id>/... .
SSF = """requires 1.4.0
setext fits
load "{master}"
platesolve {ra} {dec} -focal={focal} -pixelsize={pix}
spcc_list oscsensor
spcc_list oscfilter
spcc "-oscsensor={sensor}" "-oscfilter={filt}"
autostretch -linked {mad} {bg}
savejpg "{out}" {q}
close
"""


def sexagesimal(ra_deg: float, dec_deg: float) -> tuple[str, str]:
    h = ra_deg / 15.0
    ra = f"{int(h):02d}:{int(h % 1 * 60):02d}:{((h % 1 * 60) % 1) * 60:04.1f}"
    d = abs(dec_deg)
    sign = "+" if dec_deg >= 0 else "-"
    dec = f"{sign}{int(d):02d}:{int(d % 1 * 60):02d}:{((d % 1 * 60) % 1) * 60:04.1f}"
    return ra, dec


def deepest_stack(folder: Path) -> Path:
    """The Seestar writes Stacked_<N>_... — take the largest N."""
    cands = [p for p in folder.glob("Stacked_*.fit") if "_thn" not in p.name]
    if not cands:
        raise SystemExit(f"no Stacked_*.fit in {folder}")
    return max(cands, key=lambda p: int(p.name.split("_")[1]))


def header_info(master: Path) -> tuple[float, float, str]:
    from astropy.io import fits
    h = fits.getheader(str(master))
    filt = str(h.get("FILTER", "")).upper()
    return (float(h["RA"]), float(h["DEC"]),
            "ZWO Seestar LP" if "LP" in filt else "UV/IR Block")


def autodbe(master: Path, out_fits: Path) -> None:
    """GraXpert AI background extraction — this repo's only 'Auto DBE'."""
    out_fits.unlink(missing_ok=True)          # freshness, not existence

    def _go(gpu: bool) -> None:
        cmd = [str(GRAXPERT), str(master.resolve()), "-cli",
               "-cmd", "background-extraction",
               "-gpu", "true" if gpu else "false",
               "-output", str(out_fits.resolve().with_suffix(""))]
        r = subprocess.run(cmd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=1800)
        if r.returncode != 0:
            raise RuntimeError(f"GraXpert rc={r.returncode}\n{r.stdout[-1500:]}")

    if GRAXPERT_GPU:
        try:
            _go(True)
        except Exception as e:                                # noqa: BLE001
            print(f"    ! GPU run failed ({e}); retrying on CPU")
        if not out_fits.exists():
            print("    ! GPU produced no output; retrying on CPU")
            _go(False)
    else:
        _go(False)
    if not out_fits.exists():
        raise RuntimeError(f"GraXpert produced no {out_fits.name}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path, help="seestar_stash/<Target>")
    ap.add_argument("--stack", type=Path, default=None,
                    help="a specific Stacked_*.fit to use. Required when a "
                         "folder holds several POINTINGS rather than one "
                         "accumulating run — the Seestar reuses a folder name "
                         "across unrelated slews, and picking the deepest "
                         "would silently process one pointing twice.")
    ap.add_argument("--out", type=Path, default=None,
                    help="destination jpg (default: alongside the master)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    master = a.stack if a.stack else deepest_stack(a.folder)
    if a.stack and a.stack.suffix.lower() == ".jpg":
        master = a.stack.with_suffix(".fit")   # DBE runs on the LINEAR file
    if not master.exists():
        raise SystemExit(f"no such stack: {master}")
    ra_deg, dec_deg, filt = header_info(master)
    ra, dec = sexagesimal(ra_deg, dec_deg)
    nsubs = int(master.name.split("_")[1])
    print(f"{a.folder.name}: {master.name}  ({nsubs} subs, {filt}, {ra} {dec})")
    if a.dry_run:
        print("  (dry run)")
        return 0

    work = a.folder / "_autodbe"
    work.mkdir(exist_ok=True)
    dbe = work / f"{master.stem}_bgext.fits"
    print("  → Auto DBE (GraXpert background extraction)")
    autodbe(master, dbe)

    out = a.out or (work / f"{master.stem}_autodbe.jpg")
    out.parent.mkdir(parents=True, exist_ok=True)
    ssf = work / "export.ssf"
    ssf.write_text(SSF.format(master=dbe.resolve(), ra=ra, dec=dec,
                              focal=FOCAL_MM, pix=PIXEL_UM, sensor=_osc.for_frame(master, master.parent.parent / "subs")[0],
                              filt=filt, mad=SHADOW_CLIP_MAD,
                              bg=TARGET_BACKGROUND,
                              out=out.resolve().with_suffix(""),
                              q=JPG_QUALITY), encoding="utf-8")
    print(f"  → SPCC ({filt}) + autostretch {SHADOW_CLIP_MAD} {TARGET_BACKGROUND}")
    # Absolute: siril-cli resolves a relative script path against its OWN
    # working directory, which is wherever the last run left it.
    r = subprocess.run([str(SIRIL_CLI), "-s", str(ssf.resolve())],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=900)
    if r.returncode != 0 or not out.exists():
        sys.stderr.write((r.stdout or "")[-2500:] + "\n")
        # Fatal, for the same reason stack_preview.py makes it fatal: an
        # uncalibrated fallback is a red frame on the dome that nothing
        # reports. A target that cannot plate-solve keeps the Seestar's JPG.
        raise SystemExit(f"siril failed for {a.folder.name} (rc={r.returncode}). "
                         f"SPCC needs a plate solve; if this field is "
                         f"unsolvable, ship the Seestar's own stack instead.")
    print(f"  wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
