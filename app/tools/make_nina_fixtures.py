#!/usr/bin/env python3
"""Make a tiny synthetic NINA night for the NINA importer and its self-test.

    python tools/make_nina_fixtures.py OUT_DIR

The output folder is the only argument.  It is filled with 64 x 36 RGGB FITS
files carrying the headers the importer is allowed to read, in the folder
shape NINA's $$IMAGETYPE$$ token produces.  The files are deliberately small:
the point is the ingest rules (classification, calibration folders, duplicate
handling, privacy), not the pictures.

Coverage:
  * lights for two targets (one with IMAGETYP missing, one filed under DARK
    but labelled LIGHT, so "the header wins" can be tested);
  * darks at two temperatures, flats, bias and one SNAPSHOT;
  * a blank-filter NINA name (the double underscore a blank $$FILTER$$ makes);
  * both ROWORDER values;
  * fake SITELAT / SITELONG / SITEELEV / OBSERVER cards, so the self-test can
    prove the importer never reads them out.

This tool writes those site cards on purpose.  It never prints their values.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

# The sentinels the self-test searches for in every printout and side file.
# Distinct enough that a coincidental match is not plausible.
SITE_LAT = 47.6205
SITE_LON = -122.3493
SITE_ELEV = 1234.5
OBSERVER = "Site Sentinel"

BAYER = "RGGB"
SIZE = (64, 36)          # NAXIS1 x NAXIS2, a tiny IMX585-shaped frame


def _pattern() -> np.ndarray:
    """A deterministic RGGB mosaic with a little structure in each channel."""
    h, w = SIZE[1], SIZE[0]
    yy, xx = np.indices((h, w))
    r = 900 + (xx * 7 + yy * 3) % 500
    g = 1100 + (xx * 5 + yy * 11) % 700
    b = 700 + (xx * 3 + yy * 7) % 400
    d = np.zeros((h, w), np.uint16)
    d[0::2, 0::2] = r[0::2, 0::2]
    d[0::2, 1::2] = g[0::2, 1::2]
    d[1::2, 0::2] = g[1::2, 0::2]
    d[1::2, 1::2] = b[1::2, 1::2]
    return d


def _write(root: Path, rel: str, *, imagetyp: str | None, exp: float,
           temp: float, roworder: str, filt: str = "IRCUT",
           obj: str = "", gain: int = 252, offset: int = 30, binning: int = 1,
           date_obs: str = "2026-12-05T22:00:00") -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    data = _pattern()
    if roworder == "BOTTOM-UP":
        data = np.flipud(data)                # a bottom-up writer stores it reversed
    hdu = fits.PrimaryHDU(data)
    h = hdu.header
    if imagetyp is not None:
        h["IMAGETYP"] = imagetyp
    h["EXPTIME"] = float(exp)
    h["EXPOSURE"] = float(exp)
    h["DATE-OBS"] = date_obs
    h["XBINNING"] = int(binning)
    h["YBINNING"] = int(binning)
    h["GAIN"] = int(gain)
    h["OFFSET"] = int(offset)
    h["CCD-TEMP"] = float(temp) - 0.2
    h["SET-TEMP"] = float(temp)
    h["FILTER"] = filt
    h["OBJECT"] = obj
    h["RA"] = 10.6847 if obj == "M 31" else 20.7972
    h["DEC"] = 41.269 if obj == "M 31" else 44.328
    h["FOCALLEN"] = 3048
    h["XPIXSZ"] = 2.9
    h["BAYERPAT"] = BAYER
    h["ROWORDER"] = roworder
    # Privacy tripwires.  The importer must never read these out.
    h["SITELAT"] = SITE_LAT
    h["SITELONG"] = SITE_LON
    h["SITEELEV"] = SITE_ELEV
    h["OBSERVER"] = OBSERVER
    hdu.writeto(p, overwrite=True)
    return p


def make(out_dir: Path) -> list[Path]:
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    made: list[Path] = []

    # Six lights.  Names follow the pattern recommended to Dad:
    #   TARGET\DATEMINUS12\IMAGETYPE\TARGET_EXPOSUREs_GAINg_TEMPC_FRAMENR.fit
    made.append(_write(
        root, r"M 31\2026-12-05\LIGHT\M 31_2026-12-05_LIGHT_M 31_10.00s_252g_-10.0C_0001.fit",
        imagetyp="LIGHT", exp=10.0, temp=-10.0, roworder="TOP-DOWN", obj="M 31"))
    made.append(_write(
        root, r"M 31\2026-12-05\LIGHT\M 31_2026-12-05_LIGHT_M 31_10.00s_252g_-10.0C_0002.fit",
        imagetyp="LIGHT", exp=10.0, temp=-10.0, roworder="BOTTOM-UP", obj="M 31"))
    made.append(_write(
        root, r"M 31\2026-12-05\LIGHT\M 31_2026-12-05_LIGHT_M 31_15.00s_252g_-10.0C_0003.fit",
        imagetyp="LIGHT", exp=15.0, temp=-10.0, roworder="TOP-DOWN", obj="M 31"))
    # Header wins: this one sits under DARK but says LIGHT.
    made.append(_write(
        root, r"M 31\2026-12-05\DARK\M 31_2026-12-05_LIGHT_M 31_15.00s_252g_-10.0C_0004.fit",
        imagetyp="LIGHT", exp=15.0, temp=-10.0, roworder="TOP-DOWN", obj="M 31"))
    # Path fallback: no IMAGETYP at all, under the realistic NINA Target\Date\LIGHT
    # path.  OBJECT is blank too, so the target must come from the top folder.
    made.append(_write(
        root, r"NGC 7000\2026-12-05\LIGHT\NGC 7000_2026-12-05_LIGHT_NGC 7000_10.00s_252g_-10.0C_0001.fit",
        imagetyp=None, exp=10.0, temp=-10.0, roworder="TOP-DOWN", obj=""))
    made.append(_write(
        root, r"NGC 7000\2026-12-05\LIGHT\NGC 7000_2026-12-05_LIGHT_NGC 7000_20.00s_252g_-10.0C_0002.fit",
        imagetyp="LIGHT", exp=20.0, temp=-10.0, roworder="BOTTOM-UP", obj=""))

    # Three darks at two set temperatures.
    made.append(_write(
        root, r"DARK\DARK_2026-12-05_DARK_10.00s_252g_-10.0C_0001.fit",
        imagetyp="DARK", exp=10.0, temp=-10.0, roworder="TOP-DOWN", obj=""))
    made.append(_write(
        root, r"DARK\DARK_2026-12-05_DARK_10.00s_252g_-10.0C_0002.fit",
        imagetyp="DARK", exp=10.0, temp=-10.0, roworder="BOTTOM-UP", obj=""))
    made.append(_write(
        root, r"DARK\DARK_2026-12-05_DARK_10.00s_252g_-5.0C_0003.fit",
        imagetyp="DARK", exp=10.0, temp=-5.0, roworder="TOP-DOWN", obj=""))

    # Two flats, the second with a blank filter and the malformed double underscore.
    made.append(_write(
        root, r"FLAT\FLAT_2026-12-05_FLAT_1.50s_252g_-10.0C_IRCUT_0001.fit",
        imagetyp="FLAT", exp=1.5, temp=-10.0, roworder="TOP-DOWN", filt="IRCUT", obj=""))
    made.append(_write(
        root, r"FLAT\FLAT_2026-12-05_FLAT_1.50s_252g_-10.0C__0002.fit",
        imagetyp="FLAT", exp=1.5, temp=-10.0, roworder="BOTTOM-UP", filt="", obj=""))

    # Two bias frames.
    made.append(_write(
        root, r"BIAS\BIAS_2026-12-05_BIAS_0.00s_252g_-10.0C_0001.fit",
        imagetyp="BIAS", exp=0.0, temp=-10.0, roworder="TOP-DOWN", obj=""))
    made.append(_write(
        root, r"BIAS\BIAS_2026-12-05_BIAS_0.00s_252g_-10.0C_0002.fit",
        imagetyp="BIAS", exp=0.0, temp=-10.0, roworder="BOTTOM-UP", obj=""))

    # One snapshot: not science, but it must still be classified and counted.
    made.append(_write(
        root, r"SNAPSHOT\SNAPSHOT_2026-12-05_SNAPSHOT_5.00s_252g_-10.0C_0001.fit",
        imagetyp="SNAPSHOT", exp=5.0, temp=-10.0, roworder="TOP-DOWN", obj=""))

    return made


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Write tiny synthetic NINA-style FITS fixtures.")
    ap.add_argument("out_dir", type=Path, help="folder to fill with fixtures")
    a = ap.parse_args(argv)
    made = make(a.out_dir)
    kinds: dict[str, int] = {}
    for p in made:
        # Count the top-level NINA folder, not by reading the headers back.
        top = p.relative_to(a.out_dir).parts[0]
        kinds[top] = kinds.get(top, 0) + 1
    print(f"wrote {len(made)} synthetic NINA FITS in {a.out_dir}")
    print("  " + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
