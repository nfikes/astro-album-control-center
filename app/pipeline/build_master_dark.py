#!/usr/bin/env python3
"""Build a master dark from a folder of Seestar dark subs.

A master dark removes the sensor's FIXED-PATTERN noise — hot pixels, amp
glow, dark current, bias offset. That component is identical in every
frame, so stacking light frames never averages it away, and no amount of
post-processing can distinguish it from real signal. It is the one noise
term the conditioning pipeline provably cannot touch.

Design decisions:

* **Median, not sigma-clipped mean.** We want the authentic sensor
  pattern preserved. Rejection would scrub the very hot pixels we are
  trying to record.
* **No debayering.** The dark is subtracted from raw CFA data before
  demosaic, so it must keep its Bayer mosaic. `pipelines.stack()` passes
  it to Siril's `calibrate ... -cfa -debayer`, which subtracts first and
  demosaics after.
* **Contaminated frames are rejected, not trusted.** A folder labelled
  "darks" on the Seestar can contain light frames from another session
  (measured on this data: of 77 files in Unknown_sub, only 50 were real
  darks; 6 were light frames and 21 more had saturated pixels). Any frame
  whose 99.9th percentile is far above its median, or that saturates, is
  dropped.
* **Row-chunked median.** 50 x 3840 x 2160 as float32 is 1.7 GB; chunking
  keeps peak memory around 100 MB.

Usage:
  python pipeline/build_master_dark.py <folder-of-dark-subs> [--out <path>]
                                    [--exposure 10.0] [--night 2026-07-30]
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from astropy.io import fits

ROOT = Path(__file__).resolve().parent.parent
# Must match where pipelines.stack() looks. NOTE: the handoff document
# says siril/darks/ — that path is wrong, pipelines.py reads
# siril/calibration/master_dark_<exp>s.fits.
DEFAULT_OUT = ROOT / "siril" / "calibration" / "master_dark_10s.fits"


def classify(files: list[Path]) -> dict:
    """Group by (exposure, night) and judge which groups are real darks."""
    groups: dict[tuple, list] = defaultdict(list)
    for f in files:
        try:
            with fits.open(f) as h:
                hd, d = h[0].header, h[0].data
                exp = hd.get("EXPTIME", hd.get("EXPOSURE"))
                night = str(hd.get("DATE-OBS", ""))[:10]
                groups[(exp, night)].append({
                    "path": f, "median": float(np.median(d)),
                    "p999": float(np.percentile(d, 99.9)),
                    "max": float(d.max()),
                    "temp": hd.get("CCD-TEMP"), "gain": hd.get("GAIN"),
                    "bayer": hd.get("BAYERPAT"), "shape": d.shape,
                })
        except Exception as e:
            print(f"  ! unreadable {f.name}: {e}")
    return groups


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--exposure", type=float, default=None,
                    help="only use frames at this exposure")
    ap.add_argument("--night", default=None,
                    help="only use frames from this DATE-OBS day (YYYY-MM-DD)")
    ap.add_argument("--copy-subs-to", type=Path, default=None,
                    help="also archive the accepted raw subs here")
    a = ap.parse_args()

    files = sorted(a.folder.glob("*.fit")) + sorted(a.folder.glob("*.fits"))
    if not files:
        raise SystemExit(f"no .fit files in {a.folder}")
    print(f"{a.folder}: {len(files)} candidate frames\n")

    groups = classify(files)
    print(f"{'exposure':>9} {'night':>12} {'n':>4} {'median':>9} {'p99.9':>9} "
          f"{'max':>8}  verdict")
    accepted: list[dict] = []
    for (exp, night), g in sorted(groups.items(), key=lambda kv: str(kv[0])):
        med = float(np.mean([r["median"] for r in g]))
        p999 = float(np.mean([r["p999"] for r in g]))
        mx = max(r["max"] for r in g)
        ratio = p999 / max(med, 1e-6)
        # A dark has no stars: its 99.9th percentile sits just above the
        # median (only hot pixels rise), and nothing saturates.
        ok = ratio < 1.6 and mx < 60000
        if a.exposure is not None and exp != a.exposure:
            ok = False
        if a.night is not None and night != a.night:
            ok = False
        why = "DARK — accepted" if ok else (
            "saturated pixels — rejected" if mx >= 60000 else
            "light frames — rejected" if ratio >= 1.6 else "filtered out")
        print(f"{str(exp):>9} {night:>12} {len(g):>4} {med:>9.1f} {p999:>9.1f} "
              f"{mx:>8.0f}  {why}")
        if ok:
            accepted.extend(g)

    if not accepted:
        raise SystemExit("no usable dark frames found")

    shapes = {r["shape"] for r in accepted}
    if len(shapes) > 1:
        raise SystemExit(f"mixed sensor geometry among darks: {shapes}")
    shape = accepted[0]["shape"]
    temps = [r["temp"] for r in accepted if r["temp"] is not None]
    exp0 = {str(r["path"]): None for r in accepted}  # keep order stable
    print(f"\naccepted {len(accepted)} frames  shape={shape}  "
          f"bayer={accepted[0]['bayer']}  gain={accepted[0]['gain']}")
    if temps:
        print(f"CCD-TEMP across accepted darks: "
              f"{min(temps):.1f} .. {max(temps):.1f} C")

    # Row-chunked median so peak memory stays ~100 MB rather than ~1.7 GB.
    #
    # Seestar FITS store unsigned 16-bit as signed with BZERO=32768, and
    # astropy refuses to memory-map a file whose data it would have to
    # rescale. Read the RAW (unscaled) values instead and re-apply BZERO
    # afterwards: the offset is one constant added to every frame alike,
    # and median(x + c) == median(x) + c, so the stack is identical while
    # memmap keeps the footprint small.
    rows = shape[0]
    chunk = max(1, min(256, rows))
    master = np.empty(shape, dtype=np.float32)
    handles = [fits.open(r["path"], memmap=True, do_not_scale_image_data=True)
               for r in accepted]
    bzeros = {float(h[0].header.get("BZERO", 0)) for h in handles}
    if len(bzeros) > 1:
        for h in handles:
            h.close()
        raise SystemExit(f"frames disagree on BZERO: {bzeros}")
    bzero = bzeros.pop()
    try:
        for y0 in range(0, rows, chunk):
            y1 = min(y0 + chunk, rows)
            block = np.stack([h[0].data[y0:y1].astype(np.float32)
                              for h in handles])
            master[y0:y1] = np.median(block, axis=0)
            print(f"\r  median-stacking rows {y1}/{rows}", end="", flush=True)
    finally:
        for h in handles:
            h.close()
    print()
    master += bzero                      # back to true unsigned levels
    master = np.clip(master, 0, 65535)

    hdr = fits.Header()
    hdr["EXPTIME"] = float(fits.getheader(accepted[0]["path"]).get("EXPTIME", 0))
    hdr["BAYERPAT"] = accepted[0]["bayer"] or ""
    hdr["GAIN"] = accepted[0]["gain"] or 0
    hdr["NFRAMES"] = len(accepted)
    if temps:
        hdr["TEMPMIN"] = float(min(temps))
        hdr["TEMPMAX"] = float(max(temps))
    hdr["IMAGETYP"] = "Dark"
    hdr["COMMENT"] = "Median master dark, no debayer, no rejection."
    hdr["COMMENT"] = "Built by pipeline/build_master_dark.py"

    a.out.parent.mkdir(parents=True, exist_ok=True)
    fits.writeto(str(a.out), master.astype(np.uint16), hdr, overwrite=True)

    hot = float((master > np.percentile(master, 99.9)).mean()) * 100
    print(f"\nmaster dark -> {a.out}")
    print(f"  median={np.median(master):.1f}  mean={master.mean():.1f}  "
          f"max={master.max():.0f}  hot-pixel fraction={hot:.3f}%")

    if a.copy_subs_to:
        import shutil
        a.copy_subs_to.mkdir(parents=True, exist_ok=True)
        for r in accepted:
            dst = a.copy_subs_to / r["path"].name
            if not dst.exists():
                shutil.copy2(r["path"], dst)
        print(f"  archived {len(accepted)} raw dark subs -> {a.copy_subs_to}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
