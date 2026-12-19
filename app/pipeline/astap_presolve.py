#!/usr/bin/env python3
"""Plate-solve a FITS with ASTAP *before* Siril is asked to, so Siril can't fail.

WHY THIS EXISTS
---------------
Every online catalogue Siril offers `platesolve` — tycho2, nomad, gaia, ppmxl,
brightstars, apass — routes through `tapvizier.u-strasbg.fr`.  On 2026-09-04
that host answered **HTTP 403** to all of them.  Siril reports "the catalogue
server is unavailable", then "Plate solving failed", and the conditioning chain
dies with `Siril part A produced no <label>_pcc.fits`.

That reads exactly like a dead target or a bad frame, and it is neither: the
M 8 query that succeeded on 09-01 returned 403 from its own cached URL.  The
recovery was manual, mid-run, and had to be done twice per target — solve the
bgext master and the stack master by hand, then re-enter the chain by importing
`condition()`/`ship()` rather than re-running the pipeline, because `stack()`
has no reuse guard and would rebuild the master and throw the header away.

ASTAP needs no network.  It reads the local D50 database, and Siril documents
that `platesolve` on an already-solved image is a no-op — "if the image has
already been plate solved nothing will be done".  So solving first turns a
hard, network-dependent failure into a step that cannot fail that way at all.

This runs whether or not VizieR is up, deliberately.  TAP answered 200 again on
2026-09-05; the point is that nothing downstream now depends on which day it is.

WHAT IT WILL NOT DO
-------------------
It never raises on failure.  If ASTAP cannot solve the frame — a genuinely
starless field, a wide mosaic D50 refuses ("Large FOV, use G05 database!") —
it says so and returns False, and Siril's own `platesolve` still runs as it
always did.  Making the pre-solve fatal would trade a network outage for a new
single point of failure, which is the opposite of the point.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))   # config, solve_missing
try:
    from config import ASTAP                                   # noqa: E402
except Exception:                                              # pragma: no cover
    import shutil
    ASTAP = shutil.which("astap_cli") or shutil.which("astap") or "astap_cli"

# Search radius in degrees around the hint. 15 is what the manual recovery on
# 2026-09-04 used and it solved every frame tried.
SEARCH_RADIUS_DEG = 15


def _sexagesimal(value: str | float, *, hours: bool) -> float:
    """`18:03:41` -> 18.0614, `-24:22:49` -> -24.380.  Plain numbers pass through.

    Siril's `platesolve` takes sexagesimal and that is what the pipeline's
    TARGETS table stores, so accept it in the same shape rather than making
    every caller convert.
    """
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    if ":" not in s:
        return float(s)
    sign = -1.0 if s.lstrip().startswith("-") else 1.0
    parts = [float(p) for p in s.lstrip("+-").split(":")]
    parts += [0.0] * (3 - len(parts))
    return sign * (parts[0] + parts[1] / 60.0 + parts[2] / 3600.0)


def has_wcs(path: Path) -> bool:
    """True if the file already carries a usable plate solution.

    Checks CRVAL *and* a CD/CDELT scale.  A frame can carry CRVAL alone from
    the mount's pointing hint, which is not a solve, and treating that as one
    is how a frame ends up drawn on the dome through geometry nobody measured.
    """
    try:
        from astropy.io import fits
        h = fits.getheader(str(path))
    except Exception:
        return False
    if "CRVAL1" not in h or "CRVAL2" not in h:
        return False
    scale = any(k in h for k in ("CD1_1", "CDELT1", "PC1_1"))
    return bool(scale)


def presolve(path: str | Path, ra, dec, *, radius: int = SEARCH_RADIUS_DEG,
             force: bool = False, quiet: bool = False) -> bool:
    """ASTAP-solve `path` in place.  Returns True if it now carries a WCS.

    `ra` in hours, `dec` in degrees — sexagesimal strings accepted.
    Idempotent: an already-solved frame is left alone unless `force`.
    """
    path = Path(path)
    def say(msg: str) -> None:
        if not quiet:
            print(msg)

    if not path.exists():
        say(f"    ASTAP pre-solve: no such file {path}")
        return False
    if not force and has_wcs(path):
        say(f"    ASTAP pre-solve: {path.name} already solved — skipping")
        return True

    ra_h = _sexagesimal(ra, hours=True)
    dec_d = _sexagesimal(dec, hours=False)
    cmd = [str(ASTAP), "-f", str(path.resolve()),
           "-ra", f"{ra_h:.6f}",
           "-spd", f"{90.0 + dec_d:.6f}",     # ASTAP wants south polar distance
           "-r", str(radius),
           "-fov", "0",                       # read the scale from the header
           "-update"]                         # write the WCS back into the file
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=600)
    except FileNotFoundError:
        say(f"    ASTAP pre-solve: {ASTAP} not found — leaving it to Siril")
        return False
    except subprocess.TimeoutExpired:
        say(f"    ASTAP pre-solve: timed out on {path.name} "
            f"— leaving it to Siril")
        return False

    # Verify by reading the header back, not by trusting the exit code. ASTAP
    # returns 0 on some no-solution paths, and the whole reason this file
    # exists is a step that reported success while producing nothing.
    ok = has_wcs(path)
    if ok:
        say(f"    ASTAP pre-solve: {path.name} solved "
            f"(Siril's platesolve is now a no-op)")
    else:
        tail = (r.stdout or r.stderr or "").strip().splitlines()
        hint = tail[-1] if tail else f"rc={r.returncode}"
        say(f"    ASTAP pre-solve: could not solve {path.name} ({hint}) "
            f"— leaving it to Siril")
    return ok


def presolve_from_raw(target: str | Path, raw: str | Path, ra, dec, *, say=print) -> bool:
    """Give `target` the plate solution of the RAW stack it was made from (memory: solve the raw, not the
    conditioned -- processing never moves the geometry, but it can defeat the solver; 2026-12-11 the fresh M 42
    master solved in 0.4 s while its GraXpert-denoised linear frame refused).

    The raw master is solved on a COPY (the cache master is never written).  The solution is carried over only
    when the two frames are the same grid up to one uniform scale (the 2x pass), and a star-field phase
    correlation confirms they line up (shift < 1 px of the raw grid).  CRPIX names pixel centres (1-based), so a
    scale s maps it as (CRPIX - 0.5) * s + 0.5; the CD matrix divides by s.  SIP terms are kept only at s == 1."""
    import shutil
    import numpy as np
    import cv2
    from astropy.io import fits
    target, raw = Path(target), Path(raw)
    if not raw.exists() or not target.exists():
        say(f"    raw-master solve: missing {'raw master' if not raw.exists() else 'target'}; nothing carried over")
        return False
    tmp = target.with_name(f"_wcs_from_{raw.stem}.fits")
    shutil.copy2(raw, tmp)
    try:
        if not presolve(tmp, ra, dec, force=True, quiet=True):
            say(f"    raw-master solve: ASTAP could not solve {raw.name} either")
            return False
        hr = fits.getheader(str(tmp))
        lum = lambda d: np.nan_to_num(d.mean(0) if d.ndim == 3 else d).astype(np.float32)
        R, T = lum(fits.getdata(str(tmp))), lum(fits.getdata(str(target)))
        s = T.shape[1] / R.shape[1]
        if abs(T.shape[0] / R.shape[0] - s) > 0.01 * s:
            say(f"    raw-master solve: grids differ ({R.shape} vs {T.shape}); nothing carried over")
            return False
        Ts = cv2.resize(T, (R.shape[1], R.shape[0]), interpolation=cv2.INTER_AREA) if s != 1 else T
        hp = lambda a: (lambda q: np.clip(q - cv2.GaussianBlur(q, (0, 0), 4), 0, None))(
            cv2.resize(a, (a.shape[1] // 2, a.shape[0] // 2), interpolation=cv2.INTER_AREA))
        A_, B_ = hp(R), hp(Ts)
        A_, B_ = [np.clip(x, 0, np.percentile(x, 99.9)) for x in (A_, B_)]
        win = cv2.createHanningWindow(A_.shape[::-1], cv2.CV_32F)
        (dx, dy), resp = cv2.phaseCorrelate(A_, B_, win)
        (sx, sy), _ = cv2.phaseCorrelate(A_, A_, win)    # the estimator's own offset (measured 0.5 px in y on itself)
        shift = 2 * float(np.hypot(dx - sx, dy - sy))
        if shift >= 1.0 or resp < 0.2:
            say(f"    raw-master solve: frames do not line up (shift {shift:.2f} px, match {resp:.2f}); nothing carried over")
            return False
        with fits.open(str(target), mode="update") as hd:
            h = hd[0].header
            for k in list(h.keys()):
                if k.startswith(("CTYPE", "CRVAL", "CRPIX", "CD1_", "CD2_", "CDELT", "CROTA", "PC1_", "PC2_",
                                 "A_", "B_", "AP_", "BP_")) or k in ("A_ORDER", "B_ORDER", "EQUINOX", "PLTSOLVD"):
                    del h[k]
            for k in hr.keys():
                if k.startswith(("CTYPE", "CRVAL", "CUNIT")) or k in ("EQUINOX", "RADESYS"):
                    h[k] = hr[k]
                elif k.startswith("CRPIX"):
                    h[k] = (float(hr[k]) - 0.5) * s + 0.5
                elif k.startswith(("CD1_", "CD2_", "CDELT")):
                    h[k] = float(hr[k]) / s
                elif k.startswith(("CROTA", "PC1_", "PC2_")):
                    h[k] = hr[k]
                elif s == 1 and (k.startswith(("A_", "B_", "AP_", "BP_")) or k in ("A_ORDER", "B_ORDER")):
                    h[k] = hr[k]
            h["PLTSOLVD"] = (True, "ASTAP solve of the raw master, carried over")
            h["HISTORY"] = f"WCS from the ASTAP solve of {raw.name} (scale {s:g}, check shift {shift:.2f} px)"
        ok = has_wcs(target)
        say(f"    raw-master solve: {raw.name} solved; WCS carried onto {target.name} "
            f"(scale {s:g}, star check {shift:.2f} px, match {resp:.2f})" if ok else
            f"    raw-master solve: WCS write failed on {target.name}")
        return ok
    finally:
        for f in (tmp, tmp.with_suffix(".ini"), tmp.with_suffix(".wcs")):
            try:
                f.unlink()
            except OSError:
                pass


def main() -> int:
    import argparse
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("fits", nargs="+", help="FITS file(s) to solve in place")
    p.add_argument("--ra", required=True, help="hours, or HH:MM:SS")
    p.add_argument("--dec", required=True, help="degrees, or +DD:MM:SS")
    p.add_argument("--radius", type=int, default=SEARCH_RADIUS_DEG)
    p.add_argument("--force", action="store_true",
                   help="re-solve even if the file already carries a WCS")
    a = p.parse_args()
    bad = 0
    for f in a.fits:
        if not presolve(f, a.ra, a.dec, radius=a.radius, force=a.force):
            bad += 1
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
