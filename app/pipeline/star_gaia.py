"""Star colour from Gaia -- node `star_gaia` (recipe-book row 19b), the milestones' Gaia small-star step in the chain.

Owner 2026-12-10, ASIP 3 feedback: "the stars are not GAIA color normalized" (IC 434, M 8, M 27, M 42: "likely with all
of these"). Every dual-band and cluster milestone ran experiments/m31_colour/gaia_star_colour.py on the FINISHED picture
(dualband_queue.stars). This node runs that same script, at the same place (after the final denoise and the dual-band
boost), on the same inputs:
  * the background-extracted linear master and its StarNet starless (dualband_boost.linear_layers, in the same
    `work/dualband` folder the boost uses, so StarNet runs once when both are on);
  * a plate solve of the finished picture (ASTAP), else of the linear star layer, else the master's own solve
    (owner rule: solve the raw, not the conditioned).
Catalogue: Siril's local Gaia DR3 photometric catalogue (~/.local/share/siril/gaia_photometric.dat), offline.
The script's own rules stay intact: only small catalogued stars take their Gaia colour; big stars and their glows
keep the render's pixels; uncatalogued (fainter) stars go neutral; the brightest cores meet the star-colour cap.
Never loses the finished picture: any failure leaves it untouched and says why.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments" / "m31_colour"          # the milestone tools (reproduce the pins bit-identically)
CAT = Path.home() / ".local" / "share" / "siril" / "gaia_photometric.dat"
CMAX = 6.5                                         # the owner's star rule (--star-chroma-max 6.5, Lab C on the JPEG)


def _radec(ra, dec) -> tuple[float, float]:
    """RA in hours and Dec in degrees from the chain's --ra/--dec ('hh:mm:ss' / 'dd:mm:ss', or degrees)."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    c = (SkyCoord(str(ra), str(dec), unit=(u.hourangle, u.deg)) if ":" in str(ra)
         else SkyCoord(float(ra) * u.deg, float(dec) * u.deg))
    return float(c.ra.hour), float(c.dec.deg)


def _solve_own_stack(dwork: Path, tid: str, ra_h: float, dec_d: float, sd: Path) -> Path | None:
    """Plate-solve THIS render's own linear stack (dwork/m.fits: the picture's geometry) and return a solved copy for
    solve_stars.master_wcs. Owner 2026-12-13: "It also looks like NGC2244 didn't get gaia step." ASTAP refused NGC 2244's
    finished picture (and M 35 / M 39 / M 46 / NGC 752's) and the star layer, and the production master was restacked
    on another pin, but the linear stack solves at once (solve-raw-not-conditioned). The field height comes from the
    subs' optics (FOCALLEN, XPIXSZ), so another scope works too."""
    import numpy as np
    from astropy.io import fits
    sys.path.insert(0, str(EXP))
    import solve_compare as SC
    m = dwork / "m.fits"
    if not m.exists():
        return None
    data = np.asarray(fits.getdata(m), np.float32)
    lum = data.mean(axis=0) if data.ndim == 3 else data
    fov = "0"
    try:
        sub = next(iter(sorted((ROOT / "siril" / tid / "subs").glob("*.fit*"))), None)
        h = fits.getheader(sub) if sub else {}
        if h.get("FOCALLEN") and h.get("XPIXSZ"):
            scale = 206.265 * float(h["XPIXSZ"]) * float(h.get("XBINNING") or 1) / float(h["FOCALLEN"])   # "/px
            fov = f"{lum.shape[0] * scale / 3600:.3f}"
    except Exception:                                        # noqa: BLE001 -- ASTAP guesses the scale then
        pass
    lo, hi = np.percentile(lum, 1), np.percentile(lum, 99.95)
    f = sd / "own_stack.fits"
    fits.writeto(f, (np.clip((lum - lo) / max(hi - lo, 1e-9), 0, 1) * 65535).astype(np.uint16), overwrite=True)
    subprocess.run([SC.ASTAP, "-f", str(f), "-ra", f"{ra_h}", "-spd", f"{dec_d + 90}", "-r", "30", "-z", "0",
                    "-fov", fov, "-wcs"], capture_output=True, text=True, timeout=600)
    w = f.with_suffix(".wcs")
    if not w.exists():
        print("  own linear stack: ASTAP did not solve")
        return None
    raw = w.read_bytes()
    hw = fits.Header.fromfile(str(w), sep="\n", endcard=False, padding=False) if raw[:6] != b"SIMPLE" or b"\n" in raw[:2880] else fits.getheader(w)
    out = sd / "own_stack_solved.fits"
    hdr = fits.Header()
    for k in hw:
        if k[:5] in ("CTYPE", "CRPIX", "CRVAL", "CDELT", "CUNIT", "CROTA") or k[:2] in ("CD", "PC") or k in ("EQUINOX", "RADESYS"):
            hdr[k] = hw[k]
    fits.writeto(out, lum, hdr, overwrite=True)
    print(f"  own linear stack: solved, {abs(float(hw.get('CDELT1', hw.get('CD1_1', 0)))) * 3600:.2f}\"/px")
    return out


def knot_layer(bgext: Path, tid: str, work: Path | None = None) -> Path | None:
    """The Filter conditioner's HC layer for this render, only when its knot gate (star_mask "ew") made it: those knots
    keep the render's colour here (owner 2026-12-13). The conditioner owns the lookup (filter_conditioner.knot_layer_for)."""
    if str(ROOT / "pipeline") not in sys.path:
        sys.path.insert(0, str(ROOT / "pipeline"))
    import filter_conditioner as FCO
    return FCO.knot_layer_for(bgext, tid, work=work)


# a photo's own under-star fill when the Gaia node's setting is "auto" (owner 2026-12-13 on M 31: "Do Gaia with ground
# fill I think that is what fixes it" -- the Telea inpaint drew a streak between two close stars -- then, on the render:
# "Ground fill adds a tiny edge in there but that is fine.")
INPAINT_BY_TARGET = {"m31": "fill"}
# a photo's own ground under stars when the node's setting is not pinned (owner 2026-12-14, all three CONFIRMED): the whole-
# footprint fill drew the edges he outlined on NGC 6871 and grey hard-edged patches on M 39 and on NGC 2158 in M 35
GROUND_S_BY_TARGET = {"ngc6871": "0.5", "m39": "0.5", "m35": "0.5"}


def apply(final_jpg: Path, bgext: Path, work: Path, ra, dec, tid: str, cmax: float = CMAX,
          log=print) -> tuple[bool, str]:
    """Re-colour FINAL_JPG's small stars from Gaia in place. Returns (ran, what happened)."""
    final_jpg, bgext, work = Path(final_jpg), Path(bgext), Path(work)
    if not CAT.exists():
        return False, "no offline Gaia catalogue (Siril's gaia_photometric.dat): stars left as rendered"
    for p in (str(EXP), str(ROOT / "pipeline" / "presets")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import dualband_boost as DBB
    import solve_compare as SC
    import solve_stars as SS
    dwork = (work / "dualband").resolve()
    DBB.linear_layers(bgext, dwork)
    if not (dwork / "starless_bg.fits").exists():
        return False, "StarNet made no starless linear layer: stars left as rendered"
    if not (dwork / "m.fits").exists():               # this stack's geometry, for the master-solve fallback
        try:
            os.link(dwork / "bg.fits", dwork / "m.fits")
        except OSError:
            shutil.copy2(dwork / "bg.fits", dwork / "m.fits")
    sd = (work / "gaia_solve").resolve()
    sd.mkdir(parents=True, exist_ok=True)
    ra_h, dec_d = _radec(ra, dec)
    src = "the finished picture"
    if SC.solve(SC.read(final_jpg), "img0", ra_h, dec_d, sd) is None:
        src = "the linear star layer"
        if SS.solve_star_layer(dwork, final_jpg, ra_h, dec_d, sd) is None:
            src = "this render's own linear stack"
            own = _solve_own_stack(dwork, tid, ra_h, dec_d, sd)
            if own is None or SS.master_wcs(dwork, final_jpg, own, sd) is None:
                src = "the master's own plate solve"
                prod = ROOT / "siril" / tid / "output" / f"{tid}_master.fits"
                if not prod.exists() or SS.master_wcs(dwork, final_jpg, prod, sd) is None:
                    return False, "no plate solve (picture, star layer, own stack, master): stars left as rendered"
    out = work / (final_jpg.stem + "_gaia" + (final_jpg.suffix or ".jpg"))     # PNG in, PNG out (owner 2026-12-11)
    keep = knot_layer(bgext, tid, work)
    # the node's Under-star fill setting (owner 12-13: "It can be a setting in the GAIA node"); a caller's GS_INPAINT
    # (the pin_streak_fix test) still wins
    import filter_split as FS
    inpaint = os.environ.get("GS_INPAINT") or FS.setting("star_gaia", "inpaint", "auto")
    if inpaint not in ("telea", "fill"):
        inpaint = INPAINT_BY_TARGET.get(tid, "telea")
    print(f"  Gaia under-star fill: {inpaint}", flush=True)
    # owner 2026-12-13 ("tune that node very carefully so it doesn't do that to ... the area around the stars"): the
    # node's Ground under stars setting -- rebuild the footprint's ground only where the star's own light reaches this
    # screen intensity (0 = the whole footprint, ASIP 3 as locked); a caller's GS_GROUND_S wins
    ground_s = os.environ.get("GS_GROUND_S") or FS.setting("star_gaia", "ground_s", GROUND_S_BY_TARGET.get(tid, "0"))
    try:
        ground_s = f"{max(float(ground_s), 0.0):g}"
    except ValueError:
        ground_s = "0"
    print(f"  Gaia ground under stars: {'whole footprint' if ground_s == '0' else 'kept below star light ' + ground_s}", flush=True)
    # owner 2026-12-17: "it should be simply changing the color of the star" -- the node's What it changes setting
    mode = os.environ.get("GS_MODE") or FS.setting("star_gaia", "mode", "colour")
    mode = mode if mode in ("colour", "rebuild") else "colour"
    print(f"  Gaia changes: {'the colour only (every pixel keeps its light)' if mode == 'colour' else 'rebuild (under-star fill, ground, halos)'}", flush=True)
    r = subprocess.run([sys.executable, str(EXP / "gaia_star_colour.py"), str(dwork), str(final_jpg),
                        str(sd / "img0.wcs"), str(out), "--cmax", f"{cmax:g}"] + (["--keep", str(keep)] if keep else []),
                       capture_output=True, text=True, timeout=7200,
                       env={**os.environ, "GS_INPAINT": inpaint, "GS_GROUND_S": ground_s, "GS_MODE": mode})
    for ln in r.stdout.splitlines():
        if any(k in ln for k in ("Gaia stars", "big stars", "strength", "solve check", "go neutral", "knot layer",
                                 "light kept", "colour only")):
            log("  " + ln.strip())
    if r.returncode != 0 or not out.exists():
        # 12-17 (IC 434): the last 300 characters were the traceback's carets and astropy's frame, never OUR line
        err = r.stderr.strip().splitlines()
        ours = [ln.strip() for ln in err if ln.strip().startswith('File "') and "m31_colour" in ln]
        return False, (f"Gaia step failed (stars left as rendered): {(ours[-1] + ' -> ') if ours else ''}"
                       f"{err[-1].strip() if err else 'no error text'}")
    shutil.copy2(out, final_jpg)
    if mode == "colour":
        return True, f"small stars take their Gaia DR3 colour, light unchanged (plate solve: {src}; core cap {cmax:g})"
    return True, f"small stars take their Gaia DR3 colour (plate solve: {src}; core cap {cmax:g}; under-star fill {inpaint}; ground {ground_s})"
