"""Dual-band BOOST -- the pinned dual-band milestones folded into the chain (owner 2026-12-07: "They clearly produce better
photos than our current pipeline"). Stage [14], after the final DSND, on the finished picture of an LP (dual-band) target.

From experiments/m31_colour/dualband_apply.py --mode boost (milestones NGC 7000 a25a9ef, NGC 6871 a913803, IC 434 456c971,
M 42 fa57984), boost path only:
  - the two gases unmixed from the background-extracted LINEAR master's own starless (Siril StarNet -stretch), with the
    hydrogen leak MEASURED from the data (the purest-hydrogen floor) and oxygen from the sensor model; oxygen noise-evened
    then AI-denoised (line_bend._ai_denoise_line);
  - colour from the gases at low resolution (7 px median + 3 px blur), its amount following the nebula's brightness with
    the stars opened away (Yn) and its line light (cw);
  - BOOST, never replace (owner 12-06: the node "should not block other colors. It is designed to boost certain
    colors"): out = render + Yn * boost * cw * (gas colour - 1); brightness unchanged; stars keep the render's colour;
  - all colour x sat_scale (owner 12-06: 0.875, "this is a good amount"), gamut-fitted (knee 0.8).
No brightness lift after the final denoise (12-06: it doubled the grain); brightness belongs in the stretch.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits

import gamut
import line_bend as LB
from config import SIRIL_CLI

HCOL, SH = (1.0, 0.30, 0.34), 0.7        # hydrogen's colour, x0.7 saturation (NGC 7000 v7)
OCOL = (0.085, 0.75, 1.0)                # oxygen's colour
O_BOOST = 0.8                            # x the oxygen gain that matches hydrogen's 99th percentile
OXYGEN_GAIN_MAX = 4.5                    # owner 2026-12-11: "Let's have the cap at 4.5x I think that is a good limit"
                                         # (the NGC 7000 / NGC 6871 milestones ran x4.57 / x4.52)
CHROMA_SIGMA = 3.0
BOOST, SAT_SCALE = 0.27, 0.875           # the M 42 milestone (IC 434's solve came out 0.27)
Yw = np.array([0.0722, 0.7152, 0.2126], np.float32)          # BGR luminance
s2l = lambda x: np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
l2s = lambda x: np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.clip(x, 0, None) ** (1 / 2.4) - 0.055)


def is_dual_band(fits_path: Path) -> bool:
    try:
        return "LP" in str(fits.getheader(str(fits_path)).get("FILTER", "")).upper()
    except Exception:                                        # noqa: BLE001
        return False


def linear_layers(bgext: Path, dwork: Path) -> tuple[Path, Path]:
    """The background-extracted linear master and its StarNet starless (Siril -stretch), made once per work dir."""
    dwork = dwork.resolve(); dwork.mkdir(parents=True, exist_ok=True)     # Siril ignores the process cwd
    bg, sl = dwork / "bg.fits", dwork / "starless_bg.fits"
    if not sl.exists():
        shutil.copy2(bgext, bg)
        ssf = dwork / "sn.ssf"
        ssf.write_text(f"requires 1.4.0\nsetext fits\ncd \"{dwork.as_posix()}\"\nload bg\nstarnet -stretch -nostarmask\n",
                       encoding="utf-8")
        subprocess.run([SIRIL_CLI, "-s", str(ssf)], capture_output=True, text=True, timeout=1800)
    return bg, sl


def oriented(full: np.ndarray, render_grey: np.ndarray) -> bool:
    """True if the FITS rows must be flipped to match the picture (FITS rows run bottom-up)."""
    sm = lambda x: cv2.resize(x, (450, int(x.shape[0] * 450 / x.shape[1])), interpolation=cv2.INTER_AREA)
    lum = full.mean(0)
    if lum.shape != render_grey.shape:
        return False
    g = sm(render_grey)
    return np.corrcoef(g.ravel(), np.flipud(sm(lum)).ravel())[0, 1] > np.corrcoef(g.ravel(), sm(lum).ravel())[0, 1]


def _nmap(x, s=25):
    hp = x - cv2.GaussianBlur(x, (0, 0), 1.5)
    return np.sqrt(cv2.GaussianBlur(hp * hp, (0, 0), s))


def boost_image(rend: np.ndarray, bg: Path, sl: Path, dwork: Path, boost: float = BOOST, sat_scale: float = SAT_SCALE,
                sensor_src: Path | None = None, log=print, oxygen: float = O_BOOST, hydrogen: float = 1.0) -> np.ndarray:
    """The boosted picture (8-bit BGR) from the finished render and the linear layers."""
    full = fits.getdata(bg).astype(np.float32); slr = fits.getdata(sl).astype(np.float32)
    if oriented(full, cv2.cvtColor(rend, cv2.COLOR_BGR2GRAY).astype(np.float32)):
        full, slr = full[:, ::-1], slr[:, ::-1]
    full, slr = np.ascontiguousarray(full), np.ascontiguousarray(slr)
    m4 = np.stack([cv2.GaussianBlur(c, (0, 0), 4) for c in slr]); m4 -= np.percentile(m4.reshape(3, -1), 2, axis=1)[:, None, None]
    br = m4[0] > np.percentile(m4[0], 80)
    hcolm = np.array([1.0, np.percentile(m4[1][br] / m4[0][br], 5), np.percentile(m4[2][br] / m4[0][br], 5)], np.float32)
    _, o = LB.physical_columns(LB.sensor_for(sensor_src or bg))
    U = np.linalg.pinv(np.stack([hcolm, o / o.max()], 1)).astype(np.float32)
    H = np.ascontiguousarray(np.tensordot(U[0], slr, 1), np.float32)
    O = np.ascontiguousarray(np.tensordot(U[1], slr, 1), np.float32)
    on = dwork / "o3_even.npy"
    if not on.exists():
        n = _nmap(O); c = np.median(n[n.shape[0] // 3:2 * n.shape[0] // 3, n.shape[1] // 3:2 * n.shape[1] // 3])
        r = np.clip(n / c, 1.0, None).astype(np.float32); base = float(np.median(O))
        Od = (LB._ai_denoise_line(np.ascontiguousarray((O - base) / r + base, np.float32), LB.OIII_DENOISE) - base) * r + base
        np.save(on, Od.astype(np.float32))
    O = np.load(on)
    H = cv2.GaussianBlur(H, (0, 0), 1.5)
    sky = lambda x: float(np.percentile(x, 5))
    Ha, Oa = np.clip(H - sky(H), 0, None), np.clip(O - sky(O), 0, None)
    A0 = oxygen * float(np.percentile(Ha, 99) / max(np.percentile(Oa, 99), 1e-12))  # oxygen = O_BOOST unless set per run
    A = min(A0, OXYGEN_GAIN_MAX)
    log(f"  dual-band boost: hydrogen leak G/R {hcolm[1]:.3f} B/R {hcolm[2]:.3f}; oxygen gain x{A:.2f}{f' (capped from x{A0:.2f})' if A0 > A else ''}; boost {boost:g}, "
        f"colour x{sat_scale:g}")
    R = s2l(rend.astype(np.float32) / 255)
    if R.shape[:2] != Ha.shape:
        raise ValueError(f"picture {R.shape[:2]} and linear master {Ha.shape} differ in size")
    from scipy.ndimage import median_filter
    Hs, Os = (cv2.GaussianBlur(median_filter(x, size=7), (0, 0), CHROMA_SIGMA) for x in (Ha, Oa))
    line = Hs + A * Os
    cw = np.clip((line - np.percentile(line, 20)) / (np.percentile(line, 90) - np.percentile(line, 20)), 0, 1) ** 0.7
    Y = R @ Yw; Y2 = np.clip(Y, 0, 1)                         # no lift (the milestones' --lift 1)
    # hydrogen = x the hydrogen colour's saturation only (owner 2026-12-11: "reduce the red from the hydrogen a little
    # bit from NGC 7000"); oxygen's colour and the boost itself are untouched
    hc = np.array(HCOL, np.float32)[::-1]; hc /= hc @ Yw; hc = 1 + SH * float(hydrogen) * (hc - 1)
    oc = np.array(OCOL, np.float32)[::-1]; oc /= oc @ Yw
    hoo = Hs[..., None] * hc + (A * Os)[..., None] * oc
    ratio = hoo / np.maximum(hoo @ Yw, 1e-12)[..., None]
    Yn = np.minimum(Y2, cv2.GaussianBlur(cv2.morphologyEx(Y2.astype(np.float32), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)), (0, 0), 1.5))
    base = R * (Y2 / np.maximum(Y, 1e-6))[..., None]
    out = base + (Yn * boost * cw)[..., None] * (ratio - 1)
    if sat_scale != 1.0:
        Yo = (out @ Yw)[..., None]; out = Yo + sat_scale * (out - Yo)
    fitc, _, _ = gamut.fit(out @ Yw, out, 0.8)
    return (np.clip(l2s(np.clip(fitc, 0, 1)), 0, 1) * 255).astype(np.uint8)


def apply(final_jpg: Path, bgext: Path, work: Path, boost: float = BOOST, sat_scale: float = SAT_SCALE, log=print,
          oxygen: float = O_BOOST, hydrogen: float = 1.0) -> bool:
    """Stage [14]: boost the finished picture in place. Returns False (picture untouched) when not a dual-band target."""
    if not is_dual_band(bgext):
        log("  dual-band boost: not an LP (dual-band) master -- skipped")
        return False
    dwork = work / "dualband"
    bg, sl = linear_layers(bgext, dwork)
    rend = cv2.imdecode(np.fromfile(str(final_jpg), np.uint8), cv2.IMREAD_COLOR)
    img = boost_image(rend, bg, sl, dwork, boost, sat_scale, log=log, oxygen=oxygen, hydrogen=hydrogen)
    ext = Path(final_jpg).suffix.lower() or ".jpg"      # owner 2026-12-11: PNG between steps (each JPEG re-save stacked boxes round the stars); the format follows the name
    cv2.imencode(ext, img, [cv2.IMWRITE_JPEG_QUALITY, 95] if ext in (".jpg", ".jpeg") else [])[1].tofile(str(final_jpg))
    return True
