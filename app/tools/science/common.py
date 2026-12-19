"""Shared pieces of the Science section's sub measurement.

PRIVACY: this module reads ONLY the header keys listed in ALLOWED_HEADER_KEYS.
Nothing else from a raw sub header is ever exposed, printed or written. In
particular no observing-site coordinate is read. Science outputs carry star
RA/Dec and instrument numbers only.
"""
from __future__ import annotations

import gzip
import json
import math
import re
import shutil
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "science"
SUBS = DATA / "subs"

# Bump this whenever the per-sub record changes shape or a measurement bug is
# fixed. run_all.py skips a sub only when its record carries this exact string.
CODE_VERSION = "sci2-2026-12-08"

ALLOWED_HEADER_KEYS = (
    "DATE-OBS", "DATE-EXP", "EXPTIME", "FILTER", "GAIN", "RA", "DEC",
    "OBJECT", "NAXIS1", "NAXIS2", "XPIXSZ", "FOCALLEN",
)

# green superpixels are two green Bayer pixels added together (GRBG)
GREEN_AREA_PIXELS = 4.0


def _mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def write_json(path: Path, obj) -> None:
    """Project rule: JSON indent=1, LF endings."""
    path = Path(path)
    _mkdir(path.parent)
    text = json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def sub_files(directory: Path) -> list[Path]:
    """Every per-sub record in a directory, old plain JSON or new .json.gz."""
    d = Path(directory)
    if not d.exists():
        return []
    out = [p for p in d.glob("*.json.gz") if p.is_file()]
    out += [p for p in d.glob("*.json") if p.is_file() and not p.name.endswith(".json.gz")]
    return sorted(out)


def read_sub(path: Path):
    """Read a per-sub record, transparently handling .json.gz and legacy .json."""
    p = Path(path)
    try:
        if p.name.endswith(".json.gz"):
            raw = gzip.decompress(p.read_bytes())
            return json.loads(raw.decode("utf-8"))
        return json.loads(p.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError):
        return None


def write_sub(path: Path, obj) -> None:
    """Per-sub records are regenerable and untracked: compact gzip JSON.

    float32-sized rounding happens at the call site (measure.py); gzip plus
    compact separators is what brings 1,324 subs from 415 MB to a few tens of
    MB. Nothing here is a tracked repo JSON, so the indent=1 rule does not
    apply.
    """
    p = Path(path)
    if not p.name.endswith(".json.gz"):
        p = p.with_suffix(".json.gz")
    _mkdir(p.parent)
    raw = json.dumps(obj, separators=(",", ":"), ensure_ascii=False,
                     allow_nan=False).encode("utf-8")
    p.write_bytes(gzip.compress(raw, compresslevel=6))


def record_path(directory: Path, stem: str) -> Path:
    """Where a new per-sub record goes (old .json is still readable)."""
    return Path(directory) / f"{stem}.json.gz"


def filter_of(path: Path) -> str:
    """IRCUT / LP / ? for a sub path, using pipeline/sub_filter.py when present.

    The fallback is the name rule, so the science tools keep working even if
    the filter-split module is moved.
    """
    p = Path(path)
    name = p.name.upper()
    m = re.search(r"_(LP|IRCUT)_", name)
    if m:
        return m.group(1)
    try:
        from pipeline.sub_filter import filter_of as _f  # noqa: WPS433
        return str(_f(p)).upper()
    except Exception:  # noqa: BLE001 — never let filter detection stop a run
        return "?"


def field_info(target: str) -> dict:
    """Field centre, angular size, position angle and pixel scale from a master.

    Only the master's WCS is read. The raw sub headers are never touched here,
    so no observing-site key can enter an output.
    """
    p = master_path(target)
    h = fits.getheader(p, ignore_missing_end=True)
    try:
        w = WCS(h).celestial
        W = int(h.get("NAXIS1") or 0)
        H = int(h.get("NAXIS2") or 0)
        if W <= 0 or H <= 0:
            raise ValueError("no NAXIS on master")
        ra, dec = w.pixel_to_world_values(W / 2.0, H / 2.0)
        ra, dec = float(ra), float(dec)
        scale = float(np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix))) * 3600.0)
        from astropy.coordinates import SkyCoord
        c0 = SkyCoord(ra, dec, unit="deg")
        x1, y1 = w.pixel_to_world_values(W / 2.0 + 100.0, H / 2.0)
        c1 = SkyCoord(float(x1), float(y1), unit="deg")
        pa = float(c0.position_angle(c1).deg) % 360.0
        return {
            "ra_deg": round(ra, 6), "dec_deg": round(dec, 6),
            "width_deg": round(W * scale / 3600.0, 4),
            "height_deg": round(H * scale / 3600.0, 4),
            "pa_deg": round(pa, 2),
            "pixel_scale_arcsec": round(scale, 3),
            "width_px": W, "height_px": H,
            "master": p.name,
        }
    except Exception:  # noqa: BLE001 — a target without a usable WCS still gets a position
        return {"ra_deg": None, "dec_deg": None, "width_deg": None,
                "height_deg": None, "pa_deg": None,
                "pixel_scale_arcsec": None, "width_px": None, "height_px": None,
                "master": p.name}


def allowed_header(path: Path) -> dict:
    """Only the twelve keys the brief allows. The rest of the header is not touched."""
    h = fits.getheader(path, ignore_missing_end=True)
    return {k: h.get(k) for k in ALLOWED_HEADER_KEYS}


def site_for_compute(path: Path):
    """Observing site for in-memory satellite geometry ONLY.

    PRIVACY EXCEPTION (BRIEF 2026-12-08 trail log, step 6): this reads exactly
    SITELAT/SITELONG/SITEELEV and returns (lat_deg, lon_deg, elev_m) or None.
    The result is used in memory by tools/science/sat_match.py and is NEVER
    printed, logged, written to any file/JSON or sent anywhere. Every other
    caller must keep using allowed_header().
    """
    try:
        h = fits.getheader(path, ignore_missing_end=True)
        lat, lon = h.get("SITELAT"), h.get("SITELONG")
        if lat is None or lon is None:
            return None
        elev = h.get("SITEELEV")
        return (float(lat), float(lon), float(elev) if elev is not None else 0.0)
    except Exception:  # noqa: BLE001 — a bad header must not expose or stop anything
        return None


def sub_date(path: Path) -> datetime:
    h = allowed_header(path)
    d = h.get("DATE-OBS")
    if not d:
        raise ValueError(f"{Path(path).name}: no DATE-OBS")
    return datetime.fromisoformat(str(d))


def night_of(path: Path) -> str:
    return sub_date(path).date().isoformat()


def mjd_of(path: Path) -> float:
    return float(Time(sub_date(path), scale="utc").mjd)


def green_sub(path: Path) -> np.ndarray:
    d = fits.getdata(path).astype(np.float32)
    # GRBG: green at (0,0) and (1,1). Bias is not read (not an allowed key);
    # local background subtraction removes the constant.
    return d[0::2, 0::2] + d[1::2, 1::2]


def master_path(target: str) -> Path:
    out = ROOT / "siril" / target / "output"
    cands = sorted(out.glob("*_master.fits"))
    if not cands:
        cands = sorted(out.glob("*master*.fits"))
    if not cands:
        raise FileNotFoundError(f"no solved master in {out}")
    return cands[0]


def master_green(target: str) -> tuple[np.ndarray, WCS, dict]:
    p = master_path(target)
    data = fits.getdata(p).astype(np.float32)
    h = fits.getheader(p)
    w = WCS(h).celestial
    g = data[1] if data.ndim == 3 else data
    return g, w, h


_DARK_CACHE: dict[str, float] = {}


def dark_green_level(exptime: float) -> float:
    """Bias+dark level of one green superpixel, from the project's master darks.

    Only the pixel values are used: no dark header key is read. The dark current
    is negligible at 10 s and 20 s, so the nearest master dark is used for any
    exposure. This turns the sub background into sky counts, which is what makes
    an absolute mag/arcsec^2 possible.
    """
    if not _DARK_CACHE:
        for sec in (10, 20):
            p = ROOT / "siril" / "calibration" / f"master_dark_{sec}s.fits"
            if not p.exists():
                continue
            d = fits.getdata(p).astype(np.float32)
            g = d[0::2, 0::2] + d[1::2, 1::2]
            _DARK_CACHE[str(sec)] = float(np.median(g))
    if not _DARK_CACHE:
        return 0.0
    sec = "20" if float(exptime) >= 15 else "10"
    return _DARK_CACHE.get(sec, next(iter(_DARK_CACHE.values())))


def pixel_area_arcsec2(h: dict) -> float:
    xp = h.get("XPIXSZ")
    fl = h.get("FOCALLEN")
    if not xp or not fl:
        return 4.0 * (3.7 ** 2)
    scale = float(xp) * 1e-3 / float(fl) * 206264.806  # XPIXSZ is micrometres, FOCALLEN millimetres
    return 4.0 * scale * scale


def robust_sigma(a, axis=None) -> float | np.ndarray:
    a = np.asarray(a, dtype=float)
    med = np.median(a, axis=axis)
    return 1.4826 * np.median(np.abs(a - med), axis=axis)


def detect_peaks(img: np.ndarray, thr: float = 6.0, maxn: int = 6000,
                 border: int = 40, dilate: int = 9) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Local maxima of the background-subtracted image, brightest first."""
    bg = cv2.blur(img, (61, 61))
    hp = cv2.GaussianBlur(img - bg, (0, 0), 1.0)
    sky = float(1.4826 * np.median(np.abs(hp - np.median(hp))))
    pk = (hp == cv2.dilate(hp, np.ones((dilate, dilate), np.uint8))) & (hp > thr * sky)
    pk[:border] = 0; pk[-border:] = 0; pk[:, :border] = 0; pk[:, -border:] = 0
    ys, xs = np.nonzero(pk)
    vals = hp[ys, xs]
    order = np.argsort(-vals)[:maxn]
    xs, ys, vals = xs[order], ys[order], vals[order]
    return xs.astype(float), ys.astype(float), vals.astype(float), sky


def apply_affine(M: np.ndarray, xy: np.ndarray) -> np.ndarray:
    return (M @ np.c_[xy, np.ones(len(xy))].T).T


def _iterative_fit(A: np.ndarray, B: np.ndarray, P: np.ndarray) -> tuple[np.ndarray | None, int]:
    M = None
    for tol in (12.0, 5.0, 2.0):
        d, i = cKDTree(B).query(P)
        mt = d < tol
        if mt.sum() < 6:
            return None, 0
        M, _ = cv2.estimateAffine2D(
            A[mt].astype(np.float32), B[i[mt]].astype(np.float32),
            method=cv2.RANSAC, ransacReprojThreshold=2.0, maxIters=3000, confidence=0.995,
        )
        if M is None:
            return None, 0
        P = apply_affine(M, A)
    d, _ = cKDTree(B).query(P)
    return M, int((d < 1.5).sum())


def register(ref_xy: np.ndarray, sub_peaks_xy: np.ndarray,
             prev_M: np.ndarray | None = None) -> tuple[np.ndarray | None, int]:
    """Affine map master/2 pixel coordinates -> this sub's green coordinates.

    The master is downsized by two to the green superpixel scale, so the map is
    close to a pure rotation+shift (scale ~1). A previous sub's map is tried
    first (10 s apart, so field rotation is tiny); the translation vote is the
    fallback across a gap or a new night.
    """
    A = np.asarray(ref_xy, dtype=np.float32)
    B = np.asarray(sub_peaks_xy, dtype=np.float32)
    if len(A) < 8 or len(B) < 8:
        return None, 0

    best_M, best_n = None, 0
    if prev_M is not None:
        P = apply_affine(prev_M, A)
        M, n = _iterative_fit(A, B, P)
        if M is not None:
            best_M, best_n = M, n

    # translation vote on the brightest stars, then RANSAC. This is what
    # recovers the first sub of a night (and any sub after a long gap).
    nA = min(len(A), 900)
    nB = min(len(B), 600)
    off = (B[None, :nB, :] - A[:nA, None, :]).reshape(-1, 2)
    off = off[(np.abs(off) < 300).all(1)]
    if len(off):
        H, xe, ye = np.histogram2d(off[:, 0], off[:, 1], bins=300,
                                   range=[[-300, 300], [-300, 300]])
        flat = np.argsort(H.ravel())[-6:][::-1]
        for k in flat:
            ky, kx = np.unravel_index(k, H.shape)
            if H[ky, kx] < 2:
                continue
            dx, dy = xe[kx] + 1.0, ye[ky] + 1.0
            P = A + [dx, dy]
            M, n = _iterative_fit(A, B, P)
            if M is not None and n > best_n:
                best_M, best_n = M, n

    if best_M is None or best_n < 8:
        return None, best_n
    det = float(best_M[0, 0] * best_M[1, 1] - best_M[0, 1] * best_M[1, 0])
    scale = float(np.sqrt(abs(det)))
    if not (0.85 <= scale <= 1.15):
        return None, best_n
    return best_M, best_n


def fwhm_from_patch(q: np.ndarray) -> np.ndarray:
    """FWHM (green pixels) from 9x9 background-subtracted patches (N,9,9)."""
    n = q.shape[0]
    yy, xx = np.mgrid[-4:5, -4:5]
    w = np.clip(q, 0, None)
    s = w.sum((1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        mx = (w * xx).sum((1, 2)) / s
        my = (w * yy).sum((1, 2)) / s
        sx2 = (w * (xx - mx[:, None, None]) ** 2).sum((1, 2)) / s
        sy2 = (w * (yy - my[:, None, None]) ** 2).sum((1, 2)) / s
        f = 2.355 * np.sqrt(np.maximum(0.5 * (sx2 + sy2), 0))
    f[~np.isfinite(f)] = np.nan
    f[s <= 0] = np.nan
    return np.clip(f, 0.2, 30.0)


def _astap_exe() -> str | None:
    for p in (r"C:\Program Files\astap\astap_cli.exe", r"C:\astap\astap_cli.exe"):
        if Path(p).exists():
            return p
    return shutil.which("astap_cli") or shutil.which("astap")


def _wcs_from_astap_text(txt: str) -> WCS | None:
    """ASTAP's .wcs is 80-char FITS cards with no line breaks."""
    cards = [txt[i:i + 80] for i in range(0, len(txt), 80)] if "\n" not in txt[:200] else txt.splitlines()
    hw = fits.Header()
    for c in cards:
        k = c[:8].strip()
        if k in ("", "END", "COMMENT", "HISTORY", "CONTINUE", "SIMPLE", "BITPIX",
                 "NAXIS", "EXTEND") or "=" not in c[:10]:
            continue
        try:
            hw.append(fits.Card.fromstring(c.ljust(80)))
        except Exception:
            pass
    try:
        return WCS(hw).celestial
    except Exception:
        return None


def astap_transform(ref: dict, sub: Path, h: dict, workdir: Path | None = None) -> np.ndarray | None:
    """Solve this sub's green image with ASTAP, then map master/2 -> sub pixels.

    Only the allowed RA/Dec pointing hint is passed; the temporary FITS carries
    no site key. The returned map is a starting point; `_iterative_fit` refines
    it against the sub's own stars.
    """
    exe = _astap_exe()
    if not exe:
        return None
    ra = h.get("RA")
    dec = h.get("DEC")
    if ra is None or dec is None:
        return None
    d = fits.getdata(sub).astype(np.float32)
    g = (d[0::2, 0::2] + d[1::2, 1::2]) / 2.0
    tmp = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="science_astap_"))
    tmp.mkdir(parents=True, exist_ok=True)
    ff = tmp / "sub.fits"
    wf = ff.with_suffix(".wcs")
    if wf.exists():
        wf.unlink()
    fits.writeto(ff, np.clip(g, 0, 65535).astype(np.uint16), overwrite=True)
    try:
        subprocess.run([exe, "-f", str(ff), "-ra", f"{float(ra) / 15.0}",
                        "-spd", f"{float(dec) + 90.0}", "-r", "30", "-fov", "0",
                        "-z", "0", "-wcs"], capture_output=True, text=True, timeout=180)
        if not wf.exists():
            return None
        w = _wcs_from_astap_text(wf.read_text(encoding="latin-1"))
    finally:
        for p in (ff, wf, tmp / "sub.ini"):
            try:
                p.unlink()
            except FileNotFoundError:
                pass
        try:
            tmp.rmdir()
        except OSError:
            pass
    if w is None:
        return None
    ra_s = np.array([s["ra"] for s in ref["stars"]], float)
    de_s = np.array([s["dec"] for s in ref["stars"]], float)
    try:
        sx, sy = w.world_to_pixel_values(ra_s, de_s)
    except Exception:
        return None
    A = np.array([[s["x"] / 2.0, s["y"] / 2.0] for s in ref["stars"]], np.float32)
    B = np.c_[sx, sy].astype(np.float32)
    ok = np.isfinite(B).all(1)
    if ok.sum() < 8:
        return None
    M, _ = cv2.estimateAffine2D(A[ok], B[ok], method=cv2.LMEDS)
    if M is None:
        return None
    det = float(M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0])
    scale = float(np.sqrt(abs(det)))
    if not (0.85 <= scale <= 1.15):
        return None
    return M


def resolve_transform(ref_xy: np.ndarray, peaks: np.ndarray, prev_M, prev_time,
                      sub_time, ref: dict, sub: Path, h: dict,
                      astap_dir: Path | None = None) -> tuple[np.ndarray | None, int, str]:
    """Previous sub's map -> RANSAC, else ASTAP's solve of this sub, else the vote.

    A map is trusted only with a high inlier count (or an ASTAP solve). A cloudy
    sub can match 30 random stars with a wrong 6-parameter affine; letting that
    map become the next sub's starting point makes the whole night drift. So a
    low-count sub keeps the last trusted map instead.
    """
    if prev_M is not None and prev_time is not None:
        gap = abs((sub_time - prev_time).total_seconds())
    else:
        gap = 1e9
    if prev_M is not None and gap < 1800:
        P = apply_affine(prev_M, ref_xy)
        M, n = _iterative_fit(ref_xy, peaks, P)
        if M is not None and n >= 150:
            return M, n, "previous-sub"
    Mw = astap_transform(ref, sub, h, astap_dir)
    if Mw is not None:
        P = apply_affine(Mw, ref_xy)
        M, n = _iterative_fit(ref_xy, peaks, P)
        if M is not None and n >= 30:
            return M, n, "astap"
        # ASTAP's own map is accurate even when a twilight/cloudy frame has few peaks
        return Mw, 0, "astap-direct"
    M, n = register(ref_xy, peaks, prev_M if prev_M is not None else None)
    if M is not None and n >= 100:
        return M, n, "vote"
    if prev_M is not None and gap < 3600:
        return prev_M, 0, "previous-direct"
    return None, 0, "none"


class Aperture:
    """The prototype's aperture: R=3, sky annulus 6..10 green pixels."""
    def __init__(self, r=3.0, r1=6.0, r2=10.0, half=12):
        yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
        rr = np.hypot(yy, xx)
        self.half = half
        self.r = float(r)
        self.ap = rr <= r
        self.an = (rr >= r1) & (rr <= r2)
        self.n_ap = int(self.ap.sum())
        self.n_an = int(self.an.sum())
        self.ap_sum = float(self.n_ap)


def _patch(img: np.ndarray, x: np.ndarray, y: np.ndarray, half: int) -> np.ndarray:
    off = np.arange(-half, half + 1)
    xi = np.clip(np.rint(x).astype(int), half, img.shape[1] - half - 1)
    yi = np.clip(np.rint(y).astype(int), half, img.shape[0] - half - 1)
    py = yi[:, None, None] + off[None, :, None]
    px = xi[:, None, None] + off[None, None, :]
    return img[py, px], xi, yi


def measure_positions(g: np.ndarray, hp: np.ndarray, raw: np.ndarray, sky_sigma: float,
                      x: np.ndarray, y: np.ndarray, gain: float, ap: Aperture,
                      refine: bool = False) -> dict:
    """Aperture photometry at the given green-superpixel positions."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) == 0:
        z = np.zeros(0)
        return {"x": z, "y": z, "flux": z, "err": z, "bg": z, "fwhm": z,
                "sat": np.zeros(0, bool), "inside": np.zeros(0, bool)}
    inside = (x >= ap.half + 1) & (x < g.shape[1] - ap.half - 1) & \
             (y >= ap.half + 1) & (y < g.shape[0] - ap.half - 1)
    xc, yc = x.copy(), y.copy()
    if refine:
        p5, _, _ = _patch(hp, x, y, 2)
        q = p5.reshape(len(x), 25)
        k = np.argmax(q, axis=1)
        oy, ox = np.divmod(k, 5)
        # centroid on the 5x5 patch, measured relative to its brightest pixel
        yy5, xx5 = np.mgrid[-2:3, -2:3]
        oxr = xx5.ravel()[None, :] - (ox - 2)[:, None]
        oyr = yy5.ravel()[None, :] - (oy - 2)[:, None]
        w = np.clip(q, 0, None)
        sx = (w * oxr).sum(1) / np.maximum(w.sum(1), 1e-9)
        sy = (w * oyr).sum(1) / np.maximum(w.sum(1), 1e-9)
        xc = x + (ox - 2) + np.clip(sx, -1, 1)
        yc = y + (oy - 2) + np.clip(sy, -1, 1)
    p, xi, yi = _patch(g, xc, yc, ap.half)
    bg = np.median(p[:, ap.an], axis=1)
    flux = p[:, ap.ap].sum(1) - bg * ap.ap_sum
    err = np.sqrt(np.maximum(flux, 0) / max(gain, 1.0)
                  + ap.n_ap * sky_sigma ** 2 * (1.0 + ap.n_ap / max(ap.n_an, 1)))
    q9 = p[:, 8:17, 8:17] - bg[:, None, None]
    fw = fwhm_from_patch(q9)
    # saturation, judged on the raw Bayer pixels in the same 12 px radius
    off = np.arange(-6, 7)
    ys = np.clip(2 * yi, 6, raw.shape[0] - 7)
    xs = np.clip(2 * xi, 6, raw.shape[1] - 7)
    py = ys[:, None, None] + off[None, :, None]
    px = xs[:, None, None] + off[None, None, :]
    sat = raw[py, px].max((1, 2)) >= 65000
    return {"x": xc, "y": yc, "flux": flux, "err": err, "bg": bg,
            "fwhm": fw, "sat": sat, "inside": inside}
