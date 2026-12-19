"""Transit timelapse: a small Barebones crop of the star, one sub at a time.

    python -m tools.science.transit_timelapse m31 --star 375033078249501824 \
        --start 2026-07-24T00:52 --end 2026-07-24T01:58
    python -m tools.science.transit_timelapse --auto
    python -m tools.science.transit_timelapse --selftest

Every frame is the owner's Barebones path applied to a SMALL crop around the
star: background plane -> colour calibration -> one global stretch (sky 0.20),
no denoise, StarNet, saturation or star steps.  The stretch is solved ONCE on
the median frame and the same black/white/midtones numbers are applied to every
frame, so a brightness change in the video is real data and not a per-frame
re-stretch.  The frames themselves carry only crop pixels; the app draws the
labels, aperture and flux strip from the sidecar JSON.

Subs come from `siril/<target>/subs` and the owner's stash
(`Documents/telescope-data-stash/<Name>_sub`); file-name times are local.  The
star's position in each sub uses exactly the per-sub affine science records
that measure.py writes (trails.py resolves and caches any missing one), then
re-centres on the star's centroid in a 5 px box.

Outputs are git-ignored per person:
    data/science/timelapse/<target>/<sid>_<YYYY-MM-DD>.webp|gif  (<=100 KB)
    data/science/timelapse/<target>/<sid>_<YYYY-MM-DD>.json
    data/science/timelapse/<target>/index.json
    data/science/timelapse/index.json
    data/science/host_crops/<target>/<host>.jpg + index.json
    data/science/host_crops/index.json

PRIVACY: sub headers are read only through common.allowed_header(); no observing
location is read, printed or written.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.science import common as C  # noqa: E402

DATA = C.DATA
TL_DIR = DATA / "timelapse"
HOST_DIR = DATA / "host_crops"
STASH = Path.home() / "Documents" / "telescope-data-stash"

HARD_CAP = 100 * 1024
TARGET_CAP = 50 * 1024
MAX_FRAMES = 120
# Owner 2026-12-09: each video frame holds 40 s of integration (four 10 s subs),
# so a frame is ~1.3x less noisy than the old 2-3-sub frames.
FRAME_S = 40.0
FIELD_RADIUS_DEG = 0.65
SKY_TARGET = 0.20


# ── time helpers ──────────────────────────────────────────────────────────
_LOCAL_TZ = None


def local_tz():
    """The system zone with DST rules, not a fixed offset frozen at today."""
    global _LOCAL_TZ
    if _LOCAL_TZ is not None:
        return _LOCAL_TZ
    try:
        from tzlocal import get_localzone
        _LOCAL_TZ = get_localzone()
    except Exception:  # noqa: BLE001
        try:
            from dateutil.tz import tzlocal
            _LOCAL_TZ = tzlocal()
        except Exception:  # noqa: BLE001
            _LOCAL_TZ = datetime.now().astimezone().tzinfo
    return _LOCAL_TZ


def to_local_naive(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt
    return dt.astimezone(local_tz()).replace(tzinfo=None)


def local_from_mjd(mjd: float) -> datetime:
    return Time(float(mjd), format="mjd", scale="utc").to_datetime(
        timezone=local_tz()).replace(tzinfo=None)


def mjd_from_local(dt: datetime) -> float:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=local_tz())
    return float(Time(dt, scale="utc").mjd)


def parse_iso(text: str) -> datetime:
    s = str(text).strip().replace("Z", "+00:00")
    d = datetime.fromisoformat(s)
    return d if d.tzinfo is not None else d.replace(tzinfo=local_tz())


def iso_local(dt: datetime | None) -> str | None:
    return None if dt is None else dt.replace(microsecond=0).isoformat(timespec="seconds")


def iso_utc_from_mjd(mjd: float) -> str:
    d = Time(float(mjd), format="mjd", scale="utc").to_datetime(timezone=timezone.utc)
    return d.replace(microsecond=0).isoformat().replace("+00:00", "Z")


# ── small utilities ───────────────────────────────────────────────────────
def _safe_name(text: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_.+-]+", "_", str(text)).strip("_")
    return s or "star"


def _json(path: Path, default=None):
    return C.read_json(path, default)


def _haversine_deg(ra1, dec1, ra2, dec2) -> float:
    r = math.pi / 180.0
    dra = (float(ra2) - float(ra1)) * r
    ddec = (float(dec2) - float(dec1)) * r
    a = (math.sin(ddec / 2) ** 2
         + math.cos(float(dec1) * r) * math.cos(float(dec2) * r) * math.sin(dra / 2) ** 2)
    return 2.0 * math.degrees(math.asin(min(1.0, math.sqrt(max(0.0, a)))))


def _parse_ra(text: str) -> float:
    h, m, s = (float(x) for x in str(text).replace(":", " ").split())
    return (h + m / 60.0 + s / 3600.0) * 15.0


def _parse_dec(text: str) -> float:
    t = str(text).strip()
    sign = -1.0 if t.startswith("-") else 1.0
    d, m, s = (float(x) for x in t.lstrip("+-").replace(":", " ").split())
    return sign * (d + m / 60.0 + s / 3600.0)


def _progress(pct: float, step: str) -> None:
    print(f"@@WL {max(0.0, min(100.0, pct)):.1f} {step}", flush=True)


# ── target metadata ───────────────────────────────────────────────────────
def target_name(target: str) -> str:
    for name in (f"catalogue_{target}.json", f"tags_{target}.json"):
        d = _json(DATA / name) or {}
        if d.get("target"):
            return str(d["target"])
    try:
        from pipeline.pipelines import TARGETS
        t = TARGETS.get(target)
        if t is not None:
            return str(getattr(t, "obj_name", target))
    except Exception:  # noqa: BLE001 — a name is cosmetic
        pass
    return target.upper()


_REGISTRY: dict[str, dict] | None = None


def target_registry() -> dict[str, dict]:
    global _REGISTRY
    if _REGISTRY is not None:
        return _REGISTRY
    out: dict[str, dict] = {}
    try:
        from pipeline.pipelines import TARGETS
        for tid, t in TARGETS.items():
            try:
                out[tid] = {"name": str(getattr(t, "obj_name", tid)),
                            "ra": _parse_ra(t.ra), "dec": _parse_dec(t.dec)}
            except (TypeError, ValueError, AttributeError):
                continue
    except Exception:  # noqa: BLE001 — fall back to the measured catalogues
        pass
    _REGISTRY = out
    return out


def master_wcs(target: str) -> WCS:
    h = fits.getheader(C.master_path(target), ignore_missing_end=True)
    return WCS(h).celestial


def catalogue(target: str) -> dict:
    return _json(DATA / f"catalogue_{target}.json") or {}


def _catalogue_sid_near(cat: dict, ra: float, dec: float, max_arcsec: float = 3.0) -> str | None:
    best = None
    for sid, s in (cat.get("stars") or {}).items():
        if s.get("ra") is None or s.get("dec") is None:
            continue
        sep = _haversine_deg(ra, dec, s["ra"], s["dec"]) * 3600.0
        if best is None or sep < best[0]:
            best = (sep, str(sid))
    if best is not None and best[0] <= max_arcsec:
        return best[1]
    return None


# ── sub discovery and the same affine measure.py uses ─────────────────────
_SUB_TIME_RE = re.compile(r"_(\d{8})-(\d{6})")


def sub_time_local(path: Path) -> datetime | None:
    m = _SUB_TIME_RE.search(path.name)
    if m:
        try:
            return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
        except ValueError:
            pass
    try:
        return to_local_naive(C.sub_date(path))
    except Exception:  # noqa: BLE001 — an unreadable time simply cannot be in the window
        return None


def list_subs(target: str, start_local: datetime, end_local: datetime) -> list[Path]:
    dirs = [ROOT / "siril" / target / "subs", STASH / f"{target_name(target)}_sub"]
    seen: set[str] = set()
    out: list[Path] = []
    for d in dirs:
        if not d.is_dir():
            continue
        for p in sorted([*d.glob("*.fit"), *d.glob("*.fits")]):
            if p.name in seen:
                continue
            seen.add(p.name)
            t = sub_time_local(p)
            if t is not None and start_local <= t <= end_local:
                out.append(p)
    out.sort(key=lambda p: (sub_time_local(p) or datetime.min, p.name))
    return out


def _science_record(target: str, sub: Path):
    for p in (C.SUBS / target / f"{sub.stem}.json.gz", C.SUBS / target / f"{sub.stem}.json"):
        if p.exists():
            return C.read_sub(p)
    return None


def get_transform(target: str, sub: Path) -> np.ndarray | None:
    rec = _science_record(target, sub)
    if rec and rec.get("M") and len(rec["M"]) == 6:
        return np.array(rec["M"], float).reshape(2, 3)
    try:
        from tools.science import trails
        return trails.get_transform(target, sub)
    except Exception:  # noqa: BLE001 — a missing map skips that frame
        return None


# ── raw patch reading (small crops only) ──────────────────────────────────
def read_raw_patch(path: Path, x0: int, y0: int, w: int, h: int) -> np.ndarray:
    """A w x h raw Bayer patch, scaled to counts, with a requested centre.

    astropy cannot memmap a scaled image with BZERO, so the raw integers are
    read without scaling and BZERO/BSCALE are applied here.  The patch is
    padded at a frame edge; the left/top start stays even so the Bayer phase
    does not change.
    """
    x0 = int(x0) - (int(x0) % 2)
    y0 = int(y0) - (int(y0) % 2)
    with fits.open(path, memmap=True, do_not_scale_image_data=True,
                   ignore_missing_end=True) as hd:
        d = hd[0].data
        H, W = int(d.shape[0]), int(d.shape[1])
        bzero = float(hd[0].header.get("BZERO") or 0.0)
        bscale = float(hd[0].header.get("BSCALE") or 1.0)
        x0 = max(0, min(x0, max(0, W - w)))
        y0 = max(0, min(y0, max(0, H - h)))
        x0 -= x0 % 2
        y0 -= y0 % 2
        a = np.array(d[y0:y0 + h, x0:x0 + w], dtype=np.float32) * bscale + bzero
    if a.shape != (h, w):
        py = h - a.shape[0]
        px = w - a.shape[1]
        a = np.pad(a, ((0, max(0, py)), (0, max(0, px))), mode="edge")
        a = a[:h, :w]
    return a


def raw_patch_around_green(path: Path, gx: float, gy: float, wraw: int) -> tuple[np.ndarray, float]:
    """A raw patch centred on a green-superpixel coordinate; returns start x0/2."""
    wraw = int(wraw) + (int(wraw) % 4)
    x0 = int(round(2.0 * float(gx) + 0.5 - wraw / 2.0))
    y0 = int(round(2.0 * float(gy) + 0.5 - wraw / 2.0))
    a = read_raw_patch(path, x0, y0, wraw, wraw)
    # read_raw_patch may have moved x0/y0 at an edge; recover its effective start
    # by using the same even-clamped value it used.
    with fits.open(path, memmap=True, do_not_scale_image_data=True,
                   ignore_missing_end=True) as hd:
        H, W = int(hd[0].data.shape[0]), int(hd[0].data.shape[1])
    x0e = max(0, min(x0, max(0, W - wraw)))
    y0e = max(0, min(y0, max(0, H - wraw)))
    x0e -= x0e % 2
    y0e -= y0e % 2
    return a, x0e / 2.0


def green_from_raw(raw: np.ndarray) -> np.ndarray:
    return raw[0::2, 0::2] + raw[1::2, 1::2]


def centroid_5px(g: np.ndarray, gx: float, gy: float) -> tuple[float, float]:
    """Weighted centroid inside a 5 x 5 green-pixel box around (gx, gy)."""
    med = float(np.median(g))
    x0 = int(math.floor(gx)) - 2
    y0 = int(math.floor(gy)) - 2
    if x0 < 0 or y0 < 0 or x0 + 5 > g.shape[1] or y0 + 5 > g.shape[0]:
        return float(gx), float(gy)
    q = np.clip(g[y0:y0 + 5, x0:x0 + 5].astype(np.float64) - med, 0, None)
    s = float(q.sum())
    if s <= 0:
        return float(gx), float(gy)
    yy, xx = np.mgrid[0:5, 0:5]
    cx = float((q * xx).sum() / s) + x0
    cy = float((q * yy).sum() / s) + y0
    return (float(gx) + float(np.clip(cx - gx, -2.0, 2.0)),
            float(gy) + float(np.clip(cy - gy, -2.0, 2.0)))


# ── Barebones crop: background plane, colour, one stretch ──────────────────
def _plane_fit(values: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    if len(values) < 12:
        return np.array([float(np.median(values)) if len(values) else 0.0, 0.0, 0.0])
    A = np.c_[np.ones(len(values)), xs, ys]
    coef, *_ = np.linalg.lstsq(A, values, rcond=None)
    return np.asarray(coef, float)


def _sky_mask(rgb: np.ndarray, star_raw_xy: tuple[float, float]) -> np.ndarray:
    lum = rgb.mean(axis=-1)
    flat = lum.ravel()
    lo, hi = np.percentile(flat, [10.0, 75.0])
    mask = (lum >= lo) & (lum <= hi)
    yy, xx = np.mgrid[0:rgb.shape[0], 0:rgb.shape[1]]
    mask &= np.hypot(xx - star_raw_xy[0], yy - star_raw_xy[1]) > 9.0
    return mask


def barebones_linear(raw_crop: np.ndarray, star_green: tuple[float, float],
                     factors: list[float] | None = None) -> tuple[np.ndarray, list[float], float]:
    """Debayer a raw crop and apply the Barebones steps up to the linear RGB.

    Returns (linear RGB, per-channel factors, star aperture flux).  The global
    stretch is deliberately NOT applied here: it is solved once on the median
    frame so every frame shares the same numbers.
    """
    r = np.asarray(raw_crop, np.float32)
    # OpenCV's BayerGR2RGB yields BGR, so reverse to the RGB order the JSON,
    # the per-channel master factors and Pillow all use.
    rgb = cv2.cvtColor(np.clip(r, 0, 65535).astype(np.uint16),
                       cv2.COLOR_BayerGR2RGB)[..., ::-1].astype(np.float32) / 65535.0
    # Star centre is given in green pixels; the raw patch is 2x finer.
    sx, sy = 2.0 * float(star_green[0]) + 0.5, 2.0 * float(star_green[1]) + 0.5
    mask = _sky_mask(rgb, (sx, sy))
    xs, ys = np.nonzero(mask)
    xs = xs.astype(np.float32)
    ys = ys.astype(np.float32)
    out = np.empty_like(rgb)
    pre_sky = []
    for c in range(3):
        vals = rgb[..., c][mask]
        pre_sky.append(float(np.median(vals)) if len(vals) else 0.0)
        coef = _plane_fit(vals, xs, ys)
        yy, xx = np.mgrid[0:rgb.shape[0], 0:rgb.shape[1]]
        plane = coef[0] + coef[1] * xx + coef[2] * yy
        out[..., c] = rgb[..., c] - plane
    if factors is None:
        g = pre_sky[1]
        factors = [g / v if v > 1e-6 else 1.0 for v in pre_sky]
    factors = [float(np.clip(f, 0.35, 2.8)) for f in factors]
    for c in range(3):
        out[..., c] *= factors[c]

    g = green_from_raw(r)
    bgmap = cv2.blur(g, (31, 31))
    hp = cv2.GaussianBlur(g - bgmap, (0, 0), 1.0)
    sigma = float(1.4826 * np.median(np.abs(hp - np.median(hp))))
    ap = C.Aperture()
    res = C.measure_positions(g, hp, r, sigma,
                              np.array([star_green[0]]), np.array([star_green[1]]),
                              200.0, ap, refine=False)
    flux = float(res["flux"][0]) if len(res["flux"]) else float("nan")
    return out.astype(np.float32), factors, flux


def _solve_stretch(linear: np.ndarray, target: float = SKY_TARGET) -> dict:
    lum = np.asarray(linear, float).mean(axis=-1)
    med = float(np.median(lum))
    mad = float(np.median(np.abs(lum - med))) * 1.4826
    black = med - 2.8 * mad
    white = float(np.percentile(lum, 99.98))
    if not np.isfinite(white) or white <= black:
        white = black + max(1e-4, float(lum.max()) - black)
    x = (med - black) / max(white - black, 1e-9)
    m = x * (target - 1.0) / (2.0 * target * x - target - x) if 0 < x < 1 else 0.5
    return {"black": round(float(black), 8), "white": round(float(white), 8),
            "m": round(float(np.clip(m, 1e-4, 0.9999)), 8), "sky_target": target}


def _apply_stretch(linear: np.ndarray, st: dict) -> np.ndarray:
    black = float(st["black"])
    white = float(st["white"])
    m = float(st["m"])
    x = np.clip((np.asarray(linear, np.float32) - black) / max(white - black, 1e-9), 0, 1)
    y = ((m - 1.0) * x) / ((2.0 * m - 1.0) * x - m)
    return np.clip(y, 0, 1)


_MASTER_FACTORS: dict[str, list[float] | None] = {}


def master_colour_factors(target: str) -> list[float] | None:
    """Per-channel factors measured from the solved master's own sky.

    If the target's master calibration carries no explicit factors, its sky is
    measured per channel and the green channel is the reference; a target with
    no readable master gets None and each crop neutralises its own sky.
    """
    if target in _MASTER_FACTORS:
        return _MASTER_FACTORS[target]
    out = None
    try:
        p = C.master_path(target)
        data = fits.getdata(p).astype(np.float32)
        if data.ndim == 3 and data.shape[0] >= 3:
            rgb = data[:3]
            lum = rgb.mean(axis=0)
            mask = lum <= np.percentile(lum, 40.0)
            meds = [float(np.median(rgb[c][mask])) for c in range(3)]
            g = meds[1]
            f = [g / v if v > 1e-6 else 1.0 for v in meds]
            if all(0.35 <= x <= 2.8 for x in f):
                out = [round(float(x), 6) for x in f]
    except Exception:  # noqa: BLE001 — no usable calibration means neutralise the crop
        out = None
    _MASTER_FACTORS[target] = out
    return out


# ── comparisons and star lookup ───────────────────────────────────────────
def lookup_star(target: str, spec: str) -> dict:
    cat = catalogue(target)
    text = str(spec).strip()
    if "," in text:
        ra, dec = [float(x) for x in text.split(",", 1)]
        sid = _catalogue_sid_near(cat, ra, dec, 3.0)
        s = (cat.get("stars") or {}).get(sid or "") or {}
        return {"sid": sid, "ra": ra, "dec": dec, "g": s.get("g"), "idx": s.get("idx"),
                "name": f"RA {ra:.4f}, Dec {dec:+.4f}", "title_short": None}
    sid = text
    s = (cat.get("stars") or {}).get(sid)
    if s:
        return {"sid": sid, "ra": float(s["ra"]), "dec": float(s["dec"]),
                "g": s.get("g"), "idx": s.get("idx"), "name": f"Gaia DR3 {sid}",
                "title_short": None}
    gaia = _json(DATA / f"gaia_{target}.json") or {}
    for row in gaia.get("sources") or []:
        if str(row.get("source_id")) == sid:
            return {"sid": sid, "ra": float(row["ra"]), "dec": float(row["dec"]),
                    "g": row.get("g"), "idx": None, "name": f"Gaia DR3 {sid}",
                    "title_short": None}
    # A tag id may name a host whose measured catalogue entry has another id.
    for f in DATA.glob(f"tags_{target}.json"):
        d = _json(f) or {}
        for tc in (d.get("tags") or {}).get("transit_candidate") or []:
            if str(tc.get("id")) == sid:
                return {"sid": sid, "ra": float(tc["ra"]), "dec": float(tc["dec"]),
                        "g": tc.get("g"), "idx": None, "name": f"Gaia DR3 {sid}",
                        "title_short": None}
    raise SystemExit(f"star {spec!r} is not in {target}'s catalogue or Gaia file")


def choose_comparisons(target: str, star: dict, exclude: set[str]) -> list[dict]:
    cat = catalogue(target)
    if not cat:
        return []
    g0 = star.get("g")
    tagged = set(exclude)
    for key in ("variable", "mover", "new_source", "transit_candidate"):
        for row in ((_json(DATA / f"tags_{target}.json") or {}).get("tags") or {}).get(key) or []:
            tagged.add(str(row.get("id")))
    pool = []
    for sid, s in (cat.get("stars") or {}).items():
        sid = str(sid)
        if sid == str(star.get("sid")) or sid in tagged:
            continue
        if not s.get("gaia") or s.get("g") is None or s.get("ra") is None:
            continue
        sc = s.get("scatter")
        if int(s.get("n") or 0) < 20 or sc is None or not np.isfinite(sc):
            continue
        sep = _haversine_deg(star["ra"], star["dec"], s["ra"], s["dec"])
        if sep * 3600.0 < 8.0:
            continue
        dg = abs(float(s["g"]) - float(g0)) if g0 is not None else 0.0
        pool.append({"sid": sid, "ra": float(s["ra"]), "dec": float(s["dec"]),
                     "g": s.get("g"), "sep": sep, "dg": dg, "scatter": s.get("scatter")})
    for maxsep, maxdg, maxsc in ((0.40, 1.5, 0.20), (0.60, 2.5, 0.35), (0.80, 4.0, 1.0)):
        cand = [c for c in pool if c["sep"] <= maxsep and c["dg"] <= maxdg
                and abs(float(c["scatter"] or 0.0)) <= maxsc]
        if len(cand) >= 3:
            cand.sort(key=lambda c: (c["sep"], c["scatter"]))
            return cand[:3]
    pool.sort(key=lambda c: (c["sep"], c["scatter"]))
    return pool[:3]


def _patch_y0(path: Path, gy: float, wraw: int) -> float:
    with fits.open(path, memmap=True, do_not_scale_image_data=True,
                   ignore_missing_end=True) as hd:
        H = int(hd[0].data.shape[0])
    y0 = int(round(2.0 * float(gy) + 0.5 - wraw / 2.0))
    y0 = max(0, min(y0, max(0, H - wraw)))
    y0 -= y0 % 2
    return y0 / 2.0


def measure_comp(path: Path, gx: float, gy: float) -> float:
    """Aperture flux at a comparison star, in a 72-raw-pixel crop.

    The crop is deliberately wider than the star's so the 12-px aperture never
    lands on the patch edge; a comparison outside the sub still reports NaN.
    """
    wraw = 72
    patch, gx0 = raw_patch_around_green(path, gx, gy, wraw)
    gy0 = _patch_y0(path, gy, wraw)
    g = green_from_raw(patch)
    bgmap = cv2.blur(g, (31, 31))
    hp = cv2.GaussianBlur(g - bgmap, (0, 0), 1.0)
    sigma = float(1.4826 * np.median(np.abs(hp - np.median(hp))))
    lx, ly = float(gx) - gx0, float(gy) - gy0
    lx = float(np.clip(lx, C.Aperture().half + 1, g.shape[1] - C.Aperture().half - 2))
    ly = float(np.clip(ly, C.Aperture().half + 1, g.shape[0] - C.Aperture().half - 2))
    ap = C.Aperture()
    res = C.measure_positions(g, hp, patch, sigma, np.array([lx]), np.array([ly]),
                              200.0, ap, refine=True)
    if not len(res["flux"]) or not bool(res["inside"][0]):
        return float("nan")
    return float(res["flux"][0])


# ── the per-sub frame ─────────────────────────────────────────────────────
@dataclass
class Row:
    time_local: datetime
    mjd: float
    linear: np.ndarray
    star: float
    comps: list[float]
    exptime: float = 10.0


def process_sub(target: str, sub: Path, M: np.ndarray, star: dict,
                comps: list[dict], wcs: WCS, size: int,
                factors: list[float] | None) -> Row | None:
    ra, dec = float(star["ra"]), float(star["dec"])
    mx, my = wcs.world_to_pixel_values(ra, dec)
    p = C.apply_affine(M, np.array([[float(mx) / 2.0, float(my) / 2.0]], float))[0]
    wraw = int(size) + 16
    patch, gx0 = raw_patch_around_green(sub, p[0], p[1], wraw)
    gy0 = _patch_y0(sub, p[1], wraw)
    g = green_from_raw(patch)
    rgx, rgy = centroid_5px(g, float(p[0]) - gx0, float(p[1]) - gy0)
    gx, gy = gx0 + rgx, gy0 + rgy
    # Crop the output around the re-centred star, at the same Bayer phase.
    out_x0 = int(round(2.0 * gx + 0.5 - size / 2.0))
    out_y0 = int(round(2.0 * gy + 0.5 - size / 2.0))
    out_x0 -= out_x0 % 2
    out_y0 -= out_y0 % 2
    ox = out_x0 - int(round(gx0 * 2))
    oy = out_y0 - int(round(gy0 * 2))
    if ox < 0 or oy < 0 or ox + size > patch.shape[1] or oy + size > patch.shape[0]:
        # Re-centring moved past the margin (a rare edge case): read the crop directly.
        raw_crop = read_raw_patch(sub, out_x0, out_y0, size, size)
    else:
        raw_crop = patch[oy:oy + size, ox:ox + size]
    star_local = (gx - out_x0 / 2.0, gy - out_y0 / 2.0)
    linear, used_factors, sflux = barebones_linear(raw_crop, star_local, factors)
    cflux = []
    for c in comps:
        cx, cy = wcs.world_to_pixel_values(float(c["ra"]), float(c["dec"]))
        cp = C.apply_affine(M, np.array([[float(cx) / 2.0, float(cy) / 2.0]], float))[0]
        try:
            cflux.append(measure_comp(sub, cp[0], cp[1]))
        except Exception:  # noqa: BLE001 — one bad comparison is not a failed frame
            cflux.append(float("nan"))
    h = C.allowed_header(sub)
    gain = float(h.get("GAIN") or 200.0)
    exptime = float(h.get("EXPTIME") or 0.0)
    date_obs = h.get("DATE-OBS")
    try:
        mjd = float(Time(str(date_obs), scale="utc").mjd) + exptime / 172800.0
    except Exception:  # noqa: BLE001 — fall back to the file-name local time
        mjd = mjd_from_local(sub_time_local(sub) or datetime.now())
    tlocal = sub_time_local(sub) or local_from_mjd(mjd)
    return Row(tlocal + timedelta(seconds=exptime / 2.0), mjd, linear, sflux, cflux,
               exptime if exptime > 0 else 10.0)


# ── binning, encoding, sidecar ────────────────────────────────────────────
@dataclass
class Binned:
    time_local: datetime
    mjd: float
    linear: np.ndarray
    star: float
    comp: float
    n_subs: int


def _comp_mean(values: list[float]) -> float:
    a = np.asarray([v for v in values if np.isfinite(v)], float)
    return float(np.median(a)) if len(a) else float("nan")


def bin_rows(rows: list[Row], cap: int = MAX_FRAMES) -> list[Binned]:
    n = len(rows)
    if n == 0:
        return []
    # Rolling window (owner 2026-12-09: "1 2 3 4 5 -> 12 23 34 45"): every frame
    # averages k consecutive subs holding FRAME_S of integration, and the window
    # slides ONE sub per frame.  Over the frame cap the window starts are spread
    # evenly, so frames still overlap and each still holds FRAME_S.
    exp = float(np.median([r.exptime for r in rows])) or 10.0
    k = max(1, min(n, int(math.ceil(FRAME_S / exp - 1e-6))))
    starts = list(range(0, n - k + 1))
    if len(starts) > cap:
        last = n - k
        starts = sorted({int(round(j * last / (cap - 1))) for j in range(cap)})
    chunks = [rows[i:i + k] for i in starts]
    out: list[Binned] = []
    for chunk in chunks:
        if not chunk:
            continue
        linear = np.mean([r.linear for r in chunk], axis=0)
        star = _comp_mean([r.star for r in chunk])
        comp = _comp_mean([_comp_mean(r.comps) for r in chunk])
        mjd = float(np.mean([r.mjd for r in chunk]))
        t = chunk[len(chunk) // 2].time_local
        out.append(Binned(t, mjd, linear, star, comp, len(chunk)))
    return out


def _frame_images(binned: list[Binned], st: dict) -> list[tuple[np.ndarray, dict]]:
    smed = _comp_mean([b.star for b in binned])
    cmed = _comp_mean([b.comp for b in binned])
    out = []
    for b in binned:
        img = (_apply_stretch(b.linear, st) * 255.0 + 0.5).astype(np.uint8)
        flux = 100.0 * b.star / smed if np.isfinite(smed) and smed else float("nan")
        comp = 100.0 * b.comp / cmed if np.isfinite(cmed) and cmed else float("nan")
        out.append((img, {"flux": None if not np.isfinite(flux) else round(float(flux), 2),
                          "comp": None if not np.isfinite(comp) else round(float(comp), 2),
                          "b": b}))
    return out


def _encode_webp(frames: list[np.ndarray], fps: int, quality: int) -> bytes:
    from PIL import Image
    imgs = [Image.fromarray(f, "RGB") for f in frames]
    buf = io.BytesIO()
    imgs[0].save(buf, "WEBP", save_all=True, append_images=imgs[1:],
                 duration=max(20, int(round(1000.0 / fps))), loop=0,
                 quality=int(quality), method=6, minimize_size=True)
    return buf.getvalue()


def _encode_webp_palette(frames: list[np.ndarray], fps: int, colors: int,
                         quality: int) -> bytes:
    from PIL import Image
    imgs = [Image.fromarray(f, "RGB").quantize(colors=int(colors),
                                               method=Image.Quantize.MEDIANCUT)
            for f in frames]
    buf = io.BytesIO()
    imgs[0].save(buf, "WEBP", save_all=True, append_images=imgs[1:],
                 duration=max(20, int(round(1000.0 / fps))), loop=0,
                 quality=int(quality), method=6, minimize_size=True)
    return buf.getvalue()


def _encode_gif(frames: list[np.ndarray], fps: int, colors: int) -> bytes:
    from PIL import Image
    imgs = [Image.fromarray(f, "RGB").quantize(colors=int(colors),
                                               method=Image.Quantize.MEDIANCUT)
            for f in frames]
    buf = io.BytesIO()
    imgs[0].save(buf, "GIF", save_all=True, append_images=imgs[1:],
                 duration=max(20, int(round(1000.0 / fps))), loop=0,
                 optimize=True, disposal=1)
    return buf.getvalue()


def encode_best(frames: list[np.ndarray], fps: int) -> tuple[bytes, str]:
    best: tuple[bytes, str] | None = None
    try:
        for q in (90, 80, 70, 55, 35, 20, 10, 4, 0):
            b = _encode_webp(frames, fps, q)
            if len(b) <= HARD_CAP:
                # Highest quality under the cap wins (the old loop kept the
                # SMALLEST file, which smeared the star to half brightness).
                return b, "webp"
            if best is None or len(b) < len(best[0]):
                best = (b, "webp")
    except Exception:  # noqa: BLE001 — a Pillow without WebP still gets a GIF
        pass
    # A small fixed palette is the owner's "couple of kb" direction and keeps
    # the star field smooth at tiny sizes; 16 colours is the floor that still
    # preserves the star's colour instead of posterising it away.
    try:
        for colors in (32, 16, 8):
            for q in (10, 0):
                b = _encode_webp_palette(frames, fps, colors, q)
                if best is None or len(b) < len(best[0]):
                    best = (b, "webp")
    except Exception:  # noqa: BLE001
        pass
    try:
        for colors in (64, 32, 16):
            b = _encode_gif(frames, fps, colors)
            if best is None or len(b) < len(best[0]):
                best = (b, "gif")
    except Exception:  # noqa: BLE001
        pass
    if best is None:
        raise RuntimeError("could not encode an animated WebP or GIF")
    return best


def _maybe_mp4(frames: list[np.ndarray], out_base: Path, fps: int) -> None:
    exe = shutil.which("ffmpeg")
    if not exe or not frames:
        return
    try:
        h, w = frames[0].shape[:2]
        raw = b"".join(np.ascontiguousarray(f, dtype=np.uint8).tobytes() for f in frames)
        subprocess.run([exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                        "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-an",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out_base) + ".mp4"],
                       input=raw, capture_output=True, timeout=180)
    except Exception:  # noqa: BLE001 — the MP4 is a bonus, never a requirement
        pass


def _render_caps(rows: list[Row], fps: int) -> tuple[list[Binned], list[np.ndarray], list[dict], dict, bytes, str]:
    """Keep the most frames that fit the hard cap; the target is a preference."""
    best = None
    for cap in (MAX_FRAMES, 100, 84, 72, 60, 48):
        binned = bin_rows(rows, cap)
        if not binned:
            continue
        # ONE stretch for every frame, solved for a SINGLE frame's noise (median of
        # the per-frame solves).  Solving it on the median of all frames put the
        # black point at a noiseless sky and a 10x steeper midtone, which made a
        # 40 s frame look 2.5x noisier than the telescope's own view of one sub.
        per = [_solve_stretch(b.linear) for b in binned]
        st = {key: round(float(np.median([x[key] for x in per])), 8) for key in ('black', 'white', 'm')}
        st['sky_target'] = SKY_TARGET
        images = _frame_images(binned, st)
        frames = [x[0] for x in images]
        data = [x[1] for x in images]
        blob, ext = encode_best(frames, fps)
        if best is None or len(blob) < len(best[4]):
            best = (binned, frames, data, st, blob, ext)
        if len(blob) <= HARD_CAP:
            return binned, frames, data, st, blob, ext
    if best is None:
        raise RuntimeError("no frames to encode")
    return best


def _video_json(target: str, star: dict, window: dict, transit: dict, rows: list[Binned],
                data: list[dict], st: dict, fps: int, size: int, ext: str,
                factors: list[float] | None, kind: str, title: str, subtitle: str,
                planet: str | None, signature: str) -> dict:
    frames = []
    for b, d in zip(rows, data):
        frames.append({
            "time": iso_local(b.time_local),
            "time_utc": iso_utc_from_mjd(b.mjd),
            "mjd": round(float(b.mjd), 6),
            "flux": d["flux"],
            "comp": d["comp"],
            "n_subs": int(b.n_subs),
        })
    return {
        "target": target,
        "target_name": target_name(target),
        "star": {"sid": star.get("sid"), "name": star.get("name"),
                 "ra": round(float(star["ra"]), 7), "dec": round(float(star["dec"]), 7),
                 "g": star.get("g")},
        "host_id": str(star.get("sid") or _safe_name(star.get("name") or "star")),
        "sid": str(star.get("sid")) if star.get("sid") else None,
        "kind": kind,
        "title": title,
        "subtitle": subtitle,
        "planet": planet,
        "window": window,
        "transit": transit,
        "size": int(size),
        "aperture_px": 6,
        "fps": int(fps),
        "duration_s": round(len(frames) / float(max(fps, 1)), 2),
        "n_frames": len(frames),
        "stretch": st,
        "colour_factors": factors,
        "signature": signature,
        "frames": frames,
    }


def _signature(target: str, star: dict, window: dict, size: int, subs: list[Path]) -> str:
    h = hashlib.sha1()
    h.update(json.dumps({"target": target, "sid": star.get("sid"),
                         "ra": round(float(star["ra"]), 7), "dec": round(float(star["dec"]), 7),
                         "window": window, "size": int(size),
                         "frame_s": FRAME_S, "enc": 3}, sort_keys=True).encode("utf-8"))
    for p in subs:
        try:
            st = p.stat()
            h.update(f"{p.name}:{st.st_size}:{int(st.st_mtime)}".encode("utf-8"))
        except OSError:
            h.update(p.name.encode("utf-8"))
    return h.hexdigest()


# ── index files for the app ───────────────────────────────────────────────
def _tag_verdict(target, sid) -> tuple[str | None, str | None]:
    """The vetting verdict (e.g. not_transit: the whole field dimmed) for the app."""
    for tc in ((_json(DATA / f"tags_{target}.json") or {}).get("tags") or {}).get("transit_candidate") or []:
        if str(tc.get("id")) == str(sid):
            return tc.get("verdict"), tc.get("verdict_text")
    return None, None


def _video_entry_from_json(doc: dict, path: Path) -> dict:
    video = doc.get("video") or {}
    verdict, verdict_text = _tag_verdict(doc.get("target"), doc.get("sid"))
    return {
        "verdict": verdict, "verdict_text": verdict_text,
        "target": doc.get("target"), "target_name": doc.get("target_name"),
        "sid": doc.get("sid"), "host_id": doc.get("host_id"),
        "star_name": (doc.get("star") or {}).get("name"),
        "title": doc.get("title"), "subtitle": doc.get("subtitle"),
        "kind": doc.get("kind"), "planet": doc.get("planet"),
        "date": video.get("date"), "file": video.get("file"),
        "json": video.get("json"), "n_frames": doc.get("n_frames"),
        "fps": doc.get("fps"), "duration_s": doc.get("duration_s"),
        "size_bytes": video.get("size_bytes"), "missing": bool(video.get("missing")),
        "reason": video.get("reason"),
    }


def write_indexes() -> None:
    all_videos = []
    for tdir in sorted(TL_DIR.glob("*")) if TL_DIR.exists() else []:
        if not tdir.is_dir() or tdir.name.startswith("_"):
            continue
        entries = []
        for j in sorted(tdir.glob("*.json")):
            if j.name == "index.json":
                continue
            doc = _json(j) or {}
            if doc.get("target"):
                entries.append(_video_entry_from_json(doc, j))
        entries.sort(key=lambda e: (str(e.get("date") or ""), str(e.get("sid") or "")))
        C.write_json(tdir / "index.json", {
            "target": tdir.name, "target_name": target_name(tdir.name),
            "generated_utc": C.Time.now().isot, "videos": entries,
        })
        all_videos.extend(entries)
    C.write_json(TL_DIR / "index.json", {
        "generated_utc": C.Time.now().isot, "videos": all_videos,
    })

    all_hosts = []
    for tdir in sorted(HOST_DIR.glob("*")) if HOST_DIR.exists() else []:
        if not tdir.is_dir():
            continue
        idx = _json(tdir / "index.json") or {}
        for h in idx.get("hosts") or []:
            all_hosts.append(h)
    C.write_json(HOST_DIR / "index.json", {
        "generated_utc": C.Time.now().isot, "hosts": all_hosts,
    })


def _index_exists_for(target: str, host_id: str) -> bool:
    idx = _json(TL_DIR / target / "index.json") or {}
    for v in idx.get("videos") or []:
        if str(v.get("host_id")) == str(host_id) and not v.get("missing"):
            return True
    return False


# ── one video ─────────────────────────────────────────────────────────────
def build_video(target: str, star: dict, start_local: datetime, end_local: datetime,
                pad_min: float, size: int, kind: str, title: str, subtitle: str,
                planet: str | None = None, transit: dict | None = None,
                force: bool = False, quiet_skip: bool = False) -> dict | None:
    pad = timedelta(minutes=float(pad_min))
    w0 = start_local - pad
    w1 = end_local + pad
    window = {"start_local": iso_local(w0), "end_local": iso_local(w1),
              "start_utc": iso_utc_from_mjd(mjd_from_local(w0)),
              "end_utc": iso_utc_from_mjd(mjd_from_local(w1)),
              "start_mjd": round(mjd_from_local(w0), 6),
              "end_mjd": round(mjd_from_local(w1), 6),
              "pad_min": float(pad_min)}
    subs = list_subs(target, w0, w1)
    host_id = str(star.get("sid") or _safe_name(star.get("name") or "star"))
    sig = _signature(target, star, window, size, subs)
    date = start_local.date().isoformat()
    out_dir = TL_DIR / target
    C._mkdir(out_dir)
    base = out_dir / f"{_safe_name(host_id)}_{date}"

    if not subs:
        doc = {
            "target": target, "target_name": target_name(target),
            "star": {"sid": star.get("sid"), "name": star.get("name")},
            "host_id": host_id, "sid": star.get("sid"), "kind": kind,
            "title": title, "subtitle": subtitle, "planet": planet,
            "window": window, "transit": transit or {},
            "video": {"file": None, "json": f"{base.name}.json", "date": date,
                      "size_bytes": 0, "missing": True,
                      "reason": "No subs for this star in the measured window."},
            "n_frames": 0, "fps": 0, "duration_s": 0,
        }
        C.write_json(base.with_suffix(".json"), doc)
        write_indexes()
        print(f"! {target} {host_id} {date}: no subs in {iso_local(w0)} .. {iso_local(w1)}", flush=True)
        return doc

    existing = _json(base.with_suffix(".json")) or {}
    ev = existing.get("video") or {}
    if (not force and existing.get("signature") == sig and ev.get("file")
            and (out_dir / str(ev["file"])).exists()):
        if not quiet_skip:
            print(f"= {target} {host_id} {date}: up to date ({ev.get('file')})", flush=True)
        write_indexes()
        return existing

    factors = master_colour_factors(target)
    comps = choose_comparisons(target, star, {str(star.get("sid") or "")})
    try:
        wcs = master_wcs(target)
    except Exception as e:  # noqa: BLE001
        print(f"! {target}: no master WCS ({e})", flush=True)
        return None
    transit = transit or {"ingress_mjd": mjd_from_local(start_local),
                          "egress_mjd": mjd_from_local(end_local),
                          "predicted": False, "label": "dip window"}
    rows: list[Row] = []
    n = len(subs)
    for i, sub in enumerate(subs, 1):
        M = get_transform(target, sub)
        if M is not None:
            try:
                row = process_sub(target, sub, M, star, comps, wcs, size, factors)
                if row is not None:
                    rows.append(row)
            except Exception as e:  # noqa: BLE001 — one bad sub must not kill the video
                print(f"  ! {sub.name}: {type(e).__name__}: {e}", flush=True)
        if i % max(1, n // 10) == 0 or i == n:
            _progress(100.0 * i / max(n, 1), f"{target} {host_id} {i}/{n}")
    if not rows:
        print(f"! {target} {host_id} {date}: no usable frames", flush=True)
        return None
    n_fr = min(len(bin_rows(rows)), MAX_FRAMES)
    fps = max(8, min(12, int(round(n_fr / 12.0))))
    binned, frames, data, st, blob, ext = _render_caps(rows, fps)
    out_path = base.with_suffix(f".{ext}")
    out_path.write_bytes(blob)
    # Remove a stale alternative format from an earlier run.
    for other in (base.with_suffix(".webp"), base.with_suffix(".gif")):
        if other != out_path and other.exists():
            try:
                other.unlink()
            except OSError:
                pass
    _maybe_mp4(frames, base, fps)
    doc = _video_json(target, star, window, transit, binned, data, st, fps, size, ext,
                      factors, kind, title, subtitle, planet, sig)
    doc["video"] = {
        "file": out_path.name, "json": f"{base.name}.json", "date": date,
        "size_bytes": int(out_path.stat().st_size), "format": ext,
        "size_kb": round(out_path.stat().st_size / 1024.0, 1),
        "missing": False,
    }
    C.write_json(base.with_suffix(".json"), doc)
    write_indexes()
    print(f"{target} {host_id} {date}: {len(frames)} frames, {fps} fps, "
          f"{out_path.stat().st_size / 1024.0:.1f} KB -> {out_path.relative_to(ROOT)}", flush=True)
    return doc


# ── Barebones still crops of transit hosts ────────────────────────────────
def _master_crop(path: Path, ra: float, dec: float, size: int) -> np.ndarray | None:
    with fits.open(path, memmap=True, ignore_missing_end=True) as hd:
        d = hd[0].data
        w = WCS(hd[0].header).celestial
        try:
            x, y = w.world_to_pixel_values(float(ra), float(dec))
        except Exception:  # noqa: BLE001
            return None
        if d.ndim == 3:
            H, W = int(d.shape[1]), int(d.shape[2])
        else:
            H, W = int(d.shape[0]), int(d.shape[1])
        x0 = int(round(float(x) - size / 2.0))
        y0 = int(round(float(y) - size / 2.0))
        x0 = max(0, min(x0, W - size))
        y0 = max(0, min(y0, H - size))
        if d.ndim == 3:
            a = np.array(d[:3, y0:y0 + size, x0:x0 + size], dtype=np.float32)
        else:
            a = np.array(d[y0:y0 + size, x0:x0 + size], dtype=np.float32)
    if a.ndim == 2:
        a = np.repeat(a[None, ...], 3, axis=0)
    if a.shape[0] < 3:
        a = np.repeat(a[:1], 3, axis=0)
    rgb = np.moveaxis(a[:3], 0, -1)
    mx = float(np.nanmax(rgb)) if rgb.size else 0.0
    if mx > 1.5:
        rgb = rgb / 65535.0
    return np.clip(rgb, 0, None).astype(np.float32)


def _still_from_rgb(rgb: np.ndarray, size: int) -> tuple[np.ndarray, dict]:
    # Barebones on the master crop: background plane, sky neutral colour, one
    # global stretch to sky 0.20.  The master is already calibrated, so the
    # colour calibration is the measured sky neutralisation of this crop.
    lum = rgb.mean(axis=-1)
    mask = lum <= np.percentile(lum, 60.0)
    xs, ys = np.nonzero(mask)
    xs = xs.astype(np.float32)
    ys = ys.astype(np.float32)
    out = np.empty_like(rgb)
    for c in range(3):
        vals = rgb[..., c][mask]
        coef = _plane_fit(vals, xs, ys)
        yy, xx = np.mgrid[0:rgb.shape[0], 0:rgb.shape[1]]
        out[..., c] = rgb[..., c] - (coef[0] + coef[1] * xx + coef[2] * yy)
    med = [float(np.median(out[..., c][mask])) for c in range(3)]
    g = med[1]
    fac = [g / v if v > 1e-6 else 1.0 for v in med]
    for c in range(3):
        out[..., c] *= float(np.clip(fac[c], 0.35, 2.8))
    st = _solve_stretch(out)
    img = (_apply_stretch(out, st) * 255.0 + 0.5).astype(np.uint8)
    return img, st


def build_host_crops(target: str) -> dict:
    tags = _json(DATA / f"tags_{target}.json") or {}
    hosts: list[dict] = []
    seen: set[str] = set()
    for tc in (tags.get("tags") or {}).get("transit_candidate") or []:
        sid = str(tc.get("id"))
        if sid in seen:
            continue
        seen.add(sid)
        names = str(tc.get("id"))
        hosts.append({"id": sid, "sid": sid, "name": f"Gaia DR3 {names}",
                      "verdict": tc.get("verdict"), "verdict_text": tc.get("verdict_text"),
                      "kind": "transit_candidate", "ra": float(tc["ra"]),
                      "dec": float(tc["dec"]), "g": tc.get("g"),
                      "title": f"{target_name(target)} transit candidate",
                      "subtitle": f"Gaia DR3 {names}",
                      "date": (iso_local(local_from_mjd(float(tc["start_mjd"]))) or "")[:10]
                      if tc.get("start_mjd") else None})
    kt = _json(DATA / "known_transits.json") or {}
    reg = target_registry().get(target)
    if reg and kt.get("planets"):
        cat = catalogue(target)
        for p in kt["planets"]:
            try:
                sep = _haversine_deg(reg["ra"], reg["dec"], float(p["ra"]), float(p["dec"]))
            except (TypeError, ValueError):
                continue
            if sep > FIELD_RADIUS_DEG:
                continue
            host = str(p.get("hostname") or p.get("pl_name"))
            if host in seen:
                continue
            seen.add(host)
            sid = _catalogue_sid_near(cat, float(p["ra"]), float(p["dec"]), 3.0)
            hosts.append({"id": host, "sid": sid, "name": host, "kind": "known_host",
                          "ra": float(p["ra"]), "dec": float(p["dec"]),
                          "g": p.get("mag"), "planet": p.get("pl_name"),
                          "period_d": p.get("pl_orbper"),
                          "depth_pct": p.get("depth_pct"),
                          "title": f"{host} — {p.get('pl_name')}",
                          "subtitle": "Known transit host star"})
    if not hosts:
        return {"target": target, "target_name": target_name(target), "hosts": []}
    try:
        mp = C.master_path(target)
    except Exception:  # noqa: BLE001
        return {"target": target, "target_name": target_name(target), "hosts": []}
    out_dir = HOST_DIR / target
    C._mkdir(out_dir)
    made = []
    for h in hosts:
        try:
            rgb = _master_crop(mp, h["ra"], h["dec"], 96)
            if rgb is None:
                continue
            img, st = _still_from_rgb(rgb, 96)
            fname = f"{_safe_name(h['id'])}.jpg"
            from PIL import Image
            Image.fromarray(img, "RGB").save(out_dir / fname, "JPEG", quality=90)
            h = dict(h)
            h.update({"file": fname, "size": 96, "stretch": st,
                      "target": target, "target_name": target_name(target)})
            made.append(h)
        except Exception as e:  # noqa: BLE001 — a still is decoration, never fatal
            print(f"! host crop {target} {h.get('id')}: {type(e).__name__}: {e}", flush=True)
    doc = {"target": target, "target_name": target_name(target),
           "generated_utc": C.Time.now().isot, "hosts": made}
    C.write_json(out_dir / "index.json", doc)
    return doc


# ── auto discovery ────────────────────────────────────────────────────────
def _auto_candidates(target: str) -> list[tuple[dict, datetime, datetime, dict]]:
    tags = _json(DATA / f"tags_{target}.json") or {}
    out = []
    for tc in (tags.get("tags") or {}).get("transit_candidate") or []:
        if tc.get("start_mjd") is None:
            continue
        start = local_from_mjd(float(tc["start_mjd"]))
        end = start + timedelta(hours=float(tc.get("duration_h") or 1.0))
        try:
            star = lookup_star(target, str(tc.get("id")))
        except SystemExit:
            star = {"sid": str(tc.get("id")), "ra": float(tc["ra"]), "dec": float(tc["dec"]),
                    "g": tc.get("g"), "name": f"Gaia DR3 {tc.get('id')}"}
        transit = {"ingress_mjd": round(mjd_from_local(start), 6),
                   "egress_mjd": round(mjd_from_local(end), 6),
                   "ingress_local": iso_local(start), "egress_local": iso_local(end),
                   "predicted": False, "label": "dip window",
                   "depth_pct": tc.get("depth_pct"), "significance": tc.get("significance")}
        out.append((star, start, end, transit))
    return out


def _auto_past_windows(target: str | None) -> list[tuple[str, dict, datetime, datetime, dict]]:
    doc = _json(DATA / "past_transits.json") or {}
    out = []
    for m in doc.get("matches") or []:
        tid = str(m.get("target_id"))
        if target and tid != target:
            continue
        if m.get("window_source") not in ("subs", None) and not m.get("night_subs"):
            continue
        if not m.get("ingress_mjd") or not m.get("egress_mjd"):
            continue
        start = local_from_mjd(float(m["ingress_mjd"]))
        end = local_from_mjd(float(m["egress_mjd"]))
        spec = str(m.get("gaia_id")) if m.get("gaia_id") else f"{m['host_ra']},{m['host_dec']}"
        try:
            star = lookup_star(tid, spec)
        except SystemExit:
            star = {"sid": m.get("gaia_id"), "ra": float(m["host_ra"]),
                    "dec": float(m["host_dec"]), "g": m.get("host_mag"),
                    "name": str(m.get("hostname") or "host")}
        star = dict(star)
        star["name"] = str(m.get("hostname") or star.get("name") or "host")
        transit = {"ingress_mjd": float(m["ingress_mjd"]), "egress_mjd": float(m["egress_mjd"]),
                   "ingress_local": iso_local(start), "egress_local": iso_local(end),
                   "predicted": True, "label": f"{m.get('planet')} predicted transit",
                   "planet": m.get("planet")}
        out.append((tid, star, start, end, transit))
    return out


def auto(target: str | None = None, force: bool = False) -> int:
    reg = target_registry()
    if target:
        targets = [target]
    else:
        targets = sorted({p.stem.replace("tags_", "") for p in DATA.glob("tags_*.json")})
        targets += [t for t in reg if t not in targets]
    made = 0
    # Host stills first: cheap, and every target with a host gets one.
    for tid in (targets if target else sorted(set(targets))):
        try:
            d = build_host_crops(tid)
            made += len(d.get("hosts") or [])
        except Exception as e:  # noqa: BLE001 — one target never stops --auto
            print(f"! host crops {tid}: {type(e).__name__}: {e}", flush=True)
    write_indexes()
    seen: set[tuple[str, str, str]] = set()
    for tid in targets:
        for star, start, end, transit in _auto_candidates(tid):
            key = (tid, str(star.get("sid")), start.date().isoformat())
            if key in seen:
                continue
            seen.add(key)
            try:
                doc = build_video(tid, star, start, end, 60.0, 96,
                                  "transit_candidate",
                                  f"{target_name(tid)} transit candidate",
                                  star.get("name") or f"Gaia DR3 {star.get('sid')}",
                                  None, transit, force=force)
                made += 1 if doc else 0
            except Exception as e:  # noqa: BLE001
                print(f"! timelapse {tid} {star.get('sid')}: {type(e).__name__}: {e}", flush=True)
    for tid, star, start, end, transit in _auto_past_windows(target):
        key = (tid, str(star.get("sid") or star.get("name")), start.date().isoformat())
        if key in seen:
            continue
        seen.add(key)
        try:
            doc = build_video(tid, star, start, end, 60.0, 96, "known_host",
                              f"{tid.upper()} — {transit.get('planet') or star.get('name')}",
                              star.get("name") or "Known transit host",
                              transit.get("planet"), transit, force=force)
            made += 1 if doc else 0
        except Exception as e:  # noqa: BLE001
            print(f"! timelapse {tid} {star.get('sid')}: {type(e).__name__}: {e}", flush=True)
    write_indexes()
    print(f"timelapse auto: {made} item(s) written or checked", flush=True)
    return 0


# ── self-test: a synthetic 1.0 % box dip over 120 frames ──────────────────
def selftest() -> int:
    rng = np.random.default_rng(20261209)
    size = 96
    n = 120
    start = datetime(2026, 1, 1, 0, 0, 0)
    yy, xx = np.mgrid[0:size, 0:size]
    star_x, star_y = 48.5, 48.5
    sigma = 1.7
    star_profile = np.exp(-((xx - star_x) ** 2 + (yy - star_y) ** 2) / (2.0 * sigma ** 2))
    raw_rows: list[Row] = []
    # 120 frames over 3 h (90 s cadence); the 1 h box dip is frames 40..79,
    # so the median of the whole run is the un-dimmed baseline.
    for i in range(n):
        raw = 280.0 + rng.normal(0, 5.0, (size, size))
        amp = 5200.0
        if 40 <= i < 80:
            amp *= 0.99
        raw = raw + amp * star_profile
        raw = np.clip(raw, 0, 65535).astype(np.float32)
        linear, _fac, flux = barebones_linear(raw, (24.0, 24.0), [1.0, 1.0, 1.0])
        t = start + timedelta(seconds=90 * i)
        raw_rows.append(Row(t, mjd_from_local(t), linear, flux, [1000.0, 1000.0, 1000.0]))
    # The synthetic run is 3 h, so the 1 h dip runs from 01:00 to 02:00.
    transit = {"ingress_mjd": round(mjd_from_local(start + timedelta(minutes=60)), 6),
               "egress_mjd": round(mjd_from_local(start + timedelta(minutes=120)), 6),
               "ingress_local": iso_local(start + timedelta(minutes=60)),
               "egress_local": iso_local(start + timedelta(minutes=120)),
               "predicted": False, "label": "synthetic 1.0 % box dip"}
    fps = max(8, min(12, int(round(len(raw_rows) / 12.0))))
    binned, frames, data, st, blob, ext = _render_caps(raw_rows, fps)
    out_dir = TL_DIR / "_selftest"
    C._mkdir(out_dir)
    out = out_dir / f"synthetic_{ext}"
    out.write_bytes(blob)
    star = {"sid": "synthetic", "name": "Synthetic star", "ra": 0.0, "dec": 0.0, "g": 10.0}
    doc = _video_json("_selftest", star,
                      {"start_local": iso_local(start),
                       "end_local": iso_local(start + timedelta(seconds=90 * (n - 1)))},
                      transit, binned, data, st, fps, size, ext, [1.0, 1.0, 1.0],
                      "selftest", "Synthetic transit", "1.0 % box dip", None, "selftest")
    doc["video"] = {"file": out.name, "json": "synthetic.json", "date": "2026-01-01",
                    "size_bytes": int(out.stat().st_size), "format": ext,
                    "missing": False}
    C.write_json(out_dir / "synthetic.json", doc)
    fluxes = [f["flux"] for f in doc["frames"] if f.get("flux") is not None]
    if len(fluxes) < 10:
        print(f"FAIL selftest: only {len(fluxes)} flux points")
        return 1
    depth = 100.0 - float(np.percentile(fluxes, 5))
    in_dip = [f["flux"] for f in doc["frames"]
              if f.get("mjd") is not None
              and transit["ingress_mjd"] <= f["mjd"] <= transit["egress_mjd"]
              and f.get("flux") is not None]
    measured = 100.0 - float(np.median(in_dip)) if in_dip else depth
    ok_depth = abs(measured - 1.0) <= 0.30
    # Rolling FRAME_S window over 10 s synthetic subs: n - k + 1 frames.
    ok_frames = len(frames) == n - int(math.ceil(FRAME_S / 10.0 - 1e-6)) + 1
    size_kb = out.stat().st_size / 1024.0
    print(f"selftest: {len(frames)} frames, {fps} fps, {size_kb:.1f} KB, "
          f"dip {measured:.3f} % (want 1.0 +/- 0.3), json {len(doc['frames'])} frames", flush=True)
    if not (ok_depth and ok_frames):
        print(f"FAIL selftest: depth_ok={ok_depth} frames_ok={ok_frames}")
        return 1
    print("OK selftest")
    return 0


# ── CLI ───────────────────────────────────────────────────────────────────
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Render a Barebones transit timelapse from the subs.")
    ap.add_argument("target", nargs="?", default=None, help="target id, e.g. m31")
    ap.add_argument("--star", default=None, help="Gaia source id or ra,dec in degrees")
    ap.add_argument("--start", default=None, help="window start ISO (local unless it has a zone)")
    ap.add_argument("--end", default=None, help="window end ISO")
    ap.add_argument("--pad", type=float, default=60.0, help="baseline pad in minutes (default 60)")
    ap.add_argument("--size", type=int, default=96, help="raw crop size in pixels (default 96)")
    ap.add_argument("--auto", action="store_true", help="every transit candidate and past window with subs")
    ap.add_argument("--target", dest="only_target", default=None, help="limit --auto to one target")
    ap.add_argument("--selftest", action="store_true", help="synthetic 1.0 %% dip self-test")
    ap.add_argument("--force", action="store_true", help="re-render even when the sidecar signature matches")
    a = ap.parse_args(argv)

    if a.selftest:
        return selftest()
    if a.auto:
        return auto(a.only_target, force=a.force)
    if not a.target:
        ap.print_help()
        return 2
    if not a.star or not a.start or not a.end:
        ap.error("give --star and --start/--end, or use --auto / --selftest")
    target = str(a.target)
    try:
        star = lookup_star(target, a.star)
    except SystemExit as e:
        print(str(e), file=sys.stderr)
        return 2
    start = to_local_naive(parse_iso(a.start))
    end = to_local_naive(parse_iso(a.end))
    if end < start:
        start, end = end, start
    tag = None
    for tc in ((_json(DATA / f"tags_{target}.json") or {}).get("tags") or {}).get("transit_candidate") or []:
        if str(tc.get("id")) == str(star.get("sid")):
            tag = tc
            break
    title = (f"{target_name(target)} transit candidate" if tag
             else f"{target_name(target)} — {star.get('name')}")
    doc = build_video(target, star, start, end, a.pad, max(32, int(a.size)),
                      "transit_candidate" if tag else "custom", title,
                      star.get("name") or "Star",
                      None,
                      {"ingress_mjd": round(mjd_from_local(start), 6),
                       "egress_mjd": round(mjd_from_local(end), 6),
                       "ingress_local": iso_local(start), "egress_local": iso_local(end),
                       "predicted": False, "label": "transit window"},
                      force=a.force)
    return 0 if doc is not None else 1


if __name__ == "__main__":
    sys.exit(main())
