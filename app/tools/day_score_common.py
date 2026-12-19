"""Shared pieces for the Day Score calibration (owner 2026-12-08).

The Day Score is cached per night under `data/day_scores/<night>.json`; the
deposit's subs later say what the sky was really like.  This module holds the
definitions both tools must agree on:

  * a sub's LOCAL capture time comes from its filename (the Seestar writes the
    local clock there; DATE-OBS in the header is UTC),
  * an observing night is the evening date, so a frame at 01:30 belongs to the
    previous evening's forecast (the app logs the night the same way: date - 12 h),
  * the Day Score's prior cloud -> ceiling curve (the same points as
    `cloudCeiling()` in web/app.js),
  * reading the forecast snapshots, the Science per-sub records and the cloud
    gate's per-frame verdicts.

PRIVACY: nothing here reads a header.  The few callers that need DATE-OBS (only
for a frame whose name has no timestamp) go through tools/science/common.py
`allowed_header()`, which returns the twelve allowed keys and never SITELAT or
SITELONG.  Nothing here knows or writes a location.
"""
from __future__ import annotations

import json
import math
import re
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DAY_SCORES = ROOT / "data" / "day_scores"

# The Day Score's cloud ceiling, exactly the P points in web/app.js
# cloudCeiling(): cloud cover (%) -> the most an hour can score.
CLOUD_POINTS = ((10, 100), (25, 60), (40, 40), (60, 20), (80, 5), (100, 0))
KNOTS = (0, 10, 25, 40, 60, 80, 100)

# Model lineup, in the app's order.  The primary Open-Meteo best_match is its
# own vote; the four ensembles are the independent agencies.
MODELS = ("primary", "gfs_global", "icon_seamless", "ecmwf_ifs025", "meteofrance_seamless")

# The name is the Seestar's local-time record:
#   Light_<target>_<exposure>s_<FILTER>_YYYYMMDD-HHMMSS.fit
# A mosaic adds "mosaic_" before the target.  Anything else (the handful of
# "Magnitude_..." frames) is not an ordinary sub and is skipped.
SUB_RE = re.compile(
    r"^(?:Light_)(?:mosaic_)?(?P<target>.+?)_(?P<exp>[0-9.]+)s_"
    r"(?P<filter>IRCUT|LP)_(?P<ts>\d{8}-\d{6})\.fit$",
    re.IGNORECASE,
)
NIGHT_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


# ── small JSON helpers ──────────────────────────────────────────────
def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(path: Path, doc) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8", newline="\n")
    tmp.replace(path)


def iso_now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


# ── the Day Score's scale ───────────────────────────────────────────
def cloud_ceiling(cc: float) -> float:
    """The prior forecast-cloud -> expected-score map (app.js cloudCeiling)."""
    P = CLOUD_POINTS
    if not (cc > P[0][0]):
        return 100.0
    for i in range(1, len(P)):
        if cc <= P[i][0]:
            (x0, y0), (x1, y1) = P[i - 1], P[i]
            return y0 + (y1 - y0) * (cc - x0) / (x1 - x0)
    return 0.0


def interp_points(points, x: float) -> float:
    """Piecewise-linear interpolation over [[x, y], ...] sorted by x."""
    if not points:
        return 0.0
    if x <= points[0][0]:
        return float(points[0][1])
    for i in range(1, len(points)):
        x0, y0 = points[i - 1]
        x1, y1 = points[i]
        if x <= x1:
            if x1 == x0:
                return float(y1)
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return float(points[-1][1])


def prior_map() -> list[list[float]]:
    return [[float(x), float(cloud_ceiling(x))] for x in KNOTS]


# ── sub names and nights ────────────────────────────────────────────
def parse_sub_name(name: str) -> dict | None:
    """Target token, filter, exposure and LOCAL capture time from a sub name."""
    m = SUB_RE.match(Path(str(name)).name)
    if not m:
        return None
    try:
        dt = datetime.strptime(m.group("ts"), "%Y%m%d-%H%M%S")
    except ValueError:
        return None
    return {
        "target_token": m.group("target").strip(),
        "filter": m.group("filter").upper(),
        "exptime": float(m.group("exp")),
        "dt": dt,
        "name": Path(str(name)).name,
    }


def night_of(dt: datetime) -> str:
    """The observing night's evening date: a 01:30 frame is last night's."""
    return (dt - timedelta(hours=12)).date().isoformat()


def hour_of(dt: datetime) -> str:
    """The local clock hour, the same key Open-Meteo's hourly times use."""
    return dt.strftime("%Y-%m-%dT%H:00")


def parse_hour_key(text: str) -> datetime | None:
    if not text:
        return None
    s = str(text)
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(s).replace(tzinfo=None)
    except ValueError:
        return None


# ── snapshots ───────────────────────────────────────────────────────
def snapshot_local_time(snap: dict) -> datetime | None:
    """fetchedAt is Date.now() ms (an absolute instant); show it in local time."""
    try:
        ms = float(snap.get("fetchedAt") or 0)
    except (TypeError, ValueError):
        return None
    if ms <= 0:
        return None
    return datetime.fromtimestamp(ms / 1000.0)


def last_snapshot_before(snapshots: list, first_sub: datetime) -> dict | None:
    """The last forecast the app had cached before that night's first sub."""
    best, best_t = None, None
    for snap in snapshots or []:
        t = snapshot_local_time(snap)
        if t is None or t >= first_sub:
            continue
        if best is None or t > best_t:
            best, best_t = snap, t
    return best


def forecast_before_dusk(snapshots: list, night: str, dusk_hour: int = 18) -> dict | None:
    """The forecast a night is judged by: the last snapshot before dusk.

    If the app was first opened after dusk, the earliest snapshot of that
    evening is still the forecast the observer saw when planning; if there is
    no snapshot on the evening date at all, the last snapshot in the file.
    """
    on_night, before = [], []
    for snap in snapshots or []:
        t = snapshot_local_time(snap)
        if t is None:
            continue
        if t.date().isoformat() == night:
            on_night.append((t, snap))
            if t.hour < dusk_hour:
                before.append((t, snap))
    if before:
        return max(before, key=lambda p: p[0])[1]
    if on_night:
        return min(on_night, key=lambda p: p[0])[1]
    if snapshots:
        return snapshots[-1]
    return None


# ── input readers ───────────────────────────────────────────────────
def target_name_map(root: Path = ROOT) -> dict:
    """siril target id -> the name the Seestar writes (M 31, NGC 7000 ...)."""
    out = {}
    idx = read_json(Path(root) / "data" / "science" / "index.json", {}) or {}
    for z in idx.get("targets") or []:
        if z.get("id") and z.get("name"):
            out[str(z["id"])] = str(z["name"])
    return out


def load_science_subs(root: Path = ROOT) -> dict[str, dict]:
    """Every per-sub Science record, keyed by sub filename.

    `data/science/subs_<id>.json` is the compact aggregate written by
    target_data.py; records without `ok` are not usable as measurements.
    """
    out: dict[str, dict] = {}
    for p in sorted((Path(root) / "data" / "science").glob("subs_*.json")):
        doc = read_json(p, {}) or {}
        tid = str(doc.get("id") or doc.get("target") or p.stem[5:])
        for s in doc.get("subs") or []:
            name = s.get("sub")
            if not name or not s.get("ok", True):
                continue
            parse = parse_sub_name(name)
            if not parse:
                continue
            fw = s.get("fwhm")
            if not isinstance(fw, (int, float)):
                fw = s.get("fwhm_med")
            zp = s.get("zp")
            out[name] = {
                "name": name,
                "target": tid,
                "target_token": parse["target_token"],
                "filter": (s.get("filter") or parse["filter"]).upper(),
                "dt": parse["dt"],
                "night": night_of(parse["dt"]),
                "hour": hour_of(parse["dt"]),
                "zp": float(zp) if isinstance(zp, (int, float)) and math.isfinite(zp) else None,
                "fwhm": float(fw) if isinstance(fw, (int, float)) and math.isfinite(fw) and fw > 0 else None,
                "stars": None,
                "source": "science",
            }
    return out


def load_cloud_cache(root: Path = ROOT) -> dict[str, dict]:
    """The cloud gate's cached per-frame measurements, keyed by sub filename."""
    cache = read_json(Path(root) / "data" / "deposit_logs" / "cloud_cache.json", {}) or {}
    out: dict[str, dict] = {}
    for key, row in cache.items():
        name = str(key).split("|", 1)[0]
        if not name or name in out or not isinstance(row, dict):
            continue
        parse = parse_sub_name(name)
        if not parse:
            continue
        stars = row.get("stars")
        out[name] = {
            "name": name,
            "target": None,
            "target_token": parse["target_token"],
            "filter": (row.get("filter") or parse["filter"]).upper(),
            "dt": parse["dt"],
            "night": night_of(parse["dt"]),
            "hour": hour_of(parse["dt"]),
            "zp": None,
            "fwhm": None,
            "stars": float(stars) if isinstance(stars, (int, float)) and stars > 0 else None,
            "source": "cloud-cache",
        }
    return out


def load_cloud_verdicts(root: Path = ROOT) -> dict[str, str]:
    """Per-frame cloud-gate verdict by sub filename: 'reject', 'rescue' or 'clear'.

    Only frames the gate names are in the lists; a frame it never judged has no
    entry and is treated as clear (its measured transparency still carries the
    evidence).  `_cloud.json` is written by detect_cloud_frames.py.
    """
    out: dict[str, str] = {}
    for p in sorted((Path(root) / "siril").glob("*/output/*_cloud.json")):
        doc = read_json(p, {}) or {}
        for name in doc.get("rescued") or []:
            out[str(name)] = "rescue"
        for name in doc.get("rejected") or []:
            out[str(name)] = "reject"
    return out


def raw_sub_paths(root: Path = ROOT) -> list[Path]:
    """The staged subs on disk (names carry the local time)."""
    return sorted((Path(root) / "siril").glob("*/subs/*.fit"))


# ── summary for the Science calendar ────────────────────────────────
def write_summary(root: Path = ROOT) -> dict:
    """data/day_scores/summary.json: forecast and measured beside each day.

    The calendar only needs one number per night.  The forecast is the last
    snapshot before dusk; the measured score is the night's hourly mean.
    """
    d = Path(root) / "data" / "day_scores"
    nights = {}
    for p in sorted(d.glob("20*.json")):
        doc = read_json(p, {}) or {}
        night = str(doc.get("night") or p.stem)
        if not NIGHT_RE.match(night):
            continue
        snap = forecast_before_dusk(doc.get("snapshots") or [], night)
        measured = doc.get("measured") or {}
        fc = None
        if snap:
            try:
                fc = round(float((snap.get("headline") or {}).get("score")))
            except (TypeError, ValueError):
                fc = None
        ms = measured.get("score")
        ms = round(float(ms)) if isinstance(ms, (int, float)) else None
        if fc is None and ms is None:
            continue
        nights[night] = {
            "forecast": fc,
            "measured": ms,
            "forecast_at": (snap or {}).get("loggedAt"),
            "n_subs": measured.get("n_subs"),
            "clear_frac": (round(float(measured["clear_frac"]), 4)
                           if isinstance(measured.get("clear_frac"), (int, float)) else None),
            "hours": len(measured.get("hours") or []),
        }
    cal = read_json(d / "calibration.json", None)
    summary = {
        "updated": iso_now(),
        "calibration": ({"nights_used": cal.get("nights_used"), "k": cal.get("k"),
                         "weights": cal.get("weights"), "updated": cal.get("updated")}
                        if isinstance(cal, dict) else None),
        "nights": nights,
    }
    write_json(d / "summary.json", summary)
    return summary
