#!/usr/bin/env python3
"""
Local server for the Astrophotography Album.

Behaves like `python3 -m http.server`, with one addition:
requests to /horizons-api?... are proxied to https://ssd.jpl.nasa.gov/api/horizons.api
(JPL Horizons doesn't send CORS headers, so the browser can't call it directly).
"""

from __future__ import annotations
import hashlib
import hmac
import http.server
import ipaddress
import json
import secrets
import math
import os
import re
import shutil
import socket
import socketserver
import subprocess
import sys
import tempfile
import datetime as _dt
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# On networks that intercept TLS (corporate proxies), Python's bundled cert
# store rejects the Horizons upstream. truststore delegates verification to
# the OS trust store, which knows the interception CA. Optional — everything
# but the Horizons proxy works without it.
try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

# Owner 2026-12-17: "We should design the app to be non intrusive so the loading part should not steal screen focus (it
# also spawns a bunch of terminals which then close without using a proper loading bar), and then while it is working
# it should throttle." Inside Start Album.exe this server has no console, so every console program it started (python,
# git, siril-cli, powershell) opened a console window of its own, and a window that opens takes the focus. Every child
# now starts with no window (unless it asked for a console on purpose) and at below-normal priority, which its own
# children inherit; while another program fills the screen (a game) the whole tree drops to idle CPU and low disk
# priority (_throttle_loop, started with the server).
QUIET_FLAGS = {"no_window": 0x08000000, "below_normal": 0x00004000, "new_console": 0x00000010,
               "any_priority": 0x00000020 | 0x00000040 | 0x00000080 | 0x00000100 | 0x00004000 | 0x00008000}
_JOB = {"handle": None, "priority": None}


def _job_priority(priority: int) -> bool:
    """Owner 2026-12-17: "make sure the APP is contained". Every program the server starts goes into ONE Windows job,
    whose priority-class limit holds the whole tree there -- also a program that asks for normal priority itself
    (siril-cli starts gdbus.exe at normal, measured 12-17; inheritance alone missed it). The server and its window are
    not in the job. Breakaway stays allowed, so a program that asks to leave still starts."""
    if os.name != "nt":
        return False
    import ctypes as ct
    k32 = ct.windll.kernel32
    k32.CreateJobObjectW.restype = ct.c_void_p
    if _JOB["handle"] is None:
        _JOB["handle"] = k32.CreateJobObjectW(None, None) or 0
    if not _JOB["handle"]:
        return False

    class _Basic(ct.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ct.c_int64), ("PerJobUserTimeLimit", ct.c_int64),
                    ("LimitFlags", ct.c_uint32), ("MinimumWorkingSetSize", ct.c_size_t),
                    ("MaximumWorkingSetSize", ct.c_size_t), ("ActiveProcessLimit", ct.c_uint32),
                    ("Affinity", ct.c_size_t), ("PriorityClass", ct.c_uint32), ("SchedulingClass", ct.c_uint32)]
    class _Extended(ct.Structure):                # breakaway is an EXTENDED limit: in the basic one the call fails (87)
        _fields_ = [("Basic", _Basic), ("Io", ct.c_uint64 * 6), ("ProcessMemoryLimit", ct.c_size_t),
                    ("JobMemoryLimit", ct.c_size_t), ("PeakProcessMemoryUsed", ct.c_size_t),
                    ("PeakJobMemoryUsed", ct.c_size_t)]
    info = _Extended(Basic=_Basic(LimitFlags=0x20 | 0x800, PriorityClass=priority))   # PRIORITY_CLASS | BREAKAWAY_OK
    ok = bool(k32.SetInformationJobObject(ct.c_void_p(_JOB["handle"]), 9, ct.byref(info), ct.sizeof(info)))
    if ok:
        _JOB["priority"] = priority
    return ok


def _into_job(handle) -> None:
    if _JOB["handle"] is None:
        _job_priority(QUIET_FLAGS["below_normal"])
    if _JOB["handle"]:
        import ctypes as ct
        ct.windll.kernel32.AssignProcessToJobObject(ct.c_void_p(_JOB["handle"]), ct.c_void_p(int(handle)))


if os.name == "nt" and not getattr(subprocess.Popen, "_album_quiet", False):
    import ctypes as _ct
    _HEADLESS = not _ct.windll.kernel32.GetConsoleWindow()
    _popen_init = subprocess.Popen.__init__

    def _quiet_popen_init(self, *args, **kwargs):
        fl = int(kwargs.get("creationflags") or 0)
        if _HEADLESS and not fl & QUIET_FLAGS["new_console"]:
            fl |= QUIET_FLAGS["no_window"]
        if not fl & QUIET_FLAGS["any_priority"]:
            fl |= QUIET_FLAGS["below_normal"]
        kwargs["creationflags"] = fl
        _popen_init(self, *args, **kwargs)
        if not fl & QUIET_FLAGS["new_console"]:
            try:
                _into_job(self._handle)
            except Exception:  # noqa: BLE001 -- containment must never stop a program from starting
                pass

    subprocess.Popen.__init__ = _quiet_popen_init
    subprocess.Popen._album_quiet = True


def _fullscreen_other() -> bool:
    """Another program's window fills its whole monitor (a game, a film) -- not the desktop, not this app."""
    if os.name != "nt":
        return False
    import ctypes as ct
    u = ct.windll.user32
    h = u.GetForegroundWindow()
    if not h:
        return False
    pid = ct.c_ulong()
    u.GetWindowThreadProcessId(h, ct.byref(pid))
    if pid.value == os.getpid():
        return False
    cls = ct.create_unicode_buffer(64)
    u.GetClassNameW(h, cls, 64)
    if cls.value in ("Progman", "WorkerW", "Shell_TrayWnd"):
        return False

    class _MonitorInfo(ct.Structure):
        _fields_ = [("cb", ct.c_ulong), ("rc", ct.c_long * 4), ("work", ct.c_long * 4), ("flags", ct.c_ulong)]
    r = (ct.c_long * 4)()
    if not u.GetWindowRect(h, ct.byref(r)):
        return False
    mi = _MonitorInfo()
    mi.cb = ct.sizeof(_MonitorInfo)
    if not u.GetMonitorInfoW(u.MonitorFromWindow(h, 2), ct.byref(mi)):
        return False
    return r[0] <= mi.rc[0] and r[1] <= mi.rc[1] and r[2] >= mi.rc[2] and r[3] >= mi.rc[3]


THROTTLE = {"game": False, "since": None, "children": 0}


def _throttle_loop(every_s: float = 10.0) -> None:
    """Every child of this server at below-normal CPU priority, or idle CPU and low disk while a game fills the screen."""
    try:
        import psutil
    except ImportError:
        return
    me = psutil.Process()
    while True:
        time.sleep(every_s)
        try:
            game = _fullscreen_other()
        except Exception:  # noqa: BLE001 -- the throttle must never stop the server
            game = False
        if game != THROTTLE["game"]:
            THROTTLE["game"], THROTTLE["since"] = game, time.time()
        # 12-20 (public app on a Mac): the priority classes and IOPRIO_LOW/NORMAL exist only on Windows, so on macOS
        # and Linux this line raised AttributeError and killed the thread at every launch. There: POSIX nice values, no ionice.
        if os.name == "nt":
            want = psutil.IDLE_PRIORITY_CLASS if game else psutil.BELOW_NORMAL_PRIORITY_CLASS
            io = psutil.IOPRIO_LOW if game else psutil.IOPRIO_NORMAL
        else:
            want, io = (19 if game else 10), None
        try:
            if _JOB["handle"] and _JOB["priority"] != int(want):
                _job_priority(int(want))                     # the job's limit moves every program in it at once
            kids = me.children(recursive=True)
        except Exception:  # noqa: BLE001 -- the throttle must never stop the server
            kids = []
        THROTTLE["children"] = len(kids)
        for c in kids:
            try:
                n = c.nice()                                 # Windows: a priority class; POSIX: only ever lower it
                if (n != want) if os.name == "nt" else (n < want):
                    c.nice(want)
                if io is not None and c.ionice() != io:
                    c.ionice(io)
            except (psutil.Error, OSError, ValueError):
                pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # src/ -> repo root
import os as _os_aw
import sys as _sys_aw
if _os_aw.path.join(str(ROOT), "tools") not in _sys_aw.path:
    _sys_aw.path.append(_os_aw.path.join(str(ROOT), "tools"))
from jsonfile import atomic_write_text  # noqa: E402 -- one crash-safe writer for data files (watertight 12-18)
WEB = os.path.join(ROOT, "web")                                       # the album page
UPSTREAM = "https://ssd.jpl.nasa.gov/api/horizons.api"
DEFAULT_PORT = 8765

# ─────────────────────────────────────────────────────────────────────────────
# ASTAP plate-solver integration. Sources of truth:
#   ASTAP_BIN_CANDIDATES   — first existing path is used
#   ASTAP_CACHE_PATH       — per-photo solve cache, keyed by photo path + mtime
#   ASTAP_TIMEOUT_SEC      — single-image wall-clock cap
# ─────────────────────────────────────────────────────────────────────────────
ASTAP_BIN_CANDIDATES = [
    "/Applications/ASTAP.app/Contents/MacOS/astap",
    r"C:\Program Files\astap\astap.exe",
    shutil.which("astap") or "",
]
ASTAP_CACHE_PATH = os.path.join(ROOT, "data", "astap_cache.json")
ASTAP_TIMEOUT_SEC = 60

# ─────────────────────────────────────────────────────────────────────────────
# Siril integration (auto-condition tier 2). When `siril-cli` is installed
# on the host, the /auto-enhance endpoint pipes a raw photo through Siril
# for background extraction + asinh stretch + denoise + photometric color
# calibration, then saves the result next to its source. The browser falls
# back to its in-browser CSS-filter auto-conditioner when this is absent.
#
# Install (macOS):  brew install --cask siril   # provides /Applications/Siril.app
#                   then add `siril-cli` to PATH or the candidates list below.
# ─────────────────────────────────────────────────────────────────────────────
SIRIL_BIN_CANDIDATES = [
    shutil.which("siril-cli") or "",
    shutil.which("siril") or "",
    "/Applications/Siril.app/Contents/MacOS/siril-cli",
    "/Applications/SiriL.app/Contents/MacOS/siril-cli",
    r"C:\Program Files\Siril\bin\siril-cli.exe",
]
SIRIL_CACHE_DIR  = os.path.join(ROOT, "data", "auto_enhanced")
SIRIL_TIMEOUT_SEC = 90


def _siril_binary() -> str | None:
    for p in SIRIL_BIN_CANDIDATES:
        if p and Path(p).exists():
            return p
    return None


def _siril_enhanced_path(src: str) -> str:
    """Where the enhanced copy of a given photo lives. Keyed by basename so
    `photos/Stacked_60_M 13.jpg` → `photos/auto_enhanced/Stacked_60_M 13.jpg`."""
    return os.path.join(SIRIL_CACHE_DIR, os.path.basename(src))


def _astap_binary() -> str | None:
    for p in ASTAP_BIN_CANDIDATES:
        if p and Path(p).exists():
            return p
    return None


def _parse_astap_ini(text: str) -> dict:
    """ASTAP writes a flat KEY=VALUE .ini next to the input image. Each VALUE
    is a number, a string, or 'T'/'F'. We don't try to be clever here — let
    callers pull the fields they need."""
    out: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, _, v = line.partition("=")
        out[k.strip()] = v.strip()
    return out


def _pixel_to_radec(x_fits: float, y_fits: float, crpix, crval, cd) -> tuple[float, float]:
    """Forward gnomonic projection through the CD matrix: pixel (FITS coords,
    1-indexed, Y-up from bottom-left) → (RA deg, Dec deg)."""
    crpix_x, crpix_y = crpix
    crval_ra, crval_dec = crval
    cd11, cd12 = cd[0]; cd21, cd22 = cd[1]
    dx = x_fits - crpix_x
    dy = y_fits - crpix_y
    d_ra  = cd11 * dx + cd12 * dy
    d_dec = cd21 * dx + cd22 * dy
    cos_dec = math.cos(math.radians(crval_dec))
    if cos_dec == 0:
        return crval_ra + d_ra, crval_dec + d_dec
    return crval_ra + d_ra / cos_dec, crval_dec + d_dec


def _run_astap(photo_path: str,
               ra_hours: float | None,
               dec_deg: float | None,
               fov_deg: float | None) -> dict:
    """Plate-solve + star-extract in one ASTAP invocation.

    Returns a JSON-serialisable dict with the WCS (CRPIX/CRVAL/CD matrix
    plus derived scale + rotation), and a `stars` array — one entry per
    star ASTAP detected in the image, with FITS pixel coords, brightness
    (SNR / flux / HFD), and WCS-projected RA/Dec.

    This is what feeds the browser: per-photo star list, no hand-maintained
    catalog. The client can cross-match RA/Dec against `data/catalog.json`
    to attach named labels, or simply ring every bright detection.

    Hints (ra_hours / dec_deg / fov_deg) speed up the solve dramatically —
    ASTAP can fall back to blind solve but it's much slower."""
    astap = _astap_binary()
    if not astap:
        return {"solved": False, "error": "ASTAP binary not found",
                "hint": "Install via the .pkg in /tmp or /Applications/ASTAP.app"}
    src = Path(photo_path).resolve()
    if not src.exists():
        return {"solved": False, "error": f"photo not found: {photo_path}"}
    # Operate inside a temp dir so the side-files (.wcs/.ini/.fits/.csv) never
    # touch the user's photos/ directory.
    with tempfile.TemporaryDirectory(prefix="astap_") as tmp:
        tmp_dir = Path(tmp)
        tmp_jpg = tmp_dir / f"image{src.suffix.lower()}"
        shutil.copy(src, tmp_jpg)
        # ASTAP's `-wcs` and `-extract` are mutually exclusive modes — you get
        # one or the other per invocation. So we do two passes: first solve
        # for the WCS (the slow one, ~1-2 s), then extract detected stars
        # (~fraction of a second).
        cmd_wcs = [astap, "-f", str(tmp_jpg), "-r", "10", "-wcs"]
        if ra_hours is not None:
            cmd_wcs.extend(["-ra", f"{ra_hours:.6f}"])
        if dec_deg is not None:
            cmd_wcs.extend(["-spd", f"{(dec_deg + 90):.6f}"])
        if fov_deg is not None:
            cmd_wcs.extend(["-fov", f"{fov_deg:.3f}"])
        t0 = time.time()
        try:
            proc = subprocess.run(cmd_wcs, capture_output=True, text=True,
                                  encoding="utf-8", errors="replace",
                                  timeout=ASTAP_TIMEOUT_SEC)
        except subprocess.TimeoutExpired:
            return {"solved": False, "error": f"ASTAP timed out after {ASTAP_TIMEOUT_SEC}s"}

        ini_path = tmp_jpg.with_suffix(".ini")
        if not ini_path.exists():
            return {"solved": False, "error": "ASTAP produced no .ini",
                    "stdout_tail": (proc.stdout or "")[-400:],
                    "stderr_tail": (proc.stderr or "")[-400:]}
        ini = _parse_astap_ini(ini_path.read_text(encoding="utf-8"))
        if ini.get("PLTSOLVD") != "T":
            err = ini.get("ERROR") or ini.get("WARNING") or "unsolved"
            return {"solved": False, "error": f"ASTAP did not solve: {err}",
                    "stdout_tail": (proc.stdout or "")[-400:]}
        try:
            cd11 = float(ini["CD1_1"]); cd12 = float(ini["CD1_2"])
            cd21 = float(ini["CD2_1"]); cd22 = float(ini["CD2_2"])
            crpix = [float(ini["CRPIX1"]), float(ini["CRPIX2"])]
            crval = [float(ini["CRVAL1"]), float(ini["CRVAL2"])]
        except (KeyError, ValueError) as e:
            return {"solved": False, "error": f"could not parse WCS: {e}"}
        cd_mat = [[cd11, cd12], [cd21, cd22]]
        scale_x_arcsec = math.hypot(cd11, cd21) * 3600.0
        scale_y_arcsec = math.hypot(cd12, cd22) * 3600.0
        rotation_deg = math.degrees(math.atan2(cd21, cd11))
        size = (0, 0)
        if "DIMENSIONS" in ini and "x" in ini["DIMENSIONS"]:
            try:
                w, h = [int(p.strip()) for p in ini["DIMENSIONS"].split("x")]
                size = (w, h)
            except ValueError:
                pass

        # ── Second pass: detect stars in the same image ─────────────────────
        # `-extract N` writes a CSV of detected stars. N is the SNR floor
        # (lower → more detections; 8 catches faint stars without too many
        # noise blobs).
        cmd_extract = [astap, "-f", str(tmp_jpg), "-extract", "8"]
        try:
            subprocess.run(cmd_extract, capture_output=True, text=True,
                           encoding="utf-8", errors="replace",
                           timeout=ASTAP_TIMEOUT_SEC)
        except subprocess.TimeoutExpired:
            pass  # WCS still valid; star list is bonus
        wall = time.time() - t0

        # ── Parse the per-star CSV ASTAP wrote ──────────────────────────────
        # ASTAP outputs Y in FITS convention (origin bottom-left, Y up). The
        # browser draws with origin top-left, Y down — so we also emit `y_img`
        # for the client to use directly. RA/Dec are reprojected from the
        # FITS pixel via the same CD matrix.
        stars: list[dict] = []
        csv_path = tmp_jpg.with_suffix(".csv")
        if csv_path.exists():
            try:
                import csv as _csv
                with csv_path.open("r", encoding="utf-8") as f:
                    reader = _csv.reader(f)
                    header = next(reader, None)  # discard header row
                    for row in reader:
                        if len(row) < 5:
                            continue
                        try:
                            x_fits = float(row[0]); y_fits = float(row[1])
                            hfd = float(row[2]); snr = float(row[3])
                            flux = float(row[4])
                        except ValueError:
                            continue
                        ra_d, dec_d = _pixel_to_radec(x_fits, y_fits, crpix, crval, cd_mat)
                        y_img = (size[1] - y_fits) if size[1] else y_fits
                        stars.append({
                            "x":   round(x_fits, 2),
                            "y":   round(y_img, 2),       # image convention (Y-down)
                            "ra":  round(ra_d, 6),
                            "dec": round(dec_d, 6),
                            "hfd": round(hfd, 2),
                            "snr": round(snr, 1),
                            "flux": int(flux),
                        })
            except Exception as e:
                # Star extraction is bonus — don't fail the whole solve.
                stars = []
                # Surface a small hint so the client can see something went wrong
                # without losing the WCS.
                _extract_err = f"star CSV parse failed: {e}"

        # Brightest-first so the client can take the top-N easily
        stars.sort(key=lambda s: -s["flux"])

        return {
            "solved": True,
            "crpix":  crpix,
            "crval":  crval,
            "cd":     cd_mat,
            "image_size":             list(size),
            "rotation_deg":           rotation_deg,
            "scale_arcsec_per_pixel": (scale_x_arcsec + scale_y_arcsec) / 2.0,
            "solve_time_sec":         round(wall, 3),
            "stars":                  stars,
            "stars_count":            len(stars),
        }


def _astap_cache_load() -> dict:
    try:
        return json.loads(Path(ASTAP_CACHE_PATH).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


_ASTAP_MEMO: dict = {"key": None, "data": {}}


def _astap_cache_peek() -> dict:
    """The ASTAP cache for READING (a cache hit), parsed once per file version (size + mtime): it is 22.9 MB and the
    slideshow's service worker asks for a solve per photo -- 0.2 s a hit (12-11 speed audit). Never mutate it:
    a miss loads its own copy with _astap_cache_load and saves that."""
    p = Path(ASTAP_CACHE_PATH)
    try:
        st = p.stat()
    except OSError:
        return {}
    key = (st.st_size, st.st_mtime_ns)
    if _ASTAP_MEMO["key"] != key:
        _ASTAP_MEMO["data"], _ASTAP_MEMO["key"] = _astap_cache_load(), key
    return _ASTAP_MEMO["data"]


def _astap_cache_save(cache: dict) -> None:
    p = Path(ASTAP_CACHE_PATH)
    p.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(p, json.dumps(cache, indent=2), encoding="utf-8")

# Coarse IP-based geolocation, city-level -- plenty for astronomy + weather. HTTPS only (watertight review 12-18):
# ip-api.com's free tier is plain HTTP, so the answer -- where this computer is -- crossed the network readable by
# anyone on it, every launch. The app asks only while Settings -> Location -> Network position is Automatic.
LOCATION_PROVIDERS = [
    {
        "name": "ipapi.co",
        "url":  "https://ipapi.co/json/",
        "lat":  "latitude",
        "lon":  "longitude",
        "city": "city",
        "region": "region",
        "country": "country_name",
        "tz":   "timezone",
        "ok":   lambda d: "latitude" in d and "longitude" in d,
    },
]
LOCATION_TTL_SEC = 3600
_location_cache: dict | None = None
_location_cached_at: float = 0

# ─────────────────────────────────────────────────────────────────────────────
# Cloud-cover grid fetchers. Both adapters return a list aligned with the
# input `cells` (one entry per cell). Each entry has the Open-Meteo shape:
#     { "hourly": { "time": [...ISO...], "cloud_cover": [int 0..100, ...] } }
# so the JS client doesn't have to care which upstream was used.
# ─────────────────────────────────────────────────────────────────────────────

# NWS /points and /gridpoints responses are essentially static per location
# (they only change when NWS retunes their forecast grid). Cache them
# in-memory across requests so the batched fetch is fast on warm runs.
_nws_points_cache: dict[tuple[float, float], dict] = {}
_nws_points_lock = threading.Lock()

# Open-Meteo's free tier is per computer: 10,000 calls a day, and a batched grid costs one call PER POINT. The Finest map
# (361 points) refetched every hour was ~8,700 a day on its own, so the daily limit ran out and the Day Score lost its
# forecast (owner 12-18). The grid's refresh is sized to a daily budget instead, and a 429 is respected until it lifts.
OPEN_METEO_GRID_DAILY_BUDGET = 3000     # calls a day for the cloud map: under a third of the limit, the rest is the forecast
# Owner 12-18: "for the weather we should probably fetch and cache for the whole day instead of trying to capture it
# every time". The forecast and the cloud map are kept on disk (data/cloud_cache) and used all day; they are fetched
# again only when the weather models have re-run (every 6 h), so a refusal or a restart never empties the panel.
FORECAST_KEEP_S = 6 * 3600
FORECAST_MANUAL_MIN_S = 30 * 60         # the panel's refresh button: not more often than this
_open_meteo_blocked_until = 0.0         # epoch seconds; set from a 429
_open_meteo_block_kind = ""             # "daily" | "rate"


def _grid_ttl_s(points: int) -> int:
    """Seconds a cached grid is used before it is fetched again: the forecast's 6 h, or longer for a grid so big that
    6 h would cost more than OPEN_METEO_GRID_DAILY_BUDGET a day (361 points every 6 h = 1,444 a day)."""
    return int(max(FORECAST_KEEP_S, points * 86400 / OPEN_METEO_GRID_DAILY_BUDGET))


def _open_meteo_block_from(err: str) -> None:
    """After a 429: the daily limit lifts at 00:00 UTC, the minute and hour limits within the hour."""
    global _open_meteo_blocked_until, _open_meteo_block_kind
    now = time.time()
    if "daily" in (err or "").lower():
        _open_meteo_blocked_until, _open_meteo_block_kind = (now // 86400 + 1) * 86400, "daily"
    else:
        _open_meteo_blocked_until, _open_meteo_block_kind = now + 3600, "rate"


_FORECAST_CURRENT = "temperature_2m,relative_humidity_2m,cloud_cover,wind_speed_10m,visibility,dew_point_2m,snow_depth"
_FORECAST_HOURLY = ("temperature_2m,relative_humidity_2m,cloud_cover,cloud_cover_low,cloud_cover_mid,cloud_cover_high,"
                    "wind_speed_10m,wind_speed_300hPa,visibility,dew_point_2m,precipitation_probability,"
                    "weather_code,wind_gusts_10m,precipitation,snow_depth")
_FORECAST_ENSEMBLE = "gfs_global,icon_seamless,ecmwf_ifs025,meteofrance_seamless"   # app.js ENSEMBLE_MODELS


def _open_meteo_get(url: str) -> tuple[dict | None, str | None]:
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json",
                                                   "User-Agent": "astrophotography-album/1.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            return json.loads(r.read().decode("utf-8")), None
    except urllib.error.HTTPError as e:
        body = ""
        try: body = e.read().decode("utf-8", errors="replace")[:200]
        except Exception: pass
        return None, f"HTTP {e.code}: {body}"
    except Exception as e:                                    # noqa: BLE001
        return None, f"{type(e).__name__}: {e}"


def _fetch_met_norway(lat: float, lon: float) -> tuple[dict | None, str | None]:
    """Owner 12-18: "You can find something other than Open Mateo for the weather for now." MET Norway's
    locationforecast (free, no key, worldwide; it asks only for an app name in the User-Agent and that the answer be
    cached, which the day's disk copy does). Converted to the Open-Meteo shape the app scores: local-time hourly
    rows, wind in km/h; the fields MET does not give (300 hPa wind, visibility, snow depth, weather code) are left
    out, so the score's terms for them stay neutral, as they do for any missing value."""
    url = f"https://api.met.no/weatherapi/locationforecast/2.0/complete?lat={lat:.4f}&lon={lon:.4f}"
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json",
                                                   "User-Agent": "astrophotography-album/1.0 (local desktop app)"})
        with urllib.request.urlopen(req, timeout=20) as r:
            data = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return None, f"MET Norway HTTP {e.code}"
    except Exception as e:                                    # noqa: BLE001
        return None, f"MET Norway {type(e).__name__}: {e}"
    import datetime as _dtm
    keys = {"temperature_2m": "air_temperature", "relative_humidity_2m": "relative_humidity",
            "dew_point_2m": "dew_point_temperature", "cloud_cover": "cloud_area_fraction",
            "cloud_cover_low": "cloud_area_fraction_low", "cloud_cover_mid": "cloud_area_fraction_medium",
            "cloud_cover_high": "cloud_area_fraction_high"}
    hourly = {"time": [], **{k: [] for k in keys}, "wind_speed_10m": [], "wind_gusts_10m": [],
              "precipitation": [], "precipitation_probability": []}
    offset = 0
    for e in ((data.get("properties") or {}).get("timeseries") or []):
        n1 = ((e.get("data") or {}).get("next_1_hours") or {}).get("details")
        if n1 is None:
            break                                              # past ~2.5 days MET steps 6-hourly: keep the hourly part
        d = ((e.get("data") or {}).get("instant") or {}).get("details") or {}
        t = _dtm.datetime.fromisoformat(str(e.get("time")).replace("Z", "+00:00")).astimezone()
        offset = int(t.utcoffset().total_seconds()) if t.utcoffset() else 0
        hourly["time"].append(t.strftime("%Y-%m-%dT%H:%M"))
        for k, mk in keys.items():
            hourly[k].append(d.get(mk))
        ws, wg = d.get("wind_speed"), d.get("wind_speed_of_gust")
        hourly["wind_speed_10m"].append(None if ws is None else round(ws * 3.6, 1))
        hourly["wind_gusts_10m"].append(None if wg is None else round(wg * 3.6, 1))
        hourly["precipitation"].append(n1.get("precipitation_amount"))
        hourly["precipitation_probability"].append(n1.get("probability_of_precipitation"))
    if not hourly["time"]:
        return None, "MET Norway gave no hourly rows"
    for k in [k for k in hourly if k != "time" and all(v is None for v in hourly[k])]:
        del hourly[k]                                          # absent, not blank: the score skips what is absent
    cur = {k: hourly[k][0] for k in ("temperature_2m", "relative_humidity_2m", "cloud_cover", "wind_speed_10m",
                                      "dew_point_2m")}
    cur["time"] = hourly["time"][0]
    return {"latitude": round(lat, 4), "longitude": round(lon, 4), "utc_offset_seconds": offset,
            "hourly": hourly, "current": cur, "source": "MET Norway"}, None


def _place_key(lat: float, lon: float) -> str:
    """A cache file's name for a place, without the place in it (12-20 Windows/Mac tests: cache names held the
    coordinates in plain text). Same 0.01 deg quantisation as before, so small nudges still share a file."""
    return hashlib.sha256(f"{round(lat, 2):.2f},{round(lon, 2):.2f}".encode()).hexdigest()[:16]


def _forecast_path(lat: float, lon: float) -> str:
    return os.path.join(ROOT, "data", "cloud_cache", f"forecast_v2_{_place_key(lat, lon)}.json")


def _forecast_for(lat: float, lon: float, refresh: bool = False) -> dict:
    """The 7-day hourly forecast (primary + the 4-model ensemble) for a place, from the day's disk copy when it is
    under FORECAST_KEEP_S old. Returns {primary, ensemble, fetchedAt ms, stale, error_kind, error, retryAt ms}."""
    path = _forecast_path(lat, lon)
    cached = None
    try:
        with open(path, encoding="utf-8") as f:
            cached = json.load(f)
    except (OSError, ValueError):
        cached = None
    age = time.time() - float(cached.get("fetchedAt", 0)) if cached else float("inf")
    kind = err = ""
    if age >= FORECAST_KEEP_S or (refresh and age >= FORECAST_MANUAL_MIN_S):
        if time.time() < _open_meteo_blocked_until:
            kind, err = _open_meteo_block_kind or "rate", "limit in force, not asked again until it lifts"
        else:
            url = (f"https://api.open-meteo.com/v1/forecast?latitude={lat:.4f}&longitude={lon:.4f}"
                   f"&current={_FORECAST_CURRENT}&hourly={_FORECAST_HOURLY}&timezone=auto&forecast_days=7")
            primary, err = _open_meteo_get(url)
            if primary is not None:
                ensemble, _ = _open_meteo_get(f"{url}&models={_FORECAST_ENSEMBLE}")
                cached = {"fetchedAt": time.time(), "primary": primary, "ensemble": ensemble}
                err = ""
                try:
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    with open(path + ".tmp", "w", encoding="utf-8") as f:
                        json.dump(cached, f)
                    os.replace(path + ".tmp", path)
                except OSError as e:
                    print(f"[forecast] cache write failed: {e}")
            elif err.startswith("HTTP 429"):
                _open_meteo_block_from(err)
                kind = _open_meteo_block_kind
            else:
                kind = "unreachable"
        if kind:
            # Open-Meteo refused or failed: MET Norway, kept for the day the same way
            met, met_err = _fetch_met_norway(lat, lon)
            if met is not None:
                cached = {"fetchedAt": time.time(), "primary": met, "ensemble": None, "source": "MET Norway"}
                try:
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    with open(path + ".tmp", "w", encoding="utf-8") as f:
                        json.dump(cached, f)
                    os.replace(path + ".tmp", path)
                except OSError as e:
                    print(f"[forecast] cache write failed: {e}")
                kind = err = ""
            else:
                err = f"{err}; {met_err}"
    out = {"error_kind": kind, "error": err or "", "stale": bool(kind),
           "retryAt": int(_open_meteo_blocked_until * 1000) if kind in ("daily", "rate") else None}
    if cached:
        out.update(primary=cached.get("primary"), ensemble=cached.get("ensemble"),
                   fetchedAt=int(float(cached.get("fetchedAt", 0)) * 1000),
                   source=cached.get("source") or "Open-Meteo")
    return out


# Open-Meteo: ONE batched request for every cell, with comma-separated
# lat/lon lists. Returns either a list (multi-location) or a single object
# (one location). Returns (responses | None, source_label, error_or_None).
def _fetch_open_meteo_grid(cells: list[tuple[float, float]]
                           ) -> tuple[list[dict] | None, str, str | None]:
    lats = ",".join(f"{c[0]:.3f}" for c in cells)
    lons = ",".join(f"{c[1]:.3f}" for c in cells)
    url = ("https://api.open-meteo.com/v1/forecast"
           f"?latitude={lats}&longitude={lons}"
           # owner 2026-11-29: "Maybe add other metrics in there too to draw over the map" -- rain
           # chance, humidity (dew) and the 300 hPa wind (seeing) ride along with the cloud cover
           "&hourly=cloud_cover,precipitation_probability,relative_humidity_2m,wind_speed_300hPa"
           "&forecast_days=2&timezone=UTC")
    try:
        req = urllib.request.Request(url, headers={
            "Accept": "application/json",
            "User-Agent": "astrophotography-album/1.0",
        })
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.loads(r.read().decode("utf-8"))
        if not isinstance(data, list):
            data = [data]
        if len(data) != len(cells):
            return None, "open-meteo", f"length mismatch {len(data)}/{len(cells)}"
        return data, "open-meteo", None
    except urllib.error.HTTPError as e:
        body = ""
        try: body = e.read().decode("utf-8", errors="replace")[:200]
        except Exception: pass
        return None, "open-meteo", f"HTTP {e.code}: {body}"
    except Exception as e:
        return None, "open-meteo", f"{type(e).__name__}: {e}"


# NWS: two-step per cell.
#   GET /points/{lat:.4f},{lon:.4f}        → forecastGridData URL
#   GET that gridpoint URL                 → properties.skyCover.values
# skyCover.values is a list of {validTime: "ISO/PTxH", value: 0..100} where
# the duration says how many hours the value applies. Expand into a flat
# hourly list to match Open-Meteo's shape.
def _nws_request(url: str) -> dict:
    req = urllib.request.Request(url, headers={
        # NWS asks for a User-Agent naming the app, ideally with a contact. The contact is the
        # owner's to give (ASTRO_NWS_CONTACT in the environment); it is never written in the source,
        # so a copy of this app sent to someone else does not send the owner's address for them.
        "User-Agent": "astrophotography-album/1.0 ("
                      + (os.environ.get("ASTRO_NWS_CONTACT") or "local desktop app") + ")",
        "Accept": "application/geo+json,application/json",
    })
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read().decode("utf-8"))


def _nws_one_cell(cell: tuple[float, float]) -> dict:
    """Returns the Open-Meteo-shaped dict for one lat/lon, or raises."""
    lat, lon = cell
    key = (round(lat, 3), round(lon, 3))
    with _nws_points_lock:
        pts = _nws_points_cache.get(key)
    if pts is None:
        pts = _nws_request(f"https://api.weather.gov/points/{lat:.4f},{lon:.4f}")
        with _nws_points_lock:
            _nws_points_cache[key] = pts

    grid_url = pts["properties"]["forecastGridData"]
    grid = _nws_request(grid_url)
    sky = grid["properties"]["skyCover"]["values"]

    # Expand validTime ranges into one entry per UTC hour.
    times, cover = [], []
    for entry in sky:
        vt = entry["validTime"]
        val = entry["value"]
        if val is None: val = 0
        # validTime format: "2026-06-13T18:00:00+00:00/PT3H" (or PT1H, P1DT...)
        start_iso, _, dur = vt.partition("/")
        # Parse just the hours from the ISO 8601 duration.
        hours = _parse_iso_hours(dur) if dur else 1
        # Strip timezone — we serve everything as UTC, matching Open-Meteo's
        # "&timezone=UTC" response (which has no offset suffix).
        # "2026-06-13T18:00:00+00:00" → "2026-06-13T18:00"
        base = start_iso.split("+")[0].rstrip("Z")
        base = base[:13] + ":00"  # truncate seconds; keep "YYYY-MM-DDTHH:MM"
        # Walk each hour in the range.
        try:
            t = time.strptime(base, "%Y-%m-%dT%H:%M")
        except Exception:
            continue
        epoch = int(time.mktime(t) - time.timezone)  # UTC epoch
        for h in range(hours):
            tm = time.gmtime(epoch + h * 3600)
            times.append(time.strftime("%Y-%m-%dT%H:%M", tm))
            cover.append(int(round(val)))
    return {"hourly": {"time": times, "cloud_cover": cover}}


# OBSERVED SKY (owner 2026-12-02: "APP says the score is good even though ... there are clouds right over
# the location"; "Clouds are probably the worst offender ... haze, banding, less clear stars, and failed
# stacks because of plate solving failures"). Every score was a MODEL forecast; when the models all miss a
# local deck the app says "clear" with confidence. The nearest NWS station's latest report (ASOS/METAR
# cloud layers: the same service the cloud map already asks) is what the sky is doing NOW. Ceilometers
# see cloud up to ~12,000 ft only, so a clear report cannot rule out high cirrus -- it never LOWERS a
# forecast, it only raises one (app.js).
_OBS_COVER = {"CLR": 0, "SKC": 0, "NCD": 0, "NSC": 0, "FEW": 19, "SCT": 44, "BKN": 75, "OVC": 100, "VV": 100}
_obs_cache: dict[tuple[float, float], tuple[float, dict]] = {}


def _observed_sky(lat: float, lon: float) -> dict:
    key = (round(lat, 2), round(lon, 2))
    hit = _obs_cache.get(key)
    if hit and time.time() - hit[0] < 600:                  # stations report hourly; 10 min is plenty
        return hit[1]
    pk = (round(lat, 3), round(lon, 3))
    with _nws_points_lock:
        pts = _nws_points_cache.get(pk)
    if pts is None:
        pts = _nws_request(f"https://api.weather.gov/points/{lat:.4f},{lon:.4f}")
        with _nws_points_lock:
            _nws_points_cache[pk] = pts
    stations = _nws_request(pts["properties"]["observationStations"]).get("features", [])
    out = {"ok": False, "why": "no station within 60 km has reported cloud in the last 2 h"}
    for st in stations[:4]:
        try:
            slon, slat = st["geometry"]["coordinates"][:2]
            km = 6371 * math.acos(min(1.0, math.sin(math.radians(lat)) * math.sin(math.radians(slat))
                                      + math.cos(math.radians(lat)) * math.cos(math.radians(slat))
                                      * math.cos(math.radians(slon - lon))))
            if km > 60:
                continue
            sid = st["properties"]["stationIdentifier"]
            ob = _nws_request(f"https://api.weather.gov/stations/{sid}/observations/latest")["properties"]
            ts = ob.get("timestamp") or ""
            age = (time.time() - time.mktime(time.strptime(ts[:19], "%Y-%m-%dT%H:%M:%S")) + time.timezone) / 60
            layers = [{"amount": c.get("amount"),
                       "base_ft": (round(c["base"]["value"] * 3.281 / 100) * 100
                                   if (c.get("base") or {}).get("value") is not None else None)}
                      for c in (ob.get("cloudLayers") or []) if c.get("amount") in _OBS_COVER]
            if age > 120 or not layers:
                continue
            out = {"ok": True, "station": sid, "name": st["properties"].get("name", sid), "km": round(km, 1),
                   "time": ts, "age_min": round(age), "text": ob.get("textDescription") or "",
                   "cover": max(_OBS_COVER[c["amount"]] for c in layers), "layers": layers}
            break
        except Exception:                                    # noqa: BLE001  one bad station: try the next
            continue
    _obs_cache[key] = (time.time(), out)
    return out


def _parse_iso_hours(dur: str) -> int:
    # "PT3H" → 3, "P1D" → 24, "P1DT2H" → 26. Cheap parser, good enough for
    # NWS's narrow set of duration values.
    if not dur.startswith("P"):
        return 1
    s = dur[1:]
    days = 0
    if "T" in s:
        before, after = s.split("T", 1)
    else:
        before, after = s, ""
    if before.endswith("D"):
        try: days = int(before[:-1])
        except Exception: days = 0
    hours = 0
    if after.endswith("H"):
        try: hours = int(after[:-1])
        except Exception: hours = 0
    return max(1, days * 24 + hours)


def _fetch_nws_grid(cells: list[tuple[float, float]]
                    ) -> tuple[list[dict] | None, str | None]:
    # Parallelise cell fetches (10 at a time — NWS is generous but we want
    # to be polite). Any cell failure aborts the whole batch; the alternative
    # would be sparse data that the bilinear interpolator handles badly.
    out: list[dict | None] = [None] * len(cells)
    errs: list[str] = []
    with ThreadPoolExecutor(max_workers=10) as pool:
        futures = {pool.submit(_nws_one_cell, c): i for i, c in enumerate(cells)}
        for f in as_completed(futures):
            i = futures[f]
            try:
                out[i] = f.result()
            except Exception as e:
                errs.append(f"cell {i} ({cells[i][0]:.3f},{cells[i][1]:.3f}): {e}")
                if len(errs) > 3:
                    break
    if any(o is None for o in out):
        return None, "; ".join(errs[:5]) or "incomplete grid"
    return out, None


# Settings → Folders (owner 2026-12-18: "inside the settings a way to have file folder opening buttons for important
# locations like screenshots, raw data, etc."). A fixed list: the page names a key, never a path.
def _app_folders() -> list[tuple[str, str, Path, bool]]:
    """(key, label, folder, ours): an `ours` folder belongs to this install and is made when first opened."""
    R = Path(ROOT)
    rows = [
        ("snapshots", "Screenshots", R / "snapshots", True),
        ("raw", "Raw subs from the telescope", R / "seestar_stash", True),
        ("backup", "Second copy of the raw subs", Path.home() / "Documents" / "telescope-data-stash", False),
        ("stacks", "Stacks and masters", R / "siril", True),
        ("photos", "Album photos", R / "photos", True),
        ("review", "Review, Confirm and Deny", R / "shipping_review", True),
        ("runs", "Pipeline runs", R / "experiments" / "app_runs", True),
        ("science", "Science data", R / "data" / "science", True),
        ("logs", "Run logs", R / "data" / "deposit_logs", True),
        ("app", "App folder", R, False),
    ]
    return rows


def _folder_where(p: Path) -> str:
    """The folder as the page shows it: inside the install, from the app folder; else from the home folder (no
    user name either way)."""
    for base, lead in ((Path(ROOT), ""), (Path.home(), "~/")):
        try:
            rel = p.resolve().relative_to(base.resolve()).as_posix()
            return (lead + rel) if rel != "." else (lead or "app folder")
        except ValueError:
            continue
    return p.name


def _open_in_file_browser(p: Path) -> None:
    """Explorer, Finder, or the desktop's file manager."""
    if os.environ.get("ASTRO_NO_FOLDER_WINDOWS") == "1":      # headless checks: the route runs, no window opens
        return
    if os.name == "nt":
        subprocess.Popen(["explorer", str(p)], **_no_window())
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(p)])
    else:
        subprocess.Popen(["xdg-open", str(p)])


def _no_window() -> dict:
    """Keyword args that stop Windows opening a console for a child process.

    The album is a windowless GUI process, so a child console has nowhere to
    inherit from and Windows allocates a NEW one -- a black terminal that
    appears over the album mid-deposit. It is not merely ugly: it is a window
    with a close button, and closing it delivers CTRL_CLOSE_EVENT to the whole
    process group, killing the copy partway through. A deposit that dies
    between "telescope -> stash" and the MD5 verify leaves the archive
    half-written and unverified, which is the one state this pipeline exists
    to prevent. So the window must not exist to be closed.
    """
    if os.name != "nt":
        return {}
    return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}



def _tail_text(p: Path, n: int) -> str:
    """read_text(encoding="utf-8", errors="replace")[-n:] from the file's last 6n bytes: same characters (UTF-8 is
    at most 4 bytes a character and resynchronises after a cut), same newline translation as text mode."""
    with open(p, "rb") as fh:
        fh.seek(0, 2)
        fh.seek(max(0, fh.tell() - 6 * n))
        b = fh.read()
    return b.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")[-n:]

class Handler(http.server.SimpleHTTPRequestHandler):
    def translate_path(self, path):
        # The album page lives in web/ (repo tidy 2026-11-25); its data does not.
        # A URL is looked up in web/ first, then in the repo root, so /, /app.js and
        # /icons/... come from web/ while /data/... and /photos/... still resolve.
        p = super().translate_path(path)
        rel = os.path.relpath(p, ROOT)
        if rel in (".", ""):
            return WEB
        w = os.path.join(WEB, rel)
        return w if os.path.exists(w) else p

    def do_GET(self):
        if self.path.startswith("/horizons-api"):
            self.proxy_horizons()
            return
        if self.path == "/location":
            self.serve_location()
            return
        if self.path.startswith("/bortle"):
            self.serve_bortle()
            return
        if self.path.startswith("/astrometry-solve"):
            self.serve_astrometry_solve()
            return
        if self.path.startswith("/auto-enhance"):
            self.serve_auto_enhance()
            return
        if self.path.startswith("/cloud-grid"):
            self.serve_cloud_grid()
            return
        if self.path.startswith("/weather-forecast"):
            if self._deny_remote():
                return
            try:
                qs = urllib.parse.parse_qs(self.path.split("?", 1)[1] if "?" in self.path else "")
                lat, lon = float(qs["lat"][0]), float(qs["lon"][0])
                if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                    raise ValueError("out of range")
            except Exception as e:                          # noqa: BLE001
                self._send_json({"error": f"bad lat/lon: {type(e).__name__}"}, status=400)
                return
            out = _forecast_for(lat, lon, refresh=(qs.get("refresh") or [""])[0] == "1")
            self._send_json(out, status=200 if out.get("primary") else 503,
                            extra_headers={"Cache-Control": "no-store"})
            return
        if self.path == "/renders" or self.path.startswith("/renders?"):   # not /renders_browser.js
            self.serve_renders()
            return
        if self.path.startswith("/observed-sky"):
            try:
                qs = urllib.parse.parse_qs(self.path.split("?", 1)[1] if "?" in self.path else "")
                self._send_json(_observed_sky(float(qs["lat"][0]), float(qs["lon"][0])))
            except Exception as e:                          # noqa: BLE001
                self._send_json({"ok": False, "why": f"{type(e).__name__}: {e}"})
            return
        if self.path.startswith("/tiles/"):
            self.serve_tile()
            return
        if self.path.startswith("/rescan"):
            self.serve_rescan()
            return
        if self.path.startswith("/app-splash"):
            self._send_json(dict(Handler._splash_job))
            return
        if self.path.startswith("/dome-capture-status"):
            self._send_json(dict(Handler._capture_job))
            return
        if self.path.startswith("/app-update"):
            self.serve_update(apply=False)
            return
        if self.path.startswith("/pipeline-test"):
            self.serve_pipeline_test_get()
            return
        if self.path.startswith("/node-settings"):
            sys.path.insert(0, os.path.join(ROOT, "src"))   # the frozen EXE does not have src/ on its path
            import node_settings
            self._send_json({"settings": node_settings.load(), "choices": node_settings.choices()})
            return
        if self.path.startswith("/run-pipeline"):
            # GET /run-pipeline?job=<id> -> that job's status; /run-pipeline -> the 20 newest jobs
            from urllib.parse import parse_qs, urlparse
            runs = Path(ROOT) / "experiments" / "app_runs"
            qs = parse_qs(urlparse(self.path).query)
            job = (qs.get("job") or [""])[0]
            try:
                if job and (qs.get("image") or [""])[0] == "1":         # the job's picture (Pipeline compare)
                    stp = runs / Path(job).name / "status.json"
                    st = json.loads(stp.read_text(encoding="utf-8")) if stp.exists() else {}
                    img = (Path(ROOT) / st["out"]).resolve() if st.get("out") else None
                    if img is None or not img.is_file() or runs.resolve() not in img.parents:
                        self._send_json({"ok": False, "error": "no image yet"}, status=404)
                        return
                    body = img.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if job:
                    p = runs / Path(job).name / "status.json"
                    self._send_json(json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"state": "unknown"})
                else:
                    jobs = sorted((d for d in runs.iterdir() if (d / "status.json").exists()),
                                  key=lambda d: d.stat().st_mtime, reverse=True)[:20] if runs.exists() else []
                    self._send_json({"jobs": [{"job": d.name, **json.loads((d / "status.json").read_text(encoding="utf-8"))}
                                              for d in jobs]})
            except (OSError, ValueError) as e:
                self._send_json({"ok": False, "error": str(e)}, status=500)
            return
        if self.path.startswith("/user-pipelines"):
            p = Path(ROOT) / "data" / "user_pipelines.json"
            try:
                self._send_json(json.loads(p.read_text(encoding="utf-8")) if p.exists() else {})
            except (OSError, ValueError):
                self._send_json({})
            return
        if self.path.startswith("/device-definition"):
            p = Path(ROOT) / "data" / "device_definition.json"
            try:
                self._send_json(json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"profiles": {}})
            except (OSError, ValueError):
                self._send_json({"profiles": {}})
            return
        if self.path.startswith("/recapture-flags"):
            self.serve_recapture_get()
            return
        if self.path.startswith("/horizon-pano"):
            if self._deny_remote():
                return
            self.serve_horizon_pano_get()
            return
        if self.path.startswith("/horizon-profile"):
            self.serve_horizon_get()
            return
        if self.path.startswith("/banked-plan"):
            self.serve_banked_plan_get()
            return
        if self.path.startswith("/system-actions"):
            self.serve_system_actions()
            return
        if self.path.startswith("/system-status"):
            self.serve_system_status()
            return
        if self.path.startswith("/open-folder"):
            if self._deny_remote():
                return
            self._send_json({"folders": [{"key": k, "label": lab, "where": _folder_where(f), "exists": f.is_dir()}
                                         for k, lab, f, _ in _app_folders()]},
                            extra_headers={"Cache-Control": "no-store"})
            return
        if self.path.startswith("/storage"):
            self.serve_storage()
            return
        if self.path.startswith("/system-pick"):
            self.serve_system_pick()
            return
        if self.path.startswith("/stage-previews"):
            self.serve_stage_previews()
            return
        if self._serve_page():
            return
        super().do_GET()

    # /stage-previews?target=<id>[&go=1] — the recipe book's stage images, ON DEMAND (owner
    # 2026-11-26: "per target on demand, don't preload all of them"). go=1 QUEUES
    # tools/stage_previews.py <id> (owner 2026-11-26: "When I request the pipeline images for
    # an object, all images should queue to get rendered on demand within the APP"): ONE
    # worker thread makes them, one target at a time, in the order asked -- a target whose
    # render files were cleaned re-runs its whole chain (GraXpert, StarNet: the GPU), and two
    # at once would fight over it. Picking another target never drops an earlier one. Without
    # go=1 the call reports the target's job: idle / queued (with how many are ahead) /
    # running (with its last line) / done / error.
    _stage_jobs: dict = {}
    _stage_queue: list = []
    _stage_lock = threading.Lock()
    _stage_worker = None

    @staticmethod
    def _stage_run(py: str) -> None:
        H = Handler
        while True:
            with H._stage_lock:
                if not H._stage_queue:
                    H._stage_worker = None
                    return
                key = H._stage_queue.pop(0)
                job = H._stage_jobs[key]
                job.update(state="running", line="starting…", started=time.time())
            # "<id>:plan" = the plan's own stage images (data/stage_previews_plan/, the Plan view)
            tid, _, kind = key.partition(":")
            try:
                p = subprocess.Popen([py, "-u", str(Path(ROOT) / "tools" / "stage_previews.py"), tid]
                                     + (["--plan"] if kind == "plan" else []),
                                     cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, encoding="utf-8", errors="replace",
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                for ln in p.stdout:                             # type: ignore[union-attr]
                    if ln.strip():
                        job["line"] = ln.strip()[:200]
                job["state"] = "done" if p.wait() == 0 else "error"
            except Exception as e:                              # noqa: BLE001
                job["state"], job["line"] = "error", f"{type(e).__name__}: {e}"
            job["took"] = round(time.time() - job["started"], 1)

    def serve_stage_previews(self) -> None:
        import re
        if self._deny_remote():
            return
        qs = urllib.parse.parse_qs(self.path.split("?", 1)[1] if "?" in self.path else "")
        tid = (qs.get("target") or [""])[0]
        if not re.fullmatch(r"[a-z0-9_]+", tid or ""):
            self._send_json({"ok": False, "error": "bad target id"}, status=400)
            return
        H = Handler
        go = (qs.get("go") or ["0"])[0] == "1"
        plan = (qs.get("plan") or ["0"])[0] == "1"       # the Plan view's own images
        key = f"{tid}:plan" if plan else tid
        py = self._python_exe() if go else None
        if go and not py:
            self._send_json({"ok": False, "error": "no Python interpreter found"}, status=500)
            return
        with H._stage_lock:
            job = H._stage_jobs.get(key)
            if go and not (job and job["state"] in ("queued", "running")):
                job = {"state": "queued", "line": "queued", "asked": time.time()}
                H._stage_jobs[key] = job
                H._stage_queue.append(key)
                if H._stage_worker is None or not H._stage_worker.is_alive():
                    H._stage_worker = threading.Thread(target=H._stage_run, args=(py,), daemon=True)
                    H._stage_worker.start()
            reply = dict(job or {"state": "idle"})
            if reply.get("state") == "queued" and key in H._stage_queue:
                busy = any(j.get("state") == "running" for j in H._stage_jobs.values())
                reply["ahead"] = H._stage_queue.index(key) + (1 if busy else 0)
        self._send_json({"ok": True, "target": tid, "plan": plan, **reply})

    def do_POST(self):
        if self.path.startswith("/open-folder"):
            if self._deny_remote():
                return
            try:
                n = int(self.headers.get("Content-Length") or 0)
                key = str(json.loads(self.rfile.read(n) or b"{}").get("key") or "")
            except Exception:                                   # noqa: BLE001
                key = ""
            row = next((r for r in _app_folders() if r[0] == key), None)
            if row is None:
                self._send_json({"ok": False, "error": "not one of the app's folders"}, status=400)
                return
            _, lab, f, ours = row
            try:
                if not f.is_dir():
                    if not ours:
                        self._send_json({"ok": False, "error": f"{lab}: not on this computer yet"}, status=404)
                        return
                    f.mkdir(parents=True, exist_ok=True)
                _open_in_file_browser(f)
            except OSError as e:
                self._send_json({"ok": False, "error": str(e)}, status=500)
                return
            self._send_json({"ok": True, "where": _folder_where(f)})
            return
        if self.path.startswith(("/defect-verdict", "/rerender-queue", "/render-verdict")):
            self.serve_render_post()
            return
        if self.path.startswith("/recapture-flags"):
            self.serve_recapture_post()
            return
        if self.path.startswith("/horizon-pano/build"):
            if self._deny_remote():
                return
            self.serve_horizon_pano_build()
            return
        if self.path.startswith("/horizon-profile"):
            self.serve_horizon_post()
            return
        if self.path.startswith("/storage-limits"):
            self.serve_storage_limits_post()
            return
        if self.path.startswith("/day-score-log"):
            self.serve_day_score_post()
            return
        if self.path.startswith("/system-run"):
            self.serve_system_run()
            return
        if self.path.startswith("/system-stop"):
            self.serve_system_stop()
            return
        if self.path.startswith("/state-backup"):
            self.serve_state_backup()
            return
        if self.path.startswith("/super-targets"):
            self.serve_super_targets()
            return
        if self.path.startswith("/app-splash"):
            self.serve_splash_post()
            return
        if self.path.startswith("/siril-package"):
            self.serve_siril_package()
            return
        if self.path.startswith("/app-update"):
            self.serve_update(apply=True)
            return
        if self.path.startswith("/user-pipelines"):
            self.serve_user_pipelines_post()
            return
        if self.path.startswith("/seestar-plan"):
            self.serve_seestar_plan_post()
            return
        if self.path.startswith("/bank-plan"):
            self.serve_bank_plan_post()
            return
        if self.path.startswith("/device-definition"):
            self.serve_device_definition_post()
            return
        if self.path.startswith("/node-settings"):
            self.serve_node_settings_post()
            return
        if self.path.startswith("/run-pipeline"):
            self.serve_run_pipeline_post()
            return
        if self.path.startswith("/science-inspect"):
            self.serve_science_inspect_post()
            return
        if self.path.startswith("/system-pause"):
            self.serve_system_pause()
            return
        if self.path.startswith("/pipeline-test"):
            self.serve_pipeline_test_post()
            return
        if self.path.startswith("/dome-snapshot"):
            self.serve_dome_snapshot()
            return
        if self.path == "/dome-capture":
            self.serve_dome_capture()
            return
        # No other POST routes — reject cleanly instead of a mysterious 501.
        self._send_json({"ok": False, "error": "no POST route matches"}, status=404)

    # ── /rescan ───────────────────────────────────────────────────────────────
    # Runs rescan.py in-process via subprocess and returns the result as JSON.
    # The script rebuilds data/photos.json by walking photos/ — anything newly
    # dropped in there shows up after the client reloads. Capped at 120 s so a
    # runaway scan can't pin the request thread forever.
    def serve_rescan(self) -> None:
        script = Path(ROOT) / "src" / "rescan.py"
        if not script.exists():
            self._send_json({"ok": False, "error": "rescan.py not found"}, status=500)
            return
        if getattr(sys, "frozen", False):
            # Frozen launcher (Start Album.exe): sys.executable is the EXE
            # itself, so a subprocess would recursively spawn album instances.
            # Run rescan.py in-process instead.
            import io
            import runpy
            from contextlib import redirect_stderr, redirect_stdout
            buf = io.StringIO()
            rc = 0
            try:
                with redirect_stdout(buf), redirect_stderr(buf):
                    runpy.run_path(str(script), run_name="__main__")
            except SystemExit as e:
                rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
            except Exception as e:
                buf.write(f"\n{type(e).__name__}: {e}")
                rc = 1
            self._send_json({
                "ok": rc == 0,
                "returncode": rc,
                "stdout": buf.getvalue()[-4000:],
                "stderr": "",
            }, status=200 if rc == 0 else 500)
            return
        try:
            result = subprocess.run(
                [sys.executable, str(script)],
                capture_output=True, text=True, timeout=120,
                encoding="utf-8", errors="replace",
                cwd=str(Path(ROOT)),
            )
        except subprocess.TimeoutExpired:
            self._send_json({"ok": False, "error": "rescan timed out after 120 s"}, status=504)
            return
        except Exception as e:
            self._send_json({"ok": False, "error": str(e)}, status=500)
            return
        ok = result.returncode == 0
        self._send_json({
            "ok": ok,
            "returncode": result.returncode,
            # Cap output so a verbose scan can't balloon the response.
            "stdout": (result.stdout or "")[-4000:],
            "stderr": (result.stderr or "")[-2000:],
        }, status=200 if ok else 500)

    # ── /horizon-profile ──────────────────────────────────────────────────────
    # The local horizon — what the sky is BLOCKED by at a given site (walls,
    # trees, the house). Stored at data/horizon.json as:
    #   { "<lat>,<lon>": {"alts": [36 × (deg|null)], "updatedAt": iso,
    #                     "label": "…"}, ... }
    # keyed by a ~100 m site cell, because the obstruction belongs to the
    # yard rather than to the exact tripod position.
    #
    # This lives server-side for the same reason the recapture flags do: it
    # is a property of the PLACE, and tracing it on the Mac should not leave
    # the Windows box and the phone recommending targets behind the house.
    # GET returns every site. POST body: { "key": "...", "profile": {...} }
    # and replaces that site's profile wholesale — the profile is edited as
    # one shape, so merging bucket by bucket would invent a horizon that
    # neither observer ever saw.
    #
    # A profile carries two layers, believed for different lengths of time:
    # `wall` is structure and persists, `marks` are tonight's individual eye
    # taps and expire with the session. Either may be absent.
    #
    # Both 36 and 360 entries are accepted. 36 was the original 10° bucket
    # and real profiles were written at it; refusing them would strand a
    # horizon someone had already traced, and the client rescales on read.
    HORIZON_SIZES = (36, 360)

    def _horizon_path(self) -> Path:
        return Path(ROOT) / "data" / "horizon.json"

    def _horizon_load(self) -> dict:
        try:
            return json.loads(self._horizon_path().read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    # -------------------------------------------------- obstruction profile traced on wide-camera photos
    # Owner 12-18: "we stitch them together and then I draw the line where the obstructions are and we generate a
    # pattern from it." tools/horizon_pano.py stitches; the page draws the line; the profile is saved by the page.
    # The panorama shows the observer's surroundings: local requests only, never in git, never published.
    _PANO_DIR = Path(ROOT) / "data" / "horizon_pano"

    @staticmethod
    def _pano_safe(sid: str) -> str:
        return re.sub(r"[^A-Za-z0-9_-]+", "_", sid or "").strip("_")[:80] or "pano"

    def _pano_run(self, args: list, timeout: int):
        py = self._python_exe()
        if not py:
            return None, "no Python found to run the stitcher"
        try:
            r = subprocess.run([py, str(Path(ROOT) / "tools" / "horizon_pano.py"), *args], cwd=str(ROOT),
                               capture_output=True, text=True, encoding="utf-8", errors="replace",
                               timeout=timeout, **_no_window())
        except subprocess.TimeoutExpired:
            return None, "the stitcher took too long"
        if r.returncode:
            tail = [ln for ln in (r.stdout + r.stderr).splitlines() if ln.strip() and not ln.startswith("@@WL")]
            return None, (tail[-1] if tail else "the stitcher failed")[-300:]
        return r.stdout, None

    def serve_horizon_pano_get(self) -> None:
        """GET /horizon-pano/sessions | /horizon-pano/meta?id=… | /horizon-pano/image?id=…"""
        path = self.path.split("?", 1)[0].rstrip("/")
        qs = urllib.parse.parse_qs(self.path.split("?", 1)[1] if "?" in self.path else "")
        sid = (qs.get("id") or [""])[0]
        if path == "/horizon-pano/sessions":
            out, err = self._pano_run(["--list-json"], 180)
            if err:
                self._send_json({"ok": False, "error": err}, status=500)
                return
            try:
                ses = json.loads(out.strip().splitlines()[-1]) if out.strip() else []
            except (ValueError, IndexError):
                ses = []
            self._send_json({"ok": True, "sessions": ses}, extra_headers={"Cache-Control": "no-store"})
            return
        base = self._PANO_DIR / self._pano_safe(sid)
        if path == "/horizon-pano/meta":
            f = base.with_suffix(".json")
            if not sid or not f.is_file():
                self._send_json({"ok": False, "error": "not stitched yet"}, status=404)
                return
            self._send_json({"ok": True, "meta": json.loads(f.read_text(encoding="utf-8"))},
                            extra_headers={"Cache-Control": "no-store"})
            return
        if path == "/horizon-pano/image":
            f = base.with_suffix(".jpg")
            if not sid or not f.is_file():
                self.send_error(404)
                return
            body = f.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "private, max-age=86400")     # the page asks with ?v=<built>
            self.end_headers()
            self.wfile.write(body)
            return
        self._send_json({"ok": False, "error": "unknown"}, status=404)

    def serve_horizon_pano_build(self) -> None:
        """POST /horizon-pano/build {"id": "<folder>|<night>"} -> stitches (seconds) and returns the meta."""
        try:
            n = int(self.headers.get("Content-Length") or "0")
            payload = json.loads((self.rfile.read(n) if n > 0 else b"{}").decode("utf-8") or "{}")
        except (ValueError, json.JSONDecodeError):
            self._send_json({"ok": False, "error": "bad JSON"}, status=400)
            return
        sid = str(payload.get("id") or "")
        folder = sid.partition("|")[0]
        if (not sid or len(sid) > 200 or "|" not in sid or not folder or folder.startswith(".")
                or any(c in folder for c in "/\\:")):
            self._send_json({"ok": False, "error": "pick a wide-camera night"}, status=400)
            return
        _, err = self._pano_run(["--session", sid], 900)
        f = (self._PANO_DIR / self._pano_safe(sid)).with_suffix(".json")
        if err or not f.is_file():
            self._send_json({"ok": False, "error": err or "no panorama written"}, status=500)
            return
        self._send_json({"ok": True, "meta": json.loads(f.read_text(encoding="utf-8"))})

    def serve_horizon_get(self) -> None:
        self._send_json(self._horizon_load(), status=200)

    def serve_day_score_post(self) -> None:
        """Log the Day Score's forecast per night (owner 2026-12-08: "Cache the day score next to the day and
        for subs that come back for that day, you can update the day score with respect to the sub quality,
        that means the day score will be calibrated over time."). One file per night under data/day_scores/
        (git-ignored, per person); each weather fetch appends one snapshot (deduped by fetchedAt). The
        payload carries the hourly scores and every model's cloud, never the site location."""
        if self._deny_remote():
            return
        try:
            length = int(self.headers.get("Content-Length") or "0")
            if length > 2_000_000:
                self._send_json({"ok": False, "error": "too large"}, status=413)
                return
            payload = json.loads((self.rfile.read(length) if length > 0 else b"").decode("utf-8") or "{}")
        except (ValueError, json.JSONDecodeError) as e:
            self._send_json({"ok": False, "error": f"bad JSON: {e}"}, status=400)
            return
        night = str(payload.get("night") or "")
        snap = payload.get("snapshot")
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", night) or not isinstance(snap, dict):
            self._send_json({"ok": False, "error": "need night (YYYY-MM-DD) + snapshot"}, status=400)
            return
        for k in ("lat", "lon", "weatherFor", "latitude", "longitude"):
            snap.pop(k, None)
        d = Path(ROOT) / "data" / "day_scores"
        d.mkdir(parents=True, exist_ok=True)
        f = d / f"{night}.json"
        try:
            doc = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        except (OSError, json.JSONDecodeError):
            doc = {}
        snaps = doc.get("snapshots") or []
        if any(x.get("fetchedAt") == snap.get("fetchedAt") for x in snaps):
            self._send_json({"ok": True, "kept": len(snaps), "dup": True})
            return
        # owner 2026-12-11: "ensure that the day score for today is being logged so that when I get the subs in for
        # tonight, the hour by hour score tracks really what my telescope sees". The app posts every ~80 s, so the old
        # "last 48" kept one hour and the forecast from before the first sub was gone by morning: the calibration had
        # used 0 of 60 nights. One snapshot per DAY_SCORE_SLOT_MIN slot (the latest in it), 30 h of them.
        DAY_SCORE_SLOT_MIN = 15
        def _slot(x):
            try:
                return int(_dt.datetime.fromisoformat(str(x.get("loggedAt")).replace("Z", "+00:00")).timestamp()
                           // (DAY_SCORE_SLOT_MIN * 60))
            except (TypeError, ValueError):
                return None
        if snaps and _slot(snaps[-1]) is not None and _slot(snaps[-1]) == _slot(snap):
            snaps = snaps[:-1]
        snaps = (snaps + [snap])[-(30 * 60 // DAY_SCORE_SLOT_MIN):]
        doc = {"night": night, "snapshots": snaps, "measured": doc.get("measured")}
        tmp = f.with_suffix(".part")
        tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        tmp.replace(f)
        self._send_json({"ok": True, "kept": len(snaps)})

    def serve_horizon_post(self) -> None:
        try:
            length = int(self.headers.get("Content-Length") or "0")
            raw = self.rfile.read(length) if length > 0 else b""
            payload = json.loads(raw.decode("utf-8") or "{}")
        except (ValueError, json.JSONDecodeError) as e:
            self._send_json({"ok": False, "error": f"bad JSON: {e}"}, status=400)
            return
        key = (payload.get("key") or "").strip()
        profile = payload.get("profile")
        if not key or not isinstance(profile, dict):
            self._send_json({"ok": False, "error": "need key + profile"}, status=400)
            return
        # The key is used as a JSON object key and nothing else — no path is
        # ever built from it — but bound it anyway so a hostile client cannot
        # grow the file without limit.
        if len(key) > 40:
            self._send_json({"ok": False, "error": "key too long"}, status=400)
            return
        def clean_layer(name):
            """None if absent; a list of null/0-90 if present; str on error."""
            raw = profile.get(name)
            if raw is None:
                return None
            if not isinstance(raw, list) or len(raw) not in self.HORIZON_SIZES:
                return f"{name} must have {' or '.join(map(str, self.HORIZON_SIZES))} entries"
            out = []
            for v in raw:
                if v is None:
                    out.append(None)        # unsampled — NOT the same as 0
                elif isinstance(v, (int, float)) and 0 <= v <= 90:
                    out.append(round(float(v), 2))
                else:
                    return f"{name} must be null or 0-90"
            return out

        layers = {}
        for name in ("wall", "marks", "alts", "ceiling"):
            got = clean_layer(name)
            if isinstance(got, str):
                self._send_json({"ok": False, "error": got}, status=400)
                return
            if got is not None:
                layers[name] = got
        if not layers:
            self._send_json({"ok": False, "error": "need a wall, marks or ceiling layer"},
                            status=400)
            return
        # The typed window is kept alongside the layers it wrote, so the editor
        # reopens with the measurements rather than having to infer them back
        # out of 360 buckets.  Values are bounded exactly like the layer values.
        window = None
        raw_window = profile.get("window")
        if isinstance(raw_window, list):
            window = []
            for row in raw_window[:36]:
                if not isinstance(row, dict):
                    continue
                try:
                    az = float(row.get("az"))
                    lo = float(row.get("min"))
                    hi = float(row.get("max"))
                except (TypeError, ValueError):
                    continue
                if not all(math.isfinite(v) for v in (az, lo, hi)):
                    continue
                window.append({"az": round(((az % 360) + 360) % 360, 2),
                               "min": round(min(90.0, max(0.0, lo)), 2),
                               "max": round(min(90.0, max(0.0, hi)), 2)})
        # owner 12-20: "add a green buffer line to where there are trees. The house is never changing" -- the tree
        # stretches, [from, to] clockwise azimuths; the page raises them by its tree buffer and sways only them
        trees = None
        raw_trees = profile.get("trees")
        if isinstance(raw_trees, list):
            trees = []
            for row in raw_trees[:36]:
                try:
                    a, b = float(row[0]), float(row[1])
                except (TypeError, ValueError, IndexError, KeyError):
                    continue
                if math.isfinite(a) and math.isfinite(b):
                    trees.append([round(a % 360, 2), round(b % 360, 2)])
        data = self._horizon_load()
        data[key] = {
            **layers,
            **({"window": window} if window is not None else {}),
            **({"trees": trees} if trees else {}),
            "marksSession": str(profile.get("marksSession") or "")[:20],
            "updatedAt": str(profile.get("updatedAt") or "")[:40],
            "label": str(profile.get("label") or "")[:120],
        }
        # A named profile ("pattern:<name>", owner 2026-12-09) keeps where it was saved, so the app can
        # SUGGEST it after a move.  Plain numbers only; the file is local and git-ignored.
        if key.startswith("pattern:"):
            for k, lim in (("lat", 90.0), ("lon", 180.0)):
                v = profile.get(k)
                if isinstance(v, (int, float)) and math.isfinite(v) and -lim <= v <= lim:
                    data[key][k] = round(float(v), 5)
        p = self._horizon_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(p, json.dumps(data, indent=1), encoding="utf-8")
        self._send_json({"ok": True, "sites": len(data)}, status=200)

    # ── /recapture-flags ──────────────────────────────────────────────────────
    # Read/write sidecar for the "flag this photo for a re-shoot" feature.
    # Stored at data/recapture.json as:
    #   { "photos/foo.jpg": {"flagged": bool, "note": str, "flaggedAt": iso},
    #     ... }
    # GET returns the whole map so the album grid can render badges without
    # a request per photo. POST body:
    #   { "path": "photos/foo.jpg", "flagged": true|false, "note": "…" }
    # A POST with flagged=false removes the entry entirely.
    def _recapture_path(self) -> Path:
        return Path(ROOT) / "data" / "recapture.json"

    def _recapture_load(self) -> dict:
        try:
            return json.loads(self._recapture_path().read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def _recapture_save(self, data: dict) -> None:
        p = self._recapture_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(p, json.dumps(data, indent=1), encoding="utf-8")

    def serve_recapture_get(self) -> None:
        self._send_json(self._recapture_load(), status=200)

    def serve_recapture_post(self) -> None:
        try:
            length = int(self.headers.get("Content-Length") or "0")
            raw = self.rfile.read(length) if length > 0 else b""
            payload = json.loads(raw.decode("utf-8") or "{}")
        except (ValueError, json.JSONDecodeError) as e:
            self._send_json({"ok": False, "error": f"bad JSON: {e}"}, status=400)
            return
        photo_rel = (payload.get("path") or "").strip()
        if not photo_rel or not photo_rel.startswith("photos/"):
            self._send_json({"ok": False, "error": "path must live under photos/"}, status=400)
            return
        # Reject path traversal — resolved path must sit inside photos/.
        try:
            resolved = (Path(ROOT) / photo_rel).resolve()
            resolved.relative_to((Path(ROOT) / "photos").resolve())
        except (ValueError, OSError):
            self._send_json({"ok": False, "error": "path escapes photos/"}, status=403)
            return
        flagged = bool(payload.get("flagged"))
        note = (payload.get("note") or "").strip()[:500]  # cap so no runaway notes
        data = self._recapture_load()
        if flagged:
            data[photo_rel] = {
                "flagged": True,
                "note": note,
                "flaggedAt": data.get(photo_rel, {}).get("flaggedAt")
                             or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
        else:
            data.pop(photo_rel, None)
        try:
            self._recapture_save(data)
        except Exception as e:
            self._send_json({"ok": False, "error": f"save failed: {e}"}, status=500)
            return
        self._send_json({"ok": True, "flags": data}, status=200)

    def end_headers(self):
        # The previous default (no cache-control) let browsers heuristically
        # cache index.html for minutes — meaning a freshly edited app.js /
        # style.css would NEVER be picked up until a hard reload, because the
        # stale index.html still pointed at the previous ?v=N cache buster.
        # Setting no-store on every dev-server response makes plain reloads
        # always reach for the latest file. JSON-API responses set their own
        # Cache-Control further down and aren't affected (this header is
        # already on the response at that point but their value wins for the
        # ones explicitly opting in to caching).
        path = (self.path or "").split("?")[0]
        # /location and the proxy endpoints set their own Cache-Control —
        # don't append a second one (would duplicate the header).
        if path.startswith(_PARALLEL_FILES):
            # a dome section: keep it, but ask again each time (Last-Modified -> 304), so a re-baked section shows at once
            self.send_header("Cache-Control", "no-cache")
        elif path not in ("/location", "/bortle") and not path.startswith(
            ("/horizons-api", "/astrometry-solve", "/cloud-grid", "/weather-forecast", "/tiles/")
        ):
            self.send_header("Cache-Control", "no-store, must-revalidate")
        super().end_headers()

    def do_OPTIONS(self):
        if (self.path.startswith("/horizons-api")
                or self.path == "/location"
                or self.path.startswith("/astrometry-solve")
                or self.path.startswith("/recapture-flags")
                or self.path.startswith("/horizon-profile")):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()
            return
        super().do_OPTIONS() if hasattr(super(), "do_OPTIONS") else self.send_error(405)

    # ── /astrometry-solve?photo=<rel>&ra=<hours>&dec=<deg>&fov=<deg>&force=1 ──
    # Runs ASTAP on the named photo (must live under photos/) and returns the
    # WCS solution as JSON. Per-photo results are cached on disk in
    # data/astap_cache.json keyed by (path, mtime) so a re-render is instant.
    def serve_astrometry_solve(self) -> None:
        params = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        photo_rel = (params.get("photo", [""])[0] or "").strip()
        if not photo_rel:
            self._send_json({"solved": False, "error": "missing 'photo' parameter"}, status=400)
            return
        # Reject anything outside photos/ — no arbitrary file reads
        photos_root = Path(ROOT) / "photos"
        try:
            target = (Path(ROOT) / photo_rel).resolve()
            photos_root.resolve().relative_to(photos_root.resolve())  # cheap sanity
            target.relative_to(photos_root.resolve())
        except ValueError:
            self._send_json({"solved": False, "error": "photo path must be under photos/"}, status=403)
            return
        except FileNotFoundError:
            self._send_json({"solved": False, "error": "photo not found"}, status=404)
            return
        if not target.exists():
            self._send_json({"solved": False, "error": "photo not found"}, status=404)
            return

        mtime = target.stat().st_mtime
        force = params.get("force", ["0"])[0] in ("1", "true", "yes")
        cached = _astap_cache_peek().get(photo_rel) if not force else None
        if cached and abs(cached.get("mtime", -1) - mtime) < 1.0:
            self._send_json(cached["result"], status=200, extra_headers={"X-Astap-Cache": "hit"})
            return
        cache = _astap_cache_load()                      # a miss: our own copy to add to and save

        def _f(name):
            try:
                return float(params[name][0]) if name in params else None
            except (ValueError, IndexError):
                return None

        result = _run_astap(str(target),
                            ra_hours=_f("ra"),
                            dec_deg=_f("dec"),
                            fov_deg=_f("fov"))
        # Cache regardless of success so we don't re-attempt failed solves on
        # every render; the user can pass force=1 to retry.
        cache[photo_rel] = {"mtime": mtime, "result": result}
        try:
            _astap_cache_save(cache)
        except Exception as e:
            result.setdefault("warnings", []).append(f"cache write failed: {e}")
        self._send_json(result, status=200 if result.get("solved") else 422,
                        extra_headers={"X-Astap-Cache": "miss"})

    # ── System Actions ────────────────────────────────────────────────────
    #
    # Runs the deposit stages (tools/deposit_stage.py) from the album's own
    # UI, so a night is a column of buttons rather than twenty typed
    # commands. Three things about this server shape the design:
    #
    # 1. IT IS SINGLE-THREADED. socketserver.TCPServer + one handler, so a
    #    synchronous subprocess.run() in a request blocks the WHOLE app —
    #    which is what /rescan does today, capped at 120 s for that reason.
    #    A deposit stage runs for minutes, so the work happens on a
    #    background thread and the request returns immediately; the panel
    #    polls /system-status, which only reads a small JSON file.
    #
    # 2. IT BINDS 0.0.0.0 AND HAS NO AUTH. That is deliberate — the phone on
    #    the WiFi is meant to reach the album. But these routes run scripts
    #    and one of them force-pushes a public website, so they are refused
    #    for anything that is not loopback. Reading the album from your phone
    #    keeps working; driving a deposit from it does not.
    #
    # 3. FAILURES DO NOT STOP A RUN, and every stage keeps its full log —
    #    that policy lives in deposit_stage.py, not here. This endpoint only
    #    starts it and reports what it wrote.
    _system_thread = None
    _system_lock = threading.Lock()
    # The running stage's process and its run id (owner 2026-11-29: "in the APP add a stop
    # button"). The run id is kept because a press names its OBSERVING night (press_button.py),
    # so a run started on the 27th logs under 2026-11-27 and a poll that guessed "today" found
    # nothing at all two days later.
    _system_proc = None
    _system_run_id = None
    _system_stopped = False

    def _is_local(self) -> bool:
        host = (self.client_address[0] or "")
        return host in ("127.0.0.1", "::1", "localhost")

    def _deny_remote(self) -> bool:
        """True if the request was refused. See note 2 above."""
        if self._is_local():
            return False
        self._send_json({"ok": False, "error":
                         "System Actions are localhost-only. This server is "
                         "reachable on your network and has no authentication, "
                         "and these routes run scripts."}, status=403)
        return True

    # ── /storage ──────────────────────────────────────────────────────────
    # The headline's storage tile (owner 2026-12-09). This route must return
    # in milliseconds: it reads the cached data/storage.json, adds a LIVE
    # shutil.disk_usage for the drive, and if the cache is older than 6 h it
    # launches tools/storage_report.py detached. The walk takes minutes on a
    # 1 TB archive, so the request never waits for it; a lock file stops a
    # second walk and the page asks again a little later.
    STORAGE_CACHE_MAX_AGE_S = 6 * 60 * 60
    STORAGE_LOCK_STALE_S = 30 * 60

    def serve_storage(self) -> None:
        if not self._is_local():
            self._send_json({"ok": False, "error":
                             "Storage is localhost-only, like the other action routes."}, status=403)
            return
        cache_path = Path(ROOT) / "data" / "storage.json"
        lock_path = Path(ROOT) / "data" / "storage.lock"
        cached = None
        age = None
        try:
            age = max(0.0, time.time() - cache_path.stat().st_mtime)
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if not isinstance(cached, dict):
                cached = None
        except (OSError, ValueError):
            cached = None

        refreshing = False
        refresh_error = ""
        if cached is None or age is None or age > self.STORAGE_CACHE_MAX_AGE_S:
            # A crashed walk must not block every future refresh.
            try:
                if lock_path.exists() and time.time() - lock_path.stat().st_mtime > self.STORAGE_LOCK_STALE_S:
                    lock_path.unlink()
            except OSError:
                pass
            started = False
            try:
                fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                try:
                    os.write(fd, str(os.getpid()).encode("ascii"))
                finally:
                    os.close(fd)
                started = True
            except FileExistsError:
                pass                    # another walk is already running
            except OSError as e:
                refresh_error = f"could not create the storage lock: {e}"
            if started:
                # sys.executable is Start Album.exe when frozen, and handing
                # it this script would launch a second album, not Python.
                py = self._python_exe()
                if not py:
                    refresh_error = "no Python interpreter found to run the storage walk"
                    try:
                        lock_path.unlink()
                    except OSError:
                        pass
                else:
                    try:
                        script = Path(ROOT) / "tools" / "storage_report.py"
                        flags = getattr(subprocess, "DETACHED_PROCESS", 0) | \
                                getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                        subprocess.Popen(
                            [py, "-u", str(script), "--lock", str(lock_path)],
                            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, close_fds=True, creationflags=flags,
                        )
                        refreshing = True
                    except OSError as e:
                        refresh_error = f"could not start the storage walk: {e}"
                        try:
                            lock_path.unlink()
                        except OSError:
                            pass
            elif lock_path.exists():
                refreshing = True       # someone else's walk is in flight

        try:
            du = shutil.disk_usage(str(ROOT))
            disk = {
                "total_bytes": int(du.total),
                "used_bytes": int(du.used),
                "free_bytes": int(du.free),
                "percent_free": round(100.0 * du.free / du.total, 1) if du.total else 0.0,
            }
        except OSError:
            disk = (cached or {}).get("disk") or {
                "total_bytes": 0, "used_bytes": 0, "free_bytes": 0, "percent_free": 0.0,
            }

        self._send_json({
            "ok": True,
            "storage": cached,             # the cached file verbatim, or null while the first walk runs
            "limits": self._storage_limits(cached),   # the cap + warning in force (owner 2026-12-10)
            "disk": disk,                  # live, every request
            "cache_age_s": round(age, 1) if age is not None else None,
            "refreshing": refreshing,
            "refresh_error": refresh_error,
        })

    # ── /storage-limits ─────────────────────────────────────────────────────
    # Settings -> System -> Storage (owner 2026-12-10: "have the cap limit and the warn limit"). The rule lives in
    # tools/storage_report.py (limits / check_new_data), shared with the deposit and its preflight; this route only
    # saves the owner's fixed values (GB, null = automatic) to data/storage_limits.json.
    _storage_report_mod = None

    @classmethod
    def _storage_report(cls):
        if cls._storage_report_mod is None:
            import importlib.util
            spec = importlib.util.spec_from_file_location("storage_report", os.path.join(ROOT, "tools", "storage_report.py"))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            cls._storage_report_mod = mod
        return cls._storage_report_mod

    def _storage_limits(self, cached):
        try:
            return self._storage_report().limits(cached or {})
        except Exception as e:                       # the headline still shows the walk without a cap
            return {"error": str(e)}

    def serve_storage_limits_post(self) -> None:
        if not self._is_local():
            self._send_json({"ok": False, "error": "Storage limits are localhost-only."}, status=403)
            return
        try:
            length = int(self.headers.get("Content-Length") or "0")
            payload = json.loads((self.rfile.read(length) if length > 0 else b"{}").decode("utf-8") or "{}")
        except (ValueError, json.JSONDecodeError) as e:
            self._send_json({"ok": False, "error": f"bad JSON: {e}"}, status=400)
            return
        def gb(v):
            if v is None or v == "":
                return None
            try:
                f = float(v)
            except (TypeError, ValueError):
                raise ValueError(f"not a number of GB: {v!r}")
            if not (0 < f < 100000):
                raise ValueError(f"out of range: {f} GB")
            return f
        try:
            cap, warn = gb(payload.get("cap_gb")), gb(payload.get("warn_gb"))
            if cap is not None and warn is not None and warn > cap:
                raise ValueError("the warning must be at or below the cap")
            sr = self._storage_report()
            sr.save_limits(cap, warn)
            try:
                cached = json.loads((Path(ROOT) / "data" / "storage.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                cached = {}
            self._send_json({"ok": True, "limits": sr.limits(cached)})
        except ValueError as e:
            self._send_json({"ok": False, "error": str(e)}, status=400)
        except Exception as e:
            self._send_json({"ok": False, "error": f"{type(e).__name__}: {e}"}, status=500)

    # ── /app-splash ───────────────────────────────────────────────────────────
    # Settings -> Loading screen (owner 2026-11-29: "edit anything about the app. Even the loading
    # screen image"). The picture is baked into Start Album.exe by PyInstaller's splash, so a new one
    # means: make web/icons/splash.png from the chosen photo, rebuild the EXE into dist/, then swap
    # it in. A running EXE cannot be overwritten on Windows but CAN be renamed, so the old one moves
    # to "Start Album.old.exe" and the new one takes its name; it shows from the next start.
    _splash_job: dict = {"state": "idle"}

    def serve_dome_snapshot(self) -> None:
        """A snapshot taken in the app's dome: saved in snapshots/ beside the app, and that folder opens with it
        selected (owner 2026-12-14). Body = the JPEG itself; ?name= the dome's own name for it; ?open=0 only saves."""
        if self._deny_remote():
            return
        q = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = 0
        if not 0 < n <= 120_000_000:
            self._send_json({"ok": False, "error": "no picture, or over 120 MB"}, status=400)
            return
        data = self.rfile.read(n)
        if len(data) != n or data[:3] != b"\xff\xd8\xff":
            self._send_json({"ok": False, "error": "not a JPEG"}, status=400)
            return
        name = re.sub(r"[^A-Za-z0-9_.+-]", "", (q.get("name") or ["sky.jpg"])[0])
        name = re.sub(r"\.jpe?g$", "", name)[:80].strip(".") or "sky"
        d = Path(ROOT) / "snapshots"
        f = d / f"{_dt.datetime.now():%Y-%m-%d_%H%M%S}_{name}.jpg"
        try:
            d.mkdir(exist_ok=True)
            tmp = f.with_suffix(".part")
            tmp.write_bytes(data)
            os.replace(tmp, f)
        except OSError as e:
            self._send_json({"ok": False, "error": str(e)}, status=500)
            return
        if os.name == "nt" and (q.get("open") or ["1"])[0] != "0":
            subprocess.Popen(f'explorer /select,"{f}"')                 # one string: explorer reads its own quoting
        self._send_json({"ok": True, "file": f"snapshots/{f.name}", "bytes": n})

    # A custom frame of the dome drawn at the telescope's own pixel density (owner 2026-12-16: "take a custom frame of
    # the sky dome and end up with a crisp massive image"; "keep the real pixel density of our telescope"). WebGL and
    # the canvas held the dome's own capture to 16 MP (a 24 x 10 deg frame at 259 px/deg against the telescope's 983);
    # tools/dome_capture.py draws the same region from the finest tiles into snapshots/. It runs beside this
    # single-threaded server, and the dome polls /dome-capture-status.
    _capture_job: dict = {"state": "idle"}

    def serve_dome_capture(self) -> None:
        if self._deny_remote():
            return
        if Handler._capture_job.get("state") == "running":
            self._send_json({"ok": False, "error": "a capture is already being drawn"}, status=409)
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}") if 0 < n <= 100_000 else {}
            r = body["region"]
            reg = {k: [float(v) for v in r[k]][:3] for k in ("c", "r", "u")}
            reg.update(hwRad=float(r["hwRad"]), hhRad=float(r["hhRad"]))
            gain = float(body.get("gain") or 1.0)
        except (ValueError, KeyError, TypeError) as e:
            self._send_json({"ok": False, "error": f"bad capture request: {e}"}, status=400)
            return
        if not (0 < reg["hwRad"] < 1.4 and 0 < reg["hhRad"] < 1.4 and 0.05 <= gain <= 20):
            self._send_json({"ok": False, "error": "that region or brightness is out of range"}, status=400)
            return
        py = self._python_exe()
        if not py:
            self._send_json({"ok": False, "error": "no Python found to draw the capture"}, status=500)
            return
        name = re.sub(r"[^A-Za-z0-9_.+-]", "", str(body.get("name") or "sky.jpg"))
        name = re.sub(r"\.jpe?g$", "", name)[:80].strip(".") or "sky"
        stamp = f"{_dt.datetime.now():%Y-%m-%d_%H%M%S}"
        f = Path(ROOT) / "snapshots" / f"{stamp}_{name}.jpg"
        jf = Path(ROOT) / "data" / ".dome_capture" / "job.json"
        try:
            jf.parent.mkdir(parents=True, exist_ok=True)
            jf.write_text(json.dumps({"region": reg, "name": name, "gain": gain, "out": str(f)}), encoding="utf-8")
        except OSError as e:
            self._send_json({"ok": False, "error": str(e)}, status=500)
            return
        opener = body.get("open", True)

        def job() -> None:
            st = Handler._capture_job
            try:
                p = subprocess.Popen([py, "-u", str(Path(ROOT) / "tools" / "dome_capture.py"), str(jf)], cwd=str(ROOT),
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                     errors="replace", **_no_window())
                res, tail = None, []
                for line in p.stdout:
                    line = line.rstrip()
                    if line.startswith("@@DONE "):
                        res = json.loads(line[7:])
                    elif line.startswith("@@ "):
                        pct, _, text = line[3:].partition(" ")
                        st.update(pct=float(pct), step=text)
                    elif line:
                        tail = (tail + [line])[-8:]
                p.wait()
                if not res or not res.get("ok"):
                    raise RuntimeError((res or {}).get("error") or "\n".join(tail)[-400:] or f"exit {p.returncode}")
                res["file"] = f"snapshots/{f.name}"
                st.update(state="done", pct=100, step="done", result=res)
                if os.name == "nt" and opener:
                    subprocess.Popen(f'explorer /select,"{f}"')            # one string: explorer reads its own quoting
            except Exception as e:                 # noqa: BLE001 -- reported to the dome
                st.update(state="error", error=str(e)[-400:])

        Handler._capture_job = {"state": "running", "pct": 0, "step": "starting…", "id": stamp}
        threading.Thread(target=job, daemon=True).start()
        self._send_json({"ok": True, "id": stamp})

    def serve_splash_post(self) -> None:
        if self._deny_remote():
            return
        if Handler._splash_job.get("state") == "running":
            self._send_json({"ok": False, "error": "a rebuild is already running"}, status=409)
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            src = str(json.loads(self.rfile.read(n) or b"{}").get("src") or "")
        except (ValueError, OSError):
            self._send_json({"ok": False, "error": "bad request"}, status=400)
            return
        photos = (Path(ROOT) / "photos").resolve()
        path = (Path(ROOT) / src).resolve()
        if photos not in path.parents or not path.is_file():
            self._send_json({"ok": False, "error": "pick a photo from the album"}, status=400)
            return
        py = self._python_exe()
        if not py:
            self._send_json({"ok": False, "error": "no Python found to rebuild the launcher"}, status=500)
            return

        def job() -> None:
            st = Handler._splash_job
            try:
                st.update(state="running", step="making the picture…", error=None)
                kw = dict(cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
                          errors="replace", **_no_window())
                r = subprocess.run([py, str(Path(ROOT) / "tools" / "make_splash.py"), "--src", str(path)],
                                   timeout=120, **kw)
                if r.returncode:
                    raise RuntimeError((r.stdout + r.stderr)[-400:] or "make_splash failed")
                st.update(step="rebuilding Start Album.exe (about 2 minutes)…")
                r = subprocess.run([py, "-m", "PyInstaller", "--noconfirm",
                                    str(Path(ROOT) / "tools" / "album_launcher.spec")], timeout=900, **kw)
                new = Path(ROOT) / "dist" / "Start Album.exe"
                if r.returncode or not new.is_file():
                    raise RuntimeError((r.stdout + r.stderr)[-400:] or "PyInstaller failed")
                live, old = Path(ROOT) / "Start Album.exe", Path(ROOT) / "Start Album.old.exe"
                st.update(step="swapping in the new launcher…")
                if old.exists():
                    try:
                        old.unlink()
                    except OSError:
                        pass                       # an older copy still running: leave it
                if live.exists():
                    live.rename(old)
                shutil.copy2(new, live)
                st.update(state="done", step="done")
            except Exception as e:                 # noqa: BLE001 -- reported to the Settings page
                st.update(state="error", error=str(e)[-400:])

        Handler._splash_job = {"state": "running", "step": "starting…"}
        threading.Thread(target=job, daemon=True).start()
        self._send_json({"ok": True})

    # ── pausing a render (owner 2026-11-29: "I should be able to test a pipeline in the pipeline editor
    # because renders can always be paused") ─────────────────────────────────────────────────────────
    # The running render's process tree (rebuild_all, its photo workers, Siril, GraXpert, StarNet) is
    # SUSPENDED, not stopped: it keeps its memory and carries on exactly where it was on resume. The
    # pipeline's own GPU steps take no lock, so a frozen render can hold nothing a test waits for.
    _pause_state: dict = {"paused": False}

    def _render_tree(self) -> list:
        try:
            import psutil
        except ImportError:
            return []
        proc = Handler._system_proc
        roots = [proc.pid] if proc is not None and proc.poll() is None else []
        orphan = self._orphan_run_pid()
        if orphan:
            roots.append(orphan)
        out, seen = [], set()
        for pid in roots:
            try:
                p = psutil.Process(pid)
                for q in [p, *p.children(recursive=True)]:
                    if q.pid not in seen:
                        seen.add(q.pid)
                        out.append(q)
            except psutil.Error:
                continue
        return out

    def _set_paused(self, on: bool, why: str = "") -> tuple[bool, str]:
        tree = self._render_tree()
        if not tree:
            return False, "nothing is rendering"
        n = 0
        for p in tree:
            try:
                (p.suspend if on else p.resume)()
                n += 1
            except Exception:                                  # noqa: BLE001 -- a process that just ended
                pass
        Handler._pause_state = {"paused": on, "why": why if on else "",
                                "since": time.strftime("%H:%M") if on else ""}
        try:
            (Path(ROOT) / "data" / "render_progress" / "paused.json").write_text(
                json.dumps(Handler._pause_state), encoding="utf-8")
        except OSError:
            pass
        return True, f"{'paused' if on else 'resumed'} {n} processes"

    def serve_system_pause(self) -> None:
        if self._deny_remote():
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            on = bool(json.loads(self.rfile.read(n) or b"{}").get("pause", True))
        except (ValueError, OSError):
            on = True
        ok, said = self._set_paused(on, "paused from System Actions")
        self._send_json({"ok": ok, "said": said, **Handler._pause_state}, status=200 if ok else 409)

    # ── /pipeline-test ────────────────────────────────────────────────────────
    # The editor's ▶ Test (tools/pipeline_test.py): GET ?list=1 the test sets, GET ?job=<id> a test's
    # status, POST starts one. A test is a real render (GPU, a few GB of RAM), so it waits while an
    # album run is going -- the machine is the render's.
    def serve_pipeline_test_get(self) -> None:
        qs = urllib.parse.parse_qs(self.path.split("?", 1)[1] if "?" in self.path else "")
        if qs.get("job"):
            job = re.sub(r"[^a-z0-9_-]", "", qs["job"][0].lower())
            st = Path(ROOT) / "data" / "pipeline_tests" / job / "status.json"
            try:
                self._send_json(json.loads(st.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                self._send_json({"state": "starting", "step": "starting…"})
            return
        py = self._python_exe()
        try:
            r = subprocess.run([py, "-W", "ignore", str(Path(ROOT) / "tools" / "pipeline_test.py"), "--list"],
                               cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
                               errors="replace", timeout=60, **_no_window())
            self._send_json(json.loads(r.stdout.strip().splitlines()[-1]))
        except Exception as e:                                 # noqa: BLE001
            self._send_json({"sets": [], "error": str(e)})

    def serve_pipeline_test_post(self) -> None:
        if self._deny_remote():
            return
        # a render in progress is PAUSED for the test and resumed after it (unless it was already paused
        # by hand: then it stays paused). Only with room in memory -- a paused render keeps its own.
        auto_paused = False
        if self._system_running():
            try:
                import psutil
                free_gb = psutil.virtual_memory().available / 1e9
            except ImportError:
                free_gb = 99.0
            if free_gb < 5:
                self._send_json({"ok": False, "error": f"Only {free_gb:.1f} GB of memory free while the album "
                                 "renders: a test needs about 5. Try again when the current photo finishes."}, status=409)
                return
            if not Handler._pause_state.get("paused"):
                ok, said = self._set_paused(True, "paused for a pipeline test")
                auto_paused = ok
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            name, fam, tset = str(body.get("pipeline") or ""), str(body.get("family") or ""), str(body.get("set") or "")
            chain = [str(c) for c in (body.get("chain") or []) if re.fullmatch(r"[A-Za-z0-9_@-]{1,60}", str(c))]
        except (ValueError, OSError):
            self._send_json({"ok": False, "error": "bad request"}, status=400)
            return
        if not name or fam not in ("galaxy", "nebula", "cluster") or not re.fullmatch(r"[a-z0-9_]+", tset):
            self._send_json({"ok": False, "error": "pick a pipeline, a family and a test set"}, status=400)
            return
        py = self._python_exe()
        job = time.strftime("t%Y%m%d%H%M%S")
        jd = Path(ROOT) / "data" / "pipeline_tests" / job
        jd.mkdir(parents=True, exist_ok=True)
        with (jd / "runner.log").open("ab") as out:
            # owner 2026-11-29: a test runs the graph NODE BY NODE (tools/node_runner.py) -- each stage does
            # its own job on the test set's subs and nothing else runs. pipeline_test.py (the album's
            # finishing script with the graph's settings on top) stays for the old three-family shape.
            runner = ["node_runner.py", "--job", str(jd), "--pipeline", name, "--target", tset,
                      "--chain", ",".join(chain)] if chain else \
                     ["pipeline_test.py", "--job", str(jd), "--pipeline", name, "--family", fam, "--target", tset]
            tp = subprocess.Popen([py, "-W", "ignore", str(Path(ROOT) / "tools" / runner[0]), *runner[1:]],
                                  cwd=str(ROOT), stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                  env={**os.environ, "PYTHONIOENCODING": "utf-8"}, **_no_window())
        if auto_paused:
            def resume_after() -> None:
                try:
                    tp.wait(timeout=3 * 3600)
                finally:
                    # only undo OUR pause: a hand pause made meanwhile says so in its why
                    if Handler._pause_state.get("why") == "paused for a pipeline test":
                        self._set_paused(False)
            threading.Thread(target=resume_after, daemon=True).start()
        self._send_json({"ok": True, "job": job, "paused_render": auto_paused})

    # ── /user-pipelines ───────────────────────────────────────────────────────
    # Pipelines people build in the Pipeline Development window (owner 2026-11-29: "if someone wants
    # to make a new pipeline they can make a new one and drag out nodes for each and set parameters").
    # One file, keyed by the pipeline's name; {"name": n, "pipeline": null} deletes it.
    def serve_science_inspect_post(self) -> None:
        """Owner 2026-12-09: "an inspect button would be nice" -- the transit inspector video
        (tools/science/transit_inspect.py) is rendered ON DEMAND and kept.  {target, sid, date};
        answers at once ({state: done|running}); the app polls the .status.json next to the video."""
        if self._deny_remote():
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
        except (ValueError, OSError):
            self._send_json({"ok": False, "error": "bad request"}, status=400)
            return
        target, sid, date = str(body.get("target") or ""), str(body.get("sid") or ""), str(body.get("date") or "")
        if not (re.fullmatch(r"[a-z0-9_]{1,40}", target) and re.fullmatch(r"[A-Za-z0-9_.+-]{1,60}", sid)
                and re.fullmatch(r"\d{4}-\d{2}-\d{2}", date)):
            self._send_json({"ok": False, "error": "need target, sid and date"}, status=400)
            return
        rel = f"data/science/inspect/{target}/{sid}_{date}"
        base = Path(ROOT) / rel
        if base.with_suffix(".mp4").exists() and not body.get("force"):
            self._send_json({"ok": True, "state": "done", "file": rel + ".mp4"})
            return
        st = base.with_suffix(".status.json")
        try:
            cur = json.loads(st.read_text(encoding="utf-8"))
            if cur.get("state") == "running" and time.time() - st.stat().st_mtime < 300:
                self._send_json({"ok": True, "state": "running", "pct": cur.get("pct", 0)})
                return
        except (OSError, ValueError):
            pass
        py = self._python_exe()
        if not py:
            self._send_json({"ok": False, "error": "no Python interpreter found"}, status=500)
            return
        base.parent.mkdir(parents=True, exist_ok=True)
        st.write_text(json.dumps({"state": "running", "pct": 0, "step": "starting"}), encoding="utf-8")
        with base.with_suffix(".log").open("ab") as out:
            subprocess.Popen([py, "-W", "ignore", "-m", "tools.science.transit_inspect", target, sid, date],
                             cwd=str(ROOT), stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             env={**os.environ, "PYTHONIOENCODING": "utf-8"}, **_no_window())
        self._send_json({"ok": True, "state": "running", "pct": 0})

    def serve_run_pipeline_post(self) -> None:
        """Owner 2026-12-03: "The APP itself should have its own API to be able to run Pipelines on images with full
        control ... Including where to truncate the pipeline too." {target, args: [pipeline flags], restack: bool,
        stop_at: stage} -> tools/run_pipeline.py as an app job (never production;
        experiments/app_runs/<job>/). Localhost only."""
        if self._deny_remote():
            return
        import re as _re
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
        except (ValueError, OSError):
            self._send_json({"ok": False, "error": "bad request"}, status=400)
            return
        target = str(body.get("target") or "")
        args = [str(x) for x in (body.get("args") or [])]
        stop = str(body.get("stop_at") or "")
        pipeline = str(body.get("pipeline") or "")
        if not _re.fullmatch(r"[a-z0-9_]{1,40}", target) \
                or (stop and not _re.fullmatch(r"[a-z0-9_]{1,40}", stop)) \
                or (pipeline and (len(pipeline) > 80 or "\n" in pipeline or "\r" in pipeline)) \
                or any(not _re.fullmatch(r"[-A-Za-z0-9_.,=:+]{1,80}", x) for x in args):
            self._send_json({"ok": False, "error": "bad target / args / stop_at"}, status=400)
            return
        py = self._python_exe()
        if not py:
            self._send_json({"ok": False, "error": "no Python found"}, status=500)
            return
        import time as _time
        job = _time.strftime("%Y%m%d_%H%M%S") + f"_{target}"
        cmd = [py, str(Path(ROOT) / "tools" / "run_pipeline.py"), target, "--job", job]
        if body.get("restack"):
            cmd.append("--restack")
            if int(body.get("subs") or 0) > 0:
                cmd += ["--subs", str(min(int(body["subs"]), 5000))]
        if stop:
            cmd += ["--stop-at", stop]
        if body.get("preview"):
            cmd += ["--preview", "0.5"]                 # half size: StarNet refuses a quarter; ~25 s to a finisher step
        if pipeline:
            args = [*args, "--pipeline", pipeline]      # run_pipeline resolves the name and sets ASIP_PIPELINE
        cmd += ["--", *args]
        d = Path(ROOT) / "experiments" / "app_runs" / job
        d.mkdir(parents=True, exist_ok=True)
        (d / "status.json").write_text(json.dumps({"state": "queued", "line": "started by the app", "target": target,
                                                   "args": args}), encoding="utf-8")
        subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=open(d / "stderr.log", "w"),
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self._send_json({"ok": True, "job": job})

    def serve_node_settings_post(self) -> None:
        """A pin from a Pipelines node dropdown (owner 2026-12-03): {node, key, value}; only listed choices."""
        if self._deny_remote():
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            node, key, value = (str(body.get(k) or "") for k in ("node", "key", "value"))
        except (ValueError, OSError):
            self._send_json({"ok": False, "error": "bad request"}, status=400)
            return
        sys.path.insert(0, os.path.join(ROOT, "src"))
        import node_settings
        err = node_settings.put(node, key, value)
        if err:
            self._send_json({"ok": False, "error": err}, status=400)
            return
        self._send_json({"ok": True, "settings": node_settings.load()})

    def serve_user_pipelines_post(self) -> None:
        if self._deny_remote():
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            name = str(body.get("name") or "").strip()
            pipe = body.get("pipeline")
        except (ValueError, OSError):
            self._send_json({"ok": False, "error": "bad request"}, status=400)
            return
        if not name or len(name) > 60 or (pipe is not None and not isinstance(pipe, dict)):
            self._send_json({"ok": False, "error": "bad pipeline"}, status=400)
            return
        p = Path(ROOT) / "data" / "user_pipelines.json"
        try:
            allp = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        except (OSError, ValueError):
            allp = {}
        if pipe is None:
            allp.pop(name, None)
        else:
            allp[name] = pipe
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(allp, indent=1, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, p)
        self._send_json({"ok": True, "count": len(allp)})

    # ── /device-definition ────────────────────────────────────────────────────
    # Settings -> Telescope -> Profile (owner 2026-12-07: "it just shows up as a load profile and new
    # profiles can be saved to that device_definition.json file"). POST {name, profile} saves or replaces
    # one profile; {name, profile: null} removes it. Only the numbers and choices the app's setup uses are
    # taken from the page; a saved-over profile keeps its own items / capture / filters notes.
    DEVICE_NUM = ("fl", "ap", "px", "w", "h", "battery_h", "tempSlowBelow")
    DEVICE_TEXT = ("name", "setup", "optics", "filter", "mount", "sensor", "colour", "shield", "flattener", "vanes", "dew", "base")

    def serve_seestar_plan_post(self) -> None:
        """The night plan as a Seestar shared plan; only the planner's button sends it (tools/seestar_share.py)."""
        if self._deny_remote():
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n > 200_000:
                raise ValueError("too large")
            body = json.loads(self.rfile.read(n) or b"{}")
            import importlib.util
            spec = importlib.util.spec_from_file_location("seestar_share", os.path.join(ROOT, "tools", "seestar_share.py"))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self._send_json({"ok": True, **mod.share(str(body.get("name") or "Night plan"), body.get("targets") or [])})
        except ConnectionError as e:
            self._send_json({"ok": False, "error": str(e)}, status=502)
        except (ValueError, KeyError, TypeError, OSError) as e:
            self._send_json({"ok": False, "error": f"bad plan: {e}"}, status=400)

    @staticmethod
    def _banked_plan():
        import importlib.util
        spec = importlib.util.spec_from_file_location("banked_plan", os.path.join(ROOT, "tools", "banked_plan.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def serve_bank_plan_post(self) -> None:
        """Owner 12-20: "Bank Plan ... after you confirm a plan is good you bank it, then the system expects the next deposit
        to contain those new subs." Only the planner's button sends it; the Deposit button's ingest checks it."""
        if self._deny_remote():
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if n > 200_000:
                raise ValueError("too large")
            body = json.loads(self.rfile.read(n) or b"{}")
            mod = self._banked_plan()
            p = mod.bank(str(body.get("name") or "Night plan"), str(body.get("day") or ""), body.get("rows") or [],
                         str(body.get("device") or ""))
            self._send_json({"ok": True, "id": p["id"], "targets": len(p["rows"]), **mod.status()})
        except (ValueError, KeyError, TypeError, OSError) as e:
            self._send_json({"ok": False, "error": f"bad plan: {e}"}, status=400)

    def serve_banked_plan_get(self) -> None:
        try:
            self._send_json({"ok": True, **self._banked_plan().status()})
        except (ValueError, KeyError, TypeError, OSError) as e:
            self._send_json({"ok": False, "error": str(e)}, status=500)

    def serve_device_definition_post(self) -> None:
        if self._deny_remote():
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            name = str(body.get("name") or "").strip()
            prof = body.get("profile")
        except (ValueError, OSError):
            self._send_json({"ok": False, "error": "bad request"}, status=400)
            return
        if not name or len(name) > 60 or (prof is not None and not isinstance(prof, dict)):
            self._send_json({"ok": False, "error": "bad profile"}, status=400)
            return
        p = Path(ROOT) / "data" / "device_definition.json"
        try:
            doc = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
        except (OSError, ValueError):
            self._send_json({"ok": False, "error": "device_definition.json is not valid JSON; not overwritten"}, status=500)
            return
        profiles = doc.setdefault("profiles", {})
        if prof is None:
            profiles.pop(name, None)
        else:
            clean = dict(profiles.get(name) or {})
            for k in self.DEVICE_NUM:
                if k not in prof:
                    continue
                v = prof.get(k)
                if v is None or (isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0):
                    clean[k] = v
            for k in self.DEVICE_TEXT:
                if k in prof:
                    clean[k] = str(prof.get(k) or "")[:60]
            for k in ("tempOp", "tempCharge"):
                v = prof.get(k)
                if isinstance(v, list) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v):
                    clean[k] = v
            clean["name"] = name
            if not all(isinstance(clean.get(k), (int, float)) and clean[k] > 0 for k in ("fl", "ap", "px", "w", "h")):
                self._send_json({"ok": False, "error": "focal length, aperture, pixel size and sensor size are needed"},
                                status=400)
                return
            profiles[name] = clean
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, p)
        self._send_json({"ok": True, "count": len(profiles)})

    # ── /app-update ───────────────────────────────────────────────────────────
    # Settings -> Updates (owner 2026-11-29: give the app to others through GitHub "and we can allow
    # it to take updates"). GET fetches and counts the commits this copy is behind its upstream;
    # POST pulls them, fast-forward only, so a copy with its own local edits is never merged or
    # overwritten -- git refuses and the page says so.
    def serve_update(self, apply: bool) -> None:
        if self._deny_remote():
            return
        git = shutil.which("git")
        if not git:
            self._send_json({"ok": False, "error": "git is not installed on this computer"})
            return

        def g(*args: str, timeout: int = 60) -> subprocess.CompletedProcess:
            return subprocess.run([git, "-C", str(ROOT), *args], capture_output=True, text=True,
                                  encoding="utf-8", errors="replace", timeout=timeout, **_no_window())
        try:
            branch = g("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
            up = g("rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}")
            if up.returncode:
                self._send_json({"ok": False, "error": f"this copy ({branch}) has no update source "
                                 "(no upstream branch on GitHub)"})
                return
            f = g("fetch", "--quiet", timeout=120)
            if f.returncode:
                self._send_json({"ok": False, "error": "could not reach GitHub: " + f.stderr.strip()[-200:]})
                return
            if apply:
                p = g("pull", "--ff-only", timeout=300)
                self._send_json({"ok": p.returncode == 0,
                                 "error": None if p.returncode == 0 else
                                 "not applied: this copy has its own changes git will not overwrite. "
                                 + p.stderr.strip()[-200:]})
                return
            behind = int(g("rev-list", "--count", "HEAD..@{u}").stdout.strip() or 0)
            self._send_json({"ok": True, "branch": branch, "upstream": up.stdout.strip(), "behind": behind,
                             "current": g("log", "-1", "--format=%h %ad", "--date=short").stdout.strip(),
                             "latest": g("log", "-1", "--format=%h %s", "@{u}").stdout.strip()[:120]})
        except subprocess.TimeoutExpired:
            self._send_json({"ok": False, "error": "git took too long (no network?)"})

    # ── /siril-package ────────────────────────────────────────────────────────
    # A card's 📦 Siril button (owner 2026-11-29: "the option for normal people to stack and edit
    # their own photos as well in Siril"): tools/siril_package.py builds the target's folder (hard
    # links, a ready script, a README), then Explorer opens it.
    def serve_siril_package(self) -> None:
        if self._deny_remote():
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            obj = str(json.loads(self.rfile.read(n) or b"{}").get("target") or "").strip()
        except (ValueError, OSError):
            self._send_json({"ok": False, "error": "bad request"}, status=400)
            return
        if not obj or len(obj) > 80:
            self._send_json({"ok": False, "error": "no target"}, status=400)
            return
        py = self._python_exe()
        if not py:
            self._send_json({"ok": False, "error": "no Python found"}, status=500)
            return
        try:
            r = subprocess.run([py, "-W", "ignore", str(Path(ROOT) / "tools" / "siril_package.py"), obj],
                               cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8",
                               errors="replace", timeout=300, **_no_window())
        except subprocess.TimeoutExpired:
            self._send_json({"ok": False, "error": "packaging took over 5 minutes"}, status=504)
            return
        last = (r.stdout.strip().splitlines() or [""])[-1]
        try:
            res = json.loads(last)
        except ValueError:
            self._send_json({"ok": False, "error": (r.stdout + r.stderr).strip()[-300:] or "failed"}, status=500)
            return
        if os.name == "nt" and Path(res.get("path", "")).is_dir():
            subprocess.Popen(["explorer", res["path"]], **_no_window())
        self._send_json({"ok": True, **res})

    @staticmethod
    def _python_exe() -> str | None:
        """A REAL Python interpreter to run the deposit stages with.

        Under PyInstaller — which is how `Start Album.exe` runs — the usual
        `sys.executable` is the EXE itself, not python. Handing that to
        subprocess does not fail: it launches ANOTHER copy of the album,
        whose single-instance guard quietly focuses the existing window and
        exits. The stage runner never runs, its output is never produced,
        and `/system-actions` returns `{"ok": true, "stages": []}` — a
        successful response carrying nothing.

        That is exactly what an empty System Actions panel looked like:
        no error, no log line, no clue. `/rescan` already guards for frozen
        (it runs rescan.py in-process); these routes did not, so they worked
        perfectly when serve.py was started by hand and were dead in the
        shipped EXE — the one configuration nobody tests from a terminal.

        In-process is not an option here the way it is for rescan: a stage
        can run for hours, streams its output, and must be killable without
        taking the album down. So a real interpreter is found instead.
        """
        if not getattr(sys, "frozen", False):
            return sys.executable
        # Frozen: hunt for a system Python. `py -3` first, since that is what
        # the launchers use and what the repo documents.
        for cand in (shutil.which("py"), shutil.which("python"),
                     shutil.which("python3")):
            if not cand:
                continue
            args = [cand, "-3", "-c", "import sys;print(sys.executable)"] \
                if cand.lower().endswith("py.exe") else \
                [cand, "-c", "import sys;print(sys.executable)"]
            try:
                r = subprocess.run(args, capture_output=True, text=True,
                                   timeout=15)
                if r.returncode == 0 and r.stdout.strip():
                    return r.stdout.strip()
            except Exception:
                continue
        return None

    def serve_system_actions(self) -> None:
        """The stage list, so the panel does not hardcode a second copy."""
        if self._deny_remote():
            return
        py = self._python_exe()
        if not py:
            self._send_json({"ok": False, "error":
                             "no Python interpreter found. Start Album.exe "
                             "bundles its own runtime but the deposit stages "
                             "need a real python on PATH — install Python "
                             "3.11+ with 'Add python.exe to PATH', or launch "
                             "the album with 'python serve.py'."}, status=500)
            return
        try:
            out = subprocess.run(
                [py, str(Path(ROOT) / "tools" / "deposit_stage.py"),
                 "--list"], capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=60, cwd=str(ROOT))
            stages = []
            for line in out.stdout.splitlines()[2:]:
                if not line.strip() or line.startswith("-"):
                    continue
                if line.startswith(" " * 20):
                    if stages:
                        stages[-1]["note"] = line.strip()
                    continue
                parts = line.split(None, 2)
                if len(parts) == 3:
                    stages.append({"key": parts[0],
                                   "writes": parts[1] == "YES",
                                   "title": parts[2].strip(), "note": ""})
            self._send_json({"ok": True, "stages": stages,
                             "running": self._system_running()})
        except Exception as e:
            self._send_json({"ok": False, "error": str(e)}, status=500)

    def _pid_alive(pid: int) -> bool:
        """Is this process still running? (Windows: OpenProcess + exit code; no psutil in the EXE.)"""
        if not pid:
            return False
        if os.name != "nt":
            try:
                os.kill(pid, 0)
                return True
            except OSError:
                return False
        import ctypes
        k = ctypes.windll.kernel32
        h = k.OpenProcess(0x1000, False, int(pid))          # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = k.GetExitCodeProcess(h, ctypes.byref(code))
        k.CloseHandle(h)
        return bool(ok) and code.value == 259                # STILL_ACTIVE

    @classmethod
    def _orphan_run_pid(cls) -> int:
        """A render run this server did not start -- or started before a restart (owner 2026-11-29:
        the app restarts for app changes while the album re-renders): data/render_progress/run.json
        names its rebuild_all pid; alive and still 'running' means it is going."""
        try:
            d = json.loads((Path(ROOT) / "data" / "render_progress" / "run.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            d = {}
        pid = int(d.get("pid") or 0)
        if d.get("state") == "running" and cls._pid_alive(pid):
            return pid
        # before a render writes run.json (a stage still staging subs) the run is its stage runner:
        # tools/deposit_stage.py started by an earlier server (2026-11-29: a re-press from the stand-in
        # server, then the app restarted, read as "nothing running" and would have allowed a second run)
        # Only THIS install's runner (12-18: matching any "tools/deposit_stage.py" on the computer made the public
        # app's preview take the private app's Ship for its own run -- the drawer opened by itself, "running", with
        # a Stop aimed at the other app's run). A relative path is read against the process's own folder.
        mine = os.path.normcase(os.path.abspath(os.path.join(ROOT, "tools", "deposit_stage.py")))
        try:
            import psutil
            for p in psutil.process_iter(["pid", "cmdline"]):
                for c in (p.info["cmdline"] or []):
                    if not str(c).replace("\\", "/").endswith("tools/deposit_stage.py"):
                        continue
                    full = str(c)
                    if not os.path.isabs(full):
                        try:
                            full = os.path.join(p.cwd(), full)
                        except Exception:                        # noqa: BLE001 -- cwd not readable: not ours
                            continue
                    if os.path.normcase(os.path.abspath(full)) == mine:
                        return p.info["pid"]
        except Exception:                                        # noqa: BLE001 -- no psutil: run.json only
            pass
        return 0

    @classmethod
    def _system_running(cls) -> bool:
        t = Handler._system_thread
        return bool(t and t.is_alive()) or bool(cls._orphan_run_pid())

    def serve_system_run(self) -> None:
        """Start one or more stages on a background thread. Returns at once."""
        if self._deny_remote():
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
        except Exception as e:
            self._send_json({"ok": False, "error": f"bad body: {e}"}, status=400)
            return

        want = [str(x) for x in (body.get("stages") or []) if str(x).strip()]
        if not want:
            self._send_json({"ok": False, "error": "no stages given"}, status=400)
            return

        with Handler._system_lock:
            if self._system_running():
                self._send_json({"ok": False, "error":
                                 "a run is already in progress"}, status=409)
                return
            run_id = str(body.get("run") or _dt.date.today().isoformat())
            py = self._python_exe()
            if not py:
                self._send_json({"ok": False, "error":
                                 "no Python interpreter found — see "
                                 "/system-actions for the same problem"},
                                status=500)
                return
            cmd = [py, "-u",
                   str(Path(ROOT) / "tools" / "deposit_stage.py"),
                   "--run", run_id]
            for w in want:
                cmd += ["--stage", w]
            if body.get("since"):
                cmd += ["--since", str(body["since"])]
            # Which classes the Condition stage runs. Validated against the
            # same three names deposit_stage.ALL_PRESETS declares rather
            # than passed through: this body arrives from a fetch() and
            # ends up in an argv, and an unchecked string there is a
            # command-line argument someone else chose. Anything unknown is
            # dropped, and dropping them all means the default (all three),
            # which is what the panel shows pre-ticked anyway.
            for p in (body.get("presets") or []):
                if str(p) in ("galaxy", "nebula", "cluster"):
                    cmd += ["--preset", str(p)]
            # owner 2026-12-10: the Condition row's pipeline dropdown -- only a name that IS a saved pipeline
            pick = str(body.get("pipeline") or "")
            if pick:
                try:
                    known = json.loads((Path(ROOT) / "data" / "user_pipelines.json").read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    known = {}
                if pick in known:
                    cmd += ["--pipeline", pick]
            # owner 2026-12-04: targeted re-stacking through the app's API -- each id checked, never passed raw
            for tg in (body.get("targets") or []):
                if re.fullmatch(r"[a-z0-9_]{1,40}", str(tg)):
                    cmd += ["--target", str(tg)]
            # The folder the chooser returned. Only accepted if it is a real
            # directory on this machine: the value came back from our own
            # /system-pick, but it arrives here as an ordinary request body
            # and "it should be fine" is not a check. An unusable path is
            # dropped rather than rejected, which falls back to auto-detect.
            src = str(body.get("source") or "").strip()
            if src and Path(src).is_dir():
                cmd += ["--source", src]
            if body.get("dry_run"):
                cmd += ["--dry-run"]

            log_dir = Path(ROOT) / "data" / "deposit_logs" / run_id
            log_dir.mkdir(parents=True, exist_ok=True)
            runner_log = log_dir / "_runner.log"

            def worker() -> None:
                # 2026-11-29: the stage writes STRAIGHT into _runner.log, not through a pipe this
                # server reads. Through a pipe, the run lived only as long as the app: restarting
                # Start Album.exe mid re-render (or the app's web server dying, which happened)
                # would break the pipe and kill the stage on its next line of output. Now the app
                # can restart while a run goes on; /system-status finds it again from
                # data/render_progress/run.json (_orphan_run_pid).
                with runner_log.open("w", encoding="utf-8") as fh:
                    fh.write(f"$ {' '.join(cmd)}\n\n")
                    fh.flush()
                try:
                    with runner_log.open("ab") as out:
                        # UTF-8 end to end: the stage and its Python steps write the log in it
                        # (deposit_stage already reads its steps' output as UTF-8)
                        proc = subprocess.Popen(
                            cmd, stdout=out, stderr=subprocess.STDOUT,
                            stdin=subprocess.DEVNULL, cwd=str(ROOT),
                            env={**os.environ, "PYTHONIOENCODING": "utf-8"}, **_no_window())
                    Handler._system_proc = proc
                    rc = proc.wait()
                    with runner_log.open("a", encoding="utf-8") as fh:
                        fh.write(f"\n# exit {rc}\n")
                except Exception as e:
                    with runner_log.open("a", encoding="utf-8") as fh:
                        fh.write(f"\n# runner failed: {e}\n")

            t = threading.Thread(target=worker, daemon=True)
            Handler._system_thread = t
            Handler._system_run_id = run_id
            Handler._system_stopped = False
            t.start()

        self._send_json({"ok": True, "run": run_id, "stages": want}, status=202)

    def serve_super_targets(self) -> None:
        """Owner 2026-12-19: super targets, frames placed in the dome's Super Target mode that the night planner tiles with
        panels over many nights. THE APP's window keeps nothing between runs, so the list lives in
        data/super_targets.json, written whole on every change (web/sky_plan.js storeSuperTargets). Sky positions and
        names only, no place."""
        if self._deny_remote():
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            targets = body.get("targets")
            if not isinstance(targets, list) or len(targets) > 200:
                raise ValueError("targets must be a list")
            keep = ("id", "name", "short", "named", "contents", "c", "r", "u", "hwRad", "hhRad", "ra", "dec", "w", "h", "pa",
                    "hours", "made")
            clean = []
            for t in targets:
                if not isinstance(t, dict) or not isinstance(t.get("id"), str):
                    raise ValueError("a target without an id")
                for k in ("c", "r", "u"):
                    v = t.get(k)
                    if not (isinstance(v, list) and len(v) == 3 and all(isinstance(x, (int, float)) for x in v)):
                        raise ValueError(f"{t.get('id')}: {k} is not a sky direction")
                clean.append({k: t[k] for k in keep if k in t})
            # a name the owner gave (named) survives a window that still holds the old automatic one
            try:
                disk = json.loads((Path(ROOT) / "data" / "super_targets.json").read_text(encoding="utf-8")).get("targets") or []
            except Exception:
                disk = []
            given = {d.get("id"): d for d in disk if isinstance(d, dict) and d.get("named")}
            for t in clean:
                d = given.get(t["id"])
                if d and not t.get("named"):
                    t.update({k: d[k] for k in ("name", "short", "named", "contents") if k in d})
        except Exception as e:
            self._send_json({"ok": False, "error": f"bad body: {e}"}, status=400)
            return
        payload = {"note": "Super targets placed in THE APP's dome (Super Target mode); written by serve.py /super-targets.",
                   "savedAt": _dt.datetime.now().isoformat(timespec="seconds"),
                   "chosen": str(body.get("chosen") or ""), "targets": clean}
        atomic_write_text(Path(ROOT) / "data" / "super_targets.json", json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")
        self._send_json({"ok": True, "count": len(clean)})

    def serve_state_backup(self) -> None:
        """Write the app's localStorage blob to disk.

        WHY THIS EXISTS
        ---------------
        Everything the user has personally authored in THE APP lives in one
        browser key, `astro.state.v1`, and nowhere else: the observing
        checklist (every object ever ticked off), the per-photo colour
        profiles, a manual Bortle override, the hand-typed observing
        location, and every Settings preference. There is no file behind any
        of it.

        Three ways that vanishes without warning. Clearing site data. A
        machine change. And `saveState()`'s own quota fallback, which on a
        storage-full error rewrites the blob with `imageProfiles` deleted —
        so the colour edits can evaporate while the app is running normally.

        Until now the only UI touching that key was Settings → Reset, i.e.
        the album could delete this data and could not save it. This route
        is the missing half. It is deliberately a plain overwrite of one
        file plus a dated copy: restoring is "paste this back", which is a
        recovery path that works even if this server does not.
        """
        if self._deny_remote():
            return
        try:
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n) or b"{}"
            blob = json.loads(raw)          # validate; never store garbage
        except Exception as e:
            self._send_json({"ok": False, "error": f"bad body: {e}"},
                            status=400)
            return
        if not isinstance(blob, dict) or not blob:
            self._send_json({"ok": False, "error": "refusing to back up an "
                             "empty state — that is how a good backup gets "
                             "overwritten by a bad one"}, status=400)
            return
        try:
            d = Path(ROOT) / "data" / "state_backups"
            d.mkdir(parents=True, exist_ok=True)
            payload = {
                "note": "THE APP's browser state (localStorage astro.state.v1), "
                        "saved so the checklist, per-photo colour profiles, "
                        "manual Bortle and observing location survive a "
                        "cleared browser, a new machine, or a port to a "
                        "different UI toolkit. Written by serve.py's "
                        "/state-backup route.",
                "savedAt": _dt.datetime.now().isoformat(timespec="seconds"),
                "state": blob,
            }
            latest = Path(ROOT) / "data" / "app_state_backup.json"
            text = json.dumps(payload, indent=1, ensure_ascii=False)
            atomic_write_text(latest, text, encoding="utf-8")
            # A dated copy as well, because "latest" is one bad write away
            # from being the only copy and this data cannot be regenerated.
            stamp = _dt.date.today().isoformat()
            (d / f"{stamp}.json").write_text(text, encoding="utf-8")
            self._send_json({"ok": True,
                             "path": "data/app_state_backup.json",
                             "bytes": len(text),
                             "keys": sorted(blob.keys())[:40]})
        except Exception as e:
            self._send_json({"ok": False, "error": str(e)}, status=500)

    def serve_system_pick(self) -> None:
        """Open a real folder chooser and return the path that was picked.

        This is the one thing the album can do BECAUSE it is a local desktop
        app and not a website. A browser file input hands back a file list
        with no directory path -- deliberately, for a page it does not trust
        -- so a web album cannot say "the telescope is on E:". Here the
        server and the window are the same machine and the same user, so a
        native dialog is both available and honest.

        The dialog runs in ANOTHER PROCESS, via tools/pick_folder.py. It used
        to run on a thread in this one, which worked under `python serve.py`
        and was dead under `Start Album.exe`: that bundle ships no tkinter,
        so the import raised and the button reported an error instead of a
        folder. Out-of-process works in both, needs no rebuild, cannot block
        this single-threaded server behind an unanswered modal, and can be
        killed when it is left open. Cancelling returns ok with no path,
        which is not an error.
        """
        if self._deny_remote():
            return
        py = self._python_exe()
        if not py:
            self._send_json({"ok": False, "error":
                             "no Python interpreter found for the folder "
                             "chooser -- type the path instead, or install "
                             "Python 3.11+ with 'Add python.exe to PATH'."},
                            status=500)
            return
        result: dict = {}
        try:
            r = subprocess.run(
                [py, str(Path(ROOT) / "tools" / "pick_folder.py")],
                capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=300, cwd=str(ROOT))
            line = (r.stdout or "").strip().splitlines()[-1:] or [""]
            result = json.loads(line[0]) if line[0] else {}
            if not result:
                result = {"error": (r.stderr or "the chooser said nothing")
                          .strip()[-400:]}
        except subprocess.TimeoutExpired:
            self._send_json({"ok": False, "error":
                             "the folder chooser is still open"}, status=409)
            return
        except Exception as e:
            result = {"error": f"{type(e).__name__}: {e}"}
        if result.get("error"):
            self._send_json({"ok": False, "error": result["error"]}, status=500)
            return
        path = result.get("path") or ""
        info: dict = {"ok": True, "path": path, "cancelled": not path}
        if path:
            try:
                p = Path(path)
                # What the design asks the button to report: how much room is
                # left, before anything is copied.
                total, _used, free = shutil.disk_usage(str(p))
                info["free_gb"] = round(free / 1e9, 1)
                info["total_gb"] = round(total / 1e9, 1)
                # And whether this even looks like a telescope drive, so a
                # wrong folder is caught here rather than 40 minutes in.
                fits = sum(1 for _ in p.rglob("*.fit*"))
                jpgs = sum(1 for _ in p.rglob("*.jpg"))
                info["fits"] = fits
                info["jpgs"] = jpgs
                # How much of that is actually NEW -- the number the user
                # wants before committing to a copy. Asked of
                # deposit_ingest.py itself rather than recomputed here: it
                # owns the comparison (relative path against the stash), and
                # two implementations would eventually give two answers, with
                # the reassuring one on screen and the real one in the log.
                plan = self._ingest_plan(path)
                if plan:
                    info.update({
                        "new_files": plan.get("new_files"),
                        "new_images": plan.get("new_images"),
                        "new_gb": round((plan.get("new_bytes") or 0) / 1e9, 2),
                        "already": plan.get("already"),
                        "total_files": plan.get("files"),
                        "enough_space": plan.get("enough_space"),
                    })
            except Exception as e:
                info["scan_error"] = str(e)
        self._send_json(info)

    def _ingest_plan(self, source: str) -> dict | None:
        """What a deposit from this folder would actually add.

        Runs the real ingest in --plan-json mode, which copies nothing. It
        walks the stash (~17k files) as well as the drive, so it costs a few
        seconds; that is paid once, when a folder is chosen, rather than on
        every poll.
        """
        py = self._python_exe()
        if not py:
            return None
        try:
            r = subprocess.run(
                [py, str(Path(ROOT) / "tools" / "deposit_ingest.py"),
                 "--plan-json", "--source", source],
                capture_output=True, text=True, encoding="utf-8",
                errors="replace", timeout=180, cwd=str(ROOT),
                **_no_window())
            for line in reversed((r.stdout or "").splitlines()):
                if line.startswith("PLAN_JSON "):
                    return json.loads(line[len("PLAN_JSON "):])
        except Exception:
            return None
        return None

    def serve_system_stop(self) -> None:
        """Stop the running stage: its whole process tree (the stage runner, its rebuild, Siril,
        GraXpert, StarNet). Owner 2026-11-29: "in the APP add a stop button". Photos already
        finished stay finished; the one in flight is abandoned and re-made by the next run."""
        if self._deny_remote():
            return
        proc = Handler._system_proc
        pid = proc.pid if proc is not None and proc.poll() is None else self._orphan_run_pid()
        if not pid:
            self._send_json({"ok": False, "error": "nothing is running"}, status=409)
            return
        try:
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                               capture_output=True, timeout=60, **_no_window())
            elif proc is not None:
                proc.kill()
            Handler._system_stopped = True
            run_id = Handler._system_run_id or ""
            rl = Path(ROOT) / "data" / "deposit_logs" / run_id / "_runner.log"
            try:
                with rl.open("a", encoding="utf-8") as fh:
                    fh.write(f"\n# STOPPED from the app at "
                             f"{_dt.datetime.now().isoformat(timespec='seconds')}\n")
            except OSError:
                pass
            rp = Path(ROOT) / "data" / "render_progress" / "run.json"
            try:                       # the render's own record says so too
                d = json.loads(rp.read_text(encoding="utf-8"))
                if d.get("state") == "running":
                    d["state"], d["ended"] = "stopped", time.time()
                    rp.write_text(json.dumps(d, indent=1), encoding="utf-8")
            except (OSError, ValueError):
                pass
            self._send_json({"ok": True, "stopped": pid})
        except Exception as e:
            self._send_json({"ok": False, "error": str(e)}, status=500)

    @staticmethod
    def _render_progress() -> dict:
        """data/render_progress (pipeline/progress.py): the render run, and the photo(s) in flight
        with the stage and pipeline step each is on. Read here rather than imported, so the
        frozen album needs nothing from pipeline/."""
        d = Path(ROOT) / "data" / "render_progress"
        try:
            run = json.loads((d / "run.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        cur = []
        for p in sorted(d.glob("*.json")):
            if p.name in ("run.json", "paused.json"):         # the run itself and the pause state, not photos
                continue
            try:
                cur.append(json.loads(p.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                pass               # mid-write; the next poll gets it
        run["current"] = cur
        run["now"] = time.time()
        return run

    def serve_system_status(self) -> None:
        """Cheap poll: the status file deposit_stage.py writes as it goes."""
        if self._deny_remote():
            return
        qs = urllib.parse.parse_qs(
            self.path.split("?", 1)[1] if "?" in self.path else "")
        run_id = (qs.get("run") or [""])[0]
        if not run_id:
            # The run this server started, else the newest log folder: never a guess at
            # "today" (a press logs under its observing night, which can be days back).
            run_id = Handler._system_run_id or ""
            if not run_id:
                logs = Path(ROOT) / "data" / "deposit_logs"
                try:
                    dirs = [x for x in logs.iterdir() if x.is_dir()]
                    run_id = max(dirs, key=lambda x: x.stat().st_mtime).name if dirs else ""
                except OSError:
                    run_id = ""
            run_id = run_id or _dt.date.today().isoformat()
        p = Path(ROOT) / "data" / "deposit_logs" / run_id / "status.json"
        data = {}
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                data = {}          # mid-write; the next poll will get it
        tail = ""
        rl = Path(ROOT) / "data" / "deposit_logs" / run_id / "_runner.log"
        try:
            # after an app restart the runner log stops (its writer was this server); the stage's own
            # log keeps going -- show whichever was written last
            logs = [p for p in rl.parent.glob("*.log")] if rl.parent.is_dir() else []
            if logs:
                rl = max(logs, key=lambda p: p.stat().st_mtime)
        except OSError:
            pass
        if rl.exists():
            try:
                tail = _tail_text(rl, 4000)      # the end only (was the whole 20 MB log every 1.2 s)
            except Exception:
                pass
        running = self._system_running()
        render = self._render_progress()
        if render.get("state") == "running" and not running:
            render["state"] = "stopped"          # killed: nothing will ever finish it
        self._send_json({"ok": True, "run": run_id, "status": data,
                         "running": running, "tail": tail, "render": render,
                         "paused": Handler._pause_state if running else {"paused": False},
                         "stopped_by_owner": Handler._system_stopped})

    def _send_json(self, obj: dict, status: int = 200,
                   extra_headers: dict | None = None) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    # /auto-enhance?photo=<rel>&force=1
    # Pipes a raw photo through Siril's CLI for an astro-grade enhance:
    # background extraction → asinh / GHS stretch → wavelet denoise →
    # photometric color calibration → saturation lift → save as JPG.
    # Returns JSON { available, enhanced_path?, error? } so the browser can
    # swap in the enhanced JPG when present and fall back to the in-browser
    # CSS conditioner when Siril isn't installed.
    def serve_auto_enhance(self) -> None:
        try:
            qs = urllib.parse.parse_qs(self.path.split("?", 1)[1] if "?" in self.path else "")
            photo  = (qs.get("photo")  or [""])[0].strip()
            regime = (qs.get("regime") or ["dark"])[0].strip().lower()  # bright|dark|mid
            force  = (qs.get("force")  or ["0"])[0] in ("1", "true")
        except Exception as e:
            self._send_json({"error": f"bad query: {e}"}, 400)
            return

        bin_path = _siril_binary()
        if not bin_path:
            self._send_json({
                "available": False,
                "hint": "Install Siril: `brew install siril` (macOS) or your package manager equivalent. Then restart this server.",
            }, 200)
            return

        # Resolve photo path relative to project root and sanity-check it lives
        # under ./photos so a query can't probe arbitrary files.
        abs_src = os.path.normpath(os.path.join(ROOT, photo))
        photos_root = os.path.normpath(os.path.join(ROOT, "photos"))
        if not abs_src.startswith(photos_root + os.sep):
            self._send_json({"error": "photo path must live under photos/"}, 400)
            return
        if not Path(abs_src).exists():
            self._send_json({"error": "photo not found"}, 404)
            return

        os.makedirs(SIRIL_CACHE_DIR, exist_ok=True)
        out_path = _siril_enhanced_path(abs_src)

        # Cached enhanced version is valid as long as it's newer than the
        # source. `force=1` re-runs Siril even if a cached copy exists.
        if not force and Path(out_path).exists():
            if Path(out_path).stat().st_mtime >= Path(abs_src).stat().st_mtime:
                rel = os.path.relpath(out_path, ROOT)
                self._send_json({"available": True, "enhanced_path": rel.replace(os.sep, "/"), "cached": True}, 200)
                return

        # Pipeline depends on subject regime. We deliberately avoid
        # Siril's stretch commands (`autostretch`, `mtf`, `ghs`) — they
        # assume linear high-bit-depth FITS and clip Seestar JPGs to
        # pure white. But `denoise` (NL-Bayes wavelet) gives the AI
        # smoothing the user likes (slight watercolour feel on bright
        # bodies, much cleaner DSO backgrounds), and `satu` adds chroma
        # in a proper colour space.
        #
        # Genuinely better DSO processing still belongs upstream: pull
        # FITS files from the Seestar SD card and run a full Siril
        # script against linear data — wavelet denoise + subsky +
        # asinh stretch + PCC. This endpoint is for what we can do
        # safely from already-tone-mapped JPG.
        save_stem = os.path.splitext(out_path)[0]
        if regime == "bright":
            # Moon / Jupiter / Venus — denoise + tiny chroma lift.
            # NO subsky here: a tiny saturated subject on dark sky has no
            # gradient worth subtracting and the RBF fit can sometimes
            # nibble at the body's outer halo.
            pipeline = 'denoise\nsatu 0.20\n'
        elif regime == "mid":
            # Constellation / star field — denoise + modest chroma.
            # NO subsky: daytime/twilight skies and constellation shots
            # have legitimate sky brightness variation (clouds, airglow,
            # twilight glow) that should NOT be flattened.
            pipeline = 'denoise\nsatu 0.30\n'
        else:
            # Dark DSO — RBF background extraction + denoise + colour.
            # subsky -rbf is what flattens the Seestar's circular vignette
            # / field-rotation gradient that makes stacking arcs visible
            # around bright galaxies. It can't remove the arcs (they're
            # baked into the JPEG) but flattening the brightness ring
            # under them drops their perceived contrast a lot.
            pipeline = 'subsky -rbf\ndenoise\nsatu 0.50\n'
        script = (
            f'requires 1.2.0\n'
            f'load "{abs_src}"\n'
            f'{pipeline}'
            f'savejpg "{save_stem}" 92\n'
            f'close\n'
        )
        with tempfile.NamedTemporaryFile(mode="w", suffix=".ssf", delete=False) as f:
            f.write(script)
            script_path = f.name
        try:
            proc = subprocess.run(
                [bin_path, "-s", script_path, "-d", os.path.dirname(abs_src)],
                capture_output=True, text=True, timeout=SIRIL_TIMEOUT_SEC,
                encoding="utf-8", errors="replace",
            )
            if proc.returncode != 0 or not Path(out_path).exists():
                self._send_json({"available": True, "error": "siril run failed",
                                 "stderr": proc.stderr[-400:] if proc.stderr else ""}, 500)
                return
            rel = os.path.relpath(out_path, ROOT).replace(os.sep, "/")
            self._send_json({"available": True, "enhanced_path": rel, "cached": False}, 200)
        except subprocess.TimeoutExpired:
            # Was `self._json(504, {...})`: no such method (it is _send_json),
            # and the arguments were the wrong way round besides. A Siril
            # timeout therefore raised AttributeError from inside an except
            # block, so the one error this branch exists to report was the
            # one error it could not report.
            self._send_json({"available": True,
                             "error": f"siril timed out after "
                                      f"{SIRIL_TIMEOUT_SEC}s"}, 504)
        except Exception as e:
            self._send_json({"available": True, "error": str(e)}, 500)
        finally:
            try: os.unlink(script_path)
            except OSError: pass

    # /cloud-grid?lat=...&lon=...&n=...&step=... — proxy + disk cache for the
    # cloud-cover grid that powers the forecast heat-map. Each cell's hourly
    # cloud_cover series is normalised to the Open-Meteo shape so the JS
    # client doesn't care which upstream was used.
    #
    # Upstream priority:
    #   1. Open-Meteo (api.open-meteo.com)   — best global coverage, no key,
    #                                          but 10k requests/day quota.
    #   2. NWS        (api.weather.gov)      — US only, no key, no daily
    #                                          quota. Used when Open-Meteo
    #                                          returns 429 or any other fail.
    #
    # Disk cache lives at data/cloud_cache/<key>.json with a 60-min TTL,
    # keyed by quantised (lat, lon, n, step). 100 reloads in an hour = 1
    # upstream call. Reaching the disk for a cached grid takes < 5 ms vs.
    # several seconds for a fresh upstream batch.
    # FINISHED AND QUARANTINED RENDERS (owner 2026-12-02): the Pipelines window's render browser. A render's
    # defect tags live beside it as <id>.defects.json (tools/defect_scan.py); only these two folders are listed.
    RENDER_FOLDERS = {"review": "shipping_review/review", "confirmed": "shipping_review/confirm"}   # tools/bins.py

    def serve_renders(self) -> None:
        from pathlib import Path as _P
        qs = urllib.parse.parse_qs(self.path.split("?", 1)[1] if "?" in self.path else "")
        bin_ = (qs.get("bin") or [""])[0]
        if bin_:                                            # the Renders window's bins (defect_scan.listing)
            try:
                import importlib
                sys.path.insert(0, str(_P(ROOT) / "tools"))
                import defect_scan
                importlib.reload(defect_scan)
                self._send_json(defect_scan.listing(bin_))
            except Exception as e:                          # noqa: BLE001
                self._send_json({"error": f"{type(e).__name__}: {e}"}, status=400)
            return
        rel = self.RENDER_FOLDERS.get((qs.get("folder") or ["review"])[0])
        if rel is None:
            self._send_json({"error": "unknown folder"}, status=400)
            return
        folder = _P(ROOT) / rel
        q = {}
        try:
            q = json.loads((_P(ROOT) / "data" / "rerender_queue.json").read_text(encoding="utf-8")).get("targets", {})
        except (OSError, ValueError):
            pass
        out = []
        for p in sorted(folder.glob("*.jpg")):
            d = {}
            try:
                d = json.loads(p.with_suffix(".defects.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
            out.append({"id": p.stem, "url": f"/{rel}/{p.name}", "status": d.get("status", "unscanned"),
                        "tags": d.get("tags", []), "queued": p.stem in q, "decision": d.get("decision")})
        self._send_json({"folder": rel, "renders": out})

    def serve_render_post(self) -> None:
        from pathlib import Path as _P
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            rel = self.RENDER_FOLDERS[body.get("folder", "review")]
            tid = str(body["id"])
            if not re.fullmatch(r"[a-z0-9_]+", tid):
                raise ValueError("bad id")
            sys.path.insert(0, str(_P(ROOT) / "tools"))
            if self.path.startswith(("/defect-verdict", "/render-verdict")):
                import importlib
                import defect_scan
                importlib.reload(defect_scan)                # its edits apply without restarting the app
                if self.path.startswith("/render-verdict"):  # the photo: Confirm (staging pile) / Deny (re-render)
                    d = defect_scan.render_verdict(_P(ROOT) / rel, tid, str(body["verdict"]))
                else:                                       # one defect label: add (confirmed) / remove (denied)
                    d = defect_scan.verdict(_P(ROOT) / rel, tid, str(body["defect"]), str(body["verdict"]), body.get("side"))
                self._send_json({"ok": True, "status": d["status"], "tags": d["tags"], "decision": d.get("decision")})
            else:                                           # the owner's call: re-render it (the queue a stage reads)
                import jsonfile
                why = "owner " + time.strftime("%Y-%m-%d") + ": " + ", ".join(body.get("defects") or ["defects"])
                jsonfile.edit(_P(ROOT) / "data" / "rerender_queue.json",
                              lambda q: q.setdefault("targets", {}).__setitem__(tid, why))
                self._send_json({"ok": True, "queued": tid})
        except Exception as e:                              # noqa: BLE001
            self._send_json({"ok": False, "why": f"{type(e).__name__}: {e}"}, status=400)

    def serve_cloud_grid(self) -> None:
        try:
            qs = urllib.parse.parse_qs(self.path.split("?", 1)[1] if "?" in self.path else "")
            lat = float(qs["lat"][0])
            lon = float(qs["lon"][0])
            n   = int(qs["n"][0])
            step = float(qs["step"][0])
        except Exception as e:
            self._send_json({"error": f"bad query: {e}"}, status=400)
            return
        if not (1 <= n <= 25) or not (0.02 <= step <= 2.0):
            self._send_json({"error": "n out of range or step out of range"}, status=400)
            return

        # Build the same cell grid the JS used to build (cosine-corrected
        # longitude step, southernmost row first).
        lon_step = step / max(0.2, math.cos(math.radians(lat)))
        half = n // 2
        cells = []
        for i in range(n):
            for j in range(n):
                cells.append((lat + (i - half) * step,
                              lon + (j - half) * lon_step))

        # Cache key — quantise inputs so small location nudges share a hit.
        ck = f"cloud_v3_{_place_key(lat, lon)}_n{n}_s{step:.2f}.json"     # v3: the place hashed, not named
        cache_path = os.path.join(ROOT, "data", "cloud_cache", ck)
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        TTL = _grid_ttl_s(len(cells))  # seconds, sized to the daily budget
        if os.path.isfile(cache_path):
            try:
                mtime = os.path.getmtime(cache_path)
                if time.time() - mtime < TTL:
                    with open(cache_path, "rb") as f:
                        body = f.read()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("X-Cloud-Cache", "hit")
                    self.send_header("Cache-Control", "private, max-age=600")
                    self.end_headers()
                    self.wfile.write(body)
                    return
            except Exception as e:
                print(f"[cloud-grid] cache read failed: {e}")

        # Try Open-Meteo first (not while one of its limits is in force).
        if time.time() < _open_meteo_blocked_until:
            result, source, err = None, "open-meteo", "HTTP 429: limit in force (not asked again until it lifts)"
        else:
            result, source, err = _fetch_open_meteo_grid(cells)
            if result is None and err and err.startswith("HTTP 429"):
                _open_meteo_block_from(err)
        if result is None:
            # Open-Meteo failed — fall back to NWS (US only).
            result2, err2 = _fetch_nws_grid(cells)
            if result2 is not None:
                result, source = result2, "nws"
            elif os.path.isfile(cache_path):
                # Both refused: the last map we had beats an empty one (marked stale, with its age).
                try:
                    with open(cache_path, "rb") as f:
                        body = f.read()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("X-Cloud-Cache", "stale")
                    self.send_header("X-Cloud-Age-S", str(int(time.time() - os.path.getmtime(cache_path))))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                except Exception as e:
                    print(f"[cloud-grid] stale cache read failed: {e}")
            if result is None:
                self._send_json({
                    "error": f"both upstreams failed",
                    "open_meteo_error": err,
                    "nws_error": err2,
                }, status=502)
                return

        payload = {"source": source, "n": n, "step": step,
                   "lat": lat, "lon": lon, "responses": result}
        try:
            with open(cache_path, "w", encoding="utf-8") as f:
                json.dump(payload, f)
        except Exception as e:
            print(f"[cloud-grid] cache write failed: {e}")

        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("X-Cloud-Cache", "miss")
        self.send_header("X-Cloud-Source", source)
        self.send_header("Cache-Control", "private, max-age=600")
        self.end_headers()
        self.wfile.write(body)

    # /tiles/{z}/{x}/{y}.png — proxy + disk cache for CartoDB dark map tiles.
    # The first time a tile is requested it's fetched from {a,b,c,d}.basemaps.
    # cartocdn.com and saved to data/tile_cache/{z}/{x}/{y}.png. Every later
    # request hits the disk — works fine offline as long as you've zoomed
    # over the area once while connected. Pair with the "📥 Pre-cache for
    # offline" button (in the topbar) to bulk-warm a region in one click.
    def serve_tile(self) -> None:
        parts = self.path.split("?")[0].lstrip("/").split("/")
        # Expect /tiles/{z}/{x}/{y}.png — 4 segments after split.
        if len(parts) != 4 or parts[0] != "tiles":
            self.send_error(400, "bad tile path"); return
        try:
            z = int(parts[1]); x = int(parts[2])
            y_part = parts[3]
            if not y_part.endswith(".png"): raise ValueError("not png")
            y = int(y_part[:-4])
        except ValueError:
            self.send_error(400, "bad tile path"); return
        # Sanity bounds — z 0..18, x/y within the level's range.
        if not (0 <= z <= 18) or not (0 <= x < 2**z) or not (0 <= y < 2**z):
            self.send_error(400, "tile out of range"); return

        cache_path = os.path.join(ROOT, "data", "tile_cache", str(z), str(x), f"{y}.png")
        if os.path.isfile(cache_path):
            try:
                with open(cache_path, "rb") as f:
                    body = f.read()
                self.send_response(200)
                # the cache keeps Esri's JPEGs under the .png name: say what the bytes are
                self.send_header("Content-Type", "image/jpeg" if body[:2] == b"\xff\xd8" else "image/png")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("X-Tile-Cache", "hit")
                # Long-lived cache; tiles are immutable for our purposes.
                self.send_header("Cache-Control", "public, max-age=604800")
                self.end_headers()
                self.wfile.write(body)
                return
            except Exception as e:
                print(f"[tiles] cache read failed: {e}")

        # Cache miss — fetch from Esri's World Dark Gray Canvas (no key; its
        # attribution is shown on the map). CartoDB's free dark basemap began
        # answering with an "API KEY REQUIRED carto.com/basemaps/apikey" tile
        # (2026-11-29), and those placeholders were being cached as map.
        # Esri's tile path is z/y/x, not z/x/y.
        upstream = ("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/"
                    f"World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}")
        try:
            req = urllib.request.Request(upstream, headers={
                "User-Agent": "astrophotography-album/1.0",
            })
            with urllib.request.urlopen(req, timeout=10) as r:
                body = r.read()
                ctype = r.headers.get("Content-Type", "image/png")
            if not ctype.startswith("image/"):
                self.send_error(502, f"upstream tile was not an image ({ctype})")
                return
        except urllib.error.HTTPError as e:
            self.send_error(e.code, f"upstream tile: {e}")
            return
        except Exception as e:
            self.send_error(502, f"tile fetch failed: {e}")
            return

        # Persist for next time.
        try:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            with open(cache_path, "wb") as f:
                f.write(body)
        except Exception as e:
            print(f"[tiles] cache write failed: {e}")

        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Tile-Cache", "miss")
        self.send_header("Cache-Control", "public, max-age=604800")
        self.end_headers()
        self.wfile.write(body)

    def serve_location(self) -> None:
        global _location_cache, _location_cached_at
        now = time.time()
        if _location_cache is None or (now - _location_cached_at) > LOCATION_TTL_SEC:
            errors: list[str] = []
            for prov in LOCATION_PROVIDERS:
                try:
                    req = urllib.request.Request(prov["url"], headers={
                        "User-Agent": "astrophotography-album/1.0",
                        "Accept": "application/json",
                    })
                    with urllib.request.urlopen(req, timeout=6) as r:
                        data = json.loads(r.read().decode("utf-8"))
                    if not prov["ok"](data):
                        errors.append(f"{prov['name']}: bad payload")
                        continue
                    lat = float(data[prov["lat"]])
                    lon = float(data[prov["lon"]])
                    _location_cache = {
                        "lat": lat, "lon": lon,
                        "city": data.get(prov["city"]),
                        "region": data.get(prov["region"]),
                        "country": data.get(prov["country"]),
                        "timezone": data.get(prov["tz"]),
                        "source": "ip-geolocation",
                        "provider": prov["name"],
                    }
                    _location_cached_at = now
                    break
                except Exception as e:
                    errors.append(f"{prov['name']}: {e}")
            if _location_cache is None or _location_cached_at != now:
                self.send_error(502, "Location lookup failed: " + "; ".join(errors))
                return
        body = json.dumps(_location_cache).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "private, max-age=600")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def serve_bortle(self) -> None:
        """Light-pollution class at a coordinate, from the bundled atlas.

        Server-side on purpose. The atlas is 2.8 MB and the browser needs one
        pixel out of it, so shipping the file to the client would cost the
        whole download to answer a single lookup — and it would stop working
        on the phone over WiFi, which is where it is most useful.

        No network call, so this is the one panel that still answers at an
        observing site with no signal.
        """
        from urllib.parse import urlparse, parse_qs
        q = parse_qs(urlparse(self.path).query)
        try:
            lat = float(q.get("lat", [""])[0])
            lon = float(q.get("lon", [""])[0])
        except (ValueError, IndexError):
            self.send_error(400, "need ?lat=&lon=")
            return
        try:
            sys.path.insert(0, str(ROOT))
            from tools.bortle import bortle_for
            payload = bortle_for(lat, lon)
        except Exception as e:
            self.send_error(500, f"bortle lookup failed: {e}")
            return
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        # The atlas is a fixed file, so this only changes when the caller moves.
        self.send_header("Cache-Control", "private, max-age=86400")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def proxy_horizons(self) -> None:
        qs = self.path.split("?", 1)
        upstream_url = UPSTREAM + (("?" + qs[1]) if len(qs) > 1 else "")
        try:
            req = urllib.request.Request(
                upstream_url,
                headers={"Accept": "application/json", "User-Agent": "astrophotography-album/1.0"},
            )
            with urllib.request.urlopen(req, timeout=30) as r:
                body = r.read()
                self.send_response(r.status)
                self.send_header("Content-Type", r.headers.get("Content-Type", "application/json"))
                self.send_header("Cache-Control", "private, max-age=600")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
        except urllib.error.HTTPError as e:
            self.send_error(e.code, f"Horizons upstream error: {e.reason}")
        except urllib.error.URLError as e:
            self.send_error(502, f"Cannot reach Horizons: {e.reason}")
        except Exception as e:
            self.send_error(500, f"Proxy error: {e}")


def _lan_ip() -> str | None:
    """Best-effort LAN IPv4. Used to print a phone-reachable URL on startup —
    the trick is to open a UDP "connection" to an external address (no packet
    is actually sent) and read back the local end of the socket. Returns
    None when there's no usable interface."""
    import socket as _s
    sock = _s.socket(_s.AF_INET, _s.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return sock.getsockname()[0]
    except Exception:
        return None
    finally:
        sock.close()

def _serve_log(what: str) -> None:
    """Append the current exception to data/serve_errors.log (the EXE has no console)."""
    import traceback
    try:
        with open(Path(ROOT) / "data" / "serve_errors.log", "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {what}\n{traceback.format_exc()}\n")
    except OSError:
        pass


# Owner 2026-12-18: "it takes forever for the dome to sharpen where I'm viewing". The dome's sections are plain files
# asked for six at a time, and this server answered one request at a time, so they queued behind each other and behind
# whatever the app was asking (a 0.7 s /system-actions, a stage poll). The server now gives every connection a thread,
# but only GET/HEAD of a dome section runs in parallel: every other request still takes this one lock, so the app's own
# routes keep the one-at-a-time world they were written for (note 1 at _system_thread).
# 12-18 security (watertight review): the server listens on every address (the phone on WiFi) and the firewall lets it
# in on Private AND Public networks and over Tailscale, with no login. Measured before this guard: any device that could
# reach port 8765 got data/.r2_credentials.json, the cloud_cache listing and the location files; any web page open in a
# browser on this computer could read /location (Access-Control-Allow-Origin: *) and fire POST /system-run (bodies are
# read as JSON whatever their type). One guard now runs before every request:
#   * hidden files and folders are never served, except the dome's own .dome_survey;
#   * location data goes to this computer only;
#   * a request the browser marks cross-site is refused (a link to the app's front page still opens it);
#   * a write whose Origin is not the app, the local preview or the page's own host is refused;
#   * "Access-Control-Allow-Origin: *" becomes the caller's origin only when it is one of those.
_DOT_OK = (".dome_survey", ".well-known")
_ORIGINS_OK = {f"http://{h}:{p}" for h in ("127.0.0.1", "localhost") for p in (8765, 8777)}
_REMOTE_PRIVATE = ("/location", "/horizon-profile", "/data/horizon.json", "/data/app_state_backup.json",
                   "/data/cloud_cache", "/horizon-pano", "/data/horizon_pano")


# 12-19 public-app blocker 1 (watertight review 12-18, owner 12-19: installers): the public app listens on this computer
# only, refuses a Host it does not know (a web page that re-points its own name at 127.0.0.1 -- "DNS rebinding" -- would
# otherwise pass the Origin check, because its Origin and Host agree), and every write must carry the install's token.
# The owner's album keeps listening on WiFi for his phone. tools/public_build.py sets PUBLIC_MODE = True in the export.
#   phone access in the public app: create data/phone_access.on (or set AACC_LAN=1) and restart the app
#   the token: data/.serve_token (hidden, so never served), made once per install; the app's own pages get it from a
#   small script the server puts into each page (_serve_page), and tools/press_button.py reads the file.
PUBLIC_MODE = True
_ON = ("1", "on", "true", "yes")
_LOCAL_NAMES = ("127.0.0.1", "localhost", "::1")
_LAN_SUFFIXES = (".local", ".lan", ".home.arpa", ".internal", ".ts.net")
_TOKEN = None
_TOKEN_SCRIPT = r"""<script>/* the app's write token (src/serve.py _serve_page) */(()=>{const T="__T__",H="X-AACC-Token";
const same=(u)=>{try{return new URL(u,location.href).origin===location.origin}catch(e){return false}};
const f=window.fetch;window.fetch=function(i,o){o=o||{};const m=String(o.method||(i&&i.method)||"GET").toUpperCase();
if(m!=="GET"&&m!=="HEAD"&&same(typeof i==="string"||i instanceof URL?i:i.url)){const h=new Headers(o.headers||(i instanceof Request?i.headers:undefined));
h.set(H,T);o=Object.assign({},o,{headers:h})}return f.call(this,i,o)};
const xo=XMLHttpRequest.prototype.open,xs=XMLHttpRequest.prototype.send;
XMLHttpRequest.prototype.open=function(m,u){this.__w=String(m).toUpperCase()!=="GET"&&String(m).toUpperCase()!=="HEAD"&&same(u);return xo.apply(this,arguments)};
XMLHttpRequest.prototype.send=function(){if(this.__w){try{this.setRequestHeader(H,T)}catch(e){}}return xs.apply(this,arguments)}})();</script>"""


def _lan_on() -> bool:
    env = os.environ.get("AACC_LAN", "").strip().lower()
    if env:
        return env in _ON
    return (not PUBLIC_MODE) or os.path.exists(os.path.join(ROOT, "data", "phone_access.on"))


def _token_required() -> bool:
    return PUBLIC_MODE or os.environ.get("AACC_TOKEN", "").strip().lower() in _ON


def _token() -> str:
    global _TOKEN
    if _TOKEN is None:
        p = os.path.join(ROOT, "data", ".serve_token")
        try:
            t = open(p, encoding="utf-8").read().strip()
        except OSError:
            t = ""
        if len(t) < 20:
            t = secrets.token_urlsafe(24)
            try:
                os.makedirs(os.path.dirname(p), exist_ok=True)
                with open(p + ".tmp", "w", encoding="utf-8") as fh:
                    fh.write(t)
                os.replace(p + ".tmp", p)
            except OSError:                              # a read-only library still works, with a per-launch token
                pass
        _TOKEN = t
    return _TOKEN


def _token_ok(self) -> bool:
    return hmac.compare_digest((self.headers.get("X-AACC-Token") or "").strip(), _token())


def _host_ok(self) -> bool:
    host = (self.headers.get("Host") or "").strip().lower()
    if not host:                                         # an HTTP/1.0 client names no host
        return True
    name = host[1:host.find("]")] if host.startswith("[") else host.rsplit(":", 1)[0]
    if name in _LOCAL_NAMES:
        return True
    if not _lan_on():
        return False
    try:
        ipaddress.ip_address(name)
        return True
    except ValueError:
        pass
    return "." not in name or name.endswith(_LAN_SUFFIXES)


def _serve_page(self) -> bool:
    """The app's own pages (web/*.html) carry the token: a small script adds it to the page's own writes."""
    path = urllib.parse.unquote((self.path or "").split("?", 1)[0]).replace("\\", "/")
    if path.endswith("/"):
        path += "index.html"
    if not path.lower().endswith(".html") or ".." in path:
        return False
    f = self.translate_path(path)
    try:
        if os.path.commonpath([os.path.realpath(f), os.path.realpath(WEB)]) != os.path.realpath(WEB) or not os.path.isfile(f):
            return False
        page = open(f, encoding="utf-8", errors="replace").read()
    except (OSError, ValueError):
        return False
    tag = _TOKEN_SCRIPT.replace("__T__", _token())
    m = re.search(r"<head[^>]*>", page, re.I)
    page = page[:m.end()] + tag + page[m.end():] if m else tag + page
    body = page.encode("utf-8")
    self.send_response(200)
    self.send_header("Content-Type", "text/html; charset=utf-8")
    self.send_header("Content-Length", str(len(body)))
    self.end_headers()
    self.wfile.write(body)
    return True


Handler._serve_page = _serve_page


def _origin_ok(self, origin) -> bool:
    if not origin or origin == "null":                  # a cross-site "null" origin is refused by Sec-Fetch-Site
        return True
    host = (self.headers.get("Host") or "").strip()
    return origin in _ORIGINS_OK or bool(host) and origin in (f"http://{host}", f"https://{host}")


def _guard(self) -> bool:
    """True when the request was refused (a JSON 403 has been sent)."""
    path = urllib.parse.unquote((self.path or "").split("?", 1)[0]).replace("\\", "/")
    low = path.lower()
    why = None
    if any(s.startswith(".") and s not in _DOT_OK for s in low.split("/") if s):
        why = "hidden files are never served"
    elif not self._is_local() and any(low == p or low.startswith(p + "/") for p in _REMOTE_PRIVATE):
        why = "location data is served to this computer only"
    elif ((self.headers.get("Sec-Fetch-Site") or "").lower() == "cross-site"
          and not (self.command in ("GET", "HEAD") and (self.headers.get("Sec-Fetch-Mode") or "").lower() == "navigate"
                   and low in ("/", "/index.html"))):
        why = "a page on another site may not use this app"
    elif self.command not in ("GET", "HEAD", "OPTIONS") and not _origin_ok(self, self.headers.get("Origin")):
        why = "a page on another site may not use this app"
    elif not _host_ok(self):
        why = "this address does not name the app"
    elif _token_required() and self.command not in ("GET", "HEAD", "OPTIONS") and not _token_ok(self):
        why = "the app's write token is missing"
    if why is None:
        return False
    try:
        _serve_log(f"guard refused {self.command} {path[:120]} ({why}; site={self.headers.get('Sec-Fetch-Site')}, "
                   f"dest={self.headers.get('Sec-Fetch-Dest')}, origin={self.headers.get('Origin')})")
    except Exception:                                    # noqa: BLE001 -- the refusal itself must still go out
        pass
    body = json.dumps({"ok": False, "error": f"refused: {why}"}).encode("utf-8")
    try:
        self.send_response(403)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    except OSError:
        pass
    return True


_ONE_AT_A_TIME = threading.RLock()
_PARALLEL_FILES = ("/data/.dome_survey/tiles/",)


def _serialised(fn):
    def run(self, *a, **k):
        if _guard(self):
            return None
        if self.command in ("GET", "HEAD") and (self.path or "").startswith(_PARALLEL_FILES) and ".." not in self.path:
            return fn(self, *a, **k)
        with _ONE_AT_A_TIME:
            return fn(self, *a, **k)
    run._serialised = True
    return run


for _n in [n for n in dir(Handler) if n.startswith("do_")]:
    if not getattr(getattr(Handler, _n), "_serialised", False):
        setattr(Handler, _n, _serialised(getattr(Handler, _n)))

_base_send_header = Handler.send_header


def _send_header(self, keyword, value):
    # every reply used to say Access-Control-Allow-Origin: * -- only the app, the local preview and the page's own host
    # get a grant now, by name
    if keyword.lower() == "access-control-allow-origin" and value == "*":
        o = self.headers.get("Origin") if getattr(self, "headers", None) is not None else None
        if not o or o == "null" or not _origin_ok(self, o):
            return
        _base_send_header(self, "Vary", "Origin")
        value = o
    _base_send_header(self, keyword, value)


Handler.send_header = _send_header


def main() -> int:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PORT
    os.chdir(ROOT)
    threading.Thread(target=_throttle_loop, name="throttle", daemon=True).start()
    # Bind to 0.0.0.0 so the phone on the same WiFi can reach the server —
    # otherwise iOS Safari at http://<laptop>.local:8765 gets a "connection
    # refused". macOS / Linux firewalls may prompt on first run; allow.
    # 12-19: the public app listens on this computer only unless the user turns phone access on (_lan_on).
    bind = "0.0.0.0" if _lan_on() else "127.0.0.1"
    # One request at a time, so connections queue while one is served. Python's default
    # queue is 5: the recipe book asks for ~40 stage images at once and the rest were
    # refused, showing as broken images (2026-11-26). They wait their turn instead now.
    socketserver.TCPServer.request_queue_size = 128
    # 2026-11-29: inside Start Album.exe there is no console, and the listener went silent mid
    # re-render with nothing recorded -- the panel froze while the run went on. Every error is
    # written to data/serve_errors.log now, and the loop below keeps serving through it.
    class _LoggedServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
        daemon_threads = True                                   # a request still running never holds the app open

        def handle_error(self, request, client_address):
            # the dome drops a section it no longer needs (it left the view): the browser hangs up, nothing is wrong
            if isinstance(sys.exc_info()[1], (ConnectionAbortedError, ConnectionResetError, BrokenPipeError)):
                return
            _serve_log(f"request from {client_address}")

    # Walk forward if the port is taken
    for candidate in range(port, port + 50):
        try:
            with _LoggedServer((bind, candidate), Handler) as httpd:
                lan_ip = _lan_ip()
                hostname = socket.gethostname()
                print(f"Astrophotography Album — http://localhost:{candidate}")
                if lan_ip:
                    print(f"  Phone (same WiFi):   http://{lan_ip}:{candidate}")
                if hostname:
                    print(f"  Bonjour:             http://{hostname}.local:{candidate}")
                print("Press Ctrl-C (or close this window) to stop.")
                while True:
                    try:
                        httpd.serve_forever()
                        break                                   # shutdown() was asked for
                    except KeyboardInterrupt:
                        raise
                    except BaseException:                       # noqa: BLE001 -- SystemExit from a handler too
                        _serve_log("the serve loop stopped; serving again")
                        time.sleep(0.5)
            return 0
        except OSError as e:
            if e.errno in (48, 98, 10048):  # EADDRINUSE on macOS/Linux/Windows
                continue
            raise
    print("Could not bind to any port in the range", file=sys.stderr)
    return 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nStopped.")
