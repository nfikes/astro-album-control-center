#!/usr/bin/env python3
"""Which filter a sub belongs to: IRCUT (broadband UV/IR-cut) or LP (dual-band).

The Seestar writes the filter into every light frame's NAME --
``Light_M 31_20.0s_IRCUT_20260724-004955.fit`` and
``Light_M 31_20.0s_LP_20261207-201500.fit`` -- so the name is the first and
cheapest answer.  Only when a name carries neither tag is the frame's FILTER
header read, and only that one header key: a sub header also carries the
observer's site, which no report or inventory may copy.

The 2026-12-08 brief: keep IRCUT and LP frames separate.  Production used to
stack both together in ``siril/<id>/subs``; Siril then copied the FILTER
keyword from ONE frame into the master, so NGC 6871's 777 LP subs were
calibrated as IRCUT.  Everything downstream that needs the filter asks this
module instead of guessing from a single copied header.

    from sub_filter import filter_of, split, majority
    filter_of("Light_M 31_20.0s_LP_20261207-201500.fit")   # "LP"
    split(paths)                                            # {"LP": [...], ...}
    majority(paths)                                         # "LP"
"""
from __future__ import annotations

import json
import re
from pathlib import Path

FILTERS = ("IRCUT", "LP", "SO")      # SO = SII + OIII dual-band (data/filters.json; owner 2026-12-10)
UNKNOWN = "?"
ROOT = Path(__file__).resolve().parents[1]
NIGHT_LOG = ROOT / "data" / "filter_log.json"
_SUB = re.compile(r"^Light_(.+?)_[0-9]+(?:\.[0-9]+)?s_(?:LP|IRCUT)_(\d{8})-(\d{6})", re.IGNORECASE)
_LOG_CACHE: dict = {"mtime": None, "rows": {}}

_NAME = re.compile(r"_(LP|IRCUT)_", re.IGNORECASE)
_EXPOSURE = re.compile(r"_([0-9]+(?:\.[0-9]+)?)s_", re.IGNORECASE)
_HEADER_CACHE: dict[tuple[str, int, int], str] = {}


def _normalise(value: object) -> str:
    """A FILTER header value -> "IRCUT" | "LP" | "?".

    Named for the two physical filters, not for ZWO's marketing labels.  An
    unknown value stays "?" rather than being forced into one of them: a wrong
    answer here is what miscalibrated NGC 6871.
    """
    v = str(value or "").strip().upper()
    if not v or v in {"?", "UNKNOWN", "NONE", "OPEN", "CLEAR"}:
        return UNKNOWN
    # SII + OIII first: its header may say "DUAL" too, and LP must not swallow it.
    if any(w in v for w in ("SII", "S2", "SULFUR", "SULPHUR")):
        return "SO"
    # LP next: "L-PRO" / "DUAL" / "LIGHT POLLUTION" never contain IRCUT.
    if "LP" in v or "L-PRO" in v or "DUAL" in v or "LIGHT POLLUTION" in v:
        return "LP"
    if "IRCUT" in v or "IR-CUT" in v or "UV/IR" in v or "UVIR" in v or "UV-IR" in v:
        return "IRCUT"
    return UNKNOWN


def _header_filter(path: Path) -> str:
    """The FILTER key alone, cached by (path, mtime_ns, size)."""
    try:
        st = path.stat()
        key = (str(path.resolve()), st.st_mtime_ns, st.st_size)
        if key in _HEADER_CACHE:
            return _HEADER_CACHE[key]
        # Imported here so the name path (all real Seestar subs) needs no
        # astropy/numpy import at all.
        from astropy.io import fits

        with fits.open(str(path), memmap=True) as hd:
            value = hd[0].header.get("FILTER", "")
        out = _normalise(value)
        _HEADER_CACHE[key] = out
        return out
    except Exception:                                          # noqa: BLE001
        return UNKNOWN


def night_of(name: str) -> tuple[str, str] | None:
    """(object as named, evening date YYYY-MM-DD) for a Seestar light name; a sub before noon belongs to the
    previous evening."""
    m = _SUB.search(Path(name).name)
    if not m:
        return None
    import datetime as _dt
    t = _dt.datetime.strptime(m.group(2) + m.group(3), "%Y%m%d%H%M%S")
    return m.group(1).strip().upper(), (t - _dt.timedelta(hours=12)).date().isoformat()


def _logged(name: str) -> str | None:
    """The night log's filter for this sub, or None (data/filter_log.json, re-read when it changes)."""
    try:
        mt = NIGHT_LOG.stat().st_mtime_ns
    except OSError:
        return None
    if _LOG_CACHE["mtime"] != mt:
        rows = {}
        try:
            for r in json.loads(NIGHT_LOG.read_text(encoding="utf-8")).get("nights") or []:
                f = str(r.get("filter") or "").upper()
                if f in FILTERS:
                    rows[(str(r.get("object") or "").strip().upper(), str(r.get("night") or ""))] = f
        except (OSError, ValueError, AttributeError):
            rows = {}
        _LOG_CACHE.update(mtime=mt, rows=rows)
    if not _LOG_CACHE["rows"]:
        return None
    key = night_of(name)
    return _LOG_CACHE["rows"].get(key) if key else None


def filter_of(path: str | Path) -> str:
    """``"LP"`` / ``"IRCUT"`` / ``"SO"`` / ``"?"`` for one frame.

    The night log (data/filter_log.json) wins: an external filter on the Seestar
    still gets an IRCUT/LP name tag.  Otherwise the name wins when it carries a
    tag (every Seestar light frame does), and a frame named without one falls
    back to its FILTER header key only.
    """
    p = Path(path)
    logged = _logged(p.name)               # a night the telescope could not name (an external filter) wins
    if logged:
        return logged
    m = _NAME.search(p.name)
    if m:
        return m.group(1).upper()
    return _header_filter(p)


def split(paths) -> dict[str, list]:
    """Group paths by filter, preserving each filter's input order.

    Every group present in ``paths`` appears (including ``"?"``); filters with
    no frames do not.  The path objects themselves are returned unchanged.
    """
    groups: dict[str, list] = {}
    for p in paths:
        groups.setdefault(filter_of(p), []).append(p)
    return groups


def majority(paths) -> str:
    """The filter most of ``paths`` belong to, or ``"?"``.

    Only known filters can win.  A tie is broken by ``FILTERS`` order, so the
    answer is deterministic for a test and never silently depends on dict
    iteration.
    """
    paths = list(paths)
    if not paths:
        return UNKNOWN
    counts = {f: 0 for f in FILTERS}
    for p in paths:
        f = filter_of(p)
        if f in counts:
            counts[f] += 1
    if not any(counts.values()):
        return UNKNOWN
    return sorted(FILTERS, key=lambda f: (-counts[f], FILTERS.index(f)))[0]


def exposure_seconds(path: str | Path) -> float:
    """A frame's exposure from its name, else its EXPTIME header key only."""
    p = Path(path)
    m = _EXPOSURE.search(p.name)
    if m:
        return float(m.group(1))
    try:
        from astropy.io import fits

        with fits.open(str(p), memmap=True) as hd:
            return float(hd[0].header.get("EXPTIME") or 0.0)
    except Exception:                                          # noqa: BLE001
        return 0.0


def _manifest_names(path: str | Path) -> list[str]:
    """Sub names from a ``*_master.subs.json`` sidecar, in either of its shapes."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    subs = doc.get("subs") if isinstance(doc, dict) else doc
    if isinstance(subs, dict):
        return [str(k) for k in subs]
    if isinstance(subs, list):
        out = []
        for s in subs:
            if isinstance(s, str):
                out.append(s)
            elif isinstance(s, dict):
                out.append(str(s.get("name") or s.get("file") or ""))
        return [x for x in out if x]
    return []


def manifest_names(path: str | Path) -> list[str]:
    """Public: the sub names in a master's ``.subs.json`` sidecar (empty if none)."""
    return _manifest_names(path)


def stacked_filter(master: str | Path) -> str:
    """The filter the MASTER was really stacked from.

    A master's own FILTER keyword is only one frame's copied value.  When the
    stack's manifest is beside it (``<master>.subs.json``), the majority of the
    frames it holds is the truth.  A per-filter cache master has no manifest
    yet its FILTER was written deliberately by the stacker, so it is the
    fallback.  Never derives anything from a raw sub header.
    """
    m = Path(master)
    names = _manifest_names(m.with_suffix(".subs.json"))
    if names:
        got = majority(names)
        if got != UNKNOWN:
            return got
    try:
        from astropy.io import fits

        with fits.open(str(m), memmap=True) as hd:
            return _normalise(hd[0].header.get("FILTER", ""))
    except Exception:                                          # noqa: BLE001
        return UNKNOWN


def breakdown_names(names) -> dict[str, dict]:
    """Counts and hours by filter for a list of sub NAMES (no file access needed)."""
    out: dict[str, dict] = {}
    for nm in names:
        f = filter_of(nm)
        if f not in FILTERS:
            continue
        row = out.setdefault(f, {"subs": 0, "hours": 0.0})
        row["subs"] += 1
        row["hours"] += exposure_seconds(nm)
    for row in out.values():
        row["hours"] = round(row["hours"] / 3600.0, 2)
    return out


def breakdown(paths) -> dict[str, dict]:
    """Counts and hours by filter for a list of sub paths.

    The one shape the inventory and the depth reports share:
    ``{"IRCUT": {"subs": n, "hours": h}, "LP": {...}}``.  Empty on no paths.
    """
    out: dict[str, dict] = {}
    for f, items in split(paths).items():
        if f not in FILTERS:
            continue
        out[f] = {"subs": len(items),
                  "hours": round(sum(exposure_seconds(p) for p in items) / 3600.0, 2)}
    return out


__all__ = ["FILTERS", "UNKNOWN", "filter_of", "split", "majority",
           "exposure_seconds", "stacked_filter", "manifest_names", "breakdown",
           "breakdown_names"]
