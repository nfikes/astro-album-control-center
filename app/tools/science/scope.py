"""The album's science scope: which targets have subs, and what a dry run plans.

One definition, used by run_all.py, build_index.py and the checks, so the
runner and the Overview cannot disagree about what "all" means.

Excluded: folders not in pipeline/pipelines.py TARGETS (this is how discard/
and held-out test folders stay out), targets whose preset or name says planet
or moon, and folders without any `siril/<id>/subs/*.fit`.
"""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SIRIL = ROOT / "siril"

# M 45 is the Pleiades open cluster. Its TARGETS preset is `nebula` because that
# is the processing chain the picture needed; the science type follows the
# object, and the Overview colours it as a cluster.
TYPE_OVERRIDE = {"m45": "cluster"}

EXCLUDE_WORDS = ("planet", "moon", "luna", "jupiter", "saturn", "mars", "venus",
                 "mercury", "uranus", "neptune", "discard", "held_out", "heldout")

_TIME = re.compile(r"_(\d{8})-(\d{6})\.fit$", re.IGNORECASE)
_EXP = re.compile(r"_([0-9]+(?:\.[0-9]+)?)s_", re.IGNORECASE)


def _sex(value: str, hours: bool) -> float | None:
    try:
        parts = [float(x) for x in str(value).strip().replace("+", "").split(":")]
    except (TypeError, ValueError):
        return None
    while len(parts) < 3:
        parts.append(0.0)
    sign = -1.0 if str(value).strip().startswith("-") else 1.0
    deg = abs(parts[0]) + parts[1] / 60.0 + parts[2] / 3600.0
    return sign * deg * (15.0 if hours else 1.0)


def registry() -> dict:
    from pipeline.pipelines import TARGETS
    return TARGETS


def file_time(name: str):
    """Night and DATE-OBS from a Seestar filename, without opening the FITS."""
    m = _TIME.search(str(name))
    if not m:
        return None, None
    d, t = m.group(1), m.group(2)
    night = f"{d[:4]}-{d[4:6]}-{d[6:]}"
    date_obs = f"{night}T{t[:2]}:{t[2:4]}:{t[4:6]}"
    return night, date_obs


def file_exptime(name: str) -> float:
    m = _EXP.search(str(name))
    try:
        return float(m.group(1)) if m else 0.0
    except (TypeError, ValueError):
        return 0.0


def _excluded(t) -> bool:
    s = f"{t.id} {t.obj_name} {t.usb_folder} {t.preset}".lower()
    return any(w in s for w in EXCLUDE_WORDS)


def target_type(tid: str, t) -> str:
    return TYPE_OVERRIDE.get(tid, getattr(t, "preset", "other") or "other")


def plan_target(tid: str, t=None) -> dict | None:
    d = SIRIL / tid / "subs"
    if not d.is_dir():
        return None
    if t is not None and _excluded(t):
        return None
    files = sorted(d.glob("*.fit"))
    if not files:
        return None
    from tools.science import common as C
    n_ir = n_lp = n_unknown = 0
    nights: set[str] = set()
    night_counts = defaultdict(lambda: {"ircut": 0, "lp": 0, "unknown": 0, "hours": 0.0})
    hours = 0.0
    first = last = None
    for p in files:
        f = C.filter_of(p)
        if f == "IRCUT":
            n_ir += 1
        elif f == "LP":
            n_lp += 1
        else:
            n_unknown += 1
        night, date_obs = file_time(p.name)
        if night:
            nights.add(night)
            if first is None or date_obs < first:
                first = date_obs
            if last is None or date_obs > last:
                last = date_obs
            key = "ircut" if f == "IRCUT" else "lp" if f == "LP" else "unknown"
            night_counts[night][key] += 1
            night_counts[night]["hours"] += file_exptime(p.name)
        hours += file_exptime(p.name)
    for row in night_counts.values():
        row["hours"] = round(row["hours"] / 3600.0, 3)
    return {
        "n_total": len(files), "n_ircut": n_ir, "n_lp": n_lp,
        "n_unknown": n_unknown, "nights": sorted(nights),
        "n_nights": len(nights), "first_utc": first, "last_utc": last,
        "hours": round(hours / 3600.0, 3),
        "night_counts": dict(night_counts),
        "master": bool(list((SIRIL / tid / "output").glob("*master*.fits"))),
    }


def scoped_targets() -> list[dict]:
    """Every target in TARGETS that has subs and is not a planet/moon."""
    out = []
    for tid, t in registry().items():
        plan = plan_target(tid, t)
        if plan is None:
            continue
        out.append({
            "id": tid, "name": t.obj_name, "type": target_type(tid, t),
            "preset": t.preset,
            "ra_deg": _sex(t.ra, True), "dec_deg": _sex(t.dec, False),
            "plan": plan,
        })
    return out


def target_ids() -> list[str]:
    return [z["id"] for z in scoped_targets()]
