"""Sub-satellite positions for the Science globe.

    python tools/science/sat_globe.py [--selftest]

For every trail pass that has a satellite match, find that NORAD id in the
nearest on-disk orbit snapshot (skyfield/sgp4, no network), then write the
sub-satellite latitude, longitude and height at the trail's mid time plus a
short arc over the trail's time span to data/science/sat_globe.json.

The output contains satellite geometry only: no observer position and no
site. Unmatched trails are not placed (their distance is unknown); the file
only counts them so the page can say how many are still unidentified.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "science"
PASSES = DATA / "trail_passes.json"
ORBITS = DATA / "orbits"
OUT = DATA / "sat_globe.json"
MAX_SNAPSHOT_AGE_D = 3
ARC_POINTS = 7
GROUP_LABEL = ("Starlink", "other active", "debris")


# ── small JSON / time helpers ─────────────────────────────────────────────

def _read_json(path: Path):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _write_json(path: Path, doc: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with open(tmp, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    tmp.replace(path)


def _parse_utc(value) -> dt.datetime | None:
    text = str(value or "").strip().replace("Z", "+00:00")
    if not text:
        return None
    try:
        when = dt.datetime.fromisoformat(text)
    except ValueError:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=dt.timezone.utc)
    return when.astimezone(dt.timezone.utc)


def _iso(when: dt.datetime) -> str:
    return when.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")


def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")


# ── orbit snapshots ───────────────────────────────────────────────────────

def snapshot_days() -> list[tuple[dt.date, Path]]:
    out = []
    if not ORBITS.exists():
        return out
    for path in ORBITS.iterdir():
        if not path.is_dir():
            continue
        try:
            day = dt.date.fromisoformat(path.name)
        except ValueError:
            continue
        if any(path.glob("*.tle")):
            out.append((day, path))
    return sorted(out)


def nearest_snapshot(night: str):
    """Nearest snapshot directory to a trail's night, or None if too old."""
    try:
        nd = dt.date.fromisoformat(str(night)[:10])
    except ValueError:
        return None
    best = None
    for day, path in snapshot_days():
        age = abs((nd - day).days)
        if best is None or age < best[2]:
            best = (day, path, age)
    if best is None or best[2] > MAX_SNAPSHOT_AGE_D:
        return None
    return best


def load_element(day_dir: Path, norad: int):
    """Find one NORAD element set without loading the whole snapshot."""
    norad = int(norad)
    for path in sorted(Path(day_dir).glob("*.tle")):
        try:
            lines = [ln.strip() for ln in
                     path.read_text(encoding="ascii", errors="replace").splitlines()]
        except OSError:
            continue
        i = 0
        while i + 2 < len(lines):
            name, l1, l2 = lines[i], lines[i + 1], lines[i + 2]
            i += 3
            if not (l1.startswith("1 ") and l2.startswith("2 ")
                    and len(l1) >= 69 and len(l2) >= 69):
                continue
            try:
                line_norad = int(l1[2:7])
            except ValueError:
                continue
            if line_norad == norad:
                return {"norad": norad, "name": name or str(norad),
                        "l1": l1, "l2": l2, "tle_group": path.stem}
    return None


def classify(name: str, tle_group: str | None) -> str:
    """The three legend groups the page draws."""
    upper = str(name or "").upper()
    group = str(tle_group or "").lower()
    if "STARLINK" in upper:
        return "Starlink"
    if ("DEB" in upper or "R/B" in upper or "ROCKET" in upper
            or "debris" in group):
        return "debris"
    return "other active"


# ── geometry ──────────────────────────────────────────────────────────────

def _timescale():
    from skyfield.api import load
    return load.timescale()


def _position(sat, ts, when: dt.datetime) -> dict:
    sub = sat.at(ts.from_datetime(when)).subpoint()
    lon = ((float(sub.longitude.degrees) + 180.0) % 360.0) - 180.0
    return {
        "utc": _iso(when),
        "lat": round(float(sub.latitude.degrees), 3),
        "lon": round(lon, 3),
        "height_km": round(float(sub.elevation.km), 1),
    }


def _arc(sat, ts, start: dt.datetime, end: dt.datetime) -> list[dict]:
    if end <= start:
        end = start + dt.timedelta(seconds=20)
    span = end - start
    points = []
    for i in range(ARC_POINTS):
        when = start + span * (i / max(1, ARC_POINTS - 1))
        points.append(_position(sat, ts, when))
    return points


def build(passes_doc: dict | None = None, write: bool = True) -> dict:
    """Build the globe document from trail passes + on-disk element sets."""
    from skyfield.api import EarthSatellite

    doc = passes_doc if passes_doc is not None else (_read_json(PASSES) or {})
    passes = doc.get("passes") or []
    ts = _timescale()
    rows = []
    for trail in passes:
        match = trail.get("match")
        if not match or not match.get("norad"):
            continue
        night = trail.get("night") or str(trail.get("utc_first") or "")[:10]
        snapshot = nearest_snapshot(night)
        if snapshot is None:
            continue
        element = load_element(snapshot[1], int(match["norad"]))
        if element is None:
            continue
        start = _parse_utc(trail.get("utc_first"))
        end = _parse_utc(trail.get("utc_last"))
        if start is None:
            continue
        if end is None or end <= start:
            end = start + dt.timedelta(seconds=20)
        mid = start + (end - start) / 2
        try:
            sat = EarthSatellite(element["l1"], element["l2"],
                                 element["name"], ts)
            arc = _arc(sat, ts, start, end)
            middle = _position(sat, ts, mid)
        except Exception:  # noqa: BLE001 — one bad element set must not empty the globe
            continue
        name = match.get("name") or element["name"]
        group = classify(name, match.get("group") or element["tle_group"])
        rows.append({
            "trail_id": trail.get("id"),
            "name": name,
            "norad": int(match["norad"]),
            "group": group,
            "mid_utc": _iso(mid),
            "lat": middle["lat"],
            "lon": middle["lon"],
            "height_km": middle["height_km"],
            "arc": arc,
        })

    groups = {}
    for row in rows:
        groups[row["group"]] = groups.get(row["group"], 0) + 1
    out = {
        "generated_utc": _now_iso(),
        "counts": {
            "trails": len(passes),
            "matched": len(rows),
            "unmatched": max(0, len(passes) - len(rows)),
            "groups": groups,
        },
        "satellites": rows,
    }
    if write:
        _write_json(OUT, out)
    return out


# ── selftest ──────────────────────────────────────────────────────────────

def selftest() -> bool:
    days = snapshot_days()
    if not days:
        print("FAIL sat_globe selftest: no orbit snapshot", flush=True)
        return False
    day, day_dir = days[-1]
    element = None
    for path in sorted(day_dir.glob("*.tle")):
        lines = [ln.strip() for ln in
                 path.read_text(encoding="ascii", errors="replace").splitlines()]
        if len(lines) >= 3 and lines[1].startswith("1 ") and lines[2].startswith("2 "):
            try:
                norad = int(lines[1][2:7])
            except ValueError:
                continue
            element = {"norad": norad, "name": lines[0] or str(norad),
                       "l1": lines[1], "l2": lines[2], "tle_group": path.stem}
            break
    if element is None:
        print("FAIL sat_globe selftest: snapshot has no element set", flush=True)
        return False
    from skyfield.api import EarthSatellite
    ts = _timescale()
    sat = EarthSatellite(element["l1"], element["l2"], element["name"], ts)
    start = sat.epoch.utc_datetime() + dt.timedelta(seconds=30)
    fake = {"passes": [{
        "id": "selftest-trail", "night": day.isoformat(),
        "utc_first": _iso(start), "utc_last": _iso(start + dt.timedelta(seconds=25)),
        "match": {"norad": element["norad"], "name": element["name"],
                  "group": element["tle_group"]},
    }]}
    doc = build(fake, write=False)
    rows = doc.get("satellites") or []
    if len(rows) != 1:
        print("FAIL sat_globe selftest: synthetic pass was not placed", flush=True)
        return False
    row = rows[0]
    if not (math.isfinite(row["lat"]) and math.isfinite(row["lon"])
            and math.isfinite(row["height_km"])):
        print("FAIL sat_globe selftest: non-finite position", flush=True)
        return False
    if abs(row["lat"]) > 90 or abs(row["lon"]) > 180 or row["height_km"] <= 0:
        print("FAIL sat_globe selftest: position outside a physical range", flush=True)
        return False
    if len(row["arc"]) != ARC_POINTS:
        print("FAIL sat_globe selftest: arc is incomplete", flush=True)
        return False
    if row["group"] not in GROUP_LABEL:
        print("FAIL sat_globe selftest: unknown legend group", flush=True)
        return False
    text = json.dumps(doc, ensure_ascii=False).lower()
    if "observer" in text or "sitelat" in text or "sitelong" in text:
        print("FAIL sat_globe selftest: output carries an observation position", flush=True)
        return False
    print(f"PASS sat_globe: NORAD {row['norad']} at {row['lat']:.2f}, {row['lon']:.2f} "
          f"{row['height_km']:.0f} km, arc {len(row['arc'])} points, no observer", flush=True)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return 0 if selftest() else 1
    doc = build()
    counts = doc["counts"]
    print(f"sat_globe: {counts['matched']} matched, {counts['unmatched']} unmatched "
          f"of {counts['trails']} trails -> {OUT.relative_to(ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
