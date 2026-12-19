"""Past transits we may already have caught.

For every field in `pipeline/pipelines.py` TARGETS, find the known transiting
hosts that fall inside the Seestar frame.  The frame is 1.30 deg x 2.30 deg at
any rotation, so the safe test is a 0.65 deg radius around the field centre.

For each of that target's measured nights (`data/science/subs_<id>.json`) the
night gate (`data/science/nights.json`, produced by tools/science/night_gate.py)
says whether the night was photometric.  This tool predicts every transit that
overlaps the night's measured window, marks the ones with a full crossing and
30 min of baseline on both sides, and, where the host is in the measured
catalogue, records its Gaia id so the Science window can draw the predicted
window on the host's light curve.

    python tools/science/past_transits.py
"""
from __future__ import annotations

import datetime as dt
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCI = ROOT / "data" / "science"
KT_PATH = SCI / "known_transits.json"
NIGHTS_PATH = SCI / "nights.json"
OUT = SCI / "past_transits.json"

sys.path.insert(0, str(ROOT / "tools" / "science"))
import known_transits as KT                      # noqa: E402

FIELD_RADIUS_DEG = 0.65
BASELINE_MIN = 30.0
CATALOGUE_MATCH_ARCSEC = 3.0


def parse_ra(text: str) -> float:
    h, m, s = (float(x) for x in str(text).replace(":", " ").split())
    return (h + m / 60.0 + s / 3600.0) * 15.0


def parse_dec(text: str) -> float:
    t = str(text).strip()
    sign = -1.0 if t.startswith("-") else 1.0
    d, m, s = (float(x) for x in t.lstrip("+-").replace(":", " ").split())
    return sign * (d + m / 60.0 + s / 3600.0)


def load_targets() -> dict:
    try:
        from pipeline.pipelines import TARGETS
        return dict(TARGETS)
    except Exception:                             # noqa: BLE001
        # Importing the pipeline is normally cheap; if a machine cannot import
        # it, the registry is still readable as a literal.
        src = (ROOT / "pipeline" / "pipelines.py").read_text(encoding="utf-8")
        out = {}
        for m in re.finditer(r'"([a-z0-9_]+)"\s*:\s*Target\("([^"]+)",\s*"([^"]+)",\s*"([^"]+)",\s*"([^"]+)"', src):
            out[m.group(1)] = type("T", (), {
                "id": m.group(1), "obj_name": m.group(3),
                "ra": m.group(4), "dec": m.group(5),
            })()
        return out


def load_night_gate() -> dict[str, dict[str, dict]]:
    """{target_id: {'YYYY-MM-DD': {photometric, reason, filter}}}."""
    if not NIGHTS_PATH.exists():
        return {}
    doc = json.loads(NIGHTS_PATH.read_text(encoding="utf-8"))
    out: dict[str, dict[str, dict]] = {}
    for tid, rows in (doc.get("targets") or {}).items():
        days: dict[str, dict] = {}
        for key, r in (rows or {}).items():
            m = re.match(r"^(\d{4})(\d{2})(\d{2})(?:\s+([A-Z]+))?", key)
            if not m:
                continue
            day = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
            prev = days.get(day)
            entry = {
                "photometric": bool(r.get("photometric")),
                "reason": r.get("reason") or "",
                "filter": m.group(4) or "",
                "subs": r.get("subs"),
            }
            # Any filter clear means the night is usable for that crossing.
            if prev is None:
                days[day] = entry
            else:
                prev["photometric"] = prev["photometric"] or entry["photometric"]
                if entry["photometric"] and not prev["reason"]:
                    prev["reason"] = entry["reason"]
        out[tid] = days
    return out


def nearest_catalogue_star(target_id: str, ra_deg: float, dec_deg: float,
                           cache: dict) -> dict | None:
    """The measured star nearest the host, if it is within 3 arcsec."""
    if target_id not in cache:
        path = SCI / f"catalogue_{target_id}.json"
        cache[target_id] = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    cat = cache[target_id]
    if not cat:
        return None
    best = None
    for sid, s in (cat.get("stars") or {}).items():
        sep = KT.angular_sep_deg(ra_deg, dec_deg, float(s.get("ra", 0)), float(s.get("dec", 0))) * 3600.0
        if best is None or sep < best[0]:
            best = (sep, sid, s)
    if best is None or best[0] > CATALOGUE_MATCH_ARCSEC:
        return None
    sep, sid, s = best
    if not str(sid).isdigit():
        return None
    return {"gaia_id": str(sid), "gaia_sep_arcsec": round(sep, 2), "gaia_g": s.get("g")}


def target_nights(target_id: str, gate: dict | None = None) -> list[dict]:
    """Measured windows from subs_<id>.json, else the night gate's dates.

    The measured windows are exact (first/last sub UTC).  A target with only
    a night-gate verdict has no per-sub times in Science data, so its night is
    the nominal 18:00-06:00 UTC window; the match records that approximation.
    """
    path = SCI / f"subs_{target_id}.json"
    if path.exists():
        doc = json.loads(path.read_text(encoding="utf-8"))
        out = []
        for n in doc.get("nights") or []:
            if not n.get("first_utc") or not n.get("last_utc"):
                continue
            n = dict(n)
            n["window_source"] = "subs"
            out.append(n)
        if out:
            return out
    out = []
    for day, row in ((gate or {}).get(target_id) or {}).items():
        d = dt.date.fromisoformat(day)
        start = dt.datetime(d.year, d.month, d.day, 18, 0, tzinfo=dt.timezone.utc)
        end = start + dt.timedelta(hours=12)
        out.append({
            "night": day,
            "first_utc": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "last_utc": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "n": row.get("subs"),
            "photometric": row.get("photometric"),
            "photometric_reason": row.get("reason"),
            "window_source": "gate-date (18:00-06:00 UTC nominal)",
        })
    return out


def build() -> dict:
    if not KT_PATH.exists():
        raise SystemExit("data/science/known_transits.json is missing: "
                         "run python tools/science/known_transits.py --refresh")
    kt = json.loads(KT_PATH.read_text(encoding="utf-8"))
    planets = kt.get("planets") or []
    targets = load_targets()
    gate = load_night_gate()
    cat_cache: dict = {}
    matches = []
    hosts_in_fields = 0
    targets_with_subs = 0
    targets_with_windows = 0

    for tid, target in targets.items():
        nights = target_nights(tid, gate)
        if nights:
            targets_with_windows += 1
            if any(n.get("window_source") == "subs" for n in nights):
                targets_with_subs += 1
        try:
            tra = parse_ra(target.ra)
            tdec = parse_dec(target.dec)
        except (TypeError, ValueError):
            continue
        for p in planets:
            sep = KT.angular_sep_deg(tra, tdec, float(p["ra"]), float(p["dec"]))
            if sep > FIELD_RADIUS_DEG:
                continue
            hosts_in_fields += 1
            if not nights:
                continue
            cat = nearest_catalogue_star(tid, float(p["ra"]), float(p["dec"]), cat_cache)
            for night in nights:
                day = str(night.get("night") or "")
                first = night.get("first_utc")
                last = night.get("last_utc")
                if not day or not first or not last:
                    continue
                start = KT.to_jd(first)
                end = KT.to_jd(last)
                gate_row = (gate.get(tid) or {}).get(day)
                photometric = bool(gate_row["photometric"]) if gate_row else bool(night.get("photometric"))
                reason = gate_row["reason"] if gate_row else (night.get("photometric_reason") or "")
                for tr in KT.predict(p, first, last):
                    dur = tr["egress_jd"] - tr["ingress_jd"]
                    if dur <= 0:
                        continue
                    overlap = max(0.0, min(tr["egress_jd"], end) - max(tr["ingress_jd"], start))
                    if overlap <= 0:
                        continue
                    coverage = overlap / dur
                    baseline_before = start <= tr["ingress_jd"] - BASELINE_MIN / 1440.0
                    baseline_after = end >= tr["egress_jd"] + BASELINE_MIN / 1440.0
                    matches.append({
                        "planet": p["pl_name"],
                        "hostname": p["hostname"],
                        "host_ra": p["ra"],
                        "host_dec": p["dec"],
                        "host_mag": p["mag"],
                        "host_mag_band": p["mag_band"],
                        "depth_pct": p["depth_pct"],
                        "duration_h": tr["duration_h"],
                        "target_id": tid,
                        "target_name": getattr(target, "obj_name", tid),
                        "field_sep_deg": round(sep, 4),
                        "date": day,
                        "night_filter": (gate_row or {}).get("filter", ""),
                        "night_subs": night.get("n"),
                        "window_source": night.get("window_source", "subs"),
                        "photometric": photometric,
                        "night_reason": reason,
                        "ingress_jd": tr["ingress_jd"],
                        "mid_jd": tr["mid_jd"],
                        "egress_jd": tr["egress_jd"],
                        "ingress_mjd": tr["ingress_jd"] - 2400000.5,
                        "mid_mjd": tr["mid_jd"] - 2400000.5,
                        "egress_mjd": tr["egress_jd"] - 2400000.5,
                        "ingress_utc": tr["ingress_utc"],
                        "mid_utc": tr["mid_utc"],
                        "egress_utc": tr["egress_utc"],
                        "coverage": round(coverage, 4),
                        "baseline_before": baseline_before,
                        "baseline_after": baseline_after,
                        "baseline": bool(baseline_before and baseline_after),
                        "ephemeris_unc_min": round(tr["uncertainty_min"], 2),
                        "gaia_id": (cat or {}).get("gaia_id"),
                        "gaia_sep_arcsec": (cat or {}).get("gaia_sep_arcsec"),
                        "gaia_g": (cat or {}).get("gaia_g"),
                    })

    matches.sort(key=lambda r: (r["date"], r["target_id"], r["mid_jd"]))
    phot_baseline = [r for r in matches if r["photometric"] and r["baseline"] and r["coverage"] >= 0.999]
    doc = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "known_transits.json x pipeline/pipelines.py TARGETS x data/science/nights.json",
        "known_transits_fetched_utc": kt.get("fetched_utc"),
        "field_radius_deg": FIELD_RADIUS_DEG,
        "baseline_min": BASELINE_MIN,
        "targets_checked": len(targets),
        "targets_with_subs": targets_with_subs,
        "targets_with_windows": targets_with_windows,
        "hosts_in_fields": hosts_in_fields,
        "n_matches": len(matches),
        "n_photometric_baseline": len(phot_baseline),
        "matches": matches,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(doc, fh, indent=1, ensure_ascii=False, allow_nan=False)
        fh.write("\n")
    return doc


def main() -> int:
    try:
        doc = build()
    except SystemExit as e:
        print(str(e), file=sys.stderr)
        return 2
    print(f"{OUT.relative_to(ROOT)}: {doc['n_matches']} predicted crossings in "
          f"{doc['targets_with_windows']} target fields; "
          f"{doc['n_photometric_baseline']} on a photometric night with baseline")
    for r in doc["matches"]:
        if r["photometric"] and r["baseline"] and r["coverage"] >= 0.999:
            print(f"  {r['date']}  {r['planet']:<22} {r['target_name']:<14} "
                  f"depth {r['depth_pct']:.2f}%  {100*r['coverage']:.0f}%  "
                  f"{r['ingress_utc']} -> {r['egress_utc']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
