"""Build data/science/combined.json — the small file behind the Science "All objects" views.

    python tools/science/combine.py
    python tools/science/combine.py --selftest

The 70 MB of per-target catalogues stay on disk until one object is picked.  The
All views only need this file plus index.json: a compact, evenly downsampled
sample of every sub's quality row, the per-target precision bins, every tag and
the per-target positions/hours.  It is written at the end of run_all.py and a
failure there never fails a Science run.

JSON is indent=1 and LF (the repository rule).  Nothing here reads or writes a
site location.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "science"

# Keep the sample under this many per-sub rows.  The chart says how many of the
# album's subs are shown; a stride keeps every target represented and the JSON
# under the 15 MB sign-off limit.
MAX_QUALITY_ROWS = 12000


def _read(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def _write(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def _num(v, digits):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, digits)


def _quality_row(tid: str, row: dict) -> dict | None:
    """One compact per-sub quality row; None when it has nothing to plot."""
    out = {
        "t": tid,
        "d": row.get("date_obs"),
        "n": row.get("night"),
        "m": _num(row.get("mjd"), 6),
        "e": _num(row.get("exptime"), 2),
        "f": row.get("filter"),
        "z": _num(row.get("zp"), 3),
        "s": _num(row.get("sky_mag"), 2),
        "w": _num(row.get("fwhm"), 2),
        "nm": _num(row.get("n_match"), 0),
    }
    if out["m"] is None or not any(out[k] is not None for k in ("z", "s", "w", "nm")):
        return None
    return out


def _precision_summary(rows: list[dict]) -> dict:
    numeric = [r for r in rows if _num(r.get("scatter"), 6) is not None
               and _num(r.get("n"), 0)]
    if not numeric:
        return {"n_bins": 0, "median_scatter": None, "best_scatter": None,
                "best_g_lo": None, "best_g_hi": None, "g_min": None, "g_max": None}
    weight = sum(float(r["n"]) for r in numeric)
    mean = sum(float(r["scatter"]) * float(r["n"]) for r in numeric) / weight
    best = min(numeric, key=lambda r: float(r["scatter"]))
    los = [r.get("g_lo") for r in numeric if r.get("g_lo") is not None]
    his = [r.get("g_hi") for r in numeric if r.get("g_hi") is not None]
    return {
        "n_bins": len(numeric),
        "median_scatter": round(mean, 4),
        "best_scatter": round(float(best["scatter"]), 4),
        "best_g_lo": best.get("g_lo"),
        "best_g_hi": best.get("g_hi"),
        "g_min": min(los) if los else None,
        "g_max": max(his) if his else None,
    }


def _combined_precision(per_target: list[dict]) -> list[dict]:
    """Weighted per-magnitude-bin summary over every catalogue."""
    bins: dict[tuple, dict] = {}
    for t in per_target:
        for r in t.get("precision") or []:
            scatter = _num(r.get("scatter"), 6)
            n = _num(r.get("n"), 0)
            lo, hi = r.get("g_lo"), r.get("g_hi")
            if scatter is None or not n or lo is None or hi is None:
                continue
            key = (int(lo), int(hi))
            b = bins.setdefault(key, {"g_lo": int(lo), "g_hi": int(hi), "n": 0,
                                      "_sum": 0.0, "targets": 0})
            b["n"] += int(n)
            b["_sum"] += scatter * int(n)
            b["targets"] += 1
    out = []
    for key in sorted(bins):
        b = bins[key]
        out.append({"g_lo": b["g_lo"], "g_hi": b["g_hi"], "n": b["n"],
                    "targets": b["targets"],
                    "scatter": round(b["_sum"] / b["n"], 4) if b["n"] else None})
    return out


def build(data_dir: Path = DATA) -> dict:
    """Read index + the per-target small files; return the combined document."""
    data_dir = Path(data_dir)
    index = _read(data_dir / "index.json", {}) or {}
    targets = index.get("targets") or []
    by_id = {t.get("id"): t for t in targets if t.get("id")}

    # ── per-sub quality rows, evenly downsampled ──────────────────────
    raw: list[dict] = []
    hours_rows: list[dict] = []
    per_target_total: dict[str, int] = {}
    for t in targets:
        tid = t.get("id")
        if not tid:
            continue
        doc = _read(data_dir / f"subs_{tid}.json", {}) or {}
        rows = doc.get("subs") or []
        per_target_total[tid] = len(rows)
        for r in rows:
            if r.get("date_obs"):
                hours_rows.append({"t": tid, "d": r.get("date_obs"),
                                   "n": r.get("night"), "f": r.get("filter")})
            q = _quality_row(tid, r)
            if q:
                raw.append(q)
    total = len(raw)
    stride = max(1, math.ceil(total / MAX_QUALITY_ROWS))
    quality = raw[::stride] if stride > 1 else raw

    # ── per-target precision bins + combined bins ─────────────────────
    per_target = []
    for t in targets:
        tid = t.get("id")
        if not tid:
            continue
        rows = t.get("precision") or []
        summary = _precision_summary(rows)
        per_target.append({
            "id": tid,
            "name": t.get("name") or tid,
            "type": t.get("type") or "other",
            "measured": bool(t.get("measured")),
            "stars": t.get("stars") or 0,
            "gaia_fraction": t.get("gaia_fraction"),
            "sky_median": t.get("sky_median"),
            "precision": rows,
            **summary,
        })
    combined_precision = _combined_precision(per_target)

    # ── every tag, with its object context ────────────────────────────
    tags: list[dict] = []
    for t in targets:
        tid = t.get("id")
        if not tid:
            continue
        doc = _read(data_dir / f"tags_{tid}.json", {}) or {}
        for kind, rows in (doc.get("tags") or {}).items():
            for z in rows or []:
                row = {k: v for k, v in z.items() if k != "vetting"}
                row.update({"target_id": tid, "target_name": t.get("name") or tid,
                            "target_type": t.get("type") or "other", "kind": kind})
                tags.append(row)
    tags.sort(key=lambda z: (0 if z.get("credible") else 1, z.get("kind") or "",
                             z.get("target_id") or "", str(z.get("id") or "")))

    # ── per-target position/hour summary ──────────────────────────────
    target_rows = []
    for t in targets:
        tid = t.get("id")
        if not tid:
            continue
        target_rows.append({
            "id": tid,
            "name": t.get("name") or tid,
            "type": t.get("type") or "other",
            "ra_deg": t.get("ra_deg"),
            "dec_deg": t.get("dec_deg"),
            "hours": t.get("hours"),
            "ircut_subs": t.get("ircut_subs") or 0,
            "lp_subs": t.get("lp_subs") or 0,
            "nights": t.get("nights") or 0,
            "stars": t.get("stars") or 0,
            "gaia_fraction": t.get("gaia_fraction"),
            "n_tags": t.get("n_tags") or 0,
            "n_credible": t.get("n_credible") or 0,
            "measured": bool(t.get("measured")),
            "sky_median": t.get("sky_median"),
        })

    # ── small global files the All views also need ────────────────────
    # Folding them in means an All-objects page loads only combined.json +
    # index.json; the app falls back to these files only when the combined
    # document predates this key.
    day_scores = _read(data_dir.parent / "day_scores" / "summary.json", {}) or {}

    return {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"),
        "source": "data/science/index.json + subs_<id>.json + tags_<id>.json",
        "scope": index.get("scope") or {},
        "n_targets": len(target_rows),
        "quality": {
            "total": total,
            "shown": len(quality),
            "stride": stride,
            "per_target_total": per_target_total,
            "subs": quality,
        },
        "precision": {
            "bins": combined_precision,
            "per_target": per_target,
        },
        "tags": tags,
        "targets": target_rows,
        "hours": hours_rows,
        "nights": _read(data_dir / "nights.json", {}) or {},
        "day_scores": day_scores,
        "past_transits": _read(data_dir / "past_transits.json", {}) or {},
        "trail_passes": _read(data_dir / "trail_passes.json", {}) or {},
    }


def combine(data_dir: Path = DATA) -> dict:
    """Build and write combined.json; returns the document."""
    data_dir = Path(data_dir)
    doc = build(data_dir)
    out = data_dir / "combined.json"
    _write(out, doc)
    size = out.stat().st_size
    print(f"combine: {doc['n_targets']} targets, {doc['quality']['shown']}/"
          f"{doc['quality']['total']} quality rows, {len(doc['tags'])} tags -> "
          f"data/science/combined.json ({size / 1e6:.2f} MB)", flush=True)
    return doc


# ── self-test ──────────────────────────────────────────────────────────
def _synthetic(root: Path) -> None:
    (root / "data" / "science").mkdir(parents=True, exist_ok=True)
    idx = {
        "scope": {"targets": 2, "measured": 2, "ircut_subs": 3, "lp_subs": 1, "hours": 0.2},
        "targets": [
            {"id": "aa", "name": "A A", "type": "galaxy", "measured": True,
             "ra_deg": 10.5, "dec_deg": 41.2, "hours": 0.1, "ircut_subs": 2,
             "lp_subs": 0, "nights": 1, "stars": 12, "gaia_fraction": 0.5,
             "n_tags": 1, "n_credible": 1, "sky_median": 18.2,
             "precision": [{"g_lo": 9, "g_hi": 10, "n": 6, "scatter": 0.04}]},
            {"id": "bb", "name": "B B", "type": "nebula", "measured": True,
             "ra_deg": 20.5, "dec_deg": -3.2, "hours": 0.1, "ircut_subs": 1,
             "lp_subs": 1, "nights": 1, "stars": 8, "gaia_fraction": 0.25,
             "n_tags": 0, "n_credible": 0, "sky_median": None,
             "precision": []},
        ],
    }
    _write(root / "data" / "science" / "index.json", idx)
    subs = {"subs": [
        {"date_obs": "2026-12-01T22:10:00", "mjd": 61377.9236, "exptime": 10,
         "filter": "IRCUT", "zp": 18.4, "sky_mag": 18.1, "fwhm": 4.2, "n_match": 120},
        {"date_obs": "2026-12-01T22:12:00", "mjd": 61377.925, "exptime": 10,
         "filter": "LP", "zp": None, "sky_mag": None, "fwhm": 4.4, "n_match": 80},
        {"date_obs": "2026-12-01T22:14:00", "mjd": 61377.9264, "exptime": 10,
         "filter": "IRCUT", "zp": 18.5, "sky_mag": 18.0, "fwhm": 4.1, "n_match": 118},
    ]}
    for tid in ("aa", "bb"):
        _write(root / "data" / "science" / f"subs_{tid}.json", subs)
    tag = {"tags": {"variable": [
        {"id": "123", "ra": 10.6, "dec": 41.1, "g": 11.1, "mag": 12.2,
         "n": 20, "scatter": 0.4, "expected": 0.05, "ratio": 8.0,
         "amplitude": 0.9, "flags": [], "flag_text": [], "credible": True,
         "vetting": {"field": "must not reach combined.json"}},
    ]}, "counts": {"variable": 1}, "n_credible": 1}
    _write(root / "data" / "science" / "tags_aa.json", tag)
    _write(root / "data" / "science" / "tags_bb.json", {"tags": {}, "counts": {}})


def selftest() -> int:
    # The DSH sandbox refuses nested writes below a tempfile-created directory
    # on Windows, so use one deterministic ignored folder inside the workspace.
    import shutil
    root = DATA / "_combine_selftest"
    if root.exists():
        shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True, exist_ok=True)
    try:
        _synthetic(root)
        doc = build(root / "data" / "science")
        assert doc["n_targets"] == 2, doc["n_targets"]
        assert doc["quality"]["total"] == 6 and doc["quality"]["shown"] == 6
        assert len(doc["hours"]) == 6
        assert len(doc["tags"]) == 1 and doc["tags"][0]["credible"] is True
        assert doc["tags"][0]["target_id"] == "aa"
        assert "vetting" not in doc["tags"][0]
        assert doc["precision"]["bins"][0]["scatter"] == 0.04
        assert doc["targets"][0]["ra_deg"] == 10.5
        text = json.dumps(doc)
        assert not re.search(r"SITELAT|SITELONG|latitude|longitude", text, re.I)
        print("PASS combine synthetic index/subs/tags")
        print("PASS combine quality rows and per-target counts")
        print("PASS combine tag context and precision bins")
        print("PASS combine contains no site location")
    finally:
        shutil.rmtree(root, ignore_errors=True)
    # A real run is intentionally not part of --selftest: it would rewrite the
    # person's data/science/combined.json just to prove the writer works.
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Combine the Science data for the All-objects views.")
    ap.add_argument("--selftest", action="store_true", help="run the synthetic self-test")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    combine(DATA)
    return 0


if __name__ == "__main__":
    sys.exit(main())
