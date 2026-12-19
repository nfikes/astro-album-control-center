"""Build data/science/index.json, the one file the Science window reads first.

    python tools/science/build_index.py

The index lists every scoped target, measured or not. Unmeasured targets carry
the counts and dates parsed from their sub filenames, so the Overview can show
the whole album immediately instead of only the targets that have run. The
window loads a target's heavy catalogue/tags/series only when that target is
picked.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.science import common as C  # noqa: E402
from tools.science import scope  # noqa: E402


def precision_table(cat: dict) -> list[dict]:
    rows = []
    for lo in range(7, 14):
        vals = [v["scatter"] for v in cat.get("stars", {}).values()
                if v.get("g") is not None and lo <= v["g"] < lo + 1
                and v.get("n", 0) >= 5 and np.isfinite(v.get("scatter", np.nan))]
        if len(vals) >= 5:
            rows.append({"g_lo": lo, "g_hi": lo + 1, "n": len(vals),
                         "scatter": round(float(np.median(vals)), 4)})
    return rows


def build() -> dict:
    status = C.read_json(C.DATA / "run_status.json") or {"targets": {}}
    failures = []
    targets = []
    for z in scope.scoped_targets():
        tid = z["id"]
        plan = z["plan"]
        cat = C.read_json(C.DATA / f"catalogue_{tid}.json") or {}
        tags = C.read_json(C.DATA / f"tags_{tid}.json") or {}
        subs = C.read_json(C.DATA / f"subs_{tid}.json") or {}
        sky = C.read_json(C.DATA / f"sky_{tid}.json") or {}
        measured = bool(cat.get("n_stars")) or bool(cat.get("only_lp")) or bool(subs.get("n_lp"))
        field = cat.get("field") or {}
        if field.get("ra_deg") is None:
            try:
                field = C.field_info(tid)
            except Exception:  # noqa: BLE001 — no master yet; use the registry position
                field = {"ra_deg": z.get("ra_deg"), "dec_deg": z.get("dec_deg"),
                         "width_deg": None, "height_deg": None, "pa_deg": None,
                         "pixel_scale_arcsec": None, "width_px": None, "height_px": None}
        if field.get("ra_deg") is None:
            field["ra_deg"] = z.get("ra_deg")
            field["dec_deg"] = z.get("dec_deg")
        counts = tags.get("counts") or {}
        rows = [r for v in (tags.get("tags") or {}).values() for r in v]
        if tags.get("counts_credible"):
            credible_counts = tags["counts_credible"]
            n_credible = int(tags.get("n_credible", sum(credible_counts.values())))
        else:
            credible_counts = {k: sum(1 for r in (tags.get("tags") or {}).get(k, [])
                                      if r.get("credible")) for k in counts}
            n_credible = sum(credible_counts.values())
        subs_nights = subs.get("nights") or []
        if subs_nights:
            nights = len(subs_nights)
            night_list = [n["night"] for n in subs_nights]
            first_utc = min((n.get("first_utc") for n in subs_nights if n.get("first_utc")),
                            default=plan.get("first_utc"))
            last_utc = max((n.get("last_utc") for n in subs_nights if n.get("last_utc")),
                           default=plan.get("last_utc"))
            hours = subs.get("hours", plan.get("hours"))
            night_counts = {n["night"]: {"ircut": n.get("n_ir", 0), "lp": n.get("n_lp", 0),
                                         "hours": n.get("hours", 0.0)}
                            for n in subs_nights}
        else:
            nights = plan.get("n_nights", 0)
            night_list = plan.get("nights", [])
            first_utc = plan.get("first_utc")
            last_utc = plan.get("last_utc")
            hours = plan.get("hours")
            night_counts = plan.get("night_counts") or {}
        st = (status.get("targets") or {}).get(tid) or {}
        if st.get("status") == "failed":
            failures.append({"id": tid, "name": z["name"], "error": st.get("error")})
        targets.append({
            "id": tid,
            "name": z["name"],
            "type": z["type"],
            "preset": z["preset"],
            "measured": measured,
            "status": st.get("status", "measured" if measured else "not measured"),
            "error": st.get("error"),
            "ra_deg": field.get("ra_deg"),
            "dec_deg": field.get("dec_deg"),
            "field": field,
            "ircut_subs": plan.get("n_ircut", 0),
            "lp_subs": plan.get("n_lp", 0),
            "subs": plan.get("n_total", 0),
            "nights": nights,
            "night_list": night_list,
            "first_utc": first_utc,
            "last_utc": last_utc,
            "hours": hours,
            "night_counts": night_counts,
            "stars": cat.get("n_stars", 0),
            "gaia": cat.get("n_gaia", 0),
            "gaia_fraction": cat.get("gaia_fraction", 0),
            "tags": counts,
            "credible": credible_counts,
            "n_tags": sum(counts.values()) if counts else len(rows),
            "n_credible": n_credible,
            "precision": precision_table(cat) if cat else [],
            "sky_median": (round(float(np.median([n["sky_mag"] for n in sky.get("nights", [])
                                                 if n.get("sky_mag") is not None])), 2)
                           if any(n.get("sky_mag") is not None for n in sky.get("nights", []))
                           else None),
            "files": ({
                "catalogue": f"data/science/catalogue_{tid}.json",
                "tags": f"data/science/tags_{tid}.json",
                "lightcurves": f"data/science/lightcurves_{tid}.json",
                "sky": f"data/science/sky_{tid}.json",
                "subs": f"data/science/subs_{tid}.json",
                "series": f"data/science/series_{tid}.json",
            } if measured else {}),
        })
    out = {
        "generated_utc": C.Time.now().isot,
        "scope": {
            "targets": len(targets),
            "measured": sum(1 for t in targets if t["measured"]),
            "ircut_subs": sum(t["ircut_subs"] for t in targets),
            "lp_subs": sum(t["lp_subs"] for t in targets),
            "hours": round(sum(float(t["hours"] or 0.0) for t in targets), 2),
        },
        "failures": failures,
        "targets": targets,
    }
    C.write_json(C.DATA / "index.json", out)
    print(f"index: {len(targets)} targets ({out['scope']['measured']} measured), "
          f"{out['scope']['ircut_subs']} IRCUT + {out['scope']['lp_subs']} LP subs, "
          f"{len(failures)} failure(s) -> data/science/index.json", flush=True)
    for t in targets:
        if t["measured"]:
            print(f"  {t['name']}: {t['stars']} stars, "
                  f"{100 * (t['gaia_fraction'] or 0):.1f}% Gaia, "
                  f"{t['ircut_subs']} IRCUT + {t['lp_subs']} LP, {t['nights']} nights, "
                  f"tags {t['n_tags']} / credible {t['n_credible']}", flush=True)
    return out


if __name__ == "__main__":
    build()
