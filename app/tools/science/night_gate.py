"""Photometric-night gate for transit finding (owner 2026-12-08: "for transit finding we need to take nights with
zero clouds" / "We can probably easily gate that"). Reads what the cloud gate already measured for every night,
`siril/<id>/output/<id>_cloud.json` -> nights{"YYYYMMDD FILTER": {subs, rejected, rescued, p10, median_transparency}},
and, where Science has measured the night, the per-sub zero points in data/science/sky_<id>.json.

A night is PHOTOMETRIC only if
  - the cloud gate rejected no sub and rescued no sub that night (rescued = kept despite cloud),
  - 90% of its subs are within 15% of the target's clearest transparency (p10 >= P10_MIN),
  - and, when Science zero points exist: after trimming twilight ends (sky > 0.15 mag brighter than the night's
    darkest stretch), every zero point is within +-0.05 mag of the night median and the robust scatter <= 0.03.
Anything else is "not photometric" with its reason. Transits are searched on photometric nights only; variables may
use every night. -> data/science/nights.json (git-ignored: Science is per person).

    python tools/science/night_gate.py            # all targets, prints the counts
"""
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "science" / "nights.json"
P10_MIN = 0.85
ZP_BAND, ZP_SCATTER, TWILIGHT = 0.05, 0.03, 0.15


def zp_verdict(subs: list) -> str | None:
    """None = passes; else the reason. subs: [{mjd, zp, sky_mag}] for one night, time-ordered."""
    if len(subs) < 20:
        return "too few measured subs"
    dark = max(s["sky_mag"] for s in subs)                  # larger mag/arcsec^2 = darker sky
    keep = [s for s in subs if s["sky_mag"] >= dark - TWILIGHT]
    if len(keep) < 20:
        return "twilight only"
    zps = [s["zp"] for s in keep]
    med = st.median(zps)
    mad = 1.4826 * st.median([abs(z - med) for z in zps])
    if mad > ZP_SCATTER:
        return f"zero point scatter {mad:.3f} mag (clouds)"
    worst = max(abs(z - med) for z in zps)
    if worst > ZP_BAND:
        return f"zero point excursion {worst:.2f} mag (clouds)"
    return None


def main() -> int:
    out = {"rule": {"p10_min": P10_MIN, "zp_band": ZP_BAND, "zp_scatter": ZP_SCATTER, "twilight_mag": TWILIGHT,
                    "source": "siril/<id>/output/<id>_cloud.json + data/science/sky_<id>.json"}, "targets": {}}
    n_ok = n_all = 0
    for p in sorted((ROOT / "siril").glob("*/output/*_cloud.json")):
        tid = p.parent.parent.name
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        sci = {}
        sp = ROOT / "data" / "science" / f"sky_{tid}.json"
        if sp.exists():
            for s in json.loads(sp.read_text(encoding="utf-8")).get("subs", []):
                sci.setdefault(s.get("night", "").replace("-", ""), []).append(s)
        rows = {}
        for key, v in (d.get("nights") or {}).items():
            date = key.split()[0]
            why = []
            if v.get("rejected"):
                why.append(f"{v['rejected']} sub(s) rejected for cloud")
            if v.get("rescued"):
                why.append(f"{v['rescued']} sub(s) kept despite cloud")
            p10 = v.get("p10")
            if p10 is None:
                why.append("no transparency measured")
            elif p10 < P10_MIN:
                why.append(f"transparency p10 {p10:.2f} < {P10_MIN}")
            if not why and date in sci:
                r = zp_verdict(sorted(sci[date], key=lambda s: s["mjd"]))
                if r:
                    why.append(r)
            rows[key] = {"photometric": not why, "reason": "; ".join(why) or "clear",
                         "subs": v.get("subs"), "p10": p10, "zp_checked": date in sci}
            n_all += 1
            n_ok += not why
        # nights Science measured that the cloud gate never judged (a stale _cloud.json): the zero point alone decides
        for date, subs in sci.items():
            if any(k.split()[0] == date for k in rows):
                continue
            r = zp_verdict(sorted(subs, key=lambda s: s["mjd"]))
            rows[f"{date} (no cloud-gate verdict)"] = {"photometric": r is None, "reason": r or "clear (zero point only)",
                                                      "subs": len(subs), "p10": None, "zp_checked": True}
            n_all += 1
            n_ok += r is None
        out["targets"][tid] = rows
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    print(f"{n_ok} of {n_all} nights photometric across {len(out['targets'])} targets -> {OUT.relative_to(ROOT)}")
    for tid, rows in out["targets"].items():
        ok = [k for k, r in rows.items() if r["photometric"]]
        if ok:
            print(f"  {tid}: {', '.join(ok)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
