#!/usr/bin/env python3
"""Write shipping_review/<date>_MORNING_REVIEW.md from the plan folders' _measures.json:
one row per photo, what changed most and anything that got worse (owner 2026-11-27:
"when I return in the morning I know exactly what to expect").

    python tools/morning_review.py 2026-11-28
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SR = ROOT / "shipping_review"
# key: (name, higher is better)
KEYS = {"lvl": ("subject level above the sky", None), "det": ("subject detail 8-64 px", True),
        "dpl": ("detail per level", True), "col": ("subject colour", True),
        "ring": ("star ring (<0 = dark ring)", True), "cn": ("sky colour noise", False)}


def row(d: Path) -> str:
    try:
        m = json.loads((d / "_measures.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return f"| {d.name[16:]} | - | no measures (render failed?) | - |"
    a, b = m.get("today (shipped)", {}), m.get("plan", {})
    sys.path.insert(0, str(ROOT / "pipeline"))
    import pipelines as P
    t = P.TARGETS.get(d.name.replace("2026-11-27_plan_", ""))
    name = t.obj_name if t else d.name
    chg, worse = [], []
    for k, (label, up) in KEYS.items():
        if k not in a or k not in b:
            continue
        x, y = float(a[k]), float(b[k])
        if k == "ring":
            if y < 0 <= x or y < x - 2:
                worse.append(f"{label} {x:+.1f} -> {y:+.1f}")
            continue
        rel = (y / x - 1) if x else 0.0
        if up is None:
            chg.append(f"{label} {100 * rel:+.0f}%")
            continue
        good = rel > 0 if up else rel < 0
        (chg if good else worse).append(f"{label} {100 * rel:+.0f}%") if abs(rel) >= 0.05 else None
    oa, ob = a.get("oct"), b.get("oct")
    if oa and ob:
        chg.append(f"deep-sky noise 0-1 px {100 * (ob[0] / oa[0] - 1):+.0f}%")
    cls = t.preset if t else ""
    return (f"| [{name}]({d.name}/) | {cls} | {'; '.join(chg[:4]) or '-'} | "
            f"{'; '.join(worse) or 'nothing measured worse'} |")


def main() -> int:
    date = sys.argv[1] if len(sys.argv) > 1 else "2026-11-28"
    plans = sorted(p for p in SR.iterdir() if p.is_dir() and p.name.startswith("2026-11-27_plan_"))
    single = sorted(p.name for p in SR.iterdir() if p.is_dir() and not p.name.startswith("2026-11-27_plan_"))
    lines = [f"# Morning review, {date}", "",
             "THE PLAN (pipelines.PLAN_ARGS) on each photo, rendered as production would, beside today's shipped render.",
             "In each folder: `__1_now` / `__2_plan`, `closeups/` (stars, deep sky, subject core and edge at 1:1 and 2x,",
             "lossless PNG; arrow keys in a photo viewer flip between versions; one side-by-side per spot), `_measures.txt`.", "",
             "| photo | class | biggest changes (plan vs today) | worse |", "|---|---|---|---|"]
    lines += [row(p) for p in plans]
    lines += ["", "## Single-change folders still to judge", ""] + [f"- `{n}`" for n in single]
    lines += ["", "Everything already judged was moved to the Recycle Bin; see README.md (top) and pipeline_suggestions.md."]
    out = SR / f"{date}_MORNING_REVIEW.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{out.name}: {len(plans)} plan folders, {len(single)} single-change folders")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
