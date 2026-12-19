#!/usr/bin/env python3
"""The fix ledger: every photo's defects, the node settings changed for them, and how it turned out.

Owner 2026-12-13: "Do you have documented somewhere all the fixes we have done to all the photos and their matching
defects and what nodes we had to modify the settings for?" ... "That might be a good database to keep track of."

Until now that knowledge lived in a dozen places. This tool gathers them into ONE database, data/fix_ledger.json, rebuilt
from the records themselves (nothing typed by hand, so it cannot drift):
  labels    every render's labels in shipping_review/ (deny, deny/_older, review, confirm): defect (side), who said it,
            confirmed / denied, and the photo's verdict (denied, in review, confirmed)
  settings  every per-photo node setting: the recipe book's per-target overrides, the ASIP 3 milestone settings, the
            cluster / M 46 / deny-round picks, the knot-gate strengths; each with its NODE (recipe book flags, the
            node.setting pins as written)
  promotes  every TEST render put into the review pile by promote_test.py (its kept "before" copy names why)
  fixes     the join: a setting given to a photo after a defect was confirmed on it, and the outcome of the next verdict
            (confirmed = the fix held, denied = it did not, open = not judged yet)
tools/tune_advice.py reads this ledger for its evidence (the closed loop: label -> advice -> tune -> verdict -> ledger).

    python tools/fix_ledger.py              # rebuild data/fix_ledger.json and print a summary
    python tools/fix_ledger.py ngc6604      # also print one photo's history
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SR = ROOT / "shipping_review"
OUT = ROOT / "data" / "fix_ledger.json"
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "pipeline")]


def _j(p: Path, default=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _ts(p: Path) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(p.stat().st_mtime))


def labels() -> list[dict]:
    """One row per render that carried labels."""
    rows = []
    conf = (_j(SR / "confirm" / "confirmed.json", {}) or {}).get("photos", {})
    for f in sorted(SR.rglob("*.defects.json")):
        d = _j(f, {}) or {}
        tid = d.get("id") or re.sub(r"_\d{8}_\d{6}$", "", f.name.split(".")[0])
        rel = f.relative_to(SR).as_posix()
        verdict = ("denied" if rel.startswith("deny/") else "confirmed" if rel.startswith("confirm/")
                   else "in review" if rel.startswith("review/") else rel.split("/")[0])
        tags = [{"defect": t["defect"], "side": t.get("side"), "status": t.get("status"), "by": t.get("by"),
                 "when": t.get("when")} for t in d.get("tags", [])]
        whens = [t["when"] for t in tags if t.get("when")]
        rows.append({"photo": tid, "file": rel, "verdict": verdict,
                     "when": (conf.get(tid, {}).get("confirmed") if verdict == "confirmed" else None) or (max(whens) if whens else _ts(f)),
                     "defects": sorted({t["defect"] + (f" ({t['side']})" if t.get("side") else "") for t in tags if t["status"] == "confirmed"}),
                     "not_there": sorted({t["defect"] for t in tags if t["status"] == "denied"}),
                     "pins": [f"#{p['n']} {p.get('note') or ''}".strip() for p in d.get("pins", [])]})
    return rows


def settings() -> list[dict]:
    """One row per per-photo setting, with its node."""
    import tune_advice as TA
    node, _ = TA.flag_nodes()
    rows = []
    S = TA.settings()                                       # tid -> {flag: (value, source)}
    # where each source's date comes from; per-target overrides have none on record (the recipe file is rebuilt), so
    # they are listed but never joined to a label by a date they do not have
    E = ROOT / "experiments"
    stamp = {"cluster round 3": E / "cluster_stars/cluster_like_ngc752_v3.json", "M 46 round 4": E / "cluster_stars/m46_stars_v4.json",
             "deny_round_": None}
    mm = _j(E / "asip3_render/milestone_match.json", {}) or {}
    for tid, fl in S.items():
        for flag, (val, src) in fl.items():
            when = None
            if src == "milestone settings":
                when = (mm.get(tid, {}).get("when") or "").replace(" ", "T") or None
            elif src.startswith("deny_round_"):
                p = E / "deny_round" / f"{src.split()[0]}.json"
                when = _ts(p) if p.exists() else None
            else:
                p = next((v for k, v in stamp.items() if v and src.startswith(k)), None)
                when = _ts(p) if p and p.exists() else None
            rows.append({"photo": tid, "node": node.get(flag, "?"), "setting": flag, "value": val, "source": src,
                         "when": when, **({} if when else {"date": "not on record"})})
    for f in sorted((ROOT / "experiments/asip3_render").glob("knot_gate_*.json")):    # node.setting pins
        r = _j(f, {}) or {}
        tid = r.get("target") or f.stem.replace("knot_gate_", "")
        for g, x in (r.get("renders") or {}).items():
            if g == "off" or x.get("failed"):
                continue
            rows.append({"photo": tid, "node": "filter_combine", "setting": "strength", "value": g,
                         "source": f"knot gate test ({f.name})", "when": _ts(f), "test_only": True,
                         "also": {"filter_conditioner.star_mask": "ew", "continuum_subtraction.mode": "off"},
                         "measured": {k: v for k, v in (x.get("knots_a") or {}).items() if k in ("median", "blend_z")}})
    return rows


def promotes() -> list[dict]:
    import pipelines as P
    by_name = {t.obj_name: k for k, t in P.TARGETS.items()}
    rows = []
    for f in sorted((SR / "dev_review").glob("*TEST*/*_ASIP3_before_*.jpg")):
        m = re.match(r"(.+?)_ASIP3_before_(.+)\.jpg$", f.name)
        if m:
            rows.append({"photo": by_name.get(m.group(1), m.group(1)), "why": m.group(2), "when": _ts(f),
                         "kept_before": f.relative_to(ROOT).as_posix()})
    return rows


def join(L: list[dict], S: list[dict], Pr: list[dict]) -> list[dict]:
    """A fix = a setting (or a promotion) given after a defect was confirmed on that photo, and the next verdict."""
    out = []
    for s in [dict(x, kind="setting") for x in S if not x.get("test_only")] + [dict(x, kind="promote") for x in Pr]:
        if not s.get("when"):
            continue
        mine = sorted((r for r in L if r["photo"] == s["photo"]), key=lambda r: r["when"] or "")
        before = [r for r in mine if (r["when"] or "") <= s["when"] and r["defects"]]
        if not before:
            continue
        # what it was for: every defect on a render of it that was DENIED before this (still outstanding), else the
        # last labelled render's
        outstanding = sorted({d for r in before if r["verdict"] == "denied" for d in r["defects"]}) or before[-1]["defects"]
        after = [r for r in mine if (r["when"] or "") > s["when"] and r["verdict"] in ("confirmed", "denied", "in review")]
        nxt = after[0] if after else None
        out.append({"photo": s["photo"], "for": outstanding, "labelled": before[-1]["when"],
                    **({"node": s["node"], "setting": s["setting"], "value": s["value"]} if s["kind"] == "setting"
                       else {"node": "(promotion)", "setting": s["why"], "value": ""}),
                    "source": s.get("source") or "promote_test.py", "given": s["when"],
                    "outcome": ({"confirmed": "held (confirmed)", "denied": "did not hold (denied)",
                                 "in review": "open (in review)"}[nxt["verdict"]] if nxt else "open (not re-rated yet)"),
                    "next_render": nxt["file"] if nxt else None,
                    "next_defects": nxt["defects"] if nxt else None})
    return sorted(out, key=lambda r: (r["photo"], r["given"]))


def main() -> int:
    L, S, Pr = labels(), settings(), promotes()
    F = join(L, S, Pr)
    db = {"about": "tools/fix_ledger.py: every photo's defects, the node settings changed for them and the outcome "
                   "(owner 2026-12-13: 'That might be a good database to keep track of')",
          "made": time.strftime("%Y-%m-%dT%H:%M:%S"), "fixes": F, "labels": L, "settings": S, "promotes": Pr}
    OUT.write_text(json.dumps(db, indent=1, ensure_ascii=False), encoding="utf-8")
    held = sum(1 for f in F if f["outcome"].startswith("held"))
    nope = sum(1 for f in F if f["outcome"].startswith("did not"))
    print(f"ledger: {len(L)} labelled renders, {len(S)} per-photo settings, {len(Pr)} promotions -> {len(F)} fixes "
          f"({held} held, {nope} did not, {len(F) - held - nope} open) -> {OUT.relative_to(ROOT)}", flush=True)
    for tid in [a for a in sys.argv[1:] if not a.startswith("-")]:
        for f in (x for x in F if x["photo"] == tid):
            print(f"  {f['given'][:16]} {f['node']}.{f['setting']}={f['value']} for {', '.join(f['for'])} -> {f['outcome']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
