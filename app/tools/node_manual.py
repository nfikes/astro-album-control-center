#!/usr/bin/env python3
"""The ASIP reference manual's data (owner 2026-12-08: "put all documentation and usage guidance info into one tab. I need
something like a good reference manual on each node. That way we can scan the entire ASIP pipeline so that each node is used
correctly for the types of images it consumes").

Merges, per node in execution order:
  data/node_docs.json             what it does, how it adapts, manual knobs, when to go manual, worries, sources
  tools/pipeline_recipe.py NODES  where it runs, its flags, what it fixes, measured facts
  pipeline/pipelines.py           what each image CLASS actually passes to it (PROTECTED_PRESET_ARGS then PLAN_ARGS, the
                                  production order: the plan wins) and which targets override it (PER_TARGET_ARGS)
  docs/NODE_USAGE_AUDIT_*.md      the official-documentation audit, when present (verdict + suggested change per node)
  data/defect_causes.json         every named image defect -> looks like, measured cause, nodes, fix, status, evidence
-> data/node_manual.json (indent=1). The app's Settings -> Reference manual reads it: a defect index at the top and
   "Defects this node can cause" in each node's chapter.

    python tools/node_manual.py
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "pipeline"))
import pipeline_recipe as R  # noqa: E402
import pipelines as P  # noqa: E402

CLASSES = ("galaxy", "nebula", "cluster")


def argmap(args: list[str]) -> dict[str, str]:
    """--flag value pairs (a flag without a value maps to 'on'); later ones win."""
    out: dict[str, str] = {}
    i = 0
    while i < len(args):
        a = str(args[i])
        if a.startswith("--"):
            v = "on"
            if i + 1 < len(args) and not str(args[i + 1]).startswith("--"):
                v = str(args[i + 1]); i += 1
            out[a] = v
        i += 1
    return out


def audit_rows() -> dict[str, dict]:
    """node key -> {verdict, docs, change} from the newest audit's first table (| node | how | docs | verdict | change |)."""
    files = sorted((ROOT / "docs").glob("NODE_USAGE_AUDIT_*.md"))
    if not files:
        return {}
    rows = {}
    for ln in files[-1].read_text(encoding="utf-8").splitlines():
        c = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(c) >= 5 and not set(c[0]) <= set("-: ") and c[0].lower() not in ("node", ""):
            label = re.sub(r"[`*]", "", c[0]).strip()
            key = label.split()[0].split("/")[0].strip(":").lower()
            part = label[len(label.split()[0]):].strip(" :()") or ""       # "stack: drizzle" -> drizzle; "pcc (LP, dual-band)"
            clean = lambda t: re.sub(r"\*\*", "", t).strip()
            tag = (part + ": ") if part else ""
            r = rows.setdefault(key, {"verdict": "", "docs": "", "change": "", "file": files[-1].name})
            for k_, v_ in (("verdict", clean(c[3])), ("docs", clean(c[2])), ("change", clean(c[4]))):
                r[k_] = (r[k_] + " · " if r[k_] else "") + tag + v_
    return rows


def main() -> int:
    docs = json.loads((ROOT / "data" / "node_docs.json").read_text(encoding="utf-8"))
    defects = json.loads((ROOT / "data" / "defect_causes.json").read_text(encoding="utf-8"))
    by_node: dict[str, list[str]] = {}
    for e in defects:
        for k in e.get("nodes", []):
            by_node.setdefault(k, []).append(e["id"])
    cls_args = {c: argmap(list(P.PROTECTED_PRESET_ARGS.get(c, [])) + list(P.PLAN_ARGS.get(c, []))) for c in CLASSES}
    per_target = {t: argmap(list(a)) for t, a in getattr(P, "PER_TARGET_ARGS", {}).items()}
    counts = {c: sum(1 for t in P.TARGETS.values() if t.preset == c) for c in CLASSES}
    audit = audit_rows()
    nodes = []
    for i, (key, d) in enumerate(docs.items(), 1):
        rn = R.NODES.get(key, {})
        flags = {f for f in rn.get("flags", []) if str(f).startswith("--")}
        for m in d.get("manual", []):
            flags |= set(re.findall(r"--[a-z0-9][a-z0-9-]*", str(m.get("flag", ""))))
        per_class = {}
        for c in CLASSES:
            hit = [f"{f} {cls_args[c][f]}".replace(" on", "") for f in sorted(flags) if f in cls_args[c]]
            per_class[c] = hit
        over = [{"target": P.TARGETS[t].obj_name if t in P.TARGETS else t,
                 "args": " ".join(f"{f} {a[f]}".replace(" on", "") for f in sorted(flags) if f in a)}
                for t, a in per_target.items() if any(f in a for f in flags)]
        nodes.append({
            "n": i, "key": key, "name": d.get("name", key), "candidate": bool(d.get("candidate")),
            "cat": rn.get("cat", ""), "where": rn.get("where", ""), "file": rn.get("file", ""),
            "purpose": d.get("purpose", ""), "adaptive": d.get("adaptive", ""), "manual": d.get("manual", []),
            "switch_to_manual_when": d.get("switch_to_manual_when", ""), "worries": d.get("worries", []),
            "fixes": rn.get("fixes", []), "facts": rn.get("facts", []), "sources": d.get("sources", []),
            "how_it_works": d.get("how_it_works", ""), "verified": d.get("verified", []),
            "defects": by_node.get(key, []),
            "flags": sorted(flags), "per_class": per_class, "per_target": over, "audit": audit.get(key),
        })
    out = {"generated": time.strftime("%Y-%m-%d %H:%M"), "classes": list(CLASSES), "class_targets": counts,
           "note": "Per class = what production passes to the node (class preset, then the plan; the plan wins). "
                   "Empty = the node's own default. Dual-band (LP filter) renders are a separate route "
                   "(experiments/m31_colour/dualband_apply.py), shown under the dual_band node.",
           "defects": defects,
           "nodes": nodes}
    dst = ROOT / "data" / "node_manual.json"
    dst.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"{dst.relative_to(ROOT)}: {len(nodes)} nodes, audit rows {len(audit)}, classes {counts}, "
          f"defects {len(defects)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
