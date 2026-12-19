"""Locked ASIP versions: each version's node graph frozen, fingerprinted, and tabulated.

Owner 2026-12-10: "Might as well tabulate and lock pipeline topographies."

    python tools/pipeline_lock.py lock 2.0.0 --commit 0407465 [--key builtin]   freeze a graph from git (or the live file)
    python tools/pipeline_lock.py lock 3.0.0 --topology --key "ASIP — experimental (Claude)"   freeze the TOPOLOGY now
    python tools/pipeline_lock.py verify                                          every lock still matches its fingerprint
    python tools/pipeline_lock.py table                                           write docs/ASIP_VERSIONS.md

A lock is an entry in data/user_pipelines.json named "ASIP <version> (locked)" with system: true, which the editor
already shows view-only (web/pipeline_nodes.js SYSTEM/LOCKED), so it can be picked in Pipelines and in Condition's
dropdown but never edited. It freezes the TOPOLOGY and the node settings; the code that runs them is the git commit
recorded beside it (exact pixels need that checkout). data/pipeline_versions.json is the index. 1.0.0 predates the
node graph: it is a code commit only and has no graph to lock.

Owner 2026-12-10: "We only lock an ASIP version after calibrating the topography through a full album rerender and
tuning out anomalies." So `lock` refuses without both pieces of evidence (--rerender, --tuned), and records them.

Owner 2026-12-11: "We lock in the topography and then tune." / 2026-12-13: "Let's lock ASIP 3 topology now. Just like
ASIP 2 lock ASIP 3 we will not change it now." `lock --topology` is that first step: the view-only entry is made the
same way, the index records stage "topology", and `verify` then also holds the SOURCE pipeline (where the settings
keep tuning) to the locked topology -- the same nodes and the same pipes; settings, on/off and where things sit on
screen may change. The full lock (settings too, with the evidence above) replaces it with --force when tuning ends.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import jsonfile  # noqa: E402
import pipeline_test as PT  # noqa: E402

PIPES = ROOT / "data" / "user_pipelines.json"
INDEX = ROOT / "data" / "pipeline_versions.json"
TABLE = ROOT / "docs" / "ASIP_VERSIONS.md"
CLASSES = ("galaxy", "nebula", "cluster")
DEV = "ASIP — experimental (Claude)"           # the version in development (4.0.0-dev since 3.0.0 locked 2026-12-13)


def fingerprint(graph: dict) -> str:
    """sha256 of the graph's nodes and links (layout and boxes are only where things sit on screen)."""
    core = {"nodes": graph.get("nodes") or [], "links": graph.get("links") or []}
    return hashlib.sha256(json.dumps(core, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def topology(graph: dict) -> dict:
    """The graph's topology: which nodes, and which pipes join them (with the pipe's label, which picks the ports)."""
    return {"nodes": sorted(n["id"] for n in graph.get("nodes") or []),
            "links": sorted([str(x) for x in l[:3]] for l in graph.get("links") or [])}


def topology_fingerprint(graph: dict) -> str:
    return hashlib.sha256(json.dumps(topology(graph), ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def lock_name(v: str) -> str:
    return f"ASIP {v} (locked)"


def index() -> dict:
    return json.loads(INDEX.read_text(encoding="utf-8")) if INDEX.exists() else {"versions": {}}


def cmd_lock(a) -> int:
    if a.commit:
        src = json.loads(subprocess.run(["git", "show", f"{a.commit}:data/user_pipelines.json"], cwd=ROOT,
                                        capture_output=True, text=True, encoding="utf-8", check=True).stdout)
        commit = subprocess.run(["git", "rev-parse", "--short", a.commit], cwd=ROOT, capture_output=True, text=True,
                                check=True).stdout.strip()
    else:
        src = json.loads(PIPES.read_text(encoding="utf-8"))
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                check=True).stdout.strip() + "+working-tree"
    if not a.topology and not (a.rerender.strip() and a.tuned.strip()):
        print("refused: a version is locked only after a FULL album re-render with it and its anomalies tuned out "
              "(owner 2026-12-10). Give --rerender <where the full re-render is recorded> and --tuned <the review>.")
        return 1
    entry = src[a.key]
    graph = json.loads(json.dumps(entry["graph"]))
    fp, name = fingerprint(graph), lock_name(a.version)
    idx = index()
    if a.version in idx["versions"] and not a.force:
        print(f"{a.version} is already locked ({idx['versions'][a.version]['fingerprint'][:12]}); --force to replace")
        return 1
    rec = {"version": a.version, "source": a.key, "source_name": entry.get("name") or a.key, "commit": commit,
           "locked": time.strftime("%Y-%m-%d"), "fingerprint": fp, "nodes": len(graph.get("nodes") or []),
           "links": len(graph.get("links") or []), "album_rerender": a.rerender, "anomalies_tuned": a.tuned,
           "topology_fingerprint": topology_fingerprint(graph), "why": a.why or None}
    if a.topology:
        rec.update(stage="topology", album_rerender=a.rerender or None, anomalies_tuned=a.tuned or None,
                   tuning=(f"node settings still tune in \"{entry.get('name') or a.key}\"; the full lock (settings) "
                           f"follows the album re-render and its review (owner 2026-12-10)"))

    def put(d):
        d[name] = {"name": name, "author": a.author, "system": True, "locked": rec, "use_for": [], "graph": graph,
                   "based_on": entry.get("name") or a.key}
    jsonfile.edit(str(PIPES), put)
    idx["versions"][a.version] = {**rec, "pipeline": name}
    INDEX.write_text(json.dumps(idx, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"locked {name}{' (topology)' if a.topology else ''}: {rec['nodes']} nodes, {rec['links']} links, "
          f"{fp[:12]} from {commit}")
    return 0


def cmd_verify(_a) -> int:
    allp, bad = json.loads(PIPES.read_text(encoding="utf-8")), []
    for v, rec in index()["versions"].items():
        if not rec.get("pipeline"):
            continue                                            # a code-only version (1.0.0)
        e = allp.get(rec["pipeline"])
        if not e:
            bad.append(f"{v}: {rec['pipeline']} is missing from data/user_pipelines.json")
        elif not e.get("system"):
            bad.append(f"{v}: lost its system (view-only) flag")
        elif fingerprint(e["graph"]) != rec["fingerprint"]:
            bad.append(f"{v}: graph changed since it was locked")
        if rec.get("stage") == "topology":                      # the source still tunes: its nodes and pipes may not move
            s = allp.get(rec.get("source"))
            if not s:
                bad.append(f"{v}: its source pipeline {rec.get('source')!r} is missing")
            elif topology_fingerprint(s["graph"]) != rec["topology_fingerprint"]:
                lt, st = topology((allp.get(rec["pipeline"]) or {}).get("graph") or {}), topology(s["graph"])
                dn = sorted(set(st["nodes"]) ^ set(lt["nodes"]))
                dl = [l for l in st["links"] if l not in lt["links"]] + [l for l in lt["links"] if l not in st["links"]]
                bad.append(f"{v}: TOPOLOGY LOCKED but {rec['source']!r} changed it -- nodes {dn[:6]} pipes {dl[:6]}")
    print("\n".join(bad) or f"locks: {sum(1 for r in index()['versions'].values() if r.get('pipeline'))} verified")
    return 1 if bad else 0


def _on(graph: dict, cls: str) -> list[str]:
    byid = {n["id"]: n for n in graph.get("nodes") or []}
    return [i for i in PT.branch_ids(graph, cls) if byid.get(i, {}).get("status") != "off"]


def cmd_table(_a) -> int:
    allp, idx = json.loads(PIPES.read_text(encoding="utf-8")), index()
    cols = []                                                   # (label, graph)
    for v, rec in sorted(idx["versions"].items(), key=lambda kv: [int(x) for x in kv[0].split(".")]):
        if rec.get("pipeline") and rec["pipeline"] in allp:
            cols.append((v, allp[rec["pipeline"]]["graph"]))
    tuning = next((v for v, r in idx["versions"].items() if r.get("stage") == "topology" and r.get("source") == DEV), None)
    fulls = [int(v.split(".")[0]) for v, r in idx["versions"].items() if r.get("pipeline") and r.get("stage") != "topology"]
    dev_lab = f"{tuning} tuning" if tuning else f"{max(fulls, default=2) + 1}.0.0-dev"     # 3.0.0 locked -> 4.0.0-dev
    if DEV in allp:
        cols.append((dev_lab, allp[DEV]["graph"]))
    out = ["# ASIP versions — locked pipeline topographies", "",
           "Generated by `python tools/pipeline_lock.py table`; `verify` checks every lock's fingerprint. A locked "
           "version is a view-only pipeline in Pipelines (\"ASIP <v> (locked)\"); its code is the commit listed.", "",
           "| Version | Pipeline | Locked | Code commit | Nodes | Links | Fingerprint |", "|---|---|---|---|---|---|---|"]
    for v, rec in sorted(idx["versions"].items(), key=lambda kv: [int(x) for x in kv[0].split(".")]):
        out.append(f"| {v} | {rec.get('pipeline') or '— (no node graph)'} | {rec.get('locked', '')} | {rec.get('commit', '')} "
                   f"| {rec.get('nodes', '—')} | {rec.get('links', '—')} | {(rec.get('fingerprint') or '—')[:12]} |")
        if rec.get("stage") == "topology":
            out.append(f"|  | topology only: {rec.get('tuning', '')} |  |  |  |  |  |")
        if rec.get("note"):
            out.append(f"|  | {rec['note']} |  |  |  |  |  |")
    if DEV in allp:
        g = allp[DEV]["graph"]
        state = (f"topology locked {idx['versions'][tuning]['locked']}; settings tuning" if tuning else "not locked")
        out.append(f"| {dev_lab} | {DEV} | {state} | working tree | {len(g['nodes'])} | {len(g['links'])} | {fingerprint(g)[:12]} |")
    if idx.get("highlights"):
        out += ["", "## What each version brings", ""]
        for v, items in idx["highlights"].items():
            out += [f"**{v}**", ""] + [f"- {x}" for x in items] + [""]
    for cls in CLASSES:
        ons = [(lab, _on(g, cls)) for lab, g in cols]
        titles = {}
        for _lab, g in cols:
            for n in g.get("nodes") or []:
                titles.setdefault(n["id"].split("@")[0], n.get("title") or n["id"].split("@")[0])
        order = []
        for _lab, ids in ons:
            for i in ids:
                b = i.split("@")[0]
                if b not in order:
                    order.append(b)
        out += ["", f"## {cls.capitalize()}: nodes that run, in pipe order", "",
                "| Node | " + " | ".join(lab for lab, _ in ons) + " |", "|---|" + "---|" * len(ons)]
        for b in order:
            out.append(f"| {titles.get(b, b)} | " + " | ".join("✓" if any(i.split('@')[0] == b for i in ids) else "·"
                                                             for _lab, ids in ons) + " |")
        out.append("| **count** | " + " | ".join(f"**{len(ids)}**" for _lab, ids in ons) + " |")
    TABLE.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"wrote {TABLE.relative_to(ROOT)} ({len(cols)} graphs x {len(CLASSES)} classes)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("lock")
    p.add_argument("version")
    p.add_argument("--commit", default="", help="take the graph from this git commit (default: the live file)")
    p.add_argument("--key", default="builtin", help="which pipeline in data/user_pipelines.json")
    p.add_argument("--force", action="store_true")
    p.add_argument("--rerender", default="", help="evidence: the full album re-render made with this version")
    p.add_argument("--tuned", default="", help="evidence: the review that tuned its anomalies out")
    p.add_argument("--topology", action="store_true", help="lock the topology now; settings keep tuning in the source")
    p.add_argument("--why", default="", help="the owner's words for this lock")
    p.add_argument("--author", default="Nathan Fikes",
                   help='"made by" (owner 2026-12-13: "ASIP 2 and ASIP 3 should have the name Nathan Fikes as the made by.")')
    sub.add_parser("verify")
    sub.add_parser("table")
    a = ap.parse_args()
    return {"lock": cmd_lock, "verify": cmd_verify, "table": cmd_table}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
