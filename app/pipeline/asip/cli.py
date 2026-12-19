"""python tools/asip.py check | nodes | node <base>"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="asip", description="ASIP node interfaces and conformance rules (read-only)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="run every rule against a pipeline graph and the code")
    c.add_argument("--pipeline", default=None, help="pipeline name in data/user_pipelines.json (default: ASIP experimental)")
    c.add_argument("--target", default=None, help="limit the per-target rule to one target id (m31)")
    c.add_argument("--rule", action="append", default=None, help="only these rule ids (G1, P1, ...)")
    c.add_argument("--all", action="store_true", help="print every finding (default: 8 per rule)")
    c.add_argument("--json", type=Path, default=None)
    sub.add_parser("nodes", help="list the node interfaces")
    n = sub.add_parser("node", help="one node's interface: inputs, outputs, parameters, code")
    n.add_argument("base")
    a = ap.parse_args(argv)

    from .spec import catalogue
    if a.cmd == "nodes":
        for base, s in sorted(catalogue().items()):
            print(f"{base:24s} {', '.join(map(str, s.inputs)) or '-':34s} -> {', '.join(map(str, s.outputs)) or '-':30s} "
                  f"{len(s.flags)} flag(s), {sum(p.source == 'pin' for p in s.params)} pin(s)")
        return 0
    if a.cmd == "node":
        s = catalogue().get(a.base)
        if not s:
            print(f"no node '{a.base}'")
            return 1
        print(f"{s.base} -- {s.title} ({s.cat})")
        print(f"  takes : {', '.join(map(str, s.inputs)) or '-'}")
        print(f"  gives : {', '.join(map(str, s.outputs)) or '-'}")
        from .rules import _rel
        print(f"  code  : {', '.join(_rel(f) for f in s.files) or s.file_text or '-'}")
        for p in s.params:
            print(f"  param : {p.name} ({p.source})" + (f" {p.choices} default {p.default}" if p.source == "pin" else ""))
        return 0
    from .rules import run
    rep = run(a.pipeline, a.target, a.rule)
    print(f"ASIP conformance -- {rep['pipeline']}" + (f", target {rep['target']}" if rep["target"] else "") +
          f": {rep['counts']['error']} error(s), {rep['counts']['warn']} warning(s), {rep['counts']['info']} note(s)")
    for r in rep["rules"]:
        fs = r["findings"]
        print(f"\n{r['id']}  {r['title']}  -- {len(fs)} finding(s)")
        for f in (fs if a.all else fs[:8]):
            print(f"    [{f['severity']}] {f['node']}  {f['where']}: {f['message']}")
        if not a.all and len(fs) > 8:
            print(f"    ... {len(fs) - 8} more (--all)")
    if a.json:
        a.json.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return 1 if rep["counts"]["error"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
