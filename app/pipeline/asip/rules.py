"""Conformance rules -- 'nodes made in the app function exactly as designed' (owner 2026-12-13).

Each rule is a function (graph, ctx) -> [Finding]. A rule reads the graph, the node interfaces (asip.spec) and the code,
and changes nothing. Severity: error = the graph cannot run as drawn; warn = what runs differs from what is drawn;
info = worth knowing. The rule ids are stable so a later phase can turn a warn into a gate.

    G  graph        the drawn graph is well-formed against the node interfaces
    P  parameters   every setting belongs to exactly one node and has one source
    C  coupling     a node talks to another only through a drawn pipe
    T  trace        what the run record says is what happened
"""
from __future__ import annotations

import ast
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from . import ROOT
from .graph import Graph
from .spec import catalogue, _paths
from .types import Port, compatible

RGP = ROOT / "pipeline/presets/run_galaxy_protected.py"
RULES: list[tuple[str, str, str, object]] = []          # (id, title, why, fn)


@dataclass
class Finding:
    rule: str
    severity: str
    node: str
    where: str
    message: str


def rule(rid: str, title: str, why: str):
    def deco(fn):
        RULES.append((rid, title, why, fn))
        return fn
    return deco


def _args(lst) -> dict[str, list[str]]:
    """['--a', '1', '--b', '--c', 'x', 'y'] -> {'--a': ['1'], '--b': [], '--c': ['x', 'y']}"""
    out, cur = {}, None
    for tok in lst or []:
        tok = str(tok)
        if tok.startswith("--"):
            cur = tok
            out[cur] = []
        elif cur is not None:
            out[cur].append(tok)
    return out


def _rel(p: Path) -> str:
    try:
        return str(p.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(p)


def _node_modules() -> list[Path]:
    files = set()
    for spec in catalogue().values():
        files.update(f for f in spec.files if f.suffix == ".py")
    files.update(p for p in (ROOT / "pipeline").glob("*.py"))
    files.update(p for p in (ROOT / "pipeline/presets").glob("*.py"))
    return sorted(files)


# ───────────────────────────── G: the graph ─────────────────────────────

LABEL_TYPE = {"stars": "S", "dust": "D", "HC": "HC", "OC": "OC", "SC": "SC"}


def _pick_out(spec, label: str) -> Port | None:
    if not spec.outputs:
        return None
    t = LABEL_TYPE.get(label)
    if t:
        for p in spec.outputs:
            if p.type == t:
                return p
    return spec.outputs[0]


@rule("G1", "Pipe types match", "a pipe must carry what the receiving node takes (linear into linear, stars into the "
      "star nodes); a mismatch means the code converts silently, or the graph is drawn wrong")
def g1_types(g: Graph, ctx: dict) -> list[Finding]:
    cat, out = catalogue(), []
    for a, b, label in g.links:
        na, nb = g.nodes.get(a), g.nodes.get(b)
        if not na or not nb or na.base not in cat or nb.base not in cat:
            continue
        src, ins = _pick_out(cat[na.base], label), cat[nb.base].inputs
        if src is None or not ins:
            continue
        if len({p.type for p in cat[na.base].outputs}) > 1 and not label:
            out.append(Finding("G1", "warn", b, f"{a} -> {b}",
                               f"unlabelled pipe out of a node with {len(cat[na.base].outputs)} outputs "
                               f"({', '.join(map(str, cat[na.base].outputs))}): which one it carries is not drawn"))
            continue
        oks = [compatible(src, d) for d in ins]
        if not any(ok for ok, _ in oks):
            sev = "error" if na.status == "on" and nb.status == "on" else "info"
            out.append(Finding("G1", sev, b, f"{a} -> {b}" + (f" [{label}]" if label else ""),
                               f"carries {src}, takes {' or '.join(str(d) for d in ins)}: {oks[0][1]}"))
    return out


@rule("G2", "Every drawn node has an interface and code", "a node in the graph with no declared interface, or ON with no "
      "implementation file, cannot do what the map shows")
def g2_catalogue(g: Graph, ctx: dict) -> list[Finding]:
    cat, out = catalogue(), []
    for n in g.nodes.values():
        if n.base not in cat:
            out.append(Finding("G2", "warn", n.id, "tools/pipeline_recipe.py NODES", "no declared interface"))
        elif n.status == "on" and not cat[n.base].files and cat[n.base].cat not in ("input", "output"):
            out.append(Finding("G2", "info", n.id, cat[n.base].file_text or "-", "ON, but its catalogue names no code file"))
    return out


# ───────────────────────────── P: parameters ─────────────────────────────

def _consistent(gv, v: str, tid: str) -> bool:
    """Does the graph's value for this flag already say v for target tid? The graph keeps auto curves as words with the
    pinned targets at the end ('frame-filling 1.0; else 1.8 · pins 891 1.8, 33 0.85, 31 1.0'): read the target's pin."""
    if str(gv) == v:
        return True
    try:
        return float(gv) == float(v)
    except (TypeError, ValueError):
        pass
    s, tnum = str(gv), re.sub(r"\D", "", tid)
    m = re.search(r"pins?\s+(.*)", s)
    if m and tnum:
        for keys, val in re.findall(r"([\d/]+)\s+([-\d.]+)", m.group(1)):
            if tnum in keys.split("/"):
                try:
                    return float(val) == float(v)
                except ValueError:
                    return val == v
    return False


@rule("P1", "The graph has the final say", "a node's setting drawn in the graph must be what runs; per-target and plan "
      "argument lists applied AFTER the graph override it invisibly")
def p1_graph_final(g: Graph, ctx: dict) -> list[Finding]:
    _paths()
    import pipelines as P
    owners, out = g.flag_owners(), []
    targets = [ctx["target"]] if ctx.get("target") else sorted(P.PER_TARGET_ARGS)
    for t in targets:
        tg = P.TARGETS.get(t)
        fam = tg.preset if tg else "galaxy"
        for src_name, lst in ((f"per-target {t}", P.PER_TARGET_ARGS.get(t, [])), (f"plan {fam}", P.PLAN_ARGS.get(fam, []))):
            for flag, vals in _args(lst).items():
                for nid, gv in owners.get(flag, []):
                    node = g.nodes[nid]
                    if node.branch not in ("", fam):
                        continue
                    v = " ".join(vals) if vals else "on"
                    if not _consistent(gv, v, t) and not (vals == [] and gv in (1, True, "1", "on")):
                        out.append(Finding("P1", "warn", nid, f"pipelines.py {src_name.split()[0].upper()}_ARGS",
                                           f"{src_name}: {flag} {v} overrides the graph's {gv!r}"))
    return out


@rule("P2", "Settings come from the graph, not the environment", "a node that reads an environment variable behaves "
      "differently on another machine or in another process, and the map cannot show it")
def p2_env(g: Graph, ctx: dict) -> list[Finding]:
    out = []
    for f in _node_modules():
        try:
            tree = ast.parse(f.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                fn = node.func
                is_get = (isinstance(fn, ast.Attribute) and fn.attr == "getenv") or (
                    isinstance(fn, ast.Attribute) and fn.attr == "get" and isinstance(fn.value, ast.Attribute)
                    and fn.value.attr == "environ")
                if is_get and node.args and isinstance(node.args[0], ast.Constant):
                    names.add(str(node.args[0].value))
            elif isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) and node.value.attr == "environ":
                if isinstance(node.slice, ast.Constant):
                    names.add(str(node.slice.value))
        names = {n for n in names if not n.startswith(("WL_", "PYTHON", "PATH", "TEMP", "TMP", "USERPROFILE", "APPDATA",
                                                        "LOCALAPPDATA", "HOME"))}
        if names:
            out.append(Finding("P2", "warn", "-", _rel(f), "reads " + ", ".join(sorted(names))))
    return out


@rule("P3", "Every setting belongs to exactly one node", "a renderer flag no node lists changes pixels outside the "
      "graph (a step with no node); a flag two nodes list has two owners")
def p3_owners(g: Graph, ctx: dict) -> list[Finding]:
    _paths()
    import pipelines as P
    cat, out = catalogue(), []
    owned: dict[str, list[str]] = {}
    for base, s in cat.items():
        for fl in s.flags:
            owned.setdefault(fl, []).append(base)
    used: dict[str, set[str]] = {}
    for name, d in (("class", P.PROTECTED_PRESET_ARGS), ("plan", P.PLAN_ARGS), ("per-target", P.PER_TARGET_ARGS)):
        for key, lst in d.items():
            for fl in _args(lst):
                used.setdefault(fl, set()).add(f"{name} {key}")
    for fl, where in sorted(used.items()):
        if fl not in owned:
            out.append(Finding("P3", "warn", "-", "; ".join(sorted(where))[:120], f"{fl}: set, but no node owns it"))
    for fl, bases in sorted(owned.items()):
        if len(bases) > 1:
            out.append(Finding("P3", "info", ", ".join(bases), "tools/pipeline_recipe.py NODES", f"{fl}: listed by {len(bases)} nodes"))
    return out


@rule("P4", "Pins follow the pipeline", "data/node_settings.json is keyed by node name only, so a pin made for one "
      "pipeline also changes every other, the locked versions included")
def p4_global_pins(g: Graph, ctx: dict) -> list[Finding]:
    p = ROOT / "data/node_settings.json"
    pins = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    locked = [n for n in Graph.names() if "locked" in n.lower()]
    out = []
    for base, kv in pins.items():
        for ln in locked:
            lg = Graph.load(ln)
            if any(n.base == base for n in lg.nodes.values()):
                out.append(Finding("P4", "warn", base, "data/node_settings.json",
                                   f"pin {json.dumps(kv)} also applies to the locked '{ln}'"))
    return out


# ───────────────────────────── C: coupling ─────────────────────────────

@rule("C1", "Production code does not depend on experiments/", "a node whose code lives in experiments/ can change "
      "when an experiment changes; the pipeline must own its code")
def c1_experiments(g: Graph, ctx: dict) -> list[Finding]:
    out = []
    pat = re.compile(r"""["']experiments["']|["']experiments/|/\s*["']experiments["']""")
    for f in _node_modules():
        if "asip" in f.parts:
            continue
        hits = [i + 1 for i, ln in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines())
                if pat.search(ln) and not ln.lstrip().startswith("#")]
        if hits:
            out.append(Finding("C1", "warn", "-", f"{_rel(f)}:{hits[0]}", f"reaches into experiments/ ({len(hits)} line(s))"))
    return out


@rule("C2", "Nodes meet only through pipes", "calling another node module's private (_underscore) function couples two "
      "nodes outside the graph: a change in one silently changes the other")
def c2_private(g: Graph, ctx: dict) -> list[Finding]:
    mods = {p.stem for p in (ROOT / "pipeline").glob("*.py")} | {p.stem for p in (ROOT / "pipeline/presets").glob("*.py")}
    out = []
    for f in _node_modules():
        txt = f.read_text(encoding="utf-8", errors="replace")
        alias = {}
        for m in re.finditer(r"^\s*import\s+(\w+)(?:\s+as\s+(\w+))?", txt, re.M):
            if m.group(1) in mods and m.group(1) != f.stem:
                alias[m.group(2) or m.group(1)] = m.group(1)
        used = {}
        for a, mod in alias.items():
            for m in re.finditer(rf"\b{re.escape(a)}\.(_[a-z]\w*)\(", txt):
                used.setdefault(mod, set()).add(m.group(1))
        for mod, fns in sorted(used.items()):
            out.append(Finding("C2", "warn", "-", _rel(f), f"calls {mod}'s private {', '.join(sorted(fns))}"))
    return out


# ───────────────────────────── T: the trace ─────────────────────────────

def _stamps(txt: str):
    for m in re.finditer(r'NT\.stamp_if\(\s*"(\w+)"\s*,\s*("(?:ran|skipped)"|"ran"\s+if[^,]+else\s+"skipped")\s*,?\s*([fr]?"[^"]*")?',
                         txt, re.S):
        yield m.group(1), txt.count("\n", 0, m.start()) + 1, m.group(2), (m.group(3) or "")


@rule("T1", "A node is stamped after its work", "the run record must be evidence: a 'ran' written before the code runs "
      "(from the flags) says nothing about what happened")
def t1_stamp_order(g: Graph, ctx: dict) -> list[Finding]:
    txt = RGP.read_text(encoding="utf-8")
    m = re.search(r'PRESETS\s*/\s*"uniform_noise\.py"', txt)
    if not m:
        return []
    line_u = txt.count("\n", 0, m.start()) + 1
    cat, out = catalogue(), []
    for node, line, _, _ in _stamps(txt):
        spec = cat.get(node)
        if spec and any(f.name == "uniform_noise.py" for f in spec.files) and line < line_u:
            out.append(Finding("T1", "warn", node, f"{_rel(RGP)}:{line}",
                               f"stamped before uniform_noise.py runs (line {line_u}): its status is the flag, not the result"))
    return out


@rule("T2", "No ghost nodes", "a node drawn ON whose code is a stamp only shows the owner a step that does nothing")
def t2_ghosts(g: Graph, ctx: dict) -> list[Finding]:
    txt, out = RGP.read_text(encoding="utf-8"), []
    on = {n.base for n in g.nodes.values() if n.status == "on"}
    for node, line, _, msg in _stamps(txt):
        if "no implementation" in msg and node in on:
            out.append(Finding("T2", "warn", node, f"{_rel(RGP)}:{line}", f"drawn ON, code is a stamp: {msg.strip('fr')[:90]}"))
    return out


@rule("T3", "The code stamps only drawn nodes", "a stamp for a node the graph does not draw is work (or a pass-through) "
      "the map cannot show; a drawn node the code never stamps cannot be traced")
def t3_undrawn(g: Graph, ctx: dict) -> list[Finding]:
    txt, out = RGP.read_text(encoding="utf-8"), []
    drawn = {n.base for n in g.nodes.values()}
    seen = set()
    for node, line, state, msg in _stamps(txt):
        if node not in drawn and node not in seen:
            seen.add(node)
            out.append(Finding("T3", "info", node, f"{_rel(RGP)}:{line}", f"stamped ({state.strip('\"')}) but not in this graph"))
    return out


def run(pipeline: str | None = None, target: str | None = None, only: list[str] | None = None) -> dict:
    from . import EXPERIMENTAL
    g = Graph.load(pipeline or EXPERIMENTAL)
    ctx = {"target": target}
    res = []
    for rid, title, why, fn in RULES:
        if only and rid not in only:
            continue
        try:
            fs = fn(g, ctx)
        except Exception as e:                    # noqa: BLE001 -- one broken rule must not hide the others
            fs = [Finding(rid, "error", "-", "asip.rules", f"rule failed: {type(e).__name__}: {e}")]
        res.append({"id": rid, "title": title, "why": why, "findings": [asdict(f) for f in fs]})
    return {"pipeline": g.name, "target": target, "rules": res,
            "counts": {s: sum(1 for r in res for f in r["findings"] if f["severity"] == s) for s in ("error", "warn", "info")}}
