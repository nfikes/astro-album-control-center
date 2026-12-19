#!/usr/bin/env python3
"""Test a pipeline from the Pipeline Development editor on a small collection of FITS (owner 2026-11-29:
"allowing them to test on a test collection of fit files to get a preview image").

    python tools/pipeline_test.py --list                       # the test sets (JSON)
    python tools/pipeline_test.py --compile NAME --family galaxy   # the flags a pipeline turns into
    python tools/pipeline_test.py --job DIR --pipeline NAME --family galaxy --target ic1712

A test finishes the test set's own stacked master (siril/<id>/output/<id>_master.fits) with the
pipeline's settings, at 1x: background extraction, then pipeline/presets/run_galaxy_protected.py with
the class's base knobs and the flags of every stage that is ON in the pipeline. Flags the finishing
script does not have (stack-time settings, notes) are listed as skipped, never passed. NAME "builtin"
compiles the album's own recipe -- the check that a copy of it gives the album's own flags.
Status goes to DIR/status.json, the picture to data/pipeline_tests/<job>.jpg.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
import node_trace as NT
DRIVER = ROOT / "pipeline" / "presets" / "run_galaxy_protected.py"
OUT = ROOT / "data" / "pipeline_tests"

# ── fork curve parameters ──────────────────────────────────────────────────
# A pipeline param can carry its curve instead of a fixed value:
#     ["--graxpert-denoise", "curve depth: ... pins ...", "fork:graxpert_denoise"]
# The editor shows the value column as written; this evaluator turns the key
# into the same CLI token(s) fork.to_args() produces for the target being run.
# It is fed by experiments/galaxy_fork/sensors.py + fork.fork_numbers(), so the
# pipeline runs the fork's own measured curves, not a copy of their numbers.
_FORK_DIR = ROOT / "experiments" / "galaxy_fork"
_FORK_CACHE: dict[tuple[str, str], dict] = {}
_CURRENT = {"target": "", "family": ""}


def set_target(target: str = "", family: str = "") -> None:
    """The target this process is rendering, for fork curve params. The app's
    run_pipeline.py sets it before Condition; a production CLI is recognised
    from argv as a fallback."""
    _CURRENT["target"] = str(target or "")
    _CURRENT["family"] = str(family or "")


def _known_targets() -> set[str]:
    try:
        import pipelines as P
        return set(P.TARGETS)
    except Exception:                                          # noqa: BLE001
        return set()


def current_target(family: str | None = None) -> str:
    if _CURRENT["target"]:
        return _CURRENT["target"]
    known = _known_targets()
    for x in reversed(sys.argv):
        x = str(x)
        if x in known:
            return x
        if "_" in x and x.rsplit("_", 1)[-1] in known:          # --job 20261209_120000_ngc6946
            return x.rsplit("_", 1)[-1]
    return ""


def _fork_numbers(target: str, family: str) -> dict:
    """fork.fork_numbers(sensors.runtime_sensors(target)), cached per target."""
    tid = target or current_target(family)
    if not tid or (family and family != "galaxy"):
        return {}
    key = (tid, family)
    if key in _FORK_CACHE:
        return _FORK_CACHE[key]
    nums: dict = {}
    try:
        if str(_FORK_DIR) not in sys.path:
            sys.path.insert(0, str(_FORK_DIR))
        import fork as FK
        import sensors as FS
        nums = FK.fork_numbers(FS.runtime_sensors(tid))
    except Exception as e:                                     # noqa: BLE001 -- a broken curve must not run a render
        print(f"  fork curves for {tid}: unreadable ({type(e).__name__}: {e}); the class values stand", flush=True)
    _FORK_CACHE[key] = nums
    return nums


def curve_tokens(flag: str, kind: str, target: str = "", family: str = "") -> list[str] | None:
    """The CLI tokens for a fork param, or None when `kind` is not a fork curve.
    [] means the curve says OFF (the flag is removed)."""
    if not str(kind).startswith("fork:"):
        return None
    key = str(kind).split(":", 1)[1]
    nums = _fork_numbers(target or current_target(family), family)
    if not nums:
        return None                     # no target / unreadable curves: leave the class values alone
    if key not in nums:
        return []
    v = nums[key]
    if flag == "--sat-map":
        return [flag, *[str(x) for x in v]] if v else []
    if flag in ("--psf-match", "--star-colour-layer"):
        return [flag] if v else []
    if v is None:
        return []
    fmt = {
        "--graxpert-denoise": lambda x: f"{float(x):.2f}",
        "--colour-preserve": lambda x: f"{float(x):.2f}",
        "--blue-gain": lambda x: f"{float(x):.2f}",
        "--star-wing-cap": lambda x: f"{float(x):.2f}",
        "--core-hdr-min-off": lambda x: f"{float(x):.2f}",
        "--star-chroma-max": lambda x: f"{float(x):.1f}",
        "--dsnd-final": lambda x: f"{float(x):.1f}",
        "--disk-core": lambda x: f"{float(x):.3f}" if float(x) > 0 else "0",
        "--saturation": lambda x: f"{float(x):g}",
        "--colour-above-sky": lambda x: f"{float(x):g}",
        "--haze-relief": lambda x: f"{float(x):g}",
        "--pre-stretch-condition": lambda x: f"{float(x):g}",
        "--star-colour-scale": lambda x: f"{float(x):g}",
    }.get(flag)
    return [flag, fmt(v) if fmt else str(v)]


def driver_flags() -> set[str]:
    return set(re.findall(r'add_argument\(\s*"(--[a-z0-9-]+)"', DRIVER.read_text(encoding="utf-8")))


def family_nodes(name: str, family: str, chain: list[str] | None = None) -> list[dict]:
    """The stages a test runs. A one-graph pipeline (owner 2026-11-29: Subs -> Plate solve ->
    Category -> branches) gives the CHAIN the editor routed the test target down, in order."""
    if name == "builtin":
        rec = json.loads((ROOT / "data" / "pipeline_recipe.json").read_text(encoding="utf-8"))
        F = rec["families"][family]
        return (F.get("plan") or F)["nodes"]
    allp = json.loads((ROOT / "data" / "user_pipelines.json").read_text(encoding="utf-8"))
    P = allp[name]
    if "graph" in P:
        if not chain:
            raise SystemExit("a one-graph pipeline needs the routed chain (--chain)")
        byid = {n["id"]: n for n in P["graph"]["nodes"]}
        return [byid[i] for i in chain if i in byid]
    return P["families"][family]["nodes"]


def _groups(xs: list[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    cur = None
    for x in xs:
        if x.startswith("--"):
            cur = x
            out[cur] = [x]
        elif cur:
            out[cur].append(x)
    return out


# Owner 2026-12-07 (the Bare reference): a pipeline runs what its map shows. Two rules shared by the test and Condition:
#  * a map that ends at the Stretch (no StarNet, finisher or final-denoise stage on the path) stops there (--end-at);
#  * a stage removed from the map is OFF -- not left to the finishing script's own default (GraXpert's default is 0.40,
#    so a pipeline without a Denoise node was still denoised).
AFTER_STRETCH = {"starnet", "carpet", "star_limit", "star_dr", "recombine", "tone", "blowout", "starless_sharpen",
                 "handback", "haze_relief", "sat_prep", "saturation", "sharpen", "mscale_nr", "n2n", "minimal",
                 "starcolour", "dual_band"}
OFF_VALUE = {"--graxpert-denoise": "0", "--dsnd-final": "0", "--mscale-nr": "0", "--starless-sharpen": "0",
             "--sharpen": "0", "--sky-colour": "0", "--pre-stretch-condition": "0", "--chroma-value": "0"}


HIDDEN_PRE_STRETCH = {"--clip-repair"}          # class-plan steps before the Stretch that no map node shows


def map_rules(ids: set[str]) -> dict[str, list[str]]:
    """The flags the map's SHAPE implies: ids = the base ids of the stages ON along the class's path."""
    out = {}
    if "stretch" in ids and not (ids & AFTER_STRETCH):
        out["--end-at"] = ["--end-at", "stretch"]
    return out


def curve_noop(flag: str, toks: list[str]) -> bool:
    """A curve that lands on the class preset's own value: leave the flag alone.
    The fork's recorded galaxy renders omit --saturation when it is the
    production 1.80 (the preset already holds it); M 31/M 33 change it and are
    passed explicitly."""
    if flag == "--saturation" and len(toks) == 2:
        try:
            return abs(float(toks[1]) - 1.8) < 1e-9
        except ValueError:
            return False
    return False


def compile_flags(nodes: list[dict], family: str | None = None,
                  target: str = "", pipeline: str = "") -> tuple[list[str], list[str]]:
    """The album's own flags for the class, then the pipeline's changes on top: a stage that is off
    or removed takes its flags out, an edited setting replaces the album's value. So an untouched
    copy of the album's pipeline gives exactly the album's flags. `target` evaluates fork curves.
    `pipeline` (a graph name or scratch JSON path) lets the graph's own wiring decide a setting: Dual-band
    bias wired to the Stack runs in its LINEAR placement, exactly as a render through Condition does."""
    known = driver_flags()
    flags: dict[str, list[str]] = {}
    if family:
        import pipelines as P
        flags = _groups(list(P.PROTECTED_PRESET_ARGS.get(family, [])) + list(P.PLAN_ARGS.get(family, [])))
        mine = {str(n.get("id")).split("@")[0] for n in nodes if n.get("status") != "off"}   # "stack@galaxy" is a stack
        for n in family_nodes("builtin", family):
            if n.get("id") not in mine:                    # removed or switched off in this pipeline
                for p in n.get("params") or []:
                    if p[0] in OFF_VALUE:
                        flags[p[0]] = [p[0], OFF_VALUE[p[0]]]
                    elif not re.search(r"^--(skip-|no-)|-off$", str(p[0])):   # a flag that turns it OFF stays
                        flags.pop(p[0], None)
    skipped = []
    for n in nodes:
        if n.get("status") == "off":
            continue
        for p in n.get("params") or []:
            k, v = p[0], (p[1] if len(p) > 1 else True)
            if not isinstance(k, str) or not k.startswith("--"):
                continue
            if k not in known:
                skipped.append(k)
                continue
            kind = p[2] if len(p) > 2 else ""
            toks = curve_tokens(k, kind, target, family or "")
            if str(kind).startswith("fork:") and toks is None:
                continue
            if toks is not None:                       # a fork curve: its own tokens, [] = off
                if toks and curve_noop(k, toks):
                    continue
                if toks:
                    flags[k] = toks
                else:
                    flags.pop(k, None)
                continue
            if v is False or v is None or v in ("", "—", "off"):
                flags.pop(k, None)
            elif v is True or v == "on":
                flags[k] = [k]
            else:
                flags[k] = [k, str(v)]
    if family:
        flags.update(map_rules({str(n.get("id")).split("@")[0] for n in nodes if n.get("status") != "off"}))
        if "--end-at" in flags:                    # a bare map: nothing the map does not show runs before its end
            for k in HIDDEN_PRE_STRETCH:
                flags.pop(k, None)
    if pipeline:
        try:
            import dualband_taps as DT
            try:
                allp = json.loads((ROOT / "data" / "user_pipelines.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                allp = {}
            ent = load_pipeline(pipeline, allp)
            g = (ent or {}).get("graph") or {}
            if g and DT.placement_of(g, family or "") == "linear":
                flags["--dualband-placement"] = ["--dualband-placement", "linear"]
        except Exception:                          # noqa: BLE001 -- a missing helper keeps the class default
            pass
    return [x for g in flags.values() for x in g], sorted(set(skipped))


# owner 2026-11-29: "when testing there should be a load bar showing which stage the image is in". The
# finishing script prints a marker at each step ([1/6], [1b/6], [8/10] ...) and every recipe stage records
# its own ("where": "chain [1b/6]", "chain [2-3/6]"), so a printed marker names the stage it belongs to.
_NODE_MARK = re.compile(r"\[(\d+)([a-z]?)(?:-(\d+))?(?:/(\d+))?\]")
_LINE_MARK = re.compile(r"^\s*\[(\d+)([a-z]?)(?:/(\d+))?\]")


def stage_of(line: str, nodes: list[dict]) -> dict | None:
    m = _LINE_MARK.match(line)
    if not m:
        return None
    num, sub, tot = int(m.group(1)), m.group(2), m.group(3)
    for n in nodes:
        w = _NODE_MARK.search(str(n.get("where") or ""))
        if not w:
            continue
        a, s, b, t = int(w.group(1)), w.group(2), w.group(3), w.group(4)
        if s == sub and a <= num <= int(b or a) and (t is None or tot is None or t == tot):
            return n
    return None


def test_sets() -> list[dict]:
    import pipelines as P
    out = []
    for tid, t in P.TARGETS.items():
        m = ROOT / "siril" / tid / "output" / f"{tid}_master.fits"
        subs = ROOT / "siril" / tid / "subs"
        n = sum(1 for _ in subs.glob("*.fit*")) if subs.is_dir() else 0
        if m.exists() and 5 <= n <= 60:
            out.append({"id": tid, "name": t.obj_name, "subs": n, "class": t.preset})
    out.sort(key=lambda s: (s["class"], s["subs"]))
    return out


def run(job: Path, name: str, family: str, tid: str, chain: list[str] | None = None, master: Path | None = None) -> None:
    import pipelines as P
    job.mkdir(parents=True, exist_ok=True)
    st = job / "status.json"

    def say(state: str, step: str = "", **kw) -> None:
        st.write_text(json.dumps({"state": state, "step": step, **kw}), encoding="utf-8")

    try:
        t = P.TARGETS[tid]
        master = Path(master) if master else ROOT / "siril" / tid / "output" / f"{tid}_master.fits"   # a re-stacked one may be given
        if not master.exists():
            raise RuntimeError(f"{t.obj_name} has no stacked master")
        flags, skipped = compile_flags(family_nodes(name, family, chain), family, tid, name)
        try:                                             # a linear pipe must enter a declared conversion
            import dualband_taps as DT
            ent = load_pipeline(name) or {}
            errs = DT.validate(ent.get("graph") or {}, family)
            if errs:
                raise RuntimeError("; ".join(errs))
        except ImportError:
            pass
        (job / "flags.json").write_text(json.dumps({"flags": flags, "skipped": skipped}, indent=1), encoding="utf-8")
        nodes = family_nodes(name, family, chain)
        NT.begin(f"{tid}|{job.name}|test", [n["id"] for n in nodes], job / "trace.json")
        bgn = next((n for n in nodes if str(n.get("id", "")).startswith("bgext")), None)
        say("running", f"background extraction on {t.obj_name}…", node=bgn["id"] if bgn else None, pct=5, passed=[])
        work = job / "work"
        work.mkdir(exist_ok=True)
        bg = work / "test_bgext.fits"
        meth = next((str(p[1]) for p in (bgn or {}).get("params") or [] if p[0] == "--bgext-method" and len(p) > 1), "")
        P.graxpert_bgext(master, bg, method=meth)           # the map's own method (Bare reference: siril1), else the plan's
        if not bg.exists():
            raise RuntimeError("background extraction produced nothing")
        say("running", f"finishing {t.obj_name} with {len(flags)} settings…")
        cmd = [sys.executable, str(DRIVER), "--label", "test", "--work", str(work), "--out", str(job / "out"),
               f"--ra={t.ra}", f"--dec={t.dec}", f"--subs-dir={ROOT / 'siril' / tid / 'subs'}", "--input-fits", str(bg),
               *P.PROTECTED_PRESET_ARGS.get(t.preset, []), *flags]
        (job / "out").mkdir(exist_ok=True)
        # stream the finisher, so the editor can show which stage the image is in
        staged = [n for n in nodes if _NODE_MARK.search(str(n.get("where") or "")) or str(n.get("id", "")).startswith("bgext")]
        passed: list[str] = [n["id"] for n in staged if str(n["id"]).startswith("bgext")]
        cur = None
        with (job / "run.log").open("w", encoding="utf-8") as log:
            pr = subprocess.Popen(cmd, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                  encoding="utf-8", errors="replace", env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"})
            for line in pr.stdout:                                    # type: ignore[union-attr]
                log.write(line)
                n = stage_of(line, staged)
                if n and n is not cur:
                    if cur is not None and cur["id"] not in passed:
                        passed.append(cur["id"])
                    cur = n
                    i = staged.index(n)
                    say("running", n.get("title", n["id"]), node=n["id"], passed=passed,
                        pct=round(100 * (i + 0.5) / max(1, len(staged))))
            rc = pr.wait(timeout=3600)
        img = job / "out" / "test_protected.jpg"
        if rc or not img.exists():
            raise RuntimeError(f"the finishing step stopped (exit {rc}); see {job / 'run.log'}")
        OUT.mkdir(parents=True, exist_ok=True)
        dst = OUT / f"{job.name}.jpg"
        NT.finish(img)
        shutil.copy2(img, dst)
        shutil.rmtree(work, ignore_errors=True)
        say("done", "done", image=f"/data/pipeline_tests/{dst.name}", skipped=skipped, pct=100,
            passed=[n["id"] for n in nodes], end=nodes[-1]["id"] if nodes else None,
            trace=(NT.current().summary() if NT.current() else None))
    except Exception as e:                       # noqa: BLE001 -- the editor shows it
        say("error", error=str(e)[-400:])
    finally:
        # the finisher reports its steps to the render panel under its label; a test is not a photo
        # of the album run, so its entry goes when it ends
        (ROOT / "data" / "render_progress" / "test.json").unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--compile")
    ap.add_argument("--job")
    ap.add_argument("--pipeline")
    ap.add_argument("--family", default="galaxy")
    ap.add_argument("--target", default="", help="test set / target for fork curve parameters")
    ap.add_argument("--chain", default="", help="comma-separated stage ids, in order (one-graph pipelines)")
    a = ap.parse_args()
    if a.list:
        print(json.dumps({"sets": test_sets()}))
        return 0
    if a.compile:
        flags, skipped = compile_flags(family_nodes(a.compile, a.family, [c for c in a.chain.split(",") if c]),
                                       a.family, a.target, a.compile)
        print(json.dumps({"flags": flags, "skipped": skipped}, indent=1))
        return 0
    run(Path(a.job), a.pipeline, a.family, a.target, [c for c in a.chain.split(",") if c])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def load_pipeline(name: str, allp: dict | None = None) -> dict | None:
    """A pipeline by key in data/user_pipelines.json, or by a JSON file path (a scratch/experiment pipeline:
    the brief's demo graph lives under experiments/, never in data/).  The file may hold one pipeline object
    ({"name", "graph"}) or an all-pipelines mapping; an external path is returned as its own key."""
    if not name:
        return None
    if allp is not None and name in allp:
        return allp[name]
    p = Path(name)
    if not p.is_file():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(d, dict) and isinstance(d.get("graph"), dict):
        return d
    if isinstance(d, dict):
        for k, v in d.items():
            if isinstance(v, dict) and isinstance(v.get("graph"), dict):
                v.setdefault("name", k)
                return v
    return None


def chosen_pipeline(allp: dict, preset: str) -> str:
    """The pipeline that renders a class: the one ticked "use it for <class>" (else "builtin"), unless the run picked
    one (ASIP_PIPELINE: Condition's dropdown, the editor's runner) that has a branch for the class. The ONE selector:
    the recipe (pipelines.chosen_recipe) and the filter nodes (filter_split._graph) both ask here -- 2026-12-10 the
    filter nodes asked use_for alone, so an experimental run never split M 31's LP subs and lost its H-alpha knots.
    ASIP_PIPELINE may also be a path to a pipeline JSON under experiments/ (the taps demo graph)."""
    import os
    name = next((k for k, v in allp.items() if k != "builtin" and preset in ((v or {}).get("use_for") or [])), "builtin")
    pick = os.environ.get("ASIP_PIPELINE", "")
    ent = load_pipeline(pick, allp) if pick else None
    if ent and branch_ids(ent.get("graph") or {}, preset):
        return pick
    return name


def branch_ids(graph: dict, family: str) -> list[str]:
    """Every stage a target of this class reaches: from the Category node's socket for the class, along the wires."""
    links = graph.get("links") or []
    q = [b for a, b, *l in links if a == "category" and (l[0] if l else "") == family]
    seen: list[str] = []
    while q:
        i = q.pop(0)
        if i in seen:
            continue
        seen.append(i)
        q += [b for a, b, *_ in links if a == i]
    return seen


def recipe_diff(name: str, family: str, target: str = "") -> tuple[dict[str, list[str]], set[str], str]:
    """Owner 2026-12-04: "when running condition ... it runs the EXACT recipe that you choose". The chosen pipeline's
    branch for the class against the album's own map (data/pipeline_recipe.json, the code): the flags of a stage it
    removed or switched off (except the flags that turn a stage OFF), and every setting it changed. An untouched
    Adaptive Sky gives nothing, so Condition then runs exactly as before.

    A param whose third column is "fork:<key>" is a measured curve, not a number: it is evaluated for `target`
    (or the target this process is rendering) by curve_tokens()."""
    allp = json.loads((ROOT / "data" / "user_pipelines.json").read_text(encoding="utf-8"))
    P = load_pipeline(name, allp) or {}
    g = P.get("graph")
    if not g:
        return {}, set(), f"{name}: no graph"
    target = target or current_target(family)
    byid = {n["id"]: n for n in g["nodes"]}
    mine = {}
    for i in branch_ids(g, family):
        n = byid.get(i)
        if n and n.get("status") != "off":
            mine[i.split("@")[0]] = n
    removed: set[str] = set()
    edits: dict[str, list[str]] = {}
    fork_used: list[str] = []
    known = driver_flags()                     # stack-time settings (the Stack node's) are not the driver's
    for o in family_nodes("builtin", family):
        if o.get("status") == "off" and o["id"] not in mine:
            continue                           # off in the code's map and not switched on by this pipeline
        # (12-11: a node OFF in the map but ON here -- star_gaia -- used to be skipped, so its flags never ran)
        n = mine.get(o["id"])
        if n is None:                                         # removed / switched off in this pipeline
            for p in o.get("params") or []:
                if p[0] in OFF_VALUE and p[0] in known:
                    edits[p[0]] = [p[0], OFF_VALUE[p[0]]]
                elif isinstance(p[0], str) and p[0].startswith("--") and p[0] in known                         and not re.search(r"^--(skip-|no-)|-off$", p[0]):
                    removed.add(p[0])
            continue
        was = {p[0]: (p[1] if len(p) > 1 else True) for p in o.get("params") or []}
        for p in n.get("params") or []:
            k, v = p[0], (p[1] if len(p) > 1 else True)
            kind = p[2] if len(p) > 2 else ""
            toks = curve_tokens(k, kind, target, family)
            if str(kind).startswith("fork:") and toks is None:
                continue
            if toks is not None:               # a fork curve: the target's own token(s), [] = off
                if toks and curve_noop(k, toks):
                    continue
                edits[k] = toks
                fork_used.extend(toks)
                continue
            if k not in known:                 # a stack-time setting: read by the stacker (stack_setting), not passed on
                continue
            if k not in was:                   # a setting the code's node no longer has (a graph saved before a map
                continue                       # change, 12-04): never passed on
            if isinstance(k, str) and k.startswith("--") and was.get(k, object()) != v:
                edits[k] = [] if v in (False, None, "", "—", "off") else [k] if v in (True, "on") else [k, str(v)]
    if fork_used:                              # the run log quotes the fork's own args, in curve order
        print(f"  fork curves ({target or 'no target'}): {' '.join(fork_used)}", flush=True)
    edits.update(map_rules(set(mine)))
    if "--end-at" in edits:
        removed |= HIDDEN_PRE_STRETCH & known
    return edits, removed, name


def node_setting(preset: str, node: str, flag: str):
    """A setting of the pipeline chosen for this class, on its `node` stage (base id), or None."""
    try:
        allp = json.loads((ROOT / "data" / "user_pipelines.json").read_text(encoding="utf-8"))
        name = chosen_pipeline(allp, preset)                 # the run's pick (ASIP_PIPELINE) when it has this class
        g = (allp.get(name) or {}).get("graph") or {}
        for i in branch_ids(g, preset):
            if i.split("@")[0] == node:
                n = next((x for x in g["nodes"] if x["id"] == i), None)
                for p in (n or {}).get("params") or []:
                    if p[0] == flag:
                        return p[1] if len(p) > 1 else True
    except Exception:                                        # noqa: BLE001
        pass
    return None


def stack_setting(preset: str, flag: str):
    """A Stack-node setting of the pipeline chosen for this class (its fork's own Stack node), or None."""
    try:
        allp = json.loads((ROOT / "data" / "user_pipelines.json").read_text(encoding="utf-8"))
        name = chosen_pipeline(allp, preset)                 # the run's pick (ASIP_PIPELINE) when it has this class
        g = (allp.get(name) or {}).get("graph") or {}
        for i in branch_ids(g, preset):
            if i.split("@")[0] == "stack":
                n = next((x for x in g["nodes"] if x["id"] == i), None)
                for p in (n or {}).get("params") or []:
                    if p[0] == flag:
                        return p[1] if len(p) > 1 else True
    except Exception:                                        # noqa: BLE001
        pass
    return None
