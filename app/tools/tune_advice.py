#!/usr/bin/env python3
"""Fine-tune advice for a photo, from what fixed the same defect on OTHER photos. No AI in the loop.

Owner 2026-12-13: "Add the feature to Open in Pipeline to fine tune (change it to a dropdown showing all pipelines),
where it highlights the nodes in yellow and suggests the value to tune based on other images that got the same fix for
those errors. For instance IC1712 with the alt-az streaks ... it highlights the register node and shows what it would
pin instead." Then: "That would make the system closed loop without AI."

The loop: the owner labels a defect and denies the photo. This tool writes advice. The editor highlights the nodes and
shows the values. The owner tunes and renders. His next rating becomes evidence for the next photo.
  * defects: every CONFIRMED label (the owner's own, and sensor labels he confirmed) in every <id>.defects.json under
    shipping_review/ (older copies in deny/_older/ included), sides kept.
  * which settings fix which defect: CURATED below, each flag on the node the recipe book puts it on
    (data/pipeline_recipe.json flags).
  * evidence: other photos with the same defect (and side) and their own value of that flag. Values are read from the
    per-target overrides in the recipe, the milestone settings, and the deny-round and cluster-round picks. A photo
    counts as "fixed" once the owner confirmed a later render (it sits in shipping_review/confirm/). The suggestion is
    the median of the fixed ones' values, else of all of them, said as such.
  * the register node (alt-az streaks): choose_pin --auto --check. Today's rule takes the most exposure covering >= 90%
    of the frame; for edge streaks it is also asked at a stricter coverage (fewer under-covered edges), and any pin it
    would choose instead is shown.

    python tools/tune_advice.py                # every photo in the deny bin and every labelled one in review
    python tools/tune_advice.py ic1712 ...     # these (merged into data/tune_advice.json)
    python tools/tune_advice.py --no-pin ...   # skip the register node's pin search (seconds instead of a minute)
The app's Deny runs it for the denied photo (tools/defect_scan.render_verdict), so the advice is ready when he opens it.
"""
from __future__ import annotations

import json
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SR = ROOT / "shipping_review"
OUT = ROOT / "data" / "tune_advice.json"
# defect (side) -> [(flag, direction)]: +1 raise it, -1 lower it. "pin" = the register node's reference frame.
# "@node" = highlight that node with the recipe book's own fix (it has no setting to suggest).
CURATED = {
    "edge_streak": [("pin", 0), ("@crop", 0), ("--bgext-cover-terms", +1)],
    # galaxies and nebulae finish through uniform_noise, whose star knob is --star-balance (a typical star's level as a
    # fraction of the subject's bright level); --star-scale / --star-push exist only in the minimal finisher
    # (clusters). Deny round 1 (12-13) found --star-scale 1.25 and 1.5 left NGC 891's star prominence at exactly
    # 9.3615 both times: a knob that finisher never reads. FINISHER_ONLY keeps each flag to the finisher that has it.
    "star_imbalance:too much": [("--star-balance", -1), ("--tone-midtone", +1), ("--star-scale", -1), ("--star-push", +1)],
    "star_imbalance:too little": [("--star-balance", +1), ("--star-scale", +1), ("--star-push", -1)],
    "popcorn": [("--graxpert-denoise", +1), ("--dsnd-final", -1)],
    "noise": [("--graxpert-denoise", +1), ("--dsnd-final", +1)],
    "pastel_detail": [("--saturation", +1), ("--chroma-sigma", -1)],
    # haze = stars refusing to drop off (owner 12-04), not a sky veil: narrow and quieten the star layer
    "haze": [("--star-reduce", +1), ("--star-scale", -1), ("--star-chroma-max", -1)],
    # star halo (owner 12-13): light discs and dark moats round stars, one label; the light kind is the round haze the
    # star layer should own and its wing colour, the dark kind a star curve pulling the wings below the starless sky
    "star_halo": [("--haze-relief", +1), ("--star-chroma-max", -1)],
    # overprocessed (owner 12-13): the faint photos read far better with every amount halved ("half strength is
    # already so much better"); the tone solve only brightens, so its start curve goes darker with the target
    "overprocessed": [("--subject-target", -1), ("--tone-midtone", +1), ("--saturation", -1),
                      ("--graxpert-denoise", -1), ("--dsnd-final", -1), ("--starless-sharpen", -1)],
}
FINISHER_ONLY = {"--star-scale": "minimal", "--star-push": "minimal", "--star-balance": "uniform"}
STRICT_COVER = 0.95                  # the stricter pin rule asked for edge streaks (today's default is 0.90)
# flags the recipe book does not list on a node yet: where the code applies them
FLAG_NODE = {"--star-push": "minimal", "--star-reduce": "starnet", "--bgext-cover-terms": "bgext",
             "--dualband-boost": "dual_band", "--dualband-oxygen": "dual_band", "--blue-gain": "stretch",
             "--chroma-faint": "stretch", "--star-chroma-reach": "starcolour"}


def _j(p: Path, default=None):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _sha(p: Path) -> str | None:
    import hashlib
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None


def _flags(seq) -> dict:
    """["--a", "1", "--b"] or {"--a": "1"} -> {"--a": "1", "--b": True}."""
    if isinstance(seq, dict):
        return {k: v for k, v in seq.items()}
    out, i = {}, 0
    while i < len(seq):
        k = str(seq[i])
        if k.startswith("--") and i + 1 < len(seq) and not str(seq[i + 1]).startswith("--"):
            out[k], i = seq[i + 1], i + 2
        else:
            out[k], i = True, i + 1
    return out


def defects() -> dict:
    """tid -> {"defect[:side]": newest when}, the owner's confirmed labels on any render of it."""
    out: dict[str, dict] = {}
    for f in SR.rglob("*.defects.json"):
        d = _j(f, {}) or {}
        tid = d.get("id") or re.sub(r"_\d{8}_\d{6}$", "", f.name.split(".")[0])
        for t in d.get("tags", []):
            if t.get("status") == "confirmed":
                k = t["defect"] + (f":{t['side']}" if t.get("side") else "")
                out.setdefault(tid, {})[k] = max(out.get(tid, {}).get(k, ""), t.get("when") or "")
    return out


def current_labels(tid: str) -> dict:
    """The photo's OWN defects: the labels on its current render only (deny / review / confirm, newest), never the
    older copies' (those were other renders, maybe fixed since)."""
    fs = [f for b in ("deny", "review", "confirm") if (f := SR / b / f"{tid}.defects.json").exists()]
    if not fs:
        return {}
    d = _j(max(fs, key=lambda f: f.stat().st_mtime), {}) or {}
    return {t["defect"] + (f":{t['side']}" if t.get("side") else ""): t.get("when") or ""
            for t in d.get("tags", []) if t.get("status") == "confirmed"}


def fixed() -> set[str]:
    return {p.stem for p in (SR / "confirm").glob("*.jpg")}


def settings() -> dict:
    """tid -> {flag: (value, source)} from every place a per-photo value is recorded."""
    sys.path.insert(0, str(ROOT / "pipeline"))
    import pipelines as P
    by_name = {t.obj_name: k for k, t in P.TARGETS.items()}
    out: dict[str, dict] = {}

    def put(tid, flags, src):
        for k, v in _flags(flags).items():
            out.setdefault(tid, {})[k] = (v, src)
    rec = _j(ROOT / "data" / "pipeline_recipe.json", {}) or {}
    for fam in (rec.get("families") or {}).values():
        for n in fam.get("nodes", []):
            for name, flag, val in (tuple(o) for o in n.get("overrides", []) if len(o) == 3):
                if name in by_name:
                    put(by_name[name], [flag, val], "per-target override")
    for tid, m in (_j(ROOT / "experiments/asip3_render/milestone_match.json", {}) or {}).items():
        put(tid, m.get("flags") or {}, "milestone settings")
    v3 = _j(ROOT / "experiments/cluster_stars/cluster_like_ngc752_v3.json", {}) or {}
    for tid, T in (v3.get("targets") or {}).items():
        pick, src = T.get("pick"), "cluster round 3 pick"
        if not pick and tid in P.TARGETS:              # promoted by hand: the main IS one of the variants, byte for byte
            nm = P.TARGETS[tid].obj_name
            main = ROOT / "shipping_review/dev_review/ASIP 3.0.0" / nm / f"{nm}_ASIP3.jpg"
            hm = _sha(main)
            hits = [v for v, r in T.get("renders", {}).items() if hm and _sha(ROOT / r.get("file", "-")) == hm]
            pick, src = (hits[0], "cluster round 3 (promoted, its main now)") if hits else (None, src)
        if pick:
            put(tid, T["renders"][pick]["flags"], src)
    m46 = _j(ROOT / "experiments/cluster_stars/m46_stars_v4.json", {}) or {}
    if m46.get("pick"):
        put("m46", m46["renders"][m46["pick"]]["flags"], "M 46 round 4 pick")
    for f in sorted((ROOT / "experiments/deny_round").glob("deny_round_*.json")):
        for tid, T in (_j(f, {}) or {}).items():
            if isinstance(T, dict) and T.get("pick"):
                put(tid, T["renders"][T["pick"]]["flags"], f"{f.stem} pick")
    return out


def flag_nodes() -> tuple[dict, dict]:
    """flag -> node (base id), flag -> default value, from the recipe book."""
    rec = _j(ROOT / "data" / "pipeline_recipe.json", {}) or {}
    node, dflt = dict(FLAG_NODE), {}
    for fam in (rec.get("families") or {}).values():
        for n in fam.get("nodes", []):
            base = str(n["id"]).split("@")[0]
            for fl in n.get("flags", []) or []:
                node.setdefault(fl, base)
            for p in n.get("params", []) or []:
                if isinstance(p, (list, tuple)) and len(p) >= 2:
                    dflt.setdefault(str(p[0]), p[1])
    return node, dflt


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def pin_advice(tid: str) -> dict:
    """The register node: today's pin rule, and the stricter coverage one for edge streaks."""
    out = {"node": "register"}
    cur = (ROOT / "siril" / tid / "reference_frame.txt")
    m = re.search(r"(Light_\S.*?\.fit)", cur.read_text(encoding="utf-8")) if cur.exists() else None
    out["current"] = m.group(1) if m else None
    for key, extra in (("today", []), ("strict", ["--min-coverage", str(STRICT_COVER)])):
        try:
            r = subprocess.run([sys.executable, str(ROOT / "tools/choose_pin.py"), tid, "--auto", "--check", *extra],
                               cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
            best = re.search(r"^best: (\S.*?\.fit)\s+\((.*?)\)", r.stdout, re.M)
            out[key] = {"best": best.group(1) if best else None, "why": best.group(2) if best else None,
                        "decision": (re.findall(r"^auto: (.*)$", r.stdout, re.M) or [r.stdout.strip().splitlines()[-1:] or ""])[-1]}
        except Exception as e:                               # noqa: BLE001 -- said, never hidden
            out[key] = {"error": f"{type(e).__name__}: {e}"}
    s = out.get("strict", {}).get("best")
    out["suggest"] = s if s and s != out["current"] else None
    out["note"] = (f"pin {s} instead (the most exposure covering >= {int(STRICT_COVER * 100)}% of the frame: fewer "
                   f"under-covered edges)") if out["suggest"] else "the current pin is already the best under both rules"
    return out


def finisher_of(tid: str) -> str:
    """uniform (galaxy / nebula plans) or minimal (cluster plan): the finisher the target's class renders through."""
    import pipelines as P
    t = P.TARGETS.get(tid)
    return "minimal" if t is not None and str(t.preset) == "cluster" else "uniform"


def advise(tid: str, D: dict, F: set, S: dict, node: dict, dflt: dict, pins: bool = True) -> dict:
    mine = current_labels(tid)
    import pipelines as P
    res = {"name": getattr(P.TARGETS.get(tid), "obj_name", tid), "defects": sorted(mine), "nodes": {},
           "made": time.strftime("%Y-%m-%dT%H:%M:%S")}
    for dk in mine:
        for flag, way in CURATED.get(dk, []):
            if flag == "pin":
                if pins:
                    res["nodes"].setdefault("register", []).append({"defect": dk, "flag": "pin", **pin_advice(tid)})
                continue
            if flag.startswith("@"):
                fx = _recipe_fixes().get(flag[1:], [])
                res["nodes"].setdefault(flag[1:], []).append({"defect": dk, "flag": "", "note": "; ".join(fx) or "the recipe book's fix"})
                continue
            if FINISHER_ONLY.get(flag) and FINISHER_ONLY[flag] != finisher_of(tid):
                continue                                   # the target's finisher never reads this flag
            nd = node.get(flag)
            if not nd:
                continue                                   # not a flag of any node in the recipe book
            cur = S.get(tid, {}).get(flag, (dflt.get(flag), "default"))
            base = _num(dflt.get(flag))
            ev = []
            for t, ks in D.items():
                if t == tid or dk not in ks or flag not in S.get(t, {}):
                    continue
                v, src = S[t][flag]
                nv = _num(v)
                if way and base is not None and nv is not None and (nv - base) * way <= 0:
                    continue                               # moved the other way: not this fix
                ev.append({"target": t, "value": v, "from": src, "fixed": t in F})
            good = [e for e in ev if e["fixed"]] or ev
            vals = [_num(e["value"]) for e in good if _num(e["value"]) is not None]
            sug = round(statistics.median(vals), 3) if vals else None
            same = [x for x in res["nodes"].get(nd, []) if x["flag"] == flag and x["direction"] == ("raise" if way > 0 else "lower" if way < 0 else "")]
            if same:                                   # two of its defects ask the same thing: one row, both named
                x = same[0]
                x["defect"] += ", " + dk
                x["evidence"] += [e for e in ev if (e["target"], e["value"]) not in {(o["target"], o["value"]) for o in x["evidence"]}]
                ev = x["evidence"]
                good = [e for e in ev if e["fixed"]] or ev
                vals = [_num(e["value"]) for e in good if _num(e["value"]) is not None]
                x["suggest"] = round(statistics.median(vals), 3) if vals else None
                x["basis"] = ("photos fixed this way (confirmed later)" if any(e["fixed"] for e in ev)
                              else "photos given this fix (not confirmed yet)" if ev else
                              "no other photo has had this fix yet: the direction only")
                continue
            res["nodes"].setdefault(nd, []).append({
                "defect": dk, "flag": flag, "current": cur[0], "current_from": cur[1], "suggest": sug,
                "direction": "raise" if way > 0 else "lower" if way < 0 else "",
                "evidence": ev, "basis": ("photos fixed this way (confirmed later)" if any(e["fixed"] for e in ev)
                                          else "photos given this fix (not confirmed yet)" if ev else
                                          "no other photo has had this fix yet: the direction only")})
    return res


def _recipe_fixes() -> dict:
    rec = _j(ROOT / "data" / "pipeline_recipe.json", {}) or {}
    return {str(n["id"]).split("@")[0]: n.get("fixes") or [] for f in (rec.get("families") or {}).values()
            for n in f.get("nodes", [])}


def main() -> int:
    pins = "--no-pin" not in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    D, F, S = defects(), fixed(), settings()
    node, dflt = flag_nodes()
    want = args or sorted({p.stem for p in (SR / "deny").glob("*.jpg")}
                                  | {t for t in D if (SR / "review" / f"{t}.jpg").exists()})
    new = {}
    for tid in want:
        print(f"@@WL - advice {tid}", flush=True)
        new[tid] = advise(tid, D, F, S, node, dflt, pins)
        if not pins:                                # keep a pin search already made for it
            old = ((_j(OUT, {}) or {}).get("targets") or {}).get(tid, {}).get("nodes", {}).get("register")
            if old:
                new[tid]["nodes"]["register"] = old
        print(tid, json.dumps({k: [(x["flag"], x.get("current"), x.get("suggest") or x.get("note")) for x in v]
                               for k, v in new[tid]["nodes"].items()}, ensure_ascii=False)[:500], flush=True)
    if not OUT.exists():
        OUT.write_text(json.dumps({"targets": {}}, indent=1) + "\n", encoding="utf-8")
    sys.path.insert(0, str(ROOT / "tools"))
    import jsonfile                                  # merge: a Deny can start this while another run is writing

    def _merge(a):
        a["about"] = "tools/tune_advice.py: fine-tune advice from what fixed the same defect on other photos (no AI)"
        a.setdefault("targets", {}).update(new)
        a["made"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    jsonfile.edit(OUT, _merge)
    try:                                             # the fix ledger follows every Deny too (data/fix_ledger.json)
        import fix_ledger
        fix_ledger.main.__globals__["sys"].argv = [sys.argv[0]]
        fix_ledger.main()
    except Exception as e:                           # noqa: BLE001 -- said, never hidden; the advice is written
        print(f"fix ledger not rebuilt: {type(e).__name__}: {e}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
