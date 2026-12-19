#!/usr/bin/env python3
"""Dual-band bias taps (owner 2026-12-10): the node has three outputs -- A (auto, the lightly conditioned
straight result), HC (hydrogen) and OC (oxygen).  The taps are LINEAR channels, so a downstream Filter
conditioner can take either one in its Ha / OIII mode and Filter combine can mix them at a ratio (HOO, SHO
or any exact ratio).

This module owns the GRAPH side of that:

  * `plan(preset)` reads the chosen pipeline's wires out of the dual_band node.  A pipe labelled HC or OC is
    a tap request; an unlabelled pipe (or A) is the auto output.  Nothing downstream of a tap means no tap
    files are written -- a normal render is unchanged.
  * `prepare(master)` extracts the requested linear channels from the LINEAR LP stack (line_bend's own
    background flattening and its own star rejection), writes `<stem>_HC.fits` / `<stem>_OC.fits` beside the
    master, conditions each with Filter conditioner's mono mode, and leaves `<stem>_cond_HC|OC.fits` for
    Filter combine's ratio mixer.  Filter combine's result continues the chain (it becomes the master that
    Background extraction reads).

Order in which tapped channels rejoin:  linear LP stack -> Dual-band bias -> (HC, OC taps) -> Filter
conditioner (mono flatten + normalise) -> Filter combine (ratio mix) -> Background extraction -> the rest of
the chain.  A (when wired) stays linear and rejoins at Tone solve, which converts it through the Stretch
node's recorded curve and then its own tone curve before blending (pipeline/dualband_curve.py).

    python pipeline/dualband_taps.py ngc7000        # what the chosen pipeline asks for, as JSON
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
NODE = "dual_band"
MARK_SUFFIX = "_dualband_taps.json"
TAP_TYPES = ("HC", "OC")


def _graph(preset: str) -> tuple[dict, list[str], str]:
    sys.path.insert(0, str(ROOT / "tools"))
    import pipeline_test as PT
    allp = json.loads((ROOT / "data" / "user_pipelines.json").read_text(encoding="utf-8"))
    name = PT.chosen_pipeline(allp, preset)
    ent = PT.load_pipeline(name, allp) or {}
    g = ent.get("graph") or {}
    return g, PT.branch_ids(g, preset), name


def _reachable(g: dict, start: str) -> set[str]:
    out, q = set(), [start]
    while q:
        i = q.pop(0)
        if i in out:
            continue
        out.add(i)
        q += [b for a, b, *_ in g.get("links") or [] if a == i]
    return out


def _base(i: str) -> str:
    import re
    return re.sub(r"_\d+$", "", str(i).split("@")[0])


def _param(node: dict, flag: str):
    for p in node.get("params") or []:
        if p and p[0] == flag:
            return p[1] if len(p) > 1 else True
    return None


def placement_of(graph: dict, preset: str) -> str:
    """Where this graph puts the Dual-band bias node: `linear` off the Stack, else today's `starnet`."""
    g = graph or {}
    by = {n["id"]: n for n in g.get("nodes") or []}
    for i in _ids(g, preset):
        if _base(i) != NODE or by.get(i, {}).get("status") in ("off", "planned"):
            continue
        explicit = _param(by.get(i, {}), "--dualband-placement")
        if explicit in ("linear", "starnet"):
            return str(explicit)
        for a, b, *_ in g.get("links") or []:
            if b == i and _base(a) in ("stack", "stack_2"):
                return "linear"
    return "starnet"


def _ids(g: dict, preset: str) -> list[str]:
    sys.path.insert(0, str(ROOT / "tools"))
    import pipeline_test as PT
    return PT.branch_ids(g, preset)


def validate(graph: dict, preset: str) -> list[str]:
    """The graph's linear-pipe rule (owner 2026-12-10): a linear pipe may only enter a socket that declares
    a conversion.  A (auto) is linear and Tone solve's `linear` input is the declared conversion; HC / OC
    are linear channels and may feed Filter conditioner or Filter combine, never a nonlinear stage."""
    import linear_socket as LS
    g = graph or {}
    by = {n["id"]: n for n in g.get("nodes") or []}
    out: list[str] = []
    for i in _ids(g, preset):
        if _base(i) != NODE or by.get(i, {}).get("status") in ("off", "planned"):
            continue
        for a, b, *r in g.get("links") or []:
            if a != i:
                continue
            label = (r[0] if r else "") or ""
            typ = "A" if label in ("", "A") else label
            dst = _base(b)
            if typ == "A":
                if dst != "tone":
                    out.append(f"{i} -> {b} [A]: A is LINEAR; only Tone solve declares the conversion")
                elif not LS.declare("F", "linear"):
                    out.append(f"{i} -> {b} [A]: Tone solve does not declare a linear socket")
            elif typ in TAP_TYPES and dst not in ("filter_conditioner", "filter_combine"):
                out.append(f"{i} -> {b} [{typ}]: a tap is a LINEAR channel; feed Filter conditioner or "
                           f"Filter combine")
    return out


def plan(preset: str) -> dict:
    """What the chosen pipeline asks the dual-band node's taps to do (empty `taps` = nothing).

    `placement` follows the GRAPH (owner 2026-12-10): a Dual-band bias whose input is the Stack reads the
    LINEAR LP stack (`linear`); one after StarNet keeps today's stretched StarNet-starless placement
    (`starnet`).  An explicit --dualband-placement setting on the node wins."""
    g, ids, name = _graph(preset)
    by = {n["id"]: n for n in g.get("nodes") or []}
    taps: dict[str, dict] = {}
    a_used = False
    placement = ""
    for i in ids:
        if _base(i) != NODE or by.get(i, {}).get("status") in ("off", "planned"):
            continue
        explicit = _param(by.get(i, {}), "--dualband-placement")
        if explicit in ("linear", "starnet"):
            placement = str(explicit)
        for a, b, *r in g.get("links") or []:
            if a != i:
                continue
            label = (r[0] if r else "") or ""
            if label in TAP_TYPES:
                taps[label] = {"from": a, "to": b, "into": sorted(_reachable(g, b))}
            elif label in ("", "A"):
                a_used = True
        if not placement:
            # The wire into the node says where it sits: the Stack gives it linear light, StarNet gives it
            # today's starless picture.  A node with no input keeps today's placement.
            for a, b, *_ in g.get("links") or []:
                if b == i and _base(a) in ("stack", "stack_2"):
                    placement = "linear"
                    break
    placement = placement or "starnet"
    errors = validate(g, preset)
    if not taps:
        return {"pipeline": name, "taps": {}, "a_used": a_used, "mix": None, "reach": [],
                "placement": placement, "errors": errors}
    reach: set[str] = set()
    for t in taps.values():
        reach |= set(t["into"])
    comb = next((by[k] for k in reach if _base(k) == "filter_combine"), None)
    if comb is not None:
        mix = _param(comb, "--fc-mix")
    else:
        mix = None
    if not mix or str(mix).lower() == "auto":
        # No explicit ratio in the graph: pick the palette the tapped channels can actually make.
        mix = "HOO" if {"HC", "OC"} <= set(taps) else ("galaxy" if set(taps) == {"HC"} else "SHO")
    return {"pipeline": name, "taps": taps, "a_used": a_used, "mix": mix,
            "reach": sorted(reach), "combine": comb["id"] if comb is not None else "",
            "placement": placement, "errors": errors}


def marker_path(master: Path) -> Path:
    m = Path(master)
    return m.with_name(m.stem + MARK_SUFFIX)


def read_marker(master: Path) -> dict:
    p = marker_path(master)
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    except (OSError, ValueError):
        return {}


def _extract(master: Path) -> dict[str, str]:
    """The linear HC / OC channels from the LINEAR LP stack, flattened by the node's own polynomial."""
    import os
    import shutil
    import time
    import line_bend as LB
    master = Path(master)
    label = master.stem
    td = master.parent / f"_dualband_taps_{os.getpid()}_{time.time_ns() // 1_000_000}"
    try:
        src = td / "src"
        src.mkdir(parents=True)
        # linear_work expects <label>_pccden.fits: the LP stack itself, with no main-chain split required
        shutil.copy2(master, src / f"{label}_pccden.fits")
        work = LB.linear_work(src, label, td / "work")
        return LB.write_taps(work, label, out_dir=master.parent, placement="linear")
    finally:
        shutil.rmtree(td, ignore_errors=True)


def _condition(master: Path, taps: dict[str, str], log=print) -> dict[str, str]:
    """Filter conditioner's mono mode on each tap; returns the layer paths it wrote."""
    import filter_conditioner as FCO
    master = Path(master)
    base, _hdr = FCO._read_rgb(master)
    out: dict[str, str] = {}
    for typ, p in taps.items():
        try:
            lay, rep = FCO.condition_tap(base, FCO._read_rgb(Path(p))[0][0], typ, log=log)
        except Exception as e:                                   # noqa: BLE001 -- a tap never stops a run
            log(f"  dual-band taps: {typ} conditioner not run ({type(e).__name__}: {e})")
            continue
        if lay is None:
            log(f"  dual-band taps: {typ} conditioner: {rep.get('skipped', 'no layer')}")
            continue
        dst = FCO.layer_path(master, typ)
        hdr = FCO._fits().getheader(master).copy()
        for k in list(hdr.keys()):
            if str(k).startswith("NAXIS"):
                del hdr[k]
        hdr["FCOND"] = (f"TAP->{typ}", "Filter conditioner: dual-band tap")
        hdr["FCONDTYP"] = (typ, "Filter conditioner: outgoing channel")
        hdr["FCONDVER"] = (FCO.VERSION, "Filter conditioner algorithm version")
        FCO._fits().writeto(dst, lay.astype("float32"), hdr, overwrite=True)
        rep.update(node=FCO.NODE, type=typ, into="tap", filter=f"TAP-{typ}", actual_supplement="dual_band",
                   target=master.parent.parent.name, base=master.name, supplement={"full": Path(p).name},
                   sig=json.dumps({"v": FCO.VERSION, "tap": Path(p).name, "mtime": Path(p).stat().st_mtime,
                                   "master": master.stat().st_mtime, "type": typ}, sort_keys=True))
        FCO.sidecar_path(master, typ).write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n",
                                                 encoding="utf-8", newline="\n")
        out[typ] = str(dst)
        log(f"  filter conditioner: tap {typ} -> {dst.name}")
    return out


def prepare(master: Path, log=print) -> dict:
    """Write the taps the chosen pipeline asks for, and their conditioner layers.  No demand -> no writes."""
    import pipelines as P
    master = Path(master)
    t = P.TARGETS.get(master.parent.parent.name)
    if t is None:
        return {}
    try:
        pl = plan(t.preset)
    except Exception as e:                                       # noqa: BLE001 -- an unreadable graph is no request
        log(f"  dual-band taps: plan not read ({type(e).__name__}: {e})")
        return {}
    if not pl.get("taps"):
        return pl
    log(f"  dual-band taps: pipeline {pl['pipeline']!r} asks for {', '.join(sorted(pl['taps']))}"
        f" -> Filter combine {pl['mix']}")
    taps = _extract(master)
    layers = _condition(master, taps, log=log)
    pl.update(taps={k: str(v) for k, v in taps.items()}, layers=layers, marker=str(marker_path(master)),
              master=str(master))
    marker_path(master).write_text(json.dumps(pl, indent=1) + "\n", encoding="utf-8", newline="\n")
    return pl


if __name__ == "__main__":
    import argparse
    import pipelines as P
    ap = argparse.ArgumentParser(description="what the chosen pipeline asks the dual-band taps to do")
    ap.add_argument("target", nargs="?")
    a = ap.parse_args()
    if a.target:
        print(json.dumps(plan(P.TARGETS[a.target].preset), indent=1))
    else:
        print(json.dumps({k: plan(v.preset)["taps"] for k, v in P.TARGETS.items() if v.preset == "nebula"}, indent=1))
