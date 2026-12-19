#!/usr/bin/env python3
"""Node trace: prove that an image really went through the nodes its pipeline drew.

Owner 2026-12-10: *"Ensure that every image that goes through that pipeline actually goes through
those node steps. Every image should go through with a starting number, each node binary changes
+1 and -1 for every number in the 10 digit starting number for the image (or some other sequence
that encodes order), 9 wraps to 0, and if the number at the end matches what the pipeline should do
for that image, then the image correctly reports that it has gone through the right nodes. This is
just a pure code self check."*

The number
----------
``start_number(seed)`` makes ten deterministic digits from the render's seed (target id + render
id).  ``step(state, node_id)`` turns the node's base id into ten bits from sha256 (``starnet`` for
``starnet@galaxy``), adds +1 to digit i where bit i is 1 and -1 where it is 0 (mod 10: 9 wraps to
0, 0 wraps to 9), then rotates the ten digits LEFT by one.  The rotation is what makes ORDER
matter: without it +1/-1 commutes, so two swapped stages would give the same number.

A ten-digit number can collide.  Beside it every trace carries a sha256 chain over the same
ordered base ids; ``match`` requires both the number and the chain to agree.

Two independent sides
---------------------
EXPECTED is read only from the graph that rendered the image: ``data/user_pipelines.json`` ->
the chosen pipeline -> ``tools.pipeline_test.branch_ids(graph, class)`` -> nodes whose status is
enabled (``on`` / ``per-target``; ``off``, ``planned`` and ``wip`` are not run) -> pipe order.
No runner flag, setting or argument is consulted.  Pipe order is a topological walk of the
graph's wires with one fixed, documented node rank (``PIPE_RANK`` below); Filter split's lanes
are ordered IRCUT first, then LP, and a lane's Stack runs before that lane's conditioner/combine.

ACTUAL is written by the code as it reaches each node for that image.  A node that is enabled but
legitimately does nothing for this image still stamps, with ``skipped: <reason>``; a node never
reached does not stamp.  The trace travels between processes through the JSON file named by
``ASIP_NODE_TRACE`` (set by the runner, inherited by every stage) and a sidecar next to the render.

Every render writes ``<render>.trace.json`` and puts ``NODETRACE`` / ``NODEOK`` into the JPEG
comment and (where there is one) the FITS header.  A mismatch is reported; it never changes or
blocks the picture.
"""
from __future__ import annotations

import hashlib
import heapq
import json
import os
import re
import sys
import time
from pathlib import Path

NUMBER_LEN = 10
ENV = "ASIP_NODE_TRACE"
VERSION = 1
ROOT = Path(__file__).resolve().parents[1]
import os as _os_aw
import sys as _sys_aw
if _os_aw.path.join(str(ROOT), "tools") not in _sys_aw.path:
    _sys_aw.path.append(_os_aw.path.join(str(ROOT), "tools"))
from jsonfile import atomic_write_text, atomic_write_bytes  # noqa: E402 -- one crash-safe writer for data files (watertight 12-18)

# ── the number ──────────────────────────────────────────────────────────────
def node_base(node_id: str) -> str:
    """``starnet@galaxy`` -> ``starnet``; ``stack_2@galaxy`` -> ``stack_2``.

    The family suffix is presentation (the same node is drawn on three branches).  A pasted copy
    keeps its ``_2``: it is a different node in the graph and its position must be encoded.
    """
    return str(node_id or "").split("@", 1)[0]


def _bits(node_id: str) -> list[int]:
    h = hashlib.sha256(node_base(node_id).encode("utf-8")).digest()
    return [(h[i] >> 7) & 1 for i in range(NUMBER_LEN)]


def start_number(seed: str) -> str:
    """Ten digits, deterministic from the seed (target id + render id)."""
    h = hashlib.sha256(("start:" + str(seed)).encode("utf-8")).digest()
    return "".join(str(b % 10) for b in h[:NUMBER_LEN])


def step(state: str, node_id: str) -> str:
    """One node: +1/-1 by the node's sha256 bits (mod 10), then rotate the digits left by one."""
    s = str(state)
    if len(s) != NUMBER_LEN or not s.isdigit():
        raise ValueError(f"a node-trace state is {NUMBER_LEN} digits, not {state!r}")
    digits = [int(c) for c in s]
    for i, bit in enumerate(_bits(node_id)):
        digits[i] = (digits[i] + (1 if bit else -1)) % 10
    digits = digits[1:] + digits[:1]                 # ORDER: a swapped pair cannot commute
    return "".join(str(d) for d in digits)


def expected(start: str, node_ids: list[str]) -> str:
    """Fold ``step`` over the ordered node ids -- the number the pipeline should end on."""
    state = start
    for nid in node_ids:
        state = step(state, nid)
    return state


def chain_start(seed: str) -> str:
    return hashlib.sha256(("start:" + str(seed)).encode("utf-8")).hexdigest()


def chain_step(chain: str, node_id: str) -> str:
    return hashlib.sha256((str(chain) + "|" + node_base(node_id)).encode("utf-8")).hexdigest()


def chain(seed: str, node_ids: list[str]) -> str:
    c = chain_start(seed)
    for nid in node_ids:
        c = chain_step(c, nid)
    return c


# ── EXPECTED: the graph's pipe order ────────────────────────────────────────
# A fixed stage rank used as the tie-break of a topological walk.  It is not a runner setting:
# it is the order in which an image physically flows through the drawn stage kinds.  Filter
# split's lanes are fixed: the class's base/nominal lane (IRCUT for galaxy/cluster, LP for
# nebula) first, then the other lane; a lane's Stack precedes that lane's conditioner/combine.
PIPE_RANK = {
    "subs": 0, "platesolve": 1, "category": 2,
    "discard": 3, "filter_split": 4,
    "register": 5, "stack": 6, "stack_2": 7, "filter_conditioner": 8, "continuum_subtraction": 8.3, "galaxy_light_correction": 8.6, "filter_combine": 9,
    "bgext": 10, "pcc": 11, "deconv": 12, "sky_colour": 13, "denoise": 14,
    "stretch_prep": 15, "stretch": 16,
    "starnet": 17, "handback": 18, "dual_band": 19,
    "carpet": 20, "star_limit": 21, "colour_bias": 22, "star_dr": 23,
    "tone": 24, "blowout": 25, "haze_relief": 26, "sat_prep": 27, "saturation": 28,
    "starless_sharpen": 29,
    "minimal": 30, "starcolour": 31, "recombine": 32,
    "final_denoise": 33, "sharpen": 34, "mscale_nr": 35, "n2n": 36,
    "output": 38, "crop": 39, "signature": 40, "ship": 41,
}
_ACTIVE_FALSE = {"off", "planned", "wip", "disabled", "false"}


def _rank(node_id: str) -> int:
    base = node_base(node_id)
    if base in PIPE_RANK:
        return PIPE_RANK[base]
    m = re.fullmatch(r"stack_(\d+)", base)             # pasted Stack copies run after Stack
    if m:
        return PIPE_RANK["stack"] + int(m.group(1))
    return 999


def _active(node: dict) -> bool:
    return str(node.get("status") or "on").strip().lower() not in _ACTIVE_FALSE


def _branch_ids(graph: dict, family: str) -> list[str]:
    """Use the editor's own branch walk (tools/pipeline_test.branch_ids)."""
    try:
        sys.path.insert(0, str(ROOT / "tools"))
        import pipeline_test as PT
        return list(PT.branch_ids(graph, family))
    except Exception:                                          # noqa: BLE001 -- a plain walk, no tools import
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


def order_ids(graph: dict, ids: list[str]) -> list[str]:
    """Pipe order of these graph ids: topological, fixed stage rank, filter lanes IRCUT then LP."""
    nodes = {n.get("id"): n for n in (graph.get("nodes") or []) if n.get("id")}
    sub = [i for i in ids if i in nodes]
    index = {i: k for k, i in enumerate(sub)}
    incoming = {i: set() for i in sub}
    outgoing = {i: set() for i in sub}
    for a, b, *_ in graph.get("links") or []:
        if a in incoming and b in incoming:
            incoming[b].add(a)
            outgoing[a].add(b)
    heap: list[tuple[int, int, str]] = [(_rank(i), index[i], i) for i in sub if not incoming[i]]
    heapq.heapify(heap)
    out: list[str] = []
    done = set()
    while heap:
        _r, _i, n = heapq.heappop(heap)
        if n in done:
            continue
        done.add(n)
        out.append(n)
        for m in outgoing[n]:
            if m in done:
                continue
            incoming[m].discard(n)
            if not incoming[m]:
                heapq.heappush(heap, (_rank(m), index[m], m))
    out += [i for i in sub if i not in done]          # a cycle or a missing wire: keep it visible
    return out


def expected_ids(graph: dict, family: str) -> list[str]:
    """The ordered ids of every enabled node on this class's branch -- from the graph only."""
    ids = _branch_ids(graph or {}, family)
    byid = {n.get("id"): n for n in (graph.get("nodes") or [])}
    enabled = [i for i in ids if i in byid and _active(byid[i])]
    # Topological order is computed over EVERY branch node (including wip/off) so a node past a
    # disabled one still waits for its real predecessor; disabled nodes are then left out.
    ordered_all = order_ids(graph, ids)
    keep = set(enabled)
    return [i for i in ordered_all if i in keep]


def selected_pipeline(preset: str) -> tuple[str, dict]:
    """(name, graph) the same way the render selects it: ASIP_PIPELINE wins, else use_for, else builtin."""
    try:
        sys.path.insert(0, str(ROOT / "tools"))
        import pipeline_test as PT
        allp = json.loads((ROOT / "data" / "user_pipelines.json").read_text(encoding="utf-8"))
        name = PT.chosen_pipeline(allp, preset)
        graph = (allp.get(name) or {}).get("graph") or (allp.get("builtin") or {}).get("graph") or {}
        return name, graph
    except Exception:                                          # noqa: BLE001
        return "builtin", {}


def expected_for_preset(preset: str) -> tuple[str, list[str]]:
    name, graph = selected_pipeline(preset)
    return name, expected_ids(graph, preset)


# ── a trace ─────────────────────────────────────────────────────────────────
class Trace:
    def __init__(self, seed: str, expected_ids_: list[str], path: Path | None = None, data: dict | None = None):
        self.path = Path(path) if path else None
        if data:
            self.data = data
            self.seed = str(data.get("seed") or seed)
        else:
            self.seed = str(seed)
            self.data = {
                "version": VERSION,
                "seed": self.seed,
                "start": start_number(self.seed),
                "expected": list(expected_ids_ or []),
                "actual": [],
                "written": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
        self._recompute()

    @classmethod
    def load(cls, path: Path, fallback_seed: str = "", fallback_expected: list[str] | None = None):
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            if isinstance(data, dict) and "actual" in data:
                return cls(str(data.get("seed") or fallback_seed), list(fallback_expected or []), path, data)
        except (OSError, ValueError):
            pass
        return None

    # -- the two sides ------------------------------------------------------
    def _recompute(self) -> None:
        d = self.data
        exp = [str(x) for x in d.get("expected") or []]
        start = str(d.get("start") or start_number(self.seed))
        d["start"] = start
        d["expected_number"] = expected(start, exp)
        d["expected_chain"] = chain(self.seed, exp)
        act = [str(e.get("node") or "") for e in d.get("actual") or []]
        state = start
        c = chain_start(self.seed)
        for n in act:
            state = step(state, n)
            c = chain_step(c, n)
        d["final"] = state
        d["actual_chain"] = c
        exp_base = [node_base(x) for x in exp]
        d["order_match"] = act == exp_base
        d["number_match"] = state == d["expected_number"]
        d["chain_match"] = c == d["expected_chain"]
        d["match"] = bool(d["order_match"] and d["number_match"] and d["chain_match"])
        d["first_divergence"] = self._divergence(exp_base, act, state, c)
        try:                                            # a report never breaks a render
            gaps = graph_gaps(d, _graph(d["pipeline"])) if d.get("pipeline") else []
        except Exception as e:                          # noqa: BLE001
            gaps = [f"graph check failed: {type(e).__name__}: {e}"]
        d["graph_gaps"] = gaps
        if gaps:                                        # the more important failure goes first
            d["first_divergence"] = "graph setting not applied: " + gaps[0]
        d["ok"] = bool(d["match"] and not gaps)
        d["number"] = state

    def _divergence(self, exp: list[str], act: list[str], state: str, c: str) -> str:
        for i in range(max(len(exp), len(act))):
            if i >= len(act):
                return f"missing {exp[i]} (expected at position {i + 1})"
            if i >= len(exp):
                return f"extra {act[i]} (position {i + 1})"
            if exp[i] != act[i]:
                return f"expected {exp[i]} at {i + 1}, got {act[i]}"
        if state != self.data.get("expected_number"):
            return f"final number {state} != expected {self.data.get('expected_number')}"
        if c != self.data.get("expected_chain"):
            return "sha256 chain mismatch (number collision)"
        return ""

    # -- ACTUAL -------------------------------------------------------------
    def stamp(self, node_id: str, status: str = "ran", reason: str = "") -> None:
        base = node_base(node_id)
        if not base:
            return
        # One image goes through a node once.  A 2x render runs the chain twice (1x for the
        # tone, then 2x) and a cached split may pass a node that the uncached path ran; the
        # repeated stamp is the same node on the same image, not an extra step.  If a later
        # pass actually RAN what an earlier pass skipped, the entry is upgraded in place.
        for e in self.data.get("actual") or []:
            if e.get("node") == base:
                if str(status) != "skipped" and e.get("status") == "skipped":
                    e["status"] = "ran"
                    e["reason"] = str(reason or "")[:400]
                    e["at"] = time.time()
                    self._recompute()
                    self.save()
                return
        self.data.setdefault("actual", []).append({
            "node": base,
            "id": str(node_id),
            "status": "skipped" if str(status) == "skipped" else "ran",
            "reason": str(reason or "")[:400],
            "at": time.time(),
        })
        self._recompute()
        self.save()

    # -- REPORT -------------------------------------------------------------
    def summary(self) -> dict:
        d = self.data
        return {"ok": bool(d.get("ok")), "number": d.get("final", ""),
                "expected": d.get("expected_number", ""), "diverged": d.get("first_divergence", ""),
                "match": bool(d.get("match")), "start": d.get("start", ""),
                "graph_gaps": list(d.get("graph_gaps") or [])[:5],
                "outside_graph": [f"{e.get('stage')}: {e.get('reason', '')[:120]}" for e in d.get("outside_graph") or []],
                "skipped": [f"{e.get('node')}: {e.get('reason', '')[:90]}" for e in d.get("actual") or []
                            if e.get("status") == "skipped"]}

    def save(self) -> None:
        self._recompute()
        self.data["written"] = time.strftime("%Y-%m-%dT%H:%M:%S")
        if self.path is not None:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.path.with_suffix(self.path.suffix + f".{os.getpid()}.tmp")
                tmp.write_text(json.dumps(self.data, indent=1), encoding="utf-8")
                tmp.replace(self.path)
            except OSError:
                pass
        _progress(self.summary())

    def finish(self, render_path: str | Path | None = None, fits_path: str | Path | None = None) -> dict:
        self._recompute()
        if render_path:
            rp = Path(render_path)
            side = rp.with_suffix(".trace.json")
            if self.path != side:
                # the sidecar next to THIS render, plus the runner's own path
                try:
                    side.parent.mkdir(parents=True, exist_ok=True)
                    side.write_text(json.dumps(self.data, indent=1), encoding="utf-8")
                except OSError:
                    pass
            if self.path is None:
                self.path = side
        self.save()
        if render_path:
            apply_headers(render_path, self.summary())
        if fits_path:
            apply_headers(fits_path, self.summary())
        return self.summary()


# ── the graph check (owner 2026-12-11: "Shouldn't the pictures JSON expose that the step is not running?") ──
# The order/number check above cannot see a node that is ON in the graph but whose switch never reached the renderer
# (star_gaia 12-10..12-11: stamped "skipped: Star colour from Gaia off" on every render, while the trace said only
# "expected shrink at 30" -- a check that always failed).  This compares the graph's LITERAL params of every skipped
# node with the renderer's PARSED arguments -- not the recipe code that dropped them, so it cannot share that blind spot.
_GRAPH_CACHE: dict = {}


def _graph(name: str) -> dict:
    p = ROOT / "data" / "user_pipelines.json"
    try:
        key = (name, p.stat().st_mtime)
        if key not in _GRAPH_CACHE:
            allp = json.loads(p.read_text(encoding="utf-8"))
            _GRAPH_CACHE.clear()
            _GRAPH_CACHE[key] = (allp.get(name) or {}).get("graph") or (allp.get("builtin") or {}).get("graph") or {}
        return _GRAPH_CACHE[key]
    except (OSError, ValueError):
        return {}


def _on(v) -> bool | None:
    """True = the value switches something on, False = off, None = not a switch-like value."""
    if isinstance(v, bool):
        return v
    if v is None:
        return False
    s = str(v).strip().lower()
    if s in ("", "off", "false", "none", "no", "\u2014"):
        return False
    if s in ("on", "true", "yes"):
        return True
    try:
        return float(s) != 0
    except ValueError:
        return None


def graph_gaps(data: dict, graph: dict) -> list[str]:
    """Skipped nodes the graph has ON whose switch the run did not get, unless the run set that flag on purpose."""
    run = data.get("run_args") or {}
    if not run or not graph:
        return []
    over = set(data.get("overrides") or [])
    byid = {n.get("id"): n for n in graph.get("nodes") or []}
    skipped = {e.get("node"): e.get("reason", "") for e in data.get("actual") or [] if e.get("status") == "skipped"}
    gaps = []
    for nid in data.get("expected") or []:
        base = node_base(nid)
        if base not in skipped:
            continue
        for p in (byid.get(nid) or {}).get("params") or []:
            if not (isinstance(p, list) and p and isinstance(p[0], str) and p[0].startswith("--")):
                continue
            k, v = p[0], (p[1] if len(p) > 1 else True)
            kind = str(p[2]) if len(p) > 2 else ""
            if kind.startswith("fork:") or k in over or k not in run or re.search(r"^--(skip-|no-)|-off$", k):
                continue
            if _on(v) is True and _on(run[k]) is False:
                gaps.append(f"{base}: the graph has {k} {v} but the run got {run[k]!r} -- skipped ({skipped[base]})")
    return gaps


def note_run(pipeline: str, family: str, overrides: list[str]) -> None:
    """Which pipeline and class the run follows, and the flags it sets on purpose (excluded from the graph check)."""
    t = _load()
    if t is not None:
        t.data.update(pipeline=str(pipeline), family=str(family), overrides=sorted(set(map(str, overrides))))
        t.save()


def record_args(args: dict) -> None:
    """The renderer's parsed arguments (defaults included), merged over earlier passes (1x tone pass, 2x pass)."""
    t = _load()
    if t is not None:
        ok = {k: v for k, v in args.items() if isinstance(v, (bool, int, float, str)) or v is None}
        t.data.setdefault("run_args", {}).update(ok)
        t.save()


def note_outside(stage: str, reason: str) -> None:
    """A stage that changed the picture but is not a node of the graph (owner 2026-12-11: "each are honest where it runs
    through"). Listed in the trace, its summary and the JPEG comment; it does not change ok (the graph check)."""
    t = _load()
    if t is not None:
        lst = t.data.setdefault("outside_graph", [])
        if not any(e.get("stage") == stage for e in lst):
            lst.append({"stage": str(stage), "reason": str(reason)[:400], "at": time.time()})
            t.save()


# ── process/runner glue ─────────────────────────────────────────────────────
def _env_path() -> Path | None:
    p = os.environ.get(ENV, "").strip()
    return Path(p) if p else None


def _load() -> Trace | None:
    p = _env_path()
    if p is None:
        return None
    t = Trace.load(p)
    if t is None:
        return None
    t.path = p
    return t


def current() -> Trace | None:
    """The trace this process/run is writing, or None when no runner asked for one."""
    return _load()


def begin(seed: str, expected_ids_: list[str], path: str | Path | None = None) -> Trace:
    """Start a trace and make it the inherited one (ASIP_NODE_TRACE)."""
    p = Path(path) if path else None
    t = Trace(seed, list(expected_ids_ or []), p)
    os.environ[ENV] = str(p) if p else ""
    t.save()
    return t


def attach(seed: str, expected_ids_: list[str], path: str | Path | None = None) -> Trace:
    """Load the inherited trace if there is one, else start it.  Never loses earlier stamps."""
    t = _load()
    if t is not None:
        return t
    p = Path(path) if path else None
    if p is not None:
        t = Trace.load(p, seed, expected_ids_)
        if t is not None:
            t.path = p
            os.environ[ENV] = str(p)
            return t
    return begin(seed, expected_ids_, p)


def attach_for_preset(seed: str, preset: str, path: str | Path | None = None) -> Trace:
    _name, ids = expected_for_preset(preset)
    return attach(seed, ids, path)


def node_enabled(node_id: str) -> bool:
    t = _load()
    if t is None:
        return False
    b = node_base(node_id)
    return any(node_base(x) == b for x in t.data.get("expected") or [])


def stamp(node_id: str, status: str = "ran", reason: str = "") -> None:
    t = _load()
    if t is not None:
        t.stamp(node_id, status, reason)


def stamp_if(node_id: str, status: str = "ran", reason: str = "") -> bool:
    """Stamp when this node is enabled on the traced branch; return whether it was stamped."""
    if not node_enabled(node_id):
        return False
    stamp(node_id, status, reason)
    return True


def skip(node_id: str, reason: str) -> bool:
    return stamp_if(node_id, "skipped", reason)


def finish(render_path: str | Path | None = None, fits_path: str | Path | None = None) -> dict | None:
    t = _load()
    return t.finish(render_path, fits_path) if t is not None else None


# ── the report on the image ─────────────────────────────────────────────────
def apply_headers(path: str | Path, summary: dict) -> bool:
    """NODETRACE / NODEOK into a JPEG comment or a FITS header.  Pixels are never touched."""
    p = Path(path)
    if not p.exists():
        return False
    try:
        if p.suffix.lower() in (".jpg", ".jpeg"):
            text = f"ASIP NODETRACE {summary.get('number', '')} NODEOK {'T' if summary.get('ok') else 'F'}"
            div = str(summary.get("diverged") or "")
            if div:
                text += f" NODEDIVERGED {div}"
            if summary.get("outside_graph"):
                text += " OUTSIDEGRAPH " + " | ".join(summary["outside_graph"])
            return _set_jpeg_comment(p, text)
        if p.suffix.lower() in (".fits", ".fit", ".fts"):
            from astropy.io import fits
            fits.setval(str(p), "NODETRACE", value=str(summary.get("number") or ""),
                        comment="ASIP node trace: final number (pipeline/node_trace.py)")
            fits.setval(str(p), "NODEOK", value="T" if summary.get("ok") else "F",
                        comment="ASIP node trace: pipeline nodes matched the graph")
            fits.setval(str(p), "NODEEXP", value=str(summary.get("expected") or ""),
                        comment="ASIP node trace: number the graph expects")
            return True
    except Exception:                                          # noqa: BLE001 -- a report never breaks a render
        return False
    return False


def _set_jpeg_comment(path: Path, text: str) -> bool:
    """Insert one COM marker after SOI, dropping an older one.  The entropy-coded scan is untouched."""
    b = path.read_bytes()
    if not b.startswith(b"\xff\xd8"):
        return False
    seg = text.encode("utf-8", "replace")[:60000]
    out = bytearray(b"\xff\xd8")
    out += b"\xff\xfe" + (len(seg) + 2).to_bytes(2, "big") + seg
    i = 2
    while i + 1 < len(b):
        if b[i] != 0xFF:
            out += b[i:]
            break
        m = b[i + 1]
        if m == 0xDA:                                      # start of scan: copy the rest verbatim
            out += b[i:]
            break
        if m in (0xD8, 0xD9) or 0xD0 <= m <= 0xD7:
            out += b[i:i + 2]
            i += 2
            continue
        if i + 4 > len(b):
            out += b[i:]
            break
        n = int.from_bytes(b[i + 2:i + 4], "big")
        if m != 0xFE:                                      # drop old comments, keep every other segment
            out += b[i:i + 2 + n]
        i += 2 + n
    try:
        atomic_write_bytes(path, bytes(out))          # the shipped JPEG: never left half-rewritten
        return True
    except OSError:
        return False


# ── the app ─────────────────────────────────────────────────────────────────
def _progress(summary: dict) -> None:
    """Put the live summary where the System Actions render panel already reads (best effort)."""
    tid = os.environ.get("ASIP_TRACE_PROGRESS_TID", "").strip()
    if not tid:
        return
    try:
        sys.path.insert(0, str(ROOT / "pipeline"))
        import progress
        progress.trace(tid, summary)
    except Exception:                                          # noqa: BLE001
        pass


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="show a trace sidecar, or the numbers for a seed")
    ap.add_argument("trace", nargs="?")
    ap.add_argument("--seed", default="")
    ap.add_argument("--nodes", default="", help="comma-separated node ids")
    a = ap.parse_args()
    if a.trace:
        d = json.loads(Path(a.trace).read_text(encoding="utf-8"))
        print(json.dumps({k: d.get(k) for k in ("seed", "start", "final", "expected_number", "match",
                                                "first_divergence", "expected", "actual")}, indent=1))
    else:
        nids = [x for x in a.nodes.split(",") if x]
        s = start_number(a.seed)
        print(json.dumps({"seed": a.seed, "start": s, "expected": expected(s, nids),
                          "chain": chain(a.seed, nids)}, indent=1))
