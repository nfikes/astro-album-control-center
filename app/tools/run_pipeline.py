#!/usr/bin/env python3
"""Run the pipeline on one target with full control, into its own folder -- never production (owner 2026-12-03:
"The APP itself should have its own API to be able to run Pipelines on images with full control").
The app starts this as a job (serve.py POST /run-pipeline), so it lives in the app's process tree, not in a Claude
Code shell that the memory reaper may stop. Every pipeline flag can be passed (they win over the plan), and the
stack can be redone in scratch with the Stack node's controls.
    python tools/run_pipeline.py <target> [--restack] [--stop-at STAGE] [--job ID]
                                 -- <pipeline flags>
Writes experiments/app_runs/<job>/: <target>.jpg (and, with --restack, the master), run.log, status.json
({"state": queued|running|done|failed, "line": ..., "out": ...})."""
from __future__ import annotations

import argparse
import os
import numpy as np
import contextlib
import io
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "pipeline"), str(ROOT / "src"), str(ROOT / "tools"), str(ROOT / "experiments" / "cloud_weighting")]
import node_trace as NT
RUNS = ROOT / "experiments" / "app_runs"


CACHE = RUNS / "_cache"
# owner 2026-12-10 storage cap: the cache had no size limit and kept every superseded split ("set aside, never
# deleted") -- 84 GB, 53 new splits in three days. It is held to CACHE_BUDGET now, least recently USED first (a hit
# touches key.txt); tools/storage_report.py RENDER_ROOM reserves this much beside the durable data.
CACHE_BUDGET = 20e9
CACHE_IN_USE_S = 600                                    # touched this recently = another process may be reading it
PRE_SPLIT = {"bgext", "pcc", "sky_colour", "denoise", "n2n", "stretch_prep", "stretch", "starnet"}


@contextlib.contextmanager
def _tempdir(prefix: str, parent: Path):
    """A temporary run folder whose cleanup never turns a finished run red.

    Created with Path.mkdir, not tempfile.mkdtemp: under the session's file
    sandbox a mkdtemp folder can be created but its children are then denied
    (WinError 5), while an ordinary mkdir inherits the workspace ACL and works.

    Python 3.13's TemporaryDirectory(ignore_cleanup_errors=True) still raises
    on Windows when resetting permissions of a locked folder (WinError 5,
    observed after a valid per-filter stack).  The renders are already written
    at that point, so cleanup is best-effort: rmtree(ignore_errors=True).
    """
    td = parent / f"{prefix}{os.getpid()}_{time.time_ns() // 1_000_000}"
    td.mkdir(parents=True)
    try:
        yield str(td)
    finally:
        if os.environ.get("ASIP_KEEP_WORK") != "1":   # 12-12 diagnosis: keep every stage's file to find where a feature dies
            shutil.rmtree(td, ignore_errors=True)


KEEP_SUFFIXES = (".log", ".ssf", ".txt", ".json")    # a run's record of what happened: never scratch


def drop_scratch(w: Path) -> float:
    """Remove a run's W_<id> work folder except its logs; returns the GB freed. Best-effort (a locked file stays)."""
    freed = 0
    for f in sorted(w.rglob("*"), key=lambda x: -len(x.parts)):
        try:
            if f.is_file() and f.suffix.lower() not in KEEP_SUFFIXES:
                freed += f.stat().st_size
                f.unlink()
            elif f.is_dir() and not any(f.iterdir()):
                f.rmdir()
        except OSError:
            pass
    return freed / 1e9


def sweep_dead_scratch(this_job: Path) -> None:
    """12-12: failed and killed renders had left 319 GB of W_<id> re-stack scratch here (a killed process cannot clean
    up after itself), and the next M 31 restack was refused for disk. Before a run starts, free the work folders of
    every OTHER run whose status is failed or stopped, or says running while no live run_pipeline.py names its job.
    Finished runs keep theirs (stage images may be read from them)."""
    try:
        import psutil
        live = set()
        for pr in psutil.process_iter(["cmdline"]):
            cl = pr.info.get("cmdline") or []
            if any("run_pipeline.py" in str(x) for x in cl) and "--job" in cl:
                i = cl.index("--job")
                if i + 1 < len(cl):
                    live.add(cl[i + 1])
    except Exception:                                      # noqa: BLE001 -- cannot tell who is alive: touch nothing
        return
    total = 0.0
    for w in RUNS.glob("*/W_*"):
        job = w.parent
        if job == this_job or job.name in live or not w.is_dir():
            continue
        try:
            state = json.loads((job / "status.json").read_text(encoding="utf-8")).get("state")
        except (OSError, ValueError):
            continue
        if state == "running":                               # a run started without --job: trust a recent log
            last = max((f.stat().st_mtime for f in (job / "status.json", job / "run.log") if f.exists()), default=0)
            if time.time() - last < 3 * 3600:
                continue
        if state in ("failed", "stopped", "running"):        # running here = nobody is running it
            total += drop_scratch(w)
    if total > 0.5:
        print(f"  freed {total:.0f} GB of scratch left by failed / stopped / dead runs", flush=True)


def stack_key(target: str, subs: int = 0, cloud_power: float = 0.0,
              sky_waves: float = 0.0, filter: str = "all") -> str:
    """The stack cache key.

    The default MUST stay the exact string every existing cached master was
    written under (``<target>|subs=0|cp=0.0|stack-v9``), so a code change never
    invalidates one.  A per-filter stack adds ``|filter=<F>`` and therefore
    can never be mistaken for -- or overwrite -- the mixed production cache.
    """
    key = f"{target}|subs={subs}|cp={cloud_power}|stack-v9"
    if os.environ.get("ASIP_STACK_BATCH_MAX"):           # a forced-batch A/B stack is never the normal one
        key += f"|batchmax={os.environ['ASIP_STACK_BATCH_MAX']}"
    if sky_waves > 0:
        key += f"|sw={sky_waves:g}"
    if str(filter or "all").lower() != "all":
        key += f"|filter={str(filter).upper()}"
    return key


def split_tag(target: str) -> str:
    """'|split=<base>+<supp>' when Filter split will build a supplement for this target, else '' (the key stays the
    one every cached master was written under). 2026-12-10: without it, a split run found the older unsplit master
    under the same key, reused it, and M 31 rendered with no LP layer (fc=off) after the LP supply was fixed."""
    try:
        import filter_split as FS
        import pipelines as P
        t = P.TARGETS[target]
        s = FS.plan(t, [q.name for q in (ROOT / "siril" / target / "subs").glob("*.fit")])
        return f"|split={s['base']}+{s['supp']}" if s.get("supp") else ""
    except Exception:                                   # noqa: BLE001 -- unreadable: the old key
        return ""


def _lpcs_key(preset: str) -> str:
    """Continuum subtraction / Galaxy light correction state for the split key (12-11 nodes)."""
    try:
        import continuum_subtraction as _CS
        return _CS.cache_key(preset)
    except Exception as e:                                   # noqa: BLE001 -- unknown = never reuse
        return f"unreadable {type(e).__name__}"


def _ckey(kind: str, key: str) -> Path:
    import hashlib
    return CACHE / kind / hashlib.sha1(key.encode("utf-8")).hexdigest()[:16]


def pin_at(tid: str, when: float | None = None) -> str:
    """The pin's frame name in force at `when` (epoch seconds; None = now). tools/choose_pin.py renames the replaced pin
    to reference_frame.txt.bak-YYYYMMDD-HHMMSS, so the pin at a past time is the oldest backup made after it."""
    d = ROOT / "siril" / tid
    rd = lambda p: p.read_text(encoding="utf-8").split("#")[0].strip()      # noqa: E731
    if when is not None:
        for b in sorted(d.glob("reference_frame.txt.bak-*")):
            try:
                made = time.mktime(time.strptime(b.name.split(".bak-", 1)[1], "%Y%m%d-%H%M%S"))
            except ValueError:
                continue
            if made > when:
                return rd(b)
    cur = d / "reference_frame.txt"
    return rd(cur) if cur.exists() else ""


def cache_get(kind: str, key: str) -> str | None:
    """A saved stack (kind 'stacks': its master) or split (kind 'splits': its work folder), or None."""
    d = _ckey(kind, key)
    item = d / ("master.fits" if kind == "stacks" else "work")
    if kind == "splits" and item.exists() and not any(item.glob("*full_bgext.fits")):
        return None                                     # saved before 12-03's fix: no bgext inside -- not reusable
    if not ((d / "key.txt").exists() and item.exists()):
        return None
    try:
        os.utime(d / "key.txt")                         # last used: what prune_cache keeps
    except OSError:
        pass
    return str(item)


def _own_bytes(d: Path) -> int:
    """Bytes deleting d would free (a hard-linked file frees nothing)."""
    n = 0
    for dp, _dn, fn in os.walk(d):
        for f in fn:
            try:
                st = os.stat(os.path.join(dp, f))
            except OSError:
                continue
            if st.st_nlink == 1:
                n += st.st_size
    return n


def prune_cache(budget: float = CACHE_BUDGET, apply: bool = True) -> list[tuple[Path, int, str]]:
    """Hold the run cache to `budget`: set-aside copies (.stale/.pre-) and half-written folders (.tmp, a day old)
    go first, then the least recently used entries. Anything touched in the last CACHE_IN_USE_S is kept.
    Returns [(folder, bytes, why)] of what was (or, with apply=False, would be) removed."""
    import re
    now, out, live = time.time(), [], []
    for kind in ("stacks", "splits"):
        base = CACHE / kind
        if not base.is_dir():
            continue
        for e in base.iterdir():
            if not e.is_dir():
                continue
            try:
                age = now - max((e / "key.txt").stat().st_mtime if (e / "key.txt").exists() else 0, e.stat().st_mtime)
            except OSError:
                continue
            if age < CACHE_IN_USE_S:
                continue
            if re.fullmatch(r"[0-9a-f]{16}", e.name) is None:
                if ".tmp" in e.name and age < 86400:
                    continue
                out.append((e, _own_bytes(e), "set aside"))
            elif not (e / "key.txt").exists() or _usable(kind, e) is None:
                out.append((e, _own_bytes(e), "unusable"))
            else:
                live.append((age, e, _own_bytes(e), kind))
    total = sum(x[2] for x in live)
    # Splits go before stacks (12-12): a stack master is 82-327 MB but costs a full restack to rebuild (M 8: 62 GB of
    # registered frames, ~1 h); a split is ~1-2 GB and costs minutes. Plain LRU let the 19-target regen push M 8's
    # and M 31's stacks out, so the next test render of either restacked from scratch.
    for age, e, b, _k in sorted(live, key=lambda x: (x[3] == "stacks", -x[0])):   # splits first, oldest use first
        if total <= budget:
            break
        out.append((e, b, f"least recently used ({age / 86400:.1f} d)"))
        total -= b
    if apply:
        for e, _b, _w in out:
            shutil.rmtree(e, ignore_errors=True)
    return out


def _usable(kind: str, d: Path) -> str | None:
    """cache_get's test on a folder, without touching it."""
    item = d / ("master.fits" if kind == "stacks" else "work")
    if kind == "splits" and item.exists() and not any(item.glob("*full_bgext.fits")):
        return None
    return str(item) if item.exists() else None



def cache_put(kind: str, key: str, src: Path) -> str:
    """Save a stack's master or a split's work folder for the next step (written aside, then renamed: two sides
    finishing together never read half a folder)."""
    d = _ckey(kind, key)
    if (d / "key.txt").exists():
        if cache_get(kind, key):
            return cache_get(kind, key)
        os.replace(d, d.with_name(d.name + f".stale{int(time.time())}"))   # set aside, never deleted
    tmp = d.with_name(d.name + f".tmp{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    if kind == "stacks":
        shutil.copy2(src, tmp / "master.fits")
        side = src.with_suffix(".subs.json")
        if side.exists():                               # what the master actually holds (its true filter)
            shutil.copy2(side, tmp / "master.subs.json")
        try:                                            # Filter split's supplement set travels with its master
            import filter_split as FS
            for f in FS.FILTERS:
                for _k, p in FS.supp_paths(src, f).items():
                    if p.exists():
                        shutil.copy2(p, FS.supp_paths(tmp / "master.fits", f)[_k])
        except Exception as ex:                          # noqa: BLE001 -- a cache copy never fails the stack
            print(f"  supplement cache copy skipped: {ex}")
    else:
        shutil.copytree(src, tmp / "work", ignore=shutil.ignore_patterns("ss_*", "stages"))
    (tmp / "key.txt").write_text(key, encoding="utf-8")
    try:
        os.replace(tmp, d)
    except OSError:                                     # the other side saved it first
        shutil.rmtree(tmp, ignore_errors=True)
    got = cache_get(kind, key) or str(src)
    try:
        prune_cache()                                   # the new entry was just touched: it is never the one evicted
    except Exception as ex:                             # a full cache must never fail the run that filled it
        print(f"  cache prune skipped: {ex}")
    return got


def pre_split_flags(extra: list[str]) -> list[str] | None:
    """The flags that change anything BEFORE the star split (those nodes' own flags, with values); None when a flag
    belongs to no known node -- then nothing is reused."""
    rec = json.loads((ROOT / "data" / "pipeline_recipe.json").read_text(encoding="utf-8"))
    pre, known = set(), set()
    for f in rec["families"].values():
        for n in f["nodes"]:
            fl = {str(p[0]) for p in (n.get("params") or []) if p and str(p[0]).startswith("--")}
            known |= fl
            if n["id"] in PRE_SPLIT:
                pre |= fl
    out, i = [], 0
    while i < len(extra):
        x = extra[i]
        if x.startswith("--"):
            v = extra[i + 1] if i + 1 < len(extra) and not extra[i + 1].startswith("--") else ""
            if x not in known and x != "--no-supersample":
                return None
            if x in pre:
                out.append(f"{x} {v}".strip())
            i += 2 if v else 1
        else:
            i += 1
    return sorted(out)


def _stage_snapshots(a, out: Path) -> None:
    """Full-size finisher snapshots (12 x ~43 MB per render) only when a stage picture was asked for (--stop-at, the
    only reader: stage_picture). 12-11: every render wrote them -- 490 of a render folder's 492 MB, 150 GB of
    experiments/app_runs with 127 GB free while a 20-hour tuning queue ran."""
    if a.stop_at:
        os.environ["STAGE_FULL_DIR"] = str(out / "stages")
    else:
        os.environ.pop("STAGE_FULL_DIR", None)


def pipeline_slug(name: str) -> str:
    """The folder a pipeline's stage images live in; web/pipeline_nodes.js pipeSlug() is the same rule."""
    import re
    return re.sub(r"[^a-z0-9]+", "_", str(name or "builtin").lower()).strip("_") or "builtin"


def _stage_images(tid: str, work: Path, final: Path, job: str) -> None:
    """Every stage's image of THIS render (tools/stage_previews.make, the same maker the Today view uses), written to
    data/stage_previews_pipe/<pipeline>/ while the run's work folder still exists. Never fails the render."""
    try:
        sys.path.insert(0, str(ROOT / "tools"))
        import stage_previews as SP
        if os.environ.get("STAGE_TRUTH") == "1":      # whenever the module was first imported: truth mode now
            SP.TRUTH, SP.LONG = True, 1600
        pipe = os.environ.get("ASIP_PIPELINE", "") or "builtin"
        name = Path(pipe).stem if pipe.lower().endswith(".json") else pipe
        SP.PLAN, SP.OUT_ROOT = False, ROOT / "data" / "stage_previews_pipe" / pipeline_slug(name)
        bg = work / f"{tid}full_bgext.fits"
        SP.make(tid, label=f"{tid}full", work=work, final=final, bgext=bg if bg.exists() else None,
                remade=f"rendered with {name} by the app (experiments/app_runs/{job}); not the album's render")
        for line in _asip3_stage_images(SP, tid, work, f"{tid}full"):
            print("  " + line, flush=True)
        print(f"  stage images: {SP.OUT_ROOT.relative_to(ROOT) / tid}", flush=True)
    except Exception as e:                                     # noqa: BLE001
        print(f"  stage images not made ({type(e).__name__}: {e})", flush=True)


# ASIP 3's own nodes (owner 2026-12-12: "when I load in M8 I can't figure out where those leopard spots come from
# because it looks like the images are from an older pipeline"): tools/stage_previews.py knows the old chain's stages
# only, so the nodes ASIP 3 added showed no picture of their own -- above all the Dual-band node, whose layer Tone
# solve composes. Their outputs are saved here while the run's work folder still exists (it is cleared afterwards).
# (key, file in the work folder, title, what it shows); the editor maps the key to its node (web/pipeline_nodes.js).
ASIP3_STAGES = [
    ("dualband_A", "{label}_dualband_A.fits", "Dual-band layer (as placed)",
     "The Dual-band node's own output: the hydrogen / oxygen colour layer it hands to Tone solve's linear socket, "
     "before it is composed into the picture. Colour pools or specks here are this node's. One brightness curve "
     "for all three channels, so the colour is as the node made it."),
]


def _asip3_stage_images(SP, tid: str, work: Path, label: str) -> list[str]:
    import json
    import numpy as np
    d = SP.OUT_ROOT / tid
    ix = d / "index.json"
    if not ix.exists():
        return ["ASIP 3 node images: no index.json to add to"]
    idx = json.loads(ix.read_text(encoding="utf-8"))
    said = []
    curve = {}
    try:
        import importlib.util
        _sp = importlib.util.spec_from_file_location("linear_socket", ROOT / "pipeline" / "linear_socket.py")
        LS = importlib.util.module_from_spec(_sp)
        _sp.loader.exec_module(LS)
        curve = LS.read_curve(work / f"{label}_stretched.fits.curve.json") or {}
    except Exception as e:                                        # noqa: BLE001 -- falls back to a levelled view
        said.append(f"ASIP 3 node images: Stretch curve not read ({type(e).__name__}: {e})")

    def _shown_linear(x, spec):
        if spec:
            return LS.apply_stretch(np.clip(x, 0, None), spec), "through the Stretch node's recorded curve"
        lo = float(np.percentile(x.mean(axis=-1), 0.5))
        hi = float(np.percentile(x.max(axis=-1), 99.8))
        y = np.clip((x - lo) / max(hi - lo, 1e-9), 0, None)
        return np.arcsinh(y * 40) / np.arcsinh(40), "levelled (no Stretch curve recorded)"

    for i, (key, pat, title, does) in enumerate(ASIP3_STAGES):
        p = work / pat.format(label=label)
        idx["stages"] = [s for s in idx["stages"] if s.get("key") != key]
        if not p.exists():
            said.append(f"ASIP 3 node image {key}: not made by this run ({p.name} absent)")
            continue
        rgb = SP.small(SP.read_fits(p))
        # A is LINEAR on the main chain's scale, sky pedestal included: shown the way Tone solve sees it, through
        # the Stretch node's recorded curve (a plain arcsinh with no black point turned the pedestal white, 12-12)
        disp, how = _shown_linear(rgb, curve)
        f = f"{60 + i:02d}_{key}.jpg"
        kb = SP.to_jpeg(disp, d / f) // 1024
        neg = float((rgb < -1e-4).mean())
        idx["stages"].append({"key": key, "title": title, "does": does, "file": f, "kb": kb,
                              "note": SP.balance(np.clip(rgb, 1e-6, None))
                              + (f" \u00b7 {100 * neg:.1f}% of pixels negative (shown as black)" if neg > 0.001 else ""),
                              "source": str(p), "shown": how})
        said.append(f"ASIP 3 node image {key}: {f} ({kb} KB, {how})")
        main = work / f"{label}_pccden.fits"
        if key == "dualband_A" and main.exists():
            # the node's own change: A minus the main linear frame, both through the same curve; grey = no change.
            # Where this map is spotted, the spots are the Dual-band node's; where it is smooth, they come from
            # elsewhere (the leopard-spot hunt, owner 12-12).
            m = SP.small(SP.read_fits(main))
            if m.shape == rgb.shape:
                dm, _ = _shown_linear(m, curve)
                ch = disp - dm
                g = float(np.percentile(np.abs(ch), 99.5)) or 1e-6
                f2 = f"{61 + i:02d}_dualband_change.jpg"
                kb2 = SP.to_jpeg(np.clip(0.5 + 0.5 * ch / g, 0, 1), d / f2) // 1024
                idx["stages"] = [s_ for s_ in idx["stages"] if s_.get("key") != "dualband_change"]
                idx["stages"].append({"key": "dualband_change", "title": "Dual-band change (what the node adds)",
                                      "does": "The Dual-band layer minus the main picture, both through the Stretch "
                                              "node's curve: grey = no change, lighter = added, darker = taken away "
                                              f"(scaled so the strongest 0.5% of changes reach full range: {g:.3f}).",
                                      "file": f2, "kb": kb2, "note": f"\u00b199.5% change {g:.3f} of full range",
                                      "source": str(p)})
                said.append(f"ASIP 3 node image dualband_change: {f2} ({kb2} KB)")
    ix.write_text(json.dumps(idx, indent=1, ensure_ascii=False), encoding="utf-8")
    return said


_RENDERER = ROOT / "pipeline" / "presets" / "run_galaxy_protected.py"
# read before the split but only plumbing (paths of this run) or handled elsewhere (the 2x pass runs from the 1x split
# and is never cached: copies skip ss_*)
_SPLIT_PLUMBING = {"work", "out", "input_fits", "wcs_from", "subs_dir", "label", "reuse_split", "supersample",
                   "end_at", "no_stage_previews", "ra", "dec"}
_SPLIT_CODE = ("pipeline/presets/run_galaxy_protected.py", "pipeline/presets/protected_stretch.py",
               "pipeline/presets/clip_repair.py", "pipeline/presets/sky_colour.py", "pipeline/presets/starnet_rule.py",
               "pipeline/presets/zone_lift.py", "pipeline/presets/galaxy_protected_a.ssf",
               "pipeline/presets/galaxy_protected_b.ssf", "pipeline/astap_presolve.py", "pipeline/osc_sensor.py",
               # 2026-12-13: the filter nodes run before the split (inside bgext); a fix to one must not reuse a split
               # its broken version made (the knot gate's saturated-core layer was cached under the same settings)
               "pipeline/filter_conditioner.py", "pipeline/filter_combine.py", "pipeline/continuum_subtraction.py",
               "pipeline/galaxy_light_correction.py", "pipeline/dualband_taps.py")


# a helper that runs before the split only under a setting: its reads count only when that setting is on
_HELPER_GUARD = {"freeze_production_tone": "n2n_ckpt"}           # `if a.n2n_ckpt: freeze_production_tone(a, ...)`


def _pre_split_dests() -> tuple[set[str], dict[str, set[str]]]:
    """The renderer settings main() reads BEFORE its reuse-split branch ends, from the renderer's own source -- so a
    new flag can never be missed by a hand-kept list. Returns (always, {guard setting: the extra reads of a helper
    that runs only under it}); a helper with no known guard counts always."""
    import re
    src = _RENDERER.read_text(encoding="utf-8").splitlines()
    m0 = next(i for i, ln in enumerate(src) if ln.startswith("def main("))
    r0 = next(i for i in range(m0, len(src)) if src[i].strip() == "if not a.reuse_split:")
    ind = len(src[r0]) - len(src[r0].lstrip())
    end = next(i for i in range(r0 + 1, len(src))
               if src[i].strip() and not src[i].lstrip().startswith("#") and len(src[i]) - len(src[i].lstrip()) <= ind)
    region = "\n".join(src[m0:end])
    used = set(re.findall(r"\ba\.([a-z_0-9]+)", region))
    guarded: dict[str, set[str]] = {}
    # helpers handed `a` before the split read settings too; supersample_render only re-launches this renderer,
    # whose own split is keyed the same way
    text = "\n".join(src)
    for fn in set(re.findall(r"\b([a-z_][a-z_0-9]*)\(a\b", region)) - {"supersample_render"}:
        m = re.search(rf"^def {fn}\(a\b.*?(?=^def |^[A-Za-z_])", text, re.S | re.M)
        if m:
            reads = set(re.findall(r"\ba\.([a-z_0-9]+)", m.group(0))) - _SPLIT_PLUMBING
            if fn in _HELPER_GUARD:
                guarded.setdefault(_HELPER_GUARD[fn], set()).update(reads)
            else:
                used |= reads
    return used - _SPLIT_PLUMBING, guarded


def split_settings(t, extra: list[str]) -> list[str]:
    """Every setting that shapes the saved star split, as the renderer will parse it: the chosen pipeline's graph, the
    plan and the target's own settings (pipelines.condition_knobs, the same call condition() makes) plus this run's
    flags; the pre-split nodes' pins; and a hash of the code that makes the split. Post-split knobs (saturation, the
    dual-band boost, Gaia ...) stay out, so the tuner's variants reuse one split (owner 2026-12-11: speed, no glitches)."""
    import hashlib
    import pipelines as P
    sys.path.insert(0, str(ROOT / "pipeline" / "presets"))
    import run_galaxy_protected as RG
    with contextlib.redirect_stdout(io.StringIO()):
        _k, knobs = P.condition_knobs(t)
    parser = RG.build_parser()
    a, unknown = parser.parse_known_args(["--label", "x", "--work", "w", "--out", "o", "--ra", "0", "--dec", "0",
                                          *knobs, *extra])   # (placeholders: plumbing, not in the key)
    want, guarded = _pre_split_dests()
    for g, reads in guarded.items():
        if getattr(a, g, None):
            want |= reads
    opt = {x.dest: x.option_strings[0] for x in parser._actions if x.option_strings}
    out = [f"{opt[d]}={getattr(a, d)!r}" for d in sorted(want) if d in opt and hasattr(a, d)]
    out += [f"unparsed:{u}" for u in unknown]           # a flag the renderer does not know: kept, never guessed away
    try:
        import node_settings as NS
        pins = NS.load()
        out += [f"pin:{k}={json.dumps(pins[k], sort_keys=True)}" for k in sorted(PRE_SPLIT) if pins.get(k)]
    except Exception:                                   # noqa: BLE001
        pass
    h = hashlib.sha1()
    for rel in _SPLIT_CODE:
        p = ROOT / rel
        h.update(p.read_bytes() if p.exists() else rel.encode())
    out.append(f"code={h.hexdigest()[:12]}")
    # 2026-12-13 (StarNet 2.5.4 -> 2.6.2, owner: "sure upgrade starnet"): the split is StarNet's output, so the exe that
    # made it is part of what it depends on; without this an upgraded StarNet kept serving 2.5.4 starless layers
    try:
        import config as _cfg
        out.append(f"starnet={Path(_cfg.STARNET_EXE).parent.name or 'none'}")
    except Exception:                                   # noqa: BLE001
        out.append("starnet=?")
    return out


def stack_picture(master: Path, out: Path, tid: str, preview: float) -> Path:
    """The stacked master as a picture, through ONE FIXED display stretch (the same numbers for every run, so two
    stacks compare by their real levels; a per-image stretch would hide exactly the difference being tested)."""
    import cv2
    from astropy.io import fits
    d = fits.getdata(str(master)).astype(np.float32)
    d = d / 65535.0 if d.max() > 5 else d
    img = np.moveaxis(d, 0, -1)[::-1][..., ::-1] if d.ndim == 3 else np.dstack([d[::-1]] * 3)
    x = np.clip(img / 0.35, 0, 1)                                  # fixed: 0..0.35 linear
    img = np.arcsinh(60 * x) / np.arcsinh(60)
    dst = out / f"{tid}_at_stack.jpg"
    im = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
    if preview > 0:
        k = 640 / max(im.shape[:2])
        if k < 1:
            im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(str(dst))
    return dst


def shrink_fits(p: Path, f: float) -> None:
    """The starting image at a fraction of its size, in place, its WCS scaled with it (CRPIX by f, the pixel scale by
    1/f), so the plate-solved colour calibration still finds its stars."""
    import cv2
    from astropy.io import fits
    with fits.open(str(p)) as hd:
        d, h = hd[0].data.astype(np.float32), hd[0].header.copy()
    planes = d if d.ndim == 3 else d[None]
    small = np.stack([cv2.resize(c, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) for c in planes])
    for k in ("CRPIX1", "CRPIX2"):
        if k in h:
            h[k] = (h[k] - 0.5) * f + 0.5
    for k in ("CDELT1", "CDELT2", "CD1_1", "CD1_2", "CD2_1", "CD2_2"):
        if k in h:
            h[k] = h[k] / f
    for k in ("NAXIS1", "NAXIS2"):
        h.pop(k, None)
    fits.writeto(str(p), small if d.ndim == 3 else small[0], h, overwrite=True)


LINEAR = {"bgext": "{l}_bgext.fits", "pcc": "{l}_pcc.fits", "pccden": "{l}_pccden.fits",
          "stretched": "{l}_stretched.fits", "starless": "starless_{l}_stretched.fits"}


def stage_picture(stage: str, work: Path, out: Path, tid: str) -> Path:
    """The picture where the pipeline is TRUNCATED: a linear/stretch stage from the run's own FITS (linear ones shown
    with a display stretch), a finisher step from its full-size snapshot (STAGE_FULL_DIR)."""
    import cv2
    import numpy as np
    dst = out / f"{tid}_at_{stage}.jpg"
    if stage in LINEAR:
        from astropy.io import fits
        cands = [c for d in (work, work.parent) for c in sorted(d.rglob(LINEAR[stage].format(l=f"{tid}full")))]   # the bgext
        #                                                       file is made beside the work folder, not in it
        if not cands:
            raise RuntimeError(f"no {stage} file in the run")
        d = np.moveaxis(fits.getdata(str(cands[0])).astype(np.float32), 0, -1)[::-1][..., ::-1]
        d = d / 65535.0 if d.max() > 5 else d
        if stage in ("bgext", "pcc", "pccden"):                 # linear: ONE FIXED display stretch (the stack's), so
            x = np.clip(d / 0.35, 0, 1)                         # two runs compare by their real levels (a per-picture
            d = np.arcsinh(60 * x) / np.arcsinh(60)             # stretch hid the difference being tested)
        img = np.clip(d, 0, 1)
    else:
        npy = out / "stages" / f"{stage}.npy"
        if not npy.exists():
            have = sorted(p.stem for p in (out / "stages").glob("*.npy"))
            raise RuntimeError(f"no '{stage}' step; the finisher's steps were: {', '.join(have)}")
        img = np.clip(np.load(str(npy)).astype(np.float32), 0, 1)
    cv2.imencode(".jpg", (img * 255 + 0.5).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(dst))
    return dst


def resolve_pipeline(token: str) -> str:
    """A pipeline name from the app route: exact, or a unique normalised fragment (spaces and
    punctuation are not allowed in /run-pipeline's args, so 'ASIP-experimental' finds the graph)."""
    try:
        allp = json.loads((ROOT / "data" / "user_pipelines.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    if token in allp:
        return token
    norm = lambda s: "".join(ch for ch in str(s).casefold() if ch.isalnum())
    want = norm(token)
    if not want:
        return ""
    exact = [k for k in allp if norm(k) == want]
    if exact:
        return exact[0]
    part = [k for k in allp if want in norm(k)]
    return part[0] if len(part) == 1 else ""


def main() -> int:
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    # A scratch demo graph under experiments/ (never data/user_pipelines.json): --dualband-plan <name> points
    # Condition's ONE pipeline selector at experiments/dualband_taps/<name>.json for this run only.
    demo_plan = False
    if "--dualband-plan" in extra:
        i = extra.index("--dualband-plan")
        nm = str(extra[i + 1]) if i + 1 < len(extra) else ""
        del extra[i:i + 2]
        p = (ROOT / "experiments" / "dualband_taps" / f"{nm}.json").resolve()
        if p.is_file():
            os.environ["ASIP_PIPELINE"] = str(p)
            demo_plan = True
            print(f"  dual-band demo graph: {p.relative_to(ROOT)}", flush=True)
        else:
            print(f"  dual-band demo graph {nm!r} not found: the chosen pipeline stands", flush=True)
    # --test-nodes=a,b after the "--" (the app route puts every flag there): this run only, never the preset's
    for x in [x for x in extra if x.startswith("--test-nodes=")]:
        extra.remove(x)
        os.environ["ASIP_TEST_NODES_ON"] = x.split("=", 1)[1]
        print(f"  TEST nodes on for this run only: {os.environ['ASIP_TEST_NODES_ON']}", flush=True)
    # --stage-images after the "--" (owner 2026-12-12: "load M8 into the pipeline on the APP so I can see every
    # intermediate photo"): this run also leaves every stage's image for the Pipelines view, filed under the pipeline
    # it ran (data/stage_previews_pipe/<pipeline>/<id>/) -- never the production folder the Today view reads
    stage_images = "--stage-images" in extra
    while "--stage-images" in extra:
        extra.remove("--stage-images")
    # --stage-truth (owner 2026-12-13, NGC 6604: "Make sure each picture is truthful so I know where the pastel defect
    # comes from"): lossless finisher steps + full-colour 1600 px stage images. A flag, not an environment variable:
    # renders asked through the app run with the APP's environment, so a caller's STAGE_TRUTH=1 never arrives.
    if "--stage-truth" in extra:
        os.environ["STAGE_TRUTH"] = "1"           # the finisher subprocesses inherit it
    while "--stage-truth" in extra:
        extra.remove("--stage-truth")
    # --keep-work after the "--" (owner 2026-12-13, M 33: "the knots are sort of dark around the edges"): keep this run's
    # work folder (every stage's file) to find the node that makes a defect. A flag for the same reason as --stage-truth:
    # the app's environment, not the caller's, reaches the render. experiments/app_runs/ is git-ignored scratch.
    if "--keep-work" in extra:
        os.environ["ASIP_KEEP_WORK"] = "1"
    while "--keep-work" in extra:
        extra.remove("--keep-work")
    if "--pipeline" in extra:
        i = extra.index("--pipeline")
        nm = str(extra[i + 1]) if i + 1 < len(extra) else ""
        del extra[i:i + 2]
        pick = resolve_pipeline(nm)
        if pick:
            os.environ["ASIP_PIPELINE"] = pick          # the supported child selector for every stage below
            print(f"  pipeline: {pick}", flush=True)
        else:
            print(f"  pipeline {nm!r} not found: the chosen pipeline stands", flush=True)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("target")
    ap.add_argument("--restack", action="store_true", help="redo the stack in scratch first (the Stack node's code)")
    ap.add_argument("--job", default="")
    ap.add_argument("--cloud-power", type=float, default=0.0, help="with --restack: weight ~ clearness^p (0 = the stacker's own)")
    ap.add_argument("--keep-common-sky", default="", help=argparse.SUPPRESS)   # REMOVED 12-06 (shared sky); an app
    #                                         started before then still sends it -- accepted and ignored
    ap.add_argument("--sky-waves", type=float, default=0.0,
                    help="with --restack: each sub's own sky fit detail (0 = the stacker's own, 1.5 waves). 0.5 = a "
                         "tilt only -- Siril's documented degree-1 model for a nebula that fills the frame")
    ap.add_argument("--subs", type=int, default=0, help="with --restack: stack only this many subs, evenly spread over "
                    "the production master's own list (the pin always kept) -- an A/B on a fixed set")
    ap.add_argument("--filter", default="all", choices=("all", "LP", "IRCUT"),
                    help="with --restack: stack only this filter's subs. 'all' (default) is the exact old mixed stack; "
                         "LP/IRCUT add |filter=<F> to the cache key and write that filter into the master's FILTER")
    ap.add_argument("--preview", type=float, default=0.0, help="PREVIEW (Pipeline compare): shrink the starting image to "
                    "this fraction (e.g. 0.25, WCS scaled), render without the 2x pass, return a small JPEG")
    ap.add_argument("--stop-at", default="", help="return the picture at this stage instead of the final render: "
                    "bgext, pcc, pccden, stretched, starless, or a finisher step (tone, blowout, saturation, ...)")
    ap.add_argument("--pipeline", default="", help="pipeline name (or a unique fragment) for this run; the app's "
                    "route passes it after -- as --pipeline <name>")
    ap.add_argument("--test-nodes", default="", help="TEST renders only: turn these OFF nodes on for this one run "
                    "(comma list, e.g. continuum_subtraction,galaxy_light_correction); the graph is not touched. "
                    "A flag, not the environment: the app's /run-pipeline route starts this process in ITS OWN "
                    "environment, so ASIP_TEST_NODES_ON set by the caller never arrived (12-11 M 31 test).")
    a = ap.parse_args(argv)
    if a.test_nodes:
        os.environ["ASIP_TEST_NODES_ON"] = a.test_nodes          # read by the nodes and inherited by every child
        print(f"  TEST nodes on for this run only: {a.test_nodes}", flush=True)
    if a.pipeline:
        pick = resolve_pipeline(a.pipeline)
        if pick:
            os.environ["ASIP_PIPELINE"] = pick
            print(f"  pipeline: {pick}", flush=True)
    bgx = {}                                            # DBE controls (Pipeline compare): --bgext-method / --bgext-waves
    for k in ("--bgext-method", "--bgext-waves", "--bgext-cover", "--bgext-cover-terms", "--bgext-local"):
        if k in extra:
            i = extra.index(k); bgx[k] = extra[i + 1]; del extra[i:i + 2]
    import pipelines as P
    _own = P.DBE_LOCAL_BOXES_TARGETS.get(a.target)      # the photo's own local sky (confirmed 2026-12-14), as if asked for:
    if _own and not bgx:                                # a fresh background and its own cached split; any choice here wins
        bgx["--bgext-local"] = str(_own)
    if "--filter" in extra:                             # the app's /run-pipeline passes stack controls as flags too
        i = extra.index("--filter"); a.filter = extra[i + 1].upper(); del extra[i:i + 2]
    a.filter = str(a.filter or "all").upper()
    if a.filter == "ALL":
        a.filter = "all"
    if a.filter not in ("all", "LP", "IRCUT"):
        ap.error(f"--filter must be all, LP or IRCUT, not {a.filter!r}")
    if a.filter != "all" and not a.restack:
        ap.error("--filter needs --restack")
    if "--sky-waves" in extra:                          # the app's /run-pipeline passes stack controls as flags too
        i = extra.index("--sky-waves"); a.sky_waves = float(extra[i + 1]); del extra[i:i + 2]
    job = a.job or time.strftime("%Y%m%d_%H%M%S") + f"_{a.target}"
    out = RUNS / job
    out.mkdir(parents=True, exist_ok=True)
    st = out / "status.json"

    def say(state: str, line: str, **k) -> None:
        try:
            tr = NT.current()
            if tr is not None:
                k.setdefault("trace", tr.summary())
        except Exception:                                      # noqa: BLE001 -- status never fails a render
            pass
        st.write_text(json.dumps({"state": state, "line": line, "target": a.target,
                                  "args": extra, "restack": a.restack, **k}), encoding="utf-8")

    say("running", "starting")
    sweep_dead_scratch(out)
    log = open(out / "run.log", "w", encoding="utf-8")
    try:
        import pipelines as P
        t = P.TARGETS[a.target]
        try:                                             # fork curve params need the target this run is for
            import pipeline_test as PT
            PT.set_target(a.target, t.preset)
            # owner 12-01 "the pipeline must be exactly what Pipelines shows": the Stack node's own sky fit
            # (e.g. ASIP 3 nebula: --sky-waves 0.01, the milestones' level-only stack) when the run names none
            _sw = PT.stack_setting(t.preset, "--sky-waves") if a.restack and a.sky_waves == 0 else None
            if _sw not in (None, "", 0, "0"):
                a.sky_waves = float(_sw)
                print(f"  stack node: --sky-waves {a.sky_waves:g}", flush=True)
        except Exception:                                # noqa: BLE001 -- a missing hook must not stop a render
            pass
        _pname, _pids = NT.expected_for_preset(t.preset)
        NT.begin(f"{a.target}|{job}", _pids, out / f"{a.target}.trace.json")
        try:                                             # the trace's graph check: which pipeline, and the settings
            NT.note_run(_pname, t.preset,                # this run sets ON PURPOSE (its own args + the target's own)
                        [x for x in [*extra, *(P.PER_TARGET_ARGS.get(a.target) or [])] if str(x).startswith("--")])
        except Exception:                                # noqa: BLE001
            pass
        os.environ["ASIP_TRACE_PROGRESS_TID"] = a.target
        print(f"  node trace: start {NT.start_number(f'{a.target}|{job}')}, {len(_pids)} nodes expected "
              f"from {_pname!r}", flush=True)
        with _tempdir(f"run_{a.target}_", out) as td:
            base = Path(td)
            with contextlib.redirect_stdout(log):
                skey = stack_key(a.target, a.subs, a.cloud_power, a.sky_waves, a.filter) if a.restack else ""
                if skey and a.filter == "all":
                    skey += split_tag(a.target)
                if a.restack and a.filter != "all":
                    print(f"  filter {a.filter}: only its own subs (cache key gains |filter={a.filter})", flush=True)
                cached_master = cache_get("stacks", skey) if a.restack else None
                if cached_master and a.filter == "all":
                    # A cached master built before Filter split knew about the archive has no supplement
                    # beside it; reuse it only when the set the plan needs is there.
                    try:
                        import filter_split as _FS
                        _names = [p.name for p in (ROOT / "siril" / a.target / "subs").glob("*.fit*")]
                        _split = _FS.plan(t, _names)
                        if _split.get("supp") and not _FS.available(Path(cached_master)):
                            print(f"  cached stack has no {_split['supp']} supplement; rebuilding it", flush=True)
                            cached_master = None
                    except Exception as _e:                          # noqa: BLE001
                        print(f"  cached stack supplement check skipped: {_e}", flush=True)
                if cached_master:
                    # The key names no sub set, so a stack cached before new subs were staged would be reused forever
                    # (2026-12-11: M 31 +353 / M 33 +228 subs would never have reached an ASIP 3 render).  A sub file
                    # newer than the cached master means the master cannot hold it: rebuild.
                    try:
                        _cm = Path(cached_master).stat().st_mtime
                        _newer = [p for p in (ROOT / "siril" / a.target / "subs").glob("*.fit*")
                                  if p.is_file() and p.stat().st_mtime > _cm]
                        # owner 2026-12-13 (NGC 2244: "looks like it got its pin changed"): the key names no pin either,
                        # so a stack built before the pin node re-pinned was reused on the OLD pin's geometry (82%
                        # coverage, purple thin corners under the signature). A pin changed since the stack: rebuild.
                        _then, _now = pin_at(a.target, _cm), pin_at(a.target)
                        _why = ""
                        if _newer:
                            _why = (f"predates {len(_newer)} staged sub(s) (newest "
                                    f"{max(_newer, key=lambda p: p.stat().st_mtime).name})")
                        elif _then and _now and Path(_then).name != Path(_now).name:
                            _why = (f"was built on the old pin ({Path(_then).stem[-15:]}); the pin is "
                                    f"{Path(_now).stem[-15:]} since")
                        if _why:
                            print(f"  cached stack {_why}; rebuilding it", flush=True)
                            _d = _ckey("stacks", skey)               # set aside, never deleted: cache_put hands an
                            os.replace(_d, _d.with_name(_d.name + f".stale{int(time.time())}"))   # existing entry back
                            cached_master = None
                    except OSError as _e:
                        print(f"  cached stack freshness check skipped: {_e}", flush=True)
                if cached_master:
                    print(f"  stack from the cache ({skey}): {cached_master}", flush=True)
                    for _n in ("discard", "filter_split", "register", "stack", "stack_2"):
                        NT.stamp_if(_n, "skipped",
                                    "the stack was reused from the app cache; its nodes ran when it was built")
                if a.restack and not cached_master:
                    import cloud_review as CR
                    import cloud_weight_stack as CW
                    if a.cloud_power > 0:
                        CW.CLOUD_POWER = a.cloud_power
                    if a.sky_waves > 0:
                        CW.SKY_WAVES = a.sky_waves
                    say("running", "re-stacking in scratch")
                    CR.render = lambda *_a, **_k: None              # the comparison renders are not this job's picture
                    CR.OUT = out
                    CR.HERE = out                                   # its own scratch (W_<id> under the job folder)
                    if a.subs > 0:
                        orig = CR.prepare

                        def _prep(tid, base, want="all", n=a.subs, orig=orig):
                            kept, disc, pin = orig(tid, base, want)
                            mj = ROOT / "siril" / tid / "output" / f"{tid}_master.subs.json"
                            names = kept
                            try:
                                lst = json.loads(mj.read_text(encoding="utf-8"))
                                lst = lst.get("subs", lst) if isinstance(lst, dict) else lst
                                own = [x if isinstance(x, str) else x.get("name", "") for x in lst]
                                own = [Path(x).name for x in own if Path(x).name in set(kept)]
                                names = own or kept
                            except (OSError, ValueError, AttributeError):
                                pass
                            pick = [names[int(i)] for i in np.linspace(0, len(names) - 1, min(n, len(names)))]
                            if pin and pin in kept and pin not in pick:
                                pick[len(pick) // 2] = pin
                            pick = sorted(set(pick))
                            for f in (base / "subs").glob("*.fit*"):
                                if f.name not in pick:
                                    f.unlink()
                            print(f"  A/B set: {len(pick)} of {len(kept)} subs, evenly over the production master's list"
                                  + (f" ({want} only)" if want != "all" else ""), flush=True)
                            return pick, [], pin
                        CR.prepare = _prep
                    print(CR.one(a.target, a.filter), flush=True)          # writes its renders into `out`
                    NT.stamp_if("stack_2", "skipped",
                                "the editor's scratch restack builds one master from the staged filters; "
                                "no second-filter lane stack here")
                    cached_master = cache_put("stacks", skey, out / f"W_{a.target}" / f"{a.target}_master_weighted.fits")
                if a.stop_at == "stack":
                    if not a.restack:
                        raise RuntimeError("a breakpoint at the stack needs restack")
                    res = stack_picture(Path(cached_master), out, a.target, a.preview)
                    for _n in ("output", "crop", "signature", "ship"):
                        NT.stamp_if(_n, "skipped", f"breakpoint at the stack: {_n} did not run")
                    NT.finish(res)
                    say("done", "done", out=str(res.relative_to(ROOT)))
                    return 0
                say("running", "rendering")
                bgp = ROOT / "siril" / a.target / "work_prot" / f"{a.target}full_bgext.fits"
                master = (Path(cached_master) if a.restack
                          else ROOT / "siril" / a.target / "output" / f"{a.target}_master.fits")
                # --- 2. the split cache: same master + the same settings for every node before the star split ->
                # start from the saved split and re-run only the finisher (or just read a linear stage's picture)
                pre = pre_split_flags(extra)
                import filter_combine as FC                    # Filter combine on, with a supplement beside the master:
                import filter_conditioner as FCON
                fc_on = bool(master.exists() and FC.active(master, a.target))   # background extraction must run here
                if fc_on:
                    print(f"  filter combine on: {FC.settings()}"
                          f" · conditioner {FCON.settings()}", flush=True)
                if pre is not None:
                    pre = sorted(pre + [f"{k} {v}" for k, v in bgx.items()])
                # 12-11: the key used to hold only this run's own pre-split flags -- not the chosen pipeline's graph,
                # the plan or the target's own settings, and no code version -- so a split made under one pipeline
                # (or by older code) was reused under another, and any flag no node lists turned the cache off
                # (every tuner variant re-ran the whole chain). Now: every setting the renderer reads before the
                # split, as it will parse them, plus the split's code (split_settings)
                try:
                    pre = split_settings(t, extra) + [f"{k} {v}" for k, v in sorted(bgx.items())]
                except (Exception, SystemExit) as ex:                   # noqa: BLE001 -- unknown = no reuse (argparse
                                                                        # exits on a bad list: 12-11 16:25 two renders died)
                    print(f"  split cache off for this run: settings unreadable ({type(ex).__name__}: {ex})", flush=True)
                    pre = None
                wkey = (f"{a.target}|{skey or 'production@' + str(int(master.stat().st_mtime)) if master.exists() else 'none'}"
                        f"|preview={a.preview}|{' '.join(pre) if pre is not None else '?'}"
                        f"|spcc-v2"
                        f"|fc={FC.settings() if fc_on else 'off'}"
                        f"|fcond={FCON.settings() if fc_on else 'off'}"
                        f"|lpcs={_lpcs_key(t.preset) if fc_on else 'off'}")         # 12-07: SPCC now uses the sensor + filter curves; older splits are uncalibrated
                # owner 2026-12-13 (NGC 188 / NGC 6791 re-pinned: "these didn't get new pins"): the split key names the stack's
                # SETTINGS, not the stack itself, so after the re-pin rebuilt the stack, the old pin's split (its geometry)
                # came back from the cache and the render showed the old framing. A split whose bgext is older than the
                # master it would stand for was made from another stack: set it aside (never deleted) and split again.
                try:
                    _cw = cache_get("splits", wkey) if (pre is not None and not demo_plan) else None
                    _bg = Path(_cw) / f"{a.target}full_bgext.fits" if _cw else None
                    if _bg is not None and _bg.exists() and master.exists() and _bg.stat().st_mtime < master.stat().st_mtime:
                        print(f"  cached split predates this stack (split "
                              f"{time.strftime('%m-%d %H:%M', time.localtime(_bg.stat().st_mtime))}, stack "
                              f"{time.strftime('%m-%d %H:%M', time.localtime(master.stat().st_mtime))}); splitting again",
                              flush=True)
                        _d = _ckey("splits", wkey)
                        os.replace(_d, _d.with_name(_d.name + f".stale{int(time.time())}"))
                except OSError as _e:
                    print(f"  cached split freshness check skipped: {_e}", flush=True)
                # A demo graph changes the taps (and so the combined master) without changing the pre-split
                # settings; never reuse a split whose bgext was made before that combination.
                cached_work = cache_get("splits", wkey) if (pre is not None and not demo_plan) else None
                if cached_work:
                    if a.preview > 0:
                        extra = ["--no-supersample", *extra]              # recorded the same as a fresh run's
                    say("running", "from the saved split")
                    work, ro = base / "work", base / "out"
                    shutil.copytree(cached_work, work); ro.mkdir()
                    _stage_snapshots(a, out)
                    for _n in ("filter_conditioner", "filter_combine", "bgext"):
                        NT.stamp_if(_n, "skipped",
                                    "reused the saved split: this node is already in its cached files")
                    if a.stop_at not in LINEAR:
                        P.condition(t, work / f"{a.target}full_bgext.fits", recipe="galaxy-protected",
                                    extra_args=["--reuse-split", "--work", str(work), "--out", str(ro), *extra])
                    print(f"  split from the cache ({wkey})", flush=True)
                elif bgx or a.restack or fc_on or not bgp.exists() or (master.exists() and bgp.stat().st_mtime < master.stat().st_mtime):  # noqa
                    dst = base / a.target / "output" / f"{a.target}_master.fits"
                    dst.parent.mkdir(parents=True)
                    shutil.copy2(master, dst)
                    import filter_split as FS                  # Filter split's supplement stacks travel with their master
                    for f in FS.FILTERS:
                        for k, p in FS.supp_paths(master, f).items():
                            if p.exists():
                                shutil.copy2(p, FS.supp_paths(dst, f)[k])
                    bg = base / f"{a.target}full_bgext.fits"
                    import sky_background as SB
                    if "--bgext-waves" in bgx:
                        SB.WAVES = float(bgx["--bgext-waves"])
                    if "--bgext-local" in bgx:              # the local sky, finer or for any class (small subjects)
                        SB.LOCAL_BOXES = int(float(bgx["--bgext-local"]))
                    if "--bgext-cover" in bgx:
                        SB.COVER_GUARD = float(bgx["--bgext-cover"])
                    if "--bgext-cover-terms" in bgx:
                        v = bgx["--bgext-cover-terms"]
                        SB.COVER_TERMS = v if v in ("auto", "gauss", "auto-gauss") else v in ("1", "on", "true")
                    meth = bgx.get("--bgext-method", "")
                    if meth == "none":
                        NT.stamp_if("bgext", "skipped", "--bgext-method none: no background extraction in this run")
                        shutil.copy2(dst, bg)                          # no background extraction at all
                    else:
                        P.graxpert_bgext(dst, bg, method="" if meth in ("", "plan") else meth)
                    print(f"  DBE: method {meth or 'plan'}, waves {SB.WAVES}", flush=True)
                else:
                    bg = base / bgp.name
                    shutil.copy2(bgp, bg)
                    NT.stamp_if("bgext", "skipped",
                                "reused the existing background-extracted frame; the node was not re-run")
                if not cached_work:
                    if a.preview > 0:
                        shrink_fits(bg, a.preview)
                        extra = ["--no-supersample", *extra]
                    work, ro = base / "work", base / "out"
                    work.mkdir(); ro.mkdir()
                    _stage_snapshots(a, out)                                 # every finisher step at full size
                    P.condition(t, bg, recipe="galaxy-protected", extra_args=["--work", str(work), "--out", str(ro),
                                                                             "--wcs-from", str(master), *extra])
                    if not (work / bg.name).exists():
                        shutil.copy2(bg, work / bg.name)                     # the saved split carries its bgext too
                    if pre is not None and not demo_plan:
                        cache_put("splits", wkey, work)                       # the next step starts from here
            made = sorted(ro.glob("*full_protected.jpg")) or sorted(ro.glob("*.jpg"))
            if a.stop_at:
                res = stage_picture(a.stop_at, work, out, a.target)
            else:
                if not made:
                    raise RuntimeError("the render wrote no JPEG")
                res = out / f"{a.target}.jpg"
                shutil.copy2(made[0], res)
                if stage_images and a.preview <= 0:
                    _stage_images(a.target, work, made[0], out.name)
                if made[0].with_suffix(".png").exists() and a.preview <= 0:
                    # the lossless master beside the one JPEG (owner 2026-12-11: PNG between steps, JPEG at the end)
                    shutil.copy2(made[0].with_suffix(".png"), res.with_suffix(".png"))
            if a.preview > 0:                                  # KB-sized for the compare view
                import cv2
                im = cv2.imdecode(np.fromfile(str(res), np.uint8), 1)
                k = 640 / max(im.shape[:2])
                if k < 1:
                    im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
                cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(str(res))
            if a.stop_at:
                NT.stamp_if("output", "skipped", f"truncated at {a.stop_at}: no finished render was written")
            else:
                NT.stamp_if("output", "ran", f"render written: {Path(res).name}")
            for _n, _why in (("crop", "an app experiment is not shipped: the album border crop is a Ship step"),
                             ("signature", "an app experiment is not shipped: the signature is a Ship step"),
                             ("ship", "written to experiments/app_runs, not shipped to the album")):
                NT.stamp_if(_n, "skipped", _why)
            NT.finish(res)
        say("done", "done", out=str(res.relative_to(ROOT)))
        return 0
    except BaseException as e:                                 # noqa: BLE001 -- the status must say why
        import traceback
        print(traceback.format_exc(), flush=True)             # the job's own run.log, for a real cause
        say("failed", f"{type(e).__name__}: {e}"[:400])
        # 12-10: a failed restack left its scratch (Siril's converted subs, 26-28 GB on NGC 7293 / M 8) and the next
        # job in a queue then ran out of disk. 12-12: subs/ and work/ were not all of it (batches and the supplement
        # stack left 12-59 GB more per failed M 31 run). Free the whole work folder; the logs stay for the cause.
        if (out / f"W_{a.target}").is_dir():
            drop_scratch(out / f"W_{a.target}")
        return 1
    finally:
        log.close()


if __name__ == "__main__":
    raise SystemExit(main())
