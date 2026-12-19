#!/usr/bin/env python3
"""Filter split (owner 2026-12-09/10): "for each target you stack whatever their nominal filter is, galaxy and cluster is
IRCUT, Nebula is LP" ... "both filter splits work after the sub organization and before the register pinned ref, where you
pin on the IRCUT and you do some light work on the subs of the LP before combining them into the galaxy."

In the graph: Sub organization -> Filter split -> [IRCUT lane] Register -> Stack -> Filter combine
                                              -> [LP lane]    Stack (--stack-filter LP) -> Filter combine
Owner 2026-12-10: "it should just be a normal stack node with changed settings so it works with those LP or IRCUT subs" --
each lane's Stack node says which subs it takes (--stack-filter auto = the lane's filter, IRCUT, LP or all); a lane with
no Stack switched on makes no stack.

In the code it lives inside the Stack run (pipelines.stack / _run_cloud_weighted): every staged sub is registered ONCE onto
the pin (an IRCUT frame for a galaxy), then the base filter is integrated into the production master and the supplement
filter into its own master plus two half stacks (alternate subs) -- all on one pixel grid, so Filter combine needs no
second registration.  A target with one filter only passes through: exactly today's stack.

Runs only where the chosen pipeline for the class has the node ON (Pipelines; data/user_pipelines.json).
"""
from __future__ import annotations

import json
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOMINAL = {"galaxy": "IRCUT", "cluster": "IRCUT", "nebula": "LP"}
# Owner 2026-12-10: the nebula lane is the mirror of the galaxy one -- LP is the BASE (its deeper line stack) and
# IRCUT is the SUPPLEMENT.  Nothing below assumes the base is IRCUT: plan() reads the base lane from NOMINAL and the
# supplement path is always <master>_supp_<OTHER FILTER>[_a|_b].fits.
FILTERS = ("IRCUT", "LP")
MIN_SUPP = 30            # fewer supplement subs than this make no useful supplement stack (they wait for more nights)
RESERVE_BYTES = 40e9     # owner 2026-12-10: never let free space drop below 40 GB
SUPP_DIRNAME = "supp_subs"


def _graph(preset: str) -> tuple[dict, list[str]]:
    sys.path.insert(0, str(ROOT / "tools"))
    import pipeline_test as PT
    allp = json.loads((ROOT / "data" / "user_pipelines.json").read_text(encoding="utf-8"))
    name = PT.chosen_pipeline(allp, preset)                   # the same pick as the recipe (ASIP_PIPELINE wins)
    g = (PT.load_pipeline(name, allp) or {}).get("graph") or {}
    return g, PT.branch_ids(g, preset)


def node_on(preset: str, node: str) -> bool:
    """The node (base id) is on the class's path in the chosen pipeline and switched on."""
    try:
        g, ids = _graph(preset)
        byid = {n["id"]: n for n in g.get("nodes") or []}
        return any(i.split("@")[0] == node and byid.get(i, {}).get("status") not in ("off", "planned") for i in ids)
    except Exception:                                        # noqa: BLE001 -- unreadable recipe: the code's own path
        return False


def _base(i: str) -> str:
    import re
    return re.sub(r"_\d+$", "", i.split("@")[0])          # "stack_2@galaxy" is a Stack


def lane_stacks(preset: str) -> dict[str, str]:
    """{lane: filter} for each Filter split lane that holds a Stack switched on: its --stack-filter (auto = the lane)."""
    g, ids = _graph(preset)
    by = {n["id"]: n for n in g.get("nodes") or []}
    on = lambda i: by.get(i, {}).get("status") not in ("off", "planned")
    out = {}
    for sp in [i for i in ids if _base(i) == "filter_split" and on(i)]:
        for a, b, *r in g.get("links") or []:
            lane = (r[0] if r else "") or ""
            if a != sp or lane not in FILTERS:
                continue
            q, seen = [b], set()
            while q:
                i = q.pop(0)
                if i in seen or _base(i) == "filter_combine":
                    continue
                seen.add(i)
                if _base(i) == "stack" and on(i):
                    v = dict((p[0], p[1]) for p in by[i].get("params") or [] if len(p) > 1).get("--stack-filter", "auto")
                    out[lane] = lane if v in ("auto", "", None) else str(v)
                    break
                q += [y for x, y, *_ in g.get("links") or [] if x == i]
    return out


def lane_stack_nodes(preset: str) -> dict[str, str]:
    """{lane: the Stack node's own id} for each lane that holds a Stack switched on.

    The node trace needs the ID (``stack@galaxy`` / ``stack_2@galaxy``), not only the filter:
    the two lanes are different nodes and each stamps at its own moment."""
    g, ids = _graph(preset)
    by = {n["id"]: n for n in g.get("nodes") or []}
    on = lambda i: by.get(i, {}).get("status") not in ("off", "planned")
    out: dict[str, str] = {}
    for sp in [i for i in ids if _base(i) == "filter_split" and on(i)]:
        for a, b, *r in g.get("links") or []:
            lane = (r[0] if r else "") or ""
            if a != sp or lane not in FILTERS:
                continue
            q, seen = [b], set()
            while q:
                i = q.pop(0)
                if i in seen or _base(i) == "filter_combine":
                    continue
                seen.add(i)
                if _base(i) == "stack" and on(i):
                    out[lane] = i
                    break
                q += [y for x, y, *_ in g.get("links") or [] if x == i]
    return out


def setting(node: str, key: str, default: str = "auto") -> str:
    try:
        sys.path.insert(0, str(ROOT / "src"))
        import node_settings as NS
        return NS.get(node, key) or default
    except Exception:                                        # noqa: BLE001
        return default


def filter_of(name: str) -> str:
    sys.path.insert(0, str(ROOT / "pipeline"))
    import sub_filter as SF
    return SF.filter_of(name)


def _stash_dirs(t) -> list[Path]:
    """The archive folders this target owns, in claim order."""
    base = ROOT / "seestar_stash"
    names: list[str] = []
    for f in (getattr(t, "usb_folder", "") or "", *(getattr(t, "also_folders", ()) or ())):
        if f and f not in names:
            names.append(f)
    return [base / n for n in names]


def _discarded(t) -> set[str]:
    d = ROOT / "disposal" / "discarded_subs" / t.id
    return {p.name for p in d.glob("*.fit*")} if d.is_dir() else set()


def archive_subs(t, filt: str, exclude=()) -> list[Path]:
    """The archive's subs of this filter, minus anything already staged/excluded or discarded.

    Deposit staging only puts the class's nominal filter in siril/<id>/subs (M 31's 378 LP subs live only in
    seestar_stash/M 31_sub).  Those are the second filter the split must see.  They are never copied into the
    staged folder; callers hard-link them into the stack's own work folder.
    """
    want = str(filt or "").upper()
    if want not in FILTERS:
        return []
    skip = {Path(x).name for x in exclude} | _discarded(t)
    out: list[Path] = []
    seen: set[str] = set()
    for d in _stash_dirs(t):
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.fit*")):
            n = p.name
            if n in skip or n in seen or filter_of(n) != want:
                continue
            seen.add(n)
            out.append(p)
    return out


def supplement_sources(t, subs_dir: Path, filt: str, extra=()) -> list[Path]:
    """Every source sub for the supplement: the staged ones first, then the archive's, deduplicated by name."""
    want = str(filt or "").upper()
    if want not in FILTERS:
        return []
    out: list[Path] = []
    seen: set[str] = set()
    for p in list(extra) + sorted(Path(subs_dir).glob("*.fit*")):
        p = Path(p)
        if p.name in seen or not p.exists() or filter_of(p.name) != want:
            continue
        seen.add(p.name)
        out.append(p)
    for p in archive_subs(t, want, exclude=seen):
        if p.name not in seen:
            seen.add(p.name)
            out.append(p)
    return out


def base_current(t, subs_dir: Path, master: Path, base: str, sky_waves=None) -> tuple[bool, str]:
    """Is the existing base master current for the base filter?  No new staged base sub may be newer than it, it
    must postdate the stacker's last output change (cloud_weight_stack.OUTPUT_EPOCH), and when this run stacks with
    its own sky fit (SKY_WAVES) the master must have been stacked with the same one (12-10: NGC 7000's 12-04
    shared-sky master was reused as "current" under a fresh ASIP 3 restack)."""
    m = Path(master)
    if not m.exists():
        return False, "no base master"
    import cloud_weight_stack as _CW
    _ep = getattr(_CW, "OUTPUT_EPOCH", "")
    if _ep and m.stat().st_mtime < time.mktime(time.strptime(_ep, "%Y-%m-%d %H:%M")):
        return False, (f"the base master ({time.strftime('%Y-%m-%d', time.localtime(m.stat().st_mtime))}) predates "
                       f"the stacker's last output change ({_ep}: shared sky removed, border profile fixed)")
    if not m.with_suffix(".subs.json").exists():
        return False, "no base manifest beside the master"
    try:
        man = json.loads(m.with_suffix(".subs.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False, "the base manifest is unreadable"
    subs = man.get("subs", man) if isinstance(man, dict) else man
    if isinstance(subs, dict):
        names = set(subs)
    elif isinstance(subs, list):
        names = {str(x.get("name") if isinstance(x, dict) else x) for x in subs}
    else:
        return False, "the base manifest has no sub list"
    if sky_waves is not None and not (isinstance(man, dict) and str(man.get("sky_waves", "")) == f"{float(sky_waves):g}"):
        return False, f"this run stacks with sky waves {float(sky_waves):g}; the base master was not stacked so"
    held = {filter_of(n) for n in names}
    if held != {base}:
        return False, (f"the master's manifest holds {sorted(held) or ['nothing']}, not only {base} "
                       f"(the master is a mixed stack)")
    staged = [p for p in Path(subs_dir).glob("*.fit*") if filter_of(p.name) == base]
    if not staged:
        return False, f"no staged {base} subs"
    newest = max(p.stat().st_mtime for p in staged)
    if m.stat().st_mtime < newest:
        return False, (f"the base master is older than the newest staged {base} sub "
                       f"({time.strftime('%Y-%m-%d', time.localtime(m.stat().st_mtime))} < "
                       f"{time.strftime('%Y-%m-%d', time.localtime(newest))})")
    missing = [p.name for p in staged if p.name not in names]
    note = (f"; {len(missing)} staged {base} sub(s) were not integrated by it (trail/quality)" if missing else "")
    return True, f"{len(names)} {base} subs in the master; no staged {base} sub is newer{note}"


def post_lines(t, fallback: str = "mirrorx\ncrop 100 100 1960 3640") -> str:
    """The orientation/crop lines the target's own stack applies after integration."""
    f = ROOT / "siril" / t.id / "stack_auto.ssf"
    try:
        lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return fallback
    st = next((i for i, ln in enumerate(lines) if ln.startswith("stack ")), None)
    if st is None:
        return fallback
    keep = ("mirrorx", "mirrory", "crop", "rotate", "rmgreen")
    got = [ln.strip() for ln in lines[st + 1:] if ln.split()[:1] and ln.split()[0] in keep]
    return "\n".join(got) or fallback


def _siril_route(t) -> tuple[bool, str]:
    """(classic?, seqapplyreg options) from the target's own stack script; M 31 is debayered, M 33 drizzled."""
    f = ROOT / "siril" / t.id / "stack_auto.ssf"
    try:
        src = f.read_text(encoding="utf-8", errors="replace")
    except OSError:
        src = ""
    classic = " -debayer" in src
    m = re.search(r"(?m)^seqapplyreg\s+\S+(.*)$", src)
    opts = (m.group(1).strip() if m else
            ("-filter-round=3k -filter-wfwhm=3k" if classic
             else "-drizzle -scale=1.0 -pixfrac=0.70 -kernel=square -filter-round=3k -filter-wfwhm=3k"))
    return classic, opts


def _pin_name(t) -> str:
    """The production registration pin as a FILE NAME, from the staged sub list (never a printed header)."""
    import pipelines as P
    try:
        raw = P._ref_file(t).read_text(encoding="utf-8").split("#")[0].strip()
    except OSError:
        raw = ""
    if raw.isdigit():
        names = P._seq_names(t)
        i = int(raw) - 1
        return names[i] if 0 <= i < len(names) else ""
    return raw


def _link(src: Path, dst: Path) -> str:
    """Hard-link, falling back to a copy only where Windows refuses the link (the staged set is never touched)."""
    if dst.exists():
        return "exists"
    try:
        import os
        os.link(src, dst)
        return "link"
    except OSError:
        shutil.copy2(src, dst)
        return "copy"


def build_supplement(t, master: Path, sources, filt: str, work: Path, *,
                     classic: bool | None = None, post: str | None = None,
                     log=print) -> dict[str, Path]:
    """Build <master>_supp_<F>[_a|_b].fits on the base master's own grid.

    The supplement subs are hard-linked into `work/supp_subs` (never into siril/<id>/subs).  The production pin
    frame is linked there too and used as Siril's reference, so the supplement integration lands on exactly the
    grid the base master was registered on; the base master's own post-stack orientation/crop is then applied.
    This is the ONE production supplement path: pipelines.stack and the editor's scratch restack both call it.
    """
    import cloud_weight_stack as CW
    import pipelines as P

    master = Path(master)
    work = Path(work)
    want = str(filt or "").upper()
    if want not in FILTERS:
        raise ValueError(f"supplement filter must be IRCUT or LP, not {filt!r}")
    srcs = []
    seen: set[str] = set()
    for p in sources:
        p = Path(p)
        if p.name not in seen and p.exists() and filter_of(p.name) == want:
            seen.add(p.name)
            srcs.append(p)
    if len(srcs) < MIN_SUPP:
        raise RuntimeError(f"{t.id}: only {len(srcs)} {want} supplement subs (need {MIN_SUPP})")
    pin = _pin_name(t)
    pin_path = ROOT / "siril" / t.id / "subs" / pin if pin else None
    if pin_path is None or not pin_path.exists():
        raise RuntimeError(f"{t.id}: the base master's pin {pin!r} is not staged; cannot put the supplement "
                           f"on its grid")
    if classic is None or post is None:
        det_classic, opts = _siril_route(t)
        classic = det_classic if classic is None else classic
        post = post_lines(t) if post is None else post
    else:
        _det_classic, opts = _siril_route(t)

    subs = work / SUPP_DIRNAME
    shutil.rmtree(subs, ignore_errors=True)
    subs.mkdir(parents=True, exist_ok=True)
    linked = {"link": 0, "copy": 0, "exists": 0}
    for p in srcs + ([pin_path] if pin_path.name not in seen else []):
        linked[_link(p, subs / p.name)] += 1
    need = P.stack_scratch_bytes(subs, classic)
    free = shutil.disk_usage(str(subs))[2]
    if free < need + RESERVE_BYTES:
        raise RuntimeError(
            f"{t.id}: supplement stack needs ~{need / 1e9:.1f} GB and only {free / 1e9:.1f} GB is free; "
            f"the 40 GB reserve would be crossed")

    seq = f"supp{want.lower()}"
    conv = work / f"{seq}_convert.ssf"
    deb = " -debayer" if classic else ""
    conv.write_text(f'requires 1.4.0\nsetext fits\ncd "{subs.as_posix()}"\n'
                    f'convert {seq} -out={work.as_posix()} -fitseq{deb}\nclose\n',
                    encoding="utf-8", newline="\n")
    log(f"  {want} supplement: {len(srcs)} subs, {linked['link']} hard-linked"
        + (f", {linked['copy']} copied" if linked["copy"] else "")
        + f"; scratch ~{need / 1e9:.1f} GB, {free / 1e9:.1f} GB free")
    P._run([P.SIRIL_CLI, "-s", str(conv.resolve())], timeout=7200)

    pos = None
    ctxt = work / f"{seq}_conversion.txt"
    try:
        for ln in ctxt.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r"'(.+?)' -> '.+?' image (\d+)", ln)
            if m and Path(m.group(1)).name == pin:
                pos = int(m.group(2)) + 1
                break
    except OSError:
        pos = None
    if pos is None:
        raise RuntimeError(f"{t.id}: the pin {pin!r} was not in the supplement conversion list")

    reg = work / f"{seq}_register.ssf"
    reg.write_text(f'requires 1.4.0\nsetext fits\ncd "{work.as_posix()}"\n'
                   f'register {seq} -2pass\nsetref {seq} {pos}\n'
                   f'seqapplyreg {seq} {opts}\nclose\n', encoding="utf-8", newline="\n")
    try:
        P._run([P.SIRIL_CLI, "-s", str(reg.resolve())], timeout=14400)
    except RuntimeError:
        # 12-11 M 42 (116 archive IRCUT subs): the wFWHM/roundness cutoffs dropped the pinned frame and Siril aborts
        # ("Reference image is not included in the filtered list"). As supersample.build: keep the pin, retry without
        # the two cutoffs (frames stay weighted by the stacker).
        print(f"  {want} supplement: retrying the registration without -filter-round/-filter-wfwhm (pin kept)",
              flush=True)
        reg.write_text(reg.read_text(encoding="utf-8").replace(" -filter-round=3k -filter-wfwhm=3k", ""),
                       encoding="utf-8", newline="\n")
        P._run([P.SIRIL_CLI, "-s", str(reg.resolve())], timeout=14400)
    rseq = work / f"r_{seq}.seq"
    if not rseq.exists():
        raise RuntimeError(f"{t.id}: Siril produced no registered {want} sequence")

    paths = supp_paths(master, want)
    paths["full"].parent.mkdir(parents=True, exist_ok=True)
    sn = [p.name for p in srcs]
    for tag, extra in (("full", set()), ("a", set(sn[1::2])), ("b", set(sn[0::2]))):
        raw = work / f"{seq}_{tag}_raw.fits"
        info = CW.stack(rseq, raw, discarded=set(), hold=extra, filter=want)
        body = (f'requires 1.4.0\nsetext fits\ncd "{work.as_posix()}"\nload {raw.stem}\n'
                f'{post}\nsave {paths[tag].with_suffix("").as_posix()}\nclose\n')
        ssf = work / f"{seq}_{tag}_post.ssf"
        ssf.write_text(body, encoding="utf-8", newline="\n")
        P._run([P.SIRIL_CLI, "-s", str(ssf.resolve())], timeout=3600)
        if not paths[tag].exists() and paths[tag].with_suffix(".fit").exists():
            paths[tag] = paths[tag].with_suffix(".fit")
        if not paths[tag].exists():
            raise RuntimeError(f"{t.id}: supplement {tag} was not saved")
        log(f"  {want} supplement ({tag}): {info['n_used']} frames -> {paths[tag].name}")
    try:
        man = json.loads((master.with_suffix(".subs.json")).read_text(encoding="utf-8"))
        pin_rec = man.get("pin") if isinstance(man, dict) else None
    except (OSError, ValueError):
        pin_rec = None
    for tag, p in paths.items():
        side = p.with_suffix(".subs.json")
        side.write_text(json.dumps({"written": time.strftime("%Y-%m-%dT%H:%M:%S"), "filter": want,
                                    "target": t.id, "tag": tag, "pin": pin_rec or pin,
                                    "subs": {n: "" for n in sn}}, indent=1) + "\n",
                        encoding="utf-8", newline="\n")
    return paths


def plan(t, names: list[str]) -> dict:
    """{'base', 'supp', 'counts'} for these sub names. base 'all' = no split (one filter, node off, or pinned to all).

    The second filter is counted from the archive as well as the staged folder: deposit staging never puts a
    galaxy's LP subs in siril/<id>/subs, and the split has to see them before it can decide to run.
    """
    counts = {f: 0 for f in FILTERS}
    for n in names:
        f = filter_of(n)
        if f in counts:
            counts[f] += 1
    staged = dict(counts)
    out = {"base": "all", "supp": None, "counts": counts, "staged": staged, "archive": []}
    if not node_on(t.preset, "filter_split"):
        return out
    lanes = lane_stacks(t.preset)                            # the Stack in each lane, by its own setting
    lane = NOMINAL.get(t.preset, "IRCUT")                     # the base lane: the class's nominal filter
    base = lanes.get(lane, lane)
    have = [f for f in FILTERS if counts[f]]
    if base == "all" or not counts.get(base):
        return out
    other = next(f for f in FILTERS if f != lane)
    extra = archive_subs(t, other, exclude=names)
    if extra:
        out["archive"] = [p.name for p in extra]
        counts[other] = counts.get(other, 0) + len(extra)
    if len(have) < 2 and not extra:
        return out
    supp = lanes.get(other)                                   # no Stack on in the other lane: no supplement
    out["base"] = base
    out["supp"] = supp if supp in FILTERS and supp != base and counts[supp] >= MIN_SUPP else None
    return out


def supp_paths(master: Path, filt: str) -> dict[str, Path]:
    """The supplement stacks beside the master they belong to: full and the two halves (<master>_supp_LP[_a|_b].fits)."""
    m = Path(master)
    stem = m.stem if m.suffix.lower() in (".fits", ".fit") else m.name
    return {k: m.with_name(f"{stem}_supp_{filt}{'' if k == 'full' else '_' + k}.fits") for k in ("full", "a", "b")}


def available(master: Path) -> tuple[str, dict[str, Path]] | None:
    """A complete supplement set beside this master (written by the last split stack)."""
    for f in FILTERS:
        p = supp_paths(master, f)
        if all(x.exists() for x in p.values()):
            return f, p
    return None


if __name__ == "__main__":
    import argparse
    sys.path.insert(0, str(ROOT / "pipeline"))
    import pipelines as P
    ap = argparse.ArgumentParser(description="what the Filter split would do for a target's staged subs")
    ap.add_argument("tid")
    a = ap.parse_args()
    t = P.TARGETS[a.tid]
    names = [p.name for p in (ROOT / "siril" / a.tid / "subs").glob("*.fit")]
    print(json.dumps({"node_on": node_on(t.preset, "filter_split"), **plan(t, names),
                      "supplement_on_disk": (available(ROOT / "siril" / a.tid / "output" / f"{a.tid}_master.fits")
                                             or [None])[0]}, indent=1))
