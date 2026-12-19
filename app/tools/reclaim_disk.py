#!/usr/bin/env python3
"""Reclaim working space, deleting only what is provably redundant.

Measured 2026-08-21: the machine holds ~285 GB of telescope data on one drive
with 328 GB free, growing 28.2 GB/month — about twelve months. Most of that is
not archive. It is working copies and intermediates that regenerate, plus one
category of file nothing has ever read.

The rule this tool follows is that **nothing is deleted because it looks
disposable.** Each candidate is checked against the thing that makes it
redundant, file by file, and anything that fails its check is kept and
reported. That matters more here than anywhere else in the repo: 76 GB of
`.fit` light frames are the only irreplaceable data in the project, they exist
on a single physical disk, and a tool that frees space by guessing would be a
worse problem than a full drive.

What it removes, and what proves each one safe:

  siril/<id>/subs/*.fit        the identically-named file exists in the
                               matching seestar_stash/<Folder>_sub/ AND is the
                               same size. These are working copies the deposit
                               step makes; measured 48.6 GB with 0 GB unique.
  seestar_stash/**/Light_*.jpg the per-sub .fit sits beside it. The Seestar
                               writes a JPEG preview of every 10-second sub;
                               3,800 of them, ~10.5 GB per archive copy, and
                               no code in this repo reads one.
  siril/<id>/work_prot         pipeline intermediates, rebuilt from subs/ by
  siril/<id>/work_clean        pipeline/pipelines.py on the next run.
  siril/<id>/work_showcase     pipeline/build_showcase.py intermediates.
  siril/<id>/work_fit          scratch for experiments/fit_faint_curve.py.
  siril/<id>/sweep             colour-sweep experiments.

What it will not touch, because re-conditioning depends on them:

  siril/<id>/output/           holds <id>_master.fits, read by
                               pipeline/stack_preview.py
  siril/<id>/work_full/        holds <id>full_bgext.fits, which makes
                               re-conditioning a 2-minute job instead of 7
  every .fit under seestar_stash and the second archive copy

Usage:
  python tools/reclaim_disk.py                  # report only; deletes nothing
  python tools/reclaim_disk.py --apply          # actually delete
  python tools/reclaim_disk.py --only subs      # one category
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STASH = ROOT / "seestar_stash"
SECOND_COPY = Path.home() / "Documents" / "telescope-data-stash"

# Whole directories under siril/<target>/ that regenerate. The value is what
# rebuilds them, printed so the person running this can judge the claim.
REGENERABLE = {
    "work_prot":     "pipeline/pipelines.py",
    "work_clean":    "pipeline/pipelines.py",
    "work_showcase": "pipeline/build_showcase.py",
    "work_fit":      "experiments/fit_faint_curve.py",
    "sweep":         "pipeline/pipelines.py / colour sweeps",
    "work_2x":       "pipeline/supersample.py (wipes it before every 2x build; a finished build removes it)",
}
# Never, under any flag.
PROTECTED = {"output", "work_full", "subs"}   # subs handled per-file, not wholesale


def human(n: int) -> str:
    return f"{n / 1e9:.2f} GB" if n >= 1e9 else f"{n / 1e6:.0f} MB"


def stash_index() -> dict[str, list[tuple[int, Path]]]:
    """{filename: [(size, path), ...]} for every .fit in the archive.

    Keyed by name rather than by folder because a target's working directory
    is named by pipeline id (`m8`) while the archive folder is named by what
    the telescope called it (`M 8_sub`), and the mapping between them is not
    always derivable.
    """
    idx: dict[str, list[tuple[int, Path]]] = {}
    if not STASH.exists():
        return idx
    for f in STASH.rglob("*.fit"):
        try:
            idx.setdefault(f.name, []).append((f.stat().st_size, f))
        except OSError:
            continue
    return idx


def find_working_subs(idx) -> tuple[list[Path], list[Path], int]:
    """Working sub copies that are provably duplicated in the archive."""
    safe, unsafe, freed = [], [], 0
    for d in sorted(ROOT.glob("siril/*/subs")):
        # Recursive: Siril drops registration rejects into subs/rejected_tree/,
        # which a flat glob walks straight past. They are the same frames under
        # a different folder, and get the same per-file proof as any other.
        for f in sorted(d.rglob("*.fit")):
            try:
                st = f.stat()
            except OSError:
                continue
            sz = st.st_size
            # A hard link to its archive frame (stage_subs.py since 2026-11-14)
            # occupies no space of its own: unlinking it frees nothing and
            # only makes the next Condition re-link it. Not a duplicate.
            if st.st_nlink > 1:
                continue
            if any(s == sz for s, _ in idx.get(f.name, [])):
                safe.append(f)
                freed += sz
            else:
                unsafe.append(f)
    return safe, unsafe, freed


def find_sub_previews() -> tuple[list[Path], list[Path], int]:
    """Per-sub JPEG previews whose .fit is present beside them."""
    safe, unsafe, freed = [], [], 0
    roots = [p for p in (STASH, SECOND_COPY) if p.exists()]
    for root in roots:
        for f in root.rglob("Light_*.jpg"):
            try:
                sz = f.stat().st_size
            except OSError:
                continue
            # `Light_x_thn.jpg` is the thumbnail of `Light_x.jpg`; both belong
            # to `Light_x.fit`.
            stem = f.name[:-8] if f.name.endswith("_thn.jpg") else f.name[:-4]
            if (f.parent / f"{stem}.fit").exists():
                safe.append(f)
                freed += sz
            else:
                unsafe.append(f)
    return safe, unsafe, freed


# A working directory whose files changed this recently is being WRITTEN,
# and deleting it destroys a stack that may be hours in. Ten minutes is
# generous: a stack touches its sequence constantly, and a run that has been
# silent for ten minutes has either finished or died.
IN_USE_SECONDS = 600


def stacker_running() -> list[str]:
    """Names of any Siril processes running right now.

    mtime alone is not enough, and this was measured rather than assumed:
    with two stacks demonstrably alive — two siril-cli.exe at 4 GB each —
    their work_clean directories had not been WRITTEN for over ten minutes,
    because the final stacking pass only reads the sequence it built
    earlier. An idleness test would have called them abandoned and deleted
    321 GB from under them.

    So the question asked is not "has this been touched recently" but "is
    the program that owns it still here".
    """
    import subprocess
    try:
        if sys.platform.startswith("win"):
            r = subprocess.run(["tasklist"], capture_output=True, text=True,
                               timeout=20)
            names = [ln.split()[0] for ln in r.stdout.splitlines()
                     if ln.lower().startswith("siril")]
        else:
            r = subprocess.run(["pgrep", "-a", "siril"], capture_output=True,
                               text=True, timeout=20)
            names = [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]
    except Exception:
        # Cannot tell. Say so by claiming one, because the safe answer to
        # "is something using this 160 GB" is yes.
        return ["(could not check for running Siril processes)"]
    return names


def in_use(d: Path) -> float | None:
    """Seconds since this directory was last written, or None if never.

    The reason this exists: on 2026-09-20 the disk filled while three
    stacks were running, and the obvious recovery — reclaim_disk --apply —
    would have deleted ngc6605/work_clean and ngc6960/work_clean out from
    under two live Siril processes. 321 GB of genuinely regenerable scratch,
    and regenerating it is six hours. The tool had no idea anything was
    running, and "regenerable" is not the same as "idle".
    """
    newest = None
    try:
        for f in d.rglob("*"):
            if not f.is_file():
                continue
            m = f.stat().st_mtime
            if newest is None or m > newest:
                newest = m
    except OSError:
        return None
    return None if newest is None else max(0.0, time.time() - newest)


# Directories a running stack owns. work_showcase and the experiment
# scratch are not among them: build_showcase is a separate run, and Siril
# being busy says nothing about those.
STACK_OWNED = {"work_clean", "work_prot"}


def find_regenerable() -> tuple[list[tuple[Path, int, str]], int, list]:
    out, freed, busy = [], 0, []
    siril = stacker_running()
    for d in sorted(ROOT.glob("siril/*/*")):
        if not d.is_dir() or d.name not in REGENERABLE:
            continue
        try:
            sz = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
        except OSError:
            continue
        if not sz:
            continue
        idle = in_use(d)
        if siril and d.name in STACK_OWNED:
            busy.append((d, sz, idle if idle is not None else -1.0))
            continue
        if idle is not None and idle < IN_USE_SECONDS:
            busy.append((d, sz, idle))
            continue
        out.append((d, sz, REGENERABLE[d.name]))
        freed += sz
    return out, freed, busy


def delete_files(paths, apply: bool) -> int:
    freed = 0
    for p in paths:
        try:
            sz = p.stat().st_size
        except OSError:
            continue
        if apply:
            try:
                p.unlink()
            except OSError as e:
                print(f"    ! could not delete {p}: {e}")
                continue
        freed += sz
    return freed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true",
                    help="actually delete; without it nothing is removed")
    ap.add_argument("--only", choices=("subs", "previews", "work", "cache"), default=None)
    a = ap.parse_args()

    free_before = shutil.disk_usage(str(ROOT)).free
    print(f"disk: {free_before / 1e9:.0f} GB free\n")

    total = 0
    plan: list[tuple[str, list[Path]]] = []

    if a.only in (None, "subs"):
        idx = stash_index()
        safe, unsafe, sz = find_working_subs(idx)
        print(f"working sub copies duplicated in the archive: "
              f"{len(safe)} files, {human(sz)}")
        if unsafe:
            print(f"  KEEPING {len(unsafe)} with no archive copy — these would "
                  f"be the only copy:")
            for f in unsafe[:5]:
                print(f"    {f.relative_to(ROOT)}")
            if len(unsafe) > 5:
                print(f"    … and {len(unsafe) - 5} more")
        plan.append(("working sub copies", safe))
        total += sz

    if a.only in (None, "previews"):
        safe, unsafe, sz = find_sub_previews()
        print(f"\nper-sub JPEG previews with their .fit present: "
              f"{len(safe)} files, {human(sz)}")
        if unsafe:
            print(f"  KEEPING {len(unsafe)} whose .fit is missing")
        plan.append(("per-sub previews", safe))
        total += sz

    if a.only in (None, "work"):
        dirs, sz, busy = find_regenerable()
        siril_names = stacker_running()
        print(f"\nregenerable working directories: {len(dirs)}, {human(sz)}")
        if busy:
            why = (f"Siril is running ({', '.join(sorted(set(siril_names)))})"
                   if siril_names else "recently written")
            print(f"    {len(busy)} directory(ies) HELD BACK — {why}. "
                  f"Regenerable is not the same as idle.")
            for d, bsz, idle in busy:
                when = (f"last written {idle / 60:.0f} min ago"
                        if idle >= 0 else "never written")
                print(f"      {d.relative_to(ROOT)}  {human(bsz)}  ({when})")
        by_kind: dict[str, int] = {}
        for d, s, _ in dirs:
            by_kind[d.name] = by_kind.get(d.name, 0) + s
        for k, s in sorted(by_kind.items(), key=lambda kv: -kv[1]):
            print(f"    {k:16} {human(s):>10}   rebuilt by {REGENERABLE[k]}")
        total += sz

    cache_plan = []
    if a.only in (None, "cache"):
        # owner 2026-12-10 storage cap: the app's run cache, held to its budget (tools/run_pipeline.py prune_cache)
        import importlib.util
        spec = importlib.util.spec_from_file_location("run_pipeline", ROOT / "tools" / "run_pipeline.py")
        rp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rp)
        cache_plan = rp.prune_cache(apply=False)
        csz = sum(b for _e, b, _w in cache_plan)
        print(f"\napp run cache over its {rp.CACHE_BUDGET / 1e9:.0f} GB budget: {len(cache_plan)} entries, {human(csz)}")
        why: dict[str, int] = {}
        for _e, b, w in cache_plan:
            k = w.split(" (")[0]
            why[k] = why.get(k, 0) + b
        for k, b in sorted(why.items(), key=lambda kv: -kv[1]):
            print(f"    {k:28} {human(b):>10}")
        total += csz

    kept = sum(sum(f.stat().st_size for f in d.rglob('*') if f.is_file())
               for d in ROOT.glob("siril/*/*")
               if d.is_dir() and d.name in ("output", "work_full"))
    print(f"\nprotected and untouched: output/ + work_full/ = {human(kept)}")
    print(f"reclaimable total: {human(total)}")
    print(f"free after: {(free_before + total) / 1e9:.0f} GB")

    if not a.apply:
        print("\n(dry run — nothing deleted. Re-run with --apply)")
        return 0

    print("\ndeleting…")
    freed = 0
    if cache_plan:
        done = rp.prune_cache(apply=True)                # re-judged now: an entry used since the plan is kept
        got = sum(b for _e, b, _w in done)
        freed += got
        print(f"  app run cache: {human(got)}")
    for label, paths in plan:
        got = delete_files(paths, True)
        freed += got
        print(f"  {label}: {human(got)}")
    if a.only in (None, "work"):
        dirs, _, busy = find_regenerable()
        for d, bsz, idle in busy:
            print(f"  REFUSED {d.relative_to(ROOT)} ({human(bsz)}): "
                  f"something is using it")
        for d, sz, _ in dirs:
            if d.name in PROTECTED:          # belt and braces
                continue
            try:
                shutil.rmtree(d)
                freed += sz
            except OSError as e:
                print(f"  ! {d}: {e}")
        print(f"  working directories: {human(sum(s for _, s, _ in dirs))}")
    after = shutil.disk_usage(str(ROOT)).free
    print(f"\nfreed {human(freed)}; disk now {after / 1e9:.0f} GB free")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
