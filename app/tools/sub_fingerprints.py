#!/usr/bin/env python3
"""Checksum every sub the album holds, and report any exposure held twice.

    python tools/sub_fingerprints.py            # update the index, report
    python tools/sub_fingerprints.py --report   # report from the index only

WHY THIS EXISTS
---------------
"New data" has to mean new BYTES. Until 2026-09-11 it meant a capture time
later than the master's build time, or a staged folder that changed after
it: evidence about files, not about what is in them. That night Condition
re-staged 4,921 old subs into emptied working folders, restacked M10 from 90
July subs it already had, and was about to re-render 43 targets nothing had
been added to. The rule since: nothing is stacked or conditioned without
valid evidence that the data differs from what the render was built from.

A full-file SHA-1 is that evidence. The index (data/sub_fingerprints.json)
is keyed by path and reused while size and mtime are unchanged, so after the
first pass only new files are read.

WHAT IT CHECKS
--------------
Every .fit under seestar_stash/*_sub/ (the archive) and siril/*/subs/ (what
each target stacks). A staged sub is a COPY of its stash original and must
match it byte for byte. Reported:

  FAIL  the same exposure twice in the archive (two folders or two names)
  FAIL  the same exposure staged twice within one target (double-counted)
  FAIL  a staged sub that matches no archive original (corrupt or orphaned)
  WARN  the same exposure staged into two targets (frames two photos share)

Exit 0 when nothing FAILs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INDEX = ROOT / "data" / "sub_fingerprints.json"
STASH_LINK = ROOT / "seestar_stash"


def repo_rel(p) -> str:
    """`p` as a repo-relative posix path, WITHOUT following the stash link.

    Every key in the fingerprint index, and every sub a manifest records,
    is named as it sits in the repo: "seestar_stash/NGC 6960_sub/...".
    The keys were made with `resolve().relative_to(ROOT)`, which was the
    same thing until tools/single_stash.py turned seestar_stash into a
    junction to ~/Documents/telescope-data-stash on 2026-09-21. After that
    resolve() follows the link out of the repo, relative_to(ROOT) raises,
    and the Condition gate turned the exception into "held" for 49 of 91
    targets — reported as "no evidence of new data", which it was not.

    So the path is made absolute LEXICALLY, which keeps the link's own
    name. A path that arrives already resolved (someone upstream called
    resolve()) is mapped back through the link, so both spellings of the
    same file give the same key.
    """
    import os
    q = Path(os.path.abspath(p))
    try:
        return q.relative_to(ROOT).as_posix()
    except ValueError:
        pass
    try:
        return "seestar_stash/" + q.relative_to(STASH_LINK.resolve()).as_posix()
    except ValueError:
        raise ValueError(f"{p} is neither in the repo nor in the archive "
                         f"behind {STASH_LINK}") from None


CHUNK = 8 << 20


def _sha1(p: Path) -> str:
    h = hashlib.sha1()
    with p.open("rb") as f:
        while b := f.read(CHUNK):
            h.update(b)
    return h.hexdigest()


def _load() -> dict:
    try:
        return json.loads(INDEX.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def fingerprints(paths, workers: int = 4, save: bool = True) -> dict[str, str]:
    """{repo-relative posix path: sha1} for these files, reading only what
    the index cannot vouch for (new, resized or re-dated files)."""
    idx = _load()
    out, todo = {}, []
    for p in paths:
        p = Path(p)
        rel = repo_rel(p)
        try:
            st = p.stat()
        except OSError:
            continue
        rec = idx.get(rel)
        if rec and rec.get("size") == st.st_size and rec.get("mtime") == st.st_mtime:
            out[rel] = rec["sha1"]
        else:
            todo.append((rel, p, st))
    if todo:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for (rel, p, st), sha in zip(todo, ex.map(lambda t: _sha1(t[1]), todo)):
                idx[rel] = {"size": st.st_size, "mtime": st.st_mtime, "sha1": sha}
                out[rel] = sha
        if save:
            INDEX.write_text(json.dumps(idx, indent=1, sort_keys=True),
                             encoding="utf-8")
    return out


def archive_subs() -> list[Path]:
    return sorted((ROOT / "seestar_stash").glob("*_sub/*.fit"))


def staged_subs() -> list[Path]:
    return sorted((ROOT / "siril").glob("*/subs/*.fit"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--report", action="store_true",
                    help="report from the index without reading any file")
    a = ap.parse_args()

    arch, stag = archive_subs(), staged_subs()
    if a.report:
        idx = _load()
        get = lambda ps: {repo_rel(q): idx[repo_rel(q)]["sha1"]
                          for q in ps if repo_rel(q) in idx}
        fa, fs = get(arch), get(stag)
    else:
        print(f"checksumming {len(arch):,} archive + {len(stag):,} staged subs "
              f"(cached where unchanged)...", flush=True)
        fa = fingerprints(arch)
        fs = fingerprints(stag)

    fails = 0
    by_sha = defaultdict(list)
    for rel, sha in fa.items():
        by_sha[sha].append(rel)
    dup = [v for v in by_sha.values() if len(v) > 1]
    print(f"\narchive: {len(fa):,} subs, {len(by_sha):,} distinct checksums")
    if dup:
        fails += 1
        print(f"  FAIL  {len(dup)} exposure(s) held more than once:")
        for v in dup[:10]:
            print("        " + "  ==  ".join(v))
    else:
        print("  ok    every archived sub is a distinct exposure")

    per_target = defaultdict(lambda: defaultdict(list))
    shared = defaultdict(set)
    orphans = []
    for rel, sha in fs.items():
        tid = rel.split("/")[1]
        per_target[tid][sha].append(rel)
        shared[sha].add(tid)
        if sha not in by_sha:
            orphans.append(rel)
    print(f"\nstaged: {len(fs):,} subs across {len(per_target)} target(s)")
    twice = {t: [v for v in d.values() if len(v) > 1]
             for t, d in per_target.items()}
    twice = {t: v for t, v in twice.items() if v}
    if twice:
        fails += 1
        for t, v in twice.items():
            print(f"  FAIL  {t}: {len(v)} exposure(s) staged more than once, "
                  f"e.g. {v[0]}")
    else:
        print("  ok    no target stacks the same exposure twice")
    if orphans:
        fails += 1
        print(f"  FAIL  {len(orphans)} staged sub(s) match no archive "
              f"original, e.g. {orphans[:3]}")
    else:
        print("  ok    every staged sub is byte-identical to an archive original")
    pairs = defaultdict(int)
    for sha, tids in shared.items():
        if len(tids) > 1:
            pairs[tuple(sorted(tids))] += 1
    for (t1, *rest), n in sorted(pairs.items(), key=lambda kv: -kv[1]):
        print(f"  WARN  {n} exposure(s) staged into both {t1} and "
              f"{', '.join(rest)} — frames two photographs share")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
