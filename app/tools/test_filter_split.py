#!/usr/bin/env python3
"""Self-test for the 2026-12-08 IRCUT/LP split.

Proves, on the real files and the real per-filter cache masters:

  1. ``filter_of`` reads the two real Seestar names correctly;
  2. the default stack cache key is still exactly today's key for three
     targets (no existing mixed master was invalidated);
  3. a per-filter LP stack's sub list contains no IRCUT name;
  4. each per-filter master's FILTER header and STACKCNT agree with the
     frames the stack says it holds.

    python tools/test_filter_split.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "pipeline"), str(ROOT / "tools")]

import sub_filter as SF  # noqa: E402

CACHE = ROOT / "experiments" / "app_runs" / "_cache" / "stacks"
FAILS: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"{'PASS' if ok else 'FAIL'} {name}" + (f": {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


def cache_masters() -> dict[str, tuple[Path, str]]:
    """cache dir name -> (master path, key). Only keys that have a master."""
    out = {}
    for d in CACHE.glob("*"):
        k = d / "key.txt"
        m = d / "master.fits"
        if k.exists() and m.exists():
            out[d.name] = (m, k.read_text(encoding="utf-8").strip())
    return out


def header(master: Path) -> dict:
    from astropy.io import fits
    with fits.open(str(master), memmap=True) as hd:
        h = hd[0].header
        return {"FILTER": str(h.get("FILTER", "") or "").upper(),
                "STACKCNT": int(h.get("STACKCNT") or 0)}


def main() -> int:
    # 1. the real names
    names = [
        ("Light_M 31_20.0s_LP_20261207-201500.fit", "LP"),
        ("Light_M 31_20.0s_IRCUT_20260724-004955.fit", "IRCUT"),
        ("Light_NGC 6871_20.0s_LP_20261128-200436.fit", "LP"),
        ("Light_mosaic_NGC 6604_20.0s_LP_20260910-224709.fit", "LP"),
    ]
    got = [SF.filter_of(n) for n, _ in names]
    check("filter_of on real names", got == [w for _, w in names], f"{got}")
    check("split groups both filters", set(SF.split([n for n, _ in names])) == {"LP", "IRCUT"})
    check("majority picks LP when it is most of the set",
          SF.majority([n for n, _ in names[:1]] * 3 + [names[1][0]]) == "LP")

    # 2. the default key is untouched.  The literal is the contract; the helper
    #    is what the code uses, so a change to either fails here.
    from run_pipeline import stack_key
    for tid in ("ngc6871", "ngc6604", "m31"):
        want = f"{tid}|subs=0|cp=0.0|stack-v9"
        check(f"default stack key unchanged ({tid})", stack_key(tid) == want, stack_key(tid))
    check("a per-filter key gains only |filter=<F>",
          stack_key("ngc6871", filter="LP") == "ngc6871|subs=0|cp=0.0|stack-v9|filter=LP")

    masters = cache_masters()
    per: dict[tuple[str, str], tuple[Path, str]] = {}
    for _d, (m, k) in masters.items():
        mm = re.search(r"\|filter=(LP|IRCUT)$", k)
        if mm:
            per[(k.split("|")[0], mm.group(1))] = (m, k)

    # 3. an LP stack holds no IRCUT sub.  The manifest is what the stack
    #    actually wrote; if it is missing the master cannot be audited.
    lp = per.get(("ngc6871", "LP")) or next((v for (tid, f), v in per.items() if f == "LP"), None)
    if lp:
        man = lp[0].with_suffix(".subs.json")
        names_held = SF.manifest_names(man)
        check("LP stack has a manifest beside its master", bool(names_held), str(man.name))
        bad = [n for n in names_held if SF.filter_of(n) != "LP"]
        check("LP stack's sub list contains no IRCUT name", not bad, f"{len(bad)} bad of {len(names_held)}")
    else:
        check("an LP per-filter master exists", False, "none in the stack cache")

    # 4. every per-filter master: FILTER and STACKCNT vs its own manifest
    expected = {("ngc6871", "LP"), ("ngc6604", "LP"), ("ngc6604", "IRCUT")}
    for key in sorted(expected):
        got = per.get(key)
        if not got:
            check(f"{key[0]} {key[1]} per-filter master exists", False, "missing")
            continue
        m, k = got
        h = header(m)
        held = SF.manifest_names(m.with_suffix(".subs.json"))
        check(f"{key[0]} {key[1]}: master FILTER is {key[1]}", h["FILTER"] == key[1], h["FILTER"])
        check(f"{key[0]} {key[1]}: STACKCNT matches its stacked subs",
              h["STACKCNT"] == len(held) and h["STACKCNT"] > 0,
              f"header {h['STACKCNT']} vs manifest {len(held)}")
        check(f"{key[0]} {key[1]}: key carries filter={key[1]}", f"|filter={key[1]}" in k, k)

    print(f"\n{len(FAILS)} failed" if FAILS else "\nall filter-split checks passed")
    return 1 if FAILS else 0


if __name__ == "__main__":
    raise SystemExit(main())
