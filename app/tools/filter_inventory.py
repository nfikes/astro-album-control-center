#!/usr/bin/env python3
"""Per-target integration by FILTER, and which production masters are mixed.

The Seestar's two filters are both written into every sub's name (``_IRCUT_``
broadband UV/IR-cut, ``_LP_`` dual-band H-alpha + OIII).  Until 2026-12-08 a
target's ``siril/<id>/subs`` held both and one stack integrated them together;
this inventory is the measurement that says where that happened.

Reads only names and the master manifests/sidecars.  A raw sub header is never
opened for this report: the name carries both the filter and the exposure, and
nothing else here is needed.

    python tools/filter_inventory.py             # write data/filter_inventory.json
    python tools/filter_inventory.py --check     # print, write nothing
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "pipeline"), str(ROOT / "tools")]

import sub_filter as SF  # noqa: E402

OUT = ROOT / "data" / "filter_inventory.json"
STASH = ROOT / "seestar_stash"
FILTERS = ("IRCUT", "LP")


def _stack_seconds(name: str) -> float:
    """A telescope stack's total exposure from ``Stacked_<n>_..._<e>s_...``.

    Its name's exposure is ONE sub (20 s), but the stack already holds n of
    them; counting 20 s for the whole stack made NGC 6604's master look like
    0.02 h.  Per-sub names fall back to the usual exposure parse.
    """
    import re
    m = re.search(r"Stacked_(\d+)_.*?_([0-9]+(?:\.[0-9]+)?)s_", name, re.IGNORECASE)
    if m:
        return int(m.group(1)) * float(m.group(2))
    return SF.exposure_seconds(name)


def _master_state(tid: str, t) -> dict:
    """What the production master was stacked from, by filter.

    ``manifest`` is the truth when present (the names it actually stacked).
    A telescope-own-stack master (Target.master_from) has no manifest of subs;
    its source stack names carry the filter.  Only then is the master's FILTER
    header consulted, and it is marked as a weaker source because Siril copied
    that keyword from one frame.
    """
    master = ROOT / "siril" / tid / "output" / f"{tid}_master.fits"
    state: dict = {"path": master.relative_to(ROOT).as_posix() if master.exists() else None,
                   "exists": master.exists(), "source": None,
                   "filters": {}, "subs": 0, "hours": 0.0,
                   "dominant": None, "mixed": None}
    names = SF.manifest_names(master.with_suffix(".subs.json")) if master.exists() else []
    if names:
        state["source"] = "master manifest"
        state["filters"] = SF.breakdown_names(names)
        state["subs"] = len(names)
        state["hours"] = round(sum(v["hours"] for v in state["filters"].values()), 2)
    elif getattr(t, "master_from", ""):
        srcs = [t.master_from] + list(getattr(t, "master_merge", ()) or ())
        names = [Path(x).name for x in srcs]
        state["source"] = "telescope stack names"
        by: dict[str, dict] = {}
        for n in names:
            f = SF.filter_of(n)
            if f not in FILTERS:
                continue
            row = by.setdefault(f, {"subs": 0, "hours": 0.0})
            row["subs"] += 1
            row["hours"] += _stack_seconds(n)
        for row in by.values():
            row["hours"] = round(row["hours"] / 3600.0, 2)
        state["filters"] = by
        state["subs"] = len(names)
        state["hours"] = round(sum(v["hours"] for v in by.values()), 2)
    elif master.exists():
        try:
            from astropy.io import fits
            filt = SF.filter_of(master)                       # FILTER key only
            with fits.open(str(master), memmap=True) as hd:
                h = hd[0].header
                n = int(h.get("STACKCNT") or 0)
                secs = float(h.get("LIVETIME") or 0)
        except Exception:                                    # noqa: BLE001
            filt, n, secs = SF.UNKNOWN, 0, 0.0
        if filt in FILTERS:
            state["source"] = "master FILTER header (copied frame; weaker)"
            state["filters"] = {filt: {"subs": n, "hours": round(secs / 3600.0, 2)}}
            state["subs"], state["hours"] = n, round(secs / 3600.0, 2)
    present = [f for f in FILTERS if (state["filters"].get(f) or {}).get("subs", 0) > 0]
    state["known"] = bool(present)
    if present:
        state["dominant"] = max(present, key=lambda f: state["filters"][f]["subs"])
        state["mixed"] = len(present) > 1
    return state


def _captured(t) -> dict:
    """Everything shot of a target, by filter, from the stash folder NAMES (owner 2026-12-08: the
    planner recommends which filter a target needs next "based on data"). Held-out subs count here
    (M 31's LP hour is not staged into the broadband master but it was captured)."""
    names: list[str] = []
    for folder in (getattr(t, "usb_folder", None), *(getattr(t, "also_folders", ()) or ())):
        d = STASH / folder if folder else None
        if d is not None and d.is_dir():
            names += [p.name for p in d.glob("*.fit*")]
    return SF.breakdown_names(names)


def build() -> dict:
    import pipelines as P

    targets: dict[str, dict] = {}
    for tid in sorted(P.TARGETS):
        t = P.TARGETS[tid]
        subs_dir = ROOT / "siril" / tid / "subs"
        paths = sorted(subs_dir.glob("*.fit*")) if subs_dir.is_dir() else []
        if not paths:
            continue
        staged = SF.breakdown(paths)
        total_subs = sum(v["subs"] for v in staged.values())
        total_hours = round(sum(v["hours"] for v in staged.values()), 2)
        present = [f for f in FILTERS if (staged.get(f) or {}).get("subs", 0) > 0]
        staged_dom = max(present, key=lambda f: staged[f]["subs"]) if present else None
        prod = _master_state(tid, t)
        unknown = int(total_subs - sum((staged.get(f) or {}).get("subs", 0) for f in FILTERS))
        if unknown:
            staged["?"] = {"subs": unknown}
        targets[tid] = {
            "id": tid,
            "name": t.obj_name,
            "preset": t.preset,
            "staged": {"filters": staged, "subs": total_subs, "hours": total_hours,
                       "dominant": staged_dom, "mixed": len(present) > 1},
            "production": prod,
            "captured": {"filters": _captured(t)},
            "mixed": prod["mixed"],
            "dominant": prod["dominant"] or staged_dom,
        }
    return {
        "generated": dt.datetime.now().isoformat(timespec="seconds"),
        "source": "siril/<id>/subs, discards excluded; production from its master manifest; captured from the stash folder names",
        "filters": list(FILTERS),
        "targets": targets,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="print the rows, write nothing")
    a = ap.parse_args()
    doc = build()
    rows = doc["targets"]
    mixed = [r for r in rows.values() if r["mixed"]]
    print(f"{len(rows)} target(s) with staged subs; {len(mixed)} production master(s) MIXED")
    for r in rows.values():
        st = " ".join(f"{f} {r['staged']['filters'].get(f, {}).get('subs', 0)}"
                      for f in FILTERS if r["staged"]["filters"].get(f))
        pr = r["production"]
        state = ("MIXED" if r["mixed"] else "single" if r["mixed"] is False else "unknown")
        print(f"  {r['id']:10} staged {st:24} production {state}"
              + (f" {pr['dominant']} {pr['subs']}" if pr["known"] else ""))
    if not a.check:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n",
                       encoding="utf-8", newline="\n")
        print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
