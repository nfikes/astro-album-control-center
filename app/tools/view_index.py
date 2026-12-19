#!/usr/bin/env python3
"""A stable number for every photograph of every object.

The album files one card per target, and 35% of targets have more than one
photograph behind that card. Those extras are reachable, but nothing on the
card says they exist and nothing identifies which one you are looking at.

Numbering them is easy; numbering them so the number MEANS something is the
part that needs a file. `publish.build_rename_map` derives the published name
from position:

    for idx, e in enumerate(entries, start=1):
        mapping[orig] = f"photos/{objId}_{idx}.jpg"

so `photos/M31_3.jpg` is "the third entry in the list today". Add one more
M 31 and every later number shifts — the same URL points at a different
photograph, and a number printed on a card means something different next
month. That is fine while nothing refers to the number and wrong the moment
anything does.

So the number is assigned ONCE, here, and recorded:

    data/view_index.json
    { "photos/M 31_2026-06-30_raw.jpg": {"objId": "M31", "view": 2}, ... }

Keyed by the ORIGINAL path, which is what the plate-solve cache, the compare
pairs and the ledger already key on. Numbers are never reused and never
renumbered — a deleted photograph leaves a gap, which is correct: view 3 was
a real thing, and giving its number to something else would be a lie about
which picture that was.

Seeded from the CURRENT positional numbering, so nothing already published
changes name on the next deploy.

Usage:
  python tools/view_index.py            # assign numbers to anything new
  python tools/view_index.py --check    # report only, exit 1 if out of date
  python tools/view_index.py --show M31
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
import os as _os_aw
import sys as _sys_aw
if _os_aw.path.join(str(ROOT), "tools") not in _sys_aw.path:
    _sys_aw.path.append(_os_aw.path.join(str(ROOT), "tools"))
from jsonfile import atomic_write_text  # noqa: E402 -- one crash-safe writer for data files (watertight 12-18)
PHOTOS = ROOT / "data" / "photos.json"
OUT = ROOT / "data" / "view_index.json"


def load() -> dict:
    if not OUT.exists():
        return {}
    d = json.loads(OUT.read_text(encoding="utf-8"))
    return d.get("byPath", d) if isinstance(d, dict) else {}


def assign(existing: dict) -> tuple[dict, list, list]:
    """Give every photograph a view number, keeping the ones already given."""
    photos = json.loads(PHOTOS.read_text(encoding="utf-8"))
    out = dict(existing)
    added, gone = [], []
    live = set()
    for obj_id, entries in (photos.get("byObject") or {}).items():
        # The highest number this object has ever used. New photographs
        # continue from there rather than filling gaps, so a number is never
        # handed to a second photograph.
        used = {v["view"] for p, v in out.items() if v.get("objId") == obj_id}
        nxt = (max(used) + 1) if used else 1
        for e in entries:
            path = e.get("path")
            if not path:
                continue
            live.add(path)
            if path in out:
                continue
            out[path] = {"objId": obj_id, "view": nxt}
            added.append((path, obj_id, nxt))
            nxt += 1
    # A photograph that has left the album keeps its record: it may come back,
    # and its number must come back with it rather than being reissued.
    for p, v in out.items():
        if p not in live:
            gone.append((p, v["objId"], v["view"]))
    return out, added, gone


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true",
                    help="report only; exit 1 if anything lacks a number")
    ap.add_argument("--show", default=None, help="print one object's views")
    a = ap.parse_args()

    out, added, gone = assign(load())

    if a.show:
        rows = sorted(((v["view"], p) for p, v in out.items()
                       if v.get("objId", "").lower() == a.show.lower()))
        if not rows:
            print(f"no views recorded for {a.show!r}")
            return 0
        for view, path in rows:
            mark = "" if Path(ROOT / path).exists() else "   (no longer in the album)"
            print(f"  view {view}: {path}{mark}")
        return 0

    if a.check:
        print(f"{len(out)} numbered, {len(added)} without a number, "
              f"{len(gone)} retired")
        for path, obj, n in added:
            print(f"  unnumbered: {obj} {path}")
        return 1 if added else 0

    atomic_write_text(OUT, json.dumps({
        "note": ("Stable per-object view numbers. Assigned once and never "
                 "reused: publish names each photograph photos/<objId>_<view>"
                 ".jpg from this, so the name survives new photographs of the "
                 "same object. Written by tools/view_index.py."),
        "byPath": dict(sorted(out.items())),
    }, indent=1), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} — {len(out)} numbered "
          f"({len(added)} new, {len(gone)} retired but kept)")
    for path, obj, n in added[:12]:
        print(f"  + {obj:10} view {n:2}  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
