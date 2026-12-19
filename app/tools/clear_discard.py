#!/usr/bin/env python3
"""Empty disposal/discarded_subs/<id>/ — only what the archive still holds.

A discarded sub is a byte copy of a frame in seestar_stash/, so deleting it
loses nothing while the stash copy exists. This checks that, file by file
(name and size), and deletes only those; anything the stash does not hold
is listed and kept.

    python tools/clear_discard.py            # report what would go
    python tools/clear_discard.py --apply    # delete it
    python tools/clear_discard.py ngc7293    # one target
    python tools/clear_discard.py --apply --permanent   # also the ONLY copies

After tools/consolidate_discards.py the held copy is the only one, and the
plain --apply above deletes nothing. --permanent deletes those too: the
discarded data is then gone for good. Owner's call only.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STASH = ROOT / "seestar_stash"
sys.path.insert(0, str(ROOT / "pipeline"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("targets", nargs="*", help="target ids (default: all)")
    ap.add_argument("--apply", action="store_true", help="delete (default: report)")
    ap.add_argument("--permanent", action="store_true",
                    help="with --apply, also delete held subs the archive no "
                         "longer has (the only copy)")
    a = ap.parse_args()
    import detect_cloud_frames as C

    stash = {}
    for f in STASH.glob("*_sub/*.fit"):
        stash.setdefault(f.name, set()).add(f.stat().st_size)
    ids = a.targets or sorted({d.name for d in C.DISPOSAL.glob("*") if d.is_dir()}
                              | {d.parent.parent.name for n in (C.HELD_NAME, C.LEGACY_HELD)
                                 for d in (ROOT / "siril").glob(f"*/subs/{n}")})
    freed = n = kept = 0
    for tid in ids:
        held = C.held_dir(ROOT / "siril" / tid / "subs")
        files = sorted(held.glob("*.fit*")) if held.is_dir() else []
        if not files:
            continue
        safe = [f for f in files if a.permanent
                or f.stat().st_size in stash.get(f.name, ())]
        unsafe = [f for f in files if f not in safe]
        size = sum(f.stat().st_size for f in safe)
        print(f"{tid:14} {len(safe):5d} archived  {size / 1e9:6.2f} GB"
              + (f"   {len(unsafe)} NOT in the archive, kept" if unsafe else ""))
        if a.apply:
            for f in safe:
                f.unlink()
        freed += size; n += len(safe); kept += len(unsafe)
    print(f"{'deleted' if a.apply else 'would delete'} {n} sub(s), "
          f"{freed / 1e9:.2f} GB; {kept} kept (not in the archive)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
