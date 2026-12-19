#!/usr/bin/env python3
"""Keep ONE copy of every discarded sub: the one in disposal/discarded_subs/.

A sub the quality test discards is moved out of siril/<id>/subs/ into
disposal/discarded_subs/<id>/, but its original stays in seestar_stash/,
so it exists twice. Discarded data is not worth two copies (owner's rule,
2026-10-09). For every held sub this finds the archive copy, checks the two
are byte-identical (SHA-256), and deletes the ARCHIVE copy; the held copy
is then the only one, ready to stack for a with/without comparison or to
delete for good with tools/clear_discard.py.

Safe against erosion: the quality test still judges against held frames,
so emptying the archive of bad subs does not move any tile's reference.
A sub that later passes is copied back into the archive on restore.

    python tools/consolidate_discards.py            # report
    python tools/consolidate_discards.py --apply    # delete archive copies
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    import detect_cloud_frames as C
    import pipelines as P
    gone = size = differ = missing = 0
    for d in sorted(x for x in C.DISPOSAL.glob("*") if x.is_dir()):
        t = P.TARGETS.get(d.name)
        if t is None:
            continue
        homes = [ROOT / "seestar_stash" / f
                 for f in (t.usb_folder, *(getattr(t, "also_folders", ()) or ()))]
        for held in sorted(d.glob("*.fit")):
            twins = [h / held.name for h in homes if (h / held.name).exists()]
            if not twins:
                missing += 1
                continue
            for tw in twins:
                if tw.stat().st_size != held.stat().st_size or sha(tw) != sha(held):
                    differ += 1
                    print(f"  ! {tw.name}: archive copy differs; kept both")
                    continue
                size += tw.stat().st_size
                gone += 1
                if a.apply:
                    tw.unlink()
    print(f"{'deleted' if a.apply else 'would delete'} {gone} archive copies "
          f"({size / 1e9:.2f} GB); {missing} held sub(s) already single; "
          f"{differ} differ (kept)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
