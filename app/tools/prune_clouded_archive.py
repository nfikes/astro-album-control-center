#!/usr/bin/env python3
"""Delete archive frames that are (almost) all cloud: they add nothing to any stack.

    python tools/prune_clouded_archive.py              # dry run, per folder and in GB
    python tools/prune_clouded_archive.py --apply
    python tools/prune_clouded_archive.py --cover 0.9  # stricter: 90% cover and up

Owner, 2026-11-14: "clouded frames still in the archive are anything that has more
than like 80% clouded cover that add nothing to the images." The measurement is the
cloud gate's own (pipeline/detect_cloud_frames.py): a frame's star count against its
tile's best (the 90th percentile over every night of that pointing) is its
transparency, and the gate rejects below 45%. This tool goes only to the far end of
that scale: transparency below 1 - cover (0.20 by default), which is at least 80% of
the stars gone. The measurement is cached by name and size, so folders the gate has
judged cost nothing to re-read.

Never touched: a target's pinned reference frame (siril/<id>/reference_frame.txt),
and folders where a star count means nothing (planets, the Moon, the Milky Way
wide fields). A pruned frame is removed from the archive and, if staged, from
siril/<id>/subs/ too; disposal/ copies were already purged.
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STASH = ROOT / "seestar_stash"
sys.path.insert(0, str(ROOT / "pipeline"))
import detect_cloud_frames as C   # noqa: E402

SKIP = ("saturn", "neptune", "pluto", "jupiter", "mars", "venus", "mercury", "uranus",
        "lunar", "moon", "sun", "milkyway", "milky way")


def pinned_names() -> set[str]:
    out = set()
    for f in (ROOT / "siril").glob("*/reference_frame.txt"):
        try:
            raw = f.read_text(encoding="utf-8").split("#")[0].strip()
        except OSError:
            continue
        if raw and not raw.isdigit():
            out.add(Path(raw).name)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cover", type=float, default=0.80, help="prune at this cloud cover and above")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    thr = 1.0 - a.cover
    pinned = pinned_names()
    staged = {}
    for p in (ROOT / "siril").glob("*/subs/*.fit"):
        staged.setdefault(p.name, []).append(p)

    total_n = total_b = 0
    plan: list[tuple[Path, int]] = []
    for folder in sorted(p for p in STASH.iterdir() if p.is_dir()):
        # sub-frame folders only: a folder without the _sub suffix holds the
        # telescope's own stacked exports, where a star count against the
        # "tile's best" means nothing and a deletion loses a picture
        if not folder.name.endswith("_sub") or any(s in folder.name.lower() for s in SKIP):
            continue
        paths = sorted(folder.rglob("*.fit"))
        if len(paths) < 3:
            continue
        by_name = {p.name: p for p in paths}
        rows = C.measure(paths)
        rl = []
        for k, r in rows.items():
            r = dict(r)
            r.setdefault("name", Path(k).name)
            rl.append(r)
        if not rl:
            continue
        try:
            C.group_tiles(rl)
        except Exception as e:                       # noqa: BLE001
            print(f"  {folder.name}: could not group tiles ({e}); skipped")
            continue
        bad = [r for r in rl if r.get("transparency", 1.0) < thr and r["name"] not in pinned
               and r["name"] in by_name]
        if not bad:
            continue
        nb = sum(by_name[r["name"]].stat().st_size for r in bad)
        total_n += len(bad)
        total_b += nb
        print(f"  {folder.name:34} {len(bad):4d} of {len(rl):4d} frames below "
              f"{thr:.0%} transparency, {nb / 1e9:.2f} GB")
        for r in bad:
            plan.append((by_name[r["name"]], len(staged.get(r["name"], []))))

    print(f"\n{total_n:,} frames, {total_b / 1e9:.1f} GB at {a.cover:.0%} cloud cover or more"
          f"{'' if a.apply else ' (dry run; --apply deletes them)'}")
    if a.apply:
        removed = 0
        for p, _ in plan:
            for s in staged.get(p.name, []):
                s.unlink(missing_ok=True)
            p.unlink(missing_ok=True)
            removed += 1
        print(f"deleted {removed:,} archive frames and their staged copies")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
