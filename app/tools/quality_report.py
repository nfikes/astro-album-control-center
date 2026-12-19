#!/usr/bin/env python3
"""What the sub quality test would discard, per target. Moves nothing.

For each target: subs judged, subs the test discards and why, and the
predicted noise of an equal-weight stack of what is kept against one of
everything — sqrt(sum(1/r^2)) / N with r each frame's SNR relative to its
tile. Also prints the spread of the cloud-edge measure across every frame,
which is what PATCH_MAX is set from.

    python tools/quality_report.py            # every target
    python tools/quality_report.py ngc7293    # one target
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "siril"), str(ROOT / "tools")]


def noise(rs) -> float:
    rs = np.asarray([max(r, 1e-3) for r in rs])
    return float(np.sqrt((1 / rs ** 2).sum()) / len(rs)) if len(rs) else float("nan")


def main() -> int:
    import pipelines as P
    import detect_cloud_frames as C
    from new_data_gate import _pin_name

    ids = sys.argv[1:] or list(P.TARGETS)
    patches, total = [], [0, 0]
    print(f"{'target':14} {'subs':>5} {'discard':>7}  {'snr':>4} {'edge':>4}  noise kept/all")
    for tid in ids:
        t = P.TARGETS[tid]
        subs = ROOT / "siril" / tid / "subs"
        if not subs.is_dir():
            continue
        held = C.held_dir(subs)
        own = sorted(subs.glob("*.fit")) + (sorted(held.glob("*.fit")) if held.is_dir() else [])
        if not own:
            continue
        refs = [p for f in (t.usb_folder, *(getattr(t, "also_folders", ()) or ()))
                for p in sorted((ROOT / "seestar_stash" / f).glob("*.fit"))]
        paths = list(dict.fromkeys(own + refs))
        m = C.measure(paths)
        rows, seen = [], set()
        for p in paths:
            r = m.get(str(p))
            if r and r["name"] not in seen:
                seen.add(r["name"]); rows.append(r)
        C.group_tiles(rows)
        pin = _pin_name(tid)
        C.judge(rows, (pin,) if pin and not pin.isdigit() else ())
        names = {p.name for p in own}
        mine = [r for r in rows if r["name"] in names]
        out = [r for r in mine if r["reject"]]
        by_snr = sum(1 for r in out if "SNR" in r["why"])
        by_edge = sum(1 for r in out if "edge" in r["why"])
        patches += [r["patch_rel"] for r in mine]
        kept = [r["snr_rel"] for r in mine if not r["reject"]]
        ratio = noise(kept) / noise([r["snr_rel"] for r in mine])
        total[0] += len(mine); total[1] += len(out)
        print(f"{tid:14} {len(mine):5d} {len(out):7d}  {by_snr:4d} {by_edge:4d}  {ratio:.3f}")
    print(f"\nall: {total[1]} of {total[0]} subs discarded")
    pr = np.percentile(patches, [50, 75, 90, 95, 98, 99, 99.5])
    print("cloud-edge spread vs tile median, all frames: "
          + "  ".join(f"p{q}={v:.2f}" for q, v in zip([50, 75, 90, 95, 98, 99, 99.5], pr)))
    edges = [0, 1.25, 1.5, 1.75, 2, 2.5, 3, 4, 6, 10, 20, 1e9]
    h = np.histogram(patches, edges)[0]
    print("  " + "  ".join(f"{lo:g}-{hi:g}:{n}" for lo, hi, n in
                           zip(edges[:-1], edges[1:], h)).replace("1e+09", "up"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
