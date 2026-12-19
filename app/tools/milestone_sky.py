#!/usr/bin/env python3
"""The owner's milestones as SKY anchors for the tone node (owner 2026-12-12: "ASIP 3 is constantly brighter than many
other things ... I feel like it should match more towards the milestone sky brightness").

    python tools/milestone_sky.py            # measure every pinned milestone -> data/milestone_sky.json

Each <Target>_MILESTONE.jpg's sky level (experiments/asip3_render/compare_one.py album_bands sky_L, the same sensor the
review uses) becomes a sky target: the sRGB value of that L, divided by RENDER_GAIN (rendered sky / requested target,
measured 12-12 on the ASIP 3 renders: M 8 0.964, IC 434 0.985, M 42 0.98, the 0.05 class 0.96 -> 0.97).
run_galaxy_protected.py reads it after the big-frame lift; --no-milestone-sky ignores it."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments" / "asip3_render"), str(ROOT / "pipeline")]
RENDER_GAIN = 0.97
OUT = ROOT / "data" / "milestone_sky.json"


def srgb_of_L(L: float) -> float:
    """CIE L* -> the sRGB-encoded value of that luminance (0..1)."""
    Y = ((L + 16) / 116) ** 3 if L > 8 else L / 903.3
    return 12.92 * Y if Y <= 0.0031308 else 1.055 * Y ** (1 / 2.4) - 0.055


def main() -> int:
    import compare_one as C
    import pipelines as P
    by_name = {t.obj_name: tid for tid, t in P.TARGETS.items()}
    out = {}
    for d in sorted(C.V2.iterdir()):
        ms = d / f"{d.name}_MILESTONE.jpg"
        if not (d.is_dir() and ms.exists() and d.name in by_name):
            continue
        L = float(C.album_bands(ms)["sky_L"])
        out[by_name[d.name]] = {"name": d.name, "sky_L": round(L, 2),
                                "sky_target": round(srgb_of_L(L) / RENDER_GAIN, 4), "milestone_mtime": int(ms.stat().st_mtime)}
        print(f"{d.name:10s} sky L {L:5.2f} -> sky target {out[by_name[d.name]]['sky_target']:.4f}")
    OUT.write_text(json.dumps({"measured": time.strftime("%Y-%m-%d %H:%M"), "render_gain": RENDER_GAIN,
                               "sensor": "compare_one.album_bands sky_L", "targets": out}, indent=1) + "\n",
                   encoding="utf-8")
    print(f"{len(out)} milestones -> {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
