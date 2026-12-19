#!/usr/bin/env python3
"""Draw a family's node arrangement from data/pipeline_recipe.json (the same layout the app's Pipelines map uses:
node col/row, frames, links, status) as a PNG, for looking at the map away from the app.
    python tools/draw_pipeline_map.py [nebula|galaxy|cluster] [out.png] [--mark id,id,...]"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                        # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle   # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
COL = {"on": "#2e7d4f", "off": "#5a5f66", "planned": "#3d4f7a", "per-target": "#a8741a", "wip": "#6b3fa0"}


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    fam = args[0] if args else "nebula"
    out = Path(args[1]) if len(args) > 1 else ROOT / "data" / f"pipeline_map_{fam}.png"
    mark = set()
    if "--mark" in sys.argv:
        mark = set(sys.argv[sys.argv.index("--mark") + 1].split(","))
    f = json.loads((ROOT / "data" / "pipeline_recipe.json").read_text(encoding="utf-8"))["families"][fam]
    nodes = {n["id"]: n for n in f["nodes"]}
    W, H = 2.6, 1.0                                          # one grid cell, in plot units
    xs = [n["col"] for n in nodes.values()]
    ys = [n["row"] for n in nodes.values()]
    fig, ax = plt.subplots(figsize=(1.9 * (max(xs) + 2), 1.25 * (max(ys) + 2)), dpi=110)
    fig.patch.set_facecolor("#111418"); ax.set_facecolor("#111418")
    for title, c0, r0, c1, r1 in f.get("frames", []):
        ax.add_patch(Rectangle((c0 * W - 0.15, -(r1 * H) - 0.55), (c1 - c0 + 1) * W - 0.4, (r1 - r0) * H + 1.05,
                               fill=True, fc="#1a1f26", ec="#39414c", lw=1))
        ax.text(c0 * W - 0.05, -(r0 * H) + 0.38, title, color="#8b95a1", fontsize=8, va="bottom")
    for a, b, lab in f.get("links", []):
        if a not in nodes or b not in nodes:
            continue
        p = (nodes[a]["col"] * W + 1.05, -nodes[a]["row"] * H)
        q = (nodes[b]["col"] * W + 1.05, -nodes[b]["row"] * H)
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=9, color="#6f7a86", lw=0.9,
                                     shrinkA=26, shrinkB=26, connectionstyle="arc3,rad=0.0"))
        if lab:
            ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 0.12, lab, color="#8b95a1", fontsize=6.5, ha="center")
    for nid, n in nodes.items():
        x, y = n["col"] * W, -n["row"] * H
        st = n.get("status", "on")
        ax.add_patch(FancyBboxPatch((x, y - 0.3), 2.1, 0.6, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=COL.get(st, "#444"), ec="#ffd166" if nid in mark else "#0b0d10",
                                    lw=2.6 if nid in mark else 0.8, ls="--" if st == "planned" else "-"))
        ax.text(x + 1.05, y + 0.07, n["title"][:30], color="white", fontsize=7.2, ha="center", va="center",
                weight="bold" if nid in mark else "normal")
        ax.text(x + 1.05, y - 0.17, st, color="#d7dde3", fontsize=6, ha="center", va="center")
    for i, (k, c) in enumerate(COL.items()):
        ax.add_patch(Rectangle((i * 1.6, 1.1), 0.3, 0.25, fc=c))
        ax.text(i * 1.6 + 0.38, 1.22, k, color="#d7dde3", fontsize=7, va="center")
    if mark:
        ax.text(len(COL) * 1.6 + 0.2, 1.22, "yellow outline = changed 2026-12-03", color="#ffd166", fontsize=7, va="center")
    ax.text(0, 1.75, f"Adaptive Sky Pipeline -- {fam} family ({f.get('count', '?')} targets)", color="white", fontsize=11)
    ax.set_xlim(-0.6, (max(xs) + 1) * W + 0.2); ax.set_ylim(-(max(ys) + 1) * H - 0.2, 2.1)
    ax.axis("off")
    fig.savefig(out, facecolor=fig.get_facecolor(), bbox_inches="tight")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
