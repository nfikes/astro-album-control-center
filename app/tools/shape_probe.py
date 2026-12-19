#!/usr/bin/env python3
"""Colour probe: the area round each edge the owner drew, mapped as 3-D relief (owner 2026-12-13: "Set up a system that
allows me to draw edges over the images where I see the shape then you use a color probe to map the shape as a 3 d
topology and you'll see the shape.").

    python tools/shape_probe.py ngc6871                 # every drawn edge (deny bin first, then To rate)
    python tools/shape_probe.py ngc6871 --edge 2        # one edge
    python tools/shape_probe.py ngc6871 --pins          # the crosshairs instead (a 300 px box round each)

For each edge: a box round the stroke (120 px margin), stars taken out (a 9 px median of each channel, so the relief is
the diffuse light, not the star field), then smoothed 2 px. Four surfaces, CIELAB: L* (brightness), chroma (how much
colour), a* (green - red) and b* (blue - yellow), each with the stroke laid on it in red, plus each field seen from
above. A monochromatic shape is a plateau or a step in chroma (and maybe L*) whose rim follows the stroke.

Across the stroke: profiles perpendicular to it, every 2 px along it, +-40 px, oriented the same way and averaged; the
step = mean 10..30 px on the left side minus the right side, in units of the field's own scatter (z). And how closely
a gradient ridge follows the stroke: the share of stroke points where the field's gradient is in its top 10% of the box.

Writes data/shape_probe/<tid>/edge<n>.png (+ pin<n>.png) and data/shape_probe/<tid>/probe.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools")]
OUT = ROOT / "data" / "shape_probe"
FIELDS = (("L*", "brightness"), ("chroma", "colour amount"), ("a*", "green (-) / red (+)"), ("b*", "blue (-) / yellow (+)"))


def _find(tid: str):
    from bins import DENY, REVIEW
    for folder in (DENY, REVIEW):
        rec = folder / f"{tid}.defects.json"
        if rec.exists():
            d = json.loads(rec.read_text(encoding="utf-8"))
            jpg = folder / str(d.get("render") or f"{tid}.jpg")
            if jpg.exists():
                return d, jpg
    raise SystemExit(f"{tid}: no defects record with its render in deny/ or review/")


def fields(bgr: np.ndarray) -> dict:
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, a, b = lab[..., 0] * 100 / 255, lab[..., 1] - 128, lab[..., 2] - 128
    out = {}
    for k, x in (("L*", L), ("a*", a), ("b*", b)):
        x = cv2.medianBlur(np.ascontiguousarray(x), 5)
        x = cv2.medianBlur(x, 5)                                 # two 5 px passes ~ a 9 px star removal
        out[k] = cv2.GaussianBlur(x, (0, 0), 2.0)
    out["chroma"] = np.hypot(out["a*"], out["b*"])
    return out


def _sample(f: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return cv2.remap(f, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def across(F: dict, pts: np.ndarray, reach: int = 40) -> dict:
    """Profiles perpendicular to the stroke, averaged; the step across it in units of the field's scatter."""
    seg = np.diff(pts, axis=0)
    L = np.hypot(seg[:, 0], seg[:, 1])
    keep = L > 0.5
    seg, L, p0 = seg[keep], L[keep], pts[:-1][keep]
    if not len(seg):
        return {}
    samples = []
    for (dx, dy), l, (x0, y0) in zip(seg, L, p0):
        for t in np.arange(0, l, 2.0):
            samples.append((x0 + dx * t / l, y0 + dy * t / l, -dy / l, dx / l))   # point + its left normal
    S = np.array(samples)
    off = np.arange(-reach, reach + 1, 1.0)
    X = S[:, 0:1] + S[:, 2:3] * off[None, :]
    Y = S[:, 1:2] + S[:, 3:4] * off[None, :]
    out = {}
    for k, f in F.items():
        prof = _sample(f, X, Y)                                    # rows: stroke points, cols: offset
        mean = prof.mean(0)
        left = prof[:, (off >= 10) & (off <= 30)].mean(1)
        right = prof[:, (off <= -10) & (off >= -30)].mean(1)
        d = left - right
        scatter = float(np.std(f)) or 1.0
        gy, gx = np.gradient(f)
        g = np.hypot(gx, gy)
        on = _sample(g, S[:, 0:1], S[:, 1:2]).ravel()
        out[k] = {"step": round(float(d.mean()), 3), "step_z": round(float(d.mean() / scatter), 2),
                  "same_sign_share": round(float((np.sign(d) == np.sign(d.mean())).mean()), 2),
                  "ridge_follows": round(float((on > np.percentile(g, 90)).mean()), 2),
                  "profile": [round(float(v), 3) for v in mean[::4]]}
    return out


def plot(F: dict, box: tuple, strokes: list, title: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x0, y0, x1, y1 = box
    step = max(1, int(np.ceil(max(x1 - x0, y1 - y0) / 220)))       # a 220-ish grid keeps the surfaces legible
    yy, xx = np.mgrid[y0:y1:step, x0:x1:step]
    fig = plt.figure(figsize=(16, 8.4), facecolor="#111")
    for i, (k, what) in enumerate(FIELDS):
        Z = F[k][y0:y1:step, x0:x1:step]
        ax = fig.add_subplot(2, 4, i + 1, projection="3d", facecolor="#111")
        ax.plot_surface(xx, yy, Z, cmap="viridis", linewidth=0, antialiased=True, rstride=1, cstride=1)
        for s in strokes:
            zs = _sample(F[k], s[:, 0:1], s[:, 1:2]).ravel()
            ax.plot(s[:, 0], s[:, 1], zs + 0.02 * (np.ptp(Z) or 1), color="red", lw=2.2)
        ax.set_title(f"{k}  ({what})", color="w", fontsize=10)
        ax.view_init(elev=52, azim=-62)
        ax.invert_yaxis()
        ax.tick_params(colors="#999", labelsize=6)
        ax2 = fig.add_subplot(2, 4, i + 5)
        ax2.imshow(F[k][y0:y1, x0:x1], cmap="viridis", extent=(x0, x1, y1, y0))
        for s in strokes:
            ax2.plot(s[:, 0], s[:, 1], color="red", lw=1.4)
        ax2.set_title(f"{k} from above", color="w", fontsize=9)
        ax2.tick_params(colors="#999", labelsize=6)
    fig.suptitle(title, color="w", fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, facecolor="#111")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("tid")
    ap.add_argument("--edge", type=int, default=0, help="one edge number (default: every edge)")
    ap.add_argument("--pins", action="store_true", help="probe the crosshairs (300 px box each) instead of edges")
    ap.add_argument("--margin", type=int, default=120)
    a = ap.parse_args()
    d, jpg = _find(a.tid)
    bgr = cv2.imdecode(np.fromfile(str(jpg), np.uint8), cv2.IMREAD_COLOR)
    H, W = bgr.shape[:2]
    F = fields(bgr)
    rep = {"tid": a.tid, "render": jpg.relative_to(ROOT).as_posix(), "items": []}
    items = ([("pin", q["n"], np.array([[q["x"] - 1, q["y"]], [q["x"] + 1, q["y"]]], float), q.get("note") or "")
              for q in d.get("pins", [])] if a.pins else
             [("edge", q["n"], np.array(q["pts"], float), q.get("note") or "") for q in d.get("edges", [])
              if not a.edge or q["n"] == a.edge])
    if not items:
        print(f"{a.tid}: no {'crosshairs' if a.pins else 'drawn edges'} in {jpg.parent.name}/{a.tid}.defects.json")
        return 1
    for kind, n, pts, note in items:
        m = 150 if kind == "pin" else a.margin
        x0, y0 = max(int(pts[:, 0].min()) - m, 0), max(int(pts[:, 1].min()) - m, 0)
        x1, y1 = min(int(pts[:, 0].max()) + m, W), min(int(pts[:, 1].max()) + m, H)
        row = {"kind": kind, "n": n, "note": note, "box": [x0, y0, x1, y1]}
        if kind == "edge":
            row["across"] = across(F, pts)
        png = OUT / a.tid / f"{kind}{n}.png"
        plot(F, (x0, y0, x1, y1), [pts] if kind == "edge" else [], f"{a.tid} {kind} {n}: {note}", png)
        row["png"] = png.relative_to(ROOT).as_posix()
        rep["items"].append(row)
        ac = row.get("across", {})
        print(f"{kind} {n} '{note}' box {x0},{y0}-{x1},{y1} -> {row['png']}" +
              ("".join(f"\n   {k:7} step {v['step']:+.2f} (z {v['step_z']:+.2f}, same side {v['same_sign_share']:.0%}, "
                       f"ridge on the stroke {v['ridge_follows']:.0%})" for k, v in ac.items())))
    (OUT / a.tid).mkdir(parents=True, exist_ok=True)
    (OUT / a.tid / "probe.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
