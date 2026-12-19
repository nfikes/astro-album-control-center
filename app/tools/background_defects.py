#!/usr/bin/env python3
"""Rank the album's conditioned renders by background defects. Read-only.

A cluster or galaxy field should sit on flat, neutral sky. Light pollution,
cloud glow or an incomplete background extraction leaves a large-scale wash
instead -- NGC 884's red lower third and NGC 869's brown glow (2026-10-22),
which read as nebulosity that is not there. Measured on the SKY only (stars
and the brightest 10% masked out), at large scale (blurred to ~100 px):

  wash    spread of sky brightness across the frame (p95 - p5, 0-255)
  tint    spread of sky colour (Lab a*/b* chroma, p95 - p5)
  grid    row/column banding: how much of the sky's variance lines up in
          straight rows or columns (a drizzle/coverage grid)

Writes a ranked table and a contact sheet of the worst renders.

    python tools/background_defects.py [--top 24] [--preset cluster]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))


def measure(p: Path) -> dict:
    return measure_img(cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR))


def spots(im: np.ndarray) -> dict:
    """Mid-scale (20-80 px) sky structure: blotchiness, deepest dark spot and
    brightest leftover patch -- the holes and halos the sky cleaning can make
    (NGC 7331's hole in frame_sky v9, NGC 7078's halos in v14)."""
    L = im.astype(np.float32).mean(axis=2)
    L = cv2.resize(L, (L.shape[1] // 2, L.shape[0] // 2), interpolation=cv2.INTER_AREA)
    sky = L <= np.percentile(L, 85)
    sky = cv2.erode(sky.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    w = sky.astype(np.float32)
    sm = lambda s: (cv2.GaussianBlur(np.where(sky, L, 0), (0, 0), s)
                    / np.maximum(cv2.GaussianBlur(w, (0, 0), s), 1e-3))
    b = sm(5) - sm(20)
    return {"blotch": float(b[sky].std()), "dip": float(np.percentile(b[sky], 0.5)),
            "bump": float(np.percentile(b[sky], 99.5))}


def measure_img(im: np.ndarray) -> dict:
    """measure() for an 8-bit BGR image already in memory."""
    full = im
    im = cv2.resize(im, (im.shape[1] // 4, im.shape[0] // 4), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2Lab).astype(np.float32)
    L = lab[..., 0]
    # Choose sky from a SMOOTHED L: on a flat (cleaned) sky the p90 cut ran
    # through the noise, the 5x5 erosion left 13% of the frame in specks and
    # the mask below came out empty (M 22, 2026-11-19).
    Ls = cv2.GaussianBlur(L, (0, 0), 2)
    sky = Ls <= np.percentile(Ls, 90)
    sky &= cv2.erode(sky.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    def big(x):                       # large-scale, sky-only (normalised blur)
        w = cv2.GaussianBlur(sky.astype(np.float32), (0, 0), 25)
        return cv2.GaussianBlur(np.where(sky, x, 0), (0, 0), 25) / np.maximum(w, 1e-3)
    Lb, ab, bb = big(L), big(lab[..., 1] - 128), big(lab[..., 2] - 128)
    m = cv2.GaussianBlur(sky.astype(np.float32), (0, 0), 25) > 0.3
    wash = float(np.percentile(Lb[m], 95) - np.percentile(Lb[m], 5)) * 100 / 255
    ch = np.hypot(ab, bb)
    tint = float(np.percentile(ch[m], 95) - np.percentile(ch[m], 5))
    s = np.where(sky, L - cv2.GaussianBlur(L, (0, 0), 3), 0)
    rows, cols = s.mean(axis=1), s.mean(axis=0)
    grid = float((rows.std() + cols.std()) / max(s[sky].std(), 1e-6))
    return {"wash": wash, "tint": tint, "grid": grid, **spots(full)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--top", type=int, default=24)
    ap.add_argument("--preset", default="", help="only targets of this preset")
    a = ap.parse_args()
    import pipelines as P
    stem_preset = {(t.ship_stem or t.obj_name): t.preset for t in P.TARGETS.values()}
    rows = []
    for p in sorted((ROOT / "photos").glob("*_conditioned.jpg")):
        stem = p.name.rsplit("_", 2)[0]
        pre = stem_preset.get(stem, "?")
        if a.preset and pre != a.preset:
            continue
        r = measure(p)
        rows.append((p, pre, r))
    # one score: each measure as a multiple of its median across the album
    med = {k: float(np.median([r[k] for _, _, r in rows])) for k in ("wash", "tint", "grid")}
    for _, _, r in rows:
        r["score"] = max(r[k] / max(med[k], 1e-6) for k in ("wash", "tint", "grid"))
    rows.sort(key=lambda x: -x[2]["score"])
    print(f"{len(rows)} renders; album medians wash {med['wash']:.1f} tint {med['tint']:.1f} grid {med['grid']:.3f}")
    print(f"{'render':48} {'preset':8} {'wash':>5} {'tint':>5} {'grid':>6} {'x med':>6}")
    for p, pre, r in rows[:a.top]:
        print(f"{p.name[:48]:48} {pre:8} {r['wash']:5.1f} {r['tint']:5.1f} {r['grid']:6.3f} {r['score']:6.1f}")
    W, H = 220, 400
    n = min(a.top, len(rows)); cols = 8
    sheet = np.zeros(((H + 22) * ((n + cols - 1) // cols), W * cols, 3), np.uint8)
    for i, (p, _, r) in enumerate(rows[:n]):
        im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
        im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
        y, x = (i // cols) * (H + 22), (i % cols) * W
        sheet[y + 22:y + 22 + H, x:x + W] = im
        cv2.putText(sheet, f"{p.name.rsplit('_', 2)[0][:16]} {r['score']:.1f}x", (x + 4, y + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (88, 164, 224), 1)
    out = ROOT / "shipping_review" / "background_defects.jpg"
    cv2.imwrite(str(out), sheet)
    print(f"contact sheet: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
