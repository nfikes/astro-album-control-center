#!/usr/bin/env python3
"""Put each new render beside the photo the album has now, for review by eye.

After a Recondition, before Ship to album: the owner looks at every pair and
decides what goes back in. Nothing here ships, renders or changes the album.

  python tools/make_review_pairs.py --since "2026-11-26 15:20" --name full_rerender

Writes shipping_review/<date>_<name>/:
  <Name>__1_album.jpg   what the album shows today (photos/<stem>_*_conditioned.jpg)
  <Name>__2_new.jpg     the new render (siril/<id>/output/<id>full_protected.jpg)
  _measures.txt         per pair: sky level and tint, subject brightness, colour,
                        fine sky noise; sorted by how much the picture changed
A target with no album photo yet gets only __2_new (marked NEW); a held one is
marked HELD with the reason from data/render_hold.json.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT))
import pipelines as P  # noqa: E402


def measures(path: Path) -> dict[str, float]:
    """Global numbers only, so a small crop or shift between the two cannot fake a change."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot read {path}")
    s = 1200 / max(img.shape[:2])
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    sky = L <= np.percentile(L, 40)                      # the darkest 40% is sky
    chroma = np.hypot(a, b)
    hi = L >= np.percentile(L, 99)                       # brightest 1%: subject and stars
    fine = L - cv2.GaussianBlur(L, (0, 0), 2.0)          # < ~4 px grain
    return {
        "sky_L": float(np.median(L[sky])),
        "sky_a": float(np.median(a[sky])),
        "sky_b": float(np.median(b[sky])),
        "bright_L": float(np.median(L[hi])),
        "colour": float(np.mean(chroma[~sky])),
        "grain": float(np.std(fine[sky])),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", required=True, help='renders written after this, e.g. "2026-11-26 15:20"')
    ap.add_argument("--name", default="rerender")
    a = ap.parse_args()
    since = datetime.strptime(a.since, "%Y-%m-%d %H:%M").timestamp()
    out = ROOT / "shipping_review" / f"{datetime.now():%Y-%m-%d}_{a.name}"
    out.mkdir(parents=True, exist_ok=True)
    hold_file = ROOT / "data" / "render_hold.json"
    held = json.loads(hold_file.read_text(encoding="utf-8")).get("held", {}) if hold_file.exists() else {}

    rows, notes = [], []
    for tid, t in sorted(P.TARGETS.items(), key=lambda kv: kv[1].obj_name):
        new = ROOT / "siril" / tid / "output" / f"{tid}full_protected.jpg"
        if not new.exists() or new.stat().st_mtime < since:
            continue
        name = t.obj_name.replace("/", "-")
        stem = t.ship_stem or t.obj_name
        album = sorted((ROOT / "photos").glob(f"{stem}_*_conditioned.jpg"))
        shutil.copy2(new, out / f"{name}__2_new.jpg")
        tag = "HELD" if tid in held else ""
        if not album:
            notes.append(f"{name}: NEW (not in the album yet){' - HELD: ' + held[tid] if tag else ''}")
            continue
        shutil.copy2(album[-1], out / f"{name}__1_album.jpg")
        m0, m1 = measures(album[-1]), measures(new)
        change = (abs(m1["sky_L"] - m0["sky_L"]) + abs(m1["bright_L"] - m0["bright_L"]) / 2
                  + abs(m1["colour"] - m0["colour"]) + 10 * abs(m1["grain"] - m0["grain"]))
        rows.append((change, name, tag, m0, m1, album[-1].name))

    rows.sort(key=lambda r: -r[0])
    lines = [f"Review: new renders (after {a.since}) beside today's album photo.",
             "Columns are album -> new. sky L/a/b: median of the darkest 40% (L 0-100; a/b 0 = neutral grey).",
             "bright L: the brightest 1%. colour: mean CIELAB chroma off the sky. grain: sky noise finer than ~4 px.",
             "Sorted by how much the picture changed (most first). Judge by eye; the numbers only point.", ""]
    hdr = f"{'target':24}{'change':>7}  {'sky L':>11}  {'sky a/b':>21}  {'bright L':>11}  {'colour':>11}  {'grain':>11}"
    lines.append(hdr)
    for change, name, tag, m0, m1, src in rows:
        f = lambda k, d=1: f"{m0[k]:.{d}f}>{m1[k]:.{d}f}"
        ab = f"{m0['sky_a']:+.1f},{m0['sky_b']:+.1f}>{m1['sky_a']:+.1f},{m1['sky_b']:+.1f}"
        lines.append(f"{(name + (' [HELD]' if tag else ''))[:24]:24}{change:7.1f}  {f('sky_L'):>11}  {ab:>21}  "
                     f"{f('bright_L'):>11}  {f('colour'):>11}  {f('grain', 2):>11}")
    if notes:
        lines += ["", "Not in the album yet:"] + [f"  {n}" for n in notes]
    if held:
        lines += ["", "Held by eye (data/render_hold.json), never shipped until released:"] + \
                 [f"  {k}: {v[:110]}" for k, v in held.items()]
    (out / "_measures.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(rows)} pair(s), {len(notes)} new-only -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
