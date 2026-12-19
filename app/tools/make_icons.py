#!/usr/bin/env python3
"""Make the app and website icons (web/icons/) from one of our own photos (owner 2026-12-06: "the app icon uses an old
NGC 7000 image, can you update it to the latest? Same with the icon for the public website").

    python tools/make_icons.py --src <image> [--box X,Y,SIDE | --like web/icons/icon-512.png]
    (2026-12-06: the NGC 7000 milestone's Cygnus Wall, --box 0,950,1100)

--like keeps the old icon's framing: the old icon is found in the source by template matching over scales (the album and
the milestone share one sky grid), and the same square is cut from the new picture. Writes icon-512, icon-maskable-512,
icon-192, apple-touch-icon-180, favicon-32 and the multi-size icon.ico (Start Album.exe takes it at its next build).
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
ICONS = ROOT / "web" / "icons"


def read(p: Path) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def find(src: np.ndarray, icon: np.ndarray) -> tuple[int, int, int, float]:
    """Where the old icon sits in src: (x, y, side, score), side in src pixels."""
    g = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY).astype(np.float32)
    t0 = cv2.cvtColor(icon, cv2.COLOR_BGR2GRAY).astype(np.float32)
    best = (0, 0, 0, -1.0)
    k = 600 / max(g.shape)                                   # search small, refine nothing: icons are tiny anyway
    gs = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    for side in np.linspace(0.15, 1.0, 35) * min(gs.shape):
        s = int(side)
        if s < 16:
            continue
        t = cv2.resize(t0, (s, s), interpolation=cv2.INTER_AREA)
        r = cv2.matchTemplate(gs, t, cv2.TM_CCOEFF_NORMED)
        _, v, _, loc = cv2.minMaxLoc(r)
        if v > best[3]:
            best = (int(loc[0] / k), int(loc[1] / k), int(s / k), float(v))
    return best


def main() -> int:
    a = sys.argv
    src = Path(a[a.index("--src") + 1])
    img = read(src)
    like = Path(a[a.index("--like") + 1]) if "--like" in a else None
    if "--box" in a:                                          # x,y,side in source pixels, chosen by hand
        x, y, s = (int(v) for v in a[a.index("--box") + 1].split(","))
    elif like:
        x, y, s, score = find(read(Path(a[a.index("--ref") + 1])) if "--ref" in a else img, read(like))
        print(f"old icon found at x {x}, y {y}, side {s} px (match {score:.2f})")
    else:
        s = min(img.shape[:2]); x, y = (img.shape[1] - s) // 2, (img.shape[0] - s) // 2
    sq = Image.fromarray(cv2.cvtColor(img[y:y + s, x:x + s], cv2.COLOR_BGR2RGB))
    for name, n in (("icon-512.png", 512), ("icon-maskable-512.png", 512), ("icon-192.png", 192),
                    ("apple-touch-icon-180.png", 180), ("favicon-32.png", 32)):
        sq.resize((n, n), Image.LANCZOS).save(ICONS / name)
    sq.resize((256, 256), Image.LANCZOS).save(ICONS / "icon.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64),
                                                                      (128, 128), (256, 256)])
    print(f"wrote web/icons/ from {src.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
