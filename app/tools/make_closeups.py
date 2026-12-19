#!/usr/bin/env python3
"""Close-up crops of every before/after pair in a review folder (owner 2026-11-27: "For
anything related to stars or noise I would like closeup side by sides and crops so I
can flip back and forth to see the change myself").

A pair = files "<stem>__1_<what>.jpg", "<stem>__2_<what>.jpg" (and __3_ ...). For each
stem, four spots are found by measurement on the __1 image and cut at the SAME place
from every version:
  stars     the 400 px square with the most bright stars
  sky       the darkest, emptiest 400 px square (deep sky: noise and colour)
  core      the brightest smooth square (the subject)
  edge      a square where the subject fades into the sky (faint outer structure)
Written into <folder>/closeups/ as lossless PNG:
  <stem> (<spot>)__1_<what>.png ...           1:1, same name order: a photo viewer's
  <stem> (<spot>, 2x)__1_<what>.png ...       arrow keys flip between versions
  <stem> (<spot>) side by side.png            all versions in one row, labelled

    python tools/make_closeups.py shipping_review/<folder> [more folders]
    python tools/make_closeups.py --all-since 2026-11-26     # every folder from that date on
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SIDE = 400
PAIR = re.compile(r"^(?P<stem>.+?)__(?P<n>\d)_(?P<what>.+)\.(jpg|jpeg|png)$", re.I)


def read(p: Path) -> np.ndarray | None:
    im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    return im


def spots(im: np.ndarray) -> dict[str, tuple[int, int]]:
    """Top-left corners of the four close-ups, measured on the 'now' image."""
    h, w = im.shape[:2]
    L = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32)
    s = SIDE
    if h < s * 2 or w < s * 2:
        return {}
    smooth = cv2.medianBlur(cv2.resize(L, (w // 4, h // 4), interpolation=cv2.INTER_AREA).astype(np.uint8), 5).astype(np.float32)
    smooth = cv2.resize(smooth, (w, h), interpolation=cv2.INTER_LINEAR)
    hp = L - cv2.GaussianBlur(L, (0, 0), 4)
    stars = ((hp == cv2.dilate(hp, np.ones((9, 9), np.uint8))) & (hp > np.percentile(hp, 99.6))).astype(np.float32)
    m = int(0.04 * min(h, w))                                   # keep off the very edge
    best = {}
    step = s // 2
    cands = [(y, x) for y in range(m, h - s - m, step) for x in range(m, w - s - m, step)]
    if not cands:
        return {}
    lvl = np.array([float(np.median(smooth[y:y + s, x:x + s])) for y, x in cands])
    nst = np.array([float(stars[y:y + s, x:x + s].sum()) for y, x in cands])
    best["stars"] = cands[int(np.argmax(nst))]
    best["sky"] = cands[int(np.argmin(lvl + 0.002 * nst * (lvl.max() - lvl.min() + 1)))]
    best["core"] = cands[int(np.argmax(lvl))]
    lo, hi = np.percentile(lvl, 10), lvl.max()
    target = lo + 0.25 * (hi - lo)                               # where the subject fades out
    best["edge"] = cands[int(np.argmin(np.abs(lvl - target) + 0.0005 * nst))]
    return best


SKIPPED: list[str] = []


def save(img: np.ndarray, dest: Path) -> None:
    """Write a PNG; a file open in a viewer (Windows locks it) is skipped and reported."""
    try:
        cv2.imencode(".png", img)[1].tofile(str(dest))
    except OSError:
        SKIPPED.append(dest.name)


def label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(out, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 230, 255), 1, cv2.LINE_AA)
    return out


def folder(d: Path) -> int:
    groups: dict[str, list[tuple[int, str, Path]]] = {}
    for p in sorted(d.iterdir()):
        mm = PAIR.match(p.name)
        if mm and p.is_file():
            groups.setdefault(mm["stem"], []).append((int(mm["n"]), mm["what"], p))
    out = d / "closeups"
    n = 0
    for stem, vs in groups.items():
        vs.sort()
        if len(vs) < 2 or re.search(r"1-1|1:1|close|crop", stem):   # already a close-up pair
            continue
        ims = [(k, what, read(p)) for k, what, p in vs]
        base = ims[0][2]
        if base is None:
            continue
        H, W = base.shape[:2]
        ims = [(k, what, im if im is not None and im.shape[:2] == (H, W) else
                (cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA) if im is not None else None)) for k, what, im in ims]
        out.mkdir(exist_ok=True)
        for name, (y, x) in spots(base).items():
            row = []
            for k, what, im in ims:
                if im is None:
                    continue
                c = im[y:y + SIDE, x:x + SIDE]
                save(c, out / f"{stem} ({name})__{k}_{what}.png")
                if name in ("stars", "sky"):
                    c2 = cv2.resize(c[SIDE // 4:3 * SIDE // 4, SIDE // 4:3 * SIDE // 4], (SIDE, SIDE), interpolation=cv2.INTER_NEAREST)
                    save(c2, out / f"{stem} ({name}, 2x)__{k}_{what}.png")
                row += [label(c, f"{k} {what}"), np.full((SIDE, 6, 3), 255, np.uint8)]
                n += 1
            if row:
                where = f"at {x + SIDE // 2} px across, {y + SIDE // 2} px down"
                sbs = np.hstack(row[:-1])
                head = label(np.zeros((22, sbs.shape[1], 3), np.uint8), f"{stem} ({name}) {where}")
                save(np.vstack([head, sbs]), out / f"{stem} ({name}) side by side.png")
    return n


def main() -> int:
    a = sys.argv[1:]
    if a and a[0] == "--all-since":
        since = a[1]
        ds = [p for p in sorted((ROOT / "shipping_review").iterdir()) if p.is_dir() and p.name[:10] >= since]
    else:
        ds = [Path(x) for x in a]
    for d in ds:
        print(f"{d.name}: {folder(d)} close-ups", flush=True)
    if SKIPPED:
        print(f"not overwritten (open in a viewer?): {', '.join(SKIPPED)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
