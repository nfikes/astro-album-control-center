#!/usr/bin/env python3
"""Lit obstructions (trees, branches, a roof edge lit by the house) in a finished render.

Owner 2026-11-28 (NGC 1365: lit foliage in all 4 subs): the pipeline has to adapt to whatever a
night brings -- "Our pipeline adapts to all the weird stuff that may come into the system". The
stacker's old tree test scored corner DARKNESS and missed lit foliage entirely; this looks for it
in the picture itself:

    broad light   the render with its stars removed (a 31 px median) standing more than 12 sigma
                  above its own sky
    obstruction   such light in one connected piece that TOUCHES the frame's edge, is at least
                  0.3% of the frame, and does not hold the subject (the frame's centre, +-10%):
                  a galaxy filling the frame is the subject, never an obstruction
    margin        each piece grown by 30 px, so the crop clears its soft edge

Every class (2026-11-28, IC 4592's tree): on all 27 nebula renders it flagged only IC 4592 (the
tree, 15%) and a horizon-glow strip on IC 4604's bottom edge (0.7%) -- no nebulosity: a nebula's
broad light did not reach 12 sigma at the frame's edge on any of them. pipelines._crop_shipped
makes the 9:16 crop leave every obstruction out.

    python tools/obstruction.py <render.jpg> [...]
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

SIGMA = 12.0
MIN_FRAC = 0.003
MARGIN = 30


def detect(img: np.ndarray) -> np.ndarray:
    """Boolean H x W mask of lit obstructions in a BGR or RGB uint8 render (picture orientation)."""
    H, W = img.shape[:2]
    smooth = cv2.medianBlur(img, 31).astype(np.float32).mean(axis=2)
    sky = float(np.median(smooth))
    s = 1.4826 * float(np.median(np.abs(smooth - sky))) or 1.0
    lit = ((smooth - sky) > SIGMA * max(s, 0.5)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(lit, connectivity=8)
    cy0, cy1, cx0, cx1 = int(0.4 * H), int(0.6 * H), int(0.4 * W), int(0.6 * W)
    centre = set(np.unique(lab[cy0:cy1, cx0:cx1]).tolist())
    keep = np.zeros(n, bool)
    for i in range(1, n):
        x, y, w, h, area = st[i]
        edge = x == 0 or y == 0 or x + w >= W or y + h >= H
        keep[i] = edge and area >= MIN_FRAC * H * W and i not in centre
    m = keep[lab].astype(np.uint8)
    if m.any():
        m = cv2.dilate(m, np.ones((2 * MARGIN + 1, 2 * MARGIN + 1), np.uint8))
    return m > 0


def cells(mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """The mask on a coarser grid (rows, cols): a cell is obstructed if any of it is."""
    return cv2.resize(mask.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_AREA) > 0


if __name__ == "__main__":
    for a in sys.argv[1:]:
        im = cv2.imdecode(np.fromfile(a, np.uint8), cv2.IMREAD_COLOR)
        m = detect(im)
        print(f"{Path(a).name:28s} obstruction {100 * m.mean():5.2f}% of the frame")
