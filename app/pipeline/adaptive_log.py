#!/usr/bin/env python3
"""Every adaptive step's per-photo curve, kept as an ANCHOR POINT (owner 2026-11-28: "Our own
pipeline should have curves for each image with measurements so it can be adaptive in reducing
these artifacts" -- "Each new image is an anchorpoint in those curves or a support vector in a
sense").

A step that chooses its own strength per photo (the cluster sky's blur, the star curve's power, the
core shoulder, the crop) records what it measured at each candidate and what it picked, under the
step's name and the photo's id, in data/adaptive_curves.json. The rule's thresholds can then be
fitted across the album and the owner's ratings, instead of being set by hand.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

LOG = Path(__file__).resolve().parent.parent / "data" / "adaptive_curves.json"


def record(step: str, tid: str, picked, curve=None, **extra) -> None:
    try:
        d = json.loads(LOG.read_text(encoding="utf-8")) if LOG.exists() else {}
        d.setdefault(step, {})[tid] = {"picked": picked, "curve": curve, "date": time.strftime("%Y-%m-%d %H:%M"),
                                       **extra}
        tmp = LOG.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=1, sort_keys=True, default=float), encoding="utf-8")
        tmp.replace(LOG)
    except (OSError, ValueError):
        pass
