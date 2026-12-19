#!/usr/bin/env python3
"""Render inventories: each render folder keeps an inventory of what is in it (owner 2026-12-02: "each folder
should keep inventory managed by inventory scripts"). The Image inspector's bins read these files; they are
rewritten whenever the folder changes (a Confirm / Deny, a redo-review render, Ship) and rebuilt on read when the
folder is newer than its inventory.

    python tools/render_inventory.py            # rebuild all three
    python tools/render_inventory.py --check    # print the counts only

  shipping_review/review/_inventory.json    REVIEW: every fresh render to rate, with its open labels
  shipping_review/confirm/_inventory.json   CONFIRM: the staging pile; each photo is "new" (not in the album)
                                            or "override" (+ the album file it replaces)
  shipping_review/deny/_inventory.json      DENY: queued for re-render (and whether its new render is back)
  data/inventory/album.json                                  ALBUM: photos/*_conditioned.jpg (photos/ is
                                                             published, so its inventory lives in data/)

Stdlib only: the app's own Python (Start Album.exe) runs it too.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "pipeline"), str(ROOT / "src")]
from bins import ALBUM, CONFIRM, DENY, REVIEW

PHOTOS = ALBUM
INV = {"review": REVIEW / "_inventory.json", "confirm": CONFIRM / "_inventory.json", "deny": DENY / "_inventory.json",
       "album": ROOT / "data" / "inventory" / "album.json"}
DIRS = {"review": REVIEW, "confirm": CONFIRM, "deny": DENY, "album": ALBUM}


def _load(p: Path, default):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _squash(s: str) -> str:
    return "".join(ch for ch in s.lower() if ch.isalnum())


def album_index() -> dict:
    """target id -> the album's newest conditioned photo (by the target's ship stem, else by name)."""
    files = sorted(PHOTOS.glob("*_conditioned.jpg"))
    by_name = {}
    for f in files:
        by_name[_squash(f.name.rsplit("_", 2)[0])] = f.name
    out = {}
    try:
        import pipelines
        for tid, t in pipelines.TARGETS.items():
            stem = t.ship_stem or t.obj_name
            hit = [f.name for f in files if f.name.rsplit("_", 2)[0] == stem]
            if hit:
                out[tid] = hit[-1]
    except Exception:                                    # noqa: BLE001 -- the name match below still works
        pass
    return out, by_name


def _write(key: str, photos: dict) -> dict:
    doc = {"folder": DIRS[key].relative_to(ROOT).as_posix(), "updated": dt.datetime.now().isoformat(timespec="seconds"),
           "count": len(photos), "photos": photos}
    INV[key].parent.mkdir(parents=True, exist_ok=True)
    INV[key].write_text(json.dumps(doc, indent=1), encoding="utf-8", newline="\n")
    return doc


def build_review() -> dict:
    photos = {}
    for p in sorted(REVIEW.glob("*.jpg")):
        d = _load(p.with_suffix(".defects.json"), {})
        photos[p.stem] = {"file": p.name, "status": d.get("status", "unscanned"),
                          "labels": [t["defect"] for t in d.get("tags", []) if t["status"] in ("suspected", "recheck", "confirmed")]}
    return _write("review", photos)


def build_deny() -> dict:
    queue = _load(ROOT / "data" / "rerender_queue.json", {}).get("targets", {})
    photos = {}
    for p in sorted(DENY.glob("*.jpg")):
        d = _load(p.with_suffix(".defects.json"), {})
        photos[p.stem] = {"file": p.name, "queued": queue.get(p.stem),
                          "labels": [t["defect"] for t in d.get("tags", []) if t["status"] == "confirmed"],
                          "rerendered": (REVIEW / p.name).exists()}   # its new render is back in review/ to rate
    return _write("deny", photos)


_EXP = None


def _exposure(name: str) -> float:
    """A Seestar sub's exposure from its name: Light_<obj>_20.0s_IRCUT_20261201-215359.fit -> 20.0."""
    import re
    m = re.search(r"_(\d+(?:\.\d+)?)s_", name)
    return float(m.group(1)) if m else 0.0


def _master_subs(tid: str) -> list:
    d = _load(ROOT / "siril" / tid / "output" / f"{tid}_master.subs.json", {})
    subs = d.get("subs") or []
    return [str(n) for n in subs] if isinstance(subs, dict) else         [str(s if isinstance(s, str) else (s.get("name") or s.get("file") or "")) for s in subs]


def staged_seconds(tid: str):
    """Exact: the subs the staged render's master was stacked from (siril/<id>/output/<id>_master.subs.json)."""
    names = _master_subs(tid)
    total = sum(_exposure(n) for n in names)
    return (total, len(names)) if total else (None, 0)


def staged_filters(tid: str) -> dict:
    """The same staged credit split by IRCUT / LP (names only; no headers)."""
    try:
        import sub_filter as SF
        return SF.breakdown_names(_master_subs(tid))
    except Exception:                                    # noqa: BLE001 -- an old layout simply has no split
        return {}


def album_seconds(tid: str, album_file: str):
    """What the album photo had, as near as the files tell: of the subs the staged render's stack uses, those
    captured before the album photo was rendered (its file time). Same selection rules as today's stack, so the
    difference is exactly the new subs since then (a folder shared with another target, or subs a coverage rule
    leaves out, would otherwise inflate it: M 17's folder holds NGC 6605's subs too)."""
    import datetime as _dt
    import re
    made = _dt.datetime.fromtimestamp((PHOTOS / album_file).stat().st_mtime)
    total, n = 0.0, 0
    for name in _master_subs(tid):
        m = re.search(r"_(\d{8})-(\d{6})\.fit", name)
        if m and _dt.datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S") < made:
            total += _exposure(name); n += 1
    return total, n


def build_confirm() -> dict:
    idx, by_name = album_index()
    old = _load(INV["confirm"], {}).get("photos", {})
    photos = {}
    for p in sorted(CONFIRM.glob("*.jpg")):
        rep = idx.get(p.stem) or by_name.get(_squash(p.stem))
        now_s, now_n = staged_seconds(p.stem)
        was_s, was_n = album_seconds(p.stem, rep) if rep else (0.0, 0)
        fsplit = staged_filters(p.stem)
        photos[p.stem] = {"file": p.name, "kind": "override" if rep else "new", "replaces": rep,
                          "hours": round(now_s / 3600, 2) if now_s else None, "subs": now_n,
                          "filters": fsplit,
                          "album_hours": round(was_s / 3600, 2) if was_s is not None else None, "album_subs": was_n,
                          "staged": (old.get(p.stem) or {}).get("staged") or dt.date.fromtimestamp(p.stat().st_mtime).isoformat()}
    return _write("confirm", photos)


def build_album() -> dict:
    idx, _ = album_index()
    tid = {v: k for k, v in idx.items()}
    photos = {f.stem: {"file": f.name, "target": tid.get(f.name)} for f in sorted(PHOTOS.glob("*_conditioned.jpg"))}
    return _write("album", photos)


BUILD = {"review": build_review, "confirm": build_confirm, "deny": build_deny, "album": build_album}


def get(key: str) -> dict:
    """The folder's inventory; rebuilt when missing or older than the folder (a file added or removed)."""
    inv = INV[key]
    if not inv.exists() or DIRS[key].stat().st_mtime > inv.stat().st_mtime + 1:
        return BUILD[key]()
    return _load(inv, None) or BUILD[key]()


def refresh(*keys: str) -> None:
    for k in keys or BUILD:
        BUILD[k]()


if __name__ == "__main__":
    if "--check" not in sys.argv:
        refresh()
    for k in BUILD:
        d = get(k)
        extra = ""
        if k == "confirm":
            kinds = [v["kind"] for v in d["photos"].values()]
            extra = f"  (override {kinds.count('override')}, new {kinds.count('new')})"
        print(f"{k:8} {d['count']:4d}  {INV[k].relative_to(ROOT).as_posix()}{extra}")
