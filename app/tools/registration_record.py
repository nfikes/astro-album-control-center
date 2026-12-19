#!/usr/bin/env python3
"""The stack's own registration, kept: every sub's exact transform onto the reference.

Siril's `register -2pass` star-matches every sub against one reference: a plate solve of
each frame against the others, exact to a fraction of a pixel. The stack used to throw it
away with its scratch. It is kept next to the master as <tid>_master.reg.json:
  {"ref": the frame the transforms map onto, "w", "h": sub size in px,
   "H": {name: [h00 .. h22]}, "wfwhm": {name: px}, "round": {name: 0..1}}
H maps a frame's pixels onto the reference's (Siril's convention, checked against the
master's own noise in check()).

Owner, 2026-11-26: "Reference by coverage and crop are all plate solve based, all you would
need to do is find the median plate solved frame and for crop it is based on how many plate
solved frames cover one frame where to draw the line to crop."
  median_ref(rec)      the frame nearest the night's median rotation and median pointing,
                       among frames at least as sharp and round as the median sub (so the
                       stack's 3-sigma quality filters can never drop it)
  coverage(rec, ref)   share of the subs covering each 20 px cell of the master, when
                       stacked onto `ref`
  crop(cov, thr)       where to draw the lines: the largest box every cell of which is
                       covered by at least `thr` of the subs

    python tools/registration_record.py <seq file> <subs dir>   # check a .seq by hand
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

CELL = 20                         # px per coverage cell on the master grid
TRIM = 100                        # the master is the reference frame less 100 px a side
MIN_COVER = 0.60                  # a cell kept by the crop is covered by >= 60% of the subs


def read_seq(seqf: Path, names: list[str]) -> dict | None:
    """Transforms from a Siril .seq after `register` (-2pass or not). `names`: the
    sequence's images in order (the sorted file names `convert` was given)."""
    imgs, regs = [], {}
    for ln in seqf.read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.startswith("I "):
            imgs.append(int(ln.split()[1]))
        elif ln.startswith("R") and " H " in ln:
            layer, rest = ln.split(None, 1)
            regs.setdefault(layer, []).append(ln.split())
    if not regs or len(imgs) != len(names):
        return None
    # the layer that was registered: its transforms are not all zero
    rows = next((r for r in regs.values()
                 if any(abs(float(x)) > 0 for p in r for x in p[p.index("H") + 1:p.index("H") + 10])),
                None)
    if rows is None or len(rows) != len(names):
        return None
    H, wf, rd = {}, {}, {}
    for i, p in zip(imgs, rows):
        k = p.index("H")
        h = [float(x) for x in p[k + 1:k + 10]]
        if not any(h):
            continue                                  # not registered (dropped by Siril)
        n = names[i]
        H[n], wf[n], rd[n] = h, float(p[2]), float(p[3])
    ident = [n for n, h in H.items() if np.allclose(h, [1, 0, 0, 0, 1, 0, 0, 0, 1], atol=1e-6)]
    if not ident:
        return None
    return {"ref": ident[0], "H": H, "wfwhm": wf, "round": rd}


def merge(parts: list[dict], onto: str) -> dict | None:
    """Batches registered separately, each containing `onto`: re-express all onto it."""
    out = {"ref": onto, "H": {}, "wfwhm": {}, "round": {}}
    for r in parts:
        if onto not in r["H"]:
            return None
        inv = np.linalg.inv(np.array(r["H"][onto]).reshape(3, 3))
        for n, h in r["H"].items():
            m = inv @ np.array(h).reshape(3, 3)
            out["H"][n] = list((m / m[2, 2]).ravel())
            out["wfwhm"][n], out["round"][n] = r["wfwhm"][n], r["round"][n]
    return out


def save(rec: dict, dest: Path, w: int, h: int) -> None:
    rec = dict(rec, w=w, h=h)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    tmp.replace(dest)


def load(tid: str, root: Path) -> dict | None:
    p = root / "siril" / tid / "output" / f"{tid}_master.reg.json"
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def onto(rec: dict, ref: str) -> dict[str, np.ndarray]:
    """Every frame's transform onto `ref` (any frame of the record)."""
    inv = np.linalg.inv(np.array(rec["H"][ref]).reshape(3, 3))
    return {n: inv @ np.array(h).reshape(3, 3) for n, h in rec["H"].items()}


def median_ref(rec: dict) -> str:
    """The frame nearest the median rotation and median pointing of all the subs."""
    T = onto(rec, rec["ref"])
    w, h = rec["w"], rec["h"]
    c = np.array([w / 2, h / 2, 1.0])
    names = list(T)
    rot = np.array([math.atan2(T[n][1, 0], T[n][0, 0]) for n in names])
    rot = np.angle(np.exp(1j * (rot - np.angle(np.exp(1j * rot).mean()))))   # about the circular mean
    xy = np.array([(T[n] @ c)[:2] / (T[n] @ c)[2] for n in names])
    wf = np.array([rec["wfwhm"][n] for n in names])
    rd = np.array([rec["round"][n] for n in names])
    ok = (wf <= np.median(wf)) & (rd >= np.median(rd))
    R = 0.5 * math.hypot(w, h)                      # a turn of the frame, as px at its corner
    d = np.hypot(R * (rot - np.median(rot)), np.hypot(*(xy - np.median(xy, axis=0)).T))
    return names[int(np.argmin(np.where(ok, d, np.inf)))]


def coverage(rec: dict, ref: str, mw: int = 1960, mh: int = 3640) -> np.ndarray:
    """Share of the subs covering each CELL of the master stacked onto `ref`, rows as
    Siril stores them (FITS order, bottom row first)."""
    T = onto(rec, ref)
    w, h = rec["w"], rec["h"]
    u = (np.arange(mw // CELL) + 0.5) * CELL + TRIM
    v = (np.arange(mh // CELL) + 0.5) * CELL + TRIM
    U, V = np.meshgrid(u, v)
    P = np.stack([U.ravel(), V.ravel(), np.ones(U.size)])
    cov = np.zeros(U.size)
    for m in T.values():
        q = np.linalg.inv(m) @ P                        # the reference's point in this frame
        x, y = q[0] / q[2], q[1] / q[2]
        cov += (x >= 0) & (x < w) & (y >= 0) & (y < h)
    return (cov / max(len(T), 1)).reshape(U.shape)


def crop(cov: np.ndarray, thr: float = MIN_COVER) -> dict:
    """The crop lines in px on the master grid, picture orientation (top = last FITS row)."""
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import coverage_crop as CC
    pic = cov[::-1]                                     # FITS rows are bottom-up
    t, b, l, r = CC.crop_rect(pic, thr)
    kept = (1 - (t + b) / pic.shape[0]) * (1 - (l + r) / pic.shape[1])
    return {"top": t * CELL, "bottom": b * CELL, "left": l * CELL, "right": r * CELL,
            "kept": round(kept, 4), "min_cover": thr}


ALLOW_BAD = 0.45       # owner 2026-11-28: "about maybe 30% of the bad edge", then "make the crops a bit bigger" (30% -> 45%)
MIN_BAD = 0.02         # under 2% of the frame poorly covered: no crop at all
MIN_KEEP = 0.50        # a crop that would keep less than this is flagged, not applied


def native_crop(cov: np.ndarray, aspect: float, thr: float = MIN_COVER, allow: float = ALLOW_BAD,
                hard: np.ndarray | None = None) -> dict:
    """The crop at the telescope's own frame shape (owner 2026-11-28): "crop using the same aspect
    ratio that the native image came in as and you are allowed about maybe 30% of the bad edge in
    the image. I just don't want weird sliver images and we can state that it is cropped."

    `aspect` = the native width / height (the subs' NAXIS1 / NAXIS2). The largest box of exactly
    that shape that holds the frame's centre (the subject) and leaves at most `allow` of the
    poorly covered cells (< thr of the subs) inside; the most centred of the equals. In px on the
    master grid, picture orientation (top = last FITS row)."""
    pic = cov[::-1] < thr                               # FITS rows are bottom-up
    H, W = pic.shape
    hd = np.zeros_like(pic) if hard is None else np.asarray(hard, bool)   # picture orientation
    bad = int(pic.sum())
    if bad <= MIN_BAD * pic.size and not hd.any():
        return {"crop": False, "why": f"only {100 * bad / pic.size:.1f}% of the frame poorly covered"}
    ii = np.pad(pic.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    ih = np.pad(hd.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))   # lit obstructions: all out
    cap = allow * bad
    cy, cx = H / 2, W / 2
    for hc in range(H, int(H * 0.3), -1):
        wc = int(round(hc * aspect))
        if wc > W:
            continue
        if wc < 4:
            break
        best = None
        for y0 in range(0, H - hc + 1):
            if not (y0 <= cy - 0.1 * H and y0 + hc >= cy + 0.1 * H):
                continue                                # the subject (frame centre +-10%) stays in
            for x0 in range(0, W - wc + 1):
                if not (x0 <= cx - 0.1 * W and x0 + wc >= cx + 0.1 * W):
                    continue
                inside = ii[y0 + hc, x0 + wc] - ii[y0, x0 + wc] - ii[y0 + hc, x0] + ii[y0, x0]
                blocked = ih[y0 + hc, x0 + wc] - ih[y0, x0 + wc] - ih[y0 + hc, x0] + ih[y0, x0]
                if inside <= cap and blocked == 0:
                    off = abs(y0 + hc / 2 - cy) / H + abs(x0 + wc / 2 - cx) / W
                    key = (inside, off)
                    if best is None or key < best[0]:
                        best = (key, y0, x0)
        if best is not None:
            (inside, _), y0, x0 = best
            kept = hc * wc / pic.size
            out = {"crop": kept >= MIN_KEEP, "left": x0 * CELL, "top": y0 * CELL, "width": wc * CELL,
                   "height": hc * CELL, "of": [W * CELL, H * CELL], "kept": round(kept, 4),
                   "bad_inside": round(inside / max(bad, 1), 3), "aspect": round(aspect, 4), "min_cover": thr,
                   "obstruction": bool(hd.any())}
            if not out["crop"]:
                out["why"] = f"would keep only {100 * kept:.0f}%: flagged for a look, not cropped"
            return out
    return {"crop": False, "why": "no box of the native shape holds the subject with the bad edge out"}


if __name__ == "__main__":
    import sys
    seqf, subs = Path(sys.argv[1]), Path(sys.argv[2])
    names = sorted(p.name for p in subs.glob("*.fit*"))
    rec = read_seq(seqf, names)
    if rec is None:
        raise SystemExit("could not read the registration")
    rec.update(w=2160, h=3840)
    med = median_ref(rec)
    for nm in (rec["ref"], med):
        cv = coverage(rec, nm)
        print(f"{nm}: {100 * (cv >= MIN_COVER).mean():.1f}% of the frame covered by >= 60% of the subs; crop {crop(cv)}")
