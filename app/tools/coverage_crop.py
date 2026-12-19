#!/usr/bin/env python3
"""How far each stack's under-covered border reaches, from sub headers alone.

The Seestar is alt-az, so every sub is rotated by the parallactic angle of its
moment (tools/footprint.py, fitted to 0.5 deg on plate-solved subs) and offset
by its pointing. Stacked onto the pinned frame, the centre is covered by every
sub and the border by fewer: noisier, and after drizzle and the noise balance,
blotched and off-colour ("artifacting in the lower left and upper right").

Validated on IC 1287 (346 subs, up to 18 deg of rotation, 2026-11-24): the
map predicts the master's measured noise with correlation +0.66, and where
coverage is under 60% the noise is 2.43x the fully covered area. The three
flipped orientations score 1.08-1.64, so the orientation below is the
picture's (x right, y down).

For each target: the coverage map on the master's 1960x3640 grid, then the
largest axis-aligned rectangle in which every point is covered by at least
--min-cover of the subs (greedy: trim the worst outer row or column until
none is short). Written to data/coverage_crop.json as
{tid: {"left", "top", "right", "bottom", "kept", "subs", "max_rot"}},
pixels in the picture's own frame.

    python tools/coverage_crop.py              # every target with a manifest
    python tools/coverage_crop.py ic1287 m22   # some
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import footprint as F
import registration_record as RR  # noqa: E402

OUT = ROOT / "data" / "coverage_crop.json"
CELL = 20                      # px per grid cell on the master grid
NOISE_RISE = 1.25              # a cut cell must be this much noisier than full coverage
MIN_KEPT = 0.50                # a crop bigger than this is not trusted: flagged, not cut


def coverage_map(frames: list[dict], ref: dict) -> np.ndarray:
    nu, nv = F.CROP_W // CELL, F.CROP_H // CELL
    u = (np.arange(nu) + 0.5) / nu - 0.5
    v = (np.arange(nv) + 0.5) / nv - 0.5
    U, V = np.meshgrid(u * F.CROP_W * F.PX_DEG, v * F.CROP_H * F.PX_DEG)
    tr = math.radians(ref["rot"])
    X = U * math.cos(tr) - V * math.sin(tr)
    Y = U * math.sin(tr) + V * math.cos(tr)
    sw, sh = F.SUB_W * F.PX_DEG / 2, F.SUB_H * F.PX_DEG / 2
    cov = np.zeros_like(U)
    for f in frames:
        dx = (f["ra"] - ref["ra"]) * math.cos(math.radians(ref["dec"]))
        dy = f["dec"] - ref["dec"]
        ts = math.radians(f["rot"])
        qx, qy = X - dx, Y - dy
        a = qx * math.cos(ts) + qy * math.sin(ts)
        b = -qx * math.sin(ts) + qy * math.cos(ts)
        cov += (np.abs(a) <= sw) & (np.abs(b) <= sh)
    return cov / max(len(frames), 1)


def crop_rect(cov: np.ndarray, thr: float) -> tuple[int, int, int, int]:
    """(top, bottom, left, right) cells to remove so every kept cell >= thr."""
    t, b, l, r = 0, cov.shape[0], 0, cov.shape[1]
    while t < b - 1 and l < r - 1:
        box = cov[t:b, l:r]
        if box.min() >= thr:
            break
        lines = {"t": box[0], "b": box[-1], "l": box[:, 0], "r": box[:, -1]}
        worst = min(lines, key=lambda k: (lines[k] >= thr).mean())
        if worst == "t":
            t += 1
        elif worst == "b":
            b -= 1
        elif worst == "l":
            l += 1
        else:
            r -= 1
    return t, cov.shape[0] - b, l, cov.shape[1] - r


def _index(tid: str) -> dict:
    idx = {}
    for p in list((ROOT / "siril" / tid / "subs").glob("*.fit")) + \
             list((ROOT / "seestar_stash").glob("*/*.fit")):
        idx.setdefault(p.name, p)
    return idx


def measure(tid: str, thr: float, stash_idx: dict) -> dict | None:
    man = ROOT / "siril" / tid / "output" / f"{tid}_master.subs.json"
    if not man.exists():
        return None
    m = json.loads(man.read_text(encoding="utf-8"))
    names = list(m.get("subs") or [])
    idx = {p.name: p for p in (ROOT / "siril" / tid / "subs").glob("*.fit")}
    look = lambda n: idx.get(n) or stash_idx.get(n)
    pin = m.get("pin")
    # PLATE SOLVED (owner, 2026-11-26): when the stack's own registration is kept, count
    # the subs that actually cover each point of the reference frame. Exact, so no noise
    # confirmation and no flagging; the header model below is only for masters without one.
    rec = RR.load(tid, ROOT)
    if rec and pin not in rec["H"]:
        # an older manifest records the pin as a NUMBER; the pin file holds its name
        try:
            named = (ROOT / "siril" / tid / "reference_frame.txt").read_text(encoding="utf-8").splitlines()[0].strip()
        except (OSError, IndexError):
            named = ""
        pin = named if named in rec["H"] else pin
    if rec and pin in rec["H"]:
        keep = [n for n in names if n in rec["H"]]
        if len(keep) >= 0.9 * len(names):
            sub = dict(rec, H={n: rec["H"][n] for n in keep})
            c = RR.crop(RR.coverage(sub, pin), thr)
            T = RR.onto(sub, pin)
            rot = max(abs(math.degrees(math.atan2(T[n][1, 0], T[n][0, 0]))) for n in T)
            # More than half the frame under-covered: the reference sits off the subs' middle
            # (M 8's box cut half the Lagoon away). Not cut; the median reference fixes these.
            held = c["kept"] < MIN_KEPT
            if held:
                c.update(top=0, bottom=0, left=0, right=0, kept=1.0)
            return {**c, "subs": len(keep), "of": len(names), "max_rot": round(rot, 1),
                    "review": bool(held), "source": "plate solve"}
    pin_p = look(pin) if pin else None
    frames = []
    for n in names:
        p = look(n)
        if p is None:
            continue
        f = F.header_frame(fits.getheader(p))
        if f:
            frames.append(f)
    if not frames:
        return None
    ref = F.header_frame(fits.getheader(pin_p)) if pin_p else frames[0]
    if not ref:
        return None
    cov = coverage_map(frames, ref)
    # CONFIRMED BY THE DATA. The model alone over-reaches where a sub's header
    # pointing is off: NGC 6791 predicted 21% of the frame under 30% coverage
    # with no rise in noise there (correlation +0.06; Helix +0.92, IC 1287
    # +0.56). A cell is cut only where the model says it is short AND the
    # master's own noise is up by --noise-rise over the fully covered cells.
    import cv2
    mp = ROOT / "siril" / tid / "output" / f"{tid}_master.fits"
    d = fits.getdata(mp).astype(np.float32)
    L = (d.mean(axis=0) if d.ndim == 3 else d)[::-1]        # picture orientation
    hp = L - cv2.GaussianBlur(L, (0, 0), 2)
    nv, nu = cov.shape
    th, tw = L.shape[0] // nv, L.shape[1] // nu
    nz = np.array([[np.median(np.abs(hp[i * th:(i + 1) * th, j * tw:(j + 1) * tw]))
                    for j in range(nu)] for i in range(nv)])
    full = np.median(nz[cov >= 0.99]) if (cov >= 0.99).any() else np.median(nz)
    bad = ((cov < thr) & (nz > NOISE_RISE * full)).astype(np.uint8)
    # Rotation damage is a BORDER: keep only bad regions that touch an edge.
    # Interior cells can be noisy for other reasons (dense stars, nebula);
    # chasing them shrank six frames to 0-2% on the first run.
    n, lab = cv2.connectedComponents(bad, connectivity=8)
    edge_ids = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))) - {0}
    bad = np.isin(lab, list(edge_ids))
    t, b, l, r = crop_rect(np.where(bad, 0.0, 1.0), 0.5)
    kept = (1 - (t + b) / cov.shape[0]) * (1 - (l + r) / cov.shape[1])
    review = kept < MIN_KEPT
    if review:                        # the model and the data disagree: do not guess
        t = b = l = r = 0
        kept = 1.0
    return {"top": t * CELL, "bottom": b * CELL, "left": l * CELL, "right": r * CELL,
            "kept": round(kept, 4), "subs": len(frames), "of": len(names),
            "max_rot": round(max(F.rot_diff(f, ref) for f in frames), 1),
            "min_cover": thr, "review": bool(review)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("targets", nargs="*")
    ap.add_argument("--min-cover", type=float, default=0.60)
    a = ap.parse_args()
    ids = a.targets or sorted(p.parent.parent.name for p in
                              (ROOT / "siril").glob("*/output/*_master.subs.json"))
    stash_idx = {p.name: p for p in (ROOT / "seestar_stash").glob("*/*.fit")}
    res = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    for tid in ids:
        r = measure(tid, a.min_cover, stash_idx)
        if r is None:
            print(f"{tid:12s} no manifest or no sub headers")
            continue
        res[tid] = r
        print(f"{tid:12s} {r['subs']:5d}/{r['of']:<5d} rot<={r['max_rot']:5.1f}  "
              f"crop T{r['top']:4d} B{r['bottom']:4d} L{r['left']:4d} R{r['right']:4d}  kept {r['kept']*100:5.1f}%")
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
