#!/usr/bin/env python3
"""Find renders that look wrong, by measurement, one line per suspect.

    python tools/render_anomalies.py                       # the newest shipping_review folder
    python tools/render_anomalies.py <folder or jpg> ...   # anything else
    python tools/render_anomalies.py --all                 # every photo's numbers, flagged or not

Owner 2026-11-30 (NGC 6664 came out as a turned rectangle with black wedges and red edges): "run some
helper functions that can help you find really weird stuff like this without using many tokens". So
this prints nothing for a photo that passes, and a short line of named defects for one that does not.
Measurements are cached by file size and time (data/render_anomalies_cache.json), so a check-in only
measures what is new.

What it looks for (each threshold is in the FLAGS table, with the case that set it):
  EMPTY       pure-black area joined to the border: a frame the stack did not cover (NGC 6664: 21%)
  EDGE-LINE   a coloured line along the frame edge or round an empty area (NGC 6664: red)
  EDGE-NOISE  border strips much grainier than the middle (thin coverage at the edges)
  GLOW        the sky's large-scale level swings: gradients, corner glow, dark patches
  COLOUR-PATCH  the sky's large-scale colour swings: green/magenta blotches, casts in one region
  GRAIN       fine colour grain in the sky (NGC 281's 2x render: 0.63 against 0.44 for its 1x)
  HALO        dark rings round bright stars (the 2x cloud-reference bug, 2026-11-29)
  BLOWN       large saturated blobs (a blown core)
  SKY         the sky's level or colour off: grey/washed (too bright), crushed, or tinted
  CRUSHED     the sky clipped to black (IC 166, 2026-11-26)
              (COLOUR-PATCH in a nebula field counts a two-sided red/blue swing or green-magenta: its own light is one-sided)
  FEW-STARS   almost nothing came through (M 75's 7-sub stack: 109 peaks against thousands)
  TRAILED     stars stretched one way: tracking, wind, or frames that did not register
  SOFT        stars bloated: focus, seeing, or a registration that smeared them
  BANDS       straight rows or columns brighter or darker than their neighbours: seams, dark structural
              bands (NGC 6469), grids of lines (NGC 884)
  STREAK      a long straight bright line: a satellite or plane that the stack kept (NGC 6401)
  MOTTLE      blotchy 4-24 px sky texture, the "murk" (memory murk-mid-band)
  SHAPE       not the telescope's aspect (a sliver crop)

--clear ID... records the owner's word that THIS render is fine (data/render_hold.json "cleared"); a re-render
is judged afresh.

--pile copies every flagged photo into <folder>/_bad_pile/ with index.txt (what was found) and holds it
from Ship (data/render_hold.json, reason "auto: ..."). A photo that passes on a later scan leaves the pile
and its auto hold. Holds written by eye are never touched.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "render_anomalies_cache.json"
VERSION = 4

# metric -> (threshold, label, how it is printed). A photo is flagged when the metric is ABOVE it.
FLAGS = {
    "empty_pct":      (1.5,  "EMPTY",        "{:.0f}% of the frame"),
    "edge_line":      (3.0,  "EDGE-LINE",    "colour x{:.1f} the sky's"),
    "edge_noise":     (1.8,  "EDGE-NOISE",   "x{:.1f} the middle's grain"),
    "glow":           (14.0, "GLOW",         "sky level swings {:.0f}/255"),
    "colour_patch":   (9.0,  "COLOUR-PATCH", "sky colour swings {:.0f}/255"),
    "grain_colour":   (0.55, "GRAIN",        "colour grain {:.2f}"),
    "halo_sigma":     (2.0,  "HALO",         "rings {:.1f} sigma darker"),
    "blown_pct":      (0.4,  "BLOWN",        "{:.2f}% saturated blobs"),
    "sky_bright":     (32.0, "SKY",          "sky level {:.0f}/255 (washed)"),
    "sky_tint":       (7.0,  "SKY",          "sky tinted {:.0f}/255"),
    "crushed_pct":    (25.0, "CRUSHED",      "{:.0f}% of the sky at black"),
    "few_stars":      (0.5,  "FEW-STARS",    "{:.2f} (1 = none)"),
    "elongation":     (1.35, "TRAILED",      "stars x{:.2f} long"),
    "fwhm":           (7.0,  "SOFT",         "stars {:.1f} px wide"),
    "bands":          (2.5,  "BANDS",        "rows/columns off by {:.1f}/255"),
    "streak_px":      (0.0,  "STREAK",       "{:.0f} px straight line"),
    "mottle":         (2.9,  "MOTTLE",       "x{:.2f} the fine grain"),
    "shape_off":      (0.08, "SHAPE",        "aspect off by {:.0%}"),
}
NATIVE_ASPECT = 1960 / 3640          # the Seestar's frame, either way round


def _load(p: Path) -> np.ndarray | None:
    im = cv2.imread(str(p), cv2.IMREAD_COLOR)
    return None if im is None else im[..., ::-1].astype(np.float32)      # RGB, 0..255


def measure(p: Path) -> dict:
    I = _load(p)
    if I is None:
        return {"error": "unreadable"}
    H, W = I.shape[:2]
    L = I.mean(axis=2)
    out: dict = {"size": [W, H]}

    # EMPTY: pure black joined to the border
    black = (I.max(axis=2) <= 4).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(black, connectivity=8)
    empty = np.zeros_like(black, bool)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a > 0.002 * H * W and (x == 0 or y == 0 or x + w >= W or y + h >= H):
            empty |= lab == i
    out["empty_pct"] = round(100.0 * empty.mean(), 2)
    valid = ~empty

    # the sky: the darker 40% of the covered picture, stars excluded by a local-median test
    med = cv2.medianBlur(np.clip(L, 0, 255).astype(np.uint8), 5).astype(np.float32)
    starless = valid & (L - med < 6)
    sky = starless & (L <= np.percentile(L[valid], 40)) if valid.any() else starless
    chroma = I.max(axis=2) - I.min(axis=2)
    sky_chroma = float(np.median(chroma[sky])) if sky.any() else 0.0

    # EDGE-LINE: the colour of the 3 px rim of the covered area against the sky's
    if empty.any():
        rim = cv2.dilate(empty.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool) & valid
    else:
        rim = np.zeros_like(valid)
        rim[:3, :] = rim[-3:, :] = True
        rim[:, :3] = rim[:, -3:] = True
    out["edge_line"] = round(float(np.median(chroma[rim])) / max(sky_chroma, 2.0), 2) if rim.any() else 0.0

    # EDGE-NOISE: fine grain in 6% border strips against the middle half, covered sky only
    hp = L - cv2.GaussianBlur(L, (0, 0), 2)
    b = max(8, int(0.06 * min(H, W)))
    border = np.zeros_like(valid)
    border[:b, :] = border[-b:, :] = True
    border[:, :b] = border[:, -b:] = True
    mid = np.zeros_like(valid)
    mid[H // 4: 3 * H // 4, W // 4: 3 * W // 4] = True
    bs, ms = sky & border, sky & mid
    if bs.sum() > 500 and ms.sum() > 500:
        out["edge_noise"] = round(float(np.std(hp[bs]) / max(np.std(hp[ms]), 1e-3)), 2)

    # GLOW / COLOUR-PATCH: block medians of the starless sky on a 12 x 22 grid
    gy, gx = 22, 12
    lv, rb, gm = [], [], []
    for j in range(gy):
        for i in range(gx):
            ys, xs = slice(j * H // gy, (j + 1) * H // gy), slice(i * W // gx, (i + 1) * W // gx)
            m = starless[ys, xs]
            if m.sum() < 0.5 * m.size:
                continue
            blk = I[ys, xs][m]
            q = np.percentile(blk.mean(axis=1), 30)
            lo = blk[blk.mean(axis=1) <= q]
            lv.append(float(np.median(lo.mean(axis=1))))
            rb.append(float(np.median(lo[:, 0] - lo[:, 2])))
            gm.append(float(np.median(lo[:, 1] - (lo[:, 0] + lo[:, 2]) / 2)))
    if len(lv) > 20:
        out["glow"] = round(float(np.percentile(lv, 98) - np.percentile(lv, 2)), 1)
        gm_sw = float(np.percentile(gm, 98) - np.percentile(gm, 2))
        out["colour_patch"] = round(max(float(np.percentile(rb, 98) - np.percentile(rb, 2)), gm_sw), 1)
        # a nebula's own light swings red-minus-blue ONE way (H-alpha red, a reflection nebula blue); a
        # gradient or cast swings it both ways. Nebula fields count the smaller side (doubled) + green-magenta.
        med_rb = float(np.median(rb))
        one_side = min(med_rb - float(np.percentile(rb, 2)), float(np.percentile(rb, 98)) - med_rb)
        out["colour_patch_nebula"] = round(max(2 * one_side, gm_sw), 1)

    # GRAIN: fine colour noise in the sky (the drizzle guard's measure)
    c = I - L[..., None]
    chp = c - np.stack([cv2.GaussianBlur(c[..., k], (0, 0), 2) for k in range(3)], axis=-1)
    if sky.any():
        out["grain_colour"] = round(float(np.std(chp[sky])), 3)
        out["grain"] = round(float(np.std(hp[sky])), 3)

    # HALO: around the 40 brightest isolated stars, a ring (r 5-10) darker than the sky beyond (r 16-26)
    cand = (L >= 200) & (L == cv2.dilate(L, np.ones((15, 15), np.uint8))) & valid
    ys, xs = np.nonzero(cand)
    if len(ys):
        o = np.argsort(-L[ys, xs])[:40]
        yy, xx = np.mgrid[-26:27, -26:27]
        rr = np.hypot(yy, xx)
        ring, far = (rr >= 5) & (rr <= 10), (rr >= 16) & (rr <= 26)
        noise = max(float(np.std(hp[sky])) if sky.any() else 1.0, 0.5)
        dips = []
        for y, x in zip(ys[o], xs[o]):
            if 26 <= y < H - 26 and 26 <= x < W - 26:
                patch = med[y - 26: y + 27, x - 26: x + 27]
                dips.append((float(np.median(patch[far])) - float(np.median(patch[ring]))) / noise)
        if len(dips) >= 5:
            out["halo_sigma"] = round(float(np.median(dips)), 2)

    # BLOWN: saturated blobs bigger than a star core
    sat = (L >= 250).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(sat, connectivity=8)
    big = sum(int(st[i][4]) for i in range(1, n) if st[i][4] > 60)
    out["blown_pct"] = round(100.0 * big / (H * W), 3)

    # SKY: level and tint
    if sky.any():
        s = I[sky]
        out["sky_level"] = round(float(np.median(s.mean(axis=1))), 1)
        out["sky_bright"] = out["sky_level"]
        out["sky_tint"] = round(float(np.abs(np.median(s, axis=0) - np.median(s)).max()), 1)
        out["crushed_pct"] = round(100.0 * float((s.max(axis=1) <= 1).mean()), 1)
    noise = max(float(np.std(hp[sky])) if sky.any() else 1.0, 0.5)

    # FEW-STARS: peaks well above the grain; scored 0 (600+) .. 1 (none)
    pk = (hp > 6 * noise) & (L == cv2.dilate(L, np.ones((5, 5), np.uint8))) & valid
    n_st = int(pk.sum())
    out["stars"] = n_st
    out["few_stars"] = round(max(0.0, 1.0 - n_st / 600.0), 2)

    # TRAILED / SOFT: second moments of up to 200 unsaturated stars
    ys, xs = np.nonzero(pk & (L > 50) & (L < 230))
    if len(ys) > 20:
        o = np.argsort(-L[ys, xs])[:200]
        yy, xx = np.mgrid[-7:8, -7:8].astype(np.float32)
        el, fw = [], []
        for y, x in zip(ys[o], xs[o]):
            if not (8 <= y < H - 8 and 8 <= x < W - 8):
                continue
            pch = L[y - 7: y + 8, x - 7: x + 8]
            bgv = np.median(np.concatenate([pch[0], pch[-1], pch[:, 0], pch[:, -1]]))
            w = np.clip(pch - bgv, 0, None)
            w[w < 0.15 * w.max()] = 0
            sw = w.sum()
            if sw <= 0:
                continue
            cy, cx = (w * yy).sum() / sw, (w * xx).sum() / sw
            myy = (w * (yy - cy) ** 2).sum() / sw
            mxx = (w * (xx - cx) ** 2).sum() / sw
            mxy = (w * (yy - cy) * (xx - cx)).sum() / sw
            tr, dt = myy + mxx, myy * mxx - mxy ** 2
            disc = max(tr * tr / 4 - dt, 0.0) ** 0.5
            l1, l2 = tr / 2 + disc, max(tr / 2 - disc, 1e-3)
            el.append((l1 / l2) ** 0.5)
            fw.append(2.355 * ((l1 + l2) / 2) ** 0.5)
        if len(el) >= 15:
            out["elongation"] = round(float(np.median(el)), 2)
            out["fwhm"] = round(float(np.median(fw)), 2)

    # BANDS: each row's / column's starless-sky median against its neighbours (40 px smoothing)
    def profile_dev(axis: int) -> float:
        mm = np.where(starless, med, np.nan)
        with np.errstate(all="ignore"):
            prof = np.nanmedian(mm, axis=axis)
        ok = np.isfinite(prof)
        if ok.sum() < 100:
            return 0.0
        idx = np.arange(len(prof))
        prof = np.interp(idx, idx[ok], prof[ok]).astype(np.float32)
        sm = cv2.GaussianBlur(prof.reshape(-1, 1), (1, 0), 40).ravel()
        cut = max(5, int(0.02 * len(prof)))
        return float(np.abs(prof - sm)[cut:-cut].max())
    out["bands"] = round(max(profile_dev(0), profile_dev(1)), 1)

    # STREAK: long straight lines in the bright high-pass, away from the border and the empty area
    li = ((hp > 4 * noise) & valid).astype(np.uint8) * 255
    mg = int(0.03 * min(H, W))
    li[:mg, :] = 0
    li[-mg:, :] = 0
    li[:, :mg] = 0
    li[:, -mg:] = 0
    if empty.any():
        li[cv2.dilate(empty.astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)] = 0
    segs = cv2.HoughLinesP(li, 1, np.pi / 360, threshold=120,
                           minLineLength=int(0.18 * min(H, W)), maxLineGap=4)
    longest = 0.0
    if segs is not None:
        # (N, 1, 4) from HoughLinesP usually, but (N, 4) for some inputs: read it either way
        longest = max(float(np.hypot(x2 - x1, y2 - y1)) for x1, y1, x2, y2 in np.asarray(segs).reshape(-1, 4))
    out["streak_px"] = round(longest, 0)

    # MOTTLE: 4-24 px texture of the starless sky, in units of its fine grain
    bp = cv2.GaussianBlur(med, (0, 0), 4) - cv2.GaussianBlur(med, (0, 0), 24)
    if sky.any():
        fine = float(np.std((med - cv2.GaussianBlur(med, (0, 0), 2))[sky]))
        out["mottle"] = round(float(np.std(bp[sky])) / max(fine, 0.3), 2)

    # SHAPE: the telescope's own aspect, either way round
    asp = min(W, H) / max(W, H)
    out["shape_off"] = round(abs(asp - NATIVE_ASPECT) / NATIVE_ASPECT, 3)
    return out


def preset_of(tid: str) -> str:
    """The target's class (galaxy | nebula | cluster) from the pipeline's own table; '' if unknown."""
    try:
        sys.path.insert(0, str(ROOT / "pipeline"))
        from pipelines import TARGETS
        t = TARGETS.get(tid)
        return t.preset if t else ""
    except Exception:
        return ""


def flags(m: dict, tid: str = "") -> list[str]:
    hit = []
    nebula = bool(tid) and preset_of(tid) == "nebula"
    for k, (th, label, fmt) in FLAGS.items():
        v = m.get(k)
        if k == "colour_patch" and nebula and m.get("colour_patch_nebula") is not None:
            v = m["colour_patch_nebula"]
        if v is not None and v > th:
            hit.append(f"{label} {fmt.format(v)}")
    return hit


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--all", action="store_true", help="print every photo's numbers")
    ap.add_argument("--pile", action="store_true",
                    help="copy flagged photos into <folder>/_bad_pile/ and hold them from Ship")
    ap.add_argument("--clear", nargs="+", metavar="ID",
                    help="the owner looked and these renders are fine: never flag THIS render of them "
                         "again (a new render is judged afresh)")
    a = ap.parse_args()
    if a.paths:
        files = []
        for s in a.paths:
            p = Path(s)
            files += sorted(p.glob("*.jpg")) if p.is_dir() else [p]
    else:
        folders = sorted(d for d in (ROOT / "shipping_review").iterdir() if d.is_dir())
        if not folders:
            print("no shipping_review folder")
            return 0
        # the newest folder of RENDERS: a review folder of side-by-side comparisons (START_HERE) is not one, and
        # scanning its glued pairs flags every one (aspect, bands, glow at the seam)
        # Only DATED render folders: shipping_review/CONFIRMED (the owner's banked photos) sorts after the dates and
        # was scanned on 2026-12-01 -- a confirmed M 45 flagged and a _bad_pile written inside the bank.
        renders = [d for d in folders if d.name[:1].isdigit()
                   and any(f.stem.lower() == f.stem and "_vs_" not in f.stem for f in d.glob("*.jpg"))]
        files = sorted((renders or folders)[-1].glob("*.jpg"))
        if (ROOT / "shipping_review" / "review").is_dir():   # the review bin (tools/bins.py) is the folder now
            files = sorted((ROOT / "shipping_review" / "review").glob("*.jpg"))
    try:
        cache = json.loads(CACHE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cache = {}
    if a.clear:
        clear(files, a.clear)
    try:
        cleared = json.loads(HOLD.read_text(encoding="utf-8")).get("cleared", {})
    except (OSError, ValueError):
        cleared = {}
    bad, results, hits = 0, {}, {}
    for f in files:
        st = f.stat()
        key = str(f.resolve())
        c = cache.get(key)
        if not (c and c.get("v") == VERSION and c.get("mtime") == st.st_mtime and c.get("bytes") == st.st_size):
            c = {"v": VERSION, "mtime": st.st_mtime, "bytes": st.st_size, "m": measure(f)}
            cache[key] = c
        m = c["m"]
        results[f.stem] = m
        hit = flags(m, f.stem)
        ok = cleared.get(f.stem)
        if hit and ok and ok.get("bytes") == st.st_size and ok.get("mtime") == st.st_mtime:
            print(f"{f.stem:12} cleared by the owner ({ok.get('when', '')}): {' · '.join(hit)}")
            hit = []
        hits[f] = hit
        if hit:
            bad += 1
        if hit or a.all:
            nums = "  " + json.dumps({k: v for k, v in m.items() if k != "size"}) if a.all else ""
            print(f"{f.stem:12} {' · '.join(hit) if hit else 'ok'}{nums}")
    try:
        CACHE.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    except OSError:
        pass
    print(f"{bad} of {len(files)} flagged")
    if a.pile and files:
        pile(files, hits)
    return 0


HOLD = ROOT / "data" / "render_hold.json"
AUTO = "auto: "


def clear(files: list[Path], ids: list[str]) -> None:
    """The owner's word that a flagged render is fine. Recorded against THIS render (its size and time),
    so a later re-render of the same target is judged afresh; its auto hold is lifted at once."""
    import time
    sys.path.insert(0, str(ROOT / "tools"))
    from jsonfile import edit
    by = {f.stem: f for f in files}
    missing = [t for t in ids if t not in by]
    if missing:
        raise SystemExit(f"--clear: no render for {', '.join(missing)} in {files[0].parent if files else '?'}")
    when = time.strftime("%Y-%m-%d %H:%M")

    def rec(d):
        ok = d.setdefault("cleared", {})
        held = d.setdefault("held", {})
        for t in ids:
            st = by[t].stat()
            ok[t] = {"bytes": st.st_size, "mtime": st.st_mtime, "when": when,
                     "render": str(by[t].relative_to(ROOT)).replace("\\", "/")}
            if str(held.get(t, "")).startswith(AUTO):
                del held[t]
    edit(str(HOLD), rec)
    print(f"cleared by the owner: {', '.join(ids)}")


def pile(files: list[Path], hits: dict[Path, list[str]]) -> None:
    """Copies of the flagged photos in <folder>/_bad_pile/ (the review folder itself is left whole, so a
    re-render's --skip-in-out still sees them), index.txt saying what was found, and an "auto:" hold
    so Ship skips them until the owner has looked. Passing photos leave the pile and their auto hold."""
    import shutil
    import time
    sys.path.insert(0, str(ROOT / "tools"))
    from jsonfile import edit
    folder = files[0].parent
    dst = folder / "_bad_pile"
    dst.mkdir(exist_ok=True)
    stamp = time.strftime("%Y-%m-%d %H:%M")
    flagged = {f.stem: h for f, h in hits.items() if h}
    for f, h in hits.items():
        p = dst / f.name
        if h:
            if not p.exists() or p.stat().st_mtime < f.stat().st_mtime:
                shutil.copy2(f, p)
        elif p.exists():
            p.unlink()
    for p in dst.glob("*.jpg"):                 # our own copy of a render that left the folder (queued)
        if not (folder / p.name).exists():
            p.unlink()
    lines = [f"Bad image pile -- photos tools/render_anomalies.py flagged ({stamp}).",
             "Each is a COPY; the render itself is still in the folder above and is held from Ship",
             "(data/render_hold.json, reason 'auto: ...') until you look. To release one: delete its",
             "line from render_hold.json, or tell Claude. A re-render that passes leaves the pile by itself.", ""]
    lines += [f"{tid:14} {' | '.join(h)}" for tid, h in sorted(flagged.items())]
    (dst / "index.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    def hold(d):
        held = d.setdefault("held", {})
        for tid in [k for k, v in held.items() if isinstance(v, str) and v.startswith(AUTO) and k not in flagged]:
            del held[tid]
        for tid, h in flagged.items():
            if tid not in held or str(held[tid]).startswith(AUTO):
                held[tid] = f"{AUTO}{' | '.join(h)} (render_anomalies {stamp}; copy in {folder.name}/_bad_pile)"
    edit(str(HOLD), hold)
    print(f"bad image pile: {len(flagged)} in {dst.relative_to(ROOT)} (held from Ship)")


if __name__ == "__main__":
    sys.exit(main())
