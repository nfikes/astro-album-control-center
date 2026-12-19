#!/usr/bin/env python3
"""Where a defect FIRST shows up in the pipeline (owner 2026-12-03: "All the defects have instances they first appear
in the pipeline, you need to find it. When you add more strength to the pipeline it doesn't solve the problem,
finding where it first shows up and learning about it is more important").

Reads a photo's stage previews (tools/stage_previews.py: every stage from the Bayer sub to the shipped render, the
linear stages on one shared stretch, 1:1 zoom crops at the noise steps) and measures each defect's sensor at every
stage. Every measure is a RATIO to the picture's own signal, so a stretch alone does not read as a defect appearing.

    python tools/defect_trace.py m22 [ngc884 ...]     # writes data/defect_trace/<id>.json and prints the table
    python tools/defect_trace.py --summary            # per defect class: the stage it first appears at, how often

"first": the first stage where the measure is >= 1.5x its value at the first stage that has it (the raw master);
"jump": the stage with the largest rise from the stage before it.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PV = ROOT / "data" / "stage_previews"
OUT = ROOT / "data" / "defect_trace"
FIRST_X = 1.5

SENSOR = {"popcorn": "popcorn", "noise": "grain", "colour_mottle": "mottle", "cloud_banding": "band",
          "corner_glow": "corner", "quilt": "quilt", "edge_streak": "edge", "haze": "haze",
          "pastel_detail": "detail", "colour_error": "chroma"}
# defects that are a LOSS: the stage that made them is where the sensor FALLS most (owner 12-13, NGC 6604: pastel =
# detail washed out; the rise-only trace named "final" while mscale_nr took 22% of the detail)
LOSS = {"pastel_detail"}


def _read(p: Path) -> np.ndarray | None:
    im = cv2.imdecode(np.fromfile(str(p), np.uint8), 1)
    return None if im is None else im.astype(np.float32) / 255


def _span(L: np.ndarray) -> float:
    return max(float(np.percentile(L, 99.5) - np.percentile(L, 50)), 1e-3)


def whole(im: np.ndarray) -> dict:
    """Large-scale measures on the ~640 px preview (star-free by a median), each over the picture's own span."""
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2Lab)
    L = lab[..., 0] / 100
    sp = _span(L)
    sf = cv2.medianBlur((L * 255).astype(np.uint8), 7).astype(np.float32) / 255
    band = cv2.GaussianBlur(sf, (0, 0), 3) - cv2.GaussianBlur(sf, (0, 0), 25)
    h, w = L.shape
    c = max(8, min(h, w) // 10)
    corners = np.mean([np.median(sf[:c, :c]), np.median(sf[:c, -c:]), np.median(sf[-c:, :c]), np.median(sf[-c:, -c:])])
    e = max(3, min(h, w) // 60)
    edges = np.mean([np.median(sf[:e]), np.median(sf[-e:]), np.median(sf[:, :e]), np.median(sf[:, -e:])])
    inner = np.median(sf[c:-c, c:-c])
    a, b = [cv2.medianBlur(np.clip(lab[..., i] + 128, 0, 255).astype(np.uint8), 7).astype(np.float32) for i in (1, 2)]
    blk = max(8, min(h, w) // 24)
    am = cv2.resize(a, (w // blk, h // blk), interpolation=cv2.INTER_AREA)
    bm = cv2.resize(b, (w // blk, h // blk), interpolation=cv2.INTER_AREA)
    halo = cv2.GaussianBlur(L, (0, 0), 6) - cv2.GaussianBlur(sf, (0, 0), 6)
    return {"band": float(np.std(band)) / sp,
            "corner": float(corners - inner) / sp,
            "edge": float(edges - inner) / sp,
            "quilt": float(np.hypot(np.std(am - cv2.GaussianBlur(am, (0, 0), 3)), np.std(bm - cv2.GaussianBlur(bm, (0, 0), 3)))),
            "haze": float(np.percentile(halo, 99) - np.percentile(halo, 50)) / sp,
            "chroma": float(np.median(np.hypot(lab[..., 1], lab[..., 2])[L > np.percentile(L, 90)]))}


def fine(im: np.ndarray) -> dict:
    """Fine-scale measures on the 1:1 zoom crop, each over the crop's own span."""
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2Lab)
    L = lab[..., 0] / 100
    sp = _span(L)
    hf = L - cv2.GaussianBlur(L, (0, 0), 1.0)
    g = 1.4826 * float(np.median(np.abs(hf - np.median(hf))))
    dog = cv2.GaussianBlur(L, (0, 0), 1.2) - cv2.GaussianBlur(L, (0, 0), 3.0)
    ds = 1.4826 * float(np.median(np.abs(dog - np.median(dog))))
    from scipy.ndimage import maximum_filter
    knots = (dog == maximum_filter(dog, 5)) & (dog > 4 * max(ds, 1e-6)) & (dog < 25 * max(ds, 1e-6))
    ch = [lab[..., i] - cv2.GaussianBlur(lab[..., i], (0, 0), 16) for i in (1, 2)]
    mid = cv2.GaussianBlur(L, (0, 0), 2) - cv2.GaussianBlur(L, (0, 0), 8)
    return {"grain": g / sp, "popcorn": float(knots.mean()) * 1000,
            "mottle": float(np.median(np.hypot(*ch))) / max(g * 100, 1e-3),
            "detail": float(np.std(mid)) / sp}


def stages(tid: str) -> list[tuple[str, Path, Path | None]]:
    d = PV / tid
    rows = []
    for p in sorted(d.glob("[0-9][0-9]_*.jpg")):
        if p.stem.endswith("_zoom"):
            continue
        z = next((q for q in (d / f"{p.stem}_zoom.png", d / f"{p.stem}_zoom.jpg") if q.exists()), None)
        rows.append((re.sub(r"^\d\d_", "", p.stem), p, z))
    return rows


def trace(tid: str, defects: list[str] | None = None) -> dict:
    # star-LAYER previews (carpet, star_dr, starcolour) are not the picture: compared with the picture they made
    # false origins -- popcorn "final_denoise x8-50", haze "carpet", pastel "starcolour" (2026-12-03)
    skip = {"carpet", "star_dr", "starcolour", "star_limit",
            "bayer", "subs", "discard", "skyglow", "sub_noglow", "pin_cross", "coverage", "bg_model", "stars",
            "fs_mask", "sky_swatch", "crop", "album", "master2x"}  # diagrams, masks and copies, not the picture
    diagram = ("signature", "shrink", "_detail", "took_", "swatch", "mask", "coverage", "zoom")
    rows = []
    for key, p, z in stages(tid):
        if key in skip or any(w in key for w in diagram):
            continue
        im = _read(p)
        if im is None:
            continue
        m = whole(im)
        if z is not None and (zi := _read(z)) is not None:
            m.update(fine(zi))
        layer = rows[-1]["layer"] if rows else "stars in"
        if key.startswith("starless"):
            layer = "starless"
        elif key in ("recombine", "final", "minimal") or (layer == "starless" and key.startswith("star")):
            layer = "recombined"
        rows.append({"stage": key, "layer": layer, **{k: round(v, 5) for k, v in m.items()}})
    if defects is None:
        side = next((ROOT / "shipping_review" / b / f"{tid}.defects.json" for b in ("deny", "review", "confirm")
                     if (ROOT / "shipping_review" / b / f"{tid}.defects.json").exists()), None)
        defects = ([t["defect"] for t in json.loads(side.read_text(encoding="utf-8"))["tags"] if t["status"] == "confirmed"]
                   if side else [])
    verdict = {}
    for dfx in defects:
        s = SENSOR.get(dfx)
        have = [r for r in rows if s and s in r and abs(r[s]) > 1e-6]
        if len(have) < 2:
            continue
        v0 = abs(have[0][s])
        floor = 0.05 * float(np.median([abs(r[s]) for r in have]))
        # never across a layer change (the stars leave at the split and come back at the recombine)
        jumps = [(abs(have[i][s]) / max(abs(have[i - 1][s]), floor), have[i]["stage"]) for i in range(1, len(have))
                 if have[i]["layer"] == have[i - 1]["layer"]]
        if dfx in LOSS:                              # a fall: x = before / after
            jumps = [(abs(have[i - 1][s]) / max(abs(have[i][s]), floor), have[i]["stage"]) for i in range(1, len(have))
                     if have[i]["layer"] == have[i - 1]["layer"] and have[i - 1]["stage"] != "sub_frame"]   # a sub's
            # "detail" is half noise: the stack averaging it away is not detail lost
        first = None
        for lay in ("stars in", "starless", "recombined"):
            g = [r for r in have if r["layer"] == lay]
            if g and (hit := next((r["stage"] for r in g if (abs(g[0][s]) >= FIRST_X * abs(r[s]) if dfx in LOSS
                                                             else abs(r[s]) >= FIRST_X * abs(g[0][s]))), None)):
                first = hit
                break
        if not jumps:
            continue
        j = max(jumps)
        verdict[dfx] = {"sensor": s, "first": first, "jump": j[1], "jump_x": round(j[0], 2),
                        "start": have[0]["stage"], "end_x": round(abs(have[-1][s]) / v0, 2)}
    res = {"target": tid, "stages": rows, "defects": verdict}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{tid}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def summary() -> dict:
    by: dict[str, dict] = {}
    for f in sorted(OUT.glob("*.json")):
        if f.name == "summary.json":
            continue
        r = json.loads(f.read_text(encoding="utf-8"))
        for dfx, v in r.get("defects", {}).items():
            e = by.setdefault(dfx, {"photos": 0, "first": {}, "jump": {}})
            e["photos"] += 1
            e["first"][v["first"] or "never 1.5x"] = e["first"].get(v["first"] or "never 1.5x", 0) + 1
            e["jump"][v["jump"]] = e["jump"].get(v["jump"], 0) + 1
    (OUT / "summary.json").write_text(json.dumps(by, indent=1), encoding="utf-8")
    return by


def main() -> int:
    global PV, OUT
    if "--pipeline" in sys.argv:
        # owner 2026-12-13 (NGC 6604 "inside ASIP 3 locked ... where the pastel defect comes from"): trace a pipeline's own
        # render (data/stage_previews_pipe/<slug>/), e.g. --pipeline asip_3_0_0_locked; results in data/defect_trace/<slug>/
        i = sys.argv.index("--pipeline")
        slug = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        PV, OUT = ROOT / "data" / "stage_previews_pipe" / slug, ROOT / "data" / "defect_trace" / slug
    if "--summary" in sys.argv:
        for dfx, e in summary().items():
            top = lambda d: ", ".join(f"{k} {n}" for k, n in sorted(d.items(), key=lambda kv: -kv[1])[:4])
            print(f"{dfx:14s} {e['photos']:3d} photos | first: {top(e['first'])} | biggest jump: {top(e['jump'])}")
        return 0
    for tid in sys.argv[1:]:
        r = trace(tid)
        for dfx, v in r["defects"].items():
            print(f"{tid:9s} {dfx:14s} first at {v['first']}, biggest jump at {v['jump']} (x{v['jump_x']}), "
                  f"end x{v['end_x']} of {v['start']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
