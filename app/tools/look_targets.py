#!/usr/bin/env python3
"""Look targets: how a finished render compares with well-known astrophotographers'
pictures of the same kind of object (docs/LOOK_PLAN.md, phase 0; owner 2026-11-25).

What is measured (on the finished JPEG, the way a viewer sees it):
  star_fwhm_pct   median FWHM of unsaturated stars, % of frame width (star size)
  stars_per_mpx   detected stars per megapixel (busy-ness; also the star-loss check)
  subj_L, subj_L99  subject brightness in Lab L* (median, 99th percentile)
  sky8            sky median, 8-bit
  chroma, chroma90  subject colour strength (Lab chroma, mean and 90th percentile)
  star_chroma     colour round the stars (mean Lab chroma outside sky and subject)
  clip_pct        % of the frame at 250+ in any channel
  fill_pct, off_pct  subject's share of the frame, and its distance from centre (% of the
                  diagonal half)
  noise_*         sky RMS per octave (1-2 ... 16-32 px) with the image resampled so its
                  stars are 5 px FWHM, so noise sizes compare across resolutions

Only NUMBERS are stored. The reference pictures stay private in reference_images/apod/
(copyright of their photographers, git-ignored, never published).

  python tools/look_targets.py build              # references -> data/look_targets.json
  python tools/look_targets.py baseline           # album -> data/look_baseline.json
  python tools/look_targets.py IMG [IMG ...] [--family nebula]   # gaps vs the targets
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "src"))
from sky_flatness import masks  # noqa: E402

REF_DIR = ROOT / "reference_images" / "apod"
TARGETS = ROOT / "data" / "look_targets.json"
BASELINE = ROOT / "data" / "look_baseline.json"
STAR_FWHM_FOR_NOISE = 5.0
OCTAVES = [1, 2, 4, 8, 16, 32]
# reference file -> our target id (its family comes from pipelines.TARGETS)
REFS = {"IC434_Horsehead_Killion.jpg": "ic434", "M42_Palaia.jpg": "m42",
        "NGC7293_Helix_Winkler.png": "ngc7293", "M31_Scherer.jpg": "m31",
        "M33_Chatzifrantzis.jpg": "m33", "M8_DeepLagoon_Drudis_Sasse.jpg": "m8",
        "M8_M20_Sagittarius_DeWinter.jpg": "m20", "M27_Antonucci.jpg": "m27",
        "NGC253_Block.jpg": "ngc253", "M81_38h_Yang.jpeg": "m81",
        "M63_DeepSkyWest_Vermette.jpg": "m63", "NGC891_Bagi.jpg": "ngc891",
        "NGC6995_Veil_Bat_BozonGangloff.jpg": "ngc6960", "M45_Pleiades_Fiedosiuk.jpg": "m45",
        "NGC7380_Wizard_Horvat.jpg": "ngc7380", "IC1318_Pham.jpg": "ic1318b",
        "IC2118_WitchHead_Czerski.jpg": "ic2118"}
KEYS = ["star_fwhm_pct", "stars_per_mpx", "subj_L", "subj_L99", "sky8", "chroma", "chroma90",
        "star_chroma", "clip_pct", "fill_pct", "off_pct"] + [f"noise_{a}_{b}" for a, b in
                                                            zip(OCTAVES[:-1], OCTAVES[1:])]


def read(p: Path) -> np.ndarray:
    im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise SystemExit(f"unreadable: {p}")
    im = im.astype(np.float32)
    while im.shape[0] * im.shape[1] > 30e6:
        im = cv2.resize(im, (im.shape[1] // 2, im.shape[0] // 2), interpolation=cv2.INTER_AREA)
    return im


def stars(L: np.ndarray, sky: np.ndarray) -> tuple[float, int]:
    """(median FWHM px, count) of unsaturated stars: half-max area of each peak."""
    sig = float(np.std((L - cv2.GaussianBlur(L, (0, 0), 2))[sky])) if sky.any() else 2.0
    bg = cv2.GaussianBlur(cv2.erode(L, np.ones((9, 9), np.uint8)), (0, 0), 8)
    s = cv2.GaussianBlur(L, (0, 0), 1)
    pk = (s == cv2.dilate(s, np.ones((7, 7), np.uint8))) & (s - bg > max(10 * sig, 12)) & (L < 235)
    ys, xs = np.nonzero(pk)
    h, w = L.shape
    keep = (ys > 12) & (ys < h - 12) & (xs > 12) & (xs < w - 12)
    ys, xs = ys[keep], xs[keep]
    count = len(ys)
    if count > 800:
        o = np.argsort(-(s - bg)[ys, xs])[:800]
        ys, xs = ys[o], xs[o]
    fw = []
    for y, x in zip(ys, xs):
        win = L[y - 12:y + 13, x - 12:x + 13]
        half = bg[y, x] + (L[y, x] - bg[y, x]) / 2
        _, lab = cv2.connectedComponents((win > half).astype(np.uint8))
        a = int((lab == lab[12, 12]).sum())
        if 1 <= a < 300:
            fw.append(2 * np.sqrt(a / np.pi))
    return (float(np.median(fw)) if len(fw) >= 8 else float("nan")), count


def noise(im: np.ndarray, fwhm: float) -> list[float]:
    if np.isfinite(fwhm) and fwhm > STAR_FWHM_FOR_NOISE * 1.1:
        f = STAR_FWHM_FOR_NOISE / fwhm
        im = cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    sky, _ = masks(im)
    if sky.mean() < 0.03:
        return [float("nan")] * (len(OCTAVES) - 1)
    L = im.mean(2)
    w = sky.astype(np.float32)
    B = {e: cv2.GaussianBlur(L * w, (0, 0), e) / np.maximum(cv2.GaussianBlur(w, (0, 0), e), 1e-3)
         for e in OCTAVES}
    return [float(np.sqrt(((B[a] - B[b])[sky] ** 2).mean())) for a, b in zip(OCTAVES[:-1], OCTAVES[1:])]


def measure(p: Path) -> dict:
    im = read(p)
    sky, subj = masks(im)
    L = im.mean(2)
    h, w = L.shape
    fw, n = stars(L, sky)
    lab = cv2.cvtColor(im / 255.0, cv2.COLOR_BGR2Lab)
    ch = np.hypot(cv2.GaussianBlur(lab[..., 1], (0, 0), 3), cv2.GaussianBlur(lab[..., 2], (0, 0), 3))
    su = subj & (im.max(2) < 250)
    ring = ~sky & ~subj
    ys, xs = np.nonzero(subj)
    nz = noise(im, fw)
    r = {"star_fwhm_pct": 100 * fw / w, "stars_per_mpx": n / (h * w / 1e6),
         "subj_L": float(np.median(lab[..., 0][su])) if su.any() else float("nan"),
         "subj_L99": float(np.percentile(lab[..., 0][subj], 99)) if subj.any() else float("nan"),
         "sky8": float(np.median(L[sky])) if sky.any() else float("nan"),
         "chroma": float(ch[su].mean()) if su.any() else float("nan"),
         "chroma90": float(np.percentile(ch[su], 90)) if su.any() else float("nan"),
         "star_chroma": float(ch[ring].mean()) if ring.any() else float("nan"),
         "clip_pct": 100 * float((im.max(2) >= 250).mean()),
         "fill_pct": 100 * float(subj.mean()),
         "off_pct": 100 * float(np.hypot(xs.mean() / w - 0.5, ys.mean() / h - 0.5) / np.hypot(0.5, 0.5))
         if len(xs) else float("nan")}
    for (a, b), v in zip(zip(OCTAVES[:-1], OCTAVES[1:]), nz):
        r[f"noise_{a}_{b}"] = v
    return {k: (round(v, 4) if np.isfinite(v) else None) for k, v in r.items()}


def family_of(tid: str) -> str:
    import pipelines as P
    return P.TARGETS[tid].preset


def medians(rows: list[dict]) -> dict:
    out = {}
    for k in KEYS:
        v = [r[k] for r in rows if r.get(k) is not None]
        out[k] = round(float(np.median(v)), 4) if v else None
    return out


def build() -> int:
    per, fam = {}, {}
    for f, tid in REFS.items():
        p = REF_DIR / f
        if not p.exists():
            print(f"  missing {f}")
            continue
        m = measure(p)
        per[f] = {"target": tid, "family": family_of(tid), **m}
        fam.setdefault(per[f]["family"], []).append(m)
        print(f"  {f:40s} {per[f]['family']:8s} stars {m['star_fwhm_pct']}%  chroma {m['chroma']}", flush=True)
    doc = {"generated": time.strftime("%Y-%m-%d %H:%M"),
           "source": "reference_images/apod (APOD, copyright of each photographer; numbers only)",
           "note": "medians per family; 'all' over every reference. cluster has ONE reference (M 45).",
           "families": {k: {"n": len(v), **medians(v)} for k, v in fam.items()},
           "all": {"n": len(per), **medians(list(per.values()))},
           "references": per}
    TARGETS.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(f"wrote {TARGETS.relative_to(ROOT)}")
    return 0


def baseline() -> int:
    import pipelines as P
    by_name = {t.obj_name: k for k, t in P.TARGETS.items()}
    rows = {}
    for p in sorted((ROOT / "photos").glob("*_conditioned.jpg")):
        name = p.name.split("_")[0]
        tid = by_name.get(name)
        if not tid:
            continue
        rows[p.name] = {"target": tid, "family": P.TARGETS[tid].preset, **measure(p)}
        print(f"  {p.name[:50]:50s} stars {rows[p.name]['star_fwhm_pct']}%  chroma {rows[p.name]['chroma']}", flush=True)
    fam = {}
    for r in rows.values():
        fam.setdefault(r["family"], []).append(r)
    doc = {"generated": time.strftime("%Y-%m-%d %H:%M"),
           "families": {k: {"n": len(v), **medians(v)} for k, v in fam.items()}, "photos": rows}
    BASELINE.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    print(f"wrote {BASELINE.relative_to(ROOT)} ({len(rows)} photos)")
    return 0


def compare(paths: list[Path], family: str | None) -> int:
    t = json.loads(TARGETS.read_text(encoding="utf-8"))
    for p in paths:
        m = measure(p)
        fam = family or "all"
        tg = t["families"].get(fam, t["all"]) if fam != "all" else t["all"]
        print(f"{p.name}  (vs {fam} references, n={tg['n']})")
        for k in KEYS:
            if m[k] is None or tg.get(k) is None:
                continue
            print(f"  {k:14s} {m[k]:9.3f}   target {tg[k]:9.3f}   ({100 * m[k] / tg[k] if tg[k] else 0:5.0f}%)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("what", nargs="+", help="build | baseline | image paths")
    ap.add_argument("--family", choices=["galaxy", "nebula", "cluster"])
    a = ap.parse_args()
    if a.what == ["build"]:
        return build()
    if a.what == ["baseline"]:
        return baseline()
    return compare([Path(x) for x in a.what], a.family)


if __name__ == "__main__":
    sys.exit(main())
