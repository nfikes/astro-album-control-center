#!/usr/bin/env python3
"""The tone solve's sky-mottle ceiling, fitted to the owner's verdicts (support vectors) instead of one
hand-set constant.

Owner 2026-11-30, on NGC 7000's lost nebulosity: "make their support vectors bend the tone solve
algorithm". The tone solve (presets/uniform_noise.py) stops stretching where the sky's 32-128 px
blotchiness ("mottle") would pass --max-mottle. That ceiling was one number, 0.0025, set 2026-11-24
from IC 4604's blotches against M 63's and the Helix's clean skies. It misfired on NGC 7000 (45 frames,
a nebula filling the frame): its "sky" IS nebula, the guard read the nebula's own lanes as blotches and
ended the solve DARKER than no solve at all (midtone 0.42 -> 0.76, subject lift +0.288 -> +0.133).

Blotches from a thin or clouded stack are frame-to-frame sky variation, which averages down with depth;
structure that survives many clear frames is signal. So the ceiling grows with the stack's depth N, its
clear-frame worth (the master's NEFF from the cloud-weighted stack, else STACKCNT):

    ceiling(N) = c0 * (N / N0) ** p        N0 = 20 (supersample.THIN_FRAMES)

c0 and p are a linear support-vector machine in the (log N, log mottle) plane: every render the owner
judged is replayed through the solve's own mottle measurement at the curve it was judged on, and the
line with the widest geometric margin between the two classes is kept:
  hold     the owner saw blotches (flags chroma_blotch / cloud_bands, or tone: "hold"): ABOVE the line
  release  the owner wanted the subject brighter where the guard had stopped it (tone: "release"),
           measured at the preset's own curve (what no solve would have given): BELOW the line
  ok       judged fine / good / great with no sky complaint, at the curve it shipped with: BELOW the line
"quilt" is a line pattern, not mottle (NGC 24's quilt measures 0.0011, among the calmest): not a label.
The anchors nearest the line are the support vectors. If the classes overlap, the line with the fewest
anchors on the wrong side wins and the overlap is printed. A render whose labels pull both ways (subject
'+' and a blotch flag) is left out and listed.

    python tools/tone_anchors.py [--log data/deposit_logs/<date>/restack-all.log] [--write]

--write saves data/tone_anchors.json, which pipelines.py reads for --max-mottle (absent = 0.0025 flat).
Labels are read from data/owner_feedback.json (photos.<id>: verdict, flags, sky, subject, faint, tone;
tone_at_mid = the midtone the verdict was given on, when that was not the shipped curve).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "tone_anchors.json"
FEEDBACK = ROOT / "data" / "owner_feedback.json"
N0 = 20
FLAT = 0.0025
BLOTCH = {"chroma_blotch", "cloud_bands"}
SS = 4                      # the solve measures at quarter scale


def mottle_of(starless_path: Path, black: float, mid: float) -> float:
    """uniform_noise.py's own mottle(): robust sigma of the 32-128 px band over the darkest 40%."""
    sys.path.insert(0, str(ROOT / "pipeline" / "presets"))
    from uniform_noise import load, mtf
    st = load(starless_path)
    small = cv2.resize(st, (st.shape[1] // SS, st.shape[0] // SS), interpolation=cv2.INTER_AREA)
    t = mtf(small, black, mid).mean(axis=2)
    band = cv2.GaussianBlur(t, (0, 0), 32.0 / SS) - cv2.GaussianBlur(t, (0, 0), 128.0 / SS)
    gt = cv2.GaussianBlur(t, (0, 0), 10.0 / SS)
    sk = band[gt <= np.percentile(gt, 40)]
    return float(1.4826 * np.median(np.abs(sk - np.median(sk))))


def depth(tid: str) -> float:
    """The stack's clear-frame worth: NEFF (cloud-weighted stack), else STACKCNT; 0 if unknown."""
    try:
        from astropy.io import fits
        h = fits.getheader(str(ROOT / "siril" / tid / "output" / f"{tid}_master.fits"))
        return float(h.get("NEFF") or h.get("STACKCNT") or 0)
    except Exception:
        return 0.0


def ceiling(n: float, model: dict | None = None) -> float:
    """The ceiling for a stack worth n clear frames (pipelines.py calls this); FLAT when nothing is fitted."""
    if model is None:
        try:
            model = json.loads(OUT.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return FLAT
    if not n or n <= 0:
        return FLAT
    return round(float(model["c0"]) * (n / float(model.get("N0", N0))) ** float(model.get("p", 0.5)), 5)


def parse_log(log: Path) -> dict[str, dict]:
    """Per target: the preset midtone, the solve's line (if it solved) and the curve it shipped with."""
    out: dict[str, dict] = {}
    tid = None
    for ln in log.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.search(r"started (\S+) \(expected", ln)
        if m:
            tid = m.group(1)
            out[tid] = {}
            continue
        if not tid:
            continue
        d = out[tid]
        m = re.search(r"preset=\w+: .*--tone-midtone (\S+)", ln)
        if m and "preset_mid" not in d:
            d["preset_mid"] = float(m.group(1))
        m = re.search(r"tone: black (\S+) midtone (\S+) -> sky \S+, subject \+(\S+), core \S+ "
                      r"\(want \+(\S+)\), sky mottle (\S+) \(ceiling (\S+)\)", ln)
        if m:
            b, mid, sub, want, mot, ceil = map(float, m.groups())
            d["solve"] = {"black": b, "mid": mid, "subject": sub, "want": want, "mottle": mot, "ceiling": ceil}
        m = re.search(r"tone-final: black (\S+) midtone (\S+)", ln)
        if m and "final" not in d:
            d["final"] = (float(m.group(1)), float(m.group(2)))
    return out


def bound(solve: dict | None) -> bool:
    """The guard stopped this solve well short of its subject target."""
    return bool(solve and solve["subject"] < 0.8 * solve["want"] and solve["mottle"] > 0.7 * solve["ceiling"])


def label(fb: dict, solve: dict | None) -> tuple[str, str]:
    """('hold' | 'release' | 'ok' | 'both' | '', why)."""
    if not fb:
        return "", ""
    t = fb.get("tone")
    if t in ("hold", "release", "ok"):
        return t, f"tone: {t}"
    blotch = sorted(BLOTCH & set(fb.get("flags", [])))
    wants = bound(solve) and "+" in (fb.get("subject"), fb.get("faint"))
    if blotch and wants:
        return "both", f"flags {blotch} AND subject/faint '+' with the guard binding"
    if blotch:
        return "hold", f"flags {blotch}"
    if wants:
        return "release", "subject/faint '+' where the guard stopped the solve"
    if fb.get("verdict") in ("fine", "good", "great") and fb.get("sky") not in ("-", "+"):
        return "ok", f"verdict {fb['verdict']}"
    return "", ""


def fit(pts: list[dict]) -> tuple[float, float, list[str], list[str]]:
    """(c0, p, support vectors, anchors on the wrong side): the widest-margin line in (log N, log mottle)."""
    up = [p for p in pts if p["label"] == "hold"]
    dn = [p for p in pts if p["label"] in ("ok", "release")]
    if not up or not dn:
        return FLAT, 0.0, [], []
    best = None
    for slope in np.arange(0.0, 3.001, 0.01):
        k = math.sqrt(1 + slope * slope)
        # each anchor's height above a line of this slope: log m - slope * log(N / N0)
        r = [math.log(p["mottle"]) - slope * math.log(p["frames"] / N0) for p in pts]
        cands = sorted(set(r))
        cuts = [(a + b) / 2 for a, b in zip(cands, cands[1:])] + [cands[0] - 0.1, cands[-1] + 0.1]
        for c in cuts:
            wrong = [i for i, p in enumerate(pts) if (p["label"] == "hold") == (r[i] <= c)]
            lo = max((r[i] for i, p in enumerate(pts) if p["label"] != "hold" and r[i] <= c), default=c - 1)
            hi = min((r[i] for i, p in enumerate(pts) if p["label"] == "hold" and r[i] > c), default=c + 1)
            key = (len(wrong), -(hi - lo) / k)
            if best is None or key < best[0]:
                best = (key, float(slope), (lo + hi) / 2, wrong, r)
    _, slope, logc, wrong, r = best
    name = lambda i: f"{pts[i]['id']} ({pts[i]['label']}, N {pts[i]['frames']:.0f}, mottle {pts[i]['mottle']:.4f})"
    dn_i = [i for i, p in enumerate(pts) if p["label"] != "hold" and r[i] <= logc]
    up_i = [i for i, p in enumerate(pts) if p["label"] == "hold" and r[i] > logc]
    sv = ([name(max(dn_i, key=lambda i: r[i]))] if dn_i else []) + ([name(min(up_i, key=lambda i: r[i]))] if up_i else [])
    return math.exp(logc), slope, sv, [name(i) for i in wrong]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--log", help="a restack-all.log (default: the newest)")
    ap.add_argument("--write", action="store_true", help="save data/tone_anchors.json")
    a = ap.parse_args()
    log = Path(a.log) if a.log else max((ROOT / "data" / "deposit_logs").glob("*/restack-all.log"),
                                        key=lambda p: p.stat().st_mtime)
    fbs = json.loads(FEEDBACK.read_text(encoding="utf-8")).get("photos", {})
    runs = parse_log(log)
    pts, both, skipped = [], [], []
    for tid, d in sorted(runs.items()):
        lab, why = label(fbs.get(tid, {}), d.get("solve"))
        if lab == "both":
            both.append(f"{tid}: {why}")
            continue
        if not lab:
            continue
        st = ROOT / "siril" / tid / "work_prot" / f"starless_{tid}full_stretched.fits"
        n = depth(tid)
        if not st.exists() or not n or "final" not in d:
            skipped.append(tid)
            continue
        black, mid = d["final"]
        at = "shipped curve"
        fb = fbs.get(tid, {})
        if fb.get("tone_at_mid"):                     # the verdict was given on another curve
            mid, at = float(fb["tone_at_mid"]), "judged curve"
        elif lab == "release":
            mid, at = d.get("preset_mid", mid), "preset curve"
        m = mottle_of(st, black, mid)
        check = f" (log {d['solve']['mottle']:.4f})" if d.get("solve") and at == "shipped curve" else ""
        pts.append({"id": tid, "label": lab, "why": why, "frames": round(n, 1), "black": round(black, 6),
                    "mid": round(mid, 4), "at": at, "mottle": round(m, 5)})
        print(f"{tid:10} {lab:8} N={n:<5.1f} mottle {m:.4f}{check} at the {at} (mid {mid:.3f})   {why}")
    c0, p, sv, wrong = fit(pts)
    model = {"c0": c0, "p": p, "N0": N0}
    print(f"\nceiling(N) = {c0:.5f} * (N / {N0}) ** {p:.2f}   (was {FLAT} flat)")
    print("support vectors: " + (", ".join(sv) or "none (one class missing: stays flat)"))
    if wrong:
        print("on the wrong side (the classes overlap): " + ", ".join(wrong))
    if both:
        print("left out, labels pull both ways: " + "; ".join(both))
    if skipped:
        print(f"skipped ({len(skipped)}, no starless file or frame count): " + ", ".join(skipped))
    for tid, d in sorted(runs.items()):
        if bound(d.get("solve")):
            n = depth(tid)
            print(f"  guard-bound in this run: {tid:10} N={n:<5.1f} ceiling {d['solve']['ceiling']:.4f} -> "
                  f"{ceiling(n, model):.4f}")
    if a.write:
        OUT.write_text(json.dumps({"_about": "tone solve sky-mottle ceiling fitted to the owner's verdicts "
                                   "(tools/tone_anchors.py): ceiling(N) = c0 * (N / N0) ** p, N = NEFF",
                                   "c0": round(c0, 6), "p": round(p, 3), "N0": N0,
                                   "log": str(log.relative_to(ROOT)).replace("\\", "/"),
                                   "support_vectors": sv, "wrong_side": wrong, "left_out": both,
                                   "anchors": pts}, indent=1) + "\n", encoding="utf-8")
        print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
