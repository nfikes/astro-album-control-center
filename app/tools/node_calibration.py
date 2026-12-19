#!/usr/bin/env python3
"""Node calibration: how much noise each boosting node adds, by stack depth (owner 2026-12-01: "run an experiment
running images through the nodes. Emperically measure the noise and plot limits that need to hard limit the nodes";
"Everything has to be independent so you can run things individually").

ONE run = one target, one node, one value, everything else held at a fixed baseline. The chain re-runs only its
finisher (--reuse-split: seconds, not minutes) with the final denoise OFF unless that node is the one measured, so
the raw noise a boost creates is what is measured. Each run writes its own result file
data/node_calibration/<target>/<node>=<value>.json; a sweep only runs what has no result yet, so any point can be
re-run alone (delete its file) and an interrupted sweep loses nothing.

Measured on the finished JPG (tools/noise_level.py and tools/look_design.py, the yardsticks used on the reference
photographs, at a common 4 px star size): sky noise (1-2 px), colour noise (sky a/b, 1-2 px), mottle (sky, 2-8 px),
nebula brightness above the sky.

Theory being tested (the delta method): for per-pixel steps the output noise is the input noise times the slope of
the WHOLE curve, so noise ~ gain / sqrt(depth) and the allowed gain grows as sqrt(depth).

    python tools/node_calibration.py run ngc6871 tone 0.45
    python tools/node_calibration.py sweep [targets ...]
    python tools/node_calibration.py table
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "pipeline"), str(ROOT / "src"), str(ROOT / "tools")]
OUT = ROOT / "data" / "node_calibration"
TARGETS = ["m27", "ngc7380", "ngc7000", "ic434", "ngc6871", "m8", "ngc6604", "m31"]
LP = {"m27", "ngc7380", "ngc7000", "ic434", "ngc6871", "m8", "ngc6604"}
# The fixed baseline every run starts from (independent of the class rules, which change). Sky 0.051, not 0.05:
# the big-frame tone rule only fires at the class's 0.05. --max-mottle 0 switches the old depth ceiling off.
BASE = {"tone": 0.30, "saturation": 1.8, "final_dn": 0.0}
# Owner 2026-12-01: "I would like as much information as we can" -- every node of the app's Pipelines map that has
# a strength. A node is {flag, values}; "full" nodes sit BEFORE the star split and re-run the whole chain in a
# scratch work folder (GPU: GraXpert, StarNet), the rest re-run only the finisher (--reuse-split, ~20 s).
# "toggle": value 1 adds the bare flag, 0 leaves it out.
NODES = {
    # -- the boosters (first sweep)
    "tone": {"flag": "--subject-target", "values": [0.15, 0.22, 0.30, 0.40, 0.50, 0.60]},
    "saturation": {"flag": "--saturation", "values": [1.0, 1.4, 1.8, 2.4, 3.0]},
    "oiii": {"env": "LINE_BEND_TEST_OIII", "values": [1.0, 1.5, 2.0, 2.5]},
    "final_dn": {"flag": "--final-denoise", "values": [0.0, 0.3, 0.6, 0.9]},
    # -- finisher tier (after the star split)
    "sky": {"flag": "--sky-target", "values": [0.03, 0.051, 0.07, 0.10, 0.13]},
    "midtone": {"flag": "--tone-midtone", "values": [0.25, 0.33, 0.42, 0.55, 0.70]},
    "highlight": {"flag": "--highlight-rolloff", "values": [0.0, 0.70, 0.85, 0.95]},
    "noise_balance": {"flag": "--target-noise", "values": [0.008, 0.012, 0.016, 0.024, 0.032]},
    "midband": {"flag": "--mid-scale", "values": [0.0, 0.5, 1.0, 2.0]},
    "sat_rolloff": {"flag": "--sat-rolloff", "values": [0.0, 0.3, 0.6, 0.9]},
    "chroma_value": {"flag": "--chroma-value", "values": [0.0, 0.5, 1.0, 2.0]},
    "star_chroma": {"flag": "--star-chroma-max", "values": [3.0, 5.0, 6.5, 10.0, 20.0]},
    "star_dr": {"flag": "--star-dr", "values": [0.0, 2.0, 4.0, 6.0, 8.0]},
    "star_balance": {"flag": "--star-balance", "values": [0.0, 0.35, 0.7, 1.0]},
    "star_scale": {"flag": "--star-scale", "values": [0.5, 0.75, 1.0, 1.25]},
    "starless_sharpen": {"flag": "--starless-sharpen", "values": [0.0, 0.15, 0.3, 0.6, 1.0]},
    "sharpen": {"flag": "--sharpen", "values": [0.0, 0.3, 0.6, 1.0]},
    "mscale_nr": {"flag": "--mscale-nr", "values": [0.0, 0.3, 0.6, 1.0]},
    "one_step": {"flag": "--one-step-balance", "values": [0.0, 0.5, 1.0]},
    "handback": {"flag": "--recover-split", "values": [0, 1], "toggle": True},
    # -- full-chain tier (before the split; GPU)
    "linear_dn": {"flag": "--graxpert-denoise", "values": [0.0, 0.2, 0.4, 0.7, 0.95], "full": True},
    "chroma_sigma": {"flag": "--chroma-sigma", "values": [0.0, 2.0, 4.0, 8.0], "full": True},
    "colour_preserve": {"flag": "--colour-preserve", "values": [0.0, 0.5, 1.0], "full": True},
    "sky_cast": {"flag": "--sky-cast-lat", "values": [0.0, 10.0, 20.0, 40.0], "full": True},
    "sky_colour": {"flag": "--sky-colour", "values": [0, 1], "full": True},
    "starnet": {"flag": "--skip-starnet", "values": [0, 1], "toggle": True, "full": True},
    # the denoise-placement question (theory: denoise belongs in linear): (linear, final) strength pairs
    "denoise_split": {"pairs": {1: (0.4, 0.6), 2: (0.7, 0.3), 3: (0.95, 0.0), 4: (0.0, 0.95)}, "values": [1, 2, 3, 4], "full": True},
}
FULL_TARGETS = ["ngc7000", "m27", "ic434", "ngc6871", "m31"]       # the GPU tier: depth 25 -> 655, plus a galaxy


def args_for(node: str, value: float, work: Path | None = None) -> tuple[list[str], dict]:
    spec = NODES[node]
    env = {}
    a = ([] if spec.get("full") else ["--reuse-split"]) + [
        "--sky-target", "0.051", "--subject-target", str(BASE["tone"]), "--saturation", str(BASE["saturation"]),
        "--max-mottle", "0", "--final-denoise", str(BASE["final_dn"]), "--final-denoise-band", ""]
    if spec.get("full") and work is not None:
        a += ["--work", str(work)]
    if "env" in spec:
        env[spec["env"]] = str(value)
        a += ["--line-bend"]
    elif "pairs" in spec:
        lin, fin = spec["pairs"][int(value)]
        a += ["--graxpert-denoise", str(lin), "--final-denoise", str(fin)]
    elif spec.get("toggle"):
        a += [spec["flag"]] if value else []
    else:
        a += [spec["flag"], str(value)]                    # argparse: the last occurrence wins
    return a, env


def measure_jpg(p: Path) -> dict:
    from noise_level import sky_noise
    from look_design import measure
    from line_bend import _oklab
    from sky_flatness import masks
    im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    d = measure(im)
    sky, _ = masks(im.astype(np.float32))
    lab = _oklab((im[..., ::-1].astype(np.float32) / 255).reshape(-1, 3)).reshape(im.shape)
    fine = lambda x: x - cv2.GaussianBlur(x, (0, 0), 2)
    band = lambda x: cv2.GaussianBlur(x, (0, 0), 2) - cv2.GaussianBlur(x, (0, 0), 8)
    cn = float(np.hypot(fine(lab[..., 1])[sky].std(), fine(lab[..., 2])[sky].std()) * 100)
    mot = float(band(lab[..., 0])[sky].std() * 100)
    return {"sky_noise": round(sky_noise(im), 3), "colour_noise": round(cn, 3), "mottle": round(mot, 3),
            "nebula": d["nebula"], "sky": d["sky"], "chroma": d["chroma"], "cyan": d["cyan"]}


def run(tid: str, node: str, value: float, force: bool = False) -> dict | None:
    import pipelines as P
    import tone_anchors as TA
    res = OUT / tid / f"{node}={value:g}.json"
    if res.exists() and not force and "popcorn" in json.loads(res.read_text(encoding="utf-8")).get("sensors", {}):
        return json.loads(res.read_text(encoding="utf-8"))
    if node == "oiii" and tid not in LP:
        return None
    t = P.TARGETS[tid]
    bg = P._local_dir(t) / "work_prot" / f"{tid}full_bgext.fits"
    tmp = OUT / tid / f"tmp_{node}_{value:g}"
    tmp.mkdir(parents=True, exist_ok=True)
    work = (OUT / tid / f"work_{node}_{value:g}") if NODES[node].get("full") else None
    if work is not None:                                  # a scratch split: production's work_prot is never touched
        work.mkdir(parents=True, exist_ok=True)
    a, env = args_for(node, value, work)
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    t0 = time.time()
    try:
        P.condition(t, bg, recipe="galaxy-protected", extra_args=a + ["--out", str(tmp)])
        jpg = tmp / f"{tid}full_protected.jpg"
        m = measure_jpg(jpg)
        from image_sensors import sense                  # the full validated sensor suite (tools/image_sensors.py)
        m["sensors"] = sense(cv2.imdecode(np.fromfile(str(jpg), np.uint8), cv2.IMREAD_COLOR))
        cv2.imwrite(str(OUT / tid / f"{node}={value:g}.jpg"),
                    cv2.resize(cv2.imread(str(jpg)), None, fx=0.35, fy=0.35, interpolation=cv2.INTER_AREA),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        shutil.rmtree(tmp, ignore_errors=True)
        if work is not None:
            shutil.rmtree(work, ignore_errors=True)
    r = {"target": tid, "node": node, "value": value, "depth": round(float(TA.depth(tid) or 0), 1), "args": a,
         "seconds": round(time.time() - t0), "measured": time.strftime("%Y-%m-%d %H:%M"), **m}
    res.write_text(json.dumps(r, indent=1), encoding="utf-8")
    return r


def sweep(targets: list[str], tier: str = "all") -> None:
    """tier: 'finisher' (after the split, ~20 s a point), 'full' (the whole chain on FULL_TARGETS, GPU), or 'all'."""
    for tid in targets:
        for node, spec in NODES.items():
            full = bool(spec.get("full"))
            if (tier == "finisher" and full) or (tier == "full" and not full) or (full and tid not in FULL_TARGETS):
                continue
            for v in spec["values"]:
                if node == "oiii" and tid not in LP:
                    continue
                f = OUT / tid / f"{node}={v:g}.json"
                if f.exists() and "popcorn" in json.loads(f.read_text(encoding="utf-8")).get("sensors", {}):
                    continue
                try:
                    r = run(tid, node, v)
                    print(f"{tid:8s} {node:10s} {v:5g}: sky noise {r['sky_noise']:.2f}  colour {r['colour_noise']:.2f}  "
                          f"mottle {r['mottle']:.2f}  nebula {r['nebula']:.3f}  ({r['seconds']} s)", flush=True)
                except Exception as e:                                # noqa: BLE001 -- one bad run must not stop the rest
                    print(f"{tid:8s} {node:10s} {v:5g}: FAILED {type(e).__name__}: {str(e)[:160]}", flush=True)


def table() -> list[dict]:
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT.glob("*/*.json"))]
    for r in sorted(rows, key=lambda r: (r["node"], r["depth"], r["value"])):
        print(f"{r['node']:10s} {r['target']:8s} depth {r['depth']:7.1f}  {r['value']:5g}: sky {r['sky_noise']:.2f}  "
              f"colour {r['colour_noise']:.2f}  mottle {r['mottle']:.2f}  nebula {r['nebula']:.3f}")
    return rows


# ---------------------------------------------------------------- datasheets (shown in THE APP: Settings -> Node datasheets)
SHEETS = ROOT / "data" / "node_datasheets.json"
SENSOR_INFO = {        # sensor: (label, what it reads) -- tools/image_sensors.py
    "sky_L": ("Sky brightness", "lightness of the darkest 20%"),
    "nebula_L": ("Nebula brightness", "brightest 15% above the sky"),
    "noise_1_2px": ("Fine noise", "sky grain, 1-2 px"),
    "noise_2_4px": ("Grain", "sky, 2-4 px"),
    "noise_4_8px": ("Mottle", "sky, 4-8 px"),
    "noise_8_16px": ("Blotches", "sky, 8-16 px"),
    "colour_noise_fine": ("Colour noise", "sky colour grain, 1-2 px"),
    "colour_noise_mottle": ("Colour mottle", "sky colour, 2-8 px"),
    "nebula_chroma": ("Nebula colour", "how colourful the nebula is"),
    "cyan_share": ("Blue share", "OIII side of the nebula's colour, 0-1"),
    "sky_cast": ("Sky cast", "colour tint of the sky"),
    "nebula_detail": ("Nebula detail", "2-8 px structure over its level"),
    "stars_per_mpx": ("Star count", "stars per megapixel"),
    "star_prominence": ("Star prominence", "star peaks over the nebula's level"),
    "star_fwhm_pct": ("Star size", "% of the picture"),
    "star_chroma": ("Star colour", "colourfulness of the stars"),
    "sky_gradient": ("Sky gradient", "large-scale sky variation"),
    "clip_pct": ("Clipped", "% of pixels at white"),
    "crush_pct": ("Crushed", "% of pixels at black"),
    "popcorn": ("Popcorn", "sky structure finer than a star / at a star's size"),
}
NODE_INFO = {          # node: (label, knob, what it does, the sensors it is MEANT to move)
    "tone": ("Tone lift", "--subject-target", "lifts the subject above the sky", ["nebula_L"]),
    "saturation": ("Saturation", "--saturation", "multiplies colourfulness", ["nebula_chroma", "star_chroma"]),
    "oiii": ("Dual-band bias: OIII gain", "line gain", "raises the OIII (blue) line against hydrogen", ["cyan_share", "nebula_chroma"]),
    "final_dn": ("Final AI denoise", "--final-denoise", "GraXpert on the finished picture", ["noise_1_2px", "noise_2_4px", "colour_noise_fine"]),
    "sky": ("Tone: sky darkness", "--sky-target", "where the sky's level lands", ["sky_L"]),
    "midtone": ("Tone: fixed curve", "--tone-midtone", "the stretch before any rescue (lower = harder)", ["nebula_L", "sky_L"]),
    "highlight": ("Blowout: highlight roll-off", "--highlight-rolloff", "eases the brightest light under white", ["clip_pct"]),
    "noise_balance": ("Noise balance", "--target-noise", "evens the sky grain to this level", ["noise_1_2px", "noise_2_4px"]),
    "midband": ("Mid-band", "--mid-scale", "mid-scale (4-64 px) mottle handling", ["noise_4_8px", "noise_8_16px"]),
    "sat_rolloff": ("Saturation roll-off", "--sat-rolloff", "eases saturation off in the bright parts", ["nebula_chroma"]),
    "chroma_value": ("Colour noise by value", "--chroma-value", "smooths colour where the picture is faint", ["colour_noise_fine", "colour_noise_mottle"]),
    "star_chroma": ("Star colour cap", "--star-chroma-max", "caps the stars' colourfulness", ["star_chroma"]),
    "star_dr": ("Star dynamic range", "--star-dr", "compresses the stars' brightness range", ["star_prominence"]),
    "star_balance": ("Star balance", "--star-balance", "pushes the stars back against the subject", ["star_prominence"]),
    "star_scale": ("Recombine: star scale", "--star-scale", "how strongly the stars go back", ["star_prominence", "stars_per_mpx"]),
    "starless_sharpen": ("Starless sharpen", "--starless-sharpen", "sharpens the gas", ["nebula_detail"]),
    "sharpen": ("Final sharpen", "--sharpen", "sharpens the finished picture", ["nebula_detail"]),
    "mscale_nr": ("Multiscale noise reduction", "--mscale-nr", "removes noise by scale", ["noise_2_4px", "noise_4_8px"]),
    "one_step": ("One-step balance", "--one-step-balance", "balances noise in one pass", ["noise_1_2px", "noise_2_4px"]),
    "handback": ("Hand-back", "--recover-split", "returns subject light StarNet took as stars", ["nebula_L", "stars_per_mpx"]),
    "linear_dn": ("Linear AI denoise", "--graxpert-denoise", "GraXpert on the linear frame, before the stretch", ["noise_1_2px", "noise_2_4px", "colour_noise_fine"]),
    "chroma_sigma": ("Stretch: chroma smoothing", "--chroma-sigma", "smooths colour before the stretch", ["colour_noise_fine", "colour_noise_mottle"]),
    "colour_preserve": ("Stretch: colour preserve", "--colour-preserve", "stretches lightness, keeps linear colour ratios", ["nebula_chroma", "star_chroma"]),
    "sky_cast": ("Sky cast", "--sky-cast-lat", "removes the sky's colour tint", ["sky_cast"]),
    "sky_colour": ("Sky colour", "--sky-colour", "horizon-glow colour removal", ["sky_cast", "sky_gradient"]),
    "starnet": ("StarNet split (1 = skipped)", "--skip-starnet", "splits stars from the gas", ["star_prominence", "nebula_detail"]),
    "denoise_split": ("Denoise placement", "linear/final pair", "1: 0.4/0.6 (production) 2: 0.7/0.3 3: 0.95/0 4: 0/0.95",
                      ["noise_1_2px", "noise_4_8px", "popcorn"]),
}
BOOSTERS = {"tone", "saturation", "oiii", "sky", "midtone", "starless_sharpen", "sharpen", "midband"}
REVERSED = {"midtone"}   # lower value = harder stretch (read by declaration: a noise wobble must not flip a knob)
BAND_TOP = 1.2         # the owner's sky-noise band 0.6-1.2 (tools/noise_level.py)
SIDE = 0.15            # a sensor moving more than this (relative) over the knob's range is a side effect
DEAD = 0.05            # a node whose meant sensors move less than this does nothing


def _rel(y0: float, y1: float, floor: float) -> float:
    return (y1 - y0) / max(abs(y0), floor)


def datasheet() -> dict:
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in OUT.glob("*/*.json")]
    rows = [r for r in rows if "sensors" in r]
    by = {}
    for r in rows:
        by.setdefault(r["node"], {}).setdefault(r["target"], []).append(r)
    sheets = {}
    for node, (label, knob, what, meant) in NODE_INFO.items():
        tg = {t: sorted(v, key=lambda r: r["value"]) for t, v in by.get(node, {}).items() if len(v) >= 2}
        if not tg:
            continue
        sens = {}
        flags = []
        for k in SENSOR_INFO:
            per = {}
            for t, pts in tg.items():
                y = np.array([p["sensors"].get(k, np.nan) for p in pts], float)
                if np.isfinite(y).sum() < 2:
                    continue
                y = y[np.isfinite(y)]
                floor = 0.02 if k in ("cyan_share",) else 0.05
                per[t] = {"from": round(float(y[0]), 3), "to": round(float(y[-1]), 3), "rel": round(_rel(y[0], y[-1], floor), 3)}
                span = float(np.ptp(y))
                d = np.diff(y)
                # a reversal counts only on a reading that really moves (> 5% of its level): a wobble on a flat
                # reading is measurement noise, not a node reversing
                if (k in meant or k == "noise_1_2px") and span > 0.05 * max(float(np.abs(y).mean()), 1e-9) and len(y) >= 3 \
                        and d.max() > 0.15 * span and d.min() < -0.15 * span:
                    flags.append(f"{SENSOR_INFO[k][0]} reverses direction partway through the range on {t}")
            if not per:
                continue
            rels = np.array([v["rel"] for v in per.values()])
            role = "meant" if k in meant else ("side effect" if np.abs(rels).max() > SIDE else "steady")
            disagree = bool(rels.max() > SIDE and rels.min() < -SIDE)
            if disagree and role != "steady":
                flags.append(f"{SENSOR_INFO[k][0]} moves UP on some targets and DOWN on others")
            sens[k] = {"role": role, "median_rel": round(float(np.median(rels)), 3), "min_rel": round(float(rels.min()), 3),
                       "max_rel": round(float(rels.max()), 3), "targets": per}
        moved = sorted({t for k in meant if k in sens for t, v in sens[k]["targets"].items() if abs(v["rel"]) >= DEAD})
        if not moved:
            flags.append("its meant sensors barely move on any target: the knob may do nothing")
        elif len(moved) < len(tg):
            flags.append(f"acts on only {len(moved)} of {len(tg)} targets ({', '.join(moved)}); "
                         f"no effect across the whole range on the others")
        # noise ceiling: the highest knob value whose raw sky noise the final denoise (at its top strength) can still
        # bring into the band. Per target, then against stack depth.
        ceil = []
        if node in BOOSTERS:
            for t, pts in tg.items():
                dn = {r["value"]: r["sky_noise"] for r in by.get("final_dn", {}).get(t, [])}
                factor = dn[0.0] / dn[max(dn)] if len(dn) >= 2 and dn.get(0.0) and dn[max(dn)] > 0 else 1.0
                allowed = BAND_TOP * factor
                v = np.array([p["value"] for p in pts]); n = np.array([p["sky_noise"] for p in pts])
                if node in REVERSED:                   # a knob that boosts as it goes DOWN (the midtone): read it reversed
                    v, n = v[::-1], n[::-1]
                if n[0] > allowed:
                    c, how = float(v[0]), "below the range"
                elif (n <= allowed).all():
                    c, how = float(v[-1]), "not reached"
                else:
                    i = int(np.argmax(n > allowed))
                    c = float(v[i - 1] + (allowed - n[i - 1]) * (v[i] - v[i - 1]) / max(n[i] - n[i - 1], 1e-9))
                    how = "measured"
                ceil.append({"target": t, "depth": pts[0]["depth"], "ceiling": round(c, 3), "how": how,
                             "allowed_raw_noise": round(allowed, 2), "denoise_factor": round(factor, 2)})
            ceil.sort(key=lambda c: c["depth"])
        fit = None
        m = [c for c in ceil if c["how"] == "measured" and c["depth"] > 0]
        if len(m) >= 3:
            b, a = np.polyfit(np.log10([c["depth"] for c in m]), [c["ceiling"] for c in m], 1)
            fit = {"form": "ceiling = a + b log10(depth)", "a": round(float(a), 3), "b": round(float(b), 3), "n": len(m)}
        sheets[node] = {"label": label, "knob": knob, "what": what, "meant": meant,
                        "values": sorted({p["value"] for pts in tg.values() for p in pts}),
                        "targets": {t: pts[0]["depth"] for t, pts in tg.items()},
                        "sensors": sens, "flags": sorted(set(flags)), "ceiling": ceil, "ceiling_fit": fit}
    out = {"generated": time.strftime("%Y-%m-%d %H:%M"), "baseline": BASE, "band_top": BAND_TOP,
           "sensor_info": {k: list(v) for k, v in SENSOR_INFO.items()}, "nodes": sheets}
    SHEETS.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "table"
    if cmd == "run":
        print(json.dumps(run(sys.argv[2], sys.argv[3], float(sys.argv[4]), force=True), indent=1))
    elif cmd == "sweep":
        rest = sys.argv[2:]
        tier = "all"
        if rest and rest[0].startswith("--tier="):
            tier, rest = rest[0].split("=", 1)[1], rest[1:]
        sweep(rest or TARGETS, tier)
    elif cmd == "datasheet":
        d = datasheet()
        for n, s in d["nodes"].items():
            print(f"{s['label']}: {len(s['targets'])} targets, {len(s['flags'])} flags, ceiling fit {s['ceiling_fit']}")
    else:
        table()
