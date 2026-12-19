#!/usr/bin/env python3
"""Filter combine (owner 2026-12-10): "the filter conditioner node ... works on any secondary sub group that gives options
before it gets combined into the main image ... the filter combine step ... combines the channels in just ratios that you
can set."

This is now the ratio mixer.  Filter conditioner has already made the secondary filter's layer beside the base master
(`<stem>_cond_HC|F|OC|SC.fits`, pipeline/filter_conditioner.py).  Combine reads those layers and adds each one to R, G and
B by the ratios in `--fc-mix` (the node's `mix` Pinned control), times `strength`.  The base pixels themselves are never
scaled.  The result is `<master>_combined.fits` beside the master; Background extraction runs on it.

A DUAL-BAND TAP combo (HC + OC from Dual-band bias) is the same line light the master already holds, so it is added at
a quarter of the master's scale: the ratio reads as a tint and the tone solve is not pushed to a brighter sky.  A
supplementary filter's layer (the filter-split path) keeps the additive 1.0.

Presets (the dropdown, plus exact values such as "HC:1,0,0.2;OC:0,0.5,0.5"):
  auto / galaxy   HC -> R x1.00, B x0.20          (exactly the 12-09 galaxy look)
  nebula          F  -> R, G, B x the chosen weight (the measured default, see REPORT_2026-12-10_filter_conditioner.md)
  SHO             SC -> R, HC -> G, OC -> B
  HOO             HC -> R x1.00, OC -> G/B x0.50
A layer that is not on disk is skipped and named in the log; no layer at all leaves the base master as it is.  The node
runs at the head of pipelines.graxpert_bgext, so Condition, the full flow and the app's Run all get it from one place.
Where the node is off, the master passes through untouched.

    python pipeline/filter_combine.py <master.fits>        # what it would do (writes the combined master)
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
NODE = "filter_combine"
VERSION = 7        # 12-11: a continuum-subtracted layer (Continuum subtraction / Galaxy light correction) blends continuously
# Continuous blend of a continuum-subtracted H-alpha layer (owner 2026-12-11: "a continuous layer blend"; practitioners add
# the whole continuum-subtracted layer, never discrete "knots").  Every rule is POINTWISE (12-11 M 31: a split-half
# weight smoothed over 1.5-3 px let each star's tiny residue raise the weight round the star, so the diffuse H-alpha
# under it came through as a halo -- 40% of stars ringed > 1 sigma; the raw layer had none):
#   denoise = one gentle 1.2-px Gaussian on the LAYER only (the picture's own denoise budget is untouched)
#   bg      = the layer's own large-scale level (a residual sky offset) removed, so the sky never turns red
#   shrink  = max(layer - 3 n, 0): n = the local noise of the same blurred layer, from the two LP halves' difference --
#             noise goes, a knot keeps everything above its noise (faint knots show faintly, never boosted)
#   agree   = min(half a, half b) / (2 sqrt2 n), clipped 0..1: light only one half holds fades out
BLEND_T, BLEND_HALF_T, BLEND_NOISE_SCALE, BLEND_DENOISE, BLEND_BG_PX = 3.0, 2.0, 12.0, 1.2, 128
NEBULA_F = 0.05    # the measured default; REPORT_2026-12-10_filter_conditioner.md picks it from the sensors

# layer type -> (R, G, B) ratios.  base is never scaled.
MIX_PRESETS: dict[str, dict[str, tuple[float, float, float]]] = {
    "galaxy": {"HC": (1.0, 0.0, 0.2)},
    "nebula": {"F": (NEBULA_F, NEBULA_F, NEBULA_F)},
    "SHO": {"SC": (1.0, 0.0, 0.0), "HC": (0.0, 1.0, 0.0), "OC": (0.0, 0.0, 1.0)},
    "HOO": {"HC": (1.0, 0.0, 0.0), "OC": (0.0, 0.5, 0.5)},
}
TYPES = ("HC", "F", "OC", "SC")


def settings() -> dict:
    import filter_split as FS
    s = FS.setting(NODE, "strength")
    return {"mode": FS.setting(NODE, "mode"),
            "strength": "auto" if s in ("auto", "", None) else float(s),
            "mix": FS.setting(NODE, "mix")}


AUTO_KNOT_GAIN = 10.0     # owner 2026-12-13: "M 31_ASIP3_TEST_knotgate_x10.jpg" -- x10 "so we can let more LP filter
#                           frames increase the knots naturally"; "that should be how the real ASIP pipeline treats
#                           galaxies with both LP and IRCUT subs"


KNOT_GAIN_BY_TARGET = {
    "m33": 6.0,           # owner 2026-12-13, after the rim test (colour blur 4/2/1 at x10): "it seems like 1.0 fares
#                           the best, maybe use 7.0x instead of 10.0x", then on the x7 render "Lets do knots at 6.0x and
#                           then move it to review for acceptance" (M 33's colour blur 1.0 is in PER_TARGET_ARGS)
}


def strength_for(t, supp: str | None) -> float:
    """The mix strength for this target: a pinned number wins; auto = the target's own knot gain (KNOT_GAIN_BY_TARGET)
    or x10 for a galaxy with an LP supplement (the knot gate's look), 1.0 for everything else."""
    s = settings()["strength"]
    if s != "auto":
        return float(s)
    if _into(t) == "galaxy" and str(supp or "").upper() == "LP":
        return KNOT_GAIN_BY_TARGET.get(getattr(t, "id", ""), AUTO_KNOT_GAIN)
    return 1.0


def _into(t) -> str:
    return "nebula" if str(getattr(t, "preset", "")) == "nebula" else "galaxy"


def parse_mix(text: str, into: str) -> tuple[dict[str, tuple[float, float, float]], str]:
    """Preset name or exact 'TYPE:r,g,b;TYPE:r,g,b' -> {type: ratios}, plus a short why."""
    raw = str(text or "auto").strip()
    low = raw.lower()
    if low in ("", "auto"):
        key = "nebula" if into == "nebula" else "galaxy"
        return dict(MIX_PRESETS[key]), f"auto ({key})"
    if low in ("galaxy", "nebula", "sho", "hoo"):
        return dict(MIX_PRESETS[low.upper() if low in ("sho", "hoo") else low]), low
    out: dict[str, tuple[float, float, float]] = {}
    for tok in re.split(r"[;|]", raw):
        tok = tok.strip()
        if not tok:
            continue
        m = re.match(r"^\s*(HC|F|OC|SC)\s*[:=]\s*(.+?)\s*$", tok, re.IGNORECASE)
        if not m:
            return dict(MIX_PRESETS["nebula" if into == "nebula" else "galaxy"]), f"unreadable mix {raw!r}: auto"
        vals = [x for x in re.split(r"[,\s/]+", m.group(2).strip()) if x]
        if len(vals) != 3:
            return dict(MIX_PRESETS["nebula" if into == "nebula" else "galaxy"]), f"mix {tok!r} needs 3 ratios: auto"
        try:
            out[m.group(1).upper()] = tuple(float(np.clip(float(x), 0.0, 20.0)) for x in vals)
        except ValueError:
            return dict(MIX_PRESETS["nebula" if into == "nebula" else "galaxy"]), f"mix {tok!r} is not numeric: auto"
    if not out:
        return dict(MIX_PRESETS["nebula" if into == "nebula" else "galaxy"]), f"empty mix {raw!r}: auto"
    return out, f"exact ({raw})"


def active(master: Path, target: str | None = None):
    """(target, supplement filter, paths) when the combine applies to this master, else None.

    `target` names the target when the master is not at siril/<id>/output/ -- the app's stack cache
    (_cache/stacks/<hash>/master.fits). Without it a cached master read as no target, so run_pipeline left the
    combine out of the split-cache key and every tuner value reused one split (12-11: M 31's knot strengths
    5/10/20 and M 42's mix pins all rendered the same picture).

    A dual-band tap is a second source of conditioner layers: no supplementary Stack is needed, and the
    marker written by pipeline/dualband_taps.py says which channels the graph asked for."""
    import filter_split as FS
    import pipelines as P
    m = Path(master)
    t = P.TARGETS.get(target or m.parent.parent.name)
    if t is None or not FS.node_on(t.preset, NODE) or settings()["mode"] == "off":
        return None
    got = FS.available(m)
    if got:
        return (t, got[0], got[1])
    try:
        import dualband_taps as DT
        mark = DT.read_marker(m)
    except Exception:                                            # noqa: BLE001
        mark = {}
    return (t, "TAP", {}) if mark.get("layers") else None


def _read(p: Path) -> np.ndarray:
    from astropy.io import fits
    a = np.asarray(fits.getdata(str(p)), dtype=np.float32)
    if a.ndim == 3:
        if a.shape[0] not in (3, 4):
            raise ValueError(f"{p.name}: not a 3-plane colour layer: {a.shape}")
        return a[:3]
    if a.ndim != 2:
        raise ValueError(f"{p.name}: not a single-plane or 3-plane layer: {a.shape}")
    return a


def _layer_side(master: Path, typ: str) -> Path | None:
    import filter_conditioner as FCO
    p = FCO.layer_path(master, typ)
    s = FCO.sidecar_path(master, typ)
    return p if p.exists() and s.exists() else None


def available_layers(master: Path) -> dict[str, Path]:
    return {t: p for t in TYPES if (p := _layer_side(master, t)) is not None}


def _cs_sig(path: Path) -> str:
    try:
        return str(json.loads(Path(path).with_suffix(".json").read_text(encoding="utf-8")).get("sig", ""))
    except (OSError, ValueError):
        return ""


def _side_sig(master: Path, typ: str) -> str:
    import filter_conditioner as FCO
    try:
        return str(json.loads(FCO.sidecar_path(master, typ).read_text(encoding="utf-8")).get("sig", ""))
    except ValueError:
        return ""


def continuous_layer(master: Path, kind: str) -> tuple[np.ndarray, dict]:
    """The continuous H-alpha layer from <stem>_<kind>_HC(_a|_b).fits (kind 'glc' or 'cs')."""
    import cv2
    import continuum_subtraction as CS
    full, a, b = (_read(CS.layer_path(master, kind, h)) for h in ("", "a", "b"))

    def bg(x):
        f = max(1, int(BLEND_BG_PX // 8))
        small = cv2.resize(x, (max(1, x.shape[1] // f), max(1, x.shape[0] // f)), interpolation=cv2.INTER_AREA)
        small = cv2.medianBlur(small.astype(np.float32), 5)
        small = cv2.GaussianBlur(small, (0, 0), BLEND_BG_PX / f / 2)
        return cv2.resize(small, (x.shape[1], x.shape[0]), interpolation=cv2.INTER_LINEAR)

    level = bg(full)
    g = lambda x: cv2.GaussianBlur(x.astype(np.float32), (0, 0), BLEND_DENOISE)        # noqa: E731
    Bf, Ba, Bb = g(full - level), g(a - level), g(b - level)
    Ds = g((a - b) / 2)
    n = np.sqrt(cv2.GaussianBlur(Ds * Ds, (0, 0), BLEND_NOISE_SCALE)) + 1e-30
    shrink = np.clip(Bf - BLEND_T * n, 0, None)
    agree = np.clip(np.minimum(Ba, Bb) / (BLEND_HALF_T * np.sqrt(2) * n), 0, 1)
    lay = shrink * agree
    kept = lay > 0
    rep = {"kept_frac": round(float(kept.mean()), 5),
           "agree_mean_where_kept": round(float(agree[kept].mean()), 4) if kept.any() else 0.0,
           "noise_median": float(np.median(n)), "level_removed_median": float(np.median(level)), "kind": kind}
    return lay.astype(np.float32), rep


def _cs_layer(master: Path, t, log=print) -> tuple[Path | None, str | None]:
    """Run Galaxy light correction / Continuum subtraction where the pipeline has them on; the layer to blend."""
    try:
        import continuum_subtraction as CS
        import galaxy_light_correction as GLC
        if not CS.active(master, t.id):
            CS.stamp_inactive(master, t.id)
            return None, None
        g_out = None
        if GLC.active(master, t.id):
            g_out, _ = GLC.prepare(master, t.id, log=log)      # computes CS in the same pass when CS is not cached
        c_out, _ = CS.prepare(master, t.id, log=log)           # cached by now; stamps the node
        if g_out is not None:
            return Path(g_out), "glc"
        if c_out is not None:
            return Path(c_out), "cs"
    except Exception as e:                                   # noqa: BLE001 -- the conditioner's layer stands
        log(f"  filter combine: continuum subtraction not run ({type(e).__name__}: {e})")
    return None, None


def _prepare(master: Path, log=print) -> Path:
    """The master background extraction should use: the combined one where the node is on, else the master itself."""
    master = Path(master)
    try:
        act = active(master)
    except Exception as e:                                   # noqa: BLE001 -- the combine never stops a run
        log(f"  filter combine: not read ({type(e).__name__}: {e}); the base master as it is")
        return master
    if not act:
        return master
    t, supp, _paths = act
    st = settings()
    st["strength"] = strength_for(t, supp)
    try:                                                     # the conditioner runs first wherever the combiner runs
        import filter_conditioner as FCO
        FCO.prepare(master, log=log)
    except Exception as e:                                   # noqa: BLE001
        log(f"  filter combine: conditioner not run ({type(e).__name__}: {e})")
    why = ""
    mix_setting = st["mix"]
    if supp == "TAP":
        try:
            import dualband_taps as DT
            mark = DT.read_marker(master)
            mix_setting = mark.get("mix") or st["mix"]
            why = f"taps ({mix_setting})"
        except Exception:                                        # noqa: BLE001
            mark = {}
    mix, why2 = parse_mix(mix_setting, _into(t))
    if supp == "TAP" and why:
        why = f"{why}, {why2}"
    else:
        why = why2
    layers = available_layers(master)
    cs_path, cs_kind = _cs_layer(master, t, log=log) if supp != "TAP" else (None, None)
    if cs_path is not None:
        layers["HC"] = cs_path                                   # the continuum-subtracted layer replaces the knot layer
    use = {k: layers[k] for k in mix if k in layers}
    missing = sorted(set(mix) - set(use))
    if not use:
        log(f"  filter combine: no conditioner layer for {why}"
            + (f" (missing {', '.join(missing)})" if missing else "") + "; the base master as it is")
        return master
    out = master.with_name(master.stem + "_combined.fits")
    sig = json.dumps({"v": VERSION, "master": master.stat().st_mtime,
                      "layers": {k: (_cs_sig(cs_path) if (k == "HC" and cs_path is not None) else _side_sig(master, k))
                                 for k in use},
                      "continuous": ([cs_kind, BLEND_T, BLEND_HALF_T, BLEND_NOISE_SCALE, BLEND_DENOISE, BLEND_BG_PX]
                                     if cs_path is not None else None),
                      "strength": st["strength"], "mix": {k: list(mix[k]) for k in use},
                      "mix_setting": mix_setting}, sort_keys=True)
    side = out.with_suffix(".json")
    if out.exists() and side.exists():
        try:
            if json.loads(side.read_text(encoding="utf-8")).get("sig") == sig:
                log(f"  filter combine: {why} (unchanged) -> {out.name}")
                return out
        except ValueError:
            pass
    from astropy.io import fits
    t0 = time.time()
    with fits.open(master) as h:
        hdr = h[0].header.copy()
        base = np.asarray(h[0].data, dtype=np.float32)
    if base.ndim != 3 or base.shape[0] not in (3, 4):
        log(f"  filter combine: the base master is {base.shape}, not an RGB frame; base as it is")
        return master
    res = base[:3].copy()
    used = {}
    # A tap is the SAME line light the master already holds: add it at a fraction so the ratio reads as a
    # tint instead of doubling every line (measured: adding HC/OC at 1.0 pushed NGC 7000's tone solve to a
    # brighter sky, L 29.6 vs the milestone's 14.7).  The node's strength setting scales it further.
    gain = st["strength"] * (0.25 if supp == "TAP" else 1.0)
    blend_rep = None
    for typ, path in use.items():
        if typ == "HC" and cs_path is not None:
            lay, blend_rep = continuous_layer(master, cs_kind)
        else:
            lay = _read(path)
        if lay.shape != res.shape[1:] and lay.shape != res.shape:
            log(f"  filter combine: layer {path.name} is {lay.shape}, the base {res.shape}; layer skipped")
            continue
        ratios = mix[typ]
        if lay.ndim == 2:
            for c in range(3):
                if ratios[c]:
                    res[c] += gain * ratios[c] * lay
        else:                                                    # the F continuum carries its own RGB
            for c in range(3):
                if ratios[c]:
                    res[c] += gain * ratios[c] * lay[c]
        used[typ] = {"file": path.name, "ratios": [round(float(x), 4) for x in ratios],
                     "layer_max": round(float(np.max(lay)), 8), "planes": int(lay.shape[0]) if lay.ndim == 3 else 1}
    if not used:
        log("  filter combine: no layer matched the base grid; base as it is")
        return master
    hdr["FCMIX"] = (why, "Filter combine: ratio preset")
    hdr["FCSTREN"] = (st["strength"], "Filter combine strength")
    hdr["FCLAYERS"] = (",".join(sorted(used)), "Conditioner layers mixed into R,G,B")
    fits.writeto(out, res.astype(np.float32), hdr, overwrite=True)
    rep = {"sig": sig, "version": VERSION, "mix_setting": mix_setting, "mix": why, "strength": st["strength"],
           "base": master.name, "supplement": supp, "target": t.id, "into": _into(t), "layers": used,
           "missing": missing, "seconds": round(time.time() - t0, 1),
           "continuous_blend": blend_rep}
    side.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8", newline="\n")
    log(f"  filter combine: {why}, {', '.join(sorted(used))} x{st['strength']:g}"
        + (f" (continuous blend of the {cs_kind.upper()} layer: light kept on {blend_rep['kept_frac']:.2%} "
           f"of the frame)" if blend_rep else "") + f" -> {out.name}")
    return out


def prepare(master: Path, log=print) -> Path:
    """The node's entry point, with its ACTUAL stamp for the node trace (owner 2026-12-10)."""
    master = Path(master)
    out = _prepare(master, log=log)
    try:
        import node_trace as NT
        if Path(out) != master:
            NT.stamp_if(NODE, "ran", f"ratio mixer -> {Path(out).name}")
        else:
            try:
                why = ("no supplementary layer to mix (Filter split produced no second-filter stack)"
                       if active(master) is None else "no conditioner layer for this mix")
            except Exception:                              # noqa: BLE001
                why = "no supplementary layer / combine not applicable"
            NT.stamp_if(NODE, "skipped", why)
    except Exception:                                      # noqa: BLE001 -- a stamp never stops a render
        pass
    return out


if __name__ == "__main__":
    print(prepare(Path(sys.argv[1])))
