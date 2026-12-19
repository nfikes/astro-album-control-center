#!/usr/bin/env python3
"""Node settings the owner PINS in Pipelines with a dropdown (owner 2026-12-03: "in the denoise node, allow pinning the
version in a drop down"). One small file, data/node_settings.json, written by the app (serve.py /node-settings) and read
by the pipeline stage itself, so the run does exactly what the map shows.

    {"final_denoise": {"ai_model": "2.0.0"}}

Only the choices listed by choices() can be stored; anything else is refused. "latest" means GraXpert's own default.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "data" / "node_settings.json"


def _graxpert_denoise_models() -> list[str]:
    d = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "GraXpert" / "GraXpert" / "denoise-ai-models"
    vers = [p.name for p in d.iterdir() if p.is_dir() and (p / "model.onnx").exists()] if d.is_dir() else []
    return sorted(vers, key=lambda v: [int(x) if x.isdigit() else 0 for x in v.split(".")], reverse=True)


def choices() -> dict:
    """Every pinnable setting: node id -> key -> {label, options, default, help}."""
    models = _graxpert_denoise_models()
    return {"denoise": {"ai_model": {
        "label": "GraXpert AI model",
        "options": [*models, "latest"],
        "default": models[0] if models else "latest",
        "help": "the denoise model for the LINEAR pass -- where the AI denoise belongs (owner 2026-12-03: \"run GraXpert "
                "at the highest version now that it is in the linear stage\"). Default: the highest installed."}},
            # STACK (owner 2026-12-03: "people using the system ... would like to be able to control as much as
            # they can for each node"). "auto" = today's rule; pipelines._run_cloud_weighted applies the pins.
            # COLOUR CALIBRATION (owner 2026-12-13: "Most andromeda pictures have a nice blend of blue red and orange").
            # Siril's SPCC makes its white reference come out white; the default, an average spiral galaxy, makes
            # M 31's old-star disk neutral (measured 12-11: disk ln R/B 0.120 -> 0.009 at SPCC, the 2025 reference
            # 0.33). "sun" = a G2V star is white, the daylight convention: on the IMX585 + UV/IR block that is R x1.095,
            # B x0.921 (ln R/B +0.173) everywhere; the sky is neutralised separately, so it stays grey.
            "pcc": {
                "white_ref": {"label": "White reference", "options": ["auto", "galaxy", "sun"], "default": "auto",
                              "help": "auto = galaxy (Siril's default: an average spiral galaxy is white, so a galaxy "
                                      "disk comes out neutral). sun = the Sun (G2V) is white: old-star disks show "
                                      "their own warm orange and young arms stay blue against them"}},
            "stack": {
                "sky_waves": {"label": "Per-frame sky fit detail", "options": ["auto", "3", "4", "5", "6", "8"],
                              "default": "auto", "help": "auto = the default fit (clusters 5); higher follows finer sky"},
                "cloud_weight_floor": {"label": "Cloud weight floor", "options": ["auto", "0.02", "0.05", "0.1", "0.2", "0.3"],
                                       "default": "auto",
                                       "help": "auto = 0.05: the least a clouded patch of a frame can count"},
                "edge_profile": {"label": "Frame-edge profile", "options": ["auto", "on", "off"], "default": "auto",
                                 "help": "auto = on: removes the Seestar's brighter frame borders"},
                "even_noise": {"label": "Even the noise", "options": ["auto", "on", "off"], "default": "auto",
                               "help": "auto = on: evens the noise where frame coverage differs"}},
            # FILTER SPLIT / CONDITIONER / COMBINE (owner 2026-12-09/10; pipeline/filter_split.py,
            # pipeline/filter_conditioner.py, pipeline/filter_combine.py)
            "filter_combine": {
                "mode": {"label": "Combine", "options": ["auto", "off"], "default": "auto",
                         "help": "auto = mix the conditioner's layers into the base by the ratio preset below"},
                "strength": {"label": "Mix strength", "options": ["auto", "0.5", "0.75", "1.0", "1.5", "2.0", "3.0", "5.0",
                                                               "10", "15", "20", "30", "50", "75", "100"],
                             "default": "auto", "help": "auto = x10 for a galaxy with LP + IRCUT subs (the knot gate, "
                                                        "owner 12-13), else 1.0: the preset's ratios once. M 31's LP knots are "
                                                        "added at ~1% of the galaxy's red at x1 (owner 12-11: 'M31 "
                                                        "should have nebula knots in it'). Measured 12-11: x30 only "
                                                        "cancels the blue of the arms the knots sit in (neutral, "
                                                        "not red), so 50-100 are offered; the layer is zero off "
                                                        "the knots, so the sky is untouched"},
                "mix": {"label": "Ratio mix (--fc-mix: R,G,B per channel)", "options": [
                    "auto", "galaxy", "nebula", "SHO", "HOO",
                    "HC:1,0,0.2", "HC:0.7,0,0.15", "F:0.05,0.05,0.05", "F:0.1,0.1,0.1", "F:0.25,0.25,0.25",
                    "F:0.5,0.5,0.5", "F:1,1,1", "F:2,2,2", "F:3,3,3", "F:4,4,4",
                    "HC:1,0,0;OC:0,0.5,0.5", "SC:1,0,0;HC:0,1,0;OC:0,0,1"],
                        "default": "auto",
                        "help": "auto = galaxy (HC into R x1, B x0.2) or nebula (F, the measured weight). "
                                "SHO = SC->R, HC->G, OC->B; HOO = HC->R, OC->G/B x0.5. Exact values: "
                                "'TYPE:r,g,b;TYPE:r,g,b' (HC/F/OC/SC)."}},
            # owner 2026-12-11 (pipeline/continuum_subtraction.py, pipeline/galaxy_light_correction.py)
            "continuum_subtraction": {
                "mode": {"label": "Subtract", "options": ["auto", "on", "off"], "default": "auto",
                         "help": "auto = off: a galaxy with LP + IRCUT subs takes the Filter conditioner's knot gate "
                                 "instead (owner 12-13). on = remove the LP red's continuum (stars + galaxy light) with the ratio measured on "
                                 "the stars; Filter combine then blends the H-alpha layer continuously"},
                "psf_match": {"label": "Match star sharpness", "options": ["auto", "off"], "default": "auto",
                              "help": "auto = blur the sharper stack to the softer one's star width so stars cancel "
                                      "instead of leaving rings"},
                "k": {"label": "Continuum ratio k", "options": ["auto", "0.10", "0.12", "0.14", "0.16", "0.18", "0.20",
                                                               "0.22", "0.25"], "default": "auto",
                      "help": "auto = LP_R / IRCUT_R over hundreds of stars (stars have no H-alpha). M 31 12-08: 0.146 "
                              "on star wings, 0.178 on the bright disk"}},
            "galaxy_light_correction": {
                "mode": {"label": "Correct", "options": ["auto", "off"], "default": "auto",
                         "help": "auto = the continuum ratio follows the light's colour (red galaxy light holds more LP "
                                 "red than blue light); off = one ratio for the whole frame"}},
            # owner 2026-12-13 (M 31 star streak): "Do Gaia with ground fill I think that is what fixes it" / "It can be
            # a setting in the GAIA node."
            "star_gaia": {
                "inpaint": {"label": "Under-star fill", "options": ["auto", "telea", "fill"], "default": "auto",
                            "help": "what the Gaia painter lays under each star before re-colouring it. auto = the "
                                    "photo's own choice (pipeline/star_gaia.INPAINT_BY_TARGET: M 31 fill, owner 12-13 "
                                    "\"Ground fill adds a tiny edge in there but that is fine.\"), telea otherwise. telea = OpenCV "
                                    "inpainting (every render before 12-13); it drags a bright edge along a footprint "
                                    "that merges two close stars (M 31's pinned streak: 8.2 before Gaia -> 21.2). fill = "
                                    "the ground fill: the sky round the footprint, no dragged edge (M 31: 9.4; changes "
                                    "1.3% of the frame by more than 3/255). experiments/m31_colour/pin_streak_fix.py"},
                # owner 2026-12-13 (NGC 6871 hard edges): "those defects are from the GAIA node, we might need to tune that
                # node very carefully so it doesn't do that to ... the area around the stars"
                # owner 2026-12-17 ("The reason we might have turned it off was because of weird artifacts appearing.
                # When it should be simply changing the color of the star."): colour = each pixel keeps its own light
                # (shape and brightness exactly as rendered), only its colour moves toward the star's Gaia colour by
                # the star's share of that pixel's light; no under-star fill, no ground rebuild, no halo rebuild.
                "mode": {"label": "What it changes", "options": ["colour", "rebuild"], "default": "colour",
                         "help": "colour = only the star's colour: every pixel keeps its light, so the step cannot "
                                 "draw edges, polygons, blots or discs. rebuild = the 12-06..12-16 painter (fills the "
                                 "ground under each star, rebuilds halos; the Under-star fill and Ground settings "
                                 "below apply only here). experiments/asip3_render/gaia_colour_only.py"},
                "ground_s": {"label": "Ground under stars", "options": ["0", "0.1", "0.2", "0.35", "0.5"], "default": "0",
                             "help": "over nebula, where the Gaia painter rebuilds the ground under a star. 0 = the whole "
                                     "footprint (ASIP 3 as locked; on NGC 6871 it left flat polygons with hard edges "
                                     "beside stars: red-green edges on the owner's 30 strokes 0.80, 0.47 without the node). "
                                     "A number = only where the star's own light reaches that screen intensity; below "
                                     "it the render's own nebula stays. experiments/edge_tool/gaia_ground_sweep.py"},
            },
            "filter_conditioner": {
                "evidence": {"label": "Knot evidence, sigma half/full (--fcond-evidence)",
                             "options": ["2.5/4.0", "3.5/6.0", "3.0/5.0", "2.5/4.5", "2.0/3.5"], "default": "2.5/4.0",
                             "help": "an H-alpha knot is kept when it stands in BOTH LP halves above the first value "
                                     "and in the full LP stack above the second. M 31, 1 h LP (2026-12-10): 3.5/6.0 kept "
                                     "4 knots (1 in empty sky), 2.5/4.0 kept 104 (13 in sky), 2.0/3.5 kept 428 (143 in "
                                     "sky = noise). experiments/lp_supply/sweep_thresholds.py"},
                "mode": {"label": "Condition", "options": ["auto", "off"], "default": "auto",
                         "help": "auto = condition the secondary lane by the pair below"},
                # owner 2026-12-13 (M 33): "nebula knots are good on M33 but they still stick out like sore thumbs, is
                # there a way to blend them into the galaxy a bit more like they would be naturally?"
                "knot_feather": {"label": "Knot edge softness, px", "options": ["auto", "1.2", "3", "6", "10"], "default": "auto",
                                 "help": "how far each kept knot fades into the galaxy (the gate mask's blur). auto = the "
                                         "photo's own (filter_conditioner.KNOT_FEATHER_BY_TARGET: M 33 6, owner 12-13 "
                                         "\"I think feather 6 is good.\"), 1.2 otherwise. 1.2 = the "
                                         "crisp edge every render had before 12-13; wider = the knot's light runs out "
                                         "softly instead of stopping at its evidence edge"},
                "knot_scale": {"label": "Knot glow kept, px", "options": ["16", "32", "64"], "default": "16",
                               "help": "the largest scale of hydrogen light the knot layer carries (detection always "
                                       "uses 16). 16 = only the compact core; 32 / 64 = the knot keeps the diffuse "
                                       "glow a real HII region has round it"},
                "star_mask": {"label": "Star mask (--fcond-star-mask)", "options": ["auto", "detect", "gaia", "ew"], "default": "auto",
                              "help": "which spots count as stars (a knot touching one is dropped). auto = ew for a galaxy "
                                      "with LP + IRCUT subs (owner 12-13: 'that should be how the real ASIP pipeline treats "
                                      "galaxies with both LP and IRCUT subs'), detect otherwise. detect = every compact "
                                      "bright spot in the IRCUT stack; in a galaxy disk that includes the knots themselves "
                                      "(M 31 12-11: 42% of the bright disk masked, 943 of 1,005 evidenced knots dropped). "
                                      "gaia = only spots holding a Gaia catalogue star. ew = knot gate: LP aligned + matched to the IRCUT stars, a knot kept "
                                      "only when its net line flux is > 0.6 of its own continuum (stars net ~0) and it is "
                                      "outside every G < 10 star's reach (the filter's halos). M 31: 58 knots, 75% red in "
                                      "the 2025 reference (chance 11%); Star colour from Gaia then keeps those knots as rendered "
                                      "(it greys StarNet's uncatalogued 'stars'). experiments/asip3_render/m31_knot_gate.py"},
                "into": {"label": "Into the base image (--fcond-into)", "options": ["auto", "galaxy", "nebula"], "default": "auto",
                         "help": "auto = the target's class (cluster counts as galaxy). galaxy = LP -> HC, "
                                 "nebula = IRCUT -> F (the continuum)."},
                "filter": {"label": "Secondary filter (--fcond-filter)", "options": ["auto", "LP", "IRCUT", "Ha", "OIII", "SII"],
                           "default": "auto",
                           "help": "auto = the supplementary lane's filter. Ha/OIII/SII mono -> HC/OC/SC "
                                   "(synthetic tests only: Filter split has no mono lane yet)."}},
            "final_denoise": {"ai_model": {
        "label": "GraXpert AI model",
        "options": ["latest", *_graxpert_denoise_models()],
        "default": "latest",
        "help": "the denoise model GraXpert runs; 3.0+ sharpens as it denoises (popcorn on stretched noise), "
                "2.0.0 only smooths. Installed models only."}}}


def load() -> dict:
    try:
        return json.loads(PATH.read_text(encoding="utf-8")) if PATH.exists() else {}
    except (OSError, ValueError):
        return {}


def get(node: str, key: str) -> str:
    c = choices().get(node, {}).get(key)
    v = load().get(node, {}).get(key)
    if c is None:
        return v
    return v if v in c["options"] else c["default"]


def put(node: str, key: str, value: str) -> str | None:
    """Store a pin; returns an error string, or None when stored."""
    c = choices().get(node, {}).get(key)
    if c is None:
        return f"{node}.{key} is not pinnable"
    if value not in c["options"]:
        return f"{value!r} is not one of {c['options']}"
    allv = load()
    allv.setdefault(node, {})[key] = value
    tmp = PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(allv, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, PATH)
    return None


if __name__ == "__main__":
    print(json.dumps({"settings": load(), "choices": choices()}, indent=1))
