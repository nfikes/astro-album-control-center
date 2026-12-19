#!/usr/bin/env python3
"""The recipe book: every pipeline family as a node graph, for the album's Dev window.

Writes data/pipeline_recipe.json, which the Pipelines window (pipeline_nodes.js) draws as
Blender-style nodes. The VALUES are read from the code every time this runs, so the book
cannot drift from what ships:
  * family knobs   = pipeline/pipelines.py PROTECTED_PRESET_ARGS (+ PER_TARGET_ARGS);
  * chain defaults = the add_argument defaults of pipeline/presets/run_galaxy_protected.py,
    read with ast (the parser is built inside main(), so it cannot be imported);
  * stack facts    = CLASSIC_BELOW, CLASSIC_TARGETS, FRAME_SKY_*, drizzle_pixfrac().
Only the words are curated here: what each stage is, what it fixes, and the measured facts
behind it. When the owner names something he doesn't like in a photo, look up "fixes" first:
it may already be a stage with a knob.

    python tools/pipeline_recipe.py          # rewrite data/pipeline_recipe.json
"""
from __future__ import annotations

import ast
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
import pipelines as P  # noqa: E402

CHAIN = ROOT / "pipeline" / "presets" / "run_galaxy_protected.py"
OUT = ROOT / "data" / "pipeline_recipe.json"


def chain_defaults() -> dict[str, object]:
    """--flag -> default, straight from run_galaxy_protected.py's add_argument calls."""
    out: dict[str, object] = {}
    for node in ast.walk(ast.parse(CHAIN.read_text(encoding="utf-8"))):
        if not (isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument"
                and node.args and isinstance(node.args[0], ast.Constant)):
            continue
        flag = node.args[0].value
        if not str(flag).startswith("--"):
            continue
        kw = {k.arg: k.value for k in node.keywords}
        if "action" in kw and isinstance(kw["action"], ast.Constant) and kw["action"].value == "store_true":
            out[flag] = False
            continue
        try:
            out[flag] = ast.literal_eval(kw["default"]) if "default" in kw else None
        except ValueError:
            out[flag] = ast.unparse(kw["default"])
    return out


def parse_args(lst: list[str]) -> dict[str, object]:
    """['--a', '1', '--b', '--c', 'x', 'y'] -> {'--a': '1', '--b': True, '--c': 'x y'}."""
    out, key, vals = {}, None, []
    for tok in lst + ["--"]:
        if tok.startswith("--"):
            if key:
                out[key] = " ".join(vals) if vals else True
            key, vals = (tok if tok != "--" else None), []
        else:
            vals.append(tok)
    return out


# ── the curated part: words only ────────────────────────────────────────────
# cat colours the node header (Blender-like): input, stack, linear, colour, stretch,
# split, tone, noise, finish, output, dev
# Rejected (owner 2026-11-26, "I personally like stars"): star reduction, which stays in
# the chain switched off (--star-reduce, pipeline/presets/star_reduce.py).
# Experiments get a node only once adopted into the real chain (owner 2026-11-26).
NODES = {
    "subs": dict(title="Telescope subs", cat="input", where="deposit", file="tools/ (ingest)",
                 does="Night's light frames off the telescope, staged as hard links.",
                 fixes=[], flags=[],
                 facts=["The device calibrates darks + flats itself; our darks ADD noise."]),
    "discard": dict(title="Sub organization", cat="stack", where="stack",
                    file="pipeline/pipelines.py organize_subs (+ _harvest_held, cloud_weight_stack)",
                    does="Nominates the subs that stack and sets aside the ones that would hurt the picture "
                    "(owner 2026-11-29). Subs at a considerable angle or offset from the majority -- a thin "
                    "stack with one odd night -- are HELD OUT (footprints from their headers; while the sub count "
                    "falls >20% across a cell of the frame, the least-covering sub waits): kept staged, judged again "
                    "on every re-stack so new subs can bridge the gap. Clouds: each part of each frame weighted by "
                    "how clear it was (harvest, 2026-11-28); trees: the obstruction crop; satellites and planes: "
                    "a sub with a trail is DISCARDED when staged (tools/satellite_trails.py, 2026-12-01), and "
                    "anything left is rejected per pixel against the median of the frames.",
                    fixes=["frame rotation edges / coverage bands", "clouds", "trees / obstructions",
                           "satellite / plane trails", "soft frames"], flags=[],
                    facts=["IC 1712: 15 subs upright on the pin + 10 from another night turned 37 deg and ~1000 px "
                           "off; their edge was the band (25 frames on one side, 15 on the other).",
                           "Held subs count nowhere: the master's frame count and hours are the subs used.",
                           "Tree detector scores corner darkness: misses lit foliage.",
                           "Owner 2026-12-01 (NGC 7000's thin vertical line): \"it should have been discarded at the sub "
                           "organization step\". Every new sub, and every sub of a thin target (<= 300), is scanned for "
                           "straight lines; one repeated in 3+ subs is sky (a filament), the pin is never dropped. "
                           "NGC 7000: 1 of 46 found (+6.9 sigma); 0 false hits in 101 Veil / M 8 / M 24 subs."]),
    "frame_sky": dict(title="Frame sky removal", cat="stack", where="stack",
                      file="pipeline/pipelines.py uses_frame_sky", does="Removes each registered "
                      "frame's own sky glow before integration (data-driven centre mask).",
                      fixes=["horizon glow", "sky anomalies", "gradients between nights"],
                      flags=[], facts=["Galaxies/clusters only; never nebula fields.",
                                       "Kept only where an A/B on the stacked master shows it helps.",
                                       "Clusters protect 256 px round the subject (v19, 2026-11-26): "
                                       "at 96 px a globular's halo was flattened (NGC 7078: the "
                                       "160-500 px rings kept 10-23% of their falloff; at 256 px "
                                       "43-137%), cloud wash still 33.8 -> 2.1.",
                                       "Runs at stack time: Recondition restacks a master only when a "
                                       "frame-sky version since it changed its class."]),
    "register": dict(title="Register", cat="stack", where="stack",
                     file="pipeline/pipelines.py stack; tools/choose_pin.py --auto (the pin node)",
                     does="Star registration onto the PINNED reference frame (reference_frame.txt). The PIN NODE "
                     "runs before every re-stack (rebuild_all): the candidate frame, from every night and the "
                     "majority filter, that the most exposure covers (>= 90% of its frame); it re-pins when that "
                     "gains >= 10 points of the exposure, or when the pin is a minority-filter frame. A pin marked "
                     "'# OWNER PIN' (the owner's framing, M 8 only) is never re-pinned. The median "
                     "plate-solved sub only seeds a target that has no pin yet.",
                     fixes=["framing jumps between renders", "large crop"], flags=[],
                     facts=["M 42 (2026-11-26): the median sub keeps 94% of the frame covered by 60% of "
                            "the subs, against 73% on the old pin.",
                            "Owner 2026-11-30: \"the node should be automatic\"; \"I want better photos instead of "
                            "perfectly framed photos. I can always crop and rotate.\" IC 434 59% -> 100%.",
                            "2026-12-01: the median rule had rewritten the pin inside every stack and undid the pin "
                            "node on IC 434, NGC 6605, NGC 6791 and NGC 6866 (IC 434's arcs came back); it now only "
                            "seeds a target with no pin."]),
    "stack": dict(title="Stack", cat="stack", where="stack", file="pipeline/pipelines.py stack",
                  does="Today: Siril integration, winsorized rejection, addscale normalisation. Plan: "
                  "CLOUD-WEIGHTED (pipeline/cloud_weight_stack.py): per frame its own sky, its clearness "
                  "map (its stars against the clear frames) and its cloud glow (against a stack of the "
                  "clearest frames) come off; each pixel is the mean weighted by clearness^2 / noise^2, "
                  "each colour only where the frame has it, outliers rejected. NGC 6946: 13 subs back, "
                  "8% less fine noise, more of the galaxy (owner: \"looks like it improved\").",
                  fixes=["dark dashes / bands (drizzle footprint)", "thin-stack artefacts"],
                  flags=[], facts=[]),
    "bgext": dict(title="Dynamic Background Extraction DBE", cat="linear", where="condition",
                  file="pipeline/pipelines.py graxpert_bgext", does="GraXpert AI background "
                  "extraction on the master (the dynamic background model).",
                  fixes=["light pollution gradient", "vignetting", "haze"], flags=[],
                  facts=["Alt-az rotation triangles (12-04): the coverage map joins the fit only where its own "
                         "sensors say it helps (step smaller, ripple not worse, subject and the triangles' nebula "
                         "kept). The pinned reference stays the main defence: it sets how much of the frame is "
                         "under-covered at all. A Gaussian-from-the-heatmap version is held back (owner: slightly "
                         "worse on M 8 and the Helix; to test later).",
                         "Keeps the sky's brightness; removes the glow's gradient AND its colour "
                         "(M 33 sky 1.20 : 1 : 1.31 -> 1.00 : 1 : 0.99).",
                         "GraXpert's own model followed big subjects: it took 40-45% of M 31's, "
                         "M 33's and M 42's subject light; -smoothing barely helped.",
                         "Since 2026-11-26 DBE: GraXpert's model is kept as the sky OUTSIDE the "
                         "subject's zone (its catalogue size placed by the plate solve, x1.75; "
                         "galaxies an ellipse at their measured angle), and under it the smoothest "
                         "surface that meets that sky is subtracted. Subject light taken: M 31 "
                         "37% -> 8%, M 33 39% -> 28%, M 42 34% -> 0%, the sky as flat as GraXpert's. "
                         "No catalogue size or plate solve: GraXpert's own. BGEXT_DBE in pipelines.py.",
                         "Rejected the same day: the half wave (4 cosine terms) kept the subject "
                         "but left dark bands below M 33, M 8 and M 31; refilling a 3-sigma "
                         "'subject' mask (41-47% of the frame) left blotches."]),
    "pcc": dict(title="Spectrophotometric Colour Calibration SPCC", cat="colour", where="chain [1/6]",
                file="pipeline/presets/galaxy_protected_a.ssf + astap_presolve.py",
                does="ASTAP plate solve, then Siril SPCC/PCC: stars set the white balance.",
                fixes=["wrong overall colour", "colour cast"], flags=["--osc-filter"],
                facts=["LP filter frames fall back correctly (was calibrated as UV/IR).",
                       "SPCC catalogue = local tiles (no ~ in the Siril path on Windows)."]),
    "sky_colour": dict(title="Dark-sky colour", cat="colour", where="chain [1a/6]",
                       file="pipeline/presets/sky_colour.py", does="Makes the SKY's colour uniform "
                       "while still linear; luminance unchanged.",
                       fixes=["edge glow bands", "magenta/green sky edges", "sky colour cast"],
                       flags=["--sky-colour"], facts=["IC 4604 band +55 -> +3 levels."]),
    "denoise": dict(title="Linear AI denoise", cat="noise", where="chain [1b/6]",
                    file="GraXpert -cmd denoising", does="GraXpert AI denoise on the LINEAR "
                    "frame; the stretch curve is frozen from the pre-denoise frame.",
                    fixes=["grain", "colour noise"], flags=["--graxpert-denoise"],
                    facts=["Leaves the 2-24 px 'hills' (murk) standing.",
                           "GPU 22 s vs CPU 335 s, bit-identical.",
                           "Nebula class 0.40 -> 0.80 (owner 2026-12-03: \"the linear denoise, which is what it was "
                           "designed to do, fixes the anomaly\"): the model is trained on linear data; left to the "
                           "stretched-frame pass, the noise became 2 px balls (popcorn). Big-frame coverage is "
                           "anchored back to the 0.40 noise (line_bend._noise_to_fit).",
                           "Model: PINNED in Pipelines (Pinned dropdown), default the HIGHEST installed (3.0.2; owner "
                           "2026-12-03), not GraXpert's network-dependent 'latest'."]),
    "n2n": dict(title="Deep Sky Neural Denoiser DSND", cat="dev", where="after the finish · stretched data (owner 2026-12-04)",
                file="tools/n2n (infer.py, sky_blend.py, final_blend.py)",
                does="Deep Sky Neural Denoiser: our own neural network, acting as a filter "
                "on the linear frame. Trained by the Noise2Noise method on 3,542 of our "
                "own subs (20 targets: 16 train, 4 held out). --dsnd-whole applies it to "
                "the whole frame as brightness texture only (production's tone, level "
                "and colour); --dsnd-sky-only to the black sky only.",
                fixes=[],
                flags=["--dsnd-final"],
                facts=["Method: Noise2Noise, Lehtinen et al., ICML 2018 (arXiv:1803.04189).",
                       "Network: U-Net (Ronneberger et al. 2015) with residual output "
                       "(DnCNN, Zhang et al. 2017). See tools/n2n/CITATION.md.",
                       "OFF in production. Owner 11-24: nicer, but eats saturated colour",
                       "and softens nebula when applied everywhere. 11-25: sky-only",
                       "rejected (patchy); whole-image brightness-only is the route.",
                       "Squares (tile grid, 448 px): GroupNorm per tile -> fixed 11-25,",
                       "the frame is normalised as one image (infer.py, shared stats).",
                       "Bigger waves: blend now takes each octave from DSND only where",
                       "it is quieter than production (final_blend.py, 11-25).",
                       "Never one whole-frame GPU pass: it blue-screened (0x133).",
                       "See docs/RESUME_2026-11-24_n2n.md."]),
    "stretch": dict(title="Colour smooth + stretch", cat="stretch", where="chain [2-3/6]",
                    file="pipeline/presets/protected_stretch.py", does="Pre-stretch chroma smoothing, "
                    "then the shadow-protected stretch (curve from the pre-denoise frame).",
                    fixes=["colour noise blotches", "worms (lift noise)", "washed-out look"],
                    flags=["--chroma-sigma", "--target", "--lp-sigmas", "--luma-bm3d",
                           "--colour-preserve", "--sky-neutral"],
                    facts=["Autostretch amplifies chroma noise ~8559x: smooth colour BEFORE.",
                           "--sky-neutral: neutral sky in the linear data (off by default)."]),
    "starnet": dict(title="StarNet split", cat="split", where="chain [4/6]",
                    file="pipeline/presets/galaxy_protected_b.ssf", does="Splits the stretched "
                    "frame into starless + stars, so each is finished on its own.",
                    fixes=["stars bloating during the finish", "leftover stars / colour murk in crowded fields"],
                    flags=["--skip-starnet", "--starnet-upscale"],
                    facts=["Clusters skip it: 98% of a cluster's light stays starless (M 10).",
                           "ADAPTIVE upscale (2026-12-07, starnet_rule.py): Siril 'starnet -upscale' doubles the image "
                           "first (documented for very tight stars; ours are 2.3-3.0 px FWHM at 1x). auto = on at >= 500 "
                           "bright stars per Mpx on the linear frame: NGC 6960 (698) leftover stars 4 -> 1/Mpx, NGC 6871 "
                           "(606) 8 -> 0, NGC 6960 sky murk 0.60 -> 0.53; below 500 it is off (NGC 7000, IC 434: colour "
                           "in star holes got worse). on / off = manual."]),
    "handback": dict(title="StarNet hand-back", cat="split", where="chain [4b]",
                     file="pipeline/presets/split_recover.py", does="Gives the galaxy's extended "
                     "light that StarNet took back to the starless layer.",
                     fixes=["red ring at a galaxy core"], flags=["--recover-split", "--recover-keep-star-halos"],
                     facts=["M 31: 28% of star-layer light near the nucleus was bulge.",
                            "Halos centred on a star stay in the star layer (2026-11-26): the "
                            "hand-back had moved a bright star's halo into the starless as a "
                            "round blob. 3 halos kept on M 31; the hand-back is otherwise unchanged."]),
    "tone": dict(title="Tone solve", cat="tone", where="finish (uniform_noise)",
                 file="pipeline/presets/uniform_noise.py", does="Solves black point + midtone so "
                 "the sky lands on the sky target and the subject sits a set lift above it. BIG-FRAME "
                 "NEBULAE (emission-line light above its noise over >= 15% of the frame, measured after the "
                 "star split) get sky up to 0.10 and lift up to +0.47 instead of 0.05 / +0.30, scaled by depth: "
                 "none at 10 clear frames, full from 300, log-linear between (anchors: NGC 7000 at 25 'a bit "
                 "too much' at full, NGC 6871 at 655 good).",
                 fixes=["sky too bright / too dark", "faint subject", "crushed sky floor",
                        "stretched noise on faint targets"],
                 flags=["--tone-black", "--tone-midtone", "--sky-target", "--subject-target",
                        "--min-snr", "--max-mottle", "--max-hump", "--disk-core", "--wide-nebula-tone"],
                 facts=["Owner 2026-12-01, NGC 6871 sweep of sky 0.05-0.14: \"I'm willing to sacrifice some sky "
                        "darkness if it means nebula get to shine\" / \"0.11 seems like the limit before noise "
                        "creeps in. Maybe do 0.1 ... You could do it for all big frame nebula\". Coverage: M 8 33%, "
                        "NGC 7000 31%, NGC 6871 22%, the Veil 20% (bright tone); M 27 1%, NGC 281 2% (class tone).",
                        "Refuses below subject SNR --min-snr (keeps the fixed curve).",
                        "--max-mottle stops the solve where 32-128 px sky blotches start.",
                        "--max-hump (experiment 2026-12-03, off) stops it where the 1-2.5 px popcorn humps pass a "
                        "height; the stage trace found the solve is where popcorn grows (x1.5-2.3 on the worst 8)."]),
    "blowout": dict(title="Core HDR", cat="tone", where="finish (uniform_noise)",
                    file="pipeline/presets/uniform_noise.py core_hdr / highlight_expand",
                    does="Soft shoulder for bright cores + local detail, highlight ceiling.",
                    fixes=["blown / washed cores", "overexposed nebula core"],
                    flags=["--core-hdr", "--core-hdr-knee", "--core-hdr-peak",
                           "--core-hdr-detail", "--core-hdr-auto", "--highlight-ceiling", "--highlight-gain"],
                    facts=["Washed cores were triple compression, not clipping.",
                           "M 42: knee 0.45, peak 0.82, detail 2.5 (owner's pick)."]),
    "balance": dict(title="Noise balance", cat="noise", where="finish (uniform_noise)",
                    file="pipeline/presets/uniform_noise.py", does="Brings every region's fine "
                    "noise to one target by blending toward a blur pyramid.",
                    fixes=["uneven noise across the frame", "grain"],
                    flags=["--target-noise", "--pyramid", "--smooth-sigma", "--target-scale"],
                    facts=["The blur pyramid itself can make 'hills' (murk).",
                           "Target 0.016 (was 0.00833, MURK.md 11)."]),
    "midband": dict(title="Mid-band noise reduction", cat="noise", where="finish (uniform_noise)",
                    file="pipeline/presets/mid_scale.py attenuate_mid", does="Asks the 4-60 px "
                    "band in the SKY for the same cut the fine band got.",
                    fixes=["murk / mottle 4-64 px", "blotchy sky"],
                    flags=["--mid-scale", "--mid-band-lo", "--mid-band-smooth"],
                    facts=["Fine-only finishers leave murk: 4-64 px rose to 53-64% of sky variance."]),
    "saturation": dict(title="Saturation", cat="colour", where="finish (uniform_noise)",
                       file="pipeline/presets/uniform_noise.py", does="Lab chroma boost, weighted by "
                       "the subject's height above the sky (not the sky's chroma noise).",
                       fixes=["dull / muted colour", "uneven saturation across a disk"],
                       flags=["--saturation", "--sat-weight", "--sat-map", "--sat-rolloff", "--sat-space", "--sat-linear-boost"],
                       facts=["--sat-weight subject: whole disk alike (M 31 edges were -25%)."]),
    "carpet": dict(title="Star-layer carpet", cat="split", where="finish (uniform_noise)",
                   file="pipeline/presets/uniform_noise.py", does="Attenuates StarNet's faint "
                   "'carpet' in the star layer, plus its mid band.",
                   fixes=["mottle carried by the star layer"], flags=["--star-carpet", "--carpet-no-dip"],
                   facts=["M 17: the star layer held 71-89% of the final 8-64 px mottle."]),
    "starcolour": dict(title="Star colour limit", cat="colour", where="finish",
                       file="pipeline/presets/star_chroma.py", does="Caps the bright stars' median "
                       "wing chroma, inside stars only.",
                       fixes=["crunchy over-saturated stars", "star colour fringes"],
                       flags=["--star-chroma-max"],
                       facts=["Overdone stars = saturated wings round white cores (6.5 on JPEG)."]),
    # PLANNED (owner 2026-11-26, docs/pipeline_suggestions.md): shown in the book so
    # the intended split is visible; being built as review folders, the chain does not run them.
    "star_shape": dict(title="Star shape", cat="split", where="row 19a", planned=True,
                       file="in review (background build)", does="Fit each star's profile (Gaussian/Moffat), "
                       "report FWHM and roundness, shrink the wings by a measured amount.",
                       fixes=["bloated stars"], flags=[], facts=["Ours are ~2x the amateur references' star size."]),
    "star_cores": dict(title="Saturated star cores", cat="split", where="row 19c", planned=True,
                       file="in review (background build)", does="Rebuild a saturated star core's colour "
                       "from its unsaturated wings (white cores).", fixes=["white star cores"], flags=["--star-core-colour"], facts=[]),
    "star_gaia": dict(title="Star colour from Gaia", cat="colour", where="after Bin 2x2 · the finished 1x picture",
                      file="pipeline/star_gaia.py (runs experiments/m31_colour/gaia_star_colour.py)",
                      does="Each small catalogued star takes its own Gaia DR3 colour (its spectrum as the eye sees it), "
                      "placed by the plate solve, on the finished 1x picture; big stars keep the render's pixels, "
                      "fainter stars go neutral, the brightest cores meet the star-colour cap.",
                      fixes=["wrong star colours", "over-saturated stars (the filter's colour, not the star's)"],
                      flags=["--star-gaia", "--star-gaia-cmax"],
                      facts=["Owner 2026-12-10 (ASIP 3 feedback): \"the stars are not GAIA color normalized\".",
                             "The script every dual-band and cluster milestone used; Siril's offline Gaia DR3 catalogue.",
                             "M 8: finished star wing colour 20.6 -> 1.97 (milestone 2.54)."]),
    "star_limit": dict(title="Star layer colour limit", cat="split", where="row 22", planned=True,
                       file="in review (background build)", does="The over-saturated-wing limit moved onto the "
                       "star layer, before the screen, so nebula or galaxy colour round a star is never touched.",
                       fixes=["crunchy over-saturated stars", "coloured halo round a white star core"],
                       flags=["--star-colour-layer", "--star-wing-cap"], facts=[
                           "--star-wing-cap M (candidate 12-07, off): a star wing's saturation capped at its own core's + M. "
                           "M 33's blue star: StarNet's wing 0.07/0.16/0.95 round a 0.84/0.88/1.00 core (a chromatic halo); "
                           "at 0.15 the ring's chroma 31.5 -> 20.1 (16.8 with haze relief 1.0; album 25.2), median star colour kept."]),
    "star_halos": dict(title="Star halos / spikes", cat="split", where="rows 19d, 20", planned=True,
                       file="in review (background build)", does="Tame halos and blooming round the brightest "
                       "stars; remove spikes or streaks only where they are found (adding spikes is parked).",
                       fixes=["star halos"], flags=[], facts=[]),
    "stretch_prep": dict(title="Stretch prep", cat="colour", where="rows 33-34", planned=True,
                         file="in review (background build)", does="Conditions the LINEAR frame for the per-channel "
                         "stretch: deep-sky colour made neutral outside the subject's zone, colour cleaned at every "
                         "4-64 px scale, the channels' sky levels equal; brightness untouched. Goal: after the stretch, "
                         "no more deep-sky colour blotches than a brightness-only stretch would give.",
                         fixes=["colour blotches in the deep sky", "colourful noise after the stretch"],
                         flags=["--pre-stretch-condition", "--sky-neutral", "--sky-neutral-zone", "--sky-cast-lat"], facts=[
                             "M 33: today's step leaves 5-12x more 4-64 px deep-sky colour than a brightness-only stretch."]),
    "sat_prep": dict(title="Saturation prep", cat="colour", where="plan v2 · row 34", planned=True,
                     file="pipeline/presets/uniform_noise.py (--chroma-smooth, --chroma-value)", does="Prepares the "
                     "starless layer for saturation: colour blotches evened out by a filter guided by the picture's own "
                     "brightness, then colour noise shrunk BY VALUE (each pixel's own chroma against the frame's colour "
                     "noise); both the same everywhere, no regions, so saturation multiplies real colour only.",
                     fixes=["saturation amplifies colour noise", "leopard spots (owner 12-12)"],
                     flags=["--chroma-smooth", "--chroma-value"], facts=["M 33: saturation raises the sky's colour noise +83% today."]),
    "haze_relief": dict(title="Haze relief", cat="noise", where="dust lane", planned=True,
                        file="pipeline/presets/haze_relief.py (--haze-relief, candidate, off)", does="Owner 2026-12-04: haze -- stars that refuse to drop off -- lands in the "
                        "dust layer as well-formed round dots (StarNet always takes a halo for nebula). A circularity "
                        "heat map over the starless finds them; each is shrunk while the sky colour round it is kept, "
                        "so the relief leaves no defect. One rule on every pixel, no regions.",
                        fixes=["haze (stars that refuse to drop off)"], flags=["--haze-relief"],
                        facts=["Haze score (12-04): power-mean (p=4) star fall-off radius; confirmed median 7.5 px, "
                               "M 31 16.7, M 33 13.7, IC 4605 13.4, NGC 6946 13.1.",
                               "Built 12-07 as a hand-back (owner: M 33's blue star 'has some weird halo', wing chroma 31.5 vs "
                               "the 6.5 limit): per bright star, rings x 12 sectors of the starless minus a far-ring plane, the "
                               "2nd-lowest sector = round haze; moved screen-exact into the star layer, where the star colour, "
                               "limit and curve own it. Kept M 33's pink knot 25 px away (0.004 moved)."]),
    "noise_one": dict(title="Multi-band noise balance", cat="noise", where="rows 15-16",
                      planned=True, file="in review (background build)",
                      does="Noise balance and mid-band (murk) as ONE pass: one smooth noise target per octave "
                      "(fine and 4-64 px), measured from the photo's own noise, no hard mask edges. Replaces the "
                      "two steps below it (owner: mid-band seems to create noise boundaries).",
                      fixes=["mottle / murk", "noise boundaries"], flags=["--one-step-balance"], facts=[]),
    "star_dr": dict(title="Star dynamic range", cat="split", where="row 39", planned=True,
                    file="pipeline/presets/uniform_noise.py (--star-dr; nebulae: --star-balance)", does="One curve on "
                    "the whole star layer, by each pixel's own brightness (no masks); colour ratios kept. Galaxies: "
                    "faint stars lifted, bright ones compressed. Nebulae (plan): the curve TUNED PER PHOTO so a typical "
                    "star sits at half the nebula's bright level -- dims faint wings and faint stars to points when the "
                    "stars outshine the nebula, lifts faint stars when they sit below it.",
                    fixes=["faint stars invisible", "bright stars blown", "stars too bright", "stars take away from the nebula"],
                    flags=["--star-dr", "--star-balance", "--star-floor"],
                    facts=["Star floor (owner's album review 2026-11-29, anchor points): the 100 brightest stars at "
                           "least L 66 above their background; every nebula flagged 'stars +' measured < 63, every "
                           "fine/great one >= 65. Lifted by one curve only when short.",
                           "Owner 2026-11-28 (the Veil): \"having the nebula probably more visible than the stars is "
                           "better\"; \"Dynamic range just needs to be tuned so it follows this rule\". A flat gain "
                           "gave \"polka dots\". APOD nebulae: a typical star 0.15-0.33 of the nebula; ours 0.5-1.9."]),
    "starless_sharpen": dict(title="Starless sharpen", cat="finish", where="plan v2 · owner's idea", planned=True,
                             file="pipeline/presets/uniform_noise.py (--starless-sharpen)", does="The starless layer "
                             "sharpened whole, 2-8 px, in the split (stars are separate, so no halos): the nebula's "
                             "fine detail kept crisp after the whole-frame denoise.", fixes=["soft nebulosity"],
                             flags=["--starless-sharpen"], facts=[]),
    "disk_lift_split": dict(title="Starless disk lift", cat="split", where="row 24", planned=True,
                            file="in review (background build)", does="The disk lift moved into the split, on the "
                            "dust layer (no star mask needed), and extended to small galaxies by catalogue zone. It "
                            "replaces the end-of-pipeline disk lift (removed from the book by the owner, 2026-11-27); "
                            "until this is approved, M 31's render still applies that one (--lum-map).",
                            fixes=["faint galaxy disk"], flags=["--zone-lift", "--zone-lift-inner", "--zone-lift-cap"], facts=[]),
    "dual_band": dict(title="Dual-band bias", cat="colour", where="LP only, after the Stack", planned=True,
                      file="pipeline/line_bend.py (--line-bend)", does="THREE OUTPUTS (owner 2026-12-10): A (auto, the "
                      "lightly conditioned straight result), HC (hydrogen) and OC (oxygen). HC / OC are LINEAR channels: "
                      "the light split into its two filter windows the way dual-band users unmix colour-camera data, each "
                      "extracted from the LINEAR LP stack with the filter x sensor curves (Seestar LP x IMX585 for the S30 "
                      "Pro), background-flattened and star-rejected by the node itself, then written as <label>_HC.fits / "
                      "<label>_OC.fits only when a downstream pipe asks. A pipe from a tap can feed Filter conditioner's "
                      "Ha / OIII mode and Filter combine's ratio mixer (HOO, SHO or exact); the combine's result continues "
                      "the chain. A stays LINEAR on its pipe and may only enter Tone solve's declared linear socket, which "
                      "converts it through the Stretch node's recorded curve and then its own tone curve. PLACEMENT "
                      "FOLLOWS THE GRAPH: a Dual-band bias fed by the Stack reads the LINEAR LP stack and runs `linear`; "
                      "one after StarNet keeps today's `starnet` (v25) placement. An explicit --dualband-placement wins. "
                      "linear: read the LINEAR LP stack, do the node's own stretch / star rejection / line extraction, "
                      "write the HC+OC taps and carry A back to linear through the Stretch curve with v25's own gains, so "
                      "Tone solve lands where the Stretch placement does. starnet: the v25 change on the finished "
                      "starless just before the stars (the tuner's point). "
                      "Each line's colour is moved a little toward its hue (hydrogen its true red, OIII cyan) and raised "
                      "by its gain, brightness kept. ADAPTIVE (owner: \"The node just has to adapt\"): the weaker line is "
                      "raised until the balance matches the owner's tuner anchors (data/dualband_anchors.json, "
                      "tools/dualband_tuner.py); already-colourful photos and bright subjects bend less. Broadband (IRCUT) "
                      "photos pass through untouched.",
                      fixes=["nebulae all red (dual-band filter)", "OIII hidden under the hydrogen",
                             "one fixed colour mix for every dual-band photo"],
                      flags=["--line-bend", "--dualband-placement", "--taps"],
                      facts=["Owner 2026-11-30: \"take each emission line before stretching, slightly bend the color "
                             "a bit, then reform\" / \"Emphasis on slightly bend\" / \"hydrogen should be a more pink "
                             "and OIII should be more cyan\". Approved on NGC 7000, then on all 15 LP targets.",
                             "Owner 2026-12-01: \"if a photo is too OIII it raises the hydrogen, and if Hydrogen is "
                             "too high it raises OIII\"; \"Otherwise things just get dimmer\"; then \"boosts each channel until both "
                             "are vibrant and contesting each other. If one is overdone it makes the image look dull\". "
                             "v7 balanced the lines' LUMINANCE and gave the Veil OIII x2.0: \"too blue dominant to my eye\" / "
                             "\"You can probably measure\"; on a Veil sweep: \"1.25 looks well contested\". v8 measures the "
                             "result in OKLab and stops there: OIII NGC 6604 / M 20 / M 16 x2.0, NGC 7000 x1.77, "
                             "IC 1318B x1.64, M 17 x1.60, IC 1848 x1.58, the Veil x1.25, NGC 281 x1.14; hydrogen "
                             "NGC 246 x1.68, NGC 7380 x1.24.",
                             "Two components, not three: through a dual-band filter white light enters by the same "
                             "two windows, so a continuum term made the split singular (noise exploded).",
                             "Owner overrides: M 27 at half again (\"M27 tone down more\"). M 42 and IC 434 get "
                             "a quarter by the brightness rule.",
                             "Staged: wired into the chain after the 2026-11-30 re-render, then the 15 LP targets "
                             "re-rendered from their masters.",
                             "Owner 2026-12-10: \"Dual-band bias has three outputs, (A) auto, (HC) hydrogen, (OC) oxygen "
                             "where in the ASIP experimental pipeline we just connect Auto to the tone solve\"; the taps "
                             "are for dual-band users who want to do more with the channels. HC / OC are linear; the pipe "
                             "carries the socket name as its label."]),
    "recombine": dict(title="Screen stars back", cat="finish", where="finish",
                      file="pipeline/presets/uniform_noise.py", does="out = 1-(1-starless)*(1-stars),"
                      " then the sky level shift.", fixes=[], flags=["--star-blur", "--star-scale"],
                      facts=[]),
    "minimal": dict(title="Minimal finish", cat="finish", where="chain [5-6/6]",
                    file="pipeline/presets/minimal_finish.py", does="One tone curve + soft stars + "
                    "one level shift + gentle smoothing (clusters).",
                    fixes=["noise on star fields", "over-processed clusters"],
                    flags=["--tone-black", "--tone-midtone", "--sky-target", "--saturation",
                           "--smooth", "--smooth-sigma", "--mid-scale"],
                    facts=["The uniform balance fought clusters (CLUSTER_PLAN 3)."]),
    "final_denoise": dict(title="Final AI denoise", cat="noise", where="chain [8/10]",
                          file="pipeline/presets/final_denoise.py", does="GraXpert denoise on the "
                          "FINISHED frame: ONE pass (0.6; M 31 0.9). With the linear denoise before the "
                          "stretch it is the second and last denoise of every photo. LEVELLED (owner 2026-12-01): "
                          "the pass runs once at 0.95 and is blended (0.30-0.95) from the class strength only as far "
                          "as needed to land the sky noise in the band 0.6-1.2 (tools/noise_level.py, measured the "
                          "way 17 reference photographs measure: median 0.60, noisiest 1.10). Above 1.2 it denoises "
                          "more, below 0.6 it gives detail back. Then the stars come back from before it; in a "
                          "crowded field (over 10% of the frame) only the clearly visible ones.",
                          fixes=["sky ripple", "colour undulation"],
                          flags=["--final-denoise", "--popcorn-switch"],
                          facts=["M 31: ripple halved, colour undulation 0.27 -> 0.07.",
                                 "Popcorn (2026-12-03): pushed to 0.95 by the leveller it turns plain grain into 2 px "
                                 "balls (Pac-Man ballness 1.0 -> 2.2; fixed 0.6 -> 0.97). --popcorn-switch (experiment, "
                                 "off) swaps it for multiscale NR when the star-free ballness grows past a factor.",
                                 "The GraXpert model is PINNED in Pipelines (Pinned dropdown, data/node_settings.json): "
                                 "latest (3.0.2, sharpens as it denoises) or 2.0.0 (smooths only).",
                                 "Before the finisher it costs dust lanes.",
                                 "Owner 2026-12-01: \"We should only have denoise twice. Any noise that is still in "
                                 "the image is the fault of one of the denoisers or the stretch parts.\" The second "
                                 "final pass (0.5, 2026-11-29) is gone: it took the 1 px grain and left the 1-3 px "
                                 "clumps standing, the \"crunch\" (NGC 6823 clumps/grain 0.99 -> 2.33)."]),
    "mscale_nr": dict(title="Multiscale noise reduction", cat="noise", where="chain [12]",
                      file="pipeline/presets/multiscale_nr.py", does="Each octave band (2-32 px brightness, "
                      "1-128 px colour) shrunk by its own SNR, the same rule at every pixel; the last step, "
                      "every class.", fixes=["murk / mottle (sky hills 2-64 px)", "colour noise / chroma blotches",
                                             "sky not black (colour wander)"],
                      flags=["--mscale-nr"],
                      facts=["Owner 2026-11-29 (album review): noise flagged on every photo.",
                             "Album JPEGs: M 42 sky 4-32 px texture halved, stars kept; M 63 colour wander "
                             "0.73 -> 0.24.",
                             "Broad brightness bands are left to the sky fit: shrinking them thinned M 63's halo.",
                             "Nebula class 2026-12-03: replaces the AI pass after the stretch (--final-denoise 0); "
                             "with linear GraXpert 0.80, equal brightness: Pac-Man ballness 2.20 -> 0.62, NGC 6823 "
                             "2.42 -> 0.88.",
                             "DEPTH RULE (owner 2026-12-03, --mscale-depth 10,25): full strength up to subject SNR 10, "
                             "none from 25. It measures noise over the darker half, which in a frame-filling deep "
                             "nebula is nebula: M 42's core detail 0.54 -> 0.21 with it, 0.57 without; IC 434 looks "
                             "good without it (owner). Thin popcorn stacks (SNR ~4-10) keep it."]),
    "disk_lift": dict(title="Disk lift", cat="tone", where="chain [9/10]",
                      file="pipeline/presets/disk_lift.py", does="Luminance lift by brightness map; "
                      "stars and companions held.", fixes=["flat / dim galaxy disk"],
                      flags=["--lum-map", "--lift-under-stars"],
                      facts=["Lifts only the dust under the stars (2026-11-26): the finisher's own "
                             "star layer is taken off, the dust lifted, the same stars screened back. "
                             "Lifting the finished frame had put a grey glow round bright stars "
                             "(-41%), disk brightness kept. Still after the final AI denoise."]),
    "sharpen": dict(title="Sharpen", cat="finish", where="chain [10/10]",
                    file="pipeline/presets/sharpen_final.py", does="Luminance sharpen, galaxy only, "
                    "stars held.", fixes=["soft detail", "out-of-focus feel"],
                    flags=["--sharpen", "--sharpen-sigma"], facts=[]),
    "output": dict(title="Render JPEG", cat="output", where="condition",
                   file="<id>full_protected.jpg", does="The finished render.", fixes=[],
                   flags=[], facts=[]),
    "crop": dict(title="Border crop", cat="output", where="ship (with the plan)",
                 file="tools/registration_record.native_crop; pipelines._crop_shipped -> data/crops.json",
                 does="Plan: crops the poorly covered border at the TELESCOPE'S OWN frame shape (9:16 for "
                 "the Seestar), at most 45% of the poorly covered edge left in, never a sliver; recorded so the "
                 "photo can say it is cropped. Today: no crop.",
                 fixes=["alt-az corner damage", "ragged borders"], flags=[],
                 facts=["Owner 2026-11-28: \"crop using the same aspect ratio that the native image came in as "
                        "and you are allowed about maybe 30% of the bad edge\". Dry run on 99 photos: 13 cropped, "
                        "keeping 64-90%; the rest need none.",
                        "Earlier rule (coverage only, any shape): 10 cropped, 3 flagged.",
                        "NGC 246 (2026-11-26): up to 20 deg of field rotation; the left/right "
                        "240 px strips are under 60% covered and carry the coloured edge glow "
                        "from background extraction on. The crop keeps 75% and removes it."]),
    "signature": dict(title="Signature", cat="output", where="ship (with the plan)", planned=True,
                      file="pipeline/signature.py; the marks in signature/marks/",
                      does="The owner's English and Japanese signatures, an L in the bottom-left corner "
                      "(Japanese up the edge, English along the bottom), white at 54%, 4% of the short "
                      "side. Put on the shipped photo only (album, downloads, public site); the render, "
                      "stage images and sky dome stay clean.", fixes=[], flags=[],
                      facts=["Owner 2026-11-28: \"put it in the bottom left of every image we condition\"; "
                             "\"L shape in the lower corner, set the text to white\"."]),
    # owner 2026-12-10 building blocks (Galaxy fork first): "Every one of them should exist in the left when you do (+ Node)"
    "filter_split": dict(title='Filter split', cat='stack', where='after Sub organization, before Register',
                 file='pipeline/filter_split.py (inside the Stack run: pipelines.stack)',
                 does="Splits the organised subs by filter into lanes. The IRCUT lane goes on to Register (onto the IRCUT pin) and its Stack; the LP lane goes to its own Stack. Each lane's Stack picks its subs by its --stack-filter setting (auto = the lane's filter); every sub is registered once, onto one grid. The galaxy's base is its nominal filter, IRCUT; a galaxy with one filter staged stacks exactly as today; fewer than 30 subs in the other lane wait for more nights.",
                 fixes=[], flags=[], facts=[], planned=False),
    "filter_conditioner": dict(title='Filter conditioner', cat='stack', where='after the supplementary Stack, before Filter combine',
                 file='pipeline/filter_conditioner.py (runs at the head of Background extraction, before Filter combine)',
                 does="Conditions the SECONDARY filter's stack before Filter combine mixes it into the base. "
                      "LP into a galaxy -> HC: continuum-subtracted H-alpha (R_LP - k*R_IRCUT, k fitted on the bright "
                      "continuum and cross-checked on star wings as in lp_common), knot-sized 1-16 px; a knot is kept "
                      "only where BOTH half stacks agree (> 3.5 sigma each) and the full stack (> 6 sigma), never on a "
                      "star. IRCUT into a nebula -> F: the broadband continuum (true star colour, reflection, dust), "
                      "colour-calibrated with Siril's offline SPCC (UV/IR Block) or a Gaia DR3 star-colour fit, "
                      "background-flattened, level-matched to the LP base and weighted only by IRCUT coverage. "
                      "Ha/OIII/SII mono -> HC/OC/SC: background-flattened and normalised to the base (synthetic only). "
                      "Writes <stem>_cond_<TYPE>.fits + a .json sidecar with every fitted number; reuses it by signature.",
                 fixes=[], flags=[], planned=False, facts=[
                     "M 31 (12-08 registered LP masters): k 0.17819, star-wing 0.14623, half-A/B 0.182876/0.178274; "
                     "2 bright knots kept of 3,121 candidates (both-halves rule), split-half 0.658; Gaia error unchanged, "
                     "0/80 stars changed, gate PASS.",
                     "IC 1287 (12-08 per-filter masters): offline SPCC UV/IR Block on IMX585; k R/G/B "
                     "1.184079/1.206988/1.162197; coverage 1.0; the mixer default 0.05 is the strongest weight with "
                     "gate PASS, Gaia 0.906x LP-only and emission 1.042x."]),
    "filter_combine": dict(title='Filter combine', cat='stack', where='after the stack',
                 file='pipeline/filter_combine.py (runs at the head of Background extraction)',
                 does="The ratio mixer: reads Filter conditioner's layers (<stem>_cond_HC|F|OC|SC.fits) and adds each "
                      "to R, G, B by --fc-mix, times strength, on the base master. Galaxy default: HC -> R x1, B x0.2 "
                      "(today's look exactly). Nebula default: F at the weight measured by the 12-10 sensors. Presets "
                      "SHO (SC->R, HC->G, OC->B) and HOO (HC->R, OC->G/B x0.5), plus exact 'TYPE:r,g,b' values. Writes "
                      "<master>_combined.fits + a .json report; Background extraction runs on it. Settings: mode "
                      "auto/off, strength 0.5-2.0 (auto 1.0), mix auto/galaxy/nebula/SHO/HOO/exact."
                      " With Continuum subtraction (or Galaxy light correction) on, its continuous H-alpha layer replaces the conditioner's knot layer and is blended pointwise: the layer's own large-scale level removed, max(layer - 3 n, 0) with n the local noise from the two LP halves' difference, times the halves' agreement -- faint knots show faintly, noise and one-half light fade, nothing is boosted.",
                 fixes=[], flags=[], planned=False, facts=[
                     "Owner 2026-12-10: the combiner is the ratio step -- \"combines the channels in just ratios that "
                     "you can set\"; the H-alpha detector moved to Filter conditioner.",
                     "Galaxy mix is exactly R + HC, B + 0.2 HC (the 12-09 result); the synthetic test checks the "
                     "arithmetic pixel for pixel.",
                     "Nebula default 0.05: on IC 1287 it passes the fixed-display gate, improves Gaia error to 0.906x "
                     "LP-only and keeps emission contrast at 1.042x; larger weights fail chroma/ripple/noise."]),
    # owner 2026-12-11: "continuum subtraction (add a node for it), galaxy light correction (if we can add it as a node)"
    "continuum_subtraction": dict(title='Continuum subtraction (CS)', cat='stack',
                 where='after the supplementary Stack, before Filter combine',
                 file='pipeline/continuum_subtraction.py (runs inside Filter combine, at the head of Background extraction)',
                 does="Continuum subtraction: removes the starlight and galaxy light from the LP stack's red so only H-alpha is left. 1) one grid: the LP supplement is measured against the IRCUT base (ORB + RANSAC) and the node refuses beyond 0.3 deg / 1.5 px; 2) sub-pixel alignment: the LP stacks are shifted by the median star-centroid offset (any offset leaves every star a +/- dipole); 3) matched star sharpness: the sharper stack is blurred to the softer one's star width; 4) the continuum ratio k = LP_R / IRCUT_R from aperture photometry of up to 900 unsaturated stars (stars have no H-alpha), one k per LP half; 5) Ha = (LP_R - k IRCUT_R) / (1 - k), the converged PHANGS iteration; 6) star replacement: each star whose own LP/IRCUT ratio is within 25% of k (continuum, not a knot) has its footprint in the layer replaced by its surroundings -- two nights' star shapes differ, so even a perfect flux cancel leaves bright cores; saturated cores fade to zero. Writes <stem>_cs_HC.fits + _a/_b halves + the star photometry + a .json of every number.",
                 fixes=[], flags=[], planned=False, facts=['Owner 2026-12-11: "improve the ASIP pipeline to do continuum subtraction (add a node for it)".', 'Practice (docs/PLAN_lp_integration.md): subtract on aligned, PSF-matched data, k from star photometry, iterate the continuum (PHANGS-MUSE), then add the whole layer -- never thresholded knots.', '12-11 M 31 test (LP warped onto the base): k 0.1754 from 683 stars; 3,544 stars replaced (9% of the frame), 260 left as line sources; stars it never saw ringed > 1 sigma 0.6% (random spots 0.1%).', "12-11: M 31's base was 27 deg off its LP supplement (stacker reference bug); the grid check refuses that case."]),
    "galaxy_light_correction": dict(title='Galaxy light correction (GLC)', cat='stack',
                 where='after Continuum subtraction, before Filter combine',
                 file='pipeline/galaxy_light_correction.py (runs inside Filter combine, after Continuum subtraction)',
                 does="Galaxy light correction: galaxy light is not starlight -- an old population's red light is dominated by M giants whose TiO bands dim the broadband red but not the narrow 656 nm window, so one star-k leaves it as false H-alpha. Two-component continuum: stars at k_star, the smooth (starless, 15-px grey opening) light at k_gal fitted on its brightest 3% (a bulge, a companion); k(x) = k_star + (k_gal - k_star) x the smooth light's share of each pixel. k_gal must lie in [k_star, 1.5 k_star] or the plain CS layer is used. Writes <stem>_glc_HC.fits + halves.",
                 fixes=[], flags=[], planned=False, facts=['Owner 2026-12-11: "galaxy light correction (if we can add it as a node)".', '12-11 M 31 test: k_gal 0.1905 vs k_star 0.1754; M 32 false red 7.5% -> 0.1% of its continuum, nucleus 10% -> 0.2%. Star colour does not predict it (k vs ln(G/B): slope -0.011).']),
    "deconv": dict(title='Deconvolution', cat='linear', where='linear, before the AI denoise',
                 file='Siril makepsf + rl',
                 does="Sharpens the arms, dust lanes and core while the data is still linear, with the star PSF measured in this frame (Richardson-Lucy), before the AI denoise. Adaptive: iterations from the stack's SNR, stopped where the split-half test shows structure only one half has. Manual: iterations, PSF from the frame / Gaussian.",
                 fixes=[], flags=[], facts=[], planned=True),
    "colour_bias": dict(title='Colour bias', cat='colour', where='galaxy lane, before the tone',
                 file='planned',
                 does="Keeps the galaxy's own colour through the stretch: the colour the LINEAR master holds (yellow core, blue disk, red knots) is measured and the finished frame is brought back to that ratio. Sister of the nebula Dual-band bias node. Adaptive: measured per target. Manual: strength.",
                 fixes=[], flags=[], facts=[], planned=True),
    "ship": dict(title="Ship to album", cat="output", where="ship",
                 file="pipeline/pipelines.py ship", does="Copies the render into photos/ as "
                 "<Name>_<date>_conditioned.jpg.", fixes=[], flags=[], facts=[]),
}

# ── the recipe book's vocabulary: the owner's words for a defect -> the stages that
# handle it. One list, so "murk" lights up every stage that touches murk.
# ── what flows in a pipe (owner 2026-12-10: "you can say what the data type is in a pipe ... (F) for fit files (J) for jpeg
# (HC) for hydrogen channel (OC) for oxygen channel (M) mask ... (S) star only or (D) dust only ... (R) removal channel").
# Each node's recommended input and output: the type letters, then linear (still safe) or nonlinear (stretched). The
# editor draws the type in a circle on every pipe and the glossary lists both; M and R are not produced by any node yet.
# owner 2026-12-11: "Make sure the ASIP pipeline node pipes properly have (P) for the tail end of the pipeline and then (J)
# for the very last step" -- the picture is handed between the last steps as a lossless PNG and Output writes the one JPEG.
PIPE_TYPES = {"F": "FITS frames", "P": "PNG, the lossless finished picture between the last steps", "J": "JPEG",
              "HC": "hydrogen channel", "OC": "oxygen channel",
              "SC": "sulfur channel", "M": "mask",
              "S": "stars only", "D": "dust only, the starless layer", "R": "what a node removed"}
_LIN, _NL = "F linear", "F nonlinear"
PIPE_IO = {
    "subs": ("", "F linear subs"), "discard": ("F linear subs", "F linear subs"), "frame_sky": ("F linear subs", "F linear subs"),
    "register": ("F linear subs", "F linear subs"), "filter_split": ("F linear subs", "F linear subs per filter lane"),
    "stack": ("F linear subs", "F linear master"),
    "filter_conditioner": ("F linear base + F linear supplement", "HC / F / OC / SC linear (the mode's channel)"),
    "continuum_subtraction": ("F linear base + F linear LP supplement", "HC linear (continuum-subtracted H-alpha)"),
    "galaxy_light_correction": ("HC linear + F linear base", "HC linear (colour-corrected continuum)"),
    "filter_combine": ("F linear base + F linear conditioner layer", _LIN), "bgext": (_LIN, _LIN), "deconv": (_LIN, _LIN),
    "pcc": (_LIN, _LIN), "sky_colour": (_LIN, _LIN), "denoise": (_LIN, _LIN), "stretch_prep": (_LIN, _LIN),
    "stretch": (_LIN, _NL), "starnet": (_NL, "S nonlinear + D nonlinear"),
    **{k: ("S nonlinear", "S nonlinear") for k in ("carpet", "star_limit", "star_dr", "star_shape", "star_cores",
                                                   "star_halos")},
    "dual_band": ("D nonlinear (or the linear LP stack)", "F nonlinear + HC + OC"),
    "tone": ("D nonlinear main + F linear converted (declared socket)", "D nonlinear"),
    **{k: ("D nonlinear", "D nonlinear") for k in ("handback", "colour_bias", "blowout", "haze_relief",
                                                   "sat_prep", "saturation", "starless_sharpen", "disk_lift_split")},
    "recombine": ("S nonlinear + D nonlinear", _NL),
    **{k: (_NL, _NL) for k in ("minimal", "starcolour", "balance", "midband", "noise_one", "mscale_nr", "final_denoise",
                               "sharpen", "disk_lift")},
    **{k: ("P nonlinear", "P nonlinear") for k in ("n2n", "star_gaia")},   # they read and write the picture itself
    "output": ("P nonlinear", "J"), "crop": ("J", "J"), "signature": ("J", "J"), "ship": ("J", "the album"),
}


FIXES = {
    "subs": [],
    "discard": ["clouds / trees / bad frames", "satellite / plane trails"],
    "frame_sky": ["gradients / light pollution / haze", "edge glow bands / coloured sky edges"],
    "register": ["framing jumps between renders"],
    "stack": ["dark dashes / bands from stacking"],
    "bgext": ["gradients / light pollution / haze", "faint galaxy disk / outer arms lost",
              "black lines / quilt (row-band remover read coverage noise steps as sky; fixed 2026-12-01)"],
    "pcc": ["colour cast / wrong overall colour"],
    "sky_colour": ["colour cast / wrong overall colour", "edge glow bands / coloured sky edges"],
    "denoise": ["grain (fine noise)", "colour noise / chroma blotches"],
    "n2n": ["murk / mottle (sky hills 2-64 px)", "grain (fine noise)",
            "squares / tile grid in a denoised render"],
    "stretch": ["colour noise / chroma blotches", "worms / lift noise"],
    "starnet": ["bloated stars"],
    "handback": ["red ring at a galaxy core"],
    "dual_band": ["nebulae all red (dual-band / LP filter)", "OIII hidden under the hydrogen"],
    "tone": ["crushed / too-dark sky floor", "sky too bright", "faint subject (not enough lift)",
             "stretched noise on faint targets"],
    "blowout": ["blown / washed-out cores"],
    "balance": ["uneven noise across the frame", "grain (fine noise)"],
    "midband": ["murk / mottle (sky hills 2-64 px)"],
    "saturation": ["dull / muted colour"],
    "carpet": ["murk / mottle (sky hills 2-64 px)"],
    "starcolour": ["over-saturated / crunchy stars, colour fringes"],
    "recombine": ["bloated stars"],
    "minimal": ["grain (fine noise)"],
    "final_denoise": ["murk / mottle (sky hills 2-64 px)", "colour noise / chroma blotches"],
    "disk_lift": ["faint subject (not enough lift)"],
    "sharpen": ["soft / out-of-focus detail"],
    "output": [],
    "crop": ["alt-az corner / border damage", "edge glow bands / coloured sky edges"],
    "signature": [],
    "ship": [],
    "filter_split": [],
    "filter_combine": [],
    "continuum_subtraction": ["red rings / red discs on stars (LP stars not cancelled)", "nebula knots missing in a galaxy"],
    "galaxy_light_correction": ["false red on a galaxy core or companion (M 32, nucleus)"],
    "deconv": [],
    "colour_bias": [],
}
for _k, _v in FIXES.items():
    NODES[_k]["fixes"] = _v

# ── the graph per family: [node, col, row] and links [from, to, label] ──────
# Four bands, read like Blender frames, each one row left to right: stack, linear +
# stretch, split + finish, output. The main line of a band sits on its row; a branch
# (2x stack's side input, dev, per-target, the star layer) sits one row under the
# node it leaves from, so every link runs right or down, never back across a band.
# Band 3 is two lanes (owner 2026-11-26: "stars on the top and dust on the bottom"):
# StarNet splits the frame between them, the STAR lane (R3) and the DUST lane (R3 + 1,
# the starless layer through the finisher), and they meet where the stars are
# screened back. Star colour comes after that: the code limits it on the finished frame.
R1, R2, R3 = 0, 1.4, 3.8                   # band rows (a branch = band row + 1; the gap
R4 = R3 + 3.4                              # below a branch row carries the band-to-band link)
R4M = R3 + 1.4                             # minimal finisher: one lane
PRE = [["subs", 0, R1], ["discard", 1, R1], ["frame_sky", 2, R1], ["register", 3, R1],
       ["stack", 4, R1],
       ["bgext", 0, R2], ["pcc", 1, R2], ["sky_colour", 2, R2], ["denoise", 3, R2],
       ["n2n", 3, R2 + 1], ["stretch", 4, R2]]
PRE_LINKS = [["subs", "discard"], ["discard", "frame_sky"], ["frame_sky", "register"],
             ["register", "stack"], ["stack", "bgext"],
             ["bgext", "pcc"], ["pcc", "sky_colour"],
             ["sky_colour", "denoise"], ["sky_colour", "n2n", "dev"], ["denoise", "stretch"],
             ["n2n", "stretch", "dev"]]
STAR, DUST = R3, R3 + 1
UNIFORM = [["starnet", 0, STAR],
           ["carpet", 1, STAR], ["star_shape", 2, STAR], ["star_cores", 3, STAR],
           ["star_limit", 5, STAR], ["star_halos", 6, STAR],
           ["dual_band", 1, DUST], ["tone", 2, DUST], ["blowout", 3, DUST], ["noise_one", 4, DUST],
           ["saturation", 5, DUST], ["disk_lift_split", 6, DUST], ["handback", 1, DUST + 1],
           ["balance", 3.5, DUST + 1], ["midband", 4.5, DUST + 1],
           ["recombine", 7, R3 + 0.5], ["starcolour", 8, R3 + 0.5],
           # owner 2026-11-27: "We can get rid of the end of the pipeline disk lift node":
           # the disk lift belongs in the split (disk_lift_split, planned)
           ["final_denoise", 0, R4], ["sharpen", 1, R4],
           ["star_gaia", 3, R4], ["output", 4, R4], ["crop", 5, R4], ["ship", 6, R4]]
UNIFORM_LINKS = [["stretch", "starnet"],
                 ["starnet", "carpet", "stars"], ["carpet", "recombine", "stars"],
                 ["starnet", "dual_band", "dust"], ["dual_band", "tone", "LP only"],
                 ["starnet", "handback", "per-target"], ["handback", "tone", "per-target"],
                 ["tone", "blowout"], ["blowout", "balance"], ["balance", "midband"],
                 ["midband", "saturation"], ["saturation", "recombine", "dust"],
                 # the planned split (dashed): stars and dust each get their own work
                 ["carpet", "star_shape", "planned"], ["star_shape", "star_cores", "planned"],
                 ["star_cores", "star_limit", "planned"],
                 ["star_limit", "star_halos", "planned"], ["star_halos", "recombine", "planned"],
                 ["saturation", "starless_sharpen", "planned"], ["starless_sharpen", "recombine", "planned"],
                 ["blowout", "noise_one", "planned"], ["noise_one", "saturation", "planned"],
                 ["recombine", "starcolour"], ["starcolour", "final_denoise"],
                 ["final_denoise", "sharpen"],
                 ["sharpen", "star_gaia"], ["star_gaia", "output"], ["output", "crop"], ["crop", "ship"]]
MINIMAL = [["starnet", 0, R3], ["minimal", 1, R3], ["starcolour", 2, R3],
           ["star_gaia", 1, R4M], ["output", 2, R4M], ["crop", 3, R4M], ["ship", 4, R4M]]
# frames: [title, col0, row0, col1, row1] (inclusive node cells), drawn behind the nodes
FRAMES_UNIFORM = [["1 · Stack  (pipelines.stack, supersample.py)", 0, R1, 5, R1],
                  ["2 · Linear + stretch  (run_galaxy_protected 1-3)", 0, R2, 4, R2 + 1],
                  ["3 · Split: stars (top) and dust (bottom), then together  "
                   "(StarNet, uniform_noise.py)", 0, R3, 8, DUST + 1],
                  ["4 · After the finish, back to 1x, output", 0, R4, 5, R4]]
FRAMES_MINIMAL = [FRAMES_UNIFORM[0], FRAMES_UNIFORM[1],
                  ["3 · Finish  (minimal_finish.py)", 0, R3, 2, R3],
                  ["4 · Back to 1x + output", 0, R4M, 3, R4M]]
MINIMAL_LINKS = [["stretch", "starnet"], ["starnet", "minimal", "whole frame"],
                 ["minimal", "starcolour"], ["starcolour", "star_gaia"], ["star_gaia", "output"], ["output", "crop"], ["crop", "ship"]]


# The PLAN (owner 2026-11-27: "stage up the pipeline how our plan is"): every agreed change
# on together, as pipelines.PLAN_ARGS renders it (tools/render_plan.py). Production is
# unchanged until the owner approves; the book shows this view by default, "Today" beside it.
# owner 2026-12-04: "any nodes that are just off in all three sections of adaptive sky, just remove": frame sky
# (the plan's stack removes each frame's own sky) and drizzle 2x (measured no benefit 12-01) are gone from the plan
PLAN_PRE = [["subs", 0, R1], ["discard", 1, R1], ["register", 2, R1], ["stack", 3, R1],
            ["bgext", 0, R2], ["pcc", 1, R2], ["sky_colour", 2, R2], ["denoise", 3, R2],
            ["stretch_prep", 4, R2], ["stretch", 5, R2]]
PLAN_PRE_LINKS = [["subs", "discard"], ["discard", "register"],
                  ["register", "stack"], ["stack", "bgext"],
                  ["bgext", "pcc"], ["pcc", "sky_colour"], ["sky_colour", "denoise"],
                  ["denoise", "stretch_prep"], ["stretch_prep", "stretch"]]
# star cores dropped from the plan (owner 2026-11-27: "I can't tell the difference with my eyes")
# star colour from Gaia dropped (owner 2026-11-28: "we get whatever color star we see")
# the owner's arrangement (2026-11-28, from his screen, aligned): the star lane runs straight into
# "screen stars back"; the dust lane wraps: tone, core HDR, then down to the one noise step and the
# saturation prep, right to saturation, up through the disk lift into the screen
PLAN_UNIFORM = [["starnet", 0, STAR], ["carpet", 1, STAR], ["star_limit", 2, STAR], ["star_dr", 3, STAR],
                ["recombine", 4.5, STAR],
                ["dual_band", 1, DUST], ["tone", 2, DUST], ["blowout", 3, DUST], ["starless_sharpen", 4.5, DUST],
                ["handback", 1, DUST + 1], ["haze_relief", 2, DUST + 1], ["sat_prep", 3, DUST + 1],
                ["saturation", 4.5, DUST + 1],
                ["final_denoise", 0, R4], ["sharpen", 1, R4], ["mscale_nr", 2, R4], ["n2n", 3, R4], ["star_gaia", 5, R4], ["output", 6, R4], ["crop", 7, R4], ["signature", 8, R4], ["ship", 9, R4]]
PLAN_UNIFORM_LINKS = [["stretch", "starnet"],
                      ["starnet", "carpet", "stars"], ["carpet", "star_limit"], ["star_limit", "star_dr"],
                      ["star_dr", "recombine", "stars"],
                      # owner 2026-12-04: one input per node unless it is a combiner -- the hand-back (at the split)
                      # and the dual-band step (in the finisher) are optional steps on the Dust layer, run in turn
                      ["starnet", "handback", "dust"], ["handback", "dual_band", "per-target"],
                      ["dual_band", "tone", "LP only"], ["tone", "blowout"], ["blowout", "haze_relief"],
                      ["haze_relief", "sat_prep"], ["sat_prep", "saturation"], ["saturation", "starless_sharpen"],
                      ["starless_sharpen", "recombine", "dust"], ["recombine", "final_denoise"],
                      ["final_denoise", "sharpen"], ["sharpen", "mscale_nr"], ["mscale_nr", "n2n", "dev"], ["n2n", "star_gaia"], ["star_gaia", "output"], ["output", "crop"], ["crop", "signature"],
                      ["signature", "ship"]]
PLAN_FRAMES_UNIFORM = [["1 · Stack  (pipelines.stack)", 0, R1, 3, R1],
                       ["2 · Linear, conditioned, stretched  (run_galaxy_protected 1-3)", 0, R2, 5, R2 + 1],
                       ["3 · Split: stars (top) and dust (bottom), each prepared, then together", 0, R3, 5, DUST + 1],
                       ["4 · After the finish, back to 1x, output, signed", 0, R4, 9, R4]]
PLAN_FRAMES_MINIMAL = [PLAN_FRAMES_UNIFORM[0], PLAN_FRAMES_UNIFORM[1],
                       ["3 · Finish  (minimal_finish.py, then the final AI denoise)", 0, R3, 3, R3],
                       ["4 · Back to 1x + output, signed", 0, R4M, 5, R4M]]
PLAN_MINIMAL_LINKS = [["stretch", "starnet"], ["starnet", "minimal", "whole frame"],
                      ["minimal", "starcolour"], ["starcolour", "final_denoise"], ["final_denoise", "n2n", "dev"],
                      ["n2n", "star_gaia"], ["star_gaia", "output"], ["output", "crop"], ["crop", "signature"],
                      ["signature", "ship"]]
PLAN_MINIMAL = [["starnet", 0, R3], ["minimal", 1, R3], ["starcolour", 2, R3], ["final_denoise", 3, R3], ["n2n", 4, R3],
                ["star_gaia", 1, R4M], ["output", 2, R4M], ["crop", 3, R4M], ["signature", 4, R4M],
                ["ship", 5, R4M]]


def _no_planned(nid: str) -> str:
    """Owner 2026-12-10: "Get rid of the idea of planned nodes" -- a node is ON (it is in a pipeline) or OFF."""
    try:
        d = json.loads((ROOT / "data" / "user_pipelines.json").read_text(encoding="utf-8"))
        used = {n["id"].split("@")[0] for v in d.values() for n in ((v or {}).get("graph") or {}).get("nodes", [])}
    except (OSError, ValueError):
        used = set()
    return "on" if nid in used else "off"

def plan_status(nid: str, fam: str, eff: dict, per_flags: set[str], plan_flags: set[str]) -> str:
    if nid == "signature":
        return "new" if any((ROOT / "signature" / "marks").glob("*.png")) else "planned"
    if nid == "frame_sky":
        return "off"           # the plan's stack removes each frame's own sky and cloud glow
    if nid == "haze_relief":
        return _no_planned(nid)       # owner 2026-12-04: to build in the old noise-balance slot (shown, not run)
    if nid == "dual_band":
        return _no_planned(nid)       # staged (owner 2026-12-01: "Stage it for later"): built, approved, not wired yet
    if nid == "supersample" and not getattr(P, "SUPERSAMPLE", True):
        return "off"           # 2026-12-01: drizzle measured no benefit (see the node's facts)
    if nid in ("crop", "register", "supersample", "discard", "stack"):
        return "new"           # the native-shape crop at ship; the median plate-solved reference on restack
    if nid == "bgext" and getattr(P, "PLAN_BGEXT", "") == "skyfit":
        return "new"           # the plan's DBE: sky-only fit (pipeline/sky_background.py), no AI model, no zone
    """A step's state in the plan: a new step is "new" when its flag is in the plan
    (built, rendered by tools/render_plan.py), "planned" while it is not built, "blocked"
    when it waits on something (Gaia: the offline star catalogue, row 6)."""
    n = NODES[nid]
    if n.get("planned"):
        if set(n["flags"]) & plan_flags:
            return "new"
        return "off" if plan_flags else _no_planned(nid)    # the plan is defined and does not run it
    return status(nid, fam, eff, per_flags)


def status(nid: str, fam: str, eff: dict, per_target_flags: set[str]) -> str:
    """on / off / per-target / pending / wip / planned, from the family's effective knobs."""
    on = {
        "frame_sky": fam in P.FRAME_SKY_CLASSES,
        "sky_colour": float(eff.get("--sky-colour") or 0) > 0,
        "denoise": float(eff.get("--graxpert-denoise") or 0) > 0,
        "starnet": not eff.get("--skip-starnet"),
        "handback": bool(eff.get("--recover-split")),
        "blowout": float(eff.get("--core-hdr") or 0) > 0 or bool(eff.get("--core-hdr-auto")),
        "midband": float(eff.get("--mid-scale") or 0) > 0,
        "carpet": float(eff.get("--star-carpet") or 1) < 1 or bool(eff.get("--carpet-no-dip")),
        "starcolour": float(eff.get("--star-chroma-max") or 0) > 0,
        "final_denoise": float(eff.get("--final-denoise") or 0) > 0,
        "disk_lift": bool(eff.get("--lum-map")),
        "sharpen": float(eff.get("--sharpen") or 0) > 0,
        "mscale_nr": float(eff.get("--mscale-nr") or 0) > 0,
        "star_gaia": bool(eff.get("--star-gaia")),
        "supersample": bool(getattr(P, "SUPERSAMPLE", True)),
    }
    if NODES[nid].get("planned"):
        return _no_planned(nid)       # being built as a review folder; the chain does not run it
    if nid == "n2n":           # on wherever the plan runs it (--dsnd-final, every class since 12-04); else WIP
        return "on" if float(eff.get("--dsnd-final") or 0) > 0 else "wip"
    if nid == "crop":
        return "off"           # production does not crop; the plan does (plan_status)
    if nid == "frame_sky" and not on["frame_sky"] and fam not in P.FRAME_SKY_CLASSES:
        return "per-target" if any(P.TARGETS[t].preset == fam for t in P.FRAME_SKY_TARGETS
                                   if t in P.TARGETS) else "off"
    if nid in on and not on[nid]:
        flags = set(NODES[nid]["flags"])
        return "per-target" if flags & per_target_flags else "off"
    return "on"


def build() -> dict:
    defaults = chain_defaults()
    fams = {}
    for fam, knobs in P.PROTECTED_PRESET_ARGS.items():
        preset = parse_args(list(knobs))
        eff = dict(defaults)
        eff.update(preset)
        members = sorted(t.obj_name for t in P.TARGETS.values() if t.preset == fam)
        member_ids = {t.obj_name: t.id for t in P.TARGETS.values() if t.preset == fam}
        per = {tid: parse_args(list(a)) for tid, a in P.PER_TARGET_ARGS.items()
               if tid in P.TARGETS and P.TARGETS[tid].preset == fam}
        per_flags = {f for d in per.values() for f in d}
        uniform = eff.get("--finish", "uniform") == "uniform"
        layout = PRE + (UNIFORM if uniform else MINIMAL)
        links = PRE_LINKS + (UNIFORM_LINKS if uniform else MINIMAL_LINKS)
        nodes = []
        for nid, col, row in layout:
            n = NODES[nid]
            params = []
            for f in n["flags"]:
                if f in preset:
                    params.append([f, preset[f], "family"])
                elif f in defaults:
                    params.append([f, defaults[f], "default"])
            overrides = [[P.TARGETS[tid].obj_name, f, v] for tid, d in sorted(per.items())
                         for f, v in d.items() if f in n["flags"]]
            facts = list(n["facts"])
            if nid == "stack":
                facts = [f"Classic below {P.CLASSIC_BELOW} frames, and always for "
                         f"{', '.join(sorted(P.CLASSIC_TARGETS))}; CFA drizzle otherwise.",
                         "Drizzle pixfrac by frame count: " + ", ".join(
                             f"{k}->{P.drizzle_pixfrac(k):.2f}" for k in (12, 30, 100, 300)),
                         "Rejection winsorized 3/3, normalisation addscale."] + facts
            if nid == "frame_sky":
                facts = facts + [f"Classes: {', '.join(sorted(P.FRAME_SKY_CLASSES))}; "
                                 f"targets: {', '.join(sorted(P.FRAME_SKY_TARGETS)) or '-'}"]
            nodes.append({"id": nid, "col": col, "row": row,
                          "status": status(nid, fam, eff, per_flags),
                          "params": params, "overrides": overrides, "facts": facts, "flags": list(n.get("flags") or []),
                          "takes": PIPE_IO.get(nid, ("", ""))[0], "gives": PIPE_IO.get(nid, ("", ""))[1],
                          **{k: n[k] for k in ("title", "cat", "where", "file", "does", "fixes")}})
        fams[fam] = {"members": members, "member_ids": member_ids, "count": len(members), "nodes": nodes,
                     "frames": FRAMES_UNIFORM if uniform else FRAMES_MINIMAL,
                     "links": [l if len(l) == 3 else l + [""] for l in links],
                     "knobs": list(knobs)}
        # the plan view: the same family with pipelines.PLAN_ARGS on top
        plan_list = list((getattr(P, "PLAN_ARGS", {}) or {}).get(fam, []))
        plan = parse_args(plan_list)
        effp = dict(eff)
        effp.update(plan)
        pnodes = []
        for nid, col, row in (PLAN_PRE + (PLAN_UNIFORM if uniform else PLAN_MINIMAL)):
            n = NODES[nid]
            params = []
            for f in n["flags"]:
                if f in plan:
                    params.append([f, plan[f], "plan"])
                elif f in preset:
                    params.append([f, preset[f], "family"])
                elif f in defaults:
                    params.append([f, defaults[f], "default"])
            overrides = [[P.TARGETS[tid].obj_name, f, v] for tid, d in sorted(per.items())
                         for f, v in d.items() if f in n["flags"]]
            pnodes.append({"id": nid, "col": col, "row": row,
                           "status": plan_status(nid, fam, effp, per_flags, set(plan)),
                           "params": params, "overrides": overrides, "facts": list(n["facts"]), "flags": list(n.get("flags") or []),
                           "takes": PIPE_IO.get(nid, ("", ""))[0], "gives": PIPE_IO.get(nid, ("", ""))[1],
                           **{k: n[k] for k in ("title", "cat", "where", "file", "does", "fixes")}})
        plinks = PLAN_PRE_LINKS + (PLAN_UNIFORM_LINKS if uniform else PLAN_MINIMAL_LINKS)
        fams[fam]["plan"] = {"nodes": pnodes, "frames": PLAN_FRAMES_UNIFORM if uniform else PLAN_FRAMES_MINIMAL,
                             "links": [l if len(l) == 3 else l + [""] for l in plinks],
                             "knobs": plan_list, "defined": bool(plan_list)}
        if getattr(P, "USE_PLAN", False):
            # owner 2026-11-29: "Make sure all the plan pipelines are replacing the today ones in
            # the app": production runs the plan (pipelines.USE_PLAN), so the plan IS today's
            # pipeline -- one view, its new steps simply "on"; the pre-plan graph is retired
            for n in pnodes:
                if n["status"] == "new":
                    n["status"] = "on"
            fams[fam].update(nodes=pnodes, frames=fams[fam]["plan"]["frames"], links=fams[fam]["plan"]["links"],
                             knobs=list(knobs) + plan_list)
            del fams[fam]["plan"]
    # owner 2026-12-10: every node a pipeline uses is in the + Node palette -- the ones no family of the album's own
    # pipeline places come along here
    placed = {n["id"] for f in fams.values() for n in f["nodes"]}
    try:
        used = {re.sub(r"_\d+$", "", n["id"].split("@")[0]) for p in json.loads((ROOT / "data" / "user_pipelines.json")
                .read_text(encoding="utf-8")).values() for n in ((p or {}).get("graph") or {}).get("nodes", [])}
    except (OSError, ValueError):
        used = set()
    palette_extra = [{"id": k, "status": "off", "params": [], "overrides": [], "facts": list(NODES[k]["facts"]),
                      "flags": list(NODES[k].get("flags") or []),
                      "takes": PIPE_IO.get(k, ("", ""))[0], "gives": PIPE_IO.get(k, ("", ""))[1],
                      **{x: NODES[k][x] for x in ("title", "cat", "where", "file", "does", "fixes")}}
                     for k in NODES if k in used and k not in placed]
    symptoms: dict[str, list[str]] = {}
    for nid, n in NODES.items():
        for s in n["fixes"]:
            symptoms.setdefault(s, []).append(n["title"])
    cat = flag_catalog()
    return {"generated": time.strftime("%Y-%m-%d %H:%M"), "source": "tools/pipeline_recipe.py",
            "families": fams, "palette_extra": palette_extra, "pipe_types": PIPE_TYPES, "symptoms": dict(sorted(symptoms.items())),
            "flag_catalog": dict(sorted(cat.items()))}


def flag_catalog() -> dict:
    """Owner 2026-12-04: "For each node, there has to be a dropdown of flags that users can set. Like settings." Every
    flag of the render driver (run_galaxy_protected.py's own argparse, read by building its parser, not by guessing):
    {flag: {"default", "choices", "kind" ("bool" | "number" | "text"), "help"}}."""
    import argparse
    import importlib.util
    seen = {}

    class _Got(Exception):
        pass

    def grab(self, *a, **k):
        seen["p"] = self
        raise _Got()
    old = argparse.ArgumentParser.parse_args
    argparse.ArgumentParser.parse_args = grab
    try:
        spec = importlib.util.spec_from_file_location("_rgp", ROOT / "pipeline" / "presets" / "run_galaxy_protected.py")
        mod = importlib.util.module_from_spec(spec)
        sys.path.insert(0, str(ROOT / "pipeline" / "presets"))
        spec.loader.exec_module(mod)
        try:
            mod.main()
        except _Got:
            pass
    except Exception as e:                                   # noqa: BLE001
        print(f"  flag catalogue not read ({type(e).__name__}: {e})")
    finally:
        argparse.ArgumentParser.parse_args = old
    out = {}
    for act in getattr(seen.get("p"), "_actions", []):
        for f in act.option_strings:
            if not f.startswith("--") or f in ("--help",):
                continue
            kind = "bool" if act.nargs == 0 else ("number" if act.type in (int, float) else "text")
            d = act.default
            out[f] = {"default": d if isinstance(d, (int, float, str, bool)) or d is None else str(d),
                      "choices": list(act.choices) if act.choices else None, "kind": kind,
                      "help": (act.help or "")[:240]}
    return dict(sorted(out.items()))


def main() -> int:
    rec = build()
    OUT.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    for fam, f in rec["families"].items():
        st = {}
        for n in f["nodes"]:
            st.setdefault(n["status"], []).append(n["id"])
        print(f"{fam:8s} {f['count']:3d} targets  " +
              "  ".join(f"{k}: {len(v)}" for k, v in st.items()))
    print(f"wrote {OUT.relative_to(ROOT)} ({len(rec['symptoms'])} symptoms indexed)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
