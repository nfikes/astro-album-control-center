#!/usr/bin/env python3
"""M31_RECIPE.md full pipeline driver — the pipeline that produced
m31_FINAL.jpg (which the user considers the reference).

Orchestrates:
  Stage 1  Siril stack + crop + mirror  (skipped if input already exists)
  Stage 2  GraXpert bg-extraction        (skipped if bgext exists)
  Stage 3  Siril: PCC + autostretch + StarNet + galaxy composite → step12
  Stage 4  Cosmic Clarity 'separate' denoise on step12 → step15
  Stage 5  Siril: StarNet split on step15 → step16_starless + step16_stars
  Stage 6  Cosmic Clarity 'luminance' denoise on step16_starless → step17
  Stage 7  Siril: black-canvas composite → final output

Total wall-clock: ~10-15 min (Cosmic Clarity is the slow part; StarNet ~30s each pass).
"""
from __future__ import annotations
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
PRESETS = ROOT / "pipeline" / "presets"
# Config-driven tool paths — set env vars to override on other machines.
# See config.py for defaults + full override docs.
import sys; sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))   # config, solve_missing
from config import COSMIC_CLARITY_DIR, COSMIC_CLARITY, SIRIL_CLI
CC_DIR = COSMIC_CLARITY_DIR
CC_INPUT = CC_DIR / "input"
CC_OUTPUT = CC_DIR / "output"


def run(cmd: list[str], timeout: int = 1800, cwd: Path | None = None) -> str:
    """Run a command, capture output, raise on failure."""
    t0 = time.time()
    print(f"  $ {' '.join(str(c) for c in cmd[:4])}...")
    # encoding pinned: cp1252 consoles crash decoding Siril's non-ASCII output
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd,
                       encoding="utf-8", errors="replace")
    dt = time.time() - t0
    print(f"    → rc={r.returncode}  ({dt:.1f}s)")
    if r.returncode != 0:
        print(r.stderr[-1000:])
        print(r.stdout[-1500:])
        raise RuntimeError(f"command failed rc={r.returncode}")
    return r.stdout


def run_siril(work: Path, script_path: Path, timeout: int = 1800) -> str:
    """Run a Siril script and return its stdout."""
    # Siril's CLI persists its CWD across sessions in config, so relative
    # paths passed to `-s` resolve against the STALE previous CWD. Force
    # absolute so this driver isn't dependent on session state.
    return run([SIRIL_CLI, "-d", str(work.resolve()),
                "-s", str(script_path.resolve())], timeout=timeout)


def render_script(template: Path, dest: Path, subs: dict) -> None:
    """Substitute {{KEY}} placeholders in a template and write dest."""
    txt = template.read_text(encoding="utf-8")
    for k, v in subs.items():
        txt = txt.replace(f"{{{{{k}}}}}", str(v))
    dest.write_text(txt, encoding="utf-8")


def run_cosmic_clarity(input_tif: Path, output_tif: Path, mode: str,
                        strength: float = 0.5, color_strength: float | None = None,
                        disable_gpu: bool = True) -> None:
    """Copy input into CC's input/, run the CLI, move result to output_tif.

    CC writes its output to CC_OUTPUT with a suffix. We rename to the
    requested output path.
    """
    # Clear any prior state
    CC_INPUT.mkdir(exist_ok=True)
    CC_OUTPUT.mkdir(exist_ok=True)
    for f in CC_INPUT.iterdir():
        if f.is_file(): f.unlink()
    for f in CC_OUTPUT.iterdir():
        if f.is_file(): f.unlink()
    # Copy input
    staged = CC_INPUT / input_tif.name
    shutil.copy(input_tif, staged)
    print(f"  cosmicclarity: staged {input_tif.name} ({staged.stat().st_size/1e6:.1f} MB), mode={mode}, strength={strength}")

    cmd = [
        str(COSMIC_CLARITY),
        "--denoise_strength", str(strength),
        "--denoise_mode", mode,
    ]
    if color_strength is not None:
        cmd.extend(["--color_denoise_strength", str(color_strength)])
    if disable_gpu:
        cmd.append("--disable_gpu")

    run(cmd, timeout=1800, cwd=CC_DIR)

    # Find CC's output — usually named {input_stem}_denoised.tif or similar
    outputs = list(CC_OUTPUT.iterdir())
    print(f"  cosmicclarity: {len(outputs)} outputs → {[p.name for p in outputs]}")
    if not outputs:
        raise RuntimeError("cosmic clarity produced no output")
    # Take the first .tif
    tifs = [p for p in outputs if p.suffix.lower() in (".tif", ".tiff")]
    if not tifs:
        raise RuntimeError(f"no tif in cosmic clarity output: {outputs}")
    result = tifs[0]
    shutil.copy(result, output_tif)
    print(f"  → wrote {output_tif}")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--label", default="m31full")
    p.add_argument("--work", type=Path,
                    default=ROOT / "siril" / "m31" / "work_full")
    p.add_argument("--out", type=Path,
                    default=ROOT / "siril" / "m31" / "output")
    p.add_argument("--input-fits", type=Path,
                    default=None,
                    help="GraXpert-bgext .fits input. Defaults to work/{label}_denoised.fits")
    p.add_argument("--ra", default="00:42:44")
    p.add_argument("--dec", default="+41:16:09")
    # Defaults picked from experiments/ M31 ablation (Jul 2026):
    # baseline `sep=0.5 col=0.85 lum=0.85` → combined 13.20
    # winner   `sep=0.10 col=0.10 lum=0.85` → combined 11.11 (−15.8%)
    #
    # Why softening BOTH sep-strength AND color-strength helps:
    #   • CC's "separate" mode is a CNN trained on natural images. Given
    #     a starless astro sky (near-uniform chroma, mostly noise), it
    #     hallucinates smooth transitions that it *thinks* should be
    #     there — showing up as low-freq "sea waves" (luma) and rainbow
    #     colour patches (chroma).
    #   • Reducing strength dilutes the CNN output with the (noisier
    #     but centred-on-neutral) raw input → less hallucination.
    #   • Response is thresholded above ~0.50; the knobs only bite at
    #     0.35 and below. All values 0.50/0.70/0.85 produce identical
    #     output — CC clamps internally.
    #   • Trade-off: within-tile MAD noise rises modestly (~30%) —
    #     visible as slightly grainier texture but on our metric
    #     dwarfed by the chroma reduction.
    p.add_argument("--cc-sep-strength", type=float, default=0.10)
    p.add_argument("--cc-sep-color-strength", type=float, default=0.10)
    # cc-lum default 0.0 = SKIP the AI luminance CNN. See --nlm-h below
    # for the classical replacement. Set --cc-lum-strength > 0.01 to
    # re-enable the AI (takes precedence over NLM).
    p.add_argument("--cc-lum-strength", type=float, default=0.0)
    # Classical Non-Local Means denoise on the starless (Stage 6
    # replacement for CC luminance). h controls luminance denoise
    # strength (higher = smoother). h=10 is the sweet spot from
    # ablation on M81. Set to 0 to skip denoise entirely.
    p.add_argument("--nlm-h",       type=float, default=10.0)
    p.add_argument("--nlm-h-color", type=float, default=10.0)
    # Protect bright pixels (galaxy cores, star cores) from NLM. NLM
    # finds similar-patches and averages them; on compact bright
    # structure the "similar patches" are the same core, so averaging
    # produces an unnatural glass-smooth core with no intrinsic
    # granularity. Skip denoise on the top-N% brightest pixels.
    # Default 95 = top 5% preserved. Set 100 to disable.
    p.add_argument("--nlm-protect-bright-pct", type=float, default=95.0)
    p.add_argument("--sky-chroma-sigma", type=float, default=16.0,
                   help="Lab a/b chroma blur on the starless before NLM (kills rainbow sky mottle; 0 = off)")
    p.add_argument("--linear-chroma", type=float, default=0.0,
                   help="stage 2a0: colour-only blur sigma on the LINEAR data, "
                        "before the stretch amplifies chroma noise 8559x "
                        "(0 = off). Luminance is preserved exactly.")
    p.add_argument("--linear-bm3d", type=float, default=1.0,
                   help="stage 2a: BM3D on the LINEAR data before stretch, as a "
                        "multiple of the auto-estimated noise sigma (0 = off)")
    # ── GHS path (PIPELINE_PLAN.md Phases 2+3) ──
    p.add_argument("--stretch", choices=["legacy", "ghs"], default="legacy",
                   help="ghs = linear color-cal + linear StarNet split + "
                        "background-protected GHS stretch (retires the MTF "
                        "chains, mask composite, asinh+Reinhard)")
    p.add_argument("--colorcal", choices=["spcc", "pcc"], default="spcc",
                   help="ghs path: linear color calibration command")
    p.add_argument("--ghs-d", type=float, default=0, help="GHS D (0 = auto)")
    p.add_argument("--ghs-b", type=float, default=0, help="GHS B (0 = auto)")
    p.add_argument("--ghs-sp", type=float, default=0, help="GHS SP (0 = auto)")
    p.add_argument("--ghs-lp", type=float, default=0, help="GHS LP (0 = auto)")
    p.add_argument("--ghs-hp", type=float, default=0, help="GHS HP (0 = auto)")
    p.add_argument("--star-d", type=float, default=0, help="stars modasinh D (0 = auto)")
    p.add_argument("--target-sky", type=float, default=0.085,
                   help="post-stretch sky display level (reference-matched: ~0.085)")
    p.add_argument("--target-obj", type=float, default=0.50,
                   help="post-stretch object (p99.5 blurred) display level")
    p.add_argument("--disk-d", type=float, default=1.5,
                   help="disk-lift GHS D — drives dust-lane contrast in the disk band")
    p.add_argument("--disk-b", type=float, default=2.0,
                   help="disk-lift GHS B — concentration of that contrast")
    p.add_argument("--reuse-linear", action="store_true",
                   help="skip linear BM3D + color-cal + StarNet when the lincal "
                        "starless/starmask already exist (fast tone iteration)")
    p.add_argument("--denoiser", choices=["nlm", "bm3d"], default="nlm",
                   help="starless luminance denoiser (bm3d = reference-grade classical, ~2-4 min)")
    p.add_argument("--bm3d-sigma", type=float, default=10.0,
                   help="BM3D noise sigma in 0-255 space (astro sky: 8-15)")
    # Stretch + highlight-compression knobs. Defaults are galaxy-tuned
    # (aggressive stretch to reveal dim halo, light Reinhard so galaxy
    # core keeps its punch). For nebulae with a bright core (Iris,
    # Trifid, Rosette), use --preset nebula which flips both to softer
    # values so the core doesn't blow out.
    p.add_argument("--midtone",       type=float, default=0.10,
                   help="autostretch midtone (0.10 galaxy, 0.20 nebula — larger = softer stretch)")
    p.add_argument("--reinhard-coef", type=float, default=0.20,
                   help="Reinhard highlight compression coefficient (0.20 galaxy, 0.30 nebula — larger = more compression)")
    # asinh pre-compression stretch. β=2 is moderate (galaxies), β=3
    # more aggressive (nebulae with bright HII cores). Applied BEFORE
    # Reinhard as the primary anti-saturation safeguard: bright cores
    # get pushed toward but never reach the ceiling, so no detail is
    # ever lost to clipping.
    p.add_argument("--asinh-stretch", type=float, default=2.0,
                   help="asinh -human stretch parameter (2.0 galaxy, 3.0 nebula)")
    # Stage-3c bright-layer power-law lift exponent. 0.5 = the original
    # sqrt. The sqrt is the primary source of flat washed-out cores:
    # it maps the bright end [0.4..1.0] into [0.63..1.0] BEFORE asinh
    # and Reinhard compress it twice more. Raising toward 1.0 keeps
    # more highlight gradation at the cost of a dimmer outer halo.
    p.add_argument("--lift-gamma", type=float, default=0.85,
                   help="bright-layer lift exponent (0.5 = legacy sqrt; 0.85 galaxy / 0.75 nebula per 2026-07-28 A/B — higher = less lift, more core detail)")
    # ── Natural-composite knobs (2026-07-28 rework, per design intent:
    # "sky too dark / stars are sharp circles / too saturated / mask
    # artifacts between galaxy and sky") ──
    p.add_argument("--satu", type=float, default=0.12,
                   help="saturation boost per layer (was hardcoded 0.30 — too much)")
    p.add_argument("--sky-low", type=float, default=0.02,
                   help="sky shadow-crush low point (was 0.30 — crushed sky to black; mtf CLIPS below this, keep tiny)")
    p.add_argument("--sky-mid", type=float, default=0.38,
                   help="sky shadow-crush midtone")
    p.add_argument("--layer-low", type=float, default=0.01,
                   help="layer-curve shadow clip (was 0.05 — zeroed sky medians, destabilizing Cosmic Clarity's per-channel stretch)")
    p.add_argument("--layer-mid", type=float, default=0.35,
                   help="layer-curve second midtone (was hardcoded 0.35; raise toward 0.5 for less global brightening)")
    p.add_argument("--lift-mask-blur", type=float, default=400,
                   help="continuous composite: extra blur on the lift mask — "
                       "widens the exponent transition so no ring can form")
    p.add_argument("--mask-blur", type=float, default=200,
                   help="galaxy mask feather gauss radius (was 130; wider = softer galaxy/sky transition)")
    p.add_argument("--star-gamma", type=float, default=1.3,
                   help="star layer exponent (was 2.0 = squared → sharp circles; 1.0 = untouched PSF)")
    p.add_argument("--star-min-area", type=int, default=4,
                   help="despeckle: min star blob size in px (0 = disable stage 5b)")
    p.add_argument("--star-floor", type=float, default=0.02,
                   help="noise floor subtracted from the first StarNet star mask "
                        "before screening (keeps halos, kills the noise carpet)")
    p.add_argument("--preset", choices=["galaxy", "nebula"], default=None,
                   help="apply preset defaults for target class (overrides individual knobs)")
    # Early-stage NL-Bayes denoise on the LINEAR bg-extracted FITS,
    # before autostretch amplifies noise into speckling. Runs inside
    # galaxy_full_stage2.ssf. mod=1.0 nominal. Set to 0 to skip.
    p.add_argument("--denoise-mod", type=float, default=1.0,
                   help="NL-Bayes denoise modulation on linear FITS (Stage 2b). 0 = skip.")
    # Chroma-blur (Stage 8) — kills per-pixel RGB speckle by blurring
    # only the a/b channels of Lab space. Sigma=8 tuned by eye on
    # M31/M81 previews; smaller = more speckle, larger = colour bleed
    # from stars into surrounding sky. Set to 0 to disable.
    p.add_argument("--chroma-blur-sigma", type=float, default=8.0)
    p.add_argument("--final-bm3d-sigma", type=float, default=6.0,
                   help="stage 8a: BM3D on the final tone-mapped image (0-255 sigma; 0 = off)")
    p.add_argument("--sky-neutralize", type=float, default=0.7,
                   help="stage 9: pull sky chroma toward gray (0 = off, 1 = full)")
    p.add_argument("--sky-neutralize-y", type=float, default=0.30,
                   help="stage 9: luminance below which neutralization applies")
    p.add_argument("--sky-darken", type=float, default=0.85,
                   help="stage 8: sky-level luminance scale (1 = off)")
    p.add_argument("--vibrance", type=float, default=0.35,
                   help="stage 8: bright-weighted saturation boost (sky unaffected)")
    p.add_argument("--bin", type=int, default=1, choices=[1, 2],
                   help="stage 8: 2 = ship at half resolution (SNR x2); 16-bit TIF stays full-res")
    p.add_argument("--chroma-scale", type=float, default=1.0,
                   help="stage 8: uniform Lab a/b scale (match reference color intensity)")
    p.add_argument("--composite", choices=["layered", "continuous"], default="layered",
                   help="continuous = spatially-varying lift exponent instead of "
                        "blending two differently-processed layers (removes the "
                        "coloured ring around galaxy bodies)")
    p.add_argument("--finish", choices=["polish", "pro"], default="polish",
                   help="pro = pro_finish.py (scale-aware noise policy, background "
                        "flatten, chroma de-ringing, star despeckle)")
    p.add_argument("--pro-sky-y", type=float, default=0.18)
    p.add_argument("--pro-grain-sky", type=float, default=0.30)
    p.add_argument("--pro-grain-disk", type=float, default=1.0)
    p.add_argument("--pro-starless-bm3d", type=float, default=10.0)
    p.add_argument("--pro-star-suppress", type=float, default=1.7)
    p.add_argument("--pro-bp", type=float, default=0.005)
    p.add_argument("--pro-scale", type=float, default=0.95)
    p.add_argument("--dump-stages", action="store_true",
                   help="save every in-memory intermediate (extra ~250 MB of "
                        "FITS in the work dir) and every pro_finish sub-step, "
                        "so experiments/dump_stages.py can render the whole "
                        "chain stage by stage")
    args = p.parse_args()

    # Preset expands to opinionated defaults so `--preset nebula`
    # single-flag gives the whole nebula tuning without having to
    # remember every knob.
    if args.preset == "nebula":
        # Nebula preset (retuned 2026-07-28 overexposure A/B on M16):
        #   softer stretch (higher midtone) so the HII core arrives lower
        #   slightly milder lift than galaxy (0.75) — nebula cores carry
        #     their detail in a narrower band
        #   asinh stays 2.0 — the old 3.0 + Reinhard 0.50 combo crushed
        #     the whole bright end into a ~0.02-wide flat band (the
        #     "washed-out core" complaint); one moderate rolloff suffices
        if args.midtone == 0.10:       args.midtone = 0.20
        if args.reinhard_coef == 0.20: args.reinhard_coef = 0.30
        if args.lift_gamma == 0.85:    args.lift_gamma = 0.75
    elif args.preset == "galaxy":
        # Galaxy defaults already set; noop unless caller had
        # overridden midtone/reinhard.
        pass

    work = args.work
    out = args.out
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    # Absolute paths — Siril's CWD is session-persistent, so relative
    # paths in the rendered .ssf scripts blow up when siril-cli is
    # invoked from anywhere but the previous run's work dir.
    subs = {"WORK": work.resolve(), "OUT": out.resolve(),
            "LABEL": args.label,
            "TARGET_RA": args.ra, "TARGET_DEC": args.dec,
            "MIDTONE": args.midtone,
            "REINHARD_COEF": args.reinhard_coef,
            "ASINH_STRETCH": args.asinh_stretch,
            "LIFT_GAMMA": args.lift_gamma,
            "SATU": args.satu,
            "SKY_LOW": args.sky_low,
            "SKY_MID": args.sky_mid,
            "LAYER_LOW": args.layer_low,
            "LAYER_MID": args.layer_mid,
            "MASK_BLUR": args.mask_blur,
            "LIFT_MASK_BLUR": args.lift_mask_blur,
            "STAR_GAMMA": args.star_gamma,
            "STAR_FLOOR": args.star_floor,
            "DENOISE_MOD": args.denoise_mod}

    # --dump-stages inserts extra `save`s at points the pipeline would
    # otherwise pass through in memory, so every stage can be inspected
    # (experiments/dump_stages.py renders them). Off by default: each
    # dump is another ~82 MB FITS in the work dir.
    for key, fname in (("DUMP_NLBAYES", "dbg_nlbayes"),
                       ("DUMP_PCC", "dbg_pcc"),
                       ("DUMP_AUTOSTRETCH", "dbg_autostretch")):
        subs[key] = (f"save {args.label}_{fname}" if args.dump_stages
                     else f"# {key} off")
    print(f"stretch: midtone={args.midtone}  asinh={args.asinh_stretch}  reinhard={args.reinhard_coef}  lift_gamma={args.lift_gamma}"
          + (f"  (preset={args.preset})" if args.preset else ""))

    # Ensure the input file exists as {label}_denoised.fits in work dir.
    # We accept either an explicit --input-fits or fall back to whatever
    # a prior pipeline run left behind.
    denoised_target = work / f"{args.label}_denoised.fits"
    if args.input_fits:
        if denoised_target != args.input_fits.resolve():
            shutil.copy(args.input_fits, denoised_target)
            print(f"copied input → {denoised_target}")
    if not denoised_target.exists():
        # Try to find a graxpert bgext with a different label
        candidates = list(work.glob("*_bgext.fits")) + list(work.glob("*_denoised.fits"))
        if candidates:
            print(f"using existing {candidates[0].name}")
            shutil.copy(candidates[0], denoised_target)
        else:
            raise SystemExit(f"no input FITS found. Provide --input-fits, or place a *_bgext.fits in {work}")
    print(f"input: {denoised_target}  ({denoised_target.stat().st_size/1e6:.1f} MB)")

    total_t0 = time.time()

    # ── Stage 2a ── LINEAR BM3D, before any stretch. The noise audit
    # showed autostretch amplifies sky noise ~220x vs ~40x signal —
    # noise removed here is ~5x cheaper than removing it after. Runs on
    # the GraXpert output; original kept as *_prelinear.fits.
    # ── Stage 2a0 ── Colour-only smoothing on LINEAR data. The autostretch
    # amplifies pixel-scale chroma noise 8,559x (vs 520x for luminance),
    # because at a sky level of 0.003 a tiny absolute R/G/B disagreement is
    # an enormous relative one. Smoothing colour here costs 11x less than
    # any downstream chroma filter and leaves luminance untouched, which is
    # what lets satu / nlm-h-color / sky-chroma-sigma / chroma-median /
    # chroma-guided / global-chroma / sky-desat ALL be dialled right down.
    if args.linear_chroma > 0 and not args.reuse_linear:
        print(f"\n[stage 2a0] linear chroma smooth (sigma={args.linear_chroma})")
        run([sys.executable, str(PRESETS / "linear_chroma.py"),
             str(denoised_target), "--sigma", str(args.linear_chroma)],
            timeout=900)

    if args.linear_bm3d > 0 and not args.reuse_linear:
        print(f"\n[stage 2a] linear BM3D pre-stretch denoise (strength={args.linear_bm3d})")
        run([sys.executable, str(PRESETS / "linear_denoise.py"),
             str(denoised_target), "--strength", str(args.linear_bm3d),
             "--mask"],
            timeout=1800)

    # ════ GHS PATH (PIPELINE_PLAN.md Phases 2+3) ════
    if args.stretch == "ghs":
        import json as _json

        # Stage 2a: linear color calibration (crash-tolerant — Siril
        # 1.4.4 segfaults in aperture photometry on some drizzled
        # linear masters), then the linear StarNet split.
        have_linear = ((work / f"starless_{args.label}_lincal.fits").exists()
                       and (work / f"starmask_{args.label}_lincal.fits").exists())
        if args.reuse_linear and have_linear:
            print("\n[ghs 2a] SKIPPED — reusing existing linear starless/starmask")
        else:
            print(f"\n[ghs 2a] linear {args.colorcal} + StarNet split (linear mode)")
            subs["COLORCAL"] = args.colorcal
            render_script(PRESETS / "galaxy_ghs_stage2a.ssf", work / "g2a.ssf", subs)
            try:
                run_siril(work, work / "g2a.ssf", timeout=1800)
            except RuntimeError as e:
                print(f"  WARNING: color calibration crashed ({e}); continuing "
                      f"with uncalibrated color")
                shutil.copy(work / f"{args.label}_denoised.fits",
                            work / f"{args.label}_lincal.fits")
            render_script(PRESETS / "galaxy_ghs_stage2a2.ssf", work / "g2a2.ssf", subs)
            run_siril(work, work / "g2a2.ssf", timeout=1800)
        for req in (f"starless_{args.label}_lincal.fits",
                    f"starmask_{args.label}_lincal.fits"):
            if not (work / req).exists():
                raise SystemExit(f"ghs stage 2a didn't produce {req}")

        # Measure stretch parameters from the linear starless
        print("\n[ghs 2b] measuring stretch parameters")
        params_out = subprocess.run(
            [sys.executable, str(PRESETS / "ghs_params.py"),
             str(work), args.label,
             "--d", str(args.ghs_d), "--b", str(args.ghs_b),
             "--sp", str(args.ghs_sp), "--lp", str(args.ghs_lp),
             "--hp", str(args.ghs_hp)],
            capture_output=True, text=True, encoding="utf-8", errors="replace")
        if params_out.returncode != 0:
            print(params_out.stderr)
            raise SystemExit("ghs_params.py failed")
        gp = _json.loads(params_out.stdout)
        print(f"  GHS: D={gp['d']} B={gp['b']} SP={gp['sp']} LP={gp['lp']} "
              f"HP={gp['hp']}  stars: floor={gp['star_floor']} D={gp['star_d']}")
        print(f"  diag: {gp['diag']}")

        subs.update({"GHS_D": gp["d"], "GHS_B": gp["b"], "GHS_SP": gp["sp"],
                     "GHS_LP": gp["lp"], "GHS_HP": gp["hp"],
                     "STAR_FLOOR": gp["star_floor"],
                     "STAR_D": args.star_d or gp["star_d"],
                     "STAR_SP": gp["star_sp"]})
        render_script(PRESETS / "galaxy_ghs_stage2b.ssf", work / "g2b.ssf", subs)
        run_siril(work, work / "g2b.ssf")

        import math as _math
        TARGET_OBJ = args.target_obj
        TARGET_SKY = args.target_sky

        def _measure_starless():
            m = subprocess.run(
                [sys.executable, str(PRESETS / "ghs_params.py"),
                 str(work), args.label,
                 "--measure", str(work / f"{args.label}_starless_stretched.fits")],
                capture_output=True, text=True, encoding="utf-8", errors="replace")
            return _json.loads(m.stdout)

        def _blackpoint_shift(tag: str):
            lvl = _measure_starless()
            if lvl["sky"] <= TARGET_SKY + 0.02:
                return lvl
            bp = (lvl["sky"] - TARGET_SKY) / (1.0 - TARGET_SKY)
            print(f"  [ghs {tag}] black-point shift: sky {lvl['sky']} → {TARGET_SKY} (bp={bp:.4f})")
            ssf = (f"requires 1.4.0\nsetext fits\ncd \"{work.resolve()}\"\n"
                   f"load {args.label}_starless_stretched\n"
                   f"pm \"max(($" + args.label + f"_starless_stretched$ - {bp:.5f}) / {1 - bp:.5f}, 0)\"\n"
                   f"save {args.label}_starless_stretched\nclose\n")
            (work / f"g_{tag}.ssf").write_text(ssf, encoding="utf-8")
            run_siril(work, work / f"g_{tag}.ssf")
            return _measure_starless()

        # Stage 2c/2d: ALTERNATING convergence — anchor the sky, then
        # re-lift the object with the sky protected, repeat. The old
        # sequential converge-then-anchor let the single black-point
        # shift drag the object far below target (June-look renders
        # need sky ~0.04 with halo ~0.6 SIMULTANEOUSLY — 15:1).
        for it in range(6):
            lvl = _measure_starless()
            print(f"  [ghs 2cd.{it}] obj={lvl['obj']} sky={lvl['sky']}")
            if lvl["sky"] > TARGET_SKY + 0.02:
                _blackpoint_shift(f"2cd{it}a")
                lvl = _measure_starless()
            if lvl["obj"] >= TARGET_OBJ - 0.04:
                break
            # GHS lift with properly scaled strength. The earlier stall
            # was a feeble D formula (2*ln(gain)), not GHS authority; a
            # gamma-at-pedestal alternative re-inflates sky noise
            # (infinite slope at the anchor), so GHS's finite protected
            # toe is the right tool.
            # SP is a contrast PIVOT: everything above it rises. To lift
            # the object, SP sits just above the sky (like the proven
            # initial stretch) — NOT at the object level, which pushes
            # the object down instead.
            gain = TARGET_OBJ / max(lvl["obj"], 1e-4)
            d2 = min(9.0, max(2.0, 3.0 * gain))
            sp2 = TARGET_SKY + 0.02
            lp2 = TARGET_SKY
            extra = (f"requires 1.4.0\nsetext fits\ncd \"{work.resolve()}\"\n"
                     f"load {args.label}_starless_stretched\n"
                     f"ght -D={d2:.2f} -B=6 -SP={sp2:.5f} -LP={lp2:.5f} -HP=0.65 -human\n"
                     f"save {args.label}_starless_stretched\nclose\n")
            (work / "g2cd.ssf").write_text(extra, encoding="utf-8")
            print(f"  [ghs 2cd.{it}] ght lift: D={d2:.2f} SP={sp2:.5f} LP={lp2:.5f}")
            run_siril(work, work / "g2cd.ssf")

        # Stage 2e: disk-lift + star richness. SP in the disk band, LP
        # just above the sky, HP tight (0.60) so the already-bright core
        # is genuinely protected instead of pushed to white.
        disk_sp = TARGET_SKY + 0.10
        disk_lp = TARGET_SKY + 0.02
        g2e = (f"requires 1.4.0\nsetext fits\ncd \"{work.resolve()}\"\n"
               f"load {args.label}_starless_stretched\n"
               f"ght -D={args.disk_d} -B={args.disk_b} -SP={disk_sp:.4f} -LP={disk_lp:.4f} -HP=0.50 -human\n"
               f"save {args.label}_starless_stretched\n"
               f"load {args.label}_stars_stretched\n"
               f"modasinh -D=2.5 -SP=0.05 -LP=0.005 -human\n"
               f"save {args.label}_stars_stretched\nclose\n")
        (work / "g2e.ssf").write_text(g2e, encoding="utf-8")
        print(f"  [ghs 2e] disk lift SP={disk_sp:.3f} LP={disk_lp:.3f} HP=0.60 + star boost")
        run_siril(work, work / "g2e.ssf")

        # Stage 2f: the disk lift linear-raises the sky again — re-anchor.
        _blackpoint_shift("2f")

        # Stage 2g: star-level convergence. Bright stars should reach
        # ~0.65 so the field reads rich; iterate modasinh like the
        # starless loop (single fixed pass was leaving whole star
        # fields nearly invisible on short-integration targets).
        for it in range(3):
            m = subprocess.run(
                [sys.executable, str(PRESETS / "ghs_params.py"),
                 str(work), args.label,
                 "--measure", str(work / f"{args.label}_stars_stretched.fits")],
                capture_output=True, text=True, encoding="utf-8", errors="replace")
            sl = _json.loads(m.stdout)
            print(f"  [ghs 2g.{it}] stars p99.99={sl['stars']}")
            if sl["stars"] >= 0.70:      # June-look: bright, rich star field
                break
            g2g = (f"requires 1.4.0\nsetext fits\ncd \"{work.resolve()}\"\n"
                   f"load {args.label}_stars_stretched\n"
                   f"modasinh -D=2.5 -SP=0.05 -LP=0.005 -human\n"
                   f"save {args.label}_stars_stretched\nclose\n")
            (work / "g2g.ssf").write_text(g2g, encoding="utf-8")
            run_siril(work, work / "g2g.ssf")

        # Stage 4: natural composite + save
        print("\n[ghs 4] composite + save")
        render_script(PRESETS / "galaxy_ghs_stage4.ssf", work / "g4.ssf", subs)
        run_siril(work, work / "g4.ssf")

        # Final polish (shared with legacy path)
        final_jpg = out / f"{args.label}_preview.jpg"
        final_tif = out / f"{args.label}_16bit.tif"
        if final_tif.exists():
            print(f"\n[ghs 8] final polish (bm3d={args.final_bm3d_sigma}, "
                  f"darken={args.sky_darken}, vibrance={args.vibrance})")
            run([sys.executable, str(PRESETS / "final_polish.py"),
                 str(final_tif), str(final_jpg),
                 "--bm3d-sigma", str(args.final_bm3d_sigma),
                 "--protect-pct", "97",
                 "--chroma-sigma", str(args.chroma_blur_sigma),
                 "--sky-darken", str(args.sky_darken),
                 "--sky-neutralize", str(args.sky_neutralize),
                 "--sky-neutralize-y", str(args.sky_neutralize_y),
                 "--vibrance", str(args.vibrance),
             "--bin", str(args.bin),
             "--chroma-scale", str(args.chroma_scale)], timeout=1800)

        total_dt = time.time() - total_t0
        print(f"\n✓ GHS pipeline complete in {total_dt/60:.1f} min")
        if final_jpg.exists():
            print(f"  → {final_jpg}  ({final_jpg.stat().st_size/1e6:.1f} MB)")
        return 0

    # ── Stage 3 ── Siril: PCC + StarNet + galaxy composite → step12
    tmpl = ("galaxy_continuous_stage2.ssf" if args.composite == "continuous"
            else "galaxy_full_stage2.ssf")
    print(f"\n[stage 3] Siril: PCC + first StarNet + {args.composite} lift (~2 min)")
    render_script(PRESETS / tmpl, work / "s2.ssf", subs)
    run_siril(work, work / "s2.ssf")
    step12 = work / f"{args.label}_step12_galaxy_with_stars.tif"
    if not step12.exists():
        raise SystemExit(f"stage 3 didn't produce {step12}")

    # ── Stage 4 ── Cosmic Clarity 'separate' → step15
    # Gated (2026-07-28): --cc-sep-strength 0 skips CC entirely. CC is
    # an AI denoiser (hallucination risk) and its per-channel median
    # stretch destabilizes color balance on low-median inputs; the
    # classical chain (NL-Bayes → BM3D/NLM + chroma smooth) covers
    # denoising without it.
    step15 = work / f"{args.label}_step15.tif"
    if args.cc_sep_strength > 0:
        print("\n[stage 4] Cosmic Clarity separate-mode denoise (~2-3 min)")
        run_cosmic_clarity(step12, step15, mode="separate",
                            strength=args.cc_sep_strength,
                            color_strength=args.cc_sep_color_strength)
    else:
        print("\n[stage 4] SKIPPED — Cosmic Clarity disabled (cc-sep-strength=0)")
        shutil.copy(step12, step15)

    # ── Stage 5 ── Siril: StarNet split on step15 → step16
    print("\n[stage 5] Siril: StarNet split of Cosmic Clarity output")
    render_script(PRESETS / "galaxy_full_stage3b.ssf",
                    work / "s3b.ssf", subs)
    run_siril(work, work / "s3b.ssf")
    step16_starless = work / f"{args.label}_step16_starless.tif"
    step16_stars = work / f"{args.label}_step16_stars.tif"

    # ── Stage 5b ── Star-layer despeckle. StarNet dumps single-pixel
    # noise into the star layer; screening it back re-injects sky grain
    # and rainbow dots over the NLM-cleaned starless. Size-filter it.
    if args.star_min_area > 0:
        print(f"\n[stage 5b] star-layer despeckle (min_area={args.star_min_area}px)")
        run([sys.executable, str(PRESETS / "star_despeckle.py"),
             str(step16_stars), "--min-area", str(args.star_min_area)])

    # ── Stage 6 ── Denoise starless. Cosmic Clarity's AI luminance
    # denoise used to be here but was inventing wavy dark features
    # into the smooth starless (classic AI-denoiser hallucination on
    # low-signal input). Replaced with classical Non-Local Means (NLM).
    # NLM is mathematically non-hallucinatory — it can only average
    # actual pixels in the image, never invents structure. h=10 is the
    # sweet spot from ablation on M81 (chroma 49 → 36, no wave cost,
    # ~2 s runtime).
    # Legacy CC luminance is still runnable by setting
    # --cc-lum-strength > 0.01 (it takes precedence over NLM).
    step17 = work / f"{args.label}_step17_starless_lumonly.tif"
    if args.cc_lum_strength > 0.01:
        print("\n[stage 6] Cosmic Clarity luminance-only denoise (legacy, ~2 min)")
        run_cosmic_clarity(step16_starless, step17, mode="luminance",
                            strength=args.cc_lum_strength)
    elif args.nlm_h > 0:
        print(f"\n[stage 6] NLM denoise on starless (h={args.nlm_h}, h_color={args.nlm_h_color}, protect>{args.nlm_protect_bright_pct}%)")
        nlm_script = ROOT / "experiments" / "nlm_denoise.py"
        run([sys.executable, str(nlm_script),
             str(step16_starless), str(step17),
             "--h", str(args.nlm_h),
             "--h-color", str(args.nlm_h_color),
             "--protect-bright-pct", str(args.nlm_protect_bright_pct),
             "--sky-chroma-sigma", str(args.sky_chroma_sigma),
             "--method", args.denoiser,
             "--bm3d-sigma", str(args.bm3d_sigma)])
    else:
        print("\n[stage 6] SKIPPED — no denoise (nlm_h=0, cc_lum=0)")
        shutil.copy(step16_starless, step17)

    # ── Stage 7 ── Siril: black-canvas composite → final
    print("\n[stage 7] Siril: black-canvas composite + final save")
    render_script(PRESETS / "galaxy_full_stage4.ssf",
                    work / "s4.ssf", subs)
    run_siril(work, work / "s4.ssf")

    # ── Stage 8 ── Chroma-blur post-process (kills pixel-scale RGB
    # speckle without touching luminance detail). Standard trick for
    # OSC/Bayer astro data: convert BGR → Lab, blur ONLY the a/b
    # channels with a Gaussian, convert back. Luminance channel is
    # untouched, so galaxy/star sharpness is preserved.
    # Sigma tuned by eye on the M31 + M81 previews; sigma=8 is where
    # the pixel-scale RGB "confetti" fully goes away without visible
    # colour bleed from stars into surrounding sky.
    final_jpg = out / f"{args.label}_preview.jpg"

    # ── Stage 8-pro ── professional finish (PIPELINE_AUDIT.md): one
    # place for all noise/chroma policy, applied AFTER tone mapping.
    if args.finish == "pro":
        final_jpg = out / f"{args.label}_preview.jpg"
        final_tif = out / f"{args.label}_16bit.tif"
        print(f"\n[stage 8-pro] professional finish")
        run([sys.executable, str(PRESETS / "pro_finish.py"),
             str(final_tif), str(final_jpg),
             "--starless-in", str(work / f"{args.label}_step17_starless_lumonly.tif"),
             "--stars-in", str(work / f"{args.label}_step16_stars.tif"),
             "--mode", "continuous",
             "--sky-y", str(args.pro_sky_y), "--feather", "0.15",
             "--wavelet-k", "",
             "--grain-sky", str(args.pro_grain_sky),
             "--grain-disk", str(args.pro_grain_disk),
             "--starless-bm3d", str(args.pro_starless_bm3d),
             "--star-suppress", str(args.pro_star_suppress),
             "--mid-sky", "0.55", "--star-min-area", "15",
             "--flatten-sigma", "180", "--global-chroma-sigma", "25",
             "--bp", str(args.pro_bp), "--scale", str(args.pro_scale)]
            + (["--dump-dir", str(work / "stage_dumps")]
               if args.dump_stages else []),
            timeout=1800)
        total_dt = time.time() - total_t0
        print(f"\n✓ pipeline complete in {total_dt/60:.1f} min")
        if final_jpg.exists():
            print(f"  → {final_jpg}  ({final_jpg.stat().st_size/1e6:.1f} MB)")
        return 0

    # ── Stage 8 ── Single-pass final polish on the 16-bit TIF (replaces
    # the old 8a/8/9 chain of separate JPG round-trips, which re-encoded
    # JPEG three times and under-denoised because the protect percentile
    # sat inside the sky). BM3D → chroma smooth → sky darken →
    # neutralize → bright-weighted vibrance → one JPG write.
    final_tif = out / f"{args.label}_16bit.tif"
    if final_tif.exists():
        print(f"\n[stage 8] final polish (bm3d={args.final_bm3d_sigma}, "
              f"darken={args.sky_darken}, vibrance={args.vibrance})")
        run([sys.executable, str(PRESETS / "final_polish.py"),
             str(final_tif), str(final_jpg),
             "--bm3d-sigma", str(args.final_bm3d_sigma),
             "--protect-pct", "97",
             "--chroma-sigma", str(args.chroma_blur_sigma),
             "--sky-darken", str(args.sky_darken),
             "--sky-neutralize", str(args.sky_neutralize),
             "--sky-neutralize-y", str(args.sky_neutralize_y),
             "--vibrance", str(args.vibrance),
             "--bin", str(args.bin),
             "--chroma-scale", str(args.chroma_scale)], timeout=1800)

    total_dt = time.time() - total_t0
    print(f"\n✓ pipeline complete in {total_dt/60:.1f} min")
    if final_jpg.exists():
        print(f"  → {final_jpg}  ({final_jpg.stat().st_size/1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())



