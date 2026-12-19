#!/usr/bin/env python3
"""Protected galaxy chain — six stages, each one measured to help.

Built 2026-07-30 from stage-by-stage review. What changed from the old
chain and why (full ledger: experiments/PIPELINE_AUDIT.md round 10):

  06 the stretch    global MTF -> SHADOW-PROTECTED curve. A global MTF's
                    steepest slope is at the sky level, so it spends its
                    gain on background noise. Linear below a pivot just
                    above the sky preserves background SNR exactly.
                    Measured DNR +47%; "stretch less" was -18%, and
                    mask-blended selective was -27%.
  07 subsky -rbf    REMOVED. A second background extraction after
                    GraXpert's; its RBF samples sat on the galaxy, so
                    subtracting the model dug a dark moat around it.
  09 star layer     soft Gaussian only. Every threshold-shaped star
                    operation (floor subtract, min-area despeckle, ramp,
                    core-preserving blend) puts an edge into a star's
                    brightness profile — the speckled-halo look.
  10/11/14/17/25/26 SIX overlapping tone operations -> ONE curve.
  after 16          removed entirely: the gate measured every one of them
                    as net-negative (rainbow x1.4, core -41%, core -21%,
                    rainbow x1.6).
  colour            one smoothing pass, now AFTER pcc (see part A).

Stages, and the knob for each:
  1 pcc                     (Siril)
  1b graxpert denoise       --graxpert-denoise
  2 colour smooth           --chroma-sigma
  3 protected stretch       --lp-sigmas, --target
  4 starnet                 (Siril; --skip-starnet for clusters)
  5 tone + soft stars       --tone-midtone, --star-blur
  6 level                   --sky-target
  7 uniform-noise balance   --target-noise, --subject-target  (--finish uniform)
  7b mid-band (murk) filter  --mid-scale, --mid-band-lo  (both finishers)
  4b StarNet hand-back       --recover-split  (split_recover.py: the bulge light the
                            star layer took goes back to the starless; off by default)
  7c colour by brightness    --sat-map, --sat-rolloff  (uniform; off by default)
  8 AI denoise               --final-denoise  (final_denoise.py; 0 = off)
  9 disk lift                --lum-map  (disk_lift.py, luminance only, stars held; unset = off)
  10 print sharpen           --sharpen, --sharpen-sigma  (sharpen_final.py; 0 = off)
  Stages 4b and 7c-10 come from the 2026-10-25 M 31 print work; every one is
  inert unless asked for, so the signed-off renders reproduce byte for byte.

Two finishers, selected with --finish. They are ALTERNATIVES, not sequential
stages — both take (starless, stars) and both do tone, saturation and the sky
level shift:

  uniform  uniform_noise.py — additionally solves the tone curve so the
           SUBJECT lands at a chosen level, and balances noise to one measured
           level across the frame. This is the chain that produced the
           signed-off 2026-07-31 M31 / M81 / M63 renders, so it is the default.
  minimal  minimal_finish.py — fixed curve, no solver, no noise balance. What
           a cluster wants: the balance measurement needs stars rejected from
           it, and in a cluster that removes the subject (CLUSTER_PLAN.md).

Usage:
  python run_galaxy_protected.py --label m31full --work <dir> --out <dir>
        --ra=00:42:44 --dec=+41:16:09 [--input-fits <linear bgext>]
"""
from __future__ import annotations
import argparse
import json
import os
import shutil
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # pipeline/ (node_trace and the stage modules)
import node_trace as NT

PRESETS = Path(__file__).resolve().parent
# big-frame nebula tone (owner 2026-12-01; see --wide-nebula-tone): line light over >= WIDE_COVER of the
# frame -> sky WIDE_SKY ("Maybe do 0.1") and the subject lift that sweep paired with it (0.08/+0.40, 0.11/+0.50)
WIDE_COVER, WIDE_SKY, WIDE_SUBJECT = 0.09, 0.10, 0.47   # 0.09: between the noise-relative coverage's groups
# (line_bend.line_coverage, 2026-12-02: big 0.15-0.37, small 0.00-0.05)
WIDE_DEPTH_NONE, WIDE_DEPTH_FULL = 10.0, 300.0   # clear frames: the step scales log-linearly between (two owner
                                                 # verdicts so far: NGC 7000 at 21 "a bit too much", NGC 6871 at 655 good)
sys.path.insert(0, str(PRESETS.parent.parent))
sys.path.insert(0, str(PRESETS.parent.parent / "src"))   # config, solve_missing
sys.path.insert(0, str(PRESETS.parent))          # for astap_presolve
try:
    from config import SIRIL_CLI, GRAXPERT, GRAXPERT_GPU   # noqa: E402
except Exception:                                    # standalone fallback
    SIRIL_CLI = (shutil.which("siril-cli")
                 or r"C:\Program Files\Siril\bin\siril-cli.exe")
    GRAXPERT = (shutil.which("graxpert")
                or str(Path.home() / "AppData/Local/Programs/GraXpert/GraXpert.exe"))
    GRAXPERT_GPU = True


def sky_cast_on(a) -> bool:
    """--sky-cast-lat: the field's galactic latitude, from its own coordinates."""
    if a.sky_cast_lat <= 0 or a.ra is None or a.dec is None:
        return False
    from astropy.coordinates import SkyCoord
    import astropy.units as u
    try:
        if ":" in str(a.ra):
            c = SkyCoord(a.ra, a.dec, unit=(u.hourangle, u.deg))
        else:
            c = SkyCoord(float(a.ra) * u.deg, float(a.dec) * u.deg)
    except Exception:
        return False
    b = abs(float(c.galactic.b.deg))
    print(f"  galactic latitude {b:.1f} deg: grey sky {'ON' if b >= a.sky_cast_lat else 'off'}")
    return b >= a.sky_cast_lat


def run(cmd: list[str], timeout: int = 3600, check: bool = True):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                       encoding="utf-8", errors="replace",
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))   # no window to wake the screen
    if r.returncode != 0:
        tail = (r.stdout or "")[-1200:] + (r.stderr or "")[-600:]
        if check:
            raise RuntimeError(f"failed rc={r.returncode}: {cmd[0]}\n{tail}")
        print(f"  ! rc={r.returncode} (tolerated)\n{tail[-400:]}")
    return r


def render(template: Path, dest: Path, subs: dict) -> None:
    txt = template.read_text(encoding="utf-8")
    for k, v in subs.items():
        txt = txt.replace(f"{{{{{k}}}}}", str(v))
    dest.write_text(txt, encoding="utf-8")


DSND_FLAGS = {"--dsnd-ckpt": 1, "--n2n-ckpt": 1, "--dsnd-keep-grain": 1,
              "--n2n-keep-grain": 1, "--dsnd-sky-only": 0, "--n2n-sky-only": 0,
              "--work": 1, "--out": 1}


def freeze_production_tone(a, work: Path, out: Path) -> None:
    """A DSND render takes PRODUCTION's tone, so the only difference is the denoise.

    The finisher's tone solve reads the sky's noise: it refuses below subject SNR
    --min-snr and stops at the --max-mottle ceiling. A cleaner sky changes both
    decisions. Measured 2026-11-25 on NGC 7380: production refused (SNR 4.7, midtone
    0.42 kept), the DSND frame solved (SNR 11.7, midtone 0.28). The harder curve
    doubled the visible noise and colour on the nebula, whose pixels were
    production's own. So run the production chain on the same input first, read its
    final decision (uniform_noise's `tone-final:` line), and render with it fixed.
    The production render is kept beside the output as the like-for-like "before".
    """
    argv, skip = [], 0
    for tok in sys.argv[1:]:
        if skip:
            skip -= 1
            continue
        key = tok.split("=", 1)[0]
        if key in DSND_FLAGS:
            skip = DSND_FLAGS[key] if "=" not in tok else 0
            continue
        argv.append(tok)
    pwork = work / "production"
    print(f"\n[0/6] production pass for the tone (DSND renders keep production's)")
    r = run([sys.executable, str(Path(__file__).resolve())] + argv +
            ["--work", str(pwork), "--out", str(pwork)], timeout=3600)
    prod = pwork / f"{a.label}_protected.jpg"
    if prod.exists():
        shutil.copy2(prod, out / f"{a.label}_protected_production.jpg")
    if a.finish != "uniform":
        # the minimal finish has no tone solve to freeze; the pass is for the
        # production render the final blend keeps everything but the sky's murk from
        print("    (minimal finish: fixed curve, nothing to freeze)")
        return
    line = next((x for x in r.stdout.splitlines() if x.startswith("tone-final:")), None)
    if line is None:
        raise SystemExit("production pass printed no tone-final line")
    v = line.split()
    a.tone_black, a.tone_midtone, a.sky_target = float(v[2]), float(v[4]), float(v[6])
    a.subject_target, a.disk_core = 0.0, 0.0
    print(f"    frozen: black {a.tone_black:.6f} midtone {a.tone_midtone:.6f} "
          f"sky_target {a.sky_target:.6f} (subject solve off)")


def _strip_flags(argv: list[str], flags: dict[str, int]) -> list[str]:
    out, skip = [], 0
    for tok in argv:
        if skip:
            skip -= 1
            continue
        key = tok.split("=", 1)[0]
        if key in flags:
            skip = flags[key] if "=" not in tok else 0
            continue
        out.append(tok)
    return out


def stage_previews(a, work: Path, final: Path, two_x: bool = False) -> None:
    """Small previews of every stage of this render, for the app's recipe book
    (tools/stage_previews.py -> data/stage_previews/<id>/). Made here, while the
    intermediates still exist; a 2x render makes them from its 2x pass, before
    that pass's files are deleted. Never allowed to fail the render."""
    if getattr(a, "no_stage_previews", False):
        return
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
        import stage_previews as SP
        tid = a.label[:-4] if a.label.endswith("full") else a.label
        SP.make(tid, label=a.label, work=work, final=final, two_x=two_x,
                bgext=Path(a.input_fits) if a.input_fits else None)
    except Exception as e:                         # noqa: BLE001
        print(f"  stage previews not made ({type(e).__name__}: {e})")


def step_readings(a, work: Path, final: Path, two_x: bool = False) -> None:
    """Every step's measured readings for this render (tools/step_readings.py ->
    data/step_readings/<id>.json), for the Pipelines view's scatter plots across all
    photos (owner 2026-11-26). Production renders only (the output is siril/<id>/output);
    a few seconds; never allowed to fail the render."""
    if getattr(a, "no_stage_previews", False):
        return
    try:
        root = Path(__file__).resolve().parents[2]
        tid = a.label[:-4] if a.label.endswith("full") else a.label
        if final.resolve().parent != (root / "siril" / tid / "output").resolve():
            return                                   # an experiment's render: not the album's
        sys.path.insert(0, str(root / "tools"))
        import step_readings as SR
        SR.record(tid, label=a.label, work=work, final=final, two_x=two_x)
    except Exception as e:                         # noqa: BLE001
        print(f"  step readings not recorded ({type(e).__name__}: {e})")


def _line_bend_sha() -> str:
    import hashlib
    return hashlib.sha1((PRESETS.parent / "line_bend.py").read_bytes()).hexdigest()[:12]


def _dualband_stamp(work: Path, out: Path, placement: str) -> None:
    """[4f] reads only the star split's files: record what made `out`, so a render reusing this split reuses it."""
    Path(str(out) + ".made.json").write_text(json.dumps({"placement": placement, "line_bend": _line_bend_sha(),
                                                         "size": out.stat().st_size,
                                                         "test_oiii": os.environ.get("LINE_BEND_TEST_OIII", "")}),
                                             encoding="utf-8")


def _dualband_reused(a, work: Path, out: Path, placement: str) -> bool:
    """On a reused split, [4f]'s own output from the render that saved the split (same split files, same placement,
    same line_bend code) -- 24-31 s a render (12-11 speed audit); recomputing it gave the same file."""
    st = Path(str(out) + ".made.json")
    if not (a.reuse_split and out.exists() and st.exists()):
        return False
    try:
        d = json.loads(st.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if d.get("placement") != placement or d.get("line_bend") != _line_bend_sha() or d.get("size") != out.stat().st_size:
        return False
    if d.get("test_oiii", "") != os.environ.get("LINE_BEND_TEST_OIII", ""):    # a sweep step's A is not production's
        return False
    print(f"\n[4f] dual-band bias: {placement} placement reused from the saved split ({out.name}: same split, "
          f"same line_bend code)", flush=True)
    return True


def supersample_render(a) -> int:
    """2x processing (pipeline/supersample.py), variant G as the owner approved it on
    2026-11-26: render 1x for the tone, render the 2x master with that tone frozen and
    the pixel-scale knobs doubled, shrink to the 1x render's size with INTER_AREA.

    Doubled: the uniform finisher's murk smoothing sigma, mid-band lower edge and
    smoothing, and core HDR scale; the minimal finisher's smoothing (clusters); the
    sharpen radius. Kept: colour smoothing (doubling it cost 8-10% of the subject's
    colour, variant E) and every knob not measured in pixels."""
    import cv2
    if a.n2n_ckpt:
        raise SystemExit("--supersample with DSND is untested (DSND learned 1x noise): pick one")
    me = str(Path(__file__).resolve())
    base = _strip_flags(sys.argv[1:], {"--supersample": 1, "--work": 1, "--out": 1,
                                       "--star-gaia": 0, "--star-gaia-cmax": 1})   # Gaia: once, at 1x, below
    w2, o1 = a.work / "ss_2x", a.work / "ss_1x"
    t0 = time.time()
    print("\n[2x 1/3] 1x render, for the tone and the size", flush=True)
    r = run([sys.executable, me] + base + ["--work", str(a.work), "--out", str(o1),
                                           "--no-stage-previews"])
    print(r.stdout.rstrip())
    one = o1 / f"{a.label}_protected.jpg"
    if not one.exists():
        raise SystemExit("the 1x render wrote no image")
    extra: list[str] = []
    if a.finish == "uniform":
        line = next((x for x in r.stdout.splitlines() if x.startswith("tone-final:")), None)
        if line is None:
            raise SystemExit("the 1x render printed no tone-final line")
        v = line.split()
        dl = next((x for x in r.stdout.splitlines() if x.startswith("tone-depth:")), None)
        if dl:
            extra += ["--depth-snr", dl.split()[2]]
        extra += ["--tone-black", v[2], "--tone-midtone", v[4], "--sky-target", v[6],
                  "--subject-target", "0", "--disk-core", "0",
                  "--smooth-sigma", f"{2 * a.smooth_sigma:g}",
                  "--mid-band-lo", f"{2 * a.mid_band_lo:g}",
                  "--mid-band-smooth", f"{2 * a.mid_band_smooth:g}",
                  "--core-hdr-sigma", f"{2 * a.core_hdr_sigma:g}"]
    else:
        extra += ["--smooth", f"{2 * a.smooth:g}"]
    if a.sharpen > 0:
        extra += ["--sharpen-sigma", f"{2 * a.sharpen_sigma:g}"]
        if a.sharpen_lo > 0:                         # the band's lower edge is a pixel scale too
            extra += ["--sharpen-lo", f"{2 * a.sharpen_lo:g}"]
    if a.one_step_balance > 0:                   # a pixel-scale knob too (candidate, row 16)
        extra += ["--one-step-balance", f"{2 * a.one_step_balance:g}"]
    shutil.rmtree(w2, ignore_errors=True)        # never reuse a previous 2x run's files
    print(f"\n[2x 2/3] 2x render: {' '.join(extra)}", flush=True)
    # the second AI pass runs at 1x AFTER the shrink, not in the 2x pass (owner 2026-11-29, M 42: "a
    # bunch of fake stars or maybe the denoiser did something" -- at 2x the grain is 2 px blobs the AI
    # firmed into points; B was chosen on 1x frames, so that is where it runs)
    # SPEED + the owner's B (2026-11-29): BOTH final AI passes run at 1x after the shrink -- B was chosen on 1x
    # frames, and at 2x the first pass took 1.1 of the 2x pass's 3.2 min (IC 1712)
    extra2 = (["--final-denoise", "0", "--final-denoise2", "0", "--dump-finished"]
              if a.final_denoise > 0 else [])
    r2 = run([sys.executable, me] + _strip_flags(base, {"--input-fits": 1})
             + ["--input-fits", str(a.supersample), "--work", str(w2), "--out", str(w2),
                "--no-stage-previews"] + extra + extra2)
    print(r2.stdout.rstrip())
    two = w2 / f"{a.label}_protected.jpg"
    if not two.exists():
        raise SystemExit("the 2x render wrote no image")
    A = cv2.imdecode(np.fromfile(str(one), np.uint8), cv2.IMREAD_COLOR)
    B = cv2.imdecode(np.fromfile(str(two), np.uint8), cv2.IMREAD_COLOR)
    final = a.out / f"{a.label}_protected.jpg"
    if abs(B.shape[0] - 2 * A.shape[0]) > 1 or abs(B.shape[1] - 2 * A.shape[1]) > 1:
        # the album's plate solution is the 1x frame's: a 2x frame that is not exactly
        # twice it would land shifted or stretched on the sky, so it is not shipped
        print(f"  ! 2x frame {B.shape[1]}x{B.shape[0]} is not twice the 1x "
              f"{A.shape[1]}x{A.shape[0]}: shipping the 1x render")
        shutil.copy2(one, final)
    else:
        small = cv2.resize(B, (A.shape[1], A.shape[0]), interpolation=cv2.INTER_AREA)
        cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(str(final))
        print(f"\n[2x 3/3] shrunk {B.shape[1]}x{B.shape[0]} -> {A.shape[1]}x{A.shape[0]} "
              f"(INTER_AREA)")
        src2 = w2 / f"{a.label}_finished.fits"
        if a.final_denoise > 0 and not src2.exists():
            print("  ! the 2x pass wrote no finished frame: the final denoise did NOT run (shipping undenoised)")
        if a.final_denoise > 0 and src2.exists():
            from astropy.io import fits as _fits
            d2 = _fits.getdata(str(src2)).astype(np.float32)
            sm = np.stack([cv2.resize(c, (A.shape[1], A.shape[0]), interpolation=cv2.INTER_AREA) for c in d2])
            shr = a.work / f"{a.label}_shrunk.fits"
            _fits.writeto(str(shr), sm, overwrite=True)
            last = shr
            for tag, strength in (("8/10", a.final_denoise), ("8b/10", a.final_denoise2)):
                if strength <= 0:
                    continue
                print(f"\n[{tag}] GraXpert AI denoise at 1x after the shrink (strength={strength})")
                nxt = a.work / f"{a.label}_shrunk_{tag.split('/')[0]}"
                st0 = a.work / f"starmask_{a.label}_stretched.fits"
                r3 = run([sys.executable, str(PRESETS / "final_denoise.py"), str(last), str(nxt),
                          "--strength", str(strength), "--jpg", str(final)]
                         + (["--stars", str(st0), "--popcorn-switch", str(a.popcorn_switch)]
                            if tag == "8/10" and st0.exists() else [])
                         + (["--ai-model", a.final_denoise_model] if a.final_denoise_model else []), timeout=3600)
                print(r3.stdout.rstrip())
                if nxt.with_suffix(".fits").exists():
                    last = nxt.with_suffix(".fits")
            pre2 = src2
            st1 = a.work / f"starmask_{a.label}_stretched.fits"
            if a.star_restore and last.exists() and pre2.exists() and st1.exists():
                dp = _fits.getdata(str(pre2)).astype(np.float32)
                smp = np.stack([cv2.resize(c, (A.shape[1], A.shape[0]), interpolation=cv2.INTER_AREA) for c in dp])
                _fits.writeto(str(a.work / f"{a.label}_shrunk_pre.fits"), smp, overwrite=True)
                print("\n[8c/10] stars taken back from before the final denoise")
                r5 = run([sys.executable, str(PRESETS / "star_restore.py"), str(last),
                          str(a.work / f"{a.label}_shrunk_pre.fits"), str(st1), str(a.work / f"{a.label}_shrunk_rs"),
                          "--jpg", str(final)])
                print(r5.stdout.rstrip())
                if (a.work / f"{a.label}_shrunk_rs.fits").exists():
                    last = a.work / f"{a.label}_shrunk_rs.fits"
            if a.highlight_rolloff > 0 and last.exists():
                r4 = run([sys.executable, str(PRESETS / "highlight_rolloff.py"), str(last),
                          str(a.work / f"{a.label}_shrunk_hr"), "--knee", str(a.highlight_rolloff),
                          "--top", str(a.highlight_top), "--jpg", str(final)]
                         + (["--stars", str(st1)] if st1.exists() else []))
                print(r4.stdout.rstrip())
    pre = o1 / f"{a.label}_presmooth.jpg"
    if pre.exists():
        shutil.copy2(pre, a.out / pre.name)
    # the finisher's step snapshots (w2/stages) stay with the JPEG; the recipe book makes
    # its stage images from them on demand (tools/stage_previews.py)
    for f in w2.glob("*.fit*"):                  # ~GBs at 2x; the JPEG and log stay
        f.unlink(missing_ok=True)
    # the second AI passes ran here, at 1x after the shrink: the trace's final_denoise entry
    # (skipped inside the 2x pass) is upgraded in place, keeping its stage position.
    if a.final_denoise > 0:
        NT.stamp_if("final_denoise", "ran",
                    f"GraXpert AI denoise at 1x after the shrink, strength {a.final_denoise:g}")
    if a.star_gaia and final.exists() and a.input_fits:
        # stage 15 at 1x, on the shipped picture (the milestones' scale; the script's star sizes are 1x pixels).
        # Stamped in place over the 2x pass's "off" entry, keeping its stage position.
        print(f"\n[15] Star colour from Gaia at 1x (core cap {a.star_gaia_cmax:g})")
        try:
            import star_gaia as SG
            _tid = a.label[:-4] if a.label.endswith("full") else a.label
            _ok, _why = SG.apply(final, Path(a.input_fits), a.work, a.ra, a.dec, _tid, a.star_gaia_cmax)
        except Exception as e:                                   # noqa: BLE001 -- never loses the finished picture
            _ok, _why = False, f"Gaia step skipped: {type(e).__name__}: {e}"
        print("  " + _why)
        NT.stamp_if("star_gaia", "ran" if _ok else "skipped", _why)
    NT.finish(final)
    # readings from the 1x pass's files (still in a.work) and the shipped JPEG
    step_readings(a, a.work, final, two_x=True)
    print(f"\n✓ done in {(time.time() - t0) / 60:.1f} min → {final}")
    return 0


NOISE_FIT_DN = 0.40   # the linear GraXpert strength the noise-relative gates were fitted at (min-snr, big-frame cover)


def _anchor(work: Path, label: str, key: str) -> float:
    """A gate's noise anchor written by noise_anchor() at the linear denoise (1.0 when absent)."""
    try:
        return float(json.loads((work / f"{label}_noise_anchor.json").read_text(encoding="utf-8")).get(key, 1.0))
    except (OSError, ValueError):
        return 1.0


def noise_anchor(pre: Path, den: Path, s: float, out: Path) -> None:
    """ANCHORED TO THE FIT (2026-12-03). The linear pass went 0.40 -> 0.80 for nebulae (popcorn: the AI denoise
    belongs on linear data), and two gates fitted at 0.40 read the cleaner frame as a different photo: the tone solve's
    SNR gate (NGC 7380 4.8 -> 8.0: solved, stretched into colour speckle) and the big-frame coverage (NGC 6823
    7% -> 17%: lifted into pastel). GraXpert's strength is a straight blend, so the frame the FIT strength would have
    made is exact: full = (den - (1-s) pre) / s, fit = s_fit full + (1-s_fit) pre. Written per photo:
      snr    -- the solve's subject SNR (quarter scale, as uniform_noise measures it), here / at the fit strength
      chroma -- line-light noise (4 px high-pass of R-G and B-G, quarter scale), at the fit strength / here
    Both 1.0 at the fit strength, so every photo rendered there reads exactly what it read before."""
    import json as _json
    import cv2
    from astropy.io import fits as _f
    if abs(s - NOISE_FIT_DN) < 1e-6 or s <= 0:
        out.write_text(_json.dumps({"s": s, "snr": 1.0, "chroma": 1.0}), encoding="utf-8")
        return
    q = lambda p: np.moveaxis(np.asarray(_f.getdata(str(p), memmap=True)[:, ::4, ::4], np.float32), 0, -1)
    P, D = q(pre), q(den)
    sc = lambda x: x / 65535.0 if float(np.nanmax(x)) > 5 else x
    P, D = sc(P), sc(D)
    fit = NOISE_FIT_DN * (D - (1 - s) * P) / s + (1 - NOISE_FIT_DN) * P

    def snr(img):
        g = img.mean(-1)
        gl = cv2.GaussianBlur(g, (0, 0), 2.5)
        y, x = np.unravel_index(int(np.argmax(gl)), gl.shape)
        rr = max(2, int(min(g.shape) * 0.03))
        sky = float(np.median(g[g <= np.percentile(g, 40)]))
        n = 1.4826 * float(np.median(np.abs(g - np.median(g))))
        return (float(np.percentile(g[max(0, y - rr):y + rr, max(0, x - rr):x + rr], 90)) - sky) / max(n, 1e-12)

    def chroma_nz(img):
        v = []
        for c in (img[..., 0] - img[..., 1], img[..., 2] - img[..., 1]):
            hp = c - cv2.GaussianBlur(c, (0, 0), 4)
            v.append(1.4826 * float(np.median(np.abs(hp - np.median(hp)))))
        return float(np.mean(v))
    r = {"s": s, "s_fit": NOISE_FIT_DN, "snr": round(snr(D) / max(snr(fit), 1e-9), 4),
         "chroma": round(chroma_nz(fit) / max(chroma_nz(D), 1e-12), 4)}
    out.write_text(_json.dumps(r), encoding="utf-8")
    print(f"    noise anchor (as at linear {NOISE_FIT_DN}): subject SNR / {r['snr']:.2f}, line-light noise x {r['chroma']:.2f}")


def build_parser() -> argparse.ArgumentParser:
    """The renderer's arguments (also read by node_trace: the run's REAL settings vs the pipeline graph's)."""
    p = argparse.ArgumentParser()
    p.add_argument("--label", required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--ra", required=True)
    p.add_argument("--dec", required=True)
    p.add_argument("--input-fits", type=Path, default=None)
    p.add_argument("--no-stage-previews", action="store_true",
                   help="do not write the recipe book's stage previews (the inner passes "
                        "of a 2x render: the outer call makes them from the 2x pass)")
    p.add_argument("--supersample", type=Path, default=None,
                   help="the 2x master's background-extracted FITS: render 1x for the tone, "
                        "render this at 2x with the pixel knobs doubled, shrink to the 1x size "
                        "(pipeline/supersample.py; set by pipelines.condition)")
    p.add_argument("--chroma-sigma", type=float, default=4.0)
    p.add_argument("--chroma-faint", type=float, default=0.0,
                   help="remove colour puddles up to this size (px) where the light is faint, "
                        "size chosen per frame (protected_stretch.faint_chroma); 0 = off")
    p.add_argument("--graxpert-denoise", type=float, default=0.40,
                   help="GraXpert AI denoise strength (0-1) on the LINEAR "
                        "data, before the stretch. 0 = off")
    p.add_argument("--luma-bm3d", type=float, default=0.0,
                   help="luminance-only linear BM3D, x noise sigma. Defaults "
                        "off now that GraXpert's denoiser runs — stacking two "
                        "denoisers costs detail for little extra noise gain")
    p.add_argument("--lp-sigmas", type=float, default=0.0,
                   help="shadow protection pivot, in sky sigmas. Higher = "
                        "quieter sky, flatter faint halo")
    p.add_argument("--target", type=float, default=0.20)
    p.add_argument("--tone-black", type=float, default=0.0)
    p.add_argument("--tone-midtone", type=float, default=0.42)
    p.add_argument("--star-blur", type=float, default=0.0)
    p.add_argument("--star-scale", type=float, default=1.0)
    p.add_argument("--star-push", default="0",
                   help="[--finish minimal] faint-star push-back threshold, sky-noise units (owner 12-04 clusters 'too much')")
    p.add_argument("--star-push-sky", choices=["keep", "drop"], default="keep",
                   help="[--finish minimal] keep (owner 2026-12-13): faint-star push-back leaves the sky level alone")
    p.add_argument("--finish-scale", type=float, default=1.0,
                   help="[--finish minimal] final white scale (minimal_finish --scale). Owner 2026-12-03 on the Dim "
                        "fix: 'didn't raise up the brightest pixels' -- every cluster tops out near 0.82 (the "
                        "masters' green clip), 205-210 of 255; > 1 lifts that top toward white. 1.0 = off")
    p.add_argument("--star-reduce", type=float, default=0.0,
                   help="star reduction: narrow the StarNet star layer's profiles until the "
                        "median star FWHM is this %% of the frame width (0 = off). "
                        "References: nebulae 0.10, galaxies 0.14; ours 0.28 "
                        "(docs/LOOK_PLAN.md, pipeline/presets/star_reduce.py)")
    p.add_argument("--sky-target", type=float, default=0.05)
    p.add_argument("--no-milestone-sky", action="store_true",
                   help="ignore data/milestone_sky.json: keep the class sky target and the big-frame lift (owner "
                        "2026-12-12 asked for the milestone's sky brightness by default)")
    p.add_argument("--saturation", type=float, default=1.50)
    p.add_argument("--sat-space", choices=["lab", "linear"], default="lab",
                   help="[--finish uniform] lab = CIELAB a*/b* (production); linear = along "
                        "each colour's own line from grey, same amount of colour")
    p.add_argument("--smooth", type=float, default=3.0,
                   help="[--finish minimal] P8 detail-preserving smooth "
                        "strength (0 = off)")
    p.add_argument("--smooth-sigma", type=float, default=3.0,
                   help="[--finish minimal]")
    p.add_argument("--smooth-bm3d", type=float, default=0.0,
                   help="[--finish minimal]")
    p.add_argument("--mask-mode", default="both",
                   choices=["variance", "luminance", "both"],
                   help="[--finish minimal]")

    # ── the finisher, and the knobs that only exist on the uniform one ──
    p.add_argument("--finish", default="uniform", choices=["uniform", "minimal"],
                   help="which finisher runs stages 5-7. See module docstring; "
                        "they are alternatives, not sequential stages")
    p.add_argument("--sat-weight", choices=["percentile", "subject"],
                   default="percentile",
                   help="passed to uniform_noise.py: where saturation applies")
    p.add_argument("--disk-core", type=float, default=0.0,
                   help="passed to uniform_noise.py: bright-galaxy midtone "
                        "solved to this disk/core ratio. 0 = fixed midtone")
    p.add_argument("--subject-target", type=float, default=0.30,
                   help="[--finish uniform] solve the tone curve so the "
                        "subject lands this far above sky. 0 = fixed curve. "
                        "Only ever rescues a dim target, never darkens one "
                        "that already clears the bar")
    p.add_argument("--min-snr", type=float, default=6.0,
                   help="[--finish uniform] refuse to solve unless the "
                        "subject rises this many sky-sigmas above sky. Guards "
                        "against stretching pure noise up to the target — "
                        "M56/M10 at SNR 3.0 shipped black without it")
    p.add_argument("--target-noise", type=float, default=0.00833,
                   help="[--finish uniform] absolute noise target, so every "
                        "target lands on the SAME noise level regardless of "
                        "integration. 0 = measure it from this image's own "
                        "subject centre instead")
    p.add_argument("--target-scale", type=float, default=1.0,
                   help="[--finish uniform] multiply the target; >1 allows "
                        "more noise everywhere (gentler)")
    p.add_argument("--pyramid", type=int, default=4,
                   help="[--finish uniform] smoothing pyramid levels; more "
                        "lets a short stack reach a target one blur cannot")
    # Brightness-DEPENDENT core contrast. Every other knob here is global,
    # and measured against a 32-inch reference of the same field the only one
    # that widened M 8's core also cost the outskirts in proportion
    # (experiments/core_ref). These three leave everything below the pivot
    # bit-identical. Off by default.
    p.add_argument("--highlight-pivot", type=float, default=0.0,
                   help="[--finish uniform] expand contrast only ABOVE this "
                        "brightness; below it the output is unchanged. 0 = off")
    p.add_argument("--highlight-gain", type=float, default=1.0,
                   help="[--finish uniform] contrast multiplier above the "
                        "pivot. 1.0 = off")
    p.add_argument("--highlight-knee", type=float, default=0.06,
                   help="[--finish uniform] blend width above the pivot")
    p.add_argument("--highlight-centre", type=float, default=0.0,
                   help="[--finish uniform] brightness the expansion pivots "
                        "about. 0 = pivot + 0.20")
    p.add_argument("--core-hdr", type=float, default=1.0,
                   help="[--finish uniform] compress a too-bright core's "
                        "large-scale brightness above the knee; 1 = off")
    p.add_argument("--core-hdr-knee", type=float, default=0.60)
    p.add_argument("--core-hdr-sigma", type=float, default=32.0)
    p.add_argument("--core-hdr-peak", type=float, default=0.0)
    p.add_argument("--sky-colour", type=int, default=0,
                   help="make the linear sky one colour (polynomial degree; 0 = off)")
    p.add_argument("--max-mottle", type=float, default=0.0,
                   help="[--finish uniform] sparse data: cap the sky mottle the tone solve may create")
    p.add_argument("--max-hump", type=float, default=0.0,
                   help="[--finish uniform] experiment 2026-12-03: cap the fine popcorn humps (Lab L) the tone solve may create")
    p.add_argument("--tone-floor", action="store_true",
                   help="[--finish uniform] the mottle cap never leaves the subject dimmer than the fixed curve")
    p.add_argument("--star-core-colour", action="store_true",
                   help="candidate, row 19c: clipped star cores take their own edge's colour "
                        "(uniform finisher, star layer); off by default")
    p.add_argument("--sat-linear-boost", type=float, default=1.0,
                   help="candidate C15: smart (linear-light) saturation this much stronger than "
                        "the lab path's amount; 1.0 = equal (uniform finisher)")
    p.add_argument("--one-step-balance", type=float, default=0.0,
                   help="candidate, row 16: noise balance + mid band as one step (uniform "
                        "finisher; px, 60 = the mid band's edge); 0 = off")
    p.add_argument("--zone-lift-strength", type=float, default=1.0,
                   help="with --zone-lift: scale on the lift (1 = the M 31 print's gain shape)")
    p.add_argument("--zone-lift-reach", type=float, default=1.4,
                   help="with --zone-lift: the lift fades out from 1.0 to this many catalogue radii")
    p.add_argument("--zone-lift-inner", type=float, default=0.0,
                   help="with --zone-lift: no lift inside this many catalogue radii")
    p.add_argument("--zone-lift-cap", type=float, default=0.0,
                   help="with --zone-lift: the galaxy level above the sky rises at most this (0.25 = +25 pct)")
    p.add_argument("--chroma-smooth", type=float, default=0.0,
                   help="Saturation prep: colour averaged by a lightness-guided filter of this radius before "
                        "--chroma-value, the same everywhere (owner 12-12: M 8 leopard spots); 0 = off")
    p.add_argument("--chroma-value", type=float, default=0.0,
                   help="candidate (plan v2): colour noise shrunk by value before saturation, the same "
                        "everywhere (uniform finisher); 0 = off")
    p.add_argument("--starless-sharpen", type=float, default=0.0,
                   help="candidate (plan v2): whole-layer 2-8 px sharpen of the starless layer (uniform "
                        "finisher); 0 = off")
    p.add_argument("--carpet-no-dip", action="store_true",
                   help="candidate: the star layer never ends below its own local background round "
                        "stars (dark rings; uniform finisher); off by default")
    p.add_argument("--zone-lift", action="store_true",
                   help="candidate, row 24: lift the galaxy's disk on the starless layer before "
                        "the screen, in its catalogue zone placed by the plate solve "
                        "(zone_lift.py; uniform finisher); off by default")
    p.add_argument("--star-colour-scale", type=float, default=1.0,
                   help="uniform finisher: every star's colour in the star layer x this (star_chroma.scale_layer); "
                        "1.0 = off")
    p.add_argument("--star-colour-layer", action="store_true",
                   help="candidate, row 22: the star colour limit cut in the star layer "
                        "before the screen (uniform finisher); off by default")
    p.add_argument("--core-hdr-auto", action="store_true",
                   help="candidate: the core shoulder set from the photo's own brightest 3%% (uniform finisher)")
    p.add_argument("--clip-repair", action="store_true",
                   help="clipped star cores set toward white on the linear calibrated frame (clip_repair.py)")
    p.add_argument("--core-hdr-min-off", type=float, default=0.0,
                   help="the auto core shoulder takes at least this fraction off (uniform_noise --core-hdr-min-off)")
    p.add_argument("--star-restore", action="store_true",
                   help="after the final AI denoise, the stars taken back from before it (star_restore.py)")
    p.add_argument("--starless-clean", type=float, default=0.0,
                   help="the starless layer AI-denoised at this strength and despeckled before the finisher "
                        "(and its lift). 0 = off")
    p.add_argument("--subject-floor", type=float, default=0.0,
                   help="galaxy/nebula: the subject lifted to this L above the sky on the starless layer "
                        "(uniform_noise --subject-floor)")
    p.add_argument("--frame-star-floor", type=float, default=0.0,
                   help="clusters: the whole finished frame lifted until its brightest stars reach this L above "
                        "their background, before the final denoise (brightness_floor.py)")
    p.add_argument("--star-floor", type=float, default=0.0,
                   help="the brightest stars at least this L above their background (uniform_noise --star-floor)")
    p.add_argument("--star-balance", type=float, default=0.0,
                   help="stars at most this fraction of the nebula's bright level (uniform_noise --star-balance)")
    p.add_argument("--psf-match", action="store_true",
                   help="candidate: colour from PSF-matched channels in linear (protected_stretch --psf-match; off)")
    p.add_argument("--star-wing-cap", type=float, default=0.0,
                   help="candidate: star wing saturation capped at its core's + this (uniform_noise --star-wing-cap; 0 = off)")
    p.add_argument("--starless-fill-colour", type=float, default=0.0,
                   help="candidate: star spots in the starless take the sky's colour round them (uniform_noise --starless-fill-colour; 0 = off)")
    p.add_argument("--haze-relief", type=float, default=0.0,
                   help="candidate: share of each bright star's round haze handed to the star layer (uniform_noise --haze-relief; 0 = off)")
    p.add_argument("--star-curve", type=float, default=0.0,
                   help="candidate: star curve L^p fixed at p instead of tuned (uniform_noise --star-curve; 0 = off)")
    p.add_argument("--star-dr", type=float, default=0.0,
                   help="candidate, row 39: star dynamic range, asinh(k L)/asinh(k) on the whole "
                        "star layer (uniform finisher); 0 = off (default)")
    p.add_argument("--star-chroma-reach", action="store_true",
                   help="[--finish minimal] Star colour limit widens its footprint until its wing target is met")
    p.add_argument("--star-chroma-max", type=float, default=0.0,
                   help="both finishers: limit the bright stars' median wing chroma "
                        "(star_chroma.py), scaled inside stars only; 0 = off")
    # DSND Filter = Deep Sky Neural Denoiser: our own network, trained by the
    # Noise2Noise method on our own subs (code in tools/n2n). The --n2n-* names
    # are kept as aliases so earlier commands still run.
    p.add_argument("--dsnd-ckpt", "--n2n-ckpt", dest="n2n_ckpt", default="",
                   help="DSND Filter (tools/n2n) with this checkpoint in place of "
                        "GraXpert's linear denoise; empty = off")
    p.add_argument("--dsnd-whole", dest="n2n_whole", action="store_true",
                   help="apply the DSND Filter to the WHOLE image, uniformly: brightness "
                        "texture only, production's tone, level, colour and a grain target")
    p.add_argument("--dsnd-sky-only", "--n2n-sky-only", dest="n2n_sky_only",
                   action="store_true",
                   help="apply the DSND Filter to the black sky only; stars and nebula "
                        "keep GraXpert's denoise (tools/n2n/sky_blend.py)")
    p.add_argument("--dsnd-keep-grain", "--n2n-keep-grain", dest="n2n_keep_grain",
                   type=float, default=0.0,
                   help="tools/n2n/infer.py --keep-grain: put back this fraction of "
                        "the < 2 px part of what was removed")
    p.add_argument("--sky-cast-lat", type=float, default=0.0,
                   help="remove the sky's overall colour cast when the field is at least this "
                        "many degrees from the galactic plane (0 = off); near the Milky Way the "
                        "'sky' is Milky Way light whose colour is real")
    p.add_argument("--sky-neutral", type=float, default=0.0,
                   help="protected_stretch, LINEAR: equalise the channels below "
                        "this many sky sigmas above the sky, before any curve, "
                        "shift or saturation can amplify sky colour; 0 = off")
    p.add_argument("--pre-stretch-condition", "--prestretch-condition", dest="prestretch_condition",
                   type=float, default=0.0,
                   help="candidate (owner 2026-11-27): colour cleaned octave by octave 4-64 px before "
                        "the stretch (protected_stretch --chroma-octaves k), only away from the subject "
                        "when --sky-neutral-zone made a zone; 0 = off")
    p.add_argument("--pre-sat-condition", "--presat-clean", dest="presat_clean", type=float, default=0.0,
                   help="candidate (owner 2026-11-27): luminance-guided colour smoothing of the "
                        "starless layer by SNR before saturation (uniform finisher); 0 = off")
    p.add_argument("--sky-neutral-zone", type=float, default=0.0,
                   help="candidate (owner 2026-11-27, deep-sky colour noise after the stretch): "
                        "apply --sky-neutral only OUTSIDE the subject's catalogue zone x this "
                        "margin (DBE geometry, plate solve), feathered 150 px per 3640 px of frame. "
                        "No catalogue size / plate solve, or a subject filling the frame (under 35 pct "
                        "deep sky left): the pass is skipped, never applied blind. 0 = off")
    p.add_argument("--core-hdr-detail", type=float, default=1.0)
    p.add_argument("--core-hdr-auto-detail", type=float, default=-1.0,
                   help="uniform_noise --core-hdr-auto-detail: pin the auto shoulder's detail gain (-1 = fencepost curve)")
    p.add_argument("--highlight-ceiling", type=float, default=0.80,
                   help="[--finish uniform] the subject core must not exceed "
                        "this after the curve (signed-off M31/M81 peak 0.82/0.81)")

    # ── mid-band (murk) policy — BOTH finishers ───────────────────────
    # Neither finisher measured anything but the fine band, so both cut the
    # grain several-fold and left the 4-64 px mottle standing; the share of
    # sky variance there went from ~7-20% before the finisher to 53-64%
    # after it, which is the "murky noise" complaint. Ledger and numbers:
    # experiments/MURK.md
    p.add_argument("--mid-scale", type=float, default=1.0,
                   help="filter the mid band by as much as the fine band was "
                        "filtered, where mid-scale structure cannot be real. "
                        "0 = off. >1 pushes past the matched amount — a rich "
                        "star field starts losing faint stars around 2.5")
    p.add_argument("--mid-band-lo", type=float, default=4.0,
                   help="lower edge of the filtered band; the sky mottle "
                        "measures its peak at 4-8 px")
    p.add_argument("--mid-band-smooth", type=float, default=30.0,
                   help="smoothing within the band; 18 left 16-32 px almost "
                        "untouched")

    p.add_argument("--skip-starnet", action="store_true",
                   help="keep the frame whole instead of splitting stars off. "
                        "For clusters: measured, StarNet leaves 98%% of the "
                        "subject light in the starless, so the split costs "
                        "minutes and changes almost nothing")
    p.add_argument("--end-at", default="", choices=["", "stretch"],
                   help="stop after this stage and write its picture as the result (set by the pipeline map when it "
                        "ends there: the Bare reference ends at the Stretch)")
    p.add_argument("--starnet-upscale", nargs="?", const="on", default="auto", choices=["auto", "on", "off"],
                   help="StarNet node, adaptive (owner 12-07: 'go with what you recommend'): Siril 'starnet -upscale' "
                        "doubles the image first, the documented fix for very tight stars. auto = on where the field "
                        "is crowded (>= 500 bright stars per Mpx on the linear frame; starnet_rule.py), else off; "
                        "on / off = manual")
    p.add_argument("--osc-sensor", default="auto",
                   help="SPCC sensor name, or 'auto' (owner 2026-12-07): INSTRUME of the frame, else of the target's "
                        "subs (--subs-dir), else the S30 Pro's 'Sony IMX585' (pipeline/osc_sensor.py). Until 12-07 "
                        "this was 'Sony IMX662', the plain S30's sensor")
    p.add_argument("--wcs-from", type=Path, default=None,
                   help="the raw stack master this render was made from: when ASTAP cannot solve the processed "
                        "linear frame, the raw master is solved and its WCS carried over (owner 2026-12-11, M 42)")
    p.add_argument("--subs-dir", type=Path, default=None,
                   help="the target's subs folder, where --osc-sensor auto reads INSTRUME")
    p.add_argument("--osc-filter", default="auto",
                   help="SPCC filter name, or 'auto' to read the FILTER "
                        "keyword off the linear frame: IRCUT -> 'UV/IR Block', "
                        "LP -> 'ZWO Seestar LP'. Getting this wrong "
                        "miscalibrates silently, so it is worth deriving")
    p.add_argument("--colour-above-sky", type=float, default=0.0,
                   help="stretch: with --colour-preserve, colour ratios above the sky pedestal (protected_stretch)")
    p.add_argument("--colour-scale-snr", type=float, default=0.0,
                   help="stretch, candidate (owner 12-12 M 31 knots + blue outer ring): with --colour-above-sky, each "
                        "pixel's colour from the smallest smoothing scale whose colour noise is below T "
                        "(protected_stretch.adaptive_colour); 0 = off")
    p.add_argument("--gamut-knee", type=float, default=1.0,
                   help="stretch + tone + saturation: soft gamut shoulder from this share of the room (gamut.py); "
                        "1.0 = the old hard fit to white")
    p.add_argument("--sky-pct", type=float, default=40.0,
                   help="stretch: --colour-above-sky pedestal from the darkest this-%% (40 = original rule)")
    p.add_argument("--blue-gain", type=float, default=1.0,
                   help="stretch: colour bias experiment, blue above the sky pedestal x this (1.0 = off)")
    p.add_argument("--colour-preserve", type=float, default=0.0,
                   help="0..1, passed to protected_stretch: stretch luminance "
                        "and re-impose linear colour ratios. 0 = unchanged")
    p.add_argument("--reuse-split", action="store_true",
                   help="re-run only the finisher (seconds)")

    # ── from the M 31 print work (2026-10-25); every one off by default ──
    p.add_argument("--sat-rolloff", type=float, default=0.0,
                   help="[--finish uniform] ease the saturation gain off above "
                        "this L (0..1). 0 = off")
    p.add_argument("--sat-map", nargs="+", default=None, metavar="F:M",
                   help="[--finish uniform] chroma multiplier by brightness "
                        "fraction, f:m pairs; the nucleus can be paler than the "
                        "bulge. Unset = off")
    p.add_argument("--drop-stars", action="store_true",
                   help="render the STARLESS picture: after the StarNet split the "
                        "finisher gets a zero star layer (prints and reviews; off = "
                        "the album's normal render)")
    p.add_argument("--recover-keep-star-halos", action="store_true",
                   help="stage 4b option: the hand-back leaves extended light centred on a "
                        "star in the star layer (its halo). Off by default (review 2026-11-26)")
    p.add_argument("--lift-under-stars", action="store_true",
                   help="stage 9 option: the disk lift lifts only the dust under the stars (the "
                        "finisher's screened star layer taken off, then put back). Off by "
                        "default (review 2026-11-26)")
    p.add_argument("--recover-split", action="store_true",
                   help="stage 4b: hand the galaxy's extended light back from the "
                        "star layer to the starless before the finisher (M 31's red "
                        "core ring was the layer's bulge blob, a* 77, screened on)")
    p.add_argument("--line-bend", action="store_true",
                   help="the Dual-band bias (false colour) node on LP data (pipeline/line_bend.py); default off")
    p.add_argument("--no-line-bend", dest="line_bend", action="store_false",
                   help="TEST override, later on the line wins: the Dual-band bias node off for this run (12-11 M 8 "
                        "leopard test: the ASIP 2 milestone recipe = boost only, no Dual-band bias node)")
    p.add_argument("--dualband-placement", choices=["starnet", "linear"], default="starnet",
                   help="where Dual-band bias runs: starnet = today's stretched StarNet-starless placement "
                        "(unchanged); linear = read the LINEAR LP stack, own stretch/star rejection/line "
                        "extraction, HC+OC taps, and A stays linear for Tone solve's linear socket")
    p.add_argument("--dualband-boost", type=float, default=0.0,
                   help="stage 14: the pinned dual-band milestones' BOOST on the finished picture of an LP target "
                        "(pipeline/presets/dualband_boost.py; owner 2026-12-07: \"They clearly produce better photos "
                        "than our current pipeline\"); 0 = off (default), the milestones used 0.27")
    p.add_argument("--dualband-sat", type=float, default=0.875,
                   help="stage 14: all colour x this after the boost (owner 2026-12-06: 0.875)")
    p.add_argument("--dualband-hydrogen", type=float, default=1.0,
                   help="stage 14: hydrogen's colour saturation x this (owner 2026-12-11 on NGC 7000: 'reduce the red "
                        "from the hydrogen a little bit'); 1 = unchanged, oxygen untouched")
    p.add_argument("--dualband-oxygen", type=float, default=0.8,
                   help="stage 14: oxygen's strength, x the gain that matches hydrogen's 99th percentile (default 0.8 = "
                        "dualband_boost.O_BOOST; owner 2026-12-11 on NGC 7000: 'the OIII channel needs to be a bit stronger "
                        "to reach the milestone' -- ours x4.10 vs the milestone's x4.57)")
    p.add_argument("--star-gaia", action="store_true",
                   help="stage 15, node star_gaia: small stars take their Gaia DR3 colour on the finished picture "
                        "(pipeline/star_gaia.py = the milestones' gaia_star_colour.py; owner 2026-12-10: \"the stars "
                        "are not GAIA color normalized\")")
    # owner 2026-12-13 (NGC 6871 hard edges: "I'm wondering what creates them because they clearly are not real"): the
    # same off switch as --no-line-bend, so a pipeline that turns the node on can be run with it off for a split test
    p.add_argument("--no-star-gaia", dest="star_gaia", action="store_false",
                   help="stage 15 off (a pipeline's --star-gaia turned back off for this run)")
    p.add_argument("--star-gaia-cmax", type=float, default=6.5,
                   help="stage 15: the brightest star cores' colour cap (the owner's star rule 6.5; NGC 288's milestone 9)")
    p.add_argument("--final-denoise-band", type=str, default="0.6,1.2",
                   help="LEVELLED final denoise (owner 2026-12-01: \"a target range of noise to be around 0.6-1.2 "
                        "and that be what all images go towards\"): the one final pass's strength moves from "
                        "--final-denoise only as far as the sky noise (tools/noise_level.py) needs to land in this "
                        "band, between 0.30 and 0.95. Empty = fixed strength")
    p.add_argument("--wide-depth", type=float, default=0.0,
                   help="the stack's clear-frame worth (pipelines.condition passes it); scales the big-frame tone")
    p.add_argument("--wide-nebula-tone", action="store_true",
                   help="nebula class: a brighter sky/subject tone when line light covers >= WIDE_COVER of the frame")
    p.add_argument("--line-bend-clean", action="store_true",
                   help="with --line-bend: also remove the fine colour the two lines cannot explain; default off")
    p.add_argument("--dsnd-final", type=float, default=0.0,
                   help="DSND on the finished (stretched) picture, fine grain only (tools/n2n/dsnd_final.py); 0 = off")
    p.add_argument("--final-denoise", type=float, default=0.0,
                   help="stage 8: GraXpert AI denoise strength on the FINISHED "
                        "frame. 0 = off")
    p.add_argument("--highlight-rolloff", type=float, default=0.0,
                   help="the very last step: brightness above this knee eased so white lands at 0.96 "
                        "(highlight_rolloff.py; owner 2026-11-29, M 63's unclipped core rendered white). 0 = off")
    p.add_argument("--dump-finished", action="store_true",
                   help="write the finished float frame (the 2x pass, whose end steps run at 1x after the shrink)")
    p.add_argument("--highlight-top", type=float, default=0.96,
                   help="where white lands under --highlight-rolloff")
    p.add_argument("--final-denoise2", type=float, default=0.0,
                   help="stage 8b: a SECOND GraXpert AI pass on the finished frame, after --final-denoise "
                        "(owner 2026-11-29 picked it by eye over BM3D, non-local means and multiscale). 0 = off")
    p.add_argument("--final-denoise-model", default="",
                   help="GraXpert denoise model for the final denoise (experiments); empty = the Pipelines pin")
    p.add_argument("--mscale-depth", default="",
                   help="'LO,HI' subject SNR (the tone solve's, anchored): multiscale NR at full strength up to LO, "
                        "none from HI, log-linear between. Empty = always full (owner 2026-12-03: deep nebulae keep "
                        "their core detail without it -- M 42, IC 434 -- thin popcorn stacks need it)")
    p.add_argument("--depth-snr", type=float, default=-1.0,
                   help="the 1x pass's tone-depth SNR, handed to the 2x pass (internal)")
    p.add_argument("--popcorn-switch", type=float, default=0.0,
                   help="experiment 2026-12-03: the final denoise swaps GraXpert for multiscale NR when GraXpert grows "
                        "the star-free ballness by more than this factor (0 = off; the ballness is logged either way)")
    p.add_argument("--mscale-nr", type=float, default=0.0,
                   help="stage 12: multiscale noise reduction on the finished frame (multiscale_nr.py), "
                        "every class: each octave band shrunk by its own SNR. 0 = off")
    p.add_argument("--end-lift-off", action="store_true",
                   help="ignore --lum-map / --lift-under-stars: the end-of-pipeline disk lift is off "
                        "(owner 2026-11-27: retire it for the split lift, --zone-lift)")
    p.add_argument("--lum-map", nargs="+", default=None, metavar="F:G",
                   help="stage 9: luminance gain by brightness fraction, f:g "
                        "pairs — the disk lift of the accepted print, after the "
                        "denoise, stars and companions held. Unset = off")
    p.add_argument("--sharpen", type=float, default=0.0,
                   help="stage 10: luminance unsharp amount, galaxy only, stars "
                        "held (0.6 on the print). 0 = off")
    p.add_argument("--sharpen-lo", type=float, default=0.0,
                   help="> 0: band sharpen from this to --sharpen-sigma, leaving the finest grain alone (sharpen_final.py "
                        "--sigma-lo; owner 2026-12-03, M 31: 'something between' 1.5 and 2.0 -> 1.75, band 1.5-12 px)")
    p.add_argument("--sharpen-gate", type=float, default=2.5,
                   help="sharpen only what stands above this many times the local grain (sharpen_final.py "
                        "--noise-gate; 0 = the old ungated sharpen; owner 2026-12-03, M 31's noise pixels)")
    p.add_argument("--sharpen-sigma", type=float, default=3.0,
                   help="stage 10 radius in px; 1.5 does nothing on a denoised frame")
    return p


def main() -> int:
    p = build_parser()
    a = p.parse_args()
    try:                                                       # the trace's graph check: the run's REAL settings
        NT.record_args({o: getattr(a, x.dest) for x in p._actions if hasattr(a, x.dest)
                        for o in x.option_strings if o.startswith("--")})
    except Exception:                                          # noqa: BLE001 -- the trace never stops a render
        pass
    try:                                                       # each step's time, per photo (step_timer)
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        import step_timer
        _tid = a.label[:-4] if a.label.endswith("full") else a.label
        step_timer.install(_tid, "@2x" if "ss_2x" in str(a.work) else "")
    except Exception:                                          # noqa: BLE001
        pass
    if a.end_lift_off and (a.lum_map or a.lift_under_stars):
        # the plan retires the end-of-pipeline disk lift (owner 2026-11-27); the split lift
        # (--zone-lift, on the starless layer) replaces it
        print("  end-of-pipeline disk lift OFF (--end-lift-off): --lum-map / --lift-under-stars ignored")
        a.lum_map, a.lift_under_stars = None, False

    work, out = a.work, a.out
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    _tid0 = a.label[:-4] if a.label.endswith("full") else a.label
    try:
        import pipelines as _P0
        _preset0 = _P0.TARGETS[_tid0].preset
    except Exception:                                          # noqa: BLE001
        _preset0 = "galaxy"
    NT.attach_for_preset(f"{_tid0}|{a.label}|{int(t0) if 't0' in locals() else ''}", _preset0,
                         out / f"{a.label}.trace.json")
    if a.supersample:
        return supersample_render(a)
    t0 = time.time()
    if a.n2n_ckpt:
        freeze_production_tone(a, work, out)

    linear = work / f"{a.label}_denoised.fits"
    pcc = work / f"{a.label}_pcc.fits"
    stretched = work / f"{a.label}_stretched.fits"
    curve_ref = None
    starless = work / f"{a.label}_prot_starless.fits"
    stars = work / f"starmask_{a.label}_stretched.fits"
    # SPCC filter: derive from the frame unless told otherwise.
    osc_filter = a.osc_filter
    if osc_filter == "auto":
        osc_filter = "UV/IR Block"
        # Read the frame that WILL be the linear input. `linear` is only copied
        # from --input-fits further down, so in a fresh work folder it did not
        # exist yet and every LP target conditioned there got "UV/IR Block":
        # NGC 6604 and NGC 6960 on 2026-09-13 and 09-14, FILTER='LP' in both.
        filter_src = a.input_fits if a.input_fits else linear
        try:
            from astropy.io import fits as _fits
            filt = str(_fits.getheader(str(filter_src)).get("FILTER", "")).upper()
            if "LP" in filt:
                osc_filter = "ZWO Seestar LP"
            print(f"  SPCC filter from FILTER={filt!r}: {osc_filter}")
        except Exception as e:
            print(f"  SPCC filter: could not read FILTER ({e}); "
                  f"using {osc_filter}")

    osc_sensor = a.osc_sensor.replace("_", " ")         # 'Sony_IMX662' too: the app's job API takes no spaces
    if osc_sensor == "auto":
        import osc_sensor as _osc
        osc_sensor, why = _osc.for_frame(a.input_fits if a.input_fits else linear, a.subs_dir)
        print(f"  SPCC sensor: {osc_sensor} ({why})")
    # The Colour calibration node's White reference pin (src/node_settings.py pcc.white_ref, owner 2026-12-13).
    # auto/galaxy passes nothing, so Siril keeps its own default (Average Spiral Galaxy) exactly as before.
    try:
        import node_settings as _ns
        white_ref = _ns.get("pcc", "white_ref") or "auto"
    except Exception:                                    # noqa: BLE001 -- unreadable pins = the default
        white_ref = "auto"
    spcc_white = ' "-whiteref=Star, type G2(v)"' if white_ref == "sun" else ""
    subs = {"WORK": work.resolve(), "LABEL": a.label,
            "TARGET_RA": a.ra, "TARGET_DEC": a.dec,
            "OSC_SENSOR": osc_sensor, "OSC_FILTER": osc_filter, "SPCC_WHITE": spcc_white}

    if not a.reuse_split:
        if a.input_fits:
            shutil.copy2(a.input_fits, linear)
        if not linear.exists():
            raise SystemExit(f"missing linear input: {linear}")

        # ASTAP-solve the linear frame BEFORE Siril is asked to.
        #
        # Siril's `platesolve` reaches every catalogue it offers through
        # tapvizier.u-strasbg.fr, and on 2026-09-04 that host answered 403 to
        # all of them.  Siril called it "the catalogue server is unavailable"
        # and the chain died two lines below with "produced no _pcc.fits" —
        # which reads like a dead target and is a network outage.
        #
        # ASTAP uses the local D50 database, takes well under a second
        # (measured 0.3-0.8 s on m8/m31/ic4604 masters, reproducing Siril's
        # own solve on NGC 6802 to 0.00"), and Siril documents that
        # platesolve on an already-solved frame does nothing.  So this cannot
        # make the solve worse and removes the only network dependency in
        # part A.  SPCC below is unaffected either way: its Gaia DR3
        # xp_sampled spectra come from a different server.
        #
        # It is deliberately NOT fatal.  If ASTAP cannot solve the frame,
        # Siril's platesolve still runs exactly as before.
        from astap_presolve import presolve as _astap_presolve
        print("\n[1/6] Siril: platesolve + PCC (linear colour calibration)")
        if not _astap_presolve(linear, a.ra, a.dec):
            # memory "solve the raw, not the conditioned": processing never moves the geometry but can defeat the
            # solver (12-11: the fresh M 42 master solved in 0.4 s, its denoised linear frame refused)
            from astap_presolve import presolve_from_raw as _from_raw
            _raw = a.wcs_from or (a.subs_dir.parent / "output" / f"{a.subs_dir.parent.name}_master.fits"
                                  if a.subs_dir else None)
            if _raw:
                _from_raw(linear, _raw, a.ra, a.dec)
        # The same shape of problem as the presolve above, for SPCC's own
        # catalogue: Siril's default points at a `~` path it never expands on
        # Windows, so it cannot see the downloaded tiles and falls back to
        # Zenodo — which is what took out four targets on 2026-09-08 and was
        # written off as network flakiness. Setting it here means pressing
        # the button works on a fresh machine, instead of depending on a
        # command someone once typed. Cheap and silent when already correct.
        try:
            import config as _cfg
            _msg = _cfg.ensure_spcc_path()
            if _msg:
                print(f"    {_msg}")
        except Exception:                                    # noqa: BLE001
            pass
        ssf_a = work / "prot_a.ssf"
        render(PRESETS / "galaxy_protected_a.ssf", ssf_a, subs)
        # siril-cli 1.4.4 can segfault in PCC aperture photometry; the save
        # still happens, so tolerate and verify by existence — but only after
        # clearing the previous run's file, or "it exists" proves nothing.
        # See the StarNet note below: this trap already cost one silent
        # wrong render.
        pcc.unlink(missing_ok=True)
        ra = run([SIRIL_CLI, "-d", str(work.resolve()), "-s", str(ssf_a.resolve())],
                 check=False)
        # 2026-12-07: SPCC ran for months with no sensor or filter curve and nothing said so (the CLI only
        # resolves the names after spcc_list; see galaxy_protected_a.ssf). Its result is printed now, and a
        # refused spcc command stops the run instead of shipping an uncalibrated frame. Only these lines are
        # echoed: Siril's log also carries the observing site.
        alog = (ra.stdout or "") + (ra.stderr or "")
        for ln in alog.splitlines():
            if any(k in ln for k in ("SPCC will use", "Image R/G", "Image B/G", "Found a solution for color calibration",
                                     "imprecise solution", "white reference", "White reference")):
                print("  SPCC: " + ln.replace("log: ", "").strip())
        kf = re.findall(r"K([012]): ([0-9.]+)", alog)
        if kf:
            print("  SPCC white balance: " + " ".join(f"K{k} {v}" for k, v in kf[-3:]))
        bad = re.search(r"Error in line \d+ \('spcc'\)[^\n]*", alog)
        if bad:
            raise SystemExit(f"Siril SPCC refused its command ({bad.group(0).strip()}): sensor '{osc_sensor}', "
                             f"filter '{osc_filter}' -- no colour calibration, run stopped")
        if not pcc.exists():
            raise SystemExit(f"Siril part A produced no {pcc.name}")
        NT.stamp_if("pcc", "ran", f"ASTAP solve + Siril SPCC ({osc_sensor} / {osc_filter}"
                    + (", white = the Sun (G2V))" if spcc_white else ", white = average spiral galaxy)"))
        # Deconvolution has no implementation yet (owner 2026-12-10): the node is reached and
        # passes the frame through -- it stamps skipped, exactly as the ASIP 3 review recorded.
        NT.stamp_if("deconv", "skipped", "no implementation: the node passes the frame through")

        # Clipped star cores made white while linear (owner 2026-11-29: green rings round bright
        # stars on 20 photos -- the channels clip at different levels, the core's false colour is
        # spread by the colour smoothing; clip_repair.py)
        if a.clip_repair:
            print("\n[1c/6] clipped star cores made white")
            r = run([sys.executable, str(PRESETS / "clip_repair.py"), str(pcc)])
            print(r.stdout.rstrip())

        # Neutral sky everywhere, while still linear: a ~1% residual colour
        # cast (horizon glow after background extraction) becomes a 6% band
        # after a hard stretch (IC 4604's magenta bottom edge). Luminance is
        # unchanged; see sky_colour.py.
        if a.sky_colour > 0:
            print(f"\n[1a/6] sky colour made uniform (degree {a.sky_colour})")
            r = run([sys.executable, str(PRESETS / "sky_colour.py"), str(pcc),
                     "--degree", str(a.sky_colour)])
            print(r.stdout.rstrip())
            NT.stamp_if("sky_colour", "ran", f"polynomial degree {a.sky_colour}")
        else:
            NT.stamp_if("sky_colour", "skipped", "dark-sky colour off (degree 0)")

        # GraXpert AI denoise on the LINEAR data. Before the stretch because
        # that is where noise is small and near-white; afterwards it has been
        # amplified ~520x and is spatially correlated, which is when patch
        # denoisers start weaving it into filaments instead of removing it.
        pre = pcc
        gx = None
        if a.graxpert_denoise > 0 and (not a.n2n_ckpt or a.n2n_sky_only or a.n2n_whole):
            print(f"\n[1b/6] GraXpert AI denoise (strength="
                  f"{a.graxpert_denoise})")
            gx = work / f"{a.label}_pccden_gx.fits" if a.n2n_ckpt \
                else work / f"{a.label}_pccden.fits"
            gx.unlink(missing_ok=True)      # freshness, not existence

            # the model: pinned in Pipelines (data/node_settings.json denoise.ai_model), default the HIGHEST
            # installed (owner 2026-12-03), not GraXpert's network-dependent "latest"
            try:
                sys.path.insert(0, str(PRESETS.parent.parent / "src"))
                import node_settings
                lin_model = node_settings.get("denoise", "ai_model") or "latest"
            except Exception:                                       # noqa: BLE001
                lin_model = "latest"
            print(f"  model {lin_model}")

            def _den(gpu: bool):
                run([GRAXPERT, str(pre.resolve()), "-cli", "-cmd", "denoising",
                     "-strength", str(a.graxpert_denoise),
                     "-gpu", "true" if gpu else "false",
                     "-output", str(gx.resolve().with_suffix(""))]
                    + ([] if lin_model == "latest" else ["-ai_version", lin_model]),
                    timeout=3600, check=False)

            # GPU where available: 22 s vs 335 s on this box, and the outputs
            # are numerically identical (config.py GRAXPERT_GPU). Falls back
            # so a machine without a GPU is unaffected.
            _den(GRAXPERT_GPU)
            if GRAXPERT_GPU and not gx.exists():
                print("    ! GPU produced no output; retrying on CPU")
                _den(False)
            if gx.exists():
                print(f"    -> {gx.name}")
                noise_anchor(pre, gx, a.graxpert_denoise, work / f"{a.label}_noise_anchor.json")
            else:
                gx = None
                print("    ! GraXpert produced no output — continuing "
                      "without AI denoise")
        if a.n2n_ckpt:
            # Our own Noise2Noise denoiser (tools/n2n), in GraXpert's place: on
            # the calibrated LINEAR frame, with the stretch curve frozen from the
            # pre-denoise frame as for GraXpert. Fed a pre-denoised master
            # instead, the adaptive stretch steepened and amplified the remaining
            # noise straight back (NGC 246 hills 2.15 -> 2.45, 2026-11-24).
            print(f"\n[1b/6] DSND Filter ({Path(a.n2n_ckpt).name}, keep-grain "
                  f"{a.n2n_keep_grain})")
            den = work / f"{a.label}_pccden.fits"
            net = work / f"{a.label}_pccden_net.fits" if gx else den
            for f in (den, net):
                f.unlink(missing_ok=True)
            n2n = PRESETS.parent.parent / "tools" / "n2n"
            run([sys.executable, str(n2n / "infer.py"),
                 "--input", str(pre), "--output", str(net), "--ckpt", a.n2n_ckpt,
                 "--keep-grain", str(a.n2n_keep_grain)], timeout=3600)
            if not net.exists():
                raise SystemExit("N2N denoise produced no output")
            if gx:
                # the net on the black sky only; stars and nebula keep GraXpert's
                # (owner 2026-11-24: on them the net softens and shifts colour)
                r = run([sys.executable, str(n2n / "sky_blend.py"), "--input", str(pre),
                         "--net", str(net), "--base", str(gx), "--output", str(den),
                         "--mask-png", str(work / f"{a.label}_skymask.png"),
                         # the net's own colour on the sky: only its <64 px texture
                         # reaches the photo (final_blend), never its colour level
                         "--colour", "base" if a.n2n_whole else "net"]
                        + (["--whole"] if a.n2n_whole else []))
                print(r.stdout.rstrip())
                if not den.exists():
                    raise SystemExit("sky_blend produced no output")
            curve_ref = pcc
            pcc = den
            print(f"    -> {den.name}")
        elif gx is not None:
            curve_ref = pcc
            pcc = gx
        if a.n2n_ckpt:
            NT.stamp_if("denoise", "ran", "DSND linear denoise (Noise2Noise)")
        elif a.graxpert_denoise > 0 and gx is not None:
            NT.stamp_if("denoise", "ran", f"GraXpert AI denoise, strength {a.graxpert_denoise:g} (linear)")
        elif a.graxpert_denoise > 0:
            NT.stamp_if("denoise", "skipped", "GraXpert produced no output; the linear frame is unchanged")
        else:
            NT.stamp_if("denoise", "skipped", "linear AI denoise off (strength 0)")
        # A skipped denoise passes its input through: every reader of its output socket (Dual-band bias, the stretch
        # curve record) still finds the linear frame. Owner 12-12 zero-denoise test: M 8 died on a missing _pccden.
        _den_out = work / f"{a.label}_pccden.fits"
        if not _den_out.exists() and Path(pcc).exists() and Path(pcc).resolve() != _den_out.resolve():
            shutil.copy2(pcc, _den_out)
            print(f"    denoise off: {Path(pcc).name} passed through as {_den_out.name}")

        print(f"\n[2-3/6] colour smooth (sigma={a.chroma_sigma}) + "
              f"SHADOW-PROTECTED stretch (LP={a.lp_sigmas} sigma)")
        neutral_args = ["--sky-neutral", str(a.sky_neutral)]
        zone_map = None
        if a.sky_neutral > 0 and a.sky_neutral_zone > 0:
            neutral_args = ["--sky-neutral", "0"]          # unless a zone is made below
            try:
                import zone_lift
                from astropy.io import fits as _f
                h_ = _f.getheader(str(pcc))
                H_, W_ = int(h_["NAXIS2"]), int(h_["NAXIS1"])
                tid_ = a.label[:-4] if a.label.endswith("full") else a.label
                rr_, _apx, what_ = zone_lift.r_map(tid_, (H_, W_))
                if rr_ is None:
                    print(f"  neutral sky zone: none ({what_}): the pass is skipped")
                else:
                    deep = (rr_ > a.sky_neutral_zone).astype(np.float32)
                    if float(deep.mean()) < 0.35:
                        print(f"  neutral sky zone: the subject fills the frame ({100 * float(deep.mean()):.0f}% "
                              f"deep sky beyond {a.sky_neutral_zone:g} x its size): the pass is skipped")
                    else:
                        import cv2 as _cv2
                        wz = _cv2.GaussianBlur(deep, (0, 0), 150.0 * max(H_, W_) / 3640.0)
                        zp = work / f"{a.label}_sky_neutral_zone.npy"
                        np.save(str(zp), wz.astype(np.float16))
                        neutral_args = ["--sky-neutral", str(a.sky_neutral), "--sky-neutral-zone", str(zp)]
                        zone_map = zp
                        print(f"  neutral sky zone: {what_} x{a.sky_neutral_zone:g}; deep sky "
                              f"{100 * float(deep.mean()):.0f}% of the frame")
            except Exception as e:                           # noqa: BLE001
                print(f"  neutral sky zone: not made ({type(e).__name__}: {e}): the pass is skipped")
        NT.stamp_if("stretch_prep", "ran",
                    "colour smoothing / neutral sky / PSF-match settings handed to the stretch")
        r = run([sys.executable, str(PRESETS / "protected_stretch.py"),
                 str(pcc), str(stretched),
                 "--chroma-sigma", str(a.chroma_sigma),
                 *(["--psf-match"] if a.psf_match else []),
                 "--chroma-faint", str(a.chroma_faint),
                 "--luma-bm3d", str(a.luma_bm3d),
                 "--lp-sigmas", str(a.lp_sigmas),
                 "--colour-preserve", str(a.colour_preserve), "--colour-above-sky", str(a.colour_above_sky),
                 *(["--blue-gain", str(a.blue_gain)] if a.blue_gain != 1.0 else []),
                 *(["--colour-scale-snr", str(a.colour_scale_snr)] if a.colour_scale_snr > 0 else []),
                 *(["--gamut-knee", str(a.gamut_knee)] if a.gamut_knee < 1.0 else []),
                 *(["--sky-pct", str(a.sky_pct)] if a.sky_pct != 40.0 else []),
                 *neutral_args,
                 *(["--chroma-octaves", str(a.prestretch_condition)] + (["--chroma-zone", str(zone_map)] if zone_map else [])
                   if a.prestretch_condition > 0 else []),
                 "--target", str(a.target)]
                + (["--curve-from", str(curve_ref)] if curve_ref else []))
        print(r.stdout.rstrip())
        NT.stamp_if("stretch", "ran",
                    f"shadow-protected stretch, target {a.target:g}, LP {a.lp_sigmas:g} sigma")

        if a.end_at == "stretch":
            # A pipeline whose map ends at the Stretch (the Bare reference, owner 2026-12-07): the stretched frame IS
            # the picture -- no StarNet, no finisher, no final denoise run behind the map's back.
            from astropy.io import fits as _fits
            import cv2 as _cv2
            d = np.asarray(_fits.getdata(str(stretched)), dtype=np.float32)
            d = np.moveaxis(d, 0, -1)[..., ::-1] if d.ndim == 3 else np.dstack([d] * 3)
            if d.max() > 5:
                d = d / 65535.0
            final = out / f"{a.label}_protected.jpg"
            _cv2.imwrite(str(final), (np.clip(d[::-1], 0, 1) * 255 + 0.5).astype(np.uint8),      # full quality (owner 12-11)
                         [_cv2.IMWRITE_JPEG_QUALITY, 100, _cv2.IMWRITE_JPEG_SAMPLING_FACTOR, _cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
            print(f"\n[end] the map ends at the Stretch: {final.name} is the stretched frame (nothing after it ran)")
            NT.stamp_if("output", "ran", "the stretched frame written as the render (--end-at stretch)")
            NT.finish(final, fits_path=stretched)
            return 0

        if a.skip_starnet:
            # A cluster IS stars. Measured on M10: 98% of the subject light
            # stays in the starless, so the split changes almost nothing while
            # costing the single most expensive stage in the chain. Keep the
            # frame whole and hand the finisher a zero star layer — both
            # finishers screen the stars back, out = 1-(1-out)*(1-stars), and
            # screening zero is exactly the identity.
            print("\n[4/6] StarNet SKIPPED (--skip-starnet): frame kept whole, "
                  "zero star layer")
            from astropy.io import fits as _fits
            shutil.copy2(stretched, starless)
            _fits.writeto(str(stars),
                          np.zeros_like(_fits.getdata(str(stretched))),
                          overwrite=True)
            NT.stamp_if("starnet", "skipped",
                        "--skip-starnet: the class keeps the frame whole (zero star layer)")
        else:
            print("\n[4/6] Siril: StarNet split (no subsky — see part B header)")
            ssf_b = work / "prot_b.ssf"
            render(PRESETS / "galaxy_protected_b.ssf", ssf_b, subs)
            # Set StarNet's path in the script itself: the shared Siril config
            # can be rewritten without it by a parallel process (config.py).
            import config as _cfg
            if _cfg.STARNET_EXE:
                ssf_b.write_text(ssf_b.read_text(encoding="utf-8").replace(
                    "\nstarnet\n",
                    f"\nset core.starnet_exe={_cfg.STARNET_EXE}\nstarnet\n", 1),
                    encoding="utf-8")
            import starnet_rule
            if starnet_rule.decide(a.starnet_upscale, pcc if pcc.exists() else linear):
                ssf_b.write_text(ssf_b.read_text(encoding="utf-8").replace("\nstarnet\n", "\nstarnet -upscale\n", 1),
                                 encoding="utf-8")
                print("  StarNet -upscale: image doubled before the split (tight stars)")
            # DELETE the outputs first. The Siril call is check=False (its CLI
            # returns non-zero on tolerable conditions), so the only real test
            # that StarNet ran is whether the files appeared — and a stale
            # pair from a previous run passes that test while being wrong.
            # Not hypothetical: re-conditioning M 17 on a NEW drizzle master
            # silently reused the previous night's star split, so the finisher
            # screened old stars onto new sky and the result measured lag-1
            # 0.744 instead of 0.543. Nothing in the output said so.
            stale = [f for f in (starless, stars,
                                 work / f"starless_{a.label}_stretched.fits")
                     if f.exists()]
            for f in stale:
                f.unlink()
            if stale:
                print(f"    (removed {len(stale)} stale split file(s) first)")
            run([SIRIL_CLI, "-d", str(work.resolve()), "-s", str(ssf_b.resolve())],
                check=False)
            if not (starless.exists() and stars.exists()):
                raise SystemExit(
                    f"StarNet produced no {starless.name} / {stars.name}. "
                    f"The chain will NOT fall back to an older split — that "
                    f"is what this check is for.")
            NT.stamp_if("starnet", "ran", "Siril StarNet split (starless + star layer)")
    else:
        # A cached split (tools/run_pipeline's split cache) starts the finisher from files that
        # already went through these nodes.  They were not re-reached in this process; the report
        # says so rather than pretending they ran again.
        for _n, _why in (("bgext", "reused split: the background extraction is already in the cached files"),
                         ("pcc", "reused split: colour calibration already in the cached files"),
                         ("deconv", "no implementation: the node passes the frame through"),
                         ("sky_colour", "reused split: dark-sky colour already in the cached files"),
                         ("denoise", "reused split: linear denoise already in the cached files"),
                         ("stretch_prep", "reused split: stretch preparation already in the cached files"),
                         ("stretch", "reused split: the stretch already in the cached files"),
                         ("starnet", "reused split: the star split already in the cached files")):
            NT.stamp_if(_n, "skipped", _why)

    if a.recover_split and not a.skip_starnet:
        # The star layer is not only stars: on M 31, 28% of its light within
        # 400 px of the nucleus is wider than any star, and at 10-20 px the
        # layer holds L 0.55 of bulge light at a* 77 (hue 37). Screened back
        # over a starless at hue 63 that is the red ring at the core. Hand the
        # extended light back before the finisher shapes either layer.
        print("\n[4b] StarNet hand-back: the galaxy's extended light the star "
              "layer took goes back to the starless")
        _knots = None
        try:                                                     # the knot pipe (owner 2026-12-13), gate layers only
            import filter_conditioner as _FCO
            _knots = _FCO.knot_layer_for(Path(a.input_fits), a.label[:-4] if a.label.endswith("full") else a.label,
                                         work=work) if a.input_fits else None
            if _knots and _knots.name != _FCO.SAVED_KNOTS:           # keep it with the split: a cached split
                shutil.copy2(_knots, work / _FCO.SAVED_KNOTS)       # re-runs the hand-back without the conditioner
                _knots = work / _FCO.SAVED_KNOTS
            if _knots:
                print(f"  knot pipe: the Filter conditioner's knot gate layer ({_knots.name})")
        except Exception as _e:                                  # noqa: BLE001 -- the hand-back runs without it
            print(f"  knot layer not read ({type(_e).__name__}: {_e})")
        r = run([sys.executable, str(PRESETS / "split_recover.py"), str(work), a.label,
                 "--suffix", "recovered", "--report-dir", str(work)]
                + (["--keep-star-halos"] if a.recover_keep_star_halos else [])
                + (["--knots", str(_knots)] if _knots else []))
        print(r.stdout.rstrip())
        starless = work / f"{a.label}_prot_starless_recovered.fits"
        stars = work / f"starmask_{a.label}_stretched_recovered.fits"
        if not (starless.exists() and stars.exists()):
            raise SystemExit("split_recover produced no recovered pair")
        NT.stamp_if("handback", "ran", "extended light handed back from the star layer"
                    + (" + the knot gate's H-alpha knots (knot pipe from Filter conditioner)" if _knots else ""))
    else:
        NT.stamp_if("handback", "skipped",
                    "off for this target" if not a.recover_split else
                    "--skip-starnet: there is no star layer to hand back from")

    if a.drop_stars:
        # The starless picture (owner 2026-11-25, M 42): the finisher gets an all-zero
        # star layer, so the photo is the starless layer with the album's own tone,
        # colour and core treatment. Screening zero is the identity (see --skip-starnet).
        from astropy.io import fits as _fits
        zero = work / f"starmask_{a.label}_zero.fits"
        _fits.writeto(str(zero), np.zeros_like(_fits.getdata(str(stars))), overwrite=True)
        stars = zero
        print("\n[4c] stars dropped: the finisher renders the starless layer alone")

    level_stars = None
    if a.star_reduce > 0 and not a.drop_stars:
        # Star reduction (owner 2026-11-25, LOOK_PLAN phase 1): only the star layer,
        # before it is screened back, so the starless subject is never touched.
        reduced = work / f"starmask_{a.label}_reduced.fits"
        rr = run([sys.executable, str(PRESETS / "star_reduce.py"), str(stars), str(reduced),
                  "--target-pct", str(a.star_reduce)])
        print("\n[4d] " + (rr.stdout or "").strip(), flush=True)
        if not reduced.exists():
            raise SystemExit("star_reduce produced no layer")
        level_stars = stars
        stars = reduced

    if a.starless_clean > 0 and a.finish == "uniform" and not a.skip_starnet:
        # owner 2026-11-29 (dim subjects, "anything we can do for them in the star nebulosity split?"):
        # the starless layer cleaned BEFORE the finisher lifts it -- an AI denoise on the nebulosity alone
        # (no stars in it to protect) and StarNet's leftover specks out -- so the lift raises the subject,
        # not the noise and the specks (the first lift made fake stars and clumps from exactly those)
        print(f"\n[4e] starless layer cleaned before the lift (AI denoise {a.starless_clean} + despeckle)")
        sc = work / f"{a.label}_prot_starless_clean"
        r = run([sys.executable, str(PRESETS / "final_denoise.py"), str(starless), str(sc),
                 "--strength", str(a.starless_clean)], timeout=3600)
        print(r.stdout.rstrip())
        if sc.with_suffix(".fits").exists():
            sd = work / f"{a.label}_prot_starless_clean_ds.fits"
            r = run([sys.executable, str(PRESETS / "despeckle.py"), str(sc.with_suffix(".fits")), str(sd)])
            print(r.stdout.rstrip())
            if sd.exists():
                starless = sd

    # The Stretch node's RECORDED curve travels beside the stretched frame.  A split reused from the cache
    # predates the record; rebuild it from that split's own pcc / stretched frames so Tone solve's linear
    # socket still converts A with the curve this picture actually got.
    curve_json = Path(str(stretched) + ".curve.json")
    _curve_src = pcc if pcc.exists() else work / f"{a.label}_pccden.fits"
    if not curve_json.exists() and _curve_src.exists() and stretched.exists():
        try:
            from astropy.io import fits as _f
            import protected_stretch as _PS
            ref = np.asarray(_f.getdata(str(_curve_src)), np.float32)
            app = np.asarray(_f.getdata(str(work / f"{a.label}_pccden.fits")), np.float32) \
                if (work / f"{a.label}_pccden.fits").exists() else ref
            ref = ref.mean(0) if ref.ndim == 3 else ref
            app = app.mean(0) if app.ndim == 3 else app
            _c, _lo, _mid, _med, _mad = _PS.build_curve(np.clip(ref, 0, None), 0.2,
                                                         level_ref=np.clip(app, 0, None))
            curve_json.write_text(json.dumps({"lo": float(_lo), "mid": float(_mid), "target": 0.2,
                                              "med": float(_med), "mad": float(_mad), "colour_preserve": 1.0,
                                              "lp_sigmas": float(a.lp_sigmas), "version": 1,
                                              "source": "rebuilt from the reused split"}, indent=1) + "\n",
                                   encoding="utf-8", newline="\n")
            print(f"  stretch curve recorded from the reused split: lo {_lo:.6f} mid {_mid:.6f}")
        except Exception as e:                                    # noqa: BLE001 -- a missing record is not fatal
            print(f"  stretch curve not recorded ({type(e).__name__}: {e})")
    dualband_dab = None
    dualband_linear = None
    if a.line_bend and not a.skip_starnet:
        # The Dual-band bias / false colour node (owner 2026-11-30..12-01; pipeline/line_bend.py): LP data only.
        # v25: its colour change is computed here and added by the FINISHER to the finished starless picture just
        # before the stars go back -- the point tools/dualband_tuner.py shows, so the tuner and the render agree
        # (applied to the linear starless, the finisher's saturation multiplied it x1.56). Default OFF.
        if a.dualband_placement == "linear":
            # Owner 2026-12-10: A stays LINEAR on its pipe; Tone solve converts it through the Stretch node's
            # recorded curve and its own curve.  The node reads the LINEAR LP stack and does its own stretch,
            # star rejection and line extraction; its HC / OC taps are linear channels.
            A = work / f"{a.label}_dualband_A.fits"
            if _dualband_reused(a, work, A, "linear"):
                dualband_linear = A
            else:
              A.unlink(missing_ok=True)
              print("\n[4f] dual-band bias: LINEAR placement (own stretch + star rejection from the LP stack; "
                    "A stays linear for the tone solve's linear socket)")
              r = run([sys.executable, "-c",
                     "import sys,json;sys.path.insert(0,sys.argv[1]);import line_bend as LB;"
                     "print(json.dumps(LB.linear_placement(sys.argv[2],sys.argv[3],sys.argv[4],t=0.3,"
                     "reference_stretch=sys.argv[5])))",
                     str(PRESETS.parent), str(work), a.label, str(A),
                     str(work / f"starless_{a.label}_stretched.fits")], timeout=3600, check=False)
              # every line the node prints (its own proof lines, e.g. which star removal it used), then its result
              # JSON trimmed -- the old [-600:] cut kept only the JSON's tail and hid the proof lines (12-12)
              _out = (r.stdout or "").strip().splitlines()
              for _ln in _out[:-1]:
                  print(_ln, flush=True)
              if _out:
                  print(_out[-1][-600:], flush=True)
              if A.exists():
                  dualband_linear = A
                  _dualband_stamp(work, A, "linear")
        else:
            dab = work / f"{a.label}_dualband_pack.npz"
            if _dualband_reused(a, work, dab, "starnet"):
                dualband_dab = dab
            else:
                dab.unlink(missing_ok=True)
                r = run([sys.executable, str(PRESETS.parent / "line_bend.py"), str(work), a.label, "--dab", str(dab)])
                print("\n[4f] dual-band bias: " + (r.stdout or "").strip()[-400:], flush=True)
                if dab.exists():
                    dualband_dab = dab
                    _dualband_stamp(work, dab, "starnet")
        if dualband_linear is not None or dualband_dab is not None:
            NT.stamp_if("dual_band", "ran", "Dual-band bias / false-colour node on the LP data")
        else:
            NT.stamp_if("dual_band", "skipped", "line-bend ran but found no usable LP line data")
    else:
        NT.stamp_if("dual_band", "skipped",
                    "off for this target" if not a.line_bend else
                    "--skip-starnet: the false-colour node needs the star split")

    if a.wide_nebula_tone and not a.skip_starnet and a.sky_target <= 0.05 + 1e-9:
        # BIG-FRAME NEBULAE get a brighter tone (owner 2026-12-01, after an NGC 6871 sweep of sky 0.05..0.14:
        # "0.11 seems like the limit before noise creeps in. Maybe do 0.1 ... You could do it for all big
        # frame nebula"; "I'm willing to sacrifice some sky darkness if it means nebula get to shine").
        # "Big frame" is MEASURED: line light above its noise over >= WIDE_COVER of the frame.
        r = run([sys.executable, str(PRESETS.parent / "line_bend.py"), str(work), a.label, "--coverage",
                 "--linear-denoise", str(a.graxpert_denoise)])
        try:
            cov = float(json.loads((r.stdout or "").strip().splitlines()[-1])["line_coverage"])
        except Exception:                                                   # noqa: BLE001
            cov = 0.0
        # ...and by DEPTH (owner 2026-12-01, NGC 7000 at 21 clear frames: "for a lesser integration time
        # image, I think 0.10 is maybe a bit too much and reveals some weird stuff like the blue stars being
        # too strong"; NGC 6871 at 655 took 0.10 well). Full step from WIDE_DEPTH_FULL clear frames, none
        # at WIDE_DEPTH_NONE, log-linear between; unknown depth (0) takes the full step.
        f = 1.0
        if a.wide_depth > 0:
            f = float(np.clip(np.log(a.wide_depth / WIDE_DEPTH_NONE) / np.log(WIDE_DEPTH_FULL / WIDE_DEPTH_NONE), 0, 1))
        if cov >= WIDE_COVER:
            a.sky_target = a.sky_target + f * (WIDE_SKY - a.sky_target)
            a.subject_target = a.subject_target + f * (WIDE_SUBJECT - a.subject_target)
        print(f"\n[4g] big-frame nebula tone: line coverage {cov:.0%} "
              + (f">= {WIDE_COVER:.0%}, depth {a.wide_depth:.0f} clear frames -> {f:.0%} of the step: "
                 f"sky {a.sky_target:.3f}, subject +{a.subject_target:.3f}" if cov >= WIDE_COVER
                 else f"< {WIDE_COVER:.0%}: class tone kept"), flush=True)

    # The owner's milestone anchors the sky (owner 2026-12-12: "ASIP 3 is constantly brighter than many other
    # things ... I feel like it should match more towards the milestone sky brightness"). The milestone's measured
    # sky level (data/milestone_sky.json, tools/milestone_sky.py) replaces the class default and the big-frame
    # lift; a target without a milestone keeps them. Off with --no-milestone-sky (and absent data = no change).
    if not a.no_milestone_sky:
        try:
            _ms = json.loads((PRESETS.parents[1] / "data" / "milestone_sky.json").read_text(encoding="utf-8"))
            _tid = a.label[:-4] if a.label.endswith("full") else a.label
            _e = _ms.get("targets", {}).get(_tid)
            if _e:
                print(f"  sky from the milestone: L {_e['sky_L']:.1f} -> sky target {_e['sky_target']:.3f} "
                      f"(was {a.sky_target:.3f})", flush=True)
                a.sky_target = float(_e["sky_target"])
        except (OSError, ValueError, KeyError) as _err:
            print(f"  milestone sky not applied ({type(_err).__name__})", flush=True)

    # NODE TRACE (owner 2026-12-10): the finisher's star-layer and tone/colour nodes are all
    # reached by the finisher call below.  Each stamps with what it actually did for this image
    # (a setting that is off still stamps, as skipped: the node was reached).
    if a.finish == "uniform":
        _carpet = float(getattr(a, "star_carpet", 1.0))
        # 12-12: the node's no-dip half (--carpet-no-dip: no star-layer pixel below its local background, no dark
        # rings) runs on every plan render; the stamp used to count the gain half only and read "off" (ASIP 3 audit)
        _nodip = bool(getattr(a, "carpet_no_dip", False))
        NT.stamp_if("carpet", "ran" if (_carpet < 1.0 or _nodip) else "skipped",
                    ", ".join(x for x in ((f"star-layer carpet gain {_carpet:g}" if _carpet < 1.0 else ""),
                                          ("no dip round stars" if _nodip else "")) if x) or
                    "star-layer carpet gain 1.0 (off)")
        NT.stamp_if("star_limit", "ran" if a.star_chroma_max > 0 else "skipped",
                    f"bright-star wing chroma limit {a.star_chroma_max:g}" if a.star_chroma_max > 0 else
                    "no star colour limit")
        NT.stamp_if("colour_bias", "skipped", "no implementation: the node passes the frame through")
        _sd = a.star_dr > 0 or a.star_balance > 0 or a.star_curve > 0
        NT.stamp_if("star_dr", "ran" if _sd else "skipped",
                    "star dynamic-range / balance curve" if _sd else "no star dynamic-range setting")
        NT.stamp_if("tone", "ran", f"tone solve -> black {a.tone_black:g}, midtone {a.tone_midtone:g}")
        _bo = a.core_hdr < 1.0 or a.core_hdr_peak > 0 or a.core_hdr_auto
        NT.stamp_if("blowout", "ran" if _bo else "skipped",
                    "core HDR shoulder" if _bo else "core HDR off (1.0)")
        NT.stamp_if("haze_relief", "ran" if a.haze_relief > 0 else "skipped",
                    f"haze relief {a.haze_relief:g}" if a.haze_relief > 0 else "haze relief off")
        _sp = a.presat_clean > 0 or a.chroma_value > 0 or a.chroma_smooth > 0
        NT.stamp_if("sat_prep", "ran" if _sp else "skipped",
                    "pre-saturation colour conditioner" if _sp else "no pre-saturation conditioner")
        _sat = a.saturation != 1.0 or bool(a.sat_map)
        NT.stamp_if("saturation", "ran" if _sat else "skipped",
                    f"saturation x{a.saturation:g}" if _sat else "saturation 1.0 (off)")
        NT.stamp_if("starless_sharpen", "ran" if a.starless_sharpen > 0 else "skipped",
                    f"starless sharpen {a.starless_sharpen:g}" if a.starless_sharpen > 0 else
                    "starless sharpen off")
    else:
        NT.stamp_if("minimal", "ran", "minimal finisher (fixed curve, no noise solver)")
        _sc = a.star_chroma_max > 0
        NT.stamp_if("starcolour", "ran" if _sc else "skipped",
                    f"bright-star colour limit {a.star_chroma_max:g}" if _sc else "no star colour limit")
    # owner 2026-12-11 ("For PNG that is great because we want better pictures"): the finished picture is handed
    # from step to step as a lossless PNG. Three steps re-saved a JPEG over a JPEG (DSND final, Gaia star colour,
    # dual-band boost), and each re-save stacked its own 8x8 / 16x16 boxes round the stars in the sky. The ONE JPEG
    # is written at [out] below.
    final = out / f"{a.label}_protected.png"
    if a.finish == "uniform":
        print("\n[5-7/7] solved tone curve + soft stars + level + "
              "uniform-noise balance")
        cmd = [sys.executable, str(PRESETS / "uniform_noise.py"),
               str(starless), str(stars), str(final),
               *(["--dualband-dab", str(dualband_dab)] if dualband_dab is not None else []),
               *(["--linear-input", str(dualband_linear), "--linear-ref", str(pcc),
                  "--stretch-curve", str(stretched) + ".curve.json"] if dualband_linear is not None else []),
               "--black", str(a.tone_black),
               "--midtone", str(a.tone_midtone),
               "--sky-target", str(a.sky_target),
               "--saturation", str(a.saturation),
               "--sat-space", a.sat_space,
               "--smooth-sigma", str(a.smooth_sigma),
               "--subject-target", str(a.subject_target),
               "--disk-core", str(a.disk_core),
               "--sat-weight", a.sat_weight,
               "--min-snr", str(a.min_snr),
               "--snr-anchor", str(_anchor(work, a.label, "snr")),
               "--target-noise", str(a.target_noise),
               "--colour-preserve", str(a.colour_preserve),
               "--target-scale", str(a.target_scale),
               "--pyramid", str(a.pyramid),
               "--mid-scale", str(a.mid_scale),
               "--mid-band-lo", str(a.mid_band_lo),
               "--mid-band-smooth", str(a.mid_band_smooth),
               "--highlight-ceiling", str(a.highlight_ceiling),
               "--highlight-pivot", str(a.highlight_pivot),
               "--highlight-gain", str(a.highlight_gain),
               "--highlight-knee", str(a.highlight_knee),
               "--highlight-centre", str(a.highlight_centre),
               "--core-hdr", str(a.core_hdr),
               "--core-hdr-knee", str(a.core_hdr_knee),
               "--core-hdr-sigma", str(a.core_hdr_sigma),
               "--core-hdr-peak", str(a.core_hdr_peak),
               "--max-mottle", str(a.max_mottle),
               "--max-hump", str(a.max_hump),
               *(["--tone-floor"] if a.tone_floor else []),
               "--star-chroma-max", str(a.star_chroma_max),
               "--core-hdr-detail", str(a.core_hdr_detail),
               "--core-hdr-auto-detail", str(a.core_hdr_auto_detail),
               *(["--star-colour-layer"] if a.star_colour_layer else []),
               *(["--star-colour-scale", str(a.star_colour_scale)] if a.star_colour_scale < 1.0 else []),
               *(["--gamut-knee", str(a.gamut_knee)] if a.gamut_knee < 1.0 else []),
               *(["--star-dr", str(a.star_dr)] if a.star_dr > 0 else []),
               *(["--star-balance", str(a.star_balance)] if a.star_balance > 0 else []),
               *(["--star-curve", str(a.star_curve)] if a.star_curve > 0 else []),
               *(["--haze-relief", str(a.haze_relief)] if a.haze_relief > 0 else []),
               *(["--starless-fill-colour", str(a.starless_fill_colour)] if a.starless_fill_colour > 0 else []),
               *(["--star-wing-cap", str(a.star_wing_cap)] if a.star_wing_cap > 0 else []),
               *(["--star-floor", str(a.star_floor)] if a.star_floor > 0 else []),
               *(["--subject-floor", str(a.subject_floor)] if a.subject_floor > 0 else []),
               *(["--core-hdr-min-off", str(a.core_hdr_min_off)] if a.core_hdr_min_off > 0 else []),
               *(["--core-hdr-auto"] if a.core_hdr_auto else []),
               *(["--one-step-balance", str(a.one_step_balance)] if a.one_step_balance > 0 else []),
               *(["--sat-linear-boost", str(a.sat_linear_boost)] if a.sat_linear_boost != 1.0 else []),
               *(["--star-core-colour"] if a.star_core_colour else []),
               *(["--presat-clean", str(a.presat_clean)] if a.presat_clean > 0 else []),
               *(["--carpet-no-dip"] if a.carpet_no_dip else []),
               *(["--chroma-smooth", str(a.chroma_smooth)] if a.chroma_smooth > 0 else []),
               *(["--chroma-value", str(a.chroma_value)] if a.chroma_value > 0 else []),
               *(["--starless-sharpen", str(a.starless_sharpen)] if a.starless_sharpen > 0 else []),
               "--sat-rolloff", str(a.sat_rolloff),
               "--stage-dir", str(work / "stages")]
        shutil.rmtree(work / "stages", ignore_errors=True)   # no stale step from a past run
        if a.zone_lift:
            try:
                import zone_lift
                from astropy.io import fits as _f
                h_ = _f.getheader(str(starless))
                tid_ = a.label[:-4] if a.label.endswith("full") else a.label
                rr_, a_px, what_ = zone_lift.r_map(tid_, (int(h_["NAXIS2"]), int(h_["NAXIS1"])))
                if rr_ is None:
                    print(f"  zone lift: not applied ({what_})")
                else:
                    zp = work / f"{a.label}_zone_r.npy"
                    np.save(str(zp), rr_[::-1].copy())          # picture rows, as the finisher loads
                    cmd += ["--zone-lift-r", str(zp), "--zone-lift-a", f"{a_px:.1f}",
                            "--zone-lift-strength", str(a.zone_lift_strength),
                            "--zone-lift-reach", str(a.zone_lift_reach),
                            "--zone-lift-inner", str(a.zone_lift_inner),
                            "--zone-lift-cap", str(a.zone_lift_cap)]
                    print(f"  zone lift: {what_}")
            except Exception as e:                           # noqa: BLE001
                print(f"  zone lift: not applied ({type(e).__name__}: {e})")
        if a.sat_map:
            cmd += ["--sat-map"] + list(a.sat_map)
        if level_stars is not None:
            cmd += ["--level-stars", str(level_stars)]
        if sky_cast_on(a):
            cmd += ["--sky-grey"]
        if a.final_denoise > 0 or a.lum_map or a.sharpen > 0 or a.mscale_nr > 0 or a.dump_finished:
            # the later stages work on the finished frame at float precision
            cmd += ["--dump-fits", str(work / f"{a.label}_finished.fits")]
        if a.lift_under_stars and a.lum_map:
            cmd += ["--dump-stars-fits", str(work / f"{a.label}_stars_screened.fits")]
    else:
        print("\n[5-6/6] one tone curve + soft stars + one level shift")
        cmd = [sys.executable, str(PRESETS / "minimal_finish.py"),
               str(starless), str(stars), str(final),
               "--black", str(a.tone_black),
               "--midtone", str(a.tone_midtone),
               "--star-blur", str(a.star_blur),
               "--star-scale", str(a.star_scale), "--star-push", str(a.star_push),
               "--star-push-sky", str(a.star_push_sky),
               "--scale", str(a.finish_scale),
               "--sky-target", str(a.sky_target),
               "--saturation", str(a.saturation),
               "--smooth", str(a.smooth),
               "--smooth-sigma", str(a.smooth_sigma),
               "--smooth-bm3d", str(a.smooth_bm3d),
               "--mask-mode", a.mask_mode,
               "--mid-scale", str(a.mid_scale),
               "--mid-band-lo", str(a.mid_band_lo),
               "--mid-band-smooth", str(a.mid_band_smooth),
               "--star-chroma-max", str(a.star_chroma_max),
               *(["--star-chroma-reach"] if a.star_chroma_reach else []),
               "--dump-presmooth", str(out / f"{a.label}_presmooth.jpg"),
               "--stage-dir", str(work / "stages")]
        shutil.rmtree(work / "stages", ignore_errors=True)   # no stale step from a past run
        if a.mscale_nr > 0 or a.final_denoise > 0 or a.dump_finished:
            cmd += ["--dump-fits", str(work / f"{a.label}_finished.fits")]
    r = run(cmd)
    print(r.stdout.rstrip())
    NT.stamp_if("recombine", "ran",
                "stars screened back onto the starless layer" if not a.drop_stars else
                "zero star layer: screening is the identity (--drop-stars)")
    if a.finish == "uniform":
        _sc = a.star_chroma_max > 0
        NT.stamp_if("starcolour", "ran" if _sc else "skipped",
                    f"bright-star colour limit {a.star_chroma_max:g}" if _sc else "no star colour limit")
    dl = next((x for x in (r.stdout or "").splitlines() if x.startswith("tone-depth:")), None)
    if dl and a.depth_snr < 0:
        a.depth_snr = float(dl.split()[2])

    # ── stages 8-10: after the finisher, each on the previous stage's float
    # frame, each writing the shipped JPEG so the last one that runs wins ──
    if ((a.finish == "uniform" and (a.final_denoise > 0 or a.lum_map or a.sharpen > 0 or a.mscale_nr > 0))
            or (a.finish != "uniform" and (a.final_denoise > 0 or a.mscale_nr > 0))):
        # (clusters too, since 2026-11-29: the minimal finisher dumps its float frame for the final denoise)
        current = work / f"{a.label}_finished.fits"
        if not current.exists():
            raise SystemExit(f"finisher wrote no {current.name} for the later stages")
        if a.frame_star_floor > 0:
            # clusters (owner 2026-11-29: cluster and stars too dim on ~20 photos): the whole frame lifted
            # to the star line, sky level kept, BEFORE the final denoise so it cleans what the lift raised
            print(f"\n[7b/10] brightness floor (stars at least L {a.frame_star_floor:g} above their background)")
            bf = work / f"{a.label}_finished_bf"
            r = run([sys.executable, str(PRESETS / "brightness_floor.py"), str(current), str(bf),
                     "--star-floor", str(a.frame_star_floor), "--jpg", str(final)])
            print(r.stdout.rstrip())
            current = bf.with_suffix(".fits")
        if a.final_denoise > 0:
            print(f"\n[8/10] GraXpert AI denoise on the finished frame "
                  f"(strength={a.final_denoise})")
            dn = work / f"{a.label}_finished_dn"
            r = run([sys.executable, str(PRESETS / "final_denoise.py"), str(current), str(dn),
                     "--strength", str(a.final_denoise), "--jpg", str(final)]
                    + (["--level-band", a.final_denoise_band] if a.final_denoise_band else [])
                    + (["--stars", str(stars), "--popcorn-switch", str(a.popcorn_switch)]
                       if not a.skip_starnet and Path(stars).exists() else [])
                    + (["--ai-model", a.final_denoise_model] if a.final_denoise_model else []),
                    timeout=3600)
            print(r.stdout.rstrip())
            current = dn.with_suffix(".fits")
            if a.final_denoise2 > 0:
                print(f"\n[8b/10] GraXpert AI denoise, second pass (strength={a.final_denoise2})")
                dn2 = work / f"{a.label}_finished_dn2"
                r = run([sys.executable, str(PRESETS / "final_denoise.py"), str(current), str(dn2),
                         "--strength", str(a.final_denoise2), "--jpg", str(final)], timeout=3600)
                print(r.stdout.rstrip())
                current = dn2.with_suffix(".fits")
        in_2x_pass = a.supersample is None and "ss_2x" in str(work)
        if a.final_denoise > 0:
            NT.stamp_if("final_denoise", "ran",
                        f"GraXpert AI denoise on the finished frame, strength {a.final_denoise:g}")
        else:
            NT.stamp_if("final_denoise", "skipped", "final AI denoise off (strength 0)")
        if a.star_restore and a.final_denoise > 0 and not in_2x_pass and not a.skip_starnet \
                and (work / f"{a.label}_finished.fits").exists() and Path(stars).exists():
            # owner 2026-11-29: "stars too dim" -- the final AI passes soften every peak (~14 L lost)
            print("\n[8c/10] stars taken back from before the final denoise")
            rs = work / f"{a.label}_finished_rs"
            r = run([sys.executable, str(PRESETS / "star_restore.py"), str(current),
                     str(work / f"{a.label}_finished.fits"), str(stars), str(rs), "--jpg", str(final)])
            print(r.stdout.rstrip())
            current = rs.with_suffix(".fits")
        if a.highlight_rolloff > 0 and current.exists() and not in_2x_pass:
            hr = work / f"{a.label}_finished_hr"
            r = run([sys.executable, str(PRESETS / "highlight_rolloff.py"), str(current), str(hr),
                     "--knee", str(a.highlight_rolloff), "--top", str(a.highlight_top), "--jpg", str(final)]
                    + (["--stars", str(stars)] if not a.skip_starnet and Path(stars).exists() else []))
            print(r.stdout.rstrip())
            current = hr.with_suffix(".fits")
        if a.lum_map:
            print("\n[9/10] disk lift (luminance only, stars and companions held)")
            lf = work / f"{a.label}_finished_lift"
            r = run([sys.executable, str(PRESETS / "disk_lift.py"), str(current), str(lf),
                     "--map"] + list(a.lum_map) + ["--jpg", str(final)]
                    + (["--screened-stars", str(work / f"{a.label}_stars_screened.fits")]
                       if a.lift_under_stars else []))
            print(r.stdout.rstrip())
            current = lf.with_suffix(".fits")
        if a.sharpen > 0:
            print(f"\n[10/10] luminance sharpen (amount {a.sharpen}, sigma "
                  f"{a.sharpen_sigma}), galaxy only, stars held")
            sh = work / f"{a.label}_finished_sharp"
            r = run([sys.executable, str(PRESETS / "sharpen_final.py"), str(current), str(sh),
                     "--amount", str(a.sharpen), "--sigma", str(a.sharpen_sigma),
                     "--noise-gate", str(a.sharpen_gate), "--sigma-lo", str(a.sharpen_lo), "--jpg", str(final)])
            print(r.stdout.rstrip())
            current = sh.with_suffix(".fits")
    # always reachable: a class whose later-stage block never runs still reaches the node
    NT.stamp_if("final_denoise", "ran" if a.final_denoise > 0 else "skipped",
                f"GraXpert AI denoise on the finished frame, strength {a.final_denoise:g}" if a.final_denoise > 0
                else "final AI denoise off (strength 0)")
    NT.stamp_if("sharpen", "ran" if a.sharpen > 0 else "skipped",
                f"luminance unsharp {a.sharpen:g} (stars held)" if a.sharpen > 0 else "sharpen off")
    if a.mscale_nr > 0:
        # stage 12 (owner 2026-11-29, the album review: noise on every photo): the 2-32 px murk and
        # the sky's colour wander, each band shrunk by its own SNR -- every class, the last step
        current = work / f"{a.label}_finished.fits" if a.finish != "uniform" else current
        ms = a.mscale_nr
        if a.mscale_depth and a.depth_snr >= 0:
            # DEPTH (owner 2026-12-03): the multiscale step measures its noise over the frame's darker half, which in a
            # frame-filling deep nebula is nebula -- M 42's compressed core detail (2-8 px) was shrunk as noise, 0.54 ->
            # 0.21; without it 0.57. Thin stacks (the popcorn photos, SNR ~4-10) need it after the linear pass.
            lo, hi = (float(x) for x in a.mscale_depth.split(","))
            f = float(np.clip(np.log(hi / max(a.depth_snr, 1e-6)) / np.log(hi / lo), 0, 1))
            ms = round(a.mscale_nr * f, 3)
            print(f"\n[12] multiscale depth rule: subject SNR {a.depth_snr:.1f} (full <= {lo:g}, none >= {hi:g}) "
                  f"-> strength {ms}")
        if a.mscale_depth and ms > 0.01:
            # FRAME-FILLING (owner 2026-12-03, NGC 7000: "denoised too much ... lost details"; without the step "brings
            # back that white puffy cloud"): there the darker half it measures noise over IS nebula, whatever the depth.
            # Measured as the big-frame rule measures it (line light above its noise, anchored to the 0.40 fit).
            r_cov = run([sys.executable, str(PRESETS.parent / "line_bend.py"), str(work), a.label, "--coverage",
                         "--linear-denoise", str(a.graxpert_denoise)])
            try:
                cov_ms = float(json.loads((r_cov.stdout or "").strip().splitlines()[-1])["line_coverage"])
            except Exception:                                               # noqa: BLE001
                cov_ms = 0.0
            if cov_ms >= WIDE_COVER:
                print(f"  multiscale: line coverage {cov_ms:.0%} >= {WIDE_COVER:.0%} -- a frame-filling nebula, its noise "
                      f"estimate would be nebula: off")
                ms = 0.0
        if ms <= 0.01:
            print("  multiscale noise reduction skipped: a deep or frame-filling photo (its detail sits at the noise "
                  "level it measures)")
        elif current.exists():
            print(f"\n[12] multiscale noise reduction (strength {ms})")
            mn = work / f"{a.label}_finished_mnr"
            r = run([sys.executable, str(PRESETS / "multiscale_nr.py"), str(current), str(mn),
                     "--strength", str(ms), "--jpg", str(final)])
            print(r.stdout.rstrip())
        else:
            print(f"  multiscale noise reduction skipped: no {current.name}")
    if a.mscale_nr > 0:
        if ms <= 0.01:
            NT.stamp_if("mscale_nr", "skipped", "depth/frame-filling rule set the strength to 0")
        elif current.exists():
            NT.stamp_if("mscale_nr", "ran", f"multiscale noise reduction, strength {ms:g}")
        else:
            NT.stamp_if("mscale_nr", "skipped", "no finished frame to reduce")
    else:
        NT.stamp_if("mscale_nr", "skipped", "multiscale noise reduction off (0)")
    _dsnd_ran = ""
    if a.dsnd_final > 0 and Path(final).exists():
        # owner 2026-12-04: "DSND needs to be added after pretty much everything is finished as it is going to be a
        # denoiser operating on stretched data" -- it replaces the final AI denoise (the popcorn maker)
        print(f"\n[13] DSND (stretched data, fine grain only, strength {a.dsnd_final})")
        # a kept work folder (ASIP_KEEP_WORK=1) holds DSND's input and output: DSND writes in place and the Gaia star
        # colour step changes the picture after it, so the denoiser-detail sensor (tools/denoise_detail.py, owner
        # 2026-12-12 "make sure they are not taking detail away") had no before/after pair for this node
        _keep_dsnd = os.environ.get("ASIP_KEEP_WORK") == "1"
        if _keep_dsnd:
            shutil.copy2(final, work / f"{a.label}_predsnd.png")
        r = run([sys.executable, str(PRESETS.parent.parent / "tools" / "n2n" / "dsnd_final.py"), str(final), str(final),
                 "--strength", str(a.dsnd_final)], timeout=3600)
        print(r.stdout.rstrip())
        if _keep_dsnd and r.returncode == 0:
            shutil.copy2(final, work / f"{a.label}_postdsnd.png")
        _dsnd_ran = (f"DSND final on the finished stretched picture, fine grain only, strength {a.dsnd_final:g}"
                     if r.returncode == 0 else f"DSND final FAILED (exit {r.returncode}): the picture kept its grain")
    prod = out / f"{a.label}_protected_production.jpg"
    mask = work / f"{a.label}_skymask.png"
    if a.n2n_ckpt and (a.n2n_sky_only or a.n2n_whole) and prod.exists() and mask.exists():
        # DSND as a filter on the finished image: the sky's texture from this render,
        # the rest (subject, sky level, colour) from production (tools/n2n/final_blend.py)
        print("\n[11] DSND Filter: sky texture onto the production render")
        full = out / f"{a.label}_protected_dsnd_full{Path(final).suffix}"
        shutil.copy2(final, full)
        r = run([sys.executable, str(PRESETS.parent.parent / "tools" / "n2n" / "final_blend.py"),
                 "--production", str(prod), "--dsnd", str(full), "--mask", str(mask),
                 "--output", str(final)]
                # whole image: brightness only (the net's own colour lost 11% of faint
                # colour and turned it 4-6 deg on IC 1287); colour stays production's
                + (["--luma-only"] if a.n2n_whole else []))
        print(r.stdout.rstrip())
    # (stamped after [13]/[11], where the graph puts n2n: before shrink and Gaia)
    # 12-11 (owner: "each are honest where it runs through"): this stamp said "DSND off (WIP node)" on every render
    # while [13] DSND final ran at strength 1.0 -- it now names what actually ran
    _dsnd_what = [x for x in (_dsnd_ran if _dsnd_ran and "FAILED" not in _dsnd_ran else "",
                              "DSND filter checkpoint applied" if a.n2n_ckpt else "") if x]
    NT.stamp_if("n2n", "ran" if _dsnd_what else "skipped",
                "; ".join(_dsnd_what) or (_dsnd_ran or "DSND off (--dsnd-final 0 and no filter checkpoint)"))
    if a.dualband_boost > 0 and Path(final).exists():
        # owner 2026-12-07: the dual-band milestones fold into the chain -- the gases' colours ADDED to the finished picture
        # (never replacing it), after every denoise; brightness unchanged. Skips itself on a non-LP master.
        print(f"\n[14] Dual-band boost (strength {a.dualband_boost:g}, colour x{a.dualband_sat:g}, oxygen {a.dualband_oxygen:g})")
        try:
            import dualband_boost as DBB
            _b = DBB.apply(Path(final), Path(a.input_fits), work, a.dualband_boost, a.dualband_sat, oxygen=a.dualband_oxygen,
                           hydrogen=a.dualband_hydrogen)
            if _b:                                               # not a graph node: the trace says so (owner 12-11: honest)
                NT.note_outside("dualband_boost", f"stage [14] dual-band boost, strength {a.dualband_boost:g}, colour "
                                f"x{a.dualband_sat:g}, oxygen x{a.dualband_oxygen:g} of the matched gain (cap "
                                f"x{DBB.OXYGEN_GAIN_MAX:g}) -- a per-run flag, no node in the graph")
        except Exception as e:                                   # noqa: BLE001 -- never loses the finished picture
            print(f"  dual-band boost skipped: {type(e).__name__}: {e}")
    if a.star_gaia and Path(final).exists() and a.input_fits:
        # owner 2026-12-10 (ASIP 3 feedback): the milestones' Gaia small-star step, after the boost as they ran it
        print(f"\n[15] Star colour from Gaia (core cap {a.star_gaia_cmax:g})")
        try:
            import star_gaia as SG
            _tid = a.label[:-4] if a.label.endswith("full") else a.label
            _ok, _why = SG.apply(Path(final), Path(a.input_fits), work, a.ra, a.dec, _tid, a.star_gaia_cmax)
        except Exception as e:                                   # noqa: BLE001 -- never loses the finished picture
            _ok, _why = False, f"Gaia step skipped: {type(e).__name__}: {e}"
        print("  " + _why)
        NT.stamp_if("star_gaia", "ran" if _ok else "skipped", _why)
    else:
        NT.stamp_if("star_gaia", "skipped", "Star colour from Gaia off" if not a.star_gaia else
                    "no finished picture or no background-extracted master")
    if Path(final).suffix.lower() == ".png" and Path(final).exists():
        # owner 2026-12-11: "Is PNG better for image processing and then full quality JPEG better for distribution
        # at the end?" -- yes; and "it should basically just render a full quality JPEG": quality 100 with
        # full-resolution colour (4:4:4; the default 4:2:0 keeps colour in 16x16 squares and pales small coloured
        # detail). Crop and signature at Ship re-save with this file's own tables, so they keep it. The PNG stays
        # beside it as the lossless master.
        import cv2 as _cv2
        _png = Path(final)
        _im = _cv2.imdecode(np.fromfile(str(_png), np.uint8), _cv2.IMREAD_COLOR)
        final = _png.with_suffix(".jpg")
        _cv2.imencode(".jpg", _im, [_cv2.IMWRITE_JPEG_QUALITY, 100, _cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
                                    _cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])[1].tofile(str(final))
        print(f"\n[out] {_png.name} (lossless master) -> {final.name} (the one JPEG: full quality 100, 4:4:4 colour)")
    NT.stamp_if("output", "ran", f"render written: {Path(final).name}")
    _fits_out = next((p for p in (work / f"{a.label}_finished.fits", stretched, pcc) if p.exists()), None)
    NT.finish(final, fits_path=_fits_out)
    step_readings(a, work, final)
    print(f"\n✓ done in {(time.time() - t0) / 60:.1f} min → {final}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
