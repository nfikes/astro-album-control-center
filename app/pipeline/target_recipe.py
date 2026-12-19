#!/usr/bin/env python3
"""Per-target recipes, anchored on M 31.

The problem this solves
-----------------------
The protected chain's knobs are absolute constants fitted to M 31, and M 31
is unusually generous: measured on the linear stacks, its subject sits
**11x further above sky than M 81's**, while sky NOISE is essentially
identical across every target (0.98-1.09x — same camera, same sky). So the
only thing that really varies between galaxies is how much signal the
target lays down, and every knob that is stated as an absolute silently
becomes a different demand on every target.

`--target-noise 0.00833` is the clearest case. It is an absolute
POST-STRETCH noise level. A target with 11x less signal needs a much harder
stretch to become visible, which amplifies its noise by the same factor,
and the fixed target then demands heavy smoothing to pull it back down.
That smoothing is what softens M 82's filaments and what drove NGC 6946 to
95.8% pure black.

The shape of the fix
--------------------
Lock M 31 as the reference, and let every other target sit on a curve that
passes exactly through it:

    u = ln(x / x_ref)                     # how far this target is from M 31
    k = k_ref * exp(alpha*u + beta*u^2)   # the knob for this target

`x` is a MEASURED driver (subject lift, SNR, ...), `k_ref` is M 31's locked
knob value. In log-log space that is a straight line through M 31 with
slope `alpha`, and `beta` bends it into the quadratic.

Two properties make this safe to adopt:

  * **alpha = beta = 0 reproduces today exactly.** The knob collapses to
    `k_ref` for every target, which is the current behaviour, so nothing
    changes until a slope is deliberately dialled in.
  * **M 31 never moves.** At `x = x_ref`, `u = 0`, so `k = k_ref` for any
    alpha and beta. The gold standard is fixed by construction, not by
    being careful.

Nothing here is wired into the pipeline. It measures, derives, and prints —
so a recipe can be inspected, and argued with, before it conditions
anything.

Usage:
  python pipeline/target_recipe.py --lock m31        # measure + freeze the anchor
  python pipeline/target_recipe.py m81               # show the derived recipe
  python pipeline/target_recipe.py m81 --args        # just the CLI flags
  python pipeline/target_recipe.py --all             # every profiled target
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
import pipelines as P                                     # noqa: E402

REF_PATH = ROOT / "data" / "reference_profile.json"

# A connected region covering more than this fraction of the frame is not a
# subject, it is the detector having flooded. 5% is loose on purpose: M 31, the
# largest subject in the set, measures 0.23%, so this sits two orders of
# magnitude clear of anything real and only catches genuine failures.
MAX_SUBJECT_FRAC = 0.05


# ── Response curves ───────────────────────────────────────────────────
#
# One entry per knob. `driver` names the measured quantity it follows;
# alpha/beta are the line and the bend. Every alpha below is a starting
# position with its reasoning attached — they are the thing to argue about,
# and every one of them is currently either 0 (inert, today's behaviour) or
# grounded in a measurement already in PIPELINE_PRINCIPLES.
CURVES = {
    # THE important one. Physics: after a stretch that brings the subject to
    # a fixed visual level, residual noise scales as 1/SNR. Holding an
    # absolute noise target therefore costs smoothing in direct proportion
    # to how much fainter the target is.
    #   alpha =  0    today — every target smoothed to the same number
    #   alpha = -1    fully relaxed — never smooth harder than M 31 did
    #   alpha = -0.5  the middle: spend half the difference on smoothing,
    #                 concede the other half as visible noise
    # Starting at -0.5 rather than 0 because 0 is what produced a 95.8%
    # black NGC 6946, and at -1 nothing is ever cleaned up at all.
    "target_noise": dict(driver="snr", alpha=-0.5, beta=0.0, lo=0.004, hi=0.05),

    # Chroma noise tracks SNR — measured inside the subject: M 31 0.87,
    # M 81 1.45, M 63 2.57 against SNR 42.1 / 21.3 / 9.0 (principle 12).
    # The existing hand rule is "4 above SNR ~15, 8 below", which over that
    # range is about sigma proportional to SNR^-0.5.
    "chroma_sigma": dict(driver="snr", alpha=-0.5, beta=0.0, lo=3.0, hi=14.0),

    # How far above sky to push the subject. A target 11x fainter cannot
    # reach M 31's lift without dragging its noise up with it, and
    # uniform_noise already refuses outright below --min-snr. A gentle
    # positive slope asks for less of a faint target instead of failing.
    "subject_target": dict(driver="lift", alpha=0.25, beta=0.0, lo=0.12, hi=0.35),

    # Left inert for now. GraXpert at 0.40 is measured to be almost purely
    # a chroma denoiser (-32.8% chroma, -3.3% luminance) and 0.60 raises
    # anisotropy +9.0%, the worm signature — so this one wants its own
    # experiment rather than a slope guessed here.
    "graxpert_denoise": dict(driver="snr", alpha=0.0, beta=0.0, lo=0.0, hi=0.6),

    # House style, deliberately NOT parametrised: every finished image
    # should present the same sky. This is a look decision, not a
    # measurement, and it is listed here to make that explicit.
    "sky_target": dict(driver=None, alpha=0.0, beta=0.0, lo=0.05, hi=0.05),
}


# ── Measurement ───────────────────────────────────────────────────────
def load_rgb(p: Path) -> np.ndarray:
    d = fits.getdata(str(p)).astype(np.float32)
    if d.ndim == 3:
        d = np.moveaxis(d, 0, -1)[..., ::-1]
    else:
        d = np.dstack([d] * 3)
    if d.max() > 5:
        d /= 65535.0
    return np.clip(d[::-1], 0, 1)


def profile(tid: str) -> dict | None:
    """Measure a target on its LINEAR stack.

    Linear on purpose: these are properties of the target and the capture,
    not of how the image was later conditioned. Measuring after the stretch
    would fold the very decisions being derived back into their own inputs.
    """
    master = ROOT / "siril" / tid / "output" / f"{tid}_master.fits"
    if not master.exists():
        return None
    hdr = fits.getheader(master)
    im = load_rgb(master)
    L = im.mean(axis=2)

    # Stars are rejected everywhere below: a star inside the subject is not
    # the subject (principle 14), and a star inside a noise window is signal
    # (principle 9).
    star = (L - cv2.GaussianBlur(L, (0, 0), 3)) > 0.004
    star = cv2.dilate(star.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)

    clean = L[~star]
    sky = float(np.median(clean[clean <= np.percentile(clean, 60)]))
    hp = L - cv2.GaussianBlur(L, (0, 0), 6)
    sky_noise = float(hp[(~star) & (L <= np.percentile(L, 60))].std())

    blur = cv2.GaussianBlur(L, (0, 0), 25)
    b = blur.copy()
    b[star] = sky
    peak = float(np.percentile(b, 99.99))

    # The subject mask floods on rich star fields.
    #
    # A single fraction of (peak - sky) assumes the peak stands well clear of
    # the background. In a dense Cassiopeia field the blurred, star-suppressed
    # frame is a broad low plateau instead, so `peak - sky` is small, the
    # threshold lands just above sky, and the largest connected component
    # swallows the image. Measured before this guard: NGC 654 42.5% of frame,
    # M 56 13.8%, NGC 129 12.6%, NGC 6712 12.3%, M 10 6.7%.
    #
    # Everything downstream is then measuring sky and calling it the subject:
    # `lift`, `snr` and `contrast` are all derived from `sm`, so those targets'
    # recipes were computed from a number with no subject in it. The visible
    # symptom is M 10 and M 56 rendering at p50 ~0.10, double the 0.05 house
    # sky target, because the tone solve was handed the same bad mask.
    #
    # So climb the threshold until the mask is a plausible subject, and if it
    # never becomes one, say so rather than returning a number. An unmeasurable
    # target held at the anchor's knobs is a known quantity; one derived from a
    # flooded mask is a confident wrong answer (honesty rule 6).
    sm, area, frac_used = None, 0, None
    for frac in (0.25, 0.35, 0.50, 0.65, 0.80):
        thr = sky + frac * (peak - sky)
        n, lab, st, _ = cv2.connectedComponentsWithStats(
            (b > thr).astype(np.uint8), connectivity=8)
        if n > 1:
            i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            cand, cand_area = lab == i, int(st[i, cv2.CC_STAT_AREA])
        else:
            cand, cand_area = b > thr, int((b > thr).sum())
        sm, area, frac_used = cand, cand_area, frac
        if cand_area <= MAX_SUBJECT_FRAC * L.size:
            break

    mask_ok = bool(sm is not None and sm.any()
                   and area <= MAX_SUBJECT_FRAC * L.size)

    obj = float(np.percentile(L[sm], 90)) if (sm is not None and sm.any()) else sky
    lift = obj - sky
    return dict(
        tid=tid,
        frames=int(hdr.get("STACKCNT", 0)),
        minutes=round(float(hdr.get("LIVETIME", 0.0)) / 60.0, 1),
        sky=sky, sky_noise=sky_noise,
        obj_pct=100.0 * area / L.size,
        lift=lift,
        snr=lift / max(sky_noise, 1e-9),
        contrast=obj / max(sky, 1e-9),
        mask_ok=mask_ok,
        mask_frac_used=frac_used,
    )


# ── Derivation ────────────────────────────────────────────────────────
def derive(prof: dict, ref: dict, curves: dict = CURVES) -> tuple[dict, list]:
    """Knobs for this target, plus a line of arithmetic per knob.

    Two drivers, not one:

        u = ln(x  / x_ref)      primary   (snr, lift)
        v = ln(x2 / x2_ref)     secondary (contrast)
        k = k_ref * exp(alpha*u + beta*u^2 + gamma*v)

    `gamma` exists because SNR alone does not predict the failure this curve
    is for. IC 1848 (SNR 3.4) renders cleanly on the flat preset knobs while
    NGC 891 (SNR 4.6) went 88.5% pure black on the same ones — the fainter
    target was the healthy one. What separates them is how far the subject
    stands above sky, which `contrast` already measured and nothing read.

    The safety properties of the one-driver form are preserved exactly:
    gamma=0 collapses the term, and at the anchor u=v=0 so k=k_ref for any
    slope — M 31 cannot move.
    """
    out, shown = {}, []
    held = not prof.get("mask_ok", True)
    for knob, c in curves.items():
        k_ref = ref["knobs"][knob]
        drv = c["driver"]
        if drv is None:
            out[knob] = k_ref
            shown.append(f"  {knob:17s} {k_ref:>9.5g}   (fixed by house style)")
            continue
        # A flooded subject mask means lift/snr/contrast describe sky. Deriving
        # from that is a confident wrong answer; the anchor's knobs are merely
        # a known one.
        if held:
            out[knob] = k_ref
            shown.append(f"  {knob:17s} {k_ref:>9.5g}   (subject mask unusable, held at reference)")
            continue
        x, x_ref = prof[drv], ref["profile"][drv]
        if x <= 0 or x_ref <= 0:
            out[knob] = k_ref
            shown.append(f"  {knob:17s} {k_ref:>9.5g}   (driver unusable, held at reference)")
            continue
        u = math.log(x / x_ref)

        v, gamma, d2 = 0.0, c.get("gamma", 0.0), c.get("driver2")
        if d2 and gamma:
            y, y_ref = prof.get(d2), ref["profile"].get(d2)
            if y and y_ref and y > 0 and y_ref > 0:
                v = math.log(y / y_ref)
            else:
                gamma = 0.0

        k = k_ref * math.exp(c["alpha"] * u + c["beta"] * u * u + gamma * v)
        k_cl = min(max(k, c["lo"]), c["hi"])
        out[knob] = k_cl
        clip = "  CLIPPED" if abs(k_cl - k) > 1e-12 else ""
        term2 = (f" x ({prof[d2]:.4g}/{ref['profile'][d2]:.4g})^{gamma:g}"
                 if gamma else "")
        bend = f" beta={c['beta']:g}" if c["beta"] else ""
        shown.append(
            f"  {knob:17s} {k_cl:>9.5g}   {k_ref:.5g} x ({x:.4g}/{x_ref:.4g})"
            f"^{c['alpha']:g}{term2}  [u={u:+.2f}"
            + (f" v={v:+.2f}" if gamma else "") + f"]{bend}{clip}")
    return out, shown


def to_args(knobs: dict) -> list[str]:
    return [
        "--target-noise", f"{knobs['target_noise']:.5f}",
        "--chroma-sigma", f"{knobs['chroma_sigma']:.2f}",
        "--subject-target", f"{knobs['subject_target']:.3f}",
        "--graxpert-denoise", f"{knobs['graxpert_denoise']:.2f}",
        "--sky-target", f"{knobs['sky_target']:.3f}",
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("target", nargs="?", choices=sorted(P.TARGETS))
    ap.add_argument("--lock", metavar="TARGET",
                    help="measure this target and freeze it as the anchor")
    ap.add_argument("--all", action="store_true",
                    help="derive for every target that has a stack")
    ap.add_argument("--args", action="store_true",
                    help="print only the CLI flags")
    a = ap.parse_args()

    if a.lock:
        prof = profile(a.lock)
        if not prof:
            raise SystemExit(f"no stacked master for {a.lock}")
        # The anchor's knobs are the shipped preset values, read from
        # pipelines.py rather than retyped, so the two cannot drift.
        preset = P.TARGETS[a.lock].preset
        args = P.PROTECTED_PRESET_ARGS[preset]
        pairs = dict(zip(args[::2], args[1::2]))
        knobs = {
            "target_noise": float(pairs.get("--target-noise", 0.00833)),
            "chroma_sigma": float(pairs.get("--chroma-sigma", 4.0)),
            "subject_target": float(pairs.get("--subject-target", 0.30)),
            "graxpert_denoise": float(pairs.get("--graxpert-denoise", 0.40)),
            "sky_target": float(pairs.get("--sky-target", 0.05)),
        }
        REF_PATH.write_text(json.dumps(
            {"anchor": a.lock, "preset": preset, "profile": prof, "knobs": knobs},
            indent=1), encoding="utf-8")
        print(f"anchored on {a.lock} ({prof['frames']} frames, {prof['minutes']} min)")
        for k, v in prof.items():
            if isinstance(v, float):
                print(f"  {k:12s} {v:.6g}")
        print("  knobs:", json.dumps(knobs))
        print(f"\nwrote {REF_PATH.relative_to(ROOT)}")
        return 0

    if not REF_PATH.exists():
        raise SystemExit("no anchor yet — run with --lock m31 first")
    ref = json.loads(REF_PATH.read_text(encoding="utf-8"))

    # The anchor stores the preset knobs as they were AT LOCK TIME, and every
    # derived recipe is that value times a curve. So if the preset moves and
    # the anchor does not, every target silently inherits the old baseline —
    # which is exactly the drift the --lock docstring promises cannot happen,
    # and it happened on 2026-08-20 when --target-noise went 0.00833 -> 0.016
    # (MURK.md 16). Cheap to detect, so detect it rather than trust it.
    _args = P.PROTECTED_PRESET_ARGS[ref.get("preset", "galaxy")]
    _pairs = dict(zip(_args[::2], _args[1::2]))
    _drift = {k: (v, float(_pairs[f"--{k.replace('_', '-')}"]))
              for k, v in ref.get("knobs", {}).items()
              if f"--{k.replace('_', '-')}" in _pairs
              and abs(float(_pairs[f"--{k.replace('_', '-')}"]) - v) > 1e-9}
    if _drift:
        print(f"!! anchor {REF_PATH.name} is STALE — locked on "
              f"{ref.get('anchor')} with knobs that no longer match "
              f"pipelines.py:")
        for k, (was, now) in _drift.items():
            print(f"     {k}: anchor {was} vs preset {now}")
        print("   every derived recipe below is scaled off the OLD baseline. "
              "Re-run with --lock " + str(ref.get("anchor")) + " to resync.")
        print()

    targets = ([t for t in sorted(P.TARGETS)] if a.all
               else [a.target] if a.target else [])
    if not targets:
        raise SystemExit("give a target, or --all")

    for tid in targets:
        prof = profile(tid)
        if not prof:
            if not a.all:
                print(f"{tid}: no stacked master")
            continue
        knobs, shown = derive(prof, ref)
        if a.args:
            print(" ".join(to_args(knobs)))
            continue
        rel = prof["snr"] / max(ref["profile"]["snr"], 1e-9)
        print(f"\n{tid}  ({prof['frames']} frames, {prof['minutes']} min)  "
              f"SNR {prof['snr']:.1f} = {rel:.3f}x {ref['anchor']}")
        for line in shown:
            print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
