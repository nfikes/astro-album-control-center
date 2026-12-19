#!/usr/bin/env python3
"""Noise2Noise training pairs: two independent half-stacks of one target, same frame.

Why: the sky's "hills and valleys" (2-24 px mottle) is noise that no generic
denoiser was trained on: GraXpert's final denoise takes the grain and leaves the
hills, and fails the no-degradation gate doing it (2026-11-24). Our own stacks
can teach a network what that noise is. Two stacks of DIFFERENT subs of the same
field share every real structure and none of the noise, at every scale, so a
network trained to predict one from the other learns to remove exactly the
noise our camera, registration and drizzle leave, without ever seeing a clean
image (Noise2Noise: Lehtinen et al., ICML 2018, arXiv:1803.04189; see
tools/n2n/CITATION.md). These pairs are the DSND Filter's training data.

How: for a depth d, 2d subs are taken spread evenly through the target's staged
subs (so both halves share the same nights and conditions), alternated into A
and B, and the target's PINNED reference frame is added to both, so both halves
register onto the same output grid -- but it is integrated in NEITHER
(pipelines.stack(stack_pin=False)): a frame common to both halves is noise the
two halves share, and N2N keeps shared noise as if it were signal (measured
2026-11-24: 0.20-0.32 of an 8-sub pair's sky noise correlated with the pin in). Each half is stacked by pipelines.stack(),
the production stacker, as a throwaway target `n2n_<id>_<d><A|B>` so no
production master, pin, manifest or cache is written. A stack thinner than
pipelines.CLASSIC_BELOW goes classic, exactly as production would.

Output: experiments/n2n/pairs/<id>/d<d>_A.fits, d<d>_B.fits (float32,
(3, 3640, 1960), FITS rows bottom-up as every master) and d<d>.json (subs, pin,
stack mode). experiments/*.fits is git-ignored.

    python tools/n2n/make_pairs.py m81 --depths 60 10
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))
import pipelines as P  # noqa: E402

OUT = ROOT / "experiments" / "n2n" / "pairs"
# early/late halves (--split time) live apart, same names: never mixed with
# interleaved pairs, which teach the net to KEEP a sensor-fixed pattern
OUT_TIME = ROOT / "experiments" / "n2n" / "pairs_time"


def pick_halves(subs: list[Path], pin: str, depth: int,
                split: str = "interleave") -> tuple[list[Path], list[Path]]:
    """2*depth subs spread evenly through time (pin excluded), alternated A/B --
    or, split="time", the earlier half vs the later half: different nights and
    field-rotation angles, so a pattern fixed to the SENSOR lands on different
    sky in A and B instead of the same sky (interleaved halves share it)."""
    pool = sorted((p for p in subs if p.name != pin), key=lambda p: p.name)
    n = min(2 * depth, len(pool) - (len(pool) % 2))
    idx = [round(i * (len(pool) - 1) / max(n - 1, 1)) for i in range(n)]
    chosen = [pool[i] for i in dict.fromkeys(idx)]
    if split == "time":
        h = len(chosen) // 2
        return chosen[:h], chosen[h:2 * h]
    return chosen[0::2], chosen[1::2]


def stack_half(t: P.Target, tag: str, subs: list[Path], pin: Path, classic: bool) -> Path:
    pseudo = P.Target(f"n2n_{t.id}_{tag}", t.obj_name, t.ra, t.dec, t.usb_folder, t.preset)
    local = ROOT / "siril" / pseudo.id
    if local.exists():
        shutil.rmtree(local)
    sd = local / "subs"
    sd.mkdir(parents=True)
    for p in subs:
        os.link(p, sd / p.name)               # hard links: no extra disk, originals untouched
    # The pin is linked under a name that sorts FIRST, so it is frame 1 of the
    # sequence: stack(stack_pin=False) unselects it by position in r_, and a
    # frame that fails registration ahead of it would otherwise shift that
    # position (M 10, 2026-11-24: Siril refused the unselect).
    pin_link = "0_" + pin.name
    os.link(pin, sd / pin_link)
    (local / "reference_frame.txt").write_text(pin_link + "\n", encoding="utf-8")
    master = P.stack(pseudo, sd, classic=classic, stack_pin=False)
    return master


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("target")
    ap.add_argument("--depths", type=int, nargs="+", default=[60, 10])
    ap.add_argument("--split", choices=("interleave", "time"), default="interleave",
                    help="time: earlier vs later half, written under pairs_time/")
    a = ap.parse_args()
    t = P.TARGETS[a.target]
    subs = sorted((ROOT / "siril" / t.id / "subs").glob("*.fit"))
    pin_name = (ROOT / "siril" / t.id / "reference_frame.txt").read_text(
        encoding="utf-8").split("#")[0].strip()
    pin = next((p for p in subs if p.name == pin_name), None)
    if pin is None:
        raise SystemExit(f"{t.id}: pinned frame {pin_name!r} is not among its staged subs")
    dst = (OUT_TIME if a.split == "time" else OUT) / t.id
    dst.mkdir(parents=True, exist_ok=True)
    for d in a.depths:
        A, B = pick_halves(subs, pin_name, d, a.split)
        dn = f"{d}t" if a.split == "time" else f"{d}"
        if len(A) < 3:
            print(f"{t.id} d{dn}: not enough subs ({len(subs)})")
            continue
        n = len(A) + 1
        classic = (t.id in getattr(P, "CLASSIC_TARGETS", ())) or n < P.CLASSIC_BELOW
        meta = {"target": t.id, "depth": d, "split": a.split, "pin": pin_name, "classic": classic,
                "A": [p.name for p in A], "B": [p.name for p in B]}
        for tag, half in (("A", A), ("B", B)):
            t0 = time.time()
            master = stack_half(t, f"{dn}{tag}", half, pin, classic)
            shutil.move(str(master), str(dst / f"d{d}_{tag}.fits"))
            shutil.rmtree(ROOT / "siril" / f"n2n_{t.id}_{dn}{tag}", ignore_errors=True)
            shutil.rmtree(ROOT / "disposal" / "discarded_subs" / f"n2n_{t.id}_{dn}{tag}",
                          ignore_errors=True)
            print(f"{t.id} d{dn}{tag}: {len(half)} subs + pin (registration only) "
                  f"({'classic' if classic else 'drizzle'}) in {time.time() - t0:.0f} s")
        (dst / f"d{d}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
