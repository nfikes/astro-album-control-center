#!/usr/bin/env python3
"""DSND on STRETCHED data (owner 2026-12-03: "DSND can maybe be trained to work on stretched data").

Turns the time-split linear pairs (experiments/n2n/pairs_time) into pairs in the domain the final denoise
node sees: each half is gain-matched to A in LINEAR (check_pair.gain_offset, so one curve maps both the
same), GraXpert-denoised at the production linear strength (0.80, the Pipelines model pin), then put
through the production stretch (protected_stretch.py) with ONE curve solved from the pair's mean
(--curve-from), so the halves differ only by their independent noise.  Same layout as pairs_time, so
dataset.py / train.py read it through N2N_PAIRS / N2N_CACHE unchanged.

    python tools/n2n/make_stretched.py [--src experiments/n2n/pairs_time] [--dst experiments/n2n/pairs_stretched]
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from astropy.io import fits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "pipeline"))
import dataset as DS  # noqa: E402

PY = sys.executable
STRETCH = ROOT / "pipeline" / "presets" / "protected_stretch.py"
STRENGTH = 0.80                                   # the production linear GraXpert strength (nebula preset)


def graxpert(src: Path, dst: Path) -> Path:
    from config import GRAXPERT, GRAXPERT_GPU   # noqa: E402
    try:
        import node_settings
        model = node_settings.get("denoise", "ai_model") or "latest"
    except Exception:                              # noqa: BLE001
        model = "latest"
    for gpu in ([True, False] if GRAXPERT_GPU else [False]):
        subprocess.run([GRAXPERT, str(src), "-cli", "-cmd", "denoising", "-strength", str(STRENGTH),
                        "-gpu", "true" if gpu else "false", "-output", str(dst.with_suffix(""))]
                       + ([] if model == "latest" else ["-ai_version", model]),
                       capture_output=True, timeout=3600)
        if dst.exists():
            return dst
    raise RuntimeError(f"GraXpert wrote no {dst.name}")


def write(path: Path, d: np.ndarray) -> None:
    fits.writeto(str(path), d.astype(np.float32), overwrite=True)


def one(pair: dict, dst_dir: Path) -> str:
    out = dst_dir / pair["target"]
    a_out, b_out = out / f"d{pair['depth']}_A.fits", out / f"d{pair['depth']}_B.fits"
    js = out / f"d{pair['depth']}.json"
    if js.exists():
        return "kept"
    g1 = DS.validate_pair(pair)
    if not g1["ok"]:
        return "skipped: " + "; ".join(g1["reasons"])
    A, B = DS.load_fits(Path(pair["A"])), DS.load_fits(Path(pair["B"]))
    g, o = np.array(g1["gains"], np.float32), np.array(g1["offsets"], np.float32)
    B = (B - o[:, None, None]) / g[:, None, None]   # B ~ gain*A + offset -> on A's scale
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="dsnd_s_") as td:
        t = Path(td)
        write(t / "A.fits", A); write(t / "B.fits", B)
        Ad, Bd = graxpert(t / "A.fits", t / "Ad.fits"), graxpert(t / "B.fits", t / "Bd.fits")
        # neutral sky, as production's colour calibration leaves it: without it the luminance curve's shadow
        # clip sat above the dimmest channel's sky and blacked it out (M 63 green and red: 100% zeros).
        # ONE set of offsets (from A) for both halves, so they still differ only by their noise.
        xa, xb = DS.load_fits(Ad), DS.load_fits(Bd)
        med = np.median(xa.reshape(xa.shape[0], -1), axis=1)
        off = (med.mean() - med)[:, None, None].astype(np.float32)
        xa, xb = xa + off, xb + off
        write(Ad, xa); write(Bd, xb)
        write(t / "mean.fits", 0.5 * (xa + xb))
        for src, dst in ((Ad, t / "As.fits"), (Bd, t / "Bs.fits")):
            r = subprocess.run([PY, str(STRETCH), str(src), str(dst), "--curve-from", str(t / "mean.fits")],
                               capture_output=True, text=True, timeout=1800)
            if r.returncode or not dst.exists():
                raise RuntimeError(f"stretch failed: {r.stderr[-300:]}")
        shutil.move(str(t / "As.fits"), str(a_out)); shutil.move(str(t / "Bs.fits"), str(b_out))
    meta = json.loads(Path(pair["json"]).read_text(encoding="utf-8"))
    meta.update({"domain": "stretched", "linear_gains": g1["gains"], "linear_offsets": g1["offsets"],
                 "graxpert_strength": STRENGTH})
    js.write_text(json.dumps(meta, indent=1), encoding="utf-8")   # written last: marks the pair complete
    return "made"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=ROOT / "experiments" / "n2n" / "pairs_time")
    ap.add_argument("--dst", type=Path, default=ROOT / "experiments" / "n2n" / "pairs_stretched_v2")
    a = ap.parse_args()
    pairs = DS.discover_pairs(a.src)
    print(f"{len(pairs)} linear pairs in {a.src}", flush=True)
    for p in pairs:
        try:
            print(f"{p['key']:16s} {one(p, a.dst)}", flush=True)
        except Exception as e:                     # noqa: BLE001
            print(f"{p['key']:16s} FAILED {type(e).__name__}: {e}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
