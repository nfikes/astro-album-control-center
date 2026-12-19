#!/usr/bin/env python3
"""Galaxy light correction (GLC) -- owner 2026-12-11: "galaxy light correction (if we can add it as a node)".

Continuum subtraction measures the continuum ratio k on STARS.  Galaxy light is not starlight: the integrated red light
of an old population is dominated by M giants, whose TiO bands dim the broadband red but not the narrow 656 nm window,
so galaxy light puts relatively MORE of its red into the LP band than field stars do.  One star-k leaves it as false
H-alpha -- 12-11, M 31 (warped LP test): M 32 kept 7.5% of its continuum, the nucleus 10%.  The star colour does not
predict it (k against ln(G/B) over 676 stars: slope -0.012, no scatter removed), so this node models the continuum as
TWO components:

  stars          k_star  (Continuum subtraction's star photometry)
  smooth light   k_gal   fitted on the brightest STARLESS light (a 15-px grey opening removes the stars; robust
                         LP = k_gal IRCUT + c on its top 3%: a bulge, a companion -- old light with no H-alpha)

  k(x) = k_star + (k_gal - k_star) g(x),   g = the smooth light's share of the IRCUT red at that pixel (0 on a star's
                                             core, 1 between the stars of a disk)
  Ha   = (LP_R - k(x) IRCUT_R) / (1 - k(x)),   then the same star replacement as Continuum subtraction

k_gal must lie in [k_star, 1.5 k_star]; outside it (a frame whose brightest smooth light is itself emission) the node
keeps the plain CS layer.  The colour fit stays in the report as a diagnostic.

Writes <stem>_glc_HC.fits (+ _a, _b) and <stem>_glc_HC.json beside the base master.  Off -> Filter combine uses the
plain CS layer.

    python pipeline/galaxy_light_correction.py <master.fits> [--target m31]
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
NODE = "galaxy_light_correction"
VERSION = 4
COLOUR_SMOOTH = 2.0       # px: the colour map's smoothing (noise), well under a knot's size
TOP_FRAC = 0.03           # k_gal is fitted on this brightest share of the smooth light


def settings() -> dict:
    import filter_split as FS
    return {"mode": FS.setting(NODE, "mode")}


def active(master: Path, target: str | None = None):
    import continuum_subtraction as CS
    import pipelines as P
    m = Path(master)
    t = P.TARGETS.get(target or m.parent.parent.name)
    if t is None or not CS.node_active(t.preset, NODE) or settings()["mode"] == "off":
        return None
    return t if CS.active(m, target) else None


def fit_colour_k(stars: dict) -> dict:
    """Robust straight line k_i = k0 + k1 (c_i - c0) over the CS stars."""
    g = np.asarray(stars["good"], bool)
    FR, FG, FB, FL = (np.asarray(stars[k], np.float64) for k in ("F_ir_R", "F_ir_G", "F_ir_B", "F_lp"))
    g &= (FG > 0) & (FB > 0) & (FR > 0)
    c = np.log(FG[g] / FB[g])
    k = FL[g] / FR[g]
    keep = np.isfinite(c) & np.isfinite(k)
    c, k = c[keep], k[keep]
    if c.size < 30:
        raise ValueError(f"only {c.size} stars with a colour")
    c0 = float(np.median(c))
    use = np.ones(c.size, bool)
    for _ in range(5):
        A = np.vstack([np.ones(use.sum()), c[use] - c0]).T
        coef, *_ = np.linalg.lstsq(A, k[use], rcond=None)
        r = k - (coef[0] + coef[1] * (c - c0))
        s = 1.4826 * float(np.median(np.abs(r[use]))) + 1e-12
        use = np.abs(r) < 3 * s
    flat = k[use] - np.median(k[use])
    rep = {"k0": float(coef[0]), "k1": float(coef[1]), "c0": c0,
           "c_range": [float(np.percentile(c, 5)), float(np.percentile(c, 95))],
           "stars": int(use.sum()),
           "scatter_one_k": float(1.4826 * np.median(np.abs(flat))),
           "scatter_colour_k": float(s)}
    rep["scatter_drop"] = round(1 - rep["scatter_colour_k"] / max(rep["scatter_one_k"], 1e-12), 3)
    return rep


def correct(arrs: dict, cs_rep: dict, log=print) -> tuple[dict | None, dict]:
    """The two-component continuum: stars at k_star, smooth light at k_gal; the halves keep their own k scale."""
    import cv2
    import continuum_subtraction as CS
    sys.path.insert(0, str(ROOT / "experiments" / "galaxy_fork" / "lp"))
    import lp_common as LC
    ir, lp, valid = arrs["ir"], arrs["lp"], arrs["valid"]
    k = float(cs_rep["k"])
    try:
        colour = fit_colour_k(arrs["stars"])
    except ValueError as e:
        colour = {"skipped": str(e)}
    IRs = arrs["ir_smooth"]
    LPs = CS.smooth_light(lp)
    inner = cv2.erode(valid.astype(np.uint8), np.ones((121, 121), np.uint8)) > 0
    top = inner & (IRs > np.percentile(IRs[inner], 100 * (1 - TOP_FRAC)))
    k_gal, c, info = LC.fit_k_intercept(LPs, IRs, top)
    rep = {"k_star": k, "k_gal": round(k_gal, 6), "k_gal_intercept": c, "k_gal_fit": info, "colour_fit": colour}
    if not (k <= k_gal <= 1.5 * k):
        rep["skipped"] = f"k_gal {k_gal:.4f} outside [{k:.4f}, {1.5 * k:.4f}]: the brightest smooth light is not plain galaxy light"
        return None, rep
    sky = ~inner | (cv2.GaussianBlur(ir.mean(0), (0, 0), 16) < np.percentile(ir.mean(0)[valid], 40))
    v = ir[0][sky & valid]
    n_ir = 1.4826 * float(np.median(np.abs(v - np.median(v)))) + 1e-12
    g = np.clip(IRs / np.maximum(ir[0], 1e-12), 0, 1) * np.clip((IRs / n_ir - 3) / 7, 0, 1)
    kmap = (k + (k_gal - k) * g).astype(np.float32)
    st = arrs["stars"]
    out = {}
    for name, lpx, kscale, cl in (("full", lp, 1.0, "c_lp"), ("a", arrs["lpa"], cs_rep["k_a"] / k, "c_la"),
                                  ("b", arrs["lpb"], cs_rep["k_b"] / k, "c_lb")):
        kk = kmap * kscale
        lay = ((lpx - kk * ir[0]) / (1 - kk) * arrs["cov"]).astype(np.float32)
        out[name], _ = CS.replace_stars(lay, st["cy"], st["cx"], st["cok"], st["c_ir"], st["c_rad"])
    ys, xs, good = st["y"], st["x"], np.asarray(st["good"], bool)
    res = CS.photometry(out["full"], ys, xs)[0] / np.maximum(k * st["F_ir_R"] / (1 - k), 1e-12)
    rm, rs, _ = CS._robust(res[good])
    rep.update({"smooth_share_mean_on_galaxy": round(float(g[top].mean()), 4),
                "k_map_range": [round(float(np.percentile(kmap[valid], 1)), 5), round(float(np.percentile(kmap[valid], 99)), 5)],
                "star_residue": {"median_frac": round(rm, 4), "sigma_frac": round(rs, 4)},
                "star_residue_cs": cs_rep.get("star_residue")})
    return out, rep


def run(master: Path, target: str | None = None, log=print):
    import continuum_subtraction as CS
    master = Path(master)
    t = active(master, target)
    if t is None:
        return None, {"skipped": "not active (node off, or no continuum subtraction to correct)"}
    out = CS.layer_path(master, "glc")
    side = out.with_suffix(".json")
    cs_side = CS.layer_path(master).with_suffix(".json")
    try:
        cs_sig = json.loads(cs_side.read_text(encoding="utf-8")).get("sig") if cs_side.exists() else None
    except ValueError:
        cs_sig = None
    sig = json.dumps({"v": VERSION, "cs": cs_sig, "cs_v": CS.VERSION, "open": CS.OPEN_PX, "top": TOP_FRAC}, sort_keys=True)
    if cs_sig and out.exists() and side.exists():
        try:
            old = json.loads(side.read_text(encoding="utf-8"))
            if old.get("sig") == sig and all(CS.layer_path(master, "glc", h).exists() for h in ("a", "b")):
                log(f"  galaxy light correction: k_gal {old.get('k_gal')} (unchanged) -> {out.name}")
                return out, old
        except ValueError:
            pass
    t0 = time.time()
    cs_out, cs_rep = CS.run(master, target, log=log, keep=True)
    if cs_out is None:
        return None, {"skipped": f"continuum subtraction: {cs_rep.get('skipped')}"}
    arrs = cs_rep.pop("_arrays")
    try:
        lay, rep = correct(arrs, cs_rep, log=log)
    except Exception as e:                                   # noqa: BLE001 -- the plain CS layer stands
        log(f"  galaxy light correction: not applied ({type(e).__name__}: {e}); the plain CS layer is used")
        return None, {"skipped": f"{type(e).__name__}: {e}"}
    if lay is None:
        log(f"  galaxy light correction: {rep.get('skipped')}; the plain CS layer is used")
        side.write_text(json.dumps({**rep, "sig": sig, "layer": None}, indent=1) + "\n", encoding="utf-8")
        return None, rep
    from astropy.io import fits
    hdr = fits.getheader(str(cs_out))
    CS._write(out, lay["full"], hdr, "Ha with k(colour)")
    CS._write(CS.layer_path(master, "glc", "a"), lay["a"], hdr, "half a")
    CS._write(CS.layer_path(master, "glc", "b"), lay["b"], hdr, "half b")
    # CS.run(keep=True) recomputed the CS layers; refresh their sig so the next run reuses them
    rep.update(sig=sig, version=VERSION, node=NODE, target=t.id, base=master.name, seconds=round(time.time() - t0, 1),
               layer=out.name)
    side.write_text(json.dumps(rep, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    log(f"  galaxy light correction: k_star {rep['k_star']:.4f}, k_gal {rep['k_gal']:.4f} on the brightest smooth light "
        f"(colour slope {rep['colour_fit'].get('k1', float('nan')):.4f}); star residue "
        f"{(rep['star_residue_cs'] or {}).get('median_frac')} -> {rep['star_residue']['median_frac']} -> {out.name}")
    return out, rep


def prepare(master: Path, target: str | None = None, log=print):
    out, rep = run(master, target, log=log)
    try:
        import node_trace as NT
        NT.stamp_if(NODE, "ran" if out else "skipped",
                    f"two-component layer {Path(out).name}, k_gal {rep.get('k_gal')}" if out
                    else rep.get("skipped", "not applicable"))
    except Exception:                                          # noqa: BLE001
        pass
    return out, rep


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("master")
    ap.add_argument("--target")
    a = ap.parse_args()
    os.environ.setdefault("ASIP_TEST_NODES_ON", "continuum_subtraction,galaxy_light_correction")
    print(run(Path(a.master), a.target)[1])
