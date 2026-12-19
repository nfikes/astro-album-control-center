#!/usr/bin/env python3
"""Does a denoiser take DETAIL away from the image it was given? (owner 2026-12-12: "Let's leave the denoisers on but
just make sure they are not taking detail away from the image that came in.")

    python tools/denoise_detail.py RUN_WORK_FOLDER [--target m31] [--record experiments/asip3_render/denoise_detail.json]
    python tools/denoise_detail.py --pair IN OUT [--node NAME]          # any before/after pair of the same picture

For every denoise node of a kept render (ASIP_KEEP_WORK=1) it compares the node's input I with its output O:

  * DETAIL KEPT, per scale band (1-2, 2-4, 4-8, 8-16 px): only where the input's band is far above its own noise
    (|I_b| > 5 sigma, sigma from a brightness-binned noise model), so what is measured is real structure, not grain.
    kept = sum(O_b * I_b) / sum(I_b^2) -- the share of the input's strong structure the output still carries.
    Stars and the rest of the picture (galaxy/nebula structure) are read separately.
  * CALIBRATED without anyone's eye: the same reading on a synthetic pair where the truth is known.
    I' = O + (the removed part I - O, block-scrambled within brightness strata: the same amount and grain of noise, no
    longer lined up with the picture) and a perfect denoiser returns O exactly, so its reading is the 0-loss
    reference. Gaussian blurs of O (0.5 and 1.0 px) are the loss anchors. removed = 1 - kept / kept_oracle, and
    blur_eq is the blur that would have removed as much.
  * STAR SIZE and peak: flux-weighted radius and peak above the local sky on up to 300 isolated unsaturated stars.

A node passes when no band loses more than LOSS_MAX of its structure and stars grow less than STAR_GROWTH_MAX."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BANDS = (("1-2 px", 0.5, 1.0), ("2-4 px", 1.0, 2.0), ("4-8 px", 2.0, 4.0), ("8-16 px", 4.0, 8.0))
K_SIGMA = 5.0              # "strong detail": the input's band above 5x its own noise
LOSS_MAX = 0.03            # a node may lose at most 3% of the strong structure in any band
STAR_GROWTH_MAX = 0.03     # ... and grow star radii by at most 3%
MIN_PIX = 500
BLUR_ANCHORS = (0.5, 1.0)


def load(p: Path) -> np.ndarray:
    if p.suffix.lower() in (".fits", ".fit", ".fts"):
        from astropy.io import fits
        d = np.asarray(fits.getdata(str(p)), np.float32)
        if d.ndim == 3 and d.shape[0] in (1, 3):
            d = np.moveaxis(d, 0, -1)
        return np.nan_to_num(d if d.ndim == 3 else d[..., None])
    im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise ValueError(f"cannot read {p}")
    im = im.astype(np.float32) / (65535.0 if im.dtype == np.uint16 else 255.0)
    return im[..., :3][..., ::-1].copy() if im.ndim == 3 else im[..., None]


def lum(a: np.ndarray) -> np.ndarray:
    return a.mean(axis=2) if a.ndim == 3 else a


def g(x: np.ndarray, s: float) -> np.ndarray:
    return cv2.GaussianBlur(x, (0, 0), s) if s > 0 else x


def band(x: np.ndarray, s1: float, s2: float) -> np.ndarray:
    return g(x, s1) - g(x, s2)


def noise_map(Y: np.ndarray, Yb: np.ndarray, bins: int = 24) -> np.ndarray:
    """Per-pixel noise sigma of a band, from a brightness-binned robust (MAD) spread of that band."""
    B = g(Y, 6.0)
    edges = np.quantile(B, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(edges, B, side="right") - 1, 0, bins - 1)
    sig = np.zeros(bins, np.float32)
    for k in range(bins):
        v = Yb[idx == k]
        if v.size:
            sig[k] = 1.4826 * np.median(np.abs(v - np.median(v)))
    return sig[idx]


def star_mask(Y: np.ndarray) -> np.ndarray:
    fine = band(Y, 1.0, 6.0)
    s = noise_map(Y, fine)
    m = (fine > 10 * np.maximum(s, 1e-9)).astype(np.uint8)
    return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) > 0


def kept(I: np.ndarray, O: np.ndarray, region: np.ndarray, valid: np.ndarray) -> dict:
    out = {}
    for name, s1, s2 in BANDS:
        Ib, Ob = band(I, s1, s2), band(O, s1, s2)
        strong = (np.abs(Ib) > K_SIGMA * np.maximum(noise_map(I, Ib), 1e-12)) & region & valid
        n = int(strong.sum())
        if n < MIN_PIX:
            out[name] = {"kept": None, "n": n}
            continue
        i, o = Ib[strong].astype(np.float64), Ob[strong].astype(np.float64)
        out[name] = {"kept": float((o * i).sum() / max((i * i).sum(), 1e-30)), "n": n}
    return out


def scramble(R: np.ndarray, Y: np.ndarray, blk: int = 16, strata: int = 8, seed: int = 7) -> np.ndarray:
    """Synthetic noise of the same amount and grain as what the node removed, with no detail in it: every block gets
    the removed part of a random FLAT block (least structure in the output) of the same brightness stratum. Taking
    the removed part from everywhere would count removed detail as noise and hide a blur (smoke test 12-12)."""
    H, W = (R.shape[0] // blk) * blk, (R.shape[1] // blk) * blk
    out = R.copy()
    tile = lambda A: A[:H, :W].reshape(H // blk, blk, W // blk, blk).swapaxes(1, 2).reshape(-1, blk, blk)
    rb = tile(R)
    yb = tile(Y).mean(axis=(1, 2))
    structure = tile(np.abs(band(Y, 1.0, 4.0))).mean(axis=(1, 2))
    edges = np.quantile(yb, np.linspace(0, 1, strata + 1))
    st = np.clip(np.searchsorted(edges, yb, side="right") - 1, 0, strata - 1)
    rng = np.random.default_rng(seed)
    pick = np.arange(len(rb))
    for k in range(strata):
        ix = np.nonzero(st == k)[0]
        if not ix.size:
            continue
        flat = ix[structure[ix] <= np.percentile(structure[ix], 30)]
        pick[ix] = rng.choice(flat if flat.size >= 8 else ix, size=ix.size, replace=True)
    out[:H, :W] = rb[pick].reshape(H // blk, W // blk, blk, blk).swapaxes(1, 2).reshape(H, W)
    return out


def star_list(I: np.ndarray, valid: np.ndarray, nmax: int = 300) -> list[tuple[int, int]]:
    """Up to nmax isolated, unsaturated stars, brightest first."""
    sm = g(I, 1.0)
    bg = g(I, 8.0)
    hi = np.percentile(sm, 99.99)
    peak = (sm == cv2.dilate(sm, np.ones((15, 15), np.uint8))) & (sm - bg > 0.15 * (hi - np.median(bg))) \
        & (sm < 0.85 * hi) & valid
    ys, xs = np.nonzero(peak)
    keep = []
    for y, x in sorted(zip(ys, xs), key=lambda t: -sm[t[0], t[1]]):
        if 8 <= y < I.shape[0] - 8 and 8 <= x < I.shape[1] - 8 and all(abs(y - a) > 10 or abs(x - b) > 10 for a, b in keep):
            keep.append((y, x))
        if len(keep) >= nmax:
            break
    return keep


YY, XX = np.mgrid[-5:6, -5:6]
D2, DISC = YY ** 2 + XX ** 2, (YY ** 2 + XX ** 2) <= 25


def star_radius(A: np.ndarray, y: int, x: int) -> tuple[float, float]:
    """Flux-weighted rms radius (px) and peak above the local sky of the star at (y, x)."""
    w = A[y - 5:y + 6, x - 5:x + 6]
    ring = np.concatenate([w[0], w[-1], w[:, 0], w[:, -1]])
    f = np.clip(w - np.median(ring), 0, None) * DISC
    return float(np.sqrt((f * D2).sum() / max(f.sum(), 1e-12))), float(f.max())


def fwhm(Y: np.ndarray) -> dict:
    """Median star FWHM of one picture (a 2-D Gaussian's FWHM = 1.665 x its flux-weighted rms radius)."""
    valid = Y < 0.97 * Y.max()
    r = [star_radius(Y, y, x)[0] for y, x in star_list(Y, valid)]
    r = [v for v in r if v > 0]
    return {"n": len(r), "fwhm_px": round(1.665 * float(np.median(r)), 3) if r else None}


def stars(I: np.ndarray, O: np.ndarray, valid: np.ndarray, nmax: int = 300) -> dict:
    keep = star_list(I, valid, nmax)
    yy, xx = np.mgrid[-5:6, -5:6]
    d2, disc = yy ** 2 + xx ** 2, (yy ** 2 + xx ** 2) <= 25
    rr, pk = [], []
    for y, x in keep:
        rad, pks = [], []
        for A in (I, O):
            w = A[y - 5:y + 6, x - 5:x + 6]
            ring = np.concatenate([w[0], w[-1], w[:, 0], w[:, -1]])
            f = np.clip(w - np.median(ring), 0, None) * disc
            rad.append(np.sqrt((f * d2).sum() / max(f.sum(), 1e-12)))
            pks.append(f.max())
        if rad[0] > 0 and pks[0] > 0:
            rr.append(rad[1] / rad[0]); pk.append(pks[1] / pks[0])
    if not rr:
        return {"n": 0}
    return {"n": len(rr), "size_change": float(np.median(rr) - 1), "peak_change": float(np.median(pk) - 1)}


def judge(I3: np.ndarray, O3: np.ndarray, node: str) -> dict:
    I, O = lum(I3), lum(O3)
    hi = max(float(np.percentile(I, 99.995)), 1e-9)
    valid = (I < 0.97 * I.max()) & (I3.max(axis=2) < 0.995 * max(float(I3.max()), 1e-9))
    smask = star_mask(I)
    res = {"node": node, "shape": list(I.shape)}
    real = {"structure": kept(I, O, ~smask, valid), "stars": kept(I, O, smask, valid)}
    # calibration: a perfect denoiser on the same picture with the same amount of (scrambled) removed noise
    Ip = O + scramble(I - O, O)
    validp = valid & (Ip < 0.97 * Ip.max())
    oracle = {"structure": kept(Ip, O, ~smask, validp), "stars": kept(Ip, O, smask, validp)}
    blurs = {s: {"structure": kept(Ip, g(O, s), ~smask, validp)} for s in BLUR_ANCHORS}
    res["bands"] = {}
    worst = 0.0
    for name, _, _ in BANDS:
        row = {}
        for part in ("structure", "stars"):
            k, ko = real[part][name]["kept"], oracle[part][name]["kept"]
            if k is None or ko is None or ko <= 0:
                row[part] = {"kept": k, "n": real[part][name]["n"]}
                continue
            removed = 1 - k / ko
            row[part] = {"kept": round(k, 4), "oracle": round(ko, 4), "removed": round(removed, 4),
                         "n": real[part][name]["n"]}
            if part == "structure":
                worst = max(worst, removed)
                # blur equivalent: interpolate the anchors' removed fractions (0 px -> 0)
                xs, ys = [0.0], [0.0]
                for s in BLUR_ANCHORS:
                    kb = blurs[s]["structure"][name]["kept"]
                    if kb is not None:
                        xs.append(s); ys.append(1 - kb / ko)
                if len(xs) > 1 and ys[-1] > 0:
                    row[part]["blur_eq_px"] = round(float(np.interp(max(removed, 0), ys, xs, right=xs[-1])), 2)
                    row[part]["anchor_removed"] = {f"{s}px": round(v, 3) for s, v in zip(xs[1:], ys[1:])}
        res["bands"][name] = row
    st = stars(I, O, valid)
    res["stars"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in st.items()}
    grow = st.get("size_change", 0.0) or 0.0
    res["worst_structure_removed"] = round(worst, 4)
    res["ok"] = bool(worst <= LOSS_MAX and grow <= STAR_GROWTH_MAX)
    res["why"] = (f"worst band loses {worst:.1%} of its strong structure (max {LOSS_MAX:.0%}); stars "
                  f"{grow:+.1%} radius, {st.get('peak_change', 0):+.1%} peak")
    return res


def grain(Y: np.ndarray) -> float:
    """Sky grain: robust sigma of the finest band over the darkest half of the picture, stars left out."""
    s1, s2 = BANDS[0][1], BANDS[0][2]
    f = band(Y, s1, s2)
    sky = (Y <= np.percentile(Y, 50)) & ~star_mask(Y)
    return float(1.4826 * np.median(np.abs(f[sky] - np.median(f[sky])))) if sky.any() else float("nan")


def safe_blend(I3: np.ndarray, O3: np.ndarray, node: str, worst: float) -> dict:
    """Owner 12-12 "leave the denoisers on but just make sure they are not taking detail away": the strongest global
    blend input + a (output - input) whose every band keeps its detail (the same judge), and the sky grain it still
    removes. One number for the whole picture (no masks, no regions). Removal scales about linearly with a, so start
    at the linear guess and step down until the judge passes."""
    g0, g1 = grain(lum(I3)), grain(lum(O3))
    a = min(1.0, 0.9 * LOSS_MAX / max(worst, 1e-6))
    for _ in range(6):
        r = judge(I3, I3 + a * (O3 - I3), node)
        if r["ok"]:
            ga = grain(lum(I3 + a * (O3 - I3)))
            return {"blend": round(a, 3), "worst_removed": r["worst_structure_removed"],
                    "grain_cut_full": round(1 - g1 / g0, 3), "grain_cut_at_blend": round(1 - ga / g0, 3)}
        a *= 0.7
    return {"blend": 0.0, "grain_cut_full": round(1 - g1 / g0, 3), "grain_cut_at_blend": 0.0}


def pairs(run: Path) -> list[tuple[str, Path, Path]]:
    w = run / "work" if (run / "work").is_dir() else run
    pcc = sorted(w.glob("*_pcc.fits"))
    if not pcc:
        return []
    L = pcc[0].name[:-len("_pcc.fits")]
    fin = next((w / f"{L}{s}.fits" for s in ("_finished_bf", "_finished") if (w / f"{L}{s}.fits").exists()), None)
    dn = next((w / f"{L}{s}.fits" for s in ("_finished_dn2", "_finished_dn") if (w / f"{L}{s}.fits").exists()), None)
    out = [("Linear AI denoise (GraXpert)", w / f"{L}_pcc.fits", w / f"{L}_pccden.fits")]
    if fin and dn:
        out.append(("Final AI denoise (GraXpert)", fin, dn))
        if (w / f"{L}_finished_rs.fits").exists():
            out.append(("Final AI denoise + star restore", fin, w / f"{L}_finished_rs.fits"))
    out.append(("DSND final", w / f"{L}_predsnd.png", w / f"{L}_postdsnd.png"))
    return [(n, a, b) for n, a, b in out if a.exists() and b.exists()]


def load_sub(p: Path) -> np.ndarray:
    """A raw Seestar sub (Bayer GRBG) as luminance."""
    from astropy.io import fits
    d = np.asarray(fits.getdata(str(p)))
    if d.ndim == 2:
        d = cv2.cvtColor(np.clip(d, 0, 65535).astype(np.uint16), cv2.COLOR_BayerGB2GRAY).astype(np.float32) / 65535
        return d
    return lum(load(p))


def trace(run: Path | None, imgs: list[str], subs_glob: str, nsubs: int, filt: str) -> dict:
    """Where do stars grow? FWHM of the sharpest subs, then the master, then each stage picture of a kept render."""
    import glob as _glob
    res = {"measured": time.strftime("%Y-%m-%d %H:%M"), "subs": None, "stages": []}
    if subs_glob:
        from astropy.io import fits
        cand = sorted(_glob.glob(subs_glob))
        if filt:
            cand = [c for c in cand if str(fits.getheader(c).get("FILTER", "")).upper() == filt.upper()]
        rng = np.random.default_rng(3)
        pick = [cand[i] for i in sorted(rng.choice(len(cand), size=min(nsubs, len(cand)), replace=False))] if cand else []
        f = [(fwhm(load_sub(Path(c)))["fwhm_px"], Path(c).name) for c in pick]
        f = sorted([x for x in f if x[0]], key=lambda t: t[0])
        if f:
            res["subs"] = {"n": len(f), "best_fwhm_px": f[0][0], "best": f[0][1],
                           "median_fwhm_px": round(float(np.median([x[0] for x in f])), 3)}
            print(f"subs ({len(f)} of {len(cand)}): best FWHM {f[0][0]:.2f} px, median {res['subs']['median_fwhm_px']:.2f} px")
    files = [Path(x) for x in imgs]
    if run:
        st = [q for d in (run / "work", run / "out") if d.is_dir() for q in d.iterdir()
              if q.suffix.lower() in (".fits", ".fit", ".png", ".tif", ".tiff") and "mask" not in q.name.lower()
              and q.stat().st_size > 1e6]
        files += sorted(st, key=lambda q: q.stat().st_mtime)
    prev = res["subs"]["median_fwhm_px"] if res["subs"] else None
    for q in files:
        try:
            m = fwhm(lum(load(q)))
        except Exception as e:                                               # noqa: BLE001
            m = {"n": 0, "fwhm_px": None, "error": type(e).__name__}
        step = (m["fwhm_px"] / prev - 1) if (m["fwhm_px"] and prev) else None
        res["stages"].append({"file": q.name, **m, "step": round(step, 4) if step is not None else None})
        print(f"  {q.name:48s} FWHM {m['fwhm_px'] or float('nan'):5.2f} px (n {m['n']:3d})"
              + (f"  {step:+.1%} vs previous" if step is not None else ""), flush=True)
        prev = m["fwhm_px"] or prev
    steps = [x for x in res["stages"] if x.get("step") is not None]
    if steps:
        big = max(steps, key=lambda x: x["step"])
        res["biggest_step"] = big
        first, last = res["stages"][0].get("fwhm_px"), res["stages"][-1].get("fwhm_px")
        res["summary"] = (f"stars: subs median {res['subs']['median_fwhm_px'] if res['subs'] else '?'} px "
                          f"(best {res['subs']['best_fwhm_px'] if res['subs'] else '?'}), first stage {first} px, "
                          f"final {last} px; biggest growth {big['step']:+.0%} at {big['file']}")
        res["ok"] = True
    else:
        res["ok"], res["summary"] = False, "no stage measured"
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", nargs="?", help="a kept render work folder (run_<id>_*)")
    ap.add_argument("--pair", nargs=2, metavar=("IN", "OUT"))
    ap.add_argument("--node", default="pair")
    ap.add_argument("--target", default="")
    ap.add_argument("--record", help="merge this target's verdict into a JSON ledger")
    ap.add_argument("--sweep", action="store_true", help="for a node that loses detail, find the strongest safe blend")
    ap.add_argument("--trace", action="store_true", help="star-size trace instead: subs -> master -> each stage")
    ap.add_argument("--trace-img", nargs="*", default=[], help="pictures measured before the run's stages (the master)")
    ap.add_argument("--subs", default="", help="glob of raw subs for the sharpest-sub reference")
    ap.add_argument("--nsubs", type=int, default=30)
    ap.add_argument("--filter", default="", help="only subs with this FILTER header (IRCUT / LP)")
    ap.add_argument("--trace-out", help="write the trace JSON here")
    a = ap.parse_args()
    if a.trace:
        res = trace(Path(a.run) if a.run else None, a.trace_img, a.subs, a.nsubs, a.filter)
        if a.trace_out:
            o = Path(a.trace_out) if Path(a.trace_out).is_absolute() else ROOT / a.trace_out
            o.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
        print(res.get("summary", ""))
        return 0 if res.get("ok") else 1
    todo = [(a.node, Path(a.pair[0]), Path(a.pair[1]))] if a.pair else pairs(Path(a.run))
    if not todo:
        print("no denoise before/after pairs found (was the work folder kept with ASIP_KEEP_WORK=1?)")
        return 2
    results = []
    for node, i, o in todo:
        I3, O3 = load(i), load(o)
        if I3.shape != O3.shape:
            results.append({"node": node, "ok": False, "why": f"shapes differ {I3.shape} vs {O3.shape}"})
            continue
        r = judge(I3, O3, node)
        r["input"], r["output"] = i.name, o.name
        if not r["ok"] and a.sweep:
            r["safe"] = safe_blend(I3, O3, node, r["worst_structure_removed"])
        print(f"{node:34s} {'ok ' if r['ok'] else 'LOSS'}  " + "  ".join(
            f"{b} {v['structure'].get('removed', float('nan')):+.1%}" + (f" (~{v['structure']['blur_eq_px']}px)"
                                                                          if 'blur_eq_px' in v['structure'] else "")
            for b, v in r["bands"].items()) + f" | stars {r['stars'].get('size_change', float('nan')):+.1%} size, "
            f"{r['stars'].get('peak_change', float('nan')):+.1%} peak (n {r['stars'].get('n', 0)})", flush=True)
        if r.get("safe"):
            sf = r["safe"]
            print(f"{'':34s} safe strength x{sf['blend']:.2f} (worst band {sf.get('worst_removed', 0):+.1%}); sky grain cut "
                  f"{sf['grain_cut_full']:.0%} at full strength -> {sf['grain_cut_at_blend']:.0%} at the safe strength",
                  flush=True)
        results.append(r)
    ok = all(r["ok"] for r in results)
    if a.record:
        p = Path(a.record) if Path(a.record).is_absolute() else ROOT / a.record
        led = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"targets": {}}
        led["targets"][a.target or Path(a.run or a.pair[0]).name] = {
            "measured": time.strftime("%Y-%m-%d %H:%M"), "ok": ok, "nodes": results}
        led["rule"] = (f"strong structure (|band| > {K_SIGMA:g} sigma) lost per band <= {LOSS_MAX:.0%} against a "
                       f"perfect-denoiser reference; star radius growth <= {STAR_GROWTH_MAX:.0%}")
        p.write_text(json.dumps(led, indent=1) + "\n", encoding="utf-8")
    print("ALL NODES KEEP THEIR INPUT'S DETAIL" if ok else "A NODE TAKES DETAIL AWAY (see LOSS rows)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
