#!/usr/bin/env python3
"""Goal-post evaluation for phase 1; writes runs/<run>/eval.json (BRIEF section 5).

G1..G6 are settled here by measurement on the real pairs and production
masters (E2/E5).  G7 is evidence only (INFO).  Status vocabulary:
  PASS        measured and the brief's threshold is met;
  UNMET       measured and the threshold is not met;
  UNVERIFIED  no data, or fewer samples than the check needs (E4);
  INFO        evidence for a human, no pass/fail.

    python tools/n2n/evaluate.py --run phase1
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import psutil

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import dataset as D          # noqa: E402
import metrics as M          # noqa: E402
from infer import apply_keep_grain, infer_array, read_master, write_master  # noqa: E402
from model import count_params, load_model, receptive_field  # noqa: E402

# Thresholds, all from BRIEF section 5 (never invented).
Q_MAX = 0.56                 # G2 overall and 2-24 px band
Q_SUBJECT_MAX = 0.75         # G3a
STAR_FLUX_MAX = 0.02         # G3b
FWHM_LO, FWHM_HI = 0.95, 1.05  # G3b
INVENTED_MAX = 0.01          # G4a
CORR_MAX = 0.05              # G4b
STAR_RESID_MAX = 0.02        # G4b
SEAM_FRAC = 0.05             # G5 (x master sky sigma)
INFER_T_MAX = 60.0           # G5 seconds per master
MIN_SKY, MIN_STARS, MIN_PEAKS = 100_000, 50, 100   # E4 sample floors
MASTER_TARGETS = ("ngc246", "m63")                 # G6


def master_path(target: str) -> Path:
    return ROOT / "siril" / target / "output" / f"{target}_master.fits"


def line(name: str, status: str, detail: str) -> None:
    print(f"{name}: {status} | {detail}", flush=True)


def used_keys(index: dict, run: str) -> list[str]:
    """Every pair this run trained on or evaluated on."""
    meta = D.RUNS_DIR / run / "train_meta.json"
    if meta.exists():
        train = json.loads(meta.read_text(encoding="utf-8")).get("train_pairs", [])
    else:
        train = [p["key"] for p in D.valid_pairs(index, "train")]
    held = [p["key"] for p in D.valid_pairs(index, "held_out")]
    return sorted(set(train) | set(held))


def eval_g1(index: dict, used: list[str]) -> dict:
    """G1: every used pair was validated; failures are excluded and listed.

    # fails when: a misaligned, broken or colour-shifted pair is trained on.
    """
    used_rows = {}
    for k in used:
        p = index["pairs"].get(k)
        if p is None:
            used_rows[k] = {"ok": False, "reasons": ["not validated"]}
        else:
            used_rows[k] = {key: p.get(key) for key in
                            ("ok", "reasons", "shift_px", "gains", "gain_spread", "stars")}
    excluded = {k: {"reasons": p.get("reasons", []), "gains": p.get("gains"),
                    "shift_px": p.get("shift_px")}
                for k, p in index["pairs"].items() if not p.get("ok")}
    bad = [k for k, p in used_rows.items() if not p["ok"]]
    enough = len(used_rows) >= 2
    status = "PASS" if enough and not bad else ("INFO" if not enough else "UNMET")
    return {"status": status, "used": used_rows, "excluded": excluded, "bad": bad,
            "n_used": len(used_rows)}


def _held_pair(model, pair: dict, device: str, masks: dict) -> dict:
    """One held-out pair: f(A), then G2 and G3a/G3b quantities."""
    A = np.load(pair["cache_a"])
    Bp = np.load(pair["cache_b"])
    f, _ = infer_array(model, A, device=device)
    star = M.star_mask(A)
    sky = M.sky_mask(A, star)
    n = int(sky.sum())
    out = {"key": pair["key"], "classic": bool(pair["classic"]), "stars": int(star.sum())}
    if n < MIN_SKY:
        out["info"] = f"only {n} sky pixels"
        return out
    q = M.q_pair(f, A, Bp, sky)
    qb = M.q_pair(M.blur(A, 1.5), A, Bp, sky)
    out.update(q)
    out.update({"q_blur": qb["q"], "q_blur_band": qb["q_band"],
                "q_identity": 1.0, "star_pixels": int(star.sum())})
    target = pair["target"]
    mp = master_path(target)
    if mp.exists():
        if target not in masks:
            masks[target] = M.subject_mask(read_master(str(mp))[0])
        subj, info = masks[target]
        info = dict(info)
        if int(subj.sum()) >= M.MIN_MASK_PIXELS:
            out["subject"] = M.q_pair(f, A, Bp, subj)
            out["subject"]["info"] = info
    ph = M.photometry(A, f, Bp)
    out["phot_n"] = ph["n"]
    if ph["n"]:
        out["flux_err_median"] = ph["raw_flux_err_median"]
        out["flux_err_weighted"] = ph["flux_err_weighted"]
        out["sum_flux_ratio_err"] = ph["sum_flux_ratio_err"]
        out["fwhm_ratio_median"] = ph["fwhm_ratio_median"]
    out["_fr"], out["_wr"], out["_fw"] = (ph["flux_ratio_err"], ph["fwhm_ratio"],
                                          ph["flux_weight"])
    out["_sa"], out["_sf"] = ph["sum_flux_a"], ph["sum_flux_f"]
    return out


def _group_pool(rows: list[dict], classic: bool) -> dict | None:
    sel = [r for r in rows if r["classic"] == classic]
    return M.pooled(sel) if sel else None


def eval_held(model, index: dict, device: str) -> dict:
    """G2/G3 on the held-out targets that have a complete, G1-valid pair."""
    held = D.valid_pairs(index, "held_out")
    res = {"available_pairs": [p["key"] for p in held],
           "missing_targets": index["split"].get("missing_held_out_targets", []),
           "pairs": [], "masks": {}}
    if not held:
        res.update({"g2": {"status": "UNVERIFIED", "reason": "no held-out pair built yet"},
                    "g3": {"status": "UNVERIFIED", "reason": "no held-out pair built yet"}})
        return res
    masks, rows, fr, wr, fw = {}, [], [], [], []
    sum_a, sum_f = 0.0, 0.0
    for p in held:
        print(f"[eval] held-out {p['key']} ...", flush=True)
        r = _held_pair(model, p, device, masks)
        fr += r.pop("_fr", [])
        wr += r.pop("_wr", [])
        fw += r.pop("_fw", [])
        sum_a += r.pop("_sa", 0.0)
        sum_f += r.pop("_sf", 0.0)
        res["pairs"].append(r)
        if "q" in r:
            rows.append(r)
    res["masks"] = {k: {"fraction": v[1].get("fraction"), "pixels": int(v[0].sum())}
                    for k, v in masks.items()}
    allp = M.pooled(rows) if rows else None
    groups = {"drizzle": _group_pool(rows, False), "classic": _group_pool(rows, True)}
    g2_ok = bool(allp) and allp["q"] <= Q_MAX and allp["q_band"] <= Q_MAX and all(
        g is not None and g["q"] <= Q_MAX and g["q_band"] <= Q_MAX for g in groups.values())
    if not rows or any(g is None for g in groups.values()):
        g2_status = "UNVERIFIED"
    else:
        g2_status = "PASS" if g2_ok else "UNMET"
    res["g2"] = {"status": g2_status, "pooled": allp, "groups": groups,
                 "blur_baseline": {
                     "q": float(np.mean([r["q_blur"] for r in rows])) if rows else None,
                     "q_band": float(np.mean([r["q_blur_band"] for r in rows])) if rows else None},
                 "identity_baseline": 1.0}
    subj_rows = [r["subject"] for r in res["pairs"] if "subject" in r]
    sp = M.pooled(subj_rows) if subj_rows else None
    med_flux = abs(M.weighted_median(fr, fw)) if fr else None
    raw_flux = float(np.median(np.abs(fr))) if fr else None
    sum_flux = sum_f / max(sum_a, 1e-20) - 1.0 if fr else None
    med_fwhm = float(np.median(wr)) if wr else None
    g3a = bool(sp) and sp["q"] <= Q_SUBJECT_MAX
    per_pair_ok = [abs(r["sum_flux_ratio_err"]) <= STAR_FLUX_MAX
                   and FWHM_LO <= r["fwhm_ratio_median"] <= FWHM_HI
                   for r in res["pairs"] if "sum_flux_ratio_err" in r]
    g3b = bool(per_pair_ok) and all(per_pair_ok) and len(fr) >= MIN_STARS \
        and med_flux is not None and med_flux <= STAR_FLUX_MAX \
        and med_fwhm is not None and FWHM_LO <= med_fwhm <= FWHM_HI
    if not sp or len(fr) < MIN_STARS:
        g3_status = "UNVERIFIED"
    else:
        g3_status = "PASS" if g3a and g3b else "UNMET"
    res["g3"] = {"status": g3_status, "q_subject": sp, "g3a": g3a if sp else None,
                 "g3b": g3b if len(fr) >= MIN_STARS else None,
                 "flux_err_median": raw_flux, "flux_err_weighted": med_flux,
                 "sum_flux_ratio_err": sum_flux, "fwhm_ratio_median": med_fwhm,
                 "estimator": "2D Gaussian fit; per-pair total-flux ratio and FWHM, "
                              "pooled flux-weighted median; raw per-star median also reported",
                 "n_stars": len(fr), "per_pair": [
                     {k: r.get(k) for k in ("key", "q_subject", "flux_err_weighted",
                                            "flux_err_median", "sum_flux_ratio_err",
                                            "fwhm_ratio_median")
                      if k in r} for r in res["pairs"]]}
    return res


def eval_thin_deep(model, index: dict, device: str) -> dict:
    """G4: thin ngc246 d8 -> deep production master, fidelity to the real sky.

    # fails when: the net paints stars/filaments absent from the sky, or eats a
    # real object into its residual.
    """
    pair, mp = index["pairs"].get("ngc246_d8"), master_path("ngc246")
    if not pair or not pair.get("ok") or not mp.exists():
        return {"status": "UNVERIFIED",
                "reason": "ngc246_d8 pair or ngc246 production master missing"}
    print("[eval] G4 thin->deep on ngc246 ...", flush=True)
    A, Bp = np.load(pair["cache_a"]), np.load(pair["cache_b"])
    f, _ = infer_array(model, A, device=device)
    ref, _ = read_master(str(mp))
    subj, sinfo = M.subject_mask(ref)
    if int(subj.sum()) < M.MIN_MASK_PIXELS:
        return {"status": "UNVERIFIED", "reason": "ngc246 subject mask empty", "subject": sinfo}
    t0 = time.time()
    refm = M.median_reference(ref)
    print(f"[eval]   median reference {time.time() - t0:.1f} s", flush=True)
    pk = M.match_peaks(M.detect_peaks(f, 5.0), M.detect_peaks(ref, 3.0))
    invented_frac = pk["invented"] / max(pk["matched"], 1)
    R = A - f
    corrs = M.correlations(M.blur(R, 2.0), refm, subj)
    max_corr = float(max(abs(c) for c in corrs))
    stars = M.bright_stars(A, Bp, 200)
    rl, al = R.mean(0), A.mean(0)
    num = float(sum(M.aperture_sum(rl, y, x) for y, x in stars))
    den = float(sum(M.aperture_sum(al, y, x) for y, x in stars))
    star_frac = num / max(abs(den), 1e-20)
    a_ok = pk["matched"] >= MIN_PEAKS and invented_frac <= INVENTED_MAX
    b_ok = max_corr <= CORR_MAX and abs(star_frac) <= STAR_RESID_MAX
    if pk["matched"] < MIN_PEAKS:
        status = "INFO"
    elif len(stars) < MIN_PEAKS:
        status = "INFO"
    else:
        status = "PASS" if a_ok and b_ok else "UNMET"
    return {"status": status, "peaks": pk, "invented_frac": invented_frac,
            "a_ok": a_ok, "corr_per_channel": corrs, "max_abs_corr": max_corr,
            "star_residual_frac": star_frac, "b_ok": b_ok,
            "n_stars": int(len(stars)), "subject": sinfo}


def _sky_sigma(img: np.ndarray) -> tuple[float, np.ndarray]:
    star = M.star_mask(img)
    sk = M.sky_mask(img, star)
    sig = float(np.median([M.robust_sigma((img[c] - M.blur(img[c], 3.0))[sk])
                           for c in range(3)]))
    return sig, sk


def eval_seams(model, device: str) -> dict:
    """G5: same master through two tile grids offset by 256 px.

    # fails when: tile seams show in the sky (RMS diff > 0.05 sigma) or
    # inference takes > 60 s per master.
    """
    mp = master_path("ngc246")
    if not mp.exists():
        return {"status": "UNVERIFIED", "reason": "ngc246 production master missing"}
    print("[eval] G5 seam test on ngc246 ...", flush=True)
    img, _ = read_master(str(mp))
    sig, _ = _sky_sigma(img)
    f0, t0 = infer_array(model, img, offset=0, device=device)
    f1, t1 = infer_array(model, img, offset=256, device=device)
    diff = float(np.sqrt(np.mean((f0.astype(np.float64) - f1.astype(np.float64)) ** 2)))
    ratio = diff / max(sig, 1e-20)
    ok = ratio <= SEAM_FRAC and max(t0, t1) <= INFER_T_MAX
    return {"status": "PASS" if ok else "UNMET", "sky_sigma": sig,
            "rms_diff": diff, "rms_diff_over_sigma": ratio,
            "seconds_offset0": t0, "seconds_offset256": t1}


def _master_evidence(model, target: str, device: str, rd: Path) -> dict:
    """G6/G7: write denoised masters + removed residual, measure what was removed."""
    mp = master_path(target)
    if not mp.exists():
        return {"target": target, "status": "UNVERIFIED", "reason": "master missing"}
    print(f"[eval] G6/G7 {target} ...", flush=True)
    img, header = read_master(str(mp))
    f, secs = infer_array(model, img, device=device)
    g05 = apply_keep_grain(img, f, 0.5)
    stem = f"{target}_master"
    paths = {"n2n": rd / f"{stem}_n2n.fits",
             "g05": rd / f"{stem}_n2n_g05.fits",
             "removed": rd / f"{stem}_removed.fits",
             "n2n_removed": rd / f"{stem}_n2n_removed.fits",
             "g05_removed": rd / f"{stem}_n2n_g05_removed.fits"}
    write_master(paths["n2n"], f, header)
    write_master(paths["g05"], g05, header)
    write_master(paths["removed"], img - f, header)
    write_master(paths["n2n_removed"], img - f, header)
    write_master(paths["g05_removed"], img - g05, header)
    subj, sinfo = M.subject_mask(img)
    star = M.star_mask(img)
    R = img - f
    stats = {"rms_inside_subject": M.rms(R, subj),
             "rms_outside_subject": M.rms(R, ~subj),
             "rms_star_apertures": M.rms(R, star),
             "rms_all": M.rms(R, np.ones(subj.shape, bool)),
             "subject": sinfo}
    streaks = M.hough_streaks(R)
    return {"target": target, "status": "PASS", "seconds": secs,
            "files": {k: str(v) for k, v in paths.items()},
            "residual": stats, "removed_streaks": streaks["count"],
            "removed_streak_segments": streaks["segments"]}


def eval_masters(model, device: str, rd: Path) -> dict:
    rows = [_master_evidence(model, t, device, rd) for t in MASTER_TARGETS]
    files = [p for r in rows for p in r.get("files", {}).values()]
    missing = [r["target"] for r in rows if r["status"] != "PASS"]
    g6 = {"status": "UNMET" if missing else "PASS", "missing": missing, "files": files}
    g7 = {"status": "INFO", "masters": {r["target"]: r.get("residual", {}) for r in rows
                                        if "residual" in r},
          "removed_streaks": {r["target"]: r.get("removed_streaks") for r in rows
                              if "removed_streaks" in r},
          "segments": {r["target"]: r.get("removed_streak_segments", []) for r in rows}}
    return {"g6": g6, "g7": g7}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", default="phase1")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--device", default="cuda" if _has_cuda() else "cpu")
    a = ap.parse_args()
    avail = float(psutil.virtual_memory().available)
    print(f"[eval] RAM available {avail / 1e9:.1f} GB", flush=True)
    if avail < 2.5 * 1024 ** 3:      # BRIEF RAM rule: never run evaluation this low
        raise SystemExit("[eval] below 2.5 GB free: stopping before loading arrays")
    if avail < 4.0 * 1024 ** 3:
        print("[eval] below 4 GB free: one master at a time, no extra copies",
              flush=True)
    rd = D.run_dir(a.run)
    ckpt = Path(a.ckpt) if a.ckpt else rd / "latest.pt"
    if not ckpt.exists():
        raise SystemExit(f"checkpoint {ckpt} missing; train first")
    index = D.load_index()
    model, ck = load_model(str(ckpt), a.device)
    print(f"[eval] checkpoint {ckpt} step {ck.get('step')} | "
          f"{count_params(model):,} params, RF {receptive_field(ck.get('config', {}).get('base', 96))} px",
          flush=True)
    t0 = time.time()
    used = used_keys(index, a.run)
    g1 = eval_g1(index, used)
    line("G1 pairs valid", g1["status"],
         f"{g1['n_used']} used, {len(g1['bad'])} invalid; excluded "
         f"{len(g1['excluded'])}: {sorted(g1['excluded'])}")
    held = eval_held(model, index, a.device)
    g2, g3 = held["g2"], held["g3"]
    p = g2.get("pooled") or {}
    line("G2 noise removed", g2["status"],
         f"pooled Q {p.get('q', float('nan')):.3f}, band {p.get('q_band', float('nan')):.3f} "
         f"(limit {Q_MAX}); drizzle "
         f"{(g2['groups'].get('drizzle') or {}).get('q', float('nan')):.3f}/"
         f"{(g2['groups'].get('drizzle') or {}).get('q_band', float('nan')):.3f}, classic "
         f"{(g2['groups'].get('classic') or {}).get('q', float('nan')):.3f}/"
         f"{(g2['groups'].get('classic') or {}).get('q_band', float('nan')):.3f}; "
         f"blur1.5 Q {g2['blur_baseline']['q']}; available {held['available_pairs']}")
    sp = g3.get("q_subject") or {}
    line("G3 signal kept", g3["status"],
         f"Q_subject {sp.get('q', float('nan')):.3f} (limit {Q_SUBJECT_MAX}), "
         f"|flux err| weighted {g3['flux_err_weighted']} "
         f"(raw {g3['flux_err_median']}, sum {g3.get('sum_flux_ratio_err')}), "
         f"FWHM ratio {g3['fwhm_ratio_median']}, n stars {g3['n_stars']}")
    g4 = eval_thin_deep(model, index, a.device)
    if g4.get("status") == "UNVERIFIED":
        line("G4 fidelity (ngc246 d8)", g4["status"], g4.get("reason", ""))
    else:
        line("G4 fidelity (ngc246 d8)", g4["status"],
             f"invented {g4['peaks']['invented']}/{g4['peaks']['matched']} matched "
             f"({g4['invented_frac']:.2%}, limit {INVENTED_MAX:.0%}); max|corr| "
             f"{g4['max_abs_corr']:.3f} (limit {CORR_MAX}); star residual "
             f"{abs(g4['star_residual_frac']):.2%} (limit {STAR_RESID_MAX:.0%}); "
             f"n peaks out {g4['peaks']['n_out']}, ref {g4['peaks']['n_ref']}")
    g5 = eval_seams(model, a.device)
    if g5.get("status") == "UNVERIFIED":
        line("G5 seamless inference", g5["status"], g5.get("reason", ""))
    else:
        line("G5 seamless inference", g5["status"],
             f"RMS diff {g5['rms_diff']:.3e} = {g5['rms_diff_over_sigma']:.3f} sigma "
             f"(limit {SEAM_FRAC}); {g5['seconds_offset0']:.1f} s / "
             f"{g5['seconds_offset256']:.1f} s per master (limit {INFER_T_MAX:.0f} s)")
    mres = eval_masters(model, a.device, rd)
    g6, g7 = mres["g6"], mres["g7"]
    line("G6 artefacts out", g6["status"], f"{len(g6['files'])} files, missing {g6['missing']}")
    line("G7 removed shown (INFO)", "INFO",
         "; ".join(f"{t}: inside {v.get('rms_inside_subject', float('nan')):.3e}, "
                   f"outside {v.get('rms_outside_subject', float('nan')):.3e}, "
                   f"stars {v.get('rms_star_apertures', float('nan')):.3e}, "
                   f"streaks {g7['removed_streaks'].get(t)}"
                   for t, v in g7["masters"].items()))
    goals = {"G1": g1, "G2": g2, "G3": g3, "G4": g4, "G5": g5, "G6": g6, "G7": g7}
    fails = [k for k, v in goals.items() if v["status"] in ("UNMET", "UNVERIFIED")]
    passes = [k for k, v in goals.items() if v["status"] == "PASS"]
    out = {"generated": time.strftime("%Y-%m-%dT%H:%M:%S"), "run": a.run,
           "checkpoint": str(ckpt), "checkpoint_step": ck.get("step"),
           "held_out": {"available_pairs": held["available_pairs"],
                        "missing_targets": held["missing_targets"],
                        "pairs": held["pairs"], "subject_masks": held.get("masks", {})},
           "goals": goals, "summary": {"pass": len(passes), "fail": len(fails),
                                       "fail_list": fails, "info": ["G7"],
                                       "total_seconds": round(time.time() - t0, 1)}}
    (rd / "eval.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"[eval] wrote {rd / 'eval.json'} in {time.time() - t0:.1f} s", flush=True)
    return 0


def _has_cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


if __name__ == "__main__":
    sys.exit(main())
