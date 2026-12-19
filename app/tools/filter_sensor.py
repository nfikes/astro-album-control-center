"""Filter sensor: tell a sub's filter from its PIXELS alone, with no name tag or header (owner 2026-12-10).

Owner: "Take every labeled IRCUT sub and every LP dualband sub, is it possible to tell them apart without any clue?
Can we train a ML model to identify if a frame has a certain filter esque property to it when you compare the beyer
filter magnitudes and color shifts etc?"  Purpose: an external filter on the Seestar (the planned SII+OIII) still gets
an IRCUT/LP name tag, so a sub whose pixels disagree with its tag must be held, never stacked silently.

    python tools/filter_sensor.py build [--per 40]     features of labelled subs -> experiments/filter_sensor/features.csv
    python tools/filter_sensor.py train                fit + held-out tests -> data/filter_sensor_model.json + report
    python tools/filter_sensor.py classify <sub.fit>   the pixel verdict and its confidence

Labels come from the Seestar NAME tag (every light frame carries one). The model is a logistic regression stored as
plain JSON (means, scales, weights): portable to the public app, no pickle. Content trap: LP subs are mostly nebulae
and IRCUT mostly galaxies, so a model could learn "nebula = LP". The sky-only feature set is the default, and the
report's key test is the targets shot through BOTH filters plus the archive's other-filter subs (M 31's LP hour).
Reads only pixel data plus the BAYERPAT and EXPTIME keys: no other header value is read or written anywhere.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "pipeline")]
import sub_filter as SF  # noqa: E402

OUT = ROOT / "experiments" / "filter_sensor"
FEATS = OUT / "features.csv"
MODEL = ROOT / "data" / "filter_sensor_model.json"
SKY = ["lvl_r", "lvl_g", "lvl_b", "sky_rg", "sky_bg", "raw_rg", "raw_bg"]
BRIGHT = ["p99_rg", "p99_bg", "p999_rg", "p999_bg", "p99_g"]
CLASSES = ("IRCUT", "LP")


def features(path: Path) -> dict:
    """Per-Bayer-channel levels and colour ratios. lvl = (median - zero level) per second, the zero level being the
    0.5th percentile of the same channel; ratios use those above-zero levels."""
    from astropy.io import fits
    with fits.open(str(path), memmap=False) as hd:
        h = hd[0].header
        pat = str(h.get("BAYERPAT", "RGGB")).upper()[:4]
        ex = float(h.get("EXPTIME") or 0) or SF.exposure_seconds(path) or 1.0
        d = hd[0].data.astype(np.float32)
    pos = {c: [(i // 2, i % 2) for i, ch in enumerate(pat) if ch == c] for c in "RGB"}
    pl = {c: np.concatenate([d[y::2, x::2][::2, ::2].ravel() for y, x in pos[c]]) for c in "RGB"}
    f = {}
    q = {c: np.percentile(pl[c], [0.5, 50, 99, 99.9]) for c in "RGB"}
    for c in "RGB":
        f[f"lvl_{c.lower()}"] = float(max(q[c][1] - q[c][0], 1e-3) / ex)
    f["sky_rg"] = f["lvl_r"] / f["lvl_g"]
    f["sky_bg"] = f["lvl_b"] / f["lvl_g"]
    f["raw_rg"] = float(q["R"][1] / q["G"][1])
    f["raw_bg"] = float(q["B"][1] / q["G"][1])
    for k, i in (("p99", 2), ("p999", 3)):
        g = max(q["G"][i] - q["G"][0], 1e-3)
        f[f"{k}_rg"] = float(max(q["R"][i] - q["R"][0], 1e-3) / g)
        f[f"{k}_bg"] = float(max(q["B"][i] - q["B"][0], 1e-3) / g)
    f["p99_g"] = float(max(q["G"][2] - q["G"][0], 1e-3) / ex)
    return f


def _vec(f: dict, names: list[str]) -> np.ndarray:
    return np.log(np.array([max(float(f[n]), 1e-6) for n in names]))


def cmd_build(a) -> int:
    import pipelines as P
    import filter_split as FS
    OUT.mkdir(parents=True, exist_ok=True)
    rnd = random.Random(7)
    rows, n = [], 0
    for d in sorted((ROOT / "siril").iterdir()):
        tid, subs = d.name, d / "subs"
        if not subs.is_dir() or tid not in P.TARGETS:
            continue
        by: dict[str, list[tuple[Path, str]]] = {}
        for p in subs.glob("*.fit"):
            by.setdefault(SF.filter_of(p.name), []).append((p, "staged"))
        for filt in CLASSES:                                  # the archive's other-filter subs (M 31's LP hour ...)
            try:
                for p in FS.archive_subs(P.TARGETS[tid], filt, exclude=[q.name for q, _ in by.get(filt, [])]):
                    by.setdefault(filt, []).append((p, "archive"))
            except Exception:                                 # noqa: BLE001 -- no archive for this target
                pass
        for filt in CLASSES:
            for p, src in rnd.sample(by.get(filt, []), min(a.per, len(by.get(filt, [])))):
                try:
                    f = features(p)
                except Exception as e:                         # noqa: BLE001 -- an unreadable sub is skipped
                    print(f"  skip {p.name}: {type(e).__name__}", flush=True)
                    continue
                rows.append({"target": tid, "label": filt, "source": src, "name": p.name, **f})
                n += 1
        print(f"{tid}: {sum(1 for r in rows if r['target'] == tid)} subs  (total {n})", flush=True)
    with FEATS.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {FEATS.relative_to(ROOT)}: {n} subs")
    return 0


def _load():
    with FEATS.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return rows


def cmd_train(_a) -> int:
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    rows = _load()
    y = np.array([r["label"] == "LP" for r in rows], int)
    groups = np.array([r["target"] for r in rows])
    both = {t for t in set(groups) if len({r["label"] for r in rows if r["target"] == t}) == 2}
    rep = {"subs": len(rows), "targets": len(set(groups)), "both_filter_targets": sorted(both),
           "by_label": {c: int(sum(1 for r in rows if r["label"] == c)) for c in CLASSES}}

    def fit(names, idx):
        X = np.array([_vec(rows[i], names) for i in idx])
        mu, sd = X.mean(0), X.std(0) + 1e-9
        m = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced").fit((X - mu) / sd, y[idx])
        return m, mu, sd

    def pred(m, mu, sd, names, idx):
        X = np.array([_vec(rows[i], names) for i in idx])
        return m.predict_proba((X - mu) / sd)[:, 1]

    for setname, names in (("sky", SKY), ("sky+bright", SKY + BRIGHT)):
        allidx = np.arange(len(rows))
        # 1. grouped 5-fold: no target is ever in both train and test
        wrong = 0
        for tr, te in GroupKFold(n_splits=5).split(allidx, y, groups):
            m, mu, sd = fit(names, tr)
            wrong += int(((pred(m, mu, sd, names, te) > 0.5).astype(int) != y[te]).sum())
        # 2. the content-trap test: leave each both-filter target out entirely, test on it
        trap = {}
        for t in sorted(both):
            tr, te = allidx[groups != t], allidx[groups == t]
            m, mu, sd = fit(names, tr)
            p = (pred(m, mu, sd, names, te) > 0.5).astype(int)
            trap[t] = {c: f"{int(((p == y[te]) & (y[te] == k)).sum())}/{int((y[te] == k).sum())}"
                       for k, c in enumerate(CLASSES)}
        rep[setname] = {"grouped_cv_accuracy": round(1 - wrong / len(rows), 4), "grouped_cv_wrong": wrong,
                        "held_out_both_filter_targets (right/total)": trap}
        print(setname, json.dumps(rep[setname]), flush=True)
    best = max(("sky", "sky+bright"), key=lambda s: (rep[s]["grouped_cv_accuracy"], s == "sky"))
    names = SKY if best == "sky" else SKY + BRIGHT
    m, mu, sd = fit(names, np.arange(len(rows)))
    MODEL.write_text(json.dumps({
        "_about": "tools/filter_sensor.py: P(LP) = sigmoid(intercept + sum(w * (log(feature) - mean) / scale)). "
                  "Trained on Seestar S30-class subs (IMX585) labelled by their name tags.",
        "features": names, "mean": mu.round(6).tolist(), "scale": sd.round(6).tolist(),
        "weights": m.coef_[0].round(6).tolist(), "intercept": round(float(m.intercept_[0]), 6),
        "chosen_set": best, "report": rep}, indent=1) + "\n", encoding="utf-8")
    print(f"model ({best}) -> {MODEL.relative_to(ROOT)}")
    return 0


def p_lp(f: dict, model: dict | None = None) -> float:
    m = model or json.loads(MODEL.read_text(encoding="utf-8"))
    x = (_vec(f, m["features"]) - np.array(m["mean"])) / np.array(m["scale"])
    return float(1 / (1 + np.exp(-(m["intercept"] + float(np.dot(m["weights"], x))))))


def cmd_classify(a) -> int:
    m = json.loads(MODEL.read_text(encoding="utf-8"))
    for s in a.subs:
        p = p_lp(features(Path(s)), m)
        print(f"{Path(s).name}: pixels say {'LP' if p > 0.5 else 'IRCUT'} (P(LP) {p:.3f}); name tag {SF.filter_of(Path(s).name)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--per", type=int, default=40, help="subs per target per filter")
    sub.add_parser("train")
    c = sub.add_parser("classify")
    c.add_argument("subs", nargs="+")
    a = ap.parse_args()
    return {"build": cmd_build, "train": cmd_train, "classify": cmd_classify}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
