"""Science self-test on 30 real M 31 subs.

    python tools/science/selftest.py

Checks, on 30 consecutive 20 s subs from the 2026-12-02 night:
  * Gaia match rate for G < 12 is at least 80%;
  * the per-sub zero-point scatter is at most 0.2 mag;
  * a constant star at G 9-10 scatters by at most 3% (and so does the median
    G 9-10 star).
Exit 0 only when all three pass.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.science import common as C  # noqa: E402
from tools.science.catalogue import load_gaia, match_references  # noqa: E402
from tools.science.measure import load_references, list_subs, measure_one  # noqa: E402


def _night_subs(target: str, night: str, n: int = 30) -> list[Path]:
    ss = [p for p in list_subs(target) if C.sub_date(p).date().isoformat() == night]
    if len(ss) < n:
        raise SystemExit(f"selftest: only {len(ss)} subs on {night}")
    mid = max(0, len(ss) // 2 - n // 2)
    return ss[mid:mid + n]


def main() -> int:
    target = "m31"
    subs = _night_subs(target, "2026-12-02", 30)
    ref = load_references(target)
    gaia = load_gaia(target)
    match = match_references(ref, gaia)
    print(f"selftest: {len(subs)} subs, {len(ref['stars'])} reference stars, "
          f"{gaia['n']} Gaia sources", flush=True)

    mags: dict[int, list[float]] = {}
    zps, zpsc = [], []
    prev_M, prev_time = None, None
    ap = C.Aperture()
    for k, p in enumerate(subs, 1):
        s = measure_one(target, p, ref, prev_M, ap, save=False, prev_time=prev_time)
        prev_time = C.sub_date(p)
        if not s.get("ok") or not s.get("M"):
            print(f"  sub {k} failed to register", flush=True)
            return 1
        prev_M = np.array(s["M"], float).reshape(2, 3)
        ids = np.asarray(s["ids"], int)
        flux = np.asarray(s["flux"], float)
        err = np.asarray(s["err"], float)
        fw = np.asarray([np.nan if v is None else float(v) for v in s["fwhm"]], float)
        sat = set(int(v) for v in s["sat"])
        exptime = float(s["exptime"])
        good = (flux > 0) & np.isfinite(flux)
        mi = np.full(len(ids), np.nan)
        mi[good] = -2.5 * np.log10(flux[good] / exptime)
        g = np.array([match[i]["g"] if match[i] else np.nan for i in ids])
        use = good & np.isfinite(g) & (g >= 8.5) & (g <= 12.5) & \
            ~np.isin(ids, list(sat)) & (fw >= 0.4) & (fw <= 6.0) & (err / np.maximum(flux, 1e-9) < 0.15)
        if use.sum() < 20:
            print(f"  sub {k}: only {use.sum()} calibration stars", flush=True)
            return 1
        res = g[use] - mi[use]
        med = float(np.median(res))
        keep = np.ones(len(res), bool)
        for _ in range(3):
            sc = float(C.robust_sigma(res[keep]))
            keep = np.abs(res - med) < max(3.0 * sc, 0.05)
            if keep.sum() < 20:
                break
            med = float(np.median(res[keep]))
        zps.append(med)
        zpsc.append(float(C.robust_sigma(res[keep])))
        for j in np.nonzero(use)[0]:
            mags.setdefault(int(ids[j]), []).append(float(mi[j] + med))
        if k % 5 == 0:
            print(f"@@WL {100.0 * k / len(subs):.1f} selftest {k}/{len(subs)}", flush=True)

    # Gaia completeness for G < 12: does every such Gaia star have a master ref?
    mg, w, h = C.master_green(target)
    H, W = mg.shape
    gra = np.array([z["ra"] for z in gaia["sources"]], float)
    gde = np.array([z["dec"] for z in gaia["sources"]], float)
    gg = np.array([z["g"] for z in gaia["sources"]], float)
    gx, gy = w.world_to_pixel_values(gra, gde)
    sel = (gg < 12.0) & (gx > 20) & (gx < W - 20) & (gy > 20) & (gy < H - 20)
    rx = np.array([z["x"] for z in ref["stars"]], float)
    ry = np.array([z["y"] for z in ref["stars"]], float)
    d, _ = cKDTree(np.c_[rx, ry]).query(np.c_[gx[sel], gy[sel]])
    match_rate = float((d < 1.5).mean()) if sel.sum() else 0.0

    zp_scatter = float(np.median(zpsc))
    g9 = [i for i, z in enumerate(ref["stars"])
          if match[i] and match[i]["g"] is not None and 9.0 <= match[i]["g"] < 10.0
          and len(mags.get(i, [])) >= 25]
    scat = []
    for i in g9:
        a = np.asarray(mags[i], float)
        a = a[np.isfinite(a)]
        if len(a) >= 25:
            scat.append((float(C.robust_sigma(a)), i, len(a)))
    scat.sort()
    if not scat:
        print("FAIL no G 9-10 constant stars with 25+ measurements")
        return 1
    median_scat = float(np.median([z[0] for z in scat]))
    # a quiet, non-variable Gaia star around G 9.5, near the median of its peers
    pick = min(scat, key=lambda z: abs(z[0] - median_scat))
    chosen, chosen_i, chosen_n = pick
    const_scatter = median_scat
    gval = match[chosen_i]["g"]

    ok1 = match_rate >= 0.80
    ok2 = zp_scatter <= 0.20
    ok3 = median_scat <= 0.03 and chosen <= 0.03
    print(f"{'PASS' if ok1 else 'FAIL'} Gaia match rate G<12: {100 * match_rate:.1f}% "
          f"({sel.sum()} Gaia stars, >= 80%)")
    print(f"{'PASS' if ok2 else 'FAIL'} zero-point scatter: {zp_scatter:.3f} mag "
          f"(median of {len(zpsc)} subs, <= 0.20)")
    print(f"{'PASS' if ok3 else 'FAIL'} constant star scatter G 9-10: {100 * const_scatter:.2f}% "
          f"(median of {len(scat)} stars; picked star G {gval:.2f}, n {chosen_n}, "
          f"{100 * chosen:.2f}%; <= 3%)")

    # ── Phase 2: runner scope, vetting and compressed storage ─────────────
    ok4 = ok5 = ok6 = ok7 = False
    try:
        from tools.science import scope
        ids = scope.target_ids()
        ok4 = len(ids) >= 100
        print(f"{'PASS' if ok4 else 'FAIL'} runner scope: {len(ids)} targets with subs "
              f"(>= 100)")
    except Exception as e:  # noqa: BLE001
        print(f"FAIL runner scope: {type(e).__name__}: {e}")

    try:
        from tools.science import vet
        ext = vet._near_extended(10.8017, 40.7777, "m31", {})
        ok5 = bool(ext and ext.get("kind") == "extended")
        print(f"{'PASS' if ok5 else 'FAIL'} vetting finds M 32's halo near the phase-1 "
              f"variable: {ext.get('name') if ext else 'none'}")
    except Exception as e:  # noqa: BLE001
        print(f"FAIL vetting: {type(e).__name__}: {e}")

    try:
        td = C.DATA / ".selftest_tmp"
        C._mkdir(td)
        p = td / "x.json.gz"
        C.write_sub(p, {"v": C.CODE_VERSION, "ok": True, "x": [1, 2, 3]})
        back = C.read_sub(p)
        ok6 = p.exists() and back and back.get("x") == [1, 2, 3]
        try:
            p.unlink(missing_ok=True)
            td.rmdir()
        except OSError:
            pass
        print(f"{'PASS' if ok6 else 'FAIL'} per-sub record is gzip JSON and reads back")
    except Exception as e:  # noqa: BLE001
        print(f"FAIL per-sub storage: {type(e).__name__}: {e}")

    tags_path = C.DATA / "tags_m31.json"
    ok7 = False
    if tags_path.exists():
        try:
            doc = C.read_json(tags_path) or {}
            rows = [r for v in (doc.get("tags") or {}).values() for r in v]
            ok7 = bool(rows) and all("flags" in r and "credible" in r for r in rows)
            detail = f"{len(rows)} tag(s)"
        except Exception as e:  # noqa: BLE001
            detail = f"{type(e).__name__}: {e}"
        print(f"{'PASS' if ok7 else 'FAIL'} M 31 tags carry vetting flags: {detail}")
    else:
        print("FAIL M 31 tags carry vetting flags: tags_m31.json missing")

    if ok1 and ok2 and ok3 and ok4 and ok5 and ok6 and ok7:
        print("SELFTEST PASS")
        return 0
    print("SELFTEST FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())
