"""One raw sub -> a measured star list, resumable per sub.

    python tools/science/measure.py m31
    python tools/science/measure.py m31 --limit 30 --out data/science/selftest_subs

Per sub it writes data/science/subs/<target>/<sub-stem>.json with the star list
(x, y, flux, error, background, FWHM), the sub's time/filter/exposure, the
registration and the sky level. Progress lines are `@@WL <pct> <step>`.

PRIVACY: only the twelve allowed header keys are read; no site coordinate is
read, printed or written.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.science import common as C  # noqa: E402


def load_references(target: str, force: bool = False) -> dict:
    p = C.DATA / f"refstars_{target}.json"
    if p.exists() and not force:
        d = C.read_json(p)
        if d and d.get("stars"):
            return d
    mg, w, h = C.master_green(target)
    x, y, peak, sky = C.detect_peaks(mg, thr=8.0, maxn=6000, border=20, dilate=9)
    ra, dec = w.pixel_to_world_values(x, y)
    ra = np.asarray(ra, float) % 360.0
    dec = np.asarray(dec, float)
    ok = np.isfinite(ra) & np.isfinite(dec) & (peak > 0)
    x, y, peak, ra, dec = x[ok], y[ok], peak[ok], ra[ok], dec[ok]
    # one entry per star: drop a close pair's fainter member
    if len(x) > 1:
        pairs = cKDTree(np.c_[x, y]).query_pairs(1.5)
        drop = {int(b) for a, b in pairs if peak[a] >= peak[b]} | \
               {int(a) for a, b in pairs if peak[b] > peak[a]}
        keep = np.ones(len(x), bool)
        keep[list(drop)] = False
        x, y, peak, ra, dec = x[keep], y[keep], peak[keep], ra[keep], dec[keep]
    stars = [{"idx": i, "x": round(float(x[i]), 3), "y": round(float(y[i]), 3),
              "ra": round(float(ra[i]), 7), "dec": round(float(dec[i]), 7),
              "peak": round(float(peak[i]), 6)}
             for i in range(len(x))]
    d = {
        "target": target,
        "master": C.master_path(target).name,
        "master_shape": [int(mg.shape[1]), int(mg.shape[0])],
        "n": len(stars),
        "stars": stars,
    }
    C.write_json(p, d)
    print(f"reference stars: {len(stars)} from the solved master", flush=True)
    return d


def _sub_peaks(hp: np.ndarray, sky: float, maxn: int = 4000) -> np.ndarray:
    pk = (hp == cv2.dilate(hp, np.ones((9, 9), np.uint8))) & (hp > 5.0 * sky)
    pk[:20] = 0; pk[-20:] = 0; pk[:, :20] = 0; pk[:, -20:] = 0
    ys, xs = np.nonzero(pk)
    vals = hp[ys, xs]
    order = np.argsort(-vals)[:maxn]
    return np.c_[xs[order], ys[order]].astype(np.float32)


def mask_stars_under_trails(x, y, segments: list[dict],
                            aperture_radius: float = 3.0) -> tuple[np.ndarray, int]:
    """True for every star centre within (trail width/2 + aperture radius + 3 px).

    Detector endpoints are full-res pixels; the star positions are green
    superpixels. A full-res pixel is half a green pixel, so width/2 in green
    pixels is width_px/4. The 3 px pad is deliberately generous: a trail that
    only clips a star's aperture still biases its flux.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    mask = np.zeros(len(x), bool)
    if not len(x) or not segments:
        return mask, 0
    for seg in segments:
        try:
            gx0 = (float(seg["x0"]) - 0.5) / 2.0
            gy0 = (float(seg["y0"]) - 0.5) / 2.0
            gx1 = (float(seg["x1"]) - 0.5) / 2.0
            gy1 = (float(seg["y1"]) - 0.5) / 2.0
            tol = float(seg.get("width_px") or 2.0) / 4.0 + aperture_radius + 3.0
        except (KeyError, TypeError, ValueError):
            continue
        vx, vy = gx1 - gx0, gy1 - gy0
        L2 = vx * vx + vy * vy
        if L2 <= 1e-9:
            dist = np.hypot(x - gx0, y - gy0)
        else:
            t = np.clip(((x - gx0) * vx + (y - gy0) * vy) / L2, 0.0, 1.0)
            dist = np.hypot(x - (gx0 + t * vx), y - (gy0 + t * vy))
        mask |= dist <= tol
    return mask, int(mask.sum())


def measure_one(target: str, sub: Path, ref: dict, prev_M, ap: C.Aperture | None = None,
                save: bool = True, out_dir: Path | None = None,
                prev_time=None, trail_segments: list[dict] | None = None) -> dict:
    ap = ap or C.Aperture()
    h = C.allowed_header(sub)
    exptime = float(h.get("EXPTIME") or 0.0)
    gain = float(h.get("GAIN") or 200.0)
    filt = C.filter_of(sub)
    if filt == "?":
        filt = str(h.get("FILTER") or "").strip()
    date_obs = str(h.get("DATE-OBS"))
    night = date_obs[:10]
    sub_time = C.sub_date(sub)
    mjd = float(C.Time(date_obs, scale="utc").mjd)
    d = fits.getdata(sub).astype(np.float32)
    g = d[0::2, 0::2] + d[1::2, 1::2]
    bgmap = cv2.blur(g, (61, 61))
    hp = cv2.GaussianBlur(g - bgmap, (0, 0), 1.0)
    sky_sigma = float(1.4826 * np.median(np.abs(hp - np.median(hp))))
    peaks = _sub_peaks(hp, sky_sigma)
    if trail_segments is None:
        try:
            from tools import satellite_trails as _S
            trail_segments = _S.segments(sub)
        except Exception:  # noqa: BLE001 — photometry must not stop on a missing trail cache
            trail_segments = []
    ref_xy = np.array([[s["x"] / 2.0, s["y"] / 2.0] for s in ref["stars"]], np.float32)
    M, n_match, method = C.resolve_transform(
        ref_xy, peaks, prev_M, prev_time, sub_time, ref, sub, h,
        astap_dir=C.DATA / ".astap",
    )
    if M is None:
        rec = {"v": C.CODE_VERSION, "ok": False, "sub": sub.name, "target": target,
               "night": night, "date_obs": date_obs, "mjd": round(mjd, 6),
               "exptime": exptime, "filter": filt, "n_match": int(n_match),
               "n_meas": 0, "method": method,
               "stars_trail_masked": 0,
               "ra": (round(float(h["RA"]), 6) if h.get("RA") is not None else None),
               "dec": (round(float(h["DEC"]), 6) if h.get("DEC") is not None else None),
               "gw": int(g.shape[1]), "gh": int(g.shape[0])}
        if save:
            C.write_sub(C.record_path(out_dir or C.SUBS / target, sub.stem), rec)
        return rec

    P = C.apply_affine(M, ref_xy)
    res = C.measure_positions(g, hp, d, sky_sigma, P[:, 0], P[:, 1], gain, ap, refine=True)
    good = res["inside"] & np.isfinite(res["flux"]) & (res["flux"] > 0)
    under, _ = mask_stars_under_trails(res["x"], res["y"], trail_segments, ap.r)
    stars_trail_masked = int(np.sum(good & under))
    good &= ~under
    ids = np.nonzero(good)[0]
    x, y = res["x"][good], res["y"][good]
    flux, err = res["flux"][good], res["err"][good]
    bg, fw = res["bg"][good], res["fwhm"][good]
    sat_ids = ids[res["sat"][good]]

    # detections that are not one of the master reference stars: new sources and movers
    extra = []
    extra_trail_masked = 0
    if len(peaks):
        dref, _ = cKDTree(P).query(peaks)
        cand = peaks[(dref > 2.5)]
        if len(cand):
            r = C.measure_positions(g, hp, d, sky_sigma, cand[:, 0], cand[:, 1], gain, ap, refine=False)
            okx = r["inside"] & np.isfinite(r["flux"]) & (r["flux"] > 0) & \
                  np.isfinite(r["fwhm"]) & (r["fwhm"] < 4.0)
            under_x, _ = mask_stars_under_trails(r["x"], r["y"], trail_segments, ap.r)
            extra_trail_masked = int(np.sum(okx & under_x))
            okx &= ~under_x
            sel = np.nonzero(okx)[0][:120]
            # only inside the master's footprint: the sub is a little larger
            # than the master crop, and its bright edge stars are not events
            Wm, Hm = ref.get("master_shape", [g.shape[1] * 2, g.shape[0] * 2])
            Minv = cv2.invertAffineTransform(M)
            for k in sel:
                xm, ym = Minv @ np.array([r["x"][k], r["y"][k], 1.0], float)
                if not (5 <= xm < Wm / 2 - 5 and 5 <= ym < Hm / 2 - 5):
                    continue
                extra.append([round(float(r["x"][k]), 2), round(float(r["y"][k]), 2),
                              round(float(r["flux"][k]), 1), round(float(r["err"][k]), 1),
                              round(float(r["fwhm"][k]), 2)])

    bg_global = float(np.median(bgmap))
    dark = C.dark_green_level(exptime)
    rec = {
        "v": C.CODE_VERSION,
        "ok": True,
        "target": target,
        "sub": sub.name,
        "night": night,
        "date_obs": date_obs,
        "mjd": round(mjd, 6),
        "exptime": exptime,
        "filter": filt,
        "ra": (round(float(h["RA"]), 6) if h.get("RA") is not None else None),
        "dec": (round(float(h["DEC"]), 6) if h.get("DEC") is not None else None),
        "n_ref": len(ref["stars"]),
        "n_meas": int(len(ids)),
        "n_match": int(n_match),
        "method": method,
        "M": [round(float(v), 6) for v in M.reshape(-1)],
        "rot_deg": round(float(np.degrees(np.arctan2(M[1, 0], M[0, 0]))), 4),
        "scale": round(float(np.sqrt(abs(M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]))), 5),
        "gw": int(g.shape[1]),
        "gh": int(g.shape[0]),
        "sky_adu": round(bg_global - dark, 3),
        "sky_sigma": round(sky_sigma, 4),
        "area_arcsec2": round(C.pixel_area_arcsec2(h), 3),
        "fwhm_med": round(float(np.nanmedian(fw)), 3) if len(fw) else None,
        "ids": [int(v) for v in ids],
        "x": [round(float(v), 2) for v in x],
        "y": [round(float(v), 2) for v in y],
        "flux": [round(float(v), 1) for v in flux],
        "err": [round(float(v), 1) for v in err],
        "fwhm": [round(float(v), 2) if np.isfinite(v) else None for v in fw],
        "sat": [int(v) for v in sat_ids],
        "extra": extra,
        "stars_trail_masked": int(stars_trail_masked),
        "extra_trail_masked": int(extra_trail_masked),
    }
    if save:
        C.write_sub(C.record_path(out_dir or C.SUBS / target, sub.stem), rec)
    return rec


def list_subs(target: str, filters: tuple[str, ...] | None = ("IRCUT",)) -> list[Path]:
    """Every sub of a target, optionally limited to IRCUT / LP.

    The whole folder (`*.fit`) is the scope, not only `Light_*.fit`: a handful
    of frames are named `Magnitude_...`. The filter comes from the name via
    pipeline/sub_filter.py, with the FILTER header only as its fallback.
    """
    subs = sorted((ROOT / "siril" / target / "subs").glob("*.fit"))
    keep = []
    for p in subs:
        if filters is not None and C.filter_of(p) not in filters:
            continue
        keep.append(p)
    keep.sort(key=lambda p: (C.sub_date(p), p.name))
    return keep


def measure_target(target: str, limit: int | None = None, force: bool = False,
                   out_dir: Path | None = None, start: int = 0,
                   sub_paths: list[Path] | None = None,
                   filter_name: str | None = None,
                   accept_legacy: bool | None = None) -> dict:
    """Measure one target; resume records with the same CODE_VERSION.

    Returns counts and a per-sub timing, not only the number done, so
    run_all.py can report seconds per sub honestly.
    """
    ref = load_references(target)
    subs = sub_paths if sub_paths is not None else list_subs(
        target, filters=(filter_name,) if filter_name else None)
    subs = subs[start:]
    if limit:
        subs = subs[:limit]
    out_dir = out_dir or (C.SUBS / target)
    C._mkdir(out_dir)
    ap = C.Aperture()
    prev_M = None
    prev_time = None
    t0 = time.time()
    done = failed = skipped = 0
    measured_seconds = 0.0
    if accept_legacy is None:
        accept_legacy = target == "m31"   # phase 1's M 31 records have no `v`
    for i, sub in enumerate(subs, 1):
        stem = sub.stem
        p_new = C.record_path(out_dir, stem)
        p_old = out_dir / f"{stem}.json"
        p = p_new if p_new.exists() else p_old
        rec = None
        if p.exists() and not force:
            old = C.read_sub(p)
            same_code = bool(old) and (old.get("v") == C.CODE_VERSION or accept_legacy)
            if same_code and old.get("ok") and old.get("M"):
                method = old.get("method")
                n = int(old.get("n_match") or 0)
                trusted = method in ("astap", "astap-direct") or \
                    (method == "previous-sub" and n >= 150) or (method == "vote" and n >= 100)
                if trusted or prev_M is None:
                    prev_M = np.array(old["M"], float).reshape(2, 3)
                prev_time = C.sub_date(sub)
                done += 1
                skipped += 1
                continue
        ts = time.time()
        try:
            rec = measure_one(target, sub, ref, prev_M, ap, save=True, out_dir=out_dir,
                              prev_time=prev_time)
        except Exception as e:  # noqa: BLE001 — one bad sub must not stop a 1,324-sub run
            print(f"  ! {sub.name}: {type(e).__name__}: {e}", flush=True)
            try:
                date_obs = str(C.allowed_header(sub).get("DATE-OBS"))
            except Exception:  # noqa: BLE001
                date_obs = None
            rec = {"v": C.CODE_VERSION, "ok": False, "sub": sub.name,
                   "target": target, "date_obs": date_obs,
                   "filter": filter_name or C.filter_of(sub),
                   "error": f"{type(e).__name__}: {e}"}
            C.write_sub(p_new, rec)
        measured_seconds += time.time() - ts
        prev_time = C.sub_date(sub)
        if rec and rec.get("ok") and rec.get("M"):
            method = rec.get("method")
            n = int(rec.get("n_match") or 0)
            trusted = method in ("astap", "astap-direct") or \
                (method == "previous-sub" and n >= 150) or (method == "vote" and n >= 100)
            if trusted or prev_M is None:
                prev_M = np.array(rec["M"], float).reshape(2, 3)
            done += 1
        else:
            failed += 1
        if i % 5 == 0 or i == len(subs):
            pct = 100.0 * i / max(len(subs), 1)
            print(f"@@WL {pct:.1f} {target} {i}/{len(subs)}", flush=True)
    elapsed = time.time() - t0
    print(f"measured {done} subs ({skipped} resumed), {failed} failed; "
          f"{elapsed:.1f} s wall, results in {out_dir}", flush=True)
    return {"done": done, "failed": failed, "skipped": skipped,
            "n": len(subs), "seconds": measured_seconds, "wall": elapsed}


def main() -> int:
    ap = argparse.ArgumentParser(description="Measure a target's subs, one compressed record per sub.")
    ap.add_argument("target", nargs="?", default="m31")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--filter", choices=("IRCUT", "LP"), default=None)
    a = ap.parse_args()
    measure_target(a.target, limit=a.limit, force=a.force, out_dir=a.out, start=a.start,
                   filter_name=a.filter)
    return 0


if __name__ == "__main__":
    sys.exit(main())
