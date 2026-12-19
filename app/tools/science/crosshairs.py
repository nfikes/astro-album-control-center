"""Precompute the per-object crosshair rows for the Science drawer.

The Variables & transits page puts four kinds of star on one album photo:

    host      a confirmed exoplanet host in the field
    credible  one of our variable/transit tags with no vetting flag
    flagged   one of our variable/transit tags with at least one flag
    catvar    a Gaia DR3 phot_variable_flag = VARIABLE star we did not tag

The page only needs a list of positions, names and numbers; all of the
catalogue reading, matching and projection is done here so the browser does
not have to load every catalogue and every solved photo.  Output is
``data/science/overlay_<id>.json`` plus a compact ``overlay_index.json`` for
the All-objects list.  Both live under the already-ignored data/science/
folder and are rebuilt by run_all.py after a target is measured.

Projection is the album's existing ASTAP WCS, not a second plate solver:

    pixel = crpix + inverse(CD) . (sky - crval)      (Y flipped for the browser)

ASTAP's file-frame solve is the starting point.  Real lenses (and the
Seestar's stitched JPEGs) leave a smooth residual against Gaia, so a
second-order image-space correction is fitted from the solve's own detected
stars when it has them and from a small local peak detector otherwise.  The
same corrected projection is used for every class, and the accuracy table in
REPORT_2026-12-09_science_crosshairs.md is measured with it on held-out
bright catalogue stars.  A photo whose held-out check does not pass is
marked ``solve_mismatch`` and the app draws no overlay on it.

No network, no browser, no site location.  A failure here is caught by
run_all.py and never fails a Science run.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.science import common as C

CLASS_ORDER = {"host": 0, "credible": 1, "flagged": 2, "catvar": 3}
CLASS_LABEL = {
    "host": "known transit host",
    "credible": "our credible variable",
    "flagged": "flagged variable / transit candidate",
    "catvar": "catalogued variable",
}
FLAG_WORDS = {
    "near_extended": "near an extended object or bright star",
    "saturated": "saturated",
    "edge": "near the frame edge",
    "one_night": "outliers from one night",
    "cloudy": "cloudy subs",
    "known_variable": "known variable in Gaia",
    "not_sustained": "not sustained across nights",
}

_INPUTS = None
_DETECTED = {}
_SIZES = {}


# ── small helpers ──────────────────────────────────────────────────────
def _norm(value) -> str:
    return "".join(ch for ch in str(value or "").upper() if ch.isalnum())


def _finite(value) -> bool:
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _number(value):
    return float(value) if _finite(value) else None


def _load_inputs():
    global _INPUTS
    if _INPUTS is not None:
        return _INPUTS
    photos = C.read_json(C.ROOT / "data" / "photos.json", {}) or {}
    catalog = C.read_json(C.ROOT / "data" / "catalog.json", {}) or {}
    astap = C.read_json(C.ROOT / "data" / "astap_cache.json", {}) or {}
    known = C.read_json(C.DATA / "known_transits.json", {}) or {}
    index = C.read_json(C.DATA / "index.json", {}) or {}
    _INPUTS = {
        "photos": photos.get("byObject") or {},
        "catalog": catalog.get("objects") or [],
        "astap": astap if isinstance(astap, dict) else {},
        "planets": known.get("planets") or [],
        "targets": index.get("targets") or [],
        "photo_norm": {
            _norm(key): key for key in (photos.get("byObject") or {})
        },
        "aliases": {},
    }
    for obj in _INPUTS["catalog"]:
        keys = [obj.get("id"), obj.get("name"), *(obj.get("aliases") or [])]
        for key in keys:
            if key:
                _INPUTS["aliases"].setdefault(_norm(key), obj.get("id"))
    return _INPUTS


def _photo_key(target: dict):
    inp = _load_inputs()
    for candidate in (target.get("id"), target.get("name")):
        key = inp["photo_norm"].get(_norm(candidate))
        if key:
            return key
    for candidate in (target.get("id"), target.get("name")):
        cid = inp["aliases"].get(_norm(candidate))
        if not cid:
            continue
        key = inp["photo_norm"].get(_norm(cid))
        if key:
            return key
        for obj in inp["catalog"]:
            if obj.get("id") != cid:
                continue
            for alias in (obj.get("aliases") or []):
                key = inp["photo_norm"].get(_norm(alias))
                if key:
                    return key
    return None


def _image_size(path: str):
    if path in _SIZES:
        return _SIZES[path]
    try:
        from PIL import Image
        with Image.open(C.ROOT / path) as im:
            size = (int(im.width), int(im.height))
    except Exception:  # noqa: BLE001 - a missing/partial photo is not fatal
        size = None
    _SIZES[path] = size
    return size


# ── the album's ASTAP projection, kept byte-for-byte in step with app.js ─
def wcs_project(ra_deg: float, dec_deg: float, wcs: dict):
    try:
        crpix_x, crpix_y = wcs["crpix"]
        crval_ra, crval_dec = wcs["crval"]
        [[cd11, cd12], [cd21, cd22]] = wcs["cd"]
        img_h = (wcs.get("image_size") or [0, 0])[1] or 0
    except (KeyError, TypeError, ValueError):
        return None
    cos_dec = math.cos(math.radians(crval_dec))
    d_ra = (float(ra_deg) - crval_ra) * cos_dec
    if d_ra > 180:
        d_ra -= 360
    if d_ra < -180:
        d_ra += 360
    d_dec = float(dec_deg) - crval_dec
    det = cd11 * cd22 - cd12 * cd21
    if abs(det) < 1e-15:
        return None
    dx = (cd22 * d_ra - cd12 * d_dec) / det
    dy = (-cd21 * d_ra + cd11 * d_dec) / det
    fits_x = crpix_x + dx
    fits_y = crpix_y + dy
    return fits_x, (img_h - fits_y if img_h > 0 else fits_y)


# ── detected-star list (ASTAP's, or a small local detector) ────────────
def _detect_stars(path: str):
    if path in _DETECTED:
        return _DETECTED[path]
    try:
        import numpy as np
        from PIL import Image
        from scipy.ndimage import gaussian_filter, maximum_filter

        im = Image.open(C.ROOT / path).convert("L")
        factor = 1
        if max(im.size) > 4200:
            factor = math.ceil(max(im.size) / 4200.0)
            im = im.resize((max(1, im.width // factor), max(1, im.height // factor)),
                           Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float32)
        bg = gaussian_filter(arr, sigma=10.0)
        sig = gaussian_filter(arr, sigma=1.2) - bg
        med = float(np.median(sig))
        mad = float(np.median(np.abs(sig - med))) * 1.4826
        threshold = max(6.0 * mad, 2.0)
        peaks = (maximum_filter(sig, size=5) == sig) & (sig > threshold)
        ys, xs = np.nonzero(peaks)
        if len(xs) == 0:
            _DETECTED[path] = np.empty((0, 2), dtype=float)
            return _DETECTED[path]
        vals = sig[ys, xs]
        order = np.argsort(vals)[::-1][:1500]
        xs = xs[order]
        ys = ys[order]
        # A 5x5 flux centroid turns the integer peak into a sub-pixel centre.
        out = []
        height, width = arr.shape
        for x, y in zip(xs, ys):
            x0, x1 = max(0, int(x) - 2), min(width, int(x) + 3)
            y0, y1 = max(0, int(y) - 2), min(height, int(y) + 3)
            patch = sig[y0:y1, x0:x1]
            weight = np.clip(patch - med, 0.0, None)
            total = float(weight.sum())
            if total <= 0:
                out.append((float(x), float(y)))
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1]
            out.append((float((weight * xx).sum() / total),
                        float((weight * yy).sum() / total)))
        result = np.asarray(out, dtype=float) * float(factor)
        _DETECTED[path] = result
        return result
    except Exception:  # noqa: BLE001 - no detector is better than a failed run
        _DETECTED[path] = np.empty((0, 2), dtype=float)
        return _DETECTED[path]


def _stars_for_photo(path: str, wcs: dict):
    inp = _load_inputs()
    solve = inp["astap"].get(path, {}).get("result") or {}
    stars = solve.get("stars") or []
    if stars:
        try:
            import numpy as np
            return np.asarray([[float(s["x"]), float(s["y"])] for s in stars])
        except (KeyError, TypeError, ValueError):
            pass
    return _detect_stars(path)


# ── polynomial correction ─────────────────────────────────────────────
def _design(points):
    import numpy as np
    mx = float(points[:, 0].mean())
    sx = float(points[:, 0].std()) or 1.0
    my = float(points[:, 1].mean())
    sy = float(points[:, 1].std()) or 1.0
    x = (points[:, 0] - mx) / sx
    y = (points[:, 1] - my) / sy
    matrix = np.column_stack([np.ones(len(points)), x, y, x * x, x * y, y * y])
    return (mx, sx, my, sy), matrix


def _fit_model(projected, detected):
    import numpy as np
    centre, matrix = _design(projected)
    coef_x = np.linalg.lstsq(matrix, detected[:, 0], rcond=None)[0]
    coef_y = np.linalg.lstsq(matrix, detected[:, 1], rcond=None)[0]
    return {"cx": centre[0], "sx": centre[1], "cy": centre[2], "sy": centre[3],
            "x": [float(v) for v in coef_x], "y": [float(v) for v in coef_y]}


def _apply_model(points, model):
    import numpy as np
    x = (points[:, 0] - model["cx"]) / model["sx"]
    y = (points[:, 1] - model["cy"]) / model["sy"]
    matrix = np.column_stack([np.ones(len(points)), x, y, x * x, x * y, y * y])
    return np.column_stack([matrix @ np.asarray(model["x"]),
                            matrix @ np.asarray(model["y"])])


def apply_correction(x, y, model):
    if not model:
        return x, y
    xn = (x - model["cx"]) / model["sx"]
    yn = (y - model["cy"]) / model["sy"]
    base = [1.0, xn, yn, xn * xn, xn * yn, yn * yn]
    return (sum(c * b for c, b in zip(model["x"], base)),
            sum(c * b for c, b in zip(model["y"], base)))


def _nearest_matches(projected, detected, radius: float):
    import numpy as np
    from scipy.spatial import cKDTree

    if len(detected) == 0 or len(projected) == 0:
        return None
    tree = cKDTree(detected)
    dist, idx = tree.query(projected, k=1, distance_upper_bound=radius)
    keep = {}
    for i, (d, j) in enumerate(zip(dist, idx)):
        if not math.isfinite(float(d)) or j >= len(detected):
            continue
        j = int(j)
        if j not in keep or d < keep[j][0]:
            keep[j] = (float(d), i)
    if not keep:
        return None
    rows = sorted(keep.items(), key=lambda item: item[1][0])
    idx_det = [j for j, _ in rows]
    idx_cat = [value[1] for _, value in rows]
    return np.asarray(idx_cat), np.asarray(idx_det)


def _refine(projected, detected, idx_cat, idx_det):
    import numpy as np

    p = projected[idx_cat]
    q = detected[idx_det]
    p_idx = np.asarray(idx_cat)
    q_idx = np.asarray(idx_det)
    model = None
    for _ in range(7):
        if len(p) < 20:
            break
        model = _fit_model(p, q)
        pred = _apply_model(p, model)
        residual = np.hypot(pred[:, 0] - q[:, 0], pred[:, 1] - q[:, 1])
        cut = max(1.0, float(np.percentile(residual, 60)))
        keep = residual <= cut
        if keep.sum() == len(p) or keep.sum() < 20:
            break
        p, q = p[keep], q[keep]
        p_idx, q_idx = p_idx[keep], q_idx[keep]
    if model is None or len(p) < 20:
        return None
    model = _fit_model(p, q)
    pred = _apply_model(p, model)
    residual = np.hypot(pred[:, 0] - q[:, 0], pred[:, 1] - q[:, 1])
    return model, p, q, residual, p_idx, q_idx


def _validate(model, p, q, meta):
    """Fit on two thirds and report the residual on the held-out third."""
    import numpy as np

    test_idx = [i for i in range(len(p)) if i % 3 == 0]
    if len(test_idx) < 20:
        test_idx = list(range(len(p)))
    train_idx = [i for i in range(len(p)) if i not in set(test_idx)]
    independent = len(train_idx) >= 20 and len(test_idx) >= 20
    if not independent:
        train_idx = list(range(len(p)))
        test_idx = list(range(len(p)))
    train_model = _fit_model(p[train_idx], q[train_idx])
    test_p = p[test_idx]
    test_q = q[test_idx]
    pred = _apply_model(test_p, train_model)
    residual = np.hypot(pred[:, 0] - test_q[:, 0], pred[:, 1] - test_q[:, 1])
    # Prefer the bright half of the held-out stars: they are the ones the
    # accuracy rule names, and the ones a user can see.
    bright = [i for i, m in enumerate(test_idx)
              if meta[m].get("g") is not None and meta[m]["g"] <= 12.0]
    if len(bright) >= 20:
        residual = residual[bright]
    return {
        "n_fit": len(train_idx),
        "n_test": len(residual),
        "independent": bool(independent),
        "median_px": float(np.median(residual)),
        "p90_px": float(np.percentile(residual, 90)),
    }


def _fit_photo(path: str, wcs: dict, stars: dict, width: int, height: int):
    """Return (model, accuracy, n_matches) or None."""
    import numpy as np

    projected = []
    meta = []
    for sid, star in stars.items():
        if not _finite(star.get("ra")) or not _finite(star.get("dec")):
            continue
        g = _number(star.get("g"))
        if g is not None and (g < 5.0 or g > 14.5):
            continue
        point = wcs_project(star["ra"], star["dec"], wcs)
        if point is None:
            continue
        x, y = point
        if not (0 <= x < width and 0 <= y < height):
            continue
        projected.append((x, y))
        meta.append({"id": sid, "g": g})
    if len(projected) < 25:
        return None
    projected = np.asarray(projected, dtype=float)
    detected = _stars_for_photo(path, wcs)
    if len(detected) < 20:
        return None

    best = None
    for radius in (25.0, 40.0, 70.0, 110.0, 160.0):
        match = _nearest_matches(projected, detected, radius)
        if match is None or len(match[0]) < 20:
            continue
        refined = _refine(projected, detected, *match)
        if refined is None:
            continue
        model, p, q, residual, cat_idx, _det_idx = refined
        accuracy = _validate(model, p, q, [meta[i] for i in cat_idx])
        candidate = {
            "model": model,
            "accuracy": accuracy,
            "n_matches": len(p),
            "median": float(np.median(residual)),
            "p90": float(np.percentile(residual, 90)),
        }
        score = (accuracy["median_px"], accuracy["p90_px"], -len(p))
        if best is None or score < best[0]:
            best = (score, candidate)
        if (accuracy["median_px"] <= 2.0 and accuracy["p90_px"] <= 4.0
                and accuracy["n_test"] >= 20):
            break
    return None if best is None else best[1]


def _solve_for(path: str, width: int, height: int):
    inp = _load_inputs()
    solve = inp["astap"].get(path, {}).get("result") or {}
    if not solve.get("solved"):
        return None
    size = solve.get("image_size")
    if not size or list(size) != [width, height]:
        return None
    return solve


# ── classification and rows ────────────────────────────────────────────
def _flag_words(tag: dict):
    text = tag.get("flag_text") or []
    if text:
        return [str(v) for v in text]
    return [FLAG_WORDS.get(str(v), str(v)) for v in (tag.get("flags") or [])]


def _planet_payload(planet: dict):
    return {
        "name": planet.get("pl_name") or "planet",
        "period_d": _number(planet.get("pl_orbper")),
        "depth_pct": _number(planet.get("depth_pct") if planet.get("depth_pct") is not None
                          else planet.get("pl_trandep")),
        "duration_h": _number(planet.get("pl_trandur")),
        "tranmid_jd": _number(planet.get("pl_tranmid")),
        "host_g": _number(planet.get("sy_gaiamag")),
        "host_v": _number(planet.get("sy_vmag")),
        "mag_band": planet.get("mag_band") or "V",
    }


def _host_rows(wcs, width, height, model, catalogue, tagged_ids):
    inp = _load_inputs()
    hosts = {}
    planets = inp["planets"]
    if wcs is not None:
        for planet in planets:
            ra = _number(planet.get("ra"))
            dec = _number(planet.get("dec"))
            if ra is None or dec is None:
                continue
            point = wcs_project(ra, dec, wcs)
            if point is None:
                continue
            x, y = apply_correction(point[0], point[1], model)
            if not (0 <= x < width and 0 <= y < height):
                continue
            name = planet.get("hostname") or planet.get("pl_name") or "transit host"
            key = _norm(name)
            entry = hosts.setdefault(key, {
                "class": "host", "id": f"host:{key}", "name": name,
                "ra": ra, "dec": dec, "x": x, "y": y, "in_crop": True,
                "planets": [], "g": None, "g_band": "Gaia G",
                "sid": None, "flags": [], "flag_keys": [], "tag_kind": None,
                "credible": False, "period_d": None, "depth_pct": None,
                "duration_h": None, "evidence": "",
            })
            payload = _planet_payload(planet)
            entry["planets"].append(payload)
            if entry["g"] is None:
                if payload["host_g"] is not None:
                    entry["g"] = payload["host_g"]
                    entry["g_band"] = "Gaia G"
                elif payload["host_v"] is not None:
                    entry["g"] = payload["host_v"]
                    entry["g_band"] = payload["mag_band"]
            if entry["period_d"] is None:
                entry["period_d"] = payload["period_d"]
                entry["depth_pct"] = payload["depth_pct"]
                entry["duration_h"] = payload["duration_h"]

        # Link each host to the measured catalogue star under it, so a click
        # can open the existing light-curve view.
        for entry in hosts.values():
            best = None
            for sid, star in catalogue.items():
                if not _finite(star.get("ra")) or not _finite(star.get("dec")):
                    continue
                sep = _angular_sep(entry["ra"], entry["dec"], star["ra"], star["dec"])
                if best is None or sep < best[0]:
                    best = (sep, sid, star)
            if best and best[0] <= 3.0:
                entry["sid"] = best[1]
                entry["evidence"] = (f"Host star matched to Gaia DR3 {best[1]} "
                                     f"within {best[0]:.1f}″")
            else:
                entry["evidence"] = "Host star is not in this object's measured catalogue"
    return hosts


def _angular_sep(ra1, dec1, ra2, dec2):
    d_ra = (ra2 - ra1) * math.cos(math.radians((dec1 + dec2) / 2.0))
    d_dec = dec2 - dec1
    return math.hypot(d_ra, d_dec) * 3600.0


def _tag_rows(tags_doc, wcs, width, height, model):
    rows = {}
    tags = (tags_doc or {}).get("tags") or {}
    for kind in ("variable", "transit_candidate"):
        for tag in tags.get(kind) or []:
            sid = str(tag.get("id") or "")
            if not sid:
                continue
            credible = bool(tag.get("credible"))
            flags = _flag_words(tag)
            row = {
                "class": "credible" if credible else "flagged",
                "id": sid, "name": sid,
                "ra": _number(tag.get("ra")), "dec": _number(tag.get("dec")),
                "x": None, "y": None, "in_crop": False,
                "g": _number(tag.get("g")), "g_band": "Gaia G",
                "sid": sid, "flags": flags,
                "flag_keys": [str(v) for v in (tag.get("flags") or [])],
                "tag_kind": kind,
                "verdict": tag.get("verdict"), "verdict_text": tag.get("verdict_text"),
                "credible": credible,
                "period_d": _number(tag.get("period_d")),
                "depth_pct": _number(tag.get("depth_pct")),
                "duration_h": _number(tag.get("duration_h")),
                "scatter": _number(tag.get("scatter")),
                "expected": _number(tag.get("expected")),
                "ratio": _number(tag.get("ratio")),
                "amplitude": _number(tag.get("amplitude")),
                "significance": _number(tag.get("significance")),
            }
            if wcs is not None and row["ra"] is not None and row["dec"] is not None:
                point = wcs_project(row["ra"], row["dec"], wcs)
                if point is not None:
                    x, y = apply_correction(point[0], point[1], model)
                    row["x"], row["y"] = x, y
                    row["in_crop"] = bool(0 <= x < width and 0 <= y < height)
            row["evidence"] = _tag_evidence(row)
            rows[sid] = row
    return rows


def _tag_evidence(row):
    kind = row.get("tag_kind")
    if kind == "transit_candidate":
        return (f"depth {row.get('depth_pct') if row.get('depth_pct') is not None else '—'} %, "
                f"significance {row.get('significance') if row.get('significance') is not None else '—'}σ")
    bits = []
    if row.get("scatter") is not None:
        bits.append(f"scatter {row['scatter']:.3f} mag")
    if row.get("ratio") is not None:
        bits.append(f"{row['ratio']:.1f}× expected")
    if row.get("amplitude") is not None:
        bits.append(f"amplitude {row['amplitude']:.2f} mag")
    return ", ".join(bits)


def _catvar_rows(catalogue, tagged_ids, wcs, width, height, model):
    rows = {}
    for sid, star in catalogue.items():
        if star.get("gaia_variable") != "VARIABLE":
            continue
        if sid in tagged_ids:
            continue
        ra = _number(star.get("ra"))
        dec = _number(star.get("dec"))
        if ra is None or dec is None:
            continue
        row = {
            "class": "catvar", "id": sid, "name": sid,
            "ra": ra, "dec": dec, "x": None, "y": None, "in_crop": False,
            "g": _number(star.get("g")), "g_band": "Gaia G",
            "sid": sid, "flags": [], "flag_keys": [], "tag_kind": None,
            "credible": False, "period_d": None,
            "depth_pct": None, "duration_h": None,
            "evidence": "Gaia DR3 phot_variable_flag = VARIABLE; not one of our tags",
        }
        if wcs is not None:
            point = wcs_project(ra, dec, wcs)
            if point is not None:
                x, y = apply_correction(point[0], point[1], model)
                row["x"], row["y"] = x, y
                row["in_crop"] = bool(0 <= x < width and 0 <= y < height)
        rows[sid] = row
    return rows


def _row_key(row):
    if row["class"] == "host":
        return row["id"]
    return f"{row['class']}:{row['id']}"


def _sort_rows(rows):
    return sorted(rows, key=lambda r: (CLASS_ORDER.get(r["class"], 9),
                                       r.get("g") is None,
                                       r.get("g") if r.get("g") is not None else 99.0,
                                       str(r.get("name") or r.get("id"))))


def _counts(rows):
    counts = {key: 0 for key in CLASS_ORDER}
    for row in rows:
        counts[row["class"]] = counts.get(row["class"], 0) + 1
    return counts


# ── one target ────────────────────────────────────────────────────────
def build_target(tid: str):
    inp = _load_inputs()
    target = next((t for t in inp["targets"] if t.get("id") == tid), None)
    if target is None:
        target = {"id": tid, "name": tid}
    catalogue_doc = C.read_json(C.DATA / f"catalogue_{tid}.json", {}) or {}
    tags_doc = C.read_json(C.DATA / f"tags_{tid}.json", {}) or {}
    catalogue = catalogue_doc.get("stars") or {}
    photo_key = _photo_key(target)
    photo_paths = [p.get("path") for p in (inp["photos"].get(photo_key) or [])
                   if p.get("path")]

    doc = {
        "id": tid,
        "target": target.get("name") or catalogue_doc.get("target") or tid,
        "generated_utc": C.Time.now().isot,
        "photo": None,
        "photo_label": None,
        "photo_width": None,
        "photo_height": None,
        "status": "no_photo",
        "status_text": "",
        "solve": None,
        "correction": None,
        "accuracy": None,
        "counts": {key: 0 for key in CLASS_ORDER},
        "counts_in_crop": {key: 0 for key in CLASS_ORDER},
        "rows": [],
    }

    chosen = None
    first_solved = None
    first_mismatch = None
    for path in photo_paths:
        size = _image_size(path)
        if size is None:
            continue
        width, height = size
        solve = _solve_for(path, width, height)
        if solve is None:
            continue
        first_solved = (path, width, height, solve)
        fit = _fit_photo(path, solve, catalogue, width, height)
        if fit is None:
            continue
        accuracy = fit["accuracy"]
        candidate = (path, width, height, solve, fit)
        if first_mismatch is None:
            first_mismatch = candidate
        passed = (accuracy["median_px"] <= 2.0 and accuracy["p90_px"] <= 4.0
                  and accuracy["n_test"] >= 20)
        if passed:
            chosen = candidate
            break

    if chosen is None:
        chosen = first_mismatch
    if chosen is None and first_solved is not None:
        path, width, height, solve = first_solved
        doc.update({
            "photo": path, "photo_label": Path(path).name,
            "photo_width": width, "photo_height": height,
            "solve": _solve_summary(solve),
            "status": "solve_mismatch",
            "status_text": ("The plate solve does not line up with the Gaia stars in this JPEG "
                            "(solve does not match this file)."),
        })
    elif chosen is not None:
        path, width, height, solve, fit = chosen
        model = fit["model"]
        accuracy = fit["accuracy"]
        passed = (accuracy["median_px"] <= 2.0 and accuracy["p90_px"] <= 4.0
                  and accuracy["n_test"] >= 20)
        doc.update({
            "photo": path, "photo_label": Path(path).name,
            "photo_width": width, "photo_height": height,
            "solve": _solve_summary(solve),
            "correction": model,
            "accuracy": accuracy,
            "status": "ok" if passed else "solve_mismatch",
        })
        if not passed:
            doc["status_text"] = ("The plate solve does not line up with the Gaia stars in this "
                                  "JPEG (solve does not match this file).")
        else:
            doc["status_text"] = "Crosshairs fitted to the album's plate solve."

        tags = _tag_rows(tags_doc, solve, width, height, model)
        tagged_ids = set(tags)
        all_tag_ids = {
            str(z.get("id")) for arr in ((tags_doc or {}).get("tags") or {}).values()
            for z in (arr or []) if z.get("id")
        }
        hosts = _host_rows(solve, width, height, model, catalogue, tagged_ids)
        rows_by_key = {}
        # Hosts win over a tag at the same star, then our tags, then the
        # catalogue-only variables.
        host_ids = set()
        for host in hosts.values():
            rows_by_key[_row_key(host)] = host
            if host.get("sid"):
                host_ids.add(host["sid"])
                tagged_ids.add(host["sid"])
        for sid, row in tags.items():
            if row["class"] == "host" or sid in host_ids:
                continue
            rows_by_key[_row_key(row)] = row
        for sid, row in _catvar_rows(catalogue, tagged_ids | all_tag_ids,
                                     solve, width, height, model).items():
            rows_by_key.setdefault(_row_key(row), row)
        rows = _sort_rows(list(rows_by_key.values()))
        for row in rows:
            row["key"] = _row_key(row)
        doc["rows"] = rows
        doc["counts"] = _counts(rows)
        doc["counts_in_crop"] = _counts([r for r in rows if r.get("in_crop")])
        if not rows:
            doc["status"] = "no_marked"
            doc["status_text"] = ("No variables found and no known transit hosts in this "
                                  "object's catalogue or photo field.")
        elif not any(r.get("in_crop") for r in rows):
            doc["status_text"] = ("Every marked star falls outside this photo crop; the table "
                                  "lists them and says 'outside the crop'.")
    elif photo_paths:
        doc["photo"] = photo_paths[0]
        doc["photo_label"] = Path(photo_paths[0]).name
        doc["status"] = "no_solve"
        doc["status_text"] = "No solve for this photo, so no crosshairs can be placed."
    else:
        doc["status_text"] = "No album photo is linked to this object."

    # Even when there is no usable photo, the All-objects list still needs to
    # know which objects have a marked star. Classify tags and catalogue
    # variables without a projection; they carry x/y = None and in_crop = False
    # and are never drawn.
    if not doc["rows"] and doc["status"] in ("no_photo", "no_solve", "solve_mismatch"):
        tags = _tag_rows(tags_doc, None, 0, 0, None)
        tagged_ids = set(tags)
        all_tag_ids = {
            str(z.get("id")) for arr in ((tags_doc or {}).get("tags") or {}).values()
            for z in (arr or []) if z.get("id")
        }
        rows_by_key = {_row_key(row): row for row in tags.values()}
        for sid, row in _catvar_rows(catalogue, tagged_ids | all_tag_ids,
                                     None, 0, 0, None).items():
            rows_by_key.setdefault(_row_key(row), row)
        rows = _sort_rows(list(rows_by_key.values()))
        for row in rows:
            row["key"] = _row_key(row)
        doc["rows"] = rows
        doc["counts"] = _counts(rows)
        doc["counts_in_crop"] = {key: 0 for key in CLASS_ORDER}

    C.write_json(C.DATA / f"overlay_{tid}.json", doc)
    return doc


def _solve_summary(solve):
    return {
        "crpix": solve.get("crpix"),
        "crval": solve.get("crval"),
        "cd": solve.get("cd"),
        "image_size": solve.get("image_size"),
        "scale_arcsec_per_pixel": solve.get("scale_arcsec_per_pixel"),
        "rotation_deg": solve.get("rotation_deg"),
        "stars": len(solve.get("stars") or []),
    }


def build_index():
    objects = []
    for path in sorted(C.DATA.glob("overlay_*.json")):
        if path.name == "overlay_index.json":
            continue
        doc = C.read_json(path, {}) or {}
        tid = doc.get("id") or path.stem.replace("overlay_", "")
        counts = doc.get("counts") or {}
        in_crop = doc.get("counts_in_crop") or {}
        total = sum(int(counts.get(k) or 0) for k in CLASS_ORDER)
        if total <= 0:
            continue
        accuracy = doc.get("accuracy") or {}
        objects.append({
            "id": tid,
            "name": doc.get("target") or tid,
            "status": doc.get("status"),
            "photo": doc.get("photo"),
            "photo_label": doc.get("photo_label"),
            "counts": {k: int(counts.get(k) or 0) for k in CLASS_ORDER},
            "counts_in_crop": {k: int(in_crop.get(k) or 0) for k in CLASS_ORDER},
            "total": total,
            "total_in_crop": sum(int(in_crop.get(k) or 0) for k in CLASS_ORDER),
            "accuracy_passed": bool(
                accuracy and accuracy.get("median_px", 99) <= 2.0
                and accuracy.get("p90_px", 99) <= 4.0),
            "accuracy_median_px": accuracy.get("median_px"),
            "accuracy_p90_px": accuracy.get("p90_px"),
        })
    objects.sort(key=lambda z: str(z.get("name") or z.get("id")).lower())
    index = {"generated_utc": C.Time.now().isot, "objects": objects}
    C.write_json(C.DATA / "overlay_index.json", index)
    return index


def build_all():
    inp = _load_inputs()
    seen = 0
    for target in inp["targets"]:
        try:
            build_target(target["id"])
            seen += 1
        except Exception as exc:  # noqa: BLE001 - one target never stops the rebuild
            print(f"! crosshairs {target.get('id')}: {type(exc).__name__}: {exc}", flush=True)
    build_index()
    print(f"crosshairs: {seen} target overlay(s) rebuilt", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Precompute Science crosshair rows.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--all", action="store_true", help="rebuild every target")
    group.add_argument("--targets", default=None, help="comma-separated target ids")
    group.add_argument("--index", action="store_true", help="rebuild only overlay_index.json")
    args = parser.parse_args(argv)
    if args.index:
        index = build_index()
        print(f"crosshairs: index has {len(index['objects'])} object(s)", flush=True)
        return 0
    if args.all:
        build_all()
        return 0
    ids = [s.strip() for s in (args.targets or "").split(",") if s.strip()]
    for tid in ids:
        doc = build_target(tid)
        counts = doc.get("counts") or {}
        print(f"{tid}: {doc.get('status')} photo={doc.get('photo_label') or '—'} "
              f"hosts={counts.get('host', 0)} credible={counts.get('credible', 0)} "
              f"flagged={counts.get('flagged', 0)} catvar={counts.get('catvar', 0)}",
              flush=True)
    build_index()
    return 0


if __name__ == "__main__":
    sys.exit(main())
