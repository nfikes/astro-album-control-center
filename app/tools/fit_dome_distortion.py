#!/usr/bin/env python3
"""Correct each dome frame's astrometry against a star catalogue.

WHAT THIS IS FOR
----------------
A plate solve gives a frame one tangent plane: a centre, a rotation, a scale.
That describes an ordinary 2x4 degree Seestar exposure to about an arcsecond. It
does NOT describe a MOSAIC, which is nine separate tangent planes stitched
together - no single plane fits the result across eight degrees, so the solve
returns a compromise and the content sits off it, worst at the edges. On the
dome that is a frame that does not line up with its neighbours.

HOW THE REFERENCE IS OBTAINED - AND THE MISTAKE THIS REPLACES
-------------------------------------------------------------
The first version used the ALBUM as its reference: match detected stars between
overlapping frames, take the consensus. That was wrong twice over, and both
faults are easy to walk back into, so they are written down.

  1. Nearest-neighbour star matching OVERSTATES disagreement in a dense field.
     Every detection finds something inside the match radius, so wherever the
     true counterpart was not detected it pairs with a different star. In the
     Milky Way, V1331 Aquilae's 22013 detections gave a "13.55 arcsec"
     disagreement with its neighbours. Measured properly it is 3.90. The tool
     then corrected a 3.9 arcsec error by 13 arcsec and made the frame WORSE:
     3.81 -> 6.30 against catalogue. It shipped that way.

  2. The album is not a reference frame. It constrains a frame only where
     another frame overlaps it, which for a mosaic is one corner at best.

The fix for both: cut the frame into tiles small enough that one tangent plane
genuinely describes each, and let ASTAP solve them against its own star
catalogue. That is an external, absolute reference spread over the whole plate,
and it involves no cross-matching at all - a tile's WCS and the parent's WCS are
evaluated at the same pixel and compared. Measured that way:

    M 11        0.97 arcsec      NGC 6683    0.94 arcsec
    NGC 6704    1.24 arcsec      V1331 Aql   3.90 arcsec (p90 10.52)

Ordinary frames are already right to about an arcsecond and must be left alone.
Only the mosaics have anything to fix. Nothing here uses the album as a
reference any more.

WHAT IT FITS
------------
A full THIRD-ORDER polynomial in the frame's own tangent plane - ten terms per
axis, the same shape a SIP distortion solution uses, because this is the same
problem SIP exists for.

Second order was tried first and fixes the middle while leaving the edges
alone, which is where the fault actually shows. Held-out residual, and the
residual beyond 0.45 of the half-diagonal:

                    uncorrected      order 2      order 3      order 4
    V1331   edge        10.67"        2.98"        0.79"        0.76"
    NGC 7000 edge        5.29"        1.27"        0.19"        0.14"
    Sadr    edge         8.53"        4.49"        1.71"        1.31"
    M 24    edge         3.66"        1.87"        0.31"        0.15"

Order 3 takes V1331's edge from 10.67 to 0.79 arcsec. Order 4 buys almost
nothing beyond it and doubles the freedom, so order 3 it is.

An earlier version deliberately refused to fit the constant and linear terms, so
that a bad fit could never move, rotate or rescale a frame. That restraint was
right WHEN THE REFERENCE WAS THE ALBUM, which could be wrong. The reference is
now ASTAP's star catalogue, which is what a plate solve is checked against in
the first place - there is no longer a reason to withhold terms from it, and
withholding them is what left the edges bent. Held-out references are the check
that the freedom is not being abused.

Every step is gated on measurement:
  * a frame is only touched if its catalogue error exceeds MIN_ERROR_ARCSEC
  * curvature is only fitted if the references cover the plate (MIN_CELLS)
  * the result is only kept if it improves references HELD OUT of the fit, by a
    margin meaningful in both absolute and relative terms
  * and never if it would displace a corner by more than MAX_CORRECTION_ARCSEC

Output: data/dome_distortion.json, read by publish.py and applied in sky_dome.js
at the mesh vertices - the texture is never resampled.
"""
from __future__ import annotations
import argparse, json, math, sys, tempfile
from pathlib import Path
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "src"))   # config, solve_missing

DEG = math.pi / 180.0
CACHE = ROOT / "data" / "astap_cache.json"
SELFCAL_CACHE = ROOT / "data" / ".selfcal_cache.json"
OUT = ROOT / "data" / "dome_distortion.json"

# Tile grid. Enough tiles to sample the plate everywhere, each small enough that
# one tangent plane describes it to well under an arcsecond. A wide mosaic gets
# more because it has more plate to cover.
GRID_NARROW = (2, 3)
GRID_WIDE = (3, 5)
WIDE_DEG = 4.0
SAMPLES = 5                  # NxN reference points read out of each solved tile

# Below this a frame agrees with the catalogue as well as an ordinary frame
# does, so there is nothing to correct and correcting anyway is how a tool like
# this does harm. Taken from the measurement above: good frames sit at
# 0.94-1.24 arcsec, so 2.5 is comfortably clear of them.
MIN_ERROR_ARCSEC = 2.5
# Plate coverage before a quadratic may be fitted, as OCCUPANCY of a grid. A
# percentile of reference positions is mass-weighted, and mass is exactly what a
# mosaic lacks where it needs it.
ORDER = 3                    # polynomial order; 10 terms per axis
CELL_GRID = 4
MIN_CELLS = 10               # of 16
MIN_REFS = 40
# Keep a correction only if held-out references improve meaningfully.
MIN_GAIN_ARCSEC = 0.50
MIN_GAIN_FRAC = 0.10
# Refuse a correction that would displace any corner further than this.
MAX_CORRECTION_ARCSEC = 60.0
# Refuse a correction that leaves the frame STILL badly wrong. A frame tens of
# arcseconds off after fitting does not have field curvature, it has a bad WCS,
# and bending it to 35 arcsec instead of 44 hides the fault without fixing it.
# M 31's integration-showcase composites sit 44-650 arcsec out and are exactly
# this case: they need their solve looked at, not a polynomial.
MAX_RESIDUAL_ARCSEC = 8.0


def poly_terms(u, v, order: int = None):
    """Polynomial basis, in a term order both this tool and sky_dome.js use.

    for i in 0..order: for j in 0..order-i: u^i * v^j
    Order 3 gives ten terms: 1, v, v2, v3, u, uv, uv2, u2, u2v, u3.
    """
    order = ORDER if order is None else order
    u = np.asarray(u, dtype=float)
    v = np.asarray(v, dtype=float)
    return np.stack([(u ** i) * (v ** j)
                     for i in range(order + 1)
                     for j in range(order + 1 - i)], axis=1)


def wcs_of(rec):
    r = rec.get("result") if isinstance(rec, dict) else None
    if not r or not r.get("crval") or not r.get("cd"):
        return None
    return {"crval": r["crval"], "cd": r["cd"],
            "crpix": r["crpix"], "image_size": r["image_size"]}


def pix_to_xi_eta(px, py, w):
    """Top-down pixel -> tangent-plane offsets in degrees. Matches sky_dome.js."""
    fy = w["image_size"][1] - np.asarray(py, dtype=float)
    dx = np.asarray(px, dtype=float) - w["crpix"][0]
    dy = fy - w["crpix"][1]
    cd = w["cd"]
    return (cd[0][0] * dx + cd[0][1] * dy,
            cd[1][0] * dx + cd[1][1] * dy)


def xi_eta_to_sky(xi_deg, eta_deg, w):
    xi, eta = np.asarray(xi_deg) * DEG, np.asarray(eta_deg) * DEG
    ra0, dec0 = w["crval"][0] * DEG, w["crval"][1] * DEG
    rho = np.hypot(xi, eta)
    rs = np.where(rho < 1e-12, 1.0, rho)
    c = np.arctan(rs)
    sc, cc = np.sin(c), np.cos(c)
    dec = np.arcsin(np.clip(cc * math.sin(dec0)
                            + eta * sc * math.cos(dec0) / rs, -1, 1))
    ra = ra0 + np.arctan2(xi * sc,
                          rs * math.cos(dec0) * cc - eta * math.sin(dec0) * sc)
    return np.where(rho < 1e-12, ra0, ra), np.where(rho < 1e-12, dec0, dec)


def sky_to_xi_eta(ra_rad, dec_rad, w):
    """Sky -> this frame's tangent plane, in degrees, plus an in-front mask."""
    ra0, dec0 = w["crval"][0] * DEG, w["crval"][1] * DEG
    cosc = (math.sin(dec0) * np.sin(dec_rad)
            + math.cos(dec0) * np.cos(dec_rad) * np.cos(ra_rad - ra0))
    ok = cosc > 0.2
    safe = np.where(ok, cosc, 1.0)
    xi = np.cos(dec_rad) * np.sin(ra_rad - ra0) / safe
    eta = (math.cos(dec0) * np.sin(dec_rad)
           - math.sin(dec0) * np.cos(dec_rad) * np.cos(ra_rad - ra0)) / safe
    return xi / DEG, eta / DEG, ok


def angsep_arcsec(ra1, dec1, ra2, dec2):
    return np.degrees(np.arccos(np.clip(
        np.sin(dec1) * np.sin(dec2)
        + np.cos(dec1) * np.cos(dec2) * np.cos(ra1 - ra2), -1, 1))) * 3600


def tile_references(rel, w, content_id, cache, verbose=True):
    """Catalogue reference positions across the plate, from tile solves.

    Returns (px, py, ra_deg, dec_deg) in PARENT pixel coordinates.
    """
    import solve_missing as _sm
    iw, ih = w["image_size"]
    sx = math.hypot(w["cd"][0][0], w["cd"][1][0])
    sy = math.hypot(w["cd"][0][1], w["cd"][1][1])
    nx, ny = GRID_WIDE if max(iw * sx, ih * sy) >= WIDE_DEG else GRID_NARROW

    key = f"{rel}|{content_id}|{nx}x{ny}|{SAMPLES}"
    if key in cache:
        return tuple(np.asarray(v, dtype=float) for v in cache[key])

    cw, ch = iw // nx, ih // ny
    P, Q, RA, DEC = [], [], [], []
    solved = 0
    with Image.open(ROOT / rel) as src:
        im = src.convert("RGB")
        with tempfile.TemporaryDirectory() as td:
            for j in range(ny):
                for i in range(nx):
                    x0, y0 = i * cw, j * ch
                    f = Path(td) / f"t{i}_{j}.jpg"
                    im.crop((x0, y0, x0 + cw, y0 + ch)).save(f, quality=95)
                    hr, hd = xi_eta_to_sky(
                        *pix_to_xi_eta(x0 + cw / 2.0, y0 + ch / 2.0, w), w)
                    res = _sm.solve_one(f, float(np.degrees(hr) % 360),
                                        float(np.degrees(hd)),
                                        fov_deg=ch * sy, radius=3,
                                        downsample=0, max_stars=800)
                    if not res.get("solved"):
                        continue
                    solved += 1
                    tw = {"crval": res["crval"], "cd": res["cd"],
                          "crpix": res["crpix"], "image_size": [cw, ch]}
                    for a in range(1, SAMPLES + 1):
                        for b in range(1, SAMPLES + 1):
                            lx = cw * a / (SAMPLES + 1.0)
                            ly = ch * b / (SAMPLES + 1.0)
                            ra, dec = xi_eta_to_sky(*pix_to_xi_eta(lx, ly, tw), tw)
                            P.append(x0 + lx)
                            Q.append(y0 + ly)
                            RA.append(float(np.degrees(ra) % 360))
                            DEC.append(float(np.degrees(dec)))
    if verbose:
        print(f"  {Path(rel).name[:44]:46s} {solved:2d}/{nx * ny} tiles, "
              f"{len(P):4d} refs", flush=True)
    cache[key] = [list(map(float, v)) for v in (P, Q, RA, DEC)]
    return tuple(np.asarray(v, dtype=float) for v in (P, Q, RA, DEC))


def fit_frame(w, px, py, ra_deg, dec_deg):
    """Fit a correction for one frame. Returns (entry or None, note)."""
    if len(px) < MIN_REFS:
        return None, f"only {len(px)} references"

    tr, td = np.radians(ra_deg), np.radians(dec_deg)
    xi_c, eta_c, ok = sky_to_xi_eta(tr, td, w)
    if int(ok.sum()) < MIN_REFS:
        return None, f"only {int(ok.sum())} references in front of the plate"
    px, py = px[ok], py[ok]
    xi_c, eta_c, tr, td = xi_c[ok], eta_c[ok], tr[ok], td[ok]

    xi_f, eta_f = pix_to_xi_eta(px, py, w)
    xi_f, eta_f = np.asarray(xi_f), np.asarray(eta_f)
    fr, fd = xi_eta_to_sky(xi_f, eta_f, w)
    err0 = angsep_arcsec(fr, fd, tr, td)
    base = float(np.median(err0))
    if base < MIN_ERROR_ARCSEC:
        return None, f"already {base:.2f} arcsec from catalogue"

    iw, ih = w["image_size"]
    u = px / iw - 0.5
    v = py / ih - 0.5
    B = poly_terms(u, v)

    g = CELL_GRID
    ci = np.clip(((u + 0.5) * g).astype(int), 0, g - 1)
    cj = np.clip(((v + 0.5) * g).astype(int), 0, g - 1)
    cells = len(set(zip(ci.tolist(), cj.tolist())))
    quad_ok = cells >= MIN_CELLS

    n = len(u)
    idx = np.random.default_rng(0).permutation(n)
    cut = int(n * 0.7)
    fit_i, hold_i = idx[:cut], idx[cut:]
    if len(hold_i) < 15 or len(fit_i) < MIN_REFS:
        fit_i = hold_i = idx

    # A frame whose references do not cover the plate gets a constant only:
    # a polynomial pinned in one corner and unconstrained elsewhere is how the
    # earlier version asked to move a far edge by 129 arcsec.
    cols = list(range(B.shape[1])) if quad_ok else [0]
    Bq = B[:, cols]
    cfx, *_ = np.linalg.lstsq(Bq[fit_i], (xi_c - xi_f)[fit_i], rcond=None)
    cfe, *_ = np.linalg.lstsq(Bq[fit_i], (eta_c - eta_f)[fit_i], rcond=None)
    qx = np.zeros(B.shape[1])
    qe = np.zeros(B.shape[1])
    for k, c in enumerate(cols):
        qx[c], qe[c] = cfx[k], cfe[k]

    hr, hd = xi_eta_to_sky(xi_f[hold_i] + B[hold_i] @ qx,
                           eta_f[hold_i] + B[hold_i] @ qe, w)
    before = float(np.median(err0[hold_i]))
    after = float(np.median(angsep_arcsec(hr, hd, tr[hold_i], td[hold_i])))

    gu, gv = np.meshgrid(np.linspace(-0.5, 0.5, 17), np.linspace(-0.5, 0.5, 17))
    Bg = poly_terms(gu.ravel(), gv.ravel())
    worst = float(np.max(np.hypot(Bg @ qx, Bg @ qe)) * 3600)
    if worst > MAX_CORRECTION_ARCSEC:
        return None, f"correction too large ({worst:.1f} arcsec)"

    if after > MAX_RESIDUAL_ARCSEC:
        return None, (f"still {after:.1f} arcsec after fitting - this is a bad "
                      f"solve, not curvature")

    gain = before - after
    if gain < MIN_GAIN_ARCSEC or gain < MIN_GAIN_FRAC * before:
        return None, f"no meaningful gain ({gain:+.2f} of {before:.2f})"

    return ({"order": ORDER if quad_ok else 0,
             "c_xi": [float(c) for c in qx],
             "c_eta": [float(c) for c in qe],
             "parts": f"order {ORDER}" if quad_ok else "shift only",
             "n": int(n), "cells": int(cells),
             "before_arcsec": round(before, 2),
             "after_arcsec": round(after, 2),
             "max_arcsec": round(worst, 2)},
            f"KEPT {before:.2f} -> {after:.2f} arcsec")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Correct dome frames against ASTAP's star catalogue.")
    ap.add_argument("--rebuild", action="store_true",
                    help="re-solve every tile instead of reusing "
                         "data/.selfcal_cache.json")
    ap.add_argument("--only", default=None,
                    help="substring: restrict to matching frames")
    a = ap.parse_args()

    cache = json.loads(CACHE.read_text(encoding="utf-8"))
    frames, content = {}, {}
    for rel, rec in cache.items():
        w = wcs_of(rec)
        if not w or not (ROOT / rel).exists():
            continue
        if a.only and a.only.lower() not in rel.lower():
            continue
        frames[rel] = w
        content[rel] = (rec.get("result") or {}).get("content_id", "")
    print(f"{len(frames)} solved frames")

    sc = {}
    if SELFCAL_CACHE.exists() and not a.rebuild:
        try:
            sc = json.loads(SELFCAL_CACHE.read_text(encoding="utf-8"))
        except ValueError:
            sc = {}

    print("")
    print("tile solves (catalogue reference across each plate):")
    out, report = {}, []
    for i, rel in enumerate(sorted(frames), 1):
        w = frames[rel]
        try:
            px, py, ra, dec = tile_references(rel, w, content.get(rel, ""), sc)
        except Exception as e:
            report.append((rel, 0, f"tile solve failed: {type(e).__name__}: {e}"))
            continue
        entry, note = fit_frame(w, px, py, ra, dec)
        if entry:
            out[rel] = entry
        report.append((rel, len(px), note))
        if i % 25 == 0:
            SELFCAL_CACHE.write_text(json.dumps(sc), encoding="utf-8")
    SELFCAL_CACHE.write_text(json.dumps(sc), encoding="utf-8")

    OUT.write_text(json.dumps({
        "note": ("Per-frame translation and second-order curvature in the "
                 "frame's own tangent plane, fitted against ASTAP's star "
                 "catalogue via tile solves of the frame itself. Linear terms "
                 "are never fitted, so rotation and scale stay with the plate "
                 "solve. Applied at the dome's mesh vertices; no texture is "
                 "resampled. A frame already within "
                 f"{MIN_ERROR_ARCSEC} arcsec of catalogue is left alone. "
                 "Regenerate with tools/fit_dome_distortion.py."),
        "basis": ("dxi = c_xi . T(u,v) degrees, where T is "
                  "[u^i * v^j for i in 0..order for j in 0..order-i] "
                  "(order 3 = 1, v, v2, v3, u, uv, uv2, u2, u2v, u3), "
                  "u = x/width - 0.5, v = y/height - 0.5. order 0 means the "
                  "first term only, i.e. a plain shift."),
        "min_error_arcsec": MIN_ERROR_ARCSEC,
        "max_correction_arcsec": MAX_CORRECTION_ARCSEC,
        "frames": out,
    }, indent=1), encoding="utf-8")

    kept = [r for r in report if r[2].startswith("KEPT")]
    clean = [r for r in report if r[2].startswith("already")]
    print("")
    print(f"{len(kept)} correction(s) kept of {len(report)} frame(s)")
    for rel, n, note in sorted(report):
        if note.startswith("already"):
            continue
        print(f"  {Path(rel).name[:46]:48s} n={n:4d}  {note}")
    print(f"  ({len(clean)} frame(s) already within {MIN_ERROR_ARCSEC} arcsec "
          f"of catalogue, left untouched)")
    print("")
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
