#!/usr/bin/env python3
"""Align bearing-named wide-camera photos on EACH OTHER before they are stitched, so the roof lines continue across
the seams. Owner 2026-12-18: "The house roofs have to line up."

The photos are aimed ROBOTICALLY by the mount (owner 12-18: "These are not hand aimed, they are robotically aimed"),
so the commanded bearings (N = 0, NE = 45 ...) and the 40 deg are exact relative to each other. What the nominal stitch
gets wrong is SHARED by every shot: the wide lens's true scale and radial distortion, the wide camera's small mounting
offset from the main optics (tilt up/down and roll), and a lean of the tripod base (which turns into an altitude and
roll error that varies with bearing). Neighbours overlap above about 45 deg altitude (a 33 x 59 deg frame every 45 deg of azimuth), which is
where the roof is. So:

  1. SIFT features in each neighbouring pair, kept only where the nominal pointing already puts both within
     MATCH_DEG of each other, then a RANSAC homography (a camera turning on the spot) per pair; its inliers are the
     static scene (clouds drift between shots and fall out of the homography or are outvoted).
  2. One least-squares solve of those SIX shared numbers (camera tilt, camera roll, base lean east/north, lens
     scale, k1) so that each matched point gives the SAME sky direction in both photos. The ring of photos closes at
     360 deg, which pins the scale. The common bearing (the mount's north) cannot be seen from the seams and is kept.
     Weak priors (tilt 3 deg, roll 3 deg, lean 2 deg, scale 5 %, k1 0.1) only keep the solve well posed.

Camera model (shared with horizon_pano.frame_map): forward = (az, alt); right = horizontal, toward growing azimuth;
up = toward the zenith; roll turns right/up about forward. Ideal tangent coordinates (x, y) map to pixels through
k1: (x, y) * (1 + k1 r^2), then col = cx + x / s, row = cy - y / s with s = radians per pixel.

    python tools/horizon_align.py data/horizon_photos/<folder>      # writes <folder>/pointing.json, prints residuals
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

D2R = math.pi / 180
MATCH_DEG = 12.0          # nominal pointing may be this far off and a match is still believed
WORK = 0.5                # features on half-size pictures
PRIOR = [3.0, 3.0, 2.0, 2.0, 0.05, 0.1]       # tilt, roll, lean E, lean N (deg), log scale, k1


def basis(az, alt, roll):
    a, e, r = az * D2R, alt * D2R, roll * D2R
    f = np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)])
    r0 = np.array([math.cos(a), -math.sin(a), 0.0])
    u0 = np.cross(r0, f)
    return f, math.cos(r) * r0 + math.sin(r) * u0, -math.sin(r) * r0 + math.cos(r) * u0


def _rot(ax, deg):
    c, s_ = math.cos(deg * D2R), math.sin(deg * D2R)
    if ax == "x":
        return np.array([[1, 0, 0], [0, c, -s_], [0, s_, c]])
    return np.array([[c, 0, s_], [0, 1, 0], [-s_, 0, c]])


def shared_camera(az, alt, q):
    """Camera basis of a robotically aimed shot: commanded (az, alt) + the shared offsets q = [tilt, roll, leanE,
    leanN] (deg). Tilt and roll are the camera's own offset from the mount; the lean turns the whole mount."""
    f, r, u = basis(az, alt + q[0], q[1])
    R = _rot("y", q[2]) @ _rot("x", q[3])
    return R @ f, R @ r, R @ u


def dir_to_pix(d, W, H, cam, s, k1):
    """d: (..., 3) unit directions -> col, row, valid (in front of the camera)."""
    f, r, u = cam
    z = d @ f
    ok = z > 0.2
    z = np.where(ok, z, 1.0)
    x, y = (d @ r) / z, (d @ u) / z
    g = 1 + k1 * (x * x + y * y)
    return (W - 1) / 2 + x * g / s, (H - 1) / 2 - y * g / s, ok


def pix_to_dir(col, row, W, H, cam, s, k1):
    f, r, u = cam
    xd, yd = (col - (W - 1) / 2) * s, ((H - 1) / 2 - row) * s
    x, y = xd.copy(), yd.copy()
    for _ in range(4):                                        # invert the distortion
        g = 1 + k1 * (x * x + y * y)
        x, y = xd / g, yd / g
    d = f[None, :] + x[:, None] * r[None, :] + y[:, None] * u[None, :]
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def _gray(path: Path):
    import cv2
    a = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    a = cv2.resize(a, None, fx=WORK, fy=WORK, interpolation=cv2.INTER_AREA)
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(a)


def match_pair(fa, fb, ka, kb, s0):
    """Inlier pixel pairs (full-res) between neighbouring photos a and b."""
    import cv2
    (pa, da), (pb, db) = ka, kb
    if da is None or db is None or len(pa) < 8 or len(pb) < 8:
        return np.zeros((0, 2)), np.zeros((0, 2))
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.8 * x[1].distance]
    if len(good) < 8:
        return np.zeros((0, 2)), np.zeros((0, 2))
    A = np.array([pa[g.queryIdx] for g in good]) / WORK
    B = np.array([pb[g.trainIdx] for g in good]) / WORK
    cama, camb = basis(fa["_az"], fa["_alt"], 0), basis(fb["_az"], fb["_alt"], 0)
    dA = pix_to_dir(A[:, 0], A[:, 1], fa["w"], fa["h"], cama, s0, 0.0)
    dB = pix_to_dir(B[:, 0], B[:, 1], fb["w"], fb["h"], camb, s0, 0.0)
    near = np.degrees(np.arccos(np.clip((dA * dB).sum(1), -1, 1))) < MATCH_DEG
    A, B = A[near], B[near]
    if len(A) < 8:
        return np.zeros((0, 2)), np.zeros((0, 2))
    H, inl = cv2.findHomography(A.astype(np.float32), B.astype(np.float32), cv2.RANSAC, 6.0)
    if H is None:
        return np.zeros((0, 2)), np.zeros((0, 2))
    k = inl.ravel().astype(bool)
    return A[k], B[k]


def refine(frames: list[dict]) -> dict:
    """Solve pointing for photo frames (each with path, _az, _alt, w, h, rad_px). Returns the pointing record."""
    import cv2
    from scipy.optimize import least_squares
    order = sorted(range(len(frames)), key=lambda i: frames[i]["_az"])
    sift = cv2.SIFT_create(nfeatures=4000)
    kp = {}
    for i in order:
        g = _gray(frames[i]["path"])
        k, d = sift.detectAndCompute(g, None)
        kp[i] = (np.array([p.pt for p in k]) if k else np.zeros((0, 2)), d)
    s0 = frames[0]["rad_px"]
    pairs = []
    for j in range(len(order)):
        a, b = order[j], order[(j + 1) % len(order)]
        if a == b or (len(order) == 2 and j == 1):
            continue
        gap = (frames[b]["_az"] - frames[a]["_az"]) % 360
        if gap > 90:
            continue                                          # not neighbours (a missing bearing)
        A, B = match_pair(frames[a], frames[b], kp[a], kp[b], s0)
        if len(A) >= 12:
            pairs.append((a, b, A, B))
    n = len(frames)

    def unpack(p):
        cams = [shared_camera(frames[i]["_az"], frames[i]["_alt"], p[:4]) for i in range(n)]
        return cams, s0 * math.exp(p[4]), p[5]

    def resid(p):
        cams, s, k1 = unpack(p)
        out = []
        for a, b, A, B in pairs:
            dA = pix_to_dir(A[:, 0], A[:, 1], frames[a]["w"], frames[a]["h"], cams[a], s, k1)
            dB = pix_to_dir(B[:, 0], B[:, 1], frames[b]["w"], frames[b]["h"], cams[b], s, k1)
            out.append(((dA - dB) / D2R).ravel())              # degrees, 3 components per match
        return np.concatenate(out + [p / np.array(PRIOR)])

    def pair_rms(p):
        cams, s, k1 = unpack(p)
        rows = []
        for a, b, A, B in pairs:
            dA = pix_to_dir(A[:, 0], A[:, 1], frames[a]["w"], frames[a]["h"], cams[a], s, k1)
            dB = pix_to_dir(B[:, 0], B[:, 1], frames[b]["w"], frames[b]["h"], cams[b], s, k1)
            ang = np.degrees(np.arccos(np.clip((dA * dB).sum(1), -1, 1)))
            rows.append((frames[a]["path"].stem, frames[b]["path"].stem, len(A), float(np.median(ang)), float(np.percentile(ang, 90))))
        return rows

    p0 = np.zeros(6)
    before = pair_rms(p0)
    sol = least_squares(resid, p0, loss="soft_l1", f_scale=0.15, max_nfev=400) if pairs else None
    p = sol.x if sol is not None else p0
    after = pair_rms(p)
    cams, s, k1 = unpack(p)
    return {
        "model": "robotic aim: commanded bearings and altitude exact; shared camera tilt/roll, base lean, lens",
        "shared": {"tilt_deg": round(float(p[0]), 3), "roll_deg": round(float(p[1]), 3),
                   "lean_east_deg": round(float(p[2]), 3), "lean_north_deg": round(float(p[3]), 3)},
        "cams": {frames[i]["path"].name: [list(map(float, v)) for v in cams[i]] for i in range(n)},
        "rad_px": float(s), "k1": round(float(k1), 5), "scale_vs_nominal": round(s / s0, 5),
        "pairs": [{"a": a, "b": b, "matches": m, "median_deg_before": round(mb, 3), "p90_deg_before": round(pb, 3),
                   "median_deg_after": round(ma, 3), "p90_deg_after": round(pa, 3)}
                  for (a, b, m, mb, pb), (_, _, _, ma, pa) in zip(before, after)],
        "how": "horizon_align.py: SIFT + RANSAC homography per neighbour pair, one least-squares solve (owner 12-18)",
    }


def main() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import horizon_pano as hp
    d = Path(sys.argv[1])
    fr = hp.photo_frames(d, use_pointing=False)
    rec = refine(fr)
    sig = {f["path"].name: [f["path"].stat().st_size, int(f["path"].stat().st_mtime)] for f in fr}
    rec["files"] = sig
    (d / "pointing.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    for q in rec["pairs"]:
        print(f"{q['a']:>3}-{q['b']:<3} matches {q['matches']:4d} | seam error median {q['median_deg_before']:.2f} -> "
              f"{q['median_deg_after']:.2f} deg, 90% {q['p90_deg_before']:.2f} -> {q['p90_deg_after']:.2f}")
    print(f"lens scale x{rec['scale_vs_nominal']:.4f}, k1 {rec['k1']:+.4f} | " +
          ", ".join(f"{k} {v:+.2f}" for k, v in rec["shared"].items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
