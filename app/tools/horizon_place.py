#!/usr/bin/env python3
"""Place every wide-camera photo of a folder by what it shares with the others: each photo's OWN bearing, altitude and
roll. Owner 2026-12-18: "Maybe the compass is off, I will continue to take pictures, you might be able to figure out
where they go." Photos may be named by bearing (N, NE, 135 ...) or not at all (IMG_6004, in extras/): an unnamed
photo is placed only by what it shares with the others.

  1. Pairs: SIFT on CLAHE half-size pictures and a RANSAC homography per pair, kept when the homography is a turn of
     the camera on the spot (singular-value ratio of K^-1 H K under ROT_FIT) with >= MIN_INLIERS inliers. A photo
     still outside the main group is then tried with a rotation-only RANSAC on each feature's 3 nearest descriptor
     partners (repeated house siding hides the true partner from a ratio test), kept at >= ROT_INLIERS.
  2. One least-squares solve of every photo in the main group (the one holding the most named photos): bearing,
     altitude and roll each, the lens fixed at the Seestar S30 Pro wide camera's 32.13 x 54.22 deg (owner 12-18), every
     match asked to give the same sky direction in both photos. One common rotation cannot be seen from overlaps: its
     bearing is set so the named photos are right ON AVERAGE (the gauge), its tilt by weak priors toward the commanded
     altitude and roll 0 (the mount levels itself; a true base lean is indistinguishable from a level ring).
  3. A group with no feature link to the main one (a blank house wall) is slid as one rigid piece over bearing and
     altitude and put where its edges agree best with the photos already placed (normalised cross-correlation of
     gradient pictures on one sky grid), when that agreement reaches EDGE_MIN. Best group first, then the rest again.
  4. A named photo still unplaced keeps its name's bearing, with altitude and roll from the base lean fitted to the
     placed photos; an unnamed one is left out.

Writes <folder>/placement.json {"photos": {"<path in folder>": {"az", "alt", "roll", "how", ...}}, "files": ...}, which
horizon_pano.photo_frames uses. Pixels only: no EXIF is read, nothing about the place is written.

    python tools/horizon_place.py data/horizon_photos/<folder>
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import horizon_align as ha      # noqa: E402  (camera model shared with the stitcher and the dome)

LENS_W = 32.13            # deg across the 2160-px side (owner 12-18)
WORK = 0.5                # features on half-size pictures
MIN_INLIERS = 15
ROT_FIT = 1.6             # K^-1 H K singular-value ratio: 1 = a pure turn
ROT_INLIERS = 100         # rotation-only RANSAC: true house pairs gave 126 and 340, false ones 33-60
ROT_TOL_DEG = 0.25
ROT_ITERS = 40000
EDGE_MIN = 0.40           # edge agreement to place a feature-less group (true: 0.47-0.57; best wrong peak 0.39)
EDGE_WEAK, EDGE_MARGIN = 0.25, 0.07   # or a weaker group whose polished spot beats its best spot >20 deg away by this
                                      # (the owner's N + IMG_6005/6006, seen mostly through cloud: 0.33 vs 0.22)
EDGE_W = 540              # edge pictures this wide
GRID = 0.25               # deg, the sky grid for the edge search
ALT_RANGE = (-4.0, 6.0)   # altitude search around the folder's altitude


def _rays(P, w, h):
    F = (w / 2) / math.tan(math.radians(LENS_W / 2))
    r = np.stack([(P[:, 0] - (w - 1) / 2) / F, -(P[:, 1] - (h - 1) / 2) / F, np.ones(len(P))], 1)
    return r / np.linalg.norm(r, axis=1, keepdims=True)


def _kabsch(a, b):
    """R with R a_i ~ b_i"""
    U, _, Vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    return Vt.T @ np.diag([1.0, 1.0, d]) @ U.T


def features(paths):
    import cv2
    sift = cv2.SIFT_create(nfeatures=12000, contrastThreshold=0.006, edgeThreshold=20)
    clahe = cv2.createCLAHE(3.0, (8, 8))
    out = []
    for p in paths:
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        h, w = g.shape
        k, desc = sift.detectAndCompute(clahe.apply(cv2.resize(g, None, fx=WORK, fy=WORK, interpolation=cv2.INTER_AREA)), None)
        out.append({"P": np.float64([x.pt for x in k]).reshape(-1, 2) / WORK, "d": desc, "w": w, "h": h})
    return out


def homography_pair(fa, fb):
    import cv2
    if fa["d"] is None or fb["d"] is None or len(fa["d"]) < 3 or len(fb["d"]) < 3:
        return None
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(fa["d"], fb["d"], k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    if len(good) < MIN_INLIERS:
        return None
    A, B = fa["P"][[g.queryIdx for g in good]], fb["P"][[g.trainIdx for g in good]]
    Hm, inl = cv2.findHomography(A.astype(np.float32), B.astype(np.float32), cv2.RANSAC, 8.0)
    if Hm is None:
        return None
    w, h = fa["w"], fa["h"]
    F = (w / 2) / math.tan(math.radians(LENS_W / 2))
    K = np.array([[F, 0, (w - 1) / 2], [0, F, (h - 1) / 2], [0, 0, 1]])
    sv = np.linalg.svd(np.linalg.inv(K) @ Hm @ K)[1]
    k = inl.ravel().astype(bool)
    if k.sum() < MIN_INLIERS or sv.max() / sv.min() >= ROT_FIT:
        return None
    return A[k], B[k]


def rotation_pair(fa, fb, seed=1):
    import cv2
    if fa["d"] is None or fb["d"] is None or len(fa["d"]) < 3 or len(fb["d"]) < 3:
        return None
    ra, rb = _rays(fa["P"], fa["w"], fa["h"]), _rays(fb["P"], fb["w"], fb["h"])
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(fa["d"], fb["d"], k=3)
    qa = np.array([x.queryIdx for mm in m for x in mm]); qb = np.array([x.trainIdx for mm in m for x in mm])
    A, B = ra[qa], rb[qb]
    # hypotheses from the more distinctive first partners (ratio < 0.9), inliers counted over all 3: a true pair with
    # 126 of 24000 candidates is otherwise drawn about once in 40000 tries
    pool, pos = [], 0
    for mm in m:
        if len(mm) >= 2 and mm[0].distance < 0.9 * mm[1].distance:
            pool.append(pos)
        pos += len(mm)
    pool = np.array(pool if len(pool) >= 10 else range(len(A)))
    tol, rng = math.cos(math.radians(ROT_TOL_DEG)), np.random.default_rng(seed)
    best, bi = 0, None
    for _ in range(ROT_ITERS):
        i, j = pool[rng.integers(0, len(pool), 2)]
        if i == j or abs(A[i] @ A[j] - B[i] @ B[j]) > 2e-4 or A[i] @ A[j] > 0.9999:
            continue
        R = _kabsch(np.stack([A[i], A[j], np.cross(A[i], A[j])]), np.stack([B[i], B[j], np.cross(B[i], B[j])]))
        inl = np.einsum("ij,ij->i", A @ R.T, B) > tol
        c = len(set(qa[inl].tolist()))
        if c > best:
            best, bi = c, inl
    if best < ROT_INLIERS:
        return None
    _, first = np.unique(qa[bi], return_index=True)            # one partner per feature
    idx = np.flatnonzero(bi)[first]
    return fa["P"][qa[idx]], fb["P"][qb[idx]]


def cam_of(M):
    """camera (forward, right, up) of a world-from-camera matrix with columns right, up, forward"""
    return M[:, 2], M[:, 0], M[:, 1]


def angles(cam):
    f, r, _ = cam
    az = math.degrees(math.atan2(f[0], f[1])) % 360
    alt = math.degrees(math.asin(max(-1.0, min(1.0, f[2]))))
    r0 = np.array([math.cos(math.radians(az)), -math.sin(math.radians(az)), 0.0])
    return az, alt, math.degrees(math.atan2(r @ np.cross(r0, f), r @ r0))


def mat(cam):
    f, r, u = cam
    return np.stack([r, u, f], 1)


def rel_rot(pair, feats):
    a, b, A, B = pair
    return _kabsch(_rays(A, feats[a]["w"], feats[a]["h"]), _rays(B, feats[b]["w"], feats[b]["h"]))


def components(n, pairs):
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for a, b, _, _ in pairs:
        parent[root(a)] = root(b)
    groups = {}
    for i in range(n):
        groups.setdefault(root(i), []).append(i)
    return list(groups.values())


def chain_cams(group, ref, cam0, pairs, feats):
    """cameras of a linked group from one photo's camera, walking the pair rotations (b_ray = R a_ray)"""
    cams, todo = {ref: cam0}, [ref]
    while todo:
        i = todo.pop()
        for p in pairs:
            a, b = p[0], p[1]
            if a == i and b in group and b not in cams:
                cams[b] = cam_of(mat(cams[a]) @ rel_rot(p, feats).T); todo.append(b)
            elif b == i and a in group and a not in cams:
                cams[a] = cam_of(mat(cams[b]) @ rel_rot(p, feats)); todo.append(a)
    return cams


def bundle(group, init, named, pairs, feats, alt0=40.0):
    """least squares over (az, alt, roll) of the group's photos; gauge = the named photos' mean bearing offset 0"""
    from scipy.optimize import least_squares
    idx = {g: k for k, g in enumerate(group)}
    ps = [p for p in pairs if p[0] in idx and p[1] in idx]
    a0 = np.array([angles(init[g]) for g in group])
    nm = [idx[g] for g in group if named[g] is not None]

    def cams(x):
        return [ha.basis(a0[k, 0] + x[3 * k], a0[k, 1] + x[3 * k + 1], a0[k, 2] + x[3 * k + 2]) for k in range(len(group))]

    def errs(x):
        cs, out = cams(x), []
        for a, b, A, B in ps:
            fa, fb = feats[a], feats[b]
            s = math.tan(math.radians(LENS_W / 2)) / (fa["w"] / 2)
            da = ha.pix_to_dir(A[:, 0], A[:, 1], fa["w"], fa["h"], cs[idx[a]], s, 0.0)
            db = ha.pix_to_dir(B[:, 0], B[:, 1], fb["w"], fb["h"], cs[idx[b]], s, 0.0)
            out.append((a, b, len(A), da, db))
        return out

    def resid(x):
        r = [((da - db) / ha.D2R).ravel() for *_, da, db in errs(x)]
        # bearing: loose around the start; altitude and roll: toward the commanded altitude and level (sets the tilt)
        pr = np.concatenate([x[0::3] / 30.0, (a0[:, 1] + x[1::3] - alt0) / 10.0, (a0[:, 2] + x[2::3]) / 10.0])
        offs = [((a0[k, 0] + x[3 * k] - named[group[k]] + 540) % 360) - 180 for k in nm]
        gauge = [np.mean(offs) / 0.01] if offs else [x[0] / 0.01]
        return np.concatenate(r + [pr, np.array(gauge)])
    x = least_squares(resid, np.zeros(3 * len(group)), loss="soft_l1", f_scale=0.1, max_nfev=2000).x
    cs = cams(x)
    rep = []
    for a, b, n, da, db in errs(x):
        e = np.degrees(np.arccos(np.clip((da * db).sum(1), -1, 1)))
        rep.append({"a": a, "b": b, "matches": n, "median_deg": round(float(np.median(e)), 3), "p90_deg": round(float(np.percentile(e, 90)), 3)})
    return {g: cs[idx[g]] for g in group}, rep


class EdgeSky:
    """gradient pictures of the photos, and the placed ones pre-rendered on one sky grid"""

    def __init__(self, paths, alt0):
        import cv2
        self.E = []
        for p in paths:
            g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            h = round(g.shape[0] * EDGE_W / g.shape[1])
            g = cv2.createCLAHE(3.0, (8, 8)).apply(cv2.resize(g, (EDGE_W, h), interpolation=cv2.INTER_AREA)).astype(np.float32)
            g = cv2.GaussianBlur(g, (0, 0), 1.5)
            self.E.append(np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)))
        self.s = math.tan(math.radians(LENS_W / 2)) / (EDGE_W / 2)
        self.az = np.arange(0, 360, GRID)
        self.alt = np.arange(min(85.0, alt0 + 40), max(-5.0, alt0 - 30), -GRID)
        AZ, AL = np.meshgrid(self.az, self.alt)
        A, Z = np.radians(AL), np.radians(AZ)
        self.d = np.stack([np.cos(A) * np.sin(Z), np.cos(A) * np.cos(Z), np.sin(A)], -1).astype(np.float32)
        self.placed = {}

    def render(self, i, cam, d):
        import cv2
        h, w = self.E[i].shape
        col, row, ok = ha.dir_to_pix(d, w, h, cam, self.s, 0.0)
        v = cv2.remap(self.E[i], col.astype(np.float32), row.astype(np.float32), cv2.INTER_LINEAR)
        return v, ok & (col > 8) & (col < w - 9) & (row > 8) & (row < h - 9)

    def place(self, i, cam):
        self.placed[i] = self.render(i, cam, self.d)

    def score(self, cams, stride=1):
        """overlap-weighted mean edge agreement of a group's photos with every placed photo, and the overlap"""
        d = self.d[::stride, ::stride]
        tot, wsum = 0.0, 0
        for i, c in cams.items():
            va, ma = self.render(i, c, d)
            for j, (vb, mb) in self.placed.items():
                m = ma & mb[::stride, ::stride]
                n = int(m.sum())
                if n * stride * stride < 1500 * 4:
                    continue
                x, y = va[m] - va[m].mean(), vb[::stride, ::stride][m] - vb[::stride, ::stride][m].mean()
                den = math.sqrt(float((x * x).sum() * (y * y).sum()))
                if den > 0:
                    tot += float((x * y).sum()) / den * n; wsum += n
        return (tot / wsum if wsum else -1.0), wsum * stride * stride


def _coarse(sky, group, cams_at, alt, st=2):
    """edge agreement at every bearing at once (0.5 deg steps): the group rendered at bearing 0, then shifted along the
    sky grid's columns, since a turn about the vertical is exactly a column shift on a bearing x altitude grid"""
    d = sky.d[::st, ::st]
    ncol = d.shape[1]
    placed = {j: (vb[::st, ::st], mb[::st, ::st]) for j, (vb, mb) in sky.placed.items() if j not in group}
    cover = {j: mb.any(0) for j, (_, mb) in placed.items()}
    parts = []
    for i, c in cams_at(0.0, alt).items():
        v, m = sky.render(i, c, d)
        cols, rows = np.flatnonzero(m.any(0)), np.flatnonzero(m.any(1))
        if len(cols):
            r0, r1 = rows[0], rows[-1] + 1
            parts.append((cols, v[r0:r1][:, cols], m[r0:r1][:, cols], r0, r1))
    out = []
    for k in range(ncol):
        tot, wsum = 0.0, 0
        for cols, v, m, r0, r1 in parts:
            idx = (cols + k) % ncol
            for j, (vb, mb) in placed.items():
                if not cover[j][idx].any():
                    continue
                mm = m & mb[r0:r1][:, idx]
                n = int(mm.sum())
                if n * st * st < 6000:
                    continue
                x, y = v[mm], vb[r0:r1][:, idx][mm]
                x, y = x - x.mean(), y - y.mean()
                den = math.sqrt(float((x * x).sum() * (y * y).sum()))
                if den > 0:
                    tot += float((x * y).sum()) / den * n; wsum += n
        if wsum * st * st > 6000:
            out.append((tot / wsum, k * GRID * st, alt))
    return out


def search_group(sky, group, ref, rel, alt0):
    """slide a rigid group (ref photo at (az, alt), roll 0; the rest by their relative rotations) over the sky"""
    def cams_at(az, alt):
        c0 = ha.basis(az, alt, 0.0)
        return {g: cam_of(mat(c0) @ rel[g]) for g in group}
    best = []
    for alt in np.arange(alt0 + ALT_RANGE[0], alt0 + ALT_RANGE[1] + 1e-9, 1.0):
        best += _coarse(sky, group, cams_at, alt)
    if not best:
        return None
    best.sort(reverse=True)
    peaks = []
    for s0, az0, al0 in best:                                    # three distinct peaks (3 deg apart)
        if all(abs(((az0 - p[1] + 180) % 360) - 180) > 3 for p in peaks):
            peaks.append((s0, az0, al0))
        if len(peaks) == 3:
            break
    top = []
    for s0, az0, al0 in peaks:                                   # refine each on the full grid
        for st, span in ((0.5, 2.0), (0.25, 0.75)):
            cand = [(sky.score(cams_at(az0 + da, al0 + dl))[0], az0 + da, al0 + dl)
                    for dl in np.arange(-span, span + 1e-9, st) for da in np.arange(-span, span + 1e-9, st)]
            s0, az0, al0 = max(cand)
        top.append((s0, az0 % 360, al0))
    s, az, alt = max(top)
    far = next(((s1, a1, l1) for s1, a1, l1 in best if abs(((a1 - az + 180) % 360) - 180) > 20), None)
    return s, az, alt, cams_at(az, alt), 0.0, far


def polish(sky, group, rel, az, alt, roll=0.0):
    """fine pattern search of a rigid group's bearing, altitude AND roll against every other placed photo: the edge
    search steps 0.25 deg with roll 0, which left a visible step in the roof (owner 12-19: "there is a jump in it")"""
    def cams_at(p):
        c0 = ha.basis(p[0], p[1], p[2])
        return {g: cam_of(mat(c0) @ rel[g]) for g in group}
    for i in group:
        sky.placed.pop(i, None)
    p = [az, alt, roll]
    best = sky.score(cams_at(p))[0]
    for st in (0.5, 0.25, 0.1, 0.05):
        moved = True
        while moved:
            moved = False
            for k in range(3):
                for sgn in (1, -1):
                    q = list(p)
                    q[k] += sgn * st * (2 if k == 2 else 1)          # roll in double steps
                    s = sky.score(cams_at(q))[0]
                    if s > best + 1e-4:
                        best, p, moved = s, q, True
    cams = cams_at(p)
    for i, c in cams.items():
        sky.place(i, c)
    return best, cams


def solve(d: Path, log=print) -> dict:
    import horizon_pano as hp
    paths = hp.photo_files(d)
    rels = [p.relative_to(d).as_posix() for p in paths]
    named = [hp.bearing_of(p.stem) for p in paths]
    alt0 = hp.photo_alt(d)
    n = len(paths)
    log(f"@@WL 5 features in {n} photos")
    feats = features(paths)
    pairs = []
    for a, b in itertools.combinations(range(n), 2):
        r = homography_pair(feats[a], feats[b])
        if r:
            pairs.append((a, b, *r))
    log(f"@@WL 30 {len(pairs)} overlapping pairs by homography")

    def main_group():
        gs = components(n, pairs)
        return max(gs, key=lambda g: (sum(named[i] is not None for i in g), len(g)))
    main = main_group()
    for u in [i for i in range(n) if i not in main]:             # rotation-only RANSAC for the photos left out
        for v in range(n):
            if v == u or any({u, v} == {p[0], p[1]} for p in pairs):
                continue
            if named[u] is not None and named[v] is not None and abs(((named[u] - named[v] + 180) % 360) - 180) > 70:
                continue
            r = rotation_pair(feats[u], feats[v])
            if r:
                pairs.append((u, v, *r) if u < v else (v, u, r[1], r[0]))
                log(f"   rotation link {rels[u]} - {rels[v]}: {len(r[0])} matches")
    log("@@WL 60 solving the main group")
    main = main_group()
    ref = next((i for i in main if named[i] is not None), main[0])
    init = chain_cams(set(main), ref, ha.basis(named[ref] or 0.0, alt0, 0.0), pairs, feats)
    cams, report = bundle(main, init, named, pairs, feats, alt0)
    # gauge by the MEDIAN named offset, not the mean: one wrong name (the owner's NE shot points east) turned the whole
    # ring 7 deg under the mean; a turn about the vertical changes no seam, altitude or roll
    offs = [((angles(cams[i])[0] - named[i] + 540) % 360) - 180 for i in main if named[i] is not None]
    if offs:
        turn = float(np.median(offs))
        cams = {i: ha.basis(angles(c)[0] - turn, *angles(c)[1:]) for i, c in cams.items()}
    how = {i: "overlaps" for i in main}
    sky = EdgeSky(paths, alt0)
    for i, c in cams.items():
        sky.place(i, c)
    rest = [g for g in components(n, pairs) if not set(g) & set(main)]
    log(f"@@WL 75 edge search for {len(rest)} unlinked group(s)")
    M0 = mat(ha.basis(0.0, 0.0, 0.0))
    rel = {tuple(g): {k: M0.T @ mat(c) for k, c in chain_cams(set(g), g[0], ha.basis(0.0, 0.0, 0.0), pairs, feats).items()}
           for g in rest}
    pos = {}

    def put(g, r):
        for i in g:
            sky.placed.pop(i, None)
        if r:
            pos[tuple(g)] = r
            for i, c in r[3].items():
                sky.place(i, c)
        else:
            pos.pop(tuple(g), None)
    todo = list(rest)
    while todo:                                                  # best group first, the others then see it
        found = [(r, g) for g in todo if (r := search_group(sky, g, g[0], rel[tuple(g)], alt0))]
        if not found:
            break
        r, g = max(found, key=lambda t: t[0][0])
        put(g, r)
        todo = [x for x in todo if x is not g]
    for _ in range(2):                                           # again, each with all the others in place: one
        for g in rest:                                           # group's best spot can depend on another's
            if tuple(g) in pos:
                put(g, None)
                put(g, search_group(sky, g, g[0], rel[tuple(g)], alt0))
    keep = []
    for g in sorted(rest, key=lambda g: -(pos.get(tuple(g)) or (-9.0,))[0]):
        r = pos.get(tuple(g))
        if not r:
            continue
        if r[0] >= EDGE_MIN:
            keep.append(g)
            continue
        # a weak group: polish its spot and its best spot >20 deg away; keep it only when it wins clearly
        s1, gc1 = polish(sky, g, rel[tuple(g)], r[1], r[2])
        s2 = polish(sky, g, rel[tuple(g)], r[5][1], r[5][2])[0] if r[5] else -1.0
        log(f"   weak group {', '.join(rels[i] for i in g)}: polished {s1:.2f}, best other spot {s2:.2f}")
        if s1 >= EDGE_WEAK and s1 - s2 >= EDGE_MARGIN:
            a_, e_, ro_ = angles(gc1[g[0]])
            put(g, (s1, a_, e_, gc1, ro_, r[5]))
            keep.append(g)
        else:
            put(g, None)
    for _ in range(2):                                           # polish each kept group with the others in place
        for g in keep:
            r = pos[tuple(g)]
            s, gc = polish(sky, g, rel[tuple(g)], r[1], r[2], r[4] if len(r) > 4 else 0.0)
            a_, e_, ro_ = angles(gc[g[0]])
            pos[tuple(g)] = (s, a_, e_, gc, ro_, r[5])
    for g in rest:
        r = pos.get(tuple(g))
        if r and g in keep:
            for i, c in r[3].items():
                cams[i] = c; how[i] = f"edges {r[0]:.2f}"
            log(f"   placed {', '.join(rels[i] for i in g)} by edges (agreement {r[0]:.2f})")
        else:
            if r:
                log(f"   not placed {', '.join(rels[i] for i in g)}: best edge agreement {r[0]:.2f} at bearing {r[1]:.1f}")
            put(g, None)
    # base lean from the photos placed by overlaps, for named photos nothing could place
    pl = [i for i in main if named[i] is not None]
    lean = None
    if len(pl) >= 3:
        az = np.radians([angles(cams[i])[0] for i in pl])
        M = np.stack([np.ones_like(az), np.cos(az), np.sin(az)], 1)
        lean = [np.linalg.lstsq(M, np.array([angles(cams[i])[k] for i in pl]), rcond=None)[0] for k in (1, 2)]
    out = {}
    for i in range(n):
        if i in cams:
            az, alt, roll = angles(cams[i])
        elif named[i] is not None:
            a = math.radians(named[i]); row = np.array([1, math.cos(a), math.sin(a)])
            az, alt, roll = named[i], (float(row @ lean[0]) if lean else alt0), (float(row @ lean[1]) if lean else 0.0)
            how[i] = "name"
        else:
            log(f"   left out {rels[i]}: shares nothing with the others")
            continue
        out[rels[i]] = {"az": round(az, 3), "alt": round(alt, 3), "roll": round(roll, 3), "how": how[i],
                        "name_az": named[i]}
    for q in report:
        q["a"], q["b"] = rels[q["a"]], rels[q["b"]]
    return {"lens_w": LENS_W, "photos": out, "pairs": report, "files": hp.photo_signature(paths, d),
            "how": "tools/horizon_place.py: overlaps (SIFT homography + rotation RANSAC, least squares), then edge "
                   "agreement for feature-less groups (owner 12-18)"}


def main() -> int:
    d = Path(sys.argv[1])
    out = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else d / "placement.json"
    rec = solve(d)
    out.write_text(json.dumps(rec, indent=1), encoding="utf-8", newline="\n")
    for q in rec["pairs"]:
        print(f"  {q['a']:>18} - {q['b']:<18} {q['matches']:5d} matches | seam error median {q['median_deg']:.2f} deg, 90% {q['p90_deg']:.2f}")
    for k, v in sorted(rec["photos"].items(), key=lambda kv: kv[1]["az"]):
        off = "" if v["name_az"] is None else f" (name {v['name_az']:g}, off {((v['az'] - v['name_az'] + 540) % 360) - 180:+.1f})"
        print(f"  {k:>18}: bearing {v['az']:7.2f}{off}  altitude {v['alt']:5.2f}  roll {v['roll']:+.2f}  [{v['how']}]")
    print("@@WL 100 placement.json written", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
