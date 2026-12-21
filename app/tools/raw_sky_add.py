#!/usr/bin/env python3
"""The raw sky's second and third step: level the glow of all subs together, then add their light (see raw_sky.py).

Numbers kept here:
  level.npz        per sub: weight, zero, a quadratic of glow per channel; and the sky's own broad light, per filter, on 6.9'
                   cells (what the subs agree on)
  sum/<filter>/    per section: mean (float16, 512 x 512 x 3) and weight (float16, 512 x 512). Weight is 1 / variance of one
                   pixel, in units where a white star of magnitude 15 is 1 per 7.3" pixel
"""
from __future__ import annotations

import json
import math
import os
import pickle
import sys
import threading
import time
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

import healpix_tiles as HP
import raw_sky as R

OUT = R.OUT
LEVEL = OUT / "level.npz"
HELD = R.ROOT / "data" / "raw_sky_held_out.json"   # subs kept out of the sky by hand, path -> why (they stay on disk; tracked)
SUM = OUT / "sum"
T, K = 512, 7
NS = 512                                       # the glow's cells: 12 * 512^2 of 6.9'
GROUP = 12                                     # subs compared with each other for satellites
LIT = 0.25                                      # M 8's own light reaches 0.17 by `lit`, a lit cloud starts about here
DARK_MOST = 0.0                                 # % of a frame behind a tree, wall or post (sub_obstructions.json) past which it is out
                                                # of the sky; owner 12-20: "remove those tree frames altogether. They are a small price"
OFF, SURE = {"IRCUT": 0.04, "LP": 0.08}, 0.10                         # a sub this far from the others is believed a third; subs believed this much make a cell half known
WITNESS = 6                                    # the subs of one pointing in one night count as this many at most
TURNS, CG = 6, 600
HOLD = (10.0, 200.0, 200.0)                       # how firmly brightness, red and blue are held to a sub's own dark parts
BLUR_OK = 12.5                                 # arcsec, the width `detect` measures (a sharp sub: 8)
# How firmly a sub's OWN glow fit (its dark parts) is held to flat: per term (offset, slope u, slope v, u^2, uv, v^2), times
# the number of cells. Against the terms' own spread over the frame (u in +-0.56, v in +-1) the 2026-12-14 values kept 84-94%
# of a slope but only 3-26% of a curve, so at a pointing no other overlaps (NGC 7793, NGC 288, NGC 300 low in the south) the
# night's curved glow stayed in as "sky light": the hazy frames of owner 12-14 "the frames should not look all hazy".
# Measured 22:00 with experiments/raw_sky_trials/level_trial.py (the kept broad light within 1 degree, live -> this):
# NGC 7793 0.162 -> 0.055, NGC 300 0.267 -> 0.080, NGC 288 0.082 -> 0.021; the nebulae's structure (p99-p10 of cells)
# M 42 -0%, M 31 -1%, NGC 7000 +1%/-2%, M 17 -1..-4%, M 8 -5% (its drop is mostly a glow pedestal: +0.07 at p10, +0.13 at
# p99), the Sagittarius star cloud's LP cells -12%. 0,.01,.01,.06,.06,.06 kept the nebulae closer (M 8 -3%, Sgr LP -7%) but
# left NGC 7793 at 0.111, still hazy.
OWN_RIDGE = tuple(float(x) for x in os.environ.get("RAW_OWN_RIDGE", "0,0.005,0.005,0.02,0.02,0.02").split(","))


# -- geometry -----------------------------------------------------------------------------------------------------------
def pix2tan(co: np.ndarray, x, y):
    """Binned pixel -> tangent plane (degrees): the cubic inverted from its straight part."""
    A = np.linalg.inv(co[1:3].T)
    P = np.stack([x, y], -1) - co[0]
    t = P @ A.T
    for _ in range(4):
        bend = R.poly(t[..., 0], t[..., 1])[..., 3:] @ co[3:]
        t = (P - bend) @ A.T
    return t[..., 0], t[..., 1]


def tan2sky(xi, et, ra0, dec0):
    xi, et, r0, d0 = np.radians(xi), np.radians(et), math.radians(ra0), math.radians(dec0)
    b = math.cos(d0) - et * math.sin(d0)
    ra = r0 + np.arctan2(xi, b)
    return np.mod(ra, 2 * np.pi), np.arctan2((math.sin(d0) + et * math.cos(d0)) * np.cos(ra - r0), b)


def cell_grid():
    gx, gy = np.meshgrid((np.arange(R.CELLX) + .5) * 60 - .5, (np.arange(R.CELLY) + .5) * 60 - .5)
    return gx, gy


def glow_basis(x, y):
    """x, y in binned pixels -> the six terms of a quadratic over the frame."""
    u, v = (x - (R.W2 - 1) / 2) / (R.H2 / 2), (y - (R.H2 - 1) / 2) / (R.H2 / 2)
    return np.stack([np.ones_like(u), u, v, u * u - 0.1, u * v, v * v - 0.33], -1).astype(np.float32)


# -- which subs, and how much each knows -----------------------------------------------------------------------------------
def lit(rec: dict) -> dict:
    """How far most of a frame stands off a smooth glow: a nebula takes some cells of it, a lit cloud or tree takes most."""
    paths = [p for p, r in rec.items() if r["exp"] > 0]
    if not paths:
        return {}
    gx, gy = cell_grid()
    B = glow_basis(gx.ravel(), gy.ravel()).astype(np.float64)
    S = np.stack([(rec[p]["cells"] / 10 ** rec[p]["zp"]).reshape(-1, 3).mean(1) for p in paths]).astype(np.float64)
    S = np.where(np.isfinite(S), S, 0)
    w = np.ones_like(S)
    for _ in range(6):
        M = np.einsum("ca,sc,cb->sab", B, w, B, optimize=True) + 1e-5 * np.eye(6)
        e = S - np.linalg.solve(M, np.einsum("ca,sc->sa", B, w * S)[..., None])[..., 0] @ B.T
        s = 1.4826 * np.median(np.abs(e), 1, keepdims=True) + 1e-4
        w = 1 / np.maximum(1, np.abs(e) / (2 * s))
    return dict(zip(paths, s[:, 0].tolist()))


def usable(rec: dict) -> tuple[dict, dict]:
    good, why = {}, defaultdict(int)
    held = json.loads(HELD.read_text(encoding="utf-8")) if HELD.exists() else {}
    if held:
        why["held out by hand (data/raw_sky_held_out.json)"] = sum(p in held for p in rec)
        rec = {p: r for p, r in rec.items() if p not in held}
    best, uneven = {}, lit(rec)
    for f in ("IRCUT", "LP"):
        z = [r["zp"][1] - math.log10(r["exp"]) for r in rec.values() if r["filter"] == f and r["exp"] > 0]
        best[f] = np.percentile(z, 95) if z else 0
    for p, r in rec.items():
        if r["filter"] not in best or r["exp"] <= 0:
            why["no filter name"] += 1
        elif r["zp"][1] - math.log10(r["exp"]) < best[r["filter"]] - 0.6:
            why["clouds took over 75%"] += 1
        elif r["scatter"][1] > 0.11 or r["rms"] > 3 or r["n"] < 40:
            why["uneven or badly placed"] += 1
        elif uneven.get(p, 0) > LIT:
            why["lit cloud or tree over most of it"] += 1
        elif r.get("dark_cover", 0) > DARK_MOST:     # owner 12-20: dark branches against a lit sky, which `lit` cannot see
            why["dark tree, wall or post over most of it"] += 1
        elif r["fwhm"] > BLUR_OK:
            why["blurred"] += 1
        else:
            good[p] = r
    return good, dict(why)


# Owner 2026-12-17: "I still think the dome can be improved because there are spots that should have way more stars."
# A sub left out of the sky for its sky (clouds took most of its light, a lit cloud or tree over most of it, uneven
# clearness) still holds stars where it was clear: the per-pixel clearness map already weighs a cloud or a tree to
# nothing there (owner 11-28 "never discard for clouds"). 1,349 such subs place well (rms <= 3", >= 40 Gaia stars, not
# blurred, not held by hand); NGC 7331's album photo shows 55 % of Gaia's stars from them, the dome 18 % without them.
# They give their stars only: they are poured on their own (sum/<filter>_stars, each sub's own sky cells taken off) and
# raw_sky_draw takes from them only what is finer than a star (STAR_FINE); the sky's broad light stays the usable subs'.
STARS = "_stars"


def harvest(rec: dict, good: dict) -> dict:
    """The subs that give their stars only: out of the sky for their sky, never for where they lie or how sharp."""
    held = json.loads(HELD.read_text(encoding="utf-8")) if HELD.exists() else {}
    return {p: r for p, r in rec.items() if p not in good and p not in held and r["filter"] in ("IRCUT", "LP")
            and r["exp"] > 0 and r["rms"] <= 3 and r["n"] >= 40 and r["fwhm"] <= BLUR_OK
            and r.get("dark_cover", 0) <= DARK_MOST}             # a tree frame gives no stars either (owner 12-20)


def own_sky(rec: dict) -> dict:
    """level.npz's layout for subs that are not leveled: no glow surface, the sub's own sky cells as what is taken off."""
    paths = sorted(rec)
    return {"paths": np.array(paths), "w": np.array([weight(rec[p]) for p in paths], np.float32),
            "coef": np.zeros((len(paths), 6, 3), np.float32),
            "extra": np.stack([np.asarray(rec[p]["cells"], np.float32) / 10 ** np.asarray(rec[p]["zp"], np.float32) for p in paths])
            if paths else np.zeros((0, R.CELLY, R.CELLX, 3), np.float32)}


# Owner 12-20 "V seams" / "make sure it is done in a way that makes the dome blend better": a frame comes in over EDGE_PX
# binned px from its border. 24 (~3') switched a frame's own look (its field-turn stretch, its noise) on almost at once,
# and two such borders meeting at an angle drew a V. EDGE_SMOOTH eases the ramp (smoothstep) instead of a straight line.
# experiments/dome_crisp/pour_variants.py measures wider ramps before this default changes.
EDGE_PX, EDGE_SMOOTH = 24, False
SMEAR_POWER = 0.5    # weight x (v0 / (v0 + (theta r)^2 / 12)) ** this: a star drawn into an arc keeps the same light at a
                     # lower peak, and the peak is what the (8.2 / fwhm)^2 term of weight() already counts (0.5 = by peak)


def weight(r: dict) -> float:
    s = r["noise"] / 10 ** r["zp"]                             # one raw pixel's noise, in sky units
    return float(1 / np.mean(s ** 2) * (8.2 / max(r["fwhm"], 7.5)) ** 2)


# -- level ----------------------------------------------------------------------------------------------------------------
def anchor(cells: np.ndarray, D: np.ndarray, den: np.ndarray) -> np.ndarray:
    """What the subs cannot tell: overlaps fix the differences between places, never a slope across the whole sky, and
    small errors add up along a chain of fields to a green or a red side. The dark sky between the stars is taken as the
    same neutral dark everywhere: its level (a low percentile within ~5 degrees, per channel) goes to zero, and a green cast
    wider than that, which no sky has, goes too. Anything smaller than about five degrees is left as it was measured."""
    f, r = np.divmod(cells, NS * NS)
    ty, tx = np.divmod(r, NS)
    n5 = 32
    big, inv = np.unique((f * n5 + ty // 16) * n5 + tx // 16, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    cut = np.split(order, np.flatnonzero(np.diff(inv[order])) + 1)
    low = np.array([np.percentile(D[c], 20, axis=0) for c in cut])
    n = np.minimum([den[c].sum() / (den.mean() + 1e-9) for c in cut], 256.0)
    ra, dec = HP.xyf2ang((big % n5 + .5) / n5, (big // n5 % n5 + .5) / n5, big // (n5 * n5))
    v = HP.vec(ra, dec)
    ang = np.degrees(np.arccos(np.clip(v @ v.T, -1, 1)))
    w = np.exp(-ang ** 2 / (2 * 4.0 ** 2)) * n

    def wpct(x, q):
        o = np.argsort(x)
        c = np.cumsum(w[:, o], 1)
        return x[o][np.argmax(c >= q * c[:, -1:], 1)]
    base = np.stack([wpct(low[:, ch], 0.35) for ch in range(3)], -1)
    rest = low - base
    g = wpct(rest[:, 1] - rest[:, [0, 2]].mean(1), 0.5)
    base += g[:, None] * np.array([-1 / 3, 2 / 3, -1 / 3])
    w2 = np.exp(-ang ** 2 / (2 * 2.5 ** 2)) * n                # smooth, so that a frame's surface can follow it
    base = (w2 @ base) / w2.sum(1, keepdims=True)
    # at the fine cells: between the big ones
    x, y, _ = (tx + .5) / 16 - .5, (ty + .5) / 16 - .5, None
    at = {int(b): i for i, b in enumerate(big)}
    out, tot = np.zeros((len(cells), 3)), np.zeros(len(cells))
    for dy in (0, 1):
        for dx in (0, 1):
            X, Y = np.floor(x).astype(int) + dx, np.floor(y).astype(int) + dy
            k = np.array([at.get(int(q), -1) if 0 <= a < n5 and 0 <= b < n5 else -1 for q, a, b in zip((f * n5 + Y) * n5 + X, X, Y)])
            ww = (1 - np.abs(x - X)) * (1 - np.abs(y - Y)) * (k >= 0)
            out += ww[:, None] * base[k]
            tot += ww
    return (out / np.maximum(tot, 1e-9)[:, None]).astype(np.float32)


def solve(S, ok, w, inv, ncell, B, known, keep, flt, trust=None, turns=None, calm=None):
    """Every sub's own glow (six numbers per channel) so that all subs agree about the sky wherever they overlap, solved for
    all of them together. Going round sub by sub never settles: a field of a thousand subs outvotes the thin mosaic about it
    and creeps (M 17 stood above its surroundings, 2026-12-14).

    Each sub also has a faint say of its own: the dark parts of its frame are dark sky. That holds the places no overlap
    ties down, and keeps small errors from adding up along a chain of fields."""
    torch, dev, _ = _dev()
    t = lambda a, d=torch.float32: torch.as_tensor(a, dtype=d, device=dev)                       # noqa: E731
    S, ok, w, inv, B, keep = t(S), t(ok), t(w), t(inv.ravel(), torch.int64), t(B), t(keep, torch.bool)
    trust = ok if trust is None else ok * t(trust)                         # how far each cell of each sub can be believed
    turns = turns or TURNS
    n, m = ok.shape
    # solved as brightness, red over it and blue over it: the Milky Way changes in brightness from field to field, hardly in
    # color, and the glow of a low sky is colored. So color is held to the sub's own dark parts more firmly.
    mix = t([[1 / 3, 2 / 3, -1 / 3], [1 / 3, -1 / 3, -1 / 3], [1 / 3, -1 / 3, 2 / 3]])
    unmix = torch.linalg.inv(mix)
    own = m * t([.01, .03, .03, .3, .3, .3])[:, None] * t(HOLD)
    size = lambda e: 1.4826 * e.abs().masked_fill(ok[..., None] == 0, torch.nan).nanmedian(1, keepdim=True).values.nan_to_num(1.0) + 1e-4      # noqa: E731

    def fit(y, h, add):                                        # each sub alone
        A = torch.einsum("ca,scd,cb->sdab", B, h, B) + torch.diag(add) + 1e-5 * torch.eye(6, device=dev)
        return torch.linalg.solve(A, torch.einsum("ca,scd,scd->sda", B, h, y)[..., None])[..., 0].transpose(1, 2)
    # the surface under each sub: what stands above it (a nebula, a star cloud) does not pull it up
    h = ok[..., None].expand(-1, -1, 3).clone()
    for _ in range(8):
        g0 = fit(S, h, m * t(list(OWN_RIDGE)))
        e = S - B @ g0
        s = size(e)
        h = ok[..., None] * torch.where(e > 0, 1 / (e / s).square().clamp(min=1), 1 / (e.abs() / (3 * s)).clamp(min=1))
    g0 = torch.where(keep[:, None, None], t(known), g0)
    Y, d = (S - B @ g0) @ mix, torch.zeros_like(g0)
    W = (w * torch.where(keep, 5.0, 1.0))[:, None, None]       # the sky as it stands does not move
    free = (~keep)[:, None, None].float()
    h = trust[..., None].expand(-1, -1, 3).clone()

    def sky(v, hw, den):                                       # the cells' weighted mean of v
        return torch.zeros((ncell, 3), device=dev).index_add_(0, inv, (hw * v).reshape(-1, 3)) / den
    for turn in range(turns):
        hw = h * W
        den = torch.zeros((ncell, 3), device=dev).index_add_(0, inv, hw.reshape(-1, 3)) + 1e-9
        P = torch.linalg.inv(torch.einsum("ca,scd,cb->sdab", B, hw, B) + (W[..., None] * torch.diag_embed(own.T)) + 1e-7 * torch.eye(6, device=dev))
        prec = lambda r: torch.einsum("sdab,sbd->sad", P, r) * free                              # noqa: E731

        def A(g):
            v = B @ g
            return (torch.einsum("ca,scd->sad", B, hw * (v - sky(v, hw, den)[inv].view(n, m, 3))) + W * own * g) * free
        r = torch.einsum("ca,scd->sad", B, hw * (Y - sky(Y, hw, den)[inv].view(n, m, 3))) * free - A(d)
        z = prec(r)
        q, rz = z.clone(), (r * z).sum((0, 1))
        first = rz.clone().clamp(min=1e-20)
        for it in range(CG):
            Aq = A(q)
            al = rz / (q * Aq).sum((0, 1)).clamp(min=1e-20)
            d, r = d + al * q, r - al * Aq
            z = prec(r)
            rz, was = (r * z).sum((0, 1)), rz
            if float((rz / first).max()) < 1e-8:
                break
            q = z + rz / was.clamp(min=1e-20) * q
        D = sky(Y - B @ d, hw, den)
        e = Y - B @ d - D[inv].view(n, m, 3)
        s = size(e)
        h = trust[..., None] * torch.where(e > 0, 1 / (e / (4 * s)).square().clamp(min=1), 1 / (e.abs() / (3 * s)).clamp(min=1))
        h = h / (1 + (1.3 * (D @ unmix).clamp(min=0).amax(1)[inv].view(n, m, 1)).square())                         # 4% of a bright nebula is more than the sky
        R.wl(50 * (turn + 1) / TURNS + 50 * (flt == "LP"), f"{flt}: leveling {turn + 1}/{turns}, {it + 1} steps, left {float((rz / first).max()) ** .5:.1e}")
    # what each sub says against all the others, cell by cell (its own share taken out; nan where it is alone)
    share = (h * W).mean(2) / den.mean(1)[inv].view(n, m)
    d, D, e = d @ unmix, D @ unmix, e @ unmix
    off = (e / (1 - share).clamp(min=.05)[..., None]).abs().mean(2)
    # a nebula is steep: a cell's median there turns on how the frame happens to lie over it. That is not cloud.
    v = D.mean(1)[inv].view(n, 1, R.CELLY, R.CELLX)
    steep = (torch.nn.functional.max_pool2d(v, 3, 1, 1) + torch.nn.functional.max_pool2d(-v, 3, 1, 1)).view(n, m)
    off = (off / (1 + v.view(n, m).clamp(min=0) + 8 * (steep - .1).clamp(min=0) * (1 if calm is None else t(calm)[:, None] ** 2))).masked_fill((ok == 0) | (share > .8), torch.nan)
    return (g0 + d).cpu().numpy(), D.cpu().numpy(), den.mean(1).double().cpu().numpy(), off.cpu().numpy()


def beyond(cells: np.ndarray, D: np.ndarray, sure: np.ndarray) -> np.ndarray:
    """What the known sky about a cell says of it, fading into dark sky far from any."""
    from scipy.spatial import cKDTree
    f, ty, tx = cells // (NS * NS), (cells // NS) % NS, cells % NS
    v = HP.vec(*HP.xyf2ang((tx + .5) / NS, (ty + .5) / NS, f))
    known, want, out = np.flatnonzero(sure > .3), np.flatnonzero(sure < .97), np.zeros_like(D)
    if not len(known) or not len(want):
        return out
    dist, at = cKDTree(v[known]).query(v[want], k=min(400, len(known)), distance_upper_bound=math.radians(4), workers=2)
    ok = np.isfinite(dist)
    w = np.where(ok, np.exp(-np.degrees(np.where(ok, dist, 0)) / .35) * (sure / (1 + (8 * D.max(1).clip(0)) ** 2))[known][np.minimum(at, len(known) - 1)], 0)
    out[want] = np.einsum("ij,ijc->ic", w, D[known][np.minimum(at, len(known) - 1)]) / (w.sum(1) + .02)[:, None]
    return out


def believe(off: np.ndarray, shape: tuple, limit: float) -> np.ndarray:
    """How far a sub's glow can be believed, cell by cell: a clear one agrees with the others within a few hundredths, one
    with lit cloud in it is out by ten times that, and only where the cloud is."""
    ny, nx = shape
    if not len(off):                    # every sub of this filter already in the sky (12-17: a night of IRCUT only, LP had none)
        return np.empty((0, off.shape[1] if off.ndim > 1 else ny * nx), np.float32)
    v = off.reshape(len(off), ny, nx)
    m = np.isfinite(v).astype(np.float32)
    v = np.where(m > 0, v, 0) ** 2
    out = np.empty_like(v)
    for i in range(len(v)):
        a, b = cv2.blur(v[i].astype(np.float32), (5, 5)), cv2.blur(m[i], (5, 5))
        all_ = np.median(off[i][np.isfinite(off[i])]) * 1.5 if m[i].mean() > .1 else limit       # alone: as the rest of the frame
        out[i] = np.where(b > .2, np.sqrt(a / np.maximum(b, .2)), all_)
    return (1 / (1 + (out / limit) ** 2) ** 1.5).reshape(len(off), -1).astype(np.float32)


def cmd_level(a) -> int:
    t0 = time.time()
    rec, why = usable(R.records())
    # A sub already in the sky keeps its numbers: the light was added with them. A new night is leveled against it.
    conn = R.db()
    added = {p for p, in conn.execute("select path from added")} if conn.execute("select name from sqlite_master where name='added'").fetchone() else set()
    if getattr(a, "full", False) and added:
        print("--full: the sky is built anew, `add` starts from nothing", flush=True)
        import shutil
        shutil.rmtree(SUM, ignore_errors=True)
        conn.execute("delete from added")
        conn.commit()
        added = set()
    old = {}
    if added and LEVEL.exists():
        z = np.load(LEVEL, allow_pickle=True)
        old = {p: (c, w, x.reshape(-1, 3).astype(np.float32), q.astype(np.float32))
               for p, c, w, x, q in zip(z["paths"].tolist(), z["coef"], z["w"], z["extra"], z["q"]) if p in added}
    paths = sorted(set(rec) | (set(old) & set(R.records())))
    rec = {**{p: r for p, r in R.records().items() if p in old}, **rec}
    print(f"{len(paths)} subs to use, {len(old)} of them in the sky already; left out: {why}", flush=True)
    gx, gy = cell_grid()
    Bq = glow_basis(gx.ravel(), gy.ravel())                    # cells x 6
    n, m = len(paths), Bq.shape[0]
    S, at, ok = np.zeros((n, m, 3), np.float32), np.zeros((n, m), np.int32), np.zeros((n, m), bool)
    w = np.zeros(n, np.float32)
    for i, p in enumerate(paths):
        r = rec[p]
        xi, et = pix2tan(r["co"], gx, gy)
        ra, dec = tan2sky(xi, et, r["ra0"], r["dec0"])
        f, tx, ty, _, _ = HP.tile_of(ra.ravel(), dec.ravel(), 9)
        at[i] = (f * NS + ty) * NS + tx
        tr = clear_map(r, R.CELLX, R.CELLY)
        S[i] = (r["cells"] / 10 ** r["zp"]).reshape(-1, 3).astype(np.float32)
        ok[i] = tr.ravel() > 0.75
        w[i] = old[p][1] if p in old else weight(r)
    print(f"placed, {time.time() - t0:.0f} s", flush=True)
    filt = np.array([rec[p]["filter"] for p in paths])
    out = {"paths": np.array(paths), "w": w, "filter": filt, "coef": np.zeros((n, 6, 3), np.float32),
           "extra": np.zeros((n, *gx.shape, 3), np.float16), "q": np.zeros((n, m), np.float16)}
    group = np.unique([f"{p.split('/')[0]}|{rec[p]['time'][:10]}|{rec[p]['ra0'] * math.cos(math.radians(rec[p]['dec0'])):.0f}|{rec[p]['dec0']:.0f}" for p in paths],
                      return_inverse=True)[1]
    for flt in ("IRCUT", "LP"):
        k = np.flatnonzero(filt == flt)
        if not len(k):
            continue
        cells, inv = np.unique(at[k], return_inverse=True)
        inv = inv.reshape(len(k), m)
        Sk, okk = S[k], ok[k]
        # hundreds of subs of one pointing share whatever is wrong with that night: they are a few witnesses, not hundreds
        many = np.bincount(group[k], w[k])[group[k]]
        wk = w[k] * np.minimum(1, WITNESS * np.median(w[k]) / many)
        keep = np.array([paths[i] in old for i in k])
        known = np.stack([old[paths[i]][0] if i_ else np.zeros((6, 3), np.float32) for i, i_ in zip(k, keep)])
        # uneven star brightness gives a cloud away even when every sub of that minute shows the same one (M 22, 2026-08-24)
        uneven = np.array([float(np.ravel(rec[paths[i]]["scatter"])[0]) for i in k], np.float32)
        calm = 1 / (1 + (np.maximum(uneven - .05, 0) / .03) ** 2) ** 1.5
        q = np.stack([old[paths[i]][3] if i_ else np.full(m, c, np.float32) for i, i_, c in zip(k, keep, calm)])
        for i in np.flatnonzero(keep):                         # what is in the sky already, as it was put there
            Sk[i] -= old[paths[k[i]]][2]
        for turn in range(4):
            coef, D, den, off = solve(Sk, okk, wk / wk.max(), inv, len(cells), Bq, known, keep, flt, q, 6 if turn in (0, 3) else 3, calm)
            if turn < 3:
                q[~keep] = believe(off[~keep], gx.shape, OFF[flt]) * calm[~keep, None]
        if not keep.any():
            low = anchor(cells, D, den)
            coef += np.einsum("ac,scd->sad", np.linalg.pinv(Bq), low[inv], optimize=True).astype(np.float32)
            D = D - low
        # where only cloudy subs reach, nobody knows the glow: the dark sky stands there until a clear night
        # judged by how clear they were, not by how many: eighty subs under one cloud know no more than one of them
        say = (okk * q * wk[:, None]).ravel()
        mean = lambda x, w_: np.bincount(inv.ravel(), w_ * x.ravel(), len(cells)) / (np.bincount(inv.ravel(), w_, len(cells)) + 1e-12)   # noqa: E731
        sure = 1 / (1 + (SURE / (mean(q, say) + 1e-6)) ** 4)
        sure *= 1 / (1 + (2 * SURE / (mean(np.repeat(calm[:, None], m, 1), (okk * wk[:, None]).ravel()) + 1e-6)) ** 4)
        D = (D * sure[:, None] + beyond(cells, D, sure) * (1 - sure[:, None])).astype(np.float32)
        # every sub is bent onto the common sky: what is left of its own glow, smooth over two cells
        left = np.where(okk[..., None], Sk - np.einsum("ca,sab->scb", Bq, coef, optimize=True) - D[inv], 0).reshape(-1, *gx.shape, 3).astype(np.float32)
        have = okk.reshape(-1, *gx.shape).astype(np.float32)
        extra = np.zeros_like(left)
        for i in np.flatnonzero(~keep):
            v = np.stack([cv2.medianBlur(left[i, ..., ch], 3) for ch in range(3)], -1)
            n_ = cv2.GaussianBlur(have[i], (0, 0), 1.0)
            extra[i] = cv2.GaussianBlur(v * have[i][..., None], (0, 0), 1.0) / np.maximum(n_, .3)[..., None]
        for i in np.flatnonzero(keep):
            extra[i] = old[paths[k[i]]][2].reshape(*gx.shape, 3)
        out["extra"][k], out["q"][k] = extra, q
        if keep.any():
            Sk[keep] += extra[keep].reshape(-1, m, 3)
        Sk = Sk - extra.reshape(-1, m, 3)
        # how well two subs agree where they overlap, after leveling
        e = np.where(okk[..., None], Sk - np.einsum("ca,sab->scb", Bq, coef, optimize=True) - D[inv], np.nan)
        print(f"{flt}: {len(k)} subs, {len(cells)} cells of sky; a sub's glow {np.median(coef[:, 0], 0).round(3)}, "
              f"left between subs {np.nanpercentile(np.abs(e), [50, 90, 98]).round(4)}, {time.time() - t0:.0f} s", flush=True)
        out["coef"][k] = coef
        out[f"cells_{flt}"], out[f"light_{flt}"], out[f"depth_{flt}"] = cells, D, den.astype(np.float32)
    np.savez(LEVEL, **out)
    print(f"leveled in {time.time() - t0:.0f} s")
    return 0


def clear_map(r: dict, nx: int, ny: int) -> np.ndarray:
    """The frame's clearness against its own typical one, smooth (1 = typical, 0.5 = half the light arrives)."""
    m, n = r["map"].copy(), r["map_n"]
    bad = ~np.isfinite(m)
    # no stars where there should be some: something stands in front (only when the rest of the frame has plenty)
    m[bad] = 1.0
    m = np.where(n >= 3, (m * n + 2) / (n + 2), m)             # few stars: lean on 1
    q = cv2.resize(m.astype(np.float32), (nx, ny), interpolation=cv2.INTER_LINEAR)
    q = np.clip(q, 0.3, 1.2)
    dk = r.get("dark")
    if dk is not None:   # owner 12-20: where a tree, wall or post stands in front (sub_obstructions.json) the frame gives nothing
        # down to the floor, not to zero: _pour divides the light by this map and its weight is already 0 at 0.3
        # ((0.3 - 0.5) / 0.25 clamps to 0); a zero here made 0/0 = NaN, and NaN x 0 spread through the running mean
        # (the 12-20 17:47 refill blacked out 22 sections around Heart and Soul)
        d = cv2.resize(dk.astype(np.float32), (nx, ny), interpolation=cv2.INTER_AREA)
        q = q * (1 - d) + 0.3 * d
    return q


# -- add ------------------------------------------------------------------------------------------------------------------
class Sections:
    """The sums, the most recent ones in memory. A checkpoint is all or nothing: the new files are written beside the old,
    the subs are marked as added, then the files change places."""

    def __init__(self, conn, keep: int = 700, table: str = "added"):
        self.c, self.keep, self.m, self.dirty, self.lock = conn, keep, OrderedDict(), set(), threading.Lock()
        self.table = table
        self.c.execute(f"create table if not exists {table}(path text primary key, night text)")
        self.c.execute("create table if not exists state(k text primary key, v text)")
        self.finish()

    @staticmethod
    def file(flt, key):
        f, tx, ty = key
        return SUM / flt / f"F{f}" / f"{tx}_{ty}.npz"

    def finish(self):
        """After a stop in the middle: take the checkpoint whole, or not at all."""
        pend = self.c.execute("select v from state where k='pending'").fetchone()
        if SUM.exists():
            for p in SUM.rglob("*.new"):
                if pend and pend[0] == "1":
                    os.replace(p, p.with_suffix(""))
                else:
                    p.unlink()
        self.c.execute("insert or replace into state values('pending','0')")
        self.c.commit()

    def get(self, flt, key):
        k = (flt, key)
        with self.lock:
            if k in self.m:
                self.m.move_to_end(k)
                return self.m[k]
        p = self.file(flt, key)
        if p.exists():
            z = np.load(p)
            e = [z["m"].astype(np.float32), z["w"].astype(np.float32)]
        else:
            e = [np.zeros((T, T, 3), np.float32), np.zeros((T, T), np.float32)]
        with self.lock:
            return self.m.setdefault(k, e)

    def checkpoint(self, subs: list, ex):
        def out(k):
            p = self.file(*k)
            p.parent.mkdir(parents=True, exist_ok=True)
            m, w = self.m[k]
            with open(str(p) + ".new", "wb") as f:
                np.savez(f, m=m.astype(np.float16), w=w.astype(np.float16))
            return p
        files = list(ex.map(out, sorted(self.dirty)))
        self.c.executemany(f"insert or replace into {self.table} values(?,?)", subs)
        self.c.execute("insert or replace into state values('pending','1')")
        self.c.commit()
        for p in files:
            os.replace(str(p) + ".new", p)
        self.c.execute("insert or replace into state values('pending','0')")
        self.c.commit()
        self.dirty.clear()
        while len(self.m) > self.keep:
            self.m.popitem(last=False)


_PIX: OrderedDict = OrderedDict()
_PL = threading.Lock()


def coarse(key):
    """A section's sky positions every 16 pixels (and its far edge)."""
    with _PL:
        if key in _PIX:
            return _PIX[key]
    f, tx, ty = key
    i = np.arange(0, T + 1, 16) / T
    X, Y = np.meshgrid((tx + i) / 2 ** K, (ty + i) / 2 ** K)
    v = np.degrees(HP.xyf2ang(X, Y, f))
    with _PL:
        _PIX[key] = v
        while len(_PIX) > 4000:
            _PIX.popitem(last=False)
    return v


_up = None


def fine(a: np.ndarray) -> np.ndarray:
    """33 x 33 corners -> 512 x 512 pixel centres, straight between them."""
    global _up
    if _up is None:
        t = (np.arange(T) + 0.5) / 16
        i = np.minimum(t.astype(int), 31)
        M = np.zeros((T, 33), np.float32)
        M[np.arange(T), i], M[np.arange(T), i + 1] = 1 - (t - i), t - i
        _up = M
    return _up @ a.astype(np.float32) @ _up.T


def glow_at(c: tuple, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """A sub's glow at binned pixels: its smooth surface and what it took to bring it onto the common sky."""
    co, extra = c
    gx, gy = cell_grid()
    dx, dy = gx[0, 1] - gx[0, 0], gy[1, 0] - gy[0, 0]
    e = cv2.remap(extra.astype(np.float32), ((x - gx[0, 0]) / dx).astype(np.float32), ((y - gy[0, 0]) / dy).astype(np.float32), cv2.INTER_CUBIC,
                  borderMode=cv2.BORDER_REPLICATE)
    return glow_basis(x, y) @ co + e


def sections_of(r: dict) -> set:
    x, y = np.meshgrid(np.linspace(0, R.W2 - 1, 14), np.linspace(0, R.H2 - 1, 24))
    ra, dec = tan2sky(*pix2tan(r["co"], x, y), r["ra0"], r["dec0"])
    f, tx, ty, _, _ = HP.tile_of(ra.ravel(), dec.ravel(), K)
    return set(zip(f.tolist(), tx.tolist(), ty.tolist()))


def load_sub(p: str, into: np.ndarray) -> bool:
    try:
        _, a = R.read(p)
        into[...] = cv2.demosaicing(a, cv2.COLOR_BayerGB2RGB)   # GRBG; R G B, uint16
        return True
    except (OSError, ValueError, cv2.error) as e:
        print(f"  not read: {p} {str(e)[:60]}", flush=True)
        return False


_G: dict = {}


def _dev():
    """The graphics card when there is one. Every step on it is one 512 px section of a few subs: a few milliseconds."""
    if not _G:
        import torch
        torch.set_grad_enabled(False)
        fine(np.zeros((33, 33)))
        _G.update(torch=torch, dev="cuda" if torch.cuda.is_available() else "cpu")
        _G["up"] = torch.from_numpy(_up).to(_G["dev"])
    return _G["torch"], _G["dev"], _G["up"]


def _pour(imgs, which, x, y, glow, clear, gain, w, turn, v0, acc):
    """A dozen subs into one section: every pixel of the section looks its light up in each sub (cubic), what a satellite
    or a cloud edge put into one sub alone is left out, the rest joins the running mean."""
    torch, dev, up = _dev()
    F = torch.nn.functional
    on = lambda a: torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(dev)                # noqa: E731
    wide = lambda a: up @ a @ up.T                                                               # noqa: E731
    x, y, glow, w = wide(on(x)), wide(on(y)), wide(on(glow)), on(w)[:, None, None]
    m = (x > 4) & (x < R.W2 - 5) & (y > 4) & (y < R.H2 - 5)
    at = torch.stack([(4 * x + 1) / (2 * R.W2 - 1) - 1, (4 * y + 1) / (2 * R.H2 - 1) - 1], -1)
    v = torch.cat([F.grid_sample(imgs[i:i + 1], at[j:j + 1], mode="bicubic", padding_mode="border", align_corners=True) for j, i in enumerate(which)])
    tr = F.grid_sample(on(clear)[:, None], torch.stack([2 * x / R.W2 - 1, 2 * y / R.H2 - 1], -1), padding_mode="border", align_corners=False)[:, 0]
    v = (v * on(gain)[:, :, None, None] - glow) / tr.clamp(min=0.05)[:, None]      # clear_map is >= 0.3; never 0/0
    # to nothing over the last 2% of the frame, and where half the light is missing
    edge = torch.minimum(torch.minimum(x - 4, R.W2 - 5 - x), torch.minimum(y - 4, R.H2 - 5 - y)) / EDGE_PX
    edge = edge.clamp(0, 1) * edge.clamp(0, 1) * (3 - 2 * edge.clamp(0, 1)) if EDGE_SMOOTH else edge
    m = m * edge.clamp(0, 1) * ((tr - 0.5) / 0.25).clamp(0, 1) * tr * tr * w
    # owner 2026-12-17 "Sky dome frames near 75 degrees or higher get weird stars stretching at the corners": near the
    # zenith the field turns during the exposure and a star at radius r from the frame centre is an arc of theta * r
    # (raw_sky.smear, from the sub's own stars); where another sub saw the same sky with a shorter arc, it counts more
    arc = on(turn)[:, None, None] * torch.hypot(x - (R.W2 - 1) / 2, y - (R.H2 - 1) / 2)
    vv = on(v0)[:, None, None]
    m = m * (vv / (vv + arc * arc / 12)) ** SMEAR_POWER
    n = (m > 0).sum(0)
    if not int(n.max()):
        return False
    out, depth = on(acc[0]).permute(2, 0, 1), on(acc[1])
    if len(which) >= 4:
        q = torch.where(m[:, None] > 0, v, torch.inf).sort(0).values
        a, b = ((n - 1) // 2).clamp(min=0), (n // 2).clamp(max=len(which) - 1)
        pick = lambda k: q.gather(0, k[None, None].expand(1, 3, -1, -1))[0]                      # noqa: E731
        mid = torch.where(n > 0, (pick(a) + pick(b)) / 2, 0)
        far = (v - mid).abs().amax(1) > 5 / w.sqrt() + 0.35 * mid.abs().amax(0)
        m = torch.where(far & (n >= 4), 0, m)
    else:
        far = (v - out).amax(1) > 5 * (1 / w + 1 / depth.clamp(min=1e-9)).sqrt() + 0.5 * out.abs().amax(0)
        m = torch.where(far & (depth > 3 * m.max()), 0, m)
    s = m.sum(0)
    tot = depth + s
    out = out + ((m[:, None] * v).sum(0) - s * out) / tot.clamp(min=1e-12)
    acc[0][...], acc[1][...] = out.permute(1, 2, 0).cpu().numpy(), tot.cpu().numpy()
    return True


def add_group(G: list, imgs, good: list, key, store: Sections, flt: str) -> bool:
    """One section's share of a dozen subs. False: none of them reaches it."""
    ra, dec = coarse(key)
    part = []
    for i, (p, r, co, w) in enumerate(G):
        if not good[i]:
            continue
        xi, et = R.tan(ra, dec, r["ra0"], r["dec0"])
        if not np.isfinite(xi).all():
            continue
        q = R.poly(xi, et) @ r["co"]                           # binned pixels
        x, y = q[..., 0], q[..., 1]
        if x.max() < 5 or y.max() < 5 or x.min() > R.W2 - 6 or y.min() > R.H2 - 6:
            continue
        v0 = r.get("psf_var")
        part.append((i, x, y, np.moveaxis(glow_at(co, x, y), -1, 0), clear_map(r, 36, 64), 10 ** -np.asarray(r["zp"], float), w,
                     math.radians(float(r.get("smear") or 0.0)), float(v0) if v0 and np.isfinite(v0) else 1.3))
    if not part:
        return False
    i, *rest = zip(*part)
    return _pour(imgs, i, *map(np.stack, rest), store.get(flt, key))


def groups(rec, level, region):
    co = {p: ((c, x), w) for p, c, x, w in zip(level["paths"].tolist(), level["coef"], level["extra"], level["w"])}
    by = defaultdict(list)
    for p, (c, w) in co.items():
        r = rec[p]
        if region and not near(r, region):
            continue
        by[(r["filter"], p.split("/")[0], r["time"][:10], round(r["ra0"] * math.cos(math.radians(r["dec0"])) * 2), round(r["dec0"] * 2))].append((p, r, c, float(w)))
    out = []
    for k, g in by.items():
        g.sort(key=lambda z: z[1]["time"])
        # the dozen is spread over the night, so a slow satellite or a drifting cloud is in one of them only
        n = max(1, math.ceil(len(g) / GROUP))
        out += [(k[0], g[i::n]) for i in range(n)]
    out.sort(key=lambda z: (z[0], int(z[1][0][1]["dec0"] // 6), z[1][0][1]["ra0"]))
    return out


def near(r, region):
    a, d, rad = region
    v = HP.vec(np.radians([r["ra0"], a]), np.radians([r["dec0"], d]))
    return math.degrees(math.acos(min(1, float(v[0] @ v[1])))) < rad


def cmd_add(a) -> int:
    cv2.setNumThreads(1)
    region = [float(x) for x in a.region.split(",")] if a.region else None
    rec, conn = R.records(), R.db()
    stars = bool(getattr(a, "stars", False))
    if stars:                                                  # the subs that give their stars only (harvest)
        rec = harvest(rec, usable(rec)[0])
        level = own_sky(rec)
    else:
        level = dict(np.load(LEVEL, allow_pickle=True))
    store = Sections(conn, table="added_stars" if stars else "added")
    done = {p for p, in conn.execute(f"select path from {store.table}")}
    only = None
    if getattr(a, "refill", None):
        # owner 12-20 ("Since the dome is built in sections, can't it just rerender a tile?"): the listed sections start
        # empty and every sub touching them is poured again into them alone; the rest of the sky is not touched
        tag = STARS if stars else ""
        with open(a.refill, encoding="utf-8") as fh:
            listed = json.load(fh)["sections"]                # [sum, face, tx, ty]; sum = filter, or filter + STARS
        only_f = {(k[0][:-len(STARS)] if stars else k[0], tuple(k[1:])) for k in listed if k[0].endswith(STARS) == stars}
        only = True
        keep = set(rec) if stars else set(usable(rec)[0])        # a frame now out of the sky is not poured back
        done = {p for p in rec if p not in keep}
        for flt, key in only_f:
            f = Sections.file(flt + tag, key)
            if f.exists():
                bak = OUT / "refill_backup" / time.strftime("%Y%m%d_%H%M%S") / f.relative_to(SUM)
                bak.parent.mkdir(parents=True, exist_ok=True)
                os.replace(f, bak)                                # kept for an undo; the section is drawn from nothing
        print(f"refill: {len(only_f)} sections{' (stars)' if stars else ''} emptied, backups under {OUT / 'refill_backup'}", flush=True)
    G = [(f, [s for s in g if s[0] not in done]) for f, g in groups(rec, level, region)]
    if only is not None:
        G = [(f, [s for s in g if any((f, k) in only_f for k in sections_of(s[1]))]) for f, g in G]
    G = [(f, g) for f, g in G if g]
    todo = sum(len(g) for _, g in G)
    print(f"{len(done)} subs in the sky already, {todo} to add in {len(G)} groups", flush=True)
    t0, n, marks = time.time(), 0, []
    torch, dev, _ = _dev()
    with ThreadPoolExecutor(6) as ex, ThreadPoolExecutor(8) as rd:
        room = [np.empty((GROUP, 2 * R.H2, 2 * R.W2, 3), np.uint16) for _ in range(4)]      # four dozens: one poured, three read
        read = lambda i: [rd.submit(load_sub, s[0], room[i % 4][j]) for j, s in enumerate(G[i][1])]                   # noqa: E731
        ahead = [read(i) for i in range(min(3, len(G)))]
        for i, (flt, g) in enumerate(G):
            good = [f.result() for f in ahead.pop(0)]
            imgs = torch.empty((len(g), 3, 2 * R.H2, 2 * R.W2), dtype=torch.float32, device=dev)
            for j in range(len(g)):
                imgs[j] = torch.from_numpy(room[i % 4][j].view(np.int16)).to(dev).permute(2, 0, 1).to(torch.int32).bitwise_and(0xffff)
            keys = sorted(set().union(*(sections_of(s[1]) for s in g)))
            if only is not None:
                keys = [k for k in keys if (flt, k) in only_f]
            hit = [add_group(g, imgs, good, key, store, flt + (STARS if stars else "")) for key in keys]
            if i + 3 < len(G):
                ahead.append(read(i + 3))
            store.dirty.update((flt + (STARS if stars else ""), key) for key, h in zip(keys, hit) if h)
            marks += [(s[0], s[1]["time"][:10]) for s, ok in zip(g, good) if ok]
            n += len(g)
            if len(store.dirty) > 600 or i + 1 == len(G):
                store.checkpoint(marks, ex)
                marks = []
            if i % 5 == 0 or i + 1 == len(G):
                el = time.time() - t0
                R.wl(100 * n / todo, f"sub {n}/{todo} added, {el / n * (todo - n) / 60:.0f} min left")
    print(f"{n} subs added in {time.time() - t0:.0f} s")
    return 0


def cmd_report(a) -> int:
    c = R.db()
    n = c.execute("select count(*), sum(ok) from subs where code=?", (R.CODE,)).fetchone()
    files = list(SUM.rglob("*.npz")) if SUM.exists() else []
    added = c.execute("select count(*) from added").fetchone()[0] if c.execute("select name from sqlite_master where name='added'").fetchone() else 0
    print(f"{n[0]} subs measured, {n[1]} usable, {added} added; {len(files)} sections, {sum(f.stat().st_size for f in files) / 1e9:.1f} GB")
    return 0
