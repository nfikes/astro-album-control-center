"""Sky dome survey textures: every frame from linear data, on one brightness scale, one sky level, one stretch.

Owner 2026-12-13: "how should we handle the rendering for the sky dome so that the frames look more natural together
and better?" -> "Do all of these fixes and preview it on the local website."

Why the frames looked pasted together: the dome draws the album's RAW stacks (never the _conditioned renders), but each
was stretched on its own -- our raws by Siril's autostretch (sky to 0.15, midtone from that frame's statistics), the
Seestar's exports by the device's own curve. publish.flatten_for_dome then subtracts a quadratic sky and shifts levels;
an offset cannot undo two different CURVES, so neighbours disagree in contrast and colour. Feathering (12% UV) and depth
weighting were already on.

What this does, per dome frame (the same frame list publish.build_sky_map draws):
  1. LINEAR data. A frame that is our raw gets its master SPCC-calibrated again (the album raw's exact Siril recipe,
     saved linear instead of stretched), aligned to the raw JPEG's pixel grid (flip + crop found by template match),
     divided by the mean sub exposure (LIVETIME / STACKCNT) -> one brightness scale. Cached (`linear` step, slow).
     A frame without linear data (the Seestar's exports, older raws, the wide camera) is mapped to linear by a monotone
     per-channel curve fitted where it overlaps linear frames; a frame overlapping none takes the median of those curves.
  2. ONE SKY LEVEL: a quadratic sky surface fitted to each frame's darkest cells is subtracted (sky = 0).
  3. ONE SCALE: per-channel gains solved over every overlap (flux ratios of the light both frames see) on top of (1).
  4. WIDE-CAMERA ANCHOR: frames inside the wide camera's footprint take their large-scale light (> ~8') from it, so
     they sit in the real Milky Way instead of each on its own black.
  5. ONE STRETCH: the same linked asinh curve for every frame, sky at publish.DOME_SKY.
  6. HAND-OFF: a per-frame 33-point curve (survey texture -> its album photo) for the fly-in, so the seam still matches.
Fitting uses half the overlap cells (checkerboard); the other half measures old vs new (held out, not self-blind).

    python tools/dome_survey.py linear [--only tid,..]   SPCC linear masters -> data/.dome_survey/linear/  (queue: slow)
    python tools/dome_survey.py build                     the frames in today's look (what the site uses, see today_step)
    python tools/dome_survey.py build --survey [--no-anchor]   the fitted textures described above + report + previews
    python tools/dome_survey.py off                       move the index aside: publish draws the old textures again

Outputs (git-ignored scratch, regenerable): data/.dome_survey/{linear/, tex/, index.json, report.json, preview/}.
publish.build_sky_map uses data/.dome_survey/index.json when present. Nothing in photos/ is touched.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "pipeline"), str(ROOT / "src"), str(ROOT / "tools")]
LIN = ROOT / "data" / ".dome_survey" / "linear"
OUT = Path(os.environ.get("DOME_OUT") or ROOT / "data" / ".dome_survey")       # a trial bakes beside the real one:
REGION = [float(x) for x in os.environ.get("DOME_REGION", "").split(",") if x]   # DOME_OUT=dir DOME_REGION=ra,dec,radius
TEX = OUT / "tex"
PRX_ARCSEC = 30.0          # proxy sampling for every fit (stars average out, nebula and sky stay)
ANCHOR_ARCMIN = 8.0        # the wide camera gives light above this scale
DEG = math.pi / 180.0


def wl(p: float, t: str) -> None:
    print(f"@@WL {p:.0f} {t}", flush=True)


# ---------------------------------------------------------------- frames and geometry (publish.build_sky_map's own)
def _jl(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def dome_frames() -> list[dict]:
    from PIL import Image
    P = _jl(ROOT / "data" / "photos.json").get("byObject") or {}
    C = _jl(ROOT / "data" / "astap_cache.json")
    D = _jl(ROOT / "data" / "frame_depth.json")
    bend = _jl(ROOT / "data" / "dome_distortion.json").get("frames") or {}     # the dome's fitted field curvature
    obj_of = {e["path"]: o for o, es in P.items() for e in es}
    seen, out = set(), []
    for path in sorted(obj_of):
        w = (C.get(path) or {}).get("result") or {}
        st = Path(path).stem
        if not w.get("solved") or "cd" not in w or st.endswith("_conditioned"):
            continue
        t = (D.get(path) or {}).get("integration_s")
        if t:
            key = (obj_of[path], t, tuple(round(x, 2) for x in w.get("crval", [])))
            if key in seen:
                continue
            seen.add(key)
        src = ROOT / path
        if not src.exists():
            continue
        with Image.open(src) as im:
            if list(im.size) != list(w.get("image_size") or []):
                continue                                     # a stale solve: publish skips it too
        if path in bend:
            w = {**w, "dist": bend[path]}
        cd = w["cd"]
        sx = math.hypot(cd[0][0], cd[1][0]) * 3600
        deg_long = max(w["image_size"][0], w["image_size"][1]) * sx / 3600
        if REGION:
            r0, d0, r1, d1 = (math.radians(v) for v in (*REGION[:2], *w["crval"][:2]))
            if math.degrees(math.acos(min(1, math.sin(d0) * math.sin(d1) + math.cos(d0) * math.cos(d1) * math.cos(r0 - r1)))) > REGION[2]:
                continue
        out.append({"path": path, "obj": obj_of[path], "w": w, "depth": float(t or 0), "arcsec": sx,
                    "kind": "wide" if deg_long > 8 else ("raw" if st.endswith("_raw") else "display"),
                    "content_id": w.get("content_id")})
    return out


def _bend(xs, ys, w):
    """The fitted field curvature (degrees in xi, eta) at pixel centres xs, ys: sky_dome.js pixToSky's `dist`, same terms
    in the same order. Zero for the frames without one (all but a dozen)."""
    d = w.get("dist")
    if not d:
        return 0.0, 0.0
    u, v = (xs + 0.5) / w["image_size"][0] - 0.5, (ys + 0.5) / w["image_size"][1] - 0.5
    a = b = 0.0
    k = 0
    for i in range(d["order"] + 1):
        for j in range(d["order"] - i + 1):
            t = u ** i * v ** j
            a, b, k = a + d["c_xi"][k] * t, b + d["c_eta"][k] * t, k + 1
    return a, b


def pix2sky(xs, ys, w):
    ih = w["image_size"][1]
    dx = xs + 1.0 - w["crpix"][0]
    dy = (ih - ys) - w["crpix"][1]
    cd = w["cd"]
    bx, by = _bend(xs, ys, w)
    xi = (cd[0][0] * dx + cd[0][1] * dy + bx) * DEG
    eta = (cd[1][0] * dx + cd[1][1] * dy + by) * DEG
    ra0, dec0 = w["crval"][0] * DEG, w["crval"][1] * DEG
    rho = np.hypot(xi, eta)
    c = np.arctan(rho)
    sc, cc = np.sin(c), np.cos(c)
    safe = np.maximum(rho, 1e-12)
    dec = np.arcsin(np.clip(cc * math.sin(dec0) + eta * sc * math.cos(dec0) / safe, -1, 1))
    ra = ra0 + np.arctan2(xi * sc, safe * math.cos(dec0) * cc - eta * math.sin(dec0) * sc)
    return ra, dec


def sky2pix(ra, dec, w):
    ra0, dec0 = w["crval"][0] * DEG, w["crval"][1] * DEG
    cosc = math.sin(dec0) * np.sin(dec) + math.cos(dec0) * np.cos(dec) * np.cos(ra - ra0)
    ok = cosc > 0.2
    cosc = np.where(ok, cosc, 1.0)
    xi = np.cos(dec) * np.sin(ra - ra0) / cosc / DEG
    eta = (math.cos(dec0) * np.sin(dec) - math.sin(dec0) * np.cos(dec) * np.cos(ra - ra0)) / cosc / DEG
    cd = np.array(w["cd"], float)
    inv = np.linalg.inv(cd)
    def at(xi, eta):
        return (inv[0, 0] * xi + inv[0, 1] * eta + w["crpix"][0] - 1.0,
                w["image_size"][1] - (inv[1, 0] * xi + inv[1, 1] * eta + w["crpix"][1]))
    x, y = at(xi, eta)
    if w.get("dist"):
        iw, ih = w["image_size"]
        for _ in range(4):                                     # the bend is tens of arcsec: converges at once
            bx, by = _bend(np.clip(x, -0.1 * iw, 1.1 * iw), np.clip(y, -0.1 * ih, 1.1 * ih), w)
            x, y = at(xi - bx, eta - by)
    return np.where(ok, x, -1e9), np.where(ok, y, -1e9)


# ---------------------------------------------------------------- step 1a: linear masters (Siril, slow, cached)
SSF = """requires 1.4.0
setext fits
load {src}
platesolve {ra} {dec} -focal={focal} -pixelsize={pix}
spcc_list oscsensor
spcc_list oscfilter
spcc "-oscsensor={sensor}" "-oscfilter={filt}"
save {out}
close
"""


def _target_for(path: str) -> str | None:
    import pipelines as PL
    import re
    stem = Path(path).stem
    pre = stem[:-4] if stem.endswith("_raw") else stem
    parts = pre.rsplit("_", 1)
    if len(parts) == 2 and re.fullmatch(r"\d{4}-\d{2}-\d{2}", parts[1]):
        pre = parts[0]
    for tid, t in PL.TARGETS.items():
        if (t.ship_stem or t.obj_name) == pre:
            return tid
    return None


def _stretch_l(a: np.ndarray) -> np.ndarray:
    med = float(np.median(a))
    mad = float(np.median(np.abs(a - med))) + 1e-9
    return np.arcsinh(np.clip((a - med) / (3 * mad), -5, None)).astype(np.float32)


def align(lin: np.ndarray, jpg: np.ndarray) -> dict | None:
    """Place the raw JPEG's pixel grid inside the linear master: flip (FITS rows are bottom-up) + crop offset."""
    J = cv2.cvtColor(jpg, cv2.COLOR_RGB2GRAY).astype(np.float32)
    best = None
    for flip in (True, False):
        A = _stretch_l(np.flipud(lin.mean(0)) if flip else lin.mean(0))
        if A.shape[0] < J.shape[0] or A.shape[1] < J.shape[1]:
            continue
        a4 = cv2.resize(A, (A.shape[1] // 4, A.shape[0] // 4), interpolation=cv2.INTER_AREA)
        j4 = cv2.resize(J, (J.shape[1] // 4, J.shape[0] // 4), interpolation=cv2.INTER_AREA)
        r = cv2.matchTemplate(a4, j4, cv2.TM_CCOEFF_NORMED)
        _, s, _, (x4, y4) = cv2.minMaxLoc(r)
        x0, y0 = max(0, x4 * 4 - 6), max(0, y4 * 4 - 6)
        x1, y1 = min(A.shape[1], x4 * 4 + 6 + J.shape[1]), min(A.shape[0], y4 * 4 + 6 + J.shape[0])
        r2 = cv2.matchTemplate(A[y0:y1, x0:x1], J, cv2.TM_CCOEFF_NORMED)
        _, s2, _, (dx, dy) = cv2.minMaxLoc(r2)
        cand = {"flip": flip, "left": x0 + dx, "top": y0 + dy, "score": round(float(s2), 4)}
        if best is None or cand["score"] > best["score"]:
            best = cand
    return best


def linear_step(only: list[str] | None) -> int:
    from astropy.io import fits
    from PIL import Image
    import stack_preview as SP
    import osc_sensor as OSC
    import pipelines as PL
    from config import SIRIL_CLI
    LIN.mkdir(parents=True, exist_ok=True)
    work = OUT / "work"
    work.mkdir(parents=True, exist_ok=True)
    frames = [f for f in dome_frames() if f["kind"] == "raw"]
    by_tid: dict[str, list] = {}
    for f in frames:
        tid = _target_for(f["path"])
        if tid and (only is None or tid in only):
            by_tid.setdefault(tid, []).append(f)
    idx_p = LIN / "index.json"
    idx = _jl(idx_p)
    for f in frames:                                           # a raw replaced since its linear copy was aligned: redo it
        e = idx.get(f["path"]) or {}
        if e.get("file") and (LIN / e["file"]).exists():
            h, w = np.load(LIN / e["file"], mmap_mode="r").shape[:2]
            if [w, h] != list(f["w"]["image_size"]) or e.get("photo", f["content_id"]) != f["content_id"]:
                print(f"  {f['path']}: the photo changed since its linear copy was made -> again", flush=True)
                idx.pop(f["path"])
            else:
                e["photo"] = f["content_id"]
    done = fail = 0
    for i, (tid, fs) in enumerate(sorted(by_tid.items())):
        master = ROOT / "siril" / tid / "output" / f"{tid}_master.fits"
        if not master.exists():
            continue
        mkey = f"{master.stat().st_size}:{int(master.stat().st_mtime)}"
        if all((idx.get(f["path"]) or {}).get("master") == mkey and idx[f["path"]].get("file")
               and (LIN / idx[f["path"]]["file"]).exists() for f in fs) \
                or all((idx.get(f["path"]) or {}).get("master") == mkey and idx[f["path"]].get("refused")
                       and not str(idx[f["path"]]["refused"]).startswith("siril rc") for f in fs):   # Siril failures retry
            continue
        wl(100 * i / max(len(by_tid), 1), f"SPCC linear: {tid} ({len(fs)} dome frame(s))")
        src, out = work / f"{tid}_in.fits", work / f"{tid}_spcc"
        shutil.copy2(master, src)                              # never touch the master (Ship keys on it)
        t = PL.TARGETS[tid]
        # a master without a WCS made Siril plate-solve online, and VizieR refused all 7 such masters twice on
        # 2026-12-13: solve the work copy offline with ASTAP first (the house fix, pipeline/astap_presolve.py)
        from astap_presolve import presolve
        presolve(src, t.ra, t.dec, quiet=True)
        h = fits.getheader(src)
        tsub = float(h.get("LIVETIME") or 0) / max(float(h.get("STACKCNT") or 0), 1) or float(h.get("EXPTIME") or 10)
        ssf = work / f"{tid}.ssf"
        ssf.write_text(SSF.format(src=src.resolve().as_posix(), ra=t.ra, dec=t.dec, focal=SP.FOCAL_MM, pix=SP.PIXEL_UM,
                                  sensor=OSC.for_target(tid, master)[0], filt=SP.spcc_filter(master),
                                  out=out.resolve().as_posix()), encoding="utf-8")
        if str(h.get("CTYPE1", "")).startswith("RA---") and ("CD1_1" in h or "CDELT1" in h):
            # the master already carries its plate solution: solving again asks VizieR online for a catalogue, and
            # VizieR refused 7 of 47 on 2026-12-13 -- SPCC only needs the WCS that is already there
            ssf.write_text("\n".join(ln for ln in ssf.read_text(encoding="utf-8").splitlines()
                                     if not ln.startswith("platesolve")) + "\n", encoding="utf-8")
        r = subprocess.run([str(SIRIL_CLI), "-s", str(ssf)], capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=900)
        produced = out.with_suffix(".fits")
        src.unlink(missing_ok=True)
        if r.returncode != 0 or not produced.exists():
            # the Siril log names the observing site: only its SPCC / error lines are echoed
            tail = [x for x in (r.stdout + r.stderr).splitlines() if ("SPCC" in x or "rror" in x)
                    and not any(k in x.lower() for k in ("lat", "long", "site"))][-3:]
            print(f"  {tid}: Siril failed (rc {r.returncode}) {tail}", flush=True)
            for f in fs:
                idx[f["path"]] = {"master": mkey, "refused": f"siril rc {r.returncode}"}
            fail += 1
            idx_p.write_text(json.dumps(idx, indent=1), encoding="utf-8")
            continue
        lin = fits.getdata(produced).astype(np.float32)
        produced.unlink(missing_ok=True)
        if lin.ndim != 3:
            for f in fs:
                idx[f["path"]] = {"master": mkey, "refused": "not an RGB master"}
            continue
        for f in fs:
            with Image.open(ROOT / f["path"]) as im:
                jpg = np.asarray(im.convert("RGB"))
            a = align(lin, jpg)
            if a is None or a["score"] < 0.85:
                idx[f["path"]] = {"master": mkey, "refused": f"raw is not this master (match {a and a['score']})"}
                print(f"  {f['path']}: not this master's raw (match {a and a['score']}) -> fitted as a display frame")
                continue
            L = np.flipud(np.moveaxis(lin, 0, -1)) if a["flip"] else np.moveaxis(lin, 0, -1)
            L = L[a["top"]:a["top"] + jpg.shape[0], a["left"]:a["left"] + jpg.shape[1]] / tsub
            name = hashlib.sha1(f["path"].encode()).hexdigest()[:16] + ".npy"
            np.save(LIN / name, L.astype(np.float16))
            idx[f["path"]] = {"master": mkey, "file": name, "tsub": tsub, "align": a, "tid": tid, "photo": f["content_id"]}
            done += 1
            print(f"  {f['path']}: linear, match {a['score']}, sub {tsub:g} s", flush=True)
        idx_p.write_text(json.dumps(idx, indent=1), encoding="utf-8")
    shutil.rmtree(work, ignore_errors=True)
    ok = sum(1 for v in idx.values() if v.get("file"))
    print(f"linear: {ok} dome frame(s) with calibrated linear data ({done} new, {fail} Siril failure(s))", flush=True)
    wl(100, f"{ok} linear frames")
    return 0 if ok else 1


# ---------------------------------------------------------------- step 1b..5: the survey
def _load_photo(path: str) -> np.ndarray:
    a = cv2.imdecode(np.fromfile(str(ROOT / path), np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(a, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def _proxy(a: np.ndarray, k: int) -> np.ndarray:
    return cv2.resize(a, (max(1, a.shape[1] // k), max(1, a.shape[0] // k)), interpolation=cv2.INTER_AREA)


def _quad(shape, coef):
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = xx / max(w - 1, 1) - 0.5, yy / max(h - 1, 1) - 0.5
    return coef[0] + coef[1] * u + coef[2] * v + coef[3] * u * u + coef[4] * v * v + coef[5] * u * v


def sky_coef(p: np.ndarray, valid: np.ndarray) -> list:
    """Per channel, a quadratic through the darkest 30% of 12x12-cell medians (sky; nebula is brighter)."""
    h, w = p.shape[:2]
    cs = 12
    out = []
    for c in range(3):
        pts = []
        for y in range(0, h - cs + 1, cs):
            for x in range(0, w - cs + 1, cs):
                m = valid[y:y + cs, x:x + cs]
                if m.mean() > 0.8:
                    pts.append((x + cs / 2, y + cs / 2, float(np.median(p[y:y + cs, x:x + cs, c][m]))))
        if len(pts) < 12:
            out.append([float(np.median(p[..., c][valid])) if valid.any() else 0.0, 0, 0, 0, 0, 0])
            continue
        q = np.array(pts)
        q = q[q[:, 2] <= np.percentile(q[:, 2], 30)]
        u, v = q[:, 0] / max(w - 1, 1) - 0.5, q[:, 1] / max(h - 1, 1) - 0.5
        A = np.stack([np.ones_like(u), u, v, u * u, v * v, u * v], 1)
        coef = np.linalg.lstsq(A, q[:, 2], rcond=None)[0] if len(q) >= 8 else np.array([np.median(q[:, 2]), 0, 0, 0, 0, 0])
        out.append([float(x) for x in coef])
    return out


def noise_of(p: np.ndarray, valid: np.ndarray) -> np.ndarray:
    if not valid.any():
        return np.full(3, 1e-3)
    hp = p - cv2.medianBlur(p.astype(np.float32), 5)
    return np.array([1.4826 * float(np.median(np.abs(hp[..., c][valid]))) + 1e-9 for c in range(3)])


def fit_curve(d: np.ndarray, l: np.ndarray, bins: int = 40) -> tuple[list, list] | None:
    """Monotone d -> l (display -> linear) by quantile-binned medians + pool-adjacent-violators."""
    if len(d) < 400 or np.ptp(d) < 0.05:
        return None
    qs = np.unique(np.quantile(d, np.linspace(0, 1, bins + 1)))
    if len(qs) < 6:
        return None
    xs, ys, ws = [], [], []
    for a, b in zip(qs[:-1], qs[1:]):
        m = (d >= a) & (d <= b)
        if m.sum() >= 10:
            xs.append(float(np.median(d[m]))); ys.append(float(np.median(l[m]))); ws.append(float(m.sum()))
    y, wt = list(ys), list(ws)
    blocks = [[y[i], wt[i], 1] for i in range(len(y))]
    i = 0
    while i < len(blocks) - 1:                                 # PAVA
        if blocks[i][0] > blocks[i + 1][0]:
            a, b = blocks[i], blocks[i + 1]
            blocks[i] = [(a[0] * a[1] + b[0] * b[1]) / (a[1] + b[1]), a[1] + b[1], a[2] + b[2]]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    yy = [v for bl in blocks for v in [bl[0]] * bl[2]]
    return xs, yy


def apply_curve(x: np.ndarray, xs: list, ys: list) -> np.ndarray:
    xs, ys = np.asarray(xs), np.asarray(ys)
    y = np.interp(x, xs, ys)
    s_lo = (ys[1] - ys[0]) / max(xs[1] - xs[0], 1e-6)
    s_hi = max((ys[-1] - ys[-2]) / max(xs[-1] - xs[-2], 1e-6), 0.0)
    y = np.where(x < xs[0], ys[0] + s_lo * (x - xs[0]), y)
    u = np.clip((x - xs[-1]) / max(1.0 - xs[-1], 1e-3), 0, None)
    return np.where(x > xs[-1], ys[-1] + s_hi * (x - xs[-1]) * (1 + 4 * u * u), y)


class Frame:
    def __init__(self, f: dict, lin_idx: dict):
        self.f, self.path, self.w, self.content_id = f, f["path"], f["w"], f["content_id"]
        self.k = max(1, int(round(PRX_ARCSEC / f["arcsec"])))
        disp = _load_photo(self.path)
        self.shape = disp.shape[:2]
        self.valid_full = disp.max(axis=2) > 2.5 / 255
        self.d = _proxy(disp, self.k)                          # display proxy
        self.valid = cv2.erode(_proxy(self.valid_full.astype(np.float32), self.k), np.ones((5, 5), np.uint8)) > 0.99
        e = lin_idx.get(self.path) or {}
        self.lin_file = (LIN / e["file"]) if e.get("file") and (LIN / e["file"]).exists() else None
        self.l = _proxy(np.load(self.lin_file).astype(np.float32), self.k) if self.lin_file else None
        self.curve = None                                      # display -> linear, per channel
        self.sky = [[0.0] * 6] * 3
        self.gain = np.ones(3)
        self.anchor = None                                     # proxy-grid correction (H, W, 3)
        h, w = self.d.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        self.ra, self.dec = pix2sky((xx + 0.5) * self.k - 0.5, (yy + 0.5) * self.k - 0.5, self.w)
        cell = ((xx // 16 + yy // 16) % 2 == 0)
        self.fitcell = cell                                    # checkerboard: fit here, measure on the rest

    def linear_proxy(self, sub_sky=True) -> np.ndarray:
        if self.l is not None:
            p = self.l.copy()
        elif self.curve is not None:
            p = np.stack([apply_curve(self.d[..., c], *self.curve[c]) for c in range(3)], -1).astype(np.float32)
        else:
            return None
        if sub_sky:
            p = p - np.stack([_quad(p.shape[:2], self.sky[c]) for c in range(3)], -1)
        p = p * self.gain
        if self.anchor is not None:
            p = p + self.anchor
        return p

    def sample(self, other: "Frame", img: np.ndarray):
        """img (in `other`'s proxy grid) sampled at THIS frame's proxy pixels; (values, inside mask)."""
        x, y = sky2pix(self.ra, self.dec, other.w)
        px, py = (x + 0.5) / other.k - 0.5, (y + 0.5) / other.k - 0.5
        h, w = img.shape[:2]
        inside = (px >= 1) & (py >= 1) & (px < w - 2) & (py < h - 2)
        v = cv2.remap(img.astype(np.float32), px.astype(np.float32), py.astype(np.float32), cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        vm = cv2.remap(other.valid.astype(np.float32), px.astype(np.float32), py.astype(np.float32), cv2.INTER_NEAREST,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0.5
        return v, inside & vm & self.valid


def depth_w(t: float) -> float:
    return min(max((max(t, 1.0) / 600.0) ** 1.5, 1 / 8), 8) / 8


def overlaps(F: list[Frame]) -> list[tuple[int, int]]:
    """Pairs whose footprints overlap (centre distance under the sum of half-diagonals)."""
    cen = []
    for fr in F:
        h, w = fr.d.shape[:2]
        ra, dec = fr.ra[h // 2, w // 2], fr.dec[h // 2, w // 2]
        v = np.array([math.cos(dec) * math.cos(ra), math.cos(dec) * math.sin(ra), math.sin(dec)])
        r = 0.5 * math.hypot(*fr.w["image_size"]) * fr.f["arcsec"] / 3600 * DEG
        cen.append((v, r))
    out = []
    for i in range(len(F)):
        for j in range(i + 1, len(F)):
            if math.acos(min(1, float(cen[i][0] @ cen[j][0]))) < cen[i][1] + cen[j][1]:
                out.append((i, j))
    return out


def stretch_params(F: list[Frame], sky: float) -> tuple[float, float, dict]:
    """ONE linked asinh for the whole dome, chosen so the dome keeps today's overall look -- the median frame's sky
    grain and its bright end (99.5th percentile) match today's textures -- and only the frame-to-frame differences go."""
    P = [(fr.linear_proxy(), fr) for fr in F if fr.linear_proxy() is not None and fr.valid.any() and fr.old_p is not None]
    want_n = float(np.median([np.median(noise_of(fr.old_p, fr.valid)) for _, fr in P]))
    want_hi = float(np.median([np.percentile(fr.old_p.mean(-1)[fr.valid], 99.5) for _, fr in P]))
    sig = float(np.median([np.median(noise_of(p, fr.valid)) for p, fr in P]))
    best = None
    for m in np.geomspace(0.5, 200, 40):
        s0 = sig * m
        lo, hi = s0 * 2, s0 * 1e5                               # white: bisect on the bright end
        for _ in range(40):
            wh = math.sqrt(lo * hi)
            got = float(np.median([np.percentile(stretch(p.mean(-1)[fr.valid], s0, wh, sky), 99.5) for p, fr in P[::3]]))
            lo, hi = (wh, hi) if got > want_hi else (lo, wh)
        wh = math.sqrt(lo * hi)
        n = float(np.median([np.median(noise_of(stretch(p, s0, wh, sky), fr.valid)) for p, fr in P[::3]]))
        err = abs(math.log(max(n, 1e-9) / max(want_n, 1e-9)))
        if best is None or err < best[0]:
            best = (err, s0, wh, n)
    return best[1], best[2], {"today_grain": round(want_n, 5), "survey_grain": round(best[3], 5),
                              "today_bright_end": round(want_hi, 4)}


def stretch(L: np.ndarray, s0: float, white: float, sky: float) -> np.ndarray:
    return np.clip(sky + (1 - sky) * np.arcsinh(L / s0) / math.asinh(white / s0), 0, 1)


def build_step(use_anchor: bool) -> int:
    import publish as PB
    t0 = time.time()
    wl(1, "frames")
    lin_idx = _jl(LIN / "index.json")
    F = [Frame(f, lin_idx) for f in dome_frames()]
    nlin = sum(1 for fr in F if fr.l is not None)
    print(f"{len(F)} dome frames: {nlin} with linear data, {sum(fr.f['kind'] == 'wide' for fr in F)} wide-camera", flush=True)
    if nlin < 5:
        print("too few linear frames: run `dome_survey.py linear` first", flush=True)
        return 1
    pairs = overlaps(F)
    nbr = {i: [] for i in range(len(F))}
    for i, j in pairs:
        nbr[i].append(j); nbr[j].append(i)

    wl(10, "sky level of the linear frames")
    for fr in F:
        if fr.l is not None:
            fr.sky = sky_coef(fr.l, fr.valid)

    def solve_gains(members: list[int]):
        """Per-channel log gains over overlaps (flux both frames see), prior 0 (= the sub-exposure scale)."""
        rows, rhs, wts = [], [], []
        pos = {m: k for k, m in enumerate(members)}
        for i, j in pairs:
            if i not in pos or j not in pos:
                continue
            a, b = F[i].linear_proxy(), F[j].linear_proxy()
            if a is None or b is None:
                continue
            vb, m = F[i].sample(F[j], b / F[j].gain)
            m &= F[i].fitcell
            na, nb = noise_of(a, F[i].valid), noise_of(b, F[j].valid)
            for c in range(3):
                aa, bb = a[..., c] / F[i].gain[c], vb[..., c]
                mm = m & (aa > 4 * na[c]) & (bb > 4 * nb[c])
                if mm.sum() < 150:
                    continue
                r = math.log(max(bb[mm].sum(), 1e-12) / max(aa[mm].sum(), 1e-12))
                rows.append((pos[i], pos[j], c)); rhs.append(r); wts.append(math.sqrt(mm.sum()))
        n = len(members)
        g = np.zeros((n, 3))
        for c in range(3):
            R = [(i, j, r, w) for (i, j, cc), r, w in zip(rows, rhs, wts) if cc == c]
            A = np.zeros((len(R) + n, n)); y = np.zeros(len(R) + n); W = np.ones(len(R) + n) * 0.3
            for k, (i, j, r, w) in enumerate(R):
                A[k, i], A[k, j], y[k], W[k] = 1, -1, r, w              # log g_i - log g_j = log(sum_b / sum_a)
            for k in range(n):
                A[len(R) + k, k] = 1
            g[:, c] = np.linalg.lstsq(A * W[:, None], y * W, rcond=None)[0]
        return np.exp(np.clip(g, -1.5, 1.5)), len(rows)

    wl(20, "one brightness scale: gains over the linear overlaps")
    lin_ids = [i for i, fr in enumerate(F) if fr.l is not None]
    g, nrows = solve_gains(lin_ids)
    for k, i in enumerate(lin_ids):
        F[i].gain = g[k]
    print(f"  gains from {nrows} channel overlaps: median {np.median(g):.3f}, 5-95% {np.percentile(g, 5):.3f}"
          f"..{np.percentile(g, 95):.3f}", flush=True)

    wl(35, "display frames mapped to linear by their overlaps")
    curves = []
    order = sorted([i for i, fr in enumerate(F) if fr.l is None], key=lambda i: F[i].f["kind"] == "wide")
    for i in order:
        fr = F[i]
        D, Lr, W8 = [], [], []
        dm = cv2.medianBlur(fr.d.astype(np.float32), 5)
        for j in nbr[i]:
            o = F[j]
            if o.l is None:
                continue
            lo = cv2.medianBlur(o.linear_proxy().astype(np.float32), 5)
            if fr.f["kind"] == "wide":
                lo = cv2.GaussianBlur(lo, (0, 0), max(fr.k * fr.f["arcsec"] / (o.k * o.f["arcsec"]) / 2, 0.5))
            v, m = fr.sample(o, lo)
            m &= fr.fitcell
            if m.sum() < 50:
                continue
            D.append(dm[m]); Lr.append(v[m]); W8.append(np.full(m.sum(), depth_w(o.f["depth"])))
        if D:
            D, Lr = np.concatenate(D), np.concatenate(Lr)
            cv = [fit_curve(D[:, c], Lr[:, c]) for c in range(3)]
            if all(cv):
                fr.curve = cv
                if fr.f["kind"] != "wide":
                    curves.append(cv)
    med_curve = None
    if curves:
        grid = np.linspace(0, 1, 41)
        med_curve = [(list(grid), list(np.median([apply_curve(grid, *cv[c]) for cv in curves], axis=0)))
                     for c in range(3)]
    nfit = sum(1 for fr in F if fr.l is None and fr.curve is not None)
    for fr in F:
        if fr.l is None and fr.curve is None and med_curve is not None:
            sky_d = [float(np.median(fr.d[..., c][fr.valid])) if fr.valid.any() else 0.1 for c in range(3)]
            ms = [float(np.interp(0.0, med_curve[c][1], med_curve[c][0])) for c in range(3)]   # where the curve gives 0
            fr.curve = [(list(np.asarray(med_curve[c][0]) + sky_d[c] - ms[c]), med_curve[c][1]) for c in range(3)]
            fr.f["median_curve"] = True
    for fr in F:
        if fr.l is None and fr.curve is not None:
            fr.sky = sky_coef(fr.linear_proxy(sub_sky=False) / fr.gain, fr.valid)
    print(f"  {nfit} display frame(s) fitted to their linear overlaps, "
          f"{sum(1 for fr in F if fr.f.get('median_curve'))} on the median curve", flush=True)

    wl(45, "gains again, every frame")
    allids = [i for i, fr in enumerate(F) if fr.linear_proxy() is not None]
    for i in allids:
        F[i].gain = np.ones(3) if F[i].l is None else F[i].gain
    g, nrows = solve_gains(allids)
    for k, i in enumerate(allids):
        F[i].gain = g[k]

    anchored = []
    if use_anchor:
        wl(55, "wide-camera anchor")
        for wi in [i for i, fr in enumerate(F) if fr.f["kind"] == "wide" and fr.curve is not None]:
            W = F[wi]
            wlin = cv2.medianBlur(W.linear_proxy().astype(np.float32), 5)
            for j in nbr[wi]:
                fr = F[j]
                if fr.f["kind"] == "wide" or fr.linear_proxy() is None:
                    continue
                v, m = fr.sample(W, wlin)
                if m.mean() < 0.9 * fr.valid.mean():
                    continue                                   # only frames wholly inside the wide frame
                sig = ANCHOR_ARCMIN * 60 / (fr.k * fr.f["arcsec"])
                own = cv2.GaussianBlur(cv2.medianBlur(fr.linear_proxy().astype(np.float32), 5), (0, 0), sig)
                ref = cv2.GaussianBlur(v, (0, 0), sig)
                fr.anchor = (ref - own).astype(np.float32)
                anchored.append(fr.path)
        print(f"  {len(anchored)} frame(s) take their large-scale light from the wide camera", flush=True)

    wl(58, "today's textures (for the stretch match and the measurement)")
    for fr in F:
        fr.old_p = fr.old_q = None
        if fr.linear_proxy() is not None:
            o = old_texture(fr, PB)
            fr.old_p = _proxy(o, fr.k)
            fr.old_q = (cv2.resize(o, (max(1, o.shape[1] // 4), max(1, o.shape[0] // 4)),
                                   interpolation=cv2.INTER_AREA) * 255 + 0.5).astype(np.uint8)
    wl(62, "one stretch")
    s0, white, look = stretch_params(F, PB.DOME_SKY)
    print(f"  stretch: asinh softness {s0:.3g}, white {white:.3g}, sky at {PB.DOME_SKY}; {look}", flush=True)

    # ---- textures + hand-off curves
    TEX.mkdir(parents=True, exist_ok=True)
    index, keep = {}, set()
    for n, fr in enumerate(F):
        if n % 10 == 0:
            wl(60 + 25 * n / len(F), f"textures {n}/{len(F)}")
        if fr.linear_proxy() is None:
            continue
        disp = _load_photo(fr.path)
        if fr.lin_file is not None:
            L = np.load(fr.lin_file).astype(np.float32)
        else:
            L = np.stack([apply_curve(disp[..., c], *fr.curve[c]) for c in range(3)], -1).astype(np.float32)
        h, w = L.shape[:2]
        L -= np.stack([cv2.resize(_quad(fr.d.shape[:2], fr.sky[c]), (w, h), interpolation=cv2.INTER_LINEAR)
                       for c in range(3)], -1)
        L *= fr.gain
        if fr.anchor is not None:
            L += cv2.resize(fr.anchor, (w, h), interpolation=cv2.INTER_CUBIC)
        T = stretch(L, s0, white, PB.DOME_SKY)
        T[~fr.valid_full] = 0
        t8 = (T * 255 + 0.5).astype(np.uint8)
        name = f"{fr.content_id or hashlib.sha1(fr.path.encode()).hexdigest()}.png"     # lossless: it feeds the bake
        bgra = np.dstack([cv2.cvtColor(t8, cv2.COLOR_RGB2BGR), fr.valid_full.astype(np.uint8) * 255])   # alpha = coverage
        cv2.imencode(".png", bgra, [cv2.IMWRITE_PNG_COMPRESSION, 3])[1].tofile(str(TEX / name))
        keep.add(name)
        # hand-off: survey texture -> the album photo, 33 points per channel (sky_dome.js blends to it at the seam)
        tp, dp = _proxy(T, fr.k), _proxy(disp, fr.k)
        lut = []
        for c in range(3):
            xs = np.linspace(0, 1, 33)
            cv = fit_curve(tp[..., c][fr.valid], dp[..., c][fr.valid], bins=48)
            ys = apply_curve(xs, *cv) if cv else xs
            lut.append([int(np.clip(round(float(y) * 255), 0, 255)) for y in np.maximum.accumulate(ys)])
        fr.tex_p = tp
        fr.tex_q = (cv2.resize(T, (max(1, w // 4), max(1, h // 4)), interpolation=cv2.INTER_AREA) * 255 + 0.5).astype(np.uint8)
        index[fr.path] = {"file": name, "content_id": fr.content_id, "lut": lut, "kind": fr.f["kind"],
                          "linear": "spcc master" if fr.lin_file else ("median curve" if fr.f.get("median_curve") else "fitted"),
                          "gain": [round(float(x), 4) for x in fr.gain], "anchored": fr.path in anchored}
    for old in [*TEX.glob("*.png"), *TEX.glob("*.jpg")]:
        if old.name not in keep:
            old.unlink()

    wl(88, "measuring old vs new on held-out cells")
    rep = measure(F, pairs, PB)
    rep.update({"frames": len(F), "linear": nlin, "fitted": nfit, "anchored": len(anchored),
                "stretch": {"softness": s0, "white": white, "sky": PB.DOME_SKY, **look}, "seconds": round(time.time() - t0)})
    (OUT / "index.json").write_text(json.dumps({"made": time.strftime("%Y-%m-%d %H:%M"), "frames": index}, indent=1),
                                    encoding="utf-8")
    (OUT / "report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    wl(94, "previews")
    previews(F, PB)
    print(json.dumps({k: v for k, v in rep.items() if k != "pairs"}, indent=1), flush=True)
    wl(100, "survey textures ready")
    return 0


def photographed(disp: np.ndarray) -> np.ndarray:
    """The area a frame really covers. Black alone is not "never photographed": very dark sky has black pixels too, and
    taking them pixel by pixel punched see-through speckles into the sky (12-14, Cygnus). Only a solid black area counts:
    it survives a 9 px opening and is at least 0.02% of the frame (a mosaic's gap, a rotated canvas's corner)."""
    black = (disp.max(axis=2) <= 2.5 / 255).astype(np.uint8)
    solid = cv2.morphologyEx(black, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8), borderType=cv2.BORDER_REPLICATE)
    n, lab, st, _ = cv2.connectedComponentsWithStats(solid, connectivity=4)
    gap = np.isin(lab, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 2e-4 * black.size])
    return ~gap


def _today_one(f: dict) -> tuple:
    """One frame's texture exactly as the dome has drawn it since September, with its coverage as alpha."""
    import publish as PB
    from types import SimpleNamespace
    cv2.setNumThreads(2)
    disp = _load_photo(f["path"])
    valid = photographed(disp)
    T = old_texture(SimpleNamespace(path=f["path"], content_id=f["content_id"], valid_full=valid), PB)
    bgra = np.dstack([cv2.cvtColor((T * 255 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR), valid.astype(np.uint8) * 255])
    name = f"{f['content_id'] or hashlib.sha1(f['path'].encode()).hexdigest()}.png"     # lossless: it feeds the bake
    TEX.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", bgra, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tofile(str(TEX / name))
    return f["path"], {"file": name, "content_id": f["content_id"], "kind": f["kind"], "made_from": f["made_from"],
                       "tex": hashlib.sha1(bgra.tobytes()).hexdigest()[:16]}


def today_step() -> int:
    """The frames for the one picture, in TODAY'S look: the photo (or its GraXpert copy), its own sky surface taken off
    and its level matched to its neighbours (publish.flatten_for_dome + data/dome_levels.json).

    Why not the fitted survey below: measured on Cygnus 2026-12-14, on overlap cells its fits never saw, today's
    textures agree far better (brightness 0.38 vs 1.25 L, colour 1.06 vs 2.76, sky spread 0.28 vs 2.85), and by eye the
    survey turned whole frames green: only 50 of 301 frames have linear data, the rest were guessed through a median
    curve. `build --survey` keeps it for the day most masters are linear."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import inspect
    import publish as PB
    F = dome_frames()
    code = hashlib.sha1((inspect.getsource(PB.flatten_for_dome) + inspect.getsource(old_texture) + inspect.getsource(photographed)).encode()).hexdigest()[:8]
    bg, lv = _jl(ROOT / "data" / ".dome_bg" / "index.json"), _jl(ROOT / "data" / "dome_levels.json").get("frames") or {}
    was, index = _jl(OUT / "index.json").get("frames") or {}, {}
    for f in F:                                                # everything the texture is made from; unchanged = kept
        f["made_from"] = hashlib.sha1(json.dumps([code, f["content_id"], bg.get(f["path"]), lv.get(f["path"])],
                                                 sort_keys=True).encode()).hexdigest()[:16]
        e = was.get(f["path"]) or {}
        if e.get("made_from") == f["made_from"] and e.get("tex") and (TEX / e["file"]).exists():
            index[f["path"]] = e
    todo = [f for f in F if f["path"] not in index]
    print(f"{len(F)} dome frames: {len(index)} unchanged, {len(todo)} to make", flush=True)
    if todo:
        with ProcessPoolExecutor(3) as ex:
            for n, fut in enumerate(as_completed([ex.submit(_today_one, f) for f in todo]), 1):
                k, e = fut.result()
                index[k] = e
                if n % 10 == 0:
                    wl(100 * n / len(todo), f"frames {n}/{len(todo)}")
    keep = {e["file"] for e in index.values()}
    for old in TEX.glob("*.png"):
        if old.name not in keep:
            old.unlink()
    (OUT / "index.json").write_text(json.dumps({"made": time.strftime("%Y-%m-%d %H:%M:%S"), "look": "today",
                                                "frames": dict(sorted(index.items()))}, indent=1), encoding="utf-8")
    print(f"{len(index)} frames ready for the one picture", flush=True)
    return 0


def old_texture(fr: Frame, PB) -> np.ndarray:
    """What publish draws today: the photo (or its GraXpert copy), flattened with its neighbour level."""
    from PIL import Image
    bg = _jl(ROOT / "data" / ".dome_bg" / "index.json").get(fr.path) or {}
    src = ROOT / "data" / ".dome_bg" / bg["file"] if bg.get("file") and bg.get("content_id") == fr.content_id else ROOT / fr.path
    lv = (_jl(ROOT / "data" / "dome_levels.json").get("frames") or {}).get(fr.path)
    with Image.open(src) as im:
        full = im.convert("RGB")
    flat = PB.flatten_for_dome(full, np, cv2, level=lv)
    a = np.asarray(full, np.float32) / 255 if flat is None else np.clip(flat, 0, 1).astype(np.float32)
    a = a.copy()
    a[~fr.valid_full] = 0
    return a


def _lab(a: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(np.clip(a, 0, 1).astype(np.float32), cv2.COLOR_RGB2Lab)


def measure(F: list[Frame], pairs, PB) -> dict:
    """Where two frames overlap, how different do they LOOK (L*, and a*b* colour), old textures vs new, on the cells
    the fits never used. Plus the spread of sky levels across frames."""
    olds = {fr.path: fr.old_p for fr in F if hasattr(fr, "tex_p")}
    res = {"old": {"dL": [], "dC": []}, "new": {"dL": [], "dC": []}}
    per = []
    for i, j in pairs:
        a, b = F[i], F[j]
        if not (hasattr(a, "tex_p") and hasattr(b, "tex_p")):
            continue
        row = {"a": a.path, "b": b.path}
        for tag, ta, tb in (("old", olds[a.path], olds[b.path]), ("new", a.tex_p, b.tex_p)):
            la = _lab(cv2.medianBlur(ta.astype(np.float32), 5))
            lb, m = a.sample(b, _lab(cv2.medianBlur(tb.astype(np.float32), 5)))
            m &= ~a.fitcell
            if m.sum() < 100:
                break
            dL = float(np.median(np.abs(la[..., 0] - lb[..., 0])[m]))
            dC = float(np.median(np.hypot(la[..., 1] - lb[..., 1], la[..., 2] - lb[..., 2])[m]))
            res[tag]["dL"].append(dL); res[tag]["dC"].append(dC)
            row[tag] = [round(dL, 2), round(dC, 2)]
        if "new" in row:
            per.append(row)
    sky = {"old": [], "new": []}
    for fr in F:
        if hasattr(fr, "tex_p"):
            for tag, t in (("old", olds[fr.path]), ("new", fr.tex_p)):
                L = _lab(t)[..., 0][fr.valid]
                if L.size:
                    sky[tag].append(float(np.percentile(L, 20)))
    out = {"held_out": "fits used the even checkerboard cells; these numbers come from the odd ones",
           "pairs_measured": len(per), "pairs": per}
    for tag in ("old", "new"):
        out[tag] = {"overlap_L_median": round(float(np.median(res[tag]["dL"])), 2) if res[tag]["dL"] else None,
                    "overlap_L_p90": round(float(np.percentile(res[tag]["dL"], 90)), 2) if res[tag]["dL"] else None,
                    "overlap_colour_median": round(float(np.median(res[tag]["dC"])), 2) if res[tag]["dC"] else None,
                    "overlap_colour_p90": round(float(np.percentile(res[tag]["dC"], 90)), 2) if res[tag]["dC"] else None,
                    "sky_L_spread": round(float(np.std(sky[tag])), 2) if sky[tag] else None}
    return out


REGIONS = {"Cygnus": (310.0, 40.0, 16.0), "Scutum-Aquila": (279.0, -8.0, 18.0), "Orion": (84.0, 0.0, 14.0)}


def previews(F: list[Frame], PB) -> None:
    """Old | new composites of a few dense regions (depth-weighted, 12% feather like the dome)."""
    pv = OUT / "preview"
    pv.mkdir(parents=True, exist_ok=True)
    for name, (ra0, dec0, size) in REGIONS.items():
        N = 1400
        s = size / N
        w = {"crval": [ra0, dec0], "crpix": [N / 2 + 0.5, N / 2 + 0.5], "cd": [[-s, 0], [0, s]], "image_size": [N, N]}
        yy, xx = np.mgrid[0:N, 0:N].astype(np.float64)
        ra, dec = pix2sky(xx, yy, w)
        acc = {"old": np.zeros((N, N, 3)), "new": np.zeros((N, N, 3))}
        wt = {"old": np.zeros((N, N)), "new": np.zeros((N, N))}
        used = 0
        for fr in F:
            if not hasattr(fr, "tex_q"):
                continue
            x, y = sky2pix(ra, dec, fr.w)
            H, W = fr.shape
            inside = (x >= 0) & (y >= 0) & (x < W - 1) & (y < H - 1)
            if not inside.any():
                continue
            used += 1
            u, v = x / W, y / H
            e = np.clip(np.minimum(np.minimum(u, 1 - u), np.minimum(v, 1 - v)) / 0.12, 0, 1)
            fe = e * e * (3 - 2 * e) * depth_w(fr.f["depth"])
            for tag, q in (("old", fr.old_q), ("new", fr.tex_q)):
                sm = q.astype(np.float32) / 255
                px, py = (x * 0.25).astype(np.float32), (y * 0.25).astype(np.float32)
                val = cv2.remap(sm.astype(np.float32), px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                data = (val.max(-1) > 2.5 / 255) & inside
                ww = fe * data
                acc[tag] += val * ww[..., None]
                wt[tag] += ww
        if not used:
            continue
        tiles = []
        for tag in ("old", "new"):
            im = np.where(wt[tag][..., None] > 1e-6, acc[tag] / np.maximum(wt[tag], 1e-9)[..., None], 0)
            t8 = (np.clip(im, 0, 1) * 255).astype(np.uint8)
            cv2.putText(t8, f"{name}: {'today' if tag == 'old' else 'survey'}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4,
                        (230, 230, 230), 2, cv2.LINE_AA)
            tiles.append(t8)
        side = np.concatenate([tiles[0], np.full((N, 12, 3), 40, np.uint8), tiles[1]], 1)
        cv2.imencode(".jpg", cv2.cvtColor(side, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tofile(
            str(pv / f"{name}_today_vs_survey.jpg"))
        print(f"  preview {name}: {used} frames", flush=True)


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] not in ("linear", "build", "off"):
        print(__doc__)
        return 2
    if sys.argv[1] == "linear":
        only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
        return linear_step(only)
    if sys.argv[1] == "off":
        p = OUT / "index.json"
        if p.exists():
            p.replace(OUT / "index.off.json")
        print("survey textures off: publish draws the flattened photos again")
        return 0
    return build_step("--no-anchor" not in sys.argv) if "--survey" in sys.argv else today_step()


if __name__ == "__main__":
    raise SystemExit(main())
