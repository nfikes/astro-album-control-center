"""A video of every measured transit night, made by the app itself.

Owner 2026-12-17, on the WASP-93 b video: "trying to get the live view of the star would be great if we showed the
crosshair with the fully stacked image on the side. But also if we did some tactic to make the live view easier to see.
Then make the video more concise. I feel like this is something the APP could set up itself."

    python tools/science/transit_video.py --auto                    # every measured transit night lacking a fresh video
    python tools/science/transit_video.py --host WASP-93 --night 2026-12-16 [--filter IRCUT] [--force]
    python tools/science/transit_video.py --host WASP-93 --night 2026-12-16 --preview DIR   # stills only

Reads what tools/science/fields.py measured (data/science/fields/<host>/<night>_<filter>.json: every sub's brightness
against its comparison stars, the published transit window, the box-fit dip) and the subs themselves, found through
the dome's plate solves exactly as fields.py finds them. Each frame:
  - LIVE: the last 9 subs (about 3 minutes) averaged, each resampled through its own plate solve onto one north-up grid
    round the host, with a crosshair. Averaging is what makes a 20 s sub's star readable; one stretch, solved on the
    stack, for every frame, so a change of brightness is in the data and not in the stretch.
  - STACK: every sub of the night averaged, the same grid and crosshair.
  - the brightness predicted now and measured over the last 10 minutes, and the light curve as it builds.
Then one result card (the fit, the numbers that decide it) and a short end card. About 25 s, 1280 x 720, 24 fps.

Writes data/science/videos/<host>/<night>_<filter>.mp4 and data/science/videos/index.json (git-ignored per person).
Runs in the deposit's dome stage after fields.py. PRIVACY: no airmass, altitude or field-turn curve is drawn and no
sub header is printed.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
import os as _os_aw
import sys as _sys_aw
if _os_aw.path.join(str(ROOT), "tools") not in _sys_aw.path:
    _sys_aw.path.append(_os_aw.path.join(str(ROOT), "tools"))
from jsonfile import atomic_write_text  # noqa: E402 -- one crash-safe writer for data files (watertight 12-18)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.science import common as C  # noqa: E402
from tools.science import fields as F  # noqa: E402

CODE = "video-2"   # 2: the full stack small with a pink crosshair, a calmer frame (owner 12-17)
OUT = C.DATA / "videos"
FIELDS = C.DATA / "fields"
FPS, W, H = 24, 1280, 720
HALF = 36                     # crop half-width, binned px (73 px, about 9' across)
LIVE_N = 9                    # subs averaged in the live view (about 3 min at 21 s)
BIN_MIN = 10.0
PASS_S = 15.0                 # the night's pass lasts at most this long
MIN_IN, MIN_BASE = 20, 5      # a night needs this many subs in the crossing and in the baseline for a video
BG, PANEL, GRID = "#0b0d12", "#11141c", "#232838"
INK, MUTED = "#e0e7ff", "#94a3b8"
AMBER, BLUE, DOT, BINC = "#ffd60a", "#60a5fa", "#7c8aa3", "#f1f5f9"
PINK = "#ff4fc3"                 # the crosshair (owner 12-17: "showing the crosshair in pink")


def progress(pct: float, text: str) -> None:
    print(f"@@WL {pct:.0f} {text}", flush=True)


def low_priority() -> None:
    try:
        import psutil
        p = psutil.Process()
        p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    except Exception:
        pass


# ── the night ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def night_data(host: str, night: str, flt: str) -> dict:
    """The light curve fields.py measured, the predicted window and the subs it came from (matched by time)."""
    lc_path = FIELDS / host.replace(" ", "_") / f"{night}_{flt}.json"
    lc = C.read_json(lc_path)
    if not lc or not lc.get("ok"):
        raise SystemExit(f"{host} {night} {flt}: no measured light curve ({lc_path.name})")
    if not lc.get("predicted"):
        raise SystemExit(f"{host} {night} {flt}: no predicted transit in the night")
    pl = next(p for p in F.planets() if p["hostname"] == host)
    vis = F.visits(F.R.records(), [pl]).get((host, night, flt), [])
    sub_jd = np.array([F.sub_jd(r) for _, r in vis]) if vis else np.zeros(0)
    pts = [q for q in lc["points"] if q.get("rel") is not None]
    jd = np.array([q["jd"] for q in pts])
    rel = np.array([q["rel"] for q in pts], float)
    subs = []
    for t in jd:
        k = int(np.argmin(np.abs(sub_jd - t))) if len(sub_jd) else -1
        subs.append(vis[k] if k >= 0 and abs(sub_jd[k] - t) * 86400 < 3 else None)
    w = lc["predicted"][0]
    intr = (jd > w["ingress_jd"]) & (jd < w["egress_jd"])
    base = ~intr
    norm = np.nanmedian(rel[base]) if base.sum() >= MIN_BASE else np.nanmedian(rel)
    dev = 100.0 * (rel / norm - 1.0)
    day0 = math.floor(float(jd.mean()) - 0.5) + 0.5
    m = (jd - day0) * 1440.0
    c1, c4 = (w["ingress_jd"] - day0) * 1440.0, (w["egress_jd"] - day0) * 1440.0
    cad = float(np.median(np.diff(jd)) * 86400) if len(jd) > 2 else 21.0
    gaps = np.diff(jd) * 86400
    lost = float(np.round(gaps[gaps > 1.5 * cad] / cad - 1).sum()) if len(gaps) else 0.0
    bins = []
    for a in np.arange(m.min(), m.max() + BIN_MIN, BIN_MIN):
        k = (m >= a) & (m < a + BIN_MIN) & np.isfinite(dev)
        if k.sum() >= 5:
            bins.append((float(m[k].mean()), float(dev[k].mean()), float(dev[k].std(ddof=1) / math.sqrt(k.sum())),
                         float(m[k].max())))
    from astropy.time import Time
    k_r = float(pl.get("pl_ratror") or math.sqrt(max(float(lc.get("depth_published_pct") or 1.0), 0.01) / 100))
    return {"host": host, "planet": lc.get("planet") or pl.get("pl_name"), "night": night, "filter": flt,
            "lc": lc, "lc_path": lc_path, "pl": pl, "subs": subs, "m": m, "dev": dev, "c1": c1, "c4": c4, "k": k_r,
            "date": Time(day0 + 0.5, format="jd", scale="utc").datetime.strftime("%Y-%m-%d"),
            "dp": float(lc.get("depth_published_pct") or 0.0), "dm": lc.get("depth_measured_pct"),
            "de": lc.get("depth_err_pct"), "bins": np.array(bins) if bins else np.zeros((0, 4)),
            "sub_pct": float(np.nanstd(dev[base]) if base.sum() > 5 else np.nanstd(dev)),
            "base_before": float(max(0.0, c1 - m.min())), "base_after": float(max(0.0, m.max() - c4)),
            "n_in": int(intr.sum()), "n_base": int(base.sum()), "lost": lost, "possible": len(jd) + lost,
            "n_comp": int(lc.get("n_comparison") or 0)}


def model(d: dict, mins: np.ndarray, depth: float) -> np.ndarray:
    """A trapezoid at the published times: ingress and egress last T14 k/(1+k). Negative %, the star dims."""
    c1, c4 = d["c1"], d["c4"]
    tau = (c4 - c1) * d["k"] / (1 + d["k"])
    f = np.clip(np.minimum(mins - c1, c4 - mins) / max(tau, 1e-6), 0, 1)
    return -depth * f


def crops(d: dict) -> tuple[np.ndarray, np.ndarray]:
    """Every measured sub resampled through its own plate solve onto one north-up grid round the host (east left)."""
    import cv2
    pl = d["pl"]
    good = [s for s in d["subs"] if s is not None]
    if not good:
        raise SystemExit("no sub of this light curve is in the plate-solve records")
    co0 = np.asarray(good[len(good) // 2][1]["co"])
    scale = 1 / math.sqrt(abs(np.linalg.det(co0[1:3])))
    n = 2 * HALF + 1
    xi = -np.radians((np.arange(n) - HALF) * scale)[None, :].repeat(n, 0)
    eta = np.radians((HALF - np.arange(n)) * scale)[:, None].repeat(n, 1)
    a0, d0 = math.radians(pl["ra"]), math.radians(pl["dec"])
    den = math.cos(d0) - eta * math.sin(d0)
    ra_g = np.degrees(a0 + np.arctan2(xi, den))
    dec_g = np.degrees(np.arctan((math.sin(d0) + eta * math.cos(d0)) * np.cos(np.radians(ra_g) - a0) / den))
    out = np.full((len(d["subs"]), n, n, 3), np.nan, np.float32)
    for i, s in enumerate(d["subs"]):
        if s is None:
            continue
        path, r = s
        try:
            _, raw = F.R.read(path)
        except Exception:
            continue
        dd = raw.astype(np.float32)
        planes = (dd[0::2, 1::2], (dd[0::2, 0::2] + dd[1::2, 1::2]) / 2, dd[1::2, 0::2])
        x, y = F.sky2pix(np.asarray(r["co"]), r["ra0"], r["dec0"], ra_g.ravel(), dec_g.ravel())
        mx, my = x.reshape(n, n).astype(np.float32), y.reshape(n, n).astype(np.float32)
        for c in range(3):
            out[i, ..., c] = cv2.remap(planes[c], mx, my, cv2.INTER_LINEAR, borderValue=float(np.median(planes[c])))
        if i % 25 == 0:
            progress(5 + 35 * i / len(d["subs"]), f"{d['host']}: star crop {i}/{len(d['subs'])}")
    ok = np.isfinite(out).all(axis=(1, 2, 3))
    return out, ok


def field_stack(d: dict, step: int = 2) -> tuple[np.ndarray, tuple[float, float], float]:
    """The whole field, every sub averaged on one north-up grid round the host (owner 12-17: "I want the full 300+ sub
    stack as the full image"). Each sub counts only where its own frame covers the grid (the alt-az field turns, so the
    edges are ragged); the grid is cropped to where at least half the subs overlap. Returns the linear RGB image, the
    host's pixel (x, y) in it and arcseconds per pixel."""
    import cv2
    pl = d["pl"]
    good = [s for s in d["subs"] if s is not None]
    co0 = np.asarray(good[len(good) // 2][1]["co"])
    scale = step / math.sqrt(abs(np.linalg.det(co0[1:3])))               # degrees per grid pixel
    half = int(math.hypot(F.R.W2, F.R.H2) / 2 / step) + 4                  # holds the frame at any turn
    n = 2 * half + 1
    xi = -np.radians((np.arange(n) - half) * scale)[None, :].repeat(n, 0)
    eta = np.radians((half - np.arange(n)) * scale)[:, None].repeat(n, 1)
    a0, d0 = math.radians(pl["ra"]), math.radians(pl["dec"])
    den = math.cos(d0) - eta * math.sin(d0)
    ra_g = np.degrees(a0 + np.arctan2(xi, den)).ravel()
    dec_g = np.degrees(np.arctan((math.sin(d0) + eta * math.cos(d0)) * np.cos(np.radians(ra_g.reshape(n, n)) - a0) / den)).ravel()
    acc = np.zeros((n, n, 3), np.float64)
    cnt = np.zeros((n, n), np.float64)
    for i, (path, r) in enumerate(good):
        try:
            _, raw = F.R.read(path)
        except Exception:
            continue
        dd = raw.astype(np.float32)
        planes = (dd[0::2, 1::2], (dd[0::2, 0::2] + dd[1::2, 1::2]) / 2, dd[1::2, 0::2])
        x, y = F.sky2pix(np.asarray(r["co"]), r["ra0"], r["dec0"], ra_g, dec_g)
        mx, my = x.reshape(n, n).astype(np.float32), y.reshape(n, n).astype(np.float32)
        cover = (mx > 2) & (mx < F.R.W2 - 3) & (my > 2) & (my < F.R.H2 - 3)
        for c in range(3):
            v = cv2.remap(planes[c], mx, my, cv2.INTER_LINEAR, borderValue=0.0)
            acc[..., c] += np.where(cover, v - np.median(planes[c]), 0.0)       # sky-subtracted, so edges blend
        cnt += cover
        if i % 25 == 0:
            progress(40 + 10 * i / len(good), f"{d['host']}: full field {i}/{len(good)}")
    img = acc / np.maximum(cnt, 1)[..., None]
    keep = cnt >= 0.5 * len(good)
    ys, xs = np.where(keep)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    img = np.where(keep[..., None], img, np.nan)[y0:y1, x0:x1]
    return img, (half - x0, half - y0), scale * 3600


def field_rgb(img: np.ndarray, soft: float = 0.03) -> np.ndarray:
    """The field stretched for the eye: sky to black, the 99.9th percentile to white; uncovered corners black."""
    v = np.nan_to_num(img, nan=0.0)
    flat = img[np.isfinite(img[..., 0])].reshape(-1, 3)
    black = np.median(flat, 0)
    mad = np.median(np.abs(flat - black), 0)
    gain = np.median(mad) / np.maximum(mad, 1e-6)
    white = float(np.percentile(((flat - black) * gain).mean(1), 99.9))
    out = np.clip(np.arcsinh(np.clip((v - black) * gain, 0, None) / (white * soft)) / np.arcsinh(1 / soft), 0, 1)
    out[~np.isfinite(img[..., 0])] = 0
    return out


def field_still(d: dict, rgb: np.ndarray, host_xy: tuple[float, float], arcsec: float, path: Path) -> None:
    """The full stack as a still, the host under a pink crosshair, with a scale bar and north."""
    from PIL import Image, ImageDraw, ImageFont
    im = Image.fromarray((rgb * 255).astype(np.uint8))
    dr = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("segoeui.ttf", max(14, im.width // 45))
    except OSError:
        font = ImageFont.load_default()
    x, y = host_xy
    gap, arm = max(6, im.width // 90), max(14, im.width // 30)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        dr.line([x + dx * gap, y + dy * gap, x + dx * (gap + arm), y + dy * (gap + arm)], fill=PINK, width=max(2, im.width // 400))
    dr.text((x + gap + 4, y - gap - arm // 2 - font.size), d["host"], fill=PINK, font=font)
    bar = 30 * 60 / arcsec
    dr.line([20, im.height - 24, 20 + bar, im.height - 24], fill=(230, 230, 230), width=3)
    dr.text((20, im.height - 30 - font.size), "30'", fill=(230, 230, 230), font=font)
    dr.text((im.width - 16, 12), f"{len([s for s in d['subs'] if s])} subs stacked   N up, E left", fill=(230, 230, 230),
            font=font, anchor="ra")
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path, quality=92)


def stretch_of(stack: np.ndarray, soft: float) -> tuple:
    flat = stack.reshape(-1, 3)
    black = np.median(flat, 0)
    mad = np.median(np.abs(flat - black), 0)
    gain = np.median(mad) / np.maximum(mad, 1e-6)
    white = float(np.percentile(((flat - black) * gain).mean(1), 99.9))
    return black, gain, white, soft


def stretched(img: np.ndarray, st: tuple) -> np.ndarray:
    black, gain, white, soft = st
    v = np.nan_to_num((img - black) * gain)
    return np.clip(np.arcsinh(np.clip(v, 0, None) / (white * soft)) / np.arcsinh(1 / soft), 0, 1)


def live_frames(raw: np.ndarray, ok: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The live view: the last LIVE_N subs averaged, one stretch from the stack for every frame; and the stack."""
    stack = np.nanmean(raw[ok], 0)
    st = stretch_of(stack, 0.05)
    csum = np.cumsum(np.where(ok[:, None, None, None], np.nan_to_num(raw), 0), 0)
    cnt = np.cumsum(ok)
    out = np.zeros_like(raw)
    for i in range(len(raw)):
        j = max(-1, i - LIVE_N)
        nsub = cnt[i] - (cnt[j] if j >= 0 else 0)
        if nsub == 0:
            out[i] = out[i - 1] if i else 0
            continue
        mean = (csum[i] - (csum[j] if j >= 0 else 0)) / nsub
        out[i] = stretched(mean, st)
    return out, stretched(stack, stretch_of(stack, 0.02))


# ── drawing ───────────────────────────────────────────────────────────────────────────────────────────────────────────
def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID, "font.size": 12})
    return plt, plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)


def grab(fig) -> np.ndarray:
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def hhmm(ax) -> None:
    from matplotlib.ticker import FuncFormatter, MultipleLocator
    ax.xaxis.set_major_locator(MultipleLocator(30))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v // 60) % 24:02d}:{int(v % 60):02d}"))


def style(ax, title: str = "") -> None:
    ax.set_facecolor(PANEL)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_color(GRID)
    if title:
        ax.set_title(title, loc="left", color=INK, fontsize=12, pad=5)


def crosshair(ax, x: float, y: float, gap: float = 4.0, arm: float = 9.0, label: str | None = None, lw: float = 1.8) -> None:
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        ax.plot([x + dx * gap, x + dx * (gap + arm)], [y + dy * gap, y + dy * (gap + arm)], color=PINK, lw=lw)
    if label:
        ax.text(x + gap + 1.5, y - gap - 2.5, label, color=PINK, fontsize=11)


def ylims(d: dict) -> tuple[float, float]:
    lo = -(max(d["dp"], 1.0) + 3.0)
    if len(d["bins"]):
        lo = min(lo, float((d["bins"][:, 1] - d["bins"][:, 2]).min()) - 0.3)
    return lo, max(d["dp"], 1.0) + 2.0


class Pass:
    """Owner 12-17: "That view is busy" -- the live star (big, pink crosshair), the full stack small beside it, the
    brightness predicted now against what the last 10 minutes measured, and the light curve as it builds."""

    def __init__(self, d: dict, live: np.ndarray, field: np.ndarray, host_xy: tuple[float, float]):
        plt, fig = figure()
        self.plt, self.fig, self.d, self.live = plt, fig, d, live
        m, md = d["m"], np.linspace(d["m"].min() - 5, d["m"].max() + 5, 1500)
        fig.text(0.03, 0.94, f"{d['planet']} transit   ·   {d['date']} UTC", fontsize=17, weight="bold", color=INK)
        a_live = fig.add_axes([0.03, 0.315, 0.332, 0.59])
        self.im = a_live.imshow(live[0], interpolation="bicubic")
        a_live.set_axis_off()
        crosshair(a_live, HALF, HALF, gap=4, arm=8, lw=2.2)
        fig.text(0.03, 0.29, f"live: the last {LIVE_N} subs averaged", fontsize=11, color=MUTED)
        hf = min(0.405, 0.25 * W * field.shape[0] / field.shape[1] / H)      # the box takes the field's own shape
        a_f = fig.add_axes([0.39, 0.905 - hf, 0.25, hf])
        a_f.imshow(field, interpolation="antialiased")
        a_f.set_axis_off()
        sc = field.shape[1] / 300.0
        crosshair(a_f, host_xy[0], host_xy[1], gap=9 * sc, arm=22 * sc, lw=1.8)
        fig.text(0.39, 0.905 - hf - 0.035, f"all {len(m)} subs stacked", fontsize=11, color=MUTED)
        self.phase = fig.text(0.67, 0.84, "", fontsize=17, weight="bold")
        self.clock = fig.text(0.67, 0.785, "", fontsize=14, color=INK, family="Consolas")
        fig.text(0.67, 0.68, "predicted now", fontsize=12, color=MUTED)
        self.pred = fig.text(0.67, 0.615, "", fontsize=30, weight="bold", color=AMBER)
        fig.text(0.67, 0.53, "measured, last 10 min", fontsize=12, color=MUTED)
        self.meas = fig.text(0.67, 0.465, "", fontsize=30, weight="bold", color=BINC)
        ax = fig.add_axes([0.06, 0.07, 0.915, 0.19])
        style(ax)
        hhmm(ax)
        ax.set_ylabel("brightness, %")
        self.ylo, self.yhi = ylims(d)
        ax.set_xlim(md[0], md[-1])
        ax.set_ylim(self.ylo, self.yhi)
        ax.axvspan(d["c1"], d["c4"], color=AMBER, alpha=0.05, lw=0)
        ax.plot(md, model(d, md, d["dp"]), color=AMBER, lw=2, ls=(0, (5, 3)))
        ax.text(d["c1"] + 2, self.yhi - 0.25, f"predicted dip {d['dp']:.2f} %", color=AMBER, fontsize=10.5, va="top")
        self.dots, = ax.plot([], [], "o", ms=2.6, color=DOT, alpha=0.6, mec="none")
        self.cur = ax.axvline(m[0], color=INK, lw=1, alpha=0.35)
        self.bars = []
        for bx, by, be, bend in d["bins"]:
            eb = ax.errorbar([bx], [by], yerr=[be], fmt="o", ms=7, color=BINC, ecolor=BINC, elinewidth=1.6, capsize=0,
                             mec=BG, mew=1.3)
            self.bars.append((bend, eb))

    def phase_of(self, mi: float) -> tuple[str, str]:
        d = self.d
        if mi < d["c1"]:
            return "BEFORE THE TRANSIT", MUTED
        if mi <= d["c4"]:
            return "PLANET CROSSING (PREDICTED)", AMBER
        return "AFTER THE TRANSIT", MUTED

    def frame(self, i: int) -> np.ndarray:
        d = self.d
        m, dev = d["m"], d["dev"]
        mi = float(m[i])
        self.im.set_data(self.live[i])
        self.dots.set_data(m[: i + 1], dev[: i + 1])          # a sub off the scale is simply not drawn
        self.cur.set_xdata([mi, mi])
        for bend, eb in self.bars:
            vis = bend <= mi
            for art in eb.lines[0:1] + tuple(eb.lines[2]):
                art.set_visible(vis)
        ph, col = self.phase_of(mi)
        h, mn = divmod(mi, 60)
        self.phase.set_text(ph)
        self.phase.set_color(col)
        self.clock.set_text(f"{int(h) % 24:02d}:{int(mn):02d}:{int((mn % 1) * 60):02d} UTC   sub {i + 1}/{len(m)}")
        self.pred.set_text(f"{float(model(d, np.array([mi]), d['dp'])[0]):+.2f} %")
        k = (m > mi - BIN_MIN) & (m <= mi) & np.isfinite(dev)
        if k.sum() >= 3:
            self.meas.set_text(f"{dev[k].mean():+.1f} ± {dev[k].std(ddof=1) / math.sqrt(k.sum()):.1f} %")
        return grab(self.fig)


def verdict(d: dict) -> tuple[str, str, bool]:
    dm, de, dp = d["dm"], d["de"], d["dp"]
    if dm is None or not de:
        return "No dip measured: too few subs in the crossing or in the baseline.", "", False
    sig = dm / de
    z = (dp - dm) / de
    if sig >= 3:
        a = f"Detected: the star dimmed by {dm:.2f} ± {de:.2f} % ({sig:.1f}σ)."
    elif sig >= 2:
        a = f"A hint of the dip: {dm:.2f} ± {de:.2f} % ({sig:.1f}σ), short of a detection."
    else:
        a = f"Not detected: {dm:.2f} ± {de:.2f} % ({sig:.1f}σ). The noise is as large as the dip."
    if abs(z) < 2:
        b = (f"The published {dp:.2f} % dip is {abs(z):.1f}σ away: " + ("they agree." if sig >= 2 else
             "this night can neither confirm it nor rule it out."))
    else:
        b = f"The published {dp:.2f} % dip is {abs(z):.1f}σ away: check the timing and the comparison stars."
    return a, b, sig >= 3


def result_frame(d: dict) -> np.ndarray:
    plt, fig = figure()
    a, b, _ = verdict(d)
    fig.text(0.04, 0.915, "The result", fontsize=24, weight="bold", color=INK)
    ax = fig.add_axes([0.06, 0.30, 0.56, 0.55])
    style(ax, "10-minute averages against the predicted dip")
    hhmm(ax)
    ax.set_ylabel("brightness, %")
    md = np.linspace(d["m"].min() - 5, d["m"].max() + 5, 1500)
    ax.axvspan(d["c1"], d["c4"], color=AMBER, alpha=0.05, lw=0)
    if d["dm"] is not None and d["de"]:
        ax.fill_between(md, model(d, md, d["dm"] - d["de"]), model(d, md, d["dm"] + d["de"]), color=BLUE, alpha=0.2, lw=0,
                        label="measured ±1σ")
        ax.plot(md, model(d, md, d["dm"]), color=BLUE, lw=2, label=f"measured {d['dm']:.2f} %")
    ax.plot(md, model(d, md, d["dp"]), color=AMBER, lw=2, ls=(0, (5, 3)), label=f"predicted {d['dp']:.2f} %")
    bb = d["bins"]
    if len(bb):
        ax.errorbar(bb[:, 0], bb[:, 1], yerr=bb[:, 2], fmt="o", ms=7, color=BINC, ecolor=BINC, elinewidth=1.6,
                    capsize=0, mec=BG, mew=1.3)
    ax.set_xlim(md[0], md[-1])
    ax.set_ylim(*ylims(d))
    ax.legend(loc="lower right", frameon=False, fontsize=10.5, labelcolor=INK, ncol=3)
    tiles = [(f"{d['dp']:.2f} %", "the dip we look for", AMBER),
             (f"{d['sub_pct']:.1f} %", "scatter of one 20 s sub", INK),
             (f"{d['base_before']:.0f} + {d['base_after']:.0f} min", "baseline before + after", INK),
             (f"{100 * d['lost'] / max(d['possible'], 1):.0f} %", "of the subs lost in gaps", INK)]
    for k, (big, small, col) in enumerate(tiles):
        y = 0.75 - k * 0.15
        fig.patches.append(plt.Rectangle((0.66, y), 0.30, 0.125, transform=fig.transFigure, color=PANEL, zorder=0))
        fig.text(0.675, y + 0.055, big, fontsize=22, weight="bold", color=col)
        fig.text(0.675, y + 0.017, small, fontsize=11, color=MUTED)
    fig.text(0.04, 0.17, a, fontsize=16, color=INK)
    fig.text(0.04, 0.105, b, fontsize=14, color=INK)
    fig.text(0.04, 0.04, "Box fit at the published times (BJD_TDB), green channel, the night's comparison stars; "
                         "no airmass is drawn.", fontsize=10.5, color=MUTED)
    img = grab(fig)
    plt.close(fig)
    return img


def end_frame(d: dict) -> np.ndarray:
    plt, fig = figure()
    _, _, detected = verdict(d)
    title = "The planet crossed its star" if detected else "Finding an exoplanet is hard"
    fig.text(0.5, 0.72, title, fontsize=34, weight="bold", color=INK, ha="center")
    fig.text(0.5, 0.61, f"{d['planet']} blocks about {d['dp']:.1f} % of its star's light.", fontsize=16, color=INK,
             ha="center")
    tips = []
    if min(d["base_before"], d["base_after"]) < 45:
        tips.append("an hour of baseline each side")
    if d["lost"] / max(d["possible"], 1) > 0.15:
        tips.append("photometry mode (no dithering)")
    tips.append("several transits averaged")
    fig.text(0.5, 0.45, "Next time:  " + "   ·   ".join(tips), fontsize=15, color=AMBER, ha="center")
    fig.text(0.5, 0.12, "made by Astro Album Control Center from the night's own subs", fontsize=11, color=MUTED,
             ha="center")
    img = grab(fig)
    plt.close(fig)
    return img


class Writer:
    def __init__(self, path: Path):
        import imageio_ffmpeg
        path.parent.mkdir(parents=True, exist_ok=True)
        self.tmp = path.with_suffix(".part.mp4")
        cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "22",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.tmp)]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, creationflags=0x08000000 if os.name == "nt" else 0)
        self.path, self.n, self.last = path, 0, None

    def put(self, img: np.ndarray, times: int = 1) -> None:
        b = img.tobytes()
        for _ in range(times):
            self.p.stdin.write(b)
        self.n += times
        self.last = img

    def fade_to(self, img: np.ndarray, frames: int = 8) -> None:
        if self.last is not None:
            a = self.last.astype(np.float32)
            for k in range(1, frames + 1):
                w = k / (frames + 1)
                self.put((a * (1 - w) + img.astype(np.float32) * w).astype(np.uint8))
        self.put(img)

    def close(self) -> int:
        self.p.stdin.close()
        rc = self.p.wait()
        if rc == 0 and self.tmp.exists():
            os.replace(self.tmp, self.path)
        return rc


# ── one night, all nights ─────────────────────────────────────────────────────────────────────────────────────────────
def make(host: str, night: str, flt: str, preview: Path | None = None) -> dict:
    d = night_data(host, night, flt)
    raw, ok = crops(d)
    live, _ = live_frames(raw, ok)
    field_lin, host_xy, arcsec = field_stack(d, step=1)                 # full resolution for the still
    field = field_rgb(field_lin)
    still = OUT / host.replace(" ", "_") / f"{night}_{flt}_field.jpg"
    field_still(d, field, host_xy, arcsec, still if not preview else preview / "field.jpg")
    import cv2
    f_small = max(1, field.shape[1] // 640)                              # the inset is small: draw it from 640 px
    inset = cv2.resize(field, (field.shape[1] // f_small, field.shape[0] // f_small), interpolation=cv2.INTER_AREA)
    ps = Pass(d, live, inset, (host_xy[0] / f_small, host_xy[1] / f_small))
    res_img, end_img = result_frame(d), end_frame(d)
    n = len(d["m"])
    if preview:
        from PIL import Image
        preview.mkdir(parents=True, exist_ok=True)
        for i in (n // 8, n // 2, n - 3):
            Image.fromarray(ps.frame(i)).save(preview / f"pass_{i:03d}.png")
        Image.fromarray(res_img).save(preview / "result.png")
        Image.fromarray(end_img).save(preview / "end.png")
        return {"preview": str(preview)}
    out = OUT / host.replace(" ", "_") / f"{night}_{flt}.mp4"
    wr = Writer(out)
    idx = np.unique(np.linspace(0, n - 1, min(n, int(PASS_S * FPS))).round().astype(int))
    first = ps.frame(int(idx[0]))
    wr.put(first, FPS)                                  # a second to take in the layout
    for q, i in enumerate(idx[1:], 1):
        wr.put(ps.frame(int(i)))
        if q % 30 == 0:
            progress(45 + 45 * q / len(idx), f"{host}: video {q}/{len(idx)}")
    wr.put(wr.last, FPS)
    wr.fade_to(res_img)
    wr.put(res_img, 6 * FPS)
    wr.fade_to(end_img)
    wr.put(end_img, 3 * FPS)
    rc = wr.close()
    a, b, detected = verdict(d)
    return {"host": host, "planet": d["planet"], "night": night, "filter": flt, "ok": rc == 0 and out.exists(),
            "file": str(out.relative_to(ROOT)).replace("\\", "/"), "seconds": round(wr.n / FPS, 1),
            "field_image": str(still.relative_to(ROOT)).replace("\\", "/"),
            "bytes": out.stat().st_size if out.exists() else 0, "verdict": a, "published": b, "detected": detected,
            "depth_measured_pct": d["dm"], "depth_err_pct": d["de"], "depth_published_pct": d["dp"],
            "light_curve": str(d["lc_path"].relative_to(ROOT)).replace("\\", "/"), "lc_made": d["lc"].get("made"),
            "made": time.strftime("%Y-%m-%d %H:%M"), "code": CODE}


def wanted() -> list[tuple[str, str, str, Path]]:
    """Every measured night with enough of a crossing and a baseline for a video."""
    index = C.read_json(FIELDS / "index.json") or {}
    out = []
    for key, r in sorted((index.get("results") or {}).items()):
        f = ROOT / r["file"] if r.get("file") else None
        lc = C.read_json(f) if f and f.exists() else None
        if not r.get("ok") or not lc or (lc.get("in_transit_subs") or 0) < MIN_IN or (lc.get("baseline_subs") or 0) < MIN_BASE:
            continue
        out.append((r["host"], r["night"], r["filter"], f))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--auto", action="store_true")
    ap.add_argument("--host")
    ap.add_argument("--night")
    ap.add_argument("--filter", default="IRCUT")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--preview")
    a = ap.parse_args()
    low_priority()
    if a.preview:
        print(make(a.host, a.night, a.filter, Path(a.preview)))
        return 0
    todo = wanted() if a.auto else [(a.host, a.night, a.filter, FIELDS / a.host.replace(" ", "_") / f"{a.night}_{a.filter}.json")]
    index = C.read_json(OUT / "index.json") or {"videos": {}}
    fails = 0
    for host, night, flt, lc_file in todo:
        key = f"{host}/{night}_{flt}"
        old = index["videos"].get(key) or {}
        mp4 = ROOT / old["file"] if old.get("file") else None
        fresh = (mp4 is not None and mp4.exists() and old.get("code") == CODE
                 and mp4.stat().st_mtime >= lc_file.stat().st_mtime)
        if fresh and not a.force:
            print(f"{key}: video current")
            continue
        try:
            res = make(host, night, flt)
        except SystemExit as e:
            print(f"{key}: {e}")
            fails += 1
            continue
        index["videos"][key] = res
        index["made"] = time.strftime("%Y-%m-%d %H:%M")
        OUT.mkdir(parents=True, exist_ok=True)
        atomic_write_text((OUT / "index.json"), json.dumps(index, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{key}: {res['file']} {res['seconds']} s, {res['bytes'] / 1e6:.1f} MB -- {res['verdict']}", flush=True)
        fails += 0 if res["ok"] else 1
    if a.auto and not todo:
        print("no measured transit night has enough of the crossing and a baseline for a video")
    progress(100, "transit videos done")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
