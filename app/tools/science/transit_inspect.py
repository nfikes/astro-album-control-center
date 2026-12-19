"""Transit inspector: an on-demand video for checking a transit by eye.

Owner 2026-12-09: "Figure out the best way to display it so I can manually
inspect" and "an inspect button would be nice" (rendered on demand, kept).

Layout (768 x 522, H.264 MP4, one frame per sub step):
    target star | comparison star | change map         (same brightness scale)
    light curves: star (yellow), comparisons (blue), star / comparisons (white,
    thick = 5-min average), shaded transit window, green "now" line

Every frame is a 40 s rolling window (FRAME_S of the timelapse tool) that
slides ONE sub per frame.  The images are grey, 2 x 2 binned, dark sky, one
asinh setting for the whole video.  The change map compares each frame with
the frames OUTSIDE the transit window when there are enough of them
(baseline), otherwise with the night's median, and shows only changes beyond
3 sigma (blue = dimmer).  A red/blue pair on a star is a sub-pixel shift.

Usage:  python -m tools.science.transit_inspect <target> <sid> <date YYYY-MM-DD>
Output: data/science/inspect/<target>/<sid>_<date>.mp4 / .png / .json and a
        .status.json the app polls while it renders.
Never reads the site position (only the timelapse tool's whitelisted header keys).
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.science import transit_timelapse as T  # noqa: E402

OUT_DIR = T.DATA / "inspect"
PW, GAP, TOP = 240, 12, 22
W = 3 * PW + 4 * GAP
LCH = 244
H = TOP + PW + 8 + LCH + 8
YEL, GRN, CYA, WHT, GRY = (255, 214, 10), (48, 209, 88), (100, 210, 255), (235, 235, 235), (120, 120, 120)
MIN_BASELINE_FRAMES = 8


def _status(base: Path, **kw) -> None:
    kw.setdefault("updated", time.strftime("%Y-%m-%dT%H:%M:%S"))
    base.with_suffix(".status.json").write_text(json.dumps(kw), encoding="utf-8")


def _font(size: int):
    from PIL import ImageFont
    for f in ("C:/Windows/Fonts/consola.ttf", "/System/Library/Fonts/Menlo.ttc", "DejaVuSansMono.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _ffmpeg() -> str:
    import shutil
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def _lum_bin(a: np.ndarray) -> np.ndarray:
    lum = np.asarray(a, np.float64).mean(-1)
    h, w = lum.shape
    return lum[:h - h % 2, :w - w % 2].reshape(h // 2, 2, w // 2, 2).mean((1, 3))


def inspect(target: str, sid: str, date: str) -> Path:
    import cv2
    from PIL import Image, ImageDraw

    tl = T.TL_DIR / target / f"{T._safe_name(sid)}_{date}.json"
    doc = T._json(tl) or {}
    if not doc.get("window"):
        raise SystemExit(f"no timelapse sidecar {tl.name}; run transit_timelapse first")
    out_dir = OUT_DIR / target
    T.C._mkdir(out_dir)
    base = out_dir / f"{T._safe_name(sid)}_{date}"
    _status(base, state="running", pct=0, step="reading subs")

    win, tr = doc["window"], doc.get("transit") or {}
    w0 = T.to_local_naive(T.parse_iso(win["start_local"]))
    w1 = T.to_local_naive(T.parse_iso(win["end_local"]))
    subs = T.list_subs(target, w0, w1)
    try:
        star = T.lookup_star(target, sid)
    except SystemExit:
        s = doc.get("star") or {}
        star = {"sid": sid, "ra": float(s["ra"]), "dec": float(s["dec"]), "g": s.get("g"),
                "name": s.get("name") or f"Gaia DR3 {sid}"}
    comps = T.choose_comparisons(target, star, {str(sid)})
    if not comps:
        raise SystemExit("no comparison stars for this star")
    # The comparison picture shows the nearby star closest in brightness.
    best = min(comps, key=lambda q: float(q.get("dg") or 0) + 3 * float(q.get("sep") or 0))
    wcs = T.master_wcs(target)
    factors = T.master_colour_factors(target)
    rows = []
    for i, sub in enumerate(subs, 1):
        M = T.get_transform(target, sub)
        if M is None:
            continue
        try:
            r = T.process_sub(target, sub, M, star, comps, wcs, 96, factors)
            rc = T.process_sub(target, sub, M, best, [], wcs, 96, factors)
        except Exception as e:  # noqa: BLE001 — one bad sub must not stop the video
            print(f"  ! {sub.name}: {type(e).__name__}: {e}", flush=True)
            continue
        if r is not None and rc is not None:
            rows.append((r, rc))
        if i % max(1, len(subs) // 10) == 0:
            _status(base, state="running", pct=round(80 * i / max(len(subs), 1)), step=f"sub {i}/{len(subs)}")
    rows.sort(key=lambda x: x[0].mjd)
    exp = float(np.median([r.exptime for r, _ in rows])) if rows else 10.0
    k = max(1, int(math.ceil(T.FRAME_S / exp - 1e-6)))
    n = len(rows) - k + 1
    if n < 5:
        raise SystemExit(f"only {len(rows)} usable subs")

    tl_ = np.array([_lum_bin(r.linear) for r, _ in rows])
    cl_ = np.array([_lum_bin(c.linear) for _, c in rows])
    tf = np.array([r.star for r, _ in rows], float)
    cm = np.array([r.comps for r, _ in rows], float)
    cm = cm / np.nanmedian(cm, 0)
    cf = np.nanmedian(cm, 1)
    mjd = np.array([r.mjd for r, _ in rows])
    TL = np.array([tl_[i:i + k].mean(0) for i in range(n)])
    CL = np.array([cl_[i:i + k].mean(0) for i in range(n)])
    TF = np.array([np.nanmean(tf[i:i + k]) for i in range(n)])
    CF = np.array([np.nanmean(cf[i:i + k]) for i in range(n)])
    MJ = np.array([mjd[i:i + k].mean() for i in range(n)])
    TT = [rows[i + k // 2][0].time_local for i in range(n)]
    tp = 100 * TF / np.nanmedian(TF)
    cp = 100 * CF / np.nanmedian(CF)
    rp = 100 * (tp / cp) / np.nanmedian(tp / cp)
    step_s = float(np.median(np.diff(MJ))) * 86400.0 if n > 1 else exp
    win5 = max(3, int(round(300.0 / max(step_s, 1.0))))
    rsm = np.array([np.nanmedian(rp[max(0, q - win5 // 2): q + win5 // 2 + 1]) for q in range(n)])

    # one display setting for target and comparison (same absolute scale)
    hh, ww = TL.shape[1:]
    yy, xx = np.mgrid[:hh, :ww]
    sky = np.hypot(yy - hh / 2, xx - ww / 2) > 6
    skym = float(np.median(TL[:, sky]))
    sig = float(np.median([1.4826 * np.median(np.abs(f[sky] - np.median(f[sky]))) for f in TL]))
    black = skym - sig
    white = float(np.percentile(np.median(TL, 0), 99.9))
    xs = (skym - black) / max(white - black, 1e-12)
    soft = 1.0
    for _ in range(60):   # asinh softness so the sky sits at 8 % grey
        soft *= 1.25 if math.asinh(soft * xs) / math.asinh(soft) < 0.08 else 0.85

    def disp(f):
        x = np.clip((f - black) / max(white - black, 1e-12), 0, None)
        return np.clip(np.arcsinh(soft * x) / math.asinh(soft), 0, 1)

    ing, egr = tr.get("ingress_mjd"), tr.get("egress_mjd")
    TS = np.array([cv2.GaussianBlur(f.astype(np.float32), (0, 0), 1.2) for f in TL]).astype(np.float64)
    outside = np.ones(n, bool)
    if ing is not None and egr is not None:
        outside = (MJ < float(ing)) | (MJ > float(egr))
    if outside.sum() >= MIN_BASELINE_FRAMES:
        ref, ref_name = np.median(TS[outside], 0), "before/after"
    else:
        ref, ref_name = np.median(TS, 0), "night median"
    psig = 1.4826 * float(np.median(np.abs(TS - ref))) + 1e-12

    def diff_rgb(f):
        z = (f - ref) / psig
        z = np.where(np.abs(z) < 3.0, 0.0, np.clip(z / 8.0, -1, 1))
        r = np.where(z > 0, z, 0)
        b = np.where(z < 0, -z, 0)
        rgb = np.stack([0.15 + 0.85 * r - 0.15 * b, 0.15 - 0.15 * np.abs(z), 0.15 + 0.85 * b - 0.15 * r], -1)
        return (rgb.clip(0, 1) * 255).astype(np.uint8)

    f11, f12 = _font(11), _font(12)
    x0p, x1p = GAP + 46, W - GAP - 8
    y0p, y1p = TOP + PW + 8 + 44, H - 8 - 22
    lo = float(np.floor(np.nanmin([np.nanmin(tp), np.nanmin(cp), np.nanmin(rp)]) / 5) * 5)
    hi = float(np.ceil(np.nanmax([np.nanmax(tp), np.nanmax(cp), np.nanmax(rp)]) / 5) * 5)
    m0, m1 = float(MJ[0]), float(MJ[-1])
    X = lambda m: x0p + (m - m0) / max(m1 - m0, 1e-9) * (x1p - x0p)  # noqa: E731
    Y = lambda v: y1p - (v - lo) / max(hi - lo, 1e-9) * (y1p - y0p)  # noqa: E731
    c = PW // 2
    ra = int(round(float(doc.get("aperture_px") or 6) / 2 * PW / hh))
    gs = f"G {float(star['g']):.1f}" if star.get("g") is not None else ""
    gc = f"G {float(best['g']):.1f}" if best.get("g") is not None else ""
    heads = [f"Target star  {gs}", f"Comparison star  {gc}", f"Change vs {ref_name} (blue = dimmer)"]

    fps = 12
    mp4 = base.with_suffix(".mp4")
    tmp = base.with_name(base.name + ".part.mp4")
    p = subprocess.Popen([_ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                          "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264",
                          "-pix_fmt", "yuv420p", "-crf", "20", "-preset", "veryslow",
                          "-movflags", "+faststart", str(tmp)],
                         stdin=subprocess.PIPE, **({"creationflags": 0x08000000} if sys.platform == "win32" else {}))
    _status(base, state="running", pct=82, step="drawing frames")
    for i in range(n):
        im = Image.new("RGB", (W, H), (12, 12, 12))
        dr = ImageDraw.Draw(im, "RGBA")
        pans = [disp(TL[i]), disp(CL[i]), None]
        for j, h in enumerate(heads):
            x = GAP + j * (PW + GAP)
            if j < 2:
                tile = Image.fromarray((pans[j] * 255).astype(np.uint8)).resize((PW, PW), Image.BICUBIC).convert("RGB")
            else:
                tile = Image.fromarray(diff_rgb(TS[i])).resize((PW, PW), Image.BICUBIC)
            im.paste(tile, (x, TOP))
            dr.text((x, 5), h, fill=WHT, font=f12)
            dr.ellipse([x + c - ra, TOP + c - ra, x + c + ra, TOP + c + ra], outline=(255, 214, 10, 170))
            dr.ellipse([x + c - 2 * ra, TOP + c - 2 * ra, x + c + 2 * ra, TOP + c + 2 * ra], outline=(255, 255, 255, 70))
        info = [TT[i].strftime("%Y-%m-%d (%a) %H:%M:%S"), f"Frame {i + 1}/{n}  {T.FRAME_S:.0f} s",
                f"star {tp[i]:5.1f}%  comp {cp[i]:5.1f}%", f"star/comp {rp[i]:5.1f}%"]
        wbox = max(dr.textlength(s, font=f11) for s in info)
        dr.rectangle([GAP, TOP, GAP + wbox + 8, TOP + 4 + 13 * len(info)], fill=(0, 0, 0, 217))
        for q, s in enumerate(info):
            dr.text((GAP + 4, TOP + 2 + 13 * q), s, fill=YEL, font=f11)
        dr.text((GAP, TOP + PW + 10), f"Light curves  -  star (yellow), {len(comps)} comparison stars (blue), "
                "star / comparisons (white)", fill=WHT, font=f12)
        dr.text((GAP, TOP + PW + 24), "A real transit dips ONLY the white line (thick = 5-min average); cloud "
                "dips yellow and blue together. Shaded = transit window.", fill=GRY, font=f11)
        if ing is not None and egr is not None and float(egr) > m0 and float(ing) < m1:
            dr.rectangle([X(max(float(ing), m0)), y0p, X(min(float(egr), m1)), y1p], fill=(255, 214, 10, 28))
        for v in range(int(lo), int(hi) + 1, 5):
            dr.line([x0p, Y(v), x1p, Y(v)], fill=(60, 60, 60))
            dr.text((GAP, Y(v) - 6), f"{v:3d}%", fill=GRY, font=f11)
        for ser, col, wd in ((tp, YEL, 1), (cp, CYA, 1), (rp, (150, 150, 150), 1), (rsm, WHT, 3)):
            pts = [(X(MJ[q]), Y(ser[q])) for q in range(n) if np.isfinite(ser[q])]
            if len(pts) > 1:
                dr.line(pts, fill=col, width=wd)
        dr.line([X(MJ[i]), y0p, X(MJ[i]), y1p], fill=GRN, width=2)
        for frac in (0, 0.25, 0.5, 0.75, 1):
            m = m0 + frac * (m1 - m0)
            tt = TT[0] + timedelta(days=m - float(MJ[0]))
            dr.text((min(X(m) - 16, x1p - 34), y1p + 5), tt.strftime("%H:%M"), fill=GRY, font=f11)
        p.stdin.write(np.asarray(im, np.uint8).tobytes())
        if i == n // 2:
            im.save(base.with_suffix(".png"))
    p.stdin.close()
    p.wait()
    if p.returncode != 0 or not tmp.exists():
        raise SystemExit("ffmpeg failed")
    tmp.replace(mp4)
    meta = {"target": target, "sid": str(sid), "date": date, "file": mp4.name, "poster": base.with_suffix(".png").name,
            "frames": n, "fps": fps, "duration_s": round(n / fps, 1), "frame_s": T.FRAME_S,
            "width": W, "height": H, "size_bytes": mp4.stat().st_size, "n_subs": len(rows),
            "n_comparisons": len(comps), "reference": ref_name,
            "baseline_frames": int(outside.sum()) if ref_name == "before/after" else 0,
            "ratio_rms_pct": round(float(np.nanstd(rp)), 2),
            "made": time.strftime("%Y-%m-%dT%H:%M:%S")}
    base.with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    _status(base, state="done", pct=100, step="done", file=mp4.name)
    print(f"inspect {target} {sid} {date}: {n} frames, {mp4.stat().st_size // 1024} KB -> {mp4}", flush=True)
    return mp4


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Render the transit inspector video for one candidate/window.")
    ap.add_argument("target")
    ap.add_argument("sid")
    ap.add_argument("date", help="YYYY-MM-DD, as in the timelapse file name")
    a = ap.parse_args(argv)
    base = OUT_DIR / a.target / f"{T._safe_name(a.sid)}_{a.date}"
    try:
        inspect(a.target, a.sid, a.date)
        return 0
    except BaseException as e:  # noqa: BLE001 — the app must learn the run failed
        T.C._mkdir(base.parent)
        _status(base, state="failed", pct=0, step="failed", error=f"{type(e).__name__}: {e}"[:300])
        print(f"! inspect failed: {type(e).__name__}: {e}", flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
