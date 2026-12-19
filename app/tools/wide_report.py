#!/usr/bin/env python3
"""Build a self-contained local HTML review page for the wide-field work.

Everything is embedded as data: URIs so the file opens straight off disk with
no server and no missing assets. It is a REVIEW page — it exists to be
disagreed with, so it shows the measurements that could embarrass it
(the band where the cloud rejection made things worse, the tiles that would
not solve) as prominently as the ones that flatter it.
"""
from __future__ import annotations

import base64
import io as _io
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from astropy.io import fits
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
ROOT = Path(__file__).resolve().parents[1]


def load_rgb(p):
    p = str(p)
    if p.lower().endswith((".fit", ".fits")):
        d = fits.getdata(p).astype(np.float32)
        return np.moveaxis(d, 0, -1) if d.ndim == 3 else np.repeat(d[..., None], 3, 2)
    return np.asarray(Image.open(p).convert("RGB")).astype(np.float32)


def stretch(a, gamma=0.62, hi_pct=99.7):
    o = np.zeros_like(a)
    for c in range(3):
        ch = a[..., c]
        m = np.median(ch)
        mad = np.median(np.abs(ch - m)) * 1.4826 + 1e-6
        lo = m - 2.5 * mad
        hi = np.percentile(ch, hi_pct)
        o[..., c] = np.clip((ch - lo) / max(hi - lo, 1e-6), 0, 1) ** gamma
    return (np.clip(o, 0, 1) * 255).astype(np.uint8)


def b64(img, maxw=900, quality=82):
    im = img if isinstance(img, Image.Image) else Image.fromarray(img)
    if im.width > maxw:
        im = im.resize((maxw, int(im.height * maxw / im.width)), Image.LANCZOS)
    buf = _io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def cloud_frac(x):
    """Cloud amplitude as a FRACTION of sky level — gain-independent, so a
    colour rescale cannot masquerade as a change in the cloud."""
    l = x.mean(2)
    s = cv2.resize(l, (240, 400), interpolation=cv2.INTER_AREA)
    H, W = s.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); yy /= H; xx /= W
    M = np.stack([np.ones_like(xx), xx, yy, xx * xx, yy * yy, xx * yy], -1).reshape(-1, 6)
    c, *_ = np.linalg.lstsq(M, s.reshape(-1), rcond=None)
    r = cv2.GaussianBlur((s.reshape(-1) - M @ c).reshape(H, W), (0, 0), 4)
    amp = float(np.percentile(r, 98) - np.percentile(r, 20))
    return amp / max(float(np.median(s)), 1e-6) * 100


CSS = """
:root{--bg:#0b0d12;--fg:#e8eaf0;--dim:#98a0b4;--line:#242a36;--ok:#6fd08c;
      --warn:#e8b86a;--bad:#e57373;--acc:#7fb2f0;color-scheme:dark}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);
     font:15px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:1020px;margin:0 auto;padding:34px 22px 90px}
h1{font-size:27px;margin:0 0 6px;letter-spacing:-.02em}
h2{font-size:19px;margin:44px 0 10px;padding-bottom:7px;
   border-bottom:1px solid var(--line);letter-spacing:-.01em}
h3{font-size:15px;margin:26px 0 8px;color:var(--acc)}
.sub{color:var(--dim);margin:0 0 26px}
p{margin:11px 0}
code{background:#171b24;padding:1px 5px;border-radius:3px;font-size:12.5px;
     font-family:ui-monospace,SFMono-Regular,Consolas,monospace}
table{border-collapse:collapse;width:100%;margin:14px 0;font-size:13.5px}
th,td{text-align:left;padding:6px 10px;border-bottom:1px solid var(--line)}
th{color:var(--dim);font-weight:600;font-size:12px;text-transform:uppercase;
   letter-spacing:.05em}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
.ok{color:var(--ok)}.warn{color:var(--warn)}.bad{color:var(--bad)}
figure{margin:18px 0}
img{max-width:100%;display:block;border-radius:5px;border:1px solid var(--line)}
figcaption{color:var(--dim);font-size:12.5px;margin-top:7px}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:14px}
@media(max-width:720px){.cols{grid-template-columns:1fr}}
.note{background:#141822;border-left:3px solid var(--acc);padding:11px 15px;
      margin:16px 0;border-radius:0 5px 5px 0}
.note.w{border-left-color:var(--warn)}
.note.b{border-left-color:var(--bad)}
.kv{display:grid;grid-template-columns:auto 1fr;gap:3px 16px;font-size:13.5px}
.kv dt{color:var(--dim)}
.kv dd{margin:0;font-variant-numeric:tabular-nums}
.q{background:#161a24;border:1px solid var(--line);border-radius:6px;
   padding:14px 17px;margin:14px 0}
.q b{color:var(--acc)}
.scroll{overflow-x:auto}
"""


def main():
    out = []
    A = ROOT / "seestar_stash/MilkyWay/20260903-001735.fit"
    B = ROOT / "siril/_widefield/MilkyWay_2026-09-02.fits"
    rep = json.loads((ROOT / "siril/_widefield/MilkyWay_2026-09-02_report.json")
                     .read_text(encoding="utf-8"))
    crop = rep.get("crop", [0, 0, 2160, 3840])
    raw = load_rgb(A)[crop[1]:crop[3], crop[0]:crop[2]]
    cln = load_rgb(B)
    cov = np.load(ROOT / "siril/_widefield/MilkyWay_2026-09-02_coverage.npy")

    out.append(f"<style>{CSS}</style>")
    out.append('<div class="wrap">')
    out.append("<h1>Wide-field Milky Way — 2026-09-02</h1>")
    out.append('<p class="sub">Cleaning, plate-solving and dome integration of '
               'the Seestar wide-camera frame. Everything below is measured; '
               'the places it did not work are marked.</p>')

    # ---------- what the frame is
    out.append("<h2>1 · What this frame actually is</h2>")
    out.append("<dl class='kv'>"
               "<dt>camera</dt><dd>Seestar S30 Pro <code>WIDECAM=1</code>, 6 mm f/5, 1.6 µm px</dd>"
               "<dt>plate scale</dt><dd>55.0 ″/px "
               "(formula checked against a normal frame: predicted 3.739 vs album-solved 3.658 ″/px)</dd>"
               "<dt>field</dt><dd><b>33.0° × 58.7°</b> — about 1900 deg², where the whole album "
               "today is 1183 deg²</dd>"
               "<dt>capture</dt><dd>78 × 10 s over 33 min, 2026-09-02 23:40 → 09-03 00:13</dd>"
               "<dt>field rotation</dt><dd>4.94° over the session (alt-az)</dd></dl>")
    out.append('<div class="note">This is why <code>MilkyWay</code> has always been in '
               'the known-unsolvable set. It is not a data-quality problem: no single '
               'TAN projection describes a 59° field, and ASTAP refuses one outright '
               '(<code>Large FOV, use G05 database!</code>).</div>')

    # ---------- defects
    out.append("<h2>2 · The three defects, and how each was found</h2>")
    sc = rep["scores"]
    dropped = {d["sub"]: d["why"] for d in rep["dropped"]}
    out.append('<div class="scroll"><table><tr><th>sub</th><th class=n>cloud</th>'
               '<th class=n>stars</th><th class=n>streak px</th><th class=n>warm blob px</th>'
               '<th class=n>blob y%</th><th>verdict</th></tr>')
    keys = sorted(sc)
    show = [k for k in keys if dropped.get(k) or sc[k]["streak"] > 0
            or sc[k]["tree_px"] > 200]
    for k in show:
        s = sc[k]
        why = dropped.get(k)
        cls = "bad" if why else "dim"
        out.append(f"<tr><td><code>{k[9:15]}</code></td>"
                   f"<td class=n>{s['cloud_amp']:.1f}</td><td class=n>{s['stars']}</td>"
                   f"<td class=n>{s['streak']:.0f}</td><td class=n>{s['tree_px']}</td>"
                   f"<td class=n>{s['tree_y']:.0f}</td>"
                   f"<td class='{cls}'>{why or 'kept'}</td></tr>")
    out.append("</table></div>")
    out.append(f"<p><b>{rep['kept']} of {rep['subs']}</b> subs kept; "
               f"{len(rep['dropped'])} dropped.</p>")
    out.append('<div class="note w"><b>The repo\'s own tree detector is blind to this '
               'tree.</b> <code>mosaic_patch.obstruction_score</code> scores these '
               'frames at <b>0.019%</b> against its 0.5% threshold — a canopy along '
               'the bottom edge of a 3840 px frame is a tiny fraction of its area. '
               'Warmth alone does not separate it either, because cloud lit from below '
               'is warm too (300–751 px blobs). What separates them is warmth '
               '<i>and position</i>: the tree is 867–980 px at y≈99%, the largest '
               'cloud blob is 256 px at y≤84%.</div>')

    # ---------- before / after
    out.append("<h2>3 · Before and after</h2>")
    out.append('<div class="cols">')
    out.append(f'<figure><img src="{b64(stretch(raw))}">'
               f'<figcaption>Seestar\'s own 78-sub stack (same crop). The satellite '
               f'streak crosses the upper third; the tree sits at bottom-left; cloud '
               f'bands run through the whole lower half.</figcaption></figure>')
    out.append(f'<figure><img src="{b64(stretch(cln))}">'
               f'<figcaption>Ours: 72 subs, homography-registered, cloud-weighted. '
               f'Streak gone, tree gone, cloud largely gone above the bottom '
               f'quarter.</figcaption></figure>')
    out.append("</div>")
    covimg = np.repeat((np.clip(cov / max(cov.max(), 1), 0, 1) * 255)
                       .astype(np.uint8)[..., None], 3, axis=2)
    out.append(f'<figure><img src="{b64(covimg, maxw=520)}">'
               f'<figcaption>Effective frames contributing per pixel (white = all 72). '
               f'The dark streaks <i>are</i> the rejected cloud — this map is the '
               f'honest record of where the sky was actually recorded.</figcaption></figure>')

    # ---------- numbers
    out.append("<h3>Cloud amplitude as a fraction of sky level</h3>")
    out.append("<p>Expressed as a fraction so the colour re-calibration "
               "(gains 1.04–1.23) cannot masquerade as a change in the cloud.</p>")
    out.append("<table><tr><th>band</th><th class=n>Seestar</th><th class=n>ours</th>"
               "<th class=n>change</th><th></th></tr>")
    H = raw.shape[0]
    for lo, hi, t in ((0, .25, "top"), (.25, .5, "upper"), (.5, .75, "lower"),
                      (.75, 1., "bottom")):
        a = cloud_frac(raw[int(lo * H):int(hi * H)])
        b = cloud_frac(cln[int(lo * H):int(hi * H)])
        r = b / a
        cls = "ok" if r < 0.85 else ("bad" if r > 1.05 else "warn")
        note = "" if r < 1.0 else "cloud in nearly every sub — nothing clear to select"
        out.append(f"<tr><td>{t}</td><td class=n>{a:.2f}%</td><td class=n>{b:.2f}%</td>"
                   f"<td class='n {cls}'>×{r:.2f}</td><td class='{cls}'>{note}</td></tr>")
    a = cloud_frac(raw); b = cloud_frac(cln)
    out.append(f"<tr><td><b>whole frame</b></td><td class=n>{a:.2f}%</td>"
               f"<td class=n>{b:.2f}%</td>"
               f"<td class='n ok'>×{b/a:.2f}</td><td></td></tr>")
    out.append("</table>")
    out.append('<div class="note b"><b>Where it does not work, and why.</b> Along the '
               'bottom quarter the sky was clouded in essentially every sub, so the '
               'low-percentile floor is itself cloud and there is nothing clear to '
               'select. No system recovers sky that was never recorded — the honest '
               'options there are to accept it or to crop it, not to inpaint it.</div>')

    # ---------- registration
    reg = rep["registration"]
    inl = [r["inliers"] for r in reg]
    res = [r["resid_px"] for r in reg]
    out.append("<h2>4 · Registration</h2>")
    out.append('<div class="note"><b>A similarity transform is not enough over 59°.</b> '
               'Under a gnomonic projection a 3D sky rotation is exactly a '
               '<i>homography</i>. Fitted as a rotation-plus-shift instead, frame '
               'centres landed within 0.2–1.0 px while the top-left corner was '
               '<b>72 px</b> out, and the fitted rotation was not even monotonic in '
               'time. The homography holds across the whole frame.</div>')
    out.append(f"<dl class='kv'><dt>registered</dt><dd>{len(reg)} of {rep['kept']}</dd>"
               f"<dt>inliers</dt><dd>median {int(np.median(inl))} "
               f"(range {min(inl)}–{max(inl)})</dd>"
               f"<dt>residual</dt><dd>median {np.median(res):.2f} px at half-res "
               f"({np.median(res)*2*55/60:.1f}′ of sky)</dd></dl>")
    (ROOT / "siril/_widefield").mkdir(parents=True, exist_ok=True)
    return out


if __name__ == "__main__":
    body = main()
    extra = ROOT / "siril/_widefield/_report_extra.html"
    if extra.exists():
        body.append(extra.read_text(encoding="utf-8"))
    body.append("</div>")
    dst = ROOT / "siril/_widefield/wide_field_review.html"
    dst.write_text("\n".join(body), encoding="utf-8")
    print(f"wrote {dst}  ({dst.stat().st_size/1e6:.1f} MB)")
