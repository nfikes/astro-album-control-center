"""Annotated field previews and tag cutouts for the Science window.

    python tools/science/previews.py m31
    python tools/science/previews.py            # every measured target

The preview is the solved master, stretched and downsampled, with an RA/Dec
grid and the field centre/size/position angle drawn on it. A tag cutout is a
small crop around a candidate, ringed and labelled with its id, kind and
credible/flagged state. Both are local JPEGs; nothing is sent anywhere.

PRIVACY: only sky coordinates from the master WCS and the tag records are
drawn. No raw sub header is opened.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.science import common as C  # noqa: E402


def _font(size: int = 14):
    try:
        return ImageFont.load_default(size=size)
    except Exception:  # noqa: BLE001 — older Pillow has no sized default
        return ImageFont.load_default()


def _stretch(a: np.ndarray) -> np.ndarray:
    v = np.asarray(a, np.float32)
    ok = np.isfinite(v)
    if not ok.any():
        return np.zeros(v.shape, np.uint8)
    lo, hi = np.percentile(v[ok], [1.0, 99.5])
    if hi <= lo:
        hi = lo + 1.0
    x = np.clip((v - lo) / (hi - lo), 0, 1)
    # asinh keeps the core of a galaxy from clipping while showing the halo
    x = np.arcsinh(12.0 * x) / np.arcsinh(12.0)
    return (255.0 * x).astype(np.uint8)


def _master_image(target: str):
    from astropy.io import fits
    from astropy.wcs import WCS
    g, w, _ = C.master_green(target)
    h = fits.getheader(C.master_path(target), ignore_missing_end=True)
    return _stretch(g), WCS(h).celestial, int(h.get("NAXIS1") or g.shape[1]), int(h.get("NAXIS2") or g.shape[0])


def _label(draw: ImageDraw.ImageDraw, xy, text, font, fill=(255, 255, 255)):
    x, y = xy
    draw.text((x + 1, y + 1), text, font=font, fill=(0, 0, 0))
    draw.text((x, y), text, font=font, fill=fill)


def preview(target: str) -> Path:
    img, w, W, H = _master_image(target)
    scale = 900.0 / max(W, 1)
    out = Image.fromarray(img, mode="L").resize((int(W * scale), int(H * scale)), Image.LANCZOS).convert("RGB")
    draw = ImageDraw.Draw(out)
    font = _font(14)
    small = _font(11)
    cw, ch = out.size
    # World coordinates of a grid line are read from the master WCS.
    for frac in (0.2, 0.4, 0.6, 0.8):
        x = frac * cw
        try:
            ra, _ = w.pixel_to_world_values(x / scale, H / 2.0)
            h = (float(ra) % 360.0) / 15.0
            hh, mm = int(h), int((h - int(h)) * 60)
            draw.line([(x, 0), (x, ch)], fill=(90, 180, 255), width=1)
            _label(draw, (x + 3, 6), f"RA {hh:02d}h{mm:02d}m", small, (190, 225, 255))
        except Exception:  # noqa: BLE001
            pass
        y = frac * ch
        try:
            _, dec = w.pixel_to_world_values(W / 2.0, y / scale)
            dd = int(float(dec))
            mm = int(abs(float(dec) - dd) * 60)
            sign = "+" if float(dec) >= 0 else "−"
            draw.line([(0, y), (cw, y)], fill=(90, 180, 255), width=1)
            _label(draw, (6, y + 2), f"Dec {sign}{abs(dd):02d}°{mm:02d}′", small, (190, 225, 255))
        except Exception:  # noqa: BLE001
            pass
    meta = {}
    try:
        meta = C.field_info(target)
    except Exception:  # noqa: BLE001
        pass
    title = f"{target.upper()}   centre {meta.get('ra_deg')} {meta.get('dec_deg')}   " \
            f"{meta.get('width_deg')}° x {meta.get('height_deg')}°   PA {meta.get('pa_deg')}°"
    draw.rectangle([0, 0, cw, 26], fill=(0, 0, 0))
    _label(draw, (8, 5), title, font, (255, 255, 255))
    _label(draw, (8, ch - 22), "RA/Dec grid from the solved master · north up in WCS axes", small, (220, 220, 220))
    out_path = C.DATA / f"preview_{target}.jpg"
    out.save(out_path, quality=86, optimize=True)
    print(f"preview {out_path.name} ({cw}x{ch})", flush=True)
    return out_path


def cutouts(target: str) -> int:
    tags = C.read_json(C.DATA / f"tags_{target}.json") or {}
    rows = [r for v in (tags.get("tags") or {}).values() for r in v]
    if not rows:
        return 0
    mg, w, _ = C.master_green(target)
    img = _stretch(mg)
    H, W = img.shape
    out_dir = C.DATA / "cutouts"
    C._mkdir(out_dir)
    done = 0
    for key, list_ in (tags.get("tags") or {}).items():
        for z in list_:
            ra, dec = z.get("ra"), z.get("dec")
            if ra is None or dec is None:
                continue
            try:
                x, y = w.world_to_pixel_values(float(ra), float(dec))
            except Exception:  # noqa: BLE001
                continue
            x, y = int(round(float(x))), int(round(float(y)))
            half = 90
            x0, x1 = max(0, x - half), min(W, x + half)
            y0, y1 = max(0, y - half), min(H, y + half)
            if x1 - x0 < 20 or y1 - y0 < 20:
                continue
            crop = Image.fromarray(img[y0:y1, x0:x1], mode="L").convert("RGB")
            crop = crop.resize((240, 240), Image.LANCZOS)
            draw = ImageDraw.Draw(crop)
            cx = (x - x0) * 240 / max(1, x1 - x0)
            cy = (y - y0) * 240 / max(1, y1 - y0)
            draw.ellipse([cx - 30, cy - 30, cx + 30, cy + 30], outline=(255, 70, 70), width=2)
            state = "credible" if z.get("credible") else "FLAGGED"
            label = f"{z.get('id')} · {key} · {state}"
            draw.rectangle([0, 0, 240, 26], fill=(0, 0, 0))
            _label(draw, (4, 4), label[:42], _font(10), (255, 255, 255))
            if not z.get("credible"):
                flags = ", ".join(z.get("flags") or [])
                draw.rectangle([0, 214, 240, 240], fill=(0, 0, 0))
                _label(draw, (4, 218), flags[:48], _font(9), (255, 190, 190))
            safe = "".join(ch for ch in str(z.get("id")) if ch.isalnum())[:30]
            out_path = out_dir / f"{target}_{key}_{safe}.jpg"
            crop.save(out_path, quality=88, optimize=True)
            done += 1
    if done:
        print(f"cutouts {target}: {done} -> {out_dir.name}/", flush=True)
    return done


def measured_targets() -> list[str]:
    return [p.stem.split("_", 1)[1] for p in sorted(C.DATA.glob("catalogue_*.json"))]


def main() -> int:
    ap = argparse.ArgumentParser(description="Annotated field previews and candidate cutouts.")
    ap.add_argument("target", nargs="?")
    a = ap.parse_args()
    targets = [a.target] if a.target else measured_targets()
    for tid in targets:
        try:
            preview(tid)
            cutouts(tid)
        except Exception as e:  # noqa: BLE001 — one bad field must not stop the rest
            print(f"! {tid}: {type(e).__name__}: {e}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
