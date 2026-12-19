#!/usr/bin/env python3
"""
Astrometric comparison harness for iteration vs benchmark.

Star-aligns two astro images via `astroalign`, then extracts identical
crops from both — so any visual comparison is a true apples-to-apples
of the same patch of sky at the same pixel-per-arcsecond scale, not
"whichever crop happened to look centered".

Usage:
    compare_to_benchmark.py <iteration.jpg> <benchmark.jpg> <out_dir>

Outputs (in <out_dir>):
    cmp_ALIGNED_center.png   — 900x900 crops centered on the target
    cmp_ALIGNED_sky.png      — 600x600 crops of a dark-sky corner region
    cmp_ALIGNED_star.png     — 200x200 crops centered on a bright reference star
    cmp_chroma_report.txt    — per-luminance-band chroma bias measurements
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import astroalign as aa
from scipy.ndimage import gaussian_filter


def lum(rgb: np.ndarray) -> np.ndarray:
    return 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]


def align(bench_rgb: np.ndarray, iter_rgb: np.ndarray):
    """Return (aligned_bench_rgb, transform, num_matches, rms_residual)."""
    tform, (src, dst) = aa.find_transform(lum(bench_rgb), lum(iter_rgb))
    aligned = np.zeros_like(iter_rgb)
    for c in range(3):
        aligned[..., c], _ = aa.apply_transform(tform, bench_rgb[..., c], iter_rgb[..., c])
    rms = float(np.sqrt(np.mean((tform(src) - dst) ** 2)))
    return aligned, tform, len(src), rms


def find_target_center(rgb: np.ndarray, sigma_px: int = 40, border: int = 300):
    """Return (x, y) of the diffuse-peak — for cluster/nebula/galaxy shots
    this reliably lands on the target after gaussian smoothing."""
    Y = lum(rgb)
    H, W = Y.shape
    mask = np.zeros_like(Y, dtype=bool)
    mask[border:-border, border:-border] = True
    Yb = gaussian_filter(np.where(mask, Y, 0).astype(np.float32), sigma=sigma_px)
    cy, cx = np.unravel_index(np.argmax(Yb), Yb.shape)
    return int(cx), int(cy)


def find_ref_star(rgb: np.ndarray, x0: int, y0: int, box: int = 200):
    """Find the brightest single pixel in a box near (x0,y0). For matched
    star-profile comparison across iter vs benchmark."""
    Y = lum(rgb)
    region = Y[max(0, y0 - box):y0 + box, max(0, x0 - box):x0 + box]
    ly, lx = np.unravel_index(np.argmax(region), region.shape)
    return max(0, x0 - box) + lx, max(0, y0 - box) + ly


def crop_at(rgb: np.ndarray, cx: int, cy: int, size: int) -> np.ndarray:
    H, W = rgb.shape[:2]
    x0 = max(0, min(W - size, cx - size // 2))
    y0 = max(0, min(H - size, cy - size // 2))
    return rgb[y0:y0 + size, x0:x0 + size]


def chroma_report(rgb: np.ndarray, label: str) -> str:
    Y  =  0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    Cb = -0.1146 * rgb[..., 0] - 0.3854 * rgb[..., 1] + 0.5000 * rgb[..., 2] + 0.5
    Cr =  0.5000 * rgb[..., 0] - 0.4542 * rgb[..., 1] - 0.0458 * rgb[..., 2] + 0.5
    lines = [f"\n=== {label} ==="]
    # Bands: dark sky, sky glow, star halos, bright cores
    bands = [
        ("Y in 0.00-0.10 (deep sky)",     (0.00, 0.10)),
        ("Y in 0.10-0.30 (dark sky glow)",(0.10, 0.30)),
        ("Y in 0.30-0.55 (bright glow)",  (0.30, 0.55)),
        ("Y in 0.55-0.80 (star halos)",   (0.55, 0.80)),
        ("Y in 0.80-1.00 (bright cores)", (0.80, 1.00)),
    ]
    for name, (lo, hi) in bands:
        m = (Y >= lo) & (Y < hi)
        if m.sum() < 100:
            lines.append(f"  {name}: (< 100 px, skipped)")
            continue
        cb_bias = float(np.median(Cb[m])) - 0.5
        cr_bias = float(np.median(Cr[m])) - 0.5
        r_med = float(np.median(rgb[..., 0][m])) / 255
        g_med = float(np.median(rgb[..., 1][m])) / 255
        b_med = float(np.median(rgb[..., 2][m])) / 255
        lines.append(
            f"  {name}: Cb Δ{cb_bias:+.4f}  Cr Δ{cr_bias:+.4f}  "
            f"R/G/B med = {r_med:.3f} / {g_med:.3f} / {b_med:.3f}  "
            f"(R-B = {r_med - b_med:+.3f})"
        )
    return "\n".join(lines)


def side_by_side(a: np.ndarray, b: np.ndarray, la: str, lb: str, out_path: Path):
    ha, wa = a.shape[:2]
    hb, wb = b.shape[:2]
    W = wa + wb + 20
    H = max(ha, hb) + 40
    canvas = Image.new("RGB", (W, H), (12, 14, 20))
    canvas.paste(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)), (0, 40))
    canvas.paste(Image.fromarray(np.clip(b, 0, 255).astype(np.uint8)), (wa + 20, 40))
    d = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", 22)
    except Exception:
        font = ImageFont.load_default()
    d.text((10, 8), la, fill=(220, 220, 255), font=font)
    d.text((wa + 30, 8), lb, fill=(220, 255, 220), font=font)
    canvas.save(out_path)


def zoom_grid(bench_rgb, iter_rgb, sky_cx, sky_cy, out_path, iter_label):
    """3-zoom sky comparison: 1x broad, 2x mid, 5x pixel-hunt (nearest neighbour).
    Reveals blotchy denoise artefacts at every scale so problems can't hide."""
    def crop(rgb, cx, cy, s):
        return rgb[max(0,cy-s//2):cy+s//2, max(0,cx-s//2):cx+s//2]
    def upscale(arr, factor, method):
        im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        return np.array(im.resize((im.width*factor, im.height*factor), method))

    b_z1 = crop(bench_rgb, sky_cx, sky_cy, 400)
    i_z1 = crop(iter_rgb,  sky_cx, sky_cy, 400)
    b_z2 = upscale(crop(bench_rgb, sky_cx, sky_cy, 200), 2, Image.LANCZOS)
    i_z2 = upscale(crop(iter_rgb,  sky_cx, sky_cy, 200), 2, Image.LANCZOS)
    b_z3 = upscale(crop(bench_rgb, sky_cx, sky_cy, 80),  5, Image.NEAREST)
    i_z3 = upscale(crop(iter_rgb,  sky_cx, sky_cy, 80),  5, Image.NEAREST)

    compo = Image.new("RGB", (820, 1260), (12, 14, 20))
    d = ImageDraw.Draw(compo)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", 18)
    except Exception:
        font = ImageFont.load_default()
    for row, (label, b, i) in enumerate([
        ("1x (400 px sky crop)", b_z1, i_z1),
        ("2x (200 -> 400 lanczos)", b_z2, i_z2),
        ("5x (80 -> 400 nearest — pixel-hunt)", b_z3, i_z3),
    ]):
        y = row * 420 + 40
        compo.paste(Image.fromarray(np.clip(b, 0, 255).astype(np.uint8)), (0, y))
        compo.paste(Image.fromarray(np.clip(i, 0, 255).astype(np.uint8)), (420, y))
        d.text((10, y - 22),  f"BENCH — {label}",  fill=(220,220,255), font=font)
        d.text((430, y - 22), f"{iter_label} — {label}", fill=(220,255,220), font=font)
    compo.save(out_path)


def blotch_metric(bench_rgb, iter_rgb, sky_cx, sky_cy):
    """Multi-scale blotchiness: variance of the local variance. Higher = more
    'clumpy' denoise artefacts (NLM/bilateral clumping signature)."""
    Yb = lum(bench_rgb.astype(np.float32) / 255)
    Yi = lum(iter_rgb.astype(np.float32) / 255)
    bp = Yb[sky_cy - 200:sky_cy + 200, sky_cx - 200:sky_cx + 200]
    ip = Yi[sky_cy - 200:sky_cy + 200, sky_cx - 200:sky_cx + 200]
    from scipy.ndimage import gaussian_filter
    lines = ["\nBlotch metric — variance of local variance (fine/mid/broad scale):"]
    for sigma in (3, 8, 15):
        b_m = gaussian_filter(bp.astype(np.float32), sigma)
        i_m = gaussian_filter(ip.astype(np.float32), sigma)
        b_lv = gaussian_filter((bp - b_m) ** 2, sigma)
        i_lv = gaussian_filter((ip - i_m) ** 2, sigma)
        ratio = i_lv.std() / max(b_lv.std(), 1e-9)
        lines.append(
            f"  sigma={sigma:2d}: bench VoLV={b_lv.std():.6f}  "
            f"iter VoLV={i_lv.std():.6f}  ratio={ratio:.2f}x "
            f"({'BLOTCHIER' if ratio > 1.10 else 'OK'})"
        )
    return "\n".join(lines)


def main() -> int:
    if len(sys.argv) < 3:
        print(f"usage: {sys.argv[0]} <iteration.jpg> <benchmark.jpg> [out_dir]", file=sys.stderr)
        return 2

    iter_path  = Path(sys.argv[1])
    bench_path = Path(sys.argv[2])
    out_dir    = Path(sys.argv[3]) if len(sys.argv) > 3 else iter_path.parent

    bench_rgb = np.asarray(Image.open(bench_path), dtype=np.float32)
    iter_rgb  = np.asarray(Image.open(iter_path),  dtype=np.float32)
    print(f"benchmark: {bench_rgb.shape}, iter: {iter_rgb.shape}")

    aligned, tform, n_stars, rms = align(bench_rgb, iter_rgb)
    print(f"star-aligned via {n_stars} triangle matches — RMS residual {rms:.2f} px")
    print(f"transform: scale={tform.scale:.4f}, "
          f"rotation={np.degrees(tform.rotation):+.2f}°, "
          f"translation={tform.translation}")

    cx, cy = find_target_center(iter_rgb)
    print(f"target-center in iter frame: ({cx}, {cy})")

    # Matched crops
    side_by_side(
        crop_at(aligned,  cx, cy, 900),
        crop_at(iter_rgb, cx, cy, 900),
        f"BENCHMARK (aligned via {n_stars} stars, RMS {rms:.2f}px)",
        f"{iter_path.stem} (native — same 900px)",
        out_dir / "cmp_ALIGNED_center.png",
    )

    # Sky corner — well away from the target
    H, W = iter_rgb.shape[:2]
    sky_cx, sky_cy = 400, 400
    side_by_side(
        crop_at(aligned,  sky_cx, sky_cy, 600),
        crop_at(iter_rgb, sky_cx, sky_cy, 600),
        "BENCHMARK sky (aligned)",
        f"{iter_path.stem} sky (native)",
        out_dir / "cmp_ALIGNED_sky.png",
    )

    # 3-zoom sky comparison + blotch metric — the "denoise blotch hunt".
    # Sky region well away from cluster and cluster edges.
    sky_cx, sky_cy = 400, 2400
    if sky_cy >= iter_rgb.shape[0] - 200:
        sky_cy = iter_rgb.shape[0] // 4
    zoom_grid(aligned, iter_rgb, sky_cx, sky_cy,
              out_dir / "cmp_ALIGNED_zoom_levels.png", iter_path.stem)
    blotch_txt = blotch_metric(aligned, iter_rgb, sky_cx, sky_cy)
    print(blotch_txt)

    # Bright reference star at 5x zoom for PSF comparison
    star_x, star_y = find_ref_star(iter_rgb, cx // 2, cy // 2, box=300)
    star_size = 80
    b_star = crop_at(aligned,  star_x, star_y, star_size)
    i_star = crop_at(iter_rgb, star_x, star_y, star_size)
    b_star_up = np.array(Image.fromarray(np.clip(b_star, 0, 255).astype(np.uint8))
                         .resize((star_size * 5, star_size * 5), Image.NEAREST))
    i_star_up = np.array(Image.fromarray(np.clip(i_star, 0, 255).astype(np.uint8))
                         .resize((star_size * 5, star_size * 5), Image.NEAREST))
    side_by_side(
        b_star_up, i_star_up,
        "BENCHMARK star @ 5x (nearest neighbour)",
        f"{iter_path.stem} star @ 5x (nearest neighbour)",
        out_dir / "cmp_ALIGNED_star.png",
    )

    # Chroma report
    report = [
        f"Star-aligned chroma report — {iter_path.name} vs {bench_path.name}",
        f"  {n_stars} stars matched, RMS {rms:.2f} px",
        f"  transform: scale={tform.scale:.4f}, "
        f"rot={np.degrees(tform.rotation):+.2f}°, "
        f"translation={tform.translation}",
    ]
    report.append(chroma_report(aligned, "BENCHMARK (aligned)"))
    report.append(chroma_report(iter_rgb, iter_path.stem))
    txt = "\n".join(report)
    (out_dir / "cmp_chroma_report.txt").write_text(txt, encoding="utf-8")
    print()
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
