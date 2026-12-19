#!/usr/bin/env python3
"""DSND Filter as a filter on the FINISHED image: the sky's texture from the DSND render,
everything else from production.

Why here and not in the linear data (2026-11-25): blended in the linear data, the chain's
adaptive stages reacted to the cleaner sky.
  * The finisher's tone solve read a higher subject SNR and stretched harder. NGC 7380
    went from refused at SNR 4.7 to solved at 11.7, midtone 0.42 -> 0.28. That is now
    frozen to production's.
  * Even with the tone frozen, the noise balance's pyramid factors are measured over the
    whole frame, so the subject's texture still moved (NGC 246 subject HF 235%).
  * The sky sat 4 levels darker (19 -> 15): production's blur lifts a noisy sky near the
    black point.
So both renders run with production's tone, and they are combined at the end, in Lab:
    L   = L_prod + (1 - m) * [hi(L_dsnd) - hi(L_prod)],   hi(x) = x - blur(x, SCALE)
    a,b = production's
m is sky_blend's subject mask (1 on stars and nebula). On the subject the photo is
production's pixel for pixel. On the sky, production keeps its brightness level, its
large-scale shading and its colour; only the texture below about 2*SCALE px (grain and
murk) is the DSND Filter's.

    python tools/n2n/final_blend.py --production prod.jpg --dsnd dsnd.jpg \
        --mask skymask.png --output out.jpg
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

SCALE = 32.0   # px: texture below ~64 px is the murk band (memory: murk-mid-band 4-64 px)


def rd(p: Path) -> np.ndarray:
    im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise SystemExit(f"unreadable: {p}")
    return im.astype(np.float32) / 255.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--production", required=True, type=Path)
    ap.add_argument("--dsnd", required=True, type=Path)
    ap.add_argument("--mask", required=True, type=Path, help="sky_blend --mask-png (1 = subject)")
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--scale", type=float, default=SCALE)
    ap.add_argument("--grain", type=float, default=1.0,
                    help="px: keep production's texture below this scale (its grain); "
                         "0 = swap all texture below ~2*scale")
    ap.add_argument("--grain-target", type=float, default=2.0,
                    help="sky grain to land on, in 8-bit levels (sky_flatness 'grain'); "
                         "0 = keep production's grain")
    ap.add_argument("--grain-feather", type=float, default=48.0,
                    help="px: how gradually the sky's grain change fades in from the subject")
    ap.add_argument("--luma-only", action="store_true",
                    help="take only the brightness texture from the DSND render")
    a = ap.parse_args()
    P, D = rd(a.production), rd(a.dsnd)
    if P.shape != D.shape:
        raise SystemExit(f"shape mismatch {P.shape} {D.shape}")
    m = cv2.imread(str(a.mask), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise SystemExit(f"unreadable mask: {a.mask}")
    m = m.astype(np.float32) / 255.0
    if m.shape != P.shape[:2]:
        m = cv2.resize(m, (P.shape[1], P.shape[0]), interpolation=cv2.INTER_LINEAR)
    lp = cv2.cvtColor(P, cv2.COLOR_BGR2Lab)
    ld = cv2.cvtColor(D, cv2.COLOR_BGR2Lab)
    # The swapped band: DSND's texture between --grain px and ~2*SCALE px (the murk);
    # production's fine grain below --grain stays everywhere. Swapping the grain too
    # left a seam: IC 434's sky went to grain 1.1 while the nebula kept 3.0, and the
    # mask's edge showed as a smooth strip against grainy nebula (2026-11-25).
    if a.grain > 0:
        hp = lambda x: (cv2.GaussianBlur(x, (0, 0), a.grain)            # noqa: E731
                        - cv2.GaussianBlur(x, (0, 0), a.scale))
    else:
        hp = lambda x: x - cv2.GaussianBlur(x, (0, 0), a.scale)       # noqa: E731
    out = lp.copy()
    # L and, unless --luma-only, a/b too: production's colour mottle in the sky is murk as
    # well (NGC 246 2026-11-25: L-only texture left sky hills 2.42 -> 2.03). The large-scale
    # colour (cast, level) stays production's, so the net's measured faint-colour hue turn
    # (+4-6 deg, a large-scale bias) cannot come through.
    #
    # Band by band, never a bigger wave (owner 2026-11-25: "the waves got physically
    # bigger"). The DSND pass runs the chain on a cleaner input, so the chain's adaptive
    # smoothing does less, and its render can carry MORE 4-32 px mottle than production:
    # NGC 246 in Lab L, 8-16 px 0.25 against 0.11. Swapping the whole band imported that
    # (blended 0.45 vs production 0.28 in 8-bit). So each octave of the band is taken from
    # DSND only where its sky RMS is lower than production's, measured on this image.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from sky_flatness import masks as _sky_masks
    sky0 = _sky_masks(P * 255.0)[0] & _sky_masks(D * 255.0)[0] & (m < 0.05)
    lo = a.grain if a.grain > 0 else 0.0
    edges = [lo] + [e for e in (2.0, 4.0, 8.0, 16.0) if lo < e < a.scale] + [a.scale]
    blur = lambda x, s: x if s <= 0 else cv2.GaussianBlur(x, (0, 0), s)   # noqa: E731
    for c in ((0,) if a.luma_only else (0, 1, 2)):
        delta = np.zeros_like(lp[..., c])
        picks = []
        for s0, s1 in zip(edges[:-1], edges[1:]):
            bd = blur(ld[..., c], s0) - blur(ld[..., c], s1)
            bp = blur(lp[..., c], s0) - blur(lp[..., c], s1)
            rd_, rp_ = (float(np.sqrt((b[sky0] ** 2).mean())) if sky0.any() else 0.0 for b in (bd, bp))
            take = rd_ < rp_
            picks.append(f"{s0:g}-{s1:g}px {'DSND' if take else 'prod'} ({rd_:.2f}/{rp_:.2f})")
            if take:
                delta += bd - bp
        out[..., c] = lp[..., c] + (1.0 - m) * delta
        print(f"[final_blend] {'Lab'[c]}: " + ", ".join(picks), flush=True)
    # GRAIN, to a target. Keeping all of production's grain left the sky looking "not
    # denoised at all" (owner, Gamma CrA: grain 4.30 -> 4.09). Swapping it all left a seam
    # (IC 434: 1.1 against the nebula's 3.0). So in the sky the DSND grain is mixed in at
    # the weight w that lands the sky's grain nearest --grain-target (the owner's ~2-level
    # target), faded in over a wide transition from the subject so no edge shows.
    w = 0.0
    if a.grain > 0 and a.grain_target > 0:
        mf = 1.0 - np.clip(cv2.GaussianBlur(m, (0, 0), a.grain_feather), 0, 1)
        mf = np.minimum(mf, 1.0 - m)
        fine = lambda x: x - cv2.GaussianBlur(x, (0, 0), a.grain)      # noqa: E731
        dfine = [(fine(ld[..., c]) - fine(lp[..., c])) for c in range(3)]
        # the grain is judged where tools/sky_flatness judges it (stars and subject out),
        # and outside the mask. A plain dark-40% set kept the stars in, read them as grain
        # and drove IC 1287 to weight 1.0: grain 0.90 where 2.0 was asked (2026-11-25)
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from sky_flatness import masks as _sky_masks
        sky = _sky_masks(P * 255.0)[0] & (m < 0.05)

        def grain_of(o):
            b = np.clip(cv2.cvtColor(o, cv2.COLOR_Lab2BGR), 0, 1) * 255.0
            hpb = b - cv2.GaussianBlur(b, (0, 0), 1.0)
            return float(np.sqrt((hpb[sky] ** 2).mean())) if sky.any() else 0.0
        best = None
        for wt in np.linspace(0.0, 1.0, 11):
            o = out.copy()
            for c in ((0,) if a.luma_only else (0, 1, 2)):
                o[..., c] = o[..., c] + mf * wt * dfine[c]
            gv = grain_of(o)
            if best is None or abs(gv - a.grain_target) < abs(best[1] - a.grain_target):
                best = (wt, gv, o)
        w, gv, out = best
        print(f"[final_blend] grain: DSND weight {w:.1f} -> sky grain {gv:.2f} "
              f"(target {a.grain_target:.1f})", flush=True)
    res = np.clip(cv2.cvtColor(out, cv2.COLOR_Lab2BGR), 0.0, 1.0)
    ext = Path(a.output).suffix.lower() or ".jpg"       # owner 2026-12-11: PNG between steps (each JPEG re-save stacked boxes round the stars); the format follows the name
    ok, buf = cv2.imencode(ext, (res * 255.0 + 0.5).astype(np.uint8),
                           [cv2.IMWRITE_JPEG_QUALITY, 95] if ext in (".jpg", ".jpeg") else [])
    if not ok:
        raise SystemExit("encode failed")
    a.output.write_bytes(buf.tobytes())
    sky = m < 0.05
    d = np.abs(out[..., 0] - lp[..., 0])
    print(f"[final_blend] DSND sky texture on {100 * float(sky.mean()):.1f}% of the frame; "
          f"subject (m>0.95) L change max {float(d[m > 0.95].max()) if (m > 0.95).any() else 0:.3f}",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
