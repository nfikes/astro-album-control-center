"""Geometry test of dome_tiles with a synthetic frame: dots at KNOWN sky positions must land where sample_sky reads them."""
import sys, math, json, tempfile
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools")]
import dome_survey as DS, dome_tiles as DT, healpix_tiles as HP
tmp = Path(tempfile.mkdtemp())
DS.TEX = tmp; DT.TILES = tmp / "tiles"
iw, ih, sx = 1960, 3640, 3.74 / 3600
rot = math.radians(23)
w = {"image_size": [iw, ih], "crpix": [iw / 2 + 0.5, ih / 2 + 0.5], "crval": [279.0, -8.0],
     "cd": [[-sx * math.cos(rot), sx * math.sin(rot)], [sx * math.sin(rot), sx * math.cos(rot)]]}
img = np.full((ih, iw, 4), 0, np.uint8); img[..., :3] = 40; img[..., 3] = 255
rng = np.random.default_rng(3)
dots = np.stack([rng.uniform(300, iw - 300, 25), rng.uniform(300, ih - 300, 25)], 1)
for x, y in dots: cv2.circle(img, (int(round(x)), int(round(y))), 6, (255, 255, 255, 255), -1)
cv2.imwrite(str(tmp / "f.png"), img)
f = {"path": "synthetic", "w": w, "kind": "raw", "arcsec": 3.74, "depth": 3600}
fr = DT.Frame(f, {"file": "f.png"})
k = int(sys.argv[1]) if len(sys.argv) > 1 else 7; man = {"orders": {}, "max_order": k}
for kk in range(k, -1, -1):
    done = []
    for key in sorted(DT.tiles_for(fr, kk)):
        rgba = DT.render_tile(kk, key, [fr], {} and None or __import__("collections").OrderedDict(), HP.pixel_arcsec(kk, DT.T))
        if rgba is not None:
            DT.save_webp(DT.TILES / f"Norder{kk}" / f"F{key[0]}" / f"{key[1]}_{key[2]}.webp", rgba); done.append(f"{key[0]}_{key[1]}_{key[2]}")
    man["orders"][str(kk)] = done
print("tiles per order:", {kk: len(v) for kk, v in man["orders"].items()})
ra, dec = DS.pix2sky(np.round(dots[:, 0]), np.round(dots[:, 1]), w)     # where the dots were really drawn
# read a small patch round each dot from the tiles and find its brightest point's sky offset
errs, bias = [], []
for r0, d0 in zip(ra, dec):
    off = np.radians(np.linspace(-40, 40, 81) / 3600)
    R, D = np.meshgrid(r0 + off / math.cos(d0), d0 + off)
    s = DT.sample_sky(np.mod(R, 2 * math.pi), D, k, man)[..., 0]
    s = np.clip(s - 0.4, 0, None)                            # the dot's centroid (its top is flat: no single brightest point)
    g = np.linspace(-40, 40, 81)
    dx, dy = float((s.sum(0) * g).sum() / s.sum()), float((s.sum(1) * g).sum() / s.sum())
    errs.append(math.hypot(dx, dy)); bias.append((dx, dy))
outside = DT.sample_sky(np.array([math.radians(279 + 3)]), np.array([math.radians(-8.0)]), k, man)[0, 3]
inside = DT.sample_sky(np.array([math.radians(279.0)]), np.array([math.radians(-8.0)]), k, man)[0, 3]
print(f"dot position error: median {np.median(errs):.2f} arcsec, worst {max(errs):.2f} (tile pixel {HP.pixel_arcsec(k, 512):.2f})")
print(f"alpha inside {inside:.2f}, 3 deg outside {outside:.2f}")
print("systematic offset (arcsec):", np.round(np.mean(bias, 0), 2))
ok = max(errs) < 0.3 * HP.pixel_arcsec(k, 512) and inside > 0.99 and outside < 0.01
print("PASS" if ok else "FAIL")
