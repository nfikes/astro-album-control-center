"""A custom frame of the sky dome at the telescope's own pixel density (owner 2026-12-16: "I should be able to take a
custom frame of the sky dome and end up with a crisp massive image"; "The whole point is to keep the real pixel density
of our telescope").

The dome is baked into HEALPix tiles (dome_tiles.py): order 7 is 3.22"/px, finer than the telescope's 3.66"/px (the
plate-solve geometry, raw_sky.BIN / 2). The browser draws a capture in WebGL and encodes it from a canvas, and both
hold it to 16 MP: the owner's 24 x 10 deg frame of 12-15 came out at 259 px/deg, a quarter of what was photographed.
Here the same region is drawn from the finest tiles on disk at 983 px/deg, so a frame that size is ~24,000 x 9,700 px.

- The projection is the capture's own (sky_dome.js capVP): a tangent plane at the region's centre c with axes r
  (right) and u (up), half-extents tan(hw) and tan(hh); pixels are square on that plane at the telescope's spacing at
  the centre.
- Each output pixel finds its sky point in the finest order that holds a tile there (7 almost everywhere, a coarser
  one where the dome itself shows a coarser one), Lanczos-resampled from the tiles' premultiplied light, so what is
  drawn is what the dome shows, composited on black, times the dome's brightness at the moment of the capture.
- Written as JPEG quality 95 with no colour subsampling, the region and the pixel scale in a comment, the uncovered
  outer margin trimmed like the browser's capture.

    python tools/dome_capture.py JOB.json      # {"region": {"c","r","u","hwRad","hhRad"}, "name", "gain", "out"}

Progress lines "@@ <pct> <text>" and a last line "@@DONE <json>" for the app (serve.py /dome-capture).
"""
from __future__ import annotations

import json
import math
import sys
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import healpix_tiles as HP  # noqa: E402

TILES = ROOT / "data" / ".dome_survey" / "tiles"
TELESCOPE_ARCSEC = 7.324 / 2            # raw_sky.BIN is a 2 x 2 binned pixel; the sensor's own pixel is half of it
BLOCK = 1024                            # output pixels a side per work block (a ~1 deg square: a handful of tiles)
MAX_PIXELS = 600e6                      # 1.8 GB of picture in memory; past this the density is lowered and said so
MAX_SIDE = 65000                        # JPEG's own limit is 65,535 a side
QUALITY = 95


def say(pct: float, text: str) -> None:
    print(f"@@ {pct:.0f} {text}", flush=True)


class Tiles:
    """Decoded tiles, premultiplied float32, kept by recent use."""

    def __init__(self, keep: int = 600):
        m = json.loads((TILES / "manifest.json").read_text(encoding="utf-8"))
        self.T = int(m["tile"])
        self.top = int(m["max_order"])
        self.have = {int(k): set(v) for k, v in m["orders"].items()}
        self.made = m.get("made", "")
        self.cache: OrderedDict = OrderedDict()
        self.keep = keep
        self.lock = Lock()

    def get(self, k: int, f: int, tx: int, ty: int):
        key = (k, f, tx, ty)
        with self.lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                return self.cache[key]
        if f"{f}_{tx}_{ty}" not in self.have.get(k, ()):
            a = None
        else:
            p = TILES / f"Norder{k}" / f"F{f}" / f"{tx}_{ty}.webp"
            try:
                a = np.asarray(Image.open(p).convert("RGBA"), np.float32) / 255
                a[..., :3] *= a[..., 3:4]
            except OSError:
                a = None
        with self.lock:
            self.cache[key] = a
            while len(self.cache) > self.keep:
                self.cache.popitem(last=False)
        return a

    def mosaic(self, k: int, f: int, x0: int, y0: int, x1: int, y1: int):
        """Face pixels [y0, y1) x [x0, x1) of order k (pixel centres at integers), zeros where no tile."""
        T, n = self.T, 1 << k
        out = np.zeros((y1 - y0, x1 - x0, 4), np.float32)
        for ty in range(max(0, y0 // T), min(n - 1, (y1 - 1) // T) + 1):
            for tx in range(max(0, x0 // T), min(n - 1, (x1 - 1) // T) + 1):
                a = self.get(k, f, tx, ty)
                if a is None:
                    continue
                ax0, ay0 = tx * T, ty * T
                sx0, sy0 = max(x0, ax0), max(y0, ay0)
                sx1, sy1 = min(x1, ax0 + T), min(y1, ay0 + T)
                out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = a[sy0 - ay0:sy1 - ay0, sx0 - ax0:sx1 - ax0]
        return out


def directions(reg: dict, W: int, H: int, px0: int, py0: int, w: int, h: int):
    """(ra, dec) radians of the output pixels [py0, py0+h) x [px0, px0+w); row 0 is the top (+u)."""
    c, r, u = (np.asarray(reg[k], np.float64) for k in ("c", "r", "u"))
    tx, ty = math.tan(reg["hwRad"]), math.tan(reg["hhRad"])
    X = (2 * (np.arange(px0, px0 + w) + 0.5) / W - 1) * tx
    Y = (1 - 2 * (np.arange(py0, py0 + h) + 0.5) / H) * ty
    d = c[None, None] + X[None, :, None] * r[None, None] + Y[:, None, None] * u[None, None]
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    return np.arctan2(d[..., 1], d[..., 0]) % (2 * math.pi), np.arcsin(np.clip(d[..., 2], -1, 1))


def draw_block(tiles: Tiles, reg: dict, W: int, H: int, px0: int, py0: int, w: int, h: int) -> np.ndarray:
    """One block of the output: premultiplied RGBA, float32."""
    ra, dec = directions(reg, W, H, px0, py0, w, h)
    x, y, f = HP.ang2xyf(ra, dec)
    out = np.zeros((h, w, 4), np.float32)
    todo = np.ones((h, w), bool)
    for k in range(tiles.top, -1, -1):
        if not todo.any():
            break
        N = tiles.T << k
        X, Y = x * N - 0.5, y * N - 0.5                     # face pixel coordinates, centres at integers
        tx = np.clip(np.floor(x * (1 << k)), 0, (1 << k) - 1).astype(int)
        ty = np.clip(np.floor(y * (1 << k)), 0, (1 << k) - 1).astype(int)
        for face in np.unique(f[todo]):
            sel = todo & (f == face)
            names = {f"{face}_{a}_{b}" for a, b in set(zip(tx[sel].tolist(), ty[sel].tolist()))}
            here = names & tiles.have.get(k, set())
            if not here:
                continue
            got = np.zeros_like(sel)
            for nm in here:
                _, a, b = map(int, nm.split("_"))
                got |= sel & (tx == a) & (ty == b)
            Xs, Ys = X[got], Y[got]
            x0, y0 = int(np.floor(Xs.min())) - 4, int(np.floor(Ys.min())) - 4
            x1, y1 = int(np.ceil(Xs.max())) + 5, int(np.ceil(Ys.max())) + 5
            src = tiles.mosaic(k, int(face), x0, y0, x1, y1)
            mx = np.where(got, X - x0, -10).astype(np.float32)
            my = np.where(got, Y - y0, -10).astype(np.float32)
            v = cv2.remap(src, mx, my, cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            out[got] = v[got]
            todo &= ~got
    return out


def jpeg_comment(path: Path, text: str) -> None:
    """The region into the JPEG as a COM segment after SOI, as sky_dome.js jpegWithComment does."""
    b = path.read_bytes()
    payload = text.encode("utf-8")[:65000]
    seg = b"\xff\xfe" + (len(payload) + 2).to_bytes(2, "big") + payload
    tmp = path.with_suffix(".part")
    tmp.write_bytes(b[:2] + seg + b[2:])
    tmp.replace(path)


def capture(job: dict) -> dict:
    t0 = time.time()
    reg, gain = job["region"], float(job.get("gain") or 1.0)
    tiles = Tiles()
    arcsec = float(job.get("arcsec") or TELESCOPE_ARCSEC)
    step = math.radians(arcsec / 3600)                          # one output pixel on the tangent plane, at the centre
    W, H = 2 * math.tan(reg["hwRad"]) / step, 2 * math.tan(reg["hhRad"]) / step
    shrink = min(1.0, MAX_SIDE / max(W, H), math.sqrt(MAX_PIXELS / (W * H)))
    W, H = max(64, round(W * shrink)), max(64, round(H * shrink))
    arcsec /= shrink
    say(1, f"drawing {W} x {H} px at {arcsec:.2f} arcsec/px")
    img = np.zeros((H, W, 3), np.uint8)
    col_any, row_any = np.zeros(W, bool), np.zeros(H, bool)
    covered = 0
    blocks = [(px0, py0, min(BLOCK, W - px0), min(BLOCK, H - py0)) for py0 in range(0, H, BLOCK) for px0 in range(0, W, BLOCK)]

    def one(b):
        px0, py0, w, h = b
        v = draw_block(tiles, reg, W, H, px0, py0, w, h)
        rgb = np.clip(v[..., :3] * gain * 255 + 0.5, 0, 255).astype(np.uint8)
        return b, rgb, v[..., 3] > 0.5 / 255

    with ThreadPoolExecutor(4) as ex:
        for i, (b, rgb, cov) in enumerate(ex.map(one, blocks)):
            px0, py0, w, h = b
            img[py0:py0 + h, px0:px0 + w] = rgb
            col_any[px0:px0 + w] |= cov.any(0)
            row_any[py0:py0 + h] |= cov.any(1)
            covered += int(cov.sum())
            if i % 8 == 0 or i + 1 == len(blocks):
                say(2 + 88 * (i + 1) / len(blocks), f"drawn {i + 1} of {len(blocks)} pieces ({W} x {H} px)")
    if not covered:
        raise SystemExit("no photographed sky in that region")
    xs, ys = np.flatnonzero(col_any), np.flatnonzero(row_any)
    x0, x1, y0, y1 = int(xs[0]), int(xs[-1]) + 1, int(ys[0]), int(ys[-1]) + 1
    out = Path(job["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    say(92, f"writing the JPEG ({x1 - x0} x {y1 - y0} px)")
    part = out.with_suffix(".writing.jpg")
    Image.fromarray(img[y0:y1, x0:x1]).save(part, "JPEG", quality=QUALITY, subsampling=0, optimize=False)
    c = np.asarray(reg["c"], float)
    meta = {"what": "sky-dome capture, drawn by the app at the telescope's pixel density (tools/dome_capture.py)",
            "centreRaDeg": round(math.degrees(math.atan2(c[1], c[0])) % 360, 6),
            "centreDecDeg": round(math.degrees(math.asin(max(-1.0, min(1.0, c[2])))), 6),
            "region": {k: reg[k] for k in ("c", "r", "u", "hwRad", "hhRad")},
            "pixels": {"w": x1 - x0, "h": y1 - y0, "renderedW": W, "renderedH": H, "crop": [x0, y0]},
            "arcsecPerPx": round(arcsec, 4), "pxPerDeg": round(3600 / arcsec, 1), "gain": gain,
            "tiles": {"made": tiles.made, "maxOrder": tiles.top, "arcsecPerPx": round(HP.pixel_arcsec(tiles.top, tiles.T), 3)}}
    jpeg_comment(part, json.dumps(meta))
    part.replace(out)
    # owner 12-20: "Snapshots could save with some information txt file" -- the integration behind the region beside it
    say(96, "adding up the subs behind it")
    info = None
    try:
        import snapshot_info
        info = str(snapshot_info.write({k: reg[k] for k in ("c", "r", "u", "hwRad", "hhRad")}, out))
    except Exception as e:                                      # noqa: BLE001 -- the picture stands without its notes
        print(f"snapshot notes not written: {type(e).__name__}: {e}"[:300], flush=True)
    res = {"ok": True, "file": str(out), "info": info, "w": x1 - x0, "h": y1 - y0, "mp": round((x1 - x0) * (y1 - y0) / 1e6, 1),
           "arcsec": round(arcsec, 2), "px_per_deg": round(3600 / arcsec), "bytes": out.stat().st_size,
           "covered_pct": round(100 * covered / (W * H), 1), "seconds": round(time.time() - t0, 1),
           "shrunk": shrink < 1}
    return res


if __name__ == "__main__":
    job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    try:
        r = capture(job)
    except SystemExit as e:
        r = {"ok": False, "error": str(e)}
    except Exception as e:                                      # noqa: BLE001 -- reported to the dome
        r = {"ok": False, "error": f"{type(e).__name__}: {e}"[:400]}
    print("@@DONE " + json.dumps(r), flush=True)
    raise SystemExit(0 if r.get("ok") else 1)
