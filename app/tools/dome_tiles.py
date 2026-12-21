"""The sky dome as ONE spherical picture in HEALPix tiles, see-through where nothing was photographed.

Owner 2026-12-13: "it isn't a bunch of overlapped pictures like the original one, it is one big picture rendered in
sections the way nasa does it" + "empty sections have alpha mask so that they are see through and what we are left with
is one big spherical image."

Input: tools/dome_survey.py build: every dome frame flattened and levelled to its neighbours, saved in its album photo's
pixel grid with coverage as alpha, plus its plate solve (dome_survey's frame list). Output: data/.dome_survey/tiles/Norder{k}/F{f}/{tx}_{ty}.webp (512 px, RGBA) + manifest.json.

How a tile is made (tools/healpix_tiles.py maps its pixels to the sky):
  * every frame covering the tile is sampled at the tile's own scale (frames pre-shrunk to it, so no aliasing);
  * TWO BANDS: the smooth light (> 8 px) is a weighted mean of every frame -- weight = depth x a 12% edge feather, so
    seams fade over a wide band; the fine detail (< 8 px) is weighted by weight^4, so the deepest frame's stars and
    texture win instead of two frames' detail averaging into mush;
  * the wide-camera Milky Way shot is a backdrop: the photos are laid over it, never averaged with it;
  * alpha = the union of the frames' coverage with a narrow 3% fade at the outer edge; tiles with no coverage are not
    written; the client shows the nearest coarser tile where a finer one does not exist.
Orders: 0..7 (3.2 arcsec/px at 7, the telescope's own 3.7) where a telescope frame covers; the wide camera alone stops at order 3 (51 arcsec/px,
its own sampling).
    python tools/dome_tiles.py [--max-order 7] [--preview]
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools")]
import dome_survey as DS  # noqa: E402
import healpix_tiles as HP  # noqa: E402

T = 512
TILES = DS.OUT / "tiles"
FEATHER_BLEND, FEATHER_ALPHA = 0.12, 0.03
LOW_SIGMA = 8.0                     # tile pixels: the split between smooth light and fine detail
WIDE_MAX_ORDER = 3
BG_GAIN = 0.62                      # sky_dome.js BG_GAIN: the backdrop sits a little under the photos
# The photo layer's black point brought down to the raw layer's (raw_sky_draw.SKY = 0 since 2026-12-14): one constant for
# every frame, no mask. Measured on the 20:54 bake: dark sky (p10 of a section) 8.0/255 in photo-only sections, 2.0/255
# in raw ones, so photo frames drew as lighter boxes (owner 12-14: "Let me know when the dome doesn't look weird anymore").
PHOTO_SKY_DROP = 6.0 / 255
RAW = os.environ.get("DOME_RAW", "1") != "0"      # the raw sky (tools/raw_sky.py), where it holds light
# Owner 2026-12-16: "I expect the sky dome to be a nearly perfect monolithic image of the sky." The album's photos under
# the raw layer each carry their own curve and their own sky, so wherever one showed (2,203 of 11,687 finest sections,
# and the rims of many more) the dome drew a box with an edge -- M 8's west side. Off: the dome is the raw sky alone
# (the telescope's own stacks fill the nights whose subs were never kept, raw_sky.stacks_on_disk); a place with no
# linear light stays empty for the planner to fill. DOME_PHOTOS=1 brings the photos back.
PHOTOS = os.environ.get("DOME_PHOTOS", "0") != "0"
# The album's `_raw.jpg` previews (a photo's unprocessed "before" side, made from our own master) carry the night's glow
# uncorrected. Measured on the 21:34 bake: they made the worst dark-sky floors of the dome (NGC 7793's preview: p10 44/255
# against 2.4 for the median section), the hazy boxes of owner 12-14 "the frames should not look all hazy". The raw layer
# already holds the same subs' light, levelled: a preview stays out when the raw layer covers RAW_PREVIEW_COVER of it or the
# same object has a finished photo in the dome (112 of 116 out). The few that stay are the only picture of their place;
# their own glow is fitted and taken off (glow_surface).
RAW_PREVIEW_COVER = 0.9
WORKERS, CACHE = 3, 8               # processes; prepared frames each keeps (~170 MB a frame at the finest order)


def raw_layer_share(f: dict) -> float:
    """How much of a frame (5 x 5 points inside it) lies where the raw layer holds at least one sub of light."""
    import raw_sky_add as A
    w = f["w"]
    iw, ih = w["image_size"]
    g = np.linspace(0.1, 0.9, 5)
    xs, ys = np.meshgrid(g * (iw - 1), g * (ih - 1))
    ra, dec = DS.pix2sky(xs.ravel(), ys.ravel(), w)                 # radians
    face, tx, ty, u, v = HP.tile_of(np.ravel(ra), np.ravel(dec), A.K)
    got = 0
    for i in range(len(face)):
        ws = 0.0
        for flt in ("IRCUT", "LP"):
            p = A.Sections.file(flt, (int(face[i]), int(tx[i]), int(ty[i])))
            if p.exists():
                ws += float(np.load(p)["w"][min(511, int(v[i] * 512)), min(511, int(u[i] * 512))])
        got += ws >= 1.0
    return got / len(face)


def previews_out(frames: list[dict]) -> set:
    """The `_raw` previews the dome leaves out (see RAW_PREVIEW_COVER)."""
    if not RAW:
        return set()
    finished = {f["obj"] for f in frames if f["kind"] == "display"}
    return {f["path"] for f in frames if f["kind"] == "raw"
            and (f["obj"] in finished or raw_layer_share(f) >= RAW_PREVIEW_COVER)}


def glow_surface(rgb: np.ndarray, valid: np.ndarray, n: int = 40) -> np.ndarray:
    """A frame's own sky glow: a quadratic per channel fitted to its dark parts, on n x n blocks (each block's 30th
    percentile); blocks standing above the fit (a nebula, a star cloud) are let go round by round, so they do not pull it
    up. The same six-number glow model raw_sky_add fits to every sub."""
    h, w = valid.shape
    ys, xs = np.linspace(0, h, n + 1).astype(int), np.linspace(0, w, n + 1).astype(int)
    P, V = [], []
    for j in range(n):
        for i in range(n):
            m = valid[ys[j]:ys[j + 1], xs[i]:xs[i + 1]] > 0
            if m.size == 0 or m.mean() < 0.8:
                continue
            P.append(((xs[i] + xs[i + 1]) / 2 / w - 0.5, (ys[j] + ys[j + 1]) / 2 / h - 0.5))
            V.append(np.percentile(rgb[ys[j]:ys[j + 1], xs[i]:xs[i + 1]][m], 30, axis=0))
    if len(P) < 12:
        return np.zeros_like(rgb)
    P, V = np.array(P), np.array(V)
    basis = lambda x, y: np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)          # noqa: E731
    B = basis(P[:, 0], P[:, 1])
    use = np.ones(len(P), bool)
    for _ in range(6):
        c, *_ = np.linalg.lstsq(B[use], V[use], rcond=None)
        e = V - B @ c
        s = 1.4826 * np.median(np.abs(e[use]), 0) + 1e-4
        use = (e < 2.0 * s).all(1)
        if use.sum() < 12:
            break
    yy, xx = np.mgrid[0:h, 0:w]
    return (basis((xx + 0.5) / w - 0.5, (yy + 0.5) / h - 0.5) @ c).astype(np.float32)


def smooth01(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


class Frame:
    def __init__(self, f: dict, entry: dict):
        self.path, self.w, self.kind = f["path"], f["w"], f["kind"]
        self.arcsec, self.depth = f["arcsec"], f["depth"]
        self.file = (DS.OUT / "match" if entry.get("matched") else DS.TEX) / entry["file"]   # dome_match.py's, when it ran
        self.key = hashlib.sha1(json.dumps([entry.get("tex"), f["depth"], f["kind"], self.w], sort_keys=True).encode()).hexdigest()
        iw, ih = self.w["image_size"]
        xs = np.array([0, iw - 1, 0, iw - 1, (iw - 1) / 2], float)
        ys = np.array([0, 0, ih - 1, ih - 1, (ih - 1) / 2], float)
        ra, dec = DS.pix2sky(xs, ys, self.w)
        v = HP.vec(ra, dec)
        self.centre = v[4]
        self.radius = float(np.arccos(np.clip(v[:4] @ self.centre, -1, 1)).max())
        self.dw = DS.depth_w(self.depth) if self.kind != "wide" else 1 / 64

    def prepare(self, scale_arcsec: float) -> dict:
        """The frame at the tile's scale: smooth band, detail band, blend weight, alpha."""
        a = cv2.imdecode(np.fromfile(str(self.file), np.uint8), cv2.IMREAD_UNCHANGED)
        top = float(np.iinfo(a.dtype).max)
        rgb = cv2.cvtColor(a[..., :3], cv2.COLOR_BGR2RGB).astype(np.float32) / top
        valid = (a[..., 3] > top / 2).astype(np.float32) if a.shape[2] == 4 else (a[..., :3].max(2) > 0).astype(np.float32)
        r = min(1.0, self.arcsec / scale_arcsec)
        if self.kind == "raw":                               # an unprocessed preview: its own glow comes off first
            rgb = np.maximum(rgb - glow_surface(rgb, valid), 0)
        rx = ry = 1.0
        if r < 1:
            size = (max(2, round(rgb.shape[1] * r)), max(2, round(rgb.shape[0] * r)))
            rx, ry = size[0] / rgb.shape[1], size[1] / rgb.shape[0]      # the true ratio: the size is whole pixels
            rgb = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA)
            valid = (cv2.resize(valid, size, interpolation=cv2.INTER_AREA) > 0.5).astype(np.float32)
        h, w = valid.shape
        d = cv2.distanceTransform(np.pad((valid > 0).astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]   # border = edge
        m = float(min(h, w))
        blur_v = cv2.GaussianBlur(valid, (0, 0), LOW_SIGMA)
        low = cv2.GaussianBlur(rgb * valid[..., None], (0, 0), LOW_SIGMA) / np.maximum(blur_v, 1e-3)[..., None]
        high = (rgb - low) * valid[..., None]
        return {"rx": rx, "ry": ry, "low": low.astype(np.float16), "high": high.astype(np.float16),
                "wb": (smooth01(d / (FEATHER_BLEND * m)) * self.dw).astype(np.float32),
                "fa": smooth01(d / (FEATHER_ALPHA * m)).astype(np.float32)}

    def touches(self, ra, dec) -> bool:
        """Does any of the tile lie on this frame? Asked of every 16th pixel, before the costly prepare()."""
        x, y = DS.sky2pix(ra, dec, self.w)
        m, (iw, ih) = 40 * max(1.0, 1 / self.arcsec), self.w["image_size"]
        step = max(float(np.abs(np.diff(x, axis=1)).max()), float(np.abs(np.diff(x, axis=0)).max()), m)
        return bool(((x > -step) & (x < iw + step) & (y > -step) & (y < ih + step)).any())

    def sample(self, P: dict, ra, dec):
        x, y = DS.sky2pix(ra, dec, self.w)
        X = ((x + 0.5) * P["rx"] - 0.5).astype(np.float32)
        Y = ((y + 0.5) * P["ry"] - 0.5).astype(np.float32)
        rm = lambda img: cv2.remap(img, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return rm(P["low"].astype(np.float32)), rm(P["high"].astype(np.float32)), rm(P["wb"]), rm(P["fa"])


def tiles_for(fr: Frame, k: int) -> set:
    iw, ih = fr.w["image_size"]
    n = 48 if fr.kind == "wide" else 28
    gx, gy = np.meshgrid(np.linspace(0, iw - 1, n), np.linspace(0, ih - 1, int(n * ih / iw) + 2))
    ra, dec = DS.pix2sky(gx.ravel(), gy.ravel(), fr.w)
    f, tx, ty, _, _ = HP.tile_of(ra, dec, k)
    return set(zip(f.tolist(), tx.tolist(), ty.tolist()))


def tile_cap(k: int, f: int, tx: int, ty: int):
    n = 2 ** k
    u = np.array([0, 1, 0, 1, 0.5])
    v = np.array([0, 0, 1, 1, 0.5])
    ra, dec = HP.xyf2ang((tx + u) / n, (ty + v) / n, f)
    p = HP.vec(ra, dec)
    return p[4], float(np.arccos(np.clip(p[:4] @ p[4], -1, 1)).max())


def near_tile(k: int, key: tuple, frames: list) -> list:
    c, rad = tile_cap(k, *key)
    return [fr for fr in frames if math.acos(min(1.0, max(-1.0, float(fr.centre @ c)))) < fr.radius + rad]


def render_tile(k: int, key: tuple, frames: list, cache: OrderedDict, scale: float):
    f, tx, ty = key
    near = near_tile(k, key, frames)
    if not near:
        return None
    ra, dec = HP.tile_pixels(k, f, tx, ty, T)
    ra, dec = ra.astype(np.float64), dec.astype(np.float64)
    Wl = np.zeros((T, T), np.float32); Sl = np.zeros((T, T, 3), np.float32)
    Wh = np.zeros((T, T), np.float32); Sh = np.zeros((T, T, 3), np.float32)
    keep = np.ones((T, T), np.float32)                       # prod(1 - alpha_i): soft union
    back, ba = np.zeros((T, T, 3), np.float32), np.zeros((T, T), np.float32)
    for fr in near:
        if not fr.touches(ra[::16, ::16], dec[::16, ::16]):
            continue
        ck = (fr.path, scale)
        if ck not in cache:
            cache[ck] = fr.prepare(scale)
            while len(cache) > CACHE:
                cache.popitem(last=False)
        cache.move_to_end(ck)
        low, high, wb, fa = fr.sample(cache[ck], ra, dec)
        if fa.max() <= 0:
            continue
        if fr.kind == "wide":                                # the Milky Way shot is a backdrop: photos replace it
            back, ba = (low + high) * BG_GAIN, fa
            continue
        Wl += wb; Sl += wb[..., None] * low
        w4 = wb ** 4
        Wh += w4; Sh += w4[..., None] * high
        keep *= 1 - fa
    photo = 1 - keep
    alpha = photo + ba * (1 - photo)
    if alpha.max() < 1 / 255:
        return None
    rgb = Sl / np.maximum(Wl, 1e-12)[..., None] + Sh / np.maximum(Wh, 1e-30)[..., None]
    rgb[Wl <= 0] = 0
    rgb = np.maximum(rgb - PHOTO_SKY_DROP, 0)
    back = np.maximum(back - PHOTO_SKY_DROP * BG_GAIN, 0)
    rgb = (rgb * photo[..., None] + back * (ba * (1 - photo))[..., None]) / np.maximum(alpha, 1e-6)[..., None]
    out = np.dstack([np.clip(rgb, 0, 1), alpha]) * 255 + 0.5
    return out.astype(np.uint8)


def save_webp(path: Path, rgba: np.ndarray) -> int:
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgba, "RGBA").save(path, "WEBP", quality=86, method=4)
    return path.stat().st_size


def _morton(key: tuple) -> tuple:
    """Neighbouring tiles next to each other: a worker then reuses the frames it has prepared."""
    f, x, y = key
    return f, sum(((x >> b & 1) << (2 * b)) | ((y >> b & 1) << (2 * b + 1)) for b in range(10))


LIN = np.where(np.arange(256) <= 10, np.arange(256) / 255 / 12.92, ((np.arange(256) / 255 + 0.055) / 1.055) ** 2.4).astype(np.float32)


# Owner 12-21, the V zoomed out ("more noticeable when you zoom out just a bit"): the 2x2 mean below is a slanted block on
# the polar caps, so stars leaned opposite ways across the RA 0/6/12/18 h lines. Before the mean the finer light is blurred
# along its short axis by ROUND_AFAR / 6 x (lmax G^-1 - I) finer texels (raw_sky_draw.equalize: the 2x2 mean's 0.25 plus
# half the coarse bilinear's 4/6 = 0.583), less what the finest sections already got (raw_sky_draw.EQUALIZE). Measured at
# Caroline's Rose with anisotropic filtering (sky_dome.js): lean east/west 0.24/0.16 -> 0.12/0.04. From order ROUND_FROM
# up only: below it a section spans too much sky for one pixel shape. 0: as before.
# 12-21 sweep on the real app's renders (V = the lean that flips across the line; before the fix 0.171 at 1.6 deg, 0.031 at
# 2.5): 3.5 gave 0.060 / 0.032 / 0.086 / 0.030 at 1.6 / 2.0 / 2.5 / 3.2 deg; minified with anisotropic filtering the
# strong blur over-rounds and the lean turns over at 2.5. 1.5 gave 0.078 / 0.057 / 0.024 / 0.038: no view worse than before.
ROUND_AFAR, ROUND_FROM = 1.5, 4


def from_afar(k: int, key: tuple, wide) -> np.ndarray | None:
    """A section as its four finer ones look from twice as far away (owner 2026-12-14: "It should zoom like how it should
    if you were looking at the image from afar", "Not change any colors or brightness"): every 2x2 pixels become one,
    averaged in LIGHT, as an eye does it. Averaging the stored values instead loses most of a star at every step.
    `wide` = the Milky Way backdrop's own section at its finest level, laid under the photos."""
    from PIL import Image
    f, tx, ty = key
    big = np.zeros((2 * T, 2 * T, 4), np.float32)              # premultiplied light + coverage
    for q in range(4):
        p = tile_file(k + 1, (f, 2 * tx + (q & 1), 2 * ty + (q >> 1)))
        if not p.exists():
            continue
        a = np.asarray(Image.open(p).convert("RGBA"))
        al = a[..., 3:].astype(np.float32) / 255
        x, y = (q & 1) * T, (q >> 1) * T
        big[y:y + T, x:x + T] = np.dstack([LIN[a[..., :3]] * al, al])
    if ROUND_AFAR and k >= ROUND_FROM and big[..., 3].max() > 0:
        import raw_sky_draw as RD
        n = 1 << (k + 1)
        J = RD.pixel_axes(f, (2 * tx + 1) / n, (2 * ty + 1) / n, 1 / (n * T))       # this section's middle, a finer texel
        al_ = ROUND_AFAR - ((RD.EQUALIZE or 0) if k + 1 == RD.K else 0)
        P = 8
        big = np.clip(RD.equalize(np.pad(big, ((P, P), (P, P), (0, 0)), mode="reflect"), J, al_), 0, None)[P:-P, P:-P]
    m = big.reshape(T, 2, T, 2, 4).mean(axis=(1, 3))
    if wide is not None:
        al = wide[..., 3:].astype(np.float32) / 255
        m += np.dstack([LIN[wide[..., :3]] * al, al]) * (1 - m[..., 3:])
    al = m[..., 3:]
    if al.max() < 1 / 255:
        return None
    v = m[..., :3] / np.maximum(al, 1e-6)
    v = np.where(v <= 0.0031308, v * 12.92, 1.055 * np.maximum(v, 1e-9) ** (1 / 2.4) - 0.055)
    v[al[..., 0] <= 0] = 0
    return (np.clip(np.dstack([v, al]), 0, 1) * 255 + 0.5).astype(np.uint8)


_FR: list = []
_CACHE: OrderedDict = OrderedDict()                          # a worker's prepared frames live across its chunks


def _init(paths_idx: dict, out: set = frozenset()) -> None:
    cv2.setNumThreads(2)
    _FR[:] = [Frame(f, paths_idx[f["path"]]) for f in DS.dome_frames() if f["path"] in paths_idx and f["path"] not in out]


def section(k: int, key: tuple, scale: float):
    """One finest section: the raw sky where raw subs reach (raw_sky_draw.py), under it the photos of the nights whose raw
    subs are gone."""
    raw = None
    if RAW:
        import raw_sky_draw as RD
        raw = RD.section(key)
    if not PHOTOS:
        if raw is None or raw[1].max() < 1 / 255:
            return None
        return (np.dstack([raw[0], raw[1]]) * 255 + 0.5).astype(np.uint8)
    if raw is not None and raw[1].min() >= 1:
        return (np.dstack([raw[0], raw[1]]) * 255 + 0.5).astype(np.uint8)
    rgba = render_tile(k, key, _FR, _CACHE, scale)
    if raw is None:
        return rgba
    rgb, a = raw
    if rgba is None:
        return (np.dstack([rgb, a]) * 255 + 0.5).astype(np.uint8) if a.max() >= 1 / 255 else None
    b = rgba[..., 3].astype(np.float32) / 255
    al = a + b * (1 - a)
    c = (rgb * a[..., None] + rgba[..., :3].astype(np.float32) / 255 * (b * (1 - a))[..., None]) / np.maximum(al, 1e-6)[..., None]
    return (np.dstack([np.clip(c, 0, 1), al]) * 255 + 0.5).astype(np.uint8)


def _chunk(job: tuple) -> tuple:
    k, keys, scale = job
    done = []
    for key in keys:
        rgba = section(k, key, scale)
        if rgba is not None:
            save_webp(tile_file(k, key), rgba)
            done.append(key)
    return len(keys), done


def tile_file(k: int, key: tuple) -> Path:
    return TILES / f"Norder{k}" / f"F{key[0]}" / f"{key[1]}_{key[2]}.webp"


def build(max_order: int) -> int:
    from concurrent.futures import ProcessPoolExecutor, as_completed
    idx = DS._jl(DS.OUT / "index.json").get("frames") or {}
    if not idx:
        print("no survey index: run `dome_survey.py build` first")
        return 1
    for path, m in (DS._jl(DS.OUT / "match.json").get("frames") or {}).items():
        if path in idx and m.get("tex") and (DS.OUT / "match" / m["file"]).exists():
            idx[path] = {**idx[path], "file": m["file"], "tex": m["tex"], "matched": True}
    all_frames = DS.dome_frames()
    out = previews_out(all_frames)
    frames = [Frame(f, idx[f["path"]]) for f in all_frames
              if f["path"] in idx and f["path"] not in out and (DS.TEX / idx[f["path"]]["file"]).exists()]
    print(f"{len(frames)} survey frames ({sum(fr.kind == 'wide' for fr in frames)} wide); {len(out)} unprocessed previews left "
          f"to the raw layer, {sum(fr.kind == 'raw' for fr in frames)} kept with their own glow taken off", flush=True)
    if not PHOTOS:
        print("photo layer off: the dome is the raw sky alone (DOME_PHOTOS=1 puts the photos back under it)", flush=True)
        frames = []
    t0, man, total = time.time(), {}, 0
    # a section is made again only when a frame near it changed (picture, depth, solve) or this file's maths did
    import inspect
    src = "".join(inspect.getsource(x) for x in (Frame, section, render_tile, save_webp, glow_surface, HP.xyf2ang, HP.tile_pixels, DS.sky2pix, DS._bend, DS.depth_w))
    src += repr(sorted(out))                                  # a preview let in or out changes the sections it touched
    code = hashlib.sha1((src + repr((T, FEATHER_BLEND, FEATHER_ALPHA, LOW_SIGMA, BG_GAIN, PHOTO_SKY_DROP, PHOTOS))).encode()).hexdigest()[:8]
    was = DS._jl(TILES / "keys.json")
    TILES.mkdir(parents=True, exist_ok=True)
    if DS._jl(TILES / "manifest.json").get("max_order") != max_order:
        (TILES / "manifest.json").unlink(missing_ok=True)      # never describe a half-baked sky
    known = {p: e for p, e in idx.items() if (DS.TEX / e["file"]).exists()}
    keys_now: dict = {}
    made = kept = 0
    pool = ProcessPoolExecutor(WORKERS, initializer=_init, initargs=(known, frozenset(out)))
    for k in [max_order]:                                     # from the photos; the coarser levels follow from this one
        listers = [fr for fr in frames if fr.kind != "wide" or k <= WIDE_MAX_ORDER]   # deep tiles: telescope only
        keys = set().union(*(tiles_for(fr, k) for fr in listers)) if listers else set()
        raws = {}
        if RAW and k == 7:
            import raw_sky_draw as RD
            raws = RD.stamps()
            print(f"{len(raws)} sections hold raw light, {len(keys - set(raws))} more only photos", flush=True)
        keys = sorted(keys | set(raws), key=_morton)
        scale = HP.pixel_arcsec(k, T)
        sig = {key: hashlib.sha1((code + raws.get(key, "") + "".join(sorted(fr.key for fr in near_tile(k, key, frames)))).encode()).hexdigest()[:16]
               for key in keys}
        name = lambda key: f"{k}/{key[0]}_{key[1]}_{key[2]}"                                       # noqa: E731
        done = [key for key in keys if was.get(name(key)) == sig[key] and tile_file(k, key).exists()]
        empty = [key for key in keys if was.get(name(key)) == "empty:" + sig[key]]
        kept += len(done)
        todo = sorted(set(keys) - set(done) - set(empty), key=_morton)
        seen = 0
        for fut in as_completed([pool.submit(_chunk, (k, todo[i:i + 32], scale)) for i in range(0, len(todo), 32)]):
            n, got = fut.result()
            seen += n
            done += got
            DS.wl(90 * seen / len(todo), f"order {k}: section {seen}/{len(todo)} ({scale:.1f} arcsec/px)")
        have = set(done)
        made += len(have & set(todo))
        keys_now.update({name(key): sig[key] if key in have else "empty:" + sig[key] for key in keys})
        (TILES / "keys.json").write_text(json.dumps({**was, **keys_now}), encoding="utf-8")        # a stopped bake resumes
        size = sum(tile_file(k, key).stat().st_size for key in have)
        total += size
        man[str(k)] = sorted(f"{a}_{b}_{c}" for a, b, c in have)
        print(f"order {k}: {len(have)} sections, {len(todo)} made, {size / 1e6:.1f} MB ({scale:.1f} arcsec/px)", flush=True)
    pool.shutdown()
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image
    lcode = hashlib.sha1((inspect.getsource(from_afar) + code + "finer level pruned first" + repr((ROUND_AFAR, ROUND_FROM))).encode()).hexdigest()[:8]   # 12-15: remake what stale files fed
    wides, wcache = [fr for fr in frames if fr.kind == "wide"], OrderedDict()
    lname = lambda k, key: f"{k}/{key[0]}_{key[1]}_{key[2]}"                                       # noqa: E731

    def prune(k):
        """Take a level's sections this bake did not make off the disk BEFORE the coarser level is built from it:
        from_afar reads whatever finer files exist, so a sky held out of the finest level (owner 12-15: Zeta Sculptoris'
        bright night) went on showing from afar, in steps the shape of the finer sections."""
        keep = {str(tile_file(k, tuple(map(int, x.split("_"))))) for x in man[str(k)]}
        for old in (TILES / f"Norder{k}").rglob("*.webp"):
            if str(old) not in keep:
                old.unlink()
    prune(max_order)
    for k in range(max_order - 1, -1, -1):
        kids: dict = {}
        for x in man[str(k + 1)]:
            f, tx, ty = map(int, x.split("_"))
            kids.setdefault((f, tx >> 1, ty >> 1), []).append(keys_now[lname(k + 1, (f, tx, ty))])
        under = {}
        if k == WIDE_MAX_ORDER and wides:
            for key in set().union(*(tiles_for(fr, k) for fr in wides)):
                under[key] = None
                kids.setdefault(key, [])
        sig = {key: hashlib.sha1((lcode + "".join(sorted(v)) + (wides[0].key if key in under else "")).encode()).hexdigest()[:16]
               for key, v in kids.items()}
        have = {key for key in kids if was.get(lname(k, key)) == sig[key] and tile_file(k, key).exists()}
        kept += len(have)
        todo = sorted(set(kids) - have, key=_morton)
        for key in todo:
            if key in under:
                under[key] = render_tile(k, key, wides, wcache, HP.pixel_arcsec(k, T))

        def one(key):
            rgba = from_afar(k, key, under.get(key))
            if rgba is None:
                return None
            p = tile_file(k, key)
            p.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rgba, "RGBA").save(p, "WEBP", quality=92, method=4)
            return key
        with ThreadPoolExecutor(6) as ex:
            new = {key for key in ex.map(one, todo) if key}
        have |= new
        made += len(new)
        keys_now.update({lname(k, key): sig[key] if key in have else "empty:" + sig[key] for key in kids})
        (TILES / "keys.json").write_text(json.dumps({**was, **keys_now}), encoding="utf-8")
        size = sum(tile_file(k, key).stat().st_size for key in have)
        total += size
        man[str(k)] = sorted(f"{a}_{b}_{c}" for a, b, c in have)
        prune(k)
        DS.wl(90 + 10 * (max_order - k) / max_order, f"level {k}: the finer one seen from afar")
        print(f"order {k}: {len(have)} sections, {len(new)} made, {size / 1e6:.1f} MB ({HP.pixel_arcsec(k, T):.1f} arcsec/px)", flush=True)
    (TILES / "keys.json").write_text(json.dumps(keys_now), encoding="utf-8")
    wanted = {str(tile_file(int(k), tuple(map(int, x.split("_"))))) for k, v in man.items() for x in v}
    for old in TILES.rglob("*.webp"):                          # sections no frame covers any more
        if str(old) not in wanted:
            old.unlink()
    print(f"{made} sections made, {kept} kept from the last bake", flush=True)
    (TILES / "manifest.json").write_text(json.dumps(
        {"made": time.strftime("%Y-%m-%d %H:%M"), "survey": DS._jl(DS.OUT / "index.json").get("made"), "tile": T, "max_order": max_order, "frames": len(frames),
         "scheme": "healpix nested faces; pixel (i,j) = face point ((tx+(i+0.5)/T)/2^k, (ty+(j+0.5)/T)/2^k)",
         "orders": man, "bytes": total}, indent=1), encoding="utf-8")
    print(f"tiles: {sum(len(v) for v in man.values())} files, {total / 1e6:.1f} MB, {time.time() - t0:.0f} s", flush=True)
    return write_objects()


# Owner 2026-12-17: "There are a bunch of missing circles, some for some obvious targets like the monkey head nebula and
# jellyfish nebula, every new frame in the dome should get circles for their targets if there are any in the frames."
# The dome circled only objects inside an album photo (sky_dome.js computeImaged); since the photo layer went off
# (12-16) the dome is the raw sky, and its frames reach places no photo does. So the draw lists every catalogue object
# whose centre lies on photographed sky: alpha >= OBJ_ALPHA at the finest order, read from the sections the dome shows
# (never a coarser order, whose alpha is an average that bleeds past the edge). Same ids the app's catalogue uses
# (catalog.json, then OpenNGC); the dome circles an object when its own id is listed.
CATALOGUES = (ROOT / "data" / "catalog.json", ROOT / "data" / "openngc.json")
OBJ_ALPHA = 0.5


def dome_objects(man: dict) -> list:
    k = int(man.get("max_order") or 0)
    finest = {"orders": {str(k): (man.get("orders") or {}).get(str(k), [])}}
    if not finest["orders"][str(k)]:
        return []
    ids, ra, dec = [], [], []
    for p in CATALOGUES:
        for o in DS._jl(p).get("objects") or []:
            if isinstance(o.get("ra"), (int, float)) and isinstance(o.get("dec"), (int, float)) and o.get("id"):
                ids.append(o["id"])
                ra.append(o["ra"] * 15.0)                     # catalogue RA is in hours
                dec.append(o["dec"])
    a = sample_sky(np.radians(np.array(ra)), np.radians(np.array(dec)), k, finest)[:, 3]
    return sorted({i for i, v in zip(ids, a) if v >= OBJ_ALPHA})


def write_objects() -> int:
    p = TILES / "manifest.json"
    man = DS._jl(p)
    if not man.get("orders"):
        return 0
    man["objects"] = dome_objects(man)
    p.write_text(json.dumps(man, indent=1), encoding="utf-8")
    print(f"circles: {len(man['objects'])} catalogue objects lie on the dome's photographed sky", flush=True)
    return 0


def sample_sky(ra, dec, max_order: int, man: dict):
    """Read the tile pyramid at sky points (deepest tile that exists), RGBA float 0..1 -- what the dome will show."""
    out = np.zeros(ra.shape + (4,), np.float32)
    todo = np.ones(ra.shape, bool)
    for k in range(max_order, -1, -1):
        have = set(man["orders"].get(str(k), []))
        f, tx, ty, u, v = HP.tile_of(ra, dec, k)
        keys = np.char.add(np.char.add(np.char.add(np.char.add(f.astype(str), "_"), tx.astype(str)), "_"), ty.astype(str))
        for key in np.unique(keys[todo]):
            if key not in have:
                continue
            m = todo & (keys == key)
            ff, xx, yy = key.split("_")
            from PIL import Image
            img = np.asarray(Image.open(TILES / f"Norder{k}" / f"F{ff}" / f"{xx}_{yy}.webp").convert("RGBA"), np.float32) / 255
            n = int(m.sum())                                   # OpenCV wants a grid, not one 100,000-row column
            pad = -n % 512
            X, Y = (np.pad((c[m] * T - 0.5).astype(np.float32), (0, pad)).reshape(-1, 512) for c in (u, v))
            out[m] = cv2.remap(img, X, Y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(-1, 4)[:n]
            todo &= ~m
    return out


def preview() -> int:
    """Gnomonic views read back FROM THE TILES (proves the mapping end to end), transparent shown as a checkerboard."""
    man = DS._jl(TILES / "manifest.json")
    if not man:
        return 1
    dst = DS.OUT / "preview"
    dst.mkdir(parents=True, exist_ok=True)
    for name, ra0, dec0, fov in (("cygnus", 310, 40, 16), ("scutum_aquila", 279, -8, 18), ("orion", 84, 0, 14),
                                 ("allsky_band", None, None, None)):
        if ra0 is None:                                       # equirectangular overview of everything at order 3
            W, H = 2400, 1200
            ra = np.linspace(2 * math.pi, 0, W)[None, :].repeat(H, 0)
            dec = np.linspace(math.pi / 2, -math.pi / 2, H)[:, None].repeat(W, 1)
            rgba = sample_sky(ra, dec, min(3, man["max_order"]), man)
        else:
            W = H = 1400
            s = math.tan(math.radians(fov / 2))
            xi, eta = np.meshgrid(np.linspace(s, -s, W), np.linspace(s, -s, H))
            d0, r0 = math.radians(dec0), math.radians(ra0)
            rho = np.hypot(xi, eta); c = np.arctan(rho); sc, cc = np.sin(c), np.cos(c)
            dec = np.arcsin(cc * math.sin(d0) + np.where(rho > 0, eta * sc * math.cos(d0) / np.maximum(rho, 1e-12), 0))
            ra = r0 + np.arctan2(xi * sc, rho * math.cos(d0) * cc - eta * math.sin(d0) * sc)
            rgba = sample_sky(np.mod(ra, 2 * math.pi), dec, man["max_order"], man)
        chk = ((np.indices(rgba.shape[:2]).sum(0) // 16) % 2)[..., None] * 0.12 + 0.18
        img = rgba[..., :3] * rgba[..., 3:] + chk * (1 - rgba[..., 3:])
        cv2.imwrite(str(dst / f"tiles_{name}.jpg"), cv2.cvtColor((img * 255).astype(np.uint8), cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"preview {name}: covered {100 * float((rgba[..., 3] > 0.5).mean()):.1f}%", flush=True)
    return 0


def main() -> int:
    mo = int(sys.argv[sys.argv.index("--max-order") + 1]) if "--max-order" in sys.argv else 7
    if "--objects-only" in sys.argv:                           # the circles' list again, without drawing a section
        return write_objects()
    rc = 0 if "--preview-only" in sys.argv else build(mo)
    if rc == 0 and ("--preview" in sys.argv or "--preview-only" in sys.argv):
        rc = preview()
    DS.wl(100, "dome tiles ready")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
