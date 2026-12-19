#!/usr/bin/env python3
"""The owner's signature, bottom left of every conditioned photo AS PUBLISHED (landscape) (owner 2026-11-28).

"can I make a watermark signature? We can put it in the bottom left of every image we
condition." -- an English and a Japanese signature, subtle (soft white, ~45%, ~4% of the
photo's short side tall).

    signature/           the owner's signature photos (any image; git-ignored)
    signature/marks/     the cleaned marks made from them (white ink on transparent PNG)

Only the SHIPPED photo is signed (pipelines.ship, the one door into photos/), after the copy,
so a re-render never signs twice. The render in output/, the stage images, the masters and the
sky dome (which leaves conditioned photos out) stay clean. A tool that measures a shipped photo
can skip the mark with box(w, h).

Under the English signature, in the bottom margin, the pipeline that made the photo: "ASIP 3" (owner 2026-12-13:
"Along with the signature can we put a little ASIP 3 at the bottom of every photo that gets it? ... underneath it?
then something like ASIP 4 can be put on there eventually"). The number is asip_tag()'s: the version in development
(one past the newest locked version in data/pipeline_versions.json), or the one a caller names.

    python pipeline/signature.py prepare          clean the photos in signature/ into marks
    python pipeline/signature.py preview <jpg>    a signed copy beside it, for a look
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, JpegImagePlugin

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "signature"
MARKS = SRC / "marks"
HEIGHT = 0.04      # a horizontal mark's height (the English), fraction of the photo's short side
VWIDTH = 0.8       # a vertical mark's width (the Japanese column), times HEIGHT: letters of a size
MARGIN = 0.03      # from the left and bottom edges
GAP = 0.015        # between marks
OPACITY = 0.54     # owner 2026-11-28: "a tad bit brighter maybe 20%" (was 0.45)
TONE = 1.0         # white (owner 2026-11-28: "set the text to white")
TAG_HEIGHT = 0.32  # the ASIP tag's letter height, times the English's height (owner 2026-12-13: "a little ASIP 3")
TAG_GAP = 0.15     # from the English's bottom to the tag's top, times the English's height
TAG_TRACK = 0.12   # letter spacing, times the font size (small caps read better spaced out)
TAG_OPACITY = 0.28  # owner 2026-12-13: "the ASIP watermark should be faint and not as bright as the signature" (~half)
TAG_FONT = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / "seguisb.ttf"   # Segoe UI Semibold
IMG = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def _ink(src: Path) -> np.ndarray:
    """0..1 ink strength from a photo of a signature (dark ink on light paper) or a drawing with
    a transparent background. Paper lighting is flattened by a max filter wider than the strokes."""
    im = ImageOps.exif_transpose(Image.open(src))
    if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
        a = np.asarray(im.convert("RGBA"), dtype=np.float32)[..., 3] / 255.0
        if a.min() < 0.9:                                   # a real transparent background
            return a
    g = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    if max(g.shape) > 2400:
        f = 2400 / max(g.shape)
        g = cv2.resize(g, (round(g.shape[1] * f), round(g.shape[0] * f)), interpolation=cv2.INTER_AREA)
    k = max(15, max(g.shape) // 50) | 1
    paper = cv2.GaussianBlur(cv2.dilate(g, np.ones((k, k), np.uint8)), (0, 0), k / 2)
    ink = np.clip((paper - g) / np.maximum(paper, 0.05), 0, 1)
    med = float(np.median(ink))
    s = 1.4826 * float(np.median(np.abs(ink - med))) or 1e-3
    lo = med + 5 * s
    strokes = ink[ink > lo]
    if strokes.size < 50:
        raise ValueError(f"{src.name}: no ink found")
    hi = max(float(np.percentile(strokes, 85)), lo + 0.05)
    return np.clip((ink - lo) / (hi - lo), 0, 1)


def clean(src: Path) -> np.ndarray:
    """The mark's alpha, cropped to the ink: specks and anything touching the photo's edge
    (table, paper edge, shadow) removed."""
    a = _ink(src)
    n, lab, st, _ = cv2.connectedComponentsWithStats((a > 0.3).astype(np.uint8), connectivity=8)
    H, W = a.shape
    total = float(st[1:, cv2.CC_STAT_AREA].sum()) or 1.0
    keep = np.zeros(n, bool)
    for i in range(1, n):
        x, y, w, h, area = st[i]
        edge = x == 0 or y == 0 or x + w >= W or y + h >= H
        keep[i] = area >= max(6, 0.001 * total) and not edge
    m = keep[lab]
    if not m.any():
        raise ValueError(f"{src.name}: nothing left after removing specks and edges")
    m = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0    # keep the soft stroke edges
    a = np.where(m, a, 0.0)
    ys, xs = np.nonzero(a > 0.05)
    pad = max(2, round(0.02 * max(int(np.ptp(ys)), int(np.ptp(xs)))))
    return a[max(ys.min() - pad, 0):ys.max() + pad + 1, max(xs.min() - pad, 0):xs.max() + pad + 1]


def prepare() -> list[Path]:
    MARKS.mkdir(parents=True, exist_ok=True)
    out = []
    for src in sorted(p for p in SRC.iterdir() if p.is_file() and p.suffix.lower() in IMG):
        a = clean(src)
        rgba = np.zeros(a.shape + (4,), np.uint8)
        rgba[..., :3] = 255
        rgba[..., 3] = np.round(a * 255).astype(np.uint8)
        dst = MARKS / f"{src.stem}.png"
        Image.fromarray(rgba, "RGBA").save(dst)
        print(f"  {src.name} -> signature/marks/{dst.name} ({a.shape[1]} x {a.shape[0]})")
        out.append(dst)
    return out


def marks() -> list[np.ndarray]:
    if not MARKS.is_dir():
        return []
    return [np.asarray(Image.open(p).convert("RGBA"), dtype=np.float32)[..., 3] / 255.0
            for p in sorted(MARKS.glob("*.png"))]


def asip_tag(src: Path | str | None = None) -> str:
    """"ASIP <n>" for a photo: the version a render's own path names ("dev_review/ASIP 3.0.0/..."), else the version in
    newest locked version in data/pipeline_versions.json (3.0.0 locked 2026-12-13 -> "ASIP 3" until an ASIP 4 render's
    own path says 4; before that, 2.0.0 locked -> "ASIP 3", the version in development). ASIP is
    named by whole numbers (owner 2026-12-12: "we will jsut stick to numbers for ASIP")."""
    m = re.search(r"ASIP (\d+)\.\d+", str(src or ""))
    if m:
        return f"ASIP {m.group(1)}"
    # owner 2026-12-13: "Do not put ASIP 3 watermark on barebones renders." The Barebones pipeline is not ASIP: no tag
    # (the run's child stages see ASIP_PIPELINE, a caller's placement ASIP_RENDER_PIPELINE)
    if any("barebones" in os.environ.get(k, "").lower() for k in ("ASIP_RENDER_PIPELINE", "ASIP_PIPELINE")):
        return ""
    # a render made under a named locked pipeline (match_milestone: ASIP_RENDER_PIPELINE="ASIP-2.0.0-locked") is that
    # version, whatever its path (owner 2026-12-13: NGC 6823/6604/2264/1055 re-rendered with ASIP 2)
    m = re.search(r"(\d+)\.\d+\.\d+", os.environ.get("ASIP_RENDER_PIPELINE", ""))
    if m:
        return f"ASIP {m.group(1)}"
    try:
        vs = json.loads((ROOT / "data" / "pipeline_versions.json").read_text(encoding="utf-8"))["versions"]
        locked = [int(str(v).split(".")[0]) for v, r in vs.items() if r.get("pipeline")]
        full = [int(str(v).split(".")[0]) for v, r in vs.items() if r.get("pipeline") and r.get("stage") != "topology"]
        # owner 2026-12-13 "make sure ASIP 3 is all locked up. Just like ASIP 2": once a version is fully locked it is the
        # tag until the next one exists (its renders live under dev_review/ASIP 4.0.0/..., the path rule above); before
        # any 3.x lock the version in development was the newest full lock + 1
        return f"ASIP {max(locked) if max(locked) > max(full) or max(full) >= 3 else max(full) + 1}"
    except (OSError, ValueError, KeyError):
        return "ASIP"


def _tag_mask(text: str, px: int) -> np.ndarray | None:
    """TEXT as an alpha mask (0..1) whose capital letters are PX tall: drawn large, letter by letter (tracked), then
    shrunk, so small sizes stay crisp."""
    if not text or px < 4:
        return None
    big = 200
    try:
        font = ImageFont.truetype(str(TAG_FONT), big)
    except OSError:
        font = ImageFont.load_default(size=big)
    track = TAG_TRACK * big
    wid = int(sum(font.getlength(c) for c in text) + track * len(text) + big)
    im = Image.new("L", (wid, 2 * big), 0)
    d = ImageDraw.Draw(im)
    x = big / 4
    for c in text:
        d.text((x, big / 2), c, fill=255, font=font)
        x += font.getlength(c) + track
    a = np.asarray(im, dtype=np.float32) / 255.0
    ys, xs = np.nonzero(a > 0.02)
    if not len(ys):
        return None
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    cap = font.getbbox("H")
    s = px / max(cap[3] - cap[1], 1)
    return np.clip(cv2.resize(a, (max(1, round(a.shape[1] * s)), max(1, round(a.shape[0] * s))),
                              interpolation=cv2.INTER_AREA), 0, 1)


def _layout(w: int, h: int, ms: list[np.ndarray], tag: str = "") -> list[tuple[int, int, np.ndarray]]:
    """An L in the bottom-left corner (owner 2026-11-28): horizontal marks (the English) along
    the bottom from the corner, vertical marks (the Japanese column) up the left edge above them;
    TAG ("ASIP 3") small under the English, in the bottom margin, from the same left edge."""
    s = min(w, h)
    eh = max(8, round(HEIGHT * s))
    vw = max(6, round(VWIDTH * eh))
    x0, y1, gap = round(MARGIN * s), h - round(MARGIN * s), round(GAP * s)
    out = []
    horiz = [a for a in ms if a.shape[1] >= a.shape[0]]
    x = x0
    for a in horiz:
        mw = max(1, round(a.shape[1] * eh / a.shape[0]))
        out.append((x, y1 - eh, cv2.resize(a, (mw, eh), interpolation=cv2.INTER_AREA)))
        x += mw + gap
    ytop, x = y1 - (eh + gap if horiz else 0), x0
    for a in (a for a in ms if a.shape[1] < a.shape[0]):
        mh = max(1, round(a.shape[0] * vw / a.shape[1]))
        out.append((x, max(ytop - mh, 0), cv2.resize(a, (vw, mh), interpolation=cv2.INTER_AREA)))
        x += vw + gap
    # owner 2026-12-13: "For every image in our pipeline we should watermark the edge with ASIP 2 or ASIP 3": the tag
    # goes on unsigned photos too, in the same place; fainter than the signature (pre-scaled: sign_array applies OPACITY)
    tm = _tag_mask(tag, round(TAG_HEIGHT * eh)) if tag else None
    if tm is not None:
        out.append((x0, y1 + round(TAG_GAP * eh), tm * (TAG_OPACITY / OPACITY)))
    return out


def box(w: int, h: int, tag: str | None = None) -> tuple[int, int, int, int] | None:
    """(x0, y0, x1, y1) of the signature (and its ASIP tag) on a w x h photo as the FILE stores it (top-left origin),
    or None. On a portrait file the signature sits where the landscape view's bottom left is."""
    turned = h > w
    lw, lh = (h, w) if turned else (w, h)
    lay = _layout(lw, lh, marks(), asip_tag() if tag is None else tag)
    if not lay:
        return None
    x0, y0 = min(x for x, _, _ in lay), min(y for _, y, _ in lay)
    x1, y1 = max(x + a.shape[1] for x, _, a in lay), max(y + a.shape[0] for _, y, a in lay)
    if not turned:
        return (x0, y0, x1, y1)
    # the landscape view is the file turned a quarter clockwise: file (x, y) = (yl, h - 1 - xl)
    return (y0, h - x1, y1, h - x0)


def sign_array(img: np.ndarray, ms: list[np.ndarray] | None = None, tag: str | None = None) -> np.ndarray:
    """A signed copy of an H x W x 3 image in 0..1 (unchanged when there is no mark).

    Placed on the LANDSCAPE view (owner 2026-11-28: "the signature should be on the side that we
    actually publish on the website, all the photos get published in landscape"): a portrait
    frame is turned a quarter clockwise -- the turn gallery.js gives it, and the one publish now
    bakes into the file -- signed bottom left, and turned back. TAG: the ASIP tag under it (None = asip_tag(),
    "" = none)."""
    ms = marks() if ms is None else ms
    tag = asip_tag() if tag is None else tag
    img = np.array(img, dtype=np.float32, copy=True)
    turned = img.shape[0] > img.shape[1]
    if turned:
        img = np.ascontiguousarray(np.rot90(img, k=-1))      # clockwise: the landscape view
    H, W = img.shape[:2]
    for x, y, a in _layout(W, H, ms, tag):
        a = a[: max(H - y, 0), : max(W - x, 0)] * OPACITY
        sl = img[y:y + a.shape[0], x:x + a.shape[1]]
        sl[:] = sl * (1 - a[..., None]) + TONE * a[..., None]
    return np.ascontiguousarray(np.rot90(img, k=1)) if turned else img


def sign_lossless(jpg: Path, dst: Path | None = None, tag: str | None = None, with_marks: bool = True) -> dict | None:
    """sign() for a JPEG without re-saving the photo: only the 16x16 blocks (MCUs) the marks touch are re-encoded (with
    the photo's own tables and subsampling); every other block keeps its exact DCT coefficients, so the picture outside
    the mark is bit-identical (owner 2026-12-13 installed jpeglib for this: the album's ASIP tag must not re-save the
    album). Returns {"mcus": n, "of": total} or None when there is nothing to draw. Raises when it cannot be done
    losslessly (no jpeglib, tables or block grid differ) -- the caller decides whether a full re-save is acceptable."""
    import jpeglib
    jpg = Path(jpg)
    dst = Path(dst or jpg)
    ms = marks() if with_marks else []
    tag = asip_tag() if tag is None else tag
    if (with_marks and not ms) or (not ms and not tag):
        return None
    src = Image.open(jpg)
    if not isinstance(src, JpegImagePlugin.JpegImageFile):
        raise ValueError("not a JPEG")
    old8 = np.asarray(src.convert("RGB"))
    new8 = np.round(np.clip(sign_array(old8.astype(np.float32) / 255.0, ms, tag), 0, 1) * 255).astype(np.uint8)
    changed = np.any(new8 != old8, axis=2)
    if not changed.any():
        return None
    tmp = dst.with_name(dst.name + ".signtmp.jpg")
    try:
        Image.fromarray(new8).save(tmp, "JPEG", qtables=src.quantization, subsampling=JpegImagePlugin.get_sampling(src))
        a, b = jpeglib.read_dct(str(jpg)), jpeglib.read_dct(str(tmp))
        comps = [c for c in ("Y", "Cb", "Cr") if getattr(a, c) is not None]
        if (not np.array_equal(np.asarray(a.qt), np.asarray(b.qt)) or not np.array_equal(a.quant_tbl_no, b.quant_tbl_no)
                or not np.array_equal(a.samp_factor, b.samp_factor)
                or any(getattr(a, c).shape != getattr(b, c).shape for c in comps)):
            raise ValueError("the re-encoded blocks would not match the photo's tables or block grid")
        sf = np.asarray(a.samp_factor)                       # per component (v, h)
        mv, mh = 8 * int(sf[:, 0].max()), 8 * int(sf[:, 1].max())
        H, W = changed.shape
        gy, gx = -(-H // mv), -(-W // mh)
        pad = np.zeros((gy * mv, gx * mh), bool)
        pad[:H, :W] = changed
        mcu = pad.reshape(gy, mv, gx, mh).any(axis=(1, 3))
        for k, c in enumerate(comps):
            A, B = getattr(a, c), getattr(b, c)
            bm = np.kron(mcu, np.ones((int(sf[k, 0]), int(sf[k, 1])), bool))
            m = np.zeros(A.shape[:2], bool)
            hh, ww = min(m.shape[0], bm.shape[0]), min(m.shape[1], bm.shape[1])
            m[:hh, :ww] = bm[:hh, :ww]
            A[m] = B[m]
        out = dst.with_name(dst.name + ".signout.jpg")
        a.write_dct(str(out))
        os.replace(out, dst)
    finally:
        tmp.unlink(missing_ok=True)
    return {"mcus": int(mcu.sum()), "of": int(mcu.size)}


def sign(jpg: Path, dst: Path | None = None, tag: str | None = None, with_marks: bool = True) -> bool:
    """Sign a JPEG in place (or into dst), keeping its quantisation, subsampling, EXIF and ICC; TAG as sign_array.
    False (untouched) when there is no mark yet. with_marks=False: the ASIP tag alone (an unsigned photo)."""
    ms = marks() if with_marks else []
    if with_marks and not ms:
        return False
    if not with_marks and not (asip_tag() if tag is None else tag):
        return False
    try:                                                     # a JPEG: only the marks' own blocks (sign_lossless)
        if sign_lossless(jpg, dst, tag, with_marks) is not None:
            return True
    except Exception:                                        # noqa: BLE001 -- no jpeglib / odd file: the full re-save
        pass
    src = Image.open(jpg)
    img = sign_array(np.asarray(src.convert("RGB"), dtype=np.float32) / 255.0, ms, tag)
    kw = {}
    if isinstance(src, JpegImagePlugin.JpegImageFile):
        kw = dict(qtables=src.quantization, subsampling=JpegImagePlugin.get_sampling(src))
    else:
        kw = dict(quality=95, subsampling=1)
    for k in ("exif", "icc_profile"):
        if src.info.get(k):
            kw[k] = src.info[k]
    Image.fromarray(np.round(np.clip(img, 0, 1) * 255).astype(np.uint8)).save(dst or jpg, "JPEG", **kw)
    return True


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["prepare"]:
        prepare()
    elif a[:1] == ["preview"] and len(a) > 1:
        p = Path(a[1])
        d = p.with_name(p.stem + "__signed.jpg")
        print("signed ->", d) if sign(p, d) else print("no marks yet: run prepare first")
    else:
        print(__doc__)
