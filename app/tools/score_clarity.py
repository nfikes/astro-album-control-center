#!/usr/bin/env python3
"""Score every published photograph for CLARITY, and write data/clarity.json.

Why this exists
---------------
A first-time visitor was watched using the gallery. What they saw first was
whatever happened to be at index 0, and the slideshow walked the album in a
shuffled order — so the first three pictures a stranger sees might be three
of the faintest things in it. The album is 166 objects deep and most people
decide in about five seconds whether it is worth their time.

So the slideshow opens with the strongest work. "Strongest" has to be
MEASURED, not asserted, or it is just the author's memory of which nights
went well. Three things are measured on the published JPEG itself — the
actual pixels a visitor sees, not the master, not the sub count:

  stars      how many point sources stand above the noise, per megapixel.
             A clear night with good focus resolves more of them. This is
             the same idea the cloud gate uses on subs
             (pipeline/detect_cloud_frames.py), on a stretched 8-bit image.

  structure  extended detail — nebulosity, dust lanes, spiral arms — as the
             standard deviation of a 4..16 px band-pass as a fraction of the
             image's dynamic range, gated so it only counts when it stands
             clear of the grain. It is what separates a
             photograph of the Veil from a photograph of grey soup.
             4..16 px is the band the finishers leave standing (the "murk"
             band), so it is also the band a viewer's eye lands on.

  cleanliness   pixel noise relative to the image's own dynamic range.
             A grainy frame reads as unfinished however much signal it has.

None of the three is enough alone. A dense globular scores enormously on
stars and nothing on structure; a smooth galaxy the reverse; a noisy stack
of either can beat both on raw counts while looking worse. The weighted sum
below (0.40 / 0.40 / 0.20) puts the Veil, M 31 and the Lagoon at the top and
the single-star and under-exposed fields at the bottom, which is the order a
person sorting prints by hand produces.

What the score is NOT
---------------------
It is not a measure of scientific worth, and not a ranking of the observer's
nights. It decides what a stranger sees first. A faint first-light frame of
something rare is worth exactly as much as it was before; it just should not
be the album's front door.

Caching: each photo's measurement is keyed by path + mtime + size, so a
re-run after a deposit measures only what changed. A full run over 270
photographs takes about a minute; an incremental one is instant.

Usage:
  python tools/score_clarity.py              # measure what changed, write
  python tools/score_clarity.py --all        # re-measure everything
  python tools/score_clarity.py --dry-run    # print the ranking, write nothing
  python tools/score_clarity.py --top 25     # how many rows to print
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
import os as _os_aw
import sys as _sys_aw
if _os_aw.path.join(str(ROOT), "tools") not in _sys_aw.path:
    _sys_aw.path.append(_os_aw.path.join(str(ROOT), "tools"))
from jsonfile import atomic_write_text  # noqa: E402 -- one crash-safe writer for data files (watertight 12-18)
PHOTOS_JSON = ROOT / "data" / "photos.json"
OUT_JSON = ROOT / "data" / "clarity.json"

# Everything is measured at this working size. Full resolution would measure
# the SENSOR's noise and star count rather than the picture's, and it would
# make the two images of one target incomparable when they were exported at
# different sizes. A fixed long side makes every photograph the same
# experiment.
WORK_LONG_SIDE = 900

# A star has to stand this far above the background noise to be counted.
# 6 sigma on a stretched JPEG is conservative: it ignores the grain that
# survives conditioning and still finds thousands in a rich field.
STAR_SIGMA = 6.0

# The smallest noise a THRESHOLD is allowed to assume, in 8-bit levels. An
# image that has been denoised hard measures sigma near zero, and 6 x nearly
# zero is a threshold every ripple in the picture clears: the lunar frame
# reported 62,000 "stars" per megapixel that way. A JPEG cannot carry
# detail below its own quantisation, so no threshold derived from noise
# should go under half a level. `grain` deliberately does NOT use this
# floor — a genuinely smooth image has genuinely low noise and has earned
# its cleanliness score.
QUANT_SIGMA = 0.5

# Normalisers. Both were set from the album's own spread (the 5th and 95th
# percentile of the measured values), so a score of 100 is reachable and a
# score of 0 means "nothing measurable", not "below average".
STARS_FULL = 2000.0      # stars per megapixel that saturate the star term
STRUCT_FULL = 0.060       # band-pass sigma as a fraction of dynamic range
GRAIN_FLOOR = 0.05       # noise at 5% of dynamic range scores zero for clean
COVERAGE_MIN = 0.01      # extended signal must fill 1% of the frame to count

W_STARS, W_STRUCT, W_CLEAN = 0.40, 0.40, 0.20

HEADER = (
    "Measured clarity per published photograph — star density, extended "
    "structure and cleanliness, combined into one 0-100 score. The public "
    "gallery's slideshow opens with the highest-scoring targets so a "
    "first-time visitor meets the album's strongest work first. Written by "
    "tools/score_clarity.py; do not hand-edit (a re-run overwrites it). The "
    "score decides presentation order and nothing else."
)


def _luma(path: Path) -> np.ndarray | None:
    """Published JPEG -> float32 luminance at WORK_LONG_SIDE, or None."""
    try:
        with Image.open(path) as im:
            im = im.convert("RGB")
            w, h = im.size
            if max(w, h) > WORK_LONG_SIDE:
                s = WORK_LONG_SIDE / max(w, h)
                # BILINEAR, not LANCZOS: a sharpening kernel invents
                # overshoot at every star edge, which would inflate the
                # very counts this is measuring.
                im = im.resize((max(1, round(w * s)), max(1, round(h * s))),
                               Image.BILINEAR)
            a = np.asarray(im, dtype=np.float32)
    except Exception as exc:                      # unreadable / truncated
        print(f"  ! {path.name}: {exc}")
        return None
    return 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]


def _noise_sigma(lum: np.ndarray) -> float:
    """Robust per-pixel noise, from neighbouring-pixel differences.

    The difference of two adjacent pixels is noise plus whatever real
    gradient lies between them; the MEDIAN absolute difference is dominated
    by the noise, because real structure occupies a minority of pixels.
    Dividing by sqrt(2) undoes the differencing of two noisy samples.
    """
    d = np.diff(lum, axis=0).ravel()
    if d.size == 0:
        return 1.0
    mad = float(np.median(np.abs(d - np.median(d))))
    return max(1.4826 * mad / math.sqrt(2.0), 1e-3)


def _box_blur(a: np.ndarray, r: int) -> np.ndarray:
    """Mean over a (2r+1) square, via an integral image. No SciPy needed."""
    if r < 1:
        return a
    pad = np.pad(a, r + 1, mode="edge")
    ii = pad.cumsum(0).cumsum(1)
    k = 2 * r + 1
    h, w = a.shape
    y0, x0 = 0, 0
    y1, x1 = y0 + k, x0 + k
    tot = (ii[y1:y1 + h, x1:x1 + w] - ii[y0:y0 + h, x1:x1 + w]
           - ii[y1:y1 + h, x0:x0 + w] + ii[y0:y0 + h, x0:x0 + w])
    return tot / float(k * k)


def _range(lum: np.ndarray) -> tuple[float, float]:
    """The frame's sky floor and its dynamic range above that floor.

    The floor is a low percentile: robust, and it is the sky even when the
    subject fills most of the frame. Taking the MEDIAN instead was wrong for
    exactly the frames that needed it most — on a solar disc the median IS
    the disc, so "is the sky here dark" answered yes across the whole Sun and
    28,000 granules were counted as stars.

    The bright end is the maximum of a 9x9 mean. A percentile cannot see a
    small object: Venus covers under a hundredth of a percent of its frame,
    so even the 99.9th percentile was empty sky, the range came out near
    zero, and everything divided by it exploded. A 9x9 mean keeps a real
    disc (it is far wider than 9 px) and averages a hot pixel down by 81.
    """
    floor = float(np.percentile(lum, 2.0))
    hi = float(_box_blur(lum, 4).max())
    return floor, max(hi - floor, 1.0)


def _star_count(lum: np.ndarray, sigma: float) -> int:
    """Local maxima standing STAR_SIGMA above a locally-estimated sky.

    Local, not global: a nebula's own glow raises the background under it,
    and a global threshold would count its bright interior as one enormous
    blob of stars. Subtracting a 16 px blur removes the glow and leaves the
    point sources.

    DARK SKY is required as well as height, because "a local maximum above
    the local background" also describes every crater rim on the Moon and
    every granule on the Sun — measured, 44,960 "stars" per megapixel on a
    lunar disc, which put the Moon at the top of the album. A star is a
    compact peak ON DARK SKY: the sky under it is close to the frame's own
    sky level. Terrain on a lit disc is nowhere near it. Testing the
    16 px background rather than the peak is what distinguishes them —
    comparing a peak with its own neighbourhood does not, because the
    background has already been subtracted out of both.
    """
    sky = _box_blur(lum, 16)
    flat = lum - sky
    floor, span = _range(lum)
    dark = sky < floor + 0.25 * span
    thr = STAR_SIGMA * max(sigma, QUANT_SIGMA)
    c = flat[1:-1, 1:-1]
    peak = (c > thr) & dark[1:-1, 1:-1]
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            n = flat[1 + dy:flat.shape[0] - 1 + dy,
                     1 + dx:flat.shape[1] - 1 + dx]
            # >= on one side of the origin only, so a flat-topped pair of
            # equal pixels is counted once instead of twice or not at all.
            peak &= c > n if (dy, dx) < (0, 0) else c >= n
    return int(peak.sum())


def measure(path: Path) -> dict | None:
    lum = _luma(path)
    if lum is None or lum.size < 64:
        return None
    sigma = _noise_sigma(lum)
    mpx = lum.size / 1e6

    stars = _star_count(lum, sigma)
    stars_per_mpx = stars / max(mpx, 1e-6)

    # Dynamic range from percentiles, not min/max: one hot pixel or one
    # clipped core must not set the scale for the whole frame.
    #
    # See _range: a low percentile for the sky floor, the peak of a 9x9
    # mean for the bright end. Both choices were forced by frames that broke
    # the obvious version.
    floor, dyn = _range(lum)
    grain = sigma / dyn

    # How much of the frame carries EXTENDED signal — anything above the sky
    # once 4 px of grain is averaged away. It separates "a picture" from "a
    # bright dot on black": the Veil covers half its frame, Neptune covers
    # 0.1% of its own. It gates the structure term below rather than scoring
    # on its own, because a rich star field is a fine photograph and has
    # almost no extended signal at all.
    coverage = float((_box_blur(lum, 4)
                      > floor + 5.0 * max(sigma, QUANT_SIGMA)).mean())

    # Extended structure: what survives a 4..16 px band-pass, as a fraction
    # of the image's own dynamic range. Stars are mostly smaller than 4 px
    # at this working size, so they contribute little and this stays a
    # nebula/dust measurement.
    #
    # Measured against the DYNAMIC RANGE, not against the noise. Dividing by
    # sigma was the first version and it is unbounded: a planetary stack is
    # smoothed until its noise is almost nothing, so the ratio ran to 6,682
    # and three solar-system frames scored a perfect 100 while the Veil did
    # not make the top twenty. Noise still has a say — through `grain`
    # below, and through the gate on the next line, which refuses to call
    # anything structure unless it stands clear of the grain it is made of.
    band = _box_blur(lum, 4) - _box_blur(lum, 16)
    band_sd = float(band.std())
    structure = (0.0 if (band_sd < 2.0 * max(sigma, QUANT_SIGMA)
                         or coverage < COVERAGE_MIN)
                 else band_sd / dyn)

    s_star = math.log10(1.0 + stars_per_mpx) / math.log10(1.0 + STARS_FULL)
    s_struct = structure / STRUCT_FULL
    s_clean = 1.0 - grain / GRAIN_FLOOR
    s_star = min(max(s_star, 0.0), 1.0)
    s_struct = min(max(s_struct, 0.0), 1.0)
    s_clean = min(max(s_clean, 0.0), 1.0)

    score = 100.0 * (W_STARS * s_star + W_STRUCT * s_struct + W_CLEAN * s_clean)
    st = path.stat()
    return {
        "score": round(score, 1),
        "stars": stars,
        "starsPerMpx": round(stars_per_mpx, 1),
        "structure": round(structure, 4),
        "coverage": round(coverage, 4),
        "grain": round(grain, 4),
        "mtime": round(st.st_mtime, 3),
        "size": st.st_size,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true",
                    help="re-measure every photo, ignoring the cache")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--top", type=int, default=15,
                    help="how many ranked rows to print (0 for none)")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    photos = json.loads(PHOTOS_JSON.read_text(encoding="utf-8"))
    by_object = photos.get("byObject") or {}

    cached = {}
    if OUT_JSON.exists() and not a.all:
        try:
            cached = (json.loads(OUT_JSON.read_text(encoding="utf-8"))
                      .get("byPath") or {})
        except ValueError:
            cached = {}

    by_path: dict[str, dict] = {}
    by_object_out: dict[str, dict] = {}
    measured = reused = missing = 0

    for obj_id, entries in by_object.items():
        best = None
        for e in entries:
            rel = e.get("path")
            if not rel:
                continue
            p = ROOT / rel
            if not p.exists():
                missing += 1
                continue
            st = p.stat()
            old = cached.get(rel)
            if (old and old.get("size") == st.st_size
                    and abs((old.get("mtime") or 0) - st.st_mtime) < 0.01):
                rec = dict(old)
                reused += 1
            else:
                rec = measure(p)
                if rec is None:
                    continue
                measured += 1
                if not a.quiet:
                    print(f"  measured {rel}  score {rec['score']:.1f}"
                          f"  stars {rec['stars']}"
                          f"  struct {rec['structure']:.2f}")
            rec["objId"] = obj_id
            by_path[rel] = rec
            if best is None or rec["score"] > by_path[best]["score"]:
                best = rel
        if best is not None:
            by_object_out[obj_id] = {
                "score": by_path[best]["score"],
                "best": best,
            }

    print(f"photos measured: {measured}   reused from cache: {reused}"
          f"   missing on disk: {missing}")
    if not by_path:
        print("nothing measured — is data/photos.json empty?")
        return 1

    if a.top:
        rank = sorted(by_object_out.items(), key=lambda kv: -kv[1]["score"])
        print(f"\n  top {min(a.top, len(rank))} objects by clarity:")
        for i, (oid, rec) in enumerate(rank[:a.top], 1):
            d = by_path[rec["best"]]
            print(f"   {i:3d}. {oid:<16} {rec['score']:5.1f}"
                  f"   stars/Mpx {d['starsPerMpx']:7.1f}"
                  f"   struct {d['structure']:6.4f}   grain {d['grain']:.4f}")
        print(f"\n  bottom 5:")
        for oid, rec in rank[-5:]:
            d = by_path[rec["best"]]
            print(f"        {oid:<16} {rec['score']:5.1f}"
                  f"   stars/Mpx {d['starsPerMpx']:7.1f}"
                  f"   struct {d['structure']:6.4f}   grain {d['grain']:.4f}")

    if a.dry_run:
        print("\n(dry run — nothing written)")
        return 0

    payload = {
        "note": HEADER,
        "weights": {"stars": W_STARS, "structure": W_STRUCT,
                    "cleanliness": W_CLEAN},
        "byObject": dict(sorted(by_object_out.items())),
        "byPath": dict(sorted(by_path.items())),
    }
    atomic_write_text(OUT_JSON, json.dumps(payload, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    print(f"\nwrote {OUT_JSON.relative_to(ROOT)}"
          f"  ({len(by_object_out)} objects, {len(by_path)} photos)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
