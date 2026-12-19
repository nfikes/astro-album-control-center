"""2x processing: the pipeline's default for CFA-drizzle targets (owner, 2026-11-26).

The owner's idea (2026-11-25): stack and drizzle at 2x, run the pipeline on the
upsized image, shrink it back to the normal size, so the pipeline works on finer data
instead of data "muddled into one pixel". Measured on 7 targets (variant G,
shipping_review/2026-11-26_2x_before_after): stars 3-8% sharper, sky noise at 0-8 px
10-35% lower. Owner: "everything is pulled in a bit and sharper which give us a good
basis if we want to tweak. Let's make it the default in the pipeline."

STACK   build(t): the master's OWN recipe (its stack_auto.ssf: same dark, per-frame sky,
        frame filters, pinned reference, frame_sky A/B) at -scale=2.0 with the crop
        doubled, from the master's own sub list. Batched to fit the disk, with the
        pinned frame in every batch so every batch lands on the same grid. The batch
        masters are matched to the first by a linear fit and averaged per pixel over
        the batches that HOLD data there.
HOLES   CFA drizzle leaves a red or blue output pixel at exactly 0 where no frame's
        drop landed. In a thin corner that is common: IC 1287's alt-az corner had 12%
        of its R and B pixels empty, which stretched into a green block with a purple
        glow round it (the background model chasing the block). Owner: "If there are
        no two pixels to drizzle, like on the edges of pictures, we just need to use
        whatever pixels are around". So a 0 is "no data", never a value: the batches
        are averaged without it, and a pixel no batch covers is filled from the
        pixels around it (normalised convolution, the smallest radius that has data).
RENDER  prepare(t, work) returns the 2x master's GraXpert output; the driver's
        --supersample mode renders 1x first (as before, for the tone), renders the 2x
        frame with that tone frozen and the pixel-scale knobs doubled (colour
        smoothing kept: doubling it cost 8-10% of the subject's colour, variant E),
        and shrinks it to the 1x render's size with INTER_AREA.

Classic stacks (thin ones, and CLASSIC_TARGETS) stay 1x: supersampling without
drizzle measured worse (2026-11-25). So do the telescope's own stacks (master_from).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import registration_record as RR  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

SCALE = 2
VERSION = 2                       # bump when the 2x stack recipe changes: masters rebuild (v2 2026-11-29: the cloud-glow reference fix -- v1 2x masters lost stars' wings and nebulae)
# Scratch per byte of subs, measured on the 2x experiments (2026-11-25): the converted
# sequence (1x), every registered frame as RGB float at 4x the pixels, drizzle weights.
SCRATCH_PER_SUB_BYTE_2X = 31.0
FRAME_SKY_EXTRA = 24.0            # frame_sky's A/B copies the registered sequence
DISK_MARGIN = 40e9                # left free for whatever else runs (renders, 1x stacks)
MIN_BATCH = 30                    # fewer frames per batch than this: not enough disk
MIN_SUBS_ON_DISK = 0.9            # of the master's own list; below it the 2x is not like-for-like
STACK_SLOTS = 1                   # one 2x stack at a time: each sizes itself to the free disk
RENDER_SLOTS = 2                  # 2x renders hold ~4x the pixels: two at a time in 31 GB
SIRIL_MEM_RATIO_2X = 0.6          # share of free RAM a 2x stack may take (Siril's setmem)
SIRIL_MEM_RATIO_DEFAULT = 0.9     # Siril's own config value, put back at the end of each batch
LOCKS = Path(tempfile.gettempdir()) / "astro_supersample_locks"


def _P():
    import pipelines as P         # late: pipelines imports this module inside condition()
    return P


def paths(t) -> tuple[Path, Path, Path]:
    out = ROOT / "siril" / t.id / "output"
    return out / f"{t.id}_master.fits", out / f"{t.id}_master_2x.fits", out / f"{t.id}_master_2x.json"


def _say(msg: str) -> None:
    print(f"  2x: {msg}", flush=True)


# ── locks: a held file lock is released by the OS when its process dies ──────────
def _try_lock(f) -> bool:
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _unlock(f) -> None:
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_UN)
    except OSError:
        pass


@contextmanager
def slot(name: str, n: int):
    """One of n slots, across processes (rebuild_all runs targets in parallel)."""
    LOCKS.mkdir(parents=True, exist_ok=True)
    t0, said = time.time(), 0.0
    while True:
        for i in range(n):
            f = open(LOCKS / f"{name}{i}.lock", "a+")
            if _try_lock(f):
                try:
                    yield
                finally:
                    _unlock(f)
                    f.close()
                return
            f.close()
        if time.time() - said > 300:              # a line now and then: the stage has an idle timer
            _say(f"waiting for a free {name} slot ({(time.time() - t0) / 60:.0f} min)")
            said = time.time()
        time.sleep(15)


# ── eligibility and freshness ───────────────────────────────────────────────────
def _script(t) -> str:
    f = ROOT / "siril" / t.id / "stack_auto.ssf"
    return f.read_text(encoding="utf-8", errors="replace") if f.exists() else ""


# Row 4 candidate (owner 2026-11-26: Drizzle "on for every image where ASTAP says the item of
# interest is very small in frame"). Measured on the 11 photos rendered both ways: subjects
# under ~6% of the frame's short side gained 2-22% fine detail at 2x, subjects of 17%+ 0-5%;
# 'very small' = under SMALL_SUBJECT_FRAC of the short side (catalogue size placed by the
# plate solve, as DBE). OFF: every such photo is a thin classic stack today, and whether
# drizzle helps those is what shipping_review/2026-11-27_drizzle_small shows.
SMALL_SUBJECT_2X = False
SMALL_SUBJECT_FRAC = 0.10
# Owner 2026-11-28 ("Adopt, guard the stars"): 2x for small subjects, but any photo whose 2x
# render finds FEWER stars than its 1x render ships the 1x (star_guard, after the render). The
# review: detail x0.99-1.05, sky noise 7-21% lower, but NGC 6712 and NGC 185 lost ~10% of their
# stars. On with the plan (pipelines.USE_PLAN), so it arrives with the big run.
GUARD_LOG = ROOT / "data" / "drizzle_star_guard.json"


def _small_2x() -> bool:
    return SMALL_SUBJECT_2X or bool(getattr(_P(), "USE_PLAN", False))


def classic_small(t) -> bool:
    """A classic (debayered, 1x) stack of a small subject: drizzled at 2x from its CFA subs."""
    src = _script(t)
    return bool(src) and "-drizzle -scale=1.0" not in src and _small_2x() and small_subject(t)


def count_stars(jpg: Path) -> int:
    """Stars in a rendered JPEG: local maxima of the fine detail (luminance less a 3 px blur) over
    5 sigma of the frame's own fine-detail noise, one per 5x5. The same count on the 1x and 2x
    renders of one photo (both the shipped size)."""
    import cv2
    im = cv2.imdecode(np.fromfile(str(jpg), np.uint8), cv2.IMREAD_GRAYSCALE)
    if im is None:
        return 0
    L = im.astype(np.float32)
    hp = L - cv2.GaussianBlur(L, (0, 0), 3)
    s = 1.4826 * float(np.median(np.abs(hp - np.median(hp)))) or 1.0
    peak = (hp == cv2.dilate(hp, np.ones((5, 5), np.uint8))) & (hp > 5 * s)
    return int(peak.sum())


def patchiness(jpg: Path) -> float:
    """Broad colour blotches in a render: the spread of its star-free a*/b* colour at ~40 px.
    Thin stacks drizzled 2x came out magenta/green-blotched (NGC 6469, NGC 6645, 2026-11-28)."""
    import cv2
    im = cv2.imdecode(np.fromfile(str(jpg), np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        return 0.0
    if im.shape[0] > 3640:
        im = cv2.resize(im, (im.shape[1] * 3640 // im.shape[0], 3640), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(cv2.medianBlur(im, 15), cv2.COLOR_BGR2LAB).astype(np.float32)
    return float(np.mean([np.std(cv2.GaussianBlur(lab[..., c], (0, 0), 40)[200:-200, 200:-200]) for c in (1, 2)]))


def sky_noise(jpg: Path) -> tuple[float, float]:
    """(fine brightness noise, fine colour noise) in the darker 40% of the picture: what grain looks like.
    2026-11-30 (owner: NGC 281 "did this image forget to be denoised?"): a 2-minute stack drizzled to 2x
    turns its grain into sharp points the star count reads as stars, so the guard kept a render with 45%
    more colour noise (0.63 vs 0.44)."""
    import cv2
    im = cv2.imread(str(jpg), cv2.IMREAD_COLOR)
    if im is None:
        return 0.0, 0.0
    I = im[..., ::-1].astype(np.float32)
    L = I.mean(axis=2)
    sky = L < np.percentile(L, 40)
    hp = L - cv2.GaussianBlur(L, (0, 0), 2)
    c = I - L[..., None]
    chp = c - np.stack([cv2.GaussianBlur(c[..., k], (0, 0), 2) for k in range(3)], axis=-1)
    return float(np.std(hp[sky])), float(np.std(chp[sky]))


def star_guard(t, one_x: Path, two_x: Path) -> tuple[bool, str]:
    """(keep the 2x render?, what was found), recorded in data/drizzle_star_guard.json.
    The 2x render ships only if it is NOT patchier in colour than the 1x (by 15%) and has no fewer
    stars (5% slack). Star counts alone were fooled: blotchy colour noise counted as thousands of
    'stars' (M 75: 433 -> 5781), so the guard kept the worse render."""
    n1, n2 = count_stars(one_x), count_stars(two_x)
    p1, p2 = patchiness(one_x), patchiness(two_x)
    (g1, c1), (g2, c2) = sky_noise(one_x), sky_noise(two_x)
    # and never a NOISIER sky: the grain itself, brightness and colour, may not grow by more than 10%
    quiet = g2 <= 1.10 * max(g1, 1e-6) and c2 <= 1.10 * max(c1, 1e-6)
    keep = p2 <= 1.15 * max(p1, 1e-6) and n2 >= 0.95 * n1 and quiet
    msg = (f"drizzle guard: colour patchiness 1x {p1:.3f} vs 2x {p2:.3f}, stars {n1} vs {n2}, "
           f"sky grain {g1:.2f}/{c1:.2f} vs {g2:.2f}/{c2:.2f}: "
           f"{'2x kept' if keep else 'shipping the 1x render'}")
    try:
        log = json.loads(GUARD_LOG.read_text(encoding="utf-8")) if GUARD_LOG.exists() else {}
        log[t.id] = {"stars_1x": n1, "stars_2x": n2, "patch_1x": round(p1, 4), "patch_2x": round(p2, 4),
                     "grain_1x": [round(g1, 3), round(c1, 3)], "grain_2x": [round(g2, 3), round(c2, 3)],
                     "kept": "2x" if keep else "1x",
                     "date": time.strftime("%Y-%m-%d")}
        GUARD_LOG.write_text(json.dumps(log, indent=1, sort_keys=True), encoding="utf-8")
    except (OSError, ValueError):
        pass
    return keep, msg


def small_subject(t) -> bool:
    """The subject's catalogue major axis is under SMALL_SUBJECT_FRAC of the frame's short side."""
    try:
        from astropy.io import fits
        from astropy.wcs.utils import proj_plane_pixel_scales
        P = _P()
        size = P._dbe_body(t)
        master, _, _ = paths(t)
        if size is None or not master.exists():
            return False
        h = fits.getheader(str(master))
        shape = (int(h["NAXIS2"]), int(h["NAXIS1"]))
        wcs, s = P._dbe_wcs(t, master, shape, solve=False)
        if wcs is None:
            return False
        sc = float(np.mean(proj_plane_pixel_scales(wcs))) * 3600.0 / s
        return size[0] * 60.0 / sc < SMALL_SUBJECT_FRAC * min(shape)
    except Exception:                                    # noqa: BLE001
        return False


# owner 2026-11-30: "make sure the pipeline figures out which images are too thin and need to be treated
# differently". Drizzling to 2x needs enough frames to fill the finer grid; with a dozen it only sharpens
# the grain into points (measured on this album: 11-13 frame masters, 4 of 5 rendered grainier at 2x --
# colour grain +40..70%). A thin master renders at 1x, every class, small subject or not.
THIN_FRAMES = 20


def frames_in(master: Path) -> int:
    try:
        from astropy.io import fits
        return int(fits.getheader(str(master)).get("STACKCNT") or 0)
    except Exception:                                   # noqa: BLE001 -- unknown: not called thin
        return 0


def eligible(t) -> tuple[bool, str]:
    master, _, _ = paths(t)
    if getattr(t, "master_from", ""):
        return False, "the master is the telescope's own stack"
    if not master.exists():
        return False, "no master"
    n = frames_in(master)
    if 0 < n < THIN_FRAMES:
        return False, (f"a thin stack ({n} frames): 2x needs at least {THIN_FRAMES} to fill its grid, "
                       f"with fewer it sharpens the grain into points")
    P = _P()
    if not P._MOSAIC_OK and ("mosaic" in (t.usb_folder or "").lower()
                             or any("mosaic" in f.lower() for f in t.also_folders)):
        return False, "a mosaic: stack() would not re-stack it either"
    src = _script(t)
    if not src:
        return False, "no stack script to repeat at 2x"
    if "-drizzle -scale=1.0" not in src:
        if _small_2x() and small_subject(t):
            if "unselect " in src:
                return False, "the stack script is a Noise2Noise half"
            return True, "classic stack of a SMALL subject: drizzled at 2x from its CFA subs (star guard after)"
        return False, "classic stack (thin, or classic by choice): stays 1x"
    if "unselect " in src:
        return False, "the stack script is a Noise2Noise half"
    return True, ""


def current(t) -> bool:
    master, m2, meta = paths(t)
    if not (m2.exists() and meta.exists() and master.exists()):
        return False
    try:
        d = json.loads(meta.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    st = master.stat()
    return (d.get("version") == VERSION and d.get("master_mtime_ns") == st.st_mtime_ns
            and d.get("master_size") == st.st_size)


def _sub_list(t) -> tuple[list[Path], int, str]:
    """The master's own subs (its manifest), found where they are now: staged, or moved
    to disposal/ since. A master without a manifest predates them: its staged subs."""
    local = ROOT / "siril" / t.id
    man_f = local / "output" / f"{t.id}_master.subs.json"
    if man_f.exists():
        man = json.loads(man_f.read_text(encoding="utf-8"))
        names = sorted(k for k in man.get("subs", man) if k.lower().endswith((".fit", ".fits")))
        how = "the master's manifest"
    else:
        names = sorted(p.name for p in (local / "subs").glob("*.fit"))
        how = "the staged subs (the master has no manifest)"
    found = {n: local / "subs" / n for n in names if (local / "subs" / n).exists()}
    if len(found) < len(names):
        for r_, _, fs in os.walk(ROOT / "disposal" / "discarded_subs"):
            for f_ in fs:
                if f_ in names and f_ not in found:
                    found[f_] = Path(r_) / f_
    return [found[n] for n in names if n in found], len(names), how


def _pin_name(t, names: list[str]) -> str | None:
    f = _P()._ref_file(t)
    if not f.exists():
        return None
    raw = f.read_text(encoding="utf-8").split("#")[0].strip()
    if raw.isdigit():                             # an old numeric pin counts through the sorted subs
        i = int(raw) - 1
        return names[i] if 0 <= i < len(names) else None
    return raw if raw in names else None


# ── the stack ───────────────────────────────────────────────────────────────────
def _batch_script(src: str, t, subs_dir: Path, work: Path, pos: int, n: int, out_stem: Path) -> tuple[str, str]:
    P = _P()
    seq = re.search(r"^stack r_(\S+) ", src, re.M).group(1)
    # paths go in through functions, never as re.sub replacement strings: a Windows path's
    # backslashes would be read as escapes
    parts = src.split("\n")
    cds = [i for i, ln in enumerate(parts) if re.match(r'^cd "[^"]*"$', ln)]
    if len(cds) < 2:
        raise RuntimeError("stack script: expected two cd lines (subs, then work)")
    parts[cds[0]] = f'cd "{subs_dir.resolve()}"'
    parts[cds[1]] = f'cd "{work.resolve()}"'
    s = "\n".join(parts)
    s = re.sub(r"(^convert \S+ -out=)\S+", lambda m: m.group(1) + str(work.resolve()), s, count=1, flags=re.M)
    s = re.sub(r"^setref \S+ \d+\n", "", s, flags=re.M)
    s = re.sub(r"^(seqapplyreg )", f"setref {seq} {pos}\n\\1", s, count=1, flags=re.M)
    if "-drizzle -scale=1.0" not in s:
        # a classic (debayered) script: convert the subs as CFA and drizzle them, exactly as
        # shipping_review/2026-11-27_drizzle_small did (experiments/candidates_2026-11-27/
        # row4_drizzle_small.py); RBF per-frame sky is not for CFA data (Siril), so degree 2
        s = re.sub(r"^(convert \S+ -out=\S+ -fitseq) -debayer$", r"\1", s, flags=re.M)
        s = s.replace(" -cfa -debayer", "")
        s = re.sub(r"^(seqsubsky \S+) -rbf", r"\1 2", s, flags=re.M)
        s = re.sub(r"^(seqapplyreg \S+) ", lambda m: m.group(1) + " -drizzle -scale=1.0 -pixfrac=0.70 -kernel=square ",
                   s, count=1, flags=re.M)
    s = s.replace("-drizzle -scale=1.0", f"-drizzle -scale={SCALE:.1f}")
    s = re.sub(r"-pixfrac=[0-9.]+", f"-pixfrac={P.drizzle_pixfrac(n):.2f}", s)
    s = re.sub(r"-out=(\S+)_master$", r"-out=\1_master2x", s, flags=re.M)
    s = re.sub(r"^load (\S+)_master$", r"load \1_master2x", s, flags=re.M)
    s = re.sub(r"^crop (\d+) (\d+) (\d+) (\d+)$",
               lambda m: "crop " + " ".join(str(int(v) * SCALE) for v in m.groups()), s, flags=re.M)
    s = re.sub(r"^save .+$", lambda m: f"save {out_stem.resolve()}", s, flags=re.M)
    # Siril sizes its worker threads to a share of the FREE RAM (its config: 0.9). A 2x frame
    # has 4x the pixels: at 0.9, M 8's batch held 16 of 31 GB, and the squeeze is when the app
    # died (2026-11-26, 12:31). Cap the 2x stacks, then put Siril's own value back.
    s = re.sub(r"^(requires [^\n]*\n)", lambda m: m.group(1) + f"setmem {SIRIL_MEM_RATIO_2X}\n", s, count=1, flags=re.M)
    s = s.rstrip("\n") + f"\nsetmem {SIRIL_MEM_RATIO_DEFAULT}\n"
    return s, seq


def _fit(d: np.ndarray, ref: np.ndarray, rng) -> tuple[float, float]:
    """ref ~ a0 + b * d on pixels both hold (float64: float32 was ill-conditioned)."""
    both = (d != 0) & (ref != 0)
    idx = np.flatnonzero(both)
    idx = rng.choice(idx, size=min(2_000_000, idx.size), replace=False)
    x, y = d.ravel()[idx].astype(np.float64), ref.ravel()[idx].astype(np.float64)
    lo, hi = np.percentile(x, [5, 99])
    sel = (x > lo) & (x < hi)
    xm, ym = x[sel].mean(), y[sel].mean()
    b = float(((x[sel] - xm) * (y[sel] - ym)).sum() / ((x[sel] - xm) ** 2).sum())
    return float(ym - b * xm), b


def fill_holes(img: np.ndarray, holes: np.ndarray) -> np.ndarray:
    """Each empty pixel from the pixels around it, per channel: normalised convolution at
    the smallest radius that has data (1 px first; a wide gap takes a wider one)."""
    import cv2
    out = img.copy()
    for c in range(img.shape[0]):
        h = holes[c]
        if not h.any():
            continue
        v, known = out[c], ~h
        for s in (1, 2, 4, 8, 16, 32, 64):
            num = cv2.GaussianBlur(np.where(known, v, 0).astype(np.float32), (0, 0), s)
            den = cv2.GaussianBlur(known.astype(np.float32), (0, 0), s)
            ok = (~known) & (den > 0.05)
            v[ok] = num[ok] / den[ok]
            known = known | ok
            if known.all():
                break
        out[c] = v
    return out


def combine(masters: list[Path], weights: list[float]) -> tuple[np.ndarray, object, str]:
    from astropy.io import fits
    rng = np.random.default_rng(0)
    ref = fits.getdata(str(masters[0])).astype(np.float32)
    hdr = fits.getheader(str(masters[0]))
    num = np.zeros(ref.shape, np.float64)
    den = np.zeros(ref.shape, np.float32)
    fits_said = []
    for k, (m, wk) in enumerate(zip(masters, weights)):
        d = ref if k == 0 else fits.getdata(str(m)).astype(np.float32)
        a0, b = (0.0, 1.0) if k == 0 else _fit(d, ref, rng)
        have = d != 0
        num += wk * have * (a0 + b * d)
        den += wk * have
        fits_said.append(f"{m.name} w{wk:.0f} y={a0:+.5f}+{b:.4f}x")
    holes = den == 0
    comb = np.where(holes, 0, num / np.maximum(den, 1e-12)).astype(np.float32)
    per = [f"{100 * holes[c].mean():.3f}%" for c in range(holes.shape[0])]
    comb = fill_holes(comb, holes)
    return comb, hdr, f"batches: {'; '.join(fits_said)}. Empty pixels filled from their neighbours (R/G/B): {', '.join(per)}"


def build(t) -> Path:
    """Stack the 2x master from the 1x master's own subs and recipe. Raises on failure."""
    from astropy.io import fits
    P = _P()
    master, m2, meta = paths(t)
    local = ROOT / "siril" / t.id
    src = _script(t)
    subs, listed, how = _sub_list(t)
    small = classic_small(t)                 # a thin classic stack drizzled 2x: few subs is the point
    if len(subs) < MIN_SUBS_ON_DISK * listed or (len(subs) < P.CLASSIC_BELOW and not small):
        raise RuntimeError(f"only {len(subs)} of the master's {listed} subs are on disk")
    names = [s.name for s in subs]
    pin = _pin_name(t, names)
    if pin is None:
        raise RuntimeError("no pinned reference among the subs: batches would land on different grids")
    pin_path = subs[names.index(pin)]
    others = [s for s in subs if s.name != pin]
    avg = sum(s.stat().st_size for s in subs) / len(subs)
    per_byte = SCRATCH_PER_SUB_BYTE_2X + (FRAME_SKY_EXTRA if P.uses_frame_sky(t.id) else 0.0)
    W = local / "work_2x"
    shutil.rmtree(W, ignore_errors=True)
    W.mkdir(parents=True)
    free = shutil.disk_usage(str(W))[2] - DISK_MARGIN
    per = int(free / (avg * per_byte)) - 1
    if per < min(MIN_BATCH, len(others)):
        raise RuntimeError(f"not enough disk: {free / 1e9:.0f} GB usable fits {max(per, 0)} frames per batch")
    nb = int(np.ceil(len(others) / per))
    batches = [others[i::nb] for i in range(nb)]  # interleaved: every batch spans every night
    _say(f"{t.id}: {len(subs)} subs from {how} ({listed} listed), pin {pin}, {nb} batch(es)")
    masters, weights, regs = [], [], []
    try:
        for k, b in enumerate(batches, 1):
            sd, wd = W / f"b{k}_subs", W / f"b{k}_work"
            for d in (sd, wd):
                d.mkdir()
            for s in b + [pin_path]:
                try:
                    os.link(s, sd / s.name)        # hard links: no extra disk
                except OSError:
                    shutil.copy2(s, sd / s.name)
            pos = sorted(p.name for p in sd.iterdir()).index(pin) + 1
            stem = W / f"batch{k}_master"
            text, seq = _batch_script(src, t, sd, wd, pos, len(b) + 1, stem)
            ssf = W / f"b{k}.ssf"
            ssf.write_text(text, encoding="utf-8")
            t0 = time.time()
            _say(f"batch {k}/{nb}: {len(b) + 1} subs, pin at {pos}")
            try:
                P._run_stack_script(t, ssf, wd, seq, diag=W / "frame_sky_2x.txt")
            except RuntimeError:
                # as stack(): the wFWHM/roundness cutoffs can drop the pinned frame. Keep the
                # pin; retry without the two cutoffs (frames stay weighted by wFWHM).
                _say(f"batch {k}: retrying without -filter-round/-filter-wfwhm (pin kept)")
                ssf.write_text(text.replace(" -filter-round=3k -filter-wfwhm=3k", ""), encoding="utf-8")
                shutil.rmtree(wd, ignore_errors=True)
                wd.mkdir()
                P._run_stack_script(t, ssf, wd, seq, diag=W / "frame_sky_2x.txt")
            bm = next((p for p in (stem.with_suffix(".fits"), stem.with_suffix(".fit")) if p.exists()), None)
            if bm is None:
                raise RuntimeError(f"batch {k} produced no master")
            try:                                   # the registration, before its scratch goes
                rec = RR.read_seq(wd / f"{seq}.seq", sorted(p.name for p in sd.iterdir()))
                if rec:
                    regs.append(rec)
            except Exception:                      # noqa: BLE001
                pass
            shutil.rmtree(wd, ignore_errors=True)
            shutil.rmtree(sd, ignore_errors=True)
            n_used = float(fits.getheader(str(bm)).get("STACKCNT") or (len(b) + 1))
            _say(f"batch {k}/{nb}: {n_used:.0f} frames stacked in {(time.time() - t0) / 60:.0f} min")
            masters.append(bm)
            weights.append(n_used)
        comb, hdr, said = combine(masters, weights)
        hdr["STACKCNT"] = int(sum(weights))
        hdr["HISTORY"] = f"2x CFA drizzle, {nb} batch(es), pipeline/supersample.py v{VERSION}"
        tmp = m2.with_name(m2.stem + ".tmp.fits")
        fits.PrimaryHDU(comb, header=hdr).writeto(str(tmp), overwrite=True, output_verify="fix")
        os.replace(tmp, m2)
        st = master.stat()
        meta.write_text(json.dumps({"version": VERSION, "master_mtime_ns": st.st_mtime_ns,
                                    "master_size": st.st_size, "frames": int(sum(weights)),
                                    "subs": len(subs), "batches": nb, "note": said,
                                    "classic_small": small}, indent=1),
                        encoding="utf-8")
        _say(said)
        _say(f"wrote {m2.name} ({int(sum(weights))} frames)")
        try:                                       # every batch re-expressed onto the pin
            rec = RR.merge(regs, pin) if len(regs) == nb else None
            if rec:
                h = fits.getheader(str(pin_path))
                RR.save(rec, master.with_name(f"{t.id}_master.reg.json"), int(h["NAXIS1"]), int(h["NAXIS2"]))
                _say(f"registration kept: {len(rec['H'])} frames")
        except Exception as e:                     # noqa: BLE001
            _say(f"registration not kept ({type(e).__name__}: {e})")
        return m2
    finally:
        shutil.rmtree(W, ignore_errors=True)


def prepare(t, work: Path) -> Path | None:
    """The 2x master's GraXpert output for this render, building the 2x master first if it
    is missing or older than the 1x one. None = render 1x (and why is printed)."""
    ok, why = eligible(t)
    if not ok:
        _say(f"{why}; rendering 1x")
        return None
    _, m2, _ = paths(t)
    if not current(t):
        try:
            with slot("stack", STACK_SLOTS):
                if not current(t):                # another worker may have built it meanwhile
                    build(t)
        except (Exception, SystemExit) as e:      # noqa: BLE001 - a failed 2x keeps the 1x render
            _say(f"2x stack not made ({type(e).__name__}: {e}); rendering 1x")
            return None
    bg = work / f"{t.id}full_bgext_2x.fits"
    work.mkdir(parents=True, exist_ok=True)
    P = _P()
    if not bg.exists() or bg.stat().st_mtime < m2.stat().st_mtime or not P.bgext_current(bg):
        P.graxpert_bgext(m2, bg)
    return bg if bg.exists() else None
