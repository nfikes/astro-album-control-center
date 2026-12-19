#!/usr/bin/env python3
"""Solve any photo not yet in data/astap_cache.json (or previously unsolved)
using ASTAP with a target hint from data/catalog.json.

The Moon and the Sun are skipped: their disc IS the frame, so there is no
star field to solve. Every other solar-system frame is attempted — a planet
at this focal length is a dot on a star field, and Pluto's solves blind on
the first try. Their body positions still come from the hand-placed callouts
in photo_callouts.json; a solve says where the stars are.
"""
from __future__ import annotations
import hashlib, json, math, os, shutil, subprocess, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import os as _os_aw
import sys as _sys_aw
if _os_aw.path.join(str(ROOT), "tools") not in _sys_aw.path:
    _sys_aw.path.append(_os_aw.path.join(str(ROOT), "tools"))
from jsonfile import atomic_write_text  # noqa: E402 -- one crash-safe writer for data files (watertight 12-18)
# Import via sys.path insert so this works whether the script is
# invoked from repo root or elsewhere.
import sys; sys.path.insert(0, str(ROOT / "src"))
from config import ASTAP
PHOTOS = ROOT / "photos"
CACHE_PATH = ROOT / "data" / "astap_cache.json"
CATALOG_PATH = ROOT / "data" / "catalog.json"
PHOTOS_JSON = ROOT / "data" / "photos.json"

# Bodies whose DISC IS THE FRAME. There is no star field in a lunar or
# solar close-up to solve, and their place on the sky is an ephemeris
# question rather than an astrometric one.
#
# Everything else in the solar system is worth attempting. A planet at this
# focal length is a dot on a star field — the Pluto frame is a
# 15th-magnitude dot in a dense Sagittarius field, which is to say a frame
# made almost entirely of the stars a solver wants, and it solves blind on
# the first try. It had simply never been asked: the old rule skipped every
# object carrying `computeAtRuntime`, which is all of them.
#
# A frame that genuinely cannot be solved costs one attempt and is recorded
# as unsolved, which is the honest outcome and cheaper than guessing.
FRAME_FILLING = {"Moon", "Sun"}
SOLAR_SYSTEM = FRAME_FILLING

# Set from the command line in main(); see --retry-failed there.
RETRY_FAILED = False


def load_catalog() -> dict:
    """Combine the curated catalog with openngc so NGC/IC objects that
    aren't in the hand-maintained list still get RA/Dec hints."""
    by_id = {}
    for path in (CATALOG_PATH, ROOT / "data" / "openngc.json"):
        if not path.exists():
            continue
        d = json.load(open(path, encoding="utf-8"))
        for obj in d.get("objects", []):
            oid = obj.get("id")
            if oid and oid not in by_id:
                by_id[oid] = obj
            for a in obj.get("aliases", []) or []:
                if a not in by_id:
                    by_id[a] = obj
    return by_id


FOLDER_OF: dict[str, str] = {}      # Seestar filename -> stash folder


def _mount_pointing_index() -> dict:
    """(object folder, YYYY-MM-DD) -> (ra_deg, dec_deg) from the Seestar's own
    FITS headers.

    Every frame the telescope writes — including the ones it files as
    "Unknown" because it could not identify the field — carries the mount's
    RA/DEC. That is a better hint than the catalogue position of whatever the
    album thinks the target is, for two reasons: it describes where the scope
    ACTUALLY pointed (NGC 6683's mount reads 18h44m -6.24 against a catalogue
    18h42m -6.21), and it exists for fields that have no catalogue entry at
    all. Built once; a miss just falls back to the catalogue hint.
    """
    import re
    from collections import OrderedDict
    idx = {}
    stash = ROOT / "seestar_stash"
    if not stash.is_dir():
        return idx
    try:
        from astropy.io import fits
    except ImportError:
        return idx
    for f in stash.glob("*/Stacked_*.fit"):
        m = re.search(r"_(\d{8})-\d{6}\.fit$", f.name)
        if not m:
            continue
        d = f"{m.group(1)[:4]}-{m.group(1)[4:6]}-{m.group(1)[6:]}"
        key = (f.parent.name, d)
        FOLDER_OF[f.stem + ".jpg"] = f.parent.name
        if key in idx:
            continue
        try:
            h = fits.getheader(str(f))
            ra, dec = h.get("RA"), h.get("DEC")
            if ra is not None and dec is not None:
                idx[key] = (float(ra), float(dec))
        except Exception:
            pass
    return idx


def _content_id(p: Path) -> str | None:
    """A cheap fingerprint of the FILE, so a replaced image re-solves.

    image_size alone is not enough. On 2026-08-20 the whole catalogue was
    re-stacked with CFA drizzle; every render kept its 1960x3640 crop but the
    FIELD moved — 0.56 deg of rotation and a 43 px shift, because the
    registration reference frame changed (experiments/MURK.md 21). The size
    guard below cannot see that, so every frame would have kept a WCS that no
    longer describes it and the dome would have drawn real photographs at the
    wrong angle.

    Hashing the first and last 256 KB plus the size distinguishes any
    re-render in practice without reading 2 MB x 190 files.
    """
    import hashlib
    try:
        n = p.stat().st_size
        h = hashlib.sha1(str(n).encode())
        with p.open("rb") as f:
            h.update(f.read(262144))
            if n > 524288:
                f.seek(-262144, 2)
                h.update(f.read(262144))
        return h.hexdigest()
    except OSError:
        return None


def _image_size(p: Path) -> list | None:
    """[w, h] from the header alone, or None if it cannot be read.

    None means "cannot tell", and the caller keeps the cached solve — a
    re-solve costs minutes and an unreadable file is a different problem.
    """
    try:
        from PIL import Image
        with Image.open(p) as im:
            return list(im.size)
    except Exception:
        return None


def object_for(path: str, catalog: dict, photos_data: dict) -> dict | None:
    for objId, entries in photos_data["byObject"].items():
        if any(e["path"] == path for e in entries):
            return catalog.get(objId)
    return None


def parse_ini(ini_path: Path, photo_path: Path | None = None) -> dict | None:
    if not ini_path.exists():
        return None
    kv = {}
    for line in ini_path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            kv[k.strip()] = v.strip()
    if kv.get("PLTSOLVD", "").upper() != "T":
        return None
    # DIMENSIONS is written by the WINDOWED astap.exe and NOT by astap_cli,
    # which is what config.ASTAP now prefers (the GUI build steals keyboard
    # focus once per solve). Falling through to 0 here is not a harmless
    # default: image_size is the field the stale-solve guard compares against
    # the file, so a 0 makes every frame look like it needs re-solving and
    # deposit_check reports the whole album stale.
    #
    # The FILE is the authority on its own dimensions anyway — ASTAP is only
    # echoing what it read — so ask the file and keep the ini as a fast path.
    dims = kv.get("DIMENSIONS", "").split(" x ")
    w = h = 0
    if len(dims) == 2:
        try:
            w, h = int(dims[0]), int(dims[1])
        except ValueError:
            w = h = 0
    if (w <= 0 or h <= 0) and photo_path is not None:
        got = _image_size(photo_path)
        if got:
            w, h = got[0], got[1]
    cd = [
        [float(kv["CD1_1"]), float(kv["CD1_2"])],
        [float(kv["CD2_1"]), float(kv["CD2_2"])],
    ]
    scale = math.sqrt(abs(cd[0][0] * cd[1][1] - cd[0][1] * cd[1][0])) * 3600
    return {
        "solved": True,
        "crpix": [float(kv["CRPIX1"]), float(kv["CRPIX2"])],
        "crval": [float(kv["CRVAL1"]), float(kv["CRVAL2"])],
        "cd": cd,
        "image_size": [w, h],
        "content_id": None,          # filled in by the caller, which has the path
        "rotation_deg": float(kv.get("CROTA2", 0)),
        "scale_arcsec_per_pixel": scale,
        "solve_time_sec": 0.0,
    }


def solve_one(photo_path: Path, hint_ra_deg: float | None, hint_dec_deg: float | None,
              fov_deg: float = 2.5, radius: float = 15,
              downsample: int | None = None, max_stars: int | None = None) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        work = tmp / photo_path.name.replace(" ", "_")
        shutil.copy(photo_path, work)
        cmd = [ASTAP, "-f", str(work)]
        if hint_ra_deg is not None and hint_dec_deg is not None:
            cmd += ["-ra", f"{hint_ra_deg / 15.0:.6f}",
                    "-spd", f"{90.0 + hint_dec_deg:.6f}",
                    "-r", str(radius),
                    "-fov", str(fov_deg)]
        else:
            cmd += ["-r", "180"]  # blind
        # -z 0 keeps full resolution and -s raises the detection cap. The
        # default ladder decimates, which is fine for a rich field and fatal
        # for a thin stack of a sparse cluster: too few stars survive to make
        # a quad.
        if downsample is not None:
            cmd += ["-z", str(downsample)]
        if max_stars is not None:
            cmd += ["-s", str(max_stars)]
        t0 = time.time()
        try:
            subprocess.run(cmd, check=False, capture_output=True, timeout=180)
        except subprocess.TimeoutExpired:
            return {"solved": False, "reason": "timeout"}
        dt = time.time() - t0
        ini = work.with_suffix(".ini")
        res = parse_ini(ini, photo_path)
        if res is None:
            return {"solved": False, "reason": "no solution", "solve_time_sec": dt}
        res["solve_time_sec"] = round(dt, 3)
        return res


def _master_for(rel_path: str, obj_id: str):
    """The Siril master a conditioned render was stacked from, or None.

    A conditioned image is NEVER plate-solved -- see CONVENTIONS.md section 8.
    Conditioning re-synthesises the star layer that ASTAP works from, while
    never moving the geometry, so the render is the one input guaranteed to
    defeat a solver and its master is the right file to ask.

    Measured 2026-09-06 on NGC 6605: the 576-sub master solved in 0.5 s while
    every JPEG render of that identical 1960x3640 grid refused at every hint.
    Before this, each pass here spent four ASTAP retries on
    `NGC 6605_2026-08-19_conditioned.jpg` and then recorded a failure.
    """
    from pathlib import Path as _P
    stem = _P(rel_path).stem
    if stem.endswith("_raw"):
        # 2026-12-04: a raw the Raw system pipeline made (Ship records it in data/raw_previews.json) IS its master,
        # stretched -- same grid, cropped by the recorded box. NGC 6605's and NGC 6871's failed every ASTAP tier.
        try:
            made = json.loads((ROOT / "data" / "raw_previews.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            made = {}
        if _P(rel_path).name not in made:
            return None
    elif not stem.endswith("_conditioned"):
        return None
    tid = str(obj_id or "").lower().replace(" ", "")
    cand = ROOT / "siril" / tid / "output" / f"{tid}_master.fits"
    return cand if cand.exists() else None


def _solve_tiers(fov_hint: float) -> list[tuple[str, dict]]:
    """The ladder ASTAP is walked down, written as data rather than as
    nested ifs.

    Two reasons for the shape. The reasons stay next to the parameters they
    explain, and — the point of writing it out — the ladder can be HASHED.
    A frame that failed every rung is not worth walking down again until
    one of the rungs changes.
    """
    return [
        # What the catalogue or the mount says the field is.
        ("hint", dict(fov_deg=fov_hint)),
        # Wider, for a frame whose field is bigger than the hint claims.
        ("fov=8 deg", dict(fov_deg=8.0)),
        # Tight search, NO downsampling, many stars. A thin stack of a
        # sparse open cluster has too few detections for the default
        # ladder — NGC 6683 (9 subs) and Trumpler 34 (13) both failed
        # blind at every radius and both solved first try like this.
        ("tight/undecimated",
         dict(fov_deg=fov_hint, radius=5, downsample=0, max_stars=1000)),
        # Let ASTAP work the scale out itself (-fov 0). Every rung above
        # asserts a field size, and asserting the WRONG one is worse than
        # asserting none: ASTAP only searches scales near the hint, so a
        # bad hint excludes the answer. The 2.5 deg hint is an S50 number
        # and this is an S30 Pro (3.7"/px, so 3.91 deg tall) — NGC 6811
        # failed at 0.7/1.0/1.3/1.8/2.3 and solved at 2.9, 3.5 and auto.
        ("auto-scale",
         dict(fov_deg=0, radius=15, downsample=0, max_stars=800)),
    ]


def _solver_build() -> str:
    """Something that changes when the solver does — including its stars.

    The binary's name and size, and the size of the star database beside
    it. The database is in here because it is the thing most likely to
    change and most likely to matter: this machine has D50 installed, and
    a frame too faint or too wide for D50 is exactly the kind that fails
    every rung. Install H18 or V17 and every refusal recorded against D50
    stops matching, so those frames are asked again without anyone having
    to remember to ask.

    Deliberately crude. If it changes when it need not have, the cost is
    one more attempt at a hopeless frame — which is what happens on every
    pass today, so failing in that direction is the safe one.
    """
    try:
        p = Path(ASTAP)
        db = sorted(f.stat().st_size for f in p.parent.iterdir()
                    if f.is_file() and f.suffix.lower() in (".1476", ".290"))
        return f"{p.name}:{p.stat().st_size}:db{len(db)}x{sum(db)}"
    except OSError:
        return "astap:?"


def _attempt_key(ra_deg, dec_deg, tiers: list[tuple[str, dict]]) -> str:
    """Everything that decides whether a solve can succeed, except the
    photograph itself — which `content_id` already covers.

    So: the position hint, the ladder, and the solver. If all three are
    what they were when this frame failed, walking the ladder again asks
    the same question of the same bytes and gets the same answer.
    """
    shape = json.dumps([
        None if ra_deg is None else round(float(ra_deg), 3),
        None if dec_deg is None else round(float(dec_deg), 3),
        [[why, sorted(kw.items())] for why, kw in tiers],
        _solver_build(),
    ], sort_keys=True, default=str)
    return hashlib.sha1(shape.encode("utf-8")).hexdigest()[:12]


def _recentre(r: dict) -> None:
    """Re-express a TAN solve about the image's own centre (CRPIX = centre, CRVAL = the sky there, CD the local
    pixel steps), as ASTAP writes it. A crop-shifted master WCS kept the master's centre as its reference point,
    and tools that read CRVAL as "where this frame points" (pair_framing, mosaic_depth) then measured a cropped
    frame 0.3-0.55 deg off its own raw (2026-12-04: IC 4592, NGC 1365, NGC 7261 lost their sliders)."""
    w, h = r["image_size"][:2]
    c1, c2 = float(r["crpix"][0]), float(r["crpix"][1])
    cd = r["cd"]
    ra0, de0 = math.radians(r["crval"][0]), math.radians(r["crval"][1])

    def sky(dx, dy):
        xi, eta = (math.radians(cd[0][0] * dx + cd[0][1] * dy), math.radians(cd[1][0] * dx + cd[1][1] * dy))
        den = math.cos(de0) - eta * math.sin(de0)
        ra = ra0 + math.atan2(xi, den)
        return ra, math.atan2(math.sin(de0) + eta * math.cos(de0), math.hypot(xi, den))

    def plane(ra, de, rt, dt):
        cosc = math.sin(dt) * math.sin(de) + math.cos(dt) * math.cos(de) * math.cos(ra - rt)
        return (math.degrees(math.cos(de) * math.sin(ra - rt) / cosc),
                math.degrees((math.cos(dt) * math.sin(de) - math.sin(dt) * math.cos(de) * math.cos(ra - rt)) / cosc))

    nc1, nc2 = (w + 1) / 2.0, (h + 1) / 2.0
    rt, dt = sky(nc1 - c1, nc2 - c2)
    x1 = plane(*sky(nc1 + 1 - c1, nc2 - c2), rt, dt)
    y1 = plane(*sky(nc1 - c1, nc2 + 1 - c2), rt, dt)
    r["cd"] = [[x1[0], y1[0]], [x1[1], y1[1]]]
    r["crpix"] = [nc1, nc2]
    r["crval"] = [math.degrees(rt) % 360.0, math.degrees(dt)]


def _solve_via_master(rel_path: str, obj_id: str, ra_deg, dec_deg):
    """Solve the master and hand its WCS to the render beside it.

    Only when the two share a pixel grid, which they do by construction --
    conditioning does not resize. The check is kept anyway because a stale
    master from a different crop would otherwise put a real photograph on the
    sky dome at the wrong angular size, silently.
    """
    master = _master_for(rel_path, obj_id)
    if master is None:
        return None
    want = _image_size(ROOT / rel_path)
    got = _image_size(master)
    shift = None
    if want and got and list(want) != list(got):
        # A render Ship cropped to the telescope's frame shape (pipelines._crop_shipped) is still the
        # master's grid, cut by a box recorded in data/crops.json -- so the master's WCS moves by that box
        # exactly (2026-12-04: 19 cropped renders each walked four failing ASTAP tiers, ~2 min a Ship).
        # File pixel (x, y) top-down maps as dx = x + 1 - CRPIX1, dy = (H - y) - CRPIX2 (album_wcs_check,
        # publish._pix_to_vec), so CRPIX1 drops by the left cut and CRPIX2 by the BOTTOM cut.
        try:
            c = json.loads((ROOT / "data" / "crops.json").read_text(encoding="utf-8")).get(Path(rel_path).name) or {}
        except (OSError, ValueError):
            c = {}
        if (c.get("crop") and list(c.get("of") or []) == list(got)
                and [c.get("width"), c.get("height")] == list(want)):
            shift = (float(c["left"]), float(got[1] - c["top"] - c["height"]))
        else:
            print(f"  {rel_path}: master is {got[0]}x{got[1]} but the render is "
                  f"{want[0]}x{want[1]} — not the same grid, not inheriting")
            return None
    # ASTAP will not solve a file named `.fits`; the same bytes named `.fit`
    # solve in 0.8 s. Measured 2026-09-08 on ngc6605_master.fits, which
    # failed every hint through solve_one and succeeded immediately once
    # copied to a .fit name. solve_one copies into a temp dir anyway, so
    # handing it a .fit-named copy costs nothing.
    #
    # Without this the whole rule silently does not apply: the inherit path
    # returns None, the caller falls back to solving the conditioned render,
    # that fails as it always does, and the frame drops off the sky dome and
    # out of its family with no error anywhere.
    import shutil as _sh
    import tempfile as _tf
    with _tf.TemporaryDirectory() as _td:
        as_fit = Path(_td) / (master.stem + ".fit")
        _sh.copy2(master, as_fit)
        # fov 0 = read the true scale from the FITS header. The JPEG path
        # cannot do this, and a wrong hint is what made these fail.
        r = solve_one(as_fit, ra_deg, dec_deg, fov_deg=0, radius=15)
        if not r.get("solved"):
            # Retry at full resolution with the detection cap raised.
            #
            # ASTAP's default ladder decimates, and solve_one's own note
            # explains why that is fatal for a THIN stack of a sparse field.
            # A deep drizzled stack fails for the mirror-image reason: at
            # 2x sampling the stars are wide, decimation blends the crowded
            # ones together, and too few clean quads survive. The 7.26 h
            # ngc6605 master would not solve on any hint or radius, and
            # solved in 2.4 s at -z 0 -s 1000 — on the same frame, with the
            # same hint, differing only by this.
            #
            # Second, not first: it is slower, and the cheap path works for
            # almost every frame in the album.
            r = solve_one(as_fit, ra_deg, dec_deg, fov_deg=0, radius=15,
                          downsample=0, max_stars=1000)
            if r.get("solved"):
                print(f"  {rel_path}: needed full-resolution detection "
                      f"(-z 0 -s 1000); the decimated pass found too few stars")
    if not r.get("solved"):
        return None
    r = dict(r)
    r["source"] = (f"WCS of {master.relative_to(ROOT).as_posix()} — the raw "
                   f"stack this render was conditioned from; same pixel grid")
    if shift:
        r["crpix"] = [float(r["crpix"][0]) - shift[0], float(r["crpix"][1]) - shift[1]]
        r["image_size"] = list(want)
        _recentre(r)
        r["source"] += (f"; moved by the Ship crop (left {shift[0]:.0f}, bottom {shift[1]:.0f} px, data/crops.json), "
                        f"recentred")
    print(f"  {rel_path}: took the WCS from {master.name}"
          + (f", moved by its crop box" if shift else "") + " (conditioned renders are never solved directly)")
    return r


def main():
    # Ask every frame that has failed before, whatever the cache says. For
    # when something outside this file changed — a star database installed,
    # a hint corrected by hand — that the attempt key cannot see.
    global RETRY_FAILED
    RETRY_FAILED = "--retry-failed" in sys.argv
    cache = json.loads(CACHE_PATH.read_text(encoding="utf-8")) if CACHE_PATH.exists() else {}
    catalog = load_catalog()
    photos_data = json.loads(PHOTOS_JSON.read_text(encoding="utf-8"))

    all_paths = []
    for entries in photos_data["byObject"].values():
        for e in entries:
            all_paths.append(e["path"])

    # Photos the user has ruled out of solving. Without this an unsolved
    # frame is retried on EVERY pass — each Categorize and each Ship press
    # spent four ASTAP tiers on Milky Way shots the user had said were not
    # worth it. Keyed by path, so a public renumbering cannot move the rule.
    try:
        skip = json.loads((ROOT / "data" / "solve_skip.json")
                          .read_text(encoding="utf-8")).get("paths", {})
    except (OSError, ValueError):
        skip = {}

    todo = []
    for p in all_paths:
        if p in skip:
            continue
        obj = object_for(p, catalog, photos_data)
        if obj is None:
            continue
        # Only the bodies whose disc fills the frame are skipped. A planet
        # photographed against a star field is solvable and worth solving:
        # it puts the frame on the sky dome and gives the hand-placed
        # callout that finds the planet something to be checked against.
        # The callout still wins for the body's own position — a solve says
        # where the STARS are, and a planet is not one of them.
        if obj.get("id") in FRAME_FILLING:
            continue
        entry = cache.get(p)
        if entry and entry.get("result", {}).get("solved"):
            # Solved once is not solved forever. The cache is keyed by PATH,
            # so an image replaced in place keeps the previous frame's WCS —
            # and the sky dome then draws the new pixels through the old
            # frame's geometry, which puts a real photograph on the sphere at
            # the wrong angular size. pipeline/stack_preview.py does exactly this
            # replacement, and our stack is cropped to 1960x3640 out of the
            # sensor's 2160x3840, so the field genuinely changes.
            #
            # Comparing the cached image_size against the file costs one
            # header read and makes the cache self-healing, rather than
            # needing someone to notice the dome looks wrong.
            res = entry.get("result", {})
            cached_size = list(res.get("image_size") or [])
            actual_size = _image_size(ROOT / p)
            cached_cid = res.get("content_id")
            actual_cid = _content_id(ROOT / p)
            if actual_size is not None and cached_size != actual_size:
                print(f"  re-solving {p}: file is "
                      f"{actual_size[0]}x{actual_size[1]}, cached solve says "
                      f"{cached_size[0] if cached_size else '?'}x"
                      f"{cached_size[1] if len(cached_size) > 1 else '?'}")
            elif cached_cid is None:
                print(f"  re-solving {p}: solve predates content tracking, "
                      f"cannot prove it still describes this file")
            elif actual_cid is not None and cached_cid != actual_cid:
                print(f"  re-solving {p}: same size but the FILE changed "
                      f"(re-render moves the field even at an identical crop)")
            else:
                continue
        todo.append((p, obj))

    if "--backfill-ids" in sys.argv:
        # One-time migration. Every pre-existing solve has no content_id, and
        # the strict test above would therefore re-solve the entire catalogue.
        # Stamping the CURRENT file asserts "this solve describes this file",
        # which is true only while photos/ is untouched — so run it BEFORE
        # replacing any render, never after.
        n = 0
        for path, entry in cache.items():
            res = entry.get("result", {})
            if res.get("solved") and not res.get("content_id"):
                cid = _content_id(ROOT / path)
                if cid:
                    res["content_id"] = cid
                    n += 1
        atomic_write_text(CACHE_PATH, json.dumps(cache, indent=1), encoding="utf-8")
        print(f"backfilled content_id on {n} existing solves — "
              f"they are now pinned to the files as they are RIGHT NOW")
        return

    print(f"Photos needing solve: {len(todo)}")
    if not todo:
        return

    MOUNT_POINTING = _mount_pointing_index()
    MOUNT_FOLDER = FOLDER_OF
    print(f"mount pointings available for {len(MOUNT_POINTING)} "
          f"(object, date) pairs")
    ok = 0
    skipped_failed = 0
    for i, (p, obj) in enumerate(todo, 1):
        full = ROOT / p
        if not full.exists():
            print(f"[{i}/{len(todo)}] ✗ MISSING {p}")
            continue
        ra_deg = float(obj["ra"]) * 15.0 if isinstance(obj.get("ra"), (int, float)) else None
        dec_deg = float(obj["dec"]) if isinstance(obj.get("dec"), (int, float)) else None
        # The telescope's own pointing beats the catalogue when we have it.
        # Two filename shapes carry a date: ours ("NGC 6683_2026-08-20.jpg")
        # and the Seestar's own ("Stacked_15_NGC 6811_..._20260723-232235").
        # Matching only the first missed every Seestar-named frame, which is
        # most of the thin ones and exactly the ones that struggle to solve.
        import re as _re
        _hit = None
        _m = _re.search(r"(\d{4}-\d{2}-\d{2})", full.stem)
        if _m:
            _hit = MOUNT_POINTING.get(
                (full.stem.split("_" + _m.group(1))[0], _m.group(1)))
        if _hit is None:
            _m2 = _re.search(r"_(\d{8})-\d{6}", full.stem)
            if _m2:
                _d = (f"{_m2.group(1)[:4]}-{_m2.group(1)[4:6]}-{_m2.group(1)[6:]}")
                _hit = MOUNT_POINTING.get((MOUNT_FOLDER.get(full.name, ""), _d))
        if _hit:
            ra_deg, dec_deg = _hit
            print(f"(mount {ra_deg:.3f} {dec_deg:+.3f})", end=" ", flush=True)
        fov_hint = 2.5
        # Wide constellations / mosaics — bigger FOV, bigger search radius
        if obj.get("type", "").lower().startswith("constellation") or "mosaic" in p:
            fov_hint = 8.0
        # A conditioned render is NEVER plate-solved directly. Its master is
        # asked instead, and the WCS handed across -- same pixel grid, and
        # the master still has the star layer conditioning re-synthesises.
        # See CONVENTIONS.md section 8. Falls through to the normal path when
        # there is no usable master, so nothing that solved before stops.
        inherited = _solve_via_master(p, obj.get("id"), ra_deg, dec_deg)
        if inherited is not None:
            inherited["content_id"] = _content_id(full)
            cache[p] = {"mtime": full.stat().st_mtime, "result": inherited}
            ok += 1
            continue

        tiers = _solve_tiers(fov_hint)
        key = _attempt_key(ra_deg, dec_deg, tiers)

        # A FAILURE IS EVIDENCE TOO.
        #
        # The cache honoured a solve and ignored a refusal, so seven frames
        # were walked down all four rungs on every pass — the Ursa Major
        # constellation shot, Jupiter, a Milky Way frame, Saturn, two
        # Venus frames and the V379 Vulpeculae stack. Measured on the
        # 2026-09-20 deposit, that is the whole of the data stage's 13
        # minutes; the same stage was 40 seconds before these frames
        # entered the album. Every night, for the same answer.
        #
        # A refusal is only as durable as what produced it, so it is kept
        # only while the photograph, the hint, the ladder and the solver
        # are all the ones that produced it. Change any of them and the
        # frame is asked again. `--retry-failed` asks anyway.
        prev = (cache.get(p) or {}).get("result", {})
        if (not RETRY_FAILED and prev and not prev.get("solved")
                and prev.get("attempt") == key
                and prev.get("content_id")
                and prev.get("content_id") == _content_id(full)):
            skipped_failed += 1
            print(f"[{i}/{len(todo)}] {obj.get('id','?')}  {full.name}  "
                  f"— unchanged since it last failed ({prev.get('reason','no solution')}), "
                  f"not asked again")
            continue

        print(f"[{i}/{len(todo)}] {obj.get('id','?')}  {full.name}  hint RA={ra_deg} Dec={dec_deg} fov={fov_hint}° ...", end=" ", flush=True)
        rung = 0
        for rung, (why, kw) in enumerate(tiers):
            if rung:
                print(f"FAIL — retry {why} ...", end=" ", flush=True)
            res = solve_one(full, ra_deg, dec_deg, **kw)
            if res.get("solved"):
                break
        # Stamp WHICH file this solve describes, not just when it was made.
        # mtime alone does not survive a git checkout and does not change when
        # a tool rewrites a file in place with the same timestamp.
        res["content_id"] = _content_id(full)
        if not res.get("solved"):
            res["attempt"] = key
        cache[p] = {"mtime": full.stat().st_mtime, "result": res}
        if res.get("solved"):
            ok += 1
            print(f"OK ({res['solve_time_sec']}s)" if rung == 0
                  else f"OK on retry ({res['solve_time_sec']}s)")
        else:
            print("FAIL")

    atomic_write_text(CACHE_PATH, json.dumps(cache, indent=2, sort_keys=True), encoding="utf-8")
    asked = len(todo) - skipped_failed
    note = (f"   {skipped_failed} unchanged since they last failed, not asked again"
            if skipped_failed else "")
    print(f"\nSolved {ok}/{asked} asked{note}   Cache written → {CACHE_PATH}")


if __name__ == "__main__":
    main()
