#!/usr/bin/env python3
"""Stitch Seestar WIDE-camera frames into one altitude/azimuth panorama to trace an obstruction profile on.

Owner 2026-12-18: "I'm going to do some shots starting from east and going south direction getting 40 degree alt
shots. Then we stitch them together and then I draw the line where the obstructions are and we generate a pattern
from it."

Geometry, measured 2026-12-18 on the 09-02 Milky Way frames:
  * A WIDE frame AS STORED (row 0 first) shows the ZENITH AT THE TOP and AZIMUTH GROWING TO THE RIGHT. Three checks
    agree: the Seestar's own JPG preview matches the stored rows (r 0.82-0.96; every flip ~0), the end nearer the
    horizon is the brighter one in 15/15 low frames, and bright catalogue stars land on real stars in 6/6 frames
    with about twice the score of any other orientation.
  * The mount is alt-az, so each frame is a gnomonic view around its centre alt/az with "up" toward the zenith. The
    centre comes from the header's RA/DEC + DATE-OBS at the header's site (SITELAT/SITELONG). The site is used in
    memory only: it is never written out or printed.
  * Scale = XPIXSZ / FOCALLEN (55"/px for the 6 mm lens). Lens distortion is ignored: worst at the frame corners,
    well inside the planner's clearance margin.

Output (local only: the picture shows the observer's surroundings; git-ignored, never served to a remote client):
  data/horizon_pano/<id>.jpg   x = azimuth from az_start at PX_PER_DEG, y = altitude from alt_max (top) down
  data/horizon_pano/<id>.json  az_start, az_span, alt_min, alt_max, px_per_deg, frames, cover[az] = [lo, hi] | null

    python tools/horizon_pano.py --list
    python tools/horizon_pano.py --session "<folder>|<night>"
    python tools/horizon_pano.py --folder <dir-with-wide-frames>
    python tools/horizon_pano.py --photos <dir> [--alt 40]     # photos named by bearing: N.JPG, SE.jpg, 135.jpg

PHOTOS named by bearing (owner 12-18: eight shots N, NE ... NW, "each of those were taken at an elevation angle of 40
degrees"): the Seestar app's wide-camera photos carry no pointing, so the bearing comes from the file name and the
altitude from --alt or the folder's shots.json {"alt": 40}. The photos' own metadata (it holds GPS) is never read or
copied: the panorama is drawn from pixels only. Folders under data/horizon_photos/ are listed by the app.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))          # horizon_align (the shared camera model)
STASH = ROOT / "seestar_stash"
OUT = ROOT / "data" / "horizon_pano"
PHOTOS = ROOT / "data" / "horizon_photos"     # folders of bearing-named photos (git-ignored: they carry GPS)
BEARINGS = {"N": 0.0, "NNE": 22.5, "NE": 45.0, "ENE": 67.5, "E": 90.0, "ESE": 112.5, "SE": 135.0, "SSE": 157.5,
            "S": 180.0, "SSW": 202.5, "SW": 225.0, "WSW": 247.5, "W": 270.0, "WNW": 292.5, "NW": 315.0, "NNW": 337.5}
WIDE_RAD_PX_FULL = 1.6e-3 / 6.0     # the 6 mm wide lens at 1.6 um: 2160 px across = 33 deg
PX_PER_DEG = 10                  # 0.1 deg per panorama pixel: far finer than a traced roof line needs
WORK_BIN = 2                     # frames are reduced 2x before reprojection (110"/px, still 3x the panorama's)
MAX_FRAMES = 60                  # one frame per pointing is enough; a long session is thinned to this many
SAME_POINTING_DEG = 3.0
D2R = math.pi / 180


# ------------------------------------------------------------------ sky geometry (site stays in memory)

def _lst_deg(t: datetime, lon: float) -> float:
    jd = t.timestamp() / 86400.0 + 2440587.5
    return (280.46061837 + 360.98564736629 * (jd - 2451545.0) + lon) % 360


def radec_to_altaz(ra: float, dec: float, lat: float, lst: float) -> tuple[float, float]:
    h, d, p = (lst - ra) * D2R, dec * D2R, lat * D2R
    alt = math.asin(max(-1.0, min(1.0, math.sin(d) * math.sin(p) + math.cos(d) * math.cos(p) * math.cos(h))))
    az = math.atan2(-math.sin(h) * math.cos(d), math.sin(d) * math.cos(p) - math.cos(d) * math.sin(p) * math.cos(h))
    return alt / D2R, (az / D2R) % 360


def frame_info(path: Path) -> dict | None:
    """Header facts of one WIDE frame, or None. Carries the site privately (keys starting with '_')."""
    from astropy.io import fits
    try:
        h = fits.getheader(path)
    except Exception:
        return None
    if int(h.get("WIDECAM") or 0) != 1:
        return None
    try:
        t = datetime.fromisoformat(str(h["DATE-OBS"])).replace(tzinfo=timezone.utc)
        ra, dec = float(h["RA"]), float(h["DEC"])
        lat, lon = float(h["SITELAT"]), float(h["SITELONG"])
    except (KeyError, ValueError, TypeError):
        return {"path": path, "unplaced": True}
    alt, az = radec_to_altaz(ra, dec, lat, _lst_deg(t, lon))
    night = (t + timedelta(hours=lon / 15.0 - 12)).date().isoformat()     # local solar date of the evening
    rad_px = float(h.get("XPIXSZ") or 1.6) * 1e-3 / float(h.get("FOCALLEN") or 6.0)
    return {"path": path, "t": t, "night": night, "_alt": alt, "_az": az, "rad_px": rad_px,
            "w": int(h.get("NAXIS1") or 0), "h": int(h.get("NAXIS2") or 0)}


# ------------------------------------------------------------------ photos named by bearing

def bearing_of(stem: str) -> float | None:
    s = stem.strip().upper().replace(" ", "")
    if s in BEARINGS:
        return BEARINGS[s]
    m = re.fullmatch(r"(?:AZ)?(\d{1,3}(?:\.\d+)?)", s)
    return float(m.group(1)) % 360 if m else None


def photo_alt(d: Path) -> float:
    try:
        return float(json.loads((d / "shots.json").read_text(encoding="utf-8")).get("alt", 40.0))
    except (OSError, ValueError, AttributeError):
        return 40.0


def photo_files(d: Path) -> list[Path]:
    """the folder's pictures and those one folder down (extras/), the Mac's "._N.JPG" sidecars skipped"""
    out = []
    for sub in [d] + sorted(p for p in d.iterdir() if p.is_dir() and not p.name.startswith(".")):
        out += [p for p in sorted(sub.iterdir()) if p.is_file() and not p.name.startswith(".")
                and p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    return out


def photo_signature(paths: list[Path], d: Path) -> dict:
    return {p.relative_to(d).as_posix(): [p.stat().st_size, int(p.stat().st_mtime)] for p in paths}


def read_placement(d: Path) -> dict:
    """<folder>/placement.json (tools/horizon_place.py): every photo's own bearing, altitude and roll, solved from
    what the photos share (owner 12-18: "Maybe the compass is off ... you might be able to figure out where they go")"""
    try:
        rec = json.loads((d / "placement.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return rec if isinstance(rec, dict) and isinstance(rec.get("photos"), dict) else {}


def ensure_placement(d: Path, log=print) -> None:
    """solve placement.json when it is missing or the folder's photos changed (minutes: the CLI, never a listing)"""
    if read_placement(d).get("files") == photo_signature(photo_files(d), d):
        return
    import horizon_place
    rec = horizon_place.solve(d, log=log)
    (d / "placement.json").write_text(json.dumps(rec, indent=1), encoding="utf-8", newline="\n")


def photo_frames(d: Path, alt: float | None = None, use_pointing: bool = True) -> list[dict]:
    """Wide-camera photos of a folder (and its extras/). Pixels only: no EXIF is read. A photo the folder's
    placement.json places keeps that bearing, altitude and roll (named or not); otherwise a photo named by bearing is at
    its name and the folder's altitude, and with use_pointing the folder's pointing.json (tools/horizon_align.py: the
    shared lens and mount offsets solved from the seams) is applied (owner 12-18: "The house roofs have to line up")."""
    from PIL import Image
    alt = photo_alt(d) if alt is None else float(alt)
    place = read_placement(d).get("photos", {})
    out = []
    for p in photo_files(d):
        pl = place.get(p.relative_to(d).as_posix())
        az = float(pl["az"]) if pl else bearing_of(p.stem)
        if az is None:
            continue
        try:
            with Image.open(p) as im:
                w, h = im.size
        except Exception:
            continue
        t = datetime.fromtimestamp(p.stat().st_mtime, tz=timezone.utc)
        f = {"path": p, "t": t, "night": t.astimezone().date().isoformat(), "_alt": alt, "_az": az, "_roll": 0.0,
             "rad_px": WIDE_RAD_PX_FULL * 2160 / max(1, min(w, h)), "w": w, "h": h, "photo": True}
        if pl:
            import horizon_align
            f.update(_alt=float(pl["alt"]), _roll=float(pl.get("roll", 0.0)), placed=pl.get("how", "placement"))
            f["cam"] = horizon_align.basis(f["_az"], f["_alt"], f["_roll"])
        out.append(f)
    if use_pointing and len(out) >= 2 and not place:
        apply_pointing(d, out)
    return out


def _signature(frames: list[dict]) -> dict:
    return {f["path"].name: [f["path"].stat().st_size, int(f["path"].stat().st_mtime)] for f in frames}


def apply_pointing(d: Path, frames: list[dict]) -> None:
    pj = d / "pointing.json"
    rec = None
    try:
        rec = json.loads(pj.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        rec = None
    if not rec or rec.get("files") != _signature(frames) or "cams" not in rec:
        import horizon_align
        rec = horizon_align.refine(frames)
        rec["files"] = _signature(frames)
        pj.write_text(json.dumps(rec, indent=1), encoding="utf-8")
    for f in frames:
        cam = rec["cams"].get(f["path"].name)
        if cam:
            f["cam"] = tuple(np.array(v, dtype=float) for v in cam)
            f["rad_px"] = float(rec["rad_px"])
            f["k1"] = float(rec.get("k1", 0.0))


def photo_sessions(root: Path = PHOTOS) -> list[dict]:
    out = []
    if not root.is_dir():
        return out
    for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
        fr = photo_frames(d)
        if len(fr) >= 2:
            sid = f"photos|{d.name}"
            out.append({"id": sid, "folder": d.name, "night": max(f["night"] for f in fr), "frames": len(fr),
                        "built": (OUT / (safe_id(sid) + ".json")).exists(),
                        "label": f"{d.name} · {len(fr)} photos at {photo_alt(d):g}°"})
    return out


# ------------------------------------------------------------------ sessions

def _wide_folder(d: Path) -> bool:
    from astropy.io import fits
    fs = sorted(d.glob("*.fit"))
    for f in (fs[:1] + fs[-1:]):
        try:
            if int(fits.getheader(f).get("WIDECAM") or 0) == 1:
                return True
        except Exception:
            pass
    return False


def sessions(stash: Path = STASH, photos: Path = PHOTOS) -> list[dict]:
    """Every (folder, night) of WIDE frames in the stash, plus every folder of bearing-named photos."""
    out = photo_sessions(photos)
    if not stash.is_dir():
        return out
    for d in sorted(p for p in stash.iterdir() if p.is_dir()):
        if not _wide_folder(d):
            continue
        nights: dict[str, int] = {}
        for f in sorted(d.glob("*.fit")):
            fi = frame_info(f)
            if fi and not fi.get("unplaced"):
                nights[fi["night"]] = nights.get(fi["night"], 0) + 1
        for n, c in sorted(nights.items()):
            sid = f"{d.name}|{n}"
            out.append({"id": sid, "folder": d.name, "night": n, "frames": c,
                        "built": (OUT / (safe_id(sid) + ".json")).exists()})
    return out


def safe_id(sid: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", sid).strip("_")[:80] or "pano"


def session_frames(sid: str, stash: Path = STASH, photos: Path = PHOTOS) -> list[dict]:
    folder, _, night = sid.partition("|")
    if folder == "photos":
        d = photos / night
        if not night or any(c in night for c in "/\\:") or night.startswith(".") or not d.is_dir():
            raise SystemExit(f"no such photo folder: {night!r}")
        return photo_frames(d)
    d = stash / folder
    if not folder or "/" in folder or "\\" in folder or folder.startswith(".") or not d.is_dir():
        raise SystemExit(f"no such wide-camera folder in the stash: {folder!r}")
    fr = [fi for f in sorted(d.glob("*.fit")) if (fi := frame_info(f)) and not fi.get("unplaced") and fi["night"] == night]
    return fr


def thin(frames: list[dict]) -> list[dict]:
    """One frame per pointing (the middle one), so a long session costs no more than its distinct views."""
    groups: list[list[dict]] = []
    for f in sorted(frames, key=lambda x: x["t"]):
        for g in groups:
            a = g[0]
            sep = math.degrees(math.acos(max(-1.0, min(1.0,
                math.sin(a["_alt"] * D2R) * math.sin(f["_alt"] * D2R)
                + math.cos(a["_alt"] * D2R) * math.cos(f["_alt"] * D2R) * math.cos((a["_az"] - f["_az"]) * D2R)))))
            if sep < SAME_POINTING_DEG:
                g.append(f)
                break
        else:
            groups.append([f])
    picked = [g[len(g) // 2] for g in groups]
    if len(picked) > MAX_FRAMES:
        picked = picked[:: math.ceil(len(picked) / MAX_FRAMES)]
    return picked


# ------------------------------------------------------------------ pixels

def load_picture(f: dict) -> np.ndarray:
    """Float RGB 0-1 of the frame as stored (zenith up). The Seestar's own JPG preview when present (already
    debayered and stretched); otherwise the FITS, binned 2x2 to mono and stretched."""
    import cv2
    jpg = f["path"] if f.get("photo") else f["path"].with_suffix(".jpg")
    img = cv2.imread(str(jpg), cv2.IMREAD_COLOR) if jpg.exists() else None
    if img is not None and img.shape[1] == f["w"] and img.shape[0] == f["h"]:
        rgb = img[:, :, ::-1].astype(np.float32) / 255.0
    else:
        from astropy.io import fits
        d = fits.getdata(f["path"]).astype(np.float32)
        d = d[: d.shape[0] // 2 * 2, : d.shape[1] // 2 * 2]
        m = d.reshape(d.shape[0] // 2, 2, d.shape[1] // 2, 2).mean(axis=(1, 3))
        m = cv2.resize(m, (f["w"], f["h"]), interpolation=cv2.INTER_LINEAR)
        lo, hi = np.percentile(m, 0.5), np.percentile(m, 99.8)
        x = np.clip((m - lo) / max(hi - lo, 1e-6), 0, 1)
        x = np.arcsinh(x * 20) / np.arcsinh(20)
        rgb = np.repeat(x[:, :, None], 3, axis=2)
    return cv2.resize(rgb, (f["w"] // WORK_BIN, f["h"] // WORK_BIN), interpolation=cv2.INTER_AREA)


def frame_map(f: dict, alt: np.ndarray, az: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where panorama directions (alt, az in degrees) fall in the reduced frame: col, row, weight (0 outside).
    Camera = horizon_align's model: the solved basis (f["cam"], else zenith-up at the frame's alt/az), scale, k1."""
    import horizon_align as ha
    W, H = f["w"] // WORK_BIN, f["h"] // WORK_BIN
    s = f["rad_px"] * WORK_BIN
    cam = f.get("cam") or ha.basis(f["_az"], f["_alt"], 0.0)
    A, Z = alt * D2R, az * D2R
    d = np.stack([np.cos(A) * np.sin(Z), np.cos(A) * np.cos(Z), np.sin(A)], axis=-1)
    col, row, ok = ha.dir_to_pix(d, W, H, cam, s, f.get("k1", 0.0))
    edge = np.minimum.reduce([col, W - 1 - col, row, H - 1 - row])
    wgt = np.where(ok & (edge >= 0), np.clip(edge / (0.08 * W), 0.02, 1.0), 0.0)
    return col.astype(np.float32), row.astype(np.float32), wgt.astype(np.float32)


def stitch(frames: list[dict]) -> tuple[np.ndarray, dict]:
    """Equirectangular panorama of the frames' union, cropped to what they cover."""
    import cv2
    if not frames:
        raise SystemExit("no placed wide-camera frames")
    # full-sky coverage at 1 deg first, to choose the crop (and where the panorama starts, so it never wraps north)
    ga, gz = np.meshgrid(np.arange(0.5, 90, 1.0), np.arange(0.5, 360, 1.0), indexing="ij")
    cov = np.zeros_like(ga, dtype=bool)
    for f in frames:
        cov |= frame_map(f, ga, gz)[2] > 0
    cols = cov.any(axis=0)
    if not cols.any():
        raise SystemExit("the frames cover no sky above the horizon")
    # start just after the widest uncovered run of azimuth
    best, run, start = -1, 0, 0
    for i in range(720):
        if not cols[i % 360]:
            run += 1
            if run > best:
                best, start = run, (i + 1) % 360
        else:
            run = 0
    if cols.all():
        start, span = 0, 360
    else:
        idx = [(i - start) % 360 for i in range(360) if cols[i]]
        span = max(idx) + 1
        start = (start - 2) % 360
        span = min(360, span + 4)
    rows = np.where(cov.any(axis=1))[0]
    alt_min, alt_max = max(0, int(rows.min()) - 2), min(90, int(rows.max()) + 3)

    Wp, Hp = span * PX_PER_DEG, (alt_max - alt_min) * PX_PER_DEG
    pa = alt_max - (np.arange(Hp) + 0.5) / PX_PER_DEG
    pz = (start + (np.arange(Wp) + 0.5) / PX_PER_DEG) % 360
    PA, PZ = np.meshgrid(pa, pz, indexing="ij")
    acc = np.zeros((Hp, Wp, 3), np.float32)
    wsum = np.zeros((Hp, Wp), np.float32)
    for i, f in enumerate(frames):
        col, row, wgt = frame_map(f, PA, PZ)
        if not (wgt > 0).any():
            continue
        img = load_picture(f)
        got = cv2.remap(img, col, row, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        acc += got * wgt[:, :, None]
        wsum += wgt
        print(f"@@WL {100 * (i + 1) / len(frames):.0f} frame {i + 1}/{len(frames)}", flush=True)
    pano = np.where(wsum[:, :, None] > 0, acc / np.maximum(wsum, 1e-6)[:, :, None], 0.0)
    cover = []
    for b in range(360):
        x = (b - start) % 360
        if x >= span:
            cover.append(None)
            continue
        c = wsum[:, x * PX_PER_DEG: (x + 1) * PX_PER_DEG].max(axis=1) > 0
        r = np.where(c)[0]
        cover.append(None if r.size == 0 else [round(alt_max - (r.max() + 1) / PX_PER_DEG, 1),
                                                round(alt_max - r.min() / PX_PER_DEG, 1)])
    meta = {"az_start": start, "az_span": span, "alt_min": alt_min, "alt_max": alt_max, "px_per_deg": PX_PER_DEG,
            "width": Wp, "height": Hp, "frames": len(frames), "cover": cover,
            "orientation": "wide frames as stored: zenith up, azimuth grows right (measured 2026-12-18)"}
    return pano, meta


def build(sid: str, frames: list[dict], out: Path = OUT) -> dict:
    import cv2
    pano, meta = stitch(thin(frames))
    out.mkdir(parents=True, exist_ok=True)
    name = safe_id(sid)
    jpg = out / f"{name}.jpg"
    cv2.imwrite(str(jpg), (np.clip(pano, 0, 1) * 255 + 0.5).astype(np.uint8)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    folder, _, rest = sid.partition("|")
    label = (f"{rest} · {len(frames)} photos at {round(float(np.median([f['_alt'] for f in frames]))):g}°"
             if folder == "photos" and frames
             else f"{rest} · {folder} · {len(frames)} frames")
    meta.update({"id": sid, "image": jpg.name, "label": label, "frames_in_session": len(frames),
                 "built": datetime.now().isoformat(timespec="seconds")})
    if folder == "photos":
        # the 3D dome projects every photo itself from the dome's centre (owner 12-18: "I expected a 3D dome"), so it
        # needs each photo's file, bearing, altitude and lens; the lens is the Seestar S30 Pro wide camera's 32.13 x
        # 54.22 deg (owner 12-18), which the header pixel size and focal length give exactly
        meta["photos"] = [{"src": "/" + f["path"].resolve().relative_to(ROOT).as_posix(), "az": round(f["_az"], 3),
                           "alt": round(f["_alt"], 3), "roll": round(f.get("_roll", 0.0), 3), "w": f["w"], "h": f["h"],
                           "fov_w": round(2 * math.degrees(math.atan(f["w"] / 2 * f["rad_px"])), 3),
                           "fov_h": round(2 * math.degrees(math.atan(f["h"] / 2 * f["rad_px"])), 3)}
                          for f in sorted(frames, key=lambda f: f["_az"])]
    (out / f"{name}.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    write_index(out)
    return meta


def write_index(out: Path = OUT) -> list:
    """data/horizon_pano/index.json: every stitched panorama, for the mini dome page (web/horizon_dome.html)."""
    idx = []
    for f in sorted(out.glob("*.json")):
        if f.name == "index.json":
            continue
        try:
            m = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (out / str(m.get("image", ""))).is_file():
            idx.append({k: m.get(k) for k in ("id", "label", "image", "built", "az_start", "az_span", "alt_min",
                                               "alt_max", "px_per_deg", "width", "height", "frames", "photos")
                        if k != "photos" or m.get(k)})
    (out / "index.json").write_text(json.dumps(idx, indent=1), encoding="utf-8")
    return idx


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--list", action="store_true", help="list the wide-camera sessions in the stash")
    ap.add_argument("--list-json", action="store_true", help="the same, as one JSON line (for the app)")
    ap.add_argument("--session", help='"<folder>|<night>" from --list')
    ap.add_argument("--folder", help="any folder of wide-camera .fit frames (all of them are used)")
    ap.add_argument("--photos", help="a folder of wide-camera photos named by bearing (N.JPG, SE.jpg, 135.jpg)")
    ap.add_argument("--alt", type=float, default=None, help="the photos' altitude (default: shots.json, else 40)")
    ap.add_argument("--no-place", action="store_true",
                    help="photos stay at their names (no tools/horizon_place.py solve): for synthetic fixtures")
    a = ap.parse_args()
    if a.list_json:
        print(json.dumps(sessions()))
        return 0
    if a.list:
        for s in sessions():
            print(f"{s['id']}  frames {s['frames']}  built {s['built']}")
        return 0
    if a.session:
        if a.session.startswith("photos|") and not a.no_place:
            ensure_placement(PHOTOS / a.session.partition("|")[2])
        fr = session_frames(a.session)
        sid = a.session
    elif a.photos:
        d = Path(a.photos)
        if not a.no_place:
            ensure_placement(d)
        fr = photo_frames(d, a.alt)
        sid = f"photos|{d.name}"
    elif a.folder:
        d = Path(a.folder)
        fr = [fi for f in sorted(d.glob("*.fit")) if (fi := frame_info(f)) and not fi.get("unplaced")]
        sid = f"{d.name}|folder"
    else:
        ap.print_help()
        return 2
    if not fr:
        print("no placed wide-camera frames (FITS need WIDECAM=1, RA/DEC, DATE-OBS and the site; photos need a bearing name)")
        return 1
    meta = build(sid, fr)
    print(f"panorama {meta['width']} x {meta['height']} px from {meta['frames']} pointings "
          f"({meta['frames_in_session']} frames) -> data/horizon_pano/{meta['image']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
