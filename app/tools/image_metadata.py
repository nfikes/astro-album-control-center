"""Per-image acquisition + processing records for the public site (owner 2026-12-11).

The owner's brief is the image-metadata guide (AstroBin-style transparency, no "AI slop"): every value comes from a
FITS header, a file count, a pipeline log or the owner himself; what cannot be proven stays null and is listed under
"Needs Nathan"; mixed settings are flagged, never averaged away; pixels are never touched.

    python tools/image_metadata.py            # writes data/image_metadata.json + docs/REPORT_image_metadata.md

Reads: data/photos.json (the album, one record per entry), data/frame_depth.json (what each master KEPT: master
header STACKCNT/LIVETIME + the stack manifest), the staged subs' FITS headers (siril/<id>/subs), the Seestar's own
stacked FITS (seestar_stash/**/Stacked_*.fit), the ASIP version locks (data/user_pipelines.json) and the site build's
filename map (public_gallery/publish.build_rename_map).

Privacy: only the keys in SUB_KEYS are read from a header. Site keys (SITELAT, SITELONG, ...) and the TELESCOP serial
never enter a record.
"""
from __future__ import annotations

import collections
import datetime as dt
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "pipeline")]

OUT = ROOT / "data" / "image_metadata.json"
REPORT = ROOT / "docs" / "REPORT_image_metadata.md"
SUB_KEYS = ("DATE-OBS", "EXPTIME", "FILTER", "GAIN", "CCD-TEMP", "CREATOR", "EQMODE", "WIDECAM", "STACKCNT",
            "TOTALEXP", "XBINNING", "YBINNING", "RA", "DEC")
APP_STATE = ROOT / "data" / "app_state_backup.json"
REVIEW = ROOT / "shipping_review" / "metadata_review"          # the owner sorts photos by eye (2026-12-11)
VERDICTS = ROOT / "data" / "seestar_ai_verdicts.json"          # his sort, kept durably: {file name: true/false}


def verdicts() -> dict:
    v = json.loads(VERDICTS.read_text(encoding="utf-8")) if VERDICTS.exists() else {}
    for folder, ai in (("Sort here - AI enhanced", True), ("Sort here - not AI", False)):
        for p in (REVIEW / folder).glob("*") if (REVIEW / folder).exists() else []:
            v[p.name] = ai
    # null = the owner looked and cannot tell (2026-12-11: Gamma CrA 08-23 "may or may not be AI")
    if v:
        VERDICTS.write_text(json.dumps(dict(sorted(v.items())), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return v
FILTER_NAME = {"IRCUT": "IR-cut filter", "UVIR": "IR-cut filter", "LP": "Dual-band (Hα/Hβ + OIII)",
               "DUALBAND": "Dual-band (Hα/Hβ + OIII)"}
# ASIP 2.0.0 = the pipeline rebuild that re-rendered the album from 2026-11-26 and was published as 7.87.63 on
# 2026-12-05 (commit 0407465, docs/ASIP_VERSIONS.md). Earlier renders are 1.0.0 ("the code of their day").
V2_FROM = dt.date(2026, 11, 26)
V2_LOCK = "ASIP 2.0.0 (locked)"
LOCKS = {"2.0.0": V2_LOCK, "3.0.0": "ASIP 3.0.0 (locked)"}
MIXED_ONLY = {"filter_split", "filter_conditioner", "filter_combine", "stack_2", "continuum_subtraction", "galaxy_light_correction"}


def stamped_version(photo: Path) -> str | None:
    """The version stamped into the picture itself (signature.asip_tag). 2026-12-14: the file date called 30 shipped
    ASIP 3 renders "ASIP 2", so the site would have contradicted the photo's own stamp. The right digit leads the others
    by 0.06+ on all 33 photos shipped that day (30 ASIP 3, 3 ASIP 2); under 0.04, or no stamp, the date decides."""
    try:
        import asip_tag_album as T
        s = sorted(((T.tag_score(photo, f"ASIP {n}"), n) for n in (1, 2, 3)), reverse=True)
    except Exception:                                          # noqa: BLE001 -- no stamp to read: the date decides
        return None
    return f"{s[0][1]}.0.0" if s[0][0] > T.TAG_SCORE and s[0][0] - s[1][0] >= 0.04 else None

# node -> [(program, step, AI?)]: what each pipeline node runs, from tools/pipeline_recipe.NODES (file / does).
NODE_STEPS = {
    "discard": [("ASIP", "Sub selection (quality, per-pixel cloud weighting)", False)],
    "frame_sky": [("ASIP", "Per-frame sky glow removal", False)],
    "register": [("Siril", "Star registration onto a pinned reference frame", False)],
    "stack": [("Siril + ASIP", "Integration (Siril conversion/alignment, ASIP weighted stack)", False)],
    "supersample": [("Siril", "2x CFA drizzle master", False)],
    "bgext": [("GraXpert", "Background extraction (AI model)", True)],
    "pcc": [("ASTAP", "Plate solving", False),
            ("Siril", "Spectrophotometric colour calibration (SPCC, Gaia DR3 spectra)", False)],
    "sky_colour": [("ASIP", "Uniform sky colour", False)],
    "denoise": [("GraXpert", "Denoise on the linear frame (AI model)", True)],
    # owner 2026-12-12: "DSND is part of ASIP so you don't need to show it in software" -- ASIP's own network, so the
    # program is ASIP; the step stays marked AI for the disclosure. It is the final pass on the finished picture.
    "n2n": [("ASIP", "Deep Sky Neural Denoiser (DSND): ASIP's own Noise2Noise network, final pass", True)],
    "stretch_prep": [("ASIP", "Stretch preparation", False)],
    "stretch": [("ASIP", "Colour smoothing + shadow-protected stretch", False)],
    "starnet": [("StarNet", "Star / starless separation (neural network)", True)],
    "carpet": [("ASIP", "Star-layer residue cleanup", False)],
    "handback": [("ASIP", "Galaxy light returned from the star layer", False)],
    "star_limit": [("ASIP", "Star colour limit", False)],
    "starcolour": [("ASIP", "Star colour limit", False)],
    "dual_band": [("ASIP", "Dual-band line mapping", False)],   # its OIII GraXpert pass is off (2.0.0: --line-bend off;
                                                                #  3.0 line_bend zeroes OIII_DENOISE on that path)
    "star_dr": [("ASIP", "Star brightness curve", False)],
    "tone": [("ASIP", "Tone: black point + midtone", False)],
    "recombine": [("ASIP", "Stars + starless recombined", False)],
    "blowout": [("ASIP", "Highlight shoulder for bright cores", False)],
    "balance": [("ASIP", "Noise balance", False)],
    "midband": [("ASIP", "Mid-scale mottle reduction", False)],
    "sharpen": [("ASIP", "Luminance sharpening", False)],
    "starless_sharpen": [("ASIP", "Starless-layer sharpening", False)],
    "haze_relief": [("ASIP", "Star haze relief", False)],
    "mscale_nr": [("ASIP", "Multiscale noise reduction (not AI)", False)],
    "sat_prep": [("ASIP", "Colour-noise preparation", False)],
    "saturation": [("ASIP", "Saturation", False)],
    "minimal": [("ASIP", "Tone curve + soft stars (cluster finish)", False)],
    "disk_lift": [("ASIP", "Galaxy disk lift", False)],
    "deconv": [("Siril", "Deconvolution (Richardson-Lucy, measured PSF)", False)],
    "final_denoise": [("GraXpert", "Final denoise (AI model)", True)],
    "star_gaia": [("ASIP + ESA Gaia DR3", "Star colours from the Gaia DR3 catalogue", False)],
    "filter_split": [("ASIP", "Subs split by filter", False)],
    "filter_conditioner": [("ASIP", "Secondary-filter conditioning", False)],
    "filter_combine": [("ASIP", "Filter combine", False)],
    "stack_2": [("Siril + ASIP", "Second filter's own integration", False)],
    "continuum_subtraction": [("ASIP", "Continuum subtraction on the dual-band stack", False)],
    "galaxy_light_correction": [("ASIP", "Galaxy starlight removed from the line layer", False)],
    "shrink": [("ASIP", "2x render averaged back to native size", False)],
}
SKIP_NODES = {"subs", "output", "ship", "crop", "signature", "category"}


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def header(p: Path) -> dict:
    from astropy.io import fits
    try:
        h = fits.getheader(str(p))
    except Exception:                                          # noqa: BLE001 -- an unreadable file is reported, not fatal
        return {}
    out = {k: h.get(k) for k in SUB_KEYS if k in h}
    # the site, kept PRIVATE (underscore keys never enter a record): only its Bortle class leaves this module
    lat, lon = _deg(h.get("SITELAT")), _deg(h.get("SITELONG"))
    if lat is not None and lon is not None:
        out["_site"] = (round(lat, 3), round(lon, 3))
    return out


def _deg(v):
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        m = re.match(r"\s*([+-]?)(\d+)[:\s]+(\d+)[:\s]+([\d.]+)", str(v))
        if not m:
            return None
        x = int(m.group(2)) + int(m.group(3)) / 60 + float(m.group(4)) / 3600
        return -x if m.group(1) == "-" else x


def moon_pct(times: list) -> list | None:
    """Moon illumination (%) at the median sub time of each night (geocentric; owner 2026-12-11)."""
    if not times:
        return None
    import numpy as np
    from astropy.coordinates import get_body, get_sun
    from astropy.time import Time
    nights = collections.defaultdict(list)
    for x in times:
        t = dt.datetime.fromisoformat(x[:19])
        nights[(t - dt.timedelta(hours=12)).date()].append(t)        # one observing night spans midnight UTC
    mids = [sorted(v)[len(v) // 2] for _, v in sorted(nights.items())]
    tt = Time(mids, scale="utc")
    sun, moon = get_sun(tt), get_body("moon", tt)
    el = sun.separation(moon).rad
    ph = np.arctan2(sun.distance.au * np.sin(el), moon.distance.au - sun.distance.au * np.cos(el))
    pct = sorted(int(round(v)) for v in (1 + np.cos(ph)) / 2 * 100)
    return [pct[0], pct[-1]]


_BORTLE: dict = {}


AWAY = ROOT / "data" / "away_nights.json"   # trip nights: {UTC date: Bortle} -- dates and classes only, no location
_AWAY: dict = {}
HOME_KM = 25          # the Seestar's recorded site sits ~6 km off home (a coarse position fix), measured 2026-12-11


def _home() -> tuple:
    """(lat, lon, bortle) of the app's own observing location -- PRIVATE, never written anywhere."""
    if "home" not in _BORTLE:
        h = (None, None, 5)
        try:
            st = json.loads(APP_STATE.read_text(encoding="utf-8"))
            b = _find(st, "bortle")
            h = (float(_find(st, "lat")), float(_find(st, "lon")), int(b) if isinstance(b, (int, float)) else 5)
        except (OSError, ValueError, TypeError):
            pass
        _BORTLE["home"] = h
    return _BORTLE["home"]


def _km(a, b) -> float:
    import math
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    return 6371 * math.acos(min(1.0, math.sin(la1) * math.sin(la2) + math.cos(la1) * math.cos(la2) * math.cos(lo1 - lo2)))


def bortle_of(sites: list) -> tuple:
    """Owner 2026-12-11: Bortle 5 at home (the app's setting, which its atlas lookup at the app's location confirms).
    Subs recorded away from home take the bundled Lorenz 2025 atlas (tools/bortle.py, offline) at their own site."""
    hl, hn, hb = _home()
    vals, away = set(), False
    for s in set(sites):
        if hl is not None and _km(s, (hl, hn)) <= HOME_KM:
            vals.add(hb)
            continue
        if s not in _BORTLE:
            try:
                from bortle import bortle_for
                _BORTLE[s] = bortle_for(*s).get("bortle")
            except Exception:                                  # noqa: BLE001
                _BORTLE[s] = None
        if _BORTLE[s]:
            vals.add(_BORTLE[s])
            away = True
    if vals:
        return (vals.pop() if len(vals) == 1 else sorted(vals)), (
            "home: the app's Bortle setting" + (" + the light-pollution atlas at the subs' site away from home"
                                                if away else "") + " (no location is stored)")
    return hb, "the app's Bortle setting (owner 2026-12-11: Bortle 5 at home for a long while)"


def find_away(heads: dict) -> dict:
    """Owner 2026-12-11: "a couple photos, like 4 5, were near Richmond ... everything else has been in suburban
    areas". A recorded position used on only one or two nights, far from home, is a trip; every other night is the
    suburban home sky. (The Seestar wrote one stale position ~320 km off on 20 summer nights at home.)"""
    hl, hn, _ = _home()
    nights = collections.defaultdict(set)
    for h in heads.values():
        if h.get("_site") and h.get("DATE-OBS"):
            nights[(round(h["_site"][0], 1), round(h["_site"][1], 1))].add(h["DATE-OBS"][:10])
    away = {}
    for k, ds in nights.items():
        if len(ds) <= 2 and (hl is None or _km(k, (hl, hn)) > HOME_KM):
            try:
                from bortle import bortle_for
                b = bortle_for(*k).get("bortle")
            except Exception:                                  # noqa: BLE001
                b = None
            for d in ds:
                away[d] = {"bortle": b}
    return dict(sorted(away.items()))


def bortle_nights(times: list) -> tuple:
    hb = _home()[2]
    if not _AWAY and AWAY.exists():
        _AWAY.update(json.loads(AWAY.read_text(encoding="utf-8")).get("nights") or {})
    vals = {(_AWAY.get(t[:10]) or {}).get("bortle") or hb for t in times} or {hb}
    trip = any(t[:10] in _AWAY for t in times)
    return (vals.pop() if len(vals) == 1 else sorted(vals)), (
        "owner 2026-12-11: suburban sky everywhere (the app's Bortle " + str(hb) + ")"
        + ("; a trip night takes the light-pollution atlas at that night's recorded site (data/away_nights.json)"
           if trip else ""))


def _find(o, key):
    if isinstance(o, dict):
        if key in o:
            return o[key]
        for v in o.values():
            r = _find(v, key)
            if r is not None:
                return r
    elif isinstance(o, list):
        for v in o:
            r = _find(v, key)
            if r is not None:
                return r
    return None


def _hm(sec) -> str:
    m = int(round((sec or 0) / 60))
    return f"{m // 60} h {m % 60:02d} m" if m >= 60 else f"{m} m"


def _radec(ra: float, dec: float) -> str:
    h = ra / 15
    hh, mm = int(h), int((h % 1) * 60)
    ss = int(round(((h % 1) * 60 % 1) * 60)) % 60
    sg = "−" if dec < 0 else "+"
    d = abs(dec)
    return f"RA {hh}h {mm:02d}m {ss:02d}s · Dec {sg}{int(d)}° {int((d % 1) * 60):02d}′"


WF_LABEL = {"raw": "Processed from raw subs", "seestar_app": "Seestar app processed (pre-raw workflow)",
            "seestar_device": "Seestar on-device stack"}


# AstroBin-style facts (owner 2026-12-12: "any other thing that you can include that astrobin does we should consider").
# The telescope's own optics and camera: focal length and pixel size are its subs' FOCALLEN / XPIXSZ headers (160 mm,
# 2.9 um, 3840 x 2160 = the Sony IMX585); the 30 mm aperture is the S30 Pro's.
SCOPE_FACTS = {"ZWO Seestar S30 Pro": {"aperture_mm": 30, "focal_mm": 160.0, "pixel_um": 2.9,
                                       "camera": "Sony IMX585 colour CMOS, built in (3840 × 2160, 2.9 µm pixels)"}}
_SOLVES: dict | None = None


def _solve(album_file: str) -> dict:
    """The album photo's plate solve (data/astap_cache.json, ASTAP): image size and arcsec per pixel."""
    global _SOLVES
    if _SOLVES is None:
        try:
            _SOLVES = json.loads((ROOT / "data" / "astap_cache.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            _SOLVES = {}
    r = (_SOLVES.get(album_file) or {}).get("result") or {}
    return r if r.get("solved") and r.get("image_size") and r.get("scale_arcsec_per_pixel") else {}


def asip_number(v) -> str:
    """ASIP is named by whole numbers (owner 2026-12-12: "we will jsut stick to numbers for ASIP"): "2.0.0" -> "2",
    "3.0.0-dev" -> "3"; anything after the number (a "(locked)" note) is kept."""
    import re
    return re.sub(r"\b(\d+)\.\d+(?:\.\d+)?(?:-[A-Za-z]+)?", r"\1", str(v or "")).strip()


def _software(steps: list) -> str:
    """Every program the processing record names, in order, once each."""
    names = []
    for st in steps or []:
        t = str(st.get("tool") or "")
        t = t.replace(" (publish)", "")
        if "(on device)" in t or t == "ZWO Seestar S30 Pro":
            t = "Seestar firmware (on-device stack)"
        elif t == "Seestar app":
            t = "Seestar app (AI denoise)"
        for part in t.split(" + "):
            if part and part not in names:
                names.append(part)
    return ", ".join(names)


def card(rec: dict) -> dict:
    """What the photo shows: one line under it, the rest in the side dropdown (owner 2026-12-11: AI steps live
    on the pipeline page, not on each photo)."""
    acq = [a for a in rec["acquisition"] if a.get("integration_s")]
    tot = sum(a["integration_s"] for a in acq)
    pr = rec["processing"]
    who = (f"ASIP {asip_number(pr['pipeline_version'])}" if pr.get("pipeline") == "ASIP" and pr.get("pipeline_version")
           else pr.get("pipeline") or WF_LABEL.get(rec.get("workflow")) or "Seestar")
    line = [who]
    if tot:
        sh = " · ".join(f"{a['filter'].split(' (')[0]} {a['share_pct']}%" for a in acq if a.get("share_pct") is not None) \
            if len(acq) > 1 else ""
        line.append(_hm(tot) + (f" ({sh})" if sh else ""))
    d = rec["capture"].get("dates_utc") or []
    if d:
        line.append(f"{len(d)} night{'s' if len(d) > 1 else ''}")
    bo = rec["capture"].get("location_bortle")
    if bo:
        line.append(f"Bortle {bo[0]}–{bo[-1]}" if isinstance(bo, list) else f"Bortle {bo}")
    # Bullets, one fact each, labelled plainly (owner 2026-12-12: "it is better to arrange it into short
    # bulletpoints" ... "make it more clear what things are. Like Sensor can be split into ISO gain ... and
    # temperature, the Filter bullet can be split into Dualband and IRCUT").
    # FIXED SET (owner 2026-12-12: "Make sure the amount of bullets is fixed so keep a IRCUT bullet there but if it
    # doesn't have information it can have 0 subs"): every photo carries the same bullets in the same order. A filter
    # this photo did not use reads "0 subs"; a value nobody recorded reads NR -- never a guess.
    NR = "not recorded"
    eq = rec["equipment"]
    known = [a for a in rec["acquisition"] if a.get("filter")]
    unknown = [a for a in rec["acquisition"] if not a.get("filter")]

    def subs_text(a):
        if a.get("subs") and a.get("sub_exposure_s"):
            t = f"{a['subs']} subs × {a['sub_exposure_s']:g} s"
            return t + (f" = {_hm(a['integration_s'])}" if a.get("integration_s") else "")
        if a.get("subs"):
            return f"{a['subs']} subs" + (f", {_hm(a['integration_s'])}" if a.get("integration_s") else "")
        return _hm(a["integration_s"]) if a.get("integration_s") else NR

    def filt(name):
        rows = [a for a in known if a["filter"] == name]
        if rows:
            return subs_text(rows[0])
        return "0 subs" if known else NR            # only a photo whose filters ARE known can say "not used"

    gains, temps = [], []
    for a in rec["acquisition"]:
        g = a.get("gain")
        for x in (g if isinstance(g, list) else [g]):
            if x is not None and x not in gains:
                gains.append(x)
        t = a.get("sensor_temp_c")
        temps += [x for x in (t if isinstance(t, list) else [t]) if isinstance(x, (int, float))]
    total = _hm(tot) if tot else NR
    if unknown and tot:                              # subs whose filter was never recorded still count, said plainly
        total = (subs_text(unknown[0]) if len(rec["acquisition"]) == 1 else total) + " (filter not recorded)"
    temp = NR
    if temps:
        lo, hi = round(min(temps), 1), round(max(temps), 1)
        temp = f"{lo:g}–{hi:g} °C" if lo != hi else f"{lo:g} °C"
    mp = rec["capture"].get("moon_illumination_pct")
    sc = SCOPE_FACTS.get(eq.get("telescope") or "")
    fov = NR
    so = _solve(rec.get("album_file") or "")
    if so:                                           # the photo's own extent from its plate solve, long side first
        w, h = sorted((x * so["scale_arcsec_per_pixel"] / 3600 for x in so["image_size"][:2]), reverse=True)
        fov = f"{w:.1f}° × {h:.1f}°" if h >= 1 else f"{w * 60:.0f}′ × {h * 60:.0f}′"
    if pr.get("pipeline") == "ASIP":
        proc = f"ASIP {asip_number(pr.get('pipeline_version'))}".strip()
    else:
        proc = pr.get("pipeline") or WF_LABEL.get(rec.get("workflow")) or NR
    det = [
        ("Telescope", eq.get("telescope") or NR),
        ("Optics", (f"{sc['aperture_mm']} mm aperture, {sc['focal_mm']:g} mm focal length "
                    f"(f/{sc['focal_mm'] / sc['aperture_mm']:.1f})") if sc else NR),
        ("Camera", sc["camera"] if sc else NR),
        ("Mount", eq.get("mount_mode") or NR),
        (FILTER_NAME["IRCUT"], filt(FILTER_NAME["IRCUT"])),
        (FILTER_NAME["DUALBAND"], filt(FILTER_NAME["DUALBAND"])),
        ("Total integration", total),
        # the camera's gain setting (the Seestar has no ISO); mixed gains are listed, never averaged
        ("Sensor gain", "/".join(f"{x:g}" if isinstance(x, (int, float)) else str(x)
                                 for x in sorted(gains, key=str)) if gains else NR),
        ("Sensor temperature", temp),
        ("Nights (UTC)", (d[0] if len(d) == 1 else f"{len(d)}, {d[0]} to {d[-1]}") if d else NR),
        ("Moon illumination", (f"{mp[0]}%" if mp[0] == mp[1] else f"{mp[0]}–{mp[1]}%") if mp else NR),
        ("Sky (Bortle)", (f"{bo[0]}–{bo[-1]}" if isinstance(bo, list) else f"{bo}") if bo else NR),
        ("Image centre", _radec(rec["ra_deg"], rec["dec_deg"]) if rec.get("ra_deg") is not None else NR),
        ("Field of view", fov),
        ("Pixel scale", f"{206.265 * sc['pixel_um'] / sc['focal_mm']:.2f}″ per pixel (camera native)" if sc else NR),
        ("Calibration", "darks + bias on board (Seestar)" if rec["calibration"].get("onboard") else NR),
        ("Software", _software(pr.get("steps")) or NR),
        ("Processing", proc),
    ]
    return {"line": " · ".join(line), "details": [{"k": k, "v": v} for k, v in det]}


def enrich(rec: dict, src: dict, need: list, ctx: dict, solve: dict) -> None:
    """The owner's 2026-12-11 answers, plus what the app can bake from data it already has."""
    cap, eq = rec["capture"], rec["equipment"]
    mp = moon_pct(ctx["times"])
    if mp:
        cap["moon_illumination_pct"] = mp
        src["capture.moon_illumination_pct"] = "computed from the subs' DATE-OBS (median time each night)"
    b, bs = bortle_nights(ctx["times"])
    cap["location_bortle"], src["capture.location_bortle"] = b, bs
    eq["mount_mode"] = "Alt-az" if ctx["eq"] in (None, 0) else "Equatorial"
    src["equipment.mount_mode"] = ("EQMODE header 0" if ctx["eq"] == 0 else "EQMODE header 1" if ctx["eq"] == 1
                                   else "owner 2026-12-11") + " (owner: EQ mode never used, the obstruction pattern)"
    eq["accessories"], src["equipment.accessories"] = [], "owner 2026-12-11: no dew shield"
    rec["calibration"] = {"onboard": "Dark correction (thermal signal and bias) handled on board by the Seestar",
                          "asip_frames": 0 if rec["workflow"] == "raw" else None}
    src["calibration"] = "owner 2026-12-11; ASIP's stack scripts have no calibrate step"
    r = ((solve.get(rec["album_file"]) or {}).get("result") or {})
    if r.get("solved") and r.get("crval"):
        rec["ra_deg"], rec["dec_deg"] = round(r["crval"][0], 4), round(r["crval"][1], 4)
        src["ra_dec"] = "plate solve of this photo (data/astap_cache.json)"
    elif ctx.get("radec"):
        rec["ra_deg"], rec["dec_deg"] = ctx["radec"]
        src["ra_dec"] = "RA/DEC pointing header of the Seestar's stacked FITS"
    acq = [a for a in rec["acquisition"] if a.get("integration_s")]
    tot = sum(a["integration_s"] for a in acq)
    for a in acq:
        a["share_pct"] = int(round(100 * a["integration_s"] / tot)) if tot else None


def kind_of(name: str, depth: dict) -> str:
    stem = Path(name).stem
    if name.startswith("Enhanced_Stacked_"):
        return "seestar_enhanced"
    if name.startswith("Stacked_"):
        return "seestar_stack"
    if stem.endswith("_conditioned"):
        return "asip_render"
    if stem.endswith("_raw"):
        return "asip_before" if (depth.get("source") or "").startswith("master") else "raw_unproven"
    if re.match(r"^\d{8}-\d{6}-", name):
        return "seestar_app_export"
    src = (depth.get("source") or "").split(" (")[0]
    return {"stash copy": "stash_copy", "video length": "video", "mosaic coverage": "mosaic"}.get(src, "other")


KIND_NOTE = {
    "asip_render": "ASIP render from the raw FITS subs (photos/<name>_conditioned.jpg)",
    "asip_before": "unconditioned preview of the ASIP master (the 'before' half of the compare slider)",
    "raw_unproven": "a *_raw.jpg whose depth does not come from an ASIP master (may be the telescope's own photo)",
    "seestar_enhanced": "Seestar Enhanced_Stacked_*: the Seestar app's AI denoise",
    "seestar_stack": "Seestar Stacked_*: the telescope's own on-device stack",
    "seestar_stack_copy": "a copy of a Seestar Stacked_ JPG from the stash (on-device stack)",
    "seestar_app_export": "YYYYMMDD-HHMMSS-*.jpg exported by the Seestar app (EXIF Software 7.75)",
    "stash_copy": "<name>_<date>.jpg copied from the Seestar stash, no EXIF",
    "video": "lunar/planetary video frame",
    "mosaic": "mosaic",
    "other": "other",
}


def main(only: set | None = None, tid_hint: str | None = None) -> int:
    """only = album paths to (re)bake (Ship calls this for the photo it ships); None = every album photo + report."""
    import pipelines as P
    import pipeline_test as PT

    album = json.loads((ROOT / "data" / "photos.json").read_text(encoding="utf-8"))
    depth_all = json.loads((ROOT / "data" / "frame_depth.json").read_text(encoding="utf-8"))
    allp = json.loads((ROOT / "data" / "user_pipelines.json").read_text(encoding="utf-8"))
    sig = set(json.loads((ROOT / "data" / "signature_photos.json").read_text(encoding="utf-8")))
    crops = json.loads((ROOT / "data" / "crops.json").read_text(encoding="utf-8")) \
        if (ROOT / "data" / "crops.json").exists() else {}
    try:
        import publish
        site = publish.build_rename_map(ROOT / "data" / "photos.json")
    except Exception as e:                                     # noqa: BLE001
        print(f"  ! no site filename map ({e}); records keep the album name only")
        site = {}

    tid_of = {}
    for tid, t in P.TARGETS.items():
        for k in (tid, t.obj_name, getattr(t, "ship_stem", "") or ""):
            if k:
                tid_of.setdefault(norm(k), tid)
    nodes_of = {}                                              # version -> family -> the locked graph's nodes that are on
    for ver, lock in LOCKS.items():
        g2 = (allp.get(lock) or {}).get("graph") or {}
        byid2 = {n["id"]: n for n in g2.get("nodes") or []}
        nodes_of[ver] = {fam: [i.split("@")[0] for i in PT.branch_ids(g2, fam) if byid2.get(i, {}).get("status") != "off"]
                         for fam in ("galaxy", "nebula", "cluster")}

    entries = [(obj, e) for obj, L in (album.get("byObject") or {}).items() for e in L if e.get("path")]
    vd = verdicts()
    sm = (json.loads((ROOT / "data" / "stash_matches.json").read_text(encoding="utf-8")).get("matches") or {}) \
        if (ROOT / "data" / "stash_matches.json").exists() else {}

    def sstem(nm: str) -> str:
        """The Seestar stacked FITS a photo comes from: its own name, or the stash JPG it is a copy of."""
        if nm in sm and sm[nm]["stash"].startswith("Stacked_"):
            return Path(sm[nm]["stash"]).stem
        return Path(nm).stem.replace("Enhanced_", "", 1)
    solve = json.loads((ROOT / "data" / "astap_cache.json").read_text(encoding="utf-8")) \
        if (ROOT / "data" / "astap_cache.json").exists() else {}
    if only is not None:
        have = {e["path"] for _, e in entries}
        entries = [(o, e) for o, e in entries if e["path"] in only]
        for p_ in sorted(only - have):                         # shipped before the album index caught up
            t_ = P.TARGETS.get(tid_hint or "")
            if t_ and (ROOT / p_).exists():
                entries.append((t_.obj_name.replace(" ", ""), {"path": p_}))
    inv = (json.loads((ROOT / "data" / "inventory" / "album.json").read_text(encoding="utf-8")).get("photos") or {})

    def tid_for(obj: str, path: str):
        stem = Path(path).stem
        for k in (stem, re.sub(r"_raw$", "_conditioned", stem)):
            if (inv.get(k) or {}).get("target") in P.TARGETS:
                return inv[k]["target"]
        return tid_of.get(norm(obj))
    kinds = {e["path"]: kind_of(Path(e["path"]).name, depth_all.get(e["path"]) or {}) for _, e in entries}
    for _, e in entries:
        nm = Path(e["path"]).name
        if kinds[e["path"]] not in ("asip_render", "asip_before", "seestar_stack", "seestar_enhanced") and \
                nm in sm and sm[nm]["stash"].startswith("Stacked_"):
            kinds[e["path"]] = "seestar_stack_copy"

    # FITS headers: the staged subs of every ASIP target, and the Seestar's own stacked FITS.
    need_t = {tid_for(o, e["path"]) for o, e in entries if kinds[e["path"]] in ("asip_render", "asip_before")} - {None}
    sub_files = {tid: sorted(p for p in (ROOT / "siril" / tid / "subs").glob("*.fit*") if p.is_file())
                 for tid in need_t}
    stash = {}
    stash_root = ROOT / "seestar_stash"
    for p in stash_root.glob("**/Stacked_*.fit*"):
        stash.setdefault(p.stem, p)
    jobs = [p for L in sub_files.values() for p in L]
    jobs += [stash[sstem(Path(e["path"]).name)] for _, e in entries
             if kinds[e["path"]] in ("seestar_stack", "seestar_enhanced", "seestar_stack_copy")
             and sstem(Path(e["path"]).name) in stash]
    print(f"  reading {len(jobs)} FITS headers ...", flush=True)
    with ThreadPoolExecutor(8) as ex:
        heads = dict(zip(jobs, ex.map(header, jobs)))
    if only is None:
        away = find_away(heads)
        AWAY.write_text(json.dumps({"_about": "Trip nights (owner 2026-12-11: a few photos near Richmond, everything "
                                              "else suburban): UTC date -> Bortle class from the bundled atlas at that "
                                              "night's recorded site. Dates and classes only; no location is stored. "
                                              "Edit by hand if a night is wrong.", "nights": away},
                                   indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        _AWAY.clear(); _AWAY.update(away)

    records, needs, incons, confirm = [], collections.Counter(), [], collections.defaultdict(list)
    for obj, e in entries:
        path, name = e["path"], Path(e["path"]).name
        kind, depth = kinds[path], depth_all.get(path) or {}
        tid = tid_for(obj, path)
        t = P.TARGETS.get(tid) if tid else None
        f = ROOT / path
        made = dt.datetime.fromtimestamp(f.stat().st_mtime, tz=dt.timezone.utc) if f.exists() else None
        src, need, flags = {}, [], []
        ctx = {"times": [], "sites": [], "radec": None, "eq": None}
        rec = {"album_file": path, "site_file": site.get(path), "target_id": obj,
               "target_name": (t.obj_name if t else None), "kind": kind,
               "workflow": None, "capture": {"dates_utc": None, "location_bortle": None, "moon_illumination_pct": None},
               "equipment": {"telescope": None, "mount_mode": None, "accessories": None},
               "acquisition": [], "calibration": {"darks": None, "flats": None, "bias": None},
               "processing": {"pipeline": None, "pipeline_version": None, "steps": None}}
        src["kind"] = KIND_NOTE[kind]
        if t:
            src["target_name"] = f"pipelines.TARGETS[{tid!r}].obj_name"

        if kind in ("asip_render", "asip_before") and not tid:
            need.append("target id (no ASIP target matches this photo)")
            flags.append("ASIP-named file with no matching target in pipelines.TARGETS")
        if kind in ("asip_render", "asip_before") and tid:
            rec["workflow"] = "raw"
            src["workflow"] = "ASIP output file name"
            subs = [(p, heads.get(p) or {}) for p in sub_files.get(tid, [])]
            if made:
                subs = [(p, h) for p, h in subs
                        if h.get("DATE-OBS") and dt.datetime.fromisoformat(h["DATE-OBS"][:19]).replace(
                            tzinfo=dt.timezone.utc) <= made]
            by_f = collections.defaultdict(list)
            for p, h in subs:
                by_f[h.get("FILTER")].append(h)
            kept = depth.get("by_filter") or {}
            filters = list(kept) if kept else [k for k in by_f if k]
            for fl in filters:
                hs = by_f.get(fl, [])
                exps = sorted({h.get("EXPTIME") for h in hs if h.get("EXPTIME") is not None})
                gains = sorted({h.get("GAIN") for h in hs if h.get("GAIN") is not None})
                temps = [h.get("CCD-TEMP") for h in hs if h.get("CCD-TEMP") is not None]
                # owner 2026-09-15: credit what the master KEPT (header STACKCNT); the manifest only splits it by filter
                n = depth.get("subs") if len(filters) == 1 else (kept.get(fl) or {}).get("subs")
                exp = exps[0] if len(exps) == 1 else (depth.get("exposure_s") if not exps else None)
                if len(exps) > 1:
                    flags.append(f"{fl}: mixed sub exposures {exps} s in the staged subs")
                if len(gains) > 1:
                    flags.append(f"{fl}: mixed gain {gains} in the staged subs")
                if fl not in FILTER_NAME:
                    flags.append(f"unknown FILTER header value {fl!r}: ask what it is")
                rec["acquisition"].append({
                    "filter": FILTER_NAME.get(fl, fl), "subs": n, "sub_exposure_s": exp,
                    "integration_s": (n * exp) if (n and exp) else (depth.get("integration_s") if len(filters) == 1
                                                                     else round((kept.get(fl) or {}).get("hours", 0)
                                                                                * 3600) or None),
                    "gain": gains[0] if len(gains) == 1 else (gains or None),
                    "sensor_temp_c": [round(min(temps), 1), round(max(temps), 1)] if temps else None})
                src[f"acquisition[{fl}].subs"] = (f"frame_depth: {depth.get('source')}" if len(filters) == 1 else
                                                  "stack manifest by filter (data/frame_depth.json by_filter)")
                src[f"acquisition[{fl}].settings"] = (f"EXPTIME/GAIN/CCD-TEMP headers of {len(hs)} {fl} subs staged in "
                                                      f"siril/{tid}/subs, captured before this render")
            if len(kept) > 1 and depth.get("subs") and sum((v or {}).get("subs", 0) for v in kept.values()) != depth["subs"]:
                flags.append(f"master header holds {depth['subs']} subs but the stack manifest lists "
                             f"{sum((v or {}).get('subs', 0) for v in kept.values())} by filter")
            dates = sorted({h["DATE-OBS"][:10] for _, h in subs if h.get("DATE-OBS") and h.get("FILTER") in filters})
            rec["capture"]["dates_utc"] = dates or None
            src["capture.dates_utc"] = "DATE-OBS of the staged subs captured before this render (UTC dates)"
            used = [h for _, h in subs if h.get("FILTER") in filters]
            ctx["times"] = [h["DATE-OBS"] for h in used if h.get("DATE-OBS")]
            ctx["sites"] = [h["_site"] for h in used if h.get("_site")]
            ctx["eq"] = next((h.get("EQMODE") for h in used if h.get("EQMODE") is not None), None)
            creators = {h.get("CREATOR") for _, h in subs if h.get("CREATOR")}
            wide = {h.get("WIDECAM") for _, h in subs if h.get("WIDECAM") is not None}
            if len(creators) == 1:
                rec["equipment"]["telescope"] = creators.pop() + (" (wide-angle camera)" if wide == {1} else "")
                src["equipment.telescope"] = "CREATOR header (+ WIDECAM)"
            eq = sorted({h.get("EQMODE") for _, h in subs if h.get("EQMODE") is not None})
            if eq:
                src["equipment.mount_mode"] = f"EQMODE header = {eq} on the staged subs (meaning to confirm)"
            ssf = ROOT / "siril" / tid / "stack_auto.ssf"
            if ssf.exists() and not re.search(r"^\s*calibrate", ssf.read_text(encoding="utf-8", errors="replace"),
                                              re.M):
                rec["calibration"] = {"darks": 0, "flats": 0, "bias": 0}
                src["calibration"] = (f"siril/{tid}/stack_auto.ssf has no calibrate step (ASIP applies no "
                                      f"calibration frames; the Seestar calibrates on board)")
            rec["processing"]["pipeline"] = "ASIP"
            if made:
                stamp = stamped_version(ROOT / "photos" / name) if kind != "asip_before" else None
                v = stamp or ("2.0.0" if made.date() >= V2_FROM else "1.0.0")
                rec["processing"]["pipeline_version"] = v
                src["processing.pipeline_version"] = "the version stamped into the photo" if stamp else (
                    f"render file written {made.date()}; 2.0.0 = renders from {V2_FROM} (published 2026-12-05 as ASIP 2.0.0)")
                confirm[f"version {v}"].append(name)
            fam = t.preset if t else None
            if kind == "asip_before":
                rec["processing"]["steps"] = [
                    {"tool": "Siril", "step": "Star registration", "ai": False},
                    {"tool": "Siril + ASIP", "step": "Integration", "ai": False},
                    {"tool": "ASIP", "step": "Automatic preview stretch (unconditioned 'before' image)", "ai": False}]
                src["processing.steps"] = "stack_preview.ship_stack_preview (tools/fix_pairs.py)"
            elif (nodes_of.get(rec["processing"]["pipeline_version"]) or {}).get(fam):
                steps = []
                for nid in nodes_of[rec["processing"]["pipeline_version"]][fam]:
                    if nid in SKIP_NODES or (nid in MIXED_ONLY and len(filters) < 2):
                        continue
                    if nid == "dual_band" and "LP" not in filters:
                        continue
                    for tool, step, ai in NODE_STEPS.get(nid, [("ASIP", nid, False)]):
                        steps.append({"tool": tool, "step": step, "ai": ai})
                if (crops.get(f"{tid}full_protected.jpg") or {}).get("crop"):
                    steps.append({"tool": "ASIP", "step": "Crop at the telescope's native aspect", "ai": False})
                if tid in sig:
                    steps.append({"tool": "ASIP (publish)", "step": "Owner's signature added", "ai": False})
                rec["processing"]["steps"] = steps
                src["processing.steps"] = (f"ASIP {rec['processing']['pipeline_version']} locked graph, {fam} branch (data/user_pipelines.json); "
                                           f"dual-band only with LP subs; crop from data/crops.json, signature from "
                                           f"data/signature_photos.json")
            else:
                need.append("processing.steps")
        elif kind in ("seestar_stack", "seestar_enhanced", "seestar_stack_copy"):
            sp = stash.get(sstem(name))
            if kind == "seestar_stack_copy":
                src["kind"] += f" ({sm[name]['how']} of {sm[name]['stash']}, data/stash_matches.json)"
            h = heads.get(sp) or {} if sp else {}
            if kind == "seestar_enhanced":
                rec["workflow"] = "seestar_app"
                src["workflow"] = "Enhanced_Stacked_ file name (the Seestar app's AI denoise; owner 2026-12-11)"
            else:
                rec["workflow"] = "seestar_device"
                src["workflow"] = ("owner 2026-12-11: a Stacked_ photo is what the Seestar finishes with in the live "
                                   "view; AI enhancing takes a further 30 s to a minute")
            if h:
                n, exp, fl = h.get("STACKCNT"), h.get("EXPTIME"), h.get("FILTER")
                rec["acquisition"].append({"filter": FILTER_NAME.get(fl, fl), "subs": n, "sub_exposure_s": exp,
                                           "integration_s": (n * exp) if (n and exp) else None,
                                           "gain": h.get("GAIN"), "sensor_temp_c": h.get("CCD-TEMP")})
                src["acquisition"] = f"Seestar stacked FITS {sp.name}: STACKCNT, EXPTIME, FILTER, GAIN, CCD-TEMP"
                if h.get("TOTALEXP") and n and exp and abs(h["TOTALEXP"] - n * exp) > 0.5:
                    flags.append(f"TOTALEXP {h['TOTALEXP']} s != STACKCNT x EXPTIME {n * exp} s")
                if depth.get("integration_s") and n and exp and abs(depth["integration_s"] - n * exp) > 0.5:
                    flags.append(f"site depth {depth['integration_s']} s != stacked FITS {n * exp} s")
                rec["capture"]["dates_utc"] = [h["DATE-OBS"][:10]] if h.get("DATE-OBS") else None
                src["capture.dates_utc"] = "DATE-OBS of the Seestar's stacked FITS (UTC; start of the stack)"
                ctx["times"] = [h["DATE-OBS"]] if h.get("DATE-OBS") else []
                ctx["sites"] = [h["_site"]] if h.get("_site") else []
                ctx["eq"] = h.get("EQMODE")
                if h.get("RA") is not None and h.get("DEC") is not None:
                    ctx["radec"] = (round(float(h["RA"]), 4), round(float(h["DEC"]), 4))
                if h.get("CREATOR"):
                    rec["equipment"]["telescope"] = h["CREATOR"] + (" (wide-angle camera)" if h.get("WIDECAM") == 1
                                                                    else "")
                    src["equipment.telescope"] = "CREATOR header (+ WIDECAM)"
                if h.get("EQMODE") is not None:
                    src["equipment.mount_mode"] = f"EQMODE header = {h['EQMODE']} (meaning to confirm)"
                if fl and fl not in FILTER_NAME:
                    flags.append(f"unknown FILTER header value {fl!r}: ask what it is")
            else:
                need.append("acquisition (no Seestar stacked FITS found in seestar_stash)")
            rec["processing"]["pipeline"] = "Seestar on-device stack" + (" + Seestar app AI denoise"
                                                                         if kind == "seestar_enhanced" else "")
            rec["processing"]["steps"] = [{"tool": "ZWO Seestar S30 Pro (on device)",
                                           "step": "Calibration + registration + stacking (live view)", "ai": False}]
            if kind == "seestar_enhanced":
                rec["processing"]["steps"].append({"tool": "Seestar app", "step": "AI denoise", "ai": True})
            src["processing.steps"] = "file name prefix (Stacked_ / Enhanced_Stacked_); on-device stack not AI (owner 2026-12-11)"
        else:
            need.append("workflow")
            if depth:
                rec["acquisition"].append({"filter": None, "subs": depth.get("subs"),
                                           "sub_exposure_s": depth.get("exposure_s"),
                                           "integration_s": depth.get("integration_s"), "gain": None,
                                           "sensor_temp_c": None})
                src["acquisition"] = f"data/frame_depth.json ({depth.get('source')})"
                need.append("acquisition.filter / gain / sensor_temp_c")
            m = re.search(r"(\d{4})-?(\d{2})-?(\d{2})", name)
            if m:
                rec["capture"]["dates_utc"] = [f"{m.group(1)}-{m.group(2)}-{m.group(3)}"]
                src["capture.dates_utc"] = "date in the file name (the local night; may be a day off UTC)"
                ctx["times"] = [f"{rec['capture']['dates_utc'][0]}T04:00:00"]
            ex = e.get("exif") or {}
            if ex.get("make") or ex.get("model"):
                rec["equipment"]["telescope"] = " ".join(x for x in (ex.get("make"), ex.get("model")) if x)
                src["equipment.telescope"] = "EXIF Make/Model"
            need.append("processing")

        if name in vd and vd[name] is None and kind not in ("asip_render", "asip_before", "seestar_enhanced"):
            rec["processing"]["pipeline"] = "Seestar stack, edited the night it was shot (AI use unknown)"
            rec["processing"]["steps"] = [{"tool": "ZWO Seestar S30 Pro", "step": "On-device stack", "ai": False},
                                          {"tool": "unknown", "step": "Crop + smoothing the same night", "ai": None}]
            src["processing"] = "owner 2026-12-11: may or may not be AI; it matches the Seestar's own stack of that night"
            need = [x for x in need if not x.startswith(("workflow", "processing"))] + ["processing.steps[1].ai"]
        elif name in vd and kind not in ("asip_render", "asip_before", "seestar_enhanced"):
            ai = vd[name]
            rec["workflow"] = "seestar_app" if ai else "seestar_device"
            src["workflow"] = "owner's sort by eye (shipping_review/metadata_review -> data/seestar_ai_verdicts.json)"
            rec["processing"]["pipeline"] = "Seestar" + (" + Seestar app AI denoise" if ai else
                                                         " on-device processing (no AI)")
            rec["processing"]["steps"] = [{"tool": "ZWO Seestar S30 Pro", "step": "On-device capture and processing",
                                           "ai": False}] + (
                [{"tool": "Seestar app", "step": "AI denoise", "ai": True}] if ai else [])
            need = [x for x in need if not x.startswith(("workflow", "processing"))]
        enrich(rec, src, need, ctx, solve)
        rec["card"] = card(rec)
        if rec["capture"]["dates_utc"] is None:
            need.append("capture.dates_utc")
        if not rec["equipment"]["telescope"]:                 # no header or EXIF: the owner's only telescope
            rec["equipment"]["telescope"] = "ZWO Seestar S30 Pro"
            src["equipment.telescope"] = "no header or EXIF on this file; the owner's only telescope"
        if rec["processing"]["pipeline_version"] is None and rec["processing"]["pipeline"] == "ASIP":
            need.append("processing.pipeline_version")
        rec["sources"], rec["needs_nathan"] = src, need
        if flags:
            rec["inconsistencies"] = flags
            incons += [(name, x) for x in flags]
        for x in need:
            needs[x] += 1
        records.append(rec)

    if only is not None:
        old = json.loads(OUT.read_text(encoding="utf-8")).get("records", []) if OUT.exists() else []
        new = {r["album_file"]: r for r in records}
        records = [new.pop(r["album_file"], r) for r in old] + list(new.values())
    OUT.write_text(json.dumps({"_about": "Per-image acquisition + processing records for the site cards (owner "
                                         "2026-12-11 image-metadata guide). Generated by tools/image_metadata.py from "
                                         "headers, counts and logs only; null = not provable, see needs_nathan. "
                                         "NOT on the site until the owner reviews it.",
                               "generated": dt.datetime.now().isoformat(timespec="seconds"),
                               "records": records}, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    if only is not None:
        print(f"  baked {len(only)} photo record(s) into {OUT.relative_to(ROOT)}")
        return 0
    kinds_c = collections.Counter(r["kind"] for r in records)
    ai_c = collections.Counter(s["tool"] for r in records for s in (r["processing"]["steps"] or []) if s["ai"])
    L = ["# Image metadata records: report", "",
         f"Generated {dt.date.today()} by `python tools/image_metadata.py` -> `data/image_metadata.json` "
         f"({len(records)} records, one per album photo the site publishes). Nothing is on the site yet: the cards "
         f"wait for the owner's review (guide rule 3).", "",
         "## Records by kind", "", "| Kind | Photos | Workflow |", "|---|---|---|"]
    for k, n in kinds_c.most_common():
        wf = {r["workflow"] for r in records if r["kind"] == k}
        L.append(f"| {KIND_NOTE[k]} | {n} | {', '.join(sorted(str(w) for w in wf))} |")
    L += ["", "## Needs Nathan (fields left null)", "", "| Field | Photos |", "|---|---|"]
    L += [f"| {k} | {n} |" for k, n in needs.most_common()]
    L += ["", "## Please confirm (derived, not stated in a file)", ""]
    for k, v in sorted(confirm.items()):
        L.append(f"- **{k}**: {len(v)} photos (from the render file's date), e.g. {', '.join(v[:3])}")
    L += ["- **Seestar Stacked_ photos and the older photos**: no file says whether the Seestar or its app used AI "
          "on them. They are in shipping_review/metadata_review/ for the owner to sort by eye.", "",
          "## Card preview (one line under the photo; the rest in the side dropdown)", ""]
    for k in ("asip_render", "seestar_stack", "seestar_enhanced", "stash_copy"):
        r = next((x for x in records if x["kind"] == k and x.get("card")), None)
        if r:
            L += [f"**{Path(r['album_file']).name}**", "", f"> {r['card']['line']}", ""]
            L += [f"- {d['k']}: {d['v']}" for d in r["card"]["details"]] + [""]
    L += [f"## AI steps in the records (shown on the Image Pipeline page, not on each photo)", ""]
    L += [f"- {k}: {n} photo steps" for k, n in ai_c.most_common()]
    L += ["", f"## Inconsistencies ({len(incons)})", ""]
    L += [f"- {n}: {x}" for n, x in incons[:200]]
    if len(incons) > 200:
        L.append(f"- ... and {len(incons) - 200} more in data/image_metadata.json")
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"  {len(records)} records -> {OUT.relative_to(ROOT)}; report -> {REPORT.relative_to(ROOT)}")
    print("  kinds:", dict(kinds_c))
    print("  needs:", dict(needs.most_common(8)))
    print(f"  inconsistencies: {len(incons)}")
    return 0


def bake(paths, tid: str | None = None) -> None:
    """Ship's hook (owner 2026-12-11: the app bakes each image's identity when ASIP conditions it). Never fatal."""
    try:
        main({str(p).replace("\\", "/") for p in paths}, tid)
    except Exception as e:                                     # noqa: BLE001 -- bookkeeping never breaks a ship
        print(f"  ! image record not baked ({type(e).__name__}: {e}); run python tools/image_metadata.py")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="album paths (photos/<file>) to re-bake; default = all + the report")
    ap.add_argument("--tid", help="target id, for a photo the album index has not picked up yet")
    a = ap.parse_args()
    sys.exit(main(set(a.only) if a.only else None, a.tid))
