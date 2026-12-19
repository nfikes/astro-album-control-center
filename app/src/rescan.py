#!/usr/bin/env python3
"""
Scan photos/ and rebuild data/photos.json.

Naming convention:
    <OBJECT_ID>_<anything>.<ext>

Examples:
    M31_2026-06-11.jpg          -> M31, date 2026-06-11
    NGC2170_first-light.png     -> NGC 2170
    Jupiter_opposition.jpg      -> Jupiter
    Moon_full_2026-01-15.jpg    -> Moon, sub-gallery "full"
    Moon_blood_2025-09-07.jpg   -> Moon, sub-gallery "blood"

Recognised image extensions: .jpg .jpeg .png .tif .tiff .heic .webp .gif .fits .fit
The script extracts ISO-ish dates (YYYY-MM-DD) from the filename when present.
"""

from __future__ import annotations
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import os as _os_aw
import sys as _sys_aw
if _os_aw.path.join(str(ROOT), "tools") not in _sys_aw.path:
    _sys_aw.path.append(_os_aw.path.join(str(ROOT), "tools"))
from jsonfile import atomic_write_text  # noqa: E402 -- one crash-safe writer for data files (watertight 12-18)
PHOTOS_DIR = ROOT / "photos"
CATALOG_PATH = ROOT / "data" / "catalog.json"
OUT_PATH = ROOT / "data" / "photos.json"
# photos.json is gitignored (it carries per-machine EXIF and paths). This one
# is not: it is the committed record of what the album is supposed to contain.
INVENTORY_PATH = ROOT / "data" / "album_inventory.json"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".heic", ".webp", ".gif", ".fits", ".fit"}
# Subfolders under photos/ that hold derived artifacts the server itself
# writes — re-indexing them would duplicate every original under its
# enhanced cousin, and the cousin would appear in the slideshow as a
# second "raw" photo with whatever processing the server applied. The
# Siril cache is the canonical example.
SKIP_SUBFOLDERS = {"auto_enhanced", "Legacy Conditioned Photos", "Screenshots",
                   # photos/Showcase/ holds the integration-ladder rungs
                   # (M 31 at 1/10/30/60/120 min, NGC 6960 at 1/10/30).
                   # build_showcase.py indexes them through
                   # data/showcase.json alone and publish.py ships them to
                   # photos/showcase/ — they are a viewing MODE, not album
                   # entries. Scanned, they register as ordinary photos and
                   # sort ahead of everything else on the target's card, so
                   # M 31 opened on a 60-minute rung — a deliberately flat
                   # single-curve render — and pushed the conditioned image
                   # to sixth place.
                   # photos/.sync/ holds the PWA's manifests and its 400 px
                   # thumbnails, one per photo, named "<original>.thumb.jpg".
                   # Those names still satisfy the object regexes, so
                   # scanning them adds a second tiny entry for nearly every
                   # photo — measured 88, taking photos.json from 108 entries
                   # to 196 and putting 3-12 KB thumbnails in the gallery
                   # beside the real images.
                   ".sync", "Showcase"}
# Match either YYYY-MM-DD or YYYY_MM_DD anywhere in the stem
DATE_RE = re.compile(r"(\d{4})[-_](\d{2})[-_](\d{2})")
# Seestar S30 / ZWO ASIAIR style: ..._YYYYMMDD-HHMMSS at the tail
COMPACT_DATE_RE = re.compile(r"(\d{4})(\d{2})(\d{2})-\d{6}")
# Seestar S30 stacked output:
#   plain:   Stacked_<n>_<TargetName>_<exposure>_<filter>_<timestamp>
#   mosaic:  Stacked_<n>_mosaic_<TargetName>_<exposure>_<filter>_<timestamp>
# Target may contain an internal space (Seestar exports "M 13" / "M 51" /
# "IC 1318A") — we accept that and squish the space out before looking the
# id up. The optional `mosaic_` infix names Seestar's tiled-mosaic export.
SEESTAR_RE = re.compile(
    r"^Stacked_(\d+)_(?:mosaic_)?([A-Za-z0-9 ]+?)_\d",
    re.IGNORECASE,
)
# Trailing single-letter sub-designations on NGC/IC ids — "IC 1318A" /
# "NGC 7822B" — usually denote a sub-component of the parent object. The
# parent is in the OpenNGC dump; the sub isn't. If the full id misses,
# we fall back to the parent and tag the sub-component in the metadata.
NGC_SUB_RE = re.compile(r"^((?:NGC|IC)[\s]?\d+)([A-H])$", re.IGNORECASE)
# Seestar's Constellation-mode wide-field exports look like:
#   YYYYMMDD-HHMMSS-Constellation-<Name with hyphens>.jpg
# e.g. "20260621-220422-Constellation-Ursa-Major.jpg" → constellation "Ursa Major".
# We capture the trailing name (hyphens converted to spaces) and match it
# against a catalog alias to recover the IAU code (UMa, Ori, etc.).
SEESTAR_CONST_RE = re.compile(
    r"^\d{8}-\d{6}-Constellation-([A-Za-z][A-Za-z-]*)$", re.IGNORECASE
)

# macOS Spotlight metadata keys we care about — every common EXIF field has one
MDLS_KEYS = [
    "kMDItemAcquisitionMake",
    "kMDItemAcquisitionModel",
    "kMDItemLatitude",
    "kMDItemLongitude",
    "kMDItemAltitude",
    "kMDItemContentCreationDate",
    "kMDItemISOSpeed",
    "kMDItemExposureTimeSeconds",
    "kMDItemFNumber",
    "kMDItemFocalLength",
    "kMDItemFocalLength35mm",
    "kMDItemMaxAperture",
    "kMDItemExposureMode",
    "kMDItemExposureProgram",
    "kMDItemMeteringMode",
    "kMDItemWhiteBalance",
    "kMDItemFlashOnOff",
    "kMDItemOrientation",
    "kMDItemPixelHeight",
    "kMDItemPixelWidth",
]

# Friendly aliases for the photo entry
EXIF_RENAME = {
    "kMDItemAcquisitionMake":     "make",
    "kMDItemAcquisitionModel":    "model",
    "kMDItemLatitude":            "lat",
    "kMDItemLongitude":           "lon",
    "kMDItemAltitude":            "alt_m",
    "kMDItemContentCreationDate": "captured_at",
    "kMDItemISOSpeed":            "iso",
    "kMDItemExposureTimeSeconds": "exposure_s",
    "kMDItemFNumber":             "f_number",
    "kMDItemFocalLength":         "focal_mm",
    "kMDItemFocalLength35mm":     "focal_35mm",
    "kMDItemMaxAperture":         "max_aperture",
    "kMDItemExposureMode":        "exposure_mode",
    "kMDItemExposureProgram":     "exposure_program",
    "kMDItemMeteringMode":        "metering_mode",
    "kMDItemWhiteBalance":        "white_balance",
    "kMDItemFlashOnOff":          "flash",
    "kMDItemOrientation":         "orientation",
    "kMDItemPixelHeight":         "px_h",
    "kMDItemPixelWidth":          "px_w",
}

NUMERIC_FIELDS = {"lat","lon","alt_m","iso","exposure_s","f_number","focal_mm","focal_35mm","max_aperture","exposure_mode","exposure_program","metering_mode","white_balance","flash","orientation","px_h","px_w"}


def extract_exif(path: Path) -> dict | None:
    """Pull EXIF/IPTC metadata via macOS `mdls`. Returns dict or None.

    Spotlight indexes new files asynchronously; freshly dropped files may
    return null until indexing completes. Re-run rescan after a moment if so.
    """
    if sys.platform != "darwin":
        return None
    try:
        proc = subprocess.run(
            ["mdls", *sum([["-name", k] for k in MDLS_KEYS], []), str(path)],
            capture_output=True, text=True, timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0:
        return None
    raw: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        if "=" not in line:
            continue
        k, _, v = line.partition("=")
        k = k.strip()
        v = v.strip()
        if v == "(null)" or not v:
            continue
        # Strings come quoted; numbers / dates don't
        if v.startswith('"') and v.endswith('"'):
            v = v[1:-1]
        raw[k] = v
    result: dict = {}
    for src, dst in EXIF_RENAME.items():
        if src not in raw:
            continue
        v = raw[src]
        if dst in NUMERIC_FIELDS:
            try:
                result[dst] = float(v) if "." in v else int(v)
            except ValueError:
                pass
        else:
            result[dst] = v
    return result or None


OPENNGC_PATH = ROOT / "data" / "openngc.json"

def load_catalog_ids() -> tuple[dict[str, dict], set[str]]:
    """Return ({id_or_alias_lower: object}, moon_subgalleries_lower_set).

    Loads BOTH the hand-curated catalog.json and the OpenNGC dump so a photo
    named after an OpenNGC-only id (e.g. "Stacked_60_NGC 5965_…") classifies
    correctly. Without this, the client side merge in app.js means rescan
    silently leaves those photos as "unmatched".
    """
    with CATALOG_PATH.open(encoding="utf-8") as f:
        cat = json.load(f)
    by_key: dict[str, dict] = {}
    moon_subs: set[str] = set()
    for obj in cat["objects"]:
        by_key[obj["id"].lower()] = obj
        for alias in obj.get("aliases", []):
            by_key[alias.lower()] = obj
        for sub in obj.get("subgalleries", []) or []:
            moon_subs.add(sub["id"].lower())
    # OpenNGC layer — only register ids that AREN'T already curated, so the
    # curated entry wins on duplicates (it has aliases the OpenNGC doesn't).
    if OPENNGC_PATH.exists():
        try:
            with OPENNGC_PATH.open(encoding="utf-8") as f:
                ngc = json.load(f)
            for obj in ngc.get("objects", []):
                k = obj["id"].lower()
                if k not in by_key:
                    by_key[k] = obj
            # its other names last, and only where nothing owns them: IC 1712 is NGC 584, and that photo was confirmed and
            # shipped yet stayed "unmatched", so neither the album nor the site ever showed it (2026-12-14)
            for obj in ngc.get("objects", []):
                for alias in obj.get("aliases") or []:
                    by_key.setdefault(alias.lower(), obj)
        except Exception as e:
            print(f"warn: couldn't load {OPENNGC_PATH.name}: {e}", file=sys.stderr)
    return by_key, moon_subs


def split_stem(stem: str) -> tuple[str, str | None, str | None]:
    """
    Split a filename stem into (prefix_before_date, iso_date, device_after_date).
    If no date is found, treat the trailing alphabetic token (if any) as device.

    Recognises three date forms:
      * YYYY-MM-DD or YYYY_MM_DD anywhere in the stem (curated naming)
      * YYYYMMDD-HHMMSS at the tail (Seestar S30 stacked output)
    """
    m = DATE_RE.search(stem)
    if m:
        iso = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
        before = stem[: m.start()].rstrip("_-")
        after = stem[m.end():].lstrip("_-")
        device = after.split("_")[0] if after else None
        return before, iso, (device or None)
    m = COMPACT_DATE_RE.search(stem)
    if m:
        iso = f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
        before = stem[: m.start()].rstrip("_-")
        return before, iso, "Seestar"
    # No date — if the last token is alphabetic, call it the device
    parts = stem.split("_")
    if len(parts) >= 2 and parts[-1] and not parts[-1].isdigit() and parts[-1].lower() not in {""}:
        # Heuristic: only if it looks like a device name (letters, mixed case OK)
        if any(c.isalpha() for c in parts[-1]):
            return "_".join(parts[:-1]), None, parts[-1]
    return stem, None, None


def classify(
    filename: str, by_key: dict[str, dict], moon_subs: set[str]
) -> tuple[str | None, list[str], str | None, str | None]:
    """Return (object_id, tags, date_str, device). Unknown id -> (None, [], date, device)."""
    stem = Path(filename).stem
    # Special-case Seestar's Constellation-mode export. These files have NO
    # catalog prefix — they're named entirely after the constellation, e.g.
    # "20260621-220422-Constellation-Ursa-Major.jpg". We pull the trailing
    # name, normalise hyphens to spaces, and look it up by alias.
    cm = SEESTAR_CONST_RE.match(stem)
    if cm:
        name = cm.group(1).replace("-", " ").strip()
        obj = (by_key.get(name.lower())
               or by_key.get(name.replace(" ", "").lower())
               or by_key.get(name.replace(" ", "-").lower()))
        # Derive ISO date from the leading YYYYMMDD
        date = f"{stem[:4]}-{stem[4:6]}-{stem[6:8]}"
        if obj is not None:
            return obj["id"], [], date, "Seestar"
    prefix, date, device = split_stem(stem)
    parts = prefix.split("_")
    if not parts or not parts[0]:
        return None, [], date, device
    raw_id = parts[0]
    obj = by_key.get(raw_id.lower())
    # Whitespace-tolerant fallback: a curated id like "M13" matches a file
    # named "M 13_..." (Seestar export style). Same rule as the catalog
    # search UI: compare both raw and space-stripped forms.
    if obj is None:
        obj = by_key.get(raw_id.replace(" ", "").lower())
    if obj is None and len(parts) >= 2:
        # Try first-two-tokens (e.g. "Caldwell_14")
        obj = by_key.get(f"{parts[0]}{parts[1]}".lower())
        if obj is not None:
            parts = [parts[0] + parts[1]] + parts[2:]
    if obj is None:
        # Seestar S30 fallback: "Stacked_<n>_<TARGET>_..." — use the target
        # token. Also recognises the mosaic variant "Stacked_<n>_mosaic_<TARGET>_…".
        # Seestar-Enhanced files add an "Enhanced_" prefix on top of the
        # normal Stacked_<n>_<TARGET>_... format; strip it before the
        # regex so the target still resolves.
        seestar_stem = re.sub(r"^Enhanced_", "", stem, flags=re.IGNORECASE)
        m = SEESTAR_RE.match(seestar_stem)
        if m:
            target = m.group(2).strip()
            # Catalog ids are space-free ("M13"); Seestar exports may include
            # a space ("M 13"). Squish before lookup so both forms match.
            target_squished = target.replace(" ", "")
            obj = by_key.get(target.lower()) or by_key.get(target_squished.lower())
            # Sub-component fallback — "IC 1318A" is the western lobe of the
            # Gamma Cygni complex; the OpenNGC dump only carries the parent
            # "IC 1318". Strip the trailing letter and try again so the
            # photo files under the parent catalog entry. The sub-letter
            # is preserved in the photo's tags so the UI can render it.
            if obj is None:
                sub_m = NGC_SUB_RE.match(target_squished)
                if sub_m:
                    parent = sub_m.group(1).replace(" ", "")
                    obj = by_key.get(parent.lower())
            if obj is not None:
                device = device or "Seestar"
            # Tag the mosaic variant so the UI can label it.
            if obj is not None and re.match(r"^Stacked_\d+_mosaic_", stem, re.IGNORECASE):
                # Hook for downstream — caller appends to tags below. We
                # expose the marker via a sentinel value on `parts` so the
                # tag-population block at the bottom picks it up.
                parts = parts + ["__mosaic__"]
    if obj is None:
        return None, [], date, device
    rest = parts[1:]
    tags: list[str] = []
    # Sub-gallery phase tags — any object with subgalleries gets its own
    # phase detection. Used to be gated on obj["id"] == "Moon" but that
    # meant new objects with subgalleries (e.g. Sun's whitelight / halpha /
    # eclipse-partial) got zero tag detection and fell into the frontend's
    # "Untagged" bucket. Now checks each token against THIS object's own
    # subgallery ids, not the global cross-object set.
    own_subs = {sub["id"].lower() for sub in obj.get("subgalleries", []) or []}
    if own_subs:
        for tok in rest:
            tok_l = tok.lower()
            if tok_l in own_subs:
                tags.append(tok_l)
    # Mosaic sentinel set by the Seestar fallback above — surface it as a
    # tag so the slideshow can render a "MOSAIC" badge on these frames.
    if "__mosaic__" in rest:
        tags.append("mosaic")
    # NGC/IC sub-component preserved as a tag — used by the slideshow to
    # render "IC 1318A (Gamma Cygni western lobe)" instead of just the
    # parent name. The Seestar fallback reaches the parent by stripping
    # the trailing letter; we re-derive the letter here from the file
    # stem so the tag survives.
    sub_m = re.search(r"_((?:NGC|IC)[\s]?\d+[A-H])_", "_" + Path(filename).stem + "_", re.IGNORECASE)
    if sub_m:
        sub_id = sub_m.group(1).replace(" ", "").upper()
        if sub_id.lower() != obj["id"].lower():
            tags.append(f"sub:{sub_id}")
    # Seestar-Enhanced files (S30's built-in enhancement) count as
    # conditioned — same golden outline + (i) info affordance in the
    # gallery, no compare slider (there is no matching raw sibling).
    if Path(filename).stem.lower().startswith("enhanced_"):
        device = "conditioned"
    return obj["id"], tags, date, device


def main() -> int:
    if not CATALOG_PATH.exists():
        print(f"error: missing {CATALOG_PATH}", file=sys.stderr)
        return 1
    by_key, moon_subs = load_catalog_ids()

    # EXIF extraction only works on macOS (Spotlight mdls); elsewhere — and
    # while Spotlight hasn't indexed a fresh file yet — fall back to whatever
    # the previous photos.json had for the same path so metadata survives
    # rescans on Windows/Linux.
    prev_exif: dict[str, dict] = {}
    if OUT_PATH.exists():
        try:
            prev = json.loads(OUT_PATH.read_text(encoding="utf-8"))
            for items in prev.get("byObject", {}).values():
                for it in items:
                    if "exif" in it:
                        prev_exif[it["path"]] = it["exif"]
        except (OSError, json.JSONDecodeError):
            pass

    PHOTOS_DIR.mkdir(exist_ok=True)
    by_object: dict[str, list[dict]] = {}
    unmatched: list[str] = []
    total = 0

    for path in sorted(PHOTOS_DIR.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in IMAGE_EXTS:
            continue
        if path.name.startswith("."):
            continue
        # Skip server-managed subfolders so the Siril enhanced cache and
        # any legacy hand-conditioned set don't reappear as duplicate
        # "raw" entries in the slideshow.
        try:
            rel = path.relative_to(PHOTOS_DIR)
            if rel.parts and rel.parts[0] in SKIP_SUBFOLDERS:
                continue
        except ValueError:
            pass
        total += 1
        obj_id, tags, date, device = classify(path.name, by_key, moon_subs)
        if obj_id is None:
            unmatched.append(path.name)
            continue
        rel = path.relative_to(ROOT).as_posix()
        entry = {
            "path": rel,
            "filename": path.name,
            "tags": tags,
            "date": date,
        }
        if device:
            entry["device"] = device
        # Distinguish the two "conditioned" origins so the gallery (i)
        # popup can say the right thing. Enhanced_Stacked_* files come
        # out of the Seestar S30 app's built-in AI enhance step; the
        # ones named "<target>_<date>_conditioned.<ext>" come out of my
        # local Python pipeline. Both share the golden "CONDITIONED"
        # ribbon but the info copy is different.
        stem_l = path.stem.lower()
        if device == "conditioned":
            if stem_l.startswith("enhanced_"):
                entry["conditionedBy"] = "seestar"
            elif stem_l.endswith("_conditioned"):
                entry["conditionedBy"] = "custom"
        exif = extract_exif(path) or prev_exif.get(rel)
        if exif:
            entry["exif"] = exif
            # Prefer EXIF date if filename didn't have one
            if not entry["date"] and "captured_at" in exif:
                # "2026-05-30 01:00:13 +0000" → "2026-05-30"
                entry["date"] = str(exif["captured_at"]).split(" ")[0]
        by_object.setdefault(obj_id, []).append(entry)

    # Sort each list by date desc (None last) then by filename
    for items in by_object.values():
        items.sort(key=lambda p: (p["date"] is None, p["date"] or "", p["filename"]), reverse=False)
        items.reverse()

    out = {
        "byObject": by_object,
        "unmatched": unmatched,
        "total": total,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(OUT_PATH, json.dumps(out, indent=2))

    # ── Album inventory (TRACKED in git, unlike photos.json) ──────────
    # photos/*.jpg and data/photos.json are both gitignored: each machine
    # keeps its own photos, which is right for 30 GB of JPEG but means the
    # album's CONTENTS are not under version control. That is how NGC 7023's
    # conditioned render disappeared — it left one machine's photos/ folder
    # and there was no record anywhere that it should exist.
    #
    # This file is the record: names and sizes only, a few KB, committed. It
    # cannot restore a lost image, but it makes the loss loud instead of
    # silent, and publish.py refuses to deploy a build that is missing
    # anything listed here.
    # UNION SEMANTICS. A rescan on a machine whose photos/ folder is incomplete
    # (the Mac holds only a subset pulled from git — thumbnails and ledgers —
    # not the JPEGs deposited on the Windows box) must NOT delete the entries it
    # cannot see locally. Overwriting from the local scan alone once gutted this
    # shared record from 121 objects to 68 and the app began re-recommending
    # already-shot targets. So by default we UNION the fresh local scan with the
    # previously committed inventory:
    #   • files found locally               → recorded with their fresh size
    #   • entries recorded before but absent → preserved with last-known bytes
    # Pass --prune to reconcile real deletions from the local scan instead — run
    # that ONLY on a machine that holds the complete album.
    prune = "--prune" in sys.argv[1:]

    # Fresh local scan → {obj: {filename: bytes|None}}. Statted in a plain loop
    # so a photo that vanishes between the scan and here is recorded as
    # bytes=None instead of crashing the rescan.
    local_inv: dict[str, dict] = {}
    for obj, items in by_object.items():
        for p in items:
            fp = PHOTOS_DIR / p["filename"]
            try:
                size = fp.stat().st_size
            except OSError:
                size = None
            local_inv.setdefault(obj, {})[p["filename"]] = size

    # Seed with the committed ledger (skipped under --prune), then overlay the
    # local scan so locally-present files win with fresh sizes.
    merged_inv: dict[str, dict] = {}
    if not prune and INVENTORY_PATH.exists():
        try:
            prev = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
            for obj, rows in prev.get("byObject", {}).items():
                for r in rows:
                    fn = r.get("filename")
                    if fn is not None:
                        merged_inv.setdefault(obj, {})[fn] = r.get("bytes")
        except (OSError, json.JSONDecodeError):
            pass
    preserved = sum(
        1
        for obj, files in merged_inv.items()
        for fn in files
        if fn not in local_inv.get(obj, {})
    )
    for obj, files in local_inv.items():
        for fn, size in files.items():
            merged_inv.setdefault(obj, {})[fn] = size

    inv = {
        "note": ("Names and sizes of every album photo, per object. Tracked in "
                 "git even though the photos themselves are not, so any machine "
                 "can tell whether its photos/ folder is complete. `python "
                 "rescan.py` UNIONS with this file so an incomplete photos/ "
                 "folder cannot erase another machine's entries; run `python "
                 "rescan.py --prune` on a complete album to reconcile real "
                 "deletions. A deletion in this file's diff means an image left "
                 "the album — check that it was deliberate."),
        "count": sum(len(v) for v in merged_inv.values()),
        "byObject": {},
    }
    for obj in sorted(merged_inv):
        rows = [{"filename": fn, "bytes": merged_inv[obj][fn]}
                for fn in merged_inv[obj]]
        inv["byObject"][obj] = sorted(rows, key=lambda r: r["filename"])
    INVENTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(INVENTORY_PATH, json.dumps(inv, indent=1, ensure_ascii=False))

    print(f"Scanned {total} file(s) in {PHOTOS_DIR}")
    matched = sum(len(v) for v in by_object.values())
    print(f"  matched: {matched} into {len(by_object)} object(s)")
    if prune:
        print(f"  inventory: {inv['count']} entry(ies), pruned to local files (--prune)")
    elif preserved:
        print(f"  inventory: preserved {preserved} ledger entry(ies) not on this "
              f"disk (union) — total {inv['count']}; use --prune to reconcile deletions")
    if unmatched:
        print(f"  unmatched ({len(unmatched)}):")
        for name in unmatched[:20]:
            print(f"    - {name}")
        if len(unmatched) > 20:
            print(f"    … and {len(unmatched) - 20} more")
        print("  tip: rename like <ID>_anything.jpg (e.g. M31_2026-06-11.jpg)")
    print(f"Wrote {OUT_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
