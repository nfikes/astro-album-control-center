#!/usr/bin/env python3
"""Archive one NINA night into THE APP's folder layout, without changing it.

    python tools/nina_ingest.py --source DIR --dest DIR [--dry-run]

WHAT IT DOES
  1. Walks the source for FITS files (.fit, .fits, .fts).  Nothing is deleted
     or rewritten there.
  2. Classifies each frame by its IMAGETYP header.  When that card is absent,
     the folder/filename path is the fallback (NINA's $$IMAGETYPE$$ folder).
  3. Copies lights to <dest>/<Target>_sub/ and calibration frames to
     <dest>/calibration/<TYPE>/g<gain>_o<offset>_t<settemp>_b<bin>_<exp>s/.
     SNAPSHOT frames go to <dest>/snapshots/ (kept, but never stacked).
  4. Verifies every copy by SHA-256 before it is put in place.  The source is
     never modified.
  5. Skips duplicates: the same destination path and size is a skip after its
     hash is checked; the same filename at a different path is reported and
     NOT copied a second time.  A destination file whose bytes no longer match
     its source is reported as a mismatch, not silently replaced.

PRIVACY
  It reads only the whitelisted cards in WHITELIST below, directly from the
  80-byte FITS header cards.  Non-whitelisted cards (SITELAT, SITELONG,
  SITEELEV, OBSERVER, ...) are skipped before their values are decoded, never
  printed and never written to a side file.  There is no manifest containing
  header data; the archived FITS keeps its exact bytes, as the checksum rule
  requires.

This file is new and standalone.  It does not import or change any production
path: no Seestar folder, staging, stacking or node code is touched.
"""
from __future__ import annotations

import argparse
import hashlib
import os
import re
import shutil
import sys
from pathlib import Path

# Only these header cards are ever decoded.  Keep this list identical to the
# brief's privacy rule; NAXIS* is matched by prefix.
WHITELIST = {
    "IMAGETYP", "EXPTIME", "EXPOSURE", "DATE-OBS",
    "XBINNING", "YBINNING", "GAIN", "OFFSET",
    "CCD-TEMP", "SET-TEMP", "FILTER", "OBJECT",
    "RA", "DEC", "FOCALLEN", "XPIXSZ", "BAYERPAT", "ROWORDER",
}

TYPES = ("LIGHT", "DARK", "FLAT", "BIAS", "DARKFLAT", "SNAPSHOT")
TYPE_ORDER = ("LIGHT", "DARK", "FLAT", "BIAS", "DARKFLAT", "SNAPSHOT", "UNKNOWN")
FITS_SUFFIXES = {".fit", ".fits", ".fts"}
CHUNK = 1 << 20


# --------------------------------------------------------------- headers ---

def _card_value(card: bytes):
    """Decode one 80-byte FITS card's value, or return None if it has none."""
    if len(card) < 10 or card[8:9] != b"=":
        return None
    raw = card[10:].rstrip(b" ").decode("latin-1")
    if raw.startswith("'"):
        out, i = [], 1
        while i < len(raw):
            ch = raw[i]
            if ch == "'":
                if i + 1 < len(raw) and raw[i + 1] == "'":   # FITS escaped quote
                    out.append("'")
                    i += 2
                    continue
                break
            out.append(ch)
            i += 1
        return "".join(out).rstrip()
    raw = raw.split("/", 1)[0].strip()                        # drop the comment
    if raw in ("T", "F"):
        return raw == "T"
    for cast in (int, float):
        try:
            return cast(raw)
        except ValueError:
            pass
    return raw


def _wanted(key: str) -> bool:
    return key in WHITELIST or key.startswith("NAXIS")


def read_header(path: Path) -> dict:
    """Read ONLY the whitelisted FITS cards, one 80-byte card at a time.

    This deliberately does not use astropy.io.fits.getheader: that materialises
    the whole header, including site keys.  Here a card whose keyword is not
    wanted is discarded before its value is decoded.
    """
    h: dict = {}
    with open(path, "rb") as f:
        for _ in range(100):                                  # 288 kB of header max
            block = f.read(2880)
            if len(block) < 80:
                break
            for i in range(0, len(block) - 79, 80):
                card = block[i:i + 80]
                key = card[:8].decode("latin-1").strip().upper()
                if key == "END":
                    return h
                if not _wanted(key):
                    continue
                value = _card_value(card)
                if value is not None:
                    h[key] = value
    return h


# ----------------------------------------------------------- classification ---

def classify(header: dict, rel: Path) -> str:
    """IMAGETYP wins.  The path is only a fallback for a missing/unknown card."""
    raw = str(header.get("IMAGETYP", "") or "").strip().upper()
    raw = raw.replace(" ", "").replace("-", "").replace("_", "")
    if raw in TYPES:
        return raw
    for part in rel.parts:
        for token in re.split(r"[^A-Z0-9]+", part.upper()):
            if token in TYPES:
                return token
    return "UNKNOWN"


def target_name(header: dict, rel: Path) -> str:
    obj = str(header.get("OBJECT", "") or "").strip()
    if not obj:
        # NINA's pattern is Target\Date\IMAGETYPE\file; walk up past the type and
        # date folders to the target folder.  Older/simple layouts put the type
        # first (LIGHT\Target\file) and still work.
        for part in reversed(rel.parts[:-1]):
            up = part.strip().upper()
            if up in TYPES:
                continue
            if re.fullmatch(r"\d{4}[-_]?\d{2}[-_]?\d{2}", part.strip()):
                continue
            obj = part
            break
    obj = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", obj)
    obj = re.sub(r"\s+", " ", obj).strip(" .")
    if obj.upper().endswith("_SUB"):
        obj = obj[:-4].rstrip()
    if not obj:
        obj = "Unknown"
    if obj.upper() in {"CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "LPT1", "LPT2", "LPT3"}:
        obj = "_" + obj
    return obj[:120]


def _num(value, default: float) -> float:
    try:
        if isinstance(value, bool):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _exp_text(exposure: float) -> str:
    return f"{exposure:g}"


def calibration_key(header: dict) -> str:
    gain = int(round(_num(header.get("GAIN"), 0)))
    offset = int(round(_num(header.get("OFFSET"), 0)))
    temp = header.get("SET-TEMP")
    if temp is None or temp == "":
        temp = header.get("CCD-TEMP")
    temp_i = int(round(_num(temp, 0)))
    binning = int(round(_num(header.get("XBINNING"), 1)))
    exp = _num(header.get("EXPTIME", header.get("EXPOSURE")), 0)
    return f"g{gain}_o{offset}_t{temp_i}_b{binning}_{_exp_text(exp)}s"


def destination_rel(header: dict, rel: Path, kind: str) -> Path:
    name = rel.name
    if kind == "LIGHT":
        return Path(f"{target_name(header, rel)}_sub") / name
    if kind == "SNAPSHOT":
        return Path("snapshots") / name
    return Path("calibration") / kind / calibration_key(header) / name


# ------------------------------------------------------------------ files ---

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_verified(src: Path, dst: Path) -> str:
    """Copy src to dst through a temp file, verify SHA-256, then rename in place."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + f".part-{os.getpid()}")
    h = hashlib.sha256()
    try:
        with open(src, "rb") as fi, open(tmp, "wb") as fo:
            for chunk in iter(lambda: fi.read(CHUNK), b""):
                h.update(chunk)
                fo.write(chunk)
        try:
            shutil.copystat(src, tmp)
        except OSError:
            pass
        source_hash = h.hexdigest()
        if sha256(tmp) != source_hash:
            raise RuntimeError("the copied bytes do not match the source")
        os.replace(tmp, dst)
        return source_hash
    except Exception:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def _within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _index_dest(dest: Path):
    files: dict[str, tuple[Path, Path]] = {}
    names: dict[str, list[Path]] = {}
    if not dest.is_dir():
        return files, names
    for p in sorted(dest.rglob("*")):
        if p.is_file() and p.suffix.lower() in FITS_SUFFIXES:
            rel = p.relative_to(dest)
            files[rel.as_posix().casefold()] = (rel, p)
            names.setdefault(p.name.casefold(), []).append(rel)
    return files, names


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Archive a NINA night: classify, copy, verify SHA-256, never delete.")
    ap.add_argument("--source", type=Path, required=True, help="NINA output folder to read")
    ap.add_argument("--dest", type=Path, required=True, help="archive root to write into")
    ap.add_argument("--dry-run", action="store_true", help="report the plan; write nothing")
    a = ap.parse_args(argv)

    source, dest = a.source, a.dest
    if not source.is_dir():
        print(f"error: source is not a folder: {source}", file=sys.stderr)
        return 2
    if source.resolve() == dest.resolve() or _within(dest, source) or _within(source, dest):
        print("error: source and dest must be separate, non-nested folders", file=sys.stderr)
        return 2

    dest_files, dest_names = _index_dest(dest)
    counts = {k: 0 for k in TYPE_ORDER}
    targets: dict[str, int] = {}
    roworder = {"TOP-DOWN": 0, "BOTTOM-UP": 0, "missing": 0}
    copied = skipped = would = problems = 0

    paths = sorted(p for p in source.rglob("*")
                   if p.is_file() and p.suffix.lower() in FITS_SUFFIXES)
    if not paths:
        print(f"no FITS files found under {source}", file=sys.stderr)
        return 2

    for src in paths:
        try:
            rel = src.relative_to(source)
            header = read_header(src)
        except OSError as e:
            print(f"!! cannot read {src}: {e}", flush=True)
            problems += 1
            continue

        kind = classify(header, rel)
        counts[kind] = counts.get(kind, 0) + 1
        if kind == "LIGHT":
            t = target_name(header, rel)
            targets[t] = targets.get(t, 0) + 1

        ro = str(header.get("ROWORDER", "") or "").strip().upper()
        if ro in ("TOP-DOWN", "BOTTOM-UP"):
            roworder[ro] += 1
        else:
            roworder["missing"] += 1

        if kind == "UNKNOWN":
            print(f"!! cannot classify {rel} (no IMAGETYP and no path token)", flush=True)
            problems += 1
            continue

        dred = destination_rel(header, rel, kind)
        key = dred.as_posix().casefold()

        if key in dest_files:
            existing_rel, existing = dest_files[key]
            try:
                same_size = existing.stat().st_size == src.stat().st_size
            except OSError:
                same_size = False
            if not same_size:
                print(f"!! {existing_rel} exists with a different size; not replaced "
                      f"(source {rel})", flush=True)
                problems += 1
                continue
            try:
                if sha256(existing) == sha256(src):
                    skipped += 1
                    continue
            except OSError as e:
                print(f"!! cannot verify existing {existing_rel}: {e}", flush=True)
                problems += 1
                continue
            print(f"!! {existing_rel} exists but its bytes no longer match the source; "
                  f"not replaced", flush=True)
            problems += 1
            continue

        same_name = [r for r in dest_names.get(src.name.casefold(), []) if r.as_posix().casefold() != key]
        if same_name:
            print(f"!! {src.name} already archived at {same_name[0]}; not copied again "
                  f"(source {rel})", flush=True)
            problems += 1
            continue

        if a.dry_run:
            print(f"   would copy {rel} -> {dred}", flush=True)
            would += 1
            continue

        try:
            copy_verified(src, dest / dred)
        except (OSError, RuntimeError) as e:
            print(f"!! copy failed {rel}: {e}", flush=True)
            problems += 1
            continue
        dest_files[key] = (dred, dest / dred)
        dest_names.setdefault(src.name.casefold(), []).append(dred)
        copied += 1

    # ------------------------------------------------------------- summary ---
    print(f"\nNINA ingest{' (dry run)' if a.dry_run else ''}")
    print(f"  source: {source}")
    print(f"  dest:   {dest}")
    for kind in TYPE_ORDER:
        n = counts.get(kind, 0)
        if not n:
            continue
        line = f"  {kind:<10} {n:4d}"
        if kind == "LIGHT" and targets:
            line += "  (" + ", ".join(f"{t} {c}" for t, c in sorted(targets.items())) + ")"
        print(line)
    verb = "would copy" if a.dry_run else "copied"
    n_done = would if a.dry_run else copied
    print(f"  {verb}: {n_done}   duplicates: {skipped}   problems: {problems}")
    print(f"  ROWORDER: TOP-DOWN {roworder['TOP-DOWN']}, "
          f"BOTTOM-UP {roworder['BOTTOM-UP']}, missing {roworder['missing']}")
    if problems:
        print("  NOT CLEAN: see the !! lines above")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
