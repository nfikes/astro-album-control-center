"""Photo sync manifest + thumbnail generator.

Purpose: two machines (Mac + Windows workstation) share the same repo
via Syncthing (or similar peer-to-peer sync), but the full-resolution
photos in `photos/` are hundreds of MB. Instead of syncing every
5 MB JPG, we sync a small "manifest" that describes what exists on
each machine plus tiny (~30 KB) thumbnails.

Running this script on either machine:
  1. Scans `photos/*.jpg` (or .jpeg/.png)
  2. Records each file's size, hash, dims, mtime, source_machine
     into `photos/.sync/manifest.json`
  3. Writes a thumbnail (400 px longest edge, JPEG q=75, ~30 KB)
     to `photos/.sync/thumbs/<filename>.thumb.jpg`

Syncthing then only ships `.sync/` (few MB total) across WiFi.
Each machine sees the OTHER'S manifest and can display thumbnails
in the PWA gallery, marked with a "sync: from <machine>" badge.

On-demand full-res fetch (Phase 2, not yet implemented): if the user
clicks a "remote-only" thumbnail, the gallery makes an HTTP request
to the other machine's serve.py to pull just that one photo. For now,
the thumbnails let you SEE what's on the other machine and know to
manually copy the ones you want.

Usage (idempotent — skips files whose thumb + manifest entry are already fresh):
    python3 src/sync_manifest.py
    python3 src/sync_manifest.py --clean   # regenerate everything from scratch
    python3 src/sync_manifest.py --machine-name "Nathan-Windows"   # override auto-detected hostname
"""
from __future__ import annotations
import argparse, hashlib, json, os, platform, socket, sys
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PHOTOS_DIR = ROOT / "photos"
SYNC_DIR   = PHOTOS_DIR / ".sync"
THUMBS_DIR = SYNC_DIR / "thumbs"

def _index_file(machine: str) -> Path:
    """Per-machine manifest — avoids sync conflicts when both machines
    write at once. Merged view assembled at read time by any consumer
    that walks `photos/.sync/manifest.*.json`."""
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in machine)
    return SYNC_DIR / f"manifest.{safe}.json"

THUMB_MAX_EDGE = 400        # px
THUMB_QUALITY  = 75          # JPEG
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
SKIP_DIRS  = {"Screenshots", "Legacy Conditioned Photos",
              "auto_enhanced", "andromeda_stack", ".sync"}


def machine_id(override: str | None = None) -> str:
    if override:
        return override
    return f"{socket.gethostname()}-{platform.system()}"


def sha1_short(path: Path, size_hint: int) -> str:
    """First 8 hex chars of SHA-1. Reads at most 1 MB from the middle
    of the file — collisions between real photos essentially zero,
    while avoiding 5 MB reads on every scan."""
    h = hashlib.sha1()
    with open(path, "rb") as f:
        if size_hint <= 1_000_000:
            h.update(f.read())
        else:
            f.seek(size_hint // 3)
            h.update(f.read(1_000_000))
    return h.hexdigest()[:8]


def make_thumb(src: Path, dst: Path) -> tuple[int, int]:
    """Write a THUMB_MAX_EDGE-max JPEG. Returns original (w, h)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as im:
        w0, h0 = im.size
        long_edge = max(w0, h0)
        if long_edge > THUMB_MAX_EDGE:
            scale = THUMB_MAX_EDGE / long_edge
            im.thumbnail((int(w0 * scale), int(h0 * scale)), Image.LANCZOS)
        if im.mode != "RGB":
            im = im.convert("RGB")
        im.save(dst, format="JPEG", quality=THUMB_QUALITY, optimize=True)
    return w0, h0


def scan(machine: str, clean: bool = False) -> dict:
    """Walk photos/, produce manifest + thumbs. Returns manifest dict."""
    SYNC_DIR.mkdir(parents=True, exist_ok=True)
    THUMBS_DIR.mkdir(parents=True, exist_ok=True)
    index_file = _index_file(machine)

    prior = {}
    if index_file.exists() and not clean:
        try:
            prior = json.loads(index_file.read_text(encoding="utf-8")).get("photos", {})
        except Exception:
            prior = {}

    manifest_photos = {}
    total = new = updated = 0
    for f in sorted(PHOTOS_DIR.iterdir()):
        # Skip subfolders in SKIP_DIRS
        if f.is_dir() and f.name in SKIP_DIRS:
            continue
        # Recurse into subfolders — but for now flatten by prefixing
        if f.is_dir():
            continue                    # only top-level files for now
        if f.suffix.lower() not in IMAGE_EXTS:
            continue
        total += 1
        stat = f.stat()
        rel = f.name
        thumb_path = THUMBS_DIR / f"{rel}.thumb.jpg"

        # Check freshness: if prior entry exists with same mtime + size,
        # skip regen unless --clean.
        prev = prior.get(rel)
        if not clean and prev and prev.get("size") == stat.st_size and prev.get("mtime") == int(stat.st_mtime) and thumb_path.exists():
            manifest_photos[rel] = prev
            continue

        hh = sha1_short(f, stat.st_size)
        w, h = make_thumb(f, thumb_path)
        entry = {
            "size": stat.st_size,
            "mtime": int(stat.st_mtime),
            "sha1_8": hh,
            "dims": [w, h],
            "source_machine": machine,   # which machine last wrote/touched it
            "thumb": f".sync/thumbs/{rel}.thumb.jpg",
        }
        manifest_photos[rel] = entry
        if prev is None: new += 1
        else:            updated += 1

    manifest = {
        "manifest_version": 1,
        "machine": machine,
        "photo_count": total,
        "photos": manifest_photos,
    }
    index_file.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    # Clean up thumbs that reference photos no longer present
    orphan_thumbs = 0
    for thumb in THUMBS_DIR.glob("*.thumb.jpg"):
        base = thumb.name.removesuffix(".thumb.jpg")
        if base not in manifest_photos:
            thumb.unlink()
            orphan_thumbs += 1
    return {
        "total": total, "new": new, "updated": updated,
        "orphan_thumbs_removed": orphan_thumbs,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean", action="store_true",
                    help="regenerate every thumb + manifest entry from scratch")
    ap.add_argument("--machine-name", default=None,
                    help="override auto-detected machine id")
    args = ap.parse_args()
    machine = machine_id(args.machine_name)
    print(f"→ scanning {PHOTOS_DIR} as machine {machine!r}")
    if not PHOTOS_DIR.exists():
        print(f"error: {PHOTOS_DIR} does not exist", file=sys.stderr)
        return 1
    r = scan(machine, clean=args.clean)
    idx = _index_file(machine)
    print(f"  {r['total']} photos indexed  ({r['new']} new, {r['updated']} updated, "
          f"{r['orphan_thumbs_removed']} orphan thumbs removed)")
    print(f"  manifest → {idx.relative_to(ROOT)}")
    print(f"  thumbs   → {THUMBS_DIR.relative_to(ROOT)}/ ({sum(1 for _ in THUMBS_DIR.glob('*.thumb.jpg'))} files)")
    total_sync = sum(p.stat().st_size for p in SYNC_DIR.rglob("*") if p.is_file())
    print(f"  total .sync/ size: {total_sync / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
