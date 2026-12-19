"""Read all per-machine sync manifests and produce a unified view.

Walks `photos/.sync/manifest.*.json`, one per peer machine, and prints
a per-photo summary showing which machines have each photo (and
whether their versions agree by sha1). Useful for eyeballing sync
state and identifying photos that live on only one machine.

Also writes `photos/.sync/merged.json` — a single indexed structure
the PWA can consume to render "remote-only" thumbnails inline with
local photos.

Usage:
    python3 src/sync_view.py               # print summary + write merged.json
    python3 src/sync_view.py --diff        # show only mismatches / one-sided photos
    python3 src/sync_view.py --machine <m> # limit summary to photos touched by <m>
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
SYNC_DIR = ROOT / "photos" / ".sync"


def load_all_manifests() -> dict[str, dict]:
    """Return {machine_id: manifest_dict} for every manifest.*.json."""
    out = {}
    if not SYNC_DIR.exists():
        return out
    for f in sorted(SYNC_DIR.glob("manifest.*.json")):
        try:
            m = json.loads(f.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"warn: {f.name} unreadable ({e})", file=sys.stderr)
            continue
        out[m.get("machine", f.stem)] = m
    return out


def build_merged(manifests: dict[str, dict]) -> dict:
    """Combine into {filename: {machines_present: [...], versions: {machine: hash}, latest_mtime: ..., thumb: ...}}."""
    by_photo: dict[str, dict] = defaultdict(lambda: {"machines": {}, "thumb": None})
    for m_id, manifest in manifests.items():
        for fname, entry in (manifest.get("photos") or {}).items():
            by_photo[fname]["machines"][m_id] = {
                "size": entry.get("size"),
                "mtime": entry.get("mtime"),
                "sha1_8": entry.get("sha1_8"),
                "dims": entry.get("dims"),
            }
            # First manifest to mention it wins on thumb path
            if by_photo[fname]["thumb"] is None:
                by_photo[fname]["thumb"] = entry.get("thumb")
    # Emit merged.json
    merged = {
        "generated_from": sorted(manifests.keys()),
        "photo_count": len(by_photo),
        "photos": dict(by_photo),
    }
    return merged


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--diff", action="store_true",
                    help="only show photos where machines disagree or one-sided")
    ap.add_argument("--machine")
    args = ap.parse_args()

    manifests = load_all_manifests()
    if not manifests:
        print(f"No manifests found in {SYNC_DIR}. Run sync_manifest.py first.")
        return 1

    print(f"Found manifests for machines: {', '.join(sorted(manifests.keys()))}")
    merged = build_merged(manifests)
    print(f"Unified photo count: {merged['photo_count']}\n")

    # Emit a per-photo summary
    for fname in sorted(merged["photos"].keys()):
        info = merged["photos"][fname]
        peers = info["machines"]
        if args.machine and args.machine not in peers:
            continue
        # Diff filter: show only where machines disagree or one-sided
        if args.diff:
            hashes = {p["sha1_8"] for p in peers.values() if p.get("sha1_8")}
            if len(peers) == len(manifests) and len(hashes) <= 1:
                continue
        marks = []
        for m_id in sorted(peers.keys()):
            marks.append(f"{m_id}:{peers[m_id].get('sha1_8', '?')}")
        one_sided = " ← only on 1 machine" if len(peers) == 1 else ""
        mismatch = " ← HASH MISMATCH" if len({p.get('sha1_8') for p in peers.values()}) > 1 else ""
        print(f"  {fname:55s}  [{'; '.join(marks)}]{one_sided}{mismatch}")

    # Write merged.json for the PWA to consume
    out = SYNC_DIR / "merged.json"
    out.write_text(json.dumps(merged, indent=2, sort_keys=True), encoding="utf-8")
    print(f"\nmerged view → {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
