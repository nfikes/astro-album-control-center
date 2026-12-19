#!/usr/bin/env python3
"""Write an author's note for one specific photo.

Author's notes are the owner's writing. Nothing generates them, seeds them
or copies them between images — this tool exists so writing one does not
mean hand-editing JSON and getting the path escaping right.

  # see which photos have a note and which do not
  python tools/set_photo_note.py --list
  python tools/set_photo_note.py --list --missing

  # find the key for a photo without typing the whole filename
  python tools/set_photo_note.py --find saturn

  # write one (quote the text; use --lang ja for the Japanese version)
  python tools/set_photo_note.py "photos/Saturn_2026-07-31.jpg" \
      "Too small on this scope to resolve much beyond the rings."

  # read from a file or stdin instead, for longer notes
  python tools/set_photo_note.py "photos/Saturn_2026-07-31.jpg" --from-file note.txt
  python tools/set_photo_note.py "photos/Saturn_2026-07-31.jpg" --from-stdin

  # remove one
  python tools/set_photo_note.py "photos/Saturn_2026-07-31.jpg" --clear

Notes here are PER PHOTO and win over the per-object note in
data/notes.json, which still applies to every photo of an object that has
no note of its own.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OPTS = ROOT / "data" / "photo_options.json"
NOTES = ROOT / "data" / "notes.json"


def load() -> dict:
    if not OPTS.exists():
        sys.exit(f"{OPTS} not found — run tools/build_photo_options.py first")
    return json.loads(OPTS.read_text(encoding="utf-8"))


def save(d: dict) -> None:
    OPTS.write_text(json.dumps(d, ensure_ascii=False, indent=1),
                    encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Write an author's note for one photo.")
    ap.add_argument("path", nargs="?", help='photo key, e.g. "photos/M31_....jpg"')
    ap.add_argument("text", nargs="?", help="the note itself, quoted")
    ap.add_argument("--lang", default="en", help="language key (default en)")
    ap.add_argument("--from-file", type=Path)
    ap.add_argument("--from-stdin", action="store_true")
    ap.add_argument("--clear", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--missing", action="store_true",
                    help="with --list, show only photos lacking a note")
    ap.add_argument("--find", help="substring search over photo keys")
    a = ap.parse_args()

    d = load()
    by = d.get("byPath") or {}

    if a.find:
        q = a.find.lower()
        hits = [k for k in sorted(by) if q in k.lower()]
        for k in hits:
            has = "note" if by[k].get("note") else "   —"
            print(f"  [{has}]  {k}")
        if not hits:
            print("no photo key matches", repr(a.find))
        return 0

    if a.list:
        obj_notes = {}
        if NOTES.exists():
            obj_notes = (json.loads(NOTES.read_text(encoding="utf-8"))
                         .get("byObjId") or {})
        shown = 0
        for k in sorted(by):
            note = (by[k].get("note") or {}).get(a.lang)
            if a.missing and note:
                continue
            shown += 1
            if note:
                print(f"  [note] {k}\n         {note[:100]}")
            else:
                obj = by[k].get("objId")
                fb = "  (falls back to object note)" if obj in obj_notes else ""
                print(f"  [    ] {k}{fb}")
        print(f"\n{shown} shown; {sum(1 for v in by.values() if v.get('note'))}"
              f" of {len(by)} photos have a per-photo note")
        return 0

    if not a.path:
        ap.error("give a photo path, or use --list / --find")
    if a.path not in by:
        print(f"no such photo key: {a.path}", file=sys.stderr)
        near = [k for k in by if Path(a.path).name.lower() in k.lower()]
        if near:
            print("did you mean:", file=sys.stderr)
            for n in near[:5]:
                print("   ", n, file=sys.stderr)
        else:
            print("try: python tools/set_photo_note.py --find <part of name>",
                  file=sys.stderr)
        return 1

    rec = by[a.path]
    if a.clear:
        note = rec.get("note") or {}
        note.pop(a.lang, None)
        if note:
            rec["note"] = note
        else:
            rec.pop("note", None)
        save(d)
        print(f"cleared {a.lang} note for {a.path}")
        return 0

    if a.from_stdin:
        text = sys.stdin.read().strip()
    elif a.from_file:
        text = a.from_file.read_text(encoding="utf-8").strip()
    else:
        text = a.text
    if not text:
        ap.error("no note text given (pass it inline, --from-file or --from-stdin)")

    rec.setdefault("note", {})[a.lang] = text
    rec.pop("noteInheritedFromObject", None)
    save(d)
    print(f"wrote {a.lang} note for {a.path}:")
    print(f"  {text}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
