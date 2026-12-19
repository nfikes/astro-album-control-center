#!/usr/bin/env python3
"""Edit a JSON file without reformatting the rest of it.

    from jsonfile import edit
    edit("data/version.json", lambda d: d.__setitem__("version", "6.62.47"))

WHY THIS EXISTS
---------------
On 2026-09-05 three of this repo's JSON files were rewritten wholesale by
`json.dumps(..., indent=2)` when the intent was a four-line change:

    data/catalog.json    4448 insertions / 4386 deletions  (4 entries added)
    data/version.json      82 insertions /   82 deletions  (1 field changed)

Every one of those diffs is unreviewable. The real edit is buried, `git blame`
is destroyed for the whole file, and a concurrent session's change to the same
file becomes an unresolvable conflict instead of a clean merge. Nothing failed
and nothing warned — the files were valid JSON with the right contents, just
reformatted, which is exactly the silent-failure shape this repo keeps hitting.

The cause is that these files are not all written the same way: `catalog.json`,
`version.json` and `changelog.json` are `indent=1`, which is unusual enough
that nobody guesses it. So do not guess — **detect it by round-trip**: dump the
parsed object at each candidate style and keep whichever reproduces the file
byte for byte. If none does, the file has formatting this module cannot
preserve, and it says so and refuses rather than reformatting it anyway.

That refusal is the point. A tool that silently falls back to "some reasonable
format" is the tool that caused the problem.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

# Candidate styles, cheapest and most likely first. Each is
# (kwargs for json.dumps, trailing newline?).
_STYLES: list[tuple[dict, bool]] = [
    ({"indent": 1, "ensure_ascii": False}, True),
    ({"indent": 2, "ensure_ascii": False}, True),
    ({"indent": 4, "ensure_ascii": False}, True),
    ({"indent": 1, "ensure_ascii": False}, False),
    ({"indent": 2, "ensure_ascii": False}, False),
    ({"indent": 4, "ensure_ascii": False}, False),
    ({"indent": 2, "ensure_ascii": True}, True),
    ({"indent": 4, "ensure_ascii": True}, True),
    ({"separators": (",", ":"), "ensure_ascii": False}, False),
    ({"ensure_ascii": False}, False),
]


class FormatUnknown(RuntimeError):
    """The file's formatting could not be reproduced, so it was not written."""


def detect_style(raw: str, data: Any) -> tuple[dict, bool]:
    """Return the dumps-kwargs + trailing-newline flag that reproduce `raw`.

    Raises FormatUnknown rather than picking a default. See the module note:
    a silent fallback is the bug this exists to prevent.
    """
    for kwargs, nl in _STYLES:
        if json.dumps(data, **kwargs) + ("\n" if nl else "") == raw:
            return kwargs, nl
    raise FormatUnknown(
        "cannot reproduce this file's formatting with any known style, so "
        "writing it would reformat the whole file. Edit it by hand, or add "
        "its style to jsonfile._STYLES once you know what it is.")


def load(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def edit(path: str | Path, mutate: Callable[[Any], Any | None], *,
         dry_run: bool = False) -> bool:
    """Apply `mutate` to the parsed file and write it back in its own style.

    `mutate` may modify the object in place or return a replacement.
    Returns True if the file changed on disk. A no-op edit does not rewrite
    the file, so mtimes stay meaningful.
    """
    p = Path(path)
    raw = p.read_text(encoding="utf-8")
    data = json.loads(raw)
    kwargs, nl = detect_style(raw, data)      # BEFORE mutating, against the original

    returned = mutate(data)
    if returned is not None:
        data = returned

    out = json.dumps(data, **kwargs) + ("\n" if nl else "")
    if out == raw:
        return False
    if not dry_run:
        # Write via a temp file in the same directory and replace, so an
        # interrupted write cannot leave a half-file where the album expects
        # valid JSON.
        atomic_write_text(p, out)
    return True


def _replace_retrying(tmp: Path, p: Path) -> None:
    """os.replace, retried: on Windows a reader holding the file open (the app serving photos.json, a virus scan)
    makes the swap fail with PermissionError for a moment."""
    import os
    import time
    for k in range(40):
        try:
            os.replace(tmp, p)
            return
        except PermissionError:
            if k == 39:
                raise
            time.sleep(0.05)


def atomic_write_text(path, text: str, encoding: str = "utf-8", errors=None, newline=None) -> None:
    """Path.write_text, crash-safe (watertight review 12-18): the text goes to a temp file beside the target, is
    flushed to disk, then swapped in, so a crash or power cut leaves the old file or the new one -- never half of
    each (DeepSeek's audit found 15+ data files written in place, photos.json among them). Same arguments as
    Path.write_text, so the bytes written are identical."""
    import os
    import threading
    p = Path(path)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp, "w", encoding=encoding, errors=errors, newline=newline) as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        _replace_retrying(tmp, p)
    finally:
        tmp.unlink(missing_ok=True)


def atomic_write_bytes(path, data: bytes) -> None:
    """Path.write_bytes, crash-safe (as atomic_write_text)."""
    import os
    import threading
    p = Path(path)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        _replace_retrying(tmp, p)
    finally:
        tmp.unlink(missing_ok=True)


# ---------------------------------------------------------------- selftest ---

def selftest() -> int:
    """Prove it preserves the real files' formatting and refuses what it cannot."""
    import tempfile

    ROOT = Path(__file__).resolve().parent.parent
    fails: list[str] = []

    def expect(label: str, got, want) -> None:
        ok = got == want
        print(f"  [{'ok' if ok else 'FAIL'}] {label}"
              + ("" if ok else f"  (got {got!r}, want {want!r})"))
        if not ok:
            fails.append(label)

    print("selftest — formatting must survive an edit\n")

    # The three files that were actually damaged, plus whatever else is there.
    real = ["data/version.json", "data/catalog.json",
            "data/photo_options.json"]
    for rel in real:
        p = ROOT / rel
        if not p.exists():
            print(f"  [--] {rel} absent, skipped")
            continue
        raw = p.read_text(encoding="utf-8")
        data = json.loads(raw)
        try:
            kwargs, nl = detect_style(raw, data)
        except FormatUnknown:
            expect(f"{rel}: style is detectable", False, True)
            continue
        rebuilt = json.dumps(data, **kwargs) + ("\n" if nl else "")
        expect(f"{rel}: round-trips byte for byte "
               f"(indent={kwargs.get('indent')})", rebuilt == raw, True)

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)

        # A real edit must change ONLY what was asked for.
        f = td / "one.json"
        f.write_text(json.dumps({"a": 1, "b": {"c": 2}}, indent=1) + "\n",
                     encoding="utf-8")
        before = f.read_text(encoding="utf-8")
        edit(f, lambda d: d.__setitem__("a", 99))
        after = f.read_text(encoding="utf-8")
        changed = [i for i, (x, y) in enumerate(
            zip(before.splitlines(), after.splitlines())) if x != y]
        expect("an edit changes exactly one line", len(changed), 1)
        expect("indent=1 is preserved", after.startswith('{\n "a": 99'), True)

        # A no-op must not rewrite the file.
        expect("a no-op edit reports no change", edit(f, lambda d: None), False)

        # dry_run must not touch the disk.
        snap = f.read_text(encoding="utf-8")
        edit(f, lambda d: d.__setitem__("a", -1), dry_run=True)
        expect("dry_run leaves the file alone",
               f.read_text(encoding="utf-8"), snap)

        # Unknown formatting must REFUSE, not reformat. This is the whole point.
        odd = td / "odd.json"
        odd.write_text('{\n        "a":   1\n}\n', encoding="utf-8")
        try:
            edit(odd, lambda d: d.__setitem__("a", 2))
            expect("unrecognised formatting is refused", "wrote it", "refused")
        except FormatUnknown:
            expect("unrecognised formatting is refused", "refused", "refused")
        expect("...and the odd file is untouched",
               odd.read_text(encoding="utf-8"), '{\n        "a":   1\n}\n')

        # Non-ASCII must survive: the changelog is bilingual.
        ja = td / "ja.json"
        ja.write_text(json.dumps({"t": "ヘルクレス座"}, indent=1,
                                 ensure_ascii=False) + "\n", encoding="utf-8")
        edit(ja, lambda d: d.__setitem__("n", 1))
        expect("Japanese text is not escaped to \\u",
               "ヘルクレス座" in ja.read_text(encoding="utf-8"), True)

    print(f"\n{len(fails)} failed" if fails else "\nevery expectation held")
    return 1 if fails else 0


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        raise SystemExit(selftest())
    ap.print_help()
