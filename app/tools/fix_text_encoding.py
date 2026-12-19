#!/usr/bin/env python3
"""Make every text file read and written as UTF-8, explicitly.

    python tools/fix_text_encoding.py --check     # list offenders, change nothing
    python tools/fix_text_encoding.py --apply

WHY
---
`Start Album.exe` died on "Scan photos" with

    UnicodeDecodeError: 'charmap' codec can't decode byte 0x8d in position
    82444: character maps to <undefined>

`rescan.py` opened `data/catalog.json` with a bare `.open()`. With no
`encoding=`, Python uses the platform default, which on Windows is **cp1252** —
and the file is UTF-8. Byte 0x8d is the third byte of `不` (U+4E0D, e4 b8 8d),
from the `"不明"` alias on the `Unknown` entry.

Two things make this worse than one crash:

  * **It is environment-dependent.** The same script run from a terminal with
    UTF-8 mode on works fine, so it passes every test and fails only in the
    frozen launcher. That is why it survived: nothing that was run in
    development could see it.
  * **Most of the file decodes SILENTLY WRONG rather than crashing.** cp1252
    happily maps the bytes of `ö`, `°`, `−`, `—` and `明` to something else
    entirely; only `不` happens to hit an undefined slot and raise. A crash was
    the lucky outcome. Anywhere the data survived a cp1252 round trip, it was
    quietly corrupted.

So the rule is: every text open, read and write of a repo file states
`encoding="utf-8"`. There is no case in this repo where the platform default
is the right answer.

WHAT IT WILL NOT TOUCH
----------------------
Binary opens, and the many `open()` calls that are not file opens at all —
`Image.open`, `fits.open`, `urllib.request.urlopen`, `webbrowser.open`,
`gzip.open`. Those are matched by name and skipped, which is why this walks
the AST instead of grepping.
"""
from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Calls that look like open() and are not.
NOT_A_FILE_OPEN = {
    "urlopen", "webbrowser", "Image", "fits", "pyfits", "gzip", "socket",
    "tarfile", "zipfile", "shelve", "dbm", "wave", "sqlite3", "np", "cv2",
}
TEXT_METHODS = {"read_text", "write_text"}


def _callee_name(node: ast.Call) -> tuple[str, str]:
    """(attribute-or-function name, owner name) for a Call."""
    f = node.func
    if isinstance(f, ast.Attribute):
        owner = ""
        if isinstance(f.value, ast.Name):
            owner = f.value.id
        elif isinstance(f.value, ast.Attribute):
            owner = f.value.attr
        return f.attr, owner
    if isinstance(f, ast.Name):
        return f.id, ""
    return "", ""


def _mode_arg(node: ast.Call, is_method: bool) -> str:
    """The mode string of an open() call, whichever open() it is.

    THE BUG THIS EXISTS TO PREVENT
    ------------------------------
    `open(file, mode)` takes the mode SECOND. `Path.open(mode)` takes it
    FIRST. Both arrive here named "open", and this tool used to read
    `args[1]` for both -- so for `p.open("rb")` it found no mode at all,
    concluded "text", and inserted an encoding into a binary read.

    The result parsed, imported and passed every syntax check, then raised
    `ValueError: binary mode doesn't take an encoding argument` the first
    time the line actually ran. It shipped in four places and took down a
    deposit stage weeks later.
    """
    idx = 0 if is_method else 1
    mode = ""
    if len(node.args) > idx and isinstance(node.args[idx], ast.Constant):
        mode = str(node.args[idx].value)
    for k in node.keywords:
        if k.arg == "mode" and isinstance(k.value, ast.Constant):
            mode = str(k.value.value)
    return mode


def offenders(path: Path) -> list[tuple[int, str, str]]:
    """(lineno, kind, source line) for every text call missing encoding."""
    src = path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        return [(getattr(e, "lineno", 0), "SYNTAX", str(e))]
    lines = src.splitlines()
    out: list[tuple[int, str, str]] = []

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name, owner = _callee_name(node)
        if owner in NOT_A_FILE_OPEN or name in NOT_A_FILE_OPEN:
            continue
        if any(k.arg == "encoding" for k in node.keywords):
            continue

        if name in TEXT_METHODS:
            out.append((node.lineno, name, lines[node.lineno - 1].strip()[:100]))
        elif name == "open":
            # Binary mode needs no encoding, and must not get one.
            if "b" in _mode_arg(node, bool(owner)):
                continue
            out.append((node.lineno, "open", lines[node.lineno - 1].strip()[:100]))
    return out


def fix(path: Path) -> int:
    """Insert encoding="utf-8" into every offending call. Returns the count."""
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    lines = src.splitlines(keepends=True)
    # Offsets computed once so edits can be applied back to front.
    starts = [0]
    for ln in lines:
        starts.append(starts[-1] + len(ln))

    edits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name, owner = _callee_name(node)
        if owner in NOT_A_FILE_OPEN or name in NOT_A_FILE_OPEN:
            continue
        if any(k.arg == "encoding" for k in node.keywords):
            continue
        if name == "open":
            if "b" in _mode_arg(node, bool(owner)):
                continue
        elif name not in TEXT_METHODS:
            continue
        # Insert just before the call's closing paren.
        end = starts[node.end_lineno - 1] + node.end_col_offset - 1
        has_args = bool(node.args or node.keywords)
        edits.append((end, (", " if has_args else "") + 'encoding="utf-8"'))

    if not edits:
        return 0
    text = "".join(lines)
    for pos, ins in sorted(edits, key=lambda e: -e[0]):
        text = text[:pos] + ins + text[pos:]
    # Never write something that will not parse.
    ast.parse(text)
    path.write_text(text, encoding="utf-8")
    return len(edits)


def targets() -> list[Path]:
    out: list[Path] = []
    for pat in ("*.py", "tools/*.py", "siril/*.py", "pipeline/presets/*.py",
                ):
        out += sorted(ROOT.glob(pat))
    return [p for p in out if ".claude" not in str(p)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if not (a.apply or a.check):
        a.check = True

    total = 0
    for p in targets():
        offs = offenders(p)
        if not offs:
            continue
        rel = p.relative_to(ROOT)
        if a.check:
            print(f"{rel}")
            for ln, kind, text in offs:
                print(f"   {ln:5d}  {kind:11s} {text}")
        total += len(offs)

    if a.check:
        print(f"\n{total} text call(s) with no encoding=. "
              f"On Windows these use cp1252, and the repo's files are UTF-8.")
        return 1 if total else 0

    changed = 0
    for p in targets():
        n = fix(p)
        if n:
            changed += n
            print(f"  {p.relative_to(ROOT)}: {n} call(s)")
    print(f"\n{changed} call(s) now state encoding=\"utf-8\"")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
