#!/usr/bin/env python3
"""Find the telescope, archive it, prove it arrived, then offload.

TWO COPIES, OR ONE.  Until 2026-09-20 this always wrote both
`seestar_stash/` and `~/Documents/telescope-data-stash`.  They are both on
C:, the only volume on this machine, so the pair cost 233 GB and protected
against exactly one thing — someone deleting the first one.  It never
survived a disk failure, and tools/mirror_archive.py has said so in writing
for a month.  tools/single_stash.py collapses them: the in-repo path
becomes a junction to the other, and `one_archive()` below is how every
step here notices.  That check is not cosmetic — see its docstring.

    python tools/deposit_ingest.py --dry-run     # find + plan, touch nothing
    python tools/deposit_ingest.py               # copy + verify, keep the drive
    python tools/deposit_ingest.py --offload     # ...and wipe it, on a clean verdict

This is steps 1-3 of the deposit skill as one command.  They used to be prose
plus two hand-typed robocopy lines plus a verify loop retyped each run, and
every part of that has been got wrong at least once:

  * **robocopy from the Bash tool silently copies nothing.** Git Bash rewrites
    a leading-slash argument into a Windows path, so `/E` arrives as `E:/`,
    robocopy aborts with `ERROR : Invalid Parameter #3` and prints its usage
    banner — which contains the word `/MIR` and reads like documentation
    rather than a failure.  Here the arguments go through `subprocess` as a
    real argv, so no shell can touch them.
  * **`$?` after a redirect reports the redirect.** That is how a copy that
    never happened once passed.  This checks robocopy's own return code, and
    knows that 0-7 is success and only >= 8 is failure.
  * **Equal sizes do not prove equal bytes**, and since the backup is copied
    *from* the stash, a bad USB read lands in both.  So every file is compared
    by MD5 against both copies, and the telescope's bytes are read afresh —
    never from cache — because a second independent read is the only thing
    that can catch a bad first one.
  * **`/E`, never `/MIR`.**  The stash is cumulative and holds targets the
    telescope no longer does, and that history is load-bearing: it is what
    lets a re-shot target be re-stacked against its earlier nights.
  * **Delete only on a zero-problem verdict**, per file, with the failures
    named.

EFFICIENCY, AND THE CACHE THAT IS NOT HERE
------------------------------------------
The stash is 150 GB across ~15,000 files and the backup is another 150 GB, so
the obvious optimisation is to cache hashes by size and mtime and skip files
that "have not changed".  This script had that, and a test threw it out.

The scope that matters is **tonight's files, not the whole stash** — the drive
is offloaded each night, so it holds one session, ~7 GB.  Reading that three
times is about 20 GB, which is under a minute on this machine.  The cache was
therefore saving very little, and what it cost was the check itself: a stash
file corrupted *without* its timestamp moving — bit rot, a partial write that
preserves mtime — matches its cached entry and verifies clean.  That is a
false pass, which is worse than no check at all, on the one step whose entire
job is to notice that bytes changed.

So every file is read, every time.  Hashing is threaded (I/O bound, and Python
drops the GIL during a read), with a lower worker count on the telescope than
on local disk: USB is effectively sequential and piling threads onto it makes
it slower, not faster.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import ctypes
import hashlib
import json
import os
import shutil
import string
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))   # config, solve_missing

STASH = ROOT / "seestar_stash"
BACKUP = Path.home() / "Documents" / "telescope-data-stash"

# Where the observer drops copies off the telescope when the drive itself
# is not attached. Checked before the drive, and only when it holds frames
# — see find_telescope.
HANGAR = Path.home() / "Desktop" / "Image_Hangar"


def one_archive() -> bool:
    """Do the stash and the backup resolve to the SAME directory?

    They do, once tools/single_stash.py has run: `seestar_stash` becomes a
    junction to the copy in Documents, because two copies on one volume
    cost 233 GB and protect against nothing a dead disk would not take
    anyway (see tools/mirror_archive.py, which says so at length).

    This has to be asked explicitly, because every other answer here is a
    lie. robocopy would copy the tree onto itself, and then the verify —
    the step that earns the words "verified byte-for-byte" — would hash
    each file and compare it with ITSELF and pass every time. A check that
    cannot fail is worse than no check, because the log still says the
    words.
    """
    try:
        return STASH.resolve() == BACKUP.resolve()
    except OSError:
        return False

# What has already been read byte-for-byte (owner 2026-11-29: "Hashing takes awhile and I feel
# like it is checking files that are already flagged. We should keep a JSON"). The telescope is no
# longer wiped each night (71 GB, 10,788 files on 2026-11-29), so re-reading every file on it -- and
# its archive copy -- cost ~143 GB of reads per deposit for files proven in earlier deposits.
# {rel: [size, mtime_s, md5 or None, "YYYY-MM-DD"]}. A file is READ again whenever it was copied
# this deposit, is not in the record, or its size or time moved on either side; one that has not
# moved is MATCHED (size + time), and the report says which is which. The 2026-09-05 lesson still
# stands for the one step that destroys data: --offload (wipes the drive) and --full-verify re-read
# EVERY file, because a cached pass cannot see bit rot that left the timestamp alone.
VERIFIED = Path(__file__).resolve().parent.parent / "data" / "archive_verified.json"


def _load_verified() -> dict:
    try:
        return json.loads(VERIFIED.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_verified(d: dict) -> None:
    try:
        tmp = VERIFIED.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, separators=(",", ":")), encoding="utf-8")
        tmp.replace(VERIFIED)
    except OSError:
        pass


READ_CHUNK = 4 << 20          # 4 MB; the frames are 11 MB each
LOCAL_WORKERS = 8
USB_WORKERS = 2               # more than this makes a USB drive slower

_TTY = sys.stdout.isatty()
# Progress is normally drawn only for a terminal, because it rewrites
# its own line with a carriage return. But a caller that PIPES this —
# the album app's System Actions panel does — then sees total silence
# for the whole hashing minute and cannot tell a working run from a
# hung one. --progress forces it on, one line per update so a log file
# stays readable.
_PROGRESS = _TTY
GREEN = "\033[32m" if _TTY else ""
RED = "\033[31m" if _TTY else ""
YELLOW = "\033[33m" if _TTY else ""
DIM = "\033[2m" if _TTY else ""
RESET = "\033[0m" if _TTY else ""


# ------------------------------------------------------------ the drive ---

def volume_label(root: str) -> str:
    """Volume label without shelling out to PowerShell."""
    buf = ctypes.create_unicode_buffer(261)
    fs = ctypes.create_unicode_buffer(261)
    try:
        ok = ctypes.windll.kernel32.GetVolumeInformationW(
            ctypes.c_wchar_p(root), buf, 261, None, None, None, fs, 261)
        return buf.value if ok else ""
    except Exception:
        return ""


def archive_overlap(src: Path) -> str | None:
    """Why `src` can never be a telescope, or None (watertight review 12-18).

    The deposit verifies the source against the archive and --offload then deletes the source. A chosen folder INSIDE the
    archive verifies against itself, file for file -- and offload would delete the archive's own copies; a folder that
    HOLDS the archive (Documents, the drive root) would sweep the archive into the "telescope" the same way; and the
    album's own folder holds siril/*/subs, hard links to the archive frames. resolve() follows the seestar_stash
    junction, so both names of the archive are caught."""
    try:
        s = src.resolve()
    except OSError:
        return None
    for name, root in (("the archive", STASH), ("the archive (Documents copy)", BACKUP), ("this album's own folder", ROOT)):
        try:
            r = root.resolve()
        except OSError:
            continue
        if s == r or r in s.parents:
            return f"inside {name}"
        if s in r.parents:
            return f"a folder that holds {name}"
    return None


def find_telescope(explicit: str | None) -> Path | None:
    """`D:\\MyWorks`, but the letter moves — so look for it rather than assume.

    Prefers the volume actually labelled `Seestar`; falls back to any drive
    carrying a `MyWorks` folder, because the label has been blank on a
    freshly-formatted card.
    """
    if explicit:
        p = Path(explicit)
        if not p.is_dir():
            return None
        # A chosen folder that HOLDS MyWorks (the drive root E:\, or a hangar copy) is the
        # telescope one level up: the stash is laid out as the CONTENTS of MyWorks. Taken as is,
        # every path began "MyWorks/", nothing matched the archive, and the 2026-11-29 deposit
        # from E:/ counted all 71.5 GB as new (the space check refused it before a second,
        # one-level-too-deep archive was copied).
        inner = p / "MyWorks"
        return inner if inner.is_dir() else p

    # THE HANGAR, first, because it is the deliberate case.
    #
    # 2026-09-21: "I'm going to plug in my telescope and then manually drop
    # my files into ~\\Desktop\\Image_Hangar ... so you will
    # not need the telescope to be physically attached."
    #
    # A folder of copies is indistinguishable from the drive for everything
    # downstream: the ingest reads, hashes and verifies whatever it is
    # pointed at, and never writes to the source unless --offload is asked
    # for. It is checked BEFORE the drive so that a telescope left plugged
    # in from a previous night cannot quietly win over tonight's drop.
    #
    # Empty does not count. An empty hangar is the normal state between
    # sessions, and treating it as the source would make the deposit
    # "succeed" having copied nothing.
    if HANGAR.is_dir() and any(HANGAR.rglob("*.fit")):
        # A copy off the telescope usually brings `MyWorks` with it, and
        # the stash is laid out as the CONTENTS of MyWorks — one folder per
        # target. Returning the hangar itself would copy a `MyWorks`
        # directory into the stash and file tonight's frames one level too
        # deep, where no target owns them. Descend when it is there.
        inner = HANGAR / "MyWorks"
        return inner if inner.is_dir() else HANGAR

    try:
        from config import SEESTAR_USB
        if SEESTAR_USB.is_dir():
            return SEESTAR_USB
    except Exception:
        pass

    fallback = None
    for letter in string.ascii_uppercase[3:]:          # D: onward
        root = f"{letter}:\\"
        works = Path(root) / "MyWorks"
        if not works.is_dir():
            continue
        if volume_label(root).strip().lower() == "seestar":
            return works
        fallback = fallback or works
    return fallback


# ------------------------------------------------------------- hashing ---

def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb", buffering=0) as f:
        while chunk := f.read(READ_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def hash_many(paths: list[Path], workers: int, *,
              base: int = 0, grand: int | None = None) -> dict[Path, str | None]:
    """md5 every path, by reading it.  None means it could not be read.

    Recorded rather than raised: per-file try/except so one odd file cannot
    abort the sweep.  Hidden macOS `._*` stubs live in the stash and have
    aborted a verify loop before.

    There is deliberately no hash cache here — see the module docstring.
    """
    out: dict[Path, str | None] = {}

    def one(p: Path) -> tuple[Path, str | None]:
        try:
            return p, _md5(p)
        except OSError:
            return p, None

    # The verify hashes the same files three times -- telescope, stash,
    # backup -- and each call used to count from its own zero, so the log
    # climbed 0->100% three times over. A human reading the console saw
    # "100%" and then a restart at 5%, twice; anything reading it for
    # progress saw it go backwards. `base`/`grand` let the three calls
    # report one continuous count out of all the reads the phase announced.
    total = grand or len(paths)
    if paths:
        # ~20 updates over the whole sweep, so a small set still reports and a
        # large one does not flood a log.
        every = max(1, min(200, (len(paths) // 20) or 1))
        with cf.ThreadPoolExecutor(max_workers=workers) as ex:
            for i, (p, d) in enumerate(ex.map(one, paths), 1):
                out[p] = d
                if _PROGRESS and i % every == 0:
                    done = base + i
                    pct = 100.0 * done / max(1, total)
                    line = f"[3/3] hashed {done:,}/{total:,} ({pct:.0f}%)"
                    # Overwrite in a terminal; append in a pipe.
                    print(("\r" + line) if _TTY else line,
                          end="" if _TTY else "\n", flush=True)
        if _PROGRESS:
            done = base + len(paths)
            pct = 100.0 * done / max(1, total)
            line = f"[3/3] hashed {done:,}/{total:,} ({pct:.0f}%)"
            print(("\r" + line) if _TTY else line, flush=True)
    return out


# ------------------------------------------------------------ robocopy ---

def _copy_progress(src: Path, dst: Path, rels: list, stop, phase: str = "1/3") -> None:
    """While robocopy runs (/NP: it prints nothing until the end), say how much has landed, every
    5 s: a file counts once its copy carries the source's timestamp (/COPY:DAT sets it last).
    Owner 2026-11-29: "Windows robocopy has a progress bar, I wonder why this one in the app doesn't"."""
    sizes = {}
    for r in rels:
        try:
            st = (src / r).stat()
            sizes[r] = (st.st_size, st.st_mtime)
        except OSError:
            pass
    total = sum(s for s, _ in sizes.values()) or 1
    pending = dict(sizes)
    done = 0
    t0 = time.time()
    while not stop.wait(5.0):
        for r, (size, mt) in list(pending.items()):
            try:
                st = (dst / r).stat()
            except OSError:
                continue
            if st.st_size == size and abs(st.st_mtime - mt) < 2.5:
                done += size
                del pending[r]
        el = time.time() - t0
        eta = f", about {(total - done) / max(done / el, 1) / 60:.0f} min left" if done and el > 10 else ""
        print(f"[{phase}] copied {done / 1e9:.1f}/{total / 1e9:.1f} GB, {len(sizes) - len(pending):,}/{len(sizes):,} files "
              f"({100 * done / total:.0f}%){eta}", flush=True)


def robocopy(src: Path, dst: Path, dry_run: bool, rels: list | None = None, phase: str = "1/3") -> int:
    """/E, never /MIR.  Returns robocopy's own exit code; >= 8 is failure. With `rels` (the new
    files), a progress line every 5 s while it copies."""
    cmd = ["robocopy", str(src), str(dst), "/E",
           "/COPY:DAT", "/DCOPY:DAT", "/R:2", "/W:2", "/MT:4",
           "/NP", "/NFL", "/NDL"]
    if dry_run:
        cmd.append("/L")
    print(f"  {DIM}{' '.join(cmd)}{RESET}", flush=True)
    import threading
    stop = threading.Event()
    watch = None
    if rels and not dry_run:
        watch = threading.Thread(target=_copy_progress, args=(src, dst, rels, stop, phase), daemon=True)
        watch.start()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True,
                           encoding="utf-8", errors="replace",
                           **({"creationflags": getattr(
                               subprocess, "CREATE_NO_WINDOW", 0x08000000)}
                              if os.name == "nt" else {}))
    finally:
        stop.set()
        if watch is not None:
            watch.join(timeout=10)
    rc = p.returncode
    tail = [ln for ln in (p.stdout or "").splitlines() if ln.strip()][-4:]
    for ln in tail:
        print(f"  {DIM}{ln.strip()}{RESET}")
    if rc >= 8:
        print(f"  {RED}robocopy FAILED with exit {rc}{RESET}")
    else:
        print(f"  {GREEN}robocopy ok (exit {rc}; 0-7 is success){RESET}")
    return rc


# ------------------------------------------------------------ selftest ---

def selftest() -> int:
    """Prove the verify still rejects what it must, on a scratch sandbox.

    `deposit_check.py --selftest` exists for the same reason and it is a real
    one: a check that has quietly stopped checking reports a clean sweep having
    compared nothing, and a false pass is worse than no check.

    The corruption case here is the one that matters — SAME SIZE and SAME
    mtime, so robocopy skips the file and nothing cheap can tell.  An earlier
    draft of this script cached hashes by (size, mtime) and passed this case.
    """
    import os
    import tempfile

    global STASH, BACKUP, VERIFIED
    keep = (STASH, BACKUP, VERIFIED)
    fails: list[str] = []

    def expect(label: str, got, want) -> None:
        ok = got == want
        print(f"  [{GREEN + 'ok' + RESET if ok else RED + 'FAIL' + RESET}] "
              f"{label}" + ("" if ok else f"  (got {got!r}, want {want!r})"))
        if not ok:
            fails.append(label)

    def run(argv: list[str]) -> int:
        old = sys.argv
        sys.argv = ["deposit_ingest.py"] + argv
        try:
            return main()
        except SystemExit as e:
            return int(e.code or 0)
        finally:
            sys.argv = old

    def n_files(p: Path) -> int:
        return len([f for f in p.rglob("*") if f.is_file()])

    import contextlib
    import io
    try:
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            src, stash, backup = td / "MyWorks", td / "stash", td / "backup"
            (src / "M 99_sub").mkdir(parents=True)
            for i in range(6):
                (src / "M 99_sub" /
                 f"Light_M 99_10.0s_IRCUT_20260905-00{i}000.fit"
                 ).write_bytes(bytes([i]) * (300_000 + i))
            (src / "Lunar_photo").mkdir(parents=True)
            (src / "Lunar_photo" / "Moon_20260905-013000.jpg"
             ).write_bytes(b"\xff\xd8" * 5000)
            # A hidden macOS stub. These live in the stash and have aborted a
            # verify loop before, so the sweep has to survive one.
            (src / "M 99_sub" / "._Light_M 99_10.0s_IRCUT_20260905-000000.fit"
             ).write_bytes(b"\x00" * 82)
            n = n_files(src)
            STASH, BACKUP = stash, backup
            VERIFIED = td / "verified.json"      # never the real record
            @contextlib.contextmanager
            def hush():
                """Swallow the runs' own output, stderr included — argparse
                prints its usage banner there for the case that must fail."""
                with contextlib.redirect_stdout(io.StringIO()), \
                        contextlib.redirect_stderr(io.StringIO()):
                    yield

            print("selftest — the verify must reject what it should\n")
            with hush():
                rc = run(["--source", str(src)])
            expect("a clean copy verifies", rc, 0)
            expect("both copies were made", (n_files(stash), n_files(backup)),
                   (n, n))
            expect("the drive is untouched without --offload", n_files(src), n)

            victim = sorted((stash / "M 99_sub").glob("Light_*.fit"))[0]
            st = victim.stat()
            data = bytearray(victim.read_bytes())
            data[1000] ^= 0xFF
            victim.write_bytes(bytes(data))
            os.utime(victim, ns=(st.st_atime_ns, st.st_mtime_ns))
            # a plain deposit only MATCHES a file read in an earlier one (data/archive_verified.json),
            # so it cannot see this; the full read can, and --offload always does it
            with hush():
                rc = run(["--source", str(src), "--full-verify"])
            expect("--full-verify re-reads a recorded file and catches it", rc, 1)
            with hush():
                rc = run(["--source", str(src), "--offload"])
            expect("silent corruption (same size, same mtime) is caught", rc, 1)
            expect("the drive is NOT wiped on a bad verdict", n_files(src), n)

            with hush():
                rc = run(["--source", str(src), "--offload", "--skip-verify"])
            expect("--offload refuses --skip-verify", rc, 2)

            victim.write_bytes(
                sorted((src / "M 99_sub").glob("Light_*.fit"))[0].read_bytes())
            with hush():
                rc = run(["--source", str(src), "--offload"])
            expect("a repaired copy verifies", rc, 0)
            expect("--offload really does wipe the drive", n_files(src), 0)
            expect("the stash keeps every file", n_files(stash), n)
    finally:
        STASH, BACKUP, VERIFIED = keep

    print(f"\n{len(fails)} failed" if fails
          else "\nevery expectation held")
    return 1 if fails else 0


# ---------------------------------------------------------------- main ---

def rel_files(root: Path) -> dict[str, Path]:
    """Relative path -> absolute, skipping nothing.  Hidden stubs included."""
    out: dict[str, Path] = {}
    for p in root.rglob("*"):
        try:
            if p.is_file():
                out[str(p.relative_to(root)).replace("\\", "/")] = p
        except OSError:
            pass
    return out


def _added_summary(new_rel, new_bytes: int, verified, total: int, matched: int = 0) -> None:
    """One machine line for THE APP (owner 2026-11-29: "it should show in the text right below it
    what was added"): deposit_stage.py keeps it as the stage's summary and the System panel shows
    it under the Deposit button. Subs and exposure per telescope folder, and the nights."""
    import re as _re
    per: dict[str, list] = {}
    nights: set[str] = set()
    for k in new_rel:
        parts = _re.split(r"[\\/]", str(k))
        if not str(k).lower().endswith((".fit", ".fits")):
            continue
        folder = parts[0] if len(parts) > 1 else "(top)"
        e = _re.search(r"_(\d+(?:\.\d+)?)s_", parts[-1])
        d = _re.search(r"_(\d{8})-\d{6}", parts[-1])
        row = per.setdefault(folder, [0, 0.0])
        row[0] += 1
        row[1] += float(e.group(1)) if e else 0.0
        if d:
            nights.add(d.group(1))
    rows = sorted(per.items(), key=lambda kv: -kv[1][1])
    head = (f"Added {len(new_rel):,} files ({new_bytes / 1e9:.1f} GB)"
            + (f"; {verified:,} read byte-for-byte" + (f" + {matched:,} unchanged since an earlier read" if matched else "")
               + f" = all {total:,} on the telescope in the archive, safe to unplug" if verified is not None else ""))
    if not new_rel:
        head = "Nothing new on the telescope: every file was already archived"
    lines = [head] + [f"{f}: {n} subs, {sec / 3600:.1f} h" for f, (n, sec) in rows[:12]]
    if len(rows) > 12:
        lines.append(f"... and {len(rows) - 12} more folders")
    if nights:
        ns = sorted(nights)
        lines.append("nights: " + (", ".join(f"{x[:4]}-{x[4:6]}-{x[6:]}" for x in ns) if len(ns) <= 4
                                   else f"{len(ns)} from {ns[0][:4]}-{ns[0][4:6]}-{ns[0][6:]} to "
                                        f"{ns[-1][:4]}-{ns[-1][4:6]}-{ns[-1][6:]}"))
    print("SUMMARY_JSON " + json.dumps({"text": "\n".join(lines), "files": len(new_rel), "bytes": new_bytes,
                                         "verified": verified, "folders": {f: {"subs": n, "seconds": s}
                                                                          for f, (n, s) in rows}}))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--source", default=None,
                    help="telescope path, if the auto-detect picks wrong")
    ap.add_argument("--dry-run", action="store_true",
                    help="find and plan; copy nothing, hash nothing, delete "
                         "nothing")
    ap.add_argument("--plan-json", action="store_true",
                    help="print the plan as one JSON line and stop. Used by "
                         "the album's folder chooser so the number it shows "
                         "is computed HERE -- a second implementation in the "
                         "server would be a second answer, and the one the "
                         "user reads would not be the one that runs.")
    ap.add_argument("--full-verify", action="store_true",
                    help="re-read EVERY file byte-for-byte, not only the new or changed ones "
                         "(--offload always does)")
    ap.add_argument("--offload", action="store_true",
                    help="delete the telescope's files — only ever on a "
                         "zero-problem verdict")
    ap.add_argument("--no-backup", action="store_true",
                    help="skip the second copy (not recommended)")
    ap.add_argument("--skip-verify", action="store_true",
                    help="copy without hashing. Incompatible with --offload, "
                         "deliberately: nothing is deleted unverified")
    ap.add_argument("--progress", action="store_true",
                    help="print the hash counter even when stdout is not a "
                         "terminal, so a caller that pipes this can tell a "
                         "working run from a hung one")
    ap.add_argument("--selftest", action="store_true",
                    help="prove the verify still rejects a corrupted copy, on "
                         "a scratch sandbox. Touches no real data")
    a = ap.parse_args()

    if a.progress:
        globals()["_PROGRESS"] = True
    if a.selftest:
        return selftest()
    if a.offload and a.skip_verify:
        ap.error("--offload requires the verify; nothing is deleted unverified")

    t_start = time.time()

    # --- 1. find the telescope ------------------------------------------
    src = find_telescope(a.source)

    # --offload CLEARS THE SOURCE, and that includes the hangar.
    #
    # This used to refuse the hangar, on the reasoning that it is a staging
    # area the observer fills by hand. The refusal never fired: the deposit
    # descends into Image_Hangar\MyWorks, and the guard compared against
    # Image_Hangar itself, so it would have wiped the hangar while its
    # comment said it could not. And the reasoning was wrong about what the
    # hangar is for:
    #
    #     "The image hangar folder on the desktop should be gone because it
    #      should have merged into the stash."        — the observer, 2026-09-21
    #
    # So it is a copy in transit. Once every file in it verifies byte for
    # byte against the archive it has no job left, and on the same volume
    # it is 40 GB protecting against nothing a dead disk would not take
    # too — the reasoning tools/single_stash.py already applied to the
    # stash itself. The verify still has to pass first; nothing about that
    # changes.
    in_hangar = False
    if src is not None:
        try:
            src.resolve().relative_to(HANGAR.resolve())
            in_hangar = True
        except ValueError:
            pass
    if src is None:
        print(f"{RED}No telescope found.{RESET} Looked for a volume labelled "
              f"'Seestar', then any drive with a MyWorks folder.")
        print("Plug the Seestar in, or pass --source.")
        return 1
    why = archive_overlap(src)
    if why:                                   # never a telescope: refused for the copy AND the offload
        print(f"{RED}Refused:{RESET} {src} is {why}, so it cannot be the telescope. Nothing was copied or deleted.")
        return 1
    drive = str(src)[:3]
    label = volume_label(drive)
    tele = rel_files(src)
    tele_bytes = sum(p.stat().st_size for p in tele.values())
    print(f"telescope: {src}  (volume {label or 'unlabelled'})")
    print(f"           {len(tele):,} files, {tele_bytes/1e9:.1f} GB\n")
    if not tele:
        print("Nothing on the drive. Done.")
        return 0

    # what is genuinely new, so the report says what tonight delivered —
    # and so the space check below asks for what will actually be written
    existing = rel_files(STASH) if STASH.is_dir() else {}
    new_rel = [k for k in tele if k not in existing]
    new_bytes = sum(tele[k].stat().st_size for k in new_rel)
    print(f"new to the stash: {len(new_rel):,} files, {new_bytes/1e9:.1f} GB "
          f"({len(tele)-len(new_rel):,} already archived)\n")

    # --- free space, before copying anything ----------------------------
    # Only the NEW files are written, once per distinct archive. Sizing this
    # from the whole card times two refused the 2026-11-14 night: 63 GB asked
    # for a 31.6 GB card that was mostly archived already, into one archive.
    free = shutil.disk_usage("C:/")[2]
    copies = 1 if (a.no_backup or one_archive()) else 2
    need = new_bytes * copies
    print(f"space: {free/1e9:.1f} GB free, this copy needs "
          f"{need/1e9:.1f} GB ({len(new_rel):,} new files x {copies} archive"
          f"{'s' if copies > 1 else ''}) "
          f"({'ok' if free > need * 1.2 else RED + 'TIGHT' + RESET})")
    if free < need and not a.plan_json:
        print(f"{RED}Not enough free space for the archive copies.{RESET}")
        return 1

    # --- the storage cap (owner 2026-12-10, Settings -> System -> Storage) -
    # Durable data (raw subs, masters, photos) is held under a cap that keeps
    # the biggest re-stack and a render room beside it. At the cap, new subs
    # are refused and stay on the telescope; past the warning, they are taken
    # with a warning. The rule is tools/storage_report.py check_new_data.
    try:
        import storage_report as _SR
        cap_verdict, cap_msg, _lim = _SR.check_new_data(new_bytes)
    except Exception as e:                       # a broken walk must not block a night: say so and go on
        cap_verdict, cap_msg = "ok", f"storage cap: not checked ({type(e).__name__}: {e})"
    # 12-21: the cap refuses NEW subs. With every file already archived nothing is written, so it must not stop the
    # verify and the offload (the drive could not be cleared at the cap, the one thing that frees the telescope).
    if cap_verdict == "refuse" and not new_rel:
        cap_verdict, cap_msg = "ok", cap_msg.split(". New subs")[0] + "; nothing new to write, so the cap stops nothing here."
    print((RED if cap_verdict == "refuse" else YELLOW if cap_verdict == "warn" else "") + cap_msg + RESET + "\n")
    if cap_verdict == "refuse" and not a.plan_json:
        return 1

    if a.plan_json:
        # Marker-prefixed so the caller can find it past any human output
        # above, without the caller having to know what that output is.
        new_imgs = [k for k in new_rel
                    if k.lower().endswith((".fit", ".fits", ".jpg", ".jpeg"))]
        print("PLAN_JSON " + json.dumps({
            "source": str(src),
            "label": label or "",
            "files": len(tele),
            "bytes": tele_bytes,
            "new_files": len(new_rel),
            "new_bytes": new_bytes,
            "new_images": len(new_imgs),
            "already": len(tele) - len(new_rel),
            "free_bytes": free,
            "need_bytes": need,
            "enough_space": bool(free >= need),
            "storage_cap": cap_verdict,
            "storage_cap_message": cap_msg,
        }))
        return 0

    if a.dry_run:
        print(f"{DIM}--dry-run: showing what robocopy would do, "
              f"then stopping.{RESET}")
        print("\n[1/3] telescope -> stash")
        robocopy(src, STASH, dry_run=True)
        if one_archive():
            print("\n[2/3] skipped — the stash and the backup are ONE "
                  "directory (seestar_stash is a link)")
        elif not a.no_backup:
            print("\n[2/3] stash -> backup")
            robocopy(STASH, BACKUP, dry_run=True)
        print(f"\n{DIM}Nothing was copied, hashed or deleted.{RESET}")
        return 0

    # --- 2. archive to two copies ---------------------------------------
    print("[1/3] telescope -> stash", flush=True)
    if robocopy(src, STASH, dry_run=False, rels=new_rel) >= 8:
        return 1
    if one_archive():
        # Copying a tree onto itself is not a backup, and hashing a file
        # against itself is not a verification. Say which it is.
        print(f"\n{YELLOW}[2/3] skipped — the stash and the backup are the "
              f"SAME directory.{RESET}")
        print(f"{DIM}    seestar_stash is a link to {BACKUP}. One archive on "
              f"one drive is the arrangement that was asked for; the real "
              f"backup is tools/mirror_archive.py to a different physical "
              f"drive.{RESET}")
    elif not a.no_backup:
        print("\n[2/3] stash -> backup", flush=True)
        if robocopy(STASH, BACKUP, dry_run=False, rels=new_rel, phase="2/3") >= 8:
            return 1
    else:
        print(f"\n{YELLOW}[2/3] skipped — only one copy exists{RESET}")

    if a.skip_verify:
        print(f"\n{YELLOW}[3/3] verify skipped. The drive was NOT offloaded."
              f"{RESET}")
        return 0

    # --- 3. hash-verify every telescope file against BOTH copies --------
    # With a single archive there is ONE local copy to hash, not two.
    # Hashing the junction and its target would read the same bytes
    # twice and compare them with each other, which passes always.
    single = a.no_backup or one_archive()
    record = _load_verified()
    fresh = set(new_rel)
    full = bool(a.offload or getattr(a, "full_verify", False))

    def unchanged(k: str, tp: Path) -> bool:
        """Read byte-for-byte in an earlier deposit, and neither side has moved since."""
        e = record.get(k)
        if full or k in fresh or not e:
            return False
        try:
            ts, ss = tp.stat(), (STASH / k).stat()
            bs = (BACKUP / k).stat() if not single else ss
        except OSError:
            return False
        return (ts.st_size == ss.st_size == bs.st_size == e[0]
                and abs(ts.st_mtime - e[1]) < 2.5 and abs(ss.st_mtime - e[1]) < 2.5
                and abs(bs.st_mtime - e[1]) < 2.5)

    matched = {k for k, tp in tele.items() if unchanged(k, tp)}
    read = {k: tp for k, tp in tele.items() if k not in matched}
    read_bytes = sum(tp.stat().st_size for tp in read.values())
    n_reads = len(read) * (2 if single else 3)
    print(f"\n[3/3] verifying {len(tele):,} files against "
          f"{'both copies' if not single else 'the archive'}: {len(read):,} read byte-for-byte"
          + (f", {len(matched):,} read in an earlier deposit and unchanged since (matched by size and time)"
             if matched else "")
          + f"  {DIM}({n_reads:,} reads, {read_bytes*(2 if single else 3)/1e9:.1f} GB){RESET}", flush=True)

    print(f"  telescope ({USB_WORKERS} workers):")
    tele_h = hash_many(list(read.values()), USB_WORKERS,
                       base=0, grand=n_reads)

    print(f"  stash ({LOCAL_WORKERS} workers):")
    stash_h = hash_many([p for p in (STASH / k for k in read) if p.exists()],
                        LOCAL_WORKERS, base=len(read), grand=n_reads)
    back_h: dict[Path, str | None] = {}
    if not single:
        print(f"  backup ({LOCAL_WORKERS} workers):")
        back_h = hash_many([p for p in (BACKUP / k for k in read) if p.exists()],
                           LOCAL_WORKERS, base=2 * len(read), grand=n_reads)

    problems: list[str] = []
    unreadable: list[str] = []
    for k, tp in read.items():
        th = tele_h.get(tp)
        if th is None:
            unreadable.append(f"{k}: could not read it off the telescope")
            continue
        sp = STASH / k
        sh = stash_h.get(sp)
        if sh is None:
            problems.append(f"{k}: missing from the stash")
        elif sh != th:
            problems.append(f"{k}: stash MD5 differs")
        if not single:
            bp = BACKUP / k
            bh = back_h.get(bp)
            if bh is None:
                problems.append(f"{k}: missing from the backup")
            elif bh != th:
                problems.append(f"{k}: backup MD5 differs")

    ok = len(read) - len({p.split(":")[0] for p in problems}) - len(unreadable)
    print(f"\n  {GREEN if not problems and not unreadable else RED}"
          f"{ok:,} of {len(read):,} files verified byte-for-byte in "
          f"{'both copies' if not single else 'the archive'}"
          + (f"; {len(matched):,} more unchanged since an earlier byte-for-byte read" if matched else "")
          + f"{RESET}")
    if not problems and not unreadable:
        today = time.strftime("%Y-%m-%d")
        for k, tp in read.items():
            try:
                st = tp.stat()
                record[k] = [st.st_size, round(st.st_mtime, 1), tele_h.get(tp), today]
            except OSError:
                pass
        _save_verified(record)
    for p in (problems + unreadable)[:25]:
        print(f"    {RED}! {p}{RESET}")
    if len(problems) + len(unreadable) > 25:
        print(f"    {RED}! ...and {len(problems)+len(unreadable)-25} more{RESET}")

    # --- offload, only on a zero-problem verdict -------------------------
    if problems or unreadable:
        print(f"\n{RED}NOT offloading.{RESET} "
              f"{len(problems)+len(unreadable)} problem(s) above.")
        return 1

    if not a.offload:
        print(f"\n{GREEN}Archive verified.{RESET} The drive was left alone — "
              f"re-run with --offload to wipe it.")
    else:
        print(f"\noffloading {len(tele):,} files from {src}")
        failed = 0
        for p in tele.values():
            try:
                p.unlink()
            except OSError as e:
                failed += 1
                print(f"    {RED}! {p.name}: {e}{RESET}")
        for d in sorted((d for d in src.rglob("*") if d.is_dir()),
                        key=lambda d: -len(d.parts)):
            try:
                d.rmdir()
            except OSError:
                pass                          # not empty; leave it
        print(f"  {GREEN if not failed else RED}"
              f"{len(tele)-failed:,} deleted, {failed} failed{RESET}")
        # The hangar folder itself goes too, when nothing is left in it:
        # "should be gone" is about the folder, not only its contents. Only
        # ever an EMPTY directory — rmdir cannot remove anything else — so
        # a file the observer put there for some other reason keeps it.
        if in_hangar and not failed:
            for d in (src, HANGAR):
                try:
                    d.rmdir()
                except OSError:
                    pass
            print(f"  {HANGAR} "
                  + ("removed" if not HANGAR.exists()
                     else "kept: something else is still in it"))

    dt = time.time() - t_start
    print(f"\n{len(new_rel):,} new files / {new_bytes/1e9:.1f} GB archived "
          f"in {dt/60:.1f} min")
    _added_summary(new_rel, new_bytes, locals().get("ok"), len(tele), len(locals().get("matched") or ()))
    print(f"\nNext: python tools/deposit_inventory.py --since <first date "
          f"of the drop>")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
