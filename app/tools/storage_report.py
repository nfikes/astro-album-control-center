"""Storage headline report — how much disk the astrophotography system uses.

Walks the app folder and the telescope archive, counts every file **once**
by (st_dev, st_ino) so hard links (the experiments link archive frames) and
the archive junction are not double-counted, groups the bytes by top-level
folder, and records the drive's live capacity.

    python tools/storage_report.py [--selftest] [--lock PATH]

Writes data/storage.json (git-ignored, indent=1). Reads names and sizes only:
no file inside either tree is opened. Prints `@@WL <pct> <message>` progress
lines, which the server's background launcher ignores.

The archive path is the one the app's `seestar_stash` junction points at. It
is listed as its own root so the archive's target folders are useful groups
rather than one opaque "seestar_stash" line in the tooltip.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import stat as stat_mod
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "storage.json"
ARCHIVE = ROOT / "seestar_stash"            # the user's library holds the telescope's files itself
CACHE_MAX_AGE_S = 6 * 60 * 60
TOP_FOLDERS = 8

# ── The storage cap (owner 2026-12-10: "set that limit up in the system ... have the cap limit and the warn limit") ──
# Only DURABLE data counts against the cap: raw subs (the only copy), masters, photos and the app itself. Scratch
# (experiments, work folders, the app's run cache) regenerates and is cleared when a stack needs the room, so it
# never blocks a night. The automatic cap is recomputed on every walk:
#   usable = disk - everything that is not astro - OS_RESERVE
#   cap    = usable - the biggest target's re-stack scratch - RENDER_ROOM      (rounded to 10 GB)
#   warn   = cap - WARN_BELOW_CAP
# so the biggest re-stack plus a render always fit beside the durable data. The cap falls as the big targets grow
# (every sub adds ~8.7x its size to its own re-stack) and rises when non-astro files leave the drive. A fixed cap
# or warning from Settings (data/storage_limits.json, per machine) replaces the automatic one.
OS_RESERVE = 50e9
RENDER_ROOM = 30e9                 # the app's run cache budget (tools/run_pipeline.py CACHE_BUDGET) + one render
WARN_BELOW_CAP = 50e9
SCRATCH_PER_SUB_BYTE = 8.7         # pipeline/pipelines.py SCRATCH_PER_SUB_BYTE["drizzle"], measured
LIMITS = ROOT / "data" / "storage_limits.json"
DURABLE = ("raw subs", "masters", "photos & app")

_REPARSE = getattr(stat_mod, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)


_QUIET = False                     # check_new_data: the walk's @@WL lines must not drive a deposit's progress bar


def _say(msg: str) -> None:
    if not _QUIET:
        print(msg, flush=True)


def _is_reparse(st) -> bool:
    """True for a junction / symlink: never descend into one (loops, archive twice)."""
    return bool(getattr(st, "st_file_attributes", 0) & _REPARSE)


def _group(prefix: str, top: str, root_group: str) -> str:
    return root_group if not top else prefix + top


def classify(prefix: str, rel: tuple) -> str:
    """Which part of the budget a file belongs to, from its path under its root."""
    if prefix:                                          # the telescope archive
        return "raw subs"
    if rel and rel[0] == "siril" and len(rel) >= 4:
        return "raw subs" if rel[2] == "subs" else "masters" if rel[2] == "output" else "scratch"
    if rel and rel[0] in ("experiments", "disposal"):
        return "scratch"
    return "photos & app"


def walk_tree(root: Path, prefix: str, root_group: str, seen: set,
              groups: dict, counter: dict, classes: dict | None = None, subs: dict | None = None) -> None:
    """Walk `root` without following reparse points.

    Every file is counted once for the whole run, keyed by (st_dev, st_ino).
    `groups` maps a display name -> {"bytes": int, "files": int}. `counter`
    carries the running totals and the last progress print.
    """
    stack: list[tuple[str, str]] = [(str(root), "")]
    while stack:
        dirpath, top = stack.pop()
        try:
            with os.scandir(dirpath) as it:
                entries = list(it)
        except OSError:
            counter["skipped"] += 1
            continue
        for entry in entries:
            try:
                st = entry.stat(follow_symlinks=False)
            except OSError:
                counter["skipped"] += 1
                continue
            if entry.is_dir(follow_symlinks=False):
                if _is_reparse(st):
                    continue
                stack.append((entry.path, top or entry.name))
                continue
            if not entry.is_file(follow_symlinks=False):
                continue
            # DirEntry.stat() returns st_dev/st_ino = 0 on this Windows
            # filesystem, which would make every file look like one inode.
            # os.stat() has the real identity (and hard links share it).
            if not getattr(st, "st_ino", 0):
                try:
                    st = os.stat(entry.path, follow_symlinks=False)
                except OSError:
                    counter["skipped"] += 1
                    continue
            rel = Path(os.path.relpath(entry.path, root)).parts
            if subs is not None and not prefix and len(rel) == 4 and rel[0] == "siril" and rel[2] == "subs" \
                    and rel[3].lower().endswith(".fit"):
                subs[rel[1]] = subs.get(rel[1], 0) + int(st.st_size)    # before the inode check: a linked sub
            key = (getattr(st, "st_dev", 0), getattr(st, "st_ino", 0))  # still sizes its target's re-stack
            if key in seen:
                continue
            seen.add(key)
            name = _group(prefix, top, root_group)
            g = groups.setdefault(name, {"bytes": 0, "files": 0})
            g["bytes"] += int(st.st_size)
            g["files"] += 1
            if classes is not None:
                c = classify(prefix, rel)
                classes[c] = classes.get(c, 0) + int(st.st_size)
            counter["files"] += 1
            counter["bytes"] += int(st.st_size)
            now = time.monotonic()
            if now - counter["last_print"] >= 2.0:
                counter["last_print"] = now
                # The number of files is not known in advance. Approach 95 %
                # smoothly (a million-file archive never sticks at 99 %).
                pct = 5.0 + 90.0 * (1.0 - pow(2.718281828, -counter["files"] / 200000.0))
                _say(f"@@WL {min(95.0, pct):.1f} {counter['files']} files · "
                     f"{counter['bytes'] / 1e12:.2f} TB · {os.path.basename(dirpath) or dirpath}")


def _roots() -> list[tuple[Path, str, str]]:
    """(root, group prefix, group for files directly in root). The archive is walked FIRST: a sub hard-linked into
    siril/ or experiments/ is counted once, and it must count as the archive's (raw), not as the scratch it is
    linked into."""
    out = [(ROOT, "", "(repo root)")]
    archive = ARCHIVE
    try:
        junction = ROOT / "seestar_stash"
        if junction.exists() and junction.resolve() != junction:
            archive = junction.resolve()
    except OSError:
        pass
    if archive.exists():
        out.insert(0, (archive, "seestar_stash/", "seestar_stash"))
    return out


def budget(disk: dict, astro_bytes: int, classes: dict, subs: dict) -> dict:
    """The automatic cap and warning, from one walk (see the constants above)."""
    non_astro = max(0, int(disk.get("used_bytes", 0)) - astro_bytes)
    usable = int(disk.get("total_bytes", 0)) - non_astro - OS_RESERVE
    tid, sb = max(subs.items(), key=lambda kv: kv[1], default=("", 0))
    restack = sb * SCRATCH_PER_SUB_BYTE
    cap = max(0.0, round((usable - restack - RENDER_ROOM) / 10e9) * 10e9)
    return {
        "classes": {k: int(classes.get(k, 0)) for k in (*DURABLE, "scratch")},
        "durable_bytes": int(sum(classes.get(k, 0) for k in DURABLE)),
        "scratch_bytes": int(classes.get("scratch", 0)),
        "non_astro_bytes": int(non_astro),
        "usable_bytes": int(usable),
        "restack": {"target": tid, "subs_bytes": int(sb), "scratch_bytes": int(restack)},
        "render_room_bytes": int(RENDER_ROOM),
        "os_reserve_bytes": int(OS_RESERVE),
        "auto_cap_bytes": int(cap),
        "auto_warn_bytes": int(max(0.0, cap - WARN_BELOW_CAP)),
    }


def saved_limits() -> dict:
    """The owner's fixed values from Settings, in GB; None = automatic."""
    try:
        d = json.loads(LIMITS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        d = {}
    pos = lambda v: float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 else None
    return {"cap_gb": pos(d.get("cap_gb")), "warn_gb": pos(d.get("warn_gb"))}


def save_limits(cap_gb, warn_gb) -> dict:
    pos = lambda v: float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 else None
    d = {"cap_gb": pos(cap_gb), "warn_gb": pos(warn_gb), "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S")}
    tmp = LIMITS.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(d, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, LIMITS)
    return d


def limits(report: dict | None = None) -> dict:
    """The cap and warning in force, and where the durable data stands against them."""
    if report is None:
        try:
            report = json.loads(OUT.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            report = {}
    b = report.get("budget") or {}
    s = saved_limits()
    auto_cap, auto_warn = b.get("auto_cap_bytes"), b.get("auto_warn_bytes")
    cap = s["cap_gb"] * 1e9 if s["cap_gb"] else auto_cap
    if s["warn_gb"]:
        warn = s["warn_gb"] * 1e9
    elif s["cap_gb"]:
        warn = max(0.0, cap - WARN_BELOW_CAP)
    else:
        warn = auto_warn
    if cap is not None and warn is not None:
        warn = min(warn, cap)
    dur = b.get("durable_bytes")
    state = "unknown" if dur is None or cap is None else \
        "cap" if dur >= cap else "warn" if warn is not None and dur >= warn else "ok"
    return {"cap_bytes": cap, "warn_bytes": warn, "cap_fixed": bool(s["cap_gb"]), "warn_fixed": bool(s["warn_gb"]),
            "auto_cap_bytes": auto_cap, "auto_warn_bytes": auto_warn, "durable_bytes": dur, "state": state}


def check_new_data(new_bytes: int = 0) -> tuple[str, str, dict]:
    """Before new subs are written: walk now (seconds) and judge them against the cap.
    "refuse" when the durable data is already at the cap; "warn" when this night reaches the warning; else "ok".
    A night that starts under the cap is taken whole even if it crosses it: the next one is refused."""
    global _QUIET
    _QUIET = True
    try:
        lim = limits(write_report())
    finally:
        _QUIET = False
    dur, cap, warn = lim["durable_bytes"], lim["cap_bytes"], lim["warn_bytes"]
    if dur is None or cap is None:
        return "ok", "storage cap: no budget yet (walk failed)", lim
    g = lambda n: f"{n / 1e9:.0f} GB"
    src = lambda fixed: "set in Settings" if fixed else "automatic"
    if dur >= cap:
        return "refuse", (f"storage cap reached: durable data {g(dur)} is at the cap {g(cap)} ({src(lim['cap_fixed'])}). "
                          f"New subs are not accepted; they stay on the telescope. Free durable space or raise "
                          f"the cap in Settings -> System -> Storage."), lim
    after = dur + new_bytes
    if warn is not None and after >= warn:
        return "warn", (f"storage warning: durable data {g(dur)} + {g(new_bytes)} new = {g(after)}, past the warning "
                        f"{g(warn)} ({src(lim['warn_fixed'])}); cap {g(cap)}, {g(max(0, cap - after))} left."), lim
    return "ok", f"storage: durable {g(after)}{' after this copy' if new_bytes else ''}, warning {g(warn)}, cap {g(cap)}", lim


def build_report() -> dict:
    started = time.monotonic()
    seen: set = set()
    groups: dict = {}
    classes: dict = {}
    subs: dict = {}
    counter = {"files": 0, "bytes": 0, "skipped": 0, "last_print": time.monotonic()}
    _say("@@WL 0 starting storage walk")
    roots = _roots()
    for root, prefix, root_group in roots:
        _say(f"@@WL 1 {root}")
        walk_tree(root, prefix, root_group, seen, groups, counter, classes, subs)
    elapsed = time.monotonic() - started

    ranked = sorted(groups.items(), key=lambda kv: kv[1]["bytes"], reverse=True)
    top = [{"name": name, "bytes": g["bytes"], "files": g["files"]}
           for name, g in ranked[:TOP_FOLDERS]]
    other = sum(g["bytes"] for _, g in ranked[TOP_FOLDERS:])
    try:
        du = shutil.disk_usage(str(ROOT))
        disk = {
            "total_bytes": int(du.total),
            "used_bytes": int(du.used),
            "free_bytes": int(du.free),
            "percent_free": round(100.0 * du.free / du.total, 1) if du.total else 0.0,
        }
    except OSError:
        disk = {"total_bytes": 0, "used_bytes": 0, "free_bytes": 0, "percent_free": 0.0}

    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_s": round(elapsed, 1),
        "files": counter["files"],
        "astro_system_bytes": counter["bytes"],
        "folders": top,
        "other_bytes": other,
        "folder_count": len(ranked),
        "skipped": counter["skipped"],
        "disk": disk,
        "budget": budget(disk, counter["bytes"], classes, subs),
    }


def write_report(out: Path = OUT) -> dict:
    report = build_report()
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, out)
    _say(f"@@WL 100 {report['files']} files · "
         f"{report['astro_system_bytes'] / 1e12:.2f} TB · {report['elapsed_s']:.1f} s")
    return report


def selftest() -> int:
    """A temp tree where a hard-linked pair must be counted once."""
    # A temp folder under the repo created with the normal mode: Windows'
    # TemporaryDirectory uses 0700, and a restricted folder can refuse child
    # creation on this platform. Cleaned up in the finally block either way.
    td = ROOT / "data" / f"storage-selftest-{os.getpid()}-{int(time.time())}"
    td.mkdir(parents=False, exist_ok=False)
    try:
        root = td / "root"
        (root / "alpha").mkdir(parents=True)
        (root / "beta").mkdir()
        one = root / "alpha" / "one.bin"
        one.write_bytes(b"x" * 1_000_000)
        os.link(one, root / "alpha" / "one_link.bin")   # same inode: counted once
        (root / "beta" / "two.bin").write_bytes(b"y" * 500_000)
        (root / "root.bin").write_bytes(b"z" * 250_000)

        seen: set = set()
        groups: dict = {}
        counter = {"files": 0, "bytes": 0, "skipped": 0, "last_print": time.monotonic()}
        walk_tree(root, "", "(test root)", seen, groups, counter)

        assert counter["files"] == 3, counter
        assert counter["bytes"] == 1_750_000, counter
        assert groups["alpha"] == {"bytes": 1_000_000, "files": 1}, groups
        assert groups["beta"] == {"bytes": 500_000, "files": 1}, groups
        assert groups["(test root)"] == {"bytes": 250_000, "files": 1}, groups
        _say("@@WL 100 selftest ok")
        print("storage_report selftest OK")
    finally:
        shutil.rmtree(td, ignore_errors=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--selftest", action="store_true", help="temp-folder self test (hard link counted once)")
    ap.add_argument("--lock", default="", help="lock file to remove when the walk ends (used by serve.py)")
    args = ap.parse_args(argv)
    if args.selftest:
        return selftest()
    try:
        write_report()
    finally:
        if args.lock:
            try:
                Path(args.lock).unlink()
            except OSError:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
