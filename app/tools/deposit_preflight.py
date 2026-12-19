#!/usr/bin/env python3
"""Everything a deposit can be checked for BEFORE the telescope is plugged in.

    python tools/deposit_preflight.py            # the whole gate, ~20 s
    python tools/deposit_preflight.py --deep     # + a real GraXpert GPU call
    python tools/deposit_preflight.py --only astap,siril

WHY THIS EXISTS
---------------
The deposit skill's failures are all SILENT, and a good half of them are
*environment* faults that are equally true an hour before the drive arrives as
they are in the middle of a run — the difference is only how much work gets
thrown away when they surface.

  * Siril's `core.starnet_exe` was unset on 2026-08-20 and every galaxy and
    nebula render silently reused the PREVIOUS NIGHT'S star split, reporting
    "OK" the whole way.  A one-second query says so.
  * `tapvizier.u-strasbg.fr` answered 403 to every catalogue on 2026-09-04 and
    the chain died mid-target with a message that reads like a bad frame.
  * Siril died mid-stack with a FITS/HDU error that reads like corrupt data
    and was a failed write — C: had run out.  Budget is ~8 GB per deep target
    and it is knowable in advance.
  * A stale `data/` layer means the first `deposit_check` of the night fails
    on something that has nothing to do with tonight.

None of these need the telescope.  Finding them now costs twenty seconds;
finding them at 02:00 with six targets stacked costs the night.

WHAT IT DOES NOT DO
-------------------
It does not touch the album, the stash, or the working tree.  Every check is a
read or a scratch-file probe, so it is safe to run at any time, including while
another session is working in the repo.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))   # config, solve_missing
sys.path.insert(0, str(ROOT / "pipeline"))

# Budget from the skill: six 20-30 sub targets took C: from 44 GB to 1.3 GB.
GB_PER_DEEP_TARGET = 8.0
TYPICAL_DEEP_TARGETS = 6
DISK_FAIL_GB = GB_PER_DEEP_TARGET * 2          # not enough for two targets
DISK_WARN_GB = GB_PER_DEEP_TARGET * TYPICAL_DEEP_TARGETS

_TTY = sys.stdout.isatty()


def _c(code: str) -> str:
    return code if _TTY else ""


GREEN, RED, YELLOW = _c("\033[32m"), _c("\033[31m"), _c("\033[33m")
DIM, RESET = _c("\033[2m"), _c("\033[0m")


class Results:
    """Same shape as tools/deposit_check.py's, deliberately."""

    def __init__(self) -> None:
        self.rows: list[tuple[str, str, str]] = []

    def add(self, status: str, name: str, detail: str = "") -> None:
        self.rows.append((status, name, detail))
        colour = {"PASS": GREEN, "FAIL": RED,
                  "WARN": YELLOW, "SKIP": DIM}[status]
        print(f"  [{colour}{status}{RESET}] {name}"
              + (f"  {detail}" if detail else ""))

    def detail(self, text: str) -> None:
        print(f"         {DIM}{text}{RESET}")

    @property
    def failed(self) -> int:
        return sum(1 for s, _, _ in self.rows if s == "FAIL")

    @property
    def warned(self) -> int:
        return sum(1 for s, _, _ in self.rows if s == "WARN")


def _run(cmd: list[str], timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout)


# ---------------------------------------------------------------- checks ---

def check_disk(r: Results, deep_targets: int) -> None:
    """Free space, in the unit that actually matters: deep targets."""
    total, _used, free = shutil.disk_usage("C:/")
    free_gb = free / 1e9
    can_do = int(free_gb // GB_PER_DEEP_TARGET)
    detail = (f"{free_gb:.0f} GB free — about {can_do} deep target(s) "
              f"at {GB_PER_DEEP_TARGET:.0f} GB each")
    if free_gb < DISK_FAIL_GB:
        r.add("FAIL", "disk space", detail)
        r.detail("Siril does NOT say 'disk full'. It fails the final write and "
                 "reports a FITS/HDU error that reads like a corrupt frame.")
    elif free_gb < DISK_WARN_GB or can_do < deep_targets:
        r.add("WARN", "disk space", detail)
    else:
        r.add("PASS", "disk space", detail)

    # What is reclaimable, so the answer to a tight night is one command and
    # not a hunt. work_clean regenerates from subs/ on every run.
    reclaim = 0
    n = 0
    for sub in ("work_clean", "work_prot", "work_showcase", "work_fit", "sweep"):
        for d in (ROOT / "siril").glob(f"*/{sub}"):
            n += 1
            for f in d.rglob("*"):
                try:
                    if f.is_file():
                        reclaim += f.stat().st_size
                except OSError:
                    pass
    if reclaim > 1e9:
        # `reclaim_disk.py` with no flags IS the dry run; --dry-run is not a
        # flag it accepts and the hint used to name it, so following the
        # advice printed here produced an argparse error.
        r.detail(f"{reclaim/1e9:.0f} GB sitting in {n} intermediate folder(s) — "
                 f"`python tools/reclaim_disk.py` to see it, "
                 f"`--apply` to free it")

    # The 8 GB-per-target figure describes a re-CONDITION. A re-STACK is a
    # different order of magnitude: Siril drizzles every sub into a working
    # sequence, and on 2026-09-10 ngc6605's 1,831 subs wanted 205.5 GiB and
    # failed with 197.1 free. Nothing warned; the run spent twenty minutes
    # and then died on the write.
    #
    # Measured at ~115 MB per sub for the drizzled sequence (205.5 GiB /
    # 1831). Sized against the BIGGEST pending restack rather than the sum,
    # because rebuild_all stacks one target at a time.
    try:
        import sys as _sys
        _sys.path.insert(0, str(ROOT / "tools"))
        _sys.path.insert(0, str(ROOT / "pipeline"))
        from stale_renders import targets_needing_restack, targets_with_new_data
        import pipelines as _P
        pending = targets_needing_restack() | targets_with_new_data()
        worst, worst_gb = None, 0.0
        for tid in pending:
            d = ROOT / "siril" / tid / "subs"
            k = len(list(d.glob("*.fit*"))) if d.is_dir() else 0
            gb = k * 115 / 1024.0
            if gb > worst_gb:
                worst, worst_gb = tid, gb
        if worst:
            head = (f"{worst} restacks {len(list((ROOT/'siril'/worst/'subs')
                    .glob('*.fit*')))} subs — about {worst_gb:.0f} GB of "
                    f"drizzle scratch, {free_gb:.0f} GB free")
            if worst_gb > free_gb:
                r.add("FAIL", "restack space", head)
                r.detail("Siril aborts the write and then reports FITS/HDU "
                         "errors that read like corrupt frames. Free space "
                         "first: `python tools/reclaim_disk.py --only work "
                         "--apply`.")
            elif worst_gb > free_gb * 0.8:
                r.add("WARN", "restack space", head)
            else:
                r.add("PASS", "restack space", head)
    except Exception as e:                                   # noqa: BLE001
        r.add("WARN", "restack space", f"could not size it: {e}")


def check_tools(r: Results) -> None:
    """Siril, GraXpert, ASTAP, StarNet — the four that stop a run dead."""
    try:
        import config
    except Exception as e:
        r.add("FAIL", "config.py", f"will not import: {e}")
        return

    for name, val in [("siril", config.SIRIL_CLI),
                      ("graxpert", config.GRAXPERT),
                      ("astap", config.ASTAP)]:
        found = shutil.which(val) or (Path(val).is_file() and val)
        if not found:
            r.add("FAIL", name, f"{val!r} not found")
        elif name == "siril":
            v = _run([str(val), "--version"], timeout=60)
            ver = (v.stdout or v.stderr).strip().splitlines()
            r.add("PASS", "siril", ver[0] if ver else str(val))
        else:
            r.add("PASS", name, str(val))

    # StarNet lives inside SIRIL's config, not on PATH, so nothing above can
    # see it — and when it is unset the star-split stage does not fail, it
    # silently reuses whatever file is already there.
    problems = [p for p in config.starnet_problems()]
    if problems:
        for p in problems:
            r.add("FAIL", "starnet", p)
        r.detail("Fix with a Siril script containing "
                 "`set core.starnet_exe=C:/path/to/starnet2.exe` — FORWARD "
                 "slashes; a backslash path is rejected as 'unknown error'.")
    else:
        r.add("PASS", "starnet", "core.starnet_exe is set and the file exists")

    # Same shape of fault as StarNet, and it cost four targets on 2026-09-08:
    # Siril's SPCC catalogue path ships as a literal `~/...` that Windows
    # never expands, so a fully populated tile directory is invisible and
    # Siril quietly falls back to the network instead. Nothing else here can
    # see it — the tiles are on disk and fetch_spcc.py --list agrees.
    spcc = config.spcc_problems()
    if spcc:
        for p in spcc:
            r.add("FAIL", "spcc", p)
    else:
        d = config.spcc_tile_dir()
        if d:
            tiles = sorted(d.glob("*.dat"))
            gb = sum(t.stat().st_size for t in tiles) / 1e9
            r.add("PASS", "spcc",
                  f"{len(tiles)} tile(s), {gb:.1f} GB, read from {d}")
        else:
            # On Siril's default, which it cannot expand, so SPCC uses the
            # network. Correct while the local catalogue is incomplete: the
            # fallback covers the whole sky, a partial local set does not.
            home = Path.home() / ".local/share/siril/gaia_photometric.dat"
            n = len(list(home.glob("*.dat"))) if home.is_dir() else 0
            r.add("PASS", "spcc",
                  f"using the network ({n} local tile(s), not complete) — "
                  f"`python tools/fetch_spcc.py --all` to go offline")

    if not config.COSMIC_CLARITY_DIR.exists():
        r.add("WARN", "cosmic clarity",
              f"{config.COSMIC_CLARITY_DIR} missing — some stages will skip")


def check_astap_solves(r: Results) -> None:
    """Prove ASTAP really solves, not just that the binary is on disk.

    This is the one that makes the VizieR outage a non-event: with the frame
    already solved, Siril's `platesolve` does nothing and cannot fail.  A
    binary that exists but has no database in reach solves nothing, and the
    only way to know is to solve something.
    """
    try:
        import config
        from astap_presolve import presolve, has_wcs
    except Exception as e:
        r.add("FAIL", "astap solve", f"cannot import the pre-solver: {e}")
        return

    dbs = list(Path(config.ASTAP).parent.glob("*.1476")) + \
        list(Path(config.ASTAP).parent.glob("*.290"))
    if not dbs:
        r.add("FAIL", "astap database", f"no star database beside {config.ASTAP}")
        return

    try:
        from astropy.io import fits
    except Exception as e:
        r.add("SKIP", "astap solve", f"astropy unavailable: {e}")
        return

    cands = sorted((ROOT / "siril").glob("*/output/*_master.fits"),
                   key=lambda p: p.stat().st_size)
    if not cands:
        r.add("SKIP", "astap solve", "no master on disk to probe with")
        return
    # Prefer a master that already carries a CRVAL: stripping and re-solving
    # that one lets the probe assert the answer, not merely that an answer
    # came back. Fall back to the smallest if none does.
    src = next((p for p in cands if "CRVAL1" in fits.getheader(str(p))),
               cands[0])
    h = fits.getheader(str(src))
    # CRVAL is where this FRAME landed; RA/DEC are where the OBJECT is, and on
    # this rig those sit a median 0.32 deg apart. Both are fine as a search
    # hint, but only CRVAL is something the solve can be checked against —
    # comparing a frame-centre solve to an object position reports a third of
    # a degree of "error" that is simply the offset between two different
    # quantities.
    ra_deg, dec_deg = h.get("CRVAL1"), h.get("CRVAL2")
    hint_is_centre = ra_deg is not None
    if ra_deg is None:
        ra_deg, dec_deg = h.get("RA"), h.get("DEC")
    if ra_deg is None:
        r.add("SKIP", "astap solve", f"{src.name} carries no position hint")
        return

    with tempfile.TemporaryDirectory() as td:
        probe = Path(td) / "preflight_probe.fits"
        shutil.copy2(src, probe)
        with fits.open(probe, mode="update") as hd:
            hh = hd[0].header
            for k in list(hh):
                if k.startswith(("CRVAL", "CRPIX", "CD1_", "CD2_", "CDELT",
                                 "CTYPE", "CUNIT", "PC1_", "PC2_")) \
                        or k in ("PLTSOLVD", "EQUINOX", "RADESYS"):
                    del hh[k]
            hd.flush()
        t0 = time.time()
        ok = presolve(probe, float(ra_deg) / 15.0, float(dec_deg), quiet=True)
        dt = time.time() - t0
        if not ok:
            r.add("FAIL", "astap solve",
                  f"could not solve {src.name} from a clean header")
            return
        new = fits.getheader(str(probe))
        off = math.hypot(
            (new["CRVAL1"] - float(ra_deg)) * math.cos(math.radians(float(dec_deg))),
            new["CRVAL2"] - float(dec_deg)) * 3600
    if hint_is_centre:
        agree = f"{off:.2f}\" from the WCS it was stripped of"
        status = "PASS" if off < 60 else "WARN"
    else:
        agree = (f"{off/60:.2f}' from the object position — the hint was "
                 f"RA/DEC, not a frame centre, so this is the usual offset "
                 f"between the two and not an error")
        status = "PASS"
    r.add(status, "astap solve",
          f"{src.name} solved offline in {dt:.1f}s, {agree} "
          f"({len(dbs)} db files)")


def check_vizier(r: Results) -> None:
    """Informational only, now that the chain pre-solves with ASTAP."""
    url = ("https://tapvizier.u-strasbg.fr/TAPVizieR/tap/sync?request=doQuery"
           "&lang=adql&format=votable&query=SELECT+TOP+1+*+FROM+%22I/259/tyc2%22")
    try:
        import truststore
        truststore.inject_into_ssl()
    except Exception:
        pass
    try:
        code = urllib.request.urlopen(url, timeout=20).status
        r.add("PASS", "vizier TAP", f"HTTP {code} — Siril's own platesolve "
                                    f"would work too")
    except urllib.error.HTTPError as e:
        r.add("WARN", "vizier TAP", f"HTTP {e.code} — Siril's platesolve is "
                                    f"blocked, ASTAP pre-solve carries it")
    except Exception as e:
        r.add("WARN", "vizier TAP", f"unreachable ({type(e).__name__}) — "
                                    f"ASTAP pre-solve carries it")


def check_graxpert(r: Results, deep: bool) -> None:
    if not deep:
        r.add("SKIP", "graxpert gpu", "pass --deep to make a real GPU call")
        return
    try:
        import config
    except Exception as e:
        r.add("FAIL", "graxpert gpu", str(e))
        return
    cands = sorted((ROOT / "siril").glob("*/output/*_master.fits"),
                   key=lambda p: p.stat().st_size)
    if not cands:
        r.add("SKIP", "graxpert gpu", "no master on disk to probe with")
        return
    with tempfile.TemporaryDirectory() as td:
        probe = Path(td) / "gx_probe.fits"
        shutil.copy2(cands[0], probe)
        t0 = time.time()
        try:
            p = _run([str(config.GRAXPERT), str(probe), "-cli",
                      "-cmd", "background-extraction", "-gpu", "true",
                      "-output", str(Path(td) / "gx_out")], timeout=900)
        except subprocess.TimeoutExpired:
            r.add("FAIL", "graxpert gpu", "timed out after 15 min")
            return
        dt = time.time() - t0
        made = list(Path(td).glob("gx_out*"))
        if p.returncode == 0 and made:
            r.add("PASS", "graxpert gpu",
                  f"background extraction in {dt:.0f}s "
                  f"({'GPU speed' if dt < 90 else 'SLOW — likely CPU fallback'})")
        else:
            r.add("FAIL", "graxpert gpu",
                  f"rc={p.returncode}, no output after {dt:.0f}s")


def check_scripts_import(r: Results) -> None:
    """Every deposit-critical script compiles.

    Another session works in this repo concurrently.  A half-finished edit
    surfaces as a SyntaxError on the one command you needed at 01:00, and
    py_compile across the set costs under a second.
    """
    import py_compile
    targets = [
        "rescan.py", "solve_missing.py", "sync_manifest.py", "config.py",
        "tools/deposit_inventory.py", "tools/deposit_check.py",
        "tools/deposit_ship_thin.py", "tools/check_shipped.py",
        "tools/frame_depth.py", "tools/view_index.py",
        "tools/build_photo_options.py", "tools/mosaic_warp.py",
        "tools/mosaic_patch.py", "tools/reclaim_disk.py", "tools/wide_field.py",
        "pipeline/pipelines.py", "pipeline/stack_preview.py", "pipeline/target_recipe.py",
        "pipeline/build_showcase.py", "pipeline/astap_presolve.py",
        "pipeline/presets/run_galaxy_protected.py",
        "experiments/qc_report.py",
    ]
    bad, missing = [], []
    # Compile into a scratch directory, not os.devnull: on Windows that is
    # `nul`, and py_compile refuses to write a byte-compiled file over a
    # non-regular file.
    with tempfile.TemporaryDirectory() as td:
        for i, t in enumerate(targets):
            p = ROOT / t
            if not p.exists():
                missing.append(t)
                continue
            try:
                py_compile.compile(str(p), doraise=True,
                                   cfile=str(Path(td) / f"{i}.pyc"))
            except py_compile.PyCompileError as e:
                bad.append(f"{t}: {str(e).splitlines()[-1][:90]}")
    if bad:
        r.add("FAIL", "scripts compile", f"{len(bad)} of {len(targets)} broken")
        for b in bad:
            r.detail(b)
    elif missing:
        r.add("WARN", "scripts compile",
              f"{len(targets)-len(missing)} OK, {len(missing)} missing: "
              f"{', '.join(missing)}")
    else:
        r.add("PASS", "scripts compile", f"all {len(targets)} parse")


def check_stash(r: Results) -> None:
    """The two archive copies agree, before a third night is added to them."""
    a = ROOT / "seestar_stash"
    b = Path.home() / "Documents" / "telescope-data-stash"
    if not a.is_dir():
        r.add("FAIL", "stash", f"{a} missing")
        return
    if not b.is_dir():
        r.add("WARN", "stash backup", f"{b} missing — only one copy exists")
        return
    def tally(root: Path) -> tuple[int, int]:
        n = s = 0
        for f in root.rglob("*"):
            try:
                if f.is_file():
                    n += 1
                    s += f.stat().st_size
            except OSError:
                pass
        return n, s
    na, ba = tally(a)
    nb, bb = tally(b)
    if na == nb and ba == bb:
        r.add("PASS", "stash copies",
              f"{na:,} files / {ba/1e9:.1f} GB, both copies agree")
    else:
        r.add("WARN", "stash copies",
              f"stash {na:,}/{ba/1e9:.1f} GB vs backup {nb:,}/{bb/1e9:.1f} GB")
        r.detail("Both live on C:. That pair survives a deletion, not a disk "
                 "failure — tools/mirror_archive.py makes an external copy.")


def check_git(r: Results) -> None:
    """publish.py's preflight aborts on a dirty or stale tree. Know now."""
    st = _run(["git", "status", "--porcelain"], timeout=120)
    if st.returncode != 0:
        r.add("WARN", "git", "not a git checkout?")
        return
    dirty = [ln for ln in st.stdout.splitlines() if ln.strip()]
    _run(["git", "fetch", "--quiet"], timeout=180)
    sb = _run(["git", "status", "-sb"], timeout=60).stdout.splitlines()
    track = sb[0] if sb else ""
    behind = "behind" in track
    if dirty:
        r.add("WARN", "git tree", f"{len(dirty)} uncommitted path(s)")
        for ln in dirty[:6]:
            r.detail(ln)
        r.detail("Another session may own these — data/horizon.json is "
                 "rewritten by the running album app. Commit theirs separately.")
    else:
        r.add("PASS", "git tree", "clean")
    if behind:
        r.add("WARN", "git remote", f"{track.strip()} — pull before publishing")
    else:
        r.add("PASS", "git remote", track.strip() or "up to date")


def check_data_layer(r: Results) -> None:
    """deposit_check, both ways: does it still reject, and does it pass now."""
    st = _run([sys.executable, str(ROOT / "tools" / "deposit_check.py"),
               "--selftest"], timeout=600)
    line = [ln for ln in st.stdout.splitlines() if "checks reject" in ln]
    if st.returncode == 0 and line:
        r.add("PASS", "deposit_check selftest", line[-1].strip())
    else:
        r.add("FAIL", "deposit_check selftest",
              f"rc={st.returncode} — the checks may no longer reject bad input")

    st = _run([sys.executable, str(ROOT / "tools" / "deposit_check.py")],
              timeout=900)
    tail = [ln for ln in st.stdout.splitlines() if "passed /" in ln]
    summary = tail[-1].strip() if tail else f"rc={st.returncode}"
    if st.returncode == 0:
        r.add("PASS", "data layer baseline", summary)
    else:
        r.add("FAIL", "data layer baseline", summary)
        r.detail("Fix this BEFORE the drop — otherwise tonight's first check "
                 "fails on something that has nothing to do with tonight.")


def check_telescope(r: Results) -> None:
    """Present or not — either is fine here; this runs before it is plugged in."""
    try:
        import config
        usb = config.SEESTAR_USB
    except Exception:
        usb = Path("D:/MyWorks")
    if usb.exists():
        n = sum(1 for _ in usb.rglob("*"))
        r.add("PASS", "telescope", f"{usb} mounted, {n:,} entries — "
                                   f"ready for tools/deposit_ingest.py")
    else:
        r.add("SKIP", "telescope", f"{usb} not mounted (expected before the "
                                   f"drive is connected)")


def check_storage_cap(r: Results) -> None:
    """The owner's storage cap (2026-12-10): durable data against the cap and warning in Settings -> System -> Storage."""
    try:
        sys.path.insert(0, str(ROOT / "tools"))
        import storage_report as SR
        verdict, msg, _lim = SR.check_new_data(0)
    except Exception as e:
        r.add("WARN", "storage cap", f"not checked: {type(e).__name__}: {e}")
        return
    r.add({"refuse": "FAIL", "warn": "WARN"}.get(verdict, "PASS"), "storage cap", msg)


CHECKS = {
    "disk": lambda r, a: check_disk(r, a.deep_targets),
    "storage-cap": lambda r, a: check_storage_cap(r),
    "tools": lambda r, a: check_tools(r),
    "astap": lambda r, a: check_astap_solves(r),
    "vizier": lambda r, a: check_vizier(r),
    "graxpert": lambda r, a: check_graxpert(r, a.deep),
    "scripts": lambda r, a: check_scripts_import(r),
    "stash": lambda r, a: check_stash(r),
    "git": lambda r, a: check_git(r),
    "data": lambda r, a: check_data_layer(r),
    "telescope": lambda r, a: check_telescope(r),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", default=None,
                    help=f"comma-separated subset of: {', '.join(CHECKS)}")
    ap.add_argument("--deep", action="store_true",
                    help="also make a real GraXpert GPU call (~1 min)")
    ap.add_argument("--deep-targets", type=int, default=TYPICAL_DEEP_TARGETS,
                    help="how many deep targets tonight is expected to carry, "
                         "for the disk budget")
    a = ap.parse_args()

    names = list(CHECKS)
    if a.only:
        names = [n.strip() for n in a.only.split(",") if n.strip()]
        unknown = [n for n in names if n not in CHECKS]
        if unknown:
            ap.error(f"unknown check(s): {', '.join(unknown)}")

    print(f"deposit preflight  ({time.strftime('%Y-%m-%d %H:%M')})\n")
    r = Results()
    for n in names:
        try:
            CHECKS[n](r, a)
        except Exception as e:                        # a check must not abort the rest
            r.add("FAIL", n, f"check raised {type(e).__name__}: {e}")

    n_pass = sum(1 for s, _, _ in r.rows if s == "PASS")
    n_skip = sum(1 for s, _, _ in r.rows if s == "SKIP")
    print(f"\n{n_pass} passed / {r.warned} warn / {r.failed} FAILED"
          f"{f' / {n_skip} skipped' if n_skip else ''}  ({len(r.rows)} checks)")
    if r.failed:
        print(f"\n{RED}Fix the failures before the drive is connected.{RESET} "
              f"Each one costs more once frames are on disk.")
    return 1 if r.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
