"""Cross-platform tool + path configuration for the astrophotography
pipeline. Every script that needs Siril / GraXpert / Cosmic Clarity /
ASTAP / the Seestar USB path should import from here rather than
hardcoding platform-specific locations.

Any value can be overridden via environment variables (uppercase
name of the constant) so you don't have to edit this file when
setting up a new machine.

Example (Windows Powershell):
    $env:SIRIL_CLI = "C:\\Program Files\\Siril\\bin\\siril-cli.exe"
    $env:GRAXPERT  = "C:\\Program Files\\GraXpert\\GraXpert.exe"
    $env:SEESTAR_USB = "D:\\MyWorks"
    python siril\\testing\\rerun_m31_m81.py

Example (macOS / Linux):
    export SIRIL_CLI=/opt/homebrew/bin/siril-cli
    export SEESTAR_USB="/Volumes/Seestar/MyWorks"
"""
from __future__ import annotations
import os, platform, sys, shutil
from pathlib import Path


# Repo root — always derived from this file's location, never
# hardcoded. Works identically on any OS.
ROOT: Path = Path(__file__).resolve().parents[1]


IS_WINDOWS = platform.system() == "Windows"
IS_MAC     = platform.system() == "Darwin"
IS_LINUX   = platform.system() == "Linux"


def _env(name: str, default: str) -> str:
    """Env var override → default. Empty string counts as unset."""
    v = os.environ.get(name, "").strip()
    return v if v else default


def _which(*candidates: str) -> str | None:
    """Return the first candidate that exists as an executable, else
    the first that resolves via PATH lookup, else None."""
    for c in candidates:
        if not c:
            continue
        p = Path(c)
        if p.is_file():
            return str(p)
        found = shutil.which(c)
        if found:
            return found
    return None


# ── Siril ──────────────────────────────────────────────────────────
# Cross-platform astro-imaging suite. Ships as `siril-cli` on both
# platforms; on Windows the binary path is inside the install dir.
_SIRIL_DEFAULT = _which(
    "siril-cli",                                       # PATH first
    "/opt/homebrew/bin/siril-cli",                     # mac Homebrew
    "/usr/local/bin/siril-cli",                        # mac / Linux
    r"C:\Program Files\Siril\bin\siril-cli.exe",       # Windows
    r"C:\Program Files (x86)\Siril\bin\siril-cli.exe",
) or "siril-cli"
SIRIL_CLI: str = _env("SIRIL_CLI", _SIRIL_DEFAULT)


# ── GraXpert ───────────────────────────────────────────────────────
# AI background extraction. CLI-invokable via `graxpert` on all OSes.
_GRAXPERT_DEFAULT = _which(
    "graxpert",
    str(Path.home() / ".local/bin/graxpert"),
    r"C:\Program Files\GraXpert\GraXpert.exe",
) or "graxpert"
GRAXPERT: str = _env("GRAXPERT", _GRAXPERT_DEFAULT)

# StarNet, for the scripts to set themselves. Siril keeps core.starnet_exe in
# one shared config file, and parallel conditioning (--jobs 4) rewrites that
# file from each process: on 2026-10-07 it lost the path at 10:43, mid-run,
# and the last two targets failed with "no StarNet executable set". A script
# that sets the path before `starnet` cannot be broken by another process.
# 2026-12-13 (owner: "sure upgrade starnet"): the NEWEST installed StarNet, by the version in its folder name
# (starnet2_win_2.6.2-0242_ORT_x64_cli). sorted()[0] picked the alphabetically first, so a newer build installed beside
# 2.5.4 was never used. Measured 12-13 (starnet_research_1213/starnet_upgrade_test.json): same star removal, but 2.6.2
# leaves the image away from stars ~28x less changed (M 33 0.338 -> 0.012 noise sigma).
def _starnet_version(exe: Path) -> tuple:
    import re as _re
    m = _re.search(r"(\d+)\.(\d+)\.(\d+)(?:-(\d+))?", exe.parent.name)
    return tuple(int(x or 0) for x in m.groups()) if m else (0,)


_STARNET_DEFAULT = max((Path.home() / "Applications" / "StarNetCLI").glob("*/starnet2.exe"),
                       key=_starnet_version, default=None)
STARNET_EXE: str = _env("STARNET_EXE", str(_STARNET_DEFAULT or "")).replace("\\", "/")

# GraXpert runs twice per target (background extraction, then denoise) and is
# the single biggest cost in conditioning. Measured on this box, an RTX 5070
# against a 1960x3640 frame: denoise 335 s on CPU, 22 s on GPU — 15x — and the
# two outputs are numerically identical (max abs difference 1.5e-8, i.e. float
# rounding; correlation 1.00000000). So this is free speed, not a trade.
# Set GRAXPERT_GPU=false to force CPU. Callers fall back to CPU automatically
# if a GPU run produces no output, so a machine without one still works.
GRAXPERT_GPU: bool = _env("GRAXPERT_GPU", "true").strip().lower() not in (
    "0", "false", "no", "off")


# ── Cosmic Clarity ─────────────────────────────────────────────────
# SetiAstro's denoise CLI. Different binary name per OS.
if IS_WINDOWS:
    _CC_BIN = "SetiAstroCosmicClarity_denoise.exe"
    _CC_DEFAULT_DIR = Path.home() / "Applications" / "CosmicClarity"
elif IS_MAC:
    _CC_BIN = "SetiAstroCosmicClarity_denoisemac"
    _CC_DEFAULT_DIR = Path.home() / "Applications" / "CosmicClarity"
else:
    _CC_BIN = "SetiAstroCosmicClarity_denoise"
    _CC_DEFAULT_DIR = Path.home() / "Applications" / "CosmicClarity"

COSMIC_CLARITY_DIR: Path = Path(_env("COSMIC_CLARITY_DIR", str(_CC_DEFAULT_DIR)))
COSMIC_CLARITY: str = _env("COSMIC_CLARITY", str(COSMIC_CLARITY_DIR / _CC_BIN))


# ── ASTAP (plate solver) ──────────────────────────────────────────
# Prefer astap_cli — the console build. It is the same solver with the same
# arguments and the same databases, but no GUI, and that matters: the windowed
# astap.exe raises a window per solve and STEALS KEYBOARD FOCUS each time. A
# full solve_missing.py pass is hundreds of frames, so the machine becomes
# unusable for the length of the run. Reported 2026-08-25 mid-deposit.
#
# astap.exe stays as the fallback so a machine that only has the windowed
# build still works.
if IS_WINDOWS:
    _ASTAP_DEFAULT = _which(
        "astap_cli",
        r"C:\Program Files\astap\astap_cli.exe",
        r"C:\astap\astap_cli.exe",
        "astap",
        r"C:\Program Files\astap\astap.exe",
        r"C:\astap\astap.exe",
    ) or "astap"
elif IS_MAC:
    _ASTAP_DEFAULT = _which(
        "astap_cli",
        "/Applications/ASTAP.app/Contents/MacOS/astap_cli",
        "astap",
        "/Applications/ASTAP.app/Contents/MacOS/astap",
    ) or "astap"
else:
    _ASTAP_DEFAULT = _which(
        "astap_cli", "/usr/local/bin/astap_cli",
        "astap", "/usr/local/bin/astap",
    ) or "astap"

ASTAP: str = _env("ASTAP", _ASTAP_DEFAULT)


# ── Seestar USB mount ─────────────────────────────────────────────
# Path to the MyWorks folder on the Seestar S30's USB drive. Only
# needed when pulling fresh subs directly from the telescope.
if IS_WINDOWS:
    _USB_DEFAULT = r"D:\MyWorks"                       # typical Windows drive letter
else:
    _USB_DEFAULT = "/Volumes/Seestar/MyWorks"          # mac auto-mount
def _find_seestar(default: str) -> str:
    """Windows gives the telescope whatever letter is free (2026-12-02: E:, because another drive held D:). When
    the default is not there, the drive LABELLED "Seestar" that has a MyWorks folder, else any drive with one."""
    if not IS_WINDOWS or Path(default).exists():
        return default
    import ctypes
    import string
    found = []
    for L in string.ascii_uppercase[2:]:                       # C: is the system drive; it never holds the scope
        p = Path(f"{L}:\\MyWorks")
        try:
            if not p.is_dir():
                continue
        except OSError:
            continue
        buf = ctypes.create_unicode_buffer(64)
        ctypes.windll.kernel32.GetVolumeInformationW(f"{L}:\\", buf, 64, None, None, None, None, 0)
        found.append((buf.value.strip().lower() != "seestar", str(p)))
    return sorted(found)[0][1] if found else default


SEESTAR_USB: Path = Path(_env("SEESTAR_USB", "") or _find_seestar(_USB_DEFAULT))


def starnet_problems() -> list[str]:
    """Is StarNet actually usable from siril-cli?

    Siril stores the path in its own config (`core.starnet_exe`), so a
    missing setting is invisible to a PATH check and to `siril-cli --version`.
    The failure mode is silent: `starnet` errors, the chain tolerates the
    non-zero exit, and a stale split from an earlier run satisfies the
    "did the output appear" test.

    Note the path must use FORWARD slashes — Siril's config parser treats a
    backslash as an escape and rejects a normal Windows path with
    "unknown error in config file".
    """
    import subprocess, tempfile
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".ssf", delete=False,
                                         encoding="utf-8") as f:
            f.write("requires 1.4.0\nget -A\n")
            probe = f.name
        r = subprocess.run([SIRIL_CLI, "-s", probe], capture_output=True,
                           text=True, timeout=120, encoding="utf-8",
                           errors="replace")
    except Exception as e:                                   # noqa: BLE001
        return [f"STARNET: could not query siril-cli ({e})"]
    finally:
        try:
            Path(probe).unlink()
        except Exception:                                    # noqa: BLE001
            pass
    for line in (r.stdout or "").splitlines():
        if "core.starnet_exe" in line:
            val = line.split("=", 1)[-1].split("(string)")[0].strip()
            if not val or val == "(not set)":
                return ["STARNET: siril's core.starnet_exe is NOT SET — the "
                        "star split will fail and the chain may reuse a stale "
                        "one. Fix: siril-cli -s a script containing "
                        "`set core.starnet_exe=C:/path/to/starnet2.exe` "
                        "(FORWARD slashes)"]
            if not Path(val).is_file():
                return [f"STARNET: core.starnet_exe = {val!r} does not exist"]
            return []
    return ["STARNET: siril-cli did not report core.starnet_exe"]


def ensure_spcc_path() -> str | None:
    """Point Siril at the local SPCC tiles, and SET it if it is wrong.

    Siril ships `core.catalogue_gaia_photo` as the literal string
    `~/.local/share/siril/gaia_photometric.dat` and does not expand that
    tilde on Windows, so a fully populated tile directory is invisible and
    Siril silently falls back to querying Zenodo. See spcc_problems().

    This must happen IN THE CODE rather than as a command someone once ran.
    A pipeline that only works because of a shell command typed on one
    machine is not fixed; it is fixed here, so pressing the button works
    unattended on a fresh install.

    Returns a message if it changed something, else None. Never raises: SPCC
    falling back to the network is a slow path, not a broken one, and this
    running before every conditioning pass must not be able to stop it.
    """
    import subprocess, tempfile
    try:
        want = (Path.home() / ".local/share/siril/gaia_photometric.dat")
        # A PARTIAL local catalogue is worse than none. Measured 2026-09-09:
        # with 4 of the 48 tiles present, 38 of 45 targets died on "Catalog
        # error, no stars identified!" — SPCC found the directory, looked in
        # it, and gave up. The network fallback it replaced covers the whole
        # sky and had carried 41 of 45. So point at the local tiles only when
        # the set is COMPLETE, and otherwise put Siril's default back so it
        # falls back instead of failing.
        #
        # `tiles.complete` is written by tools/fetch_spcc.py once every
        # published tile is present. Counting files here cannot work: the
        # published total is only knowable from Zenodo, and asking the
        # network in this path is the thing being avoided.
        complete = want.is_dir() and (want / "tiles.complete").exists()
        cur = spcc_tile_dir()
        if not complete:
            if cur is None:
                return None                 # already on the default
            with tempfile.NamedTemporaryFile("w", suffix=".ssf", delete=False,
                                             encoding="utf-8") as f:
                f.write("requires 1.4.0\nset core.catalogue_gaia_photo="
                        "~/.local/share/siril/gaia_photometric.dat\n")
                s = f.name
            subprocess.run([SIRIL_CLI, "-s", s], capture_output=True,
                           text=True, timeout=120)
            try:
                Path(s).unlink()
            except Exception:                                # noqa: BLE001
                pass
            n = len(list(want.glob('*.dat'))) if want.is_dir() else 0
            return (f"SPCC: local catalogue incomplete ({n} tile(s), no "
                    f"tiles.complete) — restored Siril's default so it falls "
                    f"back to the network rather than failing")
        if cur and cur.resolve() == want.resolve():
            return None                     # already correct
        # FORWARD slashes: Siril's config parser treats a backslash as an
        # escape and rejects a normal Windows path.
        val = str(want).replace("\\", "/")
        with tempfile.NamedTemporaryFile("w", suffix=".ssf", delete=False,
                                         encoding="utf-8") as f:
            f.write(f"requires 1.4.0\nset core.catalogue_gaia_photo={val}\n")
            script = f.name
        subprocess.run([SIRIL_CLI, "-s", script], capture_output=True,
                       text=True, timeout=120)
        try:
            Path(script).unlink()
        except Exception:                                    # noqa: BLE001
            pass
        return f"SPCC: pointed Siril at {val}"
    except Exception:                                        # noqa: BLE001
        return None


def spcc_tile_dir() -> Path | None:
    """The directory Siril is actually configured to read SPCC tiles from,
    or None if it cannot be determined. Reports what Siril believes, not
    where fetch_spcc.py put them -- the whole 2026-09-08 fault was those two
    being different places.
    """
    import subprocess, tempfile
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".ssf", delete=False,
                                         encoding="utf-8") as f:
            f.write("requires 1.4.0\nget core.catalogue_gaia_photo\n")
            probe = f.name
        r = subprocess.run([SIRIL_CLI, "-s", probe], capture_output=True,
                           text=True, timeout=120, encoding="utf-8",
                           errors="replace")
    except Exception:                                        # noqa: BLE001
        return None
    finally:
        try:
            Path(probe).unlink()
        except Exception:                                    # noqa: BLE001
            pass
    for line in (r.stdout or "").splitlines():
        if "core.catalogue_gaia_photo" in line:
            val = line.split("=", 1)[-1].split("(string)")[0].strip()
            if val and val != "(not set)" and not val.startswith("~"):
                return Path(val)
    return None


def spcc_problems() -> list[str]:
    """Can Siril reach the local Gaia photometric catalogue for SPCC?

    Siril ships `core.catalogue_gaia_photo` defaulted to the literal string
    `~/.local/share/siril/gaia_photometric.dat`, and on Windows it does NOT
    expand that tilde. The directory can be fully populated and Siril will
    still report

        Error accessing directory: ... No such file or directory
        [~/.local/share/siril/gaia_photometric.dat]

    then fall back to querying Zenodo over the network. That is the whole
    story behind the "SPCC network flakiness": it was never really flaky, it
    was never looking on disk at all. On 2026-09-08 it took out ngc7023,
    ngc6960, ngc7380 and ngc6946 in one run; with the path set absolute all
    four conditioned in 0.7 min each with no network call.

    The failure is silent in the way that matters: the download succeeds, the
    tiles are present, `fetch_spcc.py --list` says they are present, and the
    conditioning still dies. Only the setting reveals it.

    FORWARD slashes, like core.starnet_exe -- Siril's config parser treats a
    backslash as an escape.
    """
    import subprocess, tempfile
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".ssf", delete=False,
                                         encoding="utf-8") as f:
            f.write("requires 1.4.0\nget core.catalogue_gaia_photo\n")
            probe = f.name
        r = subprocess.run([SIRIL_CLI, "-s", probe], capture_output=True,
                           text=True, timeout=120, encoding="utf-8",
                           errors="replace")
    except Exception as e:                                   # noqa: BLE001
        return [f"SPCC: could not query siril-cli ({e})"]
    finally:
        try:
            Path(probe).unlink()
        except Exception:                                    # noqa: BLE001
            pass

    # Two configurations are CORRECT, and which one depends on whether the
    # local catalogue is complete:
    #
    #   complete   -> an absolute path to it. Offline, fast, whole sky.
    #   incomplete -> Siril's `~` default, which it cannot expand on Windows,
    #                 so it falls back to the network. That fallback covers
    #                 the whole sky and carried 41 of 45 targets.
    #
    # Only the mismatch is a fault. Pointing at a PARTIAL local set is the
    # worst case and the one that must fail loudly: with 4 of 48 tiles, 38 of
    # 45 targets died on "Catalog error, no stars identified!" — SPCC found
    # the directory, looked, and gave up instead of falling back.
    home = Path.home() / ".local/share/siril/gaia_photometric.dat"
    complete = home.is_dir() and (home / "tiles.complete").exists()
    n_tiles = len(list(home.glob("*.dat"))) if home.is_dir() else 0

    for line in (r.stdout or "").splitlines():
        if "core.catalogue_gaia_photo" not in line:
            continue
        val = line.split("=", 1)[-1].split("(string)")[0].strip()
        if not val or val == "(not set)":
            return ["SPCC: core.catalogue_gaia_photo is NOT SET"]
        local = not val.startswith("~")
        if local and not complete:
            return [f"SPCC: pointed at {val!r}, which holds {n_tiles} tile(s) "
                    f"and is NOT marked complete. A partial catalogue makes "
                    f"SPCC fail outright instead of falling back. Fix: "
                    f"`python tools/fetch_spcc.py --all`, or let "
                    f"config.ensure_spcc_path() restore the default"]
        if complete and not local:
            return [f"SPCC: the local catalogue is complete but Siril is on "
                    f"its `~` default, which it cannot expand — it will use "
                    f"the network instead. config.ensure_spcc_path() sets it"]
        if local and not Path(val).is_dir():
            return [f"SPCC: core.catalogue_gaia_photo = {val!r} is not a "
                    f"directory"]
        return []
    return ["SPCC: siril-cli did not report core.catalogue_gaia_photo"]


def sanity_check(fail_hard: bool = False) -> list[str]:
    """Return a list of problems (empty if all good). If fail_hard,
    exit with code 1 on any missing dependency. Useful at driver
    script start."""
    problems: list[str] = []
    for name, val in [("SIRIL_CLI", SIRIL_CLI),
                      ("GRAXPERT",  GRAXPERT),
                      ("ASTAP",     ASTAP)]:
        # Accept either a resolvable executable OR PATH lookup that
        # returns something. Missing binary is fine at import time —
        # only a problem when actually invoked.
        if not (shutil.which(val) or Path(val).is_file()):
            problems.append(f"{name}: {val!r} not found (set env var to override)")
    # StarNet lives inside SIRIL's config, not on PATH, so nothing above can
    # see it. On 2026-08-20 `core.starnet_exe` was unset and every galaxy and
    # nebula conditioning run silently reused the previous night's star split
    # instead of failing — the runs reported "OK". Worth one subprocess.
    problems.extend(starnet_problems())
    if not COSMIC_CLARITY_DIR.exists():
        problems.append(f"COSMIC_CLARITY_DIR: {COSMIC_CLARITY_DIR} does not exist "
                        "(some pipelines may skip CC stages)")
    if not SEESTAR_USB.exists():
        problems.append(f"SEESTAR_USB: {SEESTAR_USB} not mounted "
                        "(only needed for pulling fresh subs)")
    if fail_hard and problems:
        for p in problems: print(f"[config] {p}", file=sys.stderr)
        sys.exit(1)
    return problems


if __name__ == "__main__":
    print(f"Repo ROOT:           {ROOT}")
    print(f"Platform:            {platform.system()} {platform.release()}")
    print(f"SIRIL_CLI:           {SIRIL_CLI}")
    print(f"GRAXPERT:            {GRAXPERT}")
    print(f"COSMIC_CLARITY_DIR:  {COSMIC_CLARITY_DIR}")
    print(f"COSMIC_CLARITY:      {COSMIC_CLARITY}")
    print(f"ASTAP:               {ASTAP}")
    print(f"SEESTAR_USB:         {SEESTAR_USB}")
    print()
    problems = sanity_check()
    if problems:
        print("Sanity check (env-var override to fix):")
        for p in problems: print(f"  ✗ {p}")
    else:
        print("Sanity check: all dependencies present ✓")
