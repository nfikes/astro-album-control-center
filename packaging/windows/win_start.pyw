"""Start-up script of the Windows install (<install folder>\\win_start.pyw). The Start-menu, desktop and taskbar
shortcuts run it with the bundled Python:  runtime\\pythonw.exe -s -E win_start.pyw

The install folder may be Program Files (an all-users install), which a normal user cannot write to, so nothing is
written there. Everything the app writes -- library, settings, logs, the window's web profile -- lives in

    %LOCALAPPDATA%\\Astro Album Control Center\\

which this script prepares before handing over to the normal launch.py (the same layout as the macOS app's
mac_start.py):

* the small code folders (app\\src, app\\tools, app\\pipeline) and launch.py are COPIED there whenever the install's
  version stamp changes (an install or an update), so the app runs exactly as from source;
* the big read-only folders (app\\web, app\\defaults, ~280 MB) are directory JUNCTIONS back into the install folder
  (a junction needs no admin rights), re-pointed on every launch so they stay right after a move or an update;
* a library left inside the program folder by the 0.1.0 alpha is moved here once.
"""
import ctypes
import os
import runpy
import shutil
import sys
import time
import traceback
from pathlib import Path

APP_NAME = "Astro Album Control Center"
AUMID = "io.github.nfikes.AstroAlbumControlCenter"         # the shortcuts carry the same id: one taskbar button
INSTALL = Path(__file__).resolve().parent
LOCAL = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
LIB = LOCAL / APP_NAME
LEGACY = LOCAL / "Programs" / APP_NAME                      # the 0.1.0 alpha kept the library inside the program
LEGACY_LIBRARY = ("app/data", "app/photos", "app/siril", "app/renders", "app/seestar_stash", "app/shipping_review",
                  "profile")
COPIED = ("app/src", "app/tools", "app/pipeline")
LINKED = ("app/web", "app/defaults")
KEEP_ON_UPDATE = ("app/pipeline/models",)                   # downloaded at run time: never replaced by an update
FILES = ("launch.py", "requirements.txt", "LICENSE", "README.md")
MUTEX = "AstroAlbumControlCenter"                           # launch.py and the installer use the same name


def _log_to_file() -> None:
    """pythonw has no console: keep this script's own output (and any traceback) in a log beside server.log."""
    try:
        LIB.mkdir(parents=True, exist_ok=True)
        f = open(LIB / "launcher.log", "a", buffering=1, encoding="utf-8")
        f.write(f"\n--- {time.strftime('%Y-%m-%d %H:%M:%S')} {APP_NAME} from {INSTALL}\n")
        sys.stdout = sys.stderr = f
    except OSError:
        pass


def _first_copy() -> bool:
    """One copy at a time, held from here on so two quick clicks never copy files over each other. A second copy
    brings the open window forward and leaves."""
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    globals()["_MUTEX"] = k32.CreateMutexW(None, False, MUTEX)
    if ctypes.get_last_error() != 183:                      # ERROR_ALREADY_EXISTS
        os.environ["AACC_ONE_COPY"] = "held"                # launch.py: this process already holds it
        return True
    u32 = ctypes.WinDLL("user32")
    hwnd = u32.FindWindowW(None, APP_NAME)
    if hwnd:
        u32.ShowWindow(hwnd, 9)                             # SW_RESTORE
        u32.SetForegroundWindow(hwnd)
    return False


def _migrate_legacy() -> None:
    if (LIB / "app" / "data").exists() or not (LEGACY / "app" / "data").is_dir():
        return
    for rel in LEGACY_LIBRARY:
        src, dst = LEGACY / rel, LIB / rel
        if src.exists() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            print(f"moved the 0.1.0 library folder {rel} here")


def _sync_code() -> None:
    stamp_file = LIB / ".install_version"
    stamp = (INSTALL / ".install_version").read_text(encoding="utf-8").strip()
    if stamp_file.exists() and stamp_file.read_text(encoding="utf-8").strip() == stamp \
            and all((LIB / d).is_dir() for d in COPIED) and (LIB / "launch.py").is_file():
        return
    print(f"installing code for {stamp}")
    kept = LIB / ".kept_on_update"
    shutil.rmtree(kept, ignore_errors=True)
    for k in KEEP_ON_UPDATE:                                # park run-time downloads while the folder is replaced
        if (LIB / k).is_dir():
            (kept / k).parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(LIB / k), str(kept / k))
    for d in COPIED:
        dst = LIB / d
        if _is_link(dst):
            os.rmdir(dst)
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(INSTALL / d, dst)
    for k in KEEP_ON_UPDATE:
        if (kept / k).is_dir():
            shutil.rmtree(LIB / k, ignore_errors=True)
            shutil.move(str(kept / k), str(LIB / k))
    shutil.rmtree(kept, ignore_errors=True)
    for f in FILES:
        if (INSTALL / f).is_file():
            shutil.copy2(INSTALL / f, LIB / f)
    stamp_file.write_text(stamp + "\n", encoding="utf-8")


def _is_link(p: Path) -> bool:
    return p.is_symlink() or os.path.isjunction(p)


def _target(p: Path) -> str:
    t = os.readlink(p)
    return t[4:] if t.startswith("\\\\?\\") else t


def _link_read_only() -> None:
    import _winapi
    for d in LINKED:
        link, target = LIB / d, INSTALL / d
        link.parent.mkdir(parents=True, exist_ok=True)
        if _is_link(link):
            if os.path.normcase(_target(link)) == os.path.normcase(str(target)):
                continue
            os.rmdir(link)                                  # removes the junction itself, never its target
        elif link.exists():                                 # a real folder (a copy from a drive without junctions)
            aside = link.with_name(link.name + f".old-{int(time.time())}")
            link.rename(aside)
            shutil.rmtree(aside, ignore_errors=True)
        try:
            _winapi.CreateJunction(str(target), str(link))
        except OSError as e:                                # e.g. a library on a drive without junctions: copy
            print(f"no junction for {d} ({e}); copying instead")
            shutil.copytree(target, link)


def main() -> None:
    _log_to_file()
    try:
        ctypes.WinDLL("shell32").SetCurrentProcessExplicitAppUserModelID(AUMID)
    except (OSError, AttributeError):
        pass
    if not _first_copy():
        return
    os.environ["PYTHONNOUSERSITE"] = "1"                    # the app's stages run with this same Python and only its packages
    for k in ("PYTHONPATH", "PYTHONHOME"):
        os.environ.pop(k, None)
    _migrate_legacy()
    _sync_code()
    _link_read_only()
    os.environ["AACC_SPLASH"] = "1"                         # launch.py: open the window at once on a start page
    os.chdir(LIB)
    sys.argv = [str(LIB / "launch.py"), *sys.argv[1:]]
    runpy.run_path(str(LIB / "launch.py"), run_name="__main__")


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001 -- say so in a box: pythonw shows nothing otherwise
        traceback.print_exc()
        ctypes.WinDLL("user32").MessageBoxW(
            None, f"{APP_NAME} could not start.\n\n{traceback.format_exc(limit=3)}\nDetails: {LIB / 'launcher.log'}",
            APP_NAME, 0x10)
