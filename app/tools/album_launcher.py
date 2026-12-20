#!/usr/bin/env python3
"""Windows launcher for the Astrophotography Album — built into
`Start Album.exe` at the repo root.

Runs as a standalone desktop app: rescans photos/, starts serve.py's
server on a background thread, then opens the album in a native window
(pywebview → Edge WebView2). Closing the window stops the server. The
server still binds 0.0.0.0, so a phone on the same WiFi can reach the
album while the window is open.

The EXE bundles a Python runtime but deliberately does NOT bundle the
app: at startup it locates rescan.py / serve.py next to itself and runs
those, so the album keeps serving current code and photos as the repo
evolves.

Fallbacks: `--browser` forces the old open-in-browser behaviour; it is
also used automatically if the native window can't start (e.g. WebView2
runtime missing).

`--devtools` opens the native window with WebView2's inspector enabled,
so right-click → Inspect works inside the app. Off by default because
pywebview's debug mode also enables the context menu and keeps a devtools
process alive for the life of the window; this is a thing you ask for
when you are debugging, not something an observing session should carry.
The album's own 🛠 System drawer shows the DEPOSIT runner's log, which is
server-side — nothing the page's JavaScript does reaches it, so this flag
is the only way to see the console from inside the native window.

Loading screen (owner, 2026-11-26: "it just took a bit to pop up ... maybe it
needs a fast loading screen"): the window needs ~20 s (unpacking, then the
rescan) and nothing showed meanwhile, so a launch looked like it had failed and
got repeated. The EXE now carries a PyInstaller splash image that the
bootloader shows the instant it starts, before anything is unpacked; this
script writes the current step onto it and closes it when the album window
is showing.

Closing while a pipeline stage runs stops that stage (the server dies with the
window). 2026-11-26 a minimised window was closed mid-Recondition and the run
died with it, so closing now asks first while a stage is running.

Build (from repo root) — the spec carries the splash settings:
  python -m PyInstaller --noconfirm tools\\album_launcher.spec
"""

from __future__ import annotations

import os
import runpy
import socket
import sys
import threading
import time
import urllib.request
import webbrowser

# Imported only so PyInstaller bundles everything serve.py / rescan.py use —
# they are loaded from source at runtime via runpy, invisible to freeze
# analysis.
import concurrent.futures  # noqa: F401
import http.server         # noqa: F401
import json                # noqa: F401
import math                # noqa: F401
import re                  # noqa: F401
import shutil              # noqa: F401
import socketserver        # noqa: F401
import subprocess          # noqa: F401
import tempfile            # noqa: F401
import urllib.error        # noqa: F401
import urllib.parse        # noqa: F401

try:
    import truststore      # noqa: F401  (serve.py uses it when available)
except ImportError:
    pass
try:
    # serve.py's run detection, ⏸ Pause / ▶ Resume and the pipeline test's automatic pause
    # (2026-11-29): without it in the EXE they all silently found "nothing rendering"
    import psutil          # noqa: F401
except ImportError:
    pass

DEFAULT_PORT = 8765

# Console (if any) may use a legacy codepage that can't encode the app's
# banner/arrow glyphs — reconfigure rather than crash. In --noconsole
# builds the streams are null writers; leave those alone.
for _stream in (sys.stdout, sys.stderr):
    if _stream is not None and hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


WINDOW_TITLE = "Astro Album Control Center"     # owner 2026-11-29: the app's name
SINGLETON_PORT = 8764     # held open for the process lifetime as the token

# Owner 2026-12-17: "We should design the app to be non intrusive so the loading part should not steal screen focus
# (it also spawns a bunch of terminals which then close without using a proper loading bar)". The bootloader's splash
# was an always-on-top window that took the focus (from a game, too). The album window now opens first, WITHOUT taking
# the focus, showing this loading bar while the photos are rescanned and the server starts; once the album is in it,
# the window becomes an ordinary one (a click gives it the keyboard). serve.py keeps its child programs windowless.
LOADING_HTML = """<!doctype html><html><head><meta charset="utf-8"><style>
html,body{margin:0;height:100%;background:#0b0d12;color:#c7d2fe;font:15px Segoe UI,system-ui,sans-serif}
.box{position:absolute;left:50%;top:46%;transform:translate(-50%,-50%);width:min(520px,80vw)}
h1{font-size:20px;font-weight:600;margin:0 0 18px;color:#e0e7ff}
.bar{height:8px;background:#1e2233;border-radius:4px;overflow:hidden}
.fill{height:100%;width:2%;background:#6366f1;transition:width .6s ease}
.step{margin-top:12px;font-size:13px;color:#94a3b8}
</style></head><body><div class="box"><h1>Astro Album Control Center</h1>
<div class="bar"><div class="fill" id="f"></div></div><div class="step" id="s">Starting…</div></div>
<script>function setStep(p,t){document.getElementById('f').style.width=p+'%';document.getElementById('s').textContent=t}</script>
</body></html>"""
NOACTIVATE = 0x08000000
_singleton_sock = None    # module-level so it is never garbage-collected

# Owner 2026-12-17, after the first cut: "I like the little splash, I'm wondering where it went, and the loading bar
# should be in the splash scnreen." The bootloader's splash is back (on screen a moment after the double-click, NOT
# always on top), with the loading bar drawn in its text strip. The album window loads off screen without the focus and
# comes into place when the album is in it; it is brought to the front only if the user is still waiting on the splash.
# A restart by a tool passes --background (and PYINSTALLER_SUPPRESS_SPLASH_SCREEN=1): no splash, the window minimized.
BAR_CELLS = 24


def bar_text(pct: int, text: str, detail: str = "") -> str:
    """The splash's one line, "percent|step|detail": its script (album_launcher.spec) draws the bar, the percentage,
    the step beside the bar and the detail under it. One line only, so no newline or bar reaches it."""
    clean = lambda s: " ".join(str(s).replace("|", "/").split())[:110]
    return f"{max(0, min(100, int(pct)))}|{clean(text)}|{clean(detail)}"


class SplashLines:
    """Stands in for stdout while a repo script runs: each line it prints becomes the splash's detail (at most five a
    second), and the bar creeps from lo toward hi as lines arrive."""
    def __init__(self, step: str, lo: int, hi: int, first: str):
        self.step, self.lo, self.hi, self.n, self.buf, self.t = step, lo, hi, 0, "", 0.0
        self.under = sys.stdout
        splash(bar_text(lo, step, first))

    def write(self, s: str) -> int:
        if self.under is not None:
            try:
                self.under.write(s)
            except Exception:
                pass
        self.buf += s
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            if line.strip() and time.time() - self.t > 0.2:
                self.n += 1
                self.t = time.time()
                splash(bar_text(min(self.hi, self.lo + 3 * self.n), self.step, line.strip()))
        return len(s)

    def flush(self) -> None:
        pass


def quiet_webview_focus() -> None:
    """pywebview's BrowserForm.on_shown hands WebView2 the keyboard even when the window was made with focus=False, and
    WebView2 then pulls its window to the front on each page load. Measured 12-17 with an off-screen test window: stock
    took the foreground 1.1 s in, patched never (show + two loads); the app itself took it 3 times while starting. The
    keyboard now waits for the user's click."""
    try:
        from webview.platforms import winforms as WF
    except Exception:
        return
    form = WF.BrowserView.BrowserForm
    if getattr(form, "_album_quiet", False):
        return
    shown = form.on_shown

    def on_shown(self, *a):
        if self.pywebview_window.focus:
            return shown(self, *a)
        self.shown.set()

    form.on_shown = on_shown
    form._album_quiet = True


def centre_splash() -> None:
    """Owner 2026-12-19: "you can have the splash appear in the middle of the screen and you don't need it on the side".
    The bootloader (the parent process) centres its splash on what its Tk takes for the screen; this moves it to the
    middle of the work area of the monitor the pointer is on, where the user is looking. Nothing moves when it is
    already there."""
    if os.name != "nt" or not getattr(sys, "frozen", False):
        return
    try:
        import ctypes
        import ctypes.wintypes as wt

        class MONITORINFO(ctypes.Structure):
            _fields_ = [("cbSize", wt.DWORD), ("rcMonitor", wt.RECT), ("rcWork", wt.RECT), ("dwFlags", wt.DWORD)]
        u = ctypes.windll.user32
        mine = (os.getpid(), os.getppid())
        found = []

        @ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)
        def each(h, _):
            pid = wt.DWORD()
            u.GetWindowThreadProcessId(h, ctypes.byref(pid))
            if pid.value in mine and u.IsWindowVisible(h):
                r = wt.RECT()
                u.GetWindowRect(h, ctypes.byref(r))
                if 500 <= r.right - r.left <= 1400 and 250 <= r.bottom - r.top <= 900:     # the 840 x 450 splash
                    found.append((h, r))
            return True
        u.EnumWindows(each, 0)
        pt = wt.POINT()
        u.GetCursorPos(ctypes.byref(pt))
        mi = MONITORINFO()
        mi.cbSize = ctypes.sizeof(mi)
        if not u.GetMonitorInfoW(u.MonitorFromPoint(pt, 2), ctypes.byref(mi)):          # MONITOR_DEFAULTTONEAREST
            return
        work = mi.rcWork
        for h, r in found:
            w, ht = r.right - r.left, r.bottom - r.top
            x = work.left + max(0, (work.right - work.left - w) // 2)
            y = work.top + max(0, (work.bottom - work.top - ht) // 2)
            if abs(x - r.left) > 2 or abs(y - r.top) > 2:
                u.SetWindowPos(h, 0, x, y, 0, 0, 0x0001 | 0x0004 | 0x0010)              # NOSIZE | NOZORDER | NOACTIVATE
    except Exception:
        pass


# what the album page holds so far, read from the page itself (no place: only whether it has one)
PAGE_FACTS = """(() => { const o = {};
  try { o.cat = ((CATALOG && CATALOG.objects) || []).length; } catch (e) {}
  try { o.objs = Object.keys((PHOTOS && PHOTOS.byObject) || {}).length; } catch (e) {}
  try { o.loc = state.lat != null; o.wx = !!(state.weather && state.weatherFor); o.err = state.weatherError || "";
        o.src = state.weatherSource || ""; } catch (e) {}
  return JSON.stringify(o); })()"""


def album_ready(win, wait_s: float = 25.0) -> None:
    """Owner 2026-12-19: "the splash can wait until the weather loads in before it opens the app". The page has an
    answer from the weather server (a forecast, or the reason there is none: state.weatherError), or wait_s passed.
    Meanwhile the splash says what the page has loaded so far."""
    t0 = time.time()
    last = None
    while time.time() - t0 < wait_s:
        try:
            raw = win.evaluate_js(PAGE_FACTS)
            o = json.loads(raw) if isinstance(raw, str) else {}
        except Exception:
            o = {}
        album = f"Album: {o.get('cat', 0):,} catalogue objects, {o.get('objs', 0):,} with photos"
        if o.get("wx") or o.get("err"):
            done = f"forecast in from {o.get('src') or 'the forecast server'}" if o.get("wx") else f"no forecast: {o.get('err')}"
            splash(bar_text(100, "Ready", f"{album}  ·  Weather: {done}"))
            time.sleep(0.5)                              # the forecast's paint, and a moment to read it
            return
        if not o.get("cat"):
            msg = (85, "Loading the album page…", "Reading the catalogue and the photo list")
        elif not o.get("loc"):
            msg = (90, "Finding your location…", f"{album}  ·  Weather waits for the location")
        else:
            msg = (min(99, 93 + int(time.time() - t0) // 3), "Loading the weather…", f"{album}  ·  Asking the forecast server")
        if msg != last:
            splash(bar_text(*msg))
            last = msg
        time.sleep(0.25)
    splash(bar_text(100, "Ready", "The weather is still on its way: the album shows it when it lands"))


def user_waiting() -> bool:
    """Is the user still looking at the splash or the album (the foreground belongs to this process or to the
    bootloader that draws the splash), or at nothing at all?"""
    if os.name != "nt":
        return True
    try:
        import ctypes
        import ctypes.wintypes as wt
        u = ctypes.windll.user32
        h = u.GetForegroundWindow()
        if not h:
            return True
        pid = wt.DWORD()
        u.GetWindowThreadProcessId(h, ctypes.byref(pid))
        return pid.value in (os.getpid(), os.getppid())
    except Exception:
        return False


def place_window(title: str, show_cmd: int) -> bool:
    """Centre the window on the work area, keeping its size, with show_cmd (4 = shown, not activated; 7 = minimized,
    not activated): one SetWindowPlacement, so it never flashes through an activation."""
    if os.name != "nt":
        return False
    try:
        import ctypes
        import ctypes.wintypes as wt

        class PLACEMENT(ctypes.Structure):
            _fields_ = [("length", wt.UINT), ("flags", wt.UINT), ("showCmd", wt.UINT), ("ptMin", wt.POINT),
                        ("ptMax", wt.POINT), ("rc", wt.RECT)]
        u = ctypes.windll.user32
        hwnd = u.FindWindowW(None, title)
        if not hwnd:
            return False
        p = PLACEMENT()
        p.length = ctypes.sizeof(p)
        u.GetWindowPlacement(hwnd, ctypes.byref(p))
        w, h = p.rc.right - p.rc.left, p.rc.bottom - p.rc.top
        work = wt.RECT()
        u.SystemParametersInfoW(0x30, 0, ctypes.byref(work), 0)          # SPI_GETWORKAREA
        x = work.left + max(0, (work.right - work.left - w) // 2)
        y = work.top + max(0, (work.bottom - work.top - h) // 2)
        p.rc = wt.RECT(x, y, x + w, y + h)
        p.showCmd = show_cmd
        return bool(u.SetWindowPlacement(hwnd, ctypes.byref(p)))
    except Exception:
        return False


def bring_forward(title: str) -> None:
    try:
        import ctypes
        u = ctypes.windll.user32
        hwnd = u.FindWindowW(None, title)
        if hwnd:
            u.SetForegroundWindow(hwnd)
    except Exception:
        pass


def claim_single_instance() -> bool:
    """True if we are the only instance; False if one is already running.

    Without this, every launch called find_free_port(), got a DIFFERENT free
    port, and started a whole new server + WebView2 stack — so a few
    double-clicks left a pile of duplicate windows and dozens of orphaned
    msedgewebview2 processes (measured before the fix: 7 launcher processes,
    4 windows, 37 webview processes).

    An exclusive socket bind, not a named mutex. A mutex is claimed by our
    Python code, which in a PyInstaller --onefile build only starts AFTER
    the bootloader has spent several seconds unpacking; two launches inside
    that gap both find no mutex and both proceed (measured: 3 rapid cold
    launches still produced 2 windows). Binding is decided by the OS at
    whatever moment each process reaches it, so exactly one wins no matter
    how the startup times interleave. It is also self-cleaning: a crashed
    instance releases the port, where a lock FILE would need stale-entry
    handling.

    No SO_REUSEADDR here — exclusivity is the entire point.
    """
    global _singleton_sock
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.bind(("127.0.0.1", SINGLETON_PORT))
        s.listen(1)
        _singleton_sock = s
        return True
    except OSError:
        s.close()
        return False


def focus_existing_window(wait_s: float = 90.0) -> bool:
    """Bring the already-running album window to the front.

    Waits, because the instance that won the race may still be unpacking or
    rescanning and have no window yet — that is the common case for a
    double-click, and giving up instantly would look like nothing happened.
    """
    if os.name != "nt":
        return False
    try:
        import ctypes
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        deadline = time.monotonic() + wait_s
        while True:
            hwnd = user32.FindWindowW(None, WINDOW_TITLE)
            if hwnd:
                user32.ShowWindow(hwnd, 9)     # SW_RESTORE (un-minimise)
                user32.SetForegroundWindow(hwnd)
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.5)
    except Exception:
        return False


def splash(text: str | None = None, close: bool = False) -> None:
    """Write a step onto the bootloader's loading screen, or close it.

    pyi_splash only exists inside an EXE built with a splash; run as a plain
    script this does nothing."""
    try:
        import pyi_splash  # type: ignore[import-not-found]
    except ImportError:
        return
    try:
        if close:
            pyi_splash.close()
        elif text and pyi_splash.is_alive():
            pyi_splash.update_text(text)
    except Exception:
        pass


def stage_running(url: str) -> bool:
    """Is a System Actions stage running in this album's server right now?"""
    try:
        with urllib.request.urlopen(url + "/system-actions", timeout=3) as r:
            return bool(json.loads(r.read().decode("utf-8")).get("running"))
    except Exception:
        return False


def confirm_close_while_running(url: str) -> bool:
    """False (= keep the window open) if a stage runs and the owner says no."""
    if os.name != "nt" or not stage_running(url):
        return True
    try:
        import ctypes
        MB_YESNO, MB_ICONWARNING, MB_DEFBUTTON2, MB_TOPMOST, IDYES = 0x4, 0x30, 0x100, 0x40000, 6
        answer = ctypes.windll.user32.MessageBoxW(
            None,
            "A pipeline run is still going (System Actions).\n\n"
            "It keeps running after the album closes (its output goes to a log file, "
            "not through the album, since 2026-11-29). Open the album again to watch it.\n\n"
            "Close the album?",
            WINDOW_TITLE + ": run in progress",
            MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON2 | MB_TOPMOST)
        return answer == IDYES
    except Exception:
        return True


def repo_root() -> str:
    if getattr(sys, "frozen", False):          # running as the built EXE
        return os.path.dirname(os.path.abspath(sys.executable))
    # running as a plain script from tools/
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def find_free_port(start: int) -> int:
    for candidate in range(start, start + 50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("0.0.0.0", candidate))
                return candidate
            except OSError:
                continue
    return start  # serve.py walks forward on its own as a fallback


def run_script(path: str, argv: list[str]) -> None:
    """Execute a repo script as __main__, tolerating its sys.exit()."""
    sys.argv = argv
    try:
        runpy.run_path(path, run_name="__main__")
    except SystemExit as e:
        if e.code not in (0, None):
            print(f"warning: {os.path.basename(path)} exited with {e.code}")


def window_can_take_focus(title: str) -> None:
    """Undo the no-focus opening: from now on a click on the window gives it the keyboard as usual."""
    if os.name != "nt":
        return
    try:
        import ctypes
        u = ctypes.windll.user32
        hwnd = u.FindWindowW(None, title)
        if hwnd:
            u.SetWindowLongW(hwnd, -20, u.GetWindowLongW(hwnd, -20) & ~NOACTIVATE)
    except Exception:
        pass


def wait_for_server(url: str, timeout_s: float = 20.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2):
                return True
        except Exception:
            time.sleep(0.3)
    return False


def main() -> int:
    root = repo_root()
    os.chdir(root)
    centre_splash()

    # Already running? Focus that window and leave, rather than starting a
    # second server on a second port with a second WebView2 stack.
    if not claim_single_instance():
        # A failed bind is positive proof another instance is alive, so exit
        # QUIETLY. An earlier version popped a "window not found" MessageBox
        # here, and because that box was given WINDOW_TITLE as its caption it
        # showed up as a second window titled "Astrophotography Album" —
        # looking exactly like the duplicate-window bug being fixed. It fired
        # on every rapid double-click, since the real window needs ~22s
        # (mostly rescan) and the wait was 20s.
        splash("Already open: bringing the album forward…")
        focus_existing_window()
        splash(close=True)
        return 0

    serve_path = os.path.join(root, "src", "serve.py")
    rescan_path = os.path.join(root, "src", "rescan.py")
    if not os.path.exists(serve_path):
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(
                None,
                f"serve.py not found next to this EXE ({root}).\n"
                "Put 'Start Album.exe' in the astrophotography repo root.",
                WINDOW_TITLE, 0x10)
        except Exception:
            print(f"error: serve.py not found next to this EXE ({root})")
        return 1

    port = find_free_port(DEFAULT_PORT)
    url = f"http://127.0.0.1:{port}"
    server = threading.Thread(
        target=run_script, args=(serve_path, ["serve.py", str(port)]),
        daemon=True)

    def start_up(step=lambda pct, text: None) -> None:
        """Rescan, then the server; `step` moves the loading bar."""
        if os.path.exists(rescan_path):
            step(15, "Rescanning photos…")
            out, sys.stdout = sys.stdout, SplashLines("Rescanning photos…", 15, 65, "src/rescan.py: reading photos/ against the catalogue")
            try:
                run_script(rescan_path, ["rescan.py"])
            finally:
                sys.stdout = out
        step(70, "Starting the server…")
        splash(bar_text(70, "Starting the server…", f"src/serve.py on port {port}: photos, plans, weather and the dome"))
        server.start()
        wait_for_server(url)
        splash(bar_text(80, "Opening the album…", f"Loading the album page from {url}"))

    if "--browser" not in sys.argv:
        try:
            import webview
            background = "--background" in sys.argv   # a restart by a tool: nothing comes to the front
            quiet_webview_focus()
            splash(bar_text(8, "Opening the window…", "Starting WebView2 for the album window (kept off screen until it is ready)"))
            # off screen until the album is in it: the splash carries the loading bar meanwhile
            win = webview.create_window(
                WINDOW_TITLE, html=LOADING_HTML, focus=False, background_color="#0b0d12",
                width=1280, height=900, min_size=(700, 500), x=-20000, y=-20000)
            # returning False from a closing handler keeps the window open
            win.events.closing += lambda: confirm_close_while_running(url)

            def boot() -> None:
                def step(pct: int, text: str) -> None:
                    splash(bar_text(pct, text))
                    try:
                        win.evaluate_js(f"setStep({pct}, {json.dumps(text)})")
                    except Exception:
                        pass
                start_up(step)
                win.load_url(url)
                t_end = time.time() + 10
                while time.time() < t_end and not str(win.get_current_url() or "").startswith(url):
                    time.sleep(0.2)
                time.sleep(1.0)                          # the album's first paint
                album_ready(win)
                waiting = user_waiting() and not background
                win.focus = True                     # pywebview re-checks this on every activation
                window_can_take_focus(WINDOW_TITLE)
                place_window(WINDOW_TITLE, 7 if background else 4)
                if waiting:
                    bring_forward(WINDOW_TITLE)          # the user is watching the splash: hand them the album
                splash(close=True)
            # webview.start(func) runs boot on its own thread once the window exists
            # debug=True gives the WebView2 window its inspector and context
            # menu. Passed positionally nowhere and by keyword here because
            # pywebview has moved this argument between versions; a keyword
            # that an older build does not know raises TypeError, which the
            # except below turns into "native window unavailable" and a
            # silent fall back to the browser — so the retry is explicit.
            devtools = "--devtools" in sys.argv
            if devtools:
                print(f"devtools enabled — right-click → Inspect ({url})")
            try:
                webview.start(boot, debug=devtools)
            except TypeError:
                if devtools:
                    print("this pywebview does not accept debug=; "
                          "use --browser for a console")
                webview.start(boot)
            return 0  # window closed → daemon server thread dies with us
        except Exception as e:
            print(f"native window unavailable ({e}); falling back to browser")

    # Legacy behaviour: open the default browser and keep serving until
    # the process is stopped.
    splash(close=True)
    if not server.is_alive():
        start_up()
    webbrowser.open(url)
    server.join()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nStopped.")
