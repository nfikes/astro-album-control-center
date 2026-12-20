"""Start Astro Album Control Center: its own server on port 8790 and its own window. Closing the window stops both.
Run it with the Python that has requirements.txt installed: python launch.py

The Windows installer's start-up script sets AACC_SPLASH=1: the window then opens at once on a small start page while
the library is prepared and the server starts, instead of after them (12-20 Windows test: 33 s of nothing)."""
import base64, json, os, shutil, socket, subprocess, sys, threading, time, webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP, PORT = HERE / "app", 8790
TITLE = "Astro Album Control Center"
URL = f"http://127.0.0.1:{PORT}/"
LIBRARY = ('photos', 'siril', 'renders', 'seestar_stash', 'shipping_review/review', 'shipping_review/confirm', 'shipping_review/deny', 'data/science')
SRV, CLOSED, LOCK = None, False, threading.Lock()


def first_copy() -> bool:
    """Windows: one copy at a time. A second click during the first start would fight it for the port, so it brings
    the open window forward instead. The installer looks for the same named mutex before it replaces any files."""
    if os.name != "nt" or os.environ.get("AACC_ONE_COPY") == "held":   # the installer's win_start.pyw holds it already
        return True
    import ctypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    globals()["_MUTEX"] = k32.CreateMutexW(None, False, "AstroAlbumControlCenter")
    if ctypes.get_last_error() != 183:                   # ERROR_ALREADY_EXISTS
        return True
    u32 = ctypes.WinDLL("user32")
    hwnd = u32.FindWindowW(None, TITLE)
    if hwnd:
        u32.ShowWindow(hwnd, 9)                          # SW_RESTORE
        u32.SetForegroundWindow(hwnd)
    return False


def seed(progress=None) -> None:
    """The shipped starting data lives in app/defaults (tracked); the app's own app/data and app/photos are yours
    (ignored by git: they will hold your location). A file is copied in only when it is missing, so nothing of yours
    is replaced."""
    for d in LIBRARY:                                    # git keeps no empty folders; the app expects these
        (APP / d).mkdir(parents=True, exist_ok=True)
    todo = []
    for top in ("data", "photos"):
        base = APP / "defaults" / top
        for f in base.rglob("*") if base.exists() else []:
            if f.is_file():
                dst = APP / top / f.relative_to(base)
                if not dst.exists():
                    todo.append((f, dst))
    for i, (f, dst) in enumerate(todo, 1):
        if CLOSED:
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        part = dst.with_name(dst.name + ".part")         # a start cut short never leaves half a file in place
        shutil.copyfile(f, part)
        os.replace(part, dst)
        if progress and (i % 40 == 0 or i == len(todo)):
            progress(i, len(todo))


def start_server():
    log = HERE / "server.log"
    try:
        os.replace(log, HERE / "server.log.1")           # keep the previous run's log: a crash and a relaunch must
    except OSError:                                      # not wipe the evidence (12-20 Windows test)
        pass
    py = sys.executable
    if py.lower().endswith("pythonw.exe"):          # the server wants a console-less python, not pythonw's missing stdout
        py = py[:-len("pythonw.exe")] + "python.exe"
    return subprocess.Popen([py, str(APP / "src" / "serve.py"), str(PORT)], cwd=str(APP),
                            stdout=subprocess.DEVNULL, stderr=open(log, "w"),
                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def wait_port(seconds: float) -> bool:
    end = time.time() + seconds
    while time.time() < end:
        if SRV is not None and SRV.poll() is not None:
            return False                                 # the server stopped: server.log says why
        try:
            socket.create_connection(("127.0.0.1", PORT), 0.2).close()
            return True
        except OSError:
            time.sleep(0.1)
    return False


def splash_html() -> str:
    pic = APP / "web" / "icons" / "splash.png"
    img = ('<img alt="" src="data:image/png;base64,' + base64.b64encode(pic.read_bytes()).decode() + '">'
           if pic.is_file() else "<h1>" + TITLE + "</h1>")
    return ("<!doctype html><html><head><meta charset='utf-8'><title>" + TITLE + "</title><style>"
            "html,body{margin:0;height:100%;background:#0a0d1a;color:#9aa3c7;cursor:progress;"
            "font:13px 'Segoe UI',system-ui,-apple-system,sans-serif}"
            "main{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:18px}"
            "img{width:min(560px,70vw);border-radius:10px;box-shadow:0 8px 40px #000a}h1{color:#e7ecff;font-weight:500}"
            ".bar{width:min(360px,50vw);height:4px;background:#1a2140;border-radius:2px;overflow:hidden}"
            "#fill{height:100%;width:30%;background:#7aa2ff;border-radius:2px;animation:s 1.3s ease-in-out infinite}"
            "#fill.known{animation:none;transition:width .25s}@keyframes s{0%{margin-left:-30%}100%{margin-left:100%}}"
            "#msg{min-height:1.3em}</style></head><body><main>" + img +
            "<div class='bar'><div id='fill'></div></div><div id='msg'>Starting...</div></main></body></html>")


def say(win, text: str, frac=None) -> None:
    js = "document.getElementById('msg').textContent=" + json.dumps(text) + ";"
    if frac is not None:
        js += ("var f=document.getElementById('fill');f.className='known';f.style.width='"
               + str(round(100 * frac)) + "%';")
    try:
        win.evaluate_js(js)
    except Exception:  # noqa: BLE001 -- the window may already be closed
        pass


def boot(win) -> None:
    """Runs beside the open window: library, server, then the app replaces the start page."""
    global SRV
    try:
        seed(lambda i, n: say(win, f"Preparing your library: {i:,} of {n:,} files (first start only)", i / n))
        with LOCK:
            if CLOSED:
                return
            SRV = start_server()
        say(win, "Starting the app...")
        if wait_port(120):
            win.load_url(URL)
        elif not CLOSED:
            say(win, f"The app did not start. The reason is in {HERE / 'server.log'}")
    except Exception as e:  # noqa: BLE001 -- say it in the window rather than vanish
        say(win, f"The app did not start ({type(e).__name__}: {e}). Details: {HERE / 'server.log'}")


def main() -> None:
    global SRV, CLOSED
    if not first_copy():
        return
    try:
        import webview
    except Exception:  # noqa: BLE001 -- no pywebview (or no GUI toolkit on Linux): the browser instead
        webview = None
    shown = False
    if webview is not None and os.environ.get("AACC_SPLASH") == "1":
        try:
            win = webview.create_window(TITLE, html=splash_html(), width=1400, height=900, background_color="#0a0d1a")
            webview.start(boot, (win,), private_mode=False, storage_path=str(HERE / "profile"))
            shown = True
        except Exception:  # noqa: BLE001 -- the window could not open: carry on as below
            webview = None
    if not shown:
        with LOCK:
            if SRV is None:
                seed()
                SRV = start_server()
        wait_port(60)
        try:
            if webview is None:
                raise RuntimeError("no window toolkit")
            webview.create_window(TITLE, URL, width=1400, height=900)
            webview.start(private_mode=False, storage_path=str(HERE / "profile"))
        except Exception:  # noqa: BLE001
            webbrowser.open(URL)
            try:
                SRV.wait()
            except KeyboardInterrupt:
                pass
    with LOCK:
        CLOSED = True
        if SRV is not None:
            SRV.terminate()


main()
