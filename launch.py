"""Start Astro Album Control Center: its own server on port 8790 and its own window. Closing the window stops both.
Run it with the Python that has requirements.txt installed: python launch.py"""
import socket, subprocess, sys, time, webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP, PORT = HERE / "app", 8790
LIBRARY = ('photos', 'siril', 'renders', 'seestar_stash', 'shipping_review/review', 'shipping_review/confirm', 'shipping_review/deny', 'data/science')
for d in LIBRARY:                                   # git keeps no empty folders; the app expects these
    (APP / d).mkdir(parents=True, exist_ok=True)
# The shipped starting data lives in app/defaults (tracked); the app's own app/data and app/photos are yours (ignored
# by git: they will hold your location). A file is copied in only when it is missing, so nothing of yours is replaced.
for top in ("data", "photos"):
    base = APP / "defaults" / top
    for f in base.rglob("*") if base.exists() else []:
        if f.is_file():
            dst = APP / top / f.relative_to(base)
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(f.read_bytes())
py = sys.executable
if py.lower().endswith("pythonw.exe"):              # the server wants a console-less python, not pythonw's missing stdout
    py = py[:-len("pythonw.exe")] + "python.exe"
srv = subprocess.Popen([py, str(APP / "src" / "serve.py"), str(PORT)], cwd=str(APP),
                       stdout=subprocess.DEVNULL, stderr=open(HERE / "server.log", "w"),
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
for _ in range(150):
    try:
        socket.create_connection(("127.0.0.1", PORT), 0.2).close()
        break
    except OSError:
        time.sleep(0.1)
url = f"http://127.0.0.1:{PORT}/"
try:
    import webview
    webview.create_window("Astro Album Control Center", url, width=1400, height=900)
    webview.start(private_mode=False, storage_path=str(HERE / "profile"))
except Exception:
    webbrowser.open(url)
    try:
        srv.wait()
    except KeyboardInterrupt:
        pass
srv.terminate()
