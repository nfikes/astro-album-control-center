#!/usr/bin/env python3
"""Obstruction Dome: opens the miniature sky dome (web/horizon_dome.html, served by the running album on port 8765)
in its own window. Owner 2026-12-18: "make an APP with a miniature sky dome with those 8 images and then I can draw an
elevation line for the obstruction pattern". Double-click "Obstruction Dome.bat" in the repo folder.

New photos: put them in data/horizon_photos/<name>/ named by bearing (N.JPG, NE.JPG ... or 135.jpg), add
shots.json {"alt": 40} if they were not taken at 40 deg, then run  python tools/horizon_pano.py --photos <that folder>.
"""
import sys
import urllib.request
import webbrowser

URL = "http://127.0.0.1:8765/horizon_dome.html"


def album_up() -> bool:
    try:
        req = urllib.request.Request(URL, headers={"User-Agent": "astrophotography-album/1.0 (local desktop app)"})
        with urllib.request.urlopen(req, timeout=4) as r:
            return r.status == 200
    except Exception:
        return False


def main() -> int:
    if not album_up():
        try:
            import tkinter
            from tkinter import messagebox
            tkinter.Tk().withdraw()
            messagebox.showinfo("Obstruction Dome", "Start the album first (Start Album.exe): the dome is served by it.")
        except Exception:
            print("Start the album first (Start Album.exe): the dome is served by it.")
        return 1
    try:
        import webview
    except ImportError:
        webbrowser.open(URL)
        return 0
    webview.create_window("Obstruction Dome", URL, width=1320, height=900, background_color="#0a0d1a")
    webview.start()
    return 0


if __name__ == "__main__":
    sys.exit(main())
