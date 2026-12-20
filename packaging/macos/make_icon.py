"""Pad the 1024 px render of app/web/icons/icon.svg to the standard macOS icon grid (art ~824 px centred on a
1024 px transparent canvas), so the app icon sits at the same size as other apps in the Dock and Finder.

    python3 make_icon.py <render-1024.png> <out-1024.png>
"""
import sys

from PIL import Image

src, out = sys.argv[1], sys.argv[2]
art = Image.open(src).convert("RGBA").resize((824, 824), Image.LANCZOS)
canvas = Image.new("RGBA", (1024, 1024), (0, 0, 0, 0))
canvas.paste(art, (100, 100), art)
canvas.save(out)
