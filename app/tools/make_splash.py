#!/usr/bin/env python3
"""Make web/icons/splash.png: the loading screen Start Album.exe shows the
instant it is double-clicked (PyInstaller splash, see album_launcher.spec).

    python tools/make_splash.py                     # the album's newest M 42
    python tools/make_splash.py --src <image>       # any render (2026-11-28: the plan v2 M 42)

A band of one of our own photos (M 42), darkened, with the album's name. The
bottom strip is left plain: the launcher writes its current step there.
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFont

ROOT = Path(__file__).resolve().parent.parent
W, H = 840, 450                 # owner 2026-11-29: "make the app splash a bit bigger" (was 560 x 300)
SRC = sorted((ROOT / "photos").glob("M 42_*_conditioned.jpg"))[-1]
FONTS = Path(r"C:\Windows\Fonts")


def main() -> None:
    import sys
    src = Path(sys.argv[sys.argv.index("--src") + 1]) if "--src" in sys.argv else SRC
    im = Image.open(src).convert("RGB")
    # the nebula's middle, cropped to the splash's shape
    w, h = im.size
    ch = int(w * H / W)
    top = max(0, h // 2 - ch // 2)
    im = im.crop((0, top, w, top + ch)).resize((W, H), Image.LANCZOS)
    im = ImageEnhance.Brightness(im).enhance(0.55)
    d = ImageDraw.Draw(im, "RGBA")
    d.rectangle((0, H - 64, W, H), fill=(10, 12, 24, 235))          # status strip
    d.rectangle((0, 0, W - 1, H - 1), outline=(80, 92, 140, 255))
    big = ImageFont.truetype(str(FONTS / "segoeuib.ttf"), 46)
    d.text((38, 40), "Astro Album Control Center", font=big, fill=(240, 242, 255, 255))
    out = ROOT / "web" / "icons" / "splash.png"
    im.save(out, optimize=True)
    print(f"{out.relative_to(ROOT)}  {W}x{H}  from {src.name}")


if __name__ == "__main__":
    main()
