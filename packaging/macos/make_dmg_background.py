"""Draw the DMG window background: dark sky, an arrow from the app folder to Applications, and two lines of text.
Writes dmg_background.png (540x380) and dmg_background@2x.png (1080x760); build_dmg.sh joins them into a
Retina TIFF. Nothing personal in it: generated stars, fixed text.

    python3 make_dmg_background.py <out-dir>
"""
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 540, 380
LEFT, RIGHT, ICON_Y = 140, 400, 175          # icon centres, kept in step with dmg_settings.py


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    names = (["/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/Helvetica.ttc"] if not bold else
             ["/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/Helvetica.ttc"])
    for n in names:
        try:
            f = ImageFont.truetype(n, size)
            if bold:
                try:
                    f.set_variation_by_name("Semibold")
                except Exception:  # noqa: BLE001
                    pass
            return f
        except OSError:
            continue
    return ImageFont.load_default()


def draw(scale: int) -> Image.Image:
    w, h = W * scale, H * scale
    img = Image.new("RGB", (w, h))
    px = img.load()
    for y in range(h):                                  # vertical gradient, the app's night palette
        t = y / (h - 1)
        c = (int(18 + 6 * (1 - t)), int(20 + 8 * (1 - t)), int(42 + 18 * (1 - t)))
        for x in range(w):
            px[x, y] = c
    d = ImageDraw.Draw(img)
    rnd = random.Random(31)                              # fixed seed: the same stars every build
    for _ in range(140):
        x, y = rnd.uniform(0, w), rnd.uniform(0, h)
        ys = y / scale
        if 28 < ys < 70 or 296 < ys < 345 or (ICON_Y - 80 < ys < ICON_Y + 95 and (
                abs(x / scale - LEFT) < 85 or abs(x / scale - RIGHT) < 85)):
            continue                                     # keep text and the icons (and their labels) clean
        r = rnd.choice((0.5, 0.6, 0.8, 1.0, 1.3)) * scale
        a = rnd.randint(90, 220)
        d.ellipse((x - r, y - r, x + r, y + r), fill=(a, a, min(255, a + 20)))
    # arrow between the two icons
    glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    g = ImageDraw.Draw(glow)
    x0, x1, y = (LEFT + 78) * scale, (RIGHT - 78) * scale, ICON_Y * scale
    g.line((x0, y, x1 - 14 * scale, y), fill=(150, 130, 230, 255), width=5 * scale)
    g.polygon([(x1, y), (x1 - 22 * scale, y - 13 * scale), (x1 - 22 * scale, y + 13 * scale)], fill=(150, 130, 230, 255))
    img.paste(glow.filter(ImageFilter.GaussianBlur(4 * scale)), (0, 0), glow.filter(ImageFilter.GaussianBlur(4 * scale)))
    img.paste(glow, (0, 0), glow)
    d = ImageDraw.Draw(img)
    title = "Drag to Applications to install"
    f1 = font(17 * scale, bold=True)
    tw = d.textlength(title, font=f1)
    d.text(((w - tw) / 2, 38 * scale), title, font=f1, fill=(236, 236, 248))
    f2 = font(11 * scale)
    for i, line in enumerate((
            "First launch: if macOS says it could not verify the app, open",
            "System Settings → Privacy & Security and click Open Anyway.")):
        lw = d.textlength(line, font=f2)
        d.text(((w - lw) / 2, (308 + 16 * i) * scale), line, font=f2, fill=(170, 170, 195))
    return img


out = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
draw(1).save(out / "dmg_background.png")
draw(2).save(out / "dmg_background@2x.png")
