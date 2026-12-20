"""Make the 1024 px macOS app icon: the artwork on the standard macOS icon grid (an ~824 px rounded square centred
on a transparent 1024 px canvas, with a soft shadow), like other apps in the Dock and Finder.

    python3 make_icon.py <artwork.png> <out-1024.png>

The artwork is any square image (packaging/macos/AppIcon.png, the North America Nebula, or a render of
app/web/icons/icon.svg); it is centre-cropped to a square first.
"""
import sys

from PIL import Image, ImageDraw, ImageFilter

src, out = sys.argv[1], sys.argv[2]
art = Image.open(src).convert("RGBA")
w, h = art.size
s = min(w, h)
art = art.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))

SIZE, BOX, RADIUS = 1024, 824, 185          # Apple's macOS icon grid: 824 px body, ~22.4 % corner radius
SS = 4                                       # supersample the mask for smooth corners
art = art.resize((BOX, BOX), Image.LANCZOS)
mask = Image.new("L", (BOX * SS, BOX * SS), 0)
ImageDraw.Draw(mask).rounded_rectangle((0, 0, BOX * SS - 1, BOX * SS - 1), RADIUS * SS, fill=255)
mask = mask.resize((BOX, BOX), Image.LANCZOS)

canvas = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
off = (SIZE - BOX) // 2
shadow = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
shadow.paste(Image.new("RGBA", (BOX, BOX), (0, 0, 0, 110)), (off, off + 10), mask)
canvas = Image.alpha_composite(canvas, shadow.filter(ImageFilter.GaussianBlur(14)))
body = Image.new("RGBA", (SIZE, SIZE), (0, 0, 0, 0))
body.paste(art, (off, off), mask)
canvas = Image.alpha_composite(canvas, body)
canvas.save(out)
