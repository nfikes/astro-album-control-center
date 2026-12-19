"""Frame a photo for printing at a Walgreens size (or any custom ratio).

A small Tkinter window with a locked-aspect blue crop box you can move,
resize and rotate over the image, plus a choice of which box edge is "up" in
the print. Export rotates/crops the full-resolution original and stamps the
DPI so the file reads as the right physical size.

    Drag inside box     move
    Drag a corner       resize (opposite corner stays put)
    Drag the knob       rotate (snaps to 0/90/180/270 within 2 deg)
    Mouse wheel         grow / shrink      Shift+wheel  rotate 1 deg
    Arrow keys          nudge 1 px         Shift        10 px
    [  ]                rotate 0.5 deg     Shift        5 deg
    G / F               next composition guide / flip the guide's orientation

Composition guides (drawn in the box's own frame, so they follow its rotation):
rule of thirds, golden-ratio grid, golden spiral (8 orientations), golden
triangles (2), diagonals + centre, the diagonal method (45-degree corner lines),
a dynamic-symmetry armature (diagonals, reciprocals and the lines through their
eyes) and a centre cross. Print sizes include cinematic ratios (16:9, 1.85,
2:1, 21:9, 2.39, 2.76, 3:1) for custom prints; edit the inches to taste.

Save crop / Load crop store the framing as JSON (normalized to the image size,
so it reapplies to a touched-up or resized copy). Export also writes
<output>.printcrop.json next to the JPEG. Headless reapply:

    py -3 tools/print_crop.py ["photos/M 31_2026-08-01_conditioned.jpg"]
    py -3 tools/print_crop.py photo.jpg --crop saved.printcrop.json --preset "Cinema 2.39:1 (10x23.9)"
    py -3 tools/print_crop.py --apply crop.printcrop.json touched_up.jpg out.jpg
"""

import argparse
import json
import math
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageTk

# (label, short side in, long side in) -- Walgreens photo prints + posters.
SIZES = [
    ("Wallet 2.5x3.5", 2.5, 3.5),
    ("4x6", 4, 6),
    ("5x7", 5, 7),
    ("8x10", 8, 10),
    ("11x14", 11, 14),
    ("12x18", 12, 18),
    ("16x20", 16, 20),
    ("20x30", 20, 30),
    ("24x36", 24, 36),
    # Cinematic ratios for custom prints: the short side is 10 in so the DPI
    # readout means something; type other inches to taste (the ratio is kept).
    ("Cinema 16:9 (10x17.8)", 10, 17.8),
    ("Cinema 1.85:1 (10x18.5)", 10, 18.5),
    ("Cinema 2:1 (10x20)", 10, 20),
    ("Cinema 21:9 (9x21)", 9, 21),
    ("Cinema 2.39:1 (10x23.9)", 10, 23.9),
    ("Cinema 2.76:1 (10x27.6)", 10, 27.6),
    ("Panorama 3:1 (10x30)", 10, 30),
    ("Square 4x4", 4, 4),
    ("Square 8x8", 8, 8),
    ("Square 12x12", 12, 12),
]
CUSTOM = "Custom"
EDGES = ("Top", "Right", "Bottom", "Left")
# Transpose that brings each box edge to the top of the output.
EDGE_TRANSPOSE = {"Top": None, "Right": Image.ROTATE_90,
                  "Bottom": Image.ROTATE_180, "Left": Image.ROTATE_270}
TARGET_DPI = 300
HANDLE = 10        # corner grab radius, screen px
KNOB = 28          # rotate knob distance beyond the top edge, screen px
MIN_CROP = 64      # smallest box width, image px
SNAP_DEG = 2

BG, PANEL, FG, DIM = "#111214", "#1b1d21", "#e6e6e6", "#8a8f98"
BLUE, BLUE_HI, UP = "#3d8bff", "#7fb2ff", "#ffd24a"
GUIDE, GOLD = "#cfe0ff", "#ffd27f"

PHI = (1 + 5 ** 0.5) / 2
GUIDES = ["None", "Rule of thirds", "Golden ratio grid", "Golden spiral", "Golden triangles",
          "Diagonals + centre", "Diagonal method", "Dynamic symmetry armature", "Centre cross"]
# How many distinct orientations a guide has (Flip cycles through them).
GUIDE_ORIENTS = {"Golden spiral": 8, "Golden triangles": 2}


def _golden_spiral(n=9):
    """Squares and quarter-arcs of the golden spiral in a landscape golden
    rectangle, x in [0, phi], y in [0, 1] (y down). The square sits on the
    left, top, right, bottom ... of what remains; each arc's centre is the
    square corner the spiral turns about, 90 degrees further each step."""
    x0, y0, w, h = 0.0, 0.0, PHI, 1.0
    squares, arcs = [], []
    for i in range(n):
        side = ("left", "top", "right", "bottom")[i % 4]
        s = min(w, h)
        if side == "left":
            sq, (cx, cy), th0 = (x0, y0, s, s), (x0 + s, y0 + s), 180
            x0, w = x0 + s, w - s
        elif side == "top":
            sq, (cx, cy), th0 = (x0, y0, s, s), (x0, y0 + s), 270
            y0, h = y0 + s, h - s
        elif side == "right":
            sq, (cx, cy), th0 = (x0 + w - s, y0, s, s), (x0 + w - s, y0), 0
            w = w - s
        else:
            sq, (cx, cy), th0 = (x0, y0 + h - s, s, s), (x0 + s, y0 + h - s), 90
            h = h - s
        squares.append(sq)
        arcs.append([(cx + s * math.cos(math.radians(th0 + k * 7.5)),
                      cy + s * math.sin(math.radians(th0 + k * 7.5))) for k in range(13)])
    return squares, arcs


def guide_polylines(name, aspect, orient=0):
    """A composition guide as [(polyline, style)], the polyline in box units:
    u along the width and v along the height, both 0..1. `aspect` is the box's
    width/height, so perpendiculars are true for this box. `orient` picks the
    flip (bit 1 mirrors u, bit 2 mirrors v, bit 4 transposes) for guides that
    have more than one orientation."""
    A = max(float(aspect), 1e-6)
    out = []                       # (points in x 0..A / y 0..1, style)

    def grid_at(ts):
        for t in ts:
            out.append(([(A * t, 0), (A * t, 1)], "grid"))
            out.append(([(0, t), (A, t)], "grid"))

    d2 = A * A + 1
    t1, t2 = A * A / d2, 1 / d2      # where the corner perpendiculars meet the diagonals
    if name == "Rule of thirds":
        grid_at((1 / 3, 2 / 3))
    elif name == "Golden ratio grid":
        grid_at((1 - 1 / PHI, 1 / PHI))
    elif name == "Centre cross":
        grid_at((0.5,))
    elif name == "Diagonals + centre":
        grid_at((0.5,))
        out += [([(0, 0), (A, 1)], "line"), ([(0, 1), (A, 0)], "line")]
    elif name == "Diagonal method":
        s = min(A, 1.0)
        out += [([(0, 0), (s, s)], "line"), ([(A, 0), (A - s, s)], "line"),
                ([(0, 1), (s, 1 - s)], "line"), ([(A, 1), (A - s, 1 - s)], "line")]
    elif name == "Golden triangles":
        out += [([(0, 0), (A, 1)], "line"), ([(A, 0), (A * t1, t1)], "line"),
                ([(0, 1), (A * t2, t2)], "line")]
    elif name == "Dynamic symmetry armature":
        out += [([(0, 0), (A, 1)], "line"), ([(0, 1), (A, 0)], "line"),
                ([(A, 0), (A * t1, t1)], "line"), ([(0, 1), (A * t2, t2)], "line"),
                ([(0, 0), (A * t2, 1 - t2)], "line"), ([(A, 1), (A * t1, 1 - t1)], "line")]
        grid_at((t1, t2))
    elif name == "Golden spiral":
        squares, arcs = _golden_spiral()
        for x, y, s, _ in squares[:6]:
            out.append(([(x, y), (x + s, y), (x + s, y + s), (x, y + s), (x, y)], "faint"))
        for arc in arcs:
            out.append((arc, "spiral"))
        A = PHI                      # the spiral is built in a golden rectangle and stretched
    k = GUIDE_ORIENTS.get(name, 1)
    o = orient % k

    def tf(x, y):
        u, v = x / A, y
        if o & 4:
            u, v = v, u
        if o & 1:
            u = 1 - u
        if o & 2:
            v = 1 - v
        return u, v

    return [([tf(x, y) for x, y in pts], style) for pts, style in out]


def box_aspect(t):
    """Width/height of the crop box (in its own frame) for a transform dict."""
    pw, ph = t["print_in"]
    return pw / ph if t["up_edge"] in ("Top", "Bottom") else ph / pw


def render_transform(src, t):
    """Rotate/crop/transpose `src` into the print. `t` is normalized, so `src`
    can be the original, a touched-up copy, or a scaled-down preview."""
    cx, cy = t["center"][0] * src.width, t["center"][1] * src.height
    w = t["width"] * src.width
    h = w / box_aspect(t)
    if abs(t["angle_deg"]) > 1e-6:
        # PIL rotates counter-clockwise; undo the box's clockwise tilt.
        src = src.rotate(t["angle_deg"], resample=Image.BICUBIC, center=(cx, cy))
    out = src.crop((round(cx - w / 2), round(cy - h / 2),
                    round(cx + w / 2), round(cy + h / 2)))
    tr = EDGE_TRANSPOSE[t["up_edge"]]
    return out.transpose(tr) if tr is not None else out


def save_print(result, t, out_path, icc=None, resample=False):
    """Write the JPEG with DPI stamped, plus the transform sidecar."""
    pw, ph = t["print_in"]
    if resample:
        result = result.resize((round(pw * TARGET_DPI), round(ph * TARGET_DPI)), Image.LANCZOS)
    dpi = round(result.width / pw)
    kwargs = dict(quality=95, subsampling=0, dpi=(dpi, dpi))
    if icc:
        kwargs["icc_profile"] = icc
    result.convert("RGB").save(out_path, "JPEG", **kwargs)
    sidecar = Path(out_path).with_suffix(".printcrop.json")
    sidecar.write_text(json.dumps(t, indent=2), encoding="utf-8")
    return result, dpi


def quality(dpi):
    if dpi >= 300:
        return "Excellent", "#5cd65c"
    if dpi >= 200:
        return "Good", "#a6d65c"
    if dpi >= 150:
        return "Acceptable", "#f5a623"
    return "Low - may look soft", "#e05555"


class PrintCrop:
    def __init__(self, root, path=None):
        self.root = root
        root.title("Print Crop")
        root.configure(bg=BG)
        root.geometry("1280x880")
        root.minsize(900, 720)

        self.img = None
        self.path = None
        self.tk_img = None
        self.tk_prev = None
        self.prev_job = None
        self.scale = 1.0
        self.ox = self.oy = 0
        # Box state in image px: centre, width, clockwise angle in degrees.
        self.cx = self.cy = self.w = 0.0
        self.ang = 0.0
        self.drag = None

        self.preset_var = tk.StringVar(value="4x6")
        self.pw_var = tk.StringVar(value="4")
        self.ph_var = tk.StringVar(value="6")
        self.orient_var = tk.StringVar(value="Auto")
        self.up_var = tk.StringVar(value="Top")
        self.ang_var = tk.DoubleVar(value=0.0)
        self.guide_var = tk.StringVar(value="Rule of thirds")
        self.guide_orient = 0
        self.resample_var = tk.BooleanVar(value=False)

        self._build_ui()
        if path:
            self.load(path)
        else:
            root.after(100, self.open_dialog)

    # ---- UI -------------------------------------------------------------
    def _build_ui(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(".", background=PANEL, foreground=FG, fieldbackground="#24272c")
        for w in ("TRadiobutton", "TCheckbutton"):
            style.configure(w, background=PANEL, foreground=FG)
            style.map(w, background=[("active", PANEL)])
        style.configure("TButton", background="#2a2d33", foreground=FG, borderwidth=1)
        style.map("TButton", background=[("active", "#3a3e46")])
        style.configure("Accent.TButton", background=BLUE, foreground="#fff")
        style.map("Accent.TButton", background=[("active", BLUE_HI)])
        style.configure("TEntry", foreground=FG, insertcolor=FG)
        style.configure("TCombobox", foreground=FG, arrowcolor=FG, background="#2a2d33")
        style.map("TCombobox", fieldbackground=[("readonly", "#24272c")],
                  foreground=[("readonly", FG)], selectbackground=[("readonly", "#24272c")],
                  selectforeground=[("readonly", FG)])
        self.root.option_add("*TCombobox*Listbox.background", "#24272c")
        self.root.option_add("*TCombobox*Listbox.foreground", FG)

        self.canvas = tk.Canvas(self.root, bg=BG, highlightthickness=0, cursor="fleur")
        self.canvas.pack(side="left", fill="both", expand=True)

        side = tk.Frame(self.root, bg=PANEL, width=290, padx=14, pady=12)
        side.pack(side="right", fill="y")
        side.pack_propagate(False)

        def header(text):
            tk.Label(side, text=text, bg=PANEL, fg=DIM, anchor="w",
                     font=("Segoe UI", 9, "bold")).pack(fill="x", pady=(12, 4))

        ttk.Button(side, text="Open image...", command=self.open_dialog).pack(fill="x")
        row = tk.Frame(side, bg=PANEL)
        row.pack(fill="x", pady=(6, 0))
        ttk.Button(row, text="Save crop...", command=self.save_crop).pack(side="left", expand=True, fill="x")
        ttk.Button(row, text="Load crop...", command=self.load_crop).pack(side="left", expand=True, fill="x", padx=(6, 0))

        header("PRINT SIZE (inches)")
        combo = ttk.Combobox(side, textvariable=self.preset_var, state="readonly",
                             values=[s[0] for s in SIZES] + [CUSTOM])
        combo.pack(fill="x")
        combo.bind("<<ComboboxSelected>>", lambda e: self.on_preset())
        row = tk.Frame(side, bg=PANEL)
        row.pack(fill="x", pady=(6, 0))
        for i, var in enumerate((self.pw_var, self.ph_var)):
            if i:
                tk.Label(row, text=" x ", bg=PANEL, fg=DIM).pack(side="left")
            ent = ttk.Entry(row, textvariable=var, width=8)
            ent.pack(side="left")
            ent.bind("<KeyRelease>", lambda e: self.on_custom())
        tk.Label(row, text=" in", bg=PANEL, fg=DIM).pack(side="left")

        header("ORIENTATION")
        row = tk.Frame(side, bg=PANEL)
        row.pack(fill="x")
        for o in ("Auto", "Portrait", "Landscape"):
            ttk.Radiobutton(row, text=o, value=o, variable=self.orient_var,
                            command=self.on_shape).pack(side="left", padx=(0, 6))

        header("UP EDGE OF THE BOX")
        row = tk.Frame(side, bg=PANEL)
        row.pack(fill="x")
        for edge in EDGES:
            ttk.Radiobutton(row, text=edge, value=edge, variable=self.up_var,
                            command=self.on_shape).pack(side="left", padx=(0, 4))

        header("ROTATION (deg, clockwise)")
        row = tk.Frame(side, bg=PANEL)
        row.pack(fill="x")
        self.ang_scale = tk.Scale(row, from_=-180, to=180, resolution=0.1, orient="horizontal",
                                  variable=self.ang_var, showvalue=True, length=180,
                                  bg=PANEL, fg=FG, troughcolor="#24272c", highlightthickness=0,
                                  activebackground=BLUE, command=lambda v: self.set_angle(float(v)))
        self.ang_scale.pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="0", width=3, command=lambda: self.set_angle(0)).pack(side="left")

        header("CROP")
        row = tk.Frame(side, bg=PANEL)
        row.pack(fill="x")
        ttk.Button(row, text="Center", command=self.center).pack(side="left", expand=True, fill="x")
        ttk.Button(row, text="Max", command=self.maximize).pack(side="left", expand=True, fill="x", padx=(6, 0))

        header("COMPOSITION GUIDE  (G next, F flip)")
        row = tk.Frame(side, bg=PANEL)
        row.pack(fill="x")
        combo = ttk.Combobox(row, textvariable=self.guide_var, state="readonly", values=GUIDES)
        combo.pack(side="left", expand=True, fill="x")
        combo.bind("<<ComboboxSelected>>", lambda e: self.redraw())
        ttk.Button(row, text="Flip", width=5, command=self.flip_guide).pack(side="left", padx=(6, 0))

        header("PREVIEW (as printed)")
        self.prev = tk.Canvas(side, bg=BG, height=160, highlightthickness=0)
        self.prev.pack(fill="x")

        header("RESULT")
        self.info = tk.Label(side, bg=PANEL, fg=FG, justify="left", anchor="w",
                             font=("Consolas", 10))
        self.info.pack(fill="x")
        self.qual = tk.Label(side, bg=PANEL, fg=FG, anchor="w", font=("Segoe UI", 10, "bold"))
        self.qual.pack(fill="x", pady=(4, 0))

        ttk.Checkbutton(side, text=f"Resample to exactly {TARGET_DPI} DPI",
                        variable=self.resample_var, command=self.update_info).pack(anchor="w", pady=(10, 0))
        ttk.Button(side, text="Export JPEG...", style="Accent.TButton",
                   command=self.export).pack(fill="x", pady=(8, 0))

        self.canvas.bind("<Configure>", lambda e: self.refit())
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", lambda e: setattr(self, "drag", None))
        self.canvas.bind("<Motion>", self.on_hover)
        self.canvas.bind("<MouseWheel>", self.on_wheel)
        self.canvas.bind("<Shift-MouseWheel>", lambda e: self.set_angle(self.ang + (1 if e.delta > 0 else -1)))
        for key, dx, dy in (("Left", -1, 0), ("Right", 1, 0), ("Up", 0, -1), ("Down", 0, 1)):
            self.root.bind(f"<{key}>", lambda e, dx=dx, dy=dy: self.nudge(dx, dy, 1))
            self.root.bind(f"<Shift-{key}>", lambda e, dx=dx, dy=dy: self.nudge(dx, dy, 10))
        for key, d in (("bracketleft", -0.5), ("bracketright", 0.5),
                       ("braceleft", -5), ("braceright", 5)):
            self.root.bind(f"<{key}>", lambda e, d=d: self.set_angle(self.ang + d))
        self.root.bind("<Key-g>", lambda e: self.next_guide())
        self.root.bind("<Key-f>", lambda e: self.flip_guide())

    # ---- print / box shape ----------------------------------------------
    def print_dims(self):
        """(width_in, height_in) of the finished print, or None if invalid."""
        try:
            a, b = float(self.pw_var.get()), float(self.ph_var.get())
        except ValueError:
            return None
        if a <= 0 or b <= 0:
            return None
        short, long_ = sorted((a, b))
        orient = self.orient_var.get()
        if orient == "Auto":
            # Match the image's shape as it will sit in the print.
            tall = self.img.height >= self.img.width
            if self.up_var.get() in ("Left", "Right"):
                tall = not tall
            orient = "Portrait" if tall else "Landscape"
        return (short, long_) if orient == "Portrait" else (long_, short)

    def box_inches(self):
        """Print dimensions measured along the box's own width/height."""
        pw, ph = self.dims
        return (pw, ph) if self.up_var.get() in ("Top", "Bottom") else (ph, pw)

    @property
    def aspect(self):
        bw, bh = self.box_inches()
        return bw / bh

    @property
    def h(self):
        return self.w / self.aspect

    def corners(self, cx=None, cy=None, w=None):
        """Box corners in image px: TL, TR, BR, BL (in the box's own frame)."""
        cx = self.cx if cx is None else cx
        cy = self.cy if cy is None else cy
        w = self.w if w is None else w
        h = w / self.aspect
        c, s = math.cos(math.radians(self.ang)), math.sin(math.radians(self.ang))
        out = []
        for u, v in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)):
            out.append((cx + u * c - v * s, cy + u * s + v * c))
        return out

    def to_local(self, x, y):
        """Image px -> box-frame offset from centre (u along width, v along height)."""
        c, s = math.cos(math.radians(self.ang)), math.sin(math.radians(self.ang))
        dx, dy = x - self.cx, y - self.cy
        return dx * c + dy * s, -dx * s + dy * c

    def extents(self, w):
        """Half-width/height of the box's axis-aligned bounding box."""
        c, s = abs(math.cos(math.radians(self.ang))), abs(math.sin(math.radians(self.ang)))
        h = w / self.aspect
        return (w * c + h * s) / 2, (w * s + h * c) / 2

    def max_w(self):
        c, s = abs(math.cos(math.radians(self.ang))), abs(math.sin(math.radians(self.ang)))
        a = self.aspect
        return min(self.img.width / (c + s / a), self.img.height / (s + c / a))

    def fits(self, cx, cy, w):
        ex, ey = self.extents(w)
        return ex <= cx <= self.img.width - ex and ey <= cy <= self.img.height - ey

    def clamp(self):
        """A rotated box is inside the image exactly when its bounding box is."""
        self.w = max(min(self.w, self.max_w()), min(MIN_CROP, self.max_w()))
        ex, ey = self.extents(self.w)
        self.cx = min(max(self.cx, ex), self.img.width - ex)
        self.cy = min(max(self.cy, ey), self.img.height - ey)

    def to_screen(self, x, y):
        return self.ox + x * self.scale, self.oy + y * self.scale

    def to_image(self, sx, sy):
        return (sx - self.ox) / self.scale, (sy - self.oy) / self.scale

    # ---- actions --------------------------------------------------------
    def open_dialog(self):
        start = Path(__file__).resolve().parent.parent / "photos"
        p = filedialog.askopenfilename(
            title="Choose a photo to crop", initialdir=start if start.exists() else None,
            filetypes=[("Images", "*.jpg *.jpeg *.png *.tif *.tiff"), ("All files", "*.*")])
        if p:
            self.load(p)
        elif self.img is None:
            self.root.destroy()

    def load(self, path):
        try:
            img = Image.open(path)
            img.load()
        except Exception as e:
            messagebox.showerror("Print Crop", f"Couldn't open {path}\n\n{e}")
            return
        self.img, self.path = img, Path(path)
        self.root.title(f"Print Crop - {self.path.name}  ({img.width}x{img.height})")
        self.preview_src = img.convert("RGB")
        self.dims = self.print_dims()
        self.ang = 0.0
        self.ang_var.set(0.0)
        self.maximize()
        self.refit()

    def on_preset(self):
        name = self.preset_var.get()
        for label, a, b in SIZES:
            if label == name:
                self.pw_var.set(f"{a:g}")
                self.ph_var.set(f"{b:g}")
        self.on_shape()

    def on_custom(self):
        if not any(f"{a:g}" == self.pw_var.get() and f"{b:g}" == self.ph_var.get()
                   or f"{b:g}" == self.pw_var.get() and f"{a:g}" == self.ph_var.get()
                   for _, a, b in SIZES):
            self.preset_var.set(CUSTOM)
        self.on_shape()

    def on_shape(self):
        """Ratio, orientation or up edge changed: keep centre and area."""
        if self.img is None:
            return
        dims = self.print_dims()
        if dims is None:
            return
        area = self.w * self.h
        self.dims = dims
        self.w = (area * self.aspect) ** 0.5
        self.clamp()
        self.redraw()

    def set_angle(self, deg):
        if self.img is None:
            return
        deg = (deg + 180) % 360 - 180
        for snap in (-180, -90, 0, 90, 180):
            if abs(deg - snap) <= SNAP_DEG and self.drag:
                deg = snap
        self.ang = deg
        self.ang_var.set(round(deg, 1))
        self.clamp()
        self.redraw()

    def center(self):
        self.cx, self.cy = self.img.width / 2, self.img.height / 2
        self.clamp()
        self.redraw()

    def maximize(self):
        self.w = self.max_w()
        self.center()

    def nudge(self, dx, dy, step):
        if self.img is None or isinstance(self.root.focus_get(), (tk.Entry, ttk.Entry)):
            return
        self.cx += dx * step
        self.cy += dy * step
        self.clamp()
        self.redraw()

    # ---- composition guides ---------------------------------------------
    def typing(self):
        return isinstance(self.root.focus_get(), (tk.Entry, ttk.Entry))

    def next_guide(self):
        if self.typing():
            return
        self.guide_var.set(GUIDES[(GUIDES.index(self.guide_var.get()) + 1) % len(GUIDES)])
        self.redraw()

    def flip_guide(self):
        if self.typing():
            return
        self.guide_orient = (self.guide_orient + 1) % 8
        self.redraw()

    def draw_guide(self, c, pts):
        """Draw the chosen guide inside the box corners `pts` (screen px)."""
        name = self.guide_var.get()
        if name == "None":
            return
        tl, tr, br, bl = pts
        if self.aspect < 1 and name == "Golden spiral" and not (self.guide_orient & 4):
            orient = self.guide_orient | 4          # a tall box starts with the tall spiral
        else:
            orient = self.guide_orient
        styles = {"grid": dict(fill=GUIDE, dash=(3, 4)), "line": dict(fill=GUIDE),
                  "faint": dict(fill=GUIDE, dash=(1, 5)), "spiral": dict(fill=GOLD, width=2)}
        for poly, style in guide_polylines(name, self.aspect, orient):
            flat = []
            for u, v in poly:
                flat += [tl[0] + (tr[0] - tl[0]) * u + (bl[0] - tl[0]) * v,
                         tl[1] + (tr[1] - tl[1]) * u + (bl[1] - tl[1]) * v]
            c.create_line(*flat, **styles[style])

    # ---- mouse ----------------------------------------------------------
    def knob_pos(self):
        """Screen position of the rotate knob, beyond the box's up edge."""
        tl, tr, br, bl = [self.to_screen(*p) for p in self.corners()]
        edge = {"Top": (tl, tr), "Right": (tr, br), "Bottom": (br, bl), "Left": (bl, tl)}[self.up_var.get()]
        mx, my = (edge[0][0] + edge[1][0]) / 2, (edge[0][1] + edge[1][1]) / 2
        sx, sy = self.to_screen(self.cx, self.cy)
        d = math.hypot(mx - sx, my - sy) or 1
        return mx, my, mx + (mx - sx) / d * KNOB, my + (my - sy) / d * KNOB

    def hit(self, sx, sy):
        _, _, kx, ky = self.knob_pos()
        if math.hypot(kx - sx, ky - sy) <= HANDLE:
            return ("rotate",)
        pts = self.corners()
        for i, p in enumerate(pts):
            px, py = self.to_screen(*p)
            if abs(px - sx) <= HANDLE and abs(py - sy) <= HANDLE:
                return ("resize", pts[(i + 2) % 4], i)
        return None

    def on_hover(self, e):
        if self.img is None:
            return
        h = self.hit(e.x, e.y)
        self.canvas.configure(cursor={None: "fleur", "rotate": "exchange"}.get(h and h[0], "sizing"))

    def on_press(self, e):
        if self.img is None:
            return
        self.canvas.focus_set()
        h = self.hit(e.x, e.y)
        if h:
            self.drag = h
            if h[0] == "rotate":
                self.drag = ("rotate",)
            return
        mx, my = self.to_image(e.x, e.y)
        u, v = self.to_local(mx, my)
        if not (abs(u) <= self.w / 2 and abs(v) <= self.h / 2):
            # Click outside: jump the box centre to the click, then drag it.
            self.cx, self.cy = mx, my
            self.clamp()
            self.redraw()
        self.drag = ("move", mx - self.cx, my - self.cy)

    def on_drag(self, e):
        if not self.drag:
            return
        mx, my = self.to_image(e.x, e.y)
        kind = self.drag[0]
        if kind == "move":
            _, dx, dy = self.drag
            self.cx, self.cy = mx - dx, my - dy
            self.clamp()
        elif kind == "rotate":
            # Angle of the mouse from centre, relative to where the up edge points at 0 deg.
            base = {"Top": -90, "Right": 0, "Bottom": 90, "Left": 180}[self.up_var.get()]
            deg = math.degrees(math.atan2(my - self.cy, mx - self.cx)) - base
            self.set_angle(deg)
            return
        else:
            self.resize_from(self.drag[1], mx, my)
        self.redraw()

    def resize_from(self, anchor, mx, my):
        """Resize keeping `anchor` (an image-px corner) fixed under the mouse."""
        ax, ay = anchor
        c, s = math.cos(math.radians(self.ang)), math.sin(math.radians(self.ang))
        du, dv = (mx - ax) * c + (my - ay) * s, -(mx - ax) * s + (my - ay) * c
        su, sv = (1 if du >= 0 else -1), (1 if dv >= 0 else -1)
        a = self.aspect

        def centre(w):
            u, v = su * w / 2, sv * w / a / 2
            return ax + u * c - v * s, ay + u * s + v * c

        want = max(abs(du), abs(dv) * a, MIN_CROP)
        if not self.fits(*centre(want), want):
            lo, hi = 0.0, want              # largest width that still fits
            for _ in range(30):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if self.fits(*centre(mid), mid) else (lo, mid)
            want = lo
        if want >= min(MIN_CROP, self.max_w()):
            self.w = want
            self.cx, self.cy = centre(want)

    def on_wheel(self, e):
        if self.img is None:
            return
        self.w *= 0.95 if e.delta > 0 else 1 / 0.95
        self.clamp()
        self.redraw()

    # ---- drawing --------------------------------------------------------
    def refit(self):
        if self.img is None:
            return
        cw, ch = max(self.canvas.winfo_width(), 50), max(self.canvas.winfo_height(), 50)
        pad = 40
        self.scale = min((cw - 2 * pad) / self.img.width, (ch - 2 * pad) / self.img.height)
        dw, dh = max(int(self.img.width * self.scale), 1), max(int(self.img.height * self.scale), 1)
        self.ox, self.oy = (cw - dw) // 2, (ch - dh) // 2
        self.disp_src = self.preview_src.resize((dw, dh), Image.LANCZOS)
        self.tk_img = ImageTk.PhotoImage(self.disp_src)
        self.redraw()

    def redraw(self):
        c = self.canvas
        c.delete("all")
        if self.img is None or self.tk_img is None:
            return
        c.create_image(self.ox, self.oy, image=self.tk_img, anchor="nw")
        ix0, iy0 = self.to_screen(0, 0)
        ix1, iy1 = self.to_screen(self.img.width, self.img.height)
        pts = [self.to_screen(*p) for p in self.corners()]

        # Dim outside the box: a keyhole polygon (image border, then box reversed).
        ring = [(ix0, iy0), (ix1, iy0), (ix1, iy1), (ix0, iy1), (ix0, iy0)]
        hole = [pts[0], pts[3], pts[2], pts[1], pts[0]]
        c.create_polygon(*[v for p in ring + hole for v in p], fill="black",
                         stipple="gray50", outline="")

        flat = [v for p in pts for v in p]
        self.draw_guide(c, pts)
        c.create_polygon(*flat, outline=BLUE, fill="", width=2)

        # Up edge: thicker yellow line + rotate knob.
        mx, my, kx, ky = self.knob_pos()
        i = EDGES.index(self.up_var.get())
        c.create_line(*pts[i], *pts[(i + 1) % 4], fill=UP, width=4)
        c.create_line(mx, my, kx, ky, fill=UP, width=2)
        c.create_oval(kx - 7, ky - 7, kx + 7, ky + 7, fill=UP, outline="#111")
        c.create_text(kx, ky, text="UP", fill="#111", font=("Segoe UI", 6, "bold"))

        for hx, hy in pts:
            c.create_rectangle(hx - 5, hy - 5, hx + 5, hy + 5, fill=BLUE, outline="#fff")
        self.update_info()
        if self.prev_job:
            self.root.after_cancel(self.prev_job)
        self.prev_job = self.root.after(40, self.draw_preview)

    def transform(self):
        """Current framing as a normalized, JSON-able dict."""
        return {
            "source": self.path.name,
            "source_px": [self.img.width, self.img.height],
            "print_in": list(self.dims),
            "preset": self.preset_var.get(),
            "up_edge": self.up_var.get(),
            "angle_deg": round(self.ang, 4),
            "center": [self.cx / self.img.width, self.cy / self.img.height],
            "width": self.w / self.img.width,
            "resample_300dpi": self.resample_var.get(),
        }

    def draw_preview(self):
        self.prev_job = None
        if self.img is None:
            return
        out = render_transform(self.disp_src, self.transform())
        pw = max(self.prev.winfo_width(), 50)
        ph = 160
        out.thumbnail((pw - 8, ph - 8), Image.LANCZOS)
        self.tk_prev = ImageTk.PhotoImage(out)
        self.prev.delete("all")
        self.prev.create_image(pw // 2, ph // 2, image=self.tk_prev)
        x, y = pw // 2 - out.width / 2, ph // 2 - out.height / 2
        self.prev.create_rectangle(x - 1, y - 1, x + out.width, y + out.height, outline=BLUE)

    def update_info(self):
        if self.img is None:
            return
        pw, ph = self.dims
        bw, _ = self.box_inches()
        dpi = self.w / bw
        long_, short = max(pw, ph), min(pw, ph)
        lines = [f"Print   {pw:g} x {ph:g} in",
                 f"Ratio   {long_ / short:.2f}:1",
                 f"Box     {self.w:.0f} x {self.h:.0f} px",
                 f"Angle   {self.ang:+.1f} deg",
                 f"Native  {dpi:.0f} DPI"]
        if self.resample_var.get():
            lines.append(f"Output  {round(pw * TARGET_DPI)} x {round(ph * TARGET_DPI)} px")
        self.info.configure(text="\n".join(lines))
        text, color = quality(dpi)
        self.qual.configure(text=text, fg=color)

    # ---- export ---------------------------------------------------------
    def export(self):
        if self.img is None:
            return
        pw, ph = self.dims
        size_tag = f"{pw:g}x{ph:g}"
        out = filedialog.asksaveasfilename(
            title="Save print crop", initialdir=self.path.parent,
            initialfile=f"{self.path.stem}_{size_tag}_print.jpg",
            defaultextension=".jpg", filetypes=[("JPEG", "*.jpg")])
        if not out:
            return
        result, dpi = save_print(render_transform(self.preview_src, self.transform()),
                                 self.transform(), out, self.img.info.get("icc_profile"),
                                 self.resample_var.get())
        messagebox.showinfo("Print Crop",
                            f"Saved {Path(out).name}\n{result.width} x {result.height} px "
                            f"= {size_tag} in @ {dpi} DPI\n\n"
                            f"Crop transform saved alongside as\n"
                            f"{Path(out).with_suffix('.printcrop.json').name}")

    # ---- transform files ------------------------------------------------
    def save_crop(self):
        if self.img is None:
            return
        out = filedialog.asksaveasfilename(
            title="Save crop transform", initialdir=self.path.parent,
            initialfile=f"{self.path.stem}.printcrop.json", defaultextension=".json",
            filetypes=[("Print crop", "*.printcrop.json"), ("JSON", "*.json")])
        if out:
            Path(out).write_text(json.dumps(self.transform(), indent=2), encoding="utf-8")

    def load_crop(self):
        if self.img is None:
            return
        p = filedialog.askopenfilename(
            title="Load crop transform", initialdir=self.path.parent,
            filetypes=[("Print crop", "*.printcrop.json"), ("JSON", "*.json")])
        if not p:
            return
        try:
            t = json.loads(Path(p).read_text(encoding="utf-8"))
            self.apply_transform(t)
        except (OSError, ValueError, KeyError, TypeError) as e:
            messagebox.showerror("Print Crop", f"Couldn't load {p}\n\n{e}")
            return
        sw, sh = t.get("source_px", (self.img.width, self.img.height))
        if abs(sw / sh - self.img.width / self.img.height) > 0.002:
            messagebox.showwarning(
                "Print Crop", f"That crop was made on a {sw}x{sh} image; this one is "
                f"{self.img.width}x{self.img.height} (different shape), so the framing "
                "may be slightly off. Check it before exporting.")

    def apply_transform(self, t):
        pw, ph = t["print_in"]
        self.pw_var.set(f"{pw:g}")
        self.ph_var.set(f"{ph:g}")
        self.orient_var.set("Portrait" if ph >= pw else "Landscape")
        self.preset_var.set(t.get("preset", CUSTOM))
        self.up_var.set(t["up_edge"])
        self.resample_var.set(bool(t.get("resample_300dpi", False)))
        self.dims = (pw, ph)
        self.ang = float(t["angle_deg"])
        self.ang_var.set(round(self.ang, 1))
        self.cx = t["center"][0] * self.img.width
        self.cy = t["center"][1] * self.img.height
        self.w = t["width"] * self.img.width
        self.clamp()
        self.redraw()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("image", nargs="?", help="photo to open")
    ap.add_argument("--crop", metavar="CROP_JSON", help="start from this saved framing")
    ap.add_argument("--preset", metavar="NAME", help="start with this print size preset "
                    "(a label from the size list; applied after --crop, keeping the centre)")
    ap.add_argument("--apply", nargs=3, metavar=("CROP_JSON", "IMAGE", "OUT_JPG"),
                    help="headless: reapply a saved crop to an image and export")
    args = ap.parse_args()
    if args.apply:
        crop, image, out = args.apply
        t = json.loads(Path(crop).read_text(encoding="utf-8"))
        img = Image.open(image)
        result, dpi = save_print(render_transform(img, t), t, out,
                                 img.info.get("icc_profile"), t.get("resample_300dpi", False))
        pw, ph = t["print_in"]
        print(f"{out}: {result.width}x{result.height} px = {pw:g}x{ph:g} in @ {dpi} DPI")
        return
    root = tk.Tk()
    app = PrintCrop(root, args.image)
    if args.image and args.crop and app.img is not None:
        app.apply_transform(json.loads(Path(args.crop).read_text(encoding="utf-8")))
    if args.image and args.preset and app.img is not None:
        if args.preset not in [s[0] for s in SIZES]:
            print(f"no preset called {args.preset!r}; sizes: " + ", ".join(s[0] for s in SIZES))
        else:
            app.preset_var.set(args.preset)
            app.on_preset()
    root.mainloop()


if __name__ == "__main__":
    main()
