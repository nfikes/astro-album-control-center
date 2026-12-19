#!/usr/bin/env python3
"""Anomaly Pinpointer (owner 2026-12-09): "load in this M 31_filter-combine_LP-to-IRCUT then you allow me to
essentially click at what I think are anomalies and it will place a crosshair there."  A tool just for us.

    python tools/anomaly_pinpointer.py ["path/to/picture.jpg"]

Left click = crosshair, and its note box opens beside it (Enter = save, Shift+Enter = new line, Esc = close)
Click an existing crosshair = edit its note · left drag = pan · wheel = zoom (about the cursor) · right click = remove
Ctrl+Z undo · F fit · 1 = 100% · N = notes on the picture on/off · Delete = remove the selected one

Owner 2026-12-11: "Allow the crosshair placer to embed notes for each crosshair." Every crosshair carries a note,
drawn on the picture beside its number and burned into the exported copy.

Saved as you go to user_interact/anomalies/<picture stem>_anomalies.json (the owner's own written files; a review
folder's tidy never touches them). Older files beside the picture are still read. The file remembers the picture's
size and date, so notes placed on an older version of a re-rendered picture are flagged. Coordinates are picture
pixels, 0-based, (0, 0) = the CENTRE of the top-left pixel, y down. "Export marked copy" writes
user_interact/anomalies/<picture stem>_anomalies_marked.png (lossless).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import tkinter as tk
from tkinter import filedialog

from PIL import Image, ImageDraw, ImageFont, ImageTk

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "shipping_review" / "dev_review" / "ASIP 3.0.0" / "M 31" / "M 31_ASIP3.jpg"
NOTES_DIR = ROOT / "user_interact" / "anomalies"
Image.MAX_IMAGE_PIXELS = None

BG, PANEL, FG, DIM = "#111214", "#18191c", "#d8d8d8", "#8a8a8a"
MARK, PICK = "#ffd60a", "#4cc9f0"          # crosshair colours: placed, selected
R_OUT, R_IN = 22, 6                        # crosshair arm (screen px): outer end, gap round the centre


def json_path(img: Path) -> Path:
    return NOTES_DIR / (img.stem + "_anomalies.json")


def old_json_path(img: Path) -> Path:
    """Where the notes lived before 12-11: beside the picture."""
    return img.with_name(img.stem + "_anomalies.json")


def first_line(note: str, n: int = 60) -> str:
    t = (note or "").strip().splitlines()[0] if (note or "").strip() else ""
    return t if len(t) <= n else t[: n - 1] + "…"


class App:
    def __init__(self, root: tk.Tk, path: Path | None):
        self.root = root
        root.title("Anomaly Pinpointer")
        root.protocol("WM_DELETE_WINDOW", self.close)   # closing never drops a note still being typed
        root.configure(bg=BG)
        root.geometry("1440x920")
        self.img: Image.Image | None = None
        self.path: Path | None = None
        self.points: list[dict] = []
        self.hist: list[list[dict]] = []
        self.sel: int | None = None
        self.s, self.ox, self.oy = 1.0, 0.0, 0.0      # zoom (screen px per picture px) and the picture point at top-left
        self._drag = None
        self._tk = None
        self._pending = None
        self._ed = None                                # the open note box: (point index, frame, text widget)
        self._side_after = None
        self.show_notes = True
        self.stale_note = ""

        bar = tk.Frame(root, bg=BG)
        bar.pack(side="top", fill="x")
        for text, cmd in (("Open…", self.open_dialog), ("Fit  (F)", self.fit), ("100%  (1)", self.one),
                          ("Undo  (Ctrl+Z)", self.undo), ("Clear all", self.clear),
                          ("Export marked copy", self.export)):
            tk.Button(bar, text=text, command=cmd, bg="#24262b", fg=FG, activebackground="#34373d",
                      activeforeground=FG, relief="flat", padx=10, pady=3).pack(side="left", padx=3, pady=5)
        self.info = tk.Label(bar, text="", bg=BG, fg=FG, anchor="w")
        self.info.pack(side="left", padx=12)

        body = tk.Frame(root, bg=BG)
        body.pack(fill="both", expand=True)
        side = tk.Frame(body, bg=BG, width=260)
        side.pack(side="right", fill="y")
        side.pack_propagate(False)
        tk.Label(side, text="Crosshairs", bg=BG, fg=MARK, anchor="w", font=("Segoe UI", 10, "bold")).pack(fill="x", padx=8, pady=(8, 2))
        self.lst = tk.Listbox(side, bg=PANEL, fg=FG, selectbackground="#2f3640", font=("Consolas", 10),
                              activestyle="none", highlightthickness=0, borderwidth=0)
        self.lst.pack(fill="both", expand=True, padx=8)
        self.lst.bind("<<ListboxSelect>>", self.on_pick)
        tk.Label(side, text="note for the selected one (saved as you type)", bg=BG, fg=DIM, anchor="w").pack(fill="x", padx=8, pady=(8, 0))
        self.note = tk.Text(side, height=6, bg=PANEL, fg=FG, insertbackground=FG, relief="flat", wrap="word",
                            font=("Segoe UI", 10))
        self.note.pack(fill="x", padx=8, pady=(2, 4))
        self.note.bind("<KeyRelease>", self.side_typed)
        self.notes_btn = tk.Button(side, text="Notes on the picture: ON  (N)", command=self.toggle_notes, bg="#24262b",
                                   fg=FG, activebackground="#34373d", activeforeground=FG, relief="flat")
        self.notes_btn.pack(fill="x", padx=8, pady=(0, 4))
        tk.Button(side, text="Delete selected  (Del)", command=self.delete_sel, bg="#24262b", fg=FG,
                  activebackground="#34373d", activeforeground=FG, relief="flat").pack(fill="x", padx=8, pady=(0, 8))

        self.cv = tk.Canvas(body, bg="#000000", highlightthickness=0, cursor="crosshair")
        self.cv.pack(side="left", fill="both", expand=True)
        self.status = tk.Label(root, text="", bg=BG, fg=DIM, anchor="w")
        self.status.pack(side="bottom", fill="x", padx=6)

        cv = self.cv
        cv.bind("<Configure>", lambda e: self.redraw())
        cv.bind("<ButtonPress-1>", self.down)
        cv.bind("<B1-Motion>", self.move)
        cv.bind("<ButtonRelease-1>", self.up)
        cv.bind("<ButtonPress-3>", self.right)
        cv.bind("<MouseWheel>", self.wheel)
        cv.bind("<Motion>", self.hover)
        root.bind("<Key>", self.key)
        if path:
            root.after(50, lambda: self.load(path))

    # ── picture and crosshair file ──────────────────────────────────────────────────────────────
    def open_dialog(self):
        self.commit_note()
        p = filedialog.askopenfilename(title="Open a picture", initialdir=str(DEFAULT.parent.parent),
                                       filetypes=[("Pictures", "*.jpg *.jpeg *.png *.tif *.tiff *.webp"), ("All", "*.*")])
        if p:
            self.load(Path(p))

    def load(self, path: Path):
        self.img = Image.open(path).convert("RGB")
        self.path = path
        self.points, self.hist, self.sel = [], [], None
        self.stale_note = ""
        for jp in (json_path(path), old_json_path(path)):
            if not jp.exists():
                continue
            try:
                doc = json.loads(jp.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            self.points = list(doc.get("points") or [])
            was = doc.get("image_mtime")
            if was and abs(float(was) - path.stat().st_mtime) > 2:
                self.stale_note = (f"  ⚠ these notes were placed on an older version of this picture "
                                   f"({time.strftime('%m-%d %H:%M', time.localtime(float(was)))})")
            break
        self.fit()
        self.refresh_list()

    def save(self):
        if not self.path:
            return
        w, h = self.img.size
        try:
            rel = str(self.path.resolve().relative_to(ROOT))
        except ValueError:
            rel = str(self.path)
        doc = {"image": self.path.name, "image_path": rel, "image_mtime": round(self.path.stat().st_mtime, 1),
               "size": [w, h], "updated": time.strftime("%Y-%m-%d %H:%M:%S"),
               "coords": "picture pixels, 0-based, (0,0) = centre of the top-left pixel, y down",
               "points": self.points}
        jp = json_path(self.path)
        jp.parent.mkdir(parents=True, exist_ok=True)
        tmp = jp.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(jp)

    def change(self):
        """Call BEFORE a change: keeps the undo history."""
        self.hist.append([dict(p) for p in self.points])
        del self.hist[:-200]

    def after_change(self):
        self.save()
        self.refresh_list()
        self.redraw()

    # ── view ────────────────────────────────────────────────────────────────────────────────────
    def fit(self):
        if not self.img:
            return
        W, H = max(2, self.cv.winfo_width()), max(2, self.cv.winfo_height())
        iw, ih = self.img.size
        self.s = min(W / iw, H / ih)
        self.ox, self.oy = (iw - W / self.s) / 2, (ih - H / self.s) / 2
        self.redraw()

    def one(self):
        self.zoom_to(1.0, self.cv.winfo_width() / 2, self.cv.winfo_height() / 2)

    def zoom_to(self, s, sx, sy):
        if not self.img:
            return
        ix, iy = self.ox + sx / self.s, self.oy + sy / self.s
        self.s = s
        self.ox, self.oy = ix - sx / s, iy - sy / s
        self.redraw()

    def center_on(self, x, y):
        if self.s < 1:
            self.s = 1.0
        self.ox = x + 0.5 - self.cv.winfo_width() / 2 / self.s
        self.oy = y + 0.5 - self.cv.winfo_height() / 2 / self.s
        self.redraw()

    def redraw(self):
        if self._pending is None:
            self._pending = self.root.after_idle(self.draw)

    def draw(self):
        self._pending = None
        cv = self.cv
        cv.delete("all")
        if not self.img:
            cv.create_text(20, 20, text="Open… a picture", fill=DIM, anchor="nw")
            return
        W, H = cv.winfo_width(), cv.winfo_height()
        iw, ih = self.img.size
        x0, y0 = max(0, math.floor(self.ox)), max(0, math.floor(self.oy))
        x1, y1 = min(iw, math.ceil(self.ox + W / self.s)), min(ih, math.ceil(self.oy + H / self.s))
        if x1 > x0 and y1 > y0:
            w, h = max(1, round((x1 - x0) * self.s)), max(1, round((y1 - y0) * self.s))
            crop = self.img.crop((x0, y0, x1, y1))
            crop = crop.resize((w, h), Image.NEAREST if self.s >= 2 else Image.BILINEAR,
                               reducing_gap=None if self.s >= 1 else 2.0)
            self._tk = ImageTk.PhotoImage(crop)
            cv.create_image((x0 - self.ox) * self.s, (y0 - self.oy) * self.s, image=self._tk, anchor="nw")
        for i, p in enumerate(self.points):
            sx, sy = (p["x"] + 0.5 - self.ox) * self.s, (p["y"] + 0.5 - self.oy) * self.s
            if not (-40 < sx < W + 40 and -40 < sy < H + 40):
                continue
            col = PICK if i == self.sel else MARK
            for a, b, c, d in ((sx - R_OUT, sy, sx - R_IN, sy), (sx + R_IN, sy, sx + R_OUT, sy),
                               (sx, sy - R_OUT, sx, sy - R_IN), (sx, sy + R_IN, sx, sy + R_OUT)):
                cv.create_line(a + 1, b + 1, c + 1, d + 1, fill="#000000", width=3)
                cv.create_line(a, b, c, d, fill=col, width=2)
            cv.create_text(sx + R_OUT - 2, sy - R_OUT + 2, text=str(i + 1), fill=col, anchor="sw",
                           font=("Segoe UI", 10, "bold"))
            note = (p.get("note") or "").strip()
            if self.show_notes and note and not (self._ed and self._ed[0] == i):
                t = cv.create_text(sx + R_OUT + 4, sy - 2, text=note, fill=col, anchor="nw", width=260,
                                   font=("Segoe UI", 9))
                bb = cv.bbox(t)
                if bb:
                    r = cv.create_rectangle(bb[0] - 4, bb[1] - 2, bb[2] + 4, bb[3] + 2, fill="#000000",
                                            outline=col)
                    cv.tag_lower(r, t)
        if self._ed:
            i, fr, _t = self._ed
            if i < len(self.points):
                p = self.points[i]
                sx, sy = (p["x"] + 0.5 - self.ox) * self.s, (p["y"] + 0.5 - self.oy) * self.s
                fx = min(max(4, sx + R_OUT + 6), max(4, W - 300))
                fy = min(max(4, sy + 6), max(4, H - 110))
                cv.create_window(fx, fy, window=fr, anchor="nw")
        self.info.config(text=f"{self.path.name}   {iw} x {ih}   {len(self.points)} crosshair(s)   "
                              f"zoom {self.s * 100:.0f}%{self.stale_note}")

    # ── mouse ───────────────────────────────────────────────────────────────────────────────────
    def to_img(self, sx, sy):
        return self.ox + sx / self.s - 0.5, self.oy + sy / self.s - 0.5

    def down(self, e):
        self.commit_note()
        self.cv.focus_set()
        self._drag = [e.x, e.y, self.ox, self.oy, False]

    def move(self, e):
        d = self._drag
        if not d:
            return
        if not d[4] and abs(e.x - d[0]) + abs(e.y - d[1]) < 5:
            return
        d[4] = True
        self.ox = d[2] - (e.x - d[0]) / self.s
        self.oy = d[3] - (e.y - d[1]) / self.s
        self.redraw()

    def up(self, e):
        d, self._drag = self._drag, None
        if not d or d[4] or not self.img:
            return
        x, y = self.to_img(e.x, e.y)
        iw, ih = self.img.size
        if not (-0.5 <= x < iw - 0.5 and -0.5 <= y < ih - 0.5):
            return
        hit = self.nearest(e.x, e.y, within=10)
        if hit is not None:                              # clicking a crosshair opens its note
            self.sel = hit
            self.refresh_list()
            self.edit_note(hit)
            return
        self.change()
        self.points.append({"x": round(x, 1), "y": round(y, 1), "note": "",
                            "placed": time.strftime("%Y-%m-%d %H:%M:%S")})
        self.sel = len(self.points) - 1
        self.after_change()
        self.edit_note(self.sel)

    def nearest(self, sx, sy, within=20):
        best, bd = None, within
        for i, p in enumerate(self.points):
            dd = math.hypot((p["x"] + 0.5 - self.ox) * self.s - sx, (p["y"] + 0.5 - self.oy) * self.s - sy)
            if dd <= bd:
                best, bd = i, dd
        return best

    def right(self, e):
        i = self.nearest(e.x, e.y)
        if i is not None:
            self.change()
            self.points.pop(i)
            self.sel = None
            self.after_change()

    def wheel(self, e):
        if not self.img:
            return
        fit = min(self.cv.winfo_width() / self.img.size[0], self.cv.winfo_height() / self.img.size[1])
        s = min(16.0, max(fit * 0.5, self.s * 1.25 ** (e.delta / 120)))
        self.zoom_to(s, e.x, e.y)

    def hover(self, e):
        if self.img:
            x, y = self.to_img(e.x, e.y)
            self.status.config(text=f"x {x:7.1f}   y {y:7.1f}      click = crosshair + note · click a crosshair = edit "
                                    f"its note · drag = pan · wheel = zoom · right click = remove · N = notes on/off · "
                                    f"saved to user_interact/anomalies/{json_path(self.path).name}")

    # ── list, notes, keys ───────────────────────────────────────────────────────────────────────
    def refresh_list(self):
        self.lst.delete(0, "end")
        for i, p in enumerate(self.points):
            self.lst.insert("end", f"{i + 1:>3}  {p['x']:7.1f} {p['y']:7.1f}  {first_line(p.get('note', ''))}")
        if self.sel is not None and self.sel < len(self.points):
            self.lst.selection_set(self.sel)
            self.lst.see(self.sel)
            self.note.delete("1.0", "end")
            self.note.insert("1.0", self.points[self.sel].get("note", ""))

    def on_pick(self, _e=None):
        cur = self.lst.curselection()
        if not cur:
            return
        self.commit_note()
        self.sel = cur[0]
        p = self.points[self.sel]
        self.note.delete("1.0", "end")
        self.note.insert("1.0", p.get("note", ""))
        self.center_on(p["x"], p["y"])

    # the note box beside a crosshair
    def edit_note(self, i: int):
        self.commit_note()
        fr = tk.Frame(self.cv, bg=PICK, padx=1, pady=1)
        t = tk.Text(fr, width=36, height=3, bg=PANEL, fg=FG, insertbackground=FG, relief="flat", wrap="word",
                    font=("Segoe UI", 10))
        t.insert("1.0", self.points[i].get("note", ""))
        t.pack()
        tk.Label(fr, text=f"note {i + 1}:  Enter = save · Shift+Enter = new line · Esc = close", bg=PANEL, fg=DIM,
                 anchor="w", font=("Segoe UI", 8)).pack(fill="x")
        t.bind("<Return>", lambda e: (self.commit_note(), "break")[1])
        t.bind("<KP_Enter>", lambda e: (self.commit_note(), "break")[1])
        t.bind("<Shift-Return>", lambda e: (t.insert("insert", "\n"), "break")[1])
        t.bind("<Escape>", lambda e: (self.commit_note(), "break")[1])
        self._ed = (i, fr, t)
        self.redraw()
        self.root.after(30, t.focus_set)

    def close(self):
        """Owner 2026-12-11: "when I do close the Anomaly Pinpointer are the pinpoints already saved?" -- points save
        on every change; a note box still open, or side-panel typing inside its 0.5 s pause, is saved here first."""
        try:
            if getattr(self, "_ed", None):
                self.commit_note()
            if getattr(self, "_side_after", None):
                self.root.after_cancel(self._side_after)
                self.side_save()
        finally:
            self.root.destroy()

    def commit_note(self):
        if not self._ed:
            return
        i, fr, t = self._ed
        self._ed = None
        text = t.get("1.0", "end-1c").strip()
        fr.destroy()
        if i < len(self.points) and text != (self.points[i].get("note") or ""):
            self.change()
            self.points[i]["note"] = text
            self.points[i]["noted"] = time.strftime("%Y-%m-%d %H:%M:%S")
            self.save()
        self.refresh_list()
        self.redraw()
        self.cv.focus_set()

    def side_typed(self, _e=None):
        if self._side_after:
            self.root.after_cancel(self._side_after)
        self._side_after = self.root.after(500, self.side_save)

    def side_save(self):
        self._side_after = None
        if self.sel is None or self.sel >= len(self.points):
            return
        text = self.note.get("1.0", "end-1c").strip()
        if text != (self.points[self.sel].get("note") or ""):
            self.change()
            self.points[self.sel]["note"] = text
            self.points[self.sel]["noted"] = time.strftime("%Y-%m-%d %H:%M:%S")
            self.save()
            sel = self.sel
            self.lst.delete(sel)
            p = self.points[sel]
            self.lst.insert(sel, f"{sel + 1:>3}  {p['x']:7.1f} {p['y']:7.1f}  {first_line(text)}")
            self.lst.selection_set(sel)
            self.redraw()

    def toggle_notes(self):
        self.show_notes = not self.show_notes
        self.notes_btn.config(text=f"Notes on the picture: {'ON' if self.show_notes else 'OFF'}  (N)")
        self.redraw()

    def delete_sel(self):
        if self.sel is None or self.sel >= len(self.points):
            return
        if self._ed:
            self._ed[1].destroy()
            self._ed = None
        self.change()
        self.points.pop(self.sel)
        self.sel = None
        self.after_change()

    def undo(self):
        if self.hist:
            self.points = self.hist.pop()
            self.sel = None
            self.after_change()

    def clear(self):
        if self.points:
            self.change()
            self.points = []
            self.sel = None
            self.after_change()

    def key(self, e):
        if isinstance(self.root.focus_get(), (tk.Entry, tk.Text)):
            return
        ctrl = bool(e.state & 0x4)
        k = e.keysym.lower()
        if ctrl and k == "z":
            self.undo()
        elif k == "f":
            self.fit()
        elif k == "1":
            self.one()
        elif k in ("delete", "backspace"):
            self.delete_sel()
        elif k == "n":
            self.toggle_notes()

    # ── export ──────────────────────────────────────────────────────────────────────────────────
    def export(self) -> Path | None:
        if not self.img:
            return None
        out = self.img.copy()
        dr = ImageDraw.Draw(out)
        iw, _ih = out.size
        ro, ri, wd = max(18, iw // 70), max(5, iw // 260), max(2, iw // 700)
        try:
            font = ImageFont.truetype("segoeuib.ttf", max(14, iw // 90))
            small = ImageFont.truetype("segoeui.ttf", max(12, iw // 120))
        except OSError:
            font = small = ImageFont.load_default()
        for i, p in enumerate(self.points):
            x, y = p["x"] + 0.5, p["y"] + 0.5
            for a, b, c, d in ((x - ro, y, x - ri, y), (x + ri, y, x + ro, y), (x, y - ro, x, y - ri), (x, y + ri, x, y + ro)):
                dr.line((a, b, c, d), fill=(0, 0, 0), width=wd + 2)
                dr.line((a, b, c, d), fill=(255, 214, 10), width=wd)
            dr.text((x + ro * 0.7, y - ro * 1.1), str(i + 1), fill=(255, 214, 10), font=font, anchor="ls")
            note = (p.get("note") or "").strip()
            if note:                                     # the note, burned in beside its crosshair
                lines = []
                for para in note.splitlines():
                    cur = ""
                    for w in para.split():
                        if len(cur) + len(w) + 1 > 36 and cur:
                            lines.append(cur)
                            cur = w
                        else:
                            cur = f"{cur} {w}".strip()
                    lines.append(cur)
                tx, ty = x + ro + ri, y - ri
                bb = dr.multiline_textbbox((tx, ty), "\n".join(lines), font=small)
                dr.rectangle((bb[0] - 6, bb[1] - 4, bb[2] + 6, bb[3] + 4), fill=(0, 0, 0), outline=(255, 214, 10))
                dr.multiline_text((tx, ty), "\n".join(lines), fill=(255, 214, 10), font=small)
        NOTES_DIR.mkdir(parents=True, exist_ok=True)
        dst = NOTES_DIR / (self.path.stem + "_anomalies_marked.png")
        out.save(dst)
        self.status.config(text=f"wrote user_interact/anomalies/{dst.name}")
        return dst


def main() -> int:
    try:                                          # crisp on high-DPI Windows screens
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else (DEFAULT if DEFAULT.exists() else None)
    root = tk.Tk()
    App(root, path)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
