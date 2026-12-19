#!/usr/bin/env python3
"""Dual-band bias tuner: drag sliders, see the false colour live (owner 2026-12-01: "Is there a way you can make
me a slider and I can slide through all the values and in live time it shows me?").

The node (pipeline/line_bend.py) only moves COLOUR, never brightness, so the preview is the target's finished
TRUE-COLOUR render with the node's colour change (OKLab a, b) added on top, recomputed at screen size on every
move. The line amounts are the node's own (linear extraction, starlight set aside, OIII denoised). The finisher's
later steps act on brightness and saturation, so the real render can differ slightly; "Save anchor" stores the
values so the node's curves can be fitted to them.

    python tools/dualband_tuner.py [target]      # e.g. ngc6871
"""
from __future__ import annotations

import json
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "pipeline"), str(ROOT / "src"), str(ROOT / "tools")]
import line_bend as LB  # noqa: E402

ANCHORS = ROOT / "data" / "dualband_anchors.json"
LAYERS = ROOT / "data" / "tuner_layers"     # full-size finisher layers (uniform_noise STAGE_FULL_DIR), per target
VIEW_W, VIEW_H = 900, 900


def lp_targets() -> list[str]:
    from astropy.io import fits
    out = []
    for d in sorted((ROOT / "siril").iterdir()):
        p = d / "work_prot" / f"{d.name}full_pccden.fits"
        if p.exists() and (d / "work_prot" / f"starless_{d.name}full_stretched.fits").exists():
            try:
                if "LP" in str(fits.getheader(p).get("FILTER", "")).upper():
                    out.append(d.name)
            except Exception:                                          # noqa: BLE001
                pass
    return out


def true_colour_render(tid: str) -> Path | None:
    for p in (ROOT / f"shipping_review/review/{tid}.jpg",
              ROOT / f"siril/{tid}/output/{tid}full_protected.jpg"):
        if p.exists():
            return p
    return None


class Tuner:
    def __init__(self, root: tk.Tk, tid: str | None):
        self.root = root
        root.title("Dual-band bias tuner")
        root.configure(bg="#111")
        self.targets = lp_targets()
        top = ttk.Frame(root)
        top.pack(side="top", fill="x", padx=8, pady=6)
        ttk.Label(top, text="Target").pack(side="left")
        self.tid = tk.StringVar(value=tid if tid in self.targets else (self.targets[0] if self.targets else ""))
        cb = ttk.Combobox(top, textvariable=self.tid, values=self.targets, width=12, state="readonly")
        cb.pack(side="left", padx=6)
        cb.bind("<<ComboboxSelected>>", lambda e: self.load())
        self.status = ttk.Label(top, text="")
        self.status.pack(side="left", padx=12)
        body = ttk.Frame(root)
        body.pack(fill="both", expand=True)
        self.canvas = tk.Label(body, bg="#000", width=VIEW_W, height=VIEW_H, cursor="fleur")
        self.canvas.pack(side="left", padx=8, pady=4)
        # zoom: mouse wheel toward the cursor; pan: drag. Double-click = whole frame.
        self.canvas.bind("<MouseWheel>", self.on_wheel)
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<Double-Button-1>", lambda e: self.fit())
        side = ttk.Frame(body)
        side.pack(side="left", fill="y", padx=8)
        self.vars = {}

        def slider(key, label, lo, hi, val, res=0.01):
            ttk.Label(side, text=label).pack(anchor="w", pady=(10, 0))
            v = tk.DoubleVar(value=val)
            s = tk.Scale(side, from_=lo, to=hi, resolution=res, orient="horizontal", length=280, variable=v,
                         command=(lambda _=None: self.show()) if key == "stars" else (lambda _=None: self.schedule()),
                         bg="#222", fg="#ddd", troughcolor="#444",
                         highlightthickness=0)
            s.pack(anchor="w")
            self.vars[key] = v
        slider("style", "Mix style   0 = v23 (hue mix)  ...  1 = v8 (added colour)", 0, 1, 0.5)
        slider("t", "Bend strength", 0, 0.6, 0.15)
        slider("oiii", "OIII (blue) boost", 1.0, 2.5, 1.75)
        slider("h", "Hydrogen (red) boost", 1.0, 2.5, 1.0)
        slider("stars", "Stars   1 = as rendered  ...  4 = toned way down (faint stars and wings first)", 1.0, 4.0, 1.0)
        self.compare = tk.BooleanVar(value=False)
        ttk.Checkbutton(side, text="Show true colour (compare)", variable=self.compare,
                        command=lambda: self.show()).pack(anchor="w", pady=(14, 0))
        ttk.Button(side, text="Reset to the node's own values", command=self.reset).pack(anchor="w", pady=(14, 0))
        ttk.Button(side, text="Save anchor (these values look right)", command=self.save).pack(anchor="w", pady=(6, 0))
        self.readout = ttk.Label(side, text="", justify="left")
        self.readout.pack(anchor="w", pady=(14, 0))
        self._job = None
        self.D = None
        root.after(50, self.load)

    def load(self):
        tid = self.tid.get()
        if not tid:
            return
        self.status.config(text=f"loading {tid} (the OIII denoise takes ~15 s) ...")
        self.root.update()
        t0 = time.time()
        D = LB.linear_lines(ROOT / "siril" / tid / "work_prot", f"{tid}full")
        rp = true_colour_render(tid)
        # the node's arrays (half size) are in FITS row order (bottom-up); the JPG is top-down
        self.D = dict(D, **{k: np.ascontiguousarray(D[k][::-1]) for k in ("Lst", "cs", "s")})
        lay = LAYERS / tid
        if (lay / "starless_sharpen.npy").exists() and (lay / "star_dr.npy").exists():
            # the finisher's own layers: the starless picture (where the node's colour change belongs) and the
            # star layer, screened together here exactly as the finisher does (checked: within 0.0003)
            fin = np.load(lay / "starless_sharpen.npy").astype(np.float32)
            self.stars = np.load(lay / "star_dr.npy").astype(np.float32)
            rp = lay / "render" / f"{tid}full_protected.jpg"
        else:
            fin = cv2.imread(str(rp))[..., ::-1].astype(np.float32) / 255   # the finished render (stars in it)
            self.stars = None
        self.fin_lab = LB._oklab(fin.reshape(-1, 3)).reshape(fin.shape).astype(np.float32)
        self.base_lab = LB._oklab(self.D["Lst"].reshape(-1, 3)).reshape(self.D["Lst"].shape)
        self.dab = np.zeros(self.D["Lst"].shape[:2] + (2,), np.float32)
        self.fit()
        self.render_src = rp
        self.status.config(text=f"{tid}  ({time.time() - t0:.0f} s)   preview over {rp.name}")
        anc = json.loads(ANCHORS.read_text(encoding="utf-8")).get(tid) if ANCHORS.exists() else None
        if anc:                                                        # start where the owner left it
            for k in ("style", "t", "oiii", "h", "stars"):
                if k in anc:
                    self.vars[k].set(anc[k])
            self.schedule()
        else:
            self.reset()

    def reset(self):
        if self.D is None:
            return
        hg, og, _ = LB.seen_gains_linear(self.D)
        share = LB.already_colourful(self.D)
        k = LB.colour_scale(share)
        self.vars["t"].set(round(0.3 * k, 3))
        self.vars["oiii"].set(round(1 + (og - 1) * k, 2))
        self.vars["h"].set(round(1 + (hg - 1) * k, 2))
        self.schedule()

    def schedule(self):
        if self._job:
            self.root.after_cancel(self._job)
        self._job = self.root.after(80, self.draw)

    def values(self) -> dict:
        return {k: float(v.get()) for k, v in self.vars.items()}

    def help_text(self) -> str:
        v = self.values()
        return (f"style {v['style']:.2f}\nbend {v['t']:.3f}\nOIII x{v['oiii']:.2f}\nhydrogen x{v['h']:.2f}\n"
                f"stars L^{v['stars']:.2f}{'' if self.stars is not None else '  (no star layer for this target)'}\n\n"
                f"zoom {self.zoom:.1f}x\n(wheel = zoom, drag = pan,\ndouble-click = whole frame)")

    def draw(self):
        """Slider change: the node's colour change at half size (colour is low-resolution), then the view."""
        self._job = None
        if self.D is None:
            return
        v = self.values()
        a = LB.compose_v8(self.D, v["t"], v["oiii"], v["h"]) if v["style"] > 0 else None
        b = LB.compose_hue(self.D, v["t"], v["oiii"], v["h"]) if v["style"] < 1 else None
        bent = b if a is None else a if b is None else (v["style"] * a + (1 - v["style"]) * b)
        self.dab = (LB._oklab(bent.reshape(-1, 3)).reshape(bent.shape)[..., 1:] - self.base_lab[..., 1:]).astype(np.float32)
        self.show()

    # ---- view (zoom / pan) ---------------------------------------------------------------------------------
    def fit(self):
        H, W = self.fin_lab.shape[:2]
        self.base = min(VIEW_W / W, VIEW_H / H)          # display px per full-res px at zoom 1 (the whole frame)
        self.zoom, self.cx, self.cy = 1.0, W / 2, H / 2
        self.show()

    def show(self):
        if self.D is None:
            return
        H, W = self.fin_lab.shape[:2]
        sc = self.base * self.zoom
        cw, ch = min(W, VIEW_W / sc), min(H, VIEW_H / sc)
        self.cx = float(np.clip(self.cx, cw / 2, W - cw / 2))
        self.cy = float(np.clip(self.cy, ch / 2, H - ch / 2))
        x0, y0 = int(self.cx - cw / 2), int(self.cy - ch / 2)
        x1, y1 = min(W, int(x0 + cw)), min(H, int(y0 + ch))
        ow, oh = max(1, int(round((x1 - x0) * sc))), max(1, int(round((y1 - y0) * sc)))
        interp = cv2.INTER_AREA if sc < 1 else cv2.INTER_LANCZOS4
        lab = cv2.resize(np.ascontiguousarray(self.fin_lab[y0:y1, x0:x1]), (ow, oh), interpolation=interp)
        if not self.compare.get():
            h2, w2 = self.dab.shape[:2]                       # the half-size colour change, same frame
            fx, fy = w2 / W, h2 / H
            ya, xa = int(y0 * fy), int(x0 * fx)
            d = self.dab[ya:max(int(y1 * fy), ya + 1), xa:max(int(x1 * fx), xa + 1)]
            lab[..., 1:] += cv2.resize(np.ascontiguousarray(d), (ow, oh), interpolation=cv2.INTER_LINEAR)
        out = np.clip(LB._from_oklab(lab.reshape(-1, 3)).reshape(lab.shape), 0, 1)
        if self.stars is not None:
            st = cv2.resize(np.ascontiguousarray(self.stars[y0:y1, x0:x1]), (ow, oh), interpolation=interp)
            pw = float(self.vars["stars"].get())
            if pw != 1.0:                                 # the finisher's star_balance curve, L -> L^p, colour kept
                Ls = np.clip(st.mean(axis=2), 1e-6, 1)
                st = np.clip(st * np.power(Ls, pw - 1.0)[..., None], 0, 1)
            out = 1 - (1 - out) * (1 - st)                # screened back, as the finisher does
        self.photo = ImageTk.PhotoImage(Image.fromarray((out * 255 + 0.5).astype(np.uint8)))
        self.canvas.config(image=self.photo, width=VIEW_W, height=VIEW_H)
        self.view = (x0, y0, sc, ow, oh)
        self.readout.config(text=self.help_text())

    def _to_image(self, ex, ey):
        x0, y0, sc, ow, oh = self.view
        ox, oy = (VIEW_W - ow) / 2, (VIEW_H - oh) / 2      # the Label centres the picture
        return x0 + (ex - ox) / sc, y0 + (ey - oy) / sc

    def on_wheel(self, e):
        if self.D is None:
            return
        ix, iy = self._to_image(e.x, e.y)
        z = float(np.clip(self.zoom * (1.25 if e.delta > 0 else 0.8), 1.0, 16.0))
        if z == self.zoom:
            return
        sc_new = self.base * z
        self.cx = ix - (e.x - VIEW_W / 2) / sc_new          # keep the point under the cursor in place
        self.cy = iy - (e.y - VIEW_H / 2) / sc_new
        self.zoom = z
        self.show()

    def on_press(self, e):
        self._drag = (e.x, e.y, self.cx, self.cy)

    def on_drag(self, e):
        if self.D is None or not hasattr(self, "_drag"):
            return
        x, y, cx, cy = self._drag
        sc = self.base * self.zoom
        self.cx, self.cy = cx - (e.x - x) / sc, cy - (e.y - y) / sc
        self.show()

    def save(self):
        if self.D is None:
            return
        d = json.loads(ANCHORS.read_text(encoding="utf-8")) if ANCHORS.exists() else {}
        d[self.tid.get()] = dict(self.values(), saved=time.strftime("%Y-%m-%d %H:%M"),
                                 already_colourful=round(LB.already_colourful(self.D), 4), node_version=LB.VERSION)
        ANCHORS.write_text(json.dumps(d, indent=1), encoding="utf-8")
        self.status.config(text=f"saved anchor for {self.tid.get()} -> data/dualband_anchors.json")


if __name__ == "__main__":
    r = tk.Tk()
    Tuner(r, sys.argv[1] if len(sys.argv) > 1 else "ngc6871")
    r.mainloop()
