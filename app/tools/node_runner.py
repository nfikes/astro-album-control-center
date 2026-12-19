#!/usr/bin/env python3
"""Run a pipeline from the Pipeline Development editor NODE BY NODE, exactly as drawn (owner 2026-11-29:
"Work on it so the app makes sense and works properly" -- a 5-node test must give a 5-node result).

    python tools/node_runner.py --job DIR --pipeline NAME --target ic1712 --chain subs,platesolve,category,stack,...

Each node does its own job on the image the previous one left, and nothing else runs:
  subs         the test set's staged subs (up to 60)
  platesolve   ASTAP on a copy of the first sub (records whether the field solves)
  category     routing only (the editor already chose the branch)
  discard      Sub organization: drops the subs it would hold out
  stack        Siril: debayer, register, reject-and-weight stack -> a LINEAR master
  bgext        background extraction (pipelines.graxpert_bgext)
  pcc          ASTAP plate solve + Siril SPCC colour calibration
  denoise      GraXpert AI denoise (presets/final_denoise.py), strength from the node
  stretch      an auto-stretch to the node's target background (midtones transfer, linked)
  starnet      StarNet split: the image goes on starless, the stars are kept for recombine
  recombine    stars screened back onto the image
  saturation   colour saturation (luminance kept), amount from the node
  final_denoise  GraXpert denoise again, strength from the node
  sharpen      unsharp mask, amount from the node
  ship/output  writes what the chain produced -- a LINEAR image when no stretch ran (near black: correct)
Anything else is a stage of the album's own finishing script that cannot run on its own yet: it is
SKIPPED and listed, never quietly replaced. Every node that runs leaves a snapshot (linear ones are
shown display-stretched, and say so). Status -> DIR/status.json, pictures -> data/pipeline_tests/<job>/.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT / "src"))
import node_trace as NT
PRESETS = ROOT / "pipeline" / "presets"
ADJUST = {"brightness", "contrast", "gamma", "levels", "curves", "hsv", "color_balance", "blur",
          "chroma_smooth", "combine"}
SNAP_LONG = 640


# ── images ───────────────────────────────────────────────────────────────────
def load(p: Path) -> np.ndarray:
    from astropy.io import fits
    d = np.asarray(fits.getdata(str(p)), dtype=np.float32)
    if d.ndim == 2:
        d = np.stack([d, d, d])
    if d.shape[0] != 3 and d.shape[-1] == 3:
        d = np.moveaxis(d, -1, 0)
    return np.nan_to_num(d)


def save_fits(d: np.ndarray, p: Path, like: Path | None = None) -> Path:
    from astropy.io import fits
    hdr = None
    if like is not None and like.exists():
        try:
            hdr = fits.getheader(str(like))
        except Exception:                                    # noqa: BLE001
            hdr = None
    fits.writeto(str(p), d.astype(np.float32), header=hdr, overwrite=True)
    return p


def mtf(x: np.ndarray, b: float) -> np.ndarray:
    return ((b - 1) * x) / ((2 * b - 1) * x - b)


def stretch_params(d: np.ndarray, target: float = 0.25) -> tuple[float, float | None]:
    """(shadows clip, midtones balance) of a linked midtones-transfer stretch: shadows at median - 2.8 MAD,
    the median to `target`."""
    lum = d.mean(axis=0)
    med = float(np.median(lum))
    mad = float(np.median(np.abs(lum - med))) * 1.4826
    c0 = max(0.0, med - 2.8 * mad)
    m = (med - c0) / max(1e-6, 1 - c0)
    if m <= 0 or m >= 1:
        return c0, None
    return c0, m * (target - 1) / (2 * target * m - target - m)


def apply_stretch(d: np.ndarray, c0: float, b: float | None) -> np.ndarray:
    x = np.clip((d - c0) / max(1e-6, 1 - c0), 0, 1)
    return x if b is None else np.clip(mtf(x, b), 0, 1)


def autostretch(d: np.ndarray, target: float = 0.25) -> np.ndarray:
    return apply_stretch(d, *stretch_params(d, target))


def to_jpeg(d: np.ndarray, p: Path, long_side: int | None = None) -> None:
    import cv2
    img = np.moveaxis(np.clip(d, 0, 1), 0, -1)[::-1]          # FITS rows run bottom-up
    if img.shape[0] > img.shape[1]:                           # landscape, as the album shows photos
        img = np.rot90(img)                                   # (owner 2026-11-29: nodes must not swell)
    if long_side:
        h, w = img.shape[:2]
        s = long_side / max(h, w)
        if s < 1:
            img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(p), (img[..., ::-1] * 255 + 0.5).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 88])


def param(node: dict, *names: str, default=None):
    for k, v, *_ in node.get("params") or []:
        if k in names and v not in (None, "", "—", False):
            try:
                return float(v)
            except (TypeError, ValueError):
                return v
    return default


# ── the run ──────────────────────────────────────────────────────────────────
class Run:
    def __init__(self, job: Path, tid: str):
        import pipelines as P
        self.P = P
        self.job, self.tid, self.t = job, tid, P.TARGETS[tid]
        self.work = job / "work"
        self.work.mkdir(parents=True, exist_ok=True)
        self.pub = ROOT / "data" / "pipeline_tests" / job.name
        self.pub.mkdir(parents=True, exist_ok=True)
        self.subs: list[Path] = []
        self.img: Path | None = None
        self.stars: Path | None = None
        self.stretched = False
        self.snaps: dict[str, str] = {}          # EXACTLY each stage's output (owner 2026-11-29)
        self.views: dict[str, str] = {}          # the same, stretched for viewing -- linear stages only
        self.notes: list[str] = []
        self.skipped: list[str] = []
        self.passed: list[str] = []
        self.outputs: dict[str, Path] = {}       # each stage's own result, for Combine
        # ONE display stretch for every linear snapshot of this test (owner 2026-11-29: a node's picture
        # "is not what they have at the output"): set once, on the first linear image, aimed at the
        # chain's own Stretch target -- so stages compare truly (DBE's darker sky, colour cal's colour)
        self.disp: tuple | None = None
        self.disp_target = 0.25
        self.n = 0

    def say(self, state: str, step: str = "", **kw) -> None:
        try:
            tr = NT.current()
            if tr is not None:
                kw.setdefault("trace", tr.summary())
        except Exception:                                      # noqa: BLE001 -- status never fails a test
            pass
        (self.job / "status.json").write_text(json.dumps({"state": state, "step": step, "passed": self.passed,
            "snaps": self.snaps, "views": self.views, "notes": self.notes, "skipped": self.skipped, **kw}),
            encoding="utf-8")

    def view_of(self, d: np.ndarray) -> np.ndarray:
        """The test's ONE display stretch (set on the first linear image, aimed at the chain's Stretch)."""
        if self.disp is None:
            self.disp = stretch_params(d, self.disp_target)
        return apply_stretch(d, *self.disp)

    def sub_picture(self) -> np.ndarray | None:
        """The reference sub as it came off the telescope: its colour pixels gathered 2x2 (no interpolation)."""
        if getattr(self, "_subpic", None) is not None:
            return self._subpic
        if not self.subs:
            return None
        from astropy.io import fits
        with fits.open(str(self.subs[0])) as hd:
            raw = np.asarray(hd[0].data, dtype=np.float32)
            pat = str(hd[0].header.get("BAYERPAT", "GRBG")).upper()
        if raw.ndim == 3:
            self._subpic = raw / max(1.0, float(raw.max()))
            return self._subpic
        raw = raw / (65535.0 if raw.max() > 1.5 else 1.0)
        q = {pat[0]: raw[0::2, 0::2], pat[1]: raw[0::2, 1::2], pat[2]: raw[1::2, 0::2], pat[3]: raw[1::2, 1::2]}
        gs = [raw[i::2, j::2] for (i, j), c in zip(((0, 0), (0, 1), (1, 0), (1, 1)), pat) if c == "G"]
        h = min(x.shape[0] for x in q.values()); w = min(x.shape[1] for x in q.values())
        g = sum(x[:h, :w] for x in gs) / max(1, len(gs))
        self._subpic = np.stack([q.get("R", g)[:h, :w], g, q.get("B", g)[:h, :w]]).astype(np.float32)
        return self._subpic

    def snap(self, nid: str, label: str = "") -> None:
        # owner 2026-11-29: "Every node should have an image when done" -- before the stack that is the
        # reference sub as it came off the telescope; a stage that changes nothing shows what it passes on
        if self.img is None or not self.img.exists():
            d = self.sub_picture()
            if d is None:
                return
            out = self.pub / f"snap_{nid.replace('@', '_')}.jpg"
            to_jpeg(d, out, SNAP_LONG)
            self.snaps[nid] = f"/data/pipeline_tests/{self.job.name}/{out.name}"
            v = out.with_name(out.stem + "_view.jpg")
            to_jpeg(autostretch(d, self.disp_target), v, SNAP_LONG)
            self.views[nid] = f"/data/pipeline_tests/{self.job.name}/{v.name}"
            if label:
                self.notes.append(f"{nid}: {label}")
            return
        d = load(self.img)
        # the picture is EXACTLY the stage's output (owner 2026-11-29: "exactly what is on that node's
        # output"); a linear one also gets a stretched copy for the node's "stretch" switch
        out = self.pub / f"snap_{nid.replace('@', '_')}.jpg"
        to_jpeg(d, out, SNAP_LONG)
        self.snaps[nid] = f"/data/pipeline_tests/{self.job.name}/{out.name}"
        if not self.stretched:
            v = out.with_name(out.stem + "_view.jpg")
            to_jpeg(self.view_of(d), v, SNAP_LONG)
            self.views[nid] = f"/data/pipeline_tests/{self.job.name}/{v.name}"
            label = (label + " · " if label else "") + "linear: the exact output is near black (the switch shows it stretched)"
        if label:
            self.notes.append(f"{nid}: {label}")

    def next_img(self, name: str) -> Path:
        self.n += 1
        return self.work / f"{self.n:02d}_{name}.fits"

    def need_img(self, what: str) -> bool:
        if self.img is None:
            self.notes.append(f"{what}: no image yet (no Stack before it) -- skipped")
            return False
        return True


def run_node(R: Run, node: dict) -> str:
    """Runs one node; returns 'ran', 'skipped' or 'noop'."""
    P, t = R.P, R.t
    # the stage's own id: "stack@galaxy" is a stack, "stack_2" a pasted copy of one; "stretch_prep"
    # is NOT a stretch (exact names only)
    import re
    kind = "category" if node.get("type") == "category" else re.sub(r"_\d+$", "", str(node.get("id", "")).split("@")[0])
    nid = node["id"]
    if kind == "subs":
        subs = sorted((ROOT / "siril" / R.tid / "subs").glob("*.fit*"))
        if len(subs) > 60:
            subs = subs[:: max(1, len(subs) // 60)][:60]
        R.subs = subs
        R.notes.append(f"subs: {len(subs)} subs of {t.obj_name}")
        return "noop"
    if kind == "category":
        return "noop"
    if kind == "platesolve":
        if not R.subs:
            return "noop"
        from astap_presolve import presolve
        c = R.work / ("solve_" + R.subs[0].name)
        shutil.copy2(R.subs[0], c)
        ok = presolve(c, t.ra, t.dec, quiet=True)
        R.notes.append(f"platesolve: {'solved' if ok else 'did NOT solve'} ({R.subs[0].name})")
        return "ran"
    if kind == "discard":
        conv = R.work / "conv.txt"
        conv.write_text("".join(f"'{s}' -> 'x' image {i}\n" for i, s in enumerate(R.subs)), encoding="utf-8")
        held, said = P.organize_subs(t, conv)
        names = {Path(str(h)).name for h in held}
        before = len(R.subs)
        R.subs = [s for s in R.subs if s.name not in names]
        R.notes.append(f"discard: kept {len(R.subs)} of {before}")
        return "ran"
    if kind == "stack":
        if len(R.subs) < 2:
            R.notes.append("stack: fewer than 2 subs -- skipped")
            return "skipped"
        lights = R.work / "lights"
        lights.mkdir(exist_ok=True)
        for s in R.subs:
            dst = lights / s.name
            if not dst.exists():
                try:
                    os.link(s, dst)
                except OSError:
                    shutil.copy2(s, dst)
        proc = (R.work / "proc").resolve()
        out = R.work.resolve() / "stacked"
        scr = R.work / "stack.ssf"
        scr.write_text(f"""requires 1.4.0
setext fits
cd "{lights.resolve().as_posix()}"
convert light -out=../proc -debayer
cd ../proc
register light -2pass
seqapplyreg light -framing=min -filter-round=3k -filter-wfwhm=3k
stack r_light rej w 3 3 -norm=addscale -output_norm -weight=wfwhm -32b -out=../stacked
close
""", encoding="utf-8")
        from config import SIRIL_CLI
        r = subprocess.run([SIRIL_CLI, "-s", str(scr.resolve())], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=3600)
        (R.job / "stack.log").write_text(r.stdout + r.stderr, encoding="utf-8")
        res = out.with_suffix(".fits")
        if not res.exists():
            raise RuntimeError(f"Siril stacked nothing (exit {r.returncode}); see stack.log")
        shutil.rmtree(proc, ignore_errors=True)
        R.img = res
        R.notes.append(f"stack: {len(R.subs)} subs stacked")
        return "ran"
    if kind == "bgext":
        if not R.need_img("bgext"):
            return "skipped"
        out = R.next_img("bgext")
        P.graxpert_bgext(R.img, out)
        if not out.exists():
            raise RuntimeError("background extraction produced nothing")
        R.img = out
        return "ran"
    if kind == "pcc":
        if not R.need_img("pcc"):
            return "skipped"
        from astap_presolve import presolve
        src = R.next_img("pcc_in")
        shutil.copy2(R.img, src)
        presolve(src, t.ra, t.dec, quiet=True)
        out = src.with_name(src.stem.replace("_in", "") + ".fits")
        from astropy.io import fits
        import osc_sensor as _osc                     # SPCC sensor from the subs (12-07)
        filt = str(fits.getheader(str(R.subs[0] if R.subs else src)).get("FILTER", "")).upper()
        osc_filter = "ZWO Seestar LP" if "LP" in filt else "UV/IR Block"
        scr = R.work / "pcc.ssf"
        scr.write_text(f"""requires 1.4.0
setext fits
cd "{R.work.resolve().as_posix()}"
load {src.stem}
platesolve {t.ra} {t.dec} -focal=160 -pixelsize=2.9
spcc_list oscsensor
spcc_list oscfilter
spcc "-oscsensor={_osc.for_frame(R.subs[0] if R.subs else src)[0]}" "-oscfilter={osc_filter}"
save {out.stem}
close
""", encoding="utf-8")
        from config import SIRIL_CLI
        r = subprocess.run([SIRIL_CLI, "-s", str(scr.resolve())], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=1800)
        (R.job / "pcc.log").write_text(r.stdout + r.stderr, encoding="utf-8")
        if not out.exists():
            R.notes.append("pcc: colour calibration did not run (see pcc.log) -- image kept as it was")
            return "skipped"
        R.img = out
        return "ran"
    if kind in ("denoise", "final_denoise"):
        if not R.need_img(kind):
            return "skipped"
        strength = param(node, "--graxpert-denoise", "--final-denoise", "--final-denoise2",
                         default=0.5 if kind == "denoise" else 0.6)
        stem = R.next_img("denoise").with_suffix("")
        r = subprocess.run([sys.executable, str(PRESETS / "final_denoise.py"), str(R.img), str(stem),
                            "--strength", str(strength)], capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=3600)
        out = stem.with_suffix(".fits")
        if not out.exists():
            raise RuntimeError(f"AI denoise produced nothing: {(r.stdout + r.stderr)[-300:]}")
        R.img = out
        R.notes.append(f"{nid}: AI denoise, strength {strength}")
        return "ran"
    if kind == "stretch":
        if not R.need_img("stretch"):
            return "skipped"
        target = param(node, "--target", default=0.25)
        target = float(target) if isinstance(target, (int, float)) and 0.05 <= float(target) <= 0.6 else 0.25
        d = autostretch(load(R.img), target)
        R.img = save_fits(d, R.next_img("stretched"), R.img)
        R.stretched = True
        R.notes.append(f"stretch: background to {target}")
        return "ran"
    if kind == "starnet":
        from config import STARNET_EXE
        if not R.need_img("starnet") or not STARNET_EXE or not Path(STARNET_EXE).exists():
            R.notes.append("starnet: StarNet is not installed -- skipped")
            return "skipped"
        import cv2
        d = load(R.img)
        src = R.work / f"{R.n:02d}_starnet_in.tif"
        cv2.imwrite(str(src), (np.moveaxis(np.clip(d, 0, 1), 0, -1)[..., ::-1] * 65535).astype(np.uint16))
        out = src.with_name(src.stem.replace("_in", "_starless") + ".tif")
        subprocess.run([STARNET_EXE, "-i", str(src), "-o", str(out)], cwd=str(Path(STARNET_EXE).parent),
                       capture_output=True, timeout=3600)
        if not out.exists():
            raise RuntimeError("StarNet produced nothing")
        sl = np.moveaxis(cv2.imread(str(out), cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float32) / 65535, -1, 0)
        stars = np.clip(d - sl, 0, 1)
        R.stars = save_fits(stars, R.next_img("stars"), R.img)
        R.img = save_fits(sl, R.next_img("starless"), R.img)
        return "ran"
    if kind == "recombine":
        if R.stars is None or not R.need_img("recombine"):
            R.notes.append("recombine: no StarNet split before it -- nothing to put back")
            return "noop"
        a, s = load(R.img), load(R.stars)
        R.img = save_fits(1 - (1 - a) * (1 - s), R.next_img("recombined"), R.img)
        R.stars = None
        return "ran"
    if kind == "saturation":
        if not R.need_img("saturation"):
            return "skipped"
        amt = param(node, "--saturation", "--sat", default=1.5)
        amt = float(amt) if isinstance(amt, (int, float)) else 1.5
        d = load(R.img)
        lum = d.mean(axis=0, keepdims=True)
        R.img = save_fits(np.clip(lum + amt * (d - lum), 0, 1), R.next_img("saturation"), R.img)
        R.notes.append(f"saturation: x{amt}")
        return "ran"
    if kind == "sharpen":
        if not R.need_img("sharpen"):
            return "skipped"
        import cv2
        amt = param(node, "--sharpen", "--amount", default=0.3)
        amt = float(amt) if isinstance(amt, (int, float)) else 0.3
        rad = param(node, "--radius", default=1.5)
        rad = float(rad) if isinstance(rad, (int, float)) and rad > 0 else 1.5
        d = load(R.img)
        blur = np.stack([cv2.GaussianBlur(c, (0, 0), rad) for c in d])
        R.img = save_fits(np.clip(d + amt * (d - blur), 0, 1), R.next_img("sharpen"), R.img)
        R.notes.append(f"sharpen: amount {amt}")
        return "ran"
    # ── general image adjustments (owner 2026-11-29: "generalized image compositing nodes like combine
    # with % threshold, saturation HSV, sharpness, brightness"). They work on whatever the chain holds;
    # after a Stretch that is a 0..1 picture -- on linear data most of them do little you can see.
    if kind in ADJUST:
        if not R.need_img(kind):
            return "skipped"
        d = load(R.img)
        num = lambda *k, default: (lambda v: float(v) if isinstance(v, (int, float)) else default)(param(node, *k, default=default))
        if kind == "brightness":
            out = d + num("--amount", default=0.05)
        elif kind == "contrast":
            mid = float(np.median(d.mean(axis=0)))
            out = mid + (d - mid) * (1 + num("--amount", default=0.2))
        elif kind == "gamma":
            out = np.clip(d, 0, 1) ** (1 / max(0.05, num("--gamma", default=1.2)))
        elif kind == "levels":
            lo, hi = num("--black", default=0.02), num("--white", default=1.0)
            out = (d - lo) / max(1e-4, hi - lo)
        elif kind == "curves":
            s = num("--strength", default=0.3)
            x = np.clip(d, 0, 1)
            out = x + s * (x * x * (3 - 2 * x) - x)            # toward a smoothstep S-curve
        elif kind == "hsv":
            import cv2
            img = np.ascontiguousarray(np.moveaxis(np.clip(d, 0, 1), 0, -1)).astype(np.float32)
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
            hsv[..., 0] = (hsv[..., 0] + num("--hue", default=0.0)) % 360
            hsv[..., 1] = np.clip(hsv[..., 1] * num("--saturation", default=1.2), 0, 1)
            hsv[..., 2] = hsv[..., 2] * num("--value", default=1.0)
            out = np.moveaxis(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB), -1, 0)
        elif kind == "color_balance":
            g = np.array([num("--red", default=1.0), num("--green", default=1.0), num("--blue", default=1.0)],
                         np.float32)[:, None, None]
            out = d * g
        elif kind == "blur":
            import cv2
            r = max(0.3, num("--radius", default=2.0))
            out = np.stack([cv2.GaussianBlur(c, (0, 0), r) for c in d])
        elif kind == "chroma_smooth":
            import cv2
            r = max(0.5, num("--radius", default=3.0))
            lum = d.mean(axis=0, keepdims=True)
            out = lum + np.stack([cv2.GaussianBlur(c, (0, 0), r) for c in (d - lum)])   # colour smoothed, detail kept
        elif kind == "combine":
            other_id = str(param(node, "--with", default="") or "")
            src = R.outputs.get(other_id) or next((v for k, v in R.outputs.items() if k.split("@")[0] == other_id), None)
            if src is None:
                R.notes.append(f"{nid}: no earlier stage '{other_id}' in this chain to combine with -- skipped")
                return "skipped"
            b = load(src)
            if b.shape != d.shape:
                R.notes.append(f"{nid}: '{other_id}' has a different size -- skipped")
                return "skipped"
            mode = str(param(node, "--mode", default="normal") or "normal").lower()
            mix = {"screen": 1 - (1 - d) * (1 - b), "lighten": np.maximum(d, b), "darken": np.minimum(d, b),
                   "add": d + b, "multiply": d * b}.get(mode, b)
            w = np.clip(num("--opacity", default=50.0) / 100, 0, 1)
            thr = num("--threshold", default=0.0) / 100
            if thr > 0:                                        # only where the OTHER image is bright enough
                lb = b.mean(axis=0, keepdims=True)
                t = np.clip((lb - (thr - 0.05)) / 0.10, 0, 1)
                w = w * t * t * (3 - 2 * t)
            out = d + w * (mix - d)
            R.notes.append(f"{nid}: {mode} with {other_id}, {num('--opacity', default=50.0):.0f}%"
                           + (f", where it is above {thr * 100:.0f}%" if thr > 0 else ""))
        else:
            out = d
        R.img = save_fits(np.clip(out, 0, 1), R.next_img(kind), R.img)
        return "ran"
    if kind in ("ship", "output"):
        if not R.need_img("ship"):
            return "skipped"
        d = load(R.img)
        if not R.stretched:
            R.notes.append("ship: no stretch ran -- this is the LINEAR image, as the chain left it")
        R.final = R.pub / "final.jpg"
        to_jpeg(d, R.final)
        R.snaps[nid] = f"/data/pipeline_tests/{R.job.name}/final.jpg"
        if not R.stretched:
            to_jpeg(R.view_of(d), R.pub / "final_view.jpg")
            R.views[nid] = f"/data/pipeline_tests/{R.job.name}/final_view.jpg"
        return "ran"
    R.skipped.append(f"{node.get('title', nid)}")
    return "skipped"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True)
    ap.add_argument("--pipeline", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--chain", required=True)
    a = ap.parse_args()
    job = Path(a.job)
    job.mkdir(parents=True, exist_ok=True)
    allp = json.loads((ROOT / "data" / "user_pipelines.json").read_text(encoding="utf-8"))
    G = allp[a.pipeline]["graph"] if "graph" in allp[a.pipeline] else None
    byid = {n["id"]: n for n in (G or {}).get("nodes", [])}
    chain = [byid[i] for i in a.chain.split(",") if i in byid]
    R = Run(job, a.target)
    R.final = None
    NT.begin(f"{a.target}|{job.name}|node", [n["id"] for n in chain], job / "trace.json")
    st = next((n for n in chain if str(n.get("id", "")).split("@")[0] == "stretch"), None)
    if st is not None:                            # preview linear stages the way this chain will stretch them
        tv = param(st, "--target", default=0.25)
        if isinstance(tv, (int, float)) and 0.05 <= float(tv) <= 0.6:
            R.disp_target = float(tv)
    try:
        if not chain:
            raise RuntimeError("no stages to run")
        for i, node in enumerate(chain):
            R.say("running", node.get("title", node["id"]), node=node["id"], pct=round(100 * (i + 0.5) / len(chain)))
            _notes = len(R.notes)
            did = run_node(R, node)
            # NODE TRACE: the node's own code path has just been reached.  "noop" is a node
            # that only routes or passes the image through; it still stamps (as ran, with why).
            _status = "skipped" if did == "skipped" else "ran"
            _why = ("" if did == "ran" else
                    (R.notes[-1] if len(R.notes) > _notes else
                     "routing / pass-through" if did == "noop" else "not runnable on its own yet"))
            NT.stamp(node["id"], _status, _why)
            if R.img is not None:
                R.outputs[node["id"]] = R.img
            if node["id"] not in R.snaps:              # every node gets a picture of what it passes on
                R.snap(node["id"], "" if did == "ran" else
                       ("skipped: the image passes through unchanged" if did == "skipped" else ""))
            R.passed.append(node["id"])
        if R.final is None and R.img is not None:      # no Ship node: show where the chain ended
            R.final = R.pub / "final.jpg"
            last = load(R.img)
            to_jpeg(last, R.final)                    # exactly where the chain ended
            if not R.stretched:
                to_jpeg(R.view_of(last), R.pub / "final_view.jpg")
            R.notes.append("no Ship stage: the picture is where the chain ended" + ("" if R.stretched else " (linear: the switch shows it stretched)"))
        if R.final is None:
            raise RuntimeError("the chain produced no image (it needs a Stack)")
        NT.finish(R.final)
        img = f"/data/pipeline_tests/{job.name}/final.jpg"
        view = f"/data/pipeline_tests/{job.name}/final_view.jpg" if (R.pub / "final_view.jpg").exists() else None
        R.say("done", "done", image=img, image_view=view, pct=100, end=chain[-1]["id"])
    except Exception as e:                                # noqa: BLE001 -- the editor shows it
        R.say("error", error=str(e)[-400:])
    finally:
        shutil.rmtree(R.work, ignore_errors=True)
        (ROOT / "data" / "render_progress" / "test.json").unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
