#!/usr/bin/env python3
"""Fake-star check: is every star in a render really in the data? (owner 2026-12-02: "we should ensure that no fake
stars are added, if we detect any, then that photo should be quarantined because that hints that something is
being invented").

For each star ASTAP detects in the render (-extract2: plate-solved, so each star has an RA/Dec), measure the
stacked master -- the linear data the render was made from -- at that same sky position: aperture flux above the
local sky, against the master's own noise. A render star with no signal there was made by the processing.

Not "is it in ASTAP's list for the master" (2026-12-02, IC 1712: ASTAP finds 509 stars in the linear master, fewer
than in either render, so a faint real star would read as fake; and a close pair measured as one blob in one image
and two in the other would read as new). The aperture measure has neither problem.

    python tools/fake_stars.py ic1712 [render.jpg]      # one photo (default: its render in the bins)
    python tools/fake_stars.py --bin review              # every photo in a bin; results in data/fake_stars.json

Needs astropy + numpy + ASTAP (pipeline Python, not the app's).
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "pipeline"), str(ROOT / "src")]
from bins import ARCHIVE, CONFIRM, DENY, REVIEW

OUT = ROOT / "data" / "fake_stars.json"
SNR_REAL = 3.5          # (kept for reference) a fixed bar: too strict for thin stacks, see NULL_PCT
NULL_PCT = 95           # a render star is real when the master reads higher there than this percentile of the SAME
                        # reading at random sky spots of that master (2026-12-02 NGC 300: 469 "fakes" at a fixed 3.5,
                        # yet they read median 3.0 against random sky 0.9 -- real faint stars in a thin stack)
SEARCH = 2              # master pixels (x2 on a 2x master): a wider search finds a noise peak under every popcorn dot
R_AP, R_IN, R_OUT = 3, 6, 10      # aperture / sky annulus radii, master pixels
EDGE = 25               # stars this close to either frame's edge are not judged (stacking edges, crop)


def _astap(img: Path, tmp: Path, extract: bool, ra_h: float, spd: float) -> Path:
    """Plate-solve (and extract stars from) a COPY in tmp, so ASTAP writes nothing beside the original."""
    import config
    src = tmp / img.name
    if not src.exists():
        shutil.copy2(img, src)
    args = [str(config.ASTAP), "-f", str(src), "-ra", f"{ra_h:.4f}", "-spd", f"{spd:.3f}", "-r", "10", "-fov", "0", "-sip"]   # SIP: the corners of a 1.3-degree frame drift without it
    if extract:
        args += ["-extract2", "3"]
    subprocess.run(args, capture_output=True, timeout=300)
    return src


def _hours(s: str) -> float:
    h, m, x = (float(v) for v in s.split(":"))
    return h + m / 60 + x / 3600


def _deg(s: str) -> float:
    sign = -1 if s.strip().startswith("-") else 1
    d, m, x = (abs(float(v)) for v in s.split(":"))
    return sign * (d + m / 60 + x / 3600)


def _wcs(path: Path):
    from astropy.io import fits
    from astropy.wcs import WCS
    hdr = fits.Header()                                  # ASTAP's -sip .wcs has CONTINUE cards astropy rejects
    for line in path.read_text(encoding="latin-1").splitlines():
        if line[:8].strip() in ("", "END", "CONTINUE", "COMMENT", "HISTORY"):
            continue
        try:
            c = fits.Card.fromstring(line.ljust(80)[:80]); c.verify("silentfix"); hdr.append(c)
        except Exception:                                # noqa: BLE001
            pass
    return WCS(hdr)


class Master:
    """One stacked master: its plate solve, luminance and pixel noise; aperture SNR at a sky position."""
    def __init__(self, path: Path, tmp: Path, ra_h: float, spd: float):
        import cv2
        from astropy.io import fits
        m = _astap(path, tmp, False, ra_h, spd)
        self.ok = m.with_suffix(".wcs").exists()
        if not self.ok:
            return
        self.w = _wcs(m.with_suffix(".wcs"))
        data = fits.getdata(path).astype(np.float32)
        self.lum = data.mean(0) if data.ndim == 3 else data      # rows as stored; astropy's WCS uses the same
        self.H, self.W = self.lum.shape
        self.noise = {}                                  # aperture-sum noise per scale, measured (see _noise)
        self.nulls = {}                                  # the reading at random sky spots, per scale (see null)

    def _noise(self, k: float) -> float:
        """The spread of aperture readings at random spots: the noise the test actually faces. Drizzled (2x)
        masters have clumped noise, so a per-pixel sigma * sqrt(N) under-rates it and passes popcorn as signal."""
        if k not in self.noise:
            rng = np.random.default_rng(0)
            R = int(round(R_OUT * k))
            ys, xs = np.mgrid[-R:R + 1, -R:R + 1]
            rr = np.hypot(xs, ys)
            ap, ann = rr <= R_AP * k, (rr >= R_IN * k) & (rr <= R)
            vals = []
            for _ in range(4000):
                y, x = int(rng.integers(R, self.H - R)), int(rng.integers(R, self.W - R))
                cut = self.lum[y - R:y + R + 1, x - R:x + R + 1]
                if np.isfinite(cut).all() and (cut == 0).mean() < 0.2:
                    vals.append(float((cut[ap] - np.median(cut[ann])).sum()))
            v = np.array(vals)
            self.noise[k] = 1.4826 * float(np.median(np.abs(v - np.median(v))))   # stars land in the tail; MAD ignores them
        return self.noise[k]

    def null(self, k: float) -> float:
        """NULL_PCT percentile of what empty sky reads here (search included), from the DIPS at random spots: noise
        dips as often as it peaks, stars only add light, so crowding cannot inflate it (2026-12-02 M 11: random spots
        landed on cluster stars 11% of the time and lifted a peak-based bar to 6.98; its 'fakes' read 5.2)."""
        if k not in self.nulls:
            rng = np.random.default_rng(1)
            v = []
            for _ in range(5000):
                x = self.snr_at(float(rng.uniform(0, self.W)), float(rng.uniform(0, self.H)), k, dip=True)
                if x is not None:
                    v.append(x)
                if len(v) >= 1500:
                    break
            self.nulls[k] = float(np.percentile(v, NULL_PCT)) if v else SNR_REAL
        return self.nulls[k]

    def snr(self, ra: float, dec: float, k: float):
        """Best aperture SNR within SEARCH*k px of a sky position (by the plate solve)."""
        px, py = self.w.all_world2pix([[ra, dec]], 0)[0]
        return self.snr_at(px, py, k)

    def snr_at(self, px: float, py: float, k: float, dip: bool = False):
        """Best aperture SNR within SEARCH*k px of a master pixel; None where it holds no data (outside, empty).
        dip=True: the deepest NEGATIVE reading there instead (sign flipped) -- pure noise, see null()."""
        ix, iy = int(round(px)), int(round(py))
        R, Rs = int(round(R_OUT * k)), int(round(SEARCH * k))
        if not (R + Rs <= ix < self.W - R - Rs and R + Rs <= iy < self.H - R - Rs):
            return None
        area = self.lum[iy - R - Rs:iy + R + Rs + 1, ix - R - Rs:ix + R + Rs + 1]
        if not np.isfinite(area).all() or (area == 0).mean() > 0.2:
            return None                                              # no subs cover it: not judged
        ys, xs = np.mgrid[-R:R + 1, -R:R + 1]
        rr = np.hypot(xs, ys)
        ap, ann = rr <= R_AP * k, (rr >= R_IN * k) & (rr <= R)
        best, worst = -1e9, 1e9
        for dy in range(-Rs, Rs + 1):
            for dx in range(-Rs, Rs + 1):
                if dx * dx + dy * dy > Rs * Rs:
                    continue
                cut = self.lum[iy + dy - R:iy + dy + R + 1, ix + dx - R:ix + dx + R + 1]
                f = float((cut[ap] - np.median(cut[ann])).sum())
                best, worst = max(best, f), min(worst, f)
        return (-worst if dip else best) / self._noise(k)


def check(tid: str, render: Path) -> dict:
    import pipelines
    t = pipelines.TARGETS[tid]
    ra_h, spd = _hours(t.ra), 90 + _deg(t.dec)
    paths = [p for p in (ROOT / "siril" / tid / "output" / f"{tid}_master.fits",
                         ROOT / "siril" / tid / "output" / f"{tid}_master_2x.fits") if p.exists()]
    if not paths:
        return {"error": "no master"}
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        r = _astap(render, tmp, True, ra_h, spd)
        rows = list(csv.DictReader(open(r.with_suffix(".csv"), encoding="utf-8"))) if r.with_suffix(".csv").exists() else []
        masters = [(Master(p, tmp, ra_h, spd), 2.0 if p.stem.endswith("_2x") else 1.0) for p in paths]
    masters = [(m, k) for m, k in masters if m.ok]
    if not rows or not masters:
        return {"error": "ASTAP could not solve the render or any master"}
    rw, rh = render_size(render)
    # A render made from this master sits on its pixel grid (shrunk from 2x): map render pixels straight onto it --
    # exact, where two independent plate solves drift apart at a frame's end (2026-12-02, M 2: 43-89 bright stars
    # "missing" in one end strip, all present 1 px from the same pixel). Used when the 50 brightest render stars
    # are all found that way; otherwise (the master has been re-stacked since) the plate solve.
    bright = sorted(rows, key=lambda x: -float(x["snr"]))[:50]
    def grid(m, k):
        if abs(m.W / k - rw) > 2 or abs(m.H / k - rh) > 2:
            return False
        got = [m.snr_at((float(x["x"]) - 1) * k, (float(x["y"]) - 1) * k, k) for x in bright]
        got = [g for g in got if g is not None]
        return len(got) >= 30 and np.mean([g >= 3 * SNR_REAL for g in got]) >= 0.9
    modes = [(m, k, grid(m, k)) for m, k in masters]
    stars, fake, unjudged = [], [], 0
    rows = [x for x in rows if x.get("ra[0..360]") not in (None, "") and x.get("dec[0..360]") not in (None, "")]
    for x in rows:
        rx, ry = float(x["x"]), float(x["y"])
        if min(rx, ry, rw - rx, rh - ry) < EDGE:
            continue
        got = [(m.snr_at((rx - 1) * k, (ry - 1) * k, k) if g else m.snr(float(x["ra[0..360]"]), float(x["dec[0..360]"]), k), m, k)
               for m, k, g in modes]
        got = [(v, m, k) for v, m, k in got if v is not None]
        if not got:
            unjudged += 1                                    # no master holds data there
            continue
        snr = max(v for v, _, _ in got)
        stars.append(snr)
        if not any(v > m.null(k) for v, m, k in got):        # real if ANY master reads it above its empty sky
            fake.append({"x": round(rx), "y": round(ry), "ra": float(x["ra[0..360]"]), "dec": float(x["dec[0..360]"]),
                         "render_snr": float(x["snr"]), "master_snr": round(snr, 1)})
    import hashlib
    return {"render": render.relative_to(ROOT).as_posix(), "sha256": hashlib.sha256(render.read_bytes()).hexdigest(),
            "masters": [p.name for p in paths],
            "mapping": ["pixel grid" if g else "plate solve" for _, _, g in modes], "checked": len(stars),
            "unjudged": unjudged, "fake": len(fake), "sky_bar": [round(m.null(k), 2) for m, k, _ in modes], "fake_stars": sorted(fake, key=lambda f: f["master_snr"])[:50],
            "median_master_snr": round(float(np.median(stars)), 1) if stars else None,
            "when": dt.datetime.now().isoformat(timespec="seconds")}


def render_size(p: Path):
    import cv2
    im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_2)
    return im.shape[1] * 2, im.shape[0] * 2


def _render_of(tid: str) -> Path | None:
    for d in (REVIEW, CONFIRM, DENY):
        if (d / f"{tid}.jpg").exists():
            return d / f"{tid}.jpg"
    return None


if __name__ == "__main__":
    args = sys.argv[1:]
    try:
        res = json.loads(OUT.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        res = {}
    if args and args[0] == "--bin":
        d = {"review": REVIEW, "confirm": CONFIRM, "deny": DENY}[args[1]]
        todo = [(p.stem, p) for p in sorted(d.glob("*.jpg"))]
    else:
        tid = args[0]
        todo = [(tid, Path(args[1]) if len(args) > 1 else _render_of(tid))]
    for tid, p in todo:
        try:
            r = check(tid, p.resolve())
        except Exception as e:                            # noqa: BLE001 -- one photo never stops the rest
            r = {"error": f"{type(e).__name__}: {e}"}
        res[tid] = r
        OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")      # saved as it goes
        print(f"{tid:10} {str(r.get('mapping', '')):30} checked {r.get('checked', '-'):>5}  fake {r.get('fake', '-'):>4}  "
              f"median master SNR {r.get('median_master_snr', '-')}  {r.get('error', '')}", flush=True)
    OUT.write_text(json.dumps(res, indent=1), encoding="utf-8")
