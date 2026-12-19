"""The image sensors' readings at EVERY node of a target's pipeline (owner 2026-12-06: "write some code that
automatically shows the image sensor values at each node in a pipeline").

Reads the stage pictures tools/stage_previews.py made (data/stage_previews/<id>/index.json, pipeline order), keeps
the ones on the full frame (close-ups, masks and "took" maps are skipped), and runs tools/image_sensors.sense() on
each -- the same sensors the album uses, nothing re-invented. Default columns are the colour sensors; the change
column shows what each node did to the subject's chroma, so the node that drops colour stands out.

Plus one diagnostic the sensors do not have yet: arms_chroma = OKLab chroma (x100) of the starless picture between
the 60th and 85th brightness percentile -- the faint outer subject (a galaxy's arms) that sense()'s top-15% subject
never sees. Brightness ranks survive any monotone tone curve, so the zone is the same pixels at every node.

    python tools/node_sensors.py m31                      # colour columns
    python tools/node_sensors.py m31 --all                # every sensor
    python tools/node_sensors.py m31 --extra plain=IMG    # an extra picture as the first row (e.g. a linear stretch)
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import image_sensors as S  # noqa: E402

COLOUR = ["subject_mean_chroma", "colour_dynamics", "subject_hue_deg", "colour_dull_island"]
# star-layer side branches: shown, but the change column compares the MAIN chain only
STAR_LAYERS = {"stars", "stars_handback", "star_dr", "starcolour", "carpet"}


def load(p: Path) -> np.ndarray:
    if p.suffix.lower() in (".fits", ".fit"):          # a display-range (already stretched) FITS, shown as is
        from astropy.io import fits
        d = np.nan_to_num(np.asarray(fits.getdata(str(p)), np.float32))
        d = np.moveaxis(d, 0, -1) if d.ndim == 3 and d.shape[0] == 3 else np.repeat(d[..., None], 3, 2)
        return (np.clip(d[..., ::-1], 0, 1) * 255 + 0.5).astype(np.uint8)
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def starless_lab(bgr):
    rgb = np.clip(bgr[..., ::-1].astype(np.float32) / 255, 0, 1)
    k = max(3, int(round(min(rgb.shape[:2]) / 250)) | 1)
    sl = cv2.medianBlur((rgb * 255).astype(np.uint8), k).astype(np.float32) / 255
    sl = cv2.GaussianBlur(sl, (0, 0), 2)
    return sl, S._oklab(sl.reshape(-1, 3)).reshape(sl.shape)


def zones(bgr):
    """disk / arms masks from one picture's smooth light above its sky (fractions of the bright end)."""
    _, lab = starless_lab(bgr)
    L = cv2.GaussianBlur(lab[..., 0], (0, 0), 4)
    sky = np.percentile(L, 20)
    f = (L - sky) / max(np.percentile(L, 99.8) - sky, 1e-6)
    return {"disk": (f > 0.18) & (f <= 0.55), "arms": (f > 0.04) & (f <= 0.18)}


def zone_colour(bgr, Z):
    sl, lab = starless_lab(bgr)
    C = np.hypot(lab[..., 1], lab[..., 2]) * 100
    sat = (sl.max(2) - sl.min(2)) / np.maximum(sl.max(2), 1e-3)       # brightness-free saturation
    out = {}
    for n, m in Z.items():
        out[f"{n}_C"] = float(np.median(C[m]))
        out[f"{n}_S"] = float(np.median(sat[m]))
    return out


def main() -> int:
    tid = sys.argv[1]
    d = ROOT / "data" / "stage_previews" / tid
    idx = json.loads((d / "index.json").read_text(encoding="utf-8"))
    rows = []
    a = sys.argv
    extras = [a[i + 1].split("=", 1) for i, x in enumerate(a) if x == "--extra"]
    for name, p in extras:
        rows.append((name, load(Path(p))))
    shape = None
    for st in idx["stages"]:
        f = st.get("file") or ""
        if not f.endswith(".jpg") or st["key"].startswith("took_"):
            continue
        im = load(d / f)
        if im is None:
            continue
        rows.append((st["key"], im))
    # the full frame is the shape most stage pictures share; anything else is a close-up or a diagram
    shapes = [im.shape[:2] for _, im in rows]
    shape = max(set(shapes), key=shapes.count)
    names = {n for n, _ in extras}
    zkey = a[a.index("--zones") + 1] if "--zones" in a else "final"
    zim = dict(rows).get(zkey)
    Z = zones(zim)
    gz = cv2.cvtColor(zim, cv2.COLOR_BGR2GRAY).astype(np.float32).ravel()
    cols = None
    prev = None
    for key, im in rows:
        if im.shape[:2] != shape:
            if key not in names:
                continue
            im = cv2.resize(im, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
        if key in names:     # an outside picture (FITS rows can be flipped): keep the orientation that matches
            fl = cv2.flip(im, 0)
            cc = [np.corrcoef(gz, cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32).ravel())[0, 1] for x in (im, fl)]
            im = fl if cc[1] > cc[0] else im
        s = S.sense(im)
        s.update(zone_colour(im, Z))
        if cols is None:
            cols = ["disk_C", "arms_C", "disk_S", "arms_S"] + (
                [k for k, v in s.items() if isinstance(v, (int, float)) and not k.endswith(("_C", "_S"))]
                if "--all" in a else COLOUR)
            print(f"zones from '{zkey}': disk {int(Z['disk'].sum())} px, arms {int(Z['arms'].sum())} px; "
                  "C = OKLab chroma x100, S = (max-min)/max (brightness-free)")
            print(f"{'node':16}" + "".join(f"{c[:11]:>12}" for c in cols) + f"{'arms_S chg':>11}")
        star = key in STAR_LAYERS
        ch = f"{(s['arms_S'] / prev['arms_S'] - 1) * 100:+10.0f}%" if prev and prev['arms_S'] > 1e-3 and not star else ""
        print(f"{key + (' *' if star else ''):16}" + "".join(f"{s.get(c, float('nan')):12.3f}" for c in cols) + ch)
        if not star and key not in names:
            prev = s
    return 0


if __name__ == "__main__":
    sys.exit(main())
