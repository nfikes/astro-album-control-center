#!/usr/bin/env python3
"""Calibrated defect sensors: tag every finished render with the defects the image sensors suspect, and
QUARANTINE it until the owner confirms or denies each one (owner 2026-12-02: "calibrated image sensors that
can auto detect these defects, with an image quarantined for defects I can confirm or deny it which would
further calibrate the sensor. Defect images get their classification tagged on them as a JSON").

    python tools/defect_scan.py [folder]        # default: the review folder; writes <id>.defects.json beside each jpg

CALIBRATION. Each defect class (data/glossary.json keys) that has a sensor reading the defect itself gets a
FENCEPOST between the owner's examples: flagged = photos he flagged for it (data/owner_review_2026-12-01.json,
measured on the very renders he judged: the confirm bin and the archived 12-01 renders, tools/bins.py)
plus every render he CONFIRMED the defect on in the app; clean = his CONFIRMED photos plus every render he
DENIED it on. Each app verdict (data/defect_verdicts.json) carries the render's sensor readings, so every
verdict moves the fencepost. A class with fewer than 2 flagged examples is not auto-detected.

TAGS. {"defect", "by": "sensor" | "owner 12-01" | "owner", "status": "suspected" | "recheck" | "confirmed" |
"denied", sensor, value, fencepost, direction}. "recheck": the owner flagged it on the 12-01 render, nobody has
said yet whether the new render still has it. A render is QUARANTINED while any tag is suspected, recheck or
confirmed. A verdict is kept across re-scans of the same render (by sha256); a new render starts over.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import sys
from pathlib import Path

# cv2 / numpy are imported inside the scanning functions only: the app records verdicts through verdict(),
# and the app's own Python (Start Album.exe) has no OpenCV ("No module named cv2", owner 12-02).

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "pipeline"), str(ROOT / "src")]
REVIEW = ROOT / "data" / "owner_review_2026-12-01.json"
VERDICTS = ROOT / "data" / "defect_verdicts.json"
CALIB = ROOT / "data" / "defect_calibration.json"          # sensors of the renders the owner judged (cache)
from bins import CONFIRM, DENY, JUDGED_1201, REVIEW as REVIEW_BIN   # NOT REVIEW: that name is the 12-01 review file
FOLDER = REVIEW_BIN                                  # the review bin (tools/bins.py)
# the sensor that reads each defect ITSELF (12-01 shuffle test; quilt / stars back / dim had only indirect ones)
# colour_error -> colour_imbalance (owner 2026-12-03); it was read by the NOISE sensor -- removed: its own two sensors
# (image_sensors colour_truth / colour_dynamics) tag it below
SENSOR = {"popcorn": "colour_noise_mottle", "noise": "noise_1_2px",
          "cloud_banding": "nebula_detail", "edge_streak": "sky_gradient"}
MIN_AGREE = 0.85        # a sensor auto-detects only when it agrees with the owner's examples this well
# Fake stars (tools/fake_stars.py): owner 12-02 "Ignore small detections, it is when we have massive amounts of fake
# stars that we need to do something." Quarantine only when this many stars AND this share of all of them have no
# signal in the stacked data (single hits are ASTAP calling a nebula knot a star).
FAKE_MIN, FAKE_SHARE = 200, 0.08     # 12-02: confirmed photos read <= 4%; NGC 281 12-01 (the popcorn reference) 10%
ALIAS = {"colour": "colour_imbalance", "colour_error": "colour_imbalance", "too_bright": "dim", "clouds": "haze", "side_anomaly": "corner_glow", "green_halo": "quilt",
         "stars_back": "star_imbalance", "stars_over": "star_imbalance", "black_line": "quilt",
         "blown_core": "core_blowout", "crop": None, "line_question": None, "unspecified": None}


def _load(p: Path, default):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _read(p: Path):
    import cv2
    import numpy as np
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def judged() -> dict:
    """Sensor readings of the renders the owner judged on 12-01, cached by file hash."""
    from image_sensors import sense
    rev = _load(REVIEW, {}).get("photos", {})
    cache = _load(CALIB, {})
    for tid, v in rev.items():
        p = (CONFIRM / f"{tid}.jpg") if v["verdict"] == "confirmed" else JUDGED_1201 / f"{tid}.jpg"
        if not p.exists():
            continue
        h = _sha(p)
        if cache.get(tid, {}).get("sha256") != h:
            cache[tid] = {"sha256": h, "sensors": sense(_read(p))}
    CALIB.write_text(json.dumps(cache, indent=1), encoding="utf-8")
    return cache


def fenceposts(cache: dict) -> dict:
    """Each direct sensor's fencepost between the owner's flagged and clean examples. From the banked training set
    (data/defect_training.json, tools/defect_training.py: every rating, 12-01 and the app) when there is one; else
    the 12-01 review plus the verdict log."""
    import numpy as np
    train = _load(ROOT / "data" / "defect_training.json", {}).get("rows")
    out = {}
    for cls, s in SENSOR.items():
        if train:
            f = [r["sensors"].get(s) for r in train.values() if cls in r["flagged"]]
            c = [r["sensors"].get(s) for r in train.values() if cls in r["clean"]]
        else:
            rev = _load(REVIEW, {}).get("photos", {})
            ver = _load(VERDICTS, [])
            keys = {cls} | {k for k, a in ALIAS.items() if a == cls}
            f = [cache[t]["sensors"].get(s) for t, v in rev.items() if keys & set(v.get("defects", [])) and t in cache]
            c = [cache[t]["sensors"].get(s) for t, v in rev.items() if v["verdict"] == "confirmed" and t in cache]
            f += [x["sensors"].get(s) for x in ver if x["defect"] == cls and x["verdict"] == "confirmed"]
            c += [x["sensors"].get(s) for x in ver if x["defect"] == cls and x["verdict"] == "denied"]
        f = np.array([x for x in f if x is not None and np.isfinite(x)], float)
        c = np.array([x for x in c if x is not None and np.isfinite(x)], float)
        if len(f) < 2 or len(c) < 3:
            continue
        g = float((f[:, None] > c[None, :]).mean())
        hi = g >= 0.5
        post = (np.percentile(c, 90) + np.median(f)) / 2 if hi else (np.percentile(c, 10) + np.median(f)) / 2
        out[cls] = {"sensor": s, "fencepost": round(float(post), 4), "direction": "higher" if hi else "lower",
                    "agreement": round(max(g, 1 - g), 2), "flagged": int(len(f)), "clean": int(len(c))}
        if max(g, 1 - g) < MIN_AGREE:                        # too loose to auto-detect
            out[cls]["off"] = True
    # owner 12-13 ("My annotations on images should train the image sensors so they can see these defects too"):
    # tools/defect_training.py learns a detector per class from every rating and crosshair, judged held out; a live one
    # (>= 85% held out on >= 5 flagged renders of >= 3 photos) replaces the fixed sensor above for its class
    for cls, det in (_load(ROOT / "data" / "defect_training.json", {}).get("detectors") or {}).items():
        if det.get("live") and det.get("sensor"):
            out[cls] = {"sensor": det["sensor"], "fencepost": det["fencepost"], "direction": det["direction"],
                        "agreement": det["heldout"], "flagged": det["flagged"], "clean": det["clean"], "learned": True}
    return {k: v for k, v in out.items() if not v.get("off")} | {"_loose": {k: v for k, v in out.items() if v.get("off")}}


# owner 2026-12-13: "When an image seems unrecoverable (aka count how many denies) then there is a possibility of
# overprocessing." A photo denied this many times (each denied render: deny/<id>.jpg and its dated copies in
# deny/_older/) gets overprocessed SUSPECTED, for the owner to confirm or deny like any sensor's suggestion.
DENY_SUSPECT = 3


def deny_count(tid: str) -> int:
    """How many renders of this photo the owner has denied."""
    old = DENY / "_older"
    pat = re.compile(re.escape(tid) + r"_(\d{8}_\d{6})\.")
    stamps = {m.group(1) for f in (old.iterdir() if old.exists() else []) if (m := pat.match(f.name))}
    return len(stamps) + int((DENY / f"{tid}.jpg").exists())


def scan(folder: Path = FOLDER) -> dict:
    import numpy as np
    from image_sensors import sense
    posts = fenceposts(judged())
    rev = _load(REVIEW, {}).get("photos", {})
    now = dt.datetime.now().isoformat(timespec="seconds")
    n_q = 0
    for p in sorted(folder.glob("*.jpg")):
        tid = p.stem
        side = p.with_suffix(".defects.json")
        h = _sha(p)
        old = _load(side, {})
        kept = {t["defect"]: t for t in old.get("tags", []) if old.get("sha256") == h and t["status"] in ("confirmed", "denied")}
        img = _read(p)
        sn = sense(img)
        try:
            import local_sensors as _LS
            sn.update(_LS.sense(img))                       # halos / edges / corners (owner 12-13)
        except Exception:                                   # noqa: BLE001 -- a local sensor never stops the scan
            pass
        tags = []
        for cls, fp in posts.items():
            if cls.startswith("_"):
                continue
            v = sn.get(fp["sensor"])
            if v is None or not np.isfinite(v):
                continue
            if (v > fp["fencepost"]) if fp["direction"] == "higher" else (v < fp["fencepost"]):
                tags.append({"defect": cls, "by": "sensor", "status": "suspected", "sensor": fp["sensor"],
                             "value": round(float(v), 4), "fencepost": fp["fencepost"], "direction": fp["direction"]})
        # COLOR IMBALANCE (owner 2026-12-03): colour truth (hue outside its object kind's emission window) and colour
        # dynamics (outside the family's band in data/colour_fenceposts.json)
        try:
            import pipelines as _P
            from image_sensors import colour_truth
            _t = _P.TARGETS.get(tid)
            fam = _t.preset if _t is not None else None
            tr = colour_truth(sn, _P._catalogue_type(_t) if _t is not None else None, fam)
            sn["colour_truth_off"] = tr
            cfp = _load(ROOT / "data" / "colour_fenceposts.json", {}).get(fam or "", {})
            dy = sn.get("colour_dynamics", float("nan"))
            if cfp and np.isfinite(dy):
                sn["colour_dynamics_off"] = float(max(cfp["low"] - dy, dy - cfp["high"], 0.0))
            if np.isfinite(tr) and tr > 0:
                tags.append({"defect": "colour_imbalance", "by": "sensor", "status": "suspected", "sensor": "colour_truth_off",
                             "value": round(tr, 1), "fencepost": 0.0, "direction": "higher",
                             "note": f"subject hue {sn['subject_hue_deg']:.0f} deg is {tr:.0f} deg outside what it emits"})
            elif sn.get("colour_dynamics_off", 0) > 0:
                tags.append({"defect": "colour_imbalance", "by": "sensor", "status": "suspected",
                             "sensor": "colour_dynamics", "value": round(dy, 2), "fencepost": [cfp["low"], cfp["high"]],
                             "direction": "band", "note": "too monochromatic" if dy < cfp["low"] else "too dynamic"})
        except Exception:                                   # noqa: BLE001 -- a colour sensor never stops the scan
            pass
        fs = _load(ROOT / "data" / "fake_stars.json", {}).get(tid) or {}
        if fs.get("sha256") == h and fs.get("fake", 0) >= FAKE_MIN and fs["fake"] >= FAKE_SHARE * max(fs.get("checked", 1), 1):
            tags = [t for t in tags if t["defect"] != "popcorn"]  # the direct evidence replaces the mottle guess
            tags.append({"defect": "popcorn", "by": "sensor", "status": "suspected", "sensor": "fake_stars",
                         "value": fs["fake"], "fencepost": FAKE_MIN, "direction": "higher",
                         "note": f"{fs['fake']} of {fs['checked']} stars have no signal in the stacked data"})
        nd = deny_count(tid)
        sn["deny_count"] = nd
        if nd >= DENY_SUSPECT and not any(t["defect"] == "overprocessed" for t in tags):
            tags.append({"defect": "overprocessed", "by": "sensor", "status": "suspected", "sensor": "deny_count",
                         "value": nd, "fencepost": DENY_SUSPECT, "direction": "higher",
                         "note": f"denied {nd} times: a photo no fix recovers may be overprocessed"})
        seen = {t["defect"] for t in tags}
        for d in rev.get(tid, {}).get("defects", []):
            cls = ALIAS.get(d, d)
            if cls and cls not in seen and rev[tid]["verdict"] != "confirmed":
                tags.append({"defect": cls, "by": "owner 12-01", "status": "recheck"})
                seen.add(cls)
        for t in tags:                                       # the owner's word on this very render stands
            if t["defect"] in kept:
                t.update(status=kept[t["defect"]]["status"], when=kept[t["defect"]].get("when"))
        tags += [t for d, t in kept.items() if d not in seen]
        d = {"id": tid, "render": p.name, "sha256": h, "scanned": now, "sensors": sn, "tags": tags}
        if old.get("sha256") == h and old.get("decision"):
            d["decision"] = old["decision"]                  # the owner's Confirm / Deny on this very render stands
        d["status"] = _status(d)
        n_q += d["status"] == "quarantined"
        side.write_text(json.dumps(d, indent=1), encoding="utf-8")
    print(f"{n_q} quarantined; fenceposts: " + ", ".join(f"{k} {v['sensor']} {v['direction']} {v['fencepost']}"
                                                          for k, v in posts.items() if not k.startswith("_")))
    return posts


SIDED = {"star_imbalance": ("too much", "too little")}    # owner 12-04: "choose the binary, too much or too little per image"


def _record(folder: Path, tid: str):
    """The photo's label record, made on the spot for a render that arrived without one (owner 2026-12-04: "not saved:
    ValueError: no such render or verdict" -- the redo-review button writes renders but no .defects.json)."""
    side = Path(folder) / f"{tid}.defects.json"
    d = _load(side, None)
    if d is None:
        jpg = Path(folder) / f"{tid}.jpg"
        if not jpg.exists():
            return None
        d = {"id": tid, "render": jpg.name, "sha256": _sha(jpg), "tags": [], "status": "clear",
             "made": dt.datetime.now().isoformat(timespec="seconds"), "note": "record made at rating"}
        side.write_text(json.dumps(d, indent=1), encoding="utf-8")
    return d


def verdict(folder: Path, tid: str, defect: str, what: str, way: str | None = None) -> dict:
    """The owner's confirm / deny (or an added defect, confirmed) on one render; recorded for calibration."""
    if what in ("pin", "unpin"):                     # a crosshair (the app sends it through this same endpoint)
        return pin(folder, tid, what, way)
    if what in ("edge", "unedge"):                   # a drawn edge (owner 12-13), same endpoint
        return edge(folder, tid, what, way)
    folder = Path(folder).resolve()
    side = folder / f"{tid}.defects.json"
    d = _record(folder, tid)
    if d is None or what not in ("confirmed", "denied"):
        raise ValueError("no such render or verdict")
    now = dt.datetime.now().isoformat(timespec="seconds")
    t = next((x for x in d["tags"] if x["defect"] == defect), None)
    if t is None:
        t = {"defect": defect, "by": "owner"}
        d["tags"].append(t)
    t.update(status=what, when=now)
    if defect in SIDED:                              # a two-way defect carries its direction ("Most ... too much")
        if way in SIDED[defect]:
            t["side"] = way
        elif what == "confirmed" and t.get("side") not in SIDED[defect]:
            t["side"] = SIDED[defect][0]
    d["status"] = _status(d)
    side.write_text(json.dumps(d, indent=1), encoding="utf-8")
    ver = _load(VERDICTS, [])
    ver.append({"when": now, "id": tid, "render": f"{folder.relative_to(ROOT).as_posix()}/{d['render']}",
                "sha256": d["sha256"], "defect": defect, "verdict": what, "sensors": d.get("sensors", {})})
    VERDICTS.write_text(json.dumps(ver, indent=1), encoding="utf-8")
    _retrain()
    return d


OPEN = ("suspected", "recheck", "confirmed")


def _status(d: dict) -> str:
    """confirmed / denied once the owner decided the photo; otherwise quarantined while any label is open."""
    if d.get("decision"):
        return d["decision"]["what"]
    return "quarantined" if any(x["status"] in OPEN for x in d["tags"]) else "clear"


def _retrain() -> None:
    """Owner 2026-12-13: "My annotations on images should train the image sensors so they can see these defects too."
    Every rating, label and crosshair asks for a retrain (tools/defect_training.py --queued: one trainer at a time,
    re-run while newer ratings arrive), beside the app and windowless; a failure never blocks the rating."""
    try:
        (ROOT / "data" / "defect_training.request").write_text(dt.datetime.now().isoformat(), encoding="utf-8")
        _spawn([str(ROOT / "tools" / "defect_training.py"), "--queued"], "defect_training.log")
    except Exception:                            # noqa: BLE001
        pass


def _spawn(args: list, logname: str) -> None:
    import shutil
    import subprocess
    py = sys.executable
    if getattr(sys, "frozen", False):            # Start Album.exe: sys.executable is the EXE, find a real Python
        py = None
        for cand in (shutil.which("py"), shutil.which("python")):
            if cand:
                a = [cand, "-3"] if cand.lower().endswith("py.exe") else [cand]
                r = subprocess.run(a + ["-c", "import sys;print(sys.executable)"], capture_output=True, text=True, timeout=15)
                if r.returncode == 0 and r.stdout.strip():
                    py = r.stdout.strip()
                    break
    if not py:
        return
    log = open(ROOT / "data" / logname, "a", encoding="utf-8")
    subprocess.Popen([py] + args, cwd=ROOT, stdout=log, stderr=log, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))


def _tune_advice(tid: str) -> None:
    """Owner 2026-12-13: a Deny makes the photo's fine-tune advice at once (tools/tune_advice.py: the nodes its labels
    point to and the values other photos were fixed with), so "Open in pipeline to fine-tune" has it -- "That would make
    the system closed loop without AI." Runs beside the app, windowless; a failure never blocks the Deny."""
    import shutil
    import subprocess
    try:
        py = sys.executable
        if getattr(sys, "frozen", False):        # Start Album.exe: sys.executable is the EXE, find a real Python
            py = None
            for cand in (shutil.which("py"), shutil.which("python")):
                if cand:
                    args = [cand, "-3"] if cand.lower().endswith("py.exe") else [cand]
                    r = subprocess.run(args + ["-c", "import sys;print(sys.executable)"], capture_output=True, text=True, timeout=15)
                    if r.returncode == 0 and r.stdout.strip():
                        py = r.stdout.strip()
                        break
        if not py:
            return
        log = open(ROOT / "data" / "tune_advice.log", "a", encoding="utf-8")
        subprocess.Popen([py, str(ROOT / "tools" / "tune_advice.py"), tid], cwd=ROOT, stdout=log, stderr=log,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except Exception:                            # noqa: BLE001 -- advice is a help, the verdict is what matters
        pass


def render_verdict(folder: Path, tid: str, what: str) -> dict:
    """The owner's call on the whole photo (owner 12-02). confirmed: the render MOVES from the review bin to the confirm
    bin (staged for the album; an unshipped photo already there goes to confirm/_older/; sha256 in confirmed.json) and the labels still
    waiting on it are recorded as NOT there. denied: those labels are recorded as real, the render MOVES to the deny
    bin and goes on the re-render queue. Every label's verdict is logged with the sensors (calibration)."""
    import shutil
    import jsonfile
    folder = Path(folder).resolve()
    d = _record(folder, tid)
    if d is None or what not in ("confirmed", "denied"):
        raise ValueError("no such render or verdict")
    to = CONFIRM if what == "confirmed" else DENY
    if folder == to.resolve():                       # the photo IS the one in that bin: nothing to replace it with
        raise ValueError(f"{tid} is already in {to.name}")
    for t in [t for t in d["tags"] if t["status"] in ("suspected", "recheck")]:
        verdict(folder, tid, t["defect"], "denied" if what == "confirmed" else "confirmed")
    d = _load(folder / f"{tid}.defects.json", None)
    now = dt.datetime.now().isoformat(timespec="seconds")
    d["decision"] = {"what": what, "when": now}
    d["status"] = _status(d)
    (folder / f"{tid}.defects.json").write_text(json.dumps(d, indent=1), encoding="utf-8")
    to.mkdir(parents=True, exist_ok=True)
    replaced = None
    if (to / d["render"]).exists():
        # A re-render of a photo judged before: the older copy and its labels go to <bin>/_older/ with a date stamp,
        # nothing is lost, the new verdict files. DENY: owner 12-03 "not saved ... already in the deny folder". CONFIRM:
        # owner 12-14 "NGC 7293 has value error as it is already in confirm" -- he rated the newer render, so it is the
        # one that ships (this used to refuse until Ship had emptied the bin, which would have shipped the old one)
        old = to / "_older"
        old.mkdir(parents=True, exist_ok=True)
        stamp = dt.datetime.fromtimestamp((to / d["render"]).stat().st_mtime).strftime("%Y%m%d_%H%M%S")
        dst = old / f"{tid}_{stamp}{Path(d['render']).suffix}"
        shutil.move(str(to / d["render"]), str(dst))
        replaced = dst.name
        for sc in (".defects.json", ".album.json"):
            if (to / f"{tid}{sc}").exists():
                shutil.move(str(to / f"{tid}{sc}"), str(old / f"{tid}_{stamp}{sc}"))
    shutil.move(str(folder / d["render"]), str(to / d["render"]))
    shutil.move(str(folder / f"{tid}.defects.json"), str(to / f"{tid}.defects.json"))
    if (folder / f"{tid}.album.json").exists():      # the finished photo's record (crop, signature) goes with it
        shutil.move(str(folder / f"{tid}.album.json"), str(to / f"{tid}.album.json"))
    if what == "confirmed" and (DENY / d["render"]).exists():
        # owner 2026-12-13: "deny gets redone to be rerated" -- confirming the redo closes the loop: the denied copy
        # goes to deny/_older (kept, with its labels and crosshairs) and the photo comes off the re-render queue
        old = DENY / "_older"
        old.mkdir(parents=True, exist_ok=True)
        stamp = dt.datetime.fromtimestamp((DENY / d["render"]).stat().st_mtime).strftime("%Y%m%d_%H%M%S")
        shutil.move(str(DENY / d["render"]), str(old / f"{tid}_{stamp}{Path(d['render']).suffix}"))
        for sc in (".defects.json", ".album.json"):
            if (DENY / f"{tid}{sc}").exists():
                shutil.move(str(DENY / f"{tid}{sc}"), str(old / f"{tid}_{stamp}{sc}"))

        def _unqueue(q):
            q.setdefault("targets", {}).pop(tid, None)
        jsonfile.edit(ROOT / "data" / "rerender_queue.json", _unqueue)
    if what == "confirmed":
        rec = {"render": (to / d["render"]).relative_to(ROOT).as_posix(), "sha256": _sha(to / d["render"]),
               "confirmed": now[:10], "reviewed_in": folder.relative_to(ROOT).as_posix()}
        if replaced:
            rec["replaced"] = f"_older/{replaced}"

        def _file(c):
            c["photos"][tid] = rec
        jsonfile.edit(CONFIRM / "confirmed.json", _file)
    else:
        why = "owner " + now[:10] + ": " + (", ".join(t["defect"] for t in d["tags"] if t["status"] == "confirmed") or "denied")
        if d.get("pins"):                            # the crosshairs ride in deny/<id>.defects.json
            why += f"; {len(d['pins'])} crosshair(s): " + "; ".join(f"#{q['n']} {q.get('note') or '(no note)'}" for q in d["pins"])
        jsonfile.edit(ROOT / "data" / "rerender_queue.json", lambda q: q.setdefault("targets", {}).__setitem__(tid, why))
        _tune_advice(tid)
    import render_inventory                          # the bins this changed keep their inventories current
    render_inventory.refresh("review", "confirm", "deny")
    _retrain()
    return d


def pin(folder: Path, tid: str, what: str, p) -> dict:
    """Owner 2026-12-13: "add crosshairs just like the anomaly pinpointer, this type of targeted defect ships with the
    defect JSON that goes with the deny image." d["pins"] = [{n, x, y, note, w, h, sha256, when}]: x / y in the render's
    own pixels, the pinpointer's convention (0-based, (0, 0) = the centre of the top-left pixel, y down), with the
    render's size and sha256 so a crosshair left on an older render is known for one. pin = add or edit; unpin = remove."""
    folder = Path(folder).resolve()
    d = _record(folder, tid)
    if d is None or not isinstance(p, dict) or d.get("decision"):
        raise ValueError("no such render, no crosshair, or the photo is already decided")
    n = int(p["n"])
    pins = [q for q in d.get("pins", []) if q.get("n") != n]
    if what == "pin":
        pins.append({"n": n, "x": round(float(p["x"]), 1), "y": round(float(p["y"]), 1),
                     "note": str(p.get("note") or "")[:500], "w": int(p.get("w") or 0), "h": int(p.get("h") or 0),
                     "sha256": d.get("sha256"), "when": dt.datetime.now().isoformat(timespec="seconds")})
    d["pins"] = sorted(pins, key=lambda q: q["n"])
    d["status"] = _status(d)
    (folder / f"{tid}.defects.json").write_text(json.dumps(d, indent=1), encoding="utf-8")
    _retrain()
    return d


def edge(folder: Path, tid: str, what: str, p) -> dict:
    """Owner 2026-12-13: "Set up a system that allows me to draw edges over the images where I see the shape then you
    use a color probe to map the shape as a 3 d topology and you'll see the shape." d["edges"] = [{n, pts, note, w, h,
    sha256, when}]: pts = the stroke in the render's own pixels (the crosshair convention: 0-based, (0, 0) = the centre
    of the top-left pixel, y down). Allowed in To rate and in Deny (a denied photo is where a shape gets pointed out);
    p["bin"] picks the folder. tools/shape_probe.py maps the colour round each stroke as 3-D relief."""
    folder = {"deny": DENY, "rate": REVIEW_BIN}.get(str((p or {}).get("bin") or ""), Path(folder)).resolve()
    d = _record(folder, tid)
    if d is None or not isinstance(p, dict):
        raise ValueError("no such render or no edge")
    n = int(p["n"])
    edges = [q for q in d.get("edges", []) if q.get("n") != n]
    if what == "edge":
        pts = [[round(float(x), 1), round(float(y), 1)] for x, y in (p.get("pts") or [])][:400]
        if len(pts) < 2:
            raise ValueError("an edge needs at least two points")
        edges.append({"n": n, "pts": pts, "note": str(p.get("note") or "")[:500], "w": int(p.get("w") or 0),
                      "h": int(p.get("h") or 0), "sha256": d.get("sha256"),
                      "when": dt.datetime.now().isoformat(timespec="seconds")})
    d["edges"] = sorted(edges, key=lambda q: q["n"])
    (folder / f"{tid}.defects.json").write_text(json.dumps(d, indent=1), encoding="utf-8")
    _retrain()
    return d


# ── The Image inspector's bins (owner 12-02) ──────────────────────────────────────────────────────────────────────
# Sections: REVIEW RENDERS (freshly pipelined finishers that need rating) and ALBUM RENDERS (photos/). Precheck bins:
# CONFIRM (staged, ready for adding to the album) and DENY (queued for a re-render; open in Pipelines to fine-tune).
# Each is a folder under shipping_review/ (tools/bins.py) with its own _inventory.json.


def _url(p: Path) -> str:
    from urllib.parse import quote
    return "/" + quote(p.relative_to(ROOT).as_posix())


def listing(bin_: str) -> dict:
    """The photos in one bin: rate | confirm | deny | album -- read from the bins' inventories."""
    import importlib
    import render_inventory as RI
    importlib.reload(RI)
    home = {"rate": (REVIEW_BIN, "review"), "confirm": (CONFIRM, "confirm"), "deny": (DENY, "deny")}
    out = []
    if bin_ in home:
        where, key = home[bin_]
        # owner 2026-12-13: ASIP 3 renders moved into To rate "the app should automatically compare them" -- the
        # album photo it would replace, found the same way the Confirm inventory finds it
        alb = RI.album_index() if bin_ == "rate" else None
        for tid, e in RI.get(key)["photos"].items():
            d = _load(where / f"{tid}.defects.json", {})
            r = {"id": tid, "name": tid, "url": _url(where / e["file"]), "status": d.get("status", "unscanned"),
                 "tags": d.get("tags", []), "decision": d.get("decision"), "pins": d.get("pins", []),
                 "edges": d.get("edges", [])}
            if bin_ == "confirm":
                r.update(hours=e.get("hours"), album_hours=e.get("album_hours"), subs=e.get("subs"), album_subs=e.get("album_subs"))
                r.update(status="confirmed", tags=[t for t in r["tags"] if t["status"] == "confirmed"], kind=e["kind"],
                         before=_url(ROOT / "photos" / e["replaces"]) if e.get("replaces") else None)
            if bin_ == "rate":
                rep = alb[0].get(tid) or alb[1].get(RI._squash(tid))
                r.update(kind="override" if rep else "new", before=_url(ROOT / "photos" / rep) if rep else None)
            if bin_ == "deny":
                r.update(queued=e.get("queued"))
            out.append(r)
    elif bin_ == "album":
        # owner 2026-12-13 (renders browser): "this one should be NGC7000 before and after" -- an album photo is shown
        # against its own before, the raw member of its pair (photos/<name>_raw.jpg), when the album has one
        for stem, e in RI.get("album")["photos"].items():
            raw = ROOT / "photos" / e["file"].replace("_conditioned.jpg", "_raw.jpg")
            out.append({"id": stem, "name": stem.replace("_conditioned", "").replace("_", " · "),
                        "url": _url(ROOT / "photos" / e["file"]), "status": "album", "tags": [], "decision": None,
                        "before": _url(raw) if raw.exists() and raw.name != e["file"] else None})
    else:
        raise ValueError("unknown bin")
    return {"bin": bin_, "renders": out}


if __name__ == "__main__":
    scan(Path(sys.argv[1]) if len(sys.argv) > 1 else FOLDER)
