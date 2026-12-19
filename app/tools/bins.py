"""The image bins under shipping_review/ (owner 2026-12-02: "Inside shipping_review put the image bin folders, so
we are generalized and don't have really specific folders"). One place names them; every tool imports from here.

    shipping_review/review/    freshly pipelined renders that need rating (the redo-review stage writes here)
    shipping_review/confirm/   confirmed: staged and ready for adding to the album (confirmed.json: sha256 each)
    shipping_review/deny/      denied: queued to be re-rendered (data/rerender_queue.json)
    shipping_review/archive/   finished review rounds, kept as they were
    photos/                    the album itself

A photo lives in exactly one bin: Confirm moves it review -> confirm, Deny moves it review -> deny.
Each bin keeps an _inventory.json (tools/render_inventory.py).

THE FLOW (owner 2026-12-13): "Condition new images go to the review, you confirm or deny them, confirm bucket gets
sent to album and deletes itself, deny gets redone to be rerated, repeat." And "I almost expect the images in the
review, to be the ones that will go to the real album, so signatures should be on there": place_in_review() puts a
render in review FINISHED for the album (crop + signature, pipelines.album_ready); Ship to album ships the Confirm
bin verbatim and empty_confirm() clears it.
"""
import datetime as dt
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHIPPING = ROOT / "shipping_review"
REVIEW = SHIPPING / "review"
CONFIRM = SHIPPING / "confirm"
DENY = SHIPPING / "deny"
ARCHIVE = SHIPPING / "archive"
ALBUM = ROOT / "photos"

SIDECARS = (".defects.json", ".album.json")        # travel with their photo between bins


def recycle(paths) -> None:
    """Windows Recycle Bin (recoverable), many files per PowerShell call."""
    ps = [str(Path(p)) for p in paths if Path(p).exists()]
    for i in range(0, len(ps), 60):
        lit = ",".join("'" + p.replace("'", "''") + "'" for p in ps[i:i + 60])
        subprocess.run(["powershell", "-NoProfile", "-Command",
                        "Add-Type -AssemblyName Microsoft.VisualBasic; foreach ($p in @(" + lit + ")) { "
                        "[Microsoft.VisualBasic.FileIO.FileSystem]::DeleteFile($p, 'OnlyErrorDialogs', 'SendToRecycleBin') }"],
                       check=True, capture_output=True, timeout=600)
    left = [p for p in ps if Path(p).exists()]
    if left:
        raise RuntimeError(f"could not recycle {len(left)} file(s), e.g. {left[0]}")


def place_in_review(tid: str, src) -> Path:
    """A new render takes its target's slot review/<id>.jpg finished for the album (pipelines.album_ready: the
    telescope-frame crop, then the signature when the photo is on data/signature_photos.json), so the photo rated is
    byte for byte the photo shipped. An unrated render already in the slot goes to review/_older/<id>_<stamp>.jpg with
    its sidecars (its labels and crosshairs belong to it, not to the new render); nothing is deleted."""
    import sys
    sys.path.insert(0, str(ROOT / "pipeline"))
    import pipelines as P
    inc = REVIEW / "_incoming"
    inc.mkdir(parents=True, exist_ok=True)
    tmp = inc / f"{tid}.jpg"
    P.album_ready(P.TARGETS[tid], Path(src), tmp)      # finished first: a failure leaves the slot as it was
    dst = REVIEW / f"{tid}.jpg"
    if dst.exists():
        old = REVIEW / "_older"
        old.mkdir(exist_ok=True)
        stamp = dt.datetime.fromtimestamp(dst.stat().st_mtime).strftime("%Y%m%d_%H%M%S")
        os.replace(dst, old / f"{tid}_{stamp}.jpg")
        for s in SIDECARS:
            if (REVIEW / f"{tid}{s}").exists():
                os.replace(REVIEW / f"{tid}{s}", old / f"{tid}_{stamp}{s}")
    os.replace(tmp, dst)
    os.replace(inc / f"{tid}.album.json", REVIEW / f"{tid}.album.json")
    return dst


def empty_confirm(shipped: dict) -> list:
    """Owner 2026-12-13: "when confirming to ship the confirm bucket, all the photos in there should be gone".
    shipped = {tid: album file it became} (or {tid: {"album": ..., "when": ...}}). Each shipped photo and its sidecars
    go to the Recycle Bin (the album holds the shipped copy) and its confirmed.json record moves from "photos" (waiting
    to ship) to "shipped" (history). A confirmed photo that did not ship stays in the bin."""
    import jsonfile
    conf = json.loads((CONFIRM / "confirmed.json").read_text(encoding="utf-8")).get("photos", {})
    tids = [t for t in shipped if t in conf]
    files = []
    for t in tids:
        files.append(CONFIRM / Path(conf[t].get("render", f"{t}.jpg")).name)
        files += [CONFIRM / f"{t}{s}" for s in SIDECARS]
    recycle(files)
    now = dt.datetime.now().isoformat(timespec="seconds")

    def mut(c):
        ph, sh = c.setdefault("photos", {}), c.setdefault("shipped", {})
        for t in tids:
            e = ph.pop(t, None)
            if e is None:
                continue
            v = shipped[t] if isinstance(shipped[t], dict) else {"album": shipped[t]}
            e.pop("render", None)
            sh[t] = dict(e, shipped=v.get("when") or now, album=v.get("album"))
    jsonfile.edit(CONFIRM / "confirmed.json", mut)
    return tids
# the renders the owner judged on 2026-12-01 (the fenceposts' calibration set; never overwritten)
JUDGED_1201 = ARCHIVE / "2026-12-01_review" / "_before_2026-12-01"
