"""The ASIP tag on every album photo (owner 2026-12-13: "For every image in our pipeline we should watermark the edge
with ASIP 2 or ASIP 3. Mind going through our album and doing that?" / "the ASIP watermark should be faint and not as
bright as the signature").

photos/ has one door, Ship, so the writing half (apply) is called by pipeline/ship_rebuilt.py when the owner presses
Ship; this command line only plans (read-only). A photo is tagged when:
  * it is one of our conditioned renders (photos/*_conditioned.jpg) with no ASIP tag in its pixels yet (has_tag), and
  * its version is known: a data/image_metadata.json record of 2.0.0, or no record and written in ASIP 2's window
    (2026-11-26 .. 2026-12-05, image_metadata.V2_FROM to the 7.87.63 publish) -> "ASIP 2"; a 1.0.0 record or older
    -> "ASIP 1" (owner 12-13). Anything newer that arrived untagged is HELD with the reason, never guessed.
Photos arriving through review are tagged when they are placed (pipelines.album_ready), so they skip here.

The tag goes on with signature.sign_lossless (owner installed jpeglib 2026-12-13): only the ~20 16x16 blocks under the
tag are re-encoded with the photo's own tables; every other block keeps its exact DCT coefficients, so the photo outside
the tag is bit-identical. No full re-save fallback: a photo that cannot be tagged losslessly is reported, not touched.
The file keeps its modification time, which publish reads as the render date. Each write is recorded in
data/asip_tags.json (sha before/after, the tag, how).

    python tools/asip_tag_album.py            # the plan: what Ship would tag, hold or skip
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "pipeline")]
import signature as S  # noqa: E402

PHOTOS = ROOT / "photos"
META = ROOT / "data" / "image_metadata.json"
LEDGER = ROOT / "data" / "asip_tags.json"
V2_FROM, V2_TO = dt.date(2026, 11, 26), dt.date(2026, 12, 5)
TAG_SCORE = 0.5           # has_tag cut, measured 12-13: 121 untagged album photos <= 0.19; 21 faint-tagged copies >= 0.82; bright 0.84-0.99
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()  # noqa: E731


def _landscape(img: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.rot90(img, k=-1)) if img.shape[0] > img.shape[1] else img


def tag_score(path: Path, tag: str = "ASIP 3") -> float:
    """How strongly the bottom-left tag strip's brightness follows the tag's letters (Pearson r over the strip): a
    tagged photo reads ~0.5-0.9, an untagged one ~0 (sky noise). The strip is where signature._layout puts the tag,
    on the landscape view, whether or not the photo is signed. 'ASIP 2' and 'ASIP 3' share four letters, so either
    string finds either tag."""
    im = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        return float("nan")
    L = _landscape(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0)
    H, W = L.shape
    lay = S._layout(W, H, [], tag)
    if not lay:
        return float("nan")
    x, y, a = lay[-1]
    a = a[: max(H - y, 0), : max(W - x, 0)]
    reg = L[y:y + a.shape[0], x:x + a.shape[1]]
    if reg.size < 50 or a.std() == 0:
        return float("nan")
    reg = reg - cv2.GaussianBlur(reg, (0, 0), max(2.0, a.shape[0] / 2))   # take out the sky's slope
    return float(np.corrcoef(reg.ravel(), a.ravel())[0, 1])


def has_tag(path: Path) -> bool:
    return tag_score(path) > TAG_SCORE


def _records() -> dict:
    try:
        recs = json.loads(META.read_text(encoding="utf-8"))["records"]
    except (OSError, ValueError, KeyError):
        return {}
    return {Path(r["album_file"]).name: r for r in recs if r.get("kind") == "asip_render" and r.get("album_file")}


def version_of(f: Path, recs: dict) -> tuple[str | None, str]:
    made = dt.date.fromtimestamp(f.stat().st_mtime)
    v = ((recs.get(f.name) or {}).get("processing") or {}).get("pipeline_version")
    if made > V2_TO:
        return None, f"written {made}, after ASIP 2's window, and untagged: version unknown, held"
    if v == "1.0.0" or (v is None and made < V2_FROM):
        # owner 2026-12-13 on NGC 188 / NGC 6791: "have ASIP 1 weird noise patterns so yeah" -> tagged ASIP 1
        return "ASIP 1", f"ASIP 1.0.0 render (written {made}, before the node graph)"
    if v == "2.0.0" or (v is None and V2_FROM <= made <= V2_TO):
        return "ASIP 2", f"ASIP 2.0.0 render (written {made})"
    return None, f"image_metadata says {v!r}: held"


def plan() -> list[dict]:
    recs, ledger = _records(), _ledger()
    rows = []
    for f in sorted(PHOTOS.glob("*_conditioned.jpg")):
        row = {"file": f.name}
        led = ledger.get(f.name)
        if led and led.get("sha_after") and led["sha_after"] == sha(f):
            row.update(state="tagged", tag=led.get("tag"), why="tagged by Ship (data/asip_tags.json)")
        elif has_tag(f):
            row.update(state="tagged", tag=None, why="carries an ASIP tag already (placed through review)")
        else:
            tag, why = version_of(f, recs)
            row.update(state="tag" if tag else "held", tag=tag, why=why)
        rows.append(row)
    return rows


def _ledger() -> dict:
    try:
        return json.loads(LEDGER.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def apply(log=print) -> dict:
    """Ship's half (pipeline/ship_rebuilt.py): tag every photo the plan says 'tag'. Never fatal; returns counts."""
    rows, ledger = plan(), _ledger()
    out = {"tagged": [], "held": [r for r in rows if r["state"] == "held"], "failed": []}
    for r in (r for r in rows if r["state"] == "tag"):
        f = PHOTOS / r["file"]
        part = f.with_name(f.name + ".tagpart")
        try:
            st, before = f.stat(), sha(f)
            res = S.sign_lossless(f, dst=part, tag=r["tag"], with_marks=False)
            if not res or not has_tag(part):
                raise RuntimeError("the tag did not land")
            a = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)
            b = cv2.imdecode(np.fromfile(str(part), np.uint8), cv2.IMREAD_COLOR)
            if a is None or b is None or a.shape != b.shape:
                raise RuntimeError("size changed")
            d = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2)
            h, w = d.shape
            bx = S.box(w, h, r["tag"]) or (0, 0, w, h)
            out_m = np.ones((h, w), bool)
            out_m[max(bx[1] - 18, 0):bx[3] + 18, max(bx[0] - 18, 0):bx[2] + 18] = False
            if int(d[out_m].max(initial=0)) != 0:
                raise RuntimeError("pixels moved outside the tag's blocks")
            os.replace(part, f)
            os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))     # publish reads the file time as the render date
            ledger[f.name] = {"tag": r["tag"], "opacity": S.TAG_OPACITY, "why": r["why"], "sha_before": before,
                              "sha_after": sha(f), "when": dt.datetime.now().isoformat(timespec="seconds"),
                              "how": f"signature.sign_lossless: {res['mcus']} of {res['of']} blocks re-encoded, rest bit-identical",
                              "px_changed_pct": round(100 * float((d > 0).mean()), 2), "max_change": int(d.max())}
            out["tagged"].append(f.name)
            log(f"  ASIP tag: {f.name} ({r['tag']})")
        except Exception as e:                                # noqa: BLE001
            part.unlink(missing_ok=True)
            out["failed"].append((f.name, f"{type(e).__name__}: {e}"))
            log(f"  ! ASIP tag not applied to {f.name}: {e}")
    if out["tagged"]:
        LEDGER.write_text(json.dumps(dict(sorted(ledger.items())), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    for r in out["held"]:
        log(f"  ASIP tag held: {r['file']} -- {r['why']}")
    return out


def main() -> int:
    rows = plan()
    for st in ("tag", "held", "tagged"):
        sel = [r for r in rows if r["state"] == st]
        print(f"{st}: {len(sel)}")
        for r in sel if st != "tag" else sel[:5]:
            print(f"  {r['file']}: {r['why']}")
        if st == "tag" and len(sel) > 5:
            print(f"  ... and {len(sel) - 5} more ({', '.join(sorted({r['tag'] for r in sel}))})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
