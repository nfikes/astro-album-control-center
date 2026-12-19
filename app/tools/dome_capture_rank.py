"""Which sky dome captures fared best: corner smear and dropped frames, per capture.

Owner 2026-12-17: "some sky dome shots are not rotating all weird even at high ALT so we just need to be smart with what
sky dome frames we choose, when the dome frames come in the morning, you can calculate which ones fared the best based
on edge smear and dropped frames." And: "Sky dome 16 capture today looks like a flat field frame."

    python tools/dome_capture_rank.py                       # the newest night that has dome captures
    python tools/dome_capture_rank.py --night 2026-12-17    # one night (the sub database's night key)
    python tools/dome_capture_rank.py --wait --since 2026-12-17 [--timeout-h 14]
        # wait for that night's dome captures to be deposited and measured (the count stops growing), then rank them

Reads the dome's own per-sub measurements (tools/raw_sky.py measure, run by the Deposit's dome stage): the field turn
during the exposure (`smear`, from the sub's own stars), the matched-star count and the zero point. Per capture (one
folder per plan item, "Sky dome N"):
  - corner arc: the field turn times the frame's corner radius, in binned px; a star is round below ~1.5 px
  - dropped: subs missing from the even cadence (gaps), plus subs the dome could not measure (no stars matched)
  - stars: matched stars against the night's median dome capture; a cloud-filled frame, which looks like a flat field,
    has almost none
  - usable: subs measured, round at the corners, of the subs the capture time could have held
Writes data/dome_capture_rank.json (indent 1). PRIVACY: no altitude, azimuth, airmass or site is read or stored; the
planner computes those itself.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import raw_sky as R  # noqa: E402

OUT = ROOT / "data" / "dome_capture_rank.json"
CORNER = math.hypot(R.W2 / 2, R.H2 / 2)       # binned px from the frame centre to a corner
ROUND_PX = 1.5                                # corner arc below which a star still reads as round
FLAT_STARS = 0.2                              # stars below this share of the night's median: cloud, or a flat-looking frame
DOME_WORD = "dome"


def progress(pct: float, text: str) -> None:
    print(f"@@WL {pct:.0f} {text}", flush=True)


def capture_of(path: str) -> str:
    """The plan item a sub belongs to: its folder, without the Seestar's _sub suffix."""
    name = Path(path).parent.name
    return name[:-4] if name.lower().endswith("_sub") else name


def utc(s: str) -> float | None:
    try:
        return datetime.fromisoformat(str(s).replace("Z", "")).timestamp()
    except ValueError:
        return None


def rows(night: str | None, since: str | None) -> list[tuple[str, int, str, dict]]:
    c = sqlite3.connect(R.DB, timeout=60)
    q = "select path, ok, night, rec from subs"
    out = []
    for path, ok, nt, b in c.execute(q):
        if DOME_WORD not in Path(path).parent.name.lower():
            continue
        if night and nt != night or since and nt < since:
            continue
        out.append((path, int(ok), nt, pickle.loads(b)))
    c.close()
    return out


def on_disk(folder: Path) -> int:
    try:
        return sum(1 for p in folder.iterdir() if p.suffix.lower() in (".fit", ".fits"))
    except OSError:
        return 0


def rank(night: str | None = None, since: str | None = None) -> dict:
    rs = rows(night, since)
    if not rs:
        return {"night": night, "captures": [], "why": "no dome capture in the sub database"}
    if not night:
        night = max(r[2] for r in rs)
        rs = [r for r in rs if r[2] == night]
    groups: dict[str, list] = {}
    for r in rs:
        groups.setdefault(capture_of(r[0]), []).append(r)
    stars_all = [g for g in (np.median([x[3].get("stars", 0) for x in v if x[1]] or [0]) for v in groups.values()) if g > 0]
    night_stars = float(np.median(stars_all)) if stars_all else 0.0
    caps = []
    for name, v in groups.items():
        folder = Path(v[0][0]).parent
        t = sorted(x for x in (utc(r[3].get("time")) for r in v) if x is not None)
        exp = float(np.median([r[3].get("exp") or 0 for r in v])) or 10.0
        cad = float(np.median(np.diff(t))) if len(t) > 2 else exp
        span = (t[-1] - t[0]) if len(t) > 1 else 0.0
        saved = max(on_disk(folder), len(v))
        expected = max(saved, int(round(span / cad)) + 1) if cad > 0 else saved
        ok = [r[3] for r in v if r[1]]
        whys: dict[str, int] = {}
        for r in v:
            if not r[1]:
                w = str(r[3].get("why") or "not measured")
                whys[w] = whys.get(w, 0) + 1
        arc = np.array([math.radians(float(o.get("smear") or 0.0)) * CORNER for o in ok]) if ok else np.zeros(0)
        stars = float(np.median([o.get("stars", 0) for o in ok])) if ok else 0.0
        zp = float(np.median([o["zp"] for o in ok if o.get("zp") is not None])) if ok else float("nan")
        round_n = int((arc <= ROUND_PX).sum())
        ra = float(np.median([o["ra0"] for o in ok])) if ok else None
        dec = float(np.median([o["dec0"] for o in ok])) if ok else None
        stars_ratio = stars / night_stars if night_stars else 0.0
        usable = round_n / expected if expected else 0.0
        why = []
        if not ok or stars_ratio < FLAT_STARS:
            why.append("almost no stars: cloud, or a frame that looks like a flat field")
        if ok and float(np.median(arc)) > ROUND_PX:
            why.append(f"corner smear {float(np.median(arc)):.1f} px (round below {ROUND_PX} px)")
        if expected and (expected - saved) / expected > 0.3:
            why.append(f"{expected - saved} of {expected} frames dropped")
        if saved and (saved - len(ok)) / saved > 0.3:
            why.append(f"{saved - len(ok)} of {saved} subs could not be measured")
        caps.append({
            "capture": name, "night": night, "ra": None if ra is None else round(ra, 4),
            "dec": None if dec is None else round(dec, 4),
            "start_utc": datetime.utcfromtimestamp(t[0]).strftime("%Y-%m-%d %H:%M:%S") if t else None,
            "minutes": round(span / 60, 1), "exp_s": exp, "cadence_s": round(cad, 1),
            "saved": saved, "expected": expected, "dropped": expected - saved,
            "measured": len(ok), "not_measured": dict(sorted(whys.items(), key=lambda kv: -kv[1])),
            "corner_arc_px": None if not len(arc) else round(float(np.median(arc)), 2),
            "corner_arc_p90_px": None if not len(arc) else round(float(np.percentile(arc, 90)), 2),
            "round": round_n, "stars": stars, "stars_ratio": round(stars_ratio, 2),
            "zp": None if not math.isfinite(zp) else round(zp, 3),
            "usable": round(usable, 3), "verdict": "; ".join(why) or "good",
        })
    caps.sort(key=lambda c: (-c["usable"], c["capture"]))
    for i, cp in enumerate(caps, 1):
        cp["rank"] = i
    res = {"made": time.strftime("%Y-%m-%d %H:%M"), "night": night, "night_median_stars": night_stars,
           "round_px": ROUND_PX, "captures": caps,
           "usable_subs": int(sum(c["round"] for c in caps)), "possible_subs": int(sum(c["expected"] for c in caps))}
    return res


def wait(since: str, timeout_h: float, settle_min: float = 20.0) -> bool:
    """Until the night's dome captures are in the database and their count has held for settle_min minutes."""
    end = time.time() + timeout_h * 3600
    last, held_since = -1, None
    while time.time() < end:
        n = len(rows(None, since))
        if n and n == last:
            if held_since and time.time() - held_since >= settle_min * 60:
                return True
        else:
            held_since = time.time()
        last = n
        progress(5, f"waiting for the dome captures to be deposited and measured ({n} subs so far)")
        time.sleep(300)
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--night")
    ap.add_argument("--since", help="with --wait: the first night key to wait for")
    ap.add_argument("--wait", action="store_true")
    ap.add_argument("--timeout-h", type=float, default=14.0)
    a = ap.parse_args()
    if a.wait:
        if not a.since:
            ap.error("--wait needs --since")
        if not wait(a.since, a.timeout_h):
            print("no dome captures arrived before the timeout")
            return 1
    res = rank(a.night, a.since if a.wait else None)
    OUT.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    caps = res["captures"]
    if not caps:
        print(res.get("why"))
        return 1
    print(f"night {res['night']}: {len(caps)} dome captures, {res['usable_subs']} of {res['possible_subs']} possible subs "
          f"usable (measured and round at the corners)")
    for c in caps:
        print(f"{c['rank']:>2}. {c['capture']:<16} usable {100 * c['usable']:3.0f} %  saved {c['saved']}/{c['expected']}  "
              f"measured {c['measured']}  corner arc {c['corner_arc_px'] if c['corner_arc_px'] is not None else '-'} px  "
              f"stars x{c['stars_ratio']:.2f}  -- {c['verdict']}")
    progress(100, "dome captures ranked")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
