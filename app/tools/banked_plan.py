"""Banked night plans: the deposit knows what it should hold (owner 12-20: "add a new button called Bank Plan that after you
confirm a plan is good you bank it, then the system expects the next deposit to contain those new subs").

The planner's Bank plan button sends the plan's rows (the same rows the Seestar QR carries: name, RA/Dec, start on the
Seestar's 10-minute grid, minutes) to the app's server, which keeps them in data/banked_plans.json. The Deposit button's
ingest stage then runs `check`: every sub in the stash whose file time falls in a row's slot and whose folder carries the
row's name (or whose header points within 1.5 deg of the row) is counted for it, and the plan is marked deposited with
what came in and what did not. A plan banked again for the same night replaces the earlier one.

    python tools/banked_plan.py check [--file F] [--stash D]   # what the stash holds of each waiting plan
    python tools/banked_plan.py show                             # the plans and their state

Seestar file names carry local time (DATE-OBS is UTC), and the planner works in local time, so both sides compare as they
are. Prints names, counts and times only. The check never fails a deposit: a plan with nothing in the stash yet stays
waiting.

Owner 12-21: "otherwise I would have left the plan going, one target would be missing, the system would detect that
whatever that target was at that intended time was inside the obstruction pattern and things need fixing." Every row
that did not come in, came in short, or came in BLOCKED (sky_check on three of its subs: a dark structure from the
frame's edge, a lit one, or no stars) is a suspect: the profile there may sit too low. The planner shows each suspect's
path on the sky (it knows the site; this file never holds an altitude or an azimuth)."""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "data" / "banked_plans.json"
STASH = ROOT / "seestar_stash"
BEFORE, AFTER = timedelta(minutes=5), timedelta(minutes=15)   # a sub's file time is its exposure's end; the slew runs late
NEAR_DEG = 1.5                                                  # a sub this close to the row's target counts for it
SHORT = 0.4                                                     # under this share of the slot's time exposed: came in short
KEEP = 60                                                       # plans kept in the file
# sky_check thresholds, measured 12-21 on 36 subs with an obstruction verdict and 40 random stash subs
# (scratchpad blocked_probe.py): dark structure from the edge, branches 12-42 % against at most 4.05 % on the random set;
# lit structure, NGC 6823's lit foliage 25-28 % against 3.4 % for M 42's own glow; strong stars (detection > 20 sigma),
# 490-650 even behind 40 % branches, 7 on a clouded M 35 sub. Not yet anchored on a frame of a house: IC 2169 (12-20,
# pointed into the house) is the first; its subs come with the next deposit.
DARK_EDGE_PCT, LIT_PCT, STARLESS = 8.0, 15.0, 15
SAMPLE = 5                                                      # subs per row read for the sky check, evenly spread
NAME_T = re.compile(r"_(\d+(?:\.\d+)?)s_[A-Za-z]+_(\d{8}-\d{6})\.fits?$")


def norm(s: str) -> str:
    s = re.sub(r"(?i)(_sub|_mosaic|^mosaic_)", "", str(s))
    return re.sub(r"[^a-z0-9]", "", s.lower())


def load(f: Path = FILE) -> dict:
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"plans": []}


def save(j: dict, f: Path = FILE) -> None:
    j["_about"] = ("night plans banked from the planner (owner 12-20); the Deposit button's ingest checks the stash against "
                   "each waiting one (tools/banked_plan.py)")
    j["plans"] = j["plans"][-KEEP:]
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(j, indent=1), encoding="utf-8")
    tmp.replace(f)


def bank(name: str, day: str, rows: list, device: str = "", f: Path = FILE) -> dict:
    """One plan from the planner. day = the evening's date (YYYY-MM-DD); each row's start is minutes after that midnight."""
    d0 = datetime.strptime(day, "%Y-%m-%d")
    out = []
    for r in rows:
        s = d0 + timedelta(minutes=float(r["start"]))
        m = float(r["minutes"])
        if not (0 < m <= 24 * 60) or not str(r.get("name") or "").strip():
            raise ValueError(f"bad row: {r.get('name')!r}")
        out.append({"name": str(r["name"])[:80], "ra": float(r["ra"]), "dec": float(r["dec"]), "start": s.strftime("%Y-%m-%dT%H:%M"),
                    "end": (s + timedelta(minutes=m)).strftime("%Y-%m-%dT%H:%M"), "minutes": m, "lp": bool(r.get("lp"))})
    if not out:
        raise ValueError("the plan has no rows")
    j = load(f)
    for p in j["plans"]:
        if p.get("night") == day and p.get("status") == "waiting":
            p["status"] = "replaced"
    p = {"id": time.strftime("%Y%m%d-%H%M%S"), "name": str(name)[:80], "banked": time.strftime("%Y-%m-%dT%H:%M"), "night": day,
         "device": str(device)[:60], "rows": sorted(out, key=lambda r: r["start"]), "status": "waiting"}
    j["plans"].append(p)
    save(j, f)
    return p


def subs_between(stash: Path, a: datetime, b: datetime) -> list:
    """(path, folder, file time, exposure s) for every sub whose file time is in [a, b]."""
    days = {(a + timedelta(days=k)).strftime("%Y%m%d") for k in range((b - a).days + 2)}
    out = []
    for d in sorted(stash.glob("*_sub")):
        for p in d.iterdir():
            m = NAME_T.search(p.name)
            if not m or m.group(2)[:8] not in days:
                continue
            t = datetime.strptime(m.group(2), "%Y%m%d-%H%M%S")
            if a <= t <= b:
                out.append((p, d.name, t, float(m.group(1))))
    return out


def pointing(p: Path):
    try:
        from astropy.io import fits
        h = fits.getheader(p)
        return float(h["RA"]), float(h["DEC"])
    except Exception:                                    # noqa: BLE001 (a sub without a pointing is matched by name only)
        return None


def sep(a, b) -> float:
    r = math.radians
    c = math.sin(r(a[1])) * math.sin(r(b[1])) + math.cos(r(a[1])) * math.cos(r(b[1])) * math.cos(r(a[0] - b[0]))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def sky_check(p: Path) -> dict:
    """What one sub saw: {dark, edge, lit, stars, why}; why = "" when it saw sky. Reads the sub at 1/8 scale."""
    sys.path.insert(0, str(ROOT / "tools"))
    import cv2
    import numpy as np
    import raw_sky
    h, a = raw_sky.read(str(Path(p).absolute()))
    Y = raw_sky.binned(a).mean(-1)
    stars = int((raw_sky.detect(Y)[2] > 20).sum())
    d = a.astype(np.float32).reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2).mean((1, 3))
    d = cv2.medianBlur(cv2.resize(d, (d.shape[1] // 4, d.shape[0] // 4), interpolation=cv2.INTER_AREA), 3)
    hh, ww = d.shape
    y, x = np.mgrid[0:hh, 0:ww]
    x, y = x / ww - .5, y / hh - .5
    B = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1).reshape(-1, 6)
    v, keep = d.ravel().astype(np.float64), np.ones(d.size, bool)
    for _ in range(5):                                   # the smooth sky, as experiments/dome_obstruction/silhouette_scan
        c, *_ = np.linalg.lstsq(B[keep], v[keep], rcond=None)
        r = v - B @ c
        s = 1.4826 * np.median(np.abs(r[keep])) + 1e-6
        keep = np.abs(r) < 2.5 * s
    bg = (B @ c).reshape(hh, ww)
    cold = cv2.morphologyEx(((bg - d) > 2.5 * s).astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(cold, 8)
    big = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 40]
    edge = any(st[i, 0] == 0 or st[i, 1] == 0 or st[i, 0] + st[i, 2] >= ww or st[i, 1] + st[i, 3] >= hh for i in big)
    dark = 100 * float(cv2.dilate(np.isin(lab, big).astype(np.uint8), np.ones((9, 9), np.uint8)).mean())
    sky, mad = np.median(d), np.median(np.abs(d - np.median(d))) + 1e-6
    lit = 100 * float((cv2.blur(((d - sky) / mad > 6).astype(np.float32), (5, 5)) > 0.7).mean())
    why = ("a dark structure from the frame's edge" if dark >= DARK_EDGE_PCT and edge else
           "a lit structure" if lit >= LIT_PCT else "no stars (cloud, or a wall)" if stars < STARLESS else "")
    return {"dark": round(dark, 1), "edge": bool(edge), "lit": round(lit, 1), "stars": stars, "why": why}


def blocked(paths: list) -> tuple[str, float]:
    """(why, share): what SAMPLE evenly spread subs of the row saw -- the commonest reason among the blocked ones and the
    share of them that were blocked; ("", 0) when all saw sky or none could be read."""
    if not paths:
        return "", 0.0
    n = min(SAMPLE, len(paths))
    pick = sorted({paths[round(k * (len(paths) - 1) / max(1, n - 1))] for k in range(n)}, key=paths.index)
    whys = []
    for p in pick:
        try:
            whys.append(sky_check(p)["why"])
        except Exception:                                # noqa: BLE001 (an unreadable sub is no verdict)
            pass
    bad = [w for w in whys if w]
    return (max(set(bad), key=bad.count), len(bad) / len(whys)) if bad else ("", 0.0)


def match(plan: dict, stash: Path = STASH, look: bool = True) -> dict:
    rows = plan["rows"]
    win = [(datetime.fromisoformat(r["start"]) - BEFORE, datetime.fromisoformat(r["end"]) + AFTER) for r in rows]
    subs = subs_between(stash, min(w[0] for w in win), max(w[1] for w in win))
    got = [{"name": r["name"], "subs": 0, "exposure_s": 0.0, "planned_min": r["minutes"]} for r in rows]
    paths = [[] for _ in rows]
    for p, folder, t, exp in subs:
        here = [i for i, (a, b) in enumerate(win) if a <= t <= b]
        if not here:
            continue
        hit = next((i for i in here if norm(rows[i]["name"]) == norm(folder)), None)
        if hit is None:
            pt = pointing(p)
            if pt is not None:
                near = [(sep(pt, (rows[i]["ra"], rows[i]["dec"])), i) for i in here]
                d, i = min(near)
                hit = i if d <= NEAR_DEG else None
        if hit is not None:
            got[hit]["subs"] += 1
            got[hit]["exposure_s"] += exp
            paths[hit].append((t, p))
    for g in got:
        g["share"] = round(g["exposure_s"] / (60 * g["planned_min"]), 2) if g["planned_min"] else 0.0
        g["state"] = "missing" if not g["subs"] else ("short" if g["share"] < SHORT else "came")
    for g, r, ps in zip(got, rows, paths):
        why, share = blocked([p for _, p in sorted(ps)]) if look and ps else ("", 0.0)
        if why:
            g["blocked"], g["blocked_share"] = why, round(share, 2)
            if share > 0.5:
                g["state"] = "blocked"
        if g["state"] != "came" or why:                  # the planner draws this row's path for the owner to judge
            g["check"] = {"missing": "nothing came in for its slot", "short": "it came in short",
                          "blocked": f"its subs show {why}"}.get(g["state"], f"some of its subs show {why}")
            g.update({"start": r["start"], "end": r["end"], "ra": r["ra"], "dec": r["dec"]})
    came = [g for g in got if g["subs"]]
    missing = [g["name"] for g in got if not g["subs"]]
    short = [g["name"] for g in got if g["state"] == "short"]
    blocked_rows = [g["name"] for g in got if g["state"] == "blocked"]
    partly = [g["name"] for g in got if g["state"] == "came" and g.get("blocked")]
    h_got, h_plan = sum(g["exposure_s"] for g in got) / 3600, sum(g["planned_min"] for g in got) / 60
    summary = (f"{plan['name']}: {len(came)} of {len(got)} targets came in ({sum(g['subs'] for g in got)} subs, "
               f"{h_got:.1f} h exposed of {h_plan:.1f} h planned)"
               + (f"; missing: {', '.join(missing)}" if missing else "") + (f"; short: {', '.join(short)}" if short else "")
               + (f"; blocked: {', '.join(blocked_rows)}" if blocked_rows else "")
               + (f"; partly blocked: {', '.join(partly)}" if partly else "")
               + ("; check the obstruction profile where they were" if missing or short or blocked_rows or partly else ""))
    return {"checked": time.strftime("%Y-%m-%dT%H:%M"), "rows": got, "came": len(came), "of": len(got), "missing": missing,
            "short": short, "blocked": blocked_rows, "partly": partly, "summary": summary}


def check(f: Path = FILE, stash: Path = STASH) -> list:
    j = load(f)
    now, said = datetime.now(), []
    for p in j["plans"]:
        if p.get("status") not in ("waiting", "deposited"):
            continue
        end = max(datetime.fromisoformat(r["end"]) for r in p["rows"])
        if p["status"] == "deposited" and now - end > timedelta(days=3):
            continue                                     # settled: a later deposit of an old night is rare
        res = match(p, stash)
        if res["came"]:
            p["status"], p["result"] = "deposited", res
            said.append(res["summary"])
        elif end > now:
            said.append(f"{p['name']}: tonight's plan, its slots end {end:%H:%M}; nothing in the stash yet")
        else:
            p["result"] = res
            said.append(f"{p['name']}: still waiting, none of its {len(p['rows'])} targets is in the stash yet")
    save(j, f)
    return said


def status(f: Path = FILE) -> dict:
    """For the planner: the plan the next deposit is checked against, and the last one that came in."""
    j = load(f)
    w = [p for p in j["plans"] if p.get("status") == "waiting"]
    d = [p for p in j["plans"] if p.get("status") == "deposited"]
    brief = lambda p: p and {k: p.get(k) for k in ("id", "name", "banked", "night", "status")} | {     # noqa: E731
        "targets": len(p["rows"]), "summary": (p.get("result") or {}).get("summary", ""),
        "suspects": [{k: g.get(k) for k in ("name", "state", "check", "start", "end", "ra", "dec")}
                     for g in (p.get("result") or {}).get("rows", []) if g.get("check")]}
    return {"waiting": brief(w[-1]) if w else None, "last": brief(d[-1]) if d else None}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "show"))
    ap.add_argument("--file", type=Path, default=FILE)
    ap.add_argument("--stash", type=Path, default=STASH)
    a = ap.parse_args()
    if a.cmd == "show":
        for p in load(a.file)["plans"][-10:]:
            print(f"{p['id']} {p['status']:9s} {p['name']} ({len(p['rows'])} targets) {(p.get('result') or {}).get('summary', '')}")
        return 0
    if not a.file.exists():
        print("no banked plan: nothing to check")
        return 0
    try:
        for s in check(a.file, a.stash):
            print(f"@@WL - banked plan: {s}", flush=True)
            print(f"banked plan: {s}")
    except Exception as e:                               # noqa: BLE001 (informational: never fails the deposit)
        print(f"banked plan check skipped: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
