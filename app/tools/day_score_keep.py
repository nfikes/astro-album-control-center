#!/usr/bin/env python3
"""Keep a night's Day Score forecast, then measure it against the subs that came back (owner 2026-12-11).

    python tools/day_score_keep.py 2026-12-11 [--hours 40]

Owner: "ensure that the day score for today is being logged so that when I get the subs in for tonight, the hour by
hour score tracks really what my telescope sees so the calculation can be tuned."

The app's log (data/day_scores/<night>.json) kept only its last 48 snapshots. It posts about every 80 s, so that
was the last hour, and the forecast from before the first sub was gone by morning: the calibration had used 0 of 60
nights. src/serve.py now thins to one per 15 minutes, but only from the app's next start. Until then this copies
the night's snapshots into data/day_scores/archive/<night>.json every 5 minutes, one per 15-minute slot. Once the
night's subs have come back and tools/day_score_measure.py has written the night's `measured` block (the deposit's
data step does that now), it runs the calibration and exits 0 when the night was used. Exit 1 after --hours.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "day_scores"
SLOT_MIN = 15


def slot(s: dict):
    try:
        return int(datetime.fromisoformat(str(s.get("loggedAt")).replace("Z", "+00:00")).timestamp() // (SLOT_MIN * 60))
    except (TypeError, ValueError):
        return None


def read(p: Path) -> dict:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def keep(night: str) -> int:
    src, dst = D / f"{night}.json", D / "archive" / f"{night}.json"
    have = (read(dst).get("snapshots") or [])
    by_slot = {slot(s): s for s in have if slot(s) is not None}
    for s in read(src).get("snapshots") or []:
        k = slot(s)
        if k is not None and (k not in by_slot or str(s.get("loggedAt")) > str(by_slot[k].get("loggedAt"))):
            by_slot[k] = s
    snaps = [by_slot[k] for k in sorted(by_slot)]
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part")
    tmp.write_text(json.dumps({"night": night, "snapshots": snaps}, indent=1, ensure_ascii=False) + "\n",
                   encoding="utf-8", newline="\n")
    tmp.replace(dst)
    return len(snaps)


def main() -> int:
    a = sys.argv[1:]
    night = a[0]
    hours = float(a[a.index("--hours") + 1]) if "--hours" in a else 40.0
    t_end = time.time() + hours * 3600
    measured_try = 0.0
    while time.time() < t_end:
        n = keep(night)
        doc = read(D / f"{night}.json")
        m = doc.get("measured") or {}
        print(f"@@WL - {night}: {n} forecast snapshot(s) kept; measured hours {len(m.get('hours') or [])}", flush=True)
        if not m.get("hours") and time.time() - measured_try > 3600:
            measured_try = time.time()                 # the subs may be in without a deposit data step: try hourly
            subprocess.run([sys.executable, str(ROOT / "tools" / "day_score_measure.py"), night], cwd=ROOT,
                           capture_output=True, text=True, timeout=1800)
            m = (read(D / f"{night}.json").get("measured") or {})
        if m.get("hours"):
            r = subprocess.run([sys.executable, str(ROOT / "tools" / "day_score_calibrate.py")], cwd=ROOT,
                               capture_output=True, text=True, timeout=1800)
            cal = read(D / "calibration.json")
            used = [x for x in (cal.get("nights") or cal.get("used") or []) if night in json.dumps(x)]
            print(r.stdout.strip()[-600:], flush=True)
            ok = int(cal.get("nights_used") or 0) >= 1
            print(f"@@WL 100 {night} measured; calibration uses {cal.get('nights_used')} night(s)", flush=True)
            return 0 if ok else 1
        time.sleep(300)
    print(f"@@WL ERROR {night}: no measured subs within {hours:g} h", flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
