#!/usr/bin/env python3
"""Press a System Actions button in the running album app, and wait for it.

    python tools/press_button.py --list                     # the buttons, as the app shows them
    python tools/press_button.py "Deposit from Telescope"
    python tools/press_button.py "Categorize images"
    python tools/press_button.py --all                      # the drawer's Run All
    python tools/press_button.py --stages verify            # one stage from the overflow list

THIS IS HOW AN AGENT DRIVES A DEPOSIT
-------------------------------------
It makes exactly the request the drawer's buttons make — a POST to the app's
own /system-run route — and then watches the same status.json the drawer
polls. It never runs a pipeline step itself. That is the whole point: a night
that only succeeds because someone typed a command in a shell proves nothing
about the app, and the fix evaporates on the next machine. If a button fails,
the failure is the finding; fix the cause in code and press it again.

The APP must already be running (`Start Album.exe`, port 8765). This does not
start it, and it refuses to fall back to running deposit_stage.py directly —
that would be the shell route this exists to replace.

WHY BUTTON NAMES AND NOT STAGE KEYS
-----------------------------------
A button is not always one stage — "Categorize images" is inventory AND data,
"Publish to public site" is approve AND publish. The labels and their stage
lists are read out of app.js's SYS_WORKFLOW at run time, so pressing a button
here sends precisely what clicking it sends, and the two cannot drift.

Exit status: 0 every stage the button ran came back ok; 1 at least one did
not (its log tail is printed); 2 the app could not be reached, or a run was
already in progress.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP = "http://127.0.0.1:8765"
LOG_ROOT = ROOT / "data" / "deposit_logs"


def workflow() -> list[dict]:
    """The drawer's buttons, parsed out of app.js — the same list it renders."""
    src = (ROOT / "web" / "app.js").read_text(encoding="utf-8")
    m = re.search(r"const SYS_WORKFLOW = \[(.*?)\n\];", src, re.S)
    if not m:
        raise SystemExit("could not find SYS_WORKFLOW in app.js")
    rows = []
    for e in re.finditer(r'\{\s*key:\s*"([^"]+)",\s*label:\s*"([^"]+)",'
                         r'\s*stages:\s*\[([^\]]*)\]', m.group(1), re.S):
        rows.append({"key": e.group(1), "label": e.group(2),
                     "stages": re.findall(r'"([^"]+)"', e.group(3))})
    if not rows:
        raise SystemExit("SYS_WORKFLOW parsed to nothing")
    return rows


def get(path: str, timeout: float = 20):
    with urllib.request.urlopen(APP + path, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _token_header() -> dict:
    """The install's write token (src/serve.py 12-19): the public app refuses a write without it."""
    import pathlib
    try:
        t = (pathlib.Path(__file__).resolve().parents[1] / "data" / ".serve_token").read_text(encoding="utf-8").strip()
    except OSError:
        return {}
    return {"X-AACC-Token": t} if t else {}


def post(body: dict) -> dict:
    req = urllib.request.Request(
        APP + "/system-run", data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"} | _token_header())
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            return json.loads(e.read().decode("utf-8")) | {"_status": e.code}
        except Exception:
            return {"ok": False, "error": str(e), "_status": e.code}


def status(run: str) -> dict:
    p = LOG_ROOT / run / "status.json"
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def runner_exit(run: str, since: float) -> int | None:
    """The runner's own exit line, if THIS press's runner has finished."""
    p = LOG_ROOT / run / "_runner.log"
    try:
        if p.stat().st_mtime < since:
            return None
        m = re.search(r"^# exit (-?\d+)", p.read_text(encoding="utf-8",
                                                      errors="replace"), re.M)
        return int(m.group(1)) if m else None
    except OSError:
        return None


def tail(log: str, n: int = 15) -> list[str]:
    try:
        lines = (ROOT / log).read_text(encoding="utf-8",
                                       errors="replace").splitlines()
    except OSError:
        return []
    return [ln for ln in lines if ln.strip()][-n:]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("button", nargs="?", help="the button's label, as shown")
    ap.add_argument("--stages", nargs="+", help="stage keys instead of a button")
    ap.add_argument("--all", action="store_true",
                    help="Run All: every button except Publish, in order")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--since", default=None)
    ap.add_argument("--source", default=None, help="the folder the chooser would pass")
    ap.add_argument("--targets", nargs="+", default=None,
                    help="photo ids for the restack-targets stage (the app's POST targets: [...])")
    ap.add_argument("--timeout", type=float, default=12 * 3600)
    a = ap.parse_args()

    rows = workflow()
    if a.list:
        for r in rows:
            print(f"  {r['label']:28s} -> {' + '.join(r['stages'])}")
        try:
            extra = [s["key"] for s in get("/system-actions")["stages"]
                     if not any(s["key"] in r["stages"] for r in rows)]
            print(f"\n  individual stages: {', '.join(extra)}")
        except Exception as e:
            print(f"\n  (app not reachable for the stage list: {e})")
        return 0

    if a.all:
        # Mirrors SYS_RUN_ALL in app.js: every row but the last, Publish,
        # which force-pushes a public site and is never part of Run All.
        want = [s for r in rows if r["key"] != "publish" for s in r["stages"]]
        name = "Run all"
    elif a.stages:
        want, name = a.stages, " + ".join(a.stages)
    elif a.button:
        match = [r for r in rows if r["label"].lower() == a.button.lower()]
        if not match:
            raise SystemExit(f"no button {a.button!r}. Buttons: "
                             + ", ".join(repr(r["label"]) for r in rows))
        want, name = match[0]["stages"], match[0]["label"]
    else:
        ap.error("name a button, or pass --stages / --all / --list")

    # serve.py is single-threaded: while it answers a slow request (a render's POST) the ping can wait well past 20 s
    # (12-12 10:23: a queued Condition press read a busy app as "not running").  Three tries, 60 s each.
    for attempt in range(3):
        try:
            get("/system-actions", timeout=60)
            break
        except Exception as e:
            err = e
            time.sleep(5)
    else:
        e = err
        print(f"The album app is not running on {APP} ({e}).\n"
              f"Start `Start Album.exe` and press again. This tool does not "
              f"run stages itself.", file=sys.stderr)
        return 2

    # The run id is fixed HERE and sent, rather than left to the server's
    # clock, so a press at 23:58 that finishes after midnight is still read
    # from the log folder it was written to. It is the OBSERVING night (noon
    # to noon), so every press for one night shares one log folder.
    run = (datetime.now() - timedelta(hours=12)).date().isoformat()
    t0 = time.time()
    body = {"stages": want, "since": a.since, "run": run}
    if a.source:
        body["source"] = a.source
    if a.targets:
        body["targets"] = a.targets
    r = post(body)
    if not r.get("ok"):
        print(f"refused: {r.get('error')}", file=sys.stderr)
        return 2
    print(f"pressed '{name}' at {time.strftime('%H:%M:%S')} "
          f"-> {', '.join(want)} (run {run})", flush=True)

    last = None
    while True:
        s = status(run)
        mine = {k: s.get(k) or {} for k in want}
        done = all(v.get("finished") and v.get("started", 0) >= t0 - 5
                   for v in mine.values())
        now = [k for k, v in mine.items()
               if v.get("started", 0) >= t0 - 5 and not v.get("finished")]
        if now and now != last:
            print(f"  [{time.time() - t0:6.0f}s] running: {', '.join(now)}",
                  flush=True)
            last = now
        if done:
            break
        rc = runner_exit(run, t0)
        if rc is not None:
            # The runner ended but a stage never reported — it crashed
            # before writing status. Say so rather than wait forever.
            time.sleep(2)
            s = status(run)
            mine = {k: s.get(k) or {} for k in want}
            break
        if time.time() - t0 > a.timeout:
            print(f"  ! still running after {a.timeout / 3600:.1f} h — "
                  f"stopped WATCHING; the run itself continues", flush=True)
            return 1
        time.sleep(10)

    bad = 0
    for k in want:
        v = mine.get(k) or {}
        fresh = v.get("started", 0) >= t0 - 5
        ok = fresh and v.get("finished") and v.get("ok")
        rcs = [st.get("rc") for st in v.get("steps", [])] if fresh else []
        print(f"  {k:12s} {'ok' if ok else 'NOT OK':7s} rc={rcs}  "
              f"{v.get('seconds') if fresh else '-'}s", flush=True)
        if not ok:
            bad += 1
            for ln in tail(v.get("log") or f"data/deposit_logs/{run}/{k}.log"):
                print(f"      | {ln[:160]}")
    print(f"  total {time.time() - t0:.0f}s")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
