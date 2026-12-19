"""A night plan as a Seestar "shared plan": the link behind the QR code the Seestar app scans (app 3.4.1 and later).

ZWO's server keeps the plan, the code holds only its link. No account is needed. What is sent: the plan's name and each
target's name, coordinates, start (minutes after the evening's midnight), minutes and filter. No place, no date.
A shared plan can be read by anyone who has its link, and it cannot be deleted.

    share(name, targets) -> {"id", "link", "held", "wrong"}   targets: [{"name", "ra" deg, "dec" deg, "start" min, "minutes", "lp"}]
    read(link or id)     -> {"name", "targets"}      what the plan behind a QR code holds, as the Seestar gets it

share() reads its plan back from ZWO's server and compares every target with what it sent (owner 12-14: "from the QR can
you get exactly what the targets should be. So when the APP builds its own QR code, that it is correct."). From the
command line: python tools/seestar_share.py read <QR picture | link | id>

The plan's fields are those of a plan the owner shared from the Seestar app (2026-12-14), explained in
github.com/astronomyk/seestarpy/issues/5."""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
import uuid

API = os.environ.get("SEESTAR_SHARE_URL", "https://api.seestar.com")          # a pretend server in the tests
SUB_MS = 10_000                              # the Seestar's usual 10 s subs, as in the owner's own plans
LINK = "https://app.zwoastro.com/Seestar/plan?id="
HEADERS = {"X-Lang": "en", "x-service-platform": "seestar", "x-params": json.dumps({"platform": "web"}), "User-Agent": "generic-client"}


def targets_of(rows: list) -> list[dict]:
    """The targets as the Seestar app writes them. It drops what it cannot use without a word, so that is an error here."""
    out, first = [], int(time.time())
    for i, r in enumerate(sorted(rows, key=lambda r: r["start"])):
        name, ra, dec = str(r["name"]).strip()[:60], float(r["ra"]) % 360, float(r["dec"])
        start, minutes = int(r["start"]), int(r["minutes"])
        if not name or not -90 <= dec <= 90 or not 0 <= start < 2880 or not 0 < minutes <= 1440:
            raise ValueError(f"target {i + 1} cannot be sent: {name or 'no name'}")
        out.append({"target_id": first + i, "target_name": name, "alias_name": name, "target_ra_dec": [round(ra / 15, 6), round(dec, 5)],
                    "start_min": start, "duration_min": minutes, "lp_filter": bool(r.get("lp")), "camera_mode": "tele",
                    "camera": {"exp_ms": {"stack_l": SUB_MS}, "stack": {"capt_type": "stack"}}, "stack_total_sec": 0,
                    "wide_stack_total_sec": 0, "ai_generated": False})
    if not 0 < len(out) <= 60:
        raise ValueError("a plan needs 1 to 60 targets")
    return out


def body(name: str, rows: list) -> dict:
    t, now = targets_of(rows), int(time.time() * 1000)
    minutes = sum(x["duration_min"] for x in t)
    plan = {"id": uuid.uuid4().hex, "name": name, "createTime": now // 1000, "operationTime": now, "operation": "update",
            "recommendDurationMinute": 0, "extra": json.dumps({"wideIncrementId": 0}), "payload": json.dumps(t)}
    return {"payload": json.dumps(plan), "metadata": {"planName": name, "targetCount": len(t), "shootingDurationMinutes": minutes}}


def share(name: str, rows: list, timeout: float = 20) -> dict:
    b = body(str(name)[:60], rows)
    req = urllib.request.Request(API + "/v1/share/plan", json.dumps(b).encode(), method="POST", headers={"Content-Type": "application/json", **HEADERS})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            reply = json.loads(r.read(200_000))
    except (urllib.error.URLError, OSError, ValueError) as e:
        raise ConnectionError(f"ZWO's server did not answer ({getattr(e, 'reason', None) or e})") from e
    sid = str((reply.get("data") or {}).get("shareId") or "") if isinstance(reply, dict) else ""
    if not re.fullmatch(r"[A-Za-z0-9_-]{4,64}", sid):
        raise ConnectionError(f"ZWO's server did not take the plan ({str(reply.get('msg') if isinstance(reply, dict) else reply)[:80]})")
    sent = json.loads(json.loads(b["payload"])["payload"])
    try:
        held = read(sid, timeout)
        wrong = differences(sent, held["raw"])
    except (ConnectionError, ValueError) as e:
        held, wrong = {"targets": []}, [f"could not read the plan back: {e}"]
    return {"id": sid, "link": LINK + sid, "held": held["targets"], "wrong": wrong}


def read(link: str, timeout: float = 20) -> dict:
    """The plan behind a share link (or its id): its name and targets, read from ZWO's server."""
    m = re.search(r"(?:[?&]id=|^)([A-Za-z0-9_-]{4,64})$", str(link).strip())
    if not m:
        raise ValueError("not a Seestar plan link")
    try:
        with urllib.request.urlopen(urllib.request.Request(f"{API}/v1/share/plan/{m.group(1)}", headers=HEADERS), timeout=timeout) as r:
            reply = json.loads(r.read(2_000_000))
        plan = json.loads(reply["data"]["payload"])
        raw = json.loads(plan["payload"])
    except (urllib.error.URLError, OSError) as e:
        raise ConnectionError(f"ZWO's server did not answer ({getattr(e, 'reason', None) or e})") from e
    except (KeyError, TypeError, ValueError) as e:
        raise ValueError(f"ZWO's server holds no plan under {m.group(1)}") from e
    return {"name": plan.get("name"), "raw": raw, "targets": [
        {"name": t.get("target_name"), "ra": round(float(t["target_ra_dec"][0]) * 15, 4), "dec": round(float(t["target_ra_dec"][1]), 4),
         "start": t.get("start_min"), "minutes": t.get("duration_min"), "lp": bool(t.get("lp_filter"))} for t in raw]}


def differences(sent: list, held: list) -> list[str]:
    """Every way the plan ZWO holds differs from the plan sent, target by target, in plain words. Empty = identical."""
    out = [] if len(sent) == len(held) else [f"{len(held)} targets held, {len(sent)} sent"]
    keys = ("target_id", "target_name", "start_min", "duration_min", "lp_filter")
    for i, (a, b) in enumerate(zip(sent, held), 1):
        bad = [k for k in keys if a.get(k) != b.get(k)]
        if any(abs(float(x) - float(y)) > 1e-5 for x, y in zip(a["target_ra_dec"], b.get("target_ra_dec") or [1e9, 1e9])):
            bad.append("position")
        if bad:
            out.append(f"target {i} ({a['target_name']}): {', '.join(bad)} changed")
    return out


def _link_of(arg: str) -> str:
    """A QR picture's link, or the argument itself when it is a link or an id."""
    if os.path.isfile(arg):
        import cv2
        import numpy as np
        img = cv2.imdecode(np.fromfile(arg, np.uint8), cv2.IMREAD_COLOR)
        for scale in (1, 2, 0.5):
            text = cv2.QRCodeDetector().detectAndDecode(cv2.resize(img, None, fx=scale, fy=scale) if scale != 1 else img)[0]
            if text:
                return text
        raise SystemExit("no QR code found in the picture")
    return arg


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 3 or sys.argv[1] != "read":
        raise SystemExit("usage: python tools/seestar_share.py read <QR picture | link | id>")
    plan = read(_link_of(sys.argv[2]))
    t = plan["targets"]
    print(f"{plan['name']}: {len(t)} targets, {sum(x['minutes'] for x in t)} min")
    for i, x in enumerate(t, 1):
        print(f"{i:3}  {x['start'] // 60 % 24:02d}:{x['start'] % 60:02d}  {x['minutes']:4} min  {'LP   ' if x['lp'] else 'IRCUT'}  "
              f"RA {x['ra']:8.4f}  Dec {x['dec']:+8.4f}  {x['name']}")
