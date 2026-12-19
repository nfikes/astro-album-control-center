#!/usr/bin/env python3
"""Choose a target's reference frame by measurement: most exposure covering it, named objects kept out.

    python tools/choose_pin.py ngc6604 --exclude 274.700,-13.817 --include 274.5125,-12.243
    python tools/choose_pin.py ngc6604 --exclude 274.700,-13.817 --write

WHY THIS EXISTS
---------------
The pin decides the picture twice over. It sets the framing, which decides
what is in it (NGC 6604 was re-seeded twice on 2026-09-11 to keep M 16's
glare out of the corner). And on an alt-az mount it sets the ROTATION every
other sub is measured against, which decides how many subs cover the frame
evenly enough to stack (tools/footprint.py, Target.min_coverage). A pin taken
from the wrong part of a night can leave most of that night unusable.

Both were judged by hand. This scores every candidate on the newest night:

  score     seconds of exposure, across every sub in the target's folders,
            that cover >= --min-coverage of the candidate's frame (predicted
            from headers; validated to 1-2 points of coverage)
  exclude   each --exclude RA,Dec must fall OUTSIDE the pipeline's crop by
            --margin px, checked on the candidate's own PLATE SOLVE (header
            pointing is ~0.37 deg off, too coarse for this)
  include   each --include RA,Dec must fall inside by --margin px

and prints the best that satisfies the constraints. --write pins it, keeping
the previous pin as a .bak file, with the measurement written into the pin
file. Choosing the pin is editorial; this only removes the guessing.
"""
from __future__ import annotations

import argparse
import datetime as dt
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "pipeline"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))   # config, solve_missing
STASH = ROOT / "seestar_stash"
OWNER_MARK = "# OWNER PIN"            # a reference_frame.txt line: the owner chose this framing by hand
CROP = (100, 2060, 100, 3740)       # x0, x1, y0, y1 of the pipeline's crop, sub pixels
STAMP = re.compile(r"_(\d{8})-(\d{6})\.fits?$")


def night_of(name: str) -> str | None:
    m = STAMP.search(name)
    if not m:
        return None
    t = dt.datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S")
    return (t - dt.timedelta(hours=12)).date().isoformat()


def _pix(r: dict, ra: float, dec: float) -> tuple[float, float]:
    import numpy as np
    ra0, dec0 = map(math.radians, r["crval"])
    a, d = math.radians(ra), math.radians(dec)
    cosc = (math.sin(dec0) * math.sin(d)
            + math.cos(dec0) * math.cos(d) * math.cos(a - ra0))
    xi = math.degrees(math.cos(d) * math.sin(a - ra0) / cosc)
    eta = math.degrees((math.cos(dec0) * math.sin(d)
                        - math.sin(dec0) * math.cos(d) * math.cos(a - ra0)) / cosc)
    dx, dy = np.linalg.solve(np.array(r["cd"]), [xi, eta])
    return r["crpix"][0] + dx, r["crpix"][1] + dy


def _margin(x: float, y: float) -> float:
    """> 0 inside the crop by that many px; < 0 outside by that many."""
    x0, x1, y0, y1 = CROP
    inside = min(x - x0, x1 - x, y - y0, y1 - y)
    if inside >= 0:
        return inside
    return -math.hypot(max(x0 - x, 0, x - x1), max(y0 - y, 0, y - y1))


def _radec(s: str) -> tuple[float, float]:
    ra, dec = s.split(",")
    return float(ra), float(dec)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("target")
    ap.add_argument("--night", help="observing night to take candidates from "
                                    "(default: the newest in the folders)")
    ap.add_argument("--exclude", action="append", default=[], metavar="RA,DEC")
    ap.add_argument("--include", action="append", default=[], metavar="RA,DEC")
    ap.add_argument("--margin", type=float, default=100.0)
    ap.add_argument("--min-coverage", type=float, default=None)
    ap.add_argument("--candidates", type=int, default=60)
    ap.add_argument("--solve-top", type=int, default=8)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--auto", action="store_true",
                    help="the pipeline's pin node (owner 2026-11-30: 'the node should be automatic'): "
                         "candidates from EVERY night, the target's own position kept inside, and "
                         "re-pin (write) only when the best covers --min-gain more of the exposure "
                         "than the current pin")
    ap.add_argument("--min-gain", type=float, default=0.10,
                    help="--auto: share of the total exposure the new pin must gain")
    ap.add_argument("--extra", action="append", default=[], type=Path, metavar="DIR",
                    help="more sub folders to count (the telescope's not-yet-deposited subs, for "
                         "tools/organize_check.py); names already in the stash are not counted twice")
    ap.add_argument("--check", action="store_true",
                    help="--auto: print the decision (kept / RE-PIN) and write nothing")
    ap.add_argument("--filter", default="all", choices=("all", "LP", "IRCUT"),
                    help="choose among this filter's frames only. 'all' (default) is today's behaviour; "
                         "LP/IRCUT write a separate reference_frame_filter_<F>.txt so the production pin never moves")
    a = ap.parse_args()
    want = str(a.filter or "all").upper()
    if want == "ALL":
        want = "all"
    import sub_filter as SF
    pin_path = (ROOT / "siril" / a.target / "reference_frame.txt" if want == "all"
                else ROOT / "siril" / a.target / f"reference_frame_filter_{want}.txt")
    if a.auto:
        a.write = not a.check
        # An owner's framing override (owner 2026-12-01, M 8: "manually override the pin ... Only one
        # that needs it") is editorial: the node reports it and never re-pins it.
        pin0 = pin_path
        txt = pin0.read_text(encoding="utf-8") if pin0.exists() else ""
        if OWNER_MARK in txt and want == "all":
            print(f"auto: kept {txt.split('#')[0].strip()} (owner pin: the node never re-pins it)")
            return 0

    from astropy.io import fits
    import pipelines as P
    import solve_missing as S
    from footprint import coverage, header_frame

    t = P.TARGETS[a.target]
    min_cov = a.min_coverage if a.min_coverage is not None else (
        float(getattr(t, "min_coverage", 0) or 0) or 0.90)
    folders = [t.usb_folder] + list(getattr(t, "also_folders", ()) or ())
    files = [f for d in folders for f in sorted((STASH / d).glob("*.fit"))]
    seen = {f.name for f in files}
    files += [f for d in a.extra for f in sorted(Path(d).glob("*.fit")) if f.name not in seen]
    subs = []
    for f in files:
        try:
            fr = header_frame(fits.getheader(str(f)))
        except Exception:
            fr = None
        if fr:
            subs.append((f, fr))
    if not subs:
        raise SystemExit("no readable subs")
    if want != "all":
        # A per-filter stack must be pinned on its OWN frames: the production
        # pin can be the other filter (NGC 6871 was pinned on one of 15 IRCUT
        # subs among 777 LP), and using it would repeat the mistake.
        subs = [(f, fr) for f, fr in subs if SF.filter_of(f.name) == want]
        if not subs:
            raise SystemExit(f"no {want} subs")
        print(f"{a.target}: {len(subs)} {want} sub(s); candidates from {want} only")
    # owner 2026-12-13 (NGC 188 / NGC 6791 denied: "I think the pinned reference is getting confused on what to do"):
    # the score counted every sub in the stash, so NGC 188's cloudy 08-03 night (16 subs, 13 rejected by the cloud gate)
    # beat the clear 08-18 night (15 kept) by one sub and the pin sat 37 deg off the stack's real data; NGC 6791 kept a pin
    # the gate rejected. Subs the last stack's cloud gate rejected (siril/<id>/output/<id>_cloud.json) neither score
    # nor become the pin; a rejected current pin is always replaced.
    rejected: set = set()
    cj = ROOT / "siril" / a.target / "output" / f"{a.target}_cloud.json"
    if cj.exists():
        try:
            import json as _json
            rejected = set(_json.loads(cj.read_text(encoding="utf-8")).get("rejected", []))
        except (OSError, ValueError):
            rejected = set()
    all_subs = subs
    if rejected:
        kept = [(f, fr) for f, fr in subs if f.name not in rejected]
        if kept:
            print(f"{a.target}: {len(subs) - len(kept)} sub(s) the cloud gate rejected neither score nor become the pin")
            subs = kept
    nights = defaultdict(list)
    for f, fr in subs:
        nights[night_of(f.name)].append((f, fr))
    if a.auto:
        # Every night's subs are candidates: the middle of the biggest night's rotation is
        # usually best, and it need not be the newest night (IC 434: 11-25 pin, 11-29 data).
        night = "every night"
        cands = list(subs)
        # The MAJORITY filter only (2026-12-01): the master's FILTER keyword, so its colour calibration
        # (SPCC's filter curve) and the dual-band node, comes from its pinned frame. NGC 6871 was
        # pinned on one of its 15 IRCUT subs among 777 LP, and calibrated as IRCUT.
        by_f = defaultdict(float)
        for f_, fr in subs:
            by_f[SF.filter_of(f_.name)] += fr["exp"]
        major = max(by_f, key=by_f.get)
        if want != "all":
            major = want
        if len(by_f) > 1:
            cands = [(f_, fr) for f_, fr in cands if SF.filter_of(f_.name) == major] or cands
            print(f"{a.target}: mixed filters " + ", ".join(f"{k} {v / 60:.0f} min" for k, v in by_f.items())
                  + f"; candidates from {major} only")
        if not a.include:
            from astropy.coordinates import SkyCoord
            import astropy.units as u
            c = SkyCoord(t.ra, t.dec, unit=(u.hourangle, u.deg))
            a.include = [f"{c.ra.deg:.4f},{c.dec.deg:.4f}"]
    else:
        night = a.night or max(n for n in nights if n)
        cands = nights.get(night) or []
    stride = max(1, len(cands) // a.candidates)
    cands = cands[::stride]
    print(f"{a.target}: {len(subs)} subs in {len(folders)} folder(s); "
          f"{len(cands)} candidate pins from night {night}; "
          f"coverage >= {min_cov:.0%}")

    scored = []
    for f, ref in cands:
        secs = sum(fr["exp"] for _, fr in subs if coverage(fr, ref, n=10) >= min_cov)
        scored.append((secs, f, ref))
    scored.sort(key=lambda s: -s[0])

    rows = []
    for secs, f, ref in scored[:a.solve_top]:
        h = fits.getheader(str(f))
        r = S.solve_one(f, float(h["RA"]), float(h["DEC"]), fov_deg=0, radius=10)
        if not r.get("solved"):
            rows.append((secs, f, ref, None, "unsolved"))
            continue
        notes, ok = [], True
        for s in a.exclude:
            m = _margin(*_pix(r, *_radec(s)))
            ok &= m <= -a.margin
            notes.append(f"excl {s}: {'OUT' if m < 0 else 'IN'} {abs(m):.0f}px")
        for s in a.include:
            m = _margin(*_pix(r, *_radec(s)))
            ok &= m >= a.margin
            notes.append(f"incl {s}: {'IN' if m >= 0 else 'OUT'} {abs(m):.0f}px")
        rows.append((secs, f, ref, ok, "; ".join(notes)))

    print(f"\n  {'minutes':>8}  {'rot':>6}  ok   sub")
    for secs, f, ref, ok, notes in rows:
        flag = "yes" if ok else ("?" if ok is None else "no")
        print(f"  {secs / 60:8.1f}  {ref['rot']:6.1f}  {flag:4} {f.name}\n"
              f"{'':24}{notes}")
    best = next((row for row in rows if row[3]), None)
    if best is None:
        print("\nno candidate satisfies the constraints; nothing chosen")
        return 1
    secs, f, ref, _, notes = best
    print(f"\nbest: {f.name}  ({secs / 60:.1f} min covering >= {min_cov:.0%}, "
          f"rotation {ref['rot']:.1f})")
    if not a.write and not (a.auto and a.check):
        print("(dry run: pass --write to pin it)")
        return 0

    pin = pin_path
    if a.auto and pin.exists():
        cur = pin.read_text(encoding="utf-8").split("#")[0].strip()
        cur_fr = next((fr for f_, fr in all_subs if f_.name == cur), None)
        cur_rejected = cur in rejected
        if cur == f.name:
            print(f"auto: kept {cur} (already the best)")
            return 0
        if cur_fr is None:
            if want == "all":
                print(f"auto: kept {cur or '(empty pin)'}: not found among the subs by name, so it "
                      f"cannot be scored; re-pin by hand with --write")
                return 0
            print(f"auto: RE-PIN {cur or '(empty pin)'} -> {f.name}: it is not a {want} frame")
        else:
            total = sum(fr["exp"] for _, fr in subs)
            cur_secs = sum(fr["exp"] for _, fr in subs if coverage(fr, cur_fr, n=10) >= min_cov)
            gain = (secs - cur_secs) / max(total, 1e-9)
            minority = len(by_f) > 1 and SF.filter_of(cur) != major
            if minority:
                print(f"auto: current pin {cur} is a minority-filter frame ({SF.filter_of(cur)}; "
                      f"most exposure is {major})")
            if cur_rejected:
                print(f"auto: current pin {cur} was rejected by the cloud gate: it cannot frame the stack")
            if gain < a.min_gain and not minority and not cur_rejected:
                print(f"auto: kept {cur}: the best covers {gain:+.0%} of the exposure "
                      f"(re-pins from {a.min_gain:+.0%})")
                return 0
            print(f"auto: RE-PIN {cur} -> {f.name}: {cur_secs / total:.0%} -> {secs / total:.0%} "
                  f"of the exposure covers >= {min_cov:.0%} of the frame")
        if a.check:
            return 0
    if a.check:
        print(f"auto: (check) would pin {f.name}")
        return 0
    # A first-time target has no siril/<id>/ yet; pinning is what creates it.
    pin.parent.mkdir(parents=True, exist_ok=True)
    if pin.exists():
        stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        pin.rename(pin.with_name(pin.name + f".bak-{stamp}"))
    table = "\n".join(f"#   {r[0] / 60:7.1f} min  rot {r[2]['rot']:6.1f}  "
                      f"{'OK ' if r[3] else '-- '} {r[1].name}" for r in rows)
    pin.write_text(
        f"{f.name}\n"
        f"# The frame registration aligns to, named rather than numbered.\n"
        f"#\n"
        f"# Chosen by tools/choose_pin.py{' --auto (the pin node)' if a.auto else ''} on "
        f"{dt.date.today()} from {'' if a.auto else 'night '}{night}: the most exposure\n"
        f"# covering >= {min_cov:.0%} of the frame" + (f", {want} only" if want != "all" else "") + ", with "
        f"{', '.join(a.exclude) or 'nothing'} kept out and "
        f"{', '.join(a.include) or 'nothing'} kept in\n"
        f"# by {a.margin:.0f} px (checked on plate solves):\n#\n{table}\n",
        encoding="utf-8")
    print(f"pinned -> {pin}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
