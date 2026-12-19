#!/usr/bin/env python3
"""One command for every silent-failure check the deposit workflow depends on.

Why this exists
---------------
The deposit skill lists a dozen things that fail without failing — a ledger
that goes stale, a stack preview that pairs with nothing, a plate solve that
describes the previous file's pixels. Each had a verification written out as
prose or an inline snippet, which meant re-deriving it by hand on every run.

That is not just slow, it is a correctness problem. On the 2026-08-19/20
deposit the plate-solve check was hand-written wrong: `image_size` lives under
`result` in astap_cache.json, not at the top of the record, so reading the top
key returned None for every frame and the check reported a clean sweep having
compared nothing. A false pass is worse than no check, and a check you retype
each time will eventually be retyped wrong.

So: one script, checks defined once, exit code that means something.

Usage
-----
    python tools/deposit_check.py                 # everything, drop auto-detected
    python tools/deposit_check.py --drop 2026-08-20
    python tools/deposit_check.py --only ledger,solves
    python tools/deposit_check.py --quiet         # only failures + summary

Exit codes: 0 all passed, 1 something failed, 2 could not run a check.
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Our own stacks come out of stack_auto.ssf at this size; the Seestar's own
# JPGs are 2160x3840. The difference is how we tell a stack preview from a
# telescope stack without any metadata, which is useful because rescan does
# not record frame counts for either.
OUR_STACK = (1960, 3640)
SEESTAR_STACK = (2160, 3840)

# A neutral sky. Calibrated stacks measure R/B ~1.0; the four frames that
# shipped without SPCC averaged 2.48 and read as red patches on the dome.
RB_LO, RB_HI = 0.75, 1.35

# Enough headroom for a couple of deep targets. Six 20-30 sub targets consumed
# ~43 GB on the run that ran the disk dry mid-stack.
DISK_WARN_GB = 20.0

# The changelog is read at a glance or not at all. These are the limits its own
# `note` has always asked for; unenforced, the median bullet drifted to 36 words
# and one entry reached ten bullets before anybody noticed.
MAX_BULLET_WORDS = 30
MAX_BULLETS = 4

_TTY = sys.stdout.isatty()


def _c(code: str) -> str:
    """Colour only for a terminal — piped output should stay readable."""
    return code if _TTY else ""


GREEN, RED, YELLOW = _c("\033[32m"), _c("\033[31m"), _c("\033[33m")
DIM, RESET = _c("\033[2m"), _c("\033[0m")


class Results:
    def __init__(self, quiet: bool = False):
        self.rows: list[tuple[str, str, str]] = []
        self.quiet = quiet

    def add(self, status: str, name: str, detail: str = "") -> None:
        self.rows.append((status, name, detail))
        if self.quiet and status == "PASS":
            return
        colour = {"PASS": GREEN, "FAIL": RED, "WARN": YELLOW, "SKIP": DIM}[status]
        print(f"  [{colour}{status}{RESET}] {name}" + (f"  {detail}" if detail else ""))

    def detail(self, text: str) -> None:
        if not self.quiet:
            print(f"         {DIM}{text}{RESET}")

    @property
    def failed(self) -> int:
        return sum(1 for s, _, _ in self.rows if s == "FAIL")

    @property
    def warned(self) -> int:
        return sum(1 for s, _, _ in self.rows if s == "WARN")


def raw_stack_exempt() -> set[str]:
    """Mirror publish.py's RAW_STACK_EXEMPT rather than keep a second list.

    M 52 genuinely has no raw stack and publish exempts it by name. Parsed out
    of the source rather than imported, because importing publish runs
    module-level work we do not want here — but parsed rather than copied, so
    the two cannot drift apart silently and start disagreeing about what is
    allowed to ship without a "before".
    """
    return set()                      # no website in the public app, so no exemption list either
    if not src.exists():
        return set()
    m = re.search(r"^RAW_STACK_EXEMPT\s*=\s*\{([^}]*)\}",
                  src.read_text(encoding="utf-8"), re.M)
    return set(re.findall(r'"([^"]+)"', m.group(1))) if m else set()


def _load(rel: str) -> dict | None:
    p = ROOT / rel
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def _image_size(path: Path) -> tuple[int, int] | None:
    try:
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(path) as im:
            return im.size
    except Exception:
        return None


def _is_conditioned(entry: dict) -> bool:
    if (entry.get("device") or "").lower() == "conditioned":
        return True
    return "_conditioned" in Path(entry.get("path", "")).stem


def check_disk(r: Results) -> None:
    free = shutil.disk_usage(str(ROOT)).free / 1e9
    months = free / GROWTH_GB_PER_MONTH if GROWTH_GB_PER_MONTH else 999
    # A number nobody prints is a number nobody knows. The twelve-month
    # figure was discovered by someone going looking, and was wrong.
    headroom = (f"{free:.0f} GB free · {GROWTH_GB_PER_MONTH:.0f} GB/month "
                f"· ~{months:.0f} months")
    if free < DISK_WARN_GB:
        r.add("WARN", "disk space", headroom)
        r.detail("Siril reports a disk-full as a FITS/HDU close error that reads "
                 "like a corrupt frame. Clear siril/*/work_clean/ before stacking.")
        r.detail("Fix: python tools/reclaim_disk.py")
    elif months < 6:
        r.add("WARN", "disk space", headroom)
        r.detail("Under six months of headroom at the current rate. "
                 "python tools/reclaim_disk.py reports what is provably "
                 "redundant; an external drive is the real answer.")
    else:
        r.add("PASS", "disk space", headroom)


def check_ledger(r: Results, photos: dict, opts: dict) -> None:
    """The ledger is the ONLY thing suppressing Tonight's Best on the other machine."""
    album = set(photos.get("byObject", {}))
    ledger = {rec.get("objId") for rec in (opts.get("byPath") or {}).values()
              if rec.get("objId")}
    gap = sorted(album - ledger)
    if gap:
        r.add("FAIL", "ledger gap", f"{len(gap)} object(s) in the album but not the ledger")
        r.detail(", ".join(gap))
        r.detail("Fix: python tools/build_photo_options.py")
    else:
        r.add("PASS", "ledger gap", f"0  ({len(album)} objects both sides)")


def check_solves(r: Results, photos: dict) -> None:
    """A replaced image keeps the previous file's WCS unless the guard notices.

    Scoped to files in the album manifest: stale rows for paths outside it
    (photos/Showcase/*) are inert, because rescan skips that folder and nothing
    maps it onto the dome.
    """
    cache = _load("data/astap_cache.json")
    if cache is None:
        r.add("SKIP", "plate solves", "no data/astap_cache.json")
        return
    in_album = {p.get("path") for lst in photos.get("byObject", {}).values() for p in lst}
    stale, checked = [], 0
    for key, rec in cache.items():
        if key not in in_album:
            continue
        res = (rec or {}).get("result") or {}          # <- NOT rec["image_size"]
        if not res.get("solved"):
            continue
        cached = res.get("image_size")
        f = ROOT / key
        if not cached or not f.exists():
            continue
        actual = _image_size(f)
        if actual is None:
            continue
        checked += 1
        if list(cached) != list(actual):
            stale.append(f"{Path(key).name}: solve says {cached}, file is {list(actual)}")
    if not checked:
        r.add("SKIP", "plate solves", "nothing comparable (is Pillow installed?)")
    elif stale:
        r.add("FAIL", "plate solves", f"{len(stale)} stale of {checked} album frames")
        for s in stale:
            r.detail(s)
        r.detail("Fix: python src/solve_missing.py")
    else:
        r.add("PASS", "plate solves", f"{checked} album frames match their files")


def check_pairs(r: Results, photos: dict, opts: dict) -> None:
    """Every conditioned render needs a raw to be the slider's 'before'.

    publish builds pairs from a declared pair in photo_options.json first, then
    by matching date. A render satisfying neither is not a mismatched pair — it
    is no pair, and the slider silently shows the telescope's own stack.
    """
    declared = opts.get("byPath") or {}
    exempt = raw_stack_exempt()
    from pair_framing import agree
    unpaired, missing_raw, mismatched, standalone = [], [], [], []
    paired = 0
    for obj_id, entries in photos.get("byObject", {}).items():
        if obj_id in exempt:
            continue
        for e in entries:
            if not _is_conditioned(e):
                continue
            path = e.get("path")
            rec = declared.get(path) or {}
            dl = rec.get("downloads") or []
            raw = None
            if len(dl) == 2 and dl[0].get("path") and dl[0]["path"] != path:
                raw = dl[0]["path"]
            elif len(dl) == 1 and rec.get("standaloneWhy"):
                # Reviewed by tools/fix_pairs.py: no photo, and no export of
                # its master, shares this render's framing, so it is shown
                # without a slider on purpose. Listed, not failed.
                standalone.append(f"{Path(path).name}: {rec['standaloneWhy']}")
                continue
            else:                                       # fall back to date bucket
                same = [o for o in entries
                        if not _is_conditioned(o) and o.get("date") == e.get("date")]
                if same:
                    raw = same[0].get("path")
            if not raw:
                unpaired.append(Path(path).name)
            elif not (ROOT / raw).exists():
                missing_raw.append(f"{Path(path).name} -> {Path(raw).name} (missing)")
            else:
                # A pair is only a pair when both sides show the same framing.
                # Existence was all this checked, and five sliders on the live
                # site showed two different photographs.
                ok, why = agree(raw, path)
                if ok:
                    paired += 1
                else:
                    mismatched.append(f"{Path(path).name} <- {Path(raw).name}: {why}")
    if unpaired or missing_raw or mismatched:
        r.add("FAIL", "compare pairs",
              f"{len(unpaired)} unpaired, {len(missing_raw)} pointing at a "
              f"missing file, {len(mismatched)} showing different framings")
        for u in unpaired:
            r.detail(f"no pair: {u}")
        for m in missing_raw:
            r.detail(m)
        for m in mismatched:
            r.detail(f"different pictures: {m}")
        if mismatched:
            r.detail("Fix: Ship to album (tools/fix_pairs.py re-pairs by plate solve)")
    else:
        r.add("PASS", "compare pairs",
              f"{paired} render(s) each have a raw"
              + (f", {len(exempt)} exempt" if exempt else ""))
    if standalone:
        r.add("WARN", "standalone renders",
              f"{len(standalone)} shown without a slider: nothing shares their framing")
        for s in standalone:
            r.detail(s)


def check_downloads(r: Results, photos: dict, opts: dict) -> None:
    """Every declared download button must point at a file that exists.

    check_pairs looks at conditioned renders IN THE ALBUM and only at the
    raw half. That leaves two blind spots, and both shipped: a row whose own
    photo has been deleted is never examined at all (build_photo_options
    keeps it — `--prune` is opt-in, deliberately, so hand-written notes
    survive), and the second button is never checked against disk. Removing
    the M 24 conditioned render left exactly such a row behind.

    Walks the ledger directly, so it does not care whether the row is
    reachable from a slide today — an unreachable row is a trap for the next
    person, not an excuse.
    """
    bp = opts.get("byPath") or {}
    album = {e["path"] for lst in photos.get("byObject", {}).values() for e in lst}
    missing, ghosts = [], []
    checked = 0
    for path, rec in bp.items():
        if not (ROOT / path).exists():
            ghosts.append(path)
        for i, spec in enumerate((rec or {}).get("downloads") or []):
            sp = (spec or {}).get("path")
            if not sp:
                continue
            checked += 1
            if not (ROOT / sp).exists():
                missing.append(f"{Path(path).name} button[{i}] -> {sp}"
                               + ("" if path in album else "  (row unreachable)"))
    if missing:
        r.add("FAIL", "download targets",
              f"{len(missing)} button(s) point at a missing file")
        for m in missing:
            r.detail(m)
        r.detail("Fix: python tools/build_photo_options.py --prune")
    elif ghosts:
        r.add("WARN", "download targets",
              f"{checked} button(s) resolve; {len(ghosts)} row(s) for a deleted photo")
        for g in ghosts:
            r.detail(g)
        r.detail("Inert today, but the next rename can revive them. "
                 "Fix: python tools/build_photo_options.py --prune")
    else:
        r.add("PASS", "download targets", f"{checked} button(s) all resolve")


def check_pair_crops(r: Results, photos: dict, opts: dict) -> None:
    """Same crop registers exactly; different crop leans on ORB, which can fail."""
    declared = opts.get("byPath") or {}
    exact = 0
    groups: dict[tuple, list[str]] = {}
    for entries in photos.get("byObject", {}).values():
        for e in entries:
            if not _is_conditioned(e):
                continue
            dl = (declared.get(e.get("path")) or {}).get("downloads") or []
            if len(dl) != 2:
                continue
            raw, cond = ROOT / dl[0].get("path", ""), ROOT / e["path"]
            if not (raw.exists() and cond.exists()):
                continue
            sr, sc = _image_size(raw), _image_size(cond)
            if not (sr and sc):
                continue
            if sr == sc:
                exact += 1
            else:
                groups.setdefault((sr, sc), []).append(raw.name)

    # The Seestar-JPG-against-our-crop case is the expected one and there are
    # dozens of it; listing each is noise that buries the odd ones. Summarise
    # the routine shape, name only the pairs whose geometry is unusual — a
    # half-size or double-size partner is a different problem from a crop.
    routine = (SEESTAR_STACK, OUR_STACK)
    n_routine = len(groups.get(routine, []))
    odd = {k: v for k, v in groups.items() if k != routine}
    total_orb = n_routine + sum(len(v) for v in odd.values())
    r.add("PASS", "pair crops",
          f"{exact} exact, {total_orb} need ORB ({n_routine} routine, {len(odd)} unusual)")
    if n_routine:
        r.detail(f"{n_routine} x Seestar {SEESTAR_STACK} vs our crop {OUR_STACK} — expected")
    for (sr, sc), names in sorted(odd.items(), key=lambda kv: -len(kv[1])):
        r.detail(f"UNUSUAL {sr} vs {sc}: {', '.join(names[:3])}"
                 + (f" (+{len(names) - 3} more)" if len(names) > 3 else ""))
    if total_orb:
        r.detail("ORB normally handles these. If one lands in publish's "
                 "'could NOT be registered' list, give that target --stack-preview.")


def check_preview_colour(r: Results, photos: dict) -> None:
    """A stack preview exported without SPCC keeps the light-pollution cast."""
    try:
        import numpy as np
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
    except ImportError:
        r.add("SKIP", "preview colour", "numpy/Pillow not available")
        return
    bad, checked = [], 0
    for entries in photos.get("byObject", {}).values():
        for e in entries:
            if _is_conditioned(e):
                continue
            f = ROOT / e.get("path", "")
            if not f.exists() or _image_size(f) != OUR_STACK:
                continue                                # only OUR stacks
            a = np.asarray(Image.open(f).convert("RGB"), dtype=np.float64).reshape(-1, 3)
            lum = a.mean(1)
            bg = a[lum <= np.percentile(lum, 60)]
            rr, _, bb = bg.mean(0) + 1e-9
            rb = rr / bb
            checked += 1
            if not (RB_LO <= rb <= RB_HI):
                bad.append(f"{f.name}: R/B {rb:.2f}")
    if not checked:
        r.add("SKIP", "preview colour", "no stack previews in the album")
    elif bad:
        r.add("FAIL", "preview colour", f"{len(bad)} of {checked} carry a cast")
        for b in bad:
            r.detail(b)
        r.detail("stack_preview.py runs SPCC; a cast means it was bypassed.")
    else:
        r.add("PASS", "preview colour", f"{checked} preview(s) neutral (R/B in "
                                        f"{RB_LO}-{RB_HI})")


CHECKS = ["disk", "ledger", "solves", "pairs", "downloads", "crops", "colour"]


def selftest() -> int:
    """Feed each check state it MUST reject, and confirm it does.

    A check that never fails is indistinguishable from no check, and this
    script exists precisely because a hand-written version of one of these
    silently compared nothing and reported a clean sweep. These cases are
    synthetic and pure — no disk, no images — so they run instantly and cannot
    be quietly satisfied by whatever the repo happens to contain today.
    """
    cases: list[tuple[str, callable]] = []

    def case(name):
        def deco(fn):
            cases.append((name, fn))
            return fn
        return deco

    @case("ledger notices an album object missing from the ledger")
    def _(r):
        check_ledger(r,
                     {"byObject": {"M31": [{"path": "photos/a.jpg"}],
                                   "NGC6822": [{"path": "photos/b.jpg"}]}},
                     {"byPath": {"photos/a.jpg": {"objId": "M31"}}})

    @case("pairs notices a conditioned render with no raw")
    def _(r):
        check_pairs(r,
                    {"byObject": {"NGC891": [
                        {"path": "photos/NGC 891_2026-08-18_conditioned.jpg",
                         "device": "conditioned", "date": "2026-08-18"}]}},
                    {"byPath": {}})

    @case("pairs notices a declared pair pointing at a missing file")
    def _(r):
        check_pairs(r,
                    {"byObject": {"NGC891": [
                        {"path": "photos/NGC 891_2026-08-18_conditioned.jpg",
                         "device": "conditioned", "date": "2026-08-18"}]}},
                    {"byPath": {"photos/NGC 891_2026-08-18_conditioned.jpg": {
                        "objId": "NGC891",
                        "downloads": [{"path": "photos/does-not-exist.jpg"},
                                      {"path": "photos/NGC 891_2026-08-18_conditioned.jpg"}]}}})

    @case("downloads notices a button pointing at a deleted file")
    def _(r):
        check_downloads(r,
                        {"byObject": {"M24": [{"path": "photos/M 24_2026-08-21.jpg"}]}},
                        {"byPath": {"photos/M 24_2026-08-21.jpg": {
                            "objId": "M24",
                            "downloads": [{"path": "photos/does-not-exist-ever.jpg"}]}}})

    print("selftest — each case must produce a FAIL\n")
    bad = 0
    for name, fn in cases:
        r = Results(quiet=True)
        try:
            fn(r)
        except Exception as e:                       # a check that crashes is broken too
            print(f"  [{RED}ERROR{RESET}] {name}: {type(e).__name__}: {e}")
            bad += 1
            continue
        if r.failed:
            print(f"  [{GREEN}ok{RESET}]    {name}")
        else:
            print(f"  [{RED}BROKEN{RESET}] {name} — did not fail on bad input")
            bad += 1
    print(f"\n{len(cases) - bad}/{len(cases)} checks reject what they should")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--drop", default=None,
                    help="drop date (default: newest `photos` changelog entry)")
    ap.add_argument("--only", default=None,
                    help=f"comma-separated subset of: {', '.join(CHECKS)}")
    ap.add_argument("--quiet", action="store_true", help="only failures and the summary")
    ap.add_argument("--selftest", action="store_true",
                    help="confirm each check rejects input it should reject")
    a = ap.parse_args()

    if a.selftest:
        return selftest()

    want = set(CHECKS)
    if a.only:
        want = {x.strip() for x in a.only.split(",")}
        unknown = want - set(CHECKS)
        if unknown:
            print(f"unknown check(s): {', '.join(sorted(unknown))}", file=sys.stderr)
            return 2

    photos = _load("data/photos.json")
    opts = _load("data/photo_options.json")
    if photos is None or opts is None:
        print("missing data/photos.json or data/photo_options.json — "
              "run rescan.py and tools/build_photo_options.py first", file=sys.stderr)
        return 2

    drop = set()                        # no website: no drop window

    r = Results(quiet=a.quiet)
    print("album checks\n")
    if "disk" in want:
        check_disk(r)
    if "ledger" in want:
        check_ledger(r, photos, opts)
    if "solves" in want:
        check_solves(r, photos)
    if "pairs" in want:
        check_pairs(r, photos, opts)
    if "downloads" in want:
        check_downloads(r, photos, opts)
    if "crops" in want:
        check_pair_crops(r, photos, opts)
    if "colour" in want:
        check_preview_colour(r, photos)

    passed = sum(1 for s, _, _ in r.rows if s == "PASS")
    print(f"\n{passed} passed / {r.warned} warn / {r.failed} FAILED "
          f"({len(r.rows)} checks)")
    if r.failed:
        print(f"{RED}Do not publish until these are fixed.{RESET}")
    return 1 if r.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
