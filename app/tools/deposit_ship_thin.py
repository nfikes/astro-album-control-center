#!/usr/bin/env python3
"""Ship THIN targets from the stash into photos/ — one command, all rules.

Step 5's thin-target path used to be three sentences of prose, and every
one of them is a rule that has been got wrong at least once:

  * **The date comes from the FILENAME timestamp, never today's clock.**
    A session crosses midnight routinely and legitimately yields two
    calendar dates. Getting this wrong breaks the compare-slider pairing,
    which buckets by date.
  * **Two captures of the same target on the same night collide.** The
    Seestar re-points and re-stacks under one folder name (notably
    "Unknown"), so `<Obj>_<date>.jpg` is not unique. The album already
    has a convention for this — `Moon_gibbous_2026-08-23_000542.jpg` —
    so fall back to `<Obj>_<date>_<HHMMSS>.jpg` rather than overwriting.
  * **Deepest stack wins.** The Seestar writes `Stacked_<N>_...` several
    times as a run progresses; `Stacked_5` and `Stacked_18` are the same
    target, and only the second is worth shipping.
  * **Auto DBE is not optional on a cloudy night.** A clouded frame lands
    on the sky dome as a bright tinted blob, because `flatten_for_dome`
    subtracts a LUMINANCE surface and a colour gradient survives that.
    `--autodbe` routes through pipeline/thin_autodbe.py, which does GraXpert
    background extraction on the LINEAR master plus SPCC.

Usage:
    python tools/deposit_ship_thin.py --session 20260823-22 20260824-00
    python tools/deposit_ship_thin.py --session 20260823-22 --autodbe
    python tools/deposit_ship_thin.py --targets "M 22" "NGC 6738" --autodbe
    python tools/deposit_ship_thin.py --session 20260823-22 --dry-run
"""
from __future__ import annotations
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STASH = ROOT / "seestar_stash"
PHOTOS = ROOT / "photos"
PY = sys.executable

# Folders that are video or calibration, never album subjects.
SKIP = {"Planetary_video", "Lunar_video", "Planetary_photo", "Lunar_photo"}


def pointing(stack_jpg: Path) -> tuple[float, float] | None:
    """Where the mount was aimed, from the stack's sibling .fit header."""
    fit = stack_jpg.with_suffix(".fit")
    if not fit.exists():
        return None
    try:
        from astropy.io import fits
        h = fits.getheader(str(fit))
        return round(float(h["RA"]), 2), round(float(h["DEC"]), 2)
    except Exception:                                        # noqa: BLE001
        return None


def stacks_in(folder: Path, session: list[str]) -> list[Path]:
    """Every distinct Seestar stack in this folder belonging to the session.

    Distinct POINTINGS matter, not just distinct files. The Seestar writes a
    running Stacked_5 then Stacked_18 as one pointing accumulates — same
    subject, ship only the deepest. But it also REUSES a folder name across
    unrelated slews (notably "Unknown"), and those are different subjects
    that both deserve shipping.

    Group by the mount's actual RA/Dec, read from each stack's sibling .fit.
    An earlier version grouped by timestamp proximity and got it wrong in
    both directions at once: OCl 1039's 22:58:34 and 23:02:57 are one run
    four minutes apart, but as integers 225834 and 230257 differ by 4423 —
    HHMMSS is not linear in time — so they split; while the two Unknown
    pointings, 3m46s apart, merged and one was silently dropped.
    Coordinates are the thing actually being asked about, so read those.
    """
    cands = [p for p in folder.glob("Stacked_*.jpg") if "_thn" not in p.name]
    if session:
        cands = [p for p in cands
                 if any(p.stem.split("_")[-1].startswith(s) for s in session)]

    by_point: dict[object, Path] = {}
    for p in sorted(cands, key=lambda q: q.stem.split("_")[-1]):
        # No header to read -> treat it as its own pointing rather than
        # risk merging two subjects into one.
        key = pointing(p) or p.stem.split("_")[-1]
        prev = by_point.get(key)
        if prev is None or int(p.name.split("_")[1]) >= int(prev.name.split("_")[1]):
            by_point[key] = p
    return [by_point[k] for k in sorted(by_point, key=lambda k: str(k))]


def dest_for(obj: str, stack: Path, taken: set[Path]) -> Path:
    """photos/<Obj>_<YYYY-MM-DD>.jpg, disambiguated by time on collision."""
    ts = stack.stem.split("_")[-1]                       # 20260823-231933
    date = f"{ts[0:4]}-{ts[4:6]}-{ts[6:8]}"
    p = PHOTOS / f"{obj}_{date}.jpg"
    if p in taken or p.exists():
        p = PHOTOS / f"{obj}_{date}_{ts[9:]}.jpg"
    return p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", nargs="*", default=[],
                    help="timestamp prefixes for this session, e.g. "
                         "20260823-22 20260823-23 20260824-00. Prefixes, not "
                         "dates, because a session crosses midnight and a "
                         "DATE filter also catches the previous night's tail.")
    ap.add_argument("--targets", nargs="*", default=[],
                    help="stash folder names; default is every folder with a "
                         "stack in the session")
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="stash folders handled by the DEEP path. Shipping a "
                         "thin entry for a target that already has a "
                         "conditioned render duplicates it and is what "
                         "publish's demotion refusal is guarding against.")
    ap.add_argument("--autodbe", action="store_true",
                    help="GraXpert background extraction + SPCC before "
                         "shipping (pipeline/thin_autodbe.py)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    folders = ([STASH / t for t in a.targets] if a.targets else
               [d for d in sorted(STASH.iterdir())
                if d.is_dir() and d.name not in SKIP and not d.name.endswith("_sub")])
    folders = [d for d in folders if d.name not in set(a.exclude)]

    plan: list[tuple[str, Path, Path]] = []
    taken: set[Path] = set()
    for d in folders:
        if not d.exists():
            print(f"  ! no such folder: {d}")
            continue
        for stack in stacks_in(d, a.session):
            dst = dest_for(d.name, stack, taken)
            taken.add(dst)
            plan.append((d.name, stack, dst))

    if not plan:
        print("nothing matches — check --session prefixes")
        return 1

    print(f"{'target':<22} {'subs':>5}  {'source stack':<44} -> photos/")
    for obj, src, dst in plan:
        print(f"{obj:<22} {src.name.split('_')[1]:>5}  {src.name[:44]:<44} -> {dst.name}")
    if a.dry_run:
        print("\n(dry run — nothing written)")
        return 0

    PHOTOS.mkdir(exist_ok=True)
    shipped = failed = 0
    for obj, src, dst in plan:
        try:
            if a.autodbe:
                # thin_autodbe writes the calibrated jpg straight to --out
                r = subprocess.run(
                    [PY, str(ROOT / "pipeline" / "thin_autodbe.py"), str(src.parent),
                     "--stack", str(src), "--out", str(dst)],
                    capture_output=True, text=True, encoding="utf-8",
                    errors="replace", timeout=1800)
                if r.returncode != 0 or not dst.exists():
                    # Not fatal for the whole run: one target that cannot
                    # plate-solve keeps the Seestar's own stack, which is
                    # the documented fallback.
                    print(f"  ! {obj}: Auto DBE failed, shipping raw stack instead")
                    sys.stderr.write((r.stdout or "")[-800:] + "\n")
                    shutil.copy2(src, dst)
            else:
                shutil.copy2(src, dst)
            shipped += 1
            print(f"  shipped {dst.name}")
        except Exception as e:                               # noqa: BLE001
            failed += 1
            print(f"  ! {obj}: {type(e).__name__}: {e}")

    print(f"\n{shipped} shipped, {failed} failed")
    print("Next: python rescan.py && python tools/build_photo_options.py "
          "&& python sync_manifest.py && python solve_missing.py")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
