#!/usr/bin/env python3
"""Package a target for stacking and editing BY HAND in Siril (owner 2026-11-29: "We also want the
option for normal people to stack and edit their own photos as well in Siril. So our control center
APP should automatically package things into a nice folder structure so we can easily load things in").

    python tools/siril_package.py m31                 # one target
    python tools/siril_package.py m31 m33 --dest D:/Astro
    python tools/siril_package.py --list              # where packages go, and which exist

Writes  <dest>/<Target name>/  (default dest: ~/Documents/Astro Album Control Center/Siril):

    lights/              every sub the album would stack, as HARD LINKS: no extra disk space, and
                         deleting the package never touches the archive
    lights_set_aside/    subs Sub organization holds out (turned far from the rest, or making a
                         coverage step) -- stacking them in brings the frame-edge bands back
    masters/             the album's own stacked master (linear FITS), to edit from directly
    finished/            the album's finished photo, for comparison
    process/  result/    empty; Siril writes its working files and the stack there
    stack_with_siril.ssf a ready script: convert (debayer), register, stack
    README.txt           how to load it

Seestar subs come out of the telescope already dark- and flat-corrected (it calibrates itself), so
the script uses lights only -- adding our own darks makes it worse (measured, see the pipeline notes).
Re-running refreshes the links: new subs from a deposit appear, nothing is copied twice.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
DEFAULT_DEST = Path.home() / "Documents" / "Astro Album Control Center" / "Siril"

SCRIPT = """requires 1.4.0
# Stack {name} in Siril -- written by Astro Album Control Center.
#
#  1. Open Siril and make THIS folder the working directory
#     (the house icon at the top left, or File > Change working directory).
#  2. Scripts > Run script... (or the "Scripts" menu after adding this folder in
#     Preferences > Scripts) and pick stack_with_siril.ssf.
#  3. The stack lands in result/{id}_siril_stack.fits. Open it and edit:
#     Image Processing > Background extraction, Photometric color calibration,
#     then a stretch (Image Processing > Generalised hyperbolic stretch).
#
# The Seestar already removed darks and flats inside the telescope, so only
# lights are stacked. Subs in lights_set_aside/ are left out on purpose.
setext fits
cd lights
convert light -out=../process -debayer
cd ../process
register light -2pass
seqapplyreg light -framing=max -filter-round=3k -filter-wfwhm=3k
stack r_light rej w 3 3 -norm=addscale -output_norm -weight=wfwhm -32b -out=../result/{id}_siril_stack
close
"""

README = """{name} -- ready for Siril
{bar}

What is here
  lights/            {n_light} subs ({minutes:.1f} min) the album stacks
  lights_set_aside/  {n_held} subs Sub organization holds out{held_why}
  masters/           the album's stacked master: {master}
  finished/          the album's finished photo: {finished}
  stack_with_siril.ssf   stacks lights/ the way Siril does by default

Load it
  1. Open Siril. Click the house icon (top left) and choose this folder.
  2. Scripts > Run script > stack_with_siril.ssf   (takes a few minutes)
  3. Open result/{id}_siril_stack.fits and process it your way.
     process/ holds Siril's working files (about 150 MB per sub); empty it when done.

  Or skip stacking: File > Open > masters/{master} is already stacked
  (linear, not yet stretched) -- start from Background extraction.

The files in lights/ are hard links to the album's archive: they take no extra
space, and deleting this folder deletes only the links.
"""


def _link(src: Path, dst: Path) -> str:
    if dst.exists():
        try:
            if os.path.samefile(src, dst):
                return "kept"
        except OSError:
            pass
        dst.unlink()
    try:
        os.link(src, dst)
        return "linked"
    except OSError:
        shutil.copy2(src, dst)                 # another drive: hard links cannot cross volumes
        return "copied"


def held_subs(t, subs: list[Path]) -> tuple[set[str], str]:
    """The subs Sub organization would hold out now (pipelines.organize_subs, same rule as a re-stack)."""
    import pipelines as P
    conv = Path(tempfile.gettempdir()) / f"siril_package_{t.id}_conv.txt"
    conv.write_text("".join(f"'{s}' -> 'x' image {i}\n" for i, s in enumerate(subs)), encoding="utf-8")
    try:
        held, said = P.organize_subs(t, conv)
    except Exception as e:                      # noqa: BLE001 -- packaging must not fail on the judge
        return set(), f" (could not judge: {e})"
    return {Path(h).name if not isinstance(h, str) or "/" in h or "\\" in h else h for h in held}, \
        (f": {said.split('--', 1)[-1].split(';')[0].strip()}" if held else "")


def resolve(name: str) -> str:
    """A pipeline id ("m31") or what the app's cards carry ("M31", "M 31", "NGC7000")."""
    import pipelines as P
    if name in P.TARGETS:
        return name
    key = name.lower().replace(" ", "")
    for tid, t in P.TARGETS.items():
        if key in (tid, (t.obj_name or "").lower().replace(" ", ""), (t.ship_stem or "").lower().replace(" ", "")):
            return tid
    raise SystemExit(f"{name}: not one of the album's stacked targets")


def package(tid: str, dest: Path) -> dict:
    import pipelines as P
    tid = resolve(tid)
    t = P.TARGETS[tid]
    name = (t.obj_name or tid).strip()
    out = dest / name
    subs_dir = ROOT / "siril" / tid / "subs"
    subs = sorted(subs_dir.glob("*.fit*")) if subs_dir.is_dir() else []
    if not subs:
        raise SystemExit(f"{tid}: no staged subs in {subs_dir} -- press Condition images (or Check for stale images) first")
    held, why = held_subs(t, subs)
    for d in ("lights", "lights_set_aside", "masters", "finished", "process", "result"):
        (out / d).mkdir(parents=True, exist_ok=True)
    counts = {"linked": 0, "kept": 0, "copied": 0}
    minutes = 0.0
    keep = set()
    for s in subs:
        side = "lights_set_aside" if s.name in held else "lights"
        counts[_link(s, out / side / s.name)] += 1
        keep.add((side, s.name))
        if side == "lights":
            try:
                minutes += float(s.name.split("_")[-3].rstrip("s")) / 60
            except (ValueError, IndexError):
                pass
    for side in ("lights", "lights_set_aside"):          # subs no longer staged (or moved sides)
        for f in (out / side).iterdir():
            if (side, f.name) not in keep:
                f.unlink()
    master = ROOT / "siril" / tid / "output" / f"{tid}_master.fits"
    if master.exists():
        _link(master, out / "masters" / master.name)
    stem = t.ship_stem or t.obj_name
    fin = sorted((ROOT / "photos").glob(f"{stem}_*_conditioned.jp*g"))
    if fin:
        _link(fin[-1], out / "finished" / fin[-1].name)
    (out / "stack_with_siril.ssf").write_text(SCRIPT.format(name=name, id=tid), encoding="utf-8")
    n_light = sum(1 for _ in (out / "lights").iterdir())
    (out / "README.txt").write_text(README.format(
        name=name, bar="=" * (len(name) + 21), n_light=n_light, minutes=minutes, n_held=len(held),
        held_why=why, master=master.name if master.exists() else "(none yet)",
        finished=fin[-1].name if fin else "(none yet)", id=tid), encoding="utf-8")
    res = {"target": tid, "name": name, "path": str(out), "lights": n_light, "set_aside": len(held),
           "minutes": round(minutes, 1), **counts}
    print(json.dumps(res))
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("targets", nargs="*")
    ap.add_argument("--dest", default=str(DEFAULT_DEST))
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    dest = Path(a.dest)
    if a.list or not a.targets:
        print(dest)
        for d in sorted(dest.glob("*")) if dest.is_dir() else []:
            print("  ", d.name)
        return 0
    for tid in a.targets:
        package(tid, dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
