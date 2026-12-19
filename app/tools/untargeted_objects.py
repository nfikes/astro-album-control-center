#!/usr/bin/env python3
"""Archive folders that no Target claims, and draft Target lines for them.

Condition's gate only looks at pipeline/pipelines.py's TARGETS, so an object
the telescope photographed for the first time is archived and then never
stacked. On 2026-09-21 that was 21 objects, found by hand; on 2026-10-07 it
was NGC 7293 with 7.4 hours. This lists every `<Obj>_sub` folder in the
stash that no Target's usb_folder or also_folders names, with its sub count
and catalogue type, and prints a ready-to-paste Target line for each one
whose type earns a condition (galaxy, nebula, cluster). A folder that is
another name for an object already targeted (NGC 7089 is M 2) is listed as
an also_folders join instead of a duplicate target.

Adding a target is editorial: this prints, it never edits pipelines.py.

    python tools/untargeted_objects.py            # table + Target lines
"""
from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STASH = ROOT / "seestar_stash"
sys.path.insert(0, str(ROOT / "pipeline"))
from pipelines import TARGETS  # noqa: E402

# Catalogue type -> preset; the mapping the existing targets follow.
PRESET = {
    "Galaxy": "galaxy", "Galaxy Pair": "galaxy", "Galaxy Triplet": "galaxy",
    "Group of galaxies": "galaxy",
    "Emission Nebula": "nebula", "Reflection Nebula": "nebula",
    "Planetary Nebula": "nebula", "Supernova remnant": "nebula",
    "HII Ionized region": "nebula", "Nebula": "nebula",
    "Cluster + Nebula": "nebula", "Dark Nebula": "nebula",
    "Open Cluster": "cluster", "Globular Cluster": "cluster",
    "Star cluster + Nebula": "cluster", "Association of stars": "cluster",
    # the spellings the catalogue actually uses: "Supernova Remnant" and "HII Region"
    # fell through to "no condition", so the Crab (M 1) and the Horsehead field
    # (IC 434) were never drafted (2026-11-25)
    "Supernova Remnant": "nebula", "HII Region": "nebula",
}
PRESET_CI = {k.lower(): v for k, v in PRESET.items()}   # case never decides eligibility


JOIN_DEG = 0.3      # a folder pointing this close to a target's own subs is the same field (the S30 Pro field is 4.0 x 2.24 deg)


def _pointing(folder: str):
    """Median RA/DEC (deg) of a folder's first subs, from their own headers; None without them."""
    from astropy.io import fits
    ra, de = [], []
    for f in sorted((STASH / folder).glob("*.fit"))[:7]:
        try:
            h = fits.getheader(f)
            ra.append(float(h["RA"]))
            de.append(float(h["DEC"]))
        except Exception:
            continue
    if not ra:
        return None
    ra.sort()
    de.sort()
    return ra[len(ra) // 2], de[len(de) // 2]


def _sep(a, b) -> float:
    r = math.radians
    c = math.sin(r(a[1])) * math.sin(r(b[1])) + math.cos(r(a[1])) * math.cos(r(b[1])) * math.cos(r(a[0] - b[0]))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def _same_field(strays, folders) -> list[str]:
    """Owner 2026-12-17: "Gamma Cassiopeiae should have been stacked with the IC63 one because they are basically the same
    target." A folder named for a star (not in the catalogue, so never drafted) whose subs point at a target's field is
    that target's also_folders join. folders: target id -> its own folder."""
    if not strays:
        return []
    here = {tid: _pointing(f) for tid, f in folders.items()}
    out = []
    for name, subs in strays:
        p = _pointing(name)
        if p is None:
            continue
        near = sorted((_sep(p, q), tid) for tid, q in here.items() if q is not None)
        if near and near[0][0] < JOIN_DEG:
            out.append(f"  {name} ({subs} subs) -> also_folders of {near[0][1]} (same field: pointing "
                       f"{near[0][0] * 60:.1f}' apart)")
    return out


def _key(name: str) -> str:
    return re.sub(r"\s+", "", name).upper()


def _catalogue() -> dict[str, dict]:
    objs = json.loads((ROOT / "data" / "openngc.json").read_text(
        encoding="utf-8"))["objects"]
    out = {}
    for o in objs:
        for n in [o.get("id"), o.get("name"), *(o.get("aliases") or [])]:
            if n:
                out.setdefault(_key(n), o)
    return out


def _sexa(v: float, sign: bool) -> str:
    """OpenNGC's ra is already in hours and dec in degrees."""
    a = abs(v)
    h = int(a); m = int((a - h) * 60); s = ((a - h) * 60 - m) * 60
    if not sign:
        return f"{h:02d}:{m:02d}:{s:05.2f}"
    return f"{'-' if v < 0 else '+'}{h:02d}:{m:02d}:{s:04.1f}"


def main() -> int:
    claimed = set()
    for t in TARGETS.values():
        claimed.add(t.usb_folder)
        claimed.update(t.also_folders)
    cat = _catalogue()
    owner = {}
    for t in TARGETS.values():
        o = cat.get(_key(t.obj_name)) or cat.get(_key(t.usb_folder[:-4]))
        if o:
            owner.setdefault(o["id"], t.id)
    lines, joins, new, strays, drafted = [], [], {}, [], {}
    print(f"{'folder':28} {'subs':>5}  type")
    for d in sorted(STASH.glob("*_sub")):
        if d.name in claimed or d.name.endswith("_mosaic_sub"):
            continue
        subs = sum(1 for f in d.iterdir() if f.suffix.lower() in (".fit", ".fits"))
        if not subs:
            continue
        obj = d.name[:-4]
        o = cat.get(_key(obj))
        typ = o["type"] if o else "not in catalogue"
        preset = PRESET_CI.get(str(typ).lower(), "") if o else ""
        print(f"{d.name:28} {subs:>5}  {typ}{'' if preset else '  -> no condition'}")
        if not preset:
            strays.append((d.name, subs))
            continue
        if o["id"] in owner or o["id"] in new:
            joins.append(f"  {d.name} ({subs} subs) -> also_folders of "
                         f"{owner.get(o['id']) or new[o['id']]}")
            continue
        slug = _key(obj).lower()
        new[o["id"]] = slug
        drafted[slug] = d.name
        lines.append(
            f'    "{slug}": Target("{slug}", "{obj}", "{_sexa(o["ra"], False)}", '
            f'"{_sexa(o["dec"], True)}",\n'
            f'                     "{d.name}", "{preset}"),   # {typ}, {subs} subs')
    if joins:
        print("\n# Folders that are another name for a target (also_folders):")
        print("\n".join(joins))
    folders = {t.id: t.usb_folder for t in TARGETS.values()}
    folders.update(drafted)
    same = _same_field(strays, folders)
    if same:
        print("\n# Folders on the same field as a target (also_folders):")
        print("\n".join(same))
    if lines:
        print("\n# Target lines (paste into pipeline/pipelines.py TARGETS):")
        print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
