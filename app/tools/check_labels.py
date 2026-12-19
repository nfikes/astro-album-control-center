#!/usr/bin/env python3
"""Is each photograph filed under the object it is actually OF?

The album shipped a photograph titled Lagoon Nebula whose subject was the
Trifid. M 20 sat 0.10 degrees off the frame centre; M 8 was jammed against
the left edge with half of it outside the picture. Both objects were in
frame, so nothing that merely asked "is the target present" could see it,
and it survived a release and a reader.

The shape of that fault is specific and checkable: the target is CUT OFF BY
AN EDGE while some other catalogued object sits AT THE CENTRE.

Both halves are load-bearing, and neither of them is "off centre".

Off centre is not a fault. NGC 654, IC 166 and NGC 6939 all sit well off
centre — the mount was pointed at a neighbour, or the neighbour is simply
the brighter thing — and all three are correctly named, because the object
is whole in the picture. The Lagoon in its present frame is a twelfth of the
way up from the bottom and is also correct, for the same reason: this album
has no frame centred on it, and the one it has shows all of it.

So the test is angular EXTENT against the frame edge, not distance from the
middle: an object nearer a side than its own radius is running off the
picture.

Reads data/frame_contents.json, which already holds each frame's field size
and every catalogued object in it with a fractional position — the same
numbers this would otherwise recompute from the plate solve — plus
data/openngc.json for angular sizes.

The full openngc dump is the point, and is why this is a tool here rather
than a check in the dome harness. publish.py prunes that file for the site,
557 rows of 10,016, and drops NGC 6523 and NGC 6514 as duplicates of M 8 and
M 20 — exactly the two rows this needs. A version living in the harness
passed by examining nothing at all.

Usage:
  python tools/check_labels.py
  python tools/check_labels.py --all      # also list what could not be judged
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# Degrees from the frame centre inside which another object counts as
# "centred". The Trifid was 0.10 off; a frame deliberately centred on its
# own target is typically inside 0.05.
CENTRE_DEG = 0.25


def key(s) -> str:
    return str(s).replace(" ", "").upper()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true",
                    help="also list frames that could not be judged")
    a = ap.parse_args()

    photos = json.loads((DATA / "photos.json").read_text(encoding="utf-8"))["byObject"]
    frames = json.loads((DATA / "frame_contents.json").read_text(encoding="utf-8"))
    cat = json.loads((DATA / "catalog.json").read_text(encoding="utf-8"))["objects"]
    by_id = {key(o["id"]): o for o in cat}
    ngc = {key(o["id"]): o
           for o in json.loads((DATA / "openngc.json").read_text(encoding="utf-8"))["objects"]}

    def radius_deg(obj_id: str):
        """Half the major axis, in degrees, for an id or any of its aliases.

        Messier ids are not in OpenNGC; their NGC alias is. M 8's size lives
        on NGC 6523, which is why the album catalogue is consulted for the
        alias before OpenNGC is consulted for the size.
        """
        entry = by_id.get(key(obj_id))
        names = [obj_id]
        if entry:
            names += list(entry.get("aliases") or [])
        for ident in names:
            rec = ngc.get(key(ident))
            maj = rec and rec.get("majAxisArcmin")
            if isinstance(maj, (int, float)) and maj > 0:
                return maj / 60 / 2
        return None

    path_obj = [(e["path"], obj) for obj, es in photos.items() for e in es]
    bad, unjudged, judged = [], [], 0
    for path, obj in sorted(path_obj):
        fc = frames.get(path)
        if not fc or not fc.get("contains"):
            unjudged.append((path, obj, "no plate solve"))
            continue
        me = next((c for c in fc["contains"] if key(c["id"]) == key(obj)), None)
        if me is None:
            # Either a coordinate-named field (FLD1739S032 and friends name a
            # pointing, not an object) or a genuine miss. Reported, not failed
            # — there is no target to measure the edge against.
            unjudged.append((path, obj, "target not in frame"))
            continue
        r = radius_deg(obj)
        if r is None:
            unjudged.append((path, obj, "no published size"))
            continue
        w_deg, h_deg = fc["field_deg"]
        # An object wider than the frame is cut off by the edge no matter
        # how it is framed — M 31 is 178' across and the short side here is
        # 120'. "Running off the picture" says nothing about whether the
        # photograph is of it, so there is nothing to judge.
        if 2 * r >= min(w_deg, h_deg):
            unjudged.append((path, obj, "larger than the frame"))
            continue
        judged += 1
        to_edge = min(min(me["u"], 1 - me["u"]) * w_deg,
                      min(me["v"], 1 - me["v"]) * h_deg)
        if to_edge >= r:
            continue
        # The other object must be a DIFFERENT object. Every Messier target
        # here also appears under its NGC number — M 31 is NGC 224, and the
        # first version of this check reported the Andromeda Galaxy for
        # stealing the centre of the Andromeda Galaxy.
        same = {key(obj)}
        entry = by_id.get(key(obj))
        if entry:
            same |= {key(x) for x in (entry.get("aliases") or [])}
            same |= {key(entry["id"])}
        for other in cat:
            if key(other["id"]) in same:
                same |= {key(x) for x in (other.get("aliases") or [])}
                same |= {key(other["id"])}
        usurper = next((c for c in fc["contains"]
                        if key(c["id"]) not in same and c["sep_deg"] < CENTRE_DEG),
                       None)
        if usurper:
            bad.append(
                f"{obj} ({path}): {to_edge * 60:.0f}' from the edge with a "
                f"{r * 60:.0f}' radius, while {usurper['id']} "
                f"({usurper['name']}) sits {usurper['sep_deg']:.3f}deg "
                f"off centre")

    print(f"{len(path_obj)} photograph(s); {judged} judged, "
          f"{len(unjudged)} unjudgeable")
    if a.all and unjudged:
        print("  not judged:")
        for p, oid, why in unjudged:
            print(f"    {oid:16s} {why:20s} {p}")
    # A pass proves nothing if nothing was examined. This is the failure the
    # first version of this check actually had, and it looked identical to
    # success from the outside.
    if judged == 0:
        print("! nothing was judged — the check examined no frames, which is "
              "a failure and not a pass.")
        return 1
    if bad:
        print(f"\n{len(bad)} photograph(s) look filed under the wrong object:")
        for line in bad:
            print(f"  ! {line}")
        print("\n  Fix by renaming the file in photos/ to the correct id "
              "prefix — that is the album's only object assignment — then "
              "rekey the path-keyed files in data/ and re-run rescan.py.")
        return 1
    print("ok — no frame has its target running off the edge while another "
          "catalogued object sits at the centre.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
