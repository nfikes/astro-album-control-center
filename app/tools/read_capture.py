#!/usr/bin/env python3
"""Read the region and frame list a sky-dome capture carries inside it.

A capture downloaded from the dome has a JPEG COM segment holding the exact
region it was taken from and every frame that went into it. That turns a
screenshot into a reproducible measurement: given a capture that shows a fault,
this says where on the sky it is and — the part that is otherwise guesswork —
WHICH photographs are underneath it.

    python tools/read_capture.py ~/Desktop/sky_18h20m-14_7.4x3.5deg.jpg
    python tools/read_capture.py capture.jpg --frames     # just the paths

Prints nothing but a message if the file has no embedded metadata, which is
what an ordinary JPEG or a capture taken before this shipped will look like.
"""
from __future__ import annotations
import argparse
import json
import math
import struct
import sys
from pathlib import Path


def jpeg_comments(path: Path) -> list[str]:
    """Every COM segment in a JPEG, in order, decoded as UTF-8."""
    data = path.read_bytes()
    if len(data) < 2 or data[0] != 0xFF or data[1] != 0xD8:
        raise SystemExit(f"{path.name} is not a JPEG")
    out: list[str] = []
    i = 2
    while i + 3 < len(data):
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        # Standalone markers carry no length.
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        if marker == 0xDA:          # start of scan — entropy data follows
            break
        if i + 4 > len(data):
            break
        (seg_len,) = struct.unpack(">H", data[i + 2:i + 4])
        if seg_len < 2:
            break
        if marker == 0xFE:
            out.append(data[i + 4:i + 2 + seg_len].decode("utf-8", "replace"))
        i += 2 + seg_len
    return out


def hms(ra_deg: float) -> str:
    h = ra_deg / 15.0
    m = (h % 1) * 60
    return f"{int(h):02d}h {m:05.2f}m"


def dms(dec_deg: float) -> str:
    sign = "-" if dec_deg < 0 else "+"
    d = abs(dec_deg)
    return f"{sign}{int(d):02d}° {(d % 1) * 60:04.1f}'"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("capture", type=Path)
    ap.add_argument("--frames", action="store_true",
                    help="print only the contributing frame paths, one per line")
    ap.add_argument("--json", action="store_true",
                    help="print the embedded record verbatim")
    a = ap.parse_args()

    meta = None
    for c in jpeg_comments(a.capture):
        try:
            obj = json.loads(c)
        except ValueError:
            continue
        if isinstance(obj, dict) and "region" in obj:
            meta = obj
            break
    if meta is None:
        print(f"{a.capture.name}: no embedded capture metadata "
              f"(an ordinary JPEG, or a capture taken before this shipped)")
        return 1

    if a.json:
        print(json.dumps(meta, indent=1))
        return 0
    if a.frames:
        for f in meta.get("frames", []):
            print(f["path"])
        return 0

    px = meta.get("pixels", {})
    print(f"{a.capture.name}")
    print(f"  centre    RA {hms(meta['centreRaDeg'])}  Dec {dms(meta['centreDecDeg'])}"
          f"   ({meta['centreRaDeg']:.6f}, {meta['centreDecDeg']:.6f})")
    print(f"  field     {meta['widthDeg']:.3f} x {meta['heightDeg']:.3f} deg"
          f"   {px.get('w')} x {px.get('h')} px   {meta.get('pxPerDeg')} px/deg")
    roll = math.degrees(math.atan2(meta["region"]["r"][2], meta["region"]["u"][2]))
    print(f"  roll      {roll:+.2f} deg (from the region basis)")
    frames = meta.get("frames", [])
    print(f"  {len(frames)} frame(s) composited:")
    for f in frames:
        soft = ""
        if f.get("maxTier") is not None and f.get("tier") is not None:
            if f["tier"] < f["maxTier"]:
                soft = f"   <- drawn at tier {f['tier']} of {f['maxTier']}, not its sharpest"
        print(f"    {(f.get('label') or '?')[:28]:30s} {f['path']}{soft}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
