"""Pipe types -- the 'message types' of ASIP pipes (the editor's circles on the pipes, owner 2026-12-10).

A port is a type letter plus linearity. The letters are the editor's (web/pipeline_nodes.js PIPE_TYPE_WORDS,
tools/pipeline_recipe.py PIPE_TYPES):
    F FITS frames   P lossless PNG picture   J JPEG   HC / OC / SC hydrogen / oxygen / sulfur channel (a FITS layer)
    M mask   S stars only   D dust only (the starless layer)   R what a node removed
"""
from __future__ import annotations

import re
from dataclasses import dataclass

TYPES = {"F": "FITS frames", "P": "PNG, the lossless picture between the last steps", "J": "JPEG",
         "HC": "hydrogen channel", "OC": "oxygen channel", "SC": "sulfur channel", "M": "mask",
         "S": "stars only", "D": "dust only, the starless layer", "R": "what a node removed"}
CHANNELS = {"HC", "OC", "SC"}                     # FITS layers of one emission line: an F, narrowed
LAYERS = {"S", "D"}                               # the star split's two halves: nonlinear F frames


@dataclass(frozen=True)
class Port:
    type: str                                     # one of TYPES
    linear: bool | None                           # True linear, False nonlinear, None either / not a frame
    label: str = ""                               # the raw words, for messages

    def __str__(self) -> str:
        lin = "" if self.linear is None else (" linear" if self.linear else " nonlinear")
        return f"{self.type}{lin}"


def parse_ports(text: str) -> list[Port]:
    """'S nonlinear + D nonlinear' -> [Port(S, False), Port(D, False)]; 'HC / F / OC / SC linear' -> four ports.
    Words that are not a type ('the album', '') give no port."""
    out = []
    for part in re.split(r"\s\+\s|\s/\s", text or ""):
        m = re.match(r"\s*(HC|OC|SC|F|P|J|M|S|D|R)\b", part)
        if not m:
            continue
        lin = False if "nonlinear" in part else True if "linear" in part else None
        out.append(Port(m.group(1), lin, part.strip()))
    alt = re.search(r"\(or the (non)?linear [^)]*\)", text or "")   # 'D nonlinear (or the linear LP stack)'
    if alt:
        out.append(Port("F", alt.group(1) is None, alt.group(0)))
    if out and any(p.linear is not None for p in out):         # 'HC / F / OC / SC linear': the last word covers all
        lin = next(p.linear for p in reversed(out) if p.linear is not None)
        out = [p if p.linear is not None else Port(p.type, lin, p.label) for p in out]
    return out


def compatible(src: Port, dst: Port) -> tuple[bool, str]:
    """May a pipe carrying src feed an input declared dst? (ok, why-not)."""
    if src.linear is not None and dst.linear is not None and src.linear != dst.linear:
        return False, f"{'linear' if src.linear else 'nonlinear'} data into a {'linear' if dst.linear else 'nonlinear'} input"
    if src.type == dst.type:
        return True, ""
    if dst.type == "F" and (src.type in CHANNELS or src.type in LAYERS):
        return True, ""                            # a channel layer / split half is a FITS frame
    if dst.type == "P" and src.type == "F" and src.linear is False:
        return True, ""                            # the editor's implicit lossless save before the picture nodes
    if dst.type in LAYERS and src.type == "F" and src.linear is False:
        return True, ""                            # a whole nonlinear frame where a layer is expected (hand-back)
    return False, f"{src.type} into a {dst.type} input"
