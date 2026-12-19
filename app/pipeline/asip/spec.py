"""Node interfaces -- one NodeSpec per node base, built from what the app already declares.

Sources (phase 0 reads them; phase 2 makes this module their single home, docs/PLAN_asip_node_package.md):
    tools/pipeline_recipe.py NODES     title, category, implementation file(s), the renderer flags the node owns
    tools/pipeline_recipe.py PIPE_IO   what the node takes and gives (pipe types)
    src/node_settings.py choices()     the node's pinned controls (dropdowns in Pipelines)
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from . import ROOT
from .types import Port, parse_ports

_SEARCH = ("", "pipeline", "pipeline/presets", "tools", "src")


@dataclass
class Param:
    name: str                                     # a renderer flag ('--chroma-sigma') or a pin key ('white_ref')
    source: str                                   # "flag" (graph params -> renderer) or "pin" (data/node_settings.json)
    default: object = None
    choices: list | None = None
    help: str = ""


@dataclass
class NodeSpec:
    base: str
    title: str
    cat: str
    files: list[Path]                             # implementation files that exist
    file_text: str                                # the catalogue's own words
    inputs: list[Port] = field(default_factory=list)
    outputs: list[Port] = field(default_factory=list)
    params: list[Param] = field(default_factory=list)

    @property
    def flags(self) -> list[str]:
        return [p.name for p in self.params if p.source == "flag"]


def _paths() -> None:
    for d in ("pipeline", "src", "tools"):
        p = str(ROOT / d)
        if p not in sys.path:
            sys.path.insert(0, p)


def resolve_files(text: str) -> list[Path]:
    out = []
    for tok in re.findall(r"[\w./-]+\.(?:py|ssf)", text or ""):
        for d in _SEARCH:
            p = ROOT / d / tok
            if p.exists():
                if p not in out:
                    out.append(p)
                break
    return out


@lru_cache(maxsize=1)
def catalogue() -> dict[str, NodeSpec]:
    _paths()
    import node_settings
    import pipeline_recipe as PR
    pins = node_settings.choices()
    out: dict[str, NodeSpec] = {}
    for base, n in PR.NODES.items():
        takes, gives = PR.PIPE_IO.get(base, ("", ""))
        params = [Param(f, "flag") for f in n.get("flags", [])]
        for key, c in pins.get(base, {}).items():
            params.append(Param(key, "pin", c.get("default"), list(c.get("options", [])), c.get("help", "")))
        out[base] = NodeSpec(base, n.get("title", base), n.get("cat", ""), resolve_files(n.get("file", "")),
                             n.get("file", ""), parse_ports(takes), parse_ports(gives), params)
    for base, keys in pins.items():                # a node with pins but no catalogue entry is itself a finding
        if base not in out:
            out[base] = NodeSpec(base, base, "", [], "", [], [],
                                 [Param(k, "pin", c.get("default"), list(c.get("options", [])), c.get("help", ""))
                                  for k, c in keys.items()])
    return out
