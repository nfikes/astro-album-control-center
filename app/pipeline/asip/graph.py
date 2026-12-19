"""The pipeline graph -- ASIP's launch file. Read-only view of data/user_pipelines.json."""
from __future__ import annotations

import json
from collections import defaultdict, deque
from dataclasses import dataclass

from . import EXPERIMENTAL, ROOT


@dataclass
class GNode:
    id: str                                       # "stretch@galaxy"
    base: str                                     # "stretch"
    branch: str                                   # "galaxy" ("" for shared nodes)
    status: str                                   # on / off / ...
    params: list                                  # [[flag, value, origin], ...]


class Graph:
    def __init__(self, name: str, nodes: dict[str, GNode], links: list[tuple[str, str, str]]):
        self.name, self.nodes, self.links = name, nodes, links

    @classmethod
    def load(cls, name: str = EXPERIMENTAL) -> "Graph":
        d = json.loads((ROOT / "data/user_pipelines.json").read_text(encoding="utf-8"))
        g = d[name]["graph"]
        nodes = {}
        for n in g["nodes"]:
            base, _, br = n["id"].partition("@")
            nodes[n["id"]] = GNode(n["id"], base, br, str(n.get("status", "on")), list(n.get("params") or []))
        links = [(a, b, (t[0] if t else "")) for a, b, *t in g["links"]]
        return cls(name, nodes, links)

    @staticmethod
    def names() -> list[str]:
        d = json.loads((ROOT / "data/user_pipelines.json").read_text(encoding="utf-8"))
        return [k for k, v in d.items() if isinstance(v, dict) and isinstance(v.get("graph"), dict)
                and isinstance(v["graph"].get("nodes"), list)]

    def out_links(self, nid: str) -> list[tuple[str, str, str]]:
        return [l for l in self.links if l[0] == nid]

    def in_links(self, nid: str) -> list[tuple[str, str, str]]:
        return [l for l in self.links if l[1] == nid]

    def order(self) -> list[str]:
        """Topological order (Kahn); nodes on a cycle are appended last, in file order."""
        indeg = defaultdict(int)
        for a, b, _ in self.links:
            indeg[b] += 1
        q = deque(n for n in self.nodes if indeg[n] == 0)
        seen, out = set(), []
        while q:
            n = q.popleft()
            if n in seen:
                continue
            seen.add(n)
            out.append(n)
            for _, b, _ in self.out_links(n):
                indeg[b] -= 1
                if indeg[b] == 0:
                    q.append(b)
        return out + [n for n in self.nodes if n not in seen]

    def branch(self, br: str) -> list[str]:
        return [n for n in self.order() if self.nodes.get(n) and self.nodes[n].branch == br]

    def flag_owners(self) -> dict[str, list[tuple[str, object]]]:
        """flag -> [(node id, value)] for every flag a node in this graph sets."""
        out = defaultdict(list)
        for n in self.nodes.values():
            for p in n.params:
                if isinstance(p, (list, tuple)) and p and isinstance(p[0], str) and p[0].startswith("--"):
                    out[p[0]].append((n.id, p[1] if len(p) > 1 else None))
        return out
