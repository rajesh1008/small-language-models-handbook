"""A small directed labelled graph. Nodes and edges are explicit; this is not a vector store."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Node:
    id: str
    kind: str
    name: str
    text: str
    source_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class Edge:
    src: str
    rel: str
    dst: str


@dataclass
class Graph:
    nodes: dict[str, Node] = field(default_factory=dict)
    edges: list[Edge] = field(default_factory=list)

    def add_node(self, node: Node) -> Node:
        self.nodes[node.id] = node
        return node

    def add_edge(self, src: str, rel: str, dst: str) -> Edge:
        if src not in self.nodes or dst not in self.nodes:
            raise KeyError(f"missing endpoint {src!r} or {dst!r}")
        e = Edge(src, rel, dst)
        self.edges.append(e)
        return e

    def out(self, src: str, rel: str | None = None) -> list[Edge]:
        return [e for e in self.edges if e.src == src and (rel is None or e.rel == rel)]

    def inn(self, dst: str, rel: str | None = None) -> list[Edge]:
        return [e for e in self.edges if e.dst == dst and (rel is None or e.rel == rel)]

    def neighbours(self, node_id: str, hops: int = 1) -> set[str]:
        seen = {node_id}
        frontier = {node_id}
        for _ in range(hops):
            nxt = set()
            for n in frontier:
                for e in self.out(n) + self.inn(n):
                    other = e.dst if e.src == n else e.src
                    if other not in seen:
                        nxt.add(other)
            seen |= nxt
            frontier = nxt
        return seen
