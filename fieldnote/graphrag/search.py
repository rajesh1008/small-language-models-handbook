"""Local and global search on the fixture graph. No door client, no generate backend required."""
from __future__ import annotations

from dataclasses import dataclass

from fieldnote.graphrag.graph import Graph, Node
from fieldnote.memory.store import whitespace_tokens


def _tokens(text: str) -> set[str]:
    return {t.lower() for t in whitespace_tokens(text) if t}


@dataclass
class GraphHit:
    node: Node
    score: float
    rank: int
    reason: str


def local_search(graph: Graph, query: str, hops: int = 1, k: int = 5) -> list[GraphHit]:
    """Score entity nodes by query-token overlap, then expand hops and re-score the neighbourhood."""
    q = _tokens(query)
    seed_scores: list[tuple[float, str]] = []
    for n in graph.nodes.values():
        if n.kind != "entity":
            continue
        overlap = len(q & (_tokens(n.name) | _tokens(n.text) | {n.name.lower()}))
        if overlap:
            seed_scores.append((float(overlap), n.id))
    seed_scores.sort(reverse=True)
    if not seed_scores:
        return []
    # Expand from the best seed (and any tie at that score).
    best = seed_scores[0][0]
    seeds = [i for s, i in seed_scores if s == best]
    neigh: set[str] = set()
    for s in seeds:
        neigh |= graph.neighbours(s, hops=hops)
    scored = []
    for nid in neigh:
        n = graph.nodes[nid]
        bag = _tokens(n.name) | _tokens(n.text) | {n.name.lower()}
        score = float(len(q & bag))
        if n.kind == "community":
            score += 0.25  # prefer a packed community summary when it is in the hop
        if score > 0 or n.kind in {"entity", "community"}:
            scored.append((score, n.id))
    scored.sort(key=lambda r: (-r[0], r[1]))
    hits = []
    for rank, (score, nid) in enumerate(scored[:k], 1):
        hits.append(GraphHit(graph.nodes[nid], score, rank, f"local hops={hops} seeds={seeds}"))
    return hits


def global_search(graph: Graph, query: str, k: int = 5) -> list[GraphHit]:
    """Score community summaries against the query (the fixture's map step). No generate backend."""
    q = _tokens(query)
    scored = []
    for n in graph.nodes.values():
        if n.kind != "community":
            continue
        score = float(len(q & _tokens(n.text)))
        scored.append((score, n.id))
    scored.sort(key=lambda r: (-r[0], r[1]))
    hits = []
    for rank, (score, nid) in enumerate(scored[:k], 1):
        hits.append(GraphHit(graph.nodes[nid], score, rank, "global community map"))
    return hits


def pack_nodes(hits: list[GraphHit], budget_tokens: int, header: str = "Retrieved graph evidence:") -> str:
    parts = [header]
    used = len(whitespace_tokens(header))
    for h in hits:
        block = f"[{h.node.id} {h.node.kind}] {h.node.text}"
        n = len(whitespace_tokens(block))
        if used + n > budget_tokens:
            break
        parts.append(block)
        used += n
    return "\n".join(parts)
