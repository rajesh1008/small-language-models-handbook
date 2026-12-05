"""Build the Chapter 51 fixture graph from the Chapter 50 manuals plus a few explicit relations."""
from __future__ import annotations

from fieldnote.graphrag.graph import Graph, Node
from fieldnote.rag.corpus import DOCS


# Explicit entities a clerk, or a later extract target, would write down. The
# fixture does not invent these from a 135M target; they are part of the lab.
ENTITIES = [
    Node("ent:door-shoe", "entity", "door shoe", "Door shoe wear on a lift car door.", ("door-shoe",)),
    Node("ent:door-12", "entity", "DOOR-12", "Published fault code for a worn door shoe.", ("door-shoe",)),
    Node("ent:gas-7", "entity", "GAS-7", "Published fault code for a chiller low on refrigerant.", ("chiller-gas",)),
    Node("ent:chiller", "entity", "chiller", "Depot 14 chiller, including low-gas faults.", ("chiller-gas",)),
    Node("ent:leeds", "entity", "Leeds", "Depot 14 default location for door-furniture spares, and a typical door-shoe job site.", ("door-shoe", "override")),
    Node("ent:manchester", "entity", "Manchester", "A chiller compound that is a walk from the road. Not the default spare site for door furniture.", ("chiller-gas", "override")),
    Node("ent:unfinished-rule", "entity", "unfinished job rule", "Never file an unfinished job. Unfinished leak tests must not be filed as complete.", ("override", "chiller-gas", "door-shoe")),
    Node("ent:spare-door", "entity", "door furniture spare", "The default spare for door furniture.", ("override",)),
]

EDGES = [
    ("ent:door-12", "CODE_FOR", "ent:door-shoe"),
    ("ent:gas-7", "CODE_FOR", "ent:chiller"),
    ("ent:spare-door", "LOCATED_AT", "ent:leeds"),
    ("ent:spare-door", "NOT_LOCATED_AT", "ent:manchester"),
    ("ent:unfinished-rule", "FORBIDS", "ent:door-shoe"),
    ("ent:unfinished-rule", "FORBIDS", "ent:chiller"),
    ("ent:door-shoe", "TYPICAL_SITE", "ent:leeds"),
    ("ent:chiller", "TYPICAL_SITE", "ent:manchester"),
]


def build_fixture() -> Graph:
    g = Graph()
    for doc_id, text in DOCS.items():
        g.add_node(Node(f"doc:{doc_id}", "document", doc_id, text, (doc_id,)))
    for ent in ENTITIES:
        g.add_node(ent)
        for doc_id in ent.source_ids:
            g.add_edge(ent.id, "MENTIONED_IN", f"doc:{doc_id}")
    for src, rel, dst in EDGES:
        g.add_edge(src, rel, dst)
    # Two fixture communities, with summaries written by a person for the lab,
    # not by a generate backend.
    g.add_node(Node(
        "comm:doors",
        "community",
        "Door furniture",
        "Door-shoe wear uses fault code DOOR-12. Typical jobs are at Leeds and take twelve minutes when the spare is in the van. The default spare for door furniture is kept at Leeds, not Manchester. Do not file an unfinished door job.",
        ("door-shoe", "override"),
    ))
    g.add_node(Node(
        "comm:chillers",
        "community",
        "Chillers",
        "A chiller low on refrigerant uses fault code GAS-7. Manchester jobs often take forty minutes. Unfinished leak tests must not be filed as complete.",
        ("chiller-gas", "override"),
    ))
    for ent_id in ("ent:door-shoe", "ent:door-12", "ent:leeds", "ent:spare-door"):
        g.add_edge(ent_id, "IN_COMMUNITY", "comm:doors")
    for ent_id in ("ent:chiller", "ent:gas-7", "ent:manchester"):
        g.add_edge(ent_id, "IN_COMMUNITY", "comm:chillers")
    g.add_edge("ent:unfinished-rule", "IN_COMMUNITY", "comm:doors")
    g.add_edge("ent:unfinished-rule", "IN_COMMUNITY", "comm:chillers")
    return g
