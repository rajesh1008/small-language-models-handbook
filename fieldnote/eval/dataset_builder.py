"""Fieldnote's evaluation-set builder (Chapter 11).

An evaluation set is a versioned artefact: items with provenance and tags, a deterministic stratified
split into dev and test, and a manifest with content hashes and slice counts. The harness (Chapter 10)
records the manifest hash with every score, so a number can always be traced to the exact items.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

SCHEMA_VERSION = 1
# A string that exists nowhere else. If a model ever completes it, an evaluation file was in its training data.
CANARY = "fieldnote-eval-canary-7f3a91c2"


@dataclass
class EvalItem:
    id: str
    task: str                     # "extract", "route", "summary"
    input: str
    truth: dict
    tags: list = field(default_factory=list)       # slices: "hours", "no_part", "typo", "lift" ...
    source: str = "synthetic"     # "production", "synthetic", "public:<name>", "template"
    provenance: dict = field(default_factory=dict) # generator model, prompt version, reviewer, date
    split: str = ""               # "dev" or "test", assigned by split()
    review: str = "unreviewed"    # "unreviewed", "accepted", "corrected", "rejected"


def item_id(task: str, text: str) -> str:
    return f"{task}-{hashlib.sha256(text.encode()).hexdigest()[:12]}"


def split(items: list[EvalItem], test_fraction: float = 0.5, key=lambda it: it.tags[0] if it.tags else "",
          seed: int = 0) -> list[EvalItem]:
    """Stratified, deterministic split: within each stratum, a fixed shuffle decides dev or test,
    so adding items later never moves an existing item between splits (ids are hashed, not indexed)."""
    groups = defaultdict(list)
    for it in items:
        groups[key(it)].append(it)
    for _, group in sorted(groups.items()):
        group.sort(key=lambda it: hashlib.sha256(f"{seed}:{it.id}".encode()).hexdigest())
        n_test = round(len(group) * test_fraction)
        for i, it in enumerate(group):
            it.split = "test" if i < n_test else "dev"
    return items


def write(items: list[EvalItem], path: Path, name: str, version: str, notes: str = "") -> dict:
    """Write items as JSON Lines and a manifest beside them. Returns the manifest."""
    lines = [json.dumps(asdict(it), sort_keys=True) for it in sorted(items, key=lambda it: it.id)]
    body = "\n".join(lines) + "\n"
    path.write_text(body)
    tags = Counter(t for it in items for t in it.tags)
    manifest = {
        "name": name, "version": version, "schema_version": SCHEMA_VERSION,
        "created": dt.date.today().isoformat(), "items": len(items),
        "sha256": hashlib.sha256(body.encode()).hexdigest(),
        "splits": dict(Counter(it.split for it in items)),
        "sources": dict(Counter(it.source for it in items)),
        "review": dict(Counter(it.review for it in items)),
        "tags": dict(sorted(tags.items())), "notes": notes, "canary": CANARY,
    }
    path.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def load(path: Path, split_name: str | None = None, verify: bool = True) -> list[EvalItem]:
    body = path.read_text()
    if verify:
        manifest = json.loads(path.with_suffix(".manifest.json").read_text())
        if hashlib.sha256(body.encode()).hexdigest() != manifest["sha256"]:
            raise ValueError(f"{path} does not match its manifest: the set changed without a new version")
    items = [EvalItem(**json.loads(line)) for line in body.splitlines() if line.strip()]
    return [it for it in items if split_name is None or it.split == split_name]


def near_duplicates(texts: list[str], n: int = 3, threshold: float = 0.6) -> list[tuple[int, int, float]]:
    """Pairs of texts whose word n-gram sets have Jaccard similarity above threshold."""
    def grams(t):
        w = t.lower().split()
        return {tuple(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}
    g = [grams(t) for t in texts]
    out = []
    for i in range(len(g)):
        for j in range(i + 1, len(g)):
            inter = len(g[i] & g[j])
            if inter:
                jac = inter / len(g[i] | g[j])
                if jac >= threshold:
                    out.append((i, j, jac))
    return out


def distinct_n(texts: list[str], n: int = 2) -> float:
    """Share of word n-grams across the set that are unique: a crude diversity measure."""
    grams = [tuple(w[i:i + n]) for t in texts for w in [t.lower().split()] for i in range(len(w) - n + 1)]
    return len(set(grams)) / max(1, len(grams))


def sample_records(n: int, rng: random.Random, equipment, depots, codes, parts) -> list[dict]:
    """Records to write messages about, balanced over equipment so rare equipment gets its own slice."""
    recs = []
    for i in range(n):
        minutes = rng.choice([rng.randrange(15, 300), rng.choice([30, 45, 60, 90, 120, 150, 180, 240])])
        recs.append({"equipment": equipment[i % len(equipment)], "depot": rng.choice(depots),
                     "fault_code": rng.choice(codes), "minutes": minutes, "part": rng.choice(parts)})
    return recs
