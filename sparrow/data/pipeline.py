"""A small, readable pretraining-data pipeline (Chapter 13).

Documents flow through named steps. Each step either rewrites a document's text or rejects it with a
reason, and the Pipeline keeps a funnel: how many documents and characters survived each step. The rules
are the published heuristics (C4-style line filters, Gopher-style document filters) written out in full
so that every threshold is visible and can be changed.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Iterable


@dataclass
class Doc:
    id: str
    text: str
    source: str = ""
    meta: dict = field(default_factory=dict)


# ---------- normalisation ----------
_MOJIBAKE = re.compile(r"(?:Ã.|â€.|Â.)")
_CONTROL = re.compile(r"[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f\u200b\ufeff]")


def fix_mojibake(text: str) -> str:
    """Undo UTF-8 text that was decoded as Windows-1252/Latin-1 once ('donâ€™t' -> 'don't')."""
    if not _MOJIBAKE.search(text):
        return text
    for enc in ("cp1252", "latin-1"):
        try:
            fixed = text.encode(enc).decode("utf-8")
            if len(_MOJIBAKE.findall(fixed)) < len(_MOJIBAKE.findall(text)):
                return fixed
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
    return text


def normalise(text: str) -> str:
    """Mojibake repair, NFC, control characters out, newlines and runs of spaces unified."""
    text = fix_mojibake(text)
    text = unicodedata.normalize("NFC", text)
    text = _CONTROL.sub("", text).replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ---------- PII ----------
EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
PHONE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[ .-]?)?(?:\(\d{2,4}\)[ .-]?)?\d{3,4}[ .-]\d{3,4}(?:[ .-]\d{2,4})?(?!\w)")
IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


_YEARS = re.compile(r"^(1[5-9]|20)\d\d\s*[-–]\s*((1[5-9]|20)?\d\d)$")


def looks_like_phone(s: str) -> bool:
    """Reject the commonest false positives of the naive pattern: year ranges, page ranges, decimals."""
    digits = re.sub(r"\D", "", s)
    if len(digits) < 7 or _YEARS.match(s.strip()):
        return False
    if re.fullmatch(r"\d{1,4}[-–]\d{1,4}", s.strip()):          # 2309-2318, 323-333: page ranges
        return False
    return not re.search(r"\d\.\d{3}(?!\d)", s) or " " in s     # 200.000 is a number, not a phone


def scrub_pii(text: str, strict_phones: bool = True) -> tuple[str, int]:
    """Replace emails, IPv4 addresses and phone numbers with tags; return the text and the count."""
    n = 0
    for pat, tag in ((EMAIL, "<EMAIL>"), (IPV4, "<IP>")):
        text, k = pat.subn(tag, text)
        n += k

    def phone(m):
        nonlocal n
        if strict_phones and not looks_like_phone(m.group(0)):
            return m.group(0)
        n += 1
        return "<PHONE>"
    return PHONE.sub(phone, text), n


# ---------- line-level filters (C4 style) ----------
BOILERPLATE = re.compile(r"(cookie|javascript|terms of (use|service)|privacy policy|all rights reserved|"
                         r"sign up|log ?in|subscribe|click here|share this|posted by|read more)", re.I)


def clean_lines(text: str, min_words: int = 3) -> str:
    """Keep lines that look like prose: enough words, ending in terminal punctuation, no boilerplate."""
    keep = []
    for line in text.split("\n"):
        s = line.strip()
        if not s:
            if keep and keep[-1] != "":
                keep.append("")
            continue
        if BOILERPLATE.search(s) and len(s.split()) < 25:
            continue
        if len(s.split()) < min_words or not s.endswith((".", "!", "?", '"', ":", ")")):
            continue
        keep.append(s)
    return "\n".join(keep).strip()


# ---------- document-level filters (Gopher style) ----------
STOP = {"the", "be", "to", "of", "and", "that", "have", "with"}


def quality_reasons(text: str) -> list[str]:
    """Return every Gopher-style rule the document breaks (an empty list means it passes)."""
    words = text.split()
    n = len(words)
    reasons = []
    if n < 50 or n > 100_000:
        reasons.append("word_count")
        if n == 0:
            return reasons
    mean_len = sum(len(w) for w in words) / n
    if not 3 <= mean_len <= 10:
        reasons.append("mean_word_length")
    if (text.count("#") + text.count("...") + text.count("…")) / n > 0.1:
        reasons.append("symbol_ratio")
    if sum(any(c.isalpha() for c in w) for w in words) / n < 0.8:
        reasons.append("alpha_words")
    if len(STOP & {w.lower().strip(".,;:!?") for w in words}) < 2:
        reasons.append("stopwords")
    lines = [l for l in text.split("\n") if l.strip()]
    if lines:
        if sum(l.lstrip().startswith(("•", "-", "*", "·")) for l in lines) / len(lines) > 0.9:
            reasons.append("bullet_lines")
        if sum(l.rstrip().endswith(("...", "…")) for l in lines) / len(lines) > 0.3:
            reasons.append("ellipsis_lines")
        dup = sum(c - 1 for c in Counter(lines).values() if c > 1)
        if dup / len(lines) > 0.3:
            reasons.append("duplicate_lines")
    return reasons


# ---------- the pipeline ----------
Step = Callable[[Doc], "Doc | str"]   # return the (possibly rewritten) Doc, or a rejection reason


class Pipeline:
    def __init__(self, steps: list[tuple[str, Step]]):
        self.steps = steps
        self.funnel: list[dict] = []
        self.rejected: Counter = Counter()

    def run(self, docs: Iterable[Doc]) -> list[Doc]:
        docs = list(docs)
        self.funnel = [{"step": "input", "docs": len(docs), "chars": sum(len(d.text) for d in docs)}]
        for name, step in self.steps:
            kept = []
            for d in docs:
                r = step(d)
                if isinstance(r, str):
                    self.rejected[f"{name}:{r}"] += 1
                else:
                    kept.append(r)
            docs = kept
            self.funnel.append({"step": name, "docs": len(docs), "chars": sum(len(d.text) for d in docs)})
        return docs

    def report(self) -> str:
        base = self.funnel[0]["chars"] or 1
        rows = [f"{'step':<14}{'docs':>7}{'chars':>12}{'kept':>8}"]
        rows += [f"{f['step']:<14}{f['docs']:>7}{f['chars']:>12,}{f['chars'] / base:>8.1%}" for f in self.funnel]
        return "\n".join(rows)


def step_normalise(d: Doc):
    d.text = normalise(d.text)
    return d


def step_lines(d: Doc):
    d.text = clean_lines(d.text)
    return d if d.text else "empty"


def step_quality(d: Doc):
    r = quality_reasons(d.text)
    return r[0] if r else d


def step_pii(d: Doc):
    d.text, n = scrub_pii(d.text)
    d.meta["pii_replaced"] = n
    return d


def default_pipeline() -> Pipeline:
    return Pipeline([("normalise", step_normalise), ("lines", step_lines),
                     ("quality", step_quality), ("pii", step_pii)])
