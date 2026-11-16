"""Chapter 25: grammar-constrained decoding from scratch, for a fixed-order JSON record.

A record grammar is a sequence of parts: literal text and typed value slots (string or integer, optionally
nullable). `Matcher.check(text)` says whether text is INVALID, a valid PREFIX of some record, or COMPLETE.
`constrained_greedy` decodes with any causal LM and tokenizer: at each step it walks the candidate tokens in
order of probability and takes the first whose text keeps the output a valid prefix, and allows the stop token
only when the record is complete. For greedy decoding this picks exactly the token a full vocabulary mask would
(the most probable allowed token) while checking only as many candidates as it needs.

Production libraries (XGrammar, Outlines, llama.cpp grammars) compile a grammar into a token-level automaton
with precomputed masks, so each step costs microseconds; this version is written to be read.
"""
from dataclasses import dataclass

INVALID, PREFIX, COMPLETE = 0, 1, 2


@dataclass(frozen=True)
class Lit:
    text: str


@dataclass(frozen=True)
class Slot:
    kind: str              # "string" or "integer"
    nullable: bool = True
    max_len: int | None = None   # characters for a string, digits for an integer; None = unbounded


def record_grammar(fields: list[tuple[str, str]], max_len: int | None = None) -> list:
    """[(name, kind), ...] -> parts for {"name": value, ...} with one space after each colon and comma.
    max_len bounds every string value (and integers to 6 digits); without it a model can fill a string forever."""
    parts = []
    for i, (name, kind) in enumerate(fields):
        cap = (max_len if kind == "string" else 6) if max_len else None
        parts += [Lit(("{" if i == 0 else ", ") + f'"{name}": '), Slot(kind, max_len=cap)]
    return parts + [Lit("}")]


FIELDS = [("equipment", "string"), ("depot", "string"), ("fault_code", "string"), ("minutes", "integer"),
          ("part", "string")]
FIELDNOTE = record_grammar(FIELDS, max_len=40)
FIELDNOTE_UNBOUNDED = record_grammar(FIELDS)


def _scan_slot(slot: Slot, s: str, i: int):
    """Consume one value starting at s[i]. Returns (state, j): state PREFIX if s ends inside the value,
    COMPLETE with j = index after the value, or INVALID."""
    n = len(s)
    if i == n:
        return PREFIX, n
    if slot.nullable and s[i] == "n":
        word = s[i:i + 4]
        if "null".startswith(word):
            return (COMPLETE, i + 4) if word == "null" else (PREFIX, n)
        return INVALID, i
    if slot.kind == "string":
        if s[i] != '"':
            return INVALID, i
        j = i + 1
        while j < n:
            c = s[j]
            if c == '"':
                return (INVALID, j) if j == i + 1 else (COMPLETE, j + 1)   # no empty strings
            if c in "\\\n\r\t":
                return INVALID, j
            if slot.max_len is not None and j - i > slot.max_len:
                return INVALID, j
            j += 1
        return PREFIX, n
    if slot.kind == "integer":
        j = i
        while j < n and s[j].isdigit():
            j += 1
        if j == i:
            return INVALID, i
        if slot.max_len is not None and j - i > slot.max_len:
            return INVALID, i
        if s[i] == "0" and j - i > 1:
            return INVALID, i                                         # no leading zeros
        return (PREFIX, n) if j == n else (COMPLETE, j)
    raise ValueError(slot.kind)


class Matcher:
    def __init__(self, parts):
        self.parts = parts

    def check(self, s: str) -> int:
        i = 0
        for k, part in enumerate(self.parts):
            if isinstance(part, Lit):
                seg = s[i:i + len(part.text)]
                if not part.text.startswith(seg):
                    return INVALID
                if len(seg) < len(part.text):
                    return PREFIX
                i += len(part.text)
            else:
                state, j = _scan_slot(part, s, i)
                if state == INVALID:
                    return INVALID
                if state == PREFIX:
                    # an integer that runs to the end may still be complete if the next literal starts after it
                    return PREFIX
                i = j
        return COMPLETE if i == len(s) else INVALID


def constrained_greedy(step_logits, decode_token, vocab_size: int, matcher: Matcher, stop_id: int,
                       max_new: int = 80, max_candidates: int | None = None, vocab_text: list[str] | None = None):
    """Generic loop. step_logits(ids) -> 1-D sequence of logits for the next token after the generated ids;
    decode_token(id) -> its text. Returns (text, ids, checked) where checked counts full candidate tests.

    vocab_text (every token's text, decoded once) enables a first-character filter: a token whose first
    character already makes the output invalid is skipped without a full check. Invalid prefixes stay invalid
    whatever follows, so the filter never changes the choice, only the cost."""
    ids, text, checked = [], "", 0
    first = None
    if vocab_text is not None:
        decode_token = vocab_text.__getitem__
        first = [t[:1] for t in vocab_text]
        chars = sorted(set(first) - {""})
    for _ in range(max_new):
        logits = step_logits(ids)
        if hasattr(logits, "argsort"):                       # a torch tensor: rank on the tensor, not in Python
            order = logits.argsort(descending=True).tolist()
        else:
            order = sorted(range(vocab_size), key=lambda t: -float(logits[t]))
        if max_candidates:                                   # strict cap: give up after max_candidates tests
            order = order[:max_candidates]
        ok_first = None if first is None else {c for c in chars if matcher.check(text + c) != INVALID}
        chosen = None
        for t in order:
            if t == stop_id:
                checked += 1
                if matcher.check(text) == COMPLETE:
                    return text, ids, checked
                continue
            if ok_first is not None and first[t] not in ok_first:
                continue
            checked += 1
            piece = decode_token(t)
            if piece and matcher.check(text + piece) != INVALID:
                chosen = t
                break
        if chosen is None:
            raise RuntimeError(f"no allowed token among {len(order)} candidates after {text!r}")
        ids.append(chosen)
        text += decode_token(chosen)
        if matcher.check(text) == COMPLETE and stop_id is None:
            break
    return text, ids, checked


def hf_constrained_extract(model, tok, messages=None, matcher=None, max_new=80, top=None, prompt_ids=None):
    """Constrained greedy extraction with a Hugging Face causal LM, using the KV cache (each step feeds only the
    token chosen last). top=None walks the whole ranking, so the choice is always the most probable allowed token. Pass prompt_ids to use your own prompt format; otherwise the tokenizer's chat template.
    Returns (record text, finished, candidates tested)."""
    import torch
    matcher = matcher or Matcher(FIELDNOTE)
    if prompt_ids is None:
        prompt_ids = tok(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)).input_ids
    stop = tok.convert_tokens_to_ids("<|im_end|>")
    state = {"past": None, "fed": 0}

    @torch.no_grad()
    def step(ids):
        seq = list(prompt_ids) + ids
        out = model(input_ids=torch.tensor([seq[state["fed"]:]]), past_key_values=state["past"], use_cache=True)
        state["past"], state["fed"] = out.past_key_values, len(seq)
        return out.logits[0, -1]

    if not hasattr(tok, "_vocab_text"):                   # decode every token once per tokenizer
        tok._vocab_text = [tok.decode([t]) for t in range(len(tok))]

    text, ids, checked = constrained_greedy(step, None, len(tok), matcher, stop, max_new=max_new, max_candidates=top,
                                            vocab_text=tok._vocab_text)
    return text, matcher.check(text) == COMPLETE, checked
