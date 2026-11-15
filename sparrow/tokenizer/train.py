"""Train BPE, Unigram and WordPiece tokenizers with Hugging Face `tokenizers` (Chapter 14).

`train_tokenizer` returns a `tokenizers.Tokenizer`. The defaults are the ones Chapter 14 argues for:
byte-level BPE, NFC only, digits split one by one, and the special tokens registered before training
so they can never be broken into pieces.
"""
from __future__ import annotations

import re
from typing import Iterable

from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

SPECIALS = ["<|endoftext|>", "<|pad|>", "<|im_start|>", "<|im_end|>"]
# GPT-style split: contractions, letters, single digits, punctuation runs, whitespace
SPLIT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
SPLIT_NO_DIGITS = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def build(kind: str = "bpe", split_digits: bool = True, bert_normaliser: bool = False, naive_unigram: bool = False):
    """Return (tokenizer, trainer_class) with normaliser, pre-tokenizer and decoder set for `kind`."""
    pattern = Regex(SPLIT if split_digits else SPLIT_NO_DIGITS)
    if kind == "bpe":
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(pattern, behavior="isolated"),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer
    elif kind == "unigram":
        tok = Tokenizer(models.Unigram())
        # SentencePiece style: spaces become "▁" and stay attached to the following piece. (Chapter 14's
        # first attempt ran the GPT split *before* Metaspace, which marked every piece as a word start.)
        steps = [pre_tokenizers.Metaspace(prepend_scheme="first")]
        if naive_unigram:
            steps = [pre_tokenizers.Split(pattern, behavior="isolated"), pre_tokenizers.Metaspace()]
        if split_digits:
            steps.append(pre_tokenizers.Digits(individual_digits=True))
        tok.pre_tokenizer = pre_tokenizers.Sequence(steps)
        tok.decoder = decoders.Metaspace(prepend_scheme="first")
        trainer = trainers.UnigramTrainer
    elif kind == "wordpiece":
        tok = Tokenizer(models.WordPiece(unk_token="[UNK]"))
        tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
        tok.decoder = decoders.WordPiece()
        trainer = trainers.WordPieceTrainer
    else:
        raise ValueError(kind)
    if bert_normaliser:     # what BERT-style uncased tokenizers do: NFD, strip accents, lowercase
        tok.normalizer = normalizers.Sequence([normalizers.NFD(), normalizers.StripAccents(), normalizers.Lowercase()])
    else:
        tok.normalizer = normalizers.NFC()
    return tok, trainer


def train_tokenizer(texts: Iterable[str], vocab_size: int, kind: str = "bpe", split_digits: bool = True,
                    bert_normaliser: bool = False, specials: list[str] | None = None,
                    extra_tokens: list[str] | None = None, naive_unigram: bool = False) -> Tokenizer:
    specials = SPECIALS if specials is None else specials
    tok, trainer_cls = build(kind, split_digits, bert_normaliser, naive_unigram)
    if kind == "bpe":
        trainer = trainer_cls(vocab_size=vocab_size, special_tokens=specials, min_frequency=2,
                              initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    elif kind == "unigram":
        trainer = trainer_cls(vocab_size=vocab_size, special_tokens=specials, unk_token="<unk>",
                              show_progress=False, max_piece_length=16)
    else:
        trainer = trainer_cls(vocab_size=vocab_size, special_tokens=["[UNK]"] + specials, show_progress=False)
    tok.train_from_iterator(texts, trainer=trainer)
    if extra_tokens:
        tok.add_tokens(extra_tokens)
    return tok


_WORDS = re.compile(r"\S+")


def fertility(tok: Tokenizer, texts: list[str]) -> dict:
    """Tokens per whitespace word, bytes per token, unknown-token rate and exact round-trip rate."""
    n_tok = n_words = n_bytes = unk = exact = 0
    unk_ids = {tok.token_to_id(t) for t in ("[UNK]", "<unk>")} - {None}
    for t in texts:
        enc = tok.encode(t)
        n_tok += len(enc.ids)
        n_words += len(_WORDS.findall(t))
        n_bytes += len(t.encode("utf-8"))
        unk += sum(i in unk_ids for i in enc.ids)
        exact += tok.decode(enc.ids, skip_special_tokens=False) == t
    return {"tokens_per_word": n_tok / max(1, n_words), "bytes_per_token": n_bytes / max(1, n_tok),
            "unk_rate": unk / max(1, n_tok), "roundtrip": exact / max(1, len(texts)), "tokens": n_tok}
