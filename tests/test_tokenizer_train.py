from sparrow.tokenizer.train import fertility, train_tokenizer

TEXT = ["Work order 48213 (Leeds). The heat pump short cycles. Fault code E31.",
        "Emma Hughes replaced the pressure switch on the R-410A unit in 45 minutes.",
        "Müller checked the café's chiller; superheat was 6 K."] * 40


def test_bpe_roundtrip_and_specials():
    tok = train_tokenizer(TEXT, 400)
    for t in TEXT[:3] + ["unseen ✓ 日本 text"]:
        assert tok.decode(tok.encode(t).ids) == t
    assert tok.encode("<|endoftext|>").ids == [tok.token_to_id("<|endoftext|>")]


def test_digits_are_split():
    tok = train_tokenizer(TEXT, 400)
    pieces = tok.encode("48213").tokens
    assert len(pieces) == 5


def test_bert_normaliser_breaks_roundtrip():
    tok = train_tokenizer(TEXT, 400, kind="wordpiece", bert_normaliser=True)
    f = fertility(tok, TEXT[:3])
    assert f["roundtrip"] < 1.0


def test_unigram_trains():
    tok = train_tokenizer(TEXT, 300, kind="unigram")
    assert tok.get_vocab_size() <= 300 and len(tok.encode(TEXT[0]).ids) > 5
