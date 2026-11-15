from sparrow.tokenizer.bpe import BPETokenizer, merge, pair_counts


def test_pair_counts_and_merge():
    assert pair_counts([1, 2, 1, 2]) == {(1, 2): 2, (2, 1): 1}
    assert merge([1, 2, 1, 2, 3], (1, 2), 9) == [9, 9, 3]
    assert merge([5, 5, 5], (5, 5), 7) == [7, 5]  # left to right, no overlap


def test_round_trip_hostile_text():
    tok = BPETokenizer()
    tok.train("Work order 1 (Leeds). The chiller trips.\n" * 50, vocab_size=300)
    for s in ["", "é", "e\u0301", "3°C – déjà vu", "🔧🔥", "\x00\t\r\n", "a" * 1000]:
        assert tok.decode(tok.encode(s)) == s


def test_merges_shorten_and_save_load(tmp_path):
    text = "the chiller trips; the chiller resets; the chiller trips again"
    tok = BPETokenizer()
    tok.train(text, vocab_size=266)
    assert len(tok.encode(text)) == 31  # the figure quoted in Chapter 3
    tok.save(tmp_path / "t.json")
    again = BPETokenizer.load(tmp_path / "t.json")
    assert again.encode(text) == tok.encode(text)
