from sparrow.data.dedup import (candidate_probability, estimate, jaccard, MinHasher, near_duplicate_clusters,
                                ngram_index, ngram_overlap, shingles)
from sparrow.data.pipeline import Doc, clean_lines, default_pipeline, fix_mojibake, normalise, quality_reasons, scrub_pii

PROSE = ("The technician isolated power to the rooftop unit and inspected the contactor. "
         "It had pitted contacts and was replaced with a new one from the van stock. ") * 6


def test_mojibake_and_nfc():
    assert fix_mojibake("donâ€™t") == "don\u2019t"
    assert normalise("cafe\u0301  \r\n\r\n\r\nok") == "caf\u00e9\n\nok"


def test_pii_scrub():
    t, n = scrub_pii("Call 0113 496 0000 or mail jo@harrow.example from 10.0.0.12.")
    assert n == 3 and "<EMAIL>" in t and "<PHONE>" in t and "<IP>" in t


def test_line_filter_drops_boilerplate():
    t = clean_lines("Accept cookies to continue.\nHome | About\nThe compressor was replaced on site today.")
    assert t == "The compressor was replaced on site today."


def test_quality_rules():
    assert quality_reasons(PROSE) == []
    assert "word_count" in quality_reasons("Too short.")
    assert "stopwords" in quality_reasons(" ".join(["compressor"] * 60))


def test_pipeline_funnel():
    p = default_pipeline()
    out = p.run([Doc("a", PROSE), Doc("b", "Buy now!!! " * 3)])
    assert [d.id for d in out] == ["a"] and p.funnel[-1]["docs"] == 1


def test_minhash_estimates_jaccard():
    a = shingles(PROSE + " The unit was returned to service after testing.")
    b = shingles(PROSE + " A follow-up visit was booked for next week.")
    mh = MinHasher(256)
    assert abs(estimate(mh.signature(a), mh.signature(b)) - jaccard(a, b)) < 0.1


def test_lsh_clusters_near_duplicates():
    texts = {"x": PROSE, "y": PROSE.replace("van stock", "depot stock"),
             "z": "An entirely different note about an escalator handrail that squeaks at the top landing. " * 5}
    clusters, stats = near_duplicate_clusters(texts, threshold=0.6)
    assert clusters["x"] == clusters["y"] != clusters["z"]
    assert candidate_probability(0.9, 16, 8) > 0.99 and candidate_probability(0.3, 16, 8) < 0.01


def test_ngram_contamination():
    idx = ngram_index([PROSE], n=8)
    assert ngram_overlap("Notes: " + PROSE[:200], idx, n=8) > 0
    assert ngram_overlap("Nothing in common with the evaluation item at all, none whatsoever here.", idx, n=8) == 0
