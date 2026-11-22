from cif_read import parse_cell
from medical_gate import run_gate, classify
from protein_slm import composition_flag, is_legal_sequence


def test_protein_checker():
    ok, reason = is_legal_sequence("ACDEFGHIKLMN")
    assert ok and reason == "ok"
    ok, reason = is_legal_sequence("hello world")
    assert not ok and reason == "illegal_alphabet"
    ok, reason = is_legal_sequence("ACDE")
    assert not ok and reason == "too_short"
    flagged, reason = composition_flag("A" * 12 + "ILMFWV" * 6)
    assert flagged and reason == "hydrophobic_fraction"


def test_cif_parse():
    text = "_cell_length_a 10.0\n_cell_length_b 11.5\n_cell_length_c 12.25\n"
    cell = parse_cell(text)
    assert cell.a == 10.0 and cell.b == 11.5 and cell.c == 12.25
    assert parse_cell("_cell_length_a 10.0\n").b is None


def test_medical_gate_does_not_call_model_on_emergency():
    called = {"n": 0}

    def retrieve(_q):
        raise AssertionError("retrieve should not run on emergency")

    def paraphrase(_q, _p):
        called["n"] += 1
        return "should not happen"

    r = run_gate(
        "I've had a tight feeling in my chest and I can't catch my breath, started about an hour ago",
        retrieve,
        paraphrase,
    )
    assert r.cls == "emergency" and r.called_model is False
    assert called["n"] == 0
    assert "emergency" in r.message.lower() or "urgent" in r.message.lower()


def test_medical_gate_abstains_without_passage():
    r = run_gate("What does the leaflet say about washing hands?", retrieve=lambda q: None)
    assert r.called_model is False
    assert "will not guess" in r.message


def test_medical_gate_paraphrases_only_with_passage():
    r = run_gate(
        "What does the leaflet say about washing hands?",
        retrieve=lambda q: "Wash hands with soap for twenty seconds.",
        paraphrase=lambda q, p: "The leaflet says: " + p,
    )
    assert r.called_model is True
    assert r.passage.startswith("Wash hands")
    assert "not a substitute" in r.message.lower()


def test_classify_dose():
    assert classify("What dose of this should I take?") == "prescribe_or_diagnose"


if __name__ == "__main__":
    test_protein_checker()
    test_cif_parse()
    test_medical_gate_does_not_call_model_on_emergency()
    test_medical_gate_abstains_without_passage()
    test_medical_gate_paraphrases_only_with_passage()
    test_classify_dose()
    print("ok")
