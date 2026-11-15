"""Tests for Fieldnote's extraction task (Chapter 8) and the chat-template check."""
import importlib.util
import sys
from pathlib import Path

import pytest

from fieldnote.messages import FIELDS, make_messages, parse_record, score

ROOT = Path(__file__).resolve().parents[1]


def test_messages_are_deterministic_and_complete():
    a, b = make_messages(10, seed=3), make_messages(10, seed=3)
    assert a == b
    for m in a:
        assert set(m["truth"]) == set(FIELDS)
        assert m["truth"]["fault_code"] in m["text"]
        assert isinstance(m["truth"]["minutes"], int)


def test_parse_and_score():
    truth = make_messages(1)[0]["truth"]
    good = parse_record("Sure: " + __import__("json").dumps(truth))
    assert all(score(good, truth).values())
    assert parse_record("{not json}") is None
    assert not any(score(None, truth).values())
    wrong = dict(truth, minutes=str(truth["minutes"] + 1))
    assert score(wrong, truth)["minutes"] is False


def _lab_templates():
    path = ROOT / "labs/ch08-how-a-model-chooses-its-next-word/lab_chat_template.py"
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("lab_chat_template", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.TEMPLATES


def test_chatml_wrapper_matches_the_models_own_template():
    """The hand-written wrapper used in Lab 8b must equal what the tokenizer's template renders."""
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
    except Exception:
        pytest.skip("Qwen3 tokenizer not cached")
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
    assert rendered == _lab_templates()["Qwen3 template (ChatML)"].format(s="S", u="U")


def test_typed_markers_are_neutralised_with_split_special_tokens():
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B", local_files_only=True)
    except Exception:
        pytest.skip("Qwen3 tokenizer not cached")
    end = tok.convert_tokens_to_ids("<|im_end|>")
    assert end not in tok("<|im_end|>", split_special_tokens=True).input_ids
