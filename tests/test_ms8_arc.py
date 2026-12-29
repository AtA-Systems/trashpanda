import hashlib
import io
import json
import os
from urllib.request import urlopen

import pytest

from scripts import ms8_arc as arc
from scripts import ms8_choice as choice
from scripts.ms8_aime import MODELS


def raw(key="q", labels="123", answer="2"):
    return {
        "id": key,
        "question": "Which?",
        "choices": {"label": list(labels), "text": list("vwxyz"[: len(labels)])},
        "answerKey": answer,
    }


def test_choice_compatibility(monkeypatch):
    source = [raw(), raw("a", "ABCDE", "E")]
    monkeypatch.setattr(arc, "load_test", lambda: source)
    monkeypatch.setattr(arc, "N", 2)
    rows = arc.items()
    assert [r["question_id"] for r in rows] == ["q", "a"]
    assert [r["answer_index"] for r in rows] == [1, 4]
    assert (
        choice.prompt(rows[0])
        == "Choose the best answer.\nWhich?\nA. v\nB. w\nC. x\nAnswer:"
    )
    solved, result = choice.evaluate(
        [{"id": "a", "scores": [0, 0, 0, 0, 1]}, {"id": "q", "scores": [0, 1, 0]}], rows
    )
    assert solved == {"q": 1, "a": 1}
    assert result["categories"] == {"ARC-Challenge": [2, 2]}


@pytest.mark.parametrize("source", [[raw()], [raw(), raw()]])
def test_incomplete_or_duplicate(monkeypatch, source):
    monkeypatch.setattr(arc, "load_test", lambda: source)
    monkeypatch.setattr(arc, "N", 2)
    with pytest.raises(ValueError, match="IDs"):
        arc.items()


@pytest.mark.parametrize(
    "row",
    [
        raw(labels="12"),
        raw(labels="122"),
        raw(answer="B"),
        raw(key=""),
        {**raw(), "question": " "},
        {**raw(), "choices": {"label": list("123"), "text": ["a", "b", "c", "d"]}},
        {**raw(), "choices": {"label": list("123"), "text": ["a", "b", None]}},
    ],
)
def test_invalid_row(row):
    with pytest.raises(ValueError):
        arc._normalize(row)


def test_checksum_before_decode(monkeypatch):
    monkeypatch.setattr(arc, "urlopen", lambda url, timeout: io.BytesIO(b"changed"))
    with pytest.raises(ValueError, match="checksum"):
        arc.items()


@pytest.mark.skipif(
    os.getenv("MS8_ARC_ONLINE") != "1", reason="requires public downloads"
)
def test_pinned_inputs():
    import tokenizers

    assert tokenizers.__version__ == "0.22.2"
    repo, revision = MODELS["I"]
    url = f"https://huggingface.co/{repo}/resolve/{revision}/tokenizer.json"
    with urlopen(url, timeout=60) as response:
        tok = tokenizers.Tokenizer.from_str(response.read().decode())

    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids

    assert [encode(" " + c) for c in choice.LETTERS] == [[i] for i in choice.LETTER_IDS]
    examples = [
        (encode(choice.prompt(row)), str(row["question_id"]), len(row["options"]))
        for row in arc.items()
    ]
    payload = json.dumps(examples, separators=(",", ":")).encode()
    assert hashlib.sha256(payload).hexdigest() == arc.INPUT_SHA
    assert sum(len(ids) for ids, _, _ in examples) == arc.TOTAL_TOKENS


def test_select_arc(monkeypatch):
    monkeypatch.setattr(arc, "items", lambda: ["arc"])
    panel, rows = choice.select("arc")
    assert rows == ["arc"]
    assert panel.test_sha == arc.TEST_SHA256 and panel.tokens == 79940
    assert panel.input_sha == arc.INPUT_SHA != choice.INPUT_SHA
    with pytest.raises(ValueError):
        choice.select("unknown")
