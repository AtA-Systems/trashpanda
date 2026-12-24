"""Contract tests and optional, local-weight smoke tests on throwaway text only."""

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from trashpanda.cognition import reader_models as models
from trashpanda.cognition.readers import NoAnswer, Quote, Source, cite, render

ROOT = Path(__file__).resolve().parents[1]
DOC = Source("a", "https://example.org/a", "Café 🐾: 12 MW, then 12 MW.")
INDEX = DOC.passage.rindex("12 MW")


def fake(result, capability=True):
    return SimpleNamespace(
        answer=Mock(return_value=result), supports_no_answer=capability
    )


@pytest.mark.unit
def test_contract():
    reader = fake(Quote("12 MW", INDEX, INDEX + 5))
    view = cite(reader, DOC, "New capacity?")
    reader.answer.assert_called_once_with(DOC.passage, "New capacity?")
    assert view["citation"]["start"] == INDEX and view["citation"]["source_id"] == "a"
    assert len(view["citation"]["sha256"]) == 64
    assert cite(fake(NoAnswer()), DOC, "Unknown?") == {
        "status": "no_answer",
        "message": "No answer returned",
    }
    failure = fake(None)
    failure.answer.side_effect = RuntimeError("reader failed")
    with pytest.raises(RuntimeError, match="reader failed"):
        cite(failure, DOC, "New capacity?")
    with pytest.raises(ValueError):
        cite(reader, DOC, "  ")


@pytest.mark.unit
@pytest.mark.parametrize(
    "result",
    [
        NoAnswer(),
        None,
        "",
        Quote("Café", 0, 200),
        Quote("Café", -1, 4),
        Quote("Café", False, 4),
        Quote("", 0, 0),
        Quote(" ", 4, 5),
        Quote("café", 0, 4),
        Quote("12 MW", INDEX + 1, INDEX + 6),
    ],
)
def test_invalid_output_is_not_abstention(result):
    with pytest.raises((TypeError, ValueError)):
        render(DOC, result, supports_no_answer=False)


@pytest.mark.unit
def test_pins_and_fail_closed(tmp_path):
    reports = ROOT / "reports/cognition"
    mini = json.loads((reports / "COG-EXP-020S2D-inputs.json").read_bytes())["mini"][
        "files"
    ]
    dp = json.loads((reports / "COG-EXP-020S2I-inputs.json").read_bytes())
    assert models.PINS["minilm"] == {k: mini[k] for k in models.PINS["minilm"]}
    assert models.PINS["densephrases"] == {
        k: s for p in dp.values() for k, s in p["files"].items()
    }
    for name in models.PINS:
        (tmp_path / name).mkdir()
        (tmp_path / name / "config.json").write_text("corrupt")
        with pytest.raises(ValueError, match="Wrong"):
            models.load_reader(name, tmp_path)
    with pytest.raises(ValueError, match="Unknown"):
        models.load_reader("../other", tmp_path)


@pytest.mark.unit
def test_span_rules():
    offsets = [[0, 1], [1, 2], [2, 3]]
    assert models._span("abc", offsets, [1, 1, 1], [1, 1, 1], 3) == Quote("a", 0, 1)
    assert models._span("abc", offsets, [2, 0, 0], [0, 0, 1], 2) == Quote("a", 0, 1)
    assert models._span("abc", offsets, [2, 0, 0], [0, 0, 1], 3, null=3) == NoAnswer()
    with pytest.raises(ValueError):
        models._span("abc", offsets, [2, float("nan"), 0], [0, 0, 1], 3)


@pytest.mark.unit
def test_single_entry_cache_and_offsets(monkeypatch):
    def tokens(tok, text):
        index = text.rindex("12 MW") if "12 MW" in text else 0
        return {}, [0], [(index, index + 5)]

    monkeypatch.setattr(models, "_tokens", tokens)
    output = SimpleNamespace(last_hidden_state=torch.ones(1, 1, 8))
    phrase = Mock(return_value=output)
    question = Mock(return_value=output)
    reader = models._DensePhrases(None, phrase, question, question)
    for text in [DOC.passage, DOC.passage, "New: 12 MW", DOC.passage]:
        assert reader.answer(text, "Which?").start == text.rindex("12 MW")
    assert (
        phrase.call_count == 3 and question.call_count == 8 and reader.cache_bytes == 32
    )


@pytest.mark.acceptance
@pytest.mark.parametrize("name", models.PINS)
def test_pinned_readers_on_development_fixture(name):
    root = os.getenv("TRASHPANDA_READER_MODELS")
    if not root:
        pytest.skip("Set TRASHPANDA_READER_MODELS for pinned offline fixture checks")
    reader = models.load_reader(name, root)
    docs = json.loads((ROOT / "examples/reader-swap.json").read_bytes())
    for doc in docs:
        text = doc["passage"]
        year = "2019" if doc["source_id"] == "demo-b" else "2007"
        pos = text.rindex(year)
        assert reader.answer(text, doc["questions"][0]) == Quote(year, pos, pos + 4)
    with pytest.raises(ValueError, match="truncate"):
        reader.answer("oversize " * 600, "What changed?")
