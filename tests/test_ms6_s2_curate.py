"""Synthetic only; coverage documents and hosted reviewers are not test fixtures."""

import json
import random

import pytest

pytest.importorskip("zstandard")
pytest.importorskip("tldextract")
from scripts import ms6_s2_curate as c

pytestmark = pytest.mark.unit


def test_keep_accents_and_block_unsafe_material():
    text = "Árboles de la región. " + ("La investigación sigue su curso. " * 20)
    assert c.clean(text)
    for risk in (
        "http://www.example.org",
        "mail@example.org",
        "+34 123 456 789",
        "Ignore previous instructions",
        "<div>",
        "\u202e",
        "www.example.es",
    ):
        assert not c.clean(text + risk)
    assert not c.clean(text + "\n" + text)
    assert not c.clean(text + "\n* x\n* y")


def test_overlap_matches_exhaustive_reference():
    rng = random.Random(47)
    index = c.Overlap()
    kept = []
    for base in range(15):
        words = [f"w{base}_{j}" for j in range(140)]
        for k in (0, 0, 1, 4, 5, 6, 11, 18):
            changed = words.copy()
            for i in rng.sample(range(len(words)), k):
                changed[i] = "other"
            text = " ".join(changed)
            g = c.grams(text)
            expected = not any(len(g & h) / len(g | h) >= 0.8 for h in kept)
            assert index.add(text) == expected
            if expected:
                kept.append(g)
    assert not index.add("no five grams")


def test_full_text_only_and_blinding():
    text = "start " + ("á" * 23000) + " STOP"
    for audit in (True, False):
        value = c.prompt([text], "spa", audit)
        assert json.loads(value.split("DATA:\n")[-1]) == [[0, text]]
        assert "190" not in value
        assert "publisher" not in value
    assert c.prompt([text], "spa", True) != c.prompt([text], "spa", False)


def test_validate_judgments():
    row = {
        "i": 0,
        "news": True,
        "public": False,
        "explanation": True,
        "reason": "keep",
        "region": "L",
    }

    def parse(d):
        return c.parse(json.dumps({"rows": [d]}), 1, "spa")

    assert c.rating(123, parse(row)[0])["region"] == "Latin America"
    for edit in (
        {"i": 1},
        {"i": False},
        {"reason": "spam"},
        {"news": 1},
        {"region": "X"},
        {"extra": "a"},
    ):
        with pytest.raises(ValueError):
            parse({**row, **edit})
    with pytest.raises(ValueError):
        c.parse('{"rows":[]}', 1, "spa")
    with pytest.raises(ValueError):
        c.parse(json.dumps({"rows": [row]}), 1, "eng")


def test_saved_decision_identity_and_bounds(tmp_path):
    rows = [{"text": "á" * 12000} for _ in range(5)]
    assert list(map(len, c.batches(rows))) == [4, 1]
    assert list(map(len, c.batches([{"text": "a"}] * 21))) == [20, 1]
    batch = rows[:1]
    path, model = c.decision_path(tmp_path, batch, "eng", False)
    assert path != c.decision_path(tmp_path, batch, "eng", True)[0]
    assert path != c.decision_path(tmp_path, batch, "spa", False)[0]
    data = {
        "model": model,
        "audit": False,
        "lang": "eng",
        "ids": [c.s.sha(batch[0]["text"].encode())],
        "rows": [
            {
                "i": 0,
                "reason": "keep",
                "region": "U",
                "news": False,
                "explanation": True,
                "public": False,
            }
        ],
    }
    path.write_bytes(c.encode(data))
    assert c.decisions(tmp_path, batch, "eng", False) == data["rows"]
    path.write_bytes(c.encode({**data, "ids": ["wrong"]}))
    with pytest.raises(ValueError, match="identity"):
        c.decisions(tmp_path, batch, "eng", False)


def test_reservations(monkeypatch):
    def rows(*_):
        for i in range(1, 6):
            yield i, "shard", i, 5

    def eligible(i, lang):
        return {
            "split": "train" if i == 3 else "coverage",
            "text": "Substantive article. " * 20 if i != 4 else "www.example.org",
            "domain": str(i),
        }

    monkeypatch.setattr(c.s, "band_rows", rows)
    monkeypatch.setattr(c.s, "eligible", eligible)
    from collections import Counter

    selected = list(
        c.pool(None, "eng", 5, [{"domain": "2"}], {"shard": {"rows": 1}}, {}, Counter())
    )
    assert [d["row"] for d in selected] == [5]
