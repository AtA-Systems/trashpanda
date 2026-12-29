import io

import pytest

from scripts import ms8_mmlu as mmlu

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(("index", "letter", "count"), [(1, "B", 3), (9, "J", 10)])
def test_choice_range(index, letter, count):
    mmlu.validate(
        {
            "question_id": 42,
            "options": ["x"] * count,
            "answer_index": index,
            "answer": letter,
        }
    )


@pytest.mark.parametrize(
    ("index", "letter", "count"),
    [(1, "A", 3), (-1, "J", 10), (3, "D", 3), (0, "A", 2), (0, "A", 11)],
)
def test_reject_bad_choices(index, letter, count):
    with pytest.raises(ValueError, match="question 42"):
        mmlu.validate(
            {
                "question_id": 42,
                "options": ["x"] * count,
                "answer_index": index,
                "answer": letter,
            }
        )


def test_reject_changed_file(monkeypatch):
    pytest.importorskip("pyarrow")
    monkeypatch.setattr(
        mmlu, "urlopen", lambda url, timeout: io.BytesIO(b"wrong revision")
    )
    with pytest.raises(ValueError, match="checksum mismatch"):
        mmlu.load_test()
