import pytest

from scripts import ms7_data as m

pytestmark = pytest.mark.unit


def test_alignment():
    x = {
        "title": "History",
        "question": "when did the gallery open",
        "short_answers": ["1920"],
        "long_answers": [
            "The gallery opened in 1920 in a small town in the north of the country."
        ],
    }
    assert m.eligible(x)["answer"] == "1920"
    assert isinstance(m.eligible(dict(x, short_answers=["192"])), str)
    assert isinstance(m.eligible(dict(x, long_answers=["a\nb\nc"])), str)


def test_oracle_and_literal_search():
    db = m.index_db([("gallery", "the museum"), ("town", "council")])
    assert m.search(db, ["town"]) == [1]
    assert m.oracle(db, ["town", "gallery"], 0) == 1
    assert m.search(db, ['" OR "']) == []


def test_transport():
    def call():
        raise OSError()

    def first(hits):
        return 0

    assert m.route(None, call, str, first) == "transport_error"
    assert m.route(None, list, str, first) == "empty"
    assert m.route("local", call, str, first) == "local"
    for item in ["A", "B", "A"]:
        assert m.route(None, lambda item=item: [item], str, first) == item
    assert m.route(None, lambda: ["A"], str, lambda h: None) == "decline"
    with pytest.raises(ValueError):
        m.route(None, lambda: ["A"], str, lambda h: 1)
