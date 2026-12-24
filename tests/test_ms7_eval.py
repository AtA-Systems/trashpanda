import pytest

from scripts.ms7_eval import offline, read_one, requests, variant
from trashpanda.cognition.readers import Quote
from trashpanda.cognition.wiki import Index, Passage, always_search

pytestmark = pytest.mark.unit


def test_store_change_and_removal():
    docs = {
        k: Passage(k, "Alpha", v, "https://example.org/" + k)
        for k, v in zip("abc", ["seven", "elsewhere", "eight"], strict=True)
    }
    case = {"ref": "a", "local": "b", "other": "c", "question": "Alpha?"}
    panel = {"cases": [case], "order": ["a", "b"]}
    assert variant(panel["order"], case, "changed") == ["c", "b"]
    index = Index([docs["a"], docs["b"]])
    rows = list(requests(panel, docs, index, always_search, "bm25"))
    index.close()
    assert len(rows) == 5 and rows[3]["hits"] == ["b"] and rows[4]["hits"] == ["c", "b"]
    assert all(r["called"] for r in rows)


def test_cache_rebind():
    class Reader:
        reader_id = "demo"
        supports_no_answer = False

        def answer(self, passage, question):
            return Quote("Seven", 0, 5)

    docs = {
        k: Passage(k, "Test", "Seven years", "https://example.org/" + k) for k in "ab"
    }
    cache = {}
    for i, k in enumerate("ab"):
        r = read_one({"selected": k}, Reader(), "How long?", docs, cache)
        assert r["cached"] == bool(i) and r["citation"]["source_id"] == k
    with pytest.raises(PermissionError):
        offline("socket.connect", ())
