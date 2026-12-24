from contextlib import closing
from random import Random

import pytest

from scripts import ms7_data as m
from scripts.ms7_rank import rank

pytestmark = pytest.mark.unit


def reference(db, question, positive=None):
    tokens = m.words(question)
    ids = m.search(db, tokens)
    scores = {}
    if tokens:
        expr = " OR ".join(f'"{w}"' for w in dict.fromkeys(tokens))
        scores = dict(
            db.execute(
                "select rowid,-bm25(docs,2.0,1.0) from docs where docs match ?", (expr,)
            )
        )
    if positive is not None and positive not in ids:
        ids.append(positive)
    return [(i, scores.get(i, 0.0)) for i in ids]


def test_top20_ties_and_support():
    passages = [("same", "same body")] * 27 + [("", "different")]
    questions = ["same", "same", "same", "different", "", "absent"]
    positives = [25, 19, 27, 0, 0, 27]
    plain = rank(passages, questions)
    supported = rank(passages, questions, positives)
    assert [i for i, _ in plain[0]] == list(range(20))
    assert supported[0] == plain[0] + [(25, plain[0][0][1])]
    assert supported[1] == plain[1]
    assert supported[2] == plain[2] + [(27, 0.0)]
    with closing(m.index_db(passages)) as db:
        assert plain == [reference(db, q) for q in questions]
        assert supported == [reference(db, q, p) for q, p in zip(questions, positives)]


def test_sqlite_score_and_order_parity():
    rng = Random(789)
    vocab = [
        "the",
        "café",
        "cafe",
        "CAFE",
        "Straße",
        "strasse",
        "東京",
        "don't",
        "a_b",
        "12",
        "or",
        "α",
        "beta",
    ]

    def text(n):
        return " ".join(rng.choices(vocab, k=n))

    passages = [(text(rng.randrange(5)), text(rng.randrange(25))) for _ in range(100)]
    passages += [("", ""), ("rare", "the"), ("the", "rare"), ("rare rare", "")]
    questions = ["rare", "CAFE café cafe", "the the the", "Straße", "...", "a_b"]
    questions += [text(rng.randrange(1, 12)) for _ in range(100)]
    positives = [rng.randrange(len(passages)) for _ in questions]
    actual = rank(passages, questions, positives)
    with closing(m.index_db(passages)) as db:
        for hits, question, positive in zip(actual, questions, positives):
            assert hits == reference(db, question, positive), question


def test_half_frequency_and_empty_docs():
    passages = [("half", ""), ("", "half"), ("", ""), ("", "")]
    with closing(m.index_db(passages)) as db:
        expected = reference(db, "half")
    assert rank(passages, ["half"]) == [expected]
    assert expected[0][1] > expected[1][1] > 0


def test_empty_and_bad_supports():
    assert rank([], ["a"]) == [[]]
    assert rank([("", "")], []) == []
    assert rank([("", "")], ["a", ""]) == [[], []]
    for bad in ([], [-1], [1]):
        with pytest.raises(ValueError):
            rank([("", "")], ["a"], bad)
