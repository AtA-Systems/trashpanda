"""Offline host contract, with fixture prose and readers only."""

import json
import sqlite3
from dataclasses import FrozenInstanceError, replace
from unittest.mock import Mock

import pytest

from scripts import ms7_data
from trashpanda.cognition.readers import NoAnswer, Quote, Source, render
from trashpanda.cognition.wiki import (
    Index,
    Passage,
    always_search,
    answer,
    route,
    words,
)

pytestmark = pytest.mark.unit

LOCAL = Passage("local", "City", "Opened in 1973.", "https://example.org/?oldid=1")
REMOTE = Passage("other", "Opened", "Opened in 1999.", "https://example.org/?oldid=2")
Q = "  When was it OPENED?  "


@pytest.fixture
def index():
    db = Index([REMOTE, LOCAL])
    try:
        yield db
    finally:
        db.close()


def test_pilot_equivalence_and_read_only_snapshot():
    rows = [replace(LOCAL, ref=str(i)) for i in range(8)] + [
        REMOTE,
        replace(REMOTE, ref="unicode", title="Straße", text="Café OR NOT near"),
    ]
    pilot = ms7_data.index_db([(p.title, p.text) for p in rows])
    db = Index(rows.copy())
    try:
        for q in (
            Q,
            '"café"_* OR NOT NEAR(STRASSE)',
            "1973 1973 city",
            "???",
            "absent",
        ):
            tokens = ms7_data.words(q)
            assert words(q) == tokens
            expected = ms7_data.search(pilot, tokens, limit=5)
            hits = db.search(q)
            assert [p for p, _ in hits] == [rows[i] for i in expected]
            scores = [s for _, s in hits]
            assert scores == sorted(scores, reverse=True)
            assert all(s > 0 for s in scores)
        assert [p.ref for p, _ in db.search(Q)] == ["other", "0", "1", "2", "3"]
        assert db.search("city city") == db.search("city")
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            db._db.execute("delete from docs")
    finally:
        pilot.close()
        db.close()


def test_unique_frozen_sources():
    with pytest.raises(FrozenInstanceError):
        LOCAL.ref = "changed"
    with pytest.raises(ValueError, match="Duplicate"):
        Index([LOCAL, replace(REMOTE, ref=LOCAL.ref)])


def test_local_short_circuit(index):
    policy = Mock(return_value=0)
    index.close()
    decision = route(Q, LOCAL, index, policy)
    policy.assert_called_once_with(Q, [(LOCAL, 0.0)], True)
    assert decision.status == "read" and decision.passage == LOCAL
    assert not decision.called and not decision.hits
    assert decision.trace == [{"type": "Read", "ref": LOCAL.ref}]


def test_full_call_then_select(index):
    policy = Mock(side_effect=[1, 1])
    decision = route(Q, LOCAL, index, policy)
    assert decision.called and decision.status == "read" and decision.passage == LOCAL
    assert decision.hits == index.search(Q)
    assert policy.call_count == 2
    policy.assert_called_with(Q, decision.hits, False)
    call, reply, read = json.loads(json.dumps(decision.trace, allow_nan=False))
    assert call == {
        "type": "Call",
        "tool_id": "wikipedia.search",
        "version": 1,
        "args": [0, 1, 2, 3],
        "question": Q,
        "terms": words(Q),
    }
    assert reply == {"type": "Results", "hits": [[p.ref, s] for p, s in decision.hits]}
    assert read == {"type": "Read", "ref": LOCAL.ref}


def test_mandatory_search_decline_and_empty(index):
    policy = Mock(return_value=2)
    decision = route(Q, None, index, policy)
    policy.assert_called_once_with(Q, decision.hits, False)
    assert decision.status == "decline" and decision.passage is None
    assert decision.trace[-1] == {"type": "Decline"}
    empty = route("absent", None, index, policy)
    assert empty.called and empty.status == "empty" and not empty.hits
    assert empty.trace[-1] == {"type": "Empty"}
    assert policy.call_count == 1


@pytest.mark.parametrize("slot", [-1, 3, False, 1.0, "other", None])
def test_invalid_action_is_not_a_retry_or_decline(index, slot):
    policy = Mock(return_value=slot)
    decision = route(Q, None, index, policy)
    assert decision.called and decision.status == "invalid" and decision.passage is None
    assert policy.call_count == 1
    assert decision.trace[-1] == {"type": "Error", "kind": "slot"}


def test_invalid_input_and_policy_failure_do_not_search():
    index = Mock()
    policy = Mock(side_effect=RuntimeError("failed"))
    assert route("  ", LOCAL, index, policy).status == "invalid"
    policy.assert_not_called()
    decision = route(Q, LOCAL, index, policy)
    assert not decision.called and decision.status == "error"
    assert decision.trace[-1]["kind"] == "policy:RuntimeError"
    index.search.assert_not_called()


def test_mutated_candidates_rejected(index):
    def corrupt(q, candidates, local):
        candidates[0] = (replace(REMOTE, text="invented"), 1.0)
        return 0

    decision = route(Q, None, index, corrupt)
    assert decision.status == "invalid" and decision.passage is None
    assert decision.hits == index.search(Q)


@pytest.mark.parametrize(
    "reply",
    [
        None,
        [(REMOTE, float("nan"))],
        [(REMOTE, 0.0)],
        [(REMOTE, 1.0)] * 2,
        [(replace(LOCAL, url=REMOTE.url), 1.0)],
        [(replace(REMOTE, ref=str(i)), 1.0) for i in range(6)],
    ],
)
def test_invalid_results(reply):
    index = Mock()
    index.search.return_value = reply
    decision = route(Q, LOCAL, index, always_search)
    assert decision.called and decision.status == "invalid" and not decision.hits
    json.dumps(decision.trace, allow_nan=False)


def test_failed_attempt_charged_no_local_fallback():
    index = Mock()
    index.search.side_effect = OSError("offline")
    reader = Mock()
    result = answer(Q, LOCAL, index, always_search, reader)
    index.search.assert_called_once_with(Q)
    reader.answer.assert_not_called()
    assert result["status"] == "error"
    assert result["trace"][-1] == {"type": "Error", "kind": "search:OSError"}


@pytest.mark.parametrize("output", [Quote("1999", 10, 14), NoAnswer()])
def test_exact_reader_contract_and_source_swap(index, output):
    reader = Mock(supports_no_answer=True)
    reader.answer.return_value = output
    result = answer(Q, LOCAL, index, always_search, reader)
    reader.answer.assert_called_once_with(REMOTE.text, Q)
    assert result.pop("passage")["text"] == REMOTE.text
    assert result.pop("trace")[-1]["ref"] == REMOTE.ref
    source = Source(REMOTE.ref, REMOTE.url, REMOTE.text)
    assert result == render(source, output, supports_no_answer=True)


@pytest.mark.parametrize("output", [Quote("1973", 10, 14), NoAnswer()])
def test_bad_reader_never_corrected(index, output):
    reader = Mock(supports_no_answer=False)
    reader.answer.return_value = output
    with pytest.raises(ValueError):
        answer(Q, LOCAL, index, always_search, reader)
    reader.answer.assert_called_once_with(REMOTE.text, Q)
