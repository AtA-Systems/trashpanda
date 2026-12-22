"""Synthetic rejection replay at the transport and scalar endpoint boundaries."""
from copy import deepcopy
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from scripts import ms5e1_endpoint as ep, ms5e1_fixtures as fx, ms5e1_report as audit
from scripts.lookup_audit import check_transport
from trashpanda.cognition.lookup import Finish, Lookup, execute


@pytest.fixture
def fixture(monkeypatch):
    labels = audit.run.pinned('ms5e0b')['plan']['labels']
    codec = audit.Codec(len(labels))
    model = SimpleNamespace(labels=labels, codec=codec)
    row = fx.cases()[0]
    query = fx.b.parent.query(row['key'])
    grid = torch.zeros(1, 8, 8, dtype=torch.long)
    grid[0, -1] = torch.tensor([labels.index(x) for x in query])
    event = codec.events(grid)
    monkeypatch.setattr(ep, 'inputs', lambda *args: {})
    monkeypatch.setattr(ep, 'encode', lambda *args: event)
    monkeypatch.setattr(ep, 'terminal', Mock(side_effect=AssertionError('unexpected decoding')))
    return model, row, event, Lookup(*grid[0, -1, 2:4].tolist())


@pytest.mark.parametrize('error', ['invalid_domain', 'invalid_events'])
def test_preflight_rejection(fixture, error):
    model, row, event, key = fixture
    domain = ep.domain(model.labels)
    step, source = Mock(), Mock()
    tr = execute(None if error == 'invalid_events' else event, step, source,
                 None if error == 'invalid_domain' else domain)
    assert tr['error'] == error and not check_transport(tr, domain)
    step.assert_not_called()
    source.assert_not_called()
    with pytest.raises(ValueError, match='cost'):
        check_transport(dict(tr, core_calls=1), domain)


@pytest.mark.parametrize('error', ['invalid_lookup', 'invalid_action', 'mutated_events', 'core_error',
                                   'invalid_answer', 'repeated_lookup', 'invalid_response', 'source_error'])
@pytest.mark.parametrize('second', [False, True])
def test_failed_transitions(fixture, error, second):
    model, row, event, key = fixture
    source = fx.source(row, model.labels)
    if error in ('source_error', 'invalid_response'):
        fault = Mock(version=source.version, return_value=object())
        if error == 'source_error':
            fault.side_effect = RuntimeError()
        source = fault
    attempt = second or error in ('source_error', 'invalid_response', 'repeated_lookup')

    def policy(wire, state):
        if attempt and isinstance(state, ep.Initial):
            return key
        if error == 'mutated_events':
            wire.values.zero_()
        if error == 'core_error':
            raise RuntimeError()
        return {'invalid_lookup': Lookup(-1, key.color_id) if second else Lookup(False, 1),
                'invalid_answer': Finish(()), 'repeated_lookup': key}.get(error)

    tr = ep.run(model, None, policy, source, None, 'test', 'en')
    assert tr['error'] == error and tr['lookups'] == int(attempt)
    text = audit.transition(json.loads(json.dumps(tr)), row, model.labels, model.codec, None)
    assert text == {'en': None, 'es': None}
    checks = audit.scored(tr, text, row, model.labels)
    assert not checks['accepted'] and not checks['meaning']
    for change in (dict(outputs={}), dict(core_calls=tr['core_calls']+1), dict(lookups=1-tr['lookups'])):
        with pytest.raises(ValueError):
            audit.transition(dict(tr, **change), row, model.labels, model.codec, None)


@pytest.mark.parametrize('oov', [-1, 118])
@pytest.mark.parametrize('second', [False, True])
def test_suffix_never_silently_succeeds(fixture, oov, second):
    model, row, event, key = fixture
    source = fx.source(row, model.labels)
    ids = (model.labels.index(row['target']), 1, oov, 0, 0)
    def policy(wire, state):
        return key if second and isinstance(state, ep.Initial) else Finish(ids)
    trace = ep.run(model, None, policy, source, None, 'test', 'en')
    assert trace['error'] == 'invalid_answer' and trace['answer'] is trace['outputs'] is None
    assert trace['core_calls'] == 1+second and trace['lookups'] == int(second)
    assert trace['actions'][-1]['ids'] == list(ids)
    assert not any(audit.transition(trace, row, model.labels, model.codec, None).values())
    with pytest.raises(ValueError, match='invalid finish'):
        audit.transition(dict(trace, error=None), row, model.labels, model.codec, None)
    bad = deepcopy(trace)
    bad['actions'][-1]['ids'][2] = 0
    with pytest.raises(ValueError, match='terminal status'):
        audit.transition(bad, row, model.labels, model.codec, None)
