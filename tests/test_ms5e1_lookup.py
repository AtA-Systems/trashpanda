"""Scripted transport only: synthetic wires, no inference or semantic evaluator."""
import json
from dataclasses import FrozenInstanceError
from unittest.mock import Mock

import pytest
import torch

from trashpanda.cognition.interfaces import Slots
from trashpanda.cognition.lookup import Domain, Finish, Hit, Initial, Legacy, Lookup, MapSource, Miss, execute


DOMAIN = Domain(frozenset({2, 3}), frozenset({4, 5}), frozenset({6, 7}), 12)
REQUEST = Lookup(2, 4)
ANSWER = Finish((7, 1, 0, 0, 0))
BLANK = Finish((1, 0, 0, 0, 0))
CALL = {'kind': 'lookup', 'object': 2, 'color': 4}
DONE = {'kind': 'finish', 'ids': [7, 1, 0, 0, 0]}


@pytest.fixture
def events():
    # Seven facts (including a positive and negative with identical key/room)
    # and a question. Each pair of categorical fields occupies one slot.
    ids = torch.tensor([[8, 0, obj, color, 0, room, sign, 0] for obj, color, room, sign in (
        (2, 4, 6, 9), (2, 4, 6, 10), (3, 4, 7, 9), (3, 5, 7, 10),
        (2, 5, 6, 9), (3, 5, 6, 9), (2, 5, 7, 10), (2, 4, 0, 0))])
    values = torch.nn.functional.one_hot(ids, 128).float()
    values[ids == 0] = 0
    return Slots(values.reshape(1, 32, 256), torch.ones(1, 32, dtype=torch.bool))


def raw(wire):
    return wire.values.numpy().tobytes(), wire.valid.numpy().tobytes()


def check(trace, calls, lookups, error=None):
    assert json.loads(json.dumps(trace, allow_nan=False)) == trace
    assert set(trace) == {'actions', 'responses', 'core_calls', 'lookups', 'error'}
    assert (trace['core_calls'], trace['lookups'], trace['error']) == (calls, lookups, error)


@pytest.mark.parametrize('response,logged', [
    (Hit(2, 4, 6), {'kind': 'hit', 'object': 2, 'color': 4, 'room': 6}),
    (Hit(2, 4, 7), {'kind': 'hit', 'object': 2, 'color': 4, 'room': 7}),
    (Hit(3, 4, 6), {'kind': 'hit', 'object': 3, 'color': 4, 'room': 6}),
    (Hit(2, 5, 6), {'kind': 'hit', 'object': 2, 'color': 5, 'room': 6}),
    (Miss(), {'kind': 'miss'}),
])
def test_full_wire_separate_return_state(events, response, logged):
    before = raw(events)
    observed = []

    def step(wire, state):
        observed.append((raw(wire), state))
        return REQUEST if len(observed) == 1 else ANSWER

    source = Mock(return_value=response)
    trace = execute(events, step, source, DOMAIN)
    check(trace, 2, 1)
    assert observed == [(before, Initial()), (before, response)]
    assert raw(events) == before
    source.assert_called_once_with(REQUEST)
    assert trace['actions'] == [CALL, DONE]
    assert trace['responses'] == [logged]


@pytest.mark.parametrize('request_key', [Lookup(3, 4), Lookup(2, 5), Lookup(3, 5)])
def test_wrong_valid_arguments_never_repaired(events, request_key):
    source = Mock(wraps=MapSource('v1', {(2, 4): 7, (request_key.object_id, request_key.color_id): 6}))
    step = Mock(side_effect=[request_key, ANSWER])
    trace = execute(events, step, source, DOMAIN)
    check(trace, 2, 1)
    source.assert_called_once_with(request_key)
    assert step.call_args.args[1] == Hit(request_key.object_id, request_key.color_id, 6)
    assert trace['actions'] == [{'kind': 'lookup', 'object': request_key.object_id,
                                 'color': request_key.color_id}, DONE]


@pytest.mark.parametrize('answer,error', [(ANSWER, None), (BLANK, 'invalid_answer')])
def test_hit_cannot_replace_wrong_or_blank_terminal(events, answer, error):
    source = Mock(return_value=Hit(2, 4, 6))
    trace = execute(events, Mock(side_effect=[REQUEST, answer]), source, DOMAIN)
    check(trace, 2, 1, error)
    source.assert_called_once_with(REQUEST)
    assert trace['actions'] == [CALL, {'kind': 'finish', 'ids': list(answer.answer_ids)}]


def test_direct_finish_is_store_independent(events):
    for source in (Mock(return_value=Hit(2, 4, 6)), Mock(side_effect=RuntimeError)):
        trace = execute(events, lambda *_: ANSWER, source, DOMAIN)
        source.assert_not_called()
        check(trace, 1, 0)
        assert trace['actions'] == [DONE] and trace['responses'] == []


def test_alternating_versions_no_cache_or_state_leak(events):
    step = Mock(side_effect=[REQUEST, ANSWER] * 4)
    for n, room in enumerate((6, None, 7, 6)):
        source = Mock(wraps=MapSource(str(n), {} if room is None else {(2, 4): room}))
        trace = execute(events, step, source, DOMAIN)
        check(trace, 2, 1)
        source.assert_called_once_with(REQUEST)
        assert step.call_args_list[-2].args[1] == Initial()
        assert step.call_args.args[1] == (Miss() if room is None else Hit(2, 4, room))
        trace['actions'][0]['object'] = 99
        trace['responses'].clear()


@pytest.mark.parametrize('response', [Miss(), Hit(2, 4, 6)])
@pytest.mark.parametrize('again,error', [
    (REQUEST, 'repeated_lookup'), (Lookup(3, 5), 'repeated_lookup'),
    (Lookup(4, 2), 'invalid_lookup'), (Lookup(False, 4), 'invalid_lookup'),
    (Initial(), 'invalid_action'), (RuntimeError(), 'core_error'),
])
def test_no_second_dispatch_even_for_invalid_repeat(events, response, again, error):
    source = Mock(return_value=response)
    step = Mock(side_effect=[REQUEST, again, ANSWER])
    trace = execute(events, step, source, DOMAIN)
    check(trace, 2, 1, error)
    source.assert_called_once_with(REQUEST)
    assert step.call_count == 2
    if error == 'repeated_lookup':
        assert trace['actions'][1] == {'kind': 'lookup', 'object': again.object_id, 'color': again.color_id}


@pytest.mark.parametrize('action,error', [
    (None, 'invalid_action'), (Miss(), 'invalid_action'), (Hit(2, 4, 6), 'invalid_action'),
    (CALL, 'invalid_action'), (RuntimeError(), 'core_error'),
    (object.__new__(Finish), 'invalid_answer'), (object.__new__(Lookup), 'invalid_lookup'),
    *((Lookup(*args), 'invalid_lookup') for args in (
        (4, 2), (2, 6), (0, 4), (2, 1), (12, 4), (2, -1), (2., 4), (2, True), ([], 4), (2, '4'))),
    *((Finish(ids), 'invalid_answer') for ids in (
        (), (2, 1), (2, 1, 0, 0, 0, 0), [2, 1, 0, 0, 0], (True, 1, 0, 0, 0),
        (2, 1, 0, 0, 0.), (2, 1, None, 0, 0), (1, 2, 3, 4, 5), (0, 1, 0, 0, 0),
        (2, 0, 1, 0, 0), (-1, 1, 0, 0, 0), (12, 1, 0, 0, 0), (2, 3, 4, 5, 6))),
])
def test_malformed_first_action(events, action, error):
    source = Mock()
    check(execute(events, Mock(side_effect=[action]), source, DOMAIN), 1, 0, error)
    source.assert_not_called()


@pytest.mark.parametrize('bad', [-1, DOMAIN.concepts, 999])
@pytest.mark.parametrize('position', [2, 3, 4])
def test_oov_suffix_rejected_even_after_end(events, bad, position):
    ids = list(ANSWER.answer_ids)
    ids[position] = bad
    source = Mock()
    trace = execute(events, lambda *_: Finish(tuple(ids)), source, DOMAIN)
    check(trace, 1, 0, 'invalid_answer')
    assert trace['actions'] == [{'kind': 'finish', 'ids': ids}]
    source.assert_not_called()


@pytest.mark.parametrize('ids', [(2, 1, 3, 4, 0), (11, 1, 1, 0, 1), (2, 3, 4, 5, 1)])
def test_in_domain_suffix_retained_not_interpreted(events, ids):
    trace = execute(events, lambda *_: Finish(ids), Mock(), DOMAIN)
    check(trace, 1, 0)
    assert trace['actions'] == [{'kind': 'finish', 'ids': list(ids)}]


@pytest.mark.parametrize('result', [
    RuntimeError(), None, Initial(), REQUEST, ANSWER, {'kind': 'miss'}, 6, object.__new__(Hit),
    Hit(4, 2, 6), Hit(0, 4, 6), Hit(2, 1, 6), Hit(2, 4, 0), Hit(2, 4, 12),
    Hit(2, 4, 4), Hit(2., 4, 6), Hit(2, [], 6), Hit(2, 4, 6.), Hit(2, 4, False),
])
def test_failed_source_charged_no_reentry(events, result):
    source, step = Mock(side_effect=[result]), Mock(return_value=REQUEST)
    trace = execute(events, step, source, DOMAIN)
    check(trace, 1, 1, 'source_error' if isinstance(result, Exception) else 'invalid_response')
    assert trace['actions'] == [CALL] and not trace['responses']
    source.assert_called_once_with(REQUEST)
    step.assert_called_once()


def test_immutable_map_and_payloads():
    records = {(2, 4): 6}
    source = MapSource('v1', records)
    records.clear()
    assert source(REQUEST) == Hit(2, 4, 6)
    assert source(Lookup(2, 5)) == Miss()
    with pytest.raises(TypeError):
        source.records[2, 4] = 7
    with pytest.raises(FrozenInstanceError):
        source.version = 'v2'
    with pytest.raises(FrozenInstanceError):
        REQUEST.color_id = 5
    with pytest.raises(ValueError):
        source(Lookup(2., 4))
    for version, mapping in [(' ', {}), (1, {}), ('v', {(2,): 6}), ('v', {(2, 4): True})]:
        with pytest.raises(ValueError):
            MapSource(version, mapping)
    for bank in ({2}, frozenset({True}), frozenset({0}), frozenset({12})):
        with pytest.raises(ValueError):
            Domain(bank, DOMAIN.colors, DOMAIN.rooms, 12)


def test_bad_inputs_rejected_before_invocation(events):
    x, m = events.values, events.valid
    partial = m.clone()
    partial[0, 0] = False
    step, source = Mock(), Mock()
    for bad in (None, x, Slots(x.long(), m), Slots(x, m.float()), Slots(x, partial),
                Slots(x, ~m), Slots(x, m[:, :-1]), Slots(x[:, :-1], m[:, :-1]),
                Slots(x[:, :, :-1], m), Slots(x.repeat(2, 1, 1), m.repeat(2, 1)),
                Slots(x * float('inf'), m), Slots(x * float('nan'), m)):
        check(execute(bad, step, source, DOMAIN), 0, 0, 'invalid_events')
    check(execute(events, step, source, None), 0, 0, 'invalid_domain')
    step.assert_not_called()
    source.assert_not_called()


@pytest.mark.parametrize('valid_slots', [0, 4, 20])
def test_masked_predictions_pass_unchanged(events, valid_slots):
    events.valid[:, :32 - valid_slots] = False
    events.values[~events.valid] = 0
    step = Mock(side_effect=[REQUEST, ANSWER])
    check(execute(events, step, MapSource('empty', {}), DOMAIN), 2, 1)
    assert [raw(call.args[0]) for call in step.call_args_list] == [raw(events)] * 2


@pytest.mark.parametrize('turn', [1, 2])
@pytest.mark.parametrize('field', ['values', 'valid'])
def test_mutations_fail_closed_and_never_touch_caller(events, turn, field):
    before = raw(events)

    def step(wire, state):
        if turn == 2 and state == Initial():
            return REQUEST
        if field == 'values':
            wire.values[0, 0, 0] = -0.0
        else:
            wire.valid.zero_()
        return REQUEST if turn == 1 else ANSWER

    source = Mock(return_value=Miss())
    check(execute(events, step, source, DOMAIN), turn, turn - 1, 'mutated_events')
    assert source.call_count == turn - 1 and raw(events) == before


def test_retained_first_input_cannot_change_second(events):
    before = raw(events)
    step = Mock(side_effect=[REQUEST, ANSWER])

    def source(_):
        first = step.call_args.args[0]
        first.values.zero_()
        first.valid.zero_()
        return Miss()

    check(execute(events, step, source, DOMAIN), 2, 1)
    assert raw(step.call_args.args[0]) == raw(events) == before


def test_legacy_calls_module_once_and_only_on_initial(events):
    class Synthetic(torch.nn.Module):
        def forward(self, wire):
            assert raw(wire) == raw(events)
            return torch.nn.functional.one_hot(torch.tensor([[7, 1, 5, 0, 2]]), 12).float()

    module, hook, source = Synthetic(), Mock(return_value=None), Mock()
    module.register_forward_hook(hook)
    legacy = Legacy(module)
    trace = execute(events, legacy, source, DOMAIN)
    check(trace, 1, 0)
    assert trace['actions'] == [{'kind': 'finish', 'ids': [7, 1, 5, 0, 2]}]
    for state in (Miss(), Hit(2, 4, 6)):
        with pytest.raises(ValueError):
            legacy(events, state)
    hook.assert_called_once()
    source.assert_not_called()


def test_legacy_invalid_ids_not_reinterpreted_as_lookup(events):
    source = Mock()
    trace = execute(events, Legacy(Mock(return_value=torch.zeros(1, 5, 12))), source, DOMAIN)
    check(trace, 1, 0, 'invalid_answer')
    assert trace['actions'] == [{'kind': 'finish', 'ids': [0] * 5}]
    source.assert_not_called()


@pytest.mark.parametrize('logits', [torch.zeros(2, 5, 12), torch.zeros(1, 4, 12),
                                    torch.zeros(1, 5, 12).long(), torch.zeros(5, 12), None,
                                    *(torch.full((1, 5, 12), x) for x in (torch.nan, torch.inf, -torch.inf))])
def test_legacy_rejects_malformed_predictions(events, logits):
    check(execute(events, Legacy(Mock(return_value=logits)), Mock(), DOMAIN), 1, 0, 'core_error')
