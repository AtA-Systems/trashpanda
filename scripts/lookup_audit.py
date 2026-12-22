"""Check observable transport invariants, without invoking a policy or a source."""
from trashpanda.cognition.lookup import Lookup, answer_payload, valid_answer
from .ms5d_data import require


def _key(action, domain):
    obj, color = action['object'], action['color']
    require(type(obj) is type(color) is int, 'noninteger key')
    return domain.accepts(Lookup(obj, color))


def check_transport(trace, domain):
    """Return whether a terminal wire must exist (including masked legacy blanks).

    A thrown callback and a malformed unlogged payload cannot be reconstructed;
    only their rejection category, ordering, costs and lack of rescue can be checked.
    """
    error = trace['error']
    calls, lookups = trace['core_calls'], trace['lookups']
    actions, responses = trace['actions'], trace['responses']
    require(type(calls) is type(lookups) is int and lookups in (0, 1), 'cost mismatch')
    early = error in ('invalid_domain', 'invalid_events')
    source_failed = error in ('source_error', 'invalid_response')
    require(not source_failed or lookups == 1, 'uncharged source failure')
    require(not early or lookups == 0, 'early dispatch')
    require(len(responses) == lookups - int(source_failed) and
            calls == int(not early) + len(responses), 'cost mismatch')
    require(lookups <= len(actions) <= calls, 'action count')
    if lookups:
        first = actions[0]
        require(first['kind'] == 'lookup' and _key(first, domain), 'invalid dispatch')
    if responses:
        reply = responses[0]
        if reply['kind'] == 'hit':
            require(_key(reply, domain) and type(reply['room']) is int and reply['room'] in domain.rooms,
                    'invalid hit')
        else:
            require(reply == {'kind': 'miss'}, 'invalid miss')
    if early or source_failed:
        return False
    if len(actions) == lookups:
        require(error in ('invalid_answer', 'invalid_action', 'invalid_lookup', 'mutated_events', 'core_error'),
                'missing final action')
        return False
    last = actions[-1]
    if last['kind'] == 'lookup':
        valid = _key(last, domain)
        require((valid and lookups == 1 and error == 'repeated_lookup') or
                (not valid and error == 'invalid_lookup'), 'unaccounted lookup')
        return False
    require(last['kind'] == 'finish', 'unknown action')
    ids = last['ids']
    require(type(ids) is list and len(ids) == 5 and all(type(i) is int for i in ids), 'answer IDs')
    if valid_answer(ids, domain.concepts):
        require(error in (None, 'invalid_text'), 'terminal status')
    else:
        require(error == 'invalid_answer', 'invalid finish accepted')
    return answer_payload(ids, domain.concepts)
