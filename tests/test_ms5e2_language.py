"""Preflight on supplied fields only; no language weights or trained inference."""
from collections import Counter
from itertools import combinations

import pytest

from scripts import ms5e2_language as lang, ms5e2_language_report as audit
from scripts.ms5_lookup_controls import LABELS


@pytest.fixture(scope='module')
def panel():
    return lang.panel()


def test_retirement_and_legality(panel):
    passages, jobs = panel
    assert len(set(facts for _,facts in passages)) == 9216
    assert Counter(name.split('/')[-1][0] for name,_ in passages) == dict(S=1536,A=1536,B=1536,C=3072,D=1536)
    assert {c.key for j,c in jobs if j is None} == set(lang.b.KEYS)
    assert sum(1 for _,c in jobs for _ in c.versions()) == 217296
    for j,c in jobs:
        keys = {c.key, *(k for _,k in c.foils), *(f[2:4] for f in c.facts)}
        assert keys <= set(lang.b.KEYS)
        assert all(frozenset(pair) not in lang.inv.BLOCKED[k] for k in keys for pair in combinations(c.rooms,2))
        if j is not None:
            step = int(c.name.split('/')[2][0])
            p,n = map(lang.b.ROOMS.index, c.rooms[:2])
            assert (p-n)%8 in (step,8-step)
            assert passages[j][1] == c.facts


def test_matched_orders_and_gate(panel):
    passages, jobs = panel
    facts = dict(passages)
    for name, records in passages:
        group, i, layout, row = name.split('/')
        if layout.endswith('0'):
            assert facts[f'{group}/{i}/{layout[:-1]}1/{row}'] == records[::-1]
    for _, c in jobs:
        q = lang.b.parent.query(c.key)
        assert all(call == c.call and dispatch and result == (target,)
                   for _,call,dispatch,result,target in audit.decisions(c, c.facts, q))


def test_unrelated_extra_must_fail_even_if_all_answers_pass(panel):
    passages, jobs = panel
    _, case = jobs[0]
    def ids(event):
        return list(map(LABELS.index, event))
    obs = dict(query=[[ids(lang.b.parent.query(k))] for k in lang.b.KEYS],
               passage=[[ids(f) for f in (*case.facts,case.facts[0])]], decoded=[])
    decoded = {(x,):dict(en=x,es=lang.b.data._ES[x]) for x in lang.MEANINGS}
    stats = audit.cell(obs, LABELS, decoded, passages[:1], jobs[:1])
    assert not stats['passed'] and stats['counts']['masked_inputs'] == stats['counts']['duplicate'] == 1
    obs['passage'][0][-1] = [0]*8
    assert audit.cell(obs, LABELS, decoded, passages[:1], jobs[:1])['passed']
    obs['passage'][0][-1][0] = len(LABELS)
    with pytest.raises(ValueError, match='encoder IDs'):
        audit.cell(obs, LABELS, decoded, passages[:1], jobs[:1])


def test_predicted_positive_can_suppress_call_and_wrong_request_not_corrected(panel):
    case = next(c for _,c in panel[1] if c.row=='A1' and c.call)
    q = lang.b.parent.query(case.key)
    facts = (*case.facts, lang.b.fact(case.key,case.rooms[2],'+'))
    assert all(not calls and not dispatch and result == (case.rooms[2],)
               for _,calls,dispatch,result,_ in audit.decisions(case, facts, q))
    other = lang.b.parent.query(case.foils[0][1])
    assert all(calls and not dispatch and result == (case.rooms[-1],)
               for _,calls,dispatch,result,_ in audit.decisions(case, case.facts, other))
