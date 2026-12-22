"""Expanded retired-key controls on supplied fields only, not a model evaluation."""
from collections import Counter, defaultdict

import pytest

from scripts import ms5_lookup_controls as controls, ms5e0b as b, ms5e1_fixtures as frozen
from scripts.s18b_data import resolve
from scripts.s18b_schema import Codec
from trashpanda.cognition.lookup import Hit, Initial, Lookup, Miss


LABELS = controls.LABELS
ROWS = {row['tag']: row for row in controls.cases()}


@pytest.fixture(scope='module')
def codec():
    return Codec(len(LABELS))


def test_manifest_counts_and_retirement():
    assert len(ROWS) == len(list(controls.cases())) == 488
    keys = set()
    for row in ROWS.values():
        keys.add(row['key'])
        keys.update(f[2:4] for f in row['facts'])
        if row['reply']:
            keys.add(row['reply'][:2])
    assert keys == set(b.KEYS)
    assert controls.run() == dict(direct=96, lookup=392, counterexamples=88)


@pytest.mark.parametrize('i', range(8))
def test_anchor_crosses_and_transitions(codec, i):
    p, a, c, n = (b.ROOMS[(i + j) % 8] for j in range(4))
    groups = defaultdict(dict)
    for tag, row in ROWS.items():
        if tag.startswith(f'{i}/'):
            prefix, kind = tag.rsplit('/', 1)
            groups[prefix][kind] = row
    assert len(groups) == 15
    x, y, z = (groups[f'{i}/{name}']['hit']['key'] for name in ('bare', 'bare0', 'bare1'))
    assert x[0] == y[0] != z[0] and x[1] == z[1] != y[1]
    pair = (b.fact(x, p, '+'), b.fact(x, n, '-'))
    for j in range(2):
        for k, key in enumerate((y, z)):
            absent = groups[f'{i}/pair{j}/absent{k}']['hit']
            assert absent['facts'] == (pair, pair[::-1])[j] and absent['key'] == key
        winner, unknown = (x, y)[j], (y, x)[j]
        local = groups[f'{i}/six{j}']['local']
        negative = groups[f'{i}/six{j}/negative']['hit']
        conflict = groups[f'{i}/six{j}/conflict']['local']
        assert (local['key'], negative['key'], conflict['key']) == (winner, unknown, z)
        assert local['facts'] == negative['facts'] == conflict['facts']
        assert Counter(local['facts']) == Counter((
            b.fact(winner, p, '+'), b.fact(winner, n, '-'), b.fact(unknown, p, '-'),
            b.fact(unknown, n, '-'), b.fact(z, p, '+'), b.fact(z, p, '-')))

    for prefix, variants in groups.items():
        assert len({(r['facts'], r['key']) for r in variants.values()}) == 1
        assert len({frozen.source(r, LABELS).version for r in variants.values()}) == len(variants)
        first = next(iter(variants.values()))
        key, facts = first['key'], first['facts']
        local, = resolve(facts, b.parent.query(key))
        if local != b.MISSING:
            assert set(variants) == {'local', 'hidden_change'}
            assert variants['local']['reply'] == (*key, n)
            assert variants['hidden_change']['reply'] is None
            assert controls.observe(codec, variants['local']) == controls.observe(codec, variants['hidden_change'])
        else:
            targets = dict(hit=a, changed=c, miss=b.MISSING, wrong_object=b.MISSING, wrong_color=b.MISSING)
            if prefix.endswith('/negative'):
                targets.update(excluded0=b.CONFLICT, excluded1=b.CONFLICT)
                assert variants['excluded0']['reply'] == (*key, p)
                assert variants['excluded1']['reply'] == (*key, n)
            assert {k: r['target'] for k, r in variants.items()} == targets
            assert variants['hit']['reply'] == (*key, a) and variants['changed']['reply'] == (*key, c)
            assert variants['miss']['reply'] is None
            for field, kind in enumerate(('wrong_object', 'wrong_color')):
                reply = variants[kind]['reply']
                assert reply[2] == a and reply[field] != key[field] and reply[1-field] == key[1-field]
        for row in variants.values():
            assert row['local'] == local and row['call'] == (local == b.MISSING)
            if not row['call']:
                assert row['target'] == local
            assert controls.observe(codec, row) == controls.expected(row)


@pytest.mark.parametrize('i', range(8))
def test_shortcuts_fail_for_the_intended_reason(codec, i):
    seen = Counter()
    for name, row in controls.challenges(ROWS):
        if not row['tag'].startswith(f'{i}/'):
            continue
        seen[name] += 1
        trace, requests, states = controls.observe(codec, row, name)
        gold, correct, incoming = controls.expected(row)
        assert trace['error'] == ('invalid_answer' if name == 'blank' else None)
        assert trace['lookups'] == len(requests) and trace['core_calls'] == len(states)
        assert states[0] == Initial()
        terminal = trace['actions'][-1]
        if name == 'always_call':
            assert not correct and requests == [Lookup(*map(LABELS.index, row['key']))]
            assert isinstance(states[1], Hit)
        elif name in ('never_call', 'mention_only'):
            assert correct and not requests and len(states) == 1
            assert terminal['ids'] == [LABELS.index(b.MISSING), 1, 0, 0, 0]
        elif name.endswith('_right_room'):
            assert terminal == gold['actions'][-1] and states == [Initial(), Miss()]
            request, = requests
            assert (request.object_id != correct[0].object_id) == (name == 'wrong_object_right_room')
            assert (request.color_id != correct[0].color_id) == (name == 'wrong_key_right_room')
        else:
            assert requests == correct and states == incoming and isinstance(states[1], Hit)
            assert terminal != gold['actions'][-1]
            if name == 'blank':
                assert terminal['ids'] == [0] * 5
            elif name == 'wrong_finish':
                assert LABELS[terminal['ids'][0]] in b.ROOMS and terminal['ids'][0] != states[1].room_id
            else:
                assert terminal['ids'] == [states[1].room_id, 1, 0, 0, 0]
                assert row['target'] == (b.CONFLICT if name == 'blind_copy' else b.MISSING)
    assert seen == Counter([*frozen.CHALLENGES, 'blind_copy', 'wrong_object_right_room'])
