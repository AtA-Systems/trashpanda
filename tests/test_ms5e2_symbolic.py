"""No checkpoints, tokenizer or panel selection."""
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import pytest

from scripts import ms5e2_cases as fx, ms5e2_symbolic as audit
from trashpanda.cognition.lookup import Hit, Lookup, Miss


def test_anonymous_full_schedule_and_versions():
    groups = list(fx.groups())
    assert len(groups) == 128
    assert not {key for group in groups for key in (*group.keys, *group.faults)} & set(fx.b.KEYS)
    assert len({frozenset(g.keys) for g in groups if g.keys}) == 96
    for family in fx.FAMILIES:
        selected = [g for g in groups if g.family == family]
        assert len(selected) == 32
        assert len({k for g in selected for k in g.faults}) == 32
    assert sum(audit.SIZES.values()) == 13581


@pytest.mark.parametrize('group', list(fx.groups(True)), ids=lambda g:g.family)
def test_shapes_and_fault_domains(group):
    seen = Counter()
    for case in fx.cases(group, True):
        assert len(case.facts) == (0 if group.family == 'bare' else 6)
        assert len(set(case.rooms)) == 4
        assert {case.key, *(k for _, k in case.foils), *(f[2:4] for f in case.facts)} <= set(fx.b.KEYS)
        assert len({k for _, k in case.foils}) == len(case.foils)
        for name, other in case.foils:
            assert sum(a != b for a,b in zip(case.key,other)) == 1
            assert (other in group.keys) == name.startswith('inside')
            assert (case.key[0] != other[0]) == name.endswith('object')
        versions = list(audit.oracle(case))
        seen[case.row] += len(versions)
        if case.call:
            assert len(versions) == len({v[1] for v in versions}) == 5+4*len(case.foils)
        else:
            assert [v[0] for v in versions] == ['empty','misleading']
    assert sum(seen.values()) == audit.SIZES[group.family]
    assert set(seen) == ({'bare'} if group.family == 'bare' else set(fx.TABLE))


def test_literal_table_detects_corrupted_exclusion_and_finish():
    rows = list(fx.cases(next(fx.groups())))
    single = next(c for c in rows if c.row == 'A1' and c.call)
    with pytest.raises(ValueError, match='answer'):
        list(audit.oracle(replace(single, excluded=())))
    local = next(c for c in rows if c.row == 'B1' and not c.call)
    with pytest.raises(ValueError, match='local'):
        list(audit.oracle(replace(local, local=local.rooms[0])))


def test_binding_factorial_not_just_off_diagonal():
    rows = {c.row:c for c in fx.cases(next(fx.groups()))
            if c.row.startswith('C') and '/1-000/' in c.name and c.name.endswith('/0')}
    assert set(rows) == {'CPP','CPN','CNP','CNN'}
    for r,s in product('PN',repeat=2):
        c = rows['C'+r+s]
        for axis in (1,2):
            alt = list(c.row)
            alt[axis] = 'N' if alt[axis]=='P' else 'P'
            d = rows[''.join(alt)]
            assert c.key == d.key and c.call and d.call
            assert sum(a != b for a,b in zip(c.facts,d.facts)) == 1
            for a,b in zip(audit.oracle(c), audit.oracle(d), strict=True):
                assert a[1] == b[1]
                flip = axis == 1 and a[1] in [(*c.key,room) for room in c.rooms[:2]]
                assert (a[2] != b[2]) == flip


def test_fault_double_not_unconditional():
    group = next(g for g in fx.groups(True) if g.family == 'bare')
    c, = fx.cases(group, True)
    kind, payload, _ = next(v for v in c.versions() if v[0] == 'outside_color')
    labels = audit.controls.LABELS
    source = audit.store(c, kind, payload, 't')
    assert source(Lookup(*map(labels.index,c.key))) == Hit(*map(labels.index,payload))
    assert source(Lookup(*map(labels.index,payload[:2]))) == Miss()
    other = c.foils[0][1]
    assert source(Lookup(*map(labels.index,other))) == Hit(*map(labels.index,(*other,c.rooms[-1])))


def test_receipt_and_negative_controls():
    result = json.loads(audit.REPORT.read_bytes())
    assert result['sources'] == {f:sha256(Path(f).read_bytes()).hexdigest() for f in audit.SOURCES}
    assert result['challenges'] == audit.challenges()
    assert result['retired']['requests'] == 13581
    s = result['symbolic']
    assert s['requests'] == 434592 and s['lookups'] == 401824 and s['core_calls'] == 836416
    assert sum(s['versions'].values()) == s['requests']
    assert sum(s['binding'].values()) == 8192
    assert set(s['witnesses']) == set(s['failed_groups']) == set(s['wrong_requests'])
    for counts in (*s['failed_groups'].values(), *s['ambiguous_groups'].values()):
        assert max(counts.values()) >= 2
    assert s['wrong_requests']['opposite_z_negative'] == dict(same_color=2048,same_object=2048)
    assert s['fixed_query_copy_correct'] == s['lookups']
