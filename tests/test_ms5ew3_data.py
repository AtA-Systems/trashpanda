"""No W3 draws: isolated W1 public controls and tiny quota examples only."""
from itertools import islice
import json

import numpy as np
import pytest

from scripts import ms5ew2_prepare as w2, ms5ew3_data as d


@pytest.fixture(scope='module')
def controls():
    return d._templates()


def test_public_packing(controls):
    requests = d.s.schedule()
    for group in islice(d.world.groups(), 4):
        t = controls[group.family]
        x, y = d._translate(t, 0, 1, 0)
        d._validate(x, (group.family, 1, 0, 0))
        first = {}
        for i, request in enumerate(islice(requests, len(x))):
            assert x[i].tolist() == w2.packed(request)
            call, _, target = request.expected
            state = w2.state(request) if call else [0]*4
            assert y[i].tolist() == [int(call), *state, target]
            first.setdefault(request.grid, i)
        assert d._first(x, t.starts).tolist() == list(first.values())
        assert t.edit[t.starts].tolist() == [ord(c.row[0]) for c in d.world.cases(group)]
    assert next(requests, None) is None


def test_visible_checks(controls):
    x = controls['same_color'].inputs[:2].copy()
    coord = ('same_color', 1, 0, 0)
    x[:, :48] = x[:, :48].reshape(2, 6, 8)[:, ::-1].reshape(2, 48).copy()
    d._validate(x, coord)
    with pytest.raises(ValueError, match='anchor'):
        d._validate(x, ('same_color', 1, 1, 0))
    x[1, 3] = d.s.INDEX['c7']
    with pytest.raises(ValueError, match='color'):
        d._validate(x, coord)
    with pytest.raises(ValueError, match='purpose'):
        d.build('other')


def test_quota_and_lanes(controls):
    t = controls['same_object']
    for phase in range(3):
        def draw():
            return d._sample({'same_object': t}, {'same_object': (0, 1)}, phase,
                             1024, np.random.default_rng(17))
        ids, counts = draw()
        again, ledger = draw()
        assert np.array_equal(ids, again) and counts == ledger == json.loads(json.dumps(counts))
        assert sum(entry['count'] for entry in counts.values()) == len(ids)
        if phase:
            a, c = [sum(v['count'] for k, v in counts.items() if f'/1/{edit}/' in k)
                    for edit in 'AC']
            assert a == c > 0
        if phase != 2:
            assert np.isin(ids, t.starts).all()
        dest = np.empty((128, 8, 72), np.uint8)
        d._pack(dest, t.inputs, t.expected, ids.reshape(128, 8), phase)
        rows = dest.reshape(-1, 72)
        assert np.array_equal(rows[:, :64], t.inputs[ids, :64])
        assert np.all(rows[:, 64:68] == (t.expected[ids, 1:5] if phase == 2 else 0))
        assert np.all(rows[:, 68] == (phase == 1))
        assert np.array_equal(rows[:, 69:71], rows[:, 58:60])
        assert np.all(rows[:, 71] == (0 if phase == 1 else t.expected[ids, 5]))
