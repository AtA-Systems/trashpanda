"""CPU-only checks for the 17B2 length exposure contrast."""
from collections import Counter

import pytest

from scripts import s17b_data as wire, s17b2_data as data

pytestmark = pytest.mark.acceptance


def check_lengths(names, count, lengths):
    assert len(names) == len(set(names)) == count
    counts = Counter(map(len, names))
    assert set(counts) == set(lengths)
    assert max(counts.values()) - min(counts.values()) <= 1


def test_manifests():
    assert data.SEED == 170252 and data.LANGS == wire.LANGS
    assert data.ARMS == ('short', 'wide') and data.KNOWN == wire.KNOWN
    manifests = data.splits()
    data._fixtures.cache_clear()
    assert manifests == data.splits()
    assert set(manifests) == {'short', 'wide', 'val', 'val_long', 'test', 'long'}
    short, wide = manifests['short'], manifests['wide']
    assert len(short) == len(wide) == 4096
    base = [name for i, name in enumerate(short) if i % 4 != 3]
    assert base == [name for i, name in enumerate(wide) if i % 4 != 3]
    assert set(short) & set(wide) == set(base)
    brief, long = range(4, 13), range(13, 17)
    check_lengths(base, 3072, brief)
    check_lengths(short, 4096, brief)
    check_lengths(short[3::4], 1024, brief)
    check_lengths(wide[3::4], 1024, long)
    for key, count, lengths in [('val', 192, brief), ('val_long', 192, long),
                                ('test', 384, brief), ('long', 384, long)]:
        check_lengths(manifests[key], count, lengths)

    forbidden = set()
    for names in wire.splits().values():
        for name in names:
            forbidden.update(wire._family(name))
    for group in (base, short[3::4], wide[3::4], manifests['val'], manifests['val_long'],
                  manifests['test'], manifests['long']):
        families = set().union(*map(wire._family, group))
        assert families.isdisjoint(forbidden)
        forbidden.update(families)


def test_matched_exposure_and_no_heldout_targets():
    assert data.STEPS == 2000
    manifests = data.splits()
    seen = {arm: Counter() for arm in data.ARMS}
    known = Counter()
    for step in range(data.STEPS):
        short, wide = (data.batch(step, arm) for arm in data.ARMS)
        for arm, rows in zip(data.ARMS, (short, wide)):
            assert rows == data.batch(step, arm)
            assert len(rows) == len(set(rows)) == 32
            assert Counter(k for k, _ in rows) == {'literal': 24, 'concept': 6, 'status': 2}
            seen[arm].update(n for k, n in rows if k == 'literal')
        changes = [(a, b) for a, b in zip(short, wide) if a != b]
        assert len(changes) == 6
        for (ka, a), (kb, b) in changes:
            assert ka == kb == 'literal' and len(a) <= 12 < len(b)
        known.update(row for row in short if row[0] != 'literal')
    assert set(known) == set(wire.KNOWN)
    assert all(known[row] == data.STEPS for row in wire.KNOWN[12:])
    for arm, counts in seen.items():
        names = manifests[arm]
        assert set(counts) == set(names)
        assert Counter(counts.values()) == {11: 1152, 12: 2944}
        assert sum(counts[n] for n in names[3::4]) == 12000
    assert [seen['short'][n] for n in manifests['short']] == [seen['wide'][n] for n in manifests['wide']]


@pytest.mark.parametrize('step,arm', [(-1, 'short'), (2000, 'wide'), (True, 'short'),
                                      (0, 'val'), (0, 'val_long'), (0, 'test'), (0, 'long')])
def test_reject_nontraining_batches(step, arm):
    with pytest.raises(ValueError):
        data.batch(step, arm)


def test_strict_typed_inverse():
    rows = list(data.KNOWN) + [('literal', n) for names in data.splits().values() for n in names]
    for start in range(0, len(rows), 128):
        examples = rows[start:start+128]
        assert wire.inverse(wire.slots(examples, 'typed')) == examples
    name = next(n for n in data.splits()['long'] if len(n) == 16)
    slots = wire.slots([('literal', name)], 'typed')
    slots.values[0, 16, 151] = slots.values[0, 16, 152]
    slots.values[0, 16, 152] = 0
    with pytest.raises(ValueError):
        wire.inverse(slots)
