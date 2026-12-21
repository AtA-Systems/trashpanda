"""Freeze 17B fixtures and audit the full CPU schedule and both oracle arms."""
from collections import Counter
from hashlib import sha256
import json
from unicodedata import normalize

import numpy as np
import pytest

from scripts.s17b_data import (
    ALPHABET, KNOWN, LANGS, NAME_CHARS, STEPS, batch, inverse, pairs, render, slots, splits,
)

pytestmark = pytest.mark.acceptance


def digest(obj):
    return sha256(json.dumps(obj, ensure_ascii=False).encode()).hexdigest()


def test_manifest():
    data = splits()
    assert {k: digest(v) for k, v in data.items()} == {
        'train': '41a11b25fb5d22bc116842d2c7d6748f6d32f525b1ce39a3bef8a2ef2be7beca',
        'val': 'd26f741773f03753151702bb18f0f53c0a104095ad655771204a8902c54ebe1b',
        'test': '8d3f769b2379cdc5e50b1709bc06c30e66748e18e4d0af4664294bc0dd297231',
        'long': 'f748bd14606a31990762ac018bf9ed2dbee2adf294f405910598e4773a6c3efe',
    }
    families = {}
    for key, size in [('train', 4096), ('val', 256), ('test', 512), ('long', 128)]:
        names = data[key]
        assert len(names) == len(set(names)) == size
        counts = Counter(map(len, names))
        assert set(counts) == set(range(13, 17) if key == 'long' else range(4, 13))
        assert max(counts.values()) - min(counts.values()) <= 1
        assert any(not name.isascii() for name in names)
        for name in names:
            assert set(name) <= set(NAME_CHARS)
            s = ''.join(c for c in normalize('NFD', name.casefold()) if c.isalpha())
            for signature in [s, tuple(sorted(s)), *(s[:i] + s[i+1:] for i in range(len(s)))]:
                assert families.setdefault(signature, key) == key


def test_edits():
    assert digest(pairs()) == '2f2a687c5d6ce99ea2a13adbafb7ac935afa8216cc99b432b7e0c0d383bb17ce'
    members = [s for pair in pairs() for s in pair]
    assert len(set(members)) == len(members) and set(members) <= set(splits()['test'])
    counts = Counter()
    for a, b in pairs():
        assert a != b and len(a) == len(b)
        permutation = sorted(a) == sorted(b)
        if not permutation:
            assert a[0] == b[0] and a[-1] == b[-1]
            assert sum(x != y for x, y in zip(a, b)) == 1
        counts[len(a), permutation] += 1
    assert len(counts) == 18 and set(counts.values()) == {14}


def test_schedule_and_targets():
    assert STEPS == 2000 and LANGS == ('en', 'es')
    assert ALPHABET == normalize('NFC', ALPHABET)
    assert len(ALPHABET) == len(set(ALPHABET)) <= 96
    schema = [ALPHABET, [(ex, *[render(ex, l) for l in LANGS]) for ex in KNOWN]]
    assert digest(schema) == '993487770366329efeef75ffd2ba8b406d64c23794d2a7e9f4524f1c529caab5'
    seen = Counter()
    for step in range(STEPS):
        rows = batch(step)
        assert rows == batch(step) and len(set(rows)) == 32
        assert Counter(k for k, _ in rows) == {'literal': 24, 'concept': 6, 'status': 2}
        seen.update(rows)
    data = splits()
    assert set(seen) == set(KNOWN) | {('literal', n) for n in data['train']}
    for lang in LANGS:
        trained = set(''.join(render(ex, lang) for ex in seen))
        assert set(NAME_CHARS) <= trained <= set(ALPHABET)
        outputs = [render(ex, lang) for ex in KNOWN]
        assert len(set(outputs)) == 14 and all(0 < len(t) < 32 for t in outputs)
        for names in data.values():
            for name in names:
                assert render(('literal', name), lang) == name and set(name) <= trained


def test_wire():
    rows = list(KNOWN) + [('literal', n) for names in splits().values() for n in names]
    for start in range(0, len(rows), 128):
        examples = rows[start:start+128]
        typed = slots(examples, 'typed')
        control = slots(examples, 'class')
        assert inverse(typed) == examples
        assert control.valid[:, 0].all() and not control.valid[:, 1:].any()
        assert not control.values.numpy()[:, 1:].any()
        np.testing.assert_array_equal(control.values[:, 0], typed.values[:, 0])
        literal = [k == 'literal' for k, _ in examples]
        assert np.all(control.values.numpy()[literal, 0, 0] == 1)
        for wire in (typed, control):
            x = wire.values.numpy()
            assert x.shape == (len(examples), 32, 256)
            assert not x[:, :, 168:].any() and not x[:, 17:].any()
            np.testing.assert_allclose(np.linalg.norm(x, axis=2), wire.valid.numpy())
    wire = slots([('literal', 'Élan')], 'typed')
    assert np.flatnonzero(wire.values[0, 1].numpy()).tolist() == [40 + ALPHABET.index('É'), 137]
    wire.values[0, 1, 137] = 0
    wire.values[0, 1, 138] = 2 ** -0.5
    with pytest.raises(ValueError):
        inverse(wire)
    with pytest.raises(ValueError):
        inverse(slots([('literal', 'Abcd')], 'class'))


@pytest.mark.parametrize('example', [('literal', v) for v in ('', 'a'*17, 'A B', 'e\u0301', '?')]
                         + [('status', 'library'), ('concept', 'unknown')])
def test_reject_invalid(example):
    with pytest.raises(ValueError):
        render(example, 'en')
    for arm in ('class', 'typed'):
        with pytest.raises(ValueError):
            slots([example], arm)
