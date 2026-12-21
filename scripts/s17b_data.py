"""CPU fixtures and language-independent oracle wire for cognition 17B."""
from functools import cache
from random import Random
from string import ascii_lowercase
from unicodedata import normalize

import numpy as np
import torch

from trashpanda.cognition.interfaces import Slots

LANGS = ('en', 'es')
ARMS = ('class', 'typed')
STEPS = 2000
SEED = 170242
_LOWER = ascii_lowercase + 'áéíóúüñ'
NAME_CHARS = _LOWER + _LOWER.upper()
ALPHABET = NAME_CHARS + " .,;:!?¿¡'-"
_TYPES = ('literal', 'concept', 'status')
# Insertion order fixes the wire ID, including for the four reason concepts.
_TEXT = {
    ('concept', 'library'): ('The library', 'La biblioteca'),
    ('concept', 'school'): ('The school', 'La escuela'),
    ('concept', 'park'): ('The park', 'El parque'),
    ('concept', 'bridge'): ('The bridge', 'El puente'),
    ('concept', 'market'): ('The market', 'El mercado'),
    ('concept', 'station'): ('The station', 'La estación'),
    ('concept', 'museum'): ('The museum', 'El museo'),
    ('concept', 'hospital'): ('The hospital', 'El hospital'),
    ('concept', 'repairs'): ('For repairs', 'Por reparaciones'),
    ('concept', 'rain'): ('Because of rain', 'Por la lluvia'),
    ('concept', 'safety'): ('For safety', 'Por seguridad'),
    ('concept', 'cleaning'): ('For cleaning', 'Por limpieza'),
    ('status', 'insufficient'): ('Not specified', 'No se especifica'),
    ('status', 'conflict'): ('Conflicting evidence', 'Información contradictoria'),
}
KNOWN = tuple(_TEXT)


def _family(name):
    # Shared deletion shadows catch insertions, deletions, substitutions and
    # adjacent swaps after case/accent folding. Also isolate all anagrams.
    s = normalize('NFD', name.casefold()).encode('ascii', 'ignore').decode()
    return {s, ':' + ''.join(sorted(s)), *(s[:i] + s[i+1:] for i in range(len(s)))}


def _candidate(rng, length, edit):
    letters = [rng.choice(ascii_lowercase) for _ in range(length)]
    if rng.randrange(4) == 0:
        letters[rng.randrange(length)] = rng.choice('áéíóúüñ')
    letters[0] = letters[0].upper()
    name = ''.join(letters)
    if not edit:
        return (name,)
    i = rng.randrange(1, length - 1)
    if edit == 'minimal':
        letters[i] = rng.choice(ascii_lowercase.replace(letters[i], ''))
    else:
        letters[i], letters[i+1] = letters[i+1], letters[i]
    return name, ''.join(letters)


@cache
def _fixtures():
    rng = Random(SEED)
    data, edits, forbidden = {}, [], set()
    for key, count, lengths in (
        ('train', 4096, range(4, 13)), ('val', 256, range(4, 13)),
        ('test', 512, range(4, 13)), ('long', 128, range(13, 17)),
    ):
        names, shadows = set(), set()
        for index, length in enumerate(lengths):
            n = count // len(lengths) + (index < count % len(lengths))
            plan = ['minimal', 'permute'] * (n // 4) if key == 'test' else []
            for edit in plan + [None] * (n - 2 * len(plan)):
                while True:
                    group = _candidate(rng, length, edit)
                    if len(set(group)) != len(group) or names.intersection(group):
                        continue
                    keys = set().union(*map(_family, group))
                    if keys.isdisjoint(forbidden):
                        break
                names.update(group)
                shadows.update(keys)
                if edit:
                    edits.append(group)
        forbidden.update(shadows)
        ordered = sorted(names)
        rng.shuffle(ordered)
        data[key] = tuple(ordered)
    return data, tuple(edits)


def splits():
    return _fixtures()[0].copy()


def pairs():
    return list(_fixtures()[1])


def batch(step: int):
    if type(step) is not int or not 0 <= step < STEPS:
        raise ValueError('Expected a zero-based training step')
    rng = Random(SEED + step)
    train = splits()['train']
    # Cycle through the shuffled manifest so every name occurs 11 or 12 times.
    rows = [('literal', train[(24 * step + i) % len(train)]) for i in range(24)]
    rows.extend(rng.sample(KNOWN[:12], 6))
    rows.extend(KNOWN[12:])
    rng.shuffle(rows)
    return rows


def _check_name(name):
    if not isinstance(name, str) or not 1 <= len(name) <= 16 or not set(name) <= set(NAME_CHARS):
        raise ValueError('Invalid literal spelling')


def render(example, lang) -> str:
    column = LANGS.index(lang)
    if example[0] == 'literal':
        _check_name(example[1])
        return example[1]
    if example not in _TEXT:
        raise ValueError('Unknown concept/status')
    return _TEXT[example][column]


def slots(examples, arm) -> Slots:
    if arm not in ARMS or not examples:
        raise ValueError('Expected a known arm and nonempty batch')
    x = np.zeros((len(examples), 32, 256), dtype=np.float32)
    mask = np.zeros(x.shape[:2], dtype=bool)
    for b, (kind, value) in enumerate(examples):
        header = x[b, 0]
        header[_TYPES.index(kind)] = 1
        mask[b, 0] = True
        if kind != 'literal':
            header[8 + KNOWN.index((kind, value))] = 1
            header *= 2 ** -0.5
            continue
        _check_name(value)
        if arm == 'typed':
            for i, char in enumerate(value, 1):
                mask[b, i] = True
                x[b, i, 40 + ALPHABET.index(char)] = 2 ** -0.5
                x[b, i, 136 + i] = 2 ** -0.5
    return Slots(torch.from_numpy(x), torch.from_numpy(mask))


def inverse(slots: Slots):
    """Decode typed slots without the generator, lexicon surfaces or forward encoder."""
    x, mask = slots.values, slots.valid
    if (x.device.type != 'cpu' or mask.device.type != 'cpu' or x.dtype != torch.float32
            or x.ndim != 3 or x.shape[1:] != (32, 256) or not len(x)
            or mask.dtype != torch.bool or mask.shape != x.shape[:2]):
        raise ValueError('Invalid CPU wire')
    data, valid = x.detach().numpy(), mask.numpy()
    lengths = valid.sum(axis=1)
    if (not np.array_equal(valid, np.arange(32) < lengths[:, None])
            or np.any(data[~valid]) or not np.allclose(np.linalg.norm(data, axis=2), valid)
            or np.any(data < 0)):
        raise ValueError('Invalid mask, padding or slot normalization')
    result = []
    for row, n in zip(data, lengths):
        fields = np.flatnonzero(row[0]).tolist()
        if fields == [0] and 2 <= n <= 17:
            chars = []
            for i in range(1, n):
                bits = np.flatnonzero(row[i])
                if (len(bits) != 2 or not 40 <= bits[0] < 40 + len(NAME_CHARS)
                        or bits[1] != 136 + i or row[i, bits[0]] != row[i, bits[1]]):
                    raise ValueError('Invalid character or position')
                chars.append(ALPHABET[bits[0] - 40])
            result.append(('literal', ''.join(chars)))
        elif n == 1 and len(fields) == 2 and 8 <= fields[1] < 8 + len(KNOWN):
            example = KNOWN[fields[1] - 8]
            if fields[0] != _TYPES.index(example[0]) or row[0, fields[0]] != row[0, fields[1]]:
                raise ValueError('Invalid type/ID')
            result.append(example)
        else:
            raise ValueError('Invalid typed header or length')
    return result
