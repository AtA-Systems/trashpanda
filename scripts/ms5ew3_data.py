"""Portable anonymous W3 blocks. No draw at import; see cognition-ms5ew3-data.md."""
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import islice

import numpy as np
import torch

from . import ms5ew_capacity as w0, ms5ew_sandbox as s
from .ms5d_data import require

world = w0.world
SIZES = w0.sym.SIZES
N = 1_737_120
STEPS = 200_000
SEED = 18003
PHASES = ('initial_finish', 'initial_lookup', 'returned_finish')
OFFSETS = {
    'preflight': ((0, 1), (2, 3)),
    'train': ((2, 3), (0, 1)),
    'validation': ((4, 5), (6, 7)),
    'confirmation': ((6, 7), (4, 5)),
}


def _coordinates(purpose):
    for family in world.FAMILIES[:-1]:
        for mult, offsets in zip((1, 3), OFFSETS[purpose], strict=True):
            for offset in offsets:
                for center in range(8):
                    yield family, mult, offset, center
    for color in range(8):
        yield 'bare', 1, 0, color


def _bucket(family, mult, offset, center):
    # Closed form from the three shapes, independent of W0's candidate metadata.
    def color(j):
        return f'c{(center + mult*j) % 8}'
    if family == 'bare':
        return (), color(0)
    pattern = {'same_object': ((0, 1), (0,)), 'same_color': ((0, 2), (0,)),
               'absent': ((1,), (0, 1))}[family]
    return tuple(sorted(tuple(sorted(map(color, row))) for row in pattern)), (center+offset) % 8


def _plan(purpose):
    require(purpose in OFFSETS, 'W3 purpose')
    expected = {coord for name in OFFSETS for coord in _coordinates(name)}
    by_bucket = {_bucket(*coord): coord for coord in expected}
    require(len(by_bucket) == len(expected) == 3*16*8+8, 'visible overlap')
    candidates = w0.candidates()
    require(candidates.keys() == by_bucket.keys(), 'W0 universe drift')
    for coord in _coordinates(purpose):
        family, mult, offset, center = coord
        items = sorted(candidates[_bucket(*coord)], key=lambda pair: pair[0].index)
        # Both multipliers are their own inverses modulo eight.
        j = center*mult % 8
        require([g.index for g, _ in items] == list(range(j, 32, 8)), 'alias order')
        shift = (center+offset-j) % 8 if family != 'bare' else 0
        meta = None if family == 'bare' else ((family, mult, offset), center, shift)
        require(all(g.family == family and m == meta for g, m in items), 'candidate drift')
        yield coord, [g.index for g, _ in items], shift


@dataclass
class _Template:
    inputs: np.ndarray
    expected: np.ndarray
    edit: np.ndarray
    reverse: np.ndarray
    starts: np.ndarray
    pools: dict


def _stratum(case, layout, role, kind=None, reply=None):
    reason = str(len(case.excluded)) if case.call else (
        'conflict' if case.local == world.b.CONFLICT else 'supported')
    contrast = case.row[0] if len(case.excluded) == 1 else '-'
    key = (role, reason, contrast, layout.split('-')[0])
    if kind is None:
        return key
    if kind in ('hit', 'excluded', 'miss'):
        origin, axis = '-', 'miss' if kind == 'miss' else 'matching'
    else:
        origin, axis = kind.split('_')
    return (*key, axis, origin, 'PNUV'[case.rooms.index(reply[2])] if reply else '-')


def _template(group):
    """Only the public index-zero crossing; every later alias is a bijection."""
    require(group.index == 0, 'template origin')
    inputs, answers, edits, reverse, starts = [], [], [], [], []
    pools = defaultdict(list)
    for case in world.cases(group):
        family, _, layout, _, j = case.name.split('/')
        role = family if family in ('bare', 'absent') else 'XYZ'[int(j)]
        starts.append(len(inputs))
        pools[int(case.call), _stratum(case, layout, role)].append(len(inputs))
        grid = sum(map(s.ids, case.facts), ()) + (0,)*(56-8*len(case.facts)) + s.ids(world.b.parent.query(case.key))
        foil = case.foils[0][1] if case.foils else next(f[2:4] for f in case.facts if f[2:4] != case.key)
        filler = s.ids((*foil, case.rooms[-1]))
        for kind, reply, target in case.versions():
            if case.call:
                pools[2, _stratum(case, layout, role, kind, reply)].append(len(inputs))
            records = [] if kind == 'empty' else [filler]
            fault = (0,)*5
            if reply:
                if reply[:2] == case.key:
                    records.append(s.ids(reply))
                else:
                    fault = s.ids(case.key + reply)
            inputs.append(grid + sum(sorted(records), ()) + (0,)*(6-3*len(records)) + fault)
            state = (0,)*4 if not case.call else ((1, *s.ids(reply)) if reply else (2, 0, 0, 0))
            answers.append((case.call, *state, s.INDEX[target]))
            edits.append(ord(case.row[0]))
            reverse.append(layout.endswith('1'))
    require(len(inputs) == SIZES[group.family], 'template size')
    return _Template(np.asarray(inputs, np.uint8), np.asarray(answers, np.uint8),
                     np.asarray(edits, np.uint8), np.asarray(reverse), np.asarray(starts), dict(pools))


def _templates():
    return {g.family: _template(g) for g in islice(world.groups(), 4)}


def _translate(t, index, mult, shift):
    lut = np.arange(256, dtype=np.uint8)
    for prefix, size, delta, scale in (('o', 4, index//8, 1), ('c', 8, index, mult),
                                       ('r', 8, index+shift, 1)):
        for j in range(size):
            lut[s.INDEX[f'{prefix}{j}']] = s.INDEX[f'{prefix}{(j+delta)*scale % size}']
    x = lut[t.inputs]
    y = t.expected.copy()
    y[:, 2:] = lut[y[:, 2:]]
    if index % 6:
        rows = x[:, :48].reshape(-1, 6, 8)
        for rev in (False, True):
            mask = t.reverse == rev
            rows[mask] = np.roll(rows[mask], index % 6 if rev else -(index % 6), axis=1)
        # No-call distractors depend on the *first* non-query fact after rotation.
        local = np.flatnonzero((y[:, 0] == 0) & (x[:, 64] != 0))
        keys = rows[local, :, 2:4]
        first = (keys != x[local, None, 58:60]).any(axis=2).argmax(axis=1)
        # The filler may have occupied either record in the template.
        slot = np.where((x[local, 64:66] == x[local, 58:60]).all(axis=1), 67, 64)
        x[local[:, None], slot[:, None] + np.arange(2)] = keys[np.arange(len(local)), first]
    swap = (x[:, 67] != 0) & ((x[:, 64] > x[:, 67]) |
                              ((x[:, 64] == x[:, 67]) & (x[:, 65] > x[:, 68])))
    x[swap, 64:70] = x[swap, 64:70].reshape(-1, 2, 3)[:, ::-1].reshape(-1, 6)
    return x, y


def _validate(x, coord):
    projection, anchor = _bucket(*coord)
    if not projection:
        require(not x[:, :56].any() and np.all(x[:, 59] == s.INDEX[anchor]), 'bare invariant')
        return
    facts = x[:, :48].reshape(-1, 6, 8)
    colors = np.zeros(256, np.uint8)
    colors[list(s.ids(f'c{i}' for i in range(8)))] = 1 << np.arange(8)
    bits = colors[facts[:, :, 3]]
    masks = np.stack([np.bitwise_or.reduce(np.where(facts[:, :, 2] == obj, bits, 0), axis=1)
                      for obj in sorted(s.DOMAIN.objects)], axis=1)
    want = sorted([0, 0] + [sum(int(colors[s.INDEX[c]]) for c in row) for row in projection])
    require(bits.all() and np.isin(facts[:, :, 2], list(s.DOMAIN.objects)).all() and
            np.all(np.sort(masks, axis=1) == want), 'unordered color sets')
    rooms = np.full(256, -1, np.int16)
    rooms[list(s.ids(f'r{i}' for i in range(8)))] = np.arange(8)
    r = rooms[facts[:, :, 5]]
    lo, hi = r.min(axis=1), r.max(axis=1)
    require((lo >= 0).all() and ((r == lo[:, None]) | (r == hi[:, None])).all() and
            np.isin(hi-lo, [1, 3, 5, 7]).all() and np.all(np.where(hi-lo <= 3, lo, hi) == anchor),
            'room anchor')


def _first(x, starts):
    grids = np.ascontiguousarray(x[starts, :64]).view('V64').ravel()
    return starts[np.sort(np.unique(grids, return_index=True)[1])]


def build(purpose):
    require(purpose in OFFSETS, 'W3 purpose')
    templates = _templates()
    inputs = np.empty((N, 75), np.uint8)
    expected = np.empty((N, 6), np.uint8)
    edit = np.empty(N, np.uint8)
    unique, pos = [], 0
    for coord, aliases, shift in _plan(purpose):
        family, mult, _, _ = coord
        t = templates[family]
        size = SIZES[family]
        begin = pos
        for index in aliases:
            rows = slice(pos, pos+size)
            inputs[rows], expected[rows] = _translate(t, index, mult, shift)
            edit[rows] = t.edit
            pos += size
        block = inputs[begin:pos]
        _validate(block, coord)
        starts = (np.arange(4)[:, None]*size + t.starts).ravel()
        unique.append(begin + _first(block, starts))
    require(pos == N, 'W3 size')
    return dict(inputs=torch.from_numpy(inputs), expected=torch.from_numpy(expected),
                edit=torch.from_numpy(edit), unique=torch.from_numpy(np.concatenate(unique).astype(np.int64)))


def _quotas(tree, count, rng, path=()):
    if not isinstance(tree, dict):
        yield path, tree, count
        return
    names = sorted(tree)
    base, rem = divmod(count, len(names))
    extra = set(rng.permutation(len(names))[:rem])
    for i, name in enumerate(names):
        yield from _quotas(tree[name], base + int(i in extra), rng, (*path, name))


def _sample(templates, spans, phase, count, rng):
    tree = {}
    for family, t in templates.items():
        for (p, key), offsets in t.pools.items():
            if p == phase:
                node = tree.setdefault(family, {})
                for name in key[:-1]:
                    node = node.setdefault(name, {})
                node[key[-1]] = offsets
    ids = np.empty(count, np.int32)
    ledger, pos = {}, 0
    for path, offsets, n in _quotas(tree, count, rng):
        family = path[0]
        start, groups = spans[family]
        pool = groups*len(offsets)
        alias, pick = np.divmod(rng.integers(pool, size=n), len(offsets))
        ids[pos:pos+n] = start + alias*SIZES[family] + np.asarray(offsets)[pick]
        ledger['/'.join(path)] = dict(count=n, pool=pool)
        pos += n
    require(pos == count, 'practice quota')
    rng.shuffle(ids)
    return ids, ledger


def _pack(dest, inputs, expected, ids, phase):
    y = expected[ids]
    require((y[..., 0] == int(phase != 0)).all(), 'practice action')
    dest[..., :64] = inputs[ids, :64]
    dest[..., 64:68] = y[..., 1:5] if phase == 2 else 0
    dest[..., 68] = int(phase == 1)
    dest[..., 69:71] = dest[..., 58:60]
    dest[..., 71] = 0 if phase == 1 else y[..., 5]


def practice(data):
    inputs, expected = data['inputs'].numpy(), data['expected'].numpy()
    require(inputs.shape == (N, 75) and expected.shape == (N, 6) and
            inputs.dtype == expected.dtype == np.uint8, 'practice block')
    pos, spans = 0, {}
    for coord in _coordinates('train'):
        family = coord[0]
        end = pos + 4*SIZES[family]
        _validate(inputs[pos:end], coord)
        start, groups = spans.get(family, (pos, 0))
        spans[family] = start, groups+4
        pos = end
    require(pos == N, 'education size')
    rng = np.random.Generator(np.random.PCG64(SEED))
    templates = _templates()
    out = np.empty((STEPS, 24, 72), np.uint8)
    ledger = dict(seed=SEED, generator='PCG64', numpy=np.__version__, steps=STEPS, phases={})
    for phase, name in enumerate(PHASES):
        ids, counts = _sample(templates, spans, phase, STEPS*8, rng)
        ledger['phases'][name] = counts
        ids = ids.reshape(STEPS, 8)
        lanes = slice(phase*8, phase*8+8)
        for begin in range(0, STEPS, 8192):
            rows = slice(begin, begin+8192)
            _pack(out[rows, lanes], inputs, expected, ids[rows], phase)
    ledger['sha256'] = sha256(out).hexdigest()
    return torch.from_numpy(out), ledger
