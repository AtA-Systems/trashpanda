"""Structural E.2 fixtures. Anonymous roles or retired E.0b keys only; never a split generator."""
from collections import Counter
from dataclasses import dataclass
from itertools import product

from . import ms5e0b as b
from .ms5d_data import require
from .ms5_role_capacity import rotation

# Lowercase = asserted, uppercase = excluded. Expected local decisions and
# excluded rooms on lookup are literal specifications, not inferred from facts.
# A leading '?' requires a lookup; '!' means conflict.
TABLE = {
    'S1': ('pN PN pP', ('P', '?PN')),
    'S2': ('PN pN pP', ('?PN', 'P')),
    'A1': ('P pN nPN', ('?P', 'P', '!')),
    'A2': ('p PN nPN', ('P', '?PN', '!')),
    'B1': ('pn PN pN', ('!', '?PN')),
    'B2': ('PN pn pN', ('?PN', '!')),
    **{'C'+r+s: (f'{r} PN pn{s}', ('?'+r, '?PN', '!')) for r, s in product('PN', repeat=2)},
    'D1': ('pN nP PN', ('P', 'N')),
    'D2': ('pP nN PN', ('!', '!')),
}
FAMILIES = ('same_object', 'same_color', 'absent', 'bare')
TWINS = (('S1', 'S2'), ('A1', 'A2'), ('B1', 'B2'), ('CPN', 'CNP'), ('D1', 'D2'))


@dataclass(frozen=True)
class Group:
    family: str
    index: int
    keys: tuple
    faults: dict
    rooms: tuple


def groups(retired=False):
    if retired:
        objects, colors, rooms = b.OBJECTS, b.COLORS * 2, b.ROOMS
    else:
        objects = tuple(f'o{i}' for i in range(4))
        colors = tuple(f'c{i}' for i in range(8))
        rooms = tuple(f'r{i}' for i in range(8))
    seen = set()
    for i, (queries, keys, faults) in enumerate(rotation(objects, colors, 1, 1)):
        # The first three translations use only k(0,0), +/-1 and +2 offsets.
        # On the retired grid map the anonymous color offsets modulo four.
        group, shape = divmod(i, 3)
        if retired and group:
            break
        if shape == 2:
            keys = (keys[2], keys[0], keys[1])
        require(frozenset(keys) not in seen and len(set(keys)) == 3, 'duplicate triple')
        seen.add(frozenset(keys))
        outside = {q: faults[2*j:2*j+2] for j, q in enumerate(queries)}
        for q, pair in outside.items():
            require(not set(pair).intersection(keys) and len(pair) == 2, 'outside foil')
            for axis, foil in enumerate(pair):
                require(foil[axis] != q[axis] and foil[1-axis] == q[1-axis], 'wrong axis')
        yield Group(FAMILIES[shape], group, keys, outside, rooms)
        if shape == 0:
            yield Group('bare', group, (), {queries[0]: outside[queries[0]]}, rooms)


@dataclass(frozen=True)
class Case:
    name: str
    row: str
    facts: tuple
    key: tuple
    local: str
    excluded: tuple
    foils: tuple
    rooms: tuple

    @property
    def call(self):
        return self.local == b.MISSING

    def versions(self):
        """(version type, source payload, expected final meaning)."""
        if not self.call:
            yield 'empty', None, self.local
            room = next(r for r in self.rooms if r != self.local)
            yield 'misleading', (*self.key, room), self.local
            return
        yield 'miss', None, b.MISSING
        for room in self.rooms:
            excluded = room in self.excluded
            yield 'excluded' if excluded else 'hit', (*self.key, room), b.CONFLICT if excluded else room
            for kind, foil in self.foils:
                yield kind, (*foil, room), b.MISSING


def layouts(group):
    if not group.keys:
        yield 'bare', (), tuple(group.rooms[(group.index+j) % 8] for j in range(4)), ()
        return
    for step, flip, swap, reverse in product((1, 3), range(2), range(2), range(2)):
        i = group.index % 8
        pair = [i, (i+step) % 8]
        if flip:
            pair.reverse()
        outside = [(i+j) % 8 for j in range(1, 8) if (i+j) % 8 not in pair][:2]
        rooms = tuple(group.rooms[j] for j in pair+outside)
        x, y, z = group.keys
        order = (0, 3, 1, 5, 2, 4)
        n = group.index % 6
        order = order[n:] + order[:n]
        yield f'{step}-{flip}{swap}{reverse}', ((y,x,z) if swap else (x,y,z)), rooms, order[::-1] if reverse else order


def passages(keys, rooms, order, retired=False):
    rows = {}
    for row, (spec, _) in TABLE.items():
        facts = [b.fact(key, rooms[int(ch.upper() == 'N')], '+' if ch.islower() else '-')
                 for key, signs in zip(keys, spec.split(), strict=True) for ch in signs]
        require(len(facts) == len(set(facts)) == 6, 'invalid facts')
        rows[row] = tuple(facts[j] for j in order)
    for left, right in TWINS:
        a, d = rows[left], rows[right]
        require([f[2:4] for f in a] == [f[2:4] for f in d] and
                Counter(f[5:7] for f in a) == Counter(f[5:7] for f in d), 'contrast drift')
        if retired:
            for lang in ('en', 'es'):
                require(Counter(b.render(a, lang).split()) == Counter(b.render(d, lang).split()), 'word bag')
    return rows


def cases(group, retired=False):
    for layout, keys, rooms, order in layouts(group):
        rows = passages(keys, rooms, order, retired) if keys else {'bare': ()}
        for row, facts in rows.items():
            if group.family in ('absent', 'bare'):
                jobs = [(next(iter(group.faults)), '?')]
            else:
                jobs = zip(keys, TABLE[row][1])
            for j, (key, target) in enumerate(jobs):
                call = target.startswith('?')
                local = b.MISSING if call else {'P': rooms[0], 'N': rooms[1], '!': b.CONFLICT}[target]
                excluded = tuple(rooms['PN'.index(ch)] for ch in target[1:])
                foils = []
                if call:
                    for origin, bank in [('outside', group.faults[key]), ('inside', keys)]:
                        for k in bank:
                            if (key[0] == k[0]) != (key[1] == k[1]):
                                field = 'object' if key[0] != k[0] else 'color'
                                foils.append((origin+'_'+field, k))
                    require(len(foils) == {'bare': 2, 'absent': 4}.get(group.family,
                            4 if group.keys and key == group.keys[0] else 3), 'foil count')
                name = f'{group.family}/{group.index}/{layout}/{row}/{j}'
                yield Case(name, row, facts, key, local, excluded, tuple(foils), rooms)
