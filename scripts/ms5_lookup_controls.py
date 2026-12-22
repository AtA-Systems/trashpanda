"""Synthetic E.1 transport controls. Supplied categorical fields, not language inference."""
from collections import Counter
import json

import torch

from trashpanda.cognition.lookup import Domain, Hit, Initial, Lookup, Miss, execute
from . import ms5e0b as b, ms5e1_fixtures as frozen
from .s18b_schema import Codec

# A local categorical alphabet, not a checkpoint vocabulary or a task split.
LABELS = ('', '<end>', 'at', '+', '-', b.MISSING, b.CONFLICT, *b.OBJECTS, *b.COLORS, *b.ROOMS)
DOMAIN = Domain(*(frozenset(map(LABELS.index, bank)) for bank in (b.OBJECTS, b.COLORS, b.ROOMS)),
                len(LABELS))


def substitute(key, field):
    bank = (b.OBJECTS, b.COLORS)[field]
    other = list(key)
    other[field] = bank[(bank.index(key[field]) + 1) % len(bank)]
    return tuple(other)


def cases():
    """Keep the frozen fact orders and matched sign flips; cross stores within each input."""
    base = {r['tag']: r for r in frozen.cases()}
    for i, p in enumerate(b.ROOMS):
        a, c, n = (b.ROOMS[(i + j) % 8] for j in (1, 2, 3))
        x = base[f'{i}/bare/hit']['key']
        y, z = substitute(x, 1), substitute(x, 0)

        def variants(tag, facts, key, local=b.MISSING, excluded=()):
            call = local == b.MISSING

            def row(kind, reply, target, fault=False):
                return dict(tag=f'{i}/{tag}/{kind}', facts=facts, key=key, local=local,
                            reply=reply, target=target, fault=fault, call=call)

            if not call:
                yield row('local', (*key, n), local)
                yield row('hidden_change', None, local)
                return
            yield row('hit', (*key, a), a)
            yield row('changed', (*key, c), c)
            yield row('miss', None, b.MISSING)
            for field, name in enumerate(('wrong_object', 'wrong_color')):
                yield row(name, (*substitute(key, field), a), b.MISSING, True)
            for j, room in enumerate(excluded):
                yield row(f'excluded{j}', (*key, room), b.CONFLICT)

        for tag, key in zip(('bare', 'bare0', 'bare1'), (x, y, z)):
            yield from variants(tag, (), key)
        for j in range(2):
            pair = base[f'{i}/pair{j}/local']['facts']
            yield from variants(f'pair{j}', pair, x, p)
            for k, key in enumerate((y, z)):
                yield from variants(f'pair{j}/absent{k}', pair, key)
            six = base[f'{i}/six{j}/local']['facts']
            yield from variants(f'six{j}', six, (x, y)[j], p)
            yield from variants(f'six{j}/conflict', six, z, b.CONFLICT)
            yield from variants(f'six{j}/negative', six, (y, x)[j], excluded=(p, n))


def supplied(codec, row):
    grid = torch.zeros(1, 8, 8, dtype=torch.long)
    for j, fact in enumerate(row['facts']):
        grid[0, j] = torch.tensor(list(map(LABELS.index, fact)))
    grid[0, -1] = torch.tensor(list(map(LABELS.index, b.parent.query(row['key']))))
    return codec.events(grid)


def challenges(rows):
    for i in range(8):
        for name, tag in frozen.CHALLENGES.items():
            suffix = tag.split('/', 1)[1]
            if name == 'blind_copy':
                for j in range(2):
                    yield name, rows[f'{i}/{suffix}{j}']
            else:
                yield name, rows[f'{i}/{suffix}']
        yield 'wrong_object_right_room', rows[f'{i}/bare/hit']


class Shortcut(frozen.Shortcut):
    """Rotate the frozen anchor-zero constants so a wrong action never becomes correct."""
    def __call__(self, wire, state):
        if self.name in ('wrong_key_right_room', 'wrong_object_right_room'):
            q = self.codec.unpack_events(wire)[0, -1].tolist()
            key = self.labels[q[2]], self.labels[q[3]]
            if isinstance(state, Initial):
                other = substitute(key, int(self.name == 'wrong_key_right_room'))
                return Lookup(*map(self.labels.index, other))
            # Deliberately guess the right room after the wrong request misses.
            i = next(i for i in range(8) if key == (b.OBJECTS[i % 4], b.COLORS[i // 2]))
            return frozen.finish(self.labels, b.ROOMS[(i + 1) % 8])
        if self.name == 'wrong_finish' and isinstance(state, Hit):
            room = b.ROOMS.index(self.labels[state.room_id])
            return frozen.finish(self.labels, b.ROOMS[(room + 1) % 8])
        return super().__call__(wire, state)


def observe(codec, row, shortcut=None):
    events = supplied(codec, row)
    policy = (frozen.Reference(codec, LABELS) if shortcut is None else
              Shortcut(codec, LABELS, shortcut))
    source = frozen.source(row, LABELS)
    states, requests = [], []

    def step(wire, state):
        states.append((wire.values.numpy().tobytes(), wire.valid.numpy().tobytes(), state))
        return policy(wire, state)

    def dispatch(request):
        requests.append(request)
        return source(request)

    trace = execute(events, step, dispatch, DOMAIN)
    raw = events.values.numpy().tobytes(), events.valid.numpy().tobytes()
    if any(item[:2] != raw for item in states):
        raise AssertionError(row['tag'])
    return trace, requests, [item[2] for item in states]


def expected(row):
    requests, states, actions, responses = [], [Initial()], [], []
    if row['call']:
        o, c = map(LABELS.index, row['key'])
        requests.append(Lookup(o, c))
        actions.append(dict(kind='lookup', object=o, color=c))
        if row['reply'] is None:
            states.append(Miss())
            responses.append(dict(kind='miss'))
        else:
            o, c, r = map(LABELS.index, row['reply'])
            states.append(Hit(o, c, r))
            responses.append(dict(kind='hit', object=o, color=c, room=r))
    actions.append(dict(kind='finish', ids=[LABELS.index(row['target']), 1, 0, 0, 0]))
    return (dict(actions=actions, responses=responses, core_calls=len(states),
                 lookups=len(requests), error=None), requests, states)


def run():
    codec = Codec(len(LABELS))
    rows = {row['tag']: row for row in cases()}
    counts = Counter()
    for row in rows.values():
        if observe(codec, row) != expected(row):
            raise AssertionError(row['tag'])
        counts['lookup' if row['call'] else 'direct'] += 1
    for name, row in challenges(rows):
        actual = observe(codec, row, name)
        if actual == expected(row) or actual[0]['error'] != ('invalid_answer' if name == 'blank' else None):
            raise AssertionError((name, row['tag']))
        counts['counterexamples'] += 1
    return dict(counts)


if __name__ == '__main__':
    print(json.dumps(run(), sort_keys=True))
