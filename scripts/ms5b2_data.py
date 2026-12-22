"""MS5B.2 fresh panels and step-addressed, direct-evidence-only B/C pairs."""
from functools import lru_cache
from itertools import combinations
from random import Random

from . import ms5_worlds as base, ms5b_worlds as previous, s18b_data as data
from .s18b_ground import grounded


_SEED = 19003
_DIMS = ('older', 'heavier')
_ALLOWED = {frozenset(pair) for pair in data._PAIRS}
# All three pairs are safe, even when asking about the two outer endpoints.
_TRIANGLES = [triple for triple in combinations(data.f.NAMES, 3)
              if all(frozenset(pair) in _ALLOWED for pair in combinations(triple, 2))]


def _group(names):
    return 'people:' + '|'.join(sorted(names))


def _prompts(row):
    return {(lang, row['passage'][lang], row['question'][lang]) for lang in ('en', 'es')}


@lru_cache(maxsize=1)
def _history():
    old = previous.panels()
    comparisons = base.worlds() + [r for k in previous._PAIRS for r in old[k]]
    groups = frozenset(r['group'] for r in comparisons)
    prompts = set()
    for row in comparisons:
        prompts.update(_prompts(row))
    for key in previous._REGRESSION:
        for row in old[key]:
            prompts.update(_prompts(row))
    return groups, frozenset(prompts)


def exclusions(data):
    """Exact people groups: earlier comparisons and every current panel."""
    groups, _ = _history()
    return groups.union(r['group'] for rows in data.values() for r in rows
                        if r['group'].startswith('people:'))


def panels():
    groups, prompts = _history()
    rng = Random(_SEED)
    # Otherwise the familiar calibration rows could exhaust safe singletons.
    singles = [_group(p) for p in data._PAIRS if _group(p) not in groups]
    used = set(groups).union(rng.sample(singles, 40))
    blocks = {}
    for key in ('direct', 'independent', 'edge', 'reconnect', 'mixed', 'unfamiliar'):
        pair = previous._PAIRS['edge' if key == 'unfamiliar' else key]
        blocks[key] = list(previous._comparisons(rng, used, key, pair))
    for row in blocks['unfamiliar']:
        q, x, _, _, y, *_ = row['query']
        row['question'] = {'en': f'Between {x} and {y}, who is {q}?',
                           'es': f'Entre {x} y {y}, ¿quién {base._ES[q][:-4]}?'}

    seen = set(prompts)
    blocks.update({key: [] for key in previous._REGRESSION})
    for step in range(290031, 295031):
        for row in grounded(step):
            key = 'day' if row['family'] == 'context' else row['family']
            if key not in previous._REGRESSION or len(blocks[key]) == 128 or row['group'] in used:
                continue
            ids = _prompts(row)
            if seen.isdisjoint(ids):
                seen.update(ids)
                blocks[key].append(row)
        if all(len(blocks[key]) == 128 for key in previous._REGRESSION):
            return blocks
    raise RuntimeError('insufficient fresh calibration prompts')


def _layout(rng, count, shared, excluded):
    for _ in range(512):
        edges, people = [], set()
        if shared:
            a, b, c = rng.sample(rng.choice(_TRIANGLES), 3)
            edges.extend([(a, b), (c, b)])
            people.update((a, b, c))
        while len(edges) < count:
            pair = rng.choice(data._PAIRS)
            if people.isdisjoint(pair):
                edges.append(tuple(rng.sample(pair, 2)))
                people.update(pair)
        if _group(people) not in excluded:
            return edges
    raise ValueError('no available comparison group')


def _render(rng, facts, query):
    q, x, _, _, y, *_ = query
    lines = []
    for fact in facts:
        pred, a, _, _, b, *_ = fact
        lines.append((fact, f'{a} is {pred} than {b}.', f'{a} {base._ES[pred]} {b}.'))
    question = (f'Who is {q}, {x} or {y}?', f'¿Quién {base._ES[q][:-4]}, {x} o {y}?')
    return data._row(rng, 'comparison', lines, query, question)


def _pair(rng, dims, shared, excluded):
    dim = dims[0]
    edges = _layout(rng, len(dims), shared, excluded)
    chain = shared and dims[1] == dim and rng.choice((False, True))
    # Query a stated edge or a missing relation. Never label the flipped edge
    # directly: both arms receive identical targets, including on outer queries.
    q = dim
    if shared and rng.choice((False, True)):
        x, y = edges[0][0], edges[1][0]
    else:
        choices = [edge for i, edge in enumerate(edges) if i != 1 or not chain]
        x, y = rng.choice(choices)
    if rng.choice((False, True)):
        q = base._INVERSE[q]
    x, y = rng.sample((x, y), 2)
    query = data._event(q, x, recipient=y)

    reverse = rng.choice((False, True))
    left, right = [], []
    for i, (pred, (a, b)) in enumerate(zip(dims, edges)):
        if reverse:
            a, b = b, a
        if rng.choice((False, True)):
            pred, a, b = base._INVERSE[pred], b, a
        right.append(data._event(pred, a, recipient=b, polarity='+'))
        if chain and i == 1:
            a, b = b, a
        left.append(data._event(pred, a, recipient=b, polarity='+'))
    # _row shuffles its input. Replay exactly that permutation for the twin.
    state = rng.getstate()
    b_row = _render(rng, left, query)
    rng.setstate(state)
    return b_row, _render(rng, right, query)


def train_pairs(step, excluded):
    """Two matched (B, C) tuples per step; no state carried between steps."""
    rng = Random(f'{_SEED}:train:{step}')
    count = 1 + step % 4
    shared = count >= 2 and rng.randrange(4) != 0
    pattern = [0] + [rng.randrange(2) for _ in range(count - 1)]
    if shared:
        pattern[1] = int(rng.randrange(4) == 0)
    # Complement the dimensions so both facts and queries balance each step.
    return [_pair(rng, [dims[i] for i in pattern], shared, excluded)
            for dims in (_DIMS, _DIMS[::-1])]
