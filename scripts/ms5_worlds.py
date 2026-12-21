"""MS5 diagnostic pairs. Import only frames: s18b_data reserves panel worlds on import."""
from itertools import product
from random import Random

from . import s18_frames as f


_INVERSE = {'older': 'younger', 'younger': 'older', 'heavier': 'lighter', 'lighter': 'heavier'}
_ES = {'older': 'es mayor que', 'younger': 'es menor que',
       'heavier': 'pesa más que', 'lighter': 'pesa menos que'}
_MISSING = f.STATUS['missing'][0]
# Each two-letter token is a directed edge, before any global reversal.
_PAIRS = {
    'direct': ('AC', 'CA'),
    'edge': ('AB BC', 'AB CB'),
    'reconnect': ('AB BC DE', 'AB BE DC'),
    'irrelevant': ('AC BD', 'AC DB'),
}


def _valid(event, sign):
    return (isinstance(event, (tuple, list)) and len(event) == 8
            and all(isinstance(x, str) for x in event)
            and event[0] in _INVERSE and event[6] == sign
            and event[1].strip() and event[4].strip() and event[1] != event[4])


def infer(facts, query):
    """Return the unique endpoint reaching the other via positive comparisons."""
    if not _valid(query, '') or not isinstance(facts, (tuple, list)):
        return _MISSING
    q, x, y = query[0], query[1], query[4]
    graph = {}
    for fact in facts:
        if not _valid(fact, '+'):
            continue
        pred, a, b = fact[0], fact[1], fact[4]
        if pred == _INVERSE[q]:
            a, b = b, a
        elif pred != q:
            continue
        graph.setdefault(a, set()).add(b)

    def reaches(start, end):
        pending, seen = [start], set()
        while pending:
            node = pending.pop()
            if node == end:
                return True
            if node not in seen:
                seen.add(node)
                pending.extend(graph.get(node, ()))
        return False

    forward, backward = reaches(x, y), reaches(y, x)
    if forward == backward:
        return _MISSING
    return x if forward else y


def _row(family, names, edges, order, q, swap, inverse, reverse):
    x, y = (names[k] for k in ('CA' if swap else 'AC'))
    query = (q, x, '', '', y, '', '', '')
    question = {'en': f'Who is {q}, {x} or {y}?', 'es': f'¿Quién {_ES[q][:-4]}, {x} o {y}?'}
    pred = _INVERSE[q] if inverse else q
    facts, en, es = [], [], []
    answer = _MISSING
    for index in order:
        a, b = (names[k] for k in edges[index])
        if reverse:
            a, b = b, a
        if {a, b} == {x, y}:
            answer = a
        if inverse:
            a, b = b, a
        facts.append((pred, a, '', '', b, '', '+', ''))
        en.append(f'{a} is {pred} than {b}.')
        es.append(f'{a} {_ES[pred]} {b}.')
    passage = {'en': ' '.join(en), 'es': ' '.join(es)}
    text = {'en': answer, 'es': f.STATUS['missing'][1] if answer == _MISSING else answer}
    group = 'people:' + '|'.join(sorted(names.values()))
    return dict(family=family, passage=passage, question=question, facts=tuple(facts),
                query=query, answer=(answer,), text=text, group=group, transitive=infer(facts, query))


def worlds():
    """64 balanced assignments per intervention; adjacent rows share all nuisance choices."""
    rng = Random(19001)
    rows = []
    for family, pair in _PAIRS.items():
        roles = sorted(set(''.join(pair)) - {' '})
        used = set()
        conditions = list(product(('older', 'heavier'), (False, True), (False, True),
                                  (False, True), range(4)))
        rng.shuffle(conditions)
        for q, swap, inverse, reverse, position in conditions:
            people = rng.sample(f.NAMES, len(roles))
            while frozenset(people) in used:
                people = rng.sample(f.NAMES, len(roles))
            used.add(frozenset(people))
            names = dict(zip(roles, people))
            order = list(range(len(pair[0].split())))
            if len(order) == 3:
                # Rotate the distractor, pairing each permutation with its reverse.
                shift = (position // 2 + swap + inverse - reverse + (q == 'older')) % 3
                order = order[shift:] + order[:shift]
            if position % 2:
                order.reverse()
            for side in pair:
                rows.append(_row(family, names, side.split(), order, q, swap, inverse, reverse))
    return rows
