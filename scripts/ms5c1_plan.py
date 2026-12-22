"""Deterministic MS5C.1 reservations and practice audit. No learned model is run."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
from random import Random

from . import ms5b2_data as b2, ms5b2a_worlds as b2a, ms5c_worlds as c
from .ms5c_preflight import probe_rows
from .s18_frames import NAMES
from .s18b_data import _event, resolve
from .s18b_ground import grounded
from .s18b_prepare import digest, encode_rows, inventory
from .s18b_schema import records

CONTROLS = ('repeat', 'scope', 'dimension')
PINNED = ('7e23e02112bf8d76a41c22c2cf493488db8606a1cb60d088996df008e30eb474',
          '780506d3e98edfa8f683ff20ed1245afd80d7a6b470f19668cfd984b91c54560')


def pin(data):
    return digest(json.dumps(data, sort_keys=True).encode())


def controls(key, rng, used):
    """Repetition reverses the old cue. Scope and dimension hold passage fixed."""
    if key not in CONTROLS:
        raise ValueError(key)
    draws = c._Draws(rng, used)
    settings = list(product(b2._DIMS, (False, True), (False, True), (False, True), range(4)))
    rng.shuffle(settings)
    for q, swap, inverse, reverse, pos in settings:
        a, b, x, d = draws.sample(NAMES, 4)
        used.add(b2._group((a, b, x, d)))
        other = 'heavier' if q == 'older' else 'older'

        def query(dim, u, v):
            if swap:
                u, v = v, u
            return _event(dim, u, recipient=v)

        def edge(dim, u, v):
            if reverse != inverse:
                u, v = v, u
            pred = c.base._INVERSE[dim] if inverse else dim
            return _event(pred, u, recipient=v, polarity='+')

        ac, bd = edge(q, a, x), edge(q, b, d)
        ask = query(q, a, x)
        if key == 'repeat':
            twins = [((ac, edge(q, x, a), bd), ask), ((ac, ac, bd), ask)]
        elif key == 'scope':
            facts = (ac, bd, edge(q, d, b))
            if pos >= 2:
                # Both pairs occur twice. Scope cannot be read from frequency.
                facts += (ac,)
            twins = [(facts, query(q, b, d)), (facts, ask)]
        else:
            facts = (ac, edge(other, b, d))
            twins = [(facts, query(other, a, x)), (facts, ask)]
        order = list(range(len(twins[0][0])))
        shift = (pos//2 + swap + inverse - reverse + (q == 'older')) % len(order)
        order = order[shift:] + order[:shift]
        if pos % 2:
            order.reverse()
        if key == 'scope':
            rng.shuffle(order)
        for facts, question in twins:
            row = b2._render(c._Order(order), facts, question)
            row['family'] = key
            yield row


def _comparisons(panel):
    return {r['group'] for key, rows in panel.items() if key not in c.REGRESSION for r in rows}


def reserve():
    """Return reader panels, reserved swap assignments, and all forbidden practice groups."""
    reader = c.panels()
    if tuple(map(pin, reader)) != PINNED:
        raise ValueError('MS5C.0 split drift')
    probe = probe_rows()
    if pin(probe) != 'c34ef6edec1958e89b3829f183f5cb80f802089fc6adee32d7f226cd54ecb8a3':
        raise ValueError('MS5C.0 diagnostic drift')
    # Practice may reuse C education, but never an evaluated comparison group.
    forbidden = set(b2._history()[0])
    for panel in (b2.panels(), *c.b2b.panels(), *reader):
        forbidden.update(_comparisons(panel))
    for names in b2a._assignments():
        forbidden.update((b2._group(names.values()), b2._group(names[k] for k in 'ABC')))
    forbidden.update(row['group'] for row in probe)
    used, _ = c._history()
    used.update(forbidden)
    before = used.copy()
    rng = Random(19012)
    for panel in reader:
        for key in CONTROLS:
            panel[key] = list(controls(key, rng, used))
    # Reserve *groups*, not future answers. No scarce two-person draws.
    rng = Random(19013)
    draws = c._Draws(rng, used)
    swap = {}
    for split in ('validation', 'confirmation'):
        swap[split] = {}
        for key, size in [('direct', 4), ('independent', 4), ('edge', 3), ('mixed', 3), ('reconnect', 5)]:
            groups = []
            for _ in range(64):
                group = b2._group(draws.sample(NAMES, size))
                used.add(group)
                groups.append(group)
            swap[split][key] = groups
    if len(used-before) != 2*64*(len(CONTROLS)+5):
        raise ValueError('reservations overlap')
    forbidden.update(used-before)
    return reader, swap, frozenset(forbidden)


def batch(step, excluded):
    """One shuffled batch of 24 clean examples and direct targets."""
    from .ms5c1_practice import practice
    familiar = [row for row in grounded(step) if row['family'] != 'comparison']
    comparisons = practice(step, excluded)
    if len(familiar) != 14 or len(comparisons) != 10:
        raise ValueError('wrong practice allocation')
    rows = familiar + comparisons
    Random(f'19011:order:{step}').shuffle(rows)
    return rows


def audit():
    reader, swap, excluded = reserve()
    labels, tok = inventory(row for step in range(256) for row in grounded(step))
    for panel in reader:
        for rows in panel.values():
            encode_rows(rows, labels, tok)
    stream = sha256()
    counts, groups, familiar = defaultdict(Counter), set(), Counter()
    seen = set()
    for step in range(5000):
        bits = []
        for row in batch(step, excluded):
            facts, q, ans = row['facts'], row['query'], row['answer']
            if resolve(facts, q) != ans:
                raise ValueError('not a direct target')
            bits.append((records(facts, q), ans))
            if 'kind' not in row:
                familiar[row['family']] += 1
                seen.add((tuple(sorted(facts)), q))
                continue
            edges = (*facts, q)
            group = b2._group({e[i] for e in edges for i in (1, 4)})
            if group != row['group'] or group in excluded or any(
                    frozenset((e[1], e[4])) not in b2._ALLOWED for e in edges):
                raise ValueError('unsafe or reserved practice group')
            groups.add(group)
            outcome = 'name' if ans[0] in NAMES else ans[0]
            counts['kind'][row['kind']] += 1
            counts['query'][q[0]] += 1
            counts['predicate'].update(e[0] for e in facts)
            counts['length:'+outcome][str(len(facts))] += 1
            if outcome == 'name':
                counts['winner']['first' if q[1] == ans[0] else 'second'] += 1
            for i, e in enumerate(facts):
                if {e[1], e[4]} == {q[1], q[4]}:
                    counts['queried_pair_position:'+str(len(facts))][str(i+1)] += 1
        stream.update(json.dumps(bits, separators=(',', ':')).encode()+b'\n')
    singles = {b2._group(p) for p in combinations(NAMES, 2)}
    overlaps = [{k: sum((tuple(sorted(r['facts'])), r['query']) in seen for r in panel[k])
                 for k in c.REGRESSION} for panel in reader]
    return dict(reader=list(map(pin, reader)), downstream=pin(swap),
                downstream_groups={s: {k: len(v) for k, v in p.items()} for s, p in swap.items()},
                exclusions=pin(sorted(excluded)), excluded_groups=len(excluded),
                practice_groups=len(groups), practice_singles=len(groups & singles),
                practice_overlap=len(groups & excluded), stream=stream.hexdigest(),
                comparison=counts, familiar=familiar, familiar_train_structure_overlap=overlaps)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    result = audit()
    if args.write:
        with args.report.open('x') as out:
            json.dump(result, out, sort_keys=True, indent=2)
            out.write('\n')
    elif json.loads(args.report.read_bytes()) != result:
        raise ValueError('inventory changed')
    print('Verified reservations and 120,000 direct practice targets:', result['stream'])
