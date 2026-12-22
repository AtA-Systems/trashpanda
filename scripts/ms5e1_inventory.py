"""Offline location capacity only. Run python -m scripts.ms5e1_inventory at repo root."""
from collections import Counter
from itertools import combinations, product
from math import comb
import json
from pathlib import Path

from . import ms5e0 as e, ms5e0b as b, s18b_data as data
from .ms5c1_plan import pin
from .s18b_ground import grounded

ROOT = Path('reports/cognition')
ALL = set(data._ITEMS)
PAIRS = {frozenset(p) for p in combinations(data._ROOMS, 2)}
NAMES = {data._item(*k)[0]: k for k in ALL}
BLOCKED = {k: {p for x, p in data._RESERVED if x == name} for name, k in NAMES.items()}
# Replay only the polarity subsequence of the historical retention generators.
# People-group exclusions cannot reject items: groups. C.1 reuses the C.0 reader.
PANELS = [('B.1', 190020, 128), ('B.2', 290031, 128), ('B.2b', 390070, 256),
          ('C.1', 490090, 256), ('C.2', 490090, 256), ('C.3', 490090, 256), ('C.4', 490090, 128)]


def locations(start, steps):
    for step in range(start, start + steps):
        for row in grounded(step):
            if row['family'] == 'polarity':
                yield row


def prompts(row):
    return {(lang, row['passage'][lang], row['question'][lang]) for lang in ('en', 'es')}


def retention():
    seen = set()
    for name, start, count in PANELS:
        rows = []
        for row in locations(start, 5000):
            ids = prompts(row)
            if seen.isdisjoint(ids):
                rows.append(row)
                seen.update(ids)
                if len(rows) == count:
                    break
        if len(rows) != count:
            raise ValueError('retention replay exhausted')
        yield name, rows


def group(facts):
    return frozenset(f[2:4] for f in facts)


def history(rows):
    groups, ids, pairs = set(), set(), set()
    queries, mentions = Counter(), Counter()
    for r in rows:
        keys = group(r['facts'])
        groups.add(keys)
        ids.update(prompts(r))
        queries[r['query'][2:4]] += 1
        mentions.update(keys)
        rooms = frozenset(f[5] for f in r['facts'])
        pairs.update((k, rooms) for k in keys)
    if any(len(p) != 2 or p in BLOCKED[k] for k, p in pairs):
        raise ValueError('18A overlap')
    stats = dict(rows=len(rows), prompts=len(ids), passages=len({p[:2] for p in ids}),
                 questions=len({p[::2] for p in ids}), groups=counts(groups),
                 query_keys=len(queries), mentioned_keys=len(mentions), key_pairs=len(pairs))
    return stats, groups, ids, pairs, queries, mentions


def counts(groups):
    return {str(n): sum(len(g) == n for g in groups) for n in (1, 3)}


def foils(keys):
    def axis(i):
        sizes = Counter(k[i] for k in keys)
        return dict(directed=sum(n*(n-1) for n in sizes.values()), minimum=min(sizes.values())-1)
    return dict(keys=len(keys), same_object=axis(0), same_color=axis(1),
                key_pairs=sum(len(PAIRS - BLOCKED[k]) for k in keys))


def probes():
    rows = {s: e.probes(s) for s in e.SHAPES}
    blocks = b.stimuli()
    plan = json.loads((ROOT/'ms5e0b.json').read_bytes())['plan']
    if (pin(rows) != json.loads((ROOT/'ms5e0.json').read_bytes())['freeze']['panel'] or
            pin({s: [f for f, _ in v] for s, v in blocks.items()}) != plan['panel'] or
            tuple(map(tuple, plan['keys'])) != b.KEYS):
        raise ValueError('retired panel drift')
    prior = [r for block in rows.values() for r in block]
    later = [f for block in blocks.values() for f, _ in block]
    return dict(E0=dict(groups=counts({group(r['facts']) for r in prior}),
                        prompts=len(set().union(*map(prompts, prior))), questions=2*len(e.KEYS)),
                E0b=dict(groups=counts({group(f) for f in later}), passages=2*len(set(later)),
                         questions=2*len(b.KEYS), offline_crossings=2*len(later)*len(b.KEYS)))


def witness(keys, spent):
    """Count interchangeable blocks, not split assignments. Roles are disjoint even within a block."""
    colors = list(dict(data.f.COLORS))
    objects = [x for x, _ in data.f.OBJECTS if all((x, c) in keys for c in colors)]
    cycle = {frozenset((r, data._ROOMS[i-1])) for i, r in enumerate(data._ROOMS)}
    blocks = 0
    floors = [len(PAIRS), len(cycle)]
    for i, j in product(range(0, len(objects)-3, 4), range(0, len(colors)-3, 4)):
        roles = [set() for _ in range(4)]
        for x, y in product(range(4), repeat=2):
            roles[(x+y) % 4].add((objects[i+x], colors[j+y]))
        requests, left, right, faults = roles
        for q in requests:
            if not all(any(k[a] == q[a] for k in faults) for a in (0, 1)):
                raise ValueError('missing fault')
            # Check both choices of which distractor component matches the query.
            possible = []
            for a in (0, 1):
                x, = (k for k in left if k[a] == q[a])
                y, = (k for k in right if k[1-a] == q[1-a])
                if frozenset((q, x, y)) in spent:
                    continue
                for z in (left | right) - {x, y}:
                    if frozenset((x, y, z)) in spent:
                        continue
                    safe = PAIRS.difference(*(BLOCKED[k] for k in (q, x, y, z)))
                    possible.append((len(safe), len(safe & cycle)))
            if not possible:
                raise ValueError('no fresh matched and absent groups')
            for n in range(2):
                floors[n] = min(floors[n], min(p[n] for p in possible))
        blocks += 1
    if blocks < 8 or floors[1] < 1:
        raise ValueError('insufficient capacity')
    return dict(full_objects=len(objects), blocks=blocks, requests_per_block=4,
                keys_per_block=16, min_pairs=floors[0], min_cycle_pairs=floors[1])


def paired_capacity(keys, used):
    """Two statements about the query, not a one-statement passage."""
    fresh = Counter()
    for key in keys:
        question = e.questions(key)
        for pair in PAIRS - BLOCKED[key]:
            for p, n in (sorted(pair), sorted(pair, reverse=True)):
                pos, neg = b.fact(key, p, '+'), b.fact(key, n, '-')
                for label, facts in [('positive_first', (pos, neg)), ('negative_first', (neg, pos)),
                                     ('two_negative', (b.fact(key, p, '-'), neg))]:
                    if all((lang, b.render(facts, lang), q) not in used for lang, q in question.items()):
                        fresh[label] += 1
    return dict(fresh)


def inventory():
    train, tg, tp, tr, tq, tm = history(list(locations(0, 5000)))
    panels = dict(retention())
    prior, pg, pp, pr, pq, pm = history([r for rows in panels.values() for r in rows])
    prior.update(panel_hashes={k: pin(v) for k, v in panels.items()}, training_prompts=len(tp & pp),
                 training_groups=counts(tg & pg))
    bank = {frozenset(NAMES[x[0]] for x in (args[0], *args[3:]))
            for _, family, *_, args in data.bank.worlds() if family == 'polarity'}
    first = ALL - set(e.KEYS)
    keys = first - set(b.KEYS)
    if len(keys) != 176 or not keys <= tq.keys() & tm.keys():
        raise ValueError('key inventory drift')
    stages = {}
    used = set()
    for label, groups in [('initial', set()), ('18A', bank), ('training', tg), ('retention', pg)]:
        used.update(g for g in groups if g <= keys)
        stages[label] = {n: comb(len(keys), int(n))-v for n, v in counts(used).items()}
    exposed = tr | pr
    details = {name: dict(training_queries=tq[k], training_mentions=tm[k], prior_queries=pq[k],
                          prior_mentions=pm[k], reserved=[sorted(p) for p in sorted(BLOCKED[k], key=sorted)],
                          unseen_pairs=len({p for p in PAIRS-BLOCKED[k] if (k, p) not in exposed}))
               for name, k in NAMES.items() if k in keys}
    return dict(training=train, retention=prior, retired=probes(), bank_groups=counts(bank),
                bank_pairs=len(data._RESERVED), all=foils(ALL), after_E0=foils(first), after_E0b=foils(keys),
                remaining_groups=stages, keys=details, never_queried=len(keys-pq.keys()),
                fresh_paired=paired_capacity(keys, tp | pp),
                unseen_after_training=foils(keys)['key_pairs']-sum(k in keys for k, _ in tr),
                unseen_after_retention=sum(v['unseen_pairs'] for v in details.values()),
                never_mentioned=len(keys-pm.keys()), bound=witness(keys, used))


if __name__ == '__main__':
    result = inventory()
    path = ROOT/'ms5e1-inventory.json'
    path.write_text(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False) + '\n')
    print(path, result['bound'])
