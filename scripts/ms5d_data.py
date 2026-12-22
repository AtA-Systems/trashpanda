"""MS5D assignments, separate symbolic targets and practice-only sampling."""
from collections import defaultdict
from itertools import product
from random import Random

from .ms5c1_plan import pin, reserve
from .ms5d_design import INDIRECT, PAIRS, data, twins, worlds
from .ms5d_inventory import populations

DOWNSTREAM = 'd193f83a1da7c6783c4e8ea64260d7cdcd61d7e854d52c75e360cd1bc7db3e2c'
SLOTS = ('direct', 'direct', 'independent', *INDIRECT, *INDIRECT, *INDIRECT)
FLAGS = (False, True)
DIMS = ('older', 'heavier')
MISSING = worlds._MISSING


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def assignments(family, people, order, dim, swap, inverse, reverse):
    """Check the two oracles against the protocol table, not against each other."""
    names = dict(zip('ABCDE'[:len(people)], people, strict=True))
    winner, loser = (people[2], people[0]) if reverse else (people[0], people[2])
    second = {'direct': loser, 'independent': winner}.get(family, MISSING)
    rows = []
    for side, (row, direct, path) in enumerate(twins(family, names, order, dim, swap, inverse, reverse)):
        expected = second if side else winner
        require(path == (expected,) and direct == ((MISSING if family in INDIRECT else expected),),
                'protocol target disagreement')
        rows.append(dict(row, order=order))
    return rows


def render(split, family, groups):
    seed = f'19021:{split}:{family}:'
    roles = Random(seed+'roles')
    settings = list(product(DIMS, FLAGS, FLAGS, FLAGS, range(4)))
    Random(seed+'settings').shuffle(settings)
    rows = []
    for group, (dim, swap, inverse, reverse, position) in zip(groups, settings, strict=True):
        people = sorted(group.removeprefix('people:').split('|'))
        require(data._group(people) == group and len(set(people)) == len(people), 'invalid group')
        roles.shuffle(people)
        order = list(range(len(PAIRS[family][0].split())))
        if len(order) == 3:
            shift = (position//2 + swap + inverse - reverse + (dim == 'older')) % 3
            order = order[shift:] + order[:shift]
        if position % 2:
            order.reverse()
        pair = assignments(family, people, order, dim, swap, inverse, reverse)
        require(all(r['group'] == group for r in pair), 'group drift')
        rows.extend(pair)
    require(sum(r['transitive'] == r['query'][1] for r in rows[::2]) == 32, 'winner imbalance')
    return rows


def panels(excluded):
    _, swap, _ = reserve()
    require(pin(swap) == DOWNSTREAM, 'reservation drift')
    groups = {g for split in swap.values() for block in split.values() for g in block}
    require(len(groups) == 640 and groups <= excluded, 'unprotected or duplicate groups')
    result = {s: {f: render(s, f, groups) for f, groups in split.items()} for s, split in swap.items()}
    prompts = {(lang, row['passage'][lang].casefold(), row['question'][lang].casefold())
               for split in result.values() for rows in split.values() for row in rows for lang in ('en', 'es')}
    require(len(prompts) == 2560, 'duplicate prompt')
    return result


def pools(excluded, inventory):
    result = {}
    for key, candidates, _ in populations():
        groups = defaultdict(list)
        for names in candidates:
            group = data._group(names)
            if group not in excluded:
                groups[group].append(names)
        expected = inventory['pools'][key]
        require(len(groups) == expected['groups'] and sum(map(len, groups.values())) == expected['assignments'],
                'practice population drift')
        pool = [sorted(groups[g]) for g in sorted(groups)]
        for family in key.split('_'):
            result[family] = pool
    return result


def batches(population, blocks=625):
    for block in range(blocks):
        settings = []
        for slot in range(len(SLOTS)):
            flags = list(product(DIMS, FLAGS, FLAGS))
            Random(f'19022:block:{block}:{slot}').shuffle(flags)
            settings.append(flags)
        for offset in range(8):
            step = block*8 + offset
            rng = Random(f'19022:sample:{step}')
            rows = []
            for slot, family in enumerate(SLOTS):
                people = rng.choice(rng.choice(population[family]))
                dim, reverse, swap = settings[slot][offset]
                order = list(range(len(PAIRS[family][0].split())))
                rng.shuffle(order)
                pair = assignments(family, people, order, dim, swap, rng.choice(FLAGS), reverse)
                rows.extend((row, people) for row in pair)
            require(sum(row['transitive'] == MISSING for row, _ in rows) == 9, 'practice target drift')
            Random(f'19022:shuffle:{step}').shuffle(rows)
            yield rows


def edge(event):
    return frozenset((event[1], event[4]))


def exposure(rows, asserted, queried):
    result = []
    for r in rows[::2]:
        safe = seen = -1
        if r['family'] in INDIRECT:
            bridges = [edge(f) for f, k in zip(r['facts'], r['order'], strict=True) if k < 2]
            require(len(bridges) == 2, 'bridge indexing')
            safe = sum(e in data._ALLOWED for e in bridges)
            seen = sum(e in asserted for e in bridges)
        result.append(dict(safe=safe, asserted=seen, queried=edge(r['query']) in queried))
    return result
