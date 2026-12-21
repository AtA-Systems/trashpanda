"""18Z CPU world reservations and paired panels. Train via s18y_data.stream(..., 'A4', frames)."""
from collections import Counter
from itertools import combinations, product
import json
from random import Random

from .s18_frames import SENSES
from .s18b_data import _event
from .s18b_prepare import digest
from .s18b2_alloc import NAMES, WORDS, capacity, edges, key, old_worlds, pilot_worlds, pools
from .s18x_data import TASKS, bind, example, realize
from .s18x_reviewed import TRAIN
from .s18y_alloc import allocate as allocate_y
from .s18z_capacity import activity, reserve


def _held(task, deck, skip):
    if task in ('study', 'cook'):
        return activity(task, deck, skip)
    if task not in WORDS:
        return deck, pools(task, 0), pools(task, 1)
    known = sorted({p for w in deck for p in w[1]})
    unseen = sorted(set(NAMES) - set(known))
    if len(unseen) != 8:
        raise ValueError(f'{task}: lexical partition changed')
    groups = [[key(task, a+b) for a, b in product(combinations(group, 2), combinations(known, 2))]
              for group in (unseen[:4], unseen[4:])]
    return deck, *groups


def _sample(task, label, candidates, n, seen):
    rng = Random(f'18z:{label}:{task}')
    if task not in WORDS:
        return rng.sample(candidates, n)
    # Each quartet queries each unseen name once, with a different unseen
    # partner. Rotate the matching across blocks and draw foils without reuse
    # of a world. Recover the query from the same four names at render time.
    names = sorted({p for w in candidates for p in w[1] if (task, p) not in seen})
    if len(names) != 4:
        raise ValueError('incomplete lexical H partition')
    buckets = {pair: [] for pair in combinations(names, 2)}
    for w in candidates:
        buckets[tuple(p for p in w[1] if p in names)].append(w)
    for group in buckets.values():
        rng.shuffle(group)
    result = []
    for i in range(n):
        q = _query_index(task, label, i)
        partner = (q + 1 + (i//4) % 3) % 4
        result.append(buckets[tuple(sorted((names[q], names[partner])))].pop())
    return result


def _query_index(task, label, i):
    return Random(f'18z:query:{task}:{label}:{i//4}').sample(range(4), 4)[i % 4]


def allocate(pack):
    """Return panels, status prefix and ordered A4 deck per task, plus JSON proof."""
    previous, _ = allocate_y(pack)
    old = old_worlds(pack)
    pilot = pilot_worlds(old)
    prior = {}
    capacity(old, pilot, allocation=prior)
    skip = old | {w for group in pilot.values() for w in group}
    skip.update(w for study in (prior, previous) for panels, _, _ in study.values()
                for group in panels.values() for w in group)
    result, proof = {}, {}
    for task, (_, _, original) in previous.items():
        deck, monitor, locked = _held(task, original, skip)
        supported = reserve(deck, 128)
        Random('18z:S:'+task).shuffle(supported)
        reserved = set(supported)
        large = [w for w in deck if w not in reserved]
        training = set(large)
        seen = Counter(e for w in training for e in edges(w))
        minimum = min(seen[e] for w in supported for e in edges(w))
        if (len(training) != len(large) or len(reserved) != 128 or minimum < 5
                or (training | reserved) & skip):
            raise ValueError(f'{task}: invalid support or prior overlap')
        chosen = {'rate-S': supported[:32], 'monitor-S': supported[32:64], 'locked-S': supported[64:]}
        held, counts = set(), {}
        for label, group, n in [('monitor-H', monitor, 32), ('locked-H', locked, 64)]:
            candidates = sorted({w for w in group if w not in skip and
                                 len(edges(w) - seen.keys()) == (2 if task in WORDS else len(edges(w)))})
            novel = {e for w in candidates for e in edges(w) if not seen[e]}
            if len(candidates) < n or novel & held:
                raise ValueError(f'{task}: incompatible held partitions')
            held.update(novel)
            counts[label] = len(candidates)
            chosen[label] = _sample(task, label, candidates, n, seen)
        evaluation = {w for group in chosen.values() for w in group}
        if len(evaluation) != 224 or evaluation & training:
            raise ValueError(f'{task}: shared world')
        result[task] = chosen, large[:3000], large
        proof[task] = dict(training=len(training), supported=len(reserved), min_witnesses=minimum,
                           monitor_candidates=counts['monitor-H'], locked_candidates=counts['locked-H'],
                           assignments=digest(json.dumps(result[task]).encode()))
    return result, proof


def _order(facts, task, i, side):
    # A randomized Latin square per wording block: every role occurs at
    # every position equally often, independently on each member.
    n = len(facts)
    rng = Random(f'18z:order:{task}:{i//4}:{side}')
    roles = rng.sample(facts, n)
    shift = rng.sample(range(4), 4)[i % 4] % n
    return roles[shift:] + roles[:shift]


def _pair(world, i, lang, frame, held, label, broad):
    task, names, _, _ = world
    rows = []
    if task in WORDS:
        rng = Random(f'18z:roles:{task}:{i}')
        if held:
            query = held[_query_index(task, label, i)]
            other, = [p for p in names if p in held and p != query]
            targets = [query, other]
            foils = rng.sample([p for p in names if p not in held], 2)
        else:
            people = rng.sample(names, 4)
            targets, foils = people[:2], people[2:]
        senses = SENSES['study' if task == 'study-noun' else task]
        def question(p):
            q = _event('sense', p)
            return q, bind(frame[2], q, lang)
        for side in (0, 1):
            first = side ^ (i % 2)
            foil = (i//2) % 2
            facts = []
            for p, v in zip(targets + foils, (first, 1-first, foil, 1-foil), strict=True):
                e = _event('sense', p, polarity='+', value=senses[v][0])
                facts.append((e, bind(frame[v], e, lang)))
            rows.append(example(_order(facts, task, i, side), question(targets[0])))
        if broad:
            rows.append(example(rows[0]['p'], question(targets[1])))
    else:
        for side in (0, 1):
            facts, q = realize(world, i, side, lang, frame)
            # Restore role order before balancing the shuffled 18Y facts.
            def role(row):
                e = row[0]
                target = e[2:4] == q[0][2:4] if task in ('at', 'give') else e[1] == q[0][1]
                return not target, e[6]
            rows.append(example(_order(sorted(facts, key=role), task, i, side), q))
        if broad:
            facts, q = realize(world, i, 0, lang, frame, other=task != 'at',
                               status=i % 3 if task == 'at' else None)
            # Preserve base order even when polarity or room is edited.
            original, _ = realize(world, i, 0, lang, frame)
            edits = dict(zip(original, facts, strict=True))
            rows.append(example([edits[row] for row in rows[0]['p']], q))
    if rows[0]['q'] != rows[1]['q'] or any(x['answer'] == rows[0]['answer'] for x in rows[1:]):
        raise ValueError(f'{task}: invalid contrast')
    return rows


def panel(pools, lang, split, frames, diagnostic=False):
    """Yield 18Y-style keyed pairs, reusing each world's roles across surfaces."""
    if split not in ('rate', 'monitor', 'locked') or (diagnostic and split != 'locked'):
        raise ValueError(split)
    n = 64 if split == 'locked' else 32
    broad = split == 'locked' and not diagnostic
    for task in TASKS[lang]:
        chosen, _, large = pools[task]
        bank = frames[task, lang]
        if len(bank) != (4 if diagnostic else n//4):
            raise ValueError(f'{task}: wrong frame count')
        for edge in ('S' if split == 'rate' else 'SH'):
            label = split+'-'+edge
            worlds = chosen[label]
            if len(worlds) != n:
                raise ValueError(f'{task}: wrong panel quota')
            held = []
            if task in WORDS and edge == 'H':
                known = {p for w in large for p in w[1]}
                held = sorted({p for w in worlds for p in w[1]} - known)
                if len(held) != 4 or any(len(set(w[1]) - known) != 2 for w in worlds):
                    raise ValueError(f'{task}: expected two unseen targets per lexical H world')
            for i, w in enumerate(worlds):
                for j, surface in enumerate('FLSB' if diagnostic else 'FU'):
                    if diagnostic:
                        frame = bank[j]
                    elif j:
                        frame = bank[i//4]
                    else:
                        frame = TRAIN[task, lang][(i//2) % 2]
                    base, changed, *extra = _pair(w, i, lang, frame, held, label, broad)
                    yield (task, i, surface+edge, 'bag'), (base, changed)
                    if broad:
                        yield (task, i, surface+edge, 'broad'), (base, extra[0])
                        yield (task, i, surface+edge, 'stable'), (base, example(base['p'][::-1], base['q'][0]))
