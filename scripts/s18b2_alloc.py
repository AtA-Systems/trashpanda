"""CPU capacity probe for 18B2. Abstract worlds only, no texts or panel scoring."""
from collections import Counter
from itertools import combinations, product
import json
from random import Random

from . import s18_bank
from .s18_frames import COLORS, NAMES, OBJECTS, ROOMS
from .s18b_prepare import digest

ITEMS = tuple(product(dict(OBJECTS), dict(COLORS)))
PLACES = tuple(dict(ROOMS))
TASKS = ('at', 'give', 'book', 'study-noun', 'cocina', 'banco', 'study', 'cook')
WORDS = TASKS[2:6]


def key(task, names=(), items=(), rooms=()):
    # Both directions, every question and every ordering have a single key.
    return task, tuple(sorted(names)), tuple(sorted(items)), tuple(sorted(rooms))


def old_worlds(pack):
    labels = pack['labels']
    ids = {labels.index(t) for t in ('give','study','cook')}
    result = set()
    for row in pack['train']['fields'].flatten(0,1).numpy():
        # Prior at and sense have 1/3 items and 2 people respectively, never 2/3.
        if int(row[0,0]) not in ids:
            continue
        events = [[labels[i] for i in e] for e in row[:7] if e[0]]
        task = events[0][0]
        if task == 'give':
            result.add(key(task, (events[0][1],events[0][4]), [(e[2],e[3]) for e in events]))
        else:
            result.add(key(task, {e[1] for e in events}, rooms={e[5] for e in events}))
    # Reserve prior 18A whole-world keys, never read prompts or score panels.
    # 18A lexical/location counts differ; only transfers and activities overlap.
    for _, family, kind, i, _, args in s18_bank.worlds():
        if family=='combined':
            for verb,room in [('study',0),('cook',2)]:
                result.add(key(verb,args[:2],rooms=(PLACES[room],PLACES[(3,4,7)[i%3]])))
        if family=='roles' and kind=='broad':
            items = []
            for en,_ in args[2:]:
                _,color,noun = en.split(' ',2)
                items.append((noun,color))
            result.add(key('give',args[:2],items))
    return result


def pilot_worlds(old, n=128):
    result = {}
    for task in TASKS:
        rng = Random(f'18202:pilot:{task}')
        chosen = {}
        for _ in range(100*n):
            if len(chosen)==n:
                break
            names = rng.sample(NAMES, 0 if task=='at' else 3 if task in WORDS else 2)
            items = rng.sample(ITEMS,2) if task in ('at','give') else []
            rooms = rng.sample(PLACES,2) if task in ('at','study','cook') else []
            world = key(task,names,items,rooms)
            if world not in old:
                chosen[world] = None
        if len(chosen)!=n:
            raise ValueError('pilot exhaustion')
        result[task] = list(chosen)
    return result


def edges(world):
    task,names,items,rooms = world
    if task in WORDS:
        return {(task,p) for p in names}
    if task=='give':
        return {(task,names,x) for x in items}
    return {(task,p,r) for p in names or items for r in rooms}


def pools(task, part):
    """0=dev H, 1=test H, 2=S. Fixed per-atom partitions across all draws."""
    rng = Random(f'18202:{task if task not in WORDS else "names"}')
    names = rng.sample(NAMES,len(NAMES))
    items = rng.sample(ITEMS,len(ITEMS))
    rooms = rng.sample(PLACES,len(PLACES))
    if task in WORDS:
        shift = 8*WORDS.index(task)
        names = names[shift:]+names[:shift]
        eligible = (names[:8],names[8:16],names[16:])[part]
        return [key(task,g) for g in combinations(eligible,3)]
    if task=='give':
        # Each pair has a different cyclic partition of item indices.
        worlds = []
        for i,pair in enumerate(combinations(names,2)):
            shift = (17*i)%len(items)
            order = items[shift:]+items[:shift]
            eligible = (order[:52], order[52:104], order[104:])[part]
            for a,b in combinations(eligible[:8],2):
                worlds.append(key(task,pair,(a,b)))
        return worlds
    worlds = []
    for j in range(4):
        group = (items if task=='at' else names)[j::4]
        cycle = rooms[j*2:]+rooms[:j*2]
        eligible = (cycle[:2],cycle[2:4],cycle[4:])[part]
        for pair in combinations(group,2):
            for places in combinations(eligible,2):
                worlds.append(key(task,() if task=='at' else pair,pair if task=='at' else (),places))
    return worlds


def capacity(old, pilot, *, allocation=None):
    excluded = old | {w for group in pilot.values() for w in group}
    report = {}
    for task in TASKS:
        rng = Random('18202:allocate:'+task)
        seen,held = set(),set()
        chosen = {}
        for part,label in enumerate(('dev-H','test-H','S')):
            worlds = [w for w in pools(task,part) if w not in excluded]
            rng.shuffle(worlds)
            if len(worlds)<(64 if part==2 else 32):
                raise ValueError(f'capacity {task}/{label}')
            # Select low-use atoms first, without using any scores.
            usage = Counter()
            def atoms(w):
                return (*w[1],*w[2],*w[3])
            def cost(w):
                return sum(usage[a] for a in atoms(w))
            support = Counter(e for w in worlds for e in edges(w))
            for dest in ([label] if part<2 else ['dev-S','test-S']):
                chosen[dest] = []
                for _ in range(32):
                    w = min((w for w in worlds if part!=2 or all(support[e]>5 for e in edges(w))),
                            key=cost, default=None)
                    if w is None:
                        raise ValueError(f'not enough support: {task}')
                    chosen[dest].append(w)
                    worlds.remove(w)
                    usage.update(atoms(w))
                    support.subtract(edges(w))
            selected = {e for k,group in chosen.items() if k==label or (part==2 and k.endswith('-S'))
                        for w in group for e in edges(w)}
            if selected & held:
                raise ValueError('held edge collision')
            if part<2:
                held.update(selected)
            else:
                seen.update(selected)
        # Witness only the distinct worlds necessary for S support; no actual
        # training set is created here. All remaining S candidates avoid H.
        witness = set()
        have = Counter()
        for w in worlds:
            links = edges(w)
            if links & held:
                raise ValueError('training pool leaks H')
            if any(have[e]<5 for e in links & seen):
                witness.add(w)
                have.update(links)
        test = {w for group in chosen.values() for w in group}
        if len(test)!=128 or test & (excluded|witness) or len(witness)>3000 or min(have[e] for e in seen)<5:
            raise ValueError('invalid support witness')
        if allocation is not None:
            allocation[task] = (chosen, sorted(witness), worlds)
        report[task] = dict(worlds=len(test), support_worlds=len(witness),
                            held_edges=len(held), seen_edges=len(seen),
                            fingerprint=digest(json.dumps([chosen,sorted(witness)]).encode()))
    return report
