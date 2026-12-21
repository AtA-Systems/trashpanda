"""18Z design check: abstract world counts only. No model, fitting or text scoring."""
from collections import Counter
from itertools import combinations, product
import json
from pathlib import Path
from random import Random

from .run_s18b import load
from .s18b2_alloc import (NAMES, PLACES, WORDS, capacity, edges, key, old_worlds,
                          pilot_worlds, pools)
from .s18y_alloc import allocate


def reserve(deck, n):
    counts = Counter(e for w in deck for e in edges(w))
    selected = []
    for w in reversed(deck):
        if all(counts[e] > 5 for e in edges(w)):
            counts.subtract(edges(w))
            selected.append(w)
            if len(selected) == n:
                return selected
    raise ValueError('insufficient supported worlds')


def activity(task, deck, skip):
    counts = Counter(e for w in deck for e in edges(w))
    locked = [w for people in combinations(NAMES, 2) for rooms in combinations(PLACES, 2)
              if (w := key(task, people, rooms=rooms)) not in skip
              and all(not counts[e] for e in edges(w))]
    names = Random('18z:monitor:'+task).sample(NAMES, 12)
    candidates = []
    worlds = set(deck)
    for rooms in combinations(PLACES, 2):
        banned = {(task, p, r) for p,r in product(names, rooms)}
        if not all(counts[e] for e in banned):
            continue
        monitor = [key(task, pair, rooms=rooms) for pair in combinations(names, 2)]
        monitor = [w for w in monitor if w in worlds]
        if len(monitor) >= 32:
            keep = [w for w in deck if not edges(w) & banned]
            candidates.append((len(keep), keep, monitor))
    _, keep, monitor = max(candidates, key=lambda c:c[0])
    return keep, monitor, locked


def audit(pack):
    allocated, _ = allocate(pack)
    old = old_worlds(pack)
    pilot = pilot_worlds(old)
    prior = {}
    capacity(old, pilot, allocation=prior)
    skip = old | {w for group in pilot.values() for w in group}
    skip.update(w for study in (prior, allocated) for panels,_,_ in study.values()
                for group in panels.values() for w in group)
    report = {}
    for task, (_,_,deck) in allocated.items():
        if task in ('study','cook'):
            deck, monitor, locked = activity(task, deck, skip)
        elif task in WORDS:
            known = sorted({p for w in deck for p in w[1]})
            held = sorted(set(NAMES)-set(known))
            monitor, locked = ([key(task, a+b) for a,b in product(combinations(group,2),
                               combinations(known,2))] for group in (held[:4],held[4:]))
        else:
            monitor, locked = (pools(task,i) for i in (0,1))
        support = set(reserve(deck,128))
        training = set(deck)-support
        seen = {e for w in training for e in edges(w)}
        def available(group):
            return {w for w in group if w not in skip and len(edges(w)-seen)==
                    (2 if task in WORDS else len(edges(w)))}
        m,h = available(monitor),available(locked)
        if (len(m)<32 or len(h)<64 or m & h or (training|support) & (m|h|skip)
                or {e for w in m for e in edges(w)-seen} & {e for w in h for e in edges(w)-seen}):
            raise ValueError(f'{task}: incompatible partitions')
        report[task] = dict(training=len(training),supported=len(support),
                            monitor_candidates=len(m),locked_candidates=len(h))
    return report


if __name__ == '__main__':
    print(json.dumps(audit(load(Path('prepared/s18b-v2'))),indent=2))
