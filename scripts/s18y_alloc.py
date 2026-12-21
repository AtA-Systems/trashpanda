"""Deterministic 18Y CPU world allocation; no rendering, scoring, or training.

Lexical H worlds use three of a split's four held names plus one S name.
Only the three held-name edges are novel. The S helpers are split disjointly
between dev and test, so even the full H panel edge sets are disjoint.
"""
from collections import Counter, defaultdict
from itertools import combinations, permutations, product
import json
from random import Random

from .s18b2_alloc import (
    ITEMS, NAMES, PLACES, TASKS, WORDS, capacity, edges, key, old_worlds,
    pilot_worlds, pools as prior_candidates,
)
from .s18b_prepare import digest

SMALL = {task: 730 if task in WORDS else 540 if task in ('study', 'cook') else 3000
         for task in TASKS}
LARGE_TARGET = 9000
LARGE_MIN = 5000
SUPPORT = 5
PANELS = ('dev-H', 'test-H', 'dev-S', 'test-S', 'pilot')


def _activity_partitions(task, excluded):
    # Three name groups block AB, AC and BC respectively. Every person gets
    # six rooms; any two groups still share five. The last group does not
    # contribute to H. Search only metadata to ensure enough non-prior worlds
    # and favor the assignment with the most support for the rarest room.
    names = Random(f'18y:{task}:partitions').sample(NAMES, len(NAMES))
    groups = (names[:12], names[12:23], names[23:])
    room_pairs = [frozenset(pair) for pair in combinations(PLACES, 2)]
    cross = list(combinations(range(3), 2))
    pair_groups = [list(combinations(g, 2)) for g in groups]
    pair_groups += [list(product(groups[i], groups[j])) for i, j in cross]
    counts = [{rooms: sum(key(task, pair, rooms=rooms) not in excluded for pair in pairs)
               for rooms in room_pairs} for pairs in pair_groups]
    best = None
    for a, b, c in permutations(PLACES, 3):
        blocked = [frozenset((a, b)), frozenset((a, c)), frozenset((b, c))]
        if any(counts[i][blocked[i]] < 32 for i in (0, 1)):
            continue
        bans = blocked + [blocked[i] | blocked[j] for i, j in cross]
        available = {rooms: sum(row[rooms] for row, ban in zip(counts, bans) if not rooms & ban)
                     for rooms in room_pairs}
        size = sum(available.values()) - 64  # dev-S and test-S; pilot is outside S
        if size < LARGE_MIN:
            continue
        rarest = min(sum(n for r, n in available.items() if room in r) for room in PLACES)
        score = (rarest, size)
        if best is None or score > best[0]:
            best = score, blocked
    if best is None:
        raise ValueError(f'{task}: no activity partition meets the training capacity floor')
    _, blocked = best
    held = [[key(task, pair, rooms=rooms) for pair in combinations(group, 2)]
            for group, rooms in zip(groups[:2], blocked[:2])]
    bans = {name: rooms for group, rooms in zip(groups, blocked) for name in group}
    seen, pilot = [], []
    for a, b in combinations(names, 2):
        for rooms in room_pairs:
            world = key(task, (a, b), rooms=rooms)
            (pilot if rooms & (bans[a] | bans[b]) else seen).append(world)
    novel = [{(task, name, room) for name, room in product(group, rooms)}
             for group, rooms in zip(groups, blocked)]
    return *held, seen, novel, pilot


def _partitions(task, excluded):
    """Return dev H, test H, S, reserved edge groups, and optional pilot pool."""
    if task in WORDS:
        names = Random('18y:lexical:names').sample(NAMES, len(NAMES))
        shift = 8 * WORDS.index(task)
        names = names[shift:] + names[:shift]
        seen = names[8:]
        novel = [names[:4], names[4:8]]
        held = [[key(task, (*trio, helper))
                 for trio, helper in product(combinations(group, 3), seen[i::2])]
                for i, group in enumerate(novel)]
        return (*held, [key(task, group) for group in combinations(seen, 4)],
                [{(task, name) for name in group} for group in novel], None)
    if task in ('study', 'cook'):
        return _activity_partitions(task, excluded)
    dev, test, seen = (prior_candidates(task, part) for part in range(3))
    return dev, test, seen, [{e for w in group for e in edges(w)} for group in (dev, test)], None


def _atoms(w):
    return (*w[1], *w[2], *w[3])


class _Deck:
    """Sample a fixed-size set of contenders and favor low-use atoms."""

    def __init__(self, worlds, rng):
        self.worlds = list(worlds)
        self.index = {w: i for i, w in enumerate(worlds)}
        self.rng = rng
        self.usage = Counter()

    def cost(self, w):
        return sum(self.usage[a] for a in _atoms(w))

    def take(self, w):
        i = self.index.pop(w)
        last = self.worlds.pop()
        if i < len(self.worlds):
            self.worlds[i] = last
            self.index[last] = i
        self.usage.update(_atoms(w))
        return w

    def draw(self, n, eligible=None):
        selected = []
        for _ in range(n):
            sample = self.rng.sample(self.worlds, min(24, len(self.worlds)))
            if eligible is not None:
                sample = [w for w in sample if eligible(w)]
                if not sample:
                    sample = [w for w in self.worlds if eligible(w)]
            if not sample:
                raise ValueError('not enough eligible worlds')
            selected.append(self.take(min(sample, key=self.cost)))
        return selected


def _training(task, deck, seen):
    """First satisfy S support and atom coverage, then balance both prefixes."""
    large_size = min(LARGE_TARGET, len(deck.worlds))
    if large_size < LARGE_MIN:
        raise ValueError(f'{task}: training capacity {large_size} < {LARGE_MIN}')
    by_atom = defaultdict(list)
    by_edge = defaultdict(list)
    links = {}
    for w in deck.worlds:
        links[w] = edges(w) & seen
        for e in links[w]:
            by_edge[e].append(w)
        for atom in _atoms(w):
            by_atom[atom].append(w)
    have = Counter()
    prefix = []
    for e in sorted(seen, key=lambda e: (len(by_edge[e]), e)):
        while have[e] < SUPPORT:
            w = min((w for w in by_edge[e] if w in deck.index),
                    key=lambda w: (-sum(have[f] < SUPPORT for f in links[w]), deck.cost(w)),
                    default=None)
            if w is None:
                raise ValueError(f'{task}: insufficient training support for {e}')
            prefix.append(deck.take(w))
            have.update(links[w])
    for atom, worlds in by_atom.items():
        if not deck.usage[atom]:
            prefix.append(deck.take(min(worlds, key=deck.cost)))
    if len(prefix) > SMALL[task]:
        raise ValueError(f'{task}: witness exceeds small training budget')
    small = prefix + deck.draw(SMALL[task] - len(prefix))
    return small, small + deck.draw(large_size - len(small))


def _atom_counts(worlds):
    # Group atom types for auditing; represent item tuples explicitly in JSON.
    return {label: [[atom, count] for atom, count in sorted(Counter(
                atom for w in worlds for atom in w[i]).items())]
            for i, label in enumerate(('names', 'items', 'rooms'), 1)}


def allocate(pack):
    """Return task -> (chosen panels, small, large) and a JSON-ready proof.

    Only 18X panels are reserved: rebuilding their exact allocation does not
    reserve their S support witness or any other 18X training world. New
    pilots use S eligibility except for activities, which use worlds with at
    least one reserved room edge to conserve scarce eligible training worlds.
    """
    old = old_worlds(pack)
    pilot = pilot_worlds(old)
    prior = {}
    capacity(old, pilot, allocation=prior)  # exact panel selection used by 18X
    excluded = (old | {w for group in pilot.values() for w in group}
                | {w for chosen, _, _ in prior.values() for group in chosen.values() for w in group})
    pools, proof = {}, {}
    for task in TASKS:
        dev, test, candidates, novel, pilot_candidates = _partitions(task, excluded)
        reserved_edges = set().union(*novel)
        rng = Random(f'18y:draw:{task}')
        chosen = {name: _Deck([w for w in worlds if w not in excluded], rng).draw(32)
                  for name, worlds in zip(PANELS[:2], (dev, test))}
        deck = _Deck([w for w in candidates if w not in excluded], rng)
        if pilot_candidates is None:
            chosen['pilot'] = deck.draw(128)
        else:
            panel_excluded = excluded | set(chosen['dev-H']) | set(chosen['test-H'])
            chosen['pilot'] = _Deck([w for w in pilot_candidates if w not in panel_excluded], rng).draw(128)
        support = Counter(e for w in deck.worlds for e in edges(w))
        for panel in PANELS[2:4]:
            chosen[panel] = []
            for _ in range(32):
                w, = deck.draw(1, lambda w: all(support[e] > SUPPORT for e in edges(w)))
                chosen[panel].append(w)
                support.subtract(edges(w))
        seen = {e for panel in PANELS[2:4] for w in chosen[panel] for e in edges(w)}
        available = len(deck.worlds)
        # Panel/pilot counts should not affect the training balancing objective.
        deck.usage.clear()
        small, large = _training(task, deck, seen)
        h_dev, h_test = ({e for w in chosen[panel] for e in edges(w)} for panel in PANELS[:2])
        held = (h_dev & novel[0]) | (h_test & novel[1])
        panel_worlds = {w for group in chosen.values() for w in group}
        train_worlds = set(large)
        counts = Counter(e for w in small for e in edges(w))
        min_support = min(counts[e] for e in seen)
        expected_names = (set(NAMES) if task in ('give', 'study', 'cook') else
                          {a for w in candidates for a in w[1]})
        if (len(panel_worlds) != 256 or len(train_worlds) != len(large)
                or panel_worlds & train_worlds or (panel_worlds | train_worlds) & excluded
                or h_dev & h_test or any(not (edges(w) & reserved)
                                        for panel, reserved in zip(PANELS[:2], novel[:2]) for w in chosen[panel])
                or any(edges(w) & reserved_edges for w in large)
                or min_support < SUPPORT
                or {a for w in small for a in w[1]} != expected_names
                or (task in ('at', 'give') and {a for w in small for a in w[2]} != set(ITEMS))
                or (task in ('at', 'study', 'cook') and {a for w in small for a in w[3]} != set(PLACES))):
            raise ValueError(f'{task}: invalid allocation')
        pools[task] = (chosen, small, large)
        proof[task] = dict(raw_capacity=len(candidates), available=available,
                           small=len(small), large=len(large), min_s_support=min_support,
                           held_edges=len(held), seen_edges=len(seen),
                           reserved_edge_counts=[len(group) for group in novel],
                           **({'reserved_edges': [sorted(group) for group in novel]}
                              if task in (*WORDS, 'study', 'cook') else {}),
                           small_atoms=_atom_counts(small), large_atoms=_atom_counts(large),
                           fingerprint=digest(json.dumps([chosen, small, large]).encode()))
    return pools, proof
