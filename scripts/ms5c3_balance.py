"""Deterministic MS5C.3 resampling of the frozen CPU practice stream."""
from collections import Counter, defaultdict
from random import Random

import networkx as nx
import torch


_COMPARISONS = ('older', 'younger', 'heavier', 'lighter')


def _slot(grid, answer, labels):
    """Recover practice layout from incidence, ignoring disjoint padding edges."""
    query = grid[-1]
    pred, x, y = query[0], query[1], query[4]
    facts = [f for f in grid[:-1] if f[0]]
    pair = {x, y}
    direct, adjacent = [], []
    for f in facts:
        edge = {f[1], f[4]}
        if edge == pair:
            direct.append(f)
        elif edge & pair:
            adjacent.append(f)

    if answer in pair:
        target = 'left' if answer == x else 'right'
    else:
        target = labels[answer]
        if target not in ('not specified', 'conflicting information'):
            raise ValueError('invalid comparison target')

    def dimension(f):
        return _COMPARISONS.index(labels[f[0]]) // 2

    def source(f):
        return f[1] if labels[f[0]] in ('older', 'heavier') else f[4]

    if len(facts) == 1:
        kind = 'single'
    elif len(direct) == 2:
        kind = 'conflict' if target == 'conflicting information' else 'consistent'
    elif direct:
        if not adjacent:
            kind = 'independent'
        elif len(adjacent) == 2:
            kind = 'off-query conflict'
        else:
            kind = 'overlap' if dimension(direct[0]) == dimension(query) else 'mixed direct'
    else:
        a, b = adjacent
        if dimension(a) != dimension(b):
            kind = 'mixed outer'
        else:
            # In a chain exactly one canonical arrow starts at a query endpoint.
            kind = 'chain' if (source(a) in pair) != (source(b) in pair) else 'fork'
    repeated = direct if len(direct) == 2 else adjacent if kind == 'off-query conflict' else []
    inverted = repeated[0][0] != repeated[1][0] if repeated else None
    return kind, pred, target, len(facts), inverted


def _allocation(cells, frequencies):
    """Integral flow: release slots to their stratum, then refill from that stratum."""
    graph = nx.MultiDiGraph()
    total = sum(frequencies.values())
    floor, extra = divmod(total, len(frequencies))
    graph.add_node('extra', demand=extra)
    for pair, count in sorted(frequencies.items()):
        graph.add_node(pair, demand=floor - count)
        graph.add_edge(pair, 'extra', capacity=1, weight=0)
    # One arc per marginal cost tier, not per example. Protect the last copy
    # of each distinct row before minimizing additional copies and edits.
    for (slot, pair), rows in cells.items():
        counts = Counter(map(len, rows.values()))
        duplicates = sum(map(len, rows.values())) - len(rows)
        graph.add_edge(pair, slot, capacity=duplicates, weight=0)
        graph.add_edge(pair, slot, capacity=len(rows), weight=total * total)
        for level in range(1, 5):
            capacity = sum(n for copies, n in counts.items() if copies <= level)
            if capacity:
                graph.add_edge(slot, pair, capacity=capacity, weight=level)
        # Sparse strata may have no alternative supplier.
        graph.add_edge(slot, pair, capacity=floor + 1, weight=total)
    _, flow = nx.network_simplex(graph)
    return {(slot, pair): sum(flow[slot][pair].values()) - sum(flow[pair][slot].values())
            for slot, pair in cells}


def _stats(indices, keys, pairs, labels):
    frequencies = Counter(pairs[i] for i in indices)
    copies = Counter(keys[i] for i in indices)
    return dict(rows=len(indices), unique=len(copies), repeats=len(indices) - len(copies),
                max_copies=max(copies.values()), pairs=len(frequencies),
                min_freq=min(frequencies.values()), max_freq=max(frequencies.values()),
                pair_freq={f'{labels[a]}|{labels[b]}': n for (a, b), n in sorted(frequencies.items())})


def rebalance(train, labels):
    """Return a new fields/codes dict and JSON-ready comparison-only audit."""
    fields, codes = train['fields'].flatten(0, 1), train['codes'].flatten(0, 1)
    if fields.device.type != 'cpu' or codes.device.type != 'cpu':
        raise ValueError('expected CPU practice tensors')
    cells = defaultdict(lambda: defaultdict(list))
    keys, pairs, slots = {}, {}, {}
    predicates = {labels.index(p) for p in _COMPARISONS}
    for i, pred in enumerate(fields[:, -1, 0].tolist()):
        if pred not in predicates:
            continue
        grid, code = fields[i].tolist(), codes[i].tolist()
        q = grid[-1]
        pair = pairs[i] = tuple(sorted((q[1], q[4])))
        slot = slots[i] = _slot(grid, code[0], labels)
        key = keys[i] = tuple(map(tuple, grid)), tuple(code)
        if slot[0] != 'single':
            cells[slot, pair][key].append(i)
    frequencies = Counter(pairs.values())
    if len(frequencies) != 161:
        raise ValueError('expected 161 permitted comparison query pairs')
    changes = _allocation(cells, frequencies)
    rng = Random(19017)
    holes, donors = defaultdict(list), defaultdict(list)
    for cell, delta in changes.items():
        if not delta:
            continue
        slot, _ = cell
        rows = list(cells[cell].values())
        rng.shuffle(rows)
        if delta < 0:
            discard = [i for group in rows for i in group[1:]] + [group[0] for group in rows]
            holes[slot].extend(discard[:-delta])
        else:
            counts = [len(group) for group in rows]
            for _ in range(delta):
                j = counts.index(min(counts))
                donors[slot].append(rows[j][0])
                counts[j] += 1

    order = torch.arange(len(fields))
    for slot, dst in holes.items():
        rng.shuffle(donors[slot])
        for i, j in zip(dst, donors[slot], strict=True):
            order[i] = j
    original = list(pairs)
    selected = order[original].tolist()
    for i, j in zip(original, selected, strict=True):
        if slots[i] != slots[j] or (slots[i][0] == 'single' and i != j):
            raise ValueError('practice slot drift')
    before = _stats(original, keys, pairs, labels)
    after = _stats(selected, keys, pairs, labels)
    if before['pair_freq'].keys() != after['pair_freq'].keys() or after['max_freq'] - after['min_freq'] > 1:
        raise ValueError('invalid pair allocation')
    balanced = {k: v.flatten(0, 1).index_select(0, order).view_as(v) for k, v in train.items()}
    stats = dict(before=before, after=after, changed=sum(map(len, holes.values())),
                 familiar=len(fields) - len(original), singles=sum(s[0] == 'single' for s in slots.values()))
    return balanced, stats
