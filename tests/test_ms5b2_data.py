"""Structural CPU checks only: no model, checkpoint or inference run."""
from collections import Counter
from time import perf_counter

from scripts import ms5_worlds as base, ms5b_worlds as previous, s18b_data
from scripts.ms5b2_data import exclusions, panels, train_pairs
from scripts.s18b_ground import grounded
from scripts.s18b_prepare import encode_rows, inventory


PAIRED = ('direct', 'independent', 'edge', 'reconnect', 'mixed', 'unfamiliar')
FAMILIAR = ('polarity', 'roles', 'combined', 'sense', 'note', 'day', 'action')


def prompts(row):
    return {(lang, row['passage'][lang], row['question'][lang]) for lang in ('en', 'es')}


def test_fresh_panels_and_codec():
    blocks = panels()
    assert blocks == panels() and tuple(blocks) == PAIRED + FAMILIAR
    old = previous.panels()
    earlier = base.worlds() + [r for k in previous._PAIRS for r in old[k]]
    groups = {r['group'] for r in earlier}
    seen = set()
    for r in earlier + [r for k in FAMILIAR for r in old[k]]:
        seen.update(prompts(r))
    rows = []
    for key, block in blocks.items():
        assert len(block) == 128
        for r in block:
            assert r['group'] not in groups
            assert r['family'] == ('context' if key == 'day' else key)
            assert seen.isdisjoint(prompts(r))
            seen.update(prompts(r))
            rows.append(r)
        if key not in PAIRED:
            continue
        for b, c in zip(block[::2], block[1::2]):
            assert b['group'] == c['group'] and b['group'] not in groups
            groups.add(b['group'])
            assert b['query'] == c['query'] and b['question'] == c['question']
            for r in (b, c):
                assert r['transitive'] == base.infer(r['facts'], r['query'])
            if key == 'unfamiliar':
                assert b['question']['en'].startswith('Between ')
                assert b['question']['es'].startswith('Entre ')
                assert b['transitive'] != base._MISSING == c['transitive']
                (x, y), = [(x, y) for x, y in zip(b['facts'], c['facts']) if x != y]
                assert (x[0], x[1], x[4]) == (y[0], y[4], y[1])
    excluded = exclusions(blocks)
    assert excluded == groups | {r['group'] for r in rows if r['group'].startswith('people:')}
    labels, codec = inventory(r for i in range(291000, 291064) for r in grounded(i))
    train = [r for i in range(32) for pair in train_pairs(i, excluded) for r in pair]
    encoded = encode_rows(rows + train, labels, codec)
    assert all(len(v) == len(rows) + len(train) for v in encoded.values())
    for lang in ('en', 'es'):
        ids = encoded['passage_' + lang][len(rows):].tolist()
        assert all(sorted(a) == sorted(b) for a, b in zip(ids[::2], ids[1::2]))


def dimension(p):
    return 'age' if p in ('older', 'younger') else 'weight'


def chains(row):
    incoming, outgoing = set(), set()
    for p, a, _, _, b, *_ in row['facts']:
        if p in ('younger', 'lighter'):
            a, b = b, a
        outgoing.add((dimension(p), a))
        incoming.add((dimension(p), b))
    return incoming & outgoing


def test_full_schedule():
    blocks = panels()
    excluded = exclusions(blocks)
    allowed = {frozenset(p) for p in s18b_data._PAIRS}
    coverage = Counter()
    flips, predicates, targets = set(), set(), set()
    start = perf_counter()
    for step in range(5000):
        pairs = train_pairs(step, excluded)
        assert len(pairs) == 2
        if step in (0, 3, 4999):
            assert pairs == train_pairs(step, excluded)
        n = 1 + step % 4
        assert {dimension(b['query'][0]) for b, _ in pairs} == {'age', 'weight'}
        assert Counter(dimension(f[0]) for b, _ in pairs for f in b['facts']) == {'age': n, 'weight': n}
        for b, c in pairs:
            assert b['group'] == c['group'] and b['group'] not in excluded
            assert b['query'] == c['query'] and b['question'] == c['question']
            assert b['answer'] == c['answer'] and b['text'] == c['text']
            assert len(b['facts']) == len(c['facts']) == n
            for r in (b, c):
                assert r['family'] == 'comparison' and 'transitive' not in r
                assert r['answer'] == s18b_data.resolve(r['facts'], r['query'])
                for f in (*r['facts'], r['query']):
                    assert frozenset((f[1], f[4])) in allowed
            for lang in ('en', 'es'):
                assert Counter(b['passage'][lang].replace('.', '').split()) == Counter(
                    c['passage'][lang].replace('.', '').split())
            assert not chains(c)
            changes = [(x, y) for x, y in zip(b['facts'], c['facts']) if x != y]
            assert len(changes) == int(bool(chains(b)))
            predicates.update(f[0] for f in b['facts'])
            for x, y in changes:
                flips.add((n, b['facts'].index(x)))
                assert (x[0], x[1], x[4]) == (y[0], y[4], y[1])
                if b['answer'] == (base._MISSING,):
                    assert c['answer'] == (base._MISSING,)
                    if base.infer(b['facts'], b['query']) != base._MISSING:
                        coverage['unlabelled chain'] += 1
            if b['answer'] != (base._MISSING,):
                targets.add((n, next(i for i, f in enumerate(b['facts'])
                                    if {f[1], f[4]} == {b['query'][1], b['query'][4]})))
            nodes = [name for f in b['facts'] for name in (f[1], f[4])]
            assert b['group'] == 'people:' + '|'.join(sorted(set(nodes)))
            if n > 1:
                shared = [a for a, count in Counter(nodes).items() if count > 1]
                if not shared:
                    coverage['disjoint'] += 1
                else:
                    dims = {dimension(f[0]) for f in b['facts'] if shared[0] in (f[1], f[4])}
                    kind = 'mixed' if len(dims) > 1 else 'chain' if changes else 'fork'
                    coverage[kind] += 1
                if b['answer'] == (base._MISSING,):
                    coverage['missing'] += 1
    assert set(coverage) == {'disjoint', 'mixed', 'chain', 'fork', 'missing', 'unlabelled chain'}
    assert predicates == set(base._INVERSE)
    assert flips == {(n, i) for n in range(2, 5) for i in range(n)}
    assert targets == flips | {(1, 0)}
    print(f'5000 steps including structural checks: {perf_counter() - start:.2f}s')
