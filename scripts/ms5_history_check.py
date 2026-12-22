"""Offline historical replay: python -m scripts.ms5_history_check [--write].

Run from the repository root with project dependencies installed (or set
PYTHONPATH=.:src). Default: replay and compare with the checked-in receipt.
Only already published history; no checkpoints, inference or new panels.

The original 18B builder re-encodes every batch on CPU. The manifest pin
covers all tensor hashes, tokenizer, codebook and ordered group digest.
Only bank metadata is restored, not independently checked against 18A
examples. Published E.1 key exclusions and reservations are inputs here,
not a replay of the E probes or a test of future split feasibility.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from unittest.mock import patch

ROOT = Path('reports/cognition')
OUTPUT = ROOT / 'ms5e1-history.json'
PINS = {
    '18ab/aggregates': '185ed892efe955e09c6ec8a7e851177160c31dc2b31383c645e26da4b89fa879',
    'ms5b1': 'a4ba775f5f202f85cf2cdf2ff7f14f622af66f6257f71768d2c81642c37f7b41',
    'ms5b2': '7624ad85933653b96251b9a87db813c89242cadf03aaebda222dacd364d34942',
    'ms5b2b': '2eae7c80ade9135768ba9c5a7ff7c955a77a86532c95c21e6bc76b4336b19a1c',
    'ms5c1-plan': '165610a040cdf0d07e63821470d6c1ad42dae207307d7ec0f2241366b28bdf01',
    'ms5c2': 'caf7430833054affd877912d6336977edb932de760092748948ea926154490e0',
    'ms5c3-probe': '20770d5a9c239cb9f0dd31826f4947814039dee48a1de7a622b6551df43d83ac',
    'ms5c3': '332603d406b423cffd735934b16c831f153e047ee85e5171d2f7f449eef02654',
    'ms5c4': '83ed15d09b1d6a91bc7a807ffd10d72de0e15454957a994a00f20752443aba49',
    'ms5e1-inventory': '670b9eca788ba74bef4a2af6af39cd8fd7831c99480792a0acc3db3637a83474',
}


def check(label, actual, expected):
    if actual != expected:
        raise ValueError(f'{label}: got {actual}, expected {expected}')


def reports():
    result = {}
    for name, expected in PINS.items():
        raw = (ROOT / f'{name}.json').read_bytes()
        check(name, sha256(raw).hexdigest(), expected)
        result[name] = json.loads(raw)
    return result


def pin(rows):
    return sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def formatted(data):
    return (json.dumps(data, sort_keys=True, indent=2) + '\n').encode()


def training(aggregate):
    import torch
    from . import s18b_prepare as prep

    torch.set_num_threads(1)
    rows = []
    encode = prep.encode_rows

    def observe(batch, labels, tokenizer):
        rows.extend(row for row in batch if row['family'] == 'polarity')
        return encode(batch, labels, tokenizer)

    # Observe the actual batches entering the historical tensor builder, not
    # the repeated tokenizer prefix or a second copy of the inventory loop.
    with patch.object(prep, 'encode_rows', observe):
        manifest = prep.prepare(5000)['manifest']
    check('training polarity count', len(rows), manifest['families']['polarity'])
    # The checkout lacks 18A files. Restore only the two bank-only fields
    # from published counts (equal bag/broad, 1 stable per changed pair
    # outside sanity; 2 languages x 40 sanity pairs). No bank re-audit.
    audit = aggregate['bank']['audit']
    manifest['bank_pin'] = aggregate['training']['bank_pin']
    manifest['bank'] = dict(inputs=audit['unique_prompts'], bag_pairs=(audit['pairs'] + 80) // 4)
    digest = sha256(formatted(manifest)).hexdigest()
    check('grounded-v2 manifest', digest, aggregate['setup']['manifest_sha256'])
    return rows, dict(manifest_sha256=digest, steps=manifest['steps'], batch=manifest['batch'],
                      groups_digest=manifest['groups_digest'], bank_fields_restored=manifest['bank'],
                      bank_pin=manifest['bank_pin'], bank_rechecked=False)


def historical(reports):
    from . import ms5b_worlds, ms5b2_data, ms5b2b_data, ms5c1_plan, ms5c2_data, ms5c3_data, ms5c4_data

    def split(pins):
        return [pins['validation'], pins['confirmation']]

    yield 'B.1', [ms5b_worlds.panels()], [reports['ms5b1']['worlds']]
    yield 'B.2', [ms5b2_data.panels()], [reports['ms5b2']['evaluation']['metadata']['worlds']]
    yield 'B.2b', ms5b2b_data.panels(), split(reports['ms5b2b']['fit']['panels'])
    yield 'C.1', ms5c1_plan.reserve()[0], reports['ms5c1-plan']['reader']
    yield 'C.2', ms5c2_data.panels(), split(reports['ms5c2']['inventory']['panels'])
    extra = set(reports['ms5c3-probe']['groups'])
    yield 'C.3', ms5c3_data.panels(extra), split(reports['ms5c3']['inventory']['panels'])
    yield 'C.4', [ms5c4_data.panel()], [reports['ms5c4']['receipt']['panel']]


def compare(name, original, replay):
    digest = pin(original)
    check(f'{name} ordered polarity rows', pin(replay), digest)
    return dict(rows=len(original), polarity_sha256=digest)


def group_counts(groups):
    return dict(Counter(str(len(group)) for group in groups))


def ledger(rows):
    # Decode the stored group IDs instead of calling the inventory's group,
    # prompts or history helpers. Count distinct room pairs per named item.
    groups, prompts = set(), set()
    mentions, queries = Counter(), Counter()
    pairs = defaultdict(set)
    for row in rows:
        group = frozenset(row['group'].removeprefix('items:').split('|'))
        groups.add(group)
        mentions.update(group)
        query = row['query']
        queries[f'the {query[3]} {query[2]}'] += 1
        rooms = defaultdict(set)
        for fact in row['facts']:
            rooms[f'the {fact[3]} {fact[2]}'].add(fact[5])
        check('group membership', set(rooms), group)
        # This is conservative passage exposure: a contradictory distractor
        # can mention just one room twice, but consumes the passage pair.
        pair = frozenset().union(*rooms.values())
        check('rooms per passage', len(pair), 2)
        for item in group:
            pairs[item].add(pair)
        for lang in ('en', 'es'):
            prompts.add((lang, row['passage'][lang], row['question'][lang]))
    stats = dict(rows=len(rows), groups=group_counts(groups), prompts=len(prompts),
                 passages=len({(l, p) for l, p, _ in prompts}), questions=len({(l, q) for l, _, q in prompts}),
                 query_keys=len(queries), mentioned_keys=len(mentions), key_pairs=sum(map(len, pairs.values())))
    return stats, groups, prompts, queries, mentions, pairs


def verify_ledger(train, prior, panels, published):
    train_stats, tg, tp, tq, tm, tr = ledger(train)
    prior_stats, pg, pp, pq, pm, pr = ledger(prior)
    prior_stats.update(training_prompts=len(tp & pp), training_groups=group_counts(tg & pg),
                       panel_hashes={k: v['polarity_sha256'] for k, v in panels.items()})
    check('published training', train_stats, published['training'])
    check('published retention', prior_stats, published['retention'])
    rooms = set().union(*(pair for pairs in tr.values() for pair in pairs))
    universe = set(map(frozenset, combinations(rooms, 2)))
    before = after = 0
    for item, entry in published['keys'].items():
        reserved = set(map(frozenset, entry['reserved']))
        check(f'{item} reserved overlap', reserved & (tr[item] | pr[item]), set())
        remaining = universe - reserved - tr[item]
        before += len(remaining)
        unseen = len(remaining - pr[item])
        after += unseen
        check(item, dict(entry, training_queries=tq[item], prior_queries=pq[item],
                         training_mentions=tm[item], prior_mentions=pm[item], unseen_pairs=unseen), entry)
    check('unseen after training', before, published['unseen_after_training'])
    check('unseen after retention', after, published['unseen_after_retention'])
    return dict(training_stats=train_stats, retention_stats=prior_stats, keys_checked=len(published['keys']),
                pair_scope='both passage rooms charged to each mentioned item',
                unseen_after_training=before, unseen_after_retention=after)


def audit():
    from . import ms5e1_inventory as inv

    sources = reports()
    published = sources['ms5e1-inventory']
    train, proof = training(sources['18ab/aggregates'])
    proof.update(compare('training', train, list(inv.locations(0, 5000))))
    print('training verified', flush=True)
    panels = {}
    prior = []
    for (name, blocks, expected), (label, replay) in zip(historical(sources), inv.retention(), strict=True):
        check('panel order', label, name)
        check(f'{name} full panels', list(map(pin, blocks)), expected)
        rows = [r for block in blocks for family in block.values() for r in family if r['family'] == 'polarity']
        panels[name] = dict(compare(name, rows, replay), full_sha256=expected)
        prior.extend(rows)
        print(name, 'verified', flush=True)
    return dict(source_sha256=PINS, training=proof, panels=panels, ordered_rows_match=True,
                **verify_ledger(train, prior, panels, published))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='replace receipt only after successful replay')
    args = parser.parse_args()
    raw = formatted(audit())
    if args.write:
        OUTPUT.write_bytes(raw)
    else:
        check(str(OUTPUT), sha256(raw).hexdigest(), sha256(OUTPUT.read_bytes()).hexdigest())
    print(OUTPUT, sha256(raw).hexdigest())


if __name__ == '__main__':
    main()
