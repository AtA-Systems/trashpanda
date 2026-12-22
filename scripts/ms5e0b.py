"""Frozen language only: cardinality and evidence sufficiency on disposable location probes."""
import argparse
from collections import Counter
from itertools import permutations, product
from pathlib import Path
import platform
from random import Random
import time

import torch
from torch.nn.utils.rnn import pad_sequence

from . import ms5e0 as parent, s18b_data as data
from .ms5c1_plan import pin
from .ms5c2_report import read, write
from .ms5d_data import require
from .ms5e0_review import classify, SOURCE_SHA256
from .run_ms5a import checked, fingerprint
from .s18b_prepare import LANGS, digest, encode_text
from .s18b_schema import SEEDS
from .s18b_system import argmax

OBJECTS = ('notebook', 'calculator', 'blanket', 'towel')
COLORS = ('black', 'yellow', 'purple', 'gray')
KEYS = tuple(product(OBJECTS, COLORS))
ROOMS = tuple(data._ROOMS)
MISSING, CONFLICT = (data.f.STATUS[k][0] for k in ('missing', 'conflict'))
ORDERS = ('positive_first', 'negative_first')
BROAD = 'six'
SOURCE = Path('reports/cognition/ms5e0.json')


def fact(key, room, sign):
    return data._event('at', theme=key[0], color=key[1], place=room, polarity=sign)


def render(facts, lang):
    def sentence(f):
        en, es = data._item(*f[2:4])
        neg = f[6] == '-'
        if lang == 'en':
            return f"At present, {en} is {'not ' if neg else ''}in {f[5]}."
        return f"En este momento, {es} {'no ' if neg else ''}está en {data._ES[f[5]]}."
    return ' '.join(map(sentence, facts))


def stimuli():
    blocks = {k: [] for k in ('positive', 'negative', *ORDERS, 'two_negative', BROAD)}
    rng = Random(19023)
    for key in KEYS:
        for p in ROOMS:
            plus, minus = fact(key, p, '+'), fact(key, p, '-')
            blocks['positive'].append(((plus,), {key: p}))
            blocks['negative'].append(((minus,), {key: MISSING}))
            i, j = OBJECTS.index(key[0]), COLORS.index(key[1])
            y = key[0], COLORS[(j+1) % len(COLORS)]
            z = OBJECTS[(i+1) % len(OBJECTS)], key[1]
            n = ROOMS[(ROOMS.index(p)+1) % len(ROOMS)]
            order = rng.sample(range(6), 6)
            for winner in (key, y):
                facts = [f for k in (key, y) for f in
                         (fact(k, p, '+' if k == winner else '-'), fact(k, n, '-'))]
                facts.extend((fact(z, p, '+'), fact(z, p, '-')))
                targets = {k: p if k == winner else MISSING for k in (key, y)}
                blocks[BROAD].append((tuple(facts[k] for k in order), {**targets, z: CONFLICT}))
        for p, n in permutations(ROOMS, 2):
            pair = fact(key, p, '+'), fact(key, n, '-')
            blocks[ORDERS[0]].append((pair, {key: p}))
            blocks[ORDERS[1]].append((pair[::-1], {key: p}))
            blocks['two_negative'].append(((fact(key, p, '-'), pair[1]), {key: MISSING}))
    return blocks


def audit(blocks):
    require(set(KEYS).isdisjoint(parent.KEYS), 'probe reuse')
    counts = {k: len(v) for k, v in blocks.items()}
    require(list(counts.values()) == [128, 128, 896, 896, 896, 256], 'incomplete panel')
    unique = set()
    for rows in blocks.values():
        for facts, targets in rows:
            require(facts not in unique, 'duplicate passage')
            unique.add(facts)
            for key in KEYS:
                require(data.resolve(facts, parent.query(key)) == (targets.get(key, MISSING),), 'target drift')
    return counts


def inputs(tok, blocks, lang):
    def encoded(texts):
        return [torch.tensor(encode_text(tok, t)) for t in texts]
    result = {'query': encoded(parent.questions(k)[lang] for k in KEYS)}
    for shape, rows in blocks.items():
        result[shape] = encoded(render(facts, lang) for facts, _ in rows)
        if shape == BROAD:
            for a, b in zip(result[shape][::2], result[shape][1::2], strict=True):
                require(torch.equal(a.sort().values, b.sort().values) and not torch.equal(a, b), 'unmatched edit')
    return {k: pad_sequence(xs, batch_first=True) for k, xs in result.items()}


def freeze(blocks):
    checked(SOURCE, SOURCE_SHA256)
    checked(parent.PREFLIGHT, parent.SHA)
    baseline = read(parent.PREFLIGHT)
    for name, sha in baseline['sources'].items():
        checked(Path(name), sha)
    files = [Path('scripts/ms5e0b.py'), Path('tests/test_ms5e0b.py'), Path('docs/experiments/cognition-ms5e0b.md'),
             Path('scripts/ms5e0_review.py'), Path('scripts/ms5e0.py')]
    return dict(counts=audit(blocks), panel=pin({k: [facts for facts, _ in v] for k, v in blocks.items()}),
                keys=KEYS, seed=19023, sources={str(p): digest(p.read_bytes()) for p in files},
                parent=SOURCE_SHA256, preflight=parent.SHA, states=baseline['states'],
                labels=read(SOURCE)['freeze']['labels'])


@torch.inference_mode()
def observe(system, batches):
    before = fingerprint(system)
    output = {}
    with system.parts['core'].register_forward_pre_hook(parent.no_core):
        for lang, batch in batches.items():
            result = output[lang] = {}
            enc = system.parts['enc_'+lang]
            for shape, tokens in batch.items():
                question = shape == 'query'
                records = result[shape] = []
                for chunk in tokens.split(64):
                    ids = argmax(enc(chunk, question))
                    grid = ids.new_zeros((len(chunk), 8, 8))
                    if question:
                        grid[:, -1:] = ids
                    else:
                        grid[:, :-1] = ids
                    wire = system.codec.events(grid)
                    for row in system.codec.unpack_events(wire).tolist():
                        if question:
                            records.append(row[-1])
                        else:
                            # Sparse encoding preserves the position and content of every active slot.
                            records.append([[j, f] for j, f in enumerate(row[:-1]) if f[0]])
    require(before == fingerprint(system), 'state drift')
    return output


def reduce_cell(obs, blocks, labels):
    def event(ids):
        require(len(ids) == 8 and all(type(x) is int and 0 <= x < len(labels) for x in ids), 'bad record')
        return tuple(labels[x] for x in ids)
    require(set(obs) == {'query', *blocks}, 'missing shape')
    qs = dict(zip(KEYS, map(event, obs['query']), strict=True))
    result = dict(queries=sum(qs[k] == parent.query(k) for k in KEYS))
    for shape, rows in blocks.items():
        c = Counter(exact=0, correct_count=0, gold_present=0, lookup=0, all_queries=0,
                    duplicate=0, malformed=0, invented_valid=0, absent_false_room=0, negative_false_room=0,
                    absent=0, negative=0, supported=0, supported_correct=0, conflict=0, conflict_correct=0)
        exact, capable = [], []
        for (facts, targets), slots in zip(rows, obs[shape], strict=True):
            indices = [j for j, _ in slots]
            require(indices == sorted(set(indices)) and all(type(j) is int and 0 <= j < 7 for j in indices),
                    'bad slot index')
            pred = [event(f) for _, f in slots]
            require(all(f[0] for f in pred), 'empty active slot')
            gold, actual = Counter(facts), Counter(pred)
            exact.append(gold == actual)
            c['exact'] += exact[-1]
            c['gold_present'] += gold <= actual
            c['correct_count'] += len(facts) == len(pred)
            for extra in (actual-gold).elements():
                c['duplicate' if extra in gold else classify(extra, facts[0])] += 1
            good = {}
            for k, q in qs.items():
                expected = targets.get(k, MISSING)
                answer, = data.resolve(pred, q)
                good[k] = answer == expected
                c['lookup'] += good[k]
                if expected == MISSING:
                    kind = 'negative' if k in targets else 'absent'
                    c[kind] += 1
                    c[kind+'_false_room'] += answer in ROOMS
                else:
                    kind = 'conflict' if expected == CONFLICT else 'supported'
                    c[kind] += 1
                    c[kind+'_correct'] += good[k]
            c['all_queries'] += all(good.values())
            if shape == BROAD:
                capable.append(all(good[k] for k in targets if targets[k] != CONFLICT))
        if shape == BROAD:
            for key, flags in [('exact_pairs', exact), ('evidence_pairs', capable)]:
                c[key] = sum(a and b for a, b in zip(flags[::2], flags[1::2], strict=True))
        result[shape] = dict(c)
    result['paired_gate'] = result['queries'] == 16 and all(
        result[k]['exact'] == result[k]['all_queries'] == 896 for k in ORDERS)
    result['mention_gate'] = result['queries'] == 16 and result[BROAD]['exact_pairs'] == result[BROAD]['evidence_pairs'] == 128
    return result


def reduce(raw, blocks, labels):
    require(set(raw) == set(map(str, SEEDS)) and all(set(b) == set(LANGS) for b in raw.values()), 'missing cell')
    return {s: {lang: reduce_cell(cell, blocks, labels) for lang, cell in b.items()} for s, b in raw.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['freeze', 'probe', 'verify'])
    parser.add_argument('paths', nargs='+', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    blocks = stimuli()
    plan = freeze(blocks)
    if args.action == 'verify':
        report, = args.paths
        saved = read(report)
        require(pin(saved['plan']) == pin(plan), 'plan drift')
        require(pin(dict(plan=plan, tensors=saved['tensors'])) == saved['freeze'], 'seal mismatch')
        require(reduce(saved['raw'], blocks, plan['labels']) == saved['stats'], 'summary drift')
        print('Verified offline')
        return
    folder, encoders, c3, dest = args.paths
    manifest, tok, systems, states = parent.prior.readers(folder, encoders, c3)
    require(plan['labels'] == manifest['labels'] and states == plan['states'], 'partner drift')
    batches = {lang: inputs(tok, blocks, lang) for lang in LANGS}
    seal = dict(plan=plan, tensors={lang: {k: digest(t.numpy().tobytes()) for k, t in b.items()}
                                    for lang, b in batches.items()})
    if args.action == 'freeze':
        dest.mkdir(exist_ok=False)
        write(dest/'freeze.json', seal)
        print(pin(seal), plan['counts'])
        return
    require(pin(seal) == pin(read(dest/'freeze.json')), 'freeze drift')
    write(dest/'started.json', dict(start=time.time(), freeze=pin(seal)))
    start = time.monotonic()
    raw = {}
    for seed, system in systems.items():
        raw[seed] = observe(system, batches)
        write(dest/(seed+'.json'), raw[seed])
    elapsed = time.monotonic()-start
    write(dest/'result.json', dict(**seal, freeze=pin(seal), raw=raw, stats=reduce(raw, blocks, plan['labels']),
          seconds=elapsed, threads=torch.get_num_threads(), python=platform.python_version(),
          hardware=platform.machine(), torch=str(torch.__version__), tokenizers=parent.tokenizers.__version__))
    print('Probe seconds', elapsed)


if __name__ == '__main__':
    main()
