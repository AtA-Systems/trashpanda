"""Compile the exploratory synthetic 17A stream, with fixed shapes and cost boundaries."""
import sys
from pathlib import Path

import torch
import s17a_data as data
import s17a_text as text
import s17a_train as train
from s16b_prepare import digest, fields
from run_s16 import sha
from trashpanda.cognition.interfaces import Slots
from trashpanda.cognition.tasks import execute


def pad(tensor, n):
    if tensor.size(1) > n:
        raise ValueError('input exceeds token budget')
    return torch.nn.functional.pad(tensor, (0, n - tensor.size(1)))


def inputs(texts):
    local, control = {}, []
    for lang in data.LANGS:
        local[lang] = pad(train.input_tokens(texts[lang], lang, False), 96)
        control.append(pad(train.input_tokens(texts[lang], lang, True), 97))
    return dict(local, control=torch.cat(control))


def costs(stream):
    costs = {}
    for module in train.MODULES:
        target = (stream['targets'][0].long() if module == 'control' else
                  Slots(torch.zeros(32, 32, 256), torch.ones(32, 32, dtype=torch.bool)))
        costs[module] = train.counted_flops(train.make_model(module, 0, 'cpu'),
                                           stream['limited'][module][0].long(), target)
    bridge = sum(costs[l] for l in data.LANGS)
    budget = min(bridge, costs['control']) * data.STEPS
    cutoffs = {m: {a: budget // (costs[m] if m == 'control' else bridge) for a in data.ARMS}
               for m in train.MODULES}
    return costs, cutoffs


def prepare():
    val, test, blocked = data.panels()
    train_data = {arm: {m: torch.empty(data.STEPS, 64 if m == 'control' else 32,
                                      97 if m == 'control' else 96, dtype=torch.uint8)
                        for m in train.MODULES} for arm in data.ARMS}
    train_data['fields'] = torch.empty(data.STEPS, 32, 32, 6, dtype=torch.int16)
    train_data['targets'] = torch.empty(data.STEPS, 64, 9, dtype=torch.uint8)
    coverage = {l: {a: set() for a in data.ARMS} for l in data.LANGS}
    lengths = {l: {a: [0, 0] for a in data.ARMS} for l in data.LANGS}
    for i in range(data.STEPS):
        rows = data.batch(i, blocked)
        train_data['fields'][i] = fields([(r[0], None) for r in rows])
        train_data['targets'][i] = train.output_tokens([(r[3], execute(r[0])[0]) for r in rows]*2)
        for arm in data.ARMS:
            texts = {l: data.render_train(rows, arm, l) for l in data.LANGS}
            for lang, lines in texts.items():
                for line in lines:
                    words = line.split()
                    coverage[lang][arm].update(words)
                    stats = lengths[lang][arm]
                    stats[0] += len(words)+2
                    stats[1] = max(stats[1], len(words)+2)
            for m, x in inputs(texts).items():
                train_data[arm][m][i] = x
        if i % 1000 == 999:
            print('compiled', i+1, flush=True)
    validation = {}
    for split, groups in [('val', val), ('test', test)]:
        rows = [t for worlds in groups.values() for world in worlds for t in world[:2]]
        for c in ('familiar', 'question', 'full'):
            texts = {l: data.render_panel(groups, split, c, l) for l in data.LANGS}
            for lang, lines in texts.items():
                actual = set(' '.join(lines).split())
                if coverage[lang]['limited'] != coverage[lang]['diverse'] or not actual <= coverage[lang]['limited']:
                    raise ValueError((lang, 'coverage mismatch', actual - coverage[lang]['limited']))
                train.input_tokens(lines, lang, False)
            if split == 'val':
                validation[c] = inputs({l: [line for j,line in enumerate(lines) if j%4 < 2]
                                        for l,lines in texts.items()})
        if split == 'val':
            validation['fields'] = fields([(t, None) for t in rows])
            validation['gold'] = [execute(t)[0] for t in rows]
    flops, cutoffs = costs(train_data)
    manifest = dict(steps=data.STEPS, seed=data.SEED, synthetic=True, splits=digest([val, test]),
                    renderer=sha(text.__file__), generator=sha(data.__file__), lengths=lengths,
                    vocab={l: sorted(v['limited']) for l,v in coverage.items()},
                    flops_per_update=flops, cutoffs=cutoffs)
    return dict(manifest=manifest, train=train_data, validation=validation)


if __name__ == '__main__':
    dest = Path(sys.argv[1])
    dest.parent.mkdir(parents=True, exist_ok=True)
    pack = prepare()
    with dest.open('xb') as f:
        torch.save(pack, f)
    print(pack['manifest'])
