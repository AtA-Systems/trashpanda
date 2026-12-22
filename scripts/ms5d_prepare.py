"""Seal MS5D clean practice and local panels without model inference."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import tokenizers
import torch

from . import ms5d_data as d
from .ms5c1_plan import pin
from .ms5c2_report import read, write
from .ms5d_inventory import audit_pool, forbidden, populations
from .run_ms5a import MANIFEST, checked
from .s18_frames import NAMES
from .s18b_prepare import digest, encode_rows
from .s18b_schema import END, records

INVENTORY = Path('reports/cognition/ms5d-inventory.json')
INVENTORY_SHA = '6869e14d5ddd8c9fb8445751159561536ee05f2cf7c65214b467d9d91e453cb4'


def history(cache=None):
    inventory = json.loads(checked(INVENTORY, INVENTORY_SHA))
    excluded = set(read(cache)) if cache else forbidden()
    current = dict(excluded=len(excluded), digest=pin(sorted(excluded)),
                   pools={k: audit_pool(c, e, excluded) for k, c, e in populations()})
    d.require(current == inventory, 'post-exclusion inventory drift')
    return excluded, inventory


def encode(rows, index):
    fields, codes = [], []
    for row in rows:
        answer = row['transitive']
        d.require(answer == d.worlds.infer(row['facts'], row['query']) and index[answer] > END,
                  'invalid reasoning target')
        grid = records(row['facts'], row['query'])
        fields.append([[index[x] for x in event] for event in grid])
        codes.append([index[answer], END, 0, 0, 0])
    return dict(fields=torch.tensor(fields), codes=torch.tensor(codes))


def practice(excluded, population, index):
    train = dict(fields=torch.empty(5000, 24, 8, 8, dtype=torch.long),
                 codes=torch.empty(5000, 24, 5, dtype=torch.long))
    stream = sha256()
    asserted, queried = set(), set()
    counts = {f: defaultdict(Counter) for f in d.PAIRS}
    for step, batch in enumerate(d.batches(population)):
        for row, people in batch:
            family = counts[row['family']]
            q = row['query']
            target = row['transitive']
            side = 'missing' if target == d.MISSING else ('left' if target == q[1] else 'right')
            d.require(target in (d.MISSING, q[1], q[4]), 'invalid endpoint')
            d.require(row['group'] not in excluded, 'practice leakage')
            family['groups'][row['group']] += 1
            family['rows'][pin((row['facts'], q))] += 1
            family['targets'][side] += 1
            for role, person in zip('ABCDE', people):
                family['role_'+role][person] += 1
            for event, seen, key in [(q, queried, 'query')] + [(f, asserted, 'fact') for f in row['facts']]:
                pair = d.edge(event)
                d.require(pair in d.data._ALLOWED, 'unauthorized training pair')
                family[key][d.data._group(pair)] += 1
                seen.add(pair)
        encoded = encode([r for r, _ in batch], index)
        for key, values in encoded.items():
            train[key][step] = values
            stream.update(values.numpy().astype('<i8', copy=False).tobytes())
    d.require(step == 4999 and set().union(*queried) == set(NAMES), 'practice coverage')
    summary = {}
    for family, stats in counts.items():
        total = 10000 * d.SLOTS.count(family)
        named = total//2 if family in d.INDIRECT else total
        d.require(stats['targets'] == Counter(left=named//2, right=named//2, missing=total-named),
                  'unbalanced targets')
        summary[family] = dict(targets=stats['targets'], **{
            k: dict(distinct=len(c), maximum=max(c.values()), total=sum(c.values()))
            for k, c in stats.items() if k != 'targets'})
    return train, stream.hexdigest(), asserted, queried, counts, summary


def prepare(folder, dest, cache=None):
    torch.set_num_threads(1)
    dest.mkdir(exist_ok=False)
    raw = checked(folder/'manifest.json', MANIFEST)
    manifest = json.loads(raw)
    labels = manifest['labels']
    index = {x: i for i, x in enumerate(labels)}
    tok = tokenizers.Tokenizer.from_str(checked(folder/'tokenizer.json', manifest['tokenizer']).decode())
    excluded, inventory = history(cache)
    panels = d.panels(excluded)
    validation = {}
    for split, panel in panels.items():
        for family, rows in panel.items():
            reader = encode_rows(rows, labels, tok)
            path = encode(rows, index)
            d.require(torch.equal(path['fields'], reader['fields']), 'wire mismatch')
            difference = (path['codes'] != reader['codes']).any(dim=1).tolist()
            d.require(difference == [family in d.INDIRECT, False]*64, 'incorrect contrast')
            if split == 'validation':
                validation[family] = path
    train, stream, asserted, queried, counts, summary = practice(excluded, d.pools(excluded, inventory), index)
    exposure = {s: {f: d.exposure(rows, asserted, queried) for f, rows in panel.items()}
                for s, panel in panels.items()}
    trainer = dest/'train'
    sealed = dest/'sealed'
    trainer.mkdir()
    sealed.mkdir()
    (trainer/'manifest.json').write_bytes(raw)
    torch.save(dict(train=train, validation=validation), trainer/'train.pt')
    training = dict(pack=digest((trainer/'train.pt').read_bytes()), stream=stream,
                    validation=pin(panels['validation']))
    write(trainer/'pins.json', training)
    for key, obj in dict(**panels, exposure=exposure, frequencies=counts).items():
        write(sealed/(key+'.json'), obj)
    pins = dict(trainer=training, confirmation=pin(panels['confirmation']), validation=training['validation'],
                exposure=pin(exposure), frequencies=pin(counts), inventory=INVENTORY_SHA, downstream=d.DOWNSTREAM)
    write(sealed/'pins.json', pins)
    result = dict(pins=pins, practice=summary, asserted_pairs=len(asserted), queried_pairs=len(queried),
                  excluded=len(excluded), prompts_per_split=640, positive_chains_per_split=192)
    write(dest/'audit.json', result)
    print(json.dumps(pins, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('dest', type=Path)
    parser.add_argument('--cache', type=Path, help='optional historical group list; must match frozen digest')
    prepare(**vars(parser.parse_args()))
