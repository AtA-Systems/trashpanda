"""Build the pinned clean practice and validation tensors. No confirmation rows exported."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import tokenizers
import torch

from .ms5c1_plan import batch, pin, reserve
from .run_ms5a import MANIFEST, checked
from .s18b_data import resolve
from .s18b_prepare import digest, encode_rows
from .s18b_schema import END, records

PLAN = Path('reports/cognition/ms5c1-plan.json')
PLAN_SHA = '165610a040cdf0d07e63821470d6c1ad42dae207307d7ec0f2241366b28bdf01'


def encode(rows, index, stream):
    bits, fields, codes = [], [], []
    for r in rows:
        grid = records(r['facts'], r['query'])
        answer = r['answer']
        if not 1 <= len(answer) <= 4 or resolve(r['facts'], r['query']) != answer:
            raise ValueError('invalid direct supervision')
        bits.append((grid, answer))
        fields.append([[index[x] for x in event] for event in grid])
        codes.append([*(index[x] for x in answer), END, *([0]*(4-len(answer)))])
    stream.update(json.dumps(bits, separators=(',', ':')).encode()+b'\n')
    return torch.tensor(fields), torch.tensor(codes)


def prepare(folder, dest):
    torch.set_num_threads(1)
    raw = checked(folder/'manifest.json', MANIFEST)
    manifest = json.loads(raw)
    labels = manifest['labels']
    index = {x: i for i, x in enumerate(labels)}
    tok = tokenizers.Tokenizer.from_str(checked(folder/'tokenizer.json', manifest['tokenizer']).decode())
    plan = json.loads(checked(PLAN, PLAN_SHA))
    panels, swap, excluded = reserve()
    if (list(map(pin, panels)) != plan['reader'] or pin(swap) != plan['downstream']
            or pin(sorted(excluded)) != plan['exclusions']):
        raise ValueError('reserved data changed')
    validation = {}
    for i, panel in enumerate(panels):
        for family, rows in panel.items():
            encoded = encode_rows(rows, labels, tok)
            if not i:
                validation[family] = {k: encoded[k] for k in ('fields', 'codes')}
    fields = torch.empty(5000, 24, 8, 8, dtype=torch.long)
    codes = torch.empty(5000, 24, 5, dtype=torch.long)
    stream = sha256()
    groups = set()
    for step in range(5000):
        rows = batch(step, excluded)
        groups.update(r['group'] for r in rows if 'kind' in r)
        fields[step], codes[step] = encode(rows, index, stream)
    if (stream.hexdigest() != plan['stream'] or len(groups) != plan['practice_groups']
            or not groups.isdisjoint(excluded)):
        raise ValueError('practice drift or leakage')
    dest.mkdir(exist_ok=False)
    (dest/'manifest.json').write_bytes(raw)
    torch.save(dict(train=dict(fields=fields, codes=codes), validation=validation), dest/'pack.pt')
    pins = dict(pack=digest((dest/'pack.pt').read_bytes()), stream=stream.hexdigest(),
                validation=plan['reader'][0], confirmation=plan['reader'][1])
    (dest/'pins.json').write_text(json.dumps(pins)+'\n')
    print(pins)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('dest', type=Path)
    prepare(**vars(p.parse_args()))
