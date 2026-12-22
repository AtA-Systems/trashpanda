"""Seal two MS5C.3 practice streams and fresh supplied-field diagnostic panels."""
import io
import json
from pathlib import Path
import sys

import tokenizers
import torch

from .ms5c1_plan import pin
from .ms5c1_prepare import PLAN, PLAN_SHA
from .ms5c3_data import panels
from .ms5c3_balance import rebalance
from .run_ms5a import MANIFEST, checked
from .s18b_prepare import digest, encode_rows
from .run_ms5b1 import REGRESSION


def pair(query):
    return tuple(sorted((query[1], query[4])))


def strata(panel, seen):
    result = {}
    for family, data in panel.items():
        if family not in REGRESSION:
            flags = [pair(q) in seen for q in data['fields'][:, -1].tolist()]
            result[family] = ''.join(str(int(a)+int(b)) for a,b in zip(flags[::2], flags[1::2], strict=True))
    return result


def prepare(folder, practice, dest):
    torch.set_num_threads(1)
    raw = checked(folder/'manifest.json', MANIFEST)
    manifest = json.loads(raw)
    tok = tokenizers.Tokenizer.from_str(checked(folder/'tokenizer.json', manifest['tokenizer']).decode())
    labels = manifest['labels']
    plan = json.loads(checked(PLAN, PLAN_SHA))
    old = json.loads((practice/'pins.json').read_bytes())
    if old['stream'] != plan['stream']:
        raise ValueError('practice stream changed')
    train = torch.load(io.BytesIO(checked(practice/'pack.pt', old['pack'])), weights_only=True)['train']
    queries = train['fields'][:, :, -1].reshape(-1, 8).tolist()
    seen = {pair(q) for q in queries if labels[q[0]] in ('older','younger','heavier','lighter')}
    if len(seen) != 161:
        raise ValueError('practice exposure drift')
    probe = json.loads(Path('reports/cognition/ms5c3-probe.json').read_bytes())
    if len(set(probe['groups'])) != 512:
        raise ValueError('missing diagnostic exclusions')
    validation, confirmation = panels(set(probe['groups']))
    balanced, stats = rebalance(train, labels)
    def encode(panel):
        return {f: {k:v for k,v in encode_rows(rows, labels, tok).items() if k in ('fields','codes')}
                for f, rows in panel.items()}
    val, test = encode(validation), encode(confirmation)
    target = dest/'train'
    target.mkdir(parents=True, exist_ok=False)
    (target/'manifest.json').write_bytes(raw)
    torch.save(dict(train=train, validation=val), target/'pack.pt')
    torch.save(test, dest/'confirmation.pt')
    pins = dict(pack=digest((target/'pack.pt').read_bytes()), stream=old['stream'],
                validation=pin(validation), confirmation=pin(confirmation))
    (target/'pins.json').write_text(json.dumps(pins)+'\n')
    torch.save(balanced, target/'balanced.pt')
    sha = digest((target/'balanced.pt').read_bytes())
    (target/'balanced.sha256').write_text(sha+'\n')
    inventory = dict(panels=dict(pins, balanced=sha), balance=stats, probe=probe['panel'], test=digest((dest/'confirmation.pt').read_bytes()),
                     validation=strata(val, seen), confirmation=strata(test, seen))
    (dest/'inventory.json').write_text(json.dumps(inventory, sort_keys=True)+'\n')
    print(pins)


if __name__ == '__main__':
    prepare(*map(Path, sys.argv[1:]))
