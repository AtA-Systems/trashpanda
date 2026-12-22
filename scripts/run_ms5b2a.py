"""Frozen passage-only MS5B.2A readout and paired predicate sensitivity checks."""
import argparse
from collections import Counter, defaultdict
from io import BytesIO
import json
from pathlib import Path
import platform
from random import Random
from statistics import mean, quantiles
import time

import tokenizers
import torch
from torch.nn.utils.rnn import pad_sequence

from .ms5b2a_worlds import worlds
from .run_ms5a import MANIFEST, checked, fingerprint
from .s18b_model import Encoder
from .s18b_noise import canonical_ids
from .s18b_prepare import LANGS, digest, encode_text
from .s18b_schema import SEEDS
from .s18b_system import argmax

PARENT = Path('reports/cognition/ms5b2.json')
PARENT_SHA = '7624ad85933653b96251b9a87db813c89242cadf03aaebda222dacd364d34942'


def pins():
    return json.loads(checked(PARENT, PARENT_SHA))['evaluation']['metadata']['weights']


def panel_hash(rows):
    return digest(json.dumps(rows, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode())


@torch.inference_mode()
def run(folder, weights, dest):
    start = time.monotonic()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    manifest = json.loads(checked(folder/'manifest.json', MANIFEST))
    tok = tokenizers.Tokenizer.from_str(checked(folder/'tokenizer.json', manifest['tokenizer']).decode())
    rows = worlds()
    inputs = {l: pad_sequence([torch.tensor(encode_text(tok, r['passage'][l])) for r in rows],
                              batch_first=True) for l in LANGS}
    states = {name: torch.load(BytesIO(checked(weights/name, sha)), weights_only=True,
                               map_location='cpu') for name, sha in pins().items()}
    dest.mkdir(exist_ok=False)
    result = dict(panel=panel_hash(rows), torch=str(torch.__version__), python=platform.python_version(),
                  tokenizers=tokenizers.__version__, threads=torch.get_num_threads(), returns={})
    for name, state in states.items():
        lang = Path(name).stem.split('-')[-1]
        net = Encoder(manifest['vocab'], manifest['concepts']).eval().requires_grad_(False)
        net.load_state_dict(state, strict=True)
        before = fingerprint(net)
        ids = torch.cat([argmax(net(batch, False)) for batch in inputs[lang].split(128)])
        if fingerprint(net) != before or ids.shape != (len(rows), 7, 8):
            raise ValueError('invalid encoder state or shape')
        blob = canonical_ids(ids, manifest['concepts']).byte().numpy().tobytes()
        (dest/(name+'.bin')).write_bytes(blob)
        result['returns'][name] = digest(blob)
        print(name, 'complete', flush=True)
    result['seconds'] = time.monotonic()-start
    (dest/'receipt.json').write_text(json.dumps(result, indent=2)+'\n')


def classify(gold, predicted):
    expected, actual = Counter(gold), Counter(predicted)
    missing = bool(expected-actual)
    extra = bool(actual-expected)
    return dict(n=1, exact=int(not (missing or extra)), missing=int(missing),
                surplus_only=int(extra and not missing), over=int(len(predicted) > len(gold)),
                under=int(len(predicted) < len(gold)),
                self_link=int(any(e[1] == e[4] != '' for e in predicted)))


def reduce_fit(rows, grids, labels):
    counts = defaultdict(Counter)
    by_world = defaultdict(lambda: [0]*64)
    order = defaultdict(list)
    for row, grid in zip(rows, grids, strict=True):
        facts = [tuple(labels[i] for i in e) for e in grid if e[0]]
        stats = classify(row['facts'], facts)
        mask = row['mask']
        word = row['facts'][0][0] if len(set(mask)) == 1 else row['dimension']+'-mixed'
        key = row['family']+':'+word
        counts[key].update(stats)
        order[row['world'], row['family'], row['dimension'], mask].append(stats['over'])
        if row['family'] == 'rewire3' and row['dimension'] == 'older':
            by_world[word][row['world']] += stats['over']
    switches = Counter(family+':'+dim for (_, family, dim, _), values in order.items()
                       if min(values) != max(values))
    return dict(counts=dict(counts), rewire_age=dict(by_world), order_switches=dict(switches))


def contrast(fits):
    """Target English 18002: 6 all-younger vs 36 mixed inverse renderings per world."""
    diffs = {}
    for arm in 'BC':
        values = fits[f'{arm}-18002-en.pt']['rewire_age']
        diffs[arm] = [100*(u/6-m/36) for u, m in zip(values['younger'], values['older-mixed'], strict=True)]
    paired = [(a+b)/2 for a, b in zip(diffs['B'], diffs['C'], strict=True)]
    rng = Random(19006)
    samples = [sum(rng.choices(paired, k=64))/64 for _ in range(10000)]
    q = quantiles(samples, n=1000, method='inclusive')
    return dict(by_arm_pp={k: mean(v) for k, v in diffs.items()}, delta_pp=mean(paired),
                ci95_pp=[q[24], q[974]])


def reduce(folder, raw):
    labels = json.loads(checked(folder/'manifest.json', MANIFEST))['labels']
    receipt = json.loads((raw/'receipt.json').read_bytes())
    rows = worlds()
    if receipt['panel'] != panel_hash(rows) or set(receipt['returns']) != set(pins()):
        raise ValueError('incomplete or wrong inputs')
    fits = {}
    for name, sha in receipt['returns'].items():
        blob = checked(raw/(name+'.bin'), sha)
        grids = torch.frombuffer(bytearray(blob), dtype=torch.uint8).reshape(len(rows), 7, 8)
        if int(grids.max()) >= len(labels) or not torch.equal(canonical_ids(grids, len(labels)), grids):
            raise ValueError('invalid records')
        fits[name] = reduce_fit(rows, grids.tolist(), labels)
    return dict(receipt=receipt, fits=fits, contrast=contrast(fits))


def verify(data):
    expected = {f'{a}-{s}-{l}.pt' for a in 'BC' for s in SEEDS for l in LANGS}
    if (set(data['fits']) != expected or set(data['receipt']['returns']) != expected
            or set(pins()) != expected or panel_hash(worlds()) != data['receipt']['panel']):
        raise ValueError('unexpected inputs')
    for fit in data['fits'].values():
        for family, orders, mixed in [('chain2', 2, 2), ('chain3', 6, 6), ('rewire3', 6, 6)]:
            for word in ['older', 'younger', 'heavier', 'lighter', 'older-mixed', 'heavier-mixed']:
                c = fit['counts'][family+':'+word]
                n = 64*orders*(mixed if word.endswith('-mixed') else 1)
                if (c['n'] != n or c['exact']+c['missing']+c['surplus_only'] != n
                        or not 0 <= c['surplus_only'] <= c['over'] <= n-c['exact']
                        or not 0 <= c['under'] <= c['missing'] or not 0 <= c['self_link'] <= n-c['exact']):
                    raise ValueError('inconsistent counts')
        for word in ('older', 'younger', 'older-mixed'):
            v = fit['rewire_age'][word]
            if (len(v) != 64 or sum(v) != fit['counts']['rewire3:'+word]['over']
                    or any(not 0 <= x <= (36 if word.endswith('-mixed') else 6) for x in v)):
                raise ValueError('inconsistent world totals')
    if contrast(data['fits']) != data['contrast']:
        raise ValueError('contrast mismatch')
    return data['contrast']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest='action')
    for action, names in [('run', ['folder', 'weights', 'dest']), ('reduce', ['folder', 'raw', 'output']),
                          ('verify', ['report'])]:
        command = commands.add_parser(action)
        for name in names:
            command.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.action == 'run':
        run(args.folder, args.weights, args.dest)
    elif args.action == 'reduce':
        data = reduce(args.folder, args.raw)
        print(verify(data))
        with args.output.open('x') as out:
            json.dump(data, out, allow_nan=False, sort_keys=True)
            out.write('\n')
    else:
        print(verify(json.loads(args.report.read_bytes())))
