"""Check the frozen language boundaries for MS5C without calling or training a core."""
import argparse
from collections import Counter
import json
from pathlib import Path
import platform
from random import Random
import time

import tokenizers
import torch

from . import ms5c_worlds
from .ms5b2_eval import _load
from .run_ms5a import MANIFEST, WEIGHTS, checked, fingerprint, pairs
from .s18_frames import NAMES, STATUS
from .s18b_data import resolve
from .s18b_prepare import BOS, EOS, LANGS, decode_text, digest, encode_rows
from .s18b_schema import SEEDS
from .s18b_system import System, argmax, predict_fields

PARENT = Path('reports/cognition/ms5b2b.json')
PARENT_SHA = '2eae7c80ade9135768ba9c5a7ff7c955a77a86532c95c21e6bc76b4336b19a1c'


def probe_rows():
    used, _ = ms5c_worlds._history()
    for panel in ms5c_worlds.panels():
        used.update(r['group'] for rows in panel.values() for r in rows)
    before = used.copy()
    rows = list(ms5c_worlds.conflict(Random(19010), used))
    if len(rows) != 128 or len(used-before) != 64 or any(r['group'] in before for r in rows):
        raise ValueError('invalid probe reservation')
    return rows


def language_system(folder, weights, seed, manifest):
    pins = json.loads(checked(PARENT, PARENT_SHA))['evaluation']['metadata']['weights']
    system = System('categorical', seed, manifest, None).eval().requires_grad_(False)
    parent = _load(folder/f'g22-{seed}-categorical.pt', WEIGHTS[seed])
    system.load_state_dict(parent['payload']['model'], strict=True)
    for lang in LANGS:
        name = f'selected-{seed}-{lang}.pt'
        system.parts['enc_'+lang].load_state_dict(_load(weights/name, pins[name]), strict=True)
    return system


def measure(rows, grids, labels):
    stats = []
    for row, grid in zip(rows, grids, strict=True):
        events = [tuple(labels[x] for x in e) for e in grid]
        facts = [e for e in events[:-1] if e[0]]
        query = events[-1]
        exact = Counter(facts) == Counter(row['facts'])
        stats.append(dict(joint=exact and query == row['query'], facts=exact,
                          query=query == row['query'], count=len(facts) == len(row['facts']),
                          lookup=resolve(facts, query) == row['answer']))
    return {key: dict(pairs=pairs([s[key] for s in stats]), conflict=sum(s[key] for s in stats[::2]),
                      consistent=sum(s[key] for s in stats[1::2])) for key in stats[0]}


def passes(starts):
    return set(starts) == set(map(str, SEEDS)) and all(
        run['decoded'][lang] == [*NAMES, *(v[i] for v in STATUS.values())]
        and all(run['inputs'][lang][key]['pairs'] >= 52 for key in ('joint', 'lookup'))
        for run in starts.values() for i, lang in enumerate(LANGS))


@torch.inference_mode()
def run(folder, weights, dest):
    start = time.monotonic()
    dest.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    manifest = json.loads(checked(folder/'manifest.json', MANIFEST))
    tok = tokenizers.Tokenizer.from_str(checked(folder/'tokenizer.json', manifest['tokenizer']).decode())
    rows = probe_rows()
    labels = manifest['labels']
    batch = encode_rows(rows, labels, tok)
    meanings = [*NAMES, *(v[0] for v in STATUS.values())]
    codes = torch.tensor([[labels.index(x), 1, 0, 0, 0] for x in meanings])
    starts = {}
    for seed in SEEDS:
        model = language_system(folder, weights, seed, manifest)
        before = fingerprint(model)
        wire = model.codec.answers(codes)
        decoded, grids = {}, {}
        for lang in LANGS:
            generated = model.parts['dec_'+lang].decode(wire, BOS, EOS)
            decoded[lang] = [decode_text(tok, line) for line in generated.tolist()]
            pred = argmax(predict_fields(model.parts['enc_'+lang], batch['passage_'+lang],
                                         batch['question_'+lang]))
            grids[lang] = model.codec.unpack_events(model.codec.events(pred)).tolist()
        if fingerprint(model) != before:
            raise ValueError('model changed')
        blob = json.dumps(grids, sort_keys=True).encode()
        (dest/f'{seed}.json').write_bytes(blob)
        starts[str(seed)] = dict(decoded=decoded, grids=digest(blob),
                                 inputs={l: measure(rows, grids[l], labels) for l in LANGS})
    result = dict(parent=PARENT_SHA, panel=digest(json.dumps(rows, sort_keys=True).encode()),
                  torch=str(torch.__version__), python=platform.python_version(),
                  tokenizers=tokenizers.__version__, threads=torch.get_num_threads(),
                  seconds=time.monotonic()-start, starts=starts, passed=passes(starts))
    (dest/'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print('boundary check:', result['passed'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('folder', 'weights', 'dest'):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
