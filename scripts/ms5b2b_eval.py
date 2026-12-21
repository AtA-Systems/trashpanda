"""MS5B.2b whole-passage CPU confirmation: FOLDER WEIGHTS DEST or --replay DEST.

Paired metrics are [before, after, broken, fixed] on adjacent pairs (retention:
individual rows). Wording by_predicate counts individual passages: exact facts,
joint facts and query, over/under record count; missing counts omitted records.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import platform

import tokenizers
import torch

from .ms5b2_eval import _load, diagnostics
from .run_ms5a import MANIFEST, WEIGHTS, checked, fingerprint
from .run_ms5b1 import PRIMARY, REGRESSION, compare, observe
from .s18b_prepare import LANGS, digest, encode_rows
from .s18b_schema import SEEDS
from .s18b_system import System

ARMS = ('early', 'final', 'selected')
ROUTES = ('original', *ARMS)
FAMILIES = (*PRIMARY, 'wording', *REGRESSION)


def _panels():
    from .ms5b2b_data import panels
    data = panels()[1]
    if set(data) != set(FAMILIES) or any(len(rows) != 128 for rows in data.values()):
        raise ValueError('incomplete confirmation panels')
    return data


def _wording(items, rows, labels):
    result = {p: dict(exact=0, joint=0, over=0, under=0, missing=0)
              for p in ('older', 'younger')}
    for i, (item, row) in enumerate(zip(items, rows, strict=True)):
        predicate = row['facts'][0][0]
        if predicate not in result or (i % 2 and predicate == rows[i-1]['facts'][0][0]):
            raise ValueError('expected adjacent older/younger passages')
        counts = result[predicate]
        grid = [tuple(labels[x] for x in e) for e in item['grid']]
        pred = Counter(e for e in grid[:-1] if e[0])
        gold = Counter(row['facts'])
        counts['exact'] += pred == gold
        counts['joint'] += pred == gold and grid[-1] == row['query']
        counts['over'] += pred.total() > gold.total()
        counts['under'] += pred.total() < gold.total()
        counts['missing'] += (gold - pred).total()
    return result


def reduce_cell(routes, rows, family, labels):
    if set(routes) != set(ROUTES) or family not in FAMILIES:
        raise ValueError('invalid routes or family')
    errors = {r: diagnostics(items, rows, labels) for r, items in routes.items()}
    if any(d['overflow'] for d in errors.values()):
        raise ValueError('unexpected overflow on whole passage')
    paired, scores = {}, {}
    rule = 'edge' if family == 'wording' else family
    for before, after in [('original', r) for r in ARMS] + [('early', 'final'), ('early', 'selected')]:
        result = compare([routes[before], routes[after]], rows, rule, labels)
        del result['overflow'], result['rejected']
        paired[before+'->'+after] = result
        for i, route in enumerate((before, after)):
            scores[route] = {key: values[i] for key, values in result.items()}
    cell = dict(units=128 if family in REGRESSION else 64, routes=scores,
                paired=paired, diagnostics=errors)
    if family == 'wording':
        cell['by_predicate'] = {r: _wording(items, rows, labels) for r, items in routes.items()}
    return cell


def decision(cells, arm):
    if set(cells) != set(FAMILIES) or arm not in ARMS:
        raise ValueError('incomplete decision or invalid arm')
    return dict(comparisons=all(cells[f]['routes'][arm][m] >= 52
                                for f in PRIMARY for m in ('joint', 'path')),
                direct=cells['direct']['routes'][arm]['joint'] >= 63,
                retention=all(cells[f]['routes']['original'][m] - cells[f]['routes'][arm][m] <= 6
                              for f in REGRESSION for m in ('joint', 'en', 'es', 'both')),
                wording=cells['wording']['routes'][arm]['joint'] >= 52)


def _reduce(dest, data, expected=None):
    starts = {}
    worlds = digest(json.dumps(data, sort_keys=True).encode())
    for seed in SEEDS:
        key = str(seed)
        path = dest/f'{seed}.json'
        blob = path.read_bytes() if expected is None else checked(path, expected['starts'][key]['sha256'])
        raw = json.loads(blob)
        if seed == SEEDS[0]:
            metadata = raw['metadata']
        details = raw['details']
        if (raw['seed'] != seed or raw['metadata'] != metadata or metadata['worlds'] != worlds
                or set(details) != set(LANGS) or any(set(v) != set(FAMILIES) for v in details.values())):
            raise ValueError('mismatched replay inputs')
        cells = {l: {f: reduce_cell(details[l][f], data[f], f, metadata['labels'])
                     for f in FAMILIES} for l in LANGS}
        decisions = {a: {l: decision(cells[l], a) for l in LANGS} for a in ARMS}
        starts[key] = dict(cells=cells, decision=decisions, sha256=digest(blob), seconds=raw['seconds'])
    gate = {a: all(all(s['decision'][a][l].values()) for s in starts.values() for l in LANGS)
            for a in ARMS}
    return dict(metadata=metadata, starts=starts, gate=gate)


def replay(dest: Path):
    """Regenerate confirmation rows and check raw logs against any saved summary."""
    path = dest/'summary.json'
    expected = json.loads(path.read_bytes()) if path.exists() else None
    result = _reduce(dest, _panels(), expected)
    if expected is not None and result != expected:
        raise ValueError('summary differs from replay')
    return result


def _pins(weights):
    pins = json.loads((weights/'pins.json').read_bytes())
    names = {f'{a}-{s}-{l}.pt' for a in ARMS for s in SEEDS for l in LANGS}
    if not isinstance(pins, dict) or set(pins) != names:
        raise ValueError('wrong encoder pin set')
    for name, pin in pins.items():
        checked(weights/name, pin)
    return pins


def _readout(model, tok, batches, weights, seed, pins):
    details = {l: {f: {} for f in FAMILIES} for l in LANGS}
    seconds = dict.fromkeys(ROUTES, 0.)
    for route in ROUTES:
        if route != 'original':
            for lang in LANGS:
                name = f'{route}-{seed}-{lang}.pt'
                model.parts['enc_'+lang].load_state_dict(_load(weights/name, pins[name]))
        before = fingerprint(model)
        for lang in LANGS:
            for family, batch in batches.items():
                items, elapsed = observe(model, tok, batch['passage_'+lang], batch['question_'+lang],
                                         lang, False)
                details[lang][family][route] = items
                seconds[route] += elapsed
        if fingerprint(model) != before:
            raise ValueError('model changed during inference')
    return details, seconds


@torch.inference_mode()
def evaluate(folder: Path, weights: Path, dest: Path):
    dest.mkdir(exist_ok=False)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    pins = _pins(weights)
    manifest = json.loads(checked(folder/'manifest.json', MANIFEST))
    tok = tokenizers.Tokenizer.from_str(checked(folder/'tokenizer.json', manifest['tokenizer']).decode())
    files = {s: f'g22-{s}-categorical.pt' for s in SEEDS}
    inputs = {'manifest.json': MANIFEST, 'tokenizer.json': manifest['tokenizer'],
              **{files[s]: WEIGHTS[s] for s in SEEDS}}
    for s in SEEDS:
        checked(folder/files[s], WEIGHTS[s])
    data = _panels()
    metadata = dict(inputs=inputs, weights=pins, labels=manifest['labels'],
                    worlds=digest(json.dumps(data, sort_keys=True).encode()),
                    python=platform.python_version(), torch=str(torch.__version__),
                    tokenizers=tokenizers.__version__, device='cpu', threads=torch.get_num_threads())
    batches = {f: encode_rows(rows, manifest['labels'], tok) for f, rows in data.items()}
    for seed in SEEDS:
        model = System('categorical', seed, manifest, None).eval().requires_grad_(False)
        model.load_state_dict(_load(folder/files[seed], WEIGHTS[seed])['payload']['model'])
        details, seconds = _readout(model, tok, batches, weights, seed, pins)
        raw = dict(seed=seed, metadata=metadata, details=details, seconds=seconds)
        (dest/f'{seed}.json').write_text(json.dumps(raw, separators=(',', ':'))+'\n')
        print('Completed', seed, flush=True)
    for name, pin in inputs.items():
        checked(folder/name, pin)
    if _pins(weights) != pins:
        raise ValueError('encoder pins changed')
    summary = _reduce(dest, data)
    (dest/'summary.json').write_text(json.dumps(summary, separators=(',', ':'))+'\n')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', type=Path, metavar='DEST')
    parser.add_argument('paths', nargs='*', type=Path)
    args = parser.parse_args()
    if args.replay and not args.paths:
        summary = replay(args.replay)
    elif not args.replay and len(args.paths) == 3:
        summary = evaluate(*args.paths)
    else:
        parser.error('expected FOLDER WEIGHTS DEST or --replay DEST')
    print(json.dumps(summary['gate']))
