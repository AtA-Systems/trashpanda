"""MS5B.2 CPU readout. Run with INPUT WEIGHTS DEST; replay(DEST) needs no weights.

Cells count successful adjacent pairs (regression: rows). Paired arrays are
[before, after, broken, fixed]. Diagnostics count individual passage records
or agent/recipient occurrences, not pairs; record_count_errors counts rows.
Overflow placeholders count only as overflow/count errors, not omissions.
"""
import argparse
from collections import Counter
from io import BytesIO
import json
from pathlib import Path
import platform

import tokenizers
import torch

from .run_ms5a import MANIFEST, WEIGHTS, checked, fingerprint
from .run_ms5b1 import PRIMARY, REGRESSION, compare, observe, segments
from .s18b_prepare import LANGS, digest, encode_rows
from .s18b_schema import SEEDS
from .s18b_system import System

ARMS = ('B', 'C')
ROUTES = ('original', 'B', 'C', 'B_split', 'C_split')
FAMILIES = (*PRIMARY, 'unfamiliar', *REGRESSION)


def _panels():
    from .ms5b2_data import panels
    data = panels()
    if set(data) != set(FAMILIES) or any(len(rows) != 128 for rows in data.values()):
        raise ValueError('incomplete held-out panels')
    return data


def _entities(records):
    return Counter(e[i] for e in records for i in (1, 4) if e[i])


def diagnostics(items, rows, labels):
    """Cancel exact multiset matches first. Duplicate = excess copy of a
    record already seen; extra = first copy of an unexpected record. Invented
    entities are occurrences absent from the entire gold passage. A reversed
    binding swaps both endpoints but preserves the predicate and other fields.
    """
    counts = Counter(missing=0, duplicate=0, extra=0, invented_entities=0,
                     missing_entities=0, duplicate_entities=0, reversed_bindings=0,
                     record_count_errors=0, overflow=0, rejected=0)
    for item, row in zip(items, rows, strict=True):
        grid = item['grid']
        if (len(grid) != 8 or any(len(e) != 8 for e in grid)
                or any(type(x) is not int or not 0 <= x < len(labels) for e in grid for x in e)
                or type(item['overflow']) is not bool or set(item['text']) != set(LANGS)):
            raise ValueError('invalid observation')
        counts['rejected'] += None in item['text'].values()
        if item['overflow']:
            counts['overflow'] += 1
            counts['record_count_errors'] += 1
            continue
        facts = [tuple(labels[x] for x in e) for e in grid[:-1] if labels[e[0]]]
        gold, pred = Counter(row['facts']), Counter(facts)
        missing, extra = gold - pred, pred - gold
        counts['record_count_errors'] += len(facts) != len(row['facts'])
        counts['missing'] += sum(missing.values())
        novel = len(extra.keys() - gold.keys())
        counts['extra'] += novel
        counts['duplicate'] += sum(extra.values()) - novel
        for e, n in missing.items():
            if e[1] and e[4] and e[1] != e[4]:
                reverse = (e[0], e[4], *e[2:4], e[1], *e[5:])
                counts['reversed_bindings'] += min(n, extra[reverse])
        wanted, seen = _entities(row['facts']), _entities(facts)
        counts['missing_entities'] += sum((wanted - seen).values())
        for name, n in (seen - wanted).items():
            counts['duplicate_entities' if name in wanted else 'invented_entities'] += n
    return dict(counts)


def reduce_cell(routes, rows, family, labels):
    if set(routes) != set(ROUTES) or family not in FAMILIES:
        raise ValueError('invalid routes or family')
    errors = {k: diagnostics(v, rows, labels) for k, v in routes.items()}
    paired, scores = {}, {}
    # Unfamiliar uses the same adjacent-pair rule as edge, but is not gated.
    rule = 'edge' if family == 'unfamiliar' else family
    contrasts = [('original', k) for k in ROUTES[1:]] + [('B', 'C'), ('B_split', 'C_split')]
    for before, after in contrasts:
        result = compare([routes[before], routes[after]], rows, rule, labels)
        del result['overflow'], result['rejected']
        paired[before+'->'+after] = result
        for i, route in enumerate((before, after)):
            scores[route] = {key: values[i] for key, values in result.items()}
    return dict(units=128 if family in REGRESSION else 64, routes=scores,
                paired=paired, diagnostics=errors)


def decision(cells, arm):
    """One start and input language. Only whole-passage routes decide."""
    if set(cells) != set(FAMILIES) or arm not in ARMS:
        raise ValueError('incomplete decision or invalid arm')
    return dict(comparisons=all(cells[f]['routes'][arm][m] >= 52
                                for f in PRIMARY for m in ('joint', 'path')),
                direct=cells['direct']['routes'][arm]['joint'] >= 63,
                retention=all(cells[f]['routes']['original'][m] - cells[f]['routes'][arm][m] <= 6
                              for f in REGRESSION for m in ('joint', 'en', 'es', 'both')))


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
    """Regenerate panels and reduce raw logs, checking any existing summary."""
    path = dest/'summary.json'
    expected = json.loads(path.read_bytes()) if path.exists() else None
    result = _reduce(dest, _panels(), expected)
    if expected is not None and result != expected:
        raise ValueError('summary differs from replay')
    return result


def _load(path, pin):
    return torch.load(BytesIO(checked(path, pin)), map_location='cpu', weights_only=True)


def _readout(model, tok, batches, weights, seed, pins):
    details = {l: {f: {} for f in FAMILIES} for l in LANGS}
    seconds = dict.fromkeys(ROUTES, 0.)
    for arm in ('original', *ARMS):
        if arm != 'original':
            for lang in LANGS:
                name = f'{arm}-{seed}-{lang}.pt'
                model.parts['enc_'+lang].load_state_dict(_load(weights/name, pins[name]))
        before = fingerprint(model)
        for lang in LANGS:
            for family in FAMILIES:
                q, whole, split = batches[family, lang]
                for segmented in ((False,) if arm == 'original' else (False, True)):
                    route = arm + ('_split' if segmented else '')
                    items, elapsed = observe(model, tok, split if segmented else whole, q, lang, segmented)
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
    manifest = json.loads(checked(folder/'manifest.json', MANIFEST))
    tok = tokenizers.Tokenizer.from_str(checked(folder/'tokenizer.json', manifest['tokenizer']).decode())
    files = {s: f'g22-{s}-categorical.pt' for s in SEEDS}
    inputs = {'manifest.json': MANIFEST, 'tokenizer.json': manifest['tokenizer'],
              **{files[s]: WEIGHTS[s] for s in SEEDS}}
    for s in SEEDS:
        checked(folder/files[s], WEIGHTS[s])
    names = [f'{a}-{s}-{l}.pt' for a in ARMS for s in SEEDS for l in LANGS]
    pins = {name: digest((weights/name).read_bytes()) for name in names}
    data = _panels()
    metadata = dict(inputs=inputs, weights=pins, labels=manifest['labels'],
                    worlds=digest(json.dumps(data, sort_keys=True).encode()),
                    python=platform.python_version(), torch=str(torch.__version__),
                    tokenizers=tokenizers.__version__, device='cpu', threads=torch.get_num_threads())
    batches = {}
    for family, rows in data.items():
        batch = encode_rows(rows, manifest['labels'], tok)
        for l in LANGS:
            batches[family, l] = (batch['question_'+l], batch['passage_'+l],
                                  segments(tok, [r['passage'][l] for r in rows]))
    for seed in SEEDS:
        model = System('categorical', seed, manifest, None).eval().requires_grad_(False)
        model.load_state_dict(_load(folder/files[seed], WEIGHTS[seed])['payload']['model'])
        details, seconds = _readout(model, tok, batches, weights, seed, pins)
        raw = dict(seed=seed, metadata=metadata, details=details, seconds=seconds)
        (dest/f'{seed}.json').write_text(json.dumps(raw, separators=(',', ':'))+'\n')
        print('Completed', seed, flush=True)
    for directory, hashes in ((folder, inputs), (weights, pins)):
        for name, pin in hashes.items():
            checked(directory/name, pin)
    summary = _reduce(dest, data)
    (dest/'summary.json').write_text(json.dumps(summary, separators=(',', ':'))+'\n')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('folder', 'weights', 'dest'):
        parser.add_argument(arg, type=Path)
    evaluate(**vars(parser.parse_args()))
