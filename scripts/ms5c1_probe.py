"""Fresh duplicate and conflict-scope diagnostic, separate from scored reader data."""
import argparse
import json
from pathlib import Path
import platform
from random import Random
import time

import tokenizers
import torch

from .ms5c1_plan import c, controls, pin, reserve
from .ms5c1_practice import practice
from .ms5c1_prepare import PLAN, PLAN_SHA
from .ms5c_preflight import language_system, measure
from .run_ms5a import MANIFEST, checked, fingerprint
from .s18b_prepare import LANGS, digest, encode_rows
from .s18b_schema import SEEDS
from .s18b_system import argmax, predict_fields


def disposable():
    plan = json.loads(checked(PLAN, PLAN_SHA))
    reader, swap, excluded = reserve()
    if (list(map(pin, reader)) != plan['reader'] or pin(swap) != plan['downstream']
            or pin(sorted(excluded)) != plan['exclusions']):
        raise ValueError('reservation changed')
    groups = {r['group'] for i in range(5000) for r in practice(i, excluded)}
    if len(groups) != plan['practice_groups'] or not groups.isdisjoint(excluded):
        raise ValueError('practice changed')
    used, _ = c._history()
    used.update(groups | excluded)
    forbidden = used.copy()
    rng = Random(19014)
    panels = {f: list(controls(f, rng, used)) for f in ('repeat', 'scope')}
    drawn = {r['group'] for rows in panels.values() for r in rows}
    if len(drawn) != 128 or not drawn.isdisjoint(forbidden):
        raise ValueError('diagnostic overlap')
    return panels


def scores(rows, grids, labels):
    result = measure(rows, grids, labels)
    # On scope the second member concerns another pair, not a paraphrase.
    for counts in result.values():
        counts['supported'] = counts.pop('consistent')
    if rows[0]['family'] == 'scope':
        for size in (3, 4):
            idx = [i for i, row in enumerate(rows) if len(row['facts']) == size]
            if len(idx) != 64 or any(i % 2 != j % 2 for j, i in enumerate(idx)):
                raise ValueError('scope pairing changed')
            # Use the same multiset/query rule on each half, without padding.
            from .run_ms5b1 import metrics
            flags = [metrics(dict(grid=grids[i], overflow=False, text=dict.fromkeys(LANGS)),
                             rows[i], labels) for i in idx]
            result[f'scope{size}'] = {k: sum(a[k] and b[k] for a, b in zip(flags[::2], flags[1::2]))
                                       for k in ('joint', 'lookup')}
    return result


@torch.inference_mode()
def run(folder, weights, dest):
    start = time.monotonic()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    manifest = json.loads(checked(folder/'manifest.json', MANIFEST))
    tok = tokenizers.Tokenizer.from_str(checked(folder/'tokenizer.json', manifest['tokenizer']).decode())
    panels = disposable()
    labels = manifest['labels']
    batches = {f: encode_rows(rows, labels, tok) for f, rows in panels.items()}
    dest.mkdir(exist_ok=False)
    results, hashes = {}, {}
    for s in SEEDS:
        model = language_system(folder, weights, s, manifest)
        before = fingerprint(model)
        for lang in LANGS:
            key = f'{s}-{lang}'
            grids, results[key] = {}, {}
            for family, data in batches.items():
                ids = argmax(predict_fields(model.parts['enc_'+lang], data['passage_'+lang], data['question_'+lang]))
                grids[family] = model.codec.unpack_events(model.codec.events(ids)).tolist()
                results[key][family] = scores(panels[family], grids[family], labels)
            blob = json.dumps(grids).encode()
            hashes[key] = digest(blob)
            (dest/f'{key}.json').write_bytes(blob)
        if before != fingerprint(model):
            raise ValueError('partner mutation')
    result = dict(plan=PLAN_SHA, panel=pin(panels), torch=str(torch.__version__), python=platform.python_version(),
                  threads=torch.get_num_threads(), seconds=time.monotonic()-start, grids=hashes, results=results)
    (dest/'summary.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('folder', 'weights', 'dest'):
        parser.add_argument(arg, type=Path)
    run(**vars(parser.parse_args()))
