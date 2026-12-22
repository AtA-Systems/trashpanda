"""MS5D pre-fit integrity receipt. Never call the learned system or optimizer."""
import ast
import json
from pathlib import Path
import platform
import sys

import tokenizers
import torch

from . import ms5d_eval as ev, ms5d_prepare as prep, train_ms5d as train
from .ms5c1_plan import pin
from .ms5c2_report import read, write
from .ms5d_data import require
from .run_ms5a import MANIFEST, checked
from .s18b_prepare import digest


def sources():
    """Hash runners and their transitive relative script imports from the checkout."""
    root = Path('scripts')
    pending = list(root.glob('ms5d*.py')) + [root/'train_ms5d.py']
    files = {Path('docs/experiments/cognition-ms5d.md'), Path('docs/experiments/cognition-ms5d-preflight.md'),
             *Path('tests').glob('test_*ms5d*.py')}
    while pending:
        path = pending.pop()
        if path in files:
            continue
        files.add(path)
        for node in ast.walk(ast.parse(path.read_bytes())):
            if isinstance(node, ast.ImportFrom) and node.level == 1:
                names = [node.module] if node.module else [a.name for a in node.names]
                pending.extend(root/(name+'.py') for name in names)
    return {str(p): digest(p.read_bytes()) for p in sorted(files)}


def check(folder, encoders, c3, data):
    torch.set_num_threads(1)
    manifest, _, systems, states = ev.readers(folder, encoders, c3)
    labels = manifest['labels']
    index = {x: i for i, x in enumerate(labels)}
    trainer, sealed = data/'train', data/'sealed'
    checked(trainer/'manifest.json', MANIFEST)
    require({p.name for p in trainer.iterdir()} == {'manifest.json', 'pins.json', 'train.pt'},
            'unexpected trainer payload')
    pins, practice, validation = train.inputs(trainer, len(labels), 'cpu')
    audit = read(data/'audit.json')
    local = read(sealed/'pins.json')
    require(audit['pins'] == local and local['trainer'] == pins and local['validation'] == pins['validation'],
            'trainer and local receipts differ')
    require(local['inventory'] == prep.INVENTORY_SHA and local['downstream'] == prep.d.DOWNSTREAM,
            'wrong inventory or reservation')
    checked(prep.INVENTORY, prep.INVENTORY_SHA)
    for name in ('frequencies', 'exposure', 'confirmation', 'validation'):
        require(pin(read(sealed/(name+'.json'))) == local[name], 'sealed data drift: '+name)
    splits = {s: ev.restore_panel(read(sealed/(s+'.json'))) for s in ('validation', 'confirmation')}
    for family, rows in splits['validation'].items():
        expected = prep.encode(rows, index)
        require(all(torch.equal(expected[k], validation[family][k]) for k in expected), 'wrong validation data')
    groups = {s: {r['group'] for rows in panel.values() for r in rows} for s, panel in splits.items()}
    require(all(len(g) == 320 for g in groups.values()) and not set.intersection(*groups.values()),
            'evaluation group collision')
    reserved = set.union(*groups.values())
    freq = read(sealed/'frequencies.json')
    require(all(reserved.isdisjoint(block['groups']) for block in freq.values()), 'reserved practice group')
    # Independently reconstruct the group of every practice row from categorical IDs.
    # Do not trust the ledger alone to establish the absence of evaluation people sets.
    roles = practice['fields'][..., [1, 4]].reshape(-1, 16).tolist()
    practice_groups = {prep.d.data._group(labels[i] for i in set(ids) if i) for ids in roles}
    recorded_groups = {g for stats in freq.values() for g in stats['groups']}
    require(practice_groups == recorded_groups and reserved.isdisjoint(practice_groups), 'pack group mismatch')
    missing = practice['codes'][..., 0].eq(index[prep.d.MISSING])
    require(missing.sum(1).eq(9).all().item(), 'unexpected refusal count')
    sizes = [{k: sum(p.numel() for p in v.parameters()) for k, v in sys_.parts.items()}
             for sys_ in systems.values()]
    require(all(x == sizes[0] for x in sizes) and sizes[0]['core'] == train.PARAMETERS, 'size drift')
    return dict(status='structural preflight only', audit=audit, states=states, parameters=sizes[0],
                manifest=MANIFEST, c4=ev.C4_SHA, sources=sources(), python=platform.python_version(),
                torch=str(torch.__version__), tokenizers=tokenizers.__version__,
                rows=missing.numel(), missing=int(missing.sum()), named=int((~missing).sum()))


if __name__ == '__main__':
    folder, encoders, c3, data, output = map(Path, sys.argv[1:])
    result = check(folder, encoders, c3, data)
    if output.exists():
        require(read(output) == result, 'preflight receipt mismatch')
    else:
        write(output, result)
    print(json.dumps(result['audit']['pins'], indent=2))
