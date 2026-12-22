"""Lock MS5C.1 core choices before confirmation; rederive the published decisions."""
import argparse
import json
import math
from pathlib import Path
import re
import shutil

import torch

from .ms5c1_monitor import monitor
from .ms5c1_plan import pin
from .ms5c1_prepare import PLAN, PLAN_SHA
from .ms5c1_reduce import COMPARISONS, REGRESSION, replay, verify as verify_confirmation
from .run_ms5a import MANIFEST, checked, fingerprint
from .s18b_schema import SEEDS
from .s18b_system import System

UNITS = {**dict.fromkeys(COMPARISONS, 64), **dict.fromkeys(REGRESSION, 128)}


def selection(fit):
    plan = json.loads(checked(PLAN, PLAN_SHA))
    pins = fit['panels']
    if (pins['stream'] != plan['stream'] or [pins['validation'], pins['confirmation']] != plan['reader']
            or set(fit['traces']) != set(map(str, SEEDS)) or fit['hardware'] != 'Tesla T4'
            or not 0 < fit['seconds'] <= 2400):
        raise ValueError('unexpected fit inputs or budget')
    selected, weights = {}, {}
    for key, trace in fit['traces'].items():
        summary = selected[key] = monitor(trace, UNITS)
        for row in trace:
            if (not re.fullmatch('[0-9a-f]{64}', row['sha256']) or len(row['cumulative']) != 2
                    or not all(math.isfinite(x) and x >= 0 for x in row['cumulative'])):
                raise ValueError('bad checkpoint metadata')
        for route, step in [('early', 5000), ('final', 50000), ('selected', summary['selected'])]:
            weights[f'{route}-{key}.pt'] = dict(step=step, sha256=trace[step//1000-1]['sha256'])
    return dict(summary=selected, weights=weights, pins={k: v['sha256'] for k,v in weights.items()})


def lock(train, raw, cores):
    torch.set_num_threads(1)
    manifest = json.loads(checked(train/'manifest.json', MANIFEST))
    fit = json.loads((raw/'fit.json').read_bytes())
    if fit['panels'] != json.loads((train/'pins.json').read_bytes()):
        raise ValueError('wrong training inputs')
    chosen = selection(fit)
    files = set()
    for seed in SEEDS:
        core = System('categorical', seed, manifest, None).parts['core']
        if pin(fingerprint(core)) != fit['initial'][str(seed)]:
            raise ValueError('initialization mismatch')
        for row in fit['traces'][str(seed)]:
            path = raw/f"{seed}-{row['step']}.pt"
            files.add(path)
            checked(path, row['sha256'])
            state = torch.load(path, map_location='cpu', weights_only=True)
            core.load_state_dict(state, strict=True)
            if any(t.dtype != torch.float32 or not torch.isfinite(t).all() for t in state.values()):
                raise ValueError('corrupt weights')
    if files != set(raw.glob('*.pt')):
        raise ValueError('unexpected checkpoint inventory')
    cores.mkdir(exist_ok=False)
    for name, record in chosen['weights'].items():
        seed = Path(name).stem.split('-')[1]
        shutil.copyfile(raw/f"{seed}-{record['step']}.pt", cores/name)
        checked(cores/name, record['sha256'])
    (cores/'selection.json').write_text(json.dumps(chosen, sort_keys=True)+'\n')
    (cores/'pins.json').write_text(json.dumps(chosen['pins'], sort_keys=True)+'\n')
    print('150 verified checkpoints; selections:', {k:v['selected'] for k,v in chosen['summary'].items()})


def verify(data):
    chosen = selection(data['fit'])
    if chosen != data['locked'] or chosen['pins'] != data['evaluation']['receipt']['weights']:
        raise ValueError('confirmation did not use locked weights')
    verify_confirmation(data['evaluation'])
    return data['evaluation']['pass']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for action, names in [('lock', ('train', 'raw', 'cores')), ('build', ('folder','study','report')),
                          ('verify', ('report',))]:
        p = sub.add_parser(action)
        for name in names:
            p.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.action == 'lock':
        lock(args.train, args.raw, args.cores)
    else:
        if args.action == 'build':
            data = dict(fit=json.loads((args.study/'raw/fit.json').read_bytes()),
                        locked=json.loads((args.study/'cores/selection.json').read_bytes()),
                        evaluation=replay(args.folder, args.study/'out'))
            verify(data)
            with args.report.open('x') as f:
                json.dump(data, f, sort_keys=True, separators=(',', ':'), allow_nan=False)
                f.write('\n')
        print('selected pass:', verify(json.loads(args.report.read_bytes())))
