"""CPU readout for 16A's early close. Caller verifies file hashes and checkpoint envelopes."""
import json
import time

import torch

import s16_data as data
import s16_eval as scoring
from s16_core import make_core
from s16_train import FLOPS, MATCH, PARENTS


def evaluate_paused(parents, fetch, plan, output):
    """Read verified payloads one fit at a time. Never train or use test results for decisions."""
    start = time.monotonic()
    step = 3000
    meta = fetch('meta')
    context = meta['context']
    history = fetch('history')
    if (meta['last']['step'] != step or history[-1]['step'] != step or
            context['match'] != MATCH or context['flops'] != FLOPS or context['data_seed'] != data.SEED):
        raise ValueError('checkpoint context mismatch')
    validation, test, _ = data.panels()
    if data.digest(data.encode(pair for pairs in validation.values() for pair in pairs)) != context['validation_hash']:
        raise ValueError('panel mismatch')
    report = dict(step=step, plan=plan, status='early_close', history=history, last=meta['last'],
                  training=context, device='cpu', torch=torch.__version__, threads=torch.get_num_threads(),
                  test_hash=data.digest(data.encode(pair for pairs in test.values() for pair in pairs)),
                  matched_steps={w: n for w, n in MATCH.items() if n <= step}, evaluation={})
    output.mkdir(exist_ok=False)
    for p in PARENTS:
        anchor, parts = scoring.prepare(parents[p], 'cpu')
        cached = scoring.cache(anchor, parts, test, 'cpu')
        for width in FLOPS:
            key = f'{p}-{width}'
            state = fetch(key)
            if (state['key'], state['seed'], state['micro']) != (key, context['seeds'][key], context['micro']):
                raise ValueError('fit identity mismatch')
            entries = {'terminal': state['core']}
            if MATCH[width] <= step:
                entries['matched'] = fetch(key + '-match') if width >= 512 else state['matched']
            if width == 256:
                entries['installed'] = parents[p]['core']
            del state
            core = make_core(width, 0, 'cpu')[0].requires_grad_(False).eval()
            for tag, weights in entries.items():
                name = f'{key}-{tag}'
                core.load_state_dict(weights)
                scores = report['evaluation'][name] = scoring.evaluate(core, cached, parts)
                with (output / f'{name}.json').open('x') as f:
                    json.dump(scores, f)
                print(name, 'saved', round(time.monotonic() - start, 1), 's', flush=True)
            del weights, entries, core
        del cached
    report['seconds'] = time.monotonic() - start
    return report
