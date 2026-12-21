"""Frozen 18B GPU training only. No panel inference. PYTHONPATH=.:src:scripts."""
import copy
import io
import json
import os
from pathlib import Path
import time

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from scripts.run_s18b import dummy
from scripts.s18b_folds import Fitter, calibrate
from scripts.s18b_prepare import digest
from scripts.s18b_system import (ARMS, MODULAR, SEEDS, System, calibrated_events,
                                 count, sequence_loss)

STEPS, PREFIX, FOLD_STEPS = 5000, 2500, 1850
COST = dict(reader=7456184320, text=17856875520, fit=6905585664, predict=2301861888)
CAL_COST = 3 * FOLD_STEPS * COST['fit'] + PREFIX * COST['predict']
MATCHES = [(STEPS * COST['reader'] + extra) // COST['text'] for extra in (0, CAL_COST)]
PRIMARY = ('categorical', 'hybrid')


def prefix(pack, batches=PREFIX):
    groups = pack['groups'][:16*batches]
    if len(groups) != 16*batches:
        raise ValueError('short calibration prefix')
    m = dict(pack['manifest'], steps=batches, groups_digest=digest(json.dumps(groups).encode()))
    return dict(pack, manifest=m, groups=groups,
                train={k: v[:batches] for k,v in pack['train'].items()})


class Trial:
    def __init__(self, pack, seed, arm, device):
        self.arm = arm
        self.model = System(arm, seed, pack['manifest'], pack['vectors']).to(device)
        self.modules = dict(self.model.parts.items())
        if arm in PRIMARY:
            self.modules['clean'] = copy.deepcopy(self.modules['core'])
        self.opt = torch.optim.AdamW([p for net in self.modules.values() for p in net.parameters()],
                                     lr=.0006, foreach=False)
        self.total = torch.zeros(len(self.modules), device=device)
        self.matched = {}

    def step(self, batch, i, events):
        self.opt.zero_grad(set_to_none=True)
        losses = self.model.losses(batch, i, events=events if self.arm in MODULAR else None)
        if 'clean' in self.modules:
            clean = self.model.codec.events(batch['fields'])
            losses['clean'] = sequence_loss(self.modules['clean'](clean), batch['codes'])
        values = torch.stack([losses[k] for k in self.modules])
        values.sum().backward()
        for net in self.modules.values():
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True, foreach=False)
        self.opt.step()
        self.total += values.detach()
        if self.arm == 'text' and i+1 in MATCHES:
            self.matched[str(i+1)] = weights(self.model)

    def flush(self, end, n):
        if not torch.isfinite(self.total).all() or any(
                self.opt.state[p]['step'].item() != end for group in self.opt.param_groups
                for p in group['params']):
            raise ValueError('nonfinite or missing optimizer step')
        result = dict(zip(self.modules, (self.total/n).tolist(), strict=True))
        self.total.zero_()
        return result

    def state(self, terminal=False):
        return dict(model=self.model.state_dict(), matched=self.matched,
                    clean=self.modules['clean'].state_dict() if 'clean' in self.modules else None,
                    optim=None if terminal else self.opt.state_dict())

    def restore(self, saved, step):
        self.model.load_state_dict(saved['model'])
        if 'clean' in self.modules:
            self.modules['clean'].load_state_dict(saved['clean'])
        self.opt.load_state_dict(saved['optim'])
        self.matched = saved['matched']
        expected = {str(k) for k in MATCHES if k <= step and self.arm == 'text'}
        if set(self.matched) != expected:
            raise ValueError('matched snapshot cursor')
        self.flush(step, 1)


def weights(net):
    return {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}


def rehearse(pack, device, repeats=6):
    """Only random shapes; replay an optimizer checkpoint on every arm."""
    def sync():
        if device == 'cuda':
            torch.cuda.synchronize()
    data = dummy(pack['manifest'])
    mock = dict(pack, train={k:v[None] for k,v in data.items()})
    batch = {k:v.to(device) for k,v in data.items()}
    times = {}
    for arm in ARMS:
        trial = Trial(mock, SEEDS[0], arm, device)
        trial.step(batch, 0, batch['fields'])
        trial.flush(1, 1)
        file = io.BytesIO()
        torch.save(trial.state(), file)
        file.seek(0)
        state = torch.load(file, weights_only=True, map_location='cpu')
        trial.step(batch, 1, batch['fields'])
        expected = {k:weights(v) for k,v in trial.modules.items()}
        trial = Trial(mock, SEEDS[0], arm, device)
        trial.restore(state, 1)
        trial.step(batch, 1, batch['fields'])
        for k,v in trial.modules.items():
            for name,t in v.state_dict().items():
                if not torch.equal(t.cpu(), expected[k][name]):
                    raise ValueError(f'{arm} replay mismatch')
        sync()
        start = time.monotonic()
        for i in range(repeats):
            trial.step(batch, i+2, batch['fields'])
        sync()
        times[arm] = (time.monotonic()-start)/repeats
    fitter = Fitter(mock, SEEDS[0], True, device)
    idx = torch.arange(16)
    fitter.step(idx)
    sync()
    start = time.monotonic()
    for _ in range(repeats):
        fitter.step(idx)
    sync()
    times['fold'] = (time.monotonic()-start)/repeats
    output = {l:torch.zeros_like(data['fields']) for l in ('en','es')}
    start = time.monotonic()
    for _ in range(repeats):
        fitter.predict(idx, output, lambda: None)
    sync()
    times['predict'] = (time.monotonic()-start)/repeats
    estimate = len(SEEDS)*(sum(times[a] for a in ARMS)*STEPS +
                           2*(3*FOLD_STEPS*times['fold'] + PREFIX*times['predict']))
    return state, dict(seconds_per_batch=times, projected_seconds=estimate)


def restore(cohort, plan, prior, pack, hardware):
    gen = prior['generation']
    if prior['kind'] != 'training' or gen >= plan['base_generation']:
        raise ValueError('nonresumable checkpoint')
    result = {}
    for name, sha in prior['files'].items():
        if not name.startswith(f'g{gen}-') or cohort.sha(name) != sha:
            raise ValueError('checkpoint digest')
        item = torch.load(name, weights_only=True, map_location='cpu')
        if cohort.study(item['plan']) != cohort.study(plan) or item['step'] != prior['step']:
            raise ValueError('checkpoint identity')
        result[Path(name).stem.split('-',1)[1]] = item['payload']
    meta = result.pop('meta')
    if meta['hardware'] != hardware or meta['manifest'] != pack['manifest']:
        raise ValueError('checkpoint context')
    return meta, result


def main():
    import run_s16b as cohort
    plan, hardware, pack, parents = cohort.setup('s18b', 21600)
    m = pack['manifest']
    if parents or m.get('stream') != 'grounded-v2' or m['steps'] != STEPS or m['seeds'] != list(SEEDS):
        raise ValueError('wrong study inputs')
    saves = cohort.Saves(plan)
    cohort.status('pilot', hardware=hardware)
    if Path('resume.json').exists():
        meta, states = restore(cohort, plan, json.loads(Path('resume.json').read_bytes()), pack, hardware)
    else:
        state, pilot = rehearse(pack, 'cuda')
        saves.save(0, [('pilot',state)])
        del state
        pilot['required_seconds'] = 1.35*pilot['projected_seconds'] + 3000
        cohort.status('pilot', perf=pilot)
        if time.time()+pilot['required_seconds'] >= plan['deadline_epoch']:
            raise TimeoutError('mandatory arms exceed cap')
        meta = dict(manifest=m, hardware=hardware, pilot=pilot, history=[], calibration=[],
                    cursor=0, matches=MATCHES, counted_flops=COST, parameters={})
        states = {}
    train = {k:v.to('cuda',dtype=torch.long) for k,v in pack['train'].items()}
    small = prefix(pack)
    def progress(**kw):
        if time.time()+1000 >= plan['deadline_epoch']:
            raise TimeoutError('release margin')
        cohort.status('training', step=meta['cursor'], **kw)

    def save(active):
        def items():
            yield 'meta', meta
            yield from states.items()
            for name, trial in active.items():
                yield name, trial.state()
        saves.save(meta['cursor'], items(), kind='training')
        progress(durable=saves.generation)

    for index,seed in enumerate(SEEDS):
        start = meta['cursor'] - index*STEPS
        if start >= STEPS:
            continue
        if start < 0 or start % 1000:
            raise ValueError('unrecognized start')
        channels = {}
        for kind in ('standard','ablation'):
            key = f'{seed}-{kind}'
            if key not in states:
                progress(seed=seed, phase=kind)
                noise = calibrate(small, seed, kind=='ablation', 'cuda', FOLD_STEPS,
                                  lambda: progress(seed=seed, phase=kind))
                meta['calibration'].append(noise['audit'])
                states[key] = noise
                save({})
            fields = pack['train']['fields'].flatten(0,1).long()
            draws = calibrated_events(fields, states[key], seed+18042)
            channels[kind] = draws.view_as(train['fields']).cuda()
        active = {}
        for arm in ARMS:
            key = f'{seed}-{arm}'
            trial = Trial(pack, seed, arm, 'cuda')
            meta['parameters'][key] = count(trial.model)
            if start:
                trial.restore(states.pop(key), start)
            active[key] = trial
        for first in range(start, STEPS, 100):
            began = time.monotonic()
            for i in range(first,first+100):
                b = {k:v[i] for k,v in train.items()}
                for trial in active.values():
                    kind = 'ablation' if trial.arm == 'no_sense' else 'standard'
                    trial.step(b, i, channels[kind][i])
            end = first+100
            losses = {k:v.flush(end,100) for k,v in active.items()}
            meta['cursor'] = index*STEPS + end
            window = dict(seed=seed, step=end, losses=losses, seconds=time.monotonic()-began)
            meta['history'].append(window)
            progress(window=window)
            if end == STEPS:
                for key,v in active.items():
                    v.model.cpu()
                    if 'clean' in v.modules:
                        v.modules['clean'].cpu()
                    states[key] = v.state(terminal=True)
                active.clear()
            if end % 1000 == 0:
                save(active)
    report = dict(meta, status='review', step=meta['cursor'], target=STEPS*len(SEEDS),
                  allocated=torch.cuda.max_memory_allocated(), plan=plan, checkpoints=saves.log)
    cohort.dump('result.json', report)
    cohort.status('done', digest=cohort.sha('result.json'), size=Path('result.json').stat().st_size)


if __name__ == '__main__':
    import run_s16b
    with sdpa_kernel(SDPBackend.MATH):
        run_s16b.entrypoint(main)
