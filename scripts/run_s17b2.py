"""Matched length-exposure contrast. Only typed 17B slots and decoder weights learned anew."""
import argparse
from pathlib import Path
import time

import run_s16b as cohort
import torch
import s17b2_data as data
from s17b2_eval import validate
from s17b_data import slots
from s17b_train import Fit, tokens, counted_flops, make_decoder
from s16b_prepare import digest
from trashpanda.cognition.interfaces import Slots


def records(arm):
    return [('literal', n) for n in data.splits()[arm]] + list(data.KNOWN)


def prepare():
    schedules = []
    for arm in data.ARMS:
        index = {item:i for i,item in enumerate(records(arm))}
        schedules.append([[index[x] for x in data.batch(i, arm)] for i in range(data.STEPS)])
    if schedules[0] != schedules[1]:
        raise ValueError('unaligned batch schedule')
    batch = data.batch(0, 'short')
    cost = counted_flops(make_decoder(0, 'cpu'), slots(batch, 'typed'), tokens(batch, 'en'))
    return dict(ids=torch.tensor(schedules[0]), manifest=dict(
        seed=data.SEED, steps=data.STEPS, cutoffs={}, schema=cohort.sha(data.__file__),
        splits=digest(data.splits()), stream=digest(schedules[0]), flops_per_update=cost))


def make_fit(start, lang, arm, device):
    if arm not in data.ARMS:
        raise ValueError(arm)
    # Same 17B initialization seeds in both arms; no checkpoint warm starts.
    fit = Fit(start, lang, 'typed', device)
    fit.key, fit.width = f'{start}-{lang}-{arm}', arm
    return fit


def bank(rows, device):
    return slots(rows, 'typed').checked(32, 256).to(device), {l:tokens(rows,l).to(device) for l in data.LANGS}


def advance(fits, banks, ids):
    if ids.is_cuda:
        torch.cuda.synchronize()
    for row in ids.unbind():
        for f in fits:
            with torch.cuda.stream(f.stream):
                x, targets = banks[f.width]
                f.update(Slots(x.values.index_select(0, row), x.valid.index_select(0, row)),
                         targets[f.lang].index_select(0, row))
    if ids.is_cuda:
        torch.cuda.synchronize()
    if not torch.isfinite(torch.stack([f.total for f in fits])).all():
        raise FloatingPointError('nonfinite training statistic')


def window(fits, banks, ids, start):
    began = time.monotonic()
    end = start + 100
    advance(fits, banks, ids[start:end])
    training, validation = {}, {}
    for f in fits:
        if f.opt.state[next(f.model.parameters())]['step'].item() != end:
            raise ValueError('missed update')
        training[f.key] = (f.total / 100).tolist()
        f.total.zero_()
        if end % 200 == 0:
            validation[f.key] = validate(f)
    return dict(step=end, training=training, validation=validation, elapsed=time.monotonic()-began)


def main():
    plan, hardware, pack, _ = cohort.setup('s17b2', 3600)
    m, ids = pack['manifest'], pack['ids']
    if (m['steps'] != data.STEPS or m['schema'] != cohort.sha(data.__file__) or
            m['splits'] != digest(data.splits()) or m['stream'] != digest(ids.tolist()) or
            ids.shape != (data.STEPS, 32) or m['cutoffs']):
        raise ValueError('wrong 17B2 stream')
    fits = [make_fit(i, l, a, 'cuda') for i in range(3) for l in data.LANGS for a in data.ARMS]
    banks = {a:bank(records(a), 'cuda') for a in data.ARMS}
    ids = ids.cuda()
    cohort.status('pilot', hardware=hardware)
    dummy = dict.fromkeys(data.ARMS, bank([('literal', 'Abcd')], 'cuda'))
    zero = torch.zeros((1, 32), dtype=torch.long, device='cuda')
    state, perf = cohort.replay_pilot(fits, lambda fs: advance(fs, dummy, zero))
    cohort.run_cohort(plan, hardware, m, {}, {}, fits, state, perf, 100,
                      lambda step: step == 200 or step % 400 == 0,
                      lambda step, matched, cutoffs: window(fits, banks, ids, step))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare', type=Path)
    dest = parser.parse_args().prepare
    if dest:
        dest.mkdir(parents=True, exist_ok=True)
        prepared = prepare()
        for name, obj in [('stream', prepared), ('empty', {})]:
            with (dest/f'{name}.pt').open('xb') as f:
                torch.save(obj, f)
        print(prepared['manifest'])
    else:
        cohort.entrypoint(main)
