"""17B training only. Stop at validation review; never score withheld names here."""
import time

import run_s16b as cohort
import torch
from trashpanda.cognition.interfaces import Slots
import s17b_data as data
from s17b_prepare import examples, digest
from s17b_train import Fit, tokens
from s17b_eval import validate

INTERVAL = 100


def banks(records, device):
    inputs = {}
    for arm in data.ARMS:
        x = data.slots(records, arm).checked(32, 256)
        inputs[arm] = Slots(x.values.to(device), x.valid.to(device))
    targets = {l: tokens(records, l).to(device) for l in data.LANGS}
    return inputs, targets


def advance(fits, bank, ids):
    inputs, targets = bank
    if ids.is_cuda:
        torch.cuda.synchronize()
    for row in ids.unbind():
        for fit in fits:
            with torch.cuda.stream(fit.stream):
                x = inputs[fit.arm]
                batch = Slots(x.values.index_select(0, row), x.valid.index_select(0, row))
                fit.update(batch, targets[fit.lang].index_select(0, row))
    if ids.is_cuda:
        torch.cuda.synchronize()
    if not torch.isfinite(torch.stack([f.total for f in fits])).all():
        raise FloatingPointError('nonfinite loss or gradient')


def window(fits, bank, ids, start):
    began = time.monotonic()
    end = start + INTERVAL
    advance(fits, bank, ids[start:end])
    training, validation = {}, {}
    for f in fits:
        if f.opt.state[next(f.model.parameters())]['step'].item() != end:
            raise ValueError('missed update')
        training[f.key] = (f.total / INTERVAL).tolist()
        f.total.zero_()
        if end % 200 == 0:
            f.model.eval()
            validation[f.key] = validate(f)
            f.model.train()
    return dict(step=end, training=training, validation=validation, elapsed=time.monotonic()-began)


def main():
    plan, hardware, pack, _ = cohort.setup('s17b', 14400)
    manifest, ids = pack['manifest'], pack['ids']
    if (manifest['schema'] != cohort.sha(data.__file__) or manifest['steps'] != data.STEPS or
            manifest['stream'] != digest(ids.tolist()) or ids.shape != (data.STEPS, 32) or
            manifest['splits'] != digest(data.splits()) or manifest['cutoffs']):
        raise ValueError('unexpected oracle stream')
    fits = [Fit(i, l, a) for i in range(3) for l in data.LANGS for a in data.ARMS]
    bank = banks(examples(), 'cuda')
    ids = ids.cuda()
    cohort.status('pilot', hardware=hardware)
    dummy = banks([('literal', 'Abcd')], 'cuda')
    zero = torch.zeros((1, 32), dtype=torch.long, device='cuda')
    state, perf = cohort.replay_pilot(fits, lambda fs: advance(fs, dummy, zero))
    cohort.run_cohort(plan, hardware, manifest, {}, {}, fits, state, perf, INTERVAL,
                      lambda step: step == 200 or step % 400 == 0,
                      lambda step, matched, cutoffs: window(fits, bank, ids, step))


if __name__ == '__main__':
    cohort.entrypoint(main)
