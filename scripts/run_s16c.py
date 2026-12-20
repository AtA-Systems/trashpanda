"""Train the 16C decoder cohort; no held-out decoder calls in this worker."""
from pathlib import Path
import time

import run_s16b as cohort
import torch

from trashpanda.cognition.interfaces import Slots
from trashpanda.cognition.tasks import ANSWERS
import s16c_eval as scoring
import s16c_text as text
from s16b_prepare import digest
from s16c_prepare import STEPS
from s16c_train import Fit, LANGS, PARENTS, WIDTHS

# Checkpointing at 250 and validation at 100 meet on a 50-step grid.
INTERVAL = 50


def advance(fits, clean, train, start, end):
    gpu = train['ids'].is_cuda
    if gpu:
        torch.cuda.synchronize()
    for i in range(start, end):
        ids = train['ids'][i]
        for fit in fits:
            with torch.cuda.stream(fit.stream):
                bank = clean[fit.parent]
                answer = Slots(bank.values.index_select(0, ids), bank.valid.index_select(0, ids))
                fit.update(answer, train[fit.lang][i])
    if gpu:
        torch.cuda.synchronize()
    if not torch.isfinite(torch.stack([f.total for f in fits])).all():
        raise FloatingPointError('nonfinite decoder loss or gradient')


def window(fits, clean, train, anchors, panels, start, matched, cutoffs):
    began = time.monotonic()
    end = start + INTERVAL
    stops = {n for sizes in cutoffs.values() for n in sizes.values() if start < n < end}
    cursor = start
    for stop in sorted(stops | {end}):
        advance(fits, clean, train, cursor, stop)
        for f in fits:
            if cutoffs[f.lang][f.width] == stop:
                matched[f.key] = cohort.on_cpu(f.model)
        cursor = stop
    training, validation = {}, {}
    for f in fits:
        if f.opt.state[next(f.model.parameters())]['step'].item() != end:
            raise ValueError('missed decoder update')
        training[f.key] = (f.total / INTERVAL).tolist()
        f.total.zero_()
        if end % 100 == 0:
            f.model.eval()
            scores = validation[f.key] = scoring.validate(f.model, f.lang, panels[f.parent])
            scores['reconstruction'] = scoring.reconstruction(f.model, f.lang, anchors[f.parent])
            f.model.train()
    return dict(step=end, training=training, validation=validation, elapsed=time.monotonic()-began)


def main():
    plan, hardware, pack, parents = cohort.setup('s16c', 3600)
    manifest = pack['manifest']
    val, test, _ = text.panels()
    if (manifest['steps'] != STEPS or manifest['splits'] != digest([val, test]) or
            manifest['tokenizers'] != {l: text.tokenizer(l).identity for l in LANGS} or
            manifest['renderer'] != cohort.sha(Path(text.__file__))):
        raise ValueError('wrong 16C stream')
    del test
    train = {k: x.cuda() for k, x in pack['train'].items()}
    if not torch.equal(torch.arange(len(text.SYMBOLS)), torch.tensor([ANSWERS.index(s) for s in text.SYMBOLS])):
        raise ValueError('anchor symbol order changed')
    if train['ids'].min() < 0 or train['ids'].max() >= len(text.SYMBOLS):
        raise ValueError('unknown anchor symbol')
    cohort.status('pilot', hardware=hardware)
    anchors, clean, panels = {}, {}, {}
    for p in PARENTS:
        anchor = cohort.BankedAnchor(cohort.resolve('latent-core-research'))
        anchor.load_state_dict(parents[p]['anchor'])
        anchors[p] = anchor.eval().requires_grad_(False).cuda()
        clean[p] = anchor.answers(torch.arange(len(text.SYMBOLS))).checked(32, 256, device=train['ids'].device)
        panels[p] = scoring.cache(parents[p], val, 'cuda')
    fits = [Fit(p, l, w) for p in PARENTS for l in LANGS for w in WIDTHS]
    dummy = {k: torch.ones_like(v[:1]) for k, v in train.items()}
    state, perf = cohort.replay_pilot(fits, lambda group: advance(group, clean, dummy, 0, 1))
    cohort.run_cohort(plan, hardware, manifest, parents, anchors, fits, state, perf, INTERVAL,
                      lambda step: step % 250 == 0,
                      lambda step, matched, cutoffs: window(fits, clean, train, anchors, panels,
                                                            step, matched, cutoffs))


if __name__ == '__main__':
    cohort.entrypoint(main)
