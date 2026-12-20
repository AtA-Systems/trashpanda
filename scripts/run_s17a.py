"""Exploratory synthetic 17A, fixed exposure and matched training work snapshots."""
import time
import run_s16b as cohort
import torch
import s17a_data as data
import s17a_text as text
from s17a_train import Fit, MODULES
from s16_core import make_core, run_core
from s16b_eval import _predict
from s16c_text import render
from trashpanda.cognition.tasks import ANSWERS

INTERVAL = 100
CONDITIONS = ('familiar', 'question', 'full')


def tensors(obj, device):
    if isinstance(obj, dict):
        return {k: tensors(v, device) for k, v in obj.items()}
    return obj.to(device=device, dtype=torch.long) if isinstance(obj, torch.Tensor) else obj


def advance(fits, anchors, train, start, end):
    gpu = train['fields'].is_cuda
    if gpu:
        torch.cuda.synchronize()
    for i in range(start, end):
        targets = {p: a.project(train['fields'][i]) for p,a in anchors.items()}
        for f in fits:
            with torch.cuda.stream(f.stream):
                if f.lang == 'control':
                    target = train['targets'][i]
                else:
                    target = targets[f.parent]
                    if gpu:
                        f.stream.wait_stream(torch.cuda.default_stream())
                        target.values.record_stream(f.stream)
                        target.valid.record_stream(f.stream)
                f.update(train[f.arm][f.lang][i], target)
    if gpu:
        torch.cuda.synchronize()
    if not torch.isfinite(torch.stack([f.total for f in fits])).all():
        raise FloatingPointError('17A loss or gradient')


def paired(flags):
    return sum(a and b for a,b in zip(flags[::2], flags[1::2], strict=True))


@torch.no_grad()
def validate(fit, anchor, core, panel):
    """Distinct diagnostic readouts; full decoded Bridge comparison is CPU-only."""
    gold = panel['gold']
    result = {}
    for c in CONDITIONS:
        x = panel[c][fit.lang]
        if fit.lang == 'control':
            hits = {l: [] for l in data.LANGS}
            for batch in x.split(128):
                outputs = fit.model.decode(batch)
                for l, seq in outputs.items():
                    offset = len(hits[l]) % len(gold)
                    hits[l].extend(not row.exhausted and row.text == render(l, 'N', gold[(offset+j)%len(gold)])
                                   for j,row in enumerate(seq))
            result[c] = dict(pairs=len(gold)*2, decoded=sum(paired(v) for v in hits.values()))
        else:
            slots, metrics = _predict(fit.model, x, anchor.inputs(panel['fields']))
            logits = anchor.classify(run_core(core, slots)[0])
            if not torch.isfinite(logits).all():
                raise FloatingPointError('17A anchor logits')
            flags = [ANSWERS[i] == t for i,t in zip(logits.argmax(-1).tolist(), gold, strict=True)]
            result[c] = dict(pairs=len(gold)//2, anchor=paired(flags), **metrics)
    return result


def window(fits, anchors, cores, train, panel, start, matched, cutoffs):
    began = time.monotonic()
    end = start + INTERVAL
    stops = {n for arms in cutoffs.values() for n in arms.values() if start < n < end}
    cursor = start
    for stop in sorted(stops | {end}):
        advance(fits, anchors, train, cursor, stop)
        for f in fits:
            if cutoffs[f.lang][f.arm] == stop:
                matched[f.key] = cohort.on_cpu(f.model)
        cursor = stop
    training, validation = {}, {}
    for f in fits:
        if f.opt.state[next(f.model.parameters())]['step'].item() != end:
            raise ValueError('missed 17A update')
        training[f.key] = (f.total / INTERVAL).tolist()
        f.total.zero_()
        if end % 500 == 0:
            f.model.eval()
            validation[f.key] = validate(f, anchors[f.parent], cores[f.parent], panel)
            f.model.train()
    return dict(step=end, training=training, validation=validation, elapsed=time.monotonic()-began)


def main():
    plan, hardware, pack, parents = cohort.setup('s17a', 14400)
    manifest = pack['manifest']
    if (not manifest['synthetic'] or manifest['steps'] != data.STEPS or
            manifest['renderer'] != cohort.sha(text.__file__) or manifest['generator'] != cohort.sha(data.__file__)):
        raise ValueError('wrong 17A pack')
    train = tensors(pack['train'], 'cuda')
    panel = tensors(pack['validation'], 'cuda')
    anchors, cores = {}, {}
    for p in cohort.PARENTS:
        anchor = cohort.BankedAnchor(cohort.resolve('latent-core-research'))
        anchor.load_state_dict(parents[p]['anchor'])
        anchors[p] = anchor.requires_grad_(False).eval().cuda()
        core = make_core(256, 0, 'cuda')[0]
        core.load_state_dict(parents[p]['core'])
        cores[p] = core.requires_grad_(False).eval()
    fits = [Fit(i, m, arm) for i in range(3) for m in MODULES for arm in data.ARMS]
    cohort.status('pilot', hardware=hardware)
    dummy = {a: {l: torch.ones_like(x[:1]) for l,x in train[a].items()} for a in data.ARMS}
    dummy['fields'] = torch.ones_like(train['fields'][:1])
    dummy['fields'][:, :, 16:] = 0
    dummy['targets'] = torch.ones_like(train['targets'][:1])
    state, perf = cohort.replay_pilot(fits, lambda fs: advance(fs, anchors, dummy, 0, 1))
    cohort.run_cohort(plan, hardware, manifest, parents, anchors, fits, state, perf, INTERVAL,
                      lambda step: step % 500 == 0,
                      lambda step, matched, cutoffs: window(fits, anchors, cores, train, panel,
                                                            step, matched, cutoffs))


if __name__ == '__main__':
    cohort.entrypoint(main)
