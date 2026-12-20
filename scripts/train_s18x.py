"""Synthetic-only 18B2 training worker. No evaluation, allocation or resume."""
import copy
import io
import os
from pathlib import Path
import time

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from scripts.s18b2_model import Encoder, loss

STEPS = 5000
SEEDS = (18001, 18002, 18003)
LANGS = ('en', 'es')
CELLS = ('A1', 'A2', 'B1', 'B2')
NAMES = ('tokens', 'unit_ids', 'starts', 'links', 'fields')


def validate(train):
    if set(train) != {lang + n for lang in LANGS for n in '12'}:
        raise ValueError('wrong training streams')
    shapes = {}
    for side, events in [('p', 7), ('q', 1)]:
        length = train['en1'][side + '_tokens'].size(-1)
        if not 1 <= length <= 160:
            raise ValueError('invalid padded length')
        for name, dims in zip(NAMES, [(length,), (length, 8), (length,), (events, 8), (events, 8)], strict=True):
            shapes[f'{side}_{name}'] = (STEPS, 16, *dims)
    for stream in train.values():
        if set(stream) != set(shapes) or any(stream[k].shape != shape or stream[k].dtype != torch.int16
                                             for k, shape in shapes.items()):
            raise ValueError('wrong training shapes or dtype')


def cast(stream, device):
    return {k: t.to(device, dtype=torch.float32 if k.endswith('_starts') else torch.long)
            for k, t in stream.items()}


def dummy(train, device):
    # Read shapes only. All labels point to ordinary content, never padding.
    data = {k: torch.full(t.shape[1:], 0 if k.endswith('_links') else 1 if k.endswith('_starts') else 5,
                          dtype=torch.int16) for k, t in train['en1'].items()}
    return cast(data, device)


def objective(model, batch):
    def side(prefix, query):
        tokens, *labels = (batch[prefix + name] for name in NAMES)
        return loss(model(tokens, query), tokens, *labels, query)
    return (side('p_', False) + side('q_', True)) * .5


def measure_flops(train):
    """Fixed padded work per paired forward/backward, including auxiliary heads."""
    batch = dummy(train, 'cpu')
    counts = {}
    with sdpa_kernel(SDPBackend.MATH):
        for arm in 'AB':
            model = Encoder(arm == 'B', SEEDS[0])
            with FlopCounterMode(display=False) as counter:
                objective(model, batch).backward()
            counts[arm] = counter.get_total_flops()
    return counts


def cutoffs(counts):
    work = STEPS * min(counts.values())
    return {arm: work // count for arm, count in counts.items()}


def weights(model):
    return {k: v.detach().to('cpu', copy=True) for k, v in model.state_dict().items()}


class Trial:
    def __init__(self, seed, lang, cell, device, cutoff=None):
        self.stream = lang + cell[1]
        self.model = Encoder(cell[0] == 'B', seed + (100 if lang == 'es' else 0)).to(device)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=.0006, foreach=False)
        self.total = torch.zeros((), device=device)
        self.cutoff = cutoff
        self.matched = None

    def step(self, batch, step):
        self.opt.zero_grad(set_to_none=True)
        value = objective(self.model, batch)
        value.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1., error_if_nonfinite=True, foreach=False)
        self.opt.step()
        self.total += value.detach()
        if step == self.cutoff:
            self.matched = weights(self.model)

    def flush(self, step, n):
        if not torch.isfinite(self.total) or any(self.opt.state[p]['step'].item() != step
                                                for p in self.model.parameters()):
            raise ValueError('nonfinite loss or missed optimizer update')
        result = self.total.item() / n
        self.total.zero_()
        return result

    def state(self):
        return dict(model=self.model.state_dict(), matched=self.matched, optim=self.opt.state_dict())


def rehearse(train, device, repeats=10):
    batch = dummy(train, device)
    times, states = {}, {}
    for arm in 'AB':
        trial = Trial(SEEDS[0], 'en', arm + '1', device)
        trial.step(batch, 1)
        trial.flush(1, 1)
        file = io.BytesIO()
        torch.save(trial.state(), file)
        file.seek(0)
        state = states[arm] = torch.load(file, weights_only=True, map_location='cpu')
        trial.step(batch, 2)
        expected = weights(trial.model)
        trial = Trial(SEEDS[0], 'en', arm + '1', device)
        trial.model.load_state_dict(state['model'])
        trial.opt.load_state_dict(copy.deepcopy(state['optim']))
        trial.step(batch, 2)
        trial.flush(2, 1)
        if any(not torch.equal(t.cpu(), expected[k]) for k, t in trial.model.state_dict().items()):
            raise ValueError(f'{arm} replay mismatch')
        start = time.monotonic()
        for i in range(repeats):
            trial.step(batch, i + 3)
        if device == 'cuda':
            torch.cuda.synchronize()
        times[arm] = (time.monotonic() - start) / repeats
        trial.flush(repeats + 2, repeats)
    projected = STEPS * len(SEEDS) * len(LANGS) * sum(times[cell[0]] for cell in CELLS)
    return states, dict(seconds_per_batch=times, projected_seconds=projected,
                        required_seconds=1.35 * projected + 2000)


def main():
    import run_s16b as cohort
    plan, hardware, pack, parents = cohort.setup('s18x', 14400)
    manifest, train = pack['manifest'], pack['train']
    if plan.get('base_generation', 0) or Path('resume.json').exists():
        raise ValueError('single allocation only')
    if parents or manifest.get('study') != 's18x' or manifest.get('steps') != STEPS:
        raise ValueError('wrong study inputs')
    validate(train)
    saves = cohort.Saves(plan)
    cohort.status('pilot', hardware=hardware)
    counts = measure_flops(train)
    if counts != manifest['flops']:
        raise ValueError('operator counts differ from freeze')
    matches = cutoffs(counts)
    state, pilot = rehearse(train, 'cuda')
    saves.save(0, [('pilot', state)])
    cohort.status('pilot', perf=pilot)
    if time.time() + pilot['required_seconds'] >= plan['deadline_epoch']:
        raise TimeoutError('mandatory cohort exceeds cap')
    streams = {k: cast(v, 'cuda') for k, v in train.items()}
    active = {f'{seed}-{lang}-{cell}': Trial(seed, lang, cell, 'cuda', matches[cell[0]])
              for seed in SEEDS for lang in LANGS for cell in CELLS}
    meta = dict(manifest=manifest, hardware=hardware, pilot=pilot, history=[], matches=matches,
                counted_flops=counts, parameters={k: sum(p.numel() for p in t.model.parameters())
                                                  for k, t in active.items()})

    def items():
        yield 'meta', meta
        for key, trial in active.items():
            yield key, trial.state()

    for first in range(0, STEPS, 100):
        if time.time() + 1000 >= plan['deadline_epoch']:
            raise TimeoutError('release margin')
        began = time.monotonic()
        end = first + 100
        for i in range(first, end):
            batches = {k: {name: t[i] for name, t in data.items()} for k, data in streams.items()}
            for trial in active.values():
                trial.step(batches[trial.stream], i + 1)
        losses = {k: t.flush(end, 100) for k, t in active.items()}
        window = dict(step=end, losses=losses, seconds=time.monotonic() - began)
        meta['history'].append(window)
        cohort.status('training', step=end, window=window, members=len(active))
        if end % 1000 == 0:
            saves.save(end, items(), kind='training')
            cohort.status('training', step=end, durable=saves.generation)
    report = dict(meta, status='review', step=STEPS, target=STEPS, plan=plan, checkpoints=saves.log,
                  allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
    cohort.dump('result.json', report)
    cohort.status('done', digest=cohort.sha('result.json'), size=Path('result.json').stat().st_size)


if __name__ == '__main__':
    import run_s16b
    with sdpa_kernel(SDPBackend.MATH):
        run_s16b.entrypoint(main)
