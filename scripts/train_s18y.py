"""18Y direct-encoder training worker. No evaluation, allocation or resume."""
import copy
import io
import json
import os
from pathlib import Path
import time

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from scripts.train_s18x import Encoder, LANGS, NAMES, SEEDS, Trial as DirectOrComposed, objective, weights

STEPS = 15000
MATCH_STEP = 5000
CELLS = ('A0', 'A2', 'A3', 'A4')
TARGETS = dict(A0=STEPS, A2=MATCH_STEP, A3=MATCH_STEP, A4=STEPS)
STORED = dict(TARGETS, A0=MATCH_STEP)
CAP = 21600
RESERVE = 2300
WINDOW = 100
SAVE_EVERY = 2500


def validate(train):
    if set(train) != {lang + cell for lang in LANGS for cell in CELLS}:
        raise ValueError('wrong training streams')
    shapes = {}
    for side, events in [('p', 7), ('q', 1)]:
        tokens = train['enA0'].get(side + '_tokens')
        if not isinstance(tokens, torch.Tensor) or tokens.ndim != 3 or not 1 <= tokens.size(-1) <= 160:
            raise ValueError('invalid padded length or shape')
        length = tokens.size(-1)
        for name, dims in zip(NAMES, [(length,), (length, 8), (length,), (events, 8), (events, 8)], strict=True):
            shapes[f'{side}_{name}'] = (16, *dims)
    for lang in LANGS:
        for cell in CELLS:
            stream = train[lang + cell]
            if set(stream) != set(shapes) or any(
                not isinstance(stream[k], torch.Tensor) or stream[k].shape != (STORED[cell], *shape)
                or stream[k].dtype != torch.int16 or stream[k].device.type != 'cpu'
                or stream[k].layout != torch.strided or not stream[k].is_contiguous()
                for k, shape in shapes.items()
            ):
                raise ValueError('wrong training shapes, layout or dtype')


def load_train(path):
    # Map the zip's tensor storages from disk. Keep these CPU int16 views live;
    # neither pinning nor dtype conversion is applied to whole streams.
    return torch.load(path, weights_only=True, map_location='cpu', mmap=True)


def dummy(train):
    # Read shapes only; every link points to ordinary content, not padding.
    return {k: torch.full(t.shape[1:], 0 if k.endswith('_links') else 1 if k.endswith('_starts') else 5,
                          dtype=torch.int16) for k, t in train['enA0'].items()}


class Staging:
    """One pinned int16 batch slot per stream, using the current compute stream."""
    def __init__(self, example, device):
        self.device = torch.device(device)
        self.async_copy = self.device.type == 'cuda'
        self.host = torch.empty(sum(t.numel() for t in example.values()), dtype=torch.int16,
                                pin_memory=self.async_copy)
        self.parts = {}
        offset = 0
        for k, t in example.items():
            self.parts[k] = self.host.narrow(0, offset, t.numel()).view(t.shape)
            offset += t.numel()
        self.ready = torch.cuda.Event() if self.async_copy else None

    def batch(self, source):
        if self.ready is not None:
            # Before reusing the host buffer, wait only for its previous DMA,
            # not for training. Record the event before casts/forward/backward.
            self.ready.synchronize()
        for k, dest in self.parts.items():
            dest.copy_(source[k])
        packed = self.host.to(self.device, non_blocking=self.async_copy)
        if self.ready is not None:
            self.ready.record()
        result = {}
        offset = 0
        for k, t in self.parts.items():
            dtype = torch.float32 if k.endswith('_starts') else torch.long
            result[k] = packed.narrow(0, offset, t.numel()).view(t.shape).to(dtype=dtype)
            offset += t.numel()
        return result


def measure_flops(train):
    """Audit the fixed direct-encoder cost; no FLOP-matched training is run."""
    source = dummy(train)
    batch = Staging(source, 'cpu').batch(source)
    model = Encoder(False, SEEDS[0])
    with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
        objective(model, batch).backward()
    return {'A': counter.get_total_flops()}


class Trial(DirectOrComposed):
    def __init__(self, seed, lang, cell, device):
        super().__init__(seed, lang, cell, device, MATCH_STEP if TARGETS[cell] > MATCH_STEP else None)
        self.stream = lang + cell
        self.target = TARGETS[cell]


def rehearse(train, device, repeats=10):
    source = dummy(train)
    staging = Staging(source, device)
    trials = [Trial(seed, 'en', 'A0', device) for seed in SEEDS]
    batch = staging.batch(source)
    for trial in trials:
        trial.step(batch, 1)
        trial.flush(1, 1)
    probe = trials[0]
    file = io.BytesIO()
    torch.save(probe.state(), file)
    file.seek(0)
    state = torch.load(file, weights_only=True, map_location='cpu')
    for trial in trials:
        trial.step(batch, 2)
        trial.flush(2, 1)
    expected = weights(probe.model)
    probe.model.load_state_dict(state['model'])
    probe.opt.load_state_dict(copy.deepcopy(state['optim']))
    probe.step(batch, 2)
    probe.flush(2, 1)
    if any(not torch.equal(t.cpu(), expected[k]) for k, t in probe.model.state_dict().items()):
        raise ValueError('direct replay mismatch')
    if staging.async_copy:
        torch.cuda.synchronize()
    start = time.monotonic()
    for i in range(repeats):
        batch = staging.batch(source)
        for trial in trials:
            trial.step(batch, i + 3)
    if staging.async_copy:
        torch.cuda.synchronize()
    seconds_per_update = (time.monotonic() - start) / (repeats * len(trials))
    for trial in trials:
        trial.flush(repeats + 2, repeats)
    projected = seconds_per_update * len(SEEDS) * len(LANGS) * sum(TARGETS.values())
    return {'A': state}, dict(seconds_per_batch={'A': seconds_per_update}, projected_seconds=projected,
                             required_seconds=1.35 * projected + RESERVE)


def training_window(groups, train, staging, first, end):
    # Boundaries divide each target. Stopped trials remain in the checkpoint
    # roster, but don't load batches, update, or emit new losses after 5,000.
    running = {k: trials for k, trials in groups.items() if first < trials[0][1].target}
    for i in range(first, end):
        for k, trials in running.items():
            cell = k[2:]
            stream = train[k]
            j = i % STORED[cell] if cell == 'A0' else i
            batch = staging[k].batch({name: t[j] for name, t in stream.items()})
            for _, trial in trials:
                trial.step(batch, i + 1)
    return {key: trial.flush(end, end - first) for trials in running.values() for key, trial in trials}


def checkpoint_items(meta, trials):
    yield 'meta', meta
    for key, trial in trials.items():
        yield key, trial.state()


def setup(cohort):
    # Same plan/ack wire as 18X, with mmap rather than eager stream loading.
    cohort.status('loading')
    plan = json.loads(Path('plan.json').read_bytes())
    if (plan['study'] != 's18y' or not 600 < plan['deadline_epoch'] - time.time() <= CAP or
            plan.get('base_generation', 0) != 0 or Path('resume.json').exists() or
            cohort.sha('parents.pt') != plan['parents_sha256'] or
            cohort.sha('prepared.pt') != plan['prepared_sha256']):
        raise ValueError('invalid plan or inputs; single allocation only')
    if torch.load('parents.pt', weights_only=True, map_location='cpu') != {}:
        raise ValueError('expected empty parents')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    if torch.cuda.device_count() != 1 or 'T4' not in torch.cuda.get_device_name():
        raise ValueError('expected one T4')
    hardware = dict(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda, torch=str(torch.__version__),
                    memory=torch.cuda.get_device_properties(0).total_memory)
    return plan, hardware, load_train('prepared.pt')


def main():
    import run_s16b as cohort

    plan, hardware, pack = setup(cohort)
    manifest, train = pack['manifest'], pack['train']
    if manifest.get('study') != 's18y' or manifest.get('steps') != STEPS:
        raise ValueError('wrong study inputs')
    validate(train)
    saves = cohort.Saves(plan)
    cohort.status('pilot', hardware=hardware)
    counts = measure_flops(train)
    if counts != manifest['flops']:
        raise ValueError('operator counts differ from freeze')
    state, pilot = rehearse(train, 'cuda')
    saves.save(0, [('pilot', state)])
    del state
    cohort.status('pilot', perf=pilot)
    if time.time() + pilot['required_seconds'] >= plan['deadline_epoch']:
        raise TimeoutError('mandatory cohort exceeds cap')

    trials = {f'{seed}-{lang}-{cell}': Trial(seed, lang, cell, 'cuda')
              for seed in SEEDS for lang in LANGS for cell in CELLS}
    groups = {k: [] for k in train}
    for key, trial in trials.items():
        groups[trial.stream].append((key, trial))
    staging = {k: Staging({name: t[0] for name, t in stream.items()}, 'cuda') for k, stream in train.items()}
    meta = dict(manifest=manifest, hardware=hardware, pilot=pilot, history=[], targets=TARGETS,
                counted_flops=counts, parameters={k: sum(p.numel() for p in t.model.parameters())
                                                  for k, t in trials.items()})
    for first in range(0, STEPS, WINDOW):
        if time.time() + RESERVE >= plan['deadline_epoch']:
            raise TimeoutError('release margin')
        began = time.monotonic()
        end = first + WINDOW
        losses = training_window(groups, train, staging, first, end)
        window = dict(step=end, losses=losses, seconds=time.monotonic() - began)
        meta['history'].append(window)
        cohort.status('training', step=end, window=window, members=len(losses))
        if end % SAVE_EVERY == 0:
            saves.save(end, checkpoint_items(meta, trials), kind='training')
            cohort.status('training', step=end, durable=saves.generation)
    report = dict(meta, status='review', step=STEPS, target=STEPS, plan=plan, checkpoints=saves.log,
                  allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
    cohort.dump('result.json', report)
    cohort.status('done', digest=cohort.sha('result.json'), size=Path('result.json').stat().st_size)


if __name__ == '__main__':
    import run_s16b
    with sdpa_kernel(SDPBackend.MATH):
        run_s16b.entrypoint(main)
