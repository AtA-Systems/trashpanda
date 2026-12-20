"""16B encoder cohort. Consume a pinned stream, report validation, stop before test."""
import json
import os
from pathlib import Path
import sys
import time
import traceback

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import torch

from trashpanda.cognition.config import resolve
from trashpanda.cognition.language import Tokenizer
from run_s16 import Saves, STREAM, dump, on_cpu, sha, status, study
from s16_eval import BankedAnchor
from s16b_eval import diagnostics
from s16b_prepare import STEPS, CONDITIONS
from s16b_text import vocab
from s16b_train import Fit, LANGS, WIDTHS, PARENTS

WINDOW = 250


def matches(manifest):
    if 'cutoffs' in manifest:
        return manifest['cutoffs']
    return {lang: {w: manifest.get('steps', STEPS) * costs[64] // costs[w] for w in WIDTHS}
            for lang, costs in manifest['flops'].items()}


def advance(fits, anchors, train, start, end):
    # Training tensors live throughout the run. Per-step target slots cross streams.
    gpu = train['fields'].is_cuda
    if gpu:
        torch.cuda.synchronize()
    for i in range(start, end):
        targets = {p: a.project(train['fields'][i]) for p, a in anchors.items()}
        for f in fits:
            target = targets[f.parent]
            with torch.cuda.stream(f.stream):
                if gpu:
                    f.stream.wait_stream(torch.cuda.default_stream())
                    target.values.record_stream(f.stream)
                    target.valid.record_stream(f.stream)
                f.update(train[f.lang][i], target)
    if gpu:
        torch.cuda.synchronize()
    if not torch.isfinite(torch.stack([f.total for f in fits])).all():
        raise FloatingPointError('nonfinite loss or gradient')


def pilot(fits, anchors, train):
    # No study batch or optimizer step survives this probe.
    dummy = {k: torch.ones_like(x[:1]) for k, x in train.items()}
    dummy['fields'][:, :, 16:] = 0
    return replay_pilot(fits, lambda cohort: advance(cohort, anchors, dummy, 0, 1))


def replay_pilot(fits, update):
    start = time.monotonic()
    update(fits)
    probe = fits[0]
    state = probe.snapshot()
    norms = {f.key: f.total[1].item() for f in fits}
    update(fits)
    expected = on_cpu(probe.model)
    probe.restore(state)
    update([probe])
    if any(not torch.equal(t.cpu(), expected[k]) for k, t in probe.model.state_dict().items()):
        raise ValueError('pilot restore mismatch')
    for f in fits:
        f.reset()
    return state, dict(norms=norms, seconds=time.monotonic()-start)


def checkpoint(saves, fits, matched, history, manifest, hardware):
    step = history[-1]['step']

    def items():
        yield 'meta', dict(history=history, manifest=manifest, hardware=hardware)
        for f in fits:
            yield f.key, dict(f.snapshot(), matched=matched.get(f.key))

    saves.save(step, items(), kind='training')


def restore(prior, plan, fits, manifest, hardware, *, interval=None):
    interval = interval or WINDOW
    gen, step = prior['generation'], prior['step']
    names = {key: f'g{gen}-{key}.pt' for key in ['meta', *(f.key for f in fits)]}
    if (prior['kind'] != 'training' or not 0 < step <= manifest.get('steps', STEPS) or step % interval or
            not 0 < gen < plan['base_generation'] or set(prior['files']) != set(names.values())):
        raise ValueError('invalid cohort boundary')

    def load(key):
        path = Path(names[key])
        if path.stat().st_size != prior['sizes'][path.name] or sha(path) != prior['files'][path.name]:
            raise ValueError('damaged checkpoint')
        obj = torch.load(path, weights_only=True, map_location='cpu')
        if obj['step'] != step or study(obj['plan']) != study(plan):
            raise ValueError('checkpoint identity mismatch')
        return obj['payload']

    meta = load('meta')
    history = meta['history']
    if (meta['manifest'] != manifest or hardware != meta['hardware'] or
            [row['step'] for row in history] != list(range(interval, step+1, interval))):
        raise ValueError('checkpoint context mismatch')
    matched = {}
    cutoffs = matches(manifest)
    for f in fits:
        state = load(f.key)
        stats = state['optim']['state']
        if not stats or any(t['step'].item() != step for t in stats.values()) or state['total'].any():
            raise ValueError('optimizer cursor mismatch')
        if (state['matched'] is not None) != (bool(cutoffs) and step >= cutoffs[f.lang][f.width]):
            raise ValueError('wrong matched snapshot')
        if state['matched'] is not None:
            f.model.load_state_dict(state['matched'])
            matched[f.key] = state['matched']
        f.restore(state)
    return history, matched


def window(fits, anchors, train, validation, start, matched, cutoffs, *, progress=False):
    end = start + WINDOW
    stops = {*range(start+50, end, 50), end}
    stops.update(n for lang in cutoffs.values() for n in lang.values() if start < n <= end)
    began = time.monotonic()
    cursor = start
    for stop in sorted(stops):
        advance(fits, anchors, train, cursor, stop)
        for f in fits:
            if cutoffs[f.lang][f.width] == stop:
                matched[f.key] = on_cpu(f.model)
        if progress and stop < end and stop % 50 == 0:
            status('training', step=stop, members=len(fits))
        cursor = stop
    training, scores = {}, {}
    for f in fits:
        param = next(f.model.parameters())
        if f.opt.state[param]['step'].item() != end:
            raise ValueError('missed update')
        training[f.key] = (f.total / WINDOW).tolist()
        f.total.zero_()
        f.model.eval()
        scores[f.key] = {c: diagnostics(f.model, anchors[f.parent], *validation[f.lang][c])
                         for c in CONDITIONS}
        f.model.train()
    return dict(step=end, training=training, validation=scores, elapsed=time.monotonic()-began)


def setup(study_name, cap):
    status('loading')
    plan = json.loads(Path('plan.json').read_bytes())
    if (plan['study'] != study_name or not 600 < plan['deadline_epoch'] - time.time() <= cap or
            sha('parents.pt') != plan['parents_sha256'] or sha('prepared.pt') != plan['prepared_sha256']):
        raise ValueError('invalid plan or inputs')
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
    pack = torch.load('prepared.pt', weights_only=True, map_location='cpu')
    parents = torch.load('parents.pt', weights_only=True, map_location='cpu')
    return plan, hardware, pack, parents


def main():
    plan, hardware, pack, parents = setup('s16b', 7200)
    manifest = pack['manifest']
    tokenizers = {l: Tokenizer(vocab(l)) for l in LANGS}
    if (manifest['steps'] != STEPS or manifest['tokenizers'] != {l: t.identity for l, t in tokenizers.items()}
            or sha(Path(__file__).with_name('s16b_text.py')) != manifest['renderer']):
        raise ValueError('wrong prepared stream')
    train = {k: v.to('cuda', dtype=torch.long) for k, v in pack['train'].items()}
    validation = {l: {c: tuple(t.to('cuda', dtype=torch.long) for t in pair) for c, pair in d.items()}
                  for l, d in pack['validation'].items()}
    anchors = {}
    for parent in PARENTS:
        anchor = BankedAnchor(resolve('latent-core-research'))
        anchor.load_state_dict(parents[parent]['anchor'])
        anchors[parent] = anchor.eval().requires_grad_(False).cuda()
    fits = [Fit(p, l, w, tokenizers[l]) for p in PARENTS for l in LANGS for w in WIDTHS]
    status('pilot', hardware=hardware)
    state, perf = pilot(fits, anchors, train)
    run_cohort(plan, hardware, manifest, parents, anchors, fits, state, perf, WINDOW,
               lambda step: step == WINDOW or step % 500 == 0,
               lambda step, matched, cutoffs: window(fits, anchors, train, validation, step, matched,
                                                     cutoffs, progress=True))


def run_cohort(plan, hardware, manifest, parents, anchors, fits, state, perf, interval, save_at, run_window):
    """Shared 16B/C cohort lifecycle; the task owns the update and measurement policy."""
    steps = manifest['steps']
    saves = Saves(plan)
    saves.save(0, [('pilot', state)])
    history, matched = [], {}
    if Path('resume.json').exists():
        prior = json.loads(Path('resume.json').read_bytes())
        history, matched = restore(prior, plan, fits, manifest, hardware, interval=interval)
    step = history[-1]['step'] if history else 0
    cutoffs = matches(manifest)
    status('training', step=step, members=len(fits), pilot=perf, curves=history)
    while step < steps:
        estimate = max((r['elapsed'] for r in history[-2:]), default=120)
        if plan['deadline_epoch'] - time.time() < 660 + 1.3 * estimate:
            if history and not save_at(step):
                checkpoint(saves, fits, matched, history, manifest, hardware)
            break
        row = run_window(step, matched, cutoffs)
        history.append(row)
        step = row['step']
        status('training', step=step, members=len(fits), window=row, target=steps,
               training_seconds=sum(r['elapsed'] for r in history), allocated=torch.cuda.max_memory_allocated(),
               reserved=torch.cuda.max_memory_reserved())
        if save_at(step) or step == steps:
            checkpoint(saves, fits, matched, history, manifest, hardware)
            status('training', step=step, members=len(fits), resumed_after_save=True)
    for p, anchor in anchors.items():
        if any(not torch.equal(t.cpu(), parents[p]['anchor'][k]) for k, t in anchor.state_dict().items()):
            raise ValueError('frozen anchor drift')
    report = dict(status='review', step=step, target=steps, plan=plan, hardware=hardware,
                  manifest=manifest, matches=cutoffs, history=history, checkpoints=saves.log,
                  parameters={f.key: sum(t.numel() for t in f.model.parameters()) for f in fits},
                  allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
    dump('result.json', report)
    status('done', digest=sha('result.json'), size=Path('result.json').stat().st_size)


def entrypoint(worker):
    if STREAM:
        sys.stdout = sys.stderr
    if Path('result.json').exists():
        raise FileExistsError('refusing to repeat study')
    try:
        worker()
    except Exception:
        traceback.print_exc()
        status('failed')
        raise


if __name__ == '__main__':
    entrypoint(main)
