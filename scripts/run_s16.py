"""16A single-device training worker. No allocation, network or storage credentials."""
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import time
import traceback

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import torch

import s16_data as data
import s16_eval as scoring
from s16_core import make_core, run_core, loss
from s16_train import PARENTS, TARGET, MATCH, FLOPS, advance, inputs, pilot

CHUNK = 32 * 1024**2
WINDOW = 250


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def dump(name, obj):
    p = Path(name + '.tmp')
    p.write_text(json.dumps(obj, allow_nan=False, sort_keys=True))
    p.replace(name)


def status(state, **details):
    dump('status.json', dict(state=state, epoch=time.time(), **details))
    print(state, details.get('step', ''), flush=True)


def chunks(path):
    if path.stat().st_size > CHUNK:
        with path.open('rb') as f:
            i = 0
            while block := f.read(CHUNK):
                Path(f'{path}.part{i}').write_bytes(block)
                i += 1


class Saves:
    def __init__(self, plan):
        self.log, self.plan = [], plan

    def save(self, step, items):
        start = time.monotonic()
        generation = 1 + len(self.log)
        files, sizes = {}, {}
        for key, obj in items:
            path = Path(f'g{generation}-{key}.pt')
            with path.open('xb') as f:
                torch.save(dict(plan=self.plan, step=step, payload=obj), f)
            if path.stat().st_size > 200 * 1024**2:
                raise ValueError('oversized shard')
            sizes[path.name] = path.stat().st_size
            files[path.name] = sha(path)
            chunks(path)
        status('save', generation=generation, step=step, files=files, sizes=sizes)
        ack = Path(f'checkpoint-{generation}.ack')
        while not ack.is_file() or ack.read_text().strip() != str(generation):
            if self.plan['deadline_epoch'] - time.time() < 450:
                raise TimeoutError('save acknowledgement')
            time.sleep(.5)
        self.log.append(dict(generation=generation, step=step, files=files,
                             bytes=sum(sizes.values()), seconds=time.monotonic()-start))


def on_cpu(module):
    return {k: t.detach().cpu().clone() for k, t in module.state_dict().items()}


def snapshot(fits, history, training=True):
    yield 'history', history
    for f in fits:
        state = f.snapshot(training)
        if training and f.width == 1024:
            yield f.key + '-adam', state.pop('optim')
        if state['matched'] is not None and f.width >= 512:
            yield f.key + '-match', state.pop('matched')
        yield f.key, state


@torch.no_grad()
def validate(f, val):
    total = paired = 0.
    for chunk in val.split(16):
        slots, gold, states = inputs(f.anchor, chunk)
        total = total + loss(f.core, f.head, f.anchor, slots, gold, states) * len(chunk)
        answer = run_core(f.core, slots)[0]
        paired = paired + (f.anchor.classify(answer).argmax(1) == gold).view(-1, 2).all(1).sum()
    return dict(loss=total.item()/len(val), correct_pairs=int(paired.item()), pairs=len(val)//2)


def improving(history):
    # Check trends at 1,000-step boundaries, without reading terminal performance.
    if len(history) < 8:
        return True
    for key in history[-1]['validation']:
        rows = [h['validation'][key] for h in history[-8:]]
        a, b = [sum(r['loss'] for r in group)/4 for group in (rows[:4], rows[4:])]
        gain = sum(r['correct_pairs'] for r in rows[4:])-sum(r['correct_pairs'] for r in rows[:4])
        if a-b > max(.002, .05*a) or gain > .02*4*rows[0]['pairs']:
            return True
    return False


def check_partners(interfaces, parents):
    for p, (anchor, parts) in interfaces.items():
        for name, module in dict(anchor=anchor, **parts).items():
            if module.training or any(t.requires_grad for t in module.parameters()):
                raise ValueError('unfrozen partner')
            for k, t in module.state_dict().items():
                if not torch.equal(t.cpu(), parents[p][name][k]):
                    raise ValueError('partner drift')


def train(plan, interfaces, saves, report, val, blocked):
    # Disposable data: separate RNG, not a study batch or a held-out score.
    rng = random.Random(1699999)
    dummy = data.encode([data.draw(rng, g) for g in data.GROUPS*2], True).long().cuda()
    fits, probe, perf = pilot({p: v[0] for p, v in interfaces.items()}, dummy)
    report['pilot'] = perf
    report['seeds'] = {f.key: f.seed for f in fits}
    saves.save(0, [('pilot', probe)])
    del probe
    torch.cuda.reset_peak_memory_stats()
    history = report['history']
    began = time.monotonic()
    step = 0
    training_seconds = 0.
    status('training', step=step, pilot=perf, members=len(fits))
    while True:
        start = time.monotonic()
        batches = data.stream(step, step+WINDOW, blocked)
        digest = data.digest(batches)
        batches = batches.cuda().long()
        end = step + WINDOW
        record_start = cursor = step
        for stop in sorted({*range(step+50, end+1, 50), *(s for s in MATCH.values() if step < s <= end)}):
            advance(fits, batches[cursor-step:stop-step])
            for f in fits:
                if stop == MATCH[f.width]:
                    f.matched = on_cpu(f.core)
            cursor = stop
            if stop < end and stop % 50 == 0:
                status('training', step=stop, members=len(fits), wall_seconds=time.monotonic()-began)
                if plan['deadline_epoch'] - time.time() < 3200:
                    break
        step = cursor
        record = dict(step=step, stream=digest, seconds=time.monotonic()-start,
                      validation={}, training={})
        for f in fits:
            if int(f.opt.state[f.core.initial]['step'].item()) != step:
                raise ValueError(f'{f.key}: missing optimizer step')
            record['training'][f.key] = (f.total / (cursor-record_start)).tolist()
            f.total.zero_()
            record['validation'][f.key] = validate(f, val)
        record['elapsed'] = time.monotonic()-start
        training_seconds += record['elapsed']
        history.append(record)
        dump('history.json', history)
        seconds_left = plan['deadline_epoch']-time.time()
        metrics = dict(step=step, members=len(fits), training_seconds=training_seconds,
                       wall_seconds=time.monotonic()-began, window_seconds=record['elapsed'],
                       seconds_left=seconds_left, target=TARGET,
                       eta_train_seconds=max(0,TARGET-step)*training_seconds/step,
                       allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
        status('training', **metrics)
        if step in (250, 1000, 2000):
            # Ensure the status is observable even at a checkpoint boundary.
            dump(f'eta-{step}.json', metrics)
        ready = step >= TARGET and step % 1000 == 0 and not improving(history)
        typical = max(training_seconds/step, record['elapsed']/WINDOW)
        left = seconds_left - 3600
        if ready or left < typical*WINDOW*1.25:
            break
        if step == 5000 and left > 2400 + typical*WINDOW*1.25:
            saves.save(step, snapshot(fits, history))
            status('training', step=step, members=len(fits), resumed_after_save=True)
            if plan['deadline_epoch'] - time.time() < 3600 + typical*WINDOW*1.25:
                break
    report.update(last=metrics, stable=ready, step=step)
    return fits


def main():
    status('loading')
    plan = json.loads(Path('plan.json').read_bytes())
    if (plan['study'] != 's16a' or sha('parents.pt') != plan['parents_sha256'] or
            not 3600 < plan['deadline_epoch'] - time.time() <= 43200):
        raise ValueError('invalid study')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    if torch.cuda.device_count() != 1 or 'T4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('requires a single T4')
    parents = torch.load('parents.pt', weights_only=True, map_location='cpu')
    if set(parents) != set(PARENTS):
        raise ValueError('missing parents')
    interfaces = {p: scoring.prepare(parents[p], 'cuda') for p in PARENTS}
    check_partners(interfaces, parents)
    validation, test, blocked = data.panels()
    val = data.encode(pair for pairs in validation.values() for pair in pairs)
    saves = Saves(plan)
    report = dict(plan=plan, history=[], checkpoints=saves.log, flops=FLOPS, match=MATCH,
                  torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                  validation_hash=data.digest(val), data_seed=data.SEED)
    status('pilot')
    fits = train(plan, interfaces, saves, report, val.cuda().long(), blocked)
    check_partners(interfaces, parents)
    step = report['step']
    complete = step >= TARGET
    saves.save(step, snapshot(fits, report['history'], training=not complete))
    report['status'] = 'budget_incomplete'
    if complete and plan['deadline_epoch'] - time.time() > 1000:
        weights = {f.key: (on_cpu(f.core), f.matched) for f in fits}
        del fits
        gc.collect()
        torch.cuda.empty_cache()
        results = report['evaluation'] = {}
        report['test_hash'] = data.digest(data.encode(pair for pairs in test.values() for pair in pairs))
        for p, (anchor, parts) in interfaces.items():
            status('evaluating', step=step, parent=p)
            cached = scoring.cache(anchor, parts, test, 'cuda')
            for w in FLOPS:
                core = make_core(w, 0, 'cuda')[0].requires_grad_(False).eval()
                entries = dict(zip(('terminal', 'matched'), weights[f'{p}-{w}']))
                if w == 256:
                    entries['installed'] = parents[p]['core']
                for tag, state in entries.items():
                    core.load_state_dict(state)
                    results[f'{p}-{w}-{tag}'] = scoring.evaluate(core, cached, parts)
            del cached
        check_partners(interfaces, parents)
        report['status'] = 'complete' if report['stable'] else 'budget_limited'
    report['finish'] = time.time()
    dump('result.json', report)
    status('done', digest=sha('result.json'))


if __name__ == '__main__':
    if Path('status.json').exists() or Path('result.json').exists():
        raise FileExistsError('refusing to repeat 16A')
    try:
        main()
    except Exception:
        traceback.print_exc()
        status('failed')
        raise
