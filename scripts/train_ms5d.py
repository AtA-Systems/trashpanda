"""MS5D clean-field specialist: fixed T4 fits and pre-confirmation CPU lock."""
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import time

import torch

from .train_ms5c2 import INTERVAL, N, Scheduled, base, fingerprint, rate

FAMILIES = ('direct', 'independent', 'edge', 'mixed', 'reconnect')
PARAMETERS = 266_326


def _sha(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value)


def _pins(pins):
    if set(pins) != {'pack', 'stream', 'validation'} or not all(map(_sha, pins.values())):
        raise ValueError('invalid MS5D input pins')
    return pins


def inputs(folder, concepts, device):
    pins = _pins(json.loads((folder/'pins.json').read_bytes()))
    blob = base.checked(folder/'train.pt', pins['pack'])
    pack = torch.load(io.BytesIO(blob), weights_only=True, map_location='cpu')
    if set(pack) != {'train', 'validation'} or set(pack['validation']) != set(FAMILIES):
        raise ValueError('expected only training and five validation families')
    train = base.batch(pack['train'], (base.STEPS, 24), concepts, device)
    # Replay prepare's per-batch, fields-then-codes pin independently of serialization.
    stream = sha256()
    for step in range(base.STEPS):
        for key in ('fields', 'codes'):
            stream.update(pack['train'][key][step].numpy().astype('<i8', copy=False).tobytes())
    if stream.hexdigest() != pins['stream']:
        raise ValueError('wrong training stream')
    validation = {k: base.batch(pack['validation'][k], (128,), concepts, device) for k in FAMILIES}
    return pins, train, validation


def _pairs(bits):
    return ''.join('1' if bits[i:i+2] == '11' else '0' for i in range(0, 128, 2))


@torch.inference_mode()
def measure(fit, batches):
    # Preserve member outcomes for exposure audits as well as complete-pair masks.
    fit.net.eval()
    rows, losses = {}, []
    for family, data in batches.items():
        logits = fit.net(fit.codec.events(data['fields']))
        losses.append(base.sequence_loss(logits, data['codes']))
        pred = base.canonical_ids(base.argmax(logits), logits.size(-1))
        rows[family] = ''.join(map(str, pred.eq(data['codes']).all(1).int().tolist()))
    fit.net.train()
    nll = torch.stack(losses).double().mean().item()
    if not math.isfinite(nll):
        raise FloatingPointError('validation loss')
    return dict(rows=rows, masks={k: _pairs(v) for k, v in rows.items()}, nll=nll)


def _system(seed, manifest):
    system = base.System('equality', seed, manifest, None)
    if sum(p.numel() for p in system.parts['core'].parameters()) != PARAMETERS:
        raise ValueError('unexpected equality core size')
    return system


def run(folder, dest):
    start = time.monotonic()
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8' or torch.cuda.get_device_name() != 'Tesla T4':
        raise ValueError('requires deterministic T4')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    raw = base.checked(folder/'manifest.json', base.MANIFEST)
    manifest = json.loads(raw)
    pins, train, validation = inputs(folder, len(manifest['labels']), 'cuda')
    dest.mkdir(exist_ok=False)
    (dest/'manifest.json').write_bytes(raw)
    fits = {str(s): Scheduled(_system(s, manifest), train) for s in base.SEEDS}
    report = dict(hardware=torch.cuda.get_device_name(), vram=torch.cuda.get_device_properties(0).total_memory,
                  torch=str(torch.__version__), cuda=torch.version.cuda, pins=pins,
                  initial={k: fingerprint(f.net) for k, f in fits.items()}, traces={k: [] for k in fits})
    for step in range(1, N+1):
        for fit in fits.values():
            if step % 1000 == 1:
                fit.set_rate(rate('decay', step))
            fit.tick((step-1) % base.STEPS)
        if step % 1000:
            continue
        metrics = {k: f.check(step) for k, f in fits.items()}
        if any(f.lr.item() != torch.tensor(rate('decay', step)).item() for f in fits.values()):
            raise ValueError('rate drift')
        if time.monotonic()-start > 2400:
            raise TimeoutError('fit cap')
        if step % INTERVAL:
            continue
        for name, fit in fits.items():
            record = measure(fit, validation)
            sha = base.checkpoint(fit.net, dest/f'{name}-{step}.pt')
            record.update(step=step, sha256=sha, cumulative=metrics[name], lr=fit.lr.item())
            report['traces'][name].append(record)
        report.update(seconds=time.monotonic()-start, peak_bytes=torch.cuda.max_memory_allocated())
        if report['seconds'] > 2400:
            raise TimeoutError('fit cap')
        tmp = dest/'fit.tmp'
        tmp.write_text(json.dumps(report, allow_nan=False)+'\n')
        tmp.replace(dest/'fit.json')
        print(step, round(report['seconds'], 1), flush=True)


def _finite(x):
    return type(x) in (float, int) and math.isfinite(x) and x >= 0


def _rank(row, step):
    if (type(row['step']) is not int or row['step'] != step or not _sha(row['sha256'])
            or row['lr'] != torch.tensor(rate('decay', step)).item() or not _finite(row['nll'])
            or len(row['cumulative']) != 2 or not all(map(_finite, row['cumulative']))):
        raise ValueError(f'invalid trace at {step}')
    rows = row['rows']
    if (set(rows) != set(FAMILIES) or not all(re.fullmatch('[01]{128}', bits) for bits in rows.values())
            or row['masks'] != {k: _pairs(v) for k, v in rows.items()}):
        raise ValueError(f'inconsistent validation masks at {step}')
    # Equal family sizes make the integer sum exactly order-equivalent to macro accuracy.
    return -sum(mask.count('1') for mask in row['masks'].values()), row['nll'], step


def selection(fit):
    """Replay the lock from recorded validation outcomes, without reading weights."""
    _pins(fit['pins'])
    seeds = set(map(str, base.SEEDS))
    if (fit['hardware'] != 'Tesla T4' or not _finite(fit['seconds']) or not 0 < fit['seconds'] <= 2400
            or set(fit['traces']) != seeds or set(fit['initial']) != seeds):
        raise ValueError('invalid fit metadata')
    selected = {}
    for name, trace in fit['traces'].items():
        initial = fit['initial'][name]
        if not initial or not all(map(_sha, initial.values())):
            raise ValueError('invalid initial fingerprints')
        steps = range(INTERVAL, N+1, INTERVAL)
        selected[name] = min(_rank(row, step) for row, step in zip(trace, steps, strict=True))[2]
    return selected


def _fresh(folder, fit, name):
    manifest = json.loads(base.checked(folder/'manifest.json', base.MANIFEST))
    core = _system(int(name), manifest).parts['core'].cpu().eval()
    if fingerprint(core) != fit['initial'][name]:
        raise ValueError('incorrect fresh initialization')
    return core


def _restore(folder, core, name, row):
    raw = base.checked(folder/f"{name}-{row['step']}.pt", row['sha256'])
    state = torch.load(io.BytesIO(raw), weights_only=True, map_location='cpu')
    expected = core.state_dict()
    if state.keys() != expected.keys() or any(
            not isinstance(t, torch.Tensor) or t.dtype != expected[k].dtype or t.shape != expected[k].shape
            or not torch.isfinite(t).all() for k, t in state.items()):
        raise ValueError('invalid core state')
    core.load_state_dict(state, strict=True)
    return core


def lock(folder):
    """Return the selection only after verifying all 120 raw snapshots."""
    folder = Path(folder)
    fit = json.loads((folder/'fit.json').read_bytes())
    selected = selection(fit)
    for name, trace in fit['traces'].items():
        core = _fresh(folder, fit, name)
        for row in trace:
            _restore(folder, core, name, row)
    return selected


def load_core(folder, seed, step):
    folder, name = Path(folder), str(seed)
    fit = json.loads((folder/'fit.json').read_bytes())
    if name not in selection(fit) or type(step) is not int or step not in range(INTERVAL, N+1, INTERVAL):
        raise ValueError('unknown snapshot')
    row = fit['traces'][name][step//INTERVAL-1]
    return _restore(folder, _fresh(folder, fit, name), name, row)


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
