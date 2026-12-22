"""MS5C.1: fixed-schedule categorical core fits from clean event and answer IDs."""
import argparse
import io
import json
import math
import os
from pathlib import Path
import time

import torch

from .run_ms5a import MANIFEST, checked, fingerprint
from .run_ms5b1 import REGRESSION
from .s18b_noise import canonical_ids
from .s18b_prepare import digest
from .s18b_schema import SEEDS
from .s18b_system import System, argmax, sequence_loss
from .train_ms5b2 import Fit, STEPS


def batch(data, shape, concepts, device):
    if set(data) != {'fields', 'codes'}:
        raise ValueError('expected only clean fields and answer codes')
    for key, suffix in [('fields', (8, 8)), ('codes', (5,))]:
        x = data[key]
        if not isinstance(x, torch.Tensor) or x.dtype != torch.long or x.shape != shape + suffix:
            raise ValueError(f'invalid {key} tensor')
        rows = x.reshape(-1, *suffix)
        if not torch.equal(rows, canonical_ids(rows, concepts)) or (key == 'codes' and rows[:, 0].eq(0).any()):
            raise ValueError(f'noncanonical {key}')
    return {k: v.to(device) for k, v in data.items()}


def inputs(folder, concepts, device):
    pins = json.loads((folder/'pins.json').read_bytes())
    if set(pins) != {'pack', 'stream', 'validation', 'confirmation'} or not all(
            isinstance(v, str) and v for v in pins.values()):
        raise ValueError('invalid input pins')
    pack = torch.load(io.BytesIO(checked(folder/'pack.pt', pins['pack'])),
                      weights_only=True, map_location='cpu')
    if set(pack) != {'train', 'validation'}:
        raise ValueError('expected training and validation only')
    panel = pack['validation']
    if len(panel) != 16 or not set(REGRESSION).issubset(panel) or not all(isinstance(k, str) for k in panel):
        raise ValueError('expected seven familiar and nine paired families')
    train = batch(pack['train'], (STEPS, 24), concepts, device)
    return pins, train, {k: batch(v, (128,), concepts, device) for k, v in panel.items()}


class CoreFit(Fit):
    """Reuse Fit's dummy warmup/reset, capture, replay and state checks."""
    def __init__(self, system, data):
        fields = data['fields']
        self.net = system.parts['core'].to(fields.device).train()
        self.codec = system.codec.to(fields.device)
        self.data = fields, data['codes']
        self.optim = torch.optim.AdamW(self.net.parameters(), lr=.0006, weight_decay=.01,
                                       capturable=fields.is_cuda, fused=fields.is_cuda)
        self.total = torch.zeros(2, device=fields.device, dtype=torch.float64)
        self.stream = None
        if fields.is_cuda:
            self.capture()

    def update(self, fields, codes):
        self.optim.zero_grad(set_to_none=True)
        loss = sequence_loss(self.net(self.codec.events(fields)), codes)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1., foreach=False)
        self.optim.step()
        self.total.add_(torch.stack((loss.detach(), norm)))


@torch.inference_mode()
def validate(fit, batches):
    fit.net.eval()
    counts, losses = {}, []
    for family, data in batches.items():
        logits = fit.net(fit.codec.events(data['fields']))
        losses.append(sequence_loss(logits, data['codes']))
        pred = canonical_ids(argmax(logits), logits.size(-1))
        exact = pred.eq(data['codes']).all(1)
        if family not in REGRESSION:
            exact = exact.view(-1, 2).all(1)
        counts[family] = int(exact.sum())
    fit.net.train()
    nll = torch.stack(losses).double().mean().item()
    if not math.isfinite(nll):
        raise FloatingPointError('nonfinite validation loss')
    return dict(counts=counts, nll=nll)


def checkpoint(net, path):
    state = {k: v.cpu() for k, v in net.state_dict().items()}
    torch.save(state, path)
    raw = path.read_bytes()
    saved = torch.load(io.BytesIO(raw), weights_only=True, map_location='cpu')
    if saved.keys() != state.keys() or any(not torch.equal(saved[k], v) for k, v in state.items()):
        raise ValueError('corrupt core checkpoint')
    return digest(raw)


def run(folder, dest):
    start = time.monotonic()
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8' or torch.cuda.get_device_name() != 'Tesla T4':
        raise ValueError('requires deterministic T4 configuration')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    manifest = json.loads(checked(folder/'manifest.json', MANIFEST))
    pins, train, validation = inputs(folder, len(manifest['labels']), 'cuda')
    dest.mkdir(exist_ok=False)
    fits, initial = {}, {}
    for seed in SEEDS:
        system = System('categorical', seed, manifest, None)
        initial[str(seed)] = digest(json.dumps(fingerprint(system.parts['core']), sort_keys=True).encode())
        fits[str(seed)] = CoreFit(system, train)
        del system  # no language partners retained by the fit
    report = dict(hardware=torch.cuda.get_device_name(), vram=torch.cuda.get_device_properties(0).total_memory,
                  torch=str(torch.__version__), cuda=torch.version.cuda, panels=pins,
                  initial=initial, traces={k: [] for k in fits})
    for step in range(1, 10*STEPS + 1):
        for fit in fits.values():
            fit.tick((step-1) % STEPS)
        if step % 250:
            continue
        metrics = {k: f.check(step) for k, f in fits.items()}
        if time.monotonic()-start > 2400:
            raise TimeoutError('fit cap')
        if step % 1000:
            continue
        for name, fit in fits.items():
            record = validate(fit, validation)
            sha = checkpoint(fit.net, dest/f'{name}-{step}.pt')
            record.update(step=step, sha256=sha, cumulative=metrics[name])
            report['traces'][name].append(record)
        report.update(seconds=time.monotonic()-start, peak_bytes=torch.cuda.max_memory_allocated())
        if report['seconds'] > 2400:
            raise TimeoutError('fit cap')
        (dest/'fit.json').write_text(json.dumps(report, allow_nan=False)+'\n')
        print(step, round(report['seconds'], 1), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['run'])
    parser.add_argument('folder', type=Path)
    parser.add_argument('dest', type=Path)
    args = parser.parse_args()
    run(args.folder, args.dest)
