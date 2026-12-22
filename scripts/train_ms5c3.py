"""MS5C.3: matched original, rebalanced and explicit-equality readers."""
import io
import json
import os
from pathlib import Path
import sys
import time

import torch

from .train_ms5c2 import INTERVAL, N, Scheduled, base, fingerprint, measure, rate

ARMS = ('original', 'balanced', 'equality')


def architecture(arm):
    if arm not in ARMS:
        raise ValueError('unknown arm')
    return 'equality' if arm=='equality' else 'categorical'


def streams(folder, concepts, device):
    pins, train, validation = base.inputs(folder, concepts, device)
    sha = (folder/'balanced.sha256').read_text().strip()
    blob = base.checked(folder/'balanced.pt',sha)
    balanced = base.batch(torch.load(io.BytesIO(blob), weights_only=True), (5000,24), concepts, device)
    return dict(pins, balanced=sha), dict(original=train,balanced=balanced,equality=train), validation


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
    manifest = json.loads(base.checked(folder/'manifest.json', base.MANIFEST))
    pins, train, validation = streams(folder, len(manifest['labels']), 'cuda')
    dest.mkdir(exist_ok=False)
    fits = {f'{arm}-{s}': Scheduled(base.System(architecture(arm), s, manifest, None), train[arm])
            for arm in ARMS for s in base.SEEDS}
    report = dict(hardware=torch.cuda.get_device_name(), vram=torch.cuda.get_device_properties(0).total_memory,
                  torch=str(torch.__version__), cuda=torch.version.cuda, panels=pins,
                  initial={k: fingerprint(f.net) for k, f in fits.items()}, traces={k: [] for k in fits})
    for step in range(1, N+1):
        for name, fit in fits.items():
            if step % 1000 == 1:
                fit.set_rate(rate('decay', step))
            fit.tick((step-1) % base.STEPS)
        if step % 1000:
            continue
        metrics = {k: f.check(step) for k, f in fits.items()}
        for name, fit in fits.items():
            if fit.lr.item() != torch.tensor(rate('decay', step)).item():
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
        (dest/'fit.json').write_text(json.dumps(report, allow_nan=False)+'\n')
        print(step, round(report['seconds'], 1), flush=True)


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
