"""MS5C.2: paired fixed-work reader fits; supplied-field diagnostic only."""
import json
import math
import os
from pathlib import Path
import sys
import time

import torch

from . import train_ms5c1 as base

ARMS = ('fixed', 'decay')
N = 200_000
PREFIX = 50_000
INTERVAL = 5000


def rate(arm, step):
    """One rate per block of 1,000 updates, indexed from step one."""
    if arm not in ARMS or not 1 <= step <= N:
        raise ValueError('arm or step')
    if arm == 'fixed' or step <= PREFIX:
        return .0006
    phase = ((step-PREFIX+999)//1000) / 150
    return .00006 + .00027 * (1 + math.cos(math.pi*phase))


class Scheduled(base.CoreFit):
    def capture(self):
        # Fused AdamW takes the device scalar by reference in the captured graph.
        self.lr = torch.tensor(rate('fixed', 1), device=self.data[0].device)
        self.optim.param_groups[0]['lr'] = self.lr
        super().capture()

    def set_rate(self, value):
        if self.stream is None:
            self.optim.param_groups[0]['lr'] = value
        else:
            with torch.cuda.stream(self.stream):
                self.lr.fill_(value)


@torch.inference_mode()
def measure(fit, batches):
    """Retain exact success masks to replay paired and exposure contrasts."""
    fit.net.eval()
    masks, losses = {}, []
    for family, data in batches.items():
        logits = fit.net(fit.codec.events(data['fields']))
        losses.append(base.sequence_loss(logits, data['codes']))
        pred = base.canonical_ids(base.argmax(logits), logits.size(-1))
        exact = pred.eq(data['codes']).all(1)
        if family not in base.REGRESSION:
            exact = exact.view(-1, 2).all(1)
        masks[family] = ''.join(map(str, exact.int().tolist()))
    fit.net.train()
    nll = torch.stack(losses).double().mean().item()
    if not math.isfinite(nll):
        raise FloatingPointError('validation loss')
    return dict(masks=masks, nll=nll)


def fingerprint(net):
    return {k: base.digest(t.cpu().contiguous().numpy().tobytes()) for k,t in net.state_dict().items()}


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
    pins, train, validation = base.inputs(folder, len(manifest['labels']), 'cuda')
    dest.mkdir(exist_ok=False)
    fits = {f'{arm}-{s}': Scheduled(base.System('categorical', s, manifest, None), train)
            for arm in ARMS for s in base.SEEDS}
    report = dict(hardware=torch.cuda.get_device_name(), vram=torch.cuda.get_device_properties(0).total_memory,
                  torch=str(torch.__version__), cuda=torch.version.cuda, panels=pins,
                  initial={k: fingerprint(f.net) for k, f in fits.items()}, traces={k: [] for k in fits})
    for step in range(1, N+1):
        for name, fit in fits.items():
            if step % 1000 == 1:
                fit.set_rate(rate(name.split('-')[0], step))
            fit.tick((step-1) % base.STEPS)
        if step % 1000:
            continue
        metrics = {k: f.check(step) for k, f in fits.items()}
        for name, fit in fits.items():
            if fit.lr.item() != torch.tensor(rate(name.split('-')[0], step)).item():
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
        if step <= PREFIX+INTERVAL:
            for s in base.SEEDS:
                equal = fingerprint(fits[f'fixed-{s}'].net) == fingerprint(fits[f'decay-{s}'].net)
                if equal != (step <= PREFIX):
                    raise ValueError('paired schedule did not match then diverge')
        report.update(seconds=time.monotonic()-start, peak_bytes=torch.cuda.max_memory_allocated())
        (dest/'fit.json').write_text(json.dumps(report, allow_nan=False)+'\n')
        print(step, round(report['seconds'], 1), flush=True)


if __name__ == '__main__':
    run(*map(Path, sys.argv[1:]))
