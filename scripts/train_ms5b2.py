"""Matched B/C encoder refits. Only passage/query token IDs and direct field targets enter a fit."""
import argparse
import json
import os
from pathlib import Path
import time

import torch

from .run_ms5a import MANIFEST, fingerprint
from .s18b_prepare import LANGS, digest
from .s18b_schema import SEEDS
from .s18b_system import System, field_loss, predict_fields

STEPS = 5000


def initial(seed, lang, manifest):
    # Match the original seed-specific language initialization, not its fitted state.
    return System('categorical', seed, manifest, None).parts['enc_'+lang]


def inputs(pack, manifest, device):
    if pack['info']['manifest'] != MANIFEST or set(pack['streams']) != {'B', 'C'}:
        raise ValueError('unexpected stream')
    streams = {}
    for arm, data in pack['streams'].items():
        if set(data) != {'fields', 'passage_en', 'passage_es', 'question_en', 'question_es'}:
            raise ValueError('expected only encoder training tensors')
        streams[arm] = {}
        for k, x in data.items():
            if (list(x.shape) != manifest['shapes'][k] or x.dtype != torch.int16
                    or digest(x.numpy().tobytes()) != pack['info']['hashes'][arm+'-'+k]):
                raise ValueError('invalid training tensor')
            streams[arm][k] = x.to(device=device, dtype=torch.long)
    return streams


class Fit:
    """An isolated optimizer and fixed-shape 18B field loss, optionally replayed on CUDA."""
    def __init__(self, net, data, lang):
        self.net = net.train()
        self.data = (data['passage_'+lang], data['question_'+lang], data['fields'])
        cuda = self.data[0].is_cuda
        self.optim = torch.optim.AdamW(net.parameters(), lr=.0006, capturable=cuda, fused=cuda)
        self.total = torch.zeros(2, device=self.data[0].device, dtype=torch.float64)
        self.stream = None
        if cuda:
            self.capture()

    def update(self, passage, question, fields):
        self.optim.zero_grad(set_to_none=True)
        loss = field_loss(predict_fields(self.net, passage, question), fields)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1., foreach=False)
        self.optim.step()
        self.total.add_(torch.stack((loss.detach(), norm)))

    def capture(self):
        # Allocate Adam buffers on dummy batches, reset everything before capture.
        original = {k: x.clone() for k, x in self.net.state_dict().items()}
        self.static = tuple(torch.full_like(x[0], 2) for x in self.data)
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for _ in range(3):
                self.update(*self.static)
        self.stream.synchronize()
        self.net.load_state_dict(original)
        for state in self.optim.state.values():
            for x in state.values():
                x.zero_()
        self.total.zero_()
        if any(not torch.equal(original[k], t) for k, t in self.net.state_dict().items()):
            raise ValueError('warmup mutated initialization')
        self.optim.zero_grad(set_to_none=True)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.stream):
            self.update(*self.static)
        torch.cuda.synchronize()
        self.check(0)

    def tick(self, index):
        if self.stream is None:
            self.update(*(x[index] for x in self.data))
        else:
            with torch.cuda.stream(self.stream):
                for dst, src in zip(self.static, self.data, strict=True):
                    dst.copy_(src[index])
                self.graph.replay()

    def check(self, step):
        if self.stream is not None:
            self.stream.synchronize()
        states = [self.optim.state[p] for p in self.net.parameters()]
        if not torch.stack([s['step'] for s in states]).eq(step).all():
            raise ValueError('optimizer step mismatch')
        tensors = [*self.net.parameters(), self.total]
        tensors.extend(s[k] for s in states for k in ('exp_avg', 'exp_avg_sq'))
        if not torch.stack([torch.isfinite(x).all() for x in tensors]).all():
            raise FloatingPointError('nonfinite state')
        return (self.total/step).tolist()


def run(folder, dest, device, seconds):
    start = time.monotonic()
    deadline = start + seconds
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    torch.backends.mha.set_fastpath_enabled(False)
    if device == 'cuda':
        if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
            raise ValueError('set CUBLAS_WORKSPACE_CONFIG=:4096:8 before launching')
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
    raw = (folder/'manifest.json').read_bytes()
    if digest(raw) != MANIFEST:
        raise ValueError('wrong tokenizer or schema manifest')
    manifest = json.loads(raw)
    pack = torch.load(folder/'train.pt', weights_only=True, map_location='cpu')
    data = inputs(pack, manifest, device)
    dest.mkdir(exist_ok=False)
    hardware = torch.cuda.get_device_name() if device == 'cuda' else 'CPU'
    report = dict(hardware=hardware, torch=str(torch.__version__), cuda=torch.version.cuda,
                  info=pack['info'], initial={}, windows={}, terminal={})
    fits = {}
    for seed in SEEDS:
        for lang in LANGS:
            for arm in ('B', 'C'):
                name = f'{arm}-{seed}-{lang}'
                model = initial(seed, lang, manifest)
                pin = digest(json.dumps(fingerprint(model), sort_keys=True).encode())
                if report['initial'].setdefault(name[2:], pin) != pin:
                    raise ValueError('unpaired initialization')
                fits[name] = Fit(model.to(device), data[arm], lang)

    print('ready', hardware, len(fits), flush=True)
    for i in range(STEPS):
        for fit in fits.values():
            fit.tick(i)
        if (i+1) % 250 == 0:
            metrics = {name: fit.check(i+1) for name, fit in fits.items()}
            report['windows'][i+1] = metrics
            print('step', i+1, round(time.monotonic()-start, 1), flush=True)
            if time.monotonic() > deadline:
                raise TimeoutError('fit cap')
    for name, fit in fits.items():
        file = dest/(name+'.pt')
        torch.save(fit.net.cpu().state_dict(), file)
        reread = torch.load(file, weights_only=True, map_location='cpu')
        if any(not torch.equal(reread[k], t) for k, t in fit.net.state_dict().items()):
            raise ValueError('terminal checkpoint verification failed')
        report['terminal'][name] = digest(file.read_bytes())
    report.update(seconds=time.monotonic()-start, steps=STEPS,
                  parameters=sum(p.numel() for p in model.parameters()),
                  peak_bytes=torch.cuda.max_memory_allocated() if device == 'cuda' else None)
    (dest/'fit.json').write_text(json.dumps(report, allow_nan=False)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('dest', type=Path)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--seconds', type=int, required=True)
    args = parser.parse_args()
    run(args.folder, args.dest, args.device, args.seconds)
