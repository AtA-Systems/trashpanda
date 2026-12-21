"""One 16A cohort. Each fit owns a stream, graph, weights and optimizer."""
from copy import deepcopy
import gc
import torch

from s16_core import loss, make_core

# CPU FlopCounterMode, math SDPA, 16 presentations, forward + backward of loss.
# Excludes frozen slot preparation, optimizer and validation.
FLOPS = {64: 3302250496, 128: 11536560128, 256: 42802683904,
         512: 164524949504, 1024: 644729552896}
TARGET = 10000
MATCH = {w: TARGET * FLOPS[64] // cost for w, cost in FLOPS.items()}
PARENTS = (13100, 13101, 13102)


def inputs(anchor, data):
    return anchor.project(data[:, :192].reshape(-1, 32, 6)), data[:, 192], data[:, 193:]


class Fit:
    def __init__(self, parent, width, anchor, micro, device='cuda'):
        self.parent, self.width, self.anchor, self.micro = parent, width, anchor, micro
        self.key = f'{parent}-{width}'
        self.seed = 1600000 + 100 * (parent - PARENTS[0]) + list(FLOPS).index(width)
        self.core, self.head = make_core(width, self.seed, device)
        self.params = [*self.core.parameters(), *self.head.parameters()]
        gpu = torch.device(device).type == 'cuda'
        self.stream = torch.cuda.Stream() if gpu else None
        self.opt = torch.optim.AdamW(self.params, lr=.0003, weight_decay=.01,
                                     capturable=gpu, fused=gpu)
        self.buffer = torch.empty((16, 201), device=device, dtype=torch.long)
        self.total = torch.zeros(2, device=device)
        self.graph = None
        self.matched = None

    def update(self):
        self.opt.zero_grad(set_to_none=True)
        value = self.total.new_zeros(())
        for chunk in self.buffer.split(self.micro):
            v = loss(self.core, self.head, self.anchor, *inputs(self.anchor, chunk)) * (len(chunk) / 16)
            v.backward()
            value.add_(v.detach())
        norm = torch.nn.utils.clip_grad_norm_(self.params, 1., foreach=True)
        self.opt.step()
        self.total.add_(torch.stack((value, norm)))

    @torch.no_grad()
    def reset(self):
        # Preserve addresses captured by the CUDA graph, including optimizer buffers.
        for dst, src in zip((self.core, self.head), make_core(self.width, self.seed, 'cpu')):
            dst.load_state_dict(src.state_dict())
        for state in self.opt.state.values():
            for t in state.values():
                t.zero_()
        self.total.zero_()

    def warm(self, dummy, capture):
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            self.buffer.copy_(dummy)
            for _ in range(2):
                self.update()
        self.stream.synchronize()
        if capture:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.stream):
                self.update()
        self.reset()

    def snapshot(self, training=True):
        data = dict(key=self.key, seed=self.seed, micro=self.micro, core=self.core.state_dict(),
                    head=self.head.state_dict(), matched=self.matched)
        if training:
            data['optim'] = self.opt.state_dict()
        return data

    @torch.no_grad()
    def restore(self, state):
        if (state['key'], state['seed'], state['micro']) != (self.key, self.seed, self.micro):
            raise ValueError('wrong fit')
        self.core.load_state_dict(state['core'])
        self.head.load_state_dict(state['head'])
        self.matched = state['matched']
        # Do not replace any graph-captured optimizer tensors.
        existing = self.opt.state_dict()
        if existing['param_groups'] != state['optim']['param_groups'] or existing['state'].keys() != state['optim']['state'].keys():
            raise ValueError('optimizer mismatch')
        for idx, stats in existing['state'].items():
            for k, t in stats.items():
                t.copy_(state['optim']['state'][idx][k])
        self.total.zero_()


def advance(fits, batches):
    # Only per-stream dependencies inside the block. Keep all source data alive
    # until every stream has consumed its final batch.
    torch.cuda.synchronize()
    for batch in batches.unbind():
        for f in fits:
            with torch.cuda.stream(f.stream):
                f.buffer.copy_(batch)
                if f.graph is None:
                    f.update()
                else:
                    f.graph.replay()
    torch.cuda.synchronize()
    if not torch.stack([f.total for f in fits]).isfinite().all():
        raise FloatingPointError('non-finite objective or gradient')


def pilot(anchors, dummy):
    errors = []
    for micro in (16, 8, 4, 2, 1):
        for capture in (True, False):
            fits = []
            try:
                torch.cuda.reset_peak_memory_stats()
                for w in reversed(FLOPS):
                    for p in PARENTS:
                        fits.append(Fit(p, w, anchors[p], micro))
                        fits[-1].warm(dummy, capture)
                advance(fits, dummy[None])
                # Disposable continuation test, also used for the Drive pilot.
                probe = fits[-1]
                state = deepcopy(probe.snapshot())
                advance([probe], dummy[None])
                gold = deepcopy(probe.core.state_dict())
                probe.restore(state)
                advance([probe], dummy[None])
                if not all(torch.equal(t, gold[k]) for k, t in probe.core.state_dict().items()):
                    raise ValueError('pilot next-step mismatch')
                for fit in fits:
                    fit.reset()
                torch.cuda.synchronize()
                return fits, state, dict(micro=micro, graphs=capture, errors=errors,
                    allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
            except RuntimeError as exc:
                oom = isinstance(exc, torch.cuda.OutOfMemoryError)
                if not oom and not capture:
                    raise
                errors.append([micro, capture, str(exc)[:240]])
            fits.clear()
            gc.collect()
            torch.cuda.empty_cache()
            if oom:
                break
    raise RuntimeError(f'cannot fit full cohort: {errors}')
