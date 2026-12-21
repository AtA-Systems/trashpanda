"""One independent 18Z fit per stream. Call bench_s18z.setup() in the runner."""
import math

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils._pytree import tree_map

from scripts.bench_s18z import Direct, SHAPES as _SHAPES, dummy
from scripts.s18b_model import _padding
from scripts.s18b2_route import route

SHAPES = dict(zip('SWD', _SHAPES, strict=True))
WARMUP = 500


def _features(model, tokens, query):
    pad = _padding(tokens.ne(0))
    x = model.token(tokens) + model.position.weight[:tokens.shape[1]]
    prompts = model.prompts.weight[-8:] if query else model.prompts.weight[:-8]
    with sdpa_kernel(SDPBackend.MATH):
        for block in model.blocks:
            x = block(x, src_key_padding_mask=pad)
        read = model.read(prompts.expand(len(tokens), -1, -1), x, memory_key_padding_mask=pad)
    return x, read


def predict(model, tokens, query):
    """Direct field logits, skipping the auxiliary and routing heads."""
    _, read = _features(model, tokens, query)
    return model.direct(read).unflatten(1, (-1, 8))


class Reader(Direct):
    """Full direct-arm evaluation interface with width-dependent pointer scale."""
    def forward(self, tokens, query, hard=False):
        x, read = _features(self, tokens, query)
        start_logits = self.start(x).squeeze(-1)
        unit_logits = self.unit(x).unflatten(-1, (8, 118))
        starts, units = start_logits.sigmoid(), unit_logits.softmax(-1)
        scores = self.pointer(read) @ self.key(x).transpose(1, 2) / (x.shape[-1] ** .5)
        link_logits = torch.cat((scores, self.special(read)), -1).unflatten(1, (-1, 8))
        _, links = route(tokens, units, starts, link_logits, plus=2, query=query, hard=hard)
        fields = self.direct(read).unflatten(1, (-1, 8)).softmax(-1)
        return dict(fields=fields, links=links, starts=starts, units=units,
                    start_logits=start_logits, unit_logits=unit_logits, link_logits=link_logits)


def _cpu(x):
    return x.detach().to('cpu', copy=True) if isinstance(x, torch.Tensor) else x


class Fit:
    def __init__(self, shape, seed, peak, device='cuda', *, _state=None):
        if not math.isfinite(peak) or peak <= 0:
            raise ValueError('expected a finite positive peak')
        self.shape, self.seed, self.peak = shape, seed, float(peak)
        self.step = self.halvings = self._pending = 0
        self.model = Direct(*SHAPES[shape], seed).to(device)
        self.device = next(self.model.parameters()).device
        cuda = self.device.type == 'cuda'
        self.stream = torch.cuda.Stream(device=self.device) if cuda else None
        self._metrics = torch.zeros(3, dtype=torch.float64, device=self.device)
        self._lr = torch.zeros((), device=self.device)
        self._rate = torch.full_like(self._lr, self.peak)
        self._cursor = torch.zeros_like(self._lr)
        self.optim = torch.optim.AdamW(self.model.parameters(), foreach=False, capturable=cuda,
                                       lr=self._lr if cuda else self.peak)
        if cuda:
            self._warm()
        if _state is not None:
            self.step, self.halvings = _state['step'], _state['halvings']
            self.model.load_state_dict(_state['model'])
            saved = tree_map(_cpu, _state['optim'])
            group = saved['param_groups'][0]
            group.update(capturable=cuda, lr=float(group['lr']))
            # A fresh CPU checkpoint has no Adam buffers yet. CUDA capture
            # requires the already allocated, zeroed buffers in that case.
            if cuda and not saved['state'] and self.step == 0:
                saved['state'] = self.optim.state_dict()['state']
            self.optim.load_state_dict(saved)
            self._cursor.fill_(self.step)
            self._rate.fill_(self.peak * .5 ** self.halvings)
            if cuda:
                self._lr.fill_(group['lr'])
                self.optim.param_groups[0]['lr'] = self._lr
            self.flush()
        if cuda:
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph, stream=self.stream):
                self._update(self._static)

    def _warm(self):
        # Allocate Adam state and warm kernels on sacrificial inputs. Keep tensor
        # addresses stable and remove every warmup effect before capture.
        initial = tree_map(_cpu, self.model.state_dict())
        self._static = dummy(0, self.device)
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(self.stream):
            for _ in range(3):
                self._update(self._static)
        self.stream.synchronize()
        self.model.load_state_dict(initial)
        self.optim.zero_grad(set_to_none=True)
        for state in self.optim.state.values():
            for tensor in state.values():
                tensor.zero_()
        self._metrics.zero_()
        self._cursor.zero_()
        self._lr.zero_()

    def _update(self, batch):
        if self.stream is not None:
            self._cursor.add_(1)
            self._lr.copy_(self._cursor).clamp_max_(WARMUP).div_(WARMUP).mul_(self._rate)
        else:
            rate = self.peak * .5 ** self.halvings
            self.optim.param_groups[0]['lr'] = rate * min(1., (self.step + 1) / WARMUP)
        self.optim.zero_grad(set_to_none=True)
        with sdpa_kernel(SDPBackend.MATH):
            loss = self.model(batch)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1., foreach=False)
        self.optim.step()
        self._metrics.add_(torch.stack((loss.detach(), norm, norm > 1.)))

    def tick(self, batch):
        if self.stream is None:
            self._update(batch)
        else:
            self.stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(self.stream):
                for target, source in zip(self._static, batch, strict=True):
                    for dst, src in zip(target, source, strict=True):
                        if dst.shape != src.shape or dst.dtype != src.dtype or dst.device != src.device:
                            raise ValueError('expected device batch matching bench_s18z.dummy')
                        dst.copy_(src)
                        src.record_stream(self.stream)
                self._graph.replay()
        self.step += 1
        self._pending += 1

    def join(self):
        if self.stream is not None:
            torch.cuda.current_stream(self.device).wait_stream(self.stream)

    @torch.no_grad()
    def flush(self):
        """Synchronize, check resident state, and drain this reporting window."""
        self.join()
        values = list(self.model.parameters())
        steps = []
        for state in self.optim.state.values():
            steps.append(state['step'])
            values.extend((state['exp_avg'], state['exp_avg_sq']))
        flat = torch.cat([t.view(-1) for t in values])
        finite = torch.isfinite(flat).all() & torch.isfinite(self._metrics).all()
        if self.stream is not None:
            steps.append(self._cursor)
            finite &= torch.isfinite(self._lr) & torch.isfinite(self._rate)
        elif not math.isfinite(self.optim.param_groups[0]['lr']):
            raise FloatingPointError('nonfinite learning rate')
        if steps:
            cursors = torch.stack(steps)
            finite &= torch.isfinite(cursors).all()
        if not finite.item():
            raise FloatingPointError('nonfinite training metrics or state')
        if self.step and len(self.optim.state) != len(self.optim.param_groups[0]['params']):
            raise ValueError('incomplete optimizer state')
        if steps and not cursors.eq(self.step).all().item():
            raise ValueError('optimizer cursor mismatch')
        means = (self._metrics / max(1, self._pending)).tolist()
        self._metrics.zero_()
        self._pending = 0
        return dict(zip(('loss', 'grad_norm', 'clip_frac'), means, strict=True))

    def halve(self):
        self.halvings += 1
        if self.stream is not None:
            with torch.cuda.stream(self.stream):
                self._rate.mul_(.5)

    def state(self):
        if self._pending:
            raise ValueError('flush before checkpointing')
        self.join()
        return dict(shape=self.shape, seed=self.seed, peak=self.peak, step=self.step,
                    halvings=self.halvings, model=tree_map(_cpu, self.model.state_dict()),
                    optim=tree_map(_cpu, self.optim.state_dict()))

    @classmethod
    def restore(cls, state, device='cuda'):
        return cls(state['shape'], state['seed'], state['peak'], device, _state=state)
