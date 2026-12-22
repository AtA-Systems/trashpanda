"""MS5E.W3 fixed-work parallel training. No data generation, evaluation or I/O."""
import copy
import math
import time

import torch
from torch.nn import functional as F

if __package__:
    from .ms5ew2_gpu import constants, logits
else:
    from ms5ew2_gpu import constants, logits


def rate(step):
    """C.2 decay: one LR per 1,000 updates, one-based."""
    if not 1 <= step <= 200_000:
        raise ValueError('update out of range')
    if step <= 50_000:
        return .0006
    phase = ((step - 50_000 + 999) // 1000) / 150
    return .00006 + .00027 * (1 + math.cos(math.pi * phase))


def losses(outputs, rows):
    """Per-transition NLL. Both query IDs are present even on Finish rows."""
    action, positions, answer = outputs
    call = rows[:, 68]
    matches = rows[:, None, :64] == rows[:, 69:71, None]
    # Marginalize repeated occurrences, not position CE or a hard pointer.
    arguments = (positions.logsumexp(-1) - positions.masked_fill(~matches, -torch.inf).logsumexp(-1)).mean(1)
    targets = torch.stack((rows[:, 71], torch.ones_like(call)), 1)
    finish = F.cross_entropy(answer[:, :2].flatten(0, 1), targets.flatten(), reduction='none').view(-1, 2).mean(1)
    return F.cross_entropy(action, call, reduction='none') + torch.where(call.bool(), arguments, finish)


class _Lane:
    def __init__(self, net, stream, data, table):
        self.net, self.stream, self.data, self.table = net, stream, data, table
        self.index = torch.zeros(1, dtype=torch.long, device=data.device)
        self.total = torch.zeros(2, dtype=torch.float64, device=data.device)
        self.lr = torch.tensor(rate(1), device=data.device, dtype=torch.float32)
        self.optim = torch.optim.AdamW(net.parameters(), lr=self.lr, betas=(.9, .999), eps=1e-8,
                                       weight_decay=.01, fused=data.is_cuda, capturable=data.is_cuda)
        # Allocate outside capture: a captured lazy initialization would zero
        # the moments on *every* replay. No optimizer step on live parameters.
        for p in net.parameters():
            self.optim.state[p] = dict(step=torch.zeros((), device=data.device, dtype=torch.float32),
                                       exp_avg=torch.zeros_like(p), exp_avg_sq=torch.zeros_like(p))

    def update(self):
        rows = self.data.index_select(0, self.index)[0].long()
        self.optim.zero_grad(set_to_none=True)
        outputs = logits(self.net, rows[:, :64].reshape(-1, 8, 8), rows[:, 64:68], self.table)
        loss = losses(outputs, rows).mean()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1., foreach=False)
        self.optim.step()
        self.total.add_(torch.stack((loss.detach(), norm)))
        self.index.add_(1)

    def capture(self):
        with torch.cuda.stream(self.stream):
            dummy = _Lane(copy.deepcopy(self.net), self.stream, self.data, self.table)
            for _ in range(min(3, len(self.data))):
                dummy.update()
        self.stream.synchronize()
        del dummy
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.stream):
            self.update()
        self.start, self.stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        self.check(0)

    @torch.no_grad()
    def check(self, step):
        states = list(self.optim.state.values())
        if self.index.item() != step or not torch.stack([s['step'] for s in states]).eq(step).all():
            raise ValueError('optimizer or practice cursor drift')
        if self.lr.item() != torch.tensor(rate(max(step, 1)), dtype=torch.float32).item():
            raise ValueError('learning rate drift')
        values = list(self.net.parameters())
        values.extend(s[k] for s in states for k in ('exp_avg', 'exp_avg_sq'))
        if not torch.isfinite(torch.cat([v.flatten() for v in values])).all() or not torch.isfinite(self.total).all():
            raise FloatingPointError('nonfinite model, optimizer, loss or gradient norm')


class ParallelFit:
    """One graph per private stream; CPU eager path for tiny synthetic tests."""
    def __init__(self, models, streams, train, meta, *, _eager=False):
        if (not models or models.keys() != streams.keys() or train.device.type != 'cpu'
                or train.dtype != torch.uint8 or train.shape[1:] != (24, 72) or train.ndim != 3
                or not 0 < len(train) <= 200_000):
            raise ValueError('invalid lanes or practice tensor')
        params = [p for net in models.values() for p in net.parameters()]
        device = params[0].device
        self.cuda = device.type == 'cuda'
        if (any(not net.training for net in models.values()) or not torch.is_grad_enabled()
                or any(not p.requires_grad or p.dtype != torch.float32 or p.device != device for p in params)
                or len({p.untyped_storage().data_ptr() for p in params}) != len(params)):
            raise ValueError('expected independent trainable FP32 starts')
        if self.cuda and (len(set(streams.values())) != len(models) or any(
                s.device != device or s == torch.cuda.default_stream(device) for s in streams.values())):
            raise ValueError('expected private streams')
        self.step, self.limit, self.eager = 0, len(train), _eager or not self.cuda
        data = train.to(device)
        table = constants(meta, device)[0]
        self.lanes = {k: _Lane(net, streams[k], data, table) for k, net in models.items()}
        if not self.eager:
            torch.cuda.synchronize(device)
            for lane in self.lanes.values():
                lane.capture()

    def advance(self, begin, end):
        if begin != self.step or not 0 <= begin < end <= self.limit:
            raise ValueError('noncontiguous or out-of-range advance')
        if any(not lane.net.training for lane in self.lanes.values()):
            raise ValueError('restore training mode before advancing')
        start = time.perf_counter()
        durations = {}
        if self.cuda:
            origin = torch.cuda.Event(enable_timing=True)
            origin.record()
        # Bound launch skew even when the host hits CUDA queue backpressure.
        for first in range(begin, end, 8):
            last = min(first + 8, end)
            for k, lane in self.lanes.items():
                t = time.perf_counter()
                with torch.cuda.stream(lane.stream):
                    if first == begin:
                        if self.cuda:
                            lane.stream.wait_event(origin)
                        if not self.eager:
                            lane.start.record()
                        lane.total.zero_()
                    for i in range(first, last):
                        if i == begin or i % 1000 == 0:
                            lane.lr.fill_(rate(i + 1))
                        if self.eager:
                            lane.update()
                        else:
                            lane.graph.replay()
                    if last == end and not self.eager:
                        lane.stop.record()
                durations[k] = durations.get(k, 0.) + time.perf_counter() - t
        if self.cuda:
            for lane in self.lanes.values():
                lane.stream.synchronize()
        overlap = None
        if not self.eager:
            durations = {k: lane.start.elapsed_time(lane.stop) / 1000 for k, lane in self.lanes.items()}
            # Event-span overlap, not an estimate of simultaneous SM occupancy.
            span = (max(origin.elapsed_time(l.stop) for l in self.lanes.values())
                    - min(origin.elapsed_time(l.start) for l in self.lanes.values())) / 1000
            overlap = sum(durations.values()) / span
        seeds = {}
        for k, lane in self.lanes.items():
            lane.check(end)
            loss, norm = (lane.total / (end - begin)).tolist()
            seeds[k] = dict(step=end, loss=loss, grad_norm=norm, lr=lane.lr.item(), seconds=durations[k])
        self.step = end
        return dict(begin=begin, end=end, updates=end-begin, seconds=time.perf_counter()-start,
                    finite=True, overlap=overlap, seeds=seeds)

    def state_dict(self):
        """Pair with caller's model snapshots at the same boundary."""
        return dict(step=self.step, optimizers={k: copy.deepcopy(l.optim.state_dict()) for k, l in self.lanes.items()})

    @torch.no_grad()
    def load_state_dict(self, state):
        step, saved = state['step'], state['optimizers']
        if type(step) is not int or not 0 <= step <= self.limit or saved.keys() != self.lanes.keys():
            raise ValueError('invalid optimizer boundary')
        for k, lane in self.lanes.items():
            # Never replace tensors whose addresses are baked into a graph.
            current = lane.optim.state_dict()
            old, = saved[k]['param_groups']
            group, = current['param_groups']
            if any(old[name] != v for name, v in group.items() if name != 'lr'):
                raise ValueError('optimizer configuration drift')
            lane.lr.copy_(old['lr'])
            for i, buffers in current['state'].items():
                for name, dst in buffers.items():
                    src = saved[k]['state'][i][name]
                    if dst.shape != src.shape or dst.dtype != src.dtype:
                        raise ValueError('invalid optimizer buffer')
                    dst.copy_(src)
            lane.index.fill_(step)
            lane.total.zero_()
            lane.check(step)
        self.step = step


def _compare(a, b):
    for key, lane in a.lanes.items():
        other = b.lanes[key]
        def tensors(l):
            yield from l.net.state_dict().values()
            yield l.total
            for state in l.optim.state.values():
                yield from state.values()
        if not all(torch.equal(x, y) for x, y in zip(tensors(lane), tensors(other), strict=True)):
            raise ValueError(f'optimizer parity failed: {key}')


def probe(models, streams, train, meta):
    """Disposable eager/replay and fresh-graph restore checks, then timed replay."""
    def copies():
        return {k: copy.deepcopy(net).train().requires_grad_(True) for k, net in models.items()}

    initial = {k: copy.deepcopy(net.state_dict()) for k, net in models.items()}
    graph = ParallelFit(copies(), streams, train[:2], meta)
    eager = ParallelFit(copies(), streams, train[:2], meta, _eager=True)
    graph.advance(0, 1)
    eager.advance(0, 1)
    _compare(graph, eager)
    resumed = ParallelFit(copies(), streams, train[:2], meta)
    for k, lane in resumed.lanes.items():
        lane.net.load_state_dict(graph.lanes[k].net.state_dict())
    resumed.load_state_dict(graph.state_dict())
    for fit in (graph, eager, resumed):
        fit.advance(1, 2)
    _compare(graph, eager)
    _compare(graph, resumed)
    del graph, eager, resumed, fit, lane
    timed = ParallelFit(copies(), streams, train[:1000], meta)
    result = timed.advance(0, 1000)
    for k, net in models.items():
        if any(not torch.equal(v, initial[k][name]) for name, v in net.state_dict().items()):
            raise ValueError('probe modified original model')
    return dict(result, eager_exact=True, restore_exact=True, unchanged=True)
