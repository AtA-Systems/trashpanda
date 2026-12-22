"""W3 full-block evaluation. The caller configures W2 deterministic FP32 math."""
import time

import numpy as np
import torch
from torch.nn import functional as F

from scripts import ms5ew2_gpu as gpu

WIDTH = 1024
# family, components, requests per alias (four aliases per component)
LAYOUT = (('same_object', 32, 4768), ('same_color', 32, 4768),
          ('absent', 32, 4032), ('bare', 8, 13))


def _loss(outputs, grid, expected):
    action, pointer, answer = outputs
    call = expected[:, 0]
    # Query positions always exist, including on Finish and all-zero tail lanes.
    # Never reduce an empty match set or use a returned (possibly faulty) key.
    same = grid.flatten(1)[:, None] == grid[:, 7, 2:4, None]
    args = (pointer.logsumexp(-1) - pointer.masked_fill(~same, -torch.inf).logsumexp(-1)).mean(1)
    target = torch.stack((expected[:, 5], torch.ones_like(call)), 1)
    terminal = F.cross_entropy(answer[:, :2].transpose(1, 2), target, reduction='none').mean(1)
    return F.cross_entropy(action, call, reduction='none') + torch.where(call.bool(), args, terminal)


def _step(net, x, params, control):
    x = x.long()
    grid = x[:, :64].reshape(-1, 8, 8)
    initial = torch.zeros_like(x[:, :4])
    outputs = gpu.logits(net, grid, initial, params[0])
    first, finite = gpu.propose(outputs, grid)
    action = gpu.reference(grid, initial, params) if control else first
    code = gpu.status(action, params[1], False)
    dispatch = (code == 4) & x[:, 75].bool()
    state = gpu.source(action, dispatch, x[:, 64:75])
    returned = grid * dispatch[:, None, None]
    second, finite2 = gpu.propose(gpu.logits(net, returned, state, params[0]), returned)
    final = gpu.reference(returned, state, params) if control else second
    end = gpu.status(final, params[1], True)
    trace = torch.cat((first, action, code[:, None], state, second * dispatch[:, None],
                       final * dispatch[:, None], (end * dispatch)[:, None],
                       (finite & finite2)[:, None]), 1).byte()
    loss = None if control else _loss(outputs, grid, x[:, 76:82])
    return trace, loss


class _Lane:
    def __init__(self, net, stream, params, control):
        self.net, self.stream, self.params = net, stream, params
        self.control = control
        self.x = torch.zeros((WIDTH, 82), device=params[0].device, dtype=torch.uint8)
        self.graph = torch.cuda.CUDAGraph()

    def run(self):
        return _step(self.net, self.x, self.params, self.control)


# Only the repeated actual-validation path is cached. Graphs read parameters in
# place, not snapshots. Keep their owners alive and invalidate on storage changes.
_cache = None
last_timing = {}


def _lanes(models, streams, meta, control, device):
    global _cache
    key = (repr(meta), tuple((k, id(m), id(streams[k]), tuple(p.data_ptr() for p in m.parameters()))
                             for k, m in models.items()))
    if not control and _cache is not None and _cache[0] == key:
        return _cache[1]
    params = gpu.constants(meta, device)
    lanes = {k: _Lane(m, streams[k], params, control) for k, m in models.items()}
    torch.cuda.synchronize(device)
    for _ in range(3):
        for lane in lanes.values():
            with torch.cuda.stream(lane.stream):
                lane.run()
    torch.cuda.synchronize(device)
    for lane in lanes.values():
        with torch.cuda.graph(lane.graph, stream=lane.stream):
            lane.trace, lane.loss = lane.run()
    if not control:
        _cache = key, lanes
    return lanes


@torch.no_grad()
def evaluate(models, streams, data, meta, control=False):
    """Run every request, including duplicates. Synchronize only at block boundaries."""
    return _evaluate(models, streams, data, meta, (control,))[0]


@torch.no_grad()
def evaluate_pair(models, streams, data, meta):
    """Preflight only: immutable weights shared by independent actual/control lanes."""
    return _evaluate(models, streams, data, meta, (False, True))


def _evaluate(models, streams, data, meta, modes):
    global last_timing
    start = time.monotonic()
    model = next(iter(models.values()))
    device = next(model.parameters()).device
    n = len(data['inputs'])
    size = ((n + WIDTH - 1) // WIDTH) * WIDTH
    lanes = {}
    for control in modes:
        private = ({k: torch.cuda.Stream(device=device) for k in models}
                   if control and len(modes) == 2 else streams)
        for k, lane in _lanes(models, private, meta, control, device).items():
            lanes[control, k] = lane
    packed = torch.zeros((size, 82), dtype=torch.uint8, device=device)
    packed[:n, :75].copy_(data['inputs'])
    packed[:n, 75] = 1
    if False in modes:
        packed[:n, 76:].copy_(data['expected'])
    traces = {k: torch.empty((size, 39), device=device, dtype=torch.uint8) for k in lanes}
    losses = {k: None if lane.control else torch.empty(size, device=device) for k, lane in lanes.items()}
    epoch = torch.cuda.Event(enable_timing=True)
    events = {k: (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for k in lanes}
    torch.cuda.synchronize(device)
    epoch.record()
    for k, lane in lanes.items():
        lane.stream.wait_event(epoch)
        events[k][0].record(lane.stream)
    for i in range(0, size, WIDTH):
        sl = slice(i, i + WIDTH)
        for k, lane in lanes.items():
            with torch.cuda.stream(lane.stream):
                lane.x.copy_(packed[sl], non_blocking=True)
                lane.graph.replay()
                traces[k][sl].copy_(lane.trace, non_blocking=True)
                if not lane.control:
                    losses[k][sl].copy_(lane.loss, non_blocking=True)
    for k, lane in lanes.items():
        events[k][1].record(lane.stream)
    torch.cuda.synchronize(device)
    timing = {}
    for k, lane in lanes.items():
        a, b = events[k]
        label = ('control-' if lane.control else 'actual-') + k[1]
        timing[label] = dict(start_ms=epoch.elapsed_time(a), stop_ms=epoch.elapsed_time(b),
                             elapsed_ms=a.elapsed_time(b))
        traces[k] = traces[k][:n].cpu()
        if not lane.control:
            values = losses[k][:n].cpu().numpy()
            losses[k] = float(values[data['unique'].numpy()].mean(dtype=np.float64))
    starts = [v['start_ms'] for v in timing.values()]
    stops = [v['stop_ms'] for v in timing.values()]
    seconds = time.monotonic() - start
    # Intersection of stream intervals, not a claim of simultaneous kernel residency.
    last_timing = dict(lanes=timing, seconds=seconds, span_ms=max(stops) - min(starts),
                       overlap_ms=max(0., min(stops) - max(starts)))
    return tuple(({k: traces[mode, k] for k in models}, {k: losses[mode, k] for k in models},
                  seconds) for mode in modes)


def score(trace, data):
    """Score the executed path (columns 8 and 29), not shadow proposals."""
    n = sum(count * 4 * rows for _, count, rows in LAYOUT)
    gpu.require(trace.shape == (n, 39) and trace.dtype == torch.uint8, 'trace layout')
    t = np.ascontiguousarray(trace.numpy().T)
    gold = np.ascontiguousarray(data['expected'].numpy().T)
    query = data['inputs'].numpy()[:, 58:60].T.copy()
    edits = data['edit'].numpy()
    call = gold[0] == 1
    dispatched = t[16] == 4
    correct_args = (t[9] == query[0]) & (t[10] == query[1])
    state = (t[17:21] == gold[1:5]).all(0)
    # A Finish must have exactly the target then END. Ignore suffix semantics,
    # but validate the entire payload. Require canonical unused fields and turns.
    second = ((t[29:32] == 0).all(0) & (t[32] == gold[5]) & (t[33] == 1)
              & (t[34:37] < 118).all(0) & (t[37] == 0))
    lookup = ((t[8] == 1) & correct_args & (t[11:16] == 0).all(0) & dispatched
              & ((t[17] == 1) | (t[17] == 2)) & second)
    finish = ((t[8:11] == 0).all(0) & (t[11] == gold[5]) & (t[12] == 1)
              & (t[13:16] < 118).all(0) & (t[16:38] == 0).all(0))
    ok = (t[38] == 1) & state & np.where(call, lookup, finish)
    groups, c_groups, by_edit = [], [], {}
    start = 0
    for family, count, rows in LAYOUT:
        end = start + count * 4 * rows
        passed, letters = ok[start:end], edits[start:end]
        groups.append(passed.reshape(count, -1).all(1).tolist())
        if family != 'bare':
            c = letters == ord('C')
            gpu.require(c.reshape(count, -1).any(1).all(), 'missing C')
            c_groups.append((passed | ~c).reshape(count, -1).all(1).tolist())
        totals = np.bincount(letters, minlength=256)
        successes = np.bincount(letters[passed], minlength=256)
        by_edit[family] = {chr(i): dict(correct=int(successes[i]), total=int(totals[i]))
                           for i in np.flatnonzero(totals)}
        start = end
    num = np.count_nonzero
    charges = num(dispatched)
    errors = {label: num((t[16] == code) | (dispatched & (t[37] == code)))
              for code, label in enumerate(('invalid_answer', 'invalid_lookup', 'repeated_lookup'), 1)}
    errors['nonfinite'] = num(t[38] != 1)
    actions = dict(first_correct=num(t[8] == gold[0]), first_lookup=num(t[8] == 1),
                   required_lookup=num(call), conditional_lookup=num(call & (t[8] == 1)),
                   arguments_correct=num(call & (t[8] == 1) & correct_args),
                   returned_lookup=num(dispatched & (t[29] == 1)),
                   hits=num(t[17] == 1), misses=num(t[17] == 2))
    costs = dict(core_calls=n + charges, lookups=charges,
                 physical_lanes=2 * WIDTH * ((n + WIDTH - 1) // WIDTH))
    return dict(counts=list(map(sum, groups)), groups=groups, c_counts=list(map(sum, c_groups)),
                c_groups=c_groups, correct=num(ok), errors=errors, actions=actions,
                costs=costs, by_edit=by_edit)
