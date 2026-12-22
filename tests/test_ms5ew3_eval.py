"""Tiny synthetic CPU fixtures only; no W3 splits or locked starts."""
from contextlib import nullcontext
import json
import math
from types import SimpleNamespace

import torch

from scripts import ms5ew3_eval as ev


def test_loss_literal_id_mass_and_unused_targets():
    grid = torch.zeros(3, 8, 8, dtype=torch.long)
    grid[:2, 7, 2:4] = torch.tensor([4, 10])
    grid[0, 2, 2] = 4
    # Irrelevant return payload, local answer, all-zero padding.
    expected = torch.tensor([[1, 1, 6, 10, 20, 21], [0, 0, 0, 0, 0, 21], [0] * 6])
    outputs = torch.zeros(3, 2), torch.zeros(3, 2, 64), torch.zeros(3, 5, 118)
    actual = ev._loss(outputs, grid, expected)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual[:2], torch.tensor([math.log(2) + math.log(32 * 64) / 2,
                                                       math.log(2 * 118)]))


def test_wrong_valid_request_uses_literal_store_and_repeats(monkeypatch):
    params = ev.gpu.constants(dict(objects=[4, 5], colors=[10], positive=3,
                                   conflict=21, missing=22), 'cpu')
    x = torch.zeros(1, 82, dtype=torch.uint8)
    x[0, 58:60] = torch.tensor([4, 10])
    x[0, 2] = 5
    x[0, 64:76] = torch.tensor([5, 10, 20, 0, 0, 0, 4, 10, 5, 10, 19, 1])
    x[0, 76:] = torch.tensor([1, 1, 5, 10, 19, 22])
    seen = []

    def logits(net, grid, state, table):
        seen.append(state.tolist())
        p = torch.zeros(1, 2, 64)
        p[0, 0, 2] = p[0, 1, 59] = 10
        return torch.tensor([[0., 1.]]), p, torch.zeros(1, 5, 118)

    monkeypatch.setattr(ev.gpu, 'logits', logits)
    control, loss = ev._step(None, x, params, True)
    assert loss is None and control[0, :3].tolist() == [1, 5, 10]
    assert control[0, 8:11].tolist() == [1, 4, 10] and seen[-1] == [[1, 5, 10, 19]]
    monkeypatch.delattr(ev.gpu, 'reference')
    actual, loss = ev._step(None, x, params, False)
    assert seen[-1] == [[1, 5, 10, 20]] and loss.isfinite().all()
    assert actual[0, 16:21].tolist() == [4, 1, 5, 10, 20]
    assert actual[0, 37:].tolist() == [3, 1]
    assert torch.equal(actual[:, :8], actual[:, 8:16])
    assert torch.equal(actual[:, 21:29], actual[:, 29:37])


def test_components_and_exact_transport(monkeypatch):
    monkeypatch.setattr(ev, 'LAYOUT', tuple((name, 1, 1) for name, _, _ in ev.LAYOUT))
    x = torch.zeros(16, 75, dtype=torch.uint8)
    x[:, 58:60] = torch.tensor([4, 10])
    expected = torch.tensor([[1, 1, 5, 10, 20, 22], [1, 2, 0, 0, 0, 22],
                             [0, 0, 0, 0, 0, 22], [0, 0, 0, 0, 0, 22]], dtype=torch.uint8).repeat(4, 1)
    data = dict(inputs=x, expected=expected, edit=torch.tensor(list(b'CCAS' * 4), dtype=torch.uint8))
    t = torch.zeros(16, 39, dtype=torch.uint8)
    t[:, 38] = 1
    t[:, 17:21] = expected[:, 1:5]
    call = expected[:, 0].bool()
    t[call, 8:11] = torch.tensor([1, 4, 10], dtype=torch.uint8)
    t[call, 16] = 4
    t[call, 32:35] = t[~call, 11:14] = torch.tensor([22, 1, 117], dtype=torch.uint8)
    report = ev.score(t, data)
    assert report['correct'] == 16 and report['counts'] == [1] * 4
    assert report['costs'] == dict(lookups=8, core_calls=24, physical_lanes=2048)
    for row, col, bad in [(0, 18, 4), (1, 17, 0), (1, 20, 20), (0, 9, 5), (0, 16, 0),
                          (1, 29, 1), (0, 33, 22), (2, 13, 118), (2, 21, 1), (2, 38, 0)]:
        changed = t.clone()
        changed[row, col] = bad
        result = ev.score(changed, data)
        assert result['correct'] == 15 and result['counts'] == [0, 1, 1, 1]
        assert result['c_counts'] == [int(row == 2), 1, 1]
    t[5, 37] = 3
    t[12, 37] = 2
    result = ev.score(t, data)
    assert result['groups'] == [[True], [False], [True], [False]]
    assert result['errors']['repeated_lookup'] == result['errors']['invalid_lookup'] == 1


def test_pair_and_validation_replay_cpu_standins(monkeypatch):
    # Exercise scheduling, tail trimming, cache lifetime and loss selection without CUDA.
    class Event:
        tick = 0

        def __init__(self, enable_timing):
            assert enable_timing

        def record(self, stream=None):
            Event.tick += 1
            self.at = Event.tick

        def elapsed_time(self, end):
            return float(end.at - self.at)

    def stream(device=None):
        return SimpleNamespace(wait_event=lambda event: None)

    class Lane:
        def __init__(self, net, stream, params, control):
            self.net, self.stream, self.control = net, stream, control
            self.graph = SimpleNamespace(replay=self.run)
            self.x = torch.zeros(ev.WIDTH, 82, dtype=torch.uint8)

        def run(self):
            values = self.x[:, 0].float() + self.net.weight + 10 * self.control
            self.trace = values.byte()[:, None].expand(-1, 39)
            self.loss = None if self.control else values
            return self.trace, self.loss

    monkeypatch.setattr(ev, '_Lane', Lane)
    monkeypatch.setattr(ev, 'WIDTH', 2)
    monkeypatch.setattr(ev, '_cache', None)
    monkeypatch.setattr(ev, 'last_timing', {})
    monkeypatch.setattr(ev.gpu, 'constants', lambda meta, device: None)
    monkeypatch.setattr(ev.torch, 'cuda', SimpleNamespace(
        Event=Event, Stream=stream, stream=lambda s: nullcontext(),
        synchronize=lambda d: None, graph=lambda g, stream: nullcontext()))
    models = {}
    for i in range(3):
        net = torch.nn.Module()
        net.weight = torch.nn.Parameter(torch.tensor(float(i)), requires_grad=False)
        models[str(i)] = net.eval()
    streams = {k: stream() for k in models}
    data = dict(inputs=torch.zeros(3, 75, dtype=torch.uint8), expected=torch.zeros(3, 6),
                unique=torch.tensor([0, 2]))
    data['inputs'][:, 0] = torch.tensor([1, 1, 5])
    args = models, streams, data, {}
    actual, control = ev.evaluate_pair(*args)
    assert actual[2] == control[2] == ev.last_timing['seconds']
    assert len(ev.last_timing['lanes']) == 6 and ev.last_timing['overlap_ms'] > 0
    json.dumps(ev.last_timing)
    cache = ev._cache
    for mode, pair in enumerate((actual, control)):
        traces, losses, _ = ev.evaluate(*args, control=bool(mode))
        assert len(ev.last_timing['lanes']) == 3 and losses == pair[1]
        for k in models:
            assert torch.equal(traces[k], pair[0][k])
            assert traces[k][:, 0].tolist() == [v + int(k) + 10 * mode for v in [1, 1, 5]]
            assert losses[k] == (None if mode else 3. + int(k))
    models['0'].weight.add_(2)
    assert ev.evaluate(*args)[1]['0'] == 5. and ev._cache is cache
    models['0'].weight = torch.nn.Parameter(torch.tensor(4.), requires_grad=False)
    assert ev.evaluate(*args)[1]['0'] == 7. and ev._cache is not cache
