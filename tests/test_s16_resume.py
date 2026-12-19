"""CPU-only 16A protocol and continuation tests with tiny synthetic fits."""
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.unit


@pytest.fixture
def worker(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import run_s16 as w
    import s16_train as training

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.initial = torch.nn.Parameter(torch.ones(2))

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(training, 'make_core', lambda *args: (Tiny(), Tiny()))
    monkeypatch.setattr(w, 'TARGET', 1000)
    monkeypatch.setattr(w, 'MATCH', dict(zip(w.FLOPS, (1000, 800, 400, 200, 51))))
    monkeypatch.setattr(w.data, 'GROUPS', ())
    monkeypatch.setattr(w.data, 'encode', lambda *args: torch.zeros(1))
    monkeypatch.setattr(w.data, 'stream', lambda start, end, blocked: torch.arange(start, end))
    monkeypatch.setattr(torch.Tensor, 'cuda', lambda t: t)
    for fn in ('reset_peak_memory_stats', 'max_memory_allocated', 'max_memory_reserved'):
        monkeypatch.setattr(torch.cuda, fn, lambda: 0)
    monkeypatch.setattr(w, 'validate', lambda *args: dict(loss=1., pairs=1, correct_pairs=1))

    def update(fits, batch):
        for f in fits:
            for param in f.params:
                param.grad = torch.full_like(param, f.seed % 13 + batch[-1].item() + 1.)
            f.opt.step()
            for stats in f.opt.state.values():
                stats['step'].fill_(batch[-1].item() + 1)
            f.total.add_(len(batch))

    def pilot(*args):
        fits = [training.Fit(p, width, None, 16, 'cpu') for p in w.PARENTS for width in w.FLOPS]
        update(fits, torch.tensor([0]))
        for f in fits:
            f.reset()
        return fits, fits[0].snapshot(), dict(micro=16, graphs=False)

    monkeypatch.setattr(w, 'pilot', pilot)
    monkeypatch.setattr(w, 'advance', update)
    monkeypatch.setattr(w, 'STREAM', False)
    for i in range(1, 24):
        Path(f'checkpoint-{i}.ack').write_text(str(i))
    return w


def assert_equal(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for k in expected:
            assert_equal(actual[k], expected[k])
    elif torch.is_tensor(expected):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    else:
        assert actual == expected


def attempt(w, plan):
    saves = w.Saves(plan)
    report = dict(torch='cpu', cuda=None, gpu='synthetic', validation_hash='val', data_seed=1,
                  history=[], checkpoints=saves.log, flops=w.FLOPS, match=w.MATCH)
    return saves, report


def test_resume_progress_and_terminal(worker, monkeypatch):
    w = worker
    plan = dict(base_generation=0, deadline_epoch=time.time()+20000)
    saves, report = attempt(w, plan)
    original = w.advance
    at500 = []
    statuses = {}
    status = w.status

    def observe(state, **details):
        status(state, **details)
        if state == 'save':
            statuses[details['generation']] = json.loads(Path('status.json').read_bytes())

    def record(fits, batch):
        if batch[0] == 500:
            at500.extend(deepcopy(f.snapshot()) for f in fits)
        original(fits, batch)

    monkeypatch.setattr(w, 'status', observe)
    monkeypatch.setattr(w, 'advance', record)
    gold = w.train(plan, {}, saves, report, None, None)
    assert [s['step'] for s in statuses.values()] == [0, 250, 500, 1000, 1500, 2000]
    assert statuses[4]['kind'] == 'training'  # still improving at target
    assert statuses[6]['kind'] == 'training' and statuses[6]['stable']
    assert any('-adam' in name for name in statuses[6]['files'])
    assert 'optim' in torch.load('g6-13100-64.pt', weights_only=True)['payload']
    prior = statuses[3]
    plan['base_generation'] = 10
    saves, resumed = attempt(w, plan)
    starts = []

    def check(fits, batch):
        if not starts:
            assert len(fits) == len(at500) == 15
            for f, expected in zip(fits, at500):
                assert_equal(f.snapshot(), expected)
        starts.append(batch[0].item())
        original(fits, batch)

    monkeypatch.setattr(w, 'advance', check)
    actual = w.train(plan, {}, saves, resumed, None, None, prior)
    assert starts[0] == 500 and statuses[11]['kind'] == 'pilot'
    assert resumed['history'][:2] == report['history'][:2]
    for f, expected in zip(actual, gold):
        assert_equal(f.snapshot(), expected.snapshot())

    plan['base_generation'] = 20
    saves, terminal = attempt(w, plan)
    monkeypatch.setattr(w, 'advance', lambda *a: pytest.fail('training after terminal'))
    final = w.train(plan, {}, saves, terminal, None, None, statuses[6])
    assert terminal['history'] == report['history'] and terminal['stable']
    assert max(statuses) == 21 and statuses[21]['kind'] == 'pilot'
    for f, expected in zip(final, gold):
        assert_equal(f.snapshot(False), expected.snapshot(False))

    # Even a correctly rehashed last shard cannot authorize partial progress.
    name = 'g3-13102-1024-adam.pt'
    obj = torch.load(name, weights_only=True)
    obj['payload']['state'][0]['step'].zero_()
    torch.save(obj, name)
    prior['files'][name], prior['sizes'][name] = w.sha(name), Path(name).stat().st_size
    with pytest.raises(ValueError, match='optimizer step'):
        w.restore(prior, saves, terminal, final)
    with pytest.raises(ValueError, match='plan'):
        w.restore(prior, w.Saves(dict(plan, deadline_epoch=1)), terminal, final)
    prior['files'][name] = '0'*64
    with pytest.raises(ValueError, match='invalid resume file'):
        w.restore(prior, saves, terminal, final)


def test_stream(worker, monkeypatch):
    w = worker
    wire = io.BytesIO()
    monkeypatch.setattr(w, 'STREAM', True)
    monkeypatch.setattr(w, 'WIRE', wire)
    monkeypatch.setattr(w, 'CHUNK', 1)
    monkeypatch.setattr(sys, 'stdin', SimpleNamespace(buffer=io.BytesIO(b'ack 51\nack 51\n')))
    saves = w.Saves(dict(base_generation=50))
    saves.save(0, [('z', 2), ('a', 1)])
    assert not list(Path.cwd().glob('g51-*'))
    w.dump('result.json', {'ok': True})
    result = Path('result.json').read_bytes()
    w.status('done', size=len(result), digest=w.sha('result.json'))
    wire.seek(0)
    assert wire.read(4) == b'S16 '
    st = json.loads(wire.readline())
    assert st['generation'] == 51 and st['kind'] == 'pilot' and not st['stable']
    for name in sorted(st['files']):
        assert hashlib.sha256(wire.read(st['sizes'][name])).hexdigest() == st['files'][name]
    assert wire.read(4) == b'S16 '
    done = json.loads(wire.readline())
    assert wire.read(done['size']) == result and not wire.read()
    with pytest.raises(ValueError, match='acknowledgement'):
        saves.save(0, [('pilot', 1)])
    assert Path('g52-pilot.pt').exists()


def test_review_requires_explicit_generation_decision(worker):
    w = worker
    prior = dict(generation=17, stable=True, step=2000)
    assert w.decision(prior, 'review') == 'pause'
    assert w.decision(prior, 'continue:17') == 'continue'
    assert w.decision(prior, 'evaluate:17') == 'evaluate'
    for action in ('continue:16', 'evaluate:18', 'evaluate'):
        with pytest.raises(ValueError):
            w.decision(prior, action)
