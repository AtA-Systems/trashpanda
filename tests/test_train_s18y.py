import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from scripts import train_s18x as baseline
from scripts import train_s18y as worker

pytestmark = pytest.mark.acceptance


@pytest.fixture
def train(monkeypatch):
    monkeypatch.setattr(worker, 'STORED', dict(A0=2, A2=2, A3=2, A4=6))
    data = {}
    for lang in worker.LANGS:
        for cell, steps in worker.STORED.items():
            stream = data[lang + cell] = {}
            for side, length, events in [('p', 6, 7), ('q', 4, 1)]:
                dims = [(length,), (length, 8), (length,), (events, 8), (events, 8)]
                for name, shape in zip(worker.NAMES, dims, strict=True):
                    # Pilot and FLOP count must never use any real label.
                    stream[f'{side}_{name}'] = torch.full((steps, 16, *shape), -7, dtype=torch.int16)
    return data


def test_plain_stream_mmap_and_schema(train, tmp_path):
    path = tmp_path / 'stream.pt'
    torch.save(dict(train=train), path)
    loaded = worker.load_train(path)['train']
    worker.validate(loaded)
    assert torch.equal(loaded['enA4']['q_tokens'], train['enA4']['q_tokens'])
    loaded['esA4']['q_fields'] = loaded['esA4']['q_fields'][:2]
    with pytest.raises(ValueError, match='shapes'):
        worker.validate(loaded)
    loaded['esA4']['q_fields'] = train['esA4']['q_fields'].long()
    with pytest.raises(ValueError, match='dtype'):
        worker.validate(loaded)
    del loaded['enA0']
    with pytest.raises(ValueError, match='streams'):
        worker.validate(loaded)


def test_staging_keeps_cpu_int16_and_does_not_alias_reused_slot(train):
    real = {k: t[0] for k, t in train['esA4'].items()}
    example = worker.dummy(train)
    slot = worker.Staging(example, 'cpu')
    staged = slot.batch(real)
    slot.batch(example)
    assert slot.host.numel() == sum(t.numel() for t in example.values())
    for k, t in staged.items():
        assert t.dtype == (torch.float32 if k.endswith('_starts') else torch.long)
        assert real[k].dtype == torch.int16
        assert torch.equal(t, real[k].to(t.dtype))


def test_dummy_replay_and_projection(train):
    torch.set_num_threads(1)
    assert worker.measure_flops(train) == {'A': baseline.measure_flops({'en1': train['enA0']})['A']}
    states, pilot = worker.rehearse(train, 'cpu', repeats=1)
    assert pilot['projected_seconds'] == pytest.approx(240_000 * pilot['seconds_per_batch']['A'])
    assert pilot['required_seconds'] == 1.35 * pilot['projected_seconds'] + 2300
    assert set(states) == {'A'}
    assert states['A']['matched'] is None
    assert all(s['step'].item() == 1 for s in states['A']['optim']['state'].values())


def test_direct_trials_seed_and_matched_snapshot(train, monkeypatch):
    torch.set_num_threads(1)
    monkeypatch.setattr(worker, 'MATCH_STEP', 1)
    monkeypatch.setattr(worker, 'TARGETS', dict(A0=3, A2=1, A3=1, A4=3))
    source = worker.dummy(train)
    batch = worker.Staging(source, 'cpu').batch(source)
    reference = baseline.Trial(18001, 'es', 'A1', 'cpu')
    for cell in worker.CELLS:
        t = worker.Trial(18001, 'es', cell, 'cpu')
        assert t.stream == 'es' + cell
        assert all(torch.equal(v, reference.model.state_dict()[k]) for k, v in t.model.state_dict().items())
        t.step(batch, 1)
        saved = worker.weights(t.model)
        if cell in ('A0', 'A4'):
            t.step(batch, 2)
            assert all(torch.equal(v, saved[k]) for k, v in t.state()['matched'].items())
            assert any(not torch.equal(v, saved[k]) for k, v in t.state()['model'].items())
        else:
            assert t.state()['matched'] is None


def test_schedule_repeats_a0_only_and_shares_one_batch_per_stream():
    class Fit:
        def __init__(self, target):
            self.target = target
            self.updates = []

        def step(self, batch, step):
            assert step <= self.target
            self.updates.append((batch, step))

        def flush(self, end, n):
            assert self.updates[-1][1] == end
            return n

    class Slot:
        def __init__(self):
            self.calls = 0

        def batch(self, batch):
            self.calls += 1
            return batch

    data = {lang + cell: {'id': torch.arange(worker.STORED[cell])}
            for lang in worker.LANGS for cell in worker.CELLS}
    groups = {k: [(f'{seed}-{k[:2]}-{k[2:]}', Fit(worker.TARGETS[k[2:]])) for seed in worker.SEEDS] for k in data}
    slots = {k: Slot() for k in groups}
    losses = [worker.training_window(groups, data, slots, first, first + 2) for first in (4998, 5000, 9998, 10000)]
    assert [len(row) for row in losses] == [24, 12, 12, 12]
    for k, group in groups.items():
        expected = {
            'A0': [4998, 4999, 0, 1, 4998, 4999, 0, 1],
            'A2': [4998, 4999], 'A3': [4998, 4999],
            'A4': [4998, 4999, 5000, 5001, 9998, 9999, 10000, 10001],
        }[k[2:]]
        assert slots[k].calls == len(expected)
        first_fit = group[0][1]
        assert [batch['id'].item() for batch, _ in first_fit.updates] == expected
        for _, fit in group[1:]:
            assert len(first_fit.updates) == len(fit.updates)
            assert all(a is b and sa == sb for (a, sa), (b, sb) in zip(first_fit.updates, fit.updates, strict=True))


@pytest.mark.parametrize('budget', [21600, 2000])
def test_main_checkpoint_schedule_and_required_budget(train, tmp_path, monkeypatch, budget):
    events, saved, written = [], [], {}
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(worker.time, 'time', lambda: 0)
    manifest = dict(study='s18y', steps=15000, flops={'A': 42})
    plan = dict(deadline_epoch=budget)
    monkeypatch.setattr(worker, 'setup', lambda _: (plan, {}, dict(manifest=manifest, train=train)))
    monkeypatch.setattr(worker, 'measure_flops', lambda _: manifest['flops'])
    monkeypatch.setattr(worker, 'rehearse', lambda *_: ({'A': 'dummy'}, {'required_seconds': 2000}))
    monkeypatch.setattr(worker, 'Staging', lambda *_: None)
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'max_memory_reserved', lambda: 0)

    class Fit:
        def __init__(self, seed, lang, cell, device):
            self.stream = lang + cell
            self.target = worker.TARGETS[cell]
            self.model = torch.nn.Linear(1, 1)
            self.cursor = 0

        def state(self):
            return self.cursor

    def advance(groups, data, staging, first, end):
        result = {}
        for trials in groups.values():
            for key, fit in trials:
                if first < fit.target:
                    fit.cursor = end
                    result[key] = 1.
        return result

    class Saves:
        def __init__(self, plan):
            self.generation = 0
            self.log = []

        def save(self, step, items, kind='pilot'):
            self.generation += 1
            saved.append((step, kind, dict(items)))
            self.log.append(step)

    def dump(name, report):
        written[name] = report
        Path(name).write_text(json.dumps(report))

    monkeypatch.setattr(worker, 'Trial', Fit)
    monkeypatch.setattr(worker, 'training_window', advance)
    monkeypatch.setitem(sys.modules, 'run_s16b', SimpleNamespace(
        Saves=Saves, status=lambda state, **kw: events.append((state, kw)),
        dump=dump, sha=lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()))
    if budget == 2000:
        with pytest.raises(TimeoutError, match='exceeds cap'):
            worker.main()
        assert saved == [(0, 'pilot', {'pilot': {'A': 'dummy'}})]
        assert not written
        return
    worker.main()
    assert [(step, kind) for step, kind, _ in saved] == [(0, 'pilot')] + [
        (i, 'training') for i in range(2500, 15001, 2500)]
    for step, _, states in saved[1:]:
        assert len(states) == 25
        for lang in worker.LANGS:
            for cell, target in worker.TARGETS.items():
                for seed in worker.SEEDS:
                    assert states[f'{seed}-{lang}-{cell}'] == min(step, target)
    assert written['result.json']['step'] == 15000
    assert events[-1][0] == 'done'


def test_archive_style_imports_from_worker_directory(tmp_path):
    root = Path(__file__).resolve().parents[1]
    import os
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (root, root / 'src', root / 'scripts'))))
    subprocess.run([sys.executable, '-c', 'import run_s16b; import scripts.train_s18y'],
                   cwd=tmp_path, env=env, check=True, capture_output=True, text=True)
