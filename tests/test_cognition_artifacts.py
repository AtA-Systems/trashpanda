import json

import pytest
import torch

from trashpanda.cognition import artifacts
from trashpanda.cognition.config import Config
from trashpanda.cognition.data import load, prepare
from trashpanda.cognition.training import Trainer
from trashpanda.provenance import verify_bundle

pytestmark = pytest.mark.unit


def _equal(a, b):
    if torch.is_tensor(a):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            _equal(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            _equal(x, y)
    else:
        assert a == b


def test_resume_is_bitwise_and_export_is_tamper_evident(tmp_path):
    torch.set_num_threads(1)
    cfg = Config()
    data_dir = tmp_path / 'data'
    prepare(data_dir, cfg)
    manifest, vocabulary, data = load(data_dir)
    expected = Trainer(cfg, vocabulary, data)
    for _ in range(4):
        expected.step()
    full_state = expected.state()
    interrupted = Trainer(cfg, vocabulary, data)
    for _ in range(2):
        interrupted.step()
    checkpoint = tmp_path / 'checkpoint'
    with interrupted.system.memory(synthetic=True) as memory:
        snapshot = memory.snapshot()
    digest = artifacts.save_checkpoint(checkpoint, interrupted, data_dir, manifest, snapshot=snapshot)
    resumed, _, _, parent, restored, _ = artifacts.resume(checkpoint)
    assert parent == digest and restored == snapshot
    for _ in range(2):
        resumed.step()
    _equal(expected.system.state_dict(), resumed.system.state_dict())
    resumed_state = resumed.state()
    for field in ('optimizer', 'sampler', 'rng', 'cursor', 'update'):
        _equal(full_state[field], resumed_state[field])
    for counter in ('examples', 'updates', 'reads', 'writes', 'linguistic_tokens', 'iterations'):
        assert full_state['counters'][counter] == resumed_state['counters'][counter]
    target = tmp_path / 'bundle'
    artifacts.export(checkpoint, target, include_synthetic_memory=True)
    target = target.rename(tmp_path / 'relocated')
    system, meta, memory = artifacts.load_bundle(target)
    _equal(system.state_dict(), interrupted.system.state_dict())
    assert memory == snapshot and meta['format'] == artifacts.BUNDLE
    for name in ('cognition.json', 'tokenizers.json', 'model.safetensors', 'memory.json'):
        path = target / name
        raw = path.read_bytes()
        path.write_bytes(raw + b' ')
        assert not verify_bundle(target).ok
        path.write_bytes(raw)
    path = checkpoint / 'optimizer.pt'
    path.write_bytes(path.read_bytes() + b' ')
    with pytest.raises(ValueError, match='not verify'):
        artifacts.resume(checkpoint)


def test_incomplete_manifest_is_not_loadable(tmp_path, monkeypatch):
    cfg = Config()
    path = tmp_path / 'data'
    prepare(path, cfg)
    manifest, vocab, data = load(path)
    trainer = Trainer(cfg, vocab, data)
    def fail(*args, **kwargs):
        raise OSError('before completion manifest')
    monkeypatch.setattr(artifacts, 'build_bundle_manifest', fail)
    incomplete = tmp_path / 'incomplete'
    with pytest.raises(OSError):
        artifacts.save_checkpoint(incomplete, trainer, path, manifest)
    assert (incomplete / 'optimizer.pt').exists()
    assert not verify_bundle(incomplete).ok
