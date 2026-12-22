"""Synthetic CPU checks only; no panels, trained weights or GPU required."""
import json
import math

import pytest
import torch

from scripts import train_ms5c1 as train


MANIFEST = {'vocab': 32, 'labels': list(range(10))}


def synthetic(*shape):
    fields = torch.zeros(*shape, 8, 8, dtype=torch.long)
    fields[..., 0, :3] = torch.tensor([2, 3, 4])
    fields[..., -1, :3] = torch.tensor([5, 3, 4])
    codes = torch.tensor([3, 1, 0, 0, 0]).expand(*shape, 5).clone()
    return dict(fields=fields, codes=codes)


def test_only_core_updates_and_roundtrips(tmp_path):
    system = train.System('categorical', 18001, MANIFEST, None)
    before = train.fingerprint(system)
    fit = train.CoreFit(system, synthetic(1, 24))
    fit.tick(0)
    assert all(math.isfinite(x) and x > 0 for x in fit.check(1))
    after = train.fingerprint(system)
    assert any(before[k] != after[k] for k in before if k.startswith('parts.core.'))
    for k in before:
        if not k.startswith('parts.core.'):
            assert before[k] == after[k]
    for k, param in system.named_parameters():
        assert (param.grad is not None) == k.startswith('parts.core.')

    path = tmp_path/'18001-1.pt'
    assert train.checkpoint(fit.net, path) == train.digest(path.read_bytes())
    state = torch.load(path, weights_only=True, map_location='cpu')
    restored = train.System('categorical', 18002, MANIFEST, None).parts['core']
    restored.load_state_dict(state, strict=True)
    assert train.fingerprint(restored) == train.fingerprint(fit.net)
    with torch.no_grad():
        next(fit.net.parameters()).fill_(float('nan'))
    with pytest.raises(FloatingPointError):
        fit.check(1)


def test_validation_pairs_and_canonical_eos(monkeypatch):
    system = train.System('categorical', 18001, MANIFEST, None)
    fit = train.CoreFit(system, synthetic(1, 24))
    data = synthetic(128)
    pred = data['codes'].clone()
    pred[:, 3] = 6  # ignored after EOS
    pred[0, 0] = 0  # invalid
    pred[1, 1] = 3  # unterminated, same pair
    pred[3, 0] = 4  # one wrong in second pair
    logits = torch.nn.functional.one_hot(pred, 10).float()
    monkeypatch.setattr(fit.net, 'forward', lambda wire: logits)
    result = train.validate(fit, {'direct': data, 'roles': data})
    assert result['counts'] == {'direct': 62, 'roles': 125}
    assert result['nll'] == train.sequence_loss(logits, data['codes']).item()
    assert fit.net.training
    logits[0, 4, 0] = float('nan')
    with pytest.raises(FloatingPointError):
        train.validate(fit, {'direct': data})


def test_input_contract_and_hash(tmp_path, monkeypatch):
    monkeypatch.setattr(train, 'STEPS', 2)
    families = [*train.REGRESSION, *(f'pair{i}' for i in range(9))]
    pack = dict(train=synthetic(2, 24), validation={k: synthetic(128) for k in families})
    path = tmp_path/'pack.pt'
    torch.save(pack, path)
    pins = dict(pack=train.digest(path.read_bytes()), stream='s', validation='v', confirmation='c')
    (tmp_path/'pins.json').write_text(json.dumps(pins))
    actual, data, validation = train.inputs(tmp_path, 10, 'cpu')
    assert actual == pins and set(validation) == set(families)
    assert torch.equal(data['fields'], pack['train']['fields'])
    path.write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='wrong input'):
        train.inputs(tmp_path, 10, 'cpu')
    for bad in [synthetic(2, 23), dict(data, passage_en=data['fields']), dict(data, codes=data['codes'].int())]:
        with pytest.raises(ValueError):
            train.batch(bad, (2, 24), 10, 'cpu')
    data['codes'][0, 0, 1] = 0
    with pytest.raises(ValueError, match='noncanonical'):
        train.batch(data, (2, 24), 10, 'cpu')
