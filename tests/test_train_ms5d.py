"""Synthetic packs, bit masks and tiny states only; no fitting or model scoring."""
import json
from types import SimpleNamespace

import pytest
import torch

from scripts import train_ms5d as d


def _pins(pack):
    return dict(pack=pack, stream='a'*64, validation='b'*64)


def test_clean_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(d.base, 'STEPS', 2)

    def batch(*shape):
        return dict(fields=torch.full((*shape, 8, 8), 2),
                    codes=torch.tensor([2, 1, 0, 0, 0]).expand(*shape, 5).clone())

    def save():
        path = tmp_path/'train.pt'
        torch.save(pack, path)
        pins = _pins(d.base.digest(path.read_bytes()))
        pins['stream'] = d.base.digest(b''.join(pack['train'][k][i].numpy().astype('<i8').tobytes()
                                               for i in range(2) for k in ('fields', 'codes')))
        (tmp_path/'pins.json').write_text(json.dumps(pins))
        return pins

    pack = dict(train=batch(2, 24), validation={k: batch(128) for k in d.FAMILIES})
    expected = save()
    pins, data, panel = d.inputs(tmp_path, 8, 'cpu')
    assert pins == expected and set(panel) == set(d.FAMILIES)
    assert torch.equal(data['codes'], pack['train']['codes'])
    (tmp_path/'pins.json').write_text(json.dumps(dict(expected, stream='0'*64)))
    with pytest.raises(ValueError, match='wrong training stream'):
        d.inputs(tmp_path, 8, 'cpu')
    (tmp_path/'train.pt').write_bytes(b'changed')
    with pytest.raises(ValueError, match='wrong input'):
        d.inputs(tmp_path, 8, 'cpu')
    pack['confirmation'] = {}
    save()
    with pytest.raises(ValueError, match='training and five'):
        d.inputs(tmp_path, 8, 'cpu')
    del pack['confirmation']
    pack['validation']['mixed']['family'] = 'mixed'
    save()
    with pytest.raises(ValueError, match='only clean'):
        d.inputs(tmp_path, 8, 'cpu')


def _row(step, count=0, loss=0.):
    rows = {k: '10'*64 for k in d.FAMILIES}
    rows['mixed'] = '11'*count + '00'*(64-count)
    masks = {k: '0'*64 for k in d.FAMILIES}
    masks['mixed'] = '1'*count + '0'*(64-count)
    return dict(step=step, lr=torch.tensor(d.rate('decay', step)).item(), sha256='a'*64,
                nll=loss, cumulative=[1., 2.], rows=rows, masks=masks)


@pytest.fixture
def fit():
    traces, initial = {}, {}
    for index, seed in enumerate(d.base.SEEDS):
        trace = [_row(i) for i in range(d.INTERVAL, d.N+1, d.INTERVAL)]
        for i, loss in enumerate([.4, .3, .3], start=index):
            trace[i] = _row(trace[i]['step'], 1, loss)
        traces[str(seed)] = trace
        initial[str(seed)] = {'weight': 'a'*64}
    return dict(hardware='Tesla T4', seconds=100, pins=_pins('c'*64), traces=traces, initial=initial)


def test_selection_complete_pairs_then_loss_then_earliest(fit):
    assert d.selection(fit) == {'18001': 10000, '18002': 15000, '18003': 20000}
    fit['traces']['18001'].pop()
    with pytest.raises(ValueError):
        d.selection(fit)


@pytest.mark.parametrize('change', [dict(step=5000), dict(lr=.0006), dict(sha256='x'*64),
                                    dict(nll=float('nan')), dict(cumulative=[1., float('inf')]),
                                    dict(cumulative=[1.]), dict(rows={}), dict(masks={})])
def test_reject_corrupt_unselected_trace(fit, change):
    fit['traces']['18003'][-1].update(change)
    with pytest.raises(ValueError):
        d.selection(fit)


def test_member_masks_must_reproduce_pairs(fit):
    fit['traces']['18002'][0]['rows']['edge'] = '11'*64
    with pytest.raises(ValueError, match='masks'):
        d.selection(fit)


@pytest.fixture
def raw(tmp_path, fit, monkeypatch):
    def tiny(arm, seed, manifest, vectors):
        assert arm == 'equality' and manifest == {} and vectors is None
        net = torch.nn.Linear(2, 1, bias=False)
        net.weight.data.fill_(seed)
        return SimpleNamespace(parts={'core': net})

    monkeypatch.setattr(d.base, 'System', tiny)
    monkeypatch.setattr(d, 'PARAMETERS', 2)
    monkeypatch.setattr(d.base, 'MANIFEST', d.base.digest(b'{}'))
    (tmp_path/'manifest.json').write_bytes(b'{}')
    for name, trace in fit['traces'].items():
        core = tiny('equality', int(name), {}, None).parts['core']
        fit['initial'][name] = d.fingerprint(core)
        for row in trace:
            core.weight.data.fill_(row['step'])
            row['sha256'] = d.base.checkpoint(core, tmp_path/f"{name}-{row['step']}.pt")
    (tmp_path/'fit.json').write_text(json.dumps(fit))
    return tmp_path


def test_lock_and_load(raw):
    assert d.lock(raw)['18001'] == 10000
    core = d.load_core(raw, 18001, 10000)
    assert not core.training and not core.weight.is_cuda and core.weight.eq(10000).all()
    with pytest.raises(ValueError, match='snapshot'):
        d.load_core(raw, 18001, 10001)
    (raw/'18003-200000.pt').write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='wrong input'):
        d.lock(raw)


@pytest.mark.parametrize('weight', [torch.ones(1, 2).double(), torch.ones(2, 1),
                                    torch.full((1, 2), float('nan'))])
def test_even_hash_matching_states_must_be_strict_and_finite(raw, fit, weight):
    path = raw/'18001-5000.pt'
    torch.save({'weight': weight}, path)
    fit['traces']['18001'][0]['sha256'] = d.base.digest(path.read_bytes())
    (raw/'fit.json').write_text(json.dumps(fit))
    with pytest.raises(ValueError, match='core state'):
        d.lock(raw)


def test_seed_initialization_checked(raw, fit):
    fit['initial']['18001'] = fit['initial']['18002']
    (raw/'fit.json').write_text(json.dumps(fit))
    with pytest.raises(ValueError, match='fresh initialization'):
        d.load_core(raw, 18001, 5000)
