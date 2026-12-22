"""E.1 integration preflight using supplied synthetic slots only, no model weights."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from scripts import ms5e1 as run, ms5e1_endpoint as endpoint, ms5e1_fixtures as fx, ms5e1_report as report
from scripts.s18b_schema import Codec
from trashpanda.cognition.lookup import Finish, Legacy


@pytest.fixture(scope='module')
def labels():
    return run.pinned('ms5e0b')['plan']['labels']


def grid(row, labels):
    return torch.tensor([[[labels.index(x) for x in event] for event in
                          (*row['facts'], *(('',)*8 for _ in range(7-len(row['facts']))),
                           fx.b.parent.query(row['key']))]])


def test_fixtures_stay_disposable():
    rows = fx.cases()
    assert len(rows) == len({r['tag'] for r in rows}) == 106
    assert len(list(fx.legacy_indices(rows))) == 80
    assert sum(r['call'] for r in rows) == 56
    assert sum(len(indices) for indices in run.schedule(rows).values()) == 515
    for r in rows:
        assert r['key'] in fx.b.KEYS and all(f[2:4] in fx.b.KEYS for f in r['facts'])
        if r['reply']:
            assert r['reply'][:2] in fx.b.KEYS
    for i in range(8):
        a, b = [next(r for r in rows if r['tag'] == f'{i}/six{j}/local') for j in range(2)]
        assert a['key'] != b['key'] and a['target'] == b['target']
        for lang in run.LANGS:
            assert sorted(fx.text(a, lang)[0].split()) == sorted(fx.text(b, lang)[0].split())
        pair = {fx.b.ROOMS.index(f[5]) for f in a['facts']}
        assert len(pair) == 2 and max(pair)-min(pair) in (3, 5)


@pytest.mark.parametrize('value', ['', ' ', 5])
def test_empty_is_not_absent(value):
    with pytest.raises(ValueError, match='nonempty'):
        endpoint.inputs(None, value, 'question', 'en')


class FakeText:
    def __init__(self, labels):
        self.labels = labels

    def decode(self, ids):
        return self.labels[ids[0]]


def test_synthetic_replay_and_counterexamples(labels, monkeypatch):
    codec = Codec(len(labels))
    system = SimpleNamespace(labels=labels, codec=codec)
    tok = FakeText(labels)
    monkeypatch.setattr(endpoint, 'inputs', lambda *args: {})
    monkeypatch.setattr(endpoint, 'encode', lambda sys, ids, lang: codec.events(grid(row, labels)))

    def terminal(sys, wire):
        a = int(codec.unpack_answers(wire)[0, 0])
        return {l: [a, 2] if a else [0, 0] for l in run.LANGS}

    monkeypatch.setattr(endpoint, 'terminal', terminal)
    for name, indices in run.schedule(fx.cases()).items():
        if name != 'scripted' and name not in fx.CHALLENGES:
            continue
        policy = fx.Reference(codec, labels) if name == 'scripted' else fx.Shortcut(codec, labels, name)
        for i in indices:
            row = fx.cases()[i]
            tr = endpoint.run(system, tok, policy, fx.source(row, labels), *fx.text(row, 'en'))
            text = report.transition(tr, row, labels, codec, tok, False)
            if tr['error'] is None:
                text['es'] = fx.b.data._ES[text['en']]
            assert report.field_match(tr, row, labels)
            assert all(report.scored(tr, text, row, labels).values()) == (name == 'scripted')
            if row['fault'] and name == 'scripted':
                bad = deepcopy(tr)
                bad['steps'][1]['state'] = {'kind': 'miss'}
                with pytest.raises(ValueError, match='state'):
                    report.transition(bad, row, labels, codec, tok)
                bad = deepcopy(tr)
                bad['dispatches'][0].reverse()
                with pytest.raises(ValueError, match='dispatch'):
                    report.transition(bad, row, labels, codec, tok)


def test_invalid_legacy_endpoint_parity(labels, monkeypatch):
    from scripts.s18b_system import System
    codec = Codec(len(labels))
    row = fx.cases()[7]
    ids = grid(row, labels)
    model = SimpleNamespace(arm='categorical', codec=codec, labels=labels)
    model.read = lambda *args: System.read(model, *args)

    class Core(torch.nn.Module):
        def forward(self, wire):
            return torch.zeros(1, 5, len(labels))

    def encoder(tokens, question):
        return torch.nn.functional.one_hot(ids[:, -1:] if question else ids[:, :-1], len(labels)).float()

    dec = SimpleNamespace(decode=lambda *args: torch.tensor([[5, 2]]))
    model.parts = dict(core=Core(), enc_en=encoder, dec_en=dec, dec_es=dec)
    monkeypatch.setattr(endpoint, 'inputs', lambda *args: dict(passage=[1], question=[2]))
    request = fx.text(row, 'en')
    tr = endpoint.run(model, None, Legacy(model.parts['core']), fx.source(row, labels), *request)
    assert dict(tr, version=None) == run.original(model, None, request)
    assert tr['error'] == 'invalid_answer' and not any(tr['outputs']['es'])
    for invalid in (Finish(()), Finish((False, 1, 0, 0, 0))):
        bad = endpoint.run(model, None, lambda *_: invalid, fx.source(row, labels), *request)
        assert bad['error'] == 'invalid_answer' and bad['outputs'] is None
