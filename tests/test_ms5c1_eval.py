"""Synthetic wires and deterministic stubs only; no learned weights or panels."""
import json

import pytest
import torch
from torch import nn
from torch.nn.functional import one_hot

from scripts import ms5c1_eval as ev
from scripts.s18b_schema import Codec
from scripts.s18b_system import System


class Encoder(nn.Module):
    def forward(self, tokens, question):
        return one_hot(tokens, 10).float()


class Core(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('offset', torch.tensor(0.))
        self.calls = 0

    def forward(self, wire):
        self.calls += 1
        # Distinguish supplied, predicted and erased first facts.
        ids = torch.tensor([[3, 1, 7, 1, 8]]).repeat(len(wire.valid), 1)
        ids[:, 0] += wire.values[:, 0, :128].argmax(-1) + self.offset.long()
        return one_hot(ids, 10).float()


class Decoder(nn.Module):
    def __init__(self, language):
        super().__init__()
        self.register_buffer('language', torch.tensor(language))
        self.calls = 0

    def decode(self, wire, bos, eos):
        self.calls += 1
        # A strong prior even for blank inputs: only System.read rejects it.
        first = wire.values[:, 0, :128].argmax(-1).clamp_min(3)
        return torch.stack((first + self.language, torch.full_like(first, eos)), dim=1)


class Reader(nn.Module):
    read = System.read

    def __init__(self):
        super().__init__()
        self.labels = list(range(10))
        self.arm = 'categorical'
        self.codec = Codec(10)
        self.parts = nn.ModuleDict(dict(core=Core(), enc_en=Encoder(), enc_es=Encoder(),
                                        dec_en=Decoder(0), dec_es=Decoder(1)))

    def decode(self, ids):
        return str(ids[0])


def inputs():
    fields = torch.zeros(1, 8, 8, dtype=torch.long)
    fields[0, 0, 0] = 3
    fields[0, -1, 0] = 7
    passage = fields[:, :-1].clone()
    passage[0, 0, 0] = 2
    batch = dict(fields=fields, codes=torch.tensor([[5, 1, 0, 0, 0]]),
                 passage_en=passage, passage_es=passage,
                 question_en=fields[:, -1:], question_es=fields[:, -1:])
    states = {key: dict(offset=torch.tensor(float(i))) for i, key in enumerate(ev.TRAINED, 1)}
    return {'test': [dict(text=dict(en='5', es='wrong'))]}, {'test': batch}, states


def test_read_hook_one_call_both_outputs_and_cleanup():
    model = Reader()
    batch = inputs()[1]['test']
    items, _ = ev.observe(model, model, batch, 'en', 'original')
    assert model.parts['core'].calls == 1
    assert [model.parts['dec_'+l].calls for l in ev.LANGS] == [1, 1]
    assert items == [dict(grid=torch.cat((batch['passage_en'], batch['question_en']), 1)[0].tolist(),
                          codes=[5, 1, 0, 0, 0], overflow=False, text=dict(en='5', es='6'))]
    assert ev._codes(model, one_hot(torch.tensor([[4, 3, 2, 2, 2], [4, 0, 1, 7, 8]]), 10).float()) == [[0]*5]*2
    batch['question_en'] = torch.tensor([10])
    with pytest.raises(RuntimeError):
        ev.observe(model, model, batch, 'en', 'query_only')
    assert not model.parts['core']._forward_hooks and not model.parts['enc_en']._forward_hooks


def test_controls_supplied_decoder_and_reinstallation():
    model = Reader()
    original = model.parts['core']
    panel, batches, states = inputs()
    details, errors = ev._collect(model, model, panel, batches, states)
    routes = details['test']
    assert errors == {'en': 0, 'es': 1}
    assert model.parts['core'] is original and original.calls == 6
    assert batches['test']['fields'][0, 0, 0] == 3
    assert set(routes) == {'original', *ev.TRAINED, 'blank', 'query_only'}
    for i, route in enumerate(('original', *ev.TRAINED)):
        assert routes[route]['gold'] == [[6+i, 1, 0, 0, 0]]
        for lang in ev.LANGS:
            assert routes[route][lang][0]['codes'] == [5+i, 1, 0, 0, 0]
    assert routes['query_only']['gold'] == [[6, 1, 0, 0, 0]]
    assert routes['blank']['gold'] == [[0]*5]
    for lang in ev.LANGS:
        query = routes['query_only'][lang][0]
        assert query['codes'] == [6, 1, 0, 0, 0]
        assert query['grid'] == [[0]*8]*7 + [[7]+[0]*7]
        blank = routes['blank'][lang][0]
        assert blank['grid'] == routes['selected'][lang][0]['grid']
        assert blank['codes'] == [0]*5 and blank['text'] == dict(en=None, es=None)


@pytest.mark.parametrize('failure', ['replay', 'frozen', 'blank'])
def test_integrity_failures(failure):
    model = Reader()
    original = model.parts['core']
    read = model.read

    def tamper(*args):
        outputs = read(*args)
        if isinstance(model.parts['core'], ev.Blank):
            if failure == 'frozen':
                model.parts['enc_es'].register_buffer('extra', torch.tensor(1))
            if failure == 'blank':
                outputs['es'] = torch.tensor([[3, ev.EOS]])
        if failure == 'replay' and model.parts['core'] is original and original.calls > 3:
            # Same decoded string, different generated tokens.
            outputs['en'] = torch.tensor([[5, ev.EOS, 0]])
        return outputs

    model.read = tamper
    with pytest.raises(ValueError, match=failure):
        ev._collect(model, model, *inputs())
    assert model.parts['core'] is original


def test_pins_and_nonfinite_state(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, 'SEEDS', (1,))
    pins = {}
    for route, state in inputs()[2].items():
        path = tmp_path/f'{route}-1.pt'
        torch.save(state, path)
        pins[path.name] = ev.digest(path.read_bytes())
    assert ev._states(tmp_path, pins)[1]['selected']['offset'] == 3
    with pytest.raises(ValueError, match='inventory'):
        ev._states(tmp_path, {})
    torch.save(dict(offset=torch.tensor(float('nan'))), path)
    with pytest.raises(ValueError, match='wrong input'):
        ev._states(tmp_path, pins)
    pins[path.name] = ev.digest(path.read_bytes())
    with pytest.raises(ValueError, match='invalid core'):
        ev._states(tmp_path, pins)


def test_confirmation_pin_and_receipt(tmp_path, monkeypatch):
    panel, batches, states = inputs()
    model = Reader()
    out = tmp_path/'out'
    report = tmp_path/'plan.json'
    pins = {f'{route}-1.pt': 'a'*64 for route in states}
    (tmp_path/'pins.json').write_text(json.dumps(pins))
    monkeypatch.setattr(ev, 'SEEDS', (1,))
    monkeypatch.setattr(ev, 'PLAN', report)
    monkeypatch.setattr(ev.plan, 'reserve', lambda: ([{}, panel], {}, set()))
    monkeypatch.setattr(ev, '_states', lambda *_: {1: states})
    monkeypatch.setattr(ev, 'checked', lambda *_: b'{"tokenizer":"stub","labels":[]}')
    monkeypatch.setattr(ev.tokenizers.Tokenizer, 'from_str', lambda _: model)
    monkeypatch.setattr(ev, 'encode_rows', lambda *_: batches['test'])
    monkeypatch.setattr(ev, 'language_system', lambda *_: model)
    monkeypatch.setattr(torch, 'set_num_threads', lambda _: None)
    monkeypatch.setattr(torch, 'use_deterministic_algorithms', lambda _: None)
    monkeypatch.setattr(torch.backends.mha, 'set_fastpath_enabled', lambda _: None)
    report.write_text(json.dumps({'reader': [ev.plan.pin(panel), 'wrong']}))
    with pytest.raises(ValueError, match='confirmation drift'):
        ev.run(tmp_path, tmp_path, tmp_path, out)
    assert not out.exists()
    report.write_text(json.dumps({'reader': ['validation', ev.plan.pin(panel)]}))
    ev.run(tmp_path, tmp_path, tmp_path, out)
    receipt = json.loads((out/'receipt.json').read_bytes())
    raw = (out/'1.json').read_bytes()
    assert receipt['weights'] == pins and receipt['restored'] is True
    assert receipt['confirmation'] == ev.plan.pin(panel)
    assert receipt['returns'] == {'1.json': ev.digest(raw)}
    assert receipt['decoder_errors'] == {'1': {'en': 0, 'es': 1}}
    assert json.loads(raw)['details']['test']['selected']['gold'] == [[9, 1, 0, 0, 0]]
