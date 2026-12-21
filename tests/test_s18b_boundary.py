import pytest
import torch
from torch.nn.functional import one_hot

from scripts import s18b_system
from scripts.s18b_boundary import diagnose
from scripts.s18b_prepare import LANGS, prepare
from scripts.s18b_system import SEEDS, System

pytestmark = pytest.mark.acceptance


@pytest.fixture(scope='module')
def pack():
    return prepare(16)


def test_boundary_oracles(pack, monkeypatch):
    model = System('hybrid', SEEDS[0], pack['manifest'], pack['vectors']).eval()
    batch = {k: v.flatten(0, 1).long() for k, v in pack['train'].items()}
    fields, codes = batch['fields'], batch['codes']
    n = len(model.labels)
    monkeypatch.setattr(s18b_system, 'predict_fields', lambda *args: one_hot(fields, n).float())
    monkeypatch.setattr(model.parts['core'], 'forward', lambda wire: one_hot(codes, n).float())
    for lang in LANGS:
        def decode(wire, bos, eos, lang=lang):
            assert torch.equal(model.codec.unpack_answers(wire), codes)
            text = batch['text_'+lang][:, 1:].clone()
            if lang == 'es':
                text[0].zero_()
            return text
        monkeypatch.setattr(model.parts['dec_'+lang], 'decode', decode)
    # A bogus leading batch must not enter any measurement.
    train = {k: torch.cat((torch.zeros_like(v[:1]), v)) for k, v in pack['train'].items()}
    scores = diagnose(model, dict(pack, train=train))
    assert scores['clean_core'] == 1
    for lang in LANGS:
        for key in ('grid', 'nonblank', 'core', 'rule', 'swapped_core'):
            assert scores[key+'_'+lang] == 1
        assert scores['swapped_rule_'+lang] < 1
    assert scores['decoder_en'] == 1
    assert scores['decoder_es'] == 255 / 256


def test_blank_predictions(pack, monkeypatch):
    model = System('categorical', SEEDS[0], pack['manifest'], pack['vectors']).eval()
    monkeypatch.setattr(s18b_system, 'predict_fields', lambda *args: torch.zeros(256, 8, 8, 2))
    for lang in LANGS:
        monkeypatch.setattr(model.parts['dec_'+lang], 'decode', lambda *args: torch.zeros(256, 1).long())
    scores = diagnose(model, pack)
    assert all(type(x) is float and 0 <= x <= 1 for x in scores.values())
    assert scores['grid_en'] == scores['nonblank_es'] == scores['decoder_en'] == 0
