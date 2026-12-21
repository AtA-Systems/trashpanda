"""Synthetic 16B readout only: no saved parents, fits or scored panels."""
import json
from pathlib import Path

import pytest

torch = pytest.importorskip('torch')

from trashpanda.cognition import tasks
from trashpanda.cognition.config import resolve
from trashpanda.cognition.interfaces import Decoded, Slots
from trashpanda.cognition.language import Anchor, TextDecoder, TextEncoder, Tokenizer

pytestmark = pytest.mark.acceptance


@pytest.fixture
def evaluation(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import s16b_eval
    return s16b_eval


def test_diagnostics(evaluation):
    fields = torch.zeros(2, 32, 6, dtype=torch.long)
    fields[:, 0, 0] = 1
    fields[1, 1, 0] = 1
    anchor = Anchor(resolve('latent-core-research'))
    target = anchor.inputs(fields)
    values = -target.values.detach().clone()
    values[:, 0] *= -1
    logits = torch.full((2, 32), -2.)
    logits[:, 0] = -1.  # Forced argmax makes only the first mask exact.
    tokens = torch.tensor([[1, 2, 0], [1, 4, 2]])

    def model(batch):
        assert batch is tokens
        return Slots(values, torch.ones_like(target.valid)), logits

    result = evaluation.diagnostics(model, anchor, tokens, fields)
    assert result == pytest.approx(dict(loss=evaluation.train.objective(model, tokens, target).item(),
                                        exact_mask=.5, cosine=1 / 3))
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize('split', ['val', 'test'])
def test_paired_readout(evaluation, monkeypatch, split):
    import s16_core
    ev = evaluation
    groups = {'lookup': [[dict(family='variables', target=f'e{i}', instructions=[
        ['set', 'e1', 'v1'], ['set', 'e2', 'v2'], ['set', 'e3', value]]) for i in (1, 2)]
        for value in ('v3', 'v4')]}
    monkeypatch.setattr(ev.data, 'panels', lambda: (groups, {}, set()) if split == 'val' else ({}, groups, set()))
    monkeypatch.setattr(ev.train, 'WIDTHS', (64,))
    cfg = resolve('latent-core-research')
    pack = dict(anchor=Anchor(cfg).state_dict(), core=ev.make_core(256, 0, 'cpu')[0].state_dict(), vocab={})
    states = {}
    for lang in ('en', 'es'):
        words = sorted({w for pair in groups['lookup'] for t in pair for w in tasks.render(t, lang, 0).split()})
        pack['vocab'][lang] = ['<pad>', '<bos>', '<eos>', '<unk>', *words]
        tokenizer = Tokenizer(pack['vocab'][lang])
        pack[f'encoder_{lang}'] = TextEncoder(cfg, tokenizer).state_dict()
        pack[f'decoder_{lang}'] = TextDecoder(cfg, tokenizer).state_dict()
        model = ev.train.make_encoder(64, Tokenizer(ev.text.vocab(lang)), 1, 'cpu')
        states[f'13100-{lang}-64'] = dict(model=model.state_dict(), matched=model.state_dict() if lang == 'en' else None)

    calls = []
    conditions = iter(['structured', 'installed'] + ['C', 'N', 'P', 'control'] * 2
                      + ['installed', 'C', 'N', 'P', 'control'])

    def run(core, slots):
        assert not core.training and not torch.is_grad_enabled()
        calls.append(next(conditions))
        return calls[-1], None, None

    def decode(self, answer):
        assert answer is calls[-1]
        # Only N0 control succeeds on pair two instead of pair one.
        symbols = ('v1', 'v3', 'v1', 'v2') if answer == 'control' else ('v1', 'v2', 'v1', 'v3')
        return [Decoded(f'The value is {s}.') for s in symbols]

    monkeypatch.setattr(s16_core, 'run_core', run)
    monkeypatch.setattr(TextDecoder, 'decode', decode)
    result = ev.evaluate({13100: pack}, states.pop, split, 'cpu')
    json.dumps(result, allow_nan=False)
    assert not states and len(calls) == 3 + 3 * 4
    ref = result['references']['13100']
    assert set(ref['structured']['lookup']) == {'structured->en', 'structured->es'}
    assert set(ref['installed']['es']['lookup']) == {'C'}
    assert set(result['fits']['13100-es-64']) == {'terminal'}
    scores = result['fits']['13100-en-64']['matched']['lookup']
    assert set(scores) == {'C', 'N', 'P', 'control'}
    first, second = scores['P']['families']
    assert {first, second} == ({'VQ', 'VF'} if split == 'val' else {'PQ', 'PF'})
    p = scores['P']['routes']['en->es']
    assert p['flags'] == [True, False] and p['fidelity'] == 0
    assert scores['P']['routes']['en->en']['fidelity'] == 4
    assert p['structured_pairs'] == p['structured_both_correct'] == 1
    assert scores['control']['routes']['en->es']['structured_both_correct'] == 0
    assert p['vs_control'] == {first: dict(pairs=1, P=1, control=0, gains=1, losses=0),
                               second: dict(pairs=1, P=0, control=1, gains=0, losses=1)}
