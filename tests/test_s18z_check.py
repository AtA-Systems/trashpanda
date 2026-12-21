import json
import math

import pytest
import torch

from scripts import s18z_check as check
from scripts.bench_s18z import Direct

pytestmark = pytest.mark.acceptance


def _panel(keys):
    n = 2 * len(keys)
    data = {}
    for side, length, events in [('p', 160, 7), ('q', 64, 1)]:
        tokens = torch.zeros(n, length, dtype=torch.long)
        tokens[:, :3] = torch.tensor([1, 4, 2])
        fields = torch.zeros(n, events, 8, dtype=torch.long)
        fields[:, 0, 0] = 3
        if side == 'p':
            fields[:, 1:3, 0] = 4
        data[side + '_tokens'] = tokens
        data[side + '_fields'] = fields
        data[side + '_links'] = torch.full_like(fields, length)
        data[side + '_starts'] = torch.zeros(n, length)
        data[side + '_unit_ids'] = torch.zeros(n, length, 8, dtype=torch.long)
    return dict(keys=keys, data=data)


def test_validate_real_direct():
    model = Direct(96, 2, 123).eval()
    panel = _panel([('at', 0, k, 'bag') for k in ('FS', 'US')])
    batch = tuple(tuple(panel['data'][s + '_' + k] for k in check._INPUTS) for s in 'pq')
    with torch.inference_mode():
        loss = float(model(batch))
    result = check.validate(model, panel)
    assert result['loss'] == pytest.approx(loss)
    assert not model.training
    assert result == check.validate(model, panel)
    json.dumps(result, allow_nan=False)


def test_pair_metrics_and_masks(monkeypatch):
    keys = [('at', i, k, 'bag') for i in range(9) for k in ('US', 'FS', 'UH', 'FH')]
    panel = _panel(keys)
    data = panel['data']
    n = 2 * len(keys)
    for s in 'pq':
        data[s + '_tokens'][:, 1] = torch.arange(n)
    p = data['p_fields'].flip(1)
    p[:, 0, 2] = 5  # ignored on an absent event
    p[1, -1, 0] = 4  # second member only, US
    p[4, -2, 0] = 3  # UH: same set, wrong multiplicities
    p[2::8, -1, 0] = 0  # every FS pair fails
    q = data['q_fields'].clone()
    q[8, 0, 2] = 6  # another US pair fails only on joint
    logits = {side: torch.zeros(*ids.shape, 118).scatter_(-1, ids.unsqueeze(-1), 3.)
              for side, ids in [('p', p), ('q', q)]}
    logits['p'][::2, 3, 2, 20] = 90  # masked absent-event role
    logits['q'][2::8] *= 10  # familiar NLL cannot vote

    class Model(torch.nn.Module):
        def forward(self, batch):
            assert not self.training and not torch.is_grad_enabled()
            return batch[0][0][:, 1].float().mean()

    def predict(model, tokens, query):
        return logits['q' if query else 'p'][tokens[:, 1]]

    monkeypatch.setattr(check, 'predict', predict)
    model = Model()
    result = check.validate(model, panel)
    assert model.training
    assert result['strata'] == {'US': 8/9, 'UH': 8/9, 'FS': 0, 'FH': 1}
    assert result['score'] == 8/9
    assert result['joint'] == pytest.approx(15/18)
    assert result['familiar'] == .5
    assert result['loss'] == (n - 1) / 2
    # In each U passage three real events plus four NULL predicates count.
    expected = []
    for s in 'pq':
        gold = data[s + '_fields']
        nll = -logits[s].log_softmax(-1).gather(-1, gold[..., None]).squeeze(-1)
        if s == 'p':
            nll = torch.cat((nll[:, :3].flatten(1), nll[:, 3:, 0]), 1)
        expected.append(nll[torch.arange(n) % 4 < 2].mean())
    assert result['nll'] == pytest.approx(float(sum(expected) / 2))


def test_choose():
    def rows(score, nll):
        return [dict(score=score, nll=nll, strata={'US': score}) for _ in range(6)]
    rates = {.0006: rows(.6, .3), .0001: rows(.5, .1), .0003: rows(.6, .3)}
    assert check.choose(rates) == .0003
    rates[.0006][-1]['nll'] = .2
    assert check.choose(rates) == .0006
    rates[.0006][0]['loss'] = math.inf
    rates[.0003].pop()
    assert check.choose(rates) == .0001
    rates[.0001][0]['score'] = math.nan
    with pytest.raises(ValueError, match='no eligible'):
        check.choose(rates)


def test_raw_selection_and_resume():
    s = check.Stopper()
    for k in range(1, 31):
        decision = s.update(k * 1000, .9 if k < 13 else .3, .4 if k < 17 else .3)
        assert decision == dict(best=k in (15, 17), halve=k in (20, 25),
                                stop='plateau' if k == 30 else None)
        if k == 22:
            resumed = check.Stopper()
            vars(resumed).update(json.loads(json.dumps(vars(s), allow_nan=False)))
        if k > 22:
            assert resumed.update(k * 1000, .3, .3) == decision
            assert vars(s) == vars(resumed)
    assert s.best_step == 17000


def test_smoothed_reference_survives_halving():
    s = check.Stopper()
    for k in range(13, 21):
        decision = s.update(k * 1000, .5 if k < 16 else .51, .1)
    assert decision['halve'] and s.reference == .5
    s.update(21000, .52, .2)
    assert s.stale == 1
    s.update(22000, .515, .2)
    assert s.stale == 0 and s.reference == pytest.approx(.515)
    assert s.halvings == 1 and s.best_step == 21000


@pytest.mark.parametrize('last_gain,reason', [(45, 'plateau'), (60, 'step-censored')])
def test_cap(last_gain, reason):
    s = check.Stopper()
    for k in range(13, 61):
        # Linear gains until the last smoothed improvement, then a drop.
        score = (k - 13) * .02 if k <= last_gain else .1
        d = s.update(k * 1000, score, .2)
        assert d['stop'] == (reason if k == 60 else None)
