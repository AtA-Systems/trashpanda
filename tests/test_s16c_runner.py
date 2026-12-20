"""16C synthetic cohort checks including the off-grid work snapshot and recovery."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.unit


def test_decoder_boundary(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    monkeypatch.chdir(tmp_path)
    import run_s16c as w
    import run_s16 as transport

    parent = 13100
    anchor = w.cohort.BankedAnchor(w.cohort.resolve('latent-core-research')).requires_grad_(False).eval()
    clean = {parent: anchor.answers(torch.arange(16))}
    panel = SimpleNamespace(answers=clean[parent], language_end=16, gold=w.text.SYMBOLS)
    train = {'ids': torch.arange(16).expand(100, -1)}
    train['en'] = w.text.tokens('en', [('N', s) for s in w.text.SYMBOLS]).expand(100, -1, -1)
    fits = [w.Fit(parent, 'en', 64, 'cpu')]
    fit = fits[0]
    initial = w.cohort.on_cpu(fit.model)
    w.cohort.replay_pilot(fits, lambda group: w.advance(group, clean, train, 0, 1))
    torch.testing.assert_close(initial, fit.model.state_dict(), rtol=0, atol=0)
    # Use a short fixture window, but hit the real 100-step diagnostic boundary.
    monkeypatch.setattr(w, 'INTERVAL', 2)
    manifest = {'steps': 3, 'flops': {'en': {64: 1, 128: 2, 256: 3, 512: 3}}}
    cutoffs = w.cohort.matches(manifest)
    matched = {}
    def step(start, snapshots):
        return w.window(fits, clean, train, {parent: anchor}, {parent: panel}, start, snapshots, cutoffs)

    row = step(0, matched)
    assert row['validation'] == {} and not matched
    meta = {}
    def publish(state, **kw):
        assert state == 'save'
        meta.update(kw)
        Path('checkpoint-1.ack').write_text('1')
    monkeypatch.setattr(transport, 'status', publish)
    monkeypatch.setattr(transport, 'STREAM', False)
    w.cohort.checkpoint(transport.Saves(dict(study='fixture')), fits, matched, [row], manifest, {})
    step(2, matched)
    expected = w.cohort.on_cpu(fit.model)
    assert fit.key in matched
    fit.reset()
    history, recovered = w.cohort.restore(meta, dict(study='fixture', base_generation=2), fits,
                                          manifest, {}, interval=2)
    assert history == [row] and not recovered
    step(2, recovered)
    torch.testing.assert_close(matched, recovered, rtol=0, atol=0)
    torch.testing.assert_close(expected, fit.model.state_dict(), rtol=0, atol=0)
    for param in fit.opt.state.values():
        param['step'].fill_(98)
    last = step(98, recovered)['validation'][fit.key]
    assert last['reconstruction']['total'] == 40 and last['N']['pairs'] == last['C']['pairs'] == 8
    assert 'R' not in last
