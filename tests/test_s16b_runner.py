"""CPU interruption test on disposable tensors, not the study stream."""
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.unit


def test_boundary_replay(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    monkeypatch.chdir(tmp_path)
    import run_s16b as w
    import run_s16 as transport

    monkeypatch.setattr(w, 'WINDOW', 2)
    monkeypatch.setattr(w, 'STEPS', 4)
    tokenizer = w.Tokenizer(w.vocab('en'))
    anchor = w.BankedAnchor(w.resolve('latent-core-research')).requires_grad_(False).eval()
    anchors = {13100: anchor}
    fits = [w.Fit(13100, 'en', n, tokenizer, 'cpu') for n in (64, 128)]
    manifest = {'flops': {'en': {64: 1, 128: 3, 256: 6, 512: 20}}}
    cutoffs = w.matches(manifest)
    x = torch.ones(4, 2, 8, dtype=torch.long)
    y = torch.zeros(4, 2, 32, 6, dtype=torch.long)
    y[:, :, :3] = 1
    train = dict(en=x, fields=y)
    val = {'en': {c: (x[0], y[0]) for c in w.CONDITIONS}}
    initial = [w.on_cpu(f.model) for f in fits]
    w.pilot(fits, anchors, train)
    for state, fit in zip(initial, fits, strict=True):
        torch.testing.assert_close(state, fit.model.state_dict(), rtol=0, atol=0)
    matched = {}
    row = w.window(fits, anchors, train, val, 0, matched, cutoffs)
    assert set(matched) == {fits[1].key}
    assert set(row['validation'][fits[0].key]) == set(w.CONDITIONS)
    observed = {}

    def publish(state, **kwargs):
        assert state == 'save'
        observed.update(kwargs)
        Path('checkpoint-1.ack').write_text('1')

    monkeypatch.setattr(transport, 'status', publish)
    monkeypatch.setattr(transport, 'STREAM', False)
    saves = w.Saves(dict(study='fixture', base_generation=0))
    w.checkpoint(saves, fits, matched, [row], manifest, {})
    plan = dict(study='fixture', base_generation=2)
    w.window(fits, anchors, train, val, 2, matched, cutoffs)
    expected = [f.snapshot() for f in fits]
    for f in fits:
        f.reset()
    history, recovered = w.restore(observed, plan, fits, manifest, {})
    assert history == [row]
    w.window(fits, anchors, train, val, 2, recovered, cutoffs)
    torch.testing.assert_close(recovered, matched, rtol=0, atol=0)
    for fit, state in zip(fits, expected, strict=True):
        actual = fit.snapshot()
        assert (actual['key'], actual['seed']) == (state['key'], state['seed'])
        assert actual['optim']['param_groups'] == state['optim']['param_groups']
        torch.testing.assert_close(actual['optim']['state'], state['optim']['state'], rtol=0, atol=0)
        for key in ('model', 'total'):
            torch.testing.assert_close(actual[key], state[key], rtol=0, atol=0)
    with pytest.raises(ValueError, match='identity'):
        w.restore(observed, dict(plan, study='other'), fits, manifest, {})
    name = next(iter(observed['files']))
    Path(name).write_bytes(b'broken')
    with pytest.raises(ValueError, match='damaged'):
        w.restore(observed, plan, fits, manifest, {})
