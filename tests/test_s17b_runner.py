from pathlib import Path
import pytest

pytestmark = pytest.mark.acceptance

torch = pytest.importorskip('torch')


def test_oracle_restore(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    monkeypatch.chdir(tmp_path)
    import run_s17b as w
    import run_s16 as transport
    monkeypatch.setattr(w, 'INTERVAL', 2)
    fits = [w.Fit(0, 'es', arm, 'cpu') for arm in w.data.ARMS]
    bank = w.banks([('literal', 'Abcd'), w.data.KNOWN[0]], 'cpu')
    ids = torch.arange(128).reshape(4, 32) % 2
    w.cohort.replay_pilot(fits, lambda fs: w.advance(fs, bank, ids[:1]))
    row = w.window(fits, bank, ids, 0)
    seen = {}
    def track(event, **values):
        seen.update(values)
        Path('checkpoint-1.ack').write_text('1')
    monkeypatch.setattr(transport, 'status', track)
    monkeypatch.setattr(transport, 'STREAM', False)
    manifest = dict(steps=4, cutoffs={})
    saves = w.cohort.Saves(dict(study='fixture', base_generation=0))
    w.cohort.checkpoint(saves, fits, {}, [row], manifest, {})
    w.window(fits, bank, ids, 2)
    expected = [f.snapshot() for f in fits]
    for f in fits:
        f.reset()
    history, matched = w.cohort.restore(seen, dict(study='fixture', base_generation=2),
                                        fits, manifest, {}, interval=2)
    assert history == [row] and matched == {}
    w.window(fits, bank, ids, 2)
    for f, ref in zip(fits, expected):
        torch.testing.assert_close(f.model.state_dict(), ref['model'], rtol=0, atol=0)
        torch.testing.assert_close(f.opt.state_dict()['state'], ref['optim']['state'], rtol=0, atol=0)
